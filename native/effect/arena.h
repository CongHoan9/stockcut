// ============================================================================
// native/effect/arena.h
// VARIABLE-WIDTH SLAB EFFECT ARENA HOLDING 32B Fx (Ctrl<Fx, Block<4, 1>>)
// ----------------------------------------------------------------------------
// Re-architected in-place for Control Framework:
// 1. Holds pure 32B Fx (Block<4, 1>) with intrusive nextFx + hookId in reg[3].
// 2. Variable-width regSlab/bitSlab + 1-memcpy defaults + 1-memcpy UBO pack.
// 3. First-class intrusive .effects[] chains directly on CtrlNode (Block<4, 1>)
//    via zero-alloc FxList view (push/insert/remove/find/set/get/for_each).
// 4. Effect lifecycle hook dispatch (HK_FX_UPD / HK_FX_ALG) via CtrlReg.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/ctrl.h"
#include "../core/vm.h"
#include "registry.h"
#include "algebra.h"

namespace stockcut {
namespace effect_catalog {

namespace fx_m {
    constexpr u8 ANONYMOUS = 1u << 0;
    constexpr u8 DRIVER    = 1u << 1;
    constexpr u8 HAS_SUB   = 1u << 2;
}

// Empty-Base CRTP Block view for Fx p[0..15] keyframes (0 data members -> 100% standard_layout)
struct alignas(16) FxParamBlock : public Block<16, 1> {
    static constexpr Mask<u64[1]> kLerpMask  = Mask<u64[1]>(0x0000FFFFULL); // reg[0..15] continuous floats
    static constexpr Mask<u64[1]> kColorMask = Mask<u64[1]>(0ULL);
    static constexpr Mask<u64[1]> kStepMask  = Mask<u64[1]>(0ULL);
};
static_assert(sizeof(FxParamBlock) == 80 && std::is_standard_layout_v<FxParamBlock> && std::is_trivially_copyable_v<FxParamBlock>);

template <usize InitInstances = 64, usize InitRegFloats = 256, usize InitBitWords = 64>
struct alignas(64) EffectArena {
    static constexpr u32   kMaxDynamicInstances = 65534u;
    static constexpr u16   kInvalidSlot         = INVALID_U16;
    static constexpr usize kInitSlotMaskBlocks  = (InitInstances + 63u) / 64u;

    // Lazy 32B descriptor per Fx slot for VM tapes, nested sub-effects (fx.effects[]), & keyframe index
    // Zero dead padding: bytes 28..31 store kfEpoch (used directly by Horner cache key!)
    struct alignas(32) Meta {
        u64   key;
        u16   tape;
        u16   schema;
        u16   subHead;
        u16   padPx;
        float settleMs;
        u8    subCnt;
        u8    blend;
        u8    gridN;
        u8    hook;
        u8    deps;
        u8    flags;
        u16   kfIdx;   // Index into lazy SoA kfTracks_/kfHorner_/kfKeys_ (INVALID_U16 if not keyframed)
        u32   kfEpoch; // Per-Fx keyframe generation epoch (0 dead padding bytes!)

        static constexpr Meta empty() noexcept {
            return Meta{ 0ULL, 0u, 0u, INVALID_U16, 0u, 0.0f, 0u, 0u, 0u, 0u, 0u, 0u, INVALID_U16, 0u };
        }
    };
    static_assert(sizeof(Meta) == 32 && std::is_standard_layout_v<Meta>);
    static_assert(vm::MAX_PARAMS == 16u && FxParamBlock::kFloatCount == 16u,
                  "FxParamBlock must match vm::MAX_PARAMS 1:1 at compile time");
    static_assert(FxParamBlock::kColorMask.words[0] == 0ULL && FxParamBlock::kStepMask.words[0] == 0ULL,
                  "FxParamBlock is pure continuous float");
    static_assert(sizeof(Horner<16>) == 320u && sizeof(Track) == 32u,
                  "Zero-padding SoA keyframe slabs: Horner<16>=320B, Track=32B");

    // Dynamic lazy slabs: 0B BSS when idle, grows smoothly beyond 256 instances/regs!
    // Zero-padding SoA for keyframed effects: 0B allocated unless an effect actually has keyframes.
    MultiArray<Fx[], InitInstances>         items;
    MultiArray<float[], InitRegFloats>      regSlab;
    MultiArray<u64[], InitBitWords>         bitSlab;
    Mask<u64[], kInitSlotMaskBlocks>        activeSlots;
    Mask<u64[], kInitSlotMaskBlocks>        subSlots;
    Mask<u64[], kInitSlotMaskBlocks>        kfSlots;
    MultiArray<Meta[], InitInstances>       meta_;
    MultiArray<Track[], 8>                  kfTracks_;
    MultiArray<Horner<16>[], 4>             kfHorner_;
    MultiArray<u64[], 8>                    kfKeys_;
    MultiArray<u16[], 8>                    kfNext_;
    u32 instanceCount = 0u;
    u32 regUsed       = 0u;
    u32 bitUsed       = 0u;
    u32 kfCount       = 0u;
    u32 kfEpoch_      = 1u;

    inline void clear() noexcept {
        activeSlots.for_each_active([&](u32 i) noexcept {
            if (i < items.capacity()) items[i].reset();
        });
        activeSlots.clear();
        subSlots.clear();
        kfSlots.clear();
        if (meta_.capacity() > 0u) {
            const u32 lim = min<u32>(instanceCount, meta_.capacity());
            for (u32 i = 0u; i < lim; ++i) meta_[i] = Meta::empty();
        }
        instanceCount = 0u;
        regUsed       = 0u;
        bitUsed       = 0u;
        kfCount       = 0u;
        ++kfEpoch_;
    }

    inline void ensure_meta(u32 needed) noexcept {
        if (needed > meta_.capacity()) [[unlikely]] {
            meta_.ensure_capacity(needed, Meta::empty());
        }
    }

    // Spawn an anonymous 0-prop or N-prop Fx from a compiled vm::Tape (0 floats in regSlab when 0-prop)
    [[nodiscard]] inline u16 spawn(
        u16 tapeId,
        u16 targetSlot = kInvalidSlot,
        const float* initParams = nullptr,
        u32 initParamCnt = 0u
    ) noexcept {
        if (instanceCount >= kMaxDynamicInstances) return kInvalidSlot;
        const vm::Tape* tp = vm::VM::get().at(tapeId);
        if (!tp) return kInvalidSlot;

        const u32 rawF = max<u32>(tp->paramCount, initParamCnt);
        const u32 fCnt = (rawF > 0u) ? ((rawF + 3u) & ~3u) : 0u;
        const u32 bCnt = 1u;

        const u16 slot = static_cast<u16>(instanceCount++);
        if (instanceCount > items.capacity()) [[unlikely]] items.ensure_zeroed(instanceCount);
        if (fCnt > 0u && regUsed + fCnt > regSlab.capacity()) [[unlikely]] regSlab.ensure_zeroed(regUsed + fCnt);
        if (bitUsed + bCnt > bitSlab.capacity()) [[unlikely]] bitSlab.ensure_zeroed(bitUsed + bCnt);
        ensure_meta(instanceCount);

        Fx& it = items[slot];
        it.reset();
        it.set_bit_word<0u>(tp->algebra);
        it.set_hdr(tp->schema, static_cast<u8>(fCnt), static_cast<u8>(bCnt), targetSlot,
                   static_cast<u16>(fx_h::F_ACTIVE | fx_h::F_DIRTY));
        it.set_value<fx_r::HASH>(static_cast<u32>(tp->key & 0xFFFFFFFFULL));
        it.set_value<fx_r::ROFF>(regUsed);
        it.set_value<fx_r::BOFF>(bitUsed);
        it.set_link(0u, kInvalidSlot);

        bitSlab[bitUsed] = 0ULL;
        if (fCnt > 0u) {
            std::memset(regSlab.data() + regUsed, 0, static_cast<usize>(fCnt) * sizeof(float));
            if (initParams && initParamCnt > 0u) {
                std::memcpy(regSlab.data() + regUsed, initParams, static_cast<usize>(min<u32>(initParamCnt, fCnt)) * sizeof(float));
            }
        }
        regUsed += fCnt;
        bitUsed += bCnt;

        Meta& m = meta_[slot];
        m = Meta::empty();
        m.key      = tp->key;
        m.tape     = (tp->flags & vm::tf::CPU) ? tapeId : 0u;
        m.schema   = tp->schema;
        m.padPx    = tp->padPx;
        m.settleMs = tp->settleMs;
        m.blend    = tp->blend;
        m.gridN    = tp->gridN;
        m.hook     = tp->hook;
        m.deps     = tp->deps;
        m.flags    = static_cast<u8>(fx_m::ANONYMOUS | ((tp->hook == static_cast<u8>(HK_FX_UPD)) ? fx_m::DRIVER : 0u));
        activeSlots.set_bit(slot, true);
        return slot;
    }

    inline bool attach_sub(u16 parentSlot, u16 subSlot) noexcept {
        if (parentSlot >= instanceCount || subSlot >= instanceCount || parentSlot == subSlot) return false;
        ensure_meta(instanceCount);
        Meta& pm = meta_[parentSlot];
        if (!attach_head(pm.subHead, pm.subCnt, subSlot, parentSlot)) return false;
        pm.flags |= fx_m::HAS_SUB;
        subSlots.set_bit(parentSlot, true);
        return true;
    }

    inline bool eval_sub(u16 parentSlot, float tSec, float durSec, float nowSec, float bass, u32 depth = 0u) noexcept {
        if (parentSlot >= instanceCount || parentSlot >= meta_.capacity() || depth >= 4u || !subSlots.test_bit(parentSlot)) return false;
        const Meta& pm = meta_[parentSlot];
        Fx& parentFx = items[parentSlot];
        float* pRegs = (parentFx.floats() > 0u) ? (regSlab.data() + parentFx.roff()) : nullptr;
        const u32 pCnt = parentFx.floats();

        const auto& v = vm::VM::get();
        bool dirty = false;
        u16 cur = pm.subHead;
        for (u32 guard = 0u; cur < instanceCount && guard < instanceCount; ++guard) {
            if (subSlots.test_bit(cur)) eval_sub(cur, tSec, durSec, nowSec, bass, depth + 1u);
            const Meta& sm = meta_[cur];
            if (sm.tape != 0u) {
                vm::Env e{};
                e.in[vm::IN_T] = tSec; e.in[vm::IN_T_MS] = tSec * 1000.0f; e.in[vm::IN_DUR] = durSec;
                e.in[vm::IN_U] = (durSec > 1e-6f) ? clamp(tSec / durSec, 0.0f, 1.0f) : 0.0f;
                e.in[vm::IN_NOW] = nowSec; e.in[vm::IN_BASS] = bass;
                const Fx& subFx = items[cur];
                e.params        = (subFx.floats() > 0u) ? (regSlab.data() + subFx.roff()) : pRegs;
                e.paramCount    = (subFx.floats() > 0u) ? subFx.floats() : pCnt;
                e.outParams     = pRegs;
                e.outParamCount = pCnt;
                if (v.exec(sm.tape, e)) { parentFx.or_flags(fx_h::F_DIRTY); dirty = true; }
            }
            cur = items[cur].next_fx();
        }
        return dirty;
    }

    // Bind sparse keyframes for Fx p[0..15] directly into Position's shared KfArena (supports multi-track chains!)
    inline bool add_keyframe_track(
        u16 fxSlot,
        KfArena& kfArena,
        const Keyframe<FxParamBlock>* inKfs,
        u32 count,
        u32 defaultCurve = curve::CURVE_LINEAR,
        Mask<u64[1]> forceAnimMask = Mask<u64[1]>{},
        bool resetChain = false
    ) noexcept {
        if (fxSlot >= instanceCount || !inKfs || count == 0u) return false;
        const Fx& fx = items[fxSlot];
        const u32 fCnt = fx.floats();
        if (fCnt == 0u) return false;
        ensure_meta(instanceCount);

        FxParamBlock baseState{};
        const u32 copyCnt = min<u32>(fCnt, 16u);
        const float* srcRegs = regSlab.data() + fx.roff();
        for (u32 i = 0u; i < copyCnt; ++i) baseState.set_value(i, srcRegs[i]);

        if (resetChain) meta_[fxSlot].kfIdx = INVALID_U16;
        if (kfCount >= kMaxDynamicInstances) return false;
        const u16 ki = static_cast<u16>(kfCount++);
        if (kfCount > kfTracks_.capacity()) [[unlikely]] {
            kfTracks_.ensure_capacity(kfCount);
            kfKeys_.ensure_zeroed(kfCount);
            kfNext_.ensure_capacity(kfCount, INVALID_U16);
        }
        if (kfCount > kfHorner_.capacity()) [[unlikely]] {
            kfHorner_.ensure_capacity(kfCount);
        }
        kfKeys_[ki] = 0ULL;
        kfNext_[ki] = meta_[fxSlot].kfIdx;
        if (!kfTracks_[ki].template bake_from_keyframes<FxParamBlock>(
                kfArena, inKfs, count, baseState, defaultCurve, 0u, false, forceAnimMask)) {
            return false;
        }
        meta_[fxSlot].kfIdx   = ki;
        meta_[fxSlot].kfEpoch = ++kfEpoch_;
        kfSlots.set_bit(fxSlot, true);
        return true;
    }

    inline bool set_keyframes(
        u16 fxSlot,
        KfArena& kfArena,
        const Keyframe<FxParamBlock>* inKfs,
        u32 count,
        u32 defaultCurve = curve::CURVE_LINEAR
    ) noexcept {
        return add_keyframe_track(fxSlot, kfArena, inKfs, count, defaultCurve, Mask<u64[1]>{}, true);
    }

    // Data-Plane Overwrite: evaluate keyframed p[0..15] chain via SIMD128 Horner directly into regSlab!
    template <bool Checked = true>
    inline bool eval_kf(
        u16 fxSlot,
        const KfArena& kfArena,
        i32 localMs,
        bool* outRamping = nullptr,
        float liveBass = 0.0f,
        float nowSec = 0.0f,
        const AudioMap* audio = nullptr
    ) noexcept {
        if constexpr (Checked) {
            if (fxSlot >= instanceCount || !kfSlots.test_bit(fxSlot)) {
                if (outRamping) *outRamping = false;
                return false;
            }
        }
        assert(fxSlot < instanceCount && fxSlot < meta_.capacity() && kfSlots.test_bit(fxSlot));
        const Meta& m = meta_[fxSlot];
        Fx& fx = items[fxSlot];
        const u32 copyCnt = min<u32>(fx.floats(), static_cast<u32>(FxParamBlock::kFloatCount));
        assert(copyCnt > 0u);
        float* dst = regSlab.data() + fx.roff();
        FxParamBlock tmp{};
        for (u32 i = 0u; i < copyCnt; ++i) tmp.set_value(i, dst[i]);

        bool anyEval = false;
        bool anyRamp = false;
        for (u16 ki = m.kfIdx; ki != INVALID_U16; ki = (ki < kfNext_.capacity() ? kfNext_[ki] : INVALID_U16)) {
            assert(ki < kfCount && ki < kfTracks_.capacity() && ki < kfHorner_.capacity());
            bool ramping = false;
            if (kfTracks_[ki].eval_into(
                    kfArena, localMs, tmp, kfHorner_[ki], kfKeys_[ki],
                    m.kfEpoch, fxSlot, ramping, nullptr, liveBass, nowSec, audio)) {
                anyEval = true;
                anyRamp |= ramping;
            }
        }
        if (!anyEval) {
            if (outRamping) *outRamping = false;
            return false;
        }
        if (outRamping) *outRamping = anyRamp;
        for (u32 i = 0u; i < copyCnt; ++i) dst[i] = tmp.get_value<float, 4>(i);
        fx.or_flags(fx_h::F_DIRTY);
        return true;
    }

    template <typename Fn>
    inline void for_each_kf_track(u16 fxSlot, Fn&& fn) const noexcept {
        if (fxSlot >= instanceCount || !kfSlots.test_bit(fxSlot)) return;
        for (u16 ki = meta_[fxSlot].kfIdx; ki != INVALID_U16; ki = (ki < kfNext_.capacity() ? kfNext_[ki] : INVALID_U16)) {
            if (ki < kfCount && ki < kfTracks_.capacity()) fn(kfTracks_[ki]);
        }
    }

    [[nodiscard]] inline const Track* kf_track(u16 fxSlot) const noexcept {
        if (fxSlot >= instanceCount || !kfSlots.test_bit(fxSlot)) return nullptr;
        const u16 ki = meta_[fxSlot].kfIdx;
        return (ki < kfCount && ki < kfTracks_.capacity()) ? &kfTracks_[ki] : nullptr;
    }

    [[nodiscard]] inline u64 hash_chain_regs(const CtrlNode& owner) const noexcept {
        u64 h = 0ULL;
        for_each_in(owner, [&](u32, u16 fxSlot, const Fx& fx) noexcept {
            const u32 fCnt = fx.floats();
            const u32 rOff = fx.roff();
            h = hash_mix64(h, (static_cast<u64>(fx.schema()) << 32) | static_cast<u64>(fxSlot));
            if (fCnt > 0u && rOff + fCnt <= regSlab.capacity()) {
                const float* rp = regSlab.data() + rOff;
                for (u32 i = 0u; i < fCnt; ++i) {
                    u32 bits = 0u;
                    std::memcpy(&bits, rp + i, sizeof(u32));
                    h = hash_mix64(h, (static_cast<u64>(i) << 32) | static_cast<u64>(bits));
                }
            }
        });
        return h;
    }

    [[nodiscard]] inline const Meta* meta(u16 slot) const noexcept { return (slot < instanceCount && slot < meta_.capacity()) ? &meta_[slot] : nullptr; }
    [[nodiscard]] inline bool has_sub() const noexcept             { return subSlots.any(); }
    [[nodiscard]] inline bool has_sub(u16 slot) const noexcept     { return slot < instanceCount && subSlots.test_bit(slot); }
    [[nodiscard]] inline bool has_kf() const noexcept              { return kfSlots.any(); }
    [[nodiscard]] inline bool has_kf(u16 slot) const noexcept      { return slot < instanceCount && kfSlots.test_bit(slot); }

    [[nodiscard]] inline u16 instantiate_by_hash_or_builtin(u32 canonHash, u16 targetSlot = kInvalidSlot) noexcept {
        const u16 schemaId = effect_registry::EffectRegistry::instance().find_or_builtin(canonHash);
        return (schemaId != 0u) ? instantiate_from_schema(schemaId, targetSlot) : kInvalidSlot;
    }

    // Allocate 32B Fx (Block<4, 1>) + tight dynamic regSlab/bitSlab slice + 1-memcpy defaults
    [[nodiscard]] inline u16 instantiate_from_schema(
        u16 schemaId,
        u16 targetSlot = kInvalidSlot
    ) noexcept {
        if (instanceCount >= kMaxDynamicInstances) return kInvalidSlot;
        const auto& reg = effect_registry::EffectRegistry::instance();
        const effect_registry::EffectSchema* sc = reg.get_schema(schemaId);
        if (!sc) return kInvalidSlot;

        const u32 fCount = static_cast<u32>(sc->floatCount);
        const u32 bWords = 1u;

        const u16 slot = static_cast<u16>(instanceCount++);
        if (instanceCount > items.capacity()) [[unlikely]] items.ensure_zeroed(instanceCount);
        if (fCount > 0u && regUsed + fCount > regSlab.capacity()) [[unlikely]] regSlab.ensure_zeroed(regUsed + fCount);
        if (bitUsed + bWords > bitSlab.capacity()) [[unlikely]] bitSlab.ensure_zeroed(bitUsed + bWords);

        Fx& it = items[slot];
        it.reset();
        it.set_bit_word<0u>(sc->algebraWord);
        it.set_hdr(schemaId, sc->floatCount, static_cast<u8>(bWords), targetSlot,
                   static_cast<u16>(fx_h::F_ACTIVE | fx_h::F_DIRTY));
        it.set_value<fx_r::HASH>(sc->effectHash);
        it.set_value<fx_r::ROFF>(regUsed);
        it.set_value<fx_r::BOFF>(bitUsed);
        it.set_link(0u, kInvalidSlot);

        regUsed += fCount;
        bitUsed += bWords;

        it.init_defaults_memcpy(bitSlab.data(), regSlab.data(), reg.schema_default_regs(schemaId));
        bitSlab[it.boff()] = reg.schema_default_bits(schemaId);
        activeSlots.set_bit(slot, true);
        return slot;
    }

    [[nodiscard]] inline u16 instantiate_by_hash(u32 canonHash, u16 targetSlot = kInvalidSlot) noexcept {
        const u16 schemaId = effect_registry::EffectRegistry::instance().find_by_hash(canonHash);
        return (schemaId != 0u) ? instantiate_from_schema(schemaId, targetSlot) : kInvalidSlot;
    }

    [[nodiscard]] inline u16 instantiate_by_name(const char* name, u16 targetSlot = kInvalidSlot) noexcept {
        return instantiate_by_hash(fnv1a_canon(name), targetSlot);
    }

    // Direct O(1) register & bit write (0 hash lookup)
    inline bool set_reg_f32(u16 slot, u32 localRegIdx, float val) noexcept {
        if (slot >= instanceCount) return false;
        Fx& it = items[slot];
        if (localRegIdx >= it.floats()) return false;
        const u32 idx = it.roff() + localRegIdx;
        if (idx >= regSlab.capacity()) return false;
        regSlab[idx] = val;
        it.or_flags(fx_h::F_DIRTY);
        return true;
    }

    [[nodiscard]] inline float get_reg_f32(u16 slot, u32 localRegIdx) const noexcept {
        if (slot >= instanceCount) return 0.0f;
        const Fx& it = items[slot];
        if (localRegIdx >= it.floats()) return 0.0f;
        const u32 idx = it.roff() + localRegIdx;
        return (idx < regSlab.capacity()) ? regSlab[idx] : 0.0f;
    }

    inline bool set_bit(u16 slot, u32 bitIdx, bool val) noexcept {
        if (slot >= instanceCount) return false;
        Fx& it = items[slot];
        const u32 wordIdx = bitIdx >> 6;
        if (wordIdx >= it.bwords() || it.boff() + wordIdx >= bitSlab.capacity()) return false;
        const u64 mask = 1ULL << (bitIdx & 63u);
        if (val) bitSlab[it.boff() + wordIdx] |= mask;
        else     bitSlab[it.boff() + wordIdx] &= ~mask;
        it.or_flags(fx_h::F_DIRTY);
        return true;
    }

    [[nodiscard]] inline u64 get_bits(u16 slot) const noexcept {
        if (slot >= instanceCount) return 0ULL;
        const Fx& it = items[slot];
        return (it.boff() < bitSlab.capacity()) ? bitSlab[it.boff()] : 0ULL;
    }

    inline bool reset_instance_defaults(u16 slot) noexcept {
        if (slot >= instanceCount) return false;
        Fx& it = items[slot];
        const auto& reg = effect_registry::EffectRegistry::instance();
        it.init_defaults_memcpy(bitSlab.data(), regSlab.data(), reg.schema_default_regs(it.schema()));
        bitSlab[it.boff()] = reg.schema_default_bits(it.schema());
        it.or_flags(fx_h::F_DIRTY);
        return true;
    }

    inline bool set_param_f32(
        u16 slot,
        u32 paramCanonHash,
        float v0,
        float v1 = 0.0f,
        float v2 = 0.0f,
        float v3 = 0.0f,
        u8 compsProvided = 1u
    ) noexcept {
        if (slot >= instanceCount) return false;
        Fx& it = items[slot];
        const auto* p = effect_registry::EffectRegistry::instance().find_param(it.schema(), paramCanonHash);
        if (!p) return false;
        const u32 base = it.roff() + static_cast<u32>(p->regOff);
        if (base + p->compCount > regSlab.capacity()) return false;

        const float vals[4] = { v0, v1, v2, v3 };
        const u8 n = (compsProvided < p->compCount) ? compsProvided : p->compCount;
        // Preserve trailing schema-default lanes when writing fewer components (e.g. scalar threshold -> vec2 [low, high])
        for (u8 c = 0u; c < n; ++c) regSlab[base + c] = vals[c];
        it.or_flags(fx_h::F_DIRTY);
        return true;
    }

    inline bool set_param_by_name(
        u16 slot,
        const char* paramName,
        float v0,
        float v1 = 0.0f,
        float v2 = 0.0f,
        float v3 = 0.0f,
        u8 compsProvided = 1u
    ) noexcept {
        return set_param_f32(slot, fnv1a_canon(paramName), v0, v1, v2, v3, compsProvided);
    }

    [[nodiscard]] inline float get_param_f32(u16 slot, u32 paramCanonHash, u8 lane = 0u) const noexcept {
        if (slot >= instanceCount) return 0.0f;
        const Fx& it = items[slot];
        const auto* p = effect_registry::EffectRegistry::instance().find_param(it.schema(), paramCanonHash);
        if (!p || lane >= p->compCount) return 0.0f;
        return regSlab[it.roff() + static_cast<u32>(p->regOff) + lane];
    }

    // ------------------------------------------------------------------------
    // INTRUSIVE .effects[] CHAIN DIRECTLY ON CtrlNode (Block<4, 1>, 0B EXTRA!)
    // Preserves non-commutative effect composition order.
    // ------------------------------------------------------------------------
    inline bool attach_head(u16& head, u8& cnt, u16 fxSlot, u16 ownerSlot) noexcept {
        if (fxSlot >= instanceCount) return false;
        Fx& fx = items[fxSlot];
        fx.set_target(ownerSlot);
        fx.set_link(fx.hook_id(), kInvalidSlot);
        if (head == kInvalidSlot) {
            head = fxSlot;
            cnt  = 1u;
            return true;
        }
        u16 cur = head;
        u32 guard = 0u;
        while (cur < instanceCount && guard < instanceCount) {
            if (cur == fxSlot) return true;
            const u16 nxt = items[cur].next_fx();
            if (nxt == kInvalidSlot) {
                items[cur].set_link(items[cur].hook_id(), fxSlot);
                if (cnt < 255u) ++cnt;
                return true;
            }
            cur = nxt;
            ++guard;
        }
        return false;
    }

    inline bool attach(CtrlNode& owner, u16 fxSlot, u16 ownerSlot) noexcept {
        u16 head = cn::fx_head(owner);
        u8  cnt  = cn::fx_cnt(owner);
        if (!attach_head(head, cnt, fxSlot, ownerSlot)) return false;
        cn::set_fx_head(owner, head);
        cn::set_fx_cnt(owner, cnt);
        return true;
    }

    inline bool insert_at(CtrlNode& owner, u32 idx, u16 fxSlot, u16 ownerSlot) noexcept {
        if (fxSlot >= instanceCount) return false;
        const u8 cnt = cn::fx_cnt(owner);
        if (idx >= cnt) return attach(owner, fxSlot, ownerSlot);
        Fx& fx = items[fxSlot];
        fx.set_target(ownerSlot);
        if (idx == 0u) {
            fx.set_link(fx.hook_id(), cn::fx_head(owner));
            cn::set_fx_head(owner, fxSlot);
            if (cnt < 255u) cn::set_fx_cnt(owner, static_cast<u8>(cnt + 1u));
            return true;
        }
        u16 prev = cn::fx_head(owner);
        for (u32 i = 0u; i + 1u < idx && prev < instanceCount; ++i) {
            prev = items[prev].next_fx();
        }
        if (prev >= instanceCount) return attach(owner, fxSlot, ownerSlot);
        fx.set_link(fx.hook_id(), items[prev].next_fx());
        items[prev].set_link(items[prev].hook_id(), fxSlot);
        if (cnt < 255u) cn::set_fx_cnt(owner, static_cast<u8>(cnt + 1u));
        return true;
    }

    inline bool detach(CtrlNode& owner, u16 fxSlot) noexcept {
        u16 cur = cn::fx_head(owner);
        u16 prev = kInvalidSlot;
        u32 guard = 0u;
        while (cur < instanceCount && guard < instanceCount) {
            const u16 nxt = items[cur].next_fx();
            if (cur == fxSlot) {
                if (prev == kInvalidSlot) cn::set_fx_head(owner, nxt);
                else items[prev].set_link(items[prev].hook_id(), nxt);
                items[cur].set_link(items[cur].hook_id(), kInvalidSlot);
                items[cur].set_target(kInvalidSlot);
                const u8 cnt = cn::fx_cnt(owner);
                if (cnt > 0u) cn::set_fx_cnt(owner, static_cast<u8>(cnt - 1u));
                return true;
            }
            prev = cur;
            cur = nxt;
            ++guard;
        }
        return false;
    }

    inline bool detach_at(CtrlNode& owner, u32 idx) noexcept {
        const u16 slot = at(owner, idx);
        return (slot != kInvalidSlot) && detach(owner, slot);
    }

    inline void detach_all(CtrlNode& owner) noexcept {
        u16 cur = cn::fx_head(owner);
        u32 guard = 0u;
        while (cur < instanceCount && guard < instanceCount) {
            const u16 nxt = items[cur].next_fx();
            items[cur].set_link(items[cur].hook_id(), kInvalidSlot);
            items[cur].set_target(kInvalidSlot);
            cur = nxt;
            ++guard;
        }
        cn::set_fx_head(owner, kInvalidSlot);
        cn::set_fx_cnt(owner, 0u);
    }

    [[nodiscard]] inline u16 at(const CtrlNode& owner, u32 idx) const noexcept {
        u16 cur = cn::fx_head(owner);
        u32 i = 0u;
        while (cur < instanceCount && i < instanceCount) {
            if (i == idx) return cur;
            cur = items[cur].next_fx();
            ++i;
        }
        return kInvalidSlot;
    }

    [[nodiscard]] inline u16 find_in(const CtrlNode& owner, u32 canonHash) const noexcept {
        const u16 sid = effect_registry::EffectRegistry::instance().find_by_hash(canonHash);
        u16 cur = cn::fx_head(owner);
        u32 guard = 0u;
        while (cur < instanceCount && guard < instanceCount) {
            if (items[cur].hash() == canonHash || (sid != 0u && items[cur].schema() == sid)) return cur;
            cur = items[cur].next_fx();
            ++guard;
        }
        return kInvalidSlot;
    }

    template <typename Fn>
    inline void for_each_in(const CtrlNode& owner, Fn&& fn) const noexcept {
        u16 cur = cn::fx_head(owner);
        u32 idx = 0u;
        while (cur < instanceCount && idx < instanceCount) {
            const u16 nxt = items[cur].next_fx();
            fn(idx, cur, items[cur]);
            cur = nxt;
            ++idx;
        }
    }

    // ------------------------------------------------------------------------
    // EFFECT INTERNAL HOOKS (HK_FX_UPD / HK_FX_ALG via CtrlReg)
    // ------------------------------------------------------------------------
    inline bool set_hook(u16 fxSlot, u16 hookId) noexcept {
        if (fxSlot >= instanceCount) return false;
        items[fxSlot].set_link(hookId, items[fxSlot].next_fx());
        return true;
    }

    inline void run_hook(u16 fxSlot, Hook hk, HookCtx& ctx) noexcept {
        if (fxSlot >= instanceCount) return;
        const u16 hkId = items[fxSlot].hook_id();
        if (hkId == 0u) return;
        ctx.fx  = this;
        ctx.blk = &items[fxSlot];
        ctx.sub = fxSlot;
        CtrlReg::get().call(hkId, hk, ctx);
    }

    [[nodiscard]] [[gnu::always_inline]] inline u16 pack_slot_to_tape(
        u16 slot,
        float timeSec,
        float wetMix,
        float bass,
        float itemAlpha,
        float* __restrict outTapeFloats,
        u32 maxOutVec4s
    ) const noexcept {
        if (slot >= instanceCount) return 0u;
        return items[slot].pack_to_tape(
            regSlab.data(), timeSec, wetMix, bass, itemAlpha, outTapeFloats, maxOutVec4s
        );
    }

    [[nodiscard]] [[gnu::always_inline]] inline const Fx& item(u16 slot) const noexcept { return items[slot]; }
    [[nodiscard]] [[gnu::always_inline]] inline Fx& item(u16 slot) noexcept             { return items[slot]; }
    [[nodiscard]] [[gnu::always_inline]] inline u64 algebra_word(u16 slot) const noexcept {
        return (slot < instanceCount) ? items[slot].algebra() : 0ULL;
    }
    [[nodiscard]] [[gnu::always_inline]] inline const float* reg_ptr(u32 regOff) const noexcept {
        return (regOff < regSlab.capacity()) ? (regSlab.data() + regOff) : nullptr;
    }
    [[nodiscard]] [[gnu::always_inline]] inline float* reg_ptr(u32 regOff) noexcept {
        return (regOff < regSlab.capacity()) ? (regSlab.data() + regOff) : nullptr;
    }
    [[nodiscard]] inline u32 reg_bytes_used() const noexcept {
        return regUsed * static_cast<u32>(sizeof(float));
    }
    [[nodiscard]] inline usize allocated_bytes() const noexcept {
        return sizeof(*this)
             + static_cast<usize>(items.capacity()) * sizeof(Fx)
             + static_cast<usize>(regSlab.capacity()) * sizeof(float)
             + static_cast<usize>(bitSlab.capacity()) * sizeof(u64)
             + static_cast<usize>(meta_.capacity()) * sizeof(Meta)
             + static_cast<usize>(kfTracks_.capacity()) * sizeof(Track)
             + static_cast<usize>(kfHorner_.capacity()) * sizeof(Horner<16>)
             + static_cast<usize>(kfKeys_.capacity()) * sizeof(u64);
    }
};

using FxArena = EffectArena<>;

// ============================================================================
// ZERO-ALLOC STACK VIEW FOR ctrl.effects[] (FxList — 0 HEAP, 0 OWNED DATA)
// ============================================================================
struct FxList {
    FxArena* arena;
    CtrlNode*          owner;
    u16                ownerSlot;

    [[nodiscard]] inline u8   count() const noexcept { return owner ? cn::fx_cnt(*owner) : 0u; }
    [[nodiscard]] inline bool empty() const noexcept { return count() == 0u; }

    inline u16 push_hash(u32 canonHash) noexcept {
        if (!arena || !owner) return FxArena::kInvalidSlot;
        const u16 fxSlot = arena->instantiate_by_hash_or_builtin(canonHash, ownerSlot);
        if (fxSlot == FxArena::kInvalidSlot) return fxSlot;
        arena->attach(*owner, fxSlot, ownerSlot);
        return fxSlot;
    }
    inline u16 push(const char* name) noexcept { return push_hash(fnv1a_canon(name)); }

    inline u16 spawn(u16 tapeId, const float* initParams = nullptr, u32 initParamCnt = 0u) noexcept {
        if (!arena || !owner) return FxArena::kInvalidSlot;
        const u16 fxSlot = arena->spawn(tapeId, ownerSlot, initParams, initParamCnt);
        if (fxSlot == FxArena::kInvalidSlot) return fxSlot;
        arena->attach(*owner, fxSlot, ownerSlot);
        return fxSlot;
    }

    inline u16 insert_hash(u32 idx, u32 canonHash) noexcept {
        if (!arena || !owner) return FxArena::kInvalidSlot;
        const u16 fxSlot = arena->instantiate_by_hash_or_builtin(canonHash, ownerSlot);
        if (fxSlot == FxArena::kInvalidSlot) return fxSlot;
        arena->insert_at(*owner, idx, fxSlot, ownerSlot);
        return fxSlot;
    }
    inline u16 insert(u32 idx, const char* name) noexcept { return insert_hash(idx, fnv1a_canon(name)); }

    inline bool attach(u16 fxSlot) noexcept {
        return (arena && owner) && arena->attach(*owner, fxSlot, ownerSlot);
    }
    inline bool remove(u32 idx) noexcept {
        return (arena && owner) && arena->detach_at(*owner, idx);
    }
    inline bool remove_hash(u32 canonHash) noexcept {
        if (!arena || !owner) return false;
        const u16 fxSlot = arena->find_in(*owner, canonHash);
        return (fxSlot != FxArena::kInvalidSlot) && arena->detach(*owner, fxSlot);
    }
    inline bool remove_name(const char* name) noexcept { return remove_hash(fnv1a_canon(name)); }
    inline void clear() noexcept { if (arena && owner) arena->detach_all(*owner); }

    [[nodiscard]] inline u16 at(u32 idx) const noexcept {
        return (arena && owner) ? arena->at(*owner, idx) : FxArena::kInvalidSlot;
    }
    [[nodiscard]] inline u16 find_hash(u32 canonHash) const noexcept {
        return (arena && owner) ? arena->find_in(*owner, canonHash) : FxArena::kInvalidSlot;
    }
    [[nodiscard]] inline u16 find(const char* name) const noexcept { return find_hash(fnv1a_canon(name)); }

    inline bool set(const char* fxName, const char* param, float v0, float v1 = 0.0f, float v2 = 0.0f, float v3 = 0.0f, u8 comps = 1u) noexcept {
        const u16 fxSlot = find(fxName);
        return (fxSlot != FxArena::kInvalidSlot) &&
               arena->set_param_by_name(fxSlot, param, v0, v1, v2, v3, comps);
    }
    [[nodiscard]] inline float get(const char* fxName, const char* param, u8 lane = 0u) const noexcept {
        const u16 fxSlot = find(fxName);
        return (fxSlot != FxArena::kInvalidSlot)
            ? arena->get_param_f32(fxSlot, fnv1a_canon(param), lane) : 0.0f;
    }
    inline bool set_hook(u32 idx, u16 hookId) noexcept {
        const u16 fxSlot = at(idx);
        return (fxSlot != FxArena::kInvalidSlot) && arena->set_hook(fxSlot, hookId);
    }

    template <typename Fn>
    inline void for_each(Fn&& fn) const noexcept {
        if (arena && owner) arena->for_each_in(*owner, fn);
    }
};

} // namespace effect_catalog
} // namespace stockcut
