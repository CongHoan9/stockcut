// ============================================================================
// native/core/unit.h
// FIRST-CLASS UNIT (Block<4, 1>, 32B) & LAZY SIMD128 BUCKET ARENA
// ----------------------------------------------------------------------------
// Unified across Text (words/graphemes/lines), Image/Video (tiles), Path, Panel.
// txt::GlyphDyn aliases unit::Dyn directly (1 single 32B dynamic transform struct).
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "types.h"
#include "memory.h"
#include "ds.h"
#include "mask.h"
#include "ctrl.h"
#include "tensor.h"
#include "../property/block.h"
#include <bit>

namespace stockcut {

using Unit = Block<4, 1>;
static_assert(sizeof(Unit) == 32 && std::is_standard_layout_v<Unit> && std::is_trivially_copyable_v<Unit>);

namespace un_b {
    constexpr usize UKIND    = 0u;  // 4b  [0..3]   : 0=Text, 1=ImageTile, 2=VideoSlice, 3=PathSeg, 4=Child
    constexpr usize ACTIVE   = 4u;  // 1b
    constexpr usize VISIBLE  = 5u;  // 1b
    constexpr usize HAS_FX   = 6u;  // 1b
    constexpr usize GPU_FX   = 7u;  // 1b
    constexpr usize BLEND    = 8u;  // 1b
    constexpr usize SETTLED  = 9u;  // 1b
    constexpr usize FX_CNT   = 16u; // 8b  [16..23]
    constexpr usize OWNER    = 24u; // 16b [24..39]
    constexpr usize TAPE     = 40u; // 16b [40..55]
    constexpr usize BLEND_OP = 56u; // 4b  [56..59]
}

namespace un_r {
    constexpr usize SLICE    = 0u; // u32: lo16 = elemBegin, hi16 = elemEnd
    constexpr usize LINK     = 1u; // u32: lo16 = fxHead,    hi16 = gpuSchema
    constexpr usize START_MS = 2u; // float: startRelMs
    constexpr usize END_MS   = 3u; // float: endRelMs
}

namespace un {
    [[gnu::always_inline]] inline void init(Unit& u, u8 kind, u16 owner) noexcept {
        u.set_bit_word<0u>((static_cast<u64>(kind & 0xFu) << un_b::UKIND) |
                           (1ULL << un_b::ACTIVE) | (1ULL << un_b::VISIBLE) |
                           (static_cast<u64>(owner) << un_b::OWNER));
        u.set_active_word<0u>(0ULL);
        u.set_value<un_r::SLICE>(pack_u16(0u, 0u));
        u.set_value<un_r::LINK>(pack_u16(INVALID_U16, 0u));
        u.set_value<un_r::START_MS>(0.0f);
        u.set_value<un_r::END_MS>(0.0f);
    }

    [[nodiscard]] [[gnu::always_inline]] inline u8    kind(const Unit& u) noexcept       { return u.get_value<u8, un_b::UKIND, 4>(); }
    [[nodiscard]] [[gnu::always_inline]] inline bool  has_gpu(const Unit& u) noexcept    { return u.get_value<bool, un_b::GPU_FX, 1>(); }
    [[nodiscard]] [[gnu::always_inline]] inline bool  has_blend(const Unit& u) noexcept  { return u.get_value<bool, un_b::BLEND, 1>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u8    fx_cnt(const Unit& u) noexcept     { return u.get_value<u8, un_b::FX_CNT, 8>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   owner(const Unit& u) noexcept      { return u.get_value<u16, un_b::OWNER, 16>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   tape(const Unit& u) noexcept       { return u.get_value<u16, un_b::TAPE, 16>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u8    blend(const Unit& u) noexcept      { return u.get_value<u8, un_b::BLEND_OP, 4>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   begin(const Unit& u) noexcept      { return lo_u16(u.get_value<u32, un_r::SLICE>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   end(const Unit& u) noexcept        { return hi_u16(u.get_value<u32, un_r::SLICE>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   fx_head(const Unit& u) noexcept    { return lo_u16(u.get_value<u32, un_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u16   schema(const Unit& u) noexcept     { return hi_u16(u.get_value<u32, un_r::LINK>()); }
    [[nodiscard]] [[gnu::always_inline]] inline float start_ms(const Unit& u) noexcept   { return u.get_value<float, un_r::START_MS>(); }
    [[nodiscard]] [[gnu::always_inline]] inline float end_ms(const Unit& u) noexcept     { return u.get_value<float, un_r::END_MS>(); }

    [[gnu::always_inline]] inline void set_slice(Unit& u, u16 b, u16 e) noexcept         { u.set_value<un_r::SLICE>(pack_u16(b, e)); }
    [[gnu::always_inline]] inline void set_fx_head(Unit& u, u16 h) noexcept              { u.set_value<un_r::LINK>(pack_u16(h, schema(u))); }
    [[gnu::always_inline]] inline void set_schema(Unit& u, u16 s) noexcept {
        u.set_value<un_r::LINK>(pack_u16(fx_head(u), s));
        u.set_value<un_b::GPU_FX, 1>(s != 0u);
    }
    [[gnu::always_inline]] inline void set_fx_cnt(Unit& u, u8 c) noexcept {
        u.set_value<un_b::FX_CNT, 8>(c);
        u.set_value<un_b::HAS_FX, 1>(c != 0u);
    }
    [[gnu::always_inline]] inline void set_tape(Unit& u, u16 id) noexcept                { u.set_value<un_b::TAPE, 16>(id); }
    [[gnu::always_inline]] inline void set_blend(Unit& u, u8 op) noexcept {
        u.set_value<un_b::BLEND_OP, 4>(op);
        u.set_value<un_b::BLEND, 1>(op != 0u);
    }
    [[gnu::always_inline]] inline void set_timing(Unit& u, float sMs, float eMs) noexcept {
        u.set_value<un_r::START_MS>(sMs);
        u.set_value<un_r::END_MS>(eMs);
    }

    [[gnu::always_inline]] inline void set_uv(Unit& u, float u0, float v0, float u1, float v1) noexcept {
        const auto q = [](float f) noexcept -> u16 {
            return static_cast<u16>(clamp(f, 0.0f, 1.0f) * 65535.0f + 0.5f);
        };
        u.set_active_word<0u>(static_cast<u64>(pack_u16(q(u0), q(v0))) |
                              (static_cast<u64>(pack_u16(q(u1), q(v1))) << 32));
    }
    [[gnu::always_inline]] inline void get_uv(const Unit& u, float& u0, float& v0, float& u1, float& v1) noexcept {
        constexpr float kInv = 1.0f / 65535.0f;
        const u64 w  = u.get_active_word<0u>();
        const u32 lo = static_cast<u32>(w & 0xFFFFFFFFULL);
        const u32 hi = static_cast<u32>(w >> 32);
        u0 = static_cast<float>(lo_u16(lo)) * kInv;
        v0 = static_cast<float>(hi_u16(lo)) * kInv;
        u1 = static_cast<float>(lo_u16(hi)) * kInv;
        v1 = static_cast<float>(hi_u16(hi)) * kInv;
    }
} // namespace un

namespace unit {

// Soft initial slab sizes (dynamic MultiArray<T[], N> grows seamlessly -> 0 hard 256-slot cap!)
constexpr u32 INIT_UNITS     = 128u;
constexpr u32 INIT_RULES     = 64u;
constexpr u32 INIT_BUCKETS   = 64u;
constexpr u32 INIT_SOA_LANES = 128u;

constexpr u16 BK_CONTIGUOUS = 1u << 0; // order[k] == k for all k in [0..count)

// Slot::flags bits (Temporal Settle Horizon + Capabilities)
namespace sf {
    constexpr u8 EMITTED    = 1u << 0;
    constexpr u8 HAS_DYN    = 1u << 1;
    constexpr u8 HAS_BLEND  = 1u << 2;
    constexpr u8 HAS_GPU    = 1u << 3;
    constexpr u8 CAN_SETTLE = 1u << 4; // Every dynamic bucket has finite settle horizon (0 audio/now/periodic)
    constexpr u8 SETTLED    = 1u << 5; // Converged at/past maxSettleMs -> 0ns skip until backward scrub!
    constexpr u8 EVALED     = 1u << 6; // lastEvalMs is valid
}

// Dyn::flags bit layout (32-bit, shared 1:1 with txt::GlyphDyn)
namespace dyn_f {
    constexpr u32 COLOR    = 1u << 0; // bit 0
    constexpr u32 XFORM    = 1u << 1; // bit 1
    constexpr u32 GPU      = 1u << 2; // bit 2
    constexpr u32 BLEND    = 1u << 3; // bit 3
    constexpr u32 BLEND_SH = 4u;      // 4b  [4..7]
    constexpr u32 TAPE_SH  = 8u;      // 12b [8..19]
    constexpr u32 SCH_SH   = 20u;     // 12b [20..31]
}

// Anonymous 16B unit authoring metadata:
//   [0] = pack_u16(idx, count), [1] = pack_u16(line, sub), [2] = bit(cx), [3] = bit(cy)
using Meta = MultiArray<u32, 4>;
static_assert(sizeof(Meta) == 16 && std::is_standard_layout_v<Meta>);

[[nodiscard]] [[gnu::always_inline]] inline Meta make_meta(
    u16 idx, u16 count, u16 line, u16 sub, float cx, float cy
) noexcept {
    return Meta{ {
        pack_u16(idx, count),
        pack_u16(line, sub),
        std::bit_cast<u32>(cx),
        std::bit_cast<u32>(cy)
    } };
}
[[nodiscard]] [[gnu::always_inline]] inline u16   meta_line(const Meta& m) noexcept { return lo_u16(m[1]); }
[[nodiscard]] [[gnu::always_inline]] inline float meta_cx(const Meta& m) noexcept   { return std::bit_cast<float>(m[2]); }
[[nodiscard]] [[gnu::always_inline]] inline float meta_cy(const Meta& m) noexcept   { return std::bit_cast<float>(m[3]); }

struct alignas(32) Dyn {
    float dx;
    float dy;
    float sx;
    float sy;
    float rot;
    float alpha;
    u32   color;
    u32   flags; // dyn_f::*

    [[nodiscard]] static constexpr Dyn identity() noexcept {
        return Dyn{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0u, 0u };
    }
    [[nodiscard]] constexpr u8  blend()    const noexcept { return static_cast<u8>((flags >> dyn_f::BLEND_SH) & 0xFu); }
    [[nodiscard]] constexpr u16 tape_off() const noexcept { return static_cast<u16>((flags >> dyn_f::TAPE_SH) & 0xFFFu); }
    [[nodiscard]] constexpr u16 schema()   const noexcept { return static_cast<u16>((flags >> dyn_f::SCH_SH) & 0xFFFu); }
    constexpr void set_blend(u8 op) noexcept {
        flags = (flags & ~(0xFu << dyn_f::BLEND_SH)) | ((static_cast<u32>(op) & 0xFu) << dyn_f::BLEND_SH);
        if (op != 0u) flags |= dyn_f::BLEND;
    }
    constexpr void set_gpu(u16 sid, u16 off) noexcept {
        flags = (flags & 0xFFu) |
                ((static_cast<u32>(off) & 0xFFFu) << dyn_f::TAPE_SH) |
                ((static_cast<u32>(sid) & 0xFFFu) << dyn_f::SCH_SH);
        if (sid != 0u) flags |= dyn_f::GPU;
    }
};
static_assert(sizeof(Dyn) == 32 && std::is_standard_layout_v<Dyn>);

// split: 0=Whole, 1=Word, 2=Char(Grapheme), 3=Line, 4=GridNxM, 5=PathSeg (0 switch, O(1) LUT!)
consteval MultiArray<u64, 32> build_split_lut() noexcept {
    constexpr MultiArray<u64, 12> kEntries = {{
        (static_cast<u64>(ctrl_hash("word"))     << 32) | 1ULL,
        (static_cast<u64>(ctrl_hash("words"))    << 32) | 1ULL,
        (static_cast<u64>(ctrl_hash("char"))     << 32) | 2ULL,
        (static_cast<u64>(ctrl_hash("chars"))    << 32) | 2ULL,
        (static_cast<u64>(ctrl_hash("grapheme")) << 32) | 2ULL,
        (static_cast<u64>(ctrl_hash("line"))     << 32) | 3ULL,
        (static_cast<u64>(ctrl_hash("lines"))    << 32) | 3ULL,
        (static_cast<u64>(ctrl_hash("grid"))     << 32) | 4ULL,
        (static_cast<u64>(ctrl_hash("tile"))     << 32) | 4ULL,
        (static_cast<u64>(ctrl_hash("tiles"))    << 32) | 4ULL,
        (static_cast<u64>(ctrl_hash("seg"))      << 32) | 5ULL,
        (static_cast<u64>(ctrl_hash("subpath"))  << 32) | 5ULL
    }};
    MultiArray<u64, 32> tbl{};
    for (usize i = 0u; i < 12u; ++i) {
        const u32 h = static_cast<u32>(kEntries[i] >> 32);
        u32 idx = (h ^ (h >> 16)) & 31u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 31u;
        tbl[idx] = kEntries[i] | 0x100ULL;
    }
    return tbl;
}
inline constexpr MultiArray<u64, 32> kSplitLut = build_split_lut();

[[nodiscard]] constexpr u8 parse_split(const char* s) noexcept {
    if (!s || !s[0]) return 0u;
    const u32 h = ctrl_hash(s);
    u32 idx = (h ^ (h >> 16)) & 31u;
    for (;;) {
        const u64 e = kSplitLut[idx];
        if (e == 0ULL) return 0u;
        if (static_cast<u32>(e >> 32) == h) return static_cast<u8>(e & 0xFFu);
        idx = (idx + 1u) & 31u;
    }
}
static_assert(parse_split("word") == 1u && parse_split("grapheme") == 2u && parse_split("subpath") == 5u,
              "kSplitLut compile-time verification");

struct alignas(32) Rule {
    u16   whenTape;
    u16   cpuTape;
    u16   gpuSchema;
    u16   fxSlot;
    float staggerMs;
    float durMs;
    float settleMs;
    u8    blend;
    u8    split;
    u8    gridX;
    u8    gridY;
    u16   padPx;
    u16   flags;    // bit 0 = custom timing
    u32   ruleHash; // Pre-baked rule signature (zero dead padding!)
};
static_assert(sizeof(Rule) == 32 && std::is_standard_layout_v<Rule>);

struct alignas(16) Bucket {
    u16 tape;
    u16 fxSlot;
    u32 orderBegin;
    u32 packBegin; // 4-aligned contiguous offset into SoA channels (16B aligned for v128.load!)
    u16 count;
    u16 flags;     // BK_CONTIGUOUS
};
static_assert(sizeof(Bucket) == 16 && alignof(Bucket) == 16);

struct alignas(32) Slot {
    u32   begin;       //  0.. 3
    u16   count;       //  4.. 5
    u16   ruleBegin;   //  6.. 7
    u8    ruleCount;   //  8
    u8    split;       //  9
    u8    gridX;       // 10
    u8    gridY;       // 11
    u16   bucketBegin; // 12..13
    u8    bucketCount; // 14
    u8    flags;       // 15 : sf::*
    float maxSettleMs; // 16..19 : Temporal Settle Horizon (valid when sf::CAN_SETTLE)
    float staggerMs;   // 20..23
    float durMs;       // 24..27
    float lastEvalMs;  // 28..31 : Temporal Moment cache (valid when sf::EVALED)
};
static_assert(sizeof(Slot) == 32);

class Arena {
public:
    // O(1) Quantum-Entangled Clear: clearing bitboards invalidates all slots without memset!
    inline void clear() noexcept {
        unitsBB_.clear();
        rulesBB_.clear();
        unitUsed_ = ruleUsed_ = bucketUsed_ = orderUsed_ = packUsed_ = 0u;
        ++epoch_;
    }

    inline void clear_slot(u32 slot) noexcept {
        if (unitsBB_.test_bit(slot) || rulesBB_.test_bit(slot)) {
            unitsBB_.clear_bit(slot);
            rulesBB_.clear_bit(slot);
            ++epoch_;
        }
    }

    // Mask Inf: unbounded slots, 1-check Quantum Entanglement (bit==1 ==> slot < slots_.capacity())
    [[nodiscard]] [[gnu::always_inline]] inline bool has(u32 slot) const noexcept       { return unitsBB_.test_bit(slot); }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_rules(u32 slot) const noexcept { return rulesBB_.test_bit(slot); }
    [[nodiscard]] [[gnu::always_inline]] inline bool any() const noexcept               { return unitsBB_.any(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32  epoch() const noexcept             { return epoch_; }

    inline bool add_rule(u32 slot, const Rule& r) noexcept {
        if (slot >= slots_.capacity()) [[unlikely]] slots_.ensure_zeroed(slot + 1u);
        if (ruleUsed_ >= rules_.capacity()) [[unlikely]] rules_.ensure_zeroed(ruleUsed_ + 1u);
        Slot& sd = slots_[slot];
        if (!rulesBB_.test_bit(slot) && !unitsBB_.test_bit(slot)) sd = Slot{};
        if (!rulesBB_.test_bit(slot) || sd.ruleCount == 0u) {
            sd.ruleBegin = static_cast<u16>(ruleUsed_);
            sd.ruleCount = 0u;
            sd.split     = r.split;
            sd.gridX     = r.gridX;
            sd.gridY     = r.gridY;
            sd.staggerMs = r.staggerMs;
            sd.durMs     = r.durMs;
        } else {
            if (static_cast<u32>(sd.ruleBegin) + sd.ruleCount != ruleUsed_) return false;
            if (sd.split == 0u && r.split != 0u) { sd.split = r.split; sd.gridX = r.gridX; sd.gridY = r.gridY; }
            if (sd.staggerMs <= 0.0f && r.staggerMs > 0.0f) sd.staggerMs = r.staggerMs;
            if (sd.durMs <= 0.0f && r.durMs > 0.0f) sd.durMs = r.durMs;
        }
        Rule baked = r;
        baked.ruleHash = (static_cast<u32>(r.whenTape) << 16u) ^ static_cast<u32>(r.cpuTape) ^
                         (static_cast<u32>(r.gpuSchema) * 2654435761u) ^ (static_cast<u32>(r.blend) << 24u);
        rules_[ruleUsed_++] = baked;
        if (sd.ruleCount < 255u) ++sd.ruleCount;
        rulesBB_.set_bit(slot, true);
        return true;
    }

    inline bool begin_emit(u32 slot, u32 cap) noexcept {
        if (cap == 0u) return false;
        if (slot >= slots_.capacity()) [[unlikely]] slots_.ensure_zeroed(slot + 1u);
        const u32 padded = (cap + 3u) & ~3u;
        const u32 needed = unitUsed_ + padded;
        if (needed > units_.capacity()) [[unlikely]] {
            units_.ensure_zeroed(needed);
            metas_.ensure_zeroed(needed);
            dyn_.ensure_capacity(needed, Dyn::identity());
        }
        Slot& sd = slots_[slot];
        if (!rulesBB_.test_bit(slot) && !unitsBB_.test_bit(slot)) sd = Slot{};
        sd.begin       = unitUsed_;
        sd.count       = 0u;
        sd.bucketBegin = 0u;
        sd.bucketCount = 0u;
        sd.maxSettleMs = 0.0f;
        sd.lastEvalMs  = 0.0f;
        sd.flags       = 0u;
        for (u32 i = 0u; i < padded; ++i) {
            dyn_[unitUsed_ + i] = Dyn::identity();
        }
        unitUsed_ = needed;
        if (!unitsBB_.test_bit(slot)) {
            unitsBB_.set_bit(slot, true); // Entangle slot immediately so slot_mut(slot) succeeds during emit!
            ++epoch_;
        }
        return true;
    }

    inline Unit* push(u32 slot, const Unit& u, const Meta& m, u32& outIdx) noexcept {
        if (!unitsBB_.test_bit(slot)) return nullptr;
        Slot& sd = slots_[slot];
        const u32 gi = sd.begin + sd.count;
        if (gi >= unitUsed_) return nullptr;
        units_[gi] = u;
        metas_[gi] = m;
        dyn_[gi]   = Dyn::identity();
        outIdx     = sd.count++;
        return &units_[gi];
    }

    inline void finalize(u32 slot) noexcept {
        if (!unitsBB_.test_bit(slot)) return;
        Slot& sd = slots_[slot];
        const u32 cnt = sd.count;
        if (cnt == 0u) { unitsBB_.clear_bit(slot); return; }

        const float invMax = (cnt > 1u) ? (1.0f / static_cast<float>(cnt - 1u)) : 0.0f;
        bool hasDyn = false, hasBlend = false, hasGpu = false;

        for (u32 i = 0u; i < cnt; ++i) {
            const u32 gi = sd.begin + i;
            const Unit& u = units_[gi];
            Meta& m = metas_[gi];
            m[0] = pack_u16(static_cast<u16>(i), static_cast<u16>(cnt));

            Dyn& dy = dyn_[gi];
            if (un::has_blend(u)) { dy.set_blend(un::blend(u)); hasBlend = true; }
            if (un::has_gpu(u))   { dy.set_gpu(un::schema(u), 0u); hasGpu = true; }
            if (un::tape(u) != 0u) hasDyn = true;
        }

        // Group identical (tape, fxHead) pairs into homogeneous 32B/64B-aligned contiguous 8-lane SoA buckets
        sd.bucketBegin = static_cast<u16>(bucketUsed_);
        sd.bucketCount = 0u;
        u16 sTape[16], sFx[16], sCnt[16];
        u32 uniq = 0u;
        for (u32 i = 0u; i < cnt; ++i) {
            const Unit& u = units_[sd.begin + i];
            const u16 tid = un::tape(u);
            if (tid == 0u) continue;
            const u16 fxs = un::fx_head(u);
            u32 f = uniq;
            for (u32 b = 0u; b < uniq; ++b) {
                if (sTape[b] == tid && sFx[b] == fxs) { f = b; break; }
            }
            if (f == uniq && uniq < 16u) { sTape[uniq] = tid; sFx[uniq] = fxs; sCnt[uniq++] = 1u; }
            else if (f < uniq) ++sCnt[f];
        }
        for (u32 b = 0u; b < uniq; ++b) {
            const u32 padded = (sCnt[b] + 7u) & ~7u;
            if (bucketUsed_ >= buckets_.capacity()) [[unlikely]] buckets_.ensure_zeroed(bucketUsed_ + 1u);
            if (orderUsed_ + sCnt[b] > order_.capacity()) [[unlikely]] order_.ensure_zeroed(orderUsed_ + sCnt[b]);
            const u32 needPack = packUsed_ + padded;
            soa_.ensure(needPack);
            const u32 pBase = packUsed_;
            Bucket& bk = buckets_[bucketUsed_++];
            bk = Bucket{ sTape[b], sFx[b], orderUsed_, pBase, 0u, 0u };
            bool contiguous = true;
            u32 k = 0u;
            for (u32 i = 0u; i < cnt; ++i) {
                const u32 gi = sd.begin + i;
                const Unit& u = units_[gi];
                if (un::tape(u) != sTape[b] || un::fx_head(u) != sFx[b]) continue;
                if (i != k) contiguous = false;
                order_[orderUsed_++] = static_cast<u16>(i);
                const Meta& m = metas_[gi];
                const u32 pi = pBase + k;
                soa_.at<0>(pi) = static_cast<float>(i);
                soa_.at<1>(pi) = static_cast<float>(i) * invMax;
                soa_.at<2>(pi) = un::start_ms(u) * 0.001f;
                const float dMs = un::end_ms(u) - un::start_ms(u);
                soa_.at<3>(pi) = (dMs > 0.0f) ? (dMs * 0.001f) : 0.0f;
                soa_.at<4>(pi) = meta_cx(m);
                soa_.at<5>(pi) = meta_cy(m);
                soa_.at<6>(pi) = static_cast<float>(meta_line(m));
                const u32 h = murmur3_fmix32((slot + 1u) * 73856093u ^ (i + 1u) * 19349663u);
                soa_.at<7>(pi) = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
                ++k;
            }
            // Pad tail lanes to 8-wide SIMD128 boundary by repeating last valid lane (0 NaN, 0 OOB)
            if (k > 0u) {
                soa_.splat_tail(pBase + k, pBase + padded, pBase + k - 1u);
            }
            bk.count = static_cast<u16>(k);
            bk.flags = contiguous ? BK_CONTIGUOUS : 0u;
            packUsed_ = needPack;
            ++sd.bucketCount;
        }
        const u8 keepSettle = static_cast<u8>(sd.flags & sf::CAN_SETTLE);
        sd.flags = static_cast<u8>(
            sf::EMITTED | (hasDyn ? sf::HAS_DYN : 0u) | (hasBlend ? sf::HAS_BLEND : 0u) |
            (hasGpu ? sf::HAS_GPU : 0u) | keepSettle);
        unitsBB_.set_bit(slot, true);
    }

    // Temporal Settle Horizon ("Khoanh khac"): 0ns skip when paused or converged beyond maxSettleMs!
    inline void set_horizon(u32 slot, float settleMs, bool canSettle) noexcept {
        if (!unitsBB_.test_bit(slot)) return;
        Slot& sd = slots_[slot];
        sd.maxSettleMs = settleMs;
        if (canSettle && settleMs > 0.0f) sd.flags |= sf::CAN_SETTLE;
        else sd.flags &= static_cast<u8>(~(sf::CAN_SETTLE | sf::SETTLED));
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool can_skip_eval(u32 slot, float localMs, bool hasLiveExtDep) const noexcept {
        if (hasLiveExtDep || !unitsBB_.test_bit(slot)) return false;
        const Slot& sd = slots_[slot];
        if (!(sd.flags & sf::EVALED)) return false;
        if (localMs == sd.lastEvalMs) return true;
        return ((sd.flags & sf::SETTLED) != 0u) && (localMs >= sd.maxSettleMs);
    }
    [[gnu::always_inline]] inline void commit_eval(u32 slot, float localMs) noexcept {
        Slot& sd = slots_[slot];
        sd.lastEvalMs = localMs;
        sd.flags |= sf::EVALED;
        if ((sd.flags & sf::CAN_SETTLE) && localMs >= sd.maxSettleMs) sd.flags |= sf::SETTLED;
        else sd.flags &= static_cast<u8>(~sf::SETTLED);
    }

    [[nodiscard]] [[gnu::always_inline]] inline const Slot* slot(u32 s) const noexcept {
        return (unitsBB_.test_bit(s) || rulesBB_.test_bit(s)) ? &slots_[s] : nullptr;
    }
    [[nodiscard]] [[gnu::always_inline]] inline Slot* slot_mut(u32 s) noexcept {
        return (unitsBB_.test_bit(s) || rulesBB_.test_bit(s)) ? &slots_[s] : nullptr;
    }
    [[nodiscard]] inline const Rule*   rules(u32 b)      const noexcept { return rules_.data() ? (rules_.data() + b) : nullptr; }
    [[nodiscard]] inline const Unit*   units(u32 b = 0u) const noexcept { return units_.data() ? (units_.data() + b) : nullptr; }
    [[nodiscard]] inline const Dyn*    dyn(u32 b = 0u)   const noexcept { return dyn_.data() ? (dyn_.data() + b) : nullptr; }
    [[nodiscard]] inline Dyn*          dyn_mut(u32 b=0u)       noexcept { return dyn_.data() ? (dyn_.data() + b) : nullptr; }
    [[nodiscard]] inline const Bucket* buckets(u32 b=0u) const noexcept { return buckets_.data() ? (buckets_.data() + b) : nullptr; }
    [[nodiscard]] inline const u16*    order(u32 b = 0u) const noexcept { return order_.data() ? (order_.data() + b) : nullptr; }

    [[nodiscard]] inline const float*  soa_idx(u32 b)    const noexcept { return soa_.data<0>() + b; }
    [[nodiscard]] inline const float*  soa_norm(u32 b)   const noexcept { return soa_.data<1>() + b; }
    [[nodiscard]] inline const float*  soa_start(u32 b)  const noexcept { return soa_.data<2>() + b; }
    [[nodiscard]] inline const float*  soa_dur(u32 b)    const noexcept { return soa_.data<3>() + b; }
    [[nodiscard]] inline const float*  soa_cx(u32 b)     const noexcept { return soa_.data<4>() + b; }
    [[nodiscard]] inline const float*  soa_cy(u32 b)     const noexcept { return soa_.data<5>() + b; }
    [[nodiscard]] inline const float*  soa_line(u32 b)   const noexcept { return soa_.data<6>() + b; }
    [[nodiscard]] inline const float*  soa_seed(u32 b)   const noexcept { return soa_.data<7>() + b; }

private:
    // --- CACHELINE 0: HOT EPOCH & QUANTUM-ENTANGLED SLOT BITBOARDS ---
    u32 unitUsed_ = 0u, ruleUsed_ = 0u, bucketUsed_ = 0u, orderUsed_ = 0u, packUsed_ = 0u, epoch_ = 1u;
    DefaultSlotMask                      unitsBB_;
    DefaultSlotMask                      rulesBB_;

    // --- HOT RUNTIME SLABS (64B-aligned dynamic MultiArray + FloatTensor<8>!) ---
    MultiArray<Slot[], 64>               slots_;
    MultiArray<Dyn[], INIT_UNITS>        dyn_;
    MultiArray<Bucket[], INIT_BUCKETS>   buckets_;
    MultiArray<u16[], INIT_UNITS>        order_;
    FloatTensor<8, INIT_SOA_LANES>       soa_;
    // --- COLD AUTHORING SLABS (isolated from 60 FPS hot working set) ---
    MultiArray<Rule[], INIT_RULES>       rules_;
    MultiArray<Unit[], INIT_UNITS>       units_;
    MultiArray<Meta[], INIT_UNITS>       metas_;
};

} // namespace unit
} // namespace stockcut
