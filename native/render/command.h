// ============================================================================
// CoreEngine - Pure Physical SoA QuadStream (Zero 64B AoS QuadCommand, Zero Shadow State)
// ----------------------------------------------------------------------------
// Holistic Data-Oriented Design (SSOT — 6 Dedicated SoA Planes):
//   Plane 0: rect4_[]  (Vec4f, 16B/quad, 4/CL): [quadX, quadY, quadW, quadH]
//   Plane 1: xform4_[] (Vec4f, 16B/quad, 4/CL): [pivotX, pivotY, rotRad, 0]
//            (0 WRITES on PATCH_DIRECT when rotRad == 0 -> R(0) = Identity!)
//   Plane 2: color4_[] (Vec4f, 16B/quad, 4/CL): [red, green, blue, alpha]
//            (0 WRITES on PATCH_DIRECT when alpha unchanged!)
//   Plane 3: meta_[]   (QuadMeta, 8B/quad, 8/CL): {slot, glyphSlot, opCode, renderMode, visible, textBgFlag}
//   Plane 4: flags_[]  (u8,  1B/quad, 16/v128_t, 16B zero-padded): QuadCmdFlag SSOT
//   Plane 5: texIds_[] (u32, 4B/quad,  4/v128_t, 16B zero-padded): Texture handle SSOT
//
// Stream-wide reductions (`stream_caps_mask()`, `stream_aux_mask()`) are pure
// const SIMD128 reductions directly over flags_[] & texIds_[] — ZERO shadow state!
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"
#include "calc.h"
#include "timeline/position.h"
#include <cmath>
#include <cstring>

namespace stockcut {

enum QuadCmdFlag : u16 {
    QCMD_NONE        = 0u,
    QCMD_FLOW_TEXT   = 1u << 0, // Unified TextFlow autonomous spans
    QCMD_HAS_UNITS   = 1u << 1, // Slot has unit::Arena GridNxM / Unit decomposition
    QCMD_HAS_SPEC    = 1u << 2, // Slot has Specs GPU Spec (shader, cancel, or auxMask)
    QCMD_HW_BLEND    = 1u << 3, // Slot has non-Normal Hardware Blend (Spec::hw_blend())
    QCMD_OPAQUE      = 1u << 4, // Pre-validated opaque candidate (no Spec/Units/SurfaceCut, alpha>=0.999)
    QCMD_NO_PULL     = 1u << 5, // Pre-validated UnifiedPull exclusion (Text / Backdrop FBO / gridN>1 / Units / Surface)
    QCMD_HAS_SURFACE = 1u << 6, // Per-quad flags_[]: Slot owns CSS Surface (border/radius/shadow/clip/mask/fit)
    QFLAG_PURE_BOX   = 1u << 7, // Per-quad flags_[]: pure-AABB moving texture quad (16B-only rect4_ PATCH_DIRECT!)
    QCMD_ROOT_FOLDED = 1u << 8, // Stream-level: quad[0] is fullscreen opaque ROOT_SLOT_SENTINEL solid color
    QCMD_MULTI_TEX   = 1u << 9, // Stream-level: >= 2 distinct non-zero textureIds in texIds_[]
    QCMD_HAS_PROJ    = 1u << 10 // Stream-level: >= 1 quad has a Projective-stage Spec (Central Projection)
};

struct AlwaysNonOpaqueTex {
    [[nodiscard]] constexpr bool operator()(u32) const noexcept { return false; }
};

// Compact 8-byte Cold/Structural Quad Metadata (8 quads / 1 L1 cacheline, 0B dead padding!)
struct alignas(8) QuadMeta {
    u16 slot;       // 0..1: Position slot (0..63+) or ROOT_SLOT_SENTINEL
    u16 glyphSlot;  // 2..3: GlyphRun index (1..64, Text only)
    u8  opCode;     // 4:    CMD_DRAW_* or CMD_SENTINEL_END
    u8  renderMode; // 5:    QUAD_MODE_*
    u8  visible;    // 6:    Viewport visibility flag (0 or 1)
    u8  textBgFlag; // 7:    1 if CMD_DRAW_TEXT has non-transparent background color (0 for all non-text)
};
static_assert(sizeof(QuadMeta) == 8 && alignof(QuadMeta) == 8 &&
              std::is_standard_layout_v<QuadMeta> && std::is_trivially_copyable_v<QuadMeta>,
              "QuadMeta must be exactly 8 bytes (8 quads / cacheline, 0 padding)");

// Non-owning read-only SoA plane bundle passed to Renderer / Policies (zero AoS copy)
struct QuadPlanes {
    const Vec4f*    rect4;
    const Vec4f*    xform4;
    const Vec4f*    color4;
    const QuadMeta* meta;
    const u8*       flags;
    const u32*      texIds;

    [[nodiscard]] [[gnu::always_inline]] inline Rect<float> viewport_aabb(u32 idx) const noexcept {
        const Vec4f& r = rect4[idx];
        const Vec4f& x = xform4[idx];
        if (__builtin_expect(x.z != 0.0f, 0)) {
            const float radius = (r.z + r.w) * 0.5f; // Manhattan Radius Bound O(1) - Zero sqrt
            return {x.x - radius, x.y - radius, x.x + radius, x.y + radius};
        }
        return {r.x, r.y, r.x + r.z, r.y + r.w};
    }
};

enum class QuadGen : u8 {
    STATIC_REUSE  = 0u, // Identical regime & 0 dirty visual -> return count_ immediately
    PATCH_DIRECT  = 1u, // Same regime, 0 text/bg, all dirty slots in lastEmittedBB_ -> 16B-only rect4 patch!
    PATCH_GENERAL = 2u, // Same regime with text/bg or newly visible slot -> full in-place check & patch
    FULL_REBUILD  = 3u, // Regime/viewport transition or dirty opaque bg -> rebuild Z-order stream
    REGIME_PLAN   = 4u, // Direct-indexed O(1) RegimeQuadPlan hit -> 0 bitboard ops, 0 Z-sort, inline SoA restore!
};

class alignas(64) QuadStream {
public:
    static constexpr u32 CAPACITY = MAX_DISPLAY_COMMANDS;
    static constexpr u32 REGIME_PLAN_CAP = 256u;

    using SlotMask = Mask<u64[], ((MAX_TIMELINE_SLOTS + 63u) / 64u)>;

    inline void reset() noexcept {
        count_ = 0;
        culledCount_ = 0;
        regimePlanHits_ = 0u;
        lastPosPtr_ = nullptr;
        lastRegimeToken_ = 0ULL;
        lastTopologyEpoch_ = INVALID_U32;
        lastSpecsEpoch_ = 0u;
        lastUnitsEpoch_ = 0u;
        lastHasActiveText_ = false;
        lastHasBgCandidate_ = false;
        lastFullMasksValid_ = false;
        lastRegimeId_ = INVALID_U32;
        lastActiveHash_ = 0ULL;
        regimePlanPosPtr_ = nullptr;
        bakedCmdUsed_ = 0u;
        ++curPlanGen_;
        if (curPlanGen_ == 0u) curPlanGen_ = 1u;
        ensure_stream_capacity(64u);
        write_sentinel(0u);
        clear_soa_tail(0u);
    }

    [[nodiscard]] inline bool has_sentinel() const noexcept {
        return meta_.capacity() > count_ && meta_[count_].opCode == static_cast<u8>(CMD_SENTINEL_END);
    }

    [[nodiscard]] inline u32 count() const noexcept { return count_; }
    [[nodiscard]] inline u32 culled_count() const noexcept { return culledCount_; }
    [[nodiscard]] inline u32 regime_plan_hits() const noexcept { return regimePlanHits_; }
    [[nodiscard]] inline const Vec4f*    rect4_data() const noexcept { return rect4_.data(); }
    [[nodiscard]] inline const Vec4f*    xform4_data() const noexcept { return xform4_.data(); }
    [[nodiscard]] inline const Vec4f*    color4_data() const noexcept { return color4_.data(); }
    [[nodiscard]] inline const QuadMeta* meta_data() const noexcept { return meta_.data(); }
    [[nodiscard]] inline const u8*       flags_data() const noexcept { return flags_.data(); }
    [[nodiscard]] inline const u32*      tex_ids_data() const noexcept { return texIds_.data(); }
    [[nodiscard]] inline const Vec4f&    rect4_at(u32 idx) const noexcept { return rect4_[idx]; }
    [[nodiscard]] inline const Vec4f&    xform4_at(u32 idx) const noexcept { return xform4_[idx]; }
    [[nodiscard]] inline const Vec4f&    color4_at(u32 idx) const noexcept { return color4_[idx]; }
    [[nodiscard]] inline const QuadMeta& meta_at(u32 idx) const noexcept { return meta_[idx]; }
    [[nodiscard]] inline u8              flag_at(u32 idx) const noexcept { return flags_[idx]; }
    [[nodiscard]] inline u32             tex_id_at(u32 idx) const noexcept { return texIds_[idx]; }
    [[nodiscard]] inline QuadPlanes      planes() const noexcept {
        return QuadPlanes{ rect4_.data(), xform4_.data(), color4_.data(), meta_.data(), flags_.data(), texIds_.data() };
    }
    [[nodiscard]] inline Rect<float> viewport_aabb(u32 idx) const noexcept {
        return planes().viewport_aabb(idx);
    }

    // Pure SIMD128 Reduction directly over SoA ground truth (flags_[] & texIds_[]) — ZERO shadow state!
    [[nodiscard]] inline u16 stream_caps_mask() const noexcept {
        const u32 n = count_;
        if (n == 0u) return 0u;
        const u8*  const fl  = flags_.data();
        const u32* const tex = texIds_.data();
#if defined(__wasm_simd128__)
        v128_t accF = wasm_i32x4_splat(0);
        for (u32 i = 0u; i < n; i += 16u) {
            accF = wasm_v128_or(accF, wasm_v128_load(fl + i));
        }
        accF = wasm_v128_or(accF, wasm_i64x2_shuffle(accF, accF, 1, 0));
        const u64 f64 = static_cast<u64>(wasm_i64x2_extract_lane(accF, 0));
        const u32 f32 = static_cast<u32>(f64 | (f64 >> 32));
        const u32 f16 = f32 | (f32 >> 16);
        u16 caps = static_cast<u16>((f16 | (f16 >> 8)) & 0x7Fu);

        const v128_t vZero = wasm_i32x4_splat(0);
        const v128_t vAllF = wasm_i32x4_splat(-1);
        v128_t vMin = vAllF;
        v128_t vMax = vZero;
        for (u32 i = 0u; i < n; i += 4u) {
            const v128_t vt = wasm_v128_load(tex + i);
            const v128_t nz = wasm_i32x4_ne(vt, vZero);
            vMin = wasm_u32x4_min(vMin, wasm_v128_bitselect(vt, vAllF, nz));
            vMax = wasm_u32x4_max(vMax, vt);
        }
        vMin = wasm_u32x4_min(vMin, wasm_i32x4_shuffle(vMin, vMin, 2, 3, 0, 1));
        vMin = wasm_u32x4_min(vMin, wasm_i32x4_shuffle(vMin, vMin, 1, 0, 3, 2));
        vMax = wasm_u32x4_max(vMax, wasm_i32x4_shuffle(vMax, vMax, 2, 3, 0, 1));
        vMax = wasm_u32x4_max(vMax, wasm_i32x4_shuffle(vMax, vMax, 1, 0, 3, 2));
        const u32 minTex = static_cast<u32>(wasm_i32x4_extract_lane(vMin, 0));
        const u32 maxTex = static_cast<u32>(wasm_i32x4_extract_lane(vMax, 0));
        if (minTex < maxTex) caps |= static_cast<u16>(QCMD_MULTI_TEX);
#else
        u16 caps = 0u;
        u32 minTex = 0xFFFFFFFFu;
        u32 maxTex = 0u;
        for (u32 i = 0u; i < n; ++i) {
            caps |= static_cast<u16>(fl[i]);
            const u32 t = tex[i];
            if (t != 0u) {
                if (t < minTex) minTex = t;
                if (t > maxTex) maxTex = t;
            }
        }
        caps &= 0x7Fu;
        if (minTex < maxTex) caps |= static_cast<u16>(QCMD_MULTI_TEX);
#endif
        if ((caps & QCMD_HAS_SPEC) != 0u && Specs::get().any_project()) [[unlikely]] {
            const auto& specs = Specs::get();
            const QuadMeta* const mt = meta_.data();
            for (u32 i = 0u; i < n; ++i) {
                if ((fl[i] & QCMD_HAS_SPEC) != 0u && specs.at_unchecked(mt[i].slot).has_project()) {
                    caps |= static_cast<u16>(QCMD_HAS_PROJ);
                    break;
                }
            }
        }
        const QuadMeta& m0 = meta_[0];
        if (m0.renderMode == QUAD_MODE_COLOR &&
            (fl[0] & (QCMD_OPAQUE | QCMD_HAS_SPEC | QCMD_HW_BLEND | QCMD_HAS_UNITS | QCMD_HAS_SURFACE)) == QCMD_OPAQUE &&
            (m0.slot == ROOT_SLOT_SENTINEL ||
             (lastWidth_ > 0u && lastHeight_ > 0u &&
              xform4_[0].z == 0.0f &&
              rect4_[0].x <= 0.0f && rect4_[0].y <= 0.0f &&
              (rect4_[0].x + rect4_[0].z) >= static_cast<float>(lastWidth_) &&
              (rect4_[0].y + rect4_[0].w) >= static_cast<float>(lastHeight_)))) {
            caps |= static_cast<u16>(QCMD_ROOT_FOLDED);
        }
        return caps;
    }

    // Pure SIMD128 Reduction directly over SoA flags_[] (QCMD_HAS_SPEC bit) — ZERO shadow state, ZERO extra bitboard!
    [[nodiscard]] inline u64 stream_aux_mask() const noexcept {
        const auto& specs = Specs::get();
        if (__builtin_expect(!specs.any(), 1)) return 0ULL;
        const u32 n = count_;
        const u8* const fl = flags_.data();
        const QuadMeta* const mt = meta_.data();
        u64 aux = 0ULL;
#if defined(__wasm_simd128__)
        const v128_t vHasSpec = wasm_i8x16_splat(static_cast<i8>(QCMD_HAS_SPEC));
        const v128_t vZero    = wasm_i8x16_splat(0);
        for (u32 i = 0u; i < n; i += 16u) {
            const v128_t vf = wasm_v128_load(fl + i);
            u32 mask = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_and(vf, vHasSpec), vZero)));
            while (mask != 0u) {
                const u32 bit = static_cast<u32>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                aux |= specs.at_unchecked(mt[i + bit].slot).auxMask;
            }
        }
#else
        for (u32 i = 0u; i < n; ++i) {
            if ((fl[i] & QCMD_HAS_SPEC) != 0u) {
                aux |= specs.at_unchecked(mt[i].slot).auxMask;
            }
        }
#endif
        return aux;
    }

    [[nodiscard]] inline u32 compute_static_key(
        u32 prefixCount,
        float bgR, float bgG, float bgB, float bgA
    ) const noexcept {
        const u32 safeCount = prefixCount < count_ ? prefixCount : count_;
        const auto quantByte = [](float value) noexcept -> u32 {
            const float clamped = clamp(value * 255.0f, 0.0f, 255.0f);
            return static_cast<u32>(clamped);
        };
        u32 hash = FNV1A_32_OFFSET ^
            (quantByte(bgR) << 16) ^ (quantByte(bgG) << 8) ^
            quantByte(bgB) ^ (quantByte(bgA) << 24);
        const auto mix = [&hash](float value, float scale) noexcept {
            const float scaled = value * scale;
            const float bounded = clamp(scaled, -2147483640.0f, 2147483640.0f);
            hash = (hash ^ static_cast<u32>(static_cast<i32>(bounded))) * FNV1A_32_PRIME;
        };
        const Vec4f* const rects = rect4_.data();
        const Vec4f* const xforms = xform4_.data();
        const Vec4f* const colors = color4_.data();
        const QuadMeta* const metas = meta_.data();
        const u32* const texIds = texIds_.data();
        for (u32 idx = 0u; idx < safeCount && metas[idx].opCode != static_cast<u8>(CMD_SENTINEL_END); ++idx) {
            const Vec4f& r = rects[idx];
            const Vec4f& c = colors[idx];
            const QuadMeta& m = metas[idx];
            mix(r.x, 16.0f);
            mix(r.y, 16.0f);
            mix(r.z, 16.0f);
            mix(r.w, 16.0f);
            mix(xforms[idx].z, 1024.0f);
            mix(c.x, 255.0f);
            mix(c.y, 255.0f);
            mix(c.z, 255.0f);
            mix(c.w, 255.0f);
            hash = (hash ^ static_cast<u32>(m.renderMode)) * FNV1A_32_PRIME;
            hash = (hash ^ texIds[idx]) * FNV1A_32_PRIME;
            hash = (hash ^ static_cast<u32>(m.slot)) * FNV1A_32_PRIME;
        }
        return hash;
    }

    template <typename Mask>
    inline u32 build_from_position(Position<Mask>& pos, const StateInfo<Mask>& st) noexcept {
        const u32 w = pos.stage_w() > 0.0f ? static_cast<u32>(pos.stage_w()) : DEFAULT_STAGE_WIDTH_U32;
        const u32 h = pos.stage_h() > 0.0f ? static_cast<u32>(pos.stage_h()) : DEFAULT_STAGE_HEIGHT_U32;
        return build_from_position(
            pos, st, w, h, static_cast<double>(st.timeMs),
            [](u32, float, u16& outGlyph, u32& outAtlas) noexcept { outGlyph = 1u; outAtlas = 0u; },
            [](u32, u32 resId) noexcept -> u32 { return resId; }
        );
    }

    template <typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn = AlwaysNonOpaqueTex>
    inline u32 build_from_position(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque = {}
    ) noexcept {
        assert(width > 0u && height > 0u);

        const u64 curRegimeToken = pos.regime_token();
        const u32 curSpecsEpoch  = Specs::get().epoch();
        const u32 curUnitsEpoch  = unit::Arena::get().epoch();
        const bool sameRegimeFast =
            (&pos == lastPosPtr_) &&
            (curRegimeToken == lastRegimeToken_) &&
            (curSpecsEpoch == lastSpecsEpoch_) &&
            (curUnitsEpoch == lastUnitsEpoch_) &&
            (width == lastWidth_) &&
            (height == lastHeight_);

        if (__builtin_expect(sameRegimeFast, 1)) {
            if (__builtin_expect(!st.dirtyBB.any() &&
                                 !lastHasActiveText_ &&
                                 st.visualExactKey != 0ULL &&
                                 st.visualExactKey == lastVisualExactKey_, 1)) {
                return count_; // QuadGen::STATIC_REUSE
            }
            if (__builtin_expect(!lastHasActiveText_ &&
                                 !lastHasBgCandidate_ &&
                                 !(st.dirtyBB - lastEmittedBB_).any(), 1)) {
                return patch_direct_inline(pos, st, width, height, nowMs, texLookup, isTexOpaque);
            }
            return execute_quad_gen<QuadGen::PATCH_GENERAL>(
                pos, st, width, height, nowMs, curRegimeToken, textBinder, texLookup, isTexOpaque);
        }
        const u32 rId = pos.current_regime_id();
        if (__builtin_expect(
                (&pos == regimePlanPosPtr_) &&
                (pos.topology_epoch() == regimePlanTopoEpoch_) &&
                (curSpecsEpoch == regimePlanSpecsEpoch_) &&
                (curUnitsEpoch == regimePlanUnitsEpoch_) &&
                (st.regimeId == rId) &&
                (rId < REGIME_PLAN_CAP) &&
                (rId != lastRegimeId_) &&
                (pos.current_regime().activeHash != lastActiveHash_) &&
                (regimePlans_[rId].gen == curPlanGen_), 1))
        {
            return execute_quad_gen_impl<QuadGen::REGIME_PLAN>(
                pos, st, width, height, nowMs, curRegimeToken,
                [](u32, float, u16&, u32&) noexcept {}, texLookup, isTexOpaque);
        }
        return execute_quad_gen<QuadGen::FULL_REBUILD>(
            pos, st, width, height, nowMs, curRegimeToken, textBinder, texLookup, isTexOpaque);
    }

private:
    inline void ensure_stream_capacity(u32 minCmds) noexcept {
        if (rect4_.capacity() < minCmds + 2u) [[unlikely]] {
            const u32 cap = minCmds + 2u;
            rect4_.ensure_zeroed(cap);
            xform4_.ensure_zeroed(cap);
            color4_.ensure_zeroed(cap);
            meta_.ensure_zeroed(cap);
        }
        if (flags_.capacity() < minCmds + 16u) [[unlikely]] {
            flags_.ensure_zeroed((minCmds + 31u) & ~15u);
        }
        if (texIds_.capacity() < minCmds + 12u) [[unlikely]] {
            texIds_.ensure_zeroed((minCmds + 15u) & ~3u);
        }
    }

    [[gnu::always_inline]] inline void write_sentinel(u32 idx) noexcept {
        meta_[idx] = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, static_cast<u8>(CMD_SENTINEL_END), 0u, 0u, 0u };
        rect4_[idx] = Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    [[gnu::always_inline]] inline void clear_soa_tail(u32 n) noexcept {
#if defined(__wasm_simd128__)
        const v128_t z = wasm_i32x4_splat(0);
        wasm_v128_store(flags_.data() + n, z);
        wasm_v128_store(texIds_.data() + n, z);
#else
        for (u32 k = 0u; k < 16u; ++k) flags_[n + k] = 0u;
        for (u32 k = 0u; k < 4u; ++k)  texIds_[n + k] = 0u;
#endif
    }

    template <typename Mask, typename TexLookupFn, typename TexOpaqueFn>
    [[gnu::always_inline]] inline u32 patch_direct_inline(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        return execute_quad_gen<QuadGen::PATCH_DIRECT>(
            pos, st, width, height, nowMs, lastRegimeToken_,
            [](u32, float, u16&, u32&) noexcept {}, texLookup, isTexOpaque);
    }

    template <QuadGen Gen, typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    inline u32 execute_quad_gen(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u64 curRegimeToken,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        if constexpr (Gen != QuadGen::PATCH_DIRECT) {
            return execute_quad_gen_slow<Gen>(
                pos, st, width, height, nowMs, curRegimeToken, textBinder, texLookup, isTexOpaque);
        }
        return execute_quad_gen_impl<QuadGen::PATCH_DIRECT>(
            pos, st, width, height, nowMs, curRegimeToken, textBinder, texLookup, isTexOpaque);
    }

    template <QuadGen Gen, typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    [[gnu::noinline]] u32 execute_quad_gen_slow(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u64 curRegimeToken,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        return execute_quad_gen_impl<Gen>(
            pos, st, width, height, nowMs, curRegimeToken, textBinder, texLookup, isTexOpaque);
    }

    template <QuadGen Gen, typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    inline u32 execute_quad_gen_impl(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u64 curRegimeToken,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        static_assert(Gen != QuadGen::STATIC_REUSE, "STATIC_REUSE returns before execute_quad_gen");

        const float widthF = static_cast<float>(width);
        const float heightF = static_cast<float>(height);
        const float baseW = pos.stage_w();
        const float baseH = pos.stage_h();
        assert(baseW > 0.0f && baseH > 0.0f);
        const float sx = widthF / baseW;
        const float sy = heightF / baseH;
        const TimePoint nowTp = static_cast<TimePoint>(nowMs);
        const Vec4f*    const evalBox4   = pos.eval_box4_ptr();
        const Vec4f*    const evalXform4 = pos.eval_xform4_ptr();
        const EvalMeta* const evalMeta   = pos.eval_meta_ptr();
        const Mask& evalVisBB            = pos.eval_visible_bb();
        const Mask& evalCustPivotBB      = pos.eval_custom_pivot_bb();
        const Mask& evalNonZeroRotBB     = pos.eval_non_zero_rot_bb();
        const bool anySpecs = Specs::get().any();
        const bool anyProj  = Specs::get().any_project();
        const bool anyUnits = unit::Arena::get().any();

        const auto compute_slot_caps_flags = [&](
            u32 slot, u8 baseFlags, u8 renderMode, u32 texId, float quadW, float quadH, float alpha
        ) noexcept -> u8 {
            u8 f = baseFlags;
            if (renderMode == QUAD_MODE_TEXT) f |= QCMD_NO_PULL;
            bool canOpaque = true;
            if (anySpecs) [[unlikely]] {
                if (const Spec* sp = Specs::get().at(slot)) {
                    if ((sp->flags & spec_f::CANCEL) != 0u || sp->has_any_gpu_fx() || sp->auxMask != 0ULL) f |= QCMD_HAS_SPEC;
                    if (sp->hw_blend()) f |= QCMD_HW_BLEND;
                    if (sp->needs_backdrop() || sp->gridN > 1u || sp->has_project()) f |= QCMD_NO_PULL;
                    if ((sp->flags & spec_f::CANCEL) != 0u || sp->hw_blend() || sp->needs_backdrop() ||
                        sp->gridN > 1u || sp->padPx != 0u || sp->has_project() ||
                        (sp->auxMask & (effect_algebra::AUX_MIP_PYRAMID | effect_algebra::AUX_HISTORY_RING)) != 0ULL ||
                        (sp->has_shader() && !Specs::get().is_spec_opaque_out(*sp))) {
                        canOpaque = false;
                    }
                }
            }
            if (anyUnits) [[unlikely]] {
                if (unit::Arena::get().has(slot)) {
                    canOpaque = false;
                    f |= static_cast<u8>(QCMD_HAS_UNITS | QCMD_NO_PULL);
                }
            }
            if (pos.find_surface(slot) != nullptr) [[unlikely]] {
                canOpaque = false;
                f |= static_cast<u8>(QCMD_HAS_SURFACE | QCMD_NO_PULL);
            }
            if (canOpaque && quadW > 0.0f && quadH > 0.0f && alpha >= 0.999f) {
                if (renderMode == QUAD_MODE_COLOR ||
                    (renderMode == QUAD_MODE_TEXTURE && texId != 0u && isTexOpaque(texId))) {
                    f |= QCMD_OPAQUE;
                }
            }
            return f;
        };

        const auto resolve_quad_step1 = [&](
            u32 slot,
            float& quadX, float& quadY, float& quadW, float& quadH,
            float& pivotX, float& pivotY, float& rotRad,
            u16& glyphSlot, u32& atlasTex
        ) noexcept -> bool {
            Vec4f bx = evalBox4[slot];
            glyphSlot = 0u;
            atlasTex = 0u;
            if constexpr (Gen != QuadGen::PATCH_DIRECT && Gen != QuadGen::REGIME_PLAN) {
                if (evalMeta[slot].opCode == CMD_DRAW_TEXT) {
                    textBinder(slot, sx, glyphSlot, atlasTex);
                    if (pos.mode_of(slot) != TrackMode::Kinematic) {
                        bx = pos.eval_box4(slot);
                    }
                }
            }
            quadX = bx.x * sx;
            quadY = bx.y * sy;
            quadW = stockcut::max(0.0f, (bx.z - bx.x) * sx);
            quadH = stockcut::max(0.0f, (bx.w - bx.y) * sy);

            const Vec4f& xf = evalXform4[slot];
            if (__builtin_expect(!evalCustPivotBB.test_bit(slot), 1)) {
                pivotX = quadX + quadW * 0.5f;
                pivotY = quadY + quadH * 0.5f;
            } else {
                pivotX = xf.z * sx;
                pivotY = xf.w * sy;
            }

            rotRad = xf.x * DEG_TO_RAD_F32;

            if (__builtin_expect(anyProj, 0)) {
                if (const Spec* sp = Specs::get().at(slot); sp && sp->has_project()) {
                    return (quadW > 0.0f) & (quadH > 0.0f);
                }
            }
            if (__builtin_expect(rotRad == 0.0f, 1)) {
                return ((quadX + quadW) > 0.0f) & (quadX < widthF) & ((quadY + quadH) > 0.0f) & (quadY < heightF);
            }
            const float maxDx = stockcut::max(std::abs(quadX - pivotX), std::abs(quadX + quadW - pivotX));
            const float maxDy = stockcut::max(std::abs(quadY - pivotY), std::abs(quadY + quadH - pivotY));
            const float radius = sqrt_f32(maxDx * maxDx + maxDy * maxDy);
            return ((pivotX + radius) > 0.0f) & ((pivotX - radius) < widthF) &
                   ((pivotY + radius) > 0.0f) & ((pivotY - radius) < heightF);
        };

        const auto commit_quad_sink = [&](u32 cmdIdx, u32 slot) noexcept {
#if defined(__wasm_simd128__)
            const v128_t z = wasm_i32x4_splat(0);
            wasm_v128_store(rect4_[cmdIdx].data(), z);
            wasm_v128_store(xform4_[cmdIdx].data(), z);
            wasm_v128_store(color4_[cmdIdx].data(), z);
#else
            rect4_[cmdIdx]  = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
            xform4_[cmdIdx] = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
            color4_[cmdIdx] = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
#endif
            meta_[cmdIdx]   = QuadMeta{ static_cast<u16>(slot), 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 0u, 0u };
            flags_[cmdIdx]  = 0u;
            texIds_[cmdIdx] = 0u;
        };

        const auto commit_quad_step2 = [&](
            u32 cmdIdx,
            u32 slot,
            float quadX, float quadY, float quadW, float quadH,
            float pivotX, float pivotY, float rotRad,
            u16 glyphSlot, u32 atlasTex
        ) noexcept {
            const EvalMeta& mt = evalMeta[slot];
            const float op = evalXform4[slot].y;
#if defined(__wasm_simd128__)
            wasm_v128_store(rect4_[cmdIdx].data(),  wasm_f32x4_make(quadX, quadY, quadW, quadH));
            wasm_v128_store(xform4_[cmdIdx].data(), wasm_f32x4_make(pivotX, pivotY, rotRad, 0.0f));
#else
            rect4_[cmdIdx]  = Vec4f{quadX, quadY, quadW, quadH};
            xform4_[cmdIdx] = Vec4f{pivotX, pivotY, rotRad, 0.0f};
#endif
            // Stockfish unsigned ordinal range check: CMD_DRAW_IMAGE(4)..CMD_DRAW_VIDEO(5) in 1 sub + 1 cmp!
            static_assert(CMD_DRAW_VIDEO == CMD_DRAW_IMAGE + 1u, "CMD_DRAW_IMAGE..CMD_DRAW_VIDEO contiguous invariant");
            if (__builtin_expect((static_cast<u32>(mt.opCode) - CMD_DRAW_IMAGE) <= 1u, 1)) {
                const u32 texId = texLookup(slot, mt.resourceId);
                meta_[cmdIdx] = QuadMeta{ static_cast<u16>(slot), 0u, static_cast<u8>(mt.opCode), QUAD_MODE_TEXTURE, 1u, 0u };
#if defined(__wasm_simd128__)
                wasm_v128_store(color4_[cmdIdx].data(), wasm_f32x4_make(1.0f, 1.0f, 1.0f, op));
#else
                color4_[cmdIdx] = Vec4f{1.0f, 1.0f, 1.0f, op};
#endif
                texIds_[cmdIdx] = texId;
                flags_[cmdIdx]  = compute_slot_caps_flags(slot, 0u, QUAD_MODE_TEXTURE, texId, quadW, quadH, op);
                return;
            }

            u8 baseFlags = 0u;
            u32 texId = 0u;
            u8 rMode = QUAD_MODE_COLOR;
            u16 gSlot = 0u;
            u8 hasTextBg = 0u;
            float cr = 1.0f, cg = 1.0f, cb = 1.0f, ca = op;
            if constexpr (Gen != QuadGen::PATCH_DIRECT && Gen != QuadGen::REGIME_PLAN) {
                if (mt.opCode == CMD_DRAW_TEXT) {
                    gSlot = glyphSlot;
                    texId = atlasTex;
                    rMode = QUAD_MODE_TEXT;
                    baseFlags = txt::FlowArena::instance().is_flow(slot) ? QCMD_FLOW_TEXT : 0u;
                    const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(op);
                    cr = pm.r; cg = pm.g; cb = pm.b; ca = pm.a;
                    hasTextBg = ((pos.resolve_text_bg_color(slot) >> 24) != 0u) ? 1u : 0u;
                } else if (mt.opCode == CMD_DRAW_PATH) {
                    texId = texLookup(slot, 0u);
                    rMode = (texId != 0u) ? QUAD_MODE_TEXTURE : QUAD_MODE_COLOR;
                    const bool hasStroke = pos.slot_block(slot).template get_value<bool, path_bit::HAS_STROKE, 1>();
                    if (!(hasStroke && texId != 0u)) {
                        const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(op);
                        cr = pm.r; cg = pm.g; cb = pm.b; ca = pm.a;
                    }
                } else {
                    const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(op);
                    cr = pm.r; cg = pm.g; cb = pm.b; ca = pm.a;
                }
            } else {
                assert(mt.opCode != CMD_DRAW_TEXT && "CMD_DRAW_TEXT unreachable in QuadGen::PATCH_DIRECT");
                if (mt.opCode == CMD_DRAW_PATH) {
                    texId = texLookup(slot, 0u);
                    rMode = (texId != 0u) ? QUAD_MODE_TEXTURE : QUAD_MODE_COLOR;
                    const bool hasStroke = pos.slot_block(slot).template get_value<bool, path_bit::HAS_STROKE, 1>();
                    if (!(hasStroke && texId != 0u)) {
                        const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(op);
                        cr = pm.r; cg = pm.g; cb = pm.b; ca = pm.a;
                    }
                } else {
                    const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(op);
                    cr = pm.r; cg = pm.g; cb = pm.b; ca = pm.a;
                }
            }
#if defined(__wasm_simd128__)
            wasm_v128_store(color4_[cmdIdx].data(), wasm_f32x4_make(cr, cg, cb, ca));
#else
            color4_[cmdIdx] = Vec4f{cr, cg, cb, ca};
#endif
            meta_[cmdIdx]   = QuadMeta{ static_cast<u16>(slot), gSlot, static_cast<u8>(mt.opCode), rMode, 1u, hasTextBg };
            texIds_[cmdIdx] = (rMode != QUAD_MODE_COLOR) ? texId : 0u;
            u8 fl = compute_slot_caps_flags(slot, baseFlags, rMode, texId, quadW, quadH, ca);
            if (rMode == QUAD_MODE_TEXTURE && texId != 0u && quadW > 0.0f && quadH > 0.0f &&
                !pos.has_surface(slot) &&
                pos.pure_box_slots_bb().test_bit(slot)) {
                fl |= QFLAG_PURE_BOX;
            }
            flags_[cmdIdx] = fl;
        };

        constexpr u32 kDrawableOpMask =
            (1u << CMD_DRAW_RECT) | (1u << CMD_DRAW_TEXT) |
            (1u << CMD_DRAW_IMAGE) | (1u << CMD_DRAW_VIDEO) | (1u << CMD_DRAW_PATH);

        // ULTRA-FAST 16B-ONLY PATCH_DIRECT (3 L1 cacheline touches: slotToCmd_, flags_, evalBox4 -> 1 v128_store rect4_!):
        // ZERO loads of evalMeta, evalXform4, meta_, color4_, texIds_, or prior rect4_ for QFLAG_PURE_BOX slots!
        const auto patchSlotInPlace = [&](u32 slot) noexcept {
            const u16 cmdIdx = slotToCmd_[slot];
            assert(cmdIdx < count_);
            if (__builtin_expect((flags_[cmdIdx] & QFLAG_PURE_BOX) != 0u, 1)) {
                const Vec4f& bx = evalBox4[slot];
                const float qX = bx.x * sx;
                const float qY = bx.y * sy;
                const float qW = stockcut::max(0.0f, (bx.z - bx.x) * sx);
                const float qH = stockcut::max(0.0f, (bx.w - bx.y) * sy);
                if (__builtin_expect(
                        ((qX + qW) > 0.0f) & (qX < widthF) & ((qY + qH) > 0.0f) & (qY < heightF) & (qW > 0.0f) & (qH > 0.0f), 1)) {
#if defined(__wasm_simd128__)
                    wasm_v128_store(rect4_[cmdIdx].data(), wasm_f32x4_make(qX, qY, qW, qH));
#else
                    rect4_[cmdIdx] = Vec4f{qX, qY, qW, qH};
#endif
                    return;
                }
                flags_[cmdIdx] &= static_cast<u8>(~QFLAG_PURE_BOX);
            }
            const QuadMeta& qm = meta_[cmdIdx];
            if (__builtin_expect(
                    pos.anim_plane_mask(slot) == Plane::Opacity &&
                    evalVisBB.test_bit(slot) &&
                    qm.visible != 0u &&
                    qm.opCode != CMD_DRAW_TEXT, 0)) {
                const float newAlpha = evalXform4[slot].y;
                const float oldAlpha = color4_[cmdIdx].w;
                if (newAlpha > OPACITY_EPSILON &&
                    ((newAlpha >= 0.999f) == (oldAlpha >= 0.999f))) {
                    if (qm.renderMode == QUAD_MODE_COLOR) {
                        const ColorRGBA pm = pos.resolve_slot_color(slot, nowTp).premultiply_alpha(newAlpha);
#if defined(__wasm_simd128__)
                        wasm_v128_store(color4_[cmdIdx].data(), wasm_f32x4_make(pm.r, pm.g, pm.b, pm.a));
#else
                        color4_[cmdIdx] = Vec4f{pm.r, pm.g, pm.b, pm.a};
#endif
                    } else {
                        color4_[cmdIdx].w = newAlpha;
                    }
                    return;
                }
            }
            const EvalMeta& mt = evalMeta[slot];
            if (__builtin_expect(
                    evalVisBB.test_bit(slot) &
                    !evalNonZeroRotBB.test_bit(slot) &
                    !evalCustPivotBB.test_bit(slot) &
                    (qm.visible != 0u) &
                    (qm.renderMode == QUAD_MODE_TEXTURE) &
                    (qm.opCode == static_cast<u8>(mt.opCode)), 1)) {
                const Vec4f& bx = evalBox4[slot];
                const float qX = bx.x * sx;
                const float qY = bx.y * sy;
                const float qW = stockcut::max(0.0f, (bx.z - bx.x) * sx);
                const float qH = stockcut::max(0.0f, (bx.w - bx.y) * sy);
                if (__builtin_expect(((qX + qW) > 0.0f) & (qX < widthF) & ((qY + qH) > 0.0f) & (qY < heightF), 1)) {
                    Vec4f& dstRect = rect4_[cmdIdx];
                    const bool oldZeroArea = (dstRect.z <= 0.0f) | (dstRect.w <= 0.0f);
#if defined(__wasm_simd128__)
                    wasm_v128_store(dstRect.data(), wasm_f32x4_make(qX, qY, qW, qH));
#else
                    dstRect = Vec4f{qX, qY, qW, qH};
#endif
                    const u32 newTex = texLookup(slot, mt.resourceId);
                    const float newAlpha = evalXform4[slot].y;
                    const float oldAlpha = color4_[cmdIdx].w;
                    if (__builtin_expect(newAlpha != oldAlpha, 0)) {
                        color4_[cmdIdx].w = newAlpha;
                    }
                    if (__builtin_expect(
                            (newTex != texIds_[cmdIdx]) |
                            ((newAlpha >= 0.999f) != (oldAlpha >= 0.999f)) |
                            oldZeroArea | (qW <= 0.0f) | (qH <= 0.0f), 0)) {
                        texIds_[cmdIdx] = newTex;
                        u8 fl = compute_slot_caps_flags(
                            slot, 0u, QUAD_MODE_TEXTURE, newTex, qW, qH, newAlpha);
                        if (newTex != 0u && qW > 0.0f && qH > 0.0f && pos.pure_box_slots_bb().test_bit(slot)) {
                            fl |= QFLAG_PURE_BOX;
                        }
                        flags_[cmdIdx] = fl;
                    }
                    return;
                }
                commit_quad_sink(cmdIdx, slot);
                return;
            }
            const bool preVis = evalVisBB.test_bit(slot) &
                                (evalXform4[slot].y > OPACITY_EPSILON) &
                                ((kDrawableOpMask & (1u << mt.opCode)) != 0u);
            if (!preVis) {
                commit_quad_sink(cmdIdx, slot);
                return;
            }
            float qX = 0.0f, qY = 0.0f, qW = 0.0f, qH = 0.0f, pX = 0.0f, pY = 0.0f, rot = 0.0f;
            u16 gSlot = 0u;
            u32 aTex = 0u;
            if (!resolve_quad_step1(slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex)) {
                commit_quad_sink(cmdIdx, slot);
                return;
            }
            commit_quad_step2(cmdIdx, slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex);
        };

        if constexpr (Gen == QuadGen::PATCH_DIRECT) {
            st.dirtyBB.for_each_active(patchSlotInPlace);
            lastVisualExactKey_ = st.visualExactKey;
            return count_;
        }

        if constexpr (Gen == QuadGen::REGIME_PLAN) {
            ++regimePlanHits_;
            const u32 rId = pos.current_regime_id();
            const RegimeQuadPlan& plan = regimePlans_[rId];
            ensure_stream_capacity(static_cast<u32>(plan.slotCount) + 1u);
            const u32 curRootColor = pos.active_root_color_packed();

            // Pre-Baked Regime SoA Snapshot Fast Path (compact 44B L1-resident plan + inline SIMD128 restore!)
            if (__builtin_expect(
                    plan.bakedCount != 0u &&
                    width == static_cast<u32>(plan.bakedW) &&
                    height == static_cast<u32>(plan.bakedH) &&
                    curRootColor == plan.bakedRootColor, 1)) {
                const u32 outCount = plan.bakedCount;
                const u32 b0 = plan.bakedBegin;
                Vec4f*    const dRect  = rect4_.data();
                Vec4f*    const dXform = xform4_.data();
                Vec4f*    const dColor = color4_.data();
                QuadMeta* const dMeta  = meta_.data();
                u8*       const dFlags = flags_.data();
                u32*      const dTex   = texIds_.data();
                const Vec4f*    const sRect  = bakedRectPool_.data()  + b0;
                const Vec4f*    const sXform = bakedXformPool_.data() + b0;
                const Vec4f*    const sColor = bakedColorPool_.data() + b0;
                const QuadMeta* const sMeta  = bakedMetaPool_.data()  + b0;
                const u32*      const sTex   = bakedTexPool_.data()   + b0;
#if defined(__wasm_simd128__)
                const v128_t z = wasm_i32x4_splat(0);
                wasm_v128_store(dFlags, z);
                std::memcpy(dFlags, plan.bakedFlags.data(), 10u);
                for (u32 k = 0u; k < outCount; ++k) {
                    wasm_v128_store(dRect[k].data(),  wasm_v128_load(sRect[k].data()));
                    wasm_v128_store(dXform[k].data(), wasm_v128_load(sXform[k].data()));
                    wasm_v128_store(dColor[k].data(), wasm_v128_load(sColor[k].data()));
                    dMeta[k] = sMeta[k];
                    dTex[k]  = sTex[k];
                }
                wasm_v128_store(dTex + outCount, z);
#else
                std::memset(dFlags, 0, 16u);
                std::memcpy(dFlags, plan.bakedFlags.data(), 10u);
                for (u32 k = 0u; k < outCount; ++k) {
                    dRect[k]  = sRect[k];
                    dXform[k] = sXform[k];
                    dColor[k] = sColor[k];
                    dMeta[k]  = sMeta[k];
                    dTex[k]   = sTex[k];
                }
                for (u32 k = 0u; k < 4u; ++k) dTex[outCount + k] = 0u;
#endif
                bool snapshotOk = true;
                lastEmittedBB_.clear();
                u32 vm = plan.varyingIdxMask;
                while (vm != 0u) {
                    const u32 i = static_cast<u32>(__builtin_ctz(vm));
                    vm &= (vm - 1u);
                    const u32 slot = plan.sortedSlots[i];
                    if (__builtin_expect(!evalVisBB.test_bit(slot) | (evalXform4[slot].y <= OPACITY_EPSILON), 0)) {
                        snapshotOk = false;
                        break;
                    }
                    float qX = 0.0f, qY = 0.0f, qW = 0.0f, qH = 0.0f, pX = 0.0f, pY = 0.0f, rot = 0.0f;
                    u16 gSlot = 0u;
                    u32 aTex = 0u;
                    if (__builtin_expect(!resolve_quad_step1(slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex), 0)) {
                        snapshotOk = false;
                        break;
                    }
                    const u32 cmdIdx = i + static_cast<u32>(i >= plan.bgInsertPos);
                    commit_quad_step2(cmdIdx, slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex);
                    slotToCmd_[slot] = static_cast<u16>(cmdIdx);
                    lastEmittedBB_.set_bit(slot);
                }
                if (__builtin_expect(snapshotOk, 1)) {
                    write_sentinel(outCount);
                    count_ = outCount;
                    culledCount_ = 0u;
                    lastPosPtr_ = &pos;
                    lastRegimeToken_ = curRegimeToken;
                    lastTopologyEpoch_ = pos.topology_epoch();
                    lastSpecsEpoch_ = Specs::get().epoch();
                    lastUnitsEpoch_ = unit::Arena::get().epoch();
                    lastWidth_ = width;
                    lastHeight_ = height;
                    lastRootColor_ = curRootColor;
                    lastVisualExactKey_ = st.visualExactKey;
                    lastHasActiveText_ = false;
                    lastHasBgCandidate_ = false;
                    lastFullMasksValid_ = false;
                    lastRegimeId_ = rId;
                    lastActiveHash_ = pos.current_regime().activeHash;
                    return outCount;
                }
            }

            u32 outCount = 0u;
            u32 culled = 0u;
            lastEmittedBB_.clear();
            const auto emitBgFast = [&]() noexcept {
                const ColorRGBA bgCol = pos.active_root_color().premultiply_alpha(1.0f);
#if defined(__wasm_simd128__)
                wasm_v128_store(rect4_[outCount].data(),  wasm_f32x4_make(0.0f, 0.0f, widthF, heightF));
                wasm_v128_store(xform4_[outCount].data(), wasm_f32x4_make(widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f));
                wasm_v128_store(color4_[outCount].data(), wasm_f32x4_make(bgCol.r, bgCol.g, bgCol.b, bgCol.a));
#else
                rect4_[outCount]  = Vec4f{0.0f, 0.0f, widthF, heightF};
                xform4_[outCount] = Vec4f{widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f};
                color4_[outCount] = Vec4f{bgCol.r, bgCol.g, bgCol.b, bgCol.a};
#endif
                meta_[outCount]   = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 1u, 0u };
                flags_[outCount]  = (bgCol.a >= 0.999f) ? QCMD_OPAQUE : 0u;
                texIds_[outCount] = 0u;
                ++outCount;
            };
            const u32 n = plan.slotCount;
            const u32 bgPos = plan.bgInsertPos;
            for (u32 i = 0u; i < n; ++i) {
                if (i == bgPos) emitBgFast();
                const u32 slot = plan.sortedSlots[i];
                if (!evalVisBB.test_bit(slot) | (evalXform4[slot].y <= OPACITY_EPSILON)) continue;
                float qX = 0.0f, qY = 0.0f, qW = 0.0f, qH = 0.0f, pX = 0.0f, pY = 0.0f, rot = 0.0f;
                u16 gSlot = 0u;
                u32 aTex = 0u;
                if (!resolve_quad_step1(slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex)) {
                    ++culled;
                    continue;
                }
                commit_quad_step2(outCount, slot, qX, qY, qW, qH, pX, pY, rot, gSlot, aTex);
                slotToCmd_[slot] = static_cast<u16>(outCount);
                lastEmittedBB_.set_bit(slot);
                ++outCount;
            }
            if (bgPos == n) emitBgFast();
            write_sentinel(outCount);
            clear_soa_tail(outCount);
            count_ = outCount;
            culledCount_ = culled;
            lastPosPtr_ = &pos;
            lastRegimeToken_ = curRegimeToken;
            lastTopologyEpoch_ = pos.topology_epoch();
            lastSpecsEpoch_ = Specs::get().epoch();
            lastUnitsEpoch_ = unit::Arena::get().epoch();
            lastWidth_ = width;
            lastHeight_ = height;
            lastRootColor_ = pos.active_root_color_packed();
            lastVisualExactKey_ = st.visualExactKey;
            lastHasActiveText_ = false;
            lastHasBgCandidate_ = false;
            lastFullMasksValid_ = false;
            lastRegimeId_ = pos.current_regime_id();
            lastActiveHash_ = pos.current_regime().activeHash;
            return outCount;
        }

        // PATCH_GENERAL & FULL_REBUILD unified straight-line path
        const Mask& active = st.activeBB;
        const Mask& rawOccludedSlotsBB = st.occludedSlotsBB;
        const Mask& culledSlotsBB = st.culledSlotsBB;
        const u64 rawUpperOpaqueTiles = st.occludedBB.value;
        const auto rawOccludedActive = rawOccludedSlotsBB & active;
        const u32 curTopologyEpoch = pos.topology_epoch();
        const u32 curRootColor = pos.active_root_color_packed();
        const auto textActiveExpr =
            (active - culledSlotsBB) & pos.template by_type_bb<MediaType::Text>();
        const bool hasActiveText = textActiveExpr.any();
        const Mask& bgTypeBB = pos.template by_type_bb<MediaType::Background>();
        const bool hasBgCandidate = (active & bgTypeBB).any();

        const u32 curSpecsEpoch = Specs::get().epoch();
        const u32 curUnitsEpoch = unit::Arena::get().epoch();
        constexpr bool kSameRegimeKnown = (Gen == QuadGen::PATCH_GENERAL);
        const bool sameHeaderTopology = kSameRegimeKnown || (
            lastFullMasksValid_ &&
            (&pos == lastPosPtr_) &&
            (curTopologyEpoch == lastTopologyEpoch_) &&
            (curSpecsEpoch == lastSpecsEpoch_) &&
            (curUnitsEpoch == lastUnitsEpoch_) &&
            (width == lastWidth_) &&
            (height == lastHeight_) &&
            (curRootColor == lastRootColor_) &&
            (active == lastActiveBB_) &&
            (rawOccludedActive == lastRawOccludedBB_) &&
            (rawUpperOpaqueTiles == lastRawUpperOpaqueTiles_));

        if constexpr (!kSameRegimeKnown) {
            if (__builtin_expect(sameHeaderTopology &&
                                 !st.dirtyBB.any() &&
                                 !hasActiveText &&
                                 st.visualExactKey != 0ULL &&
                                 st.visualExactKey == lastVisualExactKey_, 1)) {
                lastRegimeToken_ = curRegimeToken;
                lastHasActiveText_ = false;
                lastHasBgCandidate_ = hasBgCandidate;
                return count_;
            }
        }

        const auto visualExpr = (active & evalVisBB & pos.drawable_visual_bb()) - culledSlotsBB;
        const auto opaqueCandidateBB = visualExpr & bgTypeBB;

        if (__builtin_expect(sameHeaderTopology, 1)) {
            const auto resolvedVisExpr = visualExpr - lastResolvedOccludedBB_;
            const bool hasDirtyOpaque = hasBgCandidate && (st.dirtyBB & opaqueCandidateBB).any();
            const bool unallocatedBecameVisible =
                (((st.dirtyBB | textActiveExpr) & resolvedVisExpr) - lastEmittedBB_).any();

            if (!hasDirtyOpaque && !unallocatedBecameVisible) {
                ((st.dirtyBB | textActiveExpr) & lastEmittedBB_).for_each_active(patchSlotInPlace);
                lastRegimeToken_ = curRegimeToken;
                lastVisualExactKey_ = st.visualExactKey;
                lastHasActiveText_ = hasActiveText;
                lastHasBgCandidate_ = hasBgCandidate;
                write_sentinel(count_);
                return count_;
            }
        }

        // Stage 3/4: Full Rebuild
        count_ = 0u;
        culledCount_ = 0u;
        u64 upperOpaqueTiles = rawUpperOpaqueTiles;
        const u32 bucketCount = pos.z_bucket_count();
        const float stageW = pos.stage_w();
        const float stageH = pos.stage_h();
        if (slotToCmd_.capacity() < pos.capacity_slots()) [[unlikely]] {
            slotToCmd_.ensure_zeroed(pos.capacity_slots());
        }

        lastResolvedOccludedBB_ = rawOccludedActive;
        if (__builtin_expect(hasBgCandidate && upperOpaqueTiles != ~0ULL &&
                             (opaqueCandidateBB & pos.continuous_tracks_bb()).any(), 0)) {
            const Mask visualMask(visualExpr);
            bool resolvedByFastBg = false;
            if (upperOpaqueTiles == 0ULL) {
                bool allFullscreenOpaque = true;
                Mask bgCheck = opaqueCandidateBB - lastResolvedOccludedBB_;
                Mask shadowUnion;
                while (bgCheck) {
                    const u32 bgSlot = bgCheck.pop_lsb();
                    const Vec4f& bx = evalBox4[bgSlot];
                    const Vec4f& xf = evalXform4[bgSlot];
                    if (!evalVisBB.test_bit(bgSlot) || xf.y <= OPACITY_EPSILON) continue;
                    if (!pos.non_occluder_bb().test_bit(bgSlot) &&
                        xf.y >= OPACITY_OPAQUE_MIN &&
                        xf.x == 0.0f &&
                        evalMeta[bgSlot].filter == 0u &&
                        ((evalMeta[bgSlot].resourceId >> 24) == INVALID_U8) &&
                        bx.x <= 0.0f && bx.y <= 0.0f &&
                        bx.z >= stageW && bx.w >= stageH) {
                        upperOpaqueTiles = ~0ULL;
                        shadowUnion |= pos.z_shadow_view(bgSlot);
                    } else {
                        allFullscreenOpaque = false;
                        break;
                    }
                }
                if (allFullscreenOpaque) {
                    lastResolvedOccludedBB_ |= (active & shadowUnion);
                    resolvedByFastBg = true;
                }
            }
            if (!resolvedByFastBg) {
                for (i32 level = static_cast<i32>(bucketCount) - 1; level >= 0; --level) {
                    const Mask levelScope = (upperOpaqueTiles != 0ULL) ? visualMask : Mask(visualMask & bgTypeBB);
                    Mask activeAtLevel = (pos.z_bucket_view(static_cast<u32>(level)) & levelScope) - lastResolvedOccludedBB_;
                    u64 levelOpaqueTiles = 0ULL;
                    while (activeAtLevel) {
                        const u32 slot = activeAtLevel.pop_lsb();
                        const Vec4f& bx = evalBox4[slot];
                        const Vec4f& xf = evalXform4[slot];
                        const EvalMeta& mt = evalMeta[slot];
                        if (!evalVisBB.test_bit(slot) || xf.y <= OPACITY_EPSILON) continue;
                        const bool isOpaque =
                            (!pos.non_occluder_bb().test_bit(slot)) &
                            (xf.y >= OPACITY_OPAQUE_MIN) &
                            (xf.x == 0.0f) &
                            (mt.filter == 0u) &
                            ((mt.opCode == CMD_DRAW_RECT) & ((mt.resourceId >> 24) == INVALID_U8));

                        if (upperOpaqueTiles != 0ULL) {
                            u64 slotTiles;
                            if (__builtin_expect(xf.x != 0.0f, 0)) {
                                const float rdx = (bx.z - bx.x) * 0.5f;
                                const float rdy = (bx.w - bx.y) * 0.5f;
                                const float rad = sqrt_f32(rdx * rdx + rdy * rdy);
                                const float cx = (bx.x + bx.z) * 0.5f;
                                const float cy = (bx.y + bx.w) * 0.5f;
                                slotTiles = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
                                    cx - rad, cy - rad, cx + rad, cy + rad, stageW, stageH).value;
                            } else {
                                slotTiles = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
                                    bx.x, bx.y, bx.z, bx.w, stageW, stageH).value;
                            }
                            if ((slotTiles & ~upperOpaqueTiles) == 0ULL) {
                                lastResolvedOccludedBB_.set_bit(slot);
                                continue;
                            }
                        }

                        if (isOpaque) {
                            levelOpaqueTiles |= Bitboard::FromAABBT<Bitboard::SpatialCoverage::ConservativeInner>(
                                bx.x, bx.y, bx.z, bx.w, stageW, stageH).value;
                        }
                    }
                    upperOpaqueTiles |= levelOpaqueTiles;
                    if (upperOpaqueTiles == ~0ULL) {
                        for (i32 rem = level - 1; rem >= 0; --rem) {
                            lastResolvedOccludedBB_ |= (active & pos.z_bucket_view(static_cast<u32>(rem)));
                        }
                        break;
                    }
                }
            }
        }

        const Mask visibleActive = visualExpr - lastResolvedOccludedBB_;
        const u32 visCount = visibleActive.popcount();
        ensure_stream_capacity(visCount + 1u);
        bool baseBackgroundEmitted = (upperOpaqueTiles == ~0ULL);
        u32 outCount = 0u;
        u32 culled = 0u;
        lastEmittedBB_.clear();

        const auto emitRootBg = [&]() noexcept {
            const ColorRGBA bgCol = pos.active_root_color().premultiply_alpha(1.0f);
#if defined(__wasm_simd128__)
            wasm_v128_store(rect4_[outCount].data(),  wasm_f32x4_make(0.0f, 0.0f, widthF, heightF));
            wasm_v128_store(xform4_[outCount].data(), wasm_f32x4_make(widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f));
            wasm_v128_store(color4_[outCount].data(), wasm_f32x4_make(bgCol.r, bgCol.g, bgCol.b, bgCol.a));
#else
            rect4_[outCount]  = Vec4f{0.0f, 0.0f, widthF, heightF};
            xform4_[outCount] = Vec4f{widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f};
            color4_[outCount] = Vec4f{bgCol.r, bgCol.g, bgCol.b, bgCol.a};
#endif
            meta_[outCount]   = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 1u, 0u };
            flags_[outCount]  = (bgCol.a >= 0.999f) ? QCMD_OPAQUE : 0u;
            texIds_[outCount] = 0u;
            ++outCount;
        };

        const auto emitVisibleSlot = [&](u32 slot) noexcept {
            assert(evalVisBB.test_bit(slot) && evalXform4[slot].y > OPACITY_EPSILON);
            assert((kDrawableOpMask & (1u << evalMeta[slot].opCode)) != 0u);

            float quadX = 0.0f, quadY = 0.0f, quadW = 0.0f, quadH = 0.0f;
            float pivotX = 0.0f, pivotY = 0.0f, rotRad = 0.0f;
            u16 glyphSlot = 0u;
            u32 atlasTex = 0u;
            if (!resolve_quad_step1(slot, quadX, quadY, quadW, quadH, pivotX, pivotY, rotRad, glyphSlot, atlasTex)) {
                ++culled;
                return;
            }

            commit_quad_step2(outCount, slot, quadX, quadY, quadW, quadH, pivotX, pivotY, rotRad, glyphSlot, atlasTex);
            slotToCmd_[slot] = static_cast<u16>(outCount);
            lastEmittedBB_.set_bit(slot);
            ++outCount;
        };

        if (visCount <= 8u && bucketCount > visCount) {
            MultiArray<u32, 8> packed;
            u32 n = 0u;
            visibleActive.for_each_active([&](u32 s) noexcept {
                const u32 key = (static_cast<u32>(pos.slot_to_z_rank(s)) << 16u) | s;
                u32 j = n++;
                while (j > 0u && packed[j - 1u] > key) {
                    packed[j] = packed[j - 1u];
                    --j;
                }
                packed[j] = key;
            });
            const u32 bgInsertRank = pos.base_bg_insert_rank();
            for (u32 i = 0u; i < n; ++i) {
                const u32 rank = packed[i] >> 16u;
                if (!baseBackgroundEmitted && rank >= bgInsertRank) {
                    emitRootBg();
                    baseBackgroundEmitted = true;
                }
                emitVisibleSlot(packed[i] & 0xFFFFu);
            }
        } else if (bucketCount <= 8u || visCount >= bucketCount) {
            constexpr i32 BASE_BACKGROUND_Z = -1;
            for (u32 level = 0u; level < bucketCount; ++level) {
                if (!baseBackgroundEmitted && pos.z_bucket_level(level) >= BASE_BACKGROUND_Z) {
                    emitRootBg();
                    baseBackgroundEmitted = true;
                }
                (pos.z_bucket_view(level) & visibleActive).for_each_active(emitVisibleSlot);
            }
        } else {
            Mask zRankMask;
            visibleActive.for_each_active([&](u32 s) {
                zRankMask.set_bit(pos.slot_to_z_rank(s));
            });
            const u32 bgInsertRank = pos.base_bg_insert_rank();
            zRankMask.for_each_active([&](u32 rank) {
                if (!baseBackgroundEmitted && rank >= bgInsertRank) {
                    emitRootBg();
                    baseBackgroundEmitted = true;
                }
                emitVisibleSlot(pos.z_rank_to_slot(rank));
            });
        }

        if (!baseBackgroundEmitted) {
            emitRootBg();
        }
        write_sentinel(outCount);
        clear_soa_tail(outCount);
        count_ = outCount;
        culledCount_ = culled;

        lastPosPtr_ = &pos;
        lastRegimeToken_ = curRegimeToken;
        lastTopologyEpoch_ = curTopologyEpoch;
        lastSpecsEpoch_ = curSpecsEpoch;
        lastUnitsEpoch_ = curUnitsEpoch;
        lastWidth_ = width;
        lastHeight_ = height;
        lastRootColor_ = curRootColor;
        lastVisualExactKey_ = st.visualExactKey;
        lastActiveBB_ = active;
        lastRawOccludedBB_ = rawOccludedActive;
        lastRawUpperOpaqueTiles_ = rawUpperOpaqueTiles;
        lastHasActiveText_ = hasActiveText;
        lastHasBgCandidate_ = hasBgCandidate;
        lastFullMasksValid_ = true;

        // Populate O(1) Direct-Indexed 44B RegimeQuadPlan + Packed Pure SoA Snapshot
        const u32 rId = pos.current_regime_id();
        lastRegimeId_ = (st.regimeId == rId) ? rId : INVALID_U32;
        lastActiveHash_ = (st.regimeId == rId) ? pos.current_regime().activeHash : 0ULL;
        if (!hasActiveText && !hasBgCandidate && rawUpperOpaqueTiles == 0ULL &&
            st.regimeId == rId && rId < REGIME_PLAN_CAP)
        {
            const auto topoCand = ((active & pos.drawable_visual_bb()) - culledSlotsBB) - rawOccludedActive;
            const u32 candCnt = topoCand.popcount();
            if (candCnt <= 8u) {
                if (&pos != regimePlanPosPtr_ || curTopologyEpoch != regimePlanTopoEpoch_ ||
                    curSpecsEpoch != regimePlanSpecsEpoch_ || curUnitsEpoch != regimePlanUnitsEpoch_) {
                    regimePlanPosPtr_ = &pos;
                    regimePlanTopoEpoch_ = curTopologyEpoch;
                    regimePlanSpecsEpoch_ = curSpecsEpoch;
                    regimePlanUnitsEpoch_ = curUnitsEpoch;
                    bakedCmdUsed_ = 0u;
                    ++curPlanGen_;
                    if (curPlanGen_ == 0u) {
                        for (u32 i = 0u; i < REGIME_PLAN_CAP; ++i) regimePlans_[i].gen = 0u;
                        curPlanGen_ = 1u;
                    }
                }
                MultiArray<u32, 8> packed;
                u32 n = 0u;
                topoCand.for_each_active([&](u32 s) noexcept {
                    const u32 key = (static_cast<u32>(pos.slot_to_z_rank(s)) << 16u) | s;
                    u32 j = n++;
                    while (j > 0u && packed[j - 1u] > key) {
                        packed[j] = packed[j - 1u];
                        --j;
                    }
                    packed[j] = key;
                });
                const u32 bgInsertRank = pos.base_bg_insert_rank();
                u8 bgPos = static_cast<u8>(n);
                u8 varMask = 0u;
                const auto& contBB = pos.continuous_tracks_bb();
                RegimeQuadPlan& plan = regimePlans_[rId];
                for (u32 i = 0u; i < n; ++i) {
                    if (bgPos == n && (packed[i] >> 16u) >= bgInsertRank) bgPos = static_cast<u8>(i);
                    const u16 s = static_cast<u16>(packed[i] & 0xFFFFu);
                    plan.sortedSlots[i] = s;
                    if (contBB.test_bit(s)) varMask |= static_cast<u8>(1u << i);
                }
                plan.slotCount = static_cast<u8>(n);
                plan.bgInsertPos = bgPos;
                plan.varyingIdxMask = varMask;
                plan.bakedCount = 0u;
                if (outCount == n + 1u && outCount <= 9u && culled == 0u &&
                    width <= 0xFFFFu && height <= 0xFFFFu &&
                    bakedCmdUsed_ + outCount <= BAKED_CMD_POOL_MAX) {
                    const u32 needed = bakedCmdUsed_ + outCount;
                    if (needed > bakedRectPool_.capacity()) [[unlikely]] {
                        bakedRectPool_.ensure_zeroed(needed);
                        bakedXformPool_.ensure_zeroed(needed);
                        bakedColorPool_.ensure_zeroed(needed);
                        bakedMetaPool_.ensure_zeroed(needed);
                        bakedTexPool_.ensure_zeroed(needed);
                    }
                    if (bakedRectPool_.data() && bakedTexPool_.data()) {
                        plan.bakedBegin = static_cast<u16>(bakedCmdUsed_);
                        plan.bakedCount = static_cast<u8>(outCount);
                        plan.bakedW = static_cast<u16>(width);
                        plan.bakedH = static_cast<u16>(height);
                        plan.bakedRootColor = curRootColor;
                        std::memcpy(bakedRectPool_.data()  + bakedCmdUsed_, rect4_.data(),  static_cast<usize>(outCount) * sizeof(Vec4f));
                        std::memcpy(bakedXformPool_.data() + bakedCmdUsed_, xform4_.data(), static_cast<usize>(outCount) * sizeof(Vec4f));
                        std::memcpy(bakedColorPool_.data() + bakedCmdUsed_, color4_.data(), static_cast<usize>(outCount) * sizeof(Vec4f));
                        std::memcpy(bakedMetaPool_.data()  + bakedCmdUsed_, meta_.data(),   static_cast<usize>(outCount) * sizeof(QuadMeta));
                        std::memcpy(bakedTexPool_.data()   + bakedCmdUsed_, texIds_.data(), static_cast<usize>(outCount) * sizeof(u32));
                        plan.bakedFlags.fill(0u);
                        std::memcpy(plan.bakedFlags.data(), flags_.data(), static_cast<usize>(outCount) * sizeof(u8));
                        bakedCmdUsed_ += outCount;
                    }
                }
                plan.gen = curPlanGen_;
            }
        }
        return outCount;
    }

public:
    // Tier-0 (PassThrough) Composite Div Transform Distribution (0 FBO, 0 extra pass!):
    // Distributes evaluated GroupEval::m[6] of PassThrough div ancestors onto descendant quads!
    template <typename ScopeArenaT>
    inline void apply_passthrough_group_transforms(const ScopeArenaT& scopes) noexcept {
        if (!scopes.hasAnyDynamicGroup || count_ == 0u) return;
        bool anyTransformed = false;
        for (u32 ci = 0u; ci < count_; ++ci) {
            const u32 slot = meta_[ci].slot;
            if (slot == ROOT_SLOT_SENTINEL) continue;
            const u16 gid = scopes.group_of(slot);
            if (gid == INVALID_U16 || gid >= scopes.groupCount) continue;
            // Only apply PassThrough group transforms here (IsolatedRt groups apply Affine2D at EndGroup!)
            if (static_cast<u8>(scopes.desc[gid].tier) != 0u) continue;
            const Affine2D& xf2 = scopes.eval[gid].xform;
            if (xf2.is_identity()) continue;
            const float sx = std::sqrt(xf2.a * xf2.a + xf2.b * xf2.b);
            const float sy = std::sqrt(xf2.c * xf2.c + xf2.d * xf2.d);
            const float dRot = std::atan2(xf2.b, xf2.a);
            Vec4f& r4 = rect4_[ci];
            Vec4f& xf = xform4_[ci];
            float ncx = 0.0f, ncy = 0.0f;
            xf2.apply(r4.x + r4.z * 0.5f, r4.y + r4.w * 0.5f, ncx, ncy);
            const float nw = r4.z * sx;
            const float nh = r4.w * sy;
            r4.x = ncx - nw * 0.5f;
            r4.y = ncy - nh * 0.5f;
            r4.z = nw;
            r4.w = nh;
            float npx = 0.0f, npy = 0.0f;
            xf2.apply(xf.x, xf.y, npx, npy);
            xf.x = npx;
            xf.y = npy;
            xf.z += dRot;
            anyTransformed = true;
        }
        if (anyTransformed) {
            // Ensure next frame re-reads unmodified base geometry from Position<> (no double-transform!)
            lastRegimeToken_ = 0ULL;
            lastVisualExactKey_ = 0ULL;
        }
    }

private:

    static constexpr u32 BAKED_CMD_POOL_MAX = 2048u;

    struct RegimeQuadPlan {
        u32 gen            = 0u;           //  0.. 3
        u32 bakedRootColor = 0u;           //  4.. 7
        u16 bakedBegin     = 0u;           //  8.. 9
        u16 bakedW         = 0u;           // 10..11
        u16 bakedH         = 0u;           // 12..13
        u8  slotCount      = 0u;           // 14
        u8  bgInsertPos    = 0u;           // 15
        u8  bakedCount     = 0u;           // 16
        u8  varyingIdxMask = 0u;           // 17
        MultiArray<u16, 8> sortedSlots;    // 18..33
        MultiArray<u8, 10> bakedFlags;     // 34..43 (zero-padded inline SoA flags for <=9 quads)
    };
    static_assert(sizeof(RegimeQuadPlan) == 44,
                  "RegimeQuadPlan must stay compact 44B (L1-resident across 256 regimes)");

    // Hot Cacheline 0-2: ALL per-frame gate scalars + lastEmittedBB_ packed contiguously BEFORE large inline arrays!
    alignas(64) const void* lastPosPtr_ = nullptr;
    const void* regimePlanPosPtr_ = nullptr;
    u64 lastRegimeToken_ = 0ULL;
    Key lastVisualExactKey_ = 0ULL;
    u64 lastActiveHash_ = 0ULL;
    u32 count_ = 0;
    u32 culledCount_ = 0;
    u32 regimePlanHits_ = 0u;
    u32 lastWidth_ = 0u;
    u32 lastHeight_ = 0u;
    u32 lastRegimeId_ = INVALID_U32;
    u32 lastTopologyEpoch_ = INVALID_U32;
    u32 regimePlanTopoEpoch_ = INVALID_U32;
    u32 lastSpecsEpoch_ = 0u;
    u32 lastUnitsEpoch_ = 0u;
    u32 regimePlanSpecsEpoch_ = 0u;
    u32 regimePlanUnitsEpoch_ = 0u;
    u32 curPlanGen_ = 1u;
    u32 lastRootColor_ = 0u;
    u32 bakedCmdUsed_ = 0u;
    bool lastHasActiveText_ = false;
    bool lastHasBgCandidate_ = false;
    bool lastFullMasksValid_ = false;
    u64 lastRawUpperOpaqueTiles_ = 0ULL;
    SlotMask lastEmittedBB_;
    SlotMask lastActiveBB_;
    SlotMask lastRawOccludedBB_;
    SlotMask lastResolvedOccludedBB_;
    MultiArray<u16[], MAX_TIMELINE_SLOTS> slotToCmd_;
    MultiArray<Vec4f[], 256> bakedRectPool_;
    MultiArray<Vec4f[], 256> bakedXformPool_;
    MultiArray<Vec4f[], 256> bakedColorPool_;
    MultiArray<QuadMeta[], 256> bakedMetaPool_;
    MultiArray<u32[], 256> bakedTexPool_;
    MultiArray<RegimeQuadPlan, REGIME_PLAN_CAP> regimePlans_;
    MultiArray<Vec4f[], 64> rect4_;
    MultiArray<Vec4f[], 64> xform4_;
    MultiArray<Vec4f[], 64> color4_;
    MultiArray<QuadMeta[], 64> meta_;
    MultiArray<u8[], 64> flags_;
    MultiArray<u32[], 64> texIds_;
};

} // namespace stockcut
