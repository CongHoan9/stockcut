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
#include "core/tensor.h"
#include "timeline/position.h"
#include <bit>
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
    QCMD_MULTI_TEX    = 1u << 9, // Stream-level: >= 2 distinct non-zero textureIds in texIds_[]
    QCMD_HAS_PROJ     = 1u << 10, // Stream-level: >= 1 quad has a Projective-stage Spec (Central Projection)
    QCMD_HAS_BACKDROP = 1u << 11  // Stream-level: >= 1 quad Spec reads backdrop (Adjustment / backdrop-filter / Blend::Shader)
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
        regimePlanPosPtr_ = nullptr;
        bakedCmdUsed_ = 0u;
        planSlotsUsed_ = 0u;
        ++curPlanGen_;
        if (curPlanGen_ == 0u) curPlanGen_ = 1u;
        ++streamTopoGen_;
        summary_ = Summary{};
        ensure_stream_capacity(64u);
        write_sentinel(0u);
        clear_soa_tail(0u);
    }

    // Anonymous Area Packet (16B Vec4f): { opaqueArea, totalArea, bit(opaqueCount), hasFullCover(0|1) }
    using Area = Vec4f;
    // Anonymous Eager Monoid Summary (48B Block<8, 1>):
    //   bits.words[0]   = auxMask,   active.words[0] = capsMask
    //   reg[0] = u32 opaqueNonRootCount, reg[1] = opaqueAreaNonRoot, reg[2] = totalAreaNonRoot,
    //   reg[3] = maxOpaqueFrom1, reg[4] = maxOpaqueFrom2, reg[5] = opaqueAreaRoot, reg[6] = totalAreaRoot,
    //   reg[7] = u32 maxSlotSeen (max non-root slot index in stream; 0 if none)
    using Summary = Block<8, 1>;

    [[nodiscard]] inline bool has_sentinel() const noexcept {
        return meta_.capacity() > count_ && meta_[count_].opCode == static_cast<u8>(CMD_SENTINEL_END);
    }

    [[nodiscard]] inline u32 count() const noexcept { return count_; }
    [[nodiscard]] inline u32 culled_count() const noexcept { return culledCount_; }
    [[nodiscard]] inline u32 regime_plan_hits() const noexcept { return regimePlanHits_; }
    [[nodiscard]] inline u32 topo_gen() const noexcept { return streamTopoGen_; }
    [[nodiscard]] inline const SlotMask& emitted_bb() const noexcept { return lastEmittedBB_; }
    [[nodiscard]] inline u16 cmd_index_of(u32 slot) const noexcept { return slotToCmd_[slot]; }
    [[nodiscard]] inline const Vec4f*    rect4_data() const noexcept { return stream_.v4_data<0>(); }
    [[nodiscard]] inline const Vec4f*    xform4_data() const noexcept { return stream_.v4_data<1>(); }
    [[nodiscard]] inline const Vec4f*    color4_data() const noexcept { return stream_.v4_data<2>(); }
    [[nodiscard]] inline const QuadMeta* meta_data() const noexcept { return meta_.data(); }
    [[nodiscard]] inline const u8*       flags_data() const noexcept { return stream_.u8_data<0>(); }
    [[nodiscard]] inline const u32*      tex_ids_data() const noexcept { return stream_.u32_data<0>(); }
    [[nodiscard]] inline const Vec4f&    rect4_at(u32 idx) const noexcept { return stream_.v4<0>(idx); }
    [[nodiscard]] inline const Vec4f&    xform4_at(u32 idx) const noexcept { return stream_.v4<1>(idx); }
    [[nodiscard]] inline const Vec4f&    color4_at(u32 idx) const noexcept { return stream_.v4<2>(idx); }
    [[nodiscard]] inline const QuadMeta& meta_at(u32 idx) const noexcept { return meta_[idx]; }
    [[nodiscard]] inline u32             tex_id_at(u32 idx) const noexcept { return stream_.u32_at<0>(idx); }
    [[nodiscard]] inline QuadPlanes      planes() const noexcept {
        return QuadPlanes{ stream_.v4_data<0>(), stream_.v4_data<1>(), stream_.v4_data<2>(), meta_.data(), stream_.u8_data<0>(), stream_.u32_data<0>() };
    }
    [[nodiscard]] inline Rect<float> viewport_aabb(u32 idx) const noexcept {
        return planes().viewport_aabb(idx);
    }

    // Pure Branchless O(1) Readers (Summary is maintained eagerly on rebuild/patch!)
    [[nodiscard]] [[gnu::always_inline]] inline u16 stream_caps_mask() const noexcept { return static_cast<u16>(summary_.get_active_word<0>()); }
    [[nodiscard]] [[gnu::always_inline]] inline u64 stream_aux_mask() const noexcept  { return summary_.get_bit_word<0>(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 stream_max_slot() const noexcept  { return summary_.get_value<u32, 7>(); }

    [[nodiscard]] [[gnu::always_inline]] inline Area stream_area_stats(
        float screenArea, bool rootFolded, u16 = 0u
    ) const noexcept {
        if ((stream_caps_mask() & QCMD_OPAQUE) == 0u) return Area{};
        const float thr = screenArea * 0.85f;
        const u32 nonRootCnt = summary_.get_value<u32, 0>();
        const float opArea   = summary_.get_value<float, 1>();
        const float totArea  = summary_.get_value<float, 2>();
        const float max1     = summary_.get_value<float, 3>();
        const float max2     = summary_.get_value<float, 4>();
        const float a0Op     = summary_.get_value<float, 5>();
        const float a0Tot    = summary_.get_value<float, 6>();
        if (rootFolded) {
            return Area{
                opArea,
                totArea,
                std::bit_cast<float>(nonRootCnt),
                (max2 >= thr) ? 1.0f : 0.0f
            };
        }
        const u32 totCnt = nonRootCnt + ((a0Op > 0.0f) ? 1u : 0u);
        return Area{
            opArea + a0Op,
            totArea + a0Tot,
            std::bit_cast<float>(totCnt),
            (max1 >= thr) ? 1.0f : 0.0f
        };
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
        const Vec4f* const rects = stream_.v4_data<0>();
        const Vec4f* const xforms = stream_.v4_data<1>();
        const Vec4f* const colors = stream_.v4_data<2>();
        const QuadMeta* const metas = meta_.data();
        const u32* const texIds = stream_.u32_data<0>();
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

    template <typename Mask, typename TextBinderFn, typename TexLookupFn>
    inline u32 build_from_position(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup
    ) noexcept {
        return build_from_position(
            pos, st, width, height, nowMs,
            static_cast<TextBinderFn&&>(textBinder),
            static_cast<TexLookupFn&&>(texLookup),
            [](u32) noexcept -> bool { return false; }
        );
    }

    template <typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    inline u32 build_from_position(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        assert(width > 0u && height > 0u);

        const u64 curRegimeToken = pos.regime_token();
        const u32 curSpecsEpoch  = pos.specs().epoch();
        const u32 curUnitsEpoch  = pos.units().epoch();
        const u64 curDimKey      = (static_cast<u64>(width) << 32) | static_cast<u64>(height);
        const bool sameTopology  =
            (&pos == lastPosPtr_) &&
            (curRegimeToken == lastRegimeToken_) &&
            (curSpecsEpoch == lastSpecsEpoch_) &&
            (curUnitsEpoch == lastUnitsEpoch_);
        // Resolution-Independent Resize Fast Path: rescale cached plane coords in-place WITHOUT bumping streamTopoGen_,
        // so GPU retained [0..1]^2 VBO hits 100% with 0-byte re-upload (only 16B u_vp uniform changes)!
        if (__builtin_expect(sameTopology && curDimKey != lastDimKey_ && !lastHasActiveText_ && count_ > 0u, 0)) {
            const float oldW = static_cast<float>(static_cast<u32>(lastDimKey_ >> 32));
            const float oldH = static_cast<float>(static_cast<u32>(lastDimKey_));
            if (oldW > 0.0f && oldH > 0.0f) {
                const float rx = static_cast<float>(width)  / oldW;
                const float ry = static_cast<float>(height) / oldH;
                Vec4f* const rects  = stream_.v4_data<0>();
                Vec4f* const xforms = stream_.v4_data<1>();
                for (u32 i = 0u; i < count_; ++i) {
                    rects[i].x  *= rx; rects[i].y  *= ry;
                    rects[i].z  *= rx; rects[i].w  *= ry;
                    xforms[i].x *= rx; xforms[i].y *= ry;
                }
                lastDimKey_ = curDimKey;
                recompute_area_summary();
            }
        }
        const bool sameRegimeFast = sameTopology && (curDimKey == lastDimKey_);

        if (__builtin_expect(sameRegimeFast, 1)) {
            if (__builtin_expect((st.stateFlags & STATE_FLAG_HAS_DIRTY) == 0u &&
                                 !pos.has_render_dirty() &&
                                 !lastHasActiveText_ &&
                                 st.visualExactKey == lastVisualExactKey_, 1)) {
                return count_; // QuadGen::STATIC_REUSE (1-byte L1-CL1 has_render_dirty gate — 0 pose_.mask load!)
            }
            const bool renderDirtyInside = !pos.has_render_dirty() || !(pos.render_dirty_view() - lastEmittedBB_).any();
            if (__builtin_expect(!lastHasActiveText_ &&
                                 !lastHasBgCandidate_ &&
                                 !(st.dirtyBB - lastEmittedBB_).any() &&
                                 renderDirtyInside, 1)) {
                return patch_direct_inline(
                    pos, st, width, height, nowMs, curSpecsEpoch, curUnitsEpoch, texLookup, isTexOpaque);
            }
            return execute_quad_gen<QuadGen::PATCH_GENERAL>(
                pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, 0u,
                textBinder, texLookup, isTexOpaque);
        }
        const u32 rId = pos.current_regime_id();
        assert(st.regimeId == rId && "build_from_position contract: st must be the active StateInfo of pos");
        const u32 curPosEpoch = pos.configuration_epoch();
        const RegimeQuadPlan& candPlan = regimePlans_[rId & (REGIME_PLAN_CAP - 1u)];
        if (__builtin_expect(
                (&pos == regimePlanPosPtr_) &&
                (curPosEpoch == regimePlanPosEpoch_) &&
                (curSpecsEpoch == regimePlanSpecsEpoch_) &&
                (curUnitsEpoch == regimePlanUnitsEpoch_) &&
                (candPlan.gen == curPlanGen_) &&
                (candPlan.regimeId == rId), 1))
        {
            return execute_quad_gen_impl<QuadGen::REGIME_PLAN>(
                pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, rId,
                [](u32, float, u16&, u32&) noexcept {}, texLookup, isTexOpaque);
        }
        return execute_quad_gen<QuadGen::FULL_REBUILD>(
            pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, rId,
            textBinder, texLookup, isTexOpaque);
    }

private:
    inline void ensure_stream_capacity(u32 minCmds) noexcept {
        stream_.ensure(minCmds);
        if (meta_.capacity() < minCmds + 2u) [[unlikely]] {
            meta_.ensure_zeroed(minCmds + 2u);
        }
    }

    [[gnu::always_inline]] inline void write_sentinel(u32 idx) noexcept {
        meta_[idx] = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, static_cast<u8>(CMD_SENTINEL_END), 0u, 0u, 0u };
        stream_.v4<0>(idx) = Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    [[gnu::always_inline]] inline void clear_soa_tail(u32 n) noexcept {
        stream_.clear_tail(n);
    }

    // Shared 128-bit SIMD Pure-Box Projection + 6-way Viewport Bounds Check (SSOT for REGIME_PLAN & PATCH_DIRECT!)
    [[nodiscard]] [[gnu::always_inline]] static inline bool patch_pure_box_rect(
        const Vec4f& srcBox,
        Vec4f& dstRect,
        float sx, float sy,
        float widthF, float heightF,
        bool& ioSizeChanged
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t sb  = wasm_f32x4_mul(wasm_v128_load(srcBox.data()), wasm_f32x4_make(sx, sy, sx, sy));
        const v128_t xy0 = wasm_i32x4_shuffle(sb, sb, 0, 1, 0, 1);
        const v128_t wh  = wasm_f32x4_sub(sb, xy0);
        const v128_t gt0 = wasm_f32x4_gt(wasm_i32x4_shuffle(sb, wh, 2, 3, 6, 7), wasm_f32x4_splat(0.0f));
        const v128_t ltV = wasm_f32x4_lt(sb, wasm_f32x4_make(widthF, heightF, 0.0f, 0.0f));
        if (__builtin_expect((wasm_i32x4_bitmask(gt0) == 15) & ((wasm_i32x4_bitmask(ltV) & 3) == 3), 1)) {
            const v128_t newRect = wasm_i32x4_shuffle(sb, wh, 0, 1, 6, 7);
            const v128_t oldRect = wasm_v128_load(dstRect.data());
            if (__builtin_expect((wasm_i32x4_bitmask(wasm_f32x4_eq(oldRect, newRect)) & 0xC) != 0xC, 0)) {
                ioSizeChanged = true;
            }
            wasm_v128_store(dstRect.data(), newRect);
            return true;
        }
        return false;
#else
        const float qX = srcBox.x * sx;
        const float qY = srcBox.y * sy;
        const float qW = stockcut::max(0.0f, (srcBox.z - srcBox.x) * sx);
        const float qH = stockcut::max(0.0f, (srcBox.w - srcBox.y) * sy);
        if (__builtin_expect(
                ((qX + qW) > 0.0f) & (qX < widthF) & ((qY + qH) > 0.0f) & (qY < heightF) & (qW > 0.0f) & (qH > 0.0f), 1)) {
            if (__builtin_expect((dstRect.z != qW) | (dstRect.w != qH), 0)) ioSizeChanged = true;
            dstRect = Vec4f{qX, qY, qW, qH};
            return true;
        }
        return false;
#endif
    }

    inline void recompute_area_summary() noexcept {
        summary_.set_value<0>(Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f });
        summary_.set_value<4>(0.0f);
        summary_.set_value<5>(0.0f);
        summary_.set_value<6>(0.0f);
        const u32 n = count_;
        if (n == 0u || (stream_caps_mask() & QCMD_OPAQUE) == 0u) return;
        const Vec4f* const rects = stream_.v4_data<0>();
        const u8*    const fl    = stream_.u8_data<0>();
        const float a0 = rects[0].z * rects[0].w;
        summary_.set_value<6>(a0);
        summary_.set_value<5>(((fl[0] & QCMD_OPAQUE) != 0u) ? a0 : 0.0f);
        u32 opCnt = 0u;
        float opArea = 0.0f, totArea = 0.0f, max1 = 0.0f, max2 = 0.0f;
        for (u32 ci = 1u; ci < n; ++ci) {
            const float a = rects[ci].z * rects[ci].w;
            totArea += a;
            if ((fl[ci] & QCMD_OPAQUE) != 0u) {
                ++opCnt;
                opArea += a;
                if (a > max1) max1 = a;
                if (ci >= 2u && a > max2) max2 = a;
            }
        }
        summary_.set_value<0>(opCnt);
        summary_.set_value<1>(opArea);
        summary_.set_value<2>(totArea);
        summary_.set_value<3>(max1);
        summary_.set_value<4>(max2);
    }

    // Eager Single-Pass Monoid Summary (delegates SIMD128 folds to Tensor<3,1,1>!)
    inline void recompute_summary(const Specs& specs) noexcept {
        const u32 n = count_;
        if (n == 0u) { summary_ = Summary{}; return; }
        const u8*       const fl = stream_.u8_data<0>();
        const QuadMeta* const mt = meta_.data();
        u16 caps = static_cast<u16>(stream_.or_reduce_u8<0>(n) & 0x7Fu);
        if (stream_.has_multi_nonzero_u32<0>(n)) caps |= static_cast<u16>(QCMD_MULTI_TEX);
        u64 aux = 0ULL;
        if ((caps & QCMD_HAS_SPEC) != 0u) [[unlikely]] {
            const bool checkProj = specs.any_project();
#if defined(__wasm_simd128__)
            const v128_t vHasSpec = wasm_i8x16_splat(static_cast<i8>(QCMD_HAS_SPEC));
            const v128_t vZ8      = wasm_i8x16_splat(0);
            for (u32 i = 0u; i < n; i += 16u) {
                u32 mask = static_cast<u32>(wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_and(wasm_v128_load(fl + i), vHasSpec), vZ8)));
                while (mask != 0u) {
                    const u32 bit = static_cast<u32>(__builtin_ctz(mask));
                    mask &= (mask - 1u);
                    const auto& sp = specs.at<false>(mt[i + bit].slot);
                    aux |= sp.auxMask;
                    if (checkProj && sp.has_project()) caps |= static_cast<u16>(QCMD_HAS_PROJ);
                    if (sp.needs_backdrop()) caps |= static_cast<u16>(QCMD_HAS_BACKDROP);
                }
            }
#else
            for (u32 i = 0u; i < n; ++i) {
                if ((fl[i] & QCMD_HAS_SPEC) != 0u) {
                    const auto& sp = specs.at<false>(mt[i].slot);
                    aux |= sp.auxMask;
                    if (checkProj && sp.has_project()) caps |= static_cast<u16>(QCMD_HAS_PROJ);
                    if (sp.needs_backdrop()) caps |= static_cast<u16>(QCMD_HAS_BACKDROP);
                }
            }
#endif
        }
        u32 maxSlot = 0u;
        for (u32 i = 0u; i < n; ++i) {
            const u32 s = mt[i].slot;
            if (s != ROOT_SLOT_SENTINEL && s > maxSlot) maxSlot = s;
        }
        const QuadMeta& m0 = mt[0];
        const u32 lw = static_cast<u32>(lastDimKey_ >> 32);
        const u32 lh = static_cast<u32>(lastDimKey_);
        if (m0.renderMode == QUAD_MODE_COLOR &&
            (fl[0] & (QCMD_OPAQUE | QCMD_HAS_SPEC | QCMD_HW_BLEND | QCMD_HAS_UNITS | QCMD_HAS_SURFACE)) == QCMD_OPAQUE &&
            (m0.slot == ROOT_SLOT_SENTINEL ||
             (lw > 0u && lh > 0u &&
              stream_.v4<1>(0).z == 0.0f &&
              stream_.v4<0>(0).x <= 0.0f && stream_.v4<0>(0).y <= 0.0f &&
              (stream_.v4<0>(0).x + stream_.v4<0>(0).z) >= static_cast<float>(lw) &&
              (stream_.v4<0>(0).y + stream_.v4<0>(0).w) >= static_cast<float>(lh)))) {
            caps |= static_cast<u16>(QCMD_ROOT_FOLDED);
        }
        summary_.set_active_word<0>(caps);
        summary_.set_bit_word<0>(aux);
        summary_.set_value<7>(maxSlot);
        recompute_area_summary();
    }

    template <typename Mask, typename TexLookupFn, typename TexOpaqueFn>
    [[gnu::always_inline]] inline u32 patch_direct_inline(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u32 curSpecsEpoch,
        u32 curUnitsEpoch,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        return execute_quad_gen<QuadGen::PATCH_DIRECT>(
            pos, st, width, height, nowMs, lastRegimeToken_, curSpecsEpoch, curUnitsEpoch, 0u,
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
        u32 curSpecsEpoch,
        u32 curUnitsEpoch,
        u32 rId,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        if constexpr (Gen != QuadGen::PATCH_DIRECT) {
            return execute_quad_gen_slow<Gen>(
                pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, rId,
                textBinder, texLookup, isTexOpaque);
        }
        return execute_quad_gen_impl<QuadGen::PATCH_DIRECT>(
            pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, rId,
            textBinder, texLookup, isTexOpaque);
    }

    template <QuadGen Gen, typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    [[gnu::noinline]] u32 execute_quad_gen_slow(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u64 curRegimeToken,
        u32 curSpecsEpoch,
        u32 curUnitsEpoch,
        u32 rId,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        return execute_quad_gen_impl<Gen>(
            pos, st, width, height, nowMs, curRegimeToken, curSpecsEpoch, curUnitsEpoch, rId,
            textBinder, texLookup, isTexOpaque);
    }

    template <QuadGen Gen, typename Mask, typename TextBinderFn, typename TexLookupFn, typename TexOpaqueFn>
    inline u32 execute_quad_gen_impl(
        Position<Mask>& pos,
        const StateInfo<Mask>& st,
        u32 width,
        u32 height,
        double nowMs,
        u64 curRegimeToken,
        u32 curSpecsEpoch,
        u32 curUnitsEpoch,
        u32 rId,
        TextBinderFn&& textBinder,
        TexLookupFn&& texLookup,
        TexOpaqueFn&& isTexOpaque
    ) noexcept {
        static_assert(Gen != QuadGen::STATIC_REUSE, "STATIC_REUSE returns before execute_quad_gen");

        // ULTRA-FAST PRE-BAKED REGIME SNAPSHOT (runs BEFORE float divides, Specs, unit::Arena, eval* loads!)
        if constexpr (Gen == QuadGen::REGIME_PLAN) {
            ++regimePlanHits_;
            const u32 planIdx = rId & (REGIME_PLAN_CAP - 1u);
            const RegimeQuadPlan& plan = regimePlans_[planIdx];
            const u32 curRootColor = pos.active_root_color_packed();

            if (__builtin_expect(
                    plan.bakedCount != 0u &&
                    width == static_cast<u32>(plan.bakedW) &&
                    height == static_cast<u32>(plan.bakedH) &&
                    curRootColor == plan.bakedRootColor, 1)) {
                const u32 outCount = plan.bakedCount;
                assert(stream_.capacity() >= outCount + 2u && slotToCmd_.capacity() >= pos.capacity_slots());
                const u32 b0 = plan.bakedBegin;
                Vec4f*    const dRect  = stream_.v4_data<0>();
                Vec4f*    const dXform = stream_.v4_data<1>();
                Vec4f*    const dColor = stream_.v4_data<2>();
                QuadMeta* const dMeta  = meta_.data();
                u8*       const dFlags = stream_.u8_data<0>();
                u32*      const dTex   = stream_.u32_data<0>();
                const Vec4f*    const sRect  = baked_.v4_data<0>()  + b0;
                const Vec4f*    const sXform = baked_.v4_data<1>()  + b0;
                const Vec4f*    const sColor = baked_.v4_data<2>()  + b0;
                const QuadMeta* const sMeta  = bakedMetaPool_.data() + b0;
                const u32*      const sTex   = baked_.u32_data<0>()  + b0;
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
                lastEmittedBB_.clear();
                const u32 nSlots = plan.slotCount;
                const u32 bgPos  = plan.bgInsertPos;
                for (u32 i = 0u; i < nSlots; ++i) {
                    const u32 s = plan.sortedSlots[i];
                    slotToCmd_[s] = static_cast<u16>(i + static_cast<u32>(i >= bgPos));
                    lastEmittedBB_.set_bit(s);
                }

                // Unified Baked Regime Commit:
                // - vm == 0: 0 float divides, 0 Specs/Arena, 0 Summary loops!
                // - vm != 0: 16B SIMD128 rect4_ patch directly from flat const FrameBlock*!
                const FrameBlock* const fbs = pos.bake_frame_blocks(st);
                u32 vm = plan.varyingIdxMask;
                bool allPureOk = true;
                bool snapSizeChanged = false;
                if (__builtin_expect(vm != 0u, 0)) {
                    const float widthF = static_cast<float>(width);
                    const float heightF = static_cast<float>(height);
                    const float sx = widthF / pos.stage_w();
                    const float sy = heightF / pos.stage_h();
                    while (vm != 0u) {
                        const u32 i = static_cast<u32>(__builtin_ctz(vm));
                        vm &= (vm - 1u);
                        const u32 cmdIdx = i + static_cast<u32>(i >= bgPos);
                        const FrameBlock& fb = fbs[plan.sortedSlots[i]];
                        const Vec4f fbBox = fb.template get_value<Vec4f, fb_reg::X0>();
                        if (__builtin_expect((dFlags[cmdIdx] & QFLAG_PURE_BOX) == 0u, 0) ||
                            !patch_pure_box_rect(fbBox, dRect[cmdIdx], sx, sy, widthF, heightF, snapSizeChanged)) {
                            allPureOk = false;
                            break;
                        }
                    }
                }
                if (__builtin_expect(allPureOk, 1)) {
                    write_sentinel(outCount);
                    count_ = outCount;
                    culledCount_ = 0u;
                    lastPosPtr_ = &pos;
                    lastRegimeToken_ = curRegimeToken;
                    lastTopologyEpoch_ = pos.topology_epoch();
                    lastSpecsEpoch_ = curSpecsEpoch;
                    lastUnitsEpoch_ = curUnitsEpoch;
                    lastDimKey_ = (static_cast<u64>(width) << 32) | static_cast<u64>(height);
                    lastRootColor_ = curRootColor;
                    lastVisualExactKey_ = st.visualExactKey;
                    lastHasActiveText_ = false;
                    lastHasBgCandidate_ = false;
                    lastFullMasksValid_ = false;
                    ++streamTopoGen_;
                    summary_ = regimeSummaries_[planIdx];
                    if (snapSizeChanged) [[unlikely]] { recompute_area_summary(); }
                    pos.clear_render_dirty();
                    return outCount;
                }
            }
        }

        const float widthF = static_cast<float>(width);
        const float heightF = static_cast<float>(height);
        const float baseW = pos.stage_w();
        const float baseH = pos.stage_h();
        assert(baseW > 0.0f && baseH > 0.0f);
        const float sx = widthF / baseW;
        const float sy = heightF / baseH;
        // CONVERGENCE 2: Single flat const FrameBlock* (64B Block<12,1> Uniform Buffer) read boundary!
        const FrameBlock* const frameBlocks = pos.bake_frame_blocks(st);

        // Zero-probe O(1) capability flag projection directly from FrameBlock::bits (0 Specs/Units/Surface probes!)
        const auto compute_slot_caps_flags = [&](
            const FrameBlock& fb, u8 renderMode, u32 texId, float quadW, float quadH, float alpha
        ) noexcept -> u8 {
            const u64 fbits = fb.template get_bit_word<0>();
            u8 f = static_cast<u8>(
                (((fbits >> fb_bit::FLOW_TEXT)   & 1ULL) ? QCMD_FLOW_TEXT   : 0u) |
                (((fbits >> fb_bit::HAS_UNITS)   & 1ULL) ? QCMD_HAS_UNITS   : 0u) |
                (((fbits >> fb_bit::HAS_SPEC)    & 1ULL) ? QCMD_HAS_SPEC    : 0u) |
                (((fbits >> fb_bit::HW_BLEND)    & 1ULL) ? QCMD_HW_BLEND    : 0u) |
                (((fbits >> fb_bit::NO_PULL)     & 1ULL) ? QCMD_NO_PULL     : 0u) |
                (((fbits >> fb_bit::HAS_SURFACE) & 1ULL) ? QCMD_HAS_SURFACE : 0u));
            if (renderMode == QUAD_MODE_TEXT) f |= QCMD_NO_PULL;
            if (((fbits >> fb_bit::CAN_OPAQUE) & 1ULL) != 0ULL && quadW > 0.0f && quadH > 0.0f && alpha >= 0.999f) {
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
            const FrameBlock& fb = frameBlocks[slot];
            Vec4f bx = fb.template get_value<Vec4f, fb_reg::X0>();
            glyphSlot = 0u;
            atlasTex = 0u;
            const u8 opCode = fb.template get_value<u8, fb_bit::OPCODE_LO, 8>();
            if constexpr (Gen != QuadGen::PATCH_DIRECT && Gen != QuadGen::REGIME_PLAN) {
                if (opCode == CMD_DRAW_TEXT) {
                    textBinder(slot, sx, glyphSlot, atlasTex);
                    if (fb.template get_value<u8, fb_bit::TRACK_MODE_LO, 4>() != static_cast<u8>(TrackMode::Kinematic)) {
                        bx = fb.template get_value<Vec4f, fb_reg::X0>();
                    }
                }
            }
            quadX = bx.x * sx;
            quadY = bx.y * sy;
            quadW = stockcut::max(0.0f, (bx.z - bx.x) * sx);
            quadH = stockcut::max(0.0f, (bx.w - bx.y) * sy);

            if (__builtin_expect(!fb.template get_value<bool, fb_bit::CUSTOM_PIVOT, 1>(), 1)) {
                pivotX = quadX + quadW * 0.5f;
                pivotY = quadY + quadH * 0.5f;
            } else {
                pivotX = fb.template get_value<float, fb_reg::PIVOT_X>() * sx;
                pivotY = fb.template get_value<float, fb_reg::PIVOT_Y>() * sy;
            }

            rotRad = fb.template get_value<float, fb_reg::ROTATE_DEG>() * DEG_TO_RAD_F32;

            if (__builtin_expect(fb.template get_value<bool, fb_bit::HAS_PROJECT, 1>(), 0)) {
                return (quadW > 0.0f) & (quadH > 0.0f);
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
            wasm_v128_store(stream_.v4<0>(cmdIdx).data(), z);
            wasm_v128_store(stream_.v4<1>(cmdIdx).data(), z);
            wasm_v128_store(stream_.v4<2>(cmdIdx).data(), z);
#else
            stream_.v4<0>(cmdIdx) = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
            stream_.v4<1>(cmdIdx) = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
            stream_.v4<2>(cmdIdx) = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
#endif
            meta_[cmdIdx]            = QuadMeta{ static_cast<u16>(slot), 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 0u, 0u };
            stream_.u8_at<0>(cmdIdx) = 0u;
            stream_.u32_at<0>(cmdIdx)= 0u;
        };

        const auto commit_quad_step2 = [&](
            u32 cmdIdx,
            u32 slot,
            float quadX, float quadY, float quadW, float quadH,
            float pivotX, float pivotY, float rotRad,
            u16 glyphSlot, u32 atlasTex
        ) noexcept {
            const FrameBlock& fb = frameBlocks[slot];
            const u8 opCode = fb.template get_value<u8, fb_bit::OPCODE_LO, 8>();
            const float op  = fb.template get_value<float, fb_reg::OPACITY>();
#if defined(__wasm_simd128__)
            wasm_v128_store(stream_.v4<0>(cmdIdx).data(), wasm_f32x4_make(quadX, quadY, quadW, quadH));
            wasm_v128_store(stream_.v4<1>(cmdIdx).data(), wasm_f32x4_make(pivotX, pivotY, rotRad, 0.0f));
#else
            stream_.v4<0>(cmdIdx) = Vec4f{quadX, quadY, quadW, quadH};
            stream_.v4<1>(cmdIdx) = Vec4f{pivotX, pivotY, rotRad, 0.0f};
#endif
            // Stockfish unsigned ordinal range check: CMD_DRAW_IMAGE(4)..CMD_DRAW_VIDEO(5) in 1 sub + 1 cmp!
            static_assert(CMD_DRAW_VIDEO == CMD_DRAW_IMAGE + 1u, "CMD_DRAW_IMAGE..CMD_DRAW_VIDEO contiguous invariant");
            if (__builtin_expect((static_cast<u32>(opCode) - CMD_DRAW_IMAGE) <= 1u, 1)) {
                const u32 texId = texLookup(slot, fb.template get_value<u32, fb_reg::RESOURCE_ID>());
                meta_[cmdIdx] = QuadMeta{ static_cast<u16>(slot), 0u, opCode, QUAD_MODE_TEXTURE, 1u, 0u };
#if defined(__wasm_simd128__)
                wasm_v128_store(stream_.v4<2>(cmdIdx).data(), wasm_f32x4_make(1.0f, 1.0f, 1.0f, op));
#else
                stream_.v4<2>(cmdIdx) = Vec4f{1.0f, 1.0f, 1.0f, op};
#endif
                stream_.u32_at<0>(cmdIdx) = texId;
                u8 fl = compute_slot_caps_flags(fb, QUAD_MODE_TEXTURE, texId, quadW, quadH, op);
                if (fb.template get_value<bool, fb_bit::PURE_BOX, 1>() && texId != 0u && quadW > 0.0f && quadH > 0.0f) {
                    fl |= QFLAG_PURE_BOX;
                }
                stream_.u8_at<0>(cmdIdx) = fl;
                return;
            }

            u32 texId = 0u;
            u8 rMode = QUAD_MODE_COLOR;
            u16 gSlot = 0u;
            u8 hasTextBg = 0u;
            float cr = 1.0f, cg = 1.0f, cb = 1.0f, ca = op;
            bool handledText = false;
            if constexpr (Gen != QuadGen::PATCH_DIRECT && Gen != QuadGen::REGIME_PLAN) {
                if (opCode == CMD_DRAW_TEXT) {
                    gSlot = glyphSlot;
                    texId = atlasTex;
                    rMode = QUAD_MODE_TEXT;
                    const ColorRGBA pm = rgba::premult(rgba::from_packed(fb.template get_value<u32, fb_reg::COLOR_RGBA>()), op);
                    cr = pm.x; cg = pm.y; cb = pm.z; ca = pm.w;
                    hasTextBg = fb.template get_value<bool, fb_bit::HAS_TEXT_BG, 1>() ? 1u : 0u;
                    handledText = true;
                }
            } else {
                assert(opCode != CMD_DRAW_TEXT && "CMD_DRAW_TEXT unreachable in PATCH_DIRECT/REGIME_PLAN");
            }
            if (!handledText) {
                if (opCode == CMD_DRAW_PATH) {
                    texId = texLookup(slot, 0u);
                    rMode = (texId != 0u) ? QUAD_MODE_TEXTURE : QUAD_MODE_COLOR;
                    const bool hasStroke = fb.template get_value<bool, fb_bit::PATH_STROKE, 1>();
                    if (!(hasStroke && texId != 0u)) {
                        const ColorRGBA pm = rgba::premult(rgba::from_packed(fb.template get_value<u32, fb_reg::COLOR_RGBA>()), op);
                        cr = pm.x; cg = pm.y; cb = pm.z; ca = pm.w;
                    }
                } else {
                    const ColorRGBA pm = rgba::premult(rgba::from_packed(fb.template get_value<u32, fb_reg::COLOR_RGBA>()), op);
                    cr = pm.x; cg = pm.y; cb = pm.z; ca = pm.w;
                }
            }
#if defined(__wasm_simd128__)
            wasm_v128_store(stream_.v4<2>(cmdIdx).data(), wasm_f32x4_make(cr, cg, cb, ca));
#else
            stream_.v4<2>(cmdIdx) = Vec4f{cr, cg, cb, ca};
#endif
            meta_[cmdIdx]             = QuadMeta{ static_cast<u16>(slot), gSlot, opCode, rMode, 1u, hasTextBg };
            stream_.u32_at<0>(cmdIdx) = (rMode != QUAD_MODE_COLOR) ? texId : 0u;
            stream_.u8_at<0>(cmdIdx)  = compute_slot_caps_flags(fb, rMode, texId, quadW, quadH, ca);
        };

        constexpr u32 kDrawableOpMask =
            (1u << CMD_DRAW_RECT) | (1u << CMD_DRAW_TEXT) |
            (1u << CMD_DRAW_IMAGE) | (1u << CMD_DRAW_VIDEO) | (1u << CMD_DRAW_PATH);

        // ULTRA-FAST 16B-ONLY PATCH_DIRECT directly from flat FrameBlock::reg[0..3]!
        bool patchTopoChanged = false;
        bool patchSizeChanged = false;
        const auto patchSlotInPlace = [&](u32 slot) noexcept {
            const u16 cmdIdx = slotToCmd_[slot];
            assert(cmdIdx < count_);
            const FrameBlock& fb = frameBlocks[slot];
            if (__builtin_expect((stream_.u8_at<0>(cmdIdx) & QFLAG_PURE_BOX) != 0u, 1)) {
                const Vec4f fbBox = fb.template get_value<Vec4f, fb_reg::X0>();
                if (patch_pure_box_rect(fbBox, stream_.v4<0>(cmdIdx), sx, sy, widthF, heightF, patchSizeChanged)) {
                    return;
                }
                stream_.u8_at<0>(cmdIdx) &= static_cast<u8>(~QFLAG_PURE_BOX);
                patchTopoChanged = true;
            }
            if (__builtin_expect(cmdIdx == 0u, 0)) patchTopoChanged = true;
            const QuadMeta& qm = meta_[cmdIdx];
            const bool nonTextOp = (Gen == QuadGen::PATCH_DIRECT) ? true : (qm.opCode != CMD_DRAW_TEXT);
            const bool isVis = fb.template get_value<bool, fb_bit::VISIBLE, 1>();
            if (__builtin_expect(
                    fb.template get_value<u8, fb_bit::ANIM_PLANES, 8>() == Plane::Opacity &&
                    isVis &&
                    qm.visible != 0u &&
                    nonTextOp, 0)) {
                const float newAlpha = fb.template get_value<float, fb_reg::OPACITY>();
                const float oldAlpha = stream_.v4<2>(cmdIdx).w;
                if (newAlpha > OPACITY_EPSILON &&
                    ((newAlpha >= 0.999f) == (oldAlpha >= 0.999f))) {
                    if (qm.renderMode == QUAD_MODE_COLOR) {
                        stream_.v4<2>(cmdIdx) = rgba::premult(rgba::from_packed(fb.template get_value<u32, fb_reg::COLOR_RGBA>()), newAlpha);
                    } else {
                        stream_.v4<2>(cmdIdx).w = newAlpha;
                    }
                    return;
                }
            }
            const u8 opCode = fb.template get_value<u8, fb_bit::OPCODE_LO, 8>();
            if (__builtin_expect(
                    isVis &
                    !fb.template get_value<bool, fb_bit::NON_ZERO_ROT, 1>() &
                    !fb.template get_value<bool, fb_bit::CUSTOM_PIVOT, 1>() &
                    (qm.visible != 0u) &
                    (qm.renderMode == QUAD_MODE_TEXTURE) &
                    (qm.opCode == opCode), 1)) {
                const Vec4f fbBox = fb.template get_value<Vec4f, fb_reg::X0>();
                const float qX = fbBox.x * sx;
                const float qY = fbBox.y * sy;
                const float qW = stockcut::max(0.0f, (fbBox.z - fbBox.x) * sx);
                const float qH = stockcut::max(0.0f, (fbBox.w - fbBox.y) * sy);
                if (__builtin_expect(((qX + qW) > 0.0f) & (qX < widthF) & ((qY + qH) > 0.0f) & (qY < heightF), 1)) {
                    Vec4f& dstRect = stream_.v4<0>(cmdIdx);
                    const bool oldZeroArea = (dstRect.z <= 0.0f) | (dstRect.w <= 0.0f);
                    if (__builtin_expect((dstRect.z != qW) | (dstRect.w != qH), 0)) patchSizeChanged = true;
#if defined(__wasm_simd128__)
                    wasm_v128_store(dstRect.data(), wasm_f32x4_make(qX, qY, qW, qH));
#else
                    dstRect = Vec4f{qX, qY, qW, qH};
#endif
                    const u32 newTex = texLookup(slot, fb.template get_value<u32, fb_reg::RESOURCE_ID>());
                    const float newAlpha = fb.template get_value<float, fb_reg::OPACITY>();
                    const float oldAlpha = stream_.v4<2>(cmdIdx).w;
                    if (__builtin_expect(newAlpha != oldAlpha, 0)) {
                        stream_.v4<2>(cmdIdx).w = newAlpha;
                    }
                    if (__builtin_expect(
                            (newTex != stream_.u32_at<0>(cmdIdx)) |
                            ((newAlpha >= 0.999f) != (oldAlpha >= 0.999f)) |
                            oldZeroArea | (qW <= 0.0f) | (qH <= 0.0f), 0)) {
                        stream_.u32_at<0>(cmdIdx) = newTex;
                        u8 fl = compute_slot_caps_flags(fb, QUAD_MODE_TEXTURE, newTex, qW, qH, newAlpha);
                        if (fb.template get_value<bool, fb_bit::PURE_BOX, 1>() && newTex != 0u && qW > 0.0f && qH > 0.0f) {
                            fl |= QFLAG_PURE_BOX;
                        }
                        stream_.u8_at<0>(cmdIdx) = fl;
                        patchTopoChanged = true;
                    }
                    return;
                }
                commit_quad_sink(cmdIdx, slot);
                patchTopoChanged = true;
                return;
            }
            patchTopoChanged = true;
            const bool preVis = isVis &
                                ((fb.template get_value<float, fb_reg::OPACITY>() > OPACITY_EPSILON) |
                                 fb.template get_value<bool, fb_bit::FLOW_TEXT, 1>()) &
                                ((kDrawableOpMask & (1u << opCode)) != 0u);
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
            if (__builtin_expect(!pos.has_render_dirty(), 0)) {
                st.dirtyBB.for_each_active(patchSlotInPlace);
            } else {
                (pos.render_dirty_view() | st.dirtyBB).for_each_active(patchSlotInPlace);
                pos.clear_render_dirty();
            }
            lastVisualExactKey_ = st.visualExactKey;
            if (patchTopoChanged) [[unlikely]] { ++streamTopoGen_; recompute_summary(pos.specs()); }
            else if (patchSizeChanged) [[unlikely]] { recompute_area_summary(); }
            return count_;
        }

        if constexpr (Gen == QuadGen::REGIME_PLAN) {
            // Unbaked / resized / non-pure-box fallback for REGIME_PLAN (baked fast path already returned at top!)
            const u32 planIdx = rId & (REGIME_PLAN_CAP - 1u);
            const RegimeQuadPlan& plan = regimePlans_[planIdx];
            ensure_stream_capacity(static_cast<u32>(plan.slotCount) + 1u);
            assert(slotToCmd_.capacity() >= pos.capacity_slots());

            u32 outCount = 0u;
            u32 culled = 0u;
            lastEmittedBB_.clear();
            const auto emitBgFast = [&]() noexcept {
                const ColorRGBA bgCol = rgba::premult(pos.active_root_color(), 1.0f);
#if defined(__wasm_simd128__)
                wasm_v128_store(stream_.v4<0>(outCount).data(), wasm_f32x4_make(0.0f, 0.0f, widthF, heightF));
                wasm_v128_store(stream_.v4<1>(outCount).data(), wasm_f32x4_make(widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f));
                wasm_v128_store(stream_.v4<2>(outCount).data(), wasm_v128_load(bgCol.data()));
#else
                stream_.v4<0>(outCount) = Vec4f{0.0f, 0.0f, widthF, heightF};
                stream_.v4<1>(outCount) = Vec4f{widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f};
                stream_.v4<2>(outCount) = bgCol;
#endif
                meta_[outCount]             = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 1u, 0u };
                stream_.u8_at<0>(outCount)  = (bgCol.w >= 0.999f) ? QCMD_OPAQUE : 0u;
                stream_.u32_at<0>(outCount) = 0u;
                ++outCount;
            };
            const u32 n = plan.slotCount;
            const u32 bgPos = plan.bgInsertPos;
            const u16* const slots = (n <= 8u) ? plan.sortedSlots.data() : (planSlotsPool_.data() + plan.poolBegin);
            for (u32 i = 0u; i < n; ++i) {
                if (i == bgPos) emitBgFast();
                if (i + 4u < n) [[likely]] {
                    __builtin_prefetch(&frameBlocks[slots[i + 4u]], 0, 1);
                }
                const u32 slot = slots[i];
                const FrameBlock& fb = frameBlocks[slot];
                if (!fb.template get_value<bool, fb_bit::VISIBLE, 1>() |
                    (!fb.template get_value<bool, fb_bit::FLOW_TEXT, 1>() & (fb.template get_value<float, fb_reg::OPACITY>() <= OPACITY_EPSILON))) continue;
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
            lastSpecsEpoch_ = curSpecsEpoch;
            lastUnitsEpoch_ = curUnitsEpoch;
            lastDimKey_ = (static_cast<u64>(width) << 32) | static_cast<u64>(height);
            lastRootColor_ = pos.active_root_color_packed();
            lastVisualExactKey_ = st.visualExactKey;
            lastHasActiveText_ = false;
            lastHasBgCandidate_ = false;
            lastFullMasksValid_ = false;
            ++streamTopoGen_;
            recompute_summary(pos.specs());
            pos.clear_render_dirty();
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
        const auto bgTypeBB = pos.template by_type_bb<MediaType::Background>();
        const bool hasBgCandidate = (active & bgTypeBB).any();

        constexpr bool kSameRegimeKnown = (Gen == QuadGen::PATCH_GENERAL);
        const bool sameHeaderTopology = kSameRegimeKnown || (
            lastFullMasksValid_ &&
            (&pos == lastPosPtr_) &&
            (curTopologyEpoch == lastTopologyEpoch_) &&
            (curSpecsEpoch == lastSpecsEpoch_) &&
            (curUnitsEpoch == lastUnitsEpoch_) &&
            (((static_cast<u64>(width) << 32) | static_cast<u64>(height)) == lastDimKey_) &&
            (curRootColor == lastRootColor_) &&
            (active == lastActiveBB_) &&
            (rawOccludedActive == lastRawOccludedBB_) &&
            (rawUpperOpaqueTiles == lastRawUpperOpaqueTiles_));

        if constexpr (!kSameRegimeKnown) {
            if (__builtin_expect(sameHeaderTopology &&
                                 !st.dirtyBB.any() &&
                                 !pos.has_render_dirty() &&
                                 !hasActiveText &&
                                 st.visualExactKey != 0ULL &&
                                 st.visualExactKey == lastVisualExactKey_, 1)) {
                lastRegimeToken_ = curRegimeToken;
                lastHasActiveText_ = false;
                lastHasBgCandidate_ = hasBgCandidate;
                return count_;
            }
        }

        const auto visualExpr = (active & pos.eval_visible_bb() & pos.drawable_visual_bb()) - culledSlotsBB;
        const auto opaqueCandidateBB = visualExpr & bgTypeBB;

        if (__builtin_expect(sameHeaderTopology, 1)) {
            const auto resolvedVisExpr = visualExpr - lastResolvedOccludedBB_;
            auto trySameHeaderPatch = [&](const auto& dirtyExpr) noexcept -> bool {
                const bool hasDirtyOpaque = hasBgCandidate && (dirtyExpr & opaqueCandidateBB).any();
                const bool unallocatedBecameVisible =
                    (((dirtyExpr | textActiveExpr) & resolvedVisExpr) - lastEmittedBB_).any();
                if (!hasDirtyOpaque && !unallocatedBecameVisible) {
                    ((dirtyExpr | textActiveExpr) & lastEmittedBB_).for_each_active(patchSlotInPlace);
                    lastRegimeToken_ = curRegimeToken;
                    lastVisualExactKey_ = st.visualExactKey;
                    lastHasActiveText_ = hasActiveText;
                    lastHasBgCandidate_ = hasBgCandidate;
                    write_sentinel(count_);
                    if (patchTopoChanged) [[unlikely]] { ++streamTopoGen_; recompute_summary(pos.specs()); }
                    else if (patchSizeChanged) [[unlikely]] { recompute_area_summary(); }
                    pos.clear_render_dirty();
                    return true;
                }
                return false;
            };
            const bool patched = pos.has_render_dirty()
                ? trySameHeaderPatch(st.dirtyBB | pos.render_dirty_view())
                : trySameHeaderPatch(st.dirtyBB);
            if (patched) {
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
                    const FrameBlock& fb = frameBlocks[bgSlot];
                    const float fbOp = fb.template get_value<float, fb_reg::OPACITY>();
                    if (!fb.template get_value<bool, fb_bit::VISIBLE, 1>() || fbOp <= OPACITY_EPSILON) continue;
                    const u32 resId = fb.template get_value<u32, fb_reg::RESOURCE_ID>();
                    const Vec4f fbBox = fb.template get_value<Vec4f, fb_reg::X0>();
                    if (!pos.non_occluder_bb().test_bit(bgSlot) &&
                        fbOp >= OPACITY_OPAQUE_MIN &&
                        fb.template get_value<float, fb_reg::ROTATE_DEG>() == 0.0f &&
                        static_cast<u32>(fb.template get_active_word<0>()) == 0u &&
                        ((resId >> 24) == INVALID_U8) &&
                        fbBox.x <= 0.0f && fbBox.y <= 0.0f &&
                        fbBox.z >= stageW && fbBox.w >= stageH) {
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
                        const FrameBlock& fb = frameBlocks[slot];
                        const float fbOp = fb.template get_value<float, fb_reg::OPACITY>();
                        if (!fb.template get_value<bool, fb_bit::VISIBLE, 1>() || fbOp <= OPACITY_EPSILON) continue;
                        const u8 opCode = fb.template get_value<u8, fb_bit::OPCODE_LO, 8>();
                        const u32 resId = fb.template get_value<u32, fb_reg::RESOURCE_ID>();
                        const float fbRot = fb.template get_value<float, fb_reg::ROTATE_DEG>();
                        const Vec4f fbBox = fb.template get_value<Vec4f, fb_reg::X0>();
                        const bool isOpaque =
                            (!pos.non_occluder_bb().test_bit(slot)) &
                            (fbOp >= OPACITY_OPAQUE_MIN) &
                            (fbRot == 0.0f) &
                            (static_cast<u32>(fb.template get_active_word<0>()) == 0u) &
                            ((opCode == CMD_DRAW_RECT) & ((resId >> 24) == INVALID_U8));

                        if (upperOpaqueTiles != 0ULL) {
                            u64 slotTiles;
                            if (__builtin_expect(fbRot != 0.0f, 0)) {
                                const float rdx = (fbBox.z - fbBox.x) * 0.5f;
                                const float rdy = (fbBox.w - fbBox.y) * 0.5f;
                                const float rad = sqrt_f32(rdx * rdx + rdy * rdy);
                                const float cx = (fbBox.x + fbBox.z) * 0.5f;
                                const float cy = (fbBox.y + fbBox.w) * 0.5f;
                                slotTiles = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
                                    cx - rad, cy - rad, cx + rad, cy + rad, stageW, stageH).value;
                            } else {
                                slotTiles = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
                                    fbBox.x, fbBox.y, fbBox.z, fbBox.w, stageW, stageH).value;
                            }
                            if ((slotTiles & ~upperOpaqueTiles) == 0ULL) {
                                lastResolvedOccludedBB_.set_bit(slot);
                                continue;
                            }
                        }

                        if (isOpaque) {
                            levelOpaqueTiles |= Bitboard::FromAABBT<Bitboard::SpatialCoverage::ConservativeInner>(
                                fbBox.x, fbBox.y, fbBox.z, fbBox.w, stageW, stageH).value;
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
            const ColorRGBA bgCol = rgba::premult(pos.active_root_color(), 1.0f);
#if defined(__wasm_simd128__)
            wasm_v128_store(stream_.v4<0>(outCount).data(), wasm_f32x4_make(0.0f, 0.0f, widthF, heightF));
            wasm_v128_store(stream_.v4<1>(outCount).data(), wasm_f32x4_make(widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f));
            wasm_v128_store(stream_.v4<2>(outCount).data(), wasm_v128_load(bgCol.data()));
#else
            stream_.v4<0>(outCount) = Vec4f{0.0f, 0.0f, widthF, heightF};
            stream_.v4<1>(outCount) = Vec4f{widthF * 0.5f, heightF * 0.5f, 0.0f, 0.0f};
            stream_.v4<2>(outCount) = bgCol;
#endif
            meta_[outCount]             = QuadMeta{ ROOT_SLOT_SENTINEL, 0u, CMD_DRAW_RECT, QUAD_MODE_COLOR, 1u, 0u };
            stream_.u8_at<0>(outCount)  = (bgCol.w >= 0.999f) ? QCMD_OPAQUE : 0u;
            stream_.u32_at<0>(outCount) = 0u;
            ++outCount;
        };

        const auto emitVisibleSlot = [&](u32 slot) noexcept {
            const FrameBlock& fb = frameBlocks[slot];
            assert((fb.template get_value<bool, fb_bit::VISIBLE, 1>() &&
                    ((fb.template get_value<float, fb_reg::OPACITY>() > OPACITY_EPSILON) ||
                     fb.template get_value<bool, fb_bit::FLOW_TEXT, 1>())));
            assert(((kDrawableOpMask & (1u << (fb.template get_value<u8, fb_bit::OPCODE_LO, 8>()))) != 0u));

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
        ++streamTopoGen_;

        lastPosPtr_ = &pos;
        lastRegimeToken_ = curRegimeToken;
        lastTopologyEpoch_ = curTopologyEpoch;
        lastSpecsEpoch_ = curSpecsEpoch;
        lastUnitsEpoch_ = curUnitsEpoch;
        lastDimKey_ = (static_cast<u64>(width) << 32) | static_cast<u64>(height);
        lastRootColor_ = curRootColor;
        lastVisualExactKey_ = st.visualExactKey;
        lastActiveBB_ = active;
        lastRawOccludedBB_ = rawOccludedActive;
        lastRawUpperOpaqueTiles_ = rawUpperOpaqueTiles;
        lastHasActiveText_ = hasActiveText;
        lastHasBgCandidate_ = hasBgCandidate;
        lastFullMasksValid_ = true;
        recompute_summary(pos.specs());

        // Populate O(1) Direct-Mapped 64B Cacheline RegimeQuadPlan (<=8 inline + 9..65535 via planSlotsPool_!)
        const u32 planRId = (Gen == QuadGen::FULL_REBUILD) ? rId : pos.current_regime_id();
        const u32 curPosEpoch = pos.configuration_epoch();
        if (!hasActiveText && !hasBgCandidate && rawUpperOpaqueTiles == 0ULL && st.regimeId == planRId)
        {
            const auto topoCand = ((active & pos.drawable_visual_bb()) - culledSlotsBB) - rawOccludedActive;
            const u32 candCnt = topoCand.popcount();
            if (candCnt <= 0xFFFFu) {
                if (&pos != regimePlanPosPtr_ || curPosEpoch != regimePlanPosEpoch_ ||
                    curSpecsEpoch != regimePlanSpecsEpoch_ || curUnitsEpoch != regimePlanUnitsEpoch_) {
                    regimePlanPosPtr_ = &pos;
                    regimePlanPosEpoch_ = curPosEpoch;
                    regimePlanSpecsEpoch_ = curSpecsEpoch;
                    regimePlanUnitsEpoch_ = curUnitsEpoch;
                    bakedCmdUsed_ = 0u;
                    planSlotsUsed_ = 0u;
                    ++curPlanGen_;
                    if (curPlanGen_ == 0u) {
                        for (u32 i = 0u; i < REGIME_PLAN_CAP; ++i) regimePlans_[i].gen = 0u;
                        curPlanGen_ = 1u;
                    }
                }
                const u32 planIdx = planRId & (REGIME_PLAN_CAP - 1u);
                RegimeQuadPlan& plan = regimePlans_[planIdx];
                if (candCnt <= 8u) {
                    const bool reuseBakedSlot =
                        (plan.gen == curPlanGen_) && (plan.regimeId == planRId) &&
                        (plan.bakedCount != 0u) && (outCount <= static_cast<u32>(plan.bakedCount));
                    const u32 existingBakedBegin = plan.bakedBegin;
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
                    u16 bgPos = static_cast<u16>(n);
                    u8 varMask = 0u;
                    const auto contBB = pos.continuous_tracks_bb();
                    for (u32 i = 0u; i < n; ++i) {
                        if (bgPos == n && (packed[i] >> 16u) >= bgInsertRank) bgPos = static_cast<u16>(i);
                        const u16 s = static_cast<u16>(packed[i] & 0xFFFFu);
                        plan.sortedSlots[i] = s;
                        if (contBB.test_bit(s)) varMask |= static_cast<u8>(1u << i);
                    }
                    plan.regimeId = planRId;
                    plan.poolBegin = 0u;
                    plan.slotCount = static_cast<u16>(n);
                    plan.bgInsertPos = bgPos;
                    plan.varyingIdxMask = varMask;
                    plan.bakedCount = 0u;
                    const u32 bakeOffset = reuseBakedSlot ? existingBakedBegin : bakedCmdUsed_;
                    if (outCount == n + 1u && outCount <= 9u && culled == 0u &&
                        width <= 0xFFFFu && height <= 0xFFFFu &&
                        (reuseBakedSlot || (bakedCmdUsed_ + outCount <= BAKED_CMD_POOL_MAX))) {
                        const u32 needed = bakeOffset + outCount;
                        baked_.ensure(needed);
                        if (needed > bakedMetaPool_.capacity()) [[unlikely]] {
                            bakedMetaPool_.ensure_zeroed(needed);
                        }
                        if (baked_.v4_data<0>() && baked_.u32_data<0>()) {
                            plan.bakedBegin = static_cast<u16>(bakeOffset);
                            plan.bakedCount = static_cast<u8>(outCount);
                            plan.bakedW = static_cast<u16>(width);
                            plan.bakedH = static_cast<u16>(height);
                            plan.bakedRootColor = curRootColor;
                            baked_.copy_rows_from(bakeOffset, stream_, 0u, outCount);
                            std::memcpy(bakedMetaPool_.data() + bakeOffset, meta_.data(), static_cast<usize>(outCount) * sizeof(QuadMeta));
                            plan.bakedFlags.fill(0u);
                            std::memcpy(plan.bakedFlags.data(), stream_.u8_data<0>(), static_cast<usize>(outCount) * sizeof(u8));
                            regimeSummaries_[planIdx] = summary_;
                            if (!reuseBakedSlot) bakedCmdUsed_ += outCount;
                        }
                    }
                    plan.gen = curPlanGen_;
                } else {
                    const bool reusePlanSlots =
                        (plan.gen == curPlanGen_) && (plan.regimeId == planRId) &&
                        (plan.slotCount > 8u) && (candCnt <= static_cast<u32>(plan.slotCount));
                    const u32 slotOffset = reusePlanSlots ? plan.poolBegin : planSlotsUsed_;
                    if (reusePlanSlots || (planSlotsUsed_ + candCnt <= PLAN_SLOTS_POOL_MAX)) {
                        const u32 needed = slotOffset + candCnt;
                        if (needed > planSlotsPool_.capacity()) [[unlikely]] {
                            planSlotsPool_.ensure_zeroed(needed);
                        }
                        if (planSlotsPool_.data()) {
                            u16* const dst = planSlotsPool_.data() + slotOffset;
                            u32 n = 0u;
                            u16 bgPos = static_cast<u16>(candCnt);
                            if (bucketCount <= 8u || candCnt >= bucketCount) {
                                constexpr i32 BASE_BACKGROUND_Z = -1;
                                bool bgFound = false;
                                for (u32 level = 0u; level < bucketCount; ++level) {
                                    if (!bgFound && pos.z_bucket_level(level) >= BASE_BACKGROUND_Z) {
                                        bgPos = static_cast<u16>(n);
                                        bgFound = true;
                                    }
                                    (pos.z_bucket_view(level) & topoCand).for_each_active([&](u32 s) noexcept {
                                        dst[n++] = static_cast<u16>(s);
                                    });
                                }
                                if (!bgFound) bgPos = static_cast<u16>(n);
                            } else {
                                Mask zRankMask;
                                topoCand.for_each_active([&](u32 s) noexcept {
                                    zRankMask.set_bit(pos.slot_to_z_rank(s));
                                });
                                const u32 bgInsertRank = pos.base_bg_insert_rank();
                                bool bgFound = false;
                                zRankMask.for_each_active([&](u32 rank) noexcept {
                                    if (!bgFound && rank >= bgInsertRank) {
                                        bgPos = static_cast<u16>(n);
                                        bgFound = true;
                                    }
                                    dst[n++] = static_cast<u16>(pos.z_rank_to_slot(rank));
                                });
                                if (!bgFound) bgPos = static_cast<u16>(n);
                            }
                            plan.regimeId = planRId;
                            plan.poolBegin = slotOffset;
                            plan.slotCount = static_cast<u16>(n);
                            plan.bgInsertPos = bgPos;
                            plan.varyingIdxMask = 0u;
                            plan.bakedCount = 0u;
                            plan.gen = curPlanGen_;
                            if (!reusePlanSlots) planSlotsUsed_ += n;
                        }
                    }
                }
            }
        }
        pos.clear_render_dirty();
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
            Vec4f& r4 = stream_.v4<0>(ci);
            Vec4f& xf = stream_.v4<1>(ci);
            if (__builtin_expect(xf2.a == 1.0f && xf2.b == 0.0f && xf2.c == 0.0f && xf2.d == 1.0f, 1)) {
                // Axiom F2 Pure Translation Delta Law: 1 SIMD128 add_value (0 sqrt, 0 atan2)!
                FrameBlock shiftBlk{};
                shiftBlk.template set_value<0u>(Vec4f{r4.x, r4.y, xf.x, xf.y});
                law::propagate_delta_translate(xf2.tx, xf2.ty, shiftBlk);
                const Vec4f shifted = shiftBlk.template get_value<Vec4f, 0u>();
                r4.x = shifted.x;
                r4.y = shifted.y;
                xf.x = shifted.z;
                xf.y = shifted.w;
                anyTransformed = true;
                continue;
            }
            const float sx = std::sqrt(xf2.a * xf2.a + xf2.b * xf2.b);
            const float sy = std::sqrt(xf2.c * xf2.c + xf2.d * xf2.d);
            const float dRot = std::atan2(xf2.b, xf2.a);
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
            ++streamTopoGen_;
            recompute_area_summary();
        }
    }

private:

    static constexpr u32 BAKED_CMD_POOL_MAX  = 2048u;
    static constexpr u32 PLAN_SLOTS_POOL_MAX = 65536u;

    struct alignas(64) RegimeQuadPlan {
        u32 gen            = 0u;           //  0.. 3
        u32 regimeId       = INVALID_U32;  //  4.. 7 (exact tag for unbounded rId!)
        u32 bakedRootColor = 0u;           //  8..11
        u32 poolBegin      = 0u;           // 12..15 (offset in planSlotsPool_ when slotCount > 8)
        u16 slotCount      = 0u;           // 16..17 (0..65535!)
        u16 bgInsertPos    = 0u;           // 18..19 (0..65535!)
        u16 bakedBegin     = 0u;           // 20..21
        u16 bakedW         = 0u;           // 22..23
        u16 bakedH         = 0u;           // 24..25
        u8  bakedCount     = 0u;           // 26
        u8  varyingIdxMask = 0u;           // 27
        MultiArray<u16, 8> sortedSlots;    // 28..43 (inline fast path for <=8 slots)
        MultiArray<u8, 10> bakedFlags;     // 44..53 (zero-padded inline SoA flags for <=9 quads)
    };
    static_assert(sizeof(RegimeQuadPlan) == 64 && alignof(RegimeQuadPlan) == 64,
                  "RegimeQuadPlan must stay exact 64B cacheline-aligned");

    // Hot Cacheline 0-2: ALL per-frame gate scalars + lastEmittedBB_ packed contiguously BEFORE large inline arrays!
    alignas(64) const void* lastPosPtr_ = nullptr;
    const void* regimePlanPosPtr_ = nullptr;
    u64 lastRegimeToken_ = 0ULL;
    Key lastVisualExactKey_ = 0ULL;
    u32 count_ = 0;
    u32 culledCount_ = 0;
    u32 regimePlanHits_ = 0u;
    u64 lastDimKey_ = 0ULL;
    u32 lastTopologyEpoch_ = INVALID_U32;
    u32 regimePlanPosEpoch_ = INVALID_U32;
    u32 lastSpecsEpoch_ = 0u;
    u32 lastUnitsEpoch_ = 0u;
    u32 regimePlanSpecsEpoch_ = 0u;
    u32 regimePlanUnitsEpoch_ = 0u;
    u32 curPlanGen_ = 1u;
    u32 lastRootColor_ = 0u;
    u32 bakedCmdUsed_ = 0u;
    u32 planSlotsUsed_ = 0u;
    u32 streamTopoGen_ = 1u;
    bool lastHasActiveText_ = false;
    bool lastHasBgCandidate_ = false;
    bool lastFullMasksValid_ = false;
    u64 lastRawUpperOpaqueTiles_ = 0ULL;
    Summary summary_{};
    SlotMask lastEmittedBB_;
    SlotMask lastActiveBB_;
    SlotMask lastRawOccludedBB_;
    SlotMask lastResolvedOccludedBB_;
    MultiArray<u16[], MAX_TIMELINE_SLOTS> slotToCmd_;
    MultiArray<u16[], 256> planSlotsPool_;
    Tensor<3, 1, 0, 256> baked_;
    MultiArray<QuadMeta[], 256> bakedMetaPool_;
    MultiArray<RegimeQuadPlan, REGIME_PLAN_CAP> regimePlans_;
    MultiArray<Summary, REGIME_PLAN_CAP> regimeSummaries_;
    Tensor<3, 1, 1, 64> stream_;
    MultiArray<QuadMeta[], 64> meta_;
};

} // namespace stockcut
