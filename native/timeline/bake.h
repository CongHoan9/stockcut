// ============================================================================
// native/timeline/bake.h
// CoreEngine - Stateless Scene -> Regime Compiler & Incremental Topology Patcher
// ----------------------------------------------------------------------------
// Pure Data Transformation Functions (0 hidden state, 0 God-Object coupling):
//   - sync_slot_style     : SIMD128 Data-Plane style overwrite (honoring !important)
//   - bake_slot           : Mode, Dual-Axis dynamic bits, static Zobrist & footprint
//   - bake_z_buckets      : Sorted Z-level bitboard construction
//   - bake_z_shadows      : O(N) top-down monotonic occlusion & scissor sweep
//   - bake_caches         : Static classification bit-bank & PureBox / 16-phase media
//   - bake_rail           : O(N log N + R) differential sweep-line temporal rail
//   - bake / patch        : Unified cold compile & <100ns warm slot patch entry points
// ============================================================================
#pragma once

#include "regime.h"
#include "../core/arch.h"
#include "../cache/zobrist.h"
#include <algorithm>
#include <cmath>

namespace stockcut {

// Compile-Time Bake Contract Proofs (Law Q10: enforce layout & bitmask bounds at compile time)
static_assert(text_reg::ROTATE_DEG < 32u && text_reg::OPACITY < 32u,
              "Primary transform/opacity registers must fit in animRegMaskLo (32-bit)");
static_assert(((1u << text_reg::ROTATE_DEG) & 0x7Fu) != 0u &&
              ((1u << text_reg::OPACITY) & 0x7Fu) != 0u,
              "ROTATE_DEG and OPACITY must lie inside the 7-bit fast plane mask 0x7F");
static_assert(Plane::All == (Plane::Box | Plane::Rot | Plane::Opacity | Plane::Meta | Plane::Vis | Plane::Style),
              "Plane::All must equal the exact union of all 6 evaluation planes");
static_assert((vary::GEOM | vary::ROTATE | vary::OPACITY | vary::COLOR |
               vary::CONTENT_STEP | vary::MEDIA | vary::VOLUME | vary::HOOK) <= 0xFFULL,
              "Varying property bits must fit inside u8 Slot::varyingProps");
static_assert(MEDIA_TYPE_NB <= 16u && MEDIA_TIER_NB <= 8u,
              "MediaType and MediaTier counts must fit inside packed Regime bitfields");

template <law::Bitset Mask>
[[nodiscard]] inline bool slot_has_fx_kf(const Scene<Mask>& scene, u32 slot) noexcept {
    if (__builtin_expect(!scene.fx.has_kf(), 1)) return false;
    const CtrlNode& n = scene.ctrls[slot];
    if (cn::fx_cnt(n) == 0u) return false;
    bool found = false;
    scene.fx.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
        if (scene.fx.has_kf(fxSlot)) found = true;
    });
    return found;
}

template <MediaType Type, law::Bitset Mask>
inline void sync_slot_style_T(
    const Scene<Mask>& scene,
    const Style::Env& env,
    u32 s,
    TextBlock& outActive,
    u32& outResolvedResource,
    float& outResolvedOpacity
) noexcept {
    using Traits = MediaTraits<Type>;
    const Item& it = scene.items[s];
    const TextBlock& parentStyle = env.targets[Traits::kTypeIdx];
    const u32 slotImpReg = scene.impReg[s];
    stockcut::Mask<u64[TextBlock::kRegBlocks]> parentAllow;
    parentAllow.words[0] = ~static_cast<u64>(slotImpReg) | env.importantReg[Traits::kTypeIdx].words[0];
    if constexpr (TextBlock::kRegBlocks > 1u) {
        for (usize k = 1u; k < TextBlock::kRegBlocks; ++k) {
            parentAllow.words[k] = ~0ULL;
        }
    }
    const u64 bitAllow = (env.bitMask[Traits::kTypeIdx] & (~scene.impBits[s])) |
                         (env.importantBits[Traits::kTypeIdx] & (~scene.impBits[s]));
    outActive.overwrite_from(scene.blocks[s], parentStyle, parentAllow, bitAllow);
    const float baseOp = scene.blocks[s].template get_value<float, text_reg::OPACITY>();
    outActive.template set_value<text_reg::OPACITY>(baseOp);
    const bool opLocked = ((slotImpReg & (1u << text_reg::OPACITY)) != 0u) &&
                          !env.importantReg[Traits::kTypeIdx].test_bit(text_reg::OPACITY);
    outResolvedOpacity = baseOp * (opLocked ? 1.0f : env.opacityMul[Traits::kTypeIdx]);

    if constexpr (Traits::kIsBackground) {
        const bool bgLocked = (slotImpReg & (1u << text_reg::COLOR)) != 0u &&
                              !env.importantReg[Traits::kTypeIdx].test_bit(text_reg::COLOR);
        outResolvedResource = (!bgLocked && (it.flags & ITEM_FLAG_EXPLICIT_BG) == 0u && parentStyle.has_prop(text_reg::COLOR))
            ? parentStyle.template get_value<u32, text_reg::COLOR>()
            : it.resourceId;
    } else if constexpr (Traits::kIsText) {
        const bool colLocked = (slotImpReg & (1u << text_reg::COLOR)) != 0u &&
                               !env.importantReg[Traits::kTypeIdx].test_bit(text_reg::COLOR);
        const u32 m = 0u - static_cast<u32>(!colLocked && parentStyle.has_prop(text_reg::COLOR));
        const u32 activeCol = outActive.template get_value<u32, text_reg::COLOR>();
        const u32 defCol = (it.resourceId != 0u)
            ? it.resourceId
            : ((activeCol != 0u) ? activeCol : RGBA_OPAQUE_WHITE);
        outResolvedResource = (activeCol & m) | (defCol & ~m);
    } else if constexpr (Traits::kIsPath) {
        outResolvedResource = outActive.template get_value<u32, path_reg::EFFECTIVE_FILL_COL>();
    } else {
        outResolvedResource = it.resourceId;
    }
}

template <law::Bitset Mask>
inline void sync_slot_style(
    const Scene<Mask>& scene,
    const Style::Env& env,
    u32 s,
    TextBlock& outActive,
    u32& outResolvedResource,
    float& outResolvedOpacity
) noexcept {
    visit_media_type(scene.items[s].type, [&](auto tag) noexcept {
        sync_slot_style_T<decltype(tag)::value>(
            scene, env, s, outActive, outResolvedResource, outResolvedOpacity);
    });
}

template <law::Bitset Mask>
[[nodiscard]] inline u64 compute_varying_mask(const Scene<Mask>& scene, u32 slot) noexcept {
    assert(slot < scene.capacity_slots());
    const u32 s = slot;
    const Item& it = scene.items[s];
    if (it.type == MediaType::None) return 0ULL;
    u64 vMask = 0ULL;
    bool anyColorTrack = false;

    scene.for_each_slot_track(s, [&](const Track& tk) noexcept {
        if ((tk.count <= 1u && !tk.has_dynamic_curve()) || !tk.has_frames() || !scene.kf.buffer)
            return;
        const bool forceDynVary = tk.has_dynamic_curve() || tk.has_overshoot();
        if (tk.is_spatial_decomp()) {
            if (forceDynVary) {
                vMask |= vary::GEOM;
            } else if (tk.lerpCh > 0u && tk.lerpOff != INVALID_U32) {
                const float* vals = tk.lerp_vals_ptr(scene.kf);
                const u32 stride  = tk.lerp_stride();
                const float* r0   = vals + stride;
                for (u32 c = 0u; c < tk.lerpCh; ++c) {
                    for (u32 k = 1u; k < tk.count; ++k) {
                        if (abs_val(vals[(static_cast<usize>(k) + 1u) * stride + c] - r0[c]) > vary::SCALE_EPS) {
                            vMask |= vary::GEOM;
                            break;
                        }
                    }
                }
            }
            if (tk.stepCh > 0u || tk.has_bit_anim()) vMask |= vary::GEOM;
            return;
        }
        if (tk.lerpCh > 0u && tk.lerpOff != INVALID_U32) {
            const u8* addrs   = tk.lerp_addrs_ptr(scene.kf);
            const float* vals = tk.lerp_vals_ptr(scene.kf);
            const u32 stride  = tk.lerp_stride();
            const float* r0   = vals + stride;
            for (u32 c = 0u; c < tk.lerpCh; ++c) {
                const u8 r = addrs[c];
                const float eps = (r == reg::OPACITY) ? vary::OPACITY_EPS
                                                      : ((r == reg::SCALE_X) ? vary::SCALE_EPS : vary::POS_EPS);
                bool varies = forceDynVary;
                for (u32 k = 1u; !varies && k < tk.count; ++k) {
                    if (abs_val(vals[(static_cast<usize>(k) + 1u) * stride + c] - r0[c]) > eps) {
                        varies = true;
                    }
                }
                if (!varies) continue;
                if (r <= reg::Y1 || r == reg::SCALE_X) vMask |= vary::GEOM;
                else if (r == reg::ROTATE_DEG)         vMask |= vary::ROTATE;
                else if (r == reg::OPACITY)            vMask |= (it.type == MediaType::Audio) ? vary::VOLUME : vary::OPACITY;
                else                                   vMask |= vary::COLOR;
            }
        }
        if (tk.colorCh > 0u || tk.stepCh > 0u || tk.has_bit_anim()) {
            vMask |= vary::COLOR;
            if (tk.colorCh > 0u) anyColorTrack = true;
        }
    });

    if (it.type == MediaType::Text) {
        if (scene.steps.has_steps(s) ||
            scene.flows.is_flow(s) ||
            scene.primary_track(s).contentMask != 0u) {
            vMask |= vary::CONTENT_STEP;
        }
        if (scene.bass[s].isBassActive != 0u) {
            vMask |= vary::COLOR;
        }
    }
    if (it.spinSpeed != 0.0f)                          vMask |= vary::ROTATE;
    if (scene.bass[s].isBassActive != 0u || anyColorTrack) vMask |= vary::COLOR;
    if (it.type == MediaType::Video || it.type == MediaType::Audio) vMask |= vary::MEDIA;
    if (scene.row(Scene<Mask>::SurfAnim).test_bit(s) || slot_has_fx_kf(scene, s)) vMask |= vary::COLOR;
    if (scene.row(Scene<Mask>::DynCurve).test_bit(s))  vMask |= vary::HOOK;
    if (cn::has_dep(scene.ctrls[s], DEP_TIME | DEP_AUDIO)) {
        vMask |= (vary::HOOK | vary::GEOM | vary::ROTATE | vary::OPACITY | vary::COLOR);
    }
    return vMask;
}

template <law::Bitset Mask>
[[nodiscard]] inline Key compute_static_zobrist(
    const Scene<Mask>& scene,
    const Regime<Mask>& regime,
    u32 slot
) noexcept {
    assert(slot < scene.capacity_slots());
    const u32 s = slot;
    const Item& it = scene.items[s];
    if (it.type == MediaType::None) return 0ULL;
    const auto& sl = regime.slots[s];
    const u8 vMask = sl.varyingProps;
    Key k = hzobrist_identity(s, static_cast<u16>(it.type), it.zIndex, it.tier, it.flags);
    if ((vMask & vary::GEOM) == 0u) {
        const Rect<float>& box = sl.aabb;
        k ^= hzobrist_geom(s, box.x0, box.y0, box.x1, box.y1);
    }
    if ((vMask & vary::ROTATE) == 0u) {
        k ^= hzobrist_rot(s, it.rotateDeg);
    }
    if ((vMask & vary::COLOR) == 0u) {
        // Hash time-invariant base block color; style-segment overrides are factored into styleZobristToken.
        const u32 extraCol = (it.type == MediaType::Text)
            ? scene.blocks[s].template get_value<u32, text_reg::COLOR>()
            : 0u;
        k ^= hzobrist_resource(s, it.resourceId, extraCol);
    }
    if ((vMask & vary::CONTENT_STEP) == 0u) {
        k ^= hzobrist_content_step(s, 0u, 0u);
    }
    if (const Surface* sf = scene.surfaces.find(s)) {
        k ^= surf::hash(*sf);
        const u32 mHandle = sf->template get_value<u32, surf::reg::MASK_HANDLE>();
        if (mHandle != 0u) k ^= scene.slab.hash_handle(mHandle);
    }
    if (cn::fx_cnt(scene.ctrls[s]) > 0u && !slot_has_fx_kf(scene, s)) {
        k ^= scene.fx.hash_chain_regs(scene.ctrls[s]);
    }
    return k;
}

template <law::Bitset Mask>
inline void bake_slot_occlusion(const Scene<Mask>& scene, Regime<Mask>& regime, u32 slot) noexcept {
    using R = Regime<Mask>;
    assert(slot < scene.capacity_slots());
    const u32 s = slot;
    const Item& it = scene.items[s];
    regime.row(R::FullBlocker).clear_bit(s);
    auto& sl          = regime.slots[s];
    sl.tileFootprint  = 0ULL;
    sl.innerFootprint = 0ULL;
    if (it.type == MediaType::None) return;
    const bool isVisual = (static_cast<u32>(it.type) - 1u) < 5u;
    if (!isVisual) return;

    const Spec* sp             = scene.specs.at(s);
    const bool isProj          = (sp != nullptr) && sp->has_project();
    const bool needsBg         = (sp != nullptr) && sp->needs_backdrop();
    const bool noKfVary        = (sl.varyingProps == 0u);
    const bool noRotation      = (it.rotateDeg == 0.0f && it.spinSpeed == 0.0f);
    const Surface* sf          = scene.surfaces.find(s);
    const bool noSurfaceAlpha  = !sf || !surf::has_alpha_cut(*sf);
    const float baseOpacity    = scene.blocks[s].template get_value<float, text_reg::OPACITY>();
    const bool solidColorOpaque = (it.type != MediaType::Background) || ((it.resourceId >> 24) == 255u);
    const bool canOcclude      = !isProj && !needsBg && noKfVary && noRotation && noSurfaceAlpha && solidColorOpaque &&
                                 (baseOpacity >= OPACITY_OPAQUE_MIN) &&
                                 (it.type != MediaType::Text) && (it.type != MediaType::Path);
    const Rect<float>& aabb    = sl.aabb;
    const bool isStaticFull    = canOcclude &&
                                 (aabb.x0 <= 0.0f) && (aabb.y0 <= 0.0f) &&
                                 (aabb.x1 >= scene.stageW) && (aabb.y1 >= scene.stageH);
    if (isStaticFull) {
        regime.row(R::FullBlocker).set_bit(s);
        sl.tileFootprint  = ~0ULL;
        sl.innerFootprint = ~0ULL;
    } else {
        sl.tileFootprint = Bitboard::FromAABBT<Bitboard::SpatialCoverage::ExactAABB>(
            aabb.x0, aabb.y0, aabb.x1, aabb.y1, scene.stageW, scene.stageH);
        sl.innerFootprint = canOcclude
            ? Bitboard::FromAABBT<Bitboard::SpatialCoverage::ConservativeInner>(
                  aabb.x0, aabb.y0, aabb.x1, aabb.y1, scene.stageW, scene.stageH)
            : Bitboard(0ULL);
    }
}

template <law::Bitset Mask>
inline void bake_slot(
    Scene<Mask>& scene,
    Regime<Mask>& regime,
    TextBlock& activeBlk,
    const Style::Env& env,
    u32 slot
) noexcept {
    using S = Scene<Mask>;
    using R = Regime<Mask>;
    assert(slot < scene.capacity_slots());
    const u32 s = slot;
    for (u32 m = 0u; m < TRACK_MODE_NB; ++m)     regime.row(R::ModeBase, m).clear_bit(s);
    for (u32 n = 0u; n < DYNAMIC_NATURE_NB; ++n) regime.row(R::NatureBase, n).clear_bit(s);
    for (u32 a = 0u; a < DYNAMIC_AXIS_NB; ++a)   regime.row(R::AxisBase, a).clear_bit(s);

    const Item& it = scene.items[s];
    auto& sl       = regime.slots[s];
    bool hasDynCurve        = false;
    bool hasMultiFrameTrack = false;
    bool anyTrackKin        = false;

    scene.for_each_slot_track(s, [&](const Track& tk) noexcept {
        if (tk.has_dynamic_curve()) hasDynCurve = true;
        if (tk.count > 1u || tk.has_dynamic_curve()) {
            hasMultiFrameTrack = true;
            if (tk.has_spatial() || tk.has_any_anim()) anyTrackKin = true;
        }
    });
    if (scene.row(S::SurfAnim).test_bit(s)) {
        scene.for_each_surf_track(s, [&](const Track& stk) noexcept {
            if (stk.has_dynamic_curve()) hasDynCurve = true;
        });
    }
    if (scene.fx.has_kf() && cn::fx_cnt(scene.ctrls[s]) > 0u) {
        scene.fx.for_each_in(scene.ctrls[s], [&](u32, u16 fxSlot, const Fx&) noexcept {
            scene.fx.for_each_kf_track(fxSlot, [&](const Track& ftk) noexcept {
                if (ftk.has_dynamic_curve()) hasDynCurve = true;
            });
        });
    }
    scene.row(S::DynCurve).set_bit(s, hasDynCurve);

    if (it.type == MediaType::None || static_cast<u32>(it.type) >= MEDIA_TYPE_NB) {
        sl.mode          = TrackMode::Static;
        sl.varyingProps  = 0u;
        sl.animPlanes    = 0u;
        sl.staticKey     = 0ULL;
        sl.tileFootprint = 0ULL;
        sl.innerFootprint = 0ULL;
        return;
    }

    const TextBlock& baseBlk = scene.blocks[s];
    if (it.type != MediaType::Audio) {
        const Vec4f r = baseBlk.template get_value<Vec4f, 0u>();
        sl.aabb = Rect<float>{r.x, r.y, r.z, r.w};
    } else {
        sl.aabb = Rect<float>{it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
    }
    sl.rotateFlags = static_cast<u16>(fast_fmod360(it.rotateDeg));

    const bool hasSurfAnim = scene.row(S::SurfAnim).test_bit(s);
    const bool hasFxKf     = slot_has_fx_kf(scene, s);
    const Track& primTr    = scene.primary_track(s);

    if (hasSurfAnim || hasFxKf || anyTrackKin) {
        sl.mode = TrackMode::Kinematic;
        regime.row(R::ModeBase, static_cast<u32>(TrackMode::Kinematic)).set_bit(s);
    } else if (it.spinSpeed != 0.0f) {
        sl.mode = TrackMode::Harmonic;
        regime.row(R::ModeBase, static_cast<u32>(TrackMode::Harmonic)).set_bit(s);
    } else if ((it.type == MediaType::Text &&
                (scene.steps.has_steps(s) || scene.flows.is_flow(s) || primTr.contentMask != 0u ||
                 scene.bass[s].isBassActive != 0u || cn::has_dep(scene.ctrls[s], DEP_TIME | DEP_AUDIO))) ||
               scene.bass[s].isBassActive != 0u ||
               cn::has_dep(scene.ctrls[s], DEP_TIME | DEP_AUDIO)) {
        sl.mode = TrackMode::Procedural;
        regime.row(R::ModeBase, static_cast<u32>(TrackMode::Procedural)).set_bit(s);
    } else {
        sl.mode = TrackMode::Static;
        regime.row(R::ModeBase, static_cast<u32>(TrackMode::Static)).set_bit(s);
    }

    const Spec* slotSpec       = scene.specs.at(s);
    const bool hasItemTimeFx   = (slotSpec != nullptr) && slotSpec->has_time_fx();
    const bool isIntrinsicDyn  =
        (it.type == MediaType::Video || it.type == MediaType::Audio) ||
        (it.spinSpeed != 0.0f) ||
        (scene.bass[s].isBassActive != 0u) ||
        hasItemTimeFx ||
        hasDynCurve ||
        cn::has_dep(scene.ctrls[s], DEP_TIME | DEP_AUDIO);

    if (isIntrinsicDyn) {
        regime.row(R::NatureBase, static_cast<u32>(DynamicNature::IntrinsicDynamic)).set_bit(s);
        regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::Intrinsic)).set_bit(s);
        if (it.type != MediaType::Audio) {
            regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)).set_bit(s);
        }
    } else {
        regime.row(R::NatureBase, static_cast<u32>(DynamicNature::IntrinsicStatic)).set_bit(s);
    }

    const u64 vMask = compute_varying_mask(scene, s);
    sl.varyingProps = static_cast<u8>(vMask);

    u8 pMask = 0u;
    scene.for_each_slot_track(s, [&](const Track& tr) noexcept {
        if ((tr.count > 1u || tr.has_dynamic_curve()) && tr.has_frames()) {
            if (tr.is_spatial_decomp()) {
                pMask |= Plane::Box;
                return;
            }
            const u32 lo = tr.animRegMaskLo;
            pMask |= static_cast<u8>(
                ((lo & 0x0Fu) != 0u ? Plane::Box : 0u) |
                ((lo & (1u << text_reg::ROTATE_DEG)) != 0u ? Plane::Rot : 0u) |
                ((lo & (1u << text_reg::OPACITY)) != 0u ? Plane::Opacity : 0u) |
                (((lo & ~0x7Fu) != 0u || tr.colorCh > 0u || tr.stepCh > 0u) ? Plane::Meta : 0u) |
                (tr.has_bit_anim() ? Plane::Vis : 0u));
        }
    });
    pMask |= static_cast<u8>(
        (it.spinSpeed != 0.0f ? Plane::Rot : 0u) |
        (scene.bass[s].isBassActive != 0u ? Plane::Meta : 0u) |
        ((it.type == MediaType::Text &&
          (scene.flows.is_flow(s) || scene.steps.has_steps(s) || primTr.contentMask != 0u)) ? Plane::Meta : 0u) |
        ((hasSurfAnim || hasFxKf) ? Plane::Style : 0u));
    if (cn::has_dep(scene.ctrls[s], DEP_TIME | DEP_AUDIO)) pMask = Plane::All;
    sl.animPlanes = pMask;

    const u64 kfVaryMask = vMask & (vary::GEOM | vary::ROTATE | vary::OPACITY | vary::COLOR | vary::CONTENT_STEP | vary::VOLUME);
    const bool hasKfOrContent = (hasMultiFrameTrack && kfVaryMask != 0ULL) ||
                                hasSurfAnim ||
                                hasFxKf ||
                                (it.type == MediaType::Text && (vMask & vary::CONTENT_STEP) != 0ULL);
    if (hasKfOrContent) {
        regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::Keyframe)).set_bit(s);
        if (it.type != MediaType::Audio) {
            regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::KeyframeVisual)).set_bit(s);
        }
    }

    sync_slot_style(scene, env, s, activeBlk, sl.resolvedResource, sl.resolvedOpacity);
    sl.staticKey = compute_static_zobrist(scene, regime, s);
    bake_slot_occlusion(scene, regime, s);
}

// ----------------------------------------------------------------------------
// Z-Order Buckets & O(N) Monotonic Top-Down Shadow / Occlusion Sweep
// ----------------------------------------------------------------------------
template <law::Bitset Mask>
[[nodiscard]] inline u32 lower_bound_z_bucket(const Regime<Mask>& regime, i32 zIndex) noexcept {
    u32 low  = 0u;
    u32 high = regime.zBucketCount;
    while (low < high) {
        const u32 mid = low + (high - low) / 2u;
        if (regime.zLevels[mid] < zIndex) low = mid + 1u;
        else high = mid;
    }
    return low;
}

template <law::Bitset Mask>
inline void remove_z_slot(const Scene<Mask>& scene, Regime<Mask>& regime, u32 slot, u32 batchDepth) noexcept {
    if (!regime.row(Regime<Mask>::Visual).test_bit(slot)) return;
    if (batchDepth != 0u) {
        regime.zDirty      = true;
        regime.shadowDirty = true;
        return;
    }
    const i32 zIndex = scene.effective_order_key(slot);
    const u32 low    = lower_bound_z_bucket(regime, zIndex);
    if (low == regime.zBucketCount || regime.zLevels[low] != zIndex) return;
    regime.zBuckets[low].clear_bit(slot);
    if (regime.zBuckets[low]) {
        regime.shadowDirty = true;
        return;
    }
    for (u32 next = low + 1u; next < regime.zBucketCount; ++next) {
        regime.zLevels[next - 1u]  = regime.zLevels[next];
        regime.zBuckets[next - 1u] = std::move(regime.zBuckets[next]);
    }
    --regime.zBucketCount;
    regime.shadowDirty = true;
}

template <law::Bitset Mask>
inline void insert_z_slot(const Scene<Mask>& scene, Regime<Mask>& regime, u32 slot, u32 batchDepth) noexcept {
    if (!regime.row(Regime<Mask>::Visual).test_bit(slot)) return;
    if (batchDepth != 0u) {
        regime.zDirty      = true;
        regime.shadowDirty = true;
        return;
    }
    const i32 zIndex = scene.effective_order_key(slot);
    const u32 low    = lower_bound_z_bucket(regime, zIndex);
    if (low < regime.zBucketCount && regime.zLevels[low] == zIndex) {
        regime.zBuckets[low].set_bit(slot);
        regime.shadowDirty = true;
        return;
    }
    if (regime.zBucketCount >= scene.capacity_slots()) return;
    for (u32 idx = regime.zBucketCount; idx > low; --idx) {
        regime.zLevels[idx]  = regime.zLevels[idx - 1u];
        regime.zBuckets[idx] = std::move(regime.zBuckets[idx - 1u]);
    }
    regime.zLevels[low]  = zIndex;
    regime.zBuckets[low] = Mask::from_slot(slot);
    ++regime.zBucketCount;
    regime.shadowDirty = true;
}

template <law::Bitset Mask>
inline void bake_z_buckets(const Scene<Mask>& scene, Regime<Mask>& regime) noexcept {
    regime.zBucketCount = 0u;
    const auto visView  = regime.row(Regime<Mask>::Visual);
    const u32 visCount  = visView.popcount();
    if (visCount == 0u) {
        regime.zDirty      = false;
        regime.shadowDirty = true;
        return;
    }
    // Stockfish *cur++ pointer-bump into reusable Regime::sortScratch (0 heap allocs, 0 Pair struct!)
    regime.sortScratch.ensure_capacity(visCount);
    u64* __restrict sortBegin = regime.sortScratch.data();
    u64* __restrict sortCur   = sortBegin;
    visView.for_each_active([&](u32 s) noexcept {
        const u32 ordKey = static_cast<u32>(scene.effective_order_key(s)) ^ 0x80000000u;
        *sortCur++ = (static_cast<u64>(ordKey) << 32u) | static_cast<u64>(s);
    });
    std::sort(sortBegin, sortCur);
    const u32 n = static_cast<u32>(sortCur - sortBegin);
    u32 b = 0u;
    const u32 cap = scene.capacity_slots();
    for (u32 i = 0u; i < n && b < cap; ) {
        const u32 kOrd = static_cast<u32>(sortBegin[i] >> 32u);
        regime.zLevels[b] = static_cast<i32>(kOrd ^ 0x80000000u);
        regime.zBuckets[b].clear();
        while (i < n && static_cast<u32>(sortBegin[i] >> 32u) == kOrd) {
            regime.zBuckets[b].set_bit(static_cast<u32>(sortBegin[i]));
            ++i;
        }
        ++b;
    }
    regime.zBucketCount = b;
    regime.zDirty       = false;
    regime.shadowDirty  = true;
}

template <law::Bitset Mask>
[[gnu::noinline]] inline void bake_z_shadows(const Scene<Mask>& scene, Regime<Mask>& regime) noexcept {
    using S       = Scene<Mask>;
    using R       = Regime<Mask>;
    using SlotIdx = typename R::SlotIdx;
    const u32 maskDepth  = (scene.capacity_slots() + 63u) >> 6;
    const u32 prefixRows = (regime.zBucketCount > 0u) ? regime.zBucketCount : 1u;
    regime.zPrefix.reshape(prefixRows, maskDepth);
    regime.zPrefix.clear_all();

    Mask accum{};
    u32 rank          = 0u;
    u32 bgRank        = 0u;
    bool bgRankFound  = false;
    TimePoint minVisStart = TIME_MAX_SENTINEL_I64;
    TimePoint maxVisEnd   = TIME_MIN_SENTINEL_I64;
    constexpr i32 BASE_BG_Z = -1;

    for (u32 level = 0u; level < regime.zBucketCount; ++level) {
        if (!bgRankFound && regime.zLevels[level] >= BASE_BG_Z) {
            bgRank      = rank;
            bgRankFound = true;
        }
        regime.zPrefix[level] = accum;
        regime.zBuckets[level].for_each_active([&](u32 slot) {
            regime.slots[slot].zLevel = static_cast<u16>(level);
            regime.rankToSlot[rank]   = static_cast<SlotIdx>(slot);
            regime.slotToRank[slot]   = static_cast<SlotIdx>(rank);
            const TimePoint s0 = scene.items[slot].startMs;
            const TimePoint s1 = scene.items[slot].endMs;
            if (s0 < minVisStart) minVisStart = s0;
            if (s1 > maxVisEnd)   maxVisEnd   = s1;
            ++rank;
        });
        accum |= regime.zBuckets[level];
    }
    if (!bgRankFound) bgRank = rank;
    regime.zRankCount   = static_cast<SlotIdx>(rank);
    regime.bgInsertRank = static_cast<SlotIdx>(bgRank);
    regime.shadowDirty  = false;

    regime.row(R::StaticOcc).clear();
    if (regime.zBucketCount == 0u) return;

    // Stockfish *occEnd++ pointer-bump into reusable Regime::occScratch (0 heap allocs, 0 Occ struct!)
    using OccPack = typename R::OccPack;
    u64 fullSpanUpper   = 0ULL;
    u64 anyPartialUpper = 0ULL;
    TimePoint occMaxDur = 0;
    OccPack* occBegin   = nullptr;
    OccPack* occEnd     = nullptr;
    const auto nonOccView = scene.row(S::NonOcc);

    for (i32 level = static_cast<i32>(regime.zBucketCount) - 1; level >= 0; --level) {
        regime.zBuckets[static_cast<u32>(level)].for_each_active([&](u32 slot) {
            auto& sl = regime.slots[slot];
            const Bitboard myCoverage = sl.tileFootprint;
            if (nonOccView.test_bit(slot)) {
                regime.visibleTiles[slot] = myCoverage;
                sl.isFullyOccluded        = 0u;
                sl.isPartiallyOccluded    = 0u;
                return;
            }
            const u64 covBits = myCoverage.value;
            u64 accumUpper    = fullSpanUpper;
            if (occEnd > occBegin && ((covBits & anyPartialUpper & ~accumUpper) != 0ULL)) {
                const TimePoint myStart = scene.items[slot].startMs;
                const TimePoint myEnd   = scene.items[slot].endMs;
                if ((myEnd - myStart) <= occMaxDur) {
                    for (const OccPack* oc = occBegin; oc < occEnd; ++oc) {
                        if (std::bit_cast<TimePoint>((*oc)[0]) <= myStart &&
                            std::bit_cast<TimePoint>((*oc)[1]) >= myEnd) {
                            accumUpper |= (*oc)[2];
                            if ((covBits & ~accumUpper) == 0ULL) break;
                        }
                    }
                }
            }
            const Bitboard myVisible(covBits & ~accumUpper);
            regime.visibleTiles[slot] = myVisible;
            if (covBits != 0ULL && myVisible.value == 0ULL) {
                sl.isFullyOccluded     = 1u;
                sl.isPartiallyOccluded = 0u;
                regime.row(R::StaticOcc).set_bit(slot);
            } else if (myVisible.value != covBits && myVisible.value != 0ULL) {
                sl.isFullyOccluded     = 0u;
                sl.isPartiallyOccluded = 1u;
                double scX = 0.0, scY = 0.0, scW = 0.0, scH = 0.0;
                if (myVisible.to_scissor_box(scene.stageW, scene.stageH, scX, scY, scW, scH)) {
                    regime.scissor[slot] = Rect<float>{
                        static_cast<float>(scX),
                        static_cast<float>(scY),
                        static_cast<float>(scX + scW),
                        static_cast<float>(scY + scH)
                    };
                }
            } else {
                sl.isFullyOccluded     = 0u;
                sl.isPartiallyOccluded = 0u;
            }
        });

        if (level > 0 && fullSpanUpper != ~0ULL) {
            regime.zBuckets[static_cast<u32>(level)].for_each_active([&](u32 slot) {
                if (nonOccView.test_bit(slot)) return;
                const u64 inner = regime.slots[slot].innerFootprint.value;
                if ((inner & ~fullSpanUpper) == 0ULL) return;
                const Item& it = scene.items[slot];
                if (it.startMs <= minVisStart && it.endMs >= maxVisEnd) {
                    fullSpanUpper |= inner;
                } else {
                    if (!occBegin) {
                        regime.occScratch.ensure_capacity(rank > 0u ? rank : 1u);
                        occBegin = regime.occScratch.data();
                        occEnd   = occBegin;
                    }
                    if (occEnd > occBegin &&
                        std::bit_cast<TimePoint>(occEnd[-1][0]) == it.startMs &&
                        std::bit_cast<TimePoint>(occEnd[-1][1]) == it.endMs) {
                        occEnd[-1][2] |= inner;
                    } else {
                        *occEnd++ = OccPack{{ std::bit_cast<u64>(it.startMs), std::bit_cast<u64>(it.endMs), inner }};
                    }
                    anyPartialUpper |= inner;
                    const TimePoint dur = it.endMs - it.startMs;
                    if (dur > occMaxDur) occMaxDur = dur;
                }
            });
        }
    }
}

// ----------------------------------------------------------------------------
// Static Classification Caches, Offscreen & 16-Phase Media Bank
// ----------------------------------------------------------------------------
template <law::Bitset Mask>
inline void bake_offscreen(
    const Scene<Mask>& scene,
    Regime<Mask>& regime
) noexcept {
    using S = Scene<Mask>;
    using R = Regime<Mask>;
    regime.mask.clear_rows(R::StaticOff, 1u);
    const auto staticOrHarmonic = ((regime.row(R::ModeBase, static_cast<u32>(TrackMode::Static)) |
                                    regime.row(R::ModeBase, static_cast<u32>(TrackMode::Harmonic))) &
                                   regime.row(R::Visual)) -
                                  regime.row(R::TypeBase, static_cast<u32>(MediaType::Background) - 1u);
    if (!staticOrHarmonic.any()) return;

    constexpr float PADDING_HALO = 32.0f;
    const auto originView        = scene.row(S::Origin);
    staticOrHarmonic.for_each_active([&](u32 s) {
        if (const Spec* sp = scene.specs.at(s); sp && sp->has_project()) return;
        const auto& sl       = regime.slots[s];
        const Item& it       = scene.items[s];
        const Rect<float>& b = sl.aabb;
        const float w        = b.x1 - b.x0;
        const float h        = b.y1 - b.y0;
        const bool rotates   = (sl.mode == TrackMode::Harmonic) ||
                               (it.rotateDeg != 0.0f) ||
                               (sl.rotateFlags != 0u) ||
                               (it.spinSpeed != 0.0f);
        if (!rotates) {
            if ((b.x1 + PADDING_HALO <= 0.0f) || (b.x0 - PADDING_HALO >= scene.stageW) ||
                (b.y1 + PADDING_HALO <= 0.0f) || (b.y0 - PADDING_HALO >= scene.stageH)) {
                regime.row(R::StaticOff).set_bit(s);
            }
        } else {
            const auto* pv     = originView.test_bit(s) ? scene.pivots.find(s) : nullptr;
            const float px     = pv ? (*pv)[0] : (b.x0 + 0.5f * w);
            const float py     = pv ? (*pv)[1] : (b.y0 + 0.5f * h);
            const float maxDx  = stockcut::max(std::abs(b.x0 - px), std::abs(b.x1 - px));
            const float maxDy  = stockcut::max(std::abs(b.y0 - py), std::abs(b.y1 - py));
            const float radius = sqrt_f32(maxDx * maxDx + maxDy * maxDy) + PADDING_HALO;
            if ((px + radius <= 0.0f) || (px - radius >= scene.stageW) ||
                (py + radius <= 0.0f) || (py - radius >= scene.stageH)) {
                regime.row(R::StaticOff).set_bit(s);
            }
        }
    });
}

template <law::Bitset Mask>
inline void bake_caches(
    const Scene<Mask>& scene,
    Regime<Mask>& regime
) noexcept {
    using S = Scene<Mask>;
    using R = Regime<Mask>;
    const auto byType = [&](MediaType t) noexcept {
        return regime.row(R::TypeBase, static_cast<u32>(t) - 1u);
    };
    const auto byMode = [&](TrackMode m) noexcept {
        return regime.row(R::ModeBase, static_cast<u32>(m));
    };

    regime.row(R::Visual)          = scene.populated - byType(MediaType::Audio);
    regime.row(R::Drawable)        = byType(MediaType::Background) |
                                     byType(MediaType::Video) |
                                     byType(MediaType::Image) |
                                     byType(MediaType::Path) |
                                     byType(MediaType::Text);
    regime.row(R::Text)            = byType(MediaType::Text);
    regime.row(R::Continuous)      = byType(MediaType::Video) | byType(MediaType::Audio);
    regime.row(R::CachedIntrinsic) = regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::Intrinsic));
    regime.row(R::CachedKf)        = regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::Keyframe));
    regime.row(R::CachedAllDyn)    = regime.row(R::CachedIntrinsic) | regime.row(R::CachedKf);
    regime.row(R::CachedCont)      = regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)) |
                                     regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::KeyframeVisual));
    regime.row(R::CachedVarying)   = regime.row(R::Visual) & regime.row(R::CachedCont);
    regime.row(R::CachedXform)     = byMode(TrackMode::Harmonic) | byMode(TrackMode::Kinematic);
    regime.row(R::CachedOpacity)   = byMode(TrackMode::Kinematic);
    regime.row(R::CachedContent)   = regime.row(R::Text) |
                                     byMode(TrackMode::Procedural) |
                                     byType(MediaType::Video) |
                                     byType(MediaType::Background);

    regime.hasIntrinsicVisual = regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)).any();
    regime.hasContentDyn      = regime.row(R::CachedContent).any();
    regime.hasVaryingVisual   = regime.row(R::CachedVarying).any();
    regime.hasBass            = scene.row(S::Bass).any();
    regime.presentModes       = 0u;
    for (u32 m = 0u; m < TRACK_MODE_NB; ++m) {
        if (regime.row(R::ModeBase, m).any()) regime.presentModes |= static_cast<u8>(1u << m);
    }

    regime.mask.clear_rows(R::MediaOnly, 1u);
    regime.mask.clear_rows(R::MediaPhaseBase, 16u);
    (byType(MediaType::Video) & byMode(TrackMode::Static))
        .for_each_active([&](u32 s) {
            if (regime.slots[s].varyingProps == vary::MEDIA) {
                regime.row(R::MediaOnly).set_bit(s);
                regime.row(R::MediaPhaseBase, static_cast<u32>(scene.items[s].startMs) & 15u).set_bit(s);
            }
        });

    regime.mask.clear_rows(R::PureBox, 1u);
    const auto originView = scene.row(S::Origin);
    ((byType(MediaType::Image) | byType(MediaType::Video)) & byMode(TrackMode::Kinematic))
        .for_each_active([&](u32 s) {
            const auto sp  = scene.spans[s];
            const auto& sl = regime.slots[s];
            if ((sl.varyingProps == vary::GEOM) &&
                (sp.cnt == 1u) && (sp.surf == 0u) &&
                !scene.row(S::Decomp).test_bit(s) &&
                !scene.row(S::DynCurve).test_bit(s)) {
                const Track& hdr = scene.tracks[sp.off];
                if (!hdr.is_spatial_decomp() &&
                    !hdr.has_dynamic_curve() &&
                    ((hdr.animRegMaskLo & ~0x0Fu) == 0u) &&
                    (hdr.colorCh == 0u) &&
                    (hdr.stepOff == INVALID_U32) &&
                    !scene.row(S::Hooked).test_bit(s) &&
                    !originView.test_bit(s) &&
                    (scene.items[s].rotateDeg == 0.0f) &&
                    (scene.items[s].spinSpeed == 0.0f) &&
                    !scene.surfaces.has(s)) {
                    regime.row(R::PureBox).set_bit(s);
                }
            }
        });

    bake_offscreen(scene, regime);
}

// ----------------------------------------------------------------------------
// Window Culling & Differential Sweep-Line Temporal Rail Compiler
// ----------------------------------------------------------------------------
template <typename MaskSrc>
[[nodiscard]] inline u64 hash_regime_mask(const MaskSrc& m) noexcept {
    u64 h = m.fixed_word(0);
    if constexpr (MaskSrc::kFixedWords > 1u) {
        u64 hi = 0ULL;
        for (u32 b = 1u; b < MaskSrc::kFixedWords; ++b) hi |= m.fixed_word(b);
        if (hi != 0ULL) [[unlikely]] {
            for (u32 b = 1u; b < MaskSrc::kFixedWords; ++b) {
                const u64 w = m.fixed_word(b);
                if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
            }
        }
    }
    if (m.has_tail()) [[unlikely]] {
        const u32 wc = m.word_count();
        const u64 ts = m.tail_summary();
        u64 lo = ts & ~(1ULL << 63u);
        while (lo != 0ULL) {
            const u32 ew = BitOps<u64>::pop_lsb(lo);
            const u32 b  = MaskSrc::kFixedWords + ew;
            if (b >= wc) break;
            const u64 w = m.word(b);
            if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
        }
        if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
            for (u32 b = MaskSrc::kFixedWords + 63u; b < wc; ++b) {
                const u64 w = m.word(b);
                if (w != 0ULL) h = hzobrist_mix64(h ^ (w + static_cast<u64>(b) * HASH_GOLDEN_64));
            }
        }
    }
    return h;
}

template <law::Bitset Mask>
[[nodiscard]] inline typename Scene<Mask>::SlotIdx eval_active_bg(
    const Scene<Mask>& scene,
    const Regime<Mask>& regime,
    const Mask& activeBB
) noexcept {
    using S  = Scene<Mask>;
    using R  = Regime<Mask>;
    auto bb  = activeBB & regime.row(R::TypeBase, static_cast<u32>(MediaType::Background) - 1u);
    u32 best = static_cast<u32>(S::BG_SENTINEL);
    i64 bestKey = -1;
    bb.for_each_active([&](u32 s) {
        if (const Spec* sp = scene.specs.at(s); sp && sp->is_adjustment()) return;
        const i64 key  = ((static_cast<i64>(scene.effective_order_key(s)) + Z_INDEX_SORT_BIAS) << S::kSlotBits) | static_cast<i64>(s);
        const i64 take = static_cast<i64>(key > bestKey);
        const i64 m    = -take;
        best    = static_cast<u32>((static_cast<i64>(s) & m) | (static_cast<i64>(best) & ~m));
        bestKey = (key & m) | (bestKey & ~m);
    });
    return static_cast<typename S::SlotIdx>(best);
}

template <law::Bitset Mask>
[[nodiscard]] inline bool is_keyframe_varying_in_window(
    const Scene<Mask>& scene,
    u32 slot,
    TimePoint winStartMs,
    TimePoint winEndMs
) noexcept {
    using S = Scene<Mask>;
    assert(slot < scene.capacity_slots());
    const u32 s    = slot;
    const Item& it = scene.items[s];
    if (it.type == MediaType::None) return false;
    const i64 relStart = winStartMs - it.startMs;
    const i64 relEnd   = winEndMs - it.startMs;

    if (it.type == MediaType::Text) {
        if (scene.steps.has_steps(s)) {
            const i32 s0 = scene.steps.resolve_active_step(s, static_cast<i32>(relStart - 1));
            const i32 s1 = scene.steps.resolve_active_step(s, static_cast<i32>(relEnd));
            if (s0 != s1) return true;
        }
        if (const auto* fs = scene.flows.get_slot(s)) {
            const double w0 = static_cast<double>(winStartMs);
            const double w1 = static_cast<double>(winEndMs);
            for (u32 i = 0u; i < fs->spanCount; ++i) {
                const auto* sp = scene.flows.get_span(fs->spanBegin + i);
                if (!sp) continue;
                const double spStart = fs->parentStartMs + static_cast<double>(sp->startRelMs);
                const double spEnd   = fs->parentStartMs + static_cast<double>(sp->endRelMs);
                if ((spStart >= w0 && spStart <= w1) || (spEnd >= w0 && spEnd <= w1)) return true;
                if (((sp->flags & (txt::SF_HAS_TRACK | txt::SF_FLOW_ANIM)) != 0u || sp->spanTape != 0u) &&
                    w1 >= spStart && w0 <= spEnd) {
                    return true;
                }
            }
        }
    }

    auto trackVaryingInWindow = [&](const Track& tk) noexcept -> bool {
        if ((tk.count <= 1u && !tk.has_dynamic_curve()) || !tk.has_frames() || !scene.kf.buffer) return false;
        if (tk.has_dynamic_curve()) return true;
        const i32* times      = tk.times_ptr(scene.kf);
        const u32* segCurves  = tk.seg_curves_ptr(scene.kf);
        const float* lerpVals = (tk.lerpOff != INVALID_U32) ? tk.lerp_vals_ptr(scene.kf) : nullptr;
        const u32 stride      = tk.lerp_stride();
        for (u32 i = 0u; i + 1u < tk.count; ++i) {
            const i64 s0 = static_cast<i64>(times[i + 1u]);
            const i64 s1 = static_cast<i64>(times[i + 2u]);
            if (relEnd <= s0 || relStart >= s1) continue;
            if ((segCurves[i + 1u] & (curve::CURVE_FLAG_DYNAMIC | curve::CURVE_FLAG_OVERSHOOT)) != 0u) return true;
            if (tk.colorCh != 0u || tk.stepCh != 0u || tk.has_bit_anim()) return true;
            if (lerpVals) {
                const float* r0 = lerpVals + (static_cast<usize>(i) + 1u) * stride;
                const float* r1 = r0 + stride;
                for (u32 c = 0u; c < tk.lerpCh; ++c) {
                    if (r1[c] != r0[c]) return true;
                }
            }
        }
        return false;
    };

    bool anyVary = false;
    scene.for_each_slot_track(s, [&](const Track& tk) noexcept {
        if (!anyVary && trackVaryingInWindow(tk)) anyVary = true;
    });
    if (anyVary) return true;

    if (scene.row(S::SurfAnim).test_bit(s)) {
        scene.for_each_surf_track(s, [&](const Track& stk) noexcept {
            if (!anyVary && trackVaryingInWindow(stk)) anyVary = true;
        });
        if (anyVary) return true;
    }

    if (__builtin_expect(scene.fx.has_kf() && cn::fx_cnt(scene.ctrls[s]) > 0u, 0)) {
        scene.fx.for_each_in(scene.ctrls[s], [&](u32, u16 fxSlot, const Fx&) noexcept {
            scene.fx.for_each_kf_track(fxSlot, [&](const Track& ftk) noexcept {
                if (!anyVary && trackVaryingInWindow(ftk)) anyVary = true;
            });
        });
    }
    return anyVary;
}

template <law::Bitset Mask>
[[nodiscard]] inline bool is_culled_in_window(
    const Scene<Mask>& scene,
    const Regime<Mask>& regime,
    u32 slot,
    TimePoint winStart,
    TimePoint winEnd
) noexcept {
    using S = Scene<Mask>;
    const auto spSpan = scene.spans[slot];
    if (scene.row(S::Hooked).test_bit(slot) ||
        scene.row(S::DynCurve).test_bit(slot) ||
        spSpan.cnt > 1u ||
        scene.row(S::Decomp).test_bit(slot)) return false;
    if (const Spec* sp = scene.specs.at(slot); sp && sp->has_project()) return false;

    const auto& sl     = regime.slots[slot];
    const Item& it     = scene.items[slot];
    const Track& tr    = scene.primary_track(slot);
    if (tr.has_overshoot() || tr.has_dynamic_curve()) return false;
    const i32 relStart = static_cast<i32>(winStart - it.startMs);
    const i32 relEnd   = static_cast<i32>(winEnd - it.startMs);

    if (scene.styleCount == 0u && !scene.flows.is_flow(slot)) {
        if (sl.mode == TrackMode::Static) {
            if (scene.blocks[slot].template get_value<float, text_reg::OPACITY>() <= OPACITY_EPSILON) return true;
        } else if (tr.count > 1u && tr.has_frames() && scene.kf.buffer &&
                   (tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u) {
            TextBlock b0 = scene.blocks[slot];
            TextBlock b1 = scene.blocks[slot];
            tr.eval_direct(scene.kf, relStart, b0);
            tr.eval_direct(scene.kf, relEnd,   b1);
            float maxOp = stockcut::max(b0.template get_value<float, text_reg::OPACITY>(),
                                        b1.template get_value<float, text_reg::OPACITY>());
            if (maxOp <= OPACITY_EPSILON) {
                const i32* times = tr.times_ptr(scene.kf);
                for (u32 i = 0u; i < tr.count; ++i) {
                    const i32 kt = times[i + 1u];
                    if (kt > relStart && kt < relEnd) {
                        TextBlock bk = scene.blocks[slot];
                        tr.eval_direct(scene.kf, kt, bk);
                        const float kOp = bk.template get_value<float, text_reg::OPACITY>();
                        if (kOp > maxOp) maxOp = kOp;
                        if (maxOp > OPACITY_EPSILON) break;
                    }
                }
                if (maxOp <= OPACITY_EPSILON) return true;
            }
        }
    }

    if (sl.mode == TrackMode::Kinematic &&
        it.type != MediaType::Background &&
        it.rotateDeg == 0.0f && it.spinSpeed == 0.0f && sl.rotateFlags == 0u &&
        tr.count > 1u && tr.has_frames() && scene.kf.buffer &&
        (tr.animRegMaskLo & (1u << text_reg::ROTATE_DEG)) == 0u &&
        (tr.animRegMaskLo & 0x0Fu) == 0x0Fu) {
        constexpr float PADDING_HALO = 32.0f;
        TextBlock b0 = scene.blocks[slot];
        TextBlock b1 = scene.blocks[slot];
        tr.eval_direct(scene.kf, relStart, b0);
        tr.eval_direct(scene.kf, relEnd,   b1);
        const Vec4f r0 = b0.template get_value<Vec4f, 0u>();
        const Vec4f r1 = b1.template get_value<Vec4f, 0u>();
        float minX0 = stockcut::min(r0.x, r1.x);
        float minY0 = stockcut::min(r0.y, r1.y);
        float maxX1 = stockcut::max(r0.z, r1.z);
        float maxY1 = stockcut::max(r0.w, r1.w);
        const i32* times = tr.times_ptr(scene.kf);
        for (u32 i = 0u; i < tr.count; ++i) {
            const i32 kt = times[i + 1u];
            if (kt > relStart && kt < relEnd) {
                TextBlock bk = scene.blocks[slot];
                tr.eval_direct(scene.kf, kt, bk);
                const Vec4f rk = bk.template get_value<Vec4f, 0u>();
                if (rk.x < minX0) minX0 = rk.x;
                if (rk.y < minY0) minY0 = rk.y;
                if (rk.z > maxX1) maxX1 = rk.z;
                if (rk.w > maxY1) maxY1 = rk.w;
            }
        }
        if ((maxX1 + PADDING_HALO <= 0.0f) || (minX0 - PADDING_HALO >= scene.stageW) ||
            (maxY1 + PADDING_HALO <= 0.0f) || (minY0 - PADDING_HALO >= scene.stageH)) {
            return true;
        }
    }
    return false;
}

template <law::Bitset Mask>
inline void bake_rail(const Scene<Mask>& scene, Regime<Mask>& regime) noexcept {
    using S     = Scene<Mask>;
    using R     = Regime<Mask>;
    using Gen   = typename R::Gen;
    using Entry = typename R::Entry;

    if (regime.zDirty)      bake_z_buckets(scene, regime);
    if (regime.shadowDirty) bake_z_shadows(scene, regime);

    const Mask& popMask = scene.populated;
    const u32 popCount  = popMask.popcount();
    const u32 maskDepth = (popMask.depth() > 0u) ? popMask.depth() : 1u;

    // Stockfish *evCur++ / *edgeCur++ pointer-bump into reusable Regime scratch (0 heap allocs, 0 Edge struct!)
    using EdgePack = typename R::EdgePack;
    const u32 fxEvCap   = scene.fx.has_kf() ? (scene.fx.kfCount * 2u) : 0u;
    const u32 maxEvents = (popCount + scene.trackUsed) * 7u + fxEvCap + scene.styleCount * 2u + 8u;
    regime.evScratch.ensure_capacity(maxEvents);
    regime.edgeScratch.ensure_capacity(popCount * 2u + 1u);
    TimePoint* __restrict events    = regime.evScratch.data();
    TimePoint* __restrict evCur     = events;
    TimePoint* __restrict evCapEnd  = events + maxEvents;
    EdgePack*  __restrict edges     = regime.edgeScratch.data();
    EdgePack*  __restrict edgeCur   = edges;
    *evCur++ = 0;
    TimePoint maxEnd = scene.durationMs;

    Mask tmpActive;
    const auto fullBlockerView  = regime.row(R::FullBlocker);
    const auto staticOffView    = regime.row(R::StaticOff);
    const auto visualView       = regime.row(R::Visual);
    const auto hookedView       = scene.row(S::Hooked);
    const auto dynCurveView     = scene.row(S::DynCurve);
    const auto spatialDecompView = scene.row(S::Decomp);
    const auto surfAnimView     = scene.row(S::SurfAnim);
    const auto nonOccView       = scene.row(S::NonOcc);
    const auto staticOccView    = regime.row(R::StaticOcc);
    const auto intrinsicVisView = regime.row(R::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual));
    const auto kfDynAllView     = regime.row(R::CachedKf);
    const auto mediaOnlyView    = regime.row(R::MediaOnly);
    const auto bgTypeView       = regime.row(R::TypeBase, static_cast<u32>(MediaType::Background) - 1u);

    Mask layer1BlockersBB   = fullBlockerView;
    Mask staticCullBB       = staticOffView;
    Mask dynCullCandidatesBB;
    u32 runningActiveCount  = 0u;
    u32 runningVisualCount  = 0u;
    Key runningBaseZobrist  = 0ULL;
    const bool noStyleSegs  = (scene.styleCount == 0u);

    popMask.for_each_active([&](u32 s) {
        const Item& it = scene.items[s];
        if (it.endMs <= it.startMs) return;
        if (it.endMs > maxEnd) maxEnd = it.endMs;
        if (it.startMs > 0 && evCur < evCapEnd) *evCur++ = it.startMs;
        if (it.endMs   > 0 && evCur < evCapEnd) *evCur++ = it.endMs;

        const bool isVis = visualView.test_bit(s);
        if (it.endMs > 0) {
            if (it.startMs <= 0) {
                tmpActive.set_bit(s);
                ++runningActiveCount;
                if (isVis) {
                    ++runningVisualCount;
                    runningBaseZobrist ^= regime.slots[s].staticKey;
                }
                *edgeCur++ = EdgePack{{ std::bit_cast<u64>(it.endMs), static_cast<u64>(s << 1u) }};
            } else {
                *edgeCur++ = EdgePack{{ std::bit_cast<u64>(it.startMs), static_cast<u64>((s << 1u) | 1u) }};
                *edgeCur++ = EdgePack{{ std::bit_cast<u64>(it.endMs),   static_cast<u64>(s << 1u) }};
            }
        }

        if (isVis) {
            const auto& sl = regime.slots[s];
            if (it.type == MediaType::Background &&
                sl.varyingProps == 0u &&
                sl.innerFootprint.value != 0ULL &&
                scene.blocks[s].template get_value<float, text_reg::OPACITY>() >= OPACITY_OPAQUE_MIN) {
                layer1BlockersBB.set_bit(s);
            }
            const bool unhooked = !hookedView.test_bit(s);
            const Spec* sp      = unhooked ? scene.specs.at(s) : nullptr;
            const bool noProj   = unhooked && !(sp && sp->has_project());
            if (noProj && !dynCurveView.test_bit(s) && scene.spans[s].cnt <= 1u && !spatialDecompView.test_bit(s) && !scene.flows.is_flow(s)) {
                const Track& tr = scene.primary_track(s);
                if (noStyleSegs && sl.mode == TrackMode::Static &&
                    scene.blocks[s].template get_value<float, text_reg::OPACITY>() <= OPACITY_EPSILON) {
                    staticCullBB.set_bit(s);
                } else if (tr.count > 1u && tr.has_frames() && scene.kf.buffer &&
                           !tr.has_overshoot() && !tr.has_dynamic_curve()) {
                    const bool opAnim = noStyleSegs && ((tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u);
                    const bool kinBox = (sl.mode == TrackMode::Kinematic &&
                                         it.type != MediaType::Background &&
                                         it.rotateDeg == 0.0f && it.spinSpeed == 0.0f && sl.rotateFlags == 0u &&
                                         (tr.animRegMaskLo & (1u << text_reg::ROTATE_DEG)) == 0u &&
                                         (tr.animRegMaskLo & 0x0Fu) == 0x0Fu);
                    if (opAnim || kinBox) dynCullCandidatesBB.set_bit(s);
                }
            }
        }

        auto pushTrackKfBounds = [&](const Track& tk) noexcept {
            if (tk.count > 1u && tk.has_frames() && scene.kf.buffer) {
                const i32* times = tk.times_ptr(scene.kf);
                const TimePoint kfStart = it.startMs + static_cast<TimePoint>(times[1u]);
                const TimePoint kfEnd   = it.startMs + static_cast<TimePoint>(times[tk.count]);
                if (kfStart > it.startMs && kfStart < it.endMs && kfStart > 0 && evCur < evCapEnd) *evCur++ = kfStart;
                if (kfEnd   > it.startMs && kfEnd   < it.endMs && kfEnd   > 0 && evCur < evCapEnd) *evCur++ = kfEnd;
            }
        };
        scene.for_each_slot_track(s, pushTrackKfBounds);
        if (surfAnimView.test_bit(s)) {
            scene.for_each_surf_track(s, pushTrackKfBounds);
        }
        if (__builtin_expect(scene.fx.has_kf() && cn::fx_cnt(scene.ctrls[s]) > 0u, 0)) {
            scene.fx.for_each_in(scene.ctrls[s], [&](u32, u16 fxSlot, const Fx&) noexcept {
                scene.fx.for_each_kf_track(fxSlot, pushTrackKfBounds);
            });
        }
        if (__builtin_expect(scene.units.has(s), 0)) {
            if (const unit::Slot* sd = scene.units.slot(s); sd && (sd->flags & unit::sf::CAN_SETTLE) && sd->maxSettleMs > 0.0f) {
                const TimePoint settleT = it.startMs + static_cast<TimePoint>(std::ceil(sd->maxSettleMs));
                if (settleT > it.startMs && settleT < it.endMs && settleT > 0 && evCur < evCapEnd) {
                    *evCur++ = settleT;
                }
            }
        }
    });
    layer1BlockersBB -= nonOccView;

    for (u32 i = 0u; i < scene.styleCount; ++i) {
        const Style& seg = scene.styles[i];
        if (seg.endMs <= seg.startMs) continue;
        if (seg.endMs > maxEnd) maxEnd = seg.endMs;
        if (seg.startMs > 0 && evCur < evCapEnd) *evCur++ = seg.startMs;
        if (seg.endMs   > 0 && evCur < evCapEnd) *evCur++ = seg.endMs;
    }
    if (maxEnd > 0 && evCur < evCapEnd) *evCur++ = maxEnd;

    std::sort(events, evCur);
    const u32 evCount   = static_cast<u32>(evCur - events);
    const u32 edgeCount = static_cast<u32>(edgeCur - edges);
    if (edgeCount > 1u) {
        std::sort(edges, edgeCur,
                  [](const EdgePack& a, const EdgePack& b) noexcept {
                      return std::bit_cast<TimePoint>(a[0]) < std::bit_cast<TimePoint>(b[0]);
                  });
    }
    TimePoint* uniqCur = events;
    for (u32 i = 0u; i < evCount; ++i) {
        if (uniqCur == events || events[i] != uniqCur[-1]) {
            *uniqCur++ = events[i];
        }
    }
    const u32 uniqCount = static_cast<u32>(uniqCur - events);

    const u32 spanCount    = (uniqCount >= 2u) ? (uniqCount - 1u) : 0u;
    const u32 totalRegimes = spanCount + 2u;
    const u32 tailId       = spanCount + 1u;
    const TimePoint finalEndMs = (uniqCount > 0u) ? events[uniqCount - 1u] : 0;

    u32 shift = TIME_CHUNK_SHIFT;
    while (shift < 24u && finalEndMs > 0 && ((static_cast<u64>(finalEndMs) >> shift) + 1u) > R::kMaxDirBuckets) {
        ++shift;
    }
    const u32 bucketCount = (finalEndMs > 0) ? (static_cast<u32>(static_cast<u64>(finalEndMs) >> shift) + 1u) : 1u;
    regime.prepare_rail(totalRegimes, bucketCount, shift, maskDepth);

    const u64 emptyActiveHash = hash_regime_mask(Mask{});
    {
        Entry& e0       = regime.entry(0u);
        e0              = Entry{};
        e0.tStart       = TIME_MIN_SENTINEL_I64;
        e0.tEnd         = 0;
        e0.activeHash   = emptyActiveHash;
        e0.activeBgSlot = static_cast<u16>(S::BG_SENTINEL);
    }

    Mask tmpKf;
    Mask tmpOcc;
    Mask tmpCulled;
    Mask tmpVarying;
    const bool hasAnyKf      = kfDynAllView.any();
    const bool hasAnyDynCull = dynCullCandidatesBB.any();
    const bool hasAnyBlocker = layer1BlockersBB.any();

    u32 edgeIdx         = 0u;
    u16 prevBgSlot      = static_cast<u16>(S::BG_SENTINEL);
    u64 prevActiveHash  = 0ULL;
    u64 prevAccumOpaque = 0ULL;
    u32 curTopoId       = 0u;
    u32 prevStyleSeg    = INVALID_U32;
    Mask prevCulled;

    for (u32 r = 1u; r <= spanCount; ++r) {
        const TimePoint tStart = events[r - 1u];
        const TimePoint tEnd   = events[r];
        Entry& e       = regime.entry(r);
        e              = Entry{};
        e.tStart       = tStart;
        e.tEnd         = tEnd;
        e.styleSegIdx  = scene.find_style(tStart);

        bool activeChanged = (r == 1u);
        while (edgeIdx < edgeCount && std::bit_cast<TimePoint>(edges[edgeIdx][0]) <= tStart) {
            const u32 sf    = static_cast<u32>(edges[edgeIdx++][1]);
            const u32 s     = sf >> 1u;
            const bool isVis = visualView.test_bit(s);
            if ((sf & 1u) != 0u) {
                tmpActive.set_bit(s);
                ++runningActiveCount;
                if (isVis) {
                    ++runningVisualCount;
                    runningBaseZobrist ^= regime.slots[s].staticKey;
                }
            } else {
                tmpActive.clear_bit(s);
                --runningActiveCount;
                if (isVis) {
                    --runningVisualCount;
                    runningBaseZobrist ^= regime.slots[s].staticKey;
                }
            }
            activeChanged = true;
        }

        regime.active_bb(r) = tmpActive;
        e.activeCount       = static_cast<u16>(runningActiveCount);
        e.baseZobrist       = runningBaseZobrist;
        e.activeVisualCount = static_cast<u16>(runningVisualCount);

        if (activeChanged) {
            prevBgSlot     = static_cast<u16>(eval_active_bg(scene, regime, tmpActive));
            prevActiveHash = hash_regime_mask(tmpActive);
            tmpOcc         = tmpActive & staticOccView;
            u64 accumOpaque = 0ULL;
            if (hasAnyBlocker && (tmpActive & layer1BlockersBB).any()) {
                i32 topBlockerLevel = -1;
                (tmpActive & layer1BlockersBB).for_each_active([&](u32 s) {
                    const i32 lv = static_cast<i32>(regime.slots[s].zLevel);
                    if (lv > topBlockerLevel) topBlockerLevel = lv;
                });
                for (i32 level = topBlockerLevel; level >= 0; --level) {
                    if (accumOpaque == ~0ULL) {
                        tmpOcc |= ((tmpActive & (regime.zBuckets[static_cast<u32>(level)] | regime.zPrefix[static_cast<u32>(level)])) - nonOccView);
                        break;
                    }
                    u64 pendingZBandOpaque = 0ULL;
                    if (accumOpaque == 0ULL) {
                        (regime.zBuckets[static_cast<u32>(level)] & tmpActive & layer1BlockersBB).for_each_active([&](u32 slot) {
                            pendingZBandOpaque |= regime.slots[slot].innerFootprint.value;
                        });
                    } else {
                        ((regime.zBuckets[static_cast<u32>(level)] & tmpActive) - nonOccView).for_each_active([&](u32 slot) {
                            const auto& sl = regime.slots[slot];
                            if (sl.mode == TrackMode::Static &&
                                sl.tileFootprint.value != 0ULL &&
                                (sl.tileFootprint.value & ~accumOpaque) == 0ULL) {
                                tmpOcc.set_bit(slot);
                                return;
                            }
                            if (layer1BlockersBB.test_bit(slot)) {
                                pendingZBandOpaque |= sl.innerFootprint.value;
                            }
                        });
                    }
                    accumOpaque |= pendingZBandOpaque;
                }
            }
            prevAccumOpaque = accumOpaque;
        }
        e.activeBgSlot      = prevBgSlot;
        e.activeHash        = prevActiveHash;
        e.opaqueTiles       = Bitboard(prevAccumOpaque);
        regime.occ_bb(r)    = tmpOcc;

        tmpKf.clear();
        if (hasAnyKf) {
            (tmpActive & kfDynAllView).for_each_active([&](u32 s) {
                if (is_keyframe_varying_in_window(scene, s, tStart, tEnd)) {
                    tmpKf.set_bit(s);
                }
            });
        }
        regime.kf_bb(r) = tmpKf;

        tmpCulled = tmpOcc | (tmpActive & staticCullBB);
        if (hasAnyDynCull) {
            ((tmpActive & dynCullCandidatesBB) - tmpCulled).for_each_active([&](u32 s) {
                if (is_culled_in_window(scene, regime, s, tStart, tEnd)) {
                    tmpCulled.set_bit(s);
                }
            });
        }
        regime.culled_bb(r) = tmpCulled;

        const bool culledChanged = activeChanged || (hasAnyDynCull && (tmpCulled != prevCulled));
        if (activeChanged || e.styleSegIdx != prevStyleSeg || culledChanged) {
            ++curTopoId;
            prevStyleSeg = e.styleSegIdx;
            if (hasAnyDynCull) prevCulled = tmpCulled;
        }
        e.topoId = curTopoId;

        const auto liveVisualExpr = (tmpActive & visualView) - tmpCulled;
        tmpVarying = liveVisualExpr & (intrinsicVisView | tmpKf);
        regime.varying_live_bb(r) = tmpVarying;

        u32 pairMask = 0u;
        (tmpVarying - mediaOnlyView).for_each_active([&](u32 s) {
            const u32 m = static_cast<u32>(regime.slots[s].mode);
            const u32 t = static_cast<u32>(scene.items[s].type);
            assert(m < TRACK_MODE_NB && t < MEDIA_TYPE_NB);
            pairMask |= (1u << ((m << 3u) | t));
        });
        e.varyingPairMask  = pairMask;
        e.varyingPairCount = static_cast<u8>(__builtin_popcount(pairMask));

        const u32 liveVis = tmpCulled.empty() ? runningVisualCount : liveVisualExpr.popcount();
        e.liveVisualCount = static_cast<u16>(liveVis);
        u8 flags = REGIME_FLAG_NONE;
        if (tmpVarying.any())         flags |= REGIME_FLAG_VARYING_LIVE;
        if (prevAccumOpaque == ~0ULL) flags |= REGIME_FLAG_FULL_OPAQUE;
        if (liveVis > 0u)             flags |= REGIME_FLAG_HAS_LIVE_VIS;
        if (prevAccumOpaque != ~0ULL && (tmpVarying & bgTypeView).any()) {
            flags |= REGIME_FLAG_HAS_DYN_OPAQUE_BG;
        }
        if (e.styleSegIdx != INVALID_U32) {
            flags |= REGIME_FLAG_HAS_STYLE;
        }
        if ((tmpVarying & mediaOnlyView).any()) {
            flags |= REGIME_FLAG_HAS_MEDIA_VARYING;
        }
        if (regime.hasIntrinsicVisual && (tmpActive & intrinsicVisView).any()) {
            flags |= REGIME_FLAG_HAS_INTRINSIC;
        }
        e.flags = flags;
        if ((flags & REGIME_FLAG_VARYING_LIVE) == 0u) {
            e.stepGen = static_cast<u8>(Gen::Static);
        } else if ((flags & (REGIME_FLAG_HAS_DYN_OPAQUE_BG | REGIME_FLAG_HAS_STYLE)) != 0u) {
            e.stepGen = static_cast<u8>(Gen::Full);
        } else if ((flags & REGIME_FLAG_HAS_MEDIA_VARYING) != 0u) {
            e.stepGen = static_cast<u8>(Gen::Media);
        } else if (pairMask != 0u && (pairMask & (pairMask - 1u)) == 0u) {
            e.stepGen       = static_cast<u8>(Gen::Single);
            e.singlePairIdx = static_cast<u8>(BitOps<u32>::lsb(pairMask));
        } else {
            e.stepGen = static_cast<u8>(Gen::Multi);
        }

        // Phase 3B: Regime Static Z-Island Detection (up to 2 contiguous static runs per regime, all 7 soundness checks!)
        u64 packedIslands = R::kEmptyIslands;
        if (e.styleSegIdx == INVALID_U32 && liveVis >= 2u && regime.zRankCount >= 2u) {
            u16 bestLo[2] = { 0xFFFFu, 0xFFFFu };
            u16 bestHi[2] = { 0xFFFFu, 0xFFFFu };
            u32 bestLen[2] = { 0u, 0u };
            bool seenDynamicBelow = false;
            u16 runLo = 0xFFFFu;
            u16 runHi = 0xFFFFu;
            u32 runLen = 0u;
            u32 runTransCount = 0u;
            bool runBottomOpaque = false;
            Rect<float> runOpaqueRect{ 0.0f, 0.0f, 0.0f, 0.0f };

            auto flushRun = [&]() noexcept {
                if (runLen >= 2u) {
                    const u32 slotIdx = (bestLen[0] <= bestLen[1]) ? 0u : 1u;
                    if (runLen > bestLen[slotIdx]) {
                        bestLo[slotIdx] = runLo;
                        bestHi[slotIdx] = runHi;
                        bestLen[slotIdx] = runLen;
                    }
                }
                runLo = 0xFFFFu; runHi = 0xFFFFu; runLen = 0u;
                runTransCount = 0u; runBottomOpaque = false;
                runOpaqueRect = Rect<float>{ 0.0f, 0.0f, 0.0f, 0.0f };
            };

            const u32 rankCnt = static_cast<u32>(regime.zRankCount);
            for (u32 rk = 0u; rk < rankCnt; ++rk) {
                const u32 s = static_cast<u32>(regime.rankToSlot[rk]);
                if (!tmpActive.test_bit(s) || !visualView.test_bit(s) || tmpCulled.test_bit(s)) continue;
                const auto& it = scene.items[s];
                const auto& sl = regime.slots[s];
                const bool isDynamic = tmpVarying.test_bit(s) ||
                                       (it.type == MediaType::Video) ||
                                       (sl.mode != TrackMode::Static);
                bool eligible = !isDynamic &&
                                !scene.flows.is_flow(s) &&
                                !scene.steps.has_steps(s) &&
                                (scene.units.slot(s) == nullptr);
                bool slotOpaque = (it.type == MediaType::Background) &&
                                  ((it.resourceId >> 24) == 255u) &&
                                  (it.rotateDeg == 0.0f && it.spinSpeed == 0.0f) &&
                                  (sl.resolvedOpacity >= OPACITY_OPAQUE_MIN);
                if (const Spec* sp = scene.specs.at(s); eligible && sp != nullptr) {
                    // Unconditional Blend::Normal, no sub-pass GPU FX (avoids nested FBO viewport reset inside atlas cell),
                    // no backdrop/adjustment, no time/audio/project FX.
                    if (sp->hw_blend() || sp->blend() != Blend::Normal ||
                        sp->has_any_gpu_fx() || sp->has_time_fx() || sp->has_project() || sp->needs_backdrop() ||
                        (sp->auxMask & (effect_algebra::AUX_HISTORY_RING | effect_algebra::AUX_AUDIO_FFT)) != 0ULL) {
                        eligible = false;
                    }
                }
                bool hasOuterShadow = false;
                if (const Surface* sf = scene.surfaces.find(s); eligible && sf != nullptr) {
                    if (surf::has_alpha_cut(*sf)) slotOpaque = false;
                    if (sf->template get_value<bool, surf::bit::HAS_SHADOW, 1>() &&
                        !sf->template get_value<bool, surf::bit::SHADOW_IN, 1>()) {
                        hasOuterShadow = true;
                    }
                }
                if (!eligible) {
                    flushRun();
                    if (isDynamic) seenDynamicBelow = true;
                    continue;
                }
                if constexpr (arch::kIsDesktop) {
                    // Desktop Bit-Exact MAE == 0.0 soundness policy:
                    // Either every translucent layer is 100% contained inside an opaque unrotated island bottom (0 overhang premul error),
                    // OR the island contains at most 1 translucent layer total (exact against any stage bg or lower layer!).
                    if (runLen == 0u) {
                        runLo = static_cast<u16>(rk);
                        runHi = static_cast<u16>(rk);
                        runLen = 1u;
                        runBottomOpaque = slotOpaque;
                        runOpaqueRect = slotOpaque ? sl.aabb : Rect<float>{ 0.0f, 0.0f, 0.0f, 0.0f };
                        runTransCount = slotOpaque ? 0u : 1u;
                    } else {
                        const bool containedInOpaque = runBottomOpaque && !hasOuterShadow &&
                            (sl.aabb.x0 >= runOpaqueRect.x0 && sl.aabb.y0 >= runOpaqueRect.y0 &&
                             sl.aabb.x1 <= runOpaqueRect.x1 && sl.aabb.y1 <= runOpaqueRect.y1);
                        const u32 nextTrans = runTransCount + ((slotOpaque || containedInOpaque) ? 0u : 1u);
                        if (nextTrans > 1u) {
                            flushRun();
                            runLo = static_cast<u16>(rk);
                            runHi = static_cast<u16>(rk);
                            runLen = 1u;
                            runBottomOpaque = slotOpaque;
                            runOpaqueRect = slotOpaque ? sl.aabb : Rect<float>{ 0.0f, 0.0f, 0.0f, 0.0f };
                            runTransCount = slotOpaque ? 0u : 1u;
                        } else {
                            runHi = static_cast<u16>(rk);
                            ++runLen;
                            runTransCount = nextTrans;
                        }
                    }
                } else {
                    if (runLen == 0u) { runLo = static_cast<u16>(rk); }
                    runHi = static_cast<u16>(rk);
                    ++runLen;
                }
            }
            flushRun();
            if (bestLo[0] != 0xFFFFu && bestLo[1] != 0xFFFFu && bestLo[1] < bestLo[0]) {
                std::swap(bestLo[0], bestLo[1]);
                std::swap(bestHi[0], bestHi[1]);
            }
            packedIslands = R::pack_static_islands(bestLo[0], bestHi[0], bestLo[1], bestHi[1]);
        }
        regime.staticIslands[r] = packedIslands;
    }

    {
        Entry& et       = regime.entry(tailId);
        et              = Entry{};
        et.tStart       = finalEndMs;
        et.tEnd         = TIME_MAX_SENTINEL_I64;
        et.activeHash   = emptyActiveHash;
        et.topoId       = curTopoId + 1u;
        et.activeBgSlot = static_cast<u16>(S::BG_SENTINEL);
    }

    const TimePoint bucketSpan = 1LL << shift;
    u32 curR = 1u;
    for (u32 b = 0u; b < bucketCount; ++b) {
        const TimePoint bStart = static_cast<TimePoint>(b) << shift;
        const TimePoint bEnd   = bStart + bucketSpan;
        while (curR <= spanCount && regime.entry(curR).tEnd <= bStart) ++curR;
        const u32 firstR = (curR <= spanCount) ? curR : tailId;
        u32 lastR        = firstR;
        while (lastR < spanCount && regime.entry(lastR + 1u).tStart < bEnd) ++lastR;
        regime.dir[b] = { firstR, lastR };
    }
    regime.dir[0u].first              = 0u;
    regime.dir[bucketCount - 1u].last = tailId;
    regime.dirty                      = false;
    regime.sceneEpoch                 = scene.epoch;
}

template <law::Bitset Mask>
inline void bake(
    const Scene<Mask>& scene,
    Regime<Mask>& regime
) noexcept {
    regime.sync_capacity(scene.capacity_slots());
    bake_caches(scene, regime);
    bake_rail(scene, regime);
}

template <law::Bitset Mask>
inline void erase_slot(Scene<Mask>& scene, Regime<Mask>& regime, u32 slot, u32 batchDepth) noexcept {
    using S = Scene<Mask>;
    using R = Regime<Mask>;
    assert(slot < scene.capacity_slots());
    const u32 s = slot;
    remove_z_slot(scene, regime, slot, batchDepth);
    scene.row(S::Order).clear_bit(slot);
    scene.orderKey[s] = 0;
    regime.row(R::Visual).clear_bit(slot);
    regime.row(R::Drawable).clear_bit(slot);
    regime.row(R::Text).clear_bit(slot);
    regime.row(R::Continuous).clear_bit(slot);
    const u32 typeIdx = static_cast<u32>(scene.items[slot].type);
    assert(typeIdx < MEDIA_TYPE_NB);
    if (typeIdx > 0u) {
        auto typeRow = regime.row(R::TypeBase, typeIdx - 1u);
        typeRow.clear_bit(slot);
        if (typeRow.empty()) {
            regime.presentTypes &= static_cast<u16>(~(1u << typeIdx));
        }
    }
    scene.populated.clear_bit(slot);
    const u32 tierIdx = static_cast<u32>(scene.items[slot].tier);
    assert(tierIdx < MEDIA_TIER_NB);
    regime.row(R::TierBase, tierIdx).clear_bit(slot);
    for (u32 m = 0u; m < TRACK_MODE_NB; ++m)     regime.row(R::ModeBase, m).clear_bit(slot);
    for (u32 n = 0u; n < DYNAMIC_NATURE_NB; ++n) regime.row(R::NatureBase, n).clear_bit(slot);
    for (u32 a = 0u; a < DYNAMIC_AXIS_NB; ++a)   regime.row(R::AxisBase, a).clear_bit(slot);

    scene.items[slot].type             = MediaType::None;
    scene.items[slot].uid              = 0u;
    regime.slots[slot]                 = typename R::Slot{};
    regime.slots[slot].topLevelIndex   = static_cast<u16>(s);
    scene.spans[slot]                  = typename S::Span{};
    scene.spatials.erase(slot);
    scene.pivots.erase(slot);
    scene.row(S::Origin).clear_bit(slot);
    scene.row(S::Decomp).clear_bit(slot);
    scene.row(S::DynCurve).clear_bit(slot);
    scene.row(S::AnimShape).clear_bit(slot);
    scene.defProps[slot].clear();
    scene.kfProps[slot].clear();
    scene.impProps[slot].clear();
    scene.impReg[slot]  = 0u;
    scene.impBits[slot] = 0ULL;
    scene.surfaces.erase(slot);
    scene.row(S::SurfAnim).clear_bit(slot);
    scene.blocks[slot] = scene.make_default_block();
    scene.unlink_child(slot);
    cn::init(scene.ctrls[slot]);
    scene.row(S::Hooked).clear_bit(slot);
    scene.row(S::TimeHook).clear_bit(slot);
    scene.row(S::AudioHook).clear_bit(slot);
    scene.paths.clear_slot(slot);
    scene.units.clear_slot(slot);
    scene.specs.clear_slot(slot);
    scene.bass[slot].clear();
    scene.row(S::Bass).clear_bit(slot);
    regime.hasBass     = scene.row(S::Bass).any();
    regime.shadowDirty = true;
    scene.bump_slot(slot);
}

template <law::Bitset Mask>
inline void stage_slot_keyframe(
    Scene<Mask>& scene,
    u32 s, u32 kfIdx, i32 offsetMs, float opacity,
    float x, float y, float w, float h, float rotateDeg, float scale
) noexcept {
    const u32 k           = (kfIdx < MAX_KEYFRAMES_PER_SLOT) ? kfIdx : (MAX_KEYFRAMES_PER_SLOT - 1u);
    const Track oldTr     = scene.primary_track(s);
    const u32 newCount    = (k + 1u > oldTr.count) ? (k + 1u) : oldTr.count;
    const u32 prevCurve   = (oldTr.has_frames() && scene.kf.buffer)
        ? oldTr.seg_curves_ptr(scene.kf)[1u]
        : curve::CURVE_LINEAR;
    const u32 prevContent = oldTr.contentMask;

    using UniversalMedia = Media<MediaType::Text, TextBlock>;
    UniversalMedia baseM{};
    static_cast<TextBlock&>(baseM) = scene.blocks[s];
    const Item& it = scene.items[s];
    baseM.template set_value<0u>(Vec4f{it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH});
    baseM.template set_value<4u>(it.rotateDeg);
    baseM.template set_value<5u>(1.0f);
    baseM.template set_value<6u>(scene.blocks[s].template get_value<float, text_reg::OPACITY>());

    MultiArray<Keyframe<UniversalMedia>, MAX_KEYFRAMES_PER_SLOT> staging;
    for (u32 i = 0u; i < newCount; ++i) {
        staging[i].offsetMs = (i < oldTr.count) ? oldTr.offset_ms(scene.kf, i) : 0;
        staging[i].curve    = (i < oldTr.count && oldTr.has_frames() && scene.kf.buffer)
            ? oldTr.seg_curves_ptr(scene.kf)[i + 1u]
            : prevCurve;
        staging[i].state    = baseM;
        if (i < oldTr.count && oldTr.has_frames() && oldTr.lerpOff != INVALID_U32) {
            const u8* addrs  = oldTr.lerp_addrs_ptr(scene.kf);
            const float* row = oldTr.lerp_vals_ptr(scene.kf) + (static_cast<usize>(i) + 1u) * oldTr.lerp_stride();
            for (u32 c = 0u; c < oldTr.lerpCh; ++c) {
                staging[i].state.set_value(addrs[c], row[c]);
            }
        }
    }

    const float effW        = (w > 0.0f || scale == 0.0f) ? w : it.baseW;
    const float effH        = (h > 0.0f || scale == 0.0f) ? h : it.baseH;
    staging[k].offsetMs     = offsetMs;
    staging[k].curve        = prevCurve;
    staging[k].state.template set_value<0u>(Vec4f{x, y, x + effW, y + effH});
    staging[k].state.template set_value<4u>(rotateDeg);
    staging[k].state.template set_value<5u>(scale);
    staging[k].state.template set_value<6u>(opacity);

    Track& dst = scene.ensure_primary_track(s);
    dst.template bake_from_keyframes<UniversalMedia>(
        scene.kf, staging.data(), newCount, baseM, prevCurve, prevContent, true, stockcut::Mask<u64[1]>(0x7FULL));
    scene.sync_anim_shape_bit(s);
    scene.bump_slot(s);
}

template <law::Bitset Mask>
inline void patch_track_info(
    Scene<Mask>& scene,
    u32 s, u32 count, u32 defaultCurve, u32 contentMask, u32 hasSpatial, u64 kfProps
) noexcept {
    Track& tr = scene.ensure_primary_track(s);
    if (count == 0u) {
        tr.count = 0u;
    } else if (tr.count == 0u) {
        tr.count = static_cast<u16>((count <= MAX_KEYFRAMES_PER_SLOT) ? count : MAX_KEYFRAMES_PER_SLOT);
    }
    scene.sync_anim_shape_bit(s);
    tr.contentMask = contentMask;
    u8 newMeta = static_cast<u8>(tr.meta & ~(TRACK_FLAG_HAS_SPATIAL | TRACK_FLAG_DYNAMIC_CURVE | TRACK_FLAG_HAS_OVERSHOOT));
    if (hasSpatial != 0u || tr.has_any_anim())                   newMeta |= TRACK_FLAG_HAS_SPATIAL;
    if ((defaultCurve & curve::CURVE_FLAG_DYNAMIC)   != 0u)      newMeta |= TRACK_FLAG_DYNAMIC_CURVE;
    if ((defaultCurve & curve::CURVE_FLAG_OVERSHOOT) != 0u)      newMeta |= TRACK_FLAG_HAS_OVERSHOOT;
    tr.meta = newMeta;
    if (tr.has_frames() && scene.kf.buffer) {
        u32* segCurves   = tr.seg_curves_ptr_mut(scene.kf);
        float* invSpans  = tr.inv_spans_ptr_mut(scene.kf);
        const i32* times = tr.times_ptr(scene.kf);
        const u32 n2     = static_cast<u32>(tr.count) + 2u;
        for (u32 i = 0u; i < n2; ++i) {
            segCurves[i] = defaultCurve;
            if (i >= 1u && i < static_cast<u32>(tr.count)) {
                const i32 span = times[i + 1u] - times[i];
                invSpans[i] = (span > 0 && (defaultCurve & curve::CURVE_KIND_MASK) != curve::CURVE_HOLD)
                    ? (1.0f / static_cast<float>(span))
                    : 0.0f;
            }
        }
        tr.cursor        = 0u;
        tr.contentCursor = 0u;
    }
    if (kfProps != 0ULL) {
        scene.kfProps[s].words[0] |= kfProps;
    }
    scene.bump_slot(s);
}

} // namespace stockcut
