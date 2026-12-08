// ============================================================================
// native/timeline/position.h
// CoreEngine - Stockfish Hot Frame Engine (Position<Mask> + State<Mask>)
// ----------------------------------------------------------------------------
// Physical Stratification & Single-Noun Architecture:
//   - Scene<Mask>    (scene.h)  : Cold authoring SSOT, flat Track pool, 9 Arenas
//   - Regime<Mask>   (regime.h) : Immutable compiled topology, Z-order & rail
//   - Pose<Mask>     (pose.h)   : Evaluated SoA output planes + 8-row Mask::Bank
//   - bake / patch   (bake.h)   : Stateless Scene -> Regime compiler
//   - State<Mask>    (this)     : 128B per-frame Zobrist & dirty bitboard record
//   - Position<Mask> (this)     : 64B CL0 Horizon Gate + State ring + Pose + Cache
// ============================================================================
#pragma once

#include "fields.h"
#include "pose.h"
#include "scene.h"
#include "regime.h"
#include "bake.h"
#include <cassert>
#include <cstring>

namespace stockcut {

using EvalMeta       = Pose<>::Meta;
using EvalPlanesView = Pose<>::View;
using EvalPlanesAbi  = Pose<>::Abi;

enum StateFlags : u32 {
    STATE_FLAG_NONE         = 0u,
    STATE_FLAG_EVAL_PENDING = 1u << 0,
    STATE_FLAG_FULL_OPAQUE  = 1u << 1,
    STATE_FLAG_HAS_DIRTY    = 1u << 2,
    STATE_FLAG_DIRTY_ZERO   = 1u << 3,
};

template <law::Bitset Mask = DefaultSlotMask>
struct alignas(64) State {
    Key       key;
    Key       visualExactKey;
    TimePoint timeMs;
    Bitboard  occludedBB;
    State*    previous;
    u32       regimeId;
    u32       activeVisualCount;
    u32       generation;
    u32       stateFlags;
    u32       activeCount;
    u32       horizonSeal;

    Mask activeBB;
    Mask dirtyBB;
    Mask occludedSlotsBB;
    Mask culledSlotsBB;
    Mask dirtyTransformBB;
    Mask dirtyOpacityBB;
    Mask dirtyContentBB;
};
static_assert(law::Aligned<State<Mask<u64[1]>>> && sizeof(State<Mask<u64[1]>>) == 128,
              "State<Mask<u64[1]>> must be exactly 128 bytes (2 L1 cachelines)");

template <law::Bitset Mask = DefaultSlotMask>
using StateInfo = State<Mask>;

template <law::Bitset Mask = DefaultSlotMask>
class alignas(64) Position {
public:
    static constexpr usize CAPACITY    = Mask::BITS;
    static constexpr usize BLOCK_COUNT = Mask::BLOCK_COUNT;

    using SceneT        = Scene<Mask>;
    using RegimeT       = Regime<Mask>;
    using PoseT         = Pose<Mask>;
    using Gen           = typename RegimeT::Gen;
    using SlotIdx       = typename SceneT::SlotIdx;
    using SpatialFrame  = stockcut::SpatialFrame;
    using KfArena       = stockcut::KfArena;
    using MaskView      = typename PoseT::ViewMask;
    using ConstMaskView = typename PoseT::ConstMask;

    static constexpr u32     kSlotBits   = SceneT::kSlotBits;
    static constexpr SlotIdx BG_SENTINEL = SceneT::BG_SENTINEL;

    template <typename T>
    using SlotStorage = typename SceneT::template SlotVec<T>;

    struct alignas(64) Cache {
        // --- CACHELINE 0 (64B on wasm32): HOT VARYING-FRAME ARRAY HEADERS ---
        mutable SlotStorage<Poly4>          poly;
        mutable SlotStorage<u64>            polyKey;
        SlotStorage<Key>                    slotDynKey;
        SlotStorage<TextBlock>              blocks;
        mutable MultiArray<Horner<8>[], 64> horner;
        mutable MultiArray<u64[], 64>       hornerKey;
        SlotStorage<u32>                    resId;
        SlotStorage<float>                  opacity;
        // --- WARM DIFF & ROOT SSOT ---
        SlotDiff<CAPACITY>                  diff;
        alignas(64) TextBlock               rootBlock;
        Sparse<Surface>                     surfaces{};
        // --- COLD STYLE ENVIRONMENT (~1.1 KB) ---
        Style::Env                          style;
    };

    // Standalone constructor (allocates owned Scene + Regime)
    Position() noexcept
        : ownedScene_(make_unique_aligned<SceneT>()),
          ownedRegime_(make_unique_aligned<RegimeT>())
    {
        bind(*ownedScene_, *ownedRegime_);
        clear();
    }

    // Stockfish SMP Worker constructor (0 Scene/Regime allocation; shares Scene & Regime!)
    Position(SceneT& sceneRef, RegimeT& regimeRef) noexcept {
        bind(sceneRef, regimeRef);
    }

    inline void bind(SceneT& sceneRef, RegimeT& regimeRef) noexcept {
        scene_  = &sceneRef;
        regime_ = &regimeRef;
        reset_runtime_state();
    }

    [[nodiscard]] [[gnu::always_inline]] inline SceneT&        scene() noexcept        { return *scene_; }
    [[nodiscard]] [[gnu::always_inline]] inline const SceneT&  scene() const noexcept  { return *scene_; }
    [[nodiscard]] [[gnu::always_inline]] inline RegimeT&       regime() noexcept       { return *regime_; }
    [[nodiscard]] [[gnu::always_inline]] inline const RegimeT& regime() const noexcept { return *regime_; }
    [[nodiscard]] [[gnu::always_inline]] inline PoseT&         pose() noexcept         { return pose_; }
    [[nodiscard]] [[gnu::always_inline]] inline const PoseT&   pose() const noexcept   { return pose_; }

    [[nodiscard]] [[gnu::always_inline]] inline u32 capacity_slots() const noexcept {
        return scene_->capacity_slots();
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 clamp_slot(u32 slot) const noexcept {
        return scene_->clamp_slot(slot);
    }

    inline void ensure_horner_capacity(u32 needed) const noexcept {
        if (needed <= cache_.horner.capacity()) [[likely]] return;
        u32 nc = cache_.horner.capacity() ? cache_.horner.capacity() : 64u;
        while (nc < needed) nc <<= 1u;
        cache_.horner.ensure_zeroed(nc);
        cache_.hornerKey.ensure_zeroed(nc);
    }

    inline void sync_capacity() noexcept {
        const u32 capSlots = scene_->capacity_slots();
        if constexpr (Mask::kIsDynamic) {
            const u32 oldCap = cache_.blocks.capacity();
            if (capSlots > oldCap) {
                cache_.blocks.ensure_zeroed(capSlots);
                cache_.slotDynKey.ensure_zeroed(capSlots);
                cache_.resId.ensure_zeroed(capSlots);
                cache_.opacity.ensure_zeroed(capSlots);
                cache_.poly.ensure_zeroed(capSlots);
                cache_.polyKey.ensure_zeroed(capSlots);
                cache_.surfaces.sync_slots(capSlots);
                pose_.grow(oldCap, capSlots);
                for (u32 i = oldCap; i < capSlots; ++i) {
                    cache_.blocks[i]     = scene_->blocks[i];
                    cache_.slotDynKey[i] = 0ULL;
                    cache_.resId[i]      = regime_->slots[i].resolvedResource;
                    cache_.opacity[i]    = regime_->slots[i].resolvedOpacity;
                }
            }
        }
        ensure_horner_capacity(scene_->trackUsed);
    }

    [[gnu::always_inline]] inline void ensure_slot_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > scene_->cap || cache_.blocks.capacity() < scene_->cap) [[unlikely]] {
                scene_->ensure_capacity(needed);
                regime_->sync_capacity(scene_->cap);
                sync_capacity();
            }
        }
    }

    void clear() noexcept {
        scene_->clear();
        const u32 capSlots = scene_->capacity_slots();
        regime_->clear(capSlots);
        reset_runtime_state();
        bake_caches(*scene_, *regime_);
        sceneEpoch_ = scene_->epoch;
    }

    inline void set_stage_dimensions(float w, float h) noexcept {
        scene_->stageW = (w > 0.0f) ? w : DEFAULT_STAGE_WIDTH_F32;
        scene_->stageH = (h > 0.0f) ? h : DEFAULT_STAGE_HEIGHT_F32;
        for (Mask occ = populated_slots(); occ;) {
            recompute_slot(occ.pop_lsb());
        }
        regime_->shadowDirty = true;
        scene_->bump_topo();
        touch();
    }
    [[nodiscard]] inline float stage_w() const noexcept { return scene_->stageW; }
    [[nodiscard]] inline float stage_h() const noexcept { return scene_->stageH; }

    inline void set_duration(TimePoint durMs) noexcept {
        scene_->durationMs = durMs;
        scene_->bump_topo();
        touch();
    }
    [[nodiscard]] inline TimePoint    duration() const noexcept { return scene_->durationMs; }
    [[nodiscard]] inline TimePoint    time() const noexcept     { return timeMs_; }
    [[nodiscard]] inline State<Mask>* state() const noexcept    { return st_; }
    [[nodiscard]] inline u32          configuration_epoch() const noexcept { return scene_->epoch; }
    [[nodiscard]] inline u32          topology_epoch() const noexcept      { return scene_->topoEpoch; }

    [[nodiscard]] inline bool        has_items() const noexcept       { return scene_->populated.any(); }
    [[nodiscard]] inline const Mask& populated_slots() const noexcept { return scene_->populated; }
    [[nodiscard]] inline bool        empty(u32 slot) const noexcept   { return !scene_->populated.test_bit(slot); }

    [[nodiscard]] [[gnu::always_inline]] inline const Mask& active_items() const noexcept {
        return st_->activeBB;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 current_regime_id() const noexcept {
        return regimeId_;
    }
    [[nodiscard]] [[gnu::always_inline]] inline const typename RegimeT::Entry& current_regime() const noexcept {
        return regime_->entry(regimeId_);
    }
    [[nodiscard]] [[gnu::always_inline]] inline u64 regime_token() const noexcept {
        return regimeToken_;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 current_live_visual_count() const noexcept {
        return regime_->entry(regimeId_).liveVisualCount;
    }

    [[gnu::always_inline]] inline void invalidate_horizon() noexcept {
        horizonStart_ = 1;
        horizonEnd_   = 0;
        topoId_       = INVALID_U32;
        horizonSeal_  = 0u;
        ++regimeToken_;
    }

    inline void invalidate_history() noexcept {
        st_       = &root_;
        cursor_   = 0u;
        depth_    = 0u;
        timeMs_   = -1;
        stepEpoch_ = INVALID_U32;
        regimeId_ = 0u;
        invalidate_horizon();
        prow(PoseT::PrevKf).clear();
        rrow(RegimeT::CachedVarying).for_each_active([this](u32 s) {
            cache_.slotDynKey[s] = 0ULL;
        });
        dynKey_ = 0ULL;
        pose_.clear_eval_visibility();
        prow(PoseT::WarmDirty).clear();
        hasWarm_ = false;
    }

    inline void begin_batch() noexcept { ++batchDepth_; }
    inline void end_batch() noexcept {
        if (batchDepth_ == 0u) return;
        if (--batchDepth_ == 0u) {
            if (regime_->zDirty) {
                bake_z_buckets(*scene_, *regime_);
            }
            if (batchDirty_) {
                batchDirty_ = false;
                bake_caches(*scene_, *regime_);
            }
        }
    }

    inline void touch() noexcept {
        regime_->dirty = true;
        st_            = &root_;
        dynKey_        = 0ULL;
        prow(PoseT::PrevKf).clear();
        regimeId_      = 0u;
        invalidate_horizon();
        scene_->bump_topo();
        sceneEpoch_    = scene_->epoch;
        if (batchDepth_ != 0u) {
            batchDirty_ = true;
            return;
        }
        bake_caches(*scene_, *regime_);
    }

    // ------------------------------------------------------------------------
    // Style Override Environment
    // ------------------------------------------------------------------------
    inline void clear_style_segments() noexcept {
        scene_->clear_styles();
        cache_.style.clear();
        regime_->dirty = true;
        invalidate_horizon();
        sceneEpoch_ = scene_->epoch;
    }

    inline void add_style_segment(
        TimePoint startMs,
        TimePoint endMs,
        const TextBlock* inTargets,
        u16 typesMask,
        Key zobrist,
        const stockcut::Mask<u64[TextBlock::kRegBlocks]>* inImportantReg = nullptr,
        const u64* inBitMask = nullptr,
        const u64* inImportantBits = nullptr
    ) noexcept {
        scene_->add_style(startMs, endMs, inTargets, typesMask, zobrist, inImportantReg, inBitMask, inImportantBits);
        regime_->dirty = true;
        invalidate_horizon();
        sceneEpoch_ = scene_->epoch;
    }

    [[nodiscard]] inline u32 find_style_segment(TimePoint nowMs) const noexcept {
        return scene_->find_style(nowMs);
    }

    inline void sync_slot_resolved_style(u32 s) noexcept {
        sync_slot_style(*scene_, cache_.style, s, cache_.blocks[s], cache_.resId[s], cache_.opacity[s]);
        if (cache_.style.activeSegmentIndex == INVALID_U32) {
            regime_->slots[s].resolvedResource = cache_.resId[s];
            regime_->slots[s].resolvedOpacity  = cache_.opacity[s];
        }
    }

    inline void sync_active_slot_blocks() noexcept {
        cache_.rootBlock.overwrite_from(
            scene_->rootBlock, cache_.style.targets[static_cast<u32>(MediaType::Root)]);
        populated_slots().for_each_active([this](u32 s) noexcept {
            sync_slot_resolved_style(s);
        });
    }

    [[gnu::noinline]] bool apply_style_segment(u32 foundIdx) noexcept {
        if (foundIdx == cache_.style.activeSegmentIndex) return false;
        cache_.style.activeSegmentIndex = foundIdx;
        if (foundIdx != INVALID_U32) {
            const Style& seg              = scene_->styles[foundIdx];
            cache_.style.currentStartMs    = seg.startMs;
            cache_.style.currentEndMs      = seg.endMs;
            cache_.style.styleZobristToken = seg.segmentZobristKey;
            cache_.style.activeTypesMask   = seg.activeTypesMask;
            cache_.style.targets           = seg.targets;
            cache_.style.importantReg      = seg.importantReg;
            cache_.style.bitMask           = seg.bitMask;
            cache_.style.importantBits     = seg.importantBits;
            if (!cache_.style.targets[static_cast<u32>(MediaType::Root)].has_any_prop()) {
                cache_.style.targets[static_cast<u32>(MediaType::Root)] =
                    cache_.style.targets[static_cast<u32>(MediaType::Background)];
            }
            for (u32 i = 0u; i < MEDIA_TYPE_NB; ++i) {
                const TextBlock& tb = cache_.style.targets[i];
                cache_.style.opacityMul[i] = tb.has_prop(text_reg::OPACITY)
                    ? tb.template get_value<float, text_reg::OPACITY>()
                    : 1.0f;
            }
        } else {
            cache_.style.clear();
        }
        sync_active_slot_blocks();
        pose_.clear_eval_visibility();
        return true;
    }

    inline bool update_style_environment(TimePoint nowMs) noexcept {
        return apply_style_segment(find_style_segment(nowMs));
    }
    [[nodiscard]] inline const Style::Env& active_style_env() const noexcept {
        return cache_.style;
    }

    // ------------------------------------------------------------------------
    // Blocks, Surfaces, CSS Planes & Media Views
    // ------------------------------------------------------------------------
    [[nodiscard]] inline TextBlock&       base_slot_block(u32 slot) noexcept       { assert(slot < capacity_slots()); return scene_->blocks[slot]; }
    [[nodiscard]] inline const TextBlock& base_slot_block(u32 slot) const noexcept { assert(slot < capacity_slots()); return scene_->blocks[slot]; }
    [[nodiscard]] inline TextBlock&       slot_block(u32 slot) noexcept            { assert(slot < capacity_slots()); return cache_.blocks[slot]; }
    [[nodiscard]] inline const TextBlock& slot_block(u32 slot) const noexcept      { assert(slot < capacity_slots()); return cache_.blocks[slot]; }
    [[nodiscard]] inline const TextBlock& slot_text_block(u32 slot) const noexcept { return cache_.blocks[clamp_slot(slot)]; }
    [[nodiscard]] inline const TextBlock* slot_blocks_arena() const noexcept       { return cache_.blocks.data(); }
    [[nodiscard]] inline const TextBlock* text_params_arena() const noexcept       { return cache_.blocks.data(); }

    template <MediaType Type>
    [[nodiscard]] [[gnu::always_inline]] inline Media<Type>& slot_media(u32 slot) noexcept {
        assert(slot < capacity_slots());
        return reinterpret_cast<Media<Type>&>(cache_.blocks[slot]);
    }
    template <MediaType Type>
    [[nodiscard]] [[gnu::always_inline]] inline const Media<Type>& slot_media(u32 slot) const noexcept {
        assert(slot < capacity_slots());
        return reinterpret_cast<const Media<Type>&>(cache_.blocks[slot]);
    }
    template <MediaType Type>
    [[nodiscard]] [[gnu::always_inline]] inline Media<Type>& base_slot_media(u32 slot) noexcept {
        assert(slot < capacity_slots());
        return reinterpret_cast<Media<Type>&>(scene_->blocks[slot]);
    }
    template <MediaType Type>
    [[nodiscard]] [[gnu::always_inline]] inline const Media<Type>& base_slot_media(u32 slot) const noexcept {
        assert(slot < capacity_slots());
        return reinterpret_cast<const Media<Type>&>(scene_->blocks[slot]);
    }

    [[nodiscard]] inline TextBlock&       base_root_block() noexcept       { return scene_->rootBlock; }
    [[nodiscard]] inline const TextBlock& base_root_block() const noexcept { return scene_->rootBlock; }
    [[nodiscard]] inline TextBlock&       root_block() noexcept            { return cache_.rootBlock; }
    [[nodiscard]] inline const TextBlock& root_block() const noexcept      { return cache_.rootBlock; }
    [[nodiscard]] inline u32 active_root_color_packed() const noexcept {
        return cache_.rootBlock.template get_value<u32, reg::COLOR>();
    }
    [[nodiscard]] inline ColorRGBA active_root_color() const noexcept {
        return ColorRGBA::from_packed(active_root_color_packed());
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_surface(u32 slot) const noexcept {
        return scene_->surfaces.has(clamp_slot(slot));
    }
    [[nodiscard]] [[gnu::always_inline]] inline const Surface* find_surface(u32 slot) const noexcept {
        const u32 s = clamp_slot(slot);
        if (srow(SceneT::SurfAnim).test_bit(s)) {
            if (const Surface* c = cache_.surfaces.find(s)) return c;
        }
        return scene_->surfaces.find(s);
    }
    [[nodiscard]] inline const Surface& slot_surface(u32 slot) const noexcept {
        static const Surface kDefaultEmptySurface = surf::make_default();
        if (const Surface* sf = find_surface(slot)) return *sf;
        return kDefaultEmptySurface;
    }
    [[nodiscard]] [[gnu::always_inline]] inline surf::Slab&       mask_slab() noexcept       { return scene_->slab; }
    [[nodiscard]] [[gnu::always_inline]] inline const surf::Slab& mask_slab() const noexcept { return scene_->slab; }
    [[nodiscard]] [[gnu::always_inline]] inline css::Planes<limits::Timeline::MAX_HIER_SLOTS>&       planes() noexcept       { return scene_->planes; }
    [[nodiscard]] [[gnu::always_inline]] inline const css::Planes<limits::Timeline::MAX_HIER_SLOTS>& planes() const noexcept { return scene_->planes; }
    [[nodiscard]] [[gnu::always_inline]] inline bool has_mask(u32 slot) const noexcept {
        const Surface* sf = find_surface(slot);
        return sf && sf->template get_value<bool, surf::bit::HAS_MASK, 1>() &&
               scene_->slab.valid_handle(sf->template get_value<u32, surf::reg::MASK_HANDLE>());
    }

    inline void clear_slot_surface(u32 slot) noexcept {
        const u32 s = clamp_slot(slot);
        scene_->surfaces.erase(s);
        scene_->clear_surf_tracks(s);
        cache_.surfaces.erase(s);
        regime_->slots[s].animPlanes &= static_cast<u8>(~Plane::Style);
    }

    inline void set_slot_surface(u32 slot, const Surface& s) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 slIdx = clamp_slot(slot);
        scene_->surfaces.ensure_slot(slIdx, surf::make_default(), 16u) = s;
        if (cache_.surfaces.has(slIdx)) cache_.surfaces.ensure_slot(slIdx, s, 8u) = s;
        scene_->bump_slot(slIdx);
        if (regime_->slots[slIdx].staticKey != 0ULL) {
            regime_->slots[slIdx].staticKey = compute_static_zobrist(*scene_, *regime_, cache_.blocks[slIdx], slIdx);
            bake_slot_occlusion(*scene_, *regime_, slIdx);
        }
    }

    inline void add_surface_track(
        u32 slot,
        const Keyframe<surf::TrackCodec>* frames,
        u32 count,
        const Surface& baseSurf,
        u32 defaultCurve = curve::CURVE_LINEAR,
        const stockcut::Mask<u64[Surface::kRegBlocks]>& forceMask = stockcut::Mask<u64[Surface::kRegBlocks]>(0ULL),
        bool resetChain = false
    ) noexcept {
        if (!frames || count == 0u) return;
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        if (resetChain || !scene_->surfaces.has(s)) {
            set_slot_surface(s, baseSurf);
        }
        if (resetChain) {
            scene_->clear_surf_tracks(s);
            cache_.surfaces.erase(s);
        }
        surf::TrackCodec baseM{};
        static_cast<Surface&>(baseM) = baseSurf;
        Track baked{};
        baked.template bake_from_keyframes<surf::TrackCodec>(
            scene_->kf, frames, count, baseM, defaultCurve, 0u, true, forceMask);
        if (!baked.has_any_anim()) {
            if (resetChain) srow(SceneT::SurfAnim).clear_bit(s);
            recompute_slot(s);
            touch();
            return;
        }
        scene_->push_track(s, baked, true);
        ensure_horner_capacity(scene_->trackUsed);
        srow(SceneT::SurfAnim).set_bit(s);
        scene_->bump_slot(s);
        rrow(RegimeT::PureBox).clear_bit(s);
        recompute_slot(s);
        touch();
    }

    inline void set_surface_keyframes(
        u32 slot,
        const Keyframe<surf::TrackCodec>* frames,
        u32 count,
        const Surface& baseSurf,
        u32 defaultCurve = curve::CURVE_LINEAR,
        const stockcut::Mask<u64[Surface::kRegBlocks]>& forceMask = stockcut::Mask<u64[Surface::kRegBlocks]>(0ULL)
    ) noexcept {
        add_surface_track(slot, frames, count, baseSurf, defaultCurve, forceMask, true);
    }

    [[gnu::always_inline]] inline void eval_surface_at(u32 slot, i32 relMs, TimePoint nowMs = 0) noexcept {
        if (__builtin_expect(!srow(SceneT::SurfAnim).test_bit(slot), 1)) return;
        const Surface* baseSurf = scene_->surfaces.find(slot);
        if (!baseSurf) return;
        const auto sp = scene_->spans[slot];
        if (sp.surf == 0u) return;
        Surface& dst       = cache_.surfaces.ensure_slot(slot, *baseSurf, 8u);
        const bool dyn     = srow(SceneT::DynCurve).test_bit(slot);
        const float bass   = (dyn && scene_->audio.totalSamples > 0u)
            ? scene_->audio.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0)
            : 0.0f;
        const float nowSec = static_cast<float>(nowMs) * 0.001f;
        const u32 surfBase = sp.off + sp.cnt;
        ensure_horner_capacity(surfBase + sp.surf);
        bool anyRamp = false;
        for (u32 i = 0u; i < sp.surf; ++i) {
            const u32 ti    = surfBase + i;
            const Track& tr = scene_->tracks[ti];
            if (!tr.has_frames()) continue;
            bool r = false;
            const bool ok = tr.eval_into(
                scene_->kf, relMs, dst,
                cache_.horner[ti], cache_.hornerKey[ti],
                scene_->stamp[slot], static_cast<u16>(ti),
                r, nullptr, bass, nowSec, &scene_->audio);
            anyRamp |= (ok & r);
        }
        const bool anyR = (dst.reg[surf::reg::RADIUS_TL] > 0.0f) || (dst.reg[surf::reg::RADIUS_TR] > 0.0f) ||
                          (dst.reg[surf::reg::RADIUS_BR] > 0.0f) || (dst.reg[surf::reg::RADIUS_BL] > 0.0f);
        dst.template set_value<surf::bit::HAS_RADIUS, 1>(anyR);
        const u32 bc = dst.template get_value<u32, surf::reg::BORDER_COLOR>();
        const u8  bs = dst.template get_value<u8, surf::bit::STROKE_LO, 2>();
        dst.template set_value<surf::bit::HAS_BORDER, 1>(
            dst.reg[surf::reg::BORDER_WIDTH] > 0.0f && bs != static_cast<u8>(surf::Stroke::None) && (bc >> 24) != 0u);
        const u32 sc = dst.template get_value<u32, surf::reg::SHADOW_COLOR>();
        dst.template set_value<surf::bit::HAS_SHADOW, 1>(
            (sc >> 24) != 0u &&
            (dst.reg[surf::reg::SHADOW_BLUR] > 0.0f || dst.reg[surf::reg::SHADOW_SPREAD] != 0.0f ||
             dst.reg[surf::reg::SHADOW_OFF_X] != 0.0f || dst.reg[surf::reg::SHADOW_OFF_Y] != 0.0f));
        if (anyRamp) prow(PoseT::Ramp).set_bit(slot);
    }

    // ------------------------------------------------------------------------
    // Item & Slot Lifecycle (Authoring -> Scene + Regime Patch)
    // ------------------------------------------------------------------------
    inline void put_item(u32 slot, const Item& item) noexcept {
        put_item_impl<false>(slot, item, nullptr);
    }
    inline void put_item(u32 slot, const Item& item, const TextBlock& initialBlock) noexcept {
        put_item_impl<true>(slot, item, &initialBlock);
    }

    inline void remove_item(u32 slot) noexcept {
        erase_slot(*scene_, *regime_, slot, batchDepth_);
        pose_.reset_slot(slot);
        cache_.slotDynKey[slot] = 0ULL;
        cache_.surfaces.erase(slot);
        cache_.blocks[slot]     = scene_->blocks[slot];
        touch();
    }

    [[nodiscard]] inline const Item&        item(u32 slot) const noexcept        { return scene_->items[slot]; }
    [[nodiscard]] inline const Rect<float>& static_aabb(u32 slot) const noexcept { return regime_->slots[slot].aabb; }

    inline void set_slot_top_level(u32 slot, u16 topLevel, bool isGroupChild) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        regime_->slots[s].topLevelIndex = topLevel;
        regime_->slots[s].isGroupChild  = isGroupChild ? 1u : 0u;
    }
    [[nodiscard]] inline u16  slot_top_level(u32 slot) const noexcept      { return regime_->slots[clamp_slot(slot)].topLevelIndex; }
    [[nodiscard]] inline bool slot_is_group_child(u32 slot) const noexcept { return regime_->slots[clamp_slot(slot)].isGroupChild != 0u; }
    inline void               set_top_level_count(u32 count) noexcept      { scene_->topCount = count; }
    [[nodiscard]] inline u32  get_top_level_count() const noexcept         { return scene_->topCount; }

    [[nodiscard]] inline i32 effective_order_key(u32 slot) const noexcept {
        return scene_->effective_order_key(clamp_slot(slot));
    }
    inline void set_slot_order_key(u32 slot, i32 orderKey) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s   = clamp_slot(slot);
        const bool inZ = rrow(RegimeT::Visual).test_bit(s);
        if (inZ) remove_z_slot(*scene_, *regime_, s, batchDepth_);
        scene_->orderKey[s] = orderKey;
        srow(SceneT::Order).set_bit(s);
        if (inZ) insert_z_slot(*scene_, *regime_, s, batchDepth_);
        regime_->shadowDirty = true;
        if (inZ) touch();
    }
    inline void set_non_occluder_mask(const Mask& m) noexcept {
        srow(SceneT::NonOcc) = m;
        regime_->shadowDirty = true;
    }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMaskView non_occluder_bb() const noexcept {
        return srow(SceneT::NonOcc);
    }

    // ------------------------------------------------------------------------
    // Warm-Path Atomic In-Place Mutations (< 100ns, Zero Rail Rebuild!)
    // ------------------------------------------------------------------------
    inline void mark_slot_dirty(u32 slot, u16 fieldBits = DirtyField::All) noexcept {
        assert(slot < capacity_slots());
        prow(PoseT::WarmDirty).set_bit(slot);
        hasWarm_ = true;
        prow(PoseT::Visible).clear_bit(slot);
        prow(PoseT::Init).clear_bit(slot);
        cache_.diff.mark_field(slot, fieldBits);
        if (st_ != &root_) {
            st_->dirtyBB.set_bit(slot);
            st_->stateFlags = (st_->stateFlags & ~STATE_FLAG_DIRTY_ZERO) | STATE_FLAG_HAS_DIRTY;
            if (fieldBits & DirtyField::Transform) st_->dirtyTransformBB.set_bit(slot);
            if (fieldBits & DirtyField::Opacity)   st_->dirtyOpacityBB.set_bit(slot);
            if (fieldBits & (DirtyField::Resource | DirtyField::TextLayout | DirtyField::Uniforms | DirtyField::Visibility))
                st_->dirtyContentBB.set_bit(slot);
        }
        scene_->bump_slot(slot);
        regime_->sceneEpoch = scene_->epoch;
        sceneEpoch_         = scene_->epoch;
        pose_.slotStamp[slot] = scene_->stamp[slot];
        invalidate_horizon();
    }

    inline void mutate_slot_reg_f32(u32 slot, u32 regIdx, float val) noexcept {
        assert(slot < capacity_slots());
        scene_->blocks[slot].set_value(regIdx, val);
        cache_.blocks[slot].set_value(regIdx, val);

        Item& it = scene_->items[slot];
        static constexpr MultiArray<float Item::*, 5> kRegFieldLut = {{
            &Item::baseX, &Item::baseY, &Item::baseW, &Item::baseH, &Item::rotateDeg
        }};
        static constexpr MultiArray<u16, 8> kRegDirtyLut = {{
            DirtyField::TransformAABB, DirtyField::TransformAABB,
            DirtyField::TransformAABB, DirtyField::TransformAABB,
            DirtyField::TransformRot,  DirtyField::All,
            DirtyField::Opacity,       DirtyField::All
        }};
        if (regIdx < 5u) it.*kRegFieldLut[regIdx] = val;
        const u16 dirtyField = kRegDirtyLut[(regIdx < 7u) ? regIdx : 7u];
        if (regIdx >= 4u) {
            rrow(RegimeT::PureBox).clear_bit(slot);
            scene_->bump_topo();
        }
        if (regIdx <= 3u) {
            const Rect<float> aabb{it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH};
            regime_->slots[slot].aabb = aabb;
            pose_.box[slot]           = Vec4f{aabb.x0, aabb.y0, aabb.x1, aabb.y1};
            if (it.type != MediaType::Audio && it.type != MediaType::None) {
                scene_->sync_spatial_block(slot);
                cache_.blocks[slot].reg[0] = aabb.x0;
                cache_.blocks[slot].reg[1] = aabb.y0;
                cache_.blocks[slot].reg[2] = aabb.x1;
                cache_.blocks[slot].reg[3] = aabb.y1;
            }
        }
        if (regIdx == reg::ROTATE_DEG) {
            pose_.xform[slot].x              = val;
            prow(PoseT::Rot).set_bit(slot, val != 0.0f);
            regime_->slots[slot].rotateFlags = static_cast<u16>(fast_fmod360(val));
        } else if (regIdx == reg::OPACITY) {
            sync_slot_resolved_style(slot);
            pose_.xform[slot].y = cache_.opacity[slot];
        }
        regime_->slots[slot].staticKey = compute_static_zobrist(*scene_, *regime_, cache_.blocks[slot], slot);
        bake_slot_occlusion(*scene_, *regime_, slot);
        mark_slot_dirty(slot, dirtyField);
    }

    inline void mutate_slot_reg_u32(u32 slot, u32 regIdx, u32 val) noexcept {
        assert(slot < capacity_slots());
        scene_->blocks[slot].set_value(regIdx, val);
        cache_.blocks[slot].set_value(regIdx, val);
        if (regIdx == reg::COLOR) {
            pose_.meta[slot].resourceId = val;
        }
        sync_slot_resolved_style(slot);
        regime_->slots[slot].staticKey = compute_static_zobrist(*scene_, *regime_, cache_.blocks[slot], slot);
        const u16 dirtyField = (regIdx == reg::COLOR || regIdx == reg::STROKE_COLOR) ? DirtyField::Resource : DirtyField::All;
        mark_slot_dirty(slot, dirtyField);
    }

    inline void mutate_slot_bit(u32 slot, u32 bitIdx, u32 val) noexcept {
        assert(slot < capacity_slots());
        scene_->blocks[slot].set_value(bitIdx, val != 0u);
        cache_.blocks[slot].set_value(bitIdx, val != 0u);
        if (bitIdx == bit::VISIBLE) {
            if (val == 0u) scene_->items[slot].flags |= static_cast<u8>(ITEM_FLAG_HIDDEN);
            else           scene_->items[slot].flags &= static_cast<u8>(~ITEM_FLAG_HIDDEN);
        }
        sync_slot_resolved_style(slot);
        regime_->slots[slot].staticKey = compute_static_zobrist(*scene_, *regime_, cache_.blocks[slot], slot);
        mark_slot_dirty(slot, DirtyField::All);
    }

    [[nodiscard]] inline float get_slot_reg_f32(u32 slot, u32 regIdx) const noexcept {
        assert(slot < capacity_slots());
        return cache_.blocks[slot].template get_value<float, 4>(regIdx);
    }
    [[nodiscard]] inline u32 get_slot_reg_u32(u32 slot, u32 regIdx) const noexcept {
        assert(slot < capacity_slots());
        return cache_.blocks[slot].template get_value<u32, 4>(regIdx);
    }
    [[nodiscard]] inline bool get_slot_bit(u32 slot, u32 bitIdx) const noexcept {
        assert(slot < capacity_slots());
        return cache_.blocks[slot].template get_value<bool, 1>(bitIdx);
    }
    [[nodiscard]] inline bool          has_warm_dirty(u32 slot) const noexcept { assert(slot < capacity_slots()); return prow(PoseT::WarmDirty).test_bit(slot); }
    [[nodiscard]] inline ConstMaskView warm_dirty_mask() const noexcept        { return prow(PoseT::WarmDirty); }
    [[nodiscard]] inline const SlotDiff<CAPACITY>& diff_accumulator() const noexcept { return cache_.diff; }
    [[nodiscard]] inline SlotDiff<CAPACITY>&       diff_accumulator() noexcept       { return cache_.diff; }

    // ------------------------------------------------------------------------
    // Control Tree, Lifecycle Hooks & Scene Arenas
    // ------------------------------------------------------------------------
    [[nodiscard]] inline CtrlNode&       ctrl(u32 slot) noexcept       { ensure_slot_capacity(slot + 1u); return scene_->ctrls[clamp_slot(slot)]; }
    [[nodiscard]] inline const CtrlNode& ctrl(u32 slot) const noexcept { return scene_->ctrls[clamp_slot(slot)]; }
    [[nodiscard]] inline CtrlNode&       root_ctrl() noexcept          { return scene_->rootCtrl; }
    [[nodiscard]] inline const CtrlNode& root_ctrl() const noexcept    { return scene_->rootCtrl; }

    inline void set_ctrl_type(u32 slot, u16 typeId) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        CtrlNode& n = scene_->ctrls[s];
        cn::set_type_id(n, typeId);
        u32 hks = 0u, deps = 0u;
        if (const CtrlDef* cd = CtrlReg::get().def(typeId)) {
            hks  = cd->hooks();
            deps = cd->deps();
            if (cd->kind() != Kind::None) cn::set_kind(n, cd->kind());
        }
        cn::set_hooks(n, hks);
        cn::set_deps(n, deps);
        srow(SceneT::Hooked).set_bit(s, hks != 0u);
        srow(SceneT::TimeHook).set_bit(s, (deps & DEP_TIME) != 0u);
        srow(SceneT::AudioHook).set_bit(s, (deps & DEP_AUDIO) != 0u);
        if (scene_->items[s].type != MediaType::None) {
            recompute_slot(s);
        }
        touch();
    }
    [[nodiscard]] inline u16 ctrl_type(u32 slot) const noexcept {
        return cn::type_id(scene_->ctrls[clamp_slot(slot)]);
    }

    inline void unlink_child(u32 childSlot) noexcept {
        scene_->unlink_child(childSlot);
    }

    inline void link_child(u32 parentSlot, u32 childSlot, void* addArg = nullptr) noexcept {
        ensure_slot_capacity(childSlot + 1u);
        if (parentSlot != ROOT_SLOT_SENTINEL) ensure_slot_capacity(parentSlot + 1u);
        const u32 c = clamp_slot(childSlot);
        if (const CtrlNode* par = scene_->link_child_node(parentSlot, c)) {
            if (parentSlot != ROOT_SLOT_SENTINEL && cn::has_hook(*par, HK_ADD)) {
                fire_hook(parentSlot, HK_ADD, static_cast<double>(timeMs_), addArg, c);
            }
        }
    }

    template <typename Fn>
    inline void for_each_child(u32 parentSlot, Fn&& fn) const noexcept {
        scene_->for_each_child(parentSlot, static_cast<Fn&&>(fn));
    }

    [[nodiscard]] [[gnu::always_inline]] inline Specs&                            specs() noexcept              { return scene_->specs; }
    [[nodiscard]] [[gnu::always_inline]] inline const Specs&                      specs() const noexcept        { return scene_->specs; }
    [[nodiscard]] [[gnu::always_inline]] inline unit::Arena&                      units() noexcept              { return scene_->units; }
    [[nodiscard]] [[gnu::always_inline]] inline const unit::Arena&                units() const noexcept        { return scene_->units; }
    [[nodiscard]] [[gnu::always_inline]] inline txt::FlowArena&                   flows() noexcept              { return scene_->flows; }
    [[nodiscard]] [[gnu::always_inline]] inline const txt::FlowArena&             flows() const noexcept        { return scene_->flows; }
    [[nodiscard]] [[gnu::always_inline]] inline txt::StepArena&                   steps() noexcept              { return scene_->steps; }
    [[nodiscard]] [[gnu::always_inline]] inline const txt::StepArena&             steps() const noexcept        { return scene_->steps; }
    [[nodiscard]] [[gnu::always_inline]] inline effect_catalog::FxArena&          fx_arena() noexcept           { return scene_->fx; }
    [[nodiscard]] [[gnu::always_inline]] inline const effect_catalog::FxArena&    fx_arena() const noexcept     { return scene_->fx; }
    [[nodiscard]] [[gnu::always_inline]] inline BassHitArena&                     bass_hits() noexcept          { return scene_->hits; }
    [[nodiscard]] [[gnu::always_inline]] inline const BassHitArena&               bass_hits() const noexcept    { return scene_->hits; }
    [[nodiscard]] [[gnu::always_inline]] inline AudioMap&                         music_script() noexcept       { return scene_->audio; }
    [[nodiscard]] [[gnu::always_inline]] inline const AudioMap&                   music_script() const noexcept { return scene_->audio; }
    [[nodiscard]] [[gnu::always_inline]] inline timeline::ScopeArena<Mask>&       scopes() noexcept             { return scene_->scopes; }
    [[nodiscard]] [[gnu::always_inline]] inline const timeline::ScopeArena<Mask>& scopes() const noexcept       { return scene_->scopes; }
    [[nodiscard]] [[gnu::always_inline]] inline path::PathArena&                  paths() noexcept              { return scene_->paths; }
    [[nodiscard]] [[gnu::always_inline]] inline const path::PathArena&            paths() const noexcept        { return scene_->paths; }

    inline bool solve_flow(u32 slot, double nowMs, float scaleX, float bass = 0.0f) noexcept {
        return scene_->flows.solve_flow(slot, nowMs, scaleX, slot_block(slot), scene_->units, scene_->specs, scene_->fx, bass);
    }
    inline bool eval_units_to_glyph_dyn(
        u32 slot, double nowMs, double startMs, double durMs, float bass,
        float itemX, float itemY, float itemW, float itemH
    ) noexcept {
        return scene_->flows.eval_units_to_glyph_dyn(
            slot, nowMs, startMs, durMs, bass, itemX, itemY, itemW, itemH, scene_->units, scene_->fx, &scene_->audio);
    }

    [[nodiscard]] inline effect_catalog::FxList effects(u32 slot) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        return effect_catalog::FxList{ &scene_->fx, &scene_->ctrls[s], static_cast<u16>(s) };
    }
    [[nodiscard]] inline effect_catalog::FxList stage_effects() noexcept {
        return effect_catalog::FxList{ &scene_->fx, &scene_->rootCtrl, INVALID_U16 };
    }

    inline bool fire_hook(u32 slot, Hook hk, double nowMs = 0.0, void* arg = nullptr, u32 sub = 0u) noexcept {
        const bool isRoot  = (slot == ROOT_SLOT_SENTINEL);
        const CtrlNode& n  = isRoot ? scene_->rootCtrl : scene_->ctrls[clamp_slot(slot)];
        if (!cn::has_hook(n, hk)) return false;
        HookCtx ctx{};
        ctx.pos   = this;
        ctx.fx    = &scene_->fx;
        ctx.specs = &scene_->specs;
        ctx.audio = &scene_->audio;
        ctx.blk   = isRoot ? static_cast<void*>(&cache_.rootBlock) : static_cast<void*>(&cache_.blocks[clamp_slot(slot)]);
        ctx.arg   = arg;
        ctx.t     = nowMs;
        ctx.lt    = isRoot ? nowMs : (nowMs - static_cast<double>(scene_->items[clamp_slot(slot)].startMs));
        ctx.bass  = (scene_->audio.totalSamples > 0u)
            ? scene_->audio.sample_level(nowMs >= 0.0 ? nowMs : 0.0)
            : 0.0f;
        ctx.slot  = slot;
        ctx.sub   = sub;
        ctx.bits  = 0u;
        CtrlReg::get().call(cn::type_id(n), hk, ctx);
        return (ctx.bits & 1u) == 0u;
    }

    inline void activate_hooks(u32 slot, u32 extraDepMask) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s   = clamp_slot(slot);
        CtrlNode& n   = scene_->ctrls[s];
        const u32 dep = cn::deps(n) | (extraDepMask & 0x3Fu);
        cn::set_deps(n, dep);
        srow(SceneT::Hooked).set_bit(s, true);
        if (dep & DEP_TIME)  srow(SceneT::TimeHook).set_bit(s, true);
        if (dep & DEP_AUDIO) srow(SceneT::AudioHook).set_bit(s, true);
        if (scene_->items[s].type != MediaType::None) {
            recompute_slot(s);
        }
        touch();
    }

    inline u32 emit_units(u32 slot) noexcept {
        const u32 s   = clamp_slot(slot);
        CtrlNode& n   = scene_->ctrls[s];
        auto& ua      = scene_->units;
        const Item& it = scene_->items[s];
        if (cn::has_hook(n, HK_EMIT)) {
            fire_hook(s, HK_EMIT, static_cast<double>(it.startMs), &ua);
            if (ua.has(s)) {
                cn::set_units(n, true);
                return ua.slot(s)->count;
            }
        }
        if (it.type == MediaType::Text) {
            const auto* fs = scene_->flows.get_slot(s);
            if (!ua.has_rules(s) && !(fs && fs->hasSpanUnits != 0u)) return 0u;
            const u32 cnt = scene_->flows.emit_units(s, ua, scene_->specs, scene_->fx, cn::type_id(n), this);
            if (cnt > 0u) cn::set_units(n, true);
            return cnt;
        }
        if (!ua.has_rules(s)) return 0u;
        const unit::Slot* sd0 = ua.slot(s);
        if (!sd0) return 0u;

        const u32 gx    = (sd0->split == 4u && sd0->gridX > 0u) ? sd0->gridX : 1u;
        const u32 gy    = (sd0->split == 4u && sd0->gridY > 0u) ? sd0->gridY : 1u;
        const u32 total = gx * gy;
        if (!ua.begin_emit(s, total)) return 0u;

        unit::Slot* sd          = ua.slot_mut(s);
        const unit::Rule* rules = (sd && sd->ruleCount > 0u) ? ua.rules(sd->ruleBegin) : nullptr;
        const u32 ruleCnt       = sd ? sd->ruleCount : 0u;
        const auto& engine      = vm::VM::get();
        const float bw          = max(1.0f, it.baseW);
        const float bh          = max(1.0f, it.baseH);
        const float invX        = 1.0f / static_cast<float>(gx);
        const float invY        = 1.0f / static_cast<float>(gy);
        const u8 ukind          = (it.type == MediaType::Video) ? 2u
                                : (it.type == MediaType::Path)  ? 3u : 1u;
        float maxSettle         = 0.0f;

        u32 idx = 0u;
        for (u32 ry = 0u; ry < gy; ++ry) {
            for (u32 rx = 0u; rx < gx; ++rx, ++idx) {
                const float u0   = static_cast<float>(rx) * invX;
                const float v0   = static_cast<float>(ry) * invY;
                const float u1   = static_cast<float>(rx + 1u) * invX;
                const float v1   = static_cast<float>(ry + 1u) * invY;
                const float cx   = (u0 + u1) * 0.5f * bw;
                const float cy   = (v0 + v1) * 0.5f * bh;
                const u32 sh     = murmur3_fmix32((s + 1u) * 73856093u ^ (idx + 1u) * 19349663u);
                const float seed = static_cast<float>(sh & 0x00FFFFFFu) * (1.0f / 16777216.0f);

                Unit u;
                un::init(u, ukind, static_cast<u16>(s));
                un::set_slice(u, static_cast<u16>(idx), static_cast<u16>(idx + 1u));
                un::set_uv(u, u0, v0, u1, v1);
                const float sMs = static_cast<float>(idx) * (sd ? sd->staggerMs : 0.0f);
                un::set_timing(u, sMs, sMs + (sd ? sd->durMs : 0.0f));

                for (u32 r = 0u; r < ruleCnt; ++r) {
                    const unit::Rule& rule = rules[r];
                    if (!engine.pred(rule.whenTape, idx, total, ry, cx, cy, seed)) continue;
                    if (rule.flags & 1u) {
                        const float rs = static_cast<float>(idx) * rule.staggerMs;
                        un::set_timing(u, rs, rs + rule.durMs);
                    }
                    if (rule.cpuTape != 0u)         un::set_tape(u, rule.cpuTape);
                    if (rule.gpuSchema != 0u)       un::set_schema(u, rule.gpuSchema);
                    if (rule.fxSlot != INVALID_U16) {
                        un::set_fx_head(u, rule.fxSlot);
                        un::set_fx_cnt(u, static_cast<u8>(min<u32>(255u, un::fx_cnt(u) + 1u)));
                    }
                    if (rule.blend != 0u)           un::set_blend(u, rule.blend);
                    if (rule.settleMs > 0.0f) {
                        const float endH = un::start_ms(u) + rule.settleMs;
                        if (endH > maxSettle) maxSettle = endH;
                    }
                }

                const unit::Meta meta{
                    static_cast<u16>(idx), static_cast<u16>(total),
                    static_cast<u16>(ry),  static_cast<u16>(rx), cx, cy
                };
                u32 localIdx = 0u;
                Unit* pushed = ua.push(s, u, meta, localIdx);
                if (pushed && cn::has_hook(n, HK_ADD)) {
                    fire_hook(s, HK_ADD, static_cast<double>(it.startMs), pushed, localIdx);
                }
            }
        }
        ua.finalize(s);
        if (const unit::Slot* fsd = ua.slot(s)) {
            bool allSettle = (fsd->bucketCount > 0u) && (maxSettle > 0.0f);
            const unit::Bucket* bks = ua.buckets(fsd->bucketBegin);
            for (u32 b = 0u; b < fsd->bucketCount && allSettle; ++b) {
                const vm::Tape* tp = engine.at(bks[b].tape);
                if (!tp || !(tp->flags & vm::tf::SETTLE) ||
                    (bks[b].fxSlot != INVALID_U16 && scene_->fx.has_sub(bks[b].fxSlot))) {
                    allSettle = false;
                }
            }
            ua.set_horizon(s, maxSettle, allSettle);
        }
        cn::set_units(n, true);
        return total;
    }

    inline void eval_ctrl_hook(u32 slot, TimePoint nowMs) noexcept {
        const u32 s       = clamp_slot(slot);
        const CtrlNode& n = scene_->ctrls[s];
        const Item& it    = scene_->items[s];
        auto& fxArena     = scene_->fx;
        const bool needFxKf  = __builtin_expect(fxArena.has_kf()  && cn::fx_cnt(n) > 0u, 0);
        const bool needFxSub = __builtin_expect(fxArena.has_sub() && cn::fx_cnt(n) > 0u, 0);
        float nowSec = 0.0f;
        float bass   = 0.0f;
        if (__builtin_expect(needFxKf || needFxSub, 0)) {
            nowSec = static_cast<float>(nowMs) * 0.001f;
            bass   = (scene_->audio.totalSamples > 0u)
                ? scene_->audio.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0)
                : 0.0f;
        }
        if (needFxKf) {
            const i32 localMs = static_cast<i32>(nowMs - it.startMs);
            bool anyFxRamping = false;
            fxArena.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
                if (fxArena.has_kf(fxSlot)) {
                    bool fxRamp = false;
                    fxArena.template eval_kf<false>(fxSlot, scene_->kf, localMs, &fxRamp, bass, nowSec, &scene_->audio);
                    anyFxRamping |= fxRamp;
                }
            });
            if (anyFxRamping) prow(PoseT::Ramp).set_bit(s);
        }
        if (needFxSub) {
            const float localSec = static_cast<float>(nowMs - it.startMs) * 0.001f;
            const float durSec   = static_cast<float>(max<TimePoint>(0, it.endMs - it.startMs)) * 0.001f;
            fxArena.for_each_in(n, [&](u32, u16 fxSlot, const Fx&) noexcept {
                if (fxArena.has_sub(fxSlot)) {
                    fxArena.eval_sub(fxSlot, localSec, durSec, nowSec, bass);
                }
            });
        }
        if (__builtin_expect(cn::has_hook(n, HK_GEOM), 0)) {
            Spec& spec = scene_->specs.mut(s);
            fire_hook(s, HK_GEOM, static_cast<double>(nowMs), &spec);
            cn::set_spec(scene_->ctrls[s], true);
        }
        if (cn::has_hook(n, HK_EVAL)) {
            TextBlock& ab = cache_.blocks[s];
            Vec4f& bx     = pose_.box[s];
            Vec4f& xf     = pose_.xform[s];
            EvalMeta& mt  = pose_.meta[s];
            ab.reg[0]                    = bx.x;
            ab.reg[1]                    = bx.y;
            ab.reg[2]                    = bx.z;
            ab.reg[3]                    = bx.w;
            ab.reg[text_reg::ROTATE_DEG] = xf.x;
            ab.reg[text_reg::OPACITY]    = xf.y;
            const TextBlock pre          = ab;
            fire_hook(s, HK_EVAL, static_cast<double>(nowMs));
            if (ab.reg[0] != pre.reg[0] || ab.reg[1] != pre.reg[1] ||
                ab.reg[2] != pre.reg[2] || ab.reg[3] != pre.reg[3]) {
                bx = Vec4f{ ab.reg[0], ab.reg[1], ab.reg[2], ab.reg[3] };
            }
            if (ab.reg[text_reg::ROTATE_DEG] != pre.reg[text_reg::ROTATE_DEG]) {
                xf.x = ab.reg[text_reg::ROTATE_DEG];
                prow(PoseT::Rot).set_bit(s, xf.x != 0.0f);
            }
            if (ab.reg[text_reg::OPACITY] != pre.reg[text_reg::OPACITY]) {
                xf.y = ab.reg[text_reg::OPACITY];
            }
            if (ab.reg[text_reg::COLOR] != pre.reg[text_reg::COLOR]) {
                mt.resourceId = ab.template get_value<u32, text_reg::COLOR>();
            }
            prow(PoseT::Visible).set_bit(s, xf.y > OPACITY_EPSILON);
        }
        auto& ua = scene_->units;
        if (__builtin_expect(it.type != MediaType::Text && ua.has(s), 0)) {
            const unit::Slot* sd = ua.slot(s);
            if (sd && sd->bucketCount > 0u) {
                const float localMs = static_cast<float>(nowMs - it.startMs);
                float uBass = 0.0f;
                if (!(sd->flags & unit::sf::CAN_SETTLE) && scene_->audio.totalSamples > 0u) {
                    uBass = scene_->audio.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0);
                }
                const bool extLive = !(sd->flags & unit::sf::CAN_SETTLE) && (uBass != 0.0f || fxArena.has_sub() || fxArena.has_kf());
                if (!ua.can_skip_eval(s, localMs, extLive)) {
                    const float localSec        = localMs * 0.001f;
                    const float durSec          = static_cast<float>(max<TimePoint>(0, it.endMs - it.startMs)) * 0.001f;
                    const float uNowSec         = static_cast<float>(nowMs) * 0.001f;
                    const Vec4f& bx             = pose_.box[s];
                    const auto& engine          = vm::VM::get();
                    unit::Dyn* dynBase          = ua.dyn_mut(0u);
                    const unit::Bucket* buckets = ua.buckets(sd->bucketBegin);
                    for (u32 b = 0u; b < sd->bucketCount; ++b) {
                        const unit::Bucket& bk = buckets[b];
                        if (bk.tape == 0u || bk.count == 0u) continue;
                        const float* pPtr = nullptr;
                        u32 pCnt = 0u;
                        if (bk.fxSlot != INVALID_U16 && bk.fxSlot < fxArena.instanceCount) {
                            const Fx& fx = fxArena.item(bk.fxSlot);
                            pCnt = fx.floats();
                            pPtr = (pCnt > 0u) ? fxArena.reg_ptr(fx.roff()) : nullptr;
                        }
                        engine.exec_bucket(
                            bk.tape, ua, sd->begin, bk,
                            localSec, durSec, uNowSec, uBass,
                            bx.x, bx.y, bx.z - bx.x, bx.w - bx.y,
                            pPtr, pCnt, dynBase, &scene_->audio);
                    }
                    ua.commit_eval(s, localMs);
                }
            }
        }
        if (__builtin_expect(cn::has_hook(n, HK_SAMPLE), 0)) {
            Spec& spec = scene_->specs.mut(s);
            fire_hook(s, HK_SAMPLE, static_cast<double>(nowMs), &spec);
            cn::set_spec(scene_->ctrls[s], true);
        }
        if (__builtin_expect(cn::has_hook(n, HK_RENDER), 0)) {
            Spec& spec = scene_->specs.mut(s);
            fire_hook(s, HK_RENDER, static_cast<double>(nowMs), &spec);
            cn::set_spec(scene_->ctrls[s], true);
        }
    }

    // ------------------------------------------------------------------------
    // Bass Reactivity & Color Resolvers
    // ------------------------------------------------------------------------
    inline void set_bass_params(u32 slot, float hop, u32 colorCount, u32 isBassActive) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->bass[s].hop          = (hop > 0.0f) ? hop : DEFAULT_BASS_HOP_F32;
        scene_->bass[s].colorCount   = (colorCount <= MAX_BASS_COLORS) ? colorCount : MAX_BASS_COLORS;
        scene_->bass[s].isBassActive = isBassActive;
        srow(SceneT::Bass).set_bit(s, (isBassActive != 0u) && (scene_->bass[s].colorCount != 0u));
        regime_->hasBass = srow(SceneT::Bass).any();
        recompute_slot(s);
        touch();
    }
    inline void set_bass_color(u32 slot, u32 colorIdx, u32 bgRgba, u32 textRgba) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        const u32 c = colorIdx & (MAX_BASS_COLORS - 1u);
        scene_->bass[s].colorsBg[c]   = bgRgba;
        scene_->bass[s].colorsText[c] = textRgba;
        touch();
    }
    inline void set_bass_hit_data(u32 slot, const u16* hits, u32 count) noexcept {
        if (!hits) return;
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        const u32 n = (count <= MAX_BASS_HITS) ? count : MAX_BASS_HITS;
        scene_->bass[s].hitCount  = n;
        scene_->bass[s].hitOffset = scene_->hits.append(hits, n);
        touch();
    }
    [[nodiscard]] inline bool           is_bass_active(u32 slot) const noexcept  { return scene_->bass[clamp_slot(slot)].isBassActive != 0u; }
    [[nodiscard]] inline const BassCfg& get_bass_params(u32 slot) const noexcept { return scene_->bass[clamp_slot(slot)]; }

    [[nodiscard]] inline u32 resolve_bass_hit_index(u32 slot, TimePoint nowMs) const noexcept {
        return scene_->resolve_bass_hit_index(slot, nowMs);
    }

    [[nodiscard]] inline u32 resolve_bass_bg_color(u32 slot, TimePoint nowMs) const noexcept {
        const u32 s       = clamp_slot(slot);
        const BassCfg& bp = scene_->bass[s];
        if (!bp.isBassActive || bp.colorCount == 0u) return cache_.resId[s];
        return bp.colorsBg[resolve_bass_hit_index(s, nowMs)];
    }
    [[nodiscard]] inline u32 resolve_bass_text_color(u32 slot, TimePoint nowMs) const noexcept {
        const u32 s       = clamp_slot(slot);
        const BassCfg& bp = scene_->bass[s];
        if (!bp.isBassActive || bp.colorCount == 0u)
            return cache_.blocks[s].template get_value<u32, text_reg::COLOR>();
        return bp.colorsText[resolve_bass_hit_index(s, nowMs)];
    }

    [[nodiscard]] inline SlotIdx eval_active_bg_from_bb(const Mask& activeBB) const noexcept {
        return eval_active_bg(*scene_, *regime_, activeBB);
    }
    [[nodiscard]] inline u32 active_background_slot(TimePoint nowMs) const noexcept {
        if (st_ != &root_ && nowMs == timeMs_)
            return static_cast<u32>(regime_->entry(regimeId_).activeBgSlot);
        Mask bgActive;
        by_type_bb<MediaType::Background>().for_each_active([this, nowMs, &bgActive](u32 s) {
            const Item& it = scene_->items[s];
            const bool inRange = (nowMs >= it.startMs) & (nowMs < it.endMs);
            bgActive.set_bit(s, inRange);
        });
        return static_cast<u32>(eval_active_bg_from_bb(bgActive));
    }

    [[nodiscard]] inline ColorRGBA resolve_slot_color(u32 slot, TimePoint nowMs) const noexcept {
        const u32 s = clamp_slot(slot);
        if (__builtin_expect(regime_->hasBass, 0)) {
            const BassCfg& bp = scene_->bass[s];
            if (bp.isBassActive && bp.colorCount) {
                const u32 packed = (scene_->items[s].type == MediaType::Background)
                    ? bp.colorsBg[resolve_bass_hit_index(s, nowMs)]
                    : bp.colorsText[resolve_bass_hit_index(s, nowMs)];
                return ColorRGBA::from_packed(packed);
            }
        }
        return ColorRGBA::from_packed(cache_.blocks[s].template get_value<u32, text_reg::COLOR>());
    }
    [[nodiscard]] inline u32 resolve_text_color(u32 slot, TimePoint nowMs) const noexcept {
        const u32 s = clamp_slot(slot);
        if (__builtin_expect(regime_->hasBass, 0)) {
            const BassCfg& bp = scene_->bass[s];
            if (bp.isBassActive && bp.colorCount)
                return bp.colorsText[resolve_bass_hit_index(s, nowMs)];
        }
        return cache_.blocks[s].template get_value<u32, text_reg::COLOR>();
    }
    [[gnu::noinline]] u32 resolve_text_color_or_res(u32 slot, TimePoint nowMs) const noexcept {
        const u32 s       = clamp_slot(slot);
        const u32 typeIdx = static_cast<u32>(scene_->items[s].type);
        if (cache_.style.targets[typeIdx].has_prop(text_reg::COLOR) || scene_->items[s].resourceId != 0u)
            return cache_.resId[s];
        return resolve_text_color(s, nowMs);
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_text_bg_color(u32 slot) const noexcept {
        return cache_.blocks[clamp_slot(slot)].template get_value<u32, text_reg::BG_COLOR>();
    }
    [[nodiscard]] inline u32 text_bg_rgba(u32 slot) const noexcept {
        const u32 s     = clamp_slot(slot);
        const u32 rawBg = resolve_text_bg_color(s);
        if ((rawBg >> 24) == 0u) return 0u;
        ColorRGBA bg = ColorRGBA::from_packed(rawBg);
        bg.a *= pose_.xform[s].y;
        return bg.to_packed();
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_path_fill_color(u32 slot, TimePoint) const noexcept {
        return cache_.blocks[clamp_slot(slot)].template get_value<u32, path_reg::EFFECTIVE_FILL_COL>();
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 resolve_path_stroke_color(u32 slot, TimePoint) const noexcept {
        return cache_.blocks[clamp_slot(slot)].template get_value<u32, path_reg::EFFECTIVE_STROKE_C>();
    }
    [[nodiscard]] [[gnu::always_inline]] inline float resolve_path_stroke_width(u32 slot, TimePoint) const noexcept {
        return cache_.blocks[clamp_slot(slot)].template get_value<float, path_reg::EFFECTIVE_STROKE_W>();
    }

    inline void set_slot_text_block(u32 slot, const TextBlock& b) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s             = clamp_slot(slot);
        const float prevOpacity = scene_->blocks[s].reg[text_reg::OPACITY];
        TextBlock normalized    = b;
        if (!normalized.template get_value<bool>(0) && normalized.reg[text_reg::OPACITY] == 0.0f) {
            normalized.reg[text_reg::OPACITY] = (prevOpacity > 0.0f) ? prevOpacity : 1.0f;
        }
        if (normalized.reg[text_reg::LINE_HEIGHT] <= 0.0f) {
            normalized.reg[text_reg::LINE_HEIGHT] = static_cast<float>(DEFAULT_LINE_HEIGHT);
        }
        const MediaType t = scene_->items[s].type;
        if (t == MediaType::Text && normalized.template get_value<u32, text_reg::COLOR>() == 0u) {
            normalized.template set_value<text_reg::COLOR>(RGBA_OPAQUE_WHITE);
        } else if (t == MediaType::Path) {
            if (!normalized.template get_value<bool>(path_bit::HAS_FILL)) {
                normalized.template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
            }
            if (!normalized.template get_value<bool>(path_bit::HAS_STROKE)) {
                normalized.template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                normalized.template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
            }
        }
        scene_->blocks[s] = normalized;
        scene_->sync_spatial_block(s);
        cache_.blocks[s]  = scene_->blocks[s];
        scene_->bump_slot(s);
        recompute_slot(s);
        touch();
    }

    // ------------------------------------------------------------------------
    // Unified Contiguous Track & Keyframe API (0 Linked Lists!)
    // ------------------------------------------------------------------------
    [[nodiscard]] inline const Track&   get_track(u32 slot) const noexcept       { return scene_->primary_track(clamp_slot(slot)); }
    [[nodiscard]] inline const KfArena& keyframe_arena() const noexcept          { return scene_->kf; }
    [[nodiscard]] inline KfArena&       keyframe_arena_mut() noexcept            { return scene_->kf; }
    [[nodiscard]] inline i32            keyframe_offset_ms(u32 slot, u32 kfIdx) const noexcept {
        return scene_->primary_track(clamp_slot(slot)).offset_ms(scene_->kf, kfIdx);
    }

    template <typename Fn>
    inline void for_each_slot_track(u32 slot, Fn&& fn) const noexcept {
        scene_->for_each_slot_track(clamp_slot(slot), static_cast<Fn&&>(fn));
    }

    inline void clear_slot_tracks(u32 slot) noexcept {
        scene_->clear_slot_tracks(clamp_slot(slot));
    }

    inline void set_slot_spatial_decomp(u32 slot, const SpatialFrame& baseSf) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->spatials.ensure_slot(s, SpatialFrame{}, 16u) = baseSf;
        srow(SceneT::Decomp).set_bit(s);
        rrow(RegimeT::PureBox).clear_bit(s);
        scene_->bump_slot(s);
    }

    template <typename M>
    inline void add_slot_track(
        u32 slot,
        const Keyframe<M>* inKfs,
        u32 count,
        const M& baseState,
        u32 defaultCurve = curve::CURVE_LINEAR,
        bool isSpatialDecomp = false,
        bool forceSpatialFlag = false,
        stockcut::Mask<u64[M::kRegBlocks]> forceAnimMask = stockcut::Mask<u64[M::kRegBlocks]>{}
    ) noexcept {
        if (!inKfs || count == 0u) return;
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        Track baked{};
        baked.template bake_from_keyframes<M>(
            scene_->kf, inKfs, count, baseState, defaultCurve, 0u, forceSpatialFlag, forceAnimMask);
        if (isSpatialDecomp) {
            baked.meta |= static_cast<u8>(TRACK_FLAG_SPATIAL_DECOMP | TRACK_FLAG_HAS_SPATIAL);
        }
        if (!baked.has_frames() || (!baked.has_any_anim() && !baked.has_dynamic_curve())) return;
        scene_->push_track(s, baked, false);
        ensure_horner_capacity(scene_->trackUsed);
        scene_->bump_slot(s);
        prow(PoseT::Visible).clear_bit(s);
        prow(PoseT::Init).clear_bit(s);
    }

    inline void finalize_slot_tracks(
        u32 slot,
        const prop::Bits* kfMask = nullptr,
        u32 contentMask = 0u
    ) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        if (kfMask) scene_->kfProps[s] = *kfMask;
        if (contentMask != 0u || scene_->spans[s].cnt != 0u) {
            scene_->ensure_primary_track(s).contentMask = contentMask;
            ensure_horner_capacity(scene_->trackUsed);
        }
        cache_.blocks[s] = scene_->blocks[s];
        scene_->bump_slot(s);
        prow(PoseT::Visible).clear_bit(s);
        prow(PoseT::Init).clear_bit(s);
        recompute_slot(s);
        touch();
    }

    [[nodiscard]] inline bool has_animated_text_shape(u32 slot) const noexcept {
        bool found = false;
        scene_->for_each_slot_track(clamp_slot(slot), [&](const Track& tk) noexcept {
            if (!tk.is_spatial_decomp() && (tk.animRegMaskLo & text_reg::kShapeRegMask) != 0u)
                found = true;
        });
        return found;
    }

    template <typename M>
    inline void set_keyframes(
        u32 slot,
        const Keyframe<M>* inKfs,
        u32 count,
        const M& baseState,
        u32 defaultCurve = curve::CURVE_LINEAR,
        u32 contentMask = 0u,
        u64 kfPropsWord0 = 0ULL,
        bool forceSpatialFlag = false,
        stockcut::Mask<u64[M::kRegBlocks]> forceAnimMask = stockcut::Mask<u64[M::kRegBlocks]>{}
    ) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        const u32 prevContentMask = (contentMask != 0u) ? contentMask : scene_->primary_track(s).contentMask;
        scene_->clear_slot_tracks(s);
        Track baked{};
        baked.template bake_from_keyframes<M>(
            scene_->kf, inKfs, count, baseState, defaultCurve, prevContentMask, forceSpatialFlag, forceAnimMask);
        if (baked.has_frames() || prevContentMask != 0u) {
            scene_->push_track(s, baked, false);
            ensure_horner_capacity(scene_->trackUsed);
        }
        if (kfPropsWord0 != 0ULL) {
            scene_->kfProps[s].clear();
            scene_->kfProps[s].words[0] = kfPropsWord0;
        }
        cache_.blocks[s] = scene_->blocks[s];
        scene_->bump_slot(s);
        prow(PoseT::Visible).clear_bit(s);
        prow(PoseT::Init).clear_bit(s);
        recompute_slot(s);
        touch();
    }

    inline void set_keyframe(
        u32 slot, u32 kfIdx, i32 offsetMs, float opacity,
        float x, float y, float w, float h, float rotateDeg, float scale
    ) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        stage_slot_keyframe(*scene_, s, kfIdx, offsetMs, opacity, x, y, w, h, rotateDeg, scale);
        ensure_horner_capacity(scene_->trackUsed);
        prow(PoseT::Visible).clear_bit(s);
        prow(PoseT::Init).clear_bit(s);
        recompute_slot(s);
        touch();
    }

    inline void set_track_info(u32 slot, u32 count, u32 defaultCurve, u32 contentMask = 0u, u32 hasSpatial = 1u, u64 kfProps = 0ULL) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        if (count == 0u && contentMask == 0u && scene_->spans[s].cnt == 0u) {
            if (kfProps != 0ULL) scene_->kfProps[s].words[0] |= kfProps;
            recompute_slot(s);
            touch();
            return;
        }
        patch_track_info(*scene_, s, count, defaultCurve, contentMask, hasSpatial, kfProps);
        ensure_horner_capacity(scene_->trackUsed);
        prow(PoseT::Visible).clear_bit(s);
        prow(PoseT::Init).clear_bit(s);
        recompute_slot(s);
        touch();
    }

    inline bool eval_slot_track(
        u32 slot,
        i32 relMs,
        TextBlock& outBlock,
        bool& outRamping,
        TimePoint* outPlateauRelEndMs = nullptr,
        TimePoint nowMs = 0
    ) const noexcept {
        const u32 s         = clamp_slot(slot);
        const auto sp       = scene_->spans[s];
        const bool hasDecomp = srow(SceneT::Decomp).test_bit(s);
        if (sp.cnt == 0u && !hasDecomp) return false;

        const bool hasDyn  = srow(SceneT::DynCurve).test_bit(s);
        const float bass   = (hasDyn && scene_->audio.totalSamples > 0u)
            ? scene_->audio.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0)
            : 0.0f;
        const float nowSec = static_cast<float>(nowMs) * 0.001f;
        ensure_horner_capacity(sp.off + sp.cnt);

        if (__builtin_expect(sp.cnt == 1u && !hasDecomp, 1)) {
            return scene_->tracks[sp.off].eval_into(
                scene_->kf, relMs, outBlock,
                cache_.horner[sp.off], cache_.hornerKey[sp.off],
                scene_->stamp[s], static_cast<u16>(sp.off),
                outRamping, outPlateauRelEndMs,
                bass, nowSec, &scene_->audio);
        }

        SpatialFrame sf{};
        if (hasDecomp) {
            if (const SpatialFrame* bsf = scene_->spatials.find(s)) sf = *bsf;
        }
        bool anyEvaluated = false;
        bool anyRamp      = false;
        for (u32 i = 0u; i < sp.cnt; ++i) {
            const u32 ti    = sp.off + i;
            const Track& tr = scene_->tracks[ti];
            if (!tr.has_frames()) continue;
            bool r = false;
            const bool ok = tr.is_spatial_decomp()
                ? tr.eval_into(
                      scene_->kf, relMs, sf,
                      cache_.horner[ti], cache_.hornerKey[ti],
                      scene_->stamp[s], static_cast<u16>(ti),
                      r, nullptr, bass, nowSec, &scene_->audio)
                : tr.eval_into(
                      scene_->kf, relMs, outBlock,
                      cache_.horner[ti], cache_.hornerKey[ti],
                      scene_->stamp[s], static_cast<u16>(ti),
                      r, nullptr, bass, nowSec, &scene_->audio);
            anyEvaluated |= ok;
            anyRamp      |= (ok & r);
        }
        if (hasDecomp) {
            compose_spatial_frame(sf, outBlock);
            anyEvaluated = true;
        }
        outRamping = anyRamp;
        return anyEvaluated;
    }

    inline bool eval_slot_tracks_direct(
        u32 slot,
        i32 relMs,
        TextBlock& outBlock,
        TimePoint nowMs = 0
    ) const noexcept {
        const u32 s          = clamp_slot(slot);
        const bool hasDyn    = srow(SceneT::DynCurve).test_bit(s);
        const bool hasDecomp = srow(SceneT::Decomp).test_bit(s);
        const float bass     = (hasDyn && scene_->audio.totalSamples > 0u)
            ? scene_->audio.sample_level(nowMs >= 0 ? static_cast<double>(nowMs) : 0.0)
            : 0.0f;
        const float nowSec = static_cast<float>(nowMs) * 0.001f;
        SpatialFrame sf{};
        if (hasDecomp) {
            if (const SpatialFrame* bsf = scene_->spatials.find(s)) sf = *bsf;
        }
        bool anyEval = false;
        scene_->for_each_slot_track(s, [&](const Track& tk) noexcept {
            if (tk.is_spatial_decomp()) {
                anyEval |= tk.eval_direct(scene_->kf, relMs, sf, nullptr, bass, nowSec, &scene_->audio);
            } else {
                anyEval |= tk.eval_direct(scene_->kf, relMs, outBlock, nullptr, bass, nowSec, &scene_->audio);
            }
        });
        if (hasDecomp) {
            compose_spatial_frame(sf, outBlock);
            anyEval = true;
        }
        return anyEval;
    }

    inline void set_slot_custom_origin(u32 slot, float ox, float oy) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->pivots.ensure_slot(s, typename SceneT::Pivot{{0.0f, 0.0f}}, 8u) = typename SceneT::Pivot{{ox, oy}};
        srow(SceneT::Origin).set_bit(s);
        prow(PoseT::Pivot).set_bit(s);
        rrow(RegimeT::PureBox).clear_bit(s);
        pose_.xform[s].z = ox;
        pose_.xform[s].w = oy;
        scene_->bump_slot(s);
        touch();
    }
    inline void clear_slot_custom_origin(u32 slot) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->pivots.erase(s);
        srow(SceneT::Origin).clear_bit(s);
        prow(PoseT::Pivot).clear_bit(s);
        pose_.xform[s].z = 0.0f;
        pose_.xform[s].w = 0.0f;
        scene_->bump_slot(s);
    }

    inline void update_slot_text_bounds(u32 slot, float realW, float realH) noexcept {
        if (realW <= 0.0f || realH <= 0.0f) return;
        const u32 s = clamp_slot(slot);
        Item& it    = scene_->items[s];
        if (it.type != MediaType::Text) return;

        const float anchorX           = cache_.blocks[s].template get_value<float, text_reg::ANCHOR_X>();
        const float anchorY           = cache_.blocks[s].template get_value<float, text_reg::ANCHOR_Y>();
        const float originX           = it.baseX + anchorX * it.baseW;
        const float originY           = it.baseY + anchorY * it.baseH;
        const bool hasExplicitWidth   = (it.flags & ITEM_FLAG_EXPLICIT_WIDTH) != 0u;
        const bool hasExplicitHeight  = (it.flags & ITEM_FLAG_EXPLICIT_HEIGHT) != 0u;
        const float effW              = hasExplicitWidth ? it.baseW : realW;
        const float effH              = hasExplicitHeight ? it.baseH : realH;
        const float newX0             = originX - anchorX * effW;
        const float newY0             = originY - anchorY * effH;
        constexpr float TEXT_BOUNDS_EPSILON_F32 = 0.05f;

        if (abs_val(effW - it.baseW) < TEXT_BOUNDS_EPSILON_F32 &&
            abs_val(effH - it.baseH) < TEXT_BOUNDS_EPSILON_F32 &&
            abs_val(newX0 - it.baseX) < TEXT_BOUNDS_EPSILON_F32 &&
            abs_val(newY0 - it.baseY) < TEXT_BOUNDS_EPSILON_F32) {
            return;
        }

        const float oldBaseW = it.baseW;
        const float oldBaseH = it.baseH;
        it.baseX = newX0;
        it.baseY = newY0;
        it.baseW = effW;
        it.baseH = effH;
        regime_->slots[s].aabb = {newX0, newY0, newX0 + effW, newY0 + effH};
        pose_.box[s]           = Vec4f{newX0, newY0, newX0 + effW, newY0 + effH};
        scene_->sync_spatial_block(s);
        cache_.blocks[s].reg[0] = newX0;
        cache_.blocks[s].reg[1] = newY0;
        cache_.blocks[s].reg[2] = newX0 + effW;
        cache_.blocks[s].reg[3] = newY0 + effH;
        cache_.blocks[s].reg[text_reg::ROTATE_DEG] = it.rotateDeg;

        if (srow(SceneT::Decomp).test_bit(s)) {
            if (SpatialFrame* bsf = scene_->spatials.find(s)) {
                if (!hasExplicitWidth && !scene_->kfProps[s].test_bit(prop::PROP_WIDTH)) {
                    bsf->reg[2] = effW;
                    if (!scene_->kfProps[s].test_bit(prop::PROP_LEFT)) bsf->reg[0] = newX0;
                }
                if (!hasExplicitHeight && !scene_->kfProps[s].test_bit(prop::PROP_HEIGHT)) {
                    bsf->reg[3] = effH;
                    if (!scene_->kfProps[s].test_bit(prop::PROP_TOP)) bsf->reg[1] = newY0;
                }
            }
        }

        scene_->for_each_slot_track_mut(s, [&](Track& tr) noexcept {
            if (tr.is_spatial_decomp() || tr.lerpOff == INVALID_U32 || !scene_->kf.buffer) return;
            const u8* addrs = tr.lerp_addrs_ptr(scene_->kf);
            i32 cX0 = -1, cY0 = -1, cX1 = -1, cY1 = -1;
            for (u32 c = 0u; c < tr.lerpCh; ++c) {
                if (addrs[c] == 0u)      cX0 = static_cast<i32>(c);
                else if (addrs[c] == 1u) cY0 = static_cast<i32>(c);
                else if (addrs[c] == 2u) cX1 = static_cast<i32>(c);
                else if (addrs[c] == 3u) cY1 = static_cast<i32>(c);
            }
            if (cX1 >= 0 || cY1 >= 0) {
                const u32 stride = tr.lerp_stride();
                float* vals      = tr.lerp_vals_ptr_mut(scene_->kf);
                const u32 n2     = static_cast<u32>(tr.count) + 2u;
                for (u32 rowIdx = 0u; rowIdx < n2; ++rowIdx) {
                    float* row      = vals + static_cast<usize>(rowIdx) * stride;
                    const float rx0 = (cX0 >= 0) ? row[cX0] : newX0;
                    const float ry0 = (cY0 >= 0) ? row[cY0] : newY0;
                    if (cX1 >= 0) {
                        const float curW = row[cX1] - rx0;
                        if (curW <= 0.0f || abs_val(curW - oldBaseW) < TEXT_BOUNDS_EPSILON_F32)
                            row[cX1] = rx0 + effW;
                    }
                    if (cY1 >= 0) {
                        const float curH = row[cY1] - ry0;
                        if (curH <= 0.0f || abs_val(curH - oldBaseH) < TEXT_BOUNDS_EPSILON_F32)
                            row[cY1] = ry0 + effH;
                    }
                }
                prow(PoseT::Init).clear_bit(s);
                if (st_ == &root_ || !st_->activeBB.test_bit(s)) {
                    prow(PoseT::Visible).clear_bit(s);
                }
            }
        });

        regime_->slots[s].staticKey = compute_static_zobrist(*scene_, *regime_, cache_.blocks[s], s);
        bake_slot_occlusion(*scene_, *regime_, s);
        cache_.diff.mark_field(s, DirtyField::TransformAABB | DirtyField::TextLayout);
        if (st_ != &root_) {
            st_->dirtyBB.set_bit(s);
            st_->stateFlags = (st_->stateFlags & ~STATE_FLAG_DIRTY_ZERO) | STATE_FLAG_HAS_DIRTY;
            st_->dirtyTransformBB.set_bit(s);
            st_->dirtyContentBB.set_bit(s);
        }
        scene_->bump_slot(s);
        regime_->sceneEpoch = scene_->epoch;
        sceneEpoch_         = scene_->epoch;
        pose_.slotStamp[s]  = scene_->stamp[s];
        invalidate_horizon();
    }

    // ------------------------------------------------------------------------
    // Property Masks & Classification Queries
    // ------------------------------------------------------------------------
    inline void set_property_masks(u32 slot, const prop::Bits& defMask, const prop::Bits& kfMask) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->defProps[s] = defMask;
        scene_->kfProps[s]  = kfMask;
        recompute_slot(s);
        touch();
    }
    inline void set_property_masks(u32 slot, u64 defMask, u64 kfMask) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->defProps[s].clear();
        scene_->defProps[s].words[0] = defMask;
        scene_->kfProps[s].clear();
        scene_->kfProps[s].words[0] = kfMask;
        recompute_slot(s);
        touch();
    }
    inline void set_slot_important_masks(
        u32 slot,
        const prop::Bits& impProps,
        u32 impRegMask,
        u64 impBitMask = 0ULL
    ) noexcept {
        ensure_slot_capacity(slot + 1u);
        const u32 s = clamp_slot(slot);
        scene_->impProps[s] = impProps;
        scene_->impReg[s]   = impRegMask;
        scene_->impBits[s]  = impBitMask;
        sync_slot_resolved_style(s);
        touch();
    }

    [[nodiscard]] inline u64 defined_props(u32 slot) const noexcept {
        const u32 s = clamp_slot(slot);
        return scene_->defProps[s].any() ? scene_->defProps[s].words[0] : scene_->blocks[s].active.words[0];
    }
    [[nodiscard]] inline u64 defined_props_word(u32 slot, u32 wordIdx) const noexcept {
        const u32 s = clamp_slot(slot);
        if (scene_->defProps[s].any()) {
            return (wordIdx < prop::kPropWords) ? scene_->defProps[s].words[wordIdx] : 0ULL;
        }
        return (wordIdx < TextBlock::kRegBlocks) ? scene_->blocks[s].active.words[wordIdx] : 0ULL;
    }
    [[nodiscard]] inline const prop::Bits& defined_prop_mask(u32 slot) const noexcept   { return scene_->defProps[clamp_slot(slot)]; }
    [[nodiscard]] inline u64               keyframed_props(u32 slot) const noexcept     { return scene_->kfProps[clamp_slot(slot)].words[0]; }
    [[nodiscard]] inline u64               keyframed_props_word(u32 slot, u32 wordIdx) const noexcept {
        const u32 s = clamp_slot(slot);
        return (wordIdx < prop::kPropWords) ? scene_->kfProps[s].words[wordIdx] : 0ULL;
    }
    [[nodiscard]] inline const prop::Bits& keyframed_prop_mask(u32 slot) const noexcept { return scene_->kfProps[clamp_slot(slot)]; }
    [[nodiscard]] inline const prop::Bits& important_prop_mask(u32 slot) const noexcept { return scene_->impProps[clamp_slot(slot)]; }
    [[nodiscard]] inline u32               important_reg_mask(u32 slot) const noexcept  { return scene_->impReg[clamp_slot(slot)]; }
    [[nodiscard]] inline Key               static_zobrist_key(u32 slot) const noexcept  { return regime_->slots[clamp_slot(slot)].staticKey; }

    [[nodiscard]] inline bool is_property_defined(u32 slot, prop::Id prop) const noexcept {
        const u32 s = clamp_slot(slot);
        if (prop >= prop::STANDARD_PROP_COUNT) return false;
        if (scene_->defProps[s].any()) return scene_->defProps[s].test_bit(prop);
        return (prop < 64u) && scene_->blocks[s].active.test_bit(prop);
    }
    [[nodiscard]] inline bool is_property_keyframed(u32 slot, prop::Id prop) const noexcept {
        return (prop < prop::STANDARD_PROP_COUNT) && scene_->kfProps[clamp_slot(slot)].test_bit(prop);
    }
    [[nodiscard]] inline bool is_property_important(u32 slot, prop::Id prop) const noexcept {
        return (prop < prop::STANDARD_PROP_COUNT) && scene_->impProps[clamp_slot(slot)].test_bit(prop);
    }

    [[gnu::always_inline]] inline void ensure_z_shadows() const noexcept {
        if (__builtin_expect(regime_->zDirty, 0)) {
            bake_z_buckets(*scene_, *const_cast<RegimeT*>(regime_));
        }
        if (__builtin_expect(regime_->shadowDirty, 0)) {
            bake_z_shadows(*scene_, *const_cast<RegimeT*>(regime_));
        }
    }

    [[nodiscard]] inline u32  z_bucket_count() const noexcept              { return regime_->zBucketCount; }
    [[nodiscard]] inline i32  z_bucket_level(u32 index) const noexcept     { return index < regime_->zBucketCount ? regime_->zLevels[index] : 0; }
    [[nodiscard]] inline Mask z_bucket(u32 index) const noexcept           { return index < regime_->zBucketCount ? Mask(regime_->zBuckets[index]) : Mask{}; }
    [[nodiscard]] [[gnu::always_inline]] inline stockcut::Mask<const u64*> z_bucket_view(u32 index) const noexcept {
        return (index < regime_->zBucketCount) ? regime_->zBuckets[index] : stockcut::Mask<const u64*>{};
    }
    [[nodiscard]] inline Mask z_shadow_bb(u32 slot) const noexcept {
        ensure_z_shadows();
        return Mask(regime_->zPrefix[regime_->slots[clamp_slot(slot)].zLevel]);
    }
    [[nodiscard]] [[gnu::always_inline]] inline stockcut::Mask<const u64*> z_shadow_view(u32 slot) const noexcept {
        ensure_z_shadows();
        return regime_->zPrefix[regime_->slots[clamp_slot(slot)].zLevel];
    }
    [[nodiscard]] inline u32 z_rank_count() const noexcept        { ensure_z_shadows(); return regime_->zRankCount; }
    [[nodiscard]] inline u32 z_rank_to_slot(u32 rank) const noexcept { ensure_z_shadows(); return regime_->rankToSlot[clamp_slot(rank)]; }
    [[nodiscard]] inline u32 slot_to_z_rank(u32 slot) const noexcept { ensure_z_shadows(); return regime_->slotToRank[clamp_slot(slot)]; }
    [[nodiscard]] inline u32 base_bg_insert_rank() const noexcept { ensure_z_shadows(); return regime_->bgInsertRank; }

    [[nodiscard]] inline ConstMaskView      static_fullscreen_blockers_bb() const noexcept { return rrow(RegimeT::FullBlocker); }
    [[nodiscard]] inline ConstMaskView      static_offscreen_bb() const noexcept           { return rrow(RegimeT::StaticOff); }
    [[nodiscard]] inline ConstMaskView      static_occluded_slots_bb() const noexcept      { ensure_z_shadows(); return rrow(RegimeT::StaticOcc); }
    [[nodiscard]] inline Bitboard           static_tile_footprint(u32 slot) const noexcept { assert(slot < capacity_slots()); return regime_->slots[slot].tileFootprint; }
    [[nodiscard]] inline Bitboard           static_tile_footprint_bb(u32 slot) const noexcept  { return regime_->slots[clamp_slot(slot)].tileFootprint; }
    [[nodiscard]] inline Bitboard           static_inner_footprint_bb(u32 slot) const noexcept { return regime_->slots[clamp_slot(slot)].innerFootprint; }
    [[nodiscard]] inline Bitboard           slot_visible_tiles(u32 slot) const noexcept    { assert(slot < capacity_slots()); ensure_z_shadows(); return regime_->visibleTiles[slot]; }
    [[nodiscard]] inline const Rect<float>& slot_scissor_box(u32 slot) const noexcept      { assert(slot < capacity_slots()); ensure_z_shadows(); return regime_->scissor[slot]; }
    [[nodiscard]] inline bool               is_slot_fully_occluded(u32 slot) const noexcept     { assert(slot < capacity_slots()); ensure_z_shadows(); return regime_->slots[slot].isFullyOccluded != 0u; }
    [[nodiscard]] inline bool               is_slot_partially_occluded(u32 slot) const noexcept { assert(slot < capacity_slots()); ensure_z_shadows(); return regime_->slots[slot].isPartiallyOccluded != 0u; }

    [[nodiscard]] inline TrackMode mode_of(u32 slot) const noexcept { return regime_->slots[slot].mode; }
    template <TrackMode Mode>
    [[nodiscard]] inline ConstMaskView by_mode_bb() const noexcept { return rrow(RegimeT::ModeBase, static_cast<u32>(Mode)); }
    [[nodiscard]] inline ConstMaskView by_mode_bb(u32 mode) const noexcept { return rrow(RegimeT::ModeBase, mode); }
    template <MediaType Type>
    [[nodiscard]] inline ConstMaskView by_type_bb() const noexcept {
        static_assert(Type != MediaType::None, "Use populated_slots() for MediaType::None (ALL_ITEMS)");
        return rrow(RegimeT::TypeBase, static_cast<u32>(Type) - 1u);
    }
    template <MediaTier Tier>
    [[nodiscard]] inline ConstMaskView by_tier_bb() const noexcept { return rrow(RegimeT::TierBase, static_cast<u32>(Tier)); }
    template <DynamicNature Nature>
    [[nodiscard]] inline ConstMaskView by_nature_bb() const noexcept { return rrow(RegimeT::NatureBase, static_cast<u32>(Nature)); }
    [[nodiscard]] inline ConstMaskView by_nature_bb(u32 nature) const noexcept { return rrow(RegimeT::NatureBase, nature); }
    template <DynamicAxis Axis>
    [[nodiscard]] inline ConstMaskView by_dynamic_axis_bb() const noexcept { return rrow(RegimeT::AxisBase, static_cast<u32>(Axis)); }
    [[nodiscard]] inline ConstMaskView by_dynamic_axis_bb(u32 axis) const noexcept { return rrow(RegimeT::AxisBase, axis); }

    [[nodiscard]] inline Mask active_media_items() const noexcept {
        return Mask(st_->activeBB & (by_type_bb<MediaType::Audio>() | by_type_bb<MediaType::Video>()));
    }
    [[nodiscard]] inline Mask active_audio_items() const noexcept {
        return Mask(st_->activeBB & by_type_bb<MediaType::Audio>());
    }
    [[nodiscard]] inline ConstMaskView intrinsic_dynamic_bb() const noexcept        { return rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::Intrinsic)); }
    [[nodiscard]] inline ConstMaskView intrinsic_visual_dynamic_bb() const noexcept { return rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)); }
    [[nodiscard]] inline ConstMaskView keyframe_dynamic_bb() const noexcept         { return rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::Keyframe)); }
    [[nodiscard]] inline ConstMaskView keyframe_visual_dynamic_bb() const noexcept  { return rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::KeyframeVisual)); }
    [[nodiscard]] inline ConstMaskView continuous_tracks_bb() const noexcept        { return rrow(RegimeT::CachedCont); }
    [[nodiscard]] inline ConstMaskView drawable_visual_bb() const noexcept          { return rrow(RegimeT::Drawable); }
    [[nodiscard]] inline ConstMaskView pure_box_slots_bb() const noexcept           { return rrow(RegimeT::PureBox); }

    inline void mark_slot_intrinsic_visual(u32 slot) noexcept {
        if (slot >= capacity_slots()) return;
        if (__builtin_expect(rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)).test_bit(slot), 1)) return;
        rrow(RegimeT::NatureBase, static_cast<u32>(DynamicNature::IntrinsicStatic)).clear_bit(slot);
        rrow(RegimeT::NatureBase, static_cast<u32>(DynamicNature::IntrinsicDynamic)).set_bit(slot);
        rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::Intrinsic)).set_bit(slot);
        rrow(RegimeT::AxisBase, static_cast<u32>(DynamicAxis::IntrinsicVisual)).set_bit(slot);
        rrow(RegimeT::CachedCont).set_bit(slot);
        rrow(RegimeT::CachedVarying).set_bit(slot, rrow(RegimeT::Visual).test_bit(slot));
        regime_->hasIntrinsicVisual = true;
        regime_->hasVaryingVisual   = rrow(RegimeT::CachedVarying).any();
        regime_->dirty              = true;
        invalidate_horizon();
    }

    [[nodiscard]] inline u32                       varying_props_mask(u32 slot) const noexcept { return static_cast<u32>(regime_->slots[clamp_slot(slot)].varyingProps); }
    [[nodiscard]] [[gnu::always_inline]] inline u8 anim_plane_mask(u32 slot) const noexcept    { return regime_->slots[clamp_slot(slot)].animPlanes; }
    [[nodiscard]] [[gnu::always_inline]] inline auto chunk_kf_active_bb() const noexcept       { return regime_->kf_bb(regimeId_); }
    [[nodiscard]] [[gnu::always_inline]] inline Key  chunk_base_zobrist() const noexcept       { return regime_->entry(regimeId_).baseZobrist; }
    [[nodiscard]] inline Key                         running_dynamic_zobrist() const noexcept  { return dynKey_; }

    // ------------------------------------------------------------------------
    // Kinematic / Opacity State Queries & Merkle / Bounds Helpers
    // ------------------------------------------------------------------------
    inline void evaluate_text_state(u32 slot, TimePoint nowMs, u16& outFlags, u16& outFilterSlot) const noexcept {
        const Item& it = scene_->items[slot];
        if (scene_->flows.is_flow(slot)) {
            const u64 h   = scene_->flows.compute_state_hash(slot, static_cast<double>(nowMs), cache_.blocks[slot]);
            outFlags      = static_cast<u16>(((h >> 16) ^ (h >> 48)) & 0xFFFFu);
            outFilterSlot = static_cast<u16>((h ^ (h >> 32)) & 0xFFFFu);
            return;
        }
        const i32 relMs = static_cast<i32>(nowMs - it.startMs);
        const i32 step  = scene_->steps.resolve_active_step(slot, relMs);
        outFlags        = 0u;
        outFilterSlot   = static_cast<u16>(step + 1);
    }

    inline void interpolate_kinematic(u32 slot, TimePoint nowMs, Rect<float>& outBox, float& outOpacity, float& outRotate) const noexcept {
        const u32 s          = clamp_slot(slot);
        TextBlock tmp        = scene_->blocks[s];
        bool isRamping       = false;
        const i32 relMs      = static_cast<i32>(nowMs - scene_->items[s].startMs);
        const bool evaluated = eval_slot_track(s, relMs, tmp, isRamping, nullptr, nowMs);
        outBox               = Rect<float>{tmp.reg[0], tmp.reg[1], tmp.reg[2], tmp.reg[3]};
        outOpacity           = tmp.reg[text_reg::OPACITY];
        outRotate            = tmp.reg[text_reg::ROTATE_DEG];
        const_cast<PoseT&>(pose_).row(PoseT::Ramp).set_bit(s, evaluated & isRamping);
    }
    template <MediaType Type = MediaType::None>
    inline void interpolate_kinematic_T(u32 slot, TimePoint nowMs, Rect<float>& outBox, float& outOpacity, float& outRotate) const noexcept {
        interpolate_kinematic(slot, nowMs, outBox, outOpacity, outRotate);
    }

    [[nodiscard]] inline u64 kinematic_state_key(u32 slot, TimePoint nowMs) const noexcept {
        constexpr float KINEMATIC_GEOM_QUANT    = 16.0f;
        constexpr float KINEMATIC_OPACITY_QUANT = 1024.0f;
        Rect<float> box;
        float op = 1.0f, rot = 0.0f;
        interpolate_kinematic(slot, nowMs, box, op, rot);
        const auto q = [](float v, float s) noexcept -> u64 { return static_cast<u64>(static_cast<i64>(v * s)); };
        u64 h = HASH_GOLDEN_64;
        h = (h ^ q(box.x0, KINEMATIC_GEOM_QUANT))    * SPLITMIX_MUL1;
        h = (h ^ q(box.y0, KINEMATIC_GEOM_QUANT))    * SPLITMIX_MUL1;
        h = (h ^ q(box.x1, KINEMATIC_GEOM_QUANT))    * SPLITMIX_MUL1;
        h = (h ^ q(box.y1, KINEMATIC_GEOM_QUANT))    * SPLITMIX_MUL1;
        h = (h ^ q(op,     KINEMATIC_OPACITY_QUANT)) * SPLITMIX_MUL1;
        h = (h ^ q(rot,    KINEMATIC_GEOM_QUANT))    * SPLITMIX_MUL1;
        return h ^ (h >> 31);
    }

    [[nodiscard]] inline u64 opacity_state_key(u32 slot, TimePoint nowMs) const noexcept {
        constexpr float OPACITY_HASH_QUANT = 1024.0f;
        const u32 s       = clamp_slot(slot);
        const Item& it    = scene_->items[s];
        const Track& tr   = scene_->primary_track(s);
        float op          = scene_->blocks[s].template get_value<float, text_reg::OPACITY>();
        if (scene_->kfProps[s].test_bit(prop::PROP_OPACITY) ||
            (!tr.is_spatial_decomp() && tr.has_frames() && (tr.animRegMaskLo & (1u << text_reg::OPACITY)) != 0u)) {
            TextBlock tmp = scene_->blocks[s];
            eval_slot_tracks_direct(s, static_cast<i32>(nowMs - it.startMs), tmp, nowMs);
            op = tmp.reg[text_reg::OPACITY];
        }
        const u64 qOp = static_cast<u64>(static_cast<i64>(op * OPACITY_HASH_QUANT));
        const u64 h   = HASH_GOLDEN_64 ^ (qOp * SPLITMIX_MUL1);
        return h ^ (h >> 31);
    }

    [[nodiscard]] inline Key slot_leaf_hash(u32 slot, const State<Mask>& stateRecord) const noexcept {
        const u32 s = clamp_slot(slot);
        if (!stateRecord.activeBB.test_bit(s) || stateRecord.culledSlotsBB.test_bit(s) || !rrow(RegimeT::Visual).test_bit(s)) {
            return 0ULL;
        }
        const auto& sl = regime_->slots[s];
        return sl.staticKey ^ ((sl.varyingProps != 0u) ? cache_.slotDynKey[s] : 0ULL);
    }
    [[nodiscard]] inline Key slot_leaf_hash(u32 slot) const noexcept {
        const u32 s = clamp_slot(slot);
        if (!rrow(RegimeT::Visual).test_bit(s)) return 0ULL;
        const auto& sl = regime_->slots[s];
        return sl.staticKey ^ ((sl.varyingProps != 0u) ? cache_.slotDynKey[s] : 0ULL);
    }

    inline void resolve_slot_visual_bounds(
        u32 slot,
        float stageW,
        float stageH,
        float scaleX,
        float scaleY,
        Rect<float>& outBounds,
        bool& outIsContinuous,
        u32& outExtraKey
    ) const noexcept {
        const u32 s        = clamp_slot(slot);
        const Vec4f& bx    = pose_.box[s];
        const Vec4f& xf    = pose_.xform[s];
        const EvalMeta& mt = pose_.meta[s];
        const Item& it     = scene_->items[s];
        float x0 = bx.x * scaleX;
        float y0 = bx.y * scaleY;
        float x1 = bx.z * scaleX;
        float y1 = bx.w * scaleY;

        const bool isText = rrow(RegimeT::Text).test_bit(s);
        if (isText) {
            constexpr float MIN_DIRTY_PAD_PX = 128.0f;
            constexpr float PAD_FONT_MUL_F32 = 1.5f;
            constexpr float MAX_TEXT_W_PX    = 4096.0f;
            constexpr float MAX_TEXT_H_PX    = 2048.0f;
            const float effFsVal   = cache_.blocks[s].template get_value<float, text_reg::FONT_SIZE>();
            const float effFs      = (effFsVal > 0.0f) ? effFsVal : static_cast<float>(DEFAULT_FONT_SIZE);
            const float lineMulVal = cache_.blocks[s].template get_value<float, text_reg::LINE_HEIGHT>();
            const float lineMul    = (lineMulVal > 0.0f) ? lineMulVal : static_cast<float>(DEFAULT_LINE_HEIGHT);
            const float lines      = static_cast<float>(max<u16>(1u, cache_.blocks[s].template get_value<u16, text_bit::LINE_COUNT_BASE, 8>()));
            const float scaledFs   = effFs * scaleY;
            const float basePad    = max(MIN_DIRTY_PAD_PX, scaledFs * PAD_FONT_MUL_F32);
            const float bw         = x1 - x0;
            const float bh         = y1 - y0;
            const float effH       = max(bh, lines * scaledFs * lineMul);
            const float extraY     = effH - bh;
            const float padX       = min(basePad, max(0.0f, (MAX_TEXT_W_PX - bw) * 0.5f));
            const float padY       = min(basePad, max(0.0f, (MAX_TEXT_H_PX - effH) * 0.5f)) + extraY * 0.5f;
            x0 = max(0.0f, x0 - padX);
            y0 = max(0.0f, y0 - padY);
            x1 = min(stageW, x1 + padX);
            y1 = min(stageH, y1 + padY);
        }

        const bool hasRot = isText
            ? (mt.filter == 0u && mt.flags != 0u)
            : (xf.x != 0.0f || mt.flags != 0u);
        if (hasRot) {
            const float cx  = (x0 + x1) * 0.5f;
            const float cy  = (y0 + y1) * 0.5f;
            const float hw  = (x1 - x0) * 0.5f;
            const float hh  = (y1 - y0) * 0.5f;
            const float rad = sqrt_f32(hw * hw + hh * hh);
            x0 = cx - rad;
            y0 = cy - rad;
            x1 = cx + rad;
            y1 = cy + rad;
        }

        outBounds.x0 = max(0.0f, x0);
        outBounds.y0 = max(0.0f, y0);
        outBounds.x1 = min(stageW, x1);
        outBounds.y1 = min(stageH, y1);
        outExtraKey  = isText
            ? ((static_cast<u32>(mt.filter & INVALID_U16) << 16) | (static_cast<u32>(mt.flags) & INVALID_U16))
            : (mt.resourceId ^ (static_cast<u32>(mt.filter & INVALID_U16) << 16));
        outIsContinuous = (it.type == MediaType::Video) ||
                          (isText && mt.filter > 0u && static_cast<i32>(mt.flags) < PERMILLE_MAX);
    }

    inline void compute_slot_commit_digest(u32 slot, u64& outFullKey, u32& outSubCheck) const noexcept {
        const u32 s    = clamp_slot(slot);
        const Item& it = scene_->items[s];
        if (it.type == MediaType::None) {
            outFullKey  = 0ULL;
            outSubCheck = 0u;
            return;
        }
        const auto mix8 = [](u64 v) noexcept -> u32 {
            return static_cast<u32>((v ^ (v >> 17) ^ (v >> 37)) & 0xFFu);
        };
        const u64 tHash   = (static_cast<u64>(it.startMs) * SPLITMIX_MUL1) ^
                            (static_cast<u64>(it.endMs)   * SPLITMIX_MUL2);
        const Track& tr   = scene_->primary_track(s);
        const u64 kHash   = (static_cast<u64>(tr.count) << 40) ^
                            (static_cast<u64>(tr.meta)  << 32) ^
                            static_cast<u64>(tr.contentMask) ^
                            scene_->kfProps[s].words[0] ^
                            static_cast<u64>(tr.animRegMaskLo);
        const BassCfg& bp = scene_->bass[s];
        const Key stKey   = regime_->slots[s].staticKey;
        const u64 sHash   = stKey ^
                            (static_cast<u64>(cache_.blocks[s].template get_value<u32, text_reg::COLOR>()) << 32) ^
                            static_cast<u64>(cache_.blocks[s].template get_value<u32, text_reg::RESOLVED_FONT_ID>()) ^
                            (static_cast<u64>(bp.isBassActive) << 16) ^
                            static_cast<u64>(bp.colorCount);
        const u64 gHash   = (static_cast<u64>(__builtin_bit_cast(u32, it.baseX)) << 32) ^
                            static_cast<u64>(__builtin_bit_cast(u32, it.baseY)) ^
                            (static_cast<u64>(static_cast<u32>(it.zIndex)) << 16) ^
                            static_cast<u64>(__builtin_bit_cast(u32, it.rotateDeg));
        const u64 full    = stKey ^ tHash ^ kHash ^ sHash ^ gHash;
        outFullKey        = full ? full : 1ULL;
        outSubCheck       = mix8(tHash) | (mix8(kHash) << 8) | (mix8(gHash) << 16) | (mix8(sHash) << 24);
    }

    // ------------------------------------------------------------------------
    // Pose SoA Accessors
    // ------------------------------------------------------------------------
    [[nodiscard]] inline ConstMaskView eval_visible_bb() const noexcept      { return prow(PoseT::Visible); }
    [[nodiscard]] inline ConstMaskView eval_custom_pivot_bb() const noexcept { return prow(PoseT::Pivot); }
    [[nodiscard]] inline ConstMaskView eval_non_zero_rot_bb() const noexcept { return prow(PoseT::Rot); }
    [[nodiscard]] inline ConstMaskView eval_dynamic_mode_bb() const noexcept { return prow(PoseT::Dyn); }

    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f*    eval_box4_ptr() const noexcept   { return pose_.box.data(); }
    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f*    eval_xform4_ptr() const noexcept { return pose_.xform.data(); }
    [[nodiscard]] [[gnu::always_inline]] inline const EvalMeta* eval_meta_ptr() const noexcept   { return pose_.meta.data(); }
    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f&    eval_box4(u32 slot) const noexcept   { return pose_.box[clamp_slot(slot)]; }
    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f&    eval_xform4(u32 slot) const noexcept { return pose_.xform[clamp_slot(slot)]; }
    [[nodiscard]] [[gnu::always_inline]] inline const EvalMeta& eval_meta(u32 slot) const noexcept   { return pose_.meta[clamp_slot(slot)]; }
    [[nodiscard]] [[gnu::always_inline]] inline bool            is_slot_visible(u32 slot) const noexcept { return prow(PoseT::Visible).test_bit(clamp_slot(slot)); }
    [[nodiscard]] inline EvalPlanesView eval_planes() const noexcept {
        return pose_.view(capacity_slots());
    }
    [[nodiscard]] inline const EvalPlanesAbi* eval_planes_abi() const noexcept {
        ensure_z_shadows();
        return pose_.fill_abi(capacity_slots(), regime_->slotToRank.data());
    }

    [[nodiscard]] inline MathOp slot_math_op(u32 slot) const noexcept {
        const u32 s        = clamp_slot(slot);
        const Vec4f& bx    = pose_.box[s];
        const Vec4f& xf    = pose_.xform[s];
        const EvalMeta& mt = pose_.meta[s];
        const float alpha  = prow(PoseT::Visible).test_bit(s) ? xf.y : 0.0f;
        float r = 1.0f, g = 1.0f, b = 1.0f;
        if (mt.opCode == CMD_DRAW_RECT && (mt.resourceId >> 24) != 0u) {
            r = static_cast<float>((mt.resourceId >> 16) & INVALID_U8) * INV_255_F32;
            g = static_cast<float>((mt.resourceId >> 8)  & INVALID_U8) * INV_255_F32;
            b = static_cast<float>(mt.resourceId & INVALID_U8) * INV_255_F32;
        }
        return MathOp::make_layer(
            bx.x, bx.y, bx.z, bx.w,
            r, g, b, alpha,
            1.0f, 1.0f, 1.0f,
            1.0f, xf.x * DEG_TO_RAD_F32, 0.0f, 0.0f);
    }

    // ------------------------------------------------------------------------
    // Stockfish Horizon Engine (CL0 64B Fast Gate + Owned State Ring)
    // ------------------------------------------------------------------------
    inline void rebuild_temporal_index() noexcept {
        bake_rail(*scene_, *regime_);
        regimeId_ = 0u;
        topoId_   = INVALID_U32;
        invalidate_horizon();
    }

    inline u32 query_regime_into(TimePoint timeMs, Mask& outActive) noexcept {
        if (__builtin_expect(regime_->dirty, 0)) {
            rebuild_temporal_index();
        }
        const u32 rId = regime_->find(timeMs, regimeId_);
        regimeId_     = rId;
        outActive     = regime_->active_bb(rId);
        return rId;
    }
    inline void query_active_bb_into(TimePoint timeMs, Mask& outActive) noexcept {
        (void)query_regime_into(timeMs, outActive);
    }
    [[nodiscard]] inline Mask query_active_bb(TimePoint timeMs) noexcept {
        Mask res{};
        query_active_bb_into(timeMs, res);
        return res;
    }

    [[nodiscard]] inline bool is_current(TimePoint t) const noexcept {
        return st_ != &root_ && timeMs_ == t && stepEpoch_ == scene_->epoch && sceneEpoch_ == scene_->epoch;
    }

    [[nodiscard]] [[gnu::always_inline]] inline State<Mask>& next_state_slot() noexcept {
        return history_[cursor_++ & (HISTORY_RING_SIZE - 1u)];
    }

    [[nodiscard]] [[gnu::always_inline]] inline State<Mask>& advance(TimePoint nextTimeMs) noexcept {
        if (__builtin_expect(is_current(nextTimeMs), 0)) {
            return *st_;
        }
        State<Mask>& nextSt = next_state_slot();
        step_next(nextTimeMs, nextSt);
        return nextSt;
    }

    inline void step_to(TimePoint nextTimeMs, State<Mask>& outSt) noexcept {
        outSt = advance(nextTimeMs);
    }

    [[gnu::always_inline]] inline void step_next(TimePoint nextTimeMs, State<Mask>& newSt) noexcept {
        assert(&newSt != st_ && "step_next contract: newSt is distinct from st_");
        if (__builtin_expect(sceneEpoch_ != scene_->epoch, 0)) {
            sync_from_scene();
        }
        if (depth_ < HISTORY_RING_SIZE) ++depth_;
        if (__builtin_expect(nextTimeMs >= horizonStart_ && nextTimeMs < horizonEnd_, 1)) {
            const State<Mask>* prevSt          = st_;
            const u32 rId                      = regimeId_;
            const typename RegimeT::Entry& reg = regime_->entry(rId);
            const bool dirtyAlreadyZero        = (newSt.stateFlags & STATE_FLAG_DIRTY_ZERO) != 0u;

            newSt.timeMs            = nextTimeMs;
            newSt.previous          = st_;
            newSt.regimeId          = rId;
            newSt.occludedBB        = reg.opaqueTiles;
            newSt.activeVisualCount = reg.activeVisualCount;
            newSt.activeCount       = reg.activeCount;
            newSt.generation        = prevSt->generation + 1u;
            newSt.stateFlags        = (reg.flags & REGIME_FLAG_FULL_OPAQUE) ? STATE_FLAG_FULL_OPAQUE : STATE_FLAG_NONE;
            if (__builtin_expect(newSt.horizonSeal != horizonSeal_ || horizonSeal_ == 0u, 0)) {
                newSt.activeBB        = prevSt->activeBB;
                newSt.occludedSlotsBB = prevSt->occludedSlotsBB;
                newSt.culledSlotsBB   = prevSt->culledSlotsBB;
                newSt.horizonSeal     = horizonSeal_;
            }
            timeMs_                 = nextTimeMs;
            st_                     = &newSt;

            const Gen gen = static_cast<Gen>(reg.stepGen);
            if (__builtin_expect(gen == Gen::Static, 1)) {
                if (__builtin_expect(!dirtyAlreadyZero, 0)) {
                    newSt.dirtyBB.clear();
                    newSt.dirtyTransformBB.clear();
                    newSt.dirtyOpacityBB.clear();
                    newSt.dirtyContentBB.clear();
                }
                newSt.stateFlags    |= STATE_FLAG_DIRTY_ZERO;
                newSt.key            = staticKey_;
                newSt.visualExactKey = staticKey_;
                return;
            }
            if (__builtin_expect(gen == Gen::Single, 1)) {
                step_horizon_T<Gen::Single>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
            } else if (gen == Gen::Multi) {
                step_horizon_T<Gen::Multi>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
            } else if (gen == Gen::Media) {
                step_horizon_T<Gen::Media>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
            } else {
                step_horizon_T<Gen::Full>(nextTimeMs, prevSt->timeMs, rId, reg, newSt);
            }
            return;
        }
        step_transition_cold(nextTimeMs, newSt);
    }

    inline bool undo_step() noexcept {
        if (depth_ <= 1u) return false;
        --depth_;
        --cursor_;
        st_       = st_->previous;
        timeMs_   = st_->timeMs;
        regimeId_ = st_->regimeId;
        invalidate_horizon();
        evaluate_runtime_slots(*st_, true);
        return true;
    }

private:
    // --- CACHELINE 0 (0..63 on wasm32): HOTTEST HORIZON GATE ---
    TimePoint    horizonStart_ = 1;           //  0.. 7
    TimePoint    horizonEnd_   = 0;           //  8..15
    Key          staticKey_    = 1ULL;        // 16..23
    Key          dynKey_       = 0ULL;        // 24..31
    TimePoint    timeMs_       = -1;          // 32..39
    State<Mask>* st_           = nullptr;     // 40..43 (wasm32)
    SceneT*      scene_        = nullptr;     // 44..47 (wasm32)
    RegimeT*     regime_       = nullptr;     // 48..51 (wasm32)
    u32          regimeId_     = 0u;          // 52..55 (wasm32)
    u32          topoId_       = INVALID_U32; // 56..59 (wasm32)
    u16          cursor_       = 0u;          // 60..61 (wasm32)
    u16          depth_        = 0u;          // 62..63 (wasm32)

    // --- CACHELINE 1: WARM EPOCH & OWNERSHIP ---
    u64          regimeToken_    = 1ULL;
    u32          stepEpoch_      = INVALID_U32;
    u32          sceneEpoch_     = 0u;
    u32          horizonSeal_    = 0u;
    u32          horizonSealGen_ = 0u;
    u32          batchDepth_     = 0u;
    bool         batchDirty_     = false;
    bool         hasWarm_        = false;
    AlignedPtr<SceneT>  ownedScene_{};
    AlignedPtr<RegimeT> ownedRegime_{};

    [[gnu::always_inline]] inline u32 next_horizon_seal() noexcept {
        u32 s = ++horizonSealGen_;
        if (__builtin_expect(s == 0u, 0)) {
            for (u32 i = 0u; i < HISTORY_RING_SIZE; ++i) history_[i].horizonSeal = 0u;
            root_.horizonSeal = 0u;
            s = ++horizonSealGen_;
        }
        return s;
    }

    static constexpr void verify_cl0_layout() noexcept {
        if constexpr (sizeof(void*) == 4u) {
            static_assert(__builtin_offsetof(Position, regimeToken_) == 64u,
                          "Position Cacheline 0 must be exact 64 bytes on wasm32");
        }
    }

    // --- ALIGNED STATE RING + POSE + WORKER CACHE ---
    static constexpr u32 HISTORY_RING_SIZE = 8u;
    static_assert((HISTORY_RING_SIZE & (HISTORY_RING_SIZE - 1u)) == 0u, "HISTORY_RING_SIZE must be power of two");
    alignas(64) State<Mask>                                root_{};
    alignas(64) MultiArray<State<Mask>, HISTORY_RING_SIZE> history_{};
    alignas(64) PoseT                                      pose_{};
    alignas(64) Cache                                      cache_{};

    [[nodiscard]] [[gnu::always_inline]] inline typename SceneT::ViewMask  srow(typename SceneT::Bit b) noexcept       { return scene_->row(b); }
    [[nodiscard]] [[gnu::always_inline]] inline typename SceneT::ConstMask srow(typename SceneT::Bit b) const noexcept { return scene_->row(b); }
    [[nodiscard]] [[gnu::always_inline]] inline typename RegimeT::ViewMask rrow(typename RegimeT::Bit b) noexcept       { return regime_->row(b); }
    [[nodiscard]] [[gnu::always_inline]] inline typename RegimeT::ConstMask rrow(typename RegimeT::Bit b) const noexcept { return regime_->row(b); }
    [[nodiscard]] [[gnu::always_inline]] inline typename RegimeT::ViewMask rrow(u32 base, u32 idx) noexcept             { return regime_->row(base, idx); }
    [[nodiscard]] [[gnu::always_inline]] inline typename RegimeT::ConstMask rrow(u32 base, u32 idx) const noexcept      { return regime_->row(base, idx); }
    [[nodiscard]] [[gnu::always_inline]] inline MaskView                   prow(typename PoseT::Bit b) noexcept         { return pose_.row(b); }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMaskView              prow(typename PoseT::Bit b) const noexcept   { return pose_.row(b); }

    inline void reset_runtime_state() noexcept {
        const u32 capSlots = scene_->capacity_slots();
        if constexpr (Mask::kIsDynamic) {
            cache_.blocks.ensure_zeroed(capSlots);
            cache_.slotDynKey.ensure_zeroed(capSlots);
            cache_.resId.ensure_zeroed(capSlots);
            cache_.opacity.ensure_zeroed(capSlots);
            cache_.poly.ensure_zeroed(capSlots);
            cache_.polyKey.ensure_zeroed(capSlots);
            cache_.surfaces.sync_slots(capSlots);
        }
        cache_.surfaces.clear();
        ensure_horner_capacity(scene_->trackUsed);
        std::memset(cache_.hornerKey.data(), 0, static_cast<usize>(cache_.hornerKey.capacity()) * sizeof(u64));
        std::memset(cache_.polyKey.data(), 0, static_cast<usize>(capSlots) * sizeof(u64));
        std::memset(cache_.slotDynKey.data(), 0, static_cast<usize>(capSlots) * sizeof(Key));
        cache_.style.clear();
        cache_.rootBlock = scene_->rootBlock;
        for (u32 i = 0u; i < capSlots; ++i) {
            cache_.blocks[i]  = scene_->blocks[i];
            cache_.resId[i]   = regime_->slots[i].resolvedResource;
            cache_.opacity[i] = regime_->slots[i].resolvedOpacity;
        }
        pose_.clear(capSlots);
        prow(PoseT::Pivot) = srow(SceneT::Origin);
        srow(SceneT::Origin).for_each_active([this](u32 s) noexcept {
            if (const auto* pv = scene_->pivots.find(s)) {
                pose_.xform[s].z = (*pv)[0];
                pose_.xform[s].w = (*pv)[1];
            }
        });
        cache_.diff.clear();
        root_        = State<Mask>{};
        root_.timeMs = TIME_MIN_SENTINEL_I64;
        st_          = &root_;
        cursor_      = 0u;
        depth_       = 0u;
        timeMs_      = -1;
        stepEpoch_   = INVALID_U32;
        sceneEpoch_  = scene_->epoch;
        regimeId_    = 0u;
        dynKey_      = 0ULL;
        batchDepth_  = 0u;
        batchDirty_  = false;
        hasWarm_     = false;
        invalidate_horizon();
    }

    [[gnu::noinline]] void sync_from_scene() noexcept {
        sync_capacity();
        if (regime_->sceneEpoch != scene_->epoch && regime_->dirty) {
            bake(*scene_, *regime_);
        }
        scene_->populated.for_each_active([this](u32 s) noexcept {
            if (pose_.slotStamp[s] != scene_->stamp[s]) {
                sync_slot_style(*scene_, cache_.style, s, cache_.blocks[s], cache_.resId[s], cache_.opacity[s]);
                const bool hasOrig = srow(SceneT::Origin).test_bit(s);
                prow(PoseT::Pivot).set_bit(s, hasOrig);
                if (hasOrig) {
                    if (const auto* pv = scene_->pivots.find(s)) {
                        pose_.xform[s].z = (*pv)[0];
                        pose_.xform[s].w = (*pv)[1];
                    }
                } else {
                    pose_.xform[s].z = 0.0f;
                    pose_.xform[s].w = 0.0f;
                }
                cache_.surfaces.erase(s);
                prow(PoseT::Init).clear_bit(s);
                prow(PoseT::Visible).clear_bit(s);
                pose_.slotStamp[s] = scene_->stamp[s];
            }
        });
        sceneEpoch_ = scene_->epoch;
        invalidate_horizon();
    }

    inline void recompute_slot(u32 s) noexcept {
        bake_slot(*scene_, *regime_, cache_.blocks[s], cache_.style, s);
        cache_.resId[s]    = regime_->slots[s].resolvedResource;
        cache_.opacity[s]  = regime_->slots[s].resolvedOpacity;
        cache_.slotDynKey[s] = 0ULL;
        if (scene_->items[s].type == MediaType::None) {
            prow(PoseT::Visible).clear_bit(s);
        }
        pose_.slotStamp[s] = scene_->stamp[s];
    }

    template <MediaType Type>
    static void init_slot_type_T(Position& pos, u32 slot) noexcept {
        using Traits   = MediaTraits<Type>;
        const Item& it = pos.scene_->items[slot];
        if constexpr (Traits::kIsPath) {
            if (!pos.scene_->blocks[slot].template get_value<bool>(path_bit::HAS_FILL)) {
                pos.scene_->blocks[slot].template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
                pos.cache_.blocks[slot].template set_value<path_reg::EFFECTIVE_FILL_COL>(0u);
            }
            if (!pos.scene_->blocks[slot].template get_value<bool>(path_bit::HAS_STROKE)) {
                pos.scene_->blocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                pos.scene_->blocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
                pos.cache_.blocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_C>(0u);
                pos.cache_.blocks[slot].template set_value<path_reg::EFFECTIVE_STROKE_W>(0.0f);
            }
        }
        pos.regime_->slots[slot].rotateFlags = static_cast<u16>(fast_fmod360(it.rotateDeg));
        if (pos.scene_->items[slot].tier >= MEDIA_TIER_NB) {
            pos.scene_->items[slot].tier = 0u;
        }
        pos.scene_->populated.set_bit(slot);
        if constexpr (Traits::kTypeIdx > 0u) {
            pos.rrow(RegimeT::TypeBase, Traits::kTypeIdx - 1u).set_bit(slot);
        }
        pos.regime_->presentTypes |= static_cast<u16>(1u << Traits::kTypeIdx);
        if constexpr (Type != MediaType::Audio && Type != MediaType::None) {
            pos.rrow(RegimeT::Visual).set_bit(slot);
        }
        if constexpr (Traits::kIsText) {
            pos.rrow(RegimeT::Text).set_bit(slot);
        }
        if constexpr (Traits::kIsContinuous) {
            pos.rrow(RegimeT::Continuous).set_bit(slot);
        }
        const u32 tierIdx = static_cast<u32>(pos.scene_->items[slot].tier);
        assert(tierIdx < MEDIA_TIER_NB);
        pos.rrow(RegimeT::TierBase, tierIdx).set_bit(slot);
    }

    template <bool HasInitialBlock>
    inline void put_item_impl(u32 slot, const Item& item, const TextBlock* initialBlock) noexcept {
        ensure_slot_capacity(slot + 1u);
        if (scene_->populated.test_bit(slot)) {
            remove_item(slot);
        }
        prow(PoseT::Visible).clear_bit(slot);
        prow(PoseT::Init).clear_bit(slot);
        scene_->items[slot] = item;
        {
            CtrlNode& cnNode = scene_->ctrls[slot];
            const Kind ck    = ctrl_kind(item.type);
            cn::set_kind(cnNode, ck);
            cn::set_uid(cnNode, item.uid);
            if (cn::type_id(cnNode) == 0u) {
                const u16 bid = CtrlReg::get().builtin(ck);
                cn::set_type_id(cnNode, bid);
                if (const CtrlDef* cd = CtrlReg::get().def(bid)) {
                    cn::set_hooks(cnNode, cd->hooks());
                    cn::set_deps(cnNode, cd->deps());
                    srow(SceneT::Hooked).set_bit(slot, cd->hooks() != 0u);
                    srow(SceneT::TimeHook).set_bit(slot, (cd->deps() & DEP_TIME) != 0u);
                    srow(SceneT::AudioHook).set_bit(slot, (cd->deps() & DEP_AUDIO) != 0u);
                }
            }
        }
        if constexpr (HasInitialBlock) {
            scene_->blocks[slot] = *initialBlock;
            cache_.blocks[slot]  = *initialBlock;
        } else {
            scene_->sync_spatial_block(slot);
            cache_.blocks[slot] = scene_->blocks[slot];
        }
        visit_media_type(item.type, [this, slot](auto tag) noexcept {
            init_slot_type_T<decltype(tag)::value>(*this, slot);
        });
        scene_->bump_slot(slot);
        recompute_slot(slot);
        insert_z_slot(*scene_, *regime_, slot, batchDepth_);
        regime_->shadowDirty = true;
        touch();
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool slot_animates_color_reg(u32 s) const noexcept {
        if (scene_->kfProps[s].test_bit(prop::PROP_COLOR)) return true;
        const auto sp = scene_->spans[s];
        for (u32 i = 0u; i < sp.cnt; ++i) {
            const Track& tr = scene_->tracks[sp.off + i];
            if (!tr.is_spatial_decomp() && (tr.animRegMaskLo & (1u << text_reg::COLOR)) != 0u) return true;
        }
        return false;
    }

    // Direct Single-Function Dynamic Zobrist Key (0 call_indirect LUT, 0 5x template duplication!)
    [[nodiscard]] inline Key compute_slot_dynamic_key(u32 slot, TimePoint nowMs) const noexcept {
        assert(slot < capacity_slots());
        const u8 vMask = regime_->slots[slot].varyingProps;
        if (vMask == 0u || !rrow(RegimeT::Visual).test_bit(slot)) return 0ULL;
        const Vec4f& bx = pose_.box[slot];
        if (__builtin_expect(vMask == vary::GEOM, 1)) {
#if defined(__wasm_simd128__)
            return hzobrist_bijective_zero_hi(
                slot, hzobrist_pack_geom64_v128(wasm_v128_load(bx.data())));
#else
            return hzobrist_bijective_zero_hi(
                slot, hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w));
#endif
        }
        const Vec4f& xf    = pose_.xform[slot];
        const EvalMeta& mt = pose_.meta[slot];
        const Item& it     = scene_->items[slot];
        u64 relFrame       = 0ULL;
        if (it.type == MediaType::Video) {
            relFrame = (vMask & vary::MEDIA)
                ? (static_cast<u64>(nowMs > it.startMs ? (nowMs - it.startMs) : 0) >> 4u)
                : 0ULL;
            if (vMask == vary::MEDIA) {
                const u64 lo = (relFrame << 32) | static_cast<u64>(it.resourceId);
                const u64 hi = (relFrame & INVALID_U16) << 48;
                return hzobrist_bijective128_to_64(slot, lo, hi);
            }
        }
        u32 resolvedCol = mt.resourceId;
        if (it.type == MediaType::Text &&
            (vMask & vary::COLOR) != 0u &&
            (vMask & vary::HOOK) == 0u &&
            !slot_animates_color_reg(slot)) {
            resolvedCol = resolve_text_color(slot, nowMs);
        }
        const u64 lo = (vMask & vary::GEOM)
            ? hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w)
            : ((relFrame << 32) | static_cast<u64>(resolvedCol));
        const u64 qRot = (vMask & vary::ROTATE)
            ? static_cast<u64>(hzobrist_pack_rot16(xf.x))
            : 0ULL;
        const u64 qOpVis = (vMask & (vary::OPACITY | vary::VOLUME))
            ? (static_cast<u64>(hzobrist_pack_opacity16(xf.y)) |
               (static_cast<u64>(prow(PoseT::Visible).test_bit(slot) ? 1u : 0u) << 15))
            : 0ULL;
        u64 qRevFlags = 0ULL;
        u16 aux16     = 0u;
        if (it.type == MediaType::Text && (vMask & vary::CONTENT_STEP) != 0u) {
            qRevFlags = static_cast<u64>(mt.flags);
            aux16     = static_cast<u16>(mt.filter);
        }
        if (vMask & vary::COLOR) {
            aux16 ^= static_cast<u16>((resolvedCol ^ (resolvedCol >> 16)) & INVALID_U16);
        }
        if (it.type == MediaType::Video && (vMask & vary::MEDIA) != 0u) {
            aux16 ^= static_cast<u16>(relFrame & INVALID_U16);
        }
        if (__builtin_expect((vMask & vary::HOOK) != 0u, 0)) {
            if (srow(SceneT::TimeHook).test_bit(slot) ||
                srow(SceneT::AudioHook).test_bit(slot) ||
                srow(SceneT::DynCurve).test_bit(slot)) {
                const u64 tMix = hzobrist_mix64(static_cast<u64>(nowMs) ^ (static_cast<u64>(slot) * HASH_GOLDEN_64));
                qRevFlags ^= (tMix & 0xFFFFu);
                aux16     ^= static_cast<u16>((tMix >> 16) & 0xFFFFu);
            }
        }
        if (srow(SceneT::SurfAnim).test_bit(slot)) {
            if (const Surface* sf = find_surface(slot)) {
                const u64 sH = surf::hash(*sf);
                qRevFlags ^= (sH & 0xFFFFu);
                aux16     ^= static_cast<u16>((sH >> 16) & 0xFFFFu);
            }
        }
        if (__builtin_expect(cn::fx_cnt(scene_->ctrls[slot]) > 0u && scene_->fx.has_kf(), 0)) {
            const u64 fH = scene_->fx.hash_chain_regs(scene_->ctrls[slot]);
            qRevFlags ^= (fH & 0xFFFFu);
            aux16     ^= static_cast<u16>((fH >> 16) & 0xFFFFu);
        }
        const u64 hi = qRot | (qOpVis << 16) | (qRevFlags << 32) | (static_cast<u64>(aux16) << 48);
        return hzobrist_bijective128_to_64(slot, lo, hi);
    }

    // ------------------------------------------------------------------------
    // Bitboard-Driven Evaluation Kernels (4 Compact Mode Evaluators + PureBox SIMD)
    // ------------------------------------------------------------------------
    template <TrackMode Mode>
    inline void eval_mode_slot(u32 slot, TimePoint nowMs) noexcept {
        const Item& it    = scene_->items[slot];
        const u32 typeIdx = static_cast<u32>(it.type);
        if (__builtin_expect((typeIdx - 1u) >= 5u, 0)) {
            pose_.meta[slot].filter = 0u;
            prow(PoseT::Visible).clear_bit(slot);
            return;
        }
        constexpr u16 PERMILLE_MAX_U16 = static_cast<u16>(PERMILLE_MAX);
        const bool isHooked = srow(SceneT::Hooked).test_bit(slot);
        const auto& sl      = regime_->slots[slot];

        if constexpr (Mode == TrackMode::Kinematic) {
            const bool alreadyInit = prow(PoseT::Init).test_bit(slot);
            const auto sp          = scene_->spans[slot];
            const Track& hdr       = scene_->primary_track(slot);
            const bool singlePlainTrack =
                (sp.cnt <= 1u) && (sp.surf == 0u) &&
                !srow(SceneT::Decomp).test_bit(slot) &&
                !srow(SceneT::DynCurve).test_bit(slot) &&
                !hdr.is_spatial_decomp() &&
                !hdr.has_dynamic_curve();

            if (__builtin_expect(alreadyInit && !isHooked && singlePlainTrack, 1)) {
                if ((it.type == MediaType::Image || it.type == MediaType::Video) &&
                    __builtin_expect(
                        rrow(RegimeT::PureBox).test_bit(slot) ||
                        (((hdr.animRegMaskLo & ~0x0Fu) == 0u) && (hdr.colorCh == 0u) && !srow(SceneT::SurfAnim).test_bit(slot)), 1)) {
                    bool isRamping  = false;
                    const i32 relMs = static_cast<i32>(nowMs - it.startMs);
                    if (__builtin_expect(
                            hdr.eval_aabb4_direct(
                                scene_->kf, relMs, scene_->blocks[slot].reg.data(),
                                cache_.poly[slot], cache_.polyKey[slot], scene_->stamp[slot],
                                pose_.box[slot].data(), isRamping), 1)) {
                        prow(PoseT::Visible).set_bit(slot);
                        prow(PoseT::Ramp).set_bit(slot, isRamping);
                        return;
                    }
                }
                const bool noTextSteps = (it.type == MediaType::Text) ? (hdr.stepOff == INVALID_U32) : true;
                if (__builtin_expect(
                        sl.animPlanes == Plane::Opacity &&
                        noTextSteps &&
                        !cache_.blocks[slot].template get_value<bool, text_bit::CSS_HIDDEN, 1>(), 0)) {
                    bool isRamping  = false;
                    float opScalar  = scene_->blocks[slot].reg[text_reg::OPACITY];
                    const i32 relMs = static_cast<i32>(nowMs - it.startMs);
                    if (__builtin_expect(
                            hdr.template eval_aabb4_direct<text_reg::OPACITY>(
                                scene_->kf, relMs, scene_->blocks[slot].reg.data(),
                                cache_.poly[slot], cache_.polyKey[slot], scene_->stamp[slot],
                                &opScalar, isRamping), 1)) {
                        const float op = opScalar * cache_.style.opacityMul[typeIdx];
                        prow(PoseT::Ramp).set_bit(slot, isRamping);
                        if (__builtin_expect(op <= OPACITY_EPSILON, 0)) {
                            pose_.xform[slot].y = 0.0f;
                            prow(PoseT::Visible).clear_bit(slot);
                            prow(PoseT::Init).clear_bit(slot);
                        } else {
                            pose_.xform[slot].y = op;
                            prow(PoseT::Visible).set_bit(slot);
                        }
                        return;
                    }
                }
            }

            const u8 dirtyPlanes = alreadyInit ? sl.animPlanes : Plane::All;
            prow(PoseT::Dyn).set_bit(slot);
            Vec4f& bx    = pose_.box[slot];
            Vec4f& xf    = pose_.xform[slot];
            EvalMeta& mt = pose_.meta[slot];
            TextBlock& ab = cache_.blocks[slot];

            const i32 relMs      = static_cast<i32>(nowMs - it.startMs);
            bool isRamping       = false;
            const bool evaluated = (hdr.has_frames() || !singlePlainTrack)
                ? eval_slot_track(slot, relMs, ab, isRamping, nullptr, nowMs)
                : false;
            prow(PoseT::Ramp).set_bit(slot, evaluated & isRamping);

            const bool cssVis = !ab.template get_value<bool, text_bit::CSS_HIDDEN, 1>();
            const float op    = evaluated
                ? (ab.reg[text_reg::OPACITY] * cache_.style.opacityMul[typeIdx])
                : cache_.opacity[slot];
            if (__builtin_expect((!cssVis || op <= OPACITY_EPSILON) && !isHooked, 0)) {
                xf.y = cssVis ? 0.0f : op;
                prow(PoseT::Visible).clear_bit(slot);
                prow(PoseT::Init).clear_bit(slot);
                return;
            }
            if (!alreadyInit || (dirtyPlanes & Plane::Box) != 0u) {
                bx = evaluated
                    ? Vec4f{ab.reg[0], ab.reg[1], ab.reg[2], ab.reg[3]}
                    : Vec4f{sl.aabb.x0, sl.aabb.y0, sl.aabb.x1, sl.aabb.y1};
            }
            if (!alreadyInit || (dirtyPlanes & Plane::Opacity) != 0u) {
                xf.y = op;
            }
            const float rot = evaluated ? ab.reg[text_reg::ROTATE_DEG] : it.rotateDeg;
            if (!alreadyInit || (dirtyPlanes & Plane::Rot) != 0u) {
                xf.x = rot;
                prow(PoseT::Rot).set_bit(slot, rot != 0.0f);
            }
            if (!alreadyInit || (dirtyPlanes & (Plane::Meta | Plane::Rot)) != 0u) {
                mt.opCode     = media_opcode(it.type);
                mt.resourceId = cache_.resId[slot];
                if (it.type == MediaType::Text || it.type == MediaType::Background || it.type == MediaType::Path) {
                    if (__builtin_expect(evaluated && slot_animates_color_reg(slot), 0)) {
                        mt.resourceId = ab.template get_value<u32, text_reg::COLOR>();
                    } else if (__builtin_expect(regime_->hasBass, 0)) {
                        if (it.type == MediaType::Text)            mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                        else if (it.type == MediaType::Background) mt.resourceId = resolve_bass_bg_color(slot, nowMs);
                    }
                }
                if (it.type == MediaType::Text) {
                    mt.shadowBlur = ab.reg[text_reg::SHADOW_BLUR];
                    u16 progressPermille = PERMILLE_MAX_U16;
                    u16 filterPacked     = 0u;
                    evaluate_text_state(slot, nowMs, progressPermille, filterPacked);
                    mt.flags  = progressPermille;
                    mt.filter = filterPacked;
                } else {
                    mt.flags = evaluated
                        ? static_cast<u16>(static_cast<i32>(fast_fmod360(rot)))
                        : ((it.type == MediaType::Background) ? 1u : sl.rotateFlags);
                    if (!alreadyInit || (dirtyPlanes & Plane::Meta) != 0u) mt.filter = 0u;
                }
            }
            bool vis = cssVis;
            if (vis && (!alreadyInit || (dirtyPlanes & Plane::Style) != 0u)) {
                eval_surface_at(slot, relMs, nowMs);
            }
            prow(PoseT::Visible).set_bit(slot, vis);
            if (__builtin_expect(isHooked, 0)) {
                eval_ctrl_hook(slot, nowMs);
                vis = prow(PoseT::Visible).test_bit(slot) && (xf.y > OPACITY_EPSILON);
                prow(PoseT::Visible).set_bit(slot, vis);
            } else if (vis) {
                prow(PoseT::Init).set_bit(slot);
            }
            return;
        }

        // Static / Harmonic / Procedural
        Vec4f& bx              = pose_.box[slot];
        Vec4f& xf              = pose_.xform[slot];
        EvalMeta& mt           = pose_.meta[slot];
        const bool staticCssVis = !cache_.blocks[slot].template get_value<bool, text_bit::CSS_HIDDEN, 1>();
        bool alreadyInit       = false;
        u8 dirtyPlanes         = Plane::All;

        if constexpr (Mode == TrackMode::Static) {
            prow(PoseT::Dyn).clear_bit(slot);
        } else {
            alreadyInit = prow(PoseT::Init).test_bit(slot);
            dirtyPlanes = alreadyInit ? sl.animPlanes : Plane::All;
            prow(PoseT::Dyn).set_bit(slot);
        }

        bx            = Vec4f{sl.aabb.x0, sl.aabb.y0, sl.aabb.x1, sl.aabb.y1};
        xf.y          = cache_.opacity[slot];
        mt.opCode     = media_opcode(it.type);
        mt.resourceId = cache_.resId[slot];

        if constexpr (Mode == TrackMode::Harmonic) {
            const float relMs     = (nowMs > it.startMs) ? static_cast<float>(nowMs - it.startMs) : 0.0f;
            const float spinAngle = fast_fmod360(relMs * (it.spinSpeed * INV_MS_PER_SEC_F32));
            const float totalRot  = fast_fmod360(spinAngle + it.rotateDeg);
            xf.x = totalRot;
            prow(PoseT::Rot).set_bit(slot, totalRot != 0.0f);
            if (it.type == MediaType::Text) {
                if (__builtin_expect(regime_->hasBass, 0)) mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                mt.flags = PERMILLE_MAX_U16;
            } else {
                mt.flags = static_cast<u16>(static_cast<i32>(totalRot));
            }
            mt.filter = 0u;
        } else {
            if (Mode == TrackMode::Procedural && it.type == MediaType::Background) {
                xf.x = 0.0f;
                prow(PoseT::Rot).clear_bit(slot);
            } else {
                xf.x = it.rotateDeg;
                prow(PoseT::Rot).set_bit(slot, it.rotateDeg != 0.0f);
            }
            if (it.type == MediaType::Background) {
                if (__builtin_expect(regime_->hasBass, 0)) mt.resourceId = resolve_bass_bg_color(slot, nowMs);
                mt.flags  = 1u;
                mt.filter = 0u;
            } else if (it.type == MediaType::Text) {
                if (__builtin_expect(regime_->hasBass, 0)) mt.resourceId = resolve_text_color_or_res(slot, nowMs);
                if constexpr (Mode == TrackMode::Procedural) {
                    u16 progressPermille = PERMILLE_MAX_U16;
                    u16 filterPacked     = 0u;
                    evaluate_text_state(slot, nowMs, progressPermille, filterPacked);
                    mt.flags  = progressPermille;
                    mt.filter = filterPacked;
                } else {
                    mt.flags  = PERMILLE_MAX_U16;
                    mt.filter = 0u;
                }
            } else {
                mt.flags  = sl.rotateFlags;
                mt.filter = 0u;
            }
        }

        bool vis = staticCssVis && (xf.y > OPACITY_EPSILON);
        if constexpr (Mode != TrackMode::Static) {
            if (vis && (!alreadyInit || (dirtyPlanes & Plane::Style) != 0u)) {
                eval_surface_at(slot, static_cast<i32>(nowMs - it.startMs), nowMs);
            }
        }
        prow(PoseT::Visible).set_bit(slot, vis);
        if (__builtin_expect(isHooked, 0)) {
            eval_ctrl_hook(slot, nowMs);
            vis = prow(PoseT::Visible).test_bit(slot) && (xf.y > OPACITY_EPSILON);
            prow(PoseT::Visible).set_bit(slot, vis);
        } else if (vis) {
            prow(PoseT::Init).set_bit(slot);
        }
    }

    // Kernel 1: Fused 16B Pure-AABB Vector-Plane Fast Path + SIMD128 Zobrist Pack (1 function for all types!)
    template <typename MaskSrc>
    [[gnu::always_inline]] inline void eval_pure_box_varying(
        const MaskSrc& pureMask, TimePoint nowMs, State<Mask>& newSt
    ) noexcept {
        const KfArena& kf                        = scene_->kf;
        const Track* __restrict const tracks     = scene_->tracks.data();
        const auto* __restrict const spans       = scene_->spans.data();
        const Item* __restrict const items       = scene_->items.data();
        const TextBlock* __restrict const blocks = scene_->blocks.data();
        const u32* __restrict const stamps       = scene_->stamp.data();
        Poly4* __restrict const polys            = cache_.poly.data();
        u64* __restrict const polyKeys           = cache_.polyKey.data();
        Key* __restrict const dynKeys            = cache_.slotDynKey.data();
        Vec4f* __restrict const boxes            = pose_.box.data();
        auto visRow                              = prow(PoseT::Visible);
        auto rampRow                             = prow(PoseT::Ramp);
        Key dynXor                               = 0ULL;
        pureMask.for_each_active([&](u32 slot) noexcept {
            const Track& hdr = tracks[spans[slot].off];
            bool isRamping   = false;
            Vec4f& bx        = boxes[slot];
            const i32 relMs  = static_cast<i32>(nowMs - items[slot].startMs);
            if (__builtin_expect(
                    hdr.eval_aabb4_direct(
                        kf, relMs, blocks[slot].reg.data(),
                        polys[slot], polyKeys[slot], stamps[slot],
                        bx.data(), isRamping), 1)) {
                visRow.set_bit(slot);
                rampRow.set_bit(slot, isRamping);
#if defined(__wasm_simd128__)
                const u64 packed = hzobrist_pack_geom64_v128(wasm_v128_load(bx.data()));
#else
                const u64 packed = hzobrist_pack_geom64(bx.x, bx.y, bx.z, bx.w);
#endif
                const Key newDelta = hzobrist_bijective_zero_hi(slot, packed);
                Key& prevKey       = dynKeys[slot];
                if (newDelta != prevKey) {
                    dynXor  ^= (prevKey ^ newDelta);
                    prevKey  = newDelta;
                } else {
                    newSt.dirtyBB.clear_bit(slot);
                }
                return;
            }
            eval_mode_slot<TrackMode::Kinematic>(slot, nowMs);
            const Key newDelta = compute_slot_dynamic_key(slot, nowMs);
            Key& prevKey       = dynKeys[slot];
            if (newDelta != prevKey) {
                dynXor  ^= (prevKey ^ newDelta);
                prevKey  = newDelta;
            } else {
                newSt.dirtyBB.clear_bit(slot);
            }
        });
        dynKey_ ^= dynXor;
    }

    template <TrackMode Mode, typename MaskSrc>
    [[gnu::noinline]] void eval_mode_varying(
        const MaskSrc& mask, TimePoint nowMs, State<Mask>& newSt
    ) noexcept {
        Key dynXor = 0ULL;
        mask.for_each_active([this, nowMs, &newSt, &dynXor](u32 slot) noexcept {
            if constexpr (Mode == TrackMode::Static) {
                if (!prow(PoseT::Visible).test_bit(slot)) {
                    eval_mode_slot<TrackMode::Static>(slot, nowMs);
                }
            } else {
                eval_mode_slot<Mode>(slot, nowMs);
            }
            const Key newDelta = compute_slot_dynamic_key(slot, nowMs);
            Key& prevKey       = cache_.slotDynKey[slot];
            if (newDelta != prevKey) {
                dynXor  ^= (prevKey ^ newDelta);
                prevKey  = newDelta;
            } else {
                newSt.dirtyBB.clear_bit(slot);
            }
        });
        dynKey_ ^= dynXor;
    }

    // Bitboard-Driven Varying Horizon Dispatcher (0 switch, 0 84x Mode*Type bloat!)
    inline void evaluate_varying_in_horizon(u32 pairMask, TimePoint nowMs, State<Mask>& newSt) noexcept {
        constexpr u32 kKinematicBits = 0x3Eu << (static_cast<u32>(TrackMode::Kinematic) * 8u);
        if ((pairMask & kKinematicBits) != 0u) {
            const auto pureReady = newSt.dirtyBB & rrow(RegimeT::PureBox) & prow(PoseT::Init);
            if (__builtin_expect(pureReady.any(), 1)) {
                if ((pairMask & ~kKinematicBits) == 0u) {
                    const Mask remKin = newSt.dirtyBB - pureReady;
                    eval_pure_box_varying(pureReady, nowMs, newSt);
                    if (__builtin_expect(remKin.any(), 0)) {
                        eval_mode_varying<TrackMode::Kinematic>(remKin, nowMs, newSt);
                    }
                    return;
                }
                const Mask remAll = newSt.dirtyBB - pureReady;
                eval_pure_box_varying(pureReady, nowMs, newSt);
                if (remAll.any()) {
                    if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Static)     * 8u))) eval_mode_varying<TrackMode::Static>(remAll & by_mode_bb<TrackMode::Static>(), nowMs, newSt);
                    if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Harmonic)   * 8u))) eval_mode_varying<TrackMode::Harmonic>(remAll & by_mode_bb<TrackMode::Harmonic>(), nowMs, newSt);
                    if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Kinematic)  * 8u))) eval_mode_varying<TrackMode::Kinematic>(remAll & by_mode_bb<TrackMode::Kinematic>(), nowMs, newSt);
                    if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Procedural) * 8u))) eval_mode_varying<TrackMode::Procedural>(remAll & by_mode_bb<TrackMode::Procedural>(), nowMs, newSt);
                }
                return;
            }
        }
        if ((pairMask & ~kKinematicBits) == 0u) {
            eval_mode_varying<TrackMode::Kinematic>(newSt.dirtyBB, nowMs, newSt);
            return;
        }
        const Mask work = newSt.dirtyBB;
        if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Static)     * 8u))) eval_mode_varying<TrackMode::Static>(work & by_mode_bb<TrackMode::Static>(), nowMs, newSt);
        if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Harmonic)   * 8u))) eval_mode_varying<TrackMode::Harmonic>(work & by_mode_bb<TrackMode::Harmonic>(), nowMs, newSt);
        if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Kinematic)  * 8u))) eval_mode_varying<TrackMode::Kinematic>(work & by_mode_bb<TrackMode::Kinematic>(), nowMs, newSt);
        if (pairMask & (0x3Eu << (static_cast<u32>(TrackMode::Procedural) * 8u))) eval_mode_varying<TrackMode::Procedural>(work & by_mode_bb<TrackMode::Procedural>(), nowMs, newSt);
    }

    template <typename MaskSrc>
    inline void eval_slots_by_mode(const MaskSrc& slotsToEvaluate, TimePoint nowMs) noexcept {
        if (!slotsToEvaluate.any()) return;
        const u8 modes = regime_->presentModes;
        if (modes & (1u << static_cast<u32>(TrackMode::Static))) {
            (slotsToEvaluate & by_mode_bb<TrackMode::Static>()).for_each_active([this, nowMs](u32 s) noexcept {
                eval_mode_slot<TrackMode::Static>(s, nowMs);
            });
        }
        if (modes & (1u << static_cast<u32>(TrackMode::Harmonic))) {
            (slotsToEvaluate & by_mode_bb<TrackMode::Harmonic>()).for_each_active([this, nowMs](u32 s) noexcept {
                eval_mode_slot<TrackMode::Harmonic>(s, nowMs);
            });
        }
        if (modes & (1u << static_cast<u32>(TrackMode::Kinematic))) {
            (slotsToEvaluate & by_mode_bb<TrackMode::Kinematic>()).for_each_active([this, nowMs](u32 s) noexcept {
                eval_mode_slot<TrackMode::Kinematic>(s, nowMs);
            });
        }
        if (modes & (1u << static_cast<u32>(TrackMode::Procedural))) {
            (slotsToEvaluate & by_mode_bb<TrackMode::Procedural>()).for_each_active([this, nowMs](u32 s) noexcept {
                eval_mode_slot<TrackMode::Procedural>(s, nowMs);
            });
        }
    }

    inline void evaluate_runtime_slots(State<Mask>& targetSt, bool forceStaticEval = true) noexcept {
        const TimePoint nowMs = targetSt.timeMs;
        const auto hiddenSlots = (targetSt.dirtyBB - targetSt.activeBB) | (targetSt.dirtyBB & targetSt.culledSlotsBB);
        if (__builtin_expect(hiddenSlots.any(), 0)) {
            prow(PoseT::Visible) -= hiddenSlots;
        }

        bool evaluatedDynOpaqueBg = false;
        if (__builtin_expect(
                (regime_->presentTypes & (1u << static_cast<u32>(MediaType::Background))) != 0u &&
                targetSt.occludedBB.value != ~0ULL, 0)) {
            const auto dynOpaqueBg = (targetSt.dirtyBB & targetSt.activeBB &
                                      by_type_bb<MediaType::Background>() &
                                      rrow(RegimeT::CachedCont)) - targetSt.culledSlotsBB;
            if (dynOpaqueBg.any()) {
                eval_slots_by_mode(dynOpaqueBg, nowMs);
                evaluatedDynOpaqueBg = true;
                for (i32 level = static_cast<i32>(regime_->zBucketCount) - 1; level >= 0; --level) {
                    bool cutoffHit = false;
                    (regime_->zBuckets[static_cast<u32>(level)] & dynOpaqueBg).for_each_active([&](u32 slot) {
                        if (cutoffHit || srow(SceneT::NonOcc).test_bit(slot)) return;
                        const Vec4f& bx = pose_.box[slot];
                        const Vec4f& xf = pose_.xform[slot];
                        if (prow(PoseT::Visible).test_bit(slot) && xf.y >= OPACITY_OPAQUE_MIN &&
                            xf.x == 0.0f && pose_.meta[slot].filter == 0u &&
                            ((pose_.meta[slot].resourceId >> 24) == INVALID_U8) &&
                            bx.x <= 0.0f && bx.y <= 0.0f &&
                            bx.z >= scene_->stageW && bx.w >= scene_->stageH) {
                            targetSt.occludedBB = Bitboard(~0ULL);
                            const auto shadow   = z_shadow_view(slot);
                            targetSt.occludedSlotsBB |= (targetSt.activeBB & shadow);
                            targetSt.culledSlotsBB   |= (targetSt.activeBB & shadow);
                            horizonSeal_              = next_horizon_seal();
                            targetSt.horizonSeal      = horizonSeal_;
                            cutoffHit = true;
                        }
                    });
                    if (cutoffHit) break;
                }
            }
        }

        const auto rawBaseEval = (targetSt.dirtyBB & targetSt.activeBB & rrow(RegimeT::Visual)) - targetSt.culledSlotsBB;
        using FastMask = stockcut::Mask<u64[BLOCK_COUNT]>;
        if (__builtin_expect(!targetSt.activeBB.has_tail(), 1)) {
            FastMask work(rawBaseEval);
            if (!work.any()) return;
            if (__builtin_expect(evaluatedDynOpaqueBg, 0)) {
                work -= FastMask(by_type_bb<MediaType::Background>() & rrow(RegimeT::CachedCont));
                if (!work.any()) return;
            }
            if (!forceStaticEval && __builtin_expect(!regime_->hasBass, 1)) {
                const FastMask staticInit    = work & FastMask(by_mode_bb<TrackMode::Static>()) & FastMask(prow(PoseT::Init));
                const FastMask staticNeedVis = staticInit - FastMask(prow(PoseT::Visible));
                if (staticNeedVis.any()) {
                    prow(PoseT::Visible) |= staticNeedVis;
                }
                work -= staticInit;
                if (!work.any()) return;
            }
            eval_slots_by_mode(work, nowMs);
            return;
        }
        auto dispatchBaseEval = [&](const auto& baseEval) {
            if (forceStaticEval) {
                eval_slots_by_mode(baseEval, nowMs);
            } else {
                if (__builtin_expect(!regime_->hasBass, 1)) {
                    const auto staticReenter = (baseEval & by_mode_bb<TrackMode::Static>() & prow(PoseT::Init)) - prow(PoseT::Visible);
                    if (staticReenter.any()) {
                        prow(PoseT::Visible) |= staticReenter;
                    }
                }
                eval_slots_by_mode(baseEval - (by_mode_bb<TrackMode::Static>() & prow(PoseT::Visible)), nowMs);
            }
        };
        if (__builtin_expect(evaluatedDynOpaqueBg, 0)) {
            dispatchBaseEval(rawBaseEval - (by_type_bb<MediaType::Background>() & rrow(RegimeT::CachedCont)));
        } else {
            dispatchBaseEval(rawBaseEval);
        }
    }

    template <bool HasStyle = true>
    [[gnu::always_inline]] inline void finalize_state_zobrist_keys(
        State<Mask>& newSt, Key composedKey, const Mask& currActive, TimePoint nextTimeMs, u8 regFlags
    ) const noexcept {
        const Key k     = HasStyle ? (composedKey ^ cache_.style.styleZobristToken) : composedKey;
        newSt.key       = (k != 0ULL) ? k : 1ULL;
        const bool ramp = ((regFlags & REGIME_FLAG_HAS_INTRINSIC) != 0u) ||
                          (currActive & prow(PoseT::Ramp)).any();
        newSt.visualExactKey = newSt.key ^ (ramp ? (static_cast<u64>(nextTimeMs) * HASH_GOLDEN_64 ^ ZOBRIST_MUL_A) : 0ULL);
    }

    template <Gen G>
    [[gnu::noinline]] void step_horizon_T(
        TimePoint nextTimeMs, TimePoint prevTimeMs, u32 rId, const typename RegimeT::Entry& reg, State<Mask>& newSt
    ) noexcept {
        static_assert(G != Gen::Static, "Gen::Static is handled inline in step_next");
        constexpr bool kHasMedia = (G == Gen::Media || G == Gen::Full);
        constexpr bool kIsFull   = (G == Gen::Full);

        const auto varyingView = regime_->varying_live_bb(rId);
        if constexpr (!kHasMedia) {
            newSt.dirtyBB = varyingView;
        } else if (reg.varyingPairMask != 0u) {
            newSt.dirtyBB = varyingView - rrow(RegimeT::MediaOnly);
        } else {
            newSt.dirtyBB.clear();
        }

        if constexpr (G == Gen::Single) {
            constexpr u32 kKinematicMode = static_cast<u32>(TrackMode::Kinematic);
            if (__builtin_expect((reg.singlePairIdx >> 3u) == kKinematicMode, 1)) {
                const auto pureReady = newSt.dirtyBB & rrow(RegimeT::PureBox) & prow(PoseT::Init);
                if (__builtin_expect(pureReady == newSt.dirtyBB, 1)) {
                    eval_pure_box_varying(newSt.dirtyBB, nextTimeMs, newSt);
                } else {
                    evaluate_varying_in_horizon(1u << reg.singlePairIdx, nextTimeMs, newSt);
                }
                newSt.dirtyTransformBB = newSt.dirtyBB;
                newSt.dirtyOpacityBB   = newSt.dirtyBB;
                const bool isTextOrBg = ((reg.singlePairIdx & 7u) == static_cast<u32>(MediaType::Text)) ||
                                        ((reg.singlePairIdx & 7u) == static_cast<u32>(MediaType::Video)) ||
                                        ((reg.singlePairIdx & 7u) == static_cast<u32>(MediaType::Background));
                if (__builtin_expect(!cache_.diff.has_dirty(), 1)) {
                    if (isTextOrBg) newSt.dirtyContentBB = newSt.dirtyBB;
                    else            newSt.dirtyContentBB.clear();
                } else {
                    newSt.dirtyContentBB = isTextOrBg ? newSt.dirtyBB : Mask(newSt.dirtyBB & cache_.diff.contentSlots);
                }
                if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
                finalize_state_zobrist_keys<false>(
                    newSt, reg.baseZobrist ^ dynKey_, newSt.activeBB, nextTimeMs, reg.flags);
                return;
            }
            evaluate_varying_in_horizon(1u << reg.singlePairIdx, nextTimeMs, newSt);
        } else {
            const bool needVaryingEval = (!kHasMedia) || (reg.varyingPairMask != 0u);
            if (needVaryingEval) {
                bool handledDynOpaqueBg = false;
                if constexpr (kIsFull) {
                    if (__builtin_expect((reg.flags & REGIME_FLAG_HAS_DYN_OPAQUE_BG) != 0u &&
                                         (newSt.occludedBB.value != ~0ULL), 0)) {
                        evaluate_runtime_slots(newSt, false);
                        Key dynXor = 0ULL;
                        newSt.dirtyBB.for_each_active([this, nextTimeMs, &newSt, &dynXor](u32 slot) {
                            const Key newDelta = compute_slot_dynamic_key(slot, nextTimeMs);
                            Key& prevKey       = cache_.slotDynKey[slot];
                            if (newDelta != prevKey) {
                                dynXor  ^= (prevKey ^ newDelta);
                                prevKey  = newDelta;
                            } else {
                                newSt.dirtyBB.clear_bit(slot);
                            }
                        });
                        dynKey_ ^= dynXor;
                        handledDynOpaqueBg = true;
                    }
                }
                if (!handledDynOpaqueBg) {
                    evaluate_varying_in_horizon(reg.varyingPairMask, nextTimeMs, newSt);
                }
            }
        }

        if constexpr (kHasMedia) {
            if ((reg.flags & REGIME_FLAG_HAS_MEDIA_VARYING) != 0u) {
                const auto activeMedia = varyingView & rrow(RegimeT::MediaOnly);
                const i64 dt           = nextTimeMs - prevTimeMs;
                Key mediaXor           = 0ULL;
                auto touchMediaSlot = [this, nextTimeMs, &newSt, &mediaXor](u32 slot) noexcept {
                    assert(regime_->slots[slot].varyingProps == vary::MEDIA);
                    const Item& it     = scene_->items[slot];
                    const u64 relFrame = static_cast<u64>(nextTimeMs > it.startMs ? (nextTimeMs - it.startMs) : 0) >> 4u;
                    const u64 lo       = (relFrame << 32) | static_cast<u64>(it.resourceId);
                    const u64 hi       = (relFrame & INVALID_U16) << 48;
                    const Key newDelta = hzobrist_bijective128_to_64(slot, lo, hi);
                    Key& prevKey       = cache_.slotDynKey[slot];
                    if (newDelta != prevKey) {
                        mediaXor ^= (prevKey ^ newDelta);
                        prevKey   = newDelta;
                        newSt.dirtyBB.set_bit(slot);
                    }
                };
                if (__builtin_expect(dt == 1LL, 1)) {
                    (activeMedia & rrow(RegimeT::MediaPhaseBase, static_cast<u32>(nextTimeMs) & 15u)).for_each_active(touchMediaSlot);
                } else if (dt > 1LL && dt < 16LL) {
                    for (TimePoint t = prevTimeMs + 1LL; t <= nextTimeMs; ++t) {
                        (activeMedia & rrow(RegimeT::MediaPhaseBase, static_cast<u32>(t) & 15u)).for_each_active(touchMediaSlot);
                    }
                } else if (dt != 0LL) {
                    activeMedia.for_each_active(touchMediaSlot);
                }
                dynKey_ ^= mediaXor;
            }
        }

        if (__builtin_expect(!cache_.diff.has_dirty(), 1)) {
            newSt.dirtyTransformBB = newSt.dirtyBB & rrow(RegimeT::CachedXform);
            newSt.dirtyOpacityBB   = newSt.dirtyBB & rrow(RegimeT::CachedOpacity);
            if (regime_->hasContentDyn) newSt.dirtyContentBB = newSt.dirtyBB & rrow(RegimeT::CachedContent);
            else                        newSt.dirtyContentBB.clear();
        } else {
            newSt.dirtyTransformBB = newSt.dirtyBB & (cache_.diff.transformSlots | rrow(RegimeT::CachedXform));
            newSt.dirtyOpacityBB   = newSt.dirtyBB & (cache_.diff.opacitySlots   | rrow(RegimeT::CachedOpacity));
            newSt.dirtyContentBB   = newSt.dirtyBB & (cache_.diff.contentSlots   | rrow(RegimeT::CachedContent));
        }
        if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
        finalize_state_zobrist_keys<kIsFull>(
            newSt, reg.baseZobrist ^ dynKey_, newSt.activeBB, nextTimeMs, reg.flags);
    }

    template <bool SameTopo>
    [[gnu::noinline]] void step_transition_T(
        TimePoint nextTimeMs, u32 rId, u32 prevRegimeId, typename RegimeT::Entry& reg, State<Mask>& newSt
    ) noexcept {
        const State<Mask>* prevSt  = st_;
        const TimePoint prevTimeMs = prevSt->timeMs;
        regimeId_ = rId;

        newSt.timeMs            = nextTimeMs;
        newSt.previous          = st_;
        newSt.regimeId          = rId;
        newSt.occludedBB        = reg.opaqueTiles;
        newSt.activeVisualCount = reg.activeVisualCount;
        newSt.activeCount       = reg.activeCount;
        newSt.generation        = prevSt->generation + 1u;
        newSt.stateFlags        = (reg.flags & REGIME_FLAG_FULL_OPAQUE) ? STATE_FLAG_FULL_OPAQUE : STATE_FLAG_NONE;

        const auto currKfView = regime_->kf_bb(rId);
        timeMs_    = nextTimeMs;
        stepEpoch_ = scene_->epoch;
        st_        = &newSt;
        prow(PoseT::Ramp) &= (rrow(RegimeT::CachedIntrinsic) | currKfView);

        bool hasWarm     = false;
        bool forceStatic = false;

        using FastMask = stockcut::Mask<u64[BLOCK_COUNT]>;
        bool fastNoTail = false;
        FastMask fastEnteredOrReentered{};
        FastMask fastExited{};

        if constexpr (SameTopo) {
            if (horizonSeal_ != 0u && prevSt->horizonSeal == horizonSeal_) {
                if (newSt.horizonSeal != horizonSeal_) {
                    newSt.activeBB        = prevSt->activeBB;
                    newSt.occludedSlotsBB = prevSt->occludedSlotsBB;
                    newSt.culledSlotsBB   = prevSt->culledSlotsBB;
                    newSt.horizonSeal     = horizonSeal_;
                }
            } else {
                newSt.activeBB        = prevSt->activeBB;
                newSt.occludedSlotsBB = prevSt->occludedSlotsBB;
                newSt.culledSlotsBB   = prevSt->culledSlotsBB;
                horizonSeal_          = next_horizon_seal();
                newSt.horizonSeal     = horizonSeal_;
            }
            const bool adjacent   = (rId == prevRegimeId + 1u);
            newSt.dirtyBB = regime_->varying_live_bb(rId) |
                            ((newSt.activeBB & (adjacent ? ConstMaskView(prow(PoseT::PrevKf)) : rrow(RegimeT::CachedKf))) - newSt.culledSlotsBB);
            prow(PoseT::PrevKf) = currKfView;

            if (!newSt.dirtyBB.any()) {
                newSt.dirtyTransformBB.clear();
                newSt.dirtyOpacityBB.clear();
                newSt.dirtyContentBB.clear();
                newSt.stateFlags    |= STATE_FLAG_DIRTY_ZERO;
                const Key composed   = reg.baseZobrist ^ dynKey_;
                const Key k          = (scene_->styleCount > 0u) ? (composed ^ cache_.style.styleZobristToken) : composed;
                newSt.key            = (k != 0ULL) ? k : 1ULL;
                newSt.visualExactKey = newSt.key;
                horizonStart_        = reg.tStart;
                horizonEnd_          = reg.tEnd;
                staticKey_           = newSt.key;
                return;
            }
        } else {
            const bool styleChanged = (scene_->styleCount > 0u) ? apply_style_segment(reg.styleSegIdx) : false;
            ++regimeToken_;
            topoId_ = reg.topoId;

            newSt.activeBB        = regime_->active_bb(rId);
            newSt.occludedSlotsBB = regime_->occ_bb(rId);
            newSt.culledSlotsBB   = regime_->culled_bb(rId);

            const Mask& currActive = newSt.activeBB;
            const Mask& prevActive = prevSt->activeBB;
            hasWarm                = hasWarm_;
            fastNoTail             = __builtin_expect(!currActive.has_tail() && !prevActive.has_tail(), 1);

            if (fastNoTail) {
                const FastMask fCurr(currActive);
                const FastMask fPrev(prevActive);
                const FastMask fEntered = fCurr - fPrev;
                fastExited              = fPrev - fCurr;
                const FastMask fReenter = (FastMask(prevSt->culledSlotsBB) - FastMask(newSt.culledSlotsBB)) & fCurr;
                const FastMask fNewlyCulled = (FastMask(newSt.culledSlotsBB) - FastMask(prevSt->culledSlotsBB)) & fPrev;
                fastEnteredOrReentered  = fEntered | fReenter;
                const bool bgEdge       = ((regime_->presentTypes & (1u << static_cast<u32>(MediaType::Background))) != 0u) &&
                                          ((fEntered | fastExited) & FastMask(by_type_bb<MediaType::Background>())).any();

                FastMask fDirty = fastEnteredOrReentered | fastExited |
                                  FastMask(regime_->varying_live_bb(rId)) |
                                  ((fCurr & FastMask(prow(PoseT::PrevKf))) - FastMask(newSt.culledSlotsBB));
                prow(PoseT::PrevKf) = currKfView;
                if (__builtin_expect(hasWarm, 0)) {
                    fDirty |= FastMask(prow(PoseT::WarmDirty));
                    prow(PoseT::WarmDirty).clear();
                    hasWarm_ = false;
                }
                if (bgEdge | styleChanged) {
                    fDirty |= fCurr & FastMask(rrow(RegimeT::Drawable));
                }
                newSt.dirtyBB = fDirty;

                if (__builtin_expect(srow(SceneT::Hooked).any(), 0)) {
                    (fastExited & FastMask(srow(SceneT::Hooked))).for_each_active([this, nextTimeMs](u32 s) {
                        fire_hook(s, HK_EXIT, static_cast<double>(nextTimeMs));
                    });
                    (fEntered & FastMask(srow(SceneT::Hooked))).for_each_active([this, nextTimeMs](u32 s) {
                        fire_hook(s, HK_ENTER, static_cast<double>(nextTimeMs));
                    });
                }

                if (regime_->hasVaryingVisual) {
                    ((fastExited | fNewlyCulled) & FastMask(rrow(RegimeT::CachedVarying))).for_each_active([this](u32 s) {
                        dynKey_             ^= cache_.slotDynKey[s];
                        cache_.slotDynKey[s] = 0ULL;
                    });
                }
                forceStatic = (prevSt == &root_) | styleChanged | bgEdge | hasWarm;
            } else {
                const auto enteredExpr   = currActive - prevActive;
                const auto exitedExpr    = prevActive - currActive;
                const auto reenteredExpr = (prevSt->culledSlotsBB - newSt.culledSlotsBB) & currActive;
                const auto newlyCulled   = (newSt.culledSlotsBB - prevSt->culledSlotsBB) & prevActive;
                const bool bgEdge        = ((regime_->presentTypes & (1u << static_cast<u32>(MediaType::Background))) != 0u) &&
                                           ((enteredExpr | exitedExpr) & by_type_bb<MediaType::Background>()).any();

                newSt.dirtyBB = enteredExpr | exitedExpr | reenteredExpr |
                                regime_->varying_live_bb(rId) |
                                ((currActive & prow(PoseT::PrevKf)) - newSt.culledSlotsBB);
                prow(PoseT::PrevKf) = currKfView;
                if (__builtin_expect(hasWarm, 0)) {
                    newSt.dirtyBB |= prow(PoseT::WarmDirty);
                    prow(PoseT::WarmDirty).clear();
                    hasWarm_ = false;
                }
                if (bgEdge | styleChanged) {
                    newSt.dirtyBB |= currActive & rrow(RegimeT::Drawable);
                }

                if (__builtin_expect(srow(SceneT::Hooked).any(), 0)) {
                    (exitedExpr & srow(SceneT::Hooked)).for_each_active([this, nextTimeMs](u32 s) {
                        fire_hook(s, HK_EXIT, static_cast<double>(nextTimeMs));
                    });
                    (enteredExpr & srow(SceneT::Hooked)).for_each_active([this, nextTimeMs](u32 s) {
                        fire_hook(s, HK_ENTER, static_cast<double>(nextTimeMs));
                    });
                }

                if (regime_->hasVaryingVisual) {
                    ((exitedExpr | newlyCulled) & rrow(RegimeT::CachedVarying)).for_each_active([this](u32 s) {
                        dynKey_             ^= cache_.slotDynKey[s];
                        cache_.slotDynKey[s] = 0ULL;
                    });
                }
                forceStatic = (prevSt == &root_) | styleChanged | bgEdge | hasWarm;
            }
        }

        const Mask& currActive = newSt.activeBB;
        evaluate_runtime_slots(newSt, forceStatic);

        if (regime_->hasVaryingVisual) {
            const auto dynVisMask = (currActive - newSt.culledSlotsBB) & newSt.dirtyBB & rrow(RegimeT::CachedVarying);
            if (dynVisMask.any()) {
                Key dynXor = 0ULL;
                dynVisMask.for_each_active([this, nextTimeMs, prevTimeMs, hasWarm, &dynXor](u32 s) noexcept {
                    const Item& it = scene_->items[s];
                    const auto& sl = regime_->slots[s];
                    if (it.type == MediaType::Video) {
                        const bool allowBucketSkip = SameTopo ? true : !hasWarm;
                        if (allowBucketSkip && sl.varyingProps == vary::MEDIA && cache_.slotDynKey[s] != 0ULL) {
                            const TimePoint startMs = it.startMs;
                            const u64 curBucket  = static_cast<u64>(nextTimeMs > startMs ? (nextTimeMs - startMs) : 0) >> 4u;
                            const u64 prevBucket = static_cast<u64>(prevTimeMs > startMs ? (prevTimeMs - startMs) : 0) >> 4u;
                            if (curBucket == prevBucket) return;
                        }
                    }
                    const Key d  = compute_slot_dynamic_key(s, nextTimeMs);
                    Key& prevKey = cache_.slotDynKey[s];
                    if (d != prevKey) {
                        dynXor  ^= (prevKey ^ d);
                        prevKey  = d;
                    }
                });
                dynKey_ ^= dynXor;
            }
        }

        if constexpr (!SameTopo) {
            if (hasWarm) {
                Key baseSum = 0ULL;
                (currActive & rrow(RegimeT::Visual)).for_each_active([this, &baseSum](u32 s) {
                    baseSum ^= regime_->slots[s].staticKey;
                });
                reg.baseZobrist = baseSum;
            }
        }

        const bool noDiff = __builtin_expect(!cache_.diff.has_dirty(), 1);
        if constexpr (SameTopo) {
            if (noDiff) {
                newSt.dirtyTransformBB = newSt.dirtyBB & rrow(RegimeT::CachedXform);
                newSt.dirtyOpacityBB   = newSt.dirtyBB & rrow(RegimeT::CachedOpacity);
                if (regime_->hasContentDyn) newSt.dirtyContentBB = newSt.dirtyBB & rrow(RegimeT::CachedContent);
                else                        newSt.dirtyContentBB.clear();
            } else {
                newSt.dirtyTransformBB = newSt.dirtyBB & (cache_.diff.transformSlots | rrow(RegimeT::CachedXform));
                newSt.dirtyOpacityBB   = newSt.dirtyBB & (cache_.diff.opacitySlots   | rrow(RegimeT::CachedOpacity));
                newSt.dirtyContentBB   = newSt.dirtyBB & (cache_.diff.contentSlots   | rrow(RegimeT::CachedContent));
            }
            newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
        } else if (fastNoTail) {
            const FastMask fDirty(newSt.dirtyBB);
            if (noDiff) {
                newSt.dirtyTransformBB = (fDirty & FastMask(rrow(RegimeT::CachedXform)))   | fastEnteredOrReentered;
                newSt.dirtyOpacityBB   = (fDirty & FastMask(rrow(RegimeT::CachedOpacity))) | fastEnteredOrReentered;
                if (regime_->hasContentDyn) {
                    newSt.dirtyContentBB = (fDirty & FastMask(rrow(RegimeT::CachedContent))) | fastEnteredOrReentered | fastExited;
                } else {
                    newSt.dirtyContentBB = fastEnteredOrReentered | fastExited;
                }
            } else {
                newSt.dirtyTransformBB = (fDirty & (FastMask(cache_.diff.transformSlots) | FastMask(rrow(RegimeT::CachedXform))))   | fastEnteredOrReentered;
                newSt.dirtyOpacityBB   = (fDirty & (FastMask(cache_.diff.opacitySlots)   | FastMask(rrow(RegimeT::CachedOpacity)))) | fastEnteredOrReentered;
                newSt.dirtyContentBB   = (fDirty & (FastMask(cache_.diff.contentSlots)   | FastMask(rrow(RegimeT::CachedContent)))) | fastEnteredOrReentered | fastExited;
            }
            if (fDirty.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
        } else {
            const Mask& prevActive = prevSt->activeBB;
            const auto enteredOrReentered = (currActive - prevActive) |
                                            ((prevSt->culledSlotsBB - newSt.culledSlotsBB) & currActive);
            const auto exitedExpr = prevActive - currActive;
            if (noDiff) {
                newSt.dirtyTransformBB = (newSt.dirtyBB & rrow(RegimeT::CachedXform))   | enteredOrReentered;
                newSt.dirtyOpacityBB   = (newSt.dirtyBB & rrow(RegimeT::CachedOpacity)) | enteredOrReentered;
                if (regime_->hasContentDyn) {
                    newSt.dirtyContentBB = (newSt.dirtyBB & rrow(RegimeT::CachedContent)) | enteredOrReentered | exitedExpr;
                } else {
                    newSt.dirtyContentBB = enteredOrReentered | exitedExpr;
                }
            } else {
                newSt.dirtyTransformBB = (newSt.dirtyBB & (cache_.diff.transformSlots | rrow(RegimeT::CachedXform)))   | enteredOrReentered;
                newSt.dirtyOpacityBB   = (newSt.dirtyBB & (cache_.diff.opacitySlots   | rrow(RegimeT::CachedOpacity))) | enteredOrReentered;
                newSt.dirtyContentBB   = (newSt.dirtyBB & (cache_.diff.contentSlots   | rrow(RegimeT::CachedContent))) | enteredOrReentered | exitedExpr;
            }
            if (newSt.dirtyBB.any()) newSt.stateFlags |= STATE_FLAG_HAS_DIRTY;
        }

        if (scene_->styleCount > 0u) {
            finalize_state_zobrist_keys<true>(newSt, reg.baseZobrist ^ dynKey_, currActive, nextTimeMs, reg.flags);
        } else {
            finalize_state_zobrist_keys<false>(newSt, reg.baseZobrist ^ dynKey_, currActive, nextTimeMs, reg.flags);
        }

        if constexpr (!SameTopo) {
            horizonSeal_      = next_horizon_seal();
            newSt.horizonSeal = horizonSeal_;
        }
        horizonStart_ = reg.tStart;
        horizonEnd_   = reg.tEnd;
        staticKey_    = newSt.key;
    }

    [[gnu::noinline]] void step_transition_cold(TimePoint nextTimeMs, State<Mask>& newSt) noexcept {
        if (__builtin_expect(regime_->dirty, 0)) {
            rebuild_temporal_index();
        }
        const u32 prevRegimeId       = regimeId_;
        const u32 rId                = regime_->find(nextTimeMs, prevRegimeId);
        typename RegimeT::Entry& reg = regime_->entry(rId);
        if (!hasWarm_ && (reg.topoId == topoId_)) {
            step_transition_T<true>(nextTimeMs, rId, prevRegimeId, reg, newSt);
        } else {
            step_transition_T<false>(nextTimeMs, rId, prevRegimeId, reg, newSt);
        }
    }
};

Scene<>&    timeline_scene() noexcept;
Regime<>&   timeline_regime() noexcept;
Position<>& timeline_position() noexcept;
void        timeline_position_reset();
u32         timeline_position_reset_epoch() noexcept;
State<>*    timeline_position_alloc_state();
State<>*    timeline_position_advance(TimePoint t);

} // namespace stockcut
