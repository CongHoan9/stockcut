// ============================================================================
// native/timeline/scene.h
// CoreEngine - Cold Authoring SSOT & Contiguous Track/Arena Store (Scene<Mask>)
// ----------------------------------------------------------------------------
// Single-Noun Architecture:
//   - Item         : Per-slot authoring header (64B = 1 L1 cacheline)
//   - Present      : 24B WASM presentation descriptor
//   - Style        : Temporal style override rule + Style::Env active state
//   - Scene<Mask>  : Cold authoring SSOT, 1 flat Track pool (Scene::Span),
//                    1 Mask::Bank (Scene::Bit), monotonic stamp[], 9 Arenas
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/consts.h"
#include "../core/ds.h"
#include "../core/mask.h"
#include "../core/concepts.h"
#include "../core/calc.h"
#include "../geom/rect.h"
#include "../geom/spatial.h"
#include "../geom/path.h"
#include "../geom/curve.h"
#include "../audio/script.h"
#include "../property/surface.h"
#include "../property/planes.h"
#include "../property/box.h"
#include "../property/color.h"
#include "../property/props.h"
#include "../property/block.h"
#include "../property/media.h"
#include "../property/text.h"
#include "../property/bass.h"
#include "../text/flow.h"
#include "../effect/arena.h"
#include "../effect/monoid.h"
#include "../render/spec.h"
#include "group.h"
#include <cstring>

namespace stockcut {

constexpr float  FULL_CIRCLE_DEG_F32 = 360.0f;
constexpr float  INV_360_F32         = 1.0f / FULL_CIRCLE_DEG_F32;
constexpr double MS_PER_SECOND_F64   = 1000.0;
constexpr float  INV_MS_PER_SEC_F32  = 0.001f;

[[nodiscard]] [[gnu::always_inline]] inline float fast_fmod360(float angle) noexcept {
    return angle - __builtin_floorf(angle * INV_360_F32) * FULL_CIRCLE_DEG_F32;
}

using EasingFn = float (*)(float) noexcept;
inline constexpr MultiArray<EasingFn, EASING_CURVE_NB> kEasingTable{{
    &eval_quad_easing<EasingCurve::Linear, float>,
    &eval_quad_easing<EasingCurve::EaseIn, float>,
    &eval_quad_easing<EasingCurve::EaseOut, float>,
    &eval_quad_easing<EasingCurve::EaseInOut, float>,
}};

constexpr u16 media_opcode(MediaType t) noexcept {
    constexpr MultiArray<u16, MEDIA_TYPE_NB> kOpCodeLut = {{
        CMD_NOP,        // 0: None / Root
        CMD_DRAW_RECT,  // 1: Background
        CMD_DRAW_VIDEO, // 2: Video
        CMD_DRAW_IMAGE, // 3: Image
        CMD_DRAW_PATH,  // 4: Path
        CMD_DRAW_TEXT,  // 5: Text
        CMD_NOP         // 6: Audio
    }};
    const u32 idx = static_cast<u32>(t);
    return (idx < MEDIA_TYPE_NB) ? kOpCodeLut[idx] : CMD_NOP;
}

template <MediaType Type>
struct MediaTraits {
    using CtrlT = typename CtrlOf<Type>::type;
    static constexpr MediaType kType         = Type;
    static constexpr u32       kTypeIdx      = static_cast<u32>(Type);
    static constexpr bool      kIsVisual     = (Type != MediaType::None) && CtrlT::kSpatial;
    static constexpr bool      kIsText       = (CtrlT::kKind == Kind::Text);
    static constexpr bool      kIsBackground = (CtrlT::kKind == Kind::Bg);
    static constexpr bool      kIsImage      = (CtrlT::kKind == Kind::Image);
    static constexpr bool      kIsVideo      = (CtrlT::kKind == Kind::Video);
    static constexpr bool      kIsPath       = (CtrlT::kKind == Kind::Path);
    static constexpr bool      kIsAudio      = (CtrlT::kKind == Kind::Audio);
    static constexpr bool      kIsContinuous = CtrlT::kContinuous;
    static constexpr u16       kOpCode       = media_opcode(Type);
};

template <u32 Idx = 1u, typename Fn>
[[gnu::always_inline]] constexpr decltype(auto) visit_media_type(MediaType t, Fn&& fn) noexcept {
    if constexpr (Idx >= MEDIA_TYPE_NB) {
        return fn(std::integral_constant<MediaType, MediaType::None>{});
    } else {
        if (static_cast<u32>(t) == Idx) {
            return fn(std::integral_constant<MediaType, static_cast<MediaType>(Idx)>{});
        }
        return visit_media_type<Idx + 1u>(t, static_cast<Fn&&>(fn));
    }
}

static_assert(MEDIA_TYPE_NB == 7u && TRACK_MODE_NB == 4u, "MediaType/TrackMode contract");
static_assert(path_reg::EFFECTIVE_STROKE_W == text_reg::STROKE_WIDTH, "Path & Text stroke width share reg 12");
static_assert(path_reg::EFFECTIVE_FILL_COL == text_reg::COLOR,        "Path & Text fill color share reg 16");
static_assert(path_reg::EFFECTIVE_STROKE_C == text_reg::STROKE_COLOR, "Path & Text stroke color share reg 17");

struct alignas(64) Item {
    u32       uid;        // 0..3
    MediaType type;       // 4..5
    u8        tier;       // 6
    u8        flags;      // 7
    TimePoint startMs;    // 8..15
    TimePoint endMs;      // 16..23
    float     baseW;      // 24..27
    float     baseH;      // 28..31
    float     spinSpeed;  // 32..35
    float     reserved0;  // 36..39
    float     volume;     // 40..43
    i32       zIndex;     // 44..47
    u32       resourceId; // 48..51
    float     baseX;      // 52..55
    float     baseY;      // 56..59
    float     rotateDeg;  // 60..63
};
static_assert(law::Aligned<Item> && sizeof(Item) == 64, "Item must be 64 bytes (1 L1 cacheline)");
using TimelineItem = Item;

struct Present {
    u32   renderTier;
    u32   flags;
    u32   maskHandle;
    float rotateDeg;
    float spinSpeed;
    float volume;
};
static_assert(sizeof(Present) == 24);

struct alignas(64) Style {
    struct alignas(64) Env {
        TimePoint currentStartMs     = -1;
        TimePoint currentEndMs       = -1;
        u32       activeSegmentIndex = INVALID_U32;
        u16       activeTypesMask    = 0u;
        Key       styleZobristToken  = 0ULL;
        MultiArray<float, MEDIA_TYPE_NB>                            opacityMul;
        MultiArray<TextBlock, MEDIA_TYPE_NB>                        targets;
        MultiArray<Mask<u64[TextBlock::kRegBlocks]>, MEDIA_TYPE_NB> importantReg;
        MultiArray<u64, MEDIA_TYPE_NB>                              bitMask;
        MultiArray<u64, MEDIA_TYPE_NB>                              importantBits;

        inline void clear() noexcept {
            currentStartMs     = -1;
            currentEndMs       = -1;
            activeSegmentIndex = INVALID_U32;
            activeTypesMask    = 0u;
            styleZobristToken  = 0ULL;
            for (u32 i = 0u; i < MEDIA_TYPE_NB; ++i) {
                opacityMul[i] = 1.0f;
                targets[i].clear();
                targets[i].set_value<text_reg::OPACITY>(1.0f);
                targets[i].set_value<text_reg::LINE_HEIGHT>(static_cast<float>(DEFAULT_LINE_HEIGHT));
                targets[i].set_value<text_reg::FONT_WEIGHT>(400u);
                importantReg[i].clear();
                bitMask[i]       = 0ULL;
                importantBits[i] = 0ULL;
            }
        }
    };

    TimePoint startMs           = 0;
    TimePoint endMs             = 0;
    Key       segmentZobristKey = 0ULL;
    u16       activeTypesMask   = 0u;
    MultiArray<TextBlock, MEDIA_TYPE_NB>                        targets;
    MultiArray<Mask<u64[TextBlock::kRegBlocks]>, MEDIA_TYPE_NB> importantReg;
    MultiArray<u64, MEDIA_TYPE_NB>                              bitMask;
    MultiArray<u64, MEDIA_TYPE_NB>                              importantBits;
};
static_assert(alignof(Style) == 64 && alignof(Style::Env) == 64);

using SpatialFrame = Codec<Block<12, 1>, MediaType::Image, 0x3FFULL, 0ULL>;

[[gnu::always_inline]] inline void compose_spatial_frame(
    const SpatialFrame& sf, TextBlock& outBlock) noexcept
{
    const float ux = sf.get_value<float, 0u>() + sf.get_value<float, 4u>();
    const float uy = sf.get_value<float, 1u>() + sf.get_value<float, 5u>();
    const float uw = sf.get_value<float, 2u>();
    const float uh = sf.get_value<float, 3u>();
    const float sx = sf.get_value<float, 6u>();
    const float sy = sf.get_value<float, 7u>();
    const float ox = sf.get_value<bool, 0u, 1u>() ? sf.get_value<float, 8u>() : (sf.get_value<float, 8u>() * uw);
    const float oy = sf.get_value<bool, 1u, 1u>() ? sf.get_value<float, 9u>() : (sf.get_value<float, 9u>() * uh);
    const float x0 = ux + ox * (1.0f - sx);
    const float y0 = uy + oy * (1.0f - sy);
    outBlock.set_value<reg::X0>(Vec4f{ x0, y0, x0 + uw * sx, y0 + uh * sy });
    outBlock.set_value<reg::SCALE_X>(sx);
}

template <law::Bitset Mask = DefaultSlotMask>
struct alignas(64) Scene {
    static constexpr usize CAPACITY           = Mask::BITS;
    static constexpr usize BLOCK_COUNT        = Mask::BLOCK_COUNT;
    static constexpr usize MAX_STYLE_SEGMENTS = 32u;

    using SlotIdx   = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<CAPACITY>>;
    static constexpr u32     kSlotBits   = Mask::kIsDynamic ? 16u : kSlotBitsOf<CAPACITY>;
    static constexpr SlotIdx BG_SENTINEL = Mask::kIsDynamic ? static_cast<SlotIdx>(0xFFFFu) : static_cast<SlotIdx>(CAPACITY);

    template <typename T>
    using SlotVec   = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], CAPACITY>, MultiArray<T, CAPACITY>>;
    using Bank      = typename stockcut::Mask<u64[], BLOCK_COUNT>::Bank;
    using ViewMask  = stockcut::Mask<u64*, BLOCK_COUNT>;
    using ConstMask = stockcut::Mask<const u64*, BLOCK_COUNT>;

    // Unified Contiguous Track Range:
    //   - tracks[off .. off + cnt)        : Slot & SpatialFrame tracks
    //   - tracks[off + cnt .. off + cnt + surf) : Surface tracks
    //   - tracks[0] is permanent read-only empty sentinel Track{} -> 0-branch primary_track()!
    struct alignas(8) Span {
        u32 off  = 0u;
        u16 cnt  = 0u;
        u8  surf = 0u;
        u8  cap  = 0u;
    };
    static_assert(sizeof(Span) == 8);

    using Pivot = MultiArray<float, 2>;

    enum Bit : u32 {
        Hooked    = 0u,
        TimeHook  = 1u,
        AudioHook = 2u,
        Order     = 3u,
        NonOcc    = 4u,
        SurfAnim  = 5u,
        Decomp    = 6u,
        DynCurve  = 7u,
        Bass      = 8u,
        Origin    = 9u,
        AnimShape = 10u,
        BitCount  = 11u
    };

    u32       cap         = static_cast<u32>(CAPACITY);
    u32       topCount    = 0u;
    u32       epoch       = 1u;
    u32       topoEpoch   = 1u;
    u32       trackUsed   = 1u;
    u32       styleCount  = 0u;
    TimePoint durationMs  = 0;
    float     stageW      = DEFAULT_STAGE_WIDTH_F32;
    float     stageH      = DEFAULT_STAGE_HEIGHT_F32;

    // 1. Hot Authoring SSOT Headers (co-located in CL0/CL1 with epoch/stageW/stageH!)
    SlotVec<Item>              items;
    SlotVec<TextBlock>         blocks;
    SlotVec<u32>               stamp;
    SlotVec<Span>              spans;
    MultiArray<Track[], 64>    tracks;
    KfArena                    kf;

    // 2. Hot Frame-Gate Arenas & Masks (co-located within ~600B of Scene base -> 0 400KB stride!)
    Mask                       populated{};
    Bank                       mask{};
    Specs                      specs{};
    unit::Arena                units{};
    AudioMap                   audio{};
    alignas(64) TextBlock      rootBlock;

    // 3. Property Metadata & Ordering
    SlotVec<prop::Bits>        defProps;
    SlotVec<prop::Bits>        kfProps;
    SlotVec<prop::Bits>        impProps;
    SlotVec<u32>               impReg;
    SlotVec<u64>               impBits;
    SlotVec<i32>               orderKey;
    SlotVec<CtrlNode>          ctrls;
    CtrlNode                   rootCtrl{};
    SlotVec<BassCfg>           bass;
    Sparse<Surface>            surfaces{};
    Sparse<SpatialFrame>       spatials{};
    Sparse<Pivot>              pivots{};
    Sparse<box::BoxPad>        textPads{};

    // 4. Domain Arenas & Cold Bulk Slabs (isolated at tail so ~385KB planes/styles never pollute hot lines)
    txt::FlowArena             flows{};
    txt::StepArena             steps{};
    effect_catalog::FxArena    fx{};
    BassHitArena               hits{};
    timeline::ScopeArena<Mask> scopes{};
    path::PathArena            paths{};
    curve_path::CurveArena     curves{};
    surf::Slab                 slab{};
    Sentinel<Style, MAX_STYLE_SEGMENTS, 0, 1>     styles;
    css::Planes<limits::Timeline::MAX_HIER_SLOTS> planes{};

    Scene() noexcept {
        clear();
    }

    // O(1) In-Place Buffer Swap: preserves &scene and all sub-arena addresses (SMP workers, FlowArena&, Specs&)!
    inline void swap_with(Scene& o) noexcept {
        std::swap(cap, o.cap);
        std::swap(topCount, o.topCount);
        std::swap(epoch, o.epoch);
        std::swap(topoEpoch, o.topoEpoch);
        std::swap(trackUsed, o.trackUsed);
        const u32 maxStyles = (styleCount > o.styleCount) ? styleCount : o.styleCount;
        std::swap(styleCount, o.styleCount);
        std::swap(durationMs, o.durationMs);
        std::swap(stageW, o.stageW);
        std::swap(stageH, o.stageH);
        std::swap(items, o.items);
        std::swap(blocks, o.blocks);
        std::swap(stamp, o.stamp);
        std::swap(spans, o.spans);
        std::swap(tracks, o.tracks);
        std::swap(kf, o.kf);
        std::swap(populated, o.populated);
        std::swap(mask, o.mask);
        std::swap(specs, o.specs);
        std::swap(units, o.units);
        audio.swap_with(o.audio);
        std::swap(rootBlock, o.rootBlock);
        std::swap(defProps, o.defProps);
        std::swap(kfProps, o.kfProps);
        std::swap(impProps, o.impProps);
        std::swap(impReg, o.impReg);
        std::swap(impBits, o.impBits);
        std::swap(orderKey, o.orderKey);
        std::swap(ctrls, o.ctrls);
        std::swap(rootCtrl, o.rootCtrl);
        std::swap(bass, o.bass);
        std::swap(surfaces, o.surfaces);
        std::swap(spatials, o.spatials);
        std::swap(pivots, o.pivots);
        std::swap(textPads, o.textPads);
        std::swap(flows, o.flows);
        std::swap(steps, o.steps);
        std::swap(fx, o.fx);
        std::swap(hits, o.hits);
        std::swap(scopes, o.scopes);
        std::swap(paths, o.paths);
        std::swap(curves, o.curves);
        std::swap(slab, o.slab);
        for (u32 i = 0u; i < maxStyles && i < MAX_STYLE_SEGMENTS; ++i) {
            std::swap(styles[i], o.styles[i]);
        }
        styles[styleCount].startMs     = TIME_MAX_SENTINEL_I64;
        styles[styleCount].endMs       = TIME_MAX_SENTINEL_I64;
        o.styles[o.styleCount].startMs = TIME_MAX_SENTINEL_I64;
        o.styles[o.styleCount].endMs   = TIME_MAX_SENTINEL_I64;
        std::swap(planes, o.planes);
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 capacity_slots() const noexcept {
        if constexpr (Mask::kIsDynamic) return cap;
        else return static_cast<u32>(CAPACITY);
    }

    [[nodiscard]] [[gnu::always_inline]] inline ViewMask row(Bit b) noexcept {
        return mask[static_cast<u32>(b)];
    }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMask row(Bit b) const noexcept {
        return mask[static_cast<u32>(b)];
    }

    [[gnu::always_inline]] inline void bump_epoch() noexcept {
        if (++epoch == 0u) epoch = 1u;
    }
    [[gnu::always_inline]] inline void bump_topo() noexcept {
        if (++topoEpoch == 0u) topoEpoch = 1u;
        bump_epoch();
    }
    [[gnu::always_inline]] inline void bump_slot(u32 s) noexcept {
        u32 next = stamp[s] + 1u;
        if (next == 0u) next = 1u;
        stamp[s] = next;
        bump_epoch();
    }

    [[nodiscard]] inline TextBlock make_default_block() const noexcept {
        TextBlock b;
        b.clear();
        b.set_value(bit::VISIBLE, true);
        b.set_value(reg::X0, Rect<float>{stageW * 0.5f, stageH * 0.5f, stageW * 0.5f, stageH * 0.5f});
        b.set_value(reg::SCALE_X, 1.0f);
        b.set_value(reg::OPACITY, 1.0f);
        b.set_value(reg::ANCHOR_X, 0.5f);
        b.set_value(reg::ANCHOR_Y, 0.5f);
        b.set_value(text_reg::FONT_SIZE, static_cast<float>(DEFAULT_FONT_SIZE));
        b.set_value(text_reg::LINE_HEIGHT, static_cast<float>(DEFAULT_LINE_HEIGHT));
        b.set_value(reg::COLOR, RGBA_OPAQUE_WHITE);
        b.set_value(reg::STROKE_COLOR, RGBA_OPAQUE_BLACK);
        b.set_value(text_reg::FONT_WEIGHT, 400u);
        b.template set_value<text_bit::LINE_COUNT_BASE, 8>(1u);
        return b;
    }

    // Single Authoring Spatial SSOT Synchronizer: writes canonical AABB + rotateDeg via Block::set_value
    inline void sync_spatial_block(u32 s) noexcept {
        const Item& it = items[s];
        if (it.type == MediaType::Audio || it.type == MediaType::None) return;
        TextBlock& blk = blocks[s];
        blk.set_value<reg::X0>(Vec4f{ it.baseX, it.baseY, it.baseX + it.baseW, it.baseY + it.baseH });
        blk.set_value<reg::ROTATE_DEG>(it.rotateDeg);
    }

    inline void ensure_track_pool(u32 needed) noexcept {
        if (needed <= tracks.capacity()) return;
        u32 nc = tracks.capacity() ? tracks.capacity() : 64u;
        while (nc < needed) nc <<= 1u;
        tracks.ensure_zeroed(nc);
        tracks[0] = Track{};
    }

    [[gnu::always_inline]] inline void ensure_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > cap || items.capacity() < cap) [[unlikely]] {
                grow(needed);
            }
        }
    }

    [[gnu::noinline]] void grow(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            const u32 oldCap = (items.capacity() >= cap) ? cap : 0u;
            u32 newCap = (oldCap > 0u) ? oldCap : static_cast<u32>(CAPACITY);
            while (newCap < needed) newCap <<= 1u;
            newCap = (newCap + 63u) & ~63u;
            if (newCap > 65536u) newCap = 65536u;

            items.ensure_zeroed(newCap);
            blocks.ensure_zeroed(newCap);
            stamp.ensure_zeroed(newCap);
            spans.ensure_zeroed(newCap);
            defProps.ensure_zeroed(newCap);
            kfProps.ensure_zeroed(newCap);
            impProps.ensure_zeroed(newCap);
            impReg.ensure_zeroed(newCap);
            impBits.ensure_zeroed(newCap);
            orderKey.ensure_zeroed(newCap);
            ctrls.ensure_zeroed(newCap);
            bass.ensure_zeroed(newCap);
            surfaces.sync_slots(newCap);
            spatials.sync_slots(newCap);
            pivots.sync_slots(newCap);
            mask.reshape(static_cast<u32>(BitCount), (newCap + 63u) >> 6);

            const TextBlock defBlk = make_default_block();
            for (u32 i = oldCap; i < newCap; ++i) {
                items[i].type = MediaType::None;
                blocks[i]     = defBlk;
                stamp[i]      = 1u;
                spans[i]      = Span{};
                orderKey[i]   = 0;
                cn::init(ctrls[i]);
                bass[i].clear();
            }
            cap = newCap;
        }
    }

    void clear_styles() noexcept {
        styleCount        = 0u;
        styles[0].startMs = TIME_MAX_SENTINEL_I64;
        styles[0].endMs   = TIME_MAX_SENTINEL_I64;
        bump_topo();
    }

    void add_style(
        TimePoint startMs,
        TimePoint endMs,
        const TextBlock* inTargets,
        u16 typesMask,
        Key zobrist,
        const stockcut::Mask<u64[TextBlock::kRegBlocks]>* inImportantReg = nullptr,
        const u64* inBitMask = nullptr,
        const u64* inImportantBits = nullptr
    ) noexcept {
        if (styleCount >= MAX_STYLE_SEGMENTS) return;
        u32 ins = styleCount;
        while (ins > 0u && styles[ins - 1u].startMs > startMs) {
            styles[ins] = styles[ins - 1u];
            --ins;
        }
        ++styleCount;
        Style& seg            = styles[ins];
        seg.startMs           = startMs;
        seg.endMs             = endMs;
        seg.segmentZobristKey = zobrist;
        seg.activeTypesMask   = typesMask;
        for (u32 i = 0u; i < MEDIA_TYPE_NB; ++i) {
            if (inTargets) seg.targets[i] = inTargets[i];
            else seg.targets[i].clear();
            if (inImportantReg) seg.importantReg[i] = inImportantReg[i];
            else seg.importantReg[i].clear();
            seg.bitMask[i]       = inBitMask ? inBitMask[i] : 0ULL;
            seg.importantBits[i] = inImportantBits ? inImportantBits[i] : 0ULL;
        }
        styles[styleCount].startMs = TIME_MAX_SENTINEL_I64;
        styles[styleCount].endMs   = TIME_MAX_SENTINEL_I64;
        bump_topo();
    }

    [[nodiscard]] inline u32 find_style(TimePoint nowMs) const noexcept {
        const Style* const base = styles.data();
        for (const Style* p = base; p->startMs <= nowMs; ++p) {
            if (nowMs < p->endMs) return static_cast<u32>(p - base);
        }
        return INVALID_U32;
    }

    void clear() noexcept {
        clear_styles();
        kf.reset_cursor();
        ensure_capacity(static_cast<u32>(CAPACITY));
        ensure_track_pool(64u);
        tracks[0] = Track{};
        trackUsed = 1u;

        const u32 capSlots  = capacity_slots();
        const u32 maskDepth = (capSlots + 63u) >> 6;
        topCount   = 0u;
        durationMs = 0;

        const TextBlock defBlk = make_default_block();
        for (u32 i = 0u; i < capSlots; ++i) {
            items[i].uid        = 0u;
            items[i].type       = MediaType::None;
            items[i].tier       = 0u;
            items[i].flags      = 0u;
            items[i].startMs    = 0;
            items[i].endMs      = 0;
            items[i].baseW      = 0.0f;
            items[i].baseH      = 0.0f;
            items[i].spinSpeed  = 0.0f;
            items[i].reserved0  = 0.0f;
            items[i].volume     = 1.0f;
            items[i].zIndex     = 0;
            items[i].resourceId = 0u;
            items[i].baseX      = 0.0f;
            items[i].baseY      = 0.0f;
            items[i].rotateDeg  = 0.0f;
            blocks[i]           = defBlk;
            stamp[i]            = 1u;
            spans[i]            = Span{};
            defProps[i].clear();
            kfProps[i].clear();
            impProps[i].clear();
            impReg[i]           = 0u;
            impBits[i]          = 0ULL;
            orderKey[i]         = 0;
            cn::init(ctrls[i]);
            bass[i].clear();
        }

        mask.reshape(static_cast<u32>(BitCount), maskDepth);
        mask.clear_all();
        populated.clear();
        surfaces.clear();
        spatials.clear();
        pivots.clear();
        textPads.clear();
        slab.clear();
        planes.reset();
        paths.reset();
        curves.clear();
        units.clear();
        specs.clear();
        flows.clear();
        steps.clear();
        fx.clear();
        hits.clear();
        scopes.clear();

        rootBlock.clear();
        rootBlock.set_value(bit::VISIBLE, true);
        rootBlock.set_value(reg::X0, Vec4f{0.0f, 0.0f, stageW, stageH});
        rootBlock.set_value(reg::SCALE_X, 1.0f);
        rootBlock.set_value(reg::OPACITY, 1.0f);
        rootBlock.set_value(reg::ANCHOR_X, 0.5f);
        rootBlock.set_value(reg::ANCHOR_Y, 0.5f);
        rootBlock.set_value(text_reg::FONT_SIZE, static_cast<float>(DEFAULT_FONT_SIZE));
        rootBlock.set_value(text_reg::LINE_HEIGHT, static_cast<float>(DEFAULT_LINE_HEIGHT));
        rootBlock.set_value(reg::COLOR, RGBA_OPAQUE_BLACK);
        rootBlock.set_value(reg::STROKE_COLOR, RGBA_OPAQUE_BLACK);
        rootBlock.set_value(text_reg::FONT_WEIGHT, 400u);

        cn::init(rootCtrl);
        cn::set_kind(rootCtrl, Kind::Panel);
        cn::set_type_id(rootCtrl, CtrlReg::get().builtin(Kind::Panel));
        rootCtrl.template set_value<cn_b::PANEL, 1>(true);
        bump_topo();
    }

    // ------------------------------------------------------------------------
    // Contiguous Flat Track Pool Operations (0 Linked Lists, 0 Sparse Heads!)
    // ------------------------------------------------------------------------
    [[nodiscard]] [[gnu::always_inline]] inline const Track& primary_track(u32 s) const noexcept {
        const Span sp = spans[s];
        return tracks[(sp.cnt != 0u) ? sp.off : 0u];
    }

    inline u32 push_track(u32 s, const Track& tr, bool isSurf) noexcept {
        if (!isSurf && tr.has_frames() && !tr.is_spatial_decomp() &&
            (tr.animRegMaskLo & text_reg::kShapeRegMask) != 0u) {
            row(AnimShape).set_bit(s);
        }
        Span& sp = spans[s];
        const u32 used = static_cast<u32>(sp.cnt) + static_cast<u32>(sp.surf);
        if (sp.cap == 0u) {
            ensure_track_pool(trackUsed + 1u);
            const u32 off = trackUsed++;
            tracks[off]   = tr;
            sp.off        = off;
            sp.cnt        = isSurf ? 0u : 1u;
            sp.surf       = isSurf ? 1u : 0u;
            sp.cap        = 1u;
            return off;
        }
        if (used >= sp.cap) {
            if (sp.off > 0u && (sp.off + sp.cap) == trackUsed && sp.cap < 255u) {
                ensure_track_pool(trackUsed + 1u);
                ++trackUsed;
                ++sp.cap;
            } else {
                const u32 newCap = (used + 2u <= 255u) ? (used + 2u) : (used + 1u);
                if (newCap > 255u && isSurf) return 0u;
                ensure_track_pool(trackUsed + newCap);
                const u32 newOff = trackUsed;
                trackUsed += newCap;
                for (u32 i = 0u; i < used; ++i) {
                    tracks[newOff + i] = tracks[sp.off + i];
                }
                sp.off = newOff;
                sp.cap = static_cast<u8>(newCap <= 255u ? newCap : 255u);
            }
        }
        if (isSurf) {
            if (sp.surf >= 255u) return 0u;
            const u32 dst = sp.off + used;
            tracks[dst]   = tr;
            ++sp.surf;
            return dst;
        }
        for (u32 i = sp.surf; i > 0u; --i) {
            tracks[sp.off + sp.cnt + i] = tracks[sp.off + sp.cnt + i - 1u];
        }
        const u32 dst = sp.off + sp.cnt;
        tracks[dst]   = tr;
        ++sp.cnt;
        return dst;
    }

    inline Track& ensure_primary_track(u32 s) noexcept {
        Span& sp = spans[s];
        if (sp.cnt != 0u) return tracks[sp.off];
        const u32 idx = push_track(s, Track{}, false);
        return tracks[idx];
    }

    inline void sync_anim_shape_bit(u32 s) noexcept {
        const Span sp = spans[s];
        bool any = false;
        for (u32 i = 0u; i < sp.cnt; ++i) {
            const Track& tk = tracks[sp.off + i];
            if (tk.has_frames() && !tk.is_spatial_decomp() &&
                (tk.animRegMaskLo & text_reg::kShapeRegMask) != 0u) {
                any = true;
                break;
            }
        }
        if (any) row(AnimShape).set_bit(s);
        else     row(AnimShape).clear_bit(s);
    }

    inline void clear_slot_tracks(u32 s) noexcept {
        Span& sp = spans[s];
        if (sp.surf == 0u) {
            sp = Span{};
        } else if (sp.cnt != 0u) {
            for (u32 i = 0u; i < sp.surf; ++i) {
                tracks[sp.off + i] = tracks[sp.off + sp.cnt + i];
            }
            sp.cnt = 0u;
        }
        spatials.erase(s);
        row(Decomp).clear_bit(s);
        row(DynCurve).clear_bit(s);
        row(AnimShape).clear_bit(s);
        bump_slot(s);
    }

    inline void clear_surf_tracks(u32 s) noexcept {
        Span& sp = spans[s];
        sp.surf = 0u;
        if (sp.cnt == 0u) sp = Span{};
        row(SurfAnim).clear_bit(s);
        bump_slot(s);
    }

    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_slot_track(u32 s, Fn&& fn) const noexcept {
        const Span sp = spans[s];
        for (u32 i = 0u; i < sp.cnt; ++i) {
            const Track& tk = tracks[sp.off + i];
            if (tk.has_frames()) fn(tk);
        }
    }

    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_slot_track_mut(u32 s, Fn&& fn) noexcept {
        const Span sp = spans[s];
        for (u32 i = 0u; i < sp.cnt; ++i) {
            Track& tk = tracks[sp.off + i];
            if (tk.has_frames()) fn(tk);
        }
    }

    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_surf_track(u32 s, Fn&& fn) const noexcept {
        const Span sp = spans[s];
        const u32 base = sp.off + sp.cnt;
        for (u32 i = 0u; i < sp.surf; ++i) {
            const Track& tk = tracks[base + i];
            if (tk.has_frames()) fn(tk);
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline i32 effective_order_key(u32 s) const noexcept {
        return row(Order).test_bit(s) ? orderKey[s] : items[s].zIndex;
    }

    inline void unlink_child(u32 childSlot) noexcept {
        assert(childSlot < capacity_slots());
        const u32 c     = childSlot;
        CtrlNode& ch    = ctrls[c];
        const u16 pSlot = cn::parent(ch);
        if (pSlot == INVALID_U16) return;
        assert(pSlot == ROOT_SLOT_SENTINEL || pSlot < capacity_slots());
        CtrlNode& par = (pSlot == ROOT_SLOT_SENTINEL) ? rootCtrl : ctrls[pSlot];
        u16 cur       = cn::first(par);
        u16 prev      = INVALID_U16;
        u32 guard     = 0u;
        const u32 lim = capacity_slots();
        while (cur != INVALID_U16 && cur < lim && guard < lim) {
            const u16 nxt = cn::next(ctrls[cur]);
            if (cur == static_cast<u16>(c)) {
                if (prev == INVALID_U16) cn::set_first(par, nxt);
                else cn::set_next(ctrls[prev], nxt);
                if (cn::last(par) == static_cast<u16>(c)) cn::set_last(par, prev);
                break;
            }
            prev = cur;
            cur  = nxt;
            ++guard;
        }
        cn::set_parent(ch, INVALID_U16);
        cn::set_next(ch, INVALID_U16);
    }

    inline CtrlNode* link_child_node(u32 parentSlot, u32 childSlot) noexcept {
        assert(childSlot < capacity_slots());
        assert(parentSlot == ROOT_SLOT_SENTINEL || parentSlot < capacity_slots());
        const u32 c = childSlot;
        if (parentSlot == c) return nullptr;
        unlink_child(c);
        CtrlNode& par = (parentSlot == ROOT_SLOT_SENTINEL) ? rootCtrl : ctrls[parentSlot];
        CtrlNode& ch  = ctrls[c];
        cn::set_parent(ch, static_cast<u16>(parentSlot));
        cn::set_next(ch, INVALID_U16);
        const u16 tail = cn::last(par);
        if (tail == INVALID_U16) {
            cn::set_first(par, static_cast<u16>(c));
            cn::set_last(par, static_cast<u16>(c));
        } else {
            cn::set_next(ctrls[tail], static_cast<u16>(c));
            cn::set_last(par, static_cast<u16>(c));
        }
        return &par;
    }

    template <typename Fn>
    inline void for_each_child(u32 parentSlot, Fn&& fn) const noexcept {
        assert(parentSlot == ROOT_SLOT_SENTINEL || parentSlot < capacity_slots());
        const CtrlNode& par = (parentSlot == ROOT_SLOT_SENTINEL) ? rootCtrl : ctrls[parentSlot];
        u16 cur             = cn::first(par);
        u32 idx             = 0u;
        const u32 lim       = capacity_slots();
        while (cur != INVALID_U16 && cur < lim && idx < lim) {
            const u16 nxt = cn::next(ctrls[cur]);
            fn(idx, cur);
            cur = nxt;
            ++idx;
        }
    }

    [[nodiscard]] inline u32 resolve_bass_hit_index(u32 slot, TimePoint nowMs) const noexcept {
        assert(slot < capacity_slots());
        const u32 s       = slot;
        const BassCfg& bp = bass[s];
        if (!bp.isBassActive || bp.colorCount == 0u) return 0u;
        const TimePoint startMs = items[s].startMs;
        if (audio.totalSamples > 0u) {
            const u32 curHit   = audio.sample_hit_index(static_cast<double>(nowMs));
            const u32 startHit = (startMs > 0) ? audio.sample_hit_index(static_cast<double>(startMs)) : 0u;
            const u32 relHit   = (curHit >= startHit) ? (curHit - startHit) : 0u;
            return relHit % bp.colorCount;
        }
        if (bp.hop <= 0.0f || bp.hitCount == 0u) return 0u;
        const u32 n        = bp.hitCount;
        const u32 curPos   = (nowMs > 0) ? static_cast<u32>((static_cast<double>(nowMs) / MS_PER_SECOND_F64) / static_cast<double>(bp.hop)) : 0u;
        const u32 startPos = (startMs > 0) ? static_cast<u32>((static_cast<double>(startMs) / MS_PER_SECOND_F64) / static_cast<double>(bp.hop)) : 0u;
        const u16* hitSlice = hits.slice(bp.hitOffset);
        if (!hitSlice) return 0u;
        const u32 curHit   = (curPos < n) ? hitSlice[curPos] : hitSlice[n - 1u];
        const u32 startHit = (startPos < n) ? hitSlice[startPos] : hitSlice[n - 1u];
        const u32 relHit   = (curHit >= startHit) ? (curHit - startHit) : 0u;
        return relHit % bp.colorCount;
    }
};

} // namespace stockcut
