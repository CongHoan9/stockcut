// ============================================================================
// native/timeline/group.h
// COMPOSITE ENTITY ALGEBRA (DIV) & SCOPED STACKING CONTEXT ARENA
// ----------------------------------------------------------------------------
// Stockfish Data-Structure-Centric C++20 Architecture (GEMINI.md Rule 7):
// - Every `div` is an atomic Composite Entity with its own isolated local Z-axis.
// - Unlimited nesting depth via stockcut::Stack<T> (memory.h) & MultiArray<T[], 0>.
// - 3-Tier Demand-Driven Compression (Single Cold-Path Contract, ZERO guessing):
//     * Tier 0 (PassThrough): 0 FBO, 0 extra pass, 0 ns hot-path eval when static!
//     * Tier 1 (PullFused):   0 FBO, 1 UnifiedPull draw (children + child FX + div FX + clip + atomic opacity).
//     * Tier 2 (IsolatedRt):  Tight AABB+Halo RT from ResourcePool<PassRenderTarget> + Stack<RenderSurfaceFrame>.
// - SSOT: GroupDesc owns static properties (baseOpacity, localBox, flags, tier);
//         GroupEval owns 64B hot evaluated state (Affine2D, worldAabb, liveSubtreeKey).
// - Strict physical cacheline layouts: GroupDesc (64B), GroupEval (64B), GroupAnimTrack (32B).
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/memory.h"
#include "../core/calc.h"
#include "../geom/rect.h"
#include "../cache/zobrist.h"
#include "bitboard.h"
#include <cassert>
#include <cmath>
#include <cstring>

namespace stockcut {
namespace timeline {

// Per-scope deterministic local ordering key (8 bytes, Cold Path tree sort).
// NEVER adds child zIndex to parent zIndex — each div owns an isolated local Z-axis!
// Compiles to a single 64-bit unsigned integer comparison (i64.lt_u).
struct LocalOrderKey {
    i32 zIndex;      // Local z-index inside the immediate enclosing scope
    u8  phase;       // 0 = Div Paint Surface, 1 = Visual / Child Div, 2 = Scoped Effect
    u8  reserved;
    u16 sourceOrder; // Authoring declaration order within the scope

    [[nodiscard]] [[gnu::always_inline]] constexpr u64 to_u64() const noexcept {
        return (static_cast<u64>(static_cast<u32>(zIndex) ^ 0x80000000u) << 32) |
               (static_cast<u64>(phase) << 24) |
               static_cast<u64>(sourceOrder);
    }

    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator<(const LocalOrderKey& o) const noexcept {
        return to_u64() < o.to_u64();
    }
};
static_assert(sizeof(LocalOrderKey) == 8);

enum GroupIsoFlags : u32 {
    GRP_ISO_NONE                   = 0u,
    GRP_ISO_HAS_FX                 = 1u << 0,  // Div has its own attached effects: [...]
    GRP_ISO_HAS_INNER_FX           = 1u << 1,  // Div contains {type:"effect"} inside inlines
    GRP_ISO_OPACITY_LT_1           = 1u << 2,  // Static or animated opacity < 1.0
    GRP_ISO_OVERLAP_CHILD          = 1u << 3,  // >= 2 direct children have overlapping AABBs
    GRP_ISO_HAS_CLIP               = 1u << 4,  // overflow:hidden / border-radius clip / mask
    GRP_ISO_NON_NORMAL_BLD         = 1u << 5,  // mix-blend-mode != Normal
    GRP_ISO_DYNAMIC_XFORM          = 1u << 6,  // Div has animated keyframes / transform / spin
    GRP_ISO_CAN_PULL_FUSE          = 1u << 7,  // Div's own FX chain is 0-halo Pull-fusable
    GRP_ISO_CHILD_ISOLATED         = 1u << 8,  // At least one descendant group is Tier 1/2
    GRP_ISO_HAS_MULTIPASS_CHILD_FX = 1u << 9,  // Descendant leaf disqualifies Tier-1 PullFused
    GRP_ISO_HAS_SHADER_CHILD       = 1u << 10  // Descendant leaf owns any GPU Spec shader (pre-baked TT guard)
};

enum GroupExtraFlags : u8 {
    GRP_EX_NONE             = 0u,
    GRP_EX_HAS_PAINT_SURF   = 1u << 0,
    GRP_EX_OVERFLOW_HIDDEN  = 1u << 1,
    GRP_EX_HAS_STATIC_XFORM = 1u << 2,
    GRP_EX_DYN_LAYOUT       = 1u << 3
};

enum class GroupExecTier : u8 {
    PassThrough = 0u, // Tier 0: 0 FBO, 0 extra pass
    PullFused   = 1u, // Tier 1: 0 FBO, 1 UnifiedPull shader (strict Cold-Path contract!)
    IsolatedRt  = 2u  // Tier 2: Bounded transient RT from ResourcePool (unlimited nesting!)
};

enum class GroupClipShape : u8 {
    None        = 0u,
    Rect        = 1u,
    RoundedRect = 2u,
    Circle      = 3u
};

// ============================================================================
// 1. GroupDesc (64 bytes = 1 L1 Cacheline — Cold/Runtime Read-Only SSOT)
// ============================================================================
struct alignas(64) GroupDesc {
    Key            staticGroupKey    = 0ULL;                        //  0.. 7 (8B)
    u32            isoFlags          = 0u;                          //  8..11 (4B)
    i32            localZIndex       = 0;                           // 12..15 (4B)
    float          localX            = 0.0f;                        // 16..19 (4B)
    float          localY            = 0.0f;                        // 20..23 (4B)
    float          localW            = 0.0f;                        // 24..27 (4B)
    float          localH            = 0.0f;                        // 28..31 (4B)
    float          borderRadiusPx    = 0.0f;                        // 32..35 (4B)
    float          baseOpacity       = 1.0f;                        // 36..39 (4B: SSOT static opacity)
    u16            groupId           = INVALID_U16;                 // 40..41 (2B: parentGroup < groupId)
    u16            parentGroup       = INVALID_U16;                 // 42..43 (2B: INVALID_U16 = Stage Root)
    u16            ownerSlot         = INVALID_U16;                 // 44..45 (2B: Spec slot for div.effects)
    u16            topLevelIndex     = 0u;                          // 46..47 (2B)
    u16            rankBegin         = 0u;                          // 48..49 (2B: Inclusive in zOrderedSlots_)
    u16            rankEnd           = 0u;                          // 50..51 (2B: Exclusive in zOrderedSlots_)
    u16            depth             = 0u;                          // 52..53 (2B)
    u16            haloPadPx         = 0u;                          // 54..55 (2B)
    u16            childGroupCount   = 0u;                          // 56..57 (2B)
    u16            directVisualCount = 0u;                          // 58..59 (2B)
    u8             blendMode         = 0u;                          // 60     (1B: stockcut::Blend)
    GroupExecTier  tier              = GroupExecTier::PassThrough;  // 61     (1B)
    GroupClipShape clipShape         = GroupClipShape::None;        // 62     (1B)
    u8             extraFlags        = 0u;                          // 63     (1B: GroupExtraFlags)

    [[nodiscard]] constexpr bool is_isolated() const noexcept {
        return tier != GroupExecTier::PassThrough;
    }
    [[nodiscard]] constexpr bool is_empty_range() const noexcept {
        return rankEnd <= rankBegin;
    }
};
static_assert(sizeof(GroupDesc) == 64 && alignof(GroupDesc) == 64,
              "GroupDesc must be exactly 64 bytes (1 L1 cacheline) with zero padding");

// ============================================================================
// 2. GroupEval (64 bytes = 1 L1 Cacheline — 60 FPS Hot Evaluated State)
// ============================================================================
struct alignas(64) GroupEval {
    Key           liveSubtreeKey   = 0ULL;                      //  0.. 7 (8B)
    Affine2D      xform            = Affine2D::identity();      //  8..31 (24B: Pixel-space Affine2D Monoid)
    Rect<float>   worldAabb        = { 0, 0, 0, 0 };            // 32..47 (16B: Viewport AABB + halo)
    float         worldOpacity     = 1.0f;                      // 48..51 (4B)
    u32           activeChildCount = 0u;                        // 52..55 (4B)
    u16           rtWidth          = 0u;                        // 56..57 (2B)
    u16           rtHeight         = 0u;                        // 58..59 (2B)
    u8            visible          = 0u;                        // 60     (1B)
    GroupExecTier effectiveTier    = GroupExecTier::PassThrough;// 61     (1B)
    u16           reserved         = 0u;                        // 62..63 (2B)
};
static_assert(sizeof(GroupEval) == 64 && alignof(GroupEval) == 64,
              "GroupEval must be exactly 64 bytes (1 L1 cacheline)");

// ============================================================================
// 2b. GroupKeyframe (32B) & GroupAnimTrack (32B = 1/2 Cacheline, 0B Padding!)
//     Allocated lazily (0 bytes when no div uses transform/keyframes/spin!)
//     SSOT: baseOpacity lives solely in GroupDesc::baseOpacity (passed in).
// ============================================================================
struct alignas(16) GroupKeyframe {
    i32   offsetMs = 0;      //  0.. 3
    float dx       = 0.0f;   //  4.. 7
    float dy       = 0.0f;   //  8..11
    float rotDeg   = 0.0f;   // 12..15
    float scaleX   = 1.0f;   // 16..19
    float scaleY   = 1.0f;   // 20..23
    float opacity  = 1.0f;   // 24..27
    u8    easing   = 0u;     // 28 (0=linear, 1=ease-in, 2=ease-out, 3=ease-in-out)
    u8    pad[3]   = {0,0,0};// 29..31
};
static_assert(sizeof(GroupKeyframe) == 32 && alignof(GroupKeyframe) == 16);

struct alignas(32) GroupAnimTrack {
    i32   startMs    = 0;     //  0.. 3
    i32   endMs      = 0;     //  4.. 7
    float baseRotDeg = 0.0f;  //  8..11
    float baseScaleX = 1.0f;  // 12..15
    float baseScaleY = 1.0f;  // 16..19
    float spinSpeed  = 0.0f;  // 20..23 (deg/sec)
    u32   kfOffset   = 0u;    // 24..27
    u16   kfCount    = 0u;    // 28..29
    u8    easing     = 0u;    // 30
    u8    hasTrack   = 0u;    // 31

    // Branchless polynomial basis matching Horner<>::bake_quad_mode bit-for-bit!
    [[nodiscard]] [[gnu::always_inline]] static inline float eval_ease(float t, u8 ease) noexcept {
        t = clamp(t, 0.0f, 1.0f);
        static constexpr MultiArray<float, 5, 3> kPoly = {{
            {{ 0.0f,  1.0f,  0.0f }}, // 0: Linear
            {{ 0.0f,  0.0f,  1.0f }}, // 1: EaseIn
            {{ 0.0f,  2.0f, -1.0f }}, // 2: EaseOut
            {{ 0.0f,  0.0f,  2.0f }}, // 3: EaseInOut low [0..0.5)
            {{-1.0f,  4.0f, -2.0f }}  // 4: EaseInOut high [0.5..1]
        }};
        const u32 mode = (ease == 3u) ? (3u + static_cast<u32>(t >= 0.5f)) : (ease & 3u);
        const auto& c = kPoly[mode];
        return (c[2] * t + c[1]) * t + c[0];
    }

    inline void sample(
        double nowMs, float baseOpacity, const GroupKeyframe* kfs,
        float& outDx, float& outDy, float& outRot,
        float& outSx, float& outSy, float& outOp
    ) const noexcept {
        outDx  = 0.0f;
        outDy  = 0.0f;
        outRot = baseRotDeg;
        outSx  = baseScaleX;
        outSy  = baseScaleY;
        outOp  = baseOpacity;

        const double elapsedMs = nowMs - static_cast<double>(startMs);
        if (kfCount > 0u) {
            assert(kfs != nullptr);
            const float relMs = static_cast<float>(elapsedMs);
            if (kfCount == 1u || relMs <= static_cast<float>(kfs[kfOffset].offsetMs)) {
                const GroupKeyframe& k = kfs[kfOffset];
                outDx = k.dx; outDy = k.dy; outRot = k.rotDeg;
                outSx = k.scaleX; outSy = k.scaleY; outOp = k.opacity;
            } else if (relMs >= static_cast<float>(kfs[kfOffset + kfCount - 1u].offsetMs)) {
                const GroupKeyframe& k = kfs[kfOffset + kfCount - 1u];
                outDx = k.dx; outDy = k.dy; outRot = k.rotDeg;
                outSx = k.scaleX; outSy = k.scaleY; outOp = k.opacity;
            } else {
                // Binary search O(log K) instead of O(K) linear scan
                u32 lo = 0u, hi = static_cast<u32>(kfCount) - 1u;
                while (lo + 1u < hi) {
                    const u32 mid = (lo + hi) >> 1u;
                    if (static_cast<float>(kfs[kfOffset + mid].offsetMs) <= relMs) lo = mid;
                    else hi = mid;
                }
                const GroupKeyframe& a = kfs[kfOffset + lo];
                const GroupKeyframe& b = kfs[kfOffset + lo + 1u];
                const float span = static_cast<float>(b.offsetMs - a.offsetMs);
                const float rawT = (span > 1e-4f) ? ((relMs - static_cast<float>(a.offsetMs)) / span) : 1.0f;
                const float t = eval_ease(rawT, a.easing ? a.easing : easing);
                outDx  = a.dx      + (b.dx      - a.dx)      * t;
                outDy  = a.dy      + (b.dy      - a.dy)      * t;
                outRot = a.rotDeg  + (b.rotDeg  - a.rotDeg)  * t;
                outSx  = a.scaleX  + (b.scaleX  - a.scaleX)  * t;
                outSy  = a.scaleY  + (b.scaleY  - a.scaleY)  * t;
                outOp  = a.opacity + (b.opacity - a.opacity) * t;
            }
        }
        if (spinSpeed != 0.0f && elapsedMs > 0.0) {
            outRot += spinSpeed * static_cast<float>(elapsedMs * 0.001);
        }
    }
};
static_assert(sizeof(GroupAnimTrack) == 32 && alignof(GroupAnimTrack) == 32,
              "GroupAnimTrack must be exactly 32 bytes (half cacheline, zero padding)");

// Cold-Path leaf descriptor enforcing strict Tier-1 PullFused contract (ZERO runtime guessing!)
struct LeafClassifyInfo {
    Rect<float> baseBox{};
    Key         fxChainKey  = 0ULL; // 0 if plain, unique Spec key if GPU shader attached
    u8          isVisual    = 0u;
    u8          canPull     = 0u;   // 1 iff provably Pull-compatible (non-text, no units, no backdrop/grid/multipass)
    u8          hasShaderFx = 0u;   // 1 iff slot owns any GPU Spec shader
    u8          needsDynTex = 0u;   // 1 iff Video / Path / sample-stage FX (uses 1 of 4 dynTex sampler2D slots)
};

// ============================================================================
// 3. ScopeArena<Mask>: Self-Contained Composite Entity Table (SSOT, Rule 7.8)
//    Zero duplicated Z-rank tables (SSOT = TimelineRuntime::zOrderedSlots_).
//    Zero hidden viewport scale state (passed explicitly from PassContext).
// ============================================================================
template <typename Mask = DefaultSlotMask>
struct ScopeArena {
    MultiArray<GroupDesc[], 0>      desc{};
    MultiArray<GroupEval[], 0>      eval{};
    MultiArray<Mask[], 0>           memberBB{};
    MultiArray<GroupAnimTrack[], 0> animTracks{};  // Lazy: 0B until a div uses transform/keyframes
    MultiArray<GroupKeyframe[], 0>  animKfs{};     // Lazy keyframe slab
    MultiArray<u16[], 0>            slotToGroup{}; // slot -> immediate enclosing groupId (or INVALID_U16)
    Mask isolatedLeafSlotsBB{};                    // O(1): slot belongs to any Tier-1 / Tier-2 group
    Key  frameDynamicKey    = 0ULL;                // Combined live Zobrist key of active dynamic/FX groups
    u32  groupCount         = 0u;
    u32  animKfCount        = 0u;
    u32  slotCount          = 0u;
    u32  maxDepth           = 0u;
    u32  epoch              = 0u;
    u8   hasAnyIsolatedGroup = 0u;
    u8   hasAnyDynamicGroup  = 0u;
    u8   anyDynamicVisible   = 0u;
    u8   anyFxVisible        = 0u;

    inline void clear() noexcept {
        for (u32 g = 0u; g < groupCount; ++g) {
            memberBB[g].clear();
        }
        isolatedLeafSlotsBB.clear();
        frameDynamicKey     = 0ULL;
        groupCount          = 0u;
        animKfCount         = 0u;
        slotCount           = 0u;
        maxDepth            = 0u;
        hasAnyIsolatedGroup = 0u;
        hasAnyDynamicGroup  = 0u;
        anyDynamicVisible   = 0u;
        anyFxVisible        = 0u;
        ++epoch;
    }

    inline void ensure_groups(u32 needed) noexcept {
        if (needed > desc.capacity()) [[unlikely]] {
            const u32 oldCap = desc.capacity();
            desc.ensure_capacity(needed, GroupDesc{});
            eval.ensure_capacity(needed, GroupEval{});
            memberBB.ensure_capacity(needed, Mask{});
            if (animTracks.capacity() > 0u) {
                animTracks.ensure_capacity(needed, GroupAnimTrack{});
            }
            for (u32 i = oldCap; i < memberBB.capacity(); ++i) {
                memberBB[i].clear();
            }
        }
    }

    inline void ensure_anim_tracks(u32 needed) noexcept {
        if (needed > animTracks.capacity()) [[unlikely]] {
            animTracks.ensure_capacity(max(needed, desc.capacity()), GroupAnimTrack{});
        }
    }

    inline void set_group_anim(u16 groupId, const GroupAnimTrack& tr) noexcept {
        assert(groupId < groupCount);
        ensure_anim_tracks(static_cast<u32>(groupId) + 1u);
        animTracks[groupId] = tr;
        animTracks[groupId].hasTrack = 1u;
        hasAnyDynamicGroup = 1u;
    }

    inline u32 add_group_keyframe(const GroupKeyframe& kf) noexcept {
        const u32 idx = animKfCount++;
        if (animKfCount > animKfs.capacity()) [[unlikely]] {
            animKfs.ensure_capacity(animKfCount, GroupKeyframe{});
        }
        animKfs[idx] = kf;
        return idx;
    }

    inline void ensure_slots(u32 needed) noexcept {
        if (needed > slotToGroup.capacity()) [[unlikely]] {
            slotToGroup.ensure_capacity(needed, INVALID_U16);
        }
    }

    inline u16 add_group(const GroupDesc& d) noexcept {
        const u16 id = static_cast<u16>(groupCount++);
        ensure_groups(groupCount);
        desc[id] = d;
        desc[id].groupId = id;
        desc[id].rankBegin = 0u;
        desc[id].rankEnd = 0u;
        desc[id].childGroupCount = 0u;
        desc[id].directVisualCount = 0u;
        eval[id] = GroupEval{};
        memberBB[id].clear();
        if (animTracks.capacity() > id) {
            animTracks[id] = GroupAnimTrack{};
        }
        if (d.depth > maxDepth) maxDepth = d.depth;
        if (d.parentGroup != INVALID_U16) {
            assert(d.parentGroup < id); // Topological invariant: parentGroup < childGroup!
            desc[d.parentGroup].childGroupCount++;
        }
        return id;
    }

    inline void bind_slot(u32 slot, u16 groupId, u16 zRank, bool isVisualLeaf) noexcept {
        ensure_slots(slot + 1u);
        if (slot + 1u > slotCount) slotCount = slot + 1u;
        slotToGroup[slot] = groupId;

        // Propagate slot membership & exact contiguous [rankBegin, rankEnd) up all ancestors
        u16 g = groupId;
        bool direct = true;
        while (g != INVALID_U16) {
            assert(g < groupCount);
            memberBB[g].set_bit(slot);
            GroupDesc& gd = desc[g];
            if (gd.rankEnd <= gd.rankBegin) {
                gd.rankBegin = zRank;
                gd.rankEnd   = static_cast<u16>(zRank + 1u);
            } else {
                if (zRank < gd.rankBegin) gd.rankBegin = zRank;
                if (static_cast<u16>(zRank + 1u) > gd.rankEnd) gd.rankEnd = static_cast<u16>(zRank + 1u);
            }
            if (direct && isVisualLeaf) {
                gd.directVisualCount++;
            }
            direct = false;
            g = gd.parentGroup;
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline u16 group_of(u32 slot) const noexcept {
        return (slot < slotToGroup.capacity()) ? slotToGroup[slot] : INVALID_U16;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_slot_in_group(u32 slot, u16 groupId) const noexcept {
        assert(groupId < groupCount);
        return memberBB[groupId].test_bit(slot);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_slot_in_isolated_group(u32 slot) const noexcept {
        return isolatedLeafSlotsBB.test_bit(slot);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_groups() const noexcept { return groupCount > 0u; }

    // 0-ns Hot-Path Bypass Gate: static Tier-0 scenes (e.g. Hotel Room) skip evaluate_groups completely!
    [[nodiscard]] [[gnu::always_inline]] inline bool needs_frame_eval() const noexcept {
        return (hasAnyIsolatedGroup | hasAnyDynamicGroup) != 0u;
    }

    // Pure Algebraic 3-Tier Classifier (Bottom-Up Topological Sweep — Unlimited Depth, O(G)!)
    // Enforces STRICT Cold-Path Tier-1 (PullFused) contract -> ZERO runtime guessing / fallback!
    template <typename InspectLeafFn>
    inline void classify_all_tiers(InspectLeafFn&& inspectLeaf) noexcept {
        hasAnyIsolatedGroup = 0u;
        hasAnyDynamicGroup  = 0u;
        isolatedLeafSlotsBB.clear();
        if (groupCount == 0u) return;

        for (u32 g = 0u; g < groupCount; ++g) {
            desc[g].isoFlags &= ~(GRP_ISO_OVERLAP_CHILD | GRP_ISO_CHILD_ISOLATED |
                                  GRP_ISO_HAS_MULTIPASS_CHILD_FX | GRP_ISO_HAS_SHADER_CHILD);
        }

        // Bottom-up pass: guarantees every child group is classified BEFORE its parent!
        for (i32 gi = static_cast<i32>(groupCount) - 1; gi >= 0; --gi) {
            const u32 g = static_cast<u32>(gi);
            GroupDesc& gd = desc[g];

            if ((gd.isoFlags & GRP_ISO_DYNAMIC_XFORM) != 0u ||
                (gd.extraFlags & GRP_EX_HAS_STATIC_XFORM) != 0u) {
                hasAnyDynamicGroup = 1u;
            }

            if (gd.is_empty_range()) {
                gd.tier = GroupExecTier::PassThrough;
                continue;
            }

            const u32 memberCnt = memberBB[g].popcount();
            u32 visualLeafCnt = 0u;
            u32 dynTexLeafCnt = 0u;
            bool allLeavesPullOk = true;
            bool anyShaderChild = false;
            const bool needOverlapTest = ((gd.isoFlags & GRP_ISO_OPACITY_LT_1) != 0u);
            MultiArray<Rect<float>, 32> sampleBoxes{};
            MultiArray<Key, 4> distinctFxKeys{};
            u32 boxCnt = 0u;
            u32 distinctFxCnt = 0u;
            bool overlapFound = false;

            memberBB[g].for_each_active([&](u32 s) noexcept {
                if (s == gd.ownerSlot) return;
                LeafClassifyInfo info{};
                inspectLeaf(s, info);
                if (!info.isVisual) return;
                ++visualLeafCnt;
                if (info.hasShaderFx) anyShaderChild = true;
                if (!info.canPull) allLeavesPullOk = false;
                if (info.needsDynTex) ++dynTexLeafCnt;
                if (info.fxChainKey != 0ULL && allLeavesPullOk) {
                    bool seen = false;
                    for (u32 k = 0u; k < distinctFxCnt; ++k) {
                        if (distinctFxKeys[k] == info.fxChainKey) { seen = true; break; }
                    }
                    if (!seen) {
                        if (distinctFxCnt < 4u) distinctFxKeys[distinctFxCnt++] = info.fxChainKey;
                        else allLeavesPullOk = false; // Exceeds PULL_MAX_ITEM_CHAINS (4)
                    }
                }
                if (needOverlapTest && !overlapFound) {
                    if (boxCnt >= 32u) {
                        overlapFound = true;
                    } else {
                        const Rect<float>& bx = info.baseBox;
                        for (u32 bi = 0u; bi < boxCnt; ++bi) {
                            const Rect<float>& o = sampleBoxes[bi];
                            if (bx.x0 < o.x1 && bx.x1 > o.x0 && bx.y0 < o.y1 && bx.y1 > o.y0) {
                                overlapFound = true;
                                break;
                            }
                        }
                        sampleBoxes[boxCnt++] = bx;
                    }
                }
            });

            if (overlapFound) gd.isoFlags |= GRP_ISO_OVERLAP_CHILD;
            if (!allLeavesPullOk || dynTexLeafCnt > 4u) gd.isoFlags |= GRP_ISO_HAS_MULTIPASS_CHILD_FX;
            if (anyShaderChild) gd.isoFlags |= GRP_ISO_HAS_SHADER_CHILD;

            const u32 f = gd.isoFlags;
            const bool needsOpacityIso = ((f & GRP_ISO_OPACITY_LT_1) != 0u) && ((f & GRP_ISO_OVERLAP_CHILD) != 0u);
            const bool needsIso =
                ((f & (GRP_ISO_HAS_FX | GRP_ISO_HAS_INNER_FX | GRP_ISO_HAS_CLIP | GRP_ISO_NON_NORMAL_BLD)) != 0u) ||
                needsOpacityIso;

            if (!needsIso) {
                gd.tier = GroupExecTier::PassThrough;
            } else {
                const bool hasOwnFx = (f & GRP_ISO_HAS_FX) != 0u;
                const bool ownFxPullOk = !hasOwnFx || ((f & GRP_ISO_CAN_PULL_FUSE) != 0u);
                const bool hasXform = ((f & GRP_ISO_DYNAMIC_XFORM) != 0u) ||
                                      ((gd.extraFlags & GRP_EX_HAS_STATIC_XFORM) != 0u);
                const bool canPull =
                    ownFxPullOk &&
                    !hasXform &&
                    ((f & GRP_ISO_HAS_INNER_FX) == 0u) &&
                    ((f & GRP_ISO_CHILD_ISOLATED) == 0u) &&
                    ((f & GRP_ISO_HAS_MULTIPASS_CHILD_FX) == 0u) &&
                    ((f & GRP_ISO_HAS_CLIP) == 0u ||
                     gd.clipShape == GroupClipShape::Rect ||
                     gd.clipShape == GroupClipShape::RoundedRect ||
                     gd.clipShape == GroupClipShape::Circle) &&
                    (visualLeafCnt > 0u && visualLeafCnt <= 16u) &&
                    (memberCnt <= 32u);

                gd.tier = canPull ? GroupExecTier::PullFused : GroupExecTier::IsolatedRt;
                hasAnyIsolatedGroup = 1u;
                isolatedLeafSlotsBB |= memberBB[g];
            }

            if (gd.parentGroup != INVALID_U16) {
                assert(gd.parentGroup < g);
                if (gd.tier != GroupExecTier::PassThrough) {
                    desc[gd.parentGroup].isoFlags |= GRP_ISO_CHILD_ISOLATED;
                }
                if ((gd.isoFlags & GRP_ISO_HAS_MULTIPASS_CHILD_FX) != 0u) {
                    desc[gd.parentGroup].isoFlags |= GRP_ISO_HAS_MULTIPASS_CHILD_FX;
                }
                if ((gd.isoFlags & GRP_ISO_HAS_SHADER_CHILD) != 0u) {
                    desc[gd.parentGroup].isoFlags |= GRP_ISO_HAS_SHADER_CHILD;
                }
            }
        }
        ++epoch;
    }

    // 1-Pass Top-Down Transform/Opacity + Tight AABB + Live Subtree Zobrist Evaluator (60 FPS Hot Path!)
    // Called ONLY when needs_frame_eval() == true (0 ns on static Tier-0 scenes!).
    // Tier-0 PassThrough groups skip AABB/RT math completely!
    template <typename LeafBoxFn, typename LeafHashFn>
    inline void evaluate_groups(
        double nowMs,
        const Mask& activeVisualBB,
        u32 stageW,
        u32 stageH,
        float scaleX,
        float scaleY,
        LeafBoxFn&& getLiveLeafBox,
        LeafHashFn&& getLiveLeafHash
    ) noexcept {
        frameDynamicKey   = 0ULL;
        anyDynamicVisible = 0u;
        anyFxVisible      = 0u;
        if (groupCount == 0u) return;

        const float fW = static_cast<float>(stageW);
        const float fH = static_cast<float>(stageH);
        const float scaleMax = max(scaleX, scaleY);

        for (u32 g = 0u; g < groupCount; ++g) {
            const GroupDesc& gd = desc[g];
            GroupEval& ge = eval[g];
            ge.effectiveTier = gd.tier;

            float dx = 0.0f, dy = 0.0f, rotDeg = 0.0f, sx = 1.0f, sy = 1.0f, op = gd.baseOpacity;
            if (g < animTracks.capacity() && animTracks[g].hasTrack != 0u) {
                animTracks[g].sample(nowMs, gd.baseOpacity, animKfs.data(), dx, dy, rotDeg, sx, sy, op);
            }

            const float locX = gd.localX * scaleX;
            const float locY = gd.localY * scaleY;
            const float locW = gd.localW * scaleX;
            const float locH = gd.localH * scaleY;

            const bool isLocalId =
                (__builtin_fabsf(dx) < 1e-4f) & (__builtin_fabsf(dy) < 1e-4f) &
                (__builtin_fabsf(rotDeg) < 1e-4f) &
                (__builtin_fabsf(sx - 1.0f) < 1e-5f) & (__builtin_fabsf(sy - 1.0f) < 1e-5f);
            const Affine2D localM = isLocalId
                ? Affine2D::identity()
                : Affine2D::make_trs(locX + locW * 0.5f, locY + locH * 0.5f, rotDeg, sx, sy, dx * scaleX, dy * scaleY);

            // Inherit transform ONLY from PassThrough ancestors (Isolated ancestors apply their own
            // matrix at EndGroup composite time, keeping nested RT pixels 100% crisp!).
            const u16 p = gd.parentGroup;
            if (p != INVALID_U16 && desc[p].tier == GroupExecTier::PassThrough) {
                assert(p < g);
                ge.xform = eval[p].xform.compose(localM);
                ge.worldOpacity = eval[p].worldOpacity * op;
            } else {
                ge.xform = localM;
                ge.worldOpacity = op;
            }

            const Mask activeMembers = memberBB[g] & activeVisualBB;
            const u32 activeCnt = activeMembers.popcount();
            ge.activeChildCount = activeCnt;
            ge.visible = (activeCnt > 0u && ge.worldOpacity > 1e-4f) ? 1u : 0u;
            if (!ge.visible) {
                ge.worldAabb = { 0.0f, 0.0f, 0.0f, 0.0f };
                ge.rtWidth = 0u;
                ge.rtHeight = 0u;
                ge.liveSubtreeKey = 0ULL;
                continue;
            }

            const bool isDynGroup = (gd.isoFlags & (GRP_ISO_DYNAMIC_XFORM | GRP_ISO_HAS_FX)) != 0u;
            if (isDynGroup) {
                anyDynamicVisible = 1u;
                if ((gd.isoFlags & GRP_ISO_HAS_FX) != 0u) anyFxVisible = 1u;
            }

            // Tier-0 PassThrough groups never allocate an RT — skip tight AABB scan completely!
            if (gd.tier == GroupExecTier::PassThrough) {
                ge.worldAabb = { locX, locY, locX + locW, locY + locH };
                ge.rtWidth = 0u;
                ge.rtHeight = 0u;
                if (isDynGroup) {
                    const u64 m01 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.a + 16.0f, 1024.0f)) << 16) |
                                    static_cast<u64>(hzobrist_quantize_u16(ge.xform.b + 16.0f, 1024.0f));
                    const u64 m23 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.c + 16.0f, 1024.0f)) << 16) |
                                    static_cast<u64>(hzobrist_quantize_u16(ge.xform.d + 16.0f, 1024.0f));
                    const u64 m45 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.tx + 8192.0f, 4.0f)) << 16) |
                                    static_cast<u64>(hzobrist_quantize_u16(ge.xform.ty + 8192.0f, 4.0f));
                    ge.liveSubtreeKey = hzobrist_mix64(gd.staticGroupKey ^ (m01 << 32) ^ m23 ^ hzobrist_mix64(m45));
                    frameDynamicKey = hzobrist_mix64(frameDynamicKey ^ ge.liveSubtreeKey);
                } else {
                    ge.liveSubtreeKey = 0ULL;
                }
                continue;
            }

            // Tier-1 / Tier-2 Isolated groups: compute tight viewport AABB + live Subtree Zobrist
            float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
            Key subKey = gd.staticGroupKey ^ (static_cast<Key>(activeCnt) * HASH_GOLDEN_64);
            activeMembers.for_each_active([&](u32 s) noexcept {
                Rect<float> bx{};
                if (getLiveLeafBox(s, bx)) {
                    if (bx.x0 < minX) minX = bx.x0;
                    if (bx.y0 < minY) minY = bx.y0;
                    if (bx.x1 > maxX) maxX = bx.x1;
                    if (bx.y1 > maxY) maxY = bx.y1;
                }
                subKey = hzobrist_mix64(subKey ^ getLiveLeafHash(s));
            });

            if (minX >= maxX || minY >= maxY) {
                minX = locX;
                minY = locY;
                maxX = locX + locW;
                maxY = locY + locH;
            }

            if ((gd.isoFlags & GRP_ISO_HAS_CLIP) != 0u && locW > 0.0f && locH > 0.0f) {
                minX = max(minX, locX);
                minY = max(minY, locY);
                maxX = min(maxX, locX + locW);
                maxY = min(maxY, locY + locH);
            } else {
                const float pad = static_cast<float>(gd.haloPadPx) * scaleMax;
                minX -= pad;
                minY -= pad;
                maxX += pad;
                maxY += pad;
            }

            minX = clamp(std::floor(minX), 0.0f, fW);
            minY = clamp(std::floor(minY), 0.0f, fH);
            maxX = clamp(std::ceil(maxX),  0.0f, fW);
            maxY = clamp(std::ceil(maxY),  0.0f, fH);

            if ((gd.isoFlags & GRP_ISO_HAS_INNER_FX) != 0u && (gd.isoFlags & GRP_ISO_HAS_CLIP) == 0u) {
                minX = 0.0f; minY = 0.0f; maxX = fW; maxY = fH;
            }

            ge.worldAabb = { minX, minY, maxX, maxY };
            ge.rtWidth   = static_cast<u16>(max(0.0f, maxX - minX));
            ge.rtHeight  = static_cast<u16>(max(0.0f, maxY - minY));
            if (ge.rtWidth == 0u || ge.rtHeight == 0u) {
                ge.visible = 0u;
                ge.liveSubtreeKey = 0ULL;
            } else {
                const u64 opQ = static_cast<u64>(hzobrist_quantize_u16(ge.worldOpacity, 4096.0f));
                const u64 dimQ = (static_cast<u64>(ge.rtWidth) << 16) | static_cast<u64>(ge.rtHeight);
                const u64 m01 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.a + 16.0f, 1024.0f)) << 16) |
                                static_cast<u64>(hzobrist_quantize_u16(ge.xform.b + 16.0f, 1024.0f));
                const u64 m23 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.c + 16.0f, 1024.0f)) << 16) |
                                static_cast<u64>(hzobrist_quantize_u16(ge.xform.d + 16.0f, 1024.0f));
                const u64 m45 = (static_cast<u64>(hzobrist_quantize_u16(ge.xform.tx + 8192.0f, 4.0f)) << 16) |
                                static_cast<u64>(hzobrist_quantize_u16(ge.xform.ty + 8192.0f, 4.0f));
                ge.liveSubtreeKey = hzobrist_mix64(subKey ^ (opQ << 32) ^ dimQ ^ (m01 << 32) ^ m23 ^ hzobrist_mix64(m45));
                if (!ge.liveSubtreeKey) ge.liveSubtreeKey = 1ULL;
                if (isDynGroup) {
                    frameDynamicKey = hzobrist_mix64(frameDynamicKey ^ ge.liveSubtreeKey);
                }
            }
        }
    }
};

inline ScopeArena<DefaultSlotMask>& project_scope_arena() noexcept {
    static ScopeArena<DefaultSlotMask> s_arena{};
    return s_arena;
}

} // namespace timeline
} // namespace stockcut
