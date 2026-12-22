// ============================================================================
// native/timeline/regime.h
// CoreEngine - Compiled Read-Only Topology, Z-Order & Temporal Rail (Regime<Mask>)
// ----------------------------------------------------------------------------
// Single-Noun Architecture:
//   - Plane           : Dirty evaluation plane bitmask (Box/Rot/Opacity/Meta/Vis/Style)
//   - Regime<Mask>    : Immutable compiled topology shared across N Position workers
//   - Regime::Gen     : Compile-time horizon step generator class
//   - Regime::Entry   : 64B temporal regime descriptor (1 L1 cacheline)
//   - Regime::Dir     : 8B O(1) chunk directory range [first, last]
//   - Regime::Slot    : 64B compiled static slot topology (0 runtime writes!)
//   - Regime::Bit     : 55-row contiguous Mask::Bank of static classifications
// ============================================================================
#pragma once

#include "scene.h"

namespace stockcut {

constexpr u32 TIME_CHUNK_SHIFT = limits::Timeline::TIME_CHUNK_SHIFT;

enum RegimeFlags : u8 {
    REGIME_FLAG_NONE              = 0u,
    REGIME_FLAG_VARYING_LIVE      = 1u << 0,
    REGIME_FLAG_FULL_OPAQUE       = 1u << 1,
    REGIME_FLAG_HAS_LIVE_VIS      = 1u << 2,
    REGIME_FLAG_HAS_DYN_OPAQUE_BG = 1u << 3,
    REGIME_FLAG_HAS_STYLE         = 1u << 4,
    REGIME_FLAG_HAS_MEDIA_VARYING = 1u << 5,
    REGIME_FLAG_HAS_INTRINSIC     = 1u << 6,
};

struct Plane {
    enum : u8 {
        None    = 0u,
        Box     = 1u << 0, // Pose::box (AABB x0..y1)
        Rot     = 1u << 1, // Pose::xform.x (rotation / spin)
        Opacity = 1u << 2, // Pose::xform.y (opacity)
        Meta    = 1u << 3, // Pose::meta (color / blur / font / path / text-step)
        Vis     = 1u << 4, // Pose::Visible bitplane
        Style   = 1u << 5, // Extended surface style (border-radius / border / shadow)
        All     = 0x3Fu
    };
};

namespace vary {
    constexpr u64       GEOM         = (1ULL << 0);
    constexpr u64       ROTATE       = (1ULL << 1);
    constexpr u64       OPACITY      = (1ULL << 2);
    constexpr u64       COLOR        = (1ULL << 3);
    constexpr u64       CONTENT_STEP = (1ULL << 4);
    constexpr u64       MEDIA        = (1ULL << 5);
    constexpr u64       VOLUME       = (1ULL << 6);
    constexpr u64       HOOK         = (1ULL << 7);
    constexpr float     POS_EPS      = 0.01f;
    constexpr float     SCALE_EPS    = 0.001f;
    constexpr float     OPACITY_EPS  = 0.0005f;
    constexpr TimePoint MEDIA_QUANT  = 16;
} // namespace vary

template <law::Bitset Mask = DefaultSlotMask>
struct alignas(64) Regime {
    static constexpr usize CAPACITY       = Mask::BITS;
    static constexpr usize BLOCK_COUNT    = Mask::BLOCK_COUNT;
    static constexpr usize kBankBlocks    = Mask::kFixedWords;
    static constexpr u32   kRowsPerRegime = 5u; // 0=active, 1=kf, 2=occ, 3=culled, 4=varying
    static constexpr u32   kMaxDirBuckets = 4096u;

    using SlotIdx       = typename Scene<Mask>::SlotIdx;
    static constexpr SlotIdx BG_SENTINEL = Scene<Mask>::BG_SENTINEL;
    template <typename T>
    using SlotVec       = typename Scene<Mask>::template SlotVec<T>;
    using Bank          = typename stockcut::Mask<u64[], BLOCK_COUNT>::Bank;
    using ViewMask      = stockcut::Mask<u64*, BLOCK_COUNT>;
    using ConstMask     = stockcut::Mask<const u64*, BLOCK_COUNT>;
    using RailBank      = typename stockcut::Mask<u64[], kBankBlocks>::Bank;
    using RailView      = stockcut::Mask<u64*, kBankBlocks>;
    using ConstRailView = stockcut::Mask<const u64*, kBankBlocks>;

    enum class Gen : u8 {
        Static = 0u, // 0 varying visual slots -> 0 eval, 0 dirtyBB, 0 Zobrist
        Single = 1u, // 1 varying (Mode, Type) pair, 0 style, 0 dynOpaqueBg, 0 media
        Multi  = 2u, // >=2 varying pairs, 0 style, 0 dynOpaqueBg, 0 media
        Media  = 3u, // 16-phase media clock (+ optional clean varying), 0 style, 0 dynOpaqueBg
        Full   = 4u  // Has Style override and/or Dynamic Opaque Background (+ optional media)
    };

    struct alignas(64) Entry {
        TimePoint tStart            = TIME_MIN_SENTINEL_I64;
        TimePoint tEnd              = TIME_MAX_SENTINEL_I64;
        Key       baseZobrist       = 0ULL;
        Bitboard  opaqueTiles       = 0ULL;
        u64       activeHash        = 0ULL;
        u32       topoId            = 0u;
        u32       styleSegIdx       = INVALID_U32;
        u32       varyingPairMask   = 0u;
        u16       activeCount       = 0u;
        u16       liveVisualCount   = 0u;
        u16       activeBgSlot      = 0xFFFFu;
        u16       activeVisualCount = 0u;
        u8        flags             = REGIME_FLAG_NONE;
        u8        stepGen           = static_cast<u8>(Gen::Static);
        u8        singlePairIdx     = 0u;
        u8        varyingPairCount  = 0u;
    };
    static_assert(law::Aligned<Entry> && sizeof(Entry) == 64, "Regime::Entry must be 64 bytes (1 L1 cacheline)");
    static_assert(TRACK_MODE_NB * MEDIA_TYPE_NB <= 32u, "varyingPairMask requires TRACK_MODE_NB * MEDIA_TYPE_NB <= 32");

    struct alignas(8) Dir {
        u32 first = 0u;
        u32 last  = 0u;
    };
    static_assert(sizeof(Dir) == 8, "Regime::Dir must be 8 bytes");

    struct alignas(64) Slot {
        Rect<float> aabb{0.0f, 0.0f, 0.0f, 0.0f};   //  0..15
        Key         staticKey        = 0ULL;        // 16..23
        Bitboard    tileFootprint    = 0ULL;        // 24..31
        Bitboard    innerFootprint   = 0ULL;        // 32..39
        u32         resolvedResource = 0u;          // 40..43
        float       resolvedOpacity  = 1.0f;        // 44..47
        u16         topLevelIndex    = 0u;          // 48..49
        u16         rotateFlags      = 0u;          // 50..51
        u16         zLevel           = 0u;          // 52..53
        u8          varyingProps     = 0u;          // 54
        u8          animPlanes       = 0u;          // 55
        TrackMode   mode : 3         = TrackMode::Static; // 56 (0..2)
        u8          isFullyOccluded : 1     = 0u;   // 56 (3)
        u8          isPartiallyOccluded : 1 = 0u;   // 56 (4)
        u8          isGroupChild : 1        = 0u;   // 56 (5)
        u8          pad0[7]                 = {};   // 57..63
    };
    static_assert(law::Aligned<Slot> && sizeof(Slot) == 64, "Regime::Slot must be 64 bytes (1 L1 cacheline)");

    enum Bit : u32 {
        TypeBase        = 0u,                                 // 1..6 (MediaType::Background..Audio)
        TierBase        = TypeBase + (MEDIA_TYPE_NB - 1u),    // +6
        ModeBase        = TierBase + MEDIA_TIER_NB,           // +3
        NatureBase      = ModeBase + TRACK_MODE_NB,           // +4
        AxisBase        = NatureBase + DYNAMIC_NATURE_NB,     // +4
        Visual          = AxisBase + DYNAMIC_AXIS_NB,         // +4
        Drawable,
        Text,
        Continuous,
        PureBox,
        StaticOcc,
        StaticOff,
        FullBlocker,
        MediaOnly,
        CachedIntrinsic,
        CachedKf,
        CachedAllDyn,
        CachedCont,
        CachedVarying,
        CachedXform,
        CachedOpacity,
        CachedContent,
        MediaPhaseBase,                                       // +16 rows
        BitCount        = MediaPhaseBase + 16u
    };

    // 1. Temporal Regime Rail
    MultiArray<Entry[], 64> entries;
    MultiArray<Dir[], 128>  dir;
    MultiArray<u64[], 64>   staticIslands; // Per-regime up to 2 Static Z-Islands: [0..15]=zLo0, [16..31]=zHi0, [32..47]=zLo1, [48..63]=zHi1 (0xFFFF=empty)
    RailBank                rail;

    static constexpr u64 kEmptyIslands = 0xFFFFFFFFFFFFFFFFULL;
    [[nodiscard]] static constexpr u64 pack_static_islands(u16 lo0, u16 hi0, u16 lo1 = 0xFFFFu, u16 hi1 = 0xFFFFu) noexcept {
        return static_cast<u64>(lo0) | (static_cast<u64>(hi0) << 16u) |
               (static_cast<u64>(lo1) << 32u) | (static_cast<u64>(hi1) << 48u);
    }
    [[nodiscard]] static constexpr u16 island_z_lo(u64 w, u32 idx) noexcept { return static_cast<u16>((w >> (idx * 32u)) & 0xFFFFu); }
    [[nodiscard]] static constexpr u16 island_z_hi(u64 w, u32 idx) noexcept { return static_cast<u16>((w >> (idx * 32u + 16u)) & 0xFFFFu); }
    u32                     count       = 1u;
    u32                     dirCount    = 1u;
    u32                     dirShift    = TIME_CHUNK_SHIFT;

    // 2. Compiled Slot Topology & Z-Order Banks
    SlotVec<Slot>               slots;
    SlotVec<i32>                zLevels;
    stockcut::Mask<u64[]>::Bank zBuckets;
    stockcut::Mask<u64[]>::Bank zPrefix;
    SlotVec<SlotIdx>            rankToSlot;
    SlotVec<SlotIdx>            slotToRank;
    SlotVec<Bitboard>           visibleTiles;
    SlotVec<Rect<float>>        scissor;
    Bank                        mask;

    // 2b. Reusable Bake Scratch Arenas (Stockfish *out++ pointer-bump: 0 heap allocs per rebake!)
    using OccPack  = MultiArray<u64, 3>; // { bit_cast<u64>(startMs), bit_cast<u64>(endMs), inner }
    using EdgePack = MultiArray<u64, 2>; // { bit_cast<u64>(t), static_cast<u64>(slotFlag) }
    MultiArray<u64[], 64>        sortScratch;
    MultiArray<OccPack[], 0>     occScratch;
    MultiArray<TimePoint[], 128> evScratch;
    MultiArray<EdgePack[], 64>   edgeScratch;

    // 3. Summary Scalars
    u32     cap                = static_cast<u32>(CAPACITY);
    u32     zBucketCount       = 0u;
    u32     sceneEpoch         = 0u;
    SlotIdx zRankCount         = 0;
    SlotIdx bgInsertRank       = 0;
    u16     presentTypes       = 0u;
    u8      presentModes       = 0u;
    bool    dirty              = true;
    bool    zDirty             = false;
    mutable bool shadowDirty   = false;
    bool    hasIntrinsicVisual = false;
    bool    hasContentDyn      = false;
    bool    hasVaryingVisual   = false;
    bool    hasBass            = false;

    Regime() noexcept {
        clear(static_cast<u32>(CAPACITY));
    }

    // O(1) In-Place Buffer Swap: preserves &regime address for SMP workers & shared references!
    inline void swap_with(Regime& o) noexcept {
        std::swap(entries, o.entries);
        std::swap(dir, o.dir);
        std::swap(staticIslands, o.staticIslands);
        std::swap(rail, o.rail);
        std::swap(count, o.count);
        std::swap(dirCount, o.dirCount);
        std::swap(dirShift, o.dirShift);
        std::swap(slots, o.slots);
        std::swap(zLevels, o.zLevels);
        std::swap(zBuckets, o.zBuckets);
        std::swap(zPrefix, o.zPrefix);
        std::swap(rankToSlot, o.rankToSlot);
        std::swap(slotToRank, o.slotToRank);
        std::swap(visibleTiles, o.visibleTiles);
        std::swap(scissor, o.scissor);
        std::swap(mask, o.mask);
        std::swap(sortScratch, o.sortScratch);
        std::swap(occScratch, o.occScratch);
        std::swap(evScratch, o.evScratch);
        std::swap(edgeScratch, o.edgeScratch);
        std::swap(cap, o.cap);
        std::swap(zBucketCount, o.zBucketCount);
        std::swap(sceneEpoch, o.sceneEpoch);
        std::swap(zRankCount, o.zRankCount);
        std::swap(bgInsertRank, o.bgInsertRank);
        std::swap(presentTypes, o.presentTypes);
        std::swap(presentModes, o.presentModes);
        std::swap(dirty, o.dirty);
        std::swap(zDirty, o.zDirty);
        std::swap(shadowDirty, o.shadowDirty);
        std::swap(hasIntrinsicVisual, o.hasIntrinsicVisual);
        std::swap(hasContentDyn, o.hasContentDyn);
        std::swap(hasVaryingVisual, o.hasVaryingVisual);
        std::swap(hasBass, o.hasBass);
    }

    [[nodiscard]] [[gnu::always_inline]] inline ViewMask row(Bit b) noexcept {
        return mask[static_cast<u32>(b)];
    }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMask row(Bit b) const noexcept {
        return mask[static_cast<u32>(b)];
    }
    [[nodiscard]] [[gnu::always_inline]] inline ViewMask row(u32 base, u32 idx) noexcept {
        return mask[base + idx];
    }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMask row(u32 base, u32 idx) const noexcept {
        return mask[base + idx];
    }

    inline void reset_rail() noexcept {
        if (entries.capacity() < 1u)       entries.ensure_zeroed(1u);
        if (dir.capacity() < 1u)           dir.ensure_zeroed(1u);
        if (staticIslands.capacity() < 1u) staticIslands.ensure_zeroed(1u);
        rail.reshape(kRowsPerRegime, static_cast<u32>(kBankBlocks));
        rail.clear_all();
        entries[0]       = Entry{};
        dir[0]           = { 0u, 0u };
        staticIslands[0] = kEmptyIslands;
        count      = 1u;
        dirCount   = 1u;
        dirShift   = TIME_CHUNK_SHIFT;
        dirty      = true;
    }

    inline void prepare_rail(u32 totalRegimes, u32 bucketCount, u32 shift, u32 maskDepth) noexcept {
        if (entries.capacity() < totalRegimes)       entries.ensure_zeroed(totalRegimes);
        if (dir.capacity() < bucketCount)            dir.ensure_zeroed(bucketCount);
        if (staticIslands.capacity() < totalRegimes) staticIslands.ensure_zeroed(totalRegimes);
        for (u32 i = 0u; i < totalRegimes; ++i) staticIslands[i] = kEmptyIslands;
        const u32 sd = (maskDepth > static_cast<u32>(kBankBlocks)) ? maskDepth : static_cast<u32>(kBankBlocks);
        rail.reshape(totalRegimes * kRowsPerRegime, sd);
        rail.clear_all();
        count    = totalRegimes;
        dirCount = bucketCount;
        dirShift = shift;
    }

    inline void sync_capacity(u32 newCap) noexcept {
        if constexpr (Mask::kIsDynamic) {
            const u32 oldCap = (slots.capacity() >= cap) ? cap : 0u;
            const u32 newDepth = (newCap + 63u) >> 6;
            if (newCap <= oldCap && slots.capacity() >= newCap &&
                mask.stride_depth() >= newDepth && zBuckets.stride_depth() >= newDepth) return;
            slots.ensure_zeroed(newCap);
            zLevels.ensure_zeroed(newCap);
            rankToSlot.ensure_zeroed(newCap);
            slotToRank.ensure_zeroed(newCap);
            visibleTiles.ensure_zeroed(newCap);
            scissor.ensure_zeroed(newCap);
            for (u32 i = oldCap; i < newCap; ++i) {
                slots[i]               = Slot{};
                slots[i].topLevelIndex = static_cast<u16>(i);
                rankToSlot[i]          = static_cast<SlotIdx>(i);
                slotToRank[i]          = static_cast<SlotIdx>(i);
            }
            mask.reshape(static_cast<u32>(BitCount), newDepth);
            zBuckets.reshape(newCap, newDepth);
            zPrefix.reshape(1u, newDepth);
            shadowDirty = true;
            cap         = newCap;
        }
    }

    inline void clear(u32 capSlots) noexcept {
        sync_capacity(capSlots);
        const u32 maskDepth = (capSlots + 63u) >> 6;
        zBuckets.reshape(capSlots, maskDepth);
        zBuckets.clear_all();
        zPrefix.reshape(1u, maskDepth);
        zPrefix.clear_all();
        mask.reshape(static_cast<u32>(BitCount), maskDepth);
        mask.clear_all();
        cap = capSlots;
        for (u32 i = 0u; i < capSlots; ++i) {
            slots[i]               = Slot{};
            slots[i].topLevelIndex = static_cast<u16>(i);
            visibleTiles[i]        = 0ULL;
            scissor[i]             = Rect<float>{};
            rankToSlot[i]          = static_cast<SlotIdx>(i);
            slotToRank[i]          = static_cast<SlotIdx>(i);
        }
        zBucketCount       = 0u;
        zRankCount         = 0;
        bgInsertRank       = 0;
        presentTypes       = 0u;
        presentModes       = 0u;
        sceneEpoch         = 0u;
        zDirty             = false;
        shadowDirty        = false;
        hasIntrinsicVisual = false;
        hasContentDyn      = false;
        hasVaryingVisual   = false;
        hasBass            = false;
        reset_rail();
    }

    [[gnu::always_inline]] inline Entry&       entry(u32 r) noexcept       { return entries[r]; }
    [[gnu::always_inline]] inline const Entry& entry(u32 r) const noexcept { return entries[r]; }

    [[gnu::always_inline]] inline RailView      active_bb(u32 r) noexcept             { return rail[r * kRowsPerRegime + 0u]; }
    [[gnu::always_inline]] inline ConstRailView active_bb(u32 r) const noexcept       { return rail[r * kRowsPerRegime + 0u]; }
    [[gnu::always_inline]] inline RailView      kf_bb(u32 r) noexcept                 { return rail[r * kRowsPerRegime + 1u]; }
    [[gnu::always_inline]] inline ConstRailView kf_bb(u32 r) const noexcept           { return rail[r * kRowsPerRegime + 1u]; }
    [[gnu::always_inline]] inline RailView      occ_bb(u32 r) noexcept                { return rail[r * kRowsPerRegime + 2u]; }
    [[gnu::always_inline]] inline ConstRailView occ_bb(u32 r) const noexcept          { return rail[r * kRowsPerRegime + 2u]; }
    [[gnu::always_inline]] inline RailView      culled_bb(u32 r) noexcept             { return rail[r * kRowsPerRegime + 3u]; }
    [[gnu::always_inline]] inline ConstRailView culled_bb(u32 r) const noexcept       { return rail[r * kRowsPerRegime + 3u]; }
    [[gnu::always_inline]] inline RailView      varying_live_bb(u32 r) noexcept       { return rail[r * kRowsPerRegime + 4u]; }
    [[gnu::always_inline]] inline ConstRailView varying_live_bb(u32 r) const noexcept { return rail[r * kRowsPerRegime + 4u]; }

    [[nodiscard]] inline u32 find(TimePoint t, u32 hintId) const noexcept {
        const u32 nextId = hintId + 1u;
        if (nextId < count && t >= entries[nextId].tStart && t < entries[nextId].tEnd) [[likely]] {
            return nextId;
        }
        const u64 clampedT = (t > 0) ? static_cast<u64>(t) : 0ULL;
        const u32 rawB     = static_cast<u32>(clampedT >> dirShift);
        const u32 bi       = (rawB < dirCount) ? rawB : (dirCount - 1u);
        u32 lo = dir[bi].first;
        u32 hi = dir[bi].last;
        while (lo < hi) {
            const u32 mid = lo + ((hi - lo) >> 1u);
            if (t >= entries[mid].tEnd) lo = mid + 1u;
            else hi = mid;
        }
        return lo;
    }
};

} // namespace stockcut
