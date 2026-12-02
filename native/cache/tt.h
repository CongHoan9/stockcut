// ============================================================================
// CoreEngine - Stockfish-Grade Universal Transposition Table (Cluster Architecture)
// ============================================================================
#pragma once
#include "core/types.h"
#include "core/ds.h"
#include <cstring>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut::cache {

constexpr u32 TT_FLAG_NONE   = 0u;
constexpr u32 TT_FLAG_VALID  = 1u << 0;
constexpr u32 TT_FLAG_DIRTY  = 1u << 1;
constexpr u32 TT_FLAG_LOCKED = 1u << 2;

// ----------------------------------------------------------------------------
// Universal Entry<PayloadT> (32 bytes when PayloadT <= 16 bytes)
// ----------------------------------------------------------------------------
template <typename PayloadT>
struct alignas(alignof(PayloadT) > 32 ? alignof(PayloadT) : 32) Entry {
    Key      key = 0ULL;
    u32      generation = 0u;
    u32      flags = TT_FLAG_NONE;
    PayloadT payload{};

    [[nodiscard]] constexpr bool is_match(Key searchKey) const noexcept {
        return key == searchKey && key != 0ULL;
    }

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return (flags & TT_FLAG_VALID) != 0u && key != 0ULL;
    }

    inline void clear() noexcept {
        key = 0ULL;
        generation = 0u;
        flags = TT_FLAG_NONE;
        payload = PayloadT{};
    }

    inline void invalidate() noexcept {
        key = 0ULL;
        generation = 0u;
        flags = TT_FLAG_NONE;
    }
};

// ----------------------------------------------------------------------------
// Specialized Payloads for Rendering & Presentation
// ----------------------------------------------------------------------------
struct GpuSurface {
    u32 fbo = 0;
    u32 tex = 0;
    u32 width = 0;
    u32 height = 0;

    [[nodiscard]] constexpr bool matches(u32 w, u32 h) const noexcept {
        return width == w && height == h && fbo != 0;
    }
};
static_assert(sizeof(GpuSurface) == 16, "GpuSurface must be exactly 16 bytes");
static_assert(sizeof(Entry<GpuSurface>) == 32, "Entry<GpuSurface> must be exactly 32 bytes");

// ----------------------------------------------------------------------------
// Universal TT<PayloadT, ClusterCount, Ways>
// Stockfish 4-Way Set-Associative Cluster Cacheline Architecture
// ----------------------------------------------------------------------------
template <typename PayloadT, usize ClusterCount = 256, usize Ways = 4>
class alignas(64) TT {
    static_assert((ClusterCount & (ClusterCount - 1)) == 0, "ClusterCount must be a power of 2");
public:
    using EntryType   = Entry<PayloadT>;
    using ClusterType = Cluster<EntryType, Ways>;
    static constexpr usize CLUSTERS = ClusterCount;
    static constexpr usize WAYS     = Ways;
    static constexpr usize CAPACITY = ClusterCount * Ways;

    constexpr TT() noexcept = default;

    void clear() noexcept {
        for (ClusterType* c = clusters_.begin(); c < clusters_.end(); ++c) {
            for (EntryType* e = c->entries.begin(); e < c->entries.end(); ++e) {
                e->clear();
            }
        }
        currentGeneration_ = 1;
        hitCount_ = 0;
        missCount_ = 0;
    }

    void invalidate_entries() noexcept {
        for (ClusterType* c = clusters_.begin(); c < clusters_.end(); ++c) {
            for (EntryType* e = c->entries.begin(); e < c->entries.end(); ++e) {
                e->invalidate();
            }
        }
        currentGeneration_ = 1;
        hitCount_ = 0;
        missCount_ = 0;
    }

    template <typename CleanupFn>
    void clear_with(CleanupFn&& cleanup) noexcept {
        for (ClusterType* c = clusters_.begin(); c < clusters_.end(); ++c) {
            for (EntryType* e = c->entries.begin(); e < c->entries.end(); ++e) {
                cleanup(e->payload);
                e->clear();
            }
        }
        currentGeneration_ = 1;
        hitCount_ = 0;
        missCount_ = 0;
    }

    [[nodiscard]] constexpr usize cluster_count() const noexcept { return ClusterCount; }
    [[nodiscard]] constexpr usize entry_count() const noexcept { return CAPACITY; }
    [[nodiscard]] constexpr usize capacity() const noexcept { return CAPACITY; }
    [[nodiscard]] u32 current_generation() const noexcept { return currentGeneration_; }
    inline void advance_generation() noexcept { ++currentGeneration_; }
    inline void reset_stats() noexcept { hitCount_ = 0; missCount_ = 0; }

    [[nodiscard]] u32 hits() const noexcept { return hitCount_; }
    [[nodiscard]] u32 misses() const noexcept { return missCount_; }
    [[nodiscard]] double hit_ratio() const noexcept {
        const u32 total = hitCount_ + missCount_;
        return (total > 0) ? (static_cast<double>(hitCount_) / static_cast<double>(total)) : 0.0;
    }

    [[nodiscard]] constexpr usize get_cluster_index(Key key) const noexcept {
        return static_cast<usize>(key & (ClusterCount - 1u));
    }

    // Direct O(1) probe by contract-guaranteed non-zero key (0 defensive if)
    [[nodiscard]] [[gnu::always_inline]] inline EntryType* probe_direct(Key nonZeroKey) noexcept {
        assert(nonZeroKey != 0ULL);
        ClusterType& cluster = clusters_[get_cluster_index(nonZeroKey)];
        #pragma unroll
        for (usize i = 0; i < Ways; ++i) {
            if (cluster.entries[i].key == nonZeroKey) {
                cluster.entries[i].generation = currentGeneration_;
                ++hitCount_;
                return &cluster.entries[i];
            }
        }
        ++missCount_;
        return nullptr;
    }

    // Single-pass fused probe-or-allocate with eviction key reporting (0 extra scan!)
    [[nodiscard]] [[gnu::always_inline]] inline EntryType* probe_or_allocate(
        Key nonZeroKey, bool& outHit, Key* outEvictedKey = nullptr
    ) noexcept {
        assert(nonZeroKey != 0ULL);
        ClusterType& cluster = clusters_[get_cluster_index(nonZeroKey)];
        usize victimIdx = 0u;
        u32 oldestGen = 0xFFFFFFFFu;
        #pragma unroll
        for (usize i = 0u; i < Ways; ++i) {
            EntryType& e = cluster.entries[i];
            if (e.key == nonZeroKey) {
                e.generation = currentGeneration_;
                outHit = true;
                if (outEvictedKey) *outEvictedKey = 0ULL;
                return &e;
            }
            const u32 g = (e.key == 0ULL) ? 0u : e.generation;
            const bool isOlder = (g < oldestGen);
            oldestGen = isOlder ? g : oldestGen;
            victimIdx = isOlder ? i : victimIdx;
        }
        EntryType& dst = cluster.entries[victimIdx];
        if (outEvictedKey) *outEvictedKey = dst.key;
        dst.key = nonZeroKey;
        dst.generation = currentGeneration_;
        dst.flags = TT_FLAG_VALID;
        outHit = false;
        return &dst;
    }

    inline void add_stats(u32 hits, u32 misses) noexcept {
        hitCount_ += hits;
        missCount_ += misses;
    }

    // Direct O(1) probe by key
    [[nodiscard]] EntryType* probe(Key key) noexcept {
        if (key == 0ULL) return nullptr;
        return probe_direct(key);
    }

    // Conditional O(1) probe by contract-guaranteed non-zero key (0 defensive if)
    template <typename MatchPredicate>
    [[nodiscard]] [[gnu::always_inline]] inline EntryType* probe_if_direct(Key nonZeroKey, MatchPredicate&& pred) noexcept {
        assert(nonZeroKey != 0ULL);
        ClusterType& cluster = clusters_[get_cluster_index(nonZeroKey)];
        #pragma unroll
        for (usize i = 0; i < Ways; ++i) {
            if (cluster.entries[i].key == nonZeroKey && pred(cluster.entries[i].payload)) {
                cluster.entries[i].generation = currentGeneration_;
                ++hitCount_;
                return &cluster.entries[i];
            }
        }
        ++missCount_;
        return nullptr;
    }

    // Conditional O(1) probe with custom matching predicate
    template <typename MatchPredicate>
    [[nodiscard]] EntryType* probe_if(Key key, MatchPredicate&& pred) noexcept {
        return probe_if_direct(key, std::forward<MatchPredicate>(pred));
    }

    // Allocate / Replace Entry using single-pass Stockfish Aging LRU Policy
    EntryType* allocate(Key key) noexcept {
        ClusterType& cluster = clusters_[get_cluster_index(key)];
        usize bestIdx = 0;
        u32 oldestGen = 0xFFFFFFFFu;
        #pragma unroll
        for (usize i = 0; i < Ways; ++i) {
            const Key k = cluster.entries[i].key;
            if (k == 0ULL || k == key) {
                cluster.entries[i].key = key;
                cluster.entries[i].generation = currentGeneration_;
                cluster.entries[i].flags = TT_FLAG_VALID;
                return &cluster.entries[i];
            }
            const bool isOlder = (cluster.entries[i].generation < oldestGen);
            oldestGen = isOlder ? cluster.entries[i].generation : oldestGen;
            bestIdx   = isOlder ? i : bestIdx;
        }
        cluster.entries[bestIdx].key = key;
        cluster.entries[bestIdx].generation = currentGeneration_;
        cluster.entries[bestIdx].flags = TT_FLAG_VALID;
        return &cluster.entries[bestIdx];
    }

    // Contract: allocate() always returns a valid EntryType* (0 defensive null check)
    EntryType* write(Key key, const PayloadT& payload, u32 flags = TT_FLAG_VALID) noexcept {
        EntryType* slot = allocate(key);
        slot->payload = payload;
        slot->flags = flags;
        return slot;
    }

private:
    alignas(64) MultiArray<ClusterType, ClusterCount> clusters_{};
    u32 currentGeneration_ = 1;
    u32 hitCount_ = 0;
    u32 missCount_ = 0;
};

// ============================================================================
// TileMmu<TileCount, ClusterCount, Ways>: VideoOS Kernel Tile CoW MMU
// Reuses TT<PageData> directly (ZERO duplicate TT code!)
// Maps 64 virtual tiles per frame -> Physical VRAM Tile Page IDs via Copy-on-Write.
// ============================================================================
struct PageData {
    u64 tlbMask    = 0ULL;    // Exact 64-bit bitboard of L0 Tile TLB slots caching this page (O(1) shootdown!)
    u32 lastFrame  = 0u;
    u16 physPageId = 0xFFFFu;
    u16 refCount   = 0u;
};
static_assert(sizeof(PageData) == 16, "PageData must be 16 bytes");
static_assert(sizeof(Entry<PageData>) == 32, "Entry<PageData> must be 32 bytes");

struct alignas(64) PageTab {
    MultiArray<u16, 64> physPageIds; // 128 bytes = 2 L1 Cachelines per frame!
    u64 cowSharedMask = 0ULL;        // Bit t == 1: Tile shared CoW from VRAM pool (0 render cost)
    u64 cowDirtyMask  = 0ULL;        // Bit t == 1: Fresh physical tile allocated (needs render)
    u32 sharedCount   = 0u;
    u32 allocatedCount = 0u;
};

template <u32 PoolPages = 1024u, usize ClusterCount = 256u, usize Ways = 4u>
struct alignas(64) TileMmu {
    // Coherent 64-Entry Direct-Mapped L0 Tile TLB (640B = L1-resident!) with exact O(1) bitboard shootdown.
    // Eliminates redundant 4-way TT cluster walks for frame-coherent static tiles via SIMD128 i64x2.eq!
    alignas(64) MultiArray<Key, 64> tlbKeys_;
    alignas(64) MultiArray<u16, 64> tlbPhys_;
    TT<PageData, ClusterCount, Ways> pageTT;
    u32 nextPhysPage = 0u;
    u32 frameCounter = 0u;
    u64 totalCowHits = 0ULL;
    u64 totalCowAllocs = 0ULL;

    inline void clear() noexcept {
        tlbKeys_.clear();
        tlbPhys_.clear();
        pageTT.clear();
        nextPhysPage = 0u;
        frameCounter = 0u;
        totalCowHits = 0ULL;
        totalCowAllocs = 0ULL;
    }

    // Resolve all 64 tiles of a frame: SIMD128 L0 Tile TLB fast-hit + single-pass TT miss/evict shootdown
    inline void resolve_cow(
        const u64* __restrict tileZobrist64,
        PageTab& outTable
    ) noexcept {
        const u32 curFrame = ++frameCounter;
        u32 physCursor = nextPhysPage;
        pageTT.advance_generation();
        u16* __restrict outIds = outTable.physPageIds.data();

        // 1. L0 Tile TLB SIMD128 match across all 64 tiles + bulk 128B physPageId copy (~12 ns total!)
        u64 tlbHitBB = 0ULL;
#if defined(__wasm_simd128__)
        const v128_t vOne = wasm_i64x2_splat(1LL);
        for (u32 g = 0u; g < 64u; g += 8u) {
            const v128_t k0 = wasm_v128_or(wasm_v128_load(tileZobrist64 + g + 0u), vOne);
            const v128_t k1 = wasm_v128_or(wasm_v128_load(tileZobrist64 + g + 2u), vOne);
            const v128_t k2 = wasm_v128_or(wasm_v128_load(tileZobrist64 + g + 4u), vOne);
            const v128_t k3 = wasm_v128_or(wasm_v128_load(tileZobrist64 + g + 6u), vOne);
            const v128_t e0 = wasm_i64x2_eq(k0, wasm_v128_load(tlbKeys_.data() + g + 0u));
            const v128_t e1 = wasm_i64x2_eq(k1, wasm_v128_load(tlbKeys_.data() + g + 2u));
            const v128_t e2 = wasm_i64x2_eq(k2, wasm_v128_load(tlbKeys_.data() + g + 4u));
            const v128_t e3 = wasm_i64x2_eq(k3, wasm_v128_load(tlbKeys_.data() + g + 6u));
            const u32 byteMask =
                static_cast<u32>(wasm_i64x2_bitmask(e0)) |
                (static_cast<u32>(wasm_i64x2_bitmask(e1)) << 2u) |
                (static_cast<u32>(wasm_i64x2_bitmask(e2)) << 4u) |
                (static_cast<u32>(wasm_i64x2_bitmask(e3)) << 6u);
            tlbHitBB |= static_cast<u64>(byteMask) << g;
            // Bulk copy 8 x u16 = 16 bytes of physPageIds in 1 SIMD op
            wasm_v128_store(outIds + g, wasm_v128_load(tlbPhys_.data() + g));
        }
#else
        std::memcpy(outIds, tlbPhys_.data(), 64u * sizeof(u16));
        for (u32 t = 0u; t < 64u; ++t) {
            if ((tileZobrist64[t] | 1ULL) == tlbKeys_[t]) {
                tlbHitBB |= (1ULL << t);
            }
        }
#endif

        // 2. Walk ONLY TLB-miss tiles through 4-way CoW pageTT (with O(1) bitboard eviction shootdown!)
        u64 sharedBB = tlbHitBB;
        u64 missBB = ~tlbHitBB;
        while (missBB != 0ULL) {
            const u32 t = BitOps<u64>::pop_lsb(missBB);
            const Key tk = tileZobrist64[t] | 1ULL;
            const u64 tBit = 1ULL << t;
            bool hit = false;
            Key evictedKey = 0ULL;
            auto* entry = pageTT.probe_or_allocate(tk, hit, &evictedKey);
            if (hit) {
                ++entry->payload.refCount;
                entry->payload.lastFrame = curFrame;
                entry->payload.tlbMask |= tBit;
                const u16 physId = entry->payload.physPageId;
                outIds[t] = physId;
                tlbKeys_[t] = tk;
                tlbPhys_[t] = physId;
                sharedBB |= tBit;
            } else {
                if (evictedKey != 0ULL) [[unlikely]] {
                    u64 stale = entry->payload.tlbMask;
                    while (stale != 0ULL) {
                        const u32 oldT = BitOps<u64>::pop_lsb(stale);
                        if (tlbKeys_[oldT] == evictedKey) tlbKeys_[oldT] = 0ULL;
                    }
                }
                const u16 physId = static_cast<u16>(physCursor++ & (PoolPages - 1u));
                entry->payload = PageData{tBit, curFrame, physId, 1u};
                outIds[t] = physId;
                tlbKeys_[t] = tk;
                tlbPhys_[t] = physId;
            }
        }
        nextPhysPage = physCursor;
        const u32 sharedCnt = BitOps<u64>::popcount64(sharedBB);
        const u32 allocCnt  = 64u - sharedCnt;
        pageTT.add_stats(sharedCnt, allocCnt);
        outTable.cowSharedMask  = sharedBB;
        outTable.cowDirtyMask   = ~sharedBB;
        outTable.sharedCount    = sharedCnt;
        outTable.allocatedCount = allocCnt;
        totalCowHits   += sharedCnt;
        totalCowAllocs += allocCnt;
    }
};

} // namespace stockcut::cache
