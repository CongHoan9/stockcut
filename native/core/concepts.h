// ============================================================================
// native/core/concepts.h
// COMPILE-TIME C++20 CONCEPTS, ZERO-DEFENSIVE CONTRACTS & FREQUENCY SoA SLABS
// ----------------------------------------------------------------------------
// All identifiers inside `namespace law` are singular, atomic nouns:
//   - Tier   : Static / Layout / Frame update-frequency stratification
//   - Lane / Aligned / Packet / Plane / Monoid / Spec / Ring / Kernel
//   - Index  : Power-of-2 bounded slot index (valid-by-construction)
//   - Token  : Non-zero 64-bit Zobrist hash key
//   - Slice  : Cacheline-aligned 16-lane zero-false-sharing work partition
//   - Slab   : Cacheline-aligned frequency-partitioned SoA slab (unified with Mask<u64[], 4>)
//   - Clock  : 64-byte single-cacheline SSOT atomic master clock
// ============================================================================
#pragma once

#include <concepts>
#include <type_traits>
#include <cstring>
#include <cmath>
#include "types.h"
#include "memory.h"
#include "history.h"
#include "mask.h"

namespace stockcut {

static_assert(sizeof(Vec4f) == 16 && alignof(Vec4f) == 16 && std::is_trivially_copyable_v<Vec4f>);
static_assert(sizeof(Vec4u) == 16 && alignof(Vec4u) == 16 && std::is_trivially_copyable_v<Vec4u>);
static_assert(sizeof(Vec4i) == 16 && alignof(Vec4i) == 16 && std::is_trivially_copyable_v<Vec4i>);

namespace law {

// ============================================================================
// 1. CORE C++20 CONCEPTS (COMPILE-TIME PHYSICAL & ALGEBRAIC ENFORCEMENT)
// ============================================================================
enum class Tier : u8 {
    Static = 0u, // Cold-path written once; 0 B/frame hot-path traffic
    Layout = 1u, // Recomputed ONLY when layout dirty bit is set
    Frame  = 2u  // 60-240 FPS animated SoA vec4 lanes resident in L1D cache
};

template <typename T, usize Align = 16u>
concept Lane =
    std::is_standard_layout_v<T> &&
    std::is_trivially_copyable_v<T> &&
    (alignof(T) >= Align) &&
    ((sizeof(T) % 16u) == 0u || (sizeof(T) == 8u && Align <= 8u) || (sizeof(T) == 4u && Align <= 4u));

template <typename T>
concept Aligned =
    std::is_standard_layout_v<T> &&
    (alignof(T) >= 64u) &&
    ((sizeof(T) % 64u) == 0u);

template <typename T>
concept Packet =
    std::is_standard_layout_v<T> &&
    std::is_trivially_copyable_v<T> &&
    ((sizeof(T) % 16u) == 0u) &&
    (alignof(T) >= 16u);

template <typename P>
concept Plane = requires(P& p, const P& cp) {
    { P::kTier }     -> std::convertible_to<Tier>;
    { P::kCapacity } -> std::convertible_to<u32>;
    typename P::LaneType;
    requires Lane<typename P::LaneType, alignof(typename P::LaneType)>;
    requires (P::kCapacity % 16u) == 0u; // 16-lane work partition => 0 cross-thread false sharing
    { p.data() }  -> std::same_as<typename P::LaneType*>;
    { cp.data() } -> std::same_as<const typename P::LaneType*>;
};

template <typename M>
concept Monoid =
    std::is_trivially_copyable_v<M> &&
    requires(const M& a, const M& b) {
        { M::identity() }    -> std::same_as<M>;
        { M::compose(a, b) } -> std::same_as<M>;
    };

template <typename L>
concept Spec = requires {
    { L::kTier }   -> std::convertible_to<Tier>;
    { L::kPlane }  -> std::convertible_to<u8>;
    { L::kLane }   -> std::convertible_to<u8>;
    { L::kImpact } -> std::convertible_to<u8>;
};

template <typename R>
concept Ring = requires(R& r, const R& cr) {
    { R::DEPTH } -> std::convertible_to<usize>;
    requires (R::DEPTH >= 2u);
    { r.advance() } noexcept;
    { r.current() };
    { cr.index() } -> std::convertible_to<u32>;
};

template <typename K, typename PlaneT>
concept Kernel = Plane<PlaneT> && requires(K& k, PlaneT& p, u32 begin, u32 end) {
    { k.run_range(p, begin, end) } noexcept -> std::same_as<void>;
};

template <typename M>
concept Bitset = detail::BitSource<M> && requires(M& m, const M& cm, usize idx) {
    { M::BITS }        -> std::convertible_to<usize>;
    { M::BLOCK_COUNT } -> std::convertible_to<usize>;
    { M::kFixedWords } -> std::convertible_to<u32>;
    { M::kIsDynamic }  -> std::convertible_to<bool>;
    { cm.test_bit(idx) } noexcept -> std::convertible_to<bool>;
    { m.set_bit(idx) } noexcept;
    { m.clear_bit(idx) } noexcept;
    { m.clear() } noexcept;
};

// ============================================================================
// 2. BOUNDED INDEX & NON-ZERO TOKEN (VALID-BY-CONSTRUCTION — 0 HOT-PATH IFs!)
// ============================================================================
template <u32 Limit>
struct Index {
    static_assert(Limit > 0u && (Limit & (Limit - 1u)) == 0u,
                  "law::Index Limit must be a power-of-2");
    static constexpr u32 kLimit = Limit;
    static constexpr u32 kMask  = Limit - 1u;

    u32 raw;

    [[nodiscard]] [[gnu::always_inline]] static constexpr Index from_boundary(u32 v) noexcept {
        return Index{ v & kMask };
    }
    [[nodiscard]] [[gnu::always_inline]] static constexpr Index unchecked(u32 v) noexcept {
        return Index{ v };
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 value() const noexcept { return raw; }
    [[nodiscard]] [[gnu::always_inline]] constexpr operator u32() const noexcept { return raw; }
};

struct Token {
    Key raw;
    [[nodiscard]] [[gnu::always_inline]] static constexpr Token from_hash(Key h) noexcept {
        return Token{ h | static_cast<Key>(h == 0ULL) };
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr Key value() const noexcept { return raw; }
    [[nodiscard]] [[gnu::always_inline]] constexpr operator Key() const noexcept { return raw; }
};
static_assert(sizeof(Token) == 8 && std::is_trivially_copyable_v<Token>);

// ============================================================================
// 3. ZERO-FALSE-SHARING PARALLEL WORK SLICE (16 LANES = 64B f32 / 256B Vec4f)
// ============================================================================
struct Slice {
    static constexpr u32 kAlignLanes = 16u;
    u32 begin = 0u;
    u32 end   = 0u;

    [[nodiscard]] [[gnu::always_inline]] constexpr bool empty() const noexcept { return begin >= end; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 size() const noexcept { return (end > begin) ? (end - begin) : 0u; }

    [[nodiscard]] [[gnu::always_inline]] static constexpr Slice partition(
        u32 total, u32 workerIdx, u32 workerCount
    ) noexcept {
        if (total == 0u || workerCount == 0u || workerIdx >= workerCount) return {};
        const u32 blocks = (total + kAlignLanes - 1u) / kAlignLanes;
        const u32 perW   = (blocks + workerCount - 1u) / workerCount;
        const u32 b      = workerIdx * perW * kAlignLanes;
        if (b >= total) return {};
        const u32 e      = b + perW * kAlignLanes;
        return { b, (e < total) ? e : total };
    }
};
static_assert((Slice::kAlignLanes * sizeof(float)) == 64u &&
              (Slice::kAlignLanes * 16u) == 256u,
              "law::Slice must align to exact 64B (float) and 256B (Vec4f) cachelines (0 false sharing)");

// ============================================================================
// 4. FREQUENCY-PARTITIONED SoA SLAB (Zero False Sharing, SIMD128 & Slice Ready)
// ============================================================================
template <typename LaneT, Tier Freq, u32 Capacity = 4096u>
    requires Lane<LaneT, alignof(LaneT)>
struct alignas(64) Slab {
    static_assert((Capacity % 16u) == 0u,
                  "law::Slab Capacity must be a multiple of 16 for 256B thread partitions");
    static constexpr Tier kTier     = Freq;
    static constexpr u32  kCapacity = Capacity;
    using LaneType = LaneT;

    AlignedPtr<LaneT[]> lanes;
    u32                 allocated = 0u;

    inline void ensure_allocated(u32 minCount = Capacity) noexcept {
        const u32 want = (minCount + 15u) & ~15u;
        if (allocated >= want) return;
        const u32 target = (want <= Capacity) ? want : Capacity;
        AlignedPtr<LaneT[]> next = make_unique_aligned_uninit<LaneT[]>(target);
        std::memset(next.get(), 0, sizeof(LaneT) * target);
        if (allocated > 0u) {
            std::memcpy(next.get(), lanes.get(), sizeof(LaneT) * allocated);
        }
        lanes = std::move(next);
        allocated = target;
    }

    inline void clear_slice(Slice sl) noexcept {
        if (!sl.empty()) std::memset(lanes.get() + sl.begin, 0, sizeof(LaneT) * sl.size());
    }

    inline void clear_range(u32 begin, u32 end) noexcept {
        clear_slice(Slice{ begin, end });
    }

    [[nodiscard]] [[gnu::always_inline]] inline LaneT* data() noexcept { return lanes.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline const LaneT* data() const noexcept { return lanes.get(); }
    [[nodiscard]] [[gnu::always_inline]] inline LaneT& operator[](u32 i) noexcept { return lanes[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline const LaneT& operator[](u32 i) const noexcept { return lanes[i]; }
};

// Unified Dispatch directly over ANY stockcut::detail::BitSource (Mask<u64[], 4> or lazy BitExpr!)
template <Tier ExpectedTier, detail::BitSource MaskT, Plane PlaneT, typename Fn>
[[gnu::always_inline]] inline void dispatch(
    const MaskT& dirtyMask,
    PlaneT& plane,
    Fn&& fn
) noexcept {
    static_assert(PlaneT::kTier == ExpectedTier,
                  "Compile-time frequency violation: mismatched law::Tier on law::Slab!");
    if constexpr (ExpectedTier == Tier::Static) {
        return; // Zero hot-path instructions for Static tier
    } else {
        dirtyMask.for_each_active([&](u32 idx) noexcept {
            fn(plane, idx);
        });
    }
}

// ============================================================================
// 5. SINGLE SOURCE OF TRUTH ATOMIC CLOCK (EXACT 1 L1 CACHELINE = 64B)
// ============================================================================
struct alignas(64) Clock {
    RelaxedAtomic<u32> seq{0u};                  //  0.. 3: Seqlock (odd = writing, even = stable)
    RelaxedAtomic<u32> stateFlags{0u};           //  4.. 7: bit0=playing, bit1=looping, bit2=exporting
    double             anchorPosMs   = 0.0;      //  8..15: Timeline ms at anchor
    double             anchorMonoMs  = 0.0;      // 16..23: Monotonic clock ms at anchor
    double             durationMs    = 0.0;      // 24..31: Project duration SSOT (ms)
    float              rate          = 1.0f;     // 32..35: Playback speed multiplier
    float              vsyncPeriodMs = 16.6667f; // 36..39: Calibrated display period
    u64                frameCounter  = 0ULL;     // 40..47: Monotonic rendered frame counter
    double             lastNowMs     = 0.0;      // 48..55: Last evaluated timeline ms
    u64                pad64         = 0ULL;     // 56..63: Explicit cacheline pad

    inline void publish(bool playing, double posMs, double monoMs, double durMs, float playRate, u32 extraFlags = 0u) noexcept {
        const u32 s = seq.load() + 1u;
        seq.store(s);
        std::atomic_thread_fence(std::memory_order_release);
        anchorPosMs  = posMs;
        anchorMonoMs = monoMs;
        durationMs   = durMs;
        rate         = playRate;
        lastNowMs    = posMs;
        stateFlags.store(static_cast<u32>(playing ? 1u : 0u) | (extraFlags & ~1u));
        std::atomic_thread_fence(std::memory_order_release);
        seq.store(s + 1u);
    }

    [[nodiscard]] [[gnu::always_inline]] inline double sample_now_ms(double monoMs) const noexcept {
        if ((stateFlags.load() & 1u) == 0u) return anchorPosMs;
        double t = anchorPosMs + (monoMs - anchorMonoMs) * static_cast<double>(rate);
        if (durationMs > 0.0 && t >= durationMs) {
            t = std::fmod(t, durationMs);
            if (t < 0.0) t += durationMs;
        }
        return t < 0.0 ? 0.0 : t;
    }
};
static_assert(sizeof(Clock) == 64u && alignof(Clock) == 64u &&
              std::is_standard_layout_v<Clock>,
              "law::Clock must occupy exactly 1 L1 cacheline (64B)");

} // namespace law
} // namespace stockcut
