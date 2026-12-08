// ============================================================================
// CoreEngine - Radix-64 Contiguous Arena & Unified Mask<Spec, Blocks>
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC — 1 BITKERNEL, 1 CRTP BASE, 1 MASK]:
// - Arena<T, Capacity, InlineLimitBytes>: Cây Bitmask Radix-64 O(1) + mảng T phẳng.
// - detail::BitKernel : 1 lõi SIMD128 tổng quát (unroll cứng cho mọi kFixedWords = N
//                       + 1 tail cold dùng chung khi vượt kFixedWords, 0 hardcode 4!).
// - detail::BitBase<D>: 1 lớp nền CRTP dùng chung cho cả Mask & BitExpr.
// - Mask<Spec, Blocks>: 1 template duy nhất bao phủ toàn bộ miền mặt nạ bit:
//   * Mask<u64> / Mask<u64[N]>: N tầng tĩnh POD (SIMD128 unrolled, 0 heap)
//   * Mask<u64*, K> / const*  : Non-owning Bank View (kFixedWords = K, 0 null-check)
//   * Mask<u64[], Blocks=4>   : Lõi mảng tĩnh words_[Blocks] (0 pointer-aliasing!)
//                               + đuôi mở rộng lạnh ext_ + Bank lồng trực tiếp
//   * Mask<Enum, Bits>        : Mặt nạ enum gọn nhẹ 32/64-bit (EnumBitmask = using)
// ============================================================================
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <concepts>
#include <type_traits>
#include "types.h"
#include "memory.h"

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

// ============================================================================
// 1. Arena<T, Capacity, InlineLimitBytes>: Cây Bitmask Phân Cấp Radix-64 O(1)
//    Hỗ trợ cả T có payload lẫn T = void (RadixMask<Capacity>, 0 byte payload!)
// ============================================================================
template <typename T, usize Capacity, usize InlineLimitBytes = 64 * 1024>
struct alignas(64) Arena {
    static_assert((std::is_void_v<T> || std::is_trivially_copyable_v<T>) && Capacity >= 1,
                  "T must be void or trivially copyable and Capacity >= 1");
    using PayloadT = std::conditional_t<std::is_void_v<T>, u8, T>;
    static constexpr usize kMaxLevels = 11;

    static constexpr usize kLevels = [] {
        usize n = Capacity, l = 0;
        for (;;) { ++l; n = (n + 63) / 64; if (n <= 1) break; }
        return l;
    }();

    static constexpr auto kOffset = [] {
        MultiArray<usize, kMaxLevels + 1> o{};
        usize n = Capacity, off = 0;
        for (usize l = 0; l < kLevels; ++l) {
            o[l] = off;
            n = (n + 63) / 64;
            off += n;
        }
        o[kLevels] = off;
        return o;
    }();

    static constexpr usize kMaskWords  = kOffset[kLevels];
    static constexpr usize kMaskBytes  = ((kMaskWords * sizeof(u64)) + 63) & ~usize(63);
    static constexpr usize kDataBytes  = std::is_void_v<T> ? 0u : (Capacity * sizeof(PayloadT));
    static constexpr usize kTotal      = kMaskBytes + kDataBytes;
    static constexpr bool  kInline     = kTotal <= InlineLimitBytes;
    static constexpr usize CAPACITY    = Capacity;
    static constexpr usize BLOCK_COUNT = (Capacity + 63) / 64;
    static constexpr usize BLOCKS      = BLOCK_COUNT;
    static constexpr usize BYTE_SIZE   = kDataBytes;

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&& o) noexcept {
        if constexpr (kInline) std::memcpy(inlineStorage.data(), o.inlineStorage.data(), kTotal);
        else storage = std::move(o.storage);
    }
    Arena& operator=(Arena&& o) noexcept {
        if (this != &o) {
            if constexpr (kInline) std::memcpy(inlineStorage.data(), o.inlineStorage.data(), kTotal);
            else storage = std::move(o.storage);
        }
        return *this;
    }
    Arena() noexcept {
        if constexpr (!kInline) storage = make_unique_aligned_uninit<u8[]>(kTotal);
        clear_marks();
    }

    [[gnu::always_inline]] inline u8* base() noexcept { if constexpr (kInline) return inlineStorage.data(); else return storage.get(); }
    [[gnu::always_inline]] inline const u8* base() const noexcept { if constexpr (kInline) return inlineStorage.data(); else return storage.get(); }
    [[gnu::always_inline]] inline u64* mask() noexcept { return reinterpret_cast<u64*>(base()); }
    [[gnu::always_inline]] inline const u64* mask() const noexcept { return reinterpret_cast<const u64*>(base()); }
    [[gnu::always_inline]] inline PayloadT* data() noexcept requires (!std::is_void_v<T>) { return reinterpret_cast<PayloadT*>(base() + kMaskBytes); }
    [[gnu::always_inline]] inline const PayloadT* data() const noexcept requires (!std::is_void_v<T>) { return reinterpret_cast<const PayloadT*>(base() + kMaskBytes); }
    [[nodiscard]] [[gnu::always_inline]] inline PayloadT& operator[](usize i) noexcept requires (!std::is_void_v<T>) { return data()[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline const PayloadT& operator[](usize i) const noexcept requires (!std::is_void_v<T>) { return data()[i]; }
    [[nodiscard]] [[gnu::always_inline]] inline u64 leaf_word(usize blockIdx) const noexcept { return mask()[kOffset[0] + blockIdx]; }
    [[nodiscard]] [[gnu::always_inline]] inline bool test_mark(usize i) const noexcept {
        return (i < Capacity) && (((mask()[kOffset[0] + (i >> 6)] >> (i & 63)) & 1ULL) != 0ULL);
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool any() const noexcept { return mask()[kOffset[kLevels - 1]] != 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] inline bool empty() const noexcept { return !any(); }
    [[nodiscard]] [[gnu::always_inline]] inline u64 summary() const noexcept { return any() ? 1ULL : 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] inline u64 presence() const noexcept {
        if constexpr (kLevels >= 2) return mask()[kOffset[1]];
        else return (mask()[0] != 0ULL) ? 1ULL : 0ULL;
    }
    // O(kLevels) Hardware ctzll top-down descent: smallest active index or Capacity if empty (1..3 ops, 0 loops!)
    [[nodiscard]] [[gnu::always_inline]] inline u32 first_active() const noexcept {
        const u64* m = mask();
        const u64 top = m[kOffset[kLevels - 1]];
        if (top == 0ULL) [[unlikely]] return static_cast<u32>(Capacity);
        usize idx = BitOps<u64>::lsb(top);
        if constexpr (kLevels >= 2) {
            #pragma clang loop unroll(full)
            for (usize lv = kLevels - 1; lv-- > 0; ) {
                idx = (idx << 6) | BitOps<u64>::lsb(m[kOffset[lv] + idx]);
            }
        }
        return (idx < Capacity) ? static_cast<u32>(idx) : static_cast<u32>(Capacity);
    }
    [[gnu::always_inline]] inline void clear_marks() noexcept { std::memset(base(), 0, kMaskBytes); }
    [[gnu::always_inline]] inline void clear() noexcept { clear_marks(); }
    [[gnu::always_inline]] inline void set_mark(usize i, bool v = true) noexcept {
        if (i >= Capacity) [[unlikely]] return;
        u64* m = mask();
        #pragma clang loop unroll(full)
        for (usize l = 0; l < kLevels; ++l) {
            u64& w = m[kOffset[l] + (i >> 6)];
            const bool was = (w != 0ULL);
            const usize s = i & 63;
            w = (w & ~(1ULL << s)) | (static_cast<u64>(v) << s);
            const bool now = (w != 0ULL);
            if (was == now) break;
            i >>= 6;
            v = now;
        }
    }
    [[gnu::always_inline]] inline void set(usize i, const PayloadT& val) noexcept requires (!std::is_void_v<T>) { if (i >= Capacity) [[unlikely]] return; data()[i] = val; set_mark(i, true); }
    [[gnu::always_inline]] inline void set(usize i) noexcept requires (std::is_void_v<T>) { set_mark(i, true); }
    [[gnu::always_inline]] inline void erase(usize i) noexcept { set_mark(i, false); }
    [[nodiscard]] [[gnu::always_inline]] inline bool test_bit(usize i) const noexcept { return test_mark(i); }

    template <class Op>
    [[gnu::always_inline]] inline void for_each_nonempty_block(Op&& op) const noexcept {
        if constexpr (kLevels == 1) { if (mask()[0] != 0ULL) op(usize(0)); }
        else walk_blocks<kLevels - 1>(0, std::forward<Op>(op));
    }
    template <class Op>
    [[gnu::always_inline]] inline void for_each_active(Op&& op) noexcept {
        if constexpr (std::is_void_v<T>) {
            walk<kLevels - 1>(0, [&](usize i) { op(static_cast<u32>(i)); });
        } else {
            PayloadT* d = data();
            walk<kLevels - 1>(0, [&](usize i) {
                if constexpr (std::is_invocable_v<Op, PayloadT&, u32>) op(d[i], static_cast<u32>(i));
                else if constexpr (std::is_invocable_v<Op, PayloadT&>) op(d[i]);
                else op(static_cast<u32>(i));
            });
        }
    }
    template <class Op>
    [[gnu::always_inline]] inline void for_each_active(Op&& op) const noexcept {
        if constexpr (std::is_void_v<T>) {
            walk<kLevels - 1>(0, [&](usize i) { op(static_cast<u32>(i)); });
        } else {
            const PayloadT* d = data();
            walk<kLevels - 1>(0, [&](usize i) {
                if constexpr (std::is_invocable_v<Op, const PayloadT&, u32>) op(d[i], static_cast<u32>(i));
                else if constexpr (std::is_invocable_v<Op, const PayloadT&>) op(d[i]);
                else op(static_cast<u32>(i));
            });
        }
    }
    // O(kLevels + hits) Range Walk: visits ONLY active bits in [loIncl, hiIncl] with subtree pruning!
    template <class Op>
    [[gnu::always_inline]] inline void for_each_active_range(u32 loIncl, u32 hiIncl, Op&& op) const noexcept {
        if (loIncl > hiIncl || loIncl >= Capacity || empty()) return;
        const usize hi = (hiIncl < Capacity) ? static_cast<usize>(hiIncl) : (Capacity - 1u);
        walk_range<kLevels - 1>(0, static_cast<usize>(loIncl), hi, [&](usize i) {
            if constexpr (std::is_void_v<T>) {
                op(static_cast<u32>(i));
            } else {
                const PayloadT* d = data();
                if constexpr (std::is_invocable_v<Op, const PayloadT&, u32>) op(d[i], static_cast<u32>(i));
                else if constexpr (std::is_invocable_v<Op, const PayloadT&>) op(d[i]);
                else op(static_cast<u32>(i));
            }
        });
    }
    template <class Op>
    [[gnu::always_inline]] inline void for_each_active_below(u32 limitExcl, Op&& op) const noexcept {
        if (limitExcl == 0u) return;
        for_each_active_range(0u, limitExcl - 1u, std::forward<Op>(op));
    }

private:
    template <usize Lv, class F>
    [[gnu::always_inline]] inline void walk(usize wordIdx, F&& f) const noexcept {
        u64 a = mask()[kOffset[Lv] + wordIdx];
        while (a) {
            const usize child = (wordIdx << 6) | BitOps<u64>::pop_lsb(a);
            if constexpr (Lv == 0) { if (child < Capacity) [[likely]] f(child); }
            else walk<Lv - 1>(child, f);
        }
    }
    template <usize Lv, class F>
    [[gnu::always_inline]] inline void walk_range(usize wordIdx, usize loIncl, usize hiIncl, F&& f) const noexcept {
        constexpr usize shift = Lv * 6u;
        const usize wordBase = (wordIdx == 0u) ? 0u : (wordIdx << (shift + 6u));
        const usize bitLo = (loIncl > wordBase) ? ((loIncl - wordBase) >> shift) : 0u;
        if (bitLo >= 64u || hiIncl < wordBase) return;
        usize bitHi = (hiIncl - wordBase) >> shift;
        if (bitHi > 63u) bitHi = 63u;
        if (bitLo > bitHi) return;
        const u64 rangeMask = ((~0ULL) << bitLo) & ((~0ULL) >> (63u - bitHi));
        u64 a = mask()[kOffset[Lv] + wordIdx] & rangeMask;
        while (a) {
            const usize child = (wordIdx << 6) | BitOps<u64>::pop_lsb(a);
            if constexpr (Lv == 0) { if (child < Capacity) [[likely]] f(child); }
            else walk_range<Lv - 1>(child, loIncl, hiIncl, f);
        }
    }
    template <usize Lv, class F>
    [[gnu::always_inline]] inline void walk_blocks(usize wordIdx, F&& f) const noexcept {
        u64 a = mask()[kOffset[Lv] + wordIdx];
        while (a) {
            const usize child = (wordIdx << 6) | BitOps<u64>::pop_lsb(a);
            if constexpr (Lv == 1) { if (child < BLOCK_COUNT) [[likely]] f(child); }
            else walk_blocks<Lv - 1>(child, f);
        }
    }
    struct EmptyStorage {};
    template <usize Bytes>
    struct alignas(64) AlignedBytes {
        u8 raw[Bytes];
        [[gnu::always_inline]] inline u8* data() noexcept { return raw; }
        [[gnu::always_inline]] inline const u8* data() const noexcept { return raw; }
    };
    [[no_unique_address]] std::conditional_t<kInline, AlignedBytes<kInline ? kTotal : 1>, EmptyStorage> inlineStorage; // KHONG CO {}: clear_marks() only zeroes kMaskBytes
    [[no_unique_address]] std::conditional_t<!kInline, AlignedPtr<u8[]>, EmptyStorage> storage{};
};

// Pure zero-payload Radix-64 hierarchical bitmask (alias of Arena<void, Capacity> — zero duplicate tree!)
template <usize Capacity, usize InlineLimitBytes = 64 * 1024>
using RadixMask = Arena<void, Capacity, InlineLimitBytes>;

// ============================================================================
// 2. UNIFIED SELF-ADAPTING Mask<Spec, Blocks>
// ============================================================================
template <typename Spec = u64[], usize Blocks = 4>
struct Mask;

namespace detail {

template <typename T>
concept BitSource = requires(const T& x, u32 w) {
    { T::kFixedWords }   -> std::convertible_to<u32>;
    { x.word_count() }   -> std::convertible_to<u32>;
    { x.has_tail() }     -> std::convertible_to<bool>;
    { x.tail_summary() } -> std::convertible_to<u64>;
    { x.word(w) }        -> std::convertible_to<u64>;
};

template <typename T>
concept BitSourceRef = BitSource<std::remove_cvref_t<T>>;

template <typename T> struct is_fixed_mask : std::false_type {};
template <usize U> struct is_fixed_mask<Mask<u64, U>> : std::true_type {};
template <usize N, usize U> struct is_fixed_mask<Mask<u64[N], U>> : std::true_type {};

template <typename L, typename R>
inline constexpr bool is_same_fixed_mask_v =
    is_fixed_mask<std::remove_cvref_t<L>>::value &&
    std::is_same_v<std::remove_cvref_t<L>, std::remove_cvref_t<R>>;

struct OpOr {
    static constexpr u64 apply(u64 a, u64 b) noexcept { return a | b; }
#if defined(__wasm_simd128__)
    static inline v128_t apply_v128(v128_t a, v128_t b) noexcept { return wasm_v128_or(a, b); }
#endif
};
struct OpAnd {
    static constexpr u64 apply(u64 a, u64 b) noexcept { return a & b; }
#if defined(__wasm_simd128__)
    static inline v128_t apply_v128(v128_t a, v128_t b) noexcept { return wasm_v128_and(a, b); }
#endif
};
struct OpXor {
    static constexpr u64 apply(u64 a, u64 b) noexcept { return a ^ b; }
#if defined(__wasm_simd128__)
    static inline v128_t apply_v128(v128_t a, v128_t b) noexcept { return wasm_v128_xor(a, b); }
#endif
};
struct OpSub {
    static constexpr u64 apply(u64 a, u64 b) noexcept { return a & ~b; }
#if defined(__wasm_simd128__)
    static inline v128_t apply_v128(v128_t a, v128_t b) noexcept { return wasm_v128_andnot(a, b); }
#endif
};

template <typename Op, typename L, typename R>
struct BitExpr;

template <typename T> struct is_bit_expr : std::false_type {};
template <typename Op, typename L, typename R>
struct is_bit_expr<BitExpr<Op, L, R>> : std::true_type {};

template <typename T> struct is_mask_view : std::false_type {};
template <usize K> struct is_mask_view<Mask<u64*, K>> : std::true_type {};
template <usize K> struct is_mask_view<Mask<const u64*, K>> : std::true_type {};

template <typename T>
using ExprOperand = std::conditional_t<
    !std::is_lvalue_reference_v<T> ||
    is_bit_expr<std::remove_cvref_t<T>>::value ||
    is_mask_view<std::remove_cvref_t<T>>::value ||
    (sizeof(std::remove_cvref_t<T>) <= 16 && std::is_trivially_copyable_v<std::remove_cvref_t<T>>),
    std::remove_cvref_t<T>,
    const std::remove_cvref_t<T>&
>;

// Sentinel bằng 0 cho các view mặc định (tổng quát cho mọi K <= 8)
alignas(16) inline constexpr u64 kZeroSentinel[8] = {};

[[nodiscard]] [[gnu::always_inline]] inline constexpr u64 tail_bit(u32 ew) noexcept {
    return 1ULL << ((ew < 63u) ? ew : 63u);
}

// ============================================================================
// 2A. BitKernel: 1 Lõi SIMD128 Tổng Quát Duy Nhất (Compile-Time Unroll Mọi K!)
//     - Zero hardcode Blocks == 4
//     - Zero pointer aliasing trên mảng cố định u64[K]
//     - Hardware wasm_u8x16_popcnt cho K >= 4
//     - 1 tail helper noinline duy nhất dùng chung khi has_tail() != 0
// ============================================================================
struct BitKernel {
    template <u32 K>
    [[gnu::always_inline]] static inline void clear_fixed(u64* __restrict p) noexcept {
#if defined(__wasm_simd128__)
        if constexpr (K >= 2u) {
            const v128_t z = wasm_i64x2_splat(0LL);
            #pragma clang loop unroll(full)
            for (u32 w = 0u; w + 1u < K; w += 2u) wasm_v128_store(&p[w], z);
            if constexpr ((K & 1u) != 0u) p[K - 1u] = 0ULL;
            return;
        }
#endif
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < K; ++w) p[w] = 0ULL;
    }

    template <u32 K>
    [[gnu::always_inline]] static inline void copy_fixed(u64* __restrict dst, const u64* src) noexcept {
#if defined(__wasm_simd128__)
        if constexpr (K >= 2u) {
            #pragma clang loop unroll(full)
            for (u32 w = 0u; w + 1u < K; w += 2u) wasm_v128_store(&dst[w], wasm_v128_load(&src[w]));
            if constexpr ((K & 1u) != 0u) dst[K - 1u] = src[K - 1u];
            return;
        }
#endif
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < K; ++w) dst[w] = src[w];
    }

    template <u32 K, BitSource Src>
    [[gnu::always_inline]] static inline void eval_fixed(u64* __restrict dst, const Src& src) noexcept {
        constexpr u32 V = (K < Src::kFixedWords) ? K : Src::kFixedWords;
        u32 w = 0u;
#if defined(__wasm_simd128__)
        if constexpr (V >= 2u) {
            #pragma clang loop unroll(full)
            for (; w + 1u < V; w += 2u) wasm_v128_store(&dst[w], src.fixed_v128(w));
        }
#endif
        #pragma clang loop unroll(full)
        for (; w < V; ++w) dst[w] = src.fixed_word(w);
        #pragma clang loop unroll(full)
        for (; w < K; ++w) dst[w] = src.word(w);
    }

    template <typename Op, u32 K, BitSource Src>
    [[gnu::always_inline]] static inline void apply_fixed(u64* __restrict dst, const Src& src) noexcept {
        constexpr u32 V = (K < Src::kFixedWords) ? K : Src::kFixedWords;
        u32 w = 0u;
#if defined(__wasm_simd128__)
        if constexpr (V >= 2u) {
            #pragma clang loop unroll(full)
            for (; w + 1u < V; w += 2u) {
                wasm_v128_store(&dst[w], Op::apply_v128(wasm_v128_load(&dst[w]), src.fixed_v128(w)));
            }
        }
#endif
        #pragma clang loop unroll(full)
        for (; w < V; ++w) dst[w] = Op::apply(dst[w], src.fixed_word(w));
        #pragma clang loop unroll(full)
        for (; w < K; ++w) dst[w] = Op::apply(dst[w], src.word(w));
    }

    template <BitSource Src>
    [[gnu::noinline]] static bool any_tail_cold(const Src& src) noexcept {
        if (src.tail_summary() == 0ULL) return false;
        const u32 n = src.word_count();
        u32 w = Src::kFixedWords;
#if defined(__wasm_simd128__)
        if (!std::is_constant_evaluated()) {
            v128_t acc = wasm_i64x2_splat(0LL);
            for (; w + 3u < n; w += 4u) {
                acc = wasm_v128_or(acc, wasm_v128_or(src.word_v128(w), src.word_v128(w + 2u)));
            }
            for (; w + 1u < n; w += 2u) {
                acc = wasm_v128_or(acc, src.word_v128(w));
            }
            if (wasm_v128_any_true(acc)) return true;
        }
#endif
        for (; w < n; ++w) if (src.word(w) != 0ULL) return true;
        return false;
    }

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static constexpr bool any_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        if constexpr (K == 1u) {
            if (src.fixed_word(0u) != 0ULL) return true;
        } else if constexpr (K >= 2u) {
#if defined(__wasm_simd128__)
            if (!std::is_constant_evaluated()) {
                v128_t acc = src.fixed_v128(0u);
                #pragma clang loop unroll(full)
                for (u32 w = 2u; w + 1u < K; w += 2u) acc = wasm_v128_or(acc, src.fixed_v128(w));
                if (wasm_v128_any_true(acc)) return true;
                if constexpr ((K & 1u) != 0u) { if (src.fixed_word(K - 1u) != 0ULL) return true; }
                return src.has_tail() && any_tail_cold(src);
            }
#endif
            u64 acc = 0ULL;
            #pragma clang loop unroll(full)
            for (u32 w = 0u; w < K; ++w) acc |= src.fixed_word(w);
            if (acc != 0ULL) return true;
        }
        return src.has_tail() && any_tail_cold(src);
    }

    template <BitSource Src>
    [[gnu::noinline]] static u64 fold_or_tail_cold(const Src& src) noexcept {
        if (src.tail_summary() == 0ULL) return 0ULL;
        u64 acc = 0ULL;
        const u32 n = src.word_count();
        u32 w = Src::kFixedWords;
#if defined(__wasm_simd128__)
        if (!std::is_constant_evaluated()) {
            v128_t vacc = wasm_i64x2_splat(0LL);
            for (; w + 3u < n; w += 4u) {
                vacc = wasm_v128_or(vacc, wasm_v128_or(src.word_v128(w), src.word_v128(w + 2u)));
            }
            for (; w + 1u < n; w += 2u) {
                vacc = wasm_v128_or(vacc, src.word_v128(w));
            }
            acc = wasm_u64x2_extract_lane(vacc, 0) | wasm_u64x2_extract_lane(vacc, 1);
        }
#endif
        for (; w < n; ++w) acc |= src.word(w);
        return acc;
    }

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static constexpr u64 fold_or_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        u64 acc = 0ULL;
        if constexpr (K == 1u) {
            acc = src.fixed_word(0u);
        } else if constexpr (K >= 2u) {
#if defined(__wasm_simd128__)
            if (!std::is_constant_evaluated()) {
                v128_t vacc = src.fixed_v128(0u);
                #pragma clang loop unroll(full)
                for (u32 w = 2u; w + 1u < K; w += 2u) vacc = wasm_v128_or(vacc, src.fixed_v128(w));
                acc = wasm_u64x2_extract_lane(vacc, 0) | wasm_u64x2_extract_lane(vacc, 1);
                if constexpr ((K & 1u) != 0u) acc |= src.fixed_word(K - 1u);
                if (src.has_tail()) [[unlikely]] acc |= fold_or_tail_cold(src);
                return acc;
            }
#endif
            #pragma clang loop unroll(full)
            for (u32 w = 0u; w < K; ++w) acc |= src.fixed_word(w);
        }
        if (src.has_tail()) [[unlikely]] acc |= fold_or_tail_cold(src);
        return acc;
    }

    template <BitSource Src>
    [[gnu::noinline]] static u32 popcount_tail_cold(const Src& src) noexcept {
        u64 ts = src.tail_summary();
        if (ts == 0ULL) return 0u;
        u32 total = 0u;
        const u32 n = src.word_count();
        constexpr u32 K = Src::kFixedWords;
        // Hierarchical 64-word skip: touches ONLY non-zero extended words!
        u64 lo = ts & ~(1ULL << 63u);
        while (lo != 0ULL) {
            const u32 ew = BitOps<u64>::pop_lsb(lo);
            const u32 w = K + ew;
            if (w >= n) break;
            total += BitOps<u64>::popcount64(src.word(w));
        }
        if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
            for (u32 w = K + 63u; w < n; ++w) total += BitOps<u64>::popcount64(src.word(w));
        }
        return total;
    }

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline u32 popcount_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        u32 total = 0u;
#if defined(__wasm_simd128__)
        if constexpr (K >= 4u) {
            v128_t acc32 = wasm_i32x4_splat(0);
            u32 w = 0u;
            #pragma clang loop unroll(full)
            for (; w + 3u < K; w += 4u) {
                const v128_t p0 = wasm_i8x16_popcnt(src.fixed_v128(w));
                const v128_t p1 = wasm_i8x16_popcnt(src.fixed_v128(w + 2u));
                const v128_t s16 = wasm_i16x8_add(
                    wasm_u16x8_extadd_pairwise_u8x16(p0),
                    wasm_u16x8_extadd_pairwise_u8x16(p1));
                acc32 = wasm_i32x4_add(acc32, wasm_u32x4_extadd_pairwise_u16x8(s16));
            }
            if constexpr ((K & 2u) != 0u) {
                const v128_t p0 = wasm_i8x16_popcnt(src.fixed_v128(w));
                acc32 = wasm_i32x4_add(acc32, wasm_u32x4_extadd_pairwise_u16x8(wasm_u16x8_extadd_pairwise_u8x16(p0)));
                w += 2u;
            }
            const v128_t sum2 = wasm_i32x4_add(acc32, wasm_i32x4_shuffle(acc32, acc32, 2, 3, 0, 1));
            total = static_cast<u32>(wasm_i32x4_extract_lane(sum2, 0) + wasm_i32x4_extract_lane(sum2, 1));
            if constexpr ((K & 1u) != 0u) total += BitOps<u64>::popcount64(src.fixed_word(K - 1u));
            if (src.has_tail()) [[unlikely]] total += popcount_tail_cold(src);
            return total;
        }
#endif
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < K; ++w) total += BitOps<u64>::popcount64(src.fixed_word(w));
        if (src.has_tail()) [[unlikely]] total += popcount_tail_cold(src);
        return total;
    }

    template <BitSource Src, typename Fn>
    [[gnu::noinline]] static void for_each_hi_cold(const Src& src, Fn&& fn) noexcept {
        constexpr u32 K = Src::kFixedWords;
        for (u32 w = 1u; w < K; ++w) {
            u64 bits = src.fixed_word(w);
            const u32 base = w << 6;
            while (bits) fn(base | BitOps<u64>::pop_lsb(bits));
        }
        if (src.has_tail()) [[unlikely]] {
            u64 ts = src.tail_summary();
            if (ts == 0ULL) return;
            const u32 n = src.word_count();
            u64 lo = ts & ~(1ULL << 63u);
            while (lo != 0ULL) {
                const u32 ew = BitOps<u64>::pop_lsb(lo);
                const u32 w = K + ew;
                if (w >= n) break;
                u64 bits = src.word(w);
                const u32 base = w << 6;
                while (bits) fn(base | BitOps<u64>::pop_lsb(bits));
            }
            if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
                for (u32 w = K + 63u; w < n; ++w) {
                    u64 bits = src.word(w);
                    const u32 base = w << 6;
                    while (bits) fn(base | BitOps<u64>::pop_lsb(bits));
                }
            }
        }
    }

    template <BitSource Src, typename Fn>
    [[gnu::always_inline]] static inline void for_each_source(const Src& src, Fn&& fn) noexcept {
        u64 w0 = src.fixed_word(0u);
        while (w0) fn(BitOps<u64>::pop_lsb(w0));
        if constexpr (Src::kFixedWords > 1u) {
            u64 hi = 0ULL;
            #pragma clang loop unroll(full)
            for (u32 w = 1u; w < Src::kFixedWords; ++w) hi |= src.fixed_word(w);
            if ((hi != 0ULL) | src.has_tail()) [[unlikely]] {
                for_each_hi_cold(src, std::forward<Fn>(fn));
            }
        } else if (src.has_tail()) [[unlikely]] {
            for_each_hi_cold(src, std::forward<Fn>(fn));
        }
    }

    template <BitSource L, BitSource R>
    [[gnu::noinline]] static bool equal_tail_cold(const L& l, const R& r, u32 startW) noexcept {
        const u32 dl = l.word_count();
        const u32 dr = r.word_count();
        const u32 lim = (dl > dr) ? dl : dr;
        u32 w = startW;
#if defined(__wasm_simd128__)
        if (!std::is_constant_evaluated()) {
            v128_t diff = wasm_i64x2_splat(0LL);
            for (; w + 3u < lim; w += 4u) {
                const v128_t d0 = wasm_v128_xor(l.word_v128(w),      r.word_v128(w));
                const v128_t d1 = wasm_v128_xor(l.word_v128(w + 2u), r.word_v128(w + 2u));
                diff = wasm_v128_or(diff, wasm_v128_or(d0, d1));
            }
            for (; w + 1u < lim; w += 2u) {
                diff = wasm_v128_or(diff, wasm_v128_xor(l.word_v128(w), r.word_v128(w)));
            }
            if (wasm_v128_any_true(diff)) return false;
        }
#endif
        for (; w < lim; ++w) if (l.word(w) != r.word(w)) return false;
        return true;
    }

    template <BitSource L, BitSource R>
    [[nodiscard]] [[gnu::always_inline]] static constexpr bool equal(const L& l, const R& r) noexcept {
        constexpr u32 K = (L::kFixedWords < R::kFixedWords) ? L::kFixedWords : R::kFixedWords;
        if constexpr (K == 1u) {
            if (l.fixed_word(0u) != r.fixed_word(0u)) return false;
        } else if constexpr (K >= 2u) {
#if defined(__wasm_simd128__)
            if (!std::is_constant_evaluated()) {
                v128_t diff = wasm_v128_xor(l.fixed_v128(0u), r.fixed_v128(0u));
                #pragma clang loop unroll(full)
                for (u32 w = 2u; w + 1u < K; w += 2u) {
                    diff = wasm_v128_or(diff, wasm_v128_xor(l.fixed_v128(w), r.fixed_v128(w)));
                }
                if (wasm_v128_any_true(diff)) return false;
                if constexpr ((K & 1u) != 0u) { if (l.fixed_word(K - 1u) != r.fixed_word(K - 1u)) return false; }
                if constexpr (L::kFixedWords == R::kFixedWords) {
                    if (!(l.has_tail() | r.has_tail())) [[likely]] return true;
                }
                return equal_tail_cold(l, r, K);
            }
#endif
            u64 diff = 0ULL;
            #pragma clang loop unroll(full)
            for (u32 w = 0u; w < K; ++w) diff |= (l.fixed_word(w) ^ r.fixed_word(w));
            if (diff != 0ULL) return false;
        }
        if constexpr (L::kFixedWords == R::kFixedWords) {
            if (!(l.has_tail() | r.has_tail())) [[likely]] return true;
        }
        return equal_tail_cold(l, r, K);
    }

    template <bool NonEmpty = false, BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline i32 top_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        if constexpr (NonEmpty && K == 1u && !Src::kIsDynamic) {
            return static_cast<i32>(63 - __builtin_clzll(src.fixed_word(0u)));
        }
        if (src.has_tail()) [[unlikely]] {
            const u64 ts = src.tail_summary();
            if (ts != 0ULL) {
                const u32 n = src.word_count();
                if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
                    for (i32 w = static_cast<i32>(n) - 1; w >= static_cast<i32>(K + 63u); --w) {
                        const u64 v = src.word(static_cast<u32>(w));
                        if (v != 0ULL) return (w * 64) + static_cast<i32>(63 - __builtin_clzll(v));
                    }
                }
                u64 lo = ts & ~(1ULL << 63u);
                while (lo != 0ULL) {
                    const u32 ew = static_cast<u32>(63 - __builtin_clzll(lo));
                    lo &= ~(1ULL << ew);
                    const u32 w = K + ew;
                    if (w >= n) continue;
                    const u64 v = src.word(w);
                    if (v != 0ULL) return static_cast<i32>(w * 64u) + static_cast<i32>(63 - __builtin_clzll(v));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (i32 w = static_cast<i32>(K) - 1; w >= 0; --w) {
            const u64 v = src.fixed_word(static_cast<u32>(w));
            if (v != 0ULL) return (w * 64) + static_cast<i32>(63 - __builtin_clzll(v));
        }
        return -1;
    }

    template <bool NonEmpty = false, BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline i32 bottom_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        if constexpr (NonEmpty && K == 1u && !Src::kIsDynamic) {
            return static_cast<i32>(__builtin_ctzll(src.fixed_word(0u)));
        }
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < K; ++w) {
            const u64 v = src.fixed_word(w);
            if (v != 0ULL) return static_cast<i32>(w * 64u + static_cast<u32>(__builtin_ctzll(v)));
        }
        if (src.has_tail()) [[unlikely]] {
            const u64 ts = src.tail_summary();
            if (ts != 0ULL) {
                const u32 n = src.word_count();
                u64 lo = ts & ~(1ULL << 63u);
                while (lo != 0ULL) {
                    const u32 ew = BitOps<u64>::pop_lsb(lo);
                    const u32 w = K + ew;
                    if (w >= n) break;
                    const u64 v = src.word(w);
                    if (v != 0ULL) return static_cast<i32>(w * 64u + static_cast<u32>(__builtin_ctzll(v)));
                }
                if ((ts & (1ULL << 63u)) != 0ULL) [[unlikely]] {
                    for (u32 w = K + 63u; w < n; ++w) {
                        const u64 v = src.word(w);
                        if (v != 0ULL) return static_cast<i32>(w * 64u + static_cast<u32>(__builtin_ctzll(v)));
                    }
                }
            }
        }
        return -1;
    }

    // --- 1 Lõi Tail Duy Nhất Cho Cả Mask<u64[], K> lẫn Mask<u64*, K> (0 lặp code, clean-zero + sparse + SIMD128!) ---
    static inline void clear_tail(u64* __restrict tail, u32 tailCount, u64 oldSum) noexcept {
        if ((oldSum & (1ULL << 63u)) == 0ULL && __builtin_popcountll(oldSum) <= 8) {
            u64 s = oldSum;
            while (s != 0ULL) tail[BitOps<u64>::pop_lsb(s)] = 0ULL;
        } else if (tailCount > 0u) {
            std::memset(tail, 0, static_cast<usize>(tailCount) * sizeof(u64));
        }
    }

    template <u32 K, BitSource Src>
    [[nodiscard]] static inline u64 assign_tail(
        u64* __restrict dstTail, u32 oldCount, u32 needExt, u64 oldSum, const Src& src
    ) noexcept {
        const u64 srcSum = src.tail_summary();
        if constexpr (Src::kFixedWords <= K) {
            if (((srcSum | oldSum) & (1ULL << 63u)) == 0ULL && srcSum != 0ULL && __builtin_popcountll(srcSum) <= 8) {
                u64 stale = oldSum & ~srcSum;
                while (stale != 0ULL) dstTail[BitOps<u64>::pop_lsb(stale)] = 0ULL;
                u64 s = srcSum;
                u64 newSum = 0ULL;
                while (s != 0ULL) {
                    const u32 ew = BitOps<u64>::pop_lsb(s);
                    if (ew < needExt) {
                        const u64 v = src.word(K + ew);
                        dstTail[ew] = v;
                        if (v != 0ULL) newSum |= (1ULL << ew);
                    }
                }
                return newSum;
            }
        }
        u64 sum = 0ULL;
        u32 ew = 0u;
#if defined(__wasm_simd128__)
        const v128_t zero = wasm_i64x2_splat(0LL);
        for (; ew + 1u < needExt; ew += 2u) {
            const v128_t v = src.word_v128(K + ew);
            wasm_v128_store(&dstTail[ew], v);
            const u32 nz = static_cast<u32>(wasm_i64x2_bitmask(wasm_i64x2_ne(v, zero)));
            if (nz != 0u) {
                if (ew < 62u) [[likely]] sum |= (static_cast<u64>(nz) << ew);
                else {
                    if (nz & 1u) sum |= tail_bit(ew);
                    if (nz & 2u) sum |= tail_bit(ew + 1u);
                }
            }
        }
#endif
        for (; ew < needExt; ++ew) {
            const u64 v = src.word(K + ew);
            dstTail[ew] = v;
            if (v != 0ULL) sum |= tail_bit(ew);
        }
        if (oldCount > needExt) {
            std::memset(dstTail + needExt, 0, static_cast<usize>(oldCount - needExt) * sizeof(u64));
        }
        return sum;
    }

    template <typename Op, u32 K, BitSource Src>
    [[nodiscard]] static inline u64 apply_tail(
        u64* __restrict dstTail, u32 oldCount, u32 lim, u64 curSum, const Src& src
    ) noexcept {
        const u64 srcSum = src.tail_summary();
        if constexpr (std::is_same_v<Op, OpAnd>) {
            if ((curSum & (1ULL << 63u)) == 0ULL && __builtin_popcountll(curSum) <= 8) {
                u64 s = curSum;
                u64 newSum = 0ULL;
                while (s != 0ULL) {
                    const u32 ew = BitOps<u64>::pop_lsb(s);
                    const u64 nw = (ew < lim) ? (dstTail[ew] & src.word(K + ew)) : 0ULL;
                    dstTail[ew] = nw;
                    if (nw != 0ULL) newSum |= (1ULL << ew);
                }
                return newSum;
            }
        } else if constexpr (std::is_same_v<Op, OpSub>) {
            const u64 overlap = curSum & srcSum;
            if ((overlap & (1ULL << 63u)) == 0ULL && __builtin_popcountll(overlap) <= 8) {
                u64 s = overlap;
                u64 newSum = curSum;
                while (s != 0ULL) {
                    const u32 ew = BitOps<u64>::pop_lsb(s);
                    if (ew < lim) {
                        const u64 nw = dstTail[ew] & ~src.word(K + ew);
                        dstTail[ew] = nw;
                        if (nw == 0ULL) newSum &= ~(1ULL << ew);
                    }
                }
                return newSum;
            }
        } else {
            if constexpr (Src::kFixedWords <= K) {
                if ((srcSum & (1ULL << 63u)) == 0ULL && srcSum != 0ULL && __builtin_popcountll(srcSum) <= 8) {
                    u64 s = srcSum;
                    u64 newSum = curSum;
                    while (s != 0ULL) {
                        const u32 ew = BitOps<u64>::pop_lsb(s);
                        if (ew < lim) {
                            const u64 nw = Op::apply(dstTail[ew], src.word(K + ew));
                            dstTail[ew] = nw;
                            if (nw != 0ULL) newSum |= (1ULL << ew);
                            else            newSum &= ~(1ULL << ew);
                        }
                    }
                    return newSum;
                }
            }
        }
        u64 sum = 0ULL;
        u32 ew = 0u;
#if defined(__wasm_simd128__)
        const v128_t zero = wasm_i64x2_splat(0LL);
        for (; ew + 1u < lim; ew += 2u) {
            const v128_t v = Op::apply_v128(wasm_v128_load(&dstTail[ew]), src.word_v128(K + ew));
            wasm_v128_store(&dstTail[ew], v);
            const u32 nz = static_cast<u32>(wasm_i64x2_bitmask(wasm_i64x2_ne(v, zero)));
            if (nz != 0u) {
                if (ew < 62u) [[likely]] sum |= (static_cast<u64>(nz) << ew);
                else {
                    if (nz & 1u) sum |= tail_bit(ew);
                    if (nz & 2u) sum |= tail_bit(ew + 1u);
                }
            }
        }
#endif
        for (; ew < lim; ++ew) {
            const u64 v = Op::apply(dstTail[ew], src.word(K + ew));
            dstTail[ew] = v;
            if (v != 0ULL) sum |= tail_bit(ew);
        }
        if constexpr (std::is_same_v<Op, OpAnd>) {
            if (oldCount > lim) {
                std::memset(dstTail + lim, 0, static_cast<usize>(oldCount - lim) * sizeof(u64));
            }
        }
        return sum;
    }
};

// ============================================================================
// 2B. CRTP BitBase<Derived>: 1 Lớp Nền Dùng Chung Cho Mọi Mask & BitExpr!
// ============================================================================
template <typename Derived>
struct BitBase {
    [[gnu::always_inline]] constexpr const Derived& self() const noexcept { return static_cast<const Derived&>(*this); }

    [[nodiscard]] [[gnu::always_inline]] constexpr u64 summary() const noexcept { return BitKernel::fold_or_source(self()); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool any() const noexcept { return BitKernel::any_source(self()); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool empty() const noexcept { return !any(); }
    [[nodiscard]] [[gnu::always_inline]] explicit constexpr operator bool() const noexcept { return any(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator!() const noexcept { return empty(); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 popcount() const noexcept { return BitKernel::popcount_source(self()); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool test_bit(usize slot) const noexcept {
        return ((self().word(static_cast<u32>(slot >> 6)) >> (slot & 63u)) & 1ULL) != 0ULL;
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 presence() const noexcept {
        u64 res = 0ULL;
        const u32 n = self().word_count();
        const u32 lim = (n < 64u) ? n : 64u;
        for (u32 w = 0u; w < lim; ++w) res |= ((self().word(w) != 0ULL) ? 1ULL : 0ULL) << w;
        return res;
    }
    template <typename Op>
    [[gnu::always_inline]] inline void for_each_active(Op&& op) const noexcept {
        BitKernel::for_each_source(self(), std::forward<Op>(op));
    }
    template <bool NonEmpty = false>
    [[nodiscard]] [[gnu::always_inline]] inline i32 top() const noexcept { return BitKernel::top_source<NonEmpty>(self()); }
    template <bool NonEmpty = false>
    [[nodiscard]] [[gnu::always_inline]] inline i32 bottom() const noexcept { return BitKernel::bottom_source<NonEmpty>(self()); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator==(u64 rhs) const noexcept {
        if (self().word(0u) != rhs) return false;
        const u32 n = self().word_count();
        for (u32 w = 1u; w < n; ++w) if (self().word(w) != 0ULL) return false;
        return true;
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator!=(u64 rhs) const noexcept { return !(*this == rhs); }
};

// ============================================================================
// 2C. Lazy BitExpr<Op, L, R>: Kế Thừa Chung BitBase (0 Trùng Lặp, 0 Hardcode 4!)
// ============================================================================
template <typename Op, typename L, typename R>
struct BitExpr : BitBase<BitExpr<Op, L, R>> {
    using LVal = std::remove_cvref_t<L>;
    using RVal = std::remove_cvref_t<R>;
    static constexpr u32  kFixedWords = (LVal::kFixedWords < RVal::kFixedWords) ? LVal::kFixedWords : RVal::kFixedWords;
    static constexpr bool kIsDynamic  = LVal::kIsDynamic || RVal::kIsDynamic;

    ExprOperand<L> lhs;
    ExprOperand<R> rhs;

    template <typename LFwd, typename RFwd>
    constexpr BitExpr(LFwd&& l, RFwd&& r) noexcept
        : lhs(std::forward<LFwd>(l)), rhs(std::forward<RFwd>(r)) {}

    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept {
        const u32 dl = lhs.word_count();
        const u32 dr = rhs.word_count();
        if constexpr (std::is_same_v<Op, OpAnd>) return (dl < dr) ? dl : dr;
        else if constexpr (std::is_same_v<Op, OpSub>) return dl;
        else return (dl > dr) ? dl : dr;
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return word_count(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept {
        if constexpr (std::is_same_v<Op, OpAnd>) {
            if constexpr (LVal::kFixedWords == RVal::kFixedWords) {
                return (lhs.tail_summary() & rhs.tail_summary()) != 0ULL;
            } else {
                return (lhs.has_tail() && (RVal::kFixedWords > kFixedWords || rhs.has_tail())) ||
                       (rhs.has_tail() && (LVal::kFixedWords > kFixedWords || lhs.has_tail()));
            }
        } else if constexpr (std::is_same_v<Op, OpSub>) {
            if constexpr (LVal::kFixedWords == RVal::kFixedWords) return lhs.tail_summary() != 0ULL;
            else return (LVal::kFixedWords > kFixedWords) || lhs.has_tail();
        } else {
            if constexpr (LVal::kFixedWords == RVal::kFixedWords) return (lhs.tail_summary() | rhs.tail_summary()) != 0ULL;
            else return (LVal::kFixedWords > kFixedWords) || (RVal::kFixedWords > kFixedWords) || lhs.has_tail() || rhs.has_tail();
        }
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 tail_summary() const noexcept {
        if constexpr (LVal::kFixedWords != RVal::kFixedWords) {
            return has_tail() ? ~0ULL : 0ULL;
        } else if constexpr (std::is_same_v<Op, OpAnd>) {
            return lhs.tail_summary() & rhs.tail_summary();
        } else if constexpr (std::is_same_v<Op, OpSub>) {
            return lhs.tail_summary();
        } else {
            return lhs.tail_summary() | rhs.tail_summary();
        }
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept {
        return Op::apply(lhs.fixed_word(w), rhs.fixed_word(w));
    }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept {
        return Op::apply_v128(lhs.fixed_v128(w), rhs.fixed_v128(w));
    }
    [[nodiscard]] [[gnu::always_inline]] inline v128_t word_v128(u32 w) const noexcept {
        return Op::apply_v128(lhs.word_v128(w), rhs.word_v128(w));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(u32 w) const noexcept {
        return Op::apply(lhs.word(w), rhs.word(w));
    }
};

} // namespace detail

// ============================================================================
// 2D. Mask<const u64*, K> & Mask<u64*, K>: Non-Owning Bank View (K bất kỳ!)
//     Sắp xếp trường giảm dần theo căn lề (0 internal padding hole, 16B trên wasm32!)
// ============================================================================
template <usize MinBlocks>
struct Mask<const u64*, MinBlocks> : detail::BitBase<Mask<const u64*, MinBlocks>> {
    static constexpr u32  kFixedWords = static_cast<u32>(MinBlocks);
    static constexpr bool kIsDynamic  = true;

    u64        tailSum_ = 0ULL;
    const u64* ptr_     = detail::kZeroSentinel;
    u32        count_   = static_cast<u32>(MinBlocks);

    constexpr Mask() noexcept = default;
    constexpr Mask(const u64* p, u32 n) noexcept
        : tailSum_((n > kFixedWords) ? ~0ULL : 0ULL), ptr_(p), count_(n) {}
    constexpr Mask(const u64* p, u32 n, u64 tailSum) noexcept
        : tailSum_(tailSum), ptr_(p), count_(n) {}

    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return tailSum_ != 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 tail_summary() const noexcept { return tailSum_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return ptr_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&ptr_[w]); }
    [[nodiscard]] [[gnu::always_inline]] inline v128_t word_v128(u32 w) const noexcept {
        if (w + 1u < count_) [[likely]] return wasm_v128_load(&ptr_[w]);
        return wasm_i64x2_make(static_cast<i64>(word(w)), static_cast<i64>(word(w + 1u)));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(usize b) const noexcept { return (b < count_) ? ptr_[b] : 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool is_full() const noexcept {
        u64 acc = ~0ULL;
        for (u32 w = 0u; w < count_; ++w) acc &= ptr_[w];
        return count_ > 0u && (~acc) == 0ULL;
    }
};

template <usize MinBlocks>
struct Mask<u64*, MinBlocks> : detail::BitBase<Mask<u64*, MinBlocks>> {
    static constexpr u32  kFixedWords = static_cast<u32>(MinBlocks);
    static constexpr bool kIsDynamic  = true;

    u64* ptr_;
    u64* tailSumPtr_; // Invariant-by-Construction: luôn trỏ tới &Bank::tailSums[rowId] (0 null-check!)
    u32  count_;

    constexpr Mask(u64* p, u32 n, u64* tailSumPtr) noexcept
        : ptr_(p), tailSumPtr_(tailSumPtr), count_(n) {}

    [[nodiscard]] [[gnu::always_inline]] constexpr operator Mask<const u64*, MinBlocks>() const noexcept {
        return { ptr_, count_, *tailSumPtr_ };
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64* data() noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return *tailSumPtr_ != 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 tail_summary() const noexcept { return *tailSumPtr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return ptr_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&ptr_[w]); }
    [[nodiscard]] [[gnu::always_inline]] inline v128_t word_v128(u32 w) const noexcept {
        if (w + 1u < count_) [[likely]] return wasm_v128_load(&ptr_[w]);
        return wasm_i64x2_make(static_cast<i64>(word(w)), static_cast<i64>(word(w + 1u)));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(usize b) const noexcept { return (b < count_) ? ptr_[b] : 0ULL; }
    [[gnu::always_inline]] inline void clear() noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::clear_fixed<kFixedWords>(ptr_);
        const u64 oldSum = *tailSumPtr_;
        if (oldSum != 0ULL) [[unlikely]] {
            detail::BitKernel::clear_tail(ptr_ + kFixedWords, count_ - kFixedWords, oldSum);
            *tailSumPtr_ = 0ULL;
        }
    }
    [[gnu::always_inline]] inline void set_bit(usize slot, bool val = true) noexcept {
        const u32 w = static_cast<u32>(slot >> 6);
        const u64 s = slot & 63u;
        const u64 nw = (ptr_[w] & ~(1ULL << s)) | (static_cast<u64>(val) << s);
        ptr_[w] = nw;
        if (w >= kFixedWords) [[unlikely]] {
            const u32 ew = w - kFixedWords;
            if (val) *tailSumPtr_ |= detail::tail_bit(ew);
            else if (nw == 0ULL && ew < 63u) *tailSumPtr_ &= ~(1ULL << ew);
        }
    }
    [[gnu::always_inline]] inline void clear_bit(usize slot) noexcept {
        const u32 w = static_cast<u32>(slot >> 6);
        const u64 nw = ptr_[w] & ~(1ULL << (slot & 63u));
        ptr_[w] = nw;
        if (w >= kFixedWords && nw == 0ULL) [[unlikely]] {
            const u32 ew = w - kFixedWords;
            if (ew < 63u) *tailSumPtr_ &= ~(1ULL << ew);
        }
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 pop_lsb() noexcept {
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < kFixedWords; ++w) {
            if (ptr_[w] != 0ULL) [[likely]] return (w << 6) | BitOps<u64>::pop_lsb(ptr_[w]);
        }
        const u64 sum = *tailSumPtr_;
        if (sum != 0ULL) [[unlikely]] {
            const u64 lo = sum & ~(1ULL << 63u);
            if (lo != 0ULL) {
                const u32 ew = BitOps<u64>::lsb(lo);
                const u32 w = kFixedWords + ew;
                const u32 b = BitOps<u64>::pop_lsb(ptr_[w]);
                if (ptr_[w] == 0ULL) *tailSumPtr_ &= ~(1ULL << ew);
                return (w << 6) | b;
            }
            for (u32 w = kFixedWords + 63u; w < count_; ++w) {
                if (ptr_[w] != 0ULL) return (w << 6) | BitOps<u64>::pop_lsb(ptr_[w]);
            }
            *tailSumPtr_ &= ~(1ULL << 63u);
        }
        return INVALID_U32;
    }

    template <typename Op, detail::BitSource Src>
    [[gnu::noinline]] void apply_tail_cold(const Src& src) noexcept {
        const u32 tailCap = count_ - kFixedWords;
        const u64 curSum = *tailSumPtr_;
        if constexpr (std::is_same_v<Op, detail::OpAnd>) {
            if ((curSum & src.tail_summary()) == 0ULL) {
                detail::BitKernel::clear_tail(ptr_ + kFixedWords, tailCap, curSum);
                *tailSumPtr_ = 0ULL;
                return;
            }
        } else if constexpr (std::is_same_v<Op, detail::OpSub>) {
            if ((curSum & src.tail_summary()) == 0ULL) return;
        }
        *tailSumPtr_ = detail::BitKernel::apply_tail<Op, kFixedWords>(ptr_ + kFixedWords, tailCap, tailCap, curSum, src);
    }

    template <detail::BitSource Src>
    [[gnu::noinline]] void assign_tail_cold(const Src& src) noexcept {
        const u32 tailCap = count_ - kFixedWords;
        const u64 oldSum = *tailSumPtr_;
        if (src.tail_summary() == 0ULL) {
            if (oldSum != 0ULL) {
                detail::BitKernel::clear_tail(ptr_ + kFixedWords, tailCap, oldSum);
                *tailSumPtr_ = 0ULL;
            }
            return;
        }
        *tailSumPtr_ = detail::BitKernel::assign_tail<kFixedWords>(ptr_ + kFixedWords, tailCap, tailCap, oldSum, src);
    }

    [[gnu::always_inline]] inline Mask& operator=(const Mask& rhs) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::copy_fixed<kFixedWords>(ptr_, rhs.ptr_);
        if (count_ > kFixedWords && ((*tailSumPtr_ | *rhs.tailSumPtr_) != 0ULL)) [[unlikely]] {
            assign_tail_cold(rhs);
        }
        return *this;
    }
    template <detail::BitSource Src>
    requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::eval_fixed<kFixedWords>(ptr_, src);
        if (count_ > kFixedWords && ((*tailSumPtr_ | src.tail_summary()) != 0ULL)) [[unlikely]] {
            assign_tail_cold(src);
        }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator|=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpOr, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords && src.has_tail()) [[unlikely]] apply_tail_cold<detail::OpOr>(src);
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator&=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpAnd, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords && (*tailSumPtr_ != 0ULL)) [[unlikely]] apply_tail_cold<detail::OpAnd>(src);
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator^=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpXor, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords && src.has_tail()) [[unlikely]] apply_tail_cold<detail::OpXor>(src);
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator-=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpSub, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords && ((*tailSumPtr_ & src.tail_summary()) != 0ULL)) [[unlikely]] apply_tail_cold<detail::OpSub>(src);
        return *this;
    }
};

// ============================================================================
// 2E. Mask<u64[N]>: N Tầng Tĩnh POD Liền Nhau (8*N bytes, Standard-Layout, SIMD128)
//     - Even N >= 2: alignas(16) cho v128_load/store trực tiếp, 0 padding dư
//     - Odd N (1, 3, ...): alignas(8) bảo toàn đúng 8*N bytes (vd Mask<u64[3]> = 24B)
// ============================================================================
template <usize Blocks, usize Unused>
struct alignas(((Blocks & 1u) == 0u && Blocks >= 2u) ? 16 : 8) Mask<u64[Blocks], Unused> : detail::BitBase<Mask<u64[Blocks], Unused>> {
    static_assert(Blocks >= 1u, "Mask<u64[N]> requires N >= 1");

    MultiArray<u64, Blocks> words{};

    static constexpr usize BLOCK_COUNT = Blocks;
    static constexpr usize BITS        = Blocks * 64u;
    static constexpr u32   kDepth      = static_cast<u32>(Blocks);
    static constexpr u32   kFixedWords = static_cast<u32>(Blocks);
    static constexpr bool  kIsDynamic  = false;

    using Base = detail::BitBase<Mask<u64[Blocks], Unused>>;
    using Base::operator==;
    using Base::operator!=;

private:
    struct UninitTag {};
    explicit Mask(UninitTag) noexcept {}

    template <typename Op>
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask binop_same(const Mask& rhs) const noexcept {
        if (!std::is_constant_evaluated()) {
            Mask r(UninitTag{});
#if defined(__wasm_simd128__)
            if constexpr (Blocks >= 2u) {
                #pragma clang loop unroll(full)
                for (u32 w = 0u; w + 1u < kDepth; w += 2u) {
                    wasm_v128_store(&r.words[w], Op::apply_v128(wasm_v128_load(&words[w]), wasm_v128_load(&rhs.words[w])));
                }
                if constexpr ((Blocks & 1u) != 0u) {
                    r.words[Blocks - 1u] = Op::apply(words[Blocks - 1u], rhs.words[Blocks - 1u]);
                }
                return r;
            }
#endif
            #pragma clang loop unroll(full)
            for (usize b = 0; b < Blocks; ++b) r.words[b] = Op::apply(words[b], rhs.words[b]);
            return r;
        }
        Mask r{};
        for (usize b = 0; b < Blocks; ++b) r.words[b] = Op::apply(words[b], rhs.words[b]);
        return r;
    }

    template <typename Op>
    [[gnu::always_inline]] constexpr Mask& assign_op_same(const Mask& rhs) noexcept {
        if (!std::is_constant_evaluated()) {
            detail::BitKernel::apply_fixed<Op, kDepth>(words.data(), rhs);
            return *this;
        }
        for (usize b = 0; b < Blocks; ++b) words[b] = Op::apply(words[b], rhs.words[b]);
        return *this;
    }

public:
    constexpr Mask() noexcept = default;
    constexpr Mask(u64 single_word) noexcept {
        words[0] = single_word;
        #pragma clang loop unroll(full)
        for (usize b = 1; b < Blocks; ++b) words[b] = 0ULL;
    }
    template <detail::BitSource Src>
    requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    constexpr Mask(const Src& src) noexcept {
        if (!std::is_constant_evaluated()) {
            detail::BitKernel::eval_fixed<kDepth>(words.data(), src);
        } else {
            for (u32 b = 0u; b < kDepth; ++b) words[b] = src.word(b);
        }
    }
    template <detail::BitSource Src>
    requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline constexpr Mask& operator=(const Src& src) noexcept {
        if (!std::is_constant_evaluated()) {
            detail::BitKernel::eval_fixed<kDepth>(words.data(), src);
        } else {
            for (u32 b = 0u; b < kDepth; ++b) words[b] = src.word(b);
        }
        return *this;
    }

    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return kDepth; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return kDepth; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return false; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 tail_summary() const noexcept { return 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return words[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&words[w]); }
    [[nodiscard]] [[gnu::always_inline]] inline v128_t word_v128(u32 w) const noexcept {
        if (w + 1u < kDepth) [[likely]] return wasm_v128_load(&words[w]);
        return wasm_i64x2_make(static_cast<i64>(word(w)), static_cast<i64>(word(w + 1u)));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(usize b) const noexcept { return (b < Blocks) ? words[b] : 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64* data() noexcept { return words.data(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return words.data(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr operator Mask<const u64*, Blocks>() const noexcept { return { words.data(), kDepth, 0ULL }; }

    [[gnu::always_inline]] inline void clear() noexcept { detail::BitKernel::clear_fixed<kDepth>(words.data()); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool is_full() const noexcept {
        u64 acc = ~0ULL;
        #pragma clang loop unroll(full)
        for (usize b = 0; b < Blocks; ++b) acc &= words[b];
        return (~acc) == 0ULL;
    }
    [[gnu::always_inline]] inline constexpr void set_bit(usize slot, bool val = true) noexcept {
        if constexpr (Blocks == 1) {
            const u64 m = 1ULL << (slot & 63u);
            words[0] = (words[0] & ~m) | (static_cast<u64>(val) << (slot & 63u));
        } else {
            const usize w = slot >> 6;
            const u64 s = slot & 63u;
            words[w] = (words[w] & ~(1ULL << s)) | (static_cast<u64>(val) << s);
        }
    }
    [[gnu::always_inline]] inline constexpr void clear_bit(usize slot) noexcept {
        if constexpr (Blocks == 1) words[0] &= ~(1ULL << (slot & 63u));
        else words[slot >> 6] &= ~(1ULL << (slot & 63u));
    }
    [[nodiscard]] [[gnu::always_inline]] inline constexpr bool test_bit(usize slot) const noexcept {
        if constexpr (Blocks == 1) return ((words[0] >> (slot & 63u)) & 1ULL) != 0ULL;
        else return ((words[slot >> 6] >> (slot & 63u)) & 1ULL) != 0ULL;
    }
    template <typename Real>
    [[gnu::always_inline]] inline void test_delta(usize slot, Real cur, Real prev, Real eps = static_cast<Real>(0.001)) noexcept {
        const Real diff = cur - prev;
        set_bit(slot, (diff < static_cast<Real>(0) ? -diff : diff) > eps);
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 pop_lsb() noexcept {
        if constexpr (Blocks == 1) return BitOps<u64>::pop_lsb(words[0]);
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < kDepth; ++w) if (words[w] != 0ULL) return (w << 6) | BitOps<u64>::pop_lsb(words[w]);
        return INVALID_U32;
    }

    static constexpr Mask from_slot(usize slot) noexcept { Mask r; r.set_bit(slot, true); return r; }
    static constexpr Mask below(usize k) noexcept {
        Mask r;
        const usize full = k >> 6, rem = k & 63u;
        #pragma clang loop unroll(full)
        for (usize b = 0; b < Blocks; ++b) {
            if (b < full) r.words[b] = ~0ULL;
            else if (b == full && rem > 0) r.words[b] = (1ULL << rem) - 1ULL;
        }
        return r;
    }
    static constexpr Mask above(usize k) noexcept { return ~below(k + 1); }
    static constexpr Mask range(usize low, usize high) noexcept { return below(high) - below(low); }

    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator~() const noexcept {
        if (!std::is_constant_evaluated()) {
            Mask r(UninitTag{});
#if defined(__wasm_simd128__)
            if constexpr (Blocks >= 2u) {
                #pragma clang loop unroll(full)
                for (u32 w = 0u; w + 1u < kDepth; w += 2u) wasm_v128_store(&r.words[w], wasm_v128_not(wasm_v128_load(&words[w])));
                if constexpr ((Blocks & 1u) != 0u) r.words[Blocks - 1u] = ~words[Blocks - 1u];
                return r;
            }
#endif
            #pragma clang loop unroll(full)
            for (usize b = 0; b < Blocks; ++b) r.words[b] = ~words[b];
            return r;
        }
        Mask r{};
        for (usize b = 0; b < Blocks; ++b) r.words[b] = ~words[b];
        return r;
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator|(const Mask& rhs) const noexcept { return binop_same<detail::OpOr>(rhs); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator&(const Mask& rhs) const noexcept { return binop_same<detail::OpAnd>(rhs); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator^(const Mask& rhs) const noexcept { return binop_same<detail::OpXor>(rhs); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator-(const Mask& rhs) const noexcept { return binop_same<detail::OpSub>(rhs); }
    [[gnu::always_inline]] constexpr Mask& operator|=(const Mask& rhs) noexcept { return assign_op_same<detail::OpOr>(rhs); }
    [[gnu::always_inline]] constexpr Mask& operator&=(const Mask& rhs) noexcept { return assign_op_same<detail::OpAnd>(rhs); }
    [[gnu::always_inline]] constexpr Mask& operator^=(const Mask& rhs) noexcept { return assign_op_same<detail::OpXor>(rhs); }
    [[gnu::always_inline]] constexpr Mask& operator-=(const Mask& rhs) noexcept { return assign_op_same<detail::OpSub>(rhs); }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator|=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpOr, kDepth>(words.data(), src); return *this; }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator&=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpAnd, kDepth>(words.data(), src); return *this; }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator^=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpXor, kDepth>(words.data(), src); return *this; }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator-=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpSub, kDepth>(words.data(), src); return *this; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator==(const Mask& rhs) const noexcept { return detail::BitKernel::equal(*this, rhs); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool operator!=(const Mask& rhs) const noexcept { return !detail::BitKernel::equal(*this, rhs); }
    template <bool HasOccluders = false>
    [[nodiscard]] [[gnu::always_inline]] inline Mask cull_below_highest(const Mask& occluders) const noexcept {
        if constexpr (HasOccluders) return (*this) & ~below(static_cast<usize>(occluders.template top<true>()));
        else return occluders.any() ? cull_below_highest<true>(occluders) : *this;
    }

    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator&(u64 r) const noexcept requires (Blocks == 1) { return Mask(words[0] & r); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator|(u64 r) const noexcept requires (Blocks == 1) { return Mask(words[0] | r); }
    [[gnu::always_inline]] constexpr Mask& operator&=(u64 r) noexcept requires (Blocks == 1) { words[0] &= r; return *this; }
    [[gnu::always_inline]] constexpr Mask& operator|=(u64 r) noexcept requires (Blocks == 1) { words[0] |= r; return *this; }
    [[nodiscard]] [[gnu::always_inline]] friend constexpr Mask operator&(u64 l, const Mask& r) noexcept requires (Blocks == 1) { return r & l; }
    [[nodiscard]] [[gnu::always_inline]] friend constexpr Mask operator|(u64 l, const Mask& r) noexcept requires (Blocks == 1) { return r | l; }
    constexpr operator u64() const noexcept requires (Blocks == 1) { return words[0]; }
};

// ============================================================================
// 2F. Mask<u64>: 1 Tầng Tĩnh POD (64-bit, 8 bytes, kế thừa Mask<u64[1]>)
// ============================================================================
template <usize Unused>
struct alignas(8) Mask<u64, Unused> : public Mask<u64[1], Unused> {
    using Base = Mask<u64[1], Unused>;
    using Base::Base;
    using Base::operator=;
    constexpr Mask() noexcept = default;
    constexpr Mask(u64 v) noexcept : Base(v) {}
    constexpr Mask(const Base& b) noexcept : Base(b) {}
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator~() const noexcept { return Mask(~this->words[0]); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator|(const Mask& r) const noexcept { return Mask(this->words[0] | r.words[0]); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator&(const Mask& r) const noexcept { return Mask(this->words[0] & r.words[0]); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator^(const Mask& r) const noexcept { return Mask(this->words[0] ^ r.words[0]); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator-(const Mask& r) const noexcept { return Mask(this->words[0] & ~r.words[0]); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator&(u64 r) const noexcept { return Mask(this->words[0] & r); }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator|(u64 r) const noexcept { return Mask(this->words[0] | r); }
    [[nodiscard]] [[gnu::always_inline]] friend constexpr Mask operator&(u64 l, const Mask& r) noexcept { return Mask(l & r.words[0]); }
    [[nodiscard]] [[gnu::always_inline]] friend constexpr Mask operator|(u64 l, const Mask& r) noexcept { return Mask(l | r.words[0]); }
    static constexpr Mask from_slot(usize slot) noexcept { return Mask(Base::from_slot(slot)); }
    static constexpr Mask below(usize k) noexcept { return Mask(Base::below(k)); }
    static constexpr Mask above(usize k) noexcept { return Mask(Base::above(k)); }
    static constexpr Mask range(usize low, usize high) noexcept { return Mask(Base::range(low, high)); }
    template <bool HasOccluders = false>
    [[nodiscard]] [[gnu::always_inline]] inline Mask cull_below_highest(const Mask& occluders) const noexcept {
        return Mask(Base::template cull_below_highest<HasOccluders>(occluders));
    }
};

// ============================================================================
// 2G. Mask<u64[], Blocks>: Mảng Nội Tuyến words_[Blocks] (0 Pointer Aliasing)
//     + Đuôi Mở Rộng Lạnh ext_ + 1 BitKernel & 1 BitBase Dùng Chung (0 Hardcode 4!)
// ============================================================================
template <usize Blocks>
struct alignas(Blocks >= 2 ? 16 : 8) Mask<u64[], Blocks> : detail::BitBase<Mask<u64[], Blocks>> {
    static_assert(Blocks >= 1u, "Mask<u64[], Blocks> requires Inline Blocks >= 1");

    static constexpr usize INLINE_BLOCKS = Blocks;
    static constexpr usize BLOCK_COUNT   = Blocks;
    static constexpr usize BITS          = Blocks * 64u;
    static constexpr u32   kDepth        = static_cast<u32>(Blocks);
    static constexpr u32   kFixedWords   = static_cast<u32>(Blocks);
    static constexpr bool  kIsDynamic    = true;

    using Base = detail::BitBase<Mask<u64[], Blocks>>;
    using Base::operator==;
    using Base::operator!=;

    alignas(Blocks >= 2 ? 16 : 8) u64 words_[Blocks]{};
    u64  extSummary_ = 0ULL; // Hierarchical 64-bit summary: bit i (0..62) = ext_[i] != 0, bit 63 = any ext_[63..] != 0
    u64* ext_        = nullptr;
    u16  extCount_   = 0u;
    u16  extCap_     = 0u;

    [[nodiscard]] [[gnu::always_inline]] static constexpr u64 ext_bit(u32 ew) noexcept {
        return 1ULL << ((ew < 63u) ? ew : 63u);
    }

    Mask() noexcept = default;
    explicit Mask(u64 single_word) noexcept { words_[0] = single_word; }
    ~Mask() noexcept { if (ext_ != nullptr) [[unlikely]] free_ext_cold(); }

    Mask(const Mask& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        if (o.extSummary_ != 0ULL) [[unlikely]] init_ext_copy_cold(o);
    }
    Mask(Mask&& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        extSummary_ = o.extSummary_; ext_ = o.ext_; extCount_ = o.extCount_; extCap_ = o.extCap_;
        o.extSummary_ = 0ULL; o.ext_ = nullptr; o.extCount_ = 0u; o.extCap_ = 0u;
        detail::BitKernel::clear_fixed<kFixedWords>(o.words_);
    }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    Mask(const Src& src) noexcept { assign_from(src); }

    [[gnu::always_inline]] inline Mask& operator=(const Mask& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        if ((extSummary_ | o.extSummary_) != 0ULL) [[unlikely]] copy_ext_cold(o);
        return *this;
    }
    [[gnu::always_inline]] inline Mask& operator=(Mask&& o) noexcept {
        if (this == &o) return *this;
        if (ext_ != nullptr) [[unlikely]] free_ext_cold();
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        extSummary_ = o.extSummary_; ext_ = o.ext_; extCount_ = o.extCount_; extCap_ = o.extCap_;
        o.extSummary_ = 0ULL; o.ext_ = nullptr; o.extCount_ = 0u; o.extCap_ = 0u;
        detail::BitKernel::clear_fixed<kFixedWords>(o.words_);
        return *this;
    }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator=(const Src& src) noexcept { assign_from(src); return *this; }

    // --- BitSource interface (0 pointer aliasing trên words_ + O(1) hierarchical tail_summary!) ---
    [[nodiscard]] [[gnu::always_inline]] inline u64* fixed_data() noexcept { return words_; }
    [[nodiscard]] [[gnu::always_inline]] inline const u64* fixed_data() const noexcept { return words_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return kFixedWords + static_cast<u32>(extCount_); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return extSummary_ != 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 tail_summary() const noexcept { return extSummary_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 capacity_depth() const noexcept { return kFixedWords + static_cast<u32>(extCap_); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool is_inline() const noexcept { return ext_ == nullptr; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return words_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&words_[w]); }
    [[nodiscard]] [[gnu::always_inline]] inline v128_t word_v128(u32 w) const noexcept {
        if (w + 1u < Blocks) [[likely]] return wasm_v128_load(&words_[w]);
        if (w >= Blocks) {
            const u32 ew = w - kFixedWords;
            if (ew + 1u < static_cast<u32>(extCount_)) [[likely]] return wasm_v128_load(&ext_[ew]);
        }
        return wasm_i64x2_make(static_cast<i64>(word(w)), static_cast<i64>(word(w + 1u)));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] inline u64 word(usize b) const noexcept {
        if (b < Blocks) [[likely]] return words_[b];
        const usize ew = b - Blocks;
        return (ew < static_cast<usize>(extCount_)) ? ext_[ew] : 0ULL;
    }

    [[nodiscard]] inline u32 depth() const noexcept {
        if (extSummary_ != 0ULL) [[unlikely]] {
            if ((extSummary_ & (1ULL << 63u)) != 0ULL) [[unlikely]] {
                for (u32 i = static_cast<u32>(extCount_); i > 63u; --i) {
                    if (ext_[i - 1u] != 0ULL) return kFixedWords + i;
                }
            }
            const u64 lo = extSummary_ & ~(1ULL << 63u);
            if (lo != 0ULL) return kFixedWords + static_cast<u32>(64 - __builtin_clzll(lo));
        }
        for (u32 w = kFixedWords; w > 1u; --w) if (words_[w - 1u] != 0ULL) return w;
        return 1u;
    }

    [[nodiscard]] inline bool is_full() const noexcept {
        const u32 d = depth();
        u64 acc = ~0ULL;
        for (u32 w = 0u; w < d; ++w) acc &= word(w);
        return (~acc) == 0ULL;
    }

    [[gnu::noinline]] void reserve_depth(u32 minCapDepth) noexcept {
        if (minCapDepth <= kFixedWords + static_cast<u32>(extCap_)) return;
        const u32 needExt = minCapDepth - kFixedWords;
        u32 newCap = (extCap_ >= 4u) ? static_cast<u32>(extCap_) : 4u;
        while (newCap < needExt) newCap <<= 1u;
        u64* nextPtr = static_cast<u64*>(std_aligned_alloc(64, static_cast<usize>(newCap) * sizeof(u64)));
        if (extCount_ > 0u) std::memcpy(nextPtr, ext_, static_cast<usize>(extCount_) * sizeof(u64));
        std::memset(nextPtr + extCount_, 0, static_cast<usize>(newCap - extCount_) * sizeof(u64));
        if (ext_ != nullptr) std_aligned_free(ext_);
        ext_    = nextPtr;
        extCap_ = static_cast<u16>(newCap);
    }

    [[gnu::noinline]] void grow_to(u32 neededDepth) noexcept {
        if (neededDepth <= kFixedWords) return;
        const u32 needExt = neededDepth - kFixedWords;
        if (needExt <= static_cast<u32>(extCount_)) return;
        if (needExt > static_cast<u32>(extCap_)) reserve_depth(neededDepth);
        extCount_ = static_cast<u16>(needExt);
    }

    inline void compact() noexcept {
        while (extCount_ > 0u && ext_[extCount_ - 1u] == 0ULL) --extCount_;
        if (extCount_ <= 63u) extSummary_ &= ~(1ULL << 63u);
        if (extCount_ == 0u) {
            extSummary_ = 0ULL;
            if (ext_ != nullptr) {
                std_aligned_free(ext_);
                ext_ = nullptr; extCap_ = 0u;
            }
        }
    }

    [[gnu::always_inline]] inline void clear() noexcept {
        detail::BitKernel::clear_fixed<kFixedWords>(words_);
        if (extSummary_ != 0ULL) [[unlikely]] {
            clear_ext_cold();
        } else if (extCount_ != 0u) [[unlikely]] {
            extCount_ = 0u;
        }
    }

    [[gnu::always_inline]] inline void set_bit(usize slot, bool val = true) noexcept {
        const u32 w = static_cast<u32>(slot >> 6);
        if (w < Blocks) [[likely]] {
            const u64 s = slot & 63u;
            words_[w] = (words_[w] & ~(1ULL << s)) | (static_cast<u64>(val) << s);
        } else {
            set_bit_ext_cold(w - kFixedWords, static_cast<u32>(slot & 63u), val);
        }
    }

    [[gnu::always_inline]] inline void clear_bit(usize slot) noexcept {
        const u32 w = static_cast<u32>(slot >> 6);
        if (w < Blocks) [[likely]] words_[w] &= ~(1ULL << (slot & 63u));
        else {
            const u32 ew = w - kFixedWords;
            if (ew < static_cast<u32>(extCount_)) {
                const u64 nw = ext_[ew] & ~(1ULL << (slot & 63u));
                ext_[ew] = nw;
                if (nw == 0ULL && ew < 63u) extSummary_ &= ~(1ULL << ew);
            }
        }
    }

    [[nodiscard]] inline u32 alloc_slot() noexcept {
        for (u32 w = 0u; w < Blocks; ++w) {
            const u64 freeBits = ~words_[w];
            if (freeBits != 0ULL) [[likely]] {
                const u32 bit = BitOps<u64>::lsb(freeBits);
                words_[w] |= (1ULL << bit);
                return (w << 6) | bit;
            }
        }
        return alloc_slot_ext_cold();
    }

    [[gnu::always_inline]] inline void free_slot(u32 slot) noexcept { clear_bit(slot); }

    template <typename Real>
    [[gnu::always_inline]] inline void test_delta(usize slot, Real cur, Real prev, Real eps = static_cast<Real>(0.001)) noexcept {
        const Real diff = cur - prev;
        set_bit(slot, (diff < static_cast<Real>(0) ? -diff : diff) > eps);
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 pop_lsb() noexcept {
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < Blocks; ++w) if (words_[w] != 0ULL) return (w << 6) | BitOps<u64>::pop_lsb(words_[w]);
        if (extSummary_ != 0ULL) [[unlikely]] {
            const u64 lo = extSummary_ & ~(1ULL << 63u);
            if (lo != 0ULL) [[likely]] {
                const u32 ew = BitOps<u64>::lsb(lo);
                const u32 b = BitOps<u64>::pop_lsb(ext_[ew]);
                if (ext_[ew] == 0ULL) extSummary_ &= ~(1ULL << ew);
                return ((kFixedWords + ew) << 6) | b;
            }
            for (u32 ew = 63u; ew < static_cast<u32>(extCount_); ++ew) {
                if (ext_[ew] != 0ULL) return ((kFixedWords + ew) << 6) | BitOps<u64>::pop_lsb(ext_[ew]);
            }
            extSummary_ &= ~(1ULL << 63u);
        }
        return INVALID_U32;
    }

    static inline Mask from_slot(usize slot) noexcept { Mask r; r.set_bit(slot, true); return r; }

    static inline Mask below(usize k) noexcept {
        Mask r;
        if (k == 0u) return r;
        const u32 full = static_cast<u32>(k >> 6), rem = static_cast<u32>(k & 63u);
        const u32 need = full + (rem ? 1u : 0u);
        if (need > Blocks) r.grow_to(need);
        for (u32 w = 0u; w < full; ++w) {
            if (w < Blocks) r.words_[w] = ~0ULL;
            else {
                const u32 ew = w - kFixedWords;
                r.ext_[ew] = ~0ULL;
                r.extSummary_ |= ext_bit(ew);
            }
        }
        if (rem) {
            const u64 tail = (1ULL << rem) - 1ULL;
            if (full < Blocks) r.words_[full] = tail;
            else {
                const u32 ew = full - kFixedWords;
                r.ext_[ew] = tail;
                r.extSummary_ |= ext_bit(ew);
            }
        }
        return r;
    }

    template <bool HasOccluders = false>
    [[nodiscard]] [[gnu::always_inline]] inline Mask cull_below_highest(const Mask& occluders) const noexcept {
        if constexpr (HasOccluders) {
            const i32 topOcc = occluders.template top<true>();
            return (topOcc <= 0) ? *this : Mask(*this - below(static_cast<usize>(topOcc)));
        } else {
            return occluders.any() ? cull_below_highest<true>(occluders) : *this;
        }
    }

    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator|=(const Src& src) noexcept {
        detail::BitKernel::apply_fixed<detail::OpOr, kFixedWords>(words_, src);
        if constexpr (Src::kFixedWords > kFixedWords) { apply_ext_cold<detail::OpOr>(src); }
        else if (src.has_tail()) [[unlikely]] { apply_ext_cold<detail::OpOr>(src); }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator&=(const Src& src) noexcept {
        detail::BitKernel::apply_fixed<detail::OpAnd, kFixedWords>(words_, src);
        if (extSummary_ != 0ULL) [[unlikely]] apply_ext_cold<detail::OpAnd>(src);
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator^=(const Src& src) noexcept {
        detail::BitKernel::apply_fixed<detail::OpXor, kFixedWords>(words_, src);
        if constexpr (Src::kFixedWords > kFixedWords) { apply_ext_cold<detail::OpXor>(src); }
        else if (src.has_tail()) [[unlikely]] { apply_ext_cold<detail::OpXor>(src); }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator-=(const Src& src) noexcept {
        detail::BitKernel::apply_fixed<detail::OpSub, kFixedWords>(words_, src);
        if (extSummary_ != 0ULL) [[unlikely]] apply_ext_cold<detail::OpSub>(src);
        return *this;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool operator==(const Mask& rhs) const noexcept { return detail::BitKernel::equal(*this, rhs); }
    [[nodiscard]] [[gnu::always_inline]] inline bool operator!=(const Mask& rhs) const noexcept { return !detail::BitKernel::equal(*this, rhs); }

    // --- Bank Lồng Trực Tiếp: strideDepth_ >= Blocks + 64-bit exact tailSums (0 null-check!) ---
    struct alignas(64) Bank {
        AlignedPtr<u64[]> words;
        AlignedPtr<u64[]> tailSums;
        u32 rowCount_    = 0u;
        u32 strideDepth_ = static_cast<u32>(Blocks);
        u32 capWords_    = 0u;
        u32 capRows_     = 0u;

        [[nodiscard]] [[gnu::always_inline]] constexpr u32 row_count() const noexcept { return rowCount_; }
        [[nodiscard]] [[gnu::always_inline]] constexpr u32 stride_depth() const noexcept { return strideDepth_; }
        [[nodiscard]] [[gnu::always_inline]] constexpr u32 capacity_words() const noexcept { return capWords_; }

        [[nodiscard]] [[gnu::always_inline]] inline Mask<u64*, Blocks> operator[](u32 rowId) noexcept {
            return { words.get() + static_cast<usize>(rowId) * strideDepth_, strideDepth_, &tailSums[rowId] };
        }
        [[nodiscard]] [[gnu::always_inline]] inline Mask<const u64*, Blocks> operator[](u32 rowId) const noexcept {
            return { words.get() + static_cast<usize>(rowId) * strideDepth_, strideDepth_, tailSums[rowId] };
        }

        inline void clear_all() noexcept {
            clear_rows(0u, rowCount_);
        }
        [[gnu::always_inline]] inline void clear_row(u32 rowId) noexcept {
            clear_rows(rowId, 1u);
        }
        inline void clear_rows(u32 startRow, u32 count) noexcept {
            if (!words || startRow >= rowCount_ || count == 0u) return;
            const u32 n = (startRow + count <= rowCount_) ? count : (rowCount_ - startRow);
            std::memset(words.get() + static_cast<usize>(startRow) * strideDepth_, 0,
                        static_cast<usize>(n) * strideDepth_ * sizeof(u64));
            std::memset(tailSums.get() + startRow, 0, static_cast<usize>(n) * sizeof(u64));
        }
        inline void reshape(u32 newRowCount, u32 newStrideDepth) noexcept {
            const u32 sd = (newStrideDepth < static_cast<u32>(Blocks)) ? static_cast<u32>(Blocks) : newStrideDepth;
            const u32 needed = newRowCount * sd;
            if (needed == 0u) { rowCount_ = 0u; strideDepth_ = sd; return; }
            if (sd == strideDepth_ && needed <= capWords_ && newRowCount <= capRows_ && words && tailSums) {
                if (newRowCount > rowCount_) {
                    std::memset(words.get() + static_cast<usize>(rowCount_) * sd, 0, static_cast<usize>(newRowCount - rowCount_) * sd * sizeof(u64));
                    std::memset(tailSums.get() + rowCount_, 0, static_cast<usize>(newRowCount - rowCount_) * sizeof(u64));
                }
                rowCount_ = newRowCount;
                return;
            }
            AlignedPtr<u64[]> next = make_unique_aligned_uninit<u64[]>(needed);
            AlignedPtr<u64[]> nextSums = make_unique_aligned_uninit<u64[]>(newRowCount);
            std::memset(next.get(), 0, static_cast<usize>(needed) * sizeof(u64));
            std::memset(nextSums.get(), 0, static_cast<usize>(newRowCount) * sizeof(u64));
            const u32 copyRows = (rowCount_ < newRowCount) ? rowCount_ : newRowCount;
            const u32 copyStride = (strideDepth_ < sd) ? strideDepth_ : sd;
            if (words && copyRows > 0u) {
                for (u32 r = 0u; r < copyRows; ++r) {
                    u64* dstRow = next.get() + static_cast<usize>(r) * sd;
                    std::memcpy(dstRow, words.get() + static_cast<usize>(r) * strideDepth_, static_cast<usize>(copyStride) * sizeof(u64));
                    u64 rSum = 0ULL;
                    for (u32 w = static_cast<u32>(Blocks); w < copyStride; ++w) {
                        if (dstRow[w] != 0ULL) rSum |= detail::tail_bit(w - static_cast<u32>(Blocks));
                    }
                    nextSums[r] = rSum;
                }
            }
            words = std::move(next);
            tailSums = std::move(nextSums);
            rowCount_ = newRowCount;
            strideDepth_ = sd;
            capWords_ = needed;
            capRows_ = newRowCount;
        }
    };

private:
    [[gnu::noinline]] void free_ext_cold() noexcept { std_aligned_free(ext_); }
    [[gnu::noinline]] void clear_ext_cold() noexcept {
        detail::BitKernel::clear_tail(ext_, static_cast<u32>(extCount_), extSummary_);
        extSummary_ = 0ULL;
        extCount_ = 0u;
    }
    [[gnu::noinline]] void init_ext_copy_cold(const Mask& o) noexcept {
        extCap_ = o.extCount_; extCount_ = o.extCount_; extSummary_ = o.extSummary_;
        ext_ = static_cast<u64*>(std_aligned_alloc(64, static_cast<usize>(extCap_) * sizeof(u64)));
        std::memcpy(ext_, o.ext_, static_cast<usize>(extCount_) * sizeof(u64));
    }
    [[gnu::noinline]] void copy_ext_cold(const Mask& o) noexcept {
        if (this == &o) return;
        if (o.extSummary_ == 0ULL) { clear_ext_cold(); return; }
        const u32 oldCount = static_cast<u32>(extCount_);
        const u32 needExt = ((o.extSummary_ & (1ULL << 63u)) == 0ULL)
            ? static_cast<u32>(64 - __builtin_clzll(o.extSummary_))
            : static_cast<u32>(o.extCount_);
        if (needExt > static_cast<u32>(extCap_)) reserve_depth(kFixedWords + needExt);
        extSummary_ = detail::BitKernel::assign_tail<kFixedWords>(ext_, oldCount, needExt, extSummary_, o);
        extCount_ = (extSummary_ != 0ULL) ? static_cast<u16>(needExt) : 0u;
    }
    [[gnu::noinline]] void set_bit_ext_cold(u32 ew, u32 bit, bool val) noexcept {
        if (val) {
            if (ew >= static_cast<u32>(extCount_)) grow_to(kFixedWords + ew + 1u);
            ext_[ew] |= (1ULL << bit);
            extSummary_ |= ext_bit(ew);
        } else if (ew < static_cast<u32>(extCount_)) {
            const u64 nw = ext_[ew] & ~(1ULL << bit);
            ext_[ew] = nw;
            if (nw == 0ULL && ew < 63u) extSummary_ &= ~(1ULL << ew);
        }
    }
    [[gnu::noinline]] u32 alloc_slot_ext_cold() noexcept {
        for (u32 ew = 0u; ew < static_cast<u32>(extCount_); ++ew) {
            const u64 freeBits = ~ext_[ew];
            if (freeBits != 0ULL) {
                const u32 bit = BitOps<u64>::lsb(freeBits);
                ext_[ew] |= (1ULL << bit);
                extSummary_ |= ext_bit(ew);
                return ((kFixedWords + ew) << 6) | bit;
            }
        }
        const u32 newEw = static_cast<u32>(extCount_);
        grow_to(kFixedWords + newEw + 1u);
        ext_[newEw] = 1ULL;
        extSummary_ |= ext_bit(newEw);
        return (kFixedWords + newEw) << 6;
    }

    template <detail::BitSource Src>
    [[gnu::noinline]] void assign_ext_cold(const Src& src) noexcept {
        const u64 srcSum = src.tail_summary();
        if constexpr (Src::kFixedWords <= kFixedWords) {
            if (srcSum == 0ULL) { clear_ext_cold(); return; }
        }
        const u32 sd = src.word_count();
        if (sd <= kFixedWords) { clear_ext_cold(); return; }
        const u32 maxExt = sd - kFixedWords;
        const u32 oldCount = static_cast<u32>(extCount_);
        const u32 needExt = (Src::kFixedWords <= kFixedWords && (srcSum & (1ULL << 63u)) == 0ULL && srcSum != 0ULL)
            ? ((static_cast<u32>(64 - __builtin_clzll(srcSum)) < maxExt) ? static_cast<u32>(64 - __builtin_clzll(srcSum)) : maxExt)
            : maxExt;
        if (needExt > static_cast<u32>(extCap_)) reserve_depth(kFixedWords + needExt);
        extSummary_ = detail::BitKernel::assign_tail<kFixedWords>(ext_, oldCount, needExt, extSummary_, src);
        extCount_ = (extSummary_ != 0ULL)
            ? (((extSummary_ & (1ULL << 63u)) == 0ULL) ? static_cast<u16>(64 - __builtin_clzll(extSummary_)) : static_cast<u16>(needExt))
            : 0u;
    }
    template <typename Op, detail::BitSource Src>
    [[gnu::noinline]] void apply_ext_cold(const Src& src) noexcept {
        const u64 srcSum = src.tail_summary();
        if constexpr (std::is_same_v<Op, detail::OpAnd>) {
            if constexpr (Src::kFixedWords <= kFixedWords) {
                if ((extSummary_ & srcSum) == 0ULL) { clear_ext_cold(); return; }
            }
        } else if constexpr (std::is_same_v<Op, detail::OpSub>) {
            if constexpr (Src::kFixedWords <= kFixedWords) {
                if ((extSummary_ & srcSum) == 0ULL) return;
            }
        } else {
            const u32 sd = src.word_count();
            const u32 maxExt = (sd > kFixedWords) ? (sd - kFixedWords) : 0u;
            const u32 needExt = (Src::kFixedWords <= kFixedWords && (srcSum & (1ULL << 63u)) == 0ULL && srcSum != 0ULL)
                ? ((static_cast<u32>(64 - __builtin_clzll(srcSum)) < maxExt) ? static_cast<u32>(64 - __builtin_clzll(srcSum)) : maxExt)
                : maxExt;
            if (needExt > static_cast<u32>(extCount_)) grow_to(kFixedWords + needExt);
        }
        const u32 oldCount = static_cast<u32>(extCount_);
        u32 lim = oldCount;
        if constexpr (std::is_same_v<Op, detail::OpAnd>) {
            const u32 sd = src.word_count();
            const u32 srcExt = (sd > kFixedWords) ? (sd - kFixedWords) : 0u;
            if (srcExt < lim) lim = srcExt;
        }
        extSummary_ = detail::BitKernel::apply_tail<Op, kFixedWords>(ext_, oldCount, lim, extSummary_, src);
        extCount_ = (extSummary_ != 0ULL)
            ? (((extSummary_ & (1ULL << 63u)) == 0ULL) ? static_cast<u16>(64 - __builtin_clzll(extSummary_)) : static_cast<u16>(lim))
            : 0u;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline void assign_from(const Src& src) noexcept {
        detail::BitKernel::eval_fixed<kFixedWords>(words_, src);
        if constexpr (Src::kFixedWords > kFixedWords) { assign_ext_cold(src); }
        else if ((extSummary_ != 0ULL) | src.has_tail()) [[unlikely]] { assign_ext_cold(src); }
    }
};

// ============================================================================
// 2H. Mask<EnumType, Bits>: Mặt Nạ Enum Gọn Nhẹ 32/64-bit (1 Template Mask Duy Nhất!)
//     Thay thế hoàn toàn class EnumBitmask rời rạc -> chỉ còn là using alias!
// ============================================================================
template <typename EnumType, usize Bits>
requires (std::is_enum_v<EnumType> && (Bits == 32u || Bits == 64u))
struct Mask<EnumType, Bits> {
    using StorageType = std::conditional_t<Bits <= 32u, u32, u64>;
    StorageType mask_ = 0;

    constexpr Mask() noexcept = default;
    constexpr explicit Mask(StorageType m) noexcept : mask_(m) {}

    [[gnu::always_inline]] constexpr void clear() noexcept { mask_ = 0; }
    [[gnu::always_inline]] constexpr void set(EnumType val) noexcept { mask_ |= (static_cast<StorageType>(1) << static_cast<u32>(val)); }
    [[gnu::always_inline]] constexpr void clear_bit(EnumType val) noexcept { mask_ &= ~(static_cast<StorageType>(1) << static_cast<u32>(val)); }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has(EnumType val) const noexcept { return (mask_ & (static_cast<StorageType>(1) << static_cast<u32>(val))) != 0; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_any(StorageType queryMask) const noexcept { return (mask_ & queryMask) != 0; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_all(StorageType queryMask) const noexcept { return (mask_ & queryMask) == queryMask; }
    [[nodiscard]] [[gnu::always_inline]] constexpr StorageType raw() const noexcept { return mask_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool empty() const noexcept { return mask_ == 0; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool any() const noexcept { return mask_ != 0; }
    [[nodiscard]] [[gnu::always_inline]] inline u32 count() const noexcept { return BitOps<StorageType>::popcount(mask_); }

    template <typename... Args>
    [[nodiscard]] static constexpr StorageType make_mask(Args... args) noexcept {
        return ((static_cast<StorageType>(1) << static_cast<u32>(args)) | ...);
    }
};

template <typename EnumType, typename StorageType = u32>
using EnumBitmask = Mask<EnumType, sizeof(StorageType) * 8u>;

// ============================================================================
// 2I. TOÁN TỬ LAZY 1-PASS DÙNG CHUNG CHO MỌI BITSOURCE
// ============================================================================
template <detail::BitSourceRef L, detail::BitSourceRef R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpOr,  L, R> operator|(L&& l, R&& r) noexcept { return { std::forward<L>(l), std::forward<R>(r) }; }
template <detail::BitSourceRef L, detail::BitSourceRef R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpAnd, L, R> operator&(L&& l, R&& r) noexcept { return { std::forward<L>(l), std::forward<R>(r) }; }
template <detail::BitSourceRef L, detail::BitSourceRef R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpXor, L, R> operator^(L&& l, R&& r) noexcept { return { std::forward<L>(l), std::forward<R>(r) }; }
template <detail::BitSourceRef L, detail::BitSourceRef R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpSub, L, R> operator-(L&& l, R&& r) noexcept { return { std::forward<L>(l), std::forward<R>(r) }; }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr bool operator==(const L& l, const R& r) noexcept { return detail::BitKernel::equal(l, r); }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr bool operator!=(const L& l, const R& r) noexcept { return !detail::BitKernel::equal(l, r); }

static_assert(sizeof(Mask<u64>) == 8 && std::is_trivially_copyable_v<Mask<u64>>,
              "Mask<u64> must be 8 bytes trivially copyable");
static_assert(sizeof(Mask<u64[1]>) == 8 && std::is_standard_layout_v<Mask<u64[1]>> && std::is_trivially_copyable_v<Mask<u64[1]>>,
              "Mask<u64[1]> must be 8 bytes standard-layout");
static_assert(sizeof(Mask<u64[2]>) == 16 && alignof(Mask<u64[2]>) == 16 && std::is_standard_layout_v<Mask<u64[2]>>,
              "Mask<u64[2]> must be 16B SIMD128-aligned");
static_assert(sizeof(Mask<u64[3]>) == 24 && std::is_standard_layout_v<Mask<u64[3]>> && std::is_trivially_copyable_v<Mask<u64[3]>>,
              "Mask<u64[3]> (64|64|64) must be 24 bytes contiguous standard-layout");
static_assert(sizeof(Mask<u64[4]>) == 32 && alignof(Mask<u64[4]>) == 16 && std::is_standard_layout_v<Mask<u64[4]>>,
              "Mask<u64[4]> must be 32B SIMD128-aligned");
static_assert(sizeof(Mask<const u64*, 4>) == (sizeof(void*) == 4 ? 16 : 24), "Mask<const u64*, 4> must stay 16B on wasm32 (fits in registers by value)");
static_assert(sizeof(Mask<u64[], 2>) == (sizeof(void*) == 4 ? 32 : 48), "Mask<u64[], 2> must remain 32B on wasm32");
static_assert(sizeof(Mask<u64[], 4>) == (sizeof(void*) == 4 ? 48 : 64), "Mask<u64[], 4> must remain 48B on wasm32");

using DefaultSlotMask = Mask<u64[], kMaskBlocksOf<MAX_TIMELINE_SLOTS>>;

} // namespace stockcut
