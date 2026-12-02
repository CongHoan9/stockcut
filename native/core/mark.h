// ============================================================================
// CoreEngine - Radix-64 Contiguous Arena & Unified Mask<Spec, Blocks>
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC — 1 BITKERNEL, 1 CRTP BASE, 0 HARDCODE 4]:
// - Arena<T, Capacity, InlineLimitBytes>: Cây Bitmask Radix-64 O(1) + mảng T phẳng.
// - detail::BitKernel : 1 lõi SIMD128 tổng quát (unroll cứng cho mọi kFixedWords = N
//                       + 1 tail cold dùng chung khi vượt kFixedWords, 0 hardcode 4!).
// - detail::BitBase<D>: 1 lớp nền CRTP (chuẩn Sentinel) dùng chung cho cả 4 Mask.
// - Mask<Spec, Blocks>: 1 template duy nhất theo std::is_array / is_pointer:
//   * Mask<u64> / Mask<u64[N]>: N tầng tĩnh POD (0 alias, 0 heap)
//   * Mask<u64*, K> / const*  : Non-owning Bank View (kFixedWords = K, 0 null-check)
//   * Mask<u64[], Blocks=4>   : Lõi mảng tĩnh words_[Blocks] (0 pointer-aliasing!)
//                               + đuôi mở rộng lạnh ext_ + Bank lồng trực tiếp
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
    { T::kFixedWords } -> std::convertible_to<u32>;
    { x.word_count() } -> std::convertible_to<u32>;
    { x.has_tail() }   -> std::convertible_to<bool>;
    { x.word(w) }      -> std::convertible_to<u64>;
};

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

template <typename T>
using ExprOperand = std::conditional_t<
    is_bit_expr<T>::value || (sizeof(T) <= 16 && std::is_trivially_copyable_v<T>),
    T,
    const T&
>;

// Sentinel bằng 0 cho các view mặc định (tổng quát cho mọi K <= 8)
alignas(16) inline constexpr u64 kZeroSentinel[8] = {};

// ============================================================================
// 2A. BitKernel: 1 Lõi SIMD128 Tổng Quát Duy Nhất (Compile-Time Unroll Mọi K!)
//     - Zero hardcode Blocks == 4
//     - Zero pointer aliasing trên mảng cố định u64[K]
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
        const u32 n = src.word_count();
        for (u32 w = Src::kFixedWords; w < n; ++w) if (src.word(w) != 0ULL) return true;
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
        u64 acc = 0ULL;
        const u32 n = src.word_count();
        for (u32 w = Src::kFixedWords; w < n; ++w) acc |= src.word(w);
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
        u32 total = 0u;
        const u32 n = src.word_count();
        for (u32 w = Src::kFixedWords; w < n; ++w) total += BitOps<u64>::popcount64(src.word(w));
        return total;
    }

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline u32 popcount_source(const Src& src) noexcept {
        constexpr u32 K = Src::kFixedWords;
        u32 total = 0u;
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
            const u32 n = src.word_count();
            for (u32 w = K; w < n; ++w) {
                u64 bits = src.word(w);
                const u32 base = w << 6;
                while (bits) fn(base | BitOps<u64>::pop_lsb(bits));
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
        for (u32 w = startW; w < lim; ++w) if (l.word(w) != r.word(w)) return false;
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

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline i32 top_source(const Src& src) noexcept {
        if (src.has_tail()) [[unlikely]] {
            for (i32 w = static_cast<i32>(src.word_count()) - 1; w >= static_cast<i32>(Src::kFixedWords); --w) {
                const u64 v = src.word(static_cast<u32>(w));
                if (v != 0ULL) return (w * 64) + static_cast<i32>(63 - __builtin_clzll(v));
            }
        }
        #pragma clang loop unroll(full)
        for (i32 w = static_cast<i32>(Src::kFixedWords) - 1; w >= 0; --w) {
            const u64 v = src.fixed_word(static_cast<u32>(w));
            if (v != 0ULL) return (w * 64) + static_cast<i32>(63 - __builtin_clzll(v));
        }
        return -1;
    }

    template <BitSource Src>
    [[nodiscard]] [[gnu::always_inline]] static inline i32 bottom_source(const Src& src) noexcept {
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < Src::kFixedWords; ++w) {
            const u64 v = src.fixed_word(w);
            if (v != 0ULL) return static_cast<i32>(w * 64u + static_cast<u32>(__builtin_ctzll(v)));
        }
        if (src.has_tail()) [[unlikely]] {
            const u32 n = src.word_count();
            for (u32 w = Src::kFixedWords; w < n; ++w) {
                const u64 v = src.word(w);
                if (v != 0ULL) return static_cast<i32>(w * 64u + static_cast<u32>(__builtin_ctzll(v)));
            }
        }
        return -1;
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
    [[nodiscard]] [[gnu::always_inline]] inline i32 top() const noexcept { return BitKernel::top_source(self()); }
    template <bool NonEmpty = false>
    [[nodiscard]] [[gnu::always_inline]] inline i32 bottom() const noexcept { return BitKernel::bottom_source(self()); }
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
    static constexpr u32 kFixedWords = (L::kFixedWords < R::kFixedWords) ? L::kFixedWords : R::kFixedWords;

    ExprOperand<L> lhs;
    ExprOperand<R> rhs;

    constexpr BitExpr(const L& l, const R& r) noexcept : lhs(l), rhs(r) {}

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
            return (lhs.has_tail() && (R::kFixedWords > kFixedWords || rhs.has_tail())) ||
                   (rhs.has_tail() && (L::kFixedWords > kFixedWords || lhs.has_tail())) ||
                   (L::kFixedWords != R::kFixedWords && false);
        } else if constexpr (std::is_same_v<Op, OpSub>) {
            return (L::kFixedWords > kFixedWords) || lhs.has_tail();
        } else {
            return (L::kFixedWords > kFixedWords) || (R::kFixedWords > kFixedWords) || lhs.has_tail() || rhs.has_tail();
        }
    }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept {
        return Op::apply(lhs.fixed_word(w), rhs.fixed_word(w));
    }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept {
        return Op::apply_v128(lhs.fixed_v128(w), rhs.fixed_v128(w));
    }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(u32 w) const noexcept {
        return Op::apply(lhs.word(w), rhs.word(w));
    }
};

} // namespace detail

// ============================================================================
// 2D. Mask<const u64*, K> & Mask<u64*, K>: Non-Owning Bank View (K bất kỳ!)
// ============================================================================
template <usize MinBlocks>
struct Mask<const u64*, MinBlocks> : detail::BitBase<Mask<const u64*, MinBlocks>> {
    static constexpr u32  kFixedWords = static_cast<u32>(MinBlocks);
    static constexpr bool kIsDynamic  = true;

    const u64* ptr_   = detail::kZeroSentinel;
    u32        count_ = static_cast<u32>(MinBlocks);

    constexpr Mask() noexcept = default;
    constexpr Mask(const u64* p, u32 n) noexcept : ptr_(p), count_(n) {}

    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return count_ > kFixedWords; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return ptr_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&ptr_[w]); }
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

    u64* ptr_   = nullptr;
    u32  count_ = 0u;

    constexpr Mask() noexcept = default;
    constexpr Mask(u64* p, u32 n) noexcept : ptr_(p), count_(n) {}

    [[nodiscard]] [[gnu::always_inline]] constexpr operator Mask<const u64*, MinBlocks>() const noexcept { return { ptr_, count_ }; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64* data() noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return ptr_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 depth() const noexcept { return count_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return count_ > kFixedWords; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return ptr_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&ptr_[w]); }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(usize b) const noexcept { return (b < count_) ? ptr_[b] : 0ULL; }
    [[gnu::always_inline]] inline void clear() noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::clear_fixed<kFixedWords>(ptr_);
        if (count_ > kFixedWords) [[unlikely]] std::memset(ptr_ + kFixedWords, 0, static_cast<usize>(count_ - kFixedWords) * sizeof(u64));
    }
    [[gnu::always_inline]] inline void set_bit(usize slot, bool val = true) noexcept {
        const u32 w = static_cast<u32>(slot >> 6);
        const u64 s = slot & 63u;
        ptr_[w] = (ptr_[w] & ~(1ULL << s)) | (static_cast<u64>(val) << s);
    }
    [[gnu::always_inline]] inline void clear_bit(usize slot) noexcept { ptr_[slot >> 6] &= ~(1ULL << (slot & 63u)); }
    [[nodiscard]] [[gnu::always_inline]] inline u32 pop_lsb() noexcept {
        for (u32 w = 0u; w < count_; ++w) if (ptr_[w] != 0ULL) return (w << 6) | BitOps<u64>::pop_lsb(ptr_[w]);
        return INVALID_U32;
    }
    [[gnu::always_inline]] inline void rebind(u64* p, u32 n) noexcept { ptr_ = p; count_ = n; }

    [[gnu::always_inline]] inline Mask& operator=(const Mask& rhs) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::copy_fixed<kFixedWords>(ptr_, rhs.ptr_);
        if (count_ > kFixedWords) [[unlikely]] {
            for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] = rhs.word(w);
        }
        return *this;
    }
    template <detail::BitSource Src>
    requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::eval_fixed<kFixedWords>(ptr_, src);
        if (count_ > kFixedWords) [[unlikely]] {
            for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] = src.word(w);
        }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator|=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpOr, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords) [[unlikely]] { for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] |= src.word(w); }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator&=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpAnd, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords) [[unlikely]] { for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] &= src.word(w); }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator^=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpXor, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords) [[unlikely]] { for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] ^= src.word(w); }
        return *this;
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline Mask& operator-=(const Src& src) noexcept {
        if constexpr (kFixedWords > 0u) detail::BitKernel::apply_fixed<detail::OpSub, kFixedWords>(ptr_, src);
        if (count_ > kFixedWords) [[unlikely]] { for (u32 w = kFixedWords; w < count_; ++w) ptr_[w] &= ~src.word(w); }
        return *this;
    }
};

// ============================================================================
// 2E. Mask<u64[N]>: N Tầng Tĩnh POD Liền Nhau (8*N bytes, Standard-Layout)
// ============================================================================
template <usize Blocks, usize Unused>
struct alignas(8) Mask<u64[Blocks], Unused> : detail::BitBase<Mask<u64[Blocks], Unused>> {
    static_assert(Blocks >= 1u, "Mask<u64[N]> requires N >= 1");

    MultiArray<u64, Blocks> words;

    static constexpr usize BLOCK_COUNT = Blocks;
    static constexpr usize BITS        = Blocks * 64u;
    static constexpr u32   kDepth      = static_cast<u32>(Blocks);
    static constexpr u32   kFixedWords = static_cast<u32>(Blocks);
    static constexpr bool  kIsDynamic  = false;

    using Base = detail::BitBase<Mask<u64[Blocks], Unused>>;
    using Base::operator==;
    using Base::operator!=;

    constexpr Mask() noexcept {
        #pragma clang loop unroll(full)
        for (usize b = 0; b < Blocks; ++b) words[b] = 0ULL;
    }
    constexpr Mask(u64 single_word) noexcept {
        words[0] = single_word;
        #pragma clang loop unroll(full)
        for (usize b = 1; b < Blocks; ++b) words[b] = 0ULL;
    }
    template <detail::BitSource Src>
    requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    constexpr Mask(const Src& src) noexcept {
        #pragma clang loop unroll(full)
        for (u32 b = 0u; b < kDepth; ++b) words[b] = src.word(b);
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
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return words[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&words[w]); }
#endif
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 word(usize b) const noexcept { return (b < Blocks) ? words[b] : 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64* data() noexcept { return words.data(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr const u64* data() const noexcept { return words.data(); }
    [[nodiscard]] [[gnu::always_inline]] constexpr operator Mask<const u64*, Blocks>() const noexcept { return { words.data(), kDepth }; }
    [[nodiscard]] [[gnu::always_inline]] constexpr operator Mask<u64*, Blocks>() noexcept { return { words.data(), kDepth }; }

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

    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator~() const noexcept { Mask r; for (usize b = 0; b < Blocks; ++b) r.words[b] = ~words[b]; return r; }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator|(const Mask& rhs) const noexcept { Mask r; for (usize b = 0; b < Blocks; ++b) r.words[b] = words[b] | rhs.words[b]; return r; }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator&(const Mask& rhs) const noexcept { Mask r; for (usize b = 0; b < Blocks; ++b) r.words[b] = words[b] & rhs.words[b]; return r; }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator^(const Mask& rhs) const noexcept { Mask r; for (usize b = 0; b < Blocks; ++b) r.words[b] = words[b] ^ rhs.words[b]; return r; }
    [[nodiscard]] [[gnu::always_inline]] constexpr Mask operator-(const Mask& rhs) const noexcept { Mask r; for (usize b = 0; b < Blocks; ++b) r.words[b] = words[b] & ~rhs.words[b]; return r; }
    [[gnu::always_inline]] constexpr Mask& operator|=(const Mask& rhs) noexcept { for (usize b = 0; b < Blocks; ++b) words[b] |= rhs.words[b]; return *this; }
    [[gnu::always_inline]] constexpr Mask& operator&=(const Mask& rhs) noexcept { for (usize b = 0; b < Blocks; ++b) words[b] &= rhs.words[b]; return *this; }
    [[gnu::always_inline]] constexpr Mask& operator^=(const Mask& rhs) noexcept { for (usize b = 0; b < Blocks; ++b) words[b] ^= rhs.words[b]; return *this; }
    [[gnu::always_inline]] constexpr Mask& operator-=(const Mask& rhs) noexcept { for (usize b = 0; b < Blocks; ++b) words[b] &= ~rhs.words[b]; return *this; }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator|=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpOr, kDepth>(words.data(), src); return *this; }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator&=(const Src& src) noexcept { detail::BitKernel::apply_fixed<detail::OpAnd, kDepth>(words.data(), src); return *this; }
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
    constexpr Mask() noexcept : Base() {}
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
    u64* ext_      = nullptr;
    u32  extCount_ = 0u;
    u32  extCap_   = 0u;

    Mask() noexcept = default;
    explicit Mask(u64 single_word) noexcept { words_[0] = single_word; }
    ~Mask() noexcept { if (ext_ != nullptr) [[unlikely]] free_ext_cold(); }

    Mask(const Mask& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        if (o.extCount_ != 0u) [[unlikely]] init_ext_copy_cold(o);
    }
    Mask(Mask&& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        ext_ = o.ext_; extCount_ = o.extCount_; extCap_ = o.extCap_;
        o.ext_ = nullptr; o.extCount_ = 0u; o.extCap_ = 0u;
        detail::BitKernel::clear_fixed<kFixedWords>(o.words_);
    }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    Mask(const Src& src) noexcept { assign_from(src); }

    [[gnu::always_inline]] inline Mask& operator=(const Mask& o) noexcept {
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        if ((extCount_ | o.extCount_) != 0u) [[unlikely]] copy_ext_cold(o);
        return *this;
    }
    [[gnu::always_inline]] inline Mask& operator=(Mask&& o) noexcept {
        if (this == &o) return *this;
        if (ext_ != nullptr) [[unlikely]] free_ext_cold();
        detail::BitKernel::copy_fixed<kFixedWords>(words_, o.words_);
        ext_ = o.ext_; extCount_ = o.extCount_; extCap_ = o.extCap_;
        o.ext_ = nullptr; o.extCount_ = 0u; o.extCap_ = 0u;
        detail::BitKernel::clear_fixed<kFixedWords>(o.words_);
        return *this;
    }
    template <detail::BitSource Src> requires (!std::is_same_v<std::remove_cvref_t<Src>, Mask>)
    [[gnu::always_inline]] inline Mask& operator=(const Src& src) noexcept { assign_from(src); return *this; }

    // --- BitSource interface (0 pointer aliasing trên words_!) ---
    [[nodiscard]] [[gnu::always_inline]] inline u64* fixed_data() noexcept { return words_; }
    [[nodiscard]] [[gnu::always_inline]] inline const u64* fixed_data() const noexcept { return words_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 word_count() const noexcept { return kFixedWords + extCount_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool has_tail() const noexcept { return extCount_ != 0u; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u32 capacity_depth() const noexcept { return kFixedWords + extCap_; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool is_inline() const noexcept { return ext_ == nullptr; }
    [[nodiscard]] [[gnu::always_inline]] constexpr u64 fixed_word(u32 w) const noexcept { return words_[w]; }
#if defined(__wasm_simd128__)
    [[nodiscard]] [[gnu::always_inline]] inline v128_t fixed_v128(u32 w) const noexcept { return wasm_v128_load(&words_[w]); }
#endif
    [[nodiscard]] [[gnu::always_inline]] inline u64 word(usize b) const noexcept {
        if (b < Blocks) [[likely]] return words_[b];
        const usize ew = b - Blocks;
        return (ew < extCount_) ? ext_[ew] : 0ULL;
    }

    [[nodiscard]] inline u32 depth() const noexcept {
        if (extCount_ != 0u) [[unlikely]] {
            for (u32 i = extCount_; i > 0u; --i) if (ext_[i - 1u] != 0ULL) return kFixedWords + i;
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
        if (minCapDepth <= kFixedWords + extCap_) return;
        const u32 needExt = minCapDepth - kFixedWords;
        u32 newCap = (extCap_ >= 4u) ? extCap_ : 4u;
        while (newCap < needExt) newCap <<= 1u;
        u64* nextPtr = static_cast<u64*>(std_aligned_alloc(64, static_cast<usize>(newCap) * sizeof(u64)));
        if (extCount_ > 0u) std::memcpy(nextPtr, ext_, static_cast<usize>(extCount_) * sizeof(u64));
        if (ext_ != nullptr) std_aligned_free(ext_);
        ext_    = nextPtr;
        extCap_ = newCap;
    }

    [[gnu::noinline]] void grow_to(u32 neededDepth) noexcept {
        if (neededDepth <= kFixedWords) return;
        const u32 needExt = neededDepth - kFixedWords;
        if (needExt <= extCount_) return;
        if (needExt > extCap_) reserve_depth(neededDepth);
        std::memset(ext_ + extCount_, 0, static_cast<usize>(needExt - extCount_) * sizeof(u64));
        extCount_ = needExt;
    }

    inline void compact() noexcept {
        while (extCount_ > 0u && ext_[extCount_ - 1u] == 0ULL) --extCount_;
        if (extCount_ == 0u && ext_ != nullptr) {
            std_aligned_free(ext_);
            ext_ = nullptr; extCap_ = 0u;
        }
    }

    [[gnu::always_inline]] inline void clear() noexcept {
        detail::BitKernel::clear_fixed<kFixedWords>(words_);
        if (extCount_ != 0u) [[unlikely]] extCount_ = 0u;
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
        else if (w - kFixedWords < extCount_) ext_[w - kFixedWords] &= ~(1ULL << (slot & 63u));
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
        if (extCount_ != 0u) [[unlikely]] {
            for (u32 ew = 0u; ew < extCount_; ++ew) if (ext_[ew] != 0ULL) return ((kFixedWords + ew) << 6) | BitOps<u64>::pop_lsb(ext_[ew]);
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
            else r.ext_[w - kFixedWords] = ~0ULL;
        }
        if (rem) {
            const u64 tail = (1ULL << rem) - 1ULL;
            if (full < Blocks) r.words_[full] = tail;
            else r.ext_[full - kFixedWords] = tail;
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

    // 4 toán tử gán hợp nhất vào ĐÚNG 1 template apply_ext_cold<Op>!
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
        if (extCount_ != 0u) [[unlikely]] apply_ext_cold<detail::OpAnd>(src);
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
        if (extCount_ != 0u) [[unlikely]] apply_ext_cold<detail::OpSub>(src);
        return *this;
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool operator==(const Mask& rhs) const noexcept { return detail::BitKernel::equal(*this, rhs); }
    [[nodiscard]] [[gnu::always_inline]] inline bool operator!=(const Mask& rhs) const noexcept { return !detail::BitKernel::equal(*this, rhs); }

    // --- Bank Lồng Trực Tiếp: strideDepth_ >= Blocks, trả Mask<u64*, Blocks> 0-if ---
    struct alignas(64) Bank {
        AlignedPtr<u64[]> words;
        u32 rowCount_    = 0u;
        u32 strideDepth_ = static_cast<u32>(Blocks);
        u32 capWords_    = 0u;

        [[nodiscard]] [[gnu::always_inline]] constexpr u32 row_count() const noexcept { return rowCount_; }
        [[nodiscard]] [[gnu::always_inline]] constexpr u32 stride_depth() const noexcept { return strideDepth_; }
        [[nodiscard]] [[gnu::always_inline]] constexpr u32 capacity_words() const noexcept { return capWords_; }

        [[nodiscard]] [[gnu::always_inline]] inline Mask<u64*, Blocks> operator[](u32 rowId) noexcept {
            return { words.get() + static_cast<usize>(rowId) * strideDepth_, strideDepth_ };
        }
        [[nodiscard]] [[gnu::always_inline]] inline Mask<const u64*, Blocks> operator[](u32 rowId) const noexcept {
            return { words.get() + static_cast<usize>(rowId) * strideDepth_, strideDepth_ };
        }

        inline void clear_all() noexcept {
            if (words && rowCount_ > 0u) std::memset(words.get(), 0, static_cast<usize>(rowCount_) * strideDepth_ * sizeof(u64));
        }
        [[gnu::always_inline]] inline void clear_row(u32 rowId) noexcept {
            if (words && rowId < rowCount_) std::memset(words.get() + static_cast<usize>(rowId) * strideDepth_, 0, static_cast<usize>(strideDepth_) * sizeof(u64));
        }
        inline void reshape(u32 newRowCount, u32 newStrideDepth) noexcept {
            const u32 sd = (newStrideDepth < static_cast<u32>(Blocks)) ? static_cast<u32>(Blocks) : newStrideDepth;
            const u32 needed = newRowCount * sd;
            if (needed == 0u) { rowCount_ = 0u; strideDepth_ = sd; return; }
            if (sd == strideDepth_ && needed <= capWords_ && words) {
                if (newRowCount > rowCount_) {
                    std::memset(words.get() + static_cast<usize>(rowCount_) * sd, 0, static_cast<usize>(newRowCount - rowCount_) * sd * sizeof(u64));
                }
                rowCount_ = newRowCount;
                return;
            }
            AlignedPtr<u64[]> next = make_unique_aligned_uninit<u64[]>(needed);
            std::memset(next.get(), 0, static_cast<usize>(needed) * sizeof(u64));
            const u32 copyRows = (rowCount_ < newRowCount) ? rowCount_ : newRowCount;
            const u32 copyStride = (strideDepth_ < sd) ? strideDepth_ : sd;
            if (words && copyRows > 0u) {
                for (u32 r = 0u; r < copyRows; ++r) {
                    std::memcpy(next.get() + static_cast<usize>(r) * sd, words.get() + static_cast<usize>(r) * strideDepth_, static_cast<usize>(copyStride) * sizeof(u64));
                }
            }
            words = std::move(next); rowCount_ = newRowCount; strideDepth_ = sd; capWords_ = needed;
        }
    };

private:
    [[gnu::noinline]] void free_ext_cold() noexcept { std_aligned_free(ext_); }
    [[gnu::noinline]] void init_ext_copy_cold(const Mask& o) noexcept {
        extCap_ = o.extCount_; extCount_ = o.extCount_;
        ext_ = static_cast<u64*>(std_aligned_alloc(64, static_cast<usize>(extCap_) * sizeof(u64)));
        std::memcpy(ext_, o.ext_, static_cast<usize>(extCount_) * sizeof(u64));
    }
    [[gnu::noinline]] void copy_ext_cold(const Mask& o) noexcept {
        if (this == &o) return;
        if (o.extCount_ == 0u) { extCount_ = 0u; return; }
        if (o.extCount_ > extCap_) reserve_depth(kFixedWords + o.extCount_);
        extCount_ = o.extCount_;
        std::memcpy(ext_, o.ext_, static_cast<usize>(extCount_) * sizeof(u64));
    }
    [[gnu::noinline]] void set_bit_ext_cold(u32 ew, u32 bit, bool val) noexcept {
        if (val) { if (ew >= extCount_) grow_to(kFixedWords + ew + 1u); ext_[ew] |= (1ULL << bit); }
        else if (ew < extCount_) ext_[ew] &= ~(1ULL << bit);
    }
    [[gnu::noinline]] u32 alloc_slot_ext_cold() noexcept {
        for (u32 ew = 0u; ew < extCount_; ++ew) {
            const u64 freeBits = ~ext_[ew];
            if (freeBits != 0ULL) { const u32 bit = BitOps<u64>::lsb(freeBits); ext_[ew] |= (1ULL << bit); return ((kFixedWords + ew) << 6) | bit; }
        }
        const u32 newEw = extCount_;
        grow_to(kFixedWords + newEw + 1u);
        ext_[newEw] = 1ULL;
        return (kFixedWords + newEw) << 6;
    }

    // ĐÚNG 1 template assign_ext_cold & 1 template apply_ext_cold<Op> duy nhất!
    template <detail::BitSource Src>
    [[gnu::noinline]] void assign_ext_cold(const Src& src) noexcept {
        const u32 sd = src.word_count();
        if (sd <= kFixedWords) { extCount_ = 0u; return; }
        const u32 needExt = sd - kFixedWords;
        if (needExt > extCap_) reserve_depth(sd);
        extCount_ = needExt;
        for (u32 ew = 0u; ew < needExt; ++ew) ext_[ew] = src.word(kFixedWords + ew);
    }
    template <typename Op, detail::BitSource Src>
    [[gnu::noinline]] void apply_ext_cold(const Src& src) noexcept {
        if constexpr (std::is_same_v<Op, detail::OpOr> || std::is_same_v<Op, detail::OpXor>) {
            const u32 sd = src.word_count();
            if (sd > kFixedWords + extCount_) grow_to(sd);
        }
        for (u32 ew = 0u; ew < extCount_; ++ew) ext_[ew] = Op::apply(ext_[ew], src.word(kFixedWords + ew));
    }
    template <detail::BitSource Src>
    [[gnu::always_inline]] inline void assign_from(const Src& src) noexcept {
        detail::BitKernel::eval_fixed<kFixedWords>(words_, src);
        if constexpr (Src::kFixedWords > kFixedWords) { assign_ext_cold(src); }
        else if ((extCount_ != 0u) | src.has_tail()) [[unlikely]] { assign_ext_cold(src); }
    }
};

// ============================================================================
// 2H. TOÁN TỬ LAZY 1-PASS DÙNG CHUNG CHO MỌI BITSOURCE
// ============================================================================
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpOr,  L, R> operator|(const L& l, const R& r) noexcept { return { l, r }; }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpAnd, L, R> operator&(const L& l, const R& r) noexcept { return { l, r }; }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpXor, L, R> operator^(const L& l, const R& r) noexcept { return { l, r }; }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr detail::BitExpr<detail::OpSub, L, R> operator-(const L& l, const R& r) noexcept { return { l, r }; }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr bool operator==(const L& l, const R& r) noexcept { return detail::BitKernel::equal(l, r); }
template <detail::BitSource L, detail::BitSource R> requires (!detail::is_same_fixed_mask_v<L, R>)
[[nodiscard]] [[gnu::always_inline]] constexpr bool operator!=(const L& l, const R& r) noexcept { return !detail::BitKernel::equal(l, r); }

static_assert(sizeof(Mask<u64>) == 8 && std::is_trivially_copyable_v<Mask<u64>>,
              "Mask<u64> must be 8 bytes trivially copyable");
static_assert(sizeof(Mask<u64[1]>) == 8 && std::is_standard_layout_v<Mask<u64[1]>> && std::is_trivially_copyable_v<Mask<u64[1]>>,
              "Mask<u64[1]> must be 8 bytes standard-layout");
static_assert(sizeof(Mask<u64[3]>) == 24 && std::is_standard_layout_v<Mask<u64[3]>> && std::is_trivially_copyable_v<Mask<u64[3]>>,
              "Mask<u64[3]> (64|64|64) must be 24 bytes contiguous standard-layout");
static_assert(sizeof(Mask<u64[], 2>) == 32, "Mask<u64[], 2> must be 32 bytes");
static_assert(sizeof(Mask<u64[], 4>) == 48, "Mask<u64[], 4> must be 48 bytes");

using DefaultSlotMask = Mask<u64[], kMaskBlocksOf<MAX_TIMELINE_SLOTS>>;

} // namespace stockcut
