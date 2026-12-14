// ============================================================================
// native/core/tensor.h
// PURE ANONYMOUS SOA TENSOR ALGEBRA (Tensor<V4, U32, U8> & FloatTensor<Cols>)
// ----------------------------------------------------------------------------
// Implements Axiom F2 (math/06_pure_dataflow_algebra.md) & GEMINI Rule 7.8:
//   - "Optimize Once, Benefit Everywhere": ONE 64B-aligned SoA tensor primitive
//     owning contiguous SIMD128 vector columns (Vec4f / u32 / u8 / float).
//   - Eliminates repeated manual multi-plane arrays (`rect4_`, `xform4_`,
//     `color4_`, `idx_`, `norm_`, ...) and repeated SIMD tail/reduction loops.
//   - Compile-time indexed columns (`v4<Col>()`, `u32s<Col>()`, `u8s<Col>()`):
//     zero runtime dispatch, zero pointer chasing, zero heap alloc in hot loop.
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"
#include <cstring>
#include <type_traits>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

namespace detail {
template <typename T, usize N, usize InitCap>
using ColBank = std::conditional_t<(N > 0u), MultiArray<MultiArray<T[], InitCap>, (N > 0u ? N : 1u)>, u8>;
} // namespace detail

// ============================================================================
// 1. Tensor<Vec4Cols, U32Cols, U8Cols, InitCap>
//    Multi-column 64B-aligned SoA tensor with SIMD128 tail padding & folds.
// ============================================================================
template <usize Vec4Cols, usize U32Cols = 0u, usize U8Cols = 0u, usize InitCap = 0u>
struct alignas(64) Tensor {
    static constexpr usize kVec4Cols = Vec4Cols;
    static constexpr usize kU32Cols  = U32Cols;
    static constexpr usize kU8Cols   = U8Cols;

    detail::ColBank<Vec4f, Vec4Cols, InitCap> v4Cols_{};
    detail::ColBank<u32,   U32Cols,  InitCap> u32Cols_{};
    detail::ColBank<u8,    U8Cols,   InitCap> u8Cols_{};

    [[nodiscard]] [[gnu::always_inline]] inline u32 capacity() const noexcept {
        if constexpr (Vec4Cols > 0u)      return v4Cols_[0].capacity();
        else if constexpr (U32Cols > 0u)  return u32Cols_[0].capacity();
        else if constexpr (U8Cols > 0u)   return u8Cols_[0].capacity();
        else                              return 0u;
    }

    inline void ensure(u32 minRows) noexcept {
        if constexpr (Vec4Cols > 0u) {
            if (v4Cols_[0].capacity() < minRows + 2u) [[unlikely]] {
                const u32 cap = minRows + 2u;
                for (usize c = 0u; c < Vec4Cols; ++c) v4Cols_[c].ensure_zeroed(cap);
            }
        }
        if constexpr (U32Cols > 0u) {
            if (u32Cols_[0].capacity() < minRows + 12u) [[unlikely]] {
                const u32 cap = (minRows + 15u) & ~3u;
                for (usize c = 0u; c < U32Cols; ++c) u32Cols_[c].ensure_zeroed(cap);
            }
        }
        if constexpr (U8Cols > 0u) {
            if (u8Cols_[0].capacity() < minRows + 16u) [[unlikely]] {
                const u32 cap = (minRows + 31u) & ~15u;
                for (usize c = 0u; c < U8Cols; ++c) u8Cols_[c].ensure_zeroed(cap);
            }
        }
    }

    [[gnu::always_inline]] inline void clear_tail(u32 n) noexcept {
#if defined(__wasm_simd128__)
        const v128_t z = wasm_i32x4_splat(0);
        if constexpr (U8Cols > 0u) {
            for (usize c = 0u; c < U8Cols; ++c) wasm_v128_store(u8Cols_[c].data() + n, z);
        }
        if constexpr (U32Cols > 0u) {
            for (usize c = 0u; c < U32Cols; ++c) wasm_v128_store(u32Cols_[c].data() + n, z);
        }
#else
        if constexpr (U8Cols > 0u) {
            for (usize c = 0u; c < U8Cols; ++c) std::memset(u8Cols_[c].data() + n, 0, 16u);
        }
        if constexpr (U32Cols > 0u) {
            for (usize c = 0u; c < U32Cols; ++c) std::memset(u32Cols_[c].data() + n, 0, 16u);
        }
#endif
    }

    // --- Vec4f column accessors ---
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline Vec4f* v4_data() noexcept {
        static_assert(Col < Vec4Cols);
        return v4Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f* v4_data() const noexcept {
        static_assert(Col < Vec4Cols);
        return v4Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline Vec4f& v4(u32 row) noexcept {
        static_assert(Col < Vec4Cols);
        return v4Cols_[Col][row];
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const Vec4f& v4(u32 row) const noexcept {
        static_assert(Col < Vec4Cols);
        return v4Cols_[Col][row];
    }

    // --- u32 column accessors ---
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline u32* u32_data() noexcept {
        static_assert(Col < U32Cols);
        return u32Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const u32* u32_data() const noexcept {
        static_assert(Col < U32Cols);
        return u32Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline u32& u32_at(u32 row) noexcept {
        static_assert(Col < U32Cols);
        return u32Cols_[Col][row];
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const u32& u32_at(u32 row) const noexcept {
        static_assert(Col < U32Cols);
        return u32Cols_[Col][row];
    }

    // --- u8 column accessors ---
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline u8* u8_data() noexcept {
        static_assert(Col < U8Cols);
        return u8Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const u8* u8_data() const noexcept {
        static_assert(Col < U8Cols);
        return u8Cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline u8& u8_at(u32 row) noexcept {
        static_assert(Col < U8Cols);
        return u8Cols_[Col][row];
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const u8& u8_at(u32 row) const noexcept {
        static_assert(Col < U8Cols);
        return u8Cols_[Col][row];
    }

    // --- Shared SIMD128 Algebraic Reductions (Optimize Once, Benefit Everywhere!) ---
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline u8 or_reduce_u8(u32 count) const noexcept {
        static_assert(Col < U8Cols);
        const u8* const p = u8Cols_[Col].data();
#if defined(__wasm_simd128__)
        v128_t acc = wasm_i32x4_splat(0);
        for (u32 i = 0u; i < count; i += 16u) {
            acc = wasm_v128_or(acc, wasm_v128_load(p + i));
        }
        const u64 lo = static_cast<u64>(wasm_i64x2_extract_lane(acc, 0));
        const u64 hi = static_cast<u64>(wasm_i64x2_extract_lane(acc, 1));
        u64 w = lo | hi;
        w |= w >> 32;
        w |= w >> 16;
        w |= w >> 8;
        return static_cast<u8>(w & 0xFFu);
#else
        u8 acc = 0u;
        for (u32 i = 0u; i < count; ++i) acc |= p[i];
        return acc;
#endif
    }

    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline bool has_multi_nonzero_u32(u32 count) const noexcept {
        static_assert(Col < U32Cols);
        const u32* const p = u32Cols_[Col].data();
#if defined(__wasm_simd128__)
        const v128_t vZero = wasm_i32x4_splat(0);
        const v128_t vAllF = wasm_i32x4_splat(-1);
        v128_t vMin = vAllF, vMax = vZero;
        for (u32 i = 0u; i < count; i += 4u) {
            const v128_t vt = wasm_v128_load(p + i);
            vMin = wasm_u32x4_min(vMin, wasm_v128_bitselect(vt, vAllF, wasm_i32x4_ne(vt, vZero)));
            vMax = wasm_u32x4_max(vMax, vt);
        }
        vMin = wasm_u32x4_min(vMin, wasm_i32x4_shuffle(vMin, vMin, 2, 3, 0, 1));
        vMin = wasm_u32x4_min(vMin, wasm_i32x4_shuffle(vMin, vMin, 1, 0, 3, 2));
        vMax = wasm_u32x4_max(vMax, wasm_i32x4_shuffle(vMax, vMax, 2, 3, 0, 1));
        vMax = wasm_u32x4_max(vMax, wasm_i32x4_shuffle(vMax, vMax, 1, 0, 3, 2));
        return static_cast<u32>(wasm_i32x4_extract_lane(vMin, 0)) <
               static_cast<u32>(wasm_i32x4_extract_lane(vMax, 0));
#else
        u32 minV = 0xFFFFFFFFu, maxV = 0u;
        for (u32 i = 0u; i < count; ++i) {
            const u32 t = p[i];
            if (t != 0u) {
                if (t < minV) minV = t;
                if (t > maxV) maxV = t;
            }
        }
        return minV < maxV;
#endif
    }

    template <usize SrcV4, usize SrcU32, usize SrcU8, usize SrcCap>
    inline void copy_rows_from(
        u32 dstOff,
        const Tensor<SrcV4, SrcU32, SrcU8, SrcCap>& src,
        u32 srcOff,
        u32 n
    ) noexcept {
        constexpr usize kCopyV4  = (Vec4Cols < SrcV4) ? Vec4Cols : SrcV4;
        constexpr usize kCopyU32 = (U32Cols  < SrcU32) ? U32Cols  : SrcU32;
        constexpr usize kCopyU8  = (U8Cols   < SrcU8) ? U8Cols   : SrcU8;
        if constexpr (kCopyV4 > 0u) {
            for (usize c = 0u; c < kCopyV4; ++c) {
                std::memcpy(v4Cols_[c].data() + dstOff, src.v4Cols_[c].data() + srcOff,
                            static_cast<usize>(n) * sizeof(Vec4f));
            }
        }
        if constexpr (kCopyU32 > 0u) {
            for (usize c = 0u; c < kCopyU32; ++c) {
                std::memcpy(u32Cols_[c].data() + dstOff, src.u32Cols_[c].data() + srcOff,
                            static_cast<usize>(n) * sizeof(u32));
            }
        }
        if constexpr (kCopyU8 > 0u) {
            for (usize c = 0u; c < kCopyU8; ++c) {
                std::memcpy(u8Cols_[c].data() + dstOff, src.u8Cols_[c].data() + srcOff,
                            static_cast<usize>(n));
            }
        }
    }
};

// ============================================================================
// 2. FloatTensor<Cols, InitCap>
//    64B-aligned N-column float32 SoA tensor for SIMD128 VM / Audio / Unit lanes.
// ============================================================================
template <usize Cols, usize InitCap = 0u>
struct alignas(64) FloatTensor {
    static_assert(Cols > 0u, "FloatTensor requires at least 1 column");
    static constexpr usize kCols = Cols;

    MultiArray<MultiArray<float[], InitCap>, Cols> cols_{};

    [[nodiscard]] [[gnu::always_inline]] inline u32 capacity() const noexcept {
        return cols_[0].capacity();
    }

    inline void ensure(u32 minRows) noexcept {
        if (cols_[0].capacity() < minRows) [[unlikely]] {
            for (usize c = 0u; c < Cols; ++c) cols_[c].ensure_zeroed(minRows);
        }
    }

    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline float* data() noexcept {
        static_assert(Col < Cols);
        return cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const float* data() const noexcept {
        static_assert(Col < Cols);
        return cols_[Col].data();
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline float& at(u32 row) noexcept {
        static_assert(Col < Cols);
        return cols_[Col][row];
    }
    template <usize Col>
    [[nodiscard]] [[gnu::always_inline]] inline const float& at(u32 row) const noexcept {
        static_assert(Col < Cols);
        return cols_[Col][row];
    }

    inline void splat_tail(u32 dstBegin, u32 dstEnd, u32 srcRow) noexcept {
        for (usize c = 0u; c < Cols; ++c) {
            const float v = cols_[c][srcRow];
            float* p = cols_[c].data();
            for (u32 t = dstBegin; t < dstEnd; ++t) p[t] = v;
        }
    }
};

} // namespace stockcut
