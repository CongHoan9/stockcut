#pragma once
// ============================================================================
// native/geom/spatial.h
// UNIFIED STOCKFISH-STYLE SELF-CONTAINED TEMPLATE: Spatial<Cols, Rows, CellT>
// ----------------------------------------------------------------------------
// "Optimize Once, Benefit Everywhere" (GEMINI.md Rule 7.8):
// Single source of truth for ALL 2D screen-space grid projections, halo
// dilation, O(1) scissor folding, SWAR coalesced dirty-tile rect extraction,
// and 8,192-bit SIMD128 hierarchical Hi-Z occlusion culling:
//   - Spatial<8, 8, bool>     (8B):     1x u64, 1-IMUL File Magic broadcast
//   - Spatial<16, 16, bool>   (32B):    2x v128_t (4x u64), SWAR rect merger
//   - Spatial<128, 64, bool>  (1,088B): 64x v128_t + u64 row summaries (Hi-Z)
//   - Spatial<Cols, Rows, T>  (generic payload + active bitmask + bounds)
// ============================================================================
#include "types.h"
#include "ds.h"
#include <cstring>
#include <algorithm>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {

namespace geom {

// ============================================================================
// PRIMARY TEMPLATE: Grid<Cols, Rows, CellT = bool> (Generic Payload Grid)
//   - Small payload (<= 16 KiB): inline MultiArray<CellT, kTotalCells> (L1 stack/POD)
//   - Large payload (>  16 KiB): lazy 64B-aligned AlignedPtr<CellT[]> (0B until init!)
// ============================================================================
template <u32 Cols, u32 Rows, typename CellT = bool>
struct alignas(64) Grid {
    static_assert(Cols > 0u && Rows > 0u, "Grid dimensions must be positive");
    static constexpr u32 kCols       = Cols;
    static constexpr u32 kRows       = Rows;
    static constexpr u32 kTotalCells = Cols * Rows;
    static constexpr usize kMaskWords = (static_cast<usize>(kTotalCells) + 63u) / 64u;
    static constexpr bool kInline    = (sizeof(CellT) * static_cast<usize>(kTotalCells)) <= 16384u;

    struct EmptyCells {};
    [[no_unique_address]] std::conditional_t<kInline, MultiArray<CellT, kTotalCells>, EmptyCells> inlineCells_{};
    [[no_unique_address]] std::conditional_t<!kInline, AlignedPtr<CellT[]>, EmptyCells>           heapCells_{};
    Mask<u64[], kMaskWords> activeMask{};
    float stageW   = 1920.0f;
    float stageH   = 1080.0f;
    float invCellW = static_cast<float>(Cols) / 1920.0f;
    float invCellH = static_cast<float>(Rows) / 1080.0f;

    [[nodiscard]] [[gnu::always_inline]] inline bool is_allocated() const noexcept {
        if constexpr (kInline) return true;
        else return heapCells_ != nullptr;
    }

    inline void ensure_allocated() noexcept {
        if constexpr (!kInline) {
            if (!heapCells_) [[unlikely]] {
                heapCells_ = make_unique_aligned<CellT[]>(kTotalCells);
            }
        }
    }

    [[nodiscard]] [[gnu::always_inline]] inline CellT* cell_data() noexcept {
        if constexpr (kInline) return inlineCells_.data();
        else { assert(heapCells_ != nullptr); return heapCells_.get(); }
    }
    [[nodiscard]] [[gnu::always_inline]] inline const CellT* cell_data() const noexcept {
        if constexpr (kInline) return inlineCells_.data();
        else { assert(heapCells_ != nullptr); return heapCells_.get(); }
    }
    [[nodiscard]] [[gnu::always_inline]] inline CellT& cell_at(u32 idx) noexcept {
        assert(idx < kTotalCells);
        return cell_data()[idx];
    }
    [[nodiscard]] [[gnu::always_inline]] inline const CellT& cell_at(u32 idx) const noexcept {
        assert(idx < kTotalCells);
        return cell_data()[idx];
    }
    [[gnu::always_inline]] inline void mark_active_cell(u32 idx) noexcept {
        assert(idx < kTotalCells);
        activeMask.set_bit(idx);
    }

    [[nodiscard]] [[gnu::always_inline]] static inline bool project_bounds(
        float x0, float y0, float x1, float y1,
        float w, float h, float invCW, float invCH,
        u32& outTx0, u32& outTy0, u32& outTx1, u32& outTy1
    ) noexcept {
        const float cx0 = (x0 > 0.0f) ? x0 : 0.0f;
        const float cy0 = (y0 > 0.0f) ? y0 : 0.0f;
        const float cx1 = (x1 < w) ? x1 : w;
        const float cy1 = (y1 < h) ? y1 : h;
        if (cx1 <= cx0 || cy1 <= cy0) {
            outTx0 = outTy0 = outTx1 = outTy1 = 0u;
            return false;
        }
        outTx0 = static_cast<u32>(cx0 * invCW);
        outTy0 = static_cast<u32>(cy0 * invCH);
        outTx1 = static_cast<u32>((cx1 - 0.001f) * invCW);
        outTy1 = static_cast<u32>((cy1 - 0.001f) * invCH);
        if (outTx0 >= Cols) outTx0 = Cols - 1u;
        if (outTy0 >= Rows) outTy0 = Rows - 1u;
        if (outTx1 >= Cols) outTx1 = Cols - 1u;
        if (outTy1 >= Rows) outTy1 = Rows - 1u;
        return (outTx1 >= outTx0) && (outTy1 >= outTy0);
    }

    inline void init(float w, float h) noexcept {
        ensure_allocated();
        stageW   = (w > 0.0f) ? w : 1920.0f;
        stageH   = (h > 0.0f) ? h : 1080.0f;
        invCellW = static_cast<float>(Cols) / stageW;
        invCellH = static_cast<float>(Rows) / stageH;
        clear();
    }

    inline void clear() noexcept {
        if (!is_allocated()) {
            activeMask.clear();
            return;
        }
        CellT* c = cell_data();
        activeMask.for_each_active([&](u32 idx) noexcept {
            c[idx].clear();
        });
        activeMask.clear();
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool get_bounds(
        float x0, float y0, float x1, float y1,
        u32& outTx0, u32& outTy0, u32& outTx1, u32& outTy1
    ) const noexcept {
        return project_bounds(x0, y0, x1, y1, stageW, stageH, invCellW, invCellH,
                              outTx0, outTy0, outTx1, outTy1);
    }

    [[nodiscard]] [[gnu::always_inline]] inline const CellT& query_point(float x, float y) const noexcept {
        const u32 tx = min<u32>(Cols - 1u, static_cast<u32>(max(0.0f, x) * invCellW));
        const u32 ty = min<u32>(Rows - 1u, static_cast<u32>(max(0.0f, y) * invCellH));
        return cell_at(ty * Cols + tx);
    }

    template <typename Fn>
    inline void for_each_active(Fn&& fn) const noexcept {
        if (!is_allocated()) return;
        const CellT* c = cell_data();
        activeMask.for_each_active([&](u32 idx) noexcept {
            fn(c[idx], idx);
        });
    }
};

// ============================================================================
// SPECIALIZATION 1: Grid<8, 8, bool> (8 BYTES = 1x u64, 1-IMUL FILE MAGIC)
// ============================================================================
template <>
struct alignas(8) Grid<8u, 8u, bool> {
    static constexpr u32 kCols = 8u;
    static constexpr u32 kRows = 8u;
    static constexpr u64 kNotCol0 = 0xFEFEFEFEFEFEFEFEULL;
    static constexpr u64 kNotCol7 = 0x7F7F7F7F7F7F7F7FULL;

    u64 value = 0ULL;

    constexpr Grid() noexcept = default;
    constexpr Grid(u64 v) noexcept : value(v) {}
    constexpr Grid(const Mask<u64[1]>& m) noexcept : value(m.word(0)) {}
    constexpr Grid(const Mask<u64>& m) noexcept : value(m.word(0)) {}

    constexpr Grid& operator=(u64 v) noexcept { value = v; return *this; }
    constexpr Grid& operator=(const Mask<u64[1]>& m) noexcept { value = m.word(0); return *this; }
    constexpr Grid& operator=(const Mask<u64>& m) noexcept { value = m.word(0); return *this; }
    constexpr operator u64() const noexcept { return value; }

    constexpr void clear() noexcept { value = 0ULL; }
    [[nodiscard]] constexpr bool empty() const noexcept { return value == 0ULL; }
    [[nodiscard]] constexpr bool any() const noexcept { return value != 0ULL; }
    [[nodiscard]] constexpr bool is_full() const noexcept { return value == ~0ULL; }
    [[nodiscard]] inline i32 popcount() const noexcept { return static_cast<i32>(BitOps<u64>::popcount64(value)); }
    [[nodiscard]] inline i32 lsb() const noexcept {
        const u64 safe = value | 1ULL;
        const i32 tz = static_cast<i32>(BitOps<u64>::lsb(safe));
        const i32 isZero = static_cast<i32>(value == 0ULL);
        return tz | (isZero << 6);
    }
    [[nodiscard]] inline i32 msb() const noexcept {
        const u64 safe = value | 1ULL;
        const i32 idx = static_cast<i32>(BitOps<u64>::msb(safe));
        const i32 isZero = static_cast<i32>(value == 0ULL);
        const i32 zeroMask = (isZero << 31) >> 31;
        return (idx & ~zeroMask) | zeroMask;
    }
    [[nodiscard]] inline u32 pop_lsb() noexcept { return BitOps<u64>::pop_lsb(value); }
    [[nodiscard]] constexpr Grid isolate_lsb() const noexcept { return Grid(value & (~value + 1ULL)); }
    [[nodiscard]] constexpr Grid reset_lsb() const noexcept { return Grid(value & (value + ~0ULL)); }
    [[nodiscard]] constexpr bool test_bit(i32 i) const noexcept { return ((value >> (i & 63)) & 1ULL) != 0ULL; }
    constexpr void set_bit(i32 i) noexcept { value |= (1ULL << (i & 63)); }
    constexpr void clear_bit(i32 i) noexcept { value &= ~(1ULL << (i & 63)); }

    constexpr Grid operator~() const noexcept { return Grid(~value); }
    constexpr Grid operator&(Grid o) const noexcept { return Grid(value & o.value); }
    constexpr Grid operator|(Grid o) const noexcept { return Grid(value | o.value); }
    constexpr Grid operator^(Grid o) const noexcept { return Grid(value ^ o.value); }
    constexpr Grid operator&(u64 rhs) const noexcept { return Grid(value & rhs); }
    constexpr Grid operator|(u64 rhs) const noexcept { return Grid(value | rhs); }
    constexpr Grid operator^(u64 rhs) const noexcept { return Grid(value ^ rhs); }
    constexpr Grid& operator&=(Grid o) noexcept { value &= o.value; return *this; }
    constexpr Grid& operator|=(Grid o) noexcept { value |= o.value; return *this; }
    constexpr Grid& operator^=(Grid o) noexcept { value ^= o.value; return *this; }
    constexpr Grid& operator&=(u64 rhs) noexcept { value &= rhs; return *this; }
    constexpr Grid& operator|=(u64 rhs) noexcept { value |= rhs; return *this; }
    constexpr Grid& operator^=(u64 rhs) noexcept { value ^= rhs; return *this; }
    constexpr bool operator==(Grid o) const noexcept { return value == o.value; }
    constexpr bool operator!=(Grid o) const noexcept { return value != o.value; }
    constexpr bool operator==(u64 rhs) const noexcept { return value == rhs; }
    constexpr bool operator!=(u64 rhs) const noexcept { return value != rhs; }
    [[nodiscard]] constexpr bool intersects(Grid o) const noexcept { return (value & o.value) != 0ULL; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool test_tile_idx(u32 idx) const noexcept {
        return ((value >> (idx & 63u)) & 1ULL) != 0ULL;
    }
    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_cell(Fn&& fn) const noexcept {
        u64 b = value;
        while (b != 0ULL) fn(BitOps<u64>::pop_lsb(b));
    }
    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_active(Fn&& fn) const noexcept {
        for_each_cell(std::forward<Fn>(fn));
    }

    [[nodiscard]] static constexpr i32 clamp_0_7(i32 v) noexcept {
        return (v < 0) ? 0 : ((v > 7) ? 7 : v);
    }

    // 1-IMUL File Magic broadcast for inclusive tile range [c0..c1] x [r0..r1]
    [[nodiscard]] static constexpr Grid from_tile_box(u32 c0, u32 r0, u32 c1, u32 r1) noexcept {
        const u64 colMask  = (0xFFULL >> (7u ^ c1)) & (0xFFULL << c0);
        const u64 rankMask = (~0ULL >> ((7u ^ r1) << 3u)) & (~0ULL << (r0 << 3u));
        return Grid((colMask * 0x0101010101010101ULL) & rankMask);
    }

    // Conservative Outer AABB projection (0 branches, 1 IMUL)
    [[nodiscard]] static constexpr Grid from_aabb_outer(
        double x0, double y0, double x1, double y1, double W, double H
    ) noexcept {
        const bool validIn = (x1 > x0) & (y1 > y0) & (W > 0.0) & (H > 0.0) &
                             (x1 > 0.0) & (y1 > 0.0) & (x0 < W) & (y0 < H);
        const u64 validMask = static_cast<u64>((static_cast<i64>(validIn) << 63) >> 63);
        const double invW = (W > 0.0) ? (8.0 / W) : 0.0;
        const double invH = (H > 0.0) ? (8.0 / H) : 0.0;
        const i32 c0 = clamp_0_7(static_cast<i32>(x0 * invW));
        const i32 c1 = clamp_0_7(static_cast<i32>((x1 - 0.001) * invW));
        const i32 r0 = clamp_0_7(static_cast<i32>(y0 * invH));
        const i32 r1 = clamp_0_7(static_cast<i32>((y1 - 0.001) * invH));
        const bool validCoords = (c1 >= c0) & (r1 >= r0);
        const u64 coordMask = static_cast<u64>((static_cast<i64>(validCoords) << 63) >> 63);
        const Grid box = from_tile_box(static_cast<u32>(c0), static_cast<u32>(r0),
                                          static_cast<u32>(c1), static_cast<u32>(r1));
        return Grid(box.value & validMask & coordMask);
    }

    // Strict Inner AABB coverage (cells 100% contained inside AABB)
    [[nodiscard]] static constexpr Grid from_aabb_inner(
        double x0, double y0, double x1, double y1, double W, double H
    ) noexcept {
        const bool validIn = (x1 > x0) & (y1 > y0) & (W > 0.0) & (H > 0.0);
        const u64 validMask = static_cast<u64>((static_cast<i64>(validIn) << 63) >> 63);
        const double invW = (W > 0.0) ? (8.0 / W) : 0.0;
        const double invH = (H > 0.0) ? (8.0 / H) : 0.0;
        i32 c0 = (x0 <= 0.0) ? 0 : static_cast<i32>(x0 * invW + 0.99999);
        i32 c1 = (x1 >= W)   ? 7 : static_cast<i32>(x1 * invW + 0.00001) - 1;
        i32 r0 = (y0 <= 0.0) ? 0 : static_cast<i32>(y0 * invH + 0.99999);
        i32 r1 = (y1 >= H)   ? 7 : static_cast<i32>(y1 * invH + 0.00001) - 1;
        if (c1 < c0 || r1 < r0 || c1 < 0 || r1 < 0 || c0 > 7 || r0 > 7) {
            return Grid(0ULL);
        }
        c0 = clamp_0_7(c0); c1 = clamp_0_7(c1);
        r0 = clamp_0_7(r0); r1 = clamp_0_7(r1);
        const bool validCoords = (c1 >= c0) & (r1 >= r0);
        const u64 coordMask = static_cast<u64>((static_cast<i64>(validCoords) << 63) >> 63);
        const Grid box = from_tile_box(static_cast<u32>(c0), static_cast<u32>(r0),
                                          static_cast<u32>(c1), static_cast<u32>(r1));
        return Grid(box.value & validMask & coordMask);
    }

    // Normalized UV rect [u0,v0,u1,v1] in [0,1] -> 8x8 tile bitmask (0 loops, 1 IMUL)
    [[nodiscard]] [[gnu::always_inline]] static inline Grid from_uv_outer(
        float u0, float v0, float u1, float v1
    ) noexcept {
        const float cu0 = clamp(u0, 0.0f, 1.0f);
        const float cv0 = clamp(v0, 0.0f, 1.0f);
        const float cu1 = clamp(u1, 0.0f, 1.0f);
        const float cv1 = clamp(v1, 0.0f, 1.0f);
        const u64 validMask = branchless_mask<u64>((cu1 > cu0) && (cv1 > cv0));
        const u32 tx0 = min(7u, static_cast<u32>(cu0 * 8.0f));
        const u32 ty0 = min(7u, static_cast<u32>(cv0 * 8.0f));
        const u32 tx1 = max(tx0, min(7u, static_cast<u32>(max(0.0f, cu1 * 8.0f - 1e-5f))));
        const u32 ty1 = max(ty0, min(7u, static_cast<u32>(max(0.0f, cv1 * 8.0f - 1e-5f))));
        return Grid(from_tile_box(tx0, ty0, tx1, ty1).value & validMask);
    }

    // Integer pixel rect [x0..x1, y0..y1] -> 8x8 tile bitmask (ChunkGrid ABI)
    [[nodiscard]] static constexpr Grid from_pixel_rect_u32(
        u32 x0, u32 y0, u32 x1, u32 y1, u32 W, u32 H
    ) noexcept {
        if (W == 0u || H == 0u || x1 <= x0 || y1 <= y0) return Grid(0ULL);
        const u32 tx0 = (x0 * 8u) / W;
        const u32 ty0 = (y0 * 8u) / H;
        const u32 tx1 = ((x1 - 1u) * 8u) / W;
        const u32 ty1 = ((y1 - 1u) * 8u) / H;
        const u32 cx0 = (tx0 < 8u) ? tx0 : 7u;
        const u32 cy0 = (ty0 < 8u) ? ty0 : 7u;
        const u32 cx1 = (tx1 < 8u) ? tx1 : 7u;
        const u32 cy1 = (ty1 < 8u) ? ty1 : 7u;
        return from_tile_box(cx0, cy0, cx1, cy1);
    }

    // Chebyshev 1-ring morphological dilation (8 bitwise ops, 0 loops)
    [[nodiscard]] [[gnu::always_inline]] constexpr Grid dilate() const noexcept {
        const u64 horiz = value | ((value & kNotCol0) >> 1u) | ((value & kNotCol7) << 1u);
        return Grid(horiz | (horiz >> 8u) | (horiz << 8u));
    }

    [[nodiscard]] inline Grid dilate_n(u32 radius) const noexcept {
        Grid res = *this;
        for (u32 i = 0u; i < radius && !res.is_full(); ++i) {
            res = res.dilate();
        }
        return res;
    }

    [[nodiscard]] static constexpr Grid from_aabb_conservative(
        double x0, double y0, double x1, double y1, double W, double H
    ) noexcept {
        return from_aabb_outer(x0, y0, x1, y1, W, H).dilate();
    }

    // Single source of truth for O(1) 8x8 bounding tile box fold (>>32, >>16, >>8 + lsb/msb)
    [[gnu::always_inline]] inline bool bounding_tile_box(
        u32& outC0, u32& outR0, u32& outC1, u32& outR1
    ) const noexcept {
        if (value == 0ULL) {
            outC0 = outR0 = outC1 = outR1 = 0u;
            return false;
        }
        outR0 = BitOps<u64>::lsb(value) >> 3u;
        outR1 = BitOps<u64>::msb(value) >> 3u;
        u64 folded = value | (value >> 32u);
        folded |= (folded >> 16u);
        folded |= (folded >> 8u);
        const u32 colMask = static_cast<u32>(folded & 0xFFULL);
        outC0 = BitOps<u32>::lsb(colMask);
        outC1 = BitOps<u32>::msb(colMask);
        return true;
    }

    // Returns rectangular hull bitmask covering [c0..c1] x [r0..r1] (or 0 if empty)
    [[nodiscard]] [[gnu::always_inline]] inline Grid to_bounding_rect_mask() const noexcept {
        u32 c0 = 0u, r0 = 0u, c1 = 0u, r1 = 0u;
        if (!bounding_tile_box(c0, r0, c1, r1)) return Grid(0ULL);
        return from_tile_box(c0, r0, c1, r1);
    }

    // Branchless OpenGL Y-up scissor box (0 if/branch)
    [[gnu::always_inline]] inline bool to_scissor_gl(
        double W, double H,
        double& outX, double& outY, double& outW, double& outH
    ) const noexcept {
        const u64 hasVal = (value | (~value + 1ULL)) >> 63u;
        const double validMask = static_cast<double>(hasVal);
        const u64 safeVal = value | (hasVal ^ 1ULL);
        const i32 rMin = static_cast<i32>(BitOps<u64>::lsb(safeVal)) >> 3;
        const i32 rMax = static_cast<i32>(BitOps<u64>::msb(safeVal)) >> 3;
        u64 folded = safeVal | (safeVal >> 32u);
        folded |= (folded >> 16u);
        folded |= (folded >> 8u);
        const u32 colMask = static_cast<u32>(folded & 0xFFULL);
        const i32 cMin = static_cast<i32>(BitOps<u32>::lsb(colMask));
        const i32 cMax = static_cast<i32>(BitOps<u32>::msb(colMask));
        const double tileW = W * 0.125;
        const double tileH = H * 0.125;
        outX = (cMin * tileW) * validMask;
        outW = ((cMax - cMin + 1) * tileW) * validMask;
        outY = (H - (rMax + 1) * tileH) * validMask;
        outH = ((rMax - rMin + 1) * tileH) * validMask;
        return hasVal != 0ULL;
    }

    inline bool to_scissor_box(
        double W, double H,
        double& outX, double& outY, double& outW, double& outH
    ) const noexcept {
        return to_scissor_gl(W, H, outX, outY, outW, outH);
    }

    enum class SpatialCoverage : u8 {
        ExactAABB = 0,
        ConservativeInner = 1,
        ConservativeOuter = 2
    };

    template <SpatialCoverage Coverage = SpatialCoverage::ExactAABB>
    [[nodiscard]] static constexpr Grid FromAABBT(
        double x0, double y0, double x1, double y1, double W, double H
    ) noexcept {
        if constexpr (Coverage == SpatialCoverage::ConservativeInner) {
            return from_aabb_inner(x0, y0, x1, y1, W, H);
        } else if constexpr (Coverage == SpatialCoverage::ConservativeOuter) {
            return from_aabb_conservative(x0, y0, x1, y1, W, H);
        } else {
            return from_aabb_outer(x0, y0, x1, y1, W, H);
        }
    }

    [[nodiscard]] static constexpr Grid FromAABB(double x0, double y0, double x1, double y1, double W, double H) noexcept {
        return from_aabb_outer(x0, y0, x1, y1, W, H);
    }
    [[nodiscard]] static constexpr Grid FromAABBInner(double x0, double y0, double x1, double y1, double W, double H) noexcept {
        return from_aabb_inner(x0, y0, x1, y1, W, H);
    }
    [[nodiscard]] static constexpr Grid FromAABBConservative(double x0, double y0, double x1, double y1, double W, double H) noexcept {
        return from_aabb_conservative(x0, y0, x1, y1, W, H);
    }
};
static_assert(sizeof(Grid<8u, 8u, bool>) == 8u && alignof(Grid<8u, 8u, bool>) == 8u,
              "Grid<8,8,bool> must be exactly 8 bytes");

// ============================================================================
// SPECIALIZATION 2: Grid<16, 16, bool> (32 BYTES = 2x v128_t, 256 TILES)
// Layout: words_[w] packs 4 rows of 16 bits each (row r -> word r>>2, shift (r&3)*16).
//   - 4x finer than 8x8: 1 tile @ 4K UHD = 240 x 135 px!
//   - 2 WASM SIMD128 instructions for 256-bit intersects() / OR / AND!
//   - Zero-loop SWAR 1-IMUL projection + Chebyshev dilation!
//   - SWAR Carry-Ripple Horizontal + Vertical Coalesced Disjoint Rect Extractor!
// ============================================================================
template <>
struct alignas(16) Grid<16u, 16u, bool> {
    static constexpr u32 kCols = 16u;
    static constexpr u32 kRows = 16u;
    static constexpr u64 kNotCol0 = 0xFFFEFFFEFFFEFFFEULL;
    static constexpr u64 kNotCol15 = 0x7FFF7FFF7FFF7FFFULL;

    MultiArray<u64, 4> words_{};

    constexpr Grid() noexcept : words_{{0ULL, 0ULL, 0ULL, 0ULL}} {}
    constexpr Grid(u64 w0, u64 w1, u64 w2, u64 w3) noexcept : words_{{w0, w1, w2, w3}} {}

    inline void clear() noexcept {
        words_[0] = words_[1] = words_[2] = words_[3] = 0ULL;
    }

    inline void fill_all() noexcept {
        words_[0] = words_[1] = words_[2] = words_[3] = ~0ULL;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool empty() const noexcept {
#if defined(__wasm_simd128__)
        const v128_t v = wasm_v128_or(wasm_v128_load(&words_[0]), wasm_v128_load(&words_[2]));
        return !wasm_v128_any_true(v);
#else
        return (words_[0] | words_[1] | words_[2] | words_[3]) == 0ULL;
#endif
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool any() const noexcept {
        return !empty();
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_full() const noexcept {
        return (words_[0] & words_[1] & words_[2] & words_[3]) == ~0ULL;
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 popcount() const noexcept {
        return BitOps<u64>::popcount64(words_[0]) + BitOps<u64>::popcount64(words_[1]) +
               BitOps<u64>::popcount64(words_[2]) + BitOps<u64>::popcount64(words_[3]);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool test_cell(u32 c, u32 r) const noexcept {
        return ((words_[r >> 2u] >> (((r & 3u) << 4u) + (c & 15u))) & 1ULL) != 0ULL;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool test_tile_idx(u32 idx) const noexcept {
        return ((words_[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
    }

    template <typename Fn>
    [[gnu::always_inline]] inline void for_each_cell(Fn&& fn) const noexcept {
        #pragma clang loop unroll(full)
        for (u32 w = 0u; w < 4u; ++w) {
            u64 b = words_[w];
            const u32 base = w << 6u;
            while (b != 0ULL) fn(base | BitOps<u64>::pop_lsb(b));
        }
    }

    [[gnu::always_inline]] inline void set_cell(u32 c, u32 r) noexcept {
        words_[r >> 2u] |= (1ULL << (((r & 3u) << 4u) + (c & 15u)));
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool intersects(const Grid& o) const noexcept {
#if defined(__wasm_simd128__)
        const v128_t a0 = wasm_v128_load(&words_[0]);
        const v128_t b0 = wasm_v128_load(&o.words_[0]);
        const v128_t a1 = wasm_v128_load(&words_[2]);
        const v128_t b1 = wasm_v128_load(&o.words_[2]);
        return wasm_v128_any_true(wasm_v128_or(wasm_v128_and(a0, b0), wasm_v128_and(a1, b1)));
#else
        return ((words_[0] & o.words_[0]) | (words_[1] & o.words_[1]) |
                (words_[2] & o.words_[2]) | (words_[3] & o.words_[3])) != 0ULL;
#endif
    }

    [[gnu::always_inline]] inline Grid& operator|=(const Grid& o) noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(&words_[0], wasm_v128_or(wasm_v128_load(&words_[0]), wasm_v128_load(&o.words_[0])));
        wasm_v128_store(&words_[2], wasm_v128_or(wasm_v128_load(&words_[2]), wasm_v128_load(&o.words_[2])));
#else
        words_[0] |= o.words_[0]; words_[1] |= o.words_[1];
        words_[2] |= o.words_[2]; words_[3] |= o.words_[3];
#endif
        return *this;
    }

    [[gnu::always_inline]] inline Grid& operator&=(const Grid& o) noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(&words_[0], wasm_v128_and(wasm_v128_load(&words_[0]), wasm_v128_load(&o.words_[0])));
        wasm_v128_store(&words_[2], wasm_v128_and(wasm_v128_load(&words_[2]), wasm_v128_load(&o.words_[2])));
#else
        words_[0] &= o.words_[0]; words_[1] &= o.words_[1];
        words_[2] &= o.words_[2]; words_[3] &= o.words_[3];
#endif
        return *this;
    }

    [[gnu::always_inline]] inline Grid& operator^=(const Grid& o) noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(&words_[0], wasm_v128_xor(wasm_v128_load(&words_[0]), wasm_v128_load(&o.words_[0])));
        wasm_v128_store(&words_[2], wasm_v128_xor(wasm_v128_load(&words_[2]), wasm_v128_load(&o.words_[2])));
#else
        words_[0] ^= o.words_[0]; words_[1] ^= o.words_[1];
        words_[2] ^= o.words_[2]; words_[3] ^= o.words_[3];
#endif
        return *this;
    }

    [[nodiscard]] inline Grid operator|(const Grid& o) const noexcept { Grid r = *this; r |= o; return r; }
    [[nodiscard]] inline Grid operator&(const Grid& o) const noexcept { Grid r = *this; r &= o; return r; }
    [[nodiscard]] inline Grid operator^(const Grid& o) const noexcept { Grid r = *this; r ^= o; return r; }
    [[nodiscard]] inline Grid operator~() const noexcept {
        return Grid(~words_[0], ~words_[1], ~words_[2], ~words_[3]);
    }
    [[nodiscard]] inline bool operator==(const Grid& o) const noexcept {
        return words_[0] == o.words_[0] && words_[1] == o.words_[1] &&
               words_[2] == o.words_[2] && words_[3] == o.words_[3];
    }
    [[nodiscard]] inline bool operator!=(const Grid& o) const noexcept { return !(*this == o); }

    [[nodiscard]] static constexpr i32 clamp_0_15(i32 v) noexcept {
        return (v < 0) ? 0 : ((v > 15) ? 15 : v);
    }

    // Zero-loop 1-IMUL broadcast for inclusive tile box [c0..c1] x [r0..r1] in [0..15]^2
    [[nodiscard]] [[gnu::always_inline]] static inline Grid from_tile_box(
        u32 c0, u32 r0, u32 c1, u32 r1
    ) noexcept {
        const u64 row16 = ((1ULL << (c1 - c0 + 1u)) - 1ULL) << c0;
        const u64 bcast = row16 * 0x0001000100010001ULL;
        const u32 allRows = ((1u << (r1 - r0 + 1u)) - 1u) << r0;
        static constexpr u64 kSubRowLut[16] = {
            0x0000000000000000ULL, 0x000000000000FFFFULL, 0x00000000FFFF0000ULL, 0x00000000FFFFFFFFULL,
            0x0000FFFF00000000ULL, 0x0000FFFF0000FFFFULL, 0x0000FFFFFFFF0000ULL, 0x0000FFFFFFFFFFFFULL,
            0xFFFF000000000000ULL, 0xFFFF00000000FFFFULL, 0xFFFF0000FFFF0000ULL, 0xFFFF0000FFFFFFFFULL,
            0xFFFFFFFF00000000ULL, 0xFFFFFFFF0000FFFFULL, 0xFFFFFFFFFFFF0000ULL, 0xFFFFFFFFFFFFFFFFULL
        };
        return Grid(
            bcast & kSubRowLut[(allRows >> 0u)  & 0xFu],
            bcast & kSubRowLut[(allRows >> 4u)  & 0xFu],
            bcast & kSubRowLut[(allRows >> 8u)  & 0xFu],
            bcast & kSubRowLut[(allRows >> 12u) & 0xFu]
        );
    }

    // Conservative Outer AABB projection into 16x16 grid (0 loops, 1 IMUL + 4 LUT loads)
    [[nodiscard]] [[gnu::always_inline]] static inline Grid from_aabb_outer(
        float x0, float y0, float x1, float y1, float W, float H
    ) noexcept {
        if (x1 <= x0 || y1 <= y0 || W <= 0.0f || H <= 0.0f ||
            x1 <= 0.0f || y1 <= 0.0f || x0 >= W || y0 >= H) {
            return Grid{};
        }
        const float invW = 16.0f / W;
        const float invH = 16.0f / H;
        const u32 c0 = static_cast<u32>(clamp_0_15(static_cast<i32>(x0 * invW)));
        const u32 c1 = static_cast<u32>(clamp_0_15(static_cast<i32>((x1 - 1e-3f) * invW)));
        const u32 r0 = static_cast<u32>(clamp_0_15(static_cast<i32>(y0 * invH)));
        const u32 r1 = static_cast<u32>(clamp_0_15(static_cast<i32>((y1 - 1e-3f) * invH)));
        if (c1 < c0 || r1 < r0) return Grid{};
        return from_tile_box(c0, r0, c1, r1);
    }

    // Strict Inner AABB coverage (0.5px pixel-center safety margin)
    [[nodiscard]] [[gnu::always_inline]] static inline Grid from_aabb_inner(
        float x0, float y0, float x1, float y1, float W, float H
    ) noexcept {
        const float ax0 = x0 + 0.5f, ay0 = y0 + 0.5f;
        const float ax1 = x1 - 0.5f, ay1 = y1 - 0.5f;
        if (ax1 <= ax0 || ay1 <= ay0 || W <= 0.0f || H <= 0.0f ||
            ax1 <= 0.0f || ay1 <= 0.0f || ax0 >= W || ay0 >= H) {
            return Grid{};
        }
        const float invW = 16.0f / W;
        const float invH = 16.0f / H;
        auto fast_ceil_pos = [](float v) noexcept -> i32 {
            const i32 fi = static_cast<i32>(v);
            return (static_cast<float>(fi) < v) ? (fi + 1) : fi;
        };
        const i32 ic0 = (x0 <= 0.0f) ? 0  : fast_ceil_pos(ax0 * invW);
        const i32 ic1 = (x1 >= W)    ? 15 : (static_cast<i32>(ax1 * invW) - 1);
        const i32 ir0 = (y0 <= 0.0f) ? 0  : fast_ceil_pos(ay0 * invH);
        const i32 ir1 = (y1 >= H)    ? 15 : (static_cast<i32>(ay1 * invH) - 1);
        if (ic0 > ic1 || ir0 > ir1 || ic1 < 0 || ir1 < 0 || ic0 > 15 || ir0 > 15) {
            return Grid{};
        }
        return from_tile_box(static_cast<u32>(ic0 < 0 ? 0 : ic0),
                             static_cast<u32>(ir0 < 0 ? 0 : ir0),
                             static_cast<u32>(ic1 > 15 ? 15 : ic1),
                             static_cast<u32>(ir1 > 15 ? 15 : ir1));
    }

    // Zero-loop SWAR Chebyshev 1-ring halo dilation across all 256 tiles!
    [[nodiscard]] [[gnu::always_inline]] inline Grid dilate() const noexcept {
        const u64 h0 = words_[0] | ((words_[0] & kNotCol0) >> 1u) | ((words_[0] & kNotCol15) << 1u);
        const u64 h1 = words_[1] | ((words_[1] & kNotCol0) >> 1u) | ((words_[1] & kNotCol15) << 1u);
        const u64 h2 = words_[2] | ((words_[2] & kNotCol0) >> 1u) | ((words_[2] & kNotCol15) << 1u);
        const u64 h3 = words_[3] | ((words_[3] & kNotCol0) >> 1u) | ((words_[3] & kNotCol15) << 1u);
        return Grid(
            h0 | (h0 << 16u) | (h0 >> 16u) | (h1 << 48u),
            h1 | (h1 << 16u) | (h1 >> 16u) | (h0 >> 48u) | (h2 << 48u),
            h2 | (h2 << 16u) | (h2 >> 16u) | (h1 >> 48u) | (h3 << 48u),
            h3 | (h3 << 16u) | (h3 >> 16u) | (h2 >> 48u)
        );
    }

    [[nodiscard]] inline Grid dilate_n(u32 radius) const noexcept {
        Grid res = *this;
        for (u32 i = 0u; i < radius && !res.is_full(); ++i) {
            res = res.dilate();
        }
        return res;
    }

    // Exact 2x2 downsample to coarse 8x8 Grid<8,8,bool> (zero shadow state!)
    [[nodiscard]] inline Grid<8u, 8u, bool> downsample_8x8() const noexcept {
        u64 out = 0ULL;
        for (u32 w = 0u; w < 4u; ++w) {
            const u64 word = words_[w];
            if (word == 0ULL) continue;
            // Combine row pairs (0|1) and (2|3) inside each 64-bit word
            const u32 p0 = static_cast<u32>((word | (word >> 16u)) & 0xFFFFu);
            const u32 p1 = static_cast<u32>(((word >> 32u) | (word >> 48u)) & 0xFFFFu);
            auto fold16to8 = [](u32 m) noexcept -> u64 {
                m = (m | (m >> 1u)) & 0x5555u;
                m = (m | (m >> 1u)) & 0x3333u;
                m = (m | (m >> 2u)) & 0x0F0Fu;
                return static_cast<u64>((m | (m >> 4u)) & 0xFFu);
            };
            out |= fold16to8(p0) << ((w * 2u) * 8u);
            out |= fold16to8(p1) << ((w * 2u + 1u) * 8u);
        }
        return Grid<8u, 8u, bool>(out);
    }

    [[gnu::always_inline]] inline bool bounding_tile_box(
        u32& outC0, u32& outR0, u32& outC1, u32& outR1
    ) const noexcept {
        const u64 foldedAll = words_[0] | words_[1] | words_[2] | words_[3];
        if (foldedAll == 0ULL) {
            outC0 = outR0 = outC1 = outR1 = 0u;
            return false;
        }
        const u64 f32 = foldedAll | (foldedAll >> 32u);
        const u32 colMask = static_cast<u32>((f32 | (f32 >> 16u)) & 0xFFFFu);
        outC0 = BitOps<u32>::lsb(colMask);
        outC1 = BitOps<u32>::msb(colMask);
        u32 rMin = 15u, rMax = 0u;
        for (u32 w = 0u; w < 4u; ++w) {
            const u64 v = words_[w];
            if (v == 0ULL) continue;
            const u32 lo = (w << 2u) + (BitOps<u64>::lsb(v) >> 4u);
            const u32 hi = (w << 2u) + (BitOps<u64>::msb(v) >> 4u);
            if (lo < rMin) rMin = lo;
            if (hi > rMax) rMax = hi;
        }
        outR0 = rMin;
        outR1 = rMax;
        return true;
    }

    // SWAR Carry-Ripple Horizontal Run Extraction + Vertical Span Merging:
    // Partitions ALL active 1-bits into minimal EXACT disjoint rectangles (c0, r0, c1, r1) inclusive.
    // Zero heap allocation, exact 100% tile coverage, 0% overlap (ideal for Instanced Dirty-Tile Quads!).
    template <typename Fn>
    inline u32 for_each_merged_rect(Fn&& fn) const noexcept {
        struct SpanRun { u8 c0, c1, r0; };
        SpanRun active[8];
        u32 activeN = 0u;
        u32 emitted = 0u;

        for (u32 r = 0u; r < 16u; ++r) {
            const u32 rowBits = static_cast<u32>((words_[r >> 2u] >> ((r & 3u) << 4u)) & 0xFFFFu);
            // Extract sorted horizontal runs via SWAR carry-ripple (at most 8 disjoint runs in 16 bits)
            u8 curC0[8], curC1[8];
            u32 curN = 0u;
            u32 b = rowBits;
            while (b != 0u) {
                const u32 startBit = BitOps<u32>::lsb(b);
                const u32 lsbBit   = b & (~b + 1u);
                const u32 nextB    = b & (b + lsbBit);
                const u32 runBits  = b ^ nextB;
                const u32 endBit   = BitOps<u32>::msb(runBits);
                curC0[curN] = static_cast<u8>(startBit);
                curC1[curN] = static_cast<u8>(endBit);
                ++curN;
                b = nextB;
            }
            // Two-pointer sorted merge: extend vertically matching (c0,c1) spans, emit ended spans
            SpanRun nextAct[8];
            u32 nextN = 0u;
            u32 ai = 0u, ci = 0u;
            while (ai < activeN && ci < curN) {
                const SpanRun& a = active[ai];
                if (a.c0 == curC0[ci] && a.c1 == curC1[ci]) {
                    nextAct[nextN++] = a;
                    ++ai; ++ci;
                } else if (a.c0 < curC0[ci] || (a.c0 == curC0[ci] && a.c1 < curC1[ci])) {
                    fn(static_cast<u32>(a.c0), static_cast<u32>(a.r0),
                       static_cast<u32>(a.c1), r - 1u);
                    ++emitted;
                    ++ai;
                } else {
                    nextAct[nextN++] = SpanRun{ curC0[ci], curC1[ci], static_cast<u8>(r) };
                    ++ci;
                }
            }
            while (ai < activeN) {
                const SpanRun& a = active[ai++];
                fn(static_cast<u32>(a.c0), static_cast<u32>(a.r0),
                   static_cast<u32>(a.c1), r - 1u);
                ++emitted;
            }
            while (ci < curN) {
                nextAct[nextN++] = SpanRun{ curC0[ci], curC1[ci], static_cast<u8>(r) };
                ++ci;
            }
            activeN = nextN;
            for (u32 k = 0u; k < nextN; ++k) active[k] = nextAct[k];
        }
        for (u32 ai = 0u; ai < activeN; ++ai) {
            const SpanRun& a = active[ai];
            fn(static_cast<u32>(a.c0), static_cast<u32>(a.r0),
               static_cast<u32>(a.c1), 15u);
            ++emitted;
        }
        return emitted;
    }
};
static_assert(sizeof(Grid<16u, 16u, bool>) == 32u && alignof(Grid<16u, 16u, bool>) == 16u,
              "Grid<16,16,bool> must be exactly 32 bytes (1/2 L1 cacheline, 2x v128_t)");

// ============================================================================
// SPECIALIZATION 3: Grid<128, 64, bool> (1,088 BYTES = 8,192-BIT SIMD128 HI-Z)
// Replaces standalone SpatialOcclusionGrid (1:1 GPU 16x16 Hi-Z tile parity @ 1080p!)
// ============================================================================
template <>
struct alignas(64) Grid<128u, 64u, bool> {
    static constexpr u32 kCols = 128u;
    static constexpr u32 kRows = 64u;

    struct alignas(16) Row128 {
        u64 lo = 0ULL;
        u64 hi = 0ULL;
    };
    static_assert(sizeof(Row128) == 16u && alignof(Row128) == 16u);

    MultiArray<Row128, kRows> rows_{};
    u64   nonFullRows_ = ~0ULL;
    u64   anyOccRows_  = 0ULL;
    float width_       = 1920.0f;
    float height_      = 1080.0f;
    float invCellW_    = 128.0f / 1920.0f;
    float invCellH_    = 64.0f / 1080.0f;

    inline void reset(float w, float h) noexcept {
        std::memset(rows_.data(), 0, sizeof(rows_));
        nonFullRows_ = ~0ULL;
        anyOccRows_  = 0ULL;
        width_       = (w > 1.0f) ? w : 1.0f;
        height_      = (h > 1.0f) ? h : 1.0f;
        invCellW_    = static_cast<float>(kCols) / width_;
        invCellH_    = static_cast<float>(kRows) / height_;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_any_occluder() const noexcept {
        return anyOccRows_ != 0ULL;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_all_occluded() const noexcept {
        return nonFullRows_ == 0ULL;
    }

    [[gnu::always_inline]] static inline void make_col_mask_128(
        u32 c0, u32 c1, u64& outLo, u64& outHi
    ) noexcept {
        if (c0 < 64u) {
            const u32 loEnd = (c1 < 63u) ? c1 : 63u;
            outLo = (~0ULL >> (63u - (loEnd - c0))) << c0;
        } else {
            outLo = 0ULL;
        }
        if (c1 >= 64u) {
            const u32 hiStart = (c0 > 64u) ? (c0 - 64u) : 0u;
            const u32 hiEnd   = c1 - 64u;
            outHi = (~0ULL >> (63u - (hiEnd - hiStart))) << hiStart;
        } else {
            outHi = 0ULL;
        }
    }

    // Conservative Outer Visibility Test: returns false ONLY if 100% of touched cells are occluded.
    [[nodiscard]] [[gnu::always_inline]] inline bool is_any_visible(
        float x0, float y0, float x1, float y1
    ) const noexcept {
        if (x1 <= 0.0f || y1 <= 0.0f || x0 >= width_ || y0 >= height_ || x1 <= x0 || y1 <= y0) {
            return false;
        }
        if (nonFullRows_ == 0ULL) return false;
        const i32 r0 = (y0 <= 0.0f) ? 0 : min<i32>(63, static_cast<i32>(y0 * invCellH_));
        const i32 r1 = (y1 >= height_) ? 63 : max<i32>(r0, min<i32>(63, static_cast<i32>((y1 - 1e-4f) * invCellH_)));
        const u64 rowSpanMask = (~0ULL >> (63u - static_cast<u32>(r1 - r0))) << static_cast<u32>(r0);
        if ((rowSpanMask & anyOccRows_) != rowSpanMask) return true;
        if ((rowSpanMask & nonFullRows_) == 0ULL) return false;

        const u32 c0 = static_cast<u32>((x0 <= 0.0f) ? 0 : min<i32>(127, static_cast<i32>(x0 * invCellW_)));
        const u32 c1 = static_cast<u32>((x1 >= width_) ? 127 : max<i32>(static_cast<i32>(c0), min<i32>(127, static_cast<i32>((x1 - 1e-4f) * invCellW_))));
        u64 colLo = 0ULL, colHi = 0ULL;
        make_col_mask_128(c0, c1, colLo, colHi);

#if defined(__wasm_simd128__)
        const v128_t vCol = wasm_i64x2_make(static_cast<i64>(colLo), static_cast<i64>(colHi));
        for (i32 r = r0; r <= r1; ++r) {
            const v128_t vRow = wasm_v128_load(&rows_[static_cast<usize>(r)]);
            if (wasm_v128_any_true(wasm_v128_andnot(vCol, vRow))) return true;
        }
#else
        for (i32 r = r0; r <= r1; ++r) {
            const Row128& row = rows_[static_cast<usize>(r)];
            if (((colLo & ~row.lo) | (colHi & ~row.hi)) != 0ULL) return true;
        }
#endif
        return false;
    }

    // Conservative Inner Opaque Coverage: marks ONLY cells 100% strictly inside [x0+0.5, x1-0.5] x [y0+0.5, y1-0.5].
    [[gnu::always_inline]] inline void cover_inner(
        float x0, float y0, float x1, float y1
    ) noexcept {
        const float ax0 = x0 + 0.5f;
        const float ay0 = y0 + 0.5f;
        const float ax1 = x1 - 0.5f;
        const float ay1 = y1 - 0.5f;
        if (ax1 <= ax0 || ay1 <= ay0 || ax1 <= 0.0f || ay1 <= 0.0f || ax0 >= width_ || ay0 >= height_) {
            return;
        }
        auto fast_ceil_pos = [](float v) noexcept -> i32 {
            const i32 fi = static_cast<i32>(v);
            return (static_cast<float>(fi) < v) ? (fi + 1) : fi;
        };
        const i32 ic0 = (x0 <= 0.0f) ? 0 : fast_ceil_pos(ax0 * invCellW_);
        const i32 ic1 = (x1 >= width_) ? 127 : (static_cast<i32>(ax1 * invCellW_) - 1);
        if (ic0 > ic1 || ic1 < 0 || ic0 > 127) return;
        const i32 ir0 = (y0 <= 0.0f) ? 0 : fast_ceil_pos(ay0 * invCellH_);
        const i32 ir1 = (y1 >= height_) ? 63 : (static_cast<i32>(ay1 * invCellH_) - 1);
        if (ir0 > ir1 || ir1 < 0 || ir0 > 63) return;

        const u32 c0 = static_cast<u32>(ic0 < 0 ? 0 : ic0);
        const u32 c1 = static_cast<u32>(ic1 > 127 ? 127 : ic1);
        const u32 r0 = static_cast<u32>(ir0 < 0 ? 0 : ir0);
        const u32 r1 = static_cast<u32>(ir1 > 63 ? 63 : ir1);

        u64 colLo = 0ULL, colHi = 0ULL;
        make_col_mask_128(c0, c1, colLo, colHi);
        anyOccRows_ |= (~0ULL >> (63u - (r1 - r0))) << r0;

#if defined(__wasm_simd128__)
        const v128_t vCol  = wasm_i64x2_make(static_cast<i64>(colLo), static_cast<i64>(colHi));
        const v128_t vFull = wasm_i64x2_splat(-1LL);
        for (u32 r = r0; r <= r1; ++r) {
            const v128_t vNext = wasm_v128_or(wasm_v128_load(&rows_[r]), vCol);
            wasm_v128_store(&rows_[r], vNext);
            if (wasm_i64x2_all_true(wasm_i64x2_eq(vNext, vFull))) {
                nonFullRows_ &= ~(1ULL << r);
            }
        }
#else
        for (u32 r = r0; r <= r1; ++r) {
            Row128& row = rows_[r];
            const u64 nLo = row.lo | colLo;
            const u64 nHi = row.hi | colHi;
            row.lo = nLo;
            row.hi = nHi;
            if ((nLo & nHi) == ~0ULL) {
                nonFullRows_ &= ~(1ULL << r);
            }
        }
#endif
    }
};
static_assert(sizeof(Grid<128u, 64u, bool>) == 1088u && alignof(Grid<128u, 64u, bool>) == 64u,
              "Grid<128,64,bool> must be 64B cacheline-aligned (17 cachelines)");

} // namespace geom

namespace detail {
consteval u32 spatial_cols(u32 a, u32 b) noexcept {
    if (b != 0u) return a;
    if (a == 8192u) return 128u;
    u32 r = 1u;
    while ((r + 1u) * (r + 1u) <= a) ++r;
    return (r * r == a) ? r : a;
}
consteval u32 spatial_rows(u32 a, u32 b) noexcept {
    if (b != 0u) return b;
    if (a == 8192u) return 64u;
    const u32 c = spatial_cols(a, 0u);
    return (c > 0u) ? (a / c) : 1u;
}
} // namespace detail

// Unified Spatial<Cells> & Spatial<Cols, Rows, CellT> Alias (Zero separate Bitboard/Spatial<64> structs!)
template <u32 Dim0, u32 Dim1 = 0u, typename CellT = bool>
using Spatial = geom::Grid<
    detail::spatial_cols(Dim0, Dim1),
    detail::spatial_rows(Dim0, Dim1),
    CellT
>;

using Bitboard             = Spatial<64>;
using SpatialHiZ           = Spatial<8192>;
using SpatialCoverage      = Bitboard::SpatialCoverage;
using SpatialOcclusionGrid = Spatial<8192>;

static_assert(std::is_same_v<Bitboard, Spatial<8, 8>>, "Spatial<64> and Spatial<8,8> must resolve to the exact same type");
static_assert(std::is_same_v<Spatial<256>, Spatial<16, 16>>, "Spatial<256> and Spatial<16,16> must resolve to the exact same type");
static_assert(std::is_same_v<Spatial<8192>, Spatial<128, 64>>, "Spatial<8192> and Spatial<128,64> must resolve to the exact same type");
static_assert(sizeof(Bitboard) == 8 && std::is_trivially_copyable_v<Bitboard>, "Bitboard = Spatial<64> must be 8 bytes POD");

inline u32 pop_lsb(Bitboard& b) noexcept { return b.pop_lsb(); }

template <typename MaskT = Bitboard> using ByModeMask          = MultiArray<MaskT, TRACK_MODE_NB>;
using ByModeBB                                                 = ByModeMask<Bitboard>;
template <typename MaskT = Bitboard> using ByTypeMask          = MultiArray<MaskT, MEDIA_TYPE_NB>;
using ByTypeBB                                                 = ByTypeMask<Bitboard>;
template <typename MaskT = Bitboard> using ByTierMask          = MultiArray<MaskT, MEDIA_TIER_NB>;
using ByTierBB                                                 = ByTierMask<Bitboard>;
template <typename MaskT = Bitboard> using ByDynamicNatureMask = MultiArray<MaskT, DYNAMIC_NATURE_NB>;
using ByDynamicNatureBB                                        = ByDynamicNatureMask<Bitboard>;
template <typename MaskT = Bitboard> using ByDynamicAxisMask   = MultiArray<MaskT, DYNAMIC_AXIS_NB>;
using ByDynamicAxisBB                                          = ByDynamicAxisMask<Bitboard>;
using LayerTilesBB                                             = MultiArray<Bitboard, MAX_TIMELINE_SLOTS>;
template <usize Slots, typename SpatialT> struct FrameDirty;

// ============================================================================
// TILE Z-BARRIER OCCLUSION ENGINE: TileZBarrier<Cols, Rows, MaxLayers>
// ----------------------------------------------------------------------------
// Reuses existing Spatial<Cols, Rows, bool> + RadixMask<MaxLayers> (= Arena<void, MaxLayers>)
// + Spatial<Cols, Rows, Cell> (lazy-allocated -> 0 bytes RAM on normal projects!).
//
// Exact Mathematical Invariant (0 HiddenSlice aliasing, 0 O(N) hidden-layer scan!):
//   For every layer z in [0, MaxLayers) (z = 0 is TOPMOST, z = N-1 is BOTTOMMOST):
//     visRefCount[z] == |{ t in [0, Cols*Rows) : z in touched[t] && z <= cachedZStop[t] }|
//     globalVisible[z] == (visRefCount[z] > 0)
//   where cachedZStop[t] = fullCover[t].first_active() (hardware ctzll in 2..3 ops!).
// ============================================================================
template <u32 Cols, u32 Rows, u32 MaxLayers>
    requires requires(const Spatial<Cols, Rows, bool>& m, u32 idx) {
        { m.empty() }              -> std::convertible_to<bool>;
        { m.test_tile_idx(idx) }   -> std::convertible_to<bool>;
        { m ^ m }                  -> std::same_as<Spatial<Cols, Rows, bool>>;
        { m & ~m }                 -> std::same_as<Spatial<Cols, Rows, bool>>;
    }
class alignas(64) TileZBarrier {
public:
    static constexpr u32 kCols      = Cols;
    static constexpr u32 kRows      = Rows;
    static constexpr u32 kNumTiles  = Cols * Rows;
    static constexpr u32 kMaxLayers = MaxLayers;

    using TileMask  = Spatial<Cols, Rows, bool>;
    using LayerBits = RadixMask<MaxLayers>;

    struct alignas(64) Cell {
        LayerBits touched;
        LayerBits fullCover;
        u32       cachedZStop = MaxLayers;

        inline void clear() noexcept {
            touched.clear();
            fullCover.clear();
            cachedZStop = MaxLayers;
        }
    };

private:
    struct alignas(64) LazyState {
        LayerBits  globalVisible;
        MultiArray<TileMask, MaxLayers> layerOuter{};
        MultiArray<TileMask, MaxLayers> layerInner{};
        MultiArray<u16,      MaxLayers> visRefCount{};
        u32 activeCount = 0u;

        inline void reset_layers(u32 count) noexcept {
            const u32 clearN = (count > activeCount) ? count : activeCount;
            if (clearN > 0u) {
                std::memset(layerOuter.data(),  0, static_cast<usize>(clearN) * sizeof(TileMask));
                std::memset(layerInner.data(),  0, static_cast<usize>(clearN) * sizeof(TileMask));
                std::memset(visRefCount.data(), 0, static_cast<usize>(clearN) * sizeof(u16));
            }
            globalVisible.clear();
            activeCount = count;
        }
    };

    Spatial<Cols, Rows, Cell> grid_{};
    AlignedPtr<LazyState>     state_{};
    float width_  = 1920.0f;
    float height_ = 1080.0f;

public:
    [[nodiscard]] inline bool is_allocated() const noexcept { return state_ != nullptr; }

    inline void reset(float w, float h, u32 layerCount) noexcept {
        assert(layerCount <= MaxLayers);
        width_  = (w > 1.0f) ? w : 1.0f;
        height_ = (h > 1.0f) ? h : 1.0f;
        if (!state_) [[unlikely]] {
            state_ = make_unique_aligned<LazyState>();
        }
        grid_.init(width_, height_);
        state_->reset_layers(layerCount);
    }

    // Incremental O(diffTiles) Style/Transform update with zero HiddenSlice aliasing!
    // Returns true if any tile boundary or fullCover barrier changed; false on 0-ns sub-tile motion.
    [[gnu::always_inline]] inline bool update_layer(
        u32 zRank, const TileMask& newOuter, const TileMask& newInner
    ) noexcept {
        assert(state_ != nullptr && zRank < MaxLayers);
        const TileMask effInner  = newInner & newOuter;
        const TileMask oldOuter  = state_->layerOuter[zRank];
        const TileMask oldInner  = state_->layerInner[zRank];
        const TileMask diffOuter = oldOuter ^ newOuter;
        const TileMask diffInner = oldInner ^ effInner;
        if ((diffOuter | diffInner).empty()) return false;

        state_->layerOuter[zRank] = newOuter;
        state_->layerInner[zRank] = effInner;
        if (zRank >= state_->activeCount) state_->activeCount = zRank + 1u;

        // Step A: Remove from exited tiles while cachedZStop still holds oldStop
        const TileMask removedOuter = oldOuter & ~newOuter;
        removedOuter.for_each_cell([&](u32 tid) noexcept {
            Cell& c = grid_.cell_at(tid);
            c.touched.erase(zRank);
            if (zRank <= c.cachedZStop) {
                assert(state_->visRefCount[zRank] > 0u);
                if (--state_->visRefCount[zRank] == 0u) state_->globalVisible.erase(zRank);
            }
        });

        // Step B: Update fullCover barriers & propagate exact delta over (min, max]
        diffInner.for_each_cell([&](u32 tid) noexcept {
            Cell& c = grid_.cell_at(tid);
            const u32 oldStop = c.cachedZStop;
            if (effInner.test_tile_idx(tid)) {
                c.fullCover.set(zRank);
                grid_.mark_active_cell(tid);
            } else {
                c.fullCover.erase(zRank);
            }
            const u32 newStop = c.fullCover.first_active();
            c.cachedZStop = newStop;
            if (newStop < oldStop) {
                const u32 hi = (oldStop < MaxLayers) ? oldStop : (MaxLayers - 1u);
                c.touched.for_each_active_range(newStop + 1u, hi, [&](u32 u) noexcept {
                    assert(state_->visRefCount[u] > 0u);
                    if (--state_->visRefCount[u] == 0u) state_->globalVisible.erase(u);
                });
            } else if (newStop > oldStop) {
                const u32 hi = (newStop < MaxLayers) ? newStop : (MaxLayers - 1u);
                c.touched.for_each_active_range(oldStop + 1u, hi, [&](u32 u) noexcept {
                    if (state_->visRefCount[u]++ == 0u) state_->globalVisible.set(u);
                });
            }
        });

        // Step C: Add to entered tiles using updated cachedZStop
        const TileMask addedOuter = newOuter & ~oldOuter;
        addedOuter.for_each_cell([&](u32 tid) noexcept {
            Cell& c = grid_.cell_at(tid);
            c.touched.set(zRank);
            grid_.mark_active_cell(tid);
            if (zRank <= c.cachedZStop) {
                if (state_->visRefCount[zRank]++ == 0u) state_->globalVisible.set(zRank);
            }
        });
        return true;
    }

    // Convenience AABB projection wrapper (delegates 100% to TileMask::from_aabb_outer/inner!)
    [[gnu::always_inline]] inline bool update_layer_aabb(
        u32 zRank,
        float ox0, float oy0, float ox1, float oy1,
        bool isOpaque, float ix0, float iy0, float ix1, float iy1
    ) noexcept {
        const TileMask outerM = TileMask::from_aabb_outer(ox0, oy0, ox1, oy1, width_, height_);
        const TileMask innerM = isOpaque
            ? TileMask::from_aabb_inner(ix0, iy0, ix1, iy1, width_, height_)
            : TileMask{};
        return update_layer(zRank, outerM, innerM);
    }

    [[nodiscard]] [[gnu::always_inline]] inline const LayerBits& visible_layers() const noexcept {
        assert(state_ != nullptr);
        return state_->globalVisible;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_layer_visible(u32 zRank) const noexcept {
        assert(state_ != nullptr && zRank < MaxLayers);
        return state_->visRefCount[zRank] > 0u;
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 z_stop_at(u32 tx, u32 ty) const noexcept {
        assert(tx < Cols && ty < Rows && grid_.is_allocated());
        return grid_.cell_at(ty * Cols + tx).cachedZStop;
    }

    [[nodiscard]] [[gnu::always_inline]] inline u16 visible_tile_count(u32 zRank) const noexcept {
        assert(state_ != nullptr && zRank < MaxLayers);
        return state_->visRefCount[zRank];
    }
};

using TileZBarrier16k = TileZBarrier<16u, 16u, 16384u>;

} // namespace stockcut
