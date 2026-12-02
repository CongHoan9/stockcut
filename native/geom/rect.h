// ============================================================================
// CoreEngine - Canonical SIMD/Cacheline-Aligned Rect & Dirty Rect Coalescer
// ----------------------------------------------------------------------------
// [KỸ THUẬT STOCKFISH & NATRON HỢP NHẤT]:
// 1. Rect<T>: Cấu trúc hình chữ nhật chuẩn duy nhất cho toàn bộ Engine
//    - Rect<float>  (16 bytes, alignas(16)) = CanonicalAABB = NatronRect (SIMD 128-bit)
//    - Rect<double> (32 bytes, alignas(32)) = DirtyRect độ chính xác kép
// 2. Đại số không rẽ nhánh (Algebraic Zeroing & FMA Union) cho giao/hợp RoI.
// ============================================================================
#pragma once
#include "types.h"
#include "ds.h"
#include "spatial.h"
#include <cmath>

namespace stockcut {

constexpr usize MAX_DIRTY_RECTS_CAP = 256;
constexpr usize MAX_COALESCED_RECTS = 8;

template <typename T = double>
struct alignas(sizeof(T) * 4) Rect {
    T x0 = T(0);
    T y0 = T(0);
    T x1 = T(0);
    T y1 = T(0);

    [[nodiscard]] static constexpr Rect identity() noexcept {
        return Rect{ T(0), T(0), T(0), T(0) };
    }

    [[nodiscard]] inline constexpr bool is_identity() const noexcept {
        return isEmpty();
    }

    [[nodiscard]] inline T width() const noexcept { return x1 - x0; }
    [[nodiscard]] inline T height() const noexcept { return y1 - y0; }
    [[nodiscard]] inline bool isValid() const noexcept { return (x1 > x0) & (y1 > y0); }
    [[nodiscard]] inline bool isEmpty() const noexcept { return (x0 >= x1) | (y0 >= y1); }
    [[nodiscard]] inline T area() const noexcept {
        return width() * height() * static_cast<T>(isValid());
    }

    [[nodiscard]] inline Rect union_with(const Rect& o) const noexcept {
        if (isEmpty()) return o;
        if (o.isEmpty()) return *this;
        return Rect{
            (x0 < o.x0) ? x0 : o.x0,
            (y0 < o.y0) ? y0 : o.y0,
            (x1 > o.x1) ? x1 : o.x1,
            (y1 > o.y1) ? y1 : o.y1
        };
    }

    inline void uniteWith(const Rect& o) noexcept {
        *this = union_with(o);
    }

    [[nodiscard]] inline bool intersects(const Rect& o) const noexcept {
        return (x0 < o.x1) & (o.x0 < x1) & (y0 < o.y1) & (o.y0 < y1);
    }

    // Giao cắt đại số không rẽ nhánh (Natron Algebraic Zeroing)
    inline void intersectWith(const Rect& o) noexcept {
        x0 = (x0 > o.x0) ? x0 : o.x0;
        y0 = (y0 > o.y0) ? y0 : o.y0;
        x1 = (x1 < o.x1) ? x1 : o.x1;
        y1 = (y1 < o.y1) ? y1 : o.y1;
        const T validMask = static_cast<T>((x1 > x0) & (y1 > y0));
        x0 *= validMask;
        y0 *= validMask;
        x1 *= validMask;
        y1 *= validMask;
    }

    // Hợp nhất đại số bỏ qua rect rỗng (Natron FMA Algebraic Weights)
    inline void unionWith(const Rect& o) noexcept {
        const T oValid  = static_cast<T>(!o.isEmpty());
        const T tValid  = static_cast<T>(!isEmpty());
        const T wMinMax = tValid * oValid;
        const T wO      = oValid * (T(1) - tValid);
        const T wT      = T(1) - oValid;
        const T bx0     = (x0 < o.x0) ? x0 : o.x0;
        const T by0     = (y0 < o.y0) ? y0 : o.y0;
        const T bx1     = (x1 > o.x1) ? x1 : o.x1;
        const T by1     = (y1 > o.y1) ? y1 : o.y1;
        x0 = bx0 * wMinMax + o.x0 * wO + x0 * wT;
        y0 = by0 * wMinMax + o.y0 * wO + y0 * wT;
        x1 = bx1 * wMinMax + o.x1 * wO + x1 * wT;
        y1 = by1 * wMinMax + o.y1 * wO + y1 * wT;
    }
};

static_assert(sizeof(Rect<float>) == 16, "Rect<float> must be 16 bytes");
static_assert(sizeof(Rect<double>) == 32, "Rect<double> must be 32 bytes");

template <>
struct MonoidTraits<Rect<float>> {
    static constexpr usize GroupCapacity = 32;
    static constexpr usize MaxNodes      = 32;
    static constexpr usize MaxChildren   = 128;
};

template <>
struct MonoidTraits<Rect<double>> {
    static constexpr usize GroupCapacity = 32;
    static constexpr usize MaxNodes      = 32;
    static constexpr usize MaxChildren   = 128;
};

using BoundsGroup       = Group<Rect<float>>;
using DirtyRectGroup    = Group<Rect<double>>;
using BoundsPipeline    = Pipelines<Rect<float>>;
using DirtyRectPipeline = Pipelines<Rect<double>>;
using BoundsSequence    = MonoidSeq<Rect<float>>;
using DirtyRectSequence = MonoidSeq<Rect<double>>;

Rect<double>* dirty_get_buf();
double*       dirty_get_area_ptr();
usize         dirty_coalesce(usize count, double W, double H);

// ============================================================================
// ADAPTIVE L2-CACHE CHUNK GRID & 64-BYTE SLAB HEADER (4K/8K ZERO CACHE MISS)
// ----------------------------------------------------------------------------
// - Automatically partitions ANY resolution (720p..8K, portrait/ultrawide) into
//   L2/Tile-SRAM-resident chunks with Halo Ring (Zero Seam via Global UV).
// - SlabHeader (64B) is ABI-identical between C++ WASM and JS Transferable
//   ChunkSlabPool (Bypass Tier A SAB, Tier B Zero-SAB Transferable, Tier C 1T).
// ============================================================================
constexpr u32 CHUNK_GPU_L2_BUDGET_BYTES = limits::Spatial::CHUNK_GPU_L2_BYTES;
constexpr u32 CHUNK_CPU_L2_BUDGET_BYTES = limits::Spatial::CHUNK_CPU_L2_BYTES;

constexpr u32 SLAB_FLAG_READY       = 1u << 0;
constexpr u32 SLAB_FLAG_STATIC_SKIP = 1u << 1;
constexpr u32 SLAB_FLAG_GPU_BITMAP  = 1u << 2;

struct alignas(32) TileChunk {
    u16 x0      = 0u; // Core dst X on full target
    u16 y0      = 0u; // Core dst Y on full target
    u16 w       = 0u; // Core width
    u16 h       = 0u; // Core height
    u16 haloX0  = 0u; // Clamped Halo origin X
    u16 haloY0  = 0u; // Clamped Halo origin Y
    u16 haloW   = 0u; // Clamped Halo width
    u16 haloH   = 0u; // Clamped Halo height
    u64 tileMask64 = 0ULL; // Exact 8x8 macro-tile bitmask covered by Halo rect
    Key zobristKey = 0ULL; // Cached chunk content hash for O(1) skip
};
static_assert(sizeof(TileChunk) == 32, "TileChunk must be exactly 32 bytes (1/2 L1 Cacheline)");

struct alignas(64) SlabHeader {
    u32 frameSeq     = 0u;    // 0..3
    u16 chunkId      = 0u;    // 4..5
    u16 coreW        = 0u;    // 6..7
    u16 coreH        = 0u;    // 8..9
    u16 dstX         = 0u;    // 10..11
    u16 dstY         = 0u;    // 12..13
    u16 haloL        = 0u;    // 14..15
    u16 haloT        = 0u;    // 16..17
    u16 haloW        = 0u;    // 18..19
    u16 haloH        = 0u;    // 20..21
    u16 fullW        = 0u;    // 22..23
    u16 fullH        = 0u;    // 24..25
    u32 strideBytes  = 0u;    // 28..31
    u32 payloadBytes = 0u;    // 32..35
    u32 flags        = 0u;    // 36..39
    Key zobristKey   = 0ULL;  // 40..47
};
static_assert(sizeof(SlabHeader) == 64 &&
              offsetof(SlabHeader, strideBytes) == 28 &&
              offsetof(SlabHeader, zobristKey) == 40,
              "SlabHeader must be 64-byte aligned with exact ABI offsets (zero fake fields)");

template <usize MaxChunks = 256u>
struct alignas(64) ChunkGrid {
    static constexpr usize kBlocks = (MaxChunks + 63u) / 64u;

    MultiArray<TileChunk, MaxChunks> chunks;
    Mask<u64[], kBlocks>         dirtyMask;
    u32 fullW       = 0u;
    u32 fullH       = 0u;
    u32 cols        = 0u;
    u32 rows        = 0u;
    u32 chunkCount  = 0u;
    u32 maxHaloW    = 0u;
    u32 maxHaloH    = 0u;
    u16 haloPx      = 0u;
    u16 dirtyChunkCount = 0u;

    static constexpr u32 isqrt_u32(u32 n) noexcept {
        u32 x = n;
        u32 r = 0u;
        u32 b = 1u << 30;
        while (b > x) b >>= 2;
        while (b != 0u) {
            if (x >= r + b) { x -= r + b; r = (r >> 1) + b; }
            else            { r >>= 1; }
            b >>= 2;
        }
        return r;
    }

    // Zero-loop O(1) 1-IMUL 8x8 macro-tile bitboard broadcast delegated to unified Spatial<8,8,bool>
    static constexpr u64 rect_to_tiles64(u32 x0, u32 y0, u32 x1, u32 y1, u32 W, u32 H) noexcept {
        return SpatialBit64::from_pixel_rect_u32(x0, y0, x1, y1, W, H).value;
    }

    // Auto-compute balanced cache-fitting chunk grid for ANY resolution & cache budget
    inline void compute(
        u32 W,
        u32 H,
        u16 inHaloPx,
        u32 cacheBudgetBytes = CHUNK_GPU_L2_BUDGET_BYTES,
        u32 pingPongCount = 2u,
        u32 bpp = 4u,
        u32 maxCoreSide = 512u
    ) noexcept {
        if (W == 0u || H == 0u) {
            chunkCount = 0u;
            dirtyChunkCount = 0u;
            dirtyMask.clear();
            return;
        }
        const u32 denom = (pingPongCount > 0u ? pingPongCount : 1u) * (bpp > 0u ? bpp : 4u);
        const u32 maxPixels = (cacheBudgetBytes > denom) ? (cacheBudgetBytes / denom) : 4096u;
        const u32 rawSide = isqrt_u32(maxPixels);
        const u32 halo2 = static_cast<u32>(inHaloPx) * 2u;
        const u32 sideCap = (maxCoreSide >= 64u) ? maxCoreSide : 512u;
        u32 coreSide = (rawSide > halo2 + 64u) ? (rawSide - halo2) : 64u;
        coreSide = (coreSide > sideCap) ? sideCap : (coreSide < 64u ? 64u : coreSide);
        coreSide &= ~15u; // 16-pixel aligned for SIMD128 & GPU warp

        u32 nx = (W + coreSide - 1u) / coreSide;
        u32 ny = (H + coreSide - 1u) / coreSide;
        if (nx == 0u) nx = 1u;
        if (ny == 0u) ny = 1u;
        while (nx * ny > MaxChunks) {
            if (nx >= ny && nx > 1u) --nx;
            else if (ny > 1u) --ny;
            else break;
        }

        const u32 stepW = (((W + nx - 1u) / nx) + 15u) & ~15u;
        const u32 stepH = (((H + ny - 1u) / ny) + 15u) & ~15u;

        fullW = W;
        fullH = H;
        cols = nx;
        rows = ny;
        haloPx = inHaloPx;
        chunkCount = 0u;
        maxHaloW = 0u;
        maxHaloH = 0u;
        dirtyMask.clear();

        for (u32 cy = 0u; cy < ny; ++cy) {
            const u32 y0 = cy * stepH;
            if (y0 >= H) break;
            const u32 ch = (y0 + stepH <= H) ? stepH : (H - y0);
            for (u32 cx = 0u; cx < nx; ++cx) {
                const u32 x0 = cx * stepW;
                if (x0 >= W) break;
                const u32 cw = (x0 + stepW <= W) ? stepW : (W - x0);

                const u32 hx0 = (x0 > inHaloPx) ? (x0 - inHaloPx) : 0u;
                const u32 hy0 = (y0 > inHaloPx) ? (y0 - inHaloPx) : 0u;
                const u32 hx1 = (x0 + cw + inHaloPx <= W) ? (x0 + cw + inHaloPx) : W;
                const u32 hy1 = (y0 + ch + inHaloPx <= H) ? (y0 + ch + inHaloPx) : H;
                const u32 hw  = hx1 - hx0;
                const u32 hh  = hy1 - hy0;

                TileChunk& c = chunks[chunkCount];
                c.x0 = static_cast<u16>(x0);
                c.y0 = static_cast<u16>(y0);
                c.w  = static_cast<u16>(cw);
                c.h  = static_cast<u16>(ch);
                c.haloX0 = static_cast<u16>(hx0);
                c.haloY0 = static_cast<u16>(hy0);
                c.haloW  = static_cast<u16>(hw);
                c.haloH  = static_cast<u16>(hh);
                c.tileMask64 = rect_to_tiles64(hx0, hy0, hx1, hy1, W, H);
                c.zobristKey = 0ULL;
                if (hw > maxHaloW) maxHaloW = hw;
                if (hh > maxHaloH) maxHaloH = hh;
                dirtyMask.set_bit(chunkCount);
                ++chunkCount;
            }
        }
        dirtyChunkCount = static_cast<u16>(chunkCount);
    }

    // Wire TileMmu dirty 8x8 tile mask -> exact dirty chunk bitmask (O(N) branchless)
    inline u32 mark_dirty_from_tiles64(u64 dirtyTiles64) noexcept {
        dirtyMask.clear();
        u32 count = 0u;
        for (u32 i = 0u; i < chunkCount; ++i) {
            const bool dirty = (chunks[i].tileMask64 & dirtyTiles64) != 0ULL;
            dirtyMask.set_bit(i, dirty);
            count += static_cast<u32>(dirty);
        }
        dirtyChunkCount = static_cast<u16>(count);
        return count;
    }

    // Fill 64-byte ABI SlabHeader for chunk i (zero allocation)
    inline void fill_slab_header(u32 chunkIdx, u32 frameSeq, SlabHeader& out) const noexcept {
        const TileChunk& c = chunks[chunkIdx];
        out.frameSeq     = frameSeq;
        out.chunkId      = static_cast<u16>(chunkIdx);
        out.coreW        = c.w;
        out.coreH        = c.h;
        out.dstX         = c.x0;
        out.dstY         = c.y0;
        out.haloL        = static_cast<u16>(c.x0 - c.haloX0);
        out.haloT        = static_cast<u16>(c.y0 - c.haloY0);
        out.haloW        = c.haloW;
        out.haloH        = c.haloH;
        out.fullW        = static_cast<u16>(fullW);
        out.fullH        = static_cast<u16>(fullH);
        out.strideBytes  = static_cast<u32>(c.w) * 4u;
        out.payloadBytes = out.strideBytes * static_cast<u32>(c.h);
        out.zobristKey   = c.zobristKey;
        out.flags        = dirtyMask.test_bit(chunkIdx) ? 0u : SLAB_FLAG_STATIC_SKIP;
    }

    [[nodiscard]] inline u32 working_set_bytes(u32 pingPongCount = 2u, u32 bpp = 4u) const noexcept {
        return maxHaloW * maxHaloH * pingPongCount * bpp;
    }
};

constexpr float MIN_RENDER_SCALE = 0.05f;
constexpr float MAX_RENDER_SCALE = 4.0f;

struct RenderScale {
    float x;
    float y;
    constexpr RenderScale() : x(1.0f), y(1.0f) {}
    constexpr RenderScale(float sx, float sy) : x(sx), y(sy) {}
    static constexpr RenderScale fromMipmapLevel(u32 level) {
        const float factor = 1.0f / static_cast<float>(1u << level);
        return RenderScale(factor, factor);
    }
    constexpr bool isIdentity() const {
        return (x >= 1.0f - IDENTITY_EPSILON && x <= 1.0f + IDENTITY_EPSILON) &&
               (y >= 1.0f - IDENTITY_EPSILON && y <= 1.0f + IDENTITY_EPSILON);
    }
    inline void canonicalToRender(float inX, float inY, float& outX, float& outY) const {
        outX = inX * x;
        outY = inY * y;
    }
    inline void renderToCanonical(float inX, float inY, float& outX, float& outY) const {
        outX = inX / x;
        outY = inY / y;
    }
    inline Rect<double> scaleRect(const Rect<double>& r) const {
        return Rect<double>{ r.x0 * x, r.y0 * y, r.x1 * x, r.y1 * y };
    }
};

// ============================================================================
// Pixel-Space 2D Affine Monoid (24 bytes, compatible with MonoidComposer<Affine2D>)
//   [ a  c  tx ]   [ x ]   [ a*x + c*y + tx ]
//   [ b  d  ty ] * [ y ] = [ b*x + d*y + ty ]
// ============================================================================
struct Affine2D {
    float a  = 1.0f;
    float b  = 0.0f;
    float c  = 0.0f;
    float d  = 1.0f;
    float tx = 0.0f;
    float ty = 0.0f;

    [[nodiscard]] static constexpr Affine2D identity() noexcept {
        return Affine2D{ 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f };
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_identity() const noexcept {
        return (__builtin_fabsf(a - 1.0f) < 1e-5f) &
               (__builtin_fabsf(b) < 1e-5f) &
               (__builtin_fabsf(c) < 1e-5f) &
               (__builtin_fabsf(d - 1.0f) < 1e-5f) &
               (__builtin_fabsf(tx) < 1e-4f) &
               (__builtin_fabsf(ty) < 1e-4f);
    }

    // Standard composition: (*this) * rhs  (applies rhs first, then *this)
    [[nodiscard]] [[gnu::always_inline]] constexpr Affine2D compose(const Affine2D& rhs) const noexcept {
        return Affine2D{
            a * rhs.a  + c * rhs.b,
            b * rhs.a  + d * rhs.b,
            a * rhs.c  + c * rhs.d,
            b * rhs.c  + d * rhs.d,
            a * rhs.tx + c * rhs.ty + tx,
            b * rhs.tx + d * rhs.ty + ty
        };
    }

    [[nodiscard]] static inline Affine2D make_trs(
        float cx, float cy, float rotDeg, float sx, float sy, float dx, float dy
    ) noexcept {
        const float rad = rotDeg * 0.017453292519943295f;
        const float cs = std::cos(rad);
        const float sn = std::sin(rad);
        const float ma = cs * sx;
        const float mb = sn * sx;
        const float mc = -sn * sy;
        const float md = cs * sy;
        return Affine2D{
            ma, mb, mc, md,
            (cx + dx) - (ma * cx + mc * cy),
            (cy + dy) - (mb * cx + md * cy)
        };
    }

    [[gnu::always_inline]] inline void apply(float x, float y, float& ox, float& oy) const noexcept {
        ox = a * x + c * y + tx;
        oy = b * x + d * y + ty;
    }

    inline void transform_aabb(const Rect<float>& in, Rect<float>& out) const noexcept {
        float x0, y0, x1, y1, x2, y2, x3, y3;
        apply(in.x0, in.y0, x0, y0);
        apply(in.x1, in.y0, x1, y1);
        apply(in.x0, in.y1, x2, y2);
        apply(in.x1, in.y1, x3, y3);
        out.x0 = min(min(x0, x1), min(x2, x3));
        out.y0 = min(min(y0, y1), min(y2, y3));
        out.x1 = max(max(x0, x1), max(x2, x3));
        out.y1 = max(max(y0, y1), max(y2, y3));
    }
};
static_assert(sizeof(Affine2D) == 24, "Affine2D must be exactly 24 bytes");

void render_scale_set(float sx, float sy);
void render_scale_set_level(u32 level);
RenderScale render_scale_get();
bool render_scale_is_identity();

} // namespace stockcut
