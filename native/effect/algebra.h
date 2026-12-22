// ============================================================================
// native/effect/algebra.h
// ANONYMOUS 64-BIT EFFECT ALGEBRA, 4-INTERFACE ABI & 7-DOMAIN PULLBACK CULLING
// ----------------------------------------------------------------------------
// Implements KIEN_TRUC_VIDEO_OS_KERNEL_VA_HIEU_UNG_VO_DANH_MASTER.md:
// - ZERO named-effect enums (No EffectType, No EffectOpCode).
// - Every effect is described solely by a 64-bit bitmask `algebraWord` +
//   raw register/bit storage in Block<FloatCount, BitBlocks>.
// - 4 Pure Shader ABI Interfaces: ABI_UV | ABI_SAMPLE | ABI_COLOR | ABI_GEOM.
// - 7 Spatial-Temporal Domains: D0..D6 driving 64-bit PullbackTileBitboard.
// - 5 CPU Algebraic Pre-Fold Traits: Affine2D, AffineColor, GaussianConv, Gate, Commutative.
// - 8 Shared Auxiliary Blackboard dependencies.
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/calc.h"
#include "../geom/rect.h"
#include "../geom/spatial.h"
#include "registry.h"
#include "engine.h"
#include <cmath>

namespace stockcut {
namespace effect_algebra {

// ============================================================================
// 1. 64-BIT ANONYMOUS ALGEBRA WORD BIT LAYOUT (IDENTICAL TO kCatalogBlob)
// ============================================================================
constexpr u64 ABI_UV     = 1ULL << 0;  // vec2 fn(vec2 uv, int off, vec4 meta)
constexpr u64 ABI_SAMPLE = 1ULL << 1;  // vec4 fn(sampler2D s, vec2 uv, int off, vec4 meta)
constexpr u64 ABI_COLOR  = 1ULL << 2;  // vec4 fn(vec4 col, vec2 uv, int off, vec4 meta)
constexpr u64 ABI_GEOM   = 1ULL << 3;  // Dedicated multi-pass / geometry / pyramid stage
constexpr u64 ABI_MASK   = 0xFULL;

constexpr u64 DOM_D0_FULL       = 1ULL << 4;  // Full-frame support (all 64 tiles)
constexpr u64 DOM_D1_BOUNDED    = 1ULL << 5;  // Compact geometric support (disk/strip/border/rect)
constexpr u64 DOM_D2_HALO       = 1ULL << 6;  // Neighborhood stencil / halo dilation (Chebyshev 1-ring)
constexpr u64 DOM_D3_SPARSE     = 1ULL << 7;  // Data-dependent sparse (e.g. bright tiles > threshold)
constexpr u64 DOM_D4_MULTISCALE = 1ULL << 8;  // Mip pyramid / separable multi-scale
constexpr u64 DOM_D5_TEMPORAL   = 1ULL << 9;  // Temporal history / time-variant kernel
constexpr u64 DOM_D6_AUDIO_SYNC = 1ULL << 10; // Audio FFT / bass-reactive envelope
constexpr u64 DOM_MASK          = 0x7FULL << 4;

constexpr u64 TRAIT_AFFINE_2D     = 1ULL << 11; // Folds into Transform2D on CPU
constexpr u64 TRAIT_AFFINE_COLOR  = 1ULL << 12; // Folds into ColorOp on CPU
constexpr u64 TRAIT_GAUSSIAN_CONV = 1ULL << 13; // Folds sigma^2 = sum(sigma_i^2) on CPU
constexpr u64 TRAIT_IDENTITY_GATE = 1ULL << 14; // 0-cost bypass when gate <= eps
constexpr u64 TRAIT_COMMUTATIVE   = 1ULL << 15; // Reorderable within same epoch stage
constexpr u64 TRAIT_MASK          = 0x1FULL << 11;

constexpr u64 AUX_NOISE_ATLAS  = 1ULL << 16; // Shared 256x256 AnalyticalNoiseAtlas
constexpr u64 AUX_MIP_PYRAMID  = 1ULL << 17; // Shared scene mip pyramid
constexpr u64 AUX_TILE_LUMA    = 1ULL << 18; // Shared TileSum bright mask
constexpr u64 AUX_EDGE_SOBEL   = 1ULL << 19; // Shared Sobel edge buffer
constexpr u64 AUX_ALPHA_SDF    = 1ULL << 20; // Shared alpha SDF
constexpr u64 AUX_AUDIO_FFT    = 1ULL << 21; // Shared audio FFT spectrum
constexpr u64 AUX_DEPTH_MAP    = 1ULL << 22; // Shared depth buffer
constexpr u64 AUX_HISTORY_RING = 1ULL << 23; // Shared temporal frame ring
constexpr u64 AUX_MASK         = 0xFFULL << 16;

// Spatial shape class values packed in bits [48..55]
constexpr u8 SHAPE_FULL         = 0u;
constexpr u8 SHAPE_RADIAL_DISK  = 1u; // Twirl, Pinch, Lens (radius in reg)
constexpr u8 SHAPE_SCAN_STRIP   = 2u; // Glitch (scan strip + jitter block)
constexpr u8 SHAPE_BORDER_RING  = 3u; // Fire Border / Vignette perimeter
constexpr u8 SHAPE_INTRO_BAR    = 4u; // Intro / Outro transition bar & ring
constexpr u8 SHAPE_OUTRO_BAR    = 5u; // Outro transition bar & ring

[[nodiscard]] constexpr u64 pack_algebra_word(
    u64 abi,
    u64 domain,
    u64 traits,
    u64 aux,
    u8 boundedRegAddr = 0xFFu,
    u8 gateRegAddr = 0xFFu,
    u8 aluWeight = 16u,
    u8 shapeClass = SHAPE_FULL,
    u8 kernelOrdinal = 0u
) noexcept {
    return (abi & ABI_MASK) |
           (domain & DOM_MASK) |
           (traits & TRAIT_MASK) |
           (aux & AUX_MASK) |
           (static_cast<u64>(boundedRegAddr) << 24) |
           (static_cast<u64>(gateRegAddr) << 32) |
           (static_cast<u64>(aluWeight) << 40) |
           (static_cast<u64>(shapeClass) << 48) |
           (static_cast<u64>(kernelOrdinal) << 56);
}

[[nodiscard]] constexpr u64 abi_bits(u64 w) noexcept       { return w & ABI_MASK; }
[[nodiscard]] constexpr u64 domain_bits(u64 w) noexcept    { return w & DOM_MASK; }
[[nodiscard]] constexpr u64 trait_bits(u64 w) noexcept     { return w & TRAIT_MASK; }
[[nodiscard]] constexpr u64 aux_bits(u64 w) noexcept       { return w & AUX_MASK; }
[[nodiscard]] constexpr u8  bounded_reg(u64 w) noexcept    { return static_cast<u8>((w >> 24) & 0xFFu); }
[[nodiscard]] constexpr u8  gate_reg(u64 w) noexcept       { return static_cast<u8>((w >> 32) & 0xFFu); }
[[nodiscard]] constexpr u8  alu_weight(u64 w) noexcept     { return static_cast<u8>((w >> 40) & 0xFFu); }
[[nodiscard]] constexpr u8  shape_class(u64 w) noexcept    { return static_cast<u8>((w >> 48) & 0xFFu); }
[[nodiscard]] constexpr u8  kernel_ordinal(u64 w) noexcept { return static_cast<u8>((w >> 56) & 0xFFu); }

[[nodiscard]] constexpr bool is_pure_uv(u64 w) noexcept     { return (w & ABI_MASK) == ABI_UV; }
[[nodiscard]] constexpr bool has_sample(u64 w) noexcept     { return (w & ABI_SAMPLE) != 0ULL; }
[[nodiscard]] constexpr bool is_pure_color(u64 w) noexcept  { return (w & ABI_MASK) == ABI_COLOR; }
[[nodiscard]] constexpr bool is_geom_barrier(u64 w) noexcept{ return (w & ABI_GEOM) != 0ULL; }
[[nodiscard]] constexpr bool is_cpu_foldable(u64 w) noexcept{
    return (w & (TRAIT_AFFINE_2D | TRAIT_AFFINE_COLOR | TRAIT_GAUSSIAN_CONV)) != 0ULL;
}
[[nodiscard]] constexpr bool is_bounded_domain(u64 w) noexcept {
    return ((w & DOM_D0_FULL) == 0ULL) && ((w & (DOM_D1_BOUNDED | DOM_D3_SPARSE)) != 0ULL);
}

// Phase 4: 2-bit Frequency Tier (packed in EffectSchema::auxSamplerMask[30..31] & Stage::flags[8..9])
// Pure mathematical classification from algebraWord (0 hardcoded effect names!)
constexpr u8 FREQ_TIER_FULL_SHARP    = 0u; // Text, border, video, sharp LUT -> always 1x, 1/1
constexpr u8 FREQ_TIER_MID_FREQ      = 1u; // Smooth distortion / halo sample -> 1/2x under thermal/motion pressure
constexpr u8 FREQ_TIER_LOW_FREQ      = 2u; // Gaussian / multiscale / mip glow -> 1/2x default on Mobile, 1/4x under load
constexpr u8 FREQ_TIER_TEMPORAL_SLOW = 3u; // Slow-varying temporal FX -> Analytic Temporal Reprojection eligible

[[nodiscard]] constexpr u8 derive_freq_tier(u64 algWord, u8 abiStage) noexcept {
    if ((algWord & (TRAIT_GAUSSIAN_CONV | DOM_D4_MULTISCALE | AUX_MIP_PYRAMID)) != 0ULL) {
        return FREQ_TIER_LOW_FREQ;
    }
    if ((algWord & DOM_D5_TEMPORAL) != 0ULL && (abiStage == 1u || abiStage == 3u)) {
        return FREQ_TIER_TEMPORAL_SLOW;
    }
    if ((algWord & DOM_D2_HALO) != 0ULL && abiStage == 1u && (algWord & TRAIT_AFFINE_COLOR) == 0ULL) {
        return FREQ_TIER_MID_FREQ;
    }
    return FREQ_TIER_FULL_SHARP;
}

// ============================================================================
// 2. SHARED 8x8 MACRO-TILE SUMMARY (64 BYTES = 1 L1 CACHELINE)
// ============================================================================
struct alignas(8) TileSum {
    u64 brightTileMask     = ~0ULL; // D3: Tiles with max luminance > threshold
    u64 opaqueTileMask     = ~0ULL; // Tiles with non-zero alpha content
    u64 dirtyTileMask      = ~0ULL; // Tiles dirty from upstream scene mutation
    u64 edgeTileMask       = ~0ULL; // Tiles with Sobel gradient > threshold
    u64 activeOutputMask   = ~0ULL; // Requested output viewport tile mask
    float brightThreshold  = 0.70f;
    float audioBassLevel   = 0.0f;
    u32 frameEpoch         = 0u;
    u32 flags              = 0u;

    [[nodiscard]] static constexpr TileSum full_active() noexcept {
        return TileSum{};
    }
};
static_assert(sizeof(TileSum) == 56, "TileSum must be exactly 56 bytes (zero fake fields)");

// ============================================================================
// 3. 8x8 BITBOARD OPERATIONS — DELEGATED DIRECTLY TO UNIFIED Spatial<8,8,bool>
// ============================================================================
[[nodiscard]] [[gnu::always_inline]] inline constexpr u64 dilate_tiles(u64 bb) noexcept {
    return Spatial<64>(bb).dilate().value;
}

[[nodiscard]] [[gnu::always_inline]] inline u64 uv_to_tiles(
    float u0, float v0, float u1, float v1
) noexcept {
    return Spatial<64>::from_uv_outer(u0, v0, u1, v1).value;
}

// Theorem 4: Conservative Pullback Tile Scissor (Chebyshev halo dilation + O(1) bitboard AABB)
// Returns: 0 = Full GPU Bypass (dirtyTiles == 0), 1 = Scissored Dirty Subset (<= 42/64 tiles), 2 = Full Frame
[[nodiscard]] inline u8 compute_dirty_tile_scissor(
    u64 dirtyTiles, u32 haloPx, u32 width, u32 height, Rect<i32>& outScissor
) noexcept {
    if (dirtyTiles == 0ULL || width == 0u || height == 0u) {
        outScissor = Rect<i32>{ 0, 0, 0, 0 };
        return 0u;
    }
    Spatial<64> dilated(dirtyTiles);
    if (haloPx > 0u) {
        const u32 minTilePx = max<u32>(1u, min(width, height) >> 3u);
        const u32 r = min<u32>(7u, (haloPx + minTilePx - 1u) / minTilePx);
        dilated = dilated.dilate_n(r);
    }
    if (dilated.popcount() > 42u) {
        outScissor = Rect<i32>{ 0, 0, static_cast<i32>(width), static_cast<i32>(height) };
        return 2u;
    }
    u32 tx0 = 0u, ty0 = 0u, tx1 = 0u, ty1 = 0u;
    (void)dilated.bounding_tile_box(tx0, ty0, tx1, ty1);
    const i32 x0 = static_cast<i32>((tx0 * width) >> 3u);
    const i32 y0 = static_cast<i32>((ty0 * height) >> 3u);
    const i32 x1 = static_cast<i32>((((tx1 + 1u) * width) + 7u) >> 3u);
    const i32 y1 = static_cast<i32>((((ty1 + 1u) * height) + 7u) >> 3u);
    outScissor = Rect<i32>{ x0, y0, min<i32>(x1, static_cast<i32>(width)), min<i32>(y1, static_cast<i32>(height)) };
    return 1u;
}

// Convert 8x8 tile bitboard into tight pixel scissor Rect<float>
[[nodiscard]] [[gnu::always_inline]] inline Rect<float> tiles_to_rect(u64 tileMask, float W, float H) noexcept {
    u32 minX = 0u, minY = 0u, maxX = 0u, maxY = 0u;
    if (!Spatial<64>(tileMask).bounding_tile_box(minX, minY, maxX, maxY)) {
        return Rect<float>{0.0f, 0.0f, 0.0f, 0.0f};
    }
    const float tw = W * 0.125f;
    const float th = H * 0.125f;
    return Rect<float>{
        static_cast<float>(minX) * tw,
        static_cast<float>(minY) * th,
        static_cast<float>(maxX + 1u) * tw,
        static_cast<float>(maxY + 1u) * th
    };
}

// ============================================================================
// 4. 7-DOMAIN PULLBACK TILE BITBOARD COMPUTATION (O(1), ZERO ALLOCATION)
// ============================================================================
[[nodiscard]] inline u64 fx_tile_mask(
    u64 algebraWord,
    float param0,
    float param1,
    float param2,
    float W,
    float H,
    float timeSec,
    const TileSum& summary
) noexcept {
    assert(W > 0.0f && H > 0.0f);
    // Straight-line fast path for full-screen effects without bounded/sparse/halo domain modifiers
    if ((algebraWord & (DOM_D1_BOUNDED | DOM_D3_SPARSE | DOM_D2_HALO)) == 0ULL) [[likely]] {
        return summary.activeOutputMask;
    }

    u64 mask = ~0ULL;

    // D1: Bounded geometric support — Stockfish direct numeric LUT indexed by shape_class(algebraWord)
    if ((algebraWord & DOM_D1_BOUNDED) != 0ULL && (algebraWord & DOM_D0_FULL) == 0ULL) {
        using ShapeMaskFn = u64 (*)(float, float, float, float, float, float) noexcept;
        static constexpr ShapeMaskFn kShapeDefault = [](float p0, float, float, float, float, float) noexcept -> u64 {
            const float ext = clamp(p0 > 0.01f ? p0 : 0.5f, 0.05f, 1.0f);
            return uv_to_tiles(0.5f - ext * 0.5f, 0.5f - ext * 0.5f,
                               0.5f + ext * 0.5f, 0.5f + ext * 0.5f);
        };
        static constexpr ShapeMaskFn kShapeDisk = [](float, float, float p2, float w, float h, float) noexcept -> u64 {
            const float rad = clamp(p2 > 0.001f ? p2 : 0.45f, 0.01f, 1.5f);
            const float rx = rad / max(w / h, 0.1f);
            return uv_to_tiles(0.5f - rx, 0.5f - rad, 0.5f + rx, 0.5f + rad);
        };
        static constexpr ShapeMaskFn kShapeStrip = [](float, float p1, float, float w, float h, float tSec) noexcept -> u64 {
            const float spd = (p1 > 0.0f) ? p1 : 0.5f;
            const float effMs = tSec * 1000.0f * spd;
            const float scanY = 1.0f - std::fmod(effMs, 2000.0f) / 2000.0f;
            const float stripH = (25.0f / 1080.0f) * (min(w, h) / max(h, 1.0f));
            u64 m = uv_to_tiles(0.0f, scanY - stripH * 0.5f, 1.0f, scanY + stripH * 0.5f);
            const float step = std::floor(effMs / 200.0f);
            auto prng = [](float s) noexcept -> float {
                const float x = std::sin(s) * 10000.0f;
                return x - std::floor(x);
            };
            const bool rest = (prng(std::floor(effMs / 2000.0f)) < 0.3f) ||
                              (prng(step * 1.5f) > 0.5f);
            if (!rest) {
                float s = step;
                auto r = [&s, &prng]() noexcept -> float { const float v = prng(s); s += 1.0f; return v; };
                const float primary = 0.2f + r() * 0.05f;
                const float maxSec = 0.05f - (primary - 0.1f) * 0.05f;
                const float secondary = 0.05f + r() * (maxSec - 0.05f);
                const bool isH = r() > 0.5f;
                const float fw = isH ? primary : secondary;
                const float fh = isH ? secondary : primary;
                (void)r(); (void)r();
                const float dstX = r() * (1.0f - fw);
                const float dstY = r() * (1.0f - fh);
                m |= uv_to_tiles(dstX, 1.0f - dstY - fh, dstX + fw, 1.0f - dstY);
            }
            return m;
        };
        static constexpr ShapeMaskFn kShapeBorder = [](float, float, float, float, float, float) noexcept -> u64 {
            return 0xFF818181818181FFULL;
        };
        static constexpr ShapeMaskFn kShapeIntro = [](float, float p1, float, float, float, float tSec) noexcept -> u64 {
            IntroState st;
            const float u = clamp(tSec / ((p1 > 0.001f) ? p1 : 1.0f), 0.0f, 1.0f);
            effect_compute_intro_outro_state<false>(u, st);
            return (st[6].w > 0.5f && st[3].x < 50.0f && abs_val(st[1].x - 1.0f) < 0.01f)
                ? uv_to_tiles(0.0f, st[5].x - 0.15f, 1.0f, st[5].y + 0.15f)
                : ~0ULL;
        };
        static constexpr ShapeMaskFn kShapeOutro = [](float, float p1, float, float, float, float tSec) noexcept -> u64 {
            IntroState st;
            const float u = clamp(tSec / ((p1 > 0.001f) ? p1 : 1.0f), 0.0f, 1.0f);
            effect_compute_intro_outro_state<true>(u, st);
            return (st[6].w > 0.5f && st[3].x < 50.0f && abs_val(st[1].x - 1.0f) < 0.01f)
                ? uv_to_tiles(0.0f, st[5].x - 0.15f, 1.0f, st[5].y + 0.15f)
                : ~0ULL;
        };
        static constexpr MultiArray<ShapeMaskFn, 6> kShapeLut = {{
            kShapeDefault, kShapeDisk, kShapeStrip, kShapeBorder, kShapeIntro, kShapeOutro
        }};
        const u32 sc = shape_class(algebraWord);
        mask = kShapeLut[(sc < 6u) ? sc : 0u](param0, param1, param2, W, H, timeSec);
    }

    // D3: Data-dependent sparse culling (Bloom / Glow / Highlight extract)
    if ((algebraWord & DOM_D3_SPARSE) != 0ULL) {
        mask &= summary.brightTileMask;
    }

    // D2: Halo / neighborhood stencil dilation — (mask + 1ULL) > 1ULL checks (mask != 0 && mask != ~0ULL) in 1 compare
    if ((algebraWord & DOM_D2_HALO) != 0ULL && (mask + 1ULL) > 1ULL) {
        mask = dilate_tiles(mask);
    }

    return mask & summary.activeOutputMask;
}

// ============================================================================
// 5. ANONYMOUS IDENTITY GATE & RoI EVALUATOR (REPLACES LEGACY EffectType)
// ============================================================================
[[nodiscard]] inline bool fx_is_id(
    u64 algebraWord,
    double nowMs, double startMs, double endMs,
    float param0, float param1
) noexcept {
    (void)param1;
    if (nowMs < startMs) return true;
    const u8 sc = shape_class(algebraWord);
    if (sc == SHAPE_INTRO_BAR) {
        return nowMs >= endMs;
    }
    if (sc == SHAPE_OUTRO_BAR) {
        return false;
    }
    if ((algebraWord & TRAIT_AFFINE_2D) != 0ULL) {
        return param0 <= IDENTITY_EPSILON;
    }
    if ((algebraWord & TRAIT_AFFINE_COLOR) != 0ULL) {
        return abs_val(param0 - 1.0f) <= OPACITY_EPSILON;
    }
    if ((algebraWord & TRAIT_IDENTITY_GATE) != 0ULL) {
        return abs_val(param0) <= IDENTITY_EPSILON;
    }
    return false;
}

inline void fx_roi(
    u64 algebraWord,
    double nowMs, double startMs, double endMs,
    float W, float H,
    float inX0, float inY0, float inX1, float inY1,
    Rect<float>& outRoI
) noexcept {
    if (fx_is_id(algebraWord, nowMs, startMs, endMs, 1.0f, 0.0f)) {
        outRoI = {inX0, inY0, inX1, inY1};
        return;
    }
    const u8 sc = shape_class(algebraWord);
    if (sc == SHAPE_INTRO_BAR || sc == SHAPE_OUTRO_BAR) {
        const float dur = static_cast<float>(endMs - startMs);
        const float u = dur > OPACITY_EPSILON ? static_cast<float>((nowMs - startMs) / dur) : 0.0f;
        IntroState st; // KHONG CO {}: written unconditionally by effect_compute_intro_outro_state
        if (sc == SHAPE_OUTRO_BAR) {
            effect_compute_intro_outro_state<true>(u, st);
        } else {
            effect_compute_intro_outro_state<false>(u, st);
        }
        if (st[6].w > 0.5f && st[3].x < 50.0f && abs_val(st[1].x - 1.0f) < 0.01f) {
            const float y0 = max(0.0f, (st[5].x - 0.15f) * H);
            const float y1 = min(H, (st[5].y + 0.15f) * H);
            outRoI = {0.0f, y0, W, y1};
            return;
        }
        outRoI = {0.0f, 0.0f, W, H};
        return;
    }
    if (is_bounded_domain(algebraWord)) {
        const float timeSec = static_cast<float>(max(0.0, nowMs - startMs) * 0.001);
        const u64 tMask = fx_tile_mask(
            algebraWord, 0.5f, 2.0f, 0.45f, W, H, timeSec, TileSum::full_active()
        );
        Rect<float> bounded = tiles_to_rect(tMask, W, H);
        bounded.intersectWith(Rect<float>{inX0, inY0, inX1, inY1});
        outRoI = bounded;
        return;
    }
    outRoI = {inX0, inY0, inX1, inY1};
}

// ============================================================================
// 6. IRREDUCIBLE ENGINE KERNEL ORDINALS + EXTERNAL DISK .shader.glsl DISPATCH
//    Đã xóa sạch 15 ordinal bản clone NodeVideo. Mọi hiệu ứng shader thực tế
//    đều dùng KERNEL_ORD_EXTERNAL + EffectRegistry::schemaId (nạp 1 lần từ đĩa)!
// ============================================================================
constexpr u8 KERNEL_ORD_NONE        = 0u;
constexpr u8 KERNEL_ORD_AFFINE_2D   = 1u;  // Fused Tier-1 CPU Transform2D UV warp
constexpr u8 KERNEL_ORD_AFFINE_COL  = 2u;  // Fused Tier-1 CPU ColorOp gain+emit
constexpr u8 KERNEL_ORD_INTRO       = 3u;  // Analytical transition (engine.cpp)
constexpr u8 KERNEL_ORD_OUTRO       = 4u;  // Analytical transition (engine.cpp)
constexpr u8 KERNEL_ORD_BLOOM       = 5u;  // ABI_GEOM Multi-Pass 6-level HDR pyramid
constexpr u8 KERNEL_ORD_GAUSS_BLUR  = 6u;  // ABI_GEOM Separable Gaussian convolution
constexpr u8 KERNEL_ORD_GLOW        = 7u;  // ABI_GEOM Glow pyramid
constexpr u8 KERNEL_ORD_EXTERNAL    = 8u;  // Anonymous EffectCenter (.zip / .glsl, Fast-Tier or Graph-Tier)
constexpr u32 KERNEL_ORD_COUNT      = 9u;

inline constexpr MultiArray<u64, KERNEL_ORD_COUNT> kKernelAlgebraWords = {{
    0ULL, // 0: None
    pack_algebra_word(ABI_UV,     DOM_D0_FULL,                                      TRAIT_AFFINE_2D | TRAIT_IDENTITY_GATE, 0ULL, 0xFF, 3, 4,   SHAPE_FULL,      KERNEL_ORD_AFFINE_2D),
    pack_algebra_word(ABI_COLOR,  DOM_D0_FULL,                                      TRAIT_AFFINE_COLOR | TRAIT_IDENTITY_GATE | TRAIT_COMMUTATIVE, 0ULL, 0xFF, 3, 2, SHAPE_FULL, KERNEL_ORD_AFFINE_COL),
    pack_algebra_word(ABI_SAMPLE, DOM_D1_BOUNDED | DOM_D5_TEMPORAL,                 0ULL, 0ULL, 0xFF, 0xFF, 64,  SHAPE_INTRO_BAR, KERNEL_ORD_INTRO),
    pack_algebra_word(ABI_SAMPLE, DOM_D1_BOUNDED | DOM_D5_TEMPORAL,                 0ULL, 0ULL, 0xFF, 0xFF, 64,  SHAPE_OUTRO_BAR, KERNEL_ORD_OUTRO),
    pack_algebra_word(ABI_GEOM,   DOM_D3_SPARSE | DOM_D4_MULTISCALE | DOM_D2_HALO,  TRAIT_IDENTITY_GATE, AUX_MIP_PYRAMID | AUX_TILE_LUMA, 0, 0, 80, SHAPE_FULL, KERNEL_ORD_BLOOM),
    pack_algebra_word(ABI_GEOM,   DOM_D2_HALO | DOM_D4_MULTISCALE,                  TRAIT_GAUSSIAN_CONV | TRAIT_IDENTITY_GATE | TRAIT_COMMUTATIVE, AUX_MIP_PYRAMID, 0, 0, 48, SHAPE_FULL, KERNEL_ORD_GAUSS_BLUR),
    pack_algebra_word(ABI_GEOM,   DOM_D2_HALO | DOM_D3_SPARSE | DOM_D4_MULTISCALE,  TRAIT_IDENTITY_GATE, AUX_MIP_PYRAMID | AUX_TILE_LUMA, 0, 0, 56, SHAPE_FULL, KERNEL_ORD_GLOW),
    pack_algebra_word(ABI_SAMPLE, DOM_D0_FULL | DOM_D2_HALO,                        TRAIT_IDENTITY_GATE, 0ULL, 0xFF, 0xFF, 32, SHAPE_FULL, KERNEL_ORD_EXTERNAL)
}};

// O(1) Resolve 64-bit algebraWord by canonical hash (irreducible primitives + EffectCenter .zip/.glsl!)
[[nodiscard]] inline u64 fx_word_by_hash(u32 hash) noexcept {
    using effect_catalog::fnv1a_lower;
    if (hash == 0u) return 0ULL;
    if (hash == fnv1a_lower("zoom") || hash == fnv1a_lower("shake"))
        return kKernelAlgebraWords[KERNEL_ORD_AFFINE_2D];
    if (hash == fnv1a_lower("flicker") || hash == fnv1a_lower("brightness"))
        return kKernelAlgebraWords[KERNEL_ORD_AFFINE_COL];
    if (hash == fnv1a_lower("intro"))       return kKernelAlgebraWords[KERNEL_ORD_INTRO];
    if (hash == fnv1a_lower("outro"))       return kKernelAlgebraWords[KERNEL_ORD_OUTRO];
    if (hash == fnv1a_lower("bloom"))       return kKernelAlgebraWords[KERNEL_ORD_BLOOM];
    if (hash == fnv1a_lower("blur"))        return kKernelAlgebraWords[KERNEL_ORD_GAUSS_BLUR];

    const auto& reg = effect_registry::EffectRegistry::instance();
    const u16 sid = reg.find_by_hash(hash);
    if (sid != 0u) {
        const auto* sc = reg.get_schema(sid);
        if (sc) return sc->algebraWord;
    }
    return 0ULL;
}

// Compact bridge from EffectKind ordinal (0..9) -> irreducible kernel ordinal
[[nodiscard]] inline constexpr u64 fx_word(u8 kindIdx) noexcept {
    constexpr MultiArray<u8, EFFECT_KIND_NB> kMap = {{
        KERNEL_ORD_NONE,        // 0: None
        KERNEL_ORD_GAUSS_BLUR,  // 1: GaussianBlur
        KERNEL_ORD_GLOW,        // 2: Glow
        KERNEL_ORD_AFFINE_COL,  // 3: Flicker
        KERNEL_ORD_AFFINE_2D,   // 4: Zoom
        KERNEL_ORD_AFFINE_2D,   // 5: Shake
        KERNEL_ORD_BLOOM,       // 6: Bloom
        KERNEL_ORD_INTRO,       // 7: Intro
        KERNEL_ORD_OUTRO,       // 8: Outro
        KERNEL_ORD_EXTERNAL     // 9: External
    }};
    return (kindIdx < kMap.size()) ? kKernelAlgebraWords[kMap[kindIdx]] : 0ULL;
}

// ============================================================================
// 7. CANONICAL DEFAULTS FOR IRREDUCIBLE ENGINE PRIMITIVES ONLY (64B)
//    Mọi hiệu ứng đĩa (.shader.glsl) tự mang defaultRegs trong EffectRegistry!
// ============================================================================
struct alignas(64) FxSpec {
    float speed;
    float amplitude;
    float base;
    float phase;
    float tilt;
    float fade;
    float radius;
    float extra0;
    float extra1;
    float minSpeed;
    float maxSpeed;
    float minAmp;
    float maxAmp;
    float maxTilt;
    u32   flags;
    u32   effectHash;
};
static_assert(sizeof(FxSpec) == 64, "FxSpec must be exactly 64 bytes");

inline constexpr MultiArray<FxSpec, EFFECT_KIND_NB> kEffectDefaults = {{
    // 0: None
    { 0.0f,  0.0f,   0.0f,  0.0f,   0.0f,  0.0f,   0.0f,  0.0f,   0.0f,    0.0f,  0.0f,   0.0f,  0.0f,  0.0f, 0u, 0u },
    // 1: GaussianBlur
    { 1.0f,  1.0f,   1.0f,  0.0f,   0.0f,  0.0f,   8.0f,  0.0f,   0.0f,    0.0f,  1.0f,   0.0f, 16.0f,  0.0f, 0u, effect_catalog::fnv1a_lower("blur") },
    // 2: Glow
    { 1.0f,  1.0f,   1.0f,  0.0f,   0.0f,  0.0f,   8.0f,  0.0f,   0.0f,    0.0f,  1.0f,   0.0f, 16.0f,  0.0f, 0u, effect_catalog::fnv1a_lower("glow") },
    // 3: Flicker
    { 2.0f,  0.5f,   1.0f,  0.0f,   0.0f,  0.0f,   0.0f,  0.25f,150.0f,    0.1f, 60.0f,   0.0f, 10.0f,  0.0f, 0u, effect_catalog::fnv1a_lower("flicker") },
    // 4: Zoom
    { 0.616f,0.25f,  1.0f,  0.578f, 2.5f,  0.0f,   0.0f,  0.05f,  0.0f,    0.05f,20.0f,   0.0f,  1.0f, 90.0f, 0u, effect_catalog::fnv1a_lower("zoom") },
    // 5: Shake
    { 0.5f,  0.006f, 1.0f,  0.0f,   0.4f,  0.0f,   0.0f,  0.0f,   0.0f,    0.1f, 10.0f,   0.0f,  0.2f, 20.0f, 0u, effect_catalog::fnv1a_lower("shake") },
    // 6: Bloom
    { 1.0f,  1.0f,   0.8f,  0.2f,   0.4f,200.0f,   1.5f,  1.0f,   0.0f,    0.0f,  1.0f,   0.0f, 10.0f,  1.0f, 0u, effect_catalog::fnv1a_lower("bloom") },
    // 7: Intro
    { 1.0f,  1.0f,   1.0f,  0.0f,   0.0f,  0.0f,   1.0f,  0.0f,   0.0f,    0.01f,100.0f,  0.0f, 10.0f,  0.0f, 0u, effect_catalog::fnv1a_lower("intro") },
    // 8: Outro
    { 1.0f,  1.0f,   1.0f,  0.0f,   0.0f,  0.0f,   1.0f,  0.0f,   0.0f,    0.01f,100.0f,  0.0f, 10.0f,  0.0f, 0u, effect_catalog::fnv1a_lower("outro") },
    // 9: External (all defaults live in EffectCenter .zip/.glsl schemas!)
    { 1.0f,  1.0f,   1.0f,  0.0f,   0.0f,  0.0f,   0.5f,  0.0f,   0.0f,    0.0f, 100.0f, -10.0f, 50.0f, 360.0f, 0u, effect_catalog::fnv1a_lower("external") }
}};

[[nodiscard]] [[gnu::always_inline]] inline constexpr const FxSpec& fx_default(u8 kindIdx) noexcept {
    return (kindIdx < kEffectDefaults.size()) ? kEffectDefaults[kindIdx] : kEffectDefaults[0];
}

const char* fx_defaults_json(u32* outLen = nullptr) noexcept;

} // namespace effect_algebra

struct RoiPlan {
    Rect<float> renderRoI{};
    u64         tileMask64     = ~0ULL;
    u32         isIdentity     = 0;
    u32         isCulled       = 0;
    u32         splitRectCount = 0;
};

inline void eval_roi_plan(
    u64 algebraWord,
    const Rect<float>& requestedRoI,
    const Rect<float>& inputRoD,
    double nowMs, double startMs, double endMs,
    float param0, float param1,
    float W, float H,
    RoiPlan& outPlan
) noexcept {
    Rect<float> active = requestedRoI;
    active.intersectWith(inputRoD);
    if (active.isEmpty()) {
        outPlan.renderRoI = Rect<float>{0.0f, 0.0f, 0.0f, 0.0f};
        outPlan.tileMask64 = 0ULL;
        outPlan.isIdentity = 1u;
        outPlan.isCulled = 1u;
        outPlan.splitRectCount = 0u;
        return;
    }
    if (effect_algebra::fx_is_id(algebraWord, nowMs, startMs, endMs, param0, param1)) {
        outPlan.renderRoI = active;
        outPlan.tileMask64 = 0ULL;
        outPlan.isIdentity = 1u;
        outPlan.isCulled = 0u;
        outPlan.splitRectCount = 1u;
        return;
    }
    Rect<float> roi{};
    effect_algebra::fx_roi(
        algebraWord, nowMs, startMs, endMs, W, H,
        active.x0, active.y0, active.x1, active.y1,
        roi
    );
    const float timeSec = static_cast<float>(max(0.0, nowMs - startMs) * 0.001);
    const u64 tileMask = effect_algebra::fx_tile_mask(
        algebraWord, param0, param1, 0.45f, W, H, timeSec,
        effect_algebra::TileSum::full_active()
    );
    outPlan.renderRoI = roi;
    outPlan.tileMask64 = tileMask;
    outPlan.isIdentity = 0u;
    outPlan.isCulled = (outPlan.renderRoI.isEmpty() || tileMask == 0ULL) ? 1u : 0u;
    outPlan.splitRectCount = (outPlan.isCulled == 0u) ? 1u : 0u;
}

} // namespace stockcut
