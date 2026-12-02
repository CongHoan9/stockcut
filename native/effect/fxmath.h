// ============================================================================
// CoreEngine - Effect Math & Trajectory Simulation Subsystem
// ============================================================================
#pragma once
#include "types.h"
#include "calc.h"
#include "ds.h"

namespace stockcut {

constexpr float ZOOM_PERIODIC_CYCLES     = 10.0f;
constexpr float ZOOM_DEFAULT_HALF_MS     = 500.0f;
constexpr float SHAKE_BOOST_MARGIN       = 0.002f;
constexpr u32   INTRO_OUTRO_BASE_PIXEL   = 0x00FFFFFFu;

struct alignas(16) ZoomVal {
    float scale;
    float rotateDeg;
    u32   mirror;
    float phaseNorm;
};

struct ZoomPeak {
    float ms;
    float peakScale;
    float tiltDeg;
};

struct alignas(16) ShakeVal {
    float dx;
    float dy;
    float rotDeg;
    float scaleBoost;
};

// 1. ZOOM TRAJECTORY EVALUATION (Header-Inlined Hot Kernel — 0 call_indirect, constexpr PRNG LUT!)
[[nodiscard]] [[gnu::always_inline]] inline float zoom_prng_inline(float seed) noexcept {
    const float x = fast_sin(seed + 1234.5678f) * 10000.0f;
    return x - static_cast<float>(static_cast<i32>(x));
}

namespace detail {
[[nodiscard]] constexpr float fast_sin_ce(float x) noexcept {
    const float y = x * INV_TWO_PI_F32;
    const float q = static_cast<float>(static_cast<i32>(y + (y >= 0.0f ? 0x1.fffffep-2f : -0x1.fffffep-2f)));
    x -= q * TWO_PI_F32;
    const float absX = (x < 0.0f) ? -x : x;
    if (absX > 0.5f * PI_VAL) {
        x = ((x < 0.0f) ? -PI_VAL : PI_VAL) - x;
    }
    const float x2 = x * x;
    return x * (1.0f - x2 * (1.0f / 6.0f - x2 * (1.0f / 120.0f - x2 * (1.0f / 5040.0f
           - x2 * (1.0f / 362880.0f - x2 * (1.0f / 39916800.0f))))));
}
[[nodiscard]] constexpr float zoom_prng_ce(float seed) noexcept {
    const float x = fast_sin_ce(seed + 1234.5678f) * 10000.0f;
    return x - static_cast<float>(static_cast<i32>(x));
}
struct ZoomPrngLut {
    MultiArray<float, 11> ampMod;
    MultiArray<float, 11> jitter;
};
constexpr ZoomPrngLut kZoomPrngLut = []() constexpr noexcept {
    ZoomPrngLut lut{};
    for (i32 c = 0; c < 11; ++c) {
        lut.ampMod[static_cast<usize>(c)] = 1.0f + (zoom_prng_ce(static_cast<float>(c * 10)) - 0.5f) * 0.1f;
        lut.jitter[static_cast<usize>(c)] = (zoom_prng_ce(static_cast<float>(c * 10 + 2)) - 0.5f) * 0.1f;
    }
    return lut;
}();
} // namespace detail

template<bool HasMirror>
[[gnu::always_inline]] inline void zoom_evaluate_periodic_inline(
    float speed, float amplitude, float phase, float tilt,
    double tMs,
    ZoomVal& outResult
) noexcept {
    float p = static_cast<float>((tMs * 0.001) * static_cast<double>(speed));
    p -= __builtin_truncf(p);
    p += static_cast<float>(p < 0.0f);
    float t = p * ZOOM_PERIODIC_CYCLES + phase;
    t -= __builtin_truncf(t * (1.0f / ZOOM_PERIODIC_CYCLES)) * ZOOM_PERIODIC_CYCLES;
    t += static_cast<float>(t < 0.0f) * ZOOM_PERIODIC_CYCLES;
    float g = t + 0.1f;
    g -= __builtin_truncf(g * (1.0f / ZOOM_PERIODIC_CYCLES)) * ZOOM_PERIODIC_CYCLES;
    g += static_cast<float>(g < 0.0f) * ZOOM_PERIODIC_CYCLES;
    const float cf = __builtin_truncf(g);
    const i32 c = static_cast<i32>(cf);
    float tx = g - cf;
    const u32 cIdx = static_cast<u32>(c);
    const float ampMod = __builtin_expect(cIdx < 11u, 1)
        ? detail::kZoomPrngLut.ampMod[cIdx]
        : (1.0f + (zoom_prng_inline(static_cast<float>(c * 10)) - 0.5f) * 0.1f);
    const float jitter = __builtin_expect(cIdx < 11u, 1)
        ? detail::kZoomPrngLut.jitter[cIdx]
        : ((zoom_prng_inline(static_cast<float>(c * 10 + 2)) - 0.5f) * 0.1f);
    // PI_VAL * tx in [0, PI) -> range reduction is identically 0!
    {
        float sx = PI_VAL * tx;
        if (sx > 0.5f * PI_VAL) sx = PI_VAL - sx;
        const float sx2 = sx * sx;
        const float sinPiTx = sx * (1.0f - sx2 * (1.0f / 6.0f - sx2 * (1.0f / 120.0f - sx2 * (1.0f / 5040.0f
                              - sx2 * (1.0f / 362880.0f - sx2 * (1.0f / 39916800.0f))))));
        tx -= jitter * sinPiTx;
    }
    const float wRaw = -fast_cos(TWO_PI_F32 * tx);
    const float w = __builtin_copysignf(sqrt_f32(abs_val(wRaw)), wRaw);
    const float k = (w + 1.0f) * 0.5f;
    outResult.scale = 1.0f + amplitude * w * (1.0f + (ampMod - 1.0f) * k);
    outResult.rotateDeg = (static_cast<float>(((c & 1) << 1) - 1) * tilt) * k;
    outResult.mirror = static_cast<u32>(HasMirror);
    outResult.phaseNorm = p;
}

template<bool HasMirror>
void zoom_evaluate_periodic(
    float speed, float amplitude, float phase, float tilt,
    double tMs,
    ZoomVal& outResult
);

void zoom_evaluate_peaks(
    const ZoomPeak* peaks, u32 peakCount,
    float speed, float baseScale,
    double tMs,
    ZoomVal* outResult
);

// 2. SHAKE HARMONIC SYNTHESIS (Header-Inlined Hot Kernel — Precomputed scaleBoost, 0 sqrt/fdiv!)
[[nodiscard]] [[gnu::always_inline]] inline float shake_scale_boost_inline(
    float amplitude, float tiltDeg, float W, float H
) noexcept {
    assert(W > 0.0f && H > 0.0f);
    const float tiltRad = tiltDeg * DEG_TO_RAD_F32;
    const float diagonal = sqrt_f32(W * W + H * H);
    const float needed = amplitude * W + tiltRad * diagonal * 0.5f;
    return 1.0f + 2.0f * needed / min(W, H) + SHAKE_BOOST_MARGIN;
}

template<bool HasFade>
[[gnu::always_inline]] inline void shake_evaluate_preboost_inline(
    float speed, float amplitude, float tilt, float fadeMs,
    double tMs, double durMs,
    float precomputedScaleBoost,
    ShakeVal& outResult
) noexcept {
    const float w = TWO_PI_F32 * speed * static_cast<float>(tMs * 0.001);
    float env = 1.0f;
    if constexpr (HasFade) {
        assert(fadeMs > OPACITY_EPSILON);
        const float invFade = 1.0f / fadeMs;
        const float e0 = clamp(static_cast<float>(tMs) * invFade, 0.0f, 1.0f);
        const float e1 = clamp(static_cast<float>(durMs - tMs) * invFade, 0.0f, 1.0f);
        env = smoothstep01(min(e0, e1));
    }
#if defined(__wasm_simd128__)
    const v128_t vw = wasm_f32x4_splat(w);
    const v128_t vA = wasm_f32x4_add(
        wasm_f32x4_mul(vw, wasm_f32x4_const(1.0f, 1.13f, 0.87f, 0.0f)),
        wasm_f32x4_const(0.7f, 2.1f, 4.2f, 0.0f));
    const v128_t vB = wasm_f32x4_add(
        wasm_f32x4_add(
            wasm_f32x4_mul(vw, wasm_f32x4_const(2.31f, 2.77f, 2.13f, 0.0f)),
            wasm_f32x4_const(0.7f * 2.3f, 2.1f * 2.3f, 4.2f * 2.3f, 0.0f)),
        wasm_f32x4_const(1.0f, 1.0f, 1.0f, 0.0f));
    const v128_t vNoise = wasm_f32x4_add(
        wasm_f32x4_mul(wasm_f32x4_splat(0.6f), fast_sin_x4(vA)),
        wasm_f32x4_mul(wasm_f32x4_splat(0.4f), fast_sin_x4(vB)));
    const float ampEnv = amplitude * env;
    const v128_t vOut = wasm_f32x4_mul(
        wasm_f32x4_make(ampEnv, ampEnv, tilt * env, 0.0f), vNoise);
    outResult.dx         = wasm_f32x4_extract_lane(vOut, 0);
    outResult.dy         = wasm_f32x4_extract_lane(vOut, 1);
    outResult.rotDeg     = wasm_f32x4_extract_lane(vOut, 2);
    outResult.scaleBoost = precomputedScaleBoost;
#else
    auto n = [w](float a, float p, float c) noexcept -> float {
        return 0.6f * fast_sin(w * a + p) + 0.4f * fast_sin(w * c + p * 2.3f + 1.0f);
    };
    outResult.dx = amplitude * env * n(1.0f, 0.7f, 2.31f);
    outResult.dy = amplitude * env * n(1.13f, 2.1f, 2.77f);
    outResult.rotDeg = tilt * env * n(0.87f, 4.2f, 2.13f);
    outResult.scaleBoost = precomputedScaleBoost;
#endif
}

template<bool HasFade>
void shake_evaluate(
    float speed, float amplitude, float tilt, float fadeMs,
    double tMs, double durMs,
    float W, float H,
    ShakeVal& outResult
);

float shake_scale_boost(float amplitude, float tiltDeg, float W, float H);

// 3. FLICKER BRIGHTNESS EVALUATION (Header-Inlined Hot Kernel — 0 call_indirect!)
template<bool IsSquare>
[[nodiscard]] [[gnu::always_inline]] inline float flicker_evaluate_periodic_inline(
    float speed, float brightness, float baseVal,
    double tMs
) noexcept {
    if (speed <= 0.0f) return baseVal;
    const double period = 1000.0 / static_cast<double>(speed);
    double cycle = tMs / period;
    cycle -= __builtin_trunc(cycle);
    cycle += static_cast<double>(cycle < 0.0);
    float w = 0.0f;
    if constexpr (IsSquare) {
        w = static_cast<float>(static_cast<i32>(cycle < 0.5) << 1) - 1.0f;
    } else {
        w = fast_cos(static_cast<float>(TWO_PI_F64 * cycle));
    }
    return max(0.0f, baseVal + brightness * w);
}

template<bool IsSquare>
float flicker_evaluate_periodic(
    float speed, float brightness, float baseVal,
    double tMs
);

// 4. INTRO / OUTRO ALPHA FIELD SYNTHESIS
u32 effect_render_intro_field_cpp(
    float tau, float m, float flip,
    float ringR,
    float barY0, float barY1, float barPIn, float barPOut, float barTIn, float barTOut, float barSp, u32 barActive,
    float lineYc, float linePlateau, float lineCore, float lineHw1, float lineHw2, u32 lineState, u32 lineActive,
    u32 lw, u32 lh,
    float W, float H,
    float baseW, float baseH,
    u32* outPixelsRGBA
);

// 5. SYMPLECTIC PHYSICAL SPRING EVALUATION (HAMILTONIAN DYNAMICS)
// Tích phân Leapfrog bảo toàn năng lượng và thể tích không gian pha Liouville
void symplectic_spring_evaluate(
    float targetX, float targetY,
    float k, float damping, float mass,
    float dt,
    float& inOutX, float& inOutVx,
    float& inOutY, float& inOutVy
) noexcept;

} // namespace stockcut
