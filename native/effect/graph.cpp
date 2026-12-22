// ============================================================================
// native/effect/graph.cpp
// ANONYMOUS GRAPH-TIER EXECUTOR + SHARED RT POOL + STATELESS EMITTER MESH
// Zero effect names, zero effect enums, zero effect-specific structs!
// ============================================================================
#include "graph.h"
#include "gl.h"
#include "arena.h"
#include "../core/arch.h"
#include "../core/vm.h"
#include "../render/state.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace effect {

using namespace effect_registry;

namespace {

[[nodiscard]] [[gnu::always_inline]] inline float fract_f(float x) noexcept {
    return x - std::floor(x);
}

[[nodiscard]] inline float hash_u32_01(u32 x) noexcept {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float em_rand(i32 seed, u32 idx, u32 ch) noexcept {
    u32 h = static_cast<u32>(seed) * 0x9E3779B1u;
    h ^= idx * 0x85EBCA77u;
    h ^= ch  * 0xC2B2AE3Du;
    return hash_u32_01(h);
}

[[nodiscard]] inline float em_noise1d(float x) noexcept {
    const float i = std::floor(x);
    const float f = x - i;
    const float u = f * f * (3.0f - 2.0f * f);
    const float a = hash_u32_01(static_cast<u32>(static_cast<i32>(i) * 374761393 + 668265263));
    const float b = hash_u32_01(static_cast<u32>((static_cast<i32>(i) + 1) * 374761393 + 668265263));
    return (a + (b - a) * u) * 2.0f - 1.0f;
}

[[nodiscard]] inline float em_noise2d(float x, float y) noexcept {
    const i32 ix = static_cast<i32>(std::floor(x));
    const i32 iy = static_cast<i32>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    auto h2 = [](i32 px, i32 py) noexcept -> float {
        const u32 h = static_cast<u32>(px) * 374761393u ^ (static_cast<u32>(py) * 668265263u);
        return hash_u32_01(h);
    };
    const float a = h2(ix,      iy     );
    const float b = h2(ix + 1,  iy     );
    const float c = h2(ix,      iy + 1 );
    const float d = h2(ix + 1,  iy + 1 );
    const float v = a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
    return v * 2.0f - 1.0f;
}

// Analytic 3D Perlin gradient noise (quintic fade C2-continuous, zero heap alloc)
// Returns spatial partial derivatives (outGx, outGy) for divergence-free 2D stream-function curl:
//   V_curl = (dPsi/dy, -dPsi/dx), scrolled cleanly along the 3rd dimension z (zero XY drift bias!)
inline void em_perlin3d_grad_xy(float x, float y, float z, float& outGx, float& outGy) noexcept {
    static constexpr float kGrads[12][3] = {
        { 1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}, { 1.0f,-1.0f, 0.0f}, {-1.0f,-1.0f, 0.0f},
        { 1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}, { 1.0f, 0.0f,-1.0f}, {-1.0f, 0.0f,-1.0f},
        { 0.0f, 1.0f, 1.0f}, { 0.0f,-1.0f, 1.0f}, { 0.0f, 1.0f,-1.0f}, { 0.0f,-1.0f,-1.0f}
    };
    const i32 ix = static_cast<i32>(std::floor(x));
    const i32 iy = static_cast<i32>(std::floor(y));
    const i32 iz = static_cast<i32>(std::floor(z));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float fz = z - static_cast<float>(iz);

    const float ux  = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy  = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    const float uz  = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);
    const float dux = 30.0f * fx * fx * (fx * (fx - 2.0f) + 1.0f);
    const float duy = 30.0f * fy * fy * (fy * (fy - 2.0f) + 1.0f);

    const float wx[2]  = { 1.0f - ux, ux };
    const float dwx[2] = { -dux,      dux };
    const float wy[2]  = { 1.0f - uy, uy };
    const float dwy[2] = { -duy,      duy };
    const float wz[2]  = { 1.0f - uz, uz };

#if defined(__wasm_simd128__)
    const u32 hx0 = static_cast<u32>(ix) * 374761393u;
    const u32 hx1 = static_cast<u32>(ix + 1) * 374761393u;
    const u32 hy0 = static_cast<u32>(iy) * 668265263u;
    const u32 hy1 = static_cast<u32>(iy + 1) * 668265263u;
    const v128_t vHxy = wasm_v128_xor(
        wasm_i32x4_make(static_cast<i32>(hx0), static_cast<i32>(hx1), static_cast<i32>(hx0), static_cast<i32>(hx1)),
        wasm_i32x4_make(static_cast<i32>(hy0), static_cast<i32>(hy0), static_cast<i32>(hy1), static_cast<i32>(hy1))
    );
    const v128_t vMul = wasm_i32x4_splat(static_cast<i32>(1274126177u));
    const v128_t vFx  = wasm_f32x4_make(fx, fx - 1.0f, fx, fx - 1.0f);
    const v128_t vFy  = wasm_f32x4_make(fy, fy, fy - 1.0f, fy - 1.0f);
    const v128_t vWx  = wasm_f32x4_make(wx[0], wx[1], wx[0], wx[1]);
    const v128_t vDwx = wasm_f32x4_make(dwx[0], dwx[1], dwx[0], dwx[1]);
    const v128_t vWy  = wasm_f32x4_make(wy[0], wy[0], wy[1], wy[1]);
    const v128_t vDwy = wasm_f32x4_make(dwy[0], dwy[0], dwy[1], dwy[1]);
    const v128_t vWxy  = wasm_f32x4_mul(vWx, vWy);
    const v128_t vDwXy = wasm_f32x4_mul(vDwx, vWy);
    const v128_t vWxDy = wasm_f32x4_mul(vWx, vDwy);

    v128_t accGx = wasm_f32x4_splat(0.0f);
    v128_t accGy = wasm_f32x4_splat(0.0f);
    for (i32 dz = 0; dz <= 1; ++dz) {
        const v128_t vFz = wasm_f32x4_splat(fz - static_cast<float>(dz));
        const v128_t vWz = wasm_f32x4_splat(wz[dz]);
        const v128_t vHz = wasm_i32x4_splat(static_cast<i32>(static_cast<u32>(iz + dz) * 2147483647u));
        v128_t h = wasm_v128_xor(vHxy, vHz);
        h = wasm_i32x4_mul(wasm_v128_xor(h, wasm_u32x4_shr(h, 13)), vMul);
        h = wasm_v128_xor(h, wasm_u32x4_shr(h, 16));
        const float* g0 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 0)) % 12u];
        const float* g1 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 1)) % 12u];
        const float* g2 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 2)) % 12u];
        const float* g3 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 3)) % 12u];
        const v128_t vGx = wasm_f32x4_make(g0[0], g1[0], g2[0], g3[0]);
        const v128_t vGy = wasm_f32x4_make(g0[1], g1[1], g2[1], g3[1]);
        const v128_t vGz = wasm_f32x4_make(g0[2], g1[2], g2[2], g3[2]);
        const v128_t vDot = wasm_f32x4_add(
            wasm_f32x4_add(wasm_f32x4_mul(vGx, vFx), wasm_f32x4_mul(vGy, vFy)),
            wasm_f32x4_mul(vGz, vFz)
        );
        const v128_t vW = wasm_f32x4_mul(vWxy, vWz);
        accGx = wasm_f32x4_add(accGx, wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(vDwXy, vWz), vDot), wasm_f32x4_mul(vW, vGx)));
        accGy = wasm_f32x4_add(accGy, wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(vWxDy, vWz), vDot), wasm_f32x4_mul(vW, vGy)));
    }
    alignas(16) float sx[4], sy[4];
    wasm_v128_store(sx, accGx);
    wasm_v128_store(sy, accGy);
    outGx = (sx[0] + sx[1]) + (sx[2] + sx[3]);
    outGy = (sy[0] + sy[1]) + (sy[2] + sy[3]);
#else
    float gx = 0.0f, gy = 0.0f;
    for (i32 dz = 0; dz <= 1; ++dz) {
        const float fzD = fz - static_cast<float>(dz);
        const float wZ  = wz[dz];
        const u32   hz  = static_cast<u32>(iz + dz) * 2147483647u;
        for (i32 dy = 0; dy <= 1; ++dy) {
            const float fyD = fy - static_cast<float>(dy);
            const float wY  = wy[dy];
            const float dwY = dwy[dy];
            const u32   hyz = (static_cast<u32>(iy + dy) * 668265263u) ^ hz;
            for (i32 dx = 0; dx <= 1; ++dx) {
                u32 h = (static_cast<u32>(ix + dx) * 374761393u) ^ hyz;
                h = (h ^ (h >> 13)) * 1274126177u;
                const float* gr = kGrads[(h ^ (h >> 16)) % 12u];
                const float dotC = gr[0] * (fx - static_cast<float>(dx)) + gr[1] * fyD + gr[2] * fzD;
                const float w    = wx[dx] * wY * wZ;
                gx += dwx[dx] * wY * wZ * dotC + w * gr[0];
                gy += wx[dx] * dwY * wZ * dotC + w * gr[1];
            }
        }
    }
    outGx = gx;
    outGy = gy;
#endif
}

[[nodiscard]] inline float em_perlin3d_grad_z(float x, float y, float z) noexcept {
    static constexpr float kGrads[12][3] = {
        { 1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}, { 1.0f,-1.0f, 0.0f}, {-1.0f,-1.0f, 0.0f},
        { 1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}, { 1.0f, 0.0f,-1.0f}, {-1.0f, 0.0f,-1.0f},
        { 0.0f, 1.0f, 1.0f}, { 0.0f,-1.0f, 1.0f}, { 0.0f, 1.0f,-1.0f}, { 0.0f,-1.0f,-1.0f}
    };
    const i32 ix = static_cast<i32>(std::floor(x));
    const i32 iy = static_cast<i32>(std::floor(y));
    const i32 iz = static_cast<i32>(std::floor(z));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float fz = z - static_cast<float>(iz);

    const float ux  = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    const float uy  = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    const float uz  = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);
    const float duz = 30.0f * fz * fz * (fz * (fz - 2.0f) + 1.0f);

    const float wx[2]  = { 1.0f - ux, ux };
    const float wy[2]  = { 1.0f - uy, uy };
    const float wz[2]  = { 1.0f - uz, uz };
    const float dwz[2] = { -duz,      duz };

#if defined(__wasm_simd128__)
    const u32 hx0 = static_cast<u32>(ix) * 374761393u;
    const u32 hx1 = static_cast<u32>(ix + 1) * 374761393u;
    const u32 hy0 = static_cast<u32>(iy) * 668265263u;
    const u32 hy1 = static_cast<u32>(iy + 1) * 668265263u;
    const v128_t vHxy = wasm_v128_xor(
        wasm_i32x4_make(static_cast<i32>(hx0), static_cast<i32>(hx1), static_cast<i32>(hx0), static_cast<i32>(hx1)),
        wasm_i32x4_make(static_cast<i32>(hy0), static_cast<i32>(hy0), static_cast<i32>(hy1), static_cast<i32>(hy1))
    );
    const v128_t vMul = wasm_i32x4_splat(static_cast<i32>(1274126177u));
    const v128_t vFx  = wasm_f32x4_make(fx, fx - 1.0f, fx, fx - 1.0f);
    const v128_t vFy  = wasm_f32x4_make(fy, fy, fy - 1.0f, fy - 1.0f);
    const v128_t vWxy = wasm_f32x4_mul(
        wasm_f32x4_make(wx[0], wx[1], wx[0], wx[1]),
        wasm_f32x4_make(wy[0], wy[0], wy[1], wy[1])
    );
    v128_t accGz = wasm_f32x4_splat(0.0f);
    for (i32 dz = 0; dz <= 1; ++dz) {
        const v128_t vFz  = wasm_f32x4_splat(fz - static_cast<float>(dz));
        const v128_t vWz  = wasm_f32x4_splat(wz[dz]);
        const v128_t vDwz = wasm_f32x4_splat(dwz[dz]);
        const v128_t vHz  = wasm_i32x4_splat(static_cast<i32>(static_cast<u32>(iz + dz) * 2147483647u));
        v128_t h = wasm_v128_xor(vHxy, vHz);
        h = wasm_i32x4_mul(wasm_v128_xor(h, wasm_u32x4_shr(h, 13)), vMul);
        h = wasm_v128_xor(h, wasm_u32x4_shr(h, 16));
        const float* g0 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 0)) % 12u];
        const float* g1 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 1)) % 12u];
        const float* g2 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 2)) % 12u];
        const float* g3 = kGrads[static_cast<u32>(wasm_i32x4_extract_lane(h, 3)) % 12u];
        const v128_t vGx = wasm_f32x4_make(g0[0], g1[0], g2[0], g3[0]);
        const v128_t vGy = wasm_f32x4_make(g0[1], g1[1], g2[1], g3[1]);
        const v128_t vGz = wasm_f32x4_make(g0[2], g1[2], g2[2], g3[2]);
        const v128_t vDot = wasm_f32x4_add(
            wasm_f32x4_add(wasm_f32x4_mul(vGx, vFx), wasm_f32x4_mul(vGy, vFy)),
            wasm_f32x4_mul(vGz, vFz)
        );
        accGz = wasm_f32x4_add(accGz, wasm_f32x4_add(
            wasm_f32x4_mul(wasm_f32x4_mul(vWxy, vDwz), vDot),
            wasm_f32x4_mul(wasm_f32x4_mul(vWxy, vWz), vGz)
        ));
    }
    alignas(16) float sz[4];
    wasm_v128_store(sz, accGz);
    return (sz[0] + sz[1]) + (sz[2] + sz[3]);
#else
    float gz = 0.0f;
    for (i32 dz = 0; dz <= 1; ++dz) {
        const float fzD = fz - static_cast<float>(dz);
        const float wZ  = wz[dz];
        const float dwZ = dwz[dz];
        const u32   hz  = static_cast<u32>(iz + dz) * 2147483647u;
        for (i32 dy = 0; dy <= 1; ++dy) {
            const float fyD = fy - static_cast<float>(dy);
            const float wY  = wy[dy];
            const u32   hyz = (static_cast<u32>(iy + dy) * 668265263u) ^ hz;
            for (i32 dx = 0; dx <= 1; ++dx) {
                u32 h = (static_cast<u32>(ix + dx) * 374761393u) ^ hyz;
                h = (h ^ (h >> 13)) * 1274126177u;
                const float* gr = kGrads[(h ^ (h >> 16)) % 12u];
                const float dotC = gr[0] * (fx - static_cast<float>(dx)) + gr[1] * fyD + gr[2] * fzD;
                const float wXY  = wx[dx] * wY;
                gz += wXY * dwZ * dotC + (wXY * wZ) * gr[2];
            }
        }
    }
    return gz;
#endif
}

// Exact 3-channel 3D Curl Noise: V = curl(PsiA, PsiB, PsiC) = (dPsiC/dy - dPsiB/dz, dPsiA/dz - dPsiC/dx)
// Exact unit RMS (~1.00), divergence-free, zero closed-eddy trapping (matches Unity NoiseModule High 3D!)
inline void em_curl3d_xy(float x, float y, float z, float& outVx, float& outVy) noexcept {
    float dCx = 0.0f, dCy = 0.0f;
    em_perlin3d_grad_xy(x, y, z, dCx, dCy);
    const float dBz = em_perlin3d_grad_z(x + 31.7f, y + 17.3f, z + 11.9f);
    const float dAz = em_perlin3d_grad_z(x + 73.1f, y + 41.9f, z + 29.3f);
    outVx = dCy - dBz;
    outVy = dAz - dCx;
}

[[nodiscard]] inline float rd_reg(const float* regs, u32 cnt, u16 idx, float defVal) noexcept {
    return (regs && idx != 0xFFFFu && idx < cnt) ? regs[idx] : defVal;
}

} // namespace

// ============================================================================
// 1. PURE C++ PREPASS VM EVALUATOR (0 HEAP ALLOC, HEADLESS-TESTABLE!)
// ============================================================================
u32 graph_eval_prepasses(
    const EffectGraphDesc& g,
    const float* regs,
    u32 regCount,
    u64 bits,
    u32 width,
    u32 height,
    float timeSec,
    float env,
    float* outScratch,
    u32 scratchCap
) noexcept {
    const auto& reg = EffectRegistry::instance();
    const Span<const PrePassDesc> pps = reg.graph_prepasses(g);
    if (pps.empty() || !outScratch || scratchCap == 0u) return 0u;

    const auto& v = vm::VM::get();
    u32 ran = 0u;
    const float wF = static_cast<float>(width);
    const float hF = static_cast<float>(height);

    for (u32 pi = 0u; pi < pps.size(); ++pi) {
        const PrePassDesc& pp = pps[pi];
        if (pp.tapeId == 0u) continue;
        if (pp.condBitIdx < 64u && ((bits >> pp.condBitIdx) & 1ULL) == 0ULL) continue;
        if (pp.scratchOff >= scratchCap) continue;

        vm::Env ve{};
        ve.in[vm::IN_T]    = timeSec;
        ve.in[vm::IN_T_MS] = timeSec * 1000.0f;
        ve.in[vm::IN_W]    = wF;
        ve.in[vm::IN_H]    = hF;
        ve.in[vm::IN_ENV]  = env;
        ve.in[vm::IN_CNT]  = static_cast<float>(pp.loopCount);
        ve.params          = regs;
        ve.paramCount      = regCount;
        ve.outParams       = outScratch + pp.scratchOff;
        ve.outParamCount   = scratchCap - pp.scratchOff;
        ve.bits            = bits;
        ve.scratchIn       = outScratch;
        ve.scratchInCount  = scratchCap;

        const u32 iters = max<u32>(1u, pp.loopCount);
        for (u32 li = 0u; li < iters; ++li) {
            ve.in[vm::IN_IDX] = static_cast<float>(li);
            ve.arrOffset      = li * static_cast<u32>(pp.strideFloats);
            v.exec(pp.tapeId, ve);
        }
        ++ran;
    }
    return ran;
}

// ============================================================================
// 2. STATELESS DETERMINISTIC EMITTER MESH BUILDER (MOTION RIBBON / BILLBOARD / GRID)
// ============================================================================
u32 graph_build_emitter_mesh(
    const EmitterDesc& ed,
    const float* regs,
    u32 regCount,
    u64 bits,
    float timeSec,
    u32 width,
    u32 height,
    float* outVerts5,
    u32 maxVerts,
    float& outOrthoW,
    float& outOrthoH
) noexcept {
    const float wF = static_cast<float>(max(width, 1u));
    const float hF = static_cast<float>(max(height, 1u));
    const float aspectHOverW = hF / wF;
    const float scale = max(rd_reg(regs, regCount, ed.rScale, 1.0f), 0.01f);
    outOrthoW = scale * 10.0f;
    outOrthoH = (aspectHOverW <= 1.0f) ? (outOrthoW * aspectHOverW) : (outOrthoW / aspectHOverW);

    if (!outVerts5 || maxVerts < 6u) return 0u;

    const auto mode = static_cast<EmitterGeomMode>(ed.geomMode);
    if (mode == EmitterGeomMode::GridMesh) {
        const u32 n = clamp<u32>(ed.maxParticles, 1u, 32u);
        u32 vCount = 0u;
        const float invN = 1.0f / static_cast<float>(n);
        for (u32 gy = 0u; gy < n && vCount + 6u <= maxVerts; ++gy) {
            for (u32 gx = 0u; gx < n && vCount + 6u <= maxVerts; ++gx) {
                const float u0 = static_cast<float>(gx) * invN, u1 = static_cast<float>(gx + 1u) * invN;
                const float v0 = static_cast<float>(gy) * invN, v1 = static_cast<float>(gy + 1u) * invN;
                const float x0 = (u0 * 2.0f - 1.0f) * outOrthoW, x1 = (u1 * 2.0f - 1.0f) * outOrthoW;
                const float y0 = (v0 * 2.0f - 1.0f) * outOrthoH, y1 = (v1 * 2.0f - 1.0f) * outOrthoH;
                auto push = [&](float x, float y, float u, float v) noexcept {
                    float* d = outVerts5 + (vCount++) * 5u;
                    d[0] = x; d[1] = y; d[2] = u; d[3] = v; d[4] = 1.0f;
                };
                push(x0, y0, u0, v0); push(x1, y0, u1, v0); push(x1, y1, u1, v1);
                push(x0, y0, u0, v0); push(x1, y1, u1, v1); push(x0, y1, u0, v1);
            }
        }
        return vCount;
    }

    const float rate = rd_reg(regs, regCount, ed.rRate, 15.0f);
    if (rate <= 0.001f) return 0u;

    const float speedScale = rd_reg(regs, regCount, ed.rSpeedScale, 1.0f);
    const float lifeMin    = rd_reg(regs, regCount, ed.rLifeMin, 2.0f);
    const float lifeMax    = rd_reg(regs, regCount, ed.rLifeMax, 5.0f);
    const float sizeMin    = rd_reg(regs, regCount, ed.rSizeMin, 0.2f);
    const float sizeMax    = rd_reg(regs, regCount, ed.rSizeMax, 0.5f);
    const float spdMin     = rd_reg(regs, regCount, ed.rSpeedMin, 1.0f);
    const float spdMax     = rd_reg(regs, regCount, ed.rSpeedMax, 3.0f);
    const float spread     = rd_reg(regs, regCount, ed.rSpread, 0.5f);
    const float dirX       = rd_reg(regs, regCount, ed.rDirX, 0.0f);
    const float radial     = rd_reg(regs, regCount, ed.rRadial, 0.0f);
    const float offsetY    = rd_reg(regs, regCount, ed.rOffsetY, 0.0f);
    const float noiseAmp   = rd_reg(regs, regCount, ed.rNoiseAmp, 0.2f);
    const i32   seed       = static_cast<i32>(std::floor(rd_reg(regs, regCount, ed.rSeed, 1.0f) + 0.5f));
    const bool  prewarm    = ((ed.flags & 1u) != 0u && ed.prewarmBitIdx < 64u)
                             ? (((bits >> ed.prewarmBitIdx) & 1ULL) != 0ULL) : true;

    const float simTime  = timeSec * max(speedScale, 0.0f);
    const float lifeLo   = max(min(lifeMin, lifeMax), 0.1f);
    const float lifeHi   = max(max(lifeMin, lifeMax), lifeLo + 0.01f);
    const float sizeLo   = max(min(sizeMin, sizeMax), 0.01f);
    const float sizeHi   = max(max(sizeMin, sizeMax), sizeLo);
    const float spdLo    = min(spdMin, spdMax);
    const float spdHi    = max(spdMin, spdMax);
    const bool  fixedBox        = (ed.flags & 32u) != 0u && ed.spawnBoxX > 0.0f && ed.spawnBoxY > 0.0f;
    const float spawnSpanX      = fixedBox ? (ed.spawnBoxX * 0.5f) : (outOrthoW * 0.56f);
    const float spawnMidY       = fixedBox ? offsetY : (outOrthoH * 0.20f + offsetY);
    const float spawnSpanY      = fixedBox ? (ed.spawnBoxY * 0.5f) : (outOrthoH * 0.65f);
    const float sizeEnd         = 0.1f + clamp(spread, 0.0f, 1.0f) * 0.3f;

    const float avgLife = 0.5f * (lifeLo + lifeHi);
    const bool  taperTip        = (ed.flags & 2u) != 0u;
    const bool  mitered         = (ed.flags & 4u) != 0u;
    const bool  sizeAffectsLife = (ed.flags & 8u) != 0u;
    const bool  uvAlongX        = (ed.flags & 16u) != 0u;
    const bool  hermiteSize     = (ed.flags & 64u) != 0u;
    const bool  constTrailAlpha = (ed.flags & 128u) != 0u;
    const bool  dirXRandom      = (ed.extraFlags & 1u) != 0u;
    const bool  fixedStepSim    = (ed.extraFlags & 2u) != 0u;
    const bool  useCurlNoise    = (ed.extraFlags & 4u) != 0u;
    const bool  keepTrailOnDeath = (ed.extraFlags & 8u) != 0u;
    const bool  arcLenUV         = (ed.extraFlags & 16u) != 0u;
    const bool  uniformTrailW    = (ed.extraFlags & 32u) != 0u;
    const bool  sortOldestFirst  = (ed.extraFlags & 64u) != 0u;
    const bool  useSpatialNoise  = (ed.noiseScroll > 1e-4f);
    const float spdMod          = (ed.speedModifier > 0.0f) ? ed.speedModifier : 1.0f;
    const float radScale        = ed.radialScale;
    const float wScale          = (ed.widthScale > 0.0f) ? ed.widthScale : 0.36f;
    const float capFrac         = (ed.sizeCapFrac > 0.0f) ? ed.sizeCapFrac : 0.32f;
    const float dtSim           = clamp((ed.simDt > 0.0f) ? ed.simDt : (1.0f / 60.0f), 0.004f, 0.1f);
    const float curlGain        = (ed.curlGain > 0.0f) ? ed.curlGain : 3.5f;
    const float nAmpEff         = noiseAmp * ((ed.noisePosAmt > 0.0f) ? ed.noisePosAmt : 1.0f) * (useCurlNoise ? curlGain : 1.0f);
    const float viewHalfX       = outOrthoW * 0.5f;
    const float viewHalfY       = outOrthoH * 0.5f;

    const float maxExtraTrail   = (keepTrailOnDeath && sizeAffectsLife)
                                  ? (lifeHi * clamp(ed.trailSpanSec * sizeHi * 10.0f * sizeEnd, 0.0f, 0.6f))
                                  : (keepTrailOnDeath ? min(ed.trailSpanSec, 2.0f) : 0.0f);
    const float totalLifeSpan   = lifeHi + maxExtraTrail;
    const bool  useFullPeriod   = fixedBox || keepTrailOnDeath;
    const u32   targetParticles = clamp<u32>(
        static_cast<u32>(std::ceil(rate * (useFullPeriod ? totalLifeSpan : avgLife))),
        1u, min<u32>(ed.maxParticles, 512u)
    );
    const float period = max(static_cast<float>(targetParticles) / rate, totalLifeSpan);
    const float prewarmShift = prewarm ? period : 0.0f;
    constexpr u32 kMaxTrailPts = 192u;
    const u32 histN = clamp<u32>(ed.histSamples, 2u, fixedStepSim ? kMaxTrailPts : 32u);
    const u32 preN  = min<u32>(ed.preSteps, 32u);

    u32 vCount = 0u;
    auto pushV = [&](float x, float y, float u, float v, float a) noexcept {
        float* d = outVerts5 + (vCount++) * 5u;
        d[0] = x; d[1] = y; d[2] = u; d[3] = v; d[4] = a;
    };

    struct ParticleSlot { u32 idx; u32 cycle; float age; float birthOff; };
    ParticleSlot slots[512];
    u32 slotCnt = 0u;
    for (u32 idx = 0u; idx < targetParticles; ++idx) {
        const float birthOff = em_rand(seed, idx, 0u) * period;
        const float rawT = simTime + prewarmShift - birthOff;
        if (rawT < 0.0f) continue;
        const u32 cycle = static_cast<u32>(std::floor(rawT / period));
        const float age = rawT - static_cast<float>(cycle) * period;
        slots[slotCnt++] = { idx, cycle, age, birthOff };
    }
    if (sortOldestFirst && slotCnt > 1u) {
        // Exact Unity ParticleSystemRenderer m_SortMode=0 (oldest first -> newest on top, 0 heap alloc!)
        for (u32 gap = slotCnt >> 1; gap > 0u; gap >>= 1) {
            for (u32 i = gap; i < slotCnt; ++i) {
                const ParticleSlot tmp = slots[i];
                u32 j = i;
                while (j >= gap && slots[j - gap].age < tmp.age) {
                    slots[j] = slots[j - gap];
                    j -= gap;
                }
                slots[j] = tmp;
            }
        }
    }

    for (u32 si = 0u; si < slotCnt; ++si) {
        const u32   idx      = slots[si].idx;
        const u32   cycle    = slots[si].cycle;
        const float age      = slots[si].age;
        const float birthOff = slots[si].birthOff;
        const u32   pid      = idx + cycle * 9973u;

        const float life = lifeLo + em_rand(seed, pid, 1u) * (lifeHi - lifeLo);
        if (!keepTrailOnDeath && age >= life) continue;

        const float startX   = (em_rand(seed, pid, 2u) * 2.0f - 1.0f) * spawnSpanX;
        const float startY   = spawnMidY + (em_rand(seed, pid, 3u) * 2.0f - 1.0f) * spawnSpanY;
        const float startSz  = sizeLo + em_rand(seed, pid, 4u) * (sizeHi - sizeLo);
        const float startSpd = spdLo  + em_rand(seed, pid, 5u) * (spdHi  - spdLo);
        const float phaseN   = em_rand(seed, pid, 6u) * 100.0f;
        const float velYAdd  = (ed.velYMin != 0.0f || ed.velYMax != 0.0f)
                               ? (ed.velYMin + em_rand(seed, pid, 7u) * (ed.velYMax - ed.velYMin))
                               : 0.0f;
        const float initVx   = dirXRandom ? (em_rand(seed, pid, 8u) * dirX) : (dirX * 0.6f);
        const float initVy   = -startSpd + velYAdd;

        // Bit-identical world birth timestamp across every frame of this particle's cycle (0 ULP drift!)
        const float birthWorldT = static_cast<float>(cycle) * period + birthOff - prewarmShift;
        const float tHead = keepTrailOnDeath ? min(age, life) : age;

        const float ageNorm = clamp(age / life, 0.0f, 1.0f);
        float lifeAlpha = 1.0f;
        if (ed.fadeInFrac > 1e-4f && ageNorm < ed.fadeInFrac) {
            lifeAlpha = ageNorm / ed.fadeInFrac;
        } else if (ed.fadeOutFrac > 1e-4f && ageNorm > (1.0f - ed.fadeOutFrac)) {
            lifeAlpha = (1.0f - ageNorm) / ed.fadeOutFrac;
        }
        lifeAlpha = clamp(lifeAlpha, 0.0f, 1.0f);
        if (lifeAlpha <= 1e-4f) continue;

        auto eval_size_at = [&](float tAge) noexcept -> float {
            const float an = clamp(tAge / life, 0.0f, 1.0f);
            float lsz = 0.0f;
            if (hermiteSize) {
                const float u2 = an * an;
                const float u3 = u2 * an;
                const float hVal = (u3 - 2.0f * u2 + an) * ed.sizeSlope0
                                 + (-2.0f * u3 + 3.0f * u2) * sizeEnd
                                 + (u3 - u2) * ed.sizeSlope1;
                lsz = max(hVal, 0.004f);
            } else {
                lsz = max(an * sizeEnd, 0.04f);
            }
            return startSz * 10.0f * lsz;
        };

        const float curSize  = eval_size_at(tHead);
        const float beadDiam = min(curSize, outOrthoH * capFrac);

        float t0 = 0.0f;
        if (sizeAffectsLife) {
            // Exact Unity TrailModule (sizeAffectsLifetime=true): point dropped at t_h dies at t_h + life * trailSpanSec * size(t_h).
            const float headDeathT = tHead + life * ed.trailSpanSec * curSize;
            if (headDeathT <= age) continue; // Post-death trail has completely evaporated
            float lo = 0.0f, hi = tHead;
            for (u32 it = 0u; it < 10u; ++it) {
                const float mid = 0.5f * (lo + hi);
                const float deathT = mid + life * ed.trailSpanSec * eval_size_at(mid);
                if (deathT < age) lo = mid; else hi = mid;
            }
            t0 = hi;
            if (!fixedStepSim && (tHead - t0 < 0.015f)) t0 = max(0.0f, tHead - 0.015f);
        } else {
            const float trailSpan = max(ed.trailSpanSec, 0.05f) * max(1.0f, life * 0.25f);
            if (age - tHead >= trailSpan) continue;
            t0 = max(0.0f, age - trailSpan);
        }
        if (tHead - t0 < 1e-4f) continue;

        auto step_pos = [&](float& px, float& py, float tCur, float dt) noexcept {
            const float radLen = std::sqrt(px * px + py * py) + 0.001f;
            const float rx = (px / radLen) * radial * radScale;
            const float ry = (py / radLen) * radial * radScale;
            float nx = 0.0f, ny = 0.0f;
            if (nAmpEff > 1e-5f) {
                if (useCurlNoise) {
                    // Exact 3-channel 3D Perlin Curl Noise (matches Unity NoiseModule High 3D!)
                    float cx = 0.0f, cy = 0.0f;
                    const float nz = (birthWorldT + tCur) * ed.noiseScroll;
                    em_curl3d_xy(px * ed.noiseFreq, py * ed.noiseFreq, nz, cx, cy);
                    nx = cx * nAmpEff * ed.noiseXWeight;
                    ny = cy * nAmpEff * ed.noiseYWeight;
                } else if (useSpatialNoise) {
                    const float nScroll = (birthWorldT + tCur) * ed.noiseScroll;
                    nx = em_noise2d(px * ed.noiseFreq + nScroll, py * ed.noiseFreq + 13.7f) * nAmpEff * ed.noiseXWeight;
                    ny = em_noise2d(px * ed.noiseFreq + 51.3f,   py * ed.noiseFreq + nScroll) * nAmpEff * ed.noiseYWeight;
                } else {
                    nx = em_noise1d(phaseN + tCur * ed.noiseFreq + py * 0.12f) * nAmpEff * ed.noiseXWeight;
                    ny = em_noise1d(phaseN + 37.3f + tCur * (ed.noiseFreq * 0.7f)) * nAmpEff * ed.noiseYWeight;
                }
            }
            px += ((initVx + rx) * spdMod + nx) * dt;
            py += ((initVy + ry) * spdMod + ny) * dt;
        };

        if (mode == EmitterGeomMode::BillboardQuad) {
            float px = startX, py = startY;
            if (fixedStepSim) {
                const u32 kHead = static_cast<u32>(std::floor(tHead / dtSim));
                for (u32 k = 0u; k < kHead; ++k) step_pos(px, py, static_cast<float>(k) * dtSim, dtSim);
                const float rem = tHead - static_cast<float>(kHead) * dtSim;
                if (rem > 1e-5f) step_pos(px, py, static_cast<float>(kHead) * dtSim, rem);
            } else {
                const float dtSample = (tHead - t0) / static_cast<float>(histN - 1u);
                if (t0 > 0.0001f && preN > 0u) {
                    const float preDt = t0 / static_cast<float>(preN);
                    for (u32 s = 0u; s < preN; ++s) step_pos(px, py, static_cast<float>(s) * preDt, preDt);
                }
                for (u32 s = 1u; s < histN; ++s) step_pos(px, py, t0 + static_cast<float>(s - 1u) * dtSample, dtSample);
            }
            const float halfSz = max(beadDiam * 0.5f, 0.04f);
            if (px + halfSz < -viewHalfX || px - halfSz > viewHalfX ||
                py + halfSz < -viewHalfY || py - halfSz > viewHalfY) continue;
            if (vCount + 6u > maxVerts) break;
            pushV(px - halfSz, py - halfSz, 0.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py - halfSz, 1.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py + halfSz, 1.0f, 1.0f, lifeAlpha);
            pushV(px - halfSz, py - halfSz, 0.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py + halfSz, 1.0f, 1.0f, lifeAlpha);
            pushV(px - halfSz, py + halfSz, 0.0f, 1.0f, lifeAlpha);
            continue;
        }

        // MotionRibbon mode: collect polyline vertices (hX, hY, hT)
        float hX[kMaxTrailPts], hY[kMaxTrailPts], hT[kMaxTrailPts];
        u32 ptCnt = 0u;
        float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
        auto pushPt = [&](float x, float y, float t) noexcept {
            hX[ptCnt] = x; hY[ptCnt] = y; hT[ptCnt] = t;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            ++ptCnt;
        };

        if (fixedStepSim) {
            // Exact constant-dt simulation: EVERY interior trail vertex k sits on a bit-identical fixed grid
            // across frames (0.000 px body shift!). Only tail glides along [kTail..kTail+1] & head extends forward.
            const float halfBaseWCull = max(beadDiam * wScale, 0.015f);
            const float downBoundY    = -viewHalfY - halfBaseWCull - 1.5f;
            const bool  strictlyDown  = (radial * radScale >= 0.0f) &&
                                        ((initVy * spdMod + nAmpEff * ed.noiseYWeight * 3.0f) < 0.0f);
            // Exact 0-error early reject: particle spawned below bottom frustum & strictly moving downward can never enter view!
            if (strictlyDown && startY < downBoundY) continue;

            const float maxParticleSpan = life * clamp(ed.trailSpanSec * startSz * 10.0f * sizeEnd, 0.1f, 2.0f);
            const u32 recStride = max<u32>(2u, static_cast<u32>(std::ceil(maxParticleSpan / (dtSim * static_cast<float>(histN - 3u)))));
            const u32 kHead = static_cast<u32>(std::floor(tHead / dtSim));
            float px = startX, py = startY;
            bool tailRec = false;
            bool exitedBottom = false;
            if (t0 <= 1e-5f) {
                pushPt(px, py, 0.0f);
                tailRec = true;
            }
            for (u32 k = 1u; k <= kHead; ++k) {
                const float prevX = px, prevY = py;
                const float prevT = static_cast<float>(k - 1u) * dtSim;
                step_pos(px, py, prevT, dtSim);
                const float tCur = static_cast<float>(k) * dtSim;
                if (!tailRec && tCur >= t0) {
                    const float f = clamp((t0 - prevT) / dtSim, 0.0f, 1.0f);
                    pushPt(prevX + (px - prevX) * f, prevY + (py - prevY) * f, t0);
                    tailRec = true;
                }
                if (tailRec && (k % recStride) == 0u && tCur > t0 + 1e-4f && ptCnt + 1u < histN) {
                    const float dx = px - hX[ptCnt - 1u], dy = py - hY[ptCnt - 1u];
                    if (dx * dx + dy * dy > 1e-8f) pushPt(px, py, tCur);
                }
                // Exact 0-error early exit: once both tail and current head are below bottom frustum & strictly falling!
                if (strictlyDown && tailRec && maxY < downBoundY && py < downBoundY) {
                    exitedBottom = true;
                    break;
                }
            }
            if (exitedBottom) continue;
            const float prevX = px, prevY = py;
            const float prevT = static_cast<float>(kHead) * dtSim;
            const float rem = tHead - prevT;
            if (rem > 1e-5f) step_pos(px, py, prevT, rem);
            if (!tailRec) {
                const float f = (rem > 1e-5f) ? clamp((t0 - prevT) / rem, 0.0f, 1.0f) : 0.0f;
                pushPt(prevX + (px - prevX) * f, prevY + (py - prevY) * f, t0);
                tailRec = true;
            }
            if (ptCnt < histN) {
                const float dx = px - hX[ptCnt - 1u], dy = py - hY[ptCnt - 1u];
                if (dx * dx + dy * dy > 1e-8f) pushPt(px, py, tHead);
            }
        } else {
            const float dtSample = (tHead - t0) / static_cast<float>(histN - 1u);
            float px = startX, py = startY;
            if (t0 > 0.0001f && preN > 0u) {
                const float preDt = t0 / static_cast<float>(preN);
                float tCur = 0.0f;
                for (u32 s = 0u; s < preN; ++s) {
                    step_pos(px, py, tCur, preDt);
                    tCur += preDt;
                }
            }
            pushPt(px, py, t0);
            float tCur = t0;
            for (u32 s = 1u; s < histN; ++s) {
                step_pos(px, py, tCur, dtSample);
                tCur += dtSample;
                pushPt(px, py, tCur);
            }
        }

        if (ptCnt < 2u) continue;

        const float halfBaseW = max(beadDiam * wScale, 0.015f);
        // Frustum cull completely off-screen ribbons (0 wasted VBO vertices!)
        if (maxX + halfBaseW < -viewHalfX || minX - halfBaseW > viewHalfX ||
            maxY + halfBaseW < -viewHalfY || minY - halfBaseW > viewHalfY) {
            continue;
        }
        if (vCount + (ptCnt - 1u) * 6u > maxVerts) break;

        // Precompute unit segment tangents & cumulative arc lengths (invariant to fractional tail/head lengths!)
        float segTx[kMaxTrailPts], segTy[kMaxTrailPts], cumLen[kMaxTrailPts];
        cumLen[0] = 0.0f;
        for (u32 s = 0u; s + 1u < ptCnt; ++s) {
            const float dx = hX[s + 1u] - hX[s];
            const float dy = hY[s + 1u] - hY[s];
            const float len = std::sqrt(dx * dx + dy * dy);
            cumLen[s + 1u] = cumLen[s] + len;
            if (len > 1e-5f) {
                segTx[s] = dx / len;
                segTy[s] = dy / len;
            } else {
                segTx[s] = (s > 0u) ? segTx[s - 1u] : 0.0f;
                segTy[s] = (s > 0u) ? segTy[s - 1u] : -1.0f;
            }
        }
        const float totalLen = cumLen[ptCnt - 1u];
        if (totalLen < 1e-5f) continue;
        const float invTotalLen = 1.0f / totalLen;

        float nX[kMaxTrailPts], nY[kMaxTrailPts];
        if (mitered) {
            for (u32 s = 0u; s < ptCnt; ++s) {
                float tx, ty;
                if (s == 0u) {
                    tx = segTx[0]; ty = segTy[0];
                } else if (s + 1u == ptCnt) {
                    tx = segTx[ptCnt - 2u]; ty = segTy[ptCnt - 2u];
                } else {
                    // Angle-bisector unit-tangent average: 100% invariant to adjacent fractional segment length!
                    tx = segTx[s - 1u] + segTx[s];
                    ty = segTy[s - 1u] + segTy[s];
                    const float tl = std::sqrt(tx * tx + ty * ty);
                    if (tl > 1e-4f) { tx /= tl; ty /= tl; }
                    else { tx = segTx[s]; ty = segTy[s]; }
                }
                nX[s] = -ty;
                nY[s] =  tx;
            }
        }

        const float invSegs = 1.0f / static_cast<float>(ptCnt - 1u);
        for (u32 s = 0u; s + 1u < ptCnt; ++s) {
            const float frac0 = arcLenUV ? (cumLen[s]      * invTotalLen) : (static_cast<float>(s)      * invSegs);
            const float frac1 = arcLenUV ? (cumLen[s + 1u] * invTotalLen) : (static_cast<float>(s + 1u) * invSegs);

            const float nx0 = mitered ? nX[s]      : -segTy[s];
            const float ny0 = mitered ? nY[s]      :  segTx[s];
            const float nx1 = mitered ? nX[s + 1u] : -segTy[s];
            const float ny1 = mitered ? nY[s + 1u] :  segTx[s];

            float w0, w1;
            if (uniformTrailW) {
                // Exact Unity TrailModule (sizeAffectsWidth=true, widthOverTrail=1.0): uniform current particle size!
                w0 = w1 = max(beadDiam * wScale, 0.012f);
            } else if (sizeAffectsLife && hermiteSize) {
                const float sz0 = min(eval_size_at(hT[s]),      outOrthoH * capFrac);
                const float sz1 = min(eval_size_at(hT[s + 1u]), outOrthoH * capFrac);
                w0 = max(sz0 * wScale, 0.012f);
                w1 = max(sz1 * wScale, 0.012f);
            } else {
                w0 = halfBaseW * (taperTip ? (0.35f + 0.65f * frac0) : 1.0f);
                w1 = halfBaseW * (taperTip ? (0.35f + 0.65f * frac1) : 1.0f);
            }
            const float a0 = constTrailAlpha ? lifeAlpha : (lifeAlpha * clamp(frac0 * 1.15f, 0.0f, 1.0f));
            const float a1 = constTrailAlpha ? lifeAlpha : (lifeAlpha * clamp(frac1 * 1.15f, 0.0f, 1.0f));

            const float l0x = hX[s] - nx0 * w0, l0y = hY[s] - ny0 * w0;
            const float r0x = hX[s] + nx0 * w0, r0y = hY[s] + ny0 * w0;
            const float l1x = hX[s + 1u] - nx1 * w1, l1y = hY[s + 1u] - ny1 * w1;
            const float r1x = hX[s + 1u] + nx1 * w1, r1y = hY[s + 1u] + ny1 * w1;

            if (uvAlongX) {
                // Unity TrailModule.Stretch: UV.x = along length (1 at tail -> 0 at head), UV.y = across width (0..1)
                const float u0 = 1.0f - frac0;
                const float u1 = 1.0f - frac1;
                pushV(l0x, l0y, u0, 0.0f, a0);
                pushV(r0x, r0y, u0, 1.0f, a0);
                pushV(r1x, r1y, u1, 1.0f, a1);
                pushV(l0x, l0y, u0, 0.0f, a0);
                pushV(r1x, r1y, u1, 1.0f, a1);
                pushV(l1x, l1y, u1, 0.0f, a1);
            } else {
                pushV(l0x, l0y, 0.0f, frac0, a0);
                pushV(r0x, r0y, 1.0f, frac0, a0);
                pushV(r1x, r1y, 1.0f, frac1, a1);
                pushV(l0x, l0y, 0.0f, frac0, a0);
                pushV(r1x, r1y, 1.0f, frac1, a1);
                pushV(l1x, l1y, 0.0f, frac1, a1);
            }
        }
    }
    return vCount;
}

#if defined(__EMSCRIPTEN__)
// ============================================================================
// 3. ANONYMOUS WEBGL2 GRAPH EXECUTOR, SHARED RT POOL & PROGRAM CACHE
// ============================================================================
namespace {

static constexpr const char* kGraphPassthroughFS = R"(#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() { outColor = texture(u_tex, v_uv); }
)";

void ensure_graph_gl(GraphGpu& gpu, render::StateManager& gpuState) noexcept {
    if (gpu.inited) return;
    glGenVertexArrays(1, &gpu.fsVao);
    glGenVertexArrays(1, &gpu.emVao);
    glGenBuffers(1, &gpu.emVbo);
    glBindVertexArray(gpu.emVao);
    glBindBuffer(GL_ARRAY_BUFFER, gpu.emVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(GRAPH_MAX_EMITTER_VERTS * 5u * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(0));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(2 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(4 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    gpuState.currentVao = 0u;

    gpu.progPassthrough = link_effect_program(kQuadVS, kGraphPassthroughFS);
    if (gpu.progPassthrough) {
        gpuState.use_program(gpu.progPassthrough);
        const GLint l = glGetUniformLocation(gpu.progPassthrough, "u_tex");
        if (l >= 0) glUniform1i(l, 0);
    }
    gpu.inited = true;
}

void draw_fs_tri(GraphGpu& gpu, render::StateManager& gpuState) noexcept {
    gpuState.bind_vao(gpu.fsVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

// Acquire a transient FBO from this Render's RtPool (aliased across ALL effects!)
GraphPoolRt* pool_acquire_rt(
    GraphGpu& gpu, render::StateManager& gpuState,
    u32 w, u32 h, u8 wantFmt, u8 fw, GLuint restoreFbo, u32 restoreW, u32 restoreH
) noexcept {
    w = max(1u, w);
    h = max(1u, h);
    const u8 effFmt = (wantFmt == static_cast<u8>(RtFormat::RGBA16F) && (arch::kIsMobile || gpu.rgba16fOk == 0))
                      ? static_cast<u8>(RtFormat::RGBA8) : wantFmt;

    // 1. Exact free match (0 GL allocations!)
    for (u32 i = 0u; i < GRAPH_MAX_POOL_RTS; ++i) {
        GraphPoolRt& r = gpu.rtPool[i];
        if (!r.inUse && r.fbo != 0u && r.w == w && r.h == h && r.fmt == effFmt && r.fw == fw) {
            r.inUse = true;
            return &r;
        }
    }
    // 2. Empty slot or steal first unused slot
    GraphPoolRt* slot = nullptr;
    for (u32 i = 0u; i < GRAPH_MAX_POOL_RTS; ++i) {
        if (!gpu.rtPool[i].inUse && gpu.rtPool[i].fbo == 0u) { slot = &gpu.rtPool[i]; break; }
    }
    if (!slot) {
        for (u32 i = 0u; i < GRAPH_MAX_POOL_RTS; ++i) {
            if (!gpu.rtPool[i].inUse) { slot = &gpu.rtPool[i]; break; }
        }
    }
    if (!slot) return nullptr;

    if (slot->fbo == 0u) glGenFramebuffers(1, &slot->fbo);
    if (slot->tex == 0u) glGenTextures(1, &slot->tex);

    auto alloc = [&](GLenum iFmt, GLenum fmt, GLenum type) noexcept -> bool {
        gpuState.bind_texture<0>(slot->tex);
        glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(iFmt), static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, fmt, type, nullptr);
        const GLint flt = (fw & 1u) ? GL_NEAREST : GL_LINEAR;
        const GLint wrp = (fw & 2u) ? GL_REPEAT : GL_CLAMP_TO_EDGE;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, flt);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, flt);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrp);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrp);
        gpuState.bind_framebuffer(slot->fbo, w, h);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, slot->tex, 0);
        return (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    };

    u8 actualFmt = effFmt;
    bool ok = false;
    if (effFmt == static_cast<u8>(RtFormat::RGBA16F)) {
        ok = alloc(GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT);
        if (gpu.rgba16fOk < 0) gpu.rgba16fOk = ok ? 1 : 0;
        if (!ok) { actualFmt = static_cast<u8>(RtFormat::RGBA8); ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE); }
    } else if (effFmt == static_cast<u8>(RtFormat::R8)) {
        ok = alloc(GL_R8, GL_RED, GL_UNSIGNED_BYTE);
        if (!ok) { actualFmt = static_cast<u8>(RtFormat::RGBA8); ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE); }
    } else {
        ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    }

    slot->w = w; slot->h = h; slot->fmt = actualFmt; slot->fw = fw; slot->inUse = true;
    gpuState.bind_texture<0>(0);
    gpuState.bind_framebuffer(restoreFbo, restoreW, restoreH);
    return ok ? slot : nullptr;
}

GLuint ensure_bundle_asset_tex(render::StateManager& gpuState, EffectRegistry& reg, BundleAsset* asset) noexcept {
    if (!asset) return 0u;
    if (asset->glTexId != 0u) return asset->glTexId;
    AlignedPtr<u8[]> rgba;
    u32 iw = 0u, ih = 0u;
    if (!reg.decode_asset_rgba(*asset, rgba, iw, ih) || !rgba || iw == 0u || ih == 0u) return 0u;

    GLuint tex = 0u;
    glGenTextures(1, &tex);
    if (!tex) return 0u;
    gpuState.bind_texture<0>(tex);
    gpuState.set_unpack_state(false, false, 4, 0);
    const GLint flt = (asset->filterMode == 1u) ? GL_NEAREST : GL_LINEAR;
    const GLint wrp = (asset->wrapMode == 1u) ? GL_REPEAT : GL_CLAMP_TO_EDGE;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, flt);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, flt);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrp);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrp);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(iw), static_cast<GLsizei>(ih),
                 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.get());
    gpuState.bind_texture<0>(0);
    asset->width   = iw;
    asset->height  = ih;
    asset->glTexId = tex;
    asset->flags  |= 2u;
    // rgba frees immediately on scope exit; compressed PNG stays in registry for instant context-loss recovery!
    return tex;
}

u32 eval_spec_mask(const EffectRegistry& reg, const PassNode& pn, const float* regs, u32 regCnt, const float* scratch, u64 bits) noexcept {
    using SpecCondFn = bool (*)(const SpecRule&, const float*, u32, const float*, u64) noexcept;
    static constexpr MultiArray<SpecCondFn, 4> kSpecCondLut = {{
        // 0: BitSet
        [](const SpecRule& sr, const float*, u32, const float*, u64 b) noexcept -> bool {
            return (sr.srcIdx < 64u) && (((b >> sr.srcIdx) & 1ULL) != 0ULL);
        },
        // 1: ScratchGtEps
        [](const SpecRule& sr, const float*, u32, const float* sc, u64) noexcept -> bool {
            return sc[sr.srcIdx] > sr.cmpVal;
        },
        // 2: RegGtAndRegEq
        [](const SpecRule& sr, const float* r, u32 rc, const float*, u64) noexcept -> bool {
            return (r && sr.srcIdx < rc && sr.auxIdx < rc) &&
                   (r[sr.srcIdx] > sr.cmpVal) && (std::fabs(r[sr.auxIdx]) < 0.5f);
        },
        // 3: RegGt
        [](const SpecRule& sr, const float* r, u32 rc, const float*, u64) noexcept -> bool {
            return (r && sr.srcIdx < rc) && (r[sr.srcIdx] > sr.cmpVal);
        }
    }};
    const Span<const SpecRule> rules = reg.pass_specs(pn);
    u32 mask = 0u;
    for (u32 i = 0u; i < rules.size(); ++i) {
        const SpecRule& sr = rules[i];
        const u32 ck = sr.condKind;
        const bool active = (ck < 4u) && kSpecCondLut[ck](sr, regs, regCnt, scratch, bits);
        mask |= (static_cast<u32>(active) << sr.bitPos);
    }
    return mask;
}

GraphProgEntry* get_or_link_pass_prog(
    GraphGpu& gpu, render::StateManager& gpuState,
    const EffectRegistry& reg, const EffectSchema& sc, const PassNode& pn, u32 specMask
) noexcept {
    u64 key = hash_mix64(static_cast<u64>(sc.schemaId) | (static_cast<u64>(sc.schemaRevision) << 16),
                         static_cast<u64>(pn.fsPassIdx) | (static_cast<u64>(pn.vsPassIdx) << 16) |
                         (static_cast<u64>(specMask) << 32));
    if (key == 0ULL) key = 1ULL;

    u32 idx = static_cast<u32>(key) & (GRAPH_MAX_PROGS - 1u);
    for (u32 p = 0u; p < GRAPH_MAX_PROGS; ++p) {
        GraphProgEntry& e = gpu.progs[idx];
        if (e.key == key && e.prog != 0u) return &e;
        if (e.key == 0ULL) break;
        idx = (idx + 1u) & (GRAPH_MAX_PROGS - 1u);
    }

    const Span<const char> fsSpan = reg.pass_source_by_index(pn.fsPassIdx);
    if (fsSpan.empty()) return nullptr;
    const char* vsSrc = kQuadVS;
    if (pn.vsPassIdx != 0xFFFFu) {
        const Span<const char> vsSpan = reg.pass_source_by_index(pn.vsPassIdx);
        if (!vsSpan.empty()) vsSrc = vsSpan.data();
    }

    const char* fsSrc = fsSpan.data();
    const Span<const SpecRule> rules = reg.pass_specs(pn);
    if (!rules.empty()) {
        // Strip leading `#version 300 es\n` if present, then prepend `#version 300 es` + `#define` list!
        const char* body = fsSpan.data();
        usize bodyLen = fsSpan.size();
        if (bodyLen >= 15u && std::strncmp(body, "#version 300 es", 15u) == 0) {
            const char* nl = std::strchr(body, '\n');
            if (nl) {
                const usize skip = static_cast<usize>((nl + 1) - body);
                body += skip; bodyLen -= skip;
            }
        }
        constexpr u32 kSpecHdrCap = 1024u;
        gpu.specScratch.ensure_capacity(bodyLen + kSpecHdrCap + 1u);
        char* const specPtr = gpu.specScratch.data();
        if (!specPtr) return nullptr;
        u32 off = 0u;
        {
            const int nw = std::snprintf(specPtr, kSpecHdrCap, "#version 300 es\n");
            if (nw > 0) off = std::min<u32>(static_cast<u32>(nw), kSpecHdrCap - 1u);
        }
        for (u32 i = 0u; i < rules.size() && off + 1u < kSpecHdrCap; ++i) {
            const char* macro = reg.name_at(rules[i].defineNameOff);
            const u32 val = ((specMask >> rules[i].bitPos) & 1u);
            const u32 rem = kSpecHdrCap - off;
            const int nw = std::snprintf(specPtr + off, rem, "#define %s %u\n", macro, val);
            if (nw > 0) off += std::min<u32>(static_cast<u32>(nw), rem - 1u);
        }
        std::memcpy(specPtr + off, body, bodyLen);
        specPtr[off + bodyLen] = '\0';
        fsSrc = specPtr;
    }

    const GLuint prog = link_effect_program(vsSrc, fsSrc);
    if (!prog) return nullptr;

    // Bind sampler uniforms & cache UniformBind locations ONCE!
    gpuState.use_program(prog);
    for (u32 u = 0u; u < 4u; ++u) {
        if (pn.samplerNames[u] != 0u) {
            const GLint sLoc = glGetUniformLocation(prog, reg.name_at(pn.samplerNames[u]));
            if (sLoc >= 0) glUniform1i(sLoc, static_cast<GLint>(u));
        }
    }

    GraphProgEntry& dst = gpu.progs[idx];
    if (dst.prog != 0u) glDeleteProgram(dst.prog);
    dst.key = key;
    dst.prog = prog;
    const Span<const UniformBind> binds = reg.pass_uniforms(pn);
    for (u32 b = 0u; b < GRAPH_MAX_PASS_BINDS; ++b) {
        dst.locs[b] = (b < binds.size()) ? static_cast<i16>(glGetUniformLocation(prog, reg.name_at(binds[b].nameOff))) : -1;
    }
    return &dst;
}

bool eval_pass_cond(const PassNode& pn, const float* regs, u32 regCnt, const float* scratch, u64 bits) noexcept {
    using PassCondFn = bool (*)(const PassNode&, const float*, u32, const float*, u64) noexcept;
    static constexpr MultiArray<PassCondFn, 5> kPassCondLut = {{
        // 0: Always
        [](const PassNode&, const float*, u32, const float*, u64) noexcept -> bool { return true; },
        // 1: BitSet
        [](const PassNode& p, const float*, u32, const float*, u64 b) noexcept -> bool {
            return (p.condSrc < 64u) && (((b >> p.condSrc) & 1ULL) != 0ULL);
        },
        // 2: ScratchGtEps
        [](const PassNode& p, const float*, u32, const float* sc, u64) noexcept -> bool {
            return sc[p.condSrc] >= 0.0001f;
        },
        // 3: AnyBitsOrRegGtOrBitClear
        [](const PassNode& p, const float* r, u32 rc, const float*, u64 b) noexcept -> bool {
            if ((static_cast<u32>(b) & p.condMask) != 0u) return true;
            if (p.condSrc != 0xFFu && r && p.condSrc < rc && r[p.condSrc] > 0.0005f) return true;
            return (p.altCondBit < 64u && ((b >> p.altCondBit) & 1ULL) == 0ULL);
        },
        // 4: BitClear
        [](const PassNode& p, const float*, u32, const float*, u64 b) noexcept -> bool {
            return (p.condSrc >= 64u) || (((b >> p.condSrc) & 1ULL) == 0ULL);
        }
    }};
    const u32 ck = pn.condKind;
    return (ck < 5u) ? kPassCondLut[ck](pn, regs, regCnt, scratch, bits) : true;
}

} // namespace

void graph_exec_init(GraphGpu& gpu, render::StateManager& gpuState) noexcept {
    ensure_graph_gl(gpu, gpuState);
}

void graph_exec_release_targets(GraphGpu& gpu) noexcept {
    for (u32 i = 0u; i < GRAPH_MAX_POOL_RTS; ++i) {
        GraphPoolRt& r = gpu.rtPool[i];
        if (r.fbo != 0u) { glDeleteFramebuffers(1, &r.fbo); r.fbo = 0u; }
        if (r.tex != 0u) { glDeleteTextures(1, &r.tex);     r.tex = 0u; }
        r.w = 0u; r.h = 0u; r.inUse = false;
    }
    EffectRegistry::instance().reset_all_asset_gl_handles();
}

void graph_exec_run(
    GraphGpu& gpu,
    render::StateManager& gpuState,
    const Plan& plan,
    const Epoch& epoch,
    GLuint inTex,
    const effect_catalog::FxArena* fxArena
) noexcept {
    ensure_graph_gl(gpu, gpuState);
    if (epoch.stageCount == 0u || epoch.width == 0u || epoch.height == 0u) return;

    auto& reg = EffectRegistry::instance();
    const Stage& st = plan.stages[epoch.stageBegin];
    const EffectSchema* sc = reg.get_schema(st.schemaId);
    const GLuint outFbo  = (gpuState.currentFbo == 0xFFFFFFFFu) ? 0u : gpuState.currentFbo;
    const GLuint quadVao = gpuState.currentVao;
    const u32 w = epoch.width, h = epoch.height;

    const EffectGraphDesc* g = (sc && sc->graphId != 0u) ? reg.get_graph(sc->graphId) : nullptr;
    if (!g) {
        // Fallback passthrough while .zip is still fetching
        if (gpu.progPassthrough) {
            gpuState.bind_framebuffer(outFbo, w, h);
            gpuState.use_program(gpu.progPassthrough);
            gpuState.bind_texture<0>(inTex);
            gpuState.bind_vao(quadVao);
        }
        return;
    }

    // 1. Read instance regs & bitSlab directly (zero hardcode, supports keyframed EffectArena!)
    const float* tapeBase = plan.paramTape.data() + ((static_cast<u32>(epoch.tapeVec4Begin) + static_cast<u32>(st.tapeVec4Offset)) * 4u);
    const float* regs = tapeBase + 4u;
    u32 regCnt = (st.tapeVec4Count > 1u) ? (static_cast<u32>(st.tapeVec4Count - 1u) * 4u) : 0u;
    u64 bits = g->defaultBits;
    if (fxArena && st.instanceSlot != INVALID_U16 && st.instanceSlot < fxArena->instanceCount) {
        const auto& fx = fxArena->item(st.instanceSlot);
        if (fx.floats() > 0u) {
            regs   = fxArena->regSlab.data() + fx.roff();
            regCnt = fx.floats();
        }
        bits = fxArena->get_bits(st.instanceSlot);
    }

    const float timeSec = epoch.geomTimeSec;
    const float env     = clamp(epoch.geomEnv, 0.0f, 1.0f);
    const float wF = static_cast<float>(w), hF = static_cast<float>(h);
    const float vpRatioX = (wF >= hF) ? (wF / max(hF, 1.0f)) : 1.0f;
    const float vpRatioY = (wF >= hF) ? 1.0f : (hF / max(wF, 1.0f));

    // 2. Run all frame-level PrePassVM tapes once into stack FrameScratch
    alignas(16) float scratch[GRAPH_FRAME_SCRATCH_FLOATS]{};
    graph_eval_prepasses(*g, regs, regCnt, bits, w, h, timeSec, env, scratch, GRAPH_FRAME_SCRATCH_FLOATS);

    // 3. Per-frame virtual RT table (up to 16 single RTs + 8 mip slots for 1 mip chain)
    GraphPoolRt* virtRts[16]{};
    GraphPoolRt* mipRts[8]{};
    u32 mipW[8]{}, mipH[8]{};
    {
        u32 mw = max(1u, w >> 1u), mh = max(1u, h >> 1u);
        for (u32 m = 0u; m < 8u; ++m) { mipW[m] = mw; mipH[m] = mh; mw = max(1u, mw >> 1u); mh = max(1u, mh >> 1u); }
    }

    const Span<const RtDecl> rtDecls = reg.graph_rts(*g);
    const Span<const PassNode> passes = reg.graph_passes(*g);
    const Span<const EmitterDesc> emitters = reg.graph_emitters(*g);

    GLuint prevOutTex = inTex;
    u32 lastEmVerts = 0u;
    float lastOrthoW = 10.0f, lastOrthoH = 10.0f;
    bool boundFinalPass = false;

    auto resolve_rt = [&](u8 rtId, i32 mipIdx, u8 refWOverride, u8 refHOverride, i32 loopI) noexcept -> GraphPoolRt* {
        if (rtId >= rtDecls.size()) return nullptr;
        const RtDecl& rd = rtDecls[rtId];
        const auto sm = static_cast<RtSizeMode>(rd.sizeMode);
        if (sm == RtSizeMode::MipChain) {
            const u32 m = static_cast<u32>(clamp<i32>(mipIdx, 0, 7));
            if (!mipRts[m]) mipRts[m] = pool_acquire_rt(gpu, gpuState, mipW[m], mipH[m], rd.format, rd.filterWrap, outFbo, w, h);
            return mipRts[m];
        }
        u32 rw = w, rh = h;
        const u32 smOrd = static_cast<u32>(sm);
        // Stockfish numeric ordinal arithmetic: Full=0 (>>0), Half=1 (>>1), Quarter=2 (>>2)!
        static_assert(static_cast<u32>(RtSizeMode::Full) == 0u &&
                      static_cast<u32>(RtSizeMode::Half) == 1u &&
                      static_cast<u32>(RtSizeMode::Quarter) == 2u,
                      "RtSizeMode shift ordinal invariant");
        if (smOrd <= 2u) {
            rw = max(1u, w >> smOrd);
            rh = max(1u, h >> smOrd);
        } else if (sm == RtSizeMode::Fixed) {
            rw = max<u32>(1u, rd.fixedW);
            rh = max<u32>(1u, rd.fixedH);
        } else if (sm == RtSizeMode::MixedWH) {
            const u8 rW = (refWOverride != 0xFFu) ? refWOverride : rd.refRtW;
            const u8 rH = (refHOverride != 0xFFu) ? refHOverride : rd.refRtH;
            auto pickDim = [&](u8 ref, bool isW) noexcept -> u32 {
                if (ref == 0xFEu) return isW ? w : h;
                if (ref == 0xFDu) { const u32 m = static_cast<u32>(clamp(loopI - 1, 0, 7)); return isW ? mipW[m] : mipH[m]; }
                if (ref == 0xFCu) { const u32 m = static_cast<u32>(clamp(loopI,     0, 7)); return isW ? mipW[m] : mipH[m]; }
                if (ref == 0xFBu) return isW ? mipW[0] : mipH[0];
                if (ref < 16u && virtRts[ref]) return isW ? virtRts[ref]->w : virtRts[ref]->h;
                return isW ? w : h;
            };
            rw = pickDim(rW, true);
            rh = pickDim(rH, false);
            // Release old mixed RT if dimensions changed so pool can reuse cleanly
            if (virtRts[rtId] && (virtRts[rtId]->w != rw || virtRts[rtId]->h != rh)) {
                virtRts[rtId]->inUse = false;
                virtRts[rtId] = nullptr;
            }
        }
        if (!virtRts[rtId]) virtRts[rtId] = pool_acquire_rt(gpu, gpuState, rw, rh, rd.format, rd.filterWrap, outFbo, w, h);
        return virtRts[rtId];
    };

    auto exec_single_pass = [&](const PassNode& pn, i32 loopI) noexcept {
        if (!eval_pass_cond(pn, regs, regCnt, scratch, bits)) return;

        // Resolve output target
        bool isFinal = (pn.outKind == static_cast<u8>(PassOutKind::FinalOutput));
        if (pn.outKind == static_cast<u8>(PassOutKind::SelectRtOrFinal)) {
            const bool toRt = (pn.altCondBit < 64u) && (((bits >> pn.altCondBit) & 1ULL) != 0ULL);
            isFinal = !toRt;
        }

        GraphPoolRt* dstRt = nullptr;
        GLuint dstFbo = outFbo;
        u32 dstW = w, dstH = h;
        if (!isFinal) {
            const i32 dstMip = (pn.outMipDelta == -127) ? 0 : (loopI + static_cast<i32>(pn.outMipDelta));
            dstRt = resolve_rt(pn.outRtId, dstMip, pn.outRefW, pn.outRefH, loopI);
            if (!dstRt) return;
            dstFbo = dstRt->fbo; dstW = dstRt->w; dstH = dstRt->h;
        }

        // Resolve input textures (units 0..3)
        GLuint inTexs[4] = { 0u, 0u, 0u, 0u };
        u32 in0W = w, in0H = h;
        for (u32 u = 0u; u < 4u; ++u) {
            const auto ik = static_cast<TexSourceKind>(pn.inKind[u]);
            if (ik == TexSourceKind::None) continue;
            GLuint tId = inTex;
            u32 tw = w, th = h;
            if (ik == TexSourceKind::SceneInput) {
                tId = inTex;
            } else if (ik == TexSourceKind::PrevOrScene) {
                tId = prevOutTex ? prevOutTex : inTex;
            } else if (ik == TexSourceKind::BundleAsset) {
                tId = ensure_bundle_asset_tex(gpuState, reg, reg.graph_asset_mut(*g, pn.inIdx[u]));
                if (tId == 0u) tId = inTex;
            } else if (ik == TexSourceKind::VirtualRt) {
                const i32 srcMip = (pn.inMipDelta[u] == -127) ? 0 : (loopI + static_cast<i32>(pn.inMipDelta[u]));
                GraphPoolRt* sr = (pn.inIdx[u] < rtDecls.size() && rtDecls[pn.inIdx[u]].sizeMode == static_cast<u8>(RtSizeMode::MipChain))
                             ? mipRts[clamp<i32>(srcMip, 0, 7)]
                             : ((pn.inIdx[u] < 16u) ? virtRts[pn.inIdx[u]] : nullptr);
                if (sr) { tId = sr->tex; tw = sr->w; th = sr->h; }
            }
            inTexs[u] = tId;
            if (u == 0u) { in0W = tw; in0H = th; }
        }

        // Handle EmitterMesh geometry build (if execKind == EmitterMesh)
        const bool isEmitter = (pn.execKind == static_cast<u8>(PassExecKind::EmitterMesh));
        if (isEmitter && (pn.flags & 1u) == 0u && pn.emitterIdx < emitters.size()) {
            if (!gpu.emVerts) gpu.emVerts = make_unique_aligned_uninit<float[]>(GRAPH_MAX_EMITTER_VERTS * 5u);
            lastEmVerts = graph_build_emitter_mesh(
                emitters[pn.emitterIdx], regs, regCnt, bits, timeSec, w, h,
                gpu.emVerts.get(), GRAPH_MAX_EMITTER_VERTS, lastOrthoW, lastOrthoH
            );
        }

        // Bind target framebuffer + clear/discard mode
        gpuState.bind_framebuffer(dstFbo, dstW, dstH);
        gpuState.set_scissor<false>();
        gpuState.set_depth_test<false>();
        if (!isFinal) {
            if (pn.clearMode == static_cast<u8>(PassClearMode::Discard)) {
                gpuState.discard_color_attachment(GL_FRAMEBUFFER);
            } else if (pn.clearMode == static_cast<u8>(PassClearMode::ClearZero)) {
                gpuState.set_blend<false>();
                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                glClear(GL_COLOR_BUFFER_BIT);
            }
        }
        if (isEmitter && lastEmVerts == 0u) {
            if (!isFinal && dstRt) prevOutTex = dstRt->tex;
            return;
        }

        // Blend state — Stockfish numeric LUT indexed directly by PassBlendMode ordinal (0 switch!)
        struct GraphBlendSpec { u8 enabled; GLenum eq; GLenum srcRgb; GLenum dstRgb; GLenum srcA; GLenum dstA; };
        static constexpr MultiArray<GraphBlendSpec, 5> kPassBlendLut = {{
            { 0u, GL_FUNC_ADD, GL_ONE,       GL_ZERO,                GL_ONE, GL_ZERO                }, // 0: None
            { 1u, GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA }, // 1: Alpha
            { 1u, GL_FUNC_ADD, GL_ONE,       GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA }, // 2: PremulOver
            { 1u, GL_FUNC_ADD, GL_ONE,       GL_ONE,                 GL_ONE, GL_ONE                 }, // 3: Additive
            { 1u, GL_MAX,      GL_ONE,       GL_ONE,                 GL_ONE, GL_ONE                 }  // 4: Max
        }};
        const GraphBlendSpec& bs = kPassBlendLut[(pn.blendMode < 5u) ? pn.blendMode : 0u];
        if (!bs.enabled) {
            gpuState.set_blend<false>();
        } else {
            gpuState.set_blend<true>();
            glBlendEquation(bs.eq);
            gpuState.set_blend_func_separate(bs.srcRgb, bs.dstRgb, bs.srcA, bs.dstA);
        }

        // Link/Fetch cached program
        const u32 specMask = eval_spec_mask(reg, pn, regs, regCnt, scratch, bits);
        GraphProgEntry* pe = get_or_link_pass_prog(gpu, gpuState, reg, *sc, pn, specMask);
        if (!pe) return;

        gpuState.use_program(pe->prog);
        if (inTexs[0]) gpuState.bind_texture<0>(inTexs[0]);
        if (inTexs[1]) gpuState.bind_texture<1>(inTexs[1]);
        if (inTexs[2]) gpuState.bind_texture<2>(inTexs[2]);
        if (inTexs[3]) gpuState.bind_texture<3>(inTexs[3]);

        // Upload bound uniforms from cached GLint locations (0 string lookups!)
        const Span<const UniformBind> binds = reg.pass_uniforms(pn);
        const u32 bCnt = min<u32>(static_cast<u32>(binds.size()), GRAPH_MAX_PASS_BINDS);
        for (u32 b = 0u; b < bCnt; ++b) {
            const GLint loc = pe->locs[b];
            if (loc < 0) continue;
            const UniformBind& ub = binds[b];
            const auto sp = static_cast<UniformSpace>(ub.srcSpace);
            const auto ct = static_cast<UniformComp>(ub.compType);
            if (sp == UniformSpace::Builtin) {
                const float bctx[12] = {
                    wF, hF, vpRatioX, vpRatioY,
                    max(static_cast<float>(in0W), 1.0f), max(static_cast<float>(in0H), 1.0f),
                    max(static_cast<float>(mipH[clamp<i32>(loopI, 0, 7)]), 1.0f),
                    max(static_cast<float>(mipH[0]), 1.0f),
                    lastOrthoW, lastOrthoH, timeSec, env
                };
                using BuiltinUploadFn = void (*)(GLint, u16, const float*, const float*) noexcept;
                static constexpr MultiArray<BuiltinUploadFn, 15> kBuiltinUploadLut = {{
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, 1.0f / c[0], 1.0f / c[1]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, c[0], c[1]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, c[2], c[3]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, 1.0f / c[4], 1.0f / c[5]); },
                    [](GLint l, u16 ex, const float* c, const float* s) noexcept { glUniform1f(l, s[min<u32>(ex, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / c[4]); },
                    [](GLint l, u16 ex, const float* c, const float* s) noexcept { glUniform1f(l, s[min<u32>(ex, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / c[6]); },
                    [](GLint l, u16 ex, const float* c, const float* s) noexcept { glUniform1f(l, s[min<u32>(ex, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / c[7]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, 2.0f / c[0], 0.0f); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, 0.0f, 2.0f / c[1]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, c[8], c[9]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform2f(l, 1.0f / max(c[8], 1e-4f), 1.0f / max(c[9], 1e-4f)); },
                    [](GLint l, u16,    const float*,   const float*)  noexcept { glUniform4f(l, 1.0f, 1.0f, 1.0f, 1.0f); },
                    [](GLint l, u16 ex, const float*,   const float*)  noexcept { glUniform1i(l, static_cast<GLint>(ex)); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform1f(l, c[10]); },
                    [](GLint l, u16,    const float* c, const float*)  noexcept { glUniform1f(l, c[11]); }
                }};
                if (ub.srcOff < 15u) kBuiltinUploadLut[ub.srcOff](loc, ub.extra, bctx, scratch);
            } else {
                const float* src = (sp == UniformSpace::RegSlab)
                    ? ((regs && ub.srcOff < regCnt) ? (regs + ub.srcOff) : nullptr)
                    : ((ub.srcOff < GRAPH_FRAME_SCRATCH_FLOATS) ? (scratch + ub.srcOff) : nullptr);
                if (!src) continue;
                using UploadCompFn = void (*)(GLint, const float*, u16) noexcept;
                static constexpr MultiArray<UploadCompFn, 6> kCompUploadLut = {{
                    [](GLint l, const float* s, u16) noexcept { glUniform1f(l, s[0]); },
                    [](GLint l, const float* s, u16) noexcept { glUniform2f(l, s[0], s[1]); },
                    [](GLint l, const float* s, u16) noexcept { glUniform4f(l, s[0], s[1], s[2], s[3]); },
                    [](GLint l, const float* s, u16) noexcept { glUniform1i(l, static_cast<GLint>(std::floor(s[0] + 0.5f))); },
                    [](GLint l, const float* s, u16 c) noexcept { glUniform4fv(l, static_cast<GLsizei>(c), s); },
                    [](GLint l, const float* s, u16) noexcept { glUniform1i(l, (s[0] >= 0.5f) ? 1 : 0); }
                }};
                const u32 ctOrd = static_cast<u32>(ct);
                if (ctOrd < 6u) kCompUploadLut[ctOrd](loc, src, ub.count);
            }
        }

        if (isFinal) {
            // Leave bound onto outFbo + quadVao for renderer.cpp::finish_fullscreen_pass()!
            gpuState.bind_vao(quadVao);
            boundFinalPass = true;
            return;
        }

        if (isEmitter) {
            gpuState.bind_vao(gpu.emVao);
            glBindBuffer(GL_ARRAY_BUFFER, gpu.emVbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(lastEmVerts * 5u * sizeof(float)), gpu.emVerts.get());
            glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(lastEmVerts));
        } else {
            draw_fs_tri(gpu, gpuState);
        }
        if (pn.blendMode == static_cast<u8>(PassBlendMode::Max)) {
            glBlendEquation(GL_FUNC_ADD);
        }
        gpuState.set_blend<false>();
        if (dstRt) prevOutTex = dstRt->tex;
    };

    // 4. Execute RenderGraph Pass List (supports LoopUp / LoopDown containers!)
    for (u32 pi = 0u; pi < passes.size(); ) {
        const PassNode& pn = passes[pi];
        if (pn.execKind == static_cast<u8>(PassExecKind::LoopUp)) {
            const i32 cnt = clamp<i32>(static_cast<i32>(std::floor(scratch[pn.loopRegIdx] + 0.5f)), 0, 7);
            const u32 sub = min<u32>(pn.loopSubCount, static_cast<u32>(passes.size()) - (pi + 1u));
            for (i32 i = 0; i < cnt; ++i) {
                for (u32 s = 0u; s < sub; ++s) exec_single_pass(passes[pi + 1u + s], i);
            }
            pi += 1u + sub;
        } else if (pn.execKind == static_cast<u8>(PassExecKind::LoopDown)) {
            const i32 cnt = clamp<i32>(static_cast<i32>(std::floor(scratch[pn.loopRegIdx] + 0.5f)), 0, 7);
            const u32 sub = min<u32>(pn.loopSubCount, static_cast<u32>(passes.size()) - (pi + 1u));
            for (i32 i = cnt; i >= 1; --i) {
                for (u32 s = 0u; s < sub; ++s) exec_single_pass(passes[pi + 1u + s], i);
            }
            pi += 1u + sub;
        } else {
            exec_single_pass(pn, 0);
            ++pi;
        }
    }

    // Fallback passthrough if every final pass was conditionally skipped
    if (!boundFinalPass && gpu.progPassthrough) {
        gpuState.bind_framebuffer(outFbo, w, h);
        gpuState.set_blend<false>();
        gpuState.use_program(gpu.progPassthrough);
        gpuState.bind_texture<0>(prevOutTex ? prevOutTex : inTex);
        gpuState.bind_vao(quadVao);
    }

    // Release all transient RtPool slots for aliasing by the next multi-pass effect!
    for (u32 i = 0u; i < GRAPH_MAX_POOL_RTS; ++i) gpu.rtPool[i].inUse = false;
}
#endif

} // namespace effect
} // namespace stockcut
