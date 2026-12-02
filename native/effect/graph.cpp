// ============================================================================
// native/effect/graph.cpp
// ANONYMOUS GRAPH-TIER EXECUTOR + SHARED RT POOL + STATELESS EMITTER MESH
// Zero effect names, zero effect enums, zero effect-specific structs!
// ============================================================================
#include "graph.h"
#include "gl.h"
#include "arena.h"
#include "../core/vm.h"
#include "../render/state.h"
#include <cmath>
#include <cstdio>
#include <cstring>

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
    const float spawnSpanX = outOrthoW * 0.56f;
    const float spawnMidY  = outOrthoH * 0.20f + offsetY;
    const float spawnSpanY = outOrthoH * 0.65f;
    const float sizeEnd    = 0.1f + clamp(spread, 0.0f, 1.0f) * 0.3f;

    const float avgLife = 0.5f * (lifeLo + lifeHi);
    const u32 targetParticles = clamp<u32>(
        static_cast<u32>(std::ceil(rate * avgLife)),
        1u, min<u32>(ed.maxParticles, 256u)
    );
    const float period = max(static_cast<float>(targetParticles) / rate, lifeHi);
    const float prewarmShift = prewarm ? period : 0.0f;
    const u32 histN = clamp<u32>(ed.histSamples, 2u, 16u);
    const u32 preN  = min<u32>(ed.preSteps, 16u);
    const bool taperTip = (ed.flags & 2u) != 0u;

    u32 vCount = 0u;
    auto pushV = [&](float x, float y, float u, float v, float a) noexcept {
        float* d = outVerts5 + (vCount++) * 5u;
        d[0] = x; d[1] = y; d[2] = u; d[3] = v; d[4] = a;
    };

    for (u32 idx = 0u; idx < targetParticles; ++idx) {
        const float birthOff = em_rand(seed, idx, 0u) * period;
        const float rawT = simTime + prewarmShift - birthOff;
        if (rawT < 0.0f) continue;

        const u32 cycle = static_cast<u32>(std::floor(rawT / period));
        const float age = rawT - static_cast<float>(cycle) * period;
        const u32 pid = idx + cycle * 9973u;

        const float life = lifeLo + em_rand(seed, pid, 1u) * (lifeHi - lifeLo);
        if (age >= life) continue;

        const float startX   = (em_rand(seed, pid, 2u) * 2.0f - 1.0f) * spawnSpanX;
        const float startY   = spawnMidY + (em_rand(seed, pid, 3u) * 2.0f - 1.0f) * spawnSpanY;
        const float startSz  = sizeLo + em_rand(seed, pid, 4u) * (sizeHi - sizeLo);
        const float startSpd = spdLo  + em_rand(seed, pid, 5u) * (spdHi  - spdLo);
        const float phaseN   = em_rand(seed, pid, 6u) * 100.0f;

        const float ageNorm = age / life;
        float lifeAlpha = 1.0f;
        if (ed.fadeInFrac > 1e-4f && ageNorm < ed.fadeInFrac) {
            lifeAlpha = ageNorm / ed.fadeInFrac;
        } else if (ed.fadeOutFrac > 1e-4f && ageNorm > (1.0f - ed.fadeOutFrac)) {
            lifeAlpha = (1.0f - ageNorm) / ed.fadeOutFrac;
        }
        lifeAlpha = clamp(lifeAlpha, 0.0f, 1.0f);

        const float lifeSz   = max(ageNorm * sizeEnd, 0.04f);
        const float beadDiam = min(startSz * 10.0f * lifeSz, outOrthoH * 0.32f);

        const float trailSpan = min(age, max(ed.trailSpanSec, 0.05f) * max(1.0f, life * 0.25f));
        const float t0 = max(0.0f, age - trailSpan);
        const float dtSample = (age - t0) / static_cast<float>(histN - 1u);

        float px = startX;
        float py = startY;
        const float initVx = dirX * 0.6f;
        const float initVy = -startSpd;
        if (t0 > 0.0001f && preN > 0u) {
            const float preDt = t0 / static_cast<float>(preN);
            float tCur = 0.0f;
            for (u32 s = 0u; s < preN; ++s) {
                const float nx = em_noise1d(phaseN + tCur * ed.noiseFreq + py * 0.12f) * noiseAmp * ed.noiseXWeight;
                const float ny = em_noise1d(phaseN + 37.3f + tCur * (ed.noiseFreq * 0.7f)) * noiseAmp * ed.noiseYWeight;
                const float radLen = std::sqrt(px * px + py * py) + 0.001f;
                const float rx = (px / radLen) * radial * 0.35f;
                const float ry = (py / radLen) * radial * 0.35f;
                px += (initVx + nx + rx) * preDt;
                py += (initVy + ny + ry) * preDt;
                tCur += preDt;
            }
        }

        if (mode == EmitterGeomMode::BillboardQuad) {
            // Advance to current age and emit 1 camera-facing quad (6 verts)
            float tCur = t0;
            for (u32 s = 1u; s < histN; ++s) {
                const float nx = em_noise1d(phaseN + tCur * ed.noiseFreq + py * 0.12f) * noiseAmp * ed.noiseXWeight;
                const float ny = em_noise1d(phaseN + 37.3f + tCur * (ed.noiseFreq * 0.7f)) * noiseAmp * ed.noiseYWeight;
                const float radLen = std::sqrt(px * px + py * py) + 0.001f;
                px += (initVx + nx + (px / radLen) * radial * 0.35f) * dtSample;
                py += (initVy + ny + (py / radLen) * radial * 0.35f) * dtSample;
                tCur += dtSample;
            }
            if (vCount + 6u > maxVerts) break;
            const float halfSz = max(beadDiam * 0.5f, 0.04f);
            pushV(px - halfSz, py - halfSz, 0.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py - halfSz, 1.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py + halfSz, 1.0f, 1.0f, lifeAlpha);
            pushV(px - halfSz, py - halfSz, 0.0f, 0.0f, lifeAlpha);
            pushV(px + halfSz, py + halfSz, 1.0f, 1.0f, lifeAlpha);
            pushV(px - halfSz, py + halfSz, 0.0f, 1.0f, lifeAlpha);
            continue;
        }

        // MotionRibbon mode: integrate histN points and stitch (histN - 1) quads
        float hX[16], hY[16];
        hX[0] = px; hY[0] = py;
        float tCur = t0;
        for (u32 s = 1u; s < histN; ++s) {
            const float nx = em_noise1d(phaseN + tCur * ed.noiseFreq + py * 0.12f) * noiseAmp * ed.noiseXWeight;
            const float ny = em_noise1d(phaseN + 37.3f + tCur * (ed.noiseFreq * 0.7f)) * noiseAmp * ed.noiseYWeight;
            const float radLen = std::sqrt(px * px + py * py) + 0.001f;
            const float rx = (px / radLen) * radial * 0.35f;
            const float ry = (py / radLen) * radial * 0.35f;
            px += (initVx + nx + rx) * dtSample;
            py += (initVy + ny + ry) * dtSample;
            hX[s] = px; hY[s] = py;
            tCur += dtSample;
        }

        const float halfBaseW = max(beadDiam * 0.36f, 0.05f);
        if (vCount + (histN - 1u) * 6u > maxVerts) break;

        for (u32 s = 0u; s + 1u < histN; ++s) {
            const float frac0 = static_cast<float>(s) / static_cast<float>(histN - 1u);
            const float frac1 = static_cast<float>(s + 1u) / static_cast<float>(histN - 1u);

            const float tx = hX[s + 1u] - hX[s];
            const float ty = hY[s + 1u] - hY[s];
            const float tLen = std::sqrt(tx * tx + ty * ty);
            const float nxN = (tLen > 1e-5f) ? (-ty / tLen) : 1.0f;
            const float nyN = (tLen > 1e-5f) ? ( tx / tLen) : 0.0f;

            const float w0 = halfBaseW * (taperTip ? (0.35f + 0.65f * frac0) : 1.0f);
            const float w1 = halfBaseW * (taperTip ? (0.35f + 0.65f * frac1) : 1.0f);
            const float a0 = lifeAlpha * clamp(frac0 * 1.15f, 0.0f, 1.0f);
            const float a1 = lifeAlpha * clamp(frac1 * 1.15f, 0.0f, 1.0f);

            const float l0x = hX[s] - nxN * w0, l0y = hY[s] - nyN * w0;
            const float r0x = hX[s] + nxN * w0, r0y = hY[s] + nyN * w0;
            const float l1x = hX[s + 1u] - nxN * w1, l1y = hY[s + 1u] - nyN * w1;
            const float r1x = hX[s + 1u] + nxN * w1, r1y = hY[s + 1u] + nyN * w1;

            pushV(l0x, l0y, 0.0f, frac0, a0);
            pushV(r0x, r0y, 1.0f, frac0, a0);
            pushV(r1x, r1y, 1.0f, frac1, a1);
            pushV(l0x, l0y, 0.0f, frac0, a0);
            pushV(r1x, r1y, 1.0f, frac1, a1);
            pushV(l1x, l1y, 0.0f, frac1, a1);
        }
    }
    return vCount;
}

#if defined(__EMSCRIPTEN__)
// ============================================================================
// 3. ANONYMOUS WEBGL2 GRAPH EXECUTOR, SHARED RT POOL & PROGRAM CACHE
// ============================================================================
namespace {

constexpr u32 MAX_POOL_RTS   = 24u;
constexpr u32 MAX_GRAPH_PROGS = 64u;
constexpr u32 MAX_PASS_BINDS  = 16u;
constexpr u32 MAX_EMITTER_VERTS = 256u * 16u * 6u;

struct PoolRt {
    GLuint fbo = 0u;
    GLuint tex = 0u;
    u32    w   = 0u;
    u32    h   = 0u;
    u8     fmt = 0u;
    u8     fw  = 0u;
    bool   inUse = false;
};

struct GraphProgEntry {
    u64    key = 0ULL;
    GLuint prog = 0u;
    i16    locs[MAX_PASS_BINDS];
};

struct GraphGpuState {
    bool   inited = false;
    i8     rgba16fOk = -1;
    GLuint fsVao = 0u;
    GLuint emVao = 0u;
    GLuint emVbo = 0u;
    GLuint progPassthrough = 0u;
    AlignedPtr<float[]> emVerts;
    MultiArray<PoolRt, MAX_POOL_RTS> rtPool{};
    MultiArray<GraphProgEntry, MAX_GRAPH_PROGS> progs{};
};

static GraphGpuState s_graph{};

static constexpr const char* kGraphPassthroughFS = R"(#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() { outColor = texture(u_tex, v_uv); }
)";

void ensure_graph_gl() noexcept {
    if (s_graph.inited) return;
    glGenVertexArrays(1, &s_graph.fsVao);
    glGenVertexArrays(1, &s_graph.emVao);
    glGenBuffers(1, &s_graph.emVbo);
    glBindVertexArray(s_graph.emVao);
    glBindBuffer(GL_ARRAY_BUFFER, s_graph.emVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(MAX_EMITTER_VERTS * 5u * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(0));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(2 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<const void*>(4 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    render::g_gpuState.currentVao = 0u;

    s_graph.progPassthrough = link_effect_program(kQuadVS, kGraphPassthroughFS);
    if (s_graph.progPassthrough) {
        render::g_gpuState.use_program(s_graph.progPassthrough);
        const GLint l = glGetUniformLocation(s_graph.progPassthrough, "u_tex");
        if (l >= 0) glUniform1i(l, 0);
    }
    s_graph.inited = true;
}

void draw_fs_tri() noexcept {
    render::g_gpuState.bind_vao(s_graph.fsVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

// Acquire a transient FBO from the global RtPool (aliased across ALL effects!)
PoolRt* pool_acquire_rt(u32 w, u32 h, u8 wantFmt, u8 fw, GLuint restoreFbo, u32 restoreW, u32 restoreH) noexcept {
    w = max(1u, w);
    h = max(1u, h);
    const u8 effFmt = (wantFmt == static_cast<u8>(RtFormat::RGBA16F) && s_graph.rgba16fOk == 0)
                      ? static_cast<u8>(RtFormat::RGBA8) : wantFmt;

    // 1. Exact free match (0 GL allocations!)
    for (u32 i = 0u; i < MAX_POOL_RTS; ++i) {
        PoolRt& r = s_graph.rtPool[i];
        if (!r.inUse && r.fbo != 0u && r.w == w && r.h == h && r.fmt == effFmt && r.fw == fw) {
            r.inUse = true;
            return &r;
        }
    }
    // 2. Empty slot or steal first unused slot
    PoolRt* slot = nullptr;
    for (u32 i = 0u; i < MAX_POOL_RTS; ++i) {
        if (!s_graph.rtPool[i].inUse && s_graph.rtPool[i].fbo == 0u) { slot = &s_graph.rtPool[i]; break; }
    }
    if (!slot) {
        for (u32 i = 0u; i < MAX_POOL_RTS; ++i) {
            if (!s_graph.rtPool[i].inUse) { slot = &s_graph.rtPool[i]; break; }
        }
    }
    if (!slot) return nullptr;

    if (slot->fbo == 0u) glGenFramebuffers(1, &slot->fbo);
    if (slot->tex == 0u) glGenTextures(1, &slot->tex);

    auto alloc = [&](GLenum iFmt, GLenum fmt, GLenum type) noexcept -> bool {
        render::g_gpuState.bind_texture<0>(slot->tex);
        glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(iFmt), static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, fmt, type, nullptr);
        const GLint flt = (fw & 1u) ? GL_NEAREST : GL_LINEAR;
        const GLint wrp = (fw & 2u) ? GL_REPEAT : GL_CLAMP_TO_EDGE;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, flt);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, flt);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrp);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrp);
        render::g_gpuState.bind_framebuffer(slot->fbo, w, h);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, slot->tex, 0);
        return (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    };

    u8 actualFmt = effFmt;
    bool ok = false;
    if (effFmt == static_cast<u8>(RtFormat::RGBA16F)) {
        ok = alloc(GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT);
        if (s_graph.rgba16fOk < 0) s_graph.rgba16fOk = ok ? 1 : 0;
        if (!ok) { actualFmt = static_cast<u8>(RtFormat::RGBA8); ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE); }
    } else if (effFmt == static_cast<u8>(RtFormat::R8)) {
        ok = alloc(GL_R8, GL_RED, GL_UNSIGNED_BYTE);
        if (!ok) { actualFmt = static_cast<u8>(RtFormat::RGBA8); ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE); }
    } else {
        ok = alloc(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    }

    slot->w = w; slot->h = h; slot->fmt = actualFmt; slot->fw = fw; slot->inUse = true;
    render::g_gpuState.bind_texture<0>(0);
    render::g_gpuState.bind_framebuffer(restoreFbo, restoreW, restoreH);
    return ok ? slot : nullptr;
}

GLuint ensure_bundle_asset_tex(EffectRegistry& reg, BundleAsset* asset) noexcept {
    if (!asset) return 0u;
    if (asset->glTexId != 0u) return asset->glTexId;
    AlignedPtr<u8[]> rgba;
    u32 iw = 0u, ih = 0u;
    if (!reg.decode_asset_rgba(*asset, rgba, iw, ih) || !rgba || iw == 0u || ih == 0u) return 0u;

    GLuint tex = 0u;
    glGenTextures(1, &tex);
    if (!tex) return 0u;
    render::g_gpuState.bind_texture<0>(tex);
    render::g_gpuState.set_unpack_state(false, false, 4, 0);
    const GLint flt = (asset->filterMode == 1u) ? GL_NEAREST : GL_LINEAR;
    const GLint wrp = (asset->wrapMode == 1u) ? GL_REPEAT : GL_CLAMP_TO_EDGE;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, flt);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, flt);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrp);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrp);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(iw), static_cast<GLsizei>(ih),
                 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.get());
    render::g_gpuState.bind_texture<0>(0);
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
    const EffectRegistry& reg, const EffectSchema& sc, const PassNode& pn, u32 specMask
) noexcept {
    u64 key = hash_mix64(static_cast<u64>(sc.schemaId) | (static_cast<u64>(sc.schemaRevision) << 16),
                         static_cast<u64>(pn.fsPassIdx) | (static_cast<u64>(pn.vsPassIdx) << 16) |
                         (static_cast<u64>(specMask) << 32));
    if (key == 0ULL) key = 1ULL;

    u32 idx = static_cast<u32>(key) & (MAX_GRAPH_PROGS - 1u);
    for (u32 p = 0u; p < MAX_GRAPH_PROGS; ++p) {
        GraphProgEntry& e = s_graph.progs[idx];
        if (e.key == key && e.prog != 0u) return &e;
        if (e.key == 0ULL) break;
        idx = (idx + 1u) & (MAX_GRAPH_PROGS - 1u);
    }

    const Span<const char> fsSpan = reg.pass_source_by_index(pn.fsPassIdx);
    if (fsSpan.empty()) return nullptr;
    const char* vsSrc = kQuadVS;
    if (pn.vsPassIdx != 0xFFFFu) {
        const Span<const char> vsSpan = reg.pass_source_by_index(pn.vsPassIdx);
        if (!vsSpan.empty()) vsSrc = vsSpan.data();
    }

    const char* fsSrc = fsSpan.data();
    AlignedPtr<char[]> specBuf;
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
        specBuf = make_unique_aligned_uninit<char[]>(bodyLen + 1024u);
        if (!specBuf) return nullptr;
        u32 off = static_cast<u32>(std::snprintf(specBuf.get(), 1024u, "#version 300 es\n"));
        for (u32 i = 0u; i < rules.size(); ++i) {
            const char* macro = reg.name_at(rules[i].defineNameOff);
            const u32 val = ((specMask >> rules[i].bitPos) & 1u);
            off += static_cast<u32>(std::snprintf(specBuf.get() + off, 1024u - off, "#define %s %u\n", macro, val));
        }
        std::memcpy(specBuf.get() + off, body, bodyLen);
        specBuf[off + bodyLen] = '\0';
        fsSrc = specBuf.get();
    }

    const GLuint prog = link_effect_program(vsSrc, fsSrc);
    if (!prog) return nullptr;

    // Bind sampler uniforms & cache UniformBind locations ONCE!
    render::g_gpuState.use_program(prog);
    for (u32 u = 0u; u < 4u; ++u) {
        if (pn.samplerNames[u] != 0u) {
            const GLint sLoc = glGetUniformLocation(prog, reg.name_at(pn.samplerNames[u]));
            if (sLoc >= 0) glUniform1i(sLoc, static_cast<GLint>(u));
        }
    }

    GraphProgEntry& dst = s_graph.progs[idx];
    if (dst.prog != 0u) glDeleteProgram(dst.prog);
    dst.key = key;
    dst.prog = prog;
    const Span<const UniformBind> binds = reg.pass_uniforms(pn);
    for (u32 b = 0u; b < MAX_PASS_BINDS; ++b) {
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

void graph_exec_init() noexcept {
    ensure_graph_gl();
}

void graph_exec_release_targets() noexcept {
    for (u32 i = 0u; i < MAX_POOL_RTS; ++i) {
        PoolRt& r = s_graph.rtPool[i];
        if (r.fbo != 0u) { glDeleteFramebuffers(1, &r.fbo); r.fbo = 0u; }
        if (r.tex != 0u) { glDeleteTextures(1, &r.tex);     r.tex = 0u; }
        r.w = 0u; r.h = 0u; r.inUse = false;
    }
    EffectRegistry::instance().reset_all_asset_gl_handles();
}

void graph_exec_run(const Plan& plan, const Epoch& epoch, GLuint inTex) noexcept {
    ensure_graph_gl();
    if (epoch.stageCount == 0u || epoch.width == 0u || epoch.height == 0u) return;

    auto& reg = EffectRegistry::instance();
    const Stage& st = plan.stages[epoch.stageBegin];
    const EffectSchema* sc = reg.get_schema(st.schemaId);
    const GLuint outFbo  = (render::g_gpuState.currentFbo == 0xFFFFFFFFu) ? 0u : render::g_gpuState.currentFbo;
    const GLuint quadVao = render::g_gpuState.currentVao;
    const u32 w = epoch.width, h = epoch.height;

    const EffectGraphDesc* g = (sc && sc->graphId != 0u) ? reg.get_graph(sc->graphId) : nullptr;
    if (!g) {
        // Fallback passthrough while .zip is still fetching
        if (s_graph.progPassthrough) {
            render::g_gpuState.bind_framebuffer(outFbo, w, h);
            render::g_gpuState.use_program(s_graph.progPassthrough);
            render::g_gpuState.bind_texture<0>(inTex);
            render::g_gpuState.bind_vao(quadVao);
        }
        return;
    }

    // 1. Read instance regs & bitSlab directly (zero hardcode, supports keyframed EffectArena!)
    const auto& arena = effect_catalog::global_effect_arena();
    const float* tapeBase = plan.paramTape.data() + ((static_cast<u32>(epoch.tapeVec4Begin) + static_cast<u32>(st.tapeVec4Offset)) * 4u);
    const float* regs = tapeBase + 4u;
    u32 regCnt = (st.tapeVec4Count > 1u) ? (static_cast<u32>(st.tapeVec4Count - 1u) * 4u) : 0u;
    u64 bits = g->defaultBits;
    if (st.instanceSlot != INVALID_U16 && st.instanceSlot < arena.instanceCount) {
        const auto& fx = arena.item(st.instanceSlot);
        if (fx.floats() > 0u) {
            regs   = arena.regSlab.data() + fx.roff();
            regCnt = fx.floats();
        }
        bits = arena.get_bits(st.instanceSlot);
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
    PoolRt* virtRts[16]{};
    PoolRt* mipRts[8]{};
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

    auto resolve_rt = [&](u8 rtId, i32 mipIdx, u8 refWOverride, u8 refHOverride, i32 loopI) noexcept -> PoolRt* {
        if (rtId >= rtDecls.size()) return nullptr;
        const RtDecl& rd = rtDecls[rtId];
        const auto sm = static_cast<RtSizeMode>(rd.sizeMode);
        if (sm == RtSizeMode::MipChain) {
            const u32 m = static_cast<u32>(clamp<i32>(mipIdx, 0, 7));
            if (!mipRts[m]) mipRts[m] = pool_acquire_rt(mipW[m], mipH[m], rd.format, rd.filterWrap, outFbo, w, h);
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
        if (!virtRts[rtId]) virtRts[rtId] = pool_acquire_rt(rw, rh, rd.format, rd.filterWrap, outFbo, w, h);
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

        PoolRt* dstRt = nullptr;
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
                tId = ensure_bundle_asset_tex(reg, reg.graph_asset_mut(*g, pn.inIdx[u]));
                if (tId == 0u) tId = inTex;
            } else if (ik == TexSourceKind::VirtualRt) {
                const i32 srcMip = (pn.inMipDelta[u] == -127) ? 0 : (loopI + static_cast<i32>(pn.inMipDelta[u]));
                PoolRt* sr = (pn.inIdx[u] < rtDecls.size() && rtDecls[pn.inIdx[u]].sizeMode == static_cast<u8>(RtSizeMode::MipChain))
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
            if (!s_graph.emVerts) s_graph.emVerts = make_unique_aligned_uninit<float[]>(MAX_EMITTER_VERTS * 5u);
            lastEmVerts = graph_build_emitter_mesh(
                emitters[pn.emitterIdx], regs, regCnt, bits, timeSec, w, h,
                s_graph.emVerts.get(), MAX_EMITTER_VERTS, lastOrthoW, lastOrthoH
            );
        }

        // Bind target framebuffer + clear/discard mode
        render::g_gpuState.bind_framebuffer(dstFbo, dstW, dstH);
        render::g_gpuState.set_scissor<false>();
        render::g_gpuState.set_depth_test<false>();
        if (!isFinal) {
            if (pn.clearMode == static_cast<u8>(PassClearMode::Discard)) {
                render::g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
            } else if (pn.clearMode == static_cast<u8>(PassClearMode::ClearZero)) {
                render::g_gpuState.set_blend<false>();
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
            render::g_gpuState.set_blend<false>();
        } else {
            render::g_gpuState.set_blend<true>();
            glBlendEquation(bs.eq);
            render::g_gpuState.set_blend_func_separate(bs.srcRgb, bs.dstRgb, bs.srcA, bs.dstA);
        }

        // Link/Fetch cached program
        const u32 specMask = eval_spec_mask(reg, pn, regs, regCnt, scratch, bits);
        GraphProgEntry* pe = get_or_link_pass_prog(reg, *sc, pn, specMask);
        if (!pe) return;

        render::g_gpuState.use_program(pe->prog);
        if (inTexs[0]) render::g_gpuState.bind_texture<0>(inTexs[0]);
        if (inTexs[1]) render::g_gpuState.bind_texture<1>(inTexs[1]);
        if (inTexs[2]) render::g_gpuState.bind_texture<2>(inTexs[2]);
        if (inTexs[3]) render::g_gpuState.bind_texture<3>(inTexs[3]);

        // Upload bound uniforms from cached GLint locations (0 string lookups!)
        const Span<const UniformBind> binds = reg.pass_uniforms(pn);
        const u32 bCnt = min<u32>(static_cast<u32>(binds.size()), MAX_PASS_BINDS);
        for (u32 b = 0u; b < bCnt; ++b) {
            const GLint loc = pe->locs[b];
            if (loc < 0) continue;
            const UniformBind& ub = binds[b];
            const auto sp = static_cast<UniformSpace>(ub.srcSpace);
            const auto ct = static_cast<UniformComp>(ub.compType);
            if (sp == UniformSpace::Builtin) {
                switch (static_cast<BuiltinUniform>(ub.srcOff)) {
                    case BuiltinUniform::InvRes:       glUniform2f(loc, 1.0f / wF, 1.0f / hF); break;
                    case BuiltinUniform::Res:          glUniform2f(loc, wF, hF); break;
                    case BuiltinUniform::VpRatio:      glUniform2f(loc, vpRatioX, vpRatioY); break;
                    case BuiltinUniform::In0Texel:     glUniform2f(loc, 1.0f / max(static_cast<float>(in0W), 1.0f), 1.0f / max(static_cast<float>(in0H), 1.0f)); break;
                    case BuiltinUniform::In0TexelX_MulScratch:
                        glUniform1f(loc, scratch[min<u32>(ub.extra, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / max(static_cast<float>(in0W), 1.0f)); break;
                    case BuiltinUniform::LoopSrcTexelY_MulScr: {
                        const u32 mh = mipH[clamp<i32>(loopI, 0, 7)];
                        glUniform1f(loc, scratch[min<u32>(ub.extra, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / max(static_cast<float>(mh), 1.0f)); break;
                    }
                    case BuiltinUniform::Mip0TexelY_MulScratch:
                        glUniform1f(loc, scratch[min<u32>(ub.extra, GRAPH_FRAME_SCRATCH_FLOATS - 1u)] / max(static_cast<float>(mipH[0]), 1.0f)); break;
                    case BuiltinUniform::AxisStepH:    glUniform2f(loc, 2.0f / wF, 0.0f); break;
                    case BuiltinUniform::AxisStepV:    glUniform2f(loc, 0.0f, 2.0f / hF); break;
                    case BuiltinUniform::OrthoHalf:    glUniform2f(loc, lastOrthoW, lastOrthoH); break;
                    case BuiltinUniform::InvOrthoHalf: glUniform2f(loc, 1.0f / max(lastOrthoW, 1e-4f), 1.0f / max(lastOrthoH, 1e-4f)); break;
                    case BuiltinUniform::ConstWhite:   glUniform4f(loc, 1.0f, 1.0f, 1.0f, 1.0f); break;
                    case BuiltinUniform::ConstInt:     glUniform1i(loc, static_cast<GLint>(ub.extra)); break;
                    case BuiltinUniform::TimeSec:      glUniform1f(loc, timeSec); break;
                    case BuiltinUniform::Env:          glUniform1f(loc, env); break;
                }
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
            render::g_gpuState.bind_vao(quadVao);
            boundFinalPass = true;
            return;
        }

        if (isEmitter) {
            render::g_gpuState.bind_vao(s_graph.emVao);
            glBindBuffer(GL_ARRAY_BUFFER, s_graph.emVbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(lastEmVerts * 5u * sizeof(float)), s_graph.emVerts.get());
            glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(lastEmVerts));
        } else {
            draw_fs_tri();
        }
        if (pn.blendMode == static_cast<u8>(PassBlendMode::Max)) {
            glBlendEquation(GL_FUNC_ADD);
        }
        render::g_gpuState.set_blend<false>();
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
    if (!boundFinalPass && s_graph.progPassthrough) {
        render::g_gpuState.bind_framebuffer(outFbo, w, h);
        render::g_gpuState.set_blend<false>();
        render::g_gpuState.use_program(s_graph.progPassthrough);
        render::g_gpuState.bind_texture<0>(prevOutTex ? prevOutTex : inTex);
        render::g_gpuState.bind_vao(quadVao);
    }

    // Release all transient RtPool slots for aliasing by the next multi-pass effect!
    for (u32 i = 0u; i < MAX_POOL_RTS; ++i) s_graph.rtPool[i].inUse = false;
}
#endif

} // namespace effect
} // namespace stockcut
