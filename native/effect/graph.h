// ============================================================================
// native/effect/graph.h
// ANONYMOUS GRAPH-TIER MULTI-PASS EXECUTOR, SHARED RT POOL & STATELESS EMITTER
// ----------------------------------------------------------------------------
// Replaces ALL effect-specific C++ multi-pass pipelines (rain.cpp, GlowPyramid,
// SoftGlow, GraphGpu, RainCfg) with ONE completely anonymous data-driven engine:
//   - Executes ANY .zip bundle's EffectGraphDesc (PrePassVM + PassNode[] + RtDecl[]
//     + SpecRule[] + EmitterDesc[] + BundleAsset[]) with 0 effect-specific code!
//   - Global RtPool aliases FBO VRAM across all effects in the same frame.
//   - Program cache hashes (schemaId, rev, vsIdx, fsIdx, specMask) in O(1).
// ============================================================================
#pragma once

#include "../core/types.h"
#include "registry.h"
#include "fuse.h"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include "../render/state.h"
#endif

namespace stockcut {
namespace effect {

// Pure C++ stateless PrePassVM evaluator (also callable in headless native audits!)
u32 graph_eval_prepasses(
    const effect_registry::EffectGraphDesc& g,
    const float* regs,
    u32 regCount,
    u64 bits,
    u32 width,
    u32 height,
    float timeSec,
    float env,
    float* outScratch,
    u32 scratchCap
) noexcept;

// Pure C++ stateless EmitterMesh vertex generator (5 floats/vert: x, y, u, v, alpha)
u32 graph_build_emitter_mesh(
    const effect_registry::EmitterDesc& ed,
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
) noexcept;

#if defined(__EMSCRIPTEN__)
constexpr u32 GRAPH_MAX_POOL_RTS      = 24u;
constexpr u32 GRAPH_MAX_PROGS         = 64u;
constexpr u32 GRAPH_MAX_PASS_BINDS    = 16u;
constexpr u32 GRAPH_MAX_EMITTER_VERTS = 256u * 64u * 6u;

struct GraphPoolRt {
    GLuint fbo   = 0u;
    GLuint tex   = 0u;
    u32    w     = 0u;
    u32    h     = 0u;
    u8     fmt   = 0u;
    u8     fw    = 0u;
    bool   inUse = false;
};

struct GraphProgEntry {
    u64    key  = 0ULL;
    GLuint prog = 0u;
    i16    locs[GRAPH_MAX_PASS_BINDS]{};
};

// Self-contained per-Render WebGL2 Graph-Tier GPU state (0 mutable globals!)
struct alignas(64) GraphGpu {
    bool   inited          = false;
    i8     rgba16fOk       = -1;
    GLuint fsVao           = 0u;
    GLuint emVao           = 0u;
    GLuint emVbo           = 0u;
    GLuint progPassthrough = 0u;
    AlignedPtr<float[]> emVerts{};
    MultiArray<char[], 0> specScratch{};
    MultiArray<GraphPoolRt, GRAPH_MAX_POOL_RTS>   rtPool{};
    MultiArray<GraphProgEntry, GRAPH_MAX_PROGS>   progs{};
};

void graph_exec_init(GraphGpu& gpu, render::StateManager& gpuState) noexcept;
void graph_exec_run(
    GraphGpu& gpu,
    render::StateManager& gpuState,
    const Plan& plan,
    const Epoch& epoch,
    GLuint inTex,
    const effect_catalog::FxArena* fxArena = nullptr
) noexcept;
void graph_exec_release_targets(GraphGpu& gpu) noexcept;
#endif

} // namespace effect
} // namespace stockcut
