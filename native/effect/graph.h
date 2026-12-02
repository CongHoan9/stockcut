// ============================================================================
// native/effect/graph.h
// ANONYMOUS GRAPH-TIER MULTI-PASS EXECUTOR, SHARED RT POOL & STATELESS EMITTER
// ----------------------------------------------------------------------------
// Replaces ALL effect-specific C++ multi-pass pipelines (rain.cpp, GlowPyramid,
// SoftGlow, s_mpExt, RainCfg) with ONE completely anonymous data-driven engine:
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
void graph_exec_init() noexcept;
void graph_exec_run(const Plan& plan, const Epoch& epoch, GLuint inTex) noexcept;
void graph_exec_release_targets() noexcept;
#endif

} // namespace effect
} // namespace stockcut
