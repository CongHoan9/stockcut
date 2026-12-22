// ============================================================================
// native/effect/fusion_kernel.h
// ANONYMOUS 3-TIER EFFECT FUSION KERNEL (CPU FOLD -> EPOCH PARTITION -> ZOBRIST TT)
// ----------------------------------------------------------------------------
// Replaces legacy dispatch.h/.cpp and 10 standalone per-effect GLSL program files.
// - Tier 1 (CPU Algebraic Pre-Folding): Collapses consecutive Affine2D, AffineColor,
//   Gaussian variance, and Identity-Gate effects in O(N) before GPU sees them.
// - Tier 2 (Anonymous Single-Pass Epoch Partitioner): Driven strictly by 4-bit ABI
//   (ABI_UV | ABI_SAMPLE | ABI_COLOR | ABI_GEOM) in 64-bit algebraWord. Packs up to
//   256 effects into minimal FusedEpochPlans + 1 flat std140 u_paramTape UBO.
// - Tier 3 (Zobrist PipeTT + Pure GLSL Snippet Synthesizer + NoiseAtlas):
//   Concatenates pure GLSL ES 3.00 snippets into straight-line Mega-Shaders cached
//   by order-sensitive 64-bit Zobrist key. 0 per-effect glUniform1f calls.
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/sort.h"
#include "../cache/tt.h"
#include "../core/ctrl.h"
#include "../render/spec.h"
#include "registry.h"
#include "algebra.h"
#include "arena.h"
#include "monoid.h"
#include "engine.h"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#endif

namespace stockcut {
struct Spec;
#if defined(__EMSCRIPTEN__)
namespace render { struct StateManager; }
#endif
namespace effect {

constexpr u32 FUSION_MAX_INPUT_EFFECTS  = 256u;
constexpr u32 FUSION_MAX_EPOCHS         = 32u;
constexpr u32 FUSION_MAX_STAGES         = 256u;
constexpr u32 FUSION_TAPE_MAX_VEC4      = 1024u; // 16 KB flat std140 tape (4096 floats)
constexpr u32 FUSION_EPOCH_MAX_VEC4     = 256u;  // 4 KB per-epoch UBO window (256 vec4)
constexpr u32 FUSION_GLSL_SCRATCH_BYTES = 131072u; // 128 KB scratch (fits largest NodeVideo shaders!)
constexpr u32 FUSION_PIPELINE_TT_SETS   = 64u;
constexpr u32 FUSION_PIPELINE_TT_WAYS   = 2u;
constexpr u32 FUSION_MAX_REGIMES        = 512u;  // Up to 256+ effects = 512 invariant intervals
constexpr u32 TILE_QUAD_MAX_RECTS       = 256u;  // Max merged tile quads per Bitboard Tile Executor draw

// ============================================================================
// 1. ANONYMOUS EFFECT INVOCATION (64 BYTES = 1 L1 CACHELINE, 32/64-BIT IDENTICAL)
// ============================================================================
struct alignas(64) FxCall {
    u64   algebraWord     = 0ULL;    // 0..7   (8B: Zero-Enum ABI/Domain/Trait/Aux)
    u32   effectHash      = 0u;      // 8..11  (4B: Canonical FNV-1a identity)
    u32   slot            = 0u;      // 12..15 (4B: Source timeline slot)
    float timeSec         = 0.0f;    // 16..19 (4B)
    float env             = 1.0f;    // 20..23 (4B: Envelope 0..1)
    float p0              = 0.0f;    // 24..27 (4B)
    float p1              = 0.0f;    // 28..31 (4B)
    float p2              = 0.0f;    // 32..35 (4B)
    float p3              = 0.0f;    // 36..39 (4B)
    float extra0          = 0.0f;    // 40..43 (4B)
    float extra1          = 0.0f;    // 44..47 (4B)
    u32   blockRegOff     = 0u;      // 48..51 (4B: Float offset into EffectArena::regSlab)
    u16   blockFloatCount = 0u;      // 52..53 (2B)
    u16   flags           = 0u;      // 54..55 (2B)
    u16   schemaId        = 0u;      // 56..57 (2B: Load-once EffectRegistry schemaId 1..255)
    u16   instanceSlot    = 0xFFFFu; // 58..59 (2B: EffectArena instance slot)
    float alpha           = 1.0f;    // 60..63 (4B: Item opacity -> u_tape[o].w; 1.0 for fullscreen)
};
static_assert(sizeof(FxCall) == 64, "FxCall must be exactly 64 bytes");

// ============================================================================
// 2. FUSED STAGE ENTRY (16 BYTES) & FUSED EPOCH PLAN (64 BYTES = 1 L1 CACHELINE)
// ============================================================================
struct alignas(16) Stage {
    u8  kernelOrdinal;  // 0     (1=Affine2D, 2=AffineColor, 3/4=Intro/Outro, 9=External)
    u8  abiStage;       // 1     (0=UV, 1=SAMPLE, 2=COLOR, 3=GEOM)
    u16 tapeVec4Offset; // 2..3  (Relative vec4 offset inside this epoch's UBO)
    u16 tapeVec4Count;  // 4..5  (Number of vec4s occupied in u_tape[])
    u16 schemaId;       // 6..7  (EffectRegistry schemaId 1..255 when kernelOrdinal==EXTERNAL, else 0)
    u32 effectHash;     // 8..11 (Anonymous canonical hash)
    u16 flags;          // 12..13 ([0..7] call flags, [8..9] 2-bit FreqTier)
    u16 instanceSlot;   // 14..15 (EffectArena instance slot for regSlab/bitSlab)

    static constexpr u16 kFreqTierShift = 8u;
    static constexpr u16 kFreqTierMask  = 0x0300u;
    [[nodiscard]] constexpr u8 freq_tier() const noexcept {
        return static_cast<u8>((flags >> kFreqTierShift) & 3u);
    }
};
static_assert(sizeof(Stage) == 16, "Stage must be exactly 16 bytes");

struct alignas(64) Epoch {
    Key pipelineKey;       // 0..7   (8B: Order-sensitive Zobrist key for PipeTT)
    u64 tileMask64;        // 8..15  (8B: Exact 8x8 PullbackTileBitboard)
    u64 auxMask;           // 16..23 (8B: Required shared auxiliary textures)
    u16 stageBegin;        // 24..25
    u16 stageCount;        // 26..27
    u16 tapeVec4Begin;     // 28..29 (Start offset in Plan::paramTape)
    u16 tapeVec4Count;     // 30..31 (Total vec4s to upload in 1 glBufferSubData)
    u16 fusedInputCount;   // 32..33 (Number of input effects collapsed into this epoch)
    u16 cpuFoldedCount;    // 34..35 (Number of effects collapsed purely on CPU)
    u8  inputFbo;          // 36
    u8  outputFbo;         // 37
    u8  abiStageMask;      // 38 (Axiom H1: bit0=UV, bit1=SAMPLE, bit2=COLOR)
    u8  isGeomBarrier;     // 39
    u8  geomKernelOrdinal; // 40
    u8  isBounded;         // 41 (1 if tileMask64 != ~0ULL -> scissor eligible!)
    u16 aluWeightTotal;    // 42..43
    u32 width;             // 44..47
    u32 height;            // 48..51
    u32 geomSourceSlot;    // 52..55
    float geomTimeSec;     // 56..59
    float geomEnv;         // 60..63

    [[nodiscard]] constexpr bool has_uv_stage() const noexcept     { return (abiStageMask & 1u) != 0u; }
    [[nodiscard]] constexpr bool has_sample_stage() const noexcept { return (abiStageMask & 2u) != 0u; }
    [[nodiscard]] constexpr bool has_color_stage() const noexcept  { return (abiStageMask & 4u) != 0u; }
    [[nodiscard]] constexpr u32 active_tile_count() const noexcept {
        return BitOps<u64>::popcount64(tileMask64);
    }
    [[nodiscard]] constexpr float pixel_reduction_ratio() const noexcept {
        return 1.0f - (static_cast<float>(active_tile_count()) * (1.0f / 64.0f));
    }
};
static_assert(sizeof(Epoch) == 64, "Epoch must be exactly 64 bytes");

// ============================================================================
// 3. ZERO-ALLOCATION FUSED PLAN BUFFER & COMPILER
// ============================================================================
struct alignas(64) Plan {
    MultiArray<Epoch, FUSION_MAX_EPOCHS>      epochs;
    MultiArray<Stage, FUSION_MAX_STAGES>     stages;
    MultiArray<float, FUSION_TAPE_MAX_VEC4 * 4u>       paramTape;

    u32 epochCount       = 0u;
    u32 stageCount       = 0u;
    u32 tapeVec4Used     = 0u;
    u32 totalInputCount  = 0u;
    u32 totalCpuFolded   = 0u;
    u32 totalIdentitySkip= 0u;
    u32 totalFboSwitches = 0u;
    float foldedGaussianSigma = 0.0f;
    u64 cachedTopoSig    = 0ULL;
    u32 cachedWidth      = 0u;
    u32 cachedHeight     = 0u;
    u16 maxHaloPx        = 0u; // Max neighborhood dependency radius (0 => Zero-FBO Direct Pull eligible!)
    u8  canDirectPull    = 0u; // 1 => Single-Pass Pull-Compositor directly into fbo=0 (0 intermediate FBO!)
    u8  hasAuxTexture    = 0u; // 1 => At least one fused stage requires auxiliary noise/lut texture
    const effect_catalog::FxArena* boundFxArena = nullptr;

    inline void reset() noexcept {
        epochCount        = 0u;
        stageCount        = 0u;
        tapeVec4Used      = 0u;
        totalInputCount   = 0u;
        totalCpuFolded    = 0u;
        totalIdentitySkip = 0u;
        totalFboSwitches  = 0u;
        foldedGaussianSigma = 0.0f;
        cachedTopoSig     = 0ULL;
        cachedWidth       = 0u;
        cachedHeight      = 0u;
        maxHaloPx         = 0u;
        canDirectPull     = 0u;
        hasAuxTexture     = 0u;
        boundFxArena      = nullptr;
    }

    // Meet-semilattice frequency tier across all stages in an Epoch:
    //   - Any FullSharp (0) stage forces the entire epoch to FullSharp (0) so sharp text/LUT never blurs.
    //   - TemporalSlow (3) holds only when ALL stages are TemporalSlow (3).
    //   - Otherwise returns the conservative spatial lower bound (MidFreq=1 < LowFreq=2).
    [[nodiscard]] inline u8 epoch_freq_tier(const Epoch& ep) const noexcept {
        if (ep.stageCount == 0u) return effect_algebra::FREQ_TIER_FULL_SHARP;
        const u32 sEnd = min<u32>(static_cast<u32>(ep.stageBegin) + static_cast<u32>(ep.stageCount), stageCount);
        u8 minTier = effect_algebra::FREQ_TIER_TEMPORAL_SLOW;
        for (u32 si = ep.stageBegin; si < sEnd; ++si) {
            const u8 t = stages[si].freq_tier();
            if (t < minTier) minTier = t;
            if (minTier == effect_algebra::FREQ_TIER_FULL_SHARP) break;
        }
        return minTier;
    }

    // Compile arbitrary chain of anonymous EffectInvocations into minimal FusedEpochPlans
    void compile_chain(
        const FxCall* inputs,
        u32 inputCount,
        u32 width,
        u32 height,
        const effect_algebra::TileSum& summary,
        effect_catalog::FxArena* fxArena = nullptr
    ) noexcept;

    // Zero-Compile Regime Fast Path:
    // If active chain matches prevPublished topology signature (same Regime!), skips
    // Epoch partitioning, Zobrist hashing, and TileMask eval — only writes live floats
    // straight into fixed u_tape[] offsets! Returns true on zero-compile tape patch hit.
    bool compile_or_patch(
        const Plan& prevPublished,
        const FxCall* inputs,
        u32 inputCount,
        u32 width,
        u32 height,
        const effect_algebra::TileSum& summary,
        effect_catalog::FxArena* fxArena = nullptr
    ) noexcept;

    // Compute fast order-sensitive topology signature for a live FxCall chain
    [[nodiscard]] static u64 compute_topo_sig(
        const FxCall* inputs,
        u32 inputCount,
        u32 width,
        u32 height
    ) noexcept;

    // Estimated intermediate VRAM bandwidth (bytes/frame) vs naive ping-pong (1080p RGBA8 = 8.29 MB/pass R+W = 16.59 MB)
    [[nodiscard]] constexpr u64 estimate_vram_bytes(u32 width, u32 height) const noexcept {
        // Each epoch reads 1x (active tiles) + writes 1x (active tiles) = 8 bytes/pixel * active_ratio
        u64 total = 0ULL;
        const u64 fullFrameRW = static_cast<u64>(width) * static_cast<u64>(height) * 8ULL;
        for (u32 i = 0; i < epochCount; ++i) {
            const u64 tiles = static_cast<u64>(epochs[i].active_tile_count());
            total += (fullFrameRW * tiles) / 64ULL;
        }
        return total;
    }

    [[nodiscard]] static constexpr u64 estimate_naive_vram_bytes(
        u32 inputCount, u32 width, u32 height
    ) noexcept {
        return static_cast<u64>(inputCount) * static_cast<u64>(width) * static_cast<u64>(height) * 8ULL;
    }
};

// ============================================================================
// 4. TIER 3: ZOBRIST FUSED PIPELINE TT (REUSES cache::TT!)
// Zero duplicate TT struct — 16B payload fits cleanly into 32B cache::Entry.
// ============================================================================
struct PipeData {
    u32 glProgram     = 0u;
    i16 locRes        = -1;
    i16 locChunkXform = -1; // Global UV chunk transform vec4(hx0/W, hy0/H, hw/W, hh/H) -> 0 seams!
    u16 lastResW      = 0u; // Cached viewport W to skip redundant glUniform2f(u_res)
    u16 lastResH      = 0u; // Cached viewport H
    u16 auxSlot       = 0xFFFFu; // PullLocs (flags bit1) or ItemQuadLocs (flags bit3) slot index
    u16 flags         = 0u;      // bit0=valid, bit1=pull, bit2=chunkIsIdentity, bit3=itemQuad
};
static_assert(sizeof(PipeData) == 16, "PipeData must be 16 bytes");
static_assert(sizeof(cache::Entry<PipeData>) == 32, "Entry<PipeData> must be 32 bytes");

using PipeEntry = cache::Entry<PipeData>;
using PipeTT    = cache::TT<PipeData, FUSION_PIPELINE_TT_SETS, FUSION_PIPELINE_TT_WAYS>;

// Unified Pull-Compositor Layer Descriptor (96B = 6 x vec4 std140 UBO, 0B dead padding!)
// Encodes 2D affine + 3D perspective Homography (invH[9]), 4-tier sampler2DArray + dynamic sampler2D,
// ALL mathematical Blend Modes, and per-layer compiled Item Effect Chains in 1 single DMA upload!
constexpr u32 PULL_MAX_LAYERS           = 32u;
constexpr u32 PULL_MAX_ITEM_CHAINS      = 16u;
constexpr u32 ITEM_BATCH_MAX_INSTANCES  = 4096u;
constexpr u32 ITEM_BATCH_MAX_TAPE_VEC4  = 1024u; // 16 KB (exact WebGL2 guaranteed min UBO size)

// Active-feature specialization bitmask for Hardware-Instanced Mega-Item-FX & Pull-Compositor:
// [0..3]=u_texArr0..3 active, [4]=u_dynTex0..3 active, [5]=mode0(solid),
// [7]=plain(ItemBatch) / stageFullWet(Pull), [8]=hasPad(ItemBatch), [9]=opaqueOut(Phase-1 Early-Z)
constexpr u16 ITEM_BATCH_SPEC_ALL        = 0x01BFu;
constexpr u16 ITEM_BATCH_SPEC_DYN_TEX    = 1u << 4;
constexpr u16 ITEM_BATCH_SPEC_MODE_SOLID = 1u << 5;
constexpr u16 ITEM_BATCH_SPEC_HAS_PLAIN  = 1u << 7;
constexpr u16 ITEM_BATCH_SPEC_HAS_PAD    = 1u << 8;
constexpr u16 ITEM_BATCH_SPEC_OPAQUE_OUT = 1u << 9;

constexpr u16 PULL_SPEC_ALL              = 0x003Fu;
constexpr u16 PULL_SPEC_DYN_TEX          = 1u << 4;
constexpr u16 PULL_SPEC_MODE_SOLID       = 1u << 5;
constexpr u16 PULL_SPEC_FULL_WET         = 1u << 7;
constexpr u16 PULL_SPEC_CAP_LAYERS       = 1u << 8; // fixedLayerCount is tight upper bound (keeps i>=u_layerCount)

// ============================================================================
// 4b. TIER-2 JIT INVARIANT TAPE SPEC & 3ns SIMD128 GUARDED DE-OPT
//     Empirically tracks which u_tape[] IEEE-754 float lanes are invariant across
//     >= 12 consecutive frames -> enables bit-exact GLSL constant folding & dead
//     branch elimination with 3ns SIMD128 guard verification (0ms De-Opt to Tier-0!).
// ============================================================================
enum class TapeGuardResult : u8 {
    Observing = 0u, // Collecting stability frames (< kStableFramesRequired)
    Ready     = 1u, // Invariant lanes proved -> eligible for async Tier-2 compile
    Hit       = 2u, // Tier-2 compiled & 3ns SIMD128 guard PASSED!
    Deopt     = 3u  // Frozen constant changed (slider drag / resize) -> instant 0ms De-Opt to Tier-0!
};

struct alignas(16) TapeSpec {
    static constexpr u32 kMaxVec4              = 32u;
    static constexpr u32 kMaxLanes             = kMaxVec4 * 4u; // 128 scalar float lanes
    static constexpr u16 kStableFramesRequired = 12u;

    MultiArray<u32, kMaxLanes> frozenBits{};    // Exact IEEE-754 u32 snapshot
    MultiArray<u64, 2u>        invariantMask{}; // 128-bit mask: 1 = lane proven invariant
    Key specKey      = 0ULL;
    u16 vec4Count    = 0u;
    u16 frozenW      = 0u;
    u16 frozenH      = 0u;
    u16 stableFrames = 0u;
    u8  state        = 0u; // 0=observing, 1=ready/queued, 2=compiled_in_tt
    u8  invariantCnt = 0u;
    u16 deoptCount   = 0u;

    inline void reset() noexcept {
        invariantMask[0] = 0ULL;
        invariantMask[1] = 0ULL;
        specKey      = 0ULL;
        vec4Count    = 0u;
        frozenW      = 0u;
        frozenH      = 0u;
        stableFrames = 0u;
        state        = 0u;
        invariantCnt = 0u;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_lane_invariant(u32 vec4Idx, u32 comp) const noexcept {
        const u32 lane = (vec4Idx << 2u) | (comp & 3u);
        if (lane >= static_cast<u32>(vec4Count) * 4u || lane >= kMaxLanes) return false;
        return ((invariantMask[lane >> 6u] >> (lane & 63u)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] [[gnu::always_inline]] inline float frozen_float(u32 vec4Idx, u32 comp) const noexcept {
        const u32 lane = (vec4Idx << 2u) | (comp & 3u);
        float out = 0.0f;
        std::memcpy(&out, &frozenBits[lane], sizeof(float));
        return out;
    }

    inline void compute_spec_key(Key basePipeKey) noexcept {
        u64 h = hash_mix64(basePipeKey ^ 0x54325F43464F4C44ULL,
                           (static_cast<u64>(frozenW) << 32) | (static_cast<u64>(frozenH) << 16) | vec4Count);
        h = hash_mix64(h, invariantMask[0]);
        h = hash_mix64(h, invariantMask[1]);
        const u32 nLanes = static_cast<u32>(vec4Count) * 4u;
        for (u32 i = 0u; i < nLanes; ++i) {
            if (((invariantMask[i >> 6u] >> (i & 63u)) & 1ULL) != 0ULL) {
                h = hash_mix64(h, (static_cast<u64>(i) << 32) | static_cast<u64>(frozenBits[i]));
            }
        }
        specKey = h | 1ULL;
    }

    // 3-Nanosecond WASM SIMD128 Exact IEEE-754 Guard Verification
    [[nodiscard]] [[gnu::always_inline]] inline bool verify_guard(
        const float* liveTape, u32 liveVec4s, u32 w, u32 h
    ) const noexcept {
        if (w != frozenW || h != frozenH || liveVec4s != vec4Count) return false;
        if (liveVec4s == 0u) return true;
        assert(liveTape != nullptr);
        const u32* live = reinterpret_cast<const u32*>(liveTape);
        const u32* froz = frozenBits.data();
#if defined(__wasm_simd128__)
        alignas(16) static constexpr i32 kMaskLut[16][4] = {
            { 0, 0, 0, 0}, {-1, 0, 0, 0}, { 0,-1, 0, 0}, {-1,-1, 0, 0},
            { 0, 0,-1, 0}, {-1, 0,-1, 0}, { 0,-1,-1, 0}, {-1,-1,-1, 0},
            { 0, 0, 0,-1}, {-1, 0, 0,-1}, { 0,-1, 0,-1}, {-1,-1, 0,-1},
            { 0, 0,-1,-1}, {-1, 0,-1,-1}, { 0,-1,-1,-1}, {-1,-1,-1,-1}
        };
        for (u32 v = 0u; v < liveVec4s; ++v) {
            const u32 base = v << 2u;
            const u32 m4 = static_cast<u32>((invariantMask[base >> 6u] >> (base & 63u)) & 0xFu);
            if (m4 == 0u) continue;
            const v128_t diff = wasm_v128_xor(wasm_v128_load(live + base), wasm_v128_load(froz + base));
            if (wasm_v128_any_true(wasm_v128_and(diff, wasm_v128_load(kMaskLut[m4])))) return false;
        }
#else
        for (u32 v = 0u; v < liveVec4s; ++v) {
            const u32 base = v << 2u;
            const u32 m4 = static_cast<u32>((invariantMask[base >> 6u] >> (base & 63u)) & 0xFu);
            if (m4 == 0u) continue;
            for (u32 k = 0u; k < 4u; ++k) {
                if (((m4 >> k) & 1u) != 0u && live[base + k] != froz[base + k]) return false;
            }
        }
#endif
        return true;
    }

    // Single-pass observe + SIMD128 guard check (0 heap alloc, < 5ns/frame)
    inline TapeGuardResult observe_or_guard(
        Key basePipeKey, const float* liveTape, u32 liveVec4s, u32 w, u32 h
    ) noexcept {
        if (liveVec4s > kMaxVec4 || w == 0u || h == 0u || w > 65535u || h > 65535u) {
            return TapeGuardResult::Observing;
        }
        // Active or queued Tier-2 specialization -> verify guard!
        if (state >= 1u) {
            if (verify_guard(liveTape, liveVec4s, w, h)) {
                return (state == 2u) ? TapeGuardResult::Hit : TapeGuardResult::Ready;
            }
            // Frozen lane or viewport mutated -> instant 0ms De-Opt & re-observe!
            ++deoptCount;
            reset();
            return TapeGuardResult::Deopt;
        }
        // Observing phase: snapshot on frame 0, clear any varying bit on frames 1..kStableFramesRequired
        const u32 nLanes = liveVec4s * 4u;
        if (stableFrames == 0u || w != frozenW || h != frozenH || liveVec4s != vec4Count) {
            vec4Count = static_cast<u16>(liveVec4s);
            frozenW   = static_cast<u16>(w);
            frozenH   = static_cast<u16>(h);
            if (nLanes > 0u) {
                assert(liveTape != nullptr);
                std::memcpy(frozenBits.data(), liveTape, static_cast<usize>(nLanes) * sizeof(u32));
            }
            invariantMask[0] = (nLanes >= 64u) ? ~0ULL : ((nLanes == 0u) ? 0ULL : ((1ULL << nLanes) - 1ULL));
            invariantMask[1] = (nLanes > 64u)  ? ((nLanes >= 128u) ? ~0ULL : ((1ULL << (nLanes - 64u)) - 1ULL)) : 0ULL;
            // Reject any non-finite floats immediately from constant folding
            for (u32 i = 0u; i < nLanes; ++i) {
                if (!std::isfinite(liveTape[i])) invariantMask[i >> 6u] &= ~(1ULL << (i & 63u));
            }
            stableFrames = 1u;
            invariantCnt = static_cast<u8>(BitOps<u64>::popcount64(invariantMask[0]) + BitOps<u64>::popcount64(invariantMask[1]));
            return TapeGuardResult::Observing;
        }
        const u32* live = reinterpret_cast<const u32*>(liveTape);
        for (u32 i = 0u; i < nLanes; ++i) {
            const u64 bit = 1ULL << (i & 63u);
            if ((invariantMask[i >> 6u] & bit) != 0ULL && live[i] != frozenBits[i]) {
                invariantMask[i >> 6u] &= ~bit;
            }
        }
        ++stableFrames;
        if (stableFrames >= kStableFramesRequired) {
            invariantCnt = static_cast<u8>(BitOps<u64>::popcount64(invariantMask[0]) + BitOps<u64>::popcount64(invariantMask[1]));
            compute_spec_key(basePipeKey);
            state = 1u;
            return TapeGuardResult::Ready;
        }
        return TapeGuardResult::Observing;
    }
};

using TapeProfileTT = cache::TT<TapeSpec, 8u, 2u>;

// 32-byte Half-Cacheline Resolution-Independent [0..1]^2 Hardware-Instanced Mega-Item-FX Descriptor
struct alignas(32) ItemFxInstance {
    i16   rect[4];     // 0..7:   [x_n, y_n, w_n, h_n] Biased Q0.15 or Signed Q3.12 (bit 11 of packedMeta)
    i16   pivot[2];    // 8..11:  [pivotX_n, pivotY_n]
    float rotRad;      // 12..15: exact float32 rotation (0 CPU trig, bit-exact GPU isotropic cos/sin!)
    u16   aux[4];      // 16..23: [uvScaleX_u16, uvScaleY_u16, padUMin_u15, ndcZ_u16]
    u32   packedMeta;  // 24..27: [0..10]=slice(11b) | [11]=wideNorm | [12..14]=tier | [15..16]=mode | [17..21]=fxChainId | [22..31]=tapeOff
    u32   colorPacked; // 28..31: RGBA8 (SSOT pure color + alpha)

    static constexpr u32   ITEM_META_WIDE_NORM_BIT = 1u << 11u;
    static constexpr float kMaxWideNormCoord       = 7.999f;
    static constexpr float kMaxPadUMin             = 1.9999f;

    [[nodiscard]] [[gnu::always_inline]] static inline bool needs_wide_norm(
        float xn, float yn, float wn, float hn, float pxn, float pyn
    ) noexcept {
        return (xn  < -0.5f) | (xn  > 1.49995f) |
               (yn  < -0.5f) | (yn  > 1.49995f) |
               (wn  <  0.0f) | (wn  > 1.99995f) |
               (hn  <  0.0f) | (hn  > 1.99995f) |
               (pxn < -0.5f) | (pxn > 1.49995f) |
               (pyn < -0.5f) | (pyn > 1.49995f);
    }

    [[nodiscard]] [[gnu::always_inline]] static inline bool fits_compact_norm(
        float xn, float yn, float wn, float hn, float pxn, float pyn, float padUMin
    ) noexcept {
        return (__builtin_fabsf(xn)  <= kMaxWideNormCoord) &
               (__builtin_fabsf(yn)  <= kMaxWideNormCoord) &
               (__builtin_fabsf(wn)  <= kMaxWideNormCoord) &
               (__builtin_fabsf(hn)  <= kMaxWideNormCoord) &
               (__builtin_fabsf(pxn) <= kMaxWideNormCoord) &
               (__builtin_fabsf(pyn) <= kMaxWideNormCoord) &
               (padUMin >= 0.0f) & (padUMin <= kMaxPadUMin);
    }

    static constexpr u32 pack_meta(
        u32 texSlice, u32 texTier, u32 mode, u32 fxChainId, u32 tapeOff, bool wideNorm = false
    ) noexcept {
        return (texSlice & 0x7FFu) |
               (wideNorm ? ITEM_META_WIDE_NORM_BIT : 0u) |
               ((texTier & 0x7u) << 12u) |
               ((mode & 0x3u) << 15u) |
               ((fxChainId & 0x1Fu) << 17u) |
               ((tapeOff & 0x3FFu) << 22u);
    }

    [[nodiscard]] [[gnu::always_inline]] static inline i16 pack_i16_sat(float v) noexcept {
        const float c = (v < -32768.0f) ? -32768.0f : ((v > 32767.0f) ? 32767.0f : v);
        return static_cast<i16>(fast_roundf_hw(c));
    }

    [[gnu::always_inline]] static inline void pack_rect_norm(
        float xn, float yn, float wn, float hn, bool wideNorm, i16 out[4]
    ) noexcept {
        const float mul  = wideNorm ? 4096.0f : 32768.0f;
        const float bPos = wideNorm ? 0.0f : 0.5f;
        const float bDim = wideNorm ? 0.0f : 1.0f;
#if defined(__wasm_simd128__)
        const v128_t vSub = wasm_f32x4_sub(wasm_f32x4_make(xn, yn, wn, hn), wasm_f32x4_make(bPos, bPos, bDim, bDim));
        const v128_t vf   = wasm_f32x4_mul(vSub, wasm_f32x4_splat(mul));
        const v128_t vi   = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(vf));
        const v128_t v16  = wasm_i16x8_narrow_i32x4(vi, vi);
        wasm_v128_store64_lane(out, v16, 0);
#else
        out[0] = pack_i16_sat((xn - bPos) * mul);
        out[1] = pack_i16_sat((yn - bPos) * mul);
        out[2] = pack_i16_sat((wn - bDim) * mul);
        out[3] = pack_i16_sat((hn - bDim) * mul);
#endif
    }

    [[nodiscard]] [[gnu::always_inline]] static inline u16 pack_pad_u15(float padUMin) noexcept {
        return static_cast<u16>(clamp(fast_roundf_hw(padUMin * 32768.0f), 0.0f, 65535.0f));
    }

    [[nodiscard]] [[gnu::always_inline]] static inline u16 pack_unorm16(float v) noexcept {
        return static_cast<u16>(v * 65535.0f + 0.5f);
    }

    [[nodiscard]] [[gnu::always_inline]] static inline u16 pack_ndc_z(float ndcZ) noexcept {
        return static_cast<u16>(clamp((ndcZ * 0.5f + 0.5f) * 65535.0f + 0.5f, 0.0f, 65535.0f));
    }

    [[nodiscard]] [[gnu::always_inline]] static inline u32 pack_rgba8(float r, float g, float b, float a) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vf = wasm_f32x4_add(
            wasm_f32x4_mul(wasm_f32x4_make(r, g, b, a), wasm_f32x4_splat(255.0f)),
            wasm_f32x4_splat(0.5f));
        const v128_t v0 = wasm_f32x4_pmax(wasm_f32x4_splat(0.0f), wasm_f32x4_pmin(wasm_f32x4_splat(255.0f), vf));
        const v128_t vi = wasm_i32x4_trunc_sat_f32x4(v0);
        const v128_t v16 = wasm_u16x8_narrow_i32x4(vi, vi);
        const v128_t v8  = wasm_u8x16_narrow_i16x8(v16, v16);
        return static_cast<u32>(wasm_i32x4_extract_lane(v8, 0));
#else
        const u32 rb = static_cast<u32>(clamp(r * 255.0f + 0.5f, 0.0f, 255.0f));
        const u32 gb = static_cast<u32>(clamp(g * 255.0f + 0.5f, 0.0f, 255.0f));
        const u32 bb = static_cast<u32>(clamp(b * 255.0f + 0.5f, 0.0f, 255.0f));
        const u32 ab = static_cast<u32>(clamp(a * 255.0f + 0.5f, 0.0f, 255.0f));
        return rb | (gb << 8u) | (bb << 16u) | (ab << 24u);
#endif
    }

    [[nodiscard]] [[gnu::always_inline]] static inline bool fits_compact_norm_v4(
        const Vec4f& r4, const Vec4f& xf, float invW, float invH, float padUMin
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vRN  = wasm_f32x4_mul(wasm_v128_load(&r4), wasm_f32x4_make(invW, invH, invW, invH));
        const v128_t vXf  = wasm_v128_load(&xf);
        const v128_t vPN  = wasm_f32x4_mul(wasm_i32x4_shuffle(vXf, wasm_f32x4_const_splat(0.0f), 0, 1, 4, 5),
                                           wasm_f32x4_make(invW, invH, 0.0f, 0.0f));
        const v128_t vMax = wasm_f32x4_splat(kMaxWideNormCoord);
        const v128_t ok   = wasm_v128_and(
            wasm_f32x4_le(wasm_f32x4_abs(vRN), vMax),
            wasm_f32x4_le(wasm_f32x4_abs(vPN), vMax));
        return wasm_i32x4_all_true(ok) & (padUMin >= 0.0f) & (padUMin <= kMaxPadUMin);
#else
        return fits_compact_norm(r4.x * invW, r4.y * invH, r4.z * invW, r4.w * invH,
                                 xf.x * invW, xf.y * invH, padUMin);
#endif
    }

    [[gnu::always_inline]] inline void pack_from_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
        float invW, float invH,
        float uvScaleX, float uvScaleY, float padUMin, float ndcZ,
        u32 baseMeta
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vRN   = wasm_f32x4_mul(wasm_v128_load(&r4), wasm_f32x4_make(invW, invH, invW, invH));
        const v128_t vXf   = wasm_v128_load(&xf);
        const v128_t vPN   = wasm_f32x4_mul(wasm_i32x4_shuffle(vXf, wasm_f32x4_const_splat(0.0f), 0, 1, 4, 5),
                                            wasm_f32x4_make(invW, invH, 0.0f, 0.0f));
        const v128_t okR   = wasm_v128_and(
            wasm_f32x4_ge(vRN, wasm_f32x4_const(-0.5f, -0.5f, 0.0f, 0.0f)),
            wasm_f32x4_le(vRN, wasm_f32x4_const(1.49995f, 1.49995f, 1.99995f, 1.99995f)));
        const v128_t okP   = wasm_v128_and(
            wasm_f32x4_ge(vPN, wasm_f32x4_const(-0.5f, -0.5f, -0.5f, -0.5f)),
            wasm_f32x4_le(vPN, wasm_f32x4_const(1.49995f, 1.49995f, 1.49995f, 1.49995f)));
        const bool widePos = !wasm_i32x4_all_true(wasm_v128_and(okR, okP));
        const v128_t vRB   = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 1.0f, 1.0f);
        const v128_t vPB   = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 0.0f, 0.0f);
        const v128_t vSc   = wasm_f32x4_splat(widePos ? 4096.0f : 32768.0f);
        const v128_t viR   = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vRN, vRB), vSc)));
        const v128_t viP   = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vPN, vPB), vSc)));
        const v128_t v16   = wasm_i16x8_narrow_i32x4(viR, viP);
        wasm_v128_store64_lane(rect, v16, 0);
        wasm_v128_store32_lane(pivot, v16, 2);
        rotRad     = xf.z;
        aux[0]     = pack_unorm16(uvScaleX);
        aux[1]     = pack_unorm16(uvScaleY);
        aux[2]     = pack_pad_u15(padUMin);
        aux[3]     = pack_ndc_z(ndcZ);
        packedMeta = (baseMeta & ~ITEM_META_WIDE_NORM_BIT) | (widePos ? ITEM_META_WIDE_NORM_BIT : 0u);
        const v128_t vCol = wasm_v128_load(&c4);
        const v128_t vf   = wasm_f32x4_add(
            wasm_f32x4_mul(vCol, wasm_f32x4_splat(255.0f)),
            wasm_f32x4_splat(0.5f));
        const v128_t v0   = wasm_f32x4_pmax(wasm_f32x4_const_splat(0.0f), wasm_f32x4_pmin(wasm_f32x4_splat(255.0f), vf));
        const v128_t vi   = wasm_i32x4_trunc_sat_f32x4(v0);
        const v128_t c16  = wasm_u16x8_narrow_i32x4(vi, vi);
        const v128_t c8   = wasm_u8x16_narrow_i16x8(c16, c16);
        colorPacked = static_cast<u32>(wasm_i32x4_extract_lane(c8, 0));
#else
        const float xn = r4.x * invW, yn = r4.y * invH, wn = r4.z * invW, hn = r4.w * invH;
        const float pxn = xf.x * invW, pyn = xf.y * invH;
        const bool widePos = needs_wide_norm(xn, yn, wn, hn, pxn, pyn);
        pack_rect_norm(xn, yn, wn, hn, widePos, rect);
        const float mul = widePos ? 4096.0f : 32768.0f;
        const float bPos = widePos ? 0.0f : 0.5f;
        pivot[0]    = pack_i16_sat((pxn - bPos) * mul);
        pivot[1]    = pack_i16_sat((pyn - bPos) * mul);
        rotRad      = xf.z;
        aux[0]      = pack_unorm16(uvScaleX);
        aux[1]      = pack_unorm16(uvScaleY);
        aux[2]      = pack_pad_u15(padUMin);
        aux[3]      = pack_ndc_z(ndcZ);
        packedMeta  = (baseMeta & ~ITEM_META_WIDE_NORM_BIT) | (widePos ? ITEM_META_WIDE_NORM_BIT : 0u);
        colorPacked = pack_rgba8(c4.x, c4.y, c4.z, c4.w);
#endif
    }
};
static_assert(sizeof(ItemFxInstance) == 32 && alignof(ItemFxInstance) == 32 &&
              offsetof(ItemFxInstance, rect) == 0u &&
              offsetof(ItemFxInstance, pivot) == 8u &&
              offsetof(ItemFxInstance, rotRad) == 12u &&
              offsetof(ItemFxInstance, aux) == 16u &&
              offsetof(ItemFxInstance, packedMeta) == 24u &&
              offsetof(ItemFxInstance, colorPacked) == 28u,
              "ItemFxInstance must be exactly 32 bytes (1/2 L1 cacheline)");

struct alignas(16) PullLayerDesc {
    float row0[4] = { 1.0f, 0.0f, 0.0f, 1.0f }; // (invH[0], invH[1], invH[2], uvScaleX)
    float row1[4] = { 0.0f, 1.0f, 0.0f, 1.0f }; // (invH[3], invH[4], invH[5], uvScaleY)
    float row2[4] = { 0.0f, 0.0f, 1.0f, 0.0f }; // (invH[6], invH[7], invH[8], halfTexel)
    float rect[4] = { 0.0f, 0.0f, 1.0f, 1.0f }; // (minX, minY, maxX, maxY) tight Early-Reject AABB
    float col[4]  = { 1.0f, 1.0f, 1.0f, 1.0f }; // (r, g, b, a)
    float meta[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // (bit_cast<float>(packedMeta), 0, 0, float(fxTapeOff))

    // Bit layout of packedMeta (u32):
    // [0..11] texSlice (0..4095), [12..14] texTier (0..3=2DArray, 4=dyn2D),
    // [15..19] blendMode (Blend), [20..21] mode (0=solid,1=tex),
    // [22..26] fxChainId (0=none, 1..16=itemChain), [27..31] flags (bit27=is3D)
    static constexpr u32 pack_meta(
        u32 texSlice, u32 texTier, u32 blendMode, u32 mode, u32 fxChainId, u32 flags = 0u
    ) noexcept {
        return (texSlice & 0xFFFu) |
               ((texTier & 0x7u) << 12u) |
               ((blendMode & 0x1Fu) << 15u) |
               ((mode & 0x3u) << 20u) |
               ((fxChainId & 0x1Fu) << 22u) |
               ((flags & 0x1Fu) << 27u);
    }

    [[nodiscard]] inline u32 packed_meta() const noexcept { return std::bit_cast<u32>(meta[0]); }
    [[nodiscard]] inline u32 blend_mode()  const noexcept { return (packed_meta() >> 15u) & 0x1Fu; }
    [[nodiscard]] inline u32 layer_mode()  const noexcept { return (packed_meta() >> 20u) & 0x3u; }
    [[nodiscard]] inline u32 fx_chain_id() const noexcept { return (packed_meta() >> 22u) & 0x1Fu; }

    inline void set_color(float r, float g, float b, float a) noexcept {
        col[0] = r; col[1] = g; col[2] = b; col[3] = a;
    }

    inline void set_tex_scale(float uvScaleX, float uvScaleY, float halfTexel) noexcept {
        row0[3] = uvScaleX;
        row1[3] = uvScaleY;
        row2[3] = halfTexel;
    }

    inline void set_meta(
        u32 texSlice, u32 texTier, u32 blendMode, u32 mode, u32 fxChainId,
        u32 fxTapeOff = 0u, u32 flags = 0u
    ) noexcept {
        const u32 pm = pack_meta(texSlice, texTier, blendMode, mode, fxChainId, flags);
        meta[0] = std::bit_cast<float>(pm);
        meta[1] = 0.0f;
        meta[2] = 0.0f;
        meta[3] = static_cast<float>(fxTapeOff);
    }

    // Bake exact 2D inverse affine transform (screen coords -> local [0..1] UV) + tight Early-Reject AABB!
    inline void set_2d_rect(
        float x0, float y0, float w, float h,
        float cx, float cy, float rotRad = 0.0f, float pad = 0.0f
    ) noexcept {
        const float invW = (w > 1e-6f) ? (1.0f / w) : 0.0f;
        const float invH = (h > 1e-6f) ? (1.0f / h) : 0.0f;
        row2[0] = 0.0f;
        row2[1] = 0.0f;
        row2[2] = 1.0f;
        if (__builtin_expect(rotRad == 0.0f, 1)) {
            row0[0] = invW;
            row0[1] = 0.0f;
            row0[2] = -x0 * invW;
            row1[0] = 0.0f;
            row1[1] = invH;
            row1[2] = -y0 * invH;
            rect[0] = x0 - pad;
            rect[1] = y0 - pad;
            rect[2] = x0 + w + pad;
            rect[3] = y0 + h + pad;
            return;
        }
        const float c = std::cos(rotRad);
        const float s = -std::sin(rotRad); // R(-rotRad)
        row0[0] =  c * invW;
        row0[1] = -s * invW;
        row0[2] = (cx - x0 - cx * c + cy * s) * invW;
        row1[0] =  s * invH;
        row1[1] =  c * invH;
        row1[2] = (cy - y0 - cx * s - cy * c) * invH;
        const float cf = c;
        const float sf = -s;
        const float ex0 = x0 - pad, ey0 = y0 - pad;
        const float ex1 = x0 + w + pad, ey1 = y0 + h + pad;
        const float xs[4] = { ex0, ex1, ex1, ex0 };
        const float ys[4] = { ey0, ey0, ey1, ey1 };
        float minX = 1e30f, minY = 1e30f, maxX = -1e30f, maxY = -1e30f;
        for (u32 k = 0u; k < 4u; ++k) {
            const float dx = xs[k] - cx, dy = ys[k] - cy;
            const float wx = dx * cf - dy * sf + cx;
            const float wy = dx * sf + dy * cf + cy;
            if (wx < minX) minX = wx;
            if (wx > maxX) maxX = wx;
            if (wy < minY) minY = wy;
            if (wy > maxY) maxY = wy;
        }
        rect[0] = minX; rect[1] = minY; rect[2] = maxX; rect[3] = maxY;
    }

    // Theorem 2.1: Exact 3D Planar Homography Pullback H^-1 from column-major 4x4 MVP matrix!
    // Maps local plane (u, v, 0, 1) -> screen pixel (px, py) and computes exact analytical adj(H)/det(H).
    inline bool set_homography_3d(const float mvpColMajor[16], float vpW, float vpH, float pad = 0.0f) noexcept {
        // Clip coords for [u, v, 0, 1]:
        // X = m0*u + m4*v + m12, Y = m1*u + m5*v + m13, W = m3*u + m7*v + m15
        // Screen px = (X*0.5 + W*0.5)*vpW / W, py = (W*0.5 - Y*0.5)*vpH / W
        const float hw = 0.5f * vpW;
        const float hh = 0.5f * vpH;
        const float h00 = (mvpColMajor[0]  + mvpColMajor[3])  * hw;
        const float h01 = (mvpColMajor[4]  + mvpColMajor[7])  * hw;
        const float h02 = (mvpColMajor[12] + mvpColMajor[15]) * hw;
        const float h10 = (mvpColMajor[3]  - mvpColMajor[1])  * hh;
        const float h11 = (mvpColMajor[7]  - mvpColMajor[5])  * hh;
        const float h12 = (mvpColMajor[15] - mvpColMajor[13]) * hh;
        const float h20 = mvpColMajor[3];
        const float h21 = mvpColMajor[7];
        const float h22 = mvpColMajor[15];

        const float c00 = h11 * h22 - h12 * h21;
        const float c01 = h02 * h21 - h01 * h22;
        const float c02 = h01 * h12 - h02 * h11;
        const float c10 = h12 * h20 - h10 * h22;
        const float c11 = h00 * h22 - h02 * h20;
        const float c12 = h02 * h10 - h00 * h12;
        const float c20 = h10 * h21 - h11 * h20;
        const float c21 = h01 * h20 - h00 * h21;
        const float c22 = h00 * h11 - h01 * h10;

        const float det = h00 * c00 + h01 * c10 + h02 * c20;
        if (std::fabs(det) < 1e-8f) return false;
        const float invDet = 1.0f / det;
        row0[0] = c00 * invDet; row0[1] = c01 * invDet; row0[2] = c02 * invDet;
        row1[0] = c10 * invDet; row1[1] = c11 * invDet; row1[2] = c12 * invDet;
        row2[0] = c20 * invDet; row2[1] = c21 * invDet; row2[2] = c22 * invDet;

        const float cu[4] = { 0.0f, 1.0f, 1.0f, 0.0f };
        const float cv[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        float minX = 1e30f, minY = 1e30f, maxX = -1e30f, maxY = -1e30f;
        u32 visibleCorners = 0u;
        for (u32 k = 0u; k < 4u; ++k) {
            const float w = h20 * cu[k] + h21 * cv[k] + h22;
            if (w <= 1e-5f) continue;
            const float px = (h00 * cu[k] + h01 * cv[k] + h02) / w;
            const float py = (h10 * cu[k] + h11 * cv[k] + h12) / w;
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
            ++visibleCorners;
        }
        if (visibleCorners == 0u) return false;
        rect[0] = minX - pad; rect[1] = minY - pad;
        rect[2] = maxX + pad; rect[3] = maxY + pad;
        return true;
    }
};
static_assert(sizeof(PullLayerDesc) == 96u && alignof(PullLayerDesc) == 16u &&
              std::is_standard_layout_v<PullLayerDesc> && std::is_trivially_copyable_v<PullLayerDesc>,
              "PullLayerDesc must be exactly 96 bytes (6 x vec4 std140, 0 dead padding)");

struct PullItemFxDesc {
    const Plan*  plan     = nullptr;
    const Epoch* epoch    = nullptr;
    Key          chainKey = 0ULL;
};

// Compute exact neighborhood halo radius (pixels) from 64-bit algebraWord — 0 => Direct Pull eligible!
// Checked=true validates alg!=0 & identity gate; Checked=false trusts caller-proven alg!=0 && !identityGate.
template <bool Checked = true>
[[nodiscard]] inline u16 compute_effect_halo_px(const FxCall& inv, u32 width, u32 height) noexcept {
    (void)width;
    (void)height;
    const u64 alg = inv.algebraWord;
    if constexpr (Checked) {
        if (alg == 0ULL) return 0u;
        if ((alg & effect_algebra::TRAIT_IDENTITY_GATE) != 0ULL && inv.env <= IDENTITY_EPSILON) return 0u;
    } else {
        assert(alg != 0ULL);
    }
    if ((alg & (effect_algebra::ABI_SAMPLE | effect_algebra::ABI_GEOM |
                effect_algebra::DOM_D2_HALO | effect_algebra::DOM_D4_MULTISCALE)) == 0ULL) [[likely]] {
        return 0u;
    }
    const u8 kOrd = effect_algebra::kernel_ordinal(alg);
    if (kOrd == effect_algebra::KERNEL_ORD_GAUSS_BLUR) {
        const u32 r = static_cast<u32>(inv.p0 * 2.5f + 1.0f);
        return static_cast<u16>(clamp<u32>(r, 4u, 64u));
    }
    if (kOrd == effect_algebra::KERNEL_ORD_EXTERNAL) {
        return ((alg & (effect_algebra::ABI_SAMPLE | effect_algebra::ABI_GEOM | effect_algebra::DOM_D2_HALO)) != 0ULL) ? 32u : 0u;
    }
    static constexpr MultiArray<u16, effect_algebra::KERNEL_ORD_COUNT> kHaloLut = {{
        16u, 16u, 16u, 16u, 16u, 48u, 16u, 48u, 32u
    }};
    return (kOrd < effect_algebra::KERNEL_ORD_COUNT) ? kHaloLut[kOrd] : 16u;
}

// COLD-PATH ADMISSION GATE (called ONCE at compile/edit/VM-hook):
// Validates schemaId + glslFnLen + algebraWord + EffectArena offsets ONCE and rejects invalid entries
// at the boundary -> guarantees Hot Path collect_item_fx_calls executes ZERO defensive branches!
bool admit_item_gpu_fx(
    Specs& specs,
    const effect_catalog::FxArena& fxArena,
    Spec& spec,
    u16 schemaId,
    u16 fxSlot,
    u16 padPx,
    u16 haloPx,
    u8  gridN,
    u16 extraSpecFlags,
    u8  entryFlags = 0u
) noexcept;

// HOT PATH (60 FPS): Compile-time specialized stage selector (`ProjectOnly=false` -> object shaders;
// `ProjectOnly=true` -> projective bitmap shaders). Zero EffectRegistry/EffectArena lookups!
template <bool ProjectOnly = false, usize Cap = MAX_ITEM_GPU_FX>
[[nodiscard]] [[gnu::always_inline]] inline u32 collect_item_fx_calls(
    const Specs& specs,
    const Spec& spec,
    u16 slot,
    float timeSec,
    float bass,
    float itemAlpha,
    FxCall (&outCalls)[Cap]
) noexcept {
    static_assert(Cap >= MAX_ITEM_GPU_FX,
                  "outCalls capacity must be >= MAX_ITEM_GPU_FX without runtime bounds checks");
    const Span<const GpuFxEntry> entries = specs.gpu_fx(spec);
    const u32 n = static_cast<u32>(entries.size());
    assert(n > 0u && n <= MAX_ITEM_GPU_FX);
    const GpuFxEntry* __restrict__ src = entries.data();
    u32 outCnt = 0u;
    for (u32 i = 0u; i < n; ++i) {
        const GpuFxEntry& e = src[i];
        const bool isProj = (e.entryFlags & gpu_fx_f::PROJECT) != 0u;
        if constexpr (ProjectOnly) {
            if (!isProj) continue;
        } else {
            if (__builtin_expect(isProj, 0)) continue;
        }
        assert(e.schemaId != 0u && e.algebraWord != 0ULL);
        FxCall& c = outCalls[outCnt++];
        c = FxCall{};
        c.algebraWord     = e.algebraWord;
        c.effectHash      = e.effectHash;
        c.slot            = slot;
        c.timeSec         = timeSec;
        c.env             = 1.0f;      // Clean wetMix=1.0 -> u_tape[o].y
        c.extra0          = bass;      // Clean audio bass -> u_tape[o].z
        c.alpha           = itemAlpha; // Clean itemAlpha  -> u_tape[o].w
        c.schemaId        = e.schemaId;
        c.instanceSlot    = e.instanceSlot;
        c.blockRegOff     = e.blockRegOff;
        c.blockFloatCount = e.blockFloatCount;
    }
    return outCnt;
}

// Pure GLSL ES 3.00 Mega-Shader Source Synthesizer (Zero Heap Allocation, Host + WASM)
// IsItemQuad=false: Fullscreen post-FX pass (Y-up OpenGL UV, clamped border)
// IsItemQuad=true:  Per-Item GPU Spec quad (Y-down 2D UV, branchless Zero-Alpha Border, u_tape[0].w itemAlpha)
template <bool IsItemQuad = false>
u32 synth_glsl(
    const Plan& plan,
    const Epoch& epoch,
    char* outBuf,
    u32 outCap,
    bool chunkedUv = false,
    bool fullWetSpec = false,
    const TapeSpec* constFoldSpec = nullptr
) noexcept;

// Unified Single-Pass Pull-Compositor GLSL ES 3.00 Synthesizer (Theorem 2.1 + 2.2)
// Fuses [Stage ABI_UV] -> [2D/3D Homography + Embedded Item FX Chains + Partitioned Blend] -> [Stage ABI_COLOR]
// into 1 SINGLE DRAW CALL directly onto fbo=0 (works both WITH and WITHOUT stage effects!).
// Supports Tier-2 JIT specialization: active sampler tiers, active solid/mask modes, exact fixedLayerCount unroll,
// stage FullWetSpec, AND constant-folded TapeSpec literals (Bit-Exact MAE = 0.0)!
// Contract: every element of itemChains has non-null plan & epoch (enforced at admission!).
template <bool HasNonOverBlend = false, bool IsGroupPull = false>
u32 synth_pull_compositor_glsl(
    const Plan* stagePlan,
    const Epoch* stageEpoch,
    Span<const PullItemFxDesc> itemChains,
    char* outBuf,
    u32 outCap,
    u16 pullSpecMask = PULL_SPEC_ALL,
    u8  fixedLayerCount = 0u,
    const TapeSpec* stageConstSpec = nullptr
) noexcept;

inline u32 synth_pull_compositor_glsl(
    const Plan& plan,
    const Epoch& epoch,
    char* outBuf,
    u32 outCap
) noexcept {
    return synth_pull_compositor_glsl<false, false>(&plan, &epoch, Span<const PullItemFxDesc>{}, outBuf, outCap);
}

// Pure-Math CPU Reference Evaluator for Theorem 2.2 Partitioned Blend + Early-Alpha Soundness
void eval_pull_pixel_partitioned(
    const PullLayerDesc* layersFrontToBack,
    u32 layerCount,
    u32 splitIdx,
    float px,
    float py,
    const float bgRgba[4],
    float outRgba[4]
) noexcept;

// Pure C++ WASM SIMD128 L2-Resident Software Chunk Compositor & Effect Kernel
// Shared identically across Bypass Tier A (SAB), Tier B (Zero-SAB Transferable Slab), & Tier C (1T)!
u32 exec_chunk_slab_simd128(
    SlabHeader& hdr,
    u8* rgbaOut,
    const PullLayerDesc* layersFrontToBack,
    u32 layerCount,
    const Transform2D& invUv,
    const ColorOp& colorOp
) noexcept;

// Order-sensitive 64-bit Zobrist hash for a stage sequence (supports 65,535+ external schemas!)
[[nodiscard]] Key stage_key(u32 kernelOrSchemaToken, u8 abiStage, u32 stagePos) noexcept;

// ============================================================================
// 4b. PHA 1: EDIT-LAYER COMPOSITE EFFECT REGIME TABLE (RADIX-64 GROUP + SWEEP-LINE)
// - Built on upgraded Group<UberFx, Mask::BITS, true> & Radix-64 Arena<FxSpan, Mask::BITS>
// - Zero 64-slot limit (scales to 256/512/1024+ slots seamlessly)
// - Supports +fx (add_span / hot_add) & -fx (remove_span / hot_remove) with 0 f^-1!
// ============================================================================
struct alignas(64) FxSpan {
    TimePoint startMs  = 0;
    TimePoint endMs    = 0;
    u32       slot     = 0u;
    u32       zRank    = 0u;
    FxCall    baseCall{};
};

constexpr u16 REGIME_FLAG_TIME_DYNAMIC = 1u << 0;
constexpr u16 REGIME_FLAG_AFFINE_FOLD  = 1u << 1;
constexpr u16 REGIME_FLAG_BOUNDED      = 1u << 2;
constexpr u16 REGIME_FLAG_KEYFRAMED    = 1u << 3;
constexpr u16 REGIME_FLAG_DIRECT_PULL  = 1u << 4; // 0 Halo & 0 ABI_SAMPLE => Single-Pass Pull-Compositor!

template <typename Mask = DefaultSlotMask>
struct alignas(64) Regime {
    TimePoint startMs        = 0;
    TimePoint endMs          = 0;
    Key       compositeKey   = 0ULL;
    u64       staticTileMask = 0ULL;
    Mask      activeFxBB{};
    Mask      activeZBB{};
    u16       epochBegin     = 0u;
    u16       epochCount     = 0u;
    u16       stageBegin     = 0u;
    u16       stageCount     = 0u;
    u16       tapeVec4Begin  = 0u;
    u16       tapeVec4Count  = 0u;
    u16       flags          = 0u;
    u16       maxHaloPx      = 0u; // Exact neighborhood halo radius (px) for Adaptive L2 Chunking
};

// Pure Codec alias for effect parameter keyframes (0 bespoke struct, 100% standard_layout!)
//   reg[3..15] = continuous floats (0x0000FFF8), reg[0..2] = metadata step
using FxTrackBlock = Codec<Block<16, 1>, MediaType::None, 0x0000FFF8ULL, 0ULL, 0x00000007ULL>;
static_assert(sizeof(FxTrackBlock) == 80 && std::is_standard_layout_v<FxTrackBlock> && std::is_trivially_copyable_v<FxTrackBlock>);

template <typename Mask = DefaultSlotMask>
struct alignas(64) RegimeTable {
    static constexpr usize CAPACITY = Mask::BITS;
    static constexpr u32 kMaxEpochs = FUSION_MAX_REGIMES * 2u;
    static constexpr u32 kMaxStages = FUSION_MAX_REGIMES * 4u;
    static constexpr u32 kMaxTapeVec4 = FUSION_TAPE_MAX_VEC4 * 4u;

    Arena<FxSpan, CAPACITY>                 spans;
    Group<UberFx, CAPACITY, true>           liveAffine;
    KfArena                                 fxKfArena;
    Arena<Track, CAPACITY>                  fxTracks;
    Arena<FxTrackBlock, CAPACITY>           fxBaseStates;
    // Dynamic lazy slabs: 0B BSS when idle, auto-grows cleanly on rebuild_sweep()!
    MultiArray<Regime<Mask>[], 64>          regimes;
    MultiArray<Epoch[], 64>                 epochs;
    MultiArray<Stage[], 128>                stages;
    MultiArray<float[], 256>                staticTape;

    u32 regimeCount  = 0u;
    u32 epochCount   = 0u;
    u32 stageCount   = 0u;
    u32 tapeVec4Used = 0u;
    u32 width        = 1920u;
    u32 height       = 1080u;
    u32 generation   = 0u;
    mutable u32 lastRegimeIdx = 0u;

    inline void reset() noexcept {
        spans.clear();
        liveAffine.reset();
        fxKfArena.reset_cursor();
        fxTracks.clear();
        fxBaseStates.clear();
        regimeCount  = 0u;
        epochCount   = 0u;
        stageCount   = 0u;
        tapeVec4Used = 0u;
        lastRegimeIdx = 0u;
    }

    // Enforces Zero-Compare Pre-Populated Default invariant: non-animated fxBaseStates[z].reg[3..9]
    // always mirror spans[z].baseCall so eval_regime_plan unconditionally copies all 7 floats (0 cmp/test).
    inline void sync_fx_base_defaults(u32 zRank) noexcept {
        if (!fxTracks.test_bit(zRank) || !spans.test_bit(zRank)) return;
        const FxCall& bc = spans[zRank].baseCall;
        const u32 animMask = fxTracks[zRank].animRegMaskLo;
        FxTrackBlock& base = fxBaseStates[zRank];
        if ((animMask & (1u << 3u)) == 0u) base.set_value<3u>(bc.env);
        if ((animMask & (1u << 4u)) == 0u) base.set_value<4u>(bc.p0);
        if ((animMask & (1u << 5u)) == 0u) base.set_value<5u>(bc.p1);
        if ((animMask & (1u << 6u)) == 0u) base.set_value<6u>(bc.p2);
        if ((animMask & (1u << 7u)) == 0u) base.set_value<7u>(bc.p3);
        if ((animMask & (1u << 8u)) == 0u) base.set_value<8u>(bc.extra0);
        if ((animMask & (1u << 9u)) == 0u) base.set_value<9u>(bc.extra1);
    }

    // Attach anonymous Keyframe<FxTrackBlock> directly to an effect span via unified 32B Track!
    // reg[3]=masterIntensity (-> call.env), reg[4..7]=p0..p3, reg[8..11]=extra0..extra3.
    template <typename TrackBlkT = FxTrackBlock>
    inline bool set_span_keyframes(
        u32 zRank,
        const Keyframe<TrackBlkT>* inKfs,
        u32 count,
        const TrackBlkT& baseFx,
        u32 defaultCurve = curve::CURVE_LINEAR
    ) noexcept {
        if (zRank >= CAPACITY || !inKfs || count == 0u) return false;
        Track tr;
        if (!tr.template bake_from_keyframes<TrackBlkT>(fxKfArena, inKfs, count, baseFx, defaultCurve)) {
            return false;
        }
        fxTracks.set(zRank, tr);
        FxTrackBlock base16;
        base16.clear();
        const usize copyN = (TrackBlkT::kFloatCount < 16u) ? TrackBlkT::kFloatCount : 16u;
        for (usize i = 0u; i < copyN; ++i) base16.set_value(i, baseFx.template get_value<float, 4>(i));
        base16.set_bit_word<0u>(baseFx.template get_bit_word<0u>());
        fxBaseStates.set(zRank, base16);
        sync_fx_base_defaults(zRank);
        return true;
    }

    // PHÉP CỘNG HÀM (+fx) tại zRank bất kỳ (0..CAPACITY-1)
    inline void add_span(u32 zRank, const FxSpan& sp) noexcept {
        if (zRank >= CAPACITY) return;
        spans.set(zRank, sp);
        sync_fx_base_defaults(zRank);
        if ((sp.baseCall.algebraWord & (effect_algebra::TRAIT_AFFINE_2D | effect_algebra::TRAIT_AFFINE_COLOR)) != 0ULL) {
            UberFx u = UberFx::identity();
            if ((sp.baseCall.algebraWord & effect_algebra::TRAIT_AFFINE_2D) != 0ULL) {
                const bool isZoom = ((sp.baseCall.flags & 1u) != 0u) || (sp.baseCall.p2 > 0.5f);
                const bool isMirror = ((sp.baseCall.flags & 2u) != 0u) || (sp.baseCall.p2 > 0.5f);
                const float fw = static_cast<float>(width > 0u ? width : 1920u);
                const float fh = static_cast<float>(height > 0u ? height : 1080u);
                u.uvTransform = isZoom
                    ? Transform2D::from_zoom(max(0.05f, sp.baseCall.p0), sp.baseCall.p1 * DEG_TO_RAD_F32, isMirror, fw, fh)
                    : Transform2D::from_shake(max(0.05f, sp.baseCall.p0), sp.baseCall.p1, sp.baseCall.extra0, sp.baseCall.extra1, fw, fh);
            } else {
                const float g = (sp.baseCall.p0 > 0.0f) ? sp.baseCall.p0 : 1.0f;
                u.colorTransfer = ColorOp::from_brightness(g);
                if (sp.baseCall.p2 != 0.0f) {
                    u.colorTransfer.emitR = u.colorTransfer.emitG = u.colorTransfer.emitB = sp.baseCall.p2;
                }
            }
            liveAffine.add(zRank, u);
        }
    }

    // PHÉP TÁCH HÀM (-fx) tại zRank bất kỳ: 0 f^-1, 0 trôi float, bảo toàn thứ tự Z!
    inline void remove_span(u32 zRank) noexcept {
        if (zRank >= CAPACITY) return;
        spans.erase(zRank);
        fxTracks.erase(zRank);
        fxBaseStates.erase(zRank);
        if (liveAffine.has(zRank)) {
            liveAffine.remove(zRank);
        }
    }

    // Sweep-Line Builder: Phân hoạch trục thời gian thành các khoảng bất biến [t_k, t_{k+1}),
    // mỗi khoảng là DUY NHẤT 1 Hiệu Ứng Tổng Hợp (Regime) với bảng offset u_tape[] cố định!
    void rebuild_sweep(u32 w, u32 h, effect_catalog::FxArena* fxArena = nullptr) noexcept {
        width = (w > 0u) ? w : 1920u;
        height = (h > 0u) ? h : 1080u;
        regimeCount = 0u;
        epochCount = 0u;
        stageCount = 0u;
        tapeVec4Used = 0u;
        lastRegimeIdx = 0u;
        ++generation;

        if (spans.empty()) return;

        // 1. Thu thập mọi điểm biên thời gian (+zRank tại startMs, -zRank tại endMs)
        // Anonymous 2xi64 sweep event: [0]=TimePoint t, [1]=(op<<16)|zRank (0=remove before 1=add)
        using SweepEv = MultiArray<i64, 2>;
        auto evLt = [](const SweepEv& a, const SweepEv& b) noexcept -> bool {
            return (a[0] != b[0]) ? (a[0] < b[0]) : (a[1] < b[1]);
        };

        MultiArray<SweepEv, CAPACITY * 2u> events;
        u32 evCount = 0u;
        spans.for_each_active([&](const FxSpan& sp, u32 z) {
            if (sp.endMs <= sp.startMs) return;
            if (evCount + 2u <= CAPACITY * 2u) {
                events[evCount++] = SweepEv{ { static_cast<i64>(sp.startMs), static_cast<i64>((1u << 16u) | (z & 0xFFFFu)) } };
                events[evCount++] = SweepEv{ { static_cast<i64>(sp.endMs),   static_cast<i64>(z & 0xFFFFu) } };
            }
        });
        if (evCount < 2u) return;

        // Sort events ascending (insertion sort / SortNet — cold edit path, 0 heap alloc)
        for (u32 i = 1u; i < evCount; ++i) {
            const SweepEv key = events[i];
            u32 j = i;
            while (j > 0u && evLt(key, events[j - 1u])) {
                events[j] = events[j - 1u];
                --j;
            }
            events[j] = key;
        }

        // 2. Quét 1 lượt trái -> phải: Cộng (+fx) / Tách (-fx) trên Arena<u8, CAPACITY> + Plan
        Arena<u8, CAPACITY> activeZ; // KHONG CO {}: Arena() calls clear_marks() only
        MultiArray<FxCall, FUSION_MAX_INPUT_EFFECTS> chainBuf;
        Plan tmpPlan; // KHONG CO {}: compile_chain() resets counts & writes only [0..count)

        u32 idx = 0u;
        while (idx < evCount && regimeCount < FUSION_MAX_REGIMES) {
            const TimePoint curT = static_cast<TimePoint>(events[idx][0]);
            while (idx < evCount && static_cast<TimePoint>(events[idx][0]) == curT) {
                const u32 packed = static_cast<u32>(events[idx][1]);
                const u16 zRank  = static_cast<u16>(packed & 0xFFFFu);
                if ((packed >> 16u) == 1u) activeZ.set(zRank, 1u);
                else                       activeZ.erase(zRank);
                ++idx;
            }
            if (idx >= evCount) break;
            const TimePoint nextT = static_cast<TimePoint>(events[idx][0]);
            if (nextT <= curT || activeZ.empty()) continue;

            // Trích xuất chuỗi FxCall đang hoạt động theo đúng thứ tự Z tăng dần
            u32 chainLen = 0u;
            Mask activeMask{};
            Mask activeZMask{};
            u16 regFlags = 0u;
            activeZ.for_each_active([&](const u8&, u32 z) {
                if (chainLen < FUSION_MAX_INPUT_EFFECTS) {
                    const FxSpan& sp = spans[z];
                    chainBuf[chainLen++] = sp.baseCall;
                    activeMask.set_bit(sp.slot);
                    activeZMask.set_bit(z);
                    if ((sp.baseCall.algebraWord & (effect_algebra::TRAIT_AFFINE_2D | effect_algebra::TRAIT_AFFINE_COLOR)) != 0ULL) {
                        regFlags |= REGIME_FLAG_AFFINE_FOLD;
                    }
                    if ((sp.baseCall.algebraWord & (effect_algebra::DOM_D5_TEMPORAL | effect_algebra::DOM_D6_AUDIO_SYNC)) != 0ULL) {
                        regFlags |= REGIME_FLAG_TIME_DYNAMIC;
                    }
                    if (fxTracks.test_bit(z)) {
                        regFlags |= REGIME_FLAG_KEYFRAMED;
                    }
                }
            });
            if (chainLen == 0u) continue;

            // Biên dịch 1 lần duy nhất toàn bộ tổ hợp thành 1 Composite Regime
            tmpPlan.compile_chain(chainBuf.data(), chainLen, width, height, effect_algebra::TileSum::full_active(), fxArena);
            if (tmpPlan.epochCount == 0u) continue;
            if (epochCount + tmpPlan.epochCount > kMaxEpochs ||
                stageCount + tmpPlan.stageCount > kMaxStages ||
                tapeVec4Used + tmpPlan.tapeVec4Used > kMaxTapeVec4) {
                break;
            }
            if (regimeCount >= regimes.capacity()) [[unlikely]] {
                regimes.ensure_capacity(regimeCount + 1u);
            }
            if (epochCount + tmpPlan.epochCount > epochs.capacity()) [[unlikely]] {
                epochs.ensure_zeroed(epochCount + tmpPlan.epochCount);
            }
            if (stageCount + tmpPlan.stageCount > stages.capacity()) [[unlikely]] {
                stages.ensure_zeroed(stageCount + tmpPlan.stageCount);
            }
            const u32 needTapeFloats = (tapeVec4Used + tmpPlan.tapeVec4Used) * 4u;
            if (needTapeFloats > staticTape.capacity()) [[unlikely]] {
                staticTape.ensure_zeroed(needTapeFloats);
            }

            Regime<Mask>& reg = regimes[regimeCount++];
            reg.startMs        = curT;
            reg.endMs          = nextT;
            reg.activeFxBB     = activeMask;
            reg.activeZBB      = activeZMask;
            reg.epochBegin     = static_cast<u16>(epochCount);
            reg.epochCount     = static_cast<u16>(tmpPlan.epochCount);
            reg.stageBegin     = static_cast<u16>(stageCount);
            reg.stageCount     = static_cast<u16>(tmpPlan.stageCount);
            reg.tapeVec4Begin  = static_cast<u16>(tapeVec4Used);
            reg.tapeVec4Count  = static_cast<u16>(tmpPlan.tapeVec4Used);

            Key compKey = 0x517CC1B727220A95ULL;
            u64 tileMask = 0ULL;
            bool allBounded = true;
            for (u32 e = 0u; e < tmpPlan.epochCount; ++e) {
                Epoch ep = tmpPlan.epochs[e];
                ep.stageBegin    = static_cast<u16>(stageCount + ep.stageBegin);
                ep.tapeVec4Begin = static_cast<u16>(tapeVec4Used + ep.tapeVec4Begin);
                epochs[epochCount++] = ep;
                compKey = ((compKey << 7u) | (compKey >> 57u)) ^ ep.pipelineKey;
                tileMask |= ep.tileMask64;
                if (ep.isBounded == 0u) allBounded = false;
            }
            for (u32 s = 0u; s < tmpPlan.stageCount; ++s) {
                stages[stageCount++] = tmpPlan.stages[s];
            }
            if (tmpPlan.tapeVec4Used > 0u) {
                std::memcpy(
                    staticTape.data() + (tapeVec4Used * 4u),
                    tmpPlan.paramTape.data(),
                    static_cast<usize>(tmpPlan.tapeVec4Used) * 16u
                );
                tapeVec4Used += tmpPlan.tapeVec4Used;
            }
            if (allBounded && tileMask != ~0ULL) regFlags |= REGIME_FLAG_BOUNDED;
            if (tmpPlan.canDirectPull != 0u)     regFlags |= REGIME_FLAG_DIRECT_PULL;
            reg.compositeKey   = compKey;
            reg.staticTileMask = tileMask;
            reg.flags          = regFlags;
            reg.maxHaloPx      = tmpPlan.maxHaloPx;
        }
    }

    // O(1) Cursor Hit + Binary Search on Seek
    [[nodiscard]] [[gnu::always_inline]] inline const Regime<Mask>* find_regime(TimePoint nowMs) const noexcept {
        if (regimeCount == 0u) return nullptr;
        if (lastRegimeIdx < regimeCount) {
            const Regime<Mask>& r = regimes[lastRegimeIdx];
            if (nowMs >= r.startMs && nowMs < r.endMs) return &r;
            if (lastRegimeIdx + 1u < regimeCount) {
                const Regime<Mask>& nextR = regimes[lastRegimeIdx + 1u];
                if (nowMs >= nextR.startMs && nowMs < nextR.endMs) {
                    ++lastRegimeIdx;
                    return &nextR;
                }
            }
        }
        u32 lo = 0u, hi = regimeCount;
        while (lo < hi) {
            const u32 mid = lo + ((hi - lo) >> 1u);
            if (regimes[mid].endMs <= nowMs) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < regimeCount && nowMs >= regimes[lo].startMs && nowMs < regimes[lo].endMs) {
            lastRegimeIdx = lo;
            return &regimes[lo];
        }
        return nullptr;
    }

    // Materialize a pre-baked Regime into a ready-to-execute Plan in O(epochs + stages) — 0 compile!
    inline void materialize_static_plan(const Regime<Mask>& reg, Plan& outPlan) const noexcept {
        outPlan.reset();
        outPlan.epochCount = reg.epochCount;
        outPlan.stageCount = reg.stageCount;
        outPlan.tapeVec4Used = reg.tapeVec4Count;
        outPlan.totalFboSwitches = reg.epochCount;
        outPlan.cachedWidth = width;
        outPlan.cachedHeight = height;
        outPlan.maxHaloPx = reg.maxHaloPx;
        outPlan.canDirectPull = ((reg.flags & REGIME_FLAG_DIRECT_PULL) != 0u) ? 1u : 0u;
        for (u32 e = 0u; e < reg.epochCount; ++e) {
            Epoch ep = epochs[reg.epochBegin + e];
            ep.stageBegin    = static_cast<u16>(ep.stageBegin - reg.stageBegin);
            ep.tapeVec4Begin = static_cast<u16>(ep.tapeVec4Begin - reg.tapeVec4Begin);
            outPlan.epochs[e] = ep;
        }
        for (u32 s = 0u; s < reg.stageCount; ++s) {
            outPlan.stages[s] = stages[reg.stageBegin + s];
        }
        if (reg.tapeVec4Count > 0u) {
            std::memcpy(
                outPlan.paramTape.data(),
                staticTape.data() + (reg.tapeVec4Begin * 4u),
                static_cast<usize>(reg.tapeVec4Count) * 16u
            );
        }
    }

    // Pha 3: Evaluate a Regime at exact timestamp nowMs:
    // - Static Regime: O(1) memcpy from staticTape (0 compile, 0 keyframe eval)
    // - Keyframed/Dynamic Regime: evaluates Keyframe<Effect<B>> Tracks -> Zero-Compile tape patch into u_tape[]!
    // Returns true if Zero-Compile fast tape patch was hit.
    inline bool eval_regime_plan(
        const Regime<Mask>& reg,
        TimePoint nowMs,
        Plan& outPlan,
        const Plan* prevPlan = nullptr,
        effect_catalog::FxArena* fxArena = nullptr
    ) const noexcept {
        if ((reg.flags & (REGIME_FLAG_TIME_DYNAMIC | REGIME_FLAG_KEYFRAMED)) == 0u) {
            materialize_static_plan(reg, outPlan);
            outPlan.boundFxArena = fxArena;
            return true;
        }
        MultiArray<FxCall, FUSION_MAX_INPUT_EFFECTS> chainBuf;
        u32 chainLen = 0u;
        reg.activeZBB.for_each_active([&](u32 z) {
            if (chainLen >= FUSION_MAX_INPUT_EFFECTS || !spans.test_bit(z)) return;
            const FxSpan& sp = spans[z];
            FxCall call = sp.baseCall;
            const i32 relMs = static_cast<i32>(nowMs - sp.startMs);
            call.timeSec = static_cast<float>(relMs) * 0.001f;
            if (fxTracks.test_bit(z)) {
                FxTrackBlock fxState = fxBaseStates[z];
                const Track& tr = fxTracks[z];
                tr.eval_direct(fxKfArena, relMs, fxState);
                // Zero-Compare Unconditional Store: fxBaseStates[z] holds pre-populated baseCall defaults
                // for every non-animated register, and eval_direct overwrites only animated channels.
                call.env    = fxState.get_value<float, 3u>();
                call.p0     = fxState.get_value<float, 4u>();
                call.p1     = fxState.get_value<float, 5u>();
                call.p2     = fxState.get_value<float, 6u>();
                call.p3     = fxState.get_value<float, 7u>();
                call.extra0 = fxState.get_value<float, 8u>();
                call.extra1 = fxState.get_value<float, 9u>();
                if (call.instanceSlot != 0xFFFFu && fxArena != nullptr) {
                    const u32 fCount = min<u32>(call.blockFloatCount, 12u);
                    for (u32 k = 0u; k < fCount; ++k) {
                        fxArena->set_reg_f32(call.instanceSlot, k, fxState.get_value<float, 4>(4u + k));
                    }
                }
            }
            chainBuf[chainLen++] = call;
        });
        if (chainLen == 0u) {
            outPlan.reset();
            return false;
        }
        if (prevPlan) {
            return outPlan.compile_or_patch(*prevPlan, chainBuf.data(), chainLen, width, height, effect_algebra::TileSum::full_active(), fxArena);
        }
        outPlan.compile_chain(chainBuf.data(), chainLen, width, height, effect_algebra::TileSum::full_active(), fxArena);
        return false;
    }

    // Pha 3: Pre-Warm PipeTT across ALL Regimes at Edit Time (reuses scratch Plan & GLSL buffer — 0 per-call heap allocs!)
    mutable AlignedPtr<Plan>   warmPlan_{};
    mutable AlignedPtr<char[]> warmGlsl_{};

    inline void prewarm_pipe_tt(PipeTT& tt, u32& outSynthesized, u32& outAlreadyWarm) const noexcept {
        outSynthesized = 0u;
        outAlreadyWarm = 0u;
        if (!warmPlan_) [[unlikely]] warmPlan_ = make_unique_aligned<Plan>();
        if (!warmGlsl_) [[unlikely]] warmGlsl_ = make_unique_aligned_uninit<char[]>(FUSION_GLSL_SCRATCH_BYTES);
        if (!warmPlan_ || !warmGlsl_) return;
        for (u32 r = 0u; r < regimeCount; ++r) {
            const Regime<Mask>& reg = regimes[r];
            materialize_static_plan(reg, *warmPlan_);
            for (u32 e = 0u; e < warmPlan_->epochCount; ++e) {
                const Epoch& ep = warmPlan_->epochs[e];
                if (ep.isGeomBarrier != 0u) continue;
                const Key key = ep.pipelineKey | 1ULL;
                if (tt.probe_direct(key) != nullptr) {
                    ++outAlreadyWarm;
                    continue;
                }
                const u32 glslLen = synth_glsl(*warmPlan_, ep, warmGlsl_.get(), FUSION_GLSL_SCRATCH_BYTES);
                if (glslLen > 0u) {
                    tt.write(key, PipeData{ 0u, -1, -1, 0u, 0u, 0xFFFFu, 1u });
                    ++outSynthesized;
                }
            }
        }
    }
};

// Fast O(1) tape packer for a pre-compiled single-epoch external/VM ItemFX chain (skips compile_or_patch!)
u32 pack_item_chain_tape_fast(
    const Plan& chainPlan,
    const Epoch& chainEpoch,
    const FxCall* calls,
    u32 callCount,
    u32 itemW,
    u32 itemH,
    float* dstTape,
    u32 maxVec4s,
    effect_catalog::FxArena* fxArena = nullptr
) noexcept;

// Synthesize Hardware-Instanced Mega-Item-FX Fragment Shader (0..16 ItemFX chains + active-tier/mode specialization!)
u32 synth_item_batch_instanced_glsl(
    Span<const PullItemFxDesc> itemChains,
    u16 batchSpecMask,
    char* outBuf,
    u32 outCap
) noexcept;

// Fast direct tape packing directly from Spec::gpu_fx without constructing intermediate 64B FxCall copies!
u32 pack_spec_chain_tape_fast(
    const Specs& specs,
    effect_catalog::FxArena& fxArena,
    const Plan& chainPlan,
    const Epoch& chainEpoch,
    const Spec& spec,
    float timeSec,
    float bass,
    float itemAlpha,
    float* dstTape,
    u32 maxVec4s
) noexcept;

// ============================================================================
// 5. SELF-CONTAINED PER-RENDER FUSION GPU ENGINE (ZERO MUTABLE GLOBALS!)
// ============================================================================
// Optional Tier-1 PullGroup descriptor (anonymous 2xVec4f: [0]={clipX0,clipY0,clipX1,clipY1}, [1]={opacity,radiusPx,clipMode,0})
using PullGroupClip = MultiArray<Vec4f, 2>;

class FuseGpu {
public:
    FuseGpu() noexcept = default;
    ~FuseGpu() noexcept;
    FuseGpu(const FuseGpu&) = delete;
    FuseGpu& operator=(const FuseGpu&) = delete;
    FuseGpu(FuseGpu&& other) noexcept : impl_(other.impl_) { other.impl_ = nullptr; }
    FuseGpu& operator=(FuseGpu&& other) noexcept;

    [[nodiscard]] Rcu<Plan>& plan_rcu() noexcept;
    [[nodiscard]] PipeTT& pipe_tt() noexcept;

#if defined(__EMSCRIPTEN__)
    bool init(render::StateManager& gpuState) noexcept;
    void bind_static_texture(render::StateManager& gpuState, u32 slot, u32 texId, u32 width, u32 height) noexcept;
    void bind_backdrop_tex(render::StateManager& gpuState, GLuint texId) noexcept;
    void bind_prev_tex(render::StateManager& gpuState, GLuint prevTex) noexcept;
    void upload_audio_fft(render::StateManager& gpuState, const float bands32[32]) noexcept;
    void release_graph_targets() noexcept;

    u32  prewarm_regimes(render::StateManager& gpuState, const RegimeTable<DefaultSlotMask>& tbl) noexcept;
    u32  poll_async_compiles(render::StateManager& gpuState) noexcept;
    u32  step_lookahead_precompile(
        render::StateManager& gpuState,
        const RegimeTable<DefaultSlotMask>& tbl,
        double nowMs,
        double horizonMs,
        u32 maxStarts = 1u
    ) noexcept;
    bool request_tier2_async(render::StateManager& gpuState, const Plan& plan, const Epoch& epoch) noexcept;
    bool is_tier2_ready(render::StateManager& gpuState, const Epoch& epoch) noexcept;
    [[nodiscard]] u32  tier2_deopt_count() const noexcept;
    [[nodiscard]] bool epoch_has_invariant_spec(const Epoch& epoch) const noexcept;
    [[nodiscard]] bool last_pull_has_invariant_spec() const noexcept;

    void run(
        render::StateManager& gpuState,
        const Plan& plan,
        const Epoch& epoch,
        GLuint inTex,
        const float* chunkXform4 = nullptr,
        const float* srcChunkXform4 = nullptr,
        const float* srcChunkClamp4 = nullptr
    ) noexcept;

    bool run_tile_quads(
        render::StateManager& gpuState,
        const Plan& plan,
        const Epoch& epoch,
        GLuint inTex,
        const float* tileUvRects4,
        u32 rectCount
    ) noexcept;

    bool draw_tile_program(
        render::StateManager& gpuState,
        GLuint prog,
        GLuint inTex,
        const float* tileUvRects4,
        u32 rectCount
    ) noexcept;

    bool run_item_quad(
        render::StateManager& gpuState,
        const Plan& plan,
        const Epoch& epoch,
        GLuint inTex,
        float quadX, float quadY, float quadW, float quadH,
        float pivotX, float pivotY, float rotRad, float padPx,
        float invTargetW2, float negInvTargetH2, float ndcZ,
        u32 gridN = 1u
    ) noexcept;

    bool run_item_batch_instanced(
        render::StateManager& gpuState,
        Span<const PullItemFxDesc> itemChains,
        u16 batchSpecMask,
        Span<const float> unifiedTapeFloats,
        Span<const ItemFxInstance> instances,
        const GLuint texArrayHandles[4],
        const GLuint dynLayerTextures[4],
        u32 viewportW,
        u32 viewportH
    ) noexcept;

    bool run_pull_direct(
        render::StateManager& gpuState,
        const Plan* stagePlan,
        const Epoch* stageEpoch,
        Span<const PullItemFxDesc> itemChains,
        Span<const float> unifiedTapeFloats,
        Span<const PullLayerDesc> layersFrontToBack,
        u32 blendSplitIdx,
        const GLuint texArrayHandles[4],
        const GLuint dynLayerTextures[4],
        u32 viewportW,
        u32 viewportH,
        float bgR, float bgG, float bgB, float bgA,
        const PullGroupClip* groupClip = nullptr,
        u8* ioPullTier2State = nullptr
    ) noexcept;
#endif

private:
    struct Impl;
    Impl& ensure_impl() noexcept;
    Impl* impl_ = nullptr;
};

} // namespace effect
} // namespace stockcut
