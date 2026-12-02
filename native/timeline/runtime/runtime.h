// ============================================================================
// [KIẾN TRÚC STOCKFISH — PHA D: ĐƠN ENGINE TIMELINE + POST-FX COMPONENT & RENDER PASS PLANNER]:
// - Không tồn tại Engine Timeline thứ 2 sao chép RuntimeProperties / Keyframes / Intervals.
// - FxComp (128 bytes = 2 L1 Cachelines, Zero Implicit Padding) chỉ giữ thông số
//   Post-Processing FX & Hash Seed được Compiler nạp 1 lần duy nhất cùng với Position<>.
// - RenderPassPlanner (Timeline<Mask>) đọc thẳng trạng thái active từ Position<> để dựng
//   RenderPass DAG + BlurKernel + PlanTT cho renderer.cpp.
// ============================================================================
#pragma once
#include "types.h"
#include "memory.h"
#include "ds.h"
#include "timeline/bitboard.h"
#include "timeline/group.h"
#include "cache/zobrist.h"
#include "core/history.h"
#include "core/mark.h"
#include "effect/fuse.h"
#include <limits>

namespace stockcut {
template <typename Mask> class Position;
}

namespace stockcut::timeline::project {
class JsonReader;
}

namespace stockcut::timeline::runtime {
constexpr u32 RUNTIME_TIMELINE_CAPACITY = MAX_TIMELINE_SLOTS;
constexpr u32 RUNTIME_INTERVAL_CHUNK_SHIFT = 5u;
constexpr u32 RUNTIME_INTERVAL_CHUNK_COUNT = 256u;
constexpr u8 RUNTIME_FRAME_FLAG_ZOOM_TILT_BASS = 1u;
constexpr u8 RUNTIME_FRAME_FLAG_LINEAR_TRANS   = 2u;
constexpr u8 RUNTIME_FRAME_FLAG_POST_PROCESS   = 4u;
constexpr u8 RUNTIME_ITEM_FX_FLAG_HAS_EFFECT    = 4u;
constexpr u8 RUNTIME_ITEM_FX_FLAG_BASS_REACTIVE = 8u;

enum RuntimeLoadStatus : u32 {
    RUNTIME_LOAD_OK = 0,
    RUNTIME_LOAD_COMPILE_FAILED = 1,
    RUNTIME_LOAD_RECORD_CAPACITY_EXCEEDED = 2,
    RUNTIME_LOAD_INVALID_COMPILED_RECORD = 3,
    RUNTIME_LOAD_UNSUPPORTED_FEATURE = 4
};

constexpr u32 RUNTIME_EFFECT_KIND_COUNT = EFFECT_KIND_NB;

enum class RuntimePassKind : u8 {
    ClearScene = 0,
    DrawLayer,
    Downsample,
    GaussianHorizontal,
    GaussianVertical,
    CompositeBlur,
    CompositeGlow,
    CompositeSceneBlur,
    CopyScene,
    FuseFxChain,
    BloomPyramid,
    BeginGroup,
    EndGroup,
    PullGroup,
    Count,
    Sentinel = 0xFFu
};
constexpr u32 RUNTIME_PASS_KIND_COUNT =
    static_cast<u32>(RuntimePassKind::Count);
constexpr u32 RUNTIME_MAX_BLOOM_OPS = 16u;
using PassKindBitmask = EnumBitmask<RuntimePassKind, u32>;
using EffectKindBitmask = EnumBitmask<EffectKind, u32>;

[[nodiscard]] constexpr u8 pack_bloom_pass_meta(u32 opIdx, u32 levelCount, bool useColor) noexcept {
    return static_cast<u8>((opIdx & 0x0Fu) | ((levelCount & 0x07u) << 4u) | (useColor ? 0x80u : 0x00u));
}
[[nodiscard]] constexpr u32 bloom_pass_op_idx(u8 meta) noexcept { return static_cast<u32>(meta & 0x0Fu); }
[[nodiscard]] constexpr u32 bloom_pass_level_count(u8 meta) noexcept { return static_cast<u32>((meta >> 4u) & 0x07u); }
[[nodiscard]] constexpr bool bloom_pass_use_color(u8 meta) noexcept { return (meta & 0x80u) != 0u; }

// Semantic 64-byte Bloom Pyramid descriptor (replaces 15 synthetic Bloom/CopyScene passes + lookahead peephole!)
struct alignas(16) BloomOp {
    MultiArray<float, 7> weights; // 0..27  (28B: normalized dual-Gaussian mip weights)
    float intensity;              // 28..31 (4B)
    float bloomFactor;            // 32..35 (4B)
    float threshold;              // 36..39 (4B)
    float tolerance;              // 40..43 (4B)
    float aa;                     // 44..47 (4B)
    float colorR;                 // 48..51 (4B)
    float colorG;                 // 52..55 (4B)
    float colorB;                 // 56..59 (4B)
    float fadeEnv;                // 60..63 (4B: live uniform patched directly by UniformJob!)
};
static_assert(sizeof(BloomOp) == 64 && alignof(BloomOp) == 16,
              "BloomOp must be exactly 64 bytes with zero padding");

constexpr u8 UNIFORM_JOB_FLAG_HAS_FADE     = 1u << 0;
constexpr u8 UNIFORM_JOB_FLAG_SAME_AS_PREV = 1u << 1;

struct alignas(16) UniformJob {
    u16 passIdx;          // 0..1: index in output.passes[]
    u16 itemIdx;          // 2..3: pre-resolved index in output.items[] (0 slotMap indirection!)
    u16 slot;             // 4..5: pre-resolved slot in items_[] (0 pass.slot load!)
    u8  sameRunLen;       // 6: total identical-param run length [1..255] starting at cluster leader (0 flag branch!)
    u8  flags;            // 7: UNIFORM_JOB_FLAG_*
    float preParam0;      // 8..11: precomputed shake_scale_boost OR bakedPassParam1
    float preParam1;      // 12..15: baked effectIntensity for ApplyShaderEffect
};
static_assert(sizeof(UniformJob) == 16 && alignof(UniformJob) == 16,
              "UniformJob must be 16 bytes (4 jobs per 64B cacheline)");

enum class DynFxKind : u8 {
    FlickerPeriodic = 0u, // !bass, Flicker, hashMask == FX_HASH_MASK_FLICKER
    ZoomPeriodic    = 1u, // !bass, Zoom,    hashMask == FX_HASH_MASK_ZOOM
    TimeOnly        = 2u, // !bass, hashMask == FX_HASH_MASK_TIME_ONLY (Shake, Intro, Glitch, ...)
    General         = 3u, // Bass-reactive or general multi-field hash
};

constexpr u8 DYN_FX_FLAG_VARIANT      = 1u << 0; // square / mirror
constexpr u8 DYN_FX_FLAG_SAME_AS_PREV = 1u << 1; // identical params & startMs as previous job in bucket

struct alignas(16) DynFxJob {
    u64 hashSeed;         // 0..7: pre-baked bakedEffectHashSeed (0 FxComp cache miss!)
    u16 itemIdx;          // 8..9: pre-resolved index in output.items[] (0 slotMap indirection!)
    u16 slot;             // 10..11: pre-resolved slot in items_[] (loaded ONLY at cluster leader!)
    DynFxKind kind;       // 12: pre-classified Stockfish evaluation kind
    u8  flags;            // 13: DYN_FX_FLAG_*
    u16 sameRunLen;       // 14..15: total identical-param run length [1..65535] starting at leader (0 flag branch!)
};
static_assert(sizeof(DynFxJob) == 16 && alignof(DynFxJob) == 16,
              "DynFxJob must be 16 bytes (4 jobs per 64B cacheline)");

enum class RuntimeGen : u8 {
    PURE_STATIC       = 0u, // bit0=0 (no dynFx), bit1=0 (no uniformJobs)
    DYN_FX_ONLY       = 1u, // bit0=1 (dynFx),    bit1=0 (no uniformJobs)
    UNIFORM_JOBS_ONLY = 2u, // bit0=0 (no dynFx), bit1=1 (uniformJobs)
    FULL_DYNAMIC_FX   = 3u, // bit0=1 (dynFx),    bit1=1 (uniformJobs)
};

constexpr u32 RUNTIME_MAX_DOWNSAMPLE_LEVELS = 7;

// Shared dual-Gaussian mip pyramid weight builder for BloomPyramid & isolated preview.
inline u32 init_bloom_op_weights(
    BloomOp& op,
    u32 width,
    u32 height,
    double radius,
    double stageHeight
) noexcept {
    u32 levelCount = 1u;
    u32 lw = (width >> 1u) > 1u ? (width >> 1u) : 1u;
    u32 lh = (height >> 1u) > 1u ? (height >> 1u) : 1u;
    while (levelCount < RUNTIME_MAX_DOWNSAMPLE_LEVELS && ((lw < lh ? lw : lh) >= 8u)) {
        lw = (lw >> 1u) > 1u ? (lw >> 1u) : 1u;
        lh = (lh >> 1u) > 1u ? (lh >> 1u) : 1u;
        ++levelCount;
    }
    const double safeStageH = (stageHeight > 1.0) ? stageHeight : 1.0;
    const double effRad = (radius > 0.0 ? radius : 1.0) * static_cast<double>(height) / safeStageH;
    const double centerA = std::log2(5.24 * (effRad > 0.05 ? effRad : 0.05));
    const double centerB = std::log2(14.3 * (effRad > 0.05 ? effRad : 0.05));
    constexpr double kInvTwoSigmaSq = 1.0 / (2.0 * 0.85 * 0.85);
    MultiArray<double, RUNTIME_MAX_DOWNSAMPLE_LEVELS> weights;
    double sumA = 0.0;
    double sumB = 0.0;
    for (u32 level = 0u; level < levelCount; ++level) {
        const double dA = static_cast<double>(level) - centerA;
        const double dB = static_cast<double>(level) - centerB;
        sumA += std::exp(-dA * dA * kInvTwoSigmaSq);
        sumB += std::exp(-dB * dB * kInvTwoSigmaSq);
    }
    double totalWeight = 0.0;
    for (u32 level = 0u; level < levelCount; ++level) {
        const double dA = static_cast<double>(level) - centerA;
        const double dB = static_cast<double>(level) - centerB;
        weights[level] =
            0.55 * std::exp(-dA * dA * kInvTwoSigmaSq) / (sumA > 1e-9 ? sumA : 1.0) +
            0.45 * std::exp(-dB * dB * kInvTwoSigmaSq) / (sumB > 1e-9 ? sumB : 1.0);
        totalWeight += weights[level];
    }
    const double invTotal = (totalWeight > 1e-9) ? (1.0 / totalWeight) : 1.0;
    for (u32 level = 0u; level < levelCount; ++level) {
        op.weights[level] = static_cast<float>(weights[level] * invTotal);
    }
    return levelCount;
}
constexpr u32 RUNTIME_BLUR_SCRATCH_TARGET_FIRST = 9;
constexpr u32 RUNTIME_RENDER_TARGET_COUNT =
    RUNTIME_BLUR_SCRATCH_TARGET_FIRST + RUNTIME_MAX_DOWNSAMPLE_LEVELS * 2;
constexpr u32 RUNTIME_MAX_PASSES_PER_ITEM = 24;
constexpr u32 RUNTIME_RENDER_PASS_CAPACITY =
    1 + RUNTIME_TIMELINE_CAPACITY * RUNTIME_MAX_PASSES_PER_ITEM;
constexpr u32 RUNTIME_BLUR_TAP_CAPACITY = 32;

// ============================================================================
// TẦNG RUNTIME: RenderPass (40 bytes — Zero Implicit Padding)
// ============================================================================
struct RenderPass {
    RuntimePassKind kind; // 0     (1B)
    u8 inputTarget;       // 1     (1B)
    u8 outputTarget;      // 2     (1B)
    u8 kernelIndex;       // 3     (1B)
    u32 slot;             // 4..7  (4B)
    u32 width;            // 8..11 (4B)
    u32 height;           // 12..15(4B)
    float radius;         // 16..19(4B)
    float intensity;      // 20..23(4B)
    float parameter0;     // 24..27(4B)
    float parameter1;     // 28..31(4B)
    float parameter2;     // 32..35(4B)
    float parameter3;     // 36..39(4B)
};
static_assert(sizeof(RenderPass) == 40,
              "RenderPass must be 40 bytes with zero padding");

struct BlurKernel {
    u8 tapCount;          // 0     (1B)
    u8 levelCount;        // 1     (1B)
    u16 kernelFlags;      // 2..3  (2B)
    MultiArray<float, RUNTIME_BLUR_TAP_CAPACITY + 1> weights; // 4..135 (132B)
};
static_assert(sizeof(BlurKernel) == 136,
              "BlurKernel must be 136 bytes with zero padding");

struct RenderTarget {
    u32 width;            // 0..3  (4B)
    u32 height;           // 4..7  (4B)
};
static_assert(sizeof(RenderTarget) == 8,
              "RenderTarget must be 8 bytes with zero padding");

// ============================================================================
// TẦNG POST-FX COMPONENT (128 bytes = 2 L1 Cachelines — Zero Implicit Padding)
// Thay thế hoàn toàn RuntimeItem (3,928 bytes) — giảm 96.7% RAM / slot.
// ============================================================================
enum FxBoolFlags : u8 {
    FX_FLAG_NONE              = 0,
    FX_FLAG_SQUARE            = 1u << 0,
    FX_FLAG_MIRROR            = 1u << 1,
    FX_FLAG_BASS_SOURCE       = 1u << 2,
    FX_FLAG_HAS_COLOR         = 1u << 3,
    FX_FLAG_STANDALONE_EFFECT = 1u << 4
};

struct alignas(64) FxComp {
    // --- CACHELINE 0 (0..63): 60 FPS HOT RUNTIME STATE (1 single L1 cacheline fetch!) ---
    double startMs = 0.0;                     //  0.. 7
    double endMs = 0.0;                       //  8..15
    u64 bakedEffectHashSeed = 0ULL;           // 16..23
    u64 bakedEffectHashMask = 0ULL;           // 24..31
    float effectSpeed = 0.0f;                 // 32..35
    float effectBrightness = 0.0f;            // 36..39
    float effectBase = 0.0f;                  // 40..43
    float effectAmplitude = 0.0f;             // 44..47
    float effectPhase = 0.0f;                 // 48..51
    float effectTilt = 0.0f;                  // 52..55
    float bakedTimeHashScale = 0.0f;          // 56..59
    EffectKind effect = EffectKind::None;     // 60
    u8 fxFlags = 0u;                          // 61
    u8 bakedEffectFlags = 0u;                 // 62
    u8 active = 0u;                           // 63
    // --- CACHELINE 1 (64..127): COLD AUTHORING & PASS-SETUP PARAMS ---
    u32 resourceId = 0u;                      // 64..67
    u32 type = 0u;                            // 68..71 (MediaType)
    i32 zIndex = 0;                           // 72..75
    float effectRadius = 0.0f;                // 76..79
    float effectIntensity = 0.0f;             // 80..83
    float effectFade = 0.0f;                  // 84..87
    float effectThreshold = 0.0f;             // 88..91
    float effectBloomFactor = 0.0f;           // 92..95
    float effectTolerance = 0.0f;             // 96..99
    float effectAa = 0.0f;                    // 100..103
    MultiArray<float, 3> effectColor;         // 104..115
    FadeEnv bakedFadeEnvelope;                // 116..123
    float bakedPassParam1 = 0.0f;             // 124..127

    [[nodiscard]] constexpr bool effectSquare() const noexcept { return (fxFlags & FX_FLAG_SQUARE) != 0u; }
    [[nodiscard]] constexpr bool effectMirror() const noexcept { return (fxFlags & FX_FLAG_MIRROR) != 0u; }
    [[nodiscard]] constexpr bool effectBassSource() const noexcept { return (fxFlags & FX_FLAG_BASS_SOURCE) != 0u; }
    [[nodiscard]] constexpr bool effectHasColor() const noexcept { return (fxFlags & FX_FLAG_HAS_COLOR) != 0u; }
    [[nodiscard]] constexpr bool is_standalone_effect() const noexcept { return (fxFlags & FX_FLAG_STANDALONE_EFFECT) != 0u; }
    inline void set_fx_flag(u8 bit, bool enabled) noexcept {
        if (enabled) fxFlags |= bit;
        else fxFlags &= static_cast<u8>(~bit);
    }
};
static_assert(sizeof(FxComp) == 128 &&
              offsetof(FxComp, active) == 63 &&
              offsetof(FxComp, resourceId) == 64,
              "FxComp must be 128 bytes: CL0 Hot Runtime (0..63), CL1 Cold Meta (64..127)");


struct BassMeta {
    double hop = 0.0;
    u32 offset = 0;
    u32 count = 0;
};
static_assert(sizeof(BassMeta) == 16);

// ============================================================================
// TẦNG FRAME FX LIVE STATE (32 bytes — Bỏ 56B RuntimeProperties + 8B Hash)
// ============================================================================
struct FrameItem {
    float effectIntensity; // 0..3
    float effectScale;     // 4..7
    float effectRotation;  // 8..11
    float effectShiftX;    // 12..15
    float effectShiftY;    // 16..19
    float elapsedMsF;      // 20..23
    u32 slot;              // 24..27
    i32 zIndex;            // 28..31
};
static_assert(sizeof(FrameItem) == 32,
              "FrameItem must be 32 bytes with zero implicit padding");

// ============================================================================
// TẦNG RUNTIME FRAME CONTAINER: Frame (Zero Implicit Padding)
// ============================================================================
template <typename Mask = DefaultSlotMask>
struct Frame
{
    using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<Mask::BITS>>;
    template <typename T>
    using SlotArr = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], Mask::BITS>, MultiArray<T, Mask::BITS>>;
    using PassArr = std::conditional_t<Mask::kIsDynamic, MultiArray<RenderPass[], 128>, MultiArray<RenderPass, RUNTIME_RENDER_PASS_CAPACITY>>;
    using StageFxArr = std::conditional_t<Mask::kIsDynamic, MultiArray<effect::FxCall[], 0>, MultiArray<effect::FxCall, effect::FUSION_MAX_INPUT_EFFECTS>>;
    using BloomOpArr = std::conditional_t<Mask::kIsDynamic, MultiArray<BloomOp[], 0>, MultiArray<BloomOp, RUNTIME_MAX_BLOOM_OPS>>;
    // --- Nhóm 8-byte ---
    double timeMs;                                                       // 0..7   (8B)
    Mask activeMask;                                                     // Mask::BLOCK_COUNT * 8B
    u64 frameZobristKey;                                                 // 8B
    u64 effectDynamicZobrist;                                            // 8B
    u64 stageAuxMask;                                                    // 8B: pre-aggregated aux_bits across all stageFxCalls
    Mask activeFusibleEffectsBB;                                         // Mask::BLOCK_COUNT * 8B
    MediaTypeBitboardMap byTypeMap;                                      // 64B (1 cacheline)
    // --- Các mảng dữ liệu (tĩnh cho Mask<u64[N]>, tự co giãn cho Mask<u64[], B>) ---
    SlotArr<FrameItem> items;
    PassArr passes;
    SlotArr<BlurKernel> kernels;
    StageFxArr stageFxCalls;                                             // Pre-validated FxCall slab (0 float->u16!)
    BloomOpArr bloomOps;                                                 // Semantic BloomPyramid descriptors (0 peephole!)
    MultiArray<RenderTarget, RUNTIME_RENDER_TARGET_COUNT> targets;
    SlotArr<SlotIdx> slotMap;
    // --- Nhóm trường nhỏ (24 bytes — ZERO padding!) ---
    u32 itemCount;                                                       // 4B
    u32 passCount;                                                       // 4B
    u32 kernelCount;                                                     // 4B
    PassKindBitmask passKindMask;                                        // 4B
    u16 activeEffectCount;                                               // 2B
    u16 stageFxCount;                                                    // 2B (replaces old padFrame!)
    u16 bloomOpCount;                                                    // 2B (replaces old padFrame!)
    u8 hasBassReactiveItem;                                              // 1B
    u8 hasZoomTiltBass;                                                  // 1B

    inline void ensure_slot_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > items.capacity()) [[unlikely]] {
                items.ensure_zeroed(needed);
                kernels.ensure_zeroed(needed);
                slotMap.ensure_zeroed(needed);
            }
            if (passes.capacity() < 128u) [[unlikely]] {
                passes.ensure_zeroed(128u);
            }
        }
    }
    [[gnu::always_inline]] inline void ensure_pass_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > passes.capacity()) [[unlikely]] {
                passes.ensure_zeroed(needed);
            }
        }
    }
    [[gnu::always_inline]] inline void ensure_stage_fx_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > stageFxCalls.capacity()) [[unlikely]] {
                stageFxCalls.ensure_zeroed(max(needed, 16u));
            }
        }
    }
    [[gnu::always_inline]] inline void ensure_bloom_op_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > bloomOps.capacity()) [[unlikely]] {
                bloomOps.ensure_zeroed(max(needed, 4u));
            }
        }
    }
    inline u32 slot_capacity() const noexcept {
        if constexpr (Mask::kIsDynamic) return items.capacity();
        else return static_cast<u32>(Mask::BITS);
    }
    inline bool hasLinearTransition() const noexcept { return (hasZoomTiltBass & RUNTIME_FRAME_FLAG_LINEAR_TRANS) != 0u; }
    inline bool hasPostProcessingEffect() const noexcept {
        return (hasZoomTiltBass & RUNTIME_FRAME_FLAG_POST_PROCESS) != 0u || stageFxCount > 0u || bloomOpCount > 0u;
    }
    // O(1) Visual-Only Frame Bypass (ZERO PlanTT, ZERO FrameItem[], ZERO RenderPass[] when 0 stage FX active!)
    [[gnu::always_inline]] inline void set_empty_visual_only(double t) noexcept
    {
        timeMs = t;
        effectDynamicZobrist = 0ULL;
        stageAuxMask = 0ULL;
        passCount = 0u;
        kernelCount = 0u;
        activeEffectCount = 0u;
        stageFxCount = 0u;
        bloomOpCount = 0u;
        hasBassReactiveItem = 0u;
        hasZoomTiltBass = 0u;
        passKindMask.clear();
        ensure_pass_capacity(1u);
        passes[0].kind = RuntimePassKind::Sentinel;
    }
    inline void resetHeader(double t) noexcept
    {
        ensure_slot_capacity(static_cast<u32>(Mask::BITS));
        timeMs = t;
        activeMask.clear();
        frameZobristKey = 0;
        effectDynamicZobrist = 0;
        stageAuxMask = 0ULL;
        activeFusibleEffectsBB.clear();
        byTypeMap.clear();
        itemCount = 0;
        passCount = 0;
        passes[0].kind = RuntimePassKind::Sentinel;
        kernelCount = 0;
        passKindMask.clear();
        activeEffectCount = 0;
        stageFxCount = 0;
        bloomOpCount = 0;
        hasBassReactiveItem = 0;
        hasZoomTiltBass = 0;
    }
};
Frame() -> Frame<DefaultSlotMask>;

template <RuntimePassKind Kind, typename Mask = DefaultSlotMask>
inline bool appendPass(
    Frame<Mask>& frame, u32 slot, u32 inputTarget, u32 outputTarget,
    u32 width, u32 height, float radius = 0.0f, float intensity = 1.0f,
    u32 kernelIndex = 0, float p0 = 0.0f, float p1 = 0.0f,
    float p2 = 0.0f, float p3 = 0.0f
) {
    if constexpr (!Mask::kIsDynamic) {
        if (frame.passCount >= RUNTIME_RENDER_PASS_CAPACITY - 1) return false;
    } else {
        if (frame.passCount + 2u > frame.passes.capacity()) [[unlikely]] {
            frame.ensure_pass_capacity(frame.passCount + 2u);
        }
    }
    frame.passKindMask.set(Kind);
    frame.passes[frame.passCount++] = {
        Kind,
        static_cast<u8>(inputTarget),
        static_cast<u8>(outputTarget),
        static_cast<u8>(kernelIndex),
        slot,
        width,
        height,
        radius,
        intensity,
        p0,
        p1,
        p2,
        p3
    };
    frame.passes[frame.passCount].kind = RuntimePassKind::Sentinel;
    if constexpr (Kind != RuntimePassKind::ClearScene &&
                  Kind != RuntimePassKind::DrawLayer &&
                  Kind != RuntimePassKind::FuseFxChain &&
                  Kind != RuntimePassKind::BloomPyramid) {
        frame.hasZoomTiltBass |= RUNTIME_FRAME_FLAG_POST_PROCESS;
    }
    return true;
}


// ============================================================================
// RENDER PASS PLANNER (Thay thế Engine Timeline thứ 2 — đọc trực tiếp Position<>)
// ============================================================================
template <typename Mask = DefaultSlotMask>
class Timeline {
public:
    static constexpr usize CAPACITY = Mask::BITS;
    using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<CAPACITY>>;
    template <typename T>
    using SlotArr = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], CAPACITY>, MultiArray<T, CAPACITY>>;
    using PassArr = std::conditional_t<Mask::kIsDynamic, MultiArray<RenderPass[], 128>, MultiArray<RenderPass, RUNTIME_RENDER_PASS_CAPACITY>>;
    using ExtFxArr = std::conditional_t<Mask::kIsDynamic, MultiArray<GpuFxEntry[], 0>, MultiArray<GpuFxEntry, CAPACITY>>;
    using StageFxArr = std::conditional_t<Mask::kIsDynamic, MultiArray<effect::FxCall[], 0>, MultiArray<effect::FxCall, effect::FUSION_MAX_INPUT_EFFECTS>>;
    using BloomOpArr = std::conditional_t<Mask::kIsDynamic, MultiArray<BloomOp[], 0>, MultiArray<BloomOp, RUNTIME_MAX_BLOOM_OPS>>;

    Timeline() noexcept {
        ensure_slot_capacity(static_cast<u32>(CAPACITY));
    }

    [[gnu::always_inline]] inline void ensure_slot_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > items_.capacity()) [[unlikely]] {
                grow_slot_capacity(needed);
            }
        }
    }
    [[gnu::noinline]] void grow_slot_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            items_.ensure_zeroed(needed);
            stagedItems_.ensure_zeroed(needed);
            // External GpuFxEntry arrays remain 0 bytes until actually used!
            if (extFxMeta_.capacity() > 0u) extFxMeta_.ensure_zeroed(needed);
            if (stagedExtFxMeta_.capacity() > 0u) stagedExtFxMeta_.ensure_zeroed(needed);
            bassMeta_.ensure_zeroed(needed);
            zOrderedSlots_.ensure_zeroed(needed);
            slotToZRank_.ensure_zeroed(needed);
            slotOrderKeys_.ensure_zeroed(needed);
            stagedOrderKeys_.ensure_zeroed(needed);
            uniformPasses_.ensure_zeroed(needed + 1u);
            dynFxJobs_.ensure_zeroed(needed);
            cachedKernels_.ensure_zeroed(needed);
            cachedItemStartMs_.ensure_zeroed(needed);
        }
    }
    inline void ensure_ext_fx_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > extFxMeta_.capacity()) [[unlikely]] {
                extFxMeta_.ensure_zeroed(max(needed, slot_capacity()));
            }
        }
    }
    inline void ensure_staged_ext_fx_capacity(u32 needed) noexcept {
        if constexpr (Mask::kIsDynamic) {
            if (needed > stagedExtFxMeta_.capacity()) [[unlikely]] {
                stagedExtFxMeta_.ensure_zeroed(max(needed, slot_capacity()));
            }
        }
    }
    [[nodiscard]] inline u32 slot_capacity() const noexcept {
        if constexpr (Mask::kIsDynamic) return items_.capacity();
        else return static_cast<u32>(CAPACITY);
    }

    // Giao dịch 1 lượt trực tiếp từ Compiler (0 JSON re-parse)
    void begin_slot_stage(double stageWidth, double stageHeight, double durationMs) noexcept;
    RuntimeLoadStatus stage_slot_fx(
        u32 slot, MediaType type, double startMs, double endMs, i32 zIndex, u32 resourceId,
        const project::JsonReader& json, u32 itemStart, u32 itemEnd,
        const char* filterCStr = nullptr,
        bool isStandaloneEffect = false,
        i32 orderKey = 0,
        bool hasOrderKey = false
    ) noexcept;
    // Incremental Merkle-AST fast path: reuse unchanged slot FX in O(1) (0 JSON re-parse)
    [[gnu::always_inline]] inline void stage_slot_reuse(u32 slot) noexcept {
        ensure_slot_capacity(slot + 1u);
        stagedItems_[slot] = items_[slot];
        stagedOrderKeys_[slot] = slotOrderKeys_[slot];
        if (items_[slot].effect == EffectKind::External) [[unlikely]] {
            ensure_staged_ext_fx_capacity(slot + 1u);
            stagedExtFxMeta_[slot] = (slot < extFxMeta_.capacity()) ? extFxMeta_[slot] : GpuFxEntry{};
            stagedHasExtFx_ = 1u;
        }
    }
    RuntimeLoadStatus commit_staged_slots(
        u32 count, RuntimeLoadStatus pendingError = RUNTIME_LOAD_OK
    ) noexcept;

    // Hot Path Evaluation đọc trực tiếp Position<>
    bool evaluate_from_position(
        const Position<Mask>* pos, double timeMs, Frame<Mask>& output
    ) const;
    bool renderFromPosition(
        const Position<Mask>& pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const;
    // Zero-FrameItem Effect-Only Hot Path for WebGL Renderer (skips 32B*N FrameItem copy & elapsedMsF loop!)
    bool renderEffectsOnly(
        const Position<Mask>& pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const;
    bool evaluate(double timeMs, Frame<Mask>& output) const;
    bool renderAt(
        double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const;

    void clear() noexcept {
        ensure_slot_capacity(static_cast<u32>(CAPACITY));
        for (u32 s = 0; s < itemCount_; ++s) {
            items_[s].effect = EffectKind::None;
            items_[s].bakedEffectFlags = 0u;
            items_[s].bakedEffectHashMask = 0ULL;
            items_[s].fxFlags = 0u;
            items_[s].active = 0u;
            bassMeta_[s].count = 0u;
        }
        byTypeBB_.clear();
        fusibleSlotsBB_.clear();
        postFxSlotsBB_.clear();
        dynamicFxSlotsBB_.clear();
        extFxSlotsBB_.clear();
        itemCount_ = 0;
        bassUsed_ = 0;
        durationMs_ = 0.0;
        currentTimeMs_ = 0.0;
        lastStructKey_ = 0;
        cachedPassCount_ = 0;
        cachedStageFxCount_ = 0;
        cachedBloomOpCount_ = 0;
        cachedStageAuxMask_ = 0ULL;
        cachedPassKindMask_.clear();
        cachedHasPostProcessing_ = 0;
        lastOutputToken_ = 0;
        activePlanTTIdx_ = INVALID_U32;
        activeUniformJobs_ = nullptr;
        activeDynFxJobs_ = nullptr;
        activeItemStartMs_ = nullptr;
        dynFxJobCount_ = 0u;
        dynBucketCounts_.fill(0u);
        uniBucketCounts_.fill(0u);
        regimeMapEpoch_ = 0u;
        cachedRuntimeGen_ = RuntimeGen::PURE_STATIC;
        cachedItemCount_ = 0;
        lastEvalEpoch_ = 0;
        cachedMomentEligible_ = 0u;
        lastTargetsFull_ = 1u;
        cachedStaticFxZobrist_ = 0ULL;
        cachedActiveDynFxBB_.clear();
        momentStartMs_ = 1.0;
        momentEndMs_ = -1.0;
        lastRenderedTimeMs_ = -1.0;
        lastExtRegGen_ = 0u;
        planEpoch_ = nextPlanEpoch();
    }

    bool setBassEnvelopeChunk(
        u32 slot, double hop, u32 totalCount, u32 offset,
        u32 count, const float* interleaved
    );

    [[nodiscard]] double durationMs() const noexcept { return durationMs_; }
    [[nodiscard]] double currentTimeMs() const noexcept { return currentTimeMs_; }
    [[nodiscard]] u32 itemCount() const noexcept { return itemCount_; }
    [[nodiscard]] u32 bass_sample_count(u32 slot) const noexcept {
        return (slot < itemCount_) ? bassMeta_[slot].count : 0u;
    }
    [[nodiscard]] const FxComp* item(u32 slot) const noexcept {
        return (slot < itemCount_) ? &items_[slot] : nullptr;
    }
    [[nodiscard]] const FxComp* staged_item(u32 slot) const noexcept {
        return (slot < slot_capacity()) ? &stagedItems_[slot] : nullptr;
    }
    [[nodiscard]] const GpuFxEntry* ext_fx_meta(u32 slot) const noexcept {
        if constexpr (Mask::kIsDynamic) {
            return (slot < extFxMeta_.capacity() && extFxMeta_.data()) ? &extFxMeta_[slot] : nullptr;
        } else {
            return (slot < CAPACITY) ? &extFxMeta_[slot] : nullptr;
        }
    }
    [[nodiscard]] const GpuFxEntry* staged_ext_fx_meta(u32 slot) const noexcept {
        if constexpr (Mask::kIsDynamic) {
            return (slot < stagedExtFxMeta_.capacity() && stagedExtFxMeta_.data()) ? &stagedExtFxMeta_[slot] : nullptr;
        } else {
            return (slot < CAPACITY) ? &stagedExtFxMeta_[slot] : nullptr;
        }
    }
    [[nodiscard]] const SlotArr<FxComp>& itemsArena() const noexcept {
        return items_;
    }
    [[nodiscard]] u64 lastStructKey() const noexcept { return lastStructKey_; }
    [[nodiscard]] inline const Mask& dynamic_fx_slots_bb() const noexcept { return dynamicFxSlotsBB_; }
    [[nodiscard]] inline const Mask& post_fx_slots_bb() const noexcept { return postFxSlotsBB_; }
    inline void invalidate_plan_epoch() noexcept {
        planEpoch_ = nextPlanEpoch();
        lastEvalEpoch_ = 0u;
        lastOutputToken_ = 0u;
        regimeMapEpoch_ = 0u;
        activePlanTTIdx_ = INVALID_U32;
        momentStartMs_ = 1.0;
        momentEndMs_ = -1.0;
    }

private:
    template <bool FromPosition = true, bool NeedFrameItems = true>
    bool renderFromMaskAndSource(
        const Position<Mask>* pos, double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const;

    template <RuntimeGen Gen, bool NeedFrameItems = true>
    void step_same_frame_T(
        double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const noexcept;

    template <bool NeedFrameItems = true>
    [[nodiscard]] u64 execute_dyn_fx_jobs(
        const DynFxJob* jobs, const MultiArray<u16, 4>& counts, u8 allZeroStartMs,
        u64 staticFxZobrist, double timeMs, Frame<Mask>& output
    ) const noexcept;

    [[gnu::noinline]] void rebind_external_fx_meta() const noexcept;
    void publish_effect_regime_table() const noexcept;

    // Hot Cacheline 0-2: ALL per-frame sameOutputFrame + step_same_frame_T + regimeToPlanTT gate scalars packed together!
    alignas(64) mutable u32 planEpoch_ = nextPlanEpoch();
    mutable u32 lastExtRegGen_ = 0u;
    mutable u32 lastEvalEpoch_ = 0;
    mutable u32 lastOutputToken_ = 0;
    mutable u32 lastW_ = 0;
    mutable u32 lastH_ = 0;
    mutable u32 cachedPassCount_ = 0;
    mutable u32 cachedItemCount_ = 0;
    mutable u32 cachedKernelCount_ = 0;
    mutable u16 cachedStageFxCount_ = 0;
    mutable u16 cachedBloomOpCount_ = 0;
    mutable PassKindBitmask cachedPassKindMask_;
    mutable u32 uniformPassCount_ = 0;
    mutable u32 dynFxJobCount_ = 0;
    mutable u32 activePlanTTIdx_ = INVALID_U32;
    mutable u32 regimeMapEpoch_    = 0u;
    mutable u32 regimeMapPosEpoch_ = 0u;
    mutable u32 regimeMapW_        = 0u;
    mutable u32 regimeMapH_        = 0u;
    mutable u8 cachedHasPostProcessing_ = 0;
    mutable u8 cachedMomentEligible_ = 0;
    mutable u8 lastFilledFrameItems_ = 0;
    mutable u8 allZeroStartMs_ = 0;
    mutable u8 lastTargetsFull_ = 1;
    mutable RuntimeGen cachedRuntimeGen_ = RuntimeGen::PURE_STATIC;
    mutable MultiArray<u16, 4> dynBucketCounts_;
    mutable MultiArray<u16, 5> uniBucketCounts_;
    mutable double lastRenderedTimeMs_ = -1.0;
    mutable u64 lastPosRegimeToken_ = 0ULL;
    mutable u64 cachedStaticFxZobrist_ = 0ULL;
    mutable u64 cachedStageAuxMask_ = 0ULL;
    mutable const UniformJob* activeUniformJobs_ = nullptr;
    mutable const DynFxJob* activeDynFxJobs_ = nullptr;
    mutable const double* activeItemStartMs_ = nullptr;
    mutable double momentStartMs_ = 1.0;
    mutable double momentEndMs_ = -1.0;
    mutable Mask lastActiveMask_;

    static constexpr u32 REGIME_MAP_CAP = 256u;
    mutable MultiArray<u16, REGIME_MAP_CAP> regimeToPlanTT_;

    mutable SlotArr<FxComp> items_;         // KHONG CO {}
    SlotArr<FxComp> stagedItems_;   // KHONG CO {}
    mutable ExtFxArr extFxMeta_;       // Lazy 0B unless External stage FX exists (pre-validated GpuFxEntry!)
    ExtFxArr        stagedExtFxMeta_; // Lazy 0B unless External stage FX exists!
    u8              stagedHasExtFx_ = 0u;
    SlotArr<BassMeta> bassMeta_; // KHONG CO {}
    AlignedPtr<float[]> bassLevels_;
    AlignedPtr<u16[]> bassHits_;
    u32 bassCap_ = 0;
    u32 bassUsed_ = 0;

    ByTypeMask<Mask> byTypeBB_;                            // KHONG CO {}
    Mask fusibleSlotsBB_;                                  // KHONG CO {}
    Mask postFxSlotsBB_;                                   // KHONG CO {}
    Mask dynamicFxSlotsBB_;                                // KHONG CO {} (active Fx varying with time/bass)
    Mask extFxSlotsBB_;                                    // KHONG CO {} (External .shader.glsl slots bitboard!)
    SlotArr<SlotIdx> zOrderedSlots_;        // KHONG CO {}
    SlotArr<SlotIdx> slotToZRank_;          // KHONG CO {} (O(1) inverse map baked at load())
    SlotArr<i32>     slotOrderKeys_;        // KHONG CO {} (Monotonic hierarchical zRank order key)
    SlotArr<i32>     stagedOrderKeys_;      // KHONG CO {}

    u32 itemCount_ = 0;
    double durationMs_ = 0.0;
    mutable double currentTimeMs_ = 0.0;
    double stageWidth_ = DEFAULT_STAGE_WIDTH;
    double stageHeight_ = DEFAULT_STAGE_HEIGHT;
    double stagedStageW_ = DEFAULT_STAGE_WIDTH;
    double stagedStageH_ = DEFAULT_STAGE_HEIGHT;
    double stagedDurationMs_ = 0.0;
    mutable u64 lastStructKey_ = 0;

    mutable SlotArr<UniformJob> uniformPasses_;           // KHONG CO {}
    mutable SlotArr<DynFxJob> dynFxJobs_;                 // KHONG CO {}
    mutable SlotArr<double> cachedItemStartMs_;           // KHONG CO {}
    mutable Mask cachedActiveDynFxBB_;                    // KHONG CO {}
    mutable PassArr cachedPasses_;                        // Dynamic 5KB -> inf (saves 241KB BSS!)
    mutable StageFxArr cachedStageFxCalls_;               // Lazy 0B unless stage FuseFxChain exists!
    mutable BloomOpArr cachedBloomOps_;                   // Lazy 0B unless BloomPyramid exists!
    mutable MultiArray<RenderTarget, RUNTIME_RENDER_TARGET_COUNT> cachedTargets_; // KHONG CO {}
    mutable SlotArr<BlurKernel> cachedKernels_;           // KHONG CO {}

    static inline u32 nextPlanEpoch() noexcept {
        static u32 s_epoch = 1;
        return ++s_epoch;
    }
};

template <typename Mask = DefaultSlotMask>
using RenderPassPlanner = Timeline<Mask>;

// Anonymous Standalone Effect Frame Builder (Zero Per-Effect Hardcode):
// Parses canonical effect defaults or config anonymously, evaluates kinematics/bass,
// and populates a standard Frame<DefaultSlotMask> RenderPass DAG.
bool build_standalone_effect_frame(
    const char* effectId,
    double nowMs,
    double durMs,
    u32 width,
    u32 height,
    float bassLevelOverride,
    i32 bassHitOverride,
    Frame<DefaultSlotMask>& outFrame,
    MultiArray<float, 4>& outBgRgba,
    bool& outIsBackground
) noexcept;

// ============================================================================
// CoreEngine - Stockfish-Grade Universal Zobrist Tokenizer & Pyramid
// ============================================================================
[[nodiscard]] inline Key hzobrist_pass_meta(
    RuntimePassKind kind,
    u32 width, u32 height,
    float radius, float intensity,
    float p0, float p1, float p2, float p3,
    u8 kernelIndex = 0) noexcept
{
    const u64 w0 = (static_cast<u64>(kind) << 48) |
                   (static_cast<u64>(kernelIndex) << 40) |
                   (static_cast<u64>(width & 0xFFFFu) << 20) |
                   static_cast<u64>(height & 0xFFFFu);
    const u64 qRad = static_cast<u64>(hzobrist_quantize_u16(radius, 64.0f));
    const u64 qInt = static_cast<u64>(hzobrist_quantize_u16(intensity, 4096.0f));
    const u64 w1 = (qRad << 48) | (qInt << 32);

    u32 b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    std::memcpy(&b0, &p0, sizeof(float));
    std::memcpy(&b1, &p1, sizeof(float));
    std::memcpy(&b2, &p2, sizeof(float));
    std::memcpy(&b3, &p3, sizeof(float));
    const u64 w2 = (static_cast<u64>(b0) << 32) | static_cast<u64>(b1);
    const u64 w3 = (static_cast<u64>(b2) << 32) | static_cast<u64>(b3);

    Key h = hzobrist_mix64(w0 ^ ZOBRIST_MUL_A);
    h ^= hzobrist_mix64(w1 ^ (w2 * ZOBRIST_MUL_B));
    h ^= hzobrist_mix64(w3 ^ ZOBRIST_MUL_C);
    return h;
}

[[nodiscard]] inline Key hzobrist_pass_meta(const RenderPass& pass) noexcept
{
    return hzobrist_pass_meta(
        pass.kind, pass.width, pass.height,
        pass.radius, pass.intensity,
        pass.parameter0, pass.parameter1, pass.parameter2, pass.parameter3,
        pass.kernelIndex);
}

} // namespace stockcut::timeline::runtime

namespace stockcut::cache {

template <>
struct Zobrist<timeline::runtime::RenderPass> {
    [[nodiscard]] static inline Key meta_token(const timeline::runtime::RenderPass& pass) noexcept {
        return timeline::runtime::hzobrist_pass_meta(pass);
    }
    [[nodiscard]] static inline Key pass_token(
        const timeline::runtime::RenderPass& pass, Key slotHash, Key inputTargetHash) noexcept
    {
        return meta_token(pass) ^ slotHash ^ inputTargetHash;
    }
};

template <typename Mask = DefaultSlotMask, usize PassCapacity = timeline::runtime::RUNTIME_RENDER_PASS_CAPACITY>
struct alignas(64) ZPyramid {
    static constexpr usize SLOTS = Mask::BITS;
    static constexpr usize TARGETS = timeline::runtime::RUNTIME_RENDER_TARGET_COUNT;

    alignas(64) MultiArray<Key[], SLOTS> leaves;
    alignas(64) MultiArray<Key, PassCapacity> passes;
    alignas(16) MultiArray<Key, TARGETS> targetKeys;
    Mask taintedSlotsBB;
    Key root = 0ULL;
    Key staticDrawPrefixKey = 0ULL;
    u32 passCount = 0;
    u32 staticDrawPrefixCount = 0;
    u8  isRootTainted = 0;

    ZPyramid() noexcept { leaves.ensure_zeroed(static_cast<u32>(SLOTS)); }

    void clear() noexcept {
        leaves.clear();
        targetKeys.fill(0ULL);
        taintedSlotsBB.clear();
        root = 0ULL;
        staticDrawPrefixKey = 0ULL;
        passCount = 0;
        staticDrawPrefixCount = 0;
        isRootTainted = 0;
    }

    inline void set_leaf_hash(u32 slot, Key hash) noexcept {
        assert(slot < leaves.capacity());
        leaves[slot] = hash;
    }

    inline void bind_slot_resource(u32 slot, Key token, bool isReady = true) noexcept {
        assert(slot < leaves.capacity());
        leaves[slot] ^= token;
        if (!isReady) taintedSlotsBB.set_bit(slot);
    }

    inline void set_tainted_slots(Mask tainted) noexcept {
        taintedSlotsBB = tainted;
    }

    [[nodiscard]] inline Key leaf_hash(u32 slot) const noexcept {
        assert(slot < leaves.capacity());
        return leaves[slot];
    }

    [[nodiscard]] inline Key pass_hash(usize passIdx) const noexcept {
        assert(passIdx < passCount);
        return passes[passIdx];
    }

    [[nodiscard]] inline Key target_hash(u32 targetId) const noexcept {
        assert(targetId < TARGETS);
        return targetKeys[targetId];
    }

    [[nodiscard]] inline Key root_hash() const noexcept {
        return root;
    }

    [[nodiscard]] inline Key static_draw_prefix_key() const noexcept {
        return staticDrawPrefixKey;
    }

    [[nodiscard]] inline u32 static_draw_prefix_count() const noexcept {
        return staticDrawPrefixCount;
    }

    [[nodiscard]] inline bool is_root_tainted() const noexcept {
        return isRootTainted != 0u;
    }

    template <typename PositionT, typename StateInfoT>
    void build_leaf_hashes(const PositionT& pos, const StateInfoT& st, const Mask& activeDynamicFxBB = Mask{}) noexcept {
        if (leaves.capacity() < pos.capacity_slots()) [[unlikely]] {
            leaves.ensure_zeroed(pos.capacity_slots());
        }
        leaves.clear();
        taintedSlotsBB =
            activeDynamicFxBB |
            (st.activeBB &
             (pos.template by_dynamic_axis_bb<DynamicAxis::IntrinsicVisual>() |
              pos.template by_type_bb<MediaType::Video>() |
              pos.chunk_kf_active_bb()));
        (st.activeBB - st.culledSlotsBB).for_each_active([this, &pos](u32 s) {
            leaves[s] = pos.slot_leaf_hash(s);
        });
    }

    template <typename FramePlanT>
    void build_pyramid(const FramePlanT& plan, Key envKey) noexcept {
        targetKeys.fill(0ULL);
        Key rootXor = 0ULL;
        Key prefixAccum = envKey;
        u32 prefixCnt = 0u;
        bool inStaticPrefix = false;
        u8 taintedTargetsMask = 0u;
        const u32 count = (plan.passCount < PassCapacity) ? plan.passCount : static_cast<u32>(PassCapacity);
        passCount = count;

        for (u32 p = 0; p < count; ++p) {
            const auto& pass = plan.passes[p];
            if (pass.kind == timeline::runtime::RuntimePassKind::Sentinel) {
                passCount = p;
                break;
            }

            const Key metaKey = Zobrist<timeline::runtime::RenderPass>::meta_token(pass);
            const bool isFuseChain = (pass.kind == timeline::runtime::RuntimePassKind::FuseFxChain);
            const bool isGroupPass = (pass.kind == timeline::runtime::RuntimePassKind::BeginGroup ||
                                      pass.kind == timeline::runtime::RuntimePassKind::EndGroup ||
                                      pass.kind == timeline::runtime::RuntimePassKind::PullGroup);
            Key slotKey = 0ULL;
            bool slotTainted = false;
            if (isGroupPass) {
                const auto& scopes = timeline::project_scope_arena();
                assert(pass.slot < scopes.groupCount);
                slotKey = scopes.eval[pass.slot].liveSubtreeKey ^
                          (static_cast<Key>(pass.slot + 1u) * ZOBRIST_MUL_B);
                const bool anyMemberTainted = (scopes.memberBB[pass.slot] & taintedSlotsBB).any();
                const bool dynGroup = (scopes.desc[pass.slot].isoFlags &
                                       (timeline::GRP_ISO_HAS_FX | timeline::GRP_ISO_DYNAMIC_XFORM | timeline::GRP_ISO_HAS_SHADER_CHILD)) != 0u;
                slotTainted = anyMemberTainted || dynGroup;
            } else if (!isFuseChain && pass.slot < leaves.capacity()) {
                slotKey = leaves[pass.slot];
                slotTainted = taintedSlotsBB.test_bit(pass.slot);
            }
            const Key inTargetKey = (pass.inputTarget > 0 && pass.inputTarget < TARGETS)
                                        ? targetKeys[pass.inputTarget]
                                        : 0ULL;

            const Key hPass = metaKey ^ slotKey ^ inTargetKey;
            passes[p] = hPass;
            rootXor ^= hPass;

            if (pass.outputTarget > 0 && pass.outputTarget < TARGETS) {
                targetKeys[pass.outputTarget] = hPass;
            }

            const bool inTargetTainted = (pass.inputTarget < TARGETS) &&
                                         ((taintedTargetsMask & static_cast<u8>(1u << pass.inputTarget)) != 0u);
            const bool isTimeDrivenPass = isFuseChain;
            const bool passTainted = slotTainted || inTargetTainted || isTimeDrivenPass;
            if (passTainted && pass.outputTarget < TARGETS) {
                taintedTargetsMask |= static_cast<u8>(1u << pass.outputTarget);
            }

            if (p == 0u) {
                if (pass.kind == timeline::runtime::RuntimePassKind::ClearScene && pass.outputTarget == 0u) {
                    inStaticPrefix = true;
                    prefixAccum = hzobrist_mix64(envKey ^ hPass);
                }
            } else if (inStaticPrefix) {
                if (pass.kind == timeline::runtime::RuntimePassKind::DrawLayer &&
                    pass.outputTarget == 0u &&
                    !slotTainted)
                {
                    ++prefixCnt;
                    prefixAccum = hzobrist_mix64(
                        prefixAccum ^ (hPass + (static_cast<Key>(prefixCnt) * HASH_GOLDEN_64)));
                } else {
                    inStaticPrefix = false;
                }
            }
        }

        staticDrawPrefixCount = prefixCnt;
        staticDrawPrefixKey = (prefixCnt > 0u) ? (prefixAccum ? prefixAccum : 1ULL) : 0ULL;
        isRootTainted = ((taintedTargetsMask & 1u) != 0u || taintedSlotsBB.any()) ? 1u : 0u;
        root = rootXor ^ envKey;
        if (!root) root = 1ULL;
    }

    // Visual-Only Direct Merkle Pyramid directly over QuadStream::meta_data() (0 RenderPass[] needed!)
    template <typename QuadMetaT>
    void build_pyramid_from_quads(const QuadMetaT* metas, u32 cmdCount, Key envKey) noexcept {
        Key rootXor = 0ULL;
        Key prefixAccum = hzobrist_mix64(envKey ^ HASH_GOLDEN_64);
        u32 prefixCnt = 0u;
        bool inStaticPrefix = true;
        passCount = 0u;
        for (u32 i = 0u; i < cmdCount; ++i) {
            const u32 slot = metas[i].slot;
            if (slot == ROOT_SLOT_SENTINEL) continue;
            const Key slotKey = (slot < SLOTS) ? leaves[slot] : 0ULL;
            const Key hDraw = hzobrist_mix64(slotKey ^ (static_cast<Key>(i + 1u) * ZOBRIST_MUL_A));
            rootXor ^= hDraw;
            if (inStaticPrefix) {
                const bool slotTainted = (slot < SLOTS) && taintedSlotsBB.test_bit(slot);
                if (!slotTainted) {
                    ++prefixCnt;
                    prefixAccum = hzobrist_mix64(
                        prefixAccum ^ (hDraw + (static_cast<Key>(prefixCnt) * HASH_GOLDEN_64)));
                } else {
                    inStaticPrefix = false;
                }
            }
        }
        staticDrawPrefixCount = prefixCnt;
        staticDrawPrefixKey = (prefixCnt > 0u) ? (prefixAccum ? prefixAccum : 1ULL) : 0ULL;
        isRootTainted = taintedSlotsBB.any() ? 1u : 0u;
        root = rootXor ^ envKey;
        if (!root) root = 1ULL;
    }
};

} // namespace stockcut::cache
