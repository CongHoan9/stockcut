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
#include "geom/spatial.h"
#include "timeline/group.h"
#include "cache/zobrist.h"
#include "core/history.h"
#include "core/mask.h"
#include "core/concepts.h"
#include "audio/script.h"
#include "effect/fuse.h"
#include <limits>

namespace stockcut {
template <law::Bitset Mask> class Position;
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
constexpr u8 RUNTIME_FRAME_FLAG_SPLIT_LAYERS   = 8u;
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
using PassKindBitmask   = Mask<RuntimePassKind, 32>;
using EffectKindBitmask = Mask<EffectKind, 32>;

[[nodiscard]] constexpr u8 pack_bloom_pass_meta(u32 opIdx, u32 levelCount, bool useColor) noexcept {
    return static_cast<u8>((opIdx & 0x0Fu) | ((levelCount & 0x07u) << 4u) | (useColor ? 0x80u : 0x00u));
}
[[nodiscard]] constexpr u32 bloom_pass_op_idx(u8 meta) noexcept { return static_cast<u32>(meta & 0x0Fu); }
[[nodiscard]] constexpr u32 bloom_pass_level_count(u8 meta) noexcept { return static_cast<u32>((meta >> 4u) & 0x07u); }
[[nodiscard]] constexpr bool bloom_pass_use_color(u8 meta) noexcept { return (meta & 0x80u) != 0u; }

// Semantic 64-byte Anonymous Bloom Pyramid descriptor (4xVec4f = 16 floats, 0 bespoke struct):
//   [0] = { w0, w1, w2, w3 }, [1] = { w4, w5, w6, intensity }
//   [2] = { bloomFactor, threshold, tolerance, aa }
//   [3] = { colorR, colorG, colorB, fadeEnv }
using BloomOp = MultiArray<Vec4f, 4>;
static_assert(sizeof(BloomOp) == 64 && alignof(BloomOp) == 16,
              "BloomOp must be exactly 64 bytes with zero padding");

[[nodiscard]] [[gnu::always_inline]] inline float& bloom_weight(BloomOp& op, u32 lvl) noexcept {
    return op[lvl >> 2u].data()[lvl & 3u];
}
[[nodiscard]] [[gnu::always_inline]] inline float bloom_weight(const BloomOp& op, u32 lvl) noexcept {
    return op[lvl >> 2u].data()[lvl & 3u];
}

constexpr u8 UNIFORM_JOB_FLAG_HAS_FADE     = 1u << 0;
constexpr u8 UNIFORM_JOB_FLAG_SAME_AS_PREV = 1u << 1;

// Anonymous 16B uniform update job (4 jobs per 64B cacheline):
// [0]=(u32(itemIdx)<<16)|passIdx | [1]=(u32(flags)<<24)|(u32(sameRunLen)<<16)|slot
// [2]=bit_cast<u32>(preParam0)   | [3]=bit_cast<u32>(preParam1)
using UniformJob = MultiArray<u32, 4>;
static_assert(sizeof(UniformJob) == 16,
              "UniformJob must be 16 bytes (4 jobs per 64B cacheline)");

[[nodiscard]] [[gnu::always_inline]] inline UniformJob make_uniform_job(
    u16 passIdx, u16 itemIdx, u16 slot, u8 sameRunLen, u8 flags, float pre0, float pre1
) noexcept {
    return {{
        (static_cast<u32>(itemIdx) << 16) | static_cast<u32>(passIdx),
        (static_cast<u32>(flags) << 24) | (static_cast<u32>(sameRunLen) << 16) | static_cast<u32>(slot),
        std::bit_cast<u32>(pre0),
        std::bit_cast<u32>(pre1)
    }};
}
[[nodiscard]] [[gnu::always_inline]] inline u16   uj_pass(const UniformJob& j)  noexcept { return static_cast<u16>(j[0] & 0xFFFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u16   uj_item(const UniformJob& j)  noexcept { return static_cast<u16>(j[0] >> 16); }
[[nodiscard]] [[gnu::always_inline]] inline u16   uj_slot(const UniformJob& j)  noexcept { return static_cast<u16>(j[1] & 0xFFFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8    uj_run(const UniformJob& j)   noexcept { return static_cast<u8>((j[1] >> 16) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8    uj_flags(const UniformJob& j) noexcept { return static_cast<u8>(j[1] >> 24); }
[[nodiscard]] [[gnu::always_inline]] inline float uj_p0(const UniformJob& j)    noexcept { return std::bit_cast<float>(j[2]); }
[[nodiscard]] [[gnu::always_inline]] inline float uj_p1(const UniformJob& j)    noexcept { return std::bit_cast<float>(j[3]); }
[[gnu::always_inline]] inline void uj_or_flags(UniformJob& j, u8 f) noexcept { j[1] |= (static_cast<u32>(f) << 24); }
[[gnu::always_inline]] inline void uj_set_run(UniformJob& j, u8 r)  noexcept { j[1] = (j[1] & 0xFF00FFFFu) | (static_cast<u32>(r) << 16); }

enum class DynFxKind : u8 {
    FlickerPeriodic = 0u, // !bass, Flicker, hashMask == FX_HASH_MASK_FLICKER
    ZoomPeriodic    = 1u, // !bass, Zoom,    hashMask == FX_HASH_MASK_ZOOM
    TimeOnly        = 2u, // !bass, hashMask == FX_HASH_MASK_TIME_ONLY (Shake, Intro, Glitch, ...)
    General         = 3u, // Bass-reactive or general multi-field hash
};

constexpr u8 DYN_FX_FLAG_VARIANT      = 1u << 0; // square / mirror
constexpr u8 DYN_FX_FLAG_SAME_AS_PREV = 1u << 1; // identical params & startMs as previous job in bucket

// Anonymous 16B dynamic FX evaluation job (4 jobs per 64B cacheline):
// [0]=bakedEffectHashSeed
// [1]=(u64(sameRunLen)<<48)|(u64(flags)<<40)|(u64(kind)<<32)|(u64(slot)<<16)|itemIdx
using DynFxJob = MultiArray<u64, 2>;
static_assert(sizeof(DynFxJob) == 16,
              "DynFxJob must be 16 bytes (4 jobs per 64B cacheline)");

[[nodiscard]] [[gnu::always_inline]] inline DynFxJob make_dyn_fx_job(
    u64 hashSeed, u16 itemIdx, u16 slot, DynFxKind kind, u8 flags, u16 sameRunLen
) noexcept {
    return {{
        hashSeed,
        (static_cast<u64>(sameRunLen) << 48) |
        (static_cast<u64>(flags) << 40) |
        (static_cast<u64>(static_cast<u8>(kind)) << 32) |
        (static_cast<u64>(slot) << 16) |
        static_cast<u64>(itemIdx)
    }};
}
[[nodiscard]] [[gnu::always_inline]] inline u64       dj_seed(const DynFxJob& j)  noexcept { return j[0]; }
[[nodiscard]] [[gnu::always_inline]] inline u16       dj_item(const DynFxJob& j)  noexcept { return static_cast<u16>(j[1] & 0xFFFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u16       dj_slot(const DynFxJob& j)  noexcept { return static_cast<u16>((j[1] >> 16) & 0xFFFFu); }
[[nodiscard]] [[gnu::always_inline]] inline DynFxKind dj_kind(const DynFxJob& j)  noexcept { return static_cast<DynFxKind>((j[1] >> 32) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8        dj_flags(const DynFxJob& j) noexcept { return static_cast<u8>((j[1] >> 40) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u16       dj_run(const DynFxJob& j)   noexcept { return static_cast<u16>(j[1] >> 48); }
[[gnu::always_inline]] inline void dj_or_flags(DynFxJob& j, u8 f)  noexcept { j[1] |= (static_cast<u64>(f) << 40); }
[[gnu::always_inline]] inline void dj_set_run(DynFxJob& j, u16 r)  noexcept { j[1] = (j[1] & 0x0000FFFFFFFFFFFFULL) | (static_cast<u64>(r) << 48); }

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
        bloom_weight(op, level) = static_cast<float>(weights[level] * invTotal);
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

// Anonymous 136B Gaussian blur kernel (byte-for-byte ABI-identical to {u8 tapCount, u8 levelCount, u16 flags, float weights[33]}):
// [0]=(u32(kernelFlags)<<16)|(u32(levelCount)<<8)|tapCount | [1..33]=bit_cast<u32>(weights[0..32])
using BlurKernel = MultiArray<u32, RUNTIME_BLUR_TAP_CAPACITY + 2u>;
static_assert(sizeof(BlurKernel) == 136 && alignof(BlurKernel) == 4,
              "BlurKernel must be 136 bytes with zero padding");

[[nodiscard]] [[gnu::always_inline]] inline u8           bk_tap_count(const BlurKernel& k) noexcept { return static_cast<u8>(k[0] & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline float        bk_weight(const BlurKernel& k, u32 i) noexcept { return std::bit_cast<float>(k[1u + i]); }
[[nodiscard]] [[gnu::always_inline]] inline const float* bk_weights_ptr(const BlurKernel& k) noexcept { return reinterpret_cast<const float*>(k.data() + 1u); }
[[gnu::always_inline]] inline void bk_set_header(BlurKernel& k, u8 taps, u8 levels = 0u, u16 flags = 0u) noexcept {
    k[0] = (static_cast<u32>(flags) << 16) | (static_cast<u32>(levels) << 8) | static_cast<u32>(taps);
}
[[gnu::always_inline]] inline void bk_set_level_count(BlurKernel& k, u8 levels) noexcept {
    k[0] = (k[0] & 0xFFFF00FFu) | (static_cast<u32>(levels) << 8);
}
[[gnu::always_inline]] inline void bk_set_weight(BlurKernel& k, u32 i, float v) noexcept { k[1u + i] = std::bit_cast<u32>(v); }

// Anonymous 8B render target dimension pair: [0]=width, [1]=height
using RenderTarget = MultiArray<u32, 2>;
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
    FadeEnv bakedFadeEnvelope;                // 16..23 (8B: hot UniformJob Buckets 3 & 4!)
    u64 bakedEffectHashMask = 0ULL;           // 24..31
    float effectSpeed = 0.0f;                 // 32..35
    float effectBrightness = 0.0f;            // 36..39
    float effectBase = 0.0f;                  // 40..43
    float effectAmplitude = 0.0f;             // 44..47
    float effectPhase = 0.0f;                 // 48..51
    float effectTilt = 0.0f;                  // 52..55
    float effectFade = 0.0f;                  // 56..59 (4B: hot UniformJob Buckets 2, 3 & 4!)
    EffectKind effect = EffectKind::None;     // 60
    u8 fxFlags = 0u;                          // 61
    u8 bakedEffectFlags = 0u;                 // 62
    u8 active = 0u;                           // 63
    // --- CACHELINE 1 (64..127): COLD AUTHORING & PASS-SETUP PARAMS ---
    u64 bakedEffectHashSeed = 0ULL;           // 64..71 (8B aligned: pre-baked into DynFxJob::hashSeed)
    u32 resourceId = 0u;                      // 72..75
    u32 type = 0u;                            // 76..79 (MediaType)
    i32 zIndex = 0;                           // 80..83
    float effectRadius = 0.0f;                // 84..87
    float effectIntensity = 0.0f;             // 88..91
    float bakedTimeHashScale = 0.0f;          // 92..95
    float effectThreshold = 0.0f;             // 96..99
    float effectBloomFactor = 0.0f;           // 100..103
    float effectTolerance = 0.0f;             // 104..107
    float effectAa = 0.0f;                    // 108..111
    MultiArray<float, 3> effectColor;         // 112..123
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
              offsetof(FxComp, bakedEffectHashSeed) == 64,
              "FxComp must be 128 bytes: CL0 Hot Runtime (0..63), CL1 Cold Meta (64..127)");


// Anonymous 16B bass envelope descriptor: [0]=bit_cast<u64>(double hop), [1]=(u64(count)<<32)|offset
using BassMeta = MultiArray<u64, 2>;
static_assert(sizeof(BassMeta) == 16);

[[nodiscard]] [[gnu::always_inline]] inline double bm_hop(const BassMeta& bm) noexcept    { return std::bit_cast<double>(bm[0]); }
[[nodiscard]] [[gnu::always_inline]] inline u32    bm_offset(const BassMeta& bm) noexcept { return static_cast<u32>(bm[1] & 0xFFFFFFFFULL); }
[[nodiscard]] [[gnu::always_inline]] inline u32    bm_count(const BassMeta& bm) noexcept  { return static_cast<u32>(bm[1] >> 32); }
[[gnu::always_inline]] inline void bm_set(BassMeta& bm, double hop, u32 offset, u32 count) noexcept {
    bm[0] = std::bit_cast<u64>(hop);
    bm[1] = static_cast<u64>(offset) | (static_cast<u64>(count) << 32);
}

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
// TẦNG TRAITS DÙNG CHUNG: TimelineTraits<Mask> (SSOT cho Frame & Timeline)
// ============================================================================
template <typename Mask>
struct TimelineTraits
{
    static constexpr usize CAPACITY = Mask::BITS;
    using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<CAPACITY>>;
    template <typename T>
    using SlotArr = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], CAPACITY>, MultiArray<T, CAPACITY>>;
    using PassArr = std::conditional_t<Mask::kIsDynamic, MultiArray<RenderPass[], 128>, MultiArray<RenderPass, RUNTIME_RENDER_PASS_CAPACITY>>;
    using ExtFxArr = std::conditional_t<Mask::kIsDynamic, MultiArray<GpuFxEntry[], 0>, MultiArray<GpuFxEntry, CAPACITY>>;
    using StageFxArr = std::conditional_t<Mask::kIsDynamic, MultiArray<effect::FxCall[], 0>, MultiArray<effect::FxCall, effect::FUSION_MAX_INPUT_EFFECTS>>;
    using BloomOpArr = std::conditional_t<Mask::kIsDynamic, MultiArray<BloomOp[], 0>, MultiArray<BloomOp, RUNTIME_MAX_BLOOM_OPS>>;
};

// ============================================================================
// TẦNG RUNTIME FRAME CONTAINER: Frame (Zero Implicit Padding)
// ============================================================================
template <typename Mask = DefaultSlotMask>
struct Frame : public TimelineTraits<Mask>
{
    using Traits = TimelineTraits<Mask>;
    using typename Traits::SlotIdx;
    using typename Traits::PassArr;
    using typename Traits::StageFxArr;
    using typename Traits::BloomOpArr;
    // --- Nhóm 8-byte ---
    double timeMs;                                                       // 0..7   (8B)
    u64 ownerSeal = 0ULL;                                                // 8..15  (8B: Timeline seal contract — 0 = unsealed/reset, bit0 = FrameItems filled!)
    Mask activeMask;                                                     // Mask::BLOCK_COUNT * 8B
    u64 frameZobristKey;                                                 // 8B
    u64 effectDynamicZobrist;                                            // 8B
    u64 stageAuxMask;                                                    // 8B: pre-aggregated aux_bits across all stageFxCalls
    Mask activeFusibleEffectsBB;                                         // Mask::BLOCK_COUNT * 8B
    // --- Các mảng dữ liệu (tĩnh cho Mask<u64[N]>, tự co giãn cho Mask<u64[], B>) ---
    typename Traits::template SlotArr<FrameItem> items;
    PassArr passes;
    typename Traits::template SlotArr<BlurKernel> kernels;
    StageFxArr stageFxCalls;                                             // Pre-validated FxCall slab (0 float->u16!)
    BloomOpArr bloomOps;                                                 // Semantic BloomPyramid descriptors (0 peephole!)
    MultiArray<RenderTarget, RUNTIME_RENDER_TARGET_COUNT> targets;
    typename Traits::template SlotArr<SlotIdx> slotMap;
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
    inline bool hasSplitDrawLayers() const noexcept { return (hasZoomTiltBass & RUNTIME_FRAME_FLAG_SPLIT_LAYERS) != 0u; }
    inline bool hasPostProcessingEffect() const noexcept {
        return (hasZoomTiltBass & RUNTIME_FRAME_FLAG_POST_PROCESS) != 0u || stageFxCount > 0u || bloomOpCount > 0u;
    }
    // O(1) Visual-Only Frame Bypass (ZERO PlanTT, ZERO FrameItem[], ZERO RenderPass[] when 0 stage FX active!)
    [[gnu::always_inline]] inline void set_empty_visual_only(double t) noexcept
    {
        timeMs = t;
        ownerSeal = 0ULL;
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
        ownerSeal = 0ULL;
        activeMask.clear();
        frameZobristKey = 0;
        effectDynamicZobrist = 0;
        stageAuxMask = 0ULL;
        activeFusibleEffectsBB.clear();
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
    if constexpr (Kind == RuntimePassKind::DrawLayer) {
        if (outputTarget != 0u) {
            frame.hasZoomTiltBass |= RUNTIME_FRAME_FLAG_SPLIT_LAYERS;
        } else if (frame.passCount > 0u) {
            const RuntimePassKind prevKind = frame.passes[frame.passCount - 1u].kind;
            if (prevKind != RuntimePassKind::ClearScene && prevKind != RuntimePassKind::DrawLayer) {
                frame.hasZoomTiltBass |= RUNTIME_FRAME_FLAG_SPLIT_LAYERS;
            }
        }
    } else if constexpr (Kind == RuntimePassKind::BeginGroup || Kind == RuntimePassKind::PullGroup) {
        frame.hasZoomTiltBass |= RUNTIME_FRAME_FLAG_SPLIT_LAYERS;
    }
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
// PER-INSTANCE PLAN TRANSPOSITION TABLE (ZERO MUTABLE GLOBALS — MULTI-VIDEO SAFE!)
// ============================================================================
constexpr u32 PLAN_TT_SETS        = 128u;
constexpr u32 PLAN_TT_WAYS        = 2u;
constexpr u32 PLAN_TT_TOTAL       = PLAN_TT_SETS * PLAN_TT_WAYS;
constexpr u32 PLAN_TT_MAX_PASSES  = 64u;
constexpr u32 PLAN_TT_MAX_KERNELS = 8u;
constexpr u32 PLAN_TT_MAX_DYN_FX  = 64u;
constexpr u32 PLAN_TT_MAX_ITEMS   = 64u;
constexpr u32 PLAN_TT_ARENA_BYTES = 256u * 1024u;

struct alignas(64) PlanTTPayloadArena {
    u32 epoch = 0u;
    u32 used  = 0u;
    AlignedPtr<u8[]> buf{}; // Lazy 256KB contiguous L2-resident payload pool (0B until rendered!)

    inline u32 alloc(u32 curEpoch, u32 bytes) noexcept {
        if (!buf) [[unlikely]] {
            buf = make_unique_aligned_uninit<u8[]>(PLAN_TT_ARENA_BYTES);
            if (!buf) return INVALID_U32;
        }
        if (epoch != curEpoch) {
            epoch = curEpoch;
            used  = 0u;
        }
        const u32 aligned = (used + 63u) & ~63u;
        if (aligned + bytes > PLAN_TT_ARENA_BYTES) return INVALID_U32;
        used = aligned + bytes;
        return aligned;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u8* ptr(u32 off) noexcept { return buf.get() + off; }
    [[nodiscard]] [[gnu::always_inline]] inline const u8* ptr(u32 off) const noexcept { return buf.get() + off; }
};

template <typename Mask>
struct alignas(64) PlanTTEntry {
    using SlotIdx = std::conditional_t<Mask::kIsDynamic, u16, SlotIdxOf<Mask::BITS>>;
    u32 epoch = INVALID_U32;
    u32 width = 0;
    u32 height = 0;
    u32 passCount = 0;
    u32 kernelCount = 0;
    u32 uniformPassCount = 0;
    u32 dynFxJobCount = 0;
    u32 regimeId = INVALID_U32;
    u32 posEpoch = 0;
    u32 payloadOff = INVALID_U32;
    PassKindBitmask passKindMask;
    u16 itemCount = 0;
    u16 activeEffectCount = 0;
    u16 stageFxCount = 0;
    u16 bloomOpCount = 0;
    u16 offBloomOps = 0;
    u16 offBaseItems = 0;
    u16 offDynFx = 0;
    u16 offUniform = 0;
    u16 offItemStartMs = 0;
    u16 offPasses = 0;
    u16 offKernels = 0;
    u16 offTargets = 0;
    u16 offActiveSlots = 0;
    u8 hasPostProcessing = 0;
    u8 hasZoomTiltBass = 0;
    u8 hasBassReactiveItem = 0;
    u8 allZeroStartMs = 0;
    RuntimeGen runtimeGen = RuntimeGen::PURE_STATIC;
    MultiArray<u16, 4> dynBucketCounts;
    MultiArray<u16, 5> uniBucketCounts;
    u64 staticFxZobrist = 0ULL;
    u64 stageAuxMask = 0ULL;
    double momentStartMs = 1.0;
    double momentEndMs = -1.0;
    Mask activeMask;
    Mask activeFusibleEffectsBB;

    [[nodiscard]] [[gnu::always_inline]] inline const effect::FxCall* stage_fx_ptr(const u8* p) const noexcept { return reinterpret_cast<const effect::FxCall*>(p); }
    [[nodiscard]] [[gnu::always_inline]] inline const BloomOp*        bloom_ops_ptr(const u8* p) const noexcept { return reinterpret_cast<const BloomOp*>(p + offBloomOps); }
    [[nodiscard]] [[gnu::always_inline]] inline const FrameItem*      base_items(const u8* p)    const noexcept { return reinterpret_cast<const FrameItem*>(p + offBaseItems); }
    [[nodiscard]] [[gnu::always_inline]] inline const DynFxJob*       dyn_fx_jobs(const u8* p)   const noexcept { return reinterpret_cast<const DynFxJob*>(p + offDynFx); }
    [[nodiscard]] [[gnu::always_inline]] inline const UniformJob*     uniform_passes(const u8* p)const noexcept { return reinterpret_cast<const UniformJob*>(p + offUniform); }
    [[nodiscard]] [[gnu::always_inline]] inline const double*         item_start_ms(const u8* p) const noexcept { return reinterpret_cast<const double*>(p + offItemStartMs); }
    [[nodiscard]] [[gnu::always_inline]] inline const RenderPass*     passes_ptr(const u8* p)    const noexcept { return reinterpret_cast<const RenderPass*>(p + offPasses); }
    [[nodiscard]] [[gnu::always_inline]] inline const BlurKernel*     kernels_ptr(const u8* p)   const noexcept { return reinterpret_cast<const BlurKernel*>(p + offKernels); }
    [[nodiscard]] [[gnu::always_inline]] inline const RenderTarget*   targets_ptr(const u8* p)   const noexcept { return reinterpret_cast<const RenderTarget*>(p + offTargets); }
    [[nodiscard]] [[gnu::always_inline]] inline const SlotIdx*        active_slots(const u8* p)  const noexcept { return reinterpret_cast<const SlotIdx*>(p + offActiveSlots); }
};

template <typename Mask>
struct alignas(64) PlanTTStore {
    MultiArray<PlanTTEntry<Mask>, PLAN_TT_TOTAL> entries;
    PlanTTPayloadArena arena;
    u32 victimToggle = 0u;
};

// ============================================================================
// RENDER PASS PLANNER (Thay thế Engine Timeline thứ 2 — đọc trực tiếp Position<>)
// ============================================================================
template <typename Mask = DefaultSlotMask>
class Timeline : public TimelineTraits<Mask> {
public:
    using Traits = TimelineTraits<Mask>;
    using Traits::CAPACITY;
    using typename Traits::SlotIdx;
    using typename Traits::PassArr;
    using typename Traits::ExtFxArr;
    using typename Traits::StageFxArr;
    using typename Traits::BloomOpArr;

    Timeline() noexcept {
        activeSeal_ = next_output_seal();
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

    // Bind per-video Position<> scene arenas (0 globals -> multi-video concurrent isolation!)
    inline void bind_scene(Position<Mask>& pos) noexcept {
        boundFxArena_     = &pos.fx_arena();
        boundMusicScript_ = &pos.music_script();
        boundScopes_      = &pos.scopes();
    }

    // O(1) Double-Buffered Atomic Swap from an isolated staging Timeline<> (0 deep copies, 0 guards!)
    inline void adopt_from(Timeline& staging, Position<Mask>& targetPos) noexcept {
        std::swap(items_, staging.items_);
        std::swap(stagedItems_, staging.stagedItems_);
        std::swap(extFxMeta_, staging.extFxMeta_);
        std::swap(stagedExtFxMeta_, staging.stagedExtFxMeta_);
        std::swap(bassMeta_, staging.bassMeta_);
        std::swap(bassLevels_, staging.bassLevels_);
        std::swap(bassHits_, staging.bassHits_);
        std::swap(byTypeBB_, staging.byTypeBB_);
        std::swap(fusibleSlotsBB_, staging.fusibleSlotsBB_);
        std::swap(postFxSlotsBB_, staging.postFxSlotsBB_);
        std::swap(dynamicFxSlotsBB_, staging.dynamicFxSlotsBB_);
        std::swap(extFxSlotsBB_, staging.extFxSlotsBB_);
        std::swap(zOrderedSlots_, staging.zOrderedSlots_);
        std::swap(slotToZRank_, staging.slotToZRank_);
        std::swap(slotOrderKeys_, staging.slotOrderKeys_);
        std::swap(stagedOrderKeys_, staging.stagedOrderKeys_);
        std::swap(uniformPasses_, staging.uniformPasses_);
        std::swap(dynFxJobs_, staging.dynFxJobs_);
        std::swap(cachedItemStartMs_, staging.cachedItemStartMs_);
        std::swap(cachedKernels_, staging.cachedKernels_);
        std::swap(cachedPasses_, staging.cachedPasses_);
        std::swap(cachedStageFxCalls_, staging.cachedStageFxCalls_);
        std::swap(cachedBloomOps_, staging.cachedBloomOps_);
        std::swap(regimeRcu_, staging.regimeRcu_);
        std::swap(stagedHasExtFx_, staging.stagedHasExtFx_);
        std::swap(itemCount_, staging.itemCount_);
        std::swap(bassCap_, staging.bassCap_);
        std::swap(bassUsed_, staging.bassUsed_);
        std::swap(durationMs_, staging.durationMs_);
        std::swap(currentTimeMs_, staging.currentTimeMs_);
        std::swap(stageWidth_, staging.stageWidth_);
        std::swap(stageHeight_, staging.stageHeight_);
        std::swap(stagedStageW_, staging.stagedStageW_);
        std::swap(stagedStageH_, staging.stagedStageH_);
        std::swap(stagedDurationMs_, staging.stagedDurationMs_);
        std::swap(lastStructKey_, staging.lastStructKey_);
        std::swap(lastExtRegGen_, staging.lastExtRegGen_);
        activeUniformJobs_ = nullptr;
        activeDynFxJobs_   = nullptr;
        activeItemStartMs_ = nullptr;
        staging.activeUniformJobs_ = nullptr;
        staging.activeDynFxJobs_   = nullptr;
        staging.activeItemStartMs_ = nullptr;
        bind_scene(targetPos);
        invalidate_plan_epoch();
        staging.invalidate_plan_epoch();
    }
    [[nodiscard]] inline Rcu<effect::RegimeTable<Mask>>& regime_rcu() const noexcept {
        if (!regimeRcu_) [[unlikely]] regimeRcu_ = make_unique_aligned<Rcu<effect::RegimeTable<Mask>>>();
        return *regimeRcu_;
    }

    // Giao dịch 1 lượt trực tiếp từ Compiler (0 JSON re-parse)
    void begin_slot_stage(
        double stageWidth, double stageHeight, double durationMs,
        effect_catalog::FxArena* fxArena = nullptr
    ) noexcept;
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

    // Zero-size compile-time tag for time-only evaluation (0 bespoke tag struct!)
    using NoPosition = std::nullptr_t;

    // Hot Path Evaluation đọc trực tiếp Position<> theo tham chiếu bắt buộc (0 con trỏ null!)
    template <typename Source>
        requires (std::is_same_v<Source, Position<Mask>> || std::is_same_v<Source, NoPosition>)
    bool evaluate_source(
        const Source& src, double timeMs, Frame<Mask>& output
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
            bassMeta_[s] = BassMeta{};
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
        activeSeal_ = next_output_seal();
        lastDimKey_ = 0ULL;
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
        bump_plan_epoch();
    }

    bool setBassEnvelopeChunk(
        u32 slot, double hop, u32 totalCount, u32 offset,
        u32 count, const float* interleaved
    );

    [[nodiscard]] double durationMs() const noexcept { return durationMs_; }
    [[nodiscard]] double currentTimeMs() const noexcept { return currentTimeMs_; }
    [[nodiscard]] u32 itemCount() const noexcept { return itemCount_; }
    [[nodiscard]] u32 bass_sample_count(u32 slot) const noexcept {
        return (slot < itemCount_) ? bm_count(bassMeta_[slot]) : 0u;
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
    [[nodiscard]] const typename Traits::template SlotArr<FxComp>& itemsArena() const noexcept {
        return items_;
    }
    [[nodiscard]] u64 lastStructKey() const noexcept { return lastStructKey_; }
    [[nodiscard]] inline const Mask& dynamic_fx_slots_bb() const noexcept { return dynamicFxSlotsBB_; }
    [[nodiscard]] inline const Mask& post_fx_slots_bb() const noexcept { return postFxSlotsBB_; }
    inline void invalidate_plan_epoch() noexcept {
        bump_plan_epoch();
        lastEvalEpoch_ = 0u;
        activeSeal_ = next_output_seal();
        lastDimKey_ = 0ULL;
        regimeMapEpoch_ = 0u;
        activePlanTTIdx_ = INVALID_U32;
        momentStartMs_ = 1.0;
        momentEndMs_ = -1.0;
    }

private:
    template <bool NeedFrameItems, typename Source>
        requires (std::is_same_v<Source, Position<Mask>> || std::is_same_v<Source, NoPosition>)
    bool renderFromSource(
        const Source& src, double timeMs, u32 width, u32 height, Frame<Mask>& output
    ) const;

    template <RuntimeGen Gen, bool NeedFrameItems = true>
    void step_same_frame_T(
        double timeMs, u32 width, u32 height, const AudioMap* script, Frame<Mask>& output
    ) const noexcept;

    template <bool WriteFrameItems = true>
    [[nodiscard]] u64 execute_dyn_fx_jobs(
        const DynFxJob* jobs, const MultiArray<u16, 4>& counts, u8 allZeroStartMs,
        u64 staticFxZobrist, double timeMs, const AudioMap& script, Frame<Mask>& output
    ) const noexcept;

    inline void stamp_output_seal(bool sameOutputObj, bool fullItems, Frame<Mask>& output) const noexcept {
        if (!sameOutputObj) [[unlikely]] {
            activeSeal_ = next_output_seal();
        }
        output.ownerSeal = activeSeal_ | (fullItems ? 1ULL : 0ULL);
    }

    inline void bind_regime_to_plan_tt(u32 rId, u32 posEpoch, u32 width, u32 height, u32 ttIdx) const noexcept {
        if (regimeMapEpoch_ != planEpoch_ ||
            regimeMapPosEpoch_ != posEpoch ||
            regimeMapW_ != width ||
            regimeMapH_ != height)
        {
            regimeToPlanTT_.fill(INVALID_U16);
            regimeMapEpoch_    = planEpoch_;
            regimeMapPosEpoch_ = posEpoch;
            regimeMapW_        = width;
            regimeMapH_        = height;
        }
        regimeToPlanTT_[rId & (REGIME_MAP_CAP - 1u)] = static_cast<u16>(ttIdx);
    }

    [[gnu::noinline]] void update_moment_horizon(
        double timeMs, bool fromPosition, double srcRegLo, double srcRegHi, const Frame<Mask>& output
    ) const noexcept;

    [[gnu::noinline]] bool finalize_plan_miss(
        double timeMs, u32 width, u32 height, u64 dimKey, bool sameOutputObj,
        const timeline::ScopeArena<Mask>& scopesRef,
        bool fromPosition, u64 srcRegimeToken, u32 srcRegimeId, u32 srcPosEpoch,
        double srcRegLo, double srcRegHi, Frame<Mask>& output
    ) const noexcept;

    [[gnu::noinline]] void rebind_external_fx_meta() const noexcept;
    void publish_effect_regime_table() const noexcept;

    // Hot Cacheline 0-2: ALL per-frame sameOutputFrame + step_same_frame_T + regimeToPlanTT gate scalars packed together!
    alignas(64) mutable u64 activeSeal_ = 2ULL;
    mutable u64 lastDimKey_ = 0ULL;
    mutable u64 lastPosRegimeToken_ = 0ULL;
    mutable u64 cachedStaticFxZobrist_ = 0ULL;
    mutable double lastRenderedTimeMs_ = -1.0;
    mutable u32 planEpoch_ = 1u;
    mutable u32 lastExtRegGen_ = 0u;
    mutable u32 lastEvalEpoch_ = 0;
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
    mutable u8 allZeroStartMs_ = 0;
    mutable u8 lastTargetsFull_ = 1;
    mutable RuntimeGen cachedRuntimeGen_ = RuntimeGen::PURE_STATIC;
    mutable MultiArray<u16, 4> dynBucketCounts_;
    mutable MultiArray<u16, 5> uniBucketCounts_;
    mutable u64 cachedStageAuxMask_ = 0ULL;
    mutable const UniformJob* activeUniformJobs_ = nullptr;
    mutable const DynFxJob* activeDynFxJobs_ = nullptr;
    mutable const double* activeItemStartMs_ = nullptr;
    mutable double momentStartMs_ = 1.0;
    mutable double momentEndMs_ = -1.0;
    mutable Mask lastActiveMask_;

    static constexpr u32 REGIME_MAP_CAP = 256u;
    mutable MultiArray<u16, REGIME_MAP_CAP> regimeToPlanTT_;

    mutable typename Traits::template SlotArr<FxComp> items_;         // KHONG CO {}
    typename Traits::template SlotArr<FxComp> stagedItems_;   // KHONG CO {}
    mutable ExtFxArr extFxMeta_;       // Lazy 0B unless External stage FX exists (pre-validated GpuFxEntry!)
    ExtFxArr        stagedExtFxMeta_; // Lazy 0B unless External stage FX exists!
    u8              stagedHasExtFx_ = 0u;
    typename Traits::template SlotArr<BassMeta> bassMeta_; // KHONG CO {}
    AlignedPtr<float[]> bassLevels_;
    AlignedPtr<u16[]> bassHits_;
    u32 bassCap_ = 0;
    u32 bassUsed_ = 0;

    ByTypeMask<Mask> byTypeBB_;                            // KHONG CO {}
    Mask fusibleSlotsBB_;                                  // KHONG CO {}
    Mask postFxSlotsBB_;                                   // KHONG CO {}
    Mask dynamicFxSlotsBB_;                                // KHONG CO {} (active Fx varying with time/bass)
    Mask extFxSlotsBB_;                                    // KHONG CO {} (External .shader.glsl slots bitboard!)
    typename Traits::template SlotArr<SlotIdx> zOrderedSlots_;        // KHONG CO {}
    typename Traits::template SlotArr<SlotIdx> slotToZRank_;          // KHONG CO {} (O(1) inverse map baked at load())
    typename Traits::template SlotArr<i32>     slotOrderKeys_;        // KHONG CO {} (Monotonic hierarchical zRank order key)
    typename Traits::template SlotArr<i32>     stagedOrderKeys_;      // KHONG CO {}

    u32 itemCount_ = 0;
    double durationMs_ = 0.0;
    mutable double currentTimeMs_ = 0.0;
    double stageWidth_ = DEFAULT_STAGE_WIDTH;
    double stageHeight_ = DEFAULT_STAGE_HEIGHT;
    double stagedStageW_ = DEFAULT_STAGE_WIDTH;
    double stagedStageH_ = DEFAULT_STAGE_HEIGHT;
    double stagedDurationMs_ = 0.0;
    mutable u64 lastStructKey_ = 0;

    mutable typename Traits::template SlotArr<UniformJob> uniformPasses_;           // KHONG CO {}
    mutable typename Traits::template SlotArr<DynFxJob> dynFxJobs_;                 // KHONG CO {}
    mutable typename Traits::template SlotArr<double> cachedItemStartMs_;           // KHONG CO {}
    mutable Mask cachedActiveDynFxBB_;                    // KHONG CO {}
    mutable PassArr cachedPasses_;                        // Dynamic 5KB -> inf (saves 241KB BSS!)
    mutable StageFxArr cachedStageFxCalls_;               // Lazy 0B unless stage FuseFxChain exists!
    mutable BloomOpArr cachedBloomOps_;                   // Lazy 0B unless BloomPyramid exists!
    mutable MultiArray<RenderTarget, RUNTIME_RENDER_TARGET_COUNT> cachedTargets_; // KHONG CO {}
    mutable typename Traits::template SlotArr<BlurKernel> cachedKernels_;           // KHONG CO {}
    mutable AlignedPtr<PlanTTStore<Mask>> planTT_{};
    mutable AlignedPtr<Rcu<effect::RegimeTable<Mask>>> regimeRcu_{};
    mutable AlignedPtr<effect_catalog::FxArena> localFxArena_{};
    effect_catalog::FxArena* boundFxArena_ = nullptr;
    const AudioMap* boundMusicScript_ = nullptr;
    const timeline::ScopeArena<Mask>* boundScopes_ = nullptr;
    mutable u64 sealSeq_ = 0ULL;

    [[nodiscard]] [[gnu::always_inline]] inline PlanTTStore<Mask>& plan_tt_store() const noexcept {
        if (!planTT_) [[unlikely]] planTT_ = make_unique_aligned<PlanTTStore<Mask>>();
        return *planTT_;
    }

    [[nodiscard]] inline effect_catalog::FxArena& active_fx_arena() const noexcept {
        if (boundFxArena_) return *boundFxArena_;
        if (!localFxArena_) [[unlikely]] {
            localFxArena_ = make_unique_aligned<effect_catalog::FxArena>();
            localFxArena_->clear();
        }
        return *localFxArena_;
    }

    [[nodiscard]] static inline const AudioMap& empty_audio_map() noexcept {
        static const AudioMap kEmpty{};
        return kEmpty;
    }

    [[nodiscard]] static inline const timeline::ScopeArena<Mask>& empty_scopes() noexcept {
        static const timeline::ScopeArena<Mask> kEmpty{};
        return kEmpty;
    }

    [[nodiscard]] [[gnu::always_inline]] inline const AudioMap& active_music_script() const noexcept {
        return boundMusicScript_ ? *boundMusicScript_ : empty_audio_map();
    }

    [[nodiscard]] [[gnu::always_inline]] inline const timeline::ScopeArena<Mask>& active_scopes() const noexcept {
        return boundScopes_ ? *boundScopes_ : empty_scopes();
    }

    inline void bump_plan_epoch() const noexcept {
        ++planEpoch_;
        if (planEpoch_ == 0u || planEpoch_ == INVALID_U32) planEpoch_ = 1u;
    }

    // Per-instance seal mixed with `this`: globally unique across concurrent Timeline instances with 0 global state!
    [[nodiscard]] inline u64 next_output_seal() const noexcept {
        ++sealSeq_;
        const u64 h = hzobrist_mix64(
            static_cast<u64>(reinterpret_cast<uintptr_t>(this)) ^ (sealSeq_ * HASH_GOLDEN_64));
        return (h & ~1ULL) | 2ULL; // Always even & >= 2ULL (never 0ULL; bit 0 encodes FrameItems filled!)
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

    template <typename PositionT, typename StateInfoT, typename FxMaskT = Mask>
    void build_leaf_hashes(const PositionT& pos, const StateInfoT& st, const FxMaskT& activeDynamicFxBB = Mask{}) noexcept {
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

    template <typename FramePlanT, typename ScopeArenaT = timeline::ScopeArena<Mask>>
    void build_pyramid(const FramePlanT& plan, Key envKey, const ScopeArenaT& scopes) noexcept {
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
