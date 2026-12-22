// ============================================================================
// native/effect/registry.h
// ANONYMOUS EFFECT CENTER: .ZIP BUNDLE + .GLSL SCHEMA, OPTION & GRAPH REGISTRY
// ----------------------------------------------------------------------------
// Zero Effect-Specific C++ Structs / Enums / Pipelines:
//   1. EffectOption (32B)    : Unified option, group ("inlines"), enum, color,
//                              bool bit, clamp range, alias & UI schema.
//   2. PrePassDesc (32B)     : Frame-level CPU-hoisted vm::VM tape (scalar/loop).
//   3. RtDecl (16B) + PassNode (64B) + SpecRule (16B) + UniformBind (16B)
//                            : Anonymous multi-pass RenderGraph executed via
//                              shared RtPool & PipeTT (0 hardcoded passes).
//   4. EmitterDesc (128B)    : Stateless deterministic particle/ribbon/grid mesh.
//   5. BundleAsset (32B)     : Embedded .zip texture (synchronous PNG -> RGBA8).
//   6. EffectSchema (64B)    : 1 L1 Cacheline routing automatically:
//                                graphId == 0 -> Fast-Tier 3-Tier Shader Fusion
//                                graphId != 0 -> Graph-Tier Generic Executor
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/parse.h"

namespace stockcut {
namespace effect_catalog {

// ============================================================================
// 1. CANONICAL FNV-1a HASHING (ZERO-ENUM IDENTITY, AXIOM H3 CONSTEVAL-LITERAL)
// ============================================================================
[[nodiscard]] constexpr u32 fnv1a_lower_n(const char* s, u32 len) noexcept {
    if (len == 0u) return 0u;
    u32 h = 2166136261u;
    for (u32 i = 0u; i < len; ++i) {
        u8 c = static_cast<u8>(s[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<u8>(c + 32u);
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

template <usize N>
[[nodiscard]] consteval u32 fnv1a_lower(const char (&lit)[N]) noexcept {
    return fnv1a_lower_n(lit, static_cast<u32>(N - 1u));
}

[[nodiscard]] constexpr u32 fnv1a_canon_n(const char* s, u32 len) noexcept {
    if (len == 0u) return 0u;
    u32 start = 0u;
    for (u32 i = 0u; i < len; ++i) {
        if (s[i] == '/' || s[i] == '\\') start = i + 1u;
    }
    while (start < len && s[start] == '_') ++start;
    u32 end = len;
    if (end - start > 12u &&
        s[end - 12u] == '.' && s[end - 11u] == 's' && s[end - 10u] == 'h' &&
        s[end - 9u]  == 'a' && s[end - 8u]  == 'd' && s[end - 7u]  == 'e' &&
        s[end - 6u]  == 'r' && s[end - 5u]  == '.' && s[end - 4u]  == 'g' &&
        s[end - 3u]  == 'l' && s[end - 2u]  == 's' && s[end - 1u]  == 'l') {
        end -= 12u;
    } else if (end - start > 5u &&
        s[end - 5u] == '.' && s[end - 4u] == 'g' && s[end - 3u] == 'l' &&
        s[end - 2u] == 's' && s[end - 1u] == 'l') {
        end -= 5u;
    } else if (end - start > 4u &&
        s[end - 4u] == '.' && s[end - 3u] == 'z' && s[end - 2u] == 'i' && s[end - 1u] == 'p') {
        end -= 4u;
    }
    u32 h = 2166136261u;
    for (u32 i = start; i < end; ++i) {
        u8 c = static_cast<u8>(s[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<u8>(c + 32u);
        if (c == '-' || c == ' ') c = '_';
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

template <usize N>
[[nodiscard]] consteval u32 fnv1a_canon(const char (&lit)[N]) noexcept {
    return fnv1a_canon_n(lit, static_cast<u32>(N - 1u));
}

[[nodiscard]] constexpr u32 fnv1a_canon_span(StringSpan s) noexcept {
    return fnv1a_canon_n(s.data, s.length);
}

} // namespace effect_catalog

namespace effect_registry {

using effect_catalog::fnv1a_lower;
using effect_catalog::fnv1a_lower_n;
using effect_catalog::fnv1a_canon;
using effect_catalog::fnv1a_canon_n;
using effect_catalog::fnv1a_canon_span;

constexpr u32 MAX_SCHEMAS               = 256u;     // schemaId 1..255 (0 = invalid)
constexpr u32 MAX_TOTAL_PARAMS          = 4096u;
constexpr u32 MAX_DEFAULT_FLOATS        = 16384u;
constexpr u32 MAX_NAME_POOL_BYTES       = 131072u;
constexpr u32 MAX_GLSL_POOL_BYTES       = 2u * 1024u * 1024u;
constexpr u32 MAX_EFFECT_FLOATS         = 92u;      // Up to 92 floats / 23 vec4 per effect instance
constexpr u32 MAX_MISSING_EFFECTS       = 64u;
constexpr u32 SHADER_SCRATCH_CAP        = 256u * 1024u;
constexpr u32 DEFAULTS_SCRATCH_CAP      = 128u;
constexpr u32 GRAPH_FRAME_SCRATCH_FLOATS = 512u;

enum class ParamKind : u8 {
    Float = 0u,
    Int   = 1u,
    Vec2  = 2u,
    Vec3  = 3u,
    Vec4  = 4u,
    Color = 5u,
    Bool  = 6u,
    Enum  = 7u,
    Group = 8u
};

namespace opt_f {
    constexpr u16 KEYFRAMABLE   = 1u << 0;
    constexpr u16 INLINE_GROUP  = 1u << 1;
    constexpr u16 SRGB_TO_LIN   = 1u << 2;
    constexpr u16 AFFECTS_SPEC  = 1u << 3;
    constexpr u16 IDENTITY_GATE = 1u << 4;
    constexpr u16 BOUNDED_RAD   = 1u << 5;
    constexpr u16 DEFAULT_ON    = 1u << 7;
    constexpr u16 CLAMP_RANGE   = 1u << 8;
    constexpr u16 CUSTOM_FLAG   = 1u << 9; // Sets bitIdx in bitSlab when explicitly provided in JSON!
}

// ============================================================================
// 2. UNIFIED EFFECT OPTION (32B = 1/2 CACHELINE), ALIAS (8B) & ENUM (16B)
// ============================================================================
struct alignas(32) EffectOption {
    u32   nameHash;    //  0.. 3 : fnv1a_canon(key) in JSON
    u32   uniformHash; //  4.. 7 : fnv1a_canon(glslUniform)
    u32   nameOff;     //  8..11 : Null-terminated canonical key in namePool_
    u16   regOff;      // 12..13 : Float offset in EffectArena::regSlab (0xFFFF for Group)
    u16   flags;       // 14..15 : opt_f::*
    float minVal;      // 16..19 : Range min (when opt_f::CLAMP_RANGE set)
    float maxVal;      // 20..23 : Range max (when opt_f::CLAMP_RANGE set)
    u8    kind;        // 24     : ParamKind
    u8    compCount;   // 25     : 0..4 floats
    u8    groupId;     // 26     : 0xFF = root; 0..63 = belongs to groupId
    u8    bitIdx;      // 27     : Bit 0..63 in instance bitSlab[0] (0xFF = none)
    u16   enumBegin;   // 28..29 : Start index in enumEntries_
    u8    enumCount;   // 30     : Number of enum entries
    u8    uiOrder;     // 31     : UI display order / own groupId when kind == Group
};
static_assert(sizeof(EffectOption) == 32 && alignof(EffectOption) == 32 && std::is_standard_layout_v<EffectOption>);

using ParamSlot = EffectOption;

struct alignas(16) OptionEnumEntry {
    u32   labelHash;   //  0.. 3 : fnv1a_canon(label)
    u32   labelOff;    //  4.. 7 : Null-terminated label in namePool_
    float value;       //  8..11 : Numeric value stored in regSlab
    u32   reserved;    // 12..15
};
static_assert(sizeof(OptionEnumEntry) == 16 && std::is_standard_layout_v<OptionEnumEntry>);

// Anonymous 16B pass slice tuple: [0]=nameHash, [1]=srcOff, [2]=srcLen, [3]=(u32(flags)<<16)|schemaId.
using PassSlice = MultiArray<u32, 4>;
static_assert(sizeof(PassSlice) == 16 && std::is_standard_layout_v<PassSlice>);

struct alignas(8) DefaultOverride {
    u32   nameHash;   // 0..3
    u32   compCount;  // 4..7
    float v[4];       // 8..23
};
static_assert(sizeof(DefaultOverride) == 24 && std::is_standard_layout_v<DefaultOverride>);

// ============================================================================
// 3. ANONYMOUS GRAPH-TIER DESCRIPTORS (PREPASS VM, RT, PASS, SPEC, EMITTER, ASSET)
// ============================================================================
struct alignas(32) PrePassDesc {
    u16 tapeId;        //  0.. 1 : Compiled vm::VM tape id
    u16 scratchOff;    //  2.. 3 : Base float offset in FrameScratch[512]
    u16 scratchFloats; //  4.. 5 : Floats written
    u16 loopCount;     //  6.. 7 : 1 = scalar, N = run i=0..N-1 with arrOffset = i*strideFloats
    u8  strideFloats;  //  8     : Stride per loop iteration (e.g. 4 for vec4[N] arrays)
    u8  condBitIdx;    //  9     : 0xFF = always; 0..63 = run only if bitSlab[0] bit set
    u8  flags;         // 10     : bit0 = usesExactTrig
    u8  reserved0;     // 11
    u32 reserved[5];   // 12..31
};
static_assert(sizeof(PrePassDesc) == 32 && std::is_standard_layout_v<PrePassDesc>);

enum class RtSizeMode : u8 {
    Full     = 0u, // (W, H)
    Half     = 1u, // (W/2, H/2)
    Quarter  = 2u, // (W/4, H/4)
    MipChain = 3u, // Mip[i] = (max(1, W>>(i+1)), max(1, H>>(i+1)))
    MixedWH  = 4u, // width from refRtW, height from refRtH
    Fixed    = 5u  // (fixedW, fixedH)
};

enum class RtFormat : u8 { RGBA8 = 0u, RGBA16F = 1u, R8 = 2u };

struct alignas(16) RtDecl {
    u8  rtId;        //  0 : Virtual RT index 0..15 inside bundle
    u8  sizeMode;    //  1 : RtSizeMode
    u8  format;      //  2 : RtFormat
    u8  filterWrap;  //  3 : bit0 = Nearest(1)/Linear(0), bits[1..2] = Clamp(0)/Repeat(1)
    u8  refRtW;      //  4 : Special refs: 0xFE=Full, 0xFD=Mip[i-1], 0xFC=Mip[i], 0..15=RtDecl
    u8  refRtH;      //  5
    u8  mipCountMax; //  6 : Max mip levels (e.g. 8)
    u8  flags;       //  7 : bit0 = persistentHistory
    u16 fixedW;      //  8.. 9
    u16 fixedH;      // 10..11
    u32 nameHash;    // 12..15
};
static_assert(sizeof(RtDecl) == 16 && std::is_standard_layout_v<RtDecl>);

enum class SpecCondKind : u8 {
    BitSet         = 0u, // (bits >> srcIdx) & 1
    ScratchGtEps   = 1u, // scratch[srcIdx] > cmpVal
    RegGtAndRegEq  = 2u, // (reg[srcIdx] > cmpVal) && (abs(reg[flags] - 0.0f) < 0.5f)
    RegGt          = 3u  // reg[srcIdx] > cmpVal
};

struct alignas(16) SpecRule {
    u32   defineNameOff; //  0.. 3 : Macro name in namePool_ (e.g. "SPEC_STATIC1")
    u8    condKind;      //  4     : SpecCondKind
    u8    srcIdx;        //  5     : bitIdx / regOff / scratchIdx
    u8    bitPos;        //  6     : Bit 0..31 in specKey
    u8    auxIdx;        //  7     : Secondary regOff for RegGtAndRegEq
    float cmpVal;        //  8..11
    u32   reserved;      // 12..15
};
static_assert(sizeof(SpecRule) == 16 && std::is_standard_layout_v<SpecRule>);

enum class UniformSpace : u8 { RegSlab = 0u, FrameScratch = 1u, Builtin = 2u };
enum class UniformComp  : u8 { Float = 0u, Vec2 = 1u, Vec4 = 2u, Int = 3u, Vec4Array = 4u, BoolInt = 5u };

enum class BuiltinUniform : u16 {
    InvRes                = 0u,  // vec2(1/W, 1/H)
    Res                   = 1u,  // vec2(W, H)
    VpRatio               = 2u,  // vec2(vpRatioX, vpRatioY)
    In0Texel              = 3u,  // vec2(1/in0W, 1/in0H)
    In0TexelX_MulScratch  = 4u,  // float(scratch[extra] / in0W)
    LoopSrcTexelY_MulScr  = 5u,  // float(scratch[extra] / loopSrcH)
    Mip0TexelY_MulScratch = 6u,  // float(scratch[extra] / mip0H)
    AxisStepH             = 7u,  // vec2(2/W, 0)
    AxisStepV             = 8u,  // vec2(0, 2/H)
    OrthoHalf             = 9u,  // vec2(orthoW, orthoH) from active Emitter
    InvOrthoHalf          = 10u, // vec2(1/orthoW, 1/orthoH) from active Emitter
    ConstWhite            = 11u, // vec4(1, 1, 1, 1)
    ConstInt              = 12u, // int(extra)
    TimeSec               = 13u, // float(timeSec)
    Env                   = 14u  // float(env)
};

struct alignas(16) UniformBind {
    u32 nameHash;  //  0.. 3 : fnv1a_lower(uniformName)
    u32 nameOff;   //  4.. 7 : Null-terminated uniform name in namePool_
    u8  srcSpace;  //  8     : UniformSpace
    u8  compType;  //  9     : UniformComp
    u16 srcOff;    // 10..11 : Offset in regSlab / frameScratch / BuiltinUniform
    u16 count;     // 12..13 : Array count (1 for scalar/vec, N for Vec4Array)
    u16 extra;     // 14..15 : Scratch index or int constant for Builtin
};
static_assert(sizeof(UniformBind) == 16 && std::is_standard_layout_v<UniformBind>);

enum class PassExecKind : u8 { Fullscreen = 0u, EmitterMesh = 1u, LoopUp = 2u, LoopDown = 3u };
enum class TexSourceKind : u8 { None = 0u, SceneInput = 1u, PrevOrScene = 2u, VirtualRt = 3u, BundleAsset = 4u, SharedAux = 5u };
enum class PassBlendMode : u8 { None = 0u, Alpha = 1u, PremulOver = 2u, Additive = 3u, Max = 4u };
enum class PassClearMode : u8 { Discard = 0u, ClearZero = 1u, Preserve = 2u };
enum class PassCondKind  : u8 { Always = 0u, BitSet = 1u, ScratchGtEps = 2u, AnyBitsOrRegGtOrBitClear = 3u, BitClear = 4u };
enum class PassOutKind   : u8 { VirtualRt = 0u, MipChain = 1u, FinalOutput = 2u, SelectRtOrFinal = 3u };

struct alignas(64) PassNode {
    u16 vsPassIdx;       //  0.. 1 : 0xFFFF = shared kQuadVS; else PassSlice index
    u16 fsPassIdx;       //  2.. 3 : PassSlice index (0xFFFF for pure Loop container)
    u16 bindBegin;       //  4.. 5 : Slice in uniformBinds_
    u16 bindCount;       //  6.. 7
    u16 specBegin;       //  8.. 9 : Slice in specRules_
    u8  specCount;       // 10
    u8  execKind;        // 11     : PassExecKind
    u8  blendMode;       // 12     : PassBlendMode
    u8  clearMode;       // 13     : PassClearMode
    u8  condKind;        // 14     : PassCondKind
    u8  condSrc;         // 15     : bitIdx / scratchIdx / regOff
    u8  inKind[4];       // 16..19 : TexSourceKind[0..3]
    u8  inIdx[4];        // 20..23 : rtId / assetIdx / auxId
    i8  inMipDelta[4];   // 24..27 : Mip delta inside Loop (0, -1, +1)
    u8  outKind;         // 28     : PassOutKind
    u8  outRtId;         // 29     : Target virtual RT id
    i8  outMipDelta;     // 30     : Target mip delta
    u8  emitterIdx;      // 31     : Index into graph emitters (when execKind == EmitterMesh)
    u8  loopRegIdx;      // 32     : Scratch index holding loop iteration count
    u8  loopSubCount;    // 33     : Number of following PassNodes belonging to this loop body (0..4)
    u8  altCondBit;      // 34     : For SelectRtOrFinal / AnyBitsOrRegGtOrBitClear: bitIdx
    u8  outRefW;         // 35     : Dynamic MixedWH width ref override (0xFF = use RtDecl)
    u32 condMask;        // 36..39 : Bitmask for AnyBitsOrRegGtOrBitClear
    u32 samplerNames[4]; // 40..55 : namePool_ offsets for sampler unit 0..3
    u8  outRefH;         // 56     : Dynamic MixedWH height ref override (0xFF = use RtDecl)
    u8  flags;           // 57     : bit0 = reuseLastEmitterMesh, bit1 = clearOnEmptyMesh
    u16 reserved0;       // 58..59
    u32 reserved1;       // 60..63
};
static_assert(sizeof(PassNode) == 64 && alignof(PassNode) == 64 && std::is_standard_layout_v<PassNode>);

enum class EmitterGeomMode : u8 { BillboardQuad = 0u, MotionRibbon = 1u, GridMesh = 2u };

struct alignas(64) EmitterDesc {
    u8    geomMode;      //  0 : EmitterGeomMode
    u8    histSamples;   //  1 : Trail history samples (2..32)
    u8    preSteps;      //  2 : Pre-integration steps (0..32)
    u8    flags;         //  3 : bit0=hasPrewarmBit, bit1=taperTip, bit2=miteredRibbon, bit3=sizeAffectsLife,
                         //     bit4=uvAlongX, bit5=fixedSpawnBox, bit6=hermiteSize, bit7=constTrailAlpha
    u16   maxParticles;  //  4.. 5 : Max simulated particles (1..512)
    u16   prewarmBitIdx; //  6.. 7 : Bit index in bitSlab[0] (0xFFFF = always prewarm)
    // Register offsets in instance regSlab (0xFFFF = fallback default)
    u16   rRate;         //  8.. 9
    u16   rSpeedScale;   // 10..11
    u16   rLifeMin;      // 12..13
    u16   rLifeMax;      // 14..15
    u16   rSizeMin;      // 16..17
    u16   rSizeMax;      // 18..19
    u16   rSpeedMin;     // 20..21
    u16   rSpeedMax;     // 22..23
    u16   rSpread;       // 24..25
    u16   rScale;        // 26..27
    u16   rDirX;         // 28..29
    u16   rRadial;       // 30..31
    u16   rOffsetY;      // 32..33
    u16   rNoiseAmp;     // 34..35
    u16   rSeed;         // 36..37
    u16   extraFlags;    // 38..39 : bit0=dirXRandom [0, dirX], bit1=fixedStepSim, bit2=curlNoise3D,
                         //          bit3=keepTrailOnDeath, bit4=arcLenUV, bit5=uniformTrailWidth, bit6=sortOldestFirst
    float trailSpanSec;  // 40..43 : trail span sec (or lifetime fraction when sizeAffectsLife)
    float noiseFreq;     // 44..47 : spatial/temporal noise frequency
    float noiseXWeight;  // 48..51 : X noise scale
    float noiseYWeight;  // 52..55 : Y noise scale
    float fadeInFrac;    // 56..59 : ColorOverLifetime fade-in fraction
    float fadeOutFrac;   // 60..63 : ColorOverLifetime fade-out fraction
    // Second 64B cacheline: generic data-driven physics/ribbon parameters (0 effect hardcode!)
    float spawnBoxX;     // 64..67 : Fixed world spawn box width (when fixedSpawnBox)
    float spawnBoxY;     // 68..71 : Fixed world spawn box height (when fixedSpawnBox)
    float velYMin;       // 72..75 : Additional vertical velocity range min
    float velYMax;       // 76..79 : Additional vertical velocity range max
    float speedModifier; // 80..83 : Global particle velocity multiplier
    float radialScale;   // 84..87 : Radial outward velocity scale
    float widthScale;    // 88..91 : Ribbon half-width scale relative to particle size
    float sizeSlope0;    // 92..95 : Cubic Hermite sizeOverLifetime outSlope at t=0
    float sizeSlope1;    // 96..99 : Cubic Hermite sizeOverLifetime inSlope at t=1
    float noiseScroll;   // 100..103 : Noise field scroll speed
    float noisePosAmt;   // 104..107 : Noise position amplitude multiplier
    float sizeCapFrac;   // 108..111 : Max particle size clamp as fraction of orthoH
    float simDt;         // 112..115 : Fixed simulation timestep in seconds (when fixedStepSim)
    float curlGain;      // 116..119 : Analytic 3D curl noise RMS gain (when curlNoise3D)
    float reservedF[2];  // 120..127
};
static_assert(sizeof(EmitterDesc) == 128 && alignof(EmitterDesc) == 64 && std::is_standard_layout_v<EmitterDesc>);

struct alignas(32) BundleAsset {
    u32 nameHash;   //  0.. 3 : Asset key hash (e.g. fnv1a_canon("noise"))
    u32 glTexId;    //  4.. 7 : Uploaded WebGL2 GLuint texture handle (0 = pending lazy upload)
    u32 width;      //  8..11
    u32 height;     // 12..15
    u32 pixelIdx;   // 16..19 : Index into assetPixelStore_ (INVALID_U32 if released/empty)
    u8  wrapMode;   // 20     : 0=Clamp, 1=Repeat
    u8  filterMode; // 21     : 0=Linear, 1=Nearest
    u8  flags;      // 22     : bit0 = validPixels, bit1 = uploaded
    u8  reserved0;  // 23
    u16 schemaId;   // 24..25
    u16 reserved1;  // 26..27
    u32 reserved2;  // 28..31
};
static_assert(sizeof(BundleAsset) == 32 && std::is_standard_layout_v<BundleAsset>);

struct alignas(64) EffectGraphDesc {
    u64 defaultBits;  //  0.. 7 : Default 64-bit group/bool mask copied into instance bitSlab[0]
    u16 schemaId;     //  8.. 9
    u16 prePassBegin; // 10..11
    u16 rtBegin;      // 12..13
    u16 passBegin;    // 14..15
    u16 emitterBegin; // 16..17
    u16 assetBegin;   // 18..19
    u8  prePassCount; // 20
    u8  rtCount;      // 21
    u8  passCount;    // 22
    u8  emitterCount; // 23
    u8  assetCount;   // 24
    u8  flags;        // 25     : bit0 = hasGroups
    u16 reserved0;    // 26..27
    u32 reserved[9];  // 28..63
};
static_assert(sizeof(EffectGraphDesc) == 64 && alignof(EffectGraphDesc) == 64 && std::is_standard_layout_v<EffectGraphDesc>);

constexpr u8 SCHEMA_FLAG_LOADED     = 1u << 0;
constexpr u8 SCHEMA_FLAG_HAS_TIME   = 1u << 1;
constexpr u8 SCHEMA_FLAG_AUX_NOISE  = 1u << 2;
constexpr u8 SCHEMA_FLAG_MULTI_PASS = 1u << 3;
constexpr u8 SCHEMA_FLAG_OPAQUE_OUT = 1u << 4;
constexpr u8 SCHEMA_FLAG_ZIP_BUNDLE = 1u << 5;
constexpr u8 SCHEMA_FLAG_PROJECTIVE = 1u << 6; // Unified Surface Projection stage (Central C/A/B OR Parallel Drop-Shadow -> Z-ordered bitmap!)

// Zero-bloat 32-bit packing inside EffectSchema::stageMeta (6 x 5-bit reg offsets + defaultParallel + valid):
//   [ 0.. 4] rCenter  (0..30, 31 = none)    [15..19] rOffset (0..30, 31 = none)
//   [ 5.. 9] rA       (0..30, 31 = none)    [20..24] rBlur   (0..30, 31 = none)
//   [10..14] rB       (0..30, 31 = none)    [25..29] rMode   (0..30, 31 = none)
//   [    30] defaultParallel (1 = Parallel / Drop-Shadow, 0 = Central Projection)
//   [    31] valid (1)
constexpr u8 PROJ_REG_NONE = 31u;
[[nodiscard]] constexpr u32 pack_proj_regs(
    u8 rCenter, u8 rA, u8 rB, u8 rOffset, u8 rBlur, u8 rMode, bool defaultParallel
) noexcept {
    const auto enc = [](u8 r) noexcept -> u32 {
        return (r < PROJ_REG_NONE) ? static_cast<u32>(r) : static_cast<u32>(PROJ_REG_NONE);
    };
    return  enc(rCenter) |
           (enc(rA)      <<  5u) |
           (enc(rB)      << 10u) |
           (enc(rOffset) << 15u) |
           (enc(rBlur)   << 20u) |
           (enc(rMode)   << 25u) |
           (defaultParallel ? (1u << 30u) : 0u) |
           (1u << 31u);
}
[[nodiscard]] constexpr u8   proj_reg_center(u32 meta) noexcept { return static_cast<u8>( meta        & 31u); }
[[nodiscard]] constexpr u8   proj_reg_a(u32 meta)      noexcept { return static_cast<u8>((meta >>  5) & 31u); }
[[nodiscard]] constexpr u8   proj_reg_b(u32 meta)      noexcept { return static_cast<u8>((meta >> 10) & 31u); }
[[nodiscard]] constexpr u8   proj_reg_offset(u32 meta) noexcept { return static_cast<u8>((meta >> 15) & 31u); }
[[nodiscard]] constexpr u8   proj_reg_blur(u32 meta)   noexcept { return static_cast<u8>((meta >> 20) & 31u); }
[[nodiscard]] constexpr u8   proj_reg_mode(u32 meta)   noexcept { return static_cast<u8>((meta >> 25) & 31u); }
[[nodiscard]] constexpr bool proj_is_parallel(u32 meta) noexcept { return ((meta >> 30) & 1u) != 0u; }

// Single Physical Law of Surface Projection (32B, 2 per cacheline):
//   P'(P) = C + k * (P - C) + delta
//   - Central Projection  (parallel == 0): invisible mathematical center C, k = (a + b) / a (C is NEVER rendered!)
//   - Parallel / Shadow   (parallel == 1): C = infinity -> k = 1, pure parallel shift delta + custom color + blur
struct alignas(16) Proj {
    float cx;        //  0.. 3 : Invisible math center X (target px; ignored when parallel == 1)
    float cy;        //  4.. 7 : Invisible math center Y (target px; ignored when parallel == 1)
    float a;         //  8..11 : Distance from invisible center C to object plane (> 0)
    float b;         // 12..15 : Signed distance from object plane to backdrop surface (b >= 0 behind, b < 0 in front)
    float offX;      // 16..19 : Parallel surface shift dX (target px)
    float offY;      // 20..23 : Parallel surface shift dY (target px)
    float blurPx;    // 24..27 : Optical blur radius (target px; 0 = razor-sharp, > 0 = 2-pass separable Gaussian)
    u8    parallel;  // 28     : 0 = Central Projection, 1 = Parallel / Drop-Shadow
    u8    layerMode; // 29     : 0 = UnifiedPlane, 1 = BehindSelf, 2 = InFront
    u16   pad;       // 30..31

    [[nodiscard]] inline bool transform(
        const Vec4f& srcRect, const Vec4f& srcXform,
        Vec4f& outRect, Vec4f& outXform
    ) const noexcept {
        float k = 1.0f;
        float baseCx = 0.0f;
        float baseCy = 0.0f;
        if (parallel == 0u) {
            if (a <= 1e-4f) return false;
            const float denom = a + b;
            if (denom <= 1e-4f) return false;
            k = denom / a;
            baseCx = cx;
            baseCy = cy;
        }
        outRect.x  = baseCx + k * (srcRect.x  - baseCx) + offX;
        outRect.y  = baseCy + k * (srcRect.y  - baseCy) + offY;
        outRect.z  = k * srcRect.z;
        outRect.w  = k * srcRect.w;
        outXform.x = baseCx + k * (srcXform.x - baseCx) + offX;
        outXform.y = baseCy + k * (srcXform.y - baseCy) + offY;
        outXform.z = srcXform.z; // Homothety & parallel translation preserve rotation angle identically
        outXform.w = 0.0f;
        return (outRect.z > 0.0f) && (outRect.w > 0.0f);
    }
};
static_assert(sizeof(Proj) == 32 && alignof(Proj) == 16 && std::is_trivially_copyable_v<Proj>);

// ============================================================================
// 4. LOAD-ONCE EFFECT SCHEMA (EXACTLY 64 BYTES = 1 L1 CACHELINE)
// ============================================================================
struct alignas(64) EffectSchema {
    u64 algebraWord;    //  0.. 7 : Derived 64-bit ABI | Domain | Traits | Aux | gateReg | boundedReg
    u32 effectHash;     //  8..11 : Primary canonical hash
    u32 aliasHash;      // 12..15 : Optional alias canonical hash (0 = none)
    u32 defaultRegOff;  // 16..19 : Offset in defaultRegs pool (floatCount floats)
    u32 glslFnOff;      // 20..23 : Offset in glslPool (Fast-Tier scoped fx_ext_<schemaId>)
    u32 glslFnLen;      // 24..27 : Byte length of transpiled GLSL function (0 for Graph-Tier)
    u32 nameOff;        // 28..31 : Offset to null-terminated canonical effect name in namePool
    u16 schemaId;       // 32..33 : 1..255
    u16 paramBegin;     // 34..35 : First index in Registry::params_ (EffectOption[])
    u16 paramCount;     // 36..37 : Number of options (root + groups + children)
    u8  floatCount;     // 38     : Vec4-aligned float count (0..92)
    u8  tapeVec4Count;  // 39     : 1 (header vec4) + (floatCount / 4)
    u8  abiStage;       // 40     : 0=UV, 1=SAMPLE, 2=COLOR, 3=GEOM
    u8  flags;          // 41     : SCHEMA_FLAG_*
    u8  gateRegIdx;     // 42     : Reg index of primary intensity/amount gate (or 0xFF)
    u8  boundedRegIdx;  // 43     : Reg index of radius bound (or 0xFF)
    u32 sourceHash;     // 44..47 : Raw source/zip FNV-1a hash (hot-reload detection)
    u32 auxSamplerMask; // 48..51 : [0..29] Aux sampler bits, [30..31] 2-bit FreqTier (abiStage untouched!)
    u16 passBegin;      // 52..53 : First index in Registry::passes_
    u8  passCount;      // 54     : Number of shader passes (1 for Fast-Tier, N for Graph-Tier)
    u8  graphId;        // 55     : 0 = Fast-Tier 1-pass fusion; 1..255 = Graph-Tier EffectGraphDesc
    u32 stageMeta;      // 56..59 : Packed stage register offsets (e.g. pack_proj_regs for SCHEMA_FLAG_PROJECTIVE)
    u32 schemaRevision; // 60..63 : Monotonic registration/hot-reload revision counter

    static constexpr u32 kAuxBitsMask  = 0x3FFFFFFFu;
    static constexpr u32 kFreqTierShift = 30u;

    [[nodiscard]] constexpr u8  freq_tier() const noexcept {
        return static_cast<u8>((auxSamplerMask >> kFreqTierShift) & 3u);
    }
    [[nodiscard]] constexpr u32 aux_bits_u32() const noexcept {
        return auxSamplerMask & kAuxBitsMask;
    }
    inline void set_freq_tier(u8 tier) noexcept {
        auxSamplerMask = (auxSamplerMask & kAuxBitsMask) | (static_cast<u32>(tier & 3u) << kFreqTierShift);
    }
};
static_assert(sizeof(EffectSchema) == 64 && alignof(EffectSchema) == 64 && std::is_standard_layout_v<EffectSchema>);

struct MissingEffectEntry {
    u32 hash;
    MultiArray<char, 60> name;
};
static_assert(sizeof(MissingEffectEntry) == 64);

// ============================================================================
// 5. EFFECT CENTER / REGISTRY (SINGLE SOURCE OF TRUTH, LAZY SLABS)
// ============================================================================
class EffectRegistry {
public:
    EffectRegistry() noexcept;
    static EffectRegistry& instance() noexcept;

    void clear() noexcept;

    // Register a self-contained .zip effect bundle (manifest.json + shaders/*.glsl + textures/*.png)
    u16 register_zip(Span<const u8> zipBytes, u32 extraAliasHash = 0u) noexcept;

    // Legacy / standalone .glsl & .shader.glsl registration (100% preserved for ExtractedEffects/)
    u16 register_glsl(
        StringSpan canonicalName,
        u32 aliasHash,
        const char* glslSource,
        u32 glslLen,
        const DefaultOverride* defaults = nullptr,
        u32 defaultCount = 0u
    ) noexcept;

    void bind_alias(u16 schemaId, u32 aliasHash) noexcept;

    [[nodiscard]] u16 find_by_hash(u32 canonHash) const noexcept;
    [[nodiscard]] u16 find_by_name(StringSpan name) const noexcept {
        return find_by_hash(fnv1a_canon_span(name));
    }
    // Lazy zero-overhead intrinsic builtin registration (0B when unused; external .zip/.glsl overrides win via find_by_hash)
    [[nodiscard]] u16 ensure_builtin(u32 canonHash) noexcept;
    [[nodiscard]] u16 find_or_builtin(u32 canonHash) noexcept {
        const u16 sid = find_by_hash(canonHash);
        return (sid != 0u) ? sid : ensure_builtin(canonHash);
    }
    [[nodiscard]] u16 find_or_builtin(StringSpan name) noexcept {
        return find_or_builtin(fnv1a_canon_span(name));
    }

    template <bool Checked = true>
    [[nodiscard]] [[gnu::always_inline]] inline decltype(auto) get_schema(u16 schemaId) const noexcept {
        if constexpr (Checked) {
            return (schemaId == 0u || schemaId > schemaCount_) ? nullptr : &schemas_[schemaId];
        } else {
            assert(schemaId > 0u && schemaId <= schemaCount_);
            return static_cast<const EffectSchema&>(schemas_[schemaId]);
        }
    }

    template <bool Checked = true>
    [[nodiscard]] [[gnu::always_inline]] inline const char* schema_glsl_fn(u16 schemaId, u32* outLen = nullptr) const noexcept {
        if constexpr (Checked) {
            if (schemaId == 0u || schemaId > schemaCount_ || !glslPool_.data()) {
                if (outLen) *outLen = 0u;
                return nullptr;
            }
        } else {
            assert(schemaId > 0u && schemaId <= schemaCount_);
        }
        const EffectSchema& sc = schemas_[schemaId];
        if constexpr (!Checked) {
            assert(sc.glslFnLen > 0u && (sc.glslFnOff + sc.glslFnLen) <= glslUsed_);
        }
        if (outLen) *outLen = sc.glslFnLen;
        return glslPool_.data() + sc.glslFnOff;
    }

    // Unified Option / Group / Enum Lookup
    [[nodiscard]] const EffectOption* find_option(u16 schemaId, u32 keyCanonHash, u8 groupId = 0xFFu) const noexcept;
    [[nodiscard]] const EffectOption* find_group(u16 schemaId, u32 keyCanonHash) const noexcept;
    [[nodiscard]] const EffectOption* find_param(u16 schemaId, u32 paramCanonHash) const noexcept {
        return find_option(schemaId, paramCanonHash, 0xFFu);
    }
    [[nodiscard]] bool resolve_enum(const EffectOption& opt, u32 labelCanonHash, float& outVal) const noexcept;
    [[nodiscard]] const OptionEnumEntry* enum_entries(const EffectOption& opt) const noexcept;

    [[nodiscard]] const EffectOption* schema_params(u16 schemaId, u32& outCount) const noexcept;
    [[nodiscard]] const float*        schema_default_regs(u16 schemaId) const noexcept;
    [[nodiscard]] u64                 schema_default_bits(u16 schemaId) const noexcept;
    [[nodiscard]] const char*         schema_name(u16 schemaId) const noexcept;
    [[nodiscard]] const char*         param_name(const EffectOption& p) const noexcept;
    [[nodiscard]] const char*         name_at(u32 nameOff) const noexcept {
        return (nameOff < nameUsed_) ? (namePool_.data() + nameOff) : "";
    }

    // Shader pass lookup (by index or canonical name)
    [[nodiscard]] Span<const char> pass_source_by_index(u16 passIdx) const noexcept;
    [[nodiscard]] Span<const char> find_pass_source(u16 schemaId, u32 passNameHash) const noexcept;
    [[nodiscard]] Span<const char> find_pass_source(u16 schemaId, StringSpan passName) const noexcept {
        return find_pass_source(schemaId, fnv1a_canon_span(passName));
    }

    // Graph-Tier accessors (used by generic GraphExecutor — 0 hardcoded effects!)
    [[nodiscard]] const EffectGraphDesc* get_graph(u8 graphId) const noexcept {
        return (graphId != 0u && graphId <= graphCount_ && graphs_.data()) ? &graphs_[graphId] : nullptr;
    }
    [[nodiscard]] Span<const PrePassDesc> graph_prepasses(const EffectGraphDesc& g) const noexcept {
        return (g.prePassCount && prepasses_.data()) ? Span<const PrePassDesc>(prepasses_.data() + g.prePassBegin, g.prePassCount) : Span<const PrePassDesc>{};
    }
    [[nodiscard]] Span<const RtDecl> graph_rts(const EffectGraphDesc& g) const noexcept {
        return (g.rtCount && rts_.data()) ? Span<const RtDecl>(rts_.data() + g.rtBegin, g.rtCount) : Span<const RtDecl>{};
    }
    [[nodiscard]] Span<const PassNode> graph_passes(const EffectGraphDesc& g) const noexcept {
        return (g.passCount && passNodes_.data()) ? Span<const PassNode>(passNodes_.data() + g.passBegin, g.passCount) : Span<const PassNode>{};
    }
    [[nodiscard]] Span<const EmitterDesc> graph_emitters(const EffectGraphDesc& g) const noexcept {
        return (g.emitterCount && emitters_.data()) ? Span<const EmitterDesc>(emitters_.data() + g.emitterBegin, g.emitterCount) : Span<const EmitterDesc>{};
    }
    [[nodiscard]] Span<const UniformBind> pass_uniforms(const PassNode& pn) const noexcept {
        return (pn.bindCount && uniformBinds_.data()) ? Span<const UniformBind>(uniformBinds_.data() + pn.bindBegin, pn.bindCount) : Span<const UniformBind>{};
    }
    [[nodiscard]] Span<const SpecRule> pass_specs(const PassNode& pn) const noexcept {
        return (pn.specCount && specRules_.data()) ? Span<const SpecRule>(specRules_.data() + pn.specBegin, pn.specCount) : Span<const SpecRule>{};
    }
    [[nodiscard]] BundleAsset* graph_asset_mut(const EffectGraphDesc& g, u8 localIdx) noexcept {
        return (localIdx < g.assetCount && assets_.data()) ? &assets_[g.assetBegin + localIdx] : nullptr;
    }
    [[nodiscard]] const BundleAsset* graph_asset(const EffectGraphDesc& g, u8 localIdx) const noexcept {
        return (localIdx < g.assetCount && assets_.data()) ? &assets_[g.assetBegin + localIdx] : nullptr;
    }
    [[nodiscard]] bool decode_asset_rgba(
        const BundleAsset& asset, AlignedPtr<u8[]>& outRgba, u32& outW, u32& outH
    ) const noexcept;
    void reset_all_asset_gl_handles() noexcept;

    // Missing effect queue (queried by thin JS resource loader)
    void clear_missing() noexcept { missingCount_ = 0u; }
    void record_missing(const char* name, u32 canonHash) noexcept;
    [[nodiscard]] u32  missing_count() const noexcept { return missingCount_; }
    [[nodiscard]] const MissingEffectEntry* missing_entry(u32 idx) const noexcept {
        return (idx < missingCount_ && missing_.data()) ? &missing_[idx] : nullptr;
    }

    // Project shader hooks (@hook <effect_id>:<stage> injected into Fuse::synth_glsl 1-pass!)
    // Stage ordinals: 0=uv_warp, 1=pre_sample, 2=post_color, 3=mask_alpha
    void clear_project_hooks() noexcept;
    bool register_project_hook(StringSpan effectName, u32 stage, StringSpan glslBody) noexcept;
    [[nodiscard]] u32 project_hook_count() const noexcept { return shaderHookCount_; }
    [[nodiscard]] u64 project_hook_hash() const noexcept { return shaderHookHash_; }
    [[nodiscard]] StringSpan project_hook_at(u32 idx, u32& outTargetHash, u32& outStage) const noexcept;

    // Upload scratch buffers (lazy: 0B until used; ZIP buffer resizes dynamically!)
    char*            shader_upload_scratch() noexcept;
    DefaultOverride* defaults_upload_scratch() noexcept;
    u8*              zip_upload_scratch(u32 byteLen) noexcept;
    [[nodiscard]] u32 zip_upload_cap() const noexcept { return zipScratchCap_; }
    void             release_zip_upload_scratch() noexcept;

    [[nodiscard]] u32 schema_count() const noexcept { return schemaCount_; }
    [[nodiscard]] u32 param_count() const noexcept  { return paramUsed_; }
    [[nodiscard]] u32 glsl_bytes_used() const noexcept { return glslUsed_; }
    [[nodiscard]] u32 generation() const noexcept   { return generation_; }
    [[nodiscard]] usize allocated_bytes() const noexcept {
        return static_cast<usize>(schemas_.capacity())      * sizeof(EffectSchema)
             + static_cast<usize>(params_.capacity())       * sizeof(EffectOption)
             + static_cast<usize>(defaultRegs_.capacity())  * sizeof(float)
             + static_cast<usize>(namePool_.capacity())
             + static_cast<usize>(glslPool_.capacity())
             + (dir_ ? sizeof(Dir) : 0u)
             + (uploadScratch_ ? SHADER_SCRATCH_CAP : 0u)
             + (defaultsScratch_ ? (DEFAULTS_SCRATCH_CAP * sizeof(DefaultOverride)) : 0u)
             + static_cast<usize>(missing_.capacity())      * sizeof(MissingEffectEntry)
             + static_cast<usize>(passes_.capacity())       * sizeof(PassSlice)
             + static_cast<usize>(paramDirKeys_.capacity()) * sizeof(u64)
             + static_cast<usize>(paramDirVals_.capacity()) * sizeof(u16)
             + static_cast<usize>(enumEntries_.capacity())  * sizeof(OptionEnumEntry)
             + static_cast<usize>(graphs_.capacity())       * sizeof(EffectGraphDesc)
             + static_cast<usize>(prepasses_.capacity())    * sizeof(PrePassDesc)
             + static_cast<usize>(rts_.capacity())          * sizeof(RtDecl)
             + static_cast<usize>(passNodes_.capacity())    * sizeof(PassNode)
             + static_cast<usize>(uniformBinds_.capacity()) * sizeof(UniformBind)
             + static_cast<usize>(specRules_.capacity())    * sizeof(SpecRule)
             + static_cast<usize>(emitters_.capacity())     * sizeof(EmitterDesc)
             + static_cast<usize>(assets_.capacity())       * sizeof(BundleAsset);
    }

private:
    // Anonymous 1024-entry open-addressing directory: word = (u64(schemaId) << 32) | canonHash.
    using Dir = MultiArray<u64, 1024>;
    struct AssetPixelBuf {
        AlignedPtr<u8[]> png;
        u32              pngLen = 0u;
    };

    void dir_insert(u32 hash, u16 schemaId) noexcept;
    void param_dir_grow() noexcept;
    void param_dir_insert(u16 schemaId, u8 bucket, u32 keyHash, u16 paramIdx, bool isAlias, u16 minValidIdx) noexcept;
    void param_dir_index_option(u16 schemaId, u16 paramIdx, u16 paramBegin) noexcept;
    void param_dir_index_alias(u16 schemaId, u32 aliasHash, u16 paramIdx, u16 paramBegin) noexcept;
    [[nodiscard]] const EffectOption* param_dir_find(
        u16 schemaId, u8 bucket, u32 keyHash, u16 paramBegin, u16 paramEnd
    ) const noexcept;
    void bind_param_alias(u16 schemaId, u32 canonKeyHash, u32 aliasHash) noexcept;
    u32  alloc_name(const char* s, u32 len) noexcept;
    u16  store_pass_source(u16 schemaId, u32 nameHash, const char* src, u32 len) noexcept;

    MultiArray<EffectSchema[], 64>       schemas_;
    MultiArray<EffectOption[], 128>      params_;
    MultiArray<float[], 256>             defaultRegs_;
    MultiArray<char[], 4096>             namePool_;
    MultiArray<char[], 16384>            glslPool_;
    MultiArray<PassSlice[], 16>          passes_;
    // Flat open-addressed O(1) param/group/alias directory (Axiom H4 — 0 new structs, 0 linear scans!)
    MultiArray<u64[], 256>               paramDirKeys_;
    MultiArray<u16[], 256>               paramDirVals_;
    MultiArray<OptionEnumEntry[], 16>    enumEntries_;

    // Anonymous Graph-Tier pools (truly lazy: 0B until a Graph-Tier .zip registers!)
    MultiArray<EffectGraphDesc[], 8>     graphs_;
    MultiArray<PrePassDesc[], 16>        prepasses_;
    MultiArray<RtDecl[], 32>             rts_;
    MultiArray<PassNode[], 32>           passNodes_;
    MultiArray<UniformBind[], 64>        uniformBinds_;
    MultiArray<SpecRule[], 32>           specRules_;
    MultiArray<EmitterDesc[], 8>         emitters_;
    MultiArray<BundleAsset[], 16>        assets_;
    AlignedPtr<AssetPixelBuf[]>          assetPixels_;
    u32                                  assetPixelCap_   = 0u;
    u32                                  assetPixelCount_ = 0u;

    AlignedPtr<Dir>                      dir_;
    AlignedPtr<char[]>                   uploadScratch_;
    AlignedPtr<DefaultOverride[]>        defaultsScratch_;
    AlignedPtr<u8[]>                     zipScratch_;
    u32                                  zipScratchCap_   = 0u;
    MultiArray<MissingEffectEntry[], 16> missing_;

    u32 schemaCount_      = 0u;
    u32 paramUsed_        = 0u;
    u32 defaultUsed_      = 0u;
    u32 nameUsed_         = 0u;
    u32 glslUsed_         = 0u;
    u32 passUsed_         = 0u;
    u32 paramDirMask_     = 255u;
    u32 paramDirCount_    = 0u;
    u32 enumUsed_         = 0u;
    u32 graphCount_       = 0u;
    u32 prepassUsed_      = 0u;
    u32 rtUsed_           = 0u;
    u32 passNodeUsed_     = 0u;
    u32 uniformBindUsed_  = 0u;
    u32 specRuleUsed_     = 0u;
    u32 emitterUsed_      = 0u;
    u32 assetUsed_        = 0u;
    u32 generation_       = 0u;
    u32 missingCount_     = 0u;
    // Anonymous 16B project shader hook record: [0]=targetEffectHash(0=wildcard), [1]=stage(0..3), [2]=codeOff, [3]=codeLen
    using ShaderHookRec = MultiArray<u32, 4>;
    MultiArray<ShaderHookRec[], 16>      shaderHooks_;
    MultiArray<char[], 2048>             hookPool_;
    u32 shaderHookCount_  = 0u;
    u32 hookPoolUsed_     = 0u;
    u64 shaderHookHash_   = 0ULL;
};

using EffectCenter = EffectRegistry;

} // namespace effect_registry
} // namespace stockcut
