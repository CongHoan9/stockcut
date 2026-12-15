// ============================================================================
// native/render/spec.h
// SYMBOLIC DRAW SPEC (64B), HARDWARE BLEND MODES & LAZY ARENA
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/mask.h"
#include "../core/hash.h"
#include "../core/parse.h"

namespace stockcut {

enum class Blend : u8 {
    Normal      = 0u,  // Union / Premultiplied SrcOver: (ONE, ONE_MINUS_SRC_ALPHA)
    Invert      = 1u,  // 0-FBO: (ONE_MINUS_DST_COLOR, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    Multiply    = 2u,  // 0-FBO: (DST_COLOR, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    Screen      = 3u,  // 0-FBO: (ONE_MINUS_DST_COLOR, ONE, ZERO, ONE)
    Add         = 4u,  // 0-FBO: (ONE, ONE, ZERO, ONE)
    Erase       = 5u,  // Subtract (A \ B, dst-out): (ZERO, ONE_MINUS_SRC_ALPHA, ZERO, ONE_MINUS_SRC_ALPHA)
    Shader      = 6u,  // Tight AABB backdrop snapshot + fused shader
    Sweep       = 7u,  // Light Sweep replace (source-atop): (DST_ALPHA, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    SweepAdd    = 8u,  // Light Sweep glow (atop-add):       (DST_ALPHA, ONE, ZERO, ONE)
    Intersect   = 9u,  // B inside A (source-in):            (DST_ALPHA, ZERO, DST_ALPHA, ZERO)
    Clip        = 10u, // A inside B (dst-in):               (ZERO, SRC_ALPHA, ZERO, SRC_ALPHA)
    SubtractInv = 11u, // B \ A (source-out):                (ONE_MINUS_DST_ALPHA, ZERO, ONE_MINUS_DST_ALPHA, ZERO)
    Exclude     = 12u, // A xor B (xor):                     (ONE_MINUS_DST_ALPHA, ONE_MINUS_SRC_ALPHA, ONE_MINUS_DST_ALPHA, ONE_MINUS_SRC_ALPHA)
    Nb          = 13u
};

// Single-source GLES3/WebGL2 hardware blend factor contract table (8B/entry, zero-branch lookup!)
struct BlendFactors {
    u16 srcRGB;
    u16 dstRGB;
    u16 srcA;
    u16 dstA;
};
static_assert(sizeof(BlendFactors) == 8);

// Exact Khronos GLES3 enum values (verified via static_assert against <GLES3/gl3.h> in renderer.cpp)
constexpr MultiArray<BlendFactors, static_cast<usize>(Blend::Nb)> kBlendFactors = {{
    { 0x0001u, 0x0303u, 0x0001u, 0x0303u }, //  0: Normal      (ONE, ONE_MINUS_SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA)
    { 0x0307u, 0x0303u, 0x0000u, 0x0001u }, //  1: Invert      (ONE_MINUS_DST_COLOR, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    { 0x0306u, 0x0303u, 0x0000u, 0x0001u }, //  2: Multiply    (DST_COLOR, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    { 0x0307u, 0x0001u, 0x0000u, 0x0001u }, //  3: Screen      (ONE_MINUS_DST_COLOR, ONE, ZERO, ONE)
    { 0x0001u, 0x0001u, 0x0000u, 0x0001u }, //  4: Add         (ONE, ONE, ZERO, ONE)
    { 0x0000u, 0x0303u, 0x0000u, 0x0303u }, //  5: Erase       (ZERO, ONE_MINUS_SRC_ALPHA, ZERO, ONE_MINUS_SRC_ALPHA)
    { 0x0001u, 0x0303u, 0x0001u, 0x0303u }, //  6: Shader      (falls back to Normal premult SrcOver)
    { 0x0304u, 0x0303u, 0x0000u, 0x0001u }, //  7: Sweep       (DST_ALPHA, ONE_MINUS_SRC_ALPHA, ZERO, ONE)
    { 0x0304u, 0x0001u, 0x0000u, 0x0001u }, //  8: SweepAdd    (DST_ALPHA, ONE, ZERO, ONE)
    { 0x0304u, 0x0000u, 0x0304u, 0x0000u }, //  9: Intersect   (DST_ALPHA, ZERO, DST_ALPHA, ZERO)
    { 0x0000u, 0x0302u, 0x0000u, 0x0302u }, // 10: Clip        (ZERO, SRC_ALPHA, ZERO, SRC_ALPHA)
    { 0x0305u, 0x0000u, 0x0305u, 0x0000u }, // 11: SubtractInv (ONE_MINUS_DST_ALPHA, ZERO, ONE_MINUS_DST_ALPHA, ZERO)
    { 0x0305u, 0x0303u, 0x0305u, 0x0303u }  // 12: Exclude     (ONE_MINUS_DST_ALPHA, ONE_MINUS_SRC_ALPHA, ONE_MINUS_DST_ALPHA, ONE_MINUS_SRC_ALPHA)
}};

[[nodiscard]] constexpr bool blend_is_hw(u8 b) noexcept {
    return b != 0u && b != static_cast<u8>(Blend::Shader) && b < static_cast<u8>(Blend::Nb);
}
[[nodiscard]] constexpr bool blend_is_porter_duff(u8 b) noexcept {
    return b == static_cast<u8>(Blend::Erase) ||
           (b >= static_cast<u8>(Blend::Sweep) && b < static_cast<u8>(Blend::Nb));
}
// Theorem E2.2 (Annihilating-at-Zero): Intersect, Clip, SubtractInv zero dst where src.a == 0 ->
// require full-RT scratch blit so pixels outside B's tight quad are mathematically annihilated!
[[nodiscard]] constexpr bool blend_annihilates_outside(u8 b) noexcept {
    return b >= static_cast<u8>(Blend::Intersect) && b <= static_cast<u8>(Blend::SubtractInv);
}
[[nodiscard]] constexpr bool blend_annihilates_outside(Blend b) noexcept {
    return blend_annihilates_outside(static_cast<u8>(b));
}

// Axiom G4: Packed composite op byte: bits [0..4] = Blend (0..12), bits [5..6] = Luma matte mode (0=alpha, 1=luma, 2=inv-luma)
namespace composite_luma {
    constexpr u8 NONE     = 0u;
    constexpr u8 LUMA     = 1u;
    constexpr u8 INV_LUMA = 2u;
}
[[nodiscard]] constexpr u8 pack_composite_op(Blend b, u8 lumaMode = composite_luma::NONE) noexcept {
    return static_cast<u8>((static_cast<u8>(b) & 0x1Fu) | ((lumaMode & 0x3u) << 5u));
}
[[nodiscard]] constexpr u8 composite_blend(u8 op) noexcept { return static_cast<u8>(op & 0x1Fu); }
[[nodiscard]] constexpr u8 composite_luma_mode(u8 op) noexcept { return static_cast<u8>((op >> 5u) & 0x3u); }

// Single-source O(1) FNV-1a Blend, Boolean Composite & Luma Track Matte LUT (Axiom H3 — 0 wrappers, 0 strlen!)
inline constexpr MultiArray<u64, 128> kBlendLut = build_hash_lut<128>(MultiArray<u64, 57>{{
    (static_cast<u64>(fnv1a_32_norm("normal"))             << 32) | static_cast<u64>(Blend::Normal),
    (static_cast<u64>(fnv1a_32_norm("union"))              << 32) | static_cast<u64>(Blend::Normal),
    (static_cast<u64>(fnv1a_32_norm("over"))               << 32) | static_cast<u64>(Blend::Normal),
    (static_cast<u64>(fnv1a_32_norm("source_over"))        << 32) | static_cast<u64>(Blend::Normal),
    (static_cast<u64>(fnv1a_32_norm("invert"))             << 32) | static_cast<u64>(Blend::Invert),
    (static_cast<u64>(fnv1a_32_norm("invert_backdrop"))    << 32) | static_cast<u64>(Blend::Invert),
    (static_cast<u64>(fnv1a_32_norm("difference"))         << 32) | static_cast<u64>(Blend::Invert),
    (static_cast<u64>(fnv1a_32_norm("multiply"))           << 32) | static_cast<u64>(Blend::Multiply),
    (static_cast<u64>(fnv1a_32_norm("multiply_bg"))        << 32) | static_cast<u64>(Blend::Multiply),
    (static_cast<u64>(fnv1a_32_norm("screen"))             << 32) | static_cast<u64>(Blend::Screen),
    (static_cast<u64>(fnv1a_32_norm("screen_bg"))          << 32) | static_cast<u64>(Blend::Screen),
    (static_cast<u64>(fnv1a_32_norm("add"))                << 32) | static_cast<u64>(Blend::Add),
    (static_cast<u64>(fnv1a_32_norm("additive"))           << 32) | static_cast<u64>(Blend::Add),
    (static_cast<u64>(fnv1a_32_norm("erase"))              << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("knockout"))           << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("subtract"))           << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("cut"))                << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("dst_out"))            << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("destination_out"))    << 32) | static_cast<u64>(Blend::Erase),
    (static_cast<u64>(fnv1a_32_norm("sweep"))              << 32) | static_cast<u64>(Blend::Sweep),
    (static_cast<u64>(fnv1a_32_norm("atop"))               << 32) | static_cast<u64>(Blend::Sweep),
    (static_cast<u64>(fnv1a_32_norm("source_atop"))        << 32) | static_cast<u64>(Blend::Sweep),
    (static_cast<u64>(fnv1a_32_norm("sweep_add"))          << 32) | static_cast<u64>(Blend::SweepAdd),
    (static_cast<u64>(fnv1a_32_norm("atop_add"))           << 32) | static_cast<u64>(Blend::SweepAdd),
    (static_cast<u64>(fnv1a_32_norm("light_sweep"))        << 32) | static_cast<u64>(Blend::SweepAdd),
    (static_cast<u64>(fnv1a_32_norm("glow_sweep"))         << 32) | static_cast<u64>(Blend::SweepAdd),
    (static_cast<u64>(fnv1a_32_norm("intersect"))          << 32) | static_cast<u64>(Blend::Intersect),
    (static_cast<u64>(fnv1a_32_norm("in"))                 << 32) | static_cast<u64>(Blend::Intersect),
    (static_cast<u64>(fnv1a_32_norm("source_in"))          << 32) | static_cast<u64>(Blend::Intersect),
    (static_cast<u64>(fnv1a_32_norm("clip"))               << 32) | static_cast<u64>(Blend::Clip),
    (static_cast<u64>(fnv1a_32_norm("dst_in"))             << 32) | static_cast<u64>(Blend::Clip),
    (static_cast<u64>(fnv1a_32_norm("destination_in"))     << 32) | static_cast<u64>(Blend::Clip),
    (static_cast<u64>(fnv1a_32_norm("mask"))               << 32) | static_cast<u64>(Blend::Clip),
    (static_cast<u64>(fnv1a_32_norm("subtract_inv"))       << 32) | static_cast<u64>(Blend::SubtractInv),
    (static_cast<u64>(fnv1a_32_norm("inv_subtract"))       << 32) | static_cast<u64>(Blend::SubtractInv),
    (static_cast<u64>(fnv1a_32_norm("out"))                << 32) | static_cast<u64>(Blend::SubtractInv),
    (static_cast<u64>(fnv1a_32_norm("source_out"))         << 32) | static_cast<u64>(Blend::SubtractInv),
    (static_cast<u64>(fnv1a_32_norm("exclude"))            << 32) | static_cast<u64>(Blend::Exclude),
    (static_cast<u64>(fnv1a_32_norm("xor"))                << 32) | static_cast<u64>(Blend::Exclude),
    // Axiom G4 Compositional Luma Track Matte (G1 o E2): ZERO new Blend enums, ZERO new renderer branches!
    (static_cast<u64>(fnv1a_32_norm("luma_clip"))          << 32) | pack_composite_op(Blend::Clip,      composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_mask"))          << 32) | pack_composite_op(Blend::Clip,      composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_matte"))         << 32) | pack_composite_op(Blend::Clip,      composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_intersect"))     << 32) | pack_composite_op(Blend::Intersect, composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_in"))            << 32) | pack_composite_op(Blend::Intersect, composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_erase"))         << 32) | pack_composite_op(Blend::Erase,     composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_cut"))           << 32) | pack_composite_op(Blend::Erase,     composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_subtract"))      << 32) | pack_composite_op(Blend::Erase,     composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_sweep"))         << 32) | pack_composite_op(Blend::Sweep,     composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("luma_atop"))          << 32) | pack_composite_op(Blend::Sweep,     composite_luma::LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_clip"))      << 32) | pack_composite_op(Blend::Clip,      composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_mask"))      << 32) | pack_composite_op(Blend::Clip,      composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_matte"))     << 32) | pack_composite_op(Blend::Clip,      composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_intersect")) << 32) | pack_composite_op(Blend::Intersect, composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_in"))        << 32) | pack_composite_op(Blend::Intersect, composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_erase"))     << 32) | pack_composite_op(Blend::Erase,     composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_cut"))       << 32) | pack_composite_op(Blend::Erase,     composite_luma::INV_LUMA),
    (static_cast<u64>(fnv1a_32_norm("inv_luma_sweep"))     << 32) | pack_composite_op(Blend::Sweep,     composite_luma::INV_LUMA)
}});

[[nodiscard]] constexpr u8 composite_op_from_hash(u32 canonHash) noexcept {
    return probe_hash_lut<128>(kBlendLut, canonHash, 0u);
}
[[nodiscard]] constexpr u8 composite_op(StringSpan s) noexcept {
    return composite_op_from_hash(fnv1a_32_norm_n(s.data, s.length));
}
[[nodiscard]] constexpr u8 blend_from_hash(u32 canonHash) noexcept {
    return composite_blend(composite_op_from_hash(canonHash));
}
static_assert(composite_blend(composite_op("normal")) == static_cast<u8>(Blend::Normal) &&
              composite_blend(composite_op("sweep_add")) == static_cast<u8>(Blend::SweepAdd) &&
              composite_blend(composite_op("xor")) == static_cast<u8>(Blend::Exclude) &&
              composite_blend(composite_op("destination_in")) == static_cast<u8>(Blend::Clip) &&
              composite_blend(composite_op("luma-clip")) == static_cast<u8>(Blend::Clip) &&
              composite_luma_mode(composite_op("luma-clip")) == composite_luma::LUMA &&
              composite_blend(composite_op("inv-luma-erase")) == static_cast<u8>(Blend::Erase) &&
              composite_luma_mode(composite_op("inv-luma-erase")) == composite_luma::INV_LUMA,
              "kBlendLut compile-time O(1) verification (E2 + G4 + H3)");

namespace spec_f {
    constexpr u16 BACKDROP   = 1u << 0;
    constexpr u16 SDF        = 1u << 1;
    constexpr u16 UNIT_GPU   = 1u << 2;
    constexpr u16 UNIT_BLEND = 1u << 3;
    constexpr u16 CANCEL     = 1u << 4;
    constexpr u16 TIME_REMAP = 1u << 5;
    constexpr u16 TRIM       = 1u << 6;
    constexpr u16 TIME_FX    = 1u << 7;  // Admitted GPU FX depends on continuous time / audio (disables Static Horizon)
    constexpr u16 ITEM_FX    = 1u << 8;  // Has non-projective object-stage GPU FX in fxSlab_
    constexpr u16 PROJECT       = 1u << 9;  // Has projective-stage GPU FX (Central Projection) in fxSlab_
    constexpr u16 ADJUSTMENT    = 1u << 10; // Axiom G4: Scoped Backdrop Adjustment Layer (filters enclosing targetFbo)
    constexpr u16 NON_OPAQUE_FX = 1u << 11; // Axiom H1: >= 1 admitted GPU FX entry is non-opaque-out (abiStage != 2 or !SCHEMA_FLAG_OPAQUE_OUT)
}

constexpr u32 MAX_ITEM_GPU_FX = 32u;

namespace gpu_fx_f {
    constexpr u8 INLINE  = 1u << 0; // Runtime dynamic VM hook override (in-place updatable per abiStage)
    constexpr u8 PROJECT = 1u << 1; // Belongs to Projective stage (Central Projection bitmap shader)
}

// Pre-validated, pre-resolved GPU FX stage entry (32 bytes = 1/2 cacheline, 0B dead padding!)
// ADMISSION INVARIANT (enforced ONCE at Cold Path Admission Gate Specs::push_gpu_fx):
//   - schemaId != 0 && schemaId <= EffectRegistry::schema_count() && glslFnLen > 0
//   - algebraWord != 0ULL
//   - blockRegOff & blockFloatCount resolved ONCE from EffectArena (or 0, 0 if 0-prop)
struct alignas(32) GpuFxEntry {
    u64 algebraWord;     //  0.. 7 : Validated != 0 from EffectSchema
    u32 effectHash;      //  8..11 : Pre-resolved EffectSchema::effectHash
    u32 blockRegOff;     // 12..15 : Pre-resolved EffectArena::regSlab offset
    u16 schemaId;        // 16..17 : Validated [1..schemaCount] (NEVER 0!)
    u16 instanceSlot;    // 18..19 : EffectArena slot or INVALID_U16
    u16 blockFloatCount; // 20..21 : Pre-resolved float count (0 if 0-prop)
    u8  abiStage;        // 22     : 0=UV, 1=SAMPLE, 2=COLOR
    u8  entryFlags;      // 23     : gpu_fx_f::*
    u32 sourceHash;      // 24..27 : Pre-resolved EffectSchema::sourceHash
    u32 paramMeta;       // 28..31 : tapeVec4Count | (gateRegIdx<<8) | (boundedRegIdx<<16) | (schemaFlags<<24)
};
static_assert(sizeof(GpuFxEntry) == 32 && alignof(GpuFxEntry) == 32 &&
              std::is_standard_layout_v<GpuFxEntry> && std::is_trivially_copyable_v<GpuFxEntry>);

struct alignas(64) Spec {
    u64   key;         //  0.. 7 : Zobrist64 spec + baked GPU FX chain key
    u64   auxMask;     //  8..15 : Union of AUX_* bits across all admitted GPU FX
    u32   gpuFxBegin;  // 16..19 : Contiguous slice start in Specs::fxSlab_
    u16   gpuFxCount;  // 20..21 : Validated GPU FX count in [0..MAX_ITEM_GPU_FX]
    u16   gpuFxCap;    // 22..23 : Reserved contiguous capacity in Specs::fxSlab_
    u16   padPx;       // 24..25 : Max quad AABB inflation px for UV distortion across chain
    u16   haloPx;      // 26..27 : Max stencil sampling radius px across chain
    u8    blendVal;    // 28     : Blend
    u8    gridN;       // 29     : 0/1=quad or 3D plane homography, 4..32=tessellated curved 3D mesh
    u16   flags;       // 30..31 : spec_f::*
    float tintR;       // 32..35
    float tintG;       // 36..39
    float tintB;       // 40..43
    float tintA;       // 44..47
    float settleMs;    // 48..51 : Temporal horizon -> STATIC_PURE after settleMs
    float timeRemapMs; // 52..55 : OnGeom remapped mediaT (ms; < 0 unused)
    u32   tapeOff;     // 56..59
    u32   epoch;       // 60..63 : Per-spec mutation epoch stamped by Specs::mut() (0B dead padding!)

    [[nodiscard]] static constexpr Spec identity() noexcept {
        return Spec{
            0ULL, 0ULL,
            0u, 0u, 0u,
            0u, 0u,
            static_cast<u8>(Blend::Normal), 0u, 0u,
            1.0f, 1.0f, 1.0f, 1.0f,
            0.0f, -1.0f,
            0u, 0u
        };
    }

    [[nodiscard]] constexpr Blend blend() const noexcept { return static_cast<Blend>(blendVal); }
    [[nodiscard]] constexpr bool  hw_blend() const noexcept {
        return blend_is_hw(blendVal);
    }
    [[nodiscard]] constexpr bool  is_adjustment() const noexcept {
        return (flags & spec_f::ADJUSTMENT) != 0u;
    }
    [[nodiscard]] constexpr bool  needs_backdrop() const noexcept {
        return (flags & (spec_f::BACKDROP | spec_f::ADJUSTMENT)) != 0u || blendVal == static_cast<u8>(Blend::Shader);
    }
    [[nodiscard]] constexpr bool  has_shader() const noexcept {
        return (flags & spec_f::ITEM_FX) != 0u;
    }
    [[nodiscard]] constexpr bool  has_project() const noexcept {
        return (flags & spec_f::PROJECT) != 0u;
    }
    [[nodiscard]] constexpr bool  has_any_gpu_fx() const noexcept {
        return gpuFxCount != 0u;
    }
    [[nodiscard]] constexpr bool  has_time_fx() const noexcept {
        return (flags & spec_f::TIME_FX) != 0u;
    }

    inline void rehash() noexcept {
        u64 h = (key != 0ULL) ? key : HASH_GOLDEN_64;
        h = hash_mix64(h, (static_cast<u64>(gpuFxBegin) << 32) | (static_cast<u64>(gpuFxCount) << 16) |
                          static_cast<u64>(padPx));
        h = hash_mix64(h, (static_cast<u64>(blendVal) << 24) | (static_cast<u64>(gridN) << 16) |
                          static_cast<u64>(flags));
        h = hash_mix64(h, auxMask ^ static_cast<u64>(haloPx));
        key = (h == 0ULL) ? 1ULL : h;
    }
};
static_assert(sizeof(Spec) == 64 && alignof(Spec) == 64 &&
              std::is_standard_layout_v<Spec> && std::is_trivially_copyable_v<Spec>);

class Specs {
public:
    // O(1) Quantum-Entangled Clear: clearing mask_ & fxUsed_ invalidates all slots without touching slabs!
    inline void clear() noexcept {
        mask_.clear();
        fxUsed_    = 0u;
        projCount_ = 0u;
        ++epoch_;
    }

    inline void clear_slot(u32 slot) noexcept {
        if (mask_.test_bit(slot)) {
            if (data_[slot].has_project() && projCount_ > 0u) --projCount_;
            mask_.clear_bit(slot);
            ++epoch_;
        }
    }

    // Mask Inf: unbounded slot index, 1-check Quantum Entanglement (bit==1 ==> slot < data_.capacity())
    [[nodiscard]] [[gnu::always_inline]] inline bool has(u32 slot) const noexcept {
        return mask_.test_bit(slot);
    }
    [[nodiscard]] [[gnu::always_inline]] inline bool any() const noexcept { return mask_.any(); }
    [[nodiscard]] [[gnu::always_inline]] inline bool any_project() const noexcept { return projCount_ != 0u; }
    [[nodiscard]] [[gnu::always_inline]] inline u32  epoch() const noexcept { return epoch_; }

    [[nodiscard]] inline Spec& mut(u32 slot) noexcept {
        if (slot >= data_.capacity()) [[unlikely]] {
            data_.ensure_capacity(slot + 1u, Spec::identity());
        }
        if (!mask_.test_bit(slot)) {
            data_[slot] = Spec::identity();
            mask_.set_bit(slot, true);
        }
        ++epoch_;
        data_[slot].epoch = epoch_;
        return data_[slot];
    }

    // Differential Runtime Hook Mutator: avoids bumping global epoch_ unless slot was newly created!
    [[nodiscard]] inline Spec& mut_inline(u32 slot) noexcept {
        if (slot >= data_.capacity()) [[unlikely]] {
            data_.ensure_capacity(slot + 1u, Spec::identity());
        }
        if (!mask_.test_bit(slot)) [[unlikely]] {
            data_[slot] = Spec::identity();
            mask_.set_bit(slot, true);
            ++epoch_;
        }
        return data_[slot];
    }
    [[gnu::always_inline]] inline void bump_epoch() noexcept { ++epoch_; }

    template <bool Checked = true>
    [[nodiscard]] [[gnu::always_inline]] inline decltype(auto) at(u32 slot) const noexcept {
        if constexpr (Checked) {
            return mask_.test_bit(slot) ? &data_[slot] : nullptr;
        } else {
            assert(mask_.test_bit(slot));
            return static_cast<const Spec&>(data_[slot]);
        }
    }

    [[nodiscard]] static constexpr bool is_fx_entry_opaque_out(const GpuFxEntry& e) noexcept {
        return e.abiStage == 2u && ((e.paramMeta >> 24u) & (1u << 4u)) != 0u;
    }

    // SINGLE COLD-PATH ADMISSION GATE: invalid entries (schemaId==0, algebraWord==0, >MAX_ITEM_GPU_FX)
    // are rejected ONCE here and can NEVER exist in fxSlab_ -> Hot Path executes 0 defensive branches!
    inline bool push_gpu_fx(
        Spec& sp,
        const GpuFxEntry& entry,
        u64 extraAuxBits,
        u16 pad,
        u16 halo,
        u8  gN,
        u16 extraFlags
    ) noexcept {
        if (entry.schemaId == 0u || entry.algebraWord == 0ULL) return false;
        const u16 stageFlag = ((entry.entryFlags & gpu_fx_f::PROJECT) != 0u) ? spec_f::PROJECT : spec_f::ITEM_FX;
        const u16 allFlags  = extraFlags | stageFlag;

        // Runtime inline override: overwrite existing inline slot for same abiStage in-place (0 slab growth!)
        if ((entry.entryFlags & gpu_fx_f::INLINE) != 0u && sp.gpuFxCount > 0u) {
            GpuFxEntry* dst = fxSlab_.data() + sp.gpuFxBegin;
            for (u32 i = 0u; i < sp.gpuFxCount; ++i) {
                if ((dst[i].entryFlags & gpu_fx_f::INLINE) != 0u && dst[i].abiStage == entry.abiStage) {
                    dst[i] = entry;
                    sp.auxMask |= extraAuxBits;
                    if (pad > sp.padPx) sp.padPx = pad;
                    if (halo > sp.haloPx) sp.haloPx = halo;
                    if (gN > sp.gridN) sp.gridN = gN;
                    if (stageFlag == spec_f::PROJECT && !sp.has_project()) ++projCount_;
                    u16 nonOpaqueBit = 0u;
                    for (u32 j = 0u; j < sp.gpuFxCount; ++j) {
                        if (!is_fx_entry_opaque_out(dst[j])) { nonOpaqueBit = spec_f::NON_OPAQUE_FX; break; }
                    }
                    sp.flags = static_cast<u16>((sp.flags & ~spec_f::NON_OPAQUE_FX) | allFlags | nonOpaqueBit);
                    sp.key = hash_mix64(sp.key ? sp.key : HASH_GOLDEN_64,
                                        (static_cast<u64>(entry.schemaId) << 32) | entry.sourceHash);
                    ++epoch_;
                    sp.epoch = epoch_;
                    return true;
                }
            }
        }

        if (sp.gpuFxCount >= MAX_ITEM_GPU_FX) return false;

        if (sp.gpuFxCount >= sp.gpuFxCap) {
            const u16 newCap = (sp.gpuFxCap == 0u)
                ? 4u
                : static_cast<u16>(min<u32>(MAX_ITEM_GPU_FX, static_cast<u32>(sp.gpuFxCap) * 2u));
            if (sp.gpuFxCap > 0u && (sp.gpuFxBegin + sp.gpuFxCap) == fxUsed_) {
                const u32 grow = static_cast<u32>(newCap - sp.gpuFxCap);
                if (fxUsed_ + grow > fxSlab_.capacity()) [[unlikely]] {
                    fxSlab_.ensure_zeroed(fxUsed_ + grow);
                }
                fxUsed_ += grow;
                sp.gpuFxCap = newCap;
            } else {
                const u32 newBegin = fxUsed_;
                if (newBegin + newCap > fxSlab_.capacity()) [[unlikely]] {
                    fxSlab_.ensure_zeroed(newBegin + newCap);
                }
                if (sp.gpuFxCount > 0u) {
                    std::memcpy(fxSlab_.data() + newBegin,
                                fxSlab_.data() + sp.gpuFxBegin,
                                static_cast<usize>(sp.gpuFxCount) * sizeof(GpuFxEntry));
                }
                sp.gpuFxBegin = newBegin;
                sp.gpuFxCap   = newCap;
                fxUsed_       = newBegin + newCap;
            }
        }

        fxSlab_[sp.gpuFxBegin + sp.gpuFxCount] = entry;
        ++sp.gpuFxCount;
        sp.auxMask |= extraAuxBits;
        if (pad > sp.padPx) sp.padPx = pad;
        if (halo > sp.haloPx) sp.haloPx = halo;
        if (gN > sp.gridN) sp.gridN = gN;
        if (stageFlag == spec_f::PROJECT && !sp.has_project()) ++projCount_;
        sp.flags |= static_cast<u16>(allFlags | (is_fx_entry_opaque_out(entry) ? 0u : spec_f::NON_OPAQUE_FX));
        sp.key = hash_mix64(sp.key ? sp.key : HASH_GOLDEN_64,
                            (static_cast<u64>(entry.schemaId) << 32) |
                            (static_cast<u64>(entry.instanceSlot) << 16) |
                            static_cast<u64>(sp.gpuFxCount));
        ++epoch_;
        sp.epoch = epoch_;
        return true;
    }

    // HOT PATH: 0 branches, 0 pointer chasing, 0 EffectRegistry/EffectArena lookups!
    [[nodiscard]] [[gnu::always_inline]] inline Span<const GpuFxEntry> gpu_fx(const Spec& sp) const noexcept {
        assert(sp.gpuFxCount <= MAX_ITEM_GPU_FX &&
               (sp.gpuFxCount == 0u || (sp.gpuFxBegin + sp.gpuFxCount) <= fxUsed_));
        return Span<const GpuFxEntry>(fxSlab_.data() + sp.gpuFxBegin, sp.gpuFxCount);
    }

    // Axiom H1 O(1) Eager Monoid Reader: spec_f::NON_OPAQUE_FX is folded once in push_gpu_fx (0 loops!).
    [[nodiscard]] [[gnu::always_inline]] static constexpr bool is_spec_opaque_out(const Spec& sp) noexcept {
        return (sp.flags & spec_f::NON_OPAQUE_FX) == 0u;
    }

private:
    u32                          epoch_     = 1u;
    u32                          projCount_ = 0u;
    u32                          fxUsed_    = 0u;
    DefaultSlotMask              mask_{};
    MultiArray<Spec[], 64>       data_;
    MultiArray<GpuFxEntry[], 64> fxSlab_;
};

} // namespace stockcut
