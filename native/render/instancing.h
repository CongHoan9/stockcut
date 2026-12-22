// ============================================================================
// native/render/instancing.h
// HARDWARE INSTANCED QUAD RENDERING (SINGLE 32B HALF-CACHELINE CONTRACT, 0 FALLBACK)
// ----------------------------------------------------------------------------
// Zero-Fallback Unified 32-byte Packet (2 quads per L1 cacheline, 1 VS, 1 VAO ring):
//   - i16[4] rect   : Normalized [0..1]^2 Biased Q0.15 (x,y in [-0.5..+1.5), w,h in [0..+2.0)) OR bit30=1 -> Signed Q3.12 [-8..+8)
//   - u16[4] uv     : UNORM16 [0..1] OR bit31=1 -> [-8..+8] signed-biased tiled UV
//   - i16[2] pivot  : same normalized range as rect (bit30)
//   - float  rotRad : exact IEEE-754 float32 rotation (0 CPU trig, bit-exact GPU isotropic cos/sin)
//   - u32 colorPacked : RGBA8 (or mode==2: 15-bit hole | 1-bit circle | 8-bit alpha)
//   - u32 packedMeta  : mode[0..2] | tier[3..5] | slice[6..16] | zRank[17..29] | wideNorm[30] | uvWide8[31]
// ============================================================================
#pragma once

#include "types.h"
#include "arch.h"
#include "ds.h"
#include "concepts.h"
#include "calc.h"
#include "memory.h"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include <emscripten/html5.h>
#else
using GLuint = stockcut::u32;
using GLint = stockcut::i32;
using GLenum = stockcut::u32;
using GLsizei = stockcut::i32;
using GLsizeiptr = stockcut::u32;
using GLintptr = stockcut::u32;
#endif

namespace stockcut {
namespace render {

constexpr u32 MAX_INSTANCED_QUADS = 4096;
constexpr u32 INSTANCE_RING_DEPTH = 8;
constexpr u32 QUAD_META_WIDE_NORM_BIT = 1u << 30u; // bit30: 0=Biased Q0.15 [-0.5..1.5)/[0..2.0), 1=Signed Q3.12 [-8..+8)
constexpr u32 QUAD_META_UV_WIDE8_BIT  = 1u << 31u; // bit31: [-8..+8] UV range via (u * 16.0 - 8.0)

// ============================================================================
// 1. Quad (EXACT 32B = 1/2 L1 CACHELINE, RESOLUTION-INDEPENDENT [0..1]^2!)
// ============================================================================
struct alignas(32) Quad {
    i16   rect[4];      // Offset  0.. 7: [x_n, y_n, w_n, h_n] quantized (Biased Q0.15 or Signed Q3.12)
    u16   uv[4];        // Offset  8..15: [u0, v0, u1, v1] (unorm16 [0..1] or [-8..+8])
    i16   pivot[2];     // Offset 16..19: [pivotX_n, pivotY_n] quantized
    float rotRad;       // Offset 20..23: exact IEEE-754 float32 rotation
    u32   colorPacked;  // Offset 24..27: RGBA8 (or mode==2 mask metadata)
    u32   packedMeta;   // Offset 28..31: mode[0..2]|tier[3..5]|slice[6..16]|zRank[17..29]|wideNorm[30]|uvWide8[31]

    static constexpr u32 pack_meta(
        u32 mode, u32 texTier, u32 texSlice, u32 zRank,
        bool wideNorm = false, bool uvWide8 = false
    ) noexcept {
        return (mode & 7u) |
               ((texTier & 7u) << 3u) |
               ((texSlice & 2047u) << 6u) |
               ((zRank & 8191u) << 17u) |
               (wideNorm ? QUAD_META_WIDE_NORM_BIT : 0u) |
               (uvWide8 ? QUAD_META_UV_WIDE8_BIT : 0u);
    }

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

    [[nodiscard]] [[gnu::always_inline]] static inline bool needs_uv_wide(
        float uv0, float v0, float uv1, float v1
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vUv = wasm_f32x4_make(uv0, v0, uv1, v1);
        const v128_t ok  = wasm_v128_and(
            wasm_f32x4_ge(vUv, wasm_f32x4_const_splat(0.0f)),
            wasm_f32x4_le(vUv, wasm_f32x4_const_splat(1.0f)));
        return !wasm_i32x4_all_true(ok);
#else
        return (uv0 < 0.0f) | (uv0 > 1.0f) | (v0 < 0.0f) | (v0 > 1.0f) |
               (uv1 < 0.0f) | (uv1 > 1.0f) | (v1 < 0.0f) | (v1 > 1.0f);
#endif
    }

    // Zero-shuffle SIMD128 packer straight from aligned SoA Vec4f planes into normalized [0..1]^2 Biased Q0.15 / Q3.12
    [[gnu::always_inline]] inline void pack_unit_flip_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
        float invW, float invH, u32 baseMeta
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vInvR = wasm_f32x4_make(invW, invH, invW, invH);
        const v128_t vInvP = wasm_f32x4_make(invW, invH, 0.0f, 0.0f);
        const v128_t vRN   = wasm_f32x4_mul(wasm_v128_load(&r4), vInvR);
        const v128_t vXf   = wasm_v128_load(&xf);
        const v128_t vPN   = wasm_f32x4_mul(wasm_i32x4_shuffle(vXf, wasm_f32x4_const_splat(0.0f), 0, 1, 4, 5), vInvP);
        const v128_t vRMin = wasm_f32x4_const(-0.5f, -0.5f, 0.0f, 0.0f);
        const v128_t vRMax = wasm_f32x4_const(1.49995f, 1.49995f, 1.99995f, 1.99995f);
        const v128_t vPMin = wasm_f32x4_const(-0.5f, -0.5f, -0.5f, -0.5f);
        const v128_t vPMax = wasm_f32x4_const(1.49995f, 1.49995f, 1.49995f, 1.49995f);
        const v128_t okR   = wasm_v128_and(wasm_f32x4_ge(vRN, vRMin), wasm_f32x4_le(vRN, vRMax));
        const v128_t okP   = wasm_v128_and(wasm_f32x4_ge(vPN, vPMin), wasm_f32x4_le(vPN, vPMax));
        const bool widePos = !wasm_i32x4_all_true(wasm_v128_and(okR, okP));
        const v128_t vRBias = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 1.0f, 1.0f);
        const v128_t vPBias = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 0.0f, 0.0f);
        const v128_t vScale = wasm_f32x4_splat(widePos ? 4096.0f : 32768.0f);
        const v128_t viRect = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vRN, vRBias), vScale)));
        const v128_t viPiv  = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vPN, vPBias), vScale)));
        const v128_t v16    = wasm_i16x8_narrow_i32x4(viRect, viPiv);
        wasm_v128_store64_lane(rect, v16, 0);
        wasm_v128_store32_lane(pivot, v16, 2);
        // Zero-Flip Upload Law: Host media textures stay in native Y-down (0,0)->(1,1); orientation resolves once at VS clip!
        constexpr u64 kUnitUv64 = 0xFFFFFFFF00000000ULL;
        std::memcpy(uv, &kUnitUv64, sizeof(kUnitUv64));
        rotRad = xf.z;
        {
            const v128_t vCol = wasm_v128_load(&c4);
            const v128_t vf   = wasm_f32x4_add(
                wasm_f32x4_mul(vCol, wasm_f32x4_splat(255.0f)),
                wasm_f32x4_splat(0.5f));
            const v128_t v0   = wasm_f32x4_pmax(wasm_f32x4_const_splat(0.0f), wasm_f32x4_pmin(wasm_f32x4_splat(255.0f), vf));
            const v128_t vi   = wasm_i32x4_trunc_sat_f32x4(v0);
            const v128_t c16  = wasm_u16x8_narrow_i32x4(vi, vi);
            const v128_t c8   = wasm_u8x16_narrow_i16x8(c16, c16);
            colorPacked = static_cast<u32>(wasm_i32x4_extract_lane(c8, 0));
        }
        packedMeta = baseMeta | (widePos ? QUAD_META_WIDE_NORM_BIT : 0u);
#else
        const float xn = r4.x * invW, yn = r4.y * invH, wn = r4.z * invW, hn = r4.w * invH;
        const float pxn = xf.x * invW, pyn = xf.y * invH;
        const bool widePos = needs_wide_norm(xn, yn, wn, hn, pxn, pyn);
        pack_rect_norm(xn, yn, wn, hn, widePos, rect);
        uv[0] = 0u; uv[1] = 0u; uv[2] = 65535u; uv[3] = 65535u;
        pack_pivot_norm(pxn, pyn, widePos, pivot);
        rotRad = xf.z;
        colorPacked = pack_rgba8(c4.x, c4.y, c4.z, c4.w);
        packedMeta = baseMeta | (widePos ? QUAD_META_WIDE_NORM_BIT : 0u);
#endif
    }

    // In-place 12B SIMD128 delta patch for QFLAG_PURE_BOX quads (normalized [0..1]^2, preserves UV/rotRad/color/meta!)
    // Deep-zoom >8x quads bypass PATCH_DIRECT at renderer.cpp so UV is never double-clipped across frames.
    [[gnu::always_inline]] inline void patch_rect_pivot_v4(
        const Vec4f& r4, const Vec4f& xf, float invW, float invH
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vInvR = wasm_f32x4_make(invW, invH, invW, invH);
        const v128_t vInvP = wasm_f32x4_make(invW, invH, 0.0f, 0.0f);
        const v128_t vRN   = wasm_f32x4_mul(wasm_v128_load(&r4), vInvR);
        const v128_t vXf   = wasm_v128_load(&xf);
        const v128_t vPN   = wasm_f32x4_mul(wasm_i32x4_shuffle(vXf, wasm_f32x4_const_splat(0.0f), 0, 1, 4, 5), vInvP);
        const v128_t vRMin = wasm_f32x4_const(-0.5f, -0.5f, 0.0f, 0.0f);
        const v128_t vRMax = wasm_f32x4_const(1.49995f, 1.49995f, 1.99995f, 1.99995f);
        const v128_t vPMin = wasm_f32x4_const(-0.5f, -0.5f, -0.5f, -0.5f);
        const v128_t vPMax = wasm_f32x4_const(1.49995f, 1.49995f, 1.49995f, 1.49995f);
        const v128_t okR   = wasm_v128_and(wasm_f32x4_ge(vRN, vRMin), wasm_f32x4_le(vRN, vRMax));
        const v128_t okP   = wasm_v128_and(wasm_f32x4_ge(vPN, vPMin), wasm_f32x4_le(vPN, vPMax));
        const bool widePos = !wasm_i32x4_all_true(wasm_v128_and(okR, okP));
        const v128_t vRBias = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 1.0f, 1.0f);
        const v128_t vPBias = widePos ? wasm_f32x4_const_splat(0.0f) : wasm_f32x4_const(0.5f, 0.5f, 0.0f, 0.0f);
        const v128_t vScale = wasm_f32x4_splat(widePos ? 4096.0f : 32768.0f);
        const v128_t viRect = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vRN, vRBias), vScale)));
        const v128_t viPiv  = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_f32x4_sub(vPN, vPBias), vScale)));
        const v128_t v16    = wasm_i16x8_narrow_i32x4(viRect, viPiv);
        wasm_v128_store64_lane(rect, v16, 0);
        wasm_v128_store32_lane(pivot, v16, 2);
#else
        const float xn = r4.x * invW, yn = r4.y * invH, wn = r4.z * invW, hn = r4.w * invH;
        const float pxn = xf.x * invW, pyn = xf.y * invH;
        const bool widePos = needs_wide_norm(xn, yn, wn, hn, pxn, pyn);
        pack_rect_norm(xn, yn, wn, hn, widePos, rect);
        pack_pivot_norm(pxn, pyn, widePos, pivot);
#endif
        packedMeta = (packedMeta & ~QUAD_META_WIDE_NORM_BIT) | (widePos ? QUAD_META_WIDE_NORM_BIT : 0u);
    }

    // In-place SIMD128 delta patch for geometry + rotation + color (preserves UV, texTier, texSlice, mode!)
    [[gnu::always_inline]] inline void patch_geom_color_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4, float invW, float invH
    ) noexcept {
        patch_rect_pivot_v4(r4, xf, invW, invH);
        rotRad = xf.z;
#if defined(__wasm_simd128__)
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
        colorPacked = pack_rgba8(c4.x, c4.y, c4.z, c4.w);
#endif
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

    [[gnu::always_inline]] static inline void pack_pivot_norm(
        float pxn, float pyn, bool wideNorm, i16 out[2]
    ) noexcept {
        const float mul  = wideNorm ? 4096.0f : 32768.0f;
        const float bPos = wideNorm ? 0.0f : 0.5f;
        out[0] = pack_i16_sat((pxn - bPos) * mul);
        out[1] = pack_i16_sat((pyn - bPos) * mul);
    }

    [[gnu::always_inline]] static inline void pack_uv_u16(
        float u0, float v0, float u1, float v1, bool wide8, u16 out[4]
    ) noexcept {
        if (wide8) [[unlikely]] {
            u0 = (u0 + 8.0f) * (1.0f / 16.0f);
            v0 = (v0 + 8.0f) * (1.0f / 16.0f);
            u1 = (u1 + 8.0f) * (1.0f / 16.0f);
            v1 = (v1 + 8.0f) * (1.0f / 16.0f);
        }
#if defined(__wasm_simd128__)
        const v128_t vRaw = wasm_f32x4_make(u0, v0, u1, v1);
        const v128_t vClp = wasm_f32x4_pmax(wasm_f32x4_const_splat(0.0f), wasm_f32x4_pmin(wasm_f32x4_const_splat(1.0f), vRaw));
        const v128_t vf   = wasm_f32x4_add(wasm_f32x4_mul(vClp, wasm_f32x4_splat(65535.0f)), wasm_f32x4_splat(0.5f));
        const v128_t vi   = wasm_u32x4_trunc_sat_f32x4(vf);
        const v128_t v16  = wasm_u16x8_narrow_i32x4(vi, vi);
        wasm_v128_store64_lane(out, v16, 0);
#else
        out[0] = static_cast<u16>(clamp(u0, 0.0f, 1.0f) * 65535.0f + 0.5f);
        out[1] = static_cast<u16>(clamp(v0, 0.0f, 1.0f) * 65535.0f + 0.5f);
        out[2] = static_cast<u16>(clamp(u1, 0.0f, 1.0f) * 65535.0f + 0.5f);
        out[3] = static_cast<u16>(clamp(v1, 0.0f, 1.0f) * 65535.0f + 0.5f);
#endif
    }

    [[nodiscard]] [[gnu::always_inline]] static inline u32 pack_rgba8(float r, float g, float b, float a) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vf = wasm_f32x4_add(
            wasm_f32x4_mul(wasm_f32x4_make(r, g, b, a), wasm_f32x4_splat(255.0f)),
            wasm_f32x4_splat(0.5f));
        const v128_t v0 = wasm_f32x4_pmax(wasm_f32x4_const_splat(0.0f), wasm_f32x4_pmin(wasm_f32x4_splat(255.0f), vf));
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
};
static_assert(law::Packet<Quad> &&
              sizeof(Quad) == 32 && alignof(Quad) == 32 &&
              offsetof(Quad, rect) == 0u &&
              offsetof(Quad, uv) == 8u &&
              offsetof(Quad, pivot) == 16u &&
              offsetof(Quad, rotRad) == 20u &&
              offsetof(Quad, colorPacked) == 24u &&
              offsetof(Quad, packedMeta) == 28u,
              "Quad must be a 32-byte Packet (1/2 L1 cacheline)");

// Single Unified Resolution-Independent [0..1]^2 Vertex Shader ES 3.00 (Biased Q0.15 / Signed Q3.12 + Isotropic Rotation!)
inline constexpr const char* kInstancedQuadVS = R"(#version 300 es
layout(location = 0) in vec4 a_inst_rect;        // [x_n, y_n, w_n, h_n] Biased Q0.15 or Signed Q3.12
layout(location = 1) in vec4 a_inst_uv;          // u0, v0, u1, v1 (HW unorm16)
layout(location = 2) in vec2 a_inst_pivot;       // [pivotX_n, pivotY_n]
layout(location = 3) in float a_inst_rot;        // exact float32 rotation (0 CPU trig, bit-exact GPU isotropic cos/sin!)
layout(location = 4) in uvec2 a_inst_color_meta; // (colorPacked, packedMeta)
uniform vec4 u_vp;                               // (vpW, vpH, 2.0 / vpW, +/-2.0 / vpH)
uniform float u_invMaxZ;                         // 1.98 / float(maxZ + 2), or 0.0 when Early-Z disabled

out vec2 v_uv;
flat out mediump vec4 v_color;
flat out int v_texTier;
flat out int v_texSlice;
flat out int v_mode;

void main() {
    vec2 unitPos = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));

    uint cp   = a_inst_color_meta.x;
    uint meta = a_inst_color_meta.y;
    int mode  = int(meta & 7u);
    v_mode     = mode;
    int tier   = int((meta >> 3u) & 7u);
    v_texTier  = tier;
    v_texSlice = int((meta >> 6u) & 2047u);
    int zRank  = int((meta >> 17u) & 8191u);

)"
#if defined(STOCKCUT_ARCH_MOBILE)
R"(    const float kHalfTex[5] = float[5](0.5 / 256.0, 0.5 / 512.0, 0.5 / 1024.0, 0.5 / 2048.0, 0.0);
)"
#else
R"(    const float kHalfTex[5] = float[5](0.5 / 512.0, 0.5 / 1024.0, 0.5 / 2048.0, 0.5 / 4096.0, 0.0);
)"
#endif
R"(    vec2 rawUv = mix(a_inst_uv.xy, a_inst_uv.zw, unitPos);
    if ((meta & 0x80000000u) != 0u) {
        rawUv = rawUv * 16.0 - 8.0;
    }
    if (tier < 4) {
        float ht = kHalfTex[tier];
        v_uv = clamp(rawUv, vec2(ht), vec2(1.0 - ht));
    } else {
        v_uv = rawUv;
    }

    v_color = vec4(
        float(cp & 0xFFu) * (1.0 / 255.0),
        float((cp >> 8u) & 0xFFu) * (1.0 / 255.0),
        float((cp >> 16u) & 0xFFu) * (1.0 / 255.0),
        float((cp >> 24u) & 0xFFu) * (1.0 / 255.0)
    );

    bool widePos = (meta & 0x40000000u) != 0u;
    vec4 rN = widePos
        ? (a_inst_rect * (1.0 / 4096.0))
        : (a_inst_rect * (1.0 / 32768.0) + vec4(0.5, 0.5, 1.0, 1.0));
    vec2 pivN = widePos
        ? (a_inst_pivot * (1.0 / 4096.0))
        : (a_inst_pivot * (1.0 / 32768.0) + vec2(0.5, 0.5));
    vec2 posN    = rN.xy + unitPos * rN.zw;
    vec2 pivPx   = pivN * u_vp.xy;
    vec2 localPx = (posN - pivN) * u_vp.xy;
    float c = cos(a_inst_rot);
    float s = sin(a_inst_rot);
    vec2 worldPx = vec2(localPx.x * c - localPx.y * s, localPx.x * s + localPx.y * c) + pivPx;
    float yBias = (u_vp.w > 0.0) ? -1.0 : 1.0;
    vec2 clip = vec2(worldPx.x * u_vp.z - 1.0, worldPx.y * u_vp.w + yBias);
    float ndcZ = (u_invMaxZ > 0.0) ? (0.995 - float(zRank + 1) * u_invMaxZ) : 0.0;
    gl_Position = vec4(clip, ndcZ, 1.0);
}
)";

// ============================================================================
// 2. Batch: SINGLE 32B HALF-CACHELINE RING BUFFER (ZERO FALLBACK PATH!)
// ============================================================================
template <u32 MaxQuads = MAX_INSTANCED_QUADS, u32 RingDepth = INSTANCE_RING_DEPTH>
class alignas(64) Batch {
    static_assert(MaxQuads <= 8192u, "zRank 13-bit mask supports up to 8192 quads");
    static_assert((RingDepth & (RingDepth - 1u)) == 0u && RingDepth >= 2u, "RingDepth must be power-of-2 >= 2");
public:
    static constexpr u32 MAX_QUADS   = MaxQuads;
    static constexpr u32 DEPTH       = RingDepth;
    static constexpr u32 MAX_DYN_TEX = 4u;
    static constexpr u32 kChunkShift = (MaxQuads <= 4096u) ? 6u : 7u;
    static_assert((1ULL << kChunkShift) * 64ULL >= static_cast<u64>(MaxQuads),
                  "64-bit chunk mask must cover entire MaxQuads VBO");

    Batch() noexcept {
        for (u32 r = 0u; r < RingDepth; ++r) vboDirtyChunks_[r] = ~0ULL;
    }

    bool init() noexcept {
        vaoRing_.reset();
        vboRing_.reset();
        instanceCount_ = 0u;
        flushesInFrame_ = 0u;
        retainedCount_ = 0u;
        for (u32 r = 0u; r < RingDepth; ++r) vboDirtyChunks_[r] = ~0ULL;
#if defined(__EMSCRIPTEN__)
        if (emscripten_webgl_get_current_context() > 0) {
            glGenVertexArrays(static_cast<GLsizei>(RingDepth), vaoRing_.data());
            glGenBuffers(static_cast<GLsizei>(RingDepth), vboRing_.data());

            constexpr GLsizei stride = static_cast<GLsizei>(sizeof(Quad));
            for (u32 i = 0; i < RingDepth; ++i) {
                glBindVertexArray(vaoRing_[i]);
                glBindBuffer(GL_ARRAY_BUFFER, vboRing_[i]);
                glBufferData(
                    GL_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(MaxQuads * sizeof(Quad)),
                    nullptr,
                    GL_STREAM_DRAW
                );

                // Attrib 0: a_inst_rect (i16[4], offset 0)
                glEnableVertexAttribArray(0);
                glVertexAttribPointer(0, 4, GL_SHORT, GL_FALSE, stride, reinterpret_cast<void*>(0));
                glVertexAttribDivisor(0, 1);

                // Attrib 1: a_inst_uv (u16[4], offset 8, HW normalized [0..1])
                glEnableVertexAttribArray(1);
                glVertexAttribPointer(1, 4, GL_UNSIGNED_SHORT, GL_TRUE, stride, reinterpret_cast<void*>(8));
                glVertexAttribDivisor(1, 1);

                // Attrib 2: a_inst_pivot (i16[2], offset 16)
                glEnableVertexAttribArray(2);
                glVertexAttribPointer(2, 2, GL_SHORT, GL_FALSE, stride, reinterpret_cast<void*>(16));
                glVertexAttribDivisor(2, 1);

                // Attrib 3: a_inst_rot (f32, offset 20)
                glEnableVertexAttribArray(3);
                glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(20));
                glVertexAttribDivisor(3, 1);

                // Attrib 4: a_inst_color_meta (u32[2], offset 24: colorPacked, packedMeta)
                glEnableVertexAttribArray(4);
                glVertexAttribIPointer(4, 2, GL_UNSIGNED_INT, stride, reinterpret_cast<void*>(24));
                glVertexAttribDivisor(4, 1);
            }
            glBindVertexArray(0);
        }
#endif
        return true;
    }

    void begin_frame() noexcept { flushesInFrame_ = 0u; }

    void reset() noexcept { instanceCount_ = 0u; retainedCount_ = 0u; }

    void advance_ring() noexcept {
        vaoRing_.advance();
        vboRing_.advance();
        instanceCount_ = 0u;
    }

    [[nodiscard]] constexpr u32 current_ring_index() const noexcept { return vaoRing_.index(); }
    [[nodiscard]] constexpr u32 next_ring_index() const noexcept { return vaoRing_.next_index(); }
    [[nodiscard]] constexpr u32 prefetch_ring_index() const noexcept { return vaoRing_.offset_index(2); }
    [[nodiscard]] constexpr u32 count() const noexcept { return instanceCount_; }
    [[nodiscard]] GLuint current_vao() const noexcept { return vaoRing_.current(); }
    [[nodiscard]] GLuint current_vbo() const noexcept { return vboRing_.current(); }
    [[nodiscard]] Quad* staging_data() noexcept { return stagingBuffer_.data(); }

    // Unified 100% single-path normalized [0..1]^2 packer (0 overflow fallback; returns false ONLY if batch is full!)
    inline bool push_quad(
        float x, float y, float w, float h,
        float pivotX, float pivotY, float rotRad,
        float r, float g, float b, float a,
        u32 texTier, u32 texSlice, u32 mode, u32 bgPacked,
        float uv0, float v0, float uv1, float v1,
        u32 zRank = 0u,
        float invW = 1.0f, float invH = 1.0f
    ) noexcept {
        (void)bgPacked;
        if (instanceCount_ >= MaxQuads) [[unlikely]] return false;
        retainedCount_ = 0u;
        float xn  = x * invW;
        float yn  = y * invH;
        float wn  = w * invW;
        float hn  = h * invH;
        float pxn = pivotX * invW;
        float pyn = pivotY * invH;
        // Axis-aligned deep zoom (>8x): CPU frustum clip back to [0..1] + linear UV interp -> Mode 0 (0.0586 px @ 1080p!)
        if (rotRad == 0.0f && wn > 1e-6f && hn > 1e-6f &&
            ((__builtin_fabsf(xn) > 7.99f) | (__builtin_fabsf(yn) > 7.99f) |
             (wn > 7.99f) | (hn > 7.99f))) [[unlikely]] {
            const float x1 = xn + wn;
            const float y1 = yn + hn;
            const float cx0 = max(0.0f, xn), cy0 = max(0.0f, yn);
            const float cx1 = min(1.0f, x1), cy1 = min(1.0f, y1);
            if (cx1 <= cx0 || cy1 <= cy0) return true;
            const float tx0 = (cx0 - xn) / wn, tx1 = (cx1 - xn) / wn;
            const float ty0 = (cy0 - yn) / hn, ty1 = (cy1 - yn) / hn;
            const float du = uv1 - uv0, dv = v1 - v0;
            uv1 = uv0 + du * tx1; uv0 = uv0 + du * tx0;
            v1  = v0  + dv * ty1; v0  = v0  + dv * ty0;
            xn = cx0; yn = cy0; wn = cx1 - cx0; hn = cy1 - cy0;
            pxn = xn + wn * 0.5f; pyn = yn + hn * 0.5f;
        }
        const bool widePos = Quad::needs_wide_norm(xn, yn, wn, hn, pxn, pyn);
        const bool wideUv  = Quad::needs_uv_wide(uv0, v0, uv1, v1);
        Quad& inst = stagingBuffer_[instanceCount_++];
        Quad::pack_rect_norm(xn, yn, wn, hn, widePos, inst.rect);
        Quad::pack_uv_u16(uv0, v0, uv1, v1, wideUv, inst.uv);
        Quad::pack_pivot_norm(pxn, pyn, widePos, inst.pivot);
        inst.rotRad      = rotRad;
        inst.colorPacked = Quad::pack_rgba8(r, g, b, a);
        inst.packedMeta  = Quad::pack_meta(mode, texTier, texSlice, zRank, widePos, wideUv);
        return true;
    }

    // Zero-shuffle SIMD128 fast path for aligned SoA Vec4f planes into normalized [0..1]^2 with unit UV (0,0,1,1)
    [[gnu::always_inline]] inline bool push_quad_unit_flip_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
        float invW, float invH,
        u32 texTier, u32 texSlice, u32 mode, u32 zRank = 0u
    ) noexcept {
        if (instanceCount_ >= MaxQuads) [[unlikely]] return false;
        // Axis-aligned deep zoom (>8x): delegate to frustum-clipped push_quad so Q3.12 i16 NEVER saturates!
        if (xf.z == 0.0f && r4.z > 0.0f && r4.w > 0.0f &&
            ((__builtin_fabsf(r4.x * invW) > 7.99f) | (__builtin_fabsf(r4.y * invH) > 7.99f) |
             (r4.z * invW > 7.99f) | (r4.w * invH > 7.99f))) [[unlikely]] {
            return push_quad(r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, 0.0f,
                             c4.x, c4.y, c4.z, c4.w, texTier, texSlice, mode, 0u,
                             0.0f, 0.0f, 1.0f, 1.0f, zRank, invW, invH);
        }
        retainedCount_ = 0u;
        Quad& inst = stagingBuffer_[instanceCount_++];
        inst.pack_unit_flip_v4(r4, xf, c4, invW, invH, Quad::pack_meta(mode, texTier, texSlice, zRank));
        return true;
    }

    // --- Pure Opaque Retained GPU Ring API (0 QuadStream / Renderer coupling!) ---
    [[nodiscard]] [[gnu::always_inline]] inline bool is_retained(u64 sigLo, u64 sigHi) const noexcept {
        return retainedCount_ != 0u && retainedSigLo_ == sigLo && retainedSigHi_ == sigHi;
    }
    [[nodiscard]] [[gnu::always_inline]] inline u32 dyn_tex_count() const noexcept { return dynTexCount_; }
    [[nodiscard]] [[gnu::always_inline]] inline GLuint dyn_tex(u32 i) const noexcept { return dynTex_[i]; }

    inline void retain(u64 sigLo, u64 sigHi, u32 quadCount, const GLuint* dynTex, u32 dynCnt) noexcept {
        retainedSigLo_ = sigLo;
        retainedSigHi_ = sigHi;
        retainedCount_ = quadCount;
        dynTexCount_   = dynCnt;
        for (u32 i = 0u; i < dynCnt; ++i) dynTex_[i] = dynTex[i];
        #pragma clang loop unroll(full)
        for (u32 r = 0u; r < RingDepth; ++r) vboDirtyChunks_[r] = ~0ULL;
    }

    inline void clear_retained() noexcept { retainedCount_ = 0u; }

    [[gnu::always_inline]] inline void mark_dirty_chunks(u64 chunkMask) noexcept {
        if (chunkMask != 0ULL) {
            #pragma clang loop unroll(full)
            for (u32 r = 0u; r < RingDepth; ++r) vboDirtyChunks_[r] |= chunkMask;
        }
    }

    // True O(dirtyChunks) Coalesced Bitboard-Run GPU VBO Upload (handles scattered 2-ended motion + 0-byte static Stage FX!)
    u32 flush_retained() noexcept {
        const u32 drawn = retainedCount_;
        if (drawn == 0u) return 0u;
#if defined(__EMSCRIPTEN__)
        const u32 cur = vboRing_.index();
        const GLuint vbo = vboRing_.current();
        const GLuint vao = vaoRing_.current();
        if (vao != 0 && vbo != 0) {
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            if (flushesInFrame_ >= (RingDepth >> 1u)) [[unlikely]] {
                glBufferData(
                    GL_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(MaxQuads * sizeof(Quad)),
                    nullptr,
                    GL_STREAM_DRAW
                );
                vboDirtyChunks_[cur] = ~0ULL;
            }
            u64 dirty = vboDirtyChunks_[cur];
            if (dirty == ~0ULL) [[unlikely]] {
                glBufferSubData(
                    GL_ARRAY_BUFFER,
                    0,
                    static_cast<GLsizeiptr>(drawn * sizeof(Quad)),
                    stagingBuffer_.data()
                );
            } else {
                while (dirty != 0ULL) {
                    const u32 c0 = static_cast<u32>(__builtin_ctzll(dirty));
                    const u64 shifted = dirty >> c0;
                    const u32 run = (~shifted != 0ULL) ? static_cast<u32>(__builtin_ctzll(~shifted)) : (64u - c0);
                    dirty &= (c0 + run < 64u) ? ~(((1ULL << run) - 1ULL) << c0) : ~(~0ULL << c0);
                    const u32 q0 = c0 << kChunkShift;
                    if (q0 < drawn) {
                        u32 q1 = (c0 + run) << kChunkShift;
                        if (q1 > drawn) q1 = drawn;
                        glBufferSubData(
                            GL_ARRAY_BUFFER,
                            static_cast<GLintptr>(q0 * sizeof(Quad)),
                            static_cast<GLsizeiptr>((q1 - q0) * sizeof(Quad)),
                            stagingBuffer_.data() + q0
                        );
                    }
                }
            }
            vboDirtyChunks_[cur] = 0ULL;
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(drawn));
            ++flushesInFrame_;
        }
#endif
        vaoRing_.advance();
        vboRing_.advance();
        instanceCount_ = 0u;
        return drawn;
    }

    // Flush compact 32B batch xuống GPU bằng glDrawArraysInstanced
    u32 flush() noexcept {
        const u32 drawn = instanceCount_;
        instanceCount_ = 0u;
        if (drawn == 0u) return 0u;
#if defined(__EMSCRIPTEN__)
        const u32 cur = vboRing_.index();
        const GLuint vbo = vboRing_.current();
        const GLuint vao = vaoRing_.current();
        if (vao != 0 && vbo != 0) {
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            if (flushesInFrame_ >= (RingDepth >> 1u)) [[unlikely]] {
                glBufferData(
                    GL_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(MaxQuads * sizeof(Quad)),
                    nullptr,
                    GL_STREAM_DRAW
                );
            }
            glBufferSubData(
                GL_ARRAY_BUFFER,
                0,
                static_cast<GLsizeiptr>(drawn * sizeof(Quad)),
                stagingBuffer_.data()
            );
            vboDirtyChunks_[cur] = (retainedCount_ == drawn) ? 0ULL : ~0ULL;
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(drawn));
            ++flushesInFrame_;
        }
#endif
        vaoRing_.advance();
        vboRing_.advance();
        return drawn;
    }

    void destroy() noexcept {
#if defined(__EMSCRIPTEN__)
        for (u32 i = 0; i < RingDepth; ++i) {
            if (vaoRing_[i] != 0) { glDeleteVertexArrays(1, &vaoRing_[i]); vaoRing_[i] = 0; }
            if (vboRing_[i] != 0) { glDeleteBuffers(1, &vboRing_[i]);      vboRing_[i] = 0; }
        }
#endif
        instanceCount_ = 0u;
        flushesInFrame_ = 0u;
        retainedCount_ = 0u;
        for (u32 r = 0u; r < RingDepth; ++r) vboDirtyChunks_[r] = ~0ULL;
        vaoRing_.reset();
        vboRing_.reset();
    }

    [[nodiscard]] const Quad* data() const noexcept { return stagingBuffer_.data(); }

    template <typename MarkContainer, typename QuadConverter>
    u32 emit_from_mark_container(const MarkContainer& container, QuadConverter&& converter) noexcept {
        u32 pushedCount = 0;
        container.for_each_active([&](const auto& item, u32 slot) {
            if (instanceCount_ >= MaxQuads) return;
            if (converter(item, slot, *this)) ++pushedCount;
        });
        return pushedCount;
    }

private:
    alignas(64) MultiArray<Quad, MaxQuads> stagingBuffer_; // 128 KB
    alignas(64) MultiArray<u64, RingDepth> vboDirtyChunks_{}; // 64B = 1 L1 cacheline (64 chunks/VBO!)
    Ring<GLuint, RingDepth> vaoRing_{};
    Ring<GLuint, RingDepth> vboRing_{};
    MultiArray<GLuint, MAX_DYN_TEX> dynTex_{};
    u64 retainedSigLo_ = 0ULL;
    u64 retainedSigHi_ = 0ULL;
    u32 retainedCount_ = 0u;
    u32 dynTexCount_   = 0u;
    u32 instanceCount_ = 0u;
    u32 flushesInFrame_ = 0u;
};

} // namespace render
} // namespace stockcut
