// ============================================================================
// native/render/instancing.h
// TRU COT 4: HARDWARE INSTANCED QUAD RENDERING (32B HALF-CACHELINE + ZERO-SFU)
// ----------------------------------------------------------------------------
// Kien truc do hoa AAA (Stockfish Data-Structure-Centric / id Tech 7):
// 1. Programmable Vertex Pulling (gl_VertexID): 0 static vertex buffer fetch.
// 2. 32-byte Half-Cacheline QuadInstance (2 quads per L1 cacheline!):
//    - i16[4] rect (1/4 px fixed-point, covers [-8192, +8191.75] px = 8K UHD!)
//    - u16[4] uv   (HW normalized [0..65535], exact float32 kHalfTex inset in VS!)
//    - i16[2] pivot (1/4 px) + exact float32 rotRad (0 CPU trig, bit-exact GPU!)
//    - u32 colorPacked: RGBA8 (or mode==2: 15-bit hole + 1-bit circle + 8-bit alpha)
//    - u32 packedMeta:  mode[0..2] | tier[3..5] | slice[6..16] | zRank[17..31]
// 3. Automatic Float32 Fallback (QuadInstanceF32) if any quad exceeds +-8190 px
//    or UVs fall outside [0, 1] — 0B VRAM allocated unless triggered!
// 4. Quad-Buffered Instance Ring (RingDepth = 4): 0 pipeline stalls.
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"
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
constexpr float QUAD_COMPACT_MAX_COORD = 8190.0f;

// ============================================================================
// 1. QuadInstance (32 bytes = DUNG 1/2 L1 CACHELINE / 4 VERTEX ATTRIBUTES)
//    packedMeta (full 32-bit uint via glVertexAttribIPointer — 0 float loss):
//      [0..2]   mode     (0=Color, 1=Tex, 2=MaskedTex, 3=Text, 4=Video)
//      [3..5]   texTier  (0..3 = GL_TEXTURE_2D_ARRAY tier, 4 = dynamic sampler2D)
//      [6..16]  texSlice (0..2047 array slice, or 0..3 dynTex slot)
//      [17..31] zRank    (0..32767 Early-Z rank)
// ============================================================================
struct alignas(32) QuadInstance {
    i16   rect[4];      // Offset 0..7:   [x_q4, y_q4, w_q4, h_q4] (1/4 px, [-8192, +8191.75] px = 8K UHD)
    u16   uv[4];        // Offset 8..15:  [u0, v0, u1, v1] (unorm16 [0..65535])
    i16   pivot[2];     // Offset 16..19: [pivotX_q4, pivotY_q4] (1/4 px)
    float rotRad;       // Offset 20..23: exact IEEE-754 float32 rotation (0 CPU trig, bit-exact GPU cos/sin!)
    u32   colorPacked;  // Offset 24..27: RGBA8 (or mode==2: hole15 | circle1<<15 | alpha8<<24)
    u32   packedMeta;   // Offset 28..31: exact 32-bit bit-packed metadata

    static constexpr u32 pack_meta(u32 mode, u32 texTier, u32 texSlice, u32 zRank) noexcept {
        return (mode & 7u) |
               ((texTier & 7u) << 3u) |
               ((texSlice & 2047u) << 6u) |
               ((zRank & 32767u) << 17u);
    }

    [[nodiscard]] [[gnu::always_inline]] static inline bool fits_compact(
        float x, float y, float w, float h,
        float pivotX, float pivotY,
        float uv0, float v0, float uv1, float v1
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vMax  = wasm_f32x4_splat(QUAD_COMPACT_MAX_COORD);
        const v128_t vRect = wasm_f32x4_make(x, y, w, h);
        const v128_t vPiv  = wasm_f32x4_make(pivotX, pivotY, 0.0f, 0.0f);
        const v128_t vUv   = wasm_f32x4_make(uv0, v0, uv1, v1);
        const v128_t ok0   = wasm_v128_and(
            wasm_f32x4_le(wasm_f32x4_abs(vRect), vMax),
            wasm_f32x4_le(wasm_f32x4_abs(vPiv), vMax));
        const v128_t okUv  = wasm_v128_and(
            wasm_f32x4_ge(vUv, wasm_f32x4_const_splat(0.0f)),
            wasm_f32x4_le(vUv, wasm_f32x4_const_splat(1.0f)));
        return wasm_i32x4_all_true(wasm_v128_and(ok0, okUv));
#else
        return (__builtin_fabsf(x) <= QUAD_COMPACT_MAX_COORD) &
               (__builtin_fabsf(y) <= QUAD_COMPACT_MAX_COORD) &
               (__builtin_fabsf(w) <= QUAD_COMPACT_MAX_COORD) &
               (__builtin_fabsf(h) <= QUAD_COMPACT_MAX_COORD) &
               (__builtin_fabsf(pivotX) <= QUAD_COMPACT_MAX_COORD) &
               (__builtin_fabsf(pivotY) <= QUAD_COMPACT_MAX_COORD) &
               (uv0 >= 0.0f) & (uv0 <= 1.0f) & (v0 >= 0.0f) & (v0 <= 1.0f) &
               (uv1 >= 0.0f) & (uv1 <= 1.0f) & (v1 >= 0.0f) & (v1 <= 1.0f);
#endif
    }

    // Zero-shuffle SIMD128 packer straight from aligned SoA Vec4f planes (r4, xf, c4) with unit Y-flip UV (0,1,1,0)!
    [[nodiscard]] [[gnu::always_inline]] inline bool try_pack_unit_flip_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
        u32 metaPacked
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vRect = wasm_v128_load(&r4);
        const v128_t vXf   = wasm_v128_load(&xf);
        const v128_t vPiv  = wasm_i32x4_shuffle(vXf, wasm_f32x4_const_splat(0.0f), 0, 1, 4, 5);
        const v128_t vMax  = wasm_f32x4_splat(QUAD_COMPACT_MAX_COORD);
        const v128_t ok    = wasm_v128_and(
            wasm_f32x4_le(wasm_f32x4_abs(vRect), vMax),
            wasm_f32x4_le(wasm_f32x4_abs(vPiv), vMax));
        if (!wasm_i32x4_all_true(ok)) [[unlikely]] return false;

        const v128_t vS4    = wasm_f32x4_splat(4.0f);
        const v128_t viRect = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(vRect, vS4)));
        const v128_t viPiv  = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(vPiv, vS4)));
        const v128_t v16    = wasm_i16x8_narrow_i32x4(viRect, viPiv);
        wasm_v128_store64_lane(rect, v16, 0);
        wasm_v128_store32_lane(pivot, v16, 2);
        // Unit Y-flip UV (u0=0, v0=65535, u1=65535, v1=0) = 1 single 64-bit immediate store!
        constexpr u64 kUnitFlipUv64 = 0x0000FFFFFFFF0000ULL;
        std::memcpy(uv, &kUnitFlipUv64, sizeof(kUnitFlipUv64));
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
        packedMeta = metaPacked;
        return true;
#else
        if (!fits_compact(r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, 0.0f, 1.0f, 1.0f, 0.0f)) [[unlikely]] return false;
        pack_rect_q4_unchecked(r4.x, r4.y, r4.z, r4.w, rect);
        uv[0] = 0u; uv[1] = 65535u; uv[2] = 65535u; uv[3] = 0u;
        pivot[0] = pack_q4_unchecked(xf.x);
        pivot[1] = pack_q4_unchecked(xf.y);
        rotRad = xf.z;
        colorPacked = pack_rgba8(c4.x, c4.y, c4.z, c4.w);
        packedMeta = metaPacked;
        return true;
#endif
    }

    // Precondition: caller verified fits_compact() -> zero clamp branches!
    [[nodiscard]] [[gnu::always_inline]] static inline i16 pack_q4_unchecked(float px) noexcept {
        return static_cast<i16>(fast_roundf_hw(px * 4.0f));
    }

    [[gnu::always_inline]] static inline void pack_rect_q4_unchecked(
        float x, float y, float w, float h, i16 out[4]
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vf = wasm_f32x4_mul(wasm_f32x4_make(x, y, w, h), wasm_f32x4_splat(4.0f));
        const v128_t vi = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(vf));
        const v128_t v16 = wasm_i16x8_narrow_i32x4(vi, vi);
        wasm_v128_store64_lane(out, v16, 0);
#else
        out[0] = pack_q4_unchecked(x);
        out[1] = pack_q4_unchecked(y);
        out[2] = pack_q4_unchecked(w);
        out[3] = pack_q4_unchecked(h);
#endif
    }

    [[gnu::always_inline]] static inline void pack_uv_u16_unchecked(
        float u0, float v0, float u1, float v1, u16 out[4]
    ) noexcept {
#if defined(__wasm_simd128__)
        const v128_t vf = wasm_f32x4_add(
            wasm_f32x4_mul(wasm_f32x4_make(u0, v0, u1, v1), wasm_f32x4_splat(65535.0f)),
            wasm_f32x4_splat(0.5f));
        const v128_t vi = wasm_u32x4_trunc_sat_f32x4(vf);
        const v128_t v16 = wasm_u16x8_narrow_i32x4(vi, vi);
        wasm_v128_store64_lane(out, v16, 0);
#else
        out[0] = static_cast<u16>(u0 * 65535.0f + 0.5f);
        out[1] = static_cast<u16>(v0 * 65535.0f + 0.5f);
        out[2] = static_cast<u16>(u1 * 65535.0f + 0.5f);
        out[3] = static_cast<u16>(v1 * 65535.0f + 0.5f);
#endif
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
};
static_assert(sizeof(QuadInstance) == 32 && alignof(QuadInstance) == 32 &&
              offsetof(QuadInstance, rect) == 0u &&
              offsetof(QuadInstance, uv) == 8u &&
              offsetof(QuadInstance, pivot) == 16u &&
              offsetof(QuadInstance, rotRad) == 20u &&
              offsetof(QuadInstance, colorPacked) == 24u &&
              offsetof(QuadInstance, packedMeta) == 28u,
              "QuadInstance must be exactly 32 bytes (1/2 L1 cacheline)");

// Full-precision Float32 fallback descriptor (64B, lazily used ONLY if coords exceed +-8190 px or UV outside [0,1])
struct alignas(64) QuadInstanceF32 {
    float rect[4];      // Offset 0:  [x, y, width, height]
    float uv[4];        // Offset 16: [u0, v0, u1, v1]
    float style[3];     // Offset 32: [rotRad, pivotX, pivotY]
    u32   packedMeta;   // Offset 44: exact 32-bit bit-packed metadata
    float color[4];     // Offset 48: [r, g, b, a]
};
static_assert(sizeof(QuadInstanceF32) == 64 && alignof(QuadInstanceF32) == 64,
              "QuadInstanceF32 must be exactly 64 bytes");

// Vertex Shader ES 3.00: 32B Half-Cacheline Programmable Vertex Pulling + exact float32 rotRad!
inline constexpr const char* kInstancedQuadVS = R"(#version 300 es
layout(location = 0) in vec4 a_inst_rect;        // x_q4, y_q4, w_q4, h_q4 (1/4 px)
layout(location = 1) in vec4 a_inst_uv;          // u0, v0, u1, v1 (HW unorm16)
layout(location = 2) in vec2 a_inst_pivot;       // pivotX_q4, pivotY_q4 (1/4 px)
layout(location = 3) in float a_inst_rot;        // exact float32 rotation (0 CPU trig, bit-exact cos/sin!)
layout(location = 4) in uvec2 a_inst_color_meta; // (colorPacked, packedMeta)
uniform vec2 u_invRes;                           // (2.0 / W, -2.0 / H)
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
    int zRank  = int(meta >> 17u);

    const float kHalfTex[5] = float[5](0.5 / 512.0, 0.5 / 1024.0, 0.5 / 2048.0, 0.5 / 4096.0, 0.0);
    vec2 rawUv = mix(a_inst_uv.xy, a_inst_uv.zw, unitPos);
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

    vec2 pivot = a_inst_pivot * 0.25;
    vec2 localPos = (a_inst_rect.xy + unitPos * a_inst_rect.zw) * 0.25 - pivot;
    float c = cos(a_inst_rot);
    float s = sin(a_inst_rot);
    vec2 worldPos = vec2(localPos.x * c - localPos.y * s, localPos.x * s + localPos.y * c) + pivot;
    vec2 clip = worldPos * u_invRes + vec2(-1.0, 1.0);
    float ndcZ = (u_invMaxZ > 0.0) ? (0.995 - float(zRank + 1) * u_invMaxZ) : 0.0;
    gl_Position = vec4(clip, ndcZ, 1.0);
}
)";

// Float32 overflow fallback Vertex Shader (identical varyings -> shares exact same kBatchFS / kBatchOpaqueFS!)
inline constexpr const char* kInstancedQuadF32VS = R"(#version 300 es
layout(location = 0) in vec4 a_inst_rect;
layout(location = 1) in vec4 a_inst_uv;
layout(location = 2) in vec3 a_inst_style;
layout(location = 3) in vec4 a_inst_color;
layout(location = 4) in uint a_inst_meta;
uniform vec2 u_invRes;
uniform float u_invMaxZ;

out vec2 v_uv;
flat out mediump vec4 v_color;
flat out int v_texTier;
flat out int v_texSlice;
flat out int v_mode;

void main() {
    vec2 unitPos = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    v_color = a_inst_color;
    v_mode     = int(a_inst_meta & 7u);
    int tier   = int((a_inst_meta >> 3u) & 7u);
    v_texTier  = tier;
    v_texSlice = int((a_inst_meta >> 6u) & 2047u);
    int zRank  = int(a_inst_meta >> 17u);
    const float kHalfTex[5] = float[5](0.5 / 512.0, 0.5 / 1024.0, 0.5 / 2048.0, 0.5 / 4096.0, 0.0);
    vec2 rawUv = mix(a_inst_uv.xy, a_inst_uv.zw, unitPos);
    if (tier < 4) {
        float ht = kHalfTex[tier];
        v_uv = clamp(rawUv, vec2(ht), vec2(1.0 - ht));
    } else {
        v_uv = rawUv;
    }
    vec2 localPos = (a_inst_rect.xy + unitPos * a_inst_rect.zw) - a_inst_style.yz;
    float rot = a_inst_style.x;
    float c = cos(rot);
    float s = sin(rot);
    vec2 worldPos = vec2(localPos.x * c - localPos.y * s, localPos.x * s + localPos.y * c) + a_inst_style.yz;
    vec2 clip = worldPos * u_invRes + vec2(-1.0, 1.0);
    float ndcZ = (u_invMaxZ > 0.0) ? (0.995 - float(zRank + 1) * u_invMaxZ) : 0.0;
    gl_Position = vec4(clip, ndcZ, 1.0);
}
)";

// ============================================================================
// 2. QuadBatch: 32B HALF-CACHELINE RING BUFFER + LAZY F32 OVERFLOW FALLBACK
// ============================================================================
template <u32 MaxQuads = MAX_INSTANCED_QUADS, u32 RingDepth = INSTANCE_RING_DEPTH>
class alignas(64) QuadBatch {
public:
    static constexpr u32 MAX_QUADS = MaxQuads;
    static constexpr u32 DEPTH = RingDepth;

    QuadBatch() noexcept = default;

    bool init() noexcept {
        vaoRing_.reset();
        vboRing_.reset();
        fallbackVao_ = 0u;
        fallbackVbo_ = 0u;
        instanceCount_ = 0u;
#if defined(__EMSCRIPTEN__)
        if (emscripten_webgl_get_current_context() > 0) {
            glGenVertexArrays(static_cast<GLsizei>(RingDepth), vaoRing_.data());
            glGenBuffers(static_cast<GLsizei>(RingDepth), vboRing_.data());

            constexpr GLsizei stride = static_cast<GLsizei>(sizeof(QuadInstance));
            for (u32 i = 0; i < RingDepth; ++i) {
                glBindVertexArray(vaoRing_[i]);
                glBindBuffer(GL_ARRAY_BUFFER, vboRing_[i]);
                glBufferData(
                    GL_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(MaxQuads * sizeof(QuadInstance)),
                    nullptr,
                    GL_STREAM_DRAW
                );

                // Attrib 0: a_inst_rect (i16[4], offset 0, 1/4 px)
                glEnableVertexAttribArray(0);
                glVertexAttribPointer(0, 4, GL_SHORT, GL_FALSE, stride, reinterpret_cast<void*>(0));
                glVertexAttribDivisor(0, 1);

                // Attrib 1: a_inst_uv (u16[4], offset 8, HW normalized [0..1])
                glEnableVertexAttribArray(1);
                glVertexAttribPointer(1, 4, GL_UNSIGNED_SHORT, GL_TRUE, stride, reinterpret_cast<void*>(8));
                glVertexAttribDivisor(1, 1);

                // Attrib 2: a_inst_pivot (i16[2], offset 16, 1/4 px)
                glEnableVertexAttribArray(2);
                glVertexAttribPointer(2, 2, GL_SHORT, GL_FALSE, stride, reinterpret_cast<void*>(16));
                glVertexAttribDivisor(2, 1);

                // Attrib 3: a_inst_rot (f32, offset 20, exact float32 rotation)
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

    void reset() noexcept {
        instanceCount_ = 0u;
    }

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

    // Returns true if packed into compact 32B ring; returns false if full or exceeds +-8190 px / [0,1] UV!
    inline bool push_quad(
        float x, float y, float w, float h,
        float pivotX, float pivotY, float rotRad,
        float r, float g, float b, float a,
        u32 texTier, u32 texSlice, u32 mode, u32 bgPacked,
        float uv0, float v0, float uv1, float v1,
        u32 zRank = 0u
    ) noexcept {
        (void)bgPacked;
        if (instanceCount_ >= MaxQuads) {
            return false;
        }
        if (!QuadInstance::fits_compact(x, y, w, h, pivotX, pivotY, uv0, v0, uv1, v1)) [[unlikely]] {
            return false;
        }
        QuadInstance& inst = stagingBuffer_[instanceCount_++];
        QuadInstance::pack_rect_q4_unchecked(x, y, w, h, inst.rect);
        QuadInstance::pack_uv_u16_unchecked(uv0, v0, uv1, v1, inst.uv);
        inst.pivot[0] = QuadInstance::pack_q4_unchecked(pivotX);
        inst.pivot[1] = QuadInstance::pack_q4_unchecked(pivotY);
        inst.rotRad   = rotRad;
        inst.colorPacked = QuadInstance::pack_rgba8(r, g, b, a);
        inst.packedMeta = QuadInstance::pack_meta(mode, texTier, texSlice, zRank);
        return true;
    }

    // Zero-shuffle SIMD128 fast path for aligned SoA Vec4f planes with unit Y-flip UV (0,1,1,0)!
    [[gnu::always_inline]] inline bool push_quad_unit_flip_v4(
        const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
        u32 texTier, u32 texSlice, u32 mode, u32 zRank = 0u
    ) noexcept {
        if (instanceCount_ >= MaxQuads) [[unlikely]] {
            return false;
        }
        QuadInstance& inst = stagingBuffer_[instanceCount_];
        if (!inst.try_pack_unit_flip_v4(
                r4, xf, c4, QuadInstance::pack_meta(mode, texTier, texSlice, zRank))) [[unlikely]] {
            return false;
        }
        ++instanceCount_;
        return true;
    }

    // Lazy single-quad Float32 fallback (allocated ONLY on first quad exceeding +-8190 px or UV outside [0,1])
    inline void draw_single_f32_fallback(const QuadInstanceF32& q) noexcept {
#if defined(__EMSCRIPTEN__)
        if (fallbackVao_ == 0u) [[unlikely]] {
            glGenVertexArrays(1, &fallbackVao_);
            glGenBuffers(1, &fallbackVbo_);
            glBindVertexArray(fallbackVao_);
            glBindBuffer(GL_ARRAY_BUFFER, fallbackVbo_);
            glBufferData(GL_ARRAY_BUFFER, sizeof(QuadInstanceF32), nullptr, GL_STREAM_DRAW);
            constexpr GLsizei stride = static_cast<GLsizei>(sizeof(QuadInstanceF32));
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(0));
            glVertexAttribDivisor(0, 1);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(16));
            glVertexAttribDivisor(1, 1);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(32));
            glVertexAttribDivisor(2, 1);
            glEnableVertexAttribArray(3);
            glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(48));
            glVertexAttribDivisor(3, 1);
            glEnableVertexAttribArray(4);
            glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, stride, reinterpret_cast<void*>(44));
            glVertexAttribDivisor(4, 1);
            glBindVertexArray(0);
        }
        glBindVertexArray(fallbackVao_);
        glBindBuffer(GL_ARRAY_BUFFER, fallbackVbo_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(QuadInstanceF32), &q);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 1);
#else
        (void)q;
#endif
    }

    // Flush compact 32B batch xuống GPU bằng glDrawArraysInstanced (50% less PCIe/RAM upload!)
    u32 flush() noexcept {
        if (instanceCount_ == 0u) {
            return 0u;
        }
        const u32 drawn = instanceCount_;
#if defined(__EMSCRIPTEN__)
        const GLuint vbo = vboRing_.current();
        const GLuint vao = vaoRing_.current();
        if (vao != 0 && vbo != 0) {
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            // WebGL2 / ANGLE D3D11 Buffer Orphaning (D3D11_MAP_WRITE_DISCARD -> 0 driver stall on ring wrap!)
            glBufferData(
                GL_ARRAY_BUFFER,
                static_cast<GLsizeiptr>(MaxQuads * sizeof(QuadInstance)),
                nullptr,
                GL_STREAM_DRAW
            );
            glBufferSubData(
                GL_ARRAY_BUFFER,
                0,
                static_cast<GLsizeiptr>(drawn * sizeof(QuadInstance)),
                stagingBuffer_.data()
            );
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(drawn));
        }
#endif
        vaoRing_.advance();
        vboRing_.advance();
        instanceCount_ = 0u;
        return drawn;
    }

    u32 flush_dirty_ranges(u32 totalActiveQuads, const spatial::RangePacker<32>& packer) noexcept {
        if (totalActiveQuads == 0u) return 0u;
#if defined(__EMSCRIPTEN__)
        const GLuint vbo = vboRing_.current();
        const GLuint vao = vaoRing_.current();
        if (vao != 0u && vbo != 0u) {
            glBindVertexArray(vao);
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            for (u32 i = 0u; i < packer.rangeCount; ++i) {
                const auto& r = packer.ranges[i];
                glBufferSubData(
                    GL_ARRAY_BUFFER,
                    static_cast<GLintptr>(r.slotStart * sizeof(QuadInstance)),
                    static_cast<GLsizeiptr>(r.slotCount * sizeof(QuadInstance)),
                    stagingBuffer_.data() + r.slotStart
                );
            }
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(totalActiveQuads));
        }
#else
        (void)packer;
#endif
        return totalActiveQuads;
    }

    void destroy() noexcept {
#if defined(__EMSCRIPTEN__)
        for (u32 i = 0; i < RingDepth; ++i) {
            if (vaoRing_[i] != 0) {
                glDeleteVertexArrays(1, &vaoRing_[i]);
                vaoRing_[i] = 0;
            }
            if (vboRing_[i] != 0) {
                glDeleteBuffers(1, &vboRing_[i]);
                vboRing_[i] = 0;
            }
        }
        if (fallbackVao_ != 0u) { glDeleteVertexArrays(1, &fallbackVao_); fallbackVao_ = 0u; }
        if (fallbackVbo_ != 0u) { glDeleteBuffers(1, &fallbackVbo_);      fallbackVbo_ = 0u; }
#endif
        instanceCount_ = 0u;
        vaoRing_.reset();
        vboRing_.reset();
    }

    [[nodiscard]] const QuadInstance* data() const noexcept {
        return stagingBuffer_.data();
    }

    template <typename MarkContainer, typename QuadConverter>
    u32 emit_from_mark_container(const MarkContainer& container, QuadConverter&& converter) noexcept {
        u32 pushedCount = 0;
        container.for_each_active([&](const auto& item, u32 slot) {
            if (instanceCount_ >= MaxQuads) return;
            if (converter(item, slot, *this)) {
                ++pushedCount;
            }
        });
        return pushedCount;
    }

private:
    alignas(64) MultiArray<QuadInstance, MaxQuads> stagingBuffer_; // 128 KB (halved from 256 KB!)
    Ring<GLuint, RingDepth> vaoRing_{};
    Ring<GLuint, RingDepth> vboRing_{};
    GLuint fallbackVao_ = 0u;
    GLuint fallbackVbo_ = 0u;
    u32 instanceCount_ = 0u;
};

extern QuadBatch<MAX_INSTANCED_QUADS> g_gpuInstancedBatch;

} // namespace render
} // namespace stockcut
