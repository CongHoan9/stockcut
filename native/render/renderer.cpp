// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Nghẽn trần khung hình do đồng bộ màn hình View (VSync 60Hz View Throttle):
//    - Đo FPS tại vòng lặp requestAnimationFrame của JavaScript khiến FPS bị khóa cứng ở 60 FPS
//      (hoặc tần số màn hình), che giấu hoàn toàn tốc độ xử lý thực sự của C++ Core Engine
//      (vốn đạt hàng trăm đến hàng nghìn FPS khi chỉ tốn 0.5 - 1.5ms per frame).
// 2. Hiện tượng phân tầng màu (Banding) và sai lệch sắc độ của Bloom/Glow:
//    - Thuật toán Bloom cũ chuyển đổi sRGB -> Linear 2 lần (Double-Linearization),
//      nén màu vào số nguyên 24-bit gây mất mát dải động cao (HDR Dynamic Range Crushing),
//      thiếu cosine direction similarity dẫn tới việc vùng sáng cần giữ lại bị khử nhầm.
// 3. Phân mảnh Draw Call và nghẽn băng thông GPU:
//    - Từng quad vẽ rời rạc gây GPU state thrashing.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Tách biệt hoàn toàn View và Render Core Telemetry:
//    - C++ Render Engine tự đo đạc thời gian render thực tế (renderMs) thông qua
//      emscripten_get_now() độ phân giải microsecond ngay trong execute_frame().
//    - Tính toán Uncapped Throughput FPS = 1000.0 / avg(renderMs) đẩy vào Telemetry,
//      giúp Dashboard hiển thị chính xác năng lực thực sự của lõi C++ mà không phụ thuộc View.
// 2. Tái cấu trúc Bloom HDR 13-Tap Karis & Dual-Filter Mip Pyramid:
//    - Áp dụng mã hóa căn bậc hai ENC(x)/DEC(x) trên buffer trung gian để bảo toàn dải sáng 0..4.
//    - Khử răng cưa chập chờn bằng 13-tap Karis average + 13-tap Jimenez downsample.
//    - Ghép dồn Gaussian đa tầng tent 9-tap chuẩn hóa (1/16) với trọng số u_wLow / u_wHi.
//    - Áp dụng Jodie-Reinhard tonemapping mềm theo chuẩn SoDoTongQuan.txt, bảo toàn alpha mũ,
//      và IGN stochastic dither (±1 LSB) triệt tiêu hoàn toàn hiện tượng banding 8-bit.
// 3. Native OpenGL ES 3.0 Zero-JS Dispatch:
//    - Toàn bộ lệnh render pass và batch quad được đẩy thẳng qua VAO/VBO phần cứng.
// ============================================================================
#include "renderer.h"
#include "outline.h"
#include "core/parse.h"
#include "rect.h"
#include "calc.h"
#include "telemetry.h"
#include "runtime.h"
#include "audio/script.h"
#include "effect/engine.h"
#include "effect/algebra.h"
#include "effect/fuse.h"
#include "effect/gl.h"
#include "effect/graph.h"
#include "manager.h"
#include "tracker.h"
#include "geom/dirty.h"
#include "position.h"
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif
#include "text/flow.h"
#include "fmap.h"
#include "io/registry.h"
#include "render/state.h"
#include "render/pbo.h"
#include "render/instancing.h"
#include "render/pacer.h"
#include "render/jit.h"
#include "cache/tt.h"
#include <bit>
namespace stockcut
{
    // Anonymous 8B resource->texture table entry: [0]=resourceId, [1]=texId.
    using TextureEntry = MultiArray<u32, 2>;
    constexpr u32 CLUSTER_TT_BUCKET_COUNT     = 8u;
    constexpr usize SLOT_TEXT_UTF8_CAP        = 2048;
    constexpr usize SLOT_TEXT_CHAR_MAP_CAP    = 1024;
    constexpr usize SLOT_FONT_FAMILY_CAP      = 128;
    constexpr u32 GLYPH_UPLOAD_STRIDE_F32     = 8u;
    constexpr i32 GL_UNPACK_FLIP_Y_WEBGL_ENUM = 0x9240;
    constexpr u32 CMD_DISPATCH_TABLE_SIZE     = 6u;
    // Anonymous 192B (12 x uvec4 = 3 L1 cachelines) lossless CSS Surface UBO descriptor (0 new structs, Law Q8!)
    using GpuSurfBlock = MultiArray<u32, 48>;
    static_assert(sizeof(GpuSurfBlock) == 192u && std::is_standard_layout_v<GpuSurfBlock>);
    static constexpr u32 kSurfPageStrideBytes = 16384u; // 4 pages x 16384B = 64KB UBO (aligned <= 256B!)
    static constexpr u32 kSurfPerPage         = 85u;    // 85 * 192 = 16320B <= 16384B
    static constexpr u32 kSurfPageCount       = 4u;
    static constexpr u32 kSurfTotalSlots      = kSurfPerPage * kSurfPageCount; // 340 resident CSS Surface slots
    static constexpr u32 kSurfUboBinding      = 2u;     // Binding 2 free (3=EffectTape, 4=PullLayers, 5=AudioFft)
    static constexpr u32 kMaxPlanarVideos     = 64u;
    // WebGL2 compressed texture internal formats (checked against hwCapsMask_ before glTexStorage3D)
    static constexpr u32 kGlAstc4x4Rgba       = 0x93B0u; // COMPRESSED_RGBA_ASTC_4x4_KHR
    static constexpr u32 kGlEtc2Rgba8         = 0x9278u; // COMPRESSED_RGBA8_ETC2_EAC
    static constexpr u32 kGlEtc2Rgb8          = 0x9274u; // COMPRESSED_RGB8_ETC2
    static constexpr u32 kGlBptcBc7Rgba       = 0x8E8Cu; // COMPRESSED_RGBA_BPTC_UNORM_EXT

    [[nodiscard]] [[gnu::always_inline]] static inline u16 float_to_half_u16(float v) noexcept {
        const u32 f    = std::bit_cast<u32>(v);
        const u32 sign = (f >> 16u) & 0x8000u;
        const i32 exp  = static_cast<i32>((f >> 23u) & 0xFFu) - 127;
        const u32 mant = f & 0x7FFFFFu;
        if (exp > 15) return static_cast<u16>(sign | 0x7BFFu);
        if (exp < -14) {
            if (exp < -24) return static_cast<u16>(sign);
            return static_cast<u16>(sign | ((mant | 0x800000u) >> static_cast<u32>(-14 - exp + 13)));
        }
        return static_cast<u16>(sign | ((static_cast<u32>(exp + 15) << 10u) + ((mant + 0x1000u) >> 13u)));
    }
    [[nodiscard]] [[gnu::always_inline]] static inline u32 pack_half2x16_u32(float a, float b) noexcept {
        return static_cast<u32>(float_to_half_u16(a)) | (static_cast<u32>(float_to_half_u16(b)) << 16u);
    }

    // Anonymous 8B texture-array tier state: [0]=glHandle, [1]=(u32(sliceCap)<<16)|sliceUsed.
    using TexArrayTierState = MultiArray<u32, 2>;
    static_assert(sizeof(TexArrayTierState) == 8u && std::is_standard_layout_v<TexArrayTierState>);
    [[nodiscard]] [[gnu::always_inline]] inline u16 ta_slice_used(const TexArrayTierState &ts) noexcept { return static_cast<u16>(ts[1] & 0xFFFFu); }
    [[nodiscard]] [[gnu::always_inline]] inline u16 ta_slice_cap(const TexArrayTierState &ts) noexcept { return static_cast<u16>(ts[1] >> 16); }
    [[gnu::always_inline]] inline u16 ta_alloc_slice(TexArrayTierState &ts) noexcept {
        const u16 s = static_cast<u16>(ts[1] & 0xFFFFu);
        ts[1] = (ts[1] & 0xFFFF0000u) | static_cast<u32>(static_cast<u16>(s + 1u));
        return s;
    }
    [[gnu::always_inline]] inline void ta_set_cap(TexArrayTierState &ts, u16 cap) noexcept {
        ts[1] = (ts[1] & 0xFFFFu) | (static_cast<u32>(cap) << 16);
    }
    static constexpr MultiArray<u16, 4> kTexArrayInitSlices = {{ 8u, 4u, 2u, 1u }};
    static constexpr MultiArray<GLsizei, 4> kTexArrayMipLevels = arch::kTexArrayMipLevels;
    static inline u32 hash_resource_id(u32 id) noexcept {
        return (id * 2654435761u) ^ (id >> 16);
    }
    namespace
    {
        struct PassRenderTarget
        {
            GLuint fbo = 0;
            GLuint tex = 0;
            u32 width = 0;
            u32 height = 0;
            GLenum internalFmt = 0;
        };
        using SurfacePool = ResourcePool<PassRenderTarget>;
        // Anonymous 64B (1 L1 cacheline) render surface frame stream:
        // [0]=ttKey, [1]=(fbo[1]<<32)|fbo[0], [2]=(tex[1]<<32)|tex[0], [3]=(rtIdx[1]<<32)|rtIdx[0],
        // [4]=(height<<32)|width, [5]=(originY_bits<<32)|originX_bits, [6]=(prevW<<32)|prevPrimary,
        // [7]=prevH|(groupId<<32)|(prevLiveIdx<<48)|(shouldStoreTT<<56).
        using RenderSurfaceFrame = MultiArray<u64, 8>;
        static_assert(sizeof(RenderSurfaceFrame) == 64, "RenderSurfaceFrame must be exactly 64 bytes (1 L1 cacheline)");
        [[nodiscard]] [[gnu::always_inline]] inline RenderSurfaceFrame make_surface_frame(
            GLuint fbo0, GLuint fbo1, GLuint tex0, GLuint tex1,
            u32 rt0, u32 rt1, u32 w, u32 h, float ox = 0.0f, float oy = 0.0f,
            Key ttKey = 0ULL, GLuint prevPrimary = 0u, u32 prevW = 0u, u32 prevH = 0u,
            u16 groupId = INVALID_U16, u8 prevLiveIdx = 0u, u8 shouldStoreTT = 0u
        ) noexcept {
            return {{
                ttKey,
                (static_cast<u64>(fbo1) << 32) | static_cast<u64>(fbo0),
                (static_cast<u64>(tex1) << 32) | static_cast<u64>(tex0),
                (static_cast<u64>(rt1)  << 32) | static_cast<u64>(rt0),
                (static_cast<u64>(h)    << 32) | static_cast<u64>(w),
                (static_cast<u64>(std::bit_cast<u32>(oy)) << 32) | static_cast<u64>(std::bit_cast<u32>(ox)),
                (static_cast<u64>(prevW) << 32) | static_cast<u64>(prevPrimary),
                static_cast<u64>(prevH) | (static_cast<u64>(groupId) << 32) |
                    (static_cast<u64>(prevLiveIdx) << 48) | (static_cast<u64>(shouldStoreTT) << 56)
            }};
        }
        [[nodiscard]] [[gnu::always_inline]] inline GLuint sf_fbo(const RenderSurfaceFrame &f, u32 i) noexcept { return static_cast<GLuint>(f[1] >> ((i & 1u) * 32u)); }
        [[nodiscard]] [[gnu::always_inline]] inline GLuint sf_tex(const RenderSurfaceFrame &f, u32 i) noexcept { return static_cast<GLuint>(f[2] >> ((i & 1u) * 32u)); }
        [[nodiscard]] [[gnu::always_inline]] inline u32    sf_rt(const RenderSurfaceFrame &f, u32 i) noexcept  { return static_cast<u32>(f[3] >> ((i & 1u) * 32u)); }
        [[nodiscard]] [[gnu::always_inline]] inline u32    sf_w(const RenderSurfaceFrame &f) noexcept          { return static_cast<u32>(f[4]); }
        [[nodiscard]] [[gnu::always_inline]] inline u32    sf_h(const RenderSurfaceFrame &f) noexcept          { return static_cast<u32>(f[4] >> 32); }
        [[nodiscard]] [[gnu::always_inline]] inline float  sf_ox(const RenderSurfaceFrame &f) noexcept         { return std::bit_cast<float>(static_cast<u32>(f[5])); }
        [[nodiscard]] [[gnu::always_inline]] inline float  sf_oy(const RenderSurfaceFrame &f) noexcept         { return std::bit_cast<float>(static_cast<u32>(f[5] >> 32)); }
        [[nodiscard]] [[gnu::always_inline]] inline GLuint sf_prev_primary(const RenderSurfaceFrame &f) noexcept { return static_cast<GLuint>(f[6]); }
        [[nodiscard]] [[gnu::always_inline]] inline u32    sf_prev_w(const RenderSurfaceFrame &f) noexcept     { return static_cast<u32>(f[6] >> 32); }
        [[nodiscard]] [[gnu::always_inline]] inline u32    sf_prev_h(const RenderSurfaceFrame &f) noexcept     { return static_cast<u32>(f[7]); }
        [[nodiscard]] [[gnu::always_inline]] inline u16    sf_group_id(const RenderSurfaceFrame &f) noexcept   { return static_cast<u16>(f[7] >> 32); }
        [[nodiscard]] [[gnu::always_inline]] inline u8     sf_prev_live(const RenderSurfaceFrame &f) noexcept  { return static_cast<u8>(f[7] >> 48); }
        [[nodiscard]] [[gnu::always_inline]] inline u8     sf_store_tt(const RenderSurfaceFrame &f) noexcept   { return static_cast<u8>(f[7] >> 56); }

        constexpr u64 kGpuSurfaceTTMaxFrameBytes = limits::Stage::GPU_TT_MAX_FRAME_BYTES;
        struct TextSource
        {
            MultiArray<char, SLOT_TEXT_UTF8_CAP> utf8;
            u16 utf8Len;
            MultiArray<char, SLOT_FONT_FAMILY_CAP> fontFamily;
            float lastShapedScaleX;
            u32 lastFontFileCount;
            bool dirty;
        };
        using TextSourceMask = Mask<u64[], ((MAX_TIMELINE_SLOTS + 63u) / 64u)>;
        using GlyphCacheMask = Mask<u64[], ((MAX_GLYPH_CACHE_SLOTS + 63u) / 64u)>;
        constexpr u32 MAX_DYN_TEX_SLOTS = 4u;
#if defined(STOCKCUT_HAS_GLES3)
        // Standard / Transparent Instanced Fragment Shader with Resolution-Independent Analytic Super-Resolution:
        // - 4-Tier GL_TEXTURE_2D_ARRAY (u_texArr0..3 on units 0..3 -> 8,192 distinct textures in 1 draw!)
        // - 4 Dynamic sampler2D slots (u_dynTex0..3 on units 4..7 -> Glyph Atlas, Video, non-square Masked)
        // - Scale <= 1.1x (texelsPerPx >= 0.90): ZERO-overhead 1-tap hardware texture() fast path!
        // - Magnified (transform: scale > 1.1x):
        //   * v_mode == 1 (PNG/JPG/Video/Path): 5-Tap Clamped Premultiplied Catmull-Rom (zero staircasing,
        //     preserves sharp 36-deg corners, zero ringing, zero dark fringe) + Exact Screen-Space Analytic
        //     Contour AA on crisp alpha silhouettes & high-contrast graphic edges (soft feathers untouched!).
        //   * v_mode == 3 (FreeType Text Atlas): 4-Tap Gutter-Safe Bicubic (strict [-1,+1] texel support ->
        //     0 neighbor-glyph bleed) + Exact Screen-Space 1px Contour AA for infinite razor-sharp text zoom!
        static const char *kBatchFS = R"(#version 300 es
precision highp float;
in vec2 v_uv;
flat in mediump vec4 v_color;
flat in int v_texTier;
flat in int v_texSlice;
flat in int v_mode;
uniform highp sampler2DArray u_texArr0;
uniform highp sampler2DArray u_texArr1;
uniform highp sampler2DArray u_texArr2;
uniform highp sampler2DArray u_texArr3;
uniform sampler2D u_dynTex0;
uniform sampler2D u_dynTex1;
uniform sampler2D u_dynTex2;
uniform sampler2D u_dynTex3;
out mediump vec4 outColor;
vec2 getBatchTexDims(int tier, int slice) {
    if (tier < 4) {
        if (tier == 0) return vec2(textureSize(u_texArr0, 0).xy);
        if (tier == 1) return vec2(textureSize(u_texArr1, 0).xy);
        if (tier == 2) return vec2(textureSize(u_texArr2, 0).xy);
        return vec2(textureSize(u_texArr3, 0).xy);
    }
    if (slice < 2) return (slice == 0) ? vec2(textureSize(u_dynTex0, 0)) : vec2(textureSize(u_dynTex1, 0));
    return (slice == 2) ? vec2(textureSize(u_dynTex2, 0)) : vec2(textureSize(u_dynTex3, 0));
}
mediump vec4 sampleBatchTex(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return texture(u_texArr0, tc);
        if (tier == 1) return texture(u_texArr1, tc);
        if (tier == 2) return texture(u_texArr2, tc);
        return texture(u_texArr3, tc);
    }
    if (slice < 2) return (slice == 0) ? texture(u_dynTex0, uv) : texture(u_dynTex1, uv);
    return (slice == 2) ? texture(u_dynTex2, uv) : texture(u_dynTex3, uv);
}
mediump vec3 decodePlanarYuv(int tier, int sliceY, vec2 uv) {
    float yRaw = (sliceY == 0) ? texture(u_dynTex0, uv).r : ((sliceY == 1) ? texture(u_dynTex1, uv).r : texture(u_dynTex2, uv).r);
    vec2 uvRaw = (sliceY == 0) ? texture(u_dynTex1, uv).rg : ((sliceY == 1) ? texture(u_dynTex2, uv).rg : texture(u_dynTex3, uv).rg);
    float u = uvRaw.x - 0.5;
    float v = uvRaw.y - 0.5;
    if (tier == 6) {
        return clamp(vec3(yRaw + 1.5748 * v, yRaw - 0.187324 * u - 0.468124 * v, yRaw + 1.8556 * u), 0.0, 1.0);
    }
    float y = (yRaw - 0.0627451) * 1.1643836;
    if (tier == 7) {
        return clamp(vec3(y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u), 0.0, 1.0);
    }
    return clamp(vec3(y + 1.792741 * v, y - 0.213249 * u - 0.532909 * v, y + 2.112402 * u), 0.0, 1.0);
}
mediump vec4 sampleBatchLod0(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return textureLod(u_texArr0, tc, 0.0);
        if (tier == 1) return textureLod(u_texArr1, tc, 0.0);
        if (tier == 2) return textureLod(u_texArr2, tc, 0.0);
        return textureLod(u_texArr3, tc, 0.0);
    }
    if (slice < 2) return (slice == 0) ? textureLod(u_dynTex0, uv, 0.0) : textureLod(u_dynTex1, uv, 0.0);
    return (slice == 2) ? textureLod(u_dynTex2, uv, 0.0) : textureLod(u_dynTex3, uv, 0.0);
}
mediump vec4 sampleSuperResRGBA(int tier, int slice, vec2 texDims, vec2 texelPos, float texelsPerPx) {
    vec2 invDims = 1.0 / texDims;
    vec2 t = texelPos - 0.5;
    vec2 f = fract(t);
    vec2 tc = floor(t) + 0.5;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f2 * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 o12 = w2 / max(w12, vec2(1e-5));
    vec2 p0  = (tc - 1.0) * invDims;
    vec2 p3  = (tc + 2.0) * invDims;
    vec2 p12 = (tc + o12) * invDims;
    vec4 tC = sampleBatchLod0(tier, slice, p12);
    vec4 tL = sampleBatchLod0(tier, slice, vec2(p0.x, p12.y));
    vec4 tR = sampleBatchLod0(tier, slice, vec2(p3.x, p12.y));
    vec4 tT = sampleBatchLod0(tier, slice, vec2(p12.x, p0.y));
    vec4 tB = sampleBatchLod0(tier, slice, vec2(p12.x, p3.y));
    float wc = w12.x * w12.y;
    float wl = w0.x * w12.y;
    float wr = w3.x * w12.y;
    float wt = w12.x * w0.y;
    float wb = w12.x * w3.y;
    vec4 cub = (tC * wc + tL * wl + tR * wr + tT * wt + tB * wb) / (wc + wl + wr + wt + wb);
    vec4 lo5 = min(tC, min(min(tL, tR), min(tT, tB)));
    vec4 hi5 = max(tC, max(max(tL, tR), max(tT, tB)));
    cub = clamp(cub, lo5, hi5);
    float zoomBlend = smoothstep(0.82, 0.40, texelsPerPx);
    // 1. Alpha silhouette 1-screen-pixel analytic contour AA (crisp PNG/Path edges -> razor sharp; soft feathers untouched)
    float gradA = max(length(vec2(dFdx(cub.a), dFdy(cub.a))), 1e-5);
    float texelGradA = gradA / max(texelsPerPx, 1e-5);
    float crispA = smoothstep(0.10, 0.30, texelGradA) * zoomBlend;
    float aaAlpha = clamp(0.5 + (cub.a - 0.5) / max(gradA * 1.12, 1e-4), 0.0, 1.0);
    float finalA = mix(cub.a, aaAlpha, crispA);
    vec3 straightRgb = clamp(cub.rgb / max(cub.a, 1e-4), vec3(0.0), vec3(1.0));
    // 2. Opaque / interior high-contrast graphic edge reconstruction (eliminates staircasing on zoomed JPG/PNG graphics!)
    vec3 sC = clamp(tC.rgb / max(tC.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sL = clamp(tL.rgb / max(tL.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sR = clamp(tR.rgb / max(tR.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sT = clamp(tT.rgb / max(tT.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sB = clamp(tB.rgb / max(tB.a, 1e-4), vec3(0.0), vec3(1.0));
    const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
    float lC = dot(sC, kLum), lL = dot(sL, kLum), lR = dot(sR, kLum), lT = dot(sT, kLum), lB = dot(sB, kLum);
    vec3 darkRgb = sC; float minL = lC;
    vec3 brightRgb = sC; float maxL = lC;
    if (lL < minL) { minL = lL; darkRgb = sL; } if (lL > maxL) { maxL = lL; brightRgb = sL; }
    if (lR < minL) { minL = lR; darkRgb = sR; } if (lR > maxL) { maxL = lR; brightRgb = sR; }
    if (lT < minL) { minL = lT; darkRgb = sT; } if (lT > maxL) { maxL = lT; brightRgb = sT; }
    if (lB < minL) { minL = lB; darkRgb = sB; } if (lB > maxL) { maxL = lB; brightRgb = sB; }
    float cubL = dot(straightRgb, kLum);
    float gradL = max(length(vec2(dFdx(cubL), dFdy(cubL))), 1e-5);
    float texelGradL = gradL / max(texelsPerPx, 1e-5);
    float lumaSpan = maxL - minL;
    float crispL = smoothstep(0.22, 0.50, lumaSpan) * smoothstep(0.14, 0.36, texelGradL) * smoothstep(0.65, 0.95, lo5.a) * zoomBlend;
    float midL = 0.5 * (minL + maxL);
    float aaL = clamp(0.5 + (cubL - midL) / max(gradL * 1.22, 1e-4), 0.0, 1.0);
    vec3 finalRgb = mix(straightRgb, mix(darkRgb, brightRgb, aaL), crispL * 0.92);
    return vec4(finalRgb * finalA, finalA);
}
mediump float sampleSuperResGlyph(int tier, int slice, vec2 texDims, vec2 texelPos, float texelsPerPx) {
    // 4-Tap Hardware Cubic B-Spline (strict [-1, +1] texel reach -> 0 neighbor-glyph bleed in 2px-gutter atlas!)
    vec2 invDims = 1.0 / texDims;
    vec2 t = texelPos - 0.5;
    vec2 f = fract(t);
    vec2 tc = floor(t) + 0.5;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 om = 1.0 - f;
    vec2 w0 = (om * om * om) * (1.0 / 6.0);
    vec2 w1 = (2.0 / 3.0) - 0.5 * f2 * (2.0 - f);
    vec2 w2 = (2.0 / 3.0) - 0.5 * (om * om) * (1.0 + f);
    vec2 w3 = f3 * (1.0 / 6.0);
    vec2 s0 = w0 + w1;
    vec2 s1 = w2 + w3;
    vec2 o0 = -1.0 + w1 / max(s0, vec2(1e-5));
    vec2 o1 =  1.0 + w3 / max(s1, vec2(1e-5));
    vec2 uv0 = (tc + o0) * invDims;
    vec2 uv1 = (tc + o1) * invDims;
    float c00 = sampleBatchLod0(tier, slice, vec2(uv0.x, uv0.y)).r;
    float c10 = sampleBatchLod0(tier, slice, vec2(uv1.x, uv0.y)).r;
    float c01 = sampleBatchLod0(tier, slice, vec2(uv0.x, uv1.y)).r;
    float c11 = sampleBatchLod0(tier, slice, vec2(uv1.x, uv1.y)).r;
    float smoothR = mix(mix(c00, c10, s1.x), mix(c01, c11, s1.x), s1.y);
    float gradR = max(length(vec2(dFdx(smoothR), dFdy(smoothR))), 1e-5);
    float zoomBlend = smoothstep(0.82, 0.42, texelsPerPx);
    float aaR = clamp(0.5 + (smoothR - 0.5) / max(gradR * 1.10, 1e-4), 0.0, 1.0);
    return mix(smoothR, aaR, zoomBlend);
}
void main() {
    mediump float opacity = v_color.a;
    if (v_mode == 0) {
        outColor = vec4(v_color.rgb * opacity, opacity);
        return;
    }
    if (v_texTier >= 5) {
        mediump vec3 yuvRgb = decodePlanarYuv(v_texTier, v_texSlice, v_uv);
        outColor = vec4(yuvRgb * v_color.rgb, 1.0) * opacity;
        return;
    }
    vec2 texDims = getBatchTexDims(v_texTier, v_texSlice);
    vec2 texelPos = v_uv * texDims;
    float texelsPerPx = max(length(dFdx(texelPos)), length(dFdy(texelPos)));
    if (v_mode == 3) {
        mediump float rCov = (texelsPerPx < 0.90)
            ? sampleSuperResGlyph(v_texTier, v_texSlice, texDims, texelPos, texelsPerPx)
            : sampleBatchTex(v_texTier, v_texSlice, v_uv).r;
        mediump float cov = rCov * opacity;
        outColor = vec4(v_color.rgb * cov, cov);
    } else {
        mediump vec4 col = (texelsPerPx < 0.90)
            ? sampleSuperResRGBA(v_texTier, v_texSlice, texDims, texelPos, texelsPerPx)
            : sampleBatchTex(v_texTier, v_texSlice, v_uv);
        outColor = vec4(col.rgb * v_color.rgb, col.a) * opacity;
    }
}
)";
        // Dedicated Hardware Early-Z Front-to-Back Opaque Shader (GL_BLEND=OFF, GL_DEPTH_TEST=ON, ZERO discard!)
        // Includes Resolution-Independent 5-Tap Catmull-Rom + Clamped High-Contrast Graphic Edge Super-Resolution!
        static const char *kBatchOpaqueFS = R"(#version 300 es
precision highp float;
in vec2 v_uv;
flat in mediump vec4 v_color;
flat in int v_texTier;
flat in int v_texSlice;
flat in int v_mode;
uniform highp sampler2DArray u_texArr0;
uniform highp sampler2DArray u_texArr1;
uniform highp sampler2DArray u_texArr2;
uniform highp sampler2DArray u_texArr3;
uniform sampler2D u_dynTex0;
uniform sampler2D u_dynTex1;
uniform sampler2D u_dynTex2;
uniform sampler2D u_dynTex3;
out mediump vec4 outColor;
vec2 getBatchTexDims(int tier, int slice) {
    if (tier < 4) {
        if (tier == 0) return vec2(textureSize(u_texArr0, 0).xy);
        if (tier == 1) return vec2(textureSize(u_texArr1, 0).xy);
        if (tier == 2) return vec2(textureSize(u_texArr2, 0).xy);
        return vec2(textureSize(u_texArr3, 0).xy);
    }
    if (slice < 2) return (slice == 0) ? vec2(textureSize(u_dynTex0, 0)) : vec2(textureSize(u_dynTex1, 0));
    return (slice == 2) ? vec2(textureSize(u_dynTex2, 0)) : vec2(textureSize(u_dynTex3, 0));
}
mediump vec4 sampleBatchTex(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return texture(u_texArr0, tc);
        if (tier == 1) return texture(u_texArr1, tc);
        if (tier == 2) return texture(u_texArr2, tc);
        return texture(u_texArr3, tc);
    }
    if (slice < 2) return (slice == 0) ? texture(u_dynTex0, uv) : texture(u_dynTex1, uv);
    return (slice == 2) ? texture(u_dynTex2, uv) : texture(u_dynTex3, uv);
}
mediump vec3 decodePlanarYuvOpaque(int tier, int sliceY, vec2 uv) {
    float yRaw = (sliceY == 0) ? texture(u_dynTex0, uv).r : ((sliceY == 1) ? texture(u_dynTex1, uv).r : texture(u_dynTex2, uv).r);
    vec2 uvRaw = (sliceY == 0) ? texture(u_dynTex1, uv).rg : ((sliceY == 1) ? texture(u_dynTex2, uv).rg : texture(u_dynTex3, uv).rg);
    float u = uvRaw.x - 0.5;
    float v = uvRaw.y - 0.5;
    if (tier == 6) {
        return clamp(vec3(yRaw + 1.5748 * v, yRaw - 0.187324 * u - 0.468124 * v, yRaw + 1.8556 * u), 0.0, 1.0);
    }
    float y = (yRaw - 0.0627451) * 1.1643836;
    if (tier == 7) {
        return clamp(vec3(y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u), 0.0, 1.0);
    }
    return clamp(vec3(y + 1.792741 * v, y - 0.213249 * u - 0.532909 * v, y + 2.112402 * u), 0.0, 1.0);
}
mediump vec3 sampleBatchLod0RGB(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return textureLod(u_texArr0, tc, 0.0).rgb;
        if (tier == 1) return textureLod(u_texArr1, tc, 0.0).rgb;
        if (tier == 2) return textureLod(u_texArr2, tc, 0.0).rgb;
        return textureLod(u_texArr3, tc, 0.0).rgb;
    }
    if (slice < 2) return (slice == 0) ? textureLod(u_dynTex0, uv, 0.0).rgb : textureLod(u_dynTex1, uv, 0.0).rgb;
    return (slice == 2) ? textureLod(u_dynTex2, uv, 0.0).rgb : textureLod(u_dynTex3, uv, 0.0).rgb;
}
mediump vec3 sampleSuperResOpaque(int tier, int slice, vec2 texDims, vec2 texelPos, float texelsPerPx) {
    vec2 invDims = 1.0 / texDims;
    vec2 t = texelPos - 0.5;
    vec2 f = fract(t);
    vec2 tc = floor(t) + 0.5;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f2 * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 o12 = w2 / max(w12, vec2(1e-5));
    vec2 p0  = (tc - 1.0) * invDims;
    vec2 p3  = (tc + 2.0) * invDims;
    vec2 p12 = (tc + o12) * invDims;
    vec3 sC = sampleBatchLod0RGB(tier, slice, p12);
    vec3 sL = sampleBatchLod0RGB(tier, slice, vec2(p0.x, p12.y));
    vec3 sR = sampleBatchLod0RGB(tier, slice, vec2(p3.x, p12.y));
    vec3 sT = sampleBatchLod0RGB(tier, slice, vec2(p12.x, p0.y));
    vec3 sB = sampleBatchLod0RGB(tier, slice, vec2(p12.x, p3.y));
    float wc = w12.x * w12.y;
    float wl = w0.x * w12.y;
    float wr = w3.x * w12.y;
    float wt = w12.x * w0.y;
    float wb = w12.x * w3.y;
    vec3 cub = (sC * wc + sL * wl + sR * wr + sT * wt + sB * wb) / (wc + wl + wr + wt + wb);
    vec3 lo5 = min(sC, min(min(sL, sR), min(sT, sB)));
    vec3 hi5 = max(sC, max(max(sL, sR), max(sT, sB)));
    cub = clamp(cub, lo5, hi5);
    const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
    float lC = dot(sC, kLum), lL = dot(sL, kLum), lR = dot(sR, kLum), lT = dot(sT, kLum), lB = dot(sB, kLum);
    vec3 darkRgb = sC; float minL = lC;
    vec3 brightRgb = sC; float maxL = lC;
    if (lL < minL) { minL = lL; darkRgb = sL; } if (lL > maxL) { maxL = lL; brightRgb = sL; }
    if (lR < minL) { minL = lR; darkRgb = sR; } if (lR > maxL) { maxL = lR; brightRgb = sR; }
    if (lT < minL) { minL = lT; darkRgb = sT; } if (lT > maxL) { maxL = lT; brightRgb = sT; }
    if (lB < minL) { minL = lB; darkRgb = sB; } if (lB > maxL) { maxL = lB; brightRgb = sB; }
    float cubL = dot(cub, kLum);
    float gradL = max(length(vec2(dFdx(cubL), dFdy(cubL))), 1e-5);
    float texelGradL = gradL / max(texelsPerPx, 1e-5);
    float zoomBlend = smoothstep(0.82, 0.40, texelsPerPx);
    float crispL = smoothstep(0.22, 0.50, maxL - minL) * smoothstep(0.14, 0.36, texelGradL) * zoomBlend;
    float aaL = clamp(0.5 + (cubL - 0.5 * (minL + maxL)) / max(gradL * 1.22, 1e-4), 0.0, 1.0);
    return mix(cub, mix(darkRgb, brightRgb, aaL), crispL * 0.92);
}
void main() {
    if (v_mode == 0) {
        outColor = vec4(v_color.rgb, 1.0);
        return;
    }
    if (v_texTier >= 5) {
        mediump vec3 yuvRgb = decodePlanarYuvOpaque(v_texTier, v_texSlice, v_uv);
        outColor = vec4(yuvRgb * v_color.rgb, 1.0);
        return;
    }
    vec2 texDims = getBatchTexDims(v_texTier, v_texSlice);
    vec2 texelPos = v_uv * texDims;
    float texelsPerPx = max(length(dFdx(texelPos)), length(dFdy(texelPos)));
    mediump vec3 rgb = (texelsPerPx < 0.90)
        ? sampleSuperResOpaque(v_texTier, v_texSlice, texDims, texelPos, texelsPerPx)
        : sampleBatchTex(v_texTier, v_texSlice, v_uv).rgb;
    outColor = vec4(rgb * v_color.rgb, 1.0);
}
)";
        static const char *kCopyFS = R"(#version 300 es
precision mediump float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 outColor;
void main() {
    outColor = texture(u_tex, v_uv);
}
)";
#if defined(STOCKCUT_ARCH_MOBILE)
        // Phase 4 (Mobile-Only): 5-Tap Edge-Aware Bilateral Upsample (0 bytes compiled into DESKTOP!)
        static const char *kBilateralUpsampleFS = R"(#version 300 es
precision mediump float;
in vec2 v_uv;
uniform sampler2D u_lowTex;
uniform sampler2D u_guideTex;
uniform vec2 u_lowTexel;
out vec4 outColor;
float luma3(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
    vec4 g0 = texture(u_guideTex, v_uv);
    float gl0 = luma3(g0.rgb);
    vec2 o[5] = vec2[5](
        vec2(0.0, 0.0),
        vec2(u_lowTexel.x, 0.0),
        vec2(-u_lowTexel.x, 0.0),
        vec2(0.0, u_lowTexel.y),
        vec2(0.0, -u_lowTexel.y)
    );
    float sw[5] = float[5](0.40, 0.15, 0.15, 0.15, 0.15);
    vec4 acc = vec4(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 5; ++i) {
        vec2 uv = clamp(v_uv + o[i], vec2(0.0), vec2(1.0));
        vec4 lowS = texture(u_lowTex, uv);
        vec4 gS   = texture(u_guideTex, uv);
        float dL  = abs(luma3(gS.rgb) - gl0);
        float dA  = abs(gS.a - g0.a);
        float w   = sw[i] * exp(-24.0 * (dL * dL + dA * dA));
        acc  += lowS * w;
        wSum += w;
    }
    outColor = (wSum > 1e-5) ? (acc / wSum) : texture(u_lowTex, v_uv);
}
)";
        // Phase 4 (Mobile-Only): Analytic Aspect-Conjugated Temporal Reprojection (0 bytes on DESKTOP!)
        static const char *kTemporalReprojFS = R"(#version 300 es
precision mediump float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform mat2 u_invMat;
uniform vec2 u_invTrans;
out vec4 outColor;
void main() {
    vec2 uvPrev = u_invMat * (v_uv - vec2(0.5)) + vec2(0.5) + u_invTrans;
    outColor = texture(u_tex, clamp(uvPrev, vec2(0.0), vec2(1.0)));
}
)";
#endif
        static const char *kBlurFS = R"(#version 300 es
precision mediump float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel;
uniform vec2 u_direction;
uniform int u_tapCount;
uniform float u_weights[33];
uniform float u_offsets[33];
out vec4 outColor;
void main() {
    vec4 color = texture(u_tex, v_uv) * u_weights[0];
    vec2 stepVec = u_direction * u_texel;
    for (int tap = 1; tap <= 16; ++tap) {
        if (tap > u_tapCount) break;
        vec2 offset = stepVec * u_offsets[tap];
        color += (texture(u_tex, v_uv + offset) + texture(u_tex, v_uv - offset)) * u_weights[tap];
    }
    outColor = color;
}
)";
        // Native Linear HDR (GL_R11F_G11F_B10F 32bpp) Bloom Pyramid:
        // - Specialized Luma vs Color Extract shaders (ZERO per-tap branch inside 13-tap Karis!)
        // - precision mediump float (2x FP16 ALU rate on Intel Gen12 Xe, highp v_uv) + CPU-hoisted knee constants
        // - Jimenez SIGGRAPH 2014 In-Place Hardware-Blend 4-Tap Bilinear Tent Upsample (kills 6 HDR FBOs + u_base fetch!)
        static const char *kBloomExtractFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform highp vec2 u_texel;
uniform vec4 u_knee; // (threshold, threshold - knee, 2.0 * knee, 1.0 / (4.0 * knee + 1e-4))
uniform float u_hdrEnc; // 1.0 for R11F_G11F_B10F, 0.25 for RGBA8 HDR fallback
out vec4 outColor;
vec3 sRGBToLinear(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
float luminance(vec3 c) {
    return dot(c, vec3(0.2126729, 0.7151522, 0.0721750));
}
float karis(vec3 c) {
    return 1.0 / (1.0 + luminance(c));
}
vec3 E(vec2 o) {
    vec3 lin = sRGBToLinear(texture(u_tex, v_uv + o * u_texel).rgb);
    float lum = luminance(lin);
    float rq = clamp(lum - u_knee.y, 0.0, u_knee.z);
    float soft = (rq * rq) * u_knee.w;
    float factor = max(soft, max(0.0, lum - u_knee.x));
    return lin * (factor / max(lum, 1e-4));
}
void main() {
    vec3 a = E(vec2(-2.0,  2.0));
    vec3 b = E(vec2( 0.0,  2.0));
    vec3 c = E(vec2( 2.0,  2.0));
    vec3 d = E(vec2(-2.0,  0.0));
    vec3 e = E(vec2( 0.0,  0.0));
    vec3 f = E(vec2( 2.0,  0.0));
    vec3 g = E(vec2(-2.0, -2.0));
    vec3 h = E(vec2( 0.0, -2.0));
    vec3 i = E(vec2( 2.0, -2.0));
    vec3 j = E(vec2(-1.0,  1.0));
    vec3 k = E(vec2( 1.0,  1.0));
    vec3 l = E(vec2(-1.0, -1.0));
    vec3 m = E(vec2( 1.0, -1.0));
    vec3 g0 = (j + k + l + m) * 0.25;
    vec3 g1 = (a + b + d + e) * 0.25;
    vec3 g2 = (b + c + e + f) * 0.25;
    vec3 g3 = (d + e + g + h) * 0.25;
    vec3 g4 = (e + f + h + i) * 0.25;
    float w0 = 0.5   * karis(g0);
    float w1 = 0.125 * karis(g1);
    float w2 = 0.125 * karis(g2);
    float w3 = 0.125 * karis(g3);
    float w4 = 0.125 * karis(g4);
    vec3 sum = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    outColor = vec4(max(sum * u_hdrEnc, vec3(0.0)), 1.0);
}
)";
        static const char *kBloomExtractColorFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform highp vec2 u_texel;
uniform vec3 u_tol;        // (tol, tol * 0.15, 1.0 - tol * 0.7)
uniform vec3 u_targetColor;
uniform vec3 u_targetNorm; // normalize(u_targetColor + 1e-4) precomputed on CPU!
uniform float u_hdrEnc;    // 1.0 for R11F_G11F_B10F, 0.25 for RGBA8 HDR fallback
out vec4 outColor;
vec3 sRGBToLinear(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
float luminance(vec3 c) {
    return dot(c, vec3(0.2126729, 0.7151522, 0.0721750));
}
float karis(vec3 c) {
    return 1.0 / (1.0 + luminance(c));
}
vec3 E(vec2 o) {
    vec3 lin = sRGBToLinear(texture(u_tex, v_uv + o * u_texel).rgb);
    float lum = luminance(lin);
    float dist = distance(lin, u_targetColor);
    float distScore = 1.0 - smoothstep(u_tol.y, u_tol.x, dist);
    vec3 nC = normalize(lin + 1e-4);
    float dirScore = smoothstep(u_tol.z, 1.0, dot(nC, u_targetNorm));
    float maxCh = max(lin.r, max(lin.g, lin.b));
    float minCh = min(lin.r, min(lin.g, lin.b));
    float sat = (maxCh - minCh) / max(maxCh, 1e-4);
    float match = max(distScore, dirScore * smoothstep(0.02, 0.15, lum) * smoothstep(0.05, 0.25, sat));
    return mix(lin, u_targetColor * max(lum * 1.5, 1.0), 0.5) * match;
}
void main() {
    vec3 a = E(vec2(-2.0,  2.0));
    vec3 b = E(vec2( 0.0,  2.0));
    vec3 c = E(vec2( 2.0,  2.0));
    vec3 d = E(vec2(-2.0,  0.0));
    vec3 e = E(vec2( 0.0,  0.0));
    vec3 f = E(vec2( 2.0,  0.0));
    vec3 g = E(vec2(-2.0, -2.0));
    vec3 h = E(vec2( 0.0, -2.0));
    vec3 i = E(vec2( 2.0, -2.0));
    vec3 j = E(vec2(-1.0,  1.0));
    vec3 k = E(vec2( 1.0,  1.0));
    vec3 l = E(vec2(-1.0, -1.0));
    vec3 m = E(vec2( 1.0, -1.0));
    vec3 g0 = (j + k + l + m) * 0.25;
    vec3 g1 = (a + b + d + e) * 0.25;
    vec3 g2 = (b + c + e + f) * 0.25;
    vec3 g3 = (d + e + g + h) * 0.25;
    vec3 g4 = (e + f + h + i) * 0.25;
    float w0 = 0.5   * karis(g0);
    float w1 = 0.125 * karis(g1);
    float w2 = 0.125 * karis(g2);
    float w3 = 0.125 * karis(g3);
    float w4 = 0.125 * karis(g4);
    vec3 sum = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    outColor = vec4(max(sum * u_hdrEnc, vec3(0.0)), 1.0);
}
)";
        static const char *kBloomDownFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform highp vec2 u_texel;
out vec4 outColor;
vec3 tap(vec2 o) {
    return texture(u_tex, v_uv + o * u_texel).rgb;
}
void main() {
    vec3 a = tap(vec2(-2.0,  2.0));
    vec3 b = tap(vec2( 0.0,  2.0));
    vec3 c = tap(vec2( 2.0,  2.0));
    vec3 d = tap(vec2(-2.0,  0.0));
    vec3 e = tap(vec2( 0.0,  0.0));
    vec3 f = tap(vec2( 2.0,  0.0));
    vec3 g = tap(vec2(-2.0, -2.0));
    vec3 h = tap(vec2( 0.0, -2.0));
    vec3 i = tap(vec2( 2.0, -2.0));
    vec3 j = tap(vec2(-1.0,  1.0));
    vec3 k = tap(vec2( 1.0,  1.0));
    vec3 l = tap(vec2(-1.0, -1.0));
    vec3 m = tap(vec2( 1.0, -1.0));
    vec3 col = e * 0.125
             + (a + c + g + i) * 0.03125
             + (b + d + f + h) * 0.0625
             + (j + k + l + m) * 0.125;
    outColor = vec4(max(col, vec3(0.0)), 1.0);
}
)";
        // Jimenez SIGGRAPH 2014 In-Place Hardware-Blend 4-Tap Bilinear Tent Upsample:
        // Blends directly into mip[level-1] via GL_ONE + GL_CONSTANT_COLOR(wHi) -> 0 scratch FBOs, 0 u_base fetch!
        static const char *kBloomUpInPlaceFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform highp vec2 u_texel;
uniform float u_wLow;
out vec4 outColor;
void main() {
    highp vec2 o = u_texel * 0.5;
    vec3 s = (texture(u_tex, v_uv + vec2(-o.x, -o.y)).rgb
            + texture(u_tex, v_uv + vec2( o.x, -o.y)).rgb
            + texture(u_tex, v_uv + vec2(-o.x,  o.y)).rgb
            + texture(u_tex, v_uv + vec2( o.x,  o.y)).rgb) * (0.25 * u_wLow);
    outColor = vec4(max(s, vec3(0.0)), 1.0);
}
)";
        static const char *kBloomCompositeFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform sampler2D u_base;
uniform highp vec2 u_texel;
uniform highp vec2 u_glowTexel;
uniform float u_intensity;
uniform float u_factor;
uniform float u_aa;
uniform float u_env;
out vec4 outColor;
vec3 sRGBToLinear(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
vec3 linearTosRGB(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    vec3 s1 = sqrt(col);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    return max(vec3(0.0), 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.0225411470 * col);
}
float luminance(vec3 c) {
    return dot(c, vec3(0.2126729, 0.7151522, 0.0721750));
}
float ignDither(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
vec4 sampleRGSS4(sampler2D tex, vec2 uv, vec2 texel) {
    vec4 col = vec4(0.0);
    col += texture(tex, uv + vec2(-0.125, -0.375) * texel);
    col += texture(tex, uv + vec2( 0.375, -0.125) * texel);
    col += texture(tex, uv + vec2( 0.125,  0.375) * texel);
    col += texture(tex, uv + vec2(-0.375,  0.125) * texel);
    return col * 0.25;
}
vec4 sampleBase(vec2 uv, float aaAmount) {
    vec4 center = texture(u_base, uv);
    if (aaAmount <= 0.001) return center;
    vec4 rgss = sampleRGSS4(u_base, uv, u_texel);
    return mix(center, rgss, aaAmount);
}
vec3 jodieReinhardTonemap(vec3 c) {
    float l = luminance(c);
    vec3 tc = c / (c + 1.0);
    return mix(c / (l + 1.0), tc, tc);
}
void main() {
    vec4 baseTex = sampleBase(v_uv, u_aa * u_env);
    vec3 baseLinear = sRGBToLinear(baseTex.rgb);
    // Exact 4-tap bilinear tent filter on linear R11F_G11F_B10F half-res mip (9 -> 4 fetches!)
    vec2 go = u_glowTexel * 0.5;
    vec3 glow = (texture(u_tex, v_uv + vec2(-go.x, -go.y)).rgb
               + texture(u_tex, v_uv + vec2( go.x, -go.y)).rgb
               + texture(u_tex, v_uv + vec2(-go.x,  go.y)).rgb
               + texture(u_tex, v_uv + vec2( go.x,  go.y)).rgb) * 0.25;
    vec3 bloomGlow = glow * (u_intensity * u_factor * 2.1);
    vec3 finalLinear = baseLinear + bloomGlow;
    vec3 tonemapped = jodieReinhardTonemap(finalLinear);
    vec3 sRGBCol = linearTosRGB(tonemapped);
    vec3 finalCol = clamp(mix(baseTex.rgb, sRGBCol, u_env), 0.0, 1.0);
    float bloomAlpha = (1.0 - exp(-luminance(bloomGlow) * 2.5)) * u_env;
    float finalAlpha = clamp(baseTex.a + (1.0 - baseTex.a) * bloomAlpha, 0.0, 1.0);
    float n1 = ignDither(gl_FragCoord.xy);
    float n2 = ignDither(gl_FragCoord.xy + vec2(5.588238));
    finalCol = floor(finalCol * 255.0 + 0.0001 + vec3(n1) * 0.9998) / 255.0;
    finalAlpha = floor(finalAlpha * 255.0 + 0.0001 + n2 * 0.9998) / 255.0;
    outColor = vec4(finalCol, finalAlpha);
}
)";
        // Compile-time zero-AA specialization of kBloomCompositeFS (identical math, dead-strips RGSS4 VGPRs!)
        static const char *kBloomCompositeNoAaFS = R"(#version 300 es
precision mediump float;
in highp vec2 v_uv;
uniform sampler2D u_tex;
uniform sampler2D u_base;
uniform highp vec2 u_glowTexel;
uniform float u_bloomScale; // u_intensity * u_factor * 2.1 hoisted to CPU
uniform float u_env;
out vec4 outColor;
vec3 sRGBToLinear(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
vec3 linearTosRGB(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    vec3 s1 = sqrt(col);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    return max(vec3(0.0), 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.0225411470 * col);
}
float luminance(vec3 c) {
    return dot(c, vec3(0.2126729, 0.7151522, 0.0721750));
}
float ignDither(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
vec3 jodieReinhardTonemap(vec3 c) {
    float l = luminance(c);
    vec3 tc = c / (c + 1.0);
    return mix(c / (l + 1.0), tc, tc);
}
void main() {
    vec4 baseTex = texture(u_base, v_uv);
    vec3 baseLinear = sRGBToLinear(baseTex.rgb);
    vec2 go = u_glowTexel * 0.5;
    vec3 glow = (texture(u_tex, v_uv + vec2(-go.x, -go.y)).rgb
               + texture(u_tex, v_uv + vec2( go.x, -go.y)).rgb
               + texture(u_tex, v_uv + vec2(-go.x,  go.y)).rgb
               + texture(u_tex, v_uv + vec2( go.x,  go.y)).rgb) * 0.25;
    vec3 bloomGlow = glow * u_bloomScale;
    vec3 tonemapped = jodieReinhardTonemap(baseLinear + bloomGlow);
    vec3 sRGBCol = linearTosRGB(tonemapped);
    vec3 finalCol = clamp(mix(baseTex.rgb, sRGBCol, u_env), 0.0, 1.0);
    float bloomAlpha = (1.0 - exp(-luminance(bloomGlow) * 2.5)) * u_env;
    float finalAlpha = clamp(baseTex.a + (1.0 - baseTex.a) * bloomAlpha, 0.0, 1.0);
    float n1 = ignDither(gl_FragCoord.xy);
    float n2 = ignDither(gl_FragCoord.xy + vec2(5.588238));
    finalCol = floor(finalCol * 255.0 + 0.0001 + vec3(n1) * 0.9998) / 255.0;
    finalAlpha = floor(finalAlpha * 255.0 + 0.0001 + n2 * 0.9998) / 255.0;
    outColor = vec4(finalCol, finalAlpha);
}
)";
        static constexpr u32 kL2TileDim = arch::kL2TileDim;
        using ItemSpecPlanTT = cache::TT<effect::Plan, 4, 2>;
        static const char *kCssSurfaceSdfVS = R"(#version 300 es
precision highp float;
uniform vec4 u_vp;        // (vpW, vpH, 2.0 / vpW, +/-2.0 / vpH)
uniform vec4 u_box;       // (boxX_n, boxY_n, boxW_n, boxH_n) normalized [0..1]^2
uniform vec4 u_pivotRotZ; // (pivotX_n, pivotY_n, rotRad, ndcZ)
uniform vec4 u_pad;       // (padL, padT, padR, padB) in physical px
uniform vec4 u_fitBox;    // (fx0, fy0, fx1, fy1) normalized [0..1]
uniform vec4 u_fitUv;     // (u0, v0, u1, v1) scaled & clamped
out vec2 v_localPos;
out vec2 v_boxUv;
out vec2 v_texUv;
flat out vec2 v_boxPx;
void main() {
    vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec2 boxOriginPx = u_box.xy * u_vp.xy;
    vec2 boxSizePx   = u_box.zw * u_vp.xy;
    v_boxPx = boxSizePx;
    vec2 lp = mix(-u_pad.xy, boxSizePx + u_pad.zw, corner);
    v_localPos = lp;
    vec2 bn = lp / max(boxSizePx, vec2(0.0001));
    v_boxUv = bn;
    vec2 fitSize = max(u_fitBox.zw - u_fitBox.xy, vec2(0.0001));
    v_texUv = mix(u_fitUv.xy, u_fitUv.zw, (bn - u_fitBox.xy) / fitSize);
    vec2 pivPx = u_pivotRotZ.xy * u_vp.xy;
    vec2 rel = boxOriginPx + lp - pivPx;
    float c = cos(u_pivotRotZ.z);
    float s = sin(u_pivotRotZ.z);
    vec2 wp = vec2(rel.x * c - rel.y * s, rel.x * s + rel.y * c) + pivPx;
    float yBias = (u_vp.w > 0.0) ? -1.0 : 1.0;
    gl_Position = vec4(wp.x * u_vp.z - 1.0, wp.y * u_vp.w + yBias, u_pivotRotZ.w, 1.0);
}
)";

        static const char *kCssSurfaceSdfFS = R"(#version 300 es
precision highp float;
in vec2 v_localPos;
in vec2 v_boxUv;
in vec2 v_texUv;
flat in vec2 v_boxPx;
uniform vec4 u_radii;      // (TR, BR, TL, BL) pre-normalized physical px
uniform vec4 u_fillCol;
uniform vec4 u_borderCol;
uniform vec4 u_shadCol;
uniform vec4 u_shadGeom;   // (offX, offY, blur, spread)
uniform vec4 u_edgeParams; // (borderW, float(borderStyle), isInset, float(clipKind))
uniform vec4 u_clipGeom;   // p0..p3
uniform vec4 u_clipExtra;  // (p4, 0, 0, 0)
uniform vec4 u_fitBox;
uniform vec4 u_uvClamp;    // (minU, minV, maxU, maxV)
uniform ivec3 u_texMeta;   // (hasTex, texTier, texSlice)
uniform int  u_maskCount;
uniform vec4 u_maskDesc0[4];
uniform vec4 u_maskBox[4];
uniform vec4 u_maskGeom[4];
uniform vec2 u_maskStops[32];
uniform ivec4 u_maskTexMeta;
uniform highp sampler2DArray u_texArr0;
uniform highp sampler2DArray u_texArr1;
uniform highp sampler2DArray u_texArr2;
uniform highp sampler2DArray u_texArr3;
uniform sampler2D u_dynTex0;
uniform sampler2D u_maskDynTex;
uniform int u_mix;
uniform highp ivec4 u_mixOff; // (vx0, targetH - vy1, bx0, targetH - 1 - by0)
uniform mediump sampler2D u_mixF;
uniform mediump sampler2D u_mixB;
out mediump vec4 outColor;

vec2 getSurfaceTexDims(int tier, bool isMask) {
    if (tier < 4) {
        if (tier == 0) return vec2(textureSize(u_texArr0, 0).xy);
        if (tier == 1) return vec2(textureSize(u_texArr1, 0).xy);
        if (tier == 2) return vec2(textureSize(u_texArr2, 0).xy);
        return vec2(textureSize(u_texArr3, 0).xy);
    }
    return isMask ? vec2(textureSize(u_maskDynTex, 0)) : vec2(textureSize(u_dynTex0, 0));
}

mediump vec4 sampleSurfaceRawLod0(int tier, int slice, vec2 uv, bool isMask) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return textureLod(u_texArr0, tc, 0.0);
        if (tier == 1) return textureLod(u_texArr1, tc, 0.0);
        if (tier == 2) return textureLod(u_texArr2, tc, 0.0);
        return textureLod(u_texArr3, tc, 0.0);
    }
    return isMask ? textureLod(u_maskDynTex, uv, 0.0) : textureLod(u_dynTex0, uv, 0.0);
}

mediump vec4 sampleSurfaceSuperRes(int tier, int slice, vec2 uv, vec4 uvClamp, bool isMask) {
    vec2 texDims = getSurfaceTexDims(tier, isMask);
    vec2 texelPos = uv * texDims;
    float texelsPerPx = max(length(dFdx(texelPos)), length(dFdy(texelPos)));
    if (texelsPerPx >= 0.90) {
        if (tier < 4) {
            vec3 tc = vec3(uv, float(slice));
            if (tier == 0) return texture(u_texArr0, tc);
            if (tier == 1) return texture(u_texArr1, tc);
            if (tier == 2) return texture(u_texArr2, tc);
            return texture(u_texArr3, tc);
        }
        return isMask ? texture(u_maskDynTex, uv) : texture(u_dynTex0, uv);
    }
    vec2 invDims = 1.0 / texDims;
    vec2 t = texelPos - 0.5;
    vec2 f = fract(t);
    vec2 tc = floor(t) + 0.5;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f2 * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 o12 = w2 / max(w12, vec2(1e-5));
    vec2 p0  = clamp((tc - 1.0) * invDims, uvClamp.xy, uvClamp.zw);
    vec2 p3  = clamp((tc + 2.0) * invDims, uvClamp.xy, uvClamp.zw);
    vec2 p12 = clamp((tc + o12) * invDims, uvClamp.xy, uvClamp.zw);
    vec4 tC = sampleSurfaceRawLod0(tier, slice, p12, isMask);
    vec4 tL = sampleSurfaceRawLod0(tier, slice, vec2(p0.x, p12.y), isMask);
    vec4 tR = sampleSurfaceRawLod0(tier, slice, vec2(p3.x, p12.y), isMask);
    vec4 tT = sampleSurfaceRawLod0(tier, slice, vec2(p12.x, p0.y), isMask);
    vec4 tB = sampleSurfaceRawLod0(tier, slice, vec2(p12.x, p3.y), isMask);
    float wc = w12.x * w12.y;
    float wl = w0.x * w12.y;
    float wr = w3.x * w12.y;
    float wt = w12.x * w0.y;
    float wb = w12.x * w3.y;
    vec4 cub = (tC * wc + tL * wl + tR * wr + tT * wt + tB * wb) / (wc + wl + wr + wt + wb);
    vec4 lo5 = min(tC, min(min(tL, tR), min(tT, tB)));
    vec4 hi5 = max(tC, max(max(tL, tR), max(tT, tB)));
    cub = clamp(cub, lo5, hi5);
    float zoomBlend = smoothstep(0.82, 0.40, texelsPerPx);
    float gradA = max(length(vec2(dFdx(cub.a), dFdy(cub.a))), 1e-5);
    float texelGradA = gradA / max(texelsPerPx, 1e-5);
    float crispA = smoothstep(0.10, 0.30, texelGradA) * zoomBlend;
    float aaAlpha = clamp(0.5 + (cub.a - 0.5) / max(gradA * 1.12, 1e-4), 0.0, 1.0);
    float finalA = mix(cub.a, aaAlpha, crispA);
    vec3 straightRgb = clamp(cub.rgb / max(cub.a, 1e-4), vec3(0.0), vec3(1.0));
    if (isMask) {
        return vec4(straightRgb * finalA, finalA);
    }
    vec3 sC = clamp(tC.rgb / max(tC.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sL = clamp(tL.rgb / max(tL.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sR = clamp(tR.rgb / max(tR.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sT = clamp(tT.rgb / max(tT.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sB = clamp(tB.rgb / max(tB.a, 1e-4), vec3(0.0), vec3(1.0));
    const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
    float lC = dot(sC, kLum), lL = dot(sL, kLum), lR = dot(sR, kLum), lT = dot(sT, kLum), lB = dot(sB, kLum);
    vec3 darkRgb = sC; float minL = lC;
    vec3 brightRgb = sC; float maxL = lC;
    if (lL < minL) { minL = lL; darkRgb = sL; } if (lL > maxL) { maxL = lL; brightRgb = sL; }
    if (lR < minL) { minL = lR; darkRgb = sR; } if (lR > maxL) { maxL = lR; brightRgb = sR; }
    if (lT < minL) { minL = lT; darkRgb = sT; } if (lT > maxL) { maxL = lT; brightRgb = sT; }
    if (lB < minL) { minL = lB; darkRgb = sB; } if (lB > maxL) { maxL = lB; brightRgb = sB; }
    float cubL = dot(straightRgb, kLum);
    float gradL = max(length(vec2(dFdx(cubL), dFdy(cubL))), 1e-5);
    float texelGradL = gradL / max(texelsPerPx, 1e-5);
    float crispL = smoothstep(0.22, 0.50, maxL - minL) * smoothstep(0.14, 0.36, texelGradL) * smoothstep(0.65, 0.95, lo5.a) * zoomBlend;
    float aaL = clamp(0.5 + (cubL - 0.5 * (minL + maxL)) / max(gradL * 1.22, 1e-4), 0.0, 1.0);
    vec3 finalRgb = mix(straightRgb, mix(darkRgb, brightRgb, aaL), crispL * 0.92);
    return vec4(finalRgb * finalA, finalA);
}

mediump vec4 sampleSurfaceTex(int tier, int slice, vec2 uv) {
    if (tier >= 5) {
        float yRaw = texture(u_dynTex0, uv).r;
        vec2 uvRaw = texture(u_maskDynTex, uv).rg;
        float u = uvRaw.x - 0.5;
        float v = uvRaw.y - 0.5;
        if (tier == 6) {
            return vec4(clamp(vec3(yRaw + 1.5748 * v, yRaw - 0.187324 * u - 0.468124 * v, yRaw + 1.8556 * u), 0.0, 1.0), 1.0);
        }
        float y = (yRaw - 0.0627451) * 1.1643836;
        if (tier == 7) {
            return vec4(clamp(vec3(y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u), 0.0, 1.0), 1.0);
        }
        return vec4(clamp(vec3(y + 1.792741 * v, y - 0.213249 * u - 0.532909 * v, y + 2.112402 * u), 0.0, 1.0), 1.0);
    }
    return sampleSurfaceSuperRes(tier, slice, uv, u_uvClamp, false);
}

mediump vec4 sampleMaskDynTex(int tier, int slice, vec2 uv) {
    return sampleSurfaceSuperRes(tier, slice, uv, vec4(0.0, 0.0, 1.0, 1.0), true);
}

float evalMaskStops(int sBeg, int sCnt, float tRaw, bool rep, float fw) {
    if (sCnt <= 0) return 1.0;
    if (sCnt == 1) return u_maskStops[sBeg].y;
    float tFirst = u_maskStops[sBeg].x;
    float tLast  = u_maskStops[sBeg + sCnt - 1].x;
    float t = tRaw;
    if (rep) {
        float span = tLast - tFirst;
        t = (span > 1e-5) ? (tFirst + mod(t - tFirst, span)) : tLast;
    }
    if (t <= tFirst) return u_maskStops[sBeg].y;
    if (t >= tLast)  return u_maskStops[sBeg + sCnt - 1].y;
    float res = u_maskStops[sBeg + sCnt - 1].y;
    for (int k = 0; k < 31; ++k) {
        if (k + 1 >= sCnt) break;
        vec2 a = u_maskStops[sBeg + k];
        vec2 b = u_maskStops[sBeg + k + 1];
        if (t >= a.x && t <= b.x) {
            float d = b.x - a.x;
            float w = max(d, max(fw, 1e-5));
            float edge0 = a.x + 0.5 * (d - w);
            float f = clamp((t - edge0) / w, 0.0, 1.0);
            res = mix(a.y, b.y, f);
            break;
        }
    }
    return res;
}

float evalCssMask() {
    vec2 dp = max(fwidth(v_localPos), vec2(1e-4));
    float acc = 0.0;
    for (int li = 0; li < 4; ++li) {
        if (li >= u_maskCount) break;
        int meta = int(u_maskDesc0[li].x + 0.5);
        int kind = meta & 7;
        bool repGrad = ((meta >> 3) & 1) != 0;
        int repTile = (meta >> 4) & 3;
        int mMode = (meta >> 6) & 3;
        bool hasExplicitSize = ((meta >> 8) & 1) != 0;

        vec4 mBox = u_maskBox[li];
        vec2 mp = v_localPos - mBox.xy;
        bool inside = true;
        if (hasExplicitSize || kind == 4) {
            if (repTile == 1) {
                inside = (mp.x >= 0.0 && mp.x <= mBox.z && mp.y >= 0.0 && mp.y <= mBox.w);
            } else if (repTile == 2) {
                inside = (mp.y >= 0.0 && mp.y <= mBox.w);
                mp.x = mod(mp.x, max(mBox.z, 1e-4));
            } else if (repTile == 3) {
                inside = (mp.x >= 0.0 && mp.x <= mBox.z);
                mp.y = mod(mp.y, max(mBox.w, 1e-4));
            } else {
                mp = mod(mp, max(mBox.zw, vec2(1e-4)));
            }
        }
        vec4 g = u_maskGeom[li];
        float layerA = 0.0;
        if (kind == 4) {
            vec2 nuv = mp / max(mBox.zw, vec2(1e-4));
            vec2 tuv = clamp(mix(g.xy, g.zw, nuv), vec2(0.0), vec2(1.0));
            mediump vec4 tc = sampleMaskDynTex(u_maskTexMeta.y, u_maskTexMeta.z, tuv);
            if (inside && u_maskTexMeta.x != 0 && li == u_maskTexMeta.w) {
                layerA = (mMode == 2) ? (dot(tc.rgb, vec3(0.2126, 0.7152, 0.0722)) * tc.a) : tc.a;
            }
        } else {
            int sBeg = int(u_maskDesc0[li].y + 0.5);
            int sCnt = int(u_maskDesc0[li].z + 0.5);
            float t = 0.0;
            float fw = 0.002;
            if (kind == 1) {
                t = dot(mp - g.xy, g.zw);
                fw = max(length(g.zw * dp), 1e-5);
            } else if (kind == 2) {
                vec2 d = (mp - g.xy) * g.zw;
                t = length(d);
                vec2 gradT = (t > 1e-5) ? (abs(d) / t) * g.zw : g.zw;
                fw = max(length(gradT * dp), 1e-5);
            } else if (kind == 3) {
                vec2 d = mp - g.xy;
                float ang = atan(d.x, -d.y) - g.z;
                t = fract(ang / 6.28318530718);
                fw = max(length(dp) / (6.28318530718 * max(length(d), 1.0)), 1e-5);
            }
            if (inside) {
                layerA = evalMaskStops(sBeg, sCnt, t, repGrad, fw);
            }
        }
        acc = 1.0 - (1.0 - acc) * (1.0 - clamp(layerA, 0.0, 1.0));
    }
    return acc;
}

float sdRoundBox4(vec2 p, vec2 b, vec4 r4) {
    vec2 rr = (p.x > 0.0) ? r4.xy : r4.zw;
    float r = (p.y > 0.0) ? rr.y : rr.x;
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float gaussCdf(float d, float blur) {
    if (blur <= 0.25) return clamp(0.5 - d, 0.0, 1.0);
    float sigma = max(blur * 0.5, 0.25);
    float x = clamp(-d / (1.41421356 * sigma), -6.0, 6.0);
    float g = 0.79788456 * (x + 0.044715 * x * x * x);
    return clamp(0.5 + 0.5 * tanh(g), 0.0, 1.0);
}

void main() {
    vec2 halfB = 0.5 * v_boxPx;
    vec2 p = v_localPos - halfB;
    float dBox = sdRoundBox4(p, halfB, u_radii);
    float fillCov = clamp(0.5 - dBox, 0.0, 1.0);

    vec4 body = u_fillCol;
    if (u_texMeta.x != 0) {
        vec2 fitSz = max(u_fitBox.zw - u_fitBox.xy, vec2(0.0001));
        vec2 inFit = (v_boxUv - u_fitBox.xy) / fitSz;
        if (inFit.x >= 0.0 && inFit.x <= 1.0 && inFit.y >= 0.0 && inFit.y <= 1.0) {
            vec2 uv = clamp(v_texUv, u_uvClamp.xy, u_uvClamp.zw);
            mediump vec4 raw = sampleSurfaceTex(u_texMeta.y, u_texMeta.z, uv);
            body = vec4(raw.rgb * u_fillCol.rgb, raw.a) * u_fillCol.a;
        } else {
            body = vec4(0.0);
        }
    }

    float bw = u_edgeParams.x;
    int bStyle = int(u_edgeParams.y + 0.5);
    bool isInset = (u_edgeParams.z > 0.5);
    int clipKind = int(u_edgeParams.w + 0.5);

    if (isInset && u_shadCol.a > 0.0005) {
        float sSp = u_shadGeom.w;
        vec4 rIn = max(u_radii - vec4(sSp), vec4(0.0));
        float dIn = sdRoundBox4(p - u_shadGeom.xy, max(vec2(0.0), halfB - vec2(sSp)), rIn);
        float inCov = 1.0 - gaussCdf(dIn, u_shadGeom.z);
        vec4 sCol = u_shadCol * inCov;
        body = sCol + body * (1.0 - sCol.a);
    }

    float borderMask = 0.0;
    if (bw > 0.0 && bStyle > 0 && u_borderCol.a > 0.0005) {
        borderMask = max(0.0, fillCov - clamp(0.5 - (dBox + bw), 0.0, 1.0));
        if (bStyle >= 2 && borderMask > 0.001) {
            float w = v_boxPx.x, h = v_boxPx.y;
            float rTL = u_radii.z, rTR = u_radii.x, rBR = u_radii.y, rBL = u_radii.w;
            vec2 q = v_localPos;
            float perim = 0.0;
            if (q.y < rTL && q.x < rTL) {
                perim = rTL * atan(rTL - q.y, rTL - q.x);
            } else if (q.x <= w - rTR && q.y <= 0.5 * h) {
                perim = 1.5707963 * rTL + (q.x - rTL);
            } else if (q.y < rTR && q.x > w - rTR) {
                perim = 1.5707963 * rTL + max(0.0, w - rTL - rTR) + rTR * atan(q.x - (w - rTR), rTR - q.y);
            } else if (q.y <= h - rBR && q.x >= 0.5 * w) {
                perim = 1.5707963 * (rTL + rTR) + max(0.0, w - rTL - rTR) + (q.y - rTR);
            } else if (q.y > h - rBR && q.x > w - rBR) {
                perim = 1.5707963 * (rTL + rTR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + rBR * atan(q.y - (h - rBR), q.x - (w - rBR));
            } else if (q.x >= rBL && q.y > 0.5 * h) {
                perim = 1.5707963 * (rTL + rTR + rBR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + ((w - rBR) - q.x);
            } else if (q.y > h - rBL && q.x < rBL) {
                perim = 1.5707963 * (rTL + rTR + rBR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + max(0.0, w - rBR - rBL) + rBL * atan(rBL - q.x, q.y - (h - rBL));
            } else {
                perim = 1.5707963 * (rTL + rTR + rBR + rBL) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + max(0.0, w - rBR - rBL) + ((h - rBL) - q.y);
            }
            if (bStyle == 2) {
                float period = max(4.0, bw * 4.0);
                float dashLen = bw * 2.4;
                float ph = mod(perim, period);
                borderMask *= clamp(min(ph, dashLen - ph) + 0.5, 0.0, 1.0);
            } else {
                float period = max(3.0, bw * 2.1);
                float cell = mod(perim, period) - period * 0.5;
                float dotD = length(vec2(cell, dBox + bw * 0.5)) - bw * 0.48;
                borderMask = clamp(0.5 - dotD, 0.0, 1.0) * fillCov;
            }
        }
    }

    vec4 bCol = u_borderCol * borderMask;
    vec4 boxCol = bCol + (body * fillCov) * (1.0 - bCol.a);
    vec4 total = boxCol;

    if (!isInset && u_shadCol.a > 0.0005) {
        float sSp = u_shadGeom.w;
        vec4 rOut = vec4(
            (u_radii.x > 0.0) ? max(0.0, u_radii.x + sSp) : 0.0,
            (u_radii.y > 0.0) ? max(0.0, u_radii.y + sSp) : 0.0,
            (u_radii.z > 0.0) ? max(0.0, u_radii.z + sSp) : 0.0,
            (u_radii.w > 0.0) ? max(0.0, u_radii.w + sSp) : 0.0
        );
        float dOut = sdRoundBox4(p - u_shadGeom.xy, max(vec2(0.0), halfB + vec2(sSp)), rOut);
        float outCov = gaussCdf(dOut, u_shadGeom.z) * (1.0 - fillCov);
        total = boxCol + (u_shadCol * outCov);
    }

    if (clipKind > 0) {
        float dClip = 0.0;
        if (clipKind == 1) {
            vec2 ctr = u_clipGeom.xy * v_boxPx;
            float rad = (u_clipGeom.z >= 0.0) ? u_clipGeom.z : (0.5 * min(v_boxPx.x, v_boxPx.y));
            dClip = length(v_localPos - ctr) - rad;
        } else if (clipKind == 2) {
            vec2 rad = vec2(
                (u_clipGeom.x >= 0.0) ? u_clipGeom.x : 0.5 * v_boxPx.x,
                (u_clipGeom.y >= 0.0) ? u_clipGeom.y : 0.5 * v_boxPx.y);
            vec2 ctr = u_clipGeom.zw * v_boxPx;
            vec2 ep = (v_localPos - ctr) / max(rad, vec2(1e-4));
            float k0 = length(ep);
            float k1 = length(ep / max(rad, vec2(1e-4)));
            dClip = (k1 > 1e-5) ? (k0 * (k0 - 1.0) / k1) : -min(rad.x, rad.y);
        } else {
            vec2 iMin = vec2(u_clipGeom.w, u_clipGeom.x);
            vec2 iMax = v_boxPx - vec2(u_clipGeom.y, u_clipGeom.z);
            vec2 iHalf = max(vec2(0.0), 0.5 * (iMax - iMin));
            vec2 iCtr = 0.5 * (iMin + iMax);
            float ir = min(max(0.0, u_clipExtra.x), min(iHalf.x, iHalf.y));
            dClip = sdRoundBox4(v_localPos - iCtr, iHalf, vec4(ir));
        }
        total *= clamp(0.5 - dClip, 0.0, 1.0);
    }
    if (u_maskCount > 0) {
        total *= evalCssMask();
    }
    if (u_mix != 0) {
        float m = total.a;
        if (m <= 0.0) {
            if (u_mix == 3) {
                outColor = vec4(0.0);
                return;
            }
            discard;
        }
        highp ivec2 frag = ivec2(gl_FragCoord.xy);
        highp ivec2 fSz = textureSize(u_mixF, 0);
        highp ivec2 fCoord = clamp(frag - u_mixOff.xy, ivec2(0), fSz - ivec2(1));
        vec4 F = texelFetch(u_mixF, fCoord, 0);
        if (u_mix == 1) {
            highp ivec2 bSz = textureSize(u_mixB, 0);
            highp ivec2 bCoord = clamp(ivec2(frag.x - u_mixOff.z, u_mixOff.w - frag.y), ivec2(0), bSz - ivec2(1));
            vec4 B = texelFetch(u_mixB, bCoord, 0);
            outColor = mix(B, F, m);
        } else {
            outColor = F * m;
        }
        return;
    }
    outColor = total;
}
)";
        // Dedicated Instanced CSS Surface SDF Shaders (Đòn 3: 192B GpuSurfBlock in 64KB 4-Page UBO Binding 2, 0 glUniform* per card!)
        static const char *kCssSurfaceInstVS = R"(#version 300 es
precision highp float;
layout(std140) uniform SurfBlocks {
    uvec4 u_surf[1020]; // 85 cards * 12 uvec4 = 16,320B <= 16,384B page
};
uniform vec4 u_vp; // (vpW, vpH, 2.0 / vpW, -2.0 / vpH)
uniform uint u_baseSurfIdx;
out vec2 v_localPos;
out vec2 v_boxUv;
out vec2 v_texUv;
flat out vec2 v_boxPx;
flat out uint v_surfBase;
void main() {
    uint base = (u_baseSurfIdx + uint(gl_InstanceID)) * 12u;
    v_surfBase = base;
    vec4 boxN    = uintBitsToFloat(u_surf[base + 0u]);
    vec4 pivRotZ = uintBitsToFloat(u_surf[base + 1u]);
    vec4 pad     = uintBitsToFloat(u_surf[base + 2u]);
    vec4 fitBox  = uintBitsToFloat(u_surf[base + 4u]);
    vec4 fitUv   = uintBitsToFloat(u_surf[base + 5u]);
    vec2 corner  = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec2 boxOriginPx = boxN.xy * u_vp.xy;
    vec2 boxSizePx   = boxN.zw * u_vp.xy;
    v_boxPx = boxSizePx;
    vec2 lp = mix(-pad.xy, boxSizePx + pad.zw, corner);
    v_localPos = lp;
    vec2 bn = lp / max(boxSizePx, vec2(0.0001));
    v_boxUv = bn;
    vec2 fitSize = max(fitBox.zw - fitBox.xy, vec2(0.0001));
    v_texUv = mix(fitUv.xy, fitUv.zw, (bn - fitBox.xy) / fitSize);
    vec2 pivPx = pivRotZ.xy * u_vp.xy;
    vec2 rel = boxOriginPx + lp - pivPx;
    float c = cos(pivRotZ.z);
    float s = sin(pivRotZ.z);
    vec2 wp = vec2(rel.x * c - rel.y * s, rel.x * s + rel.y * c) + pivPx;
    float yBias = (u_vp.w > 0.0) ? -1.0 : 1.0;
    gl_Position = vec4(wp.x * u_vp.z - 1.0, wp.y * u_vp.w + yBias, pivRotZ.w, 1.0);
}
)";
        static const char *kCssSurfaceInstFS = R"(#version 300 es
precision highp float;
layout(std140) uniform SurfBlocks {
    uvec4 u_surf[1020];
};
in vec2 v_localPos;
in vec2 v_boxUv;
in vec2 v_texUv;
flat in vec2 v_boxPx;
flat in uint v_surfBase;
uniform highp sampler2DArray u_texArr0;
uniform highp sampler2DArray u_texArr1;
uniform highp sampler2DArray u_texArr2;
uniform highp sampler2DArray u_texArr3;
uniform sampler2D u_dynTex0;
out mediump vec4 outColor;

float sdRoundBox4(vec2 p, vec2 b, vec4 r) {
    r.xy = (p.x > 0.0) ? r.xy : r.zw;
    r.x  = (p.y > 0.0) ? r.y  : r.x;
    vec2 q = abs(p) - b + r.x;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r.x;
}
float gaussCdf(float d, float blur) {
    if (blur <= 0.25) return clamp(0.5 - d, 0.0, 1.0);
    float sigma = max(blur * 0.5, 0.25);
    float x = clamp(-d / (1.41421356 * sigma), -6.0, 6.0);
    float g = 0.79788456 * (x + 0.044715 * x * x * x);
    return clamp(0.5 + 0.5 * tanh(g), 0.0, 1.0);
}
vec2 getInstTexDims(int tier) {
    if (tier < 4) {
        if (tier == 0) return vec2(textureSize(u_texArr0, 0).xy);
        if (tier == 1) return vec2(textureSize(u_texArr1, 0).xy);
        if (tier == 2) return vec2(textureSize(u_texArr2, 0).xy);
        return vec2(textureSize(u_texArr3, 0).xy);
    }
    return vec2(textureSize(u_dynTex0, 0));
}
mediump vec4 sampleInstRawLod0(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return textureLod(u_texArr0, tc, 0.0);
        if (tier == 1) return textureLod(u_texArr1, tc, 0.0);
        if (tier == 2) return textureLod(u_texArr2, tc, 0.0);
        return textureLod(u_texArr3, tc, 0.0);
    }
    return textureLod(u_dynTex0, uv, 0.0);
}
mediump vec4 sampleInstSuperRes(int tier, int slice, vec2 uv, vec4 uvClamp) {
    vec2 texDims = getInstTexDims(tier);
    vec2 texelPos = uv * texDims;
    float texelsPerPx = max(length(dFdx(texelPos)), length(dFdy(texelPos)));
    if (texelsPerPx >= 0.90) {
        if (tier < 4) {
            vec3 tc = vec3(uv, float(slice));
            if (tier == 0) return texture(u_texArr0, tc);
            if (tier == 1) return texture(u_texArr1, tc);
            if (tier == 2) return texture(u_texArr2, tc);
            return texture(u_texArr3, tc);
        }
        return texture(u_dynTex0, uv);
    }
    vec2 invDims = 1.0 / texDims;
    vec2 t = texelPos - 0.5;
    vec2 f = fract(t);
    vec2 tc = floor(t) + 0.5;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f2 * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 o12 = w2 / max(w12, vec2(1e-5));
    vec2 p0  = clamp((tc - 1.0) * invDims, uvClamp.xy, uvClamp.zw);
    vec2 p3  = clamp((tc + 2.0) * invDims, uvClamp.xy, uvClamp.zw);
    vec2 p12 = clamp((tc + o12) * invDims, uvClamp.xy, uvClamp.zw);
    vec4 tC = sampleInstRawLod0(tier, slice, p12);
    vec4 tL = sampleInstRawLod0(tier, slice, vec2(p0.x, p12.y));
    vec4 tR = sampleInstRawLod0(tier, slice, vec2(p3.x, p12.y));
    vec4 tT = sampleInstRawLod0(tier, slice, vec2(p12.x, p0.y));
    vec4 tB = sampleInstRawLod0(tier, slice, vec2(p12.x, p3.y));
    float wc = w12.x * w12.y;
    float wl = w0.x * w12.y;
    float wr = w3.x * w12.y;
    float wt = w12.x * w0.y;
    float wb = w12.x * w3.y;
    vec4 cub = (tC * wc + tL * wl + tR * wr + tT * wt + tB * wb) / (wc + wl + wr + wt + wb);
    vec4 lo5 = min(tC, min(min(tL, tR), min(tT, tB)));
    vec4 hi5 = max(tC, max(max(tL, tR), max(tT, tB)));
    cub = clamp(cub, lo5, hi5);
    float zoomBlend = smoothstep(0.82, 0.40, texelsPerPx);
    float gradA = max(length(vec2(dFdx(cub.a), dFdy(cub.a))), 1e-5);
    float texelGradA = gradA / max(texelsPerPx, 1e-5);
    float crispA = smoothstep(0.10, 0.30, texelGradA) * zoomBlend;
    float aaAlpha = clamp(0.5 + (cub.a - 0.5) / max(gradA * 1.12, 1e-4), 0.0, 1.0);
    float finalA = mix(cub.a, aaAlpha, crispA);
    vec3 straightRgb = clamp(cub.rgb / max(cub.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sC = clamp(tC.rgb / max(tC.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sL = clamp(tL.rgb / max(tL.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sR = clamp(tR.rgb / max(tR.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sT = clamp(tT.rgb / max(tT.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sB = clamp(tB.rgb / max(tB.a, 1e-4), vec3(0.0), vec3(1.0));
    const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
    float lC = dot(sC, kLum), lL = dot(sL, kLum), lR = dot(sR, kLum), lT = dot(sT, kLum), lB = dot(sB, kLum);
    vec3 darkRgb = sC; float minL = lC;
    vec3 brightRgb = sC; float maxL = lC;
    if (lL < minL) { minL = lL; darkRgb = sL; } if (lL > maxL) { maxL = lL; brightRgb = sL; }
    if (lR < minL) { minL = lR; darkRgb = sR; } if (lR > maxL) { maxL = lR; brightRgb = sR; }
    if (lT < minL) { minL = lT; darkRgb = sT; } if (lT > maxL) { maxL = lT; brightRgb = sT; }
    if (lB < minL) { minL = lB; darkRgb = sB; } if (lB > maxL) { maxL = lB; brightRgb = sB; }
    float cubL = dot(straightRgb, kLum);
    float gradL = max(length(vec2(dFdx(cubL), dFdy(cubL))), 1e-5);
    float texelGradL = gradL / max(texelsPerPx, 1e-5);
    float crispL = smoothstep(0.22, 0.50, maxL - minL) * smoothstep(0.14, 0.36, texelGradL) * smoothstep(0.65, 0.95, lo5.a) * zoomBlend;
    float aaL = clamp(0.5 + (cubL - 0.5 * (minL + maxL)) / max(gradL * 1.22, 1e-4), 0.0, 1.0);
    vec3 finalRgb = mix(straightRgb, mix(darkRgb, brightRgb, aaL), crispL * 0.92);
    return vec4(finalRgb * finalA, finalA);
}
void main() {
    uint b = v_surfBase;
    vec4 radii    = uintBitsToFloat(u_surf[b + 3u]);
    vec4 fitBox   = uintBitsToFloat(u_surf[b + 4u]);
    vec4 uvClamp  = uintBitsToFloat(u_surf[b + 6u]);
    vec4 shadGeom = uintBitsToFloat(u_surf[b + 7u]);
    vec4 clipGeom = uintBitsToFloat(u_surf[b + 8u]);
    uvec4 w9      = u_surf[b + 9u];
    uvec4 w10     = u_surf[b + 10u];
    uvec4 w11     = u_surf[b + 11u];
    float clipP4  = uintBitsToFloat(w9.x);
    float bw      = uintBitsToFloat(w9.y);
    uint tMeta    = w9.z;
    uint fPack    = w9.w;
    bool hasTex   = (tMeta & 1u) != 0u;
    int texTier   = int((tMeta >> 1u) & 7u);
    int texSlice  = int((tMeta >> 4u) & 4095u);
    int bStyle    = int(fPack & 3u);
    bool isInset  = ((fPack >> 2u) & 1u) != 0u;
    int clipKind  = int((fPack >> 3u) & 3u);
    vec4 fillCol   = vec4(unpackHalf2x16(w10.x), unpackHalf2x16(w10.y));
    vec4 borderCol = vec4(unpackHalf2x16(w10.z), unpackHalf2x16(w10.w));
    vec4 shadCol   = vec4(unpackHalf2x16(w11.x), unpackHalf2x16(w11.y));

    vec2 halfB = 0.5 * v_boxPx;
    vec2 p = v_localPos - halfB;
    float dBox = sdRoundBox4(p, halfB, radii);
    float fillCov = clamp(0.5 - dBox, 0.0, 1.0);

    vec4 body = fillCol;
    if (hasTex) {
        vec2 fitSz = max(fitBox.zw - fitBox.xy, vec2(0.0001));
        vec2 inFit = (v_boxUv - fitBox.xy) / fitSz;
        if (inFit.x >= 0.0 && inFit.x <= 1.0 && inFit.y >= 0.0 && inFit.y <= 1.0) {
            vec2 uv = clamp(v_texUv, uvClamp.xy, uvClamp.zw);
            mediump vec4 raw = sampleInstSuperRes(texTier, texSlice, uv, uvClamp);
            body = vec4(raw.rgb * fillCol.rgb, raw.a) * fillCol.a;
        } else {
            body = vec4(0.0);
        }
    }
    if (isInset && shadCol.a > 0.0005) {
        float sSp = shadGeom.w;
        vec4 rIn = max(radii - vec4(sSp), vec4(0.0));
        float dIn = sdRoundBox4(p - shadGeom.xy, max(vec2(0.0), halfB - vec2(sSp)), rIn);
        float inCov = 1.0 - gaussCdf(dIn, shadGeom.z);
        vec4 sCol = shadCol * inCov;
        body = sCol + body * (1.0 - sCol.a);
    }
    float borderMask = 0.0;
    if (bw > 0.0 && bStyle > 0 && borderCol.a > 0.0005) {
        borderMask = max(0.0, fillCov - clamp(0.5 - (dBox + bw), 0.0, 1.0));
        if (bStyle >= 2 && borderMask > 0.001) {
            float w = v_boxPx.x, h = v_boxPx.y;
            float rTL = radii.z, rTR = radii.x, rBR = radii.y, rBL = radii.w;
            vec2 q = v_localPos;
            float perim = 0.0;
            if (q.y < rTL && q.x < rTL) {
                perim = rTL * atan(rTL - q.y, rTL - q.x);
            } else if (q.x <= w - rTR && q.y <= 0.5 * h) {
                perim = 1.5707963 * rTL + (q.x - rTL);
            } else if (q.y < rTR && q.x > w - rTR) {
                perim = 1.5707963 * rTL + max(0.0, w - rTL - rTR) + rTR * atan(q.x - (w - rTR), rTR - q.y);
            } else if (q.y <= h - rBR && q.x >= 0.5 * w) {
                perim = 1.5707963 * (rTL + rTR) + max(0.0, w - rTL - rTR) + (q.y - rTR);
            } else if (q.y > h - rBR && q.x > w - rBR) {
                perim = 1.5707963 * (rTL + rTR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + rBR * atan(q.y - (h - rBR), q.x - (w - rBR));
            } else if (q.x >= rBL && q.y >= 0.5 * h) {
                perim = 1.5707963 * (rTL + rTR + rBR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + (w - rBR - q.x);
            } else if (q.y > h - rBL && q.x < rBL) {
                perim = 1.5707963 * (rTL + rTR + rBR) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + max(0.0, w - rBL - rBR) + rBL * atan(rBL - q.x, q.y - (h - rBL));
            } else {
                perim = 1.5707963 * (rTL + rTR + rBR + rBL) + max(0.0, w - rTL - rTR) + max(0.0, h - rTR - rBR) + max(0.0, w - rBL - rBR) + (h - rBL - q.y);
            }
            if (bStyle == 2) {
                float period = max(4.0, bw * 4.0);
                float dashLen = bw * 2.4;
                float ph = mod(perim, period);
                borderMask *= clamp(min(ph, dashLen - ph) + 0.5, 0.0, 1.0);
            } else {
                float period = max(3.0, bw * 2.1);
                float cell = mod(perim, period) - period * 0.5;
                float dotD = length(vec2(cell, dBox + bw * 0.5)) - bw * 0.48;
                borderMask = clamp(0.5 - dotD, 0.0, 1.0) * fillCov;
            }
        }
    }
    vec4 bCol = borderCol * borderMask;
    vec4 boxCol = bCol + (body * fillCov) * (1.0 - bCol.a);
    vec4 total = boxCol;
    if (!isInset && shadCol.a > 0.0005) {
        float sSp = shadGeom.w;
        vec4 rOut = vec4(
            (radii.x > 0.0) ? max(0.0, radii.x + sSp) : 0.0,
            (radii.y > 0.0) ? max(0.0, radii.y + sSp) : 0.0,
            (radii.z > 0.0) ? max(0.0, radii.z + sSp) : 0.0,
            (radii.w > 0.0) ? max(0.0, radii.w + sSp) : 0.0);
        float dOut = sdRoundBox4(p - shadGeom.xy, max(vec2(0.0), halfB + vec2(sSp)), rOut);
        float outCov = gaussCdf(dOut, shadGeom.z) * (1.0 - fillCov);
        total = boxCol + (shadCol * outCov);
    }
    if (clipKind > 0) {
        float dClip = 0.0;
        if (clipKind == 1) {
            vec2 ctr = clipGeom.xy * v_boxPx;
            float rad = (clipGeom.z >= 0.0) ? clipGeom.z : (0.5 * min(v_boxPx.x, v_boxPx.y));
            dClip = length(v_localPos - ctr) - rad;
        } else if (clipKind == 2) {
            vec2 rad = vec2(
                (clipGeom.x >= 0.0) ? clipGeom.x : 0.5 * v_boxPx.x,
                (clipGeom.y >= 0.0) ? clipGeom.y : 0.5 * v_boxPx.y);
            vec2 ctr = clipGeom.zw * v_boxPx;
            vec2 ep = (v_localPos - ctr) / max(rad, vec2(1e-4));
            float k0 = length(ep);
            float k1 = length(ep / max(rad, vec2(1e-4)));
            dClip = (k1 > 1e-5) ? (k0 * (k0 - 1.0) / k1) : -min(rad.x, rad.y);
        } else {
            vec2 iMin = vec2(clipGeom.w, clipGeom.x);
            vec2 iMax = v_boxPx - vec2(clipGeom.y, clipGeom.z);
            vec2 iHalf = max(vec2(0.0), 0.5 * (iMax - iMin));
            vec2 iCtr = 0.5 * (iMin + iMax);
            float ir = min(max(0.0, clipP4), min(iHalf.x, iHalf.y));
            dClip = sdRoundBox4(v_localPos - iCtr, iHalf, vec4(ir));
        }
        total *= clamp(0.5 - dClip, 0.0, 1.0);
    }
    outColor = total;
}
)";

        static inline void compute_surface_shadow_pad(
            const Surface& sf, float& outL, float& outT, float& outR, float& outB, float unitScale = 1.0f) noexcept
        {
            outL = outT = outR = outB = 0.0f;
            if (!sf.get_value<bool, surf::bit::HAS_SHADOW, 1>() ||
                sf.get_value<bool, surf::bit::SHADOW_IN, 1>()) return;
            const u32 sc = sf.get_value<u32, surf::reg::SHADOW_COLOR>();
            if ((sc >> 24) == 0u) return;
            const float ox = sf.get_value<float, surf::reg::SHADOW_OFF_X>() * unitScale;
            const float oy = sf.get_value<float, surf::reg::SHADOW_OFF_Y>() * unitScale;
            const float bl = max(0.0f, sf.get_value<float, surf::reg::SHADOW_BLUR>() * unitScale);
            const float sp = sf.get_value<float, surf::reg::SHADOW_SPREAD>() * unitScale;
            const float ext = max(0.0f, sp + bl * 1.6f + 2.0f);
            outL = max(0.0f, ext - ox);
            outR = max(0.0f, ext + ox);
            outT = max(0.0f, ext - oy);
            outB = max(0.0f, ext + oy);
        }

        static const char *kGroupCompVS = R"(#version 300 es
precision highp float;
uniform vec4 u_srcRect;
uniform vec4 u_affine0;
uniform vec4 u_affine1;
uniform vec2 u_dstOrigin;
out highp vec2 v_uv;
out highp vec2 v_localPx;
void main() {
    vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec2 lp = u_srcRect.xy + corner * u_srcRect.zw;
    v_localPx = lp;
    v_uv = vec2(corner.x, 1.0 - corner.y);
    vec2 wp = vec2(u_affine0.x * lp.x + u_affine0.z * lp.y + u_affine1.x,
                   u_affine0.y * lp.x + u_affine0.w * lp.y + u_affine1.y);
    vec2 dp = wp - u_dstOrigin;
    gl_Position = vec4(dp.x * u_affine1.z - 1.0, 1.0 + dp.y * u_affine1.w, 0.0, 1.0);
}
)";
        static const char *kGroupCompFS = R"(#version 300 es
precision mediump float;
uniform sampler2D u_tex;
uniform highp vec4 u_grpClipRect;
uniform highp vec4 u_grpMod;
in highp vec2 v_uv;
in highp vec2 v_localPx;
out vec4 outColor;
vec4 sampleGroupSuperRes(highp vec2 uv) {
    highp vec2 texDims = vec2(textureSize(u_tex, 0));
    highp vec2 texelPos = uv * texDims;
    highp float texelsPerPx = max(length(dFdx(texelPos)), length(dFdy(texelPos)));
    if (texelsPerPx >= 0.90) {
        return texture(u_tex, uv);
    }
    highp vec2 invDims = 1.0 / texDims;
    highp vec2 t = texelPos - 0.5;
    highp vec2 f = fract(t);
    highp vec2 tc = floor(t) + 0.5;
    highp vec2 f2 = f * f;
    highp vec2 f3 = f2 * f;
    highp vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    highp vec2 w1 = 1.0 + f2 * (-2.5 + 1.5 * f);
    highp vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    highp vec2 w3 = f2 * (-0.5 + 0.5 * f);
    highp vec2 w12 = w1 + w2;
    highp vec2 o12 = w2 / max(w12, vec2(1e-5));
    highp vec2 p0  = (tc - 1.0) * invDims;
    highp vec2 p3  = (tc + 2.0) * invDims;
    highp vec2 p12 = (tc + o12) * invDims;
    vec4 tC = textureLod(u_tex, p12, 0.0);
    vec4 tL = textureLod(u_tex, vec2(p0.x, p12.y), 0.0);
    vec4 tR = textureLod(u_tex, vec2(p3.x, p12.y), 0.0);
    vec4 tT = textureLod(u_tex, vec2(p12.x, p0.y), 0.0);
    vec4 tB = textureLod(u_tex, vec2(p12.x, p3.y), 0.0);
    float wc = w12.x * w12.y;
    float wl = w0.x * w12.y;
    float wr = w3.x * w12.y;
    float wt = w12.x * w0.y;
    float wb = w12.x * w3.y;
    vec4 cub = (tC * wc + tL * wl + tR * wr + tT * wt + tB * wb) / (wc + wl + wr + wt + wb);
    vec4 lo5 = min(tC, min(min(tL, tR), min(tT, tB)));
    vec4 hi5 = max(tC, max(max(tL, tR), max(tT, tB)));
    cub = clamp(cub, lo5, hi5);
    highp float zoomBlend = smoothstep(0.82, 0.40, texelsPerPx);
    highp float gradA = max(length(vec2(dFdx(cub.a), dFdy(cub.a))), 1e-5);
    highp float texelGradA = gradA / max(texelsPerPx, 1e-5);
    float crispA = smoothstep(0.10, 0.30, texelGradA) * zoomBlend;
    float aaAlpha = clamp(0.5 + (cub.a - 0.5) / max(gradA * 1.12, 1e-4), 0.0, 1.0);
    float finalA = mix(cub.a, aaAlpha, crispA);
    vec3 straightRgb = clamp(cub.rgb / max(cub.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sC = clamp(tC.rgb / max(tC.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sL = clamp(tL.rgb / max(tL.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sR = clamp(tR.rgb / max(tR.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sT = clamp(tT.rgb / max(tT.a, 1e-4), vec3(0.0), vec3(1.0));
    vec3 sB = clamp(tB.rgb / max(tB.a, 1e-4), vec3(0.0), vec3(1.0));
    const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
    float lC = dot(sC, kLum), lL = dot(sL, kLum), lR = dot(sR, kLum), lT = dot(sT, kLum), lB = dot(sB, kLum);
    vec3 darkRgb = sC; float minL = lC;
    vec3 brightRgb = sC; float maxL = lC;
    if (lL < minL) { minL = lL; darkRgb = sL; } if (lL > maxL) { maxL = lL; brightRgb = sL; }
    if (lR < minL) { minL = lR; darkRgb = sR; } if (lR > maxL) { maxL = lR; brightRgb = sR; }
    if (lT < minL) { minL = lT; darkRgb = sT; } if (lT > maxL) { maxL = lT; brightRgb = sT; }
    if (lB < minL) { minL = lB; darkRgb = sB; } if (lB > maxL) { maxL = lB; brightRgb = sB; }
    highp float cubL = dot(straightRgb, kLum);
    highp float gradL = max(length(vec2(dFdx(cubL), dFdy(cubL))), 1e-5);
    highp float texelGradL = gradL / max(texelsPerPx, 1e-5);
    float crispL = smoothstep(0.22, 0.50, maxL - minL) * smoothstep(0.14, 0.36, texelGradL) * smoothstep(0.65, 0.95, lo5.a) * zoomBlend;
    float aaL = clamp(0.5 + (cubL - 0.5 * (minL + maxL)) / max(gradL * 1.22, 1e-4), 0.0, 1.0);
    vec3 finalRgb = mix(straightRgb, mix(darkRgb, brightRgb, aaL), crispL * 0.92);
    return vec4(finalRgb * finalA, finalA);
}
void main() {
    vec4 col = sampleGroupSuperRes(v_uv);
    float mask = u_grpMod.x;
    if (u_grpMod.z > 0.5) {
        highp vec2 cHalf = 0.5 * (u_grpClipRect.zw - u_grpClipRect.xy);
        highp vec2 cCenter = 0.5 * (u_grpClipRect.xy + u_grpClipRect.zw);
        highp vec2 pRel = abs(v_localPx - cCenter);
        highp float r = (u_grpMod.z > 2.5) ? min(cHalf.x, cHalf.y) : min(u_grpMod.y, min(cHalf.x, cHalf.y));
        highp vec2 q = pRel - (cHalf - vec2(r));
        highp float dist = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
        highp float aaW = max(length(vec2(dFdx(dist), dFdy(dist))) * 0.75, 1e-4);
        mask *= (1.0 - smoothstep(-aaW, aaW, dist));
    }
    col *= mask;
    if (col.a <= 0.0004 && dot(col.rgb, col.rgb) <= 0.00001) discard;
    outColor = col;
}
)";

        struct alignas(64) ItemFxBatcher
        {
            MultiArray<effect::ItemFxInstance, effect::ITEM_BATCH_MAX_INSTANCES> instances;
            MultiArray<effect::ItemFxInstance, effect::ITEM_BATCH_MAX_INSTANCES> sortedInst_;
            MultiArray<float, effect::ITEM_BATCH_MAX_TAPE_VEC4 * 4u>             tape;
            MultiArray<effect::Plan, effect::PULL_MAX_ITEM_CHAINS>               plans[2];
            MultiArray<effect::PullItemFxDesc, effect::PULL_MAX_ITEM_CHAINS>     chains;
            MultiArray<u64, effect::PULL_MAX_ITEM_CHAINS>                        chainSpecKeys;
            MultiArray<u64, effect::PULL_MAX_ITEM_CHAINS>                        chainLastTapeHash;
            MultiArray<u32, effect::PULL_MAX_ITEM_CHAINS>                        chainLastTapeOff;
            MultiArray<u8,  effect::PULL_MAX_ITEM_CHAINS>                        chainHasSample;
            MultiArray<GLuint, 4>                                                dynTex;
            u32   instCount     = 0u;
            u32   chainCount    = 0u;
            u32   tapeCursor    = 0u;
            u32   dynTexCount   = 0u;
            u32   planBank      = 0u;
            u16   batchSpecMask  = 0u;
            bool  opaquePass     = false;
            bool  anySampleChain = false;
            Blend activeBlend    = Blend::Normal;

            template <typename Host> inline void set_hw_blend(Host& host, Blend op) noexcept
            {
                host.gpuState_.template set_blend<true>();
                const usize bi = static_cast<usize>(op);
                assert(bi < static_cast<usize>(Blend::Nb));
                const BlendFactors& bf = kBlendFactors[bi];
                host.gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
                activeBlend = op;
                host.activeBlend_ = op;
            }

            template <typename Host> inline void flush_draw_only(Host& host, GLuint whiteTex) noexcept
            {
                if (instCount == 0u) return;
#if defined(__EMSCRIPTEN__)
                const u32 targetW = host.gpuState_.currentViewportW;
                const u32 targetH = host.gpuState_.currentViewportH;
                assert(targetW > 0u && targetH > 0u);
                const GLuint texArrHandles[4] = {
                    static_cast<GLuint>(host.get_tex_array_handle(0u)),
                    static_cast<GLuint>(host.get_tex_array_handle(1u)),
                    static_cast<GLuint>(host.get_tex_array_handle(2u)),
                    static_cast<GLuint>(host.get_tex_array_handle(3u))
                };
                for (u32 d = dynTexCount; d < 4u; ++d) dynTex[d] = whiteTex;
                const Span<const float> tapeSpan(tape.data(), tapeCursor * 4u);

                // PHA 2 (A3): Phase-1 Early-Z Radix-Bucket Sorting by chainId (100% Bit-Exact via HW Depth Buffer!):
                // Collapses 4-way GPU Warp Divergence -> 0-switch single-chain specialized shaders + tight per-bucket tierMask
                // while preserving exact Front-to-Back order within every bucket for maximum Hi-Z rejection!
                if (opaquePass && chainCount > 1u && instCount >= 16u)
                {
                    auto& sortedInst = sortedInst_;
                    constexpr u32 kMaxBuckets = effect::PULL_MAX_ITEM_CHAINS + 1u;
                    MultiArray<u32, kMaxBuckets> counts{};
                    MultiArray<u32, kMaxBuckets> offsets{};
                    MultiArray<u32, kMaxBuckets> starts{};
                    MultiArray<u16, kMaxBuckets> bSpec{};
                    const u32 numBuckets = chainCount + 1u;
                    for (u32 b = 0u; b < numBuckets; ++b) { counts[b] = 0u; bSpec[b] = 0u; }

                    for (u32 i = 0u; i < instCount; ++i)
                    {
                        const u32 pm   = instances[i].packedMeta;
                        const u32 tier = (pm >> 12u) & 0x7u;
                        const u32 mode = (pm >> 15u) & 0x3u;
                        const u32 cid  = (pm >> 17u) & 0x1Fu;
                        assert(cid < numBuckets);
                        ++counts[cid];
                        bSpec[cid] |= static_cast<u16>(
                            ((mode != QUAD_MODE_COLOR) ? (1u << min<u32>(tier, 4u)) : 0u) |
                            ((mode == QUAD_MODE_COLOR) ? effect::ITEM_BATCH_SPEC_MODE_SOLID : 0u) |
                            effect::ITEM_BATCH_SPEC_OPAQUE_OUT);
                    }
                    u32 curOff = 0u;
                    for (u32 b = 0u; b < numBuckets; ++b)
                    {
                        starts[b]  = curOff;
                        offsets[b] = curOff;
                        curOff    += counts[b];
                    }
                    for (u32 i = 0u; i < instCount; ++i)
                    {
                        const u32 cid = (instances[i].packedMeta >> 17u) & 0x1Fu;
                        sortedInst[offsets[cid]++] = instances[i];
                    }

                    if (counts[0] > 0u)
                    {
                        host.fuseGpu_.run_item_batch_instanced(host.gpuState_, 
                            Span<const effect::PullItemFxDesc>(nullptr, 0u),
                            static_cast<u16>(bSpec[0] | effect::ITEM_BATCH_SPEC_HAS_PLAIN),
                            tapeSpan,
                            Span<const effect::ItemFxInstance>(sortedInst.data() + starts[0], counts[0]),
                            texArrHandles, dynTex.data(), targetW, targetH);
                    }
                    for (u32 b = 1u; b <= chainCount; ++b)
                    {
                        if (counts[b] == 0u) continue;
                        u16 mask = bSpec[b];
                        if (chainHasSample[b - 1u] != 0u) mask |= effect::ITEM_BATCH_SPEC_DYN_TEX;
                        host.fuseGpu_.run_item_batch_instanced(host.gpuState_, 
                            Span<const effect::PullItemFxDesc>(&chains[b - 1u], 1u),
                            mask,
                            tapeSpan,
                            Span<const effect::ItemFxInstance>(sortedInst.data() + starts[b], counts[b]),
                            texArrHandles, dynTex.data(), targetW, targetH);
                    }
                    instCount = 0u;
                    batchSpecMask = 0u;
                    return;
                }

                const u16 effMask = static_cast<u16>(
                    batchSpecMask |
                    (anySampleChain ? effect::ITEM_BATCH_SPEC_DYN_TEX : 0u) |
                    (opaquePass ? effect::ITEM_BATCH_SPEC_OPAQUE_OUT : 0u));
                host.fuseGpu_.run_item_batch_instanced(host.gpuState_, 
                    Span<const effect::PullItemFxDesc>(chains.data(), chainCount),
                    effMask,
                    tapeSpan,
                    Span<const effect::ItemFxInstance>(instances.data(), instCount),
                    texArrHandles,
                    dynTex.data(),
                    targetW,
                    targetH);
#else
                (void)whiteTex;
#endif
                instCount = 0u;
                batchSpecMask = 0u;
            }

            template <typename Host> inline void flush_and_reset(Host& host, GLuint whiteTex) noexcept
            {
                if (instCount > 0u)
                {
                    flush_draw_only(host, whiteTex);
                }
                if (chainCount > 0u)
                {
                    planBank ^= 1u;
                    chainCount = 0u;
                    tapeCursor = 0u;
                    dynTexCount = 0u;
                    anySampleChain = false;
                }
                if (!opaquePass && activeBlend != Blend::Normal)
                {
                    set_hw_blend(host, Blend::Normal);
                }
            }

            static inline u64 hash_tape_words(const float* data, u32 vec4Count) noexcept
            {
                const u32* w = reinterpret_cast<const u32*>(data);
                const u32 n = vec4Count * 4u;
                u64 h = 14695981039346656037ULL ^ static_cast<u64>(vec4Count);
                for (u32 i = 0u; i < n; ++i)
                {
                    h ^= static_cast<u64>(w[i]);
                    h *= 1099511628211ULL;
                }
                return h | static_cast<u64>(h == 0ULL);
            }

            template <typename Host> inline bool resolve_tex(Host& host, 
                u32 renderMode, u32 texId, bool needsDynSampler2D,
                u32& outTier, u32& outSlice,
                float& outUvScaleX, float& outUvScaleY, float& outHalfTexel
            ) noexcept
            {
                outTier = 4u;
                outSlice = 0u;
                outUvScaleX = 1.0f;
                outUvScaleY = 1.0f;
                outHalfTexel = 0.0f;
                if (renderMode == QUAD_MODE_COLOR || texId == 0u) return true;
                const Render::TexArrayRef* ta = host.lookup_texture_array(texId);
                if (ta != nullptr && ta->tier >= 5u) return false; // Planar Y+UV decoded via RGBA8 / kBatchFS
                if (!needsDynSampler2D && ta != nullptr && ta->is_array_slice())
                {
                    outTier      = ta->tier;
                    outSlice     = ta->slice;
                    outUvScaleX  = ta->uvScaleX;
                    outUvScaleY  = ta->uvScaleY;
                    outHalfTexel = 0.5f / static_cast<float>(Render::kTexArrayTierDim[ta->tier]);
                    return true;
                }
                for (u32 di = 0u; di < dynTexCount; ++di)
                {
                    if (dynTex[di] == texId)
                    {
                        outSlice = di;
                        return true;
                    }
                }
                if (dynTexCount >= 4u) return false;
                outSlice = dynTexCount;
                dynTex[dynTexCount++] = texId;
                return true;
            }

            template <typename Host> inline bool push_item_fx(Host& host, 
                const QuadPlanes& qp, u32 idx, const Spec& spec, GLuint whiteTex
            ) noexcept
            {
#if defined(__EMSCRIPTEN__)
                if (spec.gridN > 1u || spec.needs_backdrop()) return false;
                if ((spec.auxMask & (effect_algebra::AUX_MIP_PYRAMID |
                                     effect_algebra::AUX_HISTORY_RING)) != 0ULL) return false;

                const Vec4f r4 = qp.rect4[idx];
                if (r4.z <= 0.0f || r4.w <= 0.0f) return false;
                const Vec4f xf = qp.xform4[idx];
                const float padPxPhys = static_cast<float>(spec.padPx) * host.currentUnitScale_;
                const float padUMin   = padPxPhys * host.batchInvMinDim_;
                const float preOx     = host.active_origin_x();
                const float preOy     = host.active_origin_y();
                const Vec4f preR4Loc{ r4.x - preOx, r4.y - preOy, r4.z, r4.w };
                const Vec4f preXfLoc{ xf.x - preOx, xf.y - preOy, xf.z, xf.w };
                if (!effect::ItemFxInstance::fits_compact_norm_v4(
                        preR4Loc, preXfLoc, host.batchInvW_, host.batchInvH_, padUMin)) [[unlikely]]
                {
                    return false;
                }
                const Vec4f c4 = qp.color4[idx];
                const QuadMeta m = qp.meta[idx];
                const u32 texId = qp.texIds[idx];

                const float timeSec = host.currentFrameTimeSec_;
                const float bass    = host.currentFrameBass_;
                auto& activePos     = host.scene_pos();
                const auto& specs   = activePos.specs();
                auto& fxArena       = activePos.fx_arena();

                // Zero-copy O(1) structural rawSpecKey directly from Spec::gpu_fx (0 16KB FxCall stack frame!)
                const Span<const GpuFxEntry> fxEntries = specs.gpu_fx(spec);
                const u32 callCnt = static_cast<u32>(fxEntries.size());
                if (callCnt == 0u) return false;

                u64 rawSpecKey = 0x73636B5F6974656DULL ^ static_cast<u64>(callCnt);
                for (u32 ci = 0u; ci < callCnt; ++ci)
                {
                    rawSpecKey = hash_mix64(rawSpecKey,
                        fxEntries[ci].algebraWord ^ (static_cast<u64>(fxEntries[ci].schemaId) << 40));
                }
                rawSpecKey |= 1ULL;

                // Preserve strict painter's order in transparent passes; in opaque Early-Z pass,
                // Hardware Depth Buffer resolves exact per-pixel Z-order so plain opaque stays separate!
                if (!opaquePass && instCount == 0u && host.instanced_batch().count() > 0u)
                {
                    host.flush_plain_batch_only(whiteTex);
                }
                if (host.surfBatchCount_ > 0u) [[unlikely]]
                {
                    host.flush_css_surface_batch(whiteTex);
                }

                const Blend desiredBlend = spec.hw_blend() ? spec.blend() : Blend::Normal;

                for (u32 attempt = 0u; attempt < 2u; ++attempt)
                {
                    u32 foundChain = 0u;
                    u32 fxTapeOff  = 0u;
                    bool needsDyn  = false;

                    // 1. O(1) Fast Path: match existing chain by rawSpecKey + direct Spec->tape pack (0 FxCall copies!)
                    bool retryAfterFlush = false;
                    for (u32 c = 0u; c < chainCount; ++c)
                    {
                        if (chainSpecKeys[c] != rawSpecKey) continue;
                        const effect::Epoch& ep = *chains[c].epoch;
                        const u32 needVec4s = ep.tapeVec4Count;
                        if (tapeCursor + needVec4s > effect::ITEM_BATCH_MAX_TAPE_VEC4)
                        {
                            alignas(16) float tmp[effect::FUSION_EPOCH_MAX_VEC4 * 4u];
                            if (needVec4s <= effect::FUSION_EPOCH_MAX_VEC4)
                            {
                                const u32 w = effect::pack_spec_chain_tape_fast(
                                    specs, fxArena,
                                    *chains[c].plan, ep, spec, timeSec, bass, c4.w, tmp, needVec4s);
                                if (w == needVec4s)
                                {
                                    const u64 h = hash_tape_words(tmp, needVec4s);
                                    if (h == chainLastTapeHash[c] &&
                                        std::memcmp(tape.data() + (chainLastTapeOff[c] * 4u), tmp, static_cast<usize>(needVec4s) * 16u) == 0)
                                    {
                                        foundChain = c + 1u;
                                        fxTapeOff  = chainLastTapeOff[c];
                                        needsDyn   = (chainHasSample[c] != 0u);
                                        break;
                                    }
                                }
                            }
                            if (instCount > 0u)
                            {
                                flush_and_reset(host, whiteTex);
                                retryAfterFlush = true;
                                break;
                            }
                            return false;
                        }
                        const u32 w = effect::pack_spec_chain_tape_fast(
                            specs, fxArena,
                            *chains[c].plan, ep, spec, timeSec, bass, c4.w,
                            tape.data() + (tapeCursor * 4u), needVec4s);
                        if (w == needVec4s)
                        {
                            const u64 h = hash_tape_words(tape.data() + (tapeCursor * 4u), needVec4s);
                            if (h == chainLastTapeHash[c] &&
                                std::memcmp(tape.data() + (chainLastTapeOff[c] * 4u),
                                            tape.data() + (tapeCursor * 4u),
                                            static_cast<usize>(needVec4s) * 16u) == 0)
                            {
                                fxTapeOff = chainLastTapeOff[c];
                            }
                            else
                            {
                                fxTapeOff = tapeCursor;
                                chainLastTapeHash[c] = h;
                                chainLastTapeOff[c]  = fxTapeOff;
                                tapeCursor += needVec4s;
                            }
                            foundChain = c + 1u;
                            needsDyn   = (chainHasSample[c] != 0u);
                        }
                        break;
                    }
                    if (retryAfterFlush) continue;

                    // 2. Cold first occurrence of a distinct FX chain (<= 16 per batch): compile_or_patch once
                    if (foundChain == 0u)
                    {
                        if (chainCount >= effect::PULL_MAX_ITEM_CHAINS)
                        {
                            if (instCount > 0u) { flush_and_reset(host, whiteTex); continue; }
                            return false;
                        }
                        effect::FxCall calls[MAX_ITEM_GPU_FX];
                        const u32 collectedCnt = effect::collect_item_fx_calls(specs, spec, m.slot, timeSec, bass, c4.w, calls);
                        if (collectedCnt == 0u) return false;
                        const u32 itemW = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
                        const u32 itemH = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
                        const u32 curBank  = planBank;
                        const u32 prevBank = curBank ^ 1u;
                        effect::Plan& workPlan = plans[curBank][chainCount];
                        workPlan.compile_or_patch(
                            plans[prevBank][chainCount], calls, collectedCnt, itemW, itemH,
                            effect_algebra::TileSum::full_active(), &fxArena);
                        if (workPlan.epochCount != 1u || workPlan.epochs[0].isGeomBarrier != 0u)
                        {
                            return false;
                        }
                        const effect::Epoch& ie = workPlan.epochs[0];
                        if ((ie.auxMask & (effect_algebra::AUX_MIP_PYRAMID |
                                           effect_algebra::AUX_HISTORY_RING)) != 0ULL)
                        {
                            return false;
                        }
                        const Key cKey = ie.pipelineKey;
                        u32 matchIdx = 0xFFFFFFFFu;
                        for (u32 c = 0u; c < chainCount; ++c)
                        {
                            if (chains[c].chainKey == cKey) { matchIdx = c; break; }
                        }
                        const u32 itemVec4s = ie.tapeVec4Count;
                        if (tapeCursor + itemVec4s > effect::ITEM_BATCH_MAX_TAPE_VEC4)
                        {
                            if (instCount > 0u) { flush_and_reset(host, whiteTex); continue; }
                            return false;
                        }
                        const float* srcTape = workPlan.paramTape.data() + (ie.tapeVec4Begin * 4u);
                        const u64 h = (itemVec4s > 0u) ? hash_tape_words(srcTape, itemVec4s) : 0ULL;
                        if (matchIdx != 0xFFFFFFFFu)
                        {
                            if (itemVec4s > 0u && h == chainLastTapeHash[matchIdx] &&
                                std::memcmp(tape.data() + (chainLastTapeOff[matchIdx] * 4u),
                                            srcTape, static_cast<usize>(itemVec4s) * 16u) == 0)
                            {
                                fxTapeOff = chainLastTapeOff[matchIdx];
                            }
                            else
                            {
                                fxTapeOff = tapeCursor;
                                if (itemVec4s > 0u)
                                {
                                    std::memcpy(tape.data() + (tapeCursor * 4u), srcTape, static_cast<usize>(itemVec4s) * 16u);
                                    tapeCursor += itemVec4s;
                                }
                                chainLastTapeHash[matchIdx] = h;
                                chainLastTapeOff[matchIdx]  = fxTapeOff;
                            }
                            foundChain = matchIdx + 1u;
                            needsDyn   = (chainHasSample[matchIdx] != 0u);
                        }
                        else
                        {
                            fxTapeOff = tapeCursor;
                            if (itemVec4s > 0u)
                            {
                                std::memcpy(tape.data() + (tapeCursor * 4u), srcTape, static_cast<usize>(itemVec4s) * 16u);
                                tapeCursor += itemVec4s;
                            }
                            const u32 newC = chainCount++;
                            chains[newC]            = effect::PullItemFxDesc{ &workPlan, &workPlan.epochs[0], cKey };
                            chainSpecKeys[newC]     = rawSpecKey;
                            chainLastTapeHash[newC] = h;
                            chainLastTapeOff[newC]  = fxTapeOff;
                            const u8 hasSample = ie.has_sample_stage() ? 1u : 0u;
                            chainHasSample[newC]    = hasSample;
                            if (hasSample != 0u) anySampleChain = true;
                            foundChain              = newC + 1u;
                            needsDyn                = (hasSample != 0u);
                        }
                    }

                    // 3. Resolve Texture2DArray tier/slice OR 4-slot dynamic sampler2D
                    u32 texTier = 4u, texSlice = 0u;
                    float uvScaleX = 1.0f, uvScaleY = 1.0f, halfTexel = 0.0f;
                    if (!resolve_tex(host, m.renderMode, texId, needsDyn,
                                     texTier, texSlice, uvScaleX, uvScaleY, halfTexel))
                    {
                        if (instCount > 0u) { flush_and_reset(host, whiteTex); continue; }
                        return false;
                    }

                    // 4. Blend mode switch (skipped in Phase-1 Opaque Early-Z pass where GL_BLEND=OFF!)
                    if (!opaquePass)
                    {
                        if (desiredBlend != activeBlend)
                        {
                            if (instCount > 0u) flush_draw_only(host, whiteTex);
                            set_hw_blend(host, desiredBlend);
                        }
                        else if (instCount == 0u && host.activeBlend_ != Blend::Normal)
                        {
                            set_hw_blend(host, Blend::Normal);
                        }
                    }
                    if (instCount >= effect::ITEM_BATCH_MAX_INSTANCES)
                    {
                        flush_draw_only(host, whiteTex);
                    }

                    const float ndcZ = (host.currentInvMaxZ_ > 0.0f)
                        ? (0.995f - static_cast<float>(host.currentQuadZRank_ + 1u) * host.currentInvMaxZ_)
                        : 0.0f;
                    const float ox = host.active_origin_x();
                    const float oy = host.active_origin_y();
                    const Vec4f r4Loc{ r4.x - ox, r4.y - oy, r4.z, r4.w };
                    const Vec4f xfLoc{ xf.x - ox, xf.y - oy, xf.z, xf.w };
                    effect::ItemFxInstance& dst = instances[instCount++];
                    dst.pack_from_v4(
                        r4Loc, xfLoc, c4, host.batchInvW_, host.batchInvH_,
                        uvScaleX, uvScaleY, padUMin, ndcZ,
                        effect::ItemFxInstance::pack_meta(texSlice, texTier, m.renderMode, foundChain, fxTapeOff));
                    batchSpecMask |= static_cast<u16>(
                        ((m.renderMode != QUAD_MODE_COLOR) ? (1u << min<u32>(texTier, 4u)) : 0u) |
                        (needsDyn ? effect::ITEM_BATCH_SPEC_DYN_TEX : 0u) |
                        ((m.renderMode == QUAD_MODE_COLOR) ? effect::ITEM_BATCH_SPEC_MODE_SOLID : 0u) |
                        ((spec.padPx > 0u) ? effect::ITEM_BATCH_SPEC_HAS_PAD : 0u));
                    return true;
                }
                return false;
#else
                (void)qp; (void)idx; (void)spec; (void)whiteTex;
                return false;
#endif
            }

            // Piggyback plain quads (Color / Texture / MaskedTexture) inside an active ItemFxBatcher
            // so interleaved [ItemFX, Plain, ItemFX, Plain] collapses into 1 single glDrawArraysInstanced!
            template <typename Host> inline bool push_plain(Host& host, 
                const QuadPlanes& qp, u32 idx, const Spec* slotSpec, GLuint whiteTex
            ) noexcept
            {
                const float ox = host.active_origin_x();
                const float oy = host.active_origin_y();
                const Vec4f r4{ qp.rect4[idx].x - ox, qp.rect4[idx].y - oy, qp.rect4[idx].z, qp.rect4[idx].w };
                const Vec4f xf{ qp.xform4[idx].x - ox, qp.xform4[idx].y - oy, qp.xform4[idx].z, qp.xform4[idx].w };
                if (!effect::ItemFxInstance::fits_compact_norm_v4(
                        r4, xf, host.batchInvW_, host.batchInvH_, 0.0f)) [[unlikely]]
                {
                    flush_and_reset(host, whiteTex);
                    return false;
                }
                const QuadMeta m = qp.meta[idx];
                const u32 texId = qp.texIds[idx];
                u32 texTier = 4u, texSlice = 0u;
                float uvScaleX = 1.0f, uvScaleY = 1.0f, halfTexel = 0.0f;
                if (!resolve_tex(host, m.renderMode, texId, false,
                                 texTier, texSlice, uvScaleX, uvScaleY, halfTexel))
                {
                    flush_and_reset(host, whiteTex);
                    return false;
                }
                const Blend desiredBlend = (slotSpec && slotSpec->hw_blend()) ? slotSpec->blend() : Blend::Normal;
                if (!opaquePass && desiredBlend != activeBlend)
                {
                    if (instCount > 0u) flush_draw_only(host, whiteTex);
                    set_hw_blend(host, desiredBlend);
                }
                if (instCount >= effect::ITEM_BATCH_MAX_INSTANCES)
                {
                    flush_draw_only(host, whiteTex);
                }
                const Vec4f c4 = qp.color4[idx];
                const float ndcZ = (host.currentInvMaxZ_ > 0.0f)
                    ? (0.995f - static_cast<float>(host.currentQuadZRank_ + 1u) * host.currentInvMaxZ_)
                    : 0.0f;
                effect::ItemFxInstance& dst = instances[instCount++];
                dst.pack_from_v4(
                    r4, xf, c4, host.batchInvW_, host.batchInvH_,
                    uvScaleX, uvScaleY, 0.0f, ndcZ,
                    effect::ItemFxInstance::pack_meta(texSlice, texTier, m.renderMode, 0u, 0u));
                batchSpecMask |= static_cast<u16>(
                    ((m.renderMode != QUAD_MODE_COLOR) ? (1u << min<u32>(texTier, 4u)) : 0u) |
                    ((m.renderMode == QUAD_MODE_COLOR) ? effect::ITEM_BATCH_SPEC_MODE_SOLID : 0u) |
                    effect::ITEM_BATCH_SPEC_HAS_PLAIN);
                return true;
            }
        };

        struct alignas(64) PullScratch
        {
            MultiArray<effect::PullLayerDesc, effect::PULL_MAX_LAYERS> pullLayers{};
            MultiArray<effect::Plan, effect::PULL_MAX_ITEM_CHAINS>     pullItemPlans[2]{};
            u32          pullPlanBank = 0u;
            effect::Plan pullOverflowPlan{};
            MultiArray<float, effect::FUSION_EPOCH_MAX_VEC4 * 4u>      unifiedTape{};
            effect::Plan grpPullPlans[2]{};
            u32          grpPullBank = 0u;
            effect::Plan spanFxPlans[2]{};
            u32          spanFxIdx = 0u;
        };

        struct alignas(64) PreviewScratch
        {
            timeline::runtime::Frame<> previewFrame{};
            effect::Plan               previewFxPlans[2]{};
            u32                        previewFxIdx = 0u;
        };

#endif // defined(STOCKCUT_HAS_GLES3)
        template <TextTransformMode Mode>
        void shape_slot_text_lines(const TextSource &src, u32 lineCount, float pixelSize) noexcept
        {
            text_font_begin_glyph_batch(lineCount);
            char *utf8Buf = reinterpret_cast<char *>(text_font_get_utf8_buffer());
            const u32 utf8Cap = text_font_get_utf8_capacity();
            const char *cursor = src.utf8.data();
            const char *const end = cursor + src.utf8Len;
            for (u32 lineIdx = 0; lineIdx < lineCount; ++lineIdx)
            {
                u32 lineByteLen = 0;
                while (cursor < end)
                {
                    if (*cursor == '\n')
                    {
                        ++cursor;
                        break;
                    }
                    const u32 rawCp = utf8_decode_next(cursor, end);
                    const u32 xformCp = transform_unicode_case<Mode>(rawCp);
                    if (lineByteLen + 4u <= utf8Cap)
                    {
                        lineByteLen += utf8_encode_cp(xformCp, utf8Buf + lineByteLen);
                    }
                }
                text_font_set_keyframe_map_count(0u);
                text_font_shape(lineByteLen, pixelSize);
                text_font_append_shaped_line(lineIdx);
            }
        }
        using ShapeLinesFn = void (*)(const TextSource &, u32, float) noexcept;
        static constexpr MultiArray<ShapeLinesFn, TEXT_TRANSFORM_MODE_NB> kShapeLinesLut = {{
            &shape_slot_text_lines<TextTransformMode::None>,
            &shape_slot_text_lines<TextTransformMode::Uppercase>,
            &shape_slot_text_lines<TextTransformMode::Lowercase>,
            &shape_slot_text_lines<TextTransformMode::Capitalize>,
        }};
        constexpr u32    CMD_DISPATCH_OP_COUNT = 12u;
        constexpr float  BASS_QUANT_MAX_F32    = 15.0f;
        constexpr double MIN_SKIP_L0_TIME_MS   = 0.00002;
        constexpr double MIN_SKIP_L2_TIME_MS   = 0.00005;
        constexpr double MIN_HIT_TIME_MS       = 0.0001;

        inline void write_telemetry_frame_header(
            Telemetry &telem,
            double nowMs,
            u32 frameTick,
            Key currentHash,
            u32 activeLayersCount,
            u32 activeFxCount,
            u32 width,
            u32 height) noexcept
        {
            telem.nowMs = nowMs;
            telem.frameIndex = frameTick;
            telem.currentHash = currentHash;
            telem.activeLayersCount = activeLayersCount;
            telem.activeFxCount = activeFxCount;
            telem.baseW = width;
            telem.baseH = height;
        }
    } // namespace
#if defined(STOCKCUT_HAS_GLES3)
    // Compile-Time Render Capability Specialization (Rule 7):
    // 8-entry LUT: bit 0=SPEC, bit 1=UNITS, bit 2=SURFACE (0 Surface/Position code on non-surface frames!)
    constexpr u8 RENDER_CAP_NONE    = 0u;
    constexpr u8 RENDER_CAP_SPEC    = 1u << 0;
    constexpr u8 RENDER_CAP_UNITS   = 1u << 1;
    constexpr u8 RENDER_CAP_SURFACE = 1u << 2;
    constexpr u8 RENDER_CAP_FULL    = RENDER_CAP_SPEC | RENDER_CAP_UNITS | RENDER_CAP_SURFACE;

    [[nodiscard]] constexpr u8 stream_caps_to_render_caps(u16 streamCapsMask) noexcept
    {
        return (((streamCapsMask & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u) ? RENDER_CAP_SPEC : 0u) |
               (((streamCapsMask & QCMD_HAS_UNITS) != 0u) ? RENDER_CAP_UNITS : 0u) |
               (((streamCapsMask & QCMD_HAS_SURFACE) != 0u) ? RENDER_CAP_SURFACE : 0u);
    }

    struct alignas(64) PassContext
    {
        Render::Impl &r;
        u32 width;
        u32 height;
        u32 commandCount;
        Position<> &pos;
        const StateInfo<> &state;
        const QuadStream &qs;
        const timeline::runtime::Frame<> &plan;
        const FrameDirty<> &frameDirty;
        float bgR, bgG, bgB, bgA;
        const BucketList<0, 0> *slotCmdBuckets;
        QuadPlanes qp;
        GLuint primaryFbo; // 0 = Direct-to-Screen SwapChain, sceneFbo_ = Offscreen
        float clearR, clearG, clearB, clearA;
        bool rootFoldedIntoClear;
        bool useEarlyZ;
        bool allowFinalDirectScanout;
        u16  streamCapsMask;
        float scaleX;
        float scaleY;
    };

    template <bool HdrLinear = false>
    static inline void compute_quad_outer_and_inner(
        const Vec4f& r4, const Vec4f& xf, float padPx, bool wantInner,
        float& ox0, float& oy0, float& ox1, float& oy1,
        float& ix0, float& iy0, float& ix1, float& iy1
    ) noexcept
    {
        const float rotRad = xf.z;
        if (__builtin_expect(rotRad == 0.0f, 1))
        {
            ox0 = r4.x - padPx;
            oy0 = r4.y - padPx;
            ox1 = r4.x + r4.z + padPx;
            oy1 = r4.y + r4.w + padPx;
            if (wantInner)
            {
                ix0 = r4.x;
                iy0 = r4.y;
                ix1 = r4.x + r4.z;
                iy1 = r4.y + r4.w;
            }
            return;
        }
        const float hw = r4.z * 0.5f;
        const float hh = r4.w * 0.5f;
        const float cRaw = fast_cos(rotRad);
        const float sRaw = fast_sin(rotRad);
        const float dx = (r4.x + hw) - xf.x;
        const float dy = (r4.y + hh) - xf.y;
        const float rcx = xf.x + dx * cRaw - dy * sRaw;
        const float rcy = xf.y + dx * sRaw + dy * cRaw;
        const float ac = __builtin_fabsf(cRaw);
        const float as = __builtin_fabsf(sRaw);
        const float oRx = ac * (hw + padPx) + as * (hh + padPx) + 0.05f;
        const float oRy = as * (hw + padPx) + ac * (hh + padPx) + 0.05f;
        ox0 = rcx - oRx;
        oy0 = rcy - oRy;
        ox1 = rcx + oRx;
        oy1 = rcy + oRy;
        if (wantInner)
        {
            const bool cGeS = (ac >= as);
            const float bigC  = cGeS ? ac : as;
            const float smlS  = cGeS ? as : ac;
            const float effHw = cGeS ? hw : hh;
            const float effHh = cGeS ? hh : hw;
            const float d1 = bigC * effHw + smlS * effHh;
            const float d2 = smlS * effHw + bigC * effHh;
            const float t1 = (d1 > 1e-5f) ? (effHw / d1) : 0.0f;
            const float t2 = (d2 > 1e-5f) ? (effHh / d2) : 0.0f;
            const float t  = ((t1 < t2) ? t1 : t2) * 0.995f;
            const float iRx = t * effHw;
            const float iRy = t * effHh;
            ix0 = rcx - iRx;
            iy0 = rcy - iRy;
            ix1 = rcx + iRx;
            iy1 = rcy + iRy;
        }
    }

    // Single-Instance Scratch & Lazy TileZBarrier16k shared across ALL DirectDrawSpanPolicy<...> instantiations (SSOT, 0 duplicate slotToZRank!)
    struct alignas(64) TileZBarrierCache
    {
        TileZBarrier16k barrier{};
        const void *posPtr = nullptr;
        u64 regimeToken    = 0ULL;
        u32 topoEpoch      = INVALID_U32;
        u32 specsEpoch     = 0u;
        u32 unitsEpoch     = 0u;
        u32 lastGen        = 0u;
        u32 width          = 0u;
        u32 height         = 0u;
        u32 startIdx       = 0u;
        u32 spanLen        = 0u;
    };
    struct ProjRec {
        u32   listPos;
        u32   cmdIdx;
        u32   capRtIdx;
        GLuint bitmapTex;
        Vec4f srcRect;
        Vec4f srcXform;
        Vec4f projRect;
        Vec4f projXform;
        effect_registry::Proj proj;
        float srcAlpha;
        u8    layerMode;
        u8    blitCaptured;
        u16   slot;
    };
#endif // defined(STOCKCUT_HAS_GLES3)


    struct alignas(64) Render::Impl
    {
        static constexpr u32 kTexArrayTierCount = Render::kTexArrayTierCount;
        static constexpr MultiArray<u32, 4> kTexArrayTierDim = Render::kTexArrayTierDim;

        // Per-Render bound scene & telemetry (0 globals in Render::Impl!)
        Position<>* pos_ = nullptr;
        timeline::runtime::Timeline<>* rt_ = nullptr;
        EngineManager* mgr_ = nullptr;
        Telemetry localTelem_{};
        SharedState localShared_{};
        RenderState localRenderState_{};
        Telemetry* telem_ = &localTelem_;
        SharedState* sharedState_ = &localShared_;
        RenderState* renderState_ = &localRenderState_;

        inline Position<>& scene_pos() noexcept { return *pos_; }
        inline const Position<>& scene_pos() const noexcept { return *pos_; }
        inline timeline::runtime::Timeline<>& scene_rt() noexcept { return *rt_; }
        inline EngineManager& scene_mgr() noexcept { return *mgr_; }
        inline Telemetry& scene_telem() noexcept { return *telem_; }
        inline SharedState& scene_shared() noexcept { return *sharedState_; }
        inline RenderState& scene_render_state() noexcept { return *renderState_; }

#if defined(STOCKCUT_HAS_GLES3)
        render::StateManager gpuState_{};
        AlignedPtr<render::Batch<render::MAX_INSTANCED_QUADS>> gpuInstancedBatch_{};
        AlignedPtr<render::Pbo<1024u * 1024u, 5u>> chunkPboRing_{};
        AlignedPtr<ItemFxBatcher> itemFxBatcher_{};
        AlignedPtr<PullScratch> pullScratch_{};
        AlignedPtr<PreviewScratch> previewScratch_{};

        inline render::Batch<render::MAX_INSTANCED_QUADS>& instanced_batch() noexcept {
            if (!gpuInstancedBatch_) [[unlikely]] gpuInstancedBatch_ = make_unique_aligned<render::Batch<render::MAX_INSTANCED_QUADS>>();
            return *gpuInstancedBatch_;
        }
        inline render::Pbo<1024u * 1024u, 5u>& chunk_pbo_ring() noexcept {
            if (!chunkPboRing_) [[unlikely]] chunkPboRing_ = make_unique_aligned<render::Pbo<1024u * 1024u, 5u>>();
            return *chunkPboRing_;
        }
        inline ItemFxBatcher& item_fx_batcher() noexcept {
            if (!itemFxBatcher_) [[unlikely]] itemFxBatcher_ = make_unique_aligned<ItemFxBatcher>();
            return *itemFxBatcher_;
        }
        inline PullScratch& pull_scratch() noexcept {
            if (!pullScratch_) [[unlikely]] pullScratch_ = make_unique_aligned<PullScratch>();
            return *pullScratch_;
        }
        inline PreviewScratch& preview_scratch() noexcept {
            if (!previewScratch_) [[unlikely]] previewScratch_ = make_unique_aligned<PreviewScratch>();
            return *previewScratch_;
        }
#endif
        effect::FuseGpu fuseGpu_{};
        FrameDirty<MAX_TIMELINE_SLOTS> frameDirty_{};
        FrameDirty<MAX_TIMELINE_SLOTS, Spatial<256>> dirty256_{};
        AlignedPtr<path::PathRasterizer::Scratch> pathScratch_{};
        inline path::PathRasterizer::Scratch& path_scratch() noexcept {
            if (!pathScratch_) [[unlikely]] pathScratch_ = make_unique_aligned<path::PathRasterizer::Scratch>();
            return *pathScratch_;
        }

        using PathStylePack = MultiArray<u32, 4>; // [0]=fillRgba,[1]=strokeRgba,[2]=bits(strokeW),[3]=(fillRule)|(lineCap<<1)|(valid<<3)
        using PathResPack   = MultiArray<u32, 2>; // [0]=rasterW, [1]=rasterH
        bool initialized_ = false;
        alignas(64) MultiArray<u32[], MAX_TIMELINE_SLOTS> slotTextures_{};
        alignas(64) MultiArray<u32[], MAX_TIMELINE_SLOTS> slotGlyphCache_{};
        alignas(64) MultiArray<PathStylePack[], MAX_TIMELINE_SLOTS> slotPathStyle_{};
        alignas(64) MultiArray<Vec4f[], MAX_TIMELINE_SLOTS>         slotPathVb_{};
        alignas(64) MultiArray<PathResPack[], MAX_TIMELINE_SLOTS>   slotPathRes_{};
        GLuint instancedProgram_ = 0;
        GLuint instancedOpaqueProgram_ = 0;
        GLuint copyProgram_ = 0;
        GLuint blurProgram_ = 0;
        GLuint bloomExtractProgram_ = 0;
        GLuint bloomExtractColorProgram_ = 0;
        GLuint bloomDownProgram_ = 0;
        GLuint bloomUpInPlaceProgram_ = 0;
        GLuint bloomCompositeProgram_ = 0;
        GLuint bloomCompositeNoAaProgram_ = 0;
        GLuint cachedFboForScissor_ = 0;
        GLuint quadVao_ = 0;
        GLuint quadVbo_ = 0;
        GLuint whiteTex_ = 0;
        GLuint glyphAtlasTex_ = 0;
        GLuint sceneFbo_ = 0;
        GLuint sceneTex_ = 0;
        GLuint sceneDepthRbo_ = 0;
        u32 sceneW_ = 0;
        u32 sceneH_ = 0;

        alignas(64) MultiArray<TextureEntry[], 64> resourceTexTable_{};
        u32 resourceTexCount_ = 0u;
        alignas(64) MultiArray<Render::TexArrayRef[], 64> texArrayTable_{};
        u32 texArrayCount_ = 0u;
        MultiArray<TexArrayTierState, 4> texArrayTiers_{};
        u32 texArrayMipDirtyMask_ = 0u;
#if defined(STOCKCUT_HAS_GLES3)
        GLuint texArrayReadFbo_ = 0u;
        GLuint texArrayWriteFbo_ = 0u;
#endif
        alignas(64) MultiArray<PassRenderTarget, timeline::runtime::RUNTIME_RENDER_TARGET_COUNT> passTargets_{};
        alignas(64) MultiArray<PassRenderTarget, timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS> bloomMipTargets_{};
        SurfacePool groupRtPool_{};
        Stack<RenderSurfaceFrame> targetStack_{};
        GLuint groupCompProgram_ = 0u;
        GLint  locGrpSrcRect_    = -1;
        GLint  locGrpAff0_       = -1;
        GLint  locGrpAff1_       = -1;
        GLint  locGrpDstOrigin_  = -1;
        GLint  locGrpClipRect_   = -1;
        GLint  locGrpMod_        = -1;
        GLint  locGrpTex_        = -1;
        alignas(64) MultiArray<u64, 64> opaqueTexBits_{};
        alignas(64) cache::TT<cache::GpuSurface, 4, 4> gpuSurfaceTT_{};
        alignas(64) cache::ZPyramid<> zobristPyramid_{};
        alignas(64) ChunkGrid<256> chunkGrid_{};
        alignas(64) render::Timer<4> gpuTimer_{};
        alignas(64) render::Pacer vsyncPacer_{};
        alignas(64) render::Jit<16, 4> frameJit_{};
        Key  activeRegimeSig_           = 0ULL;
        u8   activeJitArm_              = render::JIT_ARM_DIRECT_PAINTER;
        u8   executedJitArm_            = render::JIT_ARM_DIRECT_PAINTER;
        u8   activeJitTier_             = render::JIT_TIER_COLD;
        bool lastFrameHadInvariantTape_ = false;
        u32  lastObservedTier2Deopts_   = 0u;
        bool lastFrameDirectToScreen_   = false;
        bool sceneFboValid_             = false;
        bool allowDirectToScreen_       = false;
        Key  lastParamKey_              = 0;
        u64  lastL0RegimeToken_         = 0ULL;
        u32  lastL0SpecsEpoch_          = 0u;
        u32  lastL0UnitsEpoch_          = 0u;
        Key  lastL0VisualExactKey_      = 0ULL;
        u32  mediaEpoch_                = 1u;
        u32  lastW_                     = 0;
        u32  lastH_                     = 0;
        double lastNowMs_               = -1.0;
        double currentFrameNowMs_       = 0.0;
        float  currentFrameTimeSec_     = 0.0f;
        float  currentFrameBass_        = 0.0f;
        u32  lastCmdCount_              = 0;
        bool prevFrameHadPostFx_        = false;
        AlignedPtr<GlyphRun[]> glyphCachePtr_{};
        MultiArray<TextSource[], MAX_TIMELINE_SLOTS> slotTextSourcesPtr_{};
        TextSourceMask activeTextSourcesBB_{};
        GlyphCacheMask usedGlyphCacheBB_{};
        alignas(64) MultiArray<float, MAX_GLYPHS_PER_CACHED_RUN * GLYPH_UPLOAD_STRIDE_F32> glyphUploadScratch_{};
        alignas(64) MultiArray<float, MAX_LINES_PER_CACHED_RUN> lineWidthsScratch_{};
        GLint locInstancedVp_ = -1;
        GLint locInstancedInvMaxZ_ = -1;
        GLint locOpaqueVp_ = -1;
        GLint locOpaqueInvMaxZ_ = -1;
        float batchInvW_ = 1.0f / 1920.0f;
        float batchInvH_ = 1.0f / 1080.0f;
        float batchInvMinDim_ = 1.0f / 1080.0f;
        float currentUnitScale_ = 1.0f;
        GLint locCopyTex_ = -1;
        GLint locBlurTex_ = -1;
        GLint locBlurTexel_ = -1;
        GLint locBlurDir_ = -1;
        GLint locBlurTapCount_ = -1;
        GLint locBlurWeights_ = -1;
        GLint locBlurOffsets_ = -1;
        GLint locBloomExtTex_ = -1;
        GLint locBloomExtTexel_ = -1;
        GLint locBloomExtKnee_ = -1;
        GLint locBloomExtHdrEnc_ = -1;
        GLint locBloomExtColTex_ = -1;
        GLint locBloomExtColTexel_ = -1;
        GLint locBloomExtColTol_ = -1;
        GLint locBloomExtColTarget_ = -1;
        GLint locBloomExtColTargetNorm_ = -1;
        GLint locBloomExtColHdrEnc_ = -1;
        bool  bloomHdrFloatOk_ = true;
        bool  bloomHdrProbed_  = false;
        GLint locBloomDownTex_ = -1;
        GLint locBloomDownTexel_ = -1;
        GLint locBloomUpInPlaceTex_ = -1;
        GLint locBloomUpInPlaceTexel_ = -1;
        GLint locBloomUpInPlaceWLow_ = -1;
        GLint locBloomCompTex_ = -1;
        GLint locBloomCompBase_ = -1;
        GLint locBloomCompTexel_ = -1;
        GLint locBloomCompGlowTexel_ = -1;
        GLint locBloomCompIntensity_ = -1;
        GLint locBloomCompFactor_ = -1;
        GLint locBloomCompAa_ = -1;
        GLint locBloomCompEnv_ = -1;
        GLint locBloomCompNoAaTex_ = -1;
        GLint locBloomCompNoAaBase_ = -1;
        GLint locBloomCompNoAaGlowTexel_ = -1;
        GLint locBloomCompNoAaScale_ = -1;
        GLint locBloomCompNoAaEnv_ = -1;
        MultiArray<GLuint, MAX_DYN_TEX_SLOTS> boundTextures_{};
        u32 boundTexCount_ = 0;

        u32 sceneDepthW_ = 0u;
        u32 sceneDepthH_ = 0u;
        GLuint l2TileFbo_[2] = { 0u, 0u };
        GLuint l2TileTex_[2] = { 0u, 0u };
        u32    l2TileW_[2]   = { 0u, 0u };
        u32    l2TileH_[2]   = { 0u, 0u };
        u32 lastInstancedResW_ = 0u;
        u32 lastInstancedResH_ = 0u;
        float lastInstancedInvMaxZ_ = -1.0f;
        u32 lastOpaqueResW_ = 0u;
        u32 lastOpaqueResH_ = 0u;
        float lastOpaqueInvMaxZ_ = -1.0f;
        float currentInvMaxZ_ = 0.0f;
        u32 currentQuadZRank_ = 0u;
        GLuint currentBatchProgram_ = 0u;
        Blend  activeBlend_ = Blend::Normal;
        GLuint backdropFbo_ = 0u;
        GLuint backdropTex_ = 0u;
        u32    backdropW_   = 0u;
        u32    backdropH_   = 0u;
        GLuint historyFbo_[2] = { 0u, 0u };
        GLuint historyTex_[2] = { 0u, 0u };
        u32    historyW_[2]   = { 0u, 0u };
        u32    historyH_[2]   = { 0u, 0u };
        u32    historyReadIdx_ = 0u;
        bool   inHistoryWarmup_ = false;
        u32    hwCapsMask_ = 0u;
        GLuint cssSurfaceProgram_ = 0u;
        GLint  locCssVp_ = -1;
        GLint  locCssBox_ = -1;
        GLint  locCssPivotRotZ_ = -1;
        GLint  locCssPad_ = -1;
        GLint  locCssRadii_ = -1;
        GLint  locCssFillCol_ = -1;
        GLint  locCssBorderCol_ = -1;
        GLint  locCssShadCol_ = -1;
        GLint  locCssShadGeom_ = -1;
        GLint  locCssEdgeParams_ = -1;
        GLint  locCssClipGeom_ = -1;
        GLint  locCssClipExtra_ = -1;
        GLint  locCssFitUv_ = -1;
        GLint  locCssFitBox_ = -1;
        GLint  locCssUvClamp_ = -1;
        GLint  locCssTexMeta_ = -1;
        GLint  locCssMaskCount_ = -1;
        GLint  locCssMaskDesc0_ = -1;
        GLint  locCssMaskBox_ = -1;
        GLint  locCssMaskGeom_ = -1;
        GLint  locCssMaskStops_ = -1;
        GLint  locCssMaskTexMeta_ = -1;
        GLint  locCssMix_ = -1;
        GLint  locCssMixOff_ = -1;
        // Đòn 3: Instanced CSS Surface SDF UBO Pool (4 pages x 85 cards = 340 resident cards, Delta-Only!)
        GLuint cssSurfaceInstProgram_ = 0u;
        GLint  locCssInstVp_          = -1;
        GLint  locCssInstBase_        = -1;
        GLuint surfUbo_               = 0u;
        AlignedPtr<GpuSurfBlock[]>    surfUboCpu_{};
        MultiArray<Key, kSurfTotalSlots> surfBlockKey_{};
        Mask<u64[6]>                  surfBlockDirty_{};
        u32    surfPage_              = 0u;
        u32    surfBasePage_          = 0u;
        u32    surfFramePagesUsed_    = 0u;
        bool   surfFrameHadUpload_    = false;
        u32    surfBatchStart_        = 0u;
        u32    surfBatchCount_        = 0u;
        GLuint surfBatchDynTex_       = 0u;
        u32    lastCssInstVpW_        = 0u;
        u32    lastCssInstVpH_        = 0u;
        // Đòn 1B & Đòn 2: Planar Y+UV pairs (yTexId | uvTexId<<32) & per-tier compressed format tracking (0 new structs!)
        MultiArray<u64, kMaxPlanarVideos> planarUvPairs_{};
        MultiArray<u32, 4> texArrayTierFmt_{};
        MultiArray<u8, 4>  texArrayTierCompressed_{};
        MultiArray<u8, 4>  texArrayTierMips_{};
        // Đòn 4 & Phase 3B: Tile-Copy Program (kTileQuadVS + kCopyFS) & Persistent 1:1 Regime Atlas Pages (0 new structs!)
        GLuint tileCopyProgram_       = 0u;
        MultiArray<GLuint, arch::kRegimeAtlasPages> regimeAtlasFbo_{};
        MultiArray<GLuint, arch::kRegimeAtlasPages> regimeAtlasTex_{};
        cache::TT<u64, 2, 4>          regimeAtlasTT_{}; // 8 fixed slots = 2 pages x (2x2 tiles) of arch::kRegimeAtlasDim^2
        MultiArray<u64, 8>            regimeAtlasOwnerKey_{};
        u32                           regimeAtlasNextSlot_ = 0u;
        bool                          isExport_            = false;
#if defined(STOCKCUT_ARCH_MOBILE)
        // Phase 4 (Mobile-Only): GPU LMR Bilateral Upsample & Isolated Analytic Temporal Reprojection
        // (0 bytes compiled into STOCKCUT_ARCH_DESKTOP; isolated from historyFbo_[2] of AUX_HISTORY_RING!)
        GLuint bilateralProgram_      = 0u;
        GLint  locBilateralLowTexel_  = -1;
        GLuint lmrFbo_                = 0u;
        GLuint lmrTex_                = 0u;
        u32    lmrW_                  = 0u;
        u32    lmrH_                  = 0u;
        GLuint temporalReprojProgram_ = 0u;
        GLint  locReprojInvMat_       = -1;
        GLint  locReprojInvTrans_     = -1;
        GLuint reprojFbo_[2]          = { 0u, 0u };
        GLuint reprojTex_[2]          = { 0u, 0u };
        u32    reprojW_[2]            = { 0u, 0u };
        u32    reprojH_[2]            = { 0u, 0u };
        u32    reprojReadIdx_         = 0u;
        Key    reprojPrevRegimeSig_   = 0ULL;
        u32    reprojFrameCounter_    = 0u;
        u32    reprojLastFrameTick_   = 0u;
        u32    currentFrameTick_      = 0u;
        u64    reprojPrevFgDirtyScr_  = 0ULL;
        float  reprojPrevCam_[4]      = { 0.5f, 0.5f, 1.0f, 0.0f };
        float  reprojCurCam_[4]       = { 0.5f, 0.5f, 1.0f, 0.0f };
        u64    reprojFgDirtyScr_      = 0ULL;
        u8     activeLmrScaleTier_    = 0u;
        u8     activeLmrShadeRate_    = 0u;
        bool   reprojSingleAffineOk_  = false;
        bool   frameIsSeeked_         = false;
        float  lastMaxPoseVel_        = 0.0f;
#endif

        AlignedPtr<u8[]> pathRgba_{};
        usize pathCap_ = 0u;
        u32 prewarmedRegimeGen_ = 0u;
        ChunkGrid<256> l2Grid_{};
        alignas(64) Telemetry sinkTelemetry_{};
        alignas(64) MultiArray<Spatial<256>[], 256> cmdTiles256_{};

#if defined(STOCKCUT_HAS_GLES3)
        AlignedPtr<ItemSpecPlanTT> itemSpecPlanTT_{};
        alignas(64) MultiArray<u64[], 64> earlyzVisTransMask_{};
        alignas(64) MultiArray<u32[], 64> earlyzSpanCmdIdx_{};
        TileZBarrierCache tileZBarrierCache_{};
        MultiArray<u32[], 64> projCmdList_{};
        MultiArray<ProjRec[], 32> projRecs_{};
        u32   lastBlurW_       = 0u;
        u32   lastBlurH_       = 0u;
        u8    lastBlurRawTaps_ = 0xFFu;
        float lastBlurW0_      = -1.0f;
        float lastBlurW1_      = -1.0f;
        alignas(64) BucketList<0, 0> slotCmdBuckets_{};
#endif

        // Convenience getters matching old Render:: inline accessors
        [[nodiscard]] inline u32 get_glyph_atlas_tex_id() const noexcept { return glyphAtlasTex_; }
        [[nodiscard]] inline u32 get_scene_fbo_id() const noexcept { return sceneFbo_; }
        [[nodiscard]] inline u32 get_scene_tex_id() const noexcept { return sceneTex_; }
        [[nodiscard]] inline u32 get_scene_w() const noexcept { return sceneW_; }
        [[nodiscard]] inline u32 get_scene_h() const noexcept { return sceneH_; }
        [[nodiscard]] inline GLuint get_quad_vao() const noexcept { return quadVao_; }
        [[nodiscard]] inline GLuint get_instanced_program() const noexcept { return instancedProgram_; }
        [[nodiscard]] inline GLuint get_instanced_opaque_program() const noexcept { return instancedOpaqueProgram_; }
        [[nodiscard]] inline u32* get_slot_textures_ptr() noexcept {
            if (slotTextures_.empty()) [[unlikely]] slotTextures_.ensure_zeroed(MAX_TIMELINE_SLOTS);
            return slotTextures_.data();
        }
        inline void bind_static_texture(u32 slot, u32 texId, u32 width, u32 height) noexcept {
#if defined(__EMSCRIPTEN__)
            fuseGpu_.bind_static_texture(gpuState_, slot, texId, width, height);
#else
            (void)slot; (void)texId; (void)width; (void)height;
#endif
        }

#if defined(STOCKCUT_HAS_GLES3)
    inline void sync_tex_array_mipmaps() noexcept
    {
        if (__builtin_expect(texArrayMipDirtyMask_ == 0u, 1)) return;
        u32 m = texArrayMipDirtyMask_;
        texArrayMipDirtyMask_ = 0u;
        while (m != 0u)
        {
            const u32 t = static_cast<u32>(__builtin_ctz(m));
            m &= (m - 1u);
            const GLuint h = texArrayTiers_[t][0];
            if (h != 0u && ta_slice_cap(texArrayTiers_[t]) > 0u && texArrayTierCompressed_[t] == 0u)
            {
                gpuState_.bind_texture_array_dynamic(t, h);
                glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
            }
        }
    }
#endif
    // Unified Stockfish open-addressing u32-key table rehash (works on both struct & anonymous MultiArray entries)
    template <typename EntryT, usize MinCap, typename KeyFn>
    static inline void rehash_u32_table(MultiArray<EntryT[], MinCap>& table, u32 newCap, KeyFn&& keyOf) noexcept {
        MultiArray<EntryT[], MinCap> nextTable{};
        nextTable.ensure_zeroed(newCap);
        const u32 mask = nextTable.capacity() - 1u;
        const u32 oldCap = table.capacity();
        for (u32 i = 0u; i < oldCap; ++i) {
            const EntryT& e = table[i];
            const u32 k = keyOf(e);
            if (k == 0u) continue;
            u32 idx = hash_resource_id(k) & mask;
            while (keyOf(nextTable[idx]) != 0u) idx = (idx + 1u) & mask;
            nextTable[idx] = e;
        }
        table = std::move(nextTable);
    }
        [[nodiscard]] [[gnu::always_inline]] inline float active_origin_x() const noexcept {
            return targetStack_.empty() ? 0.0f : sf_ox(targetStack_.top());
        }
        [[nodiscard]] [[gnu::always_inline]] inline float active_origin_y() const noexcept {
            return targetStack_.empty() ? 0.0f : sf_oy(targetStack_.top());
        }
        [[nodiscard]] [[gnu::always_inline]] inline GLuint active_surface_fbo(u8 liveIdx, GLuint stagePrimaryFbo) const noexcept {
            if (targetStack_.empty()) return (liveIdx == 0u) ? stagePrimaryFbo : passTargets_[1].fbo;
            return sf_fbo(targetStack_.top(), liveIdx & 1u);
        }
        [[nodiscard]] [[gnu::always_inline]] inline GLuint active_surface_tex(u8 liveIdx, GLuint stageSceneTex) const noexcept {
            if (targetStack_.empty()) return (liveIdx == 0u) ? stageSceneTex : passTargets_[1].tex;
            return sf_tex(targetStack_.top(), liveIdx & 1u);
        }
        inline void sync_jit_telemetry(Telemetry &telem) noexcept {
            telem.gpuTimeMs      = gpuTimer_.emaGpuMs;
            telem.presentFps     = vsyncPacer_.presentFps;
            telem.lateLatchMs    = vsyncPacer_.lastLateLatchMs;
            telem.vsyncPeriodMs  = vsyncPacer_.vsyncPeriodMs;
            telem.jitActiveArm   = static_cast<u32>(executedJitArm_);
            telem.jitTierState   = static_cast<u32>(activeJitTier_);
            telem.jitArmSwitches = frameJit_.armSwitches;
            telem.gpuInFlight    = gpuTimer_.inFlightCount;
        }
        inline GlyphRun* glyph_cache_buf() noexcept {
            if (!glyphCachePtr_) {
                glyphCachePtr_ = make_unique_aligned_uninit<GlyphRun[]>(MAX_GLYPH_CACHE_SLOTS + 1u);
                std::memset(glyphCachePtr_.get(), 0, sizeof(GlyphRun) * (MAX_GLYPH_CACHE_SLOTS + 1u));
            }
            return glyphCachePtr_.get();
        }
        inline TextSource* slot_text_sources_buf(u32 neededSlots = MAX_TIMELINE_SLOTS) noexcept {
            if (neededSlots > slotTextSourcesPtr_.capacity()) [[unlikely]] {
                slotTextSourcesPtr_.ensure_zeroed(neededSlots);
            }
            return slotTextSourcesPtr_.data();
        }
#if defined(STOCKCUT_HAS_GLES3)
        void ensure_fbo_target_fmt(
            GLuint &fbo, GLuint &tex, u32 &curW, u32 &curH, GLenum &curFmt,
            u32 w, u32 h, GLint filter, GLenum internalFmt
        ) noexcept
        {
            assert(w > 0u && h > 0u);
            if (curW == w && curH == h && curFmt == internalFmt)
                return;
            if (!tex)
                glGenTextures(1, &tex);
            if (!fbo)
                glGenFramebuffers(1, &fbo);
            gpuState_.bind_texture<0>(tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            if (internalFmt == GL_R11F_G11F_B10F)
            {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F,
                             static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                             0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, nullptr);
            }
            else
            {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                             static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                             0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            gpuState_.bind_texture<0>(0);
            curW = w;
            curH = h;
            curFmt = internalFmt;
            gpuState_.invalidate_fbo();
        }
        void ensure_fbo_target(GLuint &fbo, GLuint &tex, u32 &curW, u32 &curH, u32 w, u32 h, GLint filter) noexcept
        {
            GLenum fmt = (curW == w && curH == h && tex != 0u) ? GL_RGBA8 : 0u;
            ensure_fbo_target_fmt(fbo, tex, curW, curH, fmt, w, h, filter, GL_RGBA8);
        }
        void ensure_scene_fbo_color(
            GLuint &fbo, GLuint &tex, GLuint &depthRbo, u32 &curW, u32 &curH, u32 w, u32 h
        ) noexcept
        {
            assert(w > 0u && h > 0u);
            if (curW == w && curH == h && tex != 0u && fbo != 0u)
                return;
            if (!tex) glGenTextures(1, &tex);
            if (!fbo) glGenFramebuffers(1, &fbo);
            gpuState_.bind_texture<0>(tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            if (depthRbo != 0u && (sceneDepthW_ != w || sceneDepthH_ != h))
            {
                // Detach & free stale depth RBO on resize (lazily re-allocated ONLY when useEarlyZ==true -> saves 16.6 MB @ 4K!)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
                glDeleteRenderbuffers(1, &depthRbo);
                depthRbo = 0u;
                sceneDepthW_ = 0u;
                sceneDepthH_ = 0u;
            }
            curW = w;
            curH = h;
            gpuState_.invalidate_fbo();
        }
        void ensure_scene_fbo_depth_attached(
            GLuint fbo, GLuint &depthRbo, u32 w, u32 h
        ) noexcept
        {
            assert(fbo != 0u && w > 0u && h > 0u);
            if (depthRbo != 0u && sceneDepthW_ == w && sceneDepthH_ == h)
                return;
            if (!depthRbo) glGenRenderbuffers(1, &depthRbo);
            glBindRenderbuffer(GL_RENDERBUFFER, depthRbo);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRbo);
            sceneDepthW_ = w;
            sceneDepthH_ = h;
            gpuState_.invalidate_fbo();
        }
        inline void ensure_l2_tile_fbos(u32 tileW, u32 tileH) noexcept
        {
            const u32 w = min<u32>(kL2TileDim, max<u32>(16u, tileW));
            const u32 h = min<u32>(kL2TileDim, max<u32>(16u, tileH));
            for (u32 i = 0u; i < 2u; ++i)
            {
                ensure_fbo_target(l2TileFbo_[i], l2TileTex_[i], l2TileW_[i], l2TileH_[i], w, h, GL_LINEAR);
            }
        }
        // Unified FrameDirty<Slots, Spatial<256>> for 4K Disjoint Multi-Rect Partial Update (0 duplicate struct!)
        void release_pass_rt(PassRenderTarget& rt) noexcept
        {
            if (rt.fbo != 0u) { glDeleteFramebuffers(1, &rt.fbo); rt.fbo = 0u; }
            if (rt.tex != 0u) { glDeleteTextures(1, &rt.tex);     rt.tex = 0u; }
            rt.width = 0u;
            rt.height = 0u;
            rt.internalFmt = 0u;
        }

        inline void apply_blend(Blend op, GLuint whiteTex) noexcept
        {
            static_assert(kBlendFactors[static_cast<usize>(Blend::Normal)].srcRGB == GL_ONE &&
                          kBlendFactors[static_cast<usize>(Blend::Normal)].dstRGB == GL_ONE_MINUS_SRC_ALPHA &&
                          kBlendFactors[static_cast<usize>(Blend::Invert)].srcRGB == GL_ONE_MINUS_DST_COLOR &&
                          kBlendFactors[static_cast<usize>(Blend::Multiply)].srcRGB == GL_DST_COLOR &&
                          kBlendFactors[static_cast<usize>(Blend::Erase)].srcRGB == GL_ZERO &&
                          kBlendFactors[static_cast<usize>(Blend::Sweep)].srcRGB == GL_DST_ALPHA &&
                          kBlendFactors[static_cast<usize>(Blend::SweepAdd)].dstRGB == GL_ONE &&
                          kBlendFactors[static_cast<usize>(Blend::Intersect)].dstRGB == GL_ZERO &&
                          kBlendFactors[static_cast<usize>(Blend::Clip)].dstRGB == GL_SRC_ALPHA &&
                          kBlendFactors[static_cast<usize>(Blend::SubtractInv)].srcRGB == GL_ONE_MINUS_DST_ALPHA &&
                          kBlendFactors[static_cast<usize>(Blend::Exclude)].dstRGB == GL_ONE_MINUS_SRC_ALPHA,
                          "kBlendFactors ABI must match <GLES3/gl3.h>");
            if (op == activeBlend_) [[likely]] return;
            const bool wasOpaque = item_fx_batcher().opaquePass;
            flush_batch_pass(whiteTex);
            if (wasOpaque) item_fx_batcher().opaquePass = true;
            gpuState_.set_blend<true>();
            const usize idx = static_cast<usize>(op);
            assert(idx < static_cast<usize>(Blend::Nb));
            const BlendFactors& bf = kBlendFactors[idx];
            gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
            activeBlend_ = op;
        }

        // Tier-B Tight Tile-Scissor Backdrop Snapshot (~3-8% of 1080p VRAM bandwidth!)
        inline void blit_tight_backdrop_aabb(
            GLuint srcFbo, u32 sw, u32 sh,
            float x0, float y0, float x1, float y1) noexcept
        {
            if (sw == 0u || sh == 0u) return;
            if (backdropFbo_ == 0u || backdropW_ != sw || backdropH_ != sh)
            {
                GLenum fmt = GL_RGBA8;
                ensure_fbo_target_fmt(backdropFbo_, backdropTex_, backdropW_, backdropH_, fmt, sw, sh, GL_LINEAR, GL_RGBA8);
            }
            const i32 ix0 = clamp<i32>(static_cast<i32>(std::floor(x0)), 0, static_cast<i32>(sw));
            const i32 ix1 = clamp<i32>(static_cast<i32>(std::ceil(x1)),  0, static_cast<i32>(sw));
            const i32 iy0 = clamp<i32>(static_cast<i32>(std::floor(y0)), 0, static_cast<i32>(sh));
            const i32 iy1 = clamp<i32>(static_cast<i32>(std::ceil(y1)),  0, static_cast<i32>(sh));
            if (ix1 <= ix0 || iy1 <= iy0) return;
            const i32 glY0 = static_cast<i32>(sh) - iy1;
            const i32 glY1 = static_cast<i32>(sh) - iy0;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, srcFbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, backdropFbo_);
            glBlitFramebuffer(ix0, glY0, ix1, glY1, ix0, glY0, ix1, glY1, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            gpuState_.invalidate_fbo();
            gpuState_.bind_framebuffer(srcFbo, sw, sh);
#if defined(__EMSCRIPTEN__)
            fuseGpu_.bind_backdrop_tex(gpuState_, backdropTex_);
#endif
        }

        inline bool execute_item_gpu_spec(
            const QuadPlanes &qp,
            u32 idx,
            const Spec &spec,
            GLuint whiteTex,
            GLuint customInTex = 0u,
            const Vec4f *customRect = nullptr,
            bool zeroRot = false,
            float customAlpha = -1.0f,
            bool constAlphaBlend = false) noexcept
        {
#if defined(__EMSCRIPTEN__)
            const GLuint targetFbo = gpuState_.currentFbo;
            const u32 targetW      = gpuState_.currentViewportW;
            const u32 targetH      = gpuState_.currentViewportH;
            assert(targetW > 0u && targetH > 0u);
            const Vec4f r4 = customRect ? *customRect : qp.rect4[idx];
            if (r4.z <= 0.0f || r4.w <= 0.0f) return false;
            const Vec4f xf = qp.xform4[idx];
            const float rotVal = zeroRot ? 0.0f : xf.z;
            const float alpha = (customAlpha >= 0.0f) ? customAlpha : (customRect ? 1.0f : qp.color4[idx].w);
            const float fxAlpha = constAlphaBlend ? 1.0f : alpha;
            const QuadMeta m = qp.meta[idx];
            const u32 texId = qp.texIds[idx];

            const bool wasOpaque = item_fx_batcher().opaquePass;
            flush_batch_pass(whiteTex);
            if (wasOpaque) item_fx_batcher().opaquePass = true;

            const float pad = customRect ? 0.0f : static_cast<float>(spec.padPx) * currentUnitScale_;
            const bool needAuxBackdrop =
                ((spec.flags & spec_f::BACKDROP) != 0u) || (spec.blendVal == static_cast<u8>(Blend::Shader));
            if (needAuxBackdrop)
            {
                const Rect<float> ab = qp.viewport_aabb(idx);
                const float ex0 = max(0.0f, ab.x0 - pad);
                const float ey0 = max(0.0f, ab.y0 - pad);
                const float ex1 = min(static_cast<float>(targetW), ab.x1 + pad);
                const float ey1 = min(static_cast<float>(targetH), ab.y1 + pad);
                if (ex1 > ex0 && ey1 > ey0)
                {
                    blit_tight_backdrop_aabb(targetFbo, targetW, targetH, ex0, ey0, ex1, ey1);
                }
            }

            auto& activePos = scene_pos();
            const float timeSec = static_cast<float>(currentFrameNowMs_ * 0.001);
            const float bass = activePos.music_script().sample_level(currentFrameNowMs_ >= 0.0 ? currentFrameNowMs_ : 0.0);

            // HOT PATH: 0 if, 0 pointer chasing, 0 EffectRegistry/EffectArena lookups (pre-validated at Cold Admission Gate!)
            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls(
                activePos.specs(), spec, m.slot, timeSec, bass, fxAlpha, calls);

            if (!itemSpecPlanTT_) [[unlikely]] {
                itemSpecPlanTT_ = make_unique_aligned<ItemSpecPlanTT>();
            }
            const u32 itemW = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
            const u32 itemH = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
            const Key planKey = hash_mix64(
                spec.key ^ (static_cast<u64>(m.slot) << 40),
                (static_cast<u64>(itemW) << 16) | static_cast<u64>(itemH)) | 1ULL;
            bool planHit = false;
            auto* planEntry = itemSpecPlanTT_->probe_or_allocate(planKey, planHit);
            effect::Plan& itemPlan = planEntry->payload;
            if (!planHit) itemPlan.epochCount = 0u;
            itemPlan.compile_or_patch(
                itemPlan, calls, callCnt, itemW, itemH, effect_algebra::TileSum::full_active(), &activePos.fx_arena());
            if (itemPlan.epochCount == 0u) return false;

            // P0-4: Decode Planar Y(R8)+UV(RG8) video (tier >= 5) into RGBA8 scratch RT in native Y-down orientation
            // before running any single-sampler2D item shader (prevents solid-red monochrome sampling!).
            u32 planarRtIdx = INVALID_U32;
            GLuint inTex = (customInTex != 0u) ? customInTex : ((texId != 0u) ? texId : whiteTex);
            if (customInTex == 0u && texId != 0u)
            {
                if (const Render::TexArrayRef* taP = lookup_texture_array(texId); taP != nullptr && taP->tier >= 5u)
                {
                    const u32 decW = max<u32>(1u, static_cast<u32>(taP->nat_width() > 0.0f ? taP->nat_width() : static_cast<float>(itemW)));
                    const u32 decH = max<u32>(1u, static_cast<u32>(taP->nat_height() > 0.0f ? taP->nat_height() : static_cast<float>(itemH)));
                    planarRtIdx = acquire_group_rt(decW, decH);
                    const GLuint pFbo = groupRtPool_[planarRtIdx].fbo;
                    const GLuint pTex = groupRtPool_[planarRtIdx].tex;
                    const GLuint savedFbo = gpuState_.currentFbo;
                    const u32    savedW   = gpuState_.currentViewportW;
                    const u32    savedH   = gpuState_.currentViewportH;
                    const bool   savedSc  = gpuState_.scissorEnabled;
                    const bool   savedDt  = gpuState_.depthTestEnabled;
                    const bool   savedDw  = gpuState_.depthWriteEnabled;
                    const bool   savedBl  = gpuState_.blendEnabled;
                    gpuState_.bind_framebuffer(pFbo, decW, decH);
                    if constexpr (arch::kAggressiveTbdrDiscard) { gpuState_.discard_color_attachment(GL_FRAMEBUFFER); }
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();
                    const Surface identSf{};
                    draw_css_surface_quad(
                        identSf, 0.0f, 0.0f, static_cast<float>(decW), static_cast<float>(decH),
                        static_cast<float>(decW) * 0.5f, static_cast<float>(decH) * 0.5f, 0.0f,
                        0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                        texId, QUAD_MODE_TEXTURE, 0u, 0.0f, whiteTex, nullptr, true, nullptr);
                    gpuState_.bind_framebuffer(savedFbo, savedW, savedH);
                    if (savedSc) gpuState_.set_scissor<true>();
                    if (savedDt) gpuState_.set_depth_test<true>();
                    if (savedDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                    if (savedBl) gpuState_.set_blend<true>(); else gpuState_.set_blend<false>();
                    inTex = pTex;
                }
            }
            const float invTargetW2    =  2.0f / static_cast<float>(targetW);
            const float negInvTargetH2 = -2.0f / static_cast<float>(targetH);
            const float ndcZ = (currentInvMaxZ_ > 0.0f)
                ? (0.995f - static_cast<float>(currentQuadZRank_ + 1u) * currentInvMaxZ_)
                : 0.0f;

            bool drew = false;
            gpuState_.bind_vao(get_quad_vao());
            const u32 gridN = static_cast<u32>(spec.gridN);
            if (itemPlan.epochCount == 1u)
            {
                if (wasOpaque)
                {
                    gpuState_.set_blend<false>();
                }
                else
                {
                    gpuState_.set_blend<true>();
                    if (constAlphaBlend && !spec.hw_blend())
                    {
                        glBlendColor(0.0f, 0.0f, 0.0f, alpha);
                        gpuState_.set_blend_func_separate(
                            GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA,
                            GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA);
                    }
                    else if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                    else                      gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                }
                if (fuseGpu_.run_item_quad(gpuState_, 
                        itemPlan, itemPlan.epochs[0], inTex,
                        r4.x - active_origin_x(), r4.y - active_origin_y(), r4.z, r4.w,
                        xf.x - active_origin_x(), xf.y - active_origin_y(), rotVal, pad,
                        invTargetW2, negInvTargetH2, ndcZ, gridN))
                {
                    if (gridN > 1u) glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(gridN * gridN * 6u));
                    else            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    drew = true;
                }
            }
            else
            {
                // Multi-epoch item shader ping-pong (e.g. CSS `hue-rotate() saturate() drop-shadow()`):
                // Intermediate epochs preserve alpha=1.0 in self-dual Y-down FBO space; final epoch composites at item alpha.
                for (u32 e = 0u; e + 1u < itemPlan.epochCount; ++e)
                {
                    const effect::Epoch& ep = itemPlan.epochs[e];
                    if (ep.tapeVec4Count > 0u)
                    {
                        itemPlan.paramTape[static_cast<u32>(ep.tapeVec4Begin) * 4u + 3u] = 1.0f;
                    }
                }
                const u32 ppW = max<u32>(1u, static_cast<u32>(std::ceil(r4.z + pad * 2.0f)));
                const u32 ppH = max<u32>(1u, static_cast<u32>(std::ceil(r4.w + pad * 2.0f)));
                const u32 rtA = acquire_group_rt(ppW, ppH);
                const u32 rtB = (itemPlan.epochCount > 2u) ? acquire_group_rt(ppW, ppH) : INVALID_U32;
                const bool prevSc = gpuState_.scissorEnabled;
                const bool prevDt = gpuState_.depthTestEnabled;
                const bool prevDw = gpuState_.depthWriteEnabled;
                gpuState_.set_scissor<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.set_blend<false>();
                GLuint curInTex = inTex;
                const float invW2 = 2.0f / static_cast<float>(ppW);
                const float posH2 = 2.0f / static_cast<float>(ppH); // Keep intermediate FBOs in self-dual Y-down (v=0 at top)!
                for (u32 e = 0u; e + 1u < itemPlan.epochCount; ++e)
                {
                    const u32 dstIdx = ((e & 1u) == 0u || rtB == INVALID_U32) ? rtA : rtB;
                    const PassRenderTarget& dstRt = groupRtPool_[dstIdx];
                    gpuState_.bind_framebuffer(dstRt.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    const float eQX  = (e == 0u) ? pad : 0.0f;
                    const float eQY  = (e == 0u) ? pad : 0.0f;
                    const float eQW  = (e == 0u) ? r4.z : static_cast<float>(ppW);
                    const float eQH  = (e == 0u) ? r4.w : static_cast<float>(ppH);
                    const float ePad = (e == 0u) ? pad : 0.0f;
                    if (fuseGpu_.run_item_quad(gpuState_, 
                            itemPlan, itemPlan.epochs[e], curInTex,
                            eQX, eQY, eQW, eQH,
                            ppW * 0.5f, ppH * 0.5f, 0.0f, ePad,
                            invW2, posH2, 0.0f, 1u))
                    {
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                        curInTex = dstRt.tex;
                    }
                }
                gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                if (prevSc) gpuState_.set_scissor<true>();
                if (prevDt) gpuState_.set_depth_test<true>();
                if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                if (wasOpaque)
                {
                    gpuState_.set_blend<false>();
                }
                else
                {
                    gpuState_.set_blend<true>();
                    if (constAlphaBlend && !spec.hw_blend())
                    {
                        glBlendColor(0.0f, 0.0f, 0.0f, alpha);
                        gpuState_.set_blend_func_separate(
                            GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA,
                            GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA);
                    }
                    else if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                    else                      gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                }
                if (fuseGpu_.run_item_quad(gpuState_, 
                        itemPlan, itemPlan.epochs[itemPlan.epochCount - 1u], curInTex,
                        r4.x - pad - active_origin_x(), r4.y - pad - active_origin_y(),
                        static_cast<float>(ppW), static_cast<float>(ppH),
                        xf.x - active_origin_x(), xf.y - active_origin_y(), rotVal, 0.0f,
                        invTargetW2, negInvTargetH2, ndcZ, gridN))
                {
                    if (gridN > 1u) glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(gridN * gridN * 6u));
                    else            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    drew = true;
                }
                release_group_rt(rtA);
                if (rtB != INVALID_U32) release_group_rt(rtB);
            }

            if (planarRtIdx != INVALID_U32)
            {
                release_group_rt(planarRtIdx);
            }
            if (constAlphaBlend || activeBlend_ != Blend::Normal)
            {
                gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                activeBlend_ = Blend::Normal;
            }
            return drew;
#else
            (void)qp; (void)idx; (void)spec; (void)whiteTex;
            (void)customInTex; (void)customRect; (void)zeroRot; (void)customAlpha; (void)constAlphaBlend;
            return false;
#endif
        }

        // ====================================================================
        // UNIFIED SURFACE PROJECTION ENGINE (CENTRAL & PARALLEL / DROP-SHADOW)
        // Single Physical Law: P'(P) = C + k * (P - C) + delta (Proj::transform)
        //   - Central Projection (parallel=0): invisible math center C, k=(A+B)/A
        //   - Parallel / Shadow  (parallel=1): C=infinity -> k=1, pure shift delta
        // Driven strictly by SCHEMA_FLAG_PROJECTIVE + Spec::has_project().
        // Zero hardcoded effect names; supports built-in, CSS drop-shadow, AND
        // standalone .zip / .glsl projective shaders with optional 2-pass blur!
        // ====================================================================
        inline bool read_surface_proj(
            const Spec& spec, float targetW, float targetH, float scaleX, float scaleY,
            effect_registry::Proj& out
        ) noexcept
        {
            out = effect_registry::Proj{
                targetW * 0.5f, targetH * 0.5f,
                500.0f, 250.0f,
                0.0f, 0.0f, 0.0f,
                0u, 0u, 0u
            };
            const auto& activePos = scene_pos();
            const Span<const GpuFxEntry> entries = activePos.specs().gpu_fx(spec);
            const auto& fxReg   = effect_registry::EffectRegistry::instance();
            const auto& fxArena = activePos.fx_arena();
            const float avgScale = 0.5f * (scaleX + scaleY);
            for (u32 i = 0u; i < entries.size(); ++i)
            {
                const GpuFxEntry& e = entries[i];
                if ((e.entryFlags & gpu_fx_f::PROJECT) == 0u) continue;
                const auto* sc = fxReg.get_schema(e.schemaId);
                if (!sc) return false;
                const u32 meta = sc->stageMeta;
                const bool isPar = effect_registry::proj_is_parallel(meta);
                out.parallel  = isPar ? 1u : 0u;
                out.layerMode = isPar ? 1u : 0u; // Parallel/Drop-Shadow defaults BehindSelf; Central defaults UnifiedPlane
                const float* rp = (e.blockFloatCount > 0u) ? fxArena.reg_ptr(e.blockRegOff) : nullptr;
                if (rp)
                {
                    const u8 rC   = effect_registry::proj_reg_center(meta);
                    const u8 rA   = effect_registry::proj_reg_a(meta);
                    const u8 rB   = effect_registry::proj_reg_b(meta);
                    const u8 rOff = effect_registry::proj_reg_offset(meta);
                    const u8 rBl  = effect_registry::proj_reg_blur(meta);
                    const u8 rM   = effect_registry::proj_reg_mode(meta);
                    if (!isPar && rC < effect_registry::PROJ_REG_NONE && (static_cast<u32>(rC) + 1u) < e.blockFloatCount)
                    {
                        out.cx = rp[rC] * targetW;
                        out.cy = rp[rC + 1u] * targetH;
                    }
                    if (!isPar && rA < effect_registry::PROJ_REG_NONE && rA < e.blockFloatCount) out.a = rp[rA];
                    if (!isPar && rB < effect_registry::PROJ_REG_NONE && rB < e.blockFloatCount) out.b = rp[rB];
                    if (rOff < effect_registry::PROJ_REG_NONE && (static_cast<u32>(rOff) + 1u) < e.blockFloatCount)
                    {
                        out.offX = rp[rOff]      * scaleX;
                        out.offY = rp[rOff + 1u] * scaleY;
                    }
                    if (isPar && rBl < effect_registry::PROJ_REG_NONE && rBl < e.blockFloatCount)
                    {
                        out.blurPx = max(0.0f, rp[rBl]) * avgScale;
                    }
                    if (rM < effect_registry::PROJ_REG_NONE && rM < e.blockFloatCount)
                    {
                        const i32 mi = static_cast<i32>(std::floor(rp[rM] + 0.5f));
                        out.layerMode = static_cast<u8>(clamp<i32>(mi, 0, 2));
                    }
                }
                if (!isPar && out.layerMode == 0u && out.b < 0.0f) out.layerMode = 2u; // Physically between C and object -> InFront
                return true;
            }
            return false;
        }

        inline bool execute_item_proj_spec(
            const Spec& spec,
            u16 slot,
            GLuint bitmapTex,
            const effect_registry::Proj& proj,
            const Vec4f& projRect,
            const Vec4f& projXform,
            float itemAlpha,
            GLuint whiteTex
        ) noexcept
        {
#if defined(__EMSCRIPTEN__)
            const GLuint targetFbo = gpuState_.currentFbo;
            const u32 targetW      = gpuState_.currentViewportW;
            const u32 targetH      = gpuState_.currentViewportH;
            if (targetW == 0u || targetH == 0u || projRect.z <= 0.0f || projRect.w <= 0.0f || bitmapTex == 0u) return false;

            auto& activePos = scene_pos();
            const float timeSec = static_cast<float>(currentFrameNowMs_ * 0.001);
            const float bass    = currentFrameBass_;
            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls<true>(
                activePos.specs(), spec, slot, timeSec, bass, itemAlpha, calls);
            if (callCnt == 0u) return false;

            if (!itemSpecPlanTT_) [[unlikely]] {
                itemSpecPlanTT_ = make_unique_aligned<ItemSpecPlanTT>();
            }
            const u32 itemW = max<u32>(1u, static_cast<u32>(projRect.z + 0.5f));
            const u32 itemH = max<u32>(1u, static_cast<u32>(projRect.w + 0.5f));
            const Key planKey = hash_mix64(
                spec.key ^ (static_cast<u64>(slot) << 40) ^ 0x50524F4A5F504C4EULL,
                (static_cast<u64>(itemW) << 16) | static_cast<u64>(itemH)) | 1ULL;
            bool planHit = false;
            auto* planEntry = itemSpecPlanTT_->probe_or_allocate(planKey, planHit);
            effect::Plan& projPlan = planEntry->payload;
            if (!planHit) projPlan.epochCount = 0u;
            projPlan.compile_or_patch(
                projPlan, calls, callCnt, itemW, itemH, effect_algebra::TileSum::full_active(), &activePos.fx_arena());
            if (projPlan.epochCount == 0u) return false;

            const float invTargetW2    =  2.0f / static_cast<float>(targetW);
            const float negInvTargetH2 = -2.0f / static_cast<float>(targetH);
            const float ox = active_origin_x();
            const float oy = active_origin_y();
            bool drew = false;
            gpuState_.bind_vao(get_quad_vao());

            const float blurR = clamp(proj.blurPx, 0.0f, 128.0f);
            if (blurR > 0.25f)
            {
                // Optical Penumbra / Soft Drop-Shadow via shared SSOT 2-pass separable `css_blur_1d`
                // Pass 0: projPlan -> rtA (centered inside pad halo)
                // Pass 1: css_blur_1d H (rtA -> rtB)
                // Pass 2: css_blur_1d V (rtB -> targetFbo DIRECTLY at expanded rotated quad — 0 extra blit!)
                auto& fxReg = effect_registry::EffectRegistry::instance();
                const u16 blurSid = fxReg.find_or_builtin("css_blur_1d");
                const auto* blurSc = (blurSid != 0u) ? fxReg.get_schema(blurSid) : nullptr;
                if (blurSc != nullptr)
                {
                    const u32 pad = clamp<u32>(static_cast<u32>(std::ceil(blurR * 1.5f)) + 2u, 2u, 128u);
                    const u32 ppW = clamp<u32>(itemW + pad * 2u, 1u, 4096u);
                    const u32 ppH = clamp<u32>(itemH + pad * 2u, 1u, 4096u);
                    const u32 rtA = acquire_group_rt(ppW, ppH);
                    const u32 rtB = acquire_group_rt(ppW, ppH);
                    const PassRenderTarget& prtA = groupRtPool_[rtA];
                    const PassRenderTarget& prtB = groupRtPool_[rtB];
                    const bool prevSc = gpuState_.scissorEnabled;
                    const bool prevDt = gpuState_.depthTestEnabled;
                    const bool prevDw = gpuState_.depthWriteEnabled;

                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();

                    GLuint curInTex = bitmapTex;
                    u32 midA = INVALID_U32, midB = INVALID_U32;
                    if (projPlan.epochCount > 1u)
                    {
                        for (u32 e = 0u; e + 1u < projPlan.epochCount; ++e)
                        {
                            const effect::Epoch& ep = projPlan.epochs[e];
                            if (ep.tapeVec4Count > 0u) projPlan.paramTape[static_cast<u32>(ep.tapeVec4Begin) * 4u + 3u] = 1.0f;
                        }
                        const u32 mW = clamp<u32>(itemW, 1u, 4096u);
                        const u32 mH = clamp<u32>(itemH, 1u, 4096u);
                        midA = acquire_group_rt(mW, mH);
                        midB = (projPlan.epochCount > 2u) ? acquire_group_rt(mW, mH) : INVALID_U32;
                        const float invMW2 =  2.0f / static_cast<float>(mW);
                        const float negMH2 = -2.0f / static_cast<float>(mH);
                        for (u32 e = 0u; e + 1u < projPlan.epochCount; ++e)
                        {
                            const u32 dstIdx = ((e & 1u) == 0u || midB == INVALID_U32) ? midA : midB;
                            const PassRenderTarget& dstRt = groupRtPool_[dstIdx];
                            gpuState_.bind_texture<0>(0);
                            gpuState_.bind_framebuffer(dstRt.fbo, mW, mH);
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            if (fuseGpu_.run_item_quad(gpuState_, 
                                    projPlan, projPlan.epochs[e], curInTex,
                                    0.0f, 0.0f, static_cast<float>(mW), static_cast<float>(mH),
                                    static_cast<float>(mW) * 0.5f, static_cast<float>(mH) * 0.5f, 0.0f, 0.0f,
                                    invMW2, negMH2, 0.0f, 1u))
                            {
                                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                                curInTex = dstRt.tex;
                            }
                        }
                    }

                    // Pass 0: Draw final projection color/silhouette epoch centered inside padded rtA
                    const float invPpW2 =  2.0f / static_cast<float>(ppW);
                    const float negPpH2 = -2.0f / static_cast<float>(ppH);
                    gpuState_.bind_texture<0>(0);
                    gpuState_.bind_framebuffer(prtA.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    const bool pass0Ok = fuseGpu_.run_item_quad(gpuState_, 
                        projPlan, projPlan.epochs[projPlan.epochCount - 1u], curInTex,
                        static_cast<float>(pad), static_cast<float>(pad),
                        static_cast<float>(itemW), static_cast<float>(itemH),
                        static_cast<float>(pad) + static_cast<float>(itemW) * 0.5f,
                        static_cast<float>(pad) + static_cast<float>(itemH) * 0.5f,
                        0.0f, 0.0f, invPpW2, negPpH2, 0.0f, 1u);
                    if (pass0Ok) glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                    if (midA != INVALID_U32) release_group_rt(midA);
                    if (midB != INVALID_U32) release_group_rt(midB);

                    if (pass0Ok)
                    {
                        effect::FxCall bCalls[2];
                        bCalls[0].algebraWord = blurSc->algebraWord;
                        bCalls[0].effectHash  = blurSc->effectHash;
                        bCalls[0].schemaId    = blurSid;
                        bCalls[0].alpha       = 1.0f;
                        bCalls[1]             = bCalls[0];
                        const Key blurKey = hash_mix64(
                            0x424C55525F50524FULL ^ static_cast<u64>(blurSid),
                            (static_cast<u64>(ppW) << 16) | static_cast<u64>(ppH)) | 1ULL;
                        bool bHit = false;
                        auto* bEntry = itemSpecPlanTT_->probe_or_allocate(blurKey, bHit);
                        effect::Plan& blurPlan = bEntry->payload;
                        if (!bHit) blurPlan.epochCount = 0u;
                        blurPlan.compile_or_patch(
                            blurPlan, bCalls, 2u, ppW, ppH, effect_algebra::TileSum::full_active());
                        if (blurPlan.epochCount == 2u &&
                            blurPlan.epochs[0].tapeVec4Count >= 2u &&
                            blurPlan.epochs[1].tapeVec4Count >= 2u)
                        {
                            const u32 t0 = static_cast<u32>(blurPlan.epochs[0].tapeVec4Begin) * 4u;
                            const u32 t1 = static_cast<u32>(blurPlan.epochs[1].tapeVec4Begin) * 4u;
                            blurPlan.paramTape[t0 + 3u] = 1.0f;
                            blurPlan.paramTape[t0 + 4u] = 1.0f;
                            blurPlan.paramTape[t0 + 5u] = 0.0f;
                            blurPlan.paramTape[t0 + 6u] = blurR;
                            blurPlan.paramTape[t1 + 3u] = 1.0f;
                            blurPlan.paramTape[t1 + 4u] = 0.0f;
                            blurPlan.paramTape[t1 + 5u] = 1.0f;
                            blurPlan.paramTape[t1 + 6u] = blurR;

                            // Pass 1 (Horizontal 1D Gaussian): rtA -> rtB
                            gpuState_.bind_texture<0>(0);
                            gpuState_.bind_framebuffer(prtB.fbo, ppW, ppH);
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            if (fuseGpu_.run_item_quad(gpuState_, 
                                    blurPlan, blurPlan.epochs[0], prtA.tex,
                                    0.0f, 0.0f, static_cast<float>(ppW), static_cast<float>(ppH),
                                    static_cast<float>(ppW) * 0.5f, static_cast<float>(ppH) * 0.5f, 0.0f, 0.0f,
                                    invPpW2, negPpH2, 0.0f, 1u))
                            {
                                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                                // Pass 2 (Vertical 1D Gaussian): rtB -> targetFbo DIRECTLY around exact pivot & rotation!
                                gpuState_.bind_texture<0>(0);
                                gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                                if (prevSc) gpuState_.set_scissor<true>();
                                if (prevDt) gpuState_.set_depth_test<true>();
                                if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                                gpuState_.set_blend<true>();
                                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                                else                 gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

                                const float padX = static_cast<float>(pad) * (projRect.z / static_cast<float>(itemW));
                                const float padY = static_cast<float>(pad) * (projRect.w / static_cast<float>(itemH));
                                if (fuseGpu_.run_item_quad(gpuState_, 
                                        blurPlan, blurPlan.epochs[1], prtB.tex,
                                        projRect.x - padX - ox, projRect.y - padY - oy,
                                        projRect.z + padX * 2.0f, projRect.w + padY * 2.0f,
                                        projXform.x - ox, projXform.y - oy, projXform.z, 0.0f,
                                        invTargetW2, negInvTargetH2, 0.0f, 1u))
                                {
                                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                                    drew = true;
                                }
                            }
                        }
                    }

                    if (!drew)
                    {
                        gpuState_.bind_texture<0>(0);
                        gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                        if (prevSc) gpuState_.set_scissor<true>();
                        if (prevDt) gpuState_.set_depth_test<true>();
                        if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                    }
                    release_group_rt(rtA);
                    release_group_rt(rtB);
                    gpuState_.bind_texture<0>(0);
                    if (activeBlend_ != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                    return drew;
                }
            }

            if (projPlan.epochCount == 1u)
            {
                gpuState_.set_blend<true>();
                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                else                 gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                if (fuseGpu_.run_item_quad(gpuState_, 
                        projPlan, projPlan.epochs[0], bitmapTex,
                        projRect.x - ox, projRect.y - oy, projRect.z, projRect.w,
                        projXform.x - ox, projXform.y - oy, projXform.z, 0.0f,
                        invTargetW2, negInvTargetH2, 0.0f, 1u))
                {
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    drew = true;
                }
            }
            else
            {
                for (u32 e = 0u; e + 1u < projPlan.epochCount; ++e)
                {
                    const effect::Epoch& ep = projPlan.epochs[e];
                    if (ep.tapeVec4Count > 0u) projPlan.paramTape[static_cast<u32>(ep.tapeVec4Begin) * 4u + 3u] = 1.0f;
                }
                const u32 ppW = clamp<u32>(itemW, 1u, 4096u);
                const u32 ppH = clamp<u32>(itemH, 1u, 4096u);
                const u32 rtA = acquire_group_rt(ppW, ppH);
                const u32 rtB = (projPlan.epochCount > 2u) ? acquire_group_rt(ppW, ppH) : INVALID_U32;
                const bool prevSc = gpuState_.scissorEnabled;
                const bool prevDt = gpuState_.depthTestEnabled;
                const bool prevDw = gpuState_.depthWriteEnabled;
                gpuState_.set_scissor<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.set_blend<false>();
                GLuint curInTex = bitmapTex;
                const float invW2 =  2.0f / static_cast<float>(ppW);
                const float negH2 = -2.0f / static_cast<float>(ppH);
                for (u32 e = 0u; e + 1u < projPlan.epochCount; ++e)
                {
                    const u32 dstIdx = ((e & 1u) == 0u || rtB == INVALID_U32) ? rtA : rtB;
                    const PassRenderTarget& dstRt = groupRtPool_[dstIdx];
                    gpuState_.bind_texture<0>(0);
                    gpuState_.bind_framebuffer(dstRt.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    if (fuseGpu_.run_item_quad(gpuState_, 
                            projPlan, projPlan.epochs[e], curInTex,
                            0.0f, 0.0f, static_cast<float>(ppW), static_cast<float>(ppH),
                            static_cast<float>(ppW) * 0.5f, static_cast<float>(ppH) * 0.5f, 0.0f, 0.0f,
                            invW2, negH2, 0.0f, 1u))
                    {
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                        curInTex = dstRt.tex;
                    }
                }
                gpuState_.bind_texture<0>(0);
                gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                if (prevSc) gpuState_.set_scissor<true>();
                if (prevDt) gpuState_.set_depth_test<true>();
                if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                gpuState_.set_blend<true>();
                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                else                 gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                if (fuseGpu_.run_item_quad(gpuState_, 
                        projPlan, projPlan.epochs[projPlan.epochCount - 1u], curInTex,
                        projRect.x - ox, projRect.y - oy, projRect.z, projRect.w,
                        projXform.x - ox, projXform.y - oy, projXform.z, 0.0f,
                        invTargetW2, negInvTargetH2, 0.0f, 1u))
                {
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    drew = true;
                }
                release_group_rt(rtA);
                if (rtB != INVALID_U32) release_group_rt(rtB);
            }
            gpuState_.bind_texture<0>(0);
            if (activeBlend_ != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
            return drew;
#else
            (void)spec; (void)slot; (void)bitmapTex; (void)proj; (void)projRect; (void)projXform; (void)itemAlpha; (void)whiteTex;
            return false;
#endif
        }

        template <bool OpaquePass = false>
        void begin_batch_pass(u32 width, u32 height, float invMaxZ = 0.0f) noexcept
        {
            const float fW = static_cast<float>(max<u32>(1u, width));
            const float fH = static_cast<float>(max<u32>(1u, height));
            batchInvW_      = 1.0f / fW;
            batchInvH_      = 1.0f / fH;
            batchInvMinDim_ = 1.0f / min(fW, fH);
            activeBlend_ = Blend::Normal;
            currentInvMaxZ_ = invMaxZ;
            item_fx_batcher().opaquePass = OpaquePass;
            if constexpr (OpaquePass)
            {
                currentBatchProgram_ = get_instanced_opaque_program();
                if (lastOpaqueResW_ != width || lastOpaqueResH_ != height || lastOpaqueInvMaxZ_ != invMaxZ)
                {
                    gpuState_.use_program(currentBatchProgram_);
                    if (lastOpaqueResW_ != width || lastOpaqueResH_ != height)
                    {
                        glUniform4f(locOpaqueVp_, fW, fH, 2.0f * batchInvW_, -2.0f * batchInvH_);
                        lastOpaqueResW_ = width;
                        lastOpaqueResH_ = height;
                    }
                    if (lastOpaqueInvMaxZ_ != invMaxZ)
                    {
                        glUniform1f(locOpaqueInvMaxZ_, invMaxZ);
                        lastOpaqueInvMaxZ_ = invMaxZ;
                    }
                }
            }
            else
            {
                currentBatchProgram_ = get_instanced_program();
                if (lastInstancedResW_ != width || lastInstancedResH_ != height || lastInstancedInvMaxZ_ != invMaxZ)
                {
                    gpuState_.use_program(currentBatchProgram_);
                    if (lastInstancedResW_ != width || lastInstancedResH_ != height)
                    {
                        glUniform4f(locInstancedVp_, fW, fH, 2.0f * batchInvW_, -2.0f * batchInvH_);
                        lastInstancedResW_ = width;
                        lastInstancedResH_ = height;
                    }
                    if (lastInstancedInvMaxZ_ != invMaxZ)
                    {
                        glUniform1f(locInstancedInvMaxZ_, invMaxZ);
                        lastInstancedInvMaxZ_ = invMaxZ;
                    }
                }
            }
            instanced_batch().advance_ring();
            boundTexCount_ = 0;
            currentQuadZRank_ = 0u;
        }
        template <bool FlushSurf = true>
        void flush_plain_batch_only(GLuint whiteTex) noexcept
        {
            if constexpr (FlushSurf)
            {
                if (surfBatchCount_ > 0u) [[unlikely]]
                {
                    flush_css_surface_batch(whiteTex, false);
                }
            }
            const u32 count = instanced_batch().count();
            if (count == 0)
            {
                boundTexCount_ = 0;
                return;
            }
            gpuState_.use_program(currentBatchProgram_);
            // Units 0..3: 4-tier GL_TEXTURE_2D_ARRAY (0 redundant GL calls via gpuState_ cache!)
            for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t)
            {
                gpuState_.bind_texture_array_dynamic(t, get_tex_array_handle(t));
            }
            // Units 4..7: 4 dynamic sampler2D slots (unused slots hold cached whiteTex sentinel)
            for (u32 i = 0u; i < MAX_DYN_TEX_SLOTS; ++i)
            {
                const GLuint dTex = (i < boundTexCount_) ? boundTextures_[i] : whiteTex;
                assert(dTex != 0u);
                gpuState_.bind_texture_dynamic(4u + i, dTex);
            }
            gpuState_.bind_vao(instanced_batch().current_vao());
            instanced_batch().flush();
            boundTexCount_ = 0;
        }
        void flush_batch_pass(GLuint whiteTex) noexcept
        {
            if (surfBatchCount_ > 0u) [[unlikely]]
            {
                flush_css_surface_batch(whiteTex);
            }
            if (item_fx_batcher().opaquePass)
            {
                // Phase-1 Early-Z: flush ultra-light plain opaque quads FIRST to populate Hi-Z before opaque ItemFX!
                flush_plain_batch_only(whiteTex);
                if (item_fx_batcher().chainCount > 0u) [[unlikely]]
                {
                    item_fx_batcher().flush_and_reset(*this, whiteTex);
                }
                item_fx_batcher().opaquePass = false;
                return;
            }
            if (item_fx_batcher().chainCount > 0u) [[unlikely]]
            {
                item_fx_batcher().flush_and_reset(*this, whiteTex);
            }
            flush_plain_batch_only(whiteTex);
        }
        void push_batch_quad(
            float x, float y, float w, float h,
            float pivotX, float pivotY, float rotRad,
            float r, float g, float b, float a,
            GLuint texId, float modeF, u32 bgPacked,
            float uvLeft, float uvTop, float uvRight, float uvBottom,
            GLuint whiteTex) noexcept
        {
            const float ox = active_origin_x();
            const float oy = active_origin_y();
            x -= ox;
            y -= oy;
            pivotX -= ox;
            pivotY -= oy;
            if (surfBatchCount_ > 0u) [[unlikely]]
            {
                flush_css_surface_batch(whiteTex);
            }
            if (!item_fx_batcher().opaquePass && item_fx_batcher().chainCount > 0u) [[unlikely]]
            {
                item_fx_batcher().flush_and_reset(*this, whiteTex);
            }
            if (instanced_batch().count() >= render::MAX_INSTANCED_QUADS)
            {
                flush_plain_batch_only(whiteTex);
            }
            const u32 mode = static_cast<u32>(modeF + 0.5f);
            u32 texTier = 4u;
            u32 texSlice = 0u;
            if (mode != QUAD_MODE_COLOR && texId != 0)
            {
                const Render::TexArrayRef *ta = lookup_texture_array(texId);
                if (ta != nullptr && ta->tier >= 5u) [[unlikely]]
                {
                    // Đòn 1B: Planar Y(R8) + UV(RG8) atomic 2-slot reservation in boundTextures_[4]
                    const GLuint uvTex = static_cast<GLuint>(lookup_planar_uv(texId));
                    i32 found = -1;
                    for (u32 i = 0u; i + 1u < boundTexCount_; ++i)
                    {
                        if (boundTextures_[i] == texId && boundTextures_[i + 1u] == uvTex)
                        {
                            found = static_cast<i32>(i);
                            break;
                        }
                    }
                    if (found < 0)
                    {
                        if (boundTexCount_ + 2u > MAX_DYN_TEX_SLOTS)
                        {
                            flush_plain_batch_only(whiteTex);
                        }
                        found = static_cast<i32>(boundTexCount_);
                        boundTextures_[boundTexCount_++] = texId;
                        boundTextures_[boundTexCount_++] = (uvTex != 0u) ? uvTex : whiteTex;
                    }
                    texTier  = ta->tier;
                    texSlice = static_cast<u32>(found);
                }
                else if (ta != nullptr && ta->is_array_slice())
                {
                    texTier  = ta->tier;
                    texSlice = ta->slice;
                    // Power-of-2 full-slice tiers (uvScale == 1.0): exact float32 kHalfTex inset happens in VS
                    // -> 0 CPU clamps & 0 u16 quantization drift on halfTexel!
                    if (ta->uvScaleX < 0.9999f || ta->uvScaleY < 0.9999f) [[unlikely]]
                    {
                        const float halfTexel = 0.5f / static_cast<float>(Render::kTexArrayTierDim[ta->tier]);
                        const float maxU = max(halfTexel, ta->uvScaleX - halfTexel);
                        const float maxV = max(halfTexel, ta->uvScaleY - halfTexel);
                        uvLeft   = clamp(uvLeft   * ta->uvScaleX, halfTexel, maxU);
                        uvRight  = clamp(uvRight  * ta->uvScaleX, halfTexel, maxU);
                        uvTop    = clamp(uvTop    * ta->uvScaleY, halfTexel, maxV);
                        uvBottom = clamp(uvBottom * ta->uvScaleY, halfTexel, maxV);
                    }
                }
                else
                {
                    // Dynamic sampler2D fallback (Glyph Atlas R8, Video frames, non-square Masked)
                    if (boundTexCount_ > 0u && boundTextures_[boundTexCount_ - 1u] == texId)
                    {
                        texSlice = boundTexCount_ - 1u;
                    }
                    else
                    {
                        i32 found = -1;
                        for (u32 i = 0; i < boundTexCount_; ++i)
                        {
                            if (boundTextures_[i] == texId)
                            {
                                found = static_cast<i32>(i);
                                break;
                            }
                        }
                        if (found == -1)
                        {
                            if (boundTexCount_ >= MAX_DYN_TEX_SLOTS)
                            {
                                flush_plain_batch_only(whiteTex);
                            }
                            found = static_cast<i32>(boundTexCount_);
                            boundTextures_[boundTexCount_++] = texId;
                        }
                        texSlice = static_cast<u32>(found);
                    }
                }
            }
            if (!instanced_batch().push_quad(
                    x, y, w, h,
                    pivotX, pivotY, rotRad,
                    r, g, b, a,
                    texTier, texSlice, mode, bgPacked,
                    uvLeft, uvTop, uvRight, uvBottom,
                    currentQuadZRank_, batchInvW_, batchInvH_)) [[unlikely]]
            {
                // Batch full (MAX_INSTANCED_QUADS reached): flush & push into fresh ring slice (0 fallback!)
                flush_plain_batch_only(whiteTex);
                instanced_batch().push_quad(
                    x, y, w, h,
                    pivotX, pivotY, rotRad,
                    r, g, b, a,
                    texTier, texSlice, mode, bgPacked,
                    uvLeft, uvTop, uvRight, uvBottom,
                    currentQuadZRank_, batchInvW_, batchInvH_);
            }
        }
        // Zero-shuffle SIMD128 hot path straight from aligned SoA Vec4f planes (r4, xf, c4) with unit Y-flip UV (0,1,1,0)!
        inline void push_batch_quad_unit_flip_v4(
            const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
            GLuint texId, u32 mode, GLuint whiteTex) noexcept
        {
            if (surfBatchCount_ > 0u) [[unlikely]]
            {
                flush_css_surface_batch(whiteTex);
            }
            if (!item_fx_batcher().opaquePass && item_fx_batcher().chainCount > 0u) [[unlikely]]
            {
                item_fx_batcher().flush_and_reset(*this, whiteTex);
            }
            if (instanced_batch().count() >= render::MAX_INSTANCED_QUADS) [[unlikely]]
            {
                flush_plain_batch_only(whiteTex);
            }
            u32 texTier = 4u;
            u32 texSlice = 0u;
            if (mode != QUAD_MODE_COLOR && texId != 0u)
            {
                const Render::TexArrayRef *ta = lookup_texture_array(texId);
                if (ta != nullptr && ta->is_array_slice()) [[likely]]
                {
                    if (ta->uvScaleX < 0.9999f || ta->uvScaleY < 0.9999f) [[unlikely]]
                    {
                        push_batch_quad(
                            r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, xf.z,
                            c4.x, c4.y, c4.z, c4.w,
                            texId, static_cast<float>(mode), 0u,
                            0.0f, 0.0f, 1.0f, 1.0f, whiteTex);
                        return;
                    }
                    texTier  = ta->tier;
                    texSlice = ta->slice;
                }
                else
                {
                    push_batch_quad(
                        r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, xf.z,
                        c4.x, c4.y, c4.z, c4.w,
                        texId, static_cast<float>(mode), 0u,
                        0.0f, 0.0f, 1.0f, 1.0f, whiteTex);
                    return;
                }
            }
            const float ox = active_origin_x();
            const float oy = active_origin_y();
            Vec4f adjR4, adjXf;
#if defined(__wasm_simd128__)
            const v128_t vOrig = wasm_f32x4_make(ox, oy, 0.0f, 0.0f);
            wasm_v128_store(adjR4.data(), wasm_f32x4_sub(wasm_v128_load(r4.data()), vOrig));
            wasm_v128_store(adjXf.data(), wasm_f32x4_sub(wasm_v128_load(xf.data()), vOrig));
#else
            adjR4 = Vec4f{ r4.x - ox, r4.y - oy, r4.z, r4.w };
            adjXf = Vec4f{ xf.x - ox, xf.y - oy, xf.z, xf.w };
#endif
            if (!instanced_batch().push_quad_unit_flip_v4(
                    adjR4, adjXf, c4, batchInvW_, batchInvH_,
                    texTier, texSlice, mode, currentQuadZRank_)) [[unlikely]]
            {
                flush_plain_batch_only(whiteTex);
                instanced_batch().push_quad_unit_flip_v4(
                    adjR4, adjXf, c4, batchInvW_, batchInvH_,
                    texTier, texSlice, mode, currentQuadZRank_);
            }
        }
        inline void emit_text_glyphs(
            const Position<> &pos,
            const GlyphRun &run,
            const QuadPlanes &qp,
            u32 idx,
            float boxX,
            float boxY,
            float boxW,
            float boxH,
            float alignBaseX,
            float baseTopY,
            float topMargin,
            float effPivotX,
            float effPivotY,
            GLuint glyphAtlasTex,
            GLuint whiteTex,
            bool wantDeco) noexcept
        {
            const u32 deco = run.decoFlags;
            const float rs = run.renderScale;
            const float supShift = run.supShift * rs;
            const float ascender = run.ascender * rs;
            const float baselineOffset = run.resolvedBaselineOffset * rs;
            const float rotRad = qp.xform4[idx].z;
            const Vec4f c4 = qp.color4[idx];
            const QuadMeta m = qp.meta[idx];
            const float r = c4.x;
            const float g = c4.y;
            const float b = c4.z;
            const float a = c4.w;

            const FrameBlock* const fbs = pos.frame_blocks();
            const bool skipSharpBg = (m.slot != ROOT_SLOT_SENTINEL) && fbs[m.slot].get_value<bool, fb_bit::HAS_SURFACE, 1>();
            const ColorRGBA bgCol = (m.textBgFlag && !skipSharpBg) ? law::resolve_sharp_text_bg(fbs[m.slot]) : ColorRGBA{0, 0, 0, 0};
            if (bgCol.w > OPACITY_EPSILON && boxW > 0.05f && boxH > 0.05f)
            {
                push_batch_quad(
                    boxX, boxY, boxW, boxH,
                    effPivotX, effPivotY, rotRad,
                    bgCol.x, bgCol.y, bgCol.z, bgCol.w,
                    0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                    0.0f, 0.0f, 1.0f, 1.0f,
                    whiteTex);
            }

            MultiArray<float, MAX_LINES_PER_CACHED_RUN> decoMinX;
            MultiArray<float, MAX_LINES_PER_CACHED_RUN> decoMaxX;
            MultiArray<float, MAX_LINES_PER_CACHED_RUN> decoAlpha;
            if (wantDeco)
            {
                for (u32 l = 0; l < run.lineCount; ++l)
                {
                    decoMinX[l] = RENDER_OFFSCREEN_BOUND;
                    decoMaxX[l] = -RENDER_OFFSCREEN_BOUND;
                    decoAlpha[l] = 0.0f;
                }
            }

            if (a <= OPACITY_EPSILON)
                return;
            for (u32 gi = 0; gi < run.glyphCount; ++gi)
            {
                const GlyphQuad &q = run.glyphs[gi];
                const float gx = alignBaseX + q.relX * rs;
                const float gy = baseTopY + q.relY * rs;
                const float gw = q.gw * rs;
                const float gh = q.gh * rs;
                if (wantDeco)
                {
                    const u32 line = q.line;
                    decoMinX[line] = std::fmin(decoMinX[line], gx);
                    decoMaxX[line] = std::fmax(decoMaxX[line], gx + gw);
                    decoAlpha[line] = std::fmax(decoAlpha[line], a);
                }
                push_batch_quad(
                    gx, gy, gw, gh,
                    effPivotX, effPivotY, rotRad,
                    r, g, b, a,
                    glyphAtlasTex, static_cast<float>(QUAD_MODE_TEXT), 0u,
                    q.u0, q.v0, q.u1, q.v1,
                    whiteTex);
            }
            if (wantDeco)
            {
                const float thick = std::fmax(1.0f, ascender * 0.075f);
                const float halfThick = thick * 0.5f;
                const float underOff = ascender * 0.14f - halfThick;
                const float strikeOff = -ascender * 0.32f - halfThick;
                const bool drawUnder = (deco & TextDecoration::Underline) != 0;
                const bool drawStrike = (deco & TextDecoration::Strikethrough) != 0;
                for (u32 l = 0; l < run.lineCount; ++l)
                {
                    const float lineW = decoMaxX[l] - decoMinX[l];
                    if (lineW <= 0.0f || decoAlpha[l] <= OPACITY_EPSILON)
                        continue;
                    const float baseY = topMargin + static_cast<float>(l) * (run.lineHeight * rs) + baselineOffset + supShift;
                    if (drawUnder)
                    {
                        push_batch_quad(
                            decoMinX[l], baseY + underOff, lineW, thick,
                            effPivotX, effPivotY, rotRad,
                            r, g, b, decoAlpha[l],
                            0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                            0.0f, 0.0f, 1.0f, 1.0f,
                            whiteTex);
                    }
                    if (drawStrike)
                    {
                        push_batch_quad(
                            decoMinX[l], baseY + strikeOff, lineW, thick,
                            effPivotX, effPivotY, rotRad,
                            r, g, b, decoAlpha[l],
                            0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                            0.0f, 0.0f, 1.0f, 1.0f,
                            whiteTex);
                    }
                }
            }
        }

        // Axiom B2 & B3: Existence-Driven Curved Text Renderer (0 `if`, 0 inner `for` per glyph!)
        inline void emit_curved_text_glyphs(
            const Position<> &pos,
            const curve_path::ArcCurve &cv,
            const GlyphRun &run,
            const QuadPlanes &qp,
            u32 idx,
            float boxX,
            float boxY,
            float boxW,
            float boxH,
            float contentX,
            float contentY,
            float contentW,
            float contentH,
            float effPivotX,
            float effPivotY,
            GLuint glyphAtlasTex,
            GLuint whiteTex) noexcept
        {
            const float rotRad = qp.xform4[idx].z;
            const Vec4f c4 = qp.color4[idx];
            const QuadMeta m = qp.meta[idx];
            const float r = c4.x;
            const float g = c4.y;
            const float b = c4.z;
            const float a = c4.w;

            const FrameBlock* const fbs = pos.frame_blocks();
            const bool skipSharpBg = (m.slot != ROOT_SLOT_SENTINEL) && fbs[m.slot].get_value<bool, fb_bit::HAS_SURFACE, 1>();
            const ColorRGBA bgCol = (m.textBgFlag && !skipSharpBg) ? law::resolve_sharp_text_bg(fbs[m.slot]) : ColorRGBA{0, 0, 0, 0};
            if (bgCol.w > OPACITY_EPSILON && boxW > 0.05f && boxH > 0.05f)
            {
                push_batch_quad(
                    boxX, boxY, boxW, boxH,
                    effPivotX, effPivotY, rotRad,
                    bgCol.x, bgCol.y, bgCol.z, bgCol.w,
                    0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                    0.0f, 0.0f, 1.0f, 1.0f,
                    whiteTex);
            }
            if (a <= OPACITY_EPSILON)
                return;

            const float safeCW = (contentW > 1.0f) ? contentW : cv.vbW;
            const float safeCH = (contentH > 1.0f) ? contentH : cv.vbH;
            const float scaleX = safeCW / cv.vbW;
            const float scaleY = safeCH / cv.vbH;
            const float avgScale = 0.5f * (scaleX + scaleY);
            const float invCurveScale = 1.0f / std::max(1e-4f, avgScale);

            float rawStart = cv.startOffsetVal;
            if ((cv.flags & 2u) != 0u && m.slot != ROOT_SLOT_SENTINEL)
            {
                rawStart = pos.slot_block(m.slot).get_value<float, text_reg::FLOW_WEIGHT>();
            }
            const float liveStartOffPx =
                cv.startOffsetPct * (rawStart * cv.totalLength * avgScale) +
                (1.0f - cv.startOffsetPct) * (rawStart * avgScale);
            const float effAlign = (cv.anchorFactor >= 0.0f) ? cv.anchorFactor : run.alignFactor;
            const float parentCos = std::cos(rotRad);
            const float parentSin = std::sin(rotRad);
            const float rs = run.renderScale;

            for (u32 gi = 0u; gi < run.glyphCount; ++gi)
            {
                const GlyphQuad &q = run.glyphs[gi];
                const float gws = q.gw * rs;
                const float ghs = q.gh * rs;
                const float glyphMidX = q.x * rs + gws * 0.5f;
                const float glyphNormOff = q.y * rs + ghs * 0.5f;
                const curve_path::GlyphPose pl = cv.place_glyph(
                    glyphMidX, glyphNormOff, gws, ghs,
                    run.lineWidths[q.line] * rs, static_cast<float>(q.line), run.lineHeight * rs,
                    effAlign, liveStartOffPx,
                    contentX, contentY, scaleX, scaleY, invCurveScale,
                    effPivotX, effPivotY, parentCos, parentSin, rotRad);
                push_batch_quad(
                    pl[0].x, pl[0].y, gws, ghs,
                    pl[0].z, pl[0].w, pl[1].x,
                    r, g, b, a * pl[1].y,
                    glyphAtlasTex, static_cast<float>(QUAD_MODE_TEXT), 0u,
                    q.u0, q.v0, q.u1, q.v1,
                    whiteTex);
            }
        }

        inline void emit_text_flow(
            Position<> &pos,
            const QuadPlanes &qp,
            u32 idx,
            GLuint glyphAtlasTex,
            GLuint whiteTex,
            bool forceNormalBlend = false) noexcept
        {
            const QuadMeta m = qp.meta[idx];
            const u8 cmdFlags = qp.flags[idx];
            const Vec4f r4 = qp.rect4[idx];
            const Vec4f xf = qp.xform4[idx];
            const Vec4f c4 = qp.color4[idx];
            auto &fa = pos.flows();
            const auto *fs = fa.get_slot(m.slot);
            if (!fs || fs->resolvedLineCount == 0u || fs->spanCount == 0u)
                return;

            const TextBlock &parentTb = pos.slot_block(m.slot);
            const CtrlNode &ctrlNode  = pos.ctrl(m.slot);
            const bool hasChildHook   = cn::has_hook(ctrlNode, HK_CHILD);
            const bool hasGlyphHook   = cn::has_hook(ctrlNode, HK_GLYPH);

            float curBass = currentFrameBass_;
            if (curBass == 0.0f && pos.music_script().totalSamples > 0u)
            {
                curBass = pos.music_script().sample_level(currentFrameNowMs_ >= 0.0 ? currentFrameNowMs_ : 0.0);
            }

            // Evaluate 4-Wide SIMD128 unit buckets into GlyphDyn[] when Units exist (0ns if none!)
            if ((cmdFlags & QCMD_HAS_UNITS) != 0u || fs->hasSpanUnits != 0u) [[unlikely]]
            {
                const TimelineItem &it = pos.item(m.slot);
                pos.eval_units_to_glyph_dyn(
                    m.slot, currentFrameNowMs_,
                    static_cast<double>(it.startMs),
                    static_cast<double>(max<TimePoint>(0, it.endMs - it.startMs)),
                    curBass, r4.x, r4.y, r4.z, r4.w
                );
            }

            const Spec *slotSpec = (!forceNormalBlend && (cmdFlags & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u)
                ? &pos.specs().at<false>(m.slot) : nullptr;
            const Blend slotBlend = (slotSpec && slotSpec->hw_blend()) ? slotSpec->blend() : Blend::Normal;
            if (slotBlend != Blend::Normal) [[unlikely]]
            {
                apply_blend(slotBlend, whiteTex);
            }

            const bool hasDynSlice    = (fs->dynBegin != INVALID_U32) && (fs->dynCap > 0u);
            const txt::GlyphDyn *const dynBase = hasDynSlice ? (fa.dyn_data() + fs->dynBegin) : nullptr;

            const float boundsX = r4.x;
            const float boundsY = r4.y;
            const float boundsW = r4.z;
            const float boundsH = r4.w;
            const bool hasExplicitW = (fs->flowFlags & txt::FLOW_EXPLICIT_W) != 0u;
            const bool hasExplicitH = (fs->flowFlags & txt::FLOW_EXPLICIT_H) != 0u;
            const float anchorX = parentTb.get_value<float, text_reg::ANCHOR_X>();
            const float anchorY = parentTb.get_value<float, text_reg::ANCHOR_Y>();
            const float safeSx = (fs->lastScaleX > 0.01f) ? fs->lastScaleX : 1.0f;
            const box::BoxPad scaledPad = box::pad_scaled(fs->pad, safeSx, safeSx);
            const box::TextBoxes rb = box::resolve_text_boxes(
                boundsX, boundsY, boundsW, boundsH,
                fs->resolvedBoxW, fs->resolvedBoxH,
                anchorX, anchorY,
                hasExplicitW, hasExplicitH,
                scaledPad);

            const float boxW = rb[0].z;
            const float boxH = rb[0].w;
            const float boxX = rb[0].x;
            const float boxY = rb[0].y;
            const float contentX = rb[1].x;
            float topMargin = rb[1].y;
            if (hasExplicitH)
            {
                const float totalLinesH = (fs->resolvedBoxH > 0.0f) ? fs->resolvedBoxH
                                                                    : (static_cast<float>(fs->resolvedLineCount) * fs->lineHeightPx);
                topMargin = rb[1].y + (rb[1].w - totalLinesH) * 0.5f;
            }

            const float effPivotX = boxX + boxW * 0.5f;
            const float effPivotY = boxY + boxH * 0.5f;
            const float rotRad = xf.z;
            const FrameBlock* const fbs = pos.frame_blocks();
            const bool skipSharpFlowBg = (m.slot != ROOT_SLOT_SENTINEL) && fbs[m.slot].get_value<bool, fb_bit::HAS_SURFACE, 1>();
            const ColorRGBA bgCol = (m.textBgFlag && !skipSharpFlowBg) ? law::resolve_sharp_text_bg(fbs[m.slot]) : ColorRGBA{0, 0, 0, 0};

            if (bgCol.w > OPACITY_EPSILON && boxW > 0.05f && boxH > 0.05f)
            {
                push_batch_quad(
                    boxX, boxY, boxW, boxH,
                    effPivotX, effPivotY, rotRad,
                    bgCol.x, bgCol.y, bgCol.z, bgCol.w,
                    0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                    0.0f, 0.0f, 1.0f, 1.0f,
                    whiteTex);
            }

            // Multi-span <text> opacity law: parent <text> opacity affects only its own background (bgCol above),
            // NOT child <span>s — each <span> renders with its own independent opacity (`ev[1].y`).
            // (Wrap <text> in a <div> when atomic post-bake fading of the entire entity is desired!)
            (void)c4;
            const ColorRGBA baseCol = rgba::from_packed(fbs[m.slot].get_value<u32, fb_reg::COLOR_RGBA>());
            const float parentR = baseCol.x;
            const float parentG = baseCol.y;
            const float parentB = baseCol.z;
            const float parentColorA = baseCol.w;

            const Mask<u64[4]> paintActiveMask = fa.compute_paint_mask_256(m.slot, currentFrameNowMs_) & fs->lastActiveMask;
            const txt::FlowGlyph *const glyphs = fa.glyphs_data();
            constexpr float invAtlas = 1.0f / static_cast<float>(NATIVE_GLYPH_ATLAS_SIZE);

            for (u32 wIdx = 0u; wIdx < 4u; ++wIdx)
            {
            u64 rem = paintActiveMask.words[wIdx];
            while (rem)
            {
                const u32 c = (wIdx << 6u) + static_cast<u32>(__builtin_ctzll(rem));
                rem &= rem - 1ULL;
                const u32 globalSpanIdx = fs->spanBegin + c;
                const txt::SpanMeta *sp = fa.get_span(globalSpanIdx);
                if (!sp || sp->glyphCount == 0u) continue;

                txt::SpanEval ev{};
                fa.eval_span_state(m.slot, c, currentFrameNowMs_, parentTb, curBass, ev);
                if (hasChildHook) [[unlikely]]
                {
                    TextBlock evBlk;
                    fa.eval_span_block(globalSpanIdx, fs->parentStartMs, currentFrameNowMs_, parentTb, evBlk);
                    const u32 baseCol = evBlk.get_value<u32, text_reg::COLOR>();
                    pos.fire_hook(m.slot, HK_CHILD, currentFrameNowMs_, &evBlk, c);
                    const float rawSx = evBlk.get_value<float, text_reg::SCALE_X>();
                    const float rawY1 = evBlk.get_value<float, text_reg::Y1>();
                    const float hsx = (rawSx > 0.001f) ? rawSx : 1.0f;
                    const float hsy = (rawY1 > 0.001f) ? rawY1 : hsx;
                    ev[0]   = Vec4f{ evBlk.get_value<float, text_reg::X0>(), evBlk.get_value<float, text_reg::Y0>(), hsx, hsy };
                    ev[1].x = evBlk.get_value<float, text_reg::ROTATE_DEG>() * DEG_TO_RAD_F32;
                    ev[1].y = clamp(evBlk.get_value<float, text_reg::OPACITY>(), 0.0f, 1.0f);
                    const u32 hookCol = evBlk.get_value<u32, text_reg::COLOR>();
                    if (hookCol != baseCol) {
                        txt::se_set_color(ev, hookCol);
                        txt::se_set_meta(ev, txt::se_deco(ev), 1u, txt::se_has_bg(ev), txt::se_blend(ev));
                    }
                }

                float cr = parentR, cg = parentG, cb = parentB;
                float ca = parentColorA * ev[1].y;
                if (txt::se_has_color(ev) != 0u)
                {
                    const ColorRGBA cc = rgba::from_packed(txt::se_color(ev));
                    cr = cc.x; cg = cc.y; cb = cc.z;
                    ca = cc.w * ev[1].y;
                }
                if (ca <= OPACITY_EPSILON) continue;

                const float tx = ev[0].x * safeSx;
                const float ty = ev[0].y * safeSx;
                const float scX = (ev[0].z > 0.001f) ? ev[0].z : 1.0f;
                const float scY = (ev[0].w > 0.001f) ? ev[0].w : 1.0f;
                const float spanRot = rotRad + ev[1].x;
                const u8 evBlend = txt::se_blend(ev);
                const Blend spanBlend = (evBlend != 0u)
                    ? static_cast<Blend>(min<u8>(evBlend, static_cast<u8>(Blend::Nb) - 1u))
                    : slotBlend;

                const u8 chDeco = txt::se_deco(ev);
                const u32 evBgCol = txt::se_bg(ev);
                const bool hasSpanBg = (txt::se_has_bg(ev) != 0u) && ((evBgCol >> 24) != 0u);
                const bool hasSpanFx = (sp->flags & txt::SF_HAS_FX) != 0u;
                const bool needSpanBounds = hasSpanFx || hasSpanBg || (scX != 1.0f) || (scY != 1.0f) || (ev[1].x != 0.0f) ||
                                            ((chDeco & (TextDecoration::Underline | TextDecoration::Strikethrough)) != 0u);
                float cMinX = RENDER_OFFSCREEN_BOUND, cMaxX = -RENDER_OFFSCREEN_BOUND;
                float cMinY = RENDER_OFFSCREEN_BOUND, cMaxY = -RENDER_OFFSCREEN_BOUND;
                if (needSpanBounds)
                {
                    for (u32 gi = 0u; gi < sp->glyphCount; ++gi)
                    {
                        const txt::FlowGlyph &g = glyphs[sp->glyphBegin + gi];
                        if ((g.flags() & (txt::GF_VIS | txt::GF_BMP)) != (txt::GF_VIS | txt::GF_BMP))
                            continue;
                        const float gx0 = contentX + g.x + g.bx + tx;
                        const float gy0 = topMargin + g.y + g.by + ty;
                        cMinX = std::fmin(cMinX, gx0);
                        cMaxX = std::fmax(cMaxX, gx0 + static_cast<float>(g.gw));
                        cMinY = std::fmin(cMinY, gy0);
                        cMaxY = std::fmax(cMaxY, gy0 + static_cast<float>(g.gh));
                    }
                }
                const float ccx = (cMaxX > cMinX) ? ((cMinX + cMaxX) * 0.5f) : effPivotX;
                const float ccy = (cMaxY > cMinY) ? ((cMinY + cMaxY) * 0.5f) : effPivotY;
                const float usePivotX = (ev[1].x != 0.0f && rotRad == 0.0f) ? ccx : effPivotX;
                const float usePivotY = (ev[1].x != 0.0f && rotRad == 0.0f) ? ccy : effPivotY;

                auto emit_span_primitives = [&](Blend baseBlend, bool isolatedPass) noexcept {
                    if (hasSpanBg && cMaxX > cMinX && cMaxY > cMinY)
                    {
                        const ColorRGBA cBg = rgba::from_packed(evBgCol);
                        const float pad = 4.0f * safeSx;
                        if (baseBlend != activeBlend_) [[unlikely]] apply_blend(baseBlend, whiteTex);
                        push_batch_quad(
                            cMinX - pad, cMinY - pad,
                            (cMaxX - cMinX) + pad * 2.0f, (cMaxY - cMinY) + pad * 2.0f,
                            usePivotX, usePivotY, spanRot,
                            cBg.x, cBg.y, cBg.z, cBg.w * ev[1].y,
                            0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                            0.0f, 0.0f, 1.0f, 1.0f,
                            whiteTex);
                    }

                    for (u32 gi = 0u; gi < sp->glyphCount; ++gi)
                    {
                        const u32 gPoolIdx = sp->glyphBegin + gi;
                        const txt::FlowGlyph &g = glyphs[gPoolIdx];
                        if ((g.flags() & (txt::GF_VIS | txt::GF_BMP)) != (txt::GF_VIS | txt::GF_BMP))
                            continue;
                        float gx = contentX + g.x + g.bx + tx;
                        float gy = topMargin + g.y + g.by + ty;
                        float gw = static_cast<float>(g.gw);
                        float gh = static_cast<float>(g.gh);
                        if (scX != 1.0f || scY != 1.0f)
                        {
                            gx = ccx + (gx - ccx) * scX;
                            gy = ccy + (gy - ccy) * scY;
                            gw *= scX;
                            gh *= scY;
                        }
                        float gr = cr, gg = cg, gb = cb, ga = ca;
                        float gPivotX = usePivotX, gPivotY = usePivotY, gRot = spanRot;

                        // Lazy Per-Character / Unit SIMD128 (0 cycles for regular Spans!)
                        Blend glyphBlend = isolatedPass ? Blend::Normal : baseBlend;
                        if (hasDynSlice || hasGlyphHook) [[unlikely]]
                        {
                            const u32 localIdx = (gPoolIdx >= fs->ownGlyphBegin) ? (gPoolIdx - fs->ownGlyphBegin) : 0u;
                            txt::GlyphDyn gd = (dynBase && localIdx < fs->dynCap) ? dynBase[localIdx] : txt::GlyphDyn::identity();
                            if (hasGlyphHook)
                            {
                                pos.fire_hook(m.slot, HK_GLYPH, currentFrameNowMs_, &gd, g.char_index());
                            }
                            if (gd.alpha <= OPACITY_EPSILON) continue;
                            ga *= gd.alpha;
                            if ((gd.flags & txt::GD_COLOR) != 0u || gd.color != 0u)
                            {
                                const ColorRGBA gc = rgba::from_packed(gd.color);
                                gr = gc.x; gg = gc.y; gb = gc.z; ga *= gc.w;
                            }
                            if (!isolatedPass && (gd.flags & unit::dyn_f::BLEND) != 0u)
                            {
                                glyphBlend = static_cast<Blend>(gd.blend());
                            }
                            if (gd.dx != 0.0f || gd.dy != 0.0f || gd.sx != 1.0f || gd.sy != 1.0f || gd.rot != 0.0f)
                            {
                                const float gcx = gx + gw * 0.5f + gd.dx * safeSx;
                                const float gcy = gy + gh * 0.5f + gd.dy * safeSx;
                                gw *= gd.sx;
                                gh *= gd.sy;
                                gx = gcx - gw * 0.5f;
                                gy = gcy - gh * 0.5f;
                                if (gd.rot != 0.0f && spanRot == 0.0f)
                                {
                                    gPivotX = gcx;
                                    gPivotY = gcy;
                                }
                                gRot += gd.rot;
                            }
                        }
                        if (glyphBlend != activeBlend_) [[unlikely]]
                        {
                            apply_blend(glyphBlend, whiteTex);
                        }
                        if (glyphBlend == Blend::Invert) [[unlikely]]
                        {
                            gr = 1.0f; gg = 1.0f; gb = 1.0f;
                        }

                        const float u0 = static_cast<float>(g.ax) * invAtlas;
                        const float v0 = static_cast<float>(g.ay) * invAtlas;
                        const float u1 = static_cast<float>(g.ax + g.gw) * invAtlas;
                        const float v1 = static_cast<float>(g.ay + g.gh) * invAtlas;
                        push_batch_quad(
                            gx, gy, gw, gh,
                            gPivotX, gPivotY, gRot,
                            gr, gg, gb, ga,
                            glyphAtlasTex, static_cast<float>(QUAD_MODE_TEXT), 0u,
                            u0, v0, u1, v1,
                            whiteTex);
                    }

                    if ((chDeco & (TextDecoration::Underline | TextDecoration::Strikethrough)) != 0u && cMaxX > cMinX)
                    {
                        const float thick = std::fmax(1.0f, fs->ascender * 0.075f);
                        const float halfThick = thick * 0.5f;
                        if (chDeco & TextDecoration::Underline)
                        {
                            push_batch_quad(
                                cMinX, cMaxY + fs->ascender * 0.08f - halfThick, cMaxX - cMinX, thick,
                                usePivotX, usePivotY, spanRot,
                                cr, cg, cb, ca,
                                0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                                0.0f, 0.0f, 1.0f, 1.0f,
                                whiteTex);
                        }
                        if (chDeco & TextDecoration::Strikethrough)
                        {
                            push_batch_quad(
                                cMinX, (cMinY + cMaxY) * 0.5f - halfThick, cMaxX - cMinX, thick,
                                usePivotX, usePivotY, spanRot,
                                cr, cg, cb, ca,
                                0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                                0.0f, 0.0f, 1.0f, 1.0f,
                                whiteTex);
                        }
                    }
                };

                // ============================================================
                // 3-TIER PER-SPAN GPU EFFECT EXECUTION:
                //   Tier 0: 0 FBO, direct InstancedBatch (Normal blend)
                //   Tier 1: 0 FBO, hardware Blend (Invert / Add / Screen / Multiply)
                //   Tier 2: Tight-Bounds Scoped RT from groupRtPool_ + effect::fuse_run
                //           (100% isolated from sibling spans!)
                // ============================================================
#if defined(__EMSCRIPTEN__)
                if (hasSpanFx && cMaxX > cMinX && cMaxY > cMinY) [[unlikely]]
                {
                    // Expand tight span bounds with scaled/rotated margin + shader halo padding
                    float bMinX = cMinX, bMaxX = cMaxX, bMinY = cMinY, bMaxY = cMaxY;
                    if (scX != 1.0f || scY != 1.0f)
                    {
                        const float hw = (cMaxX - cMinX) * 0.5f * scX;
                        const float hh = (cMaxY - cMinY) * 0.5f * scY;
                        bMinX = ccx - hw; bMaxX = ccx + hw;
                        bMinY = ccy - hh; bMaxY = ccy + hh;
                    }
                    const float basePad = (sp->flags & txt::SF_FX_TIER2) ? max(32.0f, fs->ascender * 0.35f) : 8.0f;
                    const float rtOriginX = std::floor(bMinX - basePad);
                    const float rtOriginY = std::floor(bMinY - basePad);
                    const u32 rtW = clamp<u32>(static_cast<u32>(std::ceil(bMaxX + basePad) - rtOriginX), 1u, 2048u);
                    const u32 rtH = clamp<u32>(static_cast<u32>(std::ceil(bMaxY + basePad) - rtOriginY), 1u, 2048u);

                    flush_batch_pass(whiteTex);
                    const GLuint prevFbo        = gpuState_.currentFbo;
                    const u32    prevW          = gpuState_.currentViewportW;
                    const u32    prevH          = gpuState_.currentViewportH;
                    const Blend  prevBlend      = activeBlend_;
                    const bool   prevOpaque     = item_fx_batcher().opaquePass;
                    const float  prevInvMaxZ    = currentInvMaxZ_;
                    const bool   prevDepthTest  = gpuState_.depthTestEnabled;
                    const bool   prevDepthWrite = gpuState_.depthWriteEnabled;
                    const bool   prevScissor    = gpuState_.scissorEnabled;

                    const u32 rtIdxA = acquire_group_rt(rtW, rtH);
                    u32 rtIdxB = INVALID_U32;
                    const GLuint fboA = groupRtPool_[rtIdxA].fbo;
                    const GLuint texA = groupRtPool_[rtIdxA].tex;

                    const RenderSurfaceFrame spanFrame = make_surface_frame(
                        fboA, 0u, texA, 0u, rtIdxA, INVALID_U32, rtW, rtH, rtOriginX, rtOriginY);
                    targetStack_.push(spanFrame);

                    gpuState_.bind_framebuffer(fboA, rtW, rtH);
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    gpuState_.set_blend<true>();
                    apply_blend(Blend::Normal, whiteTex);
                    begin_batch_pass<false>(rtW, rtH, 0.0f);
                    emit_span_primitives(Blend::Normal, true);
                    flush_batch_pass(whiteTex);
                    (void)targetStack_.pop();

                    u32 haloUsed = 0u;
                    const GLuint outTex = apply_span_fx_chain(
                        sp->fxHead, m.slot, texA, rtIdxA, rtIdxB, rtW, rtH, curBass, haloUsed);

                    // Restore parent target & composite filtered Span RT back at exact baseline (flush BEFORE RT release!)
                    gpuState_.bind_framebuffer(prevFbo, prevW, prevH);
                    if (prevScissor)    gpuState_.set_scissor<true>();
                    if (prevDepthTest)  gpuState_.set_depth_test<true>();
                    if (prevDepthWrite) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                    gpuState_.set_blend<true>();
                    apply_blend(spanBlend, whiteTex);
                    if (prevOpaque) begin_batch_pass<true>(prevW, prevH, prevInvMaxZ);
                    else            begin_batch_pass<false>(prevW, prevH, prevInvMaxZ);

                    push_batch_quad(
                        rtOriginX, rtOriginY, static_cast<float>(rtW), static_cast<float>(rtH),
                        rtOriginX + static_cast<float>(rtW) * 0.5f,
                        rtOriginY + static_cast<float>(rtH) * 0.5f,
                        0.0f,
                        1.0f, 1.0f, 1.0f, 1.0f,
                        outTex, static_cast<float>(QUAD_MODE_TEXTURE), 0u,
                        0.0f, 1.0f, 1.0f, 0.0f,
                        whiteTex);
                    flush_batch_pass(whiteTex);
                    release_group_rt(rtIdxA);
                    if (rtIdxB != INVALID_U32) release_group_rt(rtIdxB);
                    if (prevBlend != activeBlend_) apply_blend(prevBlend, whiteTex);
                    if (prevOpaque) begin_batch_pass<true>(prevW, prevH, prevInvMaxZ);
                    else            begin_batch_pass<false>(prevW, prevH, prevInvMaxZ);
                    continue;
                }
#endif
                emit_span_primitives(spanBlend, false);
            }
            }

            if (fs->hasEllipsis && paintActiveMask.any() && fs->dotW > 0u && fs->dotH > 0u)
            {
                const float du0 = static_cast<float>(fs->dotAtlasX) * invAtlas;
                const float dv0 = static_cast<float>(fs->dotAtlasY) * invAtlas;
                const float du1 = static_cast<float>(fs->dotAtlasX + fs->dotW) * invAtlas;
                const float dv1 = static_cast<float>(fs->dotAtlasY + fs->dotH) * invAtlas;
                const float dgw = static_cast<float>(fs->dotW);
                const float dgh = static_cast<float>(fs->dotH);
                const float dy  = topMargin + fs->ellipsisY + fs->dotBearingY;
                for (u32 k = 0u; k < 3u; ++k)
                {
                    const float dx = boxX + fs->ellipsisX + static_cast<float>(k) * fs->dotAdv + fs->dotBearingX;
                    push_batch_quad(
                        dx, dy, dgw, dgh,
                        effPivotX, effPivotY, rotRad,
                        parentR, parentG, parentB, parentColorA,
                        glyphAtlasTex, static_cast<float>(QUAD_MODE_TEXT), 0u,
                        du0, dv0, du1, dv1,
                        whiteTex);
                }
            }
            if (activeBlend_ != Blend::Normal) [[unlikely]]
            {
                apply_blend(Blend::Normal, whiteTex);
            }
        }

        // ====================================================================
        // CSS SURFACE SDF RENDERER & OBJECT-FIT RESOLVER (Phase 3C)
        // ====================================================================
        inline void resolve_object_fit(
            float bw, float bh, u32 texId, const Surface& sf,
            Vec4f& outFitBox, Vec4f& outUv) noexcept
        {
            outFitBox = Vec4f{0.0f, 0.0f, 1.0f, 1.0f};
            outUv     = Vec4f{0.0f, 0.0f, 1.0f, 1.0f};
            if (bw <= 0.0f || bh <= 0.0f) return;

            const u8 rawOrd = sf.get_value<u8, surf::bit::FIT_LO, 3>();
            if (rawOrd == static_cast<u8>(surf::Fit::Fill)) return;

            const Render::TexArrayRef* ta = (texId != 0u) ? lookup_texture_array(texId) : nullptr;
            if (!ta) return;
            const float natW = max(1.0f, ta->nat_width() * currentUnitScale_);
            const float natH = max(1.0f, ta->nat_height() * currentUnitScale_);
            const float posX = clamp(sf.get_value<float, surf::reg::OBJ_POS_X>(), 0.0f, 1.0f);
            const float posY = clamp(sf.get_value<float, surf::reg::OBJ_POS_Y>(), 0.0f, 1.0f);

            // Stockfish numeric LUT indexed directly by resolved surf::Fit ordinal (Contain=1, Cover=2, None=3)
            const u32 effOrd = (rawOrd == static_cast<u8>(surf::Fit::ScaleDown))
                ? ((natW <= bw && natH <= bh) ? static_cast<u32>(surf::Fit::None) : static_cast<u32>(surf::Fit::Contain))
                : static_cast<u32>(rawOrd);
            using FitFn = void (*)(float, float, float, float, float, float, Vec4f&, Vec4f&) noexcept;
            static constexpr MultiArray<FitFn, 4> kFitLut = {{
                // 0: Fill (identity)
                [](float, float, float, float, float, float, Vec4f&, Vec4f&) noexcept {},
                // 1: Contain
                [](float w, float h, float nw, float nh, float px, float py, Vec4f& box, Vec4f&) noexcept {
                    const float sc = min(w / nw, h / nh);
                    const float dw = nw * sc, dh = nh * sc;
                    const float dx = (w - dw) * px, dy = (h - dh) * py;
                    box = Vec4f{ dx / w, dy / h, (dx + dw) / w, (dy + dh) / h };
                },
                // 2: Cover
                [](float w, float h, float nw, float nh, float px, float py, Vec4f&, Vec4f& uv) noexcept {
                    const float sc = max(w / nw, h / nh);
                    const float dw = max(1.0f, nw * sc), dh = max(1.0f, nh * sc);
                    const float dx = (w - dw) * px, dy = (h - dh) * py;
                    uv = Vec4f{ -dx / dw, -dy / dh, (w - dx) / dw, (h - dy) / dh };
                },
                // 3: None
                [](float w, float h, float nw, float nh, float px, float py, Vec4f& box, Vec4f& uv) noexcept {
                    const float dx = (w - nw) * px, dy = (h - nh) * py;
                    const float vx0 = max(0.0f, dx), vy0 = max(0.0f, dy);
                    const float vx1 = min(w, dx + nw), vy1 = min(h, dy + nh);
                    if (vx1 <= vx0 || vy1 <= vy0) {
                        box = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                        return;
                    }
                    box = Vec4f{ vx0 / w, vy0 / h, vx1 / w, vy1 / h };
                    uv  = Vec4f{ (vx0 - dx) / nw, (vy0 - dy) / nh, (vx1 - dx) / nw, (vy1 - dy) / nh };
                }
            }};
            if (effOrd < 4u) kFitLut[effOrd](bw, bh, natW, natH, posX, posY, outFitBox, outUv);
        }

        inline bool ensure_css_surface_program() noexcept {
            if (cssSurfaceProgram_ != 0u) [[likely]] return true;
            cssSurfaceProgram_ = effect::link_effect_program(kCssSurfaceSdfVS, kCssSurfaceSdfFS);
            if (!cssSurfaceProgram_) return false;
            gpuState_.use_program(cssSurfaceProgram_);
            locCssVp_         = glGetUniformLocation(cssSurfaceProgram_, "u_vp");
            locCssBox_        = glGetUniformLocation(cssSurfaceProgram_, "u_box");
            locCssPivotRotZ_  = glGetUniformLocation(cssSurfaceProgram_, "u_pivotRotZ");
            locCssPad_        = glGetUniformLocation(cssSurfaceProgram_, "u_pad");
            locCssRadii_      = glGetUniformLocation(cssSurfaceProgram_, "u_radii");
            locCssFillCol_    = glGetUniformLocation(cssSurfaceProgram_, "u_fillCol");
            locCssBorderCol_  = glGetUniformLocation(cssSurfaceProgram_, "u_borderCol");
            locCssShadCol_    = glGetUniformLocation(cssSurfaceProgram_, "u_shadCol");
            locCssShadGeom_   = glGetUniformLocation(cssSurfaceProgram_, "u_shadGeom");
            locCssEdgeParams_ = glGetUniformLocation(cssSurfaceProgram_, "u_edgeParams");
            locCssClipGeom_   = glGetUniformLocation(cssSurfaceProgram_, "u_clipGeom");
            locCssClipExtra_  = glGetUniformLocation(cssSurfaceProgram_, "u_clipExtra");
            locCssFitUv_      = glGetUniformLocation(cssSurfaceProgram_, "u_fitUv");
            locCssFitBox_     = glGetUniformLocation(cssSurfaceProgram_, "u_fitBox");
            locCssUvClamp_    = glGetUniformLocation(cssSurfaceProgram_, "u_uvClamp");
            locCssTexMeta_    = glGetUniformLocation(cssSurfaceProgram_, "u_texMeta");
            locCssMaskCount_  = glGetUniformLocation(cssSurfaceProgram_, "u_maskCount");
            locCssMaskDesc0_  = glGetUniformLocation(cssSurfaceProgram_, "u_maskDesc0");
            locCssMaskBox_    = glGetUniformLocation(cssSurfaceProgram_, "u_maskBox");
            locCssMaskGeom_   = glGetUniformLocation(cssSurfaceProgram_, "u_maskGeom");
            locCssMaskStops_  = glGetUniformLocation(cssSurfaceProgram_, "u_maskStops");
            locCssMaskTexMeta_ = glGetUniformLocation(cssSurfaceProgram_, "u_maskTexMeta");
            static constexpr const char *kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
            for (u32 ti = 0u; ti < 4u; ++ti) {
                const GLint l = glGetUniformLocation(cssSurfaceProgram_, kArrNames[ti]);
                if (l >= 0) glUniform1i(l, static_cast<GLint>(ti));
            }
            const GLint lDyn = glGetUniformLocation(cssSurfaceProgram_, "u_dynTex0");
            if (lDyn >= 0) glUniform1i(lDyn, 4);
            const GLint lMaskDyn = glGetUniformLocation(cssSurfaceProgram_, "u_maskDynTex");
            if (lMaskDyn >= 0) glUniform1i(lMaskDyn, 5);
            locCssMix_    = glGetUniformLocation(cssSurfaceProgram_, "u_mix");
            locCssMixOff_ = glGetUniformLocation(cssSurfaceProgram_, "u_mixOff");
            const GLint lMixF = glGetUniformLocation(cssSurfaceProgram_, "u_mixF");
            if (lMixF >= 0) glUniform1i(lMixF, 6);
            const GLint lMixB = glGetUniformLocation(cssSurfaceProgram_, "u_mixB");
            if (lMixB >= 0) glUniform1i(lMixB, 7);
            return true;
        }
        inline bool ensure_css_surface_inst_program() noexcept {
            if (cssSurfaceInstProgram_ != 0u && surfUbo_ != 0u) [[likely]] return true;
            if (cssSurfaceInstProgram_ == 0u) {
                cssSurfaceInstProgram_ = effect::link_effect_program(kCssSurfaceInstVS, kCssSurfaceInstFS);
                if (!cssSurfaceInstProgram_) return false;
                gpuState_.use_program(cssSurfaceInstProgram_);
                locCssInstVp_   = glGetUniformLocation(cssSurfaceInstProgram_, "u_vp");
                locCssInstBase_ = glGetUniformLocation(cssSurfaceInstProgram_, "u_baseSurfIdx");
                const GLuint blkIdx = glGetUniformBlockIndex(cssSurfaceInstProgram_, "SurfBlocks");
                if (blkIdx != GL_INVALID_INDEX) glUniformBlockBinding(cssSurfaceInstProgram_, blkIdx, kSurfUboBinding);
                static constexpr const char *kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
                for (u32 ti = 0u; ti < 4u; ++ti) {
                    const GLint l = glGetUniformLocation(cssSurfaceInstProgram_, kArrNames[ti]);
                    if (l >= 0) glUniform1i(l, static_cast<GLint>(ti));
                }
                const GLint lDyn = glGetUniformLocation(cssSurfaceInstProgram_, "u_dynTex0");
                if (lDyn >= 0) glUniform1i(lDyn, 4);
                lastCssInstVpW_ = 0u;
                lastCssInstVpH_ = 0u;
            }
            if (surfUbo_ == 0u) {
                glGenBuffers(1, &surfUbo_);
                glBindBuffer(GL_UNIFORM_BUFFER, surfUbo_);
                glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(kSurfPageCount * kSurfPageStrideBytes), nullptr, GL_DYNAMIC_DRAW);
                glBindBuffer(GL_UNIFORM_BUFFER, 0);
            }
            if (!surfUboCpu_) {
                surfUboCpu_ = make_unique_aligned_uninit<GpuSurfBlock[]>(kSurfTotalSlots);
                std::memset(surfUboCpu_.get(), 0, kSurfTotalSlots * sizeof(GpuSurfBlock));
                std::memset(surfBlockKey_.data(), 0, sizeof(surfBlockKey_));
                surfBlockDirty_.clear();
            }
            return true;
        }
        inline void flush_css_surface_batch(GLuint whiteTex, bool advancePage = false) noexcept {
            const u32 count = surfBatchCount_;
            if (count == 0u) return;
            const u32 startInPage = surfBatchStart_;
            surfBatchCount_ = 0u;
            const GLuint dynTex = surfBatchDynTex_;
            surfBatchDynTex_ = 0u;
#if defined(STOCKCUT_HAS_GLES3)
            if (!ensure_css_surface_inst_program()) return;
            const u32 page      = surfPage_;
            const u32 pageBase  = page * kSurfPerPage;
            const u32 baseSlot  = pageBase + startInPage;
            const u32 endSlot   = baseSlot + count;
            const u32 pageBytes = page * kSurfPageStrideBytes;
            // Delta-Only Coalesced UBO Upload: 0 bytes glBufferSubData on static cards!
            bool boundBuf = false;
            u32 s = baseSlot;
            while (s < endSlot) {
                if (!surfBlockDirty_.test_bit(s)) { ++s; continue; }
                const u32 runStart = s;
                while (s < endSlot && surfBlockDirty_.test_bit(s)) {
                    surfBlockDirty_.clear_bit(s);
                    ++s;
                }
                if (!boundBuf) {
                    glBindBuffer(GL_UNIFORM_BUFFER, surfUbo_);
                    boundBuf = true;
                }
                const GLintptr off = static_cast<GLintptr>(pageBytes + (runStart - pageBase) * sizeof(GpuSurfBlock));
                const GLsizeiptr sz = static_cast<GLsizeiptr>((s - runStart) * sizeof(GpuSurfBlock));
                glBufferSubData(GL_UNIFORM_BUFFER, off, sz, surfUboCpu_.get() + runStart);
            }
            if (boundBuf) {
                glBindBuffer(GL_UNIFORM_BUFFER, 0);
                surfFrameHadUpload_ = true;
            }

            const u32 vpW = gpuState_.currentViewportW > 0u ? gpuState_.currentViewportW : 1920u;
            const u32 vpH = gpuState_.currentViewportH > 0u ? gpuState_.currentViewportH : 1080u;
            gpuState_.use_program(cssSurfaceInstProgram_);
            if (lastCssInstVpW_ != vpW || lastCssInstVpH_ != vpH) {
                const float fW = static_cast<float>(vpW);
                const float fH = static_cast<float>(vpH);
                glUniform4f(locCssInstVp_, fW, fH, 2.0f / fW, -2.0f / fH);
                lastCssInstVpW_ = vpW;
                lastCssInstVpH_ = vpH;
            }
            glUniform1ui(locCssInstBase_, startInPage);
            gpuState_.bind_ubo_range(kSurfUboBinding, surfUbo_, static_cast<GLintptr>(pageBytes), static_cast<GLsizeiptr>(kSurfPageStrideBytes));
            for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t) {
                gpuState_.bind_texture_array_dynamic(t, get_tex_array_handle(t));
            }
            gpuState_.bind_texture_dynamic(4u, (dynTex != 0u) ? dynTex : whiteTex);
            gpuState_.bind_vao(get_quad_vao());
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(count));
            surfBatchStart_ = startInPage + count;
            if (advancePage || surfBatchStart_ >= kSurfPerPage) {
                surfPage_ = (surfPage_ + 1u) & (kSurfPageCount - 1u);
                surfBatchStart_ = 0u;
                ++surfFramePagesUsed_;
            }
#else
            (void)whiteTex; (void)advancePage; (void)dynTex; (void)startInPage;
#endif
        }
        [[nodiscard]] inline u32 lookup_planar_uv(u32 yTexId) const noexcept {
            for (u32 i = 0u; i < kMaxPlanarVideos; ++i) {
                const u64 p = planarUvPairs_[i];
                if (static_cast<u32>(p) == yTexId) return static_cast<u32>(p >> 32u);
            }
            return 0u;
        }
        // Anonymous 28B backdrop SDF composite payload (0 new structs, Law Q8):
        // [0]=mode (1=mix(B,F,m), 2=hw_blend, 3=hw_blend annihilating), [1]=vx0, [2]=targetH-vy1,
        // [3]=bx0, [4]=targetH-1-by0, [5]=fTex, [6]=bTex
        using CssMix = MultiArray<i32, 7>;
        inline void draw_css_surface_quad(
            const Surface& sf,
            float bx, float by, float bw, float bh,
            float pivotX, float pivotY, float rotRad,
            float originX, float originY,
            float fillR, float fillG, float fillB, float fillA,
            float itemOpacity,
            u32 texId, u32 renderMode, u32 zRank, float invMaxZ,
            GLuint whiteTex,
            const surf::Slab* maskSlab = nullptr,
            bool yDownFbo = false,
            const CssMix* mix = nullptr) noexcept
        {
#if defined(STOCKCUT_HAS_GLES3)
            if (!ensure_css_surface_program() || bw <= 0.0f || bh <= 0.0f) return;
            const i32 mixMode = (mix != nullptr) ? (*mix)[0] : 0;
            assert(mixMode == 0 || !yDownFbo);
            const u32 vpW = gpuState_.currentViewportW > 0u ? gpuState_.currentViewportW : 1920u;
            const u32 vpH = gpuState_.currentViewportH > 0u ? gpuState_.currentViewportH : 1080u;
            const float fVpW = static_cast<float>(vpW);
            const float fVpH = static_cast<float>(vpH);
            const float invVpW = 1.0f / fVpW;
            const float invVpH = 1.0f / fVpH;
            const float uSc = currentUnitScale_;

            // CSS Backgrounds & Borders Level 3 proportional corner radius clamp (aspect-safe u_min scaled!)
            const Vec4f rad4 = sf.get_value<Vec4f, surf::reg::RADIUS_TL>();
            float rTL = max(0.0f, rad4.x * uSc);
            float rTR = max(0.0f, rad4.y * uSc);
            float rBR = max(0.0f, rad4.z * uSc);
            float rBL = max(0.0f, rad4.w * uSc);
            float fScale = 1.0f;
            if (rTL + rTR > bw) fScale = min(fScale, bw / (rTL + rTR));
            if (rBL + rBR > bw) fScale = min(fScale, bw / (rBL + rBR));
            if (rTL + rBL > bh) fScale = min(fScale, bh / (rTL + rBL));
            if (rTR + rBR > bh) fScale = min(fScale, bh / (rTR + rBR));
            rTL *= fScale; rTR *= fScale; rBR *= fScale; rBL *= fScale;

            float padL = 0.0f, padT = 0.0f, padR = 0.0f, padB = 0.0f;
            compute_surface_shadow_pad(sf, padL, padT, padR, padB, uSc);
            padL = max(padL, 1.5f); padT = max(padT, 1.5f);
            padR = max(padR, 1.5f); padB = max(padB, 1.5f);
            if (mixMode == 3) {
                // Guarantee 100% AABB coverage at any rotation for annihilating Porter-Duff blends (clipped by scissor).
                const float aabbPadX = 0.5f * bh + 2.0f;
                const float aabbPadY = 0.5f * bw + 2.0f;
                padL = max(padL, aabbPadX); padR = max(padR, aabbPadX);
                padT = max(padT, aabbPadY); padB = max(padB, aabbPadY);
            }

            const bool hasTex = (renderMode == QUAD_MODE_TEXTURE) && (texId != 0u);
            Vec4f fitBox{0.0f, 0.0f, 1.0f, 1.0f};
            Vec4f fitUv{0.0f, 0.0f, 1.0f, 1.0f};
            u32 texTier = 4u, texSlice = 0u;
            float minU = 0.0f, minV = 0.0f, maxU = 1.0f, maxV = 1.0f;
            if (hasTex) {
                resolve_object_fit(bw, bh, texId, sf, fitBox, fitUv);
                const Render::TexArrayRef* ta = lookup_texture_array(texId);
                if (ta != nullptr && ta->tier >= 5u) {
                    texTier = ta->tier;
                } else if (ta != nullptr && ta->is_array_slice()) {
                    texTier = ta->tier;
                    texSlice = ta->slice;
                    const float halfTex = 0.5f / static_cast<float>(Render::kTexArrayTierDim[ta->tier]);
                    minU = halfTex;
                    minV = halfTex;
                    maxU = max(halfTex, ta->uvScaleX - halfTex);
                    maxV = max(halfTex, ta->uvScaleY - halfTex);
                    fitUv.x *= ta->uvScaleX;
                    fitUv.z *= ta->uvScaleX;
                    fitUv.y *= ta->uvScaleY;
                    fitUv.w *= ta->uvScaleY;
                }
            }

            const ColorRGBA bc = rgba::premult(rgba::from_packed(sf.get_value<u32, surf::reg::BORDER_COLOR>()), itemOpacity);
            const ColorRGBA sc = sf.get_value<bool, surf::bit::HAS_SHADOW, 1>()
                ? rgba::premult(rgba::from_packed(sf.get_value<u32, surf::reg::SHADOW_COLOR>()), itemOpacity)
                : ColorRGBA{0.0f, 0.0f, 0.0f, 0.0f};
            const float bwPx = sf.get_value<bool, surf::bit::HAS_BORDER, 1>() ? max(0.0f, sf.get_value<float, surf::reg::BORDER_WIDTH>() * uSc) : 0.0f;
            const u8 bStyle  = sf.get_value<u8, surf::bit::STROKE_LO, 2>();
            const bool isInset = sf.get_value<bool, surf::bit::SHADOW_IN, 1>();
            const u8 clipK = sf.get_value<bool, surf::bit::HAS_CLIP, 1>() ? sf.get_value<u8, surf::bit::CLIP_LO, 2>() : 0u;
            const float ndcZ = (invMaxZ > 0.0f) ? (0.995f - static_cast<float>(zRank + 1u) * invMaxZ) : 0.0f;

            float cp0 = sf.get_value<float, surf::reg::CLIP_P0>();
            float cp1 = sf.get_value<float, surf::reg::CLIP_P1>();
            float cp2 = sf.get_value<float, surf::reg::CLIP_P2>();
            float cp3 = sf.get_value<float, surf::reg::CLIP_P3>();
            float cp4 = sf.get_value<float, surf::reg::CLIP_P4>();
            if (clipK == 1u) {
                if (cp2 >= 0.0f) cp2 *= uSc;
            } else if (clipK == 2u) {
                if (cp0 >= 0.0f) cp0 *= uSc;
                if (cp1 >= 0.0f) cp1 *= uSc;
            } else if (clipK == 3u) {
                cp0 *= uSc; cp1 *= uSc; cp2 *= uSc; cp3 *= uSc; cp4 *= uSc;
            }

            // Đòn 3: Instanced GpuSurfBlock UBO Fast Path (0 per-card glUniform*, 85 cards/page, Delta-Only upload!)
            const u32 mHandleCheck = sf.get_value<bool, surf::bit::HAS_MASK, 1>() ? sf.get_value<u32, surf::reg::MASK_HANDLE>() : 0u;
            const bool hasMaskCheck = (mHandleCheck != 0u && maskSlab != nullptr);
            if (!yDownFbo && mixMode == 0 && !hasMaskCheck && texTier <= 4u && ensure_css_surface_inst_program()) [[likely]] {
                const GLuint needDyn = (hasTex && texTier == 4u) ? static_cast<GLuint>(texId) : 0u;
                if (needDyn != 0u && surfBatchDynTex_ != 0u && surfBatchDynTex_ != needDyn) {
                    flush_css_surface_batch(whiteTex, false);
                }
                if (surfBatchStart_ + surfBatchCount_ >= kSurfPerPage) {
                    flush_css_surface_batch(whiteTex, true);
                }
                if (needDyn != 0u) surfBatchDynTex_ = needDyn;
                GpuSurfBlock blk{};
                blk[0]  = std::bit_cast<u32>((bx - originX) * invVpW);
                blk[1]  = std::bit_cast<u32>((by - originY) * invVpH);
                blk[2]  = std::bit_cast<u32>(bw * invVpW);
                blk[3]  = std::bit_cast<u32>(bh * invVpH);
                blk[4]  = std::bit_cast<u32>((pivotX - originX) * invVpW);
                blk[5]  = std::bit_cast<u32>((pivotY - originY) * invVpH);
                blk[6]  = std::bit_cast<u32>(rotRad);
                blk[7]  = std::bit_cast<u32>(ndcZ);
                blk[8]  = std::bit_cast<u32>(padL);
                blk[9]  = std::bit_cast<u32>(padT);
                blk[10] = std::bit_cast<u32>(padR);
                blk[11] = std::bit_cast<u32>(padB);
                blk[12] = std::bit_cast<u32>(rTR);
                blk[13] = std::bit_cast<u32>(rBR);
                blk[14] = std::bit_cast<u32>(rTL);
                blk[15] = std::bit_cast<u32>(rBL);
                blk[16] = std::bit_cast<u32>(fitBox.x);
                blk[17] = std::bit_cast<u32>(fitBox.y);
                blk[18] = std::bit_cast<u32>(fitBox.z);
                blk[19] = std::bit_cast<u32>(fitBox.w);
                blk[20] = std::bit_cast<u32>(fitUv.x);
                blk[21] = std::bit_cast<u32>(fitUv.y);
                blk[22] = std::bit_cast<u32>(fitUv.z);
                blk[23] = std::bit_cast<u32>(fitUv.w);
                blk[24] = std::bit_cast<u32>(minU);
                blk[25] = std::bit_cast<u32>(minV);
                blk[26] = std::bit_cast<u32>(maxU);
                blk[27] = std::bit_cast<u32>(maxV);
                blk[28] = std::bit_cast<u32>(sf.get_value<float, surf::reg::SHADOW_OFF_X>() * uSc);
                blk[29] = std::bit_cast<u32>(sf.get_value<float, surf::reg::SHADOW_OFF_Y>() * uSc);
                blk[30] = std::bit_cast<u32>(max(0.0f, sf.get_value<float, surf::reg::SHADOW_BLUR>() * uSc));
                blk[31] = std::bit_cast<u32>(sf.get_value<float, surf::reg::SHADOW_SPREAD>() * uSc);
                blk[32] = std::bit_cast<u32>(cp0);
                blk[33] = std::bit_cast<u32>(cp1);
                blk[34] = std::bit_cast<u32>(cp2);
                blk[35] = std::bit_cast<u32>(cp3);
                blk[36] = std::bit_cast<u32>(cp4);
                blk[37] = std::bit_cast<u32>(bwPx);
                blk[38] = (hasTex ? 1u : 0u) | ((texTier & 7u) << 1u) | ((texSlice & 4095u) << 4u);
                blk[39] = (static_cast<u32>(bStyle) & 3u) | (isInset ? 4u : 0u) | ((static_cast<u32>(clipK) & 3u) << 3u);
                blk[40] = pack_half2x16_u32(fillR, fillG);
                blk[41] = pack_half2x16_u32(fillB, fillA);
                blk[42] = pack_half2x16_u32(bc.x, bc.y);
                blk[43] = pack_half2x16_u32(bc.z, bc.w);
                blk[44] = pack_half2x16_u32(sc.x, sc.y);
                blk[45] = pack_half2x16_u32(sc.z, sc.w);
                blk[46] = 0u;
                blk[47] = 0u;
                u64 h = 0x53555246424C4B31ULL;
                for (u32 wi = 0u; wi < 48u; ++wi) {
                    h = (h ^ static_cast<u64>(blk[wi])) * 1099511628211ULL;
                }
                h |= 1ULL;
                const u32 slotIdx = surfPage_ * kSurfPerPage + surfBatchStart_ + surfBatchCount_;
                if (surfBlockKey_[slotIdx] != h) {
                    surfUboCpu_[slotIdx] = blk;
                    surfBlockKey_[slotIdx] = h;
                    surfBlockDirty_.set_bit(slotIdx);
                }
                ++surfBatchCount_;
                return;
            }
            if (surfBatchCount_ > 0u) flush_css_surface_batch(whiteTex, false);

            // P1-4: If Planar Y+UV video (tier >= 5) ALSO uses a CSS mask-image, pre-decode Y+UV -> RGBA8 RT
            // after flushing pending batches so unit 5 stays 100% free for u_maskDynTex (0 magenta clobber!).
            u32 planarMaskRtIdx = INVALID_U32;
            u32 effectiveTexId  = texId;
            if (hasTex && texTier >= 5u && hasMaskCheck) {
                const Render::TexArrayRef* taP = lookup_texture_array(texId);
                const u32 decW = max<u32>(1u, static_cast<u32>((taP && taP->nat_width() > 0.0f) ? taP->nat_width() : bw));
                const u32 decH = max<u32>(1u, static_cast<u32>((taP && taP->nat_height() > 0.0f) ? taP->nat_height() : bh));
                planarMaskRtIdx = acquire_group_rt(decW, decH);
                const GLuint pFbo = groupRtPool_[planarMaskRtIdx].fbo;
                const GLuint pTex = groupRtPool_[planarMaskRtIdx].tex;
                const GLuint savedFbo = gpuState_.currentFbo;
                const u32    savedW   = gpuState_.currentViewportW;
                const u32    savedH   = gpuState_.currentViewportH;
                const bool   savedSc  = gpuState_.scissorEnabled;
                const bool   savedDt  = gpuState_.depthTestEnabled;
                const bool   savedDw  = gpuState_.depthWriteEnabled;
                const bool   savedBl  = gpuState_.blendEnabled;
                gpuState_.bind_framebuffer(pFbo, decW, decH);
                if constexpr (arch::kAggressiveTbdrDiscard) { gpuState_.discard_color_attachment(GL_FRAMEBUFFER); }
                gpuState_.set_scissor<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.set_blend<false>();
                const Surface identSf{};
                draw_css_surface_quad(
                    identSf, 0.0f, 0.0f, static_cast<float>(decW), static_cast<float>(decH),
                    static_cast<float>(decW) * 0.5f, static_cast<float>(decH) * 0.5f, 0.0f,
                    0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                    texId, QUAD_MODE_TEXTURE, 0u, 0.0f, whiteTex, nullptr, true, nullptr);
                gpuState_.bind_framebuffer(savedFbo, savedW, savedH);
                if (savedSc) gpuState_.set_scissor<true>();
                if (savedDt) gpuState_.set_depth_test<true>();
                if (savedDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                if (savedBl) gpuState_.set_blend<true>(); else gpuState_.set_blend<false>();
                effectiveTexId = pTex;
                texTier = 4u;
            }

            gpuState_.use_program(cssSurfaceProgram_);
            for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t) {
                gpuState_.bind_texture_array_dynamic(t, get_tex_array_handle(t));
            }
            gpuState_.bind_texture_dynamic(4u, (hasTex && texTier >= 4u) ? static_cast<GLuint>(effectiveTexId) : whiteTex);
            gpuState_.bind_vao(get_quad_vao());

            glUniform4f(locCssVp_, fVpW, fVpH, 2.0f * invVpW, (yDownFbo ? 2.0f : -2.0f) * invVpH);
            glUniform4f(locCssBox_, (bx - originX) * invVpW, (by - originY) * invVpH, bw * invVpW, bh * invVpH);
            glUniform4f(locCssPivotRotZ_, (pivotX - originX) * invVpW, (pivotY - originY) * invVpH, rotRad, ndcZ);
            glUniform4f(locCssPad_, padL, padT, padR, padB);
            glUniform4f(locCssRadii_, rTR, rBR, rTL, rBL);
            glUniform4f(locCssFillCol_, fillR, fillG, fillB, fillA);
            glUniform4f(locCssBorderCol_, bc.x, bc.y, bc.z, bc.w);
            glUniform4f(locCssShadCol_, sc.x, sc.y, sc.z, sc.w);
            glUniform4f(locCssShadGeom_,
                        sf.get_value<float, surf::reg::SHADOW_OFF_X>() * uSc,
                        sf.get_value<float, surf::reg::SHADOW_OFF_Y>() * uSc,
                        max(0.0f, sf.get_value<float, surf::reg::SHADOW_BLUR>() * uSc),
                        sf.get_value<float, surf::reg::SHADOW_SPREAD>() * uSc);
            glUniform4f(locCssEdgeParams_, bwPx, static_cast<float>(bStyle), isInset ? 1.0f : 0.0f, static_cast<float>(clipK));
            glUniform4f(locCssClipGeom_, cp0, cp1, cp2, cp3);
            glUniform4f(locCssClipExtra_, cp4, 0.0f, 0.0f, 0.0f);
            glUniform4f(locCssFitUv_, fitUv.x, fitUv.y, fitUv.z, fitUv.w);
            glUniform4f(locCssFitBox_, fitBox.x, fitBox.y, fitBox.z, fitBox.w);
            glUniform4f(locCssUvClamp_, minU, minV, maxU, maxV);
            glUniform3i(locCssTexMeta_, hasTex ? 1 : 0, static_cast<GLint>(texTier), static_cast<GLint>(texSlice));
            const u32 mHandle = sf.get_value<bool, surf::bit::HAS_MASK, 1>() ? sf.get_value<u32, surf::reg::MASK_HANDLE>() : 0u;
            u32 rawLCnt = 0u;
            const surf::Layer* mLayers = (mHandle != 0u && maskSlab) ? maskSlab->layers_for(mHandle, rawLCnt) : nullptr;
            if (mLayers && rawLCnt > 0u && locCssMaskCount_ >= 0) [[unlikely]] {
                const u32 lCnt = min<u32>(rawLCnt, surf::kMaxLayers);
                float desc0[surf::kMaxLayers * 4u]{};
                float mBox[surf::kMaxLayers * 4u]{};
                float mGeom[surf::kMaxLayers * 4u]{};
                float mStops[surf::kMaxStops * 2u]{};
                u32 stopCursor = 0u;
                u32 mTexId = 0u, mTexTier = 4u, mTexSlice = 0u;
                i32 mTexLayerIdx = -1;
                for (u32 li = 0u; li < lCnt; ++li) {
                    const surf::Layer& ml = mLayers[li];
                    float texNatW = 0.0f, texNatH = 0.0f;
                    u32 layerTexId = 0u;
                    const Render::TexArrayRef* taM = nullptr;
                    if (ml.kind() == surf::Kind::Texture && ml.resourceId != 0u) {
                        layerTexId = get_resource_texture(ml.resourceId);
                        if (layerTexId != 0u) {
                            taM = lookup_texture_array(layerTexId);
                            if (taM) {
                                texNatW = taM->nat_width();
                                texNatH = taM->nat_height();
                            }
                        }
                    }
                    maskSlab->resolve_layer_gpu(
                        ml, bw, bh, texNatW, texNatH,
                        desc0 + li * 4u, mBox + li * 4u, mGeom + li * 4u, mStops, stopCursor);
                    if (layerTexId != 0u && mTexId == 0u) {
                        mTexId = layerTexId;
                        mTexLayerIdx = static_cast<i32>(li);
                        float mu0 = 0.0f, mv0 = 0.0f, mu1 = 1.0f, mv1 = 1.0f;
                        if (taM && taM->is_array_slice()) {
                            mTexTier = taM->tier;
                            mTexSlice = taM->slice;
                            const float ht = 0.5f / static_cast<float>(Render::kTexArrayTierDim[taM->tier]);
                            mu0 = ht;
                            mu1 = max(ht, taM->uvScaleX - ht);
                            mv0 = ht;
                            mv1 = max(ht, taM->uvScaleY - ht);
                        }
                        mGeom[li * 4u + 0u] = mu0;
                        mGeom[li * 4u + 1u] = mv0;
                        mGeom[li * 4u + 2u] = mu1;
                        mGeom[li * 4u + 3u] = mv1;
                    }
                }
                gpuState_.bind_texture_dynamic(5u, (mTexId != 0u && mTexTier == 4u) ? static_cast<GLuint>(mTexId) : whiteTex);
                glUniform1i(locCssMaskCount_, static_cast<GLint>(lCnt));
                if (locCssMaskDesc0_ >= 0)   glUniform4fv(locCssMaskDesc0_, static_cast<GLsizei>(lCnt), desc0);
                if (locCssMaskBox_ >= 0)     glUniform4fv(locCssMaskBox_,   static_cast<GLsizei>(lCnt), mBox);
                if (locCssMaskGeom_ >= 0)    glUniform4fv(locCssMaskGeom_,  static_cast<GLsizei>(lCnt), mGeom);
                if (locCssMaskStops_ >= 0 && stopCursor > 0u)
                    glUniform2fv(locCssMaskStops_, static_cast<GLsizei>(stopCursor), mStops);
                if (locCssMaskTexMeta_ >= 0)
                    glUniform4i(locCssMaskTexMeta_, mTexId != 0u ? 1 : 0, static_cast<GLint>(mTexTier),
                                static_cast<GLint>(mTexSlice), mTexLayerIdx);
            } else if (locCssMaskCount_ >= 0) {
                const GLuint planarUv = (hasTex && texTier >= 5u) ? static_cast<GLuint>(lookup_planar_uv(texId)) : 0u;
                gpuState_.bind_texture_dynamic(5u, (planarUv != 0u) ? planarUv : whiteTex);
                glUniform1i(locCssMaskCount_, 0);
            }
            const GLuint histTex = historyTex_[historyReadIdx_];
            const bool hasHist7  = (histTex != 0u) && (gpuState_.currentTex[7] == histTex);
            gpuState_.bind_texture_dynamic(6u, (mixMode != 0) ? static_cast<GLuint>((*mix)[5]) : whiteTex);
            if (mixMode == 1) {
                gpuState_.bind_texture_dynamic(7u, static_cast<GLuint>((*mix)[6]));
            } else if (!hasHist7) {
                gpuState_.bind_texture_dynamic(7u, whiteTex);
            }
            if (locCssMix_ >= 0) glUniform1i(locCssMix_, mixMode);
            if (mixMode != 0 && locCssMixOff_ >= 0) {
                glUniform4i(locCssMixOff_, (*mix)[1], (*mix)[2], (*mix)[3], (*mix)[4]);
            }
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            if (mixMode != 0) {
                gpuState_.bind_texture_dynamic(6u, whiteTex);
                if (mixMode == 1) {
                    gpuState_.bind_texture_dynamic(7u, hasHist7 ? histTex : whiteTex);
                }
            }
            if (planarMaskRtIdx != INVALID_U32) {
                release_group_rt(planarMaskRtIdx);
            }
#else
            (void)sf; (void)bx; (void)by; (void)bw; (void)bh; (void)pivotX; (void)pivotY; (void)rotRad;
            (void)originX; (void)originY; (void)fillR; (void)fillG; (void)fillB; (void)fillA;
            (void)itemOpacity; (void)texId; (void)renderMode; (void)zRank; (void)invMaxZ; (void)whiteTex;
            (void)maskSlab; (void)yDownFbo; (void)mix;
#endif
        }

        // Stockfish-Style Compile-Time Quad Emitter Specialization (Nested RenderMode x Caps):
        // Emits directly from Pure SoA QuadPlanes into Batch (0 AoS QuadCommand, 0 RenderCommand).
        template <u32 RenderMode, u8 Caps = RENDER_CAP_NONE, bool AllowAnnihilate = true>
        inline void emit_batch_quad(
                Position<> &pos,
                const QuadPlanes &qp,
                u32 idx,
                GLuint glyphAtlasTex,
                GLuint whiteTex) noexcept
            {
                constexpr bool kHasSpec  = (Caps & RENDER_CAP_SPEC) != 0u;
                constexpr bool kHasUnits = (Caps & RENDER_CAP_UNITS) != 0u;
                constexpr bool kHasSurf  = (Caps & RENDER_CAP_SURFACE) != 0u;

                const u32 texId = qp.texIds[idx];
                // Fail-fast BEFORE loading Spec/Surface/Rect/Xform/Color on unbound textures!
                if constexpr (RenderMode == QUAD_MODE_TEXTURE)
                {
                    if (__builtin_expect(texId == 0u, 0))
                    {
                        return;
                    }
                }

                const QuadMeta m = qp.meta[idx];
                // 95% Fast Path: Plain Color/Texture quad with Caps == RENDER_CAP_NONE ->
                // ZERO Spec/Surface/Unit checks, ZERO 11-float scalar unpack, 1 direct SIMD4 push!
                if constexpr (RenderMode != QUAD_MODE_TEXT && Caps == RENDER_CAP_NONE)
                {
                    push_batch_quad_unit_flip_v4(qp.rect4[idx], qp.xform4[idx], qp.color4[idx], texId, m.renderMode, whiteTex);
                    return;
                }

                const u8 cmdFlags = qp.flags[idx];
                const Spec *slotSpec = nullptr;
                Spec scratchNormalSpec{};
                Blend hwBlend = Blend::Normal;
                if constexpr (kHasSpec)
                {
                    if ((cmdFlags & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u) [[unlikely]]
                    {
                        slotSpec = &pos.specs().at<false>(m.slot);
                        if ((slotSpec->flags & spec_f::CANCEL) != 0u) [[unlikely]] return;
                        if constexpr (AllowAnnihilate)
                        {
                            if (slotSpec->hw_blend()) hwBlend = slotSpec->blend();
                        }
                        else if (slotSpec->hw_blend())
                        {
                            scratchNormalSpec = *slotSpec;
                            scratchNormalSpec.blendVal = static_cast<u8>(Blend::Normal);
                            slotSpec = &scratchNormalSpec;
                        }
                    }
                }

                // Theorem E2.2 (Annihilating-at-Zero): Intersect / Clip / SubtractInv must zero dst
                // everywhere outside B's coverage -> render B into pooled scratch RT (Normal), then
                // fullscreen blit onto current group FBO using hardware kBlendFactors[hwBlend] (0 new shaders!).
                if constexpr (kHasSpec && AllowAnnihilate)
                {
                    if (blend_annihilates_outside(hwBlend) && !(slotSpec && slotSpec->is_adjustment())) [[unlikely]]
                    {
#if defined(STOCKCUT_HAS_GLES3)
                        if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                        flush_plain_batch_only(whiteTex);
                        const GLuint prevFbo = gpuState_.currentFbo;
                        const u32    prevW   = gpuState_.currentViewportW;
                        const u32    prevH   = gpuState_.currentViewportH;
                        if (prevW > 0u && prevH > 0u)
                        {
                            const bool prevSc = gpuState_.scissorEnabled;
                            const bool prevDt = gpuState_.depthTestEnabled;
                            const bool prevDw = gpuState_.depthWriteEnabled;
                            const u32 scratchIdx = acquire_group_rt(prevW, prevH);
                            const PassRenderTarget &srt = groupRtPool_[scratchIdx];
                            gpuState_.bind_framebuffer(srt.fbo, prevW, prevH);
                            gpuState_.set_scissor<false>();
                            gpuState_.set_depth_test<false>();
                            gpuState_.set_blend<false>();
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            gpuState_.set_blend<true>();
                            apply_blend(Blend::Normal, whiteTex);
                            emit_batch_quad<RenderMode, Caps, false>(pos, qp, idx, glyphAtlasTex, whiteTex);
                            if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                            flush_plain_batch_only(whiteTex);
                            gpuState_.bind_framebuffer(prevFbo, prevW, prevH);
                            if (prevSc) gpuState_.set_scissor<true>();
                            if (prevDt) gpuState_.set_depth_test<true>();
                            if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                            gpuState_.set_blend<true>();
                            const BlendFactors &bf = kBlendFactors[static_cast<usize>(hwBlend)];
                            gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
                            gpuState_.use_program(copyProgram_);
                            gpuState_.bind_texture<0>(srt.tex);
                            gpuState_.bind_vao(get_quad_vao());
                            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                            gpuState_.bind_texture<0>(0);
                            const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                            gpuState_.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
                            activeBlend_ = Blend::Normal;
                            release_group_rt(scratchIdx);
                            return;
                        }
#endif
                    }
                }

                const Vec4f r4 = qp.rect4[idx];
                const Vec4f xf = qp.xform4[idx];
                const Vec4f c4 = qp.color4[idx];
                const float boundsX = r4.x;
                const float boundsY = r4.y;
                const float boundsW = r4.z;
                const float boundsH = r4.w;
                const float pivotX = xf.x;
                const float pivotY = xf.y;
                const float rotRad = xf.z;
                const float r = c4.x;
                const float g = c4.y;
                const float b = c4.z;
                const float a = c4.w;

                const Surface* surfPtr = nullptr;
                const surf::Slab* maskSlab = nullptr;
                bool hasSdfEdge = false;
                if constexpr (kHasSurf)
                {
                    if ((cmdFlags & QCMD_HAS_SURFACE) != 0u) [[unlikely]]
                    {
                        surfPtr = pos.find_surface(m.slot);
                        if (surfPtr)
                        {
                            const u64 sBits = surfPtr->get_bit_word<0u>();
                            hasSdfEdge = (sBits & surf::bit::kSdfEdgeBits) != 0ULL;
                            if ((sBits & (1ULL << surf::bit::HAS_MASK)) != 0ULL) maskSlab = &pos.mask_slab();
                        }
                    }
                }

                if constexpr (RenderMode == QUAD_MODE_TEXT)
                {
                    auto emit_text_sdf_bg = [&](float bx, float by, float bw, float bh, float px, float py, bool forceNormal) noexcept {
                        if constexpr (kHasSurf) {
                            if (hasSdfEdge) [[unlikely]] {
                                if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                                flush_plain_batch_only(whiteTex);
                                const FrameBlock& fbSlot = pos.frame_blocks()[m.slot];
                                const u32 bgPacked = m.textBgFlag ? fbSlot.get_value<u32, fb_reg::TEXT_BG>() : 0u;
                                const float itemOp = fbSlot.get_value<float, fb_reg::OPACITY>();
                                const ColorRGBA bgCol = ((bgPacked >> 24) != 0u)
                                    ? rgba::premult(rgba::from_packed(bgPacked), itemOp)
                                    : ColorRGBA{0, 0, 0, 0};
                                if constexpr (kHasSpec) { if (!forceNormal && hwBlend != Blend::Normal) apply_blend(hwBlend, whiteTex); }
                                draw_css_surface_quad(*surfPtr, bx, by, bw, bh, px, py, rotRad,
                                                      active_origin_x(), active_origin_y(), bgCol.x, bgCol.y, bgCol.z, bgCol.w,
                                                      itemOp, 0u, QUAD_MODE_COLOR, currentQuadZRank_, currentInvMaxZ_, whiteTex, maskSlab);
                                if constexpr (kHasSpec) { if (!forceNormal && hwBlend != Blend::Normal) apply_blend(Blend::Normal, whiteTex); }
                            }
                        }
                    };

                    // Text Item-Shader Parity: rasterize text into tight padded RT, Y-flip to v=0-at-top, run execute_item_gpu_spec!
                    auto run_text_with_item_shader = [&](float tBx, float tBy, float tBw, float tBh, float tPx, float tPy, auto&& emitRaw) noexcept -> bool {
                        if constexpr (kHasSpec) {
                            if (slotSpec && slotSpec->has_shader()) [[unlikely]] {
#if defined(STOCKCUT_HAS_GLES3)
                                const bool prevOpaque = item_fx_batcher().opaquePass;
                                const float prevInvMaxZ = currentInvMaxZ_;
                                const u32 prevZRank = currentQuadZRank_;
                                if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                                flush_plain_batch_only(whiteTex);
                                const GLuint prevFbo = gpuState_.currentFbo;
                                const u32    prevW   = gpuState_.currentViewportW;
                                const u32    prevH   = gpuState_.currentViewportH;
                                if (prevW == 0u || prevH == 0u) return false;
                                const float ox = active_origin_x();
                                const float oy = active_origin_y();
                                float sPad = static_cast<float>(max<u16>(slotSpec->padPx, slotSpec->haloPx)) * currentUnitScale_ + 4.0f;
                                if (surfPtr) {
                                    float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                                    compute_surface_shadow_pad(*surfPtr, pL, pT, pR, pB, currentUnitScale_);
                                    sPad = max(sPad, max(max(pL, pR), max(pT, pB)) + 2.0f);
                                }
                                float minX = tBx, minY = tBy, maxX = tBx + tBw, maxY = tBy + tBh;
                                if (rotRad != 0.0f) {
                                    const float cR = std::cos(rotRad), sR = std::sin(rotRad);
                                    const float cx[2] = { tBx - tPx, tBx + tBw - tPx };
                                    const float cy[2] = { tBy - tPy, tBy + tBh - tPy };
                                    minX = 1e9f; minY = 1e9f; maxX = -1e9f; maxY = -1e9f;
                                    for (u32 xi = 0u; xi < 2u; ++xi) {
                                        for (u32 yi = 0u; yi < 2u; ++yi) {
                                            const float wx = tPx + cx[xi] * cR - cy[yi] * sR;
                                            const float wy = tPy + cx[xi] * sR + cy[yi] * cR;
                                            minX = min(minX, wx); maxX = max(maxX, wx);
                                            minY = min(minY, wy); maxY = max(maxY, wy);
                                        }
                                    }
                                }
                                const i32 ix0 = clamp<i32>(static_cast<i32>(std::floor(minX - ox - sPad)), 0, static_cast<i32>(prevW));
                                const i32 iy0 = clamp<i32>(static_cast<i32>(std::floor(minY - oy - sPad)), 0, static_cast<i32>(prevH));
                                const i32 ix1 = clamp<i32>(static_cast<i32>(std::ceil (maxX - ox + sPad)), 0, static_cast<i32>(prevW));
                                const i32 iy1 = clamp<i32>(static_cast<i32>(std::ceil (maxY - oy + sPad)), 0, static_cast<i32>(prevH));
                                if (ix1 <= ix0 || iy1 <= iy0) return true;
                                const u32 rtW = static_cast<u32>(ix1 - ix0);
                                const u32 rtH = static_cast<u32>(iy1 - iy0);
                                const float rtOx = ox + static_cast<float>(ix0);
                                const float rtOy = oy + static_cast<float>(iy0);
                                const bool prevSc = gpuState_.scissorEnabled;
                                const bool prevDt = gpuState_.depthTestEnabled;
                                const bool prevDw = gpuState_.depthWriteEnabled;
                                const u32 rtAIdx = acquire_group_rt(rtW, rtH);
                                const u32 rtBIdx = acquire_group_rt(rtW, rtH);
                                const PassRenderTarget &rtA = groupRtPool_[rtAIdx];
                                const PassRenderTarget &rtB = groupRtPool_[rtBIdx];
                                const RenderSurfaceFrame txtFrame = make_surface_frame(
                                    rtA.fbo, 0u, rtA.tex, 0u, rtAIdx, INVALID_U32, rtW, rtH, rtOx, rtOy);
                                targetStack_.push(txtFrame);
                                gpuState_.bind_framebuffer(rtA.fbo, rtW, rtH);
                                gpuState_.set_scissor<false>();
                                gpuState_.set_depth_test<false>();
                                gpuState_.set_blend<false>();
                                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                                glClear(GL_COLOR_BUFFER_BIT);
                                gpuState_.set_blend<true>();
                                apply_blend(Blend::Normal, whiteTex);
                                begin_batch_pass<false>(rtW, rtH, 0.0f);
                                emitRaw();
                                flush_batch_pass(whiteTex);
                                (void)targetStack_.pop();
                                glBindFramebuffer(GL_READ_FRAMEBUFFER, rtA.fbo);
                                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, rtB.fbo);
                                glBlitFramebuffer(0, static_cast<i32>(rtH), static_cast<i32>(rtW), 0,
                                                  0, 0, static_cast<i32>(rtW), static_cast<i32>(rtH),
                                                  GL_COLOR_BUFFER_BIT, GL_NEAREST);
                                gpuState_.invalidate_fbo();
                                release_group_rt(rtAIdx);
                                gpuState_.bind_framebuffer(prevFbo, prevW, prevH);
                                if (prevSc) gpuState_.set_scissor<true>();
                                if (prevDt) gpuState_.set_depth_test<true>();
                                if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                                if (prevOpaque) begin_batch_pass<true>(prevW, prevH, prevInvMaxZ);
                                else            begin_batch_pass<false>(prevW, prevH, prevInvMaxZ);
                                currentQuadZRank_ = prevZRank;
                                const Vec4f textRect{ rtOx, rtOy, static_cast<float>(rtW), static_cast<float>(rtH) };
                                (void)execute_item_gpu_spec(qp, idx, *slotSpec, whiteTex, rtB.tex, &textRect, true, 1.0f, false);
                                release_group_rt(rtBIdx);
                                return true;
#endif
                            }
                        }
                        return false;
                    };

                    if ((cmdFlags & QCMD_FLOW_TEXT) != 0u)
                    {
                        float fBx = boundsX, fBy = boundsY, fBw = boundsW, fBh = boundsH;
                        if (const auto *fsBg = pos.flows().get_slot(m.slot))
                        {
                            const TextBlock &pTb = pos.slot_block(m.slot);
                            const float sSx = (fsBg->lastScaleX > 0.01f) ? fsBg->lastScaleX : 1.0f;
                            const box::TextBoxes frb = box::resolve_text_boxes(
                                boundsX, boundsY, boundsW, boundsH,
                                fsBg->resolvedBoxW, fsBg->resolvedBoxH,
                                pTb.get_value<float, text_reg::ANCHOR_X>(),
                                pTb.get_value<float, text_reg::ANCHOR_Y>(),
                                (fsBg->flowFlags & txt::FLOW_EXPLICIT_W) != 0u,
                                (fsBg->flowFlags & txt::FLOW_EXPLICIT_H) != 0u,
                                box::pad_scaled(fsBg->pad, sSx, sSx));
                            fBx = frb[0].x; fBy = frb[0].y; fBw = frb[0].z; fBh = frb[0].w;
                        }
                        const float fPx = fBx + fBw * 0.5f;
                        const float fPy = fBy + fBh * 0.5f;
                        if (run_text_with_item_shader(fBx, fBy, fBw, fBh, fPx, fPy, [&]() noexcept {
                                emit_text_sdf_bg(fBx, fBy, fBw, fBh, fPx, fPy, true);
                                emit_text_flow(pos, qp, idx, glyphAtlasTex, whiteTex, true);
                            })) return;
                        emit_text_sdf_bg(fBx, fBy, fBw, fBh, fPx, fPy, false);
                        emit_text_flow(pos, qp, idx, glyphAtlasTex, whiteTex, !AllowAnnihilate);
                        return;
                    }
                    // Contract: glyphCachePtr_ đã cấp phát tại init(); slot 0 là empty sentinel (glyphCount=0)
                    assert(m.glyphSlot <= MAX_GLYPH_CACHE_SLOTS);
                    const GlyphRun &run = glyphCachePtr_[m.glyphSlot];
                    if (run.glyphCount == 0 || run.lineCount == 0)
                        return;
                    const float rs = run.renderScale;
                    const float maxLineWidth = run.maxLineWidth * rs;
                    const float totalLinesH = run.totalLinesH * rs;
                    const bool hasExplicitWidth = run.hasExplicitWidth != 0;
                    const bool hasExplicitHeight = run.hasExplicitHeight != 0;
                    const float anchorX = run.anchorX;
                    const float anchorY = run.anchorY;
                    const box::TextBoxes rb = box::resolve_text_boxes(
                        boundsX, boundsY, boundsW, boundsH,
                        maxLineWidth, totalLinesH,
                        anchorX, anchorY,
                        hasExplicitWidth, hasExplicitHeight,
                        run.pad);
                    const float boxX = rb[0].x;
                    const float boxY = rb[0].y;
                    const float boxW = rb[0].z;
                    const float boxH = rb[0].w;
                    const float topMargin = hasExplicitHeight
                        ? (rb[1].y + (rb[1].w - totalLinesH) * 0.5f)
                        : rb[1].y;
                    const float effPivotX = boxX + boxW * 0.5f;
                    const float effPivotY = boxY + boxH * 0.5f;
                    const bool wantDecoLines = (run.decoFlags & (TextDecoration::Underline | TextDecoration::Strikethrough)) != 0;
                    const float alignBaseX = rb[1].x + rb[1].z * run.alignFactor;
                    const float baseTopY = topMargin + run.supShift * rs;

                    auto emit_non_flow_text = [&](bool forceNormal) noexcept {
                        emit_text_sdf_bg(boxX, boxY, boxW, boxH, effPivotX, effPivotY, forceNormal);
                        if constexpr (kHasSpec) { if (!forceNormal && hwBlend != Blend::Normal) [[unlikely]] apply_blend(hwBlend, whiteTex); }
                        if (const curve_path::ArcCurve *cv = pos.curves().find(m.slot); cv && cv->valid != 0u) [[unlikely]]
                        {
                            emit_curved_text_glyphs(
                                pos, *cv, run, qp, idx,
                                boxX, boxY, boxW, boxH,
                                rb[1].x, rb[1].y, rb[1].z, rb[1].w,
                                effPivotX, effPivotY, glyphAtlasTex, whiteTex);
                        }
                        else
                        {
                            emit_text_glyphs(
                                pos, run, qp, idx, boxX, boxY, boxW, boxH, alignBaseX, baseTopY, topMargin,
                                effPivotX, effPivotY, glyphAtlasTex, whiteTex, wantDecoLines);
                        }
                        if constexpr (kHasSpec) { if (!forceNormal && hwBlend != Blend::Normal) [[unlikely]] apply_blend(Blend::Normal, whiteTex); }
                    };
                    if (run_text_with_item_shader(boxX, boxY, boxW, boxH, effPivotX, effPivotY, [&]() noexcept {
                            emit_non_flow_text(true);
                        })) return;
                    emit_non_flow_text(false);
                    return;
                }

                // Axiom G4: Scoped Backdrop Adjustment Layer (`type: "adjustment"` OR `backdrop-filter`)
                // Captures halo-padded viewport region of targetFbo (root stage OR isolated div FBO) with WebGL2-safe
                // edge clamping (0 dark blur border!), runs ANY fused/multi-pass shader chain via execute_item_gpu_spec,
                // and applies exact I_after = mix(B, F(B), alpha_M) for axis-aligned, rotated, offscreen, & SDF-masked shapes!
                if constexpr (kHasSpec)
                {
                    if (slotSpec && slotSpec->is_adjustment()) [[unlikely]]
                    {
                        if (slotSpec->has_shader())
                        {
#if defined(STOCKCUT_HAS_GLES3)
                            if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                            flush_plain_batch_only(whiteTex);
                            const GLuint targetFbo = gpuState_.currentFbo;
                            const u32    targetW   = gpuState_.currentViewportW;
                            const u32    targetH   = gpuState_.currentViewportH;
                            const float  itemOp    = (m.slot != ROOT_SLOT_SENTINEL)
                                                         ? pos.frame_blocks()[m.slot].get_value<float, fb_reg::OPACITY>()
                                                         : a;
                            if (targetW > 0u && targetH > 0u && itemOp > OPACITY_EPSILON && boundsW > 0.0f && boundsH > 0.0f)
                            {
                                const float ox = active_origin_x();
                                const float oy = active_origin_y();
                                float minX = boundsX, minY = boundsY, maxX = boundsX + boundsW, maxY = boundsY + boundsH;
                                if (rotRad != 0.0f)
                                {
                                    const float cR = std::cos(rotRad), sR = std::sin(rotRad);
                                    const float cx[2] = { boundsX - pivotX, boundsX + boundsW - pivotX };
                                    const float cy[2] = { boundsY - pivotY, boundsY + boundsH - pivotY };
                                    minX = 1e9f; minY = 1e9f; maxX = -1e9f; maxY = -1e9f;
                                    for (u32 xi = 0u; xi < 2u; ++xi)
                                    {
                                        for (u32 yi = 0u; yi < 2u; ++yi)
                                        {
                                            const float wx = pivotX + cx[xi] * cR - cy[yi] * sR;
                                            const float wy = pivotY + cx[xi] * sR + cy[yi] * cR;
                                            minX = min(minX, wx); maxX = max(maxX, wx);
                                            minY = min(minY, wy); maxY = max(maxY, wy);
                                        }
                                    }
                                }
                                const i32 vx0 = clamp<i32>(static_cast<i32>(std::floor(minX - ox)), 0, static_cast<i32>(targetW));
                                const i32 vy0 = clamp<i32>(static_cast<i32>(std::floor(minY - oy)), 0, static_cast<i32>(targetH));
                                const i32 vx1 = clamp<i32>(static_cast<i32>(std::ceil (maxX - ox)), 0, static_cast<i32>(targetW));
                                const i32 vy1 = clamp<i32>(static_cast<i32>(std::ceil (maxY - oy)), 0, static_cast<i32>(targetH));
                                if (vx1 > vx0 && vy1 > vy0)
                                {
                                    const i32 outW = vx1 - vx0;
                                    const i32 outH = vy1 - vy0;
                                    const i32 capPad = static_cast<i32>(std::ceil(static_cast<float>(max<u16>(slotSpec->padPx, slotSpec->haloPx)) * currentUnitScale_));
                                    const i32 cx0 = clamp<i32>(vx0 - capPad, 0, static_cast<i32>(targetW));
                                    const i32 cy0 = clamp<i32>(vy0 - capPad, 0, static_cast<i32>(targetH));
                                    const i32 cx1 = clamp<i32>(vx1 + capPad, 0, static_cast<i32>(targetW));
                                    const i32 cy1 = clamp<i32>(vy1 + capPad, 0, static_cast<i32>(targetH));
                                    const i32 visW = cx1 - cx0;
                                    const i32 visH = cy1 - cy0;
                                    assert(visW > 0 && visH > 0);
                                    const i32 glCy0 = static_cast<i32>(targetH) - cy1;
                                    const i32 glCy1 = static_cast<i32>(targetH) - cy0;

                                    // Đòn 5 Zero-Blit: allocate bgRt to exact visible intersection (visW x visH) + 1 single blit
                                    // + hardware GL_CLAMP_TO_EDGE (eliminates all 8 edge-clamp glBlitFramebuffer stalls!)
                                    const u32 bgRtIdx = acquire_group_rt(static_cast<u32>(visW), static_cast<u32>(visH));
                                    // Copy GL handles by value so subsequent acquire_group_rt() pool growth cannot dangle references.
                                    const GLuint bgFbo = groupRtPool_[bgRtIdx].fbo;
                                    const GLuint bgTex = groupRtPool_[bgRtIdx].tex;
                                    const bool prevSc = gpuState_.scissorEnabled;
                                    GLint prevScBox[4] = { 0, 0, static_cast<GLint>(targetW), static_cast<GLint>(targetH) };
                                    if (prevSc) glGetIntegerv(GL_SCISSOR_BOX, prevScBox);
                                    gpuState_.set_scissor<false>();
                                    glBindFramebuffer(GL_READ_FRAMEBUFFER, targetFbo);
                                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, bgFbo);
                                    if constexpr (arch::kAggressiveTbdrDiscard) {
                                        gpuState_.discard_color_attachment(GL_DRAW_FRAMEBUFFER);
                                    }
                                    glBlitFramebuffer(cx0, glCy1, cx1, glCy0, 0, 0, visW, visH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                                    gpuState_.invalidate_fbo();

                                    const Vec4f capRect{ static_cast<float>(cx0) + ox,
                                                         static_cast<float>(cy0) + oy,
                                                         static_cast<float>(visW),
                                                         static_cast<float>(visH) };
                                    i32 scX0 = vx0;
                                    i32 scY0 = static_cast<i32>(targetH) - vy1;
                                    i32 scX1 = vx1;
                                    i32 scY1 = static_cast<i32>(targetH) - vy0;
                                    if (prevSc)
                                    {
                                        scX0 = max<i32>(scX0, static_cast<i32>(prevScBox[0]));
                                        scY0 = max<i32>(scY0, static_cast<i32>(prevScBox[1]));
                                        scX1 = min<i32>(scX1, static_cast<i32>(prevScBox[0] + prevScBox[2]));
                                        scY1 = min<i32>(scY1, static_cast<i32>(prevScBox[1] + prevScBox[3]));
                                    }
                                    const bool needMaskComposite = (rotRad != 0.0f) || (hasSdfEdge && surfPtr != nullptr);
                                    if (needMaskComposite)
                                    {
                                        if (scX1 > scX0 && scY1 > scY0)
                                        {
                                            // P2 Plan C: Single-pass analytic SDF backdrop composite (0 mRt, 0 multiply-mask, 0 Pass A/B).
                                            const u32 fRtIdx = acquire_group_rt(static_cast<u32>(outW), static_cast<u32>(outH));
                                            const GLuint fFbo = groupRtPool_[fRtIdx].fbo;
                                            const GLuint fTex = groupRtPool_[fRtIdx].tex;
                                            const bool prevDt = gpuState_.depthTestEnabled;
                                            const bool prevDw = gpuState_.depthWriteEnabled;
                                            const bool prevBlendEn = gpuState_.blendEnabled;
                                            const bool prevOpaque = item_fx_batcher().opaquePass;
                                            const float prevInvMaxZ = currentInvMaxZ_;
                                            const u32 prevZRank = currentQuadZRank_;
                                            const float vOx = static_cast<float>(vx0) + ox;
                                            const float vOy = static_cast<float>(vy0) + oy;

                                            // 1) Render filtered backdrop F(B) into exact screen-aligned fRt [vx0..vx1, vy0..vy1]
                                            const RenderSurfaceFrame fFrame = make_surface_frame(
                                                fFbo, 0u, fTex, 0u, fRtIdx, INVALID_U32,
                                                static_cast<u32>(outW), static_cast<u32>(outH), vOx, vOy);
                                            targetStack_.push(fFrame);
                                            gpuState_.bind_framebuffer(fFbo, static_cast<u32>(outW), static_cast<u32>(outH));
                                            if constexpr (arch::kAggressiveTbdrDiscard) {
                                                gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                                            }
                                            gpuState_.set_depth_test<false>();
                                            gpuState_.set_blend<false>();
                                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                                            glClear(GL_COLOR_BUFFER_BIT);
                                            Spec filtNormalSpec = *slotSpec;
                                            filtNormalSpec.blendVal = static_cast<u8>(Blend::Normal);
                                            const bool fDrew = execute_item_gpu_spec(qp, idx, filtNormalSpec, whiteTex, bgTex, &capRect, true, 1.0f, false);
                                            (void)targetStack_.pop();

                                            // 2) Single analytic SDF draw directly onto targetFbo (mix(B,F,m) or hw_blend F*m)
                                            gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                                            if (fDrew)
                                            {
                                                gpuState_.set_scissor<true>();
                                                glScissor(scX0, scY0, scX1 - scX0, scY1 - scY0);
                                                Surface maskOnly = (hasSdfEdge && surfPtr) ? *surfPtr : surf::make_default();
                                                maskOnly.set_value<surf::bit::HAS_BORDER, 1>(false);
                                                maskOnly.set_value<surf::bit::HAS_SHADOW, 1>(false);
                                                maskOnly.set_value<surf::reg::SHADOW_COLOR>(0u);
                                                i32 mixMode = 1;
                                                if (!slotSpec->hw_blend())
                                                {
                                                    gpuState_.set_blend<false>();
                                                }
                                                else
                                                {
                                                    mixMode = blend_annihilates_outside(hwBlend) ? 3 : 2;
                                                    gpuState_.set_blend<true>();
                                                    const BlendFactors &bf = kBlendFactors[static_cast<usize>(hwBlend)];
                                                    gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
                                                }
                                                const CssMix mix{{
                                                    mixMode,
                                                    vx0,
                                                    static_cast<i32>(targetH) - vy1,
                                                    cx0,
                                                    static_cast<i32>(targetH) - 1 - cy0,
                                                    static_cast<i32>(fTex),
                                                    static_cast<i32>(bgTex)
                                                }};
                                                draw_css_surface_quad(maskOnly, boundsX, boundsY, boundsW, boundsH, pivotX, pivotY, rotRad,
                                                                      ox, oy, 1.0f, 1.0f, 1.0f, itemOp, itemOp,
                                                                      0u, QUAD_MODE_COLOR, 0u, 0.0f, whiteTex, maskSlab, false, &mix);
                                            }
                                            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                                            activeBlend_ = Blend::Normal;
                                            if (prevBlendEn) gpuState_.set_blend<true>(); else gpuState_.set_blend<false>();
                                            if (prevSc)
                                            {
                                                glScissor(prevScBox[0], prevScBox[1], prevScBox[2], prevScBox[3]);
                                                gpuState_.set_scissor<true>();
                                            }
                                            else
                                            {
                                                gpuState_.set_scissor<false>();
                                            }
                                            if (prevDt) gpuState_.set_depth_test<true>();
                                            if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                                            if (prevOpaque) begin_batch_pass<true>(targetW, targetH, prevInvMaxZ);
                                            else            begin_batch_pass<false>(targetW, targetH, prevInvMaxZ);
                                            currentQuadZRank_ = prevZRank;
                                            release_group_rt(fRtIdx);
                                        }
                                        else
                                        {
                                            gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                                            if (prevSc)
                                            {
                                                glScissor(prevScBox[0], prevScBox[1], prevScBox[2], prevScBox[3]);
                                                gpuState_.set_scissor<true>();
                                            }
                                            else
                                            {
                                                gpuState_.set_scissor<false>();
                                            }
                                        }
                                    }
                                    else
                                    {
                                        // Axis-aligned unmasked fast path: clip halo to exact [vx0..vx1, vy0..vy1] via hardware scissor
                                        // and blend exact mix(B, F(B), itemOp) via GL_CONSTANT_ALPHA!
                                        gpuState_.bind_framebuffer(targetFbo, targetW, targetH);
                                        if (scX1 > scX0 && scY1 > scY0)
                                        {
                                            gpuState_.set_scissor<true>();
                                            glScissor(scX0, scY0, scX1 - scX0, scY1 - scY0);
                                            (void)execute_item_gpu_spec(qp, idx, *slotSpec, whiteTex, bgTex, &capRect,
                                                                        true, itemOp, !slotSpec->hw_blend());
                                        }
                                        if (prevSc)
                                        {
                                            glScissor(prevScBox[0], prevScBox[1], prevScBox[2], prevScBox[3]);
                                            gpuState_.set_scissor<true>();
                                        }
                                        else
                                        {
                                            gpuState_.set_scissor<false>();
                                        }
                                    }
                                    release_group_rt(bgRtIdx);
                                }
                            }
#endif
                        }
                        const bool hasOwnSurfacePaint = surfPtr && (
                            surfPtr->get_value<bool, surf::bit::HAS_BORDER, 1>() ||
                            surfPtr->get_value<bool, surf::bit::HAS_SHADOW, 1>());
                        if (a <= OPACITY_EPSILON && !hasOwnSurfacePaint) return;
                    }
                }

                // Surface + Custom GPU Shader / CSS Filter (pre-renders rounded/bordered/fitted Surface into RT first!)
                if constexpr (kHasSpec)
                {
                    if (slotSpec && slotSpec->has_shader() && !slotSpec->is_adjustment()) [[unlikely]]
                    {
                        if constexpr (kHasSurf)
                        {
                            if (hasSdfEdge || (surfPtr && slotSpec->padPx > 0u)) [[unlikely]]
                            {
#if defined(STOCKCUT_HAS_GLES3)
                                if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                                flush_plain_batch_only(whiteTex);
                                float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                                compute_surface_shadow_pad(*surfPtr, pL, pT, pR, pB, currentUnitScale_);
                                const float symPad = max<float>(static_cast<float>(slotSpec->padPx) * currentUnitScale_,
                                                                max(max(pL, pR), max(pT, pB)));
                                const u32 haloU = static_cast<u32>(std::ceil(symPad));
                                const u32 rtW = max<u32>(1u, static_cast<u32>(std::ceil(boundsW)) + haloU * 2u);
                                const u32 rtH = max<u32>(1u, static_cast<u32>(std::ceil(boundsH)) + haloU * 2u);
                                const GLuint prevFbo = gpuState_.currentFbo;
                                const u32    prevW   = gpuState_.currentViewportW;
                                const u32    prevH   = gpuState_.currentViewportH;
                                const bool   prevSc  = gpuState_.scissorEnabled;
                                const bool   prevDt  = gpuState_.depthTestEnabled;
                                const bool   prevDw  = gpuState_.depthWriteEnabled;
                                const u32    rtIdx   = acquire_group_rt(rtW, rtH);
                                const PassRenderTarget &prt = groupRtPool_[rtIdx];
                                gpuState_.bind_framebuffer(prt.fbo, rtW, rtH);
                                if constexpr (arch::kAggressiveTbdrDiscard) {
                                    gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                                }
                                gpuState_.set_scissor<false>();
                                gpuState_.set_depth_test<false>();
                                gpuState_.set_blend<false>();
                                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                                glClear(GL_COLOR_BUFFER_BIT);
                                gpuState_.set_blend<true>();
                                apply_blend(Blend::Normal, whiteTex);
                                const float itemOp = (m.slot != ROOT_SLOT_SENTINEL) ? pos.frame_blocks()[m.slot].get_value<float, fb_reg::OPACITY>() : a;
                                draw_css_surface_quad(*surfPtr, 0.0f, 0.0f, boundsW, boundsH, boundsW * 0.5f, boundsH * 0.5f, 0.0f,
                                                      -static_cast<float>(haloU), -static_cast<float>(haloU),
                                                      r, g, b, a, itemOp, texId, m.renderMode, 0u, 0.0f, whiteTex, maskSlab, true);
                                gpuState_.bind_framebuffer(prevFbo, prevW, prevH);
                                if (prevSc) gpuState_.set_scissor<true>();
                                if (prevDt) gpuState_.set_depth_test<true>();
                                if (prevDw) gpuState_.set_depth_write<true>(); else gpuState_.set_depth_write<false>();
                                const Vec4f paddedRect{ boundsX - static_cast<float>(haloU),
                                                        boundsY - static_cast<float>(haloU),
                                                        static_cast<float>(rtW),
                                                        static_cast<float>(rtH) };
                                const bool ran = execute_item_gpu_spec(qp, idx, *slotSpec, whiteTex, prt.tex, &paddedRect);
                                release_group_rt(rtIdx);
                                if (ran) return;
#endif
                            }
                        }
                        if (item_fx_batcher().push_item_fx(*this, qp, idx, *slotSpec, whiteTex)) return;
                        if (execute_item_gpu_spec(qp, idx, *slotSpec, whiteTex)) return;
                    }
                }

                // Image / Video GridNxM Unit decomposition (4-Wide SIMD128 evaluated tiles + hierarchical parent rotation)
                if constexpr (kHasUnits)
                {
                    if ((cmdFlags & QCMD_HAS_UNITS) != 0u) [[unlikely]]
                    {
                        const auto &ua = pos.units();
                        const unit::Slot *sd = ua.slot(m.slot);
                        if (sd && sd->count > 0u)
                        {
                            const Unit *units = ua.units(sd->begin);
                            const unit::Dyn *dyns = ua.dyn(sd->begin);
                            const bool hasParentRot = (rotRad != 0.0f);
                            const float pCos = hasParentRot ? std::cos(rotRad) : 1.0f;
                            const float pSin = hasParentRot ? std::sin(rotRad) : 0.0f;
                            for (u32 ui = 0u; ui < sd->count; ++ui)
                            {
                                const Unit &u = units[ui];
                                const unit::Dyn &ud = dyns[ui];
                                const float uaAlpha = a * ud.alpha;
                                if (uaAlpha <= OPACITY_EPSILON) continue;
                                float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
                                un::get_uv(u, u0, v0, u1, v1);
                                float tx = boundsX + u0 * boundsW + ud.dx;
                                float ty = boundsY + v0 * boundsH + ud.dy;
                                float tw = (u1 - u0) * boundsW * ud.sx;
                                float th = (v1 - v0) * boundsH * ud.sy;
                                float tcx = tx + tw * 0.5f;
                                float tcy = ty + th * 0.5f;
                                if (hasParentRot)
                                {
                                    const float lx = tcx - pivotX;
                                    const float ly = tcy - pivotY;
                                    tcx = pivotX + (lx * pCos - ly * pSin);
                                    tcy = pivotY + (lx * pSin + ly * pCos);
                                    tx = tcx - tw * 0.5f;
                                    ty = tcy - th * 0.5f;
                                }
                                const Blend ub = (ud.flags & unit::dyn_f::BLEND) ? static_cast<Blend>(ud.blend()) : hwBlend;
                                if (ub != activeBlend_) apply_blend(ub, whiteTex);
                                push_batch_quad(
                                    tx, ty, tw, th,
                                    tcx, tcy, rotRad + ud.rot,
                                    r, g, b, uaAlpha,
                                    texId, static_cast<float>(m.renderMode), 0u,
                                    u0, v0, u1, v1,
                                    whiteTex);
                            }
                            if (activeBlend_ != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                            return;
                        }
                    }
                }

                // CSS Surface SDF Draw (borders / 4-corner radii / box-shadow / clip-path / mask-image) OR Fast Batched object-fit
                if constexpr (kHasSurf)
                {
                    if (hasSdfEdge) [[unlikely]]
                    {
                        if (item_fx_batcher().chainCount > 0u) item_fx_batcher().flush_and_reset(*this, whiteTex);
                        // Preserve pending CSS surface batch so consecutive cards coalesce up to 85 instances/draw!
                        flush_plain_batch_only<false>(whiteTex);
                        const float itemOp = (m.slot != ROOT_SLOT_SENTINEL) ? pos.frame_blocks()[m.slot].get_value<float, fb_reg::OPACITY>() : a;
                        if constexpr (kHasSpec) { if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(hwBlend, whiteTex); }
                        draw_css_surface_quad(*surfPtr, boundsX, boundsY, boundsW, boundsH, pivotX, pivotY, rotRad,
                                              active_origin_x(), active_origin_y(), r, g, b, a, itemOp,
                                              texId, m.renderMode, currentQuadZRank_, currentInvMaxZ_, whiteTex, maskSlab);
                        if constexpr (kHasSpec) { if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(Blend::Normal, whiteTex); }
                        return;
                    }
                    if constexpr (RenderMode == QUAD_MODE_TEXTURE)
                    {
                        if (surfPtr) [[unlikely]]
                        {
                            Vec4f fitBox{}, fitUv{};
                            resolve_object_fit(boundsW, boundsH, texId, *surfPtr, fitBox, fitUv);
                            const float fx = boundsX + fitBox.x * boundsW;
                            const float fy = boundsY + fitBox.y * boundsH;
                            const float fw = max(0.0f, (fitBox.z - fitBox.x) * boundsW);
                            const float fh = max(0.0f, (fitBox.w - fitBox.y) * boundsH);
                            if (fw <= 0.0f || fh <= 0.0f) return;
                            if constexpr (kHasSpec) { if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(hwBlend, whiteTex); }
                            push_batch_quad(fx, fy, fw, fh, pivotX, pivotY, rotRad, r, g, b, a,
                                            texId, static_cast<float>(m.renderMode), 0u,
                                            fitUv.x, fitUv.y, fitUv.z, fitUv.w, whiteTex);
                            if constexpr (kHasSpec) { if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(Blend::Normal, whiteTex); }
                            return;
                        }
                    }
                }

                // Tier-A 0-FBO Hardware Blend on whole item (Image/Video/Path/Color)
                if constexpr (kHasSpec)
                {
                    if (!item_fx_batcher().opaquePass && item_fx_batcher().chainCount > 0u) [[unlikely]]
                    {
                        if (item_fx_batcher().push_plain(*this, qp, idx, slotSpec, whiteTex)) return;
                    }
                    if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(hwBlend, whiteTex);
                }
                push_batch_quad_unit_flip_v4(r4, xf, c4, texId, m.renderMode, whiteTex);
                if constexpr (kHasSpec)
                {
                    if (hwBlend != Blend::Normal) [[unlikely]] apply_blend(Blend::Normal, whiteTex);
                }
            }

        template <u32 RenderMode, u8 Caps = RENDER_CAP_NONE>
        static void emit_batch_quad_thunk(
            Impl &self, Position<> &pos, const QuadPlanes &qp, u32 idx, GLuint glyphAtlasTex, GLuint whiteTex
        ) noexcept
        {
            self.emit_batch_quad<RenderMode, Caps>(pos, qp, idx, glyphAtlasTex, whiteTex);
        }
        using EmitFn = void (*)(Impl &, Position<> &, const QuadPlanes &, u32, GLuint, GLuint) noexcept;
        template <u8 Caps>
        static constexpr MultiArray<EmitFn, 4> kEmitTable = {{
            &emit_batch_quad_thunk<QUAD_MODE_COLOR, Caps>,
            &emit_batch_quad_thunk<QUAD_MODE_TEXTURE, Caps>,
            nullptr,
            &emit_batch_quad_thunk<QUAD_MODE_TEXT, Caps>
        }};
        template <u8 Caps = RENDER_CAP_NONE>
        inline void push_render_command(
            Position<> &pos,
            const QuadPlanes &qp,
            u32 idx,
            GLuint glyphAtlasTex,
            GLuint whiteTex,
            u32 zRank = 0u) noexcept
        {
            const QuadMeta m = qp.meta[idx];
            const Vec4f r4 = qp.rect4[idx];
            if (__builtin_expect(m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f, 0))
            {
                return;
            }
            assert(m.renderMode < 4u && m.renderMode != 2u);
            currentQuadZRank_ = zRank;
            kEmitTable<Caps>[m.renderMode](*this, pos, qp, idx, glyphAtlasTex, whiteTex);
        }
        template <u8 Caps>
        static void push_render_command_thunk(
            Impl &self, Position<> &pos, const QuadPlanes &qp, u32 idx, GLuint glyphAtlasTex, GLuint whiteTex, u32 zRank
        ) noexcept
        {
            self.push_render_command<Caps>(pos, qp, idx, glyphAtlasTex, whiteTex, zRank);
        }
        using PushCmdFn = void (*)(Impl &, Position<> &, const QuadPlanes &, u32, GLuint, GLuint, u32) noexcept;
        static constexpr MultiArray<PushCmdFn, 8> kPushCmdLut = {{
            &push_render_command_thunk<0u>,
            &push_render_command_thunk<1u>,
            &push_render_command_thunk<2u>,
            &push_render_command_thunk<3u>,
            &push_render_command_thunk<4u>,
            &push_render_command_thunk<5u>,
            &push_render_command_thunk<6u>,
            &push_render_command_thunk<7u>
        }};
        template <bool HdrLinear = false>
        PassRenderTarget *bind_pass_target(u32 targetId, u32 width, u32 height, GLuint sceneFbo) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!targetStack_.empty() && targetId <= 1u)
            {
                const RenderSurfaceFrame &gf = targetStack_.top();
                gpuState_.bind_framebuffer(sf_fbo(gf, targetId), sf_w(gf), sf_h(gf));
                if (targetId == 1u) gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                return nullptr;
            }
            if (targetId == 0)
            {
                gpuState_.bind_framebuffer(sceneFbo, width, height);
                return nullptr;
            }
            PassRenderTarget &t = passTargets_[targetId];
            constexpr GLenum kFmt = HdrLinear ? GL_R11F_G11F_B10F : GL_RGBA8;
            ensure_fbo_target_fmt(t.fbo, t.tex, t.width, t.height, t.internalFmt, width, height, GL_LINEAR, kFmt);
            gpuState_.bind_framebuffer(t.fbo, width, height);
            // TRỤ CỘT 2: TILE SRAM LOADOP = DONTCARE (Bỏ qua nạp tile VRAM cũ vào tile memory)
            gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
            return &t;
        }
        inline bool probe_bloom_hdr_ok() noexcept
        {
            if (bloomHdrProbed_) [[likely]] return bloomHdrFloatOk_;
            bloomHdrProbed_ = true;
            if constexpr (arch::kIsMobile)
            {
                if ((hwCapsMask_ & arch::HW_CAP_CB_FLOAT) == 0u)
                {
                    bloomHdrFloatOk_ = false;
                    return false;
                }
            }
            GLuint testTex = 0u, testFbo = 0u;
            glGenTextures(1, &testTex);
            glGenFramebuffers(1, &testFbo);
            gpuState_.bind_texture<0>(testTex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F, 4, 4, 0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, nullptr);
            glBindFramebuffer(GL_FRAMEBUFFER, testFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, testTex, 0);
            const bool ok = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &testFbo);
            glDeleteTextures(1, &testTex);
            gpuState_.bind_texture<0>(0);
            gpuState_.invalidate_fbo();
            bloomHdrFloatOk_ = ok;
            return ok;
        }
        PassRenderTarget &bind_bloom_mip_target(u32 lvl, u32 width, u32 height) noexcept
        {
            assert(lvl < timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS);
            PassRenderTarget &t = bloomMipTargets_[lvl];
            const GLenum fmt = probe_bloom_hdr_ok() ? GL_R11F_G11F_B10F : GL_RGBA8;
            ensure_fbo_target_fmt(t.fbo, t.tex, t.width, t.height, t.internalFmt, width, height, GL_LINEAR, fmt);
            gpuState_.bind_framebuffer(t.fbo, width, height);
            gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
            return t;
        }
        GLuint resolve_source_tex(u32 targetId, GLuint sceneTex) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!targetStack_.empty() && targetId <= 1u)
                return sf_tex(targetStack_.top(), targetId);
            return (targetId == 0) ? sceneTex : passTargets_[targetId].tex;
        }
        void resolve_target_size(u32 targetId, u32 defaultW, u32 defaultH, u32 &outW, u32 &outH) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!targetStack_.empty() && targetId <= 1u)
            {
                outW = sf_w(targetStack_.top());
                outH = sf_h(targetStack_.top());
                return;
            }
            if (targetId == 0)
            {
                outW = defaultW;
                outH = defaultH;
                return;
            }
            const PassRenderTarget &t = passTargets_[targetId];
            assert(t.width > 0u && t.height > 0u);
            outW = t.width;
            outH = t.height;
        }

        // ====================================================================
        // COMPOSITE ENTITY (DIV) GPU SHADER, UNLIMITED RT POOL & 3-TIER EXEC
        // ====================================================================
        u32 acquire_group_rt(u32 w, u32 h) noexcept
        {
            const u32 safeW = max<u32>(1u, w);
            const u32 safeH = max<u32>(1u, h);
            const u32 idx = groupRtPool_.acquire([&](const PassRenderTarget &e) noexcept -> u64 {
                if (e.fbo != 0u && e.tex != 0u && e.width == safeW && e.height == safeH) return 0ULL;
                return 1ULL + static_cast<u64>(e.width) * static_cast<u64>(e.height);
            });
            PassRenderTarget &e = groupRtPool_[idx];
            ensure_fbo_target_fmt(e.fbo, e.tex, e.width, e.height, e.internalFmt, safeW, safeH, GL_LINEAR, GL_RGBA8);
            return idx;
        }
        inline void release_group_rt(u32 idx) noexcept
        {
            groupRtPool_.release(idx);
        }
        void release_all_group_rts() noexcept
        {
            groupRtPool_.clear_with([this](PassRenderTarget &e) noexcept {
                if (e.fbo != 0u) { glDeleteFramebuffers(1, &e.fbo); e.fbo = 0u; }
                if (e.tex != 0u) { glDeleteTextures(1, &e.tex);     e.tex = 0u; }
                e.width = 0u;
                e.height = 0u;
                e.internalFmt = 0u;
            });
            targetStack_.clear();
        }

        void composite_group_texture(
            GLuint srcTex,
            float srcOriginX, float srcOriginY, u32 srcW, u32 srcH,
            const timeline::GroupDesc &gd,
            const timeline::GroupEval &ge,
            GLuint dstFbo, u32 dstW, u32 dstH,
            float dstOriginX, float dstOriginY,
            float scaleX, float scaleY
        ) noexcept
        {
            assert(groupCompProgram_ != 0u);
            if (srcTex == 0u || srcW == 0u || srcH == 0u || dstW == 0u || dstH == 0u)
                return;
            const usize bIdx = min<usize>(static_cast<usize>(gd.blendMode), static_cast<usize>(Blend::Nb) - 1u);
            const bool annihilates = blend_annihilates_outside(static_cast<u8>(bIdx));
            const float sMin = min(scaleX, scaleY);
            const float clipModeF = ((gd.isoFlags & timeline::GRP_ISO_HAS_CLIP) != 0u)
                                        ? static_cast<float>(static_cast<u8>(gd.clipShape))
                                        : 0.0f;

            // Theorem E2.2 (Annihilating-at-Zero for Container Divs): Clip / Intersect / SubtractInv MUST zero dst
            // everywhere src.a == 0 (both discarded interior pixels and pixels outside tight srcW x srcH)!
            // Render groupCompProgram_ into a cleared dstW x dstH scratch RT with Normal blend, then fullscreen blit
            // onto dstFbo via copyProgram_ (0 discard!) using hardware kBlendFactors[bIdx].
            if (annihilates) [[unlikely]]
            {
                const u32 scratchIdx = acquire_group_rt(dstW, dstH);
                const PassRenderTarget &srt = groupRtPool_[scratchIdx];
                gpuState_.bind_framebuffer(srt.fbo, dstW, dstH);
                gpuState_.set_scissor<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.set_blend<false>();
                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                glClear(GL_COLOR_BUFFER_BIT);
                gpuState_.set_blend<true>();
                const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                gpuState_.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
                gpuState_.use_program(groupCompProgram_);
                gpuState_.bind_texture<0>(srcTex);
                gpuState_.bind_vao(get_quad_vao());
                glUniform4f(locGrpSrcRect_, srcOriginX, srcOriginY, static_cast<float>(srcW), static_cast<float>(srcH));
                glUniform4f(locGrpAff0_, ge.xform.a, ge.xform.b, ge.xform.c, ge.xform.d);
                glUniform4f(locGrpAff1_, ge.xform.tx, ge.xform.ty,
                            2.0f / static_cast<float>(dstW), -2.0f / static_cast<float>(dstH));
                glUniform2f(locGrpDstOrigin_, dstOriginX, dstOriginY);
                glUniform4f(locGrpClipRect_,
                            gd.localX * scaleX, gd.localY * scaleY,
                            (gd.localX + gd.localW) * scaleX, (gd.localY + gd.localH) * scaleY);
                glUniform4f(locGrpMod_, ge.worldOpacity, gd.borderRadiusPx * sMin, clipModeF, 0.0f);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                gpuState_.bind_framebuffer(dstFbo, dstW, dstH);
                const BlendFactors &bf = kBlendFactors[bIdx];
                gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
                gpuState_.use_program(copyProgram_);
                gpuState_.bind_texture<0>(srt.tex);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                gpuState_.bind_texture<0>(0);
                gpuState_.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
                release_group_rt(scratchIdx);
                return;
            }

            gpuState_.bind_framebuffer(dstFbo, dstW, dstH);
            gpuState_.set_scissor<false>();
            gpuState_.set_depth_test<false>();
            gpuState_.set_blend<true>();
            const BlendFactors &bf = kBlendFactors[bIdx];
            gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
            gpuState_.use_program(groupCompProgram_);
            gpuState_.bind_texture<0>(srcTex);
            gpuState_.bind_vao(get_quad_vao());

            glUniform4f(locGrpSrcRect_, srcOriginX, srcOriginY, static_cast<float>(srcW), static_cast<float>(srcH));
            glUniform4f(locGrpAff0_, ge.xform.a, ge.xform.b, ge.xform.c, ge.xform.d);
            glUniform4f(locGrpAff1_, ge.xform.tx, ge.xform.ty,
                        2.0f / static_cast<float>(dstW), -2.0f / static_cast<float>(dstH));
            glUniform2f(locGrpDstOrigin_, dstOriginX, dstOriginY);
            glUniform4f(locGrpClipRect_,
                        gd.localX * scaleX, gd.localY * scaleY,
                        (gd.localX + gd.localW) * scaleX, (gd.localY + gd.localH) * scaleY);
            glUniform4f(locGrpMod_, ge.worldOpacity, gd.borderRadiusPx * sMin, clipModeF, 0.0f);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            gpuState_.bind_texture<0>(0);
            if (bIdx != static_cast<usize>(Blend::Normal))
            {
                const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                gpuState_.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
            }
        }

        GLuint apply_group_own_fx(
            const timeline::GroupDesc &gd,
            GLuint inTex, u32 rtIdxA, u32 &rtIdxB,
            u32 rtW, u32 rtH,
            Telemetry &telem
        ) noexcept
        {
#if defined(__EMSCRIPTEN__)
            if (gd.ownerSlot == INVALID_U16) return inTex;
            auto& activePos = scene_pos();
            const Spec &sp = activePos.specs().at<false>(gd.ownerSlot);
            if (!sp.has_shader()) return inTex;

            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls<false>(
                activePos.specs(), sp, gd.ownerSlot, currentFrameTimeSec_, currentFrameBass_, 1.0f, calls);
            if (callCnt == 0u) return inTex;

            if (!itemSpecPlanTT_) [[unlikely]] {
                itemSpecPlanTT_ = make_unique_aligned<ItemSpecPlanTT>();
            }
            const Key grpKey = hash_mix64(
                sp.key ^ (static_cast<u64>(gd.ownerSlot) << 40) ^ 0x4752505F504C4E31ULL,
                (static_cast<u64>(rtW) << 16) | static_cast<u64>(rtH)) | 1ULL;
            bool grpHit = false;
            auto* grpEntry = itemSpecPlanTT_->probe_or_allocate(grpKey, grpHit);
            effect::Plan& fplan = grpEntry->payload;
            if (!grpHit) fplan.epochCount = 0u;
            fplan.compile_or_patch(
                fplan, calls, callCnt, rtW, rtH, effect_algebra::TileSum::full_active(), &activePos.fx_arena());
            if (fplan.epochCount == 0u) return inTex;

            if (rtIdxB == INVALID_U32)
            {
                rtIdxB = acquire_group_rt(rtW, rtH);
            }
            GLuint curTex = inTex;
            const GLuint fboA = groupRtPool_[rtIdxA].fbo;
            const GLuint texA = groupRtPool_[rtIdxA].tex;
            const GLuint fboB = groupRtPool_[rtIdxB].fbo;
            const GLuint texB = groupRtPool_[rtIdxB].tex;

            gpuState_.set_scissor<false>();
            gpuState_.set_blend<false>();
            gpuState_.set_depth_test<false>();
            gpuState_.bind_vao(get_quad_vao());

            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
            {
                const bool writeToB = (curTex == texA);
                const GLuint dstFbo = writeToB ? fboB : fboA;
                const GLuint dstTex = writeToB ? texB : texA;
                gpuState_.bind_framebuffer(dstFbo, rtW, rtH);
                gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                fuseGpu_.run(gpuState_, fplan, fplan.epochs[ei], curTex, nullptr);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                if (fplan.epochs[ei].isGeomBarrier != 0u)
                {
                    gpuState_.bind_texture<3>(0);
                    gpuState_.bind_texture<2>(0);
                    gpuState_.bind_texture<1>(0);
                }
                gpuState_.bind_texture<0>(0);
                curTex = dstTex;
            }
            telem.stageFxFusedCount++;
            return curTex;
#else
            (void)gd; (void)rtIdxA; (void)rtIdxB; (void)rtW; (void)rtH; (void)telem;
            return inTex;
#endif
        }

        // Per-Span Tier-2 GPU FX Chain (reuses groupRtPool_ + effect::fuse_run + PipeTT — ZERO new FBO pool!)
        GLuint apply_span_fx_chain(
            u16 fxHead, u16 ownerSlot,
            GLuint inTex, u32 rtIdxA, u32 &rtIdxB,
            u32 rtW, u32 rtH, float bass, u32 &outHaloPx
        ) noexcept
        {
            outHaloPx = 0u;
#if defined(__EMSCRIPTEN__)
            if (fxHead == INVALID_U16) return inTex;
            auto &fxArena = scene_pos().fx_arena();
            const auto &fxReg = effect_registry::EffectRegistry::instance();
            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            u32 callCnt = 0u;
            u16 cur = fxHead;
            u32 guard = 0u;
            while (cur != INVALID_U16 && cur < fxArena.instanceCount &&
                   callCnt < effect::FUSION_MAX_INPUT_EFFECTS && guard < 32u)
            {
                const Fx &fx = fxArena.item(cur);
                const u16 sid = fx.schema();
                if (sid != 0u)
                {
                    if (const auto *sc = fxReg.get_schema(sid); sc && (sc->glslFnLen > 0u || sc->graphId > 0u) && sc->algebraWord != 0ULL)
                    {
                        if (fxArena.has_sub(cur))
                        {
                            fxArena.eval_sub(cur, currentFrameTimeSec_, 1.0f, currentFrameTimeSec_, bass);
                        }
                        effect::FxCall &c = calls[callCnt++];
                        c = effect::FxCall{};
                        c.algebraWord     = sc->algebraWord;
                        c.effectHash      = fx.hash();
                        c.slot            = ownerSlot;
                        c.timeSec         = currentFrameTimeSec_;
                        c.env             = 1.0f;
                        c.extra0          = bass;
                        c.alpha           = 1.0f;
                        c.schemaId        = sid;
                        c.instanceSlot    = cur;
                        c.blockRegOff     = fx.roff();
                        c.blockFloatCount = fx.floats();
                    }
                }
                cur = fx.next_fx();
                ++guard;
            }
            if (callCnt == 0u) return inTex;
            // EffectArena::attach_head prepends -> reverse to execute in exact JSON declaration order!
            for (u32 i = 0u; i * 2u < callCnt; ++i)
            {
                const effect::FxCall tmp = calls[i];
                calls[i] = calls[callCnt - 1u - i];
                calls[callCnt - 1u - i] = tmp;
            }

            auto &ps = pull_scratch();
            auto &spanFxPlans = ps.spanFxPlans;
            auto &spanFxIdx = ps.spanFxIdx;
            const u32 nextIdx = spanFxIdx ^ 1u;
            spanFxPlans[nextIdx].compile_or_patch(
                spanFxPlans[spanFxIdx], calls, callCnt, rtW, rtH, effect_algebra::TileSum::full_active(), &fxArena);
            spanFxIdx = nextIdx;
            const effect::Plan &fplan = spanFxPlans[nextIdx];
            if (fplan.epochCount == 0u) return inTex;

            if (rtIdxB == INVALID_U32)
            {
                rtIdxB = acquire_group_rt(rtW, rtH);
            }
            GLuint curTex = inTex;
            const GLuint fboA = groupRtPool_[rtIdxA].fbo;
            const GLuint texA = groupRtPool_[rtIdxA].tex;
            const GLuint fboB = groupRtPool_[rtIdxB].fbo;
            const GLuint texB = groupRtPool_[rtIdxB].tex;

            gpuState_.set_scissor<false>();
            gpuState_.set_blend<false>();
            gpuState_.set_depth_test<false>();
            gpuState_.bind_vao(get_quad_vao());

            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
            {
                const bool writeToB = (curTex == texA);
                const GLuint dstFbo = writeToB ? fboB : fboA;
                const GLuint dstTex = writeToB ? texB : texA;
                gpuState_.bind_framebuffer(dstFbo, rtW, rtH);
                gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                fuseGpu_.run(gpuState_, fplan, fplan.epochs[ei], curTex, nullptr);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                if (fplan.epochs[ei].isGeomBarrier != 0u)
                {
                    gpuState_.bind_texture<3>(0);
                    gpuState_.bind_texture<2>(0);
                    gpuState_.bind_texture<1>(0);
                }
                gpuState_.bind_texture<0>(0);
                curTex = dstTex;
            }
            return curTex;
#else
            (void)fxHead; (void)ownerSlot; (void)rtIdxA; (void)rtIdxB; (void)rtW; (void)rtH; (void)bass;
            return inTex;
#endif
        }

        // ====================================================================
        // UNIFIED COMPILE-TIME SPECIALIZED PULL-COMPOSITOR (STAGE & TIER-1 DIV)
        //   - IsGroupPull == false: Whole-Stage Direct Scanout (fbo=0, BLEND=OFF, 0 group ops!)
        //   - IsGroupPull == true:  Tier-1 PullGroup (0 FBO, tight scissor, blendMode, SDF clip, atomic opacity!)
        // Eliminates 250+ lines of duplicated packing logic & specializes machine code per mode!
        // ====================================================================
        template <bool IsGroupPull>
        bool execute_pull_pass(
            const QuadPlanes &qp,
            u32 commandCount,
            u32 firstLayerIdx,
            const effect::Plan *stagePlanPtr,
            const effect::Epoch *stageEpochPtr,
            GLuint dstFbo,
            u32 dstW,
            u32 dstH,
            float clearR, float clearG, float clearB, float clearA,
            u16 groupId,
            float dstOriginX, float dstOriginY,
            float scaleX, float scaleY,
            bool hasGroupUvFx,
            GLuint whiteTex,
            Telemetry &telem
        ) noexcept
        {
#if defined(__EMSCRIPTEN__)
            auto &activePos = scene_pos();
            const auto &scopes = activePos.scopes();
            if constexpr (IsGroupPull)
            {
                assert(groupId < scopes.groupCount);
                if (!scopes.eval[groupId].visible) return true;
            }

            auto &ps = pull_scratch();
            auto &pullLayers = ps.pullLayers;
            auto &pullItemPlans = ps.pullItemPlans;
            auto &pullPlanBank = ps.pullPlanBank;
            auto &pullOverflowPlan = ps.pullOverflowPlan;
            auto &unifiedTape = ps.unifiedTape;
            MultiArray<effect::PullItemFxDesc, effect::PULL_MAX_ITEM_CHAINS> itemChains{};
            MultiArray<GLuint, 4> dynTexIds{{ whiteTex, whiteTex, whiteTex, whiteTex }};
            const u32 prevBank = pullPlanBank;
            const u32 curBank  = prevBank ^ 1u;
            u32 pullCount = 0u;
            u32 itemChainCount = 0u;
            u32 dynTexCount = 0u;
            u32 tapeCursor = 0u;
            u32 blendSplitIdx = 0xFFFFFFFFu;

            if (stagePlanPtr && stageEpochPtr && stageEpochPtr->tapeVec4Count > 0u)
            {
                const u32 stVec4 = stageEpochPtr->tapeVec4Count;
                if (stVec4 > effect::FUSION_EPOCH_MAX_VEC4) return false;
                std::memcpy(unifiedTape.data(),
                            stagePlanPtr->paramTape.data() + (stageEpochPtr->tapeVec4Begin * 4u),
                            static_cast<usize>(stVec4) * 16u);
                tapeCursor = stVec4;
            }

            const i32 minIdx = IsGroupPull ? 0 : static_cast<i32>(firstLayerIdx);
            for (i32 ci = static_cast<i32>(commandCount) - 1; ci >= minIdx; --ci)
            {
                const QuadMeta m = qp.meta[ci];
                if constexpr (IsGroupPull)
                {
                    if (m.slot == ROOT_SLOT_SENTINEL || !scopes.is_slot_in_group(m.slot, groupId))
                        continue;
                    if ((qp.flags[ci] & (QCMD_HAS_UNITS | QCMD_NO_PULL)) != 0u ||
                        m.renderMode == QUAD_MODE_TEXT || m.opCode == CMD_DRAW_TEXT)
                        return false;
                }
                const Vec4f r4 = qp.rect4[ci];
                const u32 cTexId = qp.texIds[ci];
                if (m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f) continue;
                if (m.renderMode == QUAD_MODE_TEXTURE && cTexId == 0u)
                    continue;
                if (pullCount >= effect::PULL_MAX_LAYERS) return false;

                const Vec4f xf = qp.xform4[ci];
                const Vec4f c4 = qp.color4[ci];
                const Spec *sp = ((qp.flags[ci] & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u)
                    ? &activePos.specs().at<false>(m.slot) : nullptr;
                const u32 lBlend = (sp && sp->hw_blend()) ? static_cast<u32>(sp->blendVal) : 0u;
                if (lBlend != 0u && blendSplitIdx == 0xFFFFFFFFu)
                {
                    blendSplitIdx = pullCount;
                }

                u32 fxChainId = 0u;
                u32 fxTapeOff = 0u;
                bool needsDynSampler2D = false;
                bool hasItemUvStage = false;
                if (sp && sp->has_shader())
                {
                    effect::FxCall itemCalls[effect::FUSION_MAX_INPUT_EFFECTS];
                    const u32 callCnt = effect::collect_item_fx_calls(
                        activePos.specs(), *sp, m.slot, currentFrameTimeSec_, currentFrameBass_, c4.w, itemCalls);
                    const u32 iw = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
                    const u32 ih = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
                    const bool hasFreeSlot = (itemChainCount < effect::PULL_MAX_ITEM_CHAINS);
                    const u32 prevIdx = hasFreeSlot ? itemChainCount : 0u;
                    effect::Plan &workPlan = hasFreeSlot ? pullItemPlans[curBank][itemChainCount] : pullOverflowPlan;
                    workPlan.compile_or_patch(
                        pullItemPlans[prevBank][prevIdx], itemCalls, callCnt, iw, ih,
                        effect_algebra::TileSum::full_active(), &activePos.fx_arena());
                    if (workPlan.epochCount != 1u || workPlan.epochs[0].isGeomBarrier != 0u)
                        return false;
                    const effect::Epoch &ie = workPlan.epochs[0];
                    const Key cKey = ie.pipelineKey;
                    u32 foundChain = 0u;
                    for (u32 k = 0u; k < itemChainCount; ++k)
                    {
                        if (itemChains[k].chainKey == cKey) { foundChain = k + 1u; break; }
                    }
                    if (foundChain == 0u)
                    {
                        if (!hasFreeSlot) return false;
                        itemChains[itemChainCount] = effect::PullItemFxDesc{ &workPlan, &workPlan.epochs[0], cKey };
                        foundChain = ++itemChainCount;
                    }
                    fxChainId = foundChain;
                    needsDynSampler2D = ie.has_sample_stage();
                    hasItemUvStage = ie.has_uv_stage();
                    const u32 itemVec4s = ie.tapeVec4Count;
                    if (tapeCursor + itemVec4s > effect::FUSION_EPOCH_MAX_VEC4) return false;
                    fxTapeOff = tapeCursor;
                    if (itemVec4s > 0u)
                    {
                        std::memcpy(unifiedTape.data() + (tapeCursor * 4u),
                                    workPlan.paramTape.data() + (ie.tapeVec4Begin * 4u),
                                    static_cast<usize>(itemVec4s) * 16u);
                        tapeCursor += itemVec4s;
                    }
                }

                u32 texTier = 4u;
                u32 texSlice = 0u;
                float uvScaleX = 1.0f, uvScaleY = 1.0f, halfTexel = 0.0f;
                if (m.renderMode != QUAD_MODE_COLOR && cTexId != 0u)
                {
                    const Render::TexArrayRef *ta = lookup_texture_array(cTexId);
                    if (ta != nullptr && ta->tier >= 5u) return false; // Planar Y+UV decoded via RGBA8 / kBatchFS
                    if (!needsDynSampler2D && ta != nullptr && ta->is_array_slice())
                    {
                        texTier   = ta->tier;
                        texSlice  = ta->slice;
                        uvScaleX  = ta->uvScaleX;
                        uvScaleY  = ta->uvScaleY;
                        halfTexel = 0.5f / static_cast<float>(Render::kTexArrayTierDim[ta->tier]);
                    }
                    else
                    {
                        i32 foundDyn = -1;
                        for (u32 di = 0u; di < dynTexCount; ++di)
                        {
                            if (dynTexIds[di] == cTexId) { foundDyn = static_cast<i32>(di); break; }
                        }
                        if (foundDyn < 0)
                        {
                            if (dynTexCount >= 4u) return false;
                            foundDyn = static_cast<i32>(dynTexCount);
                            dynTexIds[dynTexCount++] = cTexId;
                        }
                        texTier  = 4u;
                        texSlice = static_cast<u32>(foundDyn);
                    }
                }

                effect::PullLayerDesc &L = pullLayers[pullCount++];
                const float padPx = sp ? (static_cast<float>(sp->padPx) * currentUnitScale_) : 0.0f;
                if constexpr (IsGroupPull)
                {
                    L.set_2d_rect(r4.x - dstOriginX, r4.y - dstOriginY, r4.z, r4.w,
                                  xf.x - dstOriginX, xf.y - dstOriginY, xf.z, padPx);
                }
                else
                {
                    L.set_2d_rect(r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, xf.z, padPx);
                }
                L.set_tex_scale(uvScaleX, uvScaleY, halfTexel);
                L.set_color(c4.x, c4.y, c4.z, c4.w);
                const u32 lFlags = (fxChainId > 0u && (padPx > 0.0f || hasItemUvStage)) ? 1u : 0u;
                L.set_meta(texSlice, texTier, lBlend, m.renderMode, fxChainId, fxTapeOff, lFlags);
            }

            if constexpr (IsGroupPull)
            {
                if (pullCount == 0u) return true;
            }
            if (itemChainCount > 0u) pullPlanBank = curBank;
            if (blendSplitIdx == 0xFFFFFFFFu) blendSplitIdx = pullCount;

            const GLuint texArrHandles[4] = {
                static_cast<GLuint>(get_tex_array_handle(0u)),
                static_cast<GLuint>(get_tex_array_handle(1u)),
                static_cast<GLuint>(get_tex_array_handle(2u)),
                static_cast<GLuint>(get_tex_array_handle(3u))
            };

            if constexpr (IsGroupPull)
            {
                const auto &gd = scopes.desc[groupId];
                const auto &ge = scopes.eval[groupId];
                const bool hasClip = (gd.isoFlags & timeline::GRP_ISO_HAS_CLIP) != 0u;
                const float gSMin  = min(scaleX, scaleY);
                const float clipX0 = gd.localX * scaleX;
                const float clipY0 = gd.localY * scaleY;
                const float clipX1 = (gd.localX + gd.localW) * scaleX;
                const float clipY1 = (gd.localY + gd.localH) * scaleY;
                const effect::PullGroupClip grpClip{{
                    Vec4f{ clipX0 - dstOriginX, clipY0 - dstOriginY, clipX1 - dstOriginX, clipY1 - dstOriginY },
                    Vec4f{ ge.worldOpacity, gd.borderRadiusPx * gSMin,
                           hasClip ? static_cast<float>(static_cast<u8>(gd.clipShape)) : 0.0f, 0.0f }
                }};

                gpuState_.bind_framebuffer(dstFbo, dstW, dstH);
                gpuState_.set_depth_test<false>();
                gpuState_.set_blend<true>();
                const usize bIdx = min<usize>(static_cast<usize>(gd.blendMode), static_cast<usize>(Blend::Nb) - 1u);
                const BlendFactors &bf = kBlendFactors[bIdx];
                gpuState_.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);

                const bool useTightScissor = hasClip || !hasGroupUvFx;
                if (useTightScissor)
                {
                    const float sx0 = (hasClip ? clipX0 : ge.worldAabb.x0) - dstOriginX;
                    const float sy0 = (hasClip ? clipY0 : ge.worldAabb.y0) - dstOriginY;
                    const float sx1 = (hasClip ? clipX1 : ge.worldAabb.x1) - dstOriginX;
                    const float sy1 = (hasClip ? clipY1 : ge.worldAabb.y1) - dstOriginY;
                    const i32 ix0 = clamp<i32>(static_cast<i32>(std::floor(sx0)) - 1, 0, static_cast<i32>(dstW));
                    const i32 iy0 = clamp<i32>(static_cast<i32>(std::floor(sy0)) - 1, 0, static_cast<i32>(dstH));
                    const i32 ix1 = clamp<i32>(static_cast<i32>(std::ceil(sx1)) + 1,  0, static_cast<i32>(dstW));
                    const i32 iy1 = clamp<i32>(static_cast<i32>(std::ceil(sy1)) + 1,  0, static_cast<i32>(dstH));
                    if (ix1 <= ix0 || iy1 <= iy0) return true;
                    gpuState_.set_scissor<true>();
                    if (!hasClip) {
                        i32 qx = 0, qy = 0, qw = 0, qh = 0;
                        render::Pacer::quantize_scissor(ix0, static_cast<i32>(dstH) - iy1, ix1 - ix0, iy1 - iy0,
                                                        static_cast<i32>(dstW), static_cast<i32>(dstH), qx, qy, qw, qh);
                        glScissor(qx, qy, qw, qh);
                    } else {
                        glScissor(ix0, static_cast<i32>(dstH) - iy1, ix1 - ix0, iy1 - iy0);
                    }
                }
                else
                {
                    gpuState_.set_scissor<false>();
                }

                gpuState_.bind_vao(get_quad_vao());
                const bool ok = fuseGpu_.run_pull_direct(gpuState_, 
                    stagePlanPtr, stageEpochPtr,
                    Span<const effect::PullItemFxDesc>(itemChains.data(), itemChainCount),
                    Span<const float>(unifiedTape.data(), tapeCursor * 4u),
                    Span<const effect::PullLayerDesc>(pullLayers.data(), pullCount),
                    blendSplitIdx, texArrHandles, dynTexIds.data(),
                    dstW, dstH, 0.0f, 0.0f, 0.0f, 0.0f, &grpClip);
                if (ok)
                {
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    telem.unifiedPullCount++;
                    if (stagePlanPtr) telem.stageFxFusedCount++;
                }
                if (useTightScissor) gpuState_.set_scissor<false>();
                if (bIdx != static_cast<usize>(Blend::Normal))
                {
                    const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                    gpuState_.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
                }
                return ok;
            }
            else
            {
                gpuState_.bind_framebuffer(dstFbo, dstW, dstH);
                gpuState_.set_scissor<false>();
                gpuState_.set_blend<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.bind_vao(get_quad_vao());
                u8 pullTier = activeJitTier_;
                const bool ok = fuseGpu_.run_pull_direct(gpuState_, 
                    stagePlanPtr, stageEpochPtr,
                    Span<const effect::PullItemFxDesc>(itemChains.data(), itemChainCount),
                    Span<const float>(unifiedTape.data(), tapeCursor * 4u),
                    Span<const effect::PullLayerDesc>(pullLayers.data(), pullCount),
                    blendSplitIdx, texArrHandles, dynTexIds.data(),
                    dstW, dstH, clearR, clearG, clearB, clearA, nullptr,
                    (activeRegimeSig_ != 0ULL) ? &pullTier : nullptr);
                if (ok)
                {
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    telem.unifiedPullCount++;
                    lastFrameHadInvariantTape_ = fuseGpu_.last_pull_has_invariant_spec();
                    if (activeRegimeSig_ != 0ULL && pullTier != activeJitTier_)
                    {
                        if (auto* jitEntry = frameJit_.find_entry(activeRegimeSig_))
                        {
                            jitEntry->tier2State = pullTier;
                        }
                        activeJitTier_ = pullTier;
                    }
                    if (stagePlanPtr)
                    {
                        telem.stageFxFusedCount++;
                        telem.cpuFoldedFxCount += stagePlanPtr->totalCpuFolded;
                    }
                }
                return ok;
            }
#else
            (void)qp; (void)commandCount; (void)firstLayerIdx; (void)stagePlanPtr; (void)stageEpochPtr;
            (void)dstFbo; (void)dstW; (void)dstH; (void)clearR; (void)clearG; (void)clearB; (void)clearA;
            (void)groupId; (void)dstOriginX; (void)dstOriginY; (void)scaleX; (void)scaleY;
            (void)hasGroupUvFx; (void)whiteTex; (void)telem;
            return false;
#endif
        }

        bool execute_pull_group(
            u16 groupId,
            const QuadPlanes &qp,
            u32 commandCount,
            GLuint dstFbo,
            u32 dstW,
            u32 dstH,
            float dstOriginX,
            float dstOriginY,
            float scaleX,
            float scaleY,
            GLuint whiteTex,
            Telemetry &telem
        ) noexcept
        {
#if defined(__EMSCRIPTEN__)
            auto &activePos = scene_pos();
            const auto &scopes = activePos.scopes();
            assert(groupId < scopes.groupCount);
            const auto &gd = scopes.desc[groupId];
            if (!scopes.eval[groupId].visible) return true;

            auto &ps = pull_scratch();
            auto &grpPullPlans = ps.grpPullPlans;
            auto &grpPullBank = ps.grpPullBank;
            const effect::Plan *stagePlanPtr = nullptr;
            const effect::Epoch *stageEpochPtr = nullptr;
            bool hasGroupUvFx = false;
            if ((gd.isoFlags & timeline::GRP_ISO_HAS_FX) != 0u && gd.ownerSlot != INVALID_U16)
            {
                const Spec &sp = activePos.specs().at<false>(gd.ownerSlot);
                if (sp.gpuFxCount > 0u)
                {
                    effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
                    const u32 callCnt = effect::collect_item_fx_calls(
                        activePos.specs(), sp, gd.ownerSlot, currentFrameTimeSec_, currentFrameBass_, 1.0f, calls);
                    if (callCnt > 0u)
                    {
                        const u32 nxt = grpPullBank ^ 1u;
                        grpPullPlans[nxt].compile_or_patch(
                            grpPullPlans[grpPullBank], calls, callCnt, dstW, dstH,
                            effect_algebra::TileSum::full_active(), &activePos.fx_arena());
                        grpPullBank = nxt;
                        const effect::Plan &gp = grpPullPlans[nxt];
                        if (gp.epochCount > 0u)
                        {
                            assert(gp.canDirectPull != 0u && gp.epochCount == 1u &&
                                   gp.epochs[0].isGeomBarrier == 0u && !gp.epochs[0].has_sample_stage());
                            stagePlanPtr  = &gp;
                            stageEpochPtr = &gp.epochs[0];
                            hasGroupUvFx  = stageEpochPtr->has_uv_stage();
                        }
                    }
                }
            }
            return execute_pull_pass<true>(
                qp, commandCount, 0u, stagePlanPtr, stageEpochPtr,
                dstFbo, dstW, dstH, 0.0f, 0.0f, 0.0f, 0.0f,
                groupId, dstOriginX, dstOriginY, scaleX, scaleY, hasGroupUvFx, whiteTex, telem);
#else
            (void)groupId; (void)qp; (void)commandCount; (void)dstFbo; (void)dstW; (void)dstH;
            (void)dstOriginX; (void)dstOriginY; (void)scaleX; (void)scaleY; (void)whiteTex; (void)telem;
            return false;
#endif
        }
#endif // defined(STOCKCUT_HAS_GLES3)
    bool init(const char *canvasSelector) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (initialized_)
            return true;
        if (!gpuState_.init_hardware_context(canvasSelector))
        {
            return false;
        }
#if defined(__EMSCRIPTEN__)
        emscripten_webgl_enable_extension(emscripten_webgl_get_current_context(), "EXT_color_buffer_float");
#endif
        instancedProgram_ = effect::link_effect_program(render::kInstancedQuadVS, kBatchFS);
        instancedOpaqueProgram_ = effect::link_effect_program(render::kInstancedQuadVS, kBatchOpaqueFS);
        copyProgram_ = effect::link_effect_program(effect::kQuadVS, kCopyFS);
        blurProgram_ = effect::link_effect_program(effect::kQuadVS, kBlurFS);
        bloomExtractProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomExtractFS);
        bloomExtractColorProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomExtractColorFS);
        bloomDownProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomDownFS);
        bloomUpInPlaceProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomUpInPlaceFS);
        bloomCompositeProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomCompositeFS);
        bloomCompositeNoAaProgram_ = effect::link_effect_program(effect::kQuadVS, kBloomCompositeNoAaFS);
        groupCompProgram_ = effect::link_effect_program(kGroupCompVS, kGroupCompFS);
        if (!instancedProgram_ || !instancedOpaqueProgram_ || !copyProgram_ || !blurProgram_ ||
            !bloomExtractProgram_ || !bloomExtractColorProgram_ ||
            !bloomDownProgram_ || !bloomUpInPlaceProgram_ || !bloomCompositeProgram_ || !bloomCompositeNoAaProgram_ ||
            !groupCompProgram_)
        {
            return false;
        }
        fuseGpu_.init(gpuState_);
        gpuTimer_.init();
        vsyncPacer_.reset();
        frameJit_.reset();
        locInstancedVp_ = glGetUniformLocation(instancedProgram_, "u_vp");
        locInstancedInvMaxZ_ = glGetUniformLocation(instancedProgram_, "u_invMaxZ");
        locOpaqueVp_ = glGetUniformLocation(instancedOpaqueProgram_, "u_vp");
        locOpaqueInvMaxZ_ = glGetUniformLocation(instancedOpaqueProgram_, "u_invMaxZ");
        locCopyTex_ = glGetUniformLocation(copyProgram_, "u_tex");
        locBlurTex_ = glGetUniformLocation(blurProgram_, "u_tex");
        locBlurTexel_ = glGetUniformLocation(blurProgram_, "u_texel");
        locBlurDir_ = glGetUniformLocation(blurProgram_, "u_direction");
        locBlurTapCount_ = glGetUniformLocation(blurProgram_, "u_tapCount");
        locBlurWeights_ = glGetUniformLocation(blurProgram_, "u_weights[0]");
        locBlurOffsets_ = glGetUniformLocation(blurProgram_, "u_offsets[0]");
        locBloomExtTex_ = glGetUniformLocation(bloomExtractProgram_, "u_tex");
        locBloomExtTexel_ = glGetUniformLocation(bloomExtractProgram_, "u_texel");
        locBloomExtKnee_ = glGetUniformLocation(bloomExtractProgram_, "u_knee");
        locBloomExtHdrEnc_ = glGetUniformLocation(bloomExtractProgram_, "u_hdrEnc");
        locBloomExtColTex_ = glGetUniformLocation(bloomExtractColorProgram_, "u_tex");
        locBloomExtColTexel_ = glGetUniformLocation(bloomExtractColorProgram_, "u_texel");
        locBloomExtColTol_ = glGetUniformLocation(bloomExtractColorProgram_, "u_tol");
        locBloomExtColTarget_ = glGetUniformLocation(bloomExtractColorProgram_, "u_targetColor");
        locBloomExtColTargetNorm_ = glGetUniformLocation(bloomExtractColorProgram_, "u_targetNorm");
        locBloomExtColHdrEnc_ = glGetUniformLocation(bloomExtractColorProgram_, "u_hdrEnc");
        locBloomDownTex_ = glGetUniformLocation(bloomDownProgram_, "u_tex");
        locBloomDownTexel_ = glGetUniformLocation(bloomDownProgram_, "u_texel");
        locBloomUpInPlaceTex_ = glGetUniformLocation(bloomUpInPlaceProgram_, "u_tex");
        locBloomUpInPlaceTexel_ = glGetUniformLocation(bloomUpInPlaceProgram_, "u_texel");
        locBloomUpInPlaceWLow_ = glGetUniformLocation(bloomUpInPlaceProgram_, "u_wLow");
        locBloomCompTex_ = glGetUniformLocation(bloomCompositeProgram_, "u_tex");
        locBloomCompBase_ = glGetUniformLocation(bloomCompositeProgram_, "u_base");
        locBloomCompTexel_ = glGetUniformLocation(bloomCompositeProgram_, "u_texel");
        locBloomCompGlowTexel_ = glGetUniformLocation(bloomCompositeProgram_, "u_glowTexel");
        locBloomCompIntensity_ = glGetUniformLocation(bloomCompositeProgram_, "u_intensity");
        locBloomCompFactor_ = glGetUniformLocation(bloomCompositeProgram_, "u_factor");
        locBloomCompAa_ = glGetUniformLocation(bloomCompositeProgram_, "u_aa");
        locBloomCompEnv_ = glGetUniformLocation(bloomCompositeProgram_, "u_env");
        locBloomCompNoAaTex_ = glGetUniformLocation(bloomCompositeNoAaProgram_, "u_tex");
        locBloomCompNoAaBase_ = glGetUniformLocation(bloomCompositeNoAaProgram_, "u_base");
        locBloomCompNoAaGlowTexel_ = glGetUniformLocation(bloomCompositeNoAaProgram_, "u_glowTexel");
        locBloomCompNoAaScale_ = glGetUniformLocation(bloomCompositeNoAaProgram_, "u_bloomScale");
        locBloomCompNoAaEnv_ = glGetUniformLocation(bloomCompositeNoAaProgram_, "u_env");
        locGrpSrcRect_   = glGetUniformLocation(groupCompProgram_, "u_srcRect");
        locGrpAff0_      = glGetUniformLocation(groupCompProgram_, "u_affine0");
        locGrpAff1_      = glGetUniformLocation(groupCompProgram_, "u_affine1");
        locGrpDstOrigin_ = glGetUniformLocation(groupCompProgram_, "u_dstOrigin");
        locGrpClipRect_  = glGetUniformLocation(groupCompProgram_, "u_grpClipRect");
        locGrpMod_       = glGetUniformLocation(groupCompProgram_, "u_grpMod");
        locGrpTex_       = glGetUniformLocation(groupCompProgram_, "u_tex");
        glUseProgram(groupCompProgram_);
        if (locGrpTex_ >= 0) glUniform1i(locGrpTex_, 0);

        // Khởi tạo cố định sampler uniforms cho toàn bộ program shader 1 lần duy nhất (0..3=texArr, 4..7=dynTex):
        {
            static constexpr const char *kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
            static constexpr const char *kDynNames[4] = { "u_dynTex0", "u_dynTex1", "u_dynTex2", "u_dynTex3" };
            const auto bindBatchSamplers = [&](GLuint prog) noexcept {
                glUseProgram(prog);
                for (u32 i = 0u; i < 4u; ++i)
                {
                    const GLint lArr = glGetUniformLocation(prog, kArrNames[i]);
                    if (lArr >= 0) glUniform1i(lArr, static_cast<GLint>(i));
                    const GLint lDyn = glGetUniformLocation(prog, kDynNames[i]);
                    if (lDyn >= 0) glUniform1i(lDyn, static_cast<GLint>(4u + i));
                }
            };
            bindBatchSamplers(instancedProgram_);
            bindBatchSamplers(instancedOpaqueProgram_);
        }
        glUseProgram(copyProgram_);
        if (locCopyTex_ >= 0) glUniform1i(locCopyTex_, 0);

        glUseProgram(blurProgram_);
        if (locBlurTex_ >= 0) glUniform1i(locBlurTex_, 0);

        glUseProgram(bloomExtractProgram_);
        if (locBloomExtTex_ >= 0) glUniform1i(locBloomExtTex_, 0);

        glUseProgram(bloomExtractColorProgram_);
        if (locBloomExtColTex_ >= 0) glUniform1i(locBloomExtColTex_, 0);

        glUseProgram(bloomDownProgram_);
        if (locBloomDownTex_ >= 0) glUniform1i(locBloomDownTex_, 0);

        glUseProgram(bloomUpInPlaceProgram_);
        if (locBloomUpInPlaceTex_ >= 0) glUniform1i(locBloomUpInPlaceTex_, 0);

        glUseProgram(bloomCompositeProgram_);
        if (locBloomCompTex_ >= 0) glUniform1i(locBloomCompTex_, 0);
        if (locBloomCompBase_ >= 0) glUniform1i(locBloomCompBase_, 1);

        glUseProgram(bloomCompositeNoAaProgram_);
        if (locBloomCompNoAaTex_ >= 0) glUniform1i(locBloomCompNoAaTex_, 0);
        if (locBloomCompNoAaBase_ >= 0) glUniform1i(locBloomCompNoAaBase_, 1);

        gpuState_.reset();
        glDepthFunc(GL_LESS);
        glClearDepthf(1.0f);

        (void)glyph_cache_buf();

        // TRỤ CỘT 4: KHỞI TẠO HARDWARE INSTANCED QUAD RENDERING BATCH (32B Half-Cacheline + Vertex Pulling)
        instanced_batch().init();

        // Empty VAO for Vertexless Oversized Fullscreen Triangle (0 VBO fetch, 0 diagonal overdraw!)
        glGenVertexArrays(1, &quadVao_);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        // 4. 1x1 White fallback texture + 1x1x1 Dummy GL_TEXTURE_2D_ARRAY sentinel (0-if TextureArray bank!)
        static constexpr MultiArray<u8, 4> kWhitePixel = {{255u, 255u, 255u, 255u}};
        glGenTextures(1, &whiteTex_);
        gpuState_.bind_texture<0>(whiteTex_);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, kWhitePixel.data());
        {
            GLuint dummyArr = 0u;
            glGenTextures(1, &dummyArr);
            gpuState_.bind_texture_array_dynamic(0u, dummyArr);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 1, 1, 1);
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, kWhitePixel.data());
            for (u32 ti = 0u; ti < kTexArrayTierCount; ++ti)
            {
                if (texArrayTiers_[ti][0] == 0u) texArrayTiers_[ti][0] = dummyArr;
                texArrayTierFmt_[ti] = 0u;
                texArrayTierCompressed_[ti] = 0u;
                texArrayTierMips_[ti] = 0u;
            }
        }
        // 5. Native FreeType/HarfBuzz R8 Glyph Atlas Texture (4-byte aligned, 2048px wide)
        glGenTextures(1, &glyphAtlasTex_);
        gpuState_.bind_texture<0>(glyphAtlasTex_);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glPixelStorei(GL_UNPACK_FLIP_Y_WEBGL_ENUM, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_R8,
            static_cast<GLsizei>(NATIVE_GLYPH_ATLAS_SIZE),
            static_cast<GLsizei>(NATIVE_GLYPH_ATLAS_SIZE),
            0, GL_RED, GL_UNSIGNED_BYTE,
            text_font_get_atlas());
        gpuState_.invalidate_texture<0>();
        text_font_reset_atlas_dirty_rect();
        initialized_ = true;
        return true;
#else
        (void)canvasSelector;
        return false;
#endif
    }
    void begin_frame(i32 width, i32 height, float r, float g, float b, float a) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_)
            return;
        glViewport(0, 0, width, height);
        glClearColor(r, g, b, a);
        glClear(GL_COLOR_BUFFER_BIT);
#else
        (void)width;
        (void)height;
        (void)r;
        (void)g;
        (void)b;
        (void)a;
#endif
    }
    void sync_glyph_atlas() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || !glyphAtlasTex_)
        {
            return;
        }
        const u32 *dirty = text_font_get_atlas_dirty_rect();
        if (!dirty || dirty[0] == INVALID_U32)
        {
            return;
        }
        const u32 x0 = dirty[0];
        const u32 y0 = dirty[1];
        const u32 x1 = dirty[2];
        const u32 y1 = dirty[3];
        if (x1 <= x0 || y1 <= y0 || x1 > NATIVE_GLYPH_ATLAS_SIZE || y1 > NATIVE_GLYPH_ATLAS_SIZE)
        {
            text_font_reset_atlas_dirty_rect();
            return;
        }
        // 4-byte aligned direct strided WebGL2 upload (GL_UNPACK_ROW_LENGTH = 2048):
        // Eliminates row-copy CPU scratch, eliminates 4MB PBO orphan, eliminates ANGLE High driver CPU-copy stall!
        const u32 ax0 = x0 & ~3u;
        const u32 ax1 = min(NATIVE_GLYPH_ATLAS_SIZE, (x1 + 3u) & ~3u);
        const u32 aw = ax1 - ax0;
        const u32 ah = y1 - y0;
        const u8 *atlas = text_font_get_atlas();
        gpuState_.bind_texture<0>(glyphAtlasTex_);
        gpuState_.set_unpack_state(false, false, 4, static_cast<i32>(NATIVE_GLYPH_ATLAS_SIZE));
        glPixelStorei(GL_UNPACK_SKIP_PIXELS, static_cast<GLint>(ax0));
        glPixelStorei(GL_UNPACK_SKIP_ROWS, static_cast<GLint>(y0));
        glTexSubImage2D(
            GL_TEXTURE_2D, 0,
            static_cast<GLint>(ax0), static_cast<GLint>(y0),
            static_cast<GLsizei>(aw), static_cast<GLsizei>(ah),
            GL_RED, GL_UNSIGNED_BYTE,
            atlas);
        gpuState_.set_unpack_state(false, false, 4, 0);
        glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
        glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
        text_font_reset_atlas_dirty_rect();
#endif
    }
    void prepare_texture_upload(u32 texId, bool flipY, bool premulAlpha) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_) return;
        gpuState_.bind_texture<0>(static_cast<GLuint>(texId));
        gpuState_.set_unpack_state(flipY, premulAlpha, 4, 0);
#else
        (void)texId; (void)flipY; (void)premulAlpha;
#endif
    }
    void notify_slot_media_updated(u32 slot) noexcept
    {
        Telemetry &telem = scene_telem();
        telem.mediaVer++;
        lastParamKey_ = 0;
        lastL0RegimeToken_ = 0ULL;
        lastL0VisualExactKey_ = 0ULL;
        dirty256_.invalidate_seed();
        gpuSurfaceTT_.invalidate_entries();
        regimeAtlasTT_.invalidate_entries();
        std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
        regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
        reprojPrevRegimeSig_ = 0ULL;
#endif
        if (itemSpecPlanTT_) itemSpecPlanTT_->invalidate_entries();
        if (pos_ && slot < pos_->capacity_slots())
        {
            pos_->mark_slot_intrinsic_visual(slot);
        }
    }
    u32 on_vsync_begin(double vsyncTs, u32 isInteractive) noexcept
    {
        gpuTimer_.poll_completed(vsyncTs, [&](Key sig, u8 armId, u8 /*tier*/, float gpuMs, float cpuMs) noexcept {
            if (sig != 0ULL) {
                frameJit_.record_sample(sig, armId, gpuMs, cpuMs, vsyncPacer_.vsyncPeriodMs, lastFrameHadInvariantTape_);
#if defined(STOCKCUT_ARCH_MOBILE)
                frameJit_.update_lmr_policy(sig, vsyncPacer_.vsyncPeriodMs, lastMaxPoseVel_);
#endif
            }
            vsyncPacer_.on_frame_cost_observed(gpuMs, cpuMs);
        });
#if defined(__EMSCRIPTEN__)
        if (initialized_) fuseGpu_.poll_async_compiles(gpuState_);
#endif
        vsyncPacer_.on_vsync_begin(vsyncTs);
        vsyncPacer_.update_target_in_flight(frameJit_.lastPredGpuMs, isInteractive != 0u);
        const bool canPresent = vsyncPacer_.should_present_this_vsync(gpuTimer_.inFlightCount);
        (void)vsyncPacer_.compute_late_latch_ms(
            frameJit_.lastPredCpuMs,
            frameJit_.lastPredGpuMs,
            frameJit_.lastPredSafetyMs,
            isInteractive != 0u
        );
        sync_jit_telemetry(scene_telem());
        return canPresent ? 1u : 0u;
    }
    float get_late_latch_ms() const noexcept
    {
        return vsyncPacer_.lastLateLatchMs;
    }
    float get_vsync_period_ms() const noexcept
    {
        return (vsyncPacer_.governedCadenceMs > 2.5f) ? vsyncPacer_.governedCadenceMs : vsyncPacer_.vsyncPeriodMs;
    }
    u32 step_jit_lookahead(double nowMs, double horizonMs) noexcept
    {
#if defined(__EMSCRIPTEN__)
        if (!initialized_ || !rt_) return 0u;
        const u32 n = fuseGpu_.step_lookahead_precompile(gpuState_, scene_rt().regime_rcu().read(), nowMs, horizonMs, 1u);
        frameJit_.lookaheadCompiled += n;
        return n;
#else
        (void)nowMs; (void)horizonMs;
        return 0u;
#endif
    }
    u32 read_scene_rgba(u8* dstRgba, u32 width, u32 height) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || !dstRgba || !sceneFbo_ || width == 0u || height == 0u ||
            width != sceneW_ || height != sceneH_)
        {
            return 0u;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, sceneFbo_);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height),
                     GL_RGBA, GL_UNSIGNED_BYTE, dstRgba);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        gpuState_.invalidate_fbo();
        return 1u;
#else
        (void)dstRgba; (void)width; (void)height;
        return 0u;
#endif
    }

    void execute_bloom_pyramid(
        const timeline::runtime::BloomOp &bop,
        bool useColor,
        u32 levelCount,
        GLuint baseTex,
        u32 bw,
        u32 bh,
        GLuint dstFbo,
        u32 passW,
        u32 passH) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        MultiArray<u32, timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS> mipW;
        MultiArray<u32, timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS> mipH;
        mipW[0] = max<u32>(1u, passW >> 1u);
        mipH[0] = max<u32>(1u, passH >> 1u);
        for (u32 lvl = 1u; lvl < levelCount; ++lvl)
        {
            mipW[lvl] = max<u32>(1u, mipW[lvl - 1u] >> 1u);
            mipH[lvl] = max<u32>(1u, mipH[lvl - 1u] >> 1u);
        }
        gpuState_.set_scissor<false>();
        gpuState_.set_blend<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.bind_vao(quadVao_);

        (void)bind_bloom_mip_target(0u, mipW[0], mipH[0]);
        const float hdrEnc = bloomHdrFloatOk_ ? 1.0f : 0.25f;
        const float hdrDec = bloomHdrFloatOk_ ? 1.0f : 4.0f;
        const float invBw = 1.0f / static_cast<float>(max<u32>(1u, bw));
        const float invBh = 1.0f / static_cast<float>(max<u32>(1u, bh));
        if (useColor)
        {
            gpuState_.use_program(bloomExtractColorProgram_);
            gpuState_.bind_texture<0>(baseTex);
            glUniform2f(locBloomExtColTexel_, invBw, invBh);
            const float tol = max(0.05f, bop[2].z);
            glUniform3f(locBloomExtColTol_, tol, tol * 0.15f, 1.0f - tol * 0.7f);
            glUniform3f(locBloomExtColTarget_, bop[3].x, bop[3].y, bop[3].z);
            const float nr = bop[3].x + 1e-4f, ng = bop[3].y + 1e-4f, nb = bop[3].z + 1e-4f;
            const float invLen = 1.0f / std::sqrt(nr * nr + ng * ng + nb * nb);
            glUniform3f(locBloomExtColTargetNorm_, nr * invLen, ng * invLen, nb * invLen);
            if (locBloomExtColHdrEnc_ >= 0) glUniform1f(locBloomExtColHdrEnc_, hdrEnc);
        }
        else
        {
            gpuState_.use_program(bloomExtractProgram_);
            gpuState_.bind_texture<0>(baseTex);
            glUniform2f(locBloomExtTexel_, invBw, invBh);
            const float thr = bop[2].y;
            const float knee = max(0.05f, thr * 0.5f);
            glUniform4f(locBloomExtKnee_, thr, thr - knee, 2.0f * knee, 1.0f / (4.0f * knee + 1e-4f));
            if (locBloomExtHdrEnc_ >= 0) glUniform1f(locBloomExtHdrEnc_, hdrEnc);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);

        if (levelCount > 1u)
        {
            gpuState_.use_program(bloomDownProgram_);
            for (u32 lvl = 1u; lvl < levelCount; ++lvl)
            {
                (void)bind_bloom_mip_target(lvl, mipW[lvl], mipH[lvl]);
                gpuState_.bind_texture<0>(bloomMipTargets_[lvl - 1u].tex);
                glUniform2f(locBloomDownTexel_, 1.0f / static_cast<float>(mipW[lvl - 1u]), 1.0f / static_cast<float>(mipH[lvl - 1u]));
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }

            gpuState_.set_blend<true>();
            gpuState_.set_blend_func_separate(GL_ONE, GL_CONSTANT_COLOR, GL_ONE, GL_ZERO);
            gpuState_.use_program(bloomUpInPlaceProgram_);
            for (u32 lvl = levelCount - 1u; lvl > 0u; --lvl)
            {
                const PassRenderTarget &srcRt = bloomMipTargets_[lvl];
                const PassRenderTarget &dstRt = bloomMipTargets_[lvl - 1u];
                const float wLow = (lvl == levelCount - 1u) ? timeline::runtime::bloom_weight(bop, levelCount - 1u) : 1.0f;
                const float wHi  = timeline::runtime::bloom_weight(bop, lvl - 1u);
                gpuState_.bind_framebuffer(dstRt.fbo, dstRt.width, dstRt.height);
                glBlendColor(wHi, wHi, wHi, 1.0f);
                gpuState_.bind_texture<0>(srcRt.tex);
                glUniform2f(locBloomUpInPlaceTexel_, 1.0f / static_cast<float>(srcRt.width), 1.0f / static_cast<float>(srcRt.height));
                glUniform1f(locBloomUpInPlaceWLow_, wLow);
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }
            gpuState_.set_blend<false>();
        }

        const PassRenderTarget &glowRt = bloomMipTargets_[0];
        gpuState_.bind_framebuffer(dstFbo, passW, passH);
        gpuState_.bind_texture<0>(glowRt.tex);
        gpuState_.bind_texture<1>(baseTex);
        if (bop[2].w * bop[3].w <= 0.001f)
        {
            gpuState_.use_program(bloomCompositeNoAaProgram_);
            glUniform2f(locBloomCompNoAaGlowTexel_, 1.0f / static_cast<float>(glowRt.width), 1.0f / static_cast<float>(glowRt.height));
            glUniform1f(locBloomCompNoAaScale_, bop[1].w * bop[2].x * 2.1f * hdrDec);
            glUniform1f(locBloomCompNoAaEnv_, bop[3].w);
        }
        else
        {
            gpuState_.use_program(bloomCompositeProgram_);
            glUniform2f(locBloomCompTexel_, invBw, invBh);
            glUniform2f(locBloomCompGlowTexel_, 1.0f / static_cast<float>(glowRt.width), 1.0f / static_cast<float>(glowRt.height));
            glUniform1f(locBloomCompIntensity_, bop[1].w);
            glUniform1f(locBloomCompFactor_, bop[2].x * hdrDec);
            glUniform1f(locBloomCompAa_, bop[2].w);
            glUniform1f(locBloomCompEnv_, bop[3].w);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
        gpuState_.bind_texture<1>(0);
        gpuState_.bind_texture<0>(0);
#else
        (void)bop; (void)useColor; (void)levelCount; (void)baseTex; (void)bw; (void)bh; (void)dstFbo; (void)passW; (void)passH;
#endif
    }
    u32 alloc_texture() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_)
            return 0;
        GLuint tex = 0;
        glGenTextures(1, &tex);
        if (!tex)
            return 0;
        gpuState_.bind_texture<0>(tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return tex;
#else
        return 0;
#endif
    }
    void bind_texture(u32 texId) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_)
            return;
        gpuState_.bind_texture<0>(static_cast<GLuint>(texId));
#else
        (void)texId;
#endif
    }
    void free_texture(u32 texId) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || !texId)
            return;
        set_texture_opaque(texId, false);
        // P1-6: Clear planar Y+UV pair & remove from texArrayTable_ via backward-shift deletion so recycled GL IDs never alias stale metadata!
        for (u32 i = 0u; i < kMaxPlanarVideos; ++i)
        {
            const u64 p = planarUvPairs_[i];
            if (p != 0ULL && (static_cast<u32>(p) == texId || static_cast<u32>(p >> 32u) == texId))
            {
                planarUvPairs_[i] = 0ULL;
            }
        }
        if (texArrayTable_.capacity() > 0u)
        {
            const u32 mask = texArrayTable_.capacity() - 1u;
            u32 idx = hash_resource_id(texId) & mask;
            while (texArrayTable_[idx].texId != 0u)
            {
                if (texArrayTable_[idx].texId == texId)
                {
                    u32 hole = idx;
                    u32 cur  = (idx + 1u) & mask;
                    while (texArrayTable_[cur].texId != 0u)
                    {
                        const u32 home = hash_resource_id(texArrayTable_[cur].texId) & mask;
                        const bool cyclicOk = (cur >= hole)
                            ? (home <= hole || home > cur)
                            : (home <= hole && home > cur);
                        if (cyclicOk)
                        {
                            texArrayTable_[hole] = texArrayTable_[cur];
                            hole = cur;
                        }
                        cur = (cur + 1u) & mask;
                    }
                    texArrayTable_[hole] = TexArrayRef{};
                    if (texArrayCount_ > 0u) --texArrayCount_;
                    break;
                }
                idx = (idx + 1u) & mask;
            }
        }
        GLuint t = static_cast<GLuint>(texId);
        glDeleteTextures(1, &t);
        gpuState_.invalidate_texture<0>();
#else
        (void)texId;
#endif
    }
    bool register_planar_video_textures(u32 yTexId, u32 uvTexId, u32 width, u32 height, u32 yuvMatrixMode = 0u) noexcept
    {
        if (yTexId == 0u || uvTexId == 0u || width == 0u || height == 0u) return false;
        const u16 tier = static_cast<u16>(5u + min<u32>(yuvMatrixMode, 2u)); // 5=BT.709 Lim, 6=BT.709 Full, 7=BT.601 Lim
        if (texArrayTable_.capacity() == 0u || (texArrayCount_ + 1u) * 2u >= texArrayTable_.capacity()) [[unlikely]]
        {
            const u32 curCap = texArrayTable_.capacity();
            rehash_u32_table(texArrayTable_, curCap == 0u ? 64u : (curCap << 1u), [](const Render::TexArrayRef& e) noexcept { return e.texId; });
        }
        const u32 mask = texArrayTable_.capacity() - 1u;
        u32 idx = hash_resource_id(yTexId) & mask;
        for (;;)
        {
            TexArrayRef& e = texArrayTable_[idx];
            if (e.texId == yTexId)
            {
                e = TexArrayRef{ yTexId, tier, 0xFFFFu, static_cast<float>(width), static_cast<float>(height) };
                break;
            }
            if (e.texId == 0u)
            {
                e = TexArrayRef{ yTexId, tier, 0xFFFFu, static_cast<float>(width), static_cast<float>(height) };
                ++texArrayCount_;
                break;
            }
            idx = (idx + 1u) & mask;
        }
        const u64 pair = static_cast<u64>(yTexId) | (static_cast<u64>(uvTexId) << 32u);
        u32 emptySlot = kMaxPlanarVideos;
        for (u32 i = 0u; i < kMaxPlanarVideos; ++i)
        {
            if (static_cast<u32>(planarUvPairs_[i]) == yTexId) { planarUvPairs_[i] = pair; emptySlot = i; break; }
            if (planarUvPairs_[i] == 0ULL && emptySlot == kMaxPlanarVideos) emptySlot = i;
        }
        if (emptySlot < kMaxPlanarVideos) planarUvPairs_[emptySlot] = pair;
        set_texture_opaque(yTexId, true);
        ++mediaEpoch_;
        if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
        return true;
    }
    bool upload_compressed_texture_array_slice(
        u32 texId, u32 glFormat, u32 width, u32 height, u32 mipCount,
        const u8* packedMips, const u32* mipSizes) noexcept
    {
        if (texId == 0u || width == 0u || height == 0u || mipCount == 0u || !packedMips || !mipSizes) return false;
        if (width > arch::kTexArrayMaxDim || height > arch::kTexArrayMaxDim) return false;
        // Hardware capability gate (strictly verified against T=0 WebGL2 extension probe!)
        const bool fmtOk =
            (glFormat == kGlAstc4x4Rgba && (hwCapsMask_ & arch::HW_CAP_ASTC) != 0u) ||
            ((glFormat == kGlEtc2Rgba8 || glFormat == kGlEtc2Rgb8) && (hwCapsMask_ & arch::HW_CAP_ETC2) != 0u) ||
            (glFormat == kGlBptcBc7Rgba && (hwCapsMask_ & arch::HW_CAP_BPTC_BC7) != 0u);
        if (!fmtOk) return false;

        const u32 maxDim = max(width, height);
        const u16 tier = (maxDim <= kTexArrayTierDim[0]) ? 0u
                       : (maxDim <= kTexArrayTierDim[1]) ? 1u
                       : (maxDim <= kTexArrayTierDim[2]) ? 2u : 3u;
        const u32 tierDim = kTexArrayTierDim[tier];
        if (width != tierDim || height != tierDim) return false; // Pre-compressed KTX2/.stk slices match tier dim!
        TexArrayTierState& ts = texArrayTiers_[tier];
        const u16 curCap = ta_slice_cap(ts);
        const u32 clampedMips = min<u32>(mipCount, static_cast<u32>(kTexArrayMipLevels[tier]));
        // P0-1: Gate on real allocated capacity (curCap > 0), NOT dummyArr (ts[0] != 0)!
        if (curCap > 0u)
        {
            if (texArrayTierFmt_[tier] != glFormat) return false;
            if (clampedMips != static_cast<u32>(texArrayTierMips_[tier])) return false;
        }

        if (texArrayTable_.capacity() == 0u || (texArrayCount_ + 1u) * 2u >= texArrayTable_.capacity()) [[unlikely]]
        {
            const u32 curTableCap = texArrayTable_.capacity();
            rehash_u32_table(texArrayTable_, curTableCap == 0u ? 64u : (curTableCap << 1u), [](const Render::TexArrayRef& e) noexcept { return e.texId; });
        }
        const u32 mask = texArrayTable_.capacity() - 1u;
        u32 idx = hash_resource_id(texId) & mask;
        u16 slice = 0u;
        bool isExistingOnTier = false;
        TexArrayRef* slotPtr = nullptr;
        for (;;)
        {
            TexArrayRef& e = texArrayTable_[idx];
            if (e.texId == texId)
            {
                slotPtr = &e;
                if (e.tier == tier && e.is_array_slice())
                {
                    slice = e.slice;
                    isExistingOnTier = true;
                }
                break;
            }
            if (e.texId == 0u)
            {
                slotPtr = &e;
                break;
            }
            idx = (idx + 1u) & mask;
        }
        // Validate capacity BEFORE mutating texArrayTable_ or ta_alloc_slice (0 corrupted out-of-bounds slices!)
        if (!isExistingOnTier)
        {
            const u16 nextSlice = ta_slice_used(ts);
            if (curCap > 0u && nextSlice >= curCap) return false;
            slice = ta_alloc_slice(ts);
            if (slotPtr->texId == 0u) ++texArrayCount_;
        }
        *slotPtr = TexArrayRef{ texId, tier, slice, 1.0f, 1.0f };
        ++mediaEpoch_;
        if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
#if defined(STOCKCUT_HAS_GLES3)
        if (initialized_)
        {
            if (curCap == 0u)
            {
                const u16 initCap = max<u16>(kTexArrayInitSlices[tier], static_cast<u16>(slice + 1u));
                GLuint newTex = 0u;
                glGenTextures(1, &newTex);
                glBindTexture(GL_TEXTURE_2D_ARRAY, newTex);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, (clampedMips > 1u) ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(clampedMips - 1u));
                glTexStorage3D(GL_TEXTURE_2D_ARRAY, static_cast<GLsizei>(clampedMips), static_cast<GLenum>(glFormat),
                               static_cast<GLsizei>(tierDim), static_cast<GLsizei>(tierDim), static_cast<GLsizei>(initCap));
                ts[0] = newTex;
                ta_set_cap(ts, initCap);
                texArrayTierFmt_[tier] = glFormat;
                texArrayTierCompressed_[tier] = 1u;
                texArrayTierMips_[tier] = static_cast<u8>(clampedMips);
            }
            glBindTexture(GL_TEXTURE_2D_ARRAY, ts[0]);
            const u8* ptr = packedMips;
            u32 mw = width, mh = height;
            for (u32 lv = 0u; lv < clampedMips; ++lv)
            {
                const u32 sz = mipSizes[lv];
                glCompressedTexSubImage3D(
                    GL_TEXTURE_2D_ARRAY, static_cast<GLint>(lv), 0, 0, static_cast<GLint>(slice),
                    static_cast<GLsizei>(mw), static_cast<GLsizei>(mh), 1,
                    static_cast<GLenum>(glFormat), static_cast<GLsizei>(sz), ptr);
                ptr += sz;
                mw = max<u32>(1u, mw >> 1u);
                mh = max<u32>(1u, mh >> 1u);
            }
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
            gpuState_.invalidate_texture_array(tier);
        }
#endif
        return true;
    }
    bool register_texture_dims(u32 texId, u32 width, u32 height, bool isDynamic = false) noexcept
    {
        if (texId == 0u || width == 0u || height == 0u)
            return false;
        const bool useDyn2D = isDynamic || (width > arch::kTexArrayMaxDim || height > arch::kTexArrayMaxDim);

        if (texArrayTable_.capacity() == 0u || (texArrayCount_ + 1u) * 2u >= texArrayTable_.capacity()) [[unlikely]]
        {
            const u32 curCap = texArrayTable_.capacity();
            rehash_u32_table(texArrayTable_, curCap == 0u ? 64u : (curCap << 1u), [](const Render::TexArrayRef& e) noexcept { return e.texId; });
        }
        const u32 mask = texArrayTable_.capacity() - 1u;
        u32 idx = hash_resource_id(texId) & mask;

        if (useDyn2D)
        {
            for (;;)
            {
                TexArrayRef& e = texArrayTable_[idx];
                if (e.texId == texId)
                {
                    e = TexArrayRef{ texId, 4u, 0xFFFFu, static_cast<float>(width), static_cast<float>(height) };
                    break;
                }
                if (e.texId == 0u)
                {
                    e = TexArrayRef{ texId, 4u, 0xFFFFu, static_cast<float>(width), static_cast<float>(height) };
                    ++texArrayCount_;
                    break;
                }
                idx = (idx + 1u) & mask;
            }
            ++mediaEpoch_;
            if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
            return true;
        }

        const u32 maxDim = max(width, height);
        const u16 tier = (maxDim <= kTexArrayTierDim[0]) ? 0u
                       : (maxDim <= kTexArrayTierDim[1]) ? 1u
                       : (maxDim <= kTexArrayTierDim[2]) ? 2u : 3u;
        // If this tier already owns a compressed ASTC/ETC2/BC7 array, keep uncompressed RGBA8 textures on dyn2D (tier 4)!
        if (texArrayTierCompressed_[tier] != 0u)
        {
            return register_texture_dims(texId, width, height, true);
        }
        const u32 tierDim = kTexArrayTierDim[tier];
        const float uvScaleX = static_cast<float>(width)  / static_cast<float>(tierDim);
        const float uvScaleY = static_cast<float>(height) / static_cast<float>(tierDim);

        u16 slice = 0u;
        TexArrayRef* slotPtr = nullptr;
        for (;;)
        {
            TexArrayRef& e = texArrayTable_[idx];
            if (e.texId == texId)
            {
                slotPtr = &e;
                if (e.tier == tier)
                {
                    slice = e.slice;
                }
                else
                {
                    slice = ta_alloc_slice(texArrayTiers_[tier]);
                }
                break;
            }
            if (e.texId == 0u)
            {
                slotPtr = &e;
                slice = ta_alloc_slice(texArrayTiers_[tier]);
                ++texArrayCount_;
                break;
            }
            idx = (idx + 1u) & mask;
        }
        *slotPtr = TexArrayRef{ texId, tier, slice, uvScaleX, uvScaleY };
        ++mediaEpoch_;
        if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;

#if defined(STOCKCUT_HAS_GLES3)
        if (initialized_)
        {
            TexArrayTierState& ts = texArrayTiers_[tier];
            const u16 curCap = ta_slice_cap(ts);
            if (ts[0] == 0u || slice >= curCap)
            {
                const u16 newCap = (curCap == 0u) ? kTexArrayInitSlices[tier]
                                                  : static_cast<u16>(curCap * 2u);
                GLuint newTex = 0u;
                glGenTextures(1, &newTex);
                glBindTexture(GL_TEXTURE_2D_ARRAY, newTex);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexStorage3D(GL_TEXTURE_2D_ARRAY, kTexArrayMipLevels[tier], GL_RGBA8,
                               static_cast<GLsizei>(tierDim), static_cast<GLsizei>(tierDim),
                               static_cast<GLsizei>(newCap));
                if (ts[0] != 0u && curCap > 0u)
                {
                    if (!texArrayReadFbo_) glGenFramebuffers(1, &texArrayReadFbo_);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, texArrayReadFbo_);
                    const u16 copyCnt = min<u16>(curCap, slice);
                    for (u16 s = 0u; s < copyCnt; ++s)
                    {
                        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ts[0], 0, static_cast<GLint>(s));
                        glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, static_cast<GLint>(s),
                                            0, 0, static_cast<GLsizei>(tierDim), static_cast<GLsizei>(tierDim));
                    }
                    GLuint oldTex = ts[0];
                    glDeleteTextures(1, &oldTex);
                }
                ts[0] = newTex;
                ta_set_cap(ts, newCap);
                texArrayTierFmt_[tier] = GL_RGBA8;
                texArrayTierCompressed_[tier] = 0u;
            }
            if (!texArrayReadFbo_) glGenFramebuffers(1, &texArrayReadFbo_);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, texArrayReadFbo_);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                   static_cast<GLuint>(texId), 0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, ts[0]);
            glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, static_cast<GLint>(slice),
                                0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
            // Exact GL_CLAMP_TO_EDGE border replication for partial-tier slices BEFORE mipmap generation:
            // READ = texId (GL_TEXTURE_2D), DRAW = ts[0] (GL_TEXTURE_2D_ARRAY slice) -> 0 feedback, 0 black bleed!
            if (width < tierDim || height < tierDim)
            {
                if (!texArrayWriteFbo_) glGenFramebuffers(1, &texArrayWriteFbo_);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, texArrayWriteFbo_);
                glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ts[0], 0, static_cast<GLint>(slice));
                const GLint iw = static_cast<GLint>(width);
                const GLint ih = static_cast<GLint>(height);
                const GLint td = static_cast<GLint>(tierDim);
                if (width < tierDim)
                {
                    glBlitFramebuffer(iw - 1, 0, iw, ih, iw, 0, td, ih, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                }
                if (height < tierDim)
                {
                    glBlitFramebuffer(0, ih - 1, iw, ih, 0, ih, iw, td, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                }
                if (width < tierDim && height < tierDim)
                {
                    glBlitFramebuffer(iw - 1, ih - 1, iw, ih, iw, ih, td, td, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                }
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER,
                                  (gpuState_.currentFbo == 0xFFFFFFFFu) ? 0u : gpuState_.currentFbo);
                gpuState_.invalidate_fbo();
            }
            texArrayMipDirtyMask_ |= (1u << tier);
            gpuState_.currentTexArray.fill(0xFFFFFFFFu);
            glBindFramebuffer(GL_READ_FRAMEBUFFER,
                              (gpuState_.currentFbo == 0xFFFFFFFFu) ? 0u : gpuState_.currentFbo);
        }
#endif
        return true;
    }
    const Render::TexArrayRef* lookup_texture_array(u32 texId) const noexcept
    {
        if (texId == 0u || texArrayTable_.capacity() == 0u) return nullptr;
        const u32 mask = texArrayTable_.capacity() - 1u;
        u32 idx = hash_resource_id(texId) & mask;
        for (;;)
        {
            const TexArrayRef& e = texArrayTable_[idx];
            if (e.texId == texId) return &e;
            if (e.texId == 0u)    return nullptr;
            idx = (idx + 1u) & mask;
        }
    }
    u32 get_tex_array_handle(u32 tier) const noexcept
    {
        return (tier < kTexArrayTierCount) ? static_cast<u32>(texArrayTiers_[tier][0]) : 0u;
    }
    u32 get_tex_array_slice_count(u32 tier) const noexcept
    {
        return (tier < kTexArrayTierCount) ? static_cast<u32>(ta_slice_used(texArrayTiers_[tier])) : 0u;
    }
    void set_texture_opaque(u32 texId, bool isOpaque) noexcept
    {
        if (texId == 0u || texId >= 4096u) return;
        const u32 word = texId >> 6;
        const u64 bit  = 1ULL << (texId & 63u);
        if (isOpaque) opaqueTexBits_[word] |= bit;
        else          opaqueTexBits_[word] &= ~bit;
    }
    bool is_texture_opaque(u32 texId) const noexcept
    {
        if (texId == 0u || texId >= 4096u) return false;
        return (opaqueTexBits_[texId >> 6] & (1ULL << (texId & 63u))) != 0ULL;
    }
    float *get_glyph_upload_scratch() noexcept
    {
        return glyphUploadScratch_;
    }
    float *get_line_widths_scratch() noexcept
    {
        return lineWidthsScratch_;
    }
    void store_glyph_cache(
        u32 cacheSlot,
        const float *glyphDataF32,
        u32 glyphCount,
        const float *lineWidthsF32,
        u32 lineCount,
        float lineHeight,
        u32 alignCode,
        float baselineOffset) noexcept
    {
        if (cacheSlot == 0 || cacheSlot > MAX_GLYPH_CACHE_SLOTS)
            return;
        usedGlyphCacheBB_.set_bit(cacheSlot - 1u);
        GlyphRun &run = glyph_cache_buf()[cacheSlot];
        const u32 cappedGlyphs = glyphCount <= MAX_GLYPHS_PER_CACHED_RUN ? glyphCount : MAX_GLYPHS_PER_CACHED_RUN;
        const u32 cappedLines = lineCount <= MAX_LINES_PER_CACHED_RUN ? lineCount : MAX_LINES_PER_CACHED_RUN;
        run.glyphCount = cappedGlyphs;
        run.lineCount = cappedLines;
        run.alignCode = alignCode;
        run.lineHeight = lineHeight;
        run.baselineOffset = baselineOffset;
        run.renderScale = 1.0f;
        float maxW = 0.0f;
        for (u32 l = 0; l < cappedLines; ++l)
        {
            const float lw = lineWidthsF32 ? lineWidthsF32[l] : 0.0f;
            run.lineWidths[l] = lw;
            if (lw > maxW)
                maxW = lw;
        }
        run.maxLineWidth = maxW;
        run.totalLinesH = static_cast<float>(cappedLines) * lineHeight;
        run.ascender = (baselineOffset > 0.0f) ? baselineOffset : (lineHeight * 0.75f);
        const float descender = run.ascender * 0.125f;
        run.resolvedBaselineOffset = (lineHeight + run.ascender - descender) * 0.5f;
        run.alignFactor = static_cast<float>(alignCode <= 2 ? alignCode : 0) * 0.5f;
        run.invGlyphCount = 1.0f / static_cast<float>(cappedGlyphs > 1 ? cappedGlyphs : 1);
        run.anchorX = 0.5f;
        run.anchorY = 0.5f;
        run.supShift = 0.0f;
        run.decoFlags = 0u;
        run.hasExplicitWidth = 1u;
        run.hasExplicitHeight = 0u;
        if (!glyphDataF32)
        {
            run.glyphCount = 0;
            return;
        }
        constexpr float invAtlas = 1.0f / static_cast<float>(NATIVE_GLYPH_ATLAS_SIZE);
        for (u32 i = 0; i < cappedGlyphs; ++i)
        {
            const float *src = glyphDataF32 + i * GLYPH_UPLOAD_STRIDE_F32;
            GlyphQuad &dst = run.glyphs[i];
            dst.x = src[0];
            dst.y = src[1];
            const u16 rawLine = static_cast<u16>(src[3] >= 0.0f ? src[3] : 0.0f);
            const u16 lineIdx = (cappedLines > 0 && rawLine < cappedLines) ? rawLine : 0;
            dst.line = lineIdx;
            dst.atlasX = static_cast<u16>(src[4] >= 0.0f ? src[4] : 0.0f);
            dst.atlasY = static_cast<u16>(src[5] >= 0.0f ? src[5] : 0.0f);
            dst.width = static_cast<u16>(src[6] >= 0.0f ? src[6] : 0.0f);
            dst.height = static_cast<u16>(src[7] >= 0.0f ? src[7] : 0.0f);
            dst.relX = dst.x - run.lineWidths[lineIdx] * run.alignFactor;
            dst.relY = static_cast<float>(lineIdx) * lineHeight + run.resolvedBaselineOffset + dst.y;
            dst.gw = static_cast<float>(dst.width);
            dst.gh = static_cast<float>(dst.height);
            dst.u0 = static_cast<float>(dst.atlasX) * invAtlas;
            dst.v0 = static_cast<float>(dst.atlasY) * invAtlas;
            dst.u1 = static_cast<float>(dst.atlasX + dst.width) * invAtlas;
            dst.v1 = static_cast<float>(dst.atlasY + dst.height) * invAtlas;
        }
    }
    inline void on_media_bound() noexcept
    {
        ++mediaEpoch_;
        if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
        if (mgr_) mgr_->gpuQuadStream().reset();
        gpuSurfaceTT_.invalidate_entries();
        regimeAtlasTT_.invalidate_entries();
        std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
        regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
        reprojPrevRegimeSig_ = 0ULL;
#endif
        lastParamKey_ = 0ULL;
        lastL0RegimeToken_ = 0ULL;
        lastL0VisualExactKey_ = 0ULL;
        sceneFboValid_ = false;
        dirty256_.invalidate_seed();
    }
    void set_slot_texture(u32 slot, u32 texId) noexcept
    {
        if (slot >= slotTextures_.capacity()) [[unlikely]] slotTextures_.ensure_zeroed(slot + 1u);
        if (slotTextures_[slot] != texId) {
            slotTextures_[slot] = texId;
            on_media_bound();
        }
    }
    u32 get_slot_texture(u32 slot) const noexcept
    {
        return (slot < slotTextures_.capacity()) ? slotTextures_[slot] : 0u;
    }
        u32 rasterize_path_slot(
        u32 slot, u32 cw, u32 ch,
        float vbX, float vbY, float vbW, float vbH,
        u32 fillRgba, u32 strokeRgba, float strokeWidth,
        u32 fillRule, u32 lineCap) noexcept
    {
        if (cw == 0u || ch == 0u || !pos_) return 0u;
        cw = std::clamp(cw, 4u, 2048u);
        ch = std::clamp(ch, 4u, 2048u);
        if (slot >= slotPathStyle_.capacity()) [[unlikely]] {
            const u32 cap = slot + 1u;
            slotPathStyle_.ensure_zeroed(cap);
            slotPathVb_.ensure_zeroed(cap);
            slotPathRes_.ensure_zeroed(cap);
        }
        slotPathStyle_[slot] = PathStylePack{{
            fillRgba, strokeRgba, std::bit_cast<u32>(strokeWidth),
            (fillRule & 1u) | ((lineCap & 3u) << 1u) | 8u
        }};
        slotPathVb_[slot]  = Vec4f{ vbX, vbY, vbW, vbH };
        slotPathRes_[slot] = PathResPack{{ cw, ch }};
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_) return 0u;
        const auto& pathArena = pos_->paths();
        const char* d = pathArena.get_path(slot);
        const u16 len = pathArena.get_length(slot);
        if (!d || len == 0u) return 0u;
        // Uses per-Render pathRgba_ / pathCap_ / path_scratch() (0 globals!)
        const usize needed = static_cast<usize>(cw) * ch * 4u;
        if (needed > pathCap_) [[unlikely]] {
            pathRgba_ = make_unique_aligned_uninit<u8[]>(needed);
            pathCap_ = needed;
        }
        path::PathRasterizer::rasterize(
            d, len, cw, ch, vbX, vbY, vbW, vbH,
            fillRgba, strokeRgba, strokeWidth,
            fillRule ? path::PathFillRule::EvenOdd : path::PathFillRule::NonZero,
            (lineCap == 1u) ? path::PathLineCap::Round : ((lineCap == 2u) ? path::PathLineCap::Square : path::PathLineCap::Butt),
            false, pathRgba_.get(), &path_scratch());
        u32 texId = get_slot_texture(slot);
        if (!texId) texId = alloc_texture();
        if (!texId) return 0u;
        gpuState_.bind_texture<0>(static_cast<GLuint>(texId));
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, static_cast<GLsizei>(cw), static_cast<GLsizei>(ch),
                     0, GL_RGBA, GL_UNSIGNED_BYTE, pathRgba_.get());
        register_texture_dims(texId, cw, ch);
        set_slot_texture(slot, texId);
        return texId;
#else
        return get_slot_texture(slot);
#endif
    }
    // Dynamic Scale-Aware Vector Path Re-Rasterizer:
    // When transform: scale enlarges a <path> beyond its current rasterized pixel tier (512 -> 1024 -> 2048),
    // C++ physically increases the vector raster resolution (4x4 supersampled fill + SDF stroke) automatically!
    bool ensure_path_slot_resolution(u32 slot, float screenW, float screenH) noexcept
    {
        if (slot >= slotPathStyle_.capacity() || screenW <= 1.0f || screenH <= 1.0f) return false;
        const PathStylePack& st = slotPathStyle_[slot];
        if ((st[3] & 8u) == 0u) return false;
        const PathResPack& cur = slotPathRes_[slot];
        const u32 curMax = max(cur[0], cur[1]);
        if (curMax >= arch::kMaxPathRasterDim) return false;
        const float needMax = max(screenW, screenH);
        if (needMax <= static_cast<float>(curMax) * 1.15f) return false;
        const u32 rawWant = (needMax <= 512.0f) ? 512u
                          : (needMax <= 1024.0f) ? 1024u
                          : 2048u;
        const u32 wantLongest = min(rawWant, arch::kMaxPathRasterDim);
        if (wantLongest <= curMax) return false;
        const float aspect = screenW / screenH;
        u32 wantW = wantLongest;
        u32 wantH = wantLongest;
        if (aspect >= 1.0f) wantH = std::clamp<u32>(static_cast<u32>(static_cast<float>(wantLongest) / aspect + 0.5f), 4u, arch::kMaxPathRasterDim);
        else                wantW = std::clamp<u32>(static_cast<u32>(static_cast<float>(wantLongest) * aspect + 0.5f), 4u, arch::kMaxPathRasterDim);
        if (wantW <= cur[0] && wantH <= cur[1]) return false;
        const Vec4f& vb = slotPathVb_[slot];
        (void)rasterize_path_slot(
            slot, wantW, wantH,
            vb.x, vb.y, vb.z, vb.w,
            st[0], st[1], std::bit_cast<float>(st[2]),
            st[3] & 1u, (st[3] >> 1u) & 3u);
        gpuSurfaceTT_.invalidate_entries();
        regimeAtlasTT_.invalidate_entries();
        std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
        regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
        reprojPrevRegimeSig_ = 0ULL;
#endif
        return true;
    }
    [[nodiscard]] u32 get_path_raster_dim(u32 slot) const noexcept
    {
        if (slot >= slotPathRes_.capacity()) return 0u;
        const PathResPack& r = slotPathRes_[slot];
        return ((r[0] & 0xFFFFu) << 16u) | (r[1] & 0xFFFFu);
    }
    void set_resource_texture(u32 resourceId, u32 texId) noexcept
    {
        if (!resourceId)
            return;
        if (resourceTexTable_.capacity() == 0u || (resourceTexCount_ + 1u) * 2u >= resourceTexTable_.capacity()) [[unlikely]]
        {
            const u32 curCap = resourceTexTable_.capacity();
            rehash_u32_table(resourceTexTable_, curCap == 0u ? 64u : (curCap << 1u), [](const TextureEntry& e) noexcept { return e[0]; });
        }
        const u32 mask = resourceTexTable_.capacity() - 1u;
        u32 idx = hash_resource_id(resourceId) & mask;
        bool changed = false;
        for (;;)
        {
            TextureEntry& e = resourceTexTable_[idx];
            if (e[0] == resourceId)
            {
                changed = (e[1] != texId);
                e[1] = texId;
                break;
            }
            if (e[0] == 0u)
            {
                e = {{ resourceId, texId }};
                ++resourceTexCount_;
                changed = (texId != 0u);
                break;
            }
            idx = (idx + 1u) & mask;
        }
        // Tu dong cap nhat slotTextures_ cho moi slot khop voi resourceId
        if (pos_) {
            const Position<> &pos = *pos_;
            pos.populated_slots().for_each_active([&](u32 slot) {
                if (pos.item(slot).resourceId == resourceId)
                {
                    set_slot_texture(slot, texId);
                }
            });
        }
        if (changed) on_media_bound();
        if (texId != 0u) resource_registry().commit_texture(resourceId, texId, 0u, 0u, 0u);
    }
    u32 get_resource_texture(u32 resourceId) const noexcept
    {
        if (!resourceId || resourceTexTable_.capacity() == 0u)
            return 0u;
        const u32 mask = resourceTexTable_.capacity() - 1u;
        u32 idx = hash_resource_id(resourceId) & mask;
        for (;;)
        {
            const TextureEntry& e = resourceTexTable_[idx];
            if (e[0] == resourceId)
                return e[1];
            if (e[0] == 0u)
                return 0u;
            idx = (idx + 1u) & mask;
        }
    }
    void set_slot_glyph_cache(u32 slot, u32 cacheSlot) noexcept
    {
        if (slot >= slotGlyphCache_.capacity()) [[unlikely]] slotGlyphCache_.ensure_zeroed(slot + 1u);
        if (slotGlyphCache_[slot] != cacheSlot)
        {
            slotGlyphCache_[slot] = cacheSlot;
            ++mediaEpoch_;
            if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
        }
        if (pos_ && cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS)
        {
            GlyphRun &run = glyph_cache_buf()[cacheSlot];
            Position<> &pos = *pos_;
            const TimelineItem &it = pos.item(slot);
            const TextBlock &tb = pos.slot_block(slot);
            run.hasExplicitWidth = ((it.flags & ITEM_FLAG_EXPLICIT_WIDTH) != 0) ? 1u : 0u;
            run.hasExplicitHeight = ((it.flags & ITEM_FLAG_EXPLICIT_HEIGHT) != 0) ? 1u : 0u;
            run.anchorX = tb.get_value<float, text_reg::ANCHOR_X>();
            run.anchorY = tb.get_value<float, text_reg::ANCHOR_Y>();
            run.decoFlags = tb.get_value<u8, text_bit::DECORATION_UNDERLINE, 3>();
            run.supShift = -static_cast<float>((run.decoFlags >> 2) & 1u) * (run.ascender * 0.40f);
            if (!(run.renderScale > 0.001f) || !std::isfinite(run.renderScale)) run.renderScale = 1.0f;
            const TextSource &ts = slot_text_sources_buf(slot + 1u)[slot];
            const float sx = (ts.lastShapedScaleX > OPACITY_EPSILON) ? ts.lastShapedScaleX : 1.0f;
            const float effScale = sx * run.renderScale;
            run.pad = box::pad_scaled(pos.text_pad(slot), effScale, effScale);
            if (run.glyphCount > 0 && run.lineCount > 0 && run.maxLineWidth > 0.0f && run.totalLinesH > 0.0f)
            {
                const float rawItemScale = std::fabs(tb.get_value<float, text_reg::SCALE_X>());
                const float itemScale = (rawItemScale > 0.01f && std::isfinite(rawItemScale)) ? rawItemScale : 1.0f;
                const float vpScale = max(OPACITY_EPSILON, effScale / itemScale);
                pos.update_slot_text_bounds(slot, (run.maxLineWidth * run.renderScale) / vpScale, (run.totalLinesH * run.renderScale) / vpScale);
            }
        }
    }
    u32 get_glyph_cache_count(u32 cacheSlot) const noexcept
    {
        if (cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS && glyphCachePtr_)
        {
            return glyphCachePtr_[cacheSlot].glyphCount;
        }
        return 0;
    }
    const GlyphRun &get_glyph_cache_run(u32 cacheSlot) noexcept
    {
        return glyph_cache_buf()[(cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS) ? cacheSlot : 0];
    }
    void release_transient_fbos() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_) return;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 0);

        for (u32 i = 0u; i < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT; ++i)
        {
            release_pass_rt(passTargets_[i]);
        }
        for (u32 i = 0u; i < timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS; ++i)
        {
            release_pass_rt(bloomMipTargets_[i]);
        }
        release_all_group_rts();
        if (sceneFbo_ != 0u)      { glDeleteFramebuffers(1, &sceneFbo_);      sceneFbo_ = 0u; }
        if (sceneTex_ != 0u)      { glDeleteTextures(1, &sceneTex_);          sceneTex_ = 0u; }
        if (sceneDepthRbo_ != 0u) { glDeleteRenderbuffers(1, &sceneDepthRbo_); sceneDepthRbo_ = 0u; }
        sceneW_ = 0u;
        sceneH_ = 0u;
        sceneDepthW_ = 0u;
        sceneDepthH_ = 0u;

        for (u32 ti = 0u; ti < 2u; ++ti)
        {
            if (l2TileFbo_[ti] != 0u) { glDeleteFramebuffers(1, &l2TileFbo_[ti]); l2TileFbo_[ti] = 0u; }
            if (l2TileTex_[ti] != 0u) { glDeleteTextures(1, &l2TileTex_[ti]);     l2TileTex_[ti] = 0u; }
            l2TileW_[ti] = 0u;
            l2TileH_[ti] = 0u;
        }
        dirty256_.invalidate_seed();

        if (backdropFbo_ != 0u) { glDeleteFramebuffers(1, &backdropFbo_); backdropFbo_ = 0u; }
        if (backdropTex_ != 0u) { glDeleteTextures(1, &backdropTex_);     backdropTex_ = 0u; }
        backdropW_ = 0u;
        backdropH_ = 0u;

        for (u32 hi = 0u; hi < 2u; ++hi)
        {
            if (historyFbo_[hi] != 0u) { glDeleteFramebuffers(1, &historyFbo_[hi]); historyFbo_[hi] = 0u; }
            if (historyTex_[hi] != 0u) { glDeleteTextures(1, &historyTex_[hi]);     historyTex_[hi] = 0u; }
            historyW_[hi] = 0u;
            historyH_[hi] = 0u;
        }
        historyReadIdx_ = 0u;

        gpuSurfaceTT_.clear_with([](cache::GpuSurface& surf) noexcept {
            if (surf.fbo != 0u) { GLuint f = surf.fbo; glDeleteFramebuffers(1, &f); }
            if (surf.tex != 0u) { GLuint t = surf.tex; glDeleteTextures(1, &t); }
        });
        for (u32 pi = 0u; pi < arch::kRegimeAtlasPages; ++pi)
        {
            if (regimeAtlasFbo_[pi] != 0u) { glDeleteFramebuffers(1, &regimeAtlasFbo_[pi]); regimeAtlasFbo_[pi] = 0u; }
            if (regimeAtlasTex_[pi] != 0u) { glDeleteTextures(1, &regimeAtlasTex_[pi]);     regimeAtlasTex_[pi] = 0u; }
        }
        regimeAtlasTT_.invalidate_entries();
        std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
        regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
        if (lmrFbo_ != 0u) { glDeleteFramebuffers(1, &lmrFbo_); lmrFbo_ = 0u; }
        if (lmrTex_ != 0u) { glDeleteTextures(1, &lmrTex_);     lmrTex_ = 0u; }
        lmrW_ = 0u;
        lmrH_ = 0u;
        for (u32 ri = 0u; ri < 2u; ++ri)
        {
            if (reprojFbo_[ri] != 0u) { glDeleteFramebuffers(1, &reprojFbo_[ri]); reprojFbo_[ri] = 0u; }
            if (reprojTex_[ri] != 0u) { glDeleteTextures(1, &reprojTex_[ri]);     reprojTex_[ri] = 0u; }
            reprojW_[ri] = 0u;
            reprojH_[ri] = 0u;
        }
        reprojReadIdx_ = 0u;
        reprojPrevRegimeSig_ = 0ULL;
        reprojFrameCounter_ = 0u;
#endif
#if defined(__EMSCRIPTEN__)
        fuseGpu_.release_graph_targets();
#endif
        sceneFboValid_ = false;
        cachedFboForScissor_ = 0u;
        gpuState_.invalidate_all();
        glFinish();
#endif
    }
    void reset_project_state() noexcept
    {
        // Preserve resourceTexTable_ so preloaded media resourceId -> texId bindings survive reloads.
        slotTextures_.clear();
        slotGlyphCache_.clear();
        slotPathStyle_.clear();
        slotPathVb_.clear();
        slotPathRes_.clear();
        if (!slotTextSourcesPtr_.empty())
        {
            activeTextSourcesBB_.for_each_active([this](u32 i) noexcept
            {
                if (i >= slotTextSourcesPtr_.capacity()) return;
                TextSource &src = slotTextSourcesPtr_[i];
                src.utf8Len = 0;
                src.utf8[0] = '\0';
                src.fontFamily[0] = '\0';
                src.lastShapedScaleX = 0.0f;
                src.lastFontFileCount = 0u;
                src.dirty = false;
            });
        }
        activeTextSourcesBB_.clear();
        if (pos_)
        {
            auto &activePos = *pos_;
            activePos.steps().clear();
            activePos.flows().clear();
            activePos.units().clear();
            activePos.specs().clear();
            activePos.scopes().clear();
        }
        activeBlend_ = Blend::Normal;
        if (glyphCachePtr_)
        {
            usedGlyphCacheBB_.for_each_active([this](u32 bit) noexcept
            {
                GlyphRun &run = glyphCachePtr_[bit + 1u];
                run.glyphCount = 0;
                run.lineCount = 0;
            });
        }
        usedGlyphCacheBB_.clear();
        gpuSurfaceTT_.invalidate_entries();
        regimeAtlasTT_.invalidate_entries();
        std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
        regimeAtlasNextSlot_ = 0u;
        if (itemSpecPlanTT_) itemSpecPlanTT_->invalidate_entries();
        zobristPyramid_.clear();
        std::memset(surfBlockKey_.data(), 0, sizeof(surfBlockKey_));
        surfBlockDirty_.clear();
        surfPage_ = 0u;
        surfBasePage_ = 0u;
        surfFramePagesUsed_ = 0u;
        surfFrameHadUpload_ = false;
        surfBatchStart_ = 0u;
        surfBatchCount_ = 0u;
        surfBatchDynTex_ = 0u;
        lastParamKey_ = 0;
        lastL0RegimeToken_ = 0ULL;
        lastL0SpecsEpoch_ = 0u;
        lastL0UnitsEpoch_ = 0u;
        lastL0VisualExactKey_ = 0ULL;
        ++mediaEpoch_;
        if (mediaEpoch_ == 0u) mediaEpoch_ = 1u;
        lastW_ = 0;
        lastH_ = 0;
        lastNowMs_ = 0.0;
        lastCmdCount_ = 0;
        prevFrameHadPostFx_ = false;
        lastFrameDirectToScreen_ = false;
        sceneFboValid_ = false;
        allowDirectToScreen_ = false;
        cachedFboForScissor_ = 0;
        dirty256_.invalidate_seed();
        gpuTimer_.reset();
        frameJit_.reset();
        vsyncPacer_.lastPresentTs = -1.0;
        vsyncPacer_.lateLatchTrust = 1.0f;
        activeRegimeSig_ = 0ULL;
        activeJitArm_ = render::JIT_ARM_DIRECT_PAINTER;
        executedJitArm_ = render::JIT_ARM_DIRECT_PAINTER;
        activeJitTier_ = render::JIT_TIER_COLD;
        lastFrameHadInvariantTape_ = false;
        lastObservedTier2Deopts_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
        reprojPrevRegimeSig_ = 0ULL;
        reprojFrameCounter_ = 0u;
        activeLmrScaleTier_ = 0u;
        activeLmrShadeRate_ = 0u;
        reprojSingleAffineOk_ = false;
        lastMaxPoseVel_ = 0.0f;
#endif
        gpuState_.invalidate_all();
        if (mgr_) mgr_->slot_tracker().reset();
        effect_engine_init();
        if (pos_) pos_->music_script().reset();
    }
    u32 get_slot_glyph_cache(u32 slot) const noexcept
    {
        return (slot < slotGlyphCache_.capacity()) ? slotGlyphCache_[slot] : 0u;
    }
    void set_slot_text_source(
        u32 slot,
        const char *utf8,
        u32 utf8Len,
        const char *fontFamily) noexcept
    {
        TextSource &src = slot_text_sources_buf(slot + 1u)[slot];
        src.utf8Len = 0;
        src.utf8[0] = '\0';
        src.fontFamily[0] = '\0';
        src.lastShapedScaleX = 0.0f;
        src.lastFontFileCount = 0u;
        src.dirty = false;
        if (fontFamily && fontFamily[0])
        {
            copy_cstr_bounded(src.fontFamily.data(), SLOT_FONT_FAMILY_CAP, fontFamily);
        }
        if (!utf8 || utf8Len == 0)
        {
            activeTextSourcesBB_.clear_bit(slot);
            return;
        }
        activeTextSourcesBB_.set_bit(slot);
        const u32 copyLen = utf8Len < static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1) ? utf8Len : static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1);
        std::memcpy(src.utf8.data(), utf8, copyLen);
        src.utf8[copyLen] = '\0';
        src.utf8Len = static_cast<u16>(copyLen);
        src.dirty = true;
    }
    void invalidate_all_text_caches() noexcept
    {
        if (!slotTextSourcesPtr_.empty())
        {
            activeTextSourcesBB_.for_each_active([this](u32 i) noexcept
            {
                if (i < slotTextSourcesPtr_.capacity()) slotTextSourcesPtr_[i].dirty = true;
            });
        }
        if (pos_) pos_->flows().invalidate_all();
        on_media_bound();
    }
    void schedule_project_fonts() noexcept
    {
        if (!pos_) return;
        Position<>& pos = *pos_;
        auto& fmap = font::FontMap::instance();
        auto scheduleOne = [&](u16 fid) noexcept {
            if (fid == 0u || fmap.lookupByFileId(fid).buffer != nullptr) return;
            if (const font::FontRec* rec = fmap.getFileRecord(fid); rec && rec->path[0]) {
                if (fmap.loadFontFileDirect(rec->path.data()) == 0u) {
                    (void)resource_registry().schedule_font_path(rec->path.data());
                }
            }
        };
        if (!slotTextSourcesPtr_.empty())
        {
            activeTextSourcesBB_.for_each_active([&](u32 slot) noexcept
            {
                if (slot >= slotTextSourcesPtr_.capacity()) return;
                const TextSource& src = slotTextSourcesPtr_[slot];
                TextBlock& tb = pos.slot_block(slot);
                const char* fam = src.fontFamily[0] ? src.fontFamily.data() : "sans-serif";
                const u16 fw = static_cast<u16>(tb.get_value<u32, text_reg::FONT_WEIGHT>());
                const u16 resolvedId = tb.get_value<bool, text_bit::IS_ITALIC, 1>()
                    ? fmap.resolveFontFileId<true>(fam, fw)
                    : fmap.resolveFontFileId<false>(fam, fw);
                if (resolvedId != 0u) {
                    tb.set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedId));
                    pos.base_slot_block(slot).set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedId));
                    scheduleOne(resolvedId);
                }
            });
        }
        const u16 defId = fmap.resolveFontFileId<false>("sans-serif", 400u);
        if (defId != 0u) scheduleOne(defId);
    }
    void invalidate_slot_text_cache(u32 slot) noexcept
    {
        if (slot < slotTextSourcesPtr_.capacity() && slotTextSourcesPtr_[slot].utf8Len > 0)
        {
            slotTextSourcesPtr_[slot].dirty = true;
        }
        if (pos_) pos_->flows().invalidate_slot(slot);
        on_media_bound();
    }
    void ensure_slot_text_shaped(u32 slot, float sx) noexcept
    {
        if (!pos_) return;
        Position<> &pos = *pos_;
        const float safeSx = (sx > 0.01f && std::isfinite(sx)) ? sx : 1.0f;

        // 1. Autonomous Text-Span Flow Solver (Continuous HarfBuzz + FLOW_WEIGHT)
        auto &fa = pos.flows();
        if (fa.is_flow(slot))
        {
            if (pos.solve_flow(slot, currentFrameNowMs_, safeSx, currentFrameBass_))
            {
                if (const auto *fs = fa.get_slot(slot))
                {
                    if (fs->resolvedBoxW > 0.0f && fs->resolvedBoxH > 0.0f)
                    {
                        pos.update_slot_text_bounds(slot, fs->resolvedBoxW / safeSx, fs->resolvedBoxH / safeSx);
                    }
                }
                sync_glyph_atlas();
            }
            return;
        }

        // 2. Pure Step Content Overwrite for Leaf Text (ZERO reveal/add!)
        auto &stepArena = pos.steps();
        if (stepArena.has_steps(slot))
        {
            const i32 relMs = static_cast<i32>(currentFrameNowMs_ - static_cast<double>(pos.item(slot).startMs));
            const i32 activeStep = stepArena.resolve_active_step(slot, relMs);
            if (activeStep != stepArena.last_applied_step(slot))
            {
                TextSource &src = slot_text_sources_buf(slot + 1u)[slot];
                u32 stepLen = 0u;
                const char *stepStr = (activeStep >= 0)
                    ? stepArena.get_step_utf8(slot, static_cast<u32>(activeStep), stepLen)
                    : "";
                const u32 copyLen = stepLen < static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1) ? stepLen : static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1);
                if (copyLen > 0u)
                {
                    std::memcpy(src.utf8.data(), stepStr, copyLen);
                    activeTextSourcesBB_.set_bit(slot);
                }
                src.utf8[copyLen] = '\0';
                src.utf8Len = static_cast<u16>(copyLen);
                src.dirty = true;
                stepArena.set_last_applied_step(slot, static_cast<i16>(activeStep));
                if (copyLen == 0u)
                {
                    const u32 prevCache = get_slot_glyph_cache(slot);
                    if (prevCache > 0u && prevCache <= MAX_GLYPH_CACHE_SLOTS && glyphCachePtr_)
                    {
                        glyphCachePtr_[prevCache].glyphCount = 0u;
                        glyphCachePtr_[prevCache].lineCount = 0u;
                    }
                    return;
                }
            }
        }

        if (slot >= slotTextSourcesPtr_.capacity())
            return;
        TextSource &src = slotTextSourcesPtr_[slot];
        if (src.utf8Len == 0)
            return;
        TextBlock &tb = pos.slot_block(slot);
        const float tbFontSize = tb.get_value<float, text_reg::FONT_SIZE>();
        const float rawItemScale = std::fabs(tb.get_value<float, text_reg::SCALE_X>());
        const float itemScale = (rawItemScale > 0.01f && std::isfinite(rawItemScale)) ? rawItemScale : 1.0f;
        // P1-3: Always enforce arch::kMaxGlyphPx (384 Desktop / 128 Mobile) unconditionally!
        constexpr float kMaxAtlasGlyphPx = static_cast<float>(arch::kMaxGlyphPx);
        const float safeFs = std::max(1.0f, tbFontSize);
        const float maxScaleForAtlas = std::max(0.01f, kMaxAtlasGlyphPx / safeFs);
        const float desiredScale = safeSx * itemScale;
        float rasterScale = std::min(desiredScale, maxScaleForAtlas);
        if (itemScale > 1.005f)
        {
            // Power-of-sqrt(2) FreeType raster tiers up to arch::kMaxGlyphPx -> crisp glyphs + 0 atlas thrashing!
            const float rawTier = std::ceil(std::log2(itemScale) * 2.0f);
            const float quantizedItemScale = std::exp2(rawTier * 0.5f);
            rasterScale = std::min(safeSx * quantizedItemScale, maxScaleForAtlas);
        }
        const float renderScale = desiredScale / std::max(0.01f, rasterScale);
        const u32 curFontFiles = font::FontMap::instance().loadedFileCount();
        const u32 existingCache = get_slot_glyph_cache(slot);
        if (!src.dirty &&
            existingCache != 0 &&
            std::abs(src.lastShapedScaleX - rasterScale) < 0.005f &&
            src.lastFontFileCount == curFontFiles)
        {
            if (glyphCachePtr_ && existingCache <= MAX_GLYPH_CACHE_SLOTS)
            {
                GlyphRun &run = glyphCachePtr_[existingCache];
                if (std::abs(run.renderScale - renderScale) > 1e-4f)
                {
                    run.renderScale = renderScale;
                    run.pad = box::pad_scaled(pos.text_pad(slot), desiredScale, desiredScale);
                    if (run.glyphCount > 0 && run.lineCount > 0 && run.maxLineWidth > 0.0f && run.totalLinesH > 0.0f)
                    {
                        pos.update_slot_text_bounds(slot, (run.maxLineWidth * renderScale) / safeSx, (run.totalLinesH * renderScale) / safeSx);
                    }
                }
            }
            return;
        }
        auto &fmap = font::FontMap::instance();
        u16 fileId = static_cast<u16>(tb.get_value<u32, text_reg::RESOLVED_FONT_ID>());
        const auto has_font_buf = [&](u16 id) noexcept -> bool {
            return id != 0u && fmap.lookupByFileId(id).buffer != nullptr;
        };
        if (src.dirty || src.lastFontFileCount != curFontFiles || !has_font_buf(fileId))
        {
            const char *fam = src.fontFamily[0] ? src.fontFamily.data() : "sans-serif";
            const u16 fw = static_cast<u16>(tb.get_value<u32, text_reg::FONT_WEIGHT>());
            const u16 resolvedId = (tb.get_value<bool, text_bit::IS_ITALIC, 1>())
                                       ? fmap.resolveFontFileId<true>(fam, fw)
                                       : fmap.resolveFontFileId<false>(fam, fw);
            if (resolvedId != 0u)
            {
                if (resolvedId != fileId)
                {
                    tb.set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedId));
                    pos.base_slot_block(slot).set_value<text_reg::RESOLVED_FONT_ID>(static_cast<u32>(resolvedId));
                }
                fileId = resolvedId;
            }
        }
        bool usedPendingFont = false;
        if (!has_font_buf(fileId))
        {
            fileId = 0u;
            for (u32 fi = 1u; fi <= fmap.fileCount(); ++fi)
            {
                if (has_font_buf(static_cast<u16>(fi)))
                {
                    fileId = static_cast<u16>(fi);
                    usedPendingFont = true;
                    break;
                }
            }
            if (fileId == 0u) return;
        }
        if (!text_font_load_by_file_id(fileId))
            return;
        u32 lineCount = 1;
        for (u32 i = 0; i < src.utf8Len; ++i)
        {
            if (src.utf8[i] == '\n' && lineCount < MAX_LINES_PER_CACHED_RUN)
                ++lineCount;
        }
        const float tbLineHeight = tb.get_value<float, text_reg::LINE_HEIGHT>();
        assert(tbLineHeight > 0.0f);
        const float pixelSize = std::max(1.0f, tbFontSize * rasterScale);
        const float lineHeightPx = std::max(1.0f, tbFontSize * tbLineHeight * rasterScale);
        kShapeLinesLut[tb.get_value<u8, text_bit::TEXT_TRANSFORM_LO, 2>()](src, lineCount, pixelSize);
        const float baselineOffset = text_font_get_baseline_offset();
        const u32 cacheSlot = (slot % MAX_GLYPH_CACHE_SLOTS) + 1u;
        store_glyph_cache(
            cacheSlot,
            text_font_get_render_glyph_data(),
            text_font_get_render_glyph_count(),
            text_font_get_render_line_widths(),
            lineCount,
            lineHeightPx,
            tb.get_value<u8, text_bit::TEXT_ALIGN_LO, 2>(),
            baselineOffset);
        if (glyphCachePtr_ && cacheSlot <= MAX_GLYPH_CACHE_SLOTS)
        {
            glyphCachePtr_[cacheSlot].renderScale = renderScale;
        }
        src.lastShapedScaleX = rasterScale;
        src.lastFontFileCount = font::FontMap::instance().loadedFileCount();
        src.dirty = usedPendingFont;
        set_slot_glyph_cache(slot, cacheSlot);
        sync_glyph_atlas();
    }
#if defined(STOCKCUT_HAS_GLES3)
    template <bool HdrLinear = false>
    inline PassRenderTarget *begin_fullscreen_pass(
        const timeline::runtime::RenderPass &pass,
        GLuint &outInTex) noexcept
    {
        PassRenderTarget *outTarget = bind_pass_target<HdrLinear>(pass.outputTarget, pass.width, pass.height, get_scene_fbo_id());
        outInTex = resolve_source_tex(pass.inputTarget, get_scene_tex_id());
        gpuState_.set_scissor<false>();
        gpuState_.set_blend<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.bind_vao(get_quad_vao());
        return outTarget;
    }

    inline void finish_fullscreen_pass(PassRenderTarget *outTarget) noexcept
    {
        (void)outTarget;
        // Vertexless Oversized Fullscreen Triangle (0 VBO fetch, 0 diagonal 2x2 helper-lane overdraw!)
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

        inline void exec_clear_pass(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            PassRenderTarget *outTarget = bind_pass_target<false>(pass.outputTarget, pass.width, pass.height, ctx.primaryFbo);
            (void)outTarget;
            cachedFboForScissor_ = 0;
            gpuState_.set_scissor<false>();
            gpuState_.set_blend<false>();
            gpuState_.set_depth_test<false>();
            if (pass.outputTarget == 0 && ctx.rootFoldedIntoClear)
            {
                glClearColor(ctx.clearR, ctx.clearG, ctx.clearB, ctx.clearA);
            }
            else
            {
                glClearColor(ctx.bgR, ctx.bgG, ctx.bgB, ctx.bgA);
            }
            if (pass.outputTarget == 0 && ctx.useEarlyZ)
            {
                gpuState_.set_depth_write<true>();
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            }
            else
            {
                glClear(GL_COLOR_BUFFER_BIT);
            }
        }
        static void exec_clear_pass_thunk(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            ctx.r.exec_clear_pass(pass, ctx);
        }

        // Phase 1 of Early-Z + Hi-Z ONLY depends on (HasSpec, IsDirect) — NEVER on SHADOW/OPACITY bits!
        // Outlining Phase 1 cuts 16 redundant 8 KB copies down to 4 exact instantiations (~96 KB WASM saved).
        template <bool HasSpec, bool IsDirect>
        [[gnu::noinline]] u32 exec_earlyz_phase1_opaque(
            const PassContext &ctx,
            u32 startIdx,
            u32 spanLen,
            const u32 *spanCmdIdx,
            u32 visWords,
            float invMaxZ
        ) noexcept
        {
            constexpr u8 kPhase1Caps = HasSpec ? RENDER_CAP_SPEC : 0u;
            if (earlyzVisTransMask_.capacity() < visWords) [[unlikely]] {
                earlyzVisTransMask_.ensure_zeroed(visWords);
            }
            std::memset(earlyzVisTransMask_.data(), 0, static_cast<usize>(visWords) * sizeof(u64));

            gpuState_.set_blend<false>();
            gpuState_.set_depth_test<true>();
            gpuState_.set_depth_write<true>();
            begin_batch_pass<true>(ctx.width, ctx.height, invMaxZ);
            u32 transparentCount = 0u;

            bool usedBarrier = false;
            if constexpr (IsDirect)
            {
                constexpr u32 kBarrierMinCmds = 512u;
                if (spanLen >= kBarrierMinCmds && spanLen <= TileZBarrier16k::kMaxLayers) [[unlikely]]
                {
                    auto &bc = tileZBarrierCache_;
                    const u64 rTok = ctx.pos.regime_token();
                    const u32 tEp  = ctx.pos.topology_epoch();
                    const u32 sEp  = ctx.pos.specs().epoch();
                    const u32 uEp  = ctx.pos.units().epoch();
                    const u32 curGen = ctx.state.generation;
                    const u32 n    = startIdx + spanLen;

                    const auto update_zrank = [&](u32 zRank) noexcept {
                        const u32 ci = (n - 1u) - zRank;
                        const QuadMeta m = ctx.qp.meta[ci];
                        const Vec4f r4 = ctx.qp.rect4[ci];
                        if (__builtin_expect(m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f, 0)) {
                            bc.barrier.update_layer(zRank, Spatial<256>{}, Spatial<256>{});
                            return;
                        }
                        const u8 fl = ctx.qp.flags[ci];
                        const bool isOpaque   = (fl & QCMD_OPAQUE) != 0u;
                        const bool canCpuCull = (m.renderMode != QUAD_MODE_TEXT) && ((fl & QCMD_HAS_UNITS) == 0u);
                        if (!canCpuCull) {
                            bc.barrier.update_layer(
                                zRank, Spatial<256>(~0ULL, ~0ULL, ~0ULL, ~0ULL), Spatial<256>{});
                            return;
                        }
                        float padPx = 0.0f;
                        if constexpr (HasSpec) {
                            if (!isOpaque && (fl & QCMD_HAS_SPEC) != 0u) {
                                padPx = static_cast<float>(ctx.pos.specs().at<false>(m.slot).padPx) * currentUnitScale_;
                            }
                        }
                        float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                        float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                        compute_quad_outer_and_inner(r4, ctx.qp.xform4[ci], padPx, isOpaque,
                                                     ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                        bc.barrier.update_layer_aabb(zRank, ox0, oy0, ox1, oy1, isOpaque, ix0, iy0, ix1, iy1);
                    };

                    const bool contiguousStep = (curGen == bc.lastGen) || (curGen == bc.lastGen + 1u);
                    const bool sameTopo =
                        bc.barrier.is_allocated() && contiguousStep &&
                        bc.posPtr == static_cast<const void*>(&ctx.pos) && bc.regimeToken == rTok &&
                        bc.topoEpoch == tEp && bc.specsEpoch == sEp && bc.unitsEpoch == uEp &&
                        bc.width == ctx.width && bc.height == ctx.height &&
                        bc.startIdx == startIdx && bc.spanLen == spanLen;
                    if (!sameTopo)
                    {
                        bc.barrier.reset(static_cast<float>(ctx.width), static_cast<float>(ctx.height), spanLen);
                        for (u32 zr = 0u; zr < spanLen; ++zr)
                        {
                            update_zrank(zr);
                        }
                        bc.posPtr = static_cast<const void*>(&ctx.pos); bc.regimeToken = rTok; bc.topoEpoch = tEp;
                        bc.specsEpoch = sEp; bc.unitsEpoch = uEp; bc.lastGen = curGen;
                        bc.width = ctx.width; bc.height = ctx.height;
                        bc.startIdx = startIdx; bc.spanLen = spanLen;
                    }
                    else if (curGen != bc.lastGen)
                    {
                        // SSOT: derive zRank = (n - 1) - ctx.qs.cmd_index_of(slot) directly (0 duplicate slotToZRank!)
                        ((ctx.state.dirtyTransformBB | ctx.state.dirtyOpacityBB) & ctx.qs.emitted_bb()).for_each_active([&](u32 slot) noexcept {
                            const u32 ci = ctx.qs.cmd_index_of(slot);
                            if (ci >= startIdx && ci < n) update_zrank((n - 1u) - ci);
                        });
                        bc.lastGen = curGen;
                    }

                    // O(visible) Front-to-Back pass via RadixMask hardware pop_lsb (0 scan of hidden layers!)
                    bc.barrier.visible_layers().for_each_active([&](u32 zr) noexcept {
                        const u32 ci = (n - 1u) - zr;
                        if ((ctx.qp.flags[ci] & QCMD_OPAQUE) != 0u)
                        {
                            push_render_command<kPhase1Caps>(
                                ctx.pos, ctx.qp, ci, glyphAtlasTex_, whiteTex_, ci);
                        }
                        else
                        {
                            const u32 rel = ci - startIdx;
                            earlyzVisTransMask_[rel >> 6u] |= (1ULL << (rel & 63u));
                            ++transparentCount;
                        }
                    });
                    usedBarrier = true;
                }
            }

            if (!usedBarrier)
            {
                SpatialOcclusionGrid occGrid;
                occGrid.reset(static_cast<float>(ctx.width), static_cast<float>(ctx.height));
                // PHASE 1: SINGLE FRONT-TO-BACK SWEEP (128x64 SIMD128 HI-Z + OPAQUE EARLY-Z)
                for (i32 k = static_cast<i32>(spanLen) - 1; k >= 0; --k)
                {
                    if (occGrid.is_all_occluded()) break;
                    const u32 uk = static_cast<u32>(k);
                    const u32 ci = IsDirect ? (startIdx + uk) : spanCmdIdx[uk];
                    const QuadMeta m = ctx.qp.meta[ci];
                    const Vec4f r4 = ctx.qp.rect4[ci];
                    if (__builtin_expect(m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f, 0)) continue;

                    const u8 fl = ctx.qp.flags[ci];
                    const bool isOpaque = (fl & QCMD_OPAQUE) != 0u;
                    const bool canCpuCull = (m.renderMode != QUAD_MODE_TEXT) && ((fl & QCMD_HAS_UNITS) == 0u);
                    const bool hasOcc = occGrid.has_any_occluder();
                    float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                    if (isOpaque || (canCpuCull && hasOcc))
                    {
                        float padPx = 0.0f;
                        if constexpr (HasSpec)
                        {
                            if (!isOpaque && (fl & QCMD_HAS_SPEC) != 0u)
                            {
                                padPx = static_cast<float>(ctx.pos.specs().at<false>(m.slot).padPx) * currentUnitScale_;
                            }
                        }
                        float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                        compute_quad_outer_and_inner(r4, ctx.qp.xform4[ci], padPx, isOpaque,
                                                     ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                        if (canCpuCull && hasOcc && !occGrid.is_any_visible(ox0, oy0, ox1, oy1))
                        {
                            continue;
                        }
                    }
                    if (isOpaque)
                    {
                        push_render_command<kPhase1Caps>(
                            ctx.pos, ctx.qp, ci,
                            glyphAtlasTex_, whiteTex_, IsDirect ? ci : uk);
                        occGrid.cover_inner(ix0, iy0, ix1, iy1);
                    }
                    else
                    {
                        earlyzVisTransMask_[uk >> 6u] |= (1ULL << (uk & 63u));
                        ++transparentCount;
                    }
                }
            }
            flush_batch_pass(whiteTex_);
            return transparentCount;
        }

        template <u8 Caps, bool IsDirect>
        inline void exec_earlyz_hiz_pass(
            const PassContext &ctx,
            u32 startIdx,
            u32 spanLen,
            const u32 *spanCmdIdx
        ) noexcept
        {
            if (spanLen == 0u) return;
            const u32 visWords = (spanLen + 63u) >> 6u;
            const float invMaxZ = 1.98f / static_cast<float>((IsDirect ? (startIdx + spanLen) : spanLen) + 2u);
            const u32 transparentCount = exec_earlyz_phase1_opaque<(Caps & RENDER_CAP_SPEC) != 0u, IsDirect>(
                ctx, startIdx, spanLen, spanCmdIdx, visWords, invMaxZ);

            // PHASE 2: SURVIVING VISIBLE TRANSPARENT BACK-TO-FRONT (pop_lsb + GPU HI-Z!)
            if (transparentCount > 0u)
            {
                gpuState_.set_blend<true>();
                gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                gpuState_.set_depth_write<false>();
                begin_batch_pass<false>(ctx.width, ctx.height, invMaxZ);
                for (u32 w = 0u; w < visWords; ++w)
                {
                    u64 bits = earlyzVisTransMask_[w];
                    const u32 base = w << 6u;
                    while (bits != 0ULL)
                    {
                        const u32 uk = base + static_cast<u32>(__builtin_ctzll(bits));
                        bits &= (bits - 1ULL);
                        const u32 ci = IsDirect ? (startIdx + uk) : spanCmdIdx[uk];
                        push_render_command<Caps>(
                            ctx.pos, ctx.qp, ci,
                            glyphAtlasTex_, whiteTex_, IsDirect ? ci : uk);
                    }
                }
                flush_batch_pass(whiteTex_);
            }

            gpuState_.set_depth_test<false>();
            gpuState_.set_depth_write<true>();
            gpuState_.discard_depth_attachment(ctx.primaryFbo);
        }

        // Cold-Split Z-Ordered Central Projection Span Executor (single shared cold function via thunk:
        // eliminates 7/8 redundant 6.2 KB copies while preserving exact Caps specialization per draw!).
        using PushProjCmdFn = void (*)(Impl&, const PassContext&, const QuadPlanes&, u32) noexcept;
        template <u8 Caps>
        static void push_proj_cmd_thunk(Impl& self, const PassContext& ctx, const QuadPlanes& qp, u32 ci) noexcept
        {
            self.push_render_command<Caps>(ctx.pos, qp, ci, self.glyphAtlasTex_, self.whiteTex_);
        }

        [[gnu::noinline]] void exec_projected_span(
            Span<timeline::runtime::RenderPass> span,
            const PassContext &ctx,
            bool scissored,
            PushProjCmdFn pushCmdFn
        ) noexcept
        {
#if defined(STOCKCUT_HAS_GLES3)
            // Uses per-Render projCmdList_ & projRecs_ (0 static globals!)

            // 1. Collect span command indices in exact ascending Z-order (unbounded dynamic arena)
            u32 listCount = 0u;
            auto pushCmd = [&](u32 ci) noexcept {
                if (listCount >= projCmdList_.capacity()) [[unlikely]] {
                    projCmdList_.ensure_zeroed(listCount + 64u);
                }
                projCmdList_[listCount++] = ci;
            };
            if (__builtin_expect(ctx.slotCmdBuckets == nullptr, 1))
            {
                const u32 n = ctx.commandCount;
                u32 ci = 0u;
                if (!scissored && ctx.rootFoldedIntoClear && n > 0u) ci = 1u;
                for (; ci < n; ++ci) pushCmd(ci);
            }
            else
            {
                if (!scissored && !ctx.rootFoldedIntoClear && targetStack_.empty() &&
                    span.begin() == (ctx.plan.passes.data() + 1) &&
                    ctx.commandCount > 0u && ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                {
                    pushCmd(0u);
                }
                for (const timeline::runtime::RenderPass *p = span.begin(), *const end = span.end(); p != end; ++p)
                {
                    ctx.slotCmdBuckets->for_each_in_slot<true>(p->slot, [&](u32 cIdx) { pushCmd(cIdx); });
                }
            }
            if (listCount == 0u) return;

            const float stageW = static_cast<float>(ctx.width);
            const float stageH = static_cast<float>(ctx.height);
            const auto& specs  = ctx.pos.specs();
            u32 projCount = 0u;
            u32 firstUnifiedPos = INVALID_U32;
            bool hasInFront = false;

            // 2. Identify projected commands + capture true full-resolution bitmaps ONCE per complex object
            for (u32 k = 0u; k < listCount; ++k)
            {
                const u32 ci = projCmdList_[k];
                const QuadMeta m = ctx.qp.meta[ci];
                const Vec4f r4 = ctx.qp.rect4[ci];
                if (m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f) continue;
                const u8 fl = ctx.qp.flags[ci];
                if ((fl & QCMD_HAS_SPEC) == 0u) continue;
                const Spec& sp = specs.at<false>(m.slot);
                if (!sp.has_project() || (sp.flags & spec_f::CANCEL) != 0u) continue;

                effect_registry::Proj proj;
                if (!read_surface_proj(sp, stageW, stageH, ctx.scaleX, ctx.scaleY, proj)) continue;

                if (projCount >= projRecs_.capacity()) [[unlikely]] {
                    projRecs_.ensure_zeroed(projCount + 16u);
                }
                ProjRec& rec = projRecs_[projCount];
                rec.listPos   = k;
                rec.cmdIdx    = ci;
                rec.capRtIdx  = INVALID_U32;
                rec.proj      = proj;
                rec.layerMode = proj.layerMode;
                rec.slot      = m.slot;

                const u32 texId = ctx.qp.texIds[ci];
                const bool isPlainTex = (m.renderMode == QUAD_MODE_TEXTURE) && (texId != 0u) &&
                                        ((fl & (QCMD_HAS_SURFACE | QCMD_HAS_UNITS)) == 0u) &&
                                        !sp.has_shader();
                const bool isPlainColor = (m.renderMode == QUAD_MODE_COLOR) &&
                                          ((fl & (QCMD_HAS_SURFACE | QCMD_HAS_UNITS)) == 0u) &&
                                          !sp.has_shader();
                if (isPlainTex)
                {
                    rec.bitmapTex    = texId;
                    rec.srcRect      = r4;
                    rec.srcXform     = ctx.qp.xform4[ci];
                    rec.srcAlpha     = ctx.qp.color4[ci].w;
                    rec.blitCaptured = 0u;
                }
                else if (isPlainColor)
                {
                    // Tiny 4x4 premultiplied solid-color RT (0 draw calls, exact color, full resolution on proj quad!)
                    const Vec4f c4 = ctx.qp.color4[ci];
                    const u32 rtIdx = acquire_group_rt(4u, 4u);
                    const PassRenderTarget& prt = groupRtPool_[rtIdx];
                    gpuState_.bind_framebuffer(prt.fbo, 4u, 4u);
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();
                    glClearColor(c4.x, c4.y, c4.z, c4.w);
                    glClear(GL_COLOR_BUFFER_BIT);
                    rec.capRtIdx     = rtIdx;
                    rec.bitmapTex    = prt.tex;
                    rec.srcRect      = r4;
                    rec.srcXform     = ctx.qp.xform4[ci];
                    rec.srcAlpha     = 1.0f;
                    rec.blitCaptured = 0u;
                }
                else
                {
                    // Complex object (Text / FlowText / CSS Surface / Mask / Clip-Path / Units / CSS Filter):
                    // Capture its exact 100%-resolution rendered bitmap ONCE and reuse for BOTH projection & real draw!
                    float padPx = static_cast<float>(sp.padPx) * currentUnitScale_;
                    if ((fl & QCMD_HAS_SURFACE) != 0u)
                    {
                        if (const Surface* sf = ctx.pos.find_surface(m.slot))
                        {
                            float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                            compute_surface_shadow_pad(*sf, pL, pT, pR, pB, currentUnitScale_);
                            padPx = max(padPx, max(max(pL, pR), max(pT, pB)));
                        }
                    }
                    const bool isText = (m.renderMode == QUAD_MODE_TEXT);
                    const Vec4f xf = ctx.qp.xform4[ci];
                    float capX = 0.0f, capY = 0.0f;
                    u32 capW = 1u, capH = 1u;
                    if (isText)
                    {
                        float bx0 = r4.x, by0 = r4.y, bw = r4.z, bh = r4.w;
                        if ((fl & QCMD_FLOW_TEXT) != 0u)
                        {
                            if (const auto* fs = ctx.pos.flows().get_slot(m.slot))
                            {
                                const float fw = max(bw, fs->resolvedBoxW);
                                const float fh = max(bh, fs->resolvedBoxH);
                                bx0 = (r4.x + r4.z * 0.5f) - fw * 0.5f;
                                by0 = (r4.y + r4.w * 0.5f) - fh * 0.5f;
                                bw = fw; bh = fh;
                            }
                        }
                        else if (m.glyphSlot <= MAX_GLYPH_CACHE_SLOTS)
                        {
                            const GlyphRun& run = glyphCachePtr_[m.glyphSlot];
                            if (!run.hasExplicitWidth && run.maxLineWidth > 0.0f)
                            {
                                const float ox = r4.x + run.anchorX * r4.z;
                                bx0 = ox - run.anchorX * run.maxLineWidth;
                                bw  = run.maxLineWidth;
                            }
                            if (!run.hasExplicitHeight && run.totalLinesH > 0.0f)
                            {
                                const float oy = r4.y + run.anchorY * r4.w;
                                by0 = oy - run.anchorY * run.totalLinesH;
                                bh  = run.totalLinesH;
                            }
                        }
                        const float textPad = max(padPx, 36.0f);
                        float ox0 = bx0, oy0 = by0, ox1 = bx0 + bw, oy1 = by0 + bh;
                        if (xf.z != 0.0f)
                        {
                            const float px = bx0 + bw * 0.5f, py = by0 + bh * 0.5f;
                            const float rad = std::sqrt(bw * bw + bh * bh) * 0.5f;
                            ox0 = px - rad; oy0 = py - rad; ox1 = px + rad; oy1 = py + rad;
                        }
                        capX = std::floor(ox0 - textPad);
                        capY = std::floor(oy0 - textPad);
                        capW = clamp<u32>(static_cast<u32>(std::ceil(ox1 + textPad) - capX), 1u, 4096u);
                        capH = clamp<u32>(static_cast<u32>(std::ceil(oy1 + textPad) - capY), 1u, 4096u);
                    }
                    else
                    {
                        const float haloF = std::ceil(padPx + 2.0f);
                        capX = r4.x - haloF;
                        capY = r4.y - haloF;
                        capW = clamp<u32>(static_cast<u32>(std::ceil(r4.z) + haloF * 2.0f), 1u, 4096u);
                        capH = clamp<u32>(static_cast<u32>(std::ceil(r4.w) + haloF * 2.0f), 1u, 4096u);
                    }

                    const u32 rtIdx = acquire_group_rt(capW, capH);
                    const PassRenderTarget& prt = groupRtPool_[rtIdx];
                    const RenderSurfaceFrame capFrame = make_surface_frame(
                        prt.fbo, 0u, prt.tex, 0u, rtIdx, INVALID_U32, capW, capH, capX, capY);
                    targetStack_.push(capFrame);

                    gpuState_.bind_texture<0>(0);
                    for (u32 du = 0u; du < MAX_DYN_TEX_SLOTS; ++du)
                    {
                        gpuState_.bind_texture_dynamic(4u + du, whiteTex_);
                    }
                    gpuState_.bind_framebuffer(prt.fbo, capW, capH);
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    gpuState_.set_blend<true>();
                    gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(capW, capH, 0.0f);

                    if (isText)
                    {
                        pushCmdFn(*this, ctx, ctx.qp, ci);
                        rec.srcRect  = Vec4f{ capX, capY, static_cast<float>(capW), static_cast<float>(capH) };
                        rec.srcXform = Vec4f{ capX + static_cast<float>(capW) * 0.5f, capY + static_cast<float>(capH) * 0.5f, 0.0f, 0.0f };
                    }
                    else
                    {
                        // Capture unrotated in tight local box, preserving exact original pivot & rotation for both real & projected draw!
                        Vec4f    tmpRect  = r4;
                        Vec4f    tmpXform = Vec4f{ xf.x, xf.y, 0.0f, 0.0f };
                        Vec4f    tmpColor = ctx.qp.color4[ci];
                        QuadMeta tmpMeta  = m;
                        u8       tmpFlags = fl;
                        u32      tmpTex   = texId;
                        const QuadPlanes tmpQp{ &tmpRect, &tmpXform, &tmpColor, &tmpMeta, &tmpFlags, &tmpTex };
                        pushCmdFn(*this, ctx, tmpQp, 0u);
                        rec.srcRect  = Vec4f{ capX, capY, static_cast<float>(capW), static_cast<float>(capH) };
                        rec.srcXform = xf;
                    }
                    flush_batch_pass(whiteTex_);
                    (void)targetStack_.pop();

                    rec.capRtIdx     = rtIdx;
                    rec.bitmapTex    = prt.tex;
                    rec.srcAlpha     = 1.0f;
                    rec.blitCaptured = 1u;
                }

                if (!rec.proj.transform(rec.srcRect, rec.srcXform, rec.projRect, rec.projXform))
                {
                    if (rec.capRtIdx != INVALID_U32) release_group_rt(rec.capRtIdx);
                    continue;
                }
                if (rec.layerMode == 0u && firstUnifiedPos == INVALID_U32) firstUnifiedPos = k;
                if (rec.layerMode == 2u) hasInFront = true;
                ++projCount;
            }

            // 3. Rebind primary target and execute exact Z-Ordered Scene + Projection Planes
            gpuState_.bind_framebuffer(ctx.primaryFbo, ctx.width, ctx.height);
            if (scissored)
            {
                gpuState_.set_scissor<true>();
                glScissor(static_cast<GLint>(ctx.frameDirty.scissorX),
                          static_cast<GLint>(ctx.frameDirty.scissorY),
                          static_cast<GLsizei>(ctx.frameDirty.scissorW),
                          static_cast<GLsizei>(ctx.frameDirty.scissorH));
            }
            else
            {
                gpuState_.set_scissor<false>();
            }
            gpuState_.set_depth_test<false>();
            gpuState_.set_blend<true>();
            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);

            auto emitProjectionRec = [&](const ProjRec& rec) noexcept {
                // Invariant: ProjRec was pushed only after QCMD_HAS_SPEC proved specs.at<false>(rec.slot) exists.
                const Spec& sp = specs.at<false>(rec.slot);
                execute_item_proj_spec(
                    sp, rec.slot, rec.bitmapTex, rec.proj,
                    rec.projRect, rec.projXform, rec.srcAlpha, whiteTex_);
            };

            u32 projCursor = 0u;
            for (u32 k = 0u; k < listCount; ++k)
            {
                // Unified Projection Plane (mode == 0, B >= 0): drawn right ABOVE prior backgrounds and BELOW
                // all projected objects, strictly preserving ascending Z-order across all projected objects!
                if (k == firstUnifiedPos)
                {
                    flush_batch_pass(whiteTex_);
                    for (u32 pi = 0u; pi < projCount; ++pi)
                    {
                        if (projRecs_[pi].layerMode == 0u) emitProjectionRec(projRecs_[pi]);
                    }
                    gpuState_.set_blend<true>();
                    gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);
                }

                const ProjRec* curRec = nullptr;
                if (projCursor < projCount && projRecs_[projCursor].listPos == k)
                {
                    curRec = &projRecs_[projCursor++];
                    if (curRec->layerMode == 1u)
                    {
                        // BehindSelf mode: emit this object's projection immediately behind itself
                        flush_batch_pass(whiteTex_);
                        emitProjectionRec(*curRec);
                        gpuState_.set_blend<true>();
                        gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                        begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);
                    }
                }

                // Draw real object in exact ascending Z-order (reuse captured bitmap directly -> 0 double-render!)
                if (curRec && curRec->blitCaptured != 0u)
                {
                    const Spec& sp = specs.at<false>(curRec->slot);
                    const bool hwB = sp.hw_blend();
                    if (hwB) apply_blend(sp.blend(), whiteTex_);
                    push_batch_quad(
                        curRec->srcRect.x, curRec->srcRect.y, curRec->srcRect.z, curRec->srcRect.w,
                        curRec->srcXform.x, curRec->srcXform.y, curRec->srcXform.z,
                        1.0f, 1.0f, 1.0f, 1.0f,
                        curRec->bitmapTex, static_cast<float>(QUAD_MODE_TEXTURE), 0u,
                        0.0f, 1.0f, 1.0f, 0.0f,
                        whiteTex_);
                    if (hwB) apply_blend(Blend::Normal, whiteTex_);
                }
                else
                {
                    pushCmdFn(*this, ctx, ctx.qp, projCmdList_[k]);
                }
            }
            flush_batch_pass(whiteTex_);

            // Front Projection Plane (B < 0 or layerMode == 2): drawn in exact ascending Z-order ON TOP
            if (hasInFront)
            {
                for (u32 pi = 0u; pi < projCount; ++pi)
                {
                    if (projRecs_[pi].layerMode == 2u) emitProjectionRec(projRecs_[pi]);
                }
            }

            // 4. Release pooled full-res capture RTs
            for (u32 pi = 0u; pi < projCount; ++pi)
            {
                if (projRecs_[pi].capRtIdx != INVALID_U32) release_group_rt(projRecs_[pi].capRtIdx);
            }
#else
            (void)span; (void)ctx; (void)scissored; (void)pushCmdFn;
#endif
        }

        
        template <bool Scissored, u8 Caps>
        inline void exec_direct_draw_span(Span<timeline::runtime::RenderPass> span, const PassContext &ctx) noexcept
        {
            if constexpr ((Caps & RENDER_CAP_SPEC) != 0u)
            {
                if (__builtin_expect((ctx.streamCapsMask & QCMD_HAS_PROJ) != 0u, 0))
                {
                    exec_projected_span(span, ctx, Scissored, &push_proj_cmd_thunk<Caps>);
                    return;
                }
            }
            gpuState_.bind_framebuffer(ctx.primaryFbo, ctx.width, ctx.height);
            if constexpr (Scissored)
            {
                gpuState_.set_scissor<true>();
                glScissor(static_cast<GLint>(ctx.frameDirty.scissorX),
                          static_cast<GLint>(ctx.frameDirty.scissorY),
                          static_cast<GLsizei>(ctx.frameDirty.scissorW),
                          static_cast<GLsizei>(ctx.frameDirty.scissorH));
            }
            else
            {
                gpuState_.set_scissor<false>();
            }

            if constexpr (!Scissored)
            {
                if (ctx.useEarlyZ)
                {
                    if (__builtin_expect(ctx.slotCmdBuckets == nullptr, 1))
                    {
                        const u32 startIdx = ctx.rootFoldedIntoClear ? 1u : 0u;
                        const u32 n = ctx.commandCount;
                        if (n > startIdx) exec_earlyz_hiz_pass<Caps, true>(ctx, startIdx, n - startIdx, nullptr);
                        return;
                    }
                    if (earlyzSpanCmdIdx_.capacity() < ctx.commandCount + 1u) [[unlikely]] {
                        earlyzSpanCmdIdx_.ensure_zeroed(ctx.commandCount + 1u);
                    }
                    u32 spanN = 0u;
                    if (!ctx.rootFoldedIntoClear &&
                        span.begin() == (ctx.plan.passes.data() + 1) &&
                        ctx.commandCount > 0u &&
                        ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                    {
                        earlyzSpanCmdIdx_[spanN++] = 0u;
                    }
                    for (const timeline::runtime::RenderPass *p = span.begin(), *const end = span.end(); p != end; ++p)
                    {
                        ctx.slotCmdBuckets->for_each_in_slot<true>(p->slot, [&](u32 cIdx) {
                            earlyzSpanCmdIdx_[spanN++] = cIdx;
                        });
                    }
                    exec_earlyz_hiz_pass<Caps, false>(ctx, 0u, spanN, earlyzSpanCmdIdx_.data());
                    return;
                }
            }

            gpuState_.set_depth_test<false>();
            gpuState_.set_blend<true>();
            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);

            if (__builtin_expect(ctx.slotCmdBuckets == nullptr, 1))
            {
                const u32 n = ctx.commandCount;
                u32 ci = 0u;
                if constexpr (!Scissored)
                {
                    if (ctx.rootFoldedIntoClear && n > 0u)
                        ci = 1u;
                }
                if constexpr (!Scissored && Caps == RENDER_CAP_NONE)
                {
                    const u32 spanN = (n > ci) ? (n - ci) : 0u;
                    const bool canRetain =
                        targetStack_.empty() &&
                        ((ctx.streamCapsMask & QCMD_NO_PULL) == 0u) &&
                        (spanN > 0u) &&
                        (spanN <= render::MAX_INSTANCED_QUADS);
                    if (__builtin_expect(canRetain, 1))
                    {
                        const u64 sigLo = (static_cast<u64>(ctx.qs.topo_gen()) << 32u) | static_cast<u64>(mediaEpoch_);
                        const u64 sigHi = (static_cast<u64>(ci) << 32u) | static_cast<u64>(n);
                        if (__builtin_expect(instanced_batch().is_retained(sigLo, sigHi), 1))
                        {
                            // P1-2: If any dirty quad crosses deep-zoom >8x, rebuild via push_quad with fresh unclipped UVs!
                            bool needDeepZoomRebuild = false;
                            const auto dirtyEmitted = ctx.state.dirtyBB & ctx.qs.emitted_bb();
                            dirtyEmitted.for_each_active([&](u32 slot) noexcept {
                                const u32 qIdx = ctx.qs.cmd_index_of(slot);
                                if (qIdx < ci) return;
                                const Vec4f& r4 = ctx.qp.rect4[qIdx];
                                if (ctx.qp.xform4[qIdx].z == 0.0f && r4.z > 0.0f && r4.w > 0.0f &&
                                    ((__builtin_fabsf(r4.x * batchInvW_) > 7.99f) | (__builtin_fabsf(r4.y * batchInvH_) > 7.99f) |
                                     (r4.z * batchInvW_ > 7.99f) | (r4.w * batchInvH_ > 7.99f)))
                                {
                                    needDeepZoomRebuild = true;
                                }
                            });
                            if (!needDeepZoomRebuild) [[likely]]
                            {
                                // True O(dirty) CPU + O(dirtyChunks) Coalesced Bitboard VBO Upload (0 full loop, 0 realloc!)
                                render::Quad *const dst = instanced_batch().staging_data();
                                u64 dirtyChunks = 0ULL;
                                dirtyEmitted.for_each_active([&](u32 slot) noexcept {
                                    const u32 qIdx = ctx.qs.cmd_index_of(slot);
                                    assert(qIdx < n);
                                    if (qIdx < ci) return;
                                    const u32 instIdx = qIdx - ci;
                                    dirtyChunks |= (1ULL << (instIdx >> render::Batch<>::kChunkShift));
                                    if ((ctx.qp.flags[qIdx] & QFLAG_PURE_BOX) != 0u) [[likely]] {
                                        dst[instIdx].patch_rect_pivot_v4(ctx.qp.rect4[qIdx], ctx.qp.xform4[qIdx], batchInvW_, batchInvH_);
                                    } else {
                                        dst[instIdx].patch_geom_color_v4(ctx.qp.rect4[qIdx], ctx.qp.xform4[qIdx], ctx.qp.color4[qIdx], batchInvW_, batchInvH_);
                                    }
                                });
                                instanced_batch().mark_dirty_chunks(dirtyChunks);
                                gpuState_.use_program(currentBatchProgram_);
                                for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t) {
                                    gpuState_.bind_texture_array_dynamic(t, get_tex_array_handle(t));
                                }
                                const u32 dynCnt = instanced_batch().dyn_tex_count();
                                for (u32 i = 0u; i < MAX_DYN_TEX_SLOTS; ++i) {
                                    const GLuint dTex = (i < dynCnt) ? instanced_batch().dyn_tex(i) : whiteTex_;
                                    assert(dTex != 0u);
                                    gpuState_.bind_texture_dynamic(4u + i, dTex);
                                }
                                gpuState_.bind_vao(instanced_batch().current_vao());
                                instanced_batch().flush_retained();
                                boundTexCount_ = 0u;
                                return;
                            }
                            instanced_batch().clear_retained();
                        }
                        bool anyDeepZoom = false;
                        for (; ci < n; ++ci)
                        {
                            if (ci + 4u < n) [[likely]] {
                                __builtin_prefetch(&ctx.qp.rect4[ci + 4u], 0, 1);
                                __builtin_prefetch(&ctx.qp.color4[ci + 4u], 0, 1);
                            }
                            const Vec4f& r4 = ctx.qp.rect4[ci];
                            if (ctx.qp.xform4[ci].z == 0.0f && r4.z > 0.0f && r4.w > 0.0f &&
                                ((__builtin_fabsf(r4.x * batchInvW_) > 7.99f) | (__builtin_fabsf(r4.y * batchInvH_) > 7.99f) |
                                 (r4.z * batchInvW_ > 7.99f) | (r4.w * batchInvH_ > 7.99f)))
                            {
                                anyDeepZoom = true;
                            }
                            push_render_command<RENDER_CAP_NONE>(ctx.pos, ctx.qp, ci, glyphAtlasTex_, whiteTex_);
                        }
                        if (!anyDeepZoom && instanced_batch().count() == spanN)
                        {
                            instanced_batch().retain(sigLo, sigHi, spanN, boundTextures_.data(), boundTexCount_);
                        }
                        else
                        {
                            instanced_batch().clear_retained();
                        }
                        flush_batch_pass(whiteTex_);
                        return;
                    }
                }
                // Phase 3B: Persistent 1:1 Regime Atlas Memoization for Static Z-Islands (e.g. video z=0 + 15 static UI layers z=1..15 -> 1 Quad!)
                if constexpr (!Scissored)
                {
                    const u64 islandWord = ctx.pos.current_static_islands();
                    // P1-5: Skip Regime Atlas while animated passthrough <div> groups mutate child rects dynamically
                    if (islandWord != Regime<>::kEmptyIslands && targetStack_.empty() &&
                        ctx.pos.scopes().hasAnyDynamicGroup == 0u && n >= 2u)
                    {
                        u32 islCmdLo[2] = { INVALID_U32, INVALID_U32 };
                        u32 islCmdHi[2] = { INVALID_U32, INVALID_U32 };
                        for (u32 ii = 0u; ii < 2u; ++ii)
                        {
                            const u16 zLo = Regime<>::island_z_lo(islandWord, ii);
                            const u16 zHi = Regime<>::island_z_hi(islandWord, ii);
                            if (zLo == 0xFFFFu || zHi <= zLo) continue;
                            u32 lo = INVALID_U32, hi = 0u, cnt = 0u;
                            bool contiguous = true;
                            for (u32 k = ci; k < n; ++k)
                            {
                                const u16 sl = ctx.qp.meta[k].slot;
                                if (sl == ROOT_SLOT_SENTINEL) continue;
                                const u32 rk = static_cast<u32>(ctx.pos.slot_to_z_rank(sl));
                                if (rk >= zLo && rk <= zHi)
                                {
                                    if (lo == INVALID_U32) lo = k;
                                    else if (k != hi + 1u) { contiguous = false; break; }
                                    hi = k;
                                    ++cnt;
                                }
                            }
                            if (contiguous && cnt >= 2u && lo != INVALID_U32)
                            {
                                islCmdLo[ii] = lo;
                                islCmdHi[ii] = hi;
                            }
                        }
                        if (islCmdLo[0] != INVALID_U32 || islCmdLo[1] != INVALID_U32)
                        {
                            const u32 curRegTopo = ctx.pos.current_regime().topoId;
                            for (; ci < n; )
                            {
                                u32 matchIsl = INVALID_U32;
                                if (ci == islCmdLo[0]) matchIsl = 0u;
                                else if (ci == islCmdLo[1]) matchIsl = 1u;
                                if (matchIsl != INVALID_U32)
                                {
                                    const u32 lo = islCmdLo[matchIsl];
                                    const u32 hi = islCmdHi[matchIsl];
                                    float ax0 = static_cast<float>(ctx.width), ay0 = static_cast<float>(ctx.height);
                                    float ax1 = 0.0f, ay1 = 0.0f;
                                    Key islHash = hash_mix64(
                                        (static_cast<u64>(curRegTopo) << 32u) | (static_cast<u64>(lo) << 16u) | hi,
                                        (static_cast<u64>(ctx.width) << 32u) | static_cast<u64>(ctx.height));
                                    islHash = hash_mix64(islHash, static_cast<u64>(mediaEpoch_));
                                    bool boundsOk = true;
                                    for (u32 k = lo; k <= hi; ++k)
                                    {
                                        if (ctx.qp.meta[k].visible == 0u) continue;
                                        const Vec4f& rk4 = ctx.qp.rect4[k];
                                        const Vec4f& xk4 = ctx.qp.xform4[k];
                                        float padPx = 2.0f;
                                        if ((ctx.qp.flags[k] & QCMD_HAS_SURFACE) != 0u)
                                        {
                                            if (const Surface* sf = ctx.pos.find_surface(ctx.qp.meta[k].slot))
                                            {
                                                float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                                                compute_surface_shadow_pad(*sf, pL, pT, pR, pB, currentUnitScale_);
                                                padPx = max(padPx, max(max(pL, pR), max(pT, pB)) + 2.0f);
                                            }
                                        }
                                        // P0-5: Include text glyph overflow pad so descenders/italic overhang never clip at atlas border
                                        if (ctx.qp.meta[k].opCode == CMD_DRAW_TEXT)
                                        {
                                            padPx = max(padPx, max(32.0f * currentUnitScale_, rk4.w * 0.12f));
                                        }
                                        float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f, ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                                        compute_quad_outer_and_inner(rk4, xk4, padPx, false, ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                                        ax0 = min(ax0, ox0); ay0 = min(ay0, oy0);
                                        ax1 = max(ax1, ox1); ay1 = max(ay1, oy1);
                                        const u64 geomHash = hash_mix64(
                                            (static_cast<u64>(std::bit_cast<u32>(rk4.x)) << 32u) | std::bit_cast<u32>(rk4.y),
                                            (static_cast<u64>(std::bit_cast<u32>(rk4.z)) << 32u) | std::bit_cast<u32>(rk4.w)) ^
                                            hash_mix64(
                                            (static_cast<u64>(std::bit_cast<u32>(xk4.x)) << 32u) | std::bit_cast<u32>(xk4.y),
                                            (static_cast<u64>(std::bit_cast<u32>(xk4.z)) << 32u) | std::bit_cast<u32>(xk4.w));
                                        islHash = hash_mix64(islHash, ctx.pos.slot_leaf_hash(ctx.qp.meta[k].slot) ^ (static_cast<u64>(ctx.qp.texIds[k]) << 32u) ^ geomHash);
                                    }
                                    const i32 px0 = clamp<i32>(static_cast<i32>(std::floor(ax0)), 0, static_cast<i32>(ctx.width));
                                    const i32 py0 = clamp<i32>(static_cast<i32>(std::floor(ay0)), 0, static_cast<i32>(ctx.height));
                                    const i32 px1 = clamp<i32>(static_cast<i32>(std::ceil(ax1)),  0, static_cast<i32>(ctx.width));
                                    const i32 py1 = clamp<i32>(static_cast<i32>(std::ceil(ay1)),  0, static_cast<i32>(ctx.height));
                                    const u32 tileW = (px1 > px0) ? static_cast<u32>(px1 - px0) : 0u;
                                    const u32 tileH = (py1 > py0) ? static_cast<u32>(py1 - py0) : 0u;
                                    // Strict 1:1 physical pixel law: never downscale! Skip if island > arch::kRegimeAtlasDim
                                    if (tileW == 0u || tileH == 0u || tileW > arch::kRegimeAtlasDim || tileH > arch::kRegimeAtlasDim)
                                    {
                                        boundsOk = false;
                                    }
                                    if (boundsOk)
                                    {
                                        islHash |= 1ULL;
                                        u32 physSlot = INVALID_U32;
                                        if (auto* hit = regimeAtlasTT_.probe_direct(islHash))
                                        {
                                            const u32 cand = static_cast<u32>((hit->payload >> 32u) & 7u);
                                            if (regimeAtlasOwnerKey_[cand] == islHash &&
                                                static_cast<u32>(hit->payload & 0xFFFFu) == tileW &&
                                                static_cast<u32>((hit->payload >> 16u) & 0xFFFFu) == tileH &&
                                                regimeAtlasTex_[cand >> 2u] != 0u)
                                            {
                                                physSlot = cand;
                                            }
                                        }
                                        constexpr u32 kCellDim = arch::kRegimeAtlasDim;
                                        constexpr u32 kPageDim = arch::kRegimeAtlasPageDim;
                                        if (physSlot == INVALID_U32)
                                        {
                                            // Miss -> bake 1:1 physical pixels into 2x2 cell of persistent GL_TEXTURE_2D page
                                            physSlot = (regimeAtlasNextSlot_++) & 7u;
                                            const u32 page = physSlot >> 2u;
                                            const u32 cellX = (physSlot & 1u) * kCellDim;
                                            const u32 cellY = ((physSlot >> 1u) & 1u) * kCellDim;
                                            if (regimeAtlasTex_[page] == 0u)
                                            {
                                                glGenTextures(1, &regimeAtlasTex_[page]);
                                                glGenFramebuffers(1, &regimeAtlasFbo_[page]);
                                                gpuState_.bind_texture<0>(regimeAtlasTex_[page]);
                                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                                                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(kPageDim), static_cast<GLsizei>(kPageDim), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
                                                glBindFramebuffer(GL_FRAMEBUFFER, regimeAtlasFbo_[page]);
                                                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, regimeAtlasTex_[page], 0);
                                                gpuState_.bind_texture<0>(0);
                                                gpuState_.invalidate_fbo();
                                            }
                                            flush_batch_pass(whiteTex_);
                                            const RenderSurfaceFrame islFrame = make_surface_frame(
                                                regimeAtlasFbo_[page], 0u, regimeAtlasTex_[page], 0u, INVALID_U32, INVALID_U32,
                                                tileW, tileH, static_cast<float>(px0), static_cast<float>(py0));
                                            targetStack_.push(islFrame);
                                            gpuState_.bind_framebuffer(regimeAtlasFbo_[page], kPageDim, kPageDim);
                                            glViewport(static_cast<GLint>(cellX), static_cast<GLint>(cellY), static_cast<GLsizei>(tileW), static_cast<GLsizei>(tileH));
                                            gpuState_.currentViewportW = tileW;
                                            gpuState_.currentViewportH = tileH;
                                            gpuState_.set_scissor<true>();
                                            glScissor(static_cast<GLint>(cellX), static_cast<GLint>(cellY), static_cast<GLsizei>(tileW), static_cast<GLsizei>(tileH));
                                            gpuState_.set_depth_test<false>();
                                            gpuState_.set_blend<false>();
                                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                                            glClear(GL_COLOR_BUFFER_BIT);
                                            gpuState_.set_blend<true>();
                                            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                                            begin_batch_pass<false>(tileW, tileH, 0.0f);
                                            for (u32 k = lo; k <= hi; ++k)
                                            {
                                                push_render_command<Caps>(ctx.pos, ctx.qp, k, glyphAtlasTex_, whiteTex_);
                                            }
                                            flush_batch_pass(whiteTex_);
                                            (void)targetStack_.pop();

                                            // P0-5: Force StateManager to restore glViewport(0, 0, ctx.width, ctx.height) even if tileW==ctx.width && tileH==ctx.height!
                                            gpuState_.currentViewportW = 0u;
                                            gpuState_.currentViewportH = 0u;
                                            gpuState_.bind_framebuffer(ctx.primaryFbo, ctx.width, ctx.height);
                                            gpuState_.set_scissor<false>();
                                            gpuState_.set_depth_test<false>();
                                            gpuState_.set_blend<true>();
                                            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                                            begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);

                                            regimeAtlasOwnerKey_[physSlot] = islHash;
                                            const u64 payload = static_cast<u64>(tileW) |
                                                                (static_cast<u64>(tileH) << 16u) |
                                                                (static_cast<u64>(physSlot) << 32u);
                                            (void)regimeAtlasTT_.write(islHash, payload);
                                        }
                                        // Emit 1 single 32B Quad sampling the 1:1 Regime Atlas cell via texTier == 4 (0 extra shaders!)
                                        const u32 page = physSlot >> 2u;
                                        const u32 cellX = (physSlot & 1u) * kCellDim;
                                        const u32 cellY = ((physSlot >> 1u) & 1u) * kCellDim;
                                        const float invP = 1.0f / static_cast<float>(kPageDim);
                                        const float u0 = static_cast<float>(cellX) * invP;
                                        const float u1 = static_cast<float>(cellX + tileW) * invP;
                                        // FBO writes Y-up (top of tile = cellY + tileH, bottom = cellY) -> sample top-to-bottom!
                                        const float vTop = static_cast<float>(cellY + tileH) * invP;
                                        const float vBot = static_cast<float>(cellY) * invP;
                                        push_batch_quad(
                                            static_cast<float>(px0), static_cast<float>(py0),
                                            static_cast<float>(tileW), static_cast<float>(tileH),
                                            static_cast<float>(px0) + static_cast<float>(tileW) * 0.5f,
                                            static_cast<float>(py0) + static_cast<float>(tileH) * 0.5f,
                                            0.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                            regimeAtlasTex_[page], static_cast<float>(QUAD_MODE_TEXTURE), 0u,
                                            u0, vTop, u1, vBot, whiteTex_);
                                        ci = hi + 1u;
                                        continue;
                                    }
                                }
                                push_render_command<Caps>(ctx.pos, ctx.qp, ci, glyphAtlasTex_, whiteTex_);
                                ++ci;
                            }
                            flush_batch_pass(whiteTex_);
                            return;
                        }
                    }
                }
                for (; ci < n; ++ci)
                {
                    if constexpr (Scissored)
                    {
                        const u16 s = ctx.qp.meta[ci].slot;
                        if (s != ROOT_SLOT_SENTINEL && !ctx.frameDirty.is_slot_dirty(s))
                            continue;
                    }
                    push_render_command<Caps>(ctx.pos, ctx.qp, ci, glyphAtlasTex_, whiteTex_);
                }
            }
            else
            {
                if constexpr (!Scissored)
                {
                    if (!ctx.rootFoldedIntoClear &&
                        targetStack_.empty() &&
                        span.begin() == (ctx.plan.passes.data() + 1) &&
                        ctx.commandCount > 0u &&
                        ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                    {
                        push_render_command<Caps>(ctx.pos, ctx.qp, 0u, glyphAtlasTex_, whiteTex_);
                    }
                }
                for (const timeline::runtime::RenderPass *p = span.begin(), *const end = span.end(); p != end; ++p)
                {
                    const u32 slot = p->slot;
                    if constexpr (Scissored)
                    {
                        if (!ctx.frameDirty.is_slot_dirty(slot))
                            continue;
                    }
                    ctx.slotCmdBuckets->for_each_in_slot<true>(slot, [&](u32 cIdx) {
                        push_render_command<Caps>(ctx.pos, ctx.qp, cIdx, glyphAtlasTex_, whiteTex_);
                    });
                }
            }

            flush_batch_pass(whiteTex_);
        }

        template <bool Scissored, u8 Caps>
        static void exec_direct_draw_span_thunk(Span<timeline::runtime::RenderPass> span, const PassContext &ctx) noexcept
        {
            ctx.r.exec_direct_draw_span<Scissored, Caps>(span, ctx);
        }
        template <bool Scissored>
        inline void dispatch_direct_draw_span(Span<timeline::runtime::RenderPass> span, const PassContext &ctx) noexcept
        {
            using DirectSpanFn = void (*)(Span<timeline::runtime::RenderPass>, const PassContext &) noexcept;
            static constexpr MultiArray<DirectSpanFn, 8> kLut = {{
                &exec_direct_draw_span_thunk<Scissored, 0u>,
                &exec_direct_draw_span_thunk<Scissored, 1u>,
                &exec_direct_draw_span_thunk<Scissored, 2u>,
                &exec_direct_draw_span_thunk<Scissored, 3u>,
                &exec_direct_draw_span_thunk<Scissored, 4u>,
                &exec_direct_draw_span_thunk<Scissored, 5u>,
                &exec_direct_draw_span_thunk<Scissored, 6u>,
                &exec_direct_draw_span_thunk<Scissored, 7u>
            }};
            kLut[stream_caps_to_render_caps(ctx.streamCapsMask)](span, ctx);
        }

        inline void exec_offscreen_draw(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            PassRenderTarget *outTarget = bind_pass_target(pass.outputTarget, pass.width, pass.height, sceneFbo_);
            (void)outTarget;
            gpuState_.set_scissor<false>();
            gpuState_.set_depth_test<false>();
            gpuState_.set_blend<false>();
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            gpuState_.set_blend<true>();
            gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            begin_batch_pass<false>(pass.width, pass.height, 0.0f);
            assert(ctx.slotCmdBuckets != nullptr);
            const PushCmdFn pushFn = kPushCmdLut[stream_caps_to_render_caps(ctx.streamCapsMask)];
            ctx.slotCmdBuckets->for_each_in_slot<true>(pass.slot, [&](u32 cIdx) {
                pushFn(*this, ctx.pos, ctx.qp, cIdx, glyphAtlasTex_, whiteTex_, 0u);
            });
            flush_batch_pass(whiteTex_);
        }
        static void exec_offscreen_draw_thunk(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            ctx.r.exec_offscreen_draw(pass, ctx);
        }
        template <bool PremultipliedBlend>
        inline void exec_copy_pass(const timeline::runtime::RenderPass &pass, const PassContext &) noexcept
        {
            GLuint inTex = 0;
            PassRenderTarget *outTarget = begin_fullscreen_pass(pass, inTex);
            if constexpr (PremultipliedBlend)
            {
                gpuState_.set_blend<true>();
                gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            }
            gpuState_.use_program(copyProgram_);
            gpuState_.bind_texture<0>(inTex);
            finish_fullscreen_pass(outTarget);
        }
        template <bool PremultipliedBlend>
        static void exec_copy_pass_thunk(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            ctx.r.exec_copy_pass<PremultipliedBlend>(pass, ctx);
        }
        template <bool IsVertical>
        inline void exec_blur_pass(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            GLuint inTex = 0;
            PassRenderTarget *outTarget = begin_fullscreen_pass(pass, inTex);
            gpuState_.use_program(blurProgram_);
            gpuState_.bind_texture<0>(inTex);
            const u32 kIdx = static_cast<u32>(pass.kernelIndex) & (timeline::runtime::RUNTIME_TIMELINE_CAPACITY - 1u);
            const timeline::runtime::BlurKernel &k = ctx.plan.kernels[kIdx];
            const u8 rawTapCnt = timeline::runtime::bk_tap_count(k);
            const u8 clampedTaps = static_cast<u8>(rawTapCnt <= timeline::runtime::RUNTIME_BLUR_TAP_CAPACITY ? rawTapCnt : timeline::runtime::RUNTIME_BLUR_TAP_CAPACITY);
            const float w0 = timeline::runtime::bk_weight(k, 0u);
            const float w1 = (clampedTaps >= 1u) ? timeline::runtime::bk_weight(k, 1u) : 0.0f;

            if (lastBlurW_ != pass.width || lastBlurH_ != pass.height)
            {
                glUniform2f(locBlurTexel_, 1.0f / static_cast<float>(pass.width), 1.0f / static_cast<float>(pass.height));
                lastBlurW_ = pass.width;
                lastBlurH_ = pass.height;
            }
            if constexpr (IsVertical)
                glUniform2f(locBlurDir_, 0.0f, 1.0f);
            else
                glUniform2f(locBlurDir_, 1.0f, 0.0f);

            if (lastBlurRawTaps_ != clampedTaps || lastBlurW0_ != w0 || lastBlurW1_ != w1)
            {
                const i32 rawTaps = static_cast<i32>(clampedTaps);
                MultiArray<float, 33> linW;
                MultiArray<float, 33> linOff;
                linW[0] = w0;
                linOff[0] = 0.0f;
                i32 outTaps = 0;
                for (i32 t = 1; t <= rawTaps && outTaps < 16; t += 2)
                {
                    ++outTaps;
                    const float wt1 = timeline::runtime::bk_weight(k, static_cast<u32>(t));
                    if (t + 1 <= rawTaps)
                    {
                        const float wt2 = timeline::runtime::bk_weight(k, static_cast<u32>(t + 1));
                        const float wSum = wt1 + wt2;
                        linW[outTaps] = wSum;
                        linOff[outTaps] = (wSum > 1e-7f) ? (static_cast<float>(t) + (wt2 / wSum)) : static_cast<float>(t);
                    }
                    else
                    {
                        linW[outTaps] = wt1;
                        linOff[outTaps] = static_cast<float>(t);
                    }
                }
                glUniform1i(locBlurTapCount_, outTaps);
                glUniform1fv(locBlurWeights_, outTaps + 1, linW.data());
                if (locBlurOffsets_ >= 0)
                    glUniform1fv(locBlurOffsets_, outTaps + 1, linOff.data());
                lastBlurRawTaps_ = clampedTaps;
                lastBlurW0_ = w0;
                lastBlurW1_ = w1;
            }
            finish_fullscreen_pass(outTarget);
        }
        template <bool IsVertical>
        static void exec_blur_pass_thunk(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            ctx.r.exec_blur_pass<IsVertical>(pass, ctx);
        }
        using SinglePassExecFn = void (*)(const timeline::runtime::RenderPass &, const PassContext &) noexcept;
        static constexpr u32 SINGLE_PASS_KIND_COUNT = 9u;
        static_assert(static_cast<u32>(timeline::runtime::RuntimePassKind::CopyScene) == 8u &&
                      static_cast<u32>(timeline::runtime::RuntimePassKind::FuseFxChain) == 9u &&
                      static_cast<u32>(timeline::runtime::RuntimePassKind::BloomPyramid) == 10u,
                      "kSinglePassExecLut indices must match RuntimePassKind 0..8");
        static constexpr MultiArray<SinglePassExecFn, SINGLE_PASS_KIND_COUNT> kSinglePassExecLut = {{
            &exec_clear_pass_thunk,
            &exec_offscreen_draw_thunk,
            &exec_copy_pass_thunk<false>,
            &exec_blur_pass_thunk<false>,
            &exec_blur_pass_thunk<true>,
            &exec_copy_pass_thunk<true>,
            &exec_copy_pass_thunk<true>,
            &exec_copy_pass_thunk<true>,
            &exec_copy_pass_thunk<false>,
        }};
        inline void dispatch_single_pass(u32 safeKind, const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            assert(safeKind < SINGLE_PASS_KIND_COUNT);
            kSinglePassExecLut[safeKind](pass, ctx);
        }

#endif // defined(STOCKCUT_HAS_GLES3)
    bool execute_bloom_pass(
        const timeline::runtime::RenderPass *p,
        const timeline::runtime::Frame<> &plan,
        const PassContext &execCtx,
        u8 &liveSceneTarget,
        bool canDirectScanout,
        Telemetry &telem) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        const u32 passW = targetStack_.empty() ? p->width : execCtx.width;
        const u32 passH = targetStack_.empty() ? p->height : execCtx.height;
        const u32 opIdx = timeline::runtime::bloom_pass_op_idx(p->kernelIndex);
        const u32 levelCount = timeline::runtime::bloom_pass_level_count(p->kernelIndex);
        const bool useColor = timeline::runtime::bloom_pass_use_color(p->kernelIndex);
        assert(opIdx < plan.bloomOpCount && levelCount >= 1u && levelCount <= timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS);
        const timeline::runtime::BloomOp &bop = plan.bloomOps[opIdx];
        const bool isCompTail = canDirectScanout &&
                                targetStack_.empty() &&
                                (p + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel &&
                                p->outputTarget == 0u;

        u8 baseId = (p->inputTarget == 0u) ? liveSceneTarget : p->inputTarget;
        u8 dstId  = p->outputTarget;
        if (!isCompTail)
        {
            if (p->outputTarget == 0u)
            {
                dstId = static_cast<u8>(1u - baseId);
            }
            else if (baseId == dstId)
            {
                const u8 copyDst = static_cast<u8>(1u - baseId);
                timeline::runtime::RenderPass copyPass{};
                copyPass.kind = timeline::runtime::RuntimePassKind::CopyScene;
                copyPass.inputTarget = baseId;
                copyPass.outputTarget = copyDst;
                copyPass.width = passW;
                copyPass.height = passH;
                exec_copy_pass<false>(copyPass, execCtx);
                baseId = copyDst;
            }
        }

        const GLuint baseTex = resolve_source_tex(baseId, sceneTex_);
        u32 bw = passW, bh = passH;
        resolve_target_size(baseId, passW, passH, bw, bh);

        GLuint finalBloomFbo = 0u;
        if (isCompTail)
        {
            finalBloomFbo = 0u;
            lastFrameDirectToScreen_ = true;
            sceneFboValid_ = false;
        }
        else
        {
            (void)bind_pass_target<false>(dstId, passW, passH, sceneFbo_);
            finalBloomFbo = active_surface_fbo(dstId, sceneFbo_);
            if (p->outputTarget == 0u) liveSceneTarget = dstId;
        }
        execute_bloom_pyramid(
            bop, useColor, levelCount,
            baseTex, bw, bh,
            finalBloomFbo, passW, passH);
        telem.bloomOpCount++;
        if (isCompTail) telem.directScreenCount++;
        return true;
#else
        (void)p; (void)plan; (void)execCtx; (void)liveSceneTarget; (void)canDirectScanout; (void)telem;
        return false;
#endif
    }

    static inline u32 merge_u64_tile_rects(u64 mask, float* outRects4) noexcept
    {
        u32 count = 0u;
        while (mask != 0ULL)
        {
            const u32 bit = static_cast<u32>(__builtin_ctzll(mask));
            const u32 r0  = bit >> 3u;
            const u32 c0  = bit & 7u;
            const u8 rowBits = static_cast<u8>((mask >> (r0 << 3u)) & 0xFFULL);
            u32 c1 = c0;
            while (c1 + 1u < 8u && ((rowBits >> (c1 + 1u)) & 1u) != 0u) ++c1;
            const u64 runRowMask = ((1ULL << (c1 - c0 + 1u)) - 1ULL) << c0;
            u32 r1 = r0;
            while (r1 + 1u < 8u && (((mask >> ((r1 + 1u) << 3u)) & runRowMask) == runRowMask)) ++r1;
            for (u32 r = r0; r <= r1; ++r) mask &= ~(runRowMask << (r << 3u));
            outRects4[count * 4u + 0u] = static_cast<float>(c0) * 0.125f;
            outRects4[count * 4u + 1u] = static_cast<float>(r0) * 0.125f;
            outRects4[count * 4u + 2u] = static_cast<float>(c1 - c0 + 1u) * 0.125f;
            outRects4[count * 4u + 3u] = static_cast<float>(r1 - r0 + 1u) * 0.125f;
            ++count;
        }
        return count;
    }

    inline GLuint ensure_tile_copy_program() noexcept
    {
        if (tileCopyProgram_ == 0u) [[unlikely]]
        {
            tileCopyProgram_ = effect::link_effect_program(effect::kTileQuadVS, kCopyFS);
            if (tileCopyProgram_ != 0u)
            {
                gpuState_.use_program(tileCopyProgram_);
                const GLint loc = glGetUniformLocation(tileCopyProgram_, "u_tex");
                if (loc >= 0) glUniform1i(loc, 0);
            }
        }
        return tileCopyProgram_;
    }

#if defined(STOCKCUT_ARCH_MOBILE)
    inline GLuint ensure_bilateral_program() noexcept
    {
        if (bilateralProgram_ == 0u) [[unlikely]]
        {
            bilateralProgram_ = effect::link_effect_program(effect::kQuadVS, kBilateralUpsampleFS);
            if (bilateralProgram_ != 0u)
            {
                gpuState_.use_program(bilateralProgram_);
                const GLint lLow = glGetUniformLocation(bilateralProgram_, "u_lowTex");
                const GLint lG   = glGetUniformLocation(bilateralProgram_, "u_guideTex");
                if (lLow >= 0) glUniform1i(lLow, 0);
                if (lG >= 0)   glUniform1i(lG, 1);
                locBilateralLowTexel_ = glGetUniformLocation(bilateralProgram_, "u_lowTexel");
            }
        }
        return bilateralProgram_;
    }

    inline GLuint ensure_temporal_reproj_program() noexcept
    {
        if (temporalReprojProgram_ == 0u) [[unlikely]]
        {
            temporalReprojProgram_ = effect::link_effect_program(effect::kTileQuadVS, kTemporalReprojFS);
            if (temporalReprojProgram_ != 0u)
            {
                gpuState_.use_program(temporalReprojProgram_);
                const GLint lTex = glGetUniformLocation(temporalReprojProgram_, "u_tex");
                if (lTex >= 0) glUniform1i(lTex, 0);
                locReprojInvMat_   = glGetUniformLocation(temporalReprojProgram_, "u_invMat");
                locReprojInvTrans_ = glGetUniformLocation(temporalReprojProgram_, "u_invTrans");
            }
        }
        return temporalReprojProgram_;
    }
#endif

    void execute_fuse_epoch_loop(
        const effect::Plan &fplan,
        u8 firstInTarget,
        u8 finalOutTarget,
        u32 passW,
        u32 passH,
        bool isTailToScreen,
        const PassContext &execCtx,
        Telemetry &telem,
        u8 &liveSceneTarget,
        bool allowMobileOpt = true) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        u8 curTarget = firstInTarget;
        for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
        {
            const auto& ep = fplan.epochs[ei];
            const bool isLast = (ei + 1u == fplan.epochCount);
            u8 dstTarget = (isLast && finalOutTarget != 0u && finalOutTarget != curTarget)
                ? finalOutTarget
                : static_cast<u8>(1u - curTarget);

            timeline::runtime::RenderPass synthPass{};
            synthPass.inputTarget  = curTarget;
            synthPass.outputTarget = dstTarget;
            synthPass.width        = passW;
            synthPass.height       = passH;
            synthPass.slot         = ep.geomSourceSlot;

            GLuint inTex = 0u;
            PassRenderTarget *outTarget = nullptr;
            const bool directScanoutFinal = isLast && isTailToScreen;
            if (directScanoutFinal)
            {
                inTex = resolve_source_tex(synthPass.inputTarget, get_scene_tex_id());
                gpuState_.bind_framebuffer(0u, synthPass.width, synthPass.height);
                gpuState_.set_scissor<false>();
                gpuState_.set_blend<false>();
                gpuState_.set_depth_test<false>();
                gpuState_.bind_vao(get_quad_vao());
                lastFrameDirectToScreen_ = true;
                sceneFboValid_ = false;
                telem.directScreenCount++;
            }
            else
            {
                outTarget = begin_fullscreen_pass<false>(synthPass, inTex);
            }
            const GLuint dstFbo = gpuState_.currentFbo;
            bool ranTiled = false;

#if defined(STOCKCUT_ARCH_MOBILE)
            // Phase 4 (Mobile-Only Live Preview): Analytic Temporal Reprojection & GPU LMR + 5-Tap Bilateral Upsample
            // Unconditionally bypassed when isExport_, blitToScreen==0 (activeRegimeSig_==0), AUX_HISTORY_RING, or !allowMobileOpt!
            if (allowMobileOpt && !isExport_ && activeRegimeSig_ != 0ULL &&
                (ep.auxMask & effect_algebra::AUX_HISTORY_RING) == 0ULL &&
                ep.isGeomBarrier == 0u && passW >= 128u && passH >= 128u)
            {
                const u8 epTier = fplan.epoch_freq_tier(ep);

                // 4.2 Analytic Temporal Reprojection (TemporalSlow + valid camera/static-bg contract)
                if (epTier == effect_algebra::FREQ_TIER_TEMPORAL_SLOW &&
                    activeLmrShadeRate_ > 0u &&
                    reprojSingleAffineOk_ &&
                    fplan.epochCount == 1u)
                {
                    const u32 rate     = static_cast<u32>(activeLmrShadeRate_) + 1u; // 2 or 3
                    const u32 readIdx  = reprojReadIdx_ & 1u;
                    const u32 writeIdx = readIdx ^ 1u;
                    ensure_fbo_target(reprojFbo_[writeIdx], reprojTex_[writeIdx],
                                      reprojW_[writeIdx], reprojH_[writeIdx], passW, passH, GL_LINEAR);
                    const bool hasPrev = (reprojTex_[readIdx] != 0u) &&
                                         (reprojW_[readIdx] == passW) &&
                                         (reprojH_[readIdx] == passH) &&
                                         (reprojPrevRegimeSig_ == activeRegimeSig_) &&
                                         (activeRegimeSig_ != 0ULL) &&
                                         (reprojLastFrameTick_ + 1u == currentFrameTick_) &&
                                         !frameIsSeeked_;
                    const float dx     = reprojCurCam_[0] - reprojPrevCam_[0];
                    const float dy     = reprojCurCam_[1] - reprojPrevCam_[1];
                    const float ratio  = reprojCurCam_[2] / max(reprojPrevCam_[2], 1e-4f);
                    const float dTheta = reprojCurCam_[3] - reprojPrevCam_[3];
                    const bool forceFull = !hasPrev ||
                                           ((reprojFrameCounter_ % rate) == 0u) ||
                                           (__builtin_fabsf(dx) > 0.15f) ||
                                           (__builtin_fabsf(dy) > 0.15f) ||
                                           (__builtin_fabsf(dTheta) > 0.25f) ||
                                           (__builtin_fabsf(ratio - 1.0f) > 0.20f);
                    const float A    = static_cast<float>(passW) / max(static_cast<float>(passH), 1.0f);
                    const float invA = 1.0f / max(A, 1e-4f);
                    const float invR = 1.0f / max(ratio, 0.05f);
                    const float cT   = std::cos(dTheta);
                    const float sT   = std::sin(dTheta);
                    // P0-6: Exact inverse M_uv^-1 in GL Y-up UV space for clockwise screen rotation (+dTheta):
                    // Forward map is du' = r*(c*du + (s/A)*dv), dv' = r*(-A*s*du + c*dv)
                    // => Inverse map is du = (1/r)*(c*du' - (s/A)*dv'), dv = (1/r)*(A*s*du' + c*dv')!
                    const float m00 =  invR * cT;
                    const float m01 = -invR * sT * invA;
                    const float m10 =  invR * sT * A;
                    const float m11 =  invR * cT;
                    const float tx  =  dx;
                    const float ty  = -dy; // GL UV +Y is upward
                    const float invTransX = -(m00 * tx + m01 * ty);
                    const float invTransY = -(m10 * tx + m11 * ty);

                    u64 edgeDisoccGL = 0ULL;
                    if (!forceFull &&
                        (__builtin_fabsf(dx) > 1e-4f || __builtin_fabsf(dy) > 1e-4f ||
                         __builtin_fabsf(dTheta) > 1e-4f || __builtin_fabsf(ratio - 1.0f) > 1e-3f))
                    {
                        for (u32 tyi = 0u; tyi < 8u; ++tyi)
                        {
                            const float v0 = static_cast<float>(tyi) * 0.125f - 0.5f;
                            const float v1 = v0 + 0.125f;
                            for (u32 txi = 0u; txi < 8u; ++txi)
                            {
                                const float u0 = static_cast<float>(txi) * 0.125f - 0.5f;
                                const float u1 = u0 + 0.125f;
                                bool outOfBounds = false;
                                const float cu[4] = { u0, u1, u0, u1 };
                                const float cv[4] = { v0, v0, v1, v1 };
                                for (u32 k = 0u; k < 4u; ++k)
                                {
                                    const float pu = m00 * cu[k] + m01 * cv[k] + 0.5f + invTransX;
                                    const float pv = m10 * cu[k] + m11 * cv[k] + 0.5f + invTransY;
                                    if (pu < 0.005f || pu > 0.995f || pv < 0.005f || pv > 0.995f)
                                    {
                                        outOfBounds = true;
                                        break;
                                    }
                                }
                                if (outOfBounds) edgeDisoccGL |= (1ULL << (tyi * 8u + txi));
                            }
                        }
                    }
                    // Sync screen top-down dirty mask to GL UV bottom-up tile grid via __builtin_bswap64!
                    const u64 disoccGL = forceFull
                        ? ~0ULL
                        : (edgeDisoccGL | __builtin_bswap64(reprojFgDirtyScr_));

                    gpuState_.bind_framebuffer(reprojFbo_[writeIdx], passW, passH);
                    gpuState_.discard_color_attachment();
                    gpuState_.set_scissor<false>();
                    gpuState_.set_blend<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.bind_vao(get_quad_vao());

                    if (disoccGL == ~0ULL)
                    {
                        fuseGpu_.run(gpuState_, fplan, ep, inTex, nullptr);
                        glDrawArrays(GL_TRIANGLES, 0, 3);
                    }
                    else
                    {
                        u64 fxTiles = (ep.isBounded != 0u) ? ep.tileMask64 : ~0ULL;
                        if (fxTiles != ~0ULL && fxTiles != 0ULL && ep.has_sample_stage())
                        {
                            const u32 minTilePx = max<u32>(1u, min(passW, passH) >> 3u);
                            if (minTilePx < 96u)
                            {
                                const u32 extraR = min<u32>(6u, ((96u + minTilePx - 1u) / minTilePx) - 1u);
                                fxTiles = Spatial<64>(fxTiles).dilate_n(extraR).value;
                            }
                        }
                        const u64 bgTiles     = ~fxTiles;
                        const u64 reprojTiles = fxTiles & ~disoccGL;
                        const u64 shadeTiles  = fxTiles & disoccGL;
                        float tileRects[effect::TILE_QUAD_MAX_RECTS * 4u];

                        if (bgTiles != 0ULL)
                        {
                            const GLuint copyProg = ensure_tile_copy_program();
                            const u32 bgCnt = merge_u64_tile_rects(bgTiles, tileRects);
                            if (copyProg != 0u && bgCnt > 0u)
                            {
                                (void)fuseGpu_.draw_tile_program(gpuState_, copyProg, inTex, tileRects, bgCnt);
                            }
                        }
                        if (reprojTiles != 0ULL)
                        {
                            const GLuint reprojProg = ensure_temporal_reproj_program();
                            const u32 rCnt = merge_u64_tile_rects(reprojTiles, tileRects);
                            if (reprojProg != 0u && rCnt > 0u)
                            {
                                gpuState_.use_program(reprojProg);
                                const float matCol[4] = { m00, m10, m01, m11 };
                                if (locReprojInvMat_ >= 0)   glUniformMatrix2fv(locReprojInvMat_, 1, GL_FALSE, matCol);
                                if (locReprojInvTrans_ >= 0) glUniform2f(locReprojInvTrans_, invTransX, invTransY);
                                (void)fuseGpu_.draw_tile_program(gpuState_, reprojProg, reprojTex_[readIdx], tileRects, rCnt);
                            }
                        }
                        if (shadeTiles != 0ULL)
                        {
                            const u32 sCnt = merge_u64_tile_rects(shadeTiles, tileRects);
                            if (sCnt > 0u)
                            {
                                (void)fuseGpu_.run_tile_quads(gpuState_, fplan, ep, inTex, tileRects, sCnt);
                            }
                        }
                    }

                    // Copy freshly reprojected/shaded buffer to actual epoch destination
                    gpuState_.bind_framebuffer(dstFbo, passW, passH);
                    if (!directScanoutFinal) gpuState_.discard_color_attachment();
                    gpuState_.set_scissor<false>();
                    gpuState_.set_blend<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.bind_vao(get_quad_vao());
                    gpuState_.use_program(copyProgram_);
                    gpuState_.bind_texture<0>(reprojTex_[writeIdx]);
                    glDrawArrays(GL_TRIANGLES, 0, 3);

                    reprojReadIdx_       = writeIdx;
                    reprojPrevRegimeSig_ = activeRegimeSig_;
                    reprojLastFrameTick_ = currentFrameTick_;
                    ++reprojFrameCounter_;
                    for (u32 ci = 0u; ci < 4u; ++ci) reprojPrevCam_[ci] = reprojCurCam_[ci];
                    ranTiled = true;
                }

                // 4.1 GPU LMR Half/Quarter-Res + 5-Tap Edge-Aware Bilateral Upsample
                if (!ranTiled)
                {
                    u32 lmrShift = 0u;
                    if (epTier == effect_algebra::FREQ_TIER_LOW_FREQ)
                    {
                        lmrShift = (activeLmrScaleTier_ >= 2u) ? 2u : 1u; // 1/2x default, 1/4x under load
                    }
                    else if (epTier == effect_algebra::FREQ_TIER_MID_FREQ && activeLmrScaleTier_ >= 1u)
                    {
                        lmrShift = 1u;
                    }
                    if (lmrShift > 0u)
                    {
                        const GLuint bilProg = ensure_bilateral_program();
                        if (bilProg != 0u)
                        {
                            const u32 lowW = max<u32>(32u, passW >> lmrShift);
                            const u32 lowH = max<u32>(32u, passH >> lmrShift);
                            ensure_fbo_target(lmrFbo_, lmrTex_, lmrW_, lmrH_, lowW, lowH, GL_LINEAR);
                            gpuState_.bind_framebuffer(lmrFbo_, lowW, lowH);
                            gpuState_.discard_color_attachment();
                            gpuState_.set_scissor<false>();
                            gpuState_.set_blend<false>();
                            gpuState_.set_depth_test<false>();
                            gpuState_.bind_vao(get_quad_vao());
                            fuseGpu_.run(gpuState_, fplan, ep, inTex, nullptr);
                            glDrawArrays(GL_TRIANGLES, 0, 3);

                            gpuState_.bind_framebuffer(dstFbo, passW, passH);
                            if (!directScanoutFinal) gpuState_.discard_color_attachment();
                            gpuState_.set_scissor<false>();
                            gpuState_.set_blend<false>();
                            gpuState_.set_depth_test<false>();
                            gpuState_.bind_vao(get_quad_vao());
                            gpuState_.use_program(bilProg);
                            gpuState_.bind_texture<0>(lmrTex_);
                            gpuState_.bind_texture<1>(inTex);
                            if (locBilateralLowTexel_ >= 0)
                            {
                                glUniform2f(locBilateralLowTexel_, 1.0f / static_cast<float>(lowW), 1.0f / static_cast<float>(lowH));
                            }
                            glDrawArrays(GL_TRIANGLES, 0, 3);
                            gpuState_.bind_texture<1>(historyTex_[historyReadIdx_]);
                            ranTiled = true;
                        }
                    }
                }
            }
#else
            (void)allowMobileOpt;
            (void)dstFbo;
#endif

            // Đòn 4: WebGL2 u64 Bitboard Tile Executor (multi-tile halo dilation + ~tileMask copy -> 0 ping-pong garbage!)
            if (!ranTiled && ep.isGeomBarrier == 0u && ep.isBounded != 0u && ep.tileMask64 != ~0ULL)
            {
                u64 activeTiles = ep.tileMask64;
                if (activeTiles != 0ULL && ep.has_sample_stage())
                {
                    const u32 minTilePx = max<u32>(1u, min(passW, passH) >> 3u);
                    // Multi-tile halo dilation guard (fx_tile_mask already applied 1-tile dilation; add extra rings on small viewports)
                    if (minTilePx < 96u)
                    {
                        const u32 extraR = min<u32>(6u, ((96u + minTilePx - 1u) / minTilePx) - 1u);
                        activeTiles = Spatial<64>(activeTiles).dilate_n(extraR).value;
                    }
                }
                const u32 activeCnt = static_cast<u32>(BitOps<u64>::popcount64(activeTiles));
                if (activeCnt == 0u)
                {
                    gpuState_.use_program(copyProgram_);
                    gpuState_.bind_texture<0>(inTex);
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    ranTiled = true;
                }
                else if (activeCnt <= 48u)
                {
                    const GLuint copyTileProg = ensure_tile_copy_program();
                    if (copyTileProg != 0u)
                    {
                        float bgRects[effect::TILE_QUAD_MAX_RECTS * 4u];
                        float fgRects[effect::TILE_QUAD_MAX_RECTS * 4u];
                        const u32 bgCnt = merge_u64_tile_rects(~activeTiles, bgRects);
                        const u32 fgCnt = merge_u64_tile_rects(activeTiles, fgRects);
                        if (bgCnt > 0u)
                        {
                            (void)fuseGpu_.draw_tile_program(gpuState_, copyTileProg, inTex, bgRects, bgCnt);
                        }
                        ranTiled = fuseGpu_.run_tile_quads(gpuState_, fplan, ep, inTex, fgRects, fgCnt);
                    }
                }
            }
            if (!ranTiled)
            {
                gpuState_.bind_vao(get_quad_vao());
                fuseGpu_.run(gpuState_, fplan, ep, inTex, nullptr);
                finish_fullscreen_pass(outTarget);
            }
            if (ep.isGeomBarrier != 0u)
            {
                gpuState_.bind_texture<3>(0);
                gpuState_.bind_texture<2>(0);
                gpuState_.bind_texture<1>(0);
            }
            gpuState_.bind_texture<0>(0);
            curTarget = dstTarget;
        }
        if (!lastFrameDirectToScreen_)
        {
            if (finalOutTarget == 0u)
            {
                liveSceneTarget = curTarget;
            }
            else if (curTarget != finalOutTarget)
            {
                timeline::runtime::RenderPass copyPass{};
                copyPass.kind = timeline::runtime::RuntimePassKind::CopyScene;
                copyPass.inputTarget = curTarget;
                copyPass.outputTarget = finalOutTarget;
                copyPass.width = passW;
                copyPass.height = passH;
                exec_copy_pass<false>(copyPass, execCtx);
                gpuState_.bind_texture<0>(0);
            }
        }
#else
        (void)fplan; (void)firstInTarget; (void)finalOutTarget; (void)passW; (void)passH;
        (void)isTailToScreen; (void)execCtx; (void)telem; (void)liveSceneTarget;
#endif
    }

    template <u32 ContractFlags>
    u32 execute_policy(
        u32 width, u32 height, u32 commandCount,
        Position<> &pos,
        const StateInfo<> &state,
        const QuadStream &qs,
        const QuadPlanes &qp,
        const timeline::runtime::Frame<> &plan,
        const FrameDirty<> &frameDirty,
        float bgR, float bgG, float bgB, float bgA,
        RenderState &sharedRender,
        Telemetry &telem,
        Key kParam,
        u16 streamCapsMask) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        constexpr u32 kQuadSoaStrideBytes =
            static_cast<u32>(sizeof(Vec4f) * 3u + sizeof(QuadMeta) + sizeof(u8) + sizeof(u32));
        constexpr bool kSceneValid   = (ContractFlags & FRAME_FLAG_SCENE_INVALID) == 0u;
        constexpr bool kTimeTainted  = (ContractFlags & (FRAME_FLAG_TIME_TAINTED | FRAME_FLAG_BASS_ACTIVE)) != 0u;
        constexpr bool kForceFull    = ((ContractFlags & (FRAME_FLAG_SEEKED | FRAME_FLAG_HAS_POST_FX)) != 0u) || !kSceneValid;
        constexpr bool kSpatialDirty = (ContractFlags & FRAME_FLAG_SPATIAL_DIRTY) != 0u;
        constexpr bool kIsReuse      = !kForceFull && !kSpatialDirty;
        constexpr bool kIsScissored  = !kForceFull && kSpatialDirty;
        constexpr bool kCanFullTT    = kSceneValid && !kTimeTainted && !kIsReuse;
        constexpr bool kStoreFullTT  = kForceFull && kSceneValid && !kTimeTainted;
        constexpr bool kAllowPrefix  = kForceFull && kSceneValid && kTimeTainted;

        bool allowFullFrameTT = false;
        if constexpr (kCanFullTT || kStoreFullTT || kAllowPrefix)
        {
            const u64 frameVramBytes = static_cast<u64>(width) * static_cast<u64>(height) * 4ULL;
            allowFullFrameTT = (frameVramBytes <= kGpuSurfaceTTMaxFrameBytes);
        }
        lastFrameDirectToScreen_ = false;

        if constexpr (kCanFullTT)
        {
            if (allowFullFrameTT && kParam != 0ULL)
            {
                cache::Entry<cache::GpuSurface> *hit = gpuSurfaceTT_.probe_if_direct(kParam, [&](const cache::GpuSurface &s) {
                    return s.matches(width, height);
                });
                if (hit != nullptr)
                {
                    ensure_scene_fbo_color(sceneFbo_, sceneTex_, sceneDepthRbo_, sceneW_, sceneH_, width, height);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, hit->payload.fbo);
                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, sceneFbo_);
                    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    gpuState_.invalidate_fbo();
                    cachedFboForScissor_ = hit->payload.fbo;
                    sceneFboValid_ = true;
                    telem.ttHits++;
                    telem.renderMode = TELEMETRY_MODE_TT_HIT;
                    return commandCount;
                }
            }
        }

        if constexpr (kIsReuse)
        {
            sharedRender.record_transfer<Transfer::ZeroTransfer>(0u);
            telem.renderMode = TELEMETRY_MODE_NONE;
            telem.noneCount++;
            telem.ttMisses += static_cast<u32>(kParam != 0ULL);
            return commandCount;
        }
        else if constexpr (kIsScissored)
        {
            sync_tex_array_mipmaps();
            sharedRender.record_transfer<Transfer::PartialTransfer>(
                commandCount * kQuadSoaStrideBytes);
            telem.renderMode = TELEMETRY_MODE_DIRTY;
            telem.dirtyCount++;
            telem.dirtyN = frameDirty.dirty_tiles_bb().popcount();
            telem.dirtyAreaPx = static_cast<u32>(frameDirty.scissorW * frameDirty.scissorH);
            telem.ttMisses += static_cast<u32>(kParam != 0ULL);

            ensure_scene_fbo_color(sceneFbo_, sceneTex_, sceneDepthRbo_, sceneW_, sceneH_, width, height);
            gpuState_.bind_framebuffer(sceneFbo_, width, height);
            if (cachedFboForScissor_ != 0)
            {
                glBindFramebuffer(GL_READ_FRAMEBUFFER, cachedFboForScissor_);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, sceneFbo_);
                glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                cachedFboForScissor_ = 0;
                gpuState_.invalidate_fbo();
            }

            gpuState_.set_scissor<true>();
            glScissor(static_cast<GLint>(frameDirty.scissorX),
                      static_cast<GLint>(frameDirty.scissorY),
                      static_cast<GLsizei>(frameDirty.scissorW),
                      static_cast<GLsizei>(frameDirty.scissorH));
            gpuState_.set_blend<false>();
            glClearColor(bgR, bgG, bgB, bgA);
            glClear(GL_COLOR_BUFFER_BIT);

            const PassContext execCtx{
                *this,
                width, height, commandCount,
                pos, state, qs,
                plan, frameDirty,
                bgR, bgG, bgB, bgA,
                nullptr, qp,
                sceneFbo_,
                bgR, bgG, bgB, bgA,
                false, false, false,
                streamCapsMask,
                1.0f, 1.0f
            };
            dispatch_direct_draw_span<true>(
                Span(plan.passes.data(), plan.passCount), execCtx
            );
            gpuState_.set_scissor<false>();
            return commandCount;
        }
        else
        {
            sync_tex_array_mipmaps();
            sharedRender.record_transfer<Transfer::FullTransfer>(
                commandCount * kQuadSoaStrideBytes);
            telem.renderMode = TELEMETRY_MODE_FULL;
            telem.fullCount++;

            const bool hasGroupPasses =
                (plan.passCount > 0u) &&
                (plan.passKindMask.has(timeline::runtime::RuntimePassKind::BeginGroup) ||
                 plan.passKindMask.has(timeline::runtime::RuntimePassKind::PullGroup));
            const bool hasOffscreenPasses =
                (plan.passCount > 0u) &&
                (plan.activeEffectCount > 0 || plan.hasPostProcessingEffect() || hasGroupPasses);
            assert(!(plan.passCount == 0u && (plan.passKindMask.has(timeline::runtime::RuntimePassKind::BeginGroup) ||
                                              plan.passKindMask.has(timeline::runtime::RuntimePassKind::PullGroup))));
            // Continuous Frame JIT governs Static Prefix TT, UFE Pull-Compositor, and Early-Z selection!
            u32 staticPrefixCount = 0u;
            if constexpr (kAllowPrefix)
            {
                if (!hasGroupPasses && allowFullFrameTT && plan.passCount > 0u)
                {
                    const u32 rawStaticPrefix = zobristPyramid_.static_draw_prefix_count();
                    if (rawStaticPrefix >= 4u && (activeJitArm_ == render::JIT_ARM_PREFIX_TT || activeRegimeSig_ == 0ULL))
                    {
                        staticPrefixCount = rawStaticPrefix;
                    }
                }
            }
            const bool needSlotBuckets = plan.hasSplitDrawLayers() || hasGroupPasses || (staticPrefixCount > 0u);
            const bool canDirectScanout = allowDirectToScreen_ && (!kStoreFullTT || !allowFullFrameTT);

            // Hardware Fast-Clear Folding of ANY Fullscreen Opaque Axis-Aligned Solid-Color Background:
            // Eliminates redundant full-screen fill (8.3 MB @ 1080p / 33.2 MB @ 4K) + 1 draw + 2 prog switches!
            const bool rootFolded =
                ((streamCapsMask & QCMD_ROOT_FOLDED) != 0u) &&
                (commandCount > 0u) &&
                (!hasOffscreenPasses ||
                 (plan.passCount >= 2u &&
                  plan.passes[0].kind == timeline::runtime::RuntimePassKind::ClearScene &&
                  plan.passes[0].outputTarget == 0u &&
                  (qp.meta[0].slot == ROOT_SLOT_SENTINEL ||
                   (plan.passes[1].kind == timeline::runtime::RuntimePassKind::DrawLayer &&
                    plan.passes[1].outputTarget == 0u &&
                    plan.passes[1].slot == qp.meta[0].slot))));
            const float clearR = rootFolded ? qp.color4[0].x : bgR;
            const float clearG = rootFolded ? qp.color4[0].y : bgG;
            const float clearB = rootFolded ? qp.color4[0].z : bgB;
            const float clearA = rootFolded ? 1.0f           : bgA;

            // Single O(1) Area Summary read reused by BOTH UFE Pull gate AND Hardware Early-Z gate (0 O(N) loop!)
            const float screenArea = max(1.0f, static_cast<float>(width) * static_cast<float>(height));
            const auto areaStats = qs.stream_area_stats(screenArea, rootFolded);

            // ================================================================
            // UNIFIED SINGLE-PASS ZERO-FBO PULL-COMPOSITOR (UFE — 1 DRAW CALL!)
            // ================================================================
            const u32 firstLayerIdx = rootFolded ? 1u : 0u;
            const u32 rawLayerSpan = (commandCount > firstLayerIdx) ? (commandCount - firstLayerIdx) : 0u;
            const bool jitWantsPull = (activeJitArm_ == render::JIT_ARM_UFE_PULL) || (activeRegimeSig_ == 0ULL);
            if (!hasGroupPasses && jitWantsPull && canDirectScanout && staticPrefixCount == 0u &&
                ((streamCapsMask & (QCMD_HAS_UNITS | QCMD_NO_PULL)) == 0u) &&
                rawLayerSpan <= 16u &&
                (!hasOffscreenPasses ||
                 (plan.passCount >= 2u &&
                  plan.passes[0].kind == timeline::runtime::RuntimePassKind::ClearScene &&
                  plan.passes[0].outputTarget == 0u)))
            {
                const bool pullBeneficial =
                    hasOffscreenPasses ||
                    (activeJitArm_ == render::JIT_ARM_UFE_PULL) ||
                    (((streamCapsMask & QCMD_OPAQUE) != 0u) && rawLayerSpan >= 4u &&
                     (areaStats.x >= screenArea * 2.5f));
                if (pullBeneficial && (rawLayerSpan > 0u || hasOffscreenPasses))
                {
                    const effect::Plan *stagePlanPtr = nullptr;
                    const effect::Epoch *stageEpochPtr = nullptr;
                    bool stageOk = true;
                    if (hasOffscreenPasses)
                    {
                        stageOk = false;
                        const timeline::runtime::RenderPass *scan = plan.passes.data() + 1;
                        while (scan->kind == timeline::runtime::RuntimePassKind::DrawLayer && scan->outputTarget == 0u)
                        {
                            ++scan;
                        }
                        // Direct pre-validated FuseFxChain slice (0 float->u16 decoding, 0 EffectRegistry/EffectArena lookup!)
                        if (scan->kind == timeline::runtime::RuntimePassKind::FuseFxChain &&
                            (scan + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel &&
                            scan->inputTarget == 0u && scan->outputTarget == 0u &&
                            scan->width == width && scan->height == height &&
                            scan->kernelIndex > 0u)
                        {
                            const u32 fxBegin = scan->slot;
                            const u32 fxLen = static_cast<u32>(scan->kernelIndex);
                            assert(fxBegin + fxLen <= plan.stageFxCount);
                            auto &planRcu = fuseGpu_.plan_rcu();
                            planRcu.staging().compile_or_patch(
                                planRcu.read(), plan.stageFxCalls.data() + fxBegin, fxLen,
                                width, height, effect_algebra::TileSum::full_active(), &scene_pos().fx_arena());
                            planRcu.publish();
                            const auto &fplan = planRcu.read();
                            if (fplan.canDirectPull != 0u)
                            {
                                stagePlanPtr  = &fplan;
                                stageEpochPtr = &fplan.epochs[0];
                                stageOk = true;
                            }
                        }
                    }
                    if (stageOk)
                    {
                        if (execute_pull_pass<false>(
                                qp, commandCount, firstLayerIdx,
                                stagePlanPtr, stageEpochPtr,
                                0u, width, height,
                                clearR, clearG, clearB, clearA,
                                INVALID_U16, 0.0f, 0.0f, 1.0f, 1.0f, false,
                                whiteTex_, telem))
                        {
                            lastFrameDirectToScreen_ = true;
                            sceneFboValid_ = false;
                            executedJitArm_ = render::JIT_ARM_UFE_PULL;
                            telem.directScreenCount++;
                            if (kParam != 0ULL) telem.ttMisses++;
                            return commandCount;
                        }
                    }
                }
            }

            // Direct-to-Screen Bypass for ALL Animated Resolutions (1080p, 1440p, 4K) when no Post-FX:
            // Eliminates entire sceneFbo_ draw + fullscreen blit (saves 16.6 MB/frame @ 1080p, 66.4 MB/frame @ 4K!).
            // When paused, allowDirectToScreen_==false forces 1 clean render into sceneFbo_ -> SelectionTool & Zobrist 100% coherent!
            const bool directToScreen = canDirectScanout && (!hasOffscreenPasses) && (staticPrefixCount == 0u);
            if (!directToScreen)
            {
                ensure_scene_fbo_color(sceneFbo_, sceneTex_, sceneDepthRbo_, sceneW_, sceneH_, width, height);
                sceneFboValid_ = true;
            }
            else
            {
                lastFrameDirectToScreen_ = true;
                sceneFboValid_ = false;
                telem.directScreenCount++;
            }

            // Overdraw-Gated Hardware Front-to-Back Early-Z (reusing areaStats computed once above!)
            const u32 opaqueNonRootCount = std::bit_cast<u32>(areaStats.z);
            const float opaqueAreaSum    = areaStats.x;
            const float totalAreaSum     = areaStats.y;
            const bool hasFullCoverOpaque = (areaStats.w > 0.5f);
            const bool hasSpec = (streamCapsMask & QCMD_HAS_SPEC) != 0u;
            const bool hasBackdropSpec = (streamCapsMask & QCMD_HAS_BACKDROP) != 0u;
            const bool heuristicEarlyZ =
                hasFullCoverOpaque ||
                (opaqueAreaSum > screenArea * 1.65f) ||
                (hasSpec && opaqueAreaSum >= screenArea * 0.75f && totalAreaSum >= screenArea * 2.40f);
            // OffscreenCanvas uses depth:false (saves 8.3 MB/frame D24S8 realloc on transferToImageBitmap),
            // so Hardware Early-Z runs strictly on offscreen sceneFbo_ where sceneDepthRbo_ is lazily attached.
            // Never reorder opaque layers ahead of backdrop-reading specs (Adjustment Layer / backdrop-filter / Blend::Shader)!
            const bool useEarlyZ = (!directToScreen) &&
                                   (!hasGroupPasses) &&
                                   (!hasBackdropSpec) &&
                                   (opaqueNonRootCount >= 1u) &&
                                   (staticPrefixCount == 0u) &&
                                   ((activeRegimeSig_ != 0ULL)
                                        ? (activeJitArm_ == render::JIT_ARM_DIRECT_EARLY_Z)
                                        : heuristicEarlyZ);
            executedJitArm_ = (staticPrefixCount > 0u)
                ? render::JIT_ARM_PREFIX_TT
                : (useEarlyZ ? render::JIT_ARM_DIRECT_EARLY_Z : render::JIT_ARM_DIRECT_PAINTER);
            // Lazy sceneDepthRbo_: allocated ONLY when offscreen sceneFbo_ actually uses Early-Z (saves 16.6 MB @ 4K!)
            if (!directToScreen && useEarlyZ)
            {
                ensure_scene_fbo_depth_attached(sceneFbo_, sceneDepthRbo_, width, height);
            }

            auto &slotCmdBuckets = slotCmdBuckets_;
            if (needSlotBuckets)
            {
                slotCmdBuckets.reset();
                const u32 minCi = rootFolded ? 1u : 0u;
                slotCmdBuckets.reserve(qs.stream_max_slot() + 1u, commandCount);
                for (i32 cIdx = static_cast<i32>(commandCount) - 1; cIdx >= static_cast<i32>(minCi); --cIdx)
                {
                    const u32 s = qp.meta[cIdx].slot;
                    if (s != ROOT_SLOT_SENTINEL)
                    {
                        slotCmdBuckets.add<false>(s, static_cast<u32>(cIdx));
                    }
                }
            }

            const float stageScaleX = (pos.stage_w() > 0.0f)
                ? (static_cast<float>(width) / pos.stage_w()) : 1.0f;
            const float stageScaleY = (pos.stage_h() > 0.0f)
                ? (static_cast<float>(height) / pos.stage_h()) : 1.0f;

            PassContext execCtx{
                *this,
                width, height, commandCount,
                pos, state, qs,
                plan, frameDirty,
                bgR, bgG, bgB, bgA,
                needSlotBuckets ? &slotCmdBuckets : nullptr,
                qp,
                directToScreen ? 0u : sceneFbo_,
                clearR, clearG, clearB, clearA,
                rootFolded,
                useEarlyZ,
                canDirectScanout,
                streamCapsMask,
                stageScaleX,
                stageScaleY
            };

            auto store_surface_tt = [&](Key ttKey, GLuint restoreFbo) noexcept {
                cache::Entry<cache::GpuSurface> *slot = gpuSurfaceTT_.allocate(ttKey);
                slot->payload.width = width;
                slot->payload.height = height;
                ensure_fbo_target(slot->payload.fbo, slot->payload.tex,
                                  slot->payload.width, slot->payload.height,
                                  width, height, GL_LINEAR);
                glBindFramebuffer(GL_READ_FRAMEBUFFER, sceneFbo_);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slot->payload.fbo);
                glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                glBindFramebuffer(GL_FRAMEBUFFER, restoreFbo);
                gpuState_.invalidate_fbo();
                slot->flags = cache::TT_FLAG_VALID;
                gpuSurfaceTT_.advance_generation();
            };

            // Visual-Only Bypass (plan.passCount == 0u): 0 stage FX passes -> direct ClearScene + single DirectDrawSpan!
            targetStack_.clear();
            if (plan.passCount == 0u)
            {
                timeline::runtime::RenderPass primaryClear{};
                primaryClear.kind = timeline::runtime::RuntimePassKind::ClearScene;
                primaryClear.outputTarget = 0u;
                primaryClear.width = width;
                primaryClear.height = height;
                exec_clear_pass(primaryClear, execCtx);
                if (commandCount > 0u)
                {
                    dispatch_direct_draw_span<false>(
                        Span<timeline::runtime::RenderPass>(nullptr, 0u), execCtx);
                }
                if constexpr (kStoreFullTT)
                {
                    if (allowFullFrameTT && kParam != 0ULL && sceneTex_ != 0)
                    {
                        store_surface_tt(kParam, 0);
                    }
                }
                if (kParam != 0ULL) telem.ttMisses++;
                return commandCount;
            }

            const timeline::runtime::RenderPass *p = plan.passes.data();
            bool prefixHit = false;

            if constexpr (kAllowPrefix)
            {
                const Key staticPrefixKey = zobristPyramid_.static_draw_prefix_key();
                if (staticPrefixCount > 0u && staticPrefixKey != 0ULL)
                {
                    cache::Entry<cache::GpuSurface> *hit = gpuSurfaceTT_.probe_if_direct(
                        staticPrefixKey,
                        [&](const cache::GpuSurface &s) { return s.matches(width, height); });
                    if (hit != nullptr)
                    {
                        glBindFramebuffer(GL_READ_FRAMEBUFFER, hit->payload.fbo);
                        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, sceneFbo_);
                        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
                        gpuState_.invalidate_fbo();
                        prefixHit = true;
                    }
                    else
                    {
                        exec_clear_pass(*p, execCtx);
                        dispatch_direct_draw_span<false>(
                            Span(p + 1, staticPrefixCount), execCtx
                        );
                        store_surface_tt(staticPrefixKey, sceneFbo_);
                    }
                    p += 1u + staticPrefixCount;
                }
            }

            // Live Ping-Pong Surface Ownership (0 or 1): eliminates ALL redundant full-res CopyScene passes
            // between consecutive FuseFxChain / BloomPyramid / Blur stages (0 effect logic modified!).
            u8 liveSceneTarget = 0u;
            targetStack_.clear();
            auto &scopes = execCtx.pos.scopes();
            auto skip_to_matching_end = [](const timeline::runtime::RenderPass *cur) noexcept -> const timeline::runtime::RenderPass * {
                u32 depth = 1u;
                ++cur;
                while (cur->kind != timeline::runtime::RuntimePassKind::Sentinel)
                {
                    if (cur->kind == timeline::runtime::RuntimePassKind::BeginGroup) ++depth;
                    else if (cur->kind == timeline::runtime::RuntimePassKind::EndGroup)
                    {
                        if (--depth == 0u) return cur + 1;
                    }
                    ++cur;
                }
                return cur;
            };

            while (p->kind != timeline::runtime::RuntimePassKind::Sentinel)
            {
                // ============================================================
                // COMPOSITE ENTITY (DIV) TIER-1 (0-FBO PULL) & TIER-2 (ISOLATED RT)
                // Strict Cold-Path Contract + SSOT targetStack_ (Stage FBOs never mutated!)
                // ============================================================
                if (p->kind == timeline::runtime::RuntimePassKind::PullGroup)
                {
                    const u16 gid = static_cast<u16>(p->slot);
                    assert(gid < scopes.groupCount);
                    if (scopes.eval[gid].visible)
                    {
                        const GLuint parentDstFbo = active_surface_fbo(liveSceneTarget, execCtx.primaryFbo);
                        const bool pullOk = execute_pull_group(
                            gid, qp, commandCount, parentDstFbo,
                            execCtx.width, execCtx.height,
                            active_origin_x(), active_origin_y(),
                            execCtx.scaleX, execCtx.scaleY,
                            whiteTex_, telem);
                        assert(pullOk);
                        (void)pullOk;
                    }
                    ++p;
                    continue;
                }

                if (p->kind == timeline::runtime::RuntimePassKind::BeginGroup)
                {
                    const u16 gid = static_cast<u16>(p->slot);
                    assert(gid < scopes.groupCount);
                    const auto &gd = scopes.desc[gid];
                    const auto &ge = scopes.eval[gid];
                    if (!ge.visible || ge.rtWidth == 0u || ge.rtHeight == 0u)
                    {
                        p = skip_to_matching_end(p);
                        continue;
                    }
                    const u32 rtW = static_cast<u32>(ge.rtWidth);
                    const u32 rtH = static_cast<u32>(ge.rtHeight);
                    // O(1) pre-baked GRP_ISO_HAS_SHADER_CHILD check; cold-path media epoch keyed directly into grpTtKey
                    const bool canCacheGrpTT =
                        (ge.liveSubtreeKey != 0ULL) &&
                        ((gd.isoFlags & (timeline::GRP_ISO_HAS_FX | timeline::GRP_ISO_DYNAMIC_XFORM | timeline::GRP_ISO_HAS_SHADER_CHILD)) == 0u) &&
                        !(zobristPyramid_.taintedSlotsBB & scopes.memberBB[gid]).any() &&
                        (static_cast<u64>(rtW) * static_cast<u64>(rtH) * 4ULL <= kGpuSurfaceTTMaxFrameBytes);
                    const Key grpTtKey = canCacheGrpTT
                        ? hzobrist_mix64(ge.liveSubtreeKey ^
                                         (static_cast<Key>(mediaEpoch_) * 0x9E3779B97F4A7C15ULL) ^
                                         (static_cast<Key>(gid + 1u) * 0xD6E8FEB86659FD93ULL) ^
                                         (static_cast<Key>(rtW) << 32) ^ static_cast<Key>(rtH))
                        : 0ULL;
                    if (canCacheGrpTT && grpTtKey != 0ULL)
                    {
                        cache::Entry<cache::GpuSurface> *hit = gpuSurfaceTT_.probe_if_direct(
                            grpTtKey, [&](const cache::GpuSurface &s) { return s.matches(rtW, rtH); });
                        if (hit != nullptr)
                        {
                            const GLuint parentDstFbo = active_surface_fbo(liveSceneTarget, execCtx.primaryFbo);
                            composite_group_texture(
                                hit->payload.tex, ge.worldAabb.x0, ge.worldAabb.y0, rtW, rtH,
                                gd, ge, parentDstFbo, execCtx.width, execCtx.height,
                                active_origin_x(), active_origin_y(), execCtx.scaleX, execCtx.scaleY);
                            telem.ttHits++;
                            p = skip_to_matching_end(p);
                            continue;
                        }
                    }

                    const u32 rtIdxA = acquire_group_rt(rtW, rtH);
                    const u32 rtIdxB = acquire_group_rt(rtW, rtH);
                    const auto &ra = groupRtPool_[rtIdxA];
                    const auto &rb = groupRtPool_[rtIdxB];
                    const RenderSurfaceFrame frame = make_surface_frame(
                        ra.fbo, rb.fbo, ra.tex, rb.tex, rtIdxA, rtIdxB, rtW, rtH,
                        ge.worldAabb.x0, ge.worldAabb.y0, grpTtKey,
                        execCtx.primaryFbo, execCtx.width, execCtx.height,
                        gid, liveSceneTarget, (canCacheGrpTT && grpTtKey != 0ULL) ? 1u : 0u);
                    targetStack_.push(frame);

                    execCtx.primaryFbo = ra.fbo;
                    execCtx.width      = rtW;
                    execCtx.height     = rtH;
                    liveSceneTarget    = 0u;

                    gpuState_.bind_framebuffer(ra.fbo, rtW, rtH);
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    ++p;
                    continue;
                }

                if (p->kind == timeline::runtime::RuntimePassKind::EndGroup)
                {
                    assert(!targetStack_.empty());
                    const RenderSurfaceFrame top = targetStack_.pop();
                    const u16 topGid = sf_group_id(top);
                    const auto &gd = scopes.desc[topGid];
                    const auto &ge = scopes.eval[topGid];
                    const u32 rtW = sf_w(top);
                    const u32 rtH = sf_h(top);
                    const float topOx = sf_ox(top);
                    const float topOy = sf_oy(top);
                    GLuint groupTex = sf_tex(top, liveSceneTarget & 1u);
                    u32 rtBVar = sf_rt(top, 1u);
                    groupTex = apply_group_own_fx(gd, groupTex, sf_rt(top, 0u), rtBVar, rtW, rtH, telem);

                    if (sf_store_tt(top) != 0u && top[0] != 0ULL && groupTex != 0u)
                    {
                        const GLuint srcFbo = (groupTex == sf_tex(top, 0u)) ? sf_fbo(top, 0u) : groupRtPool_[rtBVar].fbo;
                        if (srcFbo != 0u)
                        {
                            cache::Entry<cache::GpuSurface> *ttSlot = gpuSurfaceTT_.allocate(top[0]);
                            ttSlot->payload.width = rtW;
                            ttSlot->payload.height = rtH;
                            ensure_fbo_target(ttSlot->payload.fbo, ttSlot->payload.tex,
                                              ttSlot->payload.width, ttSlot->payload.height,
                                              rtW, rtH, GL_LINEAR);
                            glBindFramebuffer(GL_READ_FRAMEBUFFER, srcFbo);
                            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ttSlot->payload.fbo);
                            glBlitFramebuffer(0, 0, static_cast<GLint>(rtW), static_cast<GLint>(rtH),
                                              0, 0, static_cast<GLint>(rtW), static_cast<GLint>(rtH),
                                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
                            glBindFramebuffer(GL_FRAMEBUFFER, 0);
                            gpuState_.invalidate_fbo();
                            ttSlot->flags = cache::TT_FLAG_VALID;
                            gpuSurfaceTT_.advance_generation();
                        }
                    }

                    execCtx.primaryFbo = sf_prev_primary(top);
                    execCtx.width      = sf_prev_w(top);
                    execCtx.height     = sf_prev_h(top);
                    liveSceneTarget    = sf_prev_live(top);

                    const GLuint parentDstFbo = active_surface_fbo(liveSceneTarget, execCtx.primaryFbo);
                    const Spec* grpProjSpec = (gd.ownerSlot != INVALID_U16) ? &execCtx.pos.specs().at<false>(gd.ownerSlot) : nullptr;
                    const bool grpHasProj = (grpProjSpec != nullptr) && grpProjSpec->has_project() && (groupTex != 0u);
                    effect_registry::Proj grpProj;
                    Vec4f grpProjRect, grpProjXf;
                    bool grpProjValid = false;
                    if (grpHasProj)
                    {
                        if (read_surface_proj(*grpProjSpec, static_cast<float>(execCtx.width), static_cast<float>(execCtx.height),
                                              execCtx.scaleX, execCtx.scaleY, grpProj))
                        {
                            const float lcx = topOx + static_cast<float>(rtW) * 0.5f;
                            const float lcy = topOy + static_cast<float>(rtH) * 0.5f;
                            const float wcx = ge.xform.a * lcx + ge.xform.c * lcy + ge.xform.tx;
                            const float wcy = ge.xform.b * lcx + ge.xform.d * lcy + ge.xform.ty;
                            const float gsx = std::hypot(ge.xform.a, ge.xform.b);
                            const float gsy = std::hypot(ge.xform.c, ge.xform.d);
                            const float gRot = std::atan2(ge.xform.b, ge.xform.a);
                            const float gW = static_cast<float>(rtW) * gsx;
                            const float gH = static_cast<float>(rtH) * gsy;
                            const Vec4f gRect{ wcx - gW * 0.5f, wcy - gH * 0.5f, gW, gH };
                            const Vec4f gXf{ wcx, wcy, gRot, 0.0f };
                            grpProjValid = grpProj.transform(gRect, gXf, grpProjRect, grpProjXf);
                        }
                    }
                    if (grpProjValid && grpProj.layerMode != 2u)
                    {
                        gpuState_.bind_framebuffer(parentDstFbo, execCtx.width, execCtx.height);
                        gpuState_.set_scissor<false>();
                        gpuState_.set_depth_test<false>();
                        execute_item_proj_spec(*grpProjSpec, gd.ownerSlot, groupTex, grpProj, grpProjRect, grpProjXf, ge.worldOpacity, whiteTex_);
                    }
                    composite_group_texture(
                        groupTex, topOx, topOy, rtW, rtH,
                        gd, ge, parentDstFbo, execCtx.width, execCtx.height,
                        active_origin_x(), active_origin_y(), execCtx.scaleX, execCtx.scaleY);
                    if (grpProjValid && grpProj.layerMode == 2u)
                    {
                        gpuState_.bind_framebuffer(parentDstFbo, execCtx.width, execCtx.height);
                        gpuState_.set_scissor<false>();
                        gpuState_.set_depth_test<false>();
                        execute_item_proj_spec(*grpProjSpec, gd.ownerSlot, groupTex, grpProj, grpProjRect, grpProjXf, ge.worldOpacity, whiteTex_);
                    }
                    release_group_rt(sf_rt(top, 0u));
                    if (rtBVar != INVALID_U32) release_group_rt(rtBVar);
                    ++p;
                    continue;
                }

                if (p->kind == timeline::runtime::RuntimePassKind::DrawLayer && p->outputTarget == 0)
                {
                    if (liveSceneTarget != 0u) [[unlikely]]
                    {
                        timeline::runtime::RenderPass syncPass{};
                        syncPass.kind = timeline::runtime::RuntimePassKind::CopyScene;
                        syncPass.inputTarget = liveSceneTarget;
                        syncPass.outputTarget = 0u;
                        syncPass.width = execCtx.width;
                        syncPass.height = execCtx.height;
                        exec_copy_pass<false>(syncPass, execCtx);
                        gpuState_.bind_texture<0>(0);
                        liveSceneTarget = 0u;
                    }
                    u32 spanCount = 1;
                    if (!hasOffscreenPasses)
                    {
                        while ((p + spanCount)->kind != timeline::runtime::RuntimePassKind::Sentinel)
                        {
                            ++spanCount;
                        }
                    }
                    else
                    {
                        while ((p + spanCount)->kind == timeline::runtime::RuntimePassKind::DrawLayer &&
                               (p + spanCount)->outputTarget == 0)
                        {
                            ++spanCount;
                        }
                    }
                    dispatch_direct_draw_span<false>(
                        Span(p, spanCount), execCtx
                    );
                    p += spanCount;
                    continue;
                }

                // Semantic BloomPyramid Execution (0 lookahead peephole, 0 redundant CopyScene via liveSceneTarget ping-pong!):
                // Jimenez SIGGRAPH 2014 Linear HDR (GL_R11F_G11F_B10F) Extract -> Downsample -> In-Place Upsample -> Composite
                if (p->kind == timeline::runtime::RuntimePassKind::BloomPyramid)
                {
                    (void)execute_bloom_pass(p, plan, execCtx, liveSceneTarget, canDirectScanout, telem);
                    ++p;
                    continue;
                }

                // Direct Pre-Validated FuseFxChain Execution (0 float->u16 decoding, 0 redundant CopyScene via liveSceneTarget!)
                if (p->kind == timeline::runtime::RuntimePassKind::FuseFxChain)
                {
                    const u32 passW = targetStack_.empty() ? p->width : execCtx.width;
                    const u32 passH = targetStack_.empty() ? p->height : execCtx.height;
                    const u32 fxBegin = p->slot;
                    const u32 fxLen = static_cast<u32>(p->kernelIndex);
                    assert(fxBegin + fxLen <= plan.stageFxCount && fxLen > 0u);
                    const u8 firstInTarget = (p->inputTarget == 0u) ? liveSceneTarget : p->inputTarget;
                    const u8 finalOutTarget = p->outputTarget;

                    const u32 liveRegGen = scene_rt().regime_rcu().read().generation;
                    if (__builtin_expect(liveRegGen != prewarmedRegimeGen_, 0))
                    {
                        // Non-blocking KHR_parallel_shader_compile Lookahead (eliminates 64ms synchronous hitch!)
                        frameJit_.lookaheadCompiled += fuseGpu_.step_lookahead_precompile(gpuState_, scene_rt().regime_rcu().read(), currentFrameNowMs_, 1500.0, 2u);
                        prewarmedRegimeGen_ = liveRegGen;
                    }
                    auto& planRcu = fuseGpu_.plan_rcu();
                    planRcu.staging().compile_or_patch(
                        planRcu.read(), plan.stageFxCalls.data() + fxBegin, fxLen,
                        passW, passH, effect_algebra::TileSum::full_active(), &execCtx.pos.fx_arena());
                    planRcu.publish();
                    const auto& fplan = planRcu.read();
                    telem.stageFxFusedCount++;
                    telem.cpuFoldedFxCount += fplan.totalCpuFolded;

                    // Track whether any non-barrier epoch has a proven TapeSpec ready for Tier-2 Constant Folding
                    bool anyEpochInvariant = false;
                    for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
                    {
                        if (fplan.epochs[ei].isGeomBarrier != 0u) continue;
                        if (fuseGpu_.epoch_has_invariant_spec(fplan.epochs[ei]))
                        {
                            anyEpochInvariant = true;
                            break;
                        }
                    }
                    if (anyEpochInvariant) lastFrameHadInvariantTape_ = true;

                    // Tier-2 Hot-Regime Constant-Folding Specialization (Background Async Compile, 0ms VSync stall)
                    if (activeRegimeSig_ != 0ULL &&
                        (activeJitTier_ == render::JIT_TIER_QUEUED || activeJitTier_ == render::JIT_TIER_COMPILING))
                    {
                        if (auto* jitEntry = frameJit_.find_entry(activeRegimeSig_))
                        {
                            bool allReady = true;
                            bool anyTriggered = false;
                            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
                            {
                                if (fplan.epochs[ei].isGeomBarrier != 0u) continue;
                                if (!fuseGpu_.is_tier2_ready(gpuState_, fplan.epochs[ei]))
                                {
                                    allReady = false;
                                    fuseGpu_.request_tier2_async(gpuState_, fplan, fplan.epochs[ei]);
                                    anyTriggered = true;
                                }
                                else
                                {
                                    anyTriggered = true;
                                }
                            }
                            if (allReady && anyTriggered)
                            {
                                jitEntry->tier2State = render::JIT_TIER_HOT_SPEC;
                                activeJitTier_ = render::JIT_TIER_HOT_SPEC;
                            }
                            else if (anyTriggered && jitEntry->tier2State == render::JIT_TIER_QUEUED)
                            {
                                jitEntry->tier2State = render::JIT_TIER_COMPILING;
                                activeJitTier_ = render::JIT_TIER_COMPILING;
                            }
                        }
                    }

                    u8 curTarget = firstInTarget;
                    const bool isTailToScreen = canDirectScanout &&
                                                targetStack_.empty() &&
                                                ((p + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel) &&
                                                (finalOutTarget == 0u);

                    // PHA 3 (A1): L2-Resident Tiled Multi-Pass Ping-Pong (512x512 FBO pair = 2 MB inside GPU L2 Cache!):
                    // Governed by Jit (JIT_ARM_L2_TILED) + exact u_srcChunkClamp -> 0 garbage-pixel border bleed!
                    u16 l2HaloPx = 0u;
                    constexpr u64 kL2MinPixels = arch::kIsMobile ? (1280ULL * 720ULL) : (3840ULL * 2160ULL);
                    constexpr u64 kL2BudgetThresh = arch::kL2TileBudgetBytes;
                    bool canL2Tile = targetStack_.empty() &&
                                     (activeJitArm_ == render::JIT_ARM_L2_TILED || activeRegimeSig_ == 0ULL) &&
                                     (fplan.epochCount >= 3u ||
                                      (fplan.epochCount >= 2u && static_cast<u64>(passW) * static_cast<u64>(passH) >= kL2MinPixels)) &&
                                     (static_cast<u64>(passW) * static_cast<u64>(passH) * 4ULL > kL2BudgetThresh);
                    if (canL2Tile)
                    {
                        u32 totalHalo = 0u;
                        for (u32 ei = 0u; ei < fplan.epochCount && canL2Tile; ++ei)
                        {
                            const auto& ep = fplan.epochs[ei];
                            if (ep.isGeomBarrier != 0u ||
                                (ep.auxMask & (effect_algebra::AUX_MIP_PYRAMID | effect_algebra::AUX_HISTORY_RING)) != 0ULL)
                            {
                                canL2Tile = false;
                                break;
                            }
                            if (ei == 0u) continue; // Epoch 0 reads full-res source texture (unbounded UV ok!)
                            const u32 sEnd = static_cast<u32>(ep.stageBegin) + static_cast<u32>(ep.stageCount);
                            for (u32 si = ep.stageBegin; si < sEnd; ++si)
                            {
                                const effect::Stage& st = fplan.stages[si];
                                if (st.abiStage == 2u) continue; // Pure point-wise ABI_COLOR: 0 halo!
                                const float* td = fplan.paramTape.data() + ((static_cast<u32>(ep.tapeVec4Begin) + static_cast<u32>(st.tapeVec4Offset)) * 4u);
                                if (st.kernelOrdinal == effect_algebra::KERNEL_ORD_AFFINE_2D)
                                {
                                    if (td[6] > 0.5f) { canL2Tile = false; break; } // Tiled/mirrored wrap
                                    const float dx = (__builtin_fabsf(td[0] - 1.0f) * 0.5f + __builtin_fabsf(td[1]) * 0.5f + __builtin_fabsf(td[4])) * static_cast<float>(p->width);
                                    const float dy = (__builtin_fabsf(td[2]) * 0.5f + __builtin_fabsf(td[3] - 1.0f) * 0.5f + __builtin_fabsf(td[5])) * static_cast<float>(p->height);
                                    totalHalo += static_cast<u32>(std::ceil(max(dx, dy))) + 2u;
                                }
                                else if (st.kernelOrdinal == effect_algebra::KERNEL_ORD_INTRO ||
                                         st.kernelOrdinal == effect_algebra::KERNEL_ORD_OUTRO)
                                {
                                    if (td[0] > 0.0001f && td[4] > 0.001f) { canL2Tile = false; break; }
                                }
                                else
                                {
                                    canL2Tile = false;
                                    break;
                                }
                                if (totalHalo > 96u) { canL2Tile = false; break; }
                            }
                        }
                        if (canL2Tile) l2HaloPx = static_cast<u16>(totalHalo);
                    }

                    if (canL2Tile)
                    {
                        // Uses per-Render l2Grid_
                        constexpr u32 kBudget = (kL2TileDim - 64u) * (kL2TileDim - 64u) * 2u * 4u;
                        if (l2Grid_.fullW != p->width || l2Grid_.fullH != p->height || l2Grid_.haloPx != l2HaloPx)
                        {
                            l2Grid_.compute(p->width, p->height, l2HaloPx, kBudget, 2u, 4u, kL2TileDim);
                        }
                        if (l2Grid_.chunkCount > 1u && l2Grid_.maxHaloW <= kL2TileDim && l2Grid_.maxHaloH <= kL2TileDim)
                        {
                            const u32 tileBufW = l2Grid_.maxHaloW;
                            const u32 tileBufH = l2Grid_.maxHaloH;
                            ensure_l2_tile_fbos(tileBufW, tileBufH);
                            const GLuint firstInTex = resolve_source_tex(firstInTarget, get_scene_tex_id());
                            const u8 finalDstTarget = (finalOutTarget != 0u && finalOutTarget != firstInTarget)
                                ? finalOutTarget
                                : static_cast<u8>(1u - firstInTarget);
                            GLuint finalFbo = 0u;
                            if (isTailToScreen)
                            {
                                finalFbo = 0u;
                                lastFrameDirectToScreen_ = true;
                                sceneFboValid_ = false;
                                telem.directScreenCount++;
                            }
                            else
                            {
                                PassRenderTarget* ft = bind_pass_target<false>(finalDstTarget, p->width, p->height, get_scene_fbo_id());
                                finalFbo = ft ? ft->fbo : get_scene_fbo_id();
                            }

                            const float invW = 1.0f / static_cast<float>(p->width);
                            const float invH = 1.0f / static_cast<float>(p->height);
                            static constexpr float kFullXform[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
                            gpuState_.set_blend<false>();
                            gpuState_.set_depth_test<false>();
                            gpuState_.bind_vao(get_quad_vao());

                            for (u32 ci = 0u; ci < l2Grid_.chunkCount; ++ci)
                            {
                                const TileChunk& tc = l2Grid_.chunks[ci];
                                const u32 glHy0  = p->height - (static_cast<u32>(tc.haloY0) + static_cast<u32>(tc.haloH));
                                const u32 glDstY = p->height - (static_cast<u32>(tc.y0) + static_cast<u32>(tc.h));
                                const float haloDstXform[4] = {
                                    static_cast<float>(tc.haloX0) * invW,
                                    static_cast<float>(glHy0)     * invH,
                                    static_cast<float>(tc.haloW)  * invW,
                                    static_cast<float>(tc.haloH)  * invH
                                };
                                const float haloSrcXform[4] = {
                                    static_cast<float>(tc.haloX0) * invW,
                                    static_cast<float>(glHy0)     * invH,
                                    static_cast<float>(tileBufW)  * invW,
                                    static_cast<float>(tileBufH)  * invH
                                };
                                const float coreDstXform[4] = {
                                    static_cast<float>(tc.x0)     * invW,
                                    static_cast<float>(glDstY)    * invH,
                                    static_cast<float>(tc.w)      * invW,
                                    static_cast<float>(tc.h)      * invH
                                };
                                const float invTileW = 1.0f / static_cast<float>(tileBufW);
                                const float invTileH = 1.0f / static_cast<float>(tileBufH);
                                const float haloSrcClamp[4] = {
                                    0.5f * invTileW,
                                    0.5f * invTileH,
                                    max(0.5f, static_cast<float>(tc.haloW) - 0.5f) * invTileW,
                                    max(0.5f, static_cast<float>(tc.haloH) - 0.5f) * invTileH
                                };

                                u32 tilePing = 0u;
                                // Epoch 0: full-res firstInTex -> l2TileFbo_[0] (in GPU L2!)
                                gpuState_.set_scissor<false>();
                                gpuState_.bind_framebuffer(l2TileFbo_[0], tc.haloW, tc.haloH);
                                if constexpr (arch::kAggressiveTbdrDiscard) {
                                    gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                                }
                                fuseGpu_.run(gpuState_, fplan, fplan.epochs[0], firstInTex, haloDstXform, kFullXform, kFullXform);
                                glDrawArrays(GL_TRIANGLES, 0, 3);

                                // Epochs 1..K-2: L2-resident ping-pong l2TileFbo_[0] <-> l2TileFbo_[1] (0 DRAM!)
                                for (u32 ei = 1u; ei + 1u < fplan.epochCount; ++ei)
                                {
                                    const u32 nextPing = tilePing ^ 1u;
                                    gpuState_.bind_framebuffer(l2TileFbo_[nextPing], tc.haloW, tc.haloH);
                                    if constexpr (arch::kAggressiveTbdrDiscard) {
                                        gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
                                    }
                                    fuseGpu_.run(gpuState_, fplan, fplan.epochs[ei], l2TileTex_[tilePing], haloDstXform, haloSrcXform, haloSrcClamp);
                                    glDrawArrays(GL_TRIANGLES, 0, 3);
                                    tilePing = nextPing;
                                }

                                // Final Epoch K-1: write exact interior core (dstX, glDstY, w, h) straight into finalFbo!
                                glBindFramebuffer(GL_FRAMEBUFFER, finalFbo);
                                glViewport(static_cast<GLint>(tc.x0), static_cast<GLint>(glDstY),
                                           static_cast<GLsizei>(tc.w), static_cast<GLsizei>(tc.h));
                                gpuState_.currentFbo = finalFbo;
                                gpuState_.currentViewportW = 0u; // force restore on next bind_framebuffer
                                gpuState_.currentViewportH = 0u;
                                gpuState_.set_scissor<true>();
                                glScissor(static_cast<GLint>(tc.x0), static_cast<GLint>(glDstY),
                                          static_cast<GLsizei>(tc.w), static_cast<GLsizei>(tc.h));
                                fuseGpu_.run(gpuState_, fplan, fplan.epochs[fplan.epochCount - 1u],
                                                 l2TileTex_[tilePing], coreDstXform, haloSrcXform, haloSrcClamp);
                                glDrawArrays(GL_TRIANGLES, 0, 3);
                            }
                            executedJitArm_ = render::JIT_ARM_L2_TILED;
                            gpuState_.set_scissor<false>();
                            gpuState_.bind_texture<0>(0);
                            gpuState_.invalidate_fbo();
                            curTarget = finalDstTarget;
                            if (!lastFrameDirectToScreen_)
                            {
                                if (finalOutTarget == 0u) liveSceneTarget = curTarget;
                            }
                            ++p;
                            continue;
                        }
                    }

                    execute_fuse_epoch_loop(
                        fplan, curTarget, finalOutTarget, passW, passH,
                        isTailToScreen, execCtx, telem, liveSceneTarget);
                    ++p;
                    continue;
                }

                // Single-pass execution with liveSceneTarget remapping + Direct-to-Screen CompositeSceneBlur tail scanout!
                timeline::runtime::RenderPass adj = *p;
                if (!targetStack_.empty())
                {
                    if (adj.width == width && adj.height == height)
                    {
                        adj.width  = execCtx.width;
                        adj.height = execCtx.height;
                    }
                    else if (width > 0u && height > 0u)
                    {
                        adj.width  = max<u32>(1u, (adj.width  * execCtx.width)  / width);
                        adj.height = max<u32>(1u, (adj.height * execCtx.height) / height);
                    }
                }
                if (adj.inputTarget == 0u && liveSceneTarget != 0u)
                {
                    adj.inputTarget = liveSceneTarget;
                }
                if (adj.kind == timeline::runtime::RuntimePassKind::ClearScene && adj.outputTarget == 0u)
                {
                    liveSceneTarget = 0u;
                }
                else if (adj.kind == timeline::runtime::RuntimePassKind::CompositeSceneBlur && adj.outputTarget == 0u)
                {
                    if (canDirectScanout && targetStack_.empty() &&
                        (p + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel && clearA >= 0.999f)
                    {
                        const GLuint blurTex = resolve_source_tex(adj.inputTarget, get_scene_tex_id());
                        gpuState_.bind_framebuffer(0u, adj.width, adj.height);
                        gpuState_.set_scissor<false>();
                        gpuState_.set_blend<false>();
                        gpuState_.set_depth_test<false>();
                        gpuState_.bind_vao(get_quad_vao());
                        gpuState_.use_program(copyProgram_);
                        gpuState_.bind_texture<0>(blurTex);
                        glDrawArrays(GL_TRIANGLES, 0, 3);
                        gpuState_.bind_texture<0>(0);
                        lastFrameDirectToScreen_ = true;
                        sceneFboValid_ = false;
                        telem.directScreenCount++;
                        ++p;
                        continue;
                    }
                    adj.outputTarget = liveSceneTarget;
                }
                else if ((adj.kind == timeline::runtime::RuntimePassKind::CompositeBlur ||
                          adj.kind == timeline::runtime::RuntimePassKind::CompositeGlow) &&
                         adj.outputTarget == 0u)
                {
                    adj.outputTarget = liveSceneTarget;
                }

                const u8 kind = static_cast<u8>(adj.kind);
                assert(kind < SINGLE_PASS_KIND_COUNT);
                dispatch_single_pass(kind, adj, execCtx);
                if (adj.kind == timeline::runtime::RuntimePassKind::ClearScene &&
                    adj.outputTarget == 0u &&
                    targetStack_.empty() &&
                    !rootFolded &&
                    commandCount > 0u &&
                    qp.meta[0].slot == ROOT_SLOT_SENTINEL &&
                    (p + 1)->kind != timeline::runtime::RuntimePassKind::DrawLayer)
                {
                    gpuState_.bind_framebuffer(execCtx.primaryFbo, execCtx.width, execCtx.height);
                    gpuState_.set_scissor<false>();
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_blend<true>();
                    gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(execCtx.width, execCtx.height, 0.0f);
                    push_render_command<RENDER_CAP_NONE>(pos, qp, 0u, glyphAtlasTex_, whiteTex_, 0u);
                    flush_batch_pass(whiteTex_);
                }
                ++p;
            }

            if (!lastFrameDirectToScreen_ && liveSceneTarget != 0u)
            {
                // Zero-Copy Offscreen Double-Buffer Swap (0ns, 0 VRAM bandwidth!):
                // When liveSceneTarget==1 has exact matching full-res RGBA8 target and no depth RBO on sceneFbo_,
                // swap FBO/Tex handles directly so sceneFbo_/sceneTex_ owns the finished frame without a 1080p/4K CopyScene!
                if (liveSceneTarget == 1u &&
                    sceneDepthRbo_ == 0u &&
                    passTargets_[1].fbo != 0u && passTargets_[1].tex != 0u &&
                    passTargets_[1].width == width && passTargets_[1].height == height &&
                    sceneFbo_ != 0u && sceneTex_ != 0u &&
                    sceneW_ == width && sceneH_ == height)
                {
                    const GLuint tmpFbo = sceneFbo_;
                    const GLuint tmpTex = sceneTex_;
                    sceneFbo_ = passTargets_[1].fbo;
                    sceneTex_ = passTargets_[1].tex;
                    passTargets_[1].fbo = tmpFbo;
                    passTargets_[1].tex = tmpTex;
                    gpuState_.invalidate_fbo();
                    gpuState_.bind_texture<0>(0);
                }
                else
                {
                    timeline::runtime::RenderPass copyPass{};
                    copyPass.kind = timeline::runtime::RuntimePassKind::CopyScene;
                    copyPass.inputTarget = liveSceneTarget;
                    copyPass.outputTarget = 0u;
                    copyPass.width = width;
                    copyPass.height = height;
                    exec_copy_pass<false>(copyPass, execCtx);
                    gpuState_.bind_texture<0>(0);
                }
            }

            if constexpr (kStoreFullTT)
            {
                if (allowFullFrameTT && kParam != 0ULL && sceneTex_ != 0 && !plan.hasLinearTransition())
                {
                    store_surface_tt(kParam, 0);
                }
            }

            if (kParam != 0ULL)
            {
                if constexpr (kAllowPrefix)
                {
                    telem.ttHits   += static_cast<u32>(prefixHit);
                    telem.ttMisses += static_cast<u32>(!prefixHit);
                }
                else
                {
                    telem.ttMisses++;
                }
            }
            return commandCount;
        }
#else
        (void)width; (void)height; (void)commandCount; (void)qp;
        (void)plan; (void)frameDirty; (void)bgR; (void)bgG; (void)bgB; (void)bgA;
        (void)sharedRender; (void)telem; (void)kParam; (void)streamCapsMask;
        return commandCount;
#endif
    }

    u32 render_effect_preview(
        const char* effectId,
        u32 srcTexId,
        u32 width,
        u32 height,
        double nowMs,
        double durMs,
        float bassLevelOverride,
        i32 bassHitOverride,
        u8* dstRgba) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || !dstRgba || srcTexId == 0u || width == 0u || height == 0u)
            return 0u;

        auto &pv = preview_scratch();
        auto &previewFrame = pv.previewFrame;
        MultiArray<float, 4> bgRgba{};
        bool isBackground = false;
        if (!timeline::runtime::build_standalone_effect_frame(
                effectId, nowMs, durMs, width, height,
                bassLevelOverride, bassHitOverride,
                previewFrame, bgRgba, isBackground))
        {
            return 0u;
        }

        const u32 rtIdxA = acquire_group_rt(width, height);
        const u32 rtIdxB = acquire_group_rt(width, height);
        const PassRenderTarget &ra = groupRtPool_[rtIdxA];
        const PassRenderTarget &rb = groupRtPool_[rtIdxB];

        gpuState_.set_scissor<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.set_blend<false>();
        gpuState_.bind_vao(quadVao_);
        gpuState_.bind_framebuffer(ra.fbo, width, height);

        if (isBackground)
        {
            glClearColor(bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3]);
            glClear(GL_COLOR_BUFFER_BIT);
            const u32 inset = max<u32>(4u, min(width, height) / 7u);
            const u32 iw = (width > inset * 2u) ? (width - inset * 2u) : width;
            const u32 ih = (height > inset * 2u) ? (height - inset * 2u) : height;
            glViewport(static_cast<GLint>(inset), static_cast<GLint>(inset),
                       static_cast<GLsizei>(iw), static_cast<GLsizei>(ih));
            gpuState_.currentViewportW = 0u;
            gpuState_.currentViewportH = 0u;
            gpuState_.use_program(copyProgram_);
            gpuState_.bind_texture<0>(static_cast<GLuint>(srcTexId));
            glDrawArrays(GL_TRIANGLES, 0, 3);
            gpuState_.bind_texture<0>(0);
            gpuState_.bind_framebuffer(ra.fbo, width, height);
        }
        else
        {
            gpuState_.discard_color_attachment(GL_FRAMEBUFFER);
            gpuState_.use_program(copyProgram_);
            gpuState_.bind_texture<0>(static_cast<GLuint>(srcTexId));
            glDrawArrays(GL_TRIANGLES, 0, 3);
            gpuState_.bind_texture<0>(0);
        }

        const RenderSurfaceFrame previewSurf = make_surface_frame(
            ra.fbo, rb.fbo, ra.tex, rb.tex, rtIdxA, rtIdxB, width, height);
        targetStack_.push(previewSurf);

        auto &previewFxPlans = pv.previewFxPlans;
        auto &previewFxIdx = pv.previewFxIdx;
        Telemetry previewTelem{};
        QuadPlanes emptyQp{};
        u8 liveSceneTarget = 0u;
        const bool prevLastDirect = lastFrameDirectToScreen_;
        const bool prevSceneValid = sceneFboValid_;
        lastFrameDirectToScreen_ = false;

        Position<> &previewPos = scene_pos();
        PassContext previewCtx{
            *this,
            width, height, 0u,
            previewPos, *previewPos.state(), scene_mgr().gpuQuadStream(),
            previewFrame, frameDirty_,
            bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3],
            nullptr, emptyQp,
            ra.fbo,
            bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3],
            true, false, false, 0u,
            1.0f, 1.0f
        };

        const timeline::runtime::RenderPass *p = previewFrame.passes.data();
        while (p->kind != timeline::runtime::RuntimePassKind::Sentinel)
        {
            if (p->kind == timeline::runtime::RuntimePassKind::ClearScene)
            {
                ++p;
                continue;
            }
            if (p->kind == timeline::runtime::RuntimePassKind::BloomPyramid)
            {
                (void)execute_bloom_pass(p, previewFrame, previewCtx, liveSceneTarget, false, previewTelem);
                ++p;
                continue;
            }
            if (p->kind == timeline::runtime::RuntimePassKind::FuseFxChain)
            {
                const u32 fxBegin = p->slot;
                const u32 fxLen = static_cast<u32>(p->kernelIndex);
                const u8 firstIn = (p->inputTarget == 0u) ? liveSceneTarget : p->inputTarget;
                const u8 finalOut = p->outputTarget;
                const u32 nextIdx = previewFxIdx ^ 1u;
                previewFxPlans[nextIdx].compile_or_patch(
                    previewFxPlans[previewFxIdx],
                    previewFrame.stageFxCalls.data() + fxBegin, fxLen,
                    width, height, effect_algebra::TileSum::full_active(), &previewPos.fx_arena());
                previewFxIdx = nextIdx;
                execute_fuse_epoch_loop(
                    previewFxPlans[nextIdx], firstIn, finalOut, width, height,
                    false, previewCtx, previewTelem, liveSceneTarget, false);
                ++p;
                continue;
            }

            timeline::runtime::RenderPass adj = *p;
            if (adj.inputTarget == 0u && liveSceneTarget != 0u)
            {
                adj.inputTarget = liveSceneTarget;
            }
            if ((adj.kind == timeline::runtime::RuntimePassKind::CompositeBlur ||
                 adj.kind == timeline::runtime::RuntimePassKind::CompositeGlow ||
                 adj.kind == timeline::runtime::RuntimePassKind::CompositeSceneBlur) &&
                adj.outputTarget == 0u)
            {
                adj.outputTarget = liveSceneTarget;
            }
            const u8 kind = static_cast<u8>(adj.kind);
            if (kind < SINGLE_PASS_KIND_COUNT)
            {
                dispatch_single_pass(kind, adj, previewCtx);
            }
            ++p;
        }

        (void)targetStack_.pop();
        lastFrameDirectToScreen_ = prevLastDirect;
        sceneFboValid_ = prevSceneValid;

        glBlendEquation(GL_FUNC_ADD);
        gpuState_.set_blend<false>();
        gpuState_.set_scissor<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.bind_vao(0);

        const GLuint finalFbo = (liveSceneTarget == 0u) ? ra.fbo : rb.fbo;
        glBindFramebuffer(GL_READ_FRAMEBUFFER, finalFbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height),
                     GL_RGBA, GL_UNSIGNED_BYTE, dstRgba);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        gpuState_.invalidate_fbo();
        gpuState_.invalidate_texture<0>();

        release_group_rt(rtIdxA);
        release_group_rt(rtIdxB);
        return 1u;
#else
        (void)effectId; (void)srcTexId; (void)width; (void)height;
        (void)nowMs; (void)durMs; (void)bassLevelOverride; (void)bassHitOverride; (void)dstRgba;
        return 0u;
#endif
    }

        using FramePolicyExecFn = u32 (*)(
            Impl &,
            u32, u32, u32,
            Position<> &,
            const StateInfo<> &,
            const QuadStream &,
            const QuadPlanes &,
            const timeline::runtime::Frame<> &,
            const FrameDirty<> &,
            float, float, float, float,
            RenderState &,
            Telemetry &,
            Key,
            u16) noexcept;

        template <u32 ContractFlags>
        static u32 execute_policy_thunk(
            Impl &self,
            u32 width, u32 height, u32 commandCount,
            Position<> &pos,
            const StateInfo<> &state,
            const QuadStream &qs,
            const QuadPlanes &qp,
            const timeline::runtime::Frame<> &plan,
            const FrameDirty<> &frameDirty,
            float bgR, float bgG, float bgB, float bgA,
            RenderState &sharedRender,
            Telemetry &telem,
            Key kParam,
            u16 streamCapsMask) noexcept
        {
            return self.execute_policy<ContractFlags>(
                width, height, commandCount, pos, state, qs, qp, plan, frameDirty,
                bgR, bgG, bgB, bgA, sharedRender, telem, kParam, streamCapsMask);
        }

        template <usize... Is>
        static constexpr MultiArray<FramePolicyExecFn, sizeof...(Is)> make_frame_contract_lut(std::index_sequence<Is...>) noexcept
        {
            return MultiArray<FramePolicyExecFn, sizeof...(Is)>{{
                &execute_policy_thunk<canonicalize_contract_flags(static_cast<u32>(Is))>...
            }};
        }

        static inline const auto& frame_contract_lut() noexcept
        {
            static constexpr auto kLut =
                make_frame_contract_lut(std::make_index_sequence<FRAME_FLAG_COMB_COUNT>{});
            return kLut;
        }
    void blit_scene_to_screen(u32 width, u32 height) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        gpuState_.bind_framebuffer(0, width, height);
        gpuState_.set_scissor<false>();
        gpuState_.set_blend<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.use_program(copyProgram_);
        gpuState_.bind_vao(quadVao_);
        gpuState_.bind_texture<0>(sceneTex_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
#else
        (void)width; (void)height;
#endif
    }

    template <typename Mask>
    u32 execute_frame(
        u32 width, u32 height,
        u32 compositeMode,
        u32 useNativeRenderPlan,
        u32 commandCount,
        u32 staticPrefixCount,
        u32 staticKey,
        u32 dirtyRectCount,
        float bgR, float bgG, float bgB, float bgA,
        u32 blitToScreen) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || width == 0 || height == 0)
            return 0;

        const double tRenderStart = gpuState_.now_ms();
        currentFrameTimeSec_ = static_cast<float>(currentFrameNowMs_ * 0.001);
        Position<> &pos = scene_pos();
        currentFrameBass_ = pos.music_script().sample_level(
            currentFrameNowMs_ >= 0.0 ? currentFrameNowMs_ : 0.0);
        sync_glyph_atlas();
        ensure_scene_fbo_color(sceneFbo_, sceneTex_, sceneDepthRbo_, sceneW_, sceneH_, width, height);
        const QuadStream &qs = scene_mgr().gpuQuadStream();
        const QuadPlanes qp = qs.planes();
        RenderState &sharedRender = scene_render_state();
        const timeline::runtime::Frame<> &plan = runtime_frame();
        const FrameDirty<> &frameDirty = frameDirty_;

        (void)useNativeRenderPlan; (void)staticPrefixCount; (void)staticKey; (void)dirtyRectCount;
        allowDirectToScreen_ = false;
        const u32 contractFlags =
            (compositeMode == static_cast<u32>(CompositeFrameMode::ReuseScene) && sceneFboValid_)
                ? FRAME_FLAG_NONE
                : ((compositeMode == static_cast<u32>(CompositeFrameMode::DirtyRedraw) && frameDirty.hasScissor && sceneFboValid_)
                       ? (FRAME_FLAG_SPATIAL_DIRTY | FRAME_FLAG_TIME_TAINTED)
                       : FRAME_FLAG_SCENE_INVALID);
        const u32 drawnCount = frame_contract_lut()[contractFlags](
            *this,
            width, height, commandCount, pos, *pos.state(), qs, qp,
            plan, frameDirty, bgR, bgG, bgB, bgA,
            sharedRender, sinkTelemetry_, 0ULL,
            qs.stream_caps_mask());

        if (blitToScreen != 0)
        {
            blit_scene_to_screen(width, height);
        }

        constexpr double MIN_RENDER_TIME_MS = 0.0001;
        const double tRenderEnd = gpuState_.now_ms();
        double renderMs = tRenderEnd - tRenderStart;
        if (renderMs <= 0.0) renderMs = MIN_RENDER_TIME_MS;
        telemetry_record_frame_time(renderMs);
        scene_telem().cpuTimeMs = renderMs;
        return drawnCount;
#else
        (void)width; (void)height; (void)compositeMode; (void)useNativeRenderPlan;
        (void)commandCount; (void)staticPrefixCount; (void)staticKey; (void)dirtyRectCount;
        (void)bgR; (void)bgG; (void)bgB; (void)bgA; (void)blitToScreen;
        return commandCount;
#endif
    }
    template <typename Mask>
    u32 render_timeline_frame(
        double nowMs,
        u32 width, u32 height,
        u32 frameTick,
        u32 sceneValid,
        float bgR, float bgG, float bgB, float bgA,
        u32 blitToScreen) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        // Lọc ranh giới duy nhất ở cổng ngoài — toàn bộ phần dưới chạy theo Hợp Đồng Tất Định (0 null check, 0 fallback!)
        if (!initialized_ || width == 0 || height == 0)
            return 0;
        const double tFrameStart = gpuState_.now_ms();
        instanced_batch().begin_frame();
        static_assert(std::is_same_v<Mask, DefaultSlotMask>, "Renderer requires unified DefaultSlotMask");
        Position<Mask> &pos = scene_pos();
        SharedState &ss = scene_shared();
        Telemetry &telem = scene_telem();
        QuadStream &quadStream = scene_mgr().gpuQuadStream();

        const bool isSeeked = ((ss.flags & (SHARED_FLAG_SEEKED | SHARED_FLAG_LOOPED)) != 0u) ||
                              (lastNowMs_ >= 0.0 && (nowMs < lastNowMs_ || abs_val(nowMs - lastNowMs_) > SEEK_DELTA_THRESHOLD_MS));

        // Reset sạch số liệu đo đạc khi tua về đầu hoặc lặp timeline (GEMINI.md Rule 5)
        if (lastNowMs_ >= 0.0 && nowMs < lastNowMs_)
        {
            telem.ttHits = 0;
            telem.ttMisses = 0;
            telem.zobristBreakers = 0;
            telem.noneCount = 0;
            telem.fullCount = 0;
            telem.dirtyCount = 0;
            telem.frameIndex = 0;
            gpuSurfaceTT_.invalidate_entries();
            regimeAtlasTT_.invalidate_entries();
            std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
            regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
            reprojPrevRegimeSig_ = 0ULL;
#endif
            if (itemSpecPlanTT_) itemSpecPlanTT_->invalidate_entries();
            zobristPyramid_.clear();
            lastParamKey_ = 0;
            lastL0RegimeToken_ = 0ULL;
            lastL0VisualExactKey_ = 0ULL;
            lastW_ = 0;
            lastH_ = 0;
            lastCmdCount_ = 0;
            prevFrameHadPostFx_ = false;
            cachedFboForScissor_ = 0;
            frameDirty_.clear_all();
            dirty256_.invalidate_seed();
        }
        if (isSeeked || sceneValid == 0 || width != lastW_ || height != lastH_)
        {
            const bool fboResMismatch =
                (sceneW_ != 0u && (sceneW_ != width || sceneH_ != height)) ||
                (passTargets_[1].width != 0u && (passTargets_[1].width != width || passTargets_[1].height != height));
            if (fboResMismatch)
            {
                release_transient_fbos();
            }
            else
            {
                gpuSurfaceTT_.invalidate_entries();
                regimeAtlasTT_.invalidate_entries();
                std::memset(regimeAtlasOwnerKey_.data(), 0, sizeof(regimeAtlasOwnerKey_));
                regimeAtlasNextSlot_ = 0u;
#if defined(STOCKCUT_ARCH_MOBILE)
                reprojPrevRegimeSig_ = 0ULL;
#endif
                if (itemSpecPlanTT_) itemSpecPlanTT_->invalidate_entries();
            }
            zobristPyramid_.clear();
            lastParamKey_ = 0;
            lastL0RegimeToken_ = 0ULL;
            lastL0VisualExactKey_ = 0ULL;
            lastCmdCount_ = 0;
            prevFrameHadPostFx_ = false;
            sceneFboValid_ = false;
            cachedFboForScissor_ = 0;
            frameDirty_.clear_all();
            dirty256_.invalidate_seed();
            ss.flags &= ~(SHARED_FLAG_SEEKED | SHARED_FLAG_LOOPED);
        }
        // 1. Advance timeline position (stepTo) - O(1) branchless query (5 - 15 nanoseconds)
        const TimePoint nextTimeMs = static_cast<TimePoint>(nowMs);
        StateInfo<Mask> &nextSt = *reinterpret_cast<StateInfo<Mask>*>(timeline_position_advance(nextTimeMs));
        // ========================================================================
        // TẦNG 0: O(1) ZERO-LOOP ZOBRIST CIRCUIT BREAKER SKIP (STOCKFISH INVARIANT)
        // ========================================================================
        auto &scopes = pos.scopes();
        const bool hasIsolatedGroups    = scopes.has_active_isolated_group(nextSt.activeBB);
        const bool hasActiveGroupMotion = scopes.has_active_dynamic_group(nextSt.activeBB);
        const bool hasActiveGroupFx     = scopes.has_active_fx_group(nextSt.activeBB);

        auto presentZobristSkip = [&](Key skipKey, u32 visCnt, u32 fxCnt, double minSkipMs,
                                      u32 stageFxCnt, u32 bloomOps, u32 cmdCnt, bool recordUfe) noexcept -> u32 {
            if (blitToScreen != 0u)
            {
                gpuTimer_.begin_frame_probe(0ULL, executedJitArm_, activeJitTier_, tFrameStart);
                blit_scene_to_screen(width, height);
            }
            const double tSkipEnd = gpuState_.now_ms();
            if (blitToScreen != 0u)
            {
                gpuTimer_.end_frame_probe(tSkipEnd);
                vsyncPacer_.on_frame_presented(tSkipEnd);
            }
            double skipMs = tSkipEnd - tFrameStart;
            if (skipMs <= 0.0) skipMs = minSkipMs;
            telemetry_record_frame_time(skipMs);
            telem.cpuTimeMs = skipMs;
            write_telemetry_frame_header(telem, nowMs, frameTick, skipKey, visCnt, fxCnt, width, height);
            sync_jit_telemetry(telem);
            if (recordUfe)
            {
                telem.regimePlanHits   = quadStream.regime_plan_hits();
                ss.ufeDrawCalls        = 0u;
                ss.ufeStageFxCount     = stageFxCnt;
                ss.ufeBloomOps         = bloomOps;
                ss.ufeCpuFolded        = telem.cpuFoldedFxCount;
                ss.ufeDirectPullFrames = telem.unifiedPullCount;
                ss.activeQuadCount     = cmdCnt;
                ss.activeVisualCount   = visCnt;
            }
            telem.zobristBreakers++;
            telem.renderMode = TELEMETRY_MODE_NONE;
            telem.noneCount++;
            lastNowMs_ = nowMs;
            return (lastCmdCount_ > 0u) ? lastCmdCount_ : cmdCnt;
        };

        const bool isStaticTopology = (sceneValid != 0) && (!isSeeked) &&
                                      (width == lastW_) && (height == lastH_) &&
                                      (lastParamKey_ != 0ULL) && (sceneTex_ != 0) &&
                                      sceneFboValid_ && (nowMs >= lastNowMs_) &&
                                      (!pos.has_render_dirty()) &&
                                      (pos.regime_token() == lastL0RegimeToken_) &&
                                      (pos.specs().epoch() == lastL0SpecsEpoch_) &&
                                      (pos.units().epoch() == lastL0UnitsEpoch_) &&
                                      (nextSt.visualExactKey == lastL0VisualExactKey_);
        vsyncPacer_.begin_frame(width, height, gpuTimer_.emaGpuMs);
        const auto activeIntrinsicVis = nextSt.activeBB & pos.template by_dynamic_axis_bb<DynamicAxis::IntrinsicVisual>();
        const auto activeDynamicFxBB = nextSt.activeBB & scene_rt().dynamic_fx_slots_bb();
        const bool hasActiveVisualMotion = nextSt.dirtyBB.any() || activeIntrinsicVis.any() || activeDynamicFxBB.any() || hasActiveGroupMotion;
        const bool animatedPlayback = (ss.playbackState == PLAYBACK_PLAYING) && hasActiveVisualMotion;
        if (isStaticTopology && !hasActiveVisualMotion)
        {
            return presentZobristSkip(lastParamKey_, nextSt.activeCount, 0u, MIN_SKIP_L0_TIME_MS, 0u, 0u, 0u, false);
        }
        // Only collect groupAuxMask AFTER L0 skip miss AND ONLY if an FX group is actually active!
        u64 groupAuxMask = 0ULL;
        if (hasActiveGroupFx)
        {
            for (u32 g = 0u; g < scopes.groupCount; ++g)
            {
                const auto &gd = scopes.desc[g];
                if ((gd.isoFlags & timeline::GRP_ISO_HAS_FX) != 0u &&
                    gd.ownerSlot != INVALID_U16 &&
                    (scopes.memberBB[g] & nextSt.activeBB).any())
                {
                    groupAuxMask |= pos.specs().template at<false>(gd.ownerSlot).auxMask;
                }
            }
        }
        // 2. Direct Pure SoA QuadPlanes Packing + Composite Entity (div) Evaluation
        //    Builds exact viewport-space quads & shapes text BEFORE computing tight Group AABBs!
        static_assert(std::is_same_v<Mask, DefaultSlotMask>, "Renderer requires unified DefaultSlotMask");
        currentFrameNowMs_   = nowMs;
        currentFrameTimeSec_ = static_cast<float>(nowMs * 0.001);
        currentFrameBass_    = pos.music_script().sample_level(nowMs >= 0.0 ? nowMs : 0.0);
        // P2-3: Pin static CSS surfaces to identical UBO pages (0B upload), rotate across 4 pages when animated (0 GPU sync stall!)
        if (surfFrameHadUpload_ && surfFramePagesUsed_ <= 2u)
        {
            const u32 step = max<u32>(1u, surfFramePagesUsed_);
            surfBasePage_ = (surfBasePage_ + step) & (kSurfPageCount - 1u);
        }
        surfPage_            = surfBasePage_;
        surfFramePagesUsed_  = 0u;
        surfFrameHadUpload_  = false;
        surfBatchStart_      = 0u;
        surfBatchCount_      = 0u;
        surfBatchDynTex_     = 0u;
        {
            const float stMin = min(max(1.0f, pos.stage_w()), max(1.0f, pos.stage_h()));
            currentUnitScale_ = min(static_cast<float>(width), static_cast<float>(height)) / stMin;
        }
        auto textBinder = [&](u32 slot, float scaleX, u16 &outGlyphSlot, u32 &outAtlasTex) noexcept {
            ensure_slot_text_shaped(slot, scaleX);
            const u32 gSlot = get_slot_glyph_cache(slot);
            outGlyphSlot = static_cast<u16>((gSlot > 0 && gSlot <= MAX_GLYPH_CACHE_SLOTS)
                ? gSlot
                : ((slot % (MAX_TIMELINE_SLOTS - 1u)) + 1u));
            outAtlasTex = get_glyph_atlas_tex_id();
        };
        auto texLookup = [&](u32 slot, u32 resId) noexcept -> u32 {
            u32 texId = get_slot_texture(slot);
            if (!texId && resId != 0u)
            {
                texId = get_resource_texture(resId);
            }
            return texId;
        };
        const u32 cmdCount = quadStream.build_from_position(
            pos, nextSt, width, height, nowMs, textBinder, texLookup, [this](u32 tid) noexcept { return is_texture_opaque(tid); });
        if (scopes.needs_frame_eval())
        {
            const QuadPlanes qpPre = quadStream.planes();
            const auto activeVisualExpr = (quadStream.emitted_bb() & pos.eval_visible_bb());
            const float gScaleX = (pos.stage_w() > 0.0f) ? (static_cast<float>(width) / pos.stage_w()) : 1.0f;
            const float gScaleY = (pos.stage_h() > 0.0f) ? (static_cast<float>(height) / pos.stage_h()) : 1.0f;
            scopes.evaluate_groups(
                nowMs,
                activeVisualExpr,
                width, height,
                gScaleX, gScaleY,
                [&](u32 s, Rect<float> &outBox) noexcept -> bool {
                    // Invariant-by-Construction: evaluate_groups ONLY invokes getLiveLeafBox for isolated groups!
                    const u32 ci = quadStream.cmd_index_of(s);
                    assert(ci < cmdCount);
                    if (qpPre.meta[ci].visible == 0u) return false;
                    const Vec4f r4 = qpPre.rect4[ci];
                    if (r4.z <= 0.0f || r4.w <= 0.0f) return false;
                    float padPx = 0.0f;
                    if ((qpPre.flags[ci] & QCMD_HAS_SPEC) != 0u)
                    {
                        padPx = static_cast<float>(pos.specs().template at<false>(s).padPx) * currentUnitScale_;
                    }
                    if (qpPre.meta[ci].opCode == CMD_DRAW_TEXT) padPx += max(16.0f * currentUnitScale_, r4.w * 0.12f);
                    float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                    float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                    compute_quad_outer_and_inner(r4, qpPre.xform4[ci], padPx, false,
                                                 ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                    outBox = Rect<float>{ ox0, oy0, ox1, oy1 };
                    return true;
                },
                [&](u32 s) noexcept -> Key {
                    return pos.slot_leaf_hash(s);
                },
                &pos.keyframe_arena(),
                currentFrameBass_,
                &pos.music_script());
            if (scopes.hasAnyDynamicGroup != 0u)
            {
                quadStream.apply_passthrough_group_transforms(scopes);
            }
        }
        // Dynamic Scale-Aware Vector <path> Re-Rasterization (O(1) zero-cost skip when 0 paths exist!):
        // Physically increases vector pixel count (512 -> 1024 -> 2048) whenever transform: scale magnifies a <path>.
        if (pos.paths().active_count() > 0u) [[unlikely]]
        {
            const QuadPlanes qpPath = quadStream.planes();
            for (u32 ci = 0u; ci < cmdCount; ++ci)
            {
                const QuadMeta &pm = qpPath.meta[ci];
                if (pm.opCode == CMD_DRAW_PATH && pm.visible != 0u && pm.slot != ROOT_SLOT_SENTINEL)
                {
                    const Vec4f pr4 = qpPath.rect4[ci];
                    if (ensure_path_slot_resolution(pm.slot, pr4.z, pr4.w))
                    {
                        lastL0VisualExactKey_ = 0ULL;
                    }
                }
            }
        }
        ss.commandCount = cmdCount;
        const QuadPlanes qp = quadStream.planes();
        const u16 streamCapsMask = quadStream.stream_caps_mask();

        // 3. Unified Stage-Effect & Composite-Group DAG Evaluation (Pillar 3):
        //    - Visual-Only Bypass: 0 active stage FX AND 0 isolated groups -> 0 ns in Timeline::Runtime!
        //    - Effects-Only Mode: skips FrameItem[N] memcpy + slotMap scatter + elapsedMsF loop!
        timeline::runtime::Frame<> &plan = runtime_frame();
        // Invariant: dynamicFxSlotsBB_ is a strict subset of postFxSlotsBB_ -> single bitboard AND!
        const bool hasActiveStageFx = (nextSt.activeBB & scene_rt().post_fx_slots_bb()).any();
        if (!hasActiveStageFx && !hasIsolatedGroups)
        {
            plan.set_empty_visual_only(nowMs);
        }
        else
        {
            scene_rt().renderEffectsOnly(pos, nowMs, width, height, plan);
        }
        const u64 frameAuxMask = quadStream.stream_aux_mask() | plan.stageAuxMask | groupAuxMask;

        // ====================================================================
        // GIAI ĐOẠN 3: QUYẾT ĐỊNH SỚM AUX_* & DIRECT SCANOUT (TRƯỚC ZOBRIST & DIRTY!)
        // ====================================================================
#if defined(__EMSCRIPTEN__)
        // Lazy 32-band Audio FFT UBO upload (binding 5): 0 cost when no spectrum active!
        if (const AudioMap &am = pos.music_script();
            am.has_spectrum() || (frameAuxMask & effect_algebra::AUX_AUDIO_FFT) != 0ULL)
        {
            alignas(16) float fft32[AUDIO_FFT_BANDS];
            am.sample_spectrum_32(nowMs >= 0.0 ? nowMs : 0.0, fft32);
            fuseGpu_.upload_audio_fft(gpuState_, fft32);
        }
        // Lazy Temporal Feedback History Ring + Bounded Warmup (K <= 12 frames on Seek!)
        const bool usesHistoryRing = (frameAuxMask & effect_algebra::AUX_HISTORY_RING) != 0ULL;
        if (usesHistoryRing) [[unlikely]]
        {
            ensure_fbo_target(historyFbo_[0], historyTex_[0], historyW_[0], historyH_[0], width, height, GL_LINEAR);
            ensure_fbo_target(historyFbo_[1], historyTex_[1], historyW_[1], historyH_[1], width, height, GL_LINEAR);
            if (isSeeked && !inHistoryWarmup_)
            {
                inHistoryWarmup_ = true;
                for (u32 hi = 0u; hi < 2u; ++hi)
                {
                    gpuState_.bind_framebuffer(historyFbo_[hi], width, height);
                    gpuState_.set_scissor<false>();
                    glClearColor(bgR, bgG, bgB, bgA);
                    glClear(GL_COLOR_BUFFER_BIT);
                }
                constexpr double kWarmupDtMs = 1000.0 / 60.0;
                const u32 kSteps = (nowMs > kWarmupDtMs)
                    ? min<u32>(12u, static_cast<u32>(nowMs / kWarmupDtMs))
                    : 0u;
                for (u32 ks = kSteps; ks >= 1u; --ks)
                {
                    const double tWarm = max(0.0, nowMs - static_cast<double>(ks) * kWarmupDtMs);
                    render_timeline_frame<Mask>(tWarm, width, height, frameTick, 0u, bgR, bgG, bgB, bgA, 0u);
                }
                const u32 res = render_timeline_frame<Mask>(nowMs, width, height, frameTick, 0u, bgR, bgG, bgB, bgA, blitToScreen);
                inHistoryWarmup_ = false;
                return res;
            }
            fuseGpu_.bind_prev_tex(gpuState_, historyTex_[historyReadIdx_]);
        }
#else
        const bool usesHistoryRing = false;
#endif

        const bool hasGroupPassesInPlan =
            plan.passKindMask.has(timeline::runtime::RuntimePassKind::BeginGroup) ||
            plan.passKindMask.has(timeline::runtime::RuntimePassKind::PullGroup);
        const bool hasPostProcessingEffect = (plan.activeEffectCount > 0 || plan.hasPostProcessingEffect() || hasGroupPassesInPlan);
        const bool postFxJustEnded = prevFrameHadPostFx_ && !hasPostProcessingEffect;
        const u32 visualLayersCount = nextSt.activeVisualCount;
        const auto movingVisBB = (nextSt.dirtyBB | activeIntrinsicVis) - pos.template by_type_bb<MediaType::Audio>();
        const u32 movingVisCount = movingVisBB.popcount();
        const u32 curRootColorPacked = pos.active_root_color_packed() ^ ss.activeBgColorRgba;

        const u32 fxCount = plan.activeEffectCount;
        const bool hasBassReactiveItem = (plan.hasBassReactiveItem != 0);
        const bool hasZoomTiltBass = ((plan.hasZoomTiltBass & 1u) != 0);
        const bool canDirectBase = (!usesHistoryRing) && (blitToScreen != 0u) &&
                                   (animatedPlayback || (blitToScreen == 2u && hasActiveVisualMotion));
        const bool willBeDirectNoPost = canDirectBase && !hasPostProcessingEffect;

        // Pure-Reader Zobrist Pyramid Builder (called BEFORE FrameJit/Dirty256 on coherency paths
        // so L2 Zobrist hits skip 100% of area-stats, JIT bandit, and tile classification!)
        auto buildCoherencyParamKey = [&]() noexcept -> Key {
            zobristPyramid_.build_leaf_hashes(pos, nextSt, activeDynamicFxBB);
            Key dynamicFlowKey = 0ULL;
            if ((streamCapsMask & QCMD_FLOW_TEXT) != 0u) [[unlikely]]
            {
                const auto &fa = pos.flows();
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    if ((qp.flags[ci] & QCMD_FLOW_TEXT) == 0u) continue;
                    const QuadMeta m = qp.meta[ci];
                    const u64 flHash = fa.compute_state_hash(m.slot, nowMs, pos.slot_block(m.slot), currentFrameBass_);
                    const Key flowTok = hzobrist_channel_token_T<HZobristChannel::Resource>(static_cast<u32>(m.slot), flHash);
                    dynamicFlowKey ^= flowTok;
                    zobristPyramid_.bind_slot_resource(m.slot, flowTok, true);
                }
            }
            const Key envKey = hzobrist_viewport_env(
                width, height,
                telem.styleEpoch,
                telem.fontsVer,
                0u,
                telem.mediaVer ^ mediaEpoch_,
                curRootColorPacked);
            if (plan.passCount > 0u)
                zobristPyramid_.build_pyramid(plan, envKey, scopes);
            else
                zobristPyramid_.build_pyramid_from_quads(qp.meta, cmdCount, envKey);

            Key kp = zobristPyramid_.root_hash() ^ dynamicFlowKey ^ plan.effectDynamicZobrist;
            if (scopes.frameDynamicKey != 0ULL) kp = hzobrist_mix64(kp ^ scopes.frameDynamicKey);
            if (scopes.anyFxVisible != 0u || hasActiveGroupFx)
            {
                const u64 qTime = static_cast<u64>(static_cast<i64>(nowMs * 10.0));
                kp ^= hzobrist_mix64(qTime * SPLITMIX_MUL1);
            }
            if (hasBassReactiveItem)
            {
                const auto &script = pos.music_script();
                if (script.totalSamples > 0)
                {
                    const u32 qLvl = static_cast<u32>(clamp(currentFrameBass_ * BASS_QUANT_MAX_F32, 0.0f, BASS_QUANT_MAX_F32));
                    u64 bassHash = static_cast<u64>(qLvl);
                    if (hasZoomTiltBass)
                    {
                        bassHash = (bassHash << 1) | static_cast<u64>(script.sample_hit_index(nowMs) & 1u);
                    }
                    kp ^= hzobrist_mix64(bassHash * SPLITMIX_MUL1);
                }
            }
            kp |= static_cast<Key>(kp == 0ULL);
            return kp;
        };

        // TẦNG 1 (L2) ZOBRIST BREAKER SKIP: Evaluated BEFORE FrameJit/AreaStats/Dirty256!
        Key kParam = 0ULL;
        bool kParamBuilt = false;
        if (!willBeDirectNoPost)
        {
            kParam = buildCoherencyParamKey();
            kParamBuilt = true;
            if (blitToScreen != 0u && sceneValid != 0 && !isSeeked && !hasBassReactiveItem &&
                sceneFboValid_ && kParam == lastParamKey_ && width == lastW_ && height == lastH_)
            {
                lastL0RegimeToken_    = pos.regime_token();
                lastL0SpecsEpoch_     = pos.specs().epoch();
                lastL0UnitsEpoch_     = pos.units().epoch();
                lastL0VisualExactKey_ = nextSt.visualExactKey;
                return presentZobristSkip(kParam, visualLayersCount, fxCount, MIN_SKIP_L2_TIME_MS,
                                          plan.stageFxCount, plan.bloomOpCount, cmdCount, true);
            }
        }

        // ====================================================================
        // CONTINUOUS SELF-EVALUATING FRAME JIT: REGIME FINGERPRINT & ARM BANDIT
        // Evaluates structural Feature in < 20ns (0 nowMs -> stable per regime)
        // and lets Jit empirically select the fastest Bit-Exact (MAE=0) GPU route!
        // ====================================================================
        const float jitScreenArea = max(1.0f, static_cast<float>(width) * static_cast<float>(height));
        const bool jitRootFolded = ((streamCapsMask & QCMD_ROOT_FOLDED) != 0u) && (cmdCount > 0u);
        const auto jitArea = quadStream.stream_area_stats(jitScreenArea, jitRootFolded, streamCapsMask);
        const u32 jitOpaqueCount = std::bit_cast<u32>(jitArea.z);
        const float jitOpaqueArea = jitArea.x;
        const float jitTotalArea  = jitArea.y;
        const bool hasProjective = (streamCapsMask & QCMD_HAS_PROJ) != 0u;
        constexpr u64 kDirty256MinPixels = arch::kIsMobile ? (1280ULL * 720ULL) : (1920ULL * 1080ULL);
        const bool localized256GeomOk =
            (!isSeeked) && (sceneValid != 0u) && (!usesHistoryRing) && (!hasPostProcessingEffect) &&
            (!hasIsolatedGroups) && (!hasActiveGroupMotion) && (!hasProjective) &&
            (blitToScreen != 0u) && (plan.passCount == 0u) && (cmdCount > 0u) &&
            (movingVisCount > 0u) && (movingVisCount * 2u < visualLayersCount) &&
            (static_cast<u64>(width) * static_cast<u64>(height) >= kDirty256MinPixels);

        // Compute structural stage-FX topology key (100% independent of nowMs / animated floats!)
        const auto activePostFxBB = nextSt.activeBB & scene_rt().post_fx_slots_bb();
        u64 stageTopoKey = (static_cast<u64>(plan.activeEffectCount) << 32) |
                           (static_cast<u64>(plan.stageFxCount) << 16) |
                           static_cast<u64>(plan.passCount);
        activePostFxBB.for_each_active([&](u32 s) noexcept {
            stageTopoKey = hash_mix64(stageTopoKey, static_cast<u64>(s) * 0x9E3779B97F4A7C15ULL);
        });

        u32 staticPrefixEst = 0u;
        if (!hasIsolatedGroups && hasPostProcessingEffect && plan.passCount >= 2u &&
            plan.passes[0].kind == timeline::runtime::RuntimePassKind::ClearScene &&
            plan.passes[0].outputTarget == 0u)
        {
            const u32 slotCapEst = pos.capacity_slots();
            for (u32 pi = 1u; pi < plan.passCount; ++pi)
            {
                const auto& rp = plan.passes[pi];
                if (rp.kind != timeline::runtime::RuntimePassKind::DrawLayer || rp.outputTarget != 0u) break;
                if (rp.slot < slotCapEst && (movingVisBB.test_bit(rp.slot) || activeDynamicFxBB.test_bit(rp.slot))) break;
                ++staticPrefixEst;
            }
        }
        const u8 staticPrefixBucket =
            (staticPrefixEst >= 8u) ? 3u : ((staticPrefixEst >= 4u) ? 2u : ((staticPrefixEst >= 2u) ? 1u : 0u));

        render::Feature jitDesc{};
        jitDesc.width              = width;
        jitDesc.height             = height;
        jitDesc.stageFxTopoKey     = stageTopoKey;
        jitDesc.cmdCount           = cmdCount;
        jitDesc.movingVisCount     = movingVisCount;
        jitDesc.visualLayersCount  = visualLayersCount;
        jitDesc.opaqueOverdrawQ4   = static_cast<u32>(clamp((jitOpaqueArea / jitScreenArea) * 16.0f, 0.0f, 127.0f));
        jitDesc.totalOverdrawQ4    = static_cast<u32>(clamp((jitTotalArea  / jitScreenArea) * 16.0f, 0.0f, 127.0f));
        jitDesc.streamCapsMask     = static_cast<u8>(streamCapsMask & 0x7Fu);
        jitDesc.hasPostFx          = hasPostProcessingEffect ? 1u : 0u;
        jitDesc.staticPrefixBucket = staticPrefixBucket;
        jitDesc.epochCount         = static_cast<u8>(min<u32>(7u, plan.stageFxCount));
        const Key regimeSig        = jitDesc.compute_sig();

        u32 eligibleArmMask = render::jit_arm_bit(render::JIT_ARM_DIRECT_PAINTER);
        u8  defaultArm      = render::JIT_ARM_DIRECT_PAINTER;
        const u64 jitFramePixels = static_cast<u64>(width) * static_cast<u64>(height);
        // SSOT Arm Eligibility (matches execute_policy preconditions 1:1 -> zero warmup deadlock!)
        if (!willBeDirectNoPost && !hasIsolatedGroups && !hasProjective && jitOpaqueCount >= 1u)
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_DIRECT_EARLY_Z);
            if (jitOpaqueArea > jitScreenArea * 1.65f) defaultArm = render::JIT_ARM_DIRECT_EARLY_Z;
        }
        if (!hasIsolatedGroups && canDirectBase && ((streamCapsMask & (QCMD_HAS_UNITS | QCMD_NO_PULL)) == 0u) &&
            cmdCount <= 17u && (hasPostProcessingEffect || jitOpaqueArea >= jitScreenArea * 1.5f))
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_UFE_PULL);
            if (hasPostProcessingEffect && plan.stageFxCount > 0u) defaultArm = render::JIT_ARM_UFE_PULL;
        }
        if (localized256GeomOk)
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_DIRTY_256);
        }
        constexpr u64 kJitL2MinPixels = arch::kIsMobile ? (1280ULL * 720ULL) : (3840ULL * 2160ULL);
        if (!hasIsolatedGroups && hasPostProcessingEffect &&
            (plan.stageFxCount >= 3u || (plan.stageFxCount >= 2u && jitFramePixels >= kJitL2MinPixels)) &&
            (jitFramePixels * 4ULL > arch::kL2TileBudgetBytes))
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_L2_TILED);
        }
        if (!hasIsolatedGroups && hasPostProcessingEffect && staticPrefixEst >= 4u &&
            (jitFramePixels * 4ULL <= kGpuSurfaceTTMaxFrameBytes))
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_PREFIX_TT);
        }

        const u8 chosenArm = (blitToScreen != 0u)
            ? frameJit_.select_strategy(regimeSig, eligibleArmMask, defaultArm)
            : defaultArm;
        activeRegimeSig_ = (blitToScreen != 0u) ? regimeSig : 0ULL;
        activeJitArm_    = chosenArm;
        executedJitArm_  = chosenArm;
        activeJitTier_   = frameJit_.lastTierState;

#if defined(STOCKCUT_ARCH_MOBILE)
        frameIsSeeked_    = isSeeked;
        currentFrameTick_ = frameTick;
        if (!isExport_ && blitToScreen != 0u && hasPostProcessingEffect)
        {
            const float invW = 1.0f / max(static_cast<float>(width), 1.0f);
            const float invH = 1.0f / max(static_cast<float>(height), 1.0f);
            float maxVel = 0.0f;
            u64 curFgDirtyScr = 0ULL;
            if (movingVisCount == 0u)
            {
                reprojSingleAffineOk_ = true;
                reprojCurCam_[0] = 0.5f;
                reprojCurCam_[1] = 0.5f;
                reprojCurCam_[2] = 1.0f;
                reprojCurCam_[3] = 0.0f;
            }
            else if (movingVisCount == 1u && visualLayersCount == 1u)
            {
                // P0-6: Full-screen analytic camera warp ONLY when the single moving layer IS the sole visual layer
                // (never warps static background underneath!) and has no video/opacity/text-content mutation!
                reprojSingleAffineOk_ = false;
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const QuadMeta& qm = qp.meta[ci];
                    if (qm.slot != ROOT_SLOT_SENTINEL && qm.visible != 0u && movingVisBB.test_bit(qm.slot))
                    {
                        const bool isVideo = (pos.item(qm.slot).type == MediaType::Video);
                        const bool nonAffineMut = isVideo ||
                                                  nextSt.dirtyOpacityBB.test_bit(qm.slot) ||
                                                  (qm.opCode == CMD_DRAW_TEXT && activeIntrinsicVis.test_bit(qm.slot));
                        if (!nonAffineMut)
                        {
                            const Vec4f r4 = qp.rect4[ci];
                            const Vec4f xf = qp.xform4[ci];
                            reprojCurCam_[0] = (r4.x + r4.z * 0.5f) * invW;
                            reprojCurCam_[1] = (r4.y + r4.w * 0.5f) * invH;
                            reprojCurCam_[2] = max(r4.z * invW, 0.01f);
                            reprojCurCam_[3] = xf.z;
                            reprojSingleAffineOk_ = true;
                            if (reprojPrevRegimeSig_ == activeRegimeSig_ && activeRegimeSig_ != 0ULL)
                            {
                                maxVel = max(__builtin_fabsf(reprojCurCam_[0] - reprojPrevCam_[0]),
                                             __builtin_fabsf(reprojCurCam_[1] - reprojPrevCam_[1]));
                            }
                        }
                        break;
                    }
                }
            }
            else
            {
                // P0-6: Static background + 1..N moving foreground layers -> keep identity camera (0 static bg warp!)
                // and mark union(prev, curr) foreground tiles (dilated 1 ring) in reprojFgDirtyScr_ for fresh shading!
                reprojCurCam_[0] = 0.5f;
                reprojCurCam_[1] = 0.5f;
                reprojCurCam_[2] = 1.0f;
                reprojCurCam_[3] = 0.0f;
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const QuadMeta& qm = qp.meta[ci];
                    if (qm.slot != ROOT_SLOT_SENTINEL && qm.visible != 0u && movingVisBB.test_bit(qm.slot))
                    {
                        const Vec4f r4 = qp.rect4[ci];
                        float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f, ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                        compute_quad_outer_and_inner(r4, qp.xform4[ci], 4.0f * currentUnitScale_, false,
                                                     ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                        curFgDirtyScr |= Spatial<64>::from_aabb_outer(
                            ox0, oy0, ox1, oy1,
                            static_cast<float>(width), static_cast<float>(height)).value;
                    }
                }
                const u64 unionFgScr = Spatial<64>(curFgDirtyScr | reprojPrevFgDirtyScr_).dilate_n(1u).value;
                const u32 dirtyTileCnt = static_cast<u32>(BitOps<u64>::popcount64(unionFgScr));
                // Reproject static background tiles whenever moving foreground occupies <= 50% of screen!
                reprojSingleAffineOk_ = (dirtyTileCnt <= 32u);
                reprojFgDirtyScr_     = unionFgScr;
                maxVel = 0.02f;
            }
            if (movingVisCount == 0u || (movingVisCount == 1u && visualLayersCount == 1u))
            {
                reprojFgDirtyScr_ = 0ULL;
            }
            reprojPrevFgDirtyScr_ = curFgDirtyScr;
            lastMaxPoseVel_       = maxVel;
            if (activeRegimeSig_ != 0ULL)
            {
                frameJit_.update_lmr_policy(activeRegimeSig_, vsyncPacer_.vsyncPeriodMs, maxVel);
                if (const auto* jr = frameJit_.find_entry(activeRegimeSig_))
                {
                    activeLmrScaleTier_ = jr->lmr_scale_tier();
                    activeLmrShadeRate_ = jr->lmr_shade_rate();
                }
                else
                {
                    activeLmrScaleTier_ = 0u;
                    activeLmrShadeRate_ = 0u;
                }
            }
            else
            {
                activeLmrScaleTier_ = 0u;
                activeLmrShadeRate_ = 0u;
            }
        }
        else
        {
            // Export mode or non-post-FX frame: strictly disable LMR & Reprojection!
            activeLmrScaleTier_   = 0u;
            activeLmrShadeRate_   = 0u;
            reprojSingleAffineOk_ = false;
            reprojFgDirtyScr_     = 0ULL;
            lastMaxPoseVel_       = 0.0f;
        }
#endif

        const bool localized256Eligible = localized256GeomOk && (chosenArm == render::JIT_ARM_DIRTY_256);

        // PHA 3 (A2): Spatial<16,16,bool> Persistent Disjoint Multi-Rect Partial Update!
        // When a localized subset of layers animates (e.g. 2 opposite 4K corners = 4% area),
        // SWAR for_each_merged_rect() splits dirtyTiles into disjoint micro-rects instead of
        // glScissor's 100% bounding-box bloat -> 3x-10x fewer 4K shaded pixels, 100% bit-exact!
        bool needSeedDirty256 = false;
        if (localized256Eligible)
        {
            const u32 slotCap = pos.capacity_slots();
            // Uses per-Render cmdTiles256_
            if (cmdTiles256_.capacity() < cmdCount) [[unlikely]]
            {
                cmdTiles256_.ensure_zeroed(cmdCount);
            }
            const float fW = static_cast<float>(width);
            const float fH = static_cast<float>(height);
            auto computeCmdSpatial256 = [&](u32 ci) noexcept -> Spatial<256> {
                const QuadMeta m = qp.meta[ci];
                if (m.slot == ROOT_SLOT_SENTINEL)
                {
                    Spatial<256> full;
                    full.fill_all();
                    return full;
                }
                if (m.visible == 0u) return Spatial<256>{};
                const Vec4f r4 = qp.rect4[ci];
                if (r4.z <= 0.0f || r4.w <= 0.0f) return Spatial<256>{};
                float padPx = 2.0f;
                if ((qp.flags[ci] & QCMD_HAS_SPEC) != 0u)
                {
                    padPx += static_cast<float>(pos.specs().template at<false>(m.slot).padPx) * currentUnitScale_;
                }
                if (m.opCode == CMD_DRAW_TEXT) padPx += max(32.0f * currentUnitScale_, r4.w * 0.12f);
                float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                compute_quad_outer_and_inner(r4, qp.xform4[ci], padPx, false,
                                             ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                return Spatial<256>::from_aabb_outer(ox0, oy0, ox1, oy1, fW, fH);
            };

            const bool canIncremental256 =
                sceneFboValid_ && sceneFbo_ != 0u && sceneTex_ != 0u &&
                dirty256_.matches_seed(width, height, curRootColorPacked);

            if (canIncremental256)
            {
                dirty256_.begin_frame(slotCap);
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const Spatial<256> sp = computeCmdSpatial256(ci);
                    cmdTiles256_[ci] = sp;
                    const u16 s = qp.meta[ci].slot;
                    if (s != ROOT_SLOT_SENTINEL && s < slotCap)
                    {
                        dirty256_.mark_slot_tiles(s, sp);
                    }
                }
                const Spatial<256> dirty256 = dirty256_.accumulate_dirty(movingVisBB);
                const u32 dirtyTileCount = dirty256.popcount();
                if (dirtyTileCount > 0u && dirtyTileCount <= 112u)
                {
                    sync_tex_array_mipmaps();
                    const bool rootFolded =
                        (cmdCount > 0u) &&
                        (qp.meta[0].slot == ROOT_SLOT_SENTINEL) &&
                        (qp.meta[0].renderMode == QUAD_MODE_COLOR) &&
                        ((qp.flags[0] & QCMD_OPAQUE) != 0u);
                    const float cR = rootFolded ? qp.color4[0].x : bgR;
                    const float cG = rootFolded ? qp.color4[0].y : bgG;
                    const float cB = rootFolded ? qp.color4[0].z : bgB;
                    const float cA = rootFolded ? qp.color4[0].w : bgA;
                    const u32 startIdx = rootFolded ? 1u : 0u;

                    const PushCmdFn pushFn = kPushCmdLut[stream_caps_to_render_caps(streamCapsMask)];

                    gpuState_.bind_framebuffer(sceneFbo_, width, height);
                    gpuState_.set_depth_test<false>();
                    gpuState_.set_scissor<true>();
                    gpuTimer_.begin_frame_probe(regimeSig, render::JIT_ARM_DIRTY_256, activeJitTier_, tFrameStart);

                    u32 dirtyPxSum = 0u;
                    dirty256.for_each_merged_rect([&](u32 c0, u32 r0, u32 c1, u32 r1) noexcept {
                        const u32 px0  = (c0 * width) >> 4u;
                        const u32 py0  = (r0 * height) >> 4u;
                        const u32 px1  = min<u32>(width,  (((c1 + 1u) * width)  + 15u) >> 4u);
                        const u32 py1  = min<u32>(height, (((r1 + 1u) * height) + 15u) >> 4u);
                        if (px1 <= px0 || py1 <= py0) return;
                        const u32 rw   = px1 - px0;
                        const u32 rh   = py1 - py0;
                        const u32 glY0 = height - py1;
                        dirtyPxSum += rw * rh;

                        glScissor(static_cast<GLint>(px0), static_cast<GLint>(glY0),
                                  static_cast<GLsizei>(rw), static_cast<GLsizei>(rh));
                        gpuState_.set_blend<false>();
                        glClearColor(cR, cG, cB, cA);
                        glClear(GL_COLOR_BUFFER_BIT);

                        gpuState_.set_blend<true>();
                        gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                        begin_batch_pass<false>(width, height, 0.0f);
                        const Spatial<256> rectMask = Spatial<256>::from_tile_box(c0, r0, c1, r1);
                        for (u32 ci = startIdx; ci < cmdCount; ++ci)
                        {
                            if (cmdTiles256_[ci].intersects(rectMask))
                            {
                                pushFn(*this, pos, qp, ci, glyphAtlasTex_, whiteTex_, 0u);
                            }
                        }
                        flush_batch_pass(whiteTex_);
                    });

                    gpuState_.set_scissor<false>();
                    blit_scene_to_screen(width, height);

                    Key kLoc = nextSt.key ^ plan.effectDynamicZobrist ^
                               hzobrist_mix64((static_cast<u64>(width) << 32) | static_cast<u64>(height));
                    kLoc |= static_cast<Key>(kLoc == 0ULL);
                    lastNowMs_ = nowMs;
                    lastW_ = width;
                    lastH_ = height;
                    lastCmdCount_ = cmdCount;
                    lastParamKey_ = kLoc;
                    lastL0RegimeToken_    = pos.regime_token();
                    lastL0SpecsEpoch_     = pos.specs().epoch();
                    lastL0UnitsEpoch_     = pos.units().epoch();
                    lastL0VisualExactKey_ = nextSt.visualExactKey;
                    prevFrameHadPostFx_ = false;
                    lastFrameDirectToScreen_ = false;
                    telem.renderMode = TELEMETRY_MODE_DIRTY;
                    telem.dirtyCount++;
                    telem.dirtyN = dirtyTileCount;
                    telem.dirtyAreaPx = dirtyPxSum;
                    write_telemetry_frame_header(telem, nowMs, frameTick, kLoc, visualLayersCount, plan.activeEffectCount, width, height);
                    telem.regimePlanHits = quadStream.regime_plan_hits();
                    ss.ufeDrawCalls        = cmdCount;
                    ss.ufeStageFxCount     = 0u;
                    ss.ufeBloomOps         = 0u;
                    ss.ufeCpuFolded        = telem.cpuFoldedFxCount;
                    ss.ufeDirectPullFrames = telem.unifiedPullCount;
                    ss.activeQuadCount     = cmdCount;
                    ss.activeVisualCount   = visualLayersCount;
                    const double tEnd = gpuState_.now_ms();
                    gpuTimer_.end_frame_probe(tEnd);
                    vsyncPacer_.on_frame_presented(tEnd);
                    sync_jit_telemetry(telem);
                    double dtMs = tEnd - tFrameStart;
                    if (dtMs <= 0.0) dtMs = 0.0001;
                    telemetry_record_frame_time(dtMs);
                    telem.cpuTimeMs = dtMs;
                    return cmdCount;
                }
                else
                {
                    // Moving footprint grew > 43.75% of screen -> drop persistent mode cleanly for full DirectScanout
                    dirty256_.invalidate_seed();
                }
            }
            else
            {
                // Seed persistent sceneFbo_ on this frame & record initial Spatial<16,16,bool> footprints!
                dirty256_.begin_seed(slotCap);
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const u16 s = qp.meta[ci].slot;
                    if (s != ROOT_SLOT_SENTINEL && s < slotCap)
                    {
                        dirty256_.seed_slot_tiles(s, computeCmdSpatial256(ci));
                    }
                }
                dirty256_.mark_seed(width, height, curRootColorPacked);
                needSeedDirty256 = true;
            }
        }
        else if (dirty256_.seeded)
        {
            dirty256_.invalidate_seed();
        }

        // Worker Standalone OffscreenCanvas IS the offscreen Back Buffer (transferred atomically via
        // transferToImageBitmap() + GPU SyncToken to Main bitmaprenderer on hardware VSync!).
        // During animatedPlayback, direct scanout into Worker's offscreen fbo=0 eliminates the redundant
        // sceneFbo_ -> fbo=0 copy (~2x faster GPU!) while staying 100% Double-Buffered & Tear-Free!
        const bool isDirectScanoutMode = (!needSeedDirty256) && canDirectBase;
        const bool isDirectNoPost = isDirectScanoutMode && !hasPostProcessingEffect;
        allowDirectToScreen_ = isDirectScanoutMode;

        if (isDirectNoPost)
        {
            // PURE-READER FAST SILICON PATH (60 FPS Direct-to-Screen Playback without Stage Post-FX)
            kParam = nextSt.key ^ plan.effectDynamicZobrist ^
                     hzobrist_mix64((static_cast<u64>(width) << 32) | static_cast<u64>(height) ^ (static_cast<u64>(mediaEpoch_) << 48));
            kParam |= static_cast<Key>(kParam == 0ULL);
            lastNowMs_ = nowMs;
        }
        else
        {
            if (!kParamBuilt) kParam = buildCoherencyParamKey();
            lastNowMs_ = nowMs;
            ensure_scene_fbo_color(sceneFbo_, sceneTex_, sceneDepthRbo_, sceneW_, sceneH_, width, height);
        }

        // ====================================================================
        // GIAI ĐOẠN 4: ĐÁNH GIÁ VI SAI KHÔNG GIAN (CHỈ CHẠY KHI SCISSOR CÓ THỂ ÁP DỤNG!)
        // ====================================================================
        FrameDirty<> &frameDirty = frameDirty_;
        const bool forceFullNoDirty =
            isSeeked || postFxJustEnded || !sceneFboValid_ || isDirectNoPost || usesHistoryRing || hasPostProcessingEffect || hasActiveGroupMotion || hasProjective;
        if (!forceFullNoDirty)
        {
            const Mask &dirtySlotsBB = movingVisBB;
            frameDirty.begin_frame(pos.capacity_slots());
            const double dWidth  = static_cast<double>(width);
            const double dHeight = static_cast<double>(height);
            for (u32 i = 0u; i < cmdCount; ++i)
            {
                const u16 s = qp.meta[i].slot;
                if (s == ROOT_SLOT_SENTINEL)
                    continue;
                const Rect<float> ab = qp.viewport_aabb(i);
                frameDirty.mark_slot_tiles(
                    s,
                    Bitboard::FromAABBConservative(ab.x0, ab.y0, ab.x1, ab.y1, dWidth, dHeight));
            }
            frameDirty.eval_dirty(
                dWidth, dHeight,
                dirtySlotsBB,
                pos.template by_type_bb<MediaType::Audio>());
        }
        else
        {
            // Keep FrameDirty coherent so next non-direct frame cleanly seeds prevLayerTilesBB
            frameDirty.forceFullRedraw = true;
            frameDirty.isFullRedraw = true;
        }

        const bool needFullRedraw = forceFullNoDirty || frameDirty.isFullRedraw;
        const bool timeTainted = animatedPlayback || isDirectNoPost || zobristPyramid_.is_root_tainted() || hasActiveGroupMotion;
        const u32 contractFlags =
            (needFullRedraw                                            ? FRAME_FLAG_SEEKED        : 0u) |
            ((sceneValid == 0 || (!isDirectNoPost && sceneTex_ == 0)) ? FRAME_FLAG_SCENE_INVALID : 0u) |
            (timeTainted                                               ? FRAME_FLAG_TIME_TAINTED  : 0u) |
            (hasPostProcessingEffect                                   ? FRAME_FLAG_HAS_POST_FX   : 0u) |
            (hasBassReactiveItem                                       ? FRAME_FLAG_BASS_ACTIVE   : 0u) |
            ((!forceFullNoDirty && !frameDirty.dirty_tiles_bb().empty()) ? FRAME_FLAG_SPATIAL_DIRTY : 0u);
        prevFrameHadPostFx_ = hasPostProcessingEffect;

        RenderState &sharedRender = scene_render_state();
        lastFrameHadInvariantTape_ = false;
        if (blitToScreen != 0u)
        {
            gpuTimer_.begin_frame_probe(regimeSig, chosenArm, activeJitTier_, tFrameStart);
        }
        const u32 drawn = frame_contract_lut()[contractFlags](
            *this,
            width, height, cmdCount, pos, nextSt, quadStream, qp,
            plan, frameDirty, bgR, bgG, bgB, bgA,
            sharedRender, telem, (blitToScreen != 0) ? kParam : 0ULL,
            streamCapsMask);

#if defined(__EMSCRIPTEN__)
        if (usesHistoryRing && sceneFbo_ != 0u && historyFbo_[historyReadIdx_ ^ 1u] != 0u) [[unlikely]]
        {
            const u32 writeIdx = historyReadIdx_ ^ 1u;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, sceneFbo_);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, historyFbo_[writeIdx]);
            glBlitFramebuffer(0, 0, static_cast<GLint>(width), static_cast<GLint>(height),
                              0, 0, static_cast<GLint>(width), static_cast<GLint>(height),
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, 0u);
            gpuState_.invalidate_fbo();
            historyReadIdx_ = writeIdx;
        }
#endif

        // ====================================================================
        // GIAI ĐOẠN 5: XUẤT MÀN HÌNH VIEWPORT & BÁO CÁO TELEMETRY
        // ====================================================================
        if (blitToScreen != 0 && !lastFrameDirectToScreen_)
        {
            blit_scene_to_screen(width, height);
        }

        constexpr double MIN_RENDER_TIME_MS = 0.0001;
        const double tRenderEnd = gpuState_.now_ms();
        if (blitToScreen != 0u)
        {
            // Runtime Arm Disqualification: if an arm was refused by deep runtime gates (e.g. canDirectPull==0,
            // l2HaloPx>96, staticPrefix<4), prune it from this regime immediately -> 0 warmup deadlock!
            if (activeRegimeSig_ != 0ULL && executedJitArm_ != activeJitArm_)
            {
                frameJit_.disqualify_arm(activeRegimeSig_, activeJitArm_);
            }
#if defined(__EMSCRIPTEN__)
            // Sync 3ns SIMD128 Guarded De-Opt events back into Jit tier state machine!
            const u32 liveDeopts = fuseGpu_.tier2_deopt_count();
            if (liveDeopts != lastObservedTier2Deopts_) [[unlikely]]
            {
                lastObservedTier2Deopts_ = liveDeopts;
                if (activeRegimeSig_ != 0ULL)
                {
                    frameJit_.record_deopt(activeRegimeSig_);
                    activeJitTier_ = frameJit_.lastTierState;
                }
            }
#endif
            if (gpuTimer_.probeOpen)
            {
                gpuTimer_[gpuTimer_.openSlotIdx].armId = executedJitArm_;
            }
            gpuTimer_.end_frame_probe(tRenderEnd);
            vsyncPacer_.on_frame_presented(tRenderEnd);
        }

        write_telemetry_frame_header(telem, nowMs, frameTick, kParam, visualLayersCount, fxCount, width, height);
        sync_jit_telemetry(telem);
        telem.regimePlanHits = quadStream.regime_plan_hits();
        ss.ufeDrawCalls        = drawn;
        ss.ufeStageFxCount     = plan.stageFxCount;
        ss.ufeBloomOps         = plan.bloomOpCount;
        ss.ufeCpuFolded        = telem.cpuFoldedFxCount;
        ss.ufeDirectPullFrames = telem.unifiedPullCount;
        ss.activeQuadCount     = cmdCount;
        ss.activeVisualCount   = visualLayersCount;
        double renderMs = tRenderEnd - tFrameStart;
        if (renderMs <= 0.0)
            renderMs = MIN_RENDER_TIME_MS;
        telemetry_record_frame_time(renderMs);
        telem.cpuTimeMs = renderMs;

        lastParamKey_ = kParam;
        lastL0RegimeToken_    = pos.regime_token();
        lastL0SpecsEpoch_     = pos.specs().epoch();
        lastL0UnitsEpoch_     = pos.units().epoch();
        lastL0VisualExactKey_ = nextSt.visualExactKey;
        lastW_ = width;
        lastH_ = height;
        lastCmdCount_ = drawn;
        return drawn;
#else
        (void)nowMs;
        (void)width;
        (void)height;
        (void)frameTick;
        (void)sceneValid;
        (void)bgR;
        (void)bgG;
        (void)bgB;
        (void)bgA;
        (void)blitToScreen;
        return 0;
#endif
    }

    void render_selection_overlay(
        float stageW, float stageH,
        const void* segsPtr, u32 segCount, float dx, float dy,
        float lineThick
    ) noexcept {
#if defined(STOCKCUT_HAS_GLES3)
        if (!initialized_ || stageW <= 0.0f || stageH <= 0.0f) return;

        // Hợp nhất 100% luồng trình chiếu lên màn hình (fbo=0) qua blit_scene_to_screen (copyProgram_ + sceneTex_)
        // thay vì glBlitFramebuffer: đúng dưới preserveDrawingBuffer:false và tự động khớp tỷ lệ (sceneW_ x sceneH_).
        if (sceneFboValid_ && !lastFrameDirectToScreen_) {
            assert(sceneTex_ != 0u && sceneW_ > 0u && sceneH_ > 0u);
            blit_scene_to_screen(sceneW_, sceneH_);
        }

        if (segCount == 0u) return;
        assert(segsPtr != nullptr);

        const u32 presentW = lastFrameDirectToScreen_ ? lastW_ : sceneW_;
        const u32 presentH = lastFrameDirectToScreen_ ? lastH_ : sceneH_;
        assert(presentW > 0u && presentH > 0u);

        gpuState_.bind_framebuffer(0, presentW, presentH);
        gpuState_.set_scissor<false>();
        gpuState_.set_depth_test<false>();
        gpuState_.set_blend<true>();
        gpuState_.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

        begin_batch_pass<false>(static_cast<u32>(stageW), static_cast<u32>(stageH), 0.0f);

        // Stockfish Cool Green (#43ad6a -> RGB: 67, 173, 106)
        constexpr float sfGreenR = 0.262745f;
        constexpr float sfGreenG = 0.678431f;
        constexpr float sfGreenB = 0.415686f;
        const float effLineThick = (lineThick > 0.1f) ? lineThick : 2.0f;
        const float halfThick = effLineThick * 0.5f;

        const auto* segs = static_cast<const timeline::Seg*>(segsPtr);
        for (u32 i = 0; i < segCount; ++i) {
            const auto& s = segs[i];
            if (std::abs(s.y0 - s.y1) < 0.5f) {
                const float xMin = std::min(s.x0, s.x1) + dx;
                const float xMax = std::max(s.x0, s.x1) + dx;
                const float segW = xMax - xMin;
                const float y = s.y0 + dy - halfThick;
                if (segW > 0.1f) {
                    push_batch_quad(
                        xMin, y, segW, effLineThick,
                        xMin + segW * 0.5f, y + halfThick, 0.0f,
                        sfGreenR, sfGreenG, sfGreenB, 1.0f,
                        0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                        0.0f, 0.0f, 1.0f, 1.0f, whiteTex_);
                }
            } else if (std::abs(s.x0 - s.x1) < 0.5f) {
                const float yMin = std::min(s.y0, s.y1) + dy;
                const float yMax = std::max(s.y0, s.y1) + dy;
                const float segH = yMax - yMin;
                const float x = s.x0 + dx - halfThick;
                if (segH > 0.1f) {
                    push_batch_quad(
                        x, yMin, effLineThick, segH,
                        x + halfThick, yMin + segH * 0.5f, 0.0f,
                        sfGreenR, sfGreenG, sfGreenB, 1.0f,
                        0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                        0.0f, 0.0f, 1.0f, 1.0f, whiteTex_);
                }
            }
        }
        flush_batch_pass(whiteTex_);
#else
        (void)stageW; (void)stageH; (void)segsPtr; (void)segCount;
        (void)dx; (void)dy; (void)lineThick;
#endif
    }

    }; // struct Render::Impl


    Render::Render(
        Position<>& pos,
        timeline::runtime::Timeline<>& rt,
        EngineManager& mgr,
        Telemetry* telem,
        SharedState* shared,
        RenderState* rstate) noexcept
    {
        auto& d = ensure_impl();
        d.pos_ = &pos;
        d.rt_  = &rt;
        d.mgr_ = &mgr;
        if (telem)  d.telem_       = telem;
        if (shared) d.sharedState_ = shared;
        if (rstate) d.renderState_ = rstate;
    }
    void Render::bind_scene(
        Position<>& pos,
        timeline::runtime::Timeline<>& rt,
        EngineManager& mgr) noexcept
    {
        auto& d = ensure_impl();
        d.pos_ = &pos;
        d.rt_  = &rt;
        d.mgr_ = &mgr;
    }
    void Render::bind_telemetry(
        Telemetry& telem,
        SharedState& shared,
        RenderState& rstate) noexcept
    {
        auto& d = ensure_impl();
        d.telem_       = &telem;
        d.sharedState_ = &shared;
        d.renderState_ = &rstate;
    }
    Render::~Render() noexcept
    {
        if (impl_) {
            impl_->~Impl();
            std_aligned_free(impl_);
            impl_ = nullptr;
        }
    }
    Render& Render::operator=(Render&& other) noexcept
    {
        if (this != &other) {
            if (impl_) { impl_->~Impl(); std_aligned_free(impl_); }
            impl_ = other.impl_;
            other.impl_ = nullptr;
        }
        return *this;
    }
    Render::Impl& Render::ensure_impl() noexcept
    {
        if (!impl_) [[unlikely]] {
            void* raw = std_aligned_alloc(alignof(Impl), sizeof(Impl));
            impl_ = new (raw) Impl();
        }
        return *impl_;
    }

    bool Render::init(const char *canvasSelector) noexcept { return ensure_impl().init(canvasSelector); }
    bool Render::has_context() const noexcept { return impl_ && impl_->initialized_; }
    void Render::begin_frame(i32 width, i32 height, float r, float g, float b, float a) noexcept { ensure_impl().begin_frame(width, height, r, g, b, a); }
    void Render::bind_static_texture(u32 slot, u32 texId, u32 width, u32 height) noexcept { ensure_impl().bind_static_texture(slot, texId, width, height); }
    template <typename Mask>
    u32 Render::execute_frame(u32 width, u32 height, u32 compositeMode, u32 useNativeRenderPlan, u32 commandCount, u32 staticPrefixCount, u32 staticKey, u32 dirtyRectCount, float bgR, float bgG, float bgB, float bgA, u32 blitToScreen) noexcept {
        return ensure_impl().execute_frame<Mask>(width, height, compositeMode, useNativeRenderPlan, commandCount, staticPrefixCount, staticKey, dirtyRectCount, bgR, bgG, bgB, bgA, blitToScreen);
    }
    template <typename Mask>
    u32 Render::render_timeline_frame(double nowMs, u32 width, u32 height, u32 frameTick, u32 sceneValid, float bgR, float bgG, float bgB, float bgA, u32 blitToScreen) noexcept {
        return ensure_impl().render_timeline_frame<Mask>(nowMs, width, height, frameTick, sceneValid, bgR, bgG, bgB, bgA, blitToScreen);
    }
    void Render::blit_scene_to_screen(u32 width, u32 height) noexcept { ensure_impl().blit_scene_to_screen(width, height); }
    void Render::render_selection_overlay(float stageW, float stageH, const void* segsPtr, u32 segCount, float dx, float dy, float lineThick) noexcept {
        ensure_impl().render_selection_overlay(stageW, stageH, segsPtr, segCount, dx, dy, lineThick);
    }
    void Render::sync_glyph_atlas() noexcept { ensure_impl().sync_glyph_atlas(); }
    u32 Render::alloc_texture() noexcept { return ensure_impl().alloc_texture(); }
    void Render::bind_texture(u32 texId) noexcept { ensure_impl().bind_texture(texId); }
    void Render::free_texture(u32 texId) noexcept { ensure_impl().free_texture(texId); }
    void Render::set_hw_caps(u32 capsMask) noexcept { ensure_impl().hwCapsMask_ = capsMask; }
    u32 Render::get_hw_caps() const noexcept { return impl_ ? impl_->hwCapsMask_ : 0u; }
    void Render::set_export_mode(bool enabled) noexcept { ensure_impl().isExport_ = enabled; }
    bool Render::is_export_mode() const noexcept { return impl_ ? impl_->isExport_ : false; }
    void Render::prepare_texture_upload(u32 texId, bool flipY, bool premulAlpha) noexcept { ensure_impl().prepare_texture_upload(texId, flipY, premulAlpha); }
    void Render::notify_slot_media_updated(u32 slot) noexcept { ensure_impl().notify_slot_media_updated(slot); }
    u32 Render::on_vsync_begin(double vsyncTs, u32 isInteractive) noexcept { return ensure_impl().on_vsync_begin(vsyncTs, isInteractive); }
    float Render::get_late_latch_ms() const noexcept { return impl_ ? impl_->get_late_latch_ms() : 0.0f; }
    float Render::get_vsync_period_ms() const noexcept { return impl_ ? impl_->get_vsync_period_ms() : 16.6667f; }
    u32 Render::step_jit_lookahead(double nowMs, double horizonMs) noexcept { return ensure_impl().step_jit_lookahead(nowMs, horizonMs); }
    u32 Render::read_scene_rgba(u8* dstRgba, u32 width, u32 height) noexcept { return ensure_impl().read_scene_rgba(dstRgba, width, height); }
    u32 Render::render_effect_preview(const char* effectId, u32 srcTexId, u32 width, u32 height, double nowMs, double durMs, float bassLevelOverride, i32 bassHitOverride, u8* dstRgba) noexcept {
        return ensure_impl().render_effect_preview(effectId, srcTexId, width, height, nowMs, durMs, bassLevelOverride, bassHitOverride, dstRgba);
    }
    bool Render::register_texture_dims(u32 texId, u32 width, u32 height, bool isDynamic) noexcept { return ensure_impl().register_texture_dims(texId, width, height, isDynamic); }
    bool Render::register_planar_video_textures(u32 yTexId, u32 uvTexId, u32 width, u32 height, u32 yuvMatrixMode) noexcept { return ensure_impl().register_planar_video_textures(yTexId, uvTexId, width, height, yuvMatrixMode); }
    bool Render::upload_compressed_texture_array_slice(u32 texId, u32 glFormat, u32 width, u32 height, u32 mipCount, const u8* packedMips, const u32* mipSizes) noexcept { return ensure_impl().upload_compressed_texture_array_slice(texId, glFormat, width, height, mipCount, packedMips, mipSizes); }
    const Render::TexArrayRef* Render::lookup_texture_array(u32 texId) const noexcept { return impl_ ? impl_->lookup_texture_array(texId) : nullptr; }
    u32 Render::get_tex_array_handle(u32 tier) const noexcept { return impl_ ? impl_->get_tex_array_handle(tier) : 0u; }
    u32 Render::get_tex_array_slice_count(u32 tier) const noexcept { return impl_ ? impl_->get_tex_array_slice_count(tier) : 0u; }
    void Render::set_texture_opaque(u32 texId, bool isOpaque) noexcept { ensure_impl().set_texture_opaque(texId, isOpaque); }
    bool Render::is_texture_opaque(u32 texId) const noexcept { return impl_ ? impl_->is_texture_opaque(texId) : false; }
    u32 Render::get_glyph_atlas_tex_id() const noexcept { return impl_ ? impl_->glyphAtlasTex_ : 0u; }
    u32 Render::get_scene_fbo_id() const noexcept { return impl_ ? impl_->sceneFbo_ : 0u; }
    u32 Render::get_scene_tex_id() const noexcept { return impl_ ? impl_->sceneTex_ : 0u; }
    u32 Render::get_scene_w() const noexcept { return impl_ ? impl_->sceneW_ : 0u; }
    u32 Render::get_scene_h() const noexcept { return impl_ ? impl_->sceneH_ : 0u; }
    GLuint Render::get_quad_vao() const noexcept { return impl_ ? impl_->quadVao_ : 0u; }
    void Render::store_glyph_cache(u32 cacheSlot, const float *glyphDataF32, u32 glyphCount, const float *lineWidthsF32, u32 lineCount, float lineHeight, u32 alignCode, float baselineOffset) noexcept {
        ensure_impl().store_glyph_cache(cacheSlot, glyphDataF32, glyphCount, lineWidthsF32, lineCount, lineHeight, alignCode, baselineOffset);
    }
    float* Render::get_glyph_upload_scratch() noexcept { return ensure_impl().get_glyph_upload_scratch(); }
    float* Render::get_line_widths_scratch() noexcept { return ensure_impl().get_line_widths_scratch(); }
    void Render::set_slot_texture(u32 slot, u32 texId) noexcept { ensure_impl().set_slot_texture(slot, texId); }
    u32 Render::get_slot_texture(u32 slot) const noexcept { return impl_ ? impl_->get_slot_texture(slot) : 0u; }
    u32 Render::rasterize_path_slot(u32 slot, u32 cw, u32 ch, float vbX, float vbY, float vbW, float vbH, u32 fillRgba, u32 strokeRgba, float strokeWidth, u32 fillRule, u32 lineCap) noexcept {
        return ensure_impl().rasterize_path_slot(slot, cw, ch, vbX, vbY, vbW, vbH, fillRgba, strokeRgba, strokeWidth, fillRule, lineCap);
    }
    u32 Render::get_path_raster_dim(u32 slot) const noexcept {
        return impl_ ? impl_->get_path_raster_dim(slot) : 0u;
    }
    bool Render::ensure_path_slot_resolution(u32 slot, float screenW, float screenH) noexcept {
        return ensure_impl().ensure_path_slot_resolution(slot, screenW, screenH);
    }
    void Render::set_resource_texture(u32 resourceId, u32 texId) noexcept { ensure_impl().set_resource_texture(resourceId, texId); }
    u32 Render::get_resource_texture(u32 resourceId) const noexcept { return impl_ ? impl_->get_resource_texture(resourceId) : 0u; }
    void Render::set_slot_glyph_cache(u32 slot, u32 cacheSlot) noexcept { ensure_impl().set_slot_glyph_cache(slot, cacheSlot); }
    u32 Render::get_glyph_cache_count(u32 cacheSlot) const noexcept { return impl_ ? impl_->get_glyph_cache_count(cacheSlot) : 0u; }
    const GlyphRun& Render::get_glyph_cache_run(u32 cacheSlot) noexcept { return ensure_impl().get_glyph_cache_run(cacheSlot); }
    void Render::reset_project_state() noexcept { ensure_impl().reset_project_state(); }
    u32 Render::get_slot_glyph_cache(u32 slot) const noexcept { return impl_ ? impl_->get_slot_glyph_cache(slot) : 0u; }
    void Render::set_slot_text_source(u32 slot, const char *utf8, u32 utf8Len, const char *fontFamily) noexcept { ensure_impl().set_slot_text_source(slot, utf8, utf8Len, fontFamily); }
    void Render::invalidate_all_text_caches() noexcept { ensure_impl().invalidate_all_text_caches(); }
    void Render::schedule_project_fonts() noexcept { ensure_impl().schedule_project_fonts(); }
    void Render::invalidate_slot_text_cache(u32 slot) noexcept { ensure_impl().invalidate_slot_text_cache(slot); }
    void Render::ensure_slot_text_shaped(u32 slot, float sx) noexcept { ensure_impl().ensure_slot_text_shaped(slot, sx); }
    cache::TT<cache::GpuSurface, 4, 4>& Render::get_gpu_surface_tt() noexcept { return ensure_impl().gpuSurfaceTT_; }
    cache::ZPyramid<>& Render::get_zobrist_pyramid() noexcept { return ensure_impl().zobristPyramid_; }
    FrameDirty<MAX_TIMELINE_SLOTS>& Render::frame_dirty() noexcept { return ensure_impl().frameDirty_; }
    u32* Render::get_slot_textures_ptr() noexcept { return ensure_impl().get_slot_textures_ptr(); }
    GLuint Render::get_instanced_program() const noexcept { return impl_ ? impl_->instancedProgram_ : 0u; }
    GLuint Render::get_instanced_opaque_program() const noexcept { return impl_ ? impl_->instancedOpaqueProgram_ : 0u; }

    u32 Render::compute_chunk_grid(u32 fullW, u32 fullH, u32 haloPx, u32 cacheBudgetBytes) noexcept {
        auto& g = ensure_impl().chunkGrid_;
        g.compute(fullW, fullH, static_cast<u16>(haloPx), cacheBudgetBytes ? cacheBudgetBytes : CHUNK_GPU_L2_BUDGET_BYTES);
        return g.chunkCount;
    }
    u32 Render::chunk_grid_count() const noexcept { return impl_ ? impl_->chunkGrid_.chunkCount : 0u; }
    u32 Render::chunk_grid_dirty_count() const noexcept { return impl_ ? static_cast<u32>(impl_->chunkGrid_.dirtyChunkCount) : 0u; }
    void Render::fill_chunk_slab(u32 chunkIdx, u32 frameSeq, SlabHeader* outHdr) const noexcept {
        if (!impl_ || !outHdr || chunkIdx >= impl_->chunkGrid_.chunkCount) return;
        impl_->chunkGrid_.fill_slab_header(chunkIdx, frameSeq, *outHdr);
    }
    u32 Render::stitch_chunk_pbo(u32 targetTexId, const SlabHeader* hdr, const u8* rgbaPixels) noexcept {
#if defined(STOCKCUT_HAS_GLES3)
        if (!hdr || !rgbaPixels || targetTexId == 0u || hdr->coreW == 0u || hdr->coreH == 0u) return 0u;
        auto& ring = ensure_impl().chunk_pbo_ring();
        if (ring.current_pbo_id() == 0u) [[unlikely]] ring.init(1024u * 1024u);
        ring.advance_ring();
        const bool ok = ring.stream_sub_image_2d(
            static_cast<GLuint>(targetTexId),
            static_cast<GLint>(hdr->dstX), static_cast<GLint>(hdr->dstY),
            static_cast<GLsizei>(hdr->coreW), static_cast<GLsizei>(hdr->coreH),
            GL_RGBA, GL_UNSIGNED_BYTE, rgbaPixels, hdr->payloadBytes);
        return ok ? 1u : 0u;
#else
        (void)targetTexId; (void)hdr; (void)rgbaPixels;
        return 0u;
#endif
    }

    Render& default_render() noexcept
    {
        static Render renderer{
            timeline_position(),
            projectRuntime(),
            engineManager(),
            telemetry_get_ptr(),
            engine_get_shared_state(),
            render_state()
        };
        return renderer;
    }

    // Explicit template instantiations for Render
    template u32 Render::execute_frame<DefaultSlotMask>(u32, u32, u32, u32, u32, u32, u32, u32, float, float, float, float, u32) noexcept;
    template u32 Render::render_timeline_frame<DefaultSlotMask>(double, u32, u32, u32, u32, float, float, float, float, u32) noexcept;
} // namespace stockcut

// ============================================================================
// C-ABI EXPORTS FOR 4K ADAPTIVE CHUNKING & ZERO-SAB TRANSFERABLE BYPASS POOL
// Used identically by Bypass Tier A (SAB), Tier B (Transferable SlabPool), & Tier C (1T).
// ============================================================================
extern "C" {
    stockcut::u32 wasm_chunk_grid_compute(
        stockcut::u32 fullW,
        stockcut::u32 fullH,
        stockcut::u32 haloPx,
        stockcut::u32 cacheBudgetBytes
    ) noexcept {
        return stockcut::default_render().compute_chunk_grid(fullW, fullH, haloPx, cacheBudgetBytes);
    }

    stockcut::u32 wasm_chunk_grid_count() noexcept {
        return stockcut::default_render().chunk_grid_count();
    }

    stockcut::u32 wasm_chunk_grid_dirty_count() noexcept {
        return stockcut::default_render().chunk_grid_dirty_count();
    }

    void wasm_chunk_grid_fill_slab(
        stockcut::u32 chunkIdx,
        stockcut::u32 frameSeq,
        stockcut::SlabHeader* outHdr
    ) noexcept {
        stockcut::default_render().fill_chunk_slab(chunkIdx, frameSeq, outHdr);
    }

    stockcut::u32 wasm_chunk_exec_slab_simd128(
        stockcut::SlabHeader* hdr,
        stockcut::u8* rgbaOut,
        const stockcut::effect::PullLayerDesc* layers,
        stockcut::u32 layerCount
    ) noexcept {
        if (!hdr || !rgbaOut) return 0u;
        return stockcut::effect::exec_chunk_slab_simd128(
            *hdr, rgbaOut, layers, layerCount,
            stockcut::Transform2D::identity(),
            stockcut::ColorOp::identity()
        );
    }

    stockcut::u32 wasm_chunk_stitch_pbo(
        stockcut::u32 targetTexId,
        const stockcut::SlabHeader* hdr,
        const stockcut::u8* rgbaPixels
    ) noexcept {
        return stockcut::default_render().stitch_chunk_pbo(targetTexId, hdr, rgbaPixels);
    }
}

