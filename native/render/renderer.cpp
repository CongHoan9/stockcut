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
#include "text/flow.h"
#include "fmap.h"
#include "render/state.h"
#include "render/pbo.h"
#include "render/instancing.h"
#include "render/pacer.h"
#include "render/jit.h"
#include "cache/tt.h"
#include <bit>
namespace stockcut
{
#if defined(STOCKCUT_HAS_GLES3)
    namespace render {
        StateManager g_gpuState{};
        PboRing<DEFAULT_PBO_STREAM_CAPACITY> g_glyphPboRing{};
        QuadBatch<MAX_INSTANCED_QUADS> g_gpuInstancedBatch{};
    }
    using render::g_gpuState;
    using render::g_glyphPboRing;
    using render::g_gpuInstancedBatch;
#endif
    bool Render::s_initialized = false;
    GLuint Render::s_instancedProgram = 0;
    GLuint Render::s_instancedOpaqueProgram = 0;
    GLuint Render::s_copyProgram = 0;
    GLuint Render::s_blurProgram = 0;
    GLuint Render::s_bloomExtractProgram = 0;
    GLuint Render::s_bloomExtractColorProgram = 0;
    GLuint Render::s_bloomDownProgram = 0;
    GLuint Render::s_bloomUpInPlaceProgram = 0;
    GLuint Render::s_bloomCompositeProgram = 0;
    GLuint Render::s_bloomCompositeNoAaProgram = 0;
    GLuint Render::s_cachedFboForScissor = 0;
    GLuint Render::s_quadVao = 0;
    GLuint Render::s_quadVbo = 0;
    GLuint Render::s_whiteTex = 0;
    GLuint Render::s_glyphAtlasTex = 0;
    GLuint Render::s_sceneFbo = 0;
    GLuint Render::s_sceneTex = 0;
    GLuint Render::s_sceneDepthRbo = 0;
    u32 Render::s_sceneW = 0;
    u32 Render::s_sceneH = 0;
    alignas(64) MultiArray<u32[], MAX_TIMELINE_SLOTS> Render::s_slotTextures{};
    alignas(64) MultiArray<u32[], MAX_TIMELINE_SLOTS> Render::s_slotGlyphCache{};
    struct TextureEntry
    {
        u32 resourceId;
        u32 texId;
    };
    constexpr u32 CLUSTER_TT_BUCKET_COUNT     = 8u;
    constexpr usize SLOT_TEXT_UTF8_CAP        = 2048;
    constexpr usize SLOT_TEXT_CHAR_MAP_CAP    = 1024;
    constexpr usize SLOT_FONT_FAMILY_CAP      = 128;
    constexpr u32 GLYPH_UPLOAD_STRIDE_F32     = 8u;
    constexpr i32 GL_UNPACK_FLIP_Y_WEBGL_ENUM = 0x9240;
    constexpr u32 CMD_DISPATCH_TABLE_SIZE     = 6u;
    // Dynamic power-of-2 open-addressed resourceId -> texId hash table (0B idle, unlimited >256 textures, O(1) lookup!)
    alignas(64) static MultiArray<TextureEntry[], 64> s_resourceTexTable{};
    static u32 s_resourceTexCount = 0u;
    // 4-Tier GL_TEXTURE_2D_ARRAY Bank (512 / 1024 / 2048 / 4096) — 100% original resolution, 0 downscale!
    struct TexArrayTierState {
        GLuint glHandle  = 0u;
        u16    sliceUsed = 0u;
        u16    sliceCap  = 0u;
    };
    static_assert(sizeof(TexArrayTierState) == 8u && std::is_standard_layout_v<TexArrayTierState>);
    static constexpr MultiArray<u16, 4> kTexArrayInitSlices = {{ 8u, 4u, 2u, 1u }};
    static constexpr MultiArray<GLsizei, 4> kTexArrayMipLevels = {{ 10, 11, 12, 13 }};
    alignas(64) static MultiArray<Render::TexArrayRef[], 64> s_texArrayTable{};
    static u32 s_texArrayCount = 0u;
    static MultiArray<TexArrayTierState, 4> s_texArrayTiers{};
    static u32 s_texArrayMipDirtyMask = 0u;
#if defined(STOCKCUT_HAS_GLES3)
    static GLuint s_texArrayReadFbo = 0u;
    static GLuint s_texArrayWriteFbo = 0u;
    static inline void sync_tex_array_mipmaps() noexcept
    {
        if (__builtin_expect(s_texArrayMipDirtyMask == 0u, 1)) return;
        u32 m = s_texArrayMipDirtyMask;
        s_texArrayMipDirtyMask = 0u;
        while (m != 0u)
        {
            const u32 t = static_cast<u32>(__builtin_ctz(m));
            m &= (m - 1u);
            const GLuint h = s_texArrayTiers[t].glHandle;
            if (h != 0u && s_texArrayTiers[t].sliceCap > 0u)
            {
                g_gpuState.bind_texture_array_dynamic(t, h);
                glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
            }
        }
    }
#endif
    static inline u32 hash_resource_id(u32 id) noexcept {
        return (id * 2654435761u) ^ (id >> 16);
    }
    static void rehash_tex_array_table(u32 newCap) noexcept {
        MultiArray<Render::TexArrayRef[], 64> nextTable{};
        nextTable.ensure_zeroed(newCap);
        const u32 mask = nextTable.capacity() - 1u;
        const u32 oldCap = s_texArrayTable.capacity();
        for (u32 i = 0u; i < oldCap; ++i) {
            const Render::TexArrayRef& e = s_texArrayTable[i];
            if (e.texId == 0u) continue;
            u32 idx = hash_resource_id(e.texId) & mask;
            while (nextTable[idx].texId != 0u) idx = (idx + 1u) & mask;
            nextTable[idx] = e;
        }
        s_texArrayTable = std::move(nextTable);
    }
    static void rehash_resource_textures(u32 newCap) noexcept {
        MultiArray<TextureEntry[], 64> nextTable{};
        nextTable.ensure_zeroed(newCap);
        const u32 mask = nextTable.capacity() - 1u;
        const u32 oldCap = s_resourceTexTable.capacity();
        for (u32 i = 0u; i < oldCap; ++i) {
            const TextureEntry& e = s_resourceTexTable[i];
            if (e.resourceId == 0u) continue;
            u32 idx = hash_resource_id(e.resourceId) & mask;
            while (nextTable[idx].resourceId != 0u) idx = (idx + 1u) & mask;
            nextTable[idx] = e;
        }
        s_resourceTexTable = std::move(nextTable);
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
        alignas(64) MultiArray<PassRenderTarget, timeline::runtime::RUNTIME_RENDER_TARGET_COUNT> s_passTargets{};
        // Dedicated Linear HDR (GL_R11F_G11F_B10F) Bloom Mip Pyramid Pool:
        // Physically separates HDR Bloom mips from RGBA8 Blur downsample targets -> 0 per-frame format thrash & 0 E_OUTOFMEMORY!
        alignas(64) MultiArray<PassRenderTarget, timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS> s_bloomMipTargets{};
        // ====================================================================
        // COMPOSITE ENTITY (DIV) SSOT SURFACE STACK & BITSET-TRACKED RT POOL
        // - Zero fixed depth cap: Stack<RenderSurfaceFrame> & ResourcePool<PassRenderTarget>.
        // - Stage s_sceneFbo/s_sceneTex/s_passTargets[1] are NEVER mutated by nested groups!
        // ====================================================================
        using SurfacePool = ResourcePool<PassRenderTarget>;
        static SurfacePool s_groupRtPool{};

        struct alignas(64) RenderSurfaceFrame
        {
            Key    ttKey         = 0ULL;                         //  0.. 7 (8B)
            GLuint fbo[2]        = { 0u, 0u };                   //  8..15 (8B: ping-pong pair [rtA, rtB])
            GLuint tex[2]        = { 0u, 0u };                   // 16..23 (8B)
            u32    rtIdx[2]      = { INVALID_U32, INVALID_U32 }; // 24..31 (8B: SurfacePool handles)
            u32    width         = 0u;                           // 32..35 (4B)
            u32    height        = 0u;                           // 36..39 (4B)
            float  originX       = 0.0f;                         // 40..43 (4B)
            float  originY       = 0.0f;                         // 44..47 (4B)
            GLuint prevPrimary   = 0u;                           // 48..51 (4B)
            u32    prevW         = 0u;                           // 52..55 (4B)
            u32    prevH         = 0u;                           // 56..59 (4B)
            u16    groupId       = INVALID_U16;                  // 60..61 (2B)
            u8     prevLiveIdx   = 0u;                           // 62     (1B)
            u8     shouldStoreTT = 0u;                           // 63     (1B)
        };
        static_assert(sizeof(RenderSurfaceFrame) == 64 && alignof(RenderSurfaceFrame) == 64,
                      "RenderSurfaceFrame must be exactly 64 bytes (1 L1 cacheline)");

        static Stack<RenderSurfaceFrame> s_targetStack{};

        [[nodiscard]] [[gnu::always_inline]] static inline float active_origin_x() noexcept {
            return s_targetStack.empty() ? 0.0f : s_targetStack.top().originX;
        }
        [[nodiscard]] [[gnu::always_inline]] static inline float active_origin_y() noexcept {
            return s_targetStack.empty() ? 0.0f : s_targetStack.top().originY;
        }
        [[nodiscard]] [[gnu::always_inline]] static inline GLuint active_surface_fbo(u8 liveIdx, GLuint stagePrimaryFbo) noexcept {
            if (s_targetStack.empty()) return (liveIdx == 0u) ? stagePrimaryFbo : s_passTargets[1].fbo;
            return s_targetStack.top().fbo[liveIdx & 1u];
        }
        [[nodiscard]] [[gnu::always_inline]] static inline GLuint active_surface_tex(u8 liveIdx, GLuint stageSceneTex) noexcept {
            if (s_targetStack.empty()) return (liveIdx == 0u) ? stageSceneTex : s_passTargets[1].tex;
            return s_targetStack.top().tex[liveIdx & 1u];
        }
        static GLuint s_groupCompProgram = 0u;
        static GLint  s_locGrpSrcRect    = -1;
        static GLint  s_locGrpAff0       = -1;
        static GLint  s_locGrpAff1       = -1;
        static GLint  s_locGrpDstOrigin  = -1;
        static GLint  s_locGrpClipRect   = -1;
        static GLint  s_locGrpMod        = -1;
        static GLint  s_locGrpTex        = -1;
        // 4096-texture Opaque Tag Bitset (512B L1) for JPEG / BMP / Video Hardware Early-Z Opaque Pass
        alignas(64) static MultiArray<u64, 64> s_opaqueTexBits{};
        // ----------------------------------------------------------------------------
        // TẦNG 4: STOCKFISH UNIVERSAL GPU SURFACE TRANSPOSITION TABLE & ZOBRIST PYRAMID
        // 4 Cụm x 4 Đường = 16 Bề Mặt Đồ Họa Tối Đa (Bounded VRAM <= 16 FBOs, 512B L1)
        // Dùng chung cho Static Z-Prefix & Untainted Frame theo cơ chế Aging LRU
        // ----------------------------------------------------------------------------
        alignas(64) static cache::TT<cache::GpuSurface, 4, 4> s_gpuSurfaceTT;
        alignas(64) static cache::ZPyramid<> s_zobristPyramid;
        alignas(64) static ChunkGrid<256> s_chunkGrid;
        alignas(64) static render::GpuTimerRing<4> s_gpuTimer{};
        alignas(64) static render::ReflexVSyncPacer s_vsyncPacer{};
        alignas(64) static render::FrameJit<16, 4> s_frameJit{};
        static Key  s_activeRegimeSig           = 0ULL;
        static u8   s_activeJitArm              = render::JIT_ARM_DIRECT_PAINTER;
        static u8   s_executedJitArm            = render::JIT_ARM_DIRECT_PAINTER;
        static u8   s_activeJitTier             = render::JIT_TIER_COLD;
        static bool s_lastFrameHadInvariantTape = false;
        static u32  s_lastObservedTier2Deopts   = 0u;
        inline void sync_jit_telemetry(Telemetry &telem) noexcept {
            telem.gpuTimeMs      = s_gpuTimer.emaGpuMs;
            telem.presentFps     = s_vsyncPacer.presentFps;
            telem.lateLatchMs    = s_vsyncPacer.lastLateLatchMs;
            telem.vsyncPeriodMs  = s_vsyncPacer.vsyncPeriodMs;
            telem.jitActiveArm   = static_cast<u32>(s_executedJitArm);
            telem.jitTierState   = static_cast<u32>(s_activeJitTier);
            telem.jitArmSwitches = s_frameJit.armSwitches;
            telem.gpuInFlight    = s_gpuTimer.inFlightCount;
        }
#if defined(STOCKCUT_HAS_GLES3)
        static render::PboRing<1024u * 1024u, 5u> s_chunkPboRing{};
#endif
        static bool s_lastFrameDirectToScreen = false;
        static bool s_sceneFboValid = false;
        static bool s_allowDirectToScreen = false;
        constexpr u64 kGpuSurfaceTTMaxFrameBytes = limits::Stage::GPU_TT_MAX_FRAME_BYTES;
        static Key s_lastParamKey = 0;
        static u32 s_mediaEpoch = 1u;
        static u32 s_lastW = 0;
        static u32 s_lastH = 0;
        static double s_lastNowMs = -1.0;
        static double s_currentFrameNowMs = 0.0;
        static float  s_currentFrameTimeSec = 0.0f;
        static float  s_currentFrameBass = 0.0f;
        static u32 s_lastCmdCount = 0;
        static bool s_prevFrameHadPostFx = false;
        // Stockfish Lazy AlignedPtr Buffers (eliminates >18 MB static bloat from renderer.o!)
        AlignedPtr<GlyphRun[]> s_glyphCachePtr{};
        inline GlyphRun* glyph_cache_buf() noexcept {
            if (!s_glyphCachePtr) {
                s_glyphCachePtr = make_unique_aligned_uninit<GlyphRun[]>(MAX_GLYPH_CACHE_SLOTS + 1u);
                std::memset(s_glyphCachePtr.get(), 0, sizeof(GlyphRun) * (MAX_GLYPH_CACHE_SLOTS + 1u));
            }
            return s_glyphCachePtr.get();
        }
        struct TextSource
        {
            MultiArray<char, SLOT_TEXT_UTF8_CAP> utf8;
            u16 utf8Len;
            MultiArray<char, SLOT_FONT_FAMILY_CAP> fontFamily;
            float lastShapedScaleX;
            u32 lastFontFileCount;
            bool dirty;
        };
        MultiArray<TextSource[], MAX_TIMELINE_SLOTS> s_slotTextSourcesPtr{};
        inline TextSource* slot_text_sources_buf(u32 neededSlots = MAX_TIMELINE_SLOTS) noexcept {
            if (neededSlots > s_slotTextSourcesPtr.capacity()) [[unlikely]] {
                s_slotTextSourcesPtr.ensure_zeroed(neededSlots);
            }
            return s_slotTextSourcesPtr.data();
        }
        using TextSourceMask = Mask<u64[], ((MAX_TIMELINE_SLOTS + 63u) / 64u)>;
        using GlyphCacheMask = Mask<u64[], ((MAX_GLYPH_CACHE_SLOTS + 63u) / 64u)>;
        TextSourceMask s_activeTextSourcesBB{};
        GlyphCacheMask s_usedGlyphCacheBB{};
        alignas(64) MultiArray<float, MAX_GLYPHS_PER_CACHED_RUN * GLYPH_UPLOAD_STRIDE_F32> s_glyphUploadScratch{};
        alignas(64) MultiArray<float, MAX_LINES_PER_CACHED_RUN> s_lineWidthsScratch{};
        GLint s_locInstancedInvRes = -1;
        GLint s_locInstancedInvMaxZ = -1;
        GLint s_locOpaqueInvRes = -1;
        GLint s_locOpaqueInvMaxZ = -1;
        GLint s_locCopyTex = -1;
        GLint s_locBlurTex = -1;
        GLint s_locBlurTexel = -1;
        GLint s_locBlurDir = -1;
        GLint s_locBlurTapCount = -1;
        GLint s_locBlurWeights = -1;
        GLint s_locBlurOffsets = -1;
        GLint s_locBloomExtTex = -1;
        GLint s_locBloomExtTexel = -1;
        GLint s_locBloomExtKnee = -1;
        GLint s_locBloomExtColTex = -1;
        GLint s_locBloomExtColTexel = -1;
        GLint s_locBloomExtColTol = -1;
        GLint s_locBloomExtColTarget = -1;
        GLint s_locBloomExtColTargetNorm = -1;
        GLint s_locBloomDownTex = -1;
        GLint s_locBloomDownTexel = -1;
        GLint s_locBloomUpInPlaceTex = -1;
        GLint s_locBloomUpInPlaceTexel = -1;
        GLint s_locBloomUpInPlaceWLow = -1;
        GLint s_locBloomCompTex = -1;
        GLint s_locBloomCompBase = -1;
        GLint s_locBloomCompTexel = -1;
        GLint s_locBloomCompGlowTexel = -1;
        GLint s_locBloomCompIntensity = -1;
        GLint s_locBloomCompFactor = -1;
        GLint s_locBloomCompAa = -1;
        GLint s_locBloomCompEnv = -1;
        GLint s_locBloomCompNoAaTex = -1;
        GLint s_locBloomCompNoAaBase = -1;
        GLint s_locBloomCompNoAaGlowTexel = -1;
        GLint s_locBloomCompNoAaScale = -1;
        GLint s_locBloomCompNoAaEnv = -1;
        constexpr u32 MAX_DYN_TEX_SLOTS = 4u;
        MultiArray<GLuint, MAX_DYN_TEX_SLOTS> s_boundTextures{};
        u32 s_boundTexCount = 0;
#if defined(STOCKCUT_HAS_GLES3)
        // Standard / Transparent Instanced Fragment Shader:
        // - 4-Tier GL_TEXTURE_2D_ARRAY (u_texArr0..3 on units 0..3 -> 8,192 distinct textures in 1 draw!)
        // - 4 Dynamic sampler2D slots (u_dynTex0..3 on units 4..7 -> Glyph Atlas, Video, non-square Masked)
        // - flat integer varyings + mediump FP16 color math + ZERO discard (keeps Hardware Early-Z 100% active!)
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
void main() {
    mediump float opacity = v_color.a;
    if (v_mode == 0) {
        outColor = vec4(v_color.rgb * opacity, opacity);
        return;
    }
    mediump vec4 col = sampleBatchTex(v_texTier, v_texSlice, v_uv);
    if (v_mode == 3) {
        mediump float cov = col.r * opacity;
        outColor = vec4(v_color.rgb * cov, cov);
    } else {
        outColor = vec4(col.rgb * v_color.rgb, col.a) * opacity;
    }
}
)";
        // Dedicated Hardware Early-Z Front-to-Back Opaque Shader (GL_BLEND=OFF, GL_DEPTH_TEST=ON, ZERO discard!)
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
void main() {
    if (v_mode == 0) {
        outColor = vec4(v_color.rgb, 1.0);
        return;
    }
    mediump vec4 col = sampleBatchTex(v_texTier, v_texSlice, v_uv);
    outColor = vec4(col.rgb * v_color.rgb, 1.0);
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
    outColor = vec4(max(sum, vec3(0.0)), 1.0);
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
    outColor = vec4(max(sum, vec3(0.0)), 1.0);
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
        static void ensure_fbo_target_fmt(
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
            g_gpuState.bind_texture<0>(tex);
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
            g_gpuState.bind_texture<0>(0);
            curW = w;
            curH = h;
            curFmt = internalFmt;
            g_gpuState.invalidate_fbo();
        }
        static void ensure_fbo_target(GLuint &fbo, GLuint &tex, u32 &curW, u32 &curH, u32 w, u32 h, GLint filter) noexcept
        {
            GLenum fmt = (curW == w && curH == h && tex != 0u) ? GL_RGBA8 : 0u;
            ensure_fbo_target_fmt(fbo, tex, curW, curH, fmt, w, h, filter, GL_RGBA8);
        }
        static u32 s_sceneDepthW = 0u;
        static u32 s_sceneDepthH = 0u;
        // Lazy GPU L2/LLC-Resident Ping-Pong Tile FBOs (<= 1024x1024 pair -> 0B unless multi-epoch tiling runs!)
        static constexpr u32 kL2TileDim = 1024u;
        static GLuint s_l2TileFbo[2] = { 0u, 0u };
        static GLuint s_l2TileTex[2] = { 0u, 0u };
        static u32    s_l2TileW[2]   = { 0u, 0u };
        static u32    s_l2TileH[2]   = { 0u, 0u };
        // Lazy Float32 overflow fallback programs (0 compile cost unless a quad exceeds +-8190 px / [0,1] UV!)
        static GLuint s_instancedF32Program       = 0u;
        static GLuint s_instancedOpaqueF32Program = 0u;
        static GLint  s_locInstancedF32InvRes     = -1;
        static GLint  s_locInstancedF32InvMaxZ    = -1;
        static GLint  s_locOpaqueF32InvRes        = -1;
        static GLint  s_locOpaqueF32InvMaxZ       = -1;

        static void ensure_scene_fbo_color(
            GLuint &fbo, GLuint &tex, GLuint &depthRbo, u32 &curW, u32 &curH, u32 w, u32 h
        ) noexcept
        {
            assert(w > 0u && h > 0u);
            if (curW == w && curH == h && tex != 0u && fbo != 0u)
                return;
            if (!tex) glGenTextures(1, &tex);
            if (!fbo) glGenFramebuffers(1, &fbo);
            g_gpuState.bind_texture<0>(tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            if (depthRbo != 0u && (s_sceneDepthW != w || s_sceneDepthH != h))
            {
                // Detach & free stale depth RBO on resize (lazily re-allocated ONLY when useEarlyZ==true -> saves 16.6 MB @ 4K!)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
                glDeleteRenderbuffers(1, &depthRbo);
                depthRbo = 0u;
                s_sceneDepthW = 0u;
                s_sceneDepthH = 0u;
            }
            curW = w;
            curH = h;
            g_gpuState.invalidate_fbo();
        }
        static void ensure_scene_fbo_depth_attached(
            GLuint fbo, GLuint &depthRbo, u32 w, u32 h
        ) noexcept
        {
            assert(fbo != 0u && w > 0u && h > 0u);
            if (depthRbo != 0u && s_sceneDepthW == w && s_sceneDepthH == h)
                return;
            if (!depthRbo) glGenRenderbuffers(1, &depthRbo);
            glBindRenderbuffer(GL_RENDERBUFFER, depthRbo);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRbo);
            s_sceneDepthW = w;
            s_sceneDepthH = h;
            g_gpuState.invalidate_fbo();
        }
        static inline void ensure_l2_tile_fbos(u32 tileW, u32 tileH) noexcept
        {
            const u32 w = min<u32>(kL2TileDim, max<u32>(16u, tileW));
            const u32 h = min<u32>(kL2TileDim, max<u32>(16u, tileH));
            for (u32 i = 0u; i < 2u; ++i)
            {
                ensure_fbo_target(s_l2TileFbo[i], s_l2TileTex[i], s_l2TileW[i], s_l2TileH[i], w, h, GL_LINEAR);
            }
        }
        // Unified FrameDirty<Slots, SpatialBit256> for 4K Disjoint Multi-Rect Partial Update (0 duplicate struct!)
        static FrameDirty<MAX_TIMELINE_SLOTS, SpatialBit256> s_dirty256{};
        static u32 s_lastInstancedResW = 0u;
        static u32 s_lastInstancedResH = 0u;
        static float s_lastInstancedInvMaxZ = -1.0f;
        static u32 s_lastOpaqueResW = 0u;
        static u32 s_lastOpaqueResH = 0u;
        static float s_lastOpaqueInvMaxZ = -1.0f;
        static float s_currentInvMaxZ  = 0.0f;
        static u32 s_currentQuadZRank  = 0u;
        static GLuint  s_currentBatchProgram = 0u;
        static Blend   s_activeBlend   = Blend::Normal;
        static GLuint  s_backdropFbo   = 0u;
        static GLuint  s_backdropTex   = 0u;
        static u32     s_backdropW     = 0u;
        static u32     s_backdropH     = 0u;
        // Lazy ping-pong Temporal Feedback History Ring (0B VRAM until AUX_HISTORY_RING active!)
        static GLuint  s_historyFbo[2] = { 0u, 0u };
        static GLuint  s_historyTex[2] = { 0u, 0u };
        static u32     s_historyW[2]   = { 0u, 0u };
        static u32     s_historyH[2]   = { 0u, 0u };
        static u32     s_historyReadIdx = 0u;
        static bool    s_inHistoryWarmup = false;

        static void release_pass_rt(PassRenderTarget& rt) noexcept
        {
            if (rt.fbo != 0u) { glDeleteFramebuffers(1, &rt.fbo); rt.fbo = 0u; }
            if (rt.tex != 0u) { glDeleteTextures(1, &rt.tex);     rt.tex = 0u; }
            rt.width = 0u;
            rt.height = 0u;
            rt.internalFmt = 0u;
        }

        static void flush_plain_batch_only(GLuint whiteTex) noexcept;
        static void flush_batch_pass(GLuint whiteTex) noexcept;
        static u32 acquire_group_rt(u32 w, u32 h) noexcept;
        static inline void release_group_rt(u32 idx) noexcept;

        // Hardware-Instanced Mega-Item-FX Batcher (64B ItemFxInstance + 16KB UBO Ring + Per-Chain Tape Dedup):
        // Coalesces up to 1,024 animated ItemFX + interleaved plain quads (up to 16 distinct FX chains)
        // into 1 single glDrawArraysInstanced call, 1 program bind, and 1 UBO upload!
        struct alignas(64) ItemFxBatcher
        {
            MultiArray<effect::ItemFxInstance, effect::ITEM_BATCH_MAX_INSTANCES> instances;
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
            u16   batchSpecMask = 0u;
            bool  opaquePass    = false;
            Blend activeBlend   = Blend::Normal;

            inline void set_hw_blend(Blend op) noexcept
            {
                g_gpuState.set_blend<true>();
                const usize bi = static_cast<usize>(op);
                assert(bi < static_cast<usize>(Blend::Nb));
                const BlendFactors& bf = kBlendFactors[bi];
                g_gpuState.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
                activeBlend = op;
                s_activeBlend = op;
            }

            inline void flush_draw_only(GLuint whiteTex) noexcept
            {
                if (instCount == 0u) return;
#if defined(__EMSCRIPTEN__)
                const u32 targetW = g_gpuState.currentViewportW;
                const u32 targetH = g_gpuState.currentViewportH;
                assert(targetW > 0u && targetH > 0u);
                const GLuint texArrHandles[4] = {
                    static_cast<GLuint>(Render::get_tex_array_handle(0u)),
                    static_cast<GLuint>(Render::get_tex_array_handle(1u)),
                    static_cast<GLuint>(Render::get_tex_array_handle(2u)),
                    static_cast<GLuint>(Render::get_tex_array_handle(3u))
                };
                for (u32 d = dynTexCount; d < 4u; ++d) dynTex[d] = whiteTex;
                const Span<const float> tapeSpan(tape.data(), tapeCursor * 4u);

                // PHA 2 (A3): Phase-1 Early-Z Radix-Bucket Sorting by chainId (100% Bit-Exact via HW Depth Buffer!):
                // Collapses 4-way GPU Warp Divergence -> 0-switch single-chain specialized shaders + tight per-bucket tierMask
                // while preserving exact Front-to-Back order within every bucket for maximum Hi-Z rejection!
                if (opaquePass && chainCount > 1u && instCount >= 16u)
                {
                    alignas(64) static MultiArray<effect::ItemFxInstance, effect::ITEM_BATCH_MAX_INSTANCES> sortedInst{};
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
                        effect::fuse_run_item_batch_instanced(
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
                        effect::fuse_run_item_batch_instanced(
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

                const u16 effMask = opaquePass
                    ? static_cast<u16>(batchSpecMask | effect::ITEM_BATCH_SPEC_OPAQUE_OUT)
                    : batchSpecMask;
                effect::fuse_run_item_batch_instanced(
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

            inline void flush_and_reset(GLuint whiteTex) noexcept
            {
                if (instCount > 0u)
                {
                    flush_draw_only(whiteTex);
                }
                if (chainCount > 0u)
                {
                    planBank ^= 1u;
                    chainCount = 0u;
                    tapeCursor = 0u;
                    dynTexCount = 0u;
                }
                if (!opaquePass && activeBlend != Blend::Normal)
                {
                    set_hw_blend(Blend::Normal);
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

            inline bool resolve_tex(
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
                const Render::TexArrayRef* ta = (!needsDynSampler2D)
                    ? Render::lookup_texture_array(texId) : nullptr;
                if (ta != nullptr && ta->slice < 2048u)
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

            inline bool push_item_fx(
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
                if (!effect::ItemFxInstance::fits_compact_v4(r4, xf, static_cast<float>(spec.padPx))) [[unlikely]]
                {
                    return false;
                }
                const Vec4f c4 = qp.color4[idx];
                const QuadMeta m = qp.meta[idx];
                const u32 texId = qp.texIds[idx];

                const float timeSec = s_currentFrameTimeSec;
                const float bass    = s_currentFrameBass;

                // Zero-copy O(1) structural rawSpecKey directly from Spec::gpu_fx (0 16KB FxCall stack frame!)
                const Span<const GpuFxEntry> fxEntries = Specs::get().gpu_fx(spec);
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
                if (!opaquePass && instCount == 0u && g_gpuInstancedBatch.count() > 0u)
                {
                    flush_plain_batch_only(whiteTex);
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
                                flush_and_reset(whiteTex);
                                retryAfterFlush = true;
                                break;
                            }
                            return false;
                        }
                        const u32 w = effect::pack_spec_chain_tape_fast(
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
                            if (instCount > 0u) { flush_and_reset(whiteTex); continue; }
                            return false;
                        }
                        effect::FxCall calls[MAX_ITEM_GPU_FX];
                        const u32 collectedCnt = effect::collect_item_fx_calls(spec, m.slot, timeSec, bass, c4.w, calls);
                        if (collectedCnt == 0u) return false;
                        const u32 itemW = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
                        const u32 itemH = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
                        const u32 curBank  = planBank;
                        const u32 prevBank = curBank ^ 1u;
                        effect::Plan& workPlan = plans[curBank][chainCount];
                        workPlan.compile_or_patch(
                            plans[prevBank][chainCount], calls, collectedCnt, itemW, itemH,
                            effect_algebra::TileSum::full_active());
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
                            if (instCount > 0u) { flush_and_reset(whiteTex); continue; }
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
                            chainHasSample[newC]    = ie.hasSampleStage;
                            foundChain              = newC + 1u;
                            needsDyn                = (ie.hasSampleStage != 0u);
                        }
                    }

                    // 3. Resolve Texture2DArray tier/slice OR 4-slot dynamic sampler2D
                    u32 texTier = 4u, texSlice = 0u;
                    float uvScaleX = 1.0f, uvScaleY = 1.0f, halfTexel = 0.0f;
                    if (!resolve_tex(m.renderMode, texId, needsDyn,
                                     texTier, texSlice, uvScaleX, uvScaleY, halfTexel))
                    {
                        if (instCount > 0u) { flush_and_reset(whiteTex); continue; }
                        return false;
                    }

                    // 4. Blend mode switch (skipped in Phase-1 Opaque Early-Z pass where GL_BLEND=OFF!)
                    if (!opaquePass)
                    {
                        if (desiredBlend != activeBlend)
                        {
                            if (instCount > 0u) flush_draw_only(whiteTex);
                            set_hw_blend(desiredBlend);
                        }
                        else if (instCount == 0u && s_activeBlend != Blend::Normal)
                        {
                            set_hw_blend(Blend::Normal);
                        }
                    }
                    if (instCount >= effect::ITEM_BATCH_MAX_INSTANCES)
                    {
                        flush_draw_only(whiteTex);
                    }

                    const float ndcZ = (s_currentInvMaxZ > 0.0f)
                        ? (0.995f - static_cast<float>(s_currentQuadZRank + 1u) * s_currentInvMaxZ)
                        : 0.0f;
                    const float ox = active_origin_x();
                    const float oy = active_origin_y();
                    const Vec4f r4Loc{ r4.x - ox, r4.y - oy, r4.z, r4.w };
                    const Vec4f xfLoc{ xf.x - ox, xf.y - oy, xf.z, xf.w };
                    effect::ItemFxInstance& dst = instances[instCount++];
                    dst.pack_from_v4(
                        r4Loc, xfLoc, c4, uvScaleX, uvScaleY, static_cast<float>(spec.padPx), ndcZ,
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
            inline bool push_plain(
                const QuadPlanes& qp, u32 idx, const Spec* slotSpec, GLuint whiteTex
            ) noexcept
            {
                const float ox = active_origin_x();
                const float oy = active_origin_y();
                const Vec4f r4{ qp.rect4[idx].x - ox, qp.rect4[idx].y - oy, qp.rect4[idx].z, qp.rect4[idx].w };
                const Vec4f xf{ qp.xform4[idx].x - ox, qp.xform4[idx].y - oy, qp.xform4[idx].z, qp.xform4[idx].w };
                if (!effect::ItemFxInstance::fits_compact_v4(r4, xf, 0.0f)) [[unlikely]]
                {
                    flush_and_reset(whiteTex);
                    return false;
                }
                const QuadMeta m = qp.meta[idx];
                const u32 texId = qp.texIds[idx];
                u32 texTier = 4u, texSlice = 0u;
                float uvScaleX = 1.0f, uvScaleY = 1.0f, halfTexel = 0.0f;
                if (!resolve_tex(m.renderMode, texId, false,
                                 texTier, texSlice, uvScaleX, uvScaleY, halfTexel))
                {
                    flush_and_reset(whiteTex);
                    return false;
                }
                const Blend desiredBlend = (slotSpec && slotSpec->hw_blend()) ? slotSpec->blend() : Blend::Normal;
                if (!opaquePass && desiredBlend != activeBlend)
                {
                    if (instCount > 0u) flush_draw_only(whiteTex);
                    set_hw_blend(desiredBlend);
                }
                if (instCount >= effect::ITEM_BATCH_MAX_INSTANCES)
                {
                    flush_draw_only(whiteTex);
                }
                const Vec4f c4 = qp.color4[idx];
                const float ndcZ = (s_currentInvMaxZ > 0.0f)
                    ? (0.995f - static_cast<float>(s_currentQuadZRank + 1u) * s_currentInvMaxZ)
                    : 0.0f;
                effect::ItemFxInstance& dst = instances[instCount++];
                dst.pack_from_v4(
                    r4, xf, c4, uvScaleX, uvScaleY, 0.0f, ndcZ,
                    effect::ItemFxInstance::pack_meta(texSlice, texTier, m.renderMode, 0u, 0u));
                batchSpecMask |= static_cast<u16>(
                    ((m.renderMode != QUAD_MODE_COLOR) ? (1u << min<u32>(texTier, 4u)) : 0u) |
                    ((m.renderMode == QUAD_MODE_COLOR) ? effect::ITEM_BATCH_SPEC_MODE_SOLID : 0u) |
                    effect::ITEM_BATCH_SPEC_HAS_PLAIN);
                return true;
            }
        };
        static ItemFxBatcher s_itemFxBatcher{};

        // Tier-A 0-FBO Hardware Blend Mode Switcher (0 extra VRAM, 0 copy, 0 branch — single kBlendFactors[] load!)
        static inline void apply_blend(Blend op, GLuint whiteTex) noexcept
        {
            static_assert(kBlendFactors[static_cast<usize>(Blend::Normal)].srcRGB == GL_ONE &&
                          kBlendFactors[static_cast<usize>(Blend::Normal)].dstRGB == GL_ONE_MINUS_SRC_ALPHA &&
                          kBlendFactors[static_cast<usize>(Blend::Invert)].srcRGB == GL_ONE_MINUS_DST_COLOR &&
                          kBlendFactors[static_cast<usize>(Blend::Multiply)].srcRGB == GL_DST_COLOR &&
                          kBlendFactors[static_cast<usize>(Blend::Erase)].srcRGB == GL_ZERO,
                          "kBlendFactors ABI must match <GLES3/gl3.h>");
            if (op == s_activeBlend) [[likely]] return;
            const bool wasOpaque = s_itemFxBatcher.opaquePass;
            flush_batch_pass(whiteTex);
            if (wasOpaque) s_itemFxBatcher.opaquePass = true;
            g_gpuState.set_blend<true>();
            const usize idx = static_cast<usize>(op);
            assert(idx < static_cast<usize>(Blend::Nb));
            const BlendFactors& bf = kBlendFactors[idx];
            g_gpuState.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
            s_activeBlend = op;
        }

        // Tier-B Tight Tile-Scissor Backdrop Snapshot (~3-8% of 1080p VRAM bandwidth!)
        static inline void blit_tight_backdrop_aabb(
            GLuint srcFbo, u32 sw, u32 sh,
            float x0, float y0, float x1, float y1) noexcept
        {
            if (sw == 0u || sh == 0u) return;
            if (s_backdropFbo == 0u || s_backdropW != sw || s_backdropH != sh)
            {
                GLenum fmt = GL_RGBA8;
                ensure_fbo_target_fmt(s_backdropFbo, s_backdropTex, s_backdropW, s_backdropH, fmt, sw, sh, GL_LINEAR, GL_RGBA8);
            }
            const i32 ix0 = clamp<i32>(static_cast<i32>(std::floor(x0)), 0, static_cast<i32>(sw));
            const i32 ix1 = clamp<i32>(static_cast<i32>(std::ceil(x1)),  0, static_cast<i32>(sw));
            const i32 iy0 = clamp<i32>(static_cast<i32>(std::floor(y0)), 0, static_cast<i32>(sh));
            const i32 iy1 = clamp<i32>(static_cast<i32>(std::ceil(y1)),  0, static_cast<i32>(sh));
            if (ix1 <= ix0 || iy1 <= iy0) return;
            const i32 glY0 = static_cast<i32>(sh) - iy1;
            const i32 glY1 = static_cast<i32>(sh) - iy0;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, srcFbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_backdropFbo);
            glBlitFramebuffer(ix0, glY0, ix1, glY1, ix0, glY0, ix1, glY1, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            g_gpuState.invalidate_fbo();
            g_gpuState.bind_framebuffer(srcFbo, sw, sh);
#if defined(__EMSCRIPTEN__)
            effect::fuse_bind_backdrop_tex(s_backdropTex);
#endif
        }

        using ItemSpecPlanTT = cache::TT<effect::Plan, 4, 2>;
        static AlignedPtr<ItemSpecPlanTT> s_itemSpecPlanTT{};

        // Unified Item-Space Quad GPU Spec Pipeline via EffectFusionKernel + Zobrist PipeTT!
        // Renders straight into active FBO (works identically in DirectScanout fbo=0, s_sceneFbo, & Export),
        // honors rotRad/pivot/padPx/Early-Z ndcZ, zero border smear, and 4-channel u_tape[o]=(time,1.0,bass,alpha).
        static inline bool execute_item_gpu_spec(
            const QuadPlanes &qp,
            u32 idx,
            const Spec &spec,
            GLuint whiteTex,
            GLuint customInTex = 0u,
            const Vec4f *customRect = nullptr) noexcept
        {
#if defined(__EMSCRIPTEN__)
            const GLuint targetFbo = g_gpuState.currentFbo;
            const u32 targetW      = g_gpuState.currentViewportW;
            const u32 targetH      = g_gpuState.currentViewportH;
            assert(targetW > 0u && targetH > 0u);
            const Vec4f r4 = customRect ? *customRect : qp.rect4[idx];
            if (r4.z <= 0.0f || r4.w <= 0.0f) return false;
            const Vec4f xf = qp.xform4[idx];
            const float alpha = customRect ? 1.0f : qp.color4[idx].w;
            const QuadMeta m = qp.meta[idx];
            const u32 texId = qp.texIds[idx];

            const bool wasOpaque = s_itemFxBatcher.opaquePass;
            flush_batch_pass(whiteTex);
            if (wasOpaque) s_itemFxBatcher.opaquePass = true;

            const float pad = customRect ? 0.0f : static_cast<float>(spec.padPx);
            if (spec.needs_backdrop())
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

            const float timeSec = static_cast<float>(s_currentFrameNowMs * 0.001);
            const float bass = active_audio_map().sample_level(s_currentFrameNowMs >= 0.0 ? s_currentFrameNowMs : 0.0);

            // HOT PATH: 0 if, 0 pointer chasing, 0 EffectRegistry/EffectArena lookups (pre-validated at Cold Admission Gate!)
            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls(
                spec, m.slot, timeSec, bass, alpha, calls);

            if (!s_itemSpecPlanTT) [[unlikely]] {
                s_itemSpecPlanTT = make_unique_aligned<ItemSpecPlanTT>();
            }
            const u32 itemW = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
            const u32 itemH = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
            const Key planKey = hash_mix64(
                spec.key ^ (static_cast<u64>(m.slot) << 40),
                (static_cast<u64>(itemW) << 16) | static_cast<u64>(itemH)) | 1ULL;
            bool planHit = false;
            auto* planEntry = s_itemSpecPlanTT->probe_or_allocate(planKey, planHit);
            effect::Plan& itemPlan = planEntry->payload;
            if (!planHit) itemPlan.epochCount = 0u;
            itemPlan.compile_or_patch(
                itemPlan, calls, callCnt, itemW, itemH, effect_algebra::TileSum::full_active());
            if (itemPlan.epochCount == 0u) return false;

            const GLuint inTex = (customInTex != 0u) ? customInTex : ((texId != 0u) ? texId : whiteTex);
            const float invTargetW2    =  2.0f / static_cast<float>(targetW);
            const float negInvTargetH2 = -2.0f / static_cast<float>(targetH);
            const float ndcZ = (s_currentInvMaxZ > 0.0f)
                ? (0.995f - static_cast<float>(s_currentQuadZRank + 1u) * s_currentInvMaxZ)
                : 0.0f;

            bool drew = false;
            g_gpuState.bind_vao(Render::get_quad_vao());
            const u32 gridN = static_cast<u32>(spec.gridN);
            if (itemPlan.epochCount == 1u)
            {
                if (wasOpaque)
                {
                    g_gpuState.set_blend<false>();
                }
                else
                {
                    g_gpuState.set_blend<true>();
                    if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                    else                 g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                }
                if (effect::fuse_run_item_quad(
                        itemPlan, itemPlan.epochs[0], inTex,
                        r4.x - active_origin_x(), r4.y - active_origin_y(), r4.z, r4.w,
                        xf.x - active_origin_x(), xf.y - active_origin_y(), xf.z, pad,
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
                const bool prevSc = g_gpuState.scissorEnabled;
                const bool prevDt = g_gpuState.depthTestEnabled;
                const bool prevDw = g_gpuState.depthWriteEnabled;
                g_gpuState.set_scissor<false>();
                g_gpuState.set_depth_test<false>();
                g_gpuState.set_blend<false>();
                GLuint curInTex = inTex;
                const float invW2 =  2.0f / static_cast<float>(ppW);
                const float negH2 = -2.0f / static_cast<float>(ppH);
                for (u32 e = 0u; e + 1u < itemPlan.epochCount; ++e)
                {
                    const u32 dstIdx = ((e & 1u) == 0u || rtB == INVALID_U32) ? rtA : rtB;
                    const PassRenderTarget& dstRt = s_groupRtPool[dstIdx];
                    g_gpuState.bind_framebuffer(dstRt.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    const float eQX  = (e == 0u) ? pad : 0.0f;
                    const float eQY  = (e == 0u) ? pad : 0.0f;
                    const float eQW  = (e == 0u) ? r4.z : static_cast<float>(ppW);
                    const float eQH  = (e == 0u) ? r4.w : static_cast<float>(ppH);
                    const float ePad = (e == 0u) ? pad : 0.0f;
                    if (effect::fuse_run_item_quad(
                            itemPlan, itemPlan.epochs[e], curInTex,
                            eQX, eQY, eQW, eQH,
                            ppW * 0.5f, ppH * 0.5f, 0.0f, ePad,
                            invW2, negH2, 0.0f, 1u))
                    {
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                        curInTex = dstRt.tex;
                    }
                }
                g_gpuState.bind_framebuffer(targetFbo, targetW, targetH);
                if (prevSc) g_gpuState.set_scissor<true>();
                if (prevDt) g_gpuState.set_depth_test<true>();
                if (prevDw) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
                if (wasOpaque)
                {
                    g_gpuState.set_blend<false>();
                }
                else
                {
                    g_gpuState.set_blend<true>();
                    if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                    else                 g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                }
                if (effect::fuse_run_item_quad(
                        itemPlan, itemPlan.epochs[itemPlan.epochCount - 1u], curInTex,
                        r4.x - pad - active_origin_x(), r4.y - pad - active_origin_y(),
                        static_cast<float>(ppW), static_cast<float>(ppH),
                        xf.x - active_origin_x(), xf.y - active_origin_y(), xf.z, 0.0f,
                        invTargetW2, negInvTargetH2, ndcZ, gridN))
                {
                    if (gridN > 1u) glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(gridN * gridN * 6u));
                    else            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    drew = true;
                }
                release_group_rt(rtA);
                if (rtB != INVALID_U32) release_group_rt(rtB);
            }

            if (s_activeBlend != Blend::Normal)
            {
                apply_blend(Blend::Normal, whiteTex);
            }
            return drew;
#else
            (void)qp; (void)idx; (void)spec; (void)whiteTex;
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
        static inline bool read_surface_proj(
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
            const Span<const GpuFxEntry> entries = Specs::get().gpu_fx(spec);
            const auto& fxReg   = effect_registry::EffectRegistry::instance();
            const auto& fxArena = effect_catalog::global_effect_arena();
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

        static inline bool execute_item_proj_spec(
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
            const GLuint targetFbo = g_gpuState.currentFbo;
            const u32 targetW      = g_gpuState.currentViewportW;
            const u32 targetH      = g_gpuState.currentViewportH;
            if (targetW == 0u || targetH == 0u || projRect.z <= 0.0f || projRect.w <= 0.0f || bitmapTex == 0u) return false;

            const float timeSec = static_cast<float>(s_currentFrameNowMs * 0.001);
            const float bass    = s_currentFrameBass;
            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls<true>(
                spec, slot, timeSec, bass, itemAlpha, calls);
            if (callCnt == 0u) return false;

            if (!s_itemSpecPlanTT) [[unlikely]] {
                s_itemSpecPlanTT = make_unique_aligned<ItemSpecPlanTT>();
            }
            const u32 itemW = max<u32>(1u, static_cast<u32>(projRect.z + 0.5f));
            const u32 itemH = max<u32>(1u, static_cast<u32>(projRect.w + 0.5f));
            const Key planKey = hash_mix64(
                spec.key ^ (static_cast<u64>(slot) << 40) ^ 0x50524F4A5F504C4EULL,
                (static_cast<u64>(itemW) << 16) | static_cast<u64>(itemH)) | 1ULL;
            bool planHit = false;
            auto* planEntry = s_itemSpecPlanTT->probe_or_allocate(planKey, planHit);
            effect::Plan& projPlan = planEntry->payload;
            if (!planHit) projPlan.epochCount = 0u;
            projPlan.compile_or_patch(
                projPlan, calls, callCnt, itemW, itemH, effect_algebra::TileSum::full_active());
            if (projPlan.epochCount == 0u) return false;

            const float invTargetW2    =  2.0f / static_cast<float>(targetW);
            const float negInvTargetH2 = -2.0f / static_cast<float>(targetH);
            const float ox = active_origin_x();
            const float oy = active_origin_y();
            bool drew = false;
            g_gpuState.bind_vao(Render::get_quad_vao());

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
                    const PassRenderTarget& prtA = s_groupRtPool[rtA];
                    const PassRenderTarget& prtB = s_groupRtPool[rtB];
                    const bool prevSc = g_gpuState.scissorEnabled;
                    const bool prevDt = g_gpuState.depthTestEnabled;
                    const bool prevDw = g_gpuState.depthWriteEnabled;

                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<false>();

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
                            const PassRenderTarget& dstRt = s_groupRtPool[dstIdx];
                            g_gpuState.bind_texture<0>(0);
                            g_gpuState.bind_framebuffer(dstRt.fbo, mW, mH);
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            if (effect::fuse_run_item_quad(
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
                    g_gpuState.bind_texture<0>(0);
                    g_gpuState.bind_framebuffer(prtA.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    const bool pass0Ok = effect::fuse_run_item_quad(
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
                        auto* bEntry = s_itemSpecPlanTT->probe_or_allocate(blurKey, bHit);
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
                            g_gpuState.bind_texture<0>(0);
                            g_gpuState.bind_framebuffer(prtB.fbo, ppW, ppH);
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            if (effect::fuse_run_item_quad(
                                    blurPlan, blurPlan.epochs[0], prtA.tex,
                                    0.0f, 0.0f, static_cast<float>(ppW), static_cast<float>(ppH),
                                    static_cast<float>(ppW) * 0.5f, static_cast<float>(ppH) * 0.5f, 0.0f, 0.0f,
                                    invPpW2, negPpH2, 0.0f, 1u))
                            {
                                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

                                // Pass 2 (Vertical 1D Gaussian): rtB -> targetFbo DIRECTLY around exact pivot & rotation!
                                g_gpuState.bind_texture<0>(0);
                                g_gpuState.bind_framebuffer(targetFbo, targetW, targetH);
                                if (prevSc) g_gpuState.set_scissor<true>();
                                if (prevDt) g_gpuState.set_depth_test<true>();
                                if (prevDw) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
                                g_gpuState.set_blend<true>();
                                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                                else                 g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

                                const float padX = static_cast<float>(pad) * (projRect.z / static_cast<float>(itemW));
                                const float padY = static_cast<float>(pad) * (projRect.w / static_cast<float>(itemH));
                                if (effect::fuse_run_item_quad(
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
                        g_gpuState.bind_texture<0>(0);
                        g_gpuState.bind_framebuffer(targetFbo, targetW, targetH);
                        if (prevSc) g_gpuState.set_scissor<true>();
                        if (prevDt) g_gpuState.set_depth_test<true>();
                        if (prevDw) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
                    }
                    release_group_rt(rtA);
                    release_group_rt(rtB);
                    g_gpuState.bind_texture<0>(0);
                    if (s_activeBlend != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                    return drew;
                }
            }

            if (projPlan.epochCount == 1u)
            {
                g_gpuState.set_blend<true>();
                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                else                 g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                if (effect::fuse_run_item_quad(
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
                const bool prevSc = g_gpuState.scissorEnabled;
                const bool prevDt = g_gpuState.depthTestEnabled;
                const bool prevDw = g_gpuState.depthWriteEnabled;
                g_gpuState.set_scissor<false>();
                g_gpuState.set_depth_test<false>();
                g_gpuState.set_blend<false>();
                GLuint curInTex = bitmapTex;
                const float invW2 =  2.0f / static_cast<float>(ppW);
                const float negH2 = -2.0f / static_cast<float>(ppH);
                for (u32 e = 0u; e + 1u < projPlan.epochCount; ++e)
                {
                    const u32 dstIdx = ((e & 1u) == 0u || rtB == INVALID_U32) ? rtA : rtB;
                    const PassRenderTarget& dstRt = s_groupRtPool[dstIdx];
                    g_gpuState.bind_texture<0>(0);
                    g_gpuState.bind_framebuffer(dstRt.fbo, ppW, ppH);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    if (effect::fuse_run_item_quad(
                            projPlan, projPlan.epochs[e], curInTex,
                            0.0f, 0.0f, static_cast<float>(ppW), static_cast<float>(ppH),
                            static_cast<float>(ppW) * 0.5f, static_cast<float>(ppH) * 0.5f, 0.0f, 0.0f,
                            invW2, negH2, 0.0f, 1u))
                    {
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                        curInTex = dstRt.tex;
                    }
                }
                g_gpuState.bind_texture<0>(0);
                g_gpuState.bind_framebuffer(targetFbo, targetW, targetH);
                if (prevSc) g_gpuState.set_scissor<true>();
                if (prevDt) g_gpuState.set_depth_test<true>();
                if (prevDw) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
                g_gpuState.set_blend<true>();
                if (spec.hw_blend()) apply_blend(spec.blend(), whiteTex);
                else                 g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                if (effect::fuse_run_item_quad(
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
            g_gpuState.bind_texture<0>(0);
            if (s_activeBlend != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
            return drew;
#else
            (void)spec; (void)slot; (void)bitmapTex; (void)proj; (void)projRect; (void)projXform; (void)itemAlpha; (void)whiteTex;
            return false;
#endif
        }

        template <bool OpaquePass = false>
        static void begin_batch_pass(u32 width, u32 height, float invMaxZ = 0.0f) noexcept
        {
            s_activeBlend = Blend::Normal;
            s_currentInvMaxZ = invMaxZ;
            s_itemFxBatcher.opaquePass = OpaquePass;
            if constexpr (OpaquePass)
            {
                s_currentBatchProgram = Render::get_instanced_opaque_program();
                if (s_lastOpaqueResW != width || s_lastOpaqueResH != height || s_lastOpaqueInvMaxZ != invMaxZ)
                {
                    g_gpuState.use_program(s_currentBatchProgram);
                    if (s_lastOpaqueResW != width || s_lastOpaqueResH != height)
                    {
                        glUniform2f(s_locOpaqueInvRes, 2.0f / static_cast<float>(width), -2.0f / static_cast<float>(height));
                        s_lastOpaqueResW = width;
                        s_lastOpaqueResH = height;
                    }
                    if (s_lastOpaqueInvMaxZ != invMaxZ)
                    {
                        glUniform1f(s_locOpaqueInvMaxZ, invMaxZ);
                        s_lastOpaqueInvMaxZ = invMaxZ;
                    }
                }
            }
            else
            {
                s_currentBatchProgram = Render::get_instanced_program();
                if (s_lastInstancedResW != width || s_lastInstancedResH != height || s_lastInstancedInvMaxZ != invMaxZ)
                {
                    g_gpuState.use_program(s_currentBatchProgram);
                    if (s_lastInstancedResW != width || s_lastInstancedResH != height)
                    {
                        glUniform2f(s_locInstancedInvRes, 2.0f / static_cast<float>(width), -2.0f / static_cast<float>(height));
                        s_lastInstancedResW = width;
                        s_lastInstancedResH = height;
                    }
                    if (s_lastInstancedInvMaxZ != invMaxZ)
                    {
                        glUniform1f(s_locInstancedInvMaxZ, invMaxZ);
                        s_lastInstancedInvMaxZ = invMaxZ;
                    }
                }
            }
            g_gpuInstancedBatch.advance_ring();
            s_boundTexCount = 0;
            s_currentQuadZRank = 0u;
        }
        static void flush_plain_batch_only(GLuint whiteTex) noexcept
        {
            const u32 count = g_gpuInstancedBatch.count();
            if (count == 0)
            {
                s_boundTexCount = 0;
                return;
            }
            g_gpuState.use_program(s_currentBatchProgram);
            // Units 0..3: 4-tier GL_TEXTURE_2D_ARRAY (0 redundant GL calls via g_gpuState cache!)
            for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t)
            {
                g_gpuState.bind_texture_array_dynamic(t, Render::get_tex_array_handle(t));
            }
            // Units 4..7: 4 dynamic sampler2D slots (unused slots hold cached whiteTex sentinel)
            for (u32 i = 0u; i < MAX_DYN_TEX_SLOTS; ++i)
            {
                const GLuint dTex = (i < s_boundTexCount) ? s_boundTextures[i] : whiteTex;
                assert(dTex != 0u);
                g_gpuState.bind_texture_dynamic(4u + i, dTex);
            }
            g_gpuState.bind_vao(g_gpuInstancedBatch.current_vao());
            g_gpuInstancedBatch.flush();
            s_boundTexCount = 0;
        }
        static void flush_batch_pass(GLuint whiteTex) noexcept
        {
            if (s_itemFxBatcher.opaquePass)
            {
                // Phase-1 Early-Z: flush ultra-light plain opaque quads FIRST to populate Hi-Z before opaque ItemFX!
                flush_plain_batch_only(whiteTex);
                if (s_itemFxBatcher.chainCount > 0u) [[unlikely]]
                {
                    s_itemFxBatcher.flush_and_reset(whiteTex);
                }
                s_itemFxBatcher.opaquePass = false;
                return;
            }
            if (s_itemFxBatcher.chainCount > 0u) [[unlikely]]
            {
                s_itemFxBatcher.flush_and_reset(whiteTex);
            }
            flush_plain_batch_only(whiteTex);
        }
        static void push_batch_quad(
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
            if (!s_itemFxBatcher.opaquePass && s_itemFxBatcher.chainCount > 0u) [[unlikely]]
            {
                s_itemFxBatcher.flush_and_reset(whiteTex);
            }
            if (g_gpuInstancedBatch.count() >= render::MAX_INSTANCED_QUADS)
            {
                flush_plain_batch_only(whiteTex);
            }
            const u32 mode = static_cast<u32>(modeF + 0.5f);
            u32 texTier = 4u;
            u32 texSlice = 0u;
            if (mode != QUAD_MODE_COLOR && texId != 0)
            {
                const Render::TexArrayRef *ta = Render::lookup_texture_array(texId);
                if (ta != nullptr && ta->slice < 2048u)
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
                    if (s_boundTexCount > 0u && s_boundTextures[s_boundTexCount - 1u] == texId)
                    {
                        texSlice = s_boundTexCount - 1u;
                    }
                    else
                    {
                        i32 found = -1;
                        for (u32 i = 0; i < s_boundTexCount; ++i)
                        {
                            if (s_boundTextures[i] == texId)
                            {
                                found = static_cast<i32>(i);
                                break;
                            }
                        }
                        if (found == -1)
                        {
                            if (s_boundTexCount >= MAX_DYN_TEX_SLOTS)
                            {
                                flush_plain_batch_only(whiteTex);
                            }
                            found = static_cast<i32>(s_boundTexCount);
                            s_boundTextures[s_boundTexCount++] = texId;
                        }
                        texSlice = static_cast<u32>(found);
                    }
                }
            }
            if (!g_gpuInstancedBatch.push_quad(
                    x, y, w, h,
                    pivotX, pivotY, rotRad,
                    r, g, b, a,
                    texTier, texSlice, mode, bgPacked,
                    uvLeft, uvTop, uvRight, uvBottom,
                    s_currentQuadZRank)) [[unlikely]]
            {
                // Overflow fallback (> +-8190 px or UV outside [0,1]): flush compact 32B batch & emit exact Float32 quad!
                flush_plain_batch_only(whiteTex);
#if defined(__EMSCRIPTEN__)
                const bool isOpaque = s_itemFxBatcher.opaquePass;
                GLuint &f32Prog = isOpaque ? s_instancedOpaqueF32Program : s_instancedF32Program;
                GLint  &locInvRes  = isOpaque ? s_locOpaqueF32InvRes  : s_locInstancedF32InvRes;
                GLint  &locInvMaxZ = isOpaque ? s_locOpaqueF32InvMaxZ : s_locInstancedF32InvMaxZ;
                if (f32Prog == 0u) [[unlikely]]
                {
                    f32Prog = effect::link_effect_program(render::kInstancedQuadF32VS, isOpaque ? kBatchOpaqueFS : kBatchFS);
                    if (f32Prog != 0u)
                    {
                        glUseProgram(f32Prog);
                        locInvRes  = glGetUniformLocation(f32Prog, "u_invRes");
                        locInvMaxZ = glGetUniformLocation(f32Prog, "u_invMaxZ");
                        static constexpr const char *kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
                        static constexpr const char *kDynNames[4] = { "u_dynTex0", "u_dynTex1", "u_dynTex2", "u_dynTex3" };
                        for (u32 ti = 0u; ti < 4u; ++ti)
                        {
                            const GLint lArr = glGetUniformLocation(f32Prog, kArrNames[ti]);
                            if (lArr >= 0) glUniform1i(lArr, static_cast<GLint>(ti));
                            const GLint lDyn = glGetUniformLocation(f32Prog, kDynNames[ti]);
                            if (lDyn >= 0) glUniform1i(lDyn, static_cast<GLint>(4u + ti));
                        }
                        g_gpuState.currentProgram = f32Prog;
                    }
                }
                if (f32Prog != 0u)
                {
                    g_gpuState.use_program(f32Prog);
                    const u32 vpW = g_gpuState.currentViewportW > 0u ? g_gpuState.currentViewportW : 1920u;
                    const u32 vpH = g_gpuState.currentViewportH > 0u ? g_gpuState.currentViewportH : 1080u;
                    if (locInvRes >= 0)  glUniform2f(locInvRes, 2.0f / static_cast<float>(vpW), -2.0f / static_cast<float>(vpH));
                    if (locInvMaxZ >= 0) glUniform1f(locInvMaxZ, s_currentInvMaxZ);
                    for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t)
                    {
                        g_gpuState.bind_texture_array_dynamic(t, Render::get_tex_array_handle(t));
                    }
                    const GLuint dTex = (texTier == 4u && mode != QUAD_MODE_COLOR && texId != 0u) ? texId : whiteTex;
                    for (u32 di = 0u; di < MAX_DYN_TEX_SLOTS; ++di)
                    {
                        g_gpuState.bind_texture_dynamic(4u + di, (di == 0u) ? dTex : whiteTex);
                    }
                    render::QuadInstanceF32 qf{};
                    qf.rect[0] = x; qf.rect[1] = y; qf.rect[2] = w; qf.rect[3] = h;
                    qf.uv[0] = uvLeft; qf.uv[1] = uvTop; qf.uv[2] = uvRight; qf.uv[3] = uvBottom;
                    qf.style[0] = rotRad; qf.style[1] = pivotX; qf.style[2] = pivotY;
                    qf.packedMeta = render::QuadInstance::pack_meta(mode, texTier, (texTier == 4u) ? 0u : texSlice, s_currentQuadZRank);
                    qf.color[0] = r; qf.color[1] = g; qf.color[2] = b; qf.color[3] = a;
                    g_gpuInstancedBatch.draw_single_f32_fallback(qf);
                    g_gpuState.currentVao = 0u;
                    s_boundTexCount = 0u;
                }
#endif
            }
        }
        // Zero-shuffle SIMD128 hot path straight from aligned SoA Vec4f planes (r4, xf, c4) with unit Y-flip UV (0,1,1,0)!
        static inline void push_batch_quad_unit_flip_v4(
            const Vec4f& r4, const Vec4f& xf, const Vec4f& c4,
            GLuint texId, u32 mode, GLuint whiteTex) noexcept
        {
            if (!s_itemFxBatcher.opaquePass && s_itemFxBatcher.chainCount > 0u) [[unlikely]]
            {
                s_itemFxBatcher.flush_and_reset(whiteTex);
            }
            if (g_gpuInstancedBatch.count() >= render::MAX_INSTANCED_QUADS) [[unlikely]]
            {
                flush_plain_batch_only(whiteTex);
            }
            u32 texTier = 4u;
            u32 texSlice = 0u;
            if (mode != QUAD_MODE_COLOR && texId != 0u)
            {
                const Render::TexArrayRef *ta = Render::lookup_texture_array(texId);
                if (ta != nullptr && ta->slice < 2048u) [[likely]]
                {
                    if (ta->uvScaleX < 0.9999f || ta->uvScaleY < 0.9999f) [[unlikely]]
                    {
                        push_batch_quad(
                            r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, xf.z,
                            c4.x, c4.y, c4.z, c4.w,
                            texId, static_cast<float>(mode), 0u,
                            0.0f, 1.0f, 1.0f, 0.0f, whiteTex);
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
                        0.0f, 1.0f, 1.0f, 0.0f, whiteTex);
                    return;
                }
            }
            const float ox = active_origin_x();
            const float oy = active_origin_y();
            const Vec4f adjR4{ r4.x - ox, r4.y - oy, r4.z, r4.w };
            const Vec4f adjXf{ xf.x - ox, xf.y - oy, xf.z, xf.w };
            if (!g_gpuInstancedBatch.push_quad_unit_flip_v4(
                    adjR4, adjXf, c4, texTier, texSlice, mode, s_currentQuadZRank)) [[unlikely]]
            {
                push_batch_quad(
                    r4.x, r4.y, r4.z, r4.w, xf.x, xf.y, xf.z,
                    c4.x, c4.y, c4.z, c4.w,
                    texId, static_cast<float>(mode), 0u,
                    0.0f, 1.0f, 1.0f, 0.0f, whiteTex);
            }
        }
        static inline void emit_text_glyphs(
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
            const float supShift = run.supShift;
            const float ascender = run.ascender;
            const float baselineOffset = run.resolvedBaselineOffset;
            const float rotRad = qp.xform4[idx].z;
            const Vec4f c4 = qp.color4[idx];
            const QuadMeta m = qp.meta[idx];
            const float r = c4.x;
            const float g = c4.y;
            const float b = c4.z;
            const float a = c4.w;

            const auto* curPos = timeline_position_get_instance();
            const bool skipSharpBg = (m.slot != ROOT_SLOT_SENTINEL) && curPos && curPos->has_surface(m.slot);
            const u32 bgPacked = (m.textBgFlag && !skipSharpBg) ? curPos->text_bg_rgba(m.slot) : 0u;
            const bool hasBg = (bgPacked >> 24) != 0u;
            if (hasBg && boxW > 0.05f && boxH > 0.05f)
            {
                const ColorRGBA bgCol = ColorRGBA::from_packed(bgPacked);
                push_batch_quad(
                    boxX, boxY, boxW, boxH,
                    effPivotX, effPivotY, rotRad,
                    bgCol.r, bgCol.g, bgCol.b, bgCol.a,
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
                const float gx = alignBaseX + q.relX;
                const float gy = baseTopY + q.relY;
                const float gw = q.gw;
                const float gh = q.gh;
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
                    const float baseY = topMargin + static_cast<float>(l) * run.lineHeight + baselineOffset + supShift;
                    if (drawUnder)
                    {
                        push_batch_quad(
                            decoMinX[l], baseY + underOff, lineW, thick,
                            effPivotX, effPivotY, rotRad,
                            r, g, b, decoAlpha[l],
                            0, static_cast<float>(QUAD_MODE_COLOR), bgPacked,
                            0.0f, 0.0f, 1.0f, 1.0f,
                            whiteTex);
                    }
                    if (drawStrike)
                    {
                        push_batch_quad(
                            decoMinX[l], baseY + strikeOff, lineW, thick,
                            effPivotX, effPivotY, rotRad,
                            r, g, b, decoAlpha[l],
                            0, static_cast<float>(QUAD_MODE_COLOR), bgPacked,
                            0.0f, 0.0f, 1.0f, 1.0f,
                            whiteTex);
                    }
                }
            }
        }

        static GLuint apply_span_fx_chain(
            u16 fxHead, u16 ownerSlot,
            GLuint inTex, u32 rtIdxA, u32 &rtIdxB,
            u32 rtW, u32 rtH, float bass, u32 &outHaloPx
        ) noexcept;

        // Autonomous Text-Span Flow Emitter (SpanMeta 64B + Continuous FLOW_WEIGHT + 3-Tier Per-Span GPU FX):
        static inline void emit_text_flow(
            const QuadPlanes &qp,
            u32 idx,
            GLuint glyphAtlasTex,
            GLuint whiteTex) noexcept
        {
            const QuadMeta m = qp.meta[idx];
            const u8 cmdFlags = qp.flags[idx];
            const Vec4f r4 = qp.rect4[idx];
            const Vec4f xf = qp.xform4[idx];
            const Vec4f c4 = qp.color4[idx];
            auto &fa = txt::FlowArena::instance();
            const auto *fs = fa.get_slot(m.slot);
            if (!fs || fs->resolvedLineCount == 0u || fs->spanCount == 0u)
                return;

            Position<> &pos = *timeline_position_get_instance();
            const TextBlock &parentTb = pos.slot_block(m.slot);
            const CtrlNode &ctrlNode  = pos.ctrl(m.slot);
            const bool hasChildHook   = cn::has_hook(ctrlNode, HK_CHILD);
            const bool hasGlyphHook   = cn::has_hook(ctrlNode, HK_GLYPH);

            float curBass = s_currentFrameBass;
            if (curBass == 0.0f)
            {
                if (AudioMap *am = get_active_music_script(); am && am->totalSamples > 0u)
                {
                    curBass = am->sample_level(s_currentFrameNowMs >= 0.0 ? s_currentFrameNowMs : 0.0);
                }
            }

            // Evaluate 4-Wide SIMD128 unit buckets into GlyphDyn[] when Units exist (0ns if none!)
            if ((cmdFlags & QCMD_HAS_UNITS) != 0u || fs->hasSpanUnits != 0u) [[unlikely]]
            {
                const TimelineItem &it = pos.item(m.slot);
                fa.eval_units_to_glyph_dyn(
                    m.slot, s_currentFrameNowMs,
                    static_cast<double>(it.startMs),
                    static_cast<double>(max<TimePoint>(0, it.endMs - it.startMs)),
                    curBass, r4.x, r4.y, r4.z, r4.w
                );
            }

            const Spec *slotSpec = ((cmdFlags & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u)
                ? Specs::get().at(m.slot) : nullptr;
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

            float boxW = boundsW;
            float boxH = boundsH;
            float boxX = boundsX;
            float boxY = boundsY;
            float topMargin = boundsY;
            if (!hasExplicitW)
            {
                const float newBoxW = (fs->resolvedBoxW > 0.0f) ? fs->resolvedBoxW : boundsW;
                const float originX = boundsX + anchorX * boundsW;
                boxX = originX - anchorX * newBoxW;
                boxW = newBoxW;
            }
            if (!hasExplicitH)
            {
                const float newBoxH = (fs->resolvedBoxH > 0.0f) ? fs->resolvedBoxH : boundsH;
                const float originY = boundsY + anchorY * boundsH;
                boxY = originY - anchorY * newBoxH;
                boxH = newBoxH;
                topMargin = boxY;
            }
            else
            {
                const float totalLinesH = (fs->resolvedBoxH > 0.0f) ? fs->resolvedBoxH
                                                                    : (static_cast<float>(fs->resolvedLineCount) * fs->lineHeightPx);
                topMargin = boundsY + (boundsH - totalLinesH) * 0.5f;
            }

            const float effPivotX = boxX + boxW * 0.5f;
            const float effPivotY = boxY + boxH * 0.5f;
            const float rotRad = xf.z;
            const u32 bgPacked = m.textBgFlag ? pos.text_bg_rgba(m.slot) : 0u;
            const bool hasParentBg = (bgPacked >> 24) != 0u;

            if (hasParentBg && boxW > 0.05f && boxH > 0.05f)
            {
                const ColorRGBA bgCol = ColorRGBA::from_packed(bgPacked);
                push_batch_quad(
                    boxX, boxY, boxW, boxH,
                    effPivotX, effPivotY, rotRad,
                    bgCol.r, bgCol.g, bgCol.b, bgCol.a,
                    0, static_cast<float>(QUAD_MODE_COLOR), 0u,
                    0.0f, 0.0f, 1.0f, 1.0f,
                    whiteTex);
            }

            const float parentA = c4.w;
            if (parentA <= OPACITY_EPSILON)
                return;
            const float invParentA = 1.0f / parentA;
            const float parentR = c4.x * invParentA;
            const float parentG = c4.y * invParentA;
            const float parentB = c4.z * invParentA;

            const u64 paintActiveBB = fa.compute_paint_mask(m.slot, s_currentFrameNowMs) & fs->lastActiveBB;
            const txt::FlowGlyph *const glyphs = fa.glyphs_data();
            constexpr float invAtlas = 1.0f / static_cast<float>(NATIVE_GLYPH_ATLAS_SIZE);

            u64 rem = paintActiveBB;
            while (rem)
            {
                const u32 c = static_cast<u32>(__builtin_ctzll(rem));
                rem &= rem - 1ULL;
                const u32 globalSpanIdx = fs->spanBegin + c;
                const txt::SpanMeta *sp = fa.get_span(globalSpanIdx);
                if (!sp || sp->glyphCount == 0u) continue;

                txt::SpanEval ev{};
                fa.eval_span_state(m.slot, c, s_currentFrameNowMs, parentTb, curBass, ev);
                if (hasChildHook) [[unlikely]]
                {
                    TextBlock evBlk;
                    fa.eval_span_block(globalSpanIdx, fs->parentStartMs, s_currentFrameNowMs, parentTb, evBlk);
                    const u32 baseCol = evBlk.get_value<u32, text_reg::COLOR>();
                    pos.fire_hook(m.slot, HK_CHILD, s_currentFrameNowMs, &evBlk, c);
                    ev.tx      = evBlk.reg[text_reg::X0];
                    ev.ty      = evBlk.reg[text_reg::Y0];
                    ev.sx      = (evBlk.reg[text_reg::SCALE_X] > 0.001f) ? evBlk.reg[text_reg::SCALE_X] : 1.0f;
                    ev.sy      = (evBlk.reg[text_reg::Y1] > 0.001f) ? evBlk.reg[text_reg::Y1] : ev.sx;
                    ev.rotRad  = evBlk.reg[text_reg::ROTATE_DEG] * DEG_TO_RAD_F32;
                    ev.opacity = clamp(evBlk.reg[text_reg::OPACITY], 0.0f, 1.0f);
                    const u32 hookCol = evBlk.get_value<u32, text_reg::COLOR>();
                    if (hookCol != baseCol) { ev.color = hookCol; ev.hasColor = 1u; }
                }

                float cr = parentR, cg = parentG, cb = parentB;
                float ca = parentA * ev.opacity;
                if (ev.hasColor != 0u)
                {
                    const ColorRGBA cc = ColorRGBA::from_packed(ev.color);
                    cr = cc.r; cg = cc.g; cb = cc.b;
                    ca = cc.a * parentA * ev.opacity;
                }
                if (ca <= OPACITY_EPSILON) continue;

                const float tx = ev.tx * safeSx;
                const float ty = ev.ty * safeSx;
                const float scX = (ev.sx > 0.001f) ? ev.sx : 1.0f;
                const float scY = (ev.sy > 0.001f) ? ev.sy : 1.0f;
                const float spanRot = rotRad + ev.rotRad;
                const Blend spanBlend = (ev.blendMode != 0u)
                    ? static_cast<Blend>(min<u8>(ev.blendMode, static_cast<u8>(Blend::Nb) - 1u))
                    : slotBlend;

                const u8 chDeco = ev.deco;
                const bool hasSpanBg = (ev.hasBg != 0u) && ((ev.bgColor >> 24) != 0u);
                const bool hasSpanFx = (sp->flags & txt::SF_HAS_FX) != 0u;
                const bool needSpanBounds = hasSpanFx || hasSpanBg || (scX != 1.0f) || (scY != 1.0f) || (ev.rotRad != 0.0f) ||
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
                        const float gx0 = boxX + g.x + g.bx + tx;
                        const float gy0 = topMargin + g.y + g.by + ty;
                        cMinX = std::fmin(cMinX, gx0);
                        cMaxX = std::fmax(cMaxX, gx0 + static_cast<float>(g.gw));
                        cMinY = std::fmin(cMinY, gy0);
                        cMaxY = std::fmax(cMaxY, gy0 + static_cast<float>(g.gh));
                    }
                }
                const float ccx = (cMaxX > cMinX) ? ((cMinX + cMaxX) * 0.5f) : effPivotX;
                const float ccy = (cMaxY > cMinY) ? ((cMinY + cMaxY) * 0.5f) : effPivotY;
                const float usePivotX = (ev.rotRad != 0.0f && rotRad == 0.0f) ? ccx : effPivotX;
                const float usePivotY = (ev.rotRad != 0.0f && rotRad == 0.0f) ? ccy : effPivotY;

                auto emit_span_primitives = [&](Blend baseBlend, bool isolatedPass) noexcept {
                    if (hasSpanBg && cMaxX > cMinX && cMaxY > cMinY)
                    {
                        const ColorRGBA cBg = ColorRGBA::from_packed(ev.bgColor);
                        const float pad = 4.0f * safeSx;
                        if (baseBlend != s_activeBlend) [[unlikely]] apply_blend(baseBlend, whiteTex);
                        push_batch_quad(
                            cMinX - pad, cMinY - pad,
                            (cMaxX - cMinX) + pad * 2.0f, (cMaxY - cMinY) + pad * 2.0f,
                            usePivotX, usePivotY, spanRot,
                            cBg.r, cBg.g, cBg.b, cBg.a * parentA * ev.opacity,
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
                        float gx = boxX + g.x + g.bx + tx;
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
                                pos.fire_hook(m.slot, HK_GLYPH, s_currentFrameNowMs, &gd, g.charIdx);
                            }
                            if (gd.alpha <= OPACITY_EPSILON) continue;
                            ga *= gd.alpha;
                            if ((gd.flags & txt::GD_COLOR) != 0u || gd.color != 0u)
                            {
                                const ColorRGBA gc = ColorRGBA::from_packed(gd.color);
                                gr = gc.r; gg = gc.g; gb = gc.b; ga *= gc.a;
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
                        if (glyphBlend != s_activeBlend) [[unlikely]]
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
                //   Tier 2: Tight-Bounds Scoped RT from s_groupRtPool + effect::fuse_run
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
                    const GLuint prevFbo        = g_gpuState.currentFbo;
                    const u32    prevW          = g_gpuState.currentViewportW;
                    const u32    prevH          = g_gpuState.currentViewportH;
                    const Blend  prevBlend      = s_activeBlend;
                    const bool   prevOpaque     = s_itemFxBatcher.opaquePass;
                    const float  prevInvMaxZ    = s_currentInvMaxZ;
                    const bool   prevDepthTest  = g_gpuState.depthTestEnabled;
                    const bool   prevDepthWrite = g_gpuState.depthWriteEnabled;
                    const bool   prevScissor    = g_gpuState.scissorEnabled;

                    const u32 rtIdxA = acquire_group_rt(rtW, rtH);
                    u32 rtIdxB = INVALID_U32;
                    const GLuint fboA = s_groupRtPool[rtIdxA].fbo;
                    const GLuint texA = s_groupRtPool[rtIdxA].tex;

                    RenderSurfaceFrame spanFrame{};
                    spanFrame.fbo[0]   = fboA;
                    spanFrame.tex[0]   = texA;
                    spanFrame.rtIdx[0] = rtIdxA;
                    spanFrame.width    = rtW;
                    spanFrame.height   = rtH;
                    spanFrame.originX  = rtOriginX;
                    spanFrame.originY  = rtOriginY;
                    s_targetStack.push(spanFrame);

                    g_gpuState.bind_framebuffer(fboA, rtW, rtH);
                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    g_gpuState.set_blend<true>();
                    apply_blend(Blend::Normal, whiteTex);
                    begin_batch_pass<false>(rtW, rtH, 0.0f);
                    emit_span_primitives(Blend::Normal, true);
                    flush_batch_pass(whiteTex);
                    (void)s_targetStack.pop();

                    u32 haloUsed = 0u;
                    const GLuint outTex = apply_span_fx_chain(
                        sp->fxHead, m.slot, texA, rtIdxA, rtIdxB, rtW, rtH, curBass, haloUsed);

                    // Restore parent target & composite filtered Span RT back at exact baseline (flush BEFORE RT release!)
                    g_gpuState.bind_framebuffer(prevFbo, prevW, prevH);
                    if (prevScissor)    g_gpuState.set_scissor<true>();
                    if (prevDepthTest)  g_gpuState.set_depth_test<true>();
                    if (prevDepthWrite) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
                    g_gpuState.set_blend<true>();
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
                    if (prevBlend != s_activeBlend) apply_blend(prevBlend, whiteTex);
                    if (prevOpaque) begin_batch_pass<true>(prevW, prevH, prevInvMaxZ);
                    else            begin_batch_pass<false>(prevW, prevH, prevInvMaxZ);
                    continue;
                }
#endif
                emit_span_primitives(spanBlend, false);
            }

            if (fs->hasEllipsis && paintActiveBB != 0ULL && fs->dotW > 0u && fs->dotH > 0u)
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
                        parentR, parentG, parentB, parentA,
                        glyphAtlasTex, static_cast<float>(QUAD_MODE_TEXT), 0u,
                        du0, dv0, du1, dv1,
                        whiteTex);
                }
            }
            if (s_activeBlend != Blend::Normal) [[unlikely]]
            {
                apply_blend(Blend::Normal, whiteTex);
            }
        }

        // ====================================================================
        // CSS SURFACE SDF RENDERER & OBJECT-FIT RESOLVER (Phase 3C)
        // ====================================================================
        static inline void resolve_object_fit(
            float bw, float bh, u32 texId, const Surface& sf,
            Vec4f& outFitBox, Vec4f& outUv) noexcept
        {
            outFitBox = Vec4f{0.0f, 0.0f, 1.0f, 1.0f};
            outUv     = Vec4f{0.0f, 1.0f, 1.0f, 0.0f};
            if (bw <= 0.0f || bh <= 0.0f) return;

            const u8 rawOrd = sf.get_value<u8, surf::bit::FIT_LO, 3>();
            if (rawOrd == static_cast<u8>(surf::Fit::Fill)) return;

            const Render::TexArrayRef* ta = (texId != 0u) ? Render::lookup_texture_array(texId) : nullptr;
            if (!ta) return;
            const float tierDim = static_cast<float>(Render::kTexArrayTierDim[ta->tier]);
            const float natW = max(1.0f, ta->uvScaleX * tierDim);
            const float natH = max(1.0f, ta->uvScaleY * tierDim);
            const float posX = clamp(sf.reg[surf::reg::OBJ_POS_X], 0.0f, 1.0f);
            const float posY = clamp(sf.reg[surf::reg::OBJ_POS_Y], 0.0f, 1.0f);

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
                    uv = Vec4f{ -dx / dw, 1.0f - (-dy / dh), (w - dx) / dw, 1.0f - ((h - dy) / dh) };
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
                    uv  = Vec4f{ (vx0 - dx) / nw, 1.0f - (vy0 - dy) / nh, (vx1 - dx) / nw, 1.0f - (vy1 - dy) / nh };
                }
            }};
            if (effOrd < 4u) kFitLut[effOrd](bw, bh, natW, natH, posX, posY, outFitBox, outUv);
        }

#if defined(STOCKCUT_HAS_GLES3)
        static GLuint s_cssSurfaceProgram  = 0u;
        static GLint  s_locCssInvRes       = -1;
        static GLint  s_locCssBox          = -1;
        static GLint  s_locCssPivotRotZ    = -1;
        static GLint  s_locCssPad          = -1;
        static GLint  s_locCssRadii        = -1;
        static GLint  s_locCssFillCol      = -1;
        static GLint  s_locCssBorderCol    = -1;
        static GLint  s_locCssShadCol      = -1;
        static GLint  s_locCssShadGeom     = -1;
        static GLint  s_locCssEdgeParams   = -1;
        static GLint  s_locCssClipGeom     = -1;
        static GLint  s_locCssClipExtra    = -1;
        static GLint  s_locCssFitUv        = -1;
        static GLint  s_locCssFitBox     = -1;
        static GLint  s_locCssUvClamp    = -1;
        static GLint  s_locCssTexMeta    = -1;
        static GLint  s_locCssMaskCount  = -1;
        static GLint  s_locCssMaskDesc0  = -1;
        static GLint  s_locCssMaskBox    = -1;
        static GLint  s_locCssMaskGeom   = -1;
        static GLint  s_locCssMaskStops  = -1;
        static GLint  s_locCssMaskTexMeta = -1;

        static const char *kCssSurfaceSdfVS = R"(#version 300 es
precision highp float;
uniform vec2 u_invRes;
uniform vec4 u_box;       // (boxX, boxY, boxW, boxH) origin-subtracted
uniform vec4 u_pivotRotZ; // (pivotX, pivotY, rotRad, ndcZ)
uniform vec4 u_pad;       // (padL, padT, padR, padB) in px
uniform vec4 u_fitBox;    // (fx0, fy0, fx1, fy1) normalized [0..1]
uniform vec4 u_fitUv;     // (u0, v0, u1, v1) scaled & clamped
out vec2 v_localPos;
out vec2 v_boxUv;
out vec2 v_texUv;
void main() {
    vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec2 lp = mix(-u_pad.xy, u_box.zw + u_pad.zw, corner);
    v_localPos = lp;
    vec2 bn = lp / max(u_box.zw, vec2(0.0001));
    v_boxUv = bn;
    vec2 fitSize = max(u_fitBox.zw - u_fitBox.xy, vec2(0.0001));
    v_texUv = mix(u_fitUv.xy, u_fitUv.zw, (bn - u_fitBox.xy) / fitSize);
    vec2 rel = u_box.xy + lp - u_pivotRotZ.xy;
    float c = cos(u_pivotRotZ.z);
    float s = sin(u_pivotRotZ.z);
    vec2 wp = vec2(rel.x * c - rel.y * s, rel.x * s + rel.y * c) + u_pivotRotZ.xy;
    gl_Position = vec4(wp * u_invRes + vec2(-1.0, 1.0), u_pivotRotZ.w, 1.0);
}
)";

        static const char *kCssSurfaceSdfFS = R"(#version 300 es
precision highp float;
in vec2 v_localPos;
in vec2 v_boxUv;
in vec2 v_texUv;
uniform vec4 u_box;
uniform vec4 u_radii;      // (TR, BR, TL, BL) pre-normalized px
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
out mediump vec4 outColor;

mediump vec4 sampleSurfaceTex(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return texture(u_texArr0, tc);
        if (tier == 1) return texture(u_texArr1, tc);
        if (tier == 2) return texture(u_texArr2, tc);
        return texture(u_texArr3, tc);
    }
    return texture(u_dynTex0, uv);
}

mediump vec4 sampleMaskDynTex(int tier, int slice, vec2 uv) {
    if (tier < 4) {
        vec3 tc = vec3(uv, float(slice));
        if (tier == 0) return texture(u_texArr0, tc);
        if (tier == 1) return texture(u_texArr1, tc);
        if (tier == 2) return texture(u_texArr2, tc);
        return texture(u_texArr3, tc);
    }
    return texture(u_maskDynTex, uv);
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
    vec2 halfB = 0.5 * u_box.zw;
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
            float w = u_box.z, h = u_box.w;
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
            vec2 ctr = u_clipGeom.xy * u_box.zw;
            float rad = (u_clipGeom.z >= 0.0) ? u_clipGeom.z : (0.5 * min(u_box.z, u_box.w));
            dClip = length(v_localPos - ctr) - rad;
        } else if (clipKind == 2) {
            vec2 rad = vec2(
                (u_clipGeom.x >= 0.0) ? u_clipGeom.x : 0.5 * u_box.z,
                (u_clipGeom.y >= 0.0) ? u_clipGeom.y : 0.5 * u_box.w);
            vec2 ctr = u_clipGeom.zw * u_box.zw;
            vec2 ep = (v_localPos - ctr) / max(rad, vec2(1e-4));
            float k0 = length(ep);
            float k1 = length(ep / max(rad, vec2(1e-4)));
            dClip = (k1 > 1e-5) ? (k0 * (k0 - 1.0) / k1) : -min(rad.x, rad.y);
        } else {
            vec2 iMin = vec2(u_clipGeom.w, u_clipGeom.x);
            vec2 iMax = u_box.zw - vec2(u_clipGeom.y, u_clipGeom.z);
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
    outColor = total;
}
)";

        static inline bool ensure_css_surface_program() noexcept {
            if (s_cssSurfaceProgram != 0u) [[likely]] return true;
            s_cssSurfaceProgram = effect::link_effect_program(kCssSurfaceSdfVS, kCssSurfaceSdfFS);
            if (!s_cssSurfaceProgram) return false;
            g_gpuState.use_program(s_cssSurfaceProgram);
            s_locCssInvRes     = glGetUniformLocation(s_cssSurfaceProgram, "u_invRes");
            s_locCssBox        = glGetUniformLocation(s_cssSurfaceProgram, "u_box");
            s_locCssPivotRotZ  = glGetUniformLocation(s_cssSurfaceProgram, "u_pivotRotZ");
            s_locCssPad        = glGetUniformLocation(s_cssSurfaceProgram, "u_pad");
            s_locCssRadii      = glGetUniformLocation(s_cssSurfaceProgram, "u_radii");
            s_locCssFillCol    = glGetUniformLocation(s_cssSurfaceProgram, "u_fillCol");
            s_locCssBorderCol  = glGetUniformLocation(s_cssSurfaceProgram, "u_borderCol");
            s_locCssShadCol    = glGetUniformLocation(s_cssSurfaceProgram, "u_shadCol");
            s_locCssShadGeom   = glGetUniformLocation(s_cssSurfaceProgram, "u_shadGeom");
            s_locCssEdgeParams = glGetUniformLocation(s_cssSurfaceProgram, "u_edgeParams");
            s_locCssClipGeom   = glGetUniformLocation(s_cssSurfaceProgram, "u_clipGeom");
            s_locCssClipExtra  = glGetUniformLocation(s_cssSurfaceProgram, "u_clipExtra");
            s_locCssFitUv      = glGetUniformLocation(s_cssSurfaceProgram, "u_fitUv");
            s_locCssFitBox     = glGetUniformLocation(s_cssSurfaceProgram, "u_fitBox");
            s_locCssUvClamp    = glGetUniformLocation(s_cssSurfaceProgram, "u_uvClamp");
            s_locCssTexMeta    = glGetUniformLocation(s_cssSurfaceProgram, "u_texMeta");
            s_locCssMaskCount  = glGetUniformLocation(s_cssSurfaceProgram, "u_maskCount");
            s_locCssMaskDesc0  = glGetUniformLocation(s_cssSurfaceProgram, "u_maskDesc0");
            s_locCssMaskBox    = glGetUniformLocation(s_cssSurfaceProgram, "u_maskBox");
            s_locCssMaskGeom   = glGetUniformLocation(s_cssSurfaceProgram, "u_maskGeom");
            s_locCssMaskStops  = glGetUniformLocation(s_cssSurfaceProgram, "u_maskStops");
            s_locCssMaskTexMeta = glGetUniformLocation(s_cssSurfaceProgram, "u_maskTexMeta");
            static constexpr const char *kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
            for (u32 ti = 0u; ti < 4u; ++ti) {
                const GLint l = glGetUniformLocation(s_cssSurfaceProgram, kArrNames[ti]);
                if (l >= 0) glUniform1i(l, static_cast<GLint>(ti));
            }
            const GLint lDyn = glGetUniformLocation(s_cssSurfaceProgram, "u_dynTex0");
            if (lDyn >= 0) glUniform1i(lDyn, 4);
            const GLint lMaskDyn = glGetUniformLocation(s_cssSurfaceProgram, "u_maskDynTex");
            if (lMaskDyn >= 0) glUniform1i(lMaskDyn, 5);
            return true;
        }
#endif

        static inline void compute_surface_shadow_pad(
            const Surface& sf, float& outL, float& outT, float& outR, float& outB) noexcept
        {
            outL = outT = outR = outB = 0.0f;
            if (!sf.get_value<bool, surf::bit::HAS_SHADOW, 1>() ||
                sf.get_value<bool, surf::bit::SHADOW_IN, 1>()) return;
            const u32 sc = sf.get_value<u32, surf::reg::SHADOW_COLOR>();
            if ((sc >> 24) == 0u) return;
            const float ox = sf.reg[surf::reg::SHADOW_OFF_X];
            const float oy = sf.reg[surf::reg::SHADOW_OFF_Y];
            const float bl = max(0.0f, sf.reg[surf::reg::SHADOW_BLUR]);
            const float sp = sf.reg[surf::reg::SHADOW_SPREAD];
            const float ext = max(0.0f, sp + bl * 1.6f + 2.0f);
            outL = max(0.0f, ext - ox);
            outR = max(0.0f, ext + ox);
            outT = max(0.0f, ext - oy);
            outB = max(0.0f, ext + oy);
        }

        static inline void draw_css_surface_quad(
            const Surface& sf,
            float bx, float by, float bw, float bh,
            float pivotX, float pivotY, float rotRad,
            float originX, float originY,
            float fillR, float fillG, float fillB, float fillA,
            float itemOpacity,
            u32 texId, u32 renderMode, u32 zRank, float invMaxZ,
            GLuint whiteTex,
            const surf::Slab* maskSlab = nullptr) noexcept
        {
#if defined(STOCKCUT_HAS_GLES3)
            if (!ensure_css_surface_program() || bw <= 0.0f || bh <= 0.0f) return;
            const u32 vpW = g_gpuState.currentViewportW > 0u ? g_gpuState.currentViewportW : 1920u;
            const u32 vpH = g_gpuState.currentViewportH > 0u ? g_gpuState.currentViewportH : 1080u;

            // CSS Backgrounds & Borders Level 3 proportional corner radius clamp
            float rTL = max(0.0f, sf.reg[surf::reg::RADIUS_TL]);
            float rTR = max(0.0f, sf.reg[surf::reg::RADIUS_TR]);
            float rBR = max(0.0f, sf.reg[surf::reg::RADIUS_BR]);
            float rBL = max(0.0f, sf.reg[surf::reg::RADIUS_BL]);
            float fScale = 1.0f;
            if (rTL + rTR > bw) fScale = min(fScale, bw / (rTL + rTR));
            if (rBL + rBR > bw) fScale = min(fScale, bw / (rBL + rBR));
            if (rTL + rBL > bh) fScale = min(fScale, bh / (rTL + rBL));
            if (rTR + rBR > bh) fScale = min(fScale, bh / (rTR + rBR));
            rTL *= fScale; rTR *= fScale; rBR *= fScale; rBL *= fScale;

            float padL = 0.0f, padT = 0.0f, padR = 0.0f, padB = 0.0f;
            compute_surface_shadow_pad(sf, padL, padT, padR, padB);
            padL = max(padL, 1.5f); padT = max(padT, 1.5f);
            padR = max(padR, 1.5f); padB = max(padB, 1.5f);

            const bool hasTex = (renderMode == QUAD_MODE_TEXTURE) && (texId != 0u);
            Vec4f fitBox{0.0f, 0.0f, 1.0f, 1.0f};
            Vec4f fitUv{0.0f, 1.0f, 1.0f, 0.0f};
            u32 texTier = 4u, texSlice = 0u;
            float minU = 0.0f, minV = 0.0f, maxU = 1.0f, maxV = 1.0f;
            if (hasTex) {
                resolve_object_fit(bw, bh, texId, sf, fitBox, fitUv);
                const Render::TexArrayRef* ta = Render::lookup_texture_array(texId);
                if (ta != nullptr && ta->slice < 2048u) {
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

            const ColorRGBA bc = ColorRGBA::from_packed(sf.get_value<u32, surf::reg::BORDER_COLOR>()).premultiply_alpha(itemOpacity);
            const ColorRGBA sc = ColorRGBA::from_packed(sf.get_value<u32, surf::reg::SHADOW_COLOR>()).premultiply_alpha(itemOpacity);
            const float bwPx = sf.get_value<bool, surf::bit::HAS_BORDER, 1>() ? max(0.0f, sf.reg[surf::reg::BORDER_WIDTH]) : 0.0f;
            const u8 bStyle  = sf.get_value<u8, surf::bit::STROKE_LO, 2>();
            const bool isInset = sf.get_value<bool, surf::bit::SHADOW_IN, 1>();
            const u8 clipK = sf.get_value<bool, surf::bit::HAS_CLIP, 1>() ? sf.get_value<u8, surf::bit::CLIP_LO, 2>() : 0u;
            const float ndcZ = (invMaxZ > 0.0f) ? (0.995f - static_cast<float>(zRank + 1u) * invMaxZ) : 0.0f;

            g_gpuState.use_program(s_cssSurfaceProgram);
            for (u32 t = 0u; t < Render::kTexArrayTierCount; ++t) {
                g_gpuState.bind_texture_array_dynamic(t, Render::get_tex_array_handle(t));
            }
            g_gpuState.bind_texture_dynamic(4u, (hasTex && texTier == 4u) ? static_cast<GLuint>(texId) : whiteTex);
            g_gpuState.bind_vao(Render::get_quad_vao());

            glUniform2f(s_locCssInvRes, 2.0f / static_cast<float>(vpW), -2.0f / static_cast<float>(vpH));
            glUniform4f(s_locCssBox, bx - originX, by - originY, bw, bh);
            glUniform4f(s_locCssPivotRotZ, pivotX - originX, pivotY - originY, rotRad, ndcZ);
            glUniform4f(s_locCssPad, padL, padT, padR, padB);
            glUniform4f(s_locCssRadii, rTR, rBR, rTL, rBL);
            glUniform4f(s_locCssFillCol, fillR, fillG, fillB, fillA);
            glUniform4f(s_locCssBorderCol, bc.r, bc.g, bc.b, bc.a);
            glUniform4f(s_locCssShadCol, sc.r, sc.g, sc.b, sc.a);
            glUniform4f(s_locCssShadGeom,
                        sf.reg[surf::reg::SHADOW_OFF_X], sf.reg[surf::reg::SHADOW_OFF_Y],
                        max(0.0f, sf.reg[surf::reg::SHADOW_BLUR]), sf.reg[surf::reg::SHADOW_SPREAD]);
            glUniform4f(s_locCssEdgeParams, bwPx, static_cast<float>(bStyle), isInset ? 1.0f : 0.0f, static_cast<float>(clipK));
            glUniform4f(s_locCssClipGeom, sf.reg[surf::reg::CLIP_P0], sf.reg[surf::reg::CLIP_P1],
                        sf.reg[surf::reg::CLIP_P2], sf.reg[surf::reg::CLIP_P3]);
            glUniform4f(s_locCssClipExtra, sf.reg[surf::reg::CLIP_P4], 0.0f, 0.0f, 0.0f);
            glUniform4f(s_locCssFitUv, fitUv.x, fitUv.y, fitUv.z, fitUv.w);
            glUniform4f(s_locCssFitBox, fitBox.x, fitBox.y, fitBox.z, fitBox.w);
            glUniform4f(s_locCssUvClamp, minU, minV, maxU, maxV);
            glUniform3i(s_locCssTexMeta, hasTex ? 1 : 0, static_cast<GLint>(texTier), static_cast<GLint>(texSlice));
            const u32 mHandle = sf.get_value<bool, surf::bit::HAS_MASK, 1>() ? sf.get_value<u32, surf::reg::MASK_HANDLE>() : 0u;
            u32 rawLCnt = 0u;
            const surf::Layer* mLayers = (mHandle != 0u && maskSlab) ? maskSlab->layers_for(mHandle, rawLCnt) : nullptr;
            if (mLayers && rawLCnt > 0u && s_locCssMaskCount >= 0) [[unlikely]] {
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
                        layerTexId = Render::get_resource_texture(ml.resourceId);
                        if (layerTexId != 0u) {
                            taM = Render::lookup_texture_array(layerTexId);
                            if (taM) {
                                const float td = static_cast<float>(Render::kTexArrayTierDim[taM->tier]);
                                texNatW = taM->uvScaleX * td;
                                texNatH = taM->uvScaleY * td;
                            }
                        }
                    }
                    maskSlab->resolve_layer_gpu(
                        ml, bw, bh, texNatW, texNatH,
                        desc0 + li * 4u, mBox + li * 4u, mGeom + li * 4u, mStops, stopCursor);
                    if (layerTexId != 0u && mTexId == 0u) {
                        mTexId = layerTexId;
                        mTexLayerIdx = static_cast<i32>(li);
                        float mu0 = 0.0f, mv0 = 1.0f, mu1 = 1.0f, mv1 = 0.0f;
                        if (taM && taM->slice < 2048u) {
                            mTexTier = taM->tier;
                            mTexSlice = taM->slice;
                            const float ht = 0.5f / static_cast<float>(Render::kTexArrayTierDim[taM->tier]);
                            mu0 = ht;
                            mu1 = max(ht, taM->uvScaleX - ht);
                            mv0 = max(ht, taM->uvScaleY - ht);
                            mv1 = ht;
                        }
                        mGeom[li * 4u + 0u] = mu0;
                        mGeom[li * 4u + 1u] = mv0;
                        mGeom[li * 4u + 2u] = mu1;
                        mGeom[li * 4u + 3u] = mv1;
                    }
                }
                g_gpuState.bind_texture_dynamic(5u, (mTexId != 0u && mTexTier == 4u) ? static_cast<GLuint>(mTexId) : whiteTex);
                glUniform1i(s_locCssMaskCount, static_cast<GLint>(lCnt));
                if (s_locCssMaskDesc0 >= 0)   glUniform4fv(s_locCssMaskDesc0, static_cast<GLsizei>(lCnt), desc0);
                if (s_locCssMaskBox >= 0)     glUniform4fv(s_locCssMaskBox,   static_cast<GLsizei>(lCnt), mBox);
                if (s_locCssMaskGeom >= 0)    glUniform4fv(s_locCssMaskGeom,  static_cast<GLsizei>(lCnt), mGeom);
                if (s_locCssMaskStops >= 0 && stopCursor > 0u)
                    glUniform2fv(s_locCssMaskStops, static_cast<GLsizei>(stopCursor), mStops);
                if (s_locCssMaskTexMeta >= 0)
                    glUniform4i(s_locCssMaskTexMeta, mTexId != 0u ? 1 : 0, static_cast<GLint>(mTexTier),
                                static_cast<GLint>(mTexSlice), mTexLayerIdx);
            } else if (s_locCssMaskCount >= 0) {
                glUniform1i(s_locCssMaskCount, 0);
            }
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
#else
            (void)sf; (void)bx; (void)by; (void)bw; (void)bh; (void)pivotX; (void)pivotY; (void)rotRad;
            (void)originX; (void)originY; (void)fillR; (void)fillG; (void)fillB; (void)fillA;
            (void)itemOpacity; (void)texId; (void)renderMode; (void)zRank; (void)invMaxZ; (void)whiteTex;
            (void)maskSlab;
#endif
        }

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

        // Stockfish-Style Compile-Time Quad Emitter Specialization (Rule 7):
        // Emits directly from Pure SoA QuadPlanes into QuadBatch (0 AoS QuadCommand, 0 RenderCommand).
        template <u32 RenderMode, u8 Caps = RENDER_CAP_NONE>
        struct BatchQuadEmitter
        {
            static inline void emit(
                const QuadPlanes &qp,
                u32 idx,
                GLuint glyphAtlasTex,
                GLuint whiteTex) noexcept
            {
                constexpr bool kHasSpec  = (Caps & RENDER_CAP_SPEC) != 0u;
                constexpr bool kHasUnits = (Caps & RENDER_CAP_UNITS) != 0u;
                constexpr bool kHasSurf  = (Caps & RENDER_CAP_SURFACE) != 0u;

                const QuadMeta m = qp.meta[idx];
                const u8 cmdFlags = qp.flags[idx];
                const u32 texId = qp.texIds[idx];

                const Spec *slotSpec = nullptr;
                if constexpr (kHasSpec)
                {
                    if ((cmdFlags & (QCMD_HAS_SPEC | QCMD_HW_BLEND)) != 0u) [[unlikely]]
                    {
                        slotSpec = Specs::get().at(m.slot);
                        if (slotSpec && (slotSpec->flags & spec_f::CANCEL) != 0u) [[unlikely]]
                        {
                            return;
                        }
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

                const Position<>* curPos = nullptr;
                const Surface* surfPtr = nullptr;
                const surf::Slab* maskSlab = nullptr;
                bool hasSdfEdge = false;
                if constexpr (kHasSurf)
                {
                    if ((cmdFlags & QCMD_HAS_SURFACE) != 0u) [[unlikely]]
                    {
                        curPos = timeline_position_get_instance();
                        surfPtr = curPos ? curPos->find_surface(m.slot) : nullptr;
                        if (surfPtr)
                        {
                            hasSdfEdge =
                                surfPtr->get_value<bool, surf::bit::HAS_RADIUS, 1>() ||
                                surfPtr->get_value<bool, surf::bit::HAS_BORDER, 1>() ||
                                surfPtr->get_value<bool, surf::bit::HAS_SHADOW, 1>() ||
                                surfPtr->get_value<bool, surf::bit::HAS_CLIP, 1>() ||
                                surfPtr->get_value<bool, surf::bit::HAS_MASK, 1>();
                            if (surfPtr->get_value<bool, surf::bit::HAS_MASK, 1>())
                            {
                                maskSlab = &curPos->mask_slab();
                            }
                        }
                    }
                }

                if constexpr (RenderMode == QUAD_MODE_TEXT)
                {
                    if ((cmdFlags & QCMD_FLOW_TEXT) != 0u)
                    {
                        if constexpr (kHasSurf)
                        {
                            if (hasSdfEdge) [[unlikely]] {
                                if (s_itemFxBatcher.chainCount > 0u) s_itemFxBatcher.flush_and_reset(whiteTex);
                                flush_plain_batch_only(whiteTex);
                                const u32 bgPacked = m.textBgFlag ? curPos->text_bg_rgba(m.slot) : 0u;
                                const float itemOp = curPos->eval_xform4(m.slot).y;
                                const ColorRGBA bgCol = ((bgPacked >> 24) != 0u) ? ColorRGBA::from_packed(bgPacked).premultiply_alpha(itemOp) : ColorRGBA(0,0,0,0);
                                const Blend wb = (kHasSpec && slotSpec && slotSpec->hw_blend()) ? slotSpec->blend() : Blend::Normal;
                                if (wb != Blend::Normal) apply_blend(wb, whiteTex);
                                draw_css_surface_quad(*surfPtr, boundsX, boundsY, boundsW, boundsH, pivotX, pivotY, rotRad,
                                                      active_origin_x(), active_origin_y(), bgCol.r, bgCol.g, bgCol.b, bgCol.a,
                                                      itemOp, 0u, QUAD_MODE_COLOR, s_currentQuadZRank, s_currentInvMaxZ, whiteTex, maskSlab);
                                if (wb != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                            }
                        }
                        emit_text_flow(qp, idx, glyphAtlasTex, whiteTex);
                        return;
                    }
                    // Contract: s_glyphCachePtr đã cấp phát tại Render::init(); slot 0 là empty sentinel (glyphCount=0)
                    assert(m.glyphSlot <= MAX_GLYPH_CACHE_SLOTS);
                    const GlyphRun &run = s_glyphCachePtr[m.glyphSlot];
                    if (run.glyphCount == 0 || run.lineCount == 0)
                        return;
                    const float maxLineWidth = run.maxLineWidth;
                    const float totalLinesH = run.totalLinesH;
                    const bool hasExplicitWidth = run.hasExplicitWidth != 0;
                    const bool hasExplicitHeight = run.hasExplicitHeight != 0;
                    const float anchorX = run.anchorX;
                    const float anchorY = run.anchorY;
                    float boxW = boundsW;
                    float boxH = boundsH;
                    float boxX = boundsX;
                    float boxY = boundsY;
                    float topMargin = boundsY;
                    if (!hasExplicitWidth)
                    {
                        const float newBoxW = (maxLineWidth > 0.0f) ? maxLineWidth : boundsW;
                        const float originX = boundsX + anchorX * boundsW;
                        boxX = originX - anchorX * newBoxW;
                        boxW = newBoxW;
                    }
                    if (!hasExplicitHeight)
                    {
                        boxH = (totalLinesH > 0.0f) ? totalLinesH : boundsH;
                        const float originY = boundsY + anchorY * boundsH;
                        boxY = originY - anchorY * boxH;
                        topMargin = boxY;
                    }
                    else
                    {
                        topMargin = boundsY + (boundsH - totalLinesH) * 0.5f;
                    }
                    const float effPivotX = boxX + boxW * 0.5f;
                    const float effPivotY = boxY + boxH * 0.5f;
                    const bool wantDecoLines = (run.decoFlags & (TextDecoration::Underline | TextDecoration::Strikethrough)) != 0;
                    const float alignBaseX = boxX + boxW * run.alignFactor;
                    const float baseTopY = topMargin + run.supShift;

                    const Blend tb = (kHasSpec && slotSpec && slotSpec->hw_blend()) ? slotSpec->blend() : Blend::Normal;
                    if constexpr (kHasSurf)
                    {
                        if (hasSdfEdge) [[unlikely]] {
                            if (s_itemFxBatcher.chainCount > 0u) s_itemFxBatcher.flush_and_reset(whiteTex);
                            flush_plain_batch_only(whiteTex);
                            const u32 bgPacked = m.textBgFlag ? curPos->text_bg_rgba(m.slot) : 0u;
                            const float itemOp = curPos->eval_xform4(m.slot).y;
                            const ColorRGBA bgCol = ((bgPacked >> 24) != 0u) ? ColorRGBA::from_packed(bgPacked).premultiply_alpha(itemOp) : ColorRGBA(0,0,0,0);
                            if (tb != Blend::Normal) apply_blend(tb, whiteTex);
                            draw_css_surface_quad(*surfPtr, boxX, boxY, boxW, boxH, effPivotX, effPivotY, rotRad,
                                                  active_origin_x(), active_origin_y(), bgCol.r, bgCol.g, bgCol.b, bgCol.a,
                                                  itemOp, 0u, QUAD_MODE_COLOR, s_currentQuadZRank, s_currentInvMaxZ, whiteTex, maskSlab);
                            if (tb != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                        }
                    }
                    if constexpr (kHasSpec)
                    {
                        if (tb != Blend::Normal) [[unlikely]] apply_blend(tb, whiteTex);
                        emit_text_glyphs(
                            run, qp, idx, boxX, boxY, boxW, boxH, alignBaseX, baseTopY, topMargin,
                            effPivotX, effPivotY, glyphAtlasTex, whiteTex, wantDecoLines);
                        if (tb != Blend::Normal) [[unlikely]] apply_blend(Blend::Normal, whiteTex);
                    }
                    else
                    {
                        emit_text_glyphs(
                            run, qp, idx, boxX, boxY, boxW, boxH, alignBaseX, baseTopY, topMargin,
                            effPivotX, effPivotY, glyphAtlasTex, whiteTex, wantDecoLines);
                    }
                    return;
                }
                if constexpr (RenderMode == QUAD_MODE_TEXTURE)
                {
                    if (texId == 0)
                    {
                        return;
                    }
                }

                // Surface + Custom GPU Shader / CSS Filter (pre-renders rounded/bordered/fitted Surface into RT first!)
                if constexpr (kHasSpec)
                {
                    if constexpr (kHasSurf)
                    {
                        if ((hasSdfEdge || (surfPtr && slotSpec && slotSpec->padPx > 0u)) && slotSpec && slotSpec->has_shader()) [[unlikely]]
                        {
#if defined(STOCKCUT_HAS_GLES3)
                            if (s_itemFxBatcher.chainCount > 0u) s_itemFxBatcher.flush_and_reset(whiteTex);
                            flush_plain_batch_only(whiteTex);
                            float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                            compute_surface_shadow_pad(*surfPtr, pL, pT, pR, pB);
                            const float symPad = max<float>(static_cast<float>(slotSpec->padPx),
                                                            max(max(pL, pR), max(pT, pB)));
                            const u32 haloU = static_cast<u32>(std::ceil(symPad));
                            const u32 rtW = max<u32>(1u, static_cast<u32>(std::ceil(boundsW)) + haloU * 2u);
                            const u32 rtH = max<u32>(1u, static_cast<u32>(std::ceil(boundsH)) + haloU * 2u);
                            const GLuint prevFbo = g_gpuState.currentFbo;
                            const u32    prevW   = g_gpuState.currentViewportW;
                            const u32    prevH   = g_gpuState.currentViewportH;
                            const bool   prevSc  = g_gpuState.scissorEnabled;
                            const bool   prevDt  = g_gpuState.depthTestEnabled;
                            const bool   prevDw  = g_gpuState.depthWriteEnabled;
                            const u32    rtIdx   = acquire_group_rt(rtW, rtH);
                            const PassRenderTarget &prt = s_groupRtPool[rtIdx];
                            g_gpuState.bind_framebuffer(prt.fbo, rtW, rtH);
                            g_gpuState.set_scissor<false>();
                            g_gpuState.set_depth_test<false>();
                            g_gpuState.set_blend<false>();
                            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                            glClear(GL_COLOR_BUFFER_BIT);
                            g_gpuState.set_blend<true>();
                            apply_blend(Blend::Normal, whiteTex);
                            const float itemOp = (m.slot != ROOT_SLOT_SENTINEL && curPos) ? curPos->eval_xform4(m.slot).y : a;
                            draw_css_surface_quad(*surfPtr, 0.0f, 0.0f, boundsW, boundsH, boundsW * 0.5f, boundsH * 0.5f, 0.0f,
                                                  -static_cast<float>(haloU), -static_cast<float>(haloU),
                                                  r, g, b, a, itemOp, texId, m.renderMode, 0u, 0.0f, whiteTex, maskSlab);
                            g_gpuState.bind_framebuffer(prevFbo, prevW, prevH);
                            if (prevSc) g_gpuState.set_scissor<true>();
                            if (prevDt) g_gpuState.set_depth_test<true>();
                            if (prevDw) g_gpuState.set_depth_write<true>(); else g_gpuState.set_depth_write<false>();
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
                    if (slotSpec && slotSpec->has_shader()) [[unlikely]]
                    {
                        if (s_itemFxBatcher.push_item_fx(qp, idx, *slotSpec, whiteTex)) return;
                        if (execute_item_gpu_spec(qp, idx, *slotSpec, whiteTex)) return;
                    }
                }

                // Image / Video GridNxM Unit decomposition (4-Wide SIMD128 evaluated tiles + hierarchical parent rotation)
                if constexpr (kHasUnits)
                {
                    if ((cmdFlags & QCMD_HAS_UNITS) != 0u) [[unlikely]]
                    {
                        const auto &ua = unit::Arena::get();
                        const unit::Slot *sd = ua.slot(m.slot);
                        if (sd && sd->count > 0u)
                        {
                            const Unit *units = ua.units(sd->begin);
                            const unit::Dyn *dyns = ua.dyn(sd->begin);
                            const Blend baseBlend = (kHasSpec && slotSpec && slotSpec->hw_blend())
                                ? slotSpec->blend() : Blend::Normal;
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
                                const Blend ub = (ud.flags & unit::dyn_f::BLEND) ? static_cast<Blend>(ud.blend()) : baseBlend;
                                if (ub != s_activeBlend) apply_blend(ub, whiteTex);
                                push_batch_quad(
                                    tx, ty, tw, th,
                                    tcx, tcy, rotRad + ud.rot,
                                    r, g, b, uaAlpha,
                                    texId, static_cast<float>(m.renderMode), 0u,
                                    u0, 1.0f - v0, u1, 1.0f - v1,
                                    whiteTex);
                            }
                            if (s_activeBlend != Blend::Normal) apply_blend(Blend::Normal, whiteTex);
                            return;
                        }
                    }
                }

                // CSS Surface SDF Draw (borders / 4-corner radii / box-shadow / clip-path / mask-image) OR Fast Batched object-fit
                if constexpr (kHasSurf)
                {
                    if (hasSdfEdge) [[unlikely]]
                    {
                        if (s_itemFxBatcher.chainCount > 0u) s_itemFxBatcher.flush_and_reset(whiteTex);
                        flush_plain_batch_only(whiteTex);
                        const float itemOp = (m.slot != ROOT_SLOT_SENTINEL && curPos) ? curPos->eval_xform4(m.slot).y : a;
                        const bool hwB = (kHasSpec && slotSpec && slotSpec->hw_blend());
                        if (hwB) [[unlikely]] apply_blend(slotSpec->blend(), whiteTex);
                        draw_css_surface_quad(*surfPtr, boundsX, boundsY, boundsW, boundsH, pivotX, pivotY, rotRad,
                                              active_origin_x(), active_origin_y(), r, g, b, a, itemOp,
                                              texId, m.renderMode, s_currentQuadZRank, s_currentInvMaxZ, whiteTex, maskSlab);
                        if (hwB) [[unlikely]] apply_blend(Blend::Normal, whiteTex);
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
                            const bool hwB = (kHasSpec && slotSpec && slotSpec->hw_blend());
                            if (hwB) [[unlikely]] apply_blend(slotSpec->blend(), whiteTex);
                            push_batch_quad(fx, fy, fw, fh, pivotX, pivotY, rotRad, r, g, b, a,
                                            texId, static_cast<float>(m.renderMode), 0u,
                                            fitUv.x, fitUv.y, fitUv.z, fitUv.w, whiteTex);
                            if (hwB) [[unlikely]] apply_blend(Blend::Normal, whiteTex);
                            return;
                        }
                    }
                }

                // Tier-A 0-FBO Hardware Blend on whole item (Image/Video/Path/Color)
                if constexpr (kHasSpec)
                {
                    if (!s_itemFxBatcher.opaquePass && s_itemFxBatcher.chainCount > 0u) [[unlikely]]
                    {
                        if (s_itemFxBatcher.push_plain(qp, idx, slotSpec, whiteTex)) return;
                    }
                    const bool hwBlend = slotSpec && slotSpec->hw_blend();
                    if (hwBlend) [[unlikely]] apply_blend(slotSpec->blend(), whiteTex);
                    push_batch_quad_unit_flip_v4(r4, xf, c4, texId, m.renderMode, whiteTex);
                    if (hwBlend) [[unlikely]] apply_blend(Blend::Normal, whiteTex);
                }
                else
                {
                    push_batch_quad_unit_flip_v4(r4, xf, c4, texId, m.renderMode, whiteTex);
                }
            }
        };
        using EmitFn = void (*)(const QuadPlanes&, u32, GLuint, GLuint) noexcept;
        template <u8 Caps>
        static constexpr MultiArray<EmitFn, 4> kEmitTable = {{
            &BatchQuadEmitter<QUAD_MODE_COLOR, Caps>::emit,
            &BatchQuadEmitter<QUAD_MODE_TEXTURE, Caps>::emit,
            nullptr,
            &BatchQuadEmitter<QUAD_MODE_TEXT, Caps>::emit
        }};
        template <u8 Caps = RENDER_CAP_NONE>
        static inline void push_render_command(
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
            s_currentQuadZRank = zRank;
            kEmitTable<Caps>[m.renderMode](qp, idx, glyphAtlasTex, whiteTex);
        }
        using PushCmdFn = void (*)(const QuadPlanes &, u32, GLuint, GLuint, u32) noexcept;
        static constexpr MultiArray<PushCmdFn, 8> kPushCmdLut = {{
            &push_render_command<0u>,
            &push_render_command<1u>,
            &push_render_command<2u>,
            &push_render_command<3u>,
            &push_render_command<4u>,
            &push_render_command<5u>,
            &push_render_command<6u>,
            &push_render_command<7u>
        }};
        template <bool HdrLinear = false>
        static PassRenderTarget *bind_pass_target(u32 targetId, u32 width, u32 height, GLuint sceneFbo) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!s_targetStack.empty() && targetId <= 1u)
            {
                const RenderSurfaceFrame &gf = s_targetStack.top();
                g_gpuState.bind_framebuffer(gf.fbo[targetId], gf.width, gf.height);
                if (targetId == 1u) g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
                return nullptr;
            }
            if (targetId == 0)
            {
                g_gpuState.bind_framebuffer(sceneFbo, width, height);
                return nullptr;
            }
            PassRenderTarget &t = s_passTargets[targetId];
            constexpr GLenum kFmt = HdrLinear ? GL_R11F_G11F_B10F : GL_RGBA8;
            ensure_fbo_target_fmt(t.fbo, t.tex, t.width, t.height, t.internalFmt, width, height, GL_LINEAR, kFmt);
            g_gpuState.bind_framebuffer(t.fbo, width, height);
            // TRỤ CỘT 2: TILE SRAM LOADOP = DONTCARE (Bỏ qua nạp tile VRAM cũ vào tile memory)
            g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
            return &t;
        }
        static PassRenderTarget &bind_bloom_mip_target(u32 lvl, u32 width, u32 height) noexcept
        {
            assert(lvl < timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS);
            PassRenderTarget &t = s_bloomMipTargets[lvl];
            ensure_fbo_target_fmt(t.fbo, t.tex, t.width, t.height, t.internalFmt, width, height, GL_LINEAR, GL_R11F_G11F_B10F);
            g_gpuState.bind_framebuffer(t.fbo, width, height);
            g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
            return t;
        }
        static GLuint resolve_source_tex(u32 targetId, GLuint sceneTex) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!s_targetStack.empty() && targetId <= 1u)
                return s_targetStack.top().tex[targetId];
            return (targetId == 0) ? sceneTex : s_passTargets[targetId].tex;
        }
        static void resolve_target_size(u32 targetId, u32 defaultW, u32 defaultH, u32 &outW, u32 &outH) noexcept
        {
            assert(targetId < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT);
            if (!s_targetStack.empty() && targetId <= 1u)
            {
                outW = s_targetStack.top().width;
                outH = s_targetStack.top().height;
                return;
            }
            if (targetId == 0)
            {
                outW = defaultW;
                outH = defaultH;
                return;
            }
            const PassRenderTarget &t = s_passTargets[targetId];
            assert(t.width > 0u && t.height > 0u);
            outW = t.width;
            outH = t.height;
        }

        // ====================================================================
        // COMPOSITE ENTITY (DIV) GPU SHADER, UNLIMITED RT POOL & 3-TIER EXEC
        // ====================================================================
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
void main() {
    vec4 col = texture(u_tex, v_uv);
    float mask = u_grpMod.x;
    if (u_grpMod.z > 0.5) {
        vec2 cHalf = 0.5 * (u_grpClipRect.zw - u_grpClipRect.xy);
        vec2 cCenter = 0.5 * (u_grpClipRect.xy + u_grpClipRect.zw);
        vec2 pRel = abs(v_localPx - cCenter);
        float r = (u_grpMod.z > 2.5) ? min(cHalf.x, cHalf.y) : min(u_grpMod.y, min(cHalf.x, cHalf.y));
        vec2 q = pRel - (cHalf - vec2(r));
        float dist = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
        mask *= (1.0 - smoothstep(-0.75, 0.75, dist));
    }
    col *= mask;
    if (col.a <= 0.0004 && dot(col.rgb, col.rgb) <= 0.00001) discard;
    outColor = col;
}
)";

        static u32 acquire_group_rt(u32 w, u32 h) noexcept
        {
            const u32 safeW = max<u32>(1u, w);
            const u32 safeH = max<u32>(1u, h);
            const u32 idx = s_groupRtPool.acquire([&](const PassRenderTarget &e) noexcept -> u64 {
                if (e.fbo != 0u && e.tex != 0u && e.width == safeW && e.height == safeH) return 0ULL;
                return 1ULL + static_cast<u64>(e.width) * static_cast<u64>(e.height);
            });
            PassRenderTarget &e = s_groupRtPool[idx];
            ensure_fbo_target_fmt(e.fbo, e.tex, e.width, e.height, e.internalFmt, safeW, safeH, GL_LINEAR, GL_RGBA8);
            return idx;
        }
        static inline void release_group_rt(u32 idx) noexcept
        {
            s_groupRtPool.release(idx);
        }
        static void release_all_group_rts() noexcept
        {
            s_groupRtPool.clear_with([](PassRenderTarget &e) noexcept {
                if (e.fbo != 0u) { glDeleteFramebuffers(1, &e.fbo); e.fbo = 0u; }
                if (e.tex != 0u) { glDeleteTextures(1, &e.tex);     e.tex = 0u; }
                e.width = 0u;
                e.height = 0u;
                e.internalFmt = 0u;
            });
            s_targetStack.clear();
        }

        static void composite_group_texture(
            GLuint srcTex,
            float srcOriginX, float srcOriginY, u32 srcW, u32 srcH,
            const timeline::GroupDesc &gd,
            const timeline::GroupEval &ge,
            GLuint dstFbo, u32 dstW, u32 dstH,
            float dstOriginX, float dstOriginY,
            float scaleX, float scaleY
        ) noexcept
        {
            assert(s_groupCompProgram != 0u);
            if (srcTex == 0u || srcW == 0u || srcH == 0u || dstW == 0u || dstH == 0u)
                return;
            g_gpuState.bind_framebuffer(dstFbo, dstW, dstH);
            g_gpuState.set_scissor<false>();
            g_gpuState.set_depth_test<false>();
            g_gpuState.set_blend<true>();
            const usize bIdx = min<usize>(static_cast<usize>(gd.blendMode), static_cast<usize>(Blend::Nb) - 1u);
            const BlendFactors &bf = kBlendFactors[bIdx];
            g_gpuState.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);
            g_gpuState.use_program(s_groupCompProgram);
            g_gpuState.bind_texture<0>(srcTex);
            g_gpuState.bind_vao(Render::get_quad_vao());

            const float sMin = min(scaleX, scaleY);
            glUniform4f(s_locGrpSrcRect, srcOriginX, srcOriginY, static_cast<float>(srcW), static_cast<float>(srcH));
            glUniform4f(s_locGrpAff0, ge.xform.a, ge.xform.b, ge.xform.c, ge.xform.d);
            glUniform4f(s_locGrpAff1, ge.xform.tx, ge.xform.ty,
                        2.0f / static_cast<float>(dstW), -2.0f / static_cast<float>(dstH));
            glUniform2f(s_locGrpDstOrigin, dstOriginX, dstOriginY);
            glUniform4f(s_locGrpClipRect,
                        gd.localX * scaleX, gd.localY * scaleY,
                        (gd.localX + gd.localW) * scaleX, (gd.localY + gd.localH) * scaleY);
            const float clipModeF = ((gd.isoFlags & timeline::GRP_ISO_HAS_CLIP) != 0u)
                                        ? static_cast<float>(static_cast<u8>(gd.clipShape))
                                        : 0.0f;
            glUniform4f(s_locGrpMod, ge.worldOpacity, gd.borderRadiusPx * sMin, clipModeF, 0.0f);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            g_gpuState.bind_texture<0>(0);
            if (bIdx != static_cast<usize>(Blend::Normal))
            {
                const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                g_gpuState.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
            }
        }

        static GLuint apply_group_own_fx(
            const timeline::GroupDesc &gd,
            GLuint inTex, u32 rtIdxA, u32 &rtIdxB,
            u32 rtW, u32 rtH,
            Telemetry &telem
        ) noexcept
        {
#if defined(__EMSCRIPTEN__)
            if (gd.ownerSlot == INVALID_U16) return inTex;
            const Spec *sp = Specs::get().at(gd.ownerSlot);
            if (!sp || !sp->has_shader()) return inTex;

            effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
            const u32 callCnt = effect::collect_item_fx_calls<false>(
                *sp, gd.ownerSlot, s_currentFrameTimeSec, s_currentFrameBass, 1.0f, calls);
            if (callCnt == 0u) return inTex;

            if (!s_itemSpecPlanTT) [[unlikely]] {
                s_itemSpecPlanTT = make_unique_aligned<ItemSpecPlanTT>();
            }
            const Key grpKey = hash_mix64(
                sp->key ^ (static_cast<u64>(gd.ownerSlot) << 40) ^ 0x4752505F504C4E31ULL,
                (static_cast<u64>(rtW) << 16) | static_cast<u64>(rtH)) | 1ULL;
            bool grpHit = false;
            auto* grpEntry = s_itemSpecPlanTT->probe_or_allocate(grpKey, grpHit);
            effect::Plan& fplan = grpEntry->payload;
            if (!grpHit) fplan.epochCount = 0u;
            fplan.compile_or_patch(
                fplan, calls, callCnt, rtW, rtH, effect_algebra::TileSum::full_active());
            if (fplan.epochCount == 0u) return inTex;

            if (rtIdxB == INVALID_U32)
            {
                rtIdxB = acquire_group_rt(rtW, rtH);
            }
            GLuint curTex = inTex;
            const GLuint fboA = s_groupRtPool[rtIdxA].fbo;
            const GLuint texA = s_groupRtPool[rtIdxA].tex;
            const GLuint fboB = s_groupRtPool[rtIdxB].fbo;
            const GLuint texB = s_groupRtPool[rtIdxB].tex;

            g_gpuState.set_scissor<false>();
            g_gpuState.set_blend<false>();
            g_gpuState.set_depth_test<false>();
            g_gpuState.bind_vao(Render::get_quad_vao());

            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
            {
                const bool writeToB = (curTex == texA);
                const GLuint dstFbo = writeToB ? fboB : fboA;
                const GLuint dstTex = writeToB ? texB : texA;
                g_gpuState.bind_framebuffer(dstFbo, rtW, rtH);
                g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
                effect::fuse_run(fplan, fplan.epochs[ei], curTex, nullptr);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                if (fplan.epochs[ei].isGeomBarrier != 0u)
                {
                    g_gpuState.bind_texture<3>(0);
                    g_gpuState.bind_texture<2>(0);
                    g_gpuState.bind_texture<1>(0);
                }
                g_gpuState.bind_texture<0>(0);
                curTex = dstTex;
            }
            telem.stageFxFusedCount++;
            return curTex;
#else
            (void)gd; (void)rtIdxA; (void)rtIdxB; (void)rtW; (void)rtH; (void)telem;
            return inTex;
#endif
        }

        // Per-Span Tier-2 GPU FX Chain (reuses s_groupRtPool + effect::fuse_run + PipeTT — ZERO new FBO pool!)
        static GLuint apply_span_fx_chain(
            u16 fxHead, u16 ownerSlot,
            GLuint inTex, u32 rtIdxA, u32 &rtIdxB,
            u32 rtW, u32 rtH, float bass, u32 &outHaloPx
        ) noexcept
        {
            outHaloPx = 0u;
#if defined(__EMSCRIPTEN__)
            if (fxHead == INVALID_U16) return inTex;
            auto &fxArena = effect_catalog::global_effect_arena();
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
                            fxArena.eval_sub(cur, s_currentFrameTimeSec, 1.0f, s_currentFrameTimeSec, bass);
                        }
                        effect::FxCall &c = calls[callCnt++];
                        c = effect::FxCall{};
                        c.algebraWord     = sc->algebraWord;
                        c.effectHash      = fx.hash();
                        c.slot            = ownerSlot;
                        c.timeSec         = s_currentFrameTimeSec;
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

            static effect::Plan s_spanFxPlans[2];
            static u32 s_spanFxIdx = 0u;
            const u32 nextIdx = s_spanFxIdx ^ 1u;
            s_spanFxPlans[nextIdx].compile_or_patch(
                s_spanFxPlans[s_spanFxIdx], calls, callCnt, rtW, rtH, effect_algebra::TileSum::full_active());
            s_spanFxIdx = nextIdx;
            const effect::Plan &fplan = s_spanFxPlans[nextIdx];
            if (fplan.epochCount == 0u) return inTex;

            if (rtIdxB == INVALID_U32)
            {
                rtIdxB = acquire_group_rt(rtW, rtH);
            }
            GLuint curTex = inTex;
            const GLuint fboA = s_groupRtPool[rtIdxA].fbo;
            const GLuint texA = s_groupRtPool[rtIdxA].tex;
            const GLuint fboB = s_groupRtPool[rtIdxB].fbo;
            const GLuint texB = s_groupRtPool[rtIdxB].tex;

            g_gpuState.set_scissor<false>();
            g_gpuState.set_blend<false>();
            g_gpuState.set_depth_test<false>();
            g_gpuState.bind_vao(Render::get_quad_vao());

            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
            {
                const bool writeToB = (curTex == texA);
                const GLuint dstFbo = writeToB ? fboB : fboA;
                const GLuint dstTex = writeToB ? texB : texA;
                g_gpuState.bind_framebuffer(dstFbo, rtW, rtH);
                g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
                effect::fuse_run(fplan, fplan.epochs[ei], curTex, nullptr);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                if (fplan.epochs[ei].isGeomBarrier != 0u)
                {
                    g_gpuState.bind_texture<3>(0);
                    g_gpuState.bind_texture<2>(0);
                    g_gpuState.bind_texture<1>(0);
                }
                g_gpuState.bind_texture<0>(0);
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
        static bool execute_pull_pass(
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
            const auto &scopes = timeline::project_scope_arena();
            if constexpr (IsGroupPull)
            {
                assert(groupId < scopes.groupCount);
                if (!scopes.eval[groupId].visible) return true;
            }

            alignas(64) static MultiArray<effect::PullLayerDesc, effect::PULL_MAX_LAYERS> pullLayers;
            alignas(64) static MultiArray<effect::Plan, effect::PULL_MAX_ITEM_CHAINS> s_pullItemPlans[2];
            static u32 s_pullPlanBank = 0u;
            static effect::Plan s_pullOverflowPlan;
            alignas(64) static MultiArray<float, effect::FUSION_EPOCH_MAX_VEC4 * 4u> unifiedTape;
            MultiArray<effect::PullItemFxDesc, effect::PULL_MAX_ITEM_CHAINS> itemChains{};
            MultiArray<GLuint, 4> dynTexIds{{ whiteTex, whiteTex, whiteTex, whiteTex }};
            const u32 prevBank = s_pullPlanBank;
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
                const Spec *sp = Specs::get().at(m.slot);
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
                        *sp, m.slot, s_currentFrameTimeSec, s_currentFrameBass, c4.w, itemCalls);
                    const u32 iw = max<u32>(1u, static_cast<u32>(r4.z + 0.5f));
                    const u32 ih = max<u32>(1u, static_cast<u32>(r4.w + 0.5f));
                    const bool hasFreeSlot = (itemChainCount < effect::PULL_MAX_ITEM_CHAINS);
                    const u32 prevIdx = hasFreeSlot ? itemChainCount : 0u;
                    effect::Plan &workPlan = hasFreeSlot ? s_pullItemPlans[curBank][itemChainCount] : s_pullOverflowPlan;
                    workPlan.compile_or_patch(
                        s_pullItemPlans[prevBank][prevIdx], itemCalls, callCnt, iw, ih,
                        effect_algebra::TileSum::full_active());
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
                    needsDynSampler2D = (ie.hasSampleStage != 0u);
                    for (u32 si = ie.stageBegin; si < ie.stageBegin + ie.stageCount; ++si)
                    {
                        if (workPlan.stages[si].abiStage == 0u) { hasItemUvStage = true; break; }
                    }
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
                    const Render::TexArrayRef *ta = (!needsDynSampler2D) ? Render::lookup_texture_array(cTexId) : nullptr;
                    if (ta)
                    {
                        assert(ta->tier < Render::kTexArrayTierCount);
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
                const float padPx = sp ? static_cast<float>(sp->padPx) : 0.0f;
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
            if (itemChainCount > 0u) s_pullPlanBank = curBank;
            if (blendSplitIdx == 0xFFFFFFFFu) blendSplitIdx = pullCount;

            const GLuint texArrHandles[4] = {
                static_cast<GLuint>(Render::get_tex_array_handle(0u)),
                static_cast<GLuint>(Render::get_tex_array_handle(1u)),
                static_cast<GLuint>(Render::get_tex_array_handle(2u)),
                static_cast<GLuint>(Render::get_tex_array_handle(3u))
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
                const effect::PullGroupClip grpClip{
                    clipX0 - dstOriginX,
                    clipY0 - dstOriginY,
                    clipX1 - dstOriginX,
                    clipY1 - dstOriginY,
                    ge.worldOpacity,
                    gd.borderRadiusPx * gSMin,
                    hasClip ? static_cast<float>(static_cast<u8>(gd.clipShape)) : 0.0f,
                    0.0f
                };

                g_gpuState.bind_framebuffer(dstFbo, dstW, dstH);
                g_gpuState.set_depth_test<false>();
                g_gpuState.set_blend<true>();
                const usize bIdx = min<usize>(static_cast<usize>(gd.blendMode), static_cast<usize>(Blend::Nb) - 1u);
                const BlendFactors &bf = kBlendFactors[bIdx];
                g_gpuState.set_blend_func_separate(bf.srcRGB, bf.dstRGB, bf.srcA, bf.dstA);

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
                    g_gpuState.set_scissor<true>();
                    glScissor(ix0, static_cast<i32>(dstH) - iy1, ix1 - ix0, iy1 - iy0);
                }
                else
                {
                    g_gpuState.set_scissor<false>();
                }

                g_gpuState.bind_vao(Render::get_quad_vao());
                const bool ok = effect::fuse_run_pull_direct(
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
                if (useTightScissor) g_gpuState.set_scissor<false>();
                if (bIdx != static_cast<usize>(Blend::Normal))
                {
                    const BlendFactors &nbf = kBlendFactors[static_cast<usize>(Blend::Normal)];
                    g_gpuState.set_blend_func_separate(nbf.srcRGB, nbf.dstRGB, nbf.srcA, nbf.dstA);
                }
                return ok;
            }
            else
            {
                g_gpuState.bind_framebuffer(dstFbo, dstW, dstH);
                g_gpuState.set_scissor<false>();
                g_gpuState.set_blend<false>();
                g_gpuState.set_depth_test<false>();
                g_gpuState.bind_vao(Render::get_quad_vao());
                u8 pullTier = s_activeJitTier;
                const bool ok = effect::fuse_run_pull_direct(
                    stagePlanPtr, stageEpochPtr,
                    Span<const effect::PullItemFxDesc>(itemChains.data(), itemChainCount),
                    Span<const float>(unifiedTape.data(), tapeCursor * 4u),
                    Span<const effect::PullLayerDesc>(pullLayers.data(), pullCount),
                    blendSplitIdx, texArrHandles, dynTexIds.data(),
                    dstW, dstH, clearR, clearG, clearB, clearA, nullptr,
                    (s_activeRegimeSig != 0ULL) ? &pullTier : nullptr);
                if (ok)
                {
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    telem.unifiedPullCount++;
                    s_lastFrameHadInvariantTape = effect::fuse_last_pull_has_invariant_spec();
                    if (s_activeRegimeSig != 0ULL && pullTier != s_activeJitTier)
                    {
                        if (auto* jitEntry = s_frameJit.find_entry(s_activeRegimeSig))
                        {
                            jitEntry->tier2State = pullTier;
                        }
                        s_activeJitTier = pullTier;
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

        static bool execute_pull_group(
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
            const auto &scopes = timeline::project_scope_arena();
            assert(groupId < scopes.groupCount);
            const auto &gd = scopes.desc[groupId];
            if (!scopes.eval[groupId].visible) return true;

            static effect::Plan s_grpPullPlans[2];
            static u32 s_grpPullBank = 0u;
            const effect::Plan *stagePlanPtr = nullptr;
            const effect::Epoch *stageEpochPtr = nullptr;
            bool hasGroupUvFx = false;
            if ((gd.isoFlags & timeline::GRP_ISO_HAS_FX) != 0u && gd.ownerSlot != INVALID_U16)
            {
                const Spec *sp = Specs::get().at(gd.ownerSlot);
                if (sp && sp->gpuFxCount > 0u)
                {
                    effect::FxCall calls[effect::FUSION_MAX_INPUT_EFFECTS];
                    const u32 callCnt = effect::collect_item_fx_calls(
                        *sp, gd.ownerSlot, s_currentFrameTimeSec, s_currentFrameBass, 1.0f, calls);
                    if (callCnt > 0u)
                    {
                        const u32 nxt = s_grpPullBank ^ 1u;
                        s_grpPullPlans[nxt].compile_or_patch(
                            s_grpPullPlans[s_grpPullBank], calls, callCnt, dstW, dstH, effect_algebra::TileSum::full_active());
                        s_grpPullBank = nxt;
                        const effect::Plan &gp = s_grpPullPlans[nxt];
                        if (gp.epochCount > 0u)
                        {
                            assert(gp.canDirectPull != 0u && gp.epochCount == 1u &&
                                   gp.epochs[0].isGeomBarrier == 0u && gp.epochs[0].hasSampleStage == 0u);
                            stagePlanPtr  = &gp;
                            stageEpochPtr = &gp.epochs[0];
                            for (u32 si = stageEpochPtr->stageBegin; si < stageEpochPtr->stageBegin + stageEpochPtr->stageCount; ++si)
                            {
                                if (gp.stages[si].abiStage == 0u) { hasGroupUvFx = true; break; }
                            }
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
    } // namespace
    bool Render::init(const char *canvasSelector) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (s_initialized)
            return true;
        if (!g_gpuState.init_hardware_context(canvasSelector))
        {
            return false;
        }
#if defined(__EMSCRIPTEN__)
        emscripten_webgl_enable_extension(emscripten_webgl_get_current_context(), "EXT_color_buffer_float");
#endif
        s_instancedProgram = effect::link_effect_program(render::kInstancedQuadVS, kBatchFS);
        s_instancedOpaqueProgram = effect::link_effect_program(render::kInstancedQuadVS, kBatchOpaqueFS);
        s_copyProgram = effect::link_effect_program(effect::kQuadVS, kCopyFS);
        s_blurProgram = effect::link_effect_program(effect::kQuadVS, kBlurFS);
        s_bloomExtractProgram = effect::link_effect_program(effect::kQuadVS, kBloomExtractFS);
        s_bloomExtractColorProgram = effect::link_effect_program(effect::kQuadVS, kBloomExtractColorFS);
        s_bloomDownProgram = effect::link_effect_program(effect::kQuadVS, kBloomDownFS);
        s_bloomUpInPlaceProgram = effect::link_effect_program(effect::kQuadVS, kBloomUpInPlaceFS);
        s_bloomCompositeProgram = effect::link_effect_program(effect::kQuadVS, kBloomCompositeFS);
        s_bloomCompositeNoAaProgram = effect::link_effect_program(effect::kQuadVS, kBloomCompositeNoAaFS);
        s_groupCompProgram = effect::link_effect_program(kGroupCompVS, kGroupCompFS);
        if (!s_instancedProgram || !s_instancedOpaqueProgram || !s_copyProgram || !s_blurProgram ||
            !s_bloomExtractProgram || !s_bloomExtractColorProgram ||
            !s_bloomDownProgram || !s_bloomUpInPlaceProgram || !s_bloomCompositeProgram || !s_bloomCompositeNoAaProgram ||
            !s_groupCompProgram)
        {
            return false;
        }
        effect::fuse_init();
        s_gpuTimer.init();
        s_vsyncPacer.reset();
        s_frameJit.reset();
        s_locInstancedInvRes = glGetUniformLocation(s_instancedProgram, "u_invRes");
        s_locInstancedInvMaxZ = glGetUniformLocation(s_instancedProgram, "u_invMaxZ");
        s_locOpaqueInvRes = glGetUniformLocation(s_instancedOpaqueProgram, "u_invRes");
        s_locOpaqueInvMaxZ = glGetUniformLocation(s_instancedOpaqueProgram, "u_invMaxZ");
        s_locCopyTex = glGetUniformLocation(s_copyProgram, "u_tex");
        s_locBlurTex = glGetUniformLocation(s_blurProgram, "u_tex");
        s_locBlurTexel = glGetUniformLocation(s_blurProgram, "u_texel");
        s_locBlurDir = glGetUniformLocation(s_blurProgram, "u_direction");
        s_locBlurTapCount = glGetUniformLocation(s_blurProgram, "u_tapCount");
        s_locBlurWeights = glGetUniformLocation(s_blurProgram, "u_weights[0]");
        s_locBlurOffsets = glGetUniformLocation(s_blurProgram, "u_offsets[0]");
        s_locBloomExtTex = glGetUniformLocation(s_bloomExtractProgram, "u_tex");
        s_locBloomExtTexel = glGetUniformLocation(s_bloomExtractProgram, "u_texel");
        s_locBloomExtKnee = glGetUniformLocation(s_bloomExtractProgram, "u_knee");
        s_locBloomExtColTex = glGetUniformLocation(s_bloomExtractColorProgram, "u_tex");
        s_locBloomExtColTexel = glGetUniformLocation(s_bloomExtractColorProgram, "u_texel");
        s_locBloomExtColTol = glGetUniformLocation(s_bloomExtractColorProgram, "u_tol");
        s_locBloomExtColTarget = glGetUniformLocation(s_bloomExtractColorProgram, "u_targetColor");
        s_locBloomExtColTargetNorm = glGetUniformLocation(s_bloomExtractColorProgram, "u_targetNorm");
        s_locBloomDownTex = glGetUniformLocation(s_bloomDownProgram, "u_tex");
        s_locBloomDownTexel = glGetUniformLocation(s_bloomDownProgram, "u_texel");
        s_locBloomUpInPlaceTex = glGetUniformLocation(s_bloomUpInPlaceProgram, "u_tex");
        s_locBloomUpInPlaceTexel = glGetUniformLocation(s_bloomUpInPlaceProgram, "u_texel");
        s_locBloomUpInPlaceWLow = glGetUniformLocation(s_bloomUpInPlaceProgram, "u_wLow");
        s_locBloomCompTex = glGetUniformLocation(s_bloomCompositeProgram, "u_tex");
        s_locBloomCompBase = glGetUniformLocation(s_bloomCompositeProgram, "u_base");
        s_locBloomCompTexel = glGetUniformLocation(s_bloomCompositeProgram, "u_texel");
        s_locBloomCompGlowTexel = glGetUniformLocation(s_bloomCompositeProgram, "u_glowTexel");
        s_locBloomCompIntensity = glGetUniformLocation(s_bloomCompositeProgram, "u_intensity");
        s_locBloomCompFactor = glGetUniformLocation(s_bloomCompositeProgram, "u_factor");
        s_locBloomCompAa = glGetUniformLocation(s_bloomCompositeProgram, "u_aa");
        s_locBloomCompEnv = glGetUniformLocation(s_bloomCompositeProgram, "u_env");
        s_locBloomCompNoAaTex = glGetUniformLocation(s_bloomCompositeNoAaProgram, "u_tex");
        s_locBloomCompNoAaBase = glGetUniformLocation(s_bloomCompositeNoAaProgram, "u_base");
        s_locBloomCompNoAaGlowTexel = glGetUniformLocation(s_bloomCompositeNoAaProgram, "u_glowTexel");
        s_locBloomCompNoAaScale = glGetUniformLocation(s_bloomCompositeNoAaProgram, "u_bloomScale");
        s_locBloomCompNoAaEnv = glGetUniformLocation(s_bloomCompositeNoAaProgram, "u_env");
        s_locGrpSrcRect   = glGetUniformLocation(s_groupCompProgram, "u_srcRect");
        s_locGrpAff0      = glGetUniformLocation(s_groupCompProgram, "u_affine0");
        s_locGrpAff1      = glGetUniformLocation(s_groupCompProgram, "u_affine1");
        s_locGrpDstOrigin = glGetUniformLocation(s_groupCompProgram, "u_dstOrigin");
        s_locGrpClipRect  = glGetUniformLocation(s_groupCompProgram, "u_grpClipRect");
        s_locGrpMod       = glGetUniformLocation(s_groupCompProgram, "u_grpMod");
        s_locGrpTex       = glGetUniformLocation(s_groupCompProgram, "u_tex");
        glUseProgram(s_groupCompProgram);
        if (s_locGrpTex >= 0) glUniform1i(s_locGrpTex, 0);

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
            bindBatchSamplers(s_instancedProgram);
            bindBatchSamplers(s_instancedOpaqueProgram);
        }
        glUseProgram(s_copyProgram);
        if (s_locCopyTex >= 0) glUniform1i(s_locCopyTex, 0);

        glUseProgram(s_blurProgram);
        if (s_locBlurTex >= 0) glUniform1i(s_locBlurTex, 0);

        glUseProgram(s_bloomExtractProgram);
        if (s_locBloomExtTex >= 0) glUniform1i(s_locBloomExtTex, 0);

        glUseProgram(s_bloomExtractColorProgram);
        if (s_locBloomExtColTex >= 0) glUniform1i(s_locBloomExtColTex, 0);

        glUseProgram(s_bloomDownProgram);
        if (s_locBloomDownTex >= 0) glUniform1i(s_locBloomDownTex, 0);

        glUseProgram(s_bloomUpInPlaceProgram);
        if (s_locBloomUpInPlaceTex >= 0) glUniform1i(s_locBloomUpInPlaceTex, 0);

        glUseProgram(s_bloomCompositeProgram);
        if (s_locBloomCompTex >= 0) glUniform1i(s_locBloomCompTex, 0);
        if (s_locBloomCompBase >= 0) glUniform1i(s_locBloomCompBase, 1);

        glUseProgram(s_bloomCompositeNoAaProgram);
        if (s_locBloomCompNoAaTex >= 0) glUniform1i(s_locBloomCompNoAaTex, 0);
        if (s_locBloomCompNoAaBase >= 0) glUniform1i(s_locBloomCompNoAaBase, 1);

        g_gpuState.reset();
        glDepthFunc(GL_LESS);
        glClearDepthf(1.0f);

        (void)glyph_cache_buf();

        // TRỤ CỘT 4: KHỞI TẠO HARDWARE INSTANCED QUAD RENDERING BATCH (32B Half-Cacheline + Vertex Pulling)
        render::g_gpuInstancedBatch.init();

        // Empty VAO for Vertexless Oversized Fullscreen Triangle (0 VBO fetch, 0 diagonal overdraw!)
        glGenVertexArrays(1, &s_quadVao);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        // 4. 1x1 White fallback texture + 1x1x1 Dummy GL_TEXTURE_2D_ARRAY sentinel (0-if TextureArray bank!)
        static constexpr MultiArray<u8, 4> kWhitePixel = {{255u, 255u, 255u, 255u}};
        glGenTextures(1, &s_whiteTex);
        g_gpuState.bind_texture<0>(s_whiteTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, kWhitePixel.data());
        {
            GLuint dummyArr = 0u;
            glGenTextures(1, &dummyArr);
            g_gpuState.bind_texture_array_dynamic(0u, dummyArr);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 1, 1, 1);
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, kWhitePixel.data());
            for (u32 ti = 0u; ti < kTexArrayTierCount; ++ti)
            {
                if (s_texArrayTiers[ti].glHandle == 0u) s_texArrayTiers[ti].glHandle = dummyArr;
            }
        }
        // 5. Native FreeType/HarfBuzz R8 Glyph Atlas Texture (4-byte aligned, 2048px wide)
        glGenTextures(1, &s_glyphAtlasTex);
        g_gpuState.bind_texture<0>(s_glyphAtlasTex);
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
        g_gpuState.invalidate_texture<0>();
        text_font_reset_atlas_dirty_rect();
        s_initialized = true;
        return true;
#else
        (void)canvasSelector;
        return false;
#endif
    }
    void Render::begin_frame(i32 width, i32 height, float r, float g, float b, float a) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized)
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
    void Render::sync_glyph_atlas() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized || !s_glyphAtlasTex)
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
        g_gpuState.bind_texture<0>(s_glyphAtlasTex);
        g_gpuState.set_unpack_state(false, false, 4, static_cast<i32>(NATIVE_GLYPH_ATLAS_SIZE));
        glPixelStorei(GL_UNPACK_SKIP_PIXELS, static_cast<GLint>(ax0));
        glPixelStorei(GL_UNPACK_SKIP_ROWS, static_cast<GLint>(y0));
        glTexSubImage2D(
            GL_TEXTURE_2D, 0,
            static_cast<GLint>(ax0), static_cast<GLint>(y0),
            static_cast<GLsizei>(aw), static_cast<GLsizei>(ah),
            GL_RED, GL_UNSIGNED_BYTE,
            atlas);
        g_gpuState.set_unpack_state(false, false, 4, 0);
        glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
        glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
        text_font_reset_atlas_dirty_rect();
#endif
    }
    void Render::prepare_texture_upload(u32 texId, bool flipY, bool premulAlpha) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized) return;
        g_gpuState.bind_texture<0>(static_cast<GLuint>(texId));
        g_gpuState.set_unpack_state(flipY, premulAlpha, 4, 0);
#else
        (void)texId; (void)flipY; (void)premulAlpha;
#endif
    }
    void Render::notify_slot_media_updated(u32 slot) noexcept
    {
        Telemetry &telem = *telemetry_get_ptr();
        telem.mediaVer++;
        s_lastParamKey = 0;
        s_dirty256.invalidate_seed();
        s_gpuSurfaceTT.invalidate_entries();
        if (s_itemSpecPlanTT) s_itemSpecPlanTT->invalidate_entries();
        auto &pos = *reinterpret_cast<Position<DefaultSlotMask>*>(timeline_position_get_instance());
        if (slot < pos.capacity_slots())
        {
            pos.mark_slot_intrinsic_visual(slot);
        }
    }
    u32 Render::on_vsync_begin(double vsyncTs, u32 isInteractive) noexcept
    {
        s_gpuTimer.poll_completed(vsyncTs, [&](Key sig, u8 armId, u8 /*tier*/, float gpuMs, float cpuMs) noexcept {
            s_frameJit.record_sample(sig, armId, gpuMs, cpuMs, s_vsyncPacer.vsyncPeriodMs, s_lastFrameHadInvariantTape);
            s_vsyncPacer.on_frame_cost_observed(gpuMs, cpuMs);
        });
#if defined(__EMSCRIPTEN__)
        effect::fuse_poll_async_compiles();
#endif
        s_vsyncPacer.on_vsync_begin(vsyncTs);
        s_vsyncPacer.update_target_in_flight(s_frameJit.lastPredGpuMs, isInteractive != 0u);
        const bool canPresent = s_vsyncPacer.should_present_this_vsync(s_gpuTimer.inFlightCount);
        (void)s_vsyncPacer.compute_late_latch_ms(
            s_frameJit.lastPredCpuMs,
            s_frameJit.lastPredGpuMs,
            s_frameJit.lastPredSafetyMs,
            isInteractive != 0u
        );
        sync_jit_telemetry(*telemetry_get_ptr());
        return canPresent ? 1u : 0u;
    }
    float Render::get_late_latch_ms() noexcept
    {
        return s_vsyncPacer.lastLateLatchMs;
    }
    float Render::get_vsync_period_ms() noexcept
    {
        return s_vsyncPacer.vsyncPeriodMs;
    }
    u32 Render::step_jit_lookahead(double nowMs, double horizonMs) noexcept
    {
#if defined(__EMSCRIPTEN__)
        const u32 n = effect::fuse_step_lookahead_precompile(nowMs, horizonMs, 1u);
        s_frameJit.lookaheadCompiled += n;
        return n;
#else
        (void)nowMs; (void)horizonMs;
        return 0u;
#endif
    }
    u32 Render::read_scene_rgba(u8* dstRgba, u32 width, u32 height) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized || !dstRgba || !s_sceneFbo || width == 0u || height == 0u ||
            width != s_sceneW || height != s_sceneH)
        {
            return 0u;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s_sceneFbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height),
                     GL_RGBA, GL_UNSIGNED_BYTE, dstRgba);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        g_gpuState.invalidate_fbo();
        return 1u;
#else
        (void)dstRgba; (void)width; (void)height;
        return 0u;
#endif
    }

    void Render::execute_bloom_pyramid(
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
        g_gpuState.set_scissor<false>();
        g_gpuState.set_blend<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.bind_vao(s_quadVao);

        (void)bind_bloom_mip_target(0u, mipW[0], mipH[0]);
        const float invBw = 1.0f / static_cast<float>(max<u32>(1u, bw));
        const float invBh = 1.0f / static_cast<float>(max<u32>(1u, bh));
        if (useColor)
        {
            g_gpuState.use_program(s_bloomExtractColorProgram);
            g_gpuState.bind_texture<0>(baseTex);
            glUniform2f(s_locBloomExtColTexel, invBw, invBh);
            const float tol = max(0.05f, bop.tolerance);
            glUniform3f(s_locBloomExtColTol, tol, tol * 0.15f, 1.0f - tol * 0.7f);
            glUniform3f(s_locBloomExtColTarget, bop.colorR, bop.colorG, bop.colorB);
            const float nr = bop.colorR + 1e-4f, ng = bop.colorG + 1e-4f, nb = bop.colorB + 1e-4f;
            const float invLen = 1.0f / std::sqrt(nr * nr + ng * ng + nb * nb);
            glUniform3f(s_locBloomExtColTargetNorm, nr * invLen, ng * invLen, nb * invLen);
        }
        else
        {
            g_gpuState.use_program(s_bloomExtractProgram);
            g_gpuState.bind_texture<0>(baseTex);
            glUniform2f(s_locBloomExtTexel, invBw, invBh);
            const float thr = bop.threshold;
            const float knee = max(0.05f, thr * 0.5f);
            glUniform4f(s_locBloomExtKnee, thr, thr - knee, 2.0f * knee, 1.0f / (4.0f * knee + 1e-4f));
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);

        if (levelCount > 1u)
        {
            g_gpuState.use_program(s_bloomDownProgram);
            for (u32 lvl = 1u; lvl < levelCount; ++lvl)
            {
                (void)bind_bloom_mip_target(lvl, mipW[lvl], mipH[lvl]);
                g_gpuState.bind_texture<0>(s_bloomMipTargets[lvl - 1u].tex);
                glUniform2f(s_locBloomDownTexel, 1.0f / static_cast<float>(mipW[lvl - 1u]), 1.0f / static_cast<float>(mipH[lvl - 1u]));
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }

            g_gpuState.set_blend<true>();
            g_gpuState.set_blend_func_separate(GL_ONE, GL_CONSTANT_COLOR, GL_ONE, GL_ZERO);
            g_gpuState.use_program(s_bloomUpInPlaceProgram);
            for (u32 lvl = levelCount - 1u; lvl > 0u; --lvl)
            {
                const PassRenderTarget &srcRt = s_bloomMipTargets[lvl];
                const PassRenderTarget &dstRt = s_bloomMipTargets[lvl - 1u];
                const float wLow = (lvl == levelCount - 1u) ? bop.weights[levelCount - 1u] : 1.0f;
                const float wHi  = bop.weights[lvl - 1u];
                g_gpuState.bind_framebuffer(dstRt.fbo, dstRt.width, dstRt.height);
                glBlendColor(wHi, wHi, wHi, 1.0f);
                g_gpuState.bind_texture<0>(srcRt.tex);
                glUniform2f(s_locBloomUpInPlaceTexel, 1.0f / static_cast<float>(srcRt.width), 1.0f / static_cast<float>(srcRt.height));
                glUniform1f(s_locBloomUpInPlaceWLow, wLow);
                glDrawArrays(GL_TRIANGLES, 0, 3);
            }
            g_gpuState.set_blend<false>();
        }

        const PassRenderTarget &glowRt = s_bloomMipTargets[0];
        g_gpuState.bind_framebuffer(dstFbo, passW, passH);
        g_gpuState.bind_texture<0>(glowRt.tex);
        g_gpuState.bind_texture<1>(baseTex);
        if (bop.aa * bop.fadeEnv <= 0.001f)
        {
            g_gpuState.use_program(s_bloomCompositeNoAaProgram);
            glUniform2f(s_locBloomCompNoAaGlowTexel, 1.0f / static_cast<float>(glowRt.width), 1.0f / static_cast<float>(glowRt.height));
            glUniform1f(s_locBloomCompNoAaScale, bop.intensity * bop.bloomFactor * 2.1f);
            glUniform1f(s_locBloomCompNoAaEnv, bop.fadeEnv);
        }
        else
        {
            g_gpuState.use_program(s_bloomCompositeProgram);
            glUniform2f(s_locBloomCompTexel, invBw, invBh);
            glUniform2f(s_locBloomCompGlowTexel, 1.0f / static_cast<float>(glowRt.width), 1.0f / static_cast<float>(glowRt.height));
            glUniform1f(s_locBloomCompIntensity, bop.intensity);
            glUniform1f(s_locBloomCompFactor, bop.bloomFactor);
            glUniform1f(s_locBloomCompAa, bop.aa);
            glUniform1f(s_locBloomCompEnv, bop.fadeEnv);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
        g_gpuState.bind_texture<1>(0);
        g_gpuState.bind_texture<0>(0);
#else
        (void)bop; (void)useColor; (void)levelCount; (void)baseTex; (void)bw; (void)bh; (void)dstFbo; (void)passW; (void)passH;
#endif
    }
    u32 Render::alloc_texture() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized)
            return 0;
        GLuint tex = 0;
        glGenTextures(1, &tex);
        if (!tex)
            return 0;
        g_gpuState.bind_texture<0>(tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return tex;
#else
        return 0;
#endif
    }
    void Render::bind_texture(u32 texId) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized)
            return;
        g_gpuState.bind_texture<0>(static_cast<GLuint>(texId));
#else
        (void)texId;
#endif
    }
    void Render::free_texture(u32 texId) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized || !texId)
            return;
        set_texture_opaque(texId, false);
        GLuint t = static_cast<GLuint>(texId);
        glDeleteTextures(1, &t);
        g_gpuState.invalidate_texture<0>();
#else
        (void)texId;
#endif
    }
    bool Render::register_texture_dims(u32 texId, u32 width, u32 height) noexcept
    {
        if (texId == 0u || width == 0u || height == 0u || width > 4096u || height > 4096u)
            return false;
        const u32 maxDim = max(width, height);
        const u16 tier = (maxDim <= 512u) ? 0u : (maxDim <= 1024u) ? 1u : (maxDim <= 2048u) ? 2u : 3u;
        const u32 tierDim = kTexArrayTierDim[tier];
        const float uvScaleX = static_cast<float>(width)  / static_cast<float>(tierDim);
        const float uvScaleY = static_cast<float>(height) / static_cast<float>(tierDim);

        if (s_texArrayTable.capacity() == 0u || (s_texArrayCount + 1u) * 2u >= s_texArrayTable.capacity()) [[unlikely]]
        {
            const u32 curCap = s_texArrayTable.capacity();
            rehash_tex_array_table(curCap == 0u ? 64u : (curCap << 1u));
        }
        const u32 mask = s_texArrayTable.capacity() - 1u;
        u32 idx = hash_resource_id(texId) & mask;
        u16 slice = 0u;
        TexArrayRef* slotPtr = nullptr;
        for (;;)
        {
            TexArrayRef& e = s_texArrayTable[idx];
            if (e.texId == texId)
            {
                slotPtr = &e;
                if (e.tier == tier)
                {
                    slice = e.slice;
                }
                else
                {
                    slice = s_texArrayTiers[tier].sliceUsed++;
                }
                break;
            }
            if (e.texId == 0u)
            {
                slotPtr = &e;
                slice = s_texArrayTiers[tier].sliceUsed++;
                ++s_texArrayCount;
                break;
            }
            idx = (idx + 1u) & mask;
        }
        *slotPtr = TexArrayRef{ texId, tier, slice, uvScaleX, uvScaleY };

#if defined(STOCKCUT_HAS_GLES3)
        if (s_initialized)
        {
            TexArrayTierState& ts = s_texArrayTiers[tier];
            if (ts.glHandle == 0u || slice >= ts.sliceCap)
            {
                const u16 newCap = (ts.sliceCap == 0u) ? kTexArrayInitSlices[tier]
                                                       : static_cast<u16>(ts.sliceCap * 2u);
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
                if (ts.glHandle != 0u && ts.sliceCap > 0u)
                {
                    if (!s_texArrayReadFbo) glGenFramebuffers(1, &s_texArrayReadFbo);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_texArrayReadFbo);
                    const u16 copyCnt = min<u16>(ts.sliceCap, slice);
                    for (u16 s = 0u; s < copyCnt; ++s)
                    {
                        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ts.glHandle, 0, static_cast<GLint>(s));
                        glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, static_cast<GLint>(s),
                                            0, 0, static_cast<GLsizei>(tierDim), static_cast<GLsizei>(tierDim));
                    }
                    glDeleteTextures(1, &ts.glHandle);
                }
                ts.glHandle = newTex;
                ts.sliceCap = newCap;
            }
            if (!s_texArrayReadFbo) glGenFramebuffers(1, &s_texArrayReadFbo);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_texArrayReadFbo);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                   static_cast<GLuint>(texId), 0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, ts.glHandle);
            glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, static_cast<GLint>(slice),
                                0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height));
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
            // Exact GL_CLAMP_TO_EDGE border replication for partial-tier slices BEFORE mipmap generation:
            // READ = texId (GL_TEXTURE_2D), DRAW = ts.glHandle (GL_TEXTURE_2D_ARRAY slice) -> 0 feedback, 0 black bleed!
            if (width < tierDim || height < tierDim)
            {
                if (!s_texArrayWriteFbo) glGenFramebuffers(1, &s_texArrayWriteFbo);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_texArrayWriteFbo);
                glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ts.glHandle, 0, static_cast<GLint>(slice));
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
                                  (g_gpuState.currentFbo == 0xFFFFFFFFu) ? 0u : g_gpuState.currentFbo);
                g_gpuState.invalidate_fbo();
            }
            s_texArrayMipDirtyMask |= (1u << tier);
            g_gpuState.currentTexArray.fill(0xFFFFFFFFu);
            glBindFramebuffer(GL_READ_FRAMEBUFFER,
                              (g_gpuState.currentFbo == 0xFFFFFFFFu) ? 0u : g_gpuState.currentFbo);
        }
#endif
        return true;
    }
    const Render::TexArrayRef* Render::lookup_texture_array(u32 texId) noexcept
    {
        if (texId == 0u || s_texArrayTable.capacity() == 0u) return nullptr;
        const u32 mask = s_texArrayTable.capacity() - 1u;
        u32 idx = hash_resource_id(texId) & mask;
        for (;;)
        {
            const TexArrayRef& e = s_texArrayTable[idx];
            if (e.texId == texId) return &e;
            if (e.texId == 0u)    return nullptr;
            idx = (idx + 1u) & mask;
        }
    }
    u32 Render::get_tex_array_handle(u32 tier) noexcept
    {
        return (tier < kTexArrayTierCount) ? static_cast<u32>(s_texArrayTiers[tier].glHandle) : 0u;
    }
    u32 Render::get_tex_array_slice_count(u32 tier) noexcept
    {
        return (tier < kTexArrayTierCount) ? static_cast<u32>(s_texArrayTiers[tier].sliceUsed) : 0u;
    }
    void Render::set_texture_opaque(u32 texId, bool isOpaque) noexcept
    {
        if (texId == 0u || texId >= 4096u) return;
        const u32 word = texId >> 6;
        const u64 bit  = 1ULL << (texId & 63u);
        if (isOpaque) s_opaqueTexBits[word] |= bit;
        else          s_opaqueTexBits[word] &= ~bit;
    }
    bool Render::is_texture_opaque(u32 texId) noexcept
    {
        if (texId == 0u || texId >= 4096u) return false;
        return (s_opaqueTexBits[texId >> 6] & (1ULL << (texId & 63u))) != 0ULL;
    }
    float *Render::get_glyph_upload_scratch() noexcept
    {
        return s_glyphUploadScratch;
    }
    float *Render::get_line_widths_scratch() noexcept
    {
        return s_lineWidthsScratch;
    }
    void Render::store_glyph_cache(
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
        s_usedGlyphCacheBB.set_bit(cacheSlot - 1u);
        GlyphRun &run = glyph_cache_buf()[cacheSlot];
        const u32 cappedGlyphs = glyphCount <= MAX_GLYPHS_PER_CACHED_RUN ? glyphCount : MAX_GLYPHS_PER_CACHED_RUN;
        const u32 cappedLines = lineCount <= MAX_LINES_PER_CACHED_RUN ? lineCount : MAX_LINES_PER_CACHED_RUN;
        run.glyphCount = cappedGlyphs;
        run.lineCount = cappedLines;
        run.alignCode = alignCode;
        run.lineHeight = lineHeight;
        run.baselineOffset = baselineOffset;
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
    static inline void on_media_bound() noexcept
    {
        ++s_mediaEpoch;
        if (s_mediaEpoch == 0u) s_mediaEpoch = 1u;
        engineManager().gpuQuadStream().reset();
        s_gpuSurfaceTT.invalidate_entries();
        s_lastParamKey = 0ULL;
        s_sceneFboValid = false;
        s_dirty256.invalidate_seed();
    }
    void Render::set_slot_texture(u32 slot, u32 texId) noexcept
    {
        if (slot >= s_slotTextures.capacity()) [[unlikely]] s_slotTextures.ensure_zeroed(slot + 1u);
        if (s_slotTextures[slot] != texId) {
            s_slotTextures[slot] = texId;
            on_media_bound();
        }
    }
    u32 Render::get_slot_texture(u32 slot) noexcept
    {
        return (slot < s_slotTextures.capacity()) ? s_slotTextures[slot] : 0u;
    }
    void Render::set_resource_texture(u32 resourceId, u32 texId) noexcept
    {
        if (!resourceId)
            return;
        if (s_resourceTexTable.capacity() == 0u || (s_resourceTexCount + 1u) * 2u >= s_resourceTexTable.capacity()) [[unlikely]]
        {
            const u32 curCap = s_resourceTexTable.capacity();
            rehash_resource_textures(curCap == 0u ? 64u : (curCap << 1u));
        }
        const u32 mask = s_resourceTexTable.capacity() - 1u;
        u32 idx = hash_resource_id(resourceId) & mask;
        bool changed = false;
        for (;;)
        {
            TextureEntry& e = s_resourceTexTable[idx];
            if (e.resourceId == resourceId)
            {
                changed = (e.texId != texId);
                e.texId = texId;
                break;
            }
            if (e.resourceId == 0u)
            {
                e = TextureEntry{ resourceId, texId };
                ++s_resourceTexCount;
                changed = (texId != 0u);
                break;
            }
            idx = (idx + 1u) & mask;
        }
        // Tu dong cap nhat s_slotTextures cho moi slot khop voi resourceId
        const Position<> &pos = *timeline_position_get_instance();
        pos.populated_slots().for_each_active([&](u32 slot) {
            if (pos.item(slot).resourceId == resourceId)
            {
                set_slot_texture(slot, texId);
            }
        });
        if (changed) on_media_bound();
    }
    u32 Render::get_resource_texture(u32 resourceId) noexcept
    {
        if (!resourceId || s_resourceTexTable.capacity() == 0u)
            return 0u;
        const u32 mask = s_resourceTexTable.capacity() - 1u;
        u32 idx = hash_resource_id(resourceId) & mask;
        for (;;)
        {
            const TextureEntry& e = s_resourceTexTable[idx];
            if (e.resourceId == resourceId)
                return e.texId;
            if (e.resourceId == 0u)
                return 0u;
            idx = (idx + 1u) & mask;
        }
    }
    void Render::set_slot_glyph_cache(u32 slot, u32 cacheSlot) noexcept
    {
        if (slot >= s_slotGlyphCache.capacity()) [[unlikely]] s_slotGlyphCache.ensure_zeroed(slot + 1u);
        if (s_slotGlyphCache[slot] != cacheSlot)
        {
            s_slotGlyphCache[slot] = cacheSlot;
            ++s_mediaEpoch;
            if (s_mediaEpoch == 0u) s_mediaEpoch = 1u;
        }
        if (cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS)
        {
            GlyphRun &run = glyph_cache_buf()[cacheSlot];
            Position<> &pos = *timeline_position_get_instance();
            const TimelineItem &it = pos.item(slot);
            const TextBlock &tb = pos.slot_block(slot);
            run.hasExplicitWidth = ((it.flags & ITEM_FLAG_EXPLICIT_WIDTH) != 0) ? 1u : 0u;
            run.hasExplicitHeight = ((it.flags & ITEM_FLAG_EXPLICIT_HEIGHT) != 0) ? 1u : 0u;
            run.anchorX = tb.get_value<float, text_reg::ANCHOR_X>();
            run.anchorY = tb.get_value<float, text_reg::ANCHOR_Y>();
            run.decoFlags = tb.get_value<u8, text_bit::DECORATION_UNDERLINE, 3>();
            run.supShift = -static_cast<float>((run.decoFlags >> 2) & 1u) * (run.ascender * 0.40f);
            if (run.glyphCount > 0 && run.lineCount > 0 && run.maxLineWidth > 0.0f && run.totalLinesH > 0.0f)
            {
                const TextSource &ts = slot_text_sources_buf(slot + 1u)[slot];
                const float sx = (ts.lastShapedScaleX > OPACITY_EPSILON)
                                     ? ts.lastShapedScaleX
                                     : 1.0f;
                pos.update_slot_text_bounds(slot, run.maxLineWidth / sx, run.totalLinesH / sx);
            }
        }
    }
    u32 Render::get_glyph_cache_count(u32 cacheSlot) noexcept
    {
        if (cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS && s_glyphCachePtr)
        {
            return s_glyphCachePtr[cacheSlot].glyphCount;
        }
        return 0;
    }
    const GlyphRun &Render::get_glyph_cache_run(u32 cacheSlot) noexcept
    {
        return glyph_cache_buf()[(cacheSlot > 0 && cacheSlot <= MAX_GLYPH_CACHE_SLOTS) ? cacheSlot : 0];
    }
    void Render::release_transient_fbos() noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized) return;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 0);

        for (u32 i = 0u; i < timeline::runtime::RUNTIME_RENDER_TARGET_COUNT; ++i)
        {
            release_pass_rt(s_passTargets[i]);
        }
        for (u32 i = 0u; i < timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS; ++i)
        {
            release_pass_rt(s_bloomMipTargets[i]);
        }
        release_all_group_rts();
        if (s_sceneFbo != 0u)      { glDeleteFramebuffers(1, &s_sceneFbo);      s_sceneFbo = 0u; }
        if (s_sceneTex != 0u)      { glDeleteTextures(1, &s_sceneTex);          s_sceneTex = 0u; }
        if (s_sceneDepthRbo != 0u) { glDeleteRenderbuffers(1, &s_sceneDepthRbo); s_sceneDepthRbo = 0u; }
        s_sceneW = 0u;
        s_sceneH = 0u;
        s_sceneDepthW = 0u;
        s_sceneDepthH = 0u;

        for (u32 ti = 0u; ti < 2u; ++ti)
        {
            if (s_l2TileFbo[ti] != 0u) { glDeleteFramebuffers(1, &s_l2TileFbo[ti]); s_l2TileFbo[ti] = 0u; }
            if (s_l2TileTex[ti] != 0u) { glDeleteTextures(1, &s_l2TileTex[ti]);     s_l2TileTex[ti] = 0u; }
            s_l2TileW[ti] = 0u;
            s_l2TileH[ti] = 0u;
        }
        s_dirty256.invalidate_seed();

        if (s_backdropFbo != 0u) { glDeleteFramebuffers(1, &s_backdropFbo); s_backdropFbo = 0u; }
        if (s_backdropTex != 0u) { glDeleteTextures(1, &s_backdropTex);     s_backdropTex = 0u; }
        s_backdropW = 0u;
        s_backdropH = 0u;

        for (u32 hi = 0u; hi < 2u; ++hi)
        {
            if (s_historyFbo[hi] != 0u) { glDeleteFramebuffers(1, &s_historyFbo[hi]); s_historyFbo[hi] = 0u; }
            if (s_historyTex[hi] != 0u) { glDeleteTextures(1, &s_historyTex[hi]);     s_historyTex[hi] = 0u; }
            s_historyW[hi] = 0u;
            s_historyH[hi] = 0u;
        }
        s_historyReadIdx = 0u;

        s_gpuSurfaceTT.clear_with([](cache::GpuSurface& surf) noexcept {
            if (surf.fbo != 0u) { GLuint f = surf.fbo; glDeleteFramebuffers(1, &f); }
            if (surf.tex != 0u) { GLuint t = surf.tex; glDeleteTextures(1, &t); }
        });
#if defined(__EMSCRIPTEN__)
        effect::graph_exec_release_targets();
#endif
        s_sceneFboValid = false;
        s_cachedFboForScissor = 0u;
        g_gpuState.invalidate_all();
        glFinish();
#endif
    }
    void Render::reset_project_state() noexcept
    {
        // Preserve s_resourceTextures so preloaded media resourceId -> texId bindings survive reloads.
        s_slotTextures.clear();
        s_slotGlyphCache.clear();
        if (!s_slotTextSourcesPtr.empty())
        {
            s_activeTextSourcesBB.for_each_active([](u32 i) noexcept
            {
                if (i >= s_slotTextSourcesPtr.capacity()) return;
                TextSource &src = s_slotTextSourcesPtr[i];
                src.utf8Len = 0;
                src.utf8[0] = '\0';
                src.fontFamily[0] = '\0';
                src.lastShapedScaleX = 0.0f;
                src.lastFontFileCount = 0u;
                src.dirty = false;
            });
        }
        s_activeTextSourcesBB.clear();
        txt::StepArena::instance().clear();
        txt::FlowArena::instance().clear();
        unit::Arena::get().clear();
        Specs::get().clear();
        timeline::project_scope_arena().clear();
        s_activeBlend = Blend::Normal;
        if (s_glyphCachePtr)
        {
            s_usedGlyphCacheBB.for_each_active([](u32 bit) noexcept
            {
                GlyphRun &run = s_glyphCachePtr[bit + 1u];
                run.glyphCount = 0;
                run.lineCount = 0;
            });
        }
        s_usedGlyphCacheBB.clear();
        s_gpuSurfaceTT.invalidate_entries();
        if (s_itemSpecPlanTT) s_itemSpecPlanTT->invalidate_entries();
        s_zobristPyramid.clear();
        s_lastParamKey = 0;
        ++s_mediaEpoch;
        if (s_mediaEpoch == 0u) s_mediaEpoch = 1u;
        s_lastW = 0;
        s_lastH = 0;
        s_lastNowMs = 0.0;
        s_lastCmdCount = 0;
        s_prevFrameHadPostFx = false;
        s_lastFrameDirectToScreen = false;
        s_sceneFboValid = false;
        s_allowDirectToScreen = false;
        s_cachedFboForScissor = 0;
        s_dirty256.invalidate_seed();
        s_gpuTimer.reset();
        s_frameJit.reset();
        s_vsyncPacer.lastPresentTs = -1.0;
        s_vsyncPacer.lateLatchTrust = 1.0f;
        s_activeRegimeSig = 0ULL;
        s_activeJitArm = render::JIT_ARM_DIRECT_PAINTER;
        s_executedJitArm = render::JIT_ARM_DIRECT_PAINTER;
        s_activeJitTier = render::JIT_TIER_COLD;
        s_lastFrameHadInvariantTape = false;
        s_lastObservedTier2Deopts = 0u;
        g_gpuState.invalidate_all();
        g_slotTracker.reset();
        effect_engine_init();
        auto *script = get_active_music_script();
        if (script)
            script->reset();
    }
    u32 Render::get_slot_glyph_cache(u32 slot) noexcept
    {
        return (slot < s_slotGlyphCache.capacity()) ? s_slotGlyphCache[slot] : 0u;
    }
    namespace
    {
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
    } // namespace
    void Render::set_slot_text_source(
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
            s_activeTextSourcesBB.clear_bit(slot);
            return;
        }
        s_activeTextSourcesBB.set_bit(slot);
        const u32 copyLen = utf8Len < static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1) ? utf8Len : static_cast<u32>(SLOT_TEXT_UTF8_CAP - 1);
        std::memcpy(src.utf8.data(), utf8, copyLen);
        src.utf8[copyLen] = '\0';
        src.utf8Len = static_cast<u16>(copyLen);
        src.dirty = true;
    }
    void Render::invalidate_all_text_caches() noexcept
    {
        if (!s_slotTextSourcesPtr.empty())
        {
            s_activeTextSourcesBB.for_each_active([](u32 i) noexcept
            {
                if (i < s_slotTextSourcesPtr.capacity()) s_slotTextSourcesPtr[i].dirty = true;
            });
        }
        txt::FlowArena::instance().invalidate_all();
        on_media_bound();
    }
    void Render::invalidate_slot_text_cache(u32 slot) noexcept
    {
        if (slot < s_slotTextSourcesPtr.capacity() && s_slotTextSourcesPtr[slot].utf8Len > 0)
        {
            s_slotTextSourcesPtr[slot].dirty = true;
        }
        txt::FlowArena::instance().invalidate_slot(slot);
        on_media_bound();
    }
    void Render::ensure_slot_text_shaped(u32 slot, float sx) noexcept
    {
        Position<> &pos = *timeline_position_get_instance();
        const float safeSx = (sx > 0.01f && std::isfinite(sx)) ? sx : 1.0f;

        // 1. Autonomous Text-Span Flow Solver (Continuous HarfBuzz + FLOW_WEIGHT)
        auto &fa = txt::FlowArena::instance();
        if (fa.is_flow(slot))
        {
            if (fa.solve_flow(slot, s_currentFrameNowMs, safeSx, pos.slot_block(slot), s_currentFrameBass))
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
        auto &stepArena = txt::StepArena::instance();
        if (stepArena.has_steps(slot))
        {
            const i32 relMs = static_cast<i32>(s_currentFrameNowMs - static_cast<double>(pos.item(slot).startMs));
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
                    s_activeTextSourcesBB.set_bit(slot);
                }
                src.utf8[copyLen] = '\0';
                src.utf8Len = static_cast<u16>(copyLen);
                src.dirty = true;
                stepArena.set_last_applied_step(slot, static_cast<i16>(activeStep));
                if (copyLen == 0u)
                {
                    const u32 prevCache = get_slot_glyph_cache(slot);
                    if (prevCache > 0u && prevCache <= MAX_GLYPH_CACHE_SLOTS && s_glyphCachePtr)
                    {
                        s_glyphCachePtr[prevCache].glyphCount = 0u;
                        s_glyphCachePtr[prevCache].lineCount = 0u;
                    }
                    return;
                }
            }
        }

        if (slot >= s_slotTextSourcesPtr.capacity())
            return;
        TextSource &src = s_slotTextSourcesPtr[slot];
        if (src.utf8Len == 0)
            return;
        const u32 curFontFiles = font::FontMap::instance().loadedFileCount();
        if (!src.dirty &&
            get_slot_glyph_cache(slot) != 0 &&
            std::abs(src.lastShapedScaleX - safeSx) < 0.005f &&
            src.lastFontFileCount == curFontFiles)
        {
            return;
        }
        TextBlock &tb = pos.slot_block(slot);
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
            if (fileId != 0u && !has_font_buf(fileId))
            {
                if (const font::FontRec* rec = fmap.getFileRecord(fileId); rec && rec->path[0])
                {
                    fmap.loadFontFileDirect(rec->path.data());
                }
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
        const float tbFontSize = tb.get_value<float, text_reg::FONT_SIZE>();
        const float tbLineHeight = tb.get_value<float, text_reg::LINE_HEIGHT>();
        assert(tbLineHeight > 0.0f);
        const float pixelSize = std::max(1.0f, tbFontSize * safeSx);
        const float lineHeightPx = std::max(1.0f, tbFontSize * tbLineHeight * safeSx);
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
        src.lastShapedScaleX = safeSx;
        src.lastFontFileCount = font::FontMap::instance().loadedFileCount();
        src.dirty = usedPendingFont;
        set_slot_glyph_cache(slot, cacheSlot);
        sync_glyph_atlas();
    }
#if defined(STOCKCUT_HAS_GLES3)
    // ========================================================================
    // ZERO-IF HOMOGENEOUS MICRO-STREAM POLICIES & TEMPLATE EXECUTORS
    // [STOCKFISH TEMPLATE-CENTRIC]: Unified PassPolicy<PassKindId, Param, ContractFlags>
    // ========================================================================
    template <u32 PassKindId, typename Param = void, u32 ContractFlags = FRAME_FLAG_NONE, u8 Caps = 0u>
    struct PassPolicy {};

    template <u32 ContractFlags = FRAME_FLAG_NONE>
    using ClearPassPolicy = PassPolicy<0, void, ContractFlags>;
    template <bool Scissored, u32 ContractFlags = FRAME_FLAG_NONE, u8 Caps = RENDER_CAP_NONE>
    using DirectDrawSpanPolicy = PassPolicy<1, std::bool_constant<Scissored>, ContractFlags, Caps>;
    using OffscreenDrawPolicy = PassPolicy<2>;
    template <bool PremultipliedBlend>
    using CopyPassPolicy = PassPolicy<3, std::bool_constant<PremultipliedBlend>>;
    template <bool IsVertical>
    using BlurPassPolicy = PassPolicy<4, std::bool_constant<IsVertical>>;

    struct alignas(64) PassContext
    {
        u32 width;
        u32 height;
        u32 commandCount;
        const timeline::runtime::Frame<> &plan;
        const FrameDirty<> &frameDirty;
        float bgR, bgG, bgB, bgA;
        const BucketList<0, 0> *slotCmdBuckets;
        QuadPlanes qp;
        GLuint primaryFbo; // 0 = Direct-to-Screen SwapChain, s_sceneFbo = Offscreen
        float clearR, clearG, clearB, clearA;
        bool rootFoldedIntoClear;
        bool useEarlyZ;
        bool allowFinalDirectScanout;
        u16  streamCapsMask;
        float scaleX;
        float scaleY;
    };

    template <bool HdrLinear = false>
    inline PassRenderTarget *begin_fullscreen_pass(
        const timeline::runtime::RenderPass &pass,
        GLuint &outInTex) noexcept
    {
        PassRenderTarget *outTarget = bind_pass_target<HdrLinear>(pass.outputTarget, pass.width, pass.height, Render::get_scene_fbo_id());
        outInTex = resolve_source_tex(pass.inputTarget, Render::get_scene_tex_id());
        g_gpuState.set_scissor<false>();
        g_gpuState.set_blend<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.bind_vao(Render::get_quad_vao());
        return outTarget;
    }

    inline void finish_fullscreen_pass(PassRenderTarget *outTarget) noexcept
    {
        (void)outTarget;
        // Vertexless Oversized Fullscreen Triangle (0 VBO fetch, 0 diagonal 2x2 helper-lane overdraw!)
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    template <typename Policy>
    struct PassExecutor;

    // 1. ClearPassPolicy<ContractFlags>: Hardware Fast-Clear (with folded root bg + Early-Z depth clear)
    template <u32 ContractFlags>
    struct PassExecutor<ClearPassPolicy<ContractFlags>>
    {
        static inline void execute(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            PassRenderTarget *outTarget = bind_pass_target<false>(pass.outputTarget, pass.width, pass.height, ctx.primaryFbo);
            (void)outTarget;
            constexpr bool kCanScissorClear =
                ((ContractFlags & FRAME_FLAG_SPATIAL_DIRTY) != 0u) &&
                ((ContractFlags & (FRAME_FLAG_SEEKED | FRAME_FLAG_HAS_POST_FX | FRAME_FLAG_SCENE_INVALID)) == 0u);
            if constexpr (kCanScissorClear)
            {
                if (pass.outputTarget == 0)
                {
                    if (Render::s_cachedFboForScissor != 0)
                    {
                        glBindFramebuffer(GL_READ_FRAMEBUFFER, Render::s_cachedFboForScissor);
                        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.primaryFbo);
                        glBlitFramebuffer(0, 0, ctx.width, ctx.height, 0, 0, ctx.width, ctx.height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        Render::s_cachedFboForScissor = 0;
                        g_gpuState.invalidate_fbo();
                    }
                    g_gpuState.set_scissor<true>();
                    glScissor(static_cast<GLint>(ctx.frameDirty.scissorX),
                              static_cast<GLint>(ctx.frameDirty.scissorY),
                              static_cast<GLsizei>(ctx.frameDirty.scissorW),
                              static_cast<GLsizei>(ctx.frameDirty.scissorH));
                    g_gpuState.set_blend<false>();
                    g_gpuState.set_depth_test<false>();
                    glClearColor(ctx.bgR, ctx.bgG, ctx.bgB, ctx.bgA);
                    glClear(GL_COLOR_BUFFER_BIT);
                    return;
                }
            }
            Render::s_cachedFboForScissor = 0;
            g_gpuState.set_scissor<false>();
            g_gpuState.set_blend<false>();
            g_gpuState.set_depth_test<false>();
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
                g_gpuState.set_depth_write<true>();
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            }
            else
            {
                glClear(GL_COLOR_BUFFER_BIT);
            }
        }
    };

    // Exact Conservative Outer AABB (for visibility test) & Exact Rotated Inscribed Axis-Aligned Box
    // (guaranteed 100% strictly interior to rotated quad for ALL angles & aspect ratios!).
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

    // Single-Instance Scratch & Lazy TileZBarrier16k shared across ALL DirectDrawSpanPolicy<...> instantiations (SSOT, 0 per-instantiation duplicate statics!)
    struct alignas(64) TileZBarrierCache
    {
        TileZBarrier16k barrier{};
        MultiArray<u16[], MAX_TIMELINE_SLOTS> slotToZRank{};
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
    alignas(64) static MultiArray<u64[], 64> s_earlyzVisTransMask{};
    alignas(64) static MultiArray<u32[], 64> s_earlyzSpanCmdIdx{};
    static TileZBarrierCache s_tileZBarrierCache{};

    // 2. DirectDrawSpanPolicy<Scissored, ContractFlags, Caps>:
    //    - Full Redraw (!Scissored) with high overdraw -> 2-Phase Hardware Front-to-Back Early-Z:
    //      * < 512 cmds: L1-resident Spatial<128,64> (8,192-bit SIMD128 Hi-Z, 0 extra heap)
    //      * >= 512 cmds (direct): Lazy incremental TileZBarrier<16,16,16384> (O(dirty + visible), 0 O(N) scan!)
    //      Phase 1: Opaque Front-to-Back (GL_BLEND=OFF, GL_DEPTH_TEST=ON, DEPTH_WRITE=TRUE)
    //      Phase 2: Surviving Visible Transparent Back-to-Front (GL_BLEND=ON, GL_DEPTH_TEST=ON, DEPTH_WRITE=FALSE, pop_lsb!)
    //    - Small / Scissored scenes -> single instanced batch (GL_DEPTH_TEST=OFF, 0 depth overhead)
    template <bool Scissored, u32 ContractFlags, u8 Caps>
    struct PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, Caps>>
    {
        template <bool IsDirect>
        static inline void execute_earlyz_hiz_pass(
            const PassContext &ctx,
            u32 startIdx,
            u32 spanLen,
            const u32 *spanCmdIdx
        ) noexcept
        {
            if (spanLen == 0u) return;
            constexpr u8 kPhase1Caps = static_cast<u8>(Caps & RENDER_CAP_SPEC);
            const u32 visWords = (spanLen + 63u) >> 6u;
            if (s_earlyzVisTransMask.capacity() < visWords) [[unlikely]] {
                s_earlyzVisTransMask.ensure_zeroed(visWords);
            }
            std::memset(s_earlyzVisTransMask.data(), 0, static_cast<usize>(visWords) * sizeof(u64));
            const float invMaxZ = 1.98f / static_cast<float>((IsDirect ? (startIdx + spanLen) : spanLen) + 2u);

            g_gpuState.set_blend<false>();
            g_gpuState.set_depth_test<true>();
            g_gpuState.set_depth_write<true>();
            begin_batch_pass<true>(ctx.width, ctx.height, invMaxZ);
            u32 transparentCount = 0u;

            bool usedBarrier = false;
            if constexpr (IsDirect)
            {
                constexpr u32 kBarrierMinCmds = 512u;
                if (spanLen >= kBarrierMinCmds && spanLen <= TileZBarrier16k::kMaxLayers) [[unlikely]]
                {
                    if (const auto *posPtr = timeline_position_get_instance(); posPtr && posPtr->state())
                    {
                        auto &bc = s_tileZBarrierCache;
                        const auto *st = posPtr->state();
                        const u64 rTok = posPtr->regime_token();
                        const u32 tEp  = posPtr->topology_epoch();
                        const u32 sEp  = Specs::get().epoch();
                        const u32 uEp  = unit::Arena::get().epoch();
                        const u32 curGen = st->generation;
                        const u32 n    = startIdx + spanLen;

                        const auto update_zrank = [&](u32 zRank) noexcept {
                            const u32 ci = (n - 1u) - zRank;
                            const QuadMeta m = ctx.qp.meta[ci];
                            const Vec4f r4 = ctx.qp.rect4[ci];
                            if (__builtin_expect(m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f, 0)) {
                                bc.barrier.update_layer(zRank, SpatialBit256{}, SpatialBit256{});
                                return;
                            }
                            const u8 fl = ctx.qp.flags[ci];
                            const bool isOpaque   = (fl & QCMD_OPAQUE) != 0u;
                            const bool canCpuCull = (m.renderMode != QUAD_MODE_TEXT) && ((fl & QCMD_HAS_UNITS) == 0u);
                            if (!canCpuCull) {
                                bc.barrier.update_layer(
                                    zRank, SpatialBit256(~0ULL, ~0ULL, ~0ULL, ~0ULL), SpatialBit256{});
                                return;
                            }
                            float padPx = 0.0f;
                            if constexpr ((Caps & RENDER_CAP_SPEC) != 0u) {
                                if (!isOpaque && (fl & QCMD_HAS_SPEC) != 0u) {
                                    if (const Spec *sp = Specs::get().at(m.slot)) padPx = static_cast<float>(sp->padPx);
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
                            bc.posPtr == posPtr && bc.regimeToken == rTok &&
                            bc.topoEpoch == tEp && bc.specsEpoch == sEp && bc.unitsEpoch == uEp &&
                            bc.width == ctx.width && bc.height == ctx.height &&
                            bc.startIdx == startIdx && bc.spanLen == spanLen;
                        if (!sameTopo)
                        {
                            bc.barrier.reset(static_cast<float>(ctx.width), static_cast<float>(ctx.height), spanLen);
                            const u32 sCap = posPtr->capacity_slots();
                            if (bc.slotToZRank.capacity() < sCap) {
                                bc.slotToZRank.ensure_zeroed(sCap);
                            }
                            std::memset(bc.slotToZRank.data(), 0xFF, static_cast<usize>(sCap) * sizeof(u16));
                            for (u32 zr = 0u; zr < spanLen; ++zr)
                            {
                                const u32 ci = (n - 1u) - zr;
                                const u16 sl = ctx.qp.meta[ci].slot;
                                if (sl != ROOT_SLOT_SENTINEL && sl < sCap) bc.slotToZRank[sl] = static_cast<u16>(zr);
                                update_zrank(zr);
                            }
                            bc.posPtr = posPtr; bc.regimeToken = rTok; bc.topoEpoch = tEp;
                            bc.specsEpoch = sEp; bc.unitsEpoch = uEp; bc.lastGen = curGen;
                            bc.width = ctx.width; bc.height = ctx.height;
                            bc.startIdx = startIdx; bc.spanLen = spanLen;
                        }
                        else if (curGen != bc.lastGen)
                        {
                            // Content-only / color / video-frame mutations skipped in 0 ns; only Spatial/Opacity deltas update!
                            const u32 sCap = bc.slotToZRank.capacity();
                            (st->dirtyTransformBB | st->dirtyOpacityBB).for_each_active([&](u32 slot) noexcept {
                                if (slot < sCap) {
                                    const u16 zr = bc.slotToZRank[slot];
                                    if (zr < spanLen) update_zrank(zr);
                                }
                            });
                            bc.lastGen = curGen;
                        }

                        // O(visible) Front-to-Back pass via RadixMask hardware pop_lsb (0 scan of hidden layers!)
                        bc.barrier.visible_layers().for_each_active([&](u32 zr) noexcept {
                            const u32 ci = (n - 1u) - zr;
                            if ((ctx.qp.flags[ci] & QCMD_OPAQUE) != 0u)
                            {
                                push_render_command<kPhase1Caps>(
                                    ctx.qp, ci, Render::s_glyphAtlasTex, Render::s_whiteTex, ci);
                            }
                            else
                            {
                                const u32 rel = ci - startIdx;
                                s_earlyzVisTransMask[rel >> 6u] |= (1ULL << (rel & 63u));
                                ++transparentCount;
                            }
                        });
                        usedBarrier = true;
                    }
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
                        if constexpr ((Caps & RENDER_CAP_SPEC) != 0u)
                        {
                            if (!isOpaque && (fl & QCMD_HAS_SPEC) != 0u)
                            {
                                if (const Spec *sp = Specs::get().at(m.slot)) padPx = static_cast<float>(sp->padPx);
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
                            ctx.qp, ci,
                            Render::s_glyphAtlasTex, Render::s_whiteTex, IsDirect ? ci : uk);
                        occGrid.cover_inner(ix0, iy0, ix1, iy1);
                    }
                    else
                    {
                        s_earlyzVisTransMask[uk >> 6u] |= (1ULL << (uk & 63u));
                        ++transparentCount;
                    }
                }
            }
            flush_batch_pass(Render::s_whiteTex);

            // PHASE 2: SURVIVING VISIBLE TRANSPARENT BACK-TO-FRONT (pop_lsb + GPU HI-Z!)
            if (transparentCount > 0u)
            {
                g_gpuState.set_blend<true>();
                g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                g_gpuState.set_depth_write<false>();
                begin_batch_pass<false>(ctx.width, ctx.height, invMaxZ);
                for (u32 w = 0u; w < visWords; ++w)
                {
                    u64 bits = s_earlyzVisTransMask[w];
                    const u32 base = w << 6u;
                    while (bits != 0ULL)
                    {
                        const u32 uk = base + static_cast<u32>(__builtin_ctzll(bits));
                        bits &= (bits - 1ULL);
                        const u32 ci = IsDirect ? (startIdx + uk) : spanCmdIdx[uk];
                        push_render_command<Caps>(
                            ctx.qp, ci,
                            Render::s_glyphAtlasTex, Render::s_whiteTex, IsDirect ? ci : uk);
                    }
                }
                flush_batch_pass(Render::s_whiteTex);
            }

            g_gpuState.set_depth_test<false>();
            g_gpuState.set_depth_write<true>();
            g_gpuState.discard_depth_attachment(ctx.primaryFbo);
        }

        // Cold-Split Z-Ordered Central Projection Span Executor (ONLY instantiated when Caps & RENDER_CAP_SPEC,
        // ONLY entered when streamCapsMask & QCMD_HAS_PROJ -> 0 overhead on non-projected frames!)
        [[gnu::noinline]] static void execute_projected_span(
            Span<timeline::runtime::RenderPass> span,
            const PassContext &ctx
        ) noexcept
        {
#if defined(STOCKCUT_HAS_GLES3)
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
                u8    layerMode;   // 0=UnifiedPlane, 1=BehindSelf, 2=InFront
                u8    blitCaptured;// 1=real object also blits capRt (avoids double-render of text/surface/filter!)
                u16   slot;
            };
            static MultiArray<u32[], 64>     s_projCmdList{};
            static MultiArray<ProjRec[], 32> s_projRecs{};

            // 1. Collect span command indices in exact ascending Z-order (unbounded dynamic arena)
            u32 listCount = 0u;
            auto pushCmd = [&](u32 ci) noexcept {
                if (listCount >= s_projCmdList.capacity()) [[unlikely]] {
                    s_projCmdList.ensure_zeroed(listCount + 64u);
                }
                s_projCmdList[listCount++] = ci;
            };
            if (__builtin_expect(ctx.slotCmdBuckets == nullptr, 1))
            {
                const u32 n = ctx.commandCount;
                u32 ci = 0u;
                if constexpr (!Scissored)
                {
                    if (ctx.rootFoldedIntoClear && n > 0u) ci = 1u;
                }
                for (; ci < n; ++ci) pushCmd(ci);
            }
            else
            {
                if constexpr (!Scissored)
                {
                    if (!ctx.rootFoldedIntoClear && s_targetStack.empty() &&
                        span.begin() == (ctx.plan.passes.data() + 1) &&
                        ctx.commandCount > 0u && ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                    {
                        pushCmd(0u);
                    }
                }
                for (const timeline::runtime::RenderPass *p = span.begin(), *const end = span.end(); p != end; ++p)
                {
                    ctx.slotCmdBuckets->for_each_in_slot<true>(p->slot, [&](u32 cIdx) { pushCmd(cIdx); });
                }
            }
            if (listCount == 0u) return;

            const float stageW = static_cast<float>(ctx.width);
            const float stageH = static_cast<float>(ctx.height);
            const auto& specs  = Specs::get();
            const Position<>* curPos = timeline_position_get_instance();
            u32 projCount = 0u;
            u32 firstUnifiedPos = INVALID_U32;
            bool hasInFront = false;

            // 2. Identify projected commands + capture true full-resolution bitmaps ONCE per complex object
            for (u32 k = 0u; k < listCount; ++k)
            {
                const u32 ci = s_projCmdList[k];
                const QuadMeta m = ctx.qp.meta[ci];
                const Vec4f r4 = ctx.qp.rect4[ci];
                if (m.visible == 0u || r4.z <= 0.0f || r4.w <= 0.0f) continue;
                const u8 fl = ctx.qp.flags[ci];
                if ((fl & QCMD_HAS_SPEC) == 0u) continue;
                const Spec* sp = specs.at(m.slot);
                if (!sp || !sp->has_project() || (sp->flags & spec_f::CANCEL) != 0u) continue;

                effect_registry::Proj proj;
                if (!read_surface_proj(*sp, stageW, stageH, ctx.scaleX, ctx.scaleY, proj)) continue;

                if (projCount >= s_projRecs.capacity()) [[unlikely]] {
                    s_projRecs.ensure_zeroed(projCount + 16u);
                }
                ProjRec& rec = s_projRecs[projCount];
                rec.listPos   = k;
                rec.cmdIdx    = ci;
                rec.capRtIdx  = INVALID_U32;
                rec.proj      = proj;
                rec.layerMode = proj.layerMode;
                rec.slot      = m.slot;

                const u32 texId = ctx.qp.texIds[ci];
                const bool isPlainTex = (m.renderMode == QUAD_MODE_TEXTURE) && (texId != 0u) &&
                                        ((fl & (QCMD_HAS_SURFACE | QCMD_HAS_UNITS)) == 0u) &&
                                        !sp->has_shader();
                const bool isPlainColor = (m.renderMode == QUAD_MODE_COLOR) &&
                                          ((fl & (QCMD_HAS_SURFACE | QCMD_HAS_UNITS)) == 0u) &&
                                          !sp->has_shader();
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
                    const PassRenderTarget& prt = s_groupRtPool[rtIdx];
                    g_gpuState.bind_framebuffer(prt.fbo, 4u, 4u);
                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<false>();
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
                    float padPx = static_cast<float>(sp->padPx);
                    if ((fl & QCMD_HAS_SURFACE) != 0u && curPos)
                    {
                        if (const Surface* sf = curPos->find_surface(m.slot))
                        {
                            float pL = 0.0f, pT = 0.0f, pR = 0.0f, pB = 0.0f;
                            compute_surface_shadow_pad(*sf, pL, pT, pR, pB);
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
                            if (const auto* fs = txt::FlowArena::instance().get_slot(m.slot))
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
                            const GlyphRun& run = s_glyphCachePtr[m.glyphSlot];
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
                    const PassRenderTarget& prt = s_groupRtPool[rtIdx];
                    RenderSurfaceFrame capFrame{};
                    capFrame.fbo[0]   = prt.fbo;
                    capFrame.tex[0]   = prt.tex;
                    capFrame.rtIdx[0] = rtIdx;
                    capFrame.width    = capW;
                    capFrame.height   = capH;
                    capFrame.originX  = capX;
                    capFrame.originY  = capY;
                    s_targetStack.push(capFrame);

                    g_gpuState.bind_texture<0>(0);
                    for (u32 du = 0u; du < MAX_DYN_TEX_SLOTS; ++du)
                    {
                        g_gpuState.bind_texture_dynamic(4u + du, Render::s_whiteTex);
                    }
                    g_gpuState.bind_framebuffer(prt.fbo, capW, capH);
                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    g_gpuState.set_blend<true>();
                    g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(capW, capH, 0.0f);

                    if (isText)
                    {
                        push_render_command<Caps>(ctx.qp, ci, Render::s_glyphAtlasTex, Render::s_whiteTex);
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
                        push_render_command<Caps>(tmpQp, 0u, Render::s_glyphAtlasTex, Render::s_whiteTex);
                        rec.srcRect  = Vec4f{ capX, capY, static_cast<float>(capW), static_cast<float>(capH) };
                        rec.srcXform = xf;
                    }
                    flush_batch_pass(Render::s_whiteTex);
                    (void)s_targetStack.pop();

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
            g_gpuState.bind_framebuffer(ctx.primaryFbo, ctx.width, ctx.height);
            if constexpr (Scissored)
            {
                g_gpuState.set_scissor<true>();
                glScissor(static_cast<GLint>(ctx.frameDirty.scissorX),
                          static_cast<GLint>(ctx.frameDirty.scissorY),
                          static_cast<GLsizei>(ctx.frameDirty.scissorW),
                          static_cast<GLsizei>(ctx.frameDirty.scissorH));
            }
            else
            {
                g_gpuState.set_scissor<false>();
            }
            g_gpuState.set_depth_test<false>();
            g_gpuState.set_blend<true>();
            g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);

            auto emitProjectionRec = [&](const ProjRec& rec) noexcept {
                if (const Spec* sp = specs.at(rec.slot))
                {
                    execute_item_proj_spec(
                        *sp, rec.slot, rec.bitmapTex, rec.proj,
                        rec.projRect, rec.projXform, rec.srcAlpha, Render::s_whiteTex);
                }
            };

            u32 projCursor = 0u;
            for (u32 k = 0u; k < listCount; ++k)
            {
                // Unified Projection Plane (mode == 0, B >= 0): drawn right ABOVE prior backgrounds and BELOW
                // all projected objects, strictly preserving ascending Z-order across all projected objects!
                if (k == firstUnifiedPos)
                {
                    flush_batch_pass(Render::s_whiteTex);
                    for (u32 pi = 0u; pi < projCount; ++pi)
                    {
                        if (s_projRecs[pi].layerMode == 0u) emitProjectionRec(s_projRecs[pi]);
                    }
                    g_gpuState.set_blend<true>();
                    g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);
                }

                const ProjRec* curRec = nullptr;
                if (projCursor < projCount && s_projRecs[projCursor].listPos == k)
                {
                    curRec = &s_projRecs[projCursor++];
                    if (curRec->layerMode == 1u)
                    {
                        // BehindSelf mode: emit this object's projection immediately behind itself
                        flush_batch_pass(Render::s_whiteTex);
                        emitProjectionRec(*curRec);
                        g_gpuState.set_blend<true>();
                        g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                        begin_batch_pass<false>(ctx.width, ctx.height, 0.0f);
                    }
                }

                // Draw real object in exact ascending Z-order (reuse captured bitmap directly -> 0 double-render!)
                if (curRec && curRec->blitCaptured != 0u)
                {
                    const Spec* sp = specs.at(curRec->slot);
                    const bool hwB = (sp != nullptr) && sp->hw_blend();
                    if (hwB) apply_blend(sp->blend(), Render::s_whiteTex);
                    push_batch_quad(
                        curRec->srcRect.x, curRec->srcRect.y, curRec->srcRect.z, curRec->srcRect.w,
                        curRec->srcXform.x, curRec->srcXform.y, curRec->srcXform.z,
                        1.0f, 1.0f, 1.0f, 1.0f,
                        curRec->bitmapTex, static_cast<float>(QUAD_MODE_TEXTURE), 0u,
                        0.0f, 1.0f, 1.0f, 0.0f,
                        Render::s_whiteTex);
                    if (hwB) apply_blend(Blend::Normal, Render::s_whiteTex);
                }
                else
                {
                    push_render_command<Caps>(ctx.qp, s_projCmdList[k], Render::s_glyphAtlasTex, Render::s_whiteTex);
                }
            }
            flush_batch_pass(Render::s_whiteTex);

            // Front Projection Plane (B < 0 or layerMode == 2): drawn in exact ascending Z-order ON TOP
            if (hasInFront)
            {
                for (u32 pi = 0u; pi < projCount; ++pi)
                {
                    if (s_projRecs[pi].layerMode == 2u) emitProjectionRec(s_projRecs[pi]);
                }
            }

            // 4. Release pooled full-res capture RTs
            for (u32 pi = 0u; pi < projCount; ++pi)
            {
                if (s_projRecs[pi].capRtIdx != INVALID_U32) release_group_rt(s_projRecs[pi].capRtIdx);
            }
#else
            (void)span; (void)ctx;
#endif
        }

        static inline void execute_span(Span<timeline::runtime::RenderPass> span, const PassContext &ctx) noexcept
        {
            if constexpr ((Caps & RENDER_CAP_SPEC) != 0u)
            {
                if (__builtin_expect((ctx.streamCapsMask & QCMD_HAS_PROJ) != 0u, 0))
                {
                    execute_projected_span(span, ctx);
                    return;
                }
            }
            g_gpuState.bind_framebuffer(ctx.primaryFbo, ctx.width, ctx.height);
            if constexpr (Scissored)
            {
                g_gpuState.set_scissor<true>();
                glScissor(static_cast<GLint>(ctx.frameDirty.scissorX),
                          static_cast<GLint>(ctx.frameDirty.scissorY),
                          static_cast<GLsizei>(ctx.frameDirty.scissorW),
                          static_cast<GLsizei>(ctx.frameDirty.scissorH));
            }
            else
            {
                g_gpuState.set_scissor<false>();
            }

            if constexpr (!Scissored)
            {
                if (ctx.useEarlyZ)
                {
                    if (__builtin_expect(ctx.slotCmdBuckets == nullptr, 1))
                    {
                        const u32 startIdx = ctx.rootFoldedIntoClear ? 1u : 0u;
                        const u32 n = ctx.commandCount;
                        if (n > startIdx) execute_earlyz_hiz_pass<true>(ctx, startIdx, n - startIdx, nullptr);
                        return;
                    }
                    if (s_earlyzSpanCmdIdx.capacity() < ctx.commandCount + 1u) [[unlikely]] {
                        s_earlyzSpanCmdIdx.ensure_zeroed(ctx.commandCount + 1u);
                    }
                    u32 spanN = 0u;
                    if (!ctx.rootFoldedIntoClear &&
                        span.begin() == (ctx.plan.passes.data() + 1) &&
                        ctx.commandCount > 0u &&
                        ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                    {
                        s_earlyzSpanCmdIdx[spanN++] = 0u;
                    }
                    for (const timeline::runtime::RenderPass *p = span.begin(), *const end = span.end(); p != end; ++p)
                    {
                        ctx.slotCmdBuckets->for_each_in_slot<true>(p->slot, [&](u32 cIdx) {
                            s_earlyzSpanCmdIdx[spanN++] = cIdx;
                        });
                    }
                    execute_earlyz_hiz_pass<false>(ctx, 0u, spanN, s_earlyzSpanCmdIdx.data());
                    return;
                }
            }

            g_gpuState.set_depth_test<false>();
            g_gpuState.set_blend<true>();
            g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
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
                for (; ci < n; ++ci)
                {
                    if constexpr (Scissored)
                    {
                        const u16 s = ctx.qp.meta[ci].slot;
                        if (s != ROOT_SLOT_SENTINEL && !ctx.frameDirty.is_slot_dirty(s))
                            continue;
                    }
                    push_render_command<Caps>(ctx.qp, ci, Render::s_glyphAtlasTex, Render::s_whiteTex);
                }
            }
            else
            {
                if constexpr (!Scissored)
                {
                    if (!ctx.rootFoldedIntoClear &&
                        s_targetStack.empty() &&
                        span.begin() == (ctx.plan.passes.data() + 1) &&
                        ctx.commandCount > 0u &&
                        ctx.qp.meta[0].slot == ROOT_SLOT_SENTINEL)
                    {
                        push_render_command<Caps>(ctx.qp, 0u, Render::s_glyphAtlasTex, Render::s_whiteTex);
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
                        push_render_command<Caps>(ctx.qp, cIdx, Render::s_glyphAtlasTex, Render::s_whiteTex);
                    });
                }
            }

            flush_batch_pass(Render::s_whiteTex);
        }
    };

    template <bool Scissored, u32 ContractFlags>
    static inline void dispatch_direct_draw_span(Span<timeline::runtime::RenderPass> span, const PassContext &ctx) noexcept
    {
        using DirectSpanFn = void (*)(Span<timeline::runtime::RenderPass>, const PassContext &) noexcept;
        static constexpr MultiArray<DirectSpanFn, 8> kLut = {{
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 0u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 1u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 2u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 3u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 4u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 5u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 6u>>::execute_span,
            &PassExecutor<DirectDrawSpanPolicy<Scissored, ContractFlags, 7u>>::execute_span
        }};
        kLut[stream_caps_to_render_caps(ctx.streamCapsMask)](span, ctx);
    }

    // 3. OffscreenDrawPolicy: DrawLayer vẽ vào FBO phụ
    template <>
    struct PassExecutor<OffscreenDrawPolicy>
    {
        static inline void execute(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            PassRenderTarget *outTarget = bind_pass_target(pass.outputTarget, pass.width, pass.height, Render::s_sceneFbo);
            (void)outTarget;
            g_gpuState.set_scissor<false>();
            g_gpuState.set_depth_test<false>();
            g_gpuState.set_blend<false>();
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            g_gpuState.set_blend<true>();
            g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            begin_batch_pass<false>(pass.width, pass.height, 0.0f);
            assert(ctx.slotCmdBuckets != nullptr);
            const PushCmdFn pushFn = kPushCmdLut[stream_caps_to_render_caps(ctx.streamCapsMask)];
            ctx.slotCmdBuckets->for_each_in_slot<true>(pass.slot, [&](u32 cIdx) {
                pushFn(ctx.qp, cIdx, Render::s_glyphAtlasTex, Render::s_whiteTex, 0u);
            });
            flush_batch_pass(Render::s_whiteTex);
        }
    };

    // 4. CopyPassPolicy<PremultipliedBlend>: Hợp nhất Downsample (false), CopyScene (false) & CompositeBlur/Glow (true)
    template <bool PremultipliedBlend>
    struct PassExecutor<CopyPassPolicy<PremultipliedBlend>>
    {
        static inline void execute(const timeline::runtime::RenderPass &pass, const PassContext &) noexcept
        {
            GLuint inTex = 0;
            PassRenderTarget *outTarget = begin_fullscreen_pass(pass, inTex);
            if constexpr (PremultipliedBlend)
            {
                g_gpuState.set_blend<true>();
                g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            }
            g_gpuState.use_program(Render::s_copyProgram);
            g_gpuState.bind_texture<0>(inTex);
            finish_fullscreen_pass(outTarget);
        }
    };

    // 5. BlurPassPolicy<IsVertical>: Linear-Tap Bilinear Gaussian (2x fewer texture fetches + H->V uniform cache!)
    static u32   s_lastBlurW        = 0u;
    static u32   s_lastBlurH        = 0u;
    static u8    s_lastBlurRawTaps  = 0xFFu;
    static float s_lastBlurW0       = -1.0f;
    static float s_lastBlurW1       = -1.0f;
    template <bool IsVertical>
    struct PassExecutor<BlurPassPolicy<IsVertical>>
    {
        static inline void execute(const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
        {
            GLuint inTex = 0;
            PassRenderTarget *outTarget = begin_fullscreen_pass(pass, inTex);
            g_gpuState.use_program(Render::s_blurProgram);
            g_gpuState.bind_texture<0>(inTex);
            const u32 kIdx = static_cast<u32>(pass.kernelIndex) & (timeline::runtime::RUNTIME_TIMELINE_CAPACITY - 1u);
            const timeline::runtime::BlurKernel &k = ctx.plan.kernels[kIdx];
            const u8 clampedTaps = static_cast<u8>(k.tapCount <= timeline::runtime::RUNTIME_BLUR_TAP_CAPACITY ? k.tapCount : timeline::runtime::RUNTIME_BLUR_TAP_CAPACITY);
            const float w0 = k.weights[0];
            const float w1 = (clampedTaps >= 1u) ? k.weights[1] : 0.0f;

            if (s_lastBlurW != pass.width || s_lastBlurH != pass.height)
            {
                glUniform2f(s_locBlurTexel, 1.0f / static_cast<float>(pass.width), 1.0f / static_cast<float>(pass.height));
                s_lastBlurW = pass.width;
                s_lastBlurH = pass.height;
            }
            if constexpr (IsVertical)
                glUniform2f(s_locBlurDir, 0.0f, 1.0f);
            else
                glUniform2f(s_locBlurDir, 1.0f, 0.0f);

            if (s_lastBlurRawTaps != clampedTaps || s_lastBlurW0 != w0 || s_lastBlurW1 != w1)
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
                    const float wt1 = k.weights[t];
                    if (t + 1 <= rawTaps)
                    {
                        const float wt2 = k.weights[t + 1];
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
                glUniform1i(s_locBlurTapCount, outTaps);
                glUniform1fv(s_locBlurWeights, outTaps + 1, linW.data());
                if (s_locBlurOffsets >= 0)
                    glUniform1fv(s_locBlurOffsets, outTaps + 1, linOff.data());
                s_lastBlurRawTaps = clampedTaps;
                s_lastBlurW0 = w0;
                s_lastBlurW1 = w1;
            }
            finish_fullscreen_pass(outTarget);
        }
    };

    // Điều phối đơn lẻ bằng MultiArray LUT (9 live pass kinds 0..8; FuseFxChain & BloomPyramid chạy semantic fast-path!)
    using SinglePassExecFn = void (*)(const timeline::runtime::RenderPass &, const PassContext &) noexcept;
    constexpr u32 SINGLE_PASS_KIND_COUNT = 9u;
    static_assert(static_cast<u32>(timeline::runtime::RuntimePassKind::CopyScene) == 8u &&
                  static_cast<u32>(timeline::runtime::RuntimePassKind::FuseFxChain) == 9u &&
                  static_cast<u32>(timeline::runtime::RuntimePassKind::BloomPyramid) == 10u,
                  "kSinglePassExecLut indices must match RuntimePassKind 0..8");
    inline constexpr MultiArray<SinglePassExecFn, SINGLE_PASS_KIND_COUNT> kSinglePassExecLut = {{
        &PassExecutor<ClearPassPolicy<>>::execute,
        &PassExecutor<OffscreenDrawPolicy>::execute,
        &PassExecutor<CopyPassPolicy<false>>::execute,
        &PassExecutor<BlurPassPolicy<false>>::execute,
        &PassExecutor<BlurPassPolicy<true>>::execute,
        &PassExecutor<CopyPassPolicy<true>>::execute,
        &PassExecutor<CopyPassPolicy<true>>::execute,
        &PassExecutor<CopyPassPolicy<true>>::execute,
        &PassExecutor<CopyPassPolicy<false>>::execute,
    }};

    static inline void dispatch_single_pass(u32 safeKind, const timeline::runtime::RenderPass &pass, const PassContext &ctx) noexcept
    {
        assert(safeKind < SINGLE_PASS_KIND_COUNT);
        kSinglePassExecLut[safeKind](pass, ctx);
    }
#endif // defined(STOCKCUT_HAS_GLES3)

    // ------------------------------------------------------------------------
    // HỢP ĐỒNG THỰC THI PHẦN CỨNG THỐNG NHẤT (UNIFIED TEMPLATE CONTRACT POLICY)
    // Phân nhánh 100% tại Compile-Time qua if constexpr trên FrameContractFlag
    // ------------------------------------------------------------------------
    bool Render::execute_bloom_pass(
        const timeline::runtime::RenderPass *p,
        const timeline::runtime::Frame<> &plan,
        const PassContext &execCtx,
        u8 &liveSceneTarget,
        bool canDirectScanout,
        Telemetry &telem) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        const u32 passW = s_targetStack.empty() ? p->width : execCtx.width;
        const u32 passH = s_targetStack.empty() ? p->height : execCtx.height;
        const u32 opIdx = timeline::runtime::bloom_pass_op_idx(p->kernelIndex);
        const u32 levelCount = timeline::runtime::bloom_pass_level_count(p->kernelIndex);
        const bool useColor = timeline::runtime::bloom_pass_use_color(p->kernelIndex);
        assert(opIdx < plan.bloomOpCount && levelCount >= 1u && levelCount <= timeline::runtime::RUNTIME_MAX_DOWNSAMPLE_LEVELS);
        const timeline::runtime::BloomOp &bop = plan.bloomOps[opIdx];
        const bool isCompTail = canDirectScanout &&
                                s_targetStack.empty() &&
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
                PassExecutor<CopyPassPolicy<false>>::execute(copyPass, execCtx);
                baseId = copyDst;
            }
        }

        const GLuint baseTex = resolve_source_tex(baseId, s_sceneTex);
        u32 bw = passW, bh = passH;
        resolve_target_size(baseId, passW, passH, bw, bh);

        GLuint finalBloomFbo = 0u;
        if (isCompTail)
        {
            finalBloomFbo = 0u;
            s_lastFrameDirectToScreen = true;
            s_sceneFboValid = false;
        }
        else
        {
            (void)bind_pass_target<false>(dstId, passW, passH, s_sceneFbo);
            finalBloomFbo = active_surface_fbo(dstId, s_sceneFbo);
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

    void Render::execute_fuse_epoch_loop(
        const effect::Plan &fplan,
        u8 firstInTarget,
        u8 finalOutTarget,
        u32 passW,
        u32 passH,
        bool isTailToScreen,
        const PassContext &execCtx,
        Telemetry &telem,
        u8 &liveSceneTarget) noexcept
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
                inTex = resolve_source_tex(synthPass.inputTarget, Render::get_scene_tex_id());
                g_gpuState.bind_framebuffer(0u, synthPass.width, synthPass.height);
                g_gpuState.set_scissor<false>();
                g_gpuState.set_blend<false>();
                g_gpuState.set_depth_test<false>();
                g_gpuState.bind_vao(Render::get_quad_vao());
                s_lastFrameDirectToScreen = true;
                s_sceneFboValid = false;
                telem.directScreenCount++;
            }
            else
            {
                outTarget = begin_fullscreen_pass<false>(synthPass, inTex);
            }
            effect::fuse_run(fplan, ep, inTex, nullptr);
            finish_fullscreen_pass(outTarget);
            if (ep.isGeomBarrier != 0u)
            {
                g_gpuState.bind_texture<3>(0);
                g_gpuState.bind_texture<2>(0);
                g_gpuState.bind_texture<1>(0);
            }
            g_gpuState.bind_texture<0>(0);
            curTarget = dstTarget;
        }
        if (!s_lastFrameDirectToScreen)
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
                PassExecutor<CopyPassPolicy<false>>::execute(copyPass, execCtx);
                g_gpuState.bind_texture<0>(0);
            }
        }
#else
        (void)fplan; (void)firstInTarget; (void)finalOutTarget; (void)passW; (void)passH;
        (void)isTailToScreen; (void)execCtx; (void)telem; (void)liveSceneTarget;
#endif
    }

    template <u32 ContractFlags>
    u32 Render::execute_policy(
        u32 width, u32 height, u32 commandCount,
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

        const u64 frameVramBytes = static_cast<u64>(width) * static_cast<u64>(height) * 4ULL;
        const bool allowFullFrameTT = (frameVramBytes <= kGpuSurfaceTTMaxFrameBytes);
        s_lastFrameDirectToScreen = false;

        if constexpr (kCanFullTT)
        {
            if (allowFullFrameTT && kParam != 0ULL)
            {
                cache::Entry<cache::GpuSurface> *hit = s_gpuSurfaceTT.probe_if_direct(kParam, [&](const cache::GpuSurface &s) {
                    return s.matches(width, height);
                });
                if (hit != nullptr)
                {
                    ensure_scene_fbo_color(s_sceneFbo, s_sceneTex, s_sceneDepthRbo, s_sceneW, s_sceneH, width, height);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, hit->payload.fbo);
                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_sceneFbo);
                    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    g_gpuState.invalidate_fbo();
                    s_cachedFboForScissor = hit->payload.fbo;
                    s_sceneFboValid = true;
                    telem.ttHits++;
                    telem.renderMode = TELEMETRY_MODE_TT_HIT;
                    return commandCount;
                }
            }
        }

        if constexpr (kIsReuse)
        {
            sharedRender.record_transfer<StateTransferPolicy::ZeroTransfer>(0u);
            telem.renderMode = TELEMETRY_MODE_NONE;
            telem.noneCount++;
            telem.ttMisses += static_cast<u32>(kParam != 0ULL);
            return commandCount;
        }
        else if constexpr (kIsScissored)
        {
            sync_tex_array_mipmaps();
            sharedRender.record_transfer<StateTransferPolicy::PartialTransfer>(
                commandCount * kQuadSoaStrideBytes);
            telem.renderMode = TELEMETRY_MODE_DIRTY;
            telem.dirtyCount++;
            telem.dirtyN = frameDirty.dirty_tiles_bb().popcount();
            telem.dirtyAreaPx = static_cast<u32>(frameDirty.scissorW * frameDirty.scissorH);
            telem.ttMisses += static_cast<u32>(kParam != 0ULL);

            ensure_scene_fbo_color(s_sceneFbo, s_sceneTex, s_sceneDepthRbo, s_sceneW, s_sceneH, width, height);
            g_gpuState.bind_framebuffer(s_sceneFbo, width, height);
            if (s_cachedFboForScissor != 0)
            {
                glBindFramebuffer(GL_READ_FRAMEBUFFER, s_cachedFboForScissor);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_sceneFbo);
                glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                s_cachedFboForScissor = 0;
                g_gpuState.invalidate_fbo();
            }

            g_gpuState.set_scissor<true>();
            glScissor(static_cast<GLint>(frameDirty.scissorX),
                      static_cast<GLint>(frameDirty.scissorY),
                      static_cast<GLsizei>(frameDirty.scissorW),
                      static_cast<GLsizei>(frameDirty.scissorH));
            g_gpuState.set_blend<false>();
            glClearColor(bgR, bgG, bgB, bgA);
            glClear(GL_COLOR_BUFFER_BIT);

            const PassContext execCtx{
                width, height, commandCount,
                plan, frameDirty,
                bgR, bgG, bgB, bgA,
                nullptr, qp,
                s_sceneFbo,
                bgR, bgG, bgB, bgA,
                false, false, false,
                streamCapsMask,
                1.0f, 1.0f
            };
            dispatch_direct_draw_span<true, ContractFlags>(
                Span(plan.passes.data(), plan.passCount), execCtx
            );
            g_gpuState.set_scissor<false>();
            return commandCount;
        }
        else
        {
            sync_tex_array_mipmaps();
            sharedRender.record_transfer<StateTransferPolicy::FullTransfer>(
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
            const u32 rawStaticPrefix = (!hasGroupPasses && kAllowPrefix && allowFullFrameTT && plan.passCount > 0u)
                ? s_zobristPyramid.static_draw_prefix_count() : 0u;
            const u32 staticPrefixCount =
                (rawStaticPrefix >= 4u && (s_activeJitArm == render::JIT_ARM_PREFIX_TT || s_activeRegimeSig == 0ULL))
                ? rawStaticPrefix : 0u;
            const bool needSlotBuckets = hasOffscreenPasses || (staticPrefixCount > 0u);
            const bool canDirectScanout = s_allowDirectToScreen && (!kStoreFullTT || !allowFullFrameTT);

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

            // ================================================================
            // UNIFIED SINGLE-PASS ZERO-FBO PULL-COMPOSITOR (UFE — 1 DRAW CALL!)
            // Hardware-Physics Cost Model:
            //   - With stage Post-FX (canDirectPull): eliminates a full-screen FBO round-trip
            //     (16.6 MB @ 1080p / 66.4 MB @ 4K) -> wins when rawLayerSpan <= 16.
            //   - Without stage Post-FX: DIRECT Hardware Rasterizer already writes straight to fbo=0
            //     with GL_TEXTURE_2D_ARRAY + Early-Z -> UFE_PULL only wins on massive opaque overdraw
            //     (>= 2.5x viewport coverage) where Front-to-Back Early-Alpha Stop beats rasterization!
            // ================================================================
            const u32 firstLayerIdx = rootFolded ? 1u : 0u;
            const u32 rawLayerSpan = (commandCount > firstLayerIdx) ? (commandCount - firstLayerIdx) : 0u;
            const bool jitWantsPull = (s_activeJitArm == render::JIT_ARM_UFE_PULL) || (s_activeRegimeSig == 0ULL);
            if (!hasGroupPasses && jitWantsPull && canDirectScanout && staticPrefixCount == 0u &&
                ((streamCapsMask & (QCMD_HAS_UNITS | QCMD_NO_PULL)) == 0u) &&
                rawLayerSpan <= 16u &&
                (!hasOffscreenPasses ||
                 (plan.passCount >= 2u &&
                  plan.passes[0].kind == timeline::runtime::RuntimePassKind::ClearScene &&
                  plan.passes[0].outputTarget == 0u)))
            {
                bool pullBeneficial = hasOffscreenPasses || (s_activeJitArm == render::JIT_ARM_UFE_PULL);
                if (!pullBeneficial && ((streamCapsMask & QCMD_OPAQUE) != 0u) && rawLayerSpan >= 4u)
                {
                    float opaqueArea = 0.0f;
                    for (u32 ci = firstLayerIdx; ci < commandCount; ++ci)
                    {
                        if ((qp.flags[ci] & QCMD_OPAQUE) != 0u)
                        {
                            opaqueArea += qp.rect4[ci].z * qp.rect4[ci].w;
                        }
                    }
                    pullBeneficial = (opaqueArea >= static_cast<float>(width) * static_cast<float>(height) * 2.5f);
                }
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
                            auto &planRcu = effect::plan_rcu();
                            planRcu.staging().compile_or_patch(
                                planRcu.read(), plan.stageFxCalls.data() + fxBegin, fxLen,
                                width, height, effect_algebra::TileSum::full_active());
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
                                s_whiteTex, telem))
                        {
                            s_lastFrameDirectToScreen = true;
                            s_sceneFboValid = false;
                            s_executedJitArm = render::JIT_ARM_UFE_PULL;
                            telem.directScreenCount++;
                            if (kParam != 0ULL) telem.ttMisses++;
                            return commandCount;
                        }
                    }
                }
            }

            // Direct-to-Screen Bypass for ALL Animated Resolutions (1080p, 1440p, 4K) when no Post-FX:
            // Eliminates entire s_sceneFbo draw + fullscreen blit (saves 16.6 MB/frame @ 1080p, 66.4 MB/frame @ 4K!).
            // When paused, s_allowDirectToScreen==false forces 1 clean render into s_sceneFbo -> SelectionTool & Zobrist 100% coherent!
            const bool directToScreen = canDirectScanout && (!hasOffscreenPasses) && (staticPrefixCount == 0u);
            if (!directToScreen)
            {
                ensure_scene_fbo_color(s_sceneFbo, s_sceneTex, s_sceneDepthRbo, s_sceneW, s_sceneH, width, height);
                s_sceneFboValid = true;
            }
            else
            {
                s_lastFrameDirectToScreen = true;
                s_sceneFboValid = false;
                telem.directScreenCount++;
            }

            // Overdraw-Gated Hardware Front-to-Back Early-Z + 128x64 SIMD128 SpatialOcclusionGrid:
            // Scans dense SoA u8 qp.flags[] (64 quads/CL) + Vec4f qp.rect4[] (4 quads/CL) — skips completely if 0 opaque!
            u32 opaqueNonRootCount = 0u;
            float opaqueAreaSum = 0.0f;
            float totalAreaSum  = 0.0f;
            bool hasFullCoverOpaque = false;
            const float screenArea = static_cast<float>(width) * static_cast<float>(height);
            if ((streamCapsMask & QCMD_OPAQUE) != 0u)
            {
                const u32 startIdx = rootFolded ? 1u : 0u;
                const float fullCoverThr = screenArea * 0.85f;
                for (u32 ci = startIdx; ci < commandCount; ++ci)
                {
                    const Vec4f r4 = qp.rect4[ci];
                    const float area = r4.z * r4.w;
                    totalAreaSum += area;
                    if ((qp.flags[ci] & QCMD_OPAQUE) != 0u)
                    {
                        ++opaqueNonRootCount;
                        opaqueAreaSum += area;
                        if (area >= fullCoverThr && ci > startIdx) hasFullCoverOpaque = true;
                    }
                }
            }
            const bool hasSpec = (streamCapsMask & QCMD_HAS_SPEC) != 0u;
            const bool heuristicEarlyZ =
                hasFullCoverOpaque ||
                (opaqueAreaSum > screenArea * 1.65f) ||
                (hasSpec && opaqueAreaSum >= screenArea * 0.75f && totalAreaSum >= screenArea * 2.40f);
            // OffscreenCanvas uses depth:false (saves 8.3 MB/frame D24S8 realloc on transferToImageBitmap),
            // so Hardware Early-Z runs strictly on offscreen s_sceneFbo where s_sceneDepthRbo is lazily attached.
            const bool useEarlyZ = (!directToScreen) &&
                                   (!hasGroupPasses) &&
                                   (opaqueNonRootCount >= 1u) &&
                                   (staticPrefixCount == 0u) &&
                                   ((s_activeRegimeSig != 0ULL)
                                        ? (s_activeJitArm == render::JIT_ARM_DIRECT_EARLY_Z)
                                        : heuristicEarlyZ);
            s_executedJitArm = (staticPrefixCount > 0u)
                ? render::JIT_ARM_PREFIX_TT
                : (useEarlyZ ? render::JIT_ARM_DIRECT_EARLY_Z : render::JIT_ARM_DIRECT_PAINTER);
            // Lazy s_sceneDepthRbo: allocated ONLY when offscreen s_sceneFbo actually uses Early-Z (saves 16.6 MB @ 4K!)
            if (!directToScreen && useEarlyZ)
            {
                ensure_scene_fbo_depth_attached(s_sceneFbo, s_sceneDepthRbo, width, height);
            }

            alignas(64) static BucketList<0, 0> slotCmdBuckets{};
            if (needSlotBuckets)
            {
                slotCmdBuckets.reset();
                const u32 minCi = rootFolded ? 1u : 0u;
                u32 maxSlotSeen = 0u;
                for (u32 ci = minCi; ci < commandCount; ++ci)
                {
                    const u32 s = qp.meta[ci].slot;
                    if (s != ROOT_SLOT_SENTINEL && s > maxSlotSeen) maxSlotSeen = s;
                }
                slotCmdBuckets.reserve(maxSlotSeen + 1u, commandCount);
                for (i32 cIdx = static_cast<i32>(commandCount) - 1; cIdx >= static_cast<i32>(minCi); --cIdx)
                {
                    const u32 s = qp.meta[cIdx].slot;
                    if (s != ROOT_SLOT_SENTINEL)
                    {
                        slotCmdBuckets.add<false>(s, static_cast<u32>(cIdx));
                    }
                }
            }

            const auto *posPtr = timeline_position_get_instance();
            const float stageScaleX = (posPtr && posPtr->stage_w() > 0.0f)
                ? (static_cast<float>(width) / posPtr->stage_w()) : 1.0f;
            const float stageScaleY = (posPtr && posPtr->stage_h() > 0.0f)
                ? (static_cast<float>(height) / posPtr->stage_h()) : 1.0f;

            PassContext execCtx{
                width, height, commandCount,
                plan, frameDirty,
                bgR, bgG, bgB, bgA,
                needSlotBuckets ? &slotCmdBuckets : nullptr,
                qp,
                directToScreen ? 0u : s_sceneFbo,
                clearR, clearG, clearB, clearA,
                rootFolded,
                useEarlyZ,
                canDirectScanout,
                streamCapsMask,
                stageScaleX,
                stageScaleY
            };

            // Visual-Only Bypass (plan.passCount == 0u): 0 stage FX passes -> direct ClearScene + single DirectDrawSpan!
            s_targetStack.clear();
            if (plan.passCount == 0u)
            {
                timeline::runtime::RenderPass primaryClear{};
                primaryClear.kind = timeline::runtime::RuntimePassKind::ClearScene;
                primaryClear.outputTarget = 0u;
                primaryClear.width = width;
                primaryClear.height = height;
                PassExecutor<ClearPassPolicy<ContractFlags>>::execute(primaryClear, execCtx);
                if (commandCount > 0u)
                {
                    dispatch_direct_draw_span<false, ContractFlags>(
                        Span<timeline::runtime::RenderPass>(nullptr, 0u), execCtx);
                }
                if constexpr (kStoreFullTT)
                {
                    if (allowFullFrameTT && kParam != 0ULL && s_sceneTex != 0)
                    {
                        cache::Entry<cache::GpuSurface> *slot = s_gpuSurfaceTT.allocate(kParam);
                        slot->payload.width = width;
                        slot->payload.height = height;
                        ensure_fbo_target(slot->payload.fbo, slot->payload.tex,
                                          slot->payload.width, slot->payload.height,
                                          width, height, GL_LINEAR);
                        glBindFramebuffer(GL_READ_FRAMEBUFFER, s_sceneFbo);
                        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slot->payload.fbo);
                        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        glBindFramebuffer(GL_FRAMEBUFFER, 0);
                        g_gpuState.invalidate_fbo();
                        slot->flags = cache::TT_FLAG_VALID;
                        s_gpuSurfaceTT.advance_generation();
                    }
                }
                if (kParam != 0ULL) telem.ttMisses++;
                return commandCount;
            }

            const timeline::runtime::RenderPass *p = plan.passes.data();
            bool prefixHit = false;

            if constexpr (kAllowPrefix)
            {
                const Key staticPrefixKey = s_zobristPyramid.static_draw_prefix_key();
                if (staticPrefixCount > 0u && staticPrefixKey != 0ULL)
                {
                    cache::Entry<cache::GpuSurface> *hit = s_gpuSurfaceTT.probe_if_direct(
                        staticPrefixKey,
                        [&](const cache::GpuSurface &s) { return s.matches(width, height); });
                    if (hit != nullptr)
                    {
                        glBindFramebuffer(GL_READ_FRAMEBUFFER, hit->payload.fbo);
                        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_sceneFbo);
                        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        glBindFramebuffer(GL_FRAMEBUFFER, s_sceneFbo);
                        g_gpuState.invalidate_fbo();
                        prefixHit = true;
                    }
                    else
                    {
                        PassExecutor<ClearPassPolicy<ContractFlags>>::execute(*p, execCtx);
                        dispatch_direct_draw_span<false, ContractFlags>(
                            Span(p + 1, staticPrefixCount), execCtx
                        );
                        cache::Entry<cache::GpuSurface> *slot = s_gpuSurfaceTT.allocate(staticPrefixKey);
                        slot->payload.width = width;
                        slot->payload.height = height;
                        ensure_fbo_target(slot->payload.fbo, slot->payload.tex,
                                          slot->payload.width, slot->payload.height,
                                          width, height, GL_LINEAR);
                        glBindFramebuffer(GL_READ_FRAMEBUFFER, s_sceneFbo);
                        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slot->payload.fbo);
                        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                        glBindFramebuffer(GL_FRAMEBUFFER, s_sceneFbo);
                        g_gpuState.invalidate_fbo();
                        slot->flags = cache::TT_FLAG_VALID;
                        s_gpuSurfaceTT.advance_generation();
                    }
                    p += 1u + staticPrefixCount;
                }
            }

            // Live Ping-Pong Surface Ownership (0 or 1): eliminates ALL redundant full-res CopyScene passes
            // between consecutive FuseFxChain / BloomPyramid / Blur stages (0 effect logic modified!).
            u8 liveSceneTarget = 0u;
            s_targetStack.clear();
            auto &scopes = timeline::project_scope_arena();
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
                // Strict Cold-Path Contract + SSOT s_targetStack (Stage FBOs never mutated!)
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
                            Render::s_whiteTex, telem);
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
                        !(s_zobristPyramid.taintedSlotsBB & scopes.memberBB[gid]).any() &&
                        (static_cast<u64>(rtW) * static_cast<u64>(rtH) * 4ULL <= kGpuSurfaceTTMaxFrameBytes);
                    const Key grpTtKey = canCacheGrpTT
                        ? hzobrist_mix64(ge.liveSubtreeKey ^
                                         (static_cast<Key>(s_mediaEpoch) * 0x9E3779B97F4A7C15ULL) ^
                                         (static_cast<Key>(gid + 1u) * 0xD6E8FEB86659FD93ULL) ^
                                         (static_cast<Key>(rtW) << 32) ^ static_cast<Key>(rtH))
                        : 0ULL;
                    if (canCacheGrpTT && grpTtKey != 0ULL)
                    {
                        cache::Entry<cache::GpuSurface> *hit = s_gpuSurfaceTT.probe_if_direct(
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
                    const auto &ra = s_groupRtPool[rtIdxA];
                    const auto &rb = s_groupRtPool[rtIdxB];
                    RenderSurfaceFrame frame{};
                    frame.ttKey         = grpTtKey;
                    frame.fbo[0]        = ra.fbo;
                    frame.fbo[1]        = rb.fbo;
                    frame.tex[0]        = ra.tex;
                    frame.tex[1]        = rb.tex;
                    frame.rtIdx[0]      = rtIdxA;
                    frame.rtIdx[1]      = rtIdxB;
                    frame.width         = rtW;
                    frame.height        = rtH;
                    frame.originX       = ge.worldAabb.x0;
                    frame.originY       = ge.worldAabb.y0;
                    frame.prevPrimary   = execCtx.primaryFbo;
                    frame.prevW         = execCtx.width;
                    frame.prevH         = execCtx.height;
                    frame.groupId       = gid;
                    frame.prevLiveIdx   = liveSceneTarget;
                    frame.shouldStoreTT = (canCacheGrpTT && grpTtKey != 0ULL) ? 1u : 0u;
                    s_targetStack.push(frame);

                    execCtx.primaryFbo = ra.fbo;
                    execCtx.width      = rtW;
                    execCtx.height     = rtH;
                    liveSceneTarget    = 0u;

                    g_gpuState.bind_framebuffer(ra.fbo, rtW, rtH);
                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<false>();
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    ++p;
                    continue;
                }

                if (p->kind == timeline::runtime::RuntimePassKind::EndGroup)
                {
                    assert(!s_targetStack.empty());
                    const RenderSurfaceFrame top = s_targetStack.pop();
                    const auto &gd = scopes.desc[top.groupId];
                    const auto &ge = scopes.eval[top.groupId];
                    const u32 rtW = top.width;
                    const u32 rtH = top.height;
                    GLuint groupTex = top.tex[liveSceneTarget & 1u];
                    u32 rtBVar = top.rtIdx[1];
                    groupTex = apply_group_own_fx(gd, groupTex, top.rtIdx[0], rtBVar, rtW, rtH, telem);

                    if (top.shouldStoreTT != 0u && top.ttKey != 0ULL && groupTex != 0u)
                    {
                        const GLuint srcFbo = (groupTex == top.tex[0]) ? top.fbo[0] : s_groupRtPool[rtBVar].fbo;
                        if (srcFbo != 0u)
                        {
                            cache::Entry<cache::GpuSurface> *ttSlot = s_gpuSurfaceTT.allocate(top.ttKey);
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
                            g_gpuState.invalidate_fbo();
                            ttSlot->flags = cache::TT_FLAG_VALID;
                            s_gpuSurfaceTT.advance_generation();
                        }
                    }

                    execCtx.primaryFbo = top.prevPrimary;
                    execCtx.width      = top.prevW;
                    execCtx.height     = top.prevH;
                    liveSceneTarget    = top.prevLiveIdx;

                    const GLuint parentDstFbo = active_surface_fbo(liveSceneTarget, execCtx.primaryFbo);
                    const Spec* grpProjSpec = (gd.ownerSlot != INVALID_U16) ? Specs::get().at(gd.ownerSlot) : nullptr;
                    const bool grpHasProj = (grpProjSpec != nullptr) && grpProjSpec->has_project() && (groupTex != 0u);
                    effect_registry::Proj grpProj;
                    Vec4f grpProjRect, grpProjXf;
                    bool grpProjValid = false;
                    if (grpHasProj)
                    {
                        if (read_surface_proj(*grpProjSpec, static_cast<float>(execCtx.width), static_cast<float>(execCtx.height),
                                              execCtx.scaleX, execCtx.scaleY, grpProj))
                        {
                            const float lcx = top.originX + static_cast<float>(rtW) * 0.5f;
                            const float lcy = top.originY + static_cast<float>(rtH) * 0.5f;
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
                        g_gpuState.bind_framebuffer(parentDstFbo, execCtx.width, execCtx.height);
                        g_gpuState.set_scissor<false>();
                        g_gpuState.set_depth_test<false>();
                        execute_item_proj_spec(*grpProjSpec, gd.ownerSlot, groupTex, grpProj, grpProjRect, grpProjXf, ge.worldOpacity, Render::s_whiteTex);
                    }
                    composite_group_texture(
                        groupTex, top.originX, top.originY, rtW, rtH,
                        gd, ge, parentDstFbo, execCtx.width, execCtx.height,
                        active_origin_x(), active_origin_y(), execCtx.scaleX, execCtx.scaleY);
                    if (grpProjValid && grpProj.layerMode == 2u)
                    {
                        g_gpuState.bind_framebuffer(parentDstFbo, execCtx.width, execCtx.height);
                        g_gpuState.set_scissor<false>();
                        g_gpuState.set_depth_test<false>();
                        execute_item_proj_spec(*grpProjSpec, gd.ownerSlot, groupTex, grpProj, grpProjRect, grpProjXf, ge.worldOpacity, Render::s_whiteTex);
                    }
                    release_group_rt(top.rtIdx[0]);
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
                        PassExecutor<CopyPassPolicy<false>>::execute(syncPass, execCtx);
                        g_gpuState.bind_texture<0>(0);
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
                    dispatch_direct_draw_span<false, ContractFlags>(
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
                    const u32 passW = s_targetStack.empty() ? p->width : execCtx.width;
                    const u32 passH = s_targetStack.empty() ? p->height : execCtx.height;
                    const u32 fxBegin = p->slot;
                    const u32 fxLen = static_cast<u32>(p->kernelIndex);
                    assert(fxBegin + fxLen <= plan.stageFxCount && fxLen > 0u);
                    const u8 firstInTarget = (p->inputTarget == 0u) ? liveSceneTarget : p->inputTarget;
                    const u8 finalOutTarget = p->outputTarget;

                    static u32 s_prewarmedRegimeGen = 0u;
                    const u32 liveRegGen = effect::regime_rcu().read().generation;
                    if (__builtin_expect(liveRegGen != s_prewarmedRegimeGen, 0))
                    {
                        // Non-blocking KHR_parallel_shader_compile Lookahead (eliminates 64ms synchronous hitch!)
                        s_frameJit.lookaheadCompiled += effect::fuse_step_lookahead_precompile(s_currentFrameNowMs, 1500.0, 2u);
                        s_prewarmedRegimeGen = liveRegGen;
                    }
                    auto& planRcu = effect::plan_rcu();
                    planRcu.staging().compile_or_patch(
                        planRcu.read(), plan.stageFxCalls.data() + fxBegin, fxLen,
                        passW, passH, effect_algebra::TileSum::full_active());
                    planRcu.publish();
                    const auto& fplan = planRcu.read();
                    telem.stageFxFusedCount++;
                    telem.cpuFoldedFxCount += fplan.totalCpuFolded;

                    // Track whether any non-barrier epoch has a proven TapeSpec ready for Tier-2 Constant Folding
                    bool anyEpochInvariant = false;
                    for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
                    {
                        if (fplan.epochs[ei].isGeomBarrier != 0u) continue;
                        if (effect::fuse_epoch_has_invariant_spec(fplan.epochs[ei]))
                        {
                            anyEpochInvariant = true;
                            break;
                        }
                    }
                    if (anyEpochInvariant) s_lastFrameHadInvariantTape = true;

                    // Tier-2 Hot-Regime Constant-Folding Specialization (Background Async Compile, 0ms VSync stall)
                    if (s_activeRegimeSig != 0ULL &&
                        (s_activeJitTier == render::JIT_TIER_QUEUED || s_activeJitTier == render::JIT_TIER_COMPILING))
                    {
                        if (auto* jitEntry = s_frameJit.find_entry(s_activeRegimeSig))
                        {
                            bool allReady = true;
                            bool anyTriggered = false;
                            for (u32 ei = 0u; ei < fplan.epochCount; ++ei)
                            {
                                if (fplan.epochs[ei].isGeomBarrier != 0u) continue;
                                if (!effect::fuse_is_tier2_ready(fplan.epochs[ei]))
                                {
                                    allReady = false;
                                    effect::fuse_request_tier2_async(fplan, fplan.epochs[ei]);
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
                                s_activeJitTier = render::JIT_TIER_HOT_SPEC;
                            }
                            else if (anyTriggered && jitEntry->tier2State == render::JIT_TIER_QUEUED)
                            {
                                jitEntry->tier2State = render::JIT_TIER_COMPILING;
                                s_activeJitTier = render::JIT_TIER_COMPILING;
                            }
                        }
                    }

                    u8 curTarget = firstInTarget;
                    const bool isTailToScreen = canDirectScanout &&
                                                s_targetStack.empty() &&
                                                ((p + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel) &&
                                                (finalOutTarget == 0u);

                    // PHA 3 (A1): L2-Resident Tiled Multi-Pass Ping-Pong (512x512 FBO pair = 2 MB inside GPU L2 Cache!):
                    // Governed by FrameJit (JIT_ARM_L2_TILED) + exact u_srcChunkClamp -> 0 garbage-pixel border bleed!
                    u16 l2HaloPx = 0u;
                    bool canL2Tile = s_targetStack.empty() &&
                                     (s_activeJitArm == render::JIT_ARM_L2_TILED || s_activeRegimeSig == 0ULL) &&
                                     (fplan.epochCount >= 3u ||
                                      (fplan.epochCount >= 2u && static_cast<u64>(passW) * static_cast<u64>(passH) >= 3840ULL * 2160ULL)) &&
                                     (static_cast<u64>(passW) * static_cast<u64>(passH) * 4ULL > limits::Spatial::CHUNK_GPU_L2_BYTES);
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
                        static ChunkGrid<256> s_l2Grid{};
                        constexpr u32 kBudget = (kL2TileDim - 64u) * (kL2TileDim - 64u) * 2u * 4u;
                        if (s_l2Grid.fullW != p->width || s_l2Grid.fullH != p->height || s_l2Grid.haloPx != l2HaloPx)
                        {
                            s_l2Grid.compute(p->width, p->height, l2HaloPx, kBudget, 2u, 4u, kL2TileDim);
                        }
                        if (s_l2Grid.chunkCount > 1u && s_l2Grid.maxHaloW <= kL2TileDim && s_l2Grid.maxHaloH <= kL2TileDim)
                        {
                            const u32 tileBufW = s_l2Grid.maxHaloW;
                            const u32 tileBufH = s_l2Grid.maxHaloH;
                            ensure_l2_tile_fbos(tileBufW, tileBufH);
                            const GLuint firstInTex = resolve_source_tex(firstInTarget, Render::get_scene_tex_id());
                            const u8 finalDstTarget = (finalOutTarget != 0u && finalOutTarget != firstInTarget)
                                ? finalOutTarget
                                : static_cast<u8>(1u - firstInTarget);
                            GLuint finalFbo = 0u;
                            if (isTailToScreen)
                            {
                                finalFbo = 0u;
                                s_lastFrameDirectToScreen = true;
                                s_sceneFboValid = false;
                                telem.directScreenCount++;
                            }
                            else
                            {
                                PassRenderTarget* ft = bind_pass_target<false>(finalDstTarget, p->width, p->height, Render::get_scene_fbo_id());
                                finalFbo = ft ? ft->fbo : Render::get_scene_fbo_id();
                            }

                            const float invW = 1.0f / static_cast<float>(p->width);
                            const float invH = 1.0f / static_cast<float>(p->height);
                            static constexpr float kFullXform[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
                            g_gpuState.set_blend<false>();
                            g_gpuState.set_depth_test<false>();
                            g_gpuState.bind_vao(Render::get_quad_vao());

                            for (u32 ci = 0u; ci < s_l2Grid.chunkCount; ++ci)
                            {
                                const TileChunk& tc = s_l2Grid.chunks[ci];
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
                                // Epoch 0: full-res firstInTex -> s_l2TileFbo[0] (in GPU L2!)
                                g_gpuState.set_scissor<false>();
                                g_gpuState.bind_framebuffer(s_l2TileFbo[0], tc.haloW, tc.haloH);
                                effect::fuse_run(fplan, fplan.epochs[0], firstInTex, haloDstXform, kFullXform, kFullXform);
                                glDrawArrays(GL_TRIANGLES, 0, 3);

                                // Epochs 1..K-2: L2-resident ping-pong s_l2TileFbo[0] <-> s_l2TileFbo[1] (0 DRAM!)
                                for (u32 ei = 1u; ei + 1u < fplan.epochCount; ++ei)
                                {
                                    const u32 nextPing = tilePing ^ 1u;
                                    g_gpuState.bind_framebuffer(s_l2TileFbo[nextPing], tc.haloW, tc.haloH);
                                    effect::fuse_run(fplan, fplan.epochs[ei], s_l2TileTex[tilePing], haloDstXform, haloSrcXform, haloSrcClamp);
                                    glDrawArrays(GL_TRIANGLES, 0, 3);
                                    tilePing = nextPing;
                                }

                                // Final Epoch K-1: write exact interior core (dstX, glDstY, w, h) straight into finalFbo!
                                glBindFramebuffer(GL_FRAMEBUFFER, finalFbo);
                                glViewport(static_cast<GLint>(tc.x0), static_cast<GLint>(glDstY),
                                           static_cast<GLsizei>(tc.w), static_cast<GLsizei>(tc.h));
                                g_gpuState.currentFbo = finalFbo;
                                g_gpuState.currentViewportW = 0u; // force restore on next bind_framebuffer
                                g_gpuState.currentViewportH = 0u;
                                g_gpuState.set_scissor<true>();
                                glScissor(static_cast<GLint>(tc.x0), static_cast<GLint>(glDstY),
                                          static_cast<GLsizei>(tc.w), static_cast<GLsizei>(tc.h));
                                effect::fuse_run(fplan, fplan.epochs[fplan.epochCount - 1u],
                                                 s_l2TileTex[tilePing], coreDstXform, haloSrcXform, haloSrcClamp);
                                glDrawArrays(GL_TRIANGLES, 0, 3);
                            }
                            s_executedJitArm = render::JIT_ARM_L2_TILED;
                            g_gpuState.set_scissor<false>();
                            g_gpuState.bind_texture<0>(0);
                            g_gpuState.invalidate_fbo();
                            curTarget = finalDstTarget;
                            if (!s_lastFrameDirectToScreen)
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
                if (!s_targetStack.empty())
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
                    if (canDirectScanout && s_targetStack.empty() &&
                        (p + 1)->kind == timeline::runtime::RuntimePassKind::Sentinel && clearA >= 0.999f)
                    {
                        const GLuint blurTex = resolve_source_tex(adj.inputTarget, Render::get_scene_tex_id());
                        g_gpuState.bind_framebuffer(0u, adj.width, adj.height);
                        g_gpuState.set_scissor<false>();
                        g_gpuState.set_blend<false>();
                        g_gpuState.set_depth_test<false>();
                        g_gpuState.bind_vao(Render::get_quad_vao());
                        g_gpuState.use_program(Render::s_copyProgram);
                        g_gpuState.bind_texture<0>(blurTex);
                        glDrawArrays(GL_TRIANGLES, 0, 3);
                        g_gpuState.bind_texture<0>(0);
                        s_lastFrameDirectToScreen = true;
                        s_sceneFboValid = false;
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
                    s_targetStack.empty() &&
                    !rootFolded &&
                    commandCount > 0u &&
                    qp.meta[0].slot == ROOT_SLOT_SENTINEL &&
                    (p + 1)->kind != timeline::runtime::RuntimePassKind::DrawLayer)
                {
                    g_gpuState.bind_framebuffer(execCtx.primaryFbo, execCtx.width, execCtx.height);
                    g_gpuState.set_scissor<false>();
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_blend<true>();
                    g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    begin_batch_pass<false>(execCtx.width, execCtx.height, 0.0f);
                    push_render_command<RENDER_CAP_NONE>(qp, 0u, Render::s_glyphAtlasTex, Render::s_whiteTex, 0u);
                    flush_batch_pass(Render::s_whiteTex);
                }
                ++p;
            }

            if (!s_lastFrameDirectToScreen && liveSceneTarget != 0u)
            {
                // Zero-Copy Offscreen Double-Buffer Swap (0ns, 0 VRAM bandwidth!):
                // When liveSceneTarget==1 has exact matching full-res RGBA8 target and no depth RBO on s_sceneFbo,
                // swap FBO/Tex handles directly so s_sceneFbo/s_sceneTex owns the finished frame without a 1080p/4K CopyScene!
                if (liveSceneTarget == 1u &&
                    s_sceneDepthRbo == 0u &&
                    s_passTargets[1].fbo != 0u && s_passTargets[1].tex != 0u &&
                    s_passTargets[1].width == width && s_passTargets[1].height == height &&
                    s_sceneFbo != 0u && s_sceneTex != 0u &&
                    s_sceneW == width && s_sceneH == height)
                {
                    const GLuint tmpFbo = s_sceneFbo;
                    const GLuint tmpTex = s_sceneTex;
                    s_sceneFbo = s_passTargets[1].fbo;
                    s_sceneTex = s_passTargets[1].tex;
                    s_passTargets[1].fbo = tmpFbo;
                    s_passTargets[1].tex = tmpTex;
                    g_gpuState.invalidate_fbo();
                    g_gpuState.bind_texture<0>(0);
                }
                else
                {
                    timeline::runtime::RenderPass copyPass{};
                    copyPass.kind = timeline::runtime::RuntimePassKind::CopyScene;
                    copyPass.inputTarget = liveSceneTarget;
                    copyPass.outputTarget = 0u;
                    copyPass.width = width;
                    copyPass.height = height;
                    PassExecutor<CopyPassPolicy<false>>::execute(copyPass, execCtx);
                    g_gpuState.bind_texture<0>(0);
                }
            }

            if constexpr (kStoreFullTT)
            {
                if (allowFullFrameTT && kParam != 0ULL && s_sceneTex != 0 && !plan.hasLinearTransition())
                {
                    cache::Entry<cache::GpuSurface> *slot = s_gpuSurfaceTT.allocate(kParam);
                    slot->payload.width = width;
                    slot->payload.height = height;
                    ensure_fbo_target(slot->payload.fbo, slot->payload.tex,
                                      slot->payload.width, slot->payload.height,
                                      width, height, GL_LINEAR);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_sceneFbo);
                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slot->payload.fbo);
                    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    g_gpuState.invalidate_fbo();
                    slot->flags = cache::TT_FLAG_VALID;
                    s_gpuSurfaceTT.advance_generation();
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

    u32 Render::render_effect_preview(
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
        if (!s_initialized || !dstRgba || srcTexId == 0u || width == 0u || height == 0u)
            return 0u;

        static timeline::runtime::Frame<> s_previewFrame{};
        MultiArray<float, 4> bgRgba{};
        bool isBackground = false;
        if (!timeline::runtime::build_standalone_effect_frame(
                effectId, nowMs, durMs, width, height,
                bassLevelOverride, bassHitOverride,
                s_previewFrame, bgRgba, isBackground))
        {
            return 0u;
        }

        const u32 rtIdxA = acquire_group_rt(width, height);
        const u32 rtIdxB = acquire_group_rt(width, height);
        const PassRenderTarget &ra = s_groupRtPool[rtIdxA];
        const PassRenderTarget &rb = s_groupRtPool[rtIdxB];

        g_gpuState.set_scissor<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.set_blend<false>();
        g_gpuState.bind_vao(s_quadVao);
        g_gpuState.bind_framebuffer(ra.fbo, width, height);

        if (isBackground)
        {
            glClearColor(bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3]);
            glClear(GL_COLOR_BUFFER_BIT);
            const u32 inset = max<u32>(4u, min(width, height) / 7u);
            const u32 iw = (width > inset * 2u) ? (width - inset * 2u) : width;
            const u32 ih = (height > inset * 2u) ? (height - inset * 2u) : height;
            glViewport(static_cast<GLint>(inset), static_cast<GLint>(inset),
                       static_cast<GLsizei>(iw), static_cast<GLsizei>(ih));
            g_gpuState.currentViewportW = 0u;
            g_gpuState.currentViewportH = 0u;
            g_gpuState.use_program(s_copyProgram);
            g_gpuState.bind_texture<0>(static_cast<GLuint>(srcTexId));
            glDrawArrays(GL_TRIANGLES, 0, 3);
            g_gpuState.bind_texture<0>(0);
            g_gpuState.bind_framebuffer(ra.fbo, width, height);
        }
        else
        {
            g_gpuState.discard_color_attachment(GL_FRAMEBUFFER);
            g_gpuState.use_program(s_copyProgram);
            g_gpuState.bind_texture<0>(static_cast<GLuint>(srcTexId));
            glDrawArrays(GL_TRIANGLES, 0, 3);
            g_gpuState.bind_texture<0>(0);
        }

        RenderSurfaceFrame previewSurf{};
        previewSurf.fbo[0] = ra.fbo;
        previewSurf.fbo[1] = rb.fbo;
        previewSurf.tex[0] = ra.tex;
        previewSurf.tex[1] = rb.tex;
        previewSurf.rtIdx[0] = rtIdxA;
        previewSurf.rtIdx[1] = rtIdxB;
        previewSurf.width = width;
        previewSurf.height = height;
        s_targetStack.push(previewSurf);

        static effect::Plan s_previewFxPlans[2]{};
        static u32 s_previewFxIdx = 0u;
        Telemetry previewTelem{};
        QuadPlanes emptyQp{};
        u8 liveSceneTarget = 0u;
        const bool prevLastDirect = s_lastFrameDirectToScreen;
        const bool prevSceneValid = s_sceneFboValid;
        s_lastFrameDirectToScreen = false;

        PassContext previewCtx{
            width, height, 0u,
            s_previewFrame, frame_dirty(),
            bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3],
            nullptr, emptyQp,
            ra.fbo,
            bgRgba[0], bgRgba[1], bgRgba[2], bgRgba[3],
            true, false, false, 0u,
            1.0f, 1.0f
        };

        const timeline::runtime::RenderPass *p = s_previewFrame.passes.data();
        while (p->kind != timeline::runtime::RuntimePassKind::Sentinel)
        {
            if (p->kind == timeline::runtime::RuntimePassKind::ClearScene)
            {
                ++p;
                continue;
            }
            if (p->kind == timeline::runtime::RuntimePassKind::BloomPyramid)
            {
                (void)execute_bloom_pass(p, s_previewFrame, previewCtx, liveSceneTarget, false, previewTelem);
                ++p;
                continue;
            }
            if (p->kind == timeline::runtime::RuntimePassKind::FuseFxChain)
            {
                const u32 fxBegin = p->slot;
                const u32 fxLen = static_cast<u32>(p->kernelIndex);
                const u8 firstIn = (p->inputTarget == 0u) ? liveSceneTarget : p->inputTarget;
                const u8 finalOut = p->outputTarget;
                const u32 nextIdx = s_previewFxIdx ^ 1u;
                s_previewFxPlans[nextIdx].compile_or_patch(
                    s_previewFxPlans[s_previewFxIdx],
                    s_previewFrame.stageFxCalls.data() + fxBegin, fxLen,
                    width, height, effect_algebra::TileSum::full_active());
                s_previewFxIdx = nextIdx;
                execute_fuse_epoch_loop(
                    s_previewFxPlans[nextIdx], firstIn, finalOut, width, height,
                    false, previewCtx, previewTelem, liveSceneTarget);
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

        (void)s_targetStack.pop();
        s_lastFrameDirectToScreen = prevLastDirect;
        s_sceneFboValid = prevSceneValid;

        glBlendEquation(GL_FUNC_ADD);
        g_gpuState.set_blend<false>();
        g_gpuState.set_scissor<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.bind_vao(0);

        const GLuint finalFbo = (liveSceneTarget == 0u) ? ra.fbo : rb.fbo;
        glBindFramebuffer(GL_READ_FRAMEBUFFER, finalFbo);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, static_cast<GLsizei>(width), static_cast<GLsizei>(height),
                     GL_RGBA, GL_UNSIGNED_BYTE, dstRgba);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        g_gpuState.invalidate_fbo();
        g_gpuState.invalidate_texture<0>();

        release_group_rt(rtIdxA);
        release_group_rt(rtIdxB);
        return 1u;
#else
        (void)effectId; (void)srcTexId; (void)width; (void)height;
        (void)nowMs; (void)durMs; (void)bassLevelOverride; (void)bassHitOverride; (void)dstRgba;
        return 0u;
#endif
    }

    namespace
    {
        using FramePolicyExecFn = u32 (*)(
            u32, u32, u32,
            const QuadPlanes &,
            const timeline::runtime::Frame<> &,
            const FrameDirty<> &,
            float, float, float, float,
            RenderState &,
            Telemetry &,
            Key,
            u16) noexcept;

        alignas(64) static Telemetry s_sinkTelemetry{};

        template <usize... Is>
        constexpr auto make_frame_contract_lut(std::index_sequence<Is...>) noexcept
        {
            return MultiArray<FramePolicyExecFn, sizeof...(Is)>{{
                &Render::execute_policy<canonicalize_contract_flags(static_cast<u32>(Is))>...
            }};
        }

        alignas(64) constexpr auto kFrameContractLut =
            make_frame_contract_lut(std::make_index_sequence<FRAME_FLAG_COMB_COUNT>{});
    } // namespace

    void Render::blit_scene_to_screen(u32 width, u32 height) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        g_gpuState.bind_framebuffer(0, width, height);
        g_gpuState.set_scissor<false>();
        g_gpuState.set_blend<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.use_program(s_copyProgram);
        g_gpuState.bind_vao(s_quadVao);
        g_gpuState.bind_texture<0>(s_sceneTex);
        glDrawArrays(GL_TRIANGLES, 0, 3);
#else
        (void)width; (void)height;
#endif
    }

    template <typename Mask>
    u32 Render::execute_frame(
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
        if (!s_initialized || width == 0 || height == 0)
            return 0;

        const double tRenderStart = g_gpuState.now_ms();
        s_currentFrameTimeSec = static_cast<float>(s_currentFrameNowMs * 0.001);
        s_currentFrameBass = active_audio_map().sample_level(
            s_currentFrameNowMs >= 0.0 ? s_currentFrameNowMs : 0.0);
        sync_glyph_atlas();
        ensure_scene_fbo_color(s_sceneFbo, s_sceneTex, s_sceneDepthRbo, s_sceneW, s_sceneH, width, height);
        const QuadStream &qs = engineManager().gpuQuadStream();
        const QuadPlanes qp = qs.planes();
        RenderState &sharedRender = *render_state();
        const timeline::runtime::Frame<> &plan = runtime_frame();
        const FrameDirty<> &frameDirty = frame_dirty();

        (void)useNativeRenderPlan; (void)staticPrefixCount; (void)staticKey; (void)dirtyRectCount;
        s_allowDirectToScreen = false;
        const u32 contractFlags =
            (compositeMode == static_cast<u32>(CompositeFrameMode::ReuseScene) && s_sceneFboValid)
                ? FRAME_FLAG_NONE
                : ((compositeMode == static_cast<u32>(CompositeFrameMode::DirtyRedraw) && frameDirty.hasScissor && s_sceneFboValid)
                       ? (FRAME_FLAG_SPATIAL_DIRTY | FRAME_FLAG_TIME_TAINTED)
                       : FRAME_FLAG_SCENE_INVALID);
        const u32 drawnCount = kFrameContractLut[contractFlags](
            width, height, commandCount, qp,
            plan, frameDirty, bgR, bgG, bgB, bgA,
            sharedRender, s_sinkTelemetry, 0ULL,
            qs.stream_caps_mask());

        if (blitToScreen != 0)
        {
            blit_scene_to_screen(width, height);
        }

        constexpr double MIN_RENDER_TIME_MS = 0.0001;
        const double tRenderEnd = g_gpuState.now_ms();
        double renderMs = tRenderEnd - tRenderStart;
        if (renderMs <= 0.0) renderMs = MIN_RENDER_TIME_MS;
        telemetry_record_frame_time(renderMs);
        telemetry_get_ptr()->cpuTimeMs = renderMs;
        return drawnCount;
#else
        (void)width; (void)height; (void)compositeMode; (void)useNativeRenderPlan;
        (void)commandCount; (void)staticPrefixCount; (void)staticKey; (void)dirtyRectCount;
        (void)bgR; (void)bgG; (void)bgB; (void)bgA; (void)blitToScreen;
        return commandCount;
#endif
    }
    namespace
    {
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
    template <typename Mask>
    u32 Render::render_timeline_frame(
        double nowMs,
        u32 width, u32 height,
        u32 frameTick,
        u32 sceneValid,
        float bgR, float bgG, float bgB, float bgA,
        u32 blitToScreen) noexcept
    {
#if defined(STOCKCUT_HAS_GLES3)
        // Lọc ranh giới duy nhất ở cổng ngoài — toàn bộ phần dưới chạy theo Hợp Đồng Tất Định (0 null check, 0 fallback!)
        if (!s_initialized || width == 0 || height == 0)
            return 0;
        const double tFrameStart = g_gpuState.now_ms();
        Position<Mask> &pos = *reinterpret_cast<Position<Mask>*>(timeline_position_get_instance());
        SharedState &ss = *engine_get_shared_state();
        Telemetry &telem = *telemetry_get_ptr();
        QuadStream &quadStream = engineManager().gpuQuadStream();

        const bool isSeeked = ((ss.flags & (SHARED_FLAG_SEEKED | SHARED_FLAG_LOOPED)) != 0u) ||
                              (s_lastNowMs >= 0.0 && (nowMs < s_lastNowMs || abs_val(nowMs - s_lastNowMs) > SEEK_DELTA_THRESHOLD_MS));

        // Reset sạch số liệu đo đạc khi tua về đầu hoặc lặp timeline (GEMINI.md Rule 5)
        if (s_lastNowMs >= 0.0 && nowMs < s_lastNowMs)
        {
            telem.ttHits = 0;
            telem.ttMisses = 0;
            telem.zobristBreakers = 0;
            telem.noneCount = 0;
            telem.fullCount = 0;
            telem.dirtyCount = 0;
            telem.frameIndex = 0;
            s_gpuSurfaceTT.invalidate_entries();
        if (s_itemSpecPlanTT) s_itemSpecPlanTT->invalidate_entries();
            s_zobristPyramid.clear();
            s_lastParamKey = 0;
            s_lastW = 0;
            s_lastH = 0;
            s_lastCmdCount = 0;
            s_prevFrameHadPostFx = false;
            s_cachedFboForScissor = 0;
            frame_dirty().clear_all();
            s_dirty256.invalidate_seed();
            pos.invalidate_history();
            quadStream.reset();
        }
        if (isSeeked || sceneValid == 0 || width != s_lastW || height != s_lastH)
        {
            const bool fboResMismatch =
                (s_sceneW != 0u && (s_sceneW != width || s_sceneH != height)) ||
                (s_passTargets[1].width != 0u && (s_passTargets[1].width != width || s_passTargets[1].height != height));
            if (fboResMismatch)
            {
                release_transient_fbos();
            }
            else
            {
                s_gpuSurfaceTT.invalidate_entries();
        if (s_itemSpecPlanTT) s_itemSpecPlanTT->invalidate_entries();
            }
            s_zobristPyramid.clear();
            s_lastParamKey = 0;
            s_lastCmdCount = 0;
            s_prevFrameHadPostFx = false;
            s_sceneFboValid = false;
            s_cachedFboForScissor = 0;
            frame_dirty().clear_all();
            s_dirty256.invalidate_seed();
            pos.invalidate_history();
            quadStream.reset();
            ss.flags &= ~(SHARED_FLAG_SEEKED | SHARED_FLAG_LOOPED);
        }
        // 1. Advance timeline position (stepTo) - O(1) branchless query (5 - 15 nanoseconds)
        const TimePoint nextTimeMs = static_cast<TimePoint>(nowMs);
        StateInfo<Mask> &nextSt = *reinterpret_cast<StateInfo<Mask>*>(timeline_position_advance(nextTimeMs));
        // ========================================================================
        // TẦNG 0: ZERO-COST ZOBRIST CIRCUIT BREAKER SKIP (STOCKFISH INVARIANT)
        // ========================================================================
        auto &scopes = timeline::project_scope_arena();
        const bool hasIsolatedGroups = (scopes.hasAnyIsolatedGroup != 0u);
        bool hasActiveGroupMotion = false;
        bool hasActiveGroupFx = false;
        u64 groupAuxMask = 0ULL;
        if (scopes.needs_frame_eval())
        {
            for (u32 g = 0u; g < scopes.groupCount; ++g)
            {
                const auto &gd = scopes.desc[g];
                const u32 dynFlags = gd.isoFlags & (timeline::GRP_ISO_DYNAMIC_XFORM | timeline::GRP_ISO_HAS_FX);
                if (dynFlags != 0u && (scopes.memberBB[g] & nextSt.activeBB).any())
                {
                    hasActiveGroupMotion = true;
                    if ((gd.isoFlags & timeline::GRP_ISO_HAS_FX) != 0u)
                    {
                        hasActiveGroupFx = true;
                        if (gd.ownerSlot != INVALID_U16)
                        {
                            if (const Spec *gsp = Specs::get().at(gd.ownerSlot))
                            {
                                groupAuxMask |= gsp->auxMask;
                            }
                        }
                    }
                }
            }
        }
        const bool isStaticTopology = (sceneValid != 0) && (!isSeeked) &&
                                      (width == s_lastW) && (height == s_lastH) &&
                                      (s_lastParamKey != 0ULL) && (s_sceneTex != 0) &&
                                      s_sceneFboValid && (nowMs >= s_lastNowMs);
        const Mask activeIntrinsicVis = nextSt.activeBB & pos.template by_dynamic_axis_bb<DynamicAxis::IntrinsicVisual>();
        const Mask activeDynamicFxBB = nextSt.activeBB & projectRuntime().dynamic_fx_slots_bb();
        const bool hasActiveVisualMotion = nextSt.dirtyBB.any() || activeIntrinsicVis.any() || activeDynamicFxBB.any() || hasActiveGroupMotion;
        const bool animatedPlayback = (ss.playbackState == PLAYBACK_PLAYING) && hasActiveVisualMotion;
        if (isStaticTopology && !hasActiveVisualMotion)
        {
            if (blitToScreen != 0u)
            {
                // Unified Swapchain Present Invariant: preserveDrawingBuffer:false requires fbo=0 populated on every present tick
                s_gpuTimer.begin_frame_probe(0ULL, s_executedJitArm, s_activeJitTier, tFrameStart);
                blit_scene_to_screen(width, height);
            }
            const double tSkipEnd = g_gpuState.now_ms();
            if (blitToScreen != 0u)
            {
                s_gpuTimer.end_frame_probe(tSkipEnd);
                s_vsyncPacer.on_frame_presented(tSkipEnd);
            }
            double skipMs = tSkipEnd - tFrameStart;
            if (skipMs <= 0.0)
                skipMs = MIN_SKIP_L0_TIME_MS;
            telemetry_record_frame_time(skipMs);
            telem.cpuTimeMs = skipMs;
            write_telemetry_frame_header(
                telem, nowMs, frameTick, s_lastParamKey,
                nextSt.activeCount, 0u, width, height);
            sync_jit_telemetry(telem);
            telem.zobristBreakers++;
            telem.renderMode = TELEMETRY_MODE_NONE;
            telem.noneCount++;
            s_lastNowMs = nowMs;
            return s_lastCmdCount;
        }
        // 2. Direct Pure SoA QuadPlanes Packing + Composite Entity (div) Evaluation
        //    Builds exact viewport-space quads & shapes text BEFORE computing tight Group AABBs!
        static_assert(std::is_same_v<Mask, DefaultSlotMask>, "Renderer requires unified DefaultSlotMask");
        s_currentFrameNowMs   = nowMs;
        s_currentFrameTimeSec = static_cast<float>(nowMs * 0.001);
        s_currentFrameBass    = active_audio_map().sample_level(nowMs >= 0.0 ? nowMs : 0.0);
        auto textBinder = [&](u32 slot, float scaleX, u16 &outGlyphSlot, u32 &outAtlasTex) noexcept {
            Render::ensure_slot_text_shaped(slot, scaleX);
            const u32 gSlot = Render::get_slot_glyph_cache(slot);
            outGlyphSlot = static_cast<u16>((gSlot > 0 && gSlot <= MAX_GLYPH_CACHE_SLOTS)
                ? gSlot
                : ((slot % (MAX_TIMELINE_SLOTS - 1u)) + 1u));
            outAtlasTex = Render::get_glyph_atlas_tex_id();
        };
        auto texLookup = [&](u32 slot, u32 resId) noexcept -> u32 {
            u32 texId = Render::get_slot_texture(slot);
            if (!texId && resId != 0u)
            {
                texId = Render::get_resource_texture(resId);
            }
            return texId;
        };
        const u32 cmdCount = quadStream.build_from_position(
            pos, nextSt, width, height, nowMs, textBinder, texLookup, Render::is_texture_opaque);
        if (scopes.needs_frame_eval())
        {
            const QuadPlanes qpPre = quadStream.planes();
            const u32 slotCap = pos.capacity_slots();
            alignas(64) static MultiArray<Rect<float>[], 64> s_liveSlotAabb{};
            alignas(64) static MultiArray<u8[], 64> s_liveSlotHasAabb{};
            if (hasIsolatedGroups)
            {
                if (s_liveSlotAabb.capacity() < slotCap) [[unlikely]]
                {
                    s_liveSlotAabb.ensure_zeroed(slotCap);
                    s_liveSlotHasAabb.ensure_zeroed(slotCap);
                }
                std::memset(s_liveSlotHasAabb.data(), 0, static_cast<usize>(slotCap));
            }
            Mask activeVisualBB{};
            for (u32 ci = 0u; ci < cmdCount; ++ci)
            {
                const u16 s = qpPre.meta[ci].slot;
                if (s == ROOT_SLOT_SENTINEL || s >= slotCap || qpPre.meta[ci].visible == 0u) continue;
                const Vec4f r4 = qpPre.rect4[ci];
                if (r4.z <= 0.0f || r4.w <= 0.0f) continue;
                activeVisualBB.set_bit(s);
                if (!hasIsolatedGroups || !scopes.isolatedLeafSlotsBB.test_bit(s)) continue;
                float padPx = 0.0f;
                if ((qpPre.flags[ci] & QCMD_HAS_SPEC) != 0u)
                {
                    if (const Spec *sp = Specs::get().at(s)) padPx = static_cast<float>(sp->padPx);
                }
                if (qpPre.meta[ci].opCode == CMD_DRAW_TEXT) padPx += max(16.0f, r4.w * 0.12f);
                float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                compute_quad_outer_and_inner(r4, qpPre.xform4[ci], padPx, false,
                                             ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                if (s_liveSlotHasAabb[s] == 0u)
                {
                    s_liveSlotAabb[s] = Rect<float>{ ox0, oy0, ox1, oy1 };
                    s_liveSlotHasAabb[s] = 1u;
                }
                else
                {
                    auto &b = s_liveSlotAabb[s];
                    if (ox0 < b.x0) b.x0 = ox0;
                    if (oy0 < b.y0) b.y0 = oy0;
                    if (ox1 > b.x1) b.x1 = ox1;
                    if (oy1 > b.y1) b.y1 = oy1;
                }
            }
            const float gScaleX = (pos.stage_w() > 0.0f) ? (static_cast<float>(width) / pos.stage_w()) : 1.0f;
            const float gScaleY = (pos.stage_h() > 0.0f) ? (static_cast<float>(height) / pos.stage_h()) : 1.0f;
            scopes.evaluate_groups(
                nowMs,
                activeVisualBB,
                width, height,
                gScaleX, gScaleY,
                [&](u32 s, Rect<float> &outBox) noexcept -> bool {
                    if (hasIsolatedGroups && s < slotCap && s_liveSlotHasAabb[s] != 0u)
                    {
                        outBox = s_liveSlotAabb[s];
                        return true;
                    }
                    return false;
                },
                [&](u32 s) noexcept -> Key {
                    return pos.slot_leaf_hash(s);
                });
            if (scopes.hasAnyDynamicGroup != 0u)
            {
                quadStream.apply_passthrough_group_transforms(scopes);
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
        const bool hasActiveStageFx = (nextSt.activeBB & projectRuntime().post_fx_slots_bb()).any();
        if (!hasActiveStageFx && !hasIsolatedGroups)
        {
            plan.set_empty_visual_only(nowMs);
        }
        else
        {
            projectRuntime().renderEffectsOnly(pos, nowMs, width, height, plan);
        }
        const u64 frameAuxMask = quadStream.stream_aux_mask() | plan.stageAuxMask | groupAuxMask;

        // ====================================================================
        // GIAI ĐOẠN 3: QUYẾT ĐỊNH SỚM AUX_* & DIRECT SCANOUT (TRƯỚC ZOBRIST & DIRTY!)
        // ====================================================================
#if defined(__EMSCRIPTEN__)
        // Lazy 32-band Audio FFT UBO upload (binding 5): 0 cost when no spectrum active!
        if (const AudioMap &am = active_audio_map();
            am.has_spectrum() || (frameAuxMask & effect_algebra::AUX_AUDIO_FFT) != 0ULL)
        {
            alignas(16) float fft32[AUDIO_FFT_BANDS];
            am.sample_spectrum_32(nowMs >= 0.0 ? nowMs : 0.0, fft32);
            effect::fuse_upload_audio_fft(fft32);
        }
        // Lazy Temporal Feedback History Ring + Bounded Warmup (K <= 12 frames on Seek!)
        const bool usesHistoryRing = (frameAuxMask & effect_algebra::AUX_HISTORY_RING) != 0ULL;
        if (usesHistoryRing) [[unlikely]]
        {
            ensure_fbo_target(s_historyFbo[0], s_historyTex[0], s_historyW[0], s_historyH[0], width, height, GL_LINEAR);
            ensure_fbo_target(s_historyFbo[1], s_historyTex[1], s_historyW[1], s_historyH[1], width, height, GL_LINEAR);
            if (isSeeked && !s_inHistoryWarmup)
            {
                s_inHistoryWarmup = true;
                for (u32 hi = 0u; hi < 2u; ++hi)
                {
                    g_gpuState.bind_framebuffer(s_historyFbo[hi], width, height);
                    g_gpuState.set_scissor<false>();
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
                s_inHistoryWarmup = false;
                return res;
            }
            effect::fuse_bind_prev_tex(s_historyTex[s_historyReadIdx]);
        }
#else
        const bool usesHistoryRing = false;
#endif

        const bool hasGroupPassesInPlan =
            plan.passKindMask.has(timeline::runtime::RuntimePassKind::BeginGroup) ||
            plan.passKindMask.has(timeline::runtime::RuntimePassKind::PullGroup);
        const bool hasPostProcessingEffect = (plan.activeEffectCount > 0 || plan.hasPostProcessingEffect() || hasGroupPassesInPlan);
        const bool postFxJustEnded = s_prevFrameHadPostFx && !hasPostProcessingEffect;
        const u32 visualLayersCount = nextSt.activeVisualCount;
        const Mask movingVisBB = (nextSt.dirtyBB | activeIntrinsicVis) - pos.template by_type_bb<MediaType::Audio>();
        const u32 movingVisCount = movingVisBB.popcount();
        const u32 curRootColorPacked = pos.active_root_color_packed() ^ ss.activeBgColorRgba;

        // ====================================================================
        // CONTINUOUS SELF-EVALUATING FRAME JIT: REGIME FINGERPRINT & ARM BANDIT
        // Evaluates structural FrameFeatureDesc in < 20ns (0 nowMs -> stable per regime)
        // and lets FrameJit empirically select the fastest Bit-Exact (MAE=0) GPU route!
        // ====================================================================
        u32 jitOpaqueCount = 0u;
        float jitOpaqueArea = 0.0f;
        float jitTotalArea  = 0.0f;
        const float jitScreenArea = max(1.0f, static_cast<float>(width) * static_cast<float>(height));
        if ((streamCapsMask & QCMD_OPAQUE) != 0u)
        {
            const u32 jStart = ((streamCapsMask & QCMD_ROOT_FOLDED) != 0u && cmdCount > 0u) ? 1u : 0u;
            for (u32 ci = jStart; ci < cmdCount; ++ci)
            {
                const float area = qp.rect4[ci].z * qp.rect4[ci].w;
                jitTotalArea += area;
                if ((qp.flags[ci] & QCMD_OPAQUE) != 0u)
                {
                    ++jitOpaqueCount;
                    jitOpaqueArea += area;
                }
            }
        }
        const bool hasProjective = (streamCapsMask & QCMD_HAS_PROJ) != 0u;
        const bool localized256GeomOk =
            (!isSeeked) && (sceneValid != 0u) && (!usesHistoryRing) && (!hasPostProcessingEffect) &&
            (!hasIsolatedGroups) && (!hasActiveGroupMotion) && (!hasProjective) &&
            (blitToScreen != 0u) && (plan.passCount == 0u) && (cmdCount > 0u) &&
            (movingVisCount > 0u) && (movingVisCount * 2u < visualLayersCount) &&
            (static_cast<u64>(width) * static_cast<u64>(height) >= 1920ULL * 1080ULL);

        // Compute structural stage-FX topology key (100% independent of nowMs / animated floats!)
        const Mask activePostFxBB = nextSt.activeBB & projectRuntime().post_fx_slots_bb();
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

        render::FrameFeatureDesc jitDesc{};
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
        const bool canDirectBase = (!usesHistoryRing) && (blitToScreen != 0u) &&
                                   (animatedPlayback || (blitToScreen == 2u && hasActiveVisualMotion));
        const bool willBeDirectNoPost = canDirectBase && !hasPostProcessingEffect;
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
        if (!hasIsolatedGroups && hasPostProcessingEffect &&
            (plan.stageFxCount >= 3u || (plan.stageFxCount >= 2u && jitFramePixels >= 3840ULL * 2160ULL)) &&
            (jitFramePixels * 4ULL > limits::Spatial::CHUNK_GPU_L2_BYTES))
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_L2_TILED);
        }
        if (!hasIsolatedGroups && hasPostProcessingEffect && staticPrefixEst >= 4u &&
            (jitFramePixels * 4ULL <= kGpuSurfaceTTMaxFrameBytes))
        {
            eligibleArmMask |= render::jit_arm_bit(render::JIT_ARM_PREFIX_TT);
        }

        const u8 chosenArm = (blitToScreen != 0u)
            ? s_frameJit.select_strategy(regimeSig, eligibleArmMask, defaultArm)
            : defaultArm;
        s_activeRegimeSig = (blitToScreen != 0u) ? regimeSig : 0ULL;
        s_activeJitArm    = chosenArm;
        s_executedJitArm  = chosenArm;
        s_activeJitTier   = s_frameJit.lastTierState;

        const bool localized256Eligible = localized256GeomOk && (chosenArm == render::JIT_ARM_DIRTY_256);

        // PHA 3 (A2): Spatial<16,16,bool> Persistent Disjoint Multi-Rect Partial Update!
        // When a localized subset of layers animates (e.g. 2 opposite 4K corners = 4% area),
        // SWAR for_each_merged_rect() splits dirtyTiles into disjoint micro-rects instead of
        // glScissor's 100% bounding-box bloat -> 3x-10x fewer 4K shaded pixels, 100% bit-exact!
        bool needSeedDirty256 = false;
        if (localized256Eligible)
        {
            const u32 slotCap = pos.capacity_slots();
            alignas(64) static MultiArray<SpatialBit256[], 256> s_cmdTiles256{};
            if (s_cmdTiles256.capacity() < cmdCount) [[unlikely]]
            {
                s_cmdTiles256.ensure_zeroed(cmdCount);
            }
            const float fW = static_cast<float>(width);
            const float fH = static_cast<float>(height);
            auto computeCmdSpatial256 = [&](u32 ci) noexcept -> SpatialBit256 {
                const QuadMeta m = qp.meta[ci];
                if (m.slot == ROOT_SLOT_SENTINEL)
                {
                    SpatialBit256 full;
                    full.fill_all();
                    return full;
                }
                if (m.visible == 0u) return SpatialBit256{};
                const Vec4f r4 = qp.rect4[ci];
                if (r4.z <= 0.0f || r4.w <= 0.0f) return SpatialBit256{};
                float padPx = 2.0f;
                if ((qp.flags[ci] & QCMD_HAS_SPEC) != 0u)
                {
                    if (const Spec* sp = Specs::get().at(m.slot)) padPx += static_cast<float>(sp->padPx);
                }
                if (m.opCode == CMD_DRAW_TEXT) padPx += max(32.0f, r4.w * 0.12f);
                float ox0 = 0.0f, oy0 = 0.0f, ox1 = 0.0f, oy1 = 0.0f;
                float ix0 = 0.0f, iy0 = 0.0f, ix1 = 0.0f, iy1 = 0.0f;
                compute_quad_outer_and_inner(r4, qp.xform4[ci], padPx, false,
                                             ox0, oy0, ox1, oy1, ix0, iy0, ix1, iy1);
                return SpatialBit256::from_aabb_outer(ox0, oy0, ox1, oy1, fW, fH);
            };

            const bool canIncremental256 =
                s_sceneFboValid && s_sceneFbo != 0u && s_sceneTex != 0u &&
                s_dirty256.matches_seed(width, height, curRootColorPacked);

            if (canIncremental256)
            {
                s_dirty256.begin_frame(slotCap);
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const SpatialBit256 sp = computeCmdSpatial256(ci);
                    s_cmdTiles256[ci] = sp;
                    const u16 s = qp.meta[ci].slot;
                    if (s != ROOT_SLOT_SENTINEL && s < slotCap)
                    {
                        s_dirty256.mark_slot_tiles(s, sp);
                    }
                }
                const SpatialBit256 dirty256 = s_dirty256.accumulate_dirty(movingVisBB);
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

                    g_gpuState.bind_framebuffer(s_sceneFbo, width, height);
                    g_gpuState.set_depth_test<false>();
                    g_gpuState.set_scissor<true>();
                    s_gpuTimer.begin_frame_probe(regimeSig, render::JIT_ARM_DIRTY_256, s_activeJitTier, tFrameStart);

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
                        g_gpuState.set_blend<false>();
                        glClearColor(cR, cG, cB, cA);
                        glClear(GL_COLOR_BUFFER_BIT);

                        g_gpuState.set_blend<true>();
                        g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                        begin_batch_pass<false>(width, height, 0.0f);
                        const SpatialBit256 rectMask = SpatialBit256::from_tile_box(c0, r0, c1, r1);
                        for (u32 ci = startIdx; ci < cmdCount; ++ci)
                        {
                            if (s_cmdTiles256[ci].intersects(rectMask))
                            {
                                pushFn(qp, ci, s_glyphAtlasTex, s_whiteTex, 0u);
                            }
                        }
                        flush_batch_pass(s_whiteTex);
                    });

                    g_gpuState.set_scissor<false>();
                    blit_scene_to_screen(width, height);

                    Key kLoc = nextSt.key ^ plan.effectDynamicZobrist ^
                               hzobrist_mix64((static_cast<u64>(width) << 32) | static_cast<u64>(height));
                    kLoc |= static_cast<Key>(kLoc == 0ULL);
                    s_lastNowMs = nowMs;
                    s_lastW = width;
                    s_lastH = height;
                    s_lastCmdCount = cmdCount;
                    s_lastParamKey = kLoc;
                    s_prevFrameHadPostFx = false;
                    s_lastFrameDirectToScreen = false;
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
                    const double tEnd = g_gpuState.now_ms();
                    s_gpuTimer.end_frame_probe(tEnd);
                    s_vsyncPacer.on_frame_presented(tEnd);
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
                    s_dirty256.invalidate_seed();
                }
            }
            else
            {
                // Seed persistent s_sceneFbo on this frame & record initial Spatial<16,16,bool> footprints!
                s_dirty256.begin_seed(slotCap);
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    const u16 s = qp.meta[ci].slot;
                    if (s != ROOT_SLOT_SENTINEL && s < slotCap)
                    {
                        s_dirty256.seed_slot_tiles(s, computeCmdSpatial256(ci));
                    }
                }
                s_dirty256.mark_seed(width, height, curRootColorPacked);
                needSeedDirty256 = true;
            }
        }
        else if (s_dirty256.seeded)
        {
            s_dirty256.invalidate_seed();
        }

        // Worker Standalone OffscreenCanvas IS the offscreen Back Buffer (transferred atomically via
        // transferToImageBitmap() + GPU SyncToken to Main bitmaprenderer on hardware VSync!).
        // During animatedPlayback, direct scanout into Worker's offscreen fbo=0 eliminates the redundant
        // s_sceneFbo -> fbo=0 copy (~2x faster GPU!) while staying 100% Double-Buffered & Tear-Free!
        const bool isDirectScanoutMode =
            (!needSeedDirty256) && (!usesHistoryRing) && (blitToScreen != 0) &&
            (animatedPlayback || (blitToScreen == 2u && hasActiveVisualMotion));
        const bool isDirectNoPost = isDirectScanoutMode && !hasPostProcessingEffect;
        s_allowDirectToScreen = isDirectScanoutMode;

        const u32 fxCount = plan.activeEffectCount;
        const bool hasBassReactiveItem = (plan.hasBassReactiveItem != 0);
        const bool hasZoomTiltBass = ((plan.hasZoomTiltBass & 1u) != 0);
        Key kParam = 0ULL;

        if (isDirectNoPost)
        {
            // PURE-READER FAST SILICON PATH (60 FPS Direct-to-Screen Playback without Stage Post-FX):
            // 0 per-quad loops, 0 asset-readiness branches! Cold-path media binder owns s_mediaEpoch & cache invalidation.
            kParam = nextSt.key ^ plan.effectDynamicZobrist ^
                     hzobrist_mix64((static_cast<u64>(width) << 32) | static_cast<u64>(height) ^ (static_cast<u64>(s_mediaEpoch) << 48));
            kParam |= static_cast<Key>(kParam == 0ULL);
            s_lastNowMs = nowMs;
        }
        else
        {
            // PURE-READER COHERENCY PATH (Paused / Post-FX / HistoryRing / Static Reuse):
            // 0 asset-readiness polling! s_mediaEpoch captures all cold-path texture/mask/font bindings in O(1).
            s_zobristPyramid.build_leaf_hashes(pos, nextSt, activeDynamicFxBB);
            Key dynamicFlowKey = 0ULL;
            if ((streamCapsMask & QCMD_FLOW_TEXT) != 0u) [[unlikely]]
            {
                const auto &fa = txt::FlowArena::instance();
                for (u32 ci = 0u; ci < cmdCount; ++ci)
                {
                    if ((qp.flags[ci] & QCMD_FLOW_TEXT) == 0u) continue;
                    const QuadMeta m = qp.meta[ci];
                    const u64 flHash = fa.compute_state_hash(m.slot, nowMs, pos.slot_block(m.slot), s_currentFrameBass);
                    const Key flowTok = hzobrist_channel_token_T<HZobristChannel::Resource>(static_cast<u32>(m.slot), flHash);
                    dynamicFlowKey ^= flowTok;
                    s_zobristPyramid.bind_slot_resource(m.slot, flowTok, true);
                }
            }
            const u32 rootBgPacked = pos.active_root_color_packed() ^ ss.activeBgColorRgba;
            const Key envKey = hzobrist_viewport_env(
                width, height,
                telem.styleEpoch,
                telem.fontsVer,
                0u,
                telem.mediaVer ^ s_mediaEpoch,
                rootBgPacked);
            if (plan.passCount > 0u)
            {
                s_zobristPyramid.build_pyramid(plan, envKey);
            }
            else
            {
                s_zobristPyramid.build_pyramid_from_quads(qp.meta, cmdCount, envKey);
            }

            kParam = s_zobristPyramid.root_hash() ^
                     dynamicFlowKey ^
                     plan.effectDynamicZobrist;
            if (scopes.frameDynamicKey != 0ULL)
            {
                kParam = hzobrist_mix64(kParam ^ scopes.frameDynamicKey);
            }
            if (scopes.anyFxVisible != 0u || hasActiveGroupFx)
            {
                const u64 qTime = static_cast<u64>(static_cast<i64>(nowMs * 10.0));
                kParam ^= hzobrist_mix64(qTime * SPLITMIX_MUL1);
            }
            if (hasBassReactiveItem)
            {
                const auto &script = *get_active_music_script();
                if (script.totalSamples > 0)
                {
                    const float lvl = script.sample_level(nowMs);
                    const u32 qLvl = static_cast<u32>(clamp(lvl * BASS_QUANT_MAX_F32, 0.0f, BASS_QUANT_MAX_F32));
                    u64 bassHash = static_cast<u64>(qLvl);
                    if (hasZoomTiltBass)
                    {
                        const u32 hit = script.sample_hit_index(nowMs);
                        const u32 hitBit = (hit & 1u);
                        bassHash = (bassHash << 1) | static_cast<u64>(hitBit);
                    }
                    kParam ^= hzobrist_mix64(bassHash * SPLITMIX_MUL1);
                }
            }
            kParam |= static_cast<Key>(kParam == 0ULL);
            s_lastNowMs = nowMs;
            if (blitToScreen != 0)
            {
                // L2 ZOBRIST BREAKER SKIP: Trùng trạng thái thị giác khung trước -> 0 scene redraw, 0 spatial diff, 1 swapchain present!
                if (sceneValid != 0 && !isSeeked && !hasBassReactiveItem && s_sceneFboValid &&
                    kParam == s_lastParamKey && width == s_lastW && height == s_lastH)
                {
                    s_gpuTimer.begin_frame_probe(0ULL, s_executedJitArm, s_activeJitTier, tFrameStart);
                    blit_scene_to_screen(width, height);
                    const double tSkipEnd = g_gpuState.now_ms();
                    s_gpuTimer.end_frame_probe(tSkipEnd);
                    s_vsyncPacer.on_frame_presented(tSkipEnd);
                    double skipMs = tSkipEnd - tFrameStart;
                    if (skipMs <= 0.0)
                        skipMs = MIN_SKIP_L2_TIME_MS;
                    telemetry_record_frame_time(skipMs);
                    telem.cpuTimeMs = skipMs;
                    write_telemetry_frame_header(telem, nowMs, frameTick, kParam, visualLayersCount, fxCount, width, height);
                    sync_jit_telemetry(telem);
                    telem.regimePlanHits   = quadStream.regime_plan_hits();
                    ss.ufeDrawCalls        = 0u;
                    ss.ufeStageFxCount     = plan.stageFxCount;
                    ss.ufeBloomOps         = plan.bloomOpCount;
                    ss.ufeCpuFolded        = telem.cpuFoldedFxCount;
                    ss.ufeDirectPullFrames = telem.unifiedPullCount;
                    ss.activeQuadCount     = cmdCount;
                    ss.activeVisualCount   = visualLayersCount;
                    telem.zobristBreakers++;
                    telem.renderMode = TELEMETRY_MODE_NONE;
                    telem.noneCount++;
                    return s_lastCmdCount > 0 ? s_lastCmdCount : cmdCount;
                }
            }
            ensure_scene_fbo_color(s_sceneFbo, s_sceneTex, s_sceneDepthRbo, s_sceneW, s_sceneH, width, height);
        }

        // ====================================================================
        // GIAI ĐOẠN 4: ĐÁNH GIÁ VI SAI KHÔNG GIAN (CHỈ CHẠY KHI SCISSOR CÓ THỂ ÁP DỤNG!)
        // ====================================================================
        FrameDirty<> &frameDirty = frame_dirty();
        const bool forceFullNoDirty =
            isSeeked || postFxJustEnded || !s_sceneFboValid || isDirectNoPost || usesHistoryRing || hasPostProcessingEffect || hasActiveGroupMotion || hasProjective;
        if (!forceFullNoDirty)
        {
            const Mask &dirtySlotsBB = nextSt.dirtyBB;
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
        const bool timeTainted = animatedPlayback || isDirectNoPost || s_zobristPyramid.is_root_tainted() || hasActiveGroupMotion;
        const u32 contractFlags =
            (needFullRedraw                                            ? FRAME_FLAG_SEEKED        : 0u) |
            ((sceneValid == 0 || (!isDirectNoPost && s_sceneTex == 0)) ? FRAME_FLAG_SCENE_INVALID : 0u) |
            (timeTainted                                               ? FRAME_FLAG_TIME_TAINTED  : 0u) |
            (hasPostProcessingEffect                                   ? FRAME_FLAG_HAS_POST_FX   : 0u) |
            (hasBassReactiveItem                                       ? FRAME_FLAG_BASS_ACTIVE   : 0u) |
            ((!forceFullNoDirty && !frameDirty.dirty_tiles_bb().empty()) ? FRAME_FLAG_SPATIAL_DIRTY : 0u);
        s_prevFrameHadPostFx = hasPostProcessingEffect;

        RenderState &sharedRender = *render_state();
        s_lastFrameHadInvariantTape = false;
        if (blitToScreen != 0u)
        {
            s_gpuTimer.begin_frame_probe(regimeSig, chosenArm, s_activeJitTier, tFrameStart);
        }
        const u32 drawn = kFrameContractLut[contractFlags](
            width, height, cmdCount, qp,
            plan, frameDirty, bgR, bgG, bgB, bgA,
            sharedRender, telem, (blitToScreen != 0) ? kParam : 0ULL,
            streamCapsMask);

#if defined(__EMSCRIPTEN__)
        if (usesHistoryRing && s_sceneFbo != 0u && s_historyFbo[s_historyReadIdx ^ 1u] != 0u) [[unlikely]]
        {
            const u32 writeIdx = s_historyReadIdx ^ 1u;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_sceneFbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_historyFbo[writeIdx]);
            glBlitFramebuffer(0, 0, static_cast<GLint>(width), static_cast<GLint>(height),
                              0, 0, static_cast<GLint>(width), static_cast<GLint>(height),
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, 0u);
            g_gpuState.invalidate_fbo();
            s_historyReadIdx = writeIdx;
        }
#endif

        // ====================================================================
        // GIAI ĐOẠN 5: XUẤT MÀN HÌNH VIEWPORT & BÁO CÁO TELEMETRY
        // ====================================================================
        if (blitToScreen != 0 && !s_lastFrameDirectToScreen)
        {
            blit_scene_to_screen(width, height);
        }

        constexpr double MIN_RENDER_TIME_MS = 0.0001;
        const double tRenderEnd = g_gpuState.now_ms();
        if (blitToScreen != 0u)
        {
            // Runtime Arm Disqualification: if an arm was refused by deep runtime gates (e.g. canDirectPull==0,
            // l2HaloPx>96, staticPrefix<4), prune it from this regime immediately -> 0 warmup deadlock!
            if (s_activeRegimeSig != 0ULL && s_executedJitArm != s_activeJitArm)
            {
                s_frameJit.disqualify_arm(s_activeRegimeSig, s_activeJitArm);
            }
#if defined(__EMSCRIPTEN__)
            // Sync 3ns SIMD128 Guarded De-Opt events back into FrameJit tier state machine!
            const u32 liveDeopts = effect::fuse_tier2_deopt_count();
            if (liveDeopts != s_lastObservedTier2Deopts) [[unlikely]]
            {
                s_lastObservedTier2Deopts = liveDeopts;
                if (s_activeRegimeSig != 0ULL)
                {
                    s_frameJit.record_deopt(s_activeRegimeSig);
                    s_activeJitTier = s_frameJit.lastTierState;
                }
            }
#endif
            if (s_gpuTimer.probeOpen)
            {
                s_gpuTimer.slots[s_gpuTimer.openSlotIdx].armId = s_executedJitArm;
            }
            s_gpuTimer.end_frame_probe(tRenderEnd);
            s_vsyncPacer.on_frame_presented(tRenderEnd);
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

        s_lastParamKey = kParam;
        s_lastW = width;
        s_lastH = height;
        s_lastCmdCount = drawn;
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

    void Render::render_selection_overlay(
        float stageW, float stageH,
        const void* segsPtr, u32 segCount, float dx, float dy,
        float lineThick
    ) noexcept {
#if defined(STOCKCUT_HAS_GLES3)
        if (!s_initialized || stageW <= 0.0f || stageH <= 0.0f) return;

        // Hợp nhất 100% luồng trình chiếu lên màn hình (fbo=0) qua blit_scene_to_screen (s_copyProgram + s_sceneTex)
        // thay vì glBlitFramebuffer: đúng dưới preserveDrawingBuffer:false và tự động khớp tỷ lệ (s_sceneW x s_sceneH).
        if (s_sceneFboValid && !s_lastFrameDirectToScreen) {
            assert(s_sceneTex != 0u && s_sceneW > 0u && s_sceneH > 0u);
            blit_scene_to_screen(s_sceneW, s_sceneH);
        }

        if (segCount == 0u) return;
        assert(segsPtr != nullptr);

        const u32 presentW = s_lastFrameDirectToScreen ? s_lastW : s_sceneW;
        const u32 presentH = s_lastFrameDirectToScreen ? s_lastH : s_sceneH;
        assert(presentW > 0u && presentH > 0u);

        g_gpuState.bind_framebuffer(0, presentW, presentH);
        g_gpuState.set_scissor<false>();
        g_gpuState.set_depth_test<false>();
        g_gpuState.set_blend<true>();
        g_gpuState.set_blend_func_separate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

        begin_batch_pass<false>(static_cast<u32>(stageW), static_cast<u32>(stageH), 0.0f);

        // Stockfish Cool Green (#43ad6a -> RGB: 67, 173, 106)
        constexpr float sfGreenR = 0.262745f;
        constexpr float sfGreenG = 0.678431f;
        constexpr float sfGreenB = 0.415686f;
        const float effLineThick = (lineThick > 0.1f) ? lineThick : 2.0f;
        const float halfThick = effLineThick * 0.5f;

        const auto* segs = static_cast<const timeline::SelSeg*>(segsPtr);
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
                        0.0f, 0.0f, 1.0f, 1.0f, s_whiteTex);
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
                        0.0f, 0.0f, 1.0f, 1.0f, s_whiteTex);
                }
            }
        }
        flush_batch_pass(s_whiteTex);
#else
        (void)stageW; (void)stageH; (void)segsPtr; (void)segCount;
        (void)dx; (void)dy; (void)lineThick;
#endif
    }

    cache::TT<cache::GpuSurface, 4, 4>& Render::get_gpu_surface_tt() noexcept
    {
        return s_gpuSurfaceTT;
    }

    cache::ZPyramid<>& Render::get_zobrist_pyramid() noexcept
    {
        return s_zobristPyramid;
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
        stockcut::s_chunkGrid.compute(
            fullW, fullH,
            static_cast<stockcut::u16>(haloPx),
            cacheBudgetBytes ? cacheBudgetBytes : stockcut::CHUNK_GPU_L2_BUDGET_BYTES
        );
        return stockcut::s_chunkGrid.chunkCount;
    }

    stockcut::u32 wasm_chunk_grid_count() noexcept {
        return stockcut::s_chunkGrid.chunkCount;
    }

    stockcut::u32 wasm_chunk_grid_dirty_count() noexcept {
        return static_cast<stockcut::u32>(stockcut::s_chunkGrid.dirtyChunkCount);
    }

    void wasm_chunk_grid_fill_slab(
        stockcut::u32 chunkIdx,
        stockcut::u32 frameSeq,
        stockcut::SlabHeader* outHdr
    ) noexcept {
        if (!outHdr || chunkIdx >= stockcut::s_chunkGrid.chunkCount) return;
        stockcut::s_chunkGrid.fill_slab_header(chunkIdx, frameSeq, *outHdr);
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
#if defined(STOCKCUT_HAS_GLES3)
        if (!hdr || !rgbaPixels || targetTexId == 0u || hdr->coreW == 0u || hdr->coreH == 0u) return 0u;
        if (stockcut::s_chunkPboRing.current_pbo_id() == 0u) [[unlikely]] {
            stockcut::s_chunkPboRing.init(1024u * 1024u);
        }
        stockcut::s_chunkPboRing.advance_ring();
        const bool ok = stockcut::s_chunkPboRing.stream_sub_image_2d(
            static_cast<GLuint>(targetTexId),
            static_cast<GLint>(hdr->dstX),
            static_cast<GLint>(hdr->dstY),
            static_cast<GLsizei>(hdr->coreW),
            static_cast<GLsizei>(hdr->coreH),
            GL_RGBA, GL_UNSIGNED_BYTE,
            rgbaPixels, hdr->payloadBytes
        );
        return ok ? 1u : 0u;
#else
        (void)targetTexId; (void)hdr; (void)rgbaPixels;
        return 0u;
#endif
    }
}
