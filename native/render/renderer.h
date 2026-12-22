// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Lớp trung gian JavaScript WebGL Bridge (Cross-Boundary Call Overhead):
//    - Gọi từng lệnh WebGL qua cầu nối JS-WASM tiêu tốn chi phí chuyển đổi ngữ cảnh
//      (context switch overhead) lên tới hàng chục nghìn lần mỗi giây khi có nhiều layer.
// 2. Chờ đồng bộ GPU và phân bổ đệm lặp lại (GPU Stalls & Texture Reallocation):
//    - Khởi tạo lại kết cấu hoặc đổi FBO kích thước liên tục gây GPU stall và xé hình.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Phát lệnh Native OpenGL ES 3.0 trực tiếp từ C++ (Zero JS Middleware):
//    - Gọi trực tiếp các hàm GLES3 (glBindVertexArray, glDrawElements, glBufferSubData)
//      từ C++ WebAssembly, không trung gian qua JS.
// 2. Double-Buffering & Smart Texture Ping-Pong:
//    - Tái sử dụng vùng đệm FBO (sceneFbo_, passTargets_, bloomMipTargets_) căn chỉnh
//      theo kích thước canvas, triệt tiêu cấp phát lại trong vòng lặp render.
// ============================================================================
#pragma once
#include "types.h"
#include "arch.h"
#include "transfer.h"
#include "shared.h"
#include "ds.h"
#include "geom/dirty.h"
#include "property/box.h"
#include "manager.h"
#include "font.h"
#include "cache/tt.h"
#include "state.h"
namespace stockcut
{
    constexpr u32 MAX_GLYPH_CACHE_SLOTS = limits::Text::GLYPH_CACHE_SLOTS;
    constexpr u32 MAX_GLYPHS_PER_CACHED_RUN = limits::Text::MAX_RENDER_GLYPHS;
    constexpr u32 MAX_LINES_PER_CACHED_RUN = limits::Text::MAX_RENDER_LINES;
    struct GlyphQuad
    {
        float x;
        float y;
        float relX;
        float relY;
        float gw;
        float gh;
        float u0;
        float v0;
        float u1;
        float v1;
        u16 line;
        u16 atlasX;
        u16 atlasY;
        u16 width;
        u16 height;
    };
    struct GlyphRun
    {
        u32 glyphCount;
        u32 lineCount;
        u32 alignCode; // 0 = left, 1 = center, 2 = right, 3 = justify
        float lineHeight;
        float baselineOffset;
        float maxLineWidth;
        float totalLinesH;
        float ascender;
        float resolvedBaselineOffset;
        float alignFactor;
        float invGlyphCount;
        float anchorX;
        float anchorY;
        float supShift;
        float renderScale;
        u8 decoFlags;
        u8 hasExplicitWidth;
        u8 hasExplicitHeight;
        box::BoxPad pad;
        MultiArray<float, MAX_LINES_PER_CACHED_RUN> lineWidths;
        MultiArray<GlyphQuad, MAX_GLYPHS_PER_CACHED_RUN> glyphs;
    };
    enum FrameContractFlag : u32
    {
        FRAME_FLAG_NONE          = 0u,
        FRAME_FLAG_SEEKED        = 1u << 0,
        FRAME_FLAG_SCENE_INVALID = 1u << 1,
        FRAME_FLAG_TIME_TAINTED  = 1u << 2,
        FRAME_FLAG_HAS_POST_FX   = 1u << 3,
        FRAME_FLAG_BASS_ACTIVE   = 1u << 4,
        FRAME_FLAG_SPATIAL_DIRTY = 1u << 5,
        FRAME_FLAG_COMB_COUNT    = 1u << 6
    };

    consteval u32 canonicalize_contract_flags(u32 raw) noexcept
    {
        if (raw & FRAME_FLAG_BASS_ACTIVE)
            raw = (raw & ~FRAME_FLAG_BASS_ACTIVE) | FRAME_FLAG_TIME_TAINTED;
        if (raw & FRAME_FLAG_SCENE_INVALID)
            return FRAME_FLAG_SCENE_INVALID;
        if (raw & (FRAME_FLAG_SEEKED | FRAME_FLAG_HAS_POST_FX))
            return FRAME_FLAG_HAS_POST_FX | (raw & FRAME_FLAG_TIME_TAINTED);
        if ((raw & FRAME_FLAG_SPATIAL_DIRTY) == 0u)
            return FRAME_FLAG_NONE;
        return FRAME_FLAG_SPATIAL_DIRTY | (raw & FRAME_FLAG_TIME_TAINTED);
    }

    struct Telemetry;
    struct PassContext;

    // Self-contained per-viewport WebGL2 / Headless Renderer (Stockfish per-board autonomy: 0 mutable globals!)
    class Render
    {
    public:
        struct Impl;
        friend struct PassContext;

        Render() noexcept = default;
        Render(
            Position<>& pos,
            timeline::runtime::Timeline<>& rt,
            EngineManager& mgr,
            Telemetry* telem = nullptr,
            SharedState* shared = nullptr,
            RenderState* rstate = nullptr) noexcept;
        ~Render() noexcept;
        Render(const Render &) = delete;
        Render &operator=(const Render &) = delete;
        Render(Render &&other) noexcept : impl_(other.impl_) { other.impl_ = nullptr; }
        Render &operator=(Render &&other) noexcept;

        void bind_scene(
            Position<>& pos,
            timeline::runtime::Timeline<>& rt,
            EngineManager& mgr) noexcept;
        void bind_telemetry(
            Telemetry& telem,
            SharedState& shared,
            RenderState& rstate) noexcept;

        bool init(const char *canvasSelector = "#native-gl-canvas") noexcept;
        [[nodiscard]] bool has_context() const noexcept;
        void set_hw_caps(u32 capsMask) noexcept;
        [[nodiscard]] u32 get_hw_caps() const noexcept;
        void set_export_mode(bool enabled) noexcept;
        [[nodiscard]] bool is_export_mode() const noexcept;
        [[nodiscard]] static constexpr u32 get_arch_id() noexcept { return arch::kArchId; }
        void begin_frame(i32 width, i32 height, float r = 0.0f, float g = 0.0f, float b = 0.0f, float a = 1.0f) noexcept;
        void bind_static_texture(u32 slot, u32 texId, u32 width, u32 height) noexcept;

        // Thực thi 1 frame hoàn chỉnh trực tiếp trên GPU từ C++ theo Transfer:
        // - compositeMode == 1 -> Transfer::ZeroTransfer (ReuseScene)
        // - compositeMode == 2 -> Transfer::PartialTransfer (DirtyRedraw + glScissor + TransferQueue)
        // - compositeMode == 0 -> Transfer::FullTransfer (FullRedraw / RenderPass DAG)
        template <typename Mask = DefaultSlotMask>
        u32 execute_frame(
            u32 width, u32 height,
            u32 compositeMode,
            u32 useNativeRenderPlan,
            u32 commandCount,
            u32 staticPrefixCount,
            u32 staticKey,
            u32 dirtyRectCount,
            float bgR, float bgG, float bgB, float bgA,
            u32 blitToScreen) noexcept;

        // Unified Zero-JS Hot-Path Master Render
        template <typename Mask = DefaultSlotMask>
        u32 render_timeline_frame(
            double nowMs,
            u32 width, u32 height,
            u32 frameTick,
            u32 sceneValid,
            float bgR, float bgG, float bgB, float bgA,
            u32 blitToScreen) noexcept;

        void blit_scene_to_screen(u32 width, u32 height) noexcept;
        void render_selection_overlay(
            float stageW, float stageH,
            const void* segsPtr, u32 segCount, float dx, float dy,
            float lineThick) noexcept;
        void sync_glyph_atlas() noexcept;
        u32 alloc_texture() noexcept;
        void bind_texture(u32 texId) noexcept;
        void free_texture(u32 texId) noexcept;
        void prepare_texture_upload(u32 texId, bool flipY, bool premulAlpha) noexcept;
        void notify_slot_media_updated(u32 slot) noexcept;

        // Smart Reflex VSync & Continuous Self-Evaluating Frame JIT API (Single-Owner Worker rAF)
        u32 on_vsync_begin(double vsyncTs, u32 isInteractive) noexcept;
        [[nodiscard]] float get_late_latch_ms() const noexcept;
        [[nodiscard]] float get_vsync_period_ms() const noexcept;
        u32 step_jit_lookahead(double nowMs, double horizonMs) noexcept;
        u32 read_scene_rgba(u8* dstRgba, u32 width, u32 height) noexcept;

        // Isolated Anonymous C++ Effect Preview (Zero disturbance of live project / sceneFbo, Zero effect hardcodes)
        u32 render_effect_preview(
            const char* effectId,
            u32 srcTexId,
            u32 width,
            u32 height,
            double nowMs,
            double durMs,
            float bassLevelOverride,
            i32 bassHitOverride,
            u8* dstRgba) noexcept;

        static constexpr u32 kTexArrayTierCount = 4u;
        static constexpr MultiArray<u32, 4> kTexArrayTierDim = arch::kTexArrayTierDim;

        struct TexArrayRef {
            u32   texId;    //  0.. 3 : Source GL_TEXTURE_2D handle (0 = empty bucket)
            u16   tier;     //  4.. 5 : 0..3 = GL_TEXTURE_2D_ARRAY tier, 4 = live dynamic GL_TEXTURE_2D
            u16   slice;    //  6.. 7 : Slice index (< 2048) or 0xFFFFu for dynamic 2D texture
            float uvScaleX; //  8..11 : origW / tierDim (tier < 4) OR raw origW (tier == 4)
            float uvScaleY; // 12..15 : origH / tierDim (tier < 4) OR raw origH (tier == 4)

            [[nodiscard]] [[gnu::always_inline]] constexpr bool is_array_slice() const noexcept {
                return tier < kTexArrayTierCount && slice < 2048u;
            }
            [[nodiscard]] [[gnu::always_inline]] constexpr float nat_width() const noexcept {
                return (tier < kTexArrayTierCount) ? (uvScaleX * static_cast<float>(kTexArrayTierDim[tier])) : uvScaleX;
            }
            [[nodiscard]] [[gnu::always_inline]] constexpr float nat_height() const noexcept {
                return (tier < kTexArrayTierCount) ? (uvScaleY * static_cast<float>(kTexArrayTierDim[tier])) : uvScaleY;
            }
        };
        static_assert(sizeof(TexArrayRef) == 16 && std::is_standard_layout_v<TexArrayRef>);

        bool register_texture_dims(u32 texId, u32 width, u32 height, bool isDynamic = false) noexcept;
        bool register_planar_video_textures(u32 yTexId, u32 uvTexId, u32 width, u32 height, u32 yuvMatrixMode = 0u) noexcept;
        bool upload_compressed_texture_array_slice(u32 texId, u32 glFormat, u32 width, u32 height, u32 mipCount, const u8* packedMips, const u32* mipSizes) noexcept;
        [[nodiscard]] const TexArrayRef* lookup_texture_array(u32 texId) const noexcept;
        [[nodiscard]] u32 get_tex_array_handle(u32 tier) const noexcept;
        [[nodiscard]] u32 get_tex_array_slice_count(u32 tier) const noexcept;
        void set_texture_opaque(u32 texId, bool isOpaque) noexcept;
        [[nodiscard]] bool is_texture_opaque(u32 texId) const noexcept;
        [[nodiscard]] u32 get_glyph_atlas_tex_id() const noexcept;
        [[nodiscard]] u32 get_scene_fbo_id() const noexcept;
        [[nodiscard]] u32 get_scene_tex_id() const noexcept;
        [[nodiscard]] u32 get_scene_w() const noexcept;
        [[nodiscard]] u32 get_scene_h() const noexcept;
        [[nodiscard]] GLuint get_quad_vao() const noexcept;

        void store_glyph_cache(
            u32 cacheSlot,
            const float *glyphDataF32,
            u32 glyphCount,
            const float *lineWidthsF32,
            u32 lineCount,
            float lineHeight,
            u32 alignCode,
            float baselineOffset) noexcept;
        [[nodiscard]] float *get_glyph_upload_scratch() noexcept;
        [[nodiscard]] float *get_line_widths_scratch() noexcept;
        void set_slot_texture(u32 slot, u32 texId) noexcept;
        [[nodiscard]] u32 get_slot_texture(u32 slot) const noexcept;
        u32 rasterize_path_slot(
            u32 slot, u32 cw, u32 ch,
            float vbX, float vbY, float vbW, float vbH,
            u32 fillRgba, u32 strokeRgba, float strokeWidth,
            u32 fillRule, u32 lineCap) noexcept;
        [[nodiscard]] u32 get_path_raster_dim(u32 slot) const noexcept;
        bool ensure_path_slot_resolution(u32 slot, float screenW, float screenH) noexcept;
        void set_resource_texture(u32 resourceId, u32 texId) noexcept;
        [[nodiscard]] u32 get_resource_texture(u32 resourceId) const noexcept;
        void set_slot_glyph_cache(u32 slot, u32 cacheSlot) noexcept;
        [[nodiscard]] u32 get_glyph_cache_count(u32 cacheSlot) const noexcept;
        [[nodiscard]] const GlyphRun &get_glyph_cache_run(u32 cacheSlot) noexcept;
        void reset_project_state() noexcept;
        [[nodiscard]] u32 get_slot_glyph_cache(u32 slot) const noexcept;
        void set_slot_text_source(u32 slot, const char *utf8, u32 utf8Len, const char *fontFamily) noexcept;
        void invalidate_all_text_caches() noexcept;
        void schedule_project_fonts() noexcept;
        void invalidate_slot_text_cache(u32 slot) noexcept;
        void ensure_slot_text_shaped(u32 slot, float sx) noexcept;
        [[nodiscard]] cache::TT<cache::GpuSurface, 4, 4>& get_gpu_surface_tt() noexcept;
        [[nodiscard]] cache::ZPyramid<>& get_zobrist_pyramid() noexcept;
        [[nodiscard]] FrameDirty<MAX_TIMELINE_SLOTS>& frame_dirty() noexcept;
        [[nodiscard]] u32* get_slot_textures_ptr() noexcept;
        [[nodiscard]] GLuint get_instanced_program() const noexcept;
        [[nodiscard]] GLuint get_instanced_opaque_program() const noexcept;

        // 4K Adaptive Chunking & PBO Stitch helpers (owned per-Render, 0 globals!)
        u32 compute_chunk_grid(u32 fullW, u32 fullH, u32 haloPx, u32 cacheBudgetBytes) noexcept;
        [[nodiscard]] u32 chunk_grid_count() const noexcept;
        [[nodiscard]] u32 chunk_grid_dirty_count() const noexcept;
        void fill_chunk_slab(u32 chunkIdx, u32 frameSeq, SlabHeader* outHdr) const noexcept;
        u32 stitch_chunk_pbo(u32 targetTexId, const SlabHeader* hdr, const u8* rgbaPixels) noexcept;

    private:
        Impl& ensure_impl() noexcept;
        Impl* impl_ = nullptr;
    };

    // Single-canvas WASM shell accessor (analogous to timeline_position() / projectRuntime())
    Render& default_render() noexcept;
} // namespace stockcut
