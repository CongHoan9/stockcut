// ============================================================================
// native/render/state.h
// SINGLE-BACKEND PURE WEBGL2 / GLES3 HARDWARE STATE TRACKER
// Zero multi-backend fragmentation, zero redundant GL state calls
// ============================================================================
#pragma once
#include "ds.h"
#include <cstring>

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include <emscripten.h>
#include <emscripten/html5.h>
#define STOCKCUT_HAS_GLES3 1
#elif defined(STOCKCUT_DESKTOP_GLES3)
#include <GLES3/gl3.h>
#include <chrono>
#define STOCKCUT_HAS_GLES3 1
#else
#include <chrono>
using GLuint = stockcut::u32;
using GLint = stockcut::i32;
using GLenum = stockcut::u32;
using GLsizei = stockcut::i32;
using GLsizeiptr = stockcut::u32;
using GLintptr = stockcut::u32;
#endif

namespace stockcut {
namespace render {

#if defined(STOCKCUT_HAS_GLES3)
struct alignas(64) StateManager {
    MultiArray<GLuint, 8> currentTex{};
    MultiArray<GLuint, 4> currentTexArray{};
    MultiArray<GLuint, 8> currentUbo{};
    MultiArray<GLintptr, 8> currentUboOffset{};
    MultiArray<GLsizeiptr, 8> currentUboSize{};
    GLuint currentProgram = 0;
    GLuint currentFbo = 0xFFFFFFFF;
    GLuint currentVao = 0;
    u32 currentViewportW = 0;
    u32 currentViewportH = 0;
    GLenum currentActiveTexUnit = GL_TEXTURE0;
    GLenum blendSrcRGB = 0;
    GLenum blendDstRGB = 0;
    GLenum blendSrcAlpha = 0;
    GLenum blendDstAlpha = 0;
    bool blendEnabled = false;
    bool scissorEnabled = false;
    bool depthTestEnabled = false;
    bool depthWriteEnabled = true;
    i8   unpackFlipY = -1;
    i8   unpackPremulAlpha = -1;
    i32  unpackAlignment = -1;
    i32  unpackRowLength = -1;

    static inline bool init_hardware_context(const char* canvasSelector) noexcept {
#if defined(__EMSCRIPTEN__)
        EmscriptenWebGLContextAttributes attrs;
        emscripten_webgl_init_context_attributes(&attrs);
        attrs.majorVersion = 2;
        attrs.minorVersion = 0;
        attrs.alpha = false; // Opaque DXGI Flip-Model DirectComposition Overlay (zero DOM blend, hardware VSync!)
        attrs.depth = true;
        attrs.stencil = false;
        attrs.antialias = false;
        attrs.premultipliedAlpha = true;
        attrs.preserveDrawingBuffer = false; // Zero-Copy SwapChain Flip (saves 66.36 MB/frame at 4K)
        attrs.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;
        const char* selector = canvasSelector ? canvasSelector : "#engine-canvas";
        EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx = emscripten_webgl_create_context(selector, &attrs);
        if (ctx <= 0 && std::strcmp(selector, "#native-gl-canvas") != 0) {
            ctx = emscripten_webgl_create_context("#native-gl-canvas", &attrs);
        }
        if (ctx <= 0) {
            ctx = EM_ASM_INT({
                if (typeof Module !== 'undefined' && Module.canvas && typeof GL !== 'undefined' && GL.createContext) {
                    return GL.createContext(Module.canvas, {
                        majorVersion: 2,
                        minorVersion: 0,
                        alpha: false,
                        depth: true,
                        stencil: false,
                        antialias: false,
                        premultipliedAlpha: true,
                        preserveDrawingBuffer: false,
                        desynchronized: false,
                        powerPreference: 'high-performance'
                    });
                }
                return 0;
            });
        }
        if (ctx <= 0) {
            return false;
        }
        emscripten_webgl_make_context_current(ctx);
        emscripten_webgl_enable_extension(ctx, "EXT_color_buffer_float");
        emscripten_webgl_enable_extension(ctx, "EXT_disjoint_timer_query_webgl2");
        emscripten_webgl_enable_extension(ctx, "KHR_parallel_shader_compile");
        return true;
#else
        (void)canvasSelector;
        return true;
#endif
    }

    static inline double now_ms() noexcept {
#if defined(__EMSCRIPTEN__)
        return emscripten_get_now();
#else
        using Clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
#endif
    }

    inline void reset() noexcept {
        currentProgram = 0;
        currentFbo = 0xFFFFFFFF;
        currentVao = 0;
        currentTex.fill(0xFFFFFFFF);
        currentTexArray.fill(0xFFFFFFFF);
        currentUbo.fill(0);
        currentUboOffset.fill(0);
        currentUboSize.fill(0);
        currentViewportW = 0;
        currentViewportH = 0;
        // Sentinel != GL_TEXTURE0..7: forces glActiveTexture on next bind after reset/project switch!
        currentActiveTexUnit = 0;
        blendSrcRGB = 0;
        blendDstRGB = 0;
        blendSrcAlpha = 0;
        blendDstAlpha = 0;
#if defined(__EMSCRIPTEN__)
        if (emscripten_webgl_get_current_context() > 0) {
            glDisable(GL_BLEND);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
        }
#endif
        blendEnabled = false;
        scissorEnabled = false;
        depthTestEnabled = false;
        depthWriteEnabled = true;
        unpackFlipY = -1;
        unpackPremulAlpha = -1;
        unpackAlignment = -1;
        unpackRowLength = -1;
    }

    // RAII / Cached PixelStore unpack hygiene (eliminates UNPACK_FLIP_Y_WEBGL & PREMULTIPLY leaks!)
    inline void set_unpack_state(bool flipY, bool premulAlpha, i32 alignment = 4, i32 rowLength = 0) noexcept {
        constexpr GLenum kUnpackFlipY       = 0x9240u;
        constexpr GLenum kUnpackPremulAlpha = 0x9241u;
        const i8 fy = flipY ? 1 : 0;
        const i8 pm = premulAlpha ? 1 : 0;
        if (unpackFlipY != fy) {
            glPixelStorei(kUnpackFlipY, fy);
            unpackFlipY = fy;
        }
        if (unpackPremulAlpha != pm) {
            glPixelStorei(kUnpackPremulAlpha, pm);
            unpackPremulAlpha = pm;
        }
        if (unpackAlignment != alignment) {
            glPixelStorei(GL_UNPACK_ALIGNMENT, alignment);
            unpackAlignment = alignment;
        }
        if (unpackRowLength != rowLength) {
            glPixelStorei(GL_UNPACK_ROW_LENGTH, rowLength);
            unpackRowLength = rowLength;
        }
    }

    inline void use_program(GLuint prog) noexcept {
        if (currentProgram != prog) {
            glUseProgram(prog);
            currentProgram = prog;
        }
    }

    inline void bind_framebuffer(GLuint fbo, u32 w, u32 h) noexcept {
        if (currentFbo != fbo) {
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            currentFbo = fbo;
        }
        if (currentViewportW != w || currentViewportH != h) {
            glViewport(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
            currentViewportW = w;
            currentViewportH = h;
        }
    }

    // TRỤ CỘT 2: TILE SRAM DISCARD VIA GLINVALIDATEFRAMEBUFFER
    // Báo cho Hardware Tile Engine hủy tile SRAM tại chỗ, triệt tiêu xả VRAM ngoài
    inline void discard_color_attachment(GLenum target = GL_FRAMEBUFFER) noexcept {
        constexpr GLenum attachment = GL_COLOR_ATTACHMENT0;
        glInvalidateFramebuffer(target, 1, &attachment);
    }

    inline void discard_attachments(GLenum target, GLsizei numAttachments, const GLenum* attachments) noexcept {
        assert(numAttachments > 0 && attachments != nullptr);
        glInvalidateFramebuffer(target, numAttachments, attachments);
    }

    inline void bind_vao(GLuint vao) noexcept {
        if (currentVao != vao) {
            glBindVertexArray(vao);
            currentVao = vao;
        }
    }

    template <bool Enable>
    inline void set_blend() noexcept {
        if (blendEnabled != Enable) {
            if constexpr (Enable) {
                glEnable(GL_BLEND);
            } else {
                glDisable(GL_BLEND);
            }
            blendEnabled = Enable;
        }
    }

    // Zero-Redundant Blend Mode State Switching
    inline void set_blend_func_separate(GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha) noexcept {
        if (blendSrcRGB != srcRGB || blendDstRGB != dstRGB ||
            blendSrcAlpha != srcAlpha || blendDstAlpha != dstAlpha) {
            glBlendFuncSeparate(srcRGB, dstRGB, srcAlpha, dstAlpha);
            blendSrcRGB = srcRGB;
            blendDstRGB = dstRGB;
            blendSrcAlpha = srcAlpha;
            blendDstAlpha = dstAlpha;
        }
    }

    template <bool Enable>
    inline void set_scissor() noexcept {
        if (scissorEnabled != Enable) {
            if constexpr (Enable) {
                glEnable(GL_SCISSOR_TEST);
            } else {
                glDisable(GL_SCISSOR_TEST);
            }
            scissorEnabled = Enable;
        }
    }

    template <bool Enable>
    inline void set_depth_test() noexcept {
        if (depthTestEnabled != Enable) {
            if constexpr (Enable) {
                glEnable(GL_DEPTH_TEST);
            } else {
                glDisable(GL_DEPTH_TEST);
            }
            depthTestEnabled = Enable;
        }
    }

    template <bool Enable>
    inline void set_depth_write() noexcept {
        if (depthWriteEnabled != Enable) {
            glDepthMask(Enable ? GL_TRUE : GL_FALSE);
            depthWriteEnabled = Enable;
        }
    }

    inline void discard_depth_attachment(GLuint fbo) noexcept {
        const GLenum attachment = (fbo == 0u) ? GL_DEPTH : GL_DEPTH_ATTACHMENT;
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &attachment);
    }

    // TRỤ CỘT 1: ZERO-REDUNDANT UNIFORM BUFFER OBJECT (UBO) RANGE BINDING (Contract: slot < 8)
    inline void bind_ubo_range(u32 slot, GLuint ubo, GLintptr offset, GLsizeiptr size) noexcept {
        assert(slot < 8u);
        if (currentUbo[slot] != ubo || currentUboOffset[slot] != offset || currentUboSize[slot] != size) {
            glBindBufferRange(GL_UNIFORM_BUFFER, slot, ubo, offset, size);
            currentUbo[slot] = ubo;
            currentUboOffset[slot] = offset;
            currentUboSize[slot] = size;
        }
    }

    inline void bind_ubo_base(u32 slot, GLuint ubo) noexcept {
        assert(slot < 8u);
        if (currentUbo[slot] != ubo || currentUboOffset[slot] != 0) {
            glBindBufferBase(GL_UNIFORM_BUFFER, slot, ubo);
            currentUbo[slot] = ubo;
            currentUboOffset[slot] = 0;
            currentUboSize[slot] = 0;
        }
    }

    inline void bind_texture_array_dynamic(u32 unitIdx, GLuint texArr) noexcept {
        assert(unitIdx < 4u);
        const GLenum unit = GL_TEXTURE0 + unitIdx;
        if (currentActiveTexUnit != unit) {
            glActiveTexture(unit);
            currentActiveTexUnit = unit;
        }
        if (currentTexArray[unitIdx] != texArr) {
            glBindTexture(GL_TEXTURE_2D_ARRAY, texArr);
            currentTexArray[unitIdx] = texArr;
        }
    }

    inline void invalidate_texture_array(u32 unitIdx) noexcept {
        assert(unitIdx < 4u);
        currentTexArray[unitIdx] = 0xFFFFFFFF;
    }

    template <u32 Unit = 0>
    inline void bind_texture(GLuint tex) noexcept {
        static_assert(Unit < 8, "Texture unit must be < 8");
        constexpr GLenum glUnit = GL_TEXTURE0 + Unit;
        if (currentActiveTexUnit != glUnit) {
            glActiveTexture(glUnit);
            currentActiveTexUnit = glUnit;
        }
        if (currentTex[Unit] != tex) {
            glBindTexture(GL_TEXTURE_2D, tex);
            currentTex[Unit] = tex;
        }
    }

    inline void bind_texture_dynamic(u32 unitIdx, GLuint tex) noexcept {
        assert(unitIdx < 8u);
        const GLenum unit = GL_TEXTURE0 + unitIdx;
        if (currentActiveTexUnit != unit) {
            glActiveTexture(unit);
            currentActiveTexUnit = unit;
        }
        if (currentTex[unitIdx] != tex) {
            glBindTexture(GL_TEXTURE_2D, tex);
            currentTex[unitIdx] = tex;
        }
    }

    template <u32 Unit = 0>
    inline void invalidate_texture() noexcept {
        static_assert(Unit < 8, "Texture unit must be < 8");
        currentTex[Unit] = 0xFFFFFFFF;
    }

    inline void invalidate_fbo() noexcept {
        currentFbo = 0xFFFFFFFF;
        currentViewportW = 0;
        currentViewportH = 0;
    }

    inline void invalidate_vao() noexcept {
        currentVao = 0;
    }

    inline void invalidate_all() noexcept {
        reset();
    }
};

extern StateManager g_gpuState;

#endif // defined(STOCKCUT_HAS_GLES3)

} // namespace render
} // namespace stockcut
