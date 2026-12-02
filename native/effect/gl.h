// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Khởi tạo và biên dịch Shader phân mảnh:
//    - Tự viết logic biên dịch shader ở từng file gây trùng lặp và khó kiểm soát lỗi.
// 2. Đồng bộ thuộc tính Quad và Uniform Locations:
//    - Cần quy chuẩn hóa Vertex Shader fullscreen quad chuẩn ES 3.00 để tái sử dụng s_quadVao.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Single Shader Pipeline Utility:
//    - Cung cấp hàm link_effect_program và bind_effect_program_input dùng chung toàn bộ C++.
// 2. Chuẩn hóa Vertex Shader ES 3.00 đồng nhất:
//    - Toàn bộ effect và post-process dùng chung kQuadVS, xuất ra v_uv [0, 1] chính xác.
// ============================================================================
#pragma once
#include "ds.h"
#include "render/state.h"
#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include <emscripten.h>
#include <cstdio>
namespace stockcut {
namespace effect {
constexpr u32 SHADER_INFO_LOG_CAP = 1024;
constexpr u32 STATIC_TEXTURE_SLOT_CAP = limits::Gpu::MAX_TEX_UNITS;

struct StaticTextureSlot {
    GLuint texId = 0;
    u32 width = 0;
    u32 height = 0;
};

struct alignas(64) StaticTextureRegistry {
    MultiArray<StaticTextureSlot, STATIC_TEXTURE_SLOT_CAP> slots{};
    MultiArray<GLuint, STATIC_TEXTURE_SLOT_CAP> defaultTex{};

    inline void register_slot(u32 slot, u32 texId, u32 width, u32 height) noexcept {
        assert(slot < STATIC_TEXTURE_SLOT_CAP);
        slots[slot].texId = static_cast<GLuint>(texId);
        slots[slot].width = width;
        slots[slot].height = height;
        if (texId != 0) {
            glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(texId));
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            // Slot 3 = RainMap_Camera_Trail (clamp), Slots 0/1/2 = noise/streaks/small_medium (repeat)
            const GLint wrapMode = (slot == 3u) ? GL_CLAMP_TO_EDGE : GL_REPEAT;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrapMode);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrapMode);
            glGenerateMipmap(GL_TEXTURE_2D);
            render::g_gpuState.invalidate_texture<0>();
        }
    }

    inline GLuint get_or_default(u32 slot) noexcept {
        assert(slot < STATIC_TEXTURE_SLOT_CAP);
        if (slots[slot].texId != 0) return slots[slot].texId;
        if (defaultTex[slot] != 0) return defaultTex[slot];
        GLuint fb = 0;
        glGenTextures(1, &fb);
        if (!fb) return 0;
        glBindTexture(GL_TEXTURE_2D, fb);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        const GLint wrapMode = (slot == 3u) ? GL_CLAMP_TO_EDGE : GL_REPEAT;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrapMode);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrapMode);
        u8 rgba[4] = { 128, 128, 128, 255 };
        if (slot == 1u) {
            rgba[0] = 0; rgba[1] = 0; rgba[2] = 0; rgba[3] = 0; // Transparent streaks default
        } else if (slot == 2u || slot == 3u) {
            rgba[0] = 128; rgba[1] = 127; rgba[2] = 255; rgba[3] = 255; // Flat normal default
        }
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        render::g_gpuState.invalidate_texture<0>();
        defaultTex[slot] = fb;
        return fb;
    }
};

inline StaticTextureRegistry& static_texture_registry() noexcept {
    static StaticTextureRegistry s_reg{};
    return s_reg;
}

inline void register_static_texture(u32 slot, u32 texId, u32 width, u32 height) noexcept {
    static_texture_registry().register_slot(slot, texId, width, height);
}

inline GLuint get_static_texture(u32 slot) noexcept {
    return static_texture_registry().get_or_default(slot);
}
inline constexpr const char* kQuadVS = R"(#version 300 es
out vec2 v_uv;
void main() {
    vec2 uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)";
// Unified Item-Space Quad & Parametric Grid Mesh Vertex Shader (vertexless gl_VertexID):
// - u_gridN <= 1: 4-vertex GL_TRIANGLE_STRIP quad (0 overhead).
// - u_gridN >  1: N x N x 6 GL_TRIANGLES tessellated mesh for 3D curved deformation (Page Curl / Cloth).
inline constexpr const char* kItemQuadVS = R"(#version 300 es
uniform vec4 u_quadRect;   // (x, y, w, h) viewport px (Y-down)
uniform vec4 u_quadXform;  // (pivotX, pivotY, rotRad, padPx)
uniform vec3 u_invResZ;    // (2.0 / targetW, -2.0 / targetH, ndcZ)
uniform int  u_gridN;      // <=1: 4-vtx strip, >1: NxN triangle grid
out vec2 v_uv;
void main() {
    vec2 unitPos;
    if (u_gridN <= 1) {
        unitPos = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    } else {
        int triVert = gl_VertexID % 6;
        int cellIdx = gl_VertexID / 6;
        int cx = cellIdx % u_gridN;
        int cy = cellIdx / u_gridN;
        int ox = (triVert == 1 || triVert == 3 || triVert == 4) ? 1 : 0;
        int oy = (triVert == 2 || triVert == 4 || triVert == 5) ? 1 : 0;
        unitPos = vec2(float(cx + ox), float(cy + oy)) / float(u_gridN);
    }
    float pad = u_quadXform.w;
    vec2 expOrigin = u_quadRect.xy - vec2(pad);
    vec2 expSize = u_quadRect.zw + vec2(pad * 2.0);
    vec2 pixelPos = expOrigin + unitPos * expSize;
    v_uv = (pixelPos - u_quadRect.xy) / max(u_quadRect.zw, vec2(1.0));
    vec2 localPos = pixelPos - u_quadXform.xy;
    float c = cos(u_quadXform.z);
    float s = sin(u_quadXform.z);
    vec2 worldPos = vec2(localPos.x * c - localPos.y * s, localPos.x * s + localPos.y * c) + u_quadXform.xy;
    gl_Position = vec4(worldPos * u_invResZ.xy + vec2(-1.0, 1.0), u_invResZ.z, 1.0);
}
)";
// Hardware-Instanced Dirty-Tile Quad Vertex Shader (Spatial<16,16> SWAR Disjoint Tile Quads -> 0 glScissor bloat!)
// Identical `out vec2 v_uv;` interface as kQuadVS so ANY post-FX / copy fragment shader runs unmodified!
inline constexpr const char* kTileQuadVS = R"(#version 300 es
layout(location = 0) in vec4 a_tileUvRect; // (u0, v0, du, dv) in [0,1] GL UV space
out vec2 v_uv;
void main() {
    vec2 unit = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec2 uv = a_tileUvRect.xy + unit * a_tileUvRect.zw;
    v_uv = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)";
// Hardware-Instanced Mega-Item-FX Vertex Shader (32B Half-Cacheline ItemFxInstance, bit-exact float32 rotRad!)
inline constexpr const char* kItemBatchInstancedVS = R"(#version 300 es
layout(location = 0) in vec4 a_rect;     // (x_q4, y_q4, w_q4, h_q4) 1/4 px
layout(location = 1) in vec2 a_pivot;    // (pivotX_q4, pivotY_q4) 1/4 px
layout(location = 2) in float a_rotRad;  // exact float32 rotation (bit-exact cos/sin!)
layout(location = 3) in vec4 a_aux;      // (uvScaleX_u16, uvScaleY_u16, padPx_q4, ndcZ_u16)
layout(location = 4) in uvec2 a_meta;    // (packedMeta, colorPacked)
uniform vec2 u_invRes;                   // (2.0 / targetW, -2.0 / targetH)
out vec2 v_uv;
flat out vec3 v_texScale;                // (uvScaleX, uvScaleY, halfTexel)
flat out mediump vec4 v_color;           // (r, g, b, alpha)
flat out ivec4 v_info;                   // (texTier, texSlice, mode, fxChainId)
flat out int v_baseOff;                  // tapeOff
void main() {
    vec2 unitPos = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vec4 r = a_rect * 0.25;
    float pad = a_aux.z * 0.25;
    vec2 expOrigin = r.xy - vec2(pad);
    vec2 expSize = r.zw + vec2(pad * 2.0);
    vec2 pixelPos = expOrigin + unitPos * expSize;
    v_uv = (pixelPos - r.xy) / max(r.zw, vec2(1.0));
    vec2 pivot = a_pivot * 0.25;
    vec2 localPos = pixelPos - pivot;
    float c = cos(a_rotRad);
    float s = sin(a_rotRad);
    vec2 worldPos = vec2(localPos.x * c - localPos.y * s, localPos.x * s + localPos.y * c) + pivot;
    float ndcZ = a_aux.w * (2.0 / 65535.0) - 1.0;
    gl_Position = vec4(worldPos * u_invRes + vec2(-1.0, 1.0), ndcZ, 1.0);
    uint pm = a_meta.x;
    int texSlice  = int(pm & 0xFFFu);
    int texTier   = int((pm >> 12u) & 0x7u);
    int mode      = int((pm >> 15u) & 0x3u);
    int fxChainId = int((pm >> 17u) & 0x1Fu);
    v_info = ivec4(texTier, texSlice, mode, fxChainId);
    v_baseOff = int((pm >> 22u) & 0x3FFu);
    const float kHalfTex[5] = float[5](0.5 / 512.0, 0.5 / 1024.0, 0.5 / 2048.0, 0.5 / 4096.0, 0.0);
    v_texScale = vec3(a_aux.xy * (1.0 / 65535.0), kHalfTex[min(texTier, 4)]);
    uint cp = a_meta.y;
    v_color = vec4(
        float(cp & 0xFFu) * (1.0 / 255.0),
        float((cp >> 8u) & 0xFFu) * (1.0 / 255.0),
        float((cp >> 16u) & 0xFFu) * (1.0 / 255.0),
        float((cp >> 24u) & 0xFFu) * (1.0 / 255.0)
    );
}
)";
inline GLuint compile_shader_stage(GLenum type, const char* src) noexcept {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        MultiArray<char, SHADER_INFO_LOG_CAP> infoLog;
        infoLog[0] = '\0';
        glGetShaderInfoLog(shader, static_cast<GLsizei>(SHADER_INFO_LOG_CAP), nullptr, infoLog.data());
        std::printf("[FX Shader Error] Compile failed: %s\n", infoLog.data());
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}
inline GLuint link_effect_program(const char* vsSrc, const char* fsSrc) noexcept {
    GLuint vs = compile_shader_stage(GL_VERTEX_SHADER, vsSrc ? vsSrc : kQuadVS);
    GLuint fs = compile_shader_stage(GL_FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        MultiArray<char, SHADER_INFO_LOG_CAP> infoLog{};
        glGetProgramInfoLog(prog, static_cast<GLsizei>(SHADER_INFO_LOG_CAP), nullptr, infoLog.data());
        std::printf("[FX Program Error] Link failed: %s\n", infoLog.data());
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}
// Non-blocking Parallel Shader Compile/Link Job (KHR_parallel_shader_compile -> 0ms VSync hitch!)
struct AsyncProgramJob {
    GLuint prog = 0u;
    GLuint vs   = 0u;
    GLuint fs   = 0u;
};
inline AsyncProgramJob begin_link_effect_program_async(const char* vsSrc, const char* fsSrc) noexcept {
    AsyncProgramJob job{};
    if (!fsSrc) return job;
    job.vs = glCreateShader(GL_VERTEX_SHADER);
    job.fs = glCreateShader(GL_FRAGMENT_SHADER);
    if (!job.vs || !job.fs) {
        if (job.vs) glDeleteShader(job.vs);
        if (job.fs) glDeleteShader(job.fs);
        return AsyncProgramJob{};
    }
    const char* effVs = vsSrc ? vsSrc : kQuadVS;
    glShaderSource(job.vs, 1, &effVs, nullptr);
    glCompileShader(job.vs);
    glShaderSource(job.fs, 1, &fsSrc, nullptr);
    glCompileShader(job.fs);
    job.prog = glCreateProgram();
    if (!job.prog) {
        glDeleteShader(job.vs);
        glDeleteShader(job.fs);
        return AsyncProgramJob{};
    }
    glAttachShader(job.prog, job.vs);
    glAttachShader(job.prog, job.fs);
    // Do NOT call glGetShaderiv/glGetProgramiv synchronously here: allows ANGLE/D3D11 background thread compile!
    glLinkProgram(job.prog);
    return job;
}
inline bool is_async_program_ready(const AsyncProgramJob& job) noexcept {
    if (job.prog == 0u) return false;
    const int done = EM_ASM_INT({
        const gl = (typeof GL !== 'undefined' && GL.currentContext) ? GL.currentContext.GLctx : null;
        if (!gl || !gl.__scParallelExt) return 1;
        const p = GL.programs[$0];
        if (!p) return 0;
        return gl.getProgramParameter(p, gl.__scParallelExt.COMPLETION_STATUS_KHR) ? 1 : 0;
    }, static_cast<u32>(job.prog));
    return done != 0;
}
inline GLuint finalize_async_program(AsyncProgramJob& job) noexcept {
    if (job.prog == 0u) return 0u;
    if (job.vs) { glDeleteShader(job.vs); job.vs = 0u; }
    if (job.fs) { glDeleteShader(job.fs); job.fs = 0u; }
    GLint linked = 0;
    glGetProgramiv(job.prog, GL_LINK_STATUS, &linked);
    const GLuint outProg = job.prog;
    job.prog = 0u;
    if (!linked) {
        MultiArray<char, SHADER_INFO_LOG_CAP> infoLog{};
        glGetProgramInfoLog(outProg, static_cast<GLsizei>(SHADER_INFO_LOG_CAP), nullptr, infoLog.data());
        std::printf("[FX Async Program Error] Link failed: %s\n", infoLog.data());
        glDeleteProgram(outProg);
        return 0u;
    }
    return outProg;
}
inline void bind_effect_program_input(
    GLuint prog, GLuint inTex, GLint locRes, u32 width, u32 height,
    u16& cachedResW, u16& cachedResH
) noexcept {
    render::g_gpuState.use_program(prog);
    render::g_gpuState.bind_texture<0>(inTex);
    if (locRes >= 0 && (cachedResW != static_cast<u16>(width) || cachedResH != static_cast<u16>(height))) {
        glUniform2f(locRes, static_cast<float>(width), static_cast<float>(height));
        cachedResW = static_cast<u16>(width);
        cachedResH = static_cast<u16>(height);
    }
}
} // namespace effect
} // namespace stockcut
#endif
