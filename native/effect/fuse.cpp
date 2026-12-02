// ============================================================================
// native/effect/fusion_kernel.cpp
// ANONYMOUS 3-TIER EFFECT FUSION KERNEL IMPLEMENTATION
// ----------------------------------------------------------------------------
// Replaces legacy dispatch.cpp + 10 standalone per-effect GLSL program files.
// 100% visual fidelity preserved (GEMINI.md Rule 8) — every shader formula is
// expressed as a pure ABI_UV / ABI_SAMPLE / ABI_COLOR GLSL ES 3.00 function
// reading from flat std140 UBO `u_tape[]` + shared 256x256 `u_noiseAtlas`.
// ============================================================================
#include "fuse.h"
#include "gl.h"
#include "graph.h"
#include "../render/spec.h"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace stockcut {
namespace effect {

using namespace stockcut::effect_algebra;

namespace {

// ============================================================================
// 1. BULK-MEMORY ZERO-ALLOCATION STRING APPEND HELPER FOR GLSL MEGA-SHADER SYNTH
// ============================================================================
struct GlslWriter {
    char* buf;
    u32   cap;
    u32   len;

    [[gnu::always_inline]] inline void append_n(const char* s, u32 n) noexcept {
        if (!s || n == 0u || len + 1u >= cap) return;
        const u32 avail = cap - 1u - len;
        const u32 cp = (n < avail) ? n : avail;
        std::memcpy(buf + len, s, cp);
        len += cp;
        buf[len] = '\0';
    }

    template <usize N>
    [[gnu::always_inline]] inline void append_lit(const char (&lit)[N]) noexcept {
        static_assert(N >= 1u);
        append_n(lit, static_cast<u32>(N - 1u));
    }

    inline void append(const char* s) noexcept {
        if (!s) return;
        append_n(s, static_cast<u32>(std::strlen(s)));
    }

    inline void append_u32(u32 v) noexcept {
        char tmp[16];
        u32 n = 0u;
        if (v == 0u) {
            tmp[n++] = '0';
        } else {
            while (v > 0u && n < 15u) {
                tmp[n++] = static_cast<char>('0' + (v % 10u));
                v /= 10u;
            }
        }
        if (len + n >= cap) {
            n = (len + 1u < cap) ? (cap - 1u - len) : 0u;
        }
        while (n > 0u) {
            buf[len++] = tmp[--n];
        }
        if (len < cap) buf[len] = '\0';
    }
};

// Order-sensitive 64-bit SplitMix64 Zobrist mixer
[[nodiscard]] [[gnu::always_inline]] inline u64 splitmix64(u64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

[[nodiscard]] [[gnu::always_inline]] inline u64 rotl64(u64 x, u32 r) noexcept {
    return (x << r) | (x >> (64u - r));
}

// ============================================================================
// 2. PURE GLSL ES 3.00 HELPER & KERNEL SNIPPETS (ZERO UNIFORM BLOAT)
// All parameters read from `layout(std140) uniform EffectTape { vec4 u_tape[256]; };`
// ============================================================================
constexpr const char* kGlslHeaderPre = R"(#version 300 es
precision highp float;
precision highp int;
in vec2 v_uv;
uniform sampler2D u_src;
)";

constexpr const char* kGlslHeaderPost = R"(uniform vec4 u_chunkXform;
uniform vec4 u_srcChunkXform;
uniform vec4 u_srcChunkClamp;
uniform sampler2D u_noiseAtlas;
uniform sampler2D u_backdropTex;
uniform sampler2D u_prevTex;
layout(std140) uniform EffectTape {
    vec4 u_tape[256];
};
layout(std140) uniform AudioFft {
    vec4 u_fft[8]; // 32-band audio spectrum (Play == Seek bit-exact)
};
out vec4 outColor;

float fx_fft(float band) {
    int b = clamp(int(band + 0.5), 0, 31);
    vec4 v = u_fft[b >> 2];
    int c = b & 3;
    return (c == 0) ? v.x : ((c == 1) ? v.y : ((c == 2) ? v.z : v.w));
}

int op_not(int value) { return ~value; }
ivec2 op_not(ivec2 a) { return ~a; }
ivec3 op_not(ivec3 a) { return ~a; }
ivec4 op_not(ivec4 a) { return ~a; }
int int_bitfieldInsert(int base, int insert, int offset, int bits) {
    int mask = ((1 << bits) - 1) << offset;
    return (base & ~mask) | ((insert << offset) & mask);
}
float fx_sat(float x) { return clamp(x, 0.0, 1.0); }
vec2  fx_sat(vec2 x)  { return clamp(x, 0.0, 1.0); }
vec3  fx_sat(vec3 x)  { return clamp(x, 0.0, 1.0); }
vec4  fx_sat(vec4 x)  { return clamp(x, 0.0, 1.0); }
vec3 fx_srgb_to_lin(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
vec3 fx_lin_to_srgb(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    vec3 s1 = sqrt(col);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    return max(vec3(0.0), 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.0225411470 * col);
}
float fx_hash1(float n) { return fract(sin(n) * 43758.5453); }
float fx_hash2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float fx_val_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(fx_hash2(i), fx_hash2(i + vec2(1.0, 0.0)), f.x),
               mix(fx_hash2(i + vec2(0.0, 1.0)), fx_hash2(i + vec2(1.0, 1.0)), f.x), f.y);
}
// Hardware Bilinear Value Noise via 256x256 GL_LINEAR GL_REPEAT u_noiseAtlas:
// 1 single TMU bilinear fetch replaces 4 ALU hashes + 3 mix() (~45 ALU ops -> 1 fetch)!
mediump float fx_tex_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return textureLod(u_noiseAtlas, (i + f + 0.5) * (1.0 / 256.0), 0.0).r;
}
)";

// Tier-2 Constant-Folding GLSL Float Literal Emitter (IEEE-754 float32 round-trip exact!)
inline void append_glsl_float(GlslWriter& w, float v, bool wrapNegative) noexcept {
    if (v == 0.0f) {
        w.append_lit("0.0");
        return;
    }
    char tmp[32];
    const int n = std::snprintf(tmp, sizeof(tmp), "%.9g", static_cast<double>(v));
    if (n <= 0 || n >= static_cast<int>(sizeof(tmp) - 3)) {
        w.append_lit("0.0");
        return;
    }
    bool hasDotOrExp = false;
    for (int i = 0; i < n; ++i) {
        if (tmp[i] == '.' || tmp[i] == 'e' || tmp[i] == 'E') { hasDotOrExp = true; break; }
    }
    u32 outLen = static_cast<u32>(n);
    if (!hasDotOrExp) {
        tmp[outLen++] = '.';
        tmp[outLen++] = '0';
        tmp[outLen]   = '\0';
    }
    if (wrapNegative && v < 0.0f) {
        w.append_lit("(");
        w.append_n(tmp, outLen);
        w.append_lit(")");
    } else {
        w.append_n(tmp, outLen);
    }
}

inline void emit_res_decl(GlslWriter& w, const TapeSpec* spec) noexcept {
    if (spec != nullptr && spec->frozenW > 0u && spec->frozenH > 0u) {
        w.append_lit("const vec2 u_res = vec2(");
        w.append_u32(static_cast<u32>(spec->frozenW));
        w.append_lit(".0, ");
        w.append_u32(static_cast<u32>(spec->frozenH));
        w.append_lit(".0);\n");
    } else {
        w.append_lit("uniform vec2 u_res;\n");
    }
}

// Single-pass lexical GLSL constant folder for unique-in-epoch snippets:
// Replaces proven-invariant `u_tape[o (+ k)][.swiz]` lanes with exact IEEE-754 float literals,
// enabling ANGLE/D3D11/SPIR-V dead-branch & reciprocal folding at 0.0 MAE visual parity!
inline void append_folded_snippet(
    GlslWriter& w,
    const char* src,
    u32 srcLen,
    u32 baseOff,
    const TapeSpec* spec
) noexcept {
    if (!spec || spec->invariantCnt == 0u || !src || srcLen == 0u) {
        w.append_n(src, srcLen);
        return;
    }
    auto is_ident = [](char c) noexcept -> bool {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    auto swiz_comp = [](char c) noexcept -> i32 {
        switch (c) {
            case 'x': case 'r': return 0;
            case 'y': case 'g': return 1;
            case 'z': case 'b': return 2;
            case 'w': case 'a': return 3;
            default: return -1;
        }
    };
    static constexpr const char kXyzw[4] = { 'x', 'y', 'z', 'w' };

    u32 i = 0u;
    u32 chunkStart = 0u;
    while (i < srcLen) {
        const char ch = src[i];
        if (ch == '/' && i + 1u < srcLen) {
            if (src[i + 1u] == '/') {
                i += 2u;
                while (i < srcLen && src[i] != '\n') ++i;
                continue;
            }
            if (src[i + 1u] == '*') {
                i += 2u;
                while (i + 1u < srcLen && !(src[i] == '*' && src[i + 1u] == '/')) ++i;
                if (i + 1u < srcLen) i += 2u;
                continue;
            }
        }
        if (ch == 'u' && i + 7u <= srcLen && std::memcmp(src + i, "u_tape[", 7u) == 0 &&
            (i == 0u || !is_ident(src[i - 1u]))) {
            u32 p = i + 7u;
            while (p < srcLen && (src[p] == ' ' || src[p] == '\t')) ++p;
            bool ok = false;
            u32 k = 0u;
            if (p < srcLen && src[p] == 'o' && (p + 1u >= srcLen || !is_ident(src[p + 1u]))) {
                ++p;
                while (p < srcLen && (src[p] == ' ' || src[p] == '\t')) ++p;
                if (p < srcLen && src[p] == '+') {
                    ++p;
                    while (p < srcLen && (src[p] == ' ' || src[p] == '\t')) ++p;
                    const u32 numStart = p;
                    while (p < srcLen && src[p] >= '0' && src[p] <= '9') {
                        k = k * 10u + static_cast<u32>(src[p] - '0');
                        ++p;
                    }
                    ok = (p > numStart);
                    while (p < srcLen && (src[p] == ' ' || src[p] == '\t')) ++p;
                } else {
                    ok = true;
                }
            }
            if (ok && p < srcLen && src[p] == ']') {
                const u32 afterBracket = p + 1u;
                u32 peek = afterBracket;
                while (peek < srcLen && (src[peek] == ' ' || src[peek] == '\t')) ++peek;
                const u32 vec4Idx = baseOff + k;
                if ((peek >= srcLen || src[peek] != '[') &&
                    vec4Idx < TapeSpec::kMaxVec4 && vec4Idx < static_cast<u32>(spec->vec4Count)) {
                    u32 endTok = afterBracket;
                    u8 comps[4] = { 0u, 1u, 2u, 3u };
                    u32 compCnt = 4u;
                    bool swizOk = true;
                    if (afterBracket < srcLen && src[afterBracket] == '.') {
                        u32 q = afterBracket + 1u;
                        while (q < srcLen && is_ident(src[q])) ++q;
                        const u32 swLen = q - (afterBracket + 1u);
                        if (swLen >= 1u && swLen <= 4u) {
                            for (u32 c = 0u; c < swLen; ++c) {
                                const i32 idx = swiz_comp(src[afterBracket + 1u + c]);
                                if (idx < 0) { swizOk = false; break; }
                                comps[c] = static_cast<u8>(idx);
                            }
                            if (swizOk) {
                                compCnt = swLen;
                                endTok = q;
                            }
                        } else {
                            swizOk = false;
                        }
                    }
                    if (swizOk) {
                        bool laneInv[4] = { false, false, false, false };
                        float laneVal[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        u32 invCnt = 0u;
                        for (u32 c = 0u; c < compCnt; ++c) {
                            if (spec->is_lane_invariant(vec4Idx, comps[c])) {
                                const float fv = spec->frozen_float(vec4Idx, comps[c]);
                                if (std::isfinite(fv)) {
                                    laneInv[c] = true;
                                    laneVal[c] = fv;
                                    ++invCnt;
                                }
                            }
                        }
                        if (invCnt > 0u) {
                            w.append_n(src + chunkStart, i - chunkStart);
                            if (compCnt == 1u) {
                                append_glsl_float(w, laneVal[0], true);
                            } else {
                                w.append_lit("vec");
                                w.append_u32(compCnt);
                                w.append_lit("(");
                                for (u32 c = 0u; c < compCnt; ++c) {
                                    if (c > 0u) w.append_lit(", ");
                                    if (laneInv[c]) {
                                        append_glsl_float(w, laneVal[c], false);
                                    } else {
                                        if (k == 0u) {
                                            w.append_lit("u_tape[o].");
                                        } else {
                                            w.append_lit("u_tape[o + ");
                                            w.append_u32(k);
                                            w.append_lit("].");
                                        }
                                        w.append_n(&kXyzw[comps[c]], 1u);
                                    }
                                }
                                w.append_lit(")");
                            }
                            i = endTok;
                            chunkStart = endTok;
                            continue;
                        }
                    }
                }
            }
        }
        ++i;
    }
    if (chunkStart < srcLen) {
        w.append_n(src + chunkStart, srcLen - chunkStart);
    }
}

// Unified SSOT Minimal Texture-Bank Sampler Emitter (shared by ItemBatch AND PullCompositor!)
inline void emit_specialized_sample_bank(GlslWriter& w, u8 tierMask, bool emitDyn) noexcept {
    w.append_lit("\nvec4 pull_sample_bank(int tier, int slice, vec2 uv, vec2 uvScale, float halfTex) {\n");
    if (!emitDyn && (tierMask & (tierMask - 1u)) == 0u) {
        const u32 onlyTier = static_cast<u32>(__builtin_ctz(tierMask));
        w.append_lit("    vec2 hi = max(vec2(halfTex), uvScale - vec2(halfTex));\n"
                     "    return texture(u_texArr");
        w.append_u32(onlyTier);
        w.append_lit(", vec3(clamp(uv * uvScale, vec2(halfTex), hi), float(slice)));\n}\n");
    } else if (tierMask == 0u && emitDyn) {
        w.append_lit("    if (slice < 2) return (slice == 0) ? texture(u_dynTex0, uv) : texture(u_dynTex1, uv);\n"
                     "    return (slice == 2) ? texture(u_dynTex2, uv) : texture(u_dynTex3, uv);\n}\n");
    } else {
        if (emitDyn) {
            w.append_lit("    if (tier < 4) {\n");
        }
        w.append_lit("        vec2 hi = max(vec2(halfTex), uvScale - vec2(halfTex));\n"
                     "        vec3 p = vec3(clamp(uv * uvScale, vec2(halfTex), hi), float(slice));\n");
        if ((tierMask & (tierMask - 1u)) == 0u) {
            const u32 onlyTier = static_cast<u32>(__builtin_ctz(tierMask));
            w.append_lit("        return texture(u_texArr");
            w.append_u32(onlyTier);
            w.append_lit(", p);\n");
        } else {
            u32 rem = tierMask;
            bool first = true;
            while (rem != 0u) {
                const u32 t = static_cast<u32>(__builtin_ctz(rem));
                rem &= (rem - 1u);
                if (rem != 0u) {
                    if (first) w.append_lit("        if (tier == ");
                    else       w.append_lit("        else if (tier == ");
                    w.append_u32(t);
                    w.append_lit(") return texture(u_texArr");
                    w.append_u32(t);
                    w.append_lit(", p);\n");
                } else {
                    w.append_lit("        return texture(u_texArr");
                    w.append_u32(t);
                    w.append_lit(", p);\n");
                }
                first = false;
            }
        }
        if (emitDyn) {
            w.append_lit("    }\n"
                         "    if (slice < 2) return (slice == 0) ? texture(u_dynTex0, uv) : texture(u_dynTex1, uv);\n"
                         "    return (slice == 2) ? texture(u_dynTex2, uv) : texture(u_dynTex3, uv);\n");
        }
        w.append_lit("}\n");
    }
}

// --- ABI_UV KERNELS (vec2 fx_uv_K(vec2 uv, int o)) ---

// 1: Fused Affine2D (Transform2D: u_tape[o]=(m00,m01,m10,m11), u_tape[o+1]=(tx,ty,tiled,mirror))
constexpr const char* kSnip_Affine2D = R"(
vec2 fx_uv_1(vec2 uv, int o) {
    vec4 m = u_tape[o];
    vec4 t = u_tape[o + 1];
    vec2 p = uv - 0.5;
    vec2 outUv = vec2(m.x * p.x + m.y * p.y + t.x, m.z * p.x + m.w * p.y + t.y) + 0.5;
    if (t.z > 0.5) {
        return (t.w > 0.5) ? (1.0 - abs(fract(outUv * 0.5) * 2.0 - 1.0)) : fract(outUv);
    }
    return clamp(outUv, 0.0, 1.0);
}
)";

// 3 & 4: Intro / Outro (u_tape[o..o+8] packed IntroState — analytical StockCut transition)
constexpr const char* kSnip_IntroOutro = R"(
#ifndef FX_SAMPLE_SRC
#define FX_SAMPLE_SRC(s, guv) texture(s, guv)
#endif
float fx_io_sm(float u) { float c = clamp(u, 0.0, 1.0); return c * c * (3.0 - 2.0 * c); }
float fx_io_tanh(float x) { float e2 = exp(2.0 * clamp(x, -10.0, 10.0)); return (e2 - 1.0) / (e2 + 1.0); }
vec4 fx_smp_io(sampler2D s, vec2 uv, int o) {
    vec4 g0 = u_tape[o];     // (m, flip, tau, uScale)
    vec4 wx = u_tape[o + 1]; // warpX
    vec4 wy = u_tape[o + 2]; // warpY
    vec4 r1 = u_tape[o + 3]; // ring1
    vec4 r2 = u_tape[o + 4]; // ring2
    vec4 b1 = u_tape[o + 5]; // bar1
    vec4 b2 = u_tape[o + 6]; // bar2
    vec4 l1 = u_tape[o + 7]; // line1
    vec4 l2 = u_tape[o + 8]; // line2
    vec2 baseDim = vec2(1920.0, 1080.0);
    vec4 baseCol = vec4(0.0, 0.0, 0.0, 1.0);
    if (g0.x > 0.0001) {
        vec2 suv = uv;
        if (wx.x > 0.001) {
            float u = uv.x * 2.0 - 1.0, v = (1.0 - uv.y) * 2.0 - 1.0;
            float u2 = u * u, v2 = v * v;
            float su = u * (wx.x + wx.y * u2 + wx.z * v2) + wx.w * u2;
            float sv = v * (wy.x + wy.y * v2 + wy.z * u2);
            suv = clamp(vec2(su * 0.5 + 0.5, 1.0 - (sv * 0.5 + 0.5)), 0.0, 1.0);
        }
        baseCol = FX_SAMPLE_SRC(s, suv);
    }
    float rRef = length(uv * u_res - u_res * 0.5) / max(g0.w, 1e-5);
    float bA = 0.0;
    if (r1.x > 0.0) {
        float r0 = max(0.0, r2.y * r1.x);
        bA = mix(clamp(1.0 - g0.x, 0.0, 1.0), 1.0, clamp((rRef - r0) / max(1.0, r1.x - r0), 0.0, 1.0));
    } else if (g0.x < 1.0) {
        bA = clamp(1.0 - g0.x, 0.0, 1.0);
    }
    vec3 col = baseCol.rgb * (1.0 - bA);
    float outA = baseCol.a + (1.0 - baseCol.a) * bA;
    if (r1.x > 0.0 && r1.w > 0.0) {
        float rMax = min(r1.x * r2.x, length(baseDim) * 0.5);
        if (rRef <= rMax) {
            float vr = (rRef < r1.x)
                ? fx_io_sm((rRef - r2.y * r1.x) / max(1e-4, (1.0 - r2.y) * r1.x))
                : (1.0 / (1.0 + pow(max(1e-6, (rRef / r1.x - 1.0) / max(1e-4, r1.z)), r1.y))) *
                  (1.0 - fx_io_sm((rRef / r1.x - 0.3 * r2.x) / max(1e-4, 0.7 * r2.x)));
            float ra = clamp(r1.w * vr, 0.0, 1.0);
            col = mix(col, vec3(1.0), ra);
            outA = outA + (1.0 - outA) * ra;
        }
    }
    if (b1.y > b1.x || l2.x > 0.0) {
        float yyB = (g0.y > 0.5) ? uv.y : (1.0 - uv.y);
        float X = uv.x * baseDim.x;
        float add = 0.0;
        if (l2.x > 0.0) {
            float dl = abs(yyB - l1.x) * u_res.y / max(g0.w, 1e-5);
            float ln = clamp(l1.y * (1.0 - fx_io_sm((dl - l1.w) / max(1e-4, l2.x - l1.w))) + l1.z * exp(-(dl*dl)/16.0), 0.0, 1.0);
            if (ln > 0.001) add += ln * 0.85;
        }
        if (b1.y > b1.x) {
            float dyB = b1.y - b1.x;
            float fe = (g0.z >= 4.8 ? 20.0 : 24.0) * g0.w / max(u_res.y, 1.0);
            float arch = (g0.z >= 4.47) ? ((uv.x - 0.5) * (uv.x - 0.5) * 0.048) : 0.0;
            float yyE = yyB + arch;
            float sh = fx_io_sm((yyE - b1.x) / max(1e-4, fe) + 0.5) * fx_io_sm((b1.y - yyE) / max(1e-4, fe) + 0.5);
            if (sh > 0.002) {
                float yn = clamp((yyE - b1.x) / max(1e-4, dyB), 0.0, 1.0);
                float ct = fx_io_tanh(2.5 * cos(6.2831853 * X / 10.53)) * fx_io_sm((X - 40.0) / 200.0) * (1.0 - fx_io_sm((X - 1800.0) / 120.0));
                float v = clamp(b1.z + b2.x * (ct * sin(3.14159265 * yn)) + b2.z * (fx_val_noise(vec2(X/6.0, yyB*(baseDim.y/6.0)))*2.0-1.0), 0.0, 1.0);
                add = min(1.0, v * sh + add);
            }
        }
        col = min(vec3(1.0), col + vec3(add));
        outA = min(1.0, outA + add);
    }
    return vec4(col, outA);
}
vec4 fx_smp_3(sampler2D s, vec2 uv, int o) { return fx_smp_io(s, uv, o); }
vec4 fx_smp_4(sampler2D s, vec2 uv, int o) { return fx_smp_io(s, uv, o); }
)";

// --- ABI_COLOR KERNELS (vec4 fx_col_K(vec4 col, vec2 uv, int o)) ---

// 2: Fused AffineColor (ColorOp: u_tape[o]=gain, u_tape[o+1]=emit)
constexpr const char* kSnip_AffineColor = R"(
vec4 fx_col_2(vec4 col, vec2 uv, int o) {
    return col * u_tape[o] + u_tape[o + 1];
}
)";

// O(1) Compile-time table for IRREDUCIBLE ENGINE PRIMITIVES ONLY (0 cloned NodeVideo shaders!)
constexpr const char* kKernelSnippets[KERNEL_ORD_COUNT] = {
    nullptr,           // 0: None
    kSnip_Affine2D,    // 1: Affine2D (Tier-1 CPU folded Transform2D)
    kSnip_AffineColor, // 2: AffineColor (Tier-1 CPU folded ColorOp)
    kSnip_IntroOutro,  // 3: Intro (Analytical transition)
    kSnip_IntroOutro,  // 4: Outro (Analytical transition)
    nullptr,           // 5: Bloom (ABI_GEOM)
    nullptr,           // 6: GaussBlur (ABI_GEOM)
    nullptr,           // 7: Glow (ABI_GEOM)
    nullptr            // 8: External (EffectCenter .zip / .glsl — Fast-Tier Fusion or Graph-Tier!)
};

constexpr u8 kSnippetDedupGroup[KERNEL_ORD_COUNT] = {
    0, 1, 2, 3, 3, 0, 0, 0, 0
};

// Unified Zero-Branch Tape Packer:
// - Intro/Outro: packs 9-vec4 analytical IntroState
// - External Disk .shader.glsl: 1 single memcpy from EffectArena::regSlab (Zero per-effect code!)
inline u16 pack_invocation_to_tape(
    const FxCall& inv,
    u8 kOrd,
    u32 width,
    u32 height,
    float* dstTape,
    u32 maxVec4s
) noexcept {
    if (maxVec4s == 0u) return 0u;
    if (kOrd == KERNEL_ORD_INTRO || kOrd == KERNEL_ORD_OUTRO) {
        if (maxVec4s < 9u) return 0u;
        IntroState st;
        const float dur = inv.p1 > 0.0f ? inv.p1 : 1.0f;
        const float u = clamp(inv.timeSec / dur, 0.0f, 1.0f);
        const bool active = (kOrd == KERNEL_ORD_OUTRO)
            ? effect_compute_intro_outro_state<true>(u, st)
            : effect_compute_intro_outro_state<false>(u, st);
        const float baseDiag = std::hypot(DEFAULT_STAGE_WIDTH_F32, DEFAULT_STAGE_HEIGHT_F32);
        const float uScale = std::hypot(static_cast<float>(width), static_cast<float>(height)) / baseDiag;
        dstTape[0] = active ? st.m : 1.0f; dstTape[1] = st.flip; dstTape[2] = st.tau; dstTape[3] = uScale;
        std::memcpy(dstTape + 4,  st.warpX.data(), 16);
        std::memcpy(dstTape + 8,  st.warpY.data(), 16);
        std::memcpy(dstTape + 12, st.ring1.data(), 16);
        std::memcpy(dstTape + 16, st.ring2.data(), 16);
        std::memcpy(dstTape + 20, st.bar1.data(),  16);
        std::memcpy(dstTape + 24, st.bar2.data(),  16);
        std::memcpy(dstTape + 28, st.line1.data(), 16);
        std::memcpy(dstTape + 32, st.line2.data(), 16);
        return 9u;
    }

    // External Load-Once Disk .shader.glsl / VM GPU Shader:
    // 4-channel u_tape[o] header contract: (timeSec, wetMix, bass, itemAlpha)
    // Resolution is always provided via uniform vec2 u_res (zero conflict!).
    const float bass      = inv.extra0;
    const float itemAlpha = inv.alpha;
    if (inv.instanceSlot != 0xFFFFu) {
        auto& arena = effect_catalog::global_effect_arena();
        if (inv.instanceSlot < arena.instanceCount && arena.item(inv.instanceSlot).hook_id() != 0u) [[unlikely]] {
            HookCtx hctx{};
            hctx.fx   = &arena;
            hctx.blk  = &arena.item(inv.instanceSlot);
            hctx.t    = static_cast<double>(inv.timeSec) * 1000.0;
            hctx.lt   = hctx.t;
            hctx.bass = (bass > 0.0f) ? bass : inv.env;
            hctx.slot = inv.slot;
            hctx.sub  = inv.instanceSlot;
            arena.run_hook(inv.instanceSlot, HK_FX_UPD, hctx);
            arena.run_hook(inv.instanceSlot, HK_FX_ALG, hctx);
        }
        return arena.pack_slot_to_tape(
            inv.instanceSlot, inv.timeSec, inv.env, bass, itemAlpha, dstTape, maxVec4s
        );
    }
    const auto& reg = effect_registry::EffectRegistry::instance();
    const auto* sc  = reg.get_schema(inv.schemaId);
    if (sc) {
        const u32 totalVec4s = static_cast<u32>(sc->tapeVec4Count);
        if (totalVec4s > maxVec4s) return 0u;
        dstTape[0] = inv.timeSec;
        dstTape[1] = inv.env;
        dstTape[2] = bass;
        dstTape[3] = itemAlpha;
        if (sc->floatCount > 0u) {
            const float* src = (inv.blockFloatCount >= sc->floatCount)
                ? effect_catalog::global_effect_arena().reg_ptr(inv.blockRegOff)
                : reg.schema_default_regs(inv.schemaId);
            if (src) {
                std::memcpy(dstTape + 4u, src, static_cast<usize>(sc->floatCount) * sizeof(float));
            }
        }
        return static_cast<u16>(totalVec4s);
    }

    dstTape[0] = inv.timeSec; dstTape[1] = inv.env; dstTape[2] = bass; dstTape[3] = itemAlpha;
    return 1u;
}

} // namespace

u32 pack_item_chain_tape_fast(
    const Plan& chainPlan,
    const Epoch& chainEpoch,
    const FxCall* calls,
    u32 callCount,
    u32 itemW,
    u32 itemH,
    float* dstTape,
    u32 maxVec4s
) noexcept {
    assert(calls != nullptr && dstTape != nullptr);
    const u32 needed = chainEpoch.tapeVec4Count;
    if (needed == 0u || needed > maxVec4s || callCount != chainEpoch.stageCount) return 0u;
    const u32 sEnd = chainEpoch.stageBegin + chainEpoch.stageCount;
    u32 callIdx = 0u;
    for (u32 si = chainEpoch.stageBegin; si < sEnd; ++si, ++callIdx) {
        const Stage& st = chainPlan.stages[si];
        const FxCall& inv = calls[callIdx];
        const u8 kOrd = kernel_ordinal(inv.algebraWord);
        if (kOrd != KERNEL_ORD_EXTERNAL || kOrd != st.kernelOrdinal || inv.schemaId != st.schemaId) return 0u;
        const u16 written = pack_invocation_to_tape(
            inv, kOrd, itemW, itemH,
            dstTape + (st.tapeVec4Offset * 4u),
            st.tapeVec4Count);
        if (written != st.tapeVec4Count) return 0u;
    }
    return needed;
}

u32 pack_spec_chain_tape_fast(
    const Plan& chainPlan,
    const Epoch& chainEpoch,
    const Spec& spec,
    float timeSec,
    float bass,
    float itemAlpha,
    float* dstTape,
    u32 maxVec4s
) noexcept {
    assert(dstTape != nullptr);
    const Span<const GpuFxEntry> entries = Specs::get().gpu_fx(spec);
    const u32 needed = chainEpoch.tapeVec4Count;
    if (needed == 0u || needed > maxVec4s || entries.size() != chainEpoch.stageCount) return 0u;
    auto& arena = effect_catalog::global_effect_arena();
    const auto& reg = effect_registry::EffectRegistry::instance();
    const u32 sEnd = chainEpoch.stageBegin + chainEpoch.stageCount;
    u32 idx = 0u;
    for (u32 si = chainEpoch.stageBegin; si < sEnd; ++si, ++idx) {
        const Stage& st = chainPlan.stages[si];
        const GpuFxEntry& e = entries[idx];
        const u8 kOrd = kernel_ordinal(e.algebraWord);
        if (kOrd != KERNEL_ORD_EXTERNAL || kOrd != st.kernelOrdinal || e.schemaId != st.schemaId) return 0u;
        float* const dst = dstTape + (st.tapeVec4Offset * 4u);
        u16 written = 0u;
        if (e.instanceSlot != 0xFFFFu) {
            if (e.instanceSlot < arena.instanceCount && arena.item(e.instanceSlot).hook_id() != 0u) [[unlikely]] {
                HookCtx hctx{};
                hctx.fx   = &arena;
                hctx.blk  = &arena.item(e.instanceSlot);
                hctx.t    = static_cast<double>(timeSec) * 1000.0;
                hctx.lt   = hctx.t;
                hctx.bass = (bass > 0.0f) ? bass : 1.0f;
                hctx.slot = 0u;
                hctx.sub  = e.instanceSlot;
                arena.run_hook(e.instanceSlot, HK_FX_UPD, hctx);
                arena.run_hook(e.instanceSlot, HK_FX_ALG, hctx);
            }
            written = arena.pack_slot_to_tape(e.instanceSlot, timeSec, 1.0f, bass, itemAlpha, dst, st.tapeVec4Count);
        } else {
            const auto* sc = reg.get_schema(e.schemaId);
            if (sc && static_cast<u32>(sc->tapeVec4Count) <= st.tapeVec4Count) {
                dst[0] = timeSec;
                dst[1] = 1.0f;
                dst[2] = bass;
                dst[3] = itemAlpha;
                if (sc->floatCount > 0u) {
                    const float* src = (e.blockFloatCount >= sc->floatCount)
                        ? arena.reg_ptr(e.blockRegOff)
                        : reg.schema_default_regs(e.schemaId);
                    if (src) std::memcpy(dst + 4u, src, static_cast<usize>(sc->floatCount) * sizeof(float));
                }
                written = sc->tapeVec4Count;
            }
        }
        if (written != st.tapeVec4Count) return 0u;
    }
    return needed;
}

// ============================================================================
// 3. COLD-PATH ADMISSION GATE, ZOBRIST KEY & EPOCH COMPILER
// ============================================================================
bool admit_item_gpu_fx(
    Spec& spec,
    u16 schemaId,
    u16 fxSlot,
    u16 padPx,
    u16 haloPx,
    u8  gridN,
    u16 extraSpecFlags,
    u8  entryFlags
) noexcept {
    // SINGLE COLD-PATH BOUNDARY CHECK: invalid schema/glsl/algebra rejected ONCE here ->
    // guarantees Hot Path collect_item_fx_calls & GLSL synthesizers run ZERO defensive checks!
    const auto* sc = effect_registry::EffectRegistry::instance().get_schema(schemaId);
    if (!sc || sc->algebraWord == 0ULL) return false;
    const bool hasShaderBody =
        (sc->glslFnLen > 0u) ||
        (((sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u) && (sc->passCount > 0u));
    if (!hasShaderBody) return false;

    u32 regOff = 0u;
    u16 floatCnt = 0u;
    u16 boundSlot = INVALID_U16;
    const auto& fxArena = effect_catalog::global_effect_arena();
    if (fxSlot != INVALID_U16 && fxSlot < fxArena.instanceCount) {
        const Fx& fx = fxArena.item(fxSlot);
        regOff    = fx.roff();
        floatCnt  = fx.floats();
        boundSlot = fxSlot;
    }

    const bool isProjective = (sc->flags & effect_registry::SCHEMA_FLAG_PROJECTIVE) != 0u;
    const bool isTimeFx = ((sc->flags & effect_registry::SCHEMA_FLAG_HAS_TIME) != 0u) ||
                          ((sc->algebraWord & (effect_algebra::DOM_D5_TEMPORAL | effect_algebra::DOM_D6_AUDIO_SYNC)) != 0ULL);
    const u8 effEntryFlags = static_cast<u8>(entryFlags | (isProjective ? gpu_fx_f::PROJECT : 0u));
    const u16 effSpecFlags = static_cast<u16>(extraSpecFlags | (isTimeFx ? spec_f::TIME_FX : 0u));

    const GpuFxEntry entry{
        sc->algebraWord,
        sc->effectHash,
        regOff,
        schemaId,
        boundSlot,
        floatCnt,
        sc->abiStage,
        effEntryFlags,
        sc->sourceHash,
        static_cast<u32>(sc->tapeVec4Count) |
            (static_cast<u32>(sc->gateRegIdx) << 8u) |
            (static_cast<u32>(sc->boundedRegIdx) << 16u) |
            (static_cast<u32>(sc->flags) << 24u)
    };
    return Specs::get().push_gpu_fx(
        spec, entry, effect_algebra::aux_bits(sc->algebraWord),
        padPx, haloPx, gridN, effSpecFlags);
}

// Single Admission Predicate shared identically by compile_chain / compute_topo_sig / compile_or_patch:
// Rejects any invalid algebraWord, unregistered/empty external schema, or missing builtin snippet ONCE.
static inline bool is_valid_fx_call(
    const FxCall& inv,
    const effect_registry::EffectRegistry& fxReg
) noexcept {
    const u64 alg = inv.algebraWord;
    if (alg == 0ULL) return false;
    const u8 kOrd = kernel_ordinal(alg);
    if (kOrd == KERNEL_ORD_EXTERNAL) {
        const auto* sc = fxReg.get_schema(inv.schemaId);
        return sc != nullptr &&
               (sc->glslFnLen > 0u || ((sc->flags & effect_registry::SCHEMA_FLAG_MULTI_PASS) != 0u && sc->passCount > 0u));
    }
    return kOrd < KERNEL_ORD_COUNT &&
           ((alg & (ABI_GEOM | TRAIT_AFFINE_2D | TRAIT_AFFINE_COLOR | TRAIT_GAUSSIAN_CONV)) != 0ULL ||
            kKernelSnippets[kOrd] != nullptr);
}

static inline bool is_topo_bypassed_fx_call(
    const FxCall& inv,
    const effect_registry::EffectRegistry& fxReg
) noexcept {
    if (!is_valid_fx_call(inv, fxReg)) return true;
    const u64 alg = inv.algebraWord;
    return ((alg & TRAIT_IDENTITY_GATE) != 0ULL && inv.env <= IDENTITY_EPSILON) ||
           ((alg & TRAIT_GAUSSIAN_CONV) != 0ULL);
}

Key stage_key(u32 kernelOrSchemaToken, u8 abiStage, u32 stagePos) noexcept {
    const u64 token = (static_cast<u64>(kernelOrSchemaToken) << 24) |
                      (static_cast<u64>(abiStage) << 16) |
                      static_cast<u64>(stagePos & 0xFFFFu);
    return splitmix64(token ^ 0xA0761D6478BD642FULL);
}

void Plan::compile_chain(
    const FxCall* inputs,
    u32 inputCount,
    u32 width,
    u32 height,
    const TileSum& summary
) noexcept {
    assert(inputs != nullptr && inputCount > 0u && width > 0u && height > 0u);
    reset();
    const u32 clampedCount = min(inputCount, FUSION_MAX_INPUT_EFFECTS);
    totalInputCount = clampedCount;

    // Active Epoch builder state (cur != nullptr thay thế hoàn toàn cờ bool epochOpen!)
    Epoch* cur = nullptr;
    bool hasNonCommutativeColor = false;
    Transform2D pendingUv = Transform2D::identity();
    bool hasPendingUv = false;
    u16 pendingUvFolds = 0u;
    ColorOp pendingCol = ColorOp::identity();
    bool hasPendingCol = false;
    u16 pendingColFolds = 0u;
    float gaussianVarAcc = 0.0f;

    auto flush_pending_uv = [&]() noexcept {
        if (!hasPendingUv) return;
        assert(cur != nullptr);
        if (!pendingUv.is_identity() && stageCount < FUSION_MAX_STAGES &&
            (cur->tapeVec4Count + 2u) <= FUSION_EPOCH_MAX_VEC4 &&
            (tapeVec4Used + 2u) <= FUSION_TAPE_MAX_VEC4) {
            const u16 relOff = cur->tapeVec4Count;
            float* tp = paramTape.data() + (tapeVec4Used * 4u);
            tp[0] = pendingUv.m00; tp[1] = pendingUv.m01; tp[2] = pendingUv.m10; tp[3] = pendingUv.m11;
            tp[4] = pendingUv.tx;  tp[5] = pendingUv.ty;  tp[6] = pendingUv.tiledMode; tp[7] = pendingUv.mirrorMode;
            tapeVec4Used += 2u;
            cur->tapeVec4Count += 2u;
            const u32 posInEpoch = cur->stageCount;
            stages[stageCount++] = Stage{
                KERNEL_ORD_AFFINE_2D, 0u, relOff, 2u, 0u, 0xAFF12D01u, 0u, INVALID_U16
            };
            cur->stageCount++;
            cur->pipelineKey = rotl64(cur->pipelineKey, 7u) ^ stage_key(KERNEL_ORD_AFFINE_2D, 0u, posInEpoch);
            cur->aluWeightTotal += 4u;
            if (pendingUvFolds > 1u) {
                const u16 saved = pendingUvFolds - 1u;
                cur->cpuFoldedCount += saved;
                totalCpuFolded += saved;
            }
        } else if (pendingUv.is_identity()) {
            totalIdentitySkip += pendingUvFolds;
        }
        pendingUv = Transform2D::identity();
        hasPendingUv = false;
        pendingUvFolds = 0u;
    };

    auto flush_pending_col = [&]() noexcept {
        if (!hasPendingCol) return;
        assert(cur != nullptr);
        if (!pendingCol.is_identity() && stageCount < FUSION_MAX_STAGES &&
            (cur->tapeVec4Count + 2u) <= FUSION_EPOCH_MAX_VEC4 &&
            (tapeVec4Used + 2u) <= FUSION_TAPE_MAX_VEC4) {
            const u16 relOff = cur->tapeVec4Count;
            float* tp = paramTape.data() + (tapeVec4Used * 4u);
            tp[0] = pendingCol.gainR; tp[1] = pendingCol.gainG; tp[2] = pendingCol.gainB; tp[3] = pendingCol.gainA;
            tp[4] = pendingCol.emitR; tp[5] = pendingCol.emitG; tp[6] = pendingCol.emitB; tp[7] = pendingCol.emitA;
            tapeVec4Used += 2u;
            cur->tapeVec4Count += 2u;
            const u32 posInEpoch = cur->stageCount;
            stages[stageCount++] = Stage{
                KERNEL_ORD_AFFINE_COL, 2u, relOff, 2u, 0u, 0xAFF1C002u, 0u, INVALID_U16
            };
            cur->stageCount++;
            cur->pipelineKey = rotl64(cur->pipelineKey, 7u) ^ stage_key(KERNEL_ORD_AFFINE_COL, 2u, posInEpoch);
            cur->aluWeightTotal += 2u;
            if (pendingColFolds > 1u) {
                const u16 saved = pendingColFolds - 1u;
                cur->cpuFoldedCount += saved;
                totalCpuFolded += saved;
            }
        } else if (pendingCol.is_identity()) {
            totalIdentitySkip += pendingColFolds;
        }
        pendingCol = ColorOp::identity();
        hasPendingCol = false;
        pendingColFolds = 0u;
    };

    auto seal_epoch = [&]() noexcept {
        if (!cur) return;
        flush_pending_uv();
        flush_pending_col();
        if (cur->stageCount == 0u && !cur->isGeomBarrier) {
            // Everything inside collapsed to identity -> discard empty epoch!
            --epochCount;
        } else {
            cur->isBounded = (cur->tileMask64 != ~0ULL) ? 1u : 0u;
        }
        cur = nullptr;
        hasNonCommutativeColor = false;
    };

    auto open_epoch = [&]() noexcept -> bool {
        if (epochCount >= FUSION_MAX_EPOCHS) return false;
        cur = &epochs[epochCount++];
        cur->pipelineKey       = 0x517CC1B727220A95ULL;
        cur->tileMask64        = 0ULL;
        cur->auxMask           = 0ULL;
        cur->stageBegin        = static_cast<u16>(stageCount);
        cur->stageCount        = 0u;
        cur->tapeVec4Begin     = static_cast<u16>(tapeVec4Used);
        cur->tapeVec4Count     = 0u;
        cur->fusedInputCount   = 0u;
        cur->cpuFoldedCount    = 0u;
        cur->inputFbo          = static_cast<u8>((epochCount - 1u) & 1u);
        cur->outputFbo         = static_cast<u8>(epochCount & 1u);
        cur->hasSampleStage    = 0u;
        cur->isGeomBarrier     = 0u;
        cur->geomKernelOrdinal = 0u;
        cur->isBounded         = 0u;
        cur->aluWeightTotal    = 0u;
        cur->width             = width;
        cur->height            = height;
        cur->geomSourceSlot    = 0u;
        cur->geomTimeSec       = 0.0f;
        cur->geomEnv           = 1.0f;
        hasNonCommutativeColor = false;
        return true;
    };

    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    const float aspect    = (fh > 0.0f) ? (fw / fh) : (16.0f / 9.0f);
    const float invAspect = (fw > 0.0f) ? (fh / fw) : (9.0f / 16.0f);
    // Bit-exact memoization of trig pair for repeated identical rotDeg within a chain (0 redundant cos/sin!)
    float memoRotDeg = 0.0f;
    float memoCos    = 1.0f;
    float memoSin    = 0.0f;
    const auto& fxReg = effect_registry::EffectRegistry::instance();
    u16 haloAcc = 0u;
    u64 topoH = splitmix64((static_cast<u64>(width) << 32) | static_cast<u64>(height));
    topoH ^= static_cast<u64>(fxReg.generation()) * 0xBF58476D1CE4E5B9ULL;
    topoH ^= static_cast<u64>(clampedCount) * 0x9E3779B97F4A7C15ULL;

    u32 i = 0u;
    for (; i < clampedCount; ++i) {
        const FxCall& inv = inputs[i];
        if (!is_valid_fx_call(inv, fxReg)) {
            topoH = rotl64(topoH, 9u) ^ splitmix64(0xDEAD000000000000ULL ^ static_cast<u64>(i));
            ++totalIdentitySkip;
            continue;
        }
        const u64 alg = inv.algebraWord;
        const u8 kOrdRaw = kernel_ordinal(alg);

        // Tier 1a: Identity Gate Bypass (0-cost elimination before touching GPU)
        if ((alg & TRAIT_IDENTITY_GATE) != 0ULL && inv.env <= IDENTITY_EPSILON) {
            topoH = rotl64(topoH, 9u) ^ splitmix64(0xDEAD000000000000ULL ^ static_cast<u64>(i));
            ++totalIdentitySkip;
            continue;
        }

        // Accumulate halo radius in-place (eliminates 2nd full loop over inputs)
        const u16 hPx = compute_effect_halo_px_checked(inv, alg, width, height);
        if (hPx > haloAcc) haloAcc = hPx;

        // Tier 1b: Consecutive Gaussian Convolution Variance Folding (sigma^2 = sum sigma_i^2)
        if ((alg & TRAIT_GAUSSIAN_CONV) != 0ULL) {
            topoH = rotl64(topoH, 9u) ^ splitmix64(0xDEAD000000000000ULL ^ static_cast<u64>(i));
            const float sigma = max(0.0f, inv.p0);
            if (sigma <= IDENTITY_EPSILON) {
                ++totalIdentitySkip;
                continue;
            }
            if (gaussianVarAcc > 0.0f) {
                ++totalCpuFolded;
            }
            gaussianVarAcc += sigma * sigma;
            foldedGaussianSigma = std::sqrt(gaussianVarAcc);
            continue;
        }

        // Accumulate topology signature in-place (eliminates 3rd full loop over inputs)
        topoH = rotl64(topoH, 9u) ^ splitmix64(
            alg ^ (static_cast<u64>(inv.slot) << 40) ^ (static_cast<u64>(inv.flags) << 24)
                ^ (static_cast<u64>(inv.schemaId) << 8) ^ static_cast<u64>(inv.instanceSlot));

        const u64 abi = abi_bits(alg);
        const u8 kOrd = kOrdRaw;

        // Compute 64-bit PullbackTileBitboard for this effect
        const float tileRadiusParam = (shape_class(alg) == SHAPE_RADIAL_DISK && inv.p3 > 0.001f) ? inv.p3 : inv.p2;
        const u64 itemTileMask = fx_tile_mask(
            alg, inv.p0, inv.p1, tileRadiusParam,
            fw, fh, inv.timeSec, summary
        );
        if (itemTileMask == 0ULL) {
            ++totalIdentitySkip;
            continue;
        }

        // Handle ABI_GEOM dedicated barrier (e.g. RainDropPro 5-layer, Glow pyramid, SoftGlow)
        if ((abi & ABI_GEOM) != 0ULL) {
            seal_epoch();
            if (!open_epoch()) { ++i; break; }
            cur->isGeomBarrier     = 1u;
            cur->geomKernelOrdinal = kOrd;
            cur->geomSourceSlot    = inv.slot;
            cur->geomTimeSec       = inv.timeSec;
            cur->geomEnv           = inv.env;
            cur->tileMask64        = itemTileMask;
            cur->auxMask           = aux_bits(alg);
            cur->fusedInputCount   = 1u;
            cur->aluWeightTotal    = alu_weight(alg);
            if (kOrd == KERNEL_ORD_EXTERNAL && stageCount < FUSION_MAX_STAGES && tapeVec4Used < FUSION_TAPE_MAX_VEC4) {
                const u32 availVec4s = min(FUSION_EPOCH_MAX_VEC4 - cur->tapeVec4Count,
                                           FUSION_TAPE_MAX_VEC4 - tapeVec4Used);
                const u16 relOff = cur->tapeVec4Count;
                const u16 writtenVec4s = pack_invocation_to_tape(
                    inv, kOrd, width, height, paramTape.data() + (tapeVec4Used * 4u), availVec4s
                );
                if (writtenVec4s > 0u) {
                    tapeVec4Used += writtenVec4s;
                    cur->tapeVec4Count += writtenVec4s;
                    stages[stageCount++] = Stage{
                        kOrd, 3u, relOff, writtenVec4s,
                        inv.schemaId, inv.effectHash, inv.flags, inv.instanceSlot
                    };
                    cur->stageCount++;
                }
                const auto& sc = fxReg.schema_unchecked(inv.schemaId);
                cur->pipelineKey = stage_key(256u + static_cast<u32>(inv.schemaId), 3u, 0u) ^
                                   splitmix64(static_cast<u64>(sc.sourceHash) ^ 0x4D554C5449504153ULL);
            } else {
                cur->pipelineKey = stage_key(kOrd, 3u, 0u);
            }
            seal_epoch();
            continue;
        }

        // Tier 1c: CPU Affine2D Monoid Folding (Zoom / Shake / Pan / Mirror -> Transform2D)
        if ((alg & TRAIT_AFFINE_2D) != 0ULL) {
            // Canonical single-epoch grammar (ascending Z): [SMP?] -> [UV* || ACOL*] -> [NCOL*, ACOL*]
            // - Spatially-invariant AffineColor commutes past UV warps.
            // - UV AFTER ABI_SAMPLE fuses into the SAME epoch: (W o M)(I)(p) = f_M(I, w(p))!
            // - Only seal if a non-commutative spatially-varying COLOR has already run.
            if (cur && hasNonCommutativeColor) {
                seal_epoch();
            }
            if (!cur && !open_epoch()) { ++i; break; }
            // inv.p0 = scale, inv.p1 = rotDeg, inv.extra0 = dxNorm, inv.extra1 = dyNorm
            // inv.flags bit0 = tiled (Zoom), bit1 = mirror (Zoom mirror-tile)
            const float rotDeg = inv.p1;
            if (rotDeg != memoRotDeg) {
                memoRotDeg = rotDeg;
                const float rad = rotDeg * DEG_TO_RAD_F32;
                memoCos = std::cos(rad);
                memoSin = std::sin(rad);
            }
            const float invScale = 1.0f / max(inv.p0, 0.05f);
            const float m00 =  invScale * memoCos;
            const float m01 = -invScale * memoSin * invAspect;
            const float m10 =  invScale * memoSin * aspect;
            const float m11 =  invScale * memoCos;
            const bool isTiledZoom = ((inv.flags & 1u) != 0u) || (inv.p2 > 0.5f);
            Transform2D op;
            if (isTiledZoom) {
                const bool isMirrorTile = ((inv.flags & 2u) != 0u) || (inv.p2 > 0.5f);
                op = Transform2D{ m00, m01, m10, m11, 0.0f, 0.0f, 1.0f, isMirrorTile ? 1.0f : 0.0f };
            } else {
                const float su = -inv.extra0;
                const float sv =  inv.extra1 * aspect;
                op = Transform2D{ m00, m01, m10, m11, m00 * su + m01 * sv, m10 * su + m11 * sv, 0.0f, 0.0f };
            }
            // Contravariant UV pullback: applying `op` AFTER `pendingUv` samples `pendingUv(op(uv))`
            pendingUv = op.compose(pendingUv);
            hasPendingUv = true;
            ++pendingUvFolds;
            cur->fusedInputCount++;
            cur->tileMask64 |= itemTileMask;
            continue;
        }

        // Tier 1d: CPU AffineColor Monoid Folding (Brightness / Flicker / Tint / Fade -> ColorOp)
        // Spatially-invariant affine color commutes with UV warps, so it accumulates into pendingCol
        // without sealing subsequent UV warps unless a non-commutative color field follows.
        if ((alg & TRAIT_AFFINE_COLOR) != 0ULL) {
            if (!cur && !open_epoch()) { ++i; break; }
            const float gain = (inv.p0 > 0.0f) ? inv.p0 : 1.0f;
            ColorOp op = ColorOp::from_brightness(gain);
            if (inv.p2 != 0.0f) {
                op.emitR = op.emitG = op.emitB = inv.p2;
            }
            pendingCol = pendingCol.compose(op);
            hasPendingCol = true;
            ++pendingColFolds;
            cur->fusedInputCount++;
            cur->tileMask64 |= itemTileMask;
            continue;
        }

        // Tier 2: General Anonymous ABI_UV / ABI_SAMPLE / ABI_COLOR Partitioning
        u8 targetAbiStage = 2u;
        if (abi == ABI_UV)          targetAbiStage = 0u;
        else if (abi & ABI_SAMPLE)  targetAbiStage = 1u;
        else                        targetAbiStage = 2u;

        // Canonical single-epoch grammar (ascending Z): [SMP?] -> [UV* || ACOL*] -> [NCOL*, ACOL*]
        // True mathematical contravariant pullback barriers:
        // - ABI_UV after non-commutative COLOR -> seal epoch (W o C cannot run in same shader).
        //   (ABI_UV AFTER ABI_SAMPLE fuses cleanly: (W o M)(I)(p) = f_M(I, w(p))!)
        // - ABI_SAMPLE MUST be the first non-identity operation of its Epoch:
        //   if ANY prior UV/SAMPLE/COLOR exists in `cur`, seal first so (M o W)(I)(p) = f_M(W(I), p)
        //   evaluates M at unwarped screenUv on the already-warped FBO!
        // - Epoch tape capacity check (reserve 32 vec4 safety margin).
        const bool curHasNonIdentityWork = (cur != nullptr) && (
            cur->stageCount > 0u ||
            (hasPendingUv && !pendingUv.is_identity()) ||
            (hasPendingCol && !pendingCol.is_identity())
        );
        const bool needSeal = (cur != nullptr) && (
            (targetAbiStage == 0u && hasNonCommutativeColor) ||
            (targetAbiStage == 1u && curHasNonIdentityWork) ||
            (cur->tapeVec4Count + 32u > FUSION_EPOCH_MAX_VEC4)
        );
        if (needSeal) {
            seal_epoch();
        }
        if (!cur && !open_epoch()) { ++i; break; }

        if (targetAbiStage == 0u) {
            flush_pending_uv();
        } else if (targetAbiStage == 1u) {
            // Discard any collapsed identity-only pending ops before emitting Epoch's leading SAMPLE
            flush_pending_uv();
            flush_pending_col();
            assert(cur->stageCount == 0u && cur->hasSampleStage == 0u);
            cur->hasSampleStage = 1u;
        } else {
            flush_pending_uv();
            flush_pending_col();
            hasNonCommutativeColor = true;
        }

        if (stageCount >= FUSION_MAX_STAGES || tapeVec4Used >= FUSION_TAPE_MAX_VEC4) { ++i; break; }
        const u32 availVec4s = min(FUSION_EPOCH_MAX_VEC4 - cur->tapeVec4Count,
                                   FUSION_TAPE_MAX_VEC4 - tapeVec4Used);
        const u16 relOff = cur->tapeVec4Count;
        const u16 writtenVec4s = pack_invocation_to_tape(
            inv, kOrd, width, height, paramTape.data() + (tapeVec4Used * 4u), availVec4s
        );
        if (writtenVec4s == 0u) continue;

        tapeVec4Used += writtenVec4s;
        cur->tapeVec4Count += writtenVec4s;
        const u32 posInEpoch = cur->stageCount;
        const u16 stageSchemaId = (kOrd == KERNEL_ORD_EXTERNAL) ? inv.schemaId : 0u;
        stages[stageCount++] = Stage{
            kOrd, targetAbiStage, relOff, writtenVec4s,
            stageSchemaId, inv.effectHash, inv.flags, inv.instanceSlot
        };
        cur->stageCount++;
        cur->fusedInputCount++;
        cur->tileMask64 |= itemTileMask;
        cur->auxMask |= aux_bits(alg);
        cur->aluWeightTotal += alu_weight(alg);
        const u32 keyTok = (kOrd == KERNEL_ORD_EXTERNAL)
            ? (256u + static_cast<u32>(stageSchemaId))
            : static_cast<u32>(kOrd);
        Key sk = stage_key(keyTok, targetAbiStage, posInEpoch);
        if (kOrd == KERNEL_ORD_EXTERNAL) {
            const auto& sc = fxReg.schema_unchecked(stageSchemaId);
            sk ^= splitmix64(static_cast<u64>(sc.sourceHash) ^ 0xE77EC75C4E4A0001ULL);
        }
        cur->pipelineKey = rotl64(cur->pipelineKey, 7u) ^ sk;
    }

    // Complete halo & topoSig for any tail items if epoch/stage arena saturated
    if (i < clampedCount) [[unlikely]] {
        for (; i < clampedCount; ++i) {
            const FxCall& inv = inputs[i];
            const u64 alg = inv.algebraWord;
            const bool bypassed = is_topo_bypassed_fx_call(inv, fxReg);
            const u64 token = bypassed
                ? (0xDEAD000000000000ULL ^ static_cast<u64>(i))
                : (alg ^ (static_cast<u64>(inv.slot) << 40) ^ (static_cast<u64>(inv.flags) << 24)
                       ^ (static_cast<u64>(inv.schemaId) << 8) ^ static_cast<u64>(inv.instanceSlot));
            topoH = rotl64(topoH, 9u) ^ splitmix64(token);
            const u16 hPx = compute_effect_halo_px(inv, width, height);
            if (hPx > haloAcc) haloAcc = hPx;
        }
    }

    seal_epoch();
    maxHaloPx = haloAcc;
    u64 planAuxAcc = 0ULL;
    for (u32 ei = 0u; ei < epochCount; ++ei) planAuxAcc |= epochs[ei].auxMask;
    hasAuxTexture = (planAuxAcc != 0ULL) ? 1u : 0u;
    canDirectPull = (epochCount == 1u &&
                     epochs[0].isGeomBarrier == 0u &&
                     epochs[0].hasSampleStage == 0u &&
                     (epochs[0].auxMask & (AUX_HISTORY_RING | AUX_MIP_PYRAMID)) == 0ULL &&
                     maxHaloPx == 0u) ? 1u : 0u;
    totalFboSwitches = epochCount;
    cachedWidth = width;
    cachedHeight = height;
    cachedTopoSig = topoH | static_cast<u64>(topoH == 0ULL);
}

u64 Plan::compute_topo_sig(
    const FxCall* inputs,
    u32 inputCount,
    u32 width,
    u32 height
) noexcept {
    assert(inputs != nullptr && inputCount > 0u && width > 0u && height > 0u);
    const u32 n = min(inputCount, FUSION_MAX_INPUT_EFFECTS);
    const auto& fxReg = effect_registry::EffectRegistry::instance();
    u64 h = splitmix64((static_cast<u64>(width) << 32) | static_cast<u64>(height));
    h ^= static_cast<u64>(fxReg.generation()) * 0xBF58476D1CE4E5B9ULL;
    h ^= static_cast<u64>(n) * 0x9E3779B97F4A7C15ULL;
    for (u32 i = 0u; i < n; ++i) {
        const FxCall& inv = inputs[i];
        const u64 alg = inv.algebraWord;
        const bool bypassed = is_topo_bypassed_fx_call(inv, fxReg);
        const u64 token = bypassed
            ? (0xDEAD000000000000ULL ^ static_cast<u64>(i))
            : (alg ^ (static_cast<u64>(inv.slot) << 40) ^ (static_cast<u64>(inv.flags) << 24)
                   ^ (static_cast<u64>(inv.schemaId) << 8) ^ static_cast<u64>(inv.instanceSlot));
        h = rotl64(h, 9u) ^ splitmix64(token);
    }
    return h | static_cast<u64>(h == 0ULL);
}

bool Plan::compile_or_patch(
    const Plan& prevPublished,
    const FxCall* inputs,
    u32 inputCount,
    u32 width,
    u32 height,
    const TileSum& summary
) noexcept {
    assert(inputs != nullptr && inputCount > 0u && width > 0u && height > 0u);
    const u32 n = min(inputCount, FUSION_MAX_INPUT_EFFECTS);
    const u64 sig = compute_topo_sig(inputs, n, width, height);

    // Fast Regime Hit: identical topology signature & viewport -> ZERO epoch partitioning / Zobrist / TileMask!
    if (prevPublished.epochCount > 0u &&
        prevPublished.cachedTopoSig == sig &&
        prevPublished.cachedWidth == width &&
        prevPublished.cachedHeight == height)
    {
        if (this != &prevPublished) {
            // Only copy the tiny pre-baked header slices (typically 1 epoch = 64B + 2..5 stages = 32..80B)
            epochCount          = prevPublished.epochCount;
            stageCount          = prevPublished.stageCount;
            tapeVec4Used        = prevPublished.tapeVec4Used;
            totalInputCount     = n;
            totalCpuFolded      = prevPublished.totalCpuFolded;
            totalIdentitySkip   = prevPublished.totalIdentitySkip;
            totalFboSwitches    = prevPublished.totalFboSwitches;
            foldedGaussianSigma = prevPublished.foldedGaussianSigma;
            cachedTopoSig       = sig;
            cachedWidth         = width;
            cachedHeight        = height;
            maxHaloPx           = prevPublished.maxHaloPx;
            canDirectPull       = prevPublished.canDirectPull;
            hasAuxTexture       = prevPublished.hasAuxTexture;

            std::memcpy(epochs.data(), prevPublished.epochs.data(), static_cast<usize>(epochCount) * sizeof(Epoch));
            std::memcpy(stages.data(), prevPublished.stages.data(), static_cast<usize>(stageCount) * sizeof(Stage));
        } else {
            totalInputCount = n;
        }

        const float fw = static_cast<float>(width);
        const float fh = static_cast<float>(height);
        const auto& fxReg = effect_registry::EffectRegistry::instance();

        // Walk epochs/stages & patch live floats directly into pre-baked fixed u_tape[] offsets
        u32 inIdx = 0u;
        bool patchOk = true;
        for (u32 e = 0u; e < epochCount && patchOk; ++e) {
            Epoch& ep = epochs[e];
            if (ep.isGeomBarrier != 0u) {
                while (inIdx < n) {
                    const FxCall& inv = inputs[inIdx++];
                    if ((abi_bits(inv.algebraWord) & ABI_GEOM) != 0ULL) {
                        ep.geomTimeSec = inv.timeSec;
                        ep.geomEnv     = inv.env;
                        if (ep.geomKernelOrdinal == KERNEL_ORD_EXTERNAL && ep.stageCount == 1u) {
                            const Stage& st = stages[ep.stageBegin];
                            float* dst = paramTape.data() + ((static_cast<u32>(ep.tapeVec4Begin) + static_cast<u32>(st.tapeVec4Offset)) * 4u);
                            const u16 written = pack_invocation_to_tape(inv, KERNEL_ORD_EXTERNAL, width, height, dst, st.tapeVec4Count);
                            if (written != st.tapeVec4Count) patchOk = false;
                        }
                        break;
                    }
                }
                continue;
            }

            // Collect deferred AffineColor that commutes across UV stages inside this epoch
            ColorOp deferredCol = ColorOp::identity();
            bool hasDeferredCol = false;
            Transform2D pendingUv = Transform2D::identity();
            bool hasPendingUv = false;

            const u32 stEnd = static_cast<u32>(ep.stageBegin) + static_cast<u32>(ep.stageCount);
            for (u32 s = ep.stageBegin; s < stEnd && patchOk; ++s) {
                const Stage& st = stages[s];
                float* dst = paramTape.data() + ((static_cast<u32>(ep.tapeVec4Begin) + static_cast<u32>(st.tapeVec4Offset)) * 4u);

                if (st.kernelOrdinal == KERNEL_ORD_AFFINE_2D) {
                    // Consume consecutive AFFINE_2D inputs (and commute any interleaved AFFINE_COLOR)
                    while (inIdx < n) {
                        const FxCall& inv = inputs[inIdx];
                        if (is_topo_bypassed_fx_call(inv, fxReg)) {
                            ++inIdx;
                            continue;
                        }
                        const u64 alg = inv.algebraWord;
                        if ((alg & TRAIT_AFFINE_2D) != 0ULL) {
                            const bool isTiledZoom = ((inv.flags & 1u) != 0u) || (inv.p2 > 0.5f);
                            const bool isMirrorTile = ((inv.flags & 2u) != 0u) || (inv.p2 > 0.5f);
                            const Transform2D op = isTiledZoom
                                ? Transform2D::from_zoom(max(0.05f, inv.p0), inv.p1 * DEG_TO_RAD_F32, isMirrorTile, fw, fh)
                                : Transform2D::from_shake(max(0.05f, inv.p0), inv.p1, inv.extra0, inv.extra1, fw, fh);
                            pendingUv = op.compose(pendingUv);
                            hasPendingUv = true;
                            ++inIdx;
                        } else if ((alg & TRAIT_AFFINE_COLOR) != 0ULL) {
                            const float gain = (inv.p0 > 0.0f) ? inv.p0 : 1.0f;
                            ColorOp cop = ColorOp::from_brightness(gain);
                            if (inv.p2 != 0.0f) cop.emitR = cop.emitG = cop.emitB = inv.p2;
                            deferredCol = deferredCol.compose(cop);
                            hasDeferredCol = true;
                            ++inIdx;
                        } else {
                            break;
                        }
                    }
                    if (!hasPendingUv) { patchOk = false; break; }
                    dst[0] = pendingUv.m00; dst[1] = pendingUv.m01; dst[2] = pendingUv.m10; dst[3] = pendingUv.m11;
                    dst[4] = pendingUv.tx;  dst[5] = pendingUv.ty;  dst[6] = pendingUv.tiledMode; dst[7] = pendingUv.mirrorMode;
                    pendingUv = Transform2D::identity();
                    hasPendingUv = false;
                } else if (st.kernelOrdinal == KERNEL_ORD_AFFINE_COL) {
                    while (inIdx < n) {
                        const FxCall& inv = inputs[inIdx];
                        if (is_topo_bypassed_fx_call(inv, fxReg)) {
                            ++inIdx;
                            continue;
                        }
                        const u64 alg = inv.algebraWord;
                        if ((alg & TRAIT_AFFINE_COLOR) != 0ULL) {
                            const float gain = (inv.p0 > 0.0f) ? inv.p0 : 1.0f;
                            ColorOp cop = ColorOp::from_brightness(gain);
                            if (inv.p2 != 0.0f) cop.emitR = cop.emitG = cop.emitB = inv.p2;
                            deferredCol = deferredCol.compose(cop);
                            hasDeferredCol = true;
                            ++inIdx;
                        } else {
                            break;
                        }
                    }
                    if (!hasDeferredCol) { patchOk = false; break; }
                    dst[0] = deferredCol.gainR; dst[1] = deferredCol.gainG; dst[2] = deferredCol.gainB; dst[3] = deferredCol.gainA;
                    dst[4] = deferredCol.emitR; dst[5] = deferredCol.emitG; dst[6] = deferredCol.emitB; dst[7] = deferredCol.emitA;
                    deferredCol = ColorOp::identity();
                    hasDeferredCol = false;
                } else {
                    // Advance to matching non-affine stage (commuting any AFFINE_COLOR encountered before it)
                    bool matched = false;
                    while (inIdx < n) {
                        const FxCall& inv = inputs[inIdx];
                        if (is_topo_bypassed_fx_call(inv, fxReg)) {
                            ++inIdx;
                            continue;
                        }
                        const u64 alg = inv.algebraWord;
                        if ((alg & TRAIT_AFFINE_COLOR) != 0ULL) {
                            const float gain = (inv.p0 > 0.0f) ? inv.p0 : 1.0f;
                            ColorOp cop = ColorOp::from_brightness(gain);
                            if (inv.p2 != 0.0f) cop.emitR = cop.emitG = cop.emitB = inv.p2;
                            deferredCol = deferredCol.compose(cop);
                            hasDeferredCol = true;
                            ++inIdx;
                            continue;
                        }
                        if (kernel_ordinal(alg) != st.kernelOrdinal ||
                            (st.kernelOrdinal == KERNEL_ORD_EXTERNAL && inv.schemaId != st.schemaId)) {
                            patchOk = false;
                            break;
                        }
                        const u16 written = pack_invocation_to_tape(inv, st.kernelOrdinal, width, height, dst, st.tapeVec4Count);
                        if (written != st.tapeVec4Count) {
                            patchOk = false;
                            break;
                        }
                        ++inIdx;
                        matched = true;
                        break;
                    }
                    if (!matched) { patchOk = false; break; }
                }
            }
        }
        if (patchOk) return true;
    }

    compile_chain(inputs, n, width, height, summary);
    return false;
}

// ============================================================================
// 4. TIER 3: ZERO-ALLOCATION GLSL ES 3.00 MEGA-SHADER SYNTHESIZER
//    Unified SSOT Stage Emitters (shared across synth_glsl, emit_item_fx_eval_fns,
//    and synth_pull_compositor_glsl -> zero copy-paste divergence!).
// ============================================================================

// Contravariant UV Pullback Chain:
// For ascending-Z warps [W_1, ..., W_k], (W_k o ... o W_1)(I)(p) = I(w_1(...w_k(p)...)),
// so higher-Z warps MUST execute FIRST on `uv` (reverse Z-order: sEnd - 1 down to stageBegin).
template <bool UseBaseOff, bool FullWetSpec>
static inline void emit_uv_pullback_chain(
    GlslWriter& w,
    const Plan& plan,
    const Epoch& epoch
) noexcept {
    const u32 sEnd = epoch.stageBegin + epoch.stageCount;
    assert(sEnd <= plan.stageCount);
    for (u32 i = sEnd; i-- > epoch.stageBegin; ) {
        const Stage& st = plan.stages[i];
        if (st.abiStage != 0u) continue;
        if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
            assert(st.schemaId > 0u);
            if constexpr (FullWetSpec) {
                w.append_lit("    uv = fx_ext_");
                w.append_u32(st.schemaId);
                if constexpr (UseBaseOff) w.append_lit("(uv, baseOff + ");
                else                      w.append_lit("(uv, ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
            } else {
                w.append_lit("    uv = mix(uv, fx_ext_");
                w.append_u32(st.schemaId);
                if constexpr (UseBaseOff) w.append_lit("(uv, baseOff + ");
                else                      w.append_lit("(uv, ");
                w.append_u32(st.tapeVec4Offset);
                if constexpr (UseBaseOff) w.append_lit("), clamp(u_tape[baseOff + ");
                else                      w.append_lit("), clamp(u_tape[");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit("].y, 0.0, 1.0));\n");
            }
        } else {
            assert(kKernelSnippets[st.kernelOrdinal] != nullptr);
            w.append_lit("    uv = fx_uv_");
            w.append_u32(st.kernelOrdinal);
            if constexpr (UseBaseOff) w.append_lit("(uv, baseOff + ");
            else                      w.append_lit("(uv, ");
            w.append_u32(st.tapeVec4Offset);
            w.append_lit(");\n");
        }
    }
}

// Forward-Z Color Field Chain:
// (C o W)(I)(p) = g_C(I(w(p)), p) -> ALWAYS receives unwarped screenUv (or itemUv), NEVER warped uv!
template <bool UseBaseOff, bool FullWetSpec>
static inline void emit_color_stage_chain(
    GlslWriter& w,
    const Plan& plan,
    const Epoch& epoch
) noexcept {
    const u32 sEnd = epoch.stageBegin + epoch.stageCount;
    assert(sEnd <= plan.stageCount);
    for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
        const Stage& st = plan.stages[i];
        if (st.abiStage != 2u) continue;
        if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
            assert(st.schemaId > 0u);
            if constexpr (FullWetSpec) {
                w.append_lit("    col = fx_ext_");
                w.append_u32(st.schemaId);
                if constexpr (UseBaseOff) w.append_lit("(col, itemUv, baseOff + ");
                else                      w.append_lit("(col, screenUv, ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
            } else {
                w.append_lit("    col = mix(col, fx_ext_");
                w.append_u32(st.schemaId);
                if constexpr (UseBaseOff) w.append_lit("(col, itemUv, baseOff + ");
                else                      w.append_lit("(col, screenUv, ");
                w.append_u32(st.tapeVec4Offset);
                if constexpr (UseBaseOff) w.append_lit("), clamp(u_tape[baseOff + ");
                else                      w.append_lit("), clamp(u_tape[");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit("].y, 0.0, 1.0));\n");
            }
        } else {
            assert(kKernelSnippets[st.kernelOrdinal] != nullptr);
            w.append_lit("    col = fx_col_");
            w.append_u32(st.kernelOrdinal);
            if constexpr (UseBaseOff) w.append_lit("(col, itemUv, baseOff + ");
            else                      w.append_lit("(col, screenUv, ");
            w.append_u32(st.tapeVec4Offset);
            w.append_lit(");\n");
        }
    }
}

template <bool IsItemQuad>
u32 synth_glsl(
    const Plan& plan,
    const Epoch& epoch,
    char* outBuf,
    u32 outCap,
    bool chunkedUv,
    bool fullWetSpec,
    const TapeSpec* constFoldSpec
) noexcept {
    assert(outBuf != nullptr && outCap >= 256u);
    GlslWriter w{outBuf, outCap, 0u};
    w.buf[0] = '\0';

    static const u32 kGlslHeaderPreLen  = static_cast<u32>(std::strlen(kGlslHeaderPre));
    static const u32 kGlslHeaderPostLen = static_cast<u32>(std::strlen(kGlslHeaderPost));
    static const u32 kKernelSnipLens[KERNEL_ORD_COUNT] = {
        0u,
        static_cast<u32>(std::strlen(kSnip_Affine2D)),
        static_cast<u32>(std::strlen(kSnip_AffineColor)),
        static_cast<u32>(std::strlen(kSnip_IntroOutro)),
        static_cast<u32>(std::strlen(kSnip_IntroOutro)),
        0u, 0u, 0u, 0u
    };

    w.append_n(kGlslHeaderPre, kGlslHeaderPreLen);
    emit_res_decl(w, constFoldSpec);
    w.append_n(kGlslHeaderPost, kGlslHeaderPostLen);
    if constexpr (!IsItemQuad) {
        if (chunkedUv) {
            w.append_lit("#define FX_SAMPLE_SRC(s, guv) texture(s, clamp(((guv) - u_srcChunkXform.xy) / max(u_srcChunkXform.zw, vec2(1e-5)), u_srcChunkClamp.xy, u_srcChunkClamp.zw))\n");
        } else {
            w.append_lit("#define FX_SAMPLE_SRC(s, guv) texture(s, guv)\n");
        }
    }

    // 1. Deduplicate and emit ONLY the pure GLSL snippets actually referenced by this epoch
    //    When constFoldSpec is active, fold u_tape[o + k] ONLY for snippets invoked EXACTLY ONCE in this epoch!
    const auto& fxReg = effect_registry::EffectRegistry::instance();
    const u32 sEnd = epoch.stageBegin + epoch.stageCount;
    assert(sEnd <= plan.stageCount);

    MultiArray<u8, 8> grpUseCount{};
    MultiArray<u64, 4> extSeenOnce{};
    MultiArray<u64, 4> extSeenMulti{};
    if (constFoldSpec != nullptr && constFoldSpec->invariantCnt > 0u) {
        for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
            const Stage& st = plan.stages[i];
            const u8 kOrd = st.kernelOrdinal;
            assert(kOrd < KERNEL_ORD_COUNT);
            if (kOrd == KERNEL_ORD_EXTERNAL) {
                const u16 sid = st.schemaId;
                assert(sid > 0u && sid < effect_registry::MAX_SCHEMAS);
                const u64 bit = 1ULL << (sid & 63u);
                if ((extSeenOnce[sid >> 6] & bit) != 0ULL) extSeenMulti[sid >> 6] |= bit;
                else                                       extSeenOnce[sid >> 6]  |= bit;
            } else {
                const u8 grp = kSnippetDedupGroup[kOrd];
                if (grp > 0u && grp < 8u && grpUseCount[grp] < 255u) ++grpUseCount[grp];
            }
        }
    }

    u32 emittedGroups = 0u;
    MultiArray<u64, 4> emittedExtMask{};
    emittedExtMask.fill(0ULL);
    for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
        const Stage& st = plan.stages[i];
        const u8 kOrd = st.kernelOrdinal;
        assert(kOrd < KERNEL_ORD_COUNT);
        if (kOrd == KERNEL_ORD_EXTERNAL) {
            const u16 sid = st.schemaId;
            assert(sid > 0u && sid < effect_registry::MAX_SCHEMAS);
            const u64 bit = 1ULL << (sid & 63u);
            if ((emittedExtMask[sid >> 6] & bit) == 0ULL) {
                u32 extLen = 0u;
                const char* extFn = fxReg.schema_glsl_fn_unchecked(sid, extLen);
                emittedExtMask[sid >> 6] |= bit;
                const bool canFold = (constFoldSpec != nullptr) &&
                                     (constFoldSpec->invariantCnt > 0u) &&
                                     ((extSeenMulti[sid >> 6] & bit) == 0ULL);
                if (canFold) append_folded_snippet(w, extFn, extLen, st.tapeVec4Offset, constFoldSpec);
                else         w.append_n(extFn, extLen);
            }
            continue;
        }
        const u8 grp = kSnippetDedupGroup[kOrd];
        if (grp == 0u || (emittedGroups & (1u << grp)) != 0u) continue;
        assert(kKernelSnippets[kOrd] != nullptr);
        emittedGroups |= (1u << grp);
        const bool canFold = (constFoldSpec != nullptr) &&
                             (constFoldSpec->invariantCnt > 0u) &&
                             (grp < 8u && grpUseCount[grp] == 1u);
        if (canFold) append_folded_snippet(w, kKernelSnippets[kOrd], kKernelSnipLens[kOrd], st.tapeVec4Offset, constFoldSpec);
        else         w.append_n(kKernelSnippets[kOrd], kKernelSnipLens[kOrd]);
    }

    // 2. Emit straight-line zero-branch void main() chaining [UV* reverse-Z] -> [SAMPLE] -> [COLOR* @ screenUv]
    if constexpr (!IsItemQuad) {
        if (chunkedUv) {
            w.append_lit("\nvoid main() {\n    vec2 screenUv = v_uv * u_chunkXform.zw + u_chunkXform.xy;\n    vec2 uv = screenUv;\n");
        } else {
            w.append_lit("\nvoid main() {\n    vec2 screenUv = v_uv;\n    vec2 uv = screenUv;\n");
        }
    } else {
        (void)chunkedUv;
        w.append_lit("\nvoid main() {\n    vec2 screenUv = v_uv;\n    vec2 uv = screenUv;\n");
    }

    // Stage 1: Contravariant Coordinate Diffeomorphism chain (ABI_UV, reverse Z-order)
    if (fullWetSpec) emit_uv_pullback_chain<false, true>(w, plan, epoch);
    else             emit_uv_pullback_chain<false, false>(w, plan, epoch);

    // Map UV into local texture UV + branchless Zero-Alpha Border for ItemQuad
    if constexpr (IsItemQuad) {
        w.append_lit("    vec2 srcUv = uv;\n"
                     "    vec2 inB = step(vec2(0.0), srcUv) * step(srcUv, vec2(1.0));\n"
                     "    vec2 texUv = vec2(srcUv.x, 1.0 - srcUv.y);\n");
    } else if (chunkedUv) {
        w.append_lit("    vec2 srcUv = clamp((clamp(uv, 0.001, 0.999) - u_srcChunkXform.xy) / max(u_srcChunkXform.zw, vec2(1e-5)), u_srcChunkClamp.xy, u_srcChunkClamp.zw);\n");
    } else {
        w.append_lit("    vec2 srcUv = clamp(uv, 0.001, 0.999);\n");
    }

    // Stage 2: Anisotropic / Multi-tap Sampler (0 or 1 ABI_SAMPLE)
    bool emittedSample = false;
    for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
        const Stage& st = plan.stages[i];
        if (st.abiStage != 1u) continue;
        if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
            assert(st.schemaId > 0u);
            if constexpr (IsItemQuad) {
                w.append_lit("    vec4 col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_src, clamp(texUv, 0.001, 0.999), ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(") * (inB.x * inB.y);\n");
                if (!fullWetSpec) {
                    w.append_lit("    if (u_tape[");
                    w.append_u32(st.tapeVec4Offset);
                    w.append_lit("].y < 0.999) col = mix(texture(u_src, clamp(texUv, 0.001, 0.999)) * (inB.x * inB.y), col, clamp(u_tape[");
                    w.append_u32(st.tapeVec4Offset);
                    w.append_lit("].y, 0.0, 1.0));\n");
                }
            } else {
                w.append_lit("    vec4 col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_src, srcUv, ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
                if (!fullWetSpec) {
                    w.append_lit("    if (u_tape[");
                    w.append_u32(st.tapeVec4Offset);
                    w.append_lit("].y < 0.999) col = mix(texture(u_src, srcUv), col, clamp(u_tape[");
                    w.append_u32(st.tapeVec4Offset);
                    w.append_lit("].y, 0.0, 1.0));\n");
                }
            }
        } else {
            assert(kKernelSnippets[st.kernelOrdinal] != nullptr);
            if constexpr (IsItemQuad) {
                w.append_lit("    vec4 col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_src, clamp(texUv, 0.001, 0.999), ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(") * (inB.x * inB.y);\n");
            } else {
                // Built-in samplers (Intro/Outro) evaluate spatial masks in GLOBAL screen uv
                // and fetch texture via FX_SAMPLE_SRC(s, suv) -> 100% seam-free & bit-exact!
                w.append_lit("    vec4 col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_src, clamp(uv, 0.001, 0.999), ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
            }
        }
        emittedSample = true;
        break;
    }
    if (!emittedSample) {
        if constexpr (IsItemQuad) {
            w.append_lit("    vec4 col = texture(u_src, texUv) * (inB.x * inB.y);\n");
        } else {
            w.append_lit("    vec4 col = FX_SAMPLE_SRC(u_src, clamp(uv, 0.001, 0.999));\n");
        }
    }

    // Stage 3: Radiometric & Procedural Color Field chain (ABI_COLOR @ unwarped screenUv)
    if (fullWetSpec) emit_color_stage_chain<false, true>(w, plan, epoch);
    else             emit_color_stage_chain<false, false>(w, plan, epoch);

    if constexpr (IsItemQuad) {
        w.append_lit("    outColor = col * u_tape[0].w;\n}\n");
    } else {
        w.append_lit("    outColor = col;\n}\n");
    }
    return w.len;
}

template u32 synth_glsl<false>(const Plan&, const Epoch&, char*, u32, bool, bool, const TapeSpec*) noexcept;
template u32 synth_glsl<true>(const Plan&, const Epoch&, char*, u32, bool, bool, const TapeSpec*) noexcept;

// ============================================================================
// 4b. UNIFIED SINGLE-PASS PULL-COMPOSITOR GLSL SYNTHESIZER (UFE THEOREM 2.1 + 2.2)
// Fuses [Stage ABI_UV] -> [2D/3D Homography + Active Texture2DArray Tiers + Embedded Item FX
// Chains + Partitioned Blend / Early-Alpha Stop] -> [Stage ABI_COLOR] straight into
// Default Framebuffer (fbo=0) in 1 SINGLE DRAW CALL (0 intermediate 4K FBOs!).
// ============================================================================
constexpr const char* kPullHeaderPre = R"(#version 300 es
precision highp float;
precision highp int;
in vec2 v_uv;
)";

constexpr const char* kPullHeaderPost = R"(uniform sampler2D u_noiseAtlas;
uniform vec4 u_chunkXform;
uniform vec4 u_bgColor;
uniform int  u_layerCount;
uniform int  u_splitIdx;
layout(std140) uniform EffectTape {
    vec4 u_tape[256];
};
layout(std140) uniform PullLayers {
    vec4 u_layerBuf[192]; // 32 layers x 6 vec4 (row0, row1, row2, rect, col, meta)
};
layout(std140) uniform AudioFft {
    vec4 u_fft[8]; // 32-band audio spectrum (Play == Seek bit-exact)
};
out vec4 outColor;
)";

constexpr const char* kSharedBankHelpers = R"(
float fx_fft(float band) {
    int b = clamp(int(band + 0.5), 0, 31);
    vec4 v = u_fft[b >> 2];
    int c = b & 3;
    return (c == 0) ? v.x : ((c == 1) ? v.y : ((c == 2) ? v.z : v.w));
}

int op_not(int value) { return ~value; }
ivec2 op_not(ivec2 a) { return ~a; }
ivec3 op_not(ivec3 a) { return ~a; }
ivec4 op_not(ivec4 a) { return ~a; }
int int_bitfieldInsert(int base, int insert, int offset, int bits) {
    int mask = ((1 << bits) - 1) << offset;
    return (base & ~mask) | ((insert << offset) & mask);
}
float fx_sat(float x) { return clamp(x, 0.0, 1.0); }
vec2  fx_sat(vec2 x)  { return clamp(x, 0.0, 1.0); }
vec3  fx_sat(vec3 x)  { return clamp(x, 0.0, 1.0); }
vec4  fx_sat(vec4 x)  { return clamp(x, 0.0, 1.0); }
vec3 fx_srgb_to_lin(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    return col * (col * (col * 0.305306011 + 0.682171111) + 0.012522878);
}
vec3 fx_lin_to_srgb(vec3 c) {
    vec3 col = max(c, vec3(0.0));
    vec3 s1 = sqrt(col);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    return max(vec3(0.0), 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.0225411470 * col);
}
float fx_hash1(float n) { return fract(sin(n) * 43758.5453); }
float fx_hash2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float fx_val_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(fx_hash2(i), fx_hash2(i + vec2(1.0, 0.0)), f.x),
               mix(fx_hash2(i + vec2(0.0, 1.0)), fx_hash2(i + vec2(1.0, 1.0)), f.x), f.y);
}
mediump float fx_tex_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return textureLod(u_noiseAtlas, (i + f + 0.5) * (1.0 / 256.0), 0.0).r;
}
)";

constexpr const char* kItemBatchHeaderPre = R"(#version 300 es
precision highp float;
precision highp int;
in vec2 v_uv;
flat in vec3 v_texScale;
flat in mediump vec4 v_color;
flat in ivec4 v_info;
flat in int v_baseOff;
)";

constexpr const char* kItemBatchHeaderPost = R"(uniform sampler2D u_noiseAtlas;
uniform vec2 u_res;
layout(std140) uniform EffectTape {
    vec4 u_tape[1024];
};
layout(std140) uniform AudioFft {
    vec4 u_fft[8];
};
out mediump vec4 outColor;
)";

// Shared Single-Source-of-Truth Item-FX GLSL Evaluator Emitter (used by Pull-Compositor AND Instanced ItemBatch!)
static void emit_item_fx_eval_fns(
    GlslWriter& w,
    Span<const PullItemFxDesc> itemChains,
    bool hasMode0 = true,
    bool hasPad = true,
    bool opaqueOut = false
) noexcept {
    const u32 chainCount = static_cast<u32>(itemChains.size());
    for (u32 c = 0u; c < chainCount; ++c) {
        const Plan& ip = *itemChains[c].plan;
        const Epoch& ie = *itemChains[c].epoch;
        const u32 isEnd = ie.stageBegin + ie.stageCount;
        bool chainHasUv = false;
        for (u32 i = ie.stageBegin; i < isEnd; ++i) {
            if (ip.stages[i].abiStage == 0u) { chainHasUv = true; break; }
        }
        const bool needInside = hasPad || chainHasUv;

        w.append_lit("\nmediump vec4 eval_item_fx_");
        w.append_u32(c + 1u);
        w.append_lit("(vec2 uv, int mode, int tier, int slice, vec2 uvScale, float halfTex, mediump vec4 lc, int baseOff) {\n"
                     "    vec2 itemUv = uv;\n");

        // Item ABI_UV chain (contravariant reverse Z-order, wetMix invariant == 1.0 -> direct call)
        emit_uv_pullback_chain<true, true>(w, ip, ie);

        // Branchless Zero-Alpha Border (elided when padPx==0 && !chainHasUv since v_uv in [0,1]^2!)
        if (needInside) {
            w.append_lit("    vec2 inB = step(vec2(0.0), uv) * step(uv, vec2(1.0));\n"
                         "    float inside = inB.x * inB.y;\n");
        }
        w.append_lit("    vec2 texUv = vec2(uv.x, 1.0 - uv.y);\n"
                     "    mediump vec4 col;\n");
        if (hasMode0) {
            if (needInside) {
                w.append_lit("    if (mode == 0) {\n"
                             "        col = vec4(lc.rgb, 1.0) * inside;\n"
                             "    } else {\n");
            } else {
                w.append_lit("    if (mode == 0) {\n"
                             "        col = vec4(lc.rgb, 1.0);\n"
                             "    } else {\n");
            }
        }
        bool emittedSample = false;
        for (u32 i = ie.stageBegin; i < isEnd; ++i) {
            const Stage& st = ip.stages[i];
            if (st.abiStage != 1u) continue;
            if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
                assert(st.schemaId > 0u);
                w.append_lit("        vec2 suvItem = clamp(texUv, 0.001, 0.999);\n"
                             "        if (slice == 0) col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_dynTex0, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else if (slice == 1) col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_dynTex1, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else if (slice == 2) col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_dynTex2, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else col = fx_ext_");
                w.append_u32(st.schemaId);
                w.append_lit("(u_dynTex3, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
                if (needInside) w.append_lit("        col *= inside;\n");
            } else {
                assert(kKernelSnippets[st.kernelOrdinal] != nullptr);
                w.append_lit("        vec2 suvItem = clamp(texUv, 0.001, 0.999);\n"
                             "        if (slice == 0) col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_dynTex0, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else if (slice == 1) col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_dynTex1, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else if (slice == 2) col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_dynTex2, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n        else col = fx_smp_");
                w.append_u32(st.kernelOrdinal);
                w.append_lit("(u_dynTex3, suvItem, baseOff + ");
                w.append_u32(st.tapeVec4Offset);
                w.append_lit(");\n");
                if (needInside) w.append_lit("        col *= inside;\n");
            }
            emittedSample = true;
            break;
        }
        if (!emittedSample) {
            if (needInside) {
                w.append_lit("        col = pull_sample_bank(tier, slice, texUv, uvScale, halfTex) * inside;\n");
            } else {
                w.append_lit("        col = pull_sample_bank(tier, slice, texUv, uvScale, halfTex);\n");
            }
        }
        if (hasMode0) {
            w.append_lit("    }\n");
        }

        // Item ABI_COLOR chain (forward Z-order @ unwarped itemUv, wetMix invariant == 1.0)
        emit_color_stage_chain<true, true>(w, ip, ie);

        // Phase-1 Early-Z Opaque output (GL_BLEND=OFF, formally proved alpha==1.0)
        if (opaqueOut) {
            if (hasMode0) {
                w.append_lit("    return (mode == 0) ? vec4(col.rgb, 1.0) : vec4(col.rgb * lc.rgb, 1.0);\n}\n");
            } else {
                w.append_lit("    return vec4(col.rgb * lc.rgb, 1.0);\n}\n");
            }
            continue;
        }

        // Apply item tint/alpha (omitted mode0 branch at compile-time when absent!)
        if (hasMode0) {
            w.append_lit("    return (mode == 0) ? (col * lc.a) : (vec4(col.rgb * lc.rgb, col.a) * lc.a);\n}\n");
        } else {
            w.append_lit("    return vec4(col.rgb * lc.rgb, col.a) * lc.a;\n}\n");
        }
    }
}

u32 synth_item_batch_instanced_glsl(
    Span<const PullItemFxDesc> itemChains,
    u16 batchSpecMask,
    char* outBuf,
    u32 outCap
) noexcept {
    assert(outBuf != nullptr && outCap >= 512u);
    assert(itemChains.size() <= PULL_MAX_ITEM_CHAINS);
    GlslWriter w{outBuf, outCap, 0u};
    w.buf[0] = '\0';

    const u32 chainCount = static_cast<u32>(itemChains.size());
    bool anySampleChain = false;
    for (u32 c = 0u; c < chainCount; ++c) {
        if (itemChains[c].epoch->hasSampleStage != 0u) { anySampleChain = true; break; }
    }
    u8 tierMask = static_cast<u8>(batchSpecMask & 0x0Fu);
    const bool emitDyn   = ((batchSpecMask & ITEM_BATCH_SPEC_DYN_TEX) != 0u) || anySampleChain;
    const bool hasMode0  = (batchSpecMask & ITEM_BATCH_SPEC_MODE_SOLID) != 0u;
    const bool opaqueOut = (batchSpecMask & ITEM_BATCH_SPEC_OPAQUE_OUT) != 0u;
    const bool hasPad    = (!opaqueOut) && ((batchSpecMask & ITEM_BATCH_SPEC_HAS_PAD) != 0u);
    const bool hasPlain  = (batchSpecMask & ITEM_BATCH_SPEC_HAS_PLAIN) != 0u || (chainCount == 0u);
    if (tierMask == 0u && !emitDyn) tierMask = 0x01u;

    static const u32 kPreLen  = static_cast<u32>(std::strlen(kItemBatchHeaderPre));
    static const u32 kPostLen = static_cast<u32>(std::strlen(kItemBatchHeaderPost));
    static const u32 kHlpLen  = static_cast<u32>(std::strlen(kSharedBankHelpers));
    w.append_n(kItemBatchHeaderPre, kPreLen);
    for (u32 t = 0u; t < 4u; ++t) {
        if ((tierMask & (1u << t)) != 0u) {
            w.append_lit("uniform highp sampler2DArray u_texArr");
            w.append_u32(t);
            w.append_lit(";\n");
        }
    }
    if (emitDyn) {
        w.append_lit("uniform sampler2D u_dynTex0;\n"
                     "uniform sampler2D u_dynTex1;\n"
                     "uniform sampler2D u_dynTex2;\n"
                     "uniform sampler2D u_dynTex3;\n");
    }
    w.append_n(kItemBatchHeaderPost, kPostLen);
    w.append_n(kSharedBankHelpers, kHlpLen);

    // Emit minimal specialized pull_sample_bank (SSOT shared with PullCompositor!)
    emit_specialized_sample_bank(w, tierMask, emitDyn);

    const auto& fxReg = effect_registry::EffectRegistry::instance();
    u32 emittedGroups = 0u;
    MultiArray<u64, 4> emittedExtMask{};
    emittedExtMask.fill(0ULL);
    for (u32 c = 0u; c < chainCount; ++c) {
        const Plan& p = *itemChains[c].plan;
        const Epoch& ep = *itemChains[c].epoch;
        const u32 sEnd = ep.stageBegin + ep.stageCount;
        for (u32 i = ep.stageBegin; i < sEnd; ++i) {
            const Stage& st = p.stages[i];
            const u8 kOrd = st.kernelOrdinal;
            assert(kOrd < KERNEL_ORD_COUNT);
            if (kOrd == KERNEL_ORD_EXTERNAL) {
                const u16 sid = st.schemaId;
                assert(sid > 0u && sid < effect_registry::MAX_SCHEMAS);
                const u64 bit = 1ULL << (sid & 63u);
                if ((emittedExtMask[sid >> 6] & bit) == 0ULL) {
                    u32 extLen = 0u;
                    const char* extFn = fxReg.schema_glsl_fn_unchecked(sid, extLen);
                    emittedExtMask[sid >> 6] |= bit;
                    w.append_n(extFn, extLen);
                }
                continue;
            }
            const u8 grp = kSnippetDedupGroup[kOrd];
            if (grp == 0u || (emittedGroups & (1u << grp)) != 0u) continue;
            assert(kKernelSnippets[kOrd] != nullptr);
            emittedGroups |= (1u << grp);
            w.append(kKernelSnippets[kOrd]);
        }
    }

    emit_item_fx_eval_fns(w, itemChains, hasMode0, hasPad, opaqueOut);

    w.append_lit("\nvoid main() {\n");
    if (!hasPlain && chainCount == 1u) {
        w.append_lit("    outColor = eval_item_fx_1(v_uv, v_info.z, v_info.x, v_info.y, v_texScale.xy, v_texScale.z, v_color, v_baseOff);\n}\n");
        return w.len;
    }
    if (chainCount > 0u) {
        if (hasPlain) {
            w.append_lit("    int fxChainId = v_info.w;\n    if (fxChainId > 0) {\n");
        } else {
            w.append_lit("    int fxChainId = v_info.w;\n");
        }
        for (u32 c = 0u; c < chainCount; ++c) {
            if (!hasPlain && c + 1u == chainCount) {
                w.append_lit("    outColor = eval_item_fx_");
                w.append_u32(c + 1u);
                w.append_lit("(v_uv, v_info.z, v_info.x, v_info.y, v_texScale.xy, v_texScale.z, v_color, v_baseOff);\n");
            } else {
                if (c == 0u) w.append_lit("        if (fxChainId == ");
                else         w.append_lit("        else if (fxChainId == ");
                w.append_u32(c + 1u);
                w.append_lit(") { outColor = eval_item_fx_");
                w.append_u32(c + 1u);
                w.append_lit("(v_uv, v_info.z, v_info.x, v_info.y, v_texScale.xy, v_texScale.z, v_color, v_baseOff); return; }\n");
            }
        }
        if (hasPlain) {
            w.append_lit("    }\n");
        } else {
            w.append_lit("}\n");
            return w.len;
        }
    }
    if (opaqueOut) {
        if (hasMode0) {
            w.append_lit("    if (v_info.z == 0) { outColor = vec4(v_color.rgb, 1.0); return; }\n");
        }
        w.append_lit("    mediump vec4 tex = pull_sample_bank(v_info.x, v_info.y, vec2(v_uv.x, 1.0 - v_uv.y), v_texScale.xy, v_texScale.z);\n"
                     "    outColor = vec4(tex.rgb * v_color.rgb, 1.0);\n}\n");
        return w.len;
    }
    if (hasMode0) {
        w.append_lit("    if (v_info.z == 0) { outColor = vec4(v_color.rgb * v_color.a, v_color.a); return; }\n");
    }
    w.append_lit("    mediump vec4 tex = pull_sample_bank(v_info.x, v_info.y, vec2(v_uv.x, 1.0 - v_uv.y), v_texScale.xy, v_texScale.z);\n"
                 "    outColor = vec4(tex.rgb * v_color.rgb, tex.a) * v_color.a;\n}\n");
    return w.len;
}

constexpr const char* kPullBlendApplySnippet = R"(
// Theorem 2.2: Exact premultiplied blend algebra matching hardware kBlendFactors bit-for-bit!
mediump vec4 fx_blend_apply(int mode, mediump vec4 src, mediump vec4 dst) {
    if (mode == 0) return src + dst * (1.0 - src.a);
    if (mode == 1) return vec4(src.rgb * (1.0 - dst.rgb) + dst.rgb * (1.0 - src.a), dst.a); // Invert
    if (mode == 2) return vec4(src.rgb * dst.rgb + dst.rgb * (1.0 - src.a), dst.a);         // Multiply
    if (mode == 3) return vec4(src.rgb * (1.0 - dst.rgb) + dst.rgb, dst.a);                 // Screen
    if (mode == 4) return vec4(src.rgb + dst.rgb, dst.a);                                   // Add
    if (mode == 5) return dst * (1.0 - src.a);                                              // Erase
    if (mode == 7) { // Overlay (premultiplied)
        mediump vec3 ov = mix(2.0 * src.rgb * dst.rgb,
                              vec3(1.0) - 2.0 * (1.0 - src.rgb) * (1.0 - dst.rgb),
                              step(vec3(0.5), dst.rgb));
        return vec4(ov * src.a + dst.rgb * (1.0 - src.a), dst.a);
    }
    if (mode == 8) return vec4(abs(dst.rgb - src.rgb) * src.a + dst.rgb * (1.0 - src.a), dst.a); // Difference
    if (mode == 9) return vec4(min(src.rgb, dst.rgb) + dst.rgb * (1.0 - src.a), dst.a);          // Darken
    if (mode == 10) return vec4(max(src.rgb, dst.rgb), max(src.a, dst.a));                       // Lighten
    return src + dst * (1.0 - src.a);
}
)";

template <bool HasNonOverBlend, bool IsGroupPull>
u32 synth_pull_compositor_glsl(
    const Plan* stagePlan,
    const Epoch* stageEpoch,
    Span<const PullItemFxDesc> itemChains,
    char* outBuf,
    u32 outCap,
    u16 pullSpecMask,
    u8  fixedLayerCount,
    const TapeSpec* stageConstSpec
) noexcept {
    assert(outBuf != nullptr && outCap >= 512u);
    assert(itemChains.size() <= PULL_MAX_ITEM_CHAINS);
    GlslWriter w{outBuf, outCap, 0u};
    w.buf[0] = '\0';

    const u32 chainCount = static_cast<u32>(itemChains.size());
    bool anySampleChain = false;
    for (u32 c = 0u; c < chainCount; ++c) {
        assert(itemChains[c].plan != nullptr && itemChains[c].epoch != nullptr);
        if (itemChains[c].epoch->hasSampleStage != 0u) { anySampleChain = true; break; }
    }
    u8 tierMask = static_cast<u8>(pullSpecMask & 0x0Fu);
    const bool emitDyn      = ((pullSpecMask & PULL_SPEC_DYN_TEX) != 0u) || anySampleChain;
    const bool hasMode0     = (pullSpecMask & PULL_SPEC_MODE_SOLID) != 0u;
    const bool stageFullWet = (pullSpecMask & PULL_SPEC_FULL_WET) != 0u;
    const bool capOnly      = (pullSpecMask & PULL_SPEC_CAP_LAYERS) != 0u;
    if (tierMask == 0u && !emitDyn) tierMask = 0x01u;
    const u32 tripN   = (fixedLayerCount > 0u && fixedLayerCount <= PULL_MAX_LAYERS)
        ? static_cast<u32>(fixedLayerCount) : 32u;
    const bool exactN = (!capOnly) && (fixedLayerCount > 0u && fixedLayerCount <= PULL_MAX_LAYERS);

    static const u32 kPullPreLen  = static_cast<u32>(std::strlen(kPullHeaderPre));
    static const u32 kPullPostLen = static_cast<u32>(std::strlen(kPullHeaderPost));
    static const u32 kSharedHlpLen = static_cast<u32>(std::strlen(kSharedBankHelpers));
    w.append_n(kPullHeaderPre, kPullPreLen);
    for (u32 t = 0u; t < 4u; ++t) {
        if ((tierMask & (1u << t)) != 0u) {
            w.append_lit("uniform highp sampler2DArray u_texArr");
            w.append_u32(t);
            w.append_lit(";\n");
        }
    }
    if (emitDyn) {
        w.append_lit("uniform sampler2D u_dynTex0;\n"
                     "uniform sampler2D u_dynTex1;\n"
                     "uniform sampler2D u_dynTex2;\n"
                     "uniform sampler2D u_dynTex3;\n");
    }
    emit_res_decl(w, stageConstSpec);
    w.append_n(kPullHeaderPost, kPullPostLen);
    if constexpr (IsGroupPull) {
        w.append_lit("uniform vec4 u_grpClipRect;\nuniform vec4 u_grpMod;\n");
    }
    w.append_n(kSharedBankHelpers, kSharedHlpLen);
    emit_specialized_sample_bank(w, tierMask, emitDyn);

    if constexpr (HasNonOverBlend) {
        static const u32 kBlendLen = static_cast<u32>(std::strlen(kPullBlendApplySnippet));
        w.append_n(kPullBlendApplySnippet, kBlendLen);
    }

    const auto& fxReg = effect_registry::EffectRegistry::instance();

    // Count snippet occurrences across BOTH stageEpoch and ALL itemChains so stageConstSpec
    // NEVER cross-folds a helper shared by a second stage invocation or an itemChain!
    MultiArray<u8, 8> grpUseCount{};
    MultiArray<u64, 4> extSeenOnce{};
    MultiArray<u64, 4> extSeenMulti{};
    const bool foldStage = (stagePlan != nullptr && stageEpoch != nullptr &&
                            stageConstSpec != nullptr && stageConstSpec->invariantCnt > 0u);
    if (foldStage) {
        auto count_epoch = [&](const Plan& p, const Epoch& ep) noexcept {
            const u32 sEnd = ep.stageBegin + ep.stageCount;
            assert(sEnd <= p.stageCount);
            for (u32 i = ep.stageBegin; i < sEnd; ++i) {
                const Stage& st = p.stages[i];
                const u8 kOrd = st.kernelOrdinal;
                if (kOrd == KERNEL_ORD_EXTERNAL) {
                    const u16 sid = st.schemaId;
                    const u64 bit = 1ULL << (sid & 63u);
                    if ((extSeenOnce[sid >> 6] & bit) != 0ULL) extSeenMulti[sid >> 6] |= bit;
                    else                                       extSeenOnce[sid >> 6]  |= bit;
                } else {
                    const u8 grp = kSnippetDedupGroup[kOrd];
                    if (grp > 0u && grp < 8u && grpUseCount[grp] < 255u) ++grpUseCount[grp];
                }
            }
        };
        count_epoch(*stagePlan, *stageEpoch);
        for (u32 c = 0u; c < chainCount; ++c) {
            count_epoch(*itemChains[c].plan, *itemChains[c].epoch);
        }
    }

    u32 emittedGroups = 0u;
    MultiArray<u64, 4> emittedExtMask{};
    emittedExtMask.fill(0ULL);

    auto emit_epoch_snippets = [&](const Plan& p, const Epoch& ep, bool allowSample, const TapeSpec* foldSpec) noexcept -> bool {
        const u32 sEnd = ep.stageBegin + ep.stageCount;
        assert(sEnd <= p.stageCount);
        for (u32 i = ep.stageBegin; i < sEnd; ++i) {
            const Stage& st = p.stages[i];
            if (!allowSample && st.abiStage == 1u) return false;
            const u8 kOrd = st.kernelOrdinal;
            assert(kOrd < KERNEL_ORD_COUNT);
            if (kOrd == KERNEL_ORD_EXTERNAL) {
                const u16 sid = st.schemaId;
                assert(sid > 0u && sid < effect_registry::MAX_SCHEMAS);
                const u64 bit = 1ULL << (sid & 63u);
                if ((emittedExtMask[sid >> 6] & bit) == 0ULL) {
                    u32 extLen = 0u;
                    const char* extFn = fxReg.schema_glsl_fn_unchecked(sid, extLen);
                    emittedExtMask[sid >> 6] |= bit;
                    const bool canFold = (foldSpec != nullptr) && ((extSeenMulti[sid >> 6] & bit) == 0ULL);
                    if (canFold) append_folded_snippet(w, extFn, extLen, st.tapeVec4Offset, foldSpec);
                    else         w.append_n(extFn, extLen);
                }
                continue;
            }
            const u8 grp = kSnippetDedupGroup[kOrd];
            if (grp == 0u || (emittedGroups & (1u << grp)) != 0u) continue;
            assert(kKernelSnippets[kOrd] != nullptr);
            emittedGroups |= (1u << grp);
            const u32 snipLen = static_cast<u32>(std::strlen(kKernelSnippets[kOrd]));
            const bool canFold = (foldSpec != nullptr) && (grp < 8u && grpUseCount[grp] == 1u);
            if (canFold) append_folded_snippet(w, kKernelSnippets[kOrd], snipLen, st.tapeVec4Offset, foldSpec);
            else         w.append_n(kKernelSnippets[kOrd], snipLen);
        }
        return true;
    };

    // 1. Emit all deduplicated helper snippets used by stageEpoch + itemChains[0..n-1]
    if (stagePlan && stageEpoch) {
        if (!emit_epoch_snippets(*stagePlan, *stageEpoch, false, foldStage ? stageConstSpec : nullptr)) return 0u;
    }
    for (u32 c = 0u; c < chainCount; ++c) {
        if (!emit_epoch_snippets(*itemChains[c].plan, *itemChains[c].epoch, true, nullptr)) return 0u;
    }

    // 2. Emit per-chain item GPU evaluators eval_item_fx_<1..K> (Single Source of Truth!)
    emit_item_fx_eval_fns(w, itemChains, hasMode0, true, false);

    // 3. Unified per-layer evaluator: AABB Early-Reject + 2D/3D Homography Pullback + Item FX dispatch
    w.append_lit(R"(
mediump vec4 eval_pull_layer(int i, vec2 sp, out int outBlend) {
    outBlend = 0;
    int bIdx = i * 6;
    vec4 rct = u_layerBuf[bIdx + 3];
    if (sp.x < rct.x || sp.x > rct.z || sp.y < rct.y || sp.y > rct.w) return vec4(0.0);
    vec4 r0 = u_layerBuf[bIdx + 0];
    vec4 r1 = u_layerBuf[bIdx + 1];
    vec4 r2 = u_layerBuf[bIdx + 2];
    float pw = r2.x * sp.x + r2.y * sp.y + r2.z;
    if (pw <= 1e-5) return vec4(0.0);
    vec2 luv = vec2(r0.x * sp.x + r0.y * sp.y + r0.z,
                    r1.x * sp.x + r1.y * sp.y + r1.z) / pw;
    vec4 meta = u_layerBuf[bIdx + 5];
    uint pm = floatBitsToUint(meta.x);
    int texSlice  = int(pm & 0xFFFu);
    int texTier   = int((pm >> 12u) & 0x7u);
    outBlend      = int((pm >> 15u) & 0x1Fu);
    int mode      = int((pm >> 20u) & 0x3u);
    int fxChainId = int((pm >> 22u) & 0x1Fu);
    int lFlags    = int((pm >> 27u) & 0x1Fu);
    if ((lFlags & 1) == 0) {
        if (luv.x < 0.0 || luv.x > 1.0 || luv.y < 0.0 || luv.y > 1.0) return vec4(0.0);
    }
    mediump vec4 lc = u_layerBuf[bIdx + 4];
)");
    if (chainCount > 0u) {
        w.append_lit("    if (fxChainId > 0) {\n"
                     "        int baseOff = int(meta.w + 0.5);\n");
        for (u32 c = 0u; c < chainCount; ++c) {
            if (c == 0u) w.append_lit("        if (fxChainId == ");
            else         w.append_lit("        else if (fxChainId == ");
            w.append_u32(c + 1u);
            w.append_lit(") return eval_item_fx_");
            w.append_u32(c + 1u);
            w.append_lit("(luv, mode, texTier, texSlice, vec2(r0.w, r1.w), r2.w, lc, baseOff);\n");
        }
        w.append_lit("    }\n");
    }
    if (hasMode0) {
        w.append_lit("    if (mode == 0) {\n        return vec4(lc.rgb * lc.a, lc.a);\n    }\n");
    }
    w.append_lit("    mediump vec4 tex = pull_sample_bank(texTier, texSlice, vec2(luv.x, 1.0 - luv.y), vec2(r0.w, r1.w), r2.w);\n"
                 "    return vec4(tex.rgb * lc.rgb, tex.a) * lc.a;\n}\n");

    // 4. void main(): Stage ABI_UV (reverse Z) -> Compositor Loop -> Stage ABI_COLOR (@ screenUv)
    w.append_lit("\nvoid main() {\n    vec2 screenUv = v_uv * u_chunkXform.zw + u_chunkXform.xy;\n    vec2 uv = screenUv;\n");
    if (stagePlan && stageEpoch) {
        if (stageFullWet) emit_uv_pullback_chain<false, true>(w, *stagePlan, *stageEpoch);
        else              emit_uv_pullback_chain<false, false>(w, *stagePlan, *stageEpoch);
    }

    w.append_lit("    vec2 suv = clamp(uv, 0.001, 0.999);\n"
                 "    vec2 sp = vec2(suv.x, 1.0 - suv.y) * u_res;\n");

    if constexpr (!HasNonOverBlend) {
        // Pure Front-to-Back Early-Alpha Stop (0 blend dispatch overhead, Overdraw == 1.0x!)
        if (exactN && tripN == 1u) {
            w.append_lit(R"(    int dummyBlend = 0;
    mediump vec4 col = eval_pull_layer(0, sp, dummyBlend);
    if (col.a < 0.996) {
        mediump float rem = 1.0 - col.a;
        col.rgb += rem * (u_bgColor.rgb * u_bgColor.a);
        col.a   += rem * u_bgColor.a;
    }
)");
        } else {
            w.append_lit("    mediump vec4 col = vec4(0.0);\n"
                         "    int dummyBlend = 0;\n"
                         "    for (int i = 0; i < ");
            w.append_u32(tripN);
            w.append_lit("; ++i) {\n");
            if (exactN) {
                w.append_lit("        if (col.a >= 0.996) break;\n");
            } else {
                w.append_lit("        if (i >= u_layerCount || col.a >= 0.996) break;\n");
            }
            w.append_lit(R"(        mediump vec4 src = eval_pull_layer(i, sp, dummyBlend);
        if (src.a <= 0.0 && dot(src.rgb, src.rgb) <= 0.0) continue;
        mediump float rem = 1.0 - col.a;
        col.rgb += rem * src.rgb;
        col.a   += rem * src.a;
    }
    if (col.a < 0.996) {
        mediump float rem = 1.0 - col.a;
        col.rgb += rem * (u_bgColor.rgb * u_bgColor.a);
        col.a   += rem * u_bgColor.a;
    }
)");
        }
    } else {
        // Theorem 2.2: Partitioned Hybrid Compositor (0..u_splitIdx-1 F2B Early-Stop, u_layerCount-1..u_splitIdx B2F exact!)
        w.append_lit("    mediump vec4 top = vec4(0.0);\n"
                     "    int lBlend = 0;\n"
                     "    for (int i = 0; i < ");
        w.append_u32(tripN);
        w.append_lit(R"(; ++i) {
        if (i >= u_splitIdx || top.a >= 0.9981) break;
        mediump vec4 src = eval_pull_layer(i, sp, lBlend);
        if (src.a <= 0.0 && dot(src.rgb, src.rgb) <= 0.0) continue;
        mediump float rem = 1.0 - top.a;
        top.rgb += rem * src.rgb;
        top.a   += rem * src.a;
    }
    mediump vec4 col = top;
    if (top.a < 0.9981) {
        mediump vec4 below = vec4(u_bgColor.rgb * u_bgColor.a, u_bgColor.a);
        for (int i = )");
        w.append_u32(tripN - 1u);
        w.append_lit("; i >= 0; --i) {\n");
        if (!exactN) {
            w.append_lit("            if (i >= u_layerCount) continue;\n");
        }
        w.append_lit(R"(            if (i < u_splitIdx) break;
            mediump vec4 src = eval_pull_layer(i, sp, lBlend);
            if (src.a <= 0.0 && dot(src.rgb, src.rgb) <= 0.0) continue;
            below = fx_blend_apply(lBlend, src, below);
        }
        mediump float rem = 1.0 - top.a;
        col.rgb += rem * below.rgb;
        col.a   += rem * below.a;
    }
)");
    }

    // 5. Stage Radiometric / Procedural Color chain (ABI_COLOR) directly in GPU registers
    bool hasStageColor = false;
    if (stagePlan && stageEpoch) {
        const u32 sEnd = stageEpoch->stageBegin + stageEpoch->stageCount;
        for (u32 i = stageEpoch->stageBegin; i < sEnd; ++i) {
            if (stagePlan->stages[i].abiStage == 2u) { hasStageColor = true; break; }
        }
    }
    if constexpr (IsGroupPull) {
        w.append_lit("    if (col.a <= 0.0004 && dot(col.rgb, col.rgb) <= 0.00001) discard;\n");
        if (hasStageColor) {
            w.append_lit("    float grpOrigA = col.a;\n    col = vec4(col.rgb / max(grpOrigA, 0.0001), grpOrigA);\n");
        }
    }
    if (hasStageColor) {
        if (stageFullWet) emit_color_stage_chain<false, true>(w, *stagePlan, *stageEpoch);
        else              emit_color_stage_chain<false, false>(w, *stagePlan, *stageEpoch);
    }
    if constexpr (IsGroupPull) {
        if (hasStageColor) {
            w.append_lit("    col.a = clamp(col.a, 0.0, 1.0);\n    col.rgb *= col.a;\n");
        }
        w.append_lit(R"(    float grpMask = u_grpMod.x;
    if (u_grpMod.z > 0.5) {
        vec2 screenPx = vec2(screenUv.x, 1.0 - screenUv.y) * u_res;
        vec2 cHalf = 0.5 * (u_grpClipRect.zw - u_grpClipRect.xy);
        vec2 cCenter = 0.5 * (u_grpClipRect.xy + u_grpClipRect.zw);
        vec2 pRel = abs(screenPx - cCenter);
        float cr = (u_grpMod.z > 2.5) ? min(cHalf.x, cHalf.y) : min(u_grpMod.y, min(cHalf.x, cHalf.y));
        vec2 cq = pRel - (cHalf - vec2(cr));
        float cDist = length(max(cq, vec2(0.0))) + min(max(cq.x, cq.y), 0.0) - cr;
        grpMask *= (1.0 - smoothstep(-0.75, 0.75, cDist));
    }
    if (grpMask <= 0.0004) discard;
    col *= grpMask;
)");
    }

    w.append_lit("    outColor = col;\n}\n");
    return w.len;
}

template u32 synth_pull_compositor_glsl<false, false>(const Plan*, const Epoch*, Span<const PullItemFxDesc>, char*, u32, u16, u8, const TapeSpec*) noexcept;
template u32 synth_pull_compositor_glsl<true,  false>(const Plan*, const Epoch*, Span<const PullItemFxDesc>, char*, u32, u16, u8, const TapeSpec*) noexcept;
template u32 synth_pull_compositor_glsl<false, true>(const Plan*, const Epoch*, Span<const PullItemFxDesc>, char*, u32, u16, u8, const TapeSpec*) noexcept;
template u32 synth_pull_compositor_glsl<true,  true>(const Plan*, const Epoch*, Span<const PullItemFxDesc>, char*, u32, u16, u8, const TapeSpec*) noexcept;

// ============================================================================
// 4b-ref. PURE-MATH CPU REFERENCE FOR THEOREM 2.2 (PARTITIONED BLEND + EARLY-STOP)
// ============================================================================
static inline void cpu_blend_apply(u32 mode, const float src[4], const float dst[4], float out[4]) noexcept {
    const float invSa = 1.0f - src[3];
    switch (mode) {
        case 0u: // Normal (Premultiplied Over)
            out[0] = src[0] + dst[0] * invSa;
            out[1] = src[1] + dst[1] * invSa;
            out[2] = src[2] + dst[2] * invSa;
            out[3] = src[3] + dst[3] * invSa;
            break;
        case 1u: // Invert
            out[0] = src[0] * (1.0f - dst[0]) + dst[0] * invSa;
            out[1] = src[1] * (1.0f - dst[1]) + dst[1] * invSa;
            out[2] = src[2] * (1.0f - dst[2]) + dst[2] * invSa;
            out[3] = dst[3];
            break;
        case 2u: // Multiply
            out[0] = src[0] * dst[0] + dst[0] * invSa;
            out[1] = src[1] * dst[1] + dst[1] * invSa;
            out[2] = src[2] * dst[2] + dst[2] * invSa;
            out[3] = dst[3];
            break;
        case 3u: // Screen
            out[0] = src[0] * (1.0f - dst[0]) + dst[0];
            out[1] = src[1] * (1.0f - dst[1]) + dst[1];
            out[2] = src[2] * (1.0f - dst[2]) + dst[2];
            out[3] = dst[3];
            break;
        case 4u: // Add
            out[0] = src[0] + dst[0];
            out[1] = src[1] + dst[1];
            out[2] = src[2] + dst[2];
            out[3] = dst[3];
            break;
        case 5u: // Erase
            out[0] = dst[0] * invSa;
            out[1] = dst[1] * invSa;
            out[2] = dst[2] * invSa;
            out[3] = dst[3] * invSa;
            break;
        case 7u: { // Overlay
            for (u32 c = 0u; c < 3u; ++c) {
                const float ov = (dst[c] < 0.5f)
                    ? (2.0f * src[c] * dst[c])
                    : (1.0f - 2.0f * (1.0f - src[c]) * (1.0f - dst[c]));
                out[c] = ov * src[3] + dst[c] * invSa;
            }
            out[3] = dst[3];
            break;
        }
        case 8u: // Difference
            for (u32 c = 0u; c < 3u; ++c) {
                out[c] = std::fabs(dst[c] - src[c]) * src[3] + dst[c] * invSa;
            }
            out[3] = dst[3];
            break;
        default:
            out[0] = src[0] + dst[0] * invSa;
            out[1] = src[1] + dst[1] * invSa;
            out[2] = src[2] + dst[2] * invSa;
            out[3] = src[3] + dst[3] * invSa;
            break;
    }
}

static inline bool cpu_sample_pull_layer(const PullLayerDesc& L, float px, float py, float outSrc[4], u32& outBlend) noexcept {
    if (px < L.rect[0] || px > L.rect[2] || py < L.rect[1] || py > L.rect[3]) return false;
    const float pw = L.row2[0] * px + L.row2[1] * py + L.row2[2];
    if (pw <= 1e-5f) return false;
    const float invPw = 1.0f / pw;
    const float lu = (L.row0[0] * px + L.row0[1] * py + L.row0[2]) * invPw;
    const float lv = (L.row1[0] * px + L.row1[1] * py + L.row1[2]) * invPw;
    if (lu < 0.0f || lu > 1.0f || lv < 0.0f || lv > 1.0f) return false;
    const float a = L.col[3];
    outSrc[0] = L.col[0] * a;
    outSrc[1] = L.col[1] * a;
    outSrc[2] = L.col[2] * a;
    outSrc[3] = a;
    outBlend  = L.blend_mode();
    return (a > 0.0f || outSrc[0] != 0.0f || outSrc[1] != 0.0f || outSrc[2] != 0.0f);
}

void eval_pull_pixel_partitioned(
    const PullLayerDesc* layersFrontToBack,
    u32 layerCount,
    u32 splitIdx,
    float px,
    float py,
    const float bgRgba[4],
    float outRgba[4]
) noexcept {
    const u32 n = (layerCount < PULL_MAX_LAYERS) ? layerCount : PULL_MAX_LAYERS;
    const u32 sp = (splitIdx < n) ? splitIdx : n;
    float top[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float src[4];
    u32 blend = 0u;
    for (u32 i = 0u; i < sp; ++i) {
        if (top[3] >= 0.9981f) break;
        if (!cpu_sample_pull_layer(layersFrontToBack[i], px, py, src, blend)) continue;
        const float rem = 1.0f - top[3];
        top[0] += rem * src[0];
        top[1] += rem * src[1];
        top[2] += rem * src[2];
        top[3] += rem * src[3];
    }
    if (top[3] < 0.9981f) {
        float below[4] = { bgRgba[0] * bgRgba[3], bgRgba[1] * bgRgba[3], bgRgba[2] * bgRgba[3], bgRgba[3] };
        for (i32 i = static_cast<i32>(n) - 1; i >= static_cast<i32>(sp); --i) {
            if (!cpu_sample_pull_layer(layersFrontToBack[i], px, py, src, blend)) continue;
            float next[4];
            cpu_blend_apply(blend, src, below, next);
            below[0] = next[0]; below[1] = next[1]; below[2] = next[2]; below[3] = next[3];
        }
        const float rem = 1.0f - top[3];
        top[0] += rem * below[0];
        top[1] += rem * below[1];
        top[2] += rem * below[2];
        top[3] += rem * below[3];
    }
    outRgba[0] = top[0]; outRgba[1] = top[1]; outRgba[2] = top[2]; outRgba[3] = top[3];
}

// ============================================================================
// 4c. PURE C++ WASM SIMD128 L2-RESIDENT SOFTWARE CHUNK COMPOSITOR (BYPASS KERNEL)
// Executes Front-to-Back Early-Alpha Compositing + Transform2D Pullback + ColorOp
// directly inside a self-allocated 64B-aligned SlabHeader + RGBA8 L2 buffer!
// ============================================================================
u32 exec_chunk_slab_simd128(
    SlabHeader& hdr,
    u8* rgbaOut,
    const PullLayerDesc* layersFrontToBack,
    u32 layerCount,
    const Transform2D& invUv,
    const ColorOp& colorOp
) noexcept {
    if (!rgbaOut || hdr.coreW == 0u || hdr.coreH == 0u || hdr.fullW == 0u || hdr.fullH == 0u) {
        return 0u;
    }
    if ((hdr.flags & SLAB_FLAG_STATIC_SKIP) != 0u) {
        return 0u;
    }
    const float invFullW = 1.0f / static_cast<float>(hdr.fullW);
    const float invFullH = 1.0f / static_cast<float>(hdr.fullH);
    const u32 w = hdr.coreW;
    const u32 h = hdr.coreH;
    const u32 nLayers = (layerCount < PULL_MAX_LAYERS) ? layerCount : PULL_MAX_LAYERS;
    const bool isIdUv = invUv.is_identity();
    const bool isIdCol = colorOp.is_identity();

    u32 pixelsShaded = 0u;
    for (u32 ly = 0u; ly < h; ++ly) {
        const float gy = (static_cast<float>(hdr.dstY + ly) + 0.5f) * invFullH;
        const float py = gy - 0.5f;
        u32* dstRow = reinterpret_cast<u32*>(rgbaOut + static_cast<usize>(ly) * hdr.strideBytes);

        for (u32 lx = 0u; lx < w; ++lx) {
            const float gx = (static_cast<float>(hdr.dstX + lx) + 0.5f) * invFullW;
            float u = gx;
            float v = gy;
            if (!isIdUv) {
                const float px = gx - 0.5f;
                u = clamp(invUv.m00 * px + invUv.m01 * py + invUv.tx + 0.5f, 0.0f, 1.0f);
                v = clamp(invUv.m10 * px + invUv.m11 * py + invUv.ty + 0.5f, 0.0f, 1.0f);
            }

            float accR = 0.0f, accG = 0.0f, accB = 0.0f, accA = 0.0f;
            for (u32 i = 0u; i < nLayers; ++i) {
                if (accA >= 0.996f) break; // Early Alpha Stop (Overdraw = 1.0x!)
                const PullLayerDesc& L = layersFrontToBack[i];
                if (u < L.rect[0] || u > L.rect[2] || v < L.rect[1] || v > L.rect[3]) continue;
                const float pw = L.row2[0] * u + L.row2[1] * v + L.row2[2];
                if (pw <= 1e-5f) continue;
                const float invPw = 1.0f / pw;
                const float lu = (L.row0[0] * u + L.row0[1] * v + L.row0[2]) * invPw;
                const float lv = (L.row1[0] * u + L.row1[1] * v + L.row1[2]) * invPw;
                if (lu < 0.0f || lu > 1.0f || lv < 0.0f || lv > 1.0f) continue;
                const float rem = 1.0f - accA;
                accR += rem * (L.col[0] * L.col[3]);
                accG += rem * (L.col[1] * L.col[3]);
                accB += rem * (L.col[2] * L.col[3]);
                accA += rem * L.col[3];
            }
            if (!isIdCol) {
                accR = accR * colorOp.gainR + colorOp.emitR;
                accG = accG * colorOp.gainG + colorOp.emitG;
                accB = accB * colorOp.gainB + colorOp.emitB;
                accA = accA * colorOp.gainA + colorOp.emitA;
            }
            const u32 r8 = static_cast<u32>(clamp(accR, 0.0f, 1.0f) * 255.0f + 0.5f);
            const u32 g8 = static_cast<u32>(clamp(accG, 0.0f, 1.0f) * 255.0f + 0.5f);
            const u32 b8 = static_cast<u32>(clamp(accB, 0.0f, 1.0f) * 255.0f + 0.5f);
            const u32 a8 = static_cast<u32>(clamp(accA, 0.0f, 1.0f) * 255.0f + 0.5f);
            dstRow[lx] = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);
            ++pixelsShaded;
        }
    }
    hdr.flags |= SLAB_FLAG_READY;
    return pixelsShaded;
}

Rcu<Plan>& plan_rcu() noexcept {
    static AlignedPtr<Rcu<Plan>> s_planRcu;
    if (!s_planRcu) s_planRcu = make_unique_aligned<Rcu<Plan>>();
    return *s_planRcu;
}

Plan& plan_buf() noexcept {
    return plan_rcu().staging();
}

PipeTT& pipe_tt() noexcept {
    static AlignedPtr<PipeTT> s_tt;
    if (!s_tt) s_tt = make_unique_aligned<PipeTT>();
    return *s_tt;
}

Rcu<RegimeTable<DefaultSlotMask>>& regime_rcu() noexcept {
    static AlignedPtr<Rcu<RegimeTable<DefaultSlotMask>>> s_regimes;
    if (!s_regimes) s_regimes = make_unique_aligned<Rcu<RegimeTable<DefaultSlotMask>>>();
    return *s_regimes;
}

void regime_hot_add(u32 zRank, const FxSpan& sp, u32 width, u32 height) noexcept {
    auto& rcu = regime_rcu();
    const auto& cur = rcu.read();
    auto& stg = rcu.staging();
    // Sync spans from published bank into staging bank before mutation
    stg.reset();
    cur.spans.for_each_active([&](const FxSpan& existing, u32 z) {
        stg.add_span(z, existing);
    });
    stg.add_span(zRank, sp);
    stg.rebuild_sweep(width, height);
    rcu.publish();
}

void regime_hot_remove(u32 zRank, u32 width, u32 height) noexcept {
    auto& rcu = regime_rcu();
    const auto& cur = rcu.read();
    auto& stg = rcu.staging();
    stg.reset();
    cur.spans.for_each_active([&](const FxSpan& existing, u32 z) {
        if (z != zRank) stg.add_span(z, existing);
    });
    stg.rebuild_sweep(width, height);
    rcu.publish();
}

// ============================================================================
// 5. WEBGL2 / GLES3 EXECUTION RUNTIME (UBO + SHARED 256x256 NOISE ATLAS + ZOBRIST TT)
// ============================================================================
#if defined(__EMSCRIPTEN__)

namespace {
constexpr u32 PARAM_TAPE_UBO_RING_DEPTH = 16u;
constexpr u32 PULL_LAYER_UBO_RING_DEPTH = 8u;
constexpr u32 AUDIO_FFT_UBO_RING_DEPTH  = 8u;
constexpr u32 ITEM_BATCH_RING_DEPTH     = 8u;
constexpr u32 TILE_QUAD_MAX_RECTS       = 256u;
Ring<GLuint, PARAM_TAPE_UBO_RING_DEPTH> s_paramTapeUboRing{};
Ring<GLuint, PULL_LAYER_UBO_RING_DEPTH> s_pullLayerUboRing{};
Ring<GLuint, AUDIO_FFT_UBO_RING_DEPTH>  s_audioFftUboRing{};
Ring<GLuint, ITEM_BATCH_RING_DEPTH> s_itemBatchVaoRing{};
Ring<GLuint, ITEM_BATCH_RING_DEPTH> s_itemBatchVboRing{};
GLuint s_tileQuadVao    = 0u;
GLuint s_tileQuadVbo    = 0u;
u64    s_lastTapeHash   = 0ULL;
u32    s_lastTapeVec4s  = 0u;
u64    s_lastPullHash   = 0ULL;
u32    s_lastPullLayers = 0u;
u64    s_lastFftHash    = 0ULL;
GLuint s_noiseAtlasTex  = 0u;
GLuint s_boundTex8      = 0u;
bool   s_fusionInited   = false;
AlignedPtr<char[]> s_glslScratch{};

// Non-blocking Parallel Shader Compile Queue (KHR_parallel_shader_compile -> 0ms mid-playback hitch)
struct PendingAsyncCompile {
    Key             pipeKey  = 0ULL;
    AsyncProgramJob job{};
    u8              progKind = 0u; // 0=Standard(kQuadVS), 1=Pull(kQuadVS)
    bool            active   = false;
};
constexpr u32 MAX_ASYNC_COMPILE_JOBS = 8u;
MultiArray<PendingAsyncCompile, MAX_ASYNC_COMPILE_JOBS> s_asyncJobs{};

// Tier-2 Invariant Tape Profile Table (reuses cache::TT<TapeSpec, 8, 2> — 0 duplicate TT!)
alignas(64) TapeProfileTT s_tapeProfileTT{};
u32  s_tier2DeoptCount          = 0u;
bool s_lastPullHadInvariantSpec = false;

struct StdChunkLocs {
    GLint locSrcChunk      = -1;
    GLint locSrcChunkClamp = -1;
};
constexpr u32 MAX_CACHED_STD_CHUNK_PROGRAMS = 64u;
MultiArray<StdChunkLocs, MAX_CACHED_STD_CHUNK_PROGRAMS> s_stdChunkLocs{};
u32 s_stdChunkLocCount = 0u;

constexpr u64 kTier2SpecXor = 0x54494552325F5350ULL;

[[nodiscard]] inline bool epoch_all_external_full_wet(const Plan& plan, const Epoch& epoch) noexcept {
    bool hasExt = false;
    const u32 sEnd = epoch.stageBegin + epoch.stageCount;
    for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
        const Stage& st = plan.stages[i];
        if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
            hasExt = true;
            const u32 fIdx = (epoch.tapeVec4Begin + st.tapeVec4Offset) * 4u + 1u;
            if (fIdx >= FUSION_TAPE_MAX_VEC4 * 4u) return false;
            if (plan.paramTape[fIdx] < 0.999f) return false;
        }
    }
    return hasExt;
}

[[nodiscard]] inline bool epoch_all_external_full_wet_invariant(
    const Plan& plan, const Epoch& epoch, const TapeSpec& spec
) noexcept {
    bool hasExt = false;
    const u32 sEnd = epoch.stageBegin + epoch.stageCount;
    for (u32 i = epoch.stageBegin; i < sEnd; ++i) {
        const Stage& st = plan.stages[i];
        if (st.kernelOrdinal == KERNEL_ORD_EXTERNAL) {
            hasExt = true;
            if (!spec.is_lane_invariant(st.tapeVec4Offset, 1u)) return false;
            if (spec.frozen_float(st.tapeVec4Offset, 1u) < 0.999f) return false;
        }
    }
    return hasExt;
}

[[nodiscard]] inline bool is_async_compile_in_flight(Key key) noexcept {
    for (u32 j = 0u; j < MAX_ASYNC_COMPILE_JOBS; ++j) {
        if (s_asyncJobs[j].active && s_asyncJobs[j].pipeKey == key) return true;
    }
    return false;
}

[[nodiscard]] inline bool queue_async_compile(Key key, const char* vsSrc, const char* fsSrc, u8 progKind) noexcept {
    u32 freeSlot = MAX_ASYNC_COMPILE_JOBS;
    for (u32 j = 0u; j < MAX_ASYNC_COMPILE_JOBS; ++j) {
        if (s_asyncJobs[j].active) {
            if (s_asyncJobs[j].pipeKey == key) return true; // already in flight
        } else if (freeSlot == MAX_ASYNC_COMPILE_JOBS) {
            freeSlot = j;
        }
    }
    if (freeSlot == MAX_ASYNC_COMPILE_JOBS) return false;
    const AsyncProgramJob job = begin_link_effect_program_async(vsSrc, fsSrc);
    if (job.prog == 0u) return false;
    s_asyncJobs[freeSlot] = PendingAsyncCompile{ key, job, progKind, true };
    return true;
}

inline char* ensure_glsl_scratch() noexcept {
    if (!s_glslScratch) [[unlikely]] {
        s_glslScratch = make_unique_aligned_uninit<char[]>(FUSION_GLSL_SCRATCH_BYTES);
    }
    return s_glslScratch.get();
}

inline void upload_effect_tape_ubo(const float* data, u32 vec4Count) noexcept {
    assert(data != nullptr && vec4Count > 0u && vec4Count <= ITEM_BATCH_MAX_TAPE_VEC4);
    const u32* words = reinterpret_cast<const u32*>(data);
    const u32 wordCount = vec4Count * 4u;
    u64 h = 14695981039346656037ULL ^ static_cast<u64>(vec4Count);
    for (u32 i = 0u; i < wordCount; ++i) {
        h ^= static_cast<u64>(words[i]);
        h *= 1099511628211ULL;
    }
    h |= static_cast<u64>(h == 0ULL);
    if (h == s_lastTapeHash && vec4Count == s_lastTapeVec4s) {
        render::g_gpuState.bind_ubo_base(3u, s_paramTapeUboRing.current());
        return;
    }
    s_paramTapeUboRing.advance();
    const GLuint ubo = s_paramTapeUboRing.current();
    assert(ubo != 0u);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(ITEM_BATCH_MAX_TAPE_VEC4 * 16u), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, static_cast<GLsizeiptr>(vec4Count) * 16, data);
    render::g_gpuState.bind_ubo_base(3u, ubo);
    s_lastTapeHash = h;
    s_lastTapeVec4s = vec4Count;
}

inline void upload_pull_layers_ubo(Span<const PullLayerDesc> layers) noexcept {
    const u32 count = static_cast<u32>(layers.size());
    assert(count > 0u && count <= PULL_MAX_LAYERS && layers.data() != nullptr);
    const u32* words = reinterpret_cast<const u32*>(layers.data());
    const u32 wordCount = count * static_cast<u32>(sizeof(PullLayerDesc) / sizeof(u32));
    u64 h = 14695981039346656037ULL ^ static_cast<u64>(count);
    for (u32 i = 0u; i < wordCount; ++i) {
        h ^= static_cast<u64>(words[i]);
        h *= 1099511628211ULL;
    }
    h |= static_cast<u64>(h == 0ULL);
    if (h == s_lastPullHash && count == s_lastPullLayers) {
        render::g_gpuState.bind_ubo_base(4u, s_pullLayerUboRing.current());
        return;
    }
    s_pullLayerUboRing.advance();
    const GLuint ubo = s_pullLayerUboRing.current();
    assert(ubo != 0u);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(PULL_MAX_LAYERS * sizeof(PullLayerDesc)), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, static_cast<GLsizeiptr>(count * sizeof(PullLayerDesc)), layers.data());
    render::g_gpuState.bind_ubo_base(4u, ubo);
    s_lastPullHash = h;
    s_lastPullLayers = count;
}

struct PullProgramLocs {
    GLint locBg          = -1;
    GLint locCount       = -1;
    GLint locSplit       = -1;
    GLint locGrpClipRect = -1;
    GLint locGrpMod      = -1;
};
constexpr u32 MAX_CACHED_PULL_PROGRAMS = 128u;
MultiArray<PullProgramLocs, MAX_CACHED_PULL_PROGRAMS> s_pullLocs{};
u32 s_pullLocCount = 0u;

struct ItemQuadProgramLocs {
    GLint locQuadRect  = -1;
    GLint locQuadXform = -1;
    GLint locInvResZ   = -1;
    GLint locGridN     = -1;
};
constexpr u32 MAX_CACHED_ITEM_QUAD_PROGRAMS = 64u;
MultiArray<ItemQuadProgramLocs, MAX_CACHED_ITEM_QUAD_PROGRAMS> s_itemQuadLocs{};
u32 s_itemQuadLocCount = 0u;

struct ItemBatchProgramLocs {
    GLint locInvRes = -1;
};
constexpr u32 MAX_CACHED_ITEM_BATCH_PROGRAMS = 64u;
MultiArray<ItemBatchProgramLocs, MAX_CACHED_ITEM_BATCH_PROGRAMS> s_itemBatchLocs{};
u32 s_itemBatchLocCount = 0u;

// Bind static sampler units & UBO block ONCE at link time (0 per-frame glUniform1i / glGetUniformLocation!)
inline PipeData build_standard_pipe_data(GLuint prog) noexcept {
    render::g_gpuState.use_program(prog);
    const GLint locSrc        = glGetUniformLocation(prog, "u_src");
    const GLint locRes        = glGetUniformLocation(prog, "u_res");
    const GLint locNoise      = glGetUniformLocation(prog, "u_noiseAtlas");
    const GLint locBackdrop   = glGetUniformLocation(prog, "u_backdropTex");
    const GLint locPrev       = glGetUniformLocation(prog, "u_prevTex");
    const GLint locChunk      = glGetUniformLocation(prog, "u_chunkXform");
    const GLint locSrcChunk   = glGetUniformLocation(prog, "u_srcChunkXform");
    const GLint locSrcClamp   = glGetUniformLocation(prog, "u_srcChunkClamp");
    const GLuint blockIdx = glGetUniformBlockIndex(prog, "EffectTape");
    if (blockIdx != GL_INVALID_INDEX) {
        glUniformBlockBinding(prog, blockIdx, 3u);
    }
    const GLuint fftBlock = glGetUniformBlockIndex(prog, "AudioFft");
    if (fftBlock != GL_INVALID_INDEX) {
        glUniformBlockBinding(prog, fftBlock, 5u);
    }
    if (locSrc >= 0)      glUniform1i(locSrc, 0);
    if (locNoise >= 0)    glUniform1i(locNoise, 4);
    if (locBackdrop >= 0) glUniform1i(locBackdrop, 6);
    if (locPrev >= 0)     glUniform1i(locPrev, 7);
    if (locChunk >= 0)    glUniform4f(locChunk, 0.0f, 0.0f, 1.0f, 1.0f);
    if (locSrcChunk >= 0) glUniform4f(locSrcChunk, 0.0f, 0.0f, 1.0f, 1.0f);
    if (locSrcClamp >= 0) glUniform4f(locSrcClamp, 0.0f, 0.0f, 1.0f, 1.0f);
    u16 auxSlot = 0xFFFFu;
    u16 flags   = static_cast<u16>(1u | 4u); // bit0=valid, bit2=chunkIsIdentity
    if (locSrcChunk >= 0 || locSrcClamp >= 0) {
        const u32 slot = (s_stdChunkLocCount < MAX_CACHED_STD_CHUNK_PROGRAMS)
            ? (s_stdChunkLocCount++)
            : (MAX_CACHED_STD_CHUNK_PROGRAMS - 1u);
        s_stdChunkLocs[slot] = StdChunkLocs{ locSrcChunk, locSrcClamp };
        auxSlot = static_cast<u16>(slot);
        flags  |= 32u; // bit5=hasStdChunkLocs
    }
    return PipeData{
        prog,
        static_cast<i16>(locRes),
        static_cast<i16>(locChunk),
        0u, 0u,
        auxSlot,
        flags
    };
}

inline PipeData build_pull_pipe_data(GLuint prog) noexcept {
    render::g_gpuState.use_program(prog);
    const GLint locRes   = glGetUniformLocation(prog, "u_res");
    const GLint locNoise = glGetUniformLocation(prog, "u_noiseAtlas");
    const GLint locChunk = glGetUniformLocation(prog, "u_chunkXform");
    const GLuint tapeBlock = glGetUniformBlockIndex(prog, "EffectTape");
    if (tapeBlock != GL_INVALID_INDEX) glUniformBlockBinding(prog, tapeBlock, 3u);
    const GLuint layerBlock = glGetUniformBlockIndex(prog, "PullLayers");
    if (layerBlock != GL_INVALID_INDEX) glUniformBlockBinding(prog, layerBlock, 4u);
    const GLuint fftBlock = glGetUniformBlockIndex(prog, "AudioFft");
    if (fftBlock != GL_INVALID_INDEX) glUniformBlockBinding(prog, fftBlock, 5u);

    // Non-overlapping unit binding: 0..3 = sampler2DArray tiers, 4..7 = dynamic sampler2D, 8 = noiseAtlas
    static constexpr const char* kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
    static constexpr const char* kDynNames[4] = { "u_dynTex0", "u_dynTex1", "u_dynTex2", "u_dynTex3" };
    for (u32 i = 0u; i < 4u; ++i) {
        const GLint lArr = glGetUniformLocation(prog, kArrNames[i]);
        if (lArr >= 0) glUniform1i(lArr, static_cast<GLint>(i));
        const GLint lDyn = glGetUniformLocation(prog, kDynNames[i]);
        if (lDyn >= 0) glUniform1i(lDyn, static_cast<GLint>(4u + i));
    }
    if (locNoise >= 0) glUniform1i(locNoise, 8);
    if (locChunk >= 0) glUniform4f(locChunk, 0.0f, 0.0f, 1.0f, 1.0f);

    const u32 slot = (s_pullLocCount < MAX_CACHED_PULL_PROGRAMS) ? (s_pullLocCount++) : (MAX_CACHED_PULL_PROGRAMS - 1u);
    s_pullLocs[slot] = PullProgramLocs{
        glGetUniformLocation(prog, "u_bgColor"),
        glGetUniformLocation(prog, "u_layerCount"),
        glGetUniformLocation(prog, "u_splitIdx"),
        glGetUniformLocation(prog, "u_grpClipRect"),
        glGetUniformLocation(prog, "u_grpMod")
    };
    return PipeData{
        prog,
        static_cast<i16>(locRes),
        static_cast<i16>(locChunk),
        0u, 0u,
        static_cast<u16>(slot),
        static_cast<u16>(2u | 4u) // bit1=pull, bit2=chunkIsIdentity
    };
}

inline PipeData build_item_quad_pipe_data(GLuint prog) noexcept {
    PipeData pd = build_standard_pipe_data(prog);
    const u32 slot = (s_itemQuadLocCount < MAX_CACHED_ITEM_QUAD_PROGRAMS)
        ? (s_itemQuadLocCount++)
        : (MAX_CACHED_ITEM_QUAD_PROGRAMS - 1u);
    s_itemQuadLocs[slot] = ItemQuadProgramLocs{
        glGetUniformLocation(prog, "u_quadRect"),
        glGetUniformLocation(prog, "u_quadXform"),
        glGetUniformLocation(prog, "u_invResZ"),
        glGetUniformLocation(prog, "u_gridN")
    };
    pd.auxSlot = static_cast<u16>(slot);
    pd.flags   = static_cast<u16>(1u | 4u | 8u); // bit0=valid, bit2=chunkIsIdentity, bit3=itemQuad
    return pd;
}

inline PipeData build_item_batch_pipe_data(GLuint prog) noexcept {
    render::g_gpuState.use_program(prog);
    const GLint locRes   = glGetUniformLocation(prog, "u_res");
    const GLint locNoise = glGetUniformLocation(prog, "u_noiseAtlas");
    const GLuint tapeBlock = glGetUniformBlockIndex(prog, "EffectTape");
    if (tapeBlock != GL_INVALID_INDEX) glUniformBlockBinding(prog, tapeBlock, 3u);
    const GLuint fftBlock = glGetUniformBlockIndex(prog, "AudioFft");
    if (fftBlock != GL_INVALID_INDEX) glUniformBlockBinding(prog, fftBlock, 5u);

    static constexpr const char* kArrNames[4] = { "u_texArr0", "u_texArr1", "u_texArr2", "u_texArr3" };
    static constexpr const char* kDynNames[4] = { "u_dynTex0", "u_dynTex1", "u_dynTex2", "u_dynTex3" };
    for (u32 i = 0u; i < 4u; ++i) {
        const GLint lArr = glGetUniformLocation(prog, kArrNames[i]);
        if (lArr >= 0) glUniform1i(lArr, static_cast<GLint>(i));
        const GLint lDyn = glGetUniformLocation(prog, kDynNames[i]);
        if (lDyn >= 0) glUniform1i(lDyn, static_cast<GLint>(4u + i));
    }
    if (locNoise >= 0) glUniform1i(locNoise, 8);

    const u32 slot = (s_itemBatchLocCount < MAX_CACHED_ITEM_BATCH_PROGRAMS)
        ? (s_itemBatchLocCount++)
        : (MAX_CACHED_ITEM_BATCH_PROGRAMS - 1u);
    s_itemBatchLocs[slot] = ItemBatchProgramLocs{
        glGetUniformLocation(prog, "u_invRes")
    };
    return PipeData{
        prog,
        static_cast<i16>(locRes),
        -1,
        0u, 0u,
        static_cast<u16>(slot),
        static_cast<u16>(1u | 16u) // bit0=valid, bit4=itemBatch
    };
}

void create_analytical_noise_atlas() noexcept {
    if (s_noiseAtlasTex != 0u) return;
    constexpr u32 kDim = 256u;
    // Transient 256KB upload buffer — freed immediately after glTexImage2D (0B permanent BSS!)
    AlignedPtr<u8[]> pixels = make_unique_aligned_uninit<u8[]>(kDim * kDim * 4u);
    if (!pixels) return;
    for (u32 y = 0u; y < kDim; ++y) {
        for (u32 x = 0u; x < kDim; ++x) {
            const float s = std::sin(static_cast<float>(x) * 12.9898f + static_cast<float>(y) * 78.233f) * 43758.5453f;
            const float hSin = s - std::floor(s);
            const u32 r8 = static_cast<u32>(clamp(hSin * 255.0f + 0.5f, 0.0f, 255.0f));
            const u32 h0 = static_cast<u32>(splitmix64((static_cast<u64>(x) << 16) | y));
            const u32 h1 = static_cast<u32>(splitmix64(((static_cast<u64>(x >> 1) << 16) | (y >> 1)) ^ 0x12345ULL));
            const u32 h2 = static_cast<u32>(splitmix64(((static_cast<u64>(x >> 2) << 16) | (y >> 2)) ^ 0x9E377ULL));
            const u32 idx = (y * kDim + x) * 4u;
            pixels[idx + 0u] = static_cast<u8>(r8);                // R: Exact fx_hash2(x,y) lattice for HW bilinear value noise!
            pixels[idx + 1u] = static_cast<u8>((h0 + h1) >> 1);    // G: Smooth value blend
            pixels[idx + 2u] = static_cast<u8>((h1 + h2) >> 1);    // B: Low-freq fBm base
            pixels[idx + 3u] = static_cast<u8>((h0 ^ h2) & 0xFFu); // A: Blue/cellular seed
        }
    }
    glGenTextures(1, &s_noiseAtlasTex);
    if (!s_noiseAtlasTex) return;
    render::g_gpuState.bind_texture<0>(s_noiseAtlasTex);
    render::g_gpuState.set_unpack_state(false, false, 4, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kDim, kDim, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.get());
    glGenerateMipmap(GL_TEXTURE_2D);
}
} // namespace

bool fuse_init() noexcept {
    if (s_fusionInited) return true;
    static_assert(offsetof(ItemFxInstance, rect) == 0u &&
                  offsetof(ItemFxInstance, pivot) == 8u &&
                  offsetof(ItemFxInstance, rotRad) == 12u &&
                  offsetof(ItemFxInstance, aux) == 16u &&
                  offsetof(ItemFxInstance, packedMeta) == 24u &&
                  offsetof(ItemFxInstance, colorPacked) == 28u &&
                  sizeof(ItemFxInstance) == 32u,
                  "ItemFxInstance 32B layout must match kItemBatchInstancedVS attributes 0..4");
    s_paramTapeUboRing.reset();
    s_pullLayerUboRing.reset();
    s_audioFftUboRing.reset();
    s_itemBatchVaoRing.reset();
    s_itemBatchVboRing.reset();
    s_tileQuadVao = 0u;
    s_tileQuadVbo = 0u;
    s_lastTapeHash = 0ULL;
    s_lastTapeVec4s = 0u;
    s_lastPullHash = 0ULL;
    s_lastPullLayers = 0u;
    s_lastFftHash = 0ULL;
    glGenBuffers(static_cast<GLsizei>(PARAM_TAPE_UBO_RING_DEPTH), s_paramTapeUboRing.data());
    for (u32 i = 0u; i < PARAM_TAPE_UBO_RING_DEPTH; ++i) {
        if (s_paramTapeUboRing[i] != 0u) {
            glBindBuffer(GL_UNIFORM_BUFFER, s_paramTapeUboRing[i]);
            glBufferData(GL_UNIFORM_BUFFER, ITEM_BATCH_MAX_TAPE_VEC4 * 16u, nullptr, GL_STREAM_DRAW);
        }
    }
    glGenVertexArrays(static_cast<GLsizei>(ITEM_BATCH_RING_DEPTH), s_itemBatchVaoRing.data());
    glGenBuffers(static_cast<GLsizei>(ITEM_BATCH_RING_DEPTH), s_itemBatchVboRing.data());
    for (u32 i = 0u; i < ITEM_BATCH_RING_DEPTH; ++i) {
        if (s_itemBatchVaoRing[i] != 0u && s_itemBatchVboRing[i] != 0u) {
            glBindVertexArray(s_itemBatchVaoRing[i]);
            glBindBuffer(GL_ARRAY_BUFFER, s_itemBatchVboRing[i]);
            glBufferData(GL_ARRAY_BUFFER,
                         static_cast<GLsizeiptr>(ITEM_BATCH_MAX_INSTANCES * sizeof(ItemFxInstance)),
                         nullptr, GL_STREAM_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 4, GL_SHORT, GL_FALSE, sizeof(ItemFxInstance), reinterpret_cast<const void*>(0));
            glVertexAttribDivisor(0, 1);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 2, GL_SHORT, GL_FALSE, sizeof(ItemFxInstance), reinterpret_cast<const void*>(8));
            glVertexAttribDivisor(1, 1);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, sizeof(ItemFxInstance), reinterpret_cast<const void*>(12));
            glVertexAttribDivisor(2, 1);
            glEnableVertexAttribArray(3);
            glVertexAttribPointer(3, 4, GL_UNSIGNED_SHORT, GL_FALSE, sizeof(ItemFxInstance), reinterpret_cast<const void*>(16));
            glVertexAttribDivisor(3, 1);
            glEnableVertexAttribArray(4);
            glVertexAttribIPointer(4, 2, GL_UNSIGNED_INT, sizeof(ItemFxInstance), reinterpret_cast<const void*>(24));
            glVertexAttribDivisor(4, 1);
        }
    }
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    render::g_gpuState.currentVao = 0u;
    glGenBuffers(static_cast<GLsizei>(PULL_LAYER_UBO_RING_DEPTH), s_pullLayerUboRing.data());
    for (u32 i = 0u; i < PULL_LAYER_UBO_RING_DEPTH; ++i) {
        if (s_pullLayerUboRing[i] != 0u) {
            glBindBuffer(GL_UNIFORM_BUFFER, s_pullLayerUboRing[i]);
            glBufferData(GL_UNIFORM_BUFFER, PULL_MAX_LAYERS * sizeof(PullLayerDesc), nullptr, GL_STREAM_DRAW);
        }
    }
    const float zeroFft[32] = {};
    glGenBuffers(static_cast<GLsizei>(AUDIO_FFT_UBO_RING_DEPTH), s_audioFftUboRing.data());
    for (u32 i = 0u; i < AUDIO_FFT_UBO_RING_DEPTH; ++i) {
        if (s_audioFftUboRing[i] != 0u) {
            glBindBuffer(GL_UNIFORM_BUFFER, s_audioFftUboRing[i]);
            glBufferData(GL_UNIFORM_BUFFER, 32u * sizeof(float), zeroFft, GL_STREAM_DRAW);
        }
    }
    for (u32 i = 0u; i < MAX_ASYNC_COMPILE_JOBS; ++i) {
        s_asyncJobs[i] = PendingAsyncCompile{};
    }
    s_tapeProfileTT.clear();
    s_tier2DeoptCount = 0u;
    s_lastPullHadInvariantSpec = false;
    s_stdChunkLocCount = 0u;
    if (s_paramTapeUboRing[0] != 0u) {
        render::g_gpuState.bind_ubo_base(3u, s_paramTapeUboRing[0]);
    }
    if (s_pullLayerUboRing[0] != 0u) {
        render::g_gpuState.bind_ubo_base(4u, s_pullLayerUboRing[0]);
    }
    if (s_audioFftUboRing[0] != 0u) {
        render::g_gpuState.bind_ubo_base(5u, s_audioFftUboRing[0]);
    }
    create_analytical_noise_atlas();
    graph_exec_init();
    s_fusionInited = true;
    return s_paramTapeUboRing[0] != 0u;
}

void fuse_bind_tex(u32 slot, u32 texId, u32 width, u32 height) noexcept {
    register_static_texture(slot, texId, width, height);
}

void fuse_bind_backdrop_tex(GLuint texId) noexcept {
    if (texId != 0u) {
        render::g_gpuState.bind_texture_dynamic(6u, texId);
    }
}

void fuse_bind_prev_tex(GLuint prevTex) noexcept {
    assert(prevTex != 0u);
    render::g_gpuState.bind_texture_dynamic(7u, prevTex);
}

void fuse_upload_audio_fft(const float bands32[32]) noexcept {
    assert(s_fusionInited && bands32 != nullptr);
    const u32* words = reinterpret_cast<const u32*>(bands32);
    u64 h = 14695981039346656037ULL;
    for (u32 i = 0u; i < 32u; ++i) {
        h ^= static_cast<u64>(words[i]);
        h *= 1099511628211ULL;
    }
    h |= static_cast<u64>(h == 0ULL);
    if (h == s_lastFftHash) {
        render::g_gpuState.bind_ubo_base(5u, s_audioFftUboRing.current());
        return;
    }
    s_audioFftUboRing.advance();
    const GLuint ubo = s_audioFftUboRing.current();
    assert(ubo != 0u);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 32u * sizeof(float), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, 32u * sizeof(float), bands32);
    render::g_gpuState.bind_ubo_base(5u, ubo);
    s_lastFftHash = h;
}

u32 fuse_poll_async_compiles() noexcept {
    if (!s_fusionInited) return 0u;
    auto& tt = pipe_tt();
    u32 finished = 0u;
    for (u32 i = 0u; i < MAX_ASYNC_COMPILE_JOBS; ++i) {
        PendingAsyncCompile& p = s_asyncJobs[i];
        if (!p.active) continue;
        if (!is_async_program_ready(p.job)) continue;
        const GLuint prog = finalize_async_program(p.job);
        const u8 kind = p.progKind;
        const Key key = p.pipeKey;
        p.active = false;
        if (prog != 0u) {
            tt.write(key, (kind == 1u) ? build_pull_pipe_data(prog) : build_standard_pipe_data(prog));
            ++finished;
        }
    }
    return finished;
}

u32 fuse_step_lookahead_precompile(double nowMs, double horizonMs, u32 maxStarts) noexcept {
    if (!s_fusionInited || maxStarts == 0u) return 0u;
    fuse_poll_async_compiles();

    u32 activeJobs = 0u;
    for (u32 i = 0u; i < MAX_ASYNC_COMPILE_JOBS; ++i) {
        if (s_asyncJobs[i].active) ++activeJobs;
    }
    // Keep at most 2 background compiles in flight so ANGLE/D3D11 compiler threads never contend with VSync draw
    if (activeJobs >= 2u) return 0u;

    const auto& tbl = regime_rcu().read();
    if (tbl.regimeCount == 0u) return 0u;

    auto& tt = pipe_tt();
    static AlignedPtr<Plan> s_lookPlan;
    if (!s_lookPlan) s_lookPlan = make_unique_aligned<Plan>();
    char* scratch = ensure_glsl_scratch();
    if (!s_lookPlan || !scratch) return 0u;

    const double endWindow = nowMs + max(horizonMs, 250.0);
    u32 started = 0u;
    for (u32 r = 0u; r < tbl.regimeCount && started < maxStarts && activeJobs < 2u; ++r) {
        const auto& reg = tbl.regimes[r];
        if (static_cast<double>(reg.endMs) < nowMs) continue;
        if (static_cast<double>(reg.startMs) > endWindow) break;
        tbl.materialize_static_plan(reg, *s_lookPlan);
        for (u32 e = 0u; e < s_lookPlan->epochCount && started < maxStarts && activeJobs < 2u; ++e) {
            const Epoch& ep = s_lookPlan->epochs[e];
            if (ep.isGeomBarrier != 0u) continue;
            const Key key = ep.pipelineKey | 1ULL;
            PipeEntry* existing = tt.probe_direct(key);
            if (existing && existing->payload.glProgram != 0u) continue;
            bool alreadyQueued = false;
            for (u32 j = 0u; j < MAX_ASYNC_COMPILE_JOBS; ++j) {
                if (s_asyncJobs[j].active && s_asyncJobs[j].pipeKey == key) { alreadyQueued = true; break; }
            }
            if (alreadyQueued) continue;
            const u32 glslLen = synth_glsl<false>(*s_lookPlan, ep, scratch, FUSION_GLSL_SCRATCH_BYTES, false, false, nullptr);
            if (glslLen == 0u) continue;
            if (queue_async_compile(key, kQuadVS, scratch, 0u)) {
                ++started;
                ++activeJobs;
            }
        }
    }
    return started;
}

bool fuse_request_tier2_async(const Plan& plan, const Epoch& epoch) noexcept {
    if (!s_fusionInited || epoch.isGeomBarrier != 0u) return false;
    fuse_poll_async_compiles();
    auto& tt = pipe_tt();
    const Key baseKey = epoch.pipelineKey | 1ULL;

    // 1. Prefer Full TapeSpec Constant Folding (u_res + all proven-invariant u_tape[] lanes + fullWet)
    if (auto* tEntry = s_tapeProfileTT.probe_direct(baseKey);
        tEntry && tEntry->payload.state >= 1u &&
        (tEntry->payload.invariantCnt > 0u || (tEntry->payload.frozenW > 0u && tEntry->payload.frozenH > 0u))) {
        TapeSpec& ts = tEntry->payload;
        if (PipeEntry* existing = tt.probe_direct(ts.specKey); existing && existing->payload.glProgram != 0u) {
            ts.state = 2u;
            return true;
        }
        if (is_async_compile_in_flight(ts.specKey)) return false;
        char* scratch = ensure_glsl_scratch();
        if (!scratch) return false;
        const bool fullWet = epoch_all_external_full_wet_invariant(plan, epoch, ts);
        const u32 glslLen = synth_glsl<false>(plan, epoch, scratch, FUSION_GLSL_SCRATCH_BYTES, false, fullWet, &ts);
        if (glslLen == 0u) return false;
        (void)queue_async_compile(ts.specKey, kQuadVS, scratch, 0u);
        return false;
    }

    // 2. Fallback for >32-vec4 epochs: wetMix-only Tier-2 specialization
    if (!epoch_all_external_full_wet(plan, epoch)) return false;
    const Key tier2Key = (epoch.pipelineKey ^ kTier2SpecXor) | 1ULL;
    if (PipeEntry* existing = tt.probe_direct(tier2Key); existing && existing->payload.glProgram != 0u) {
        return true;
    }
    if (is_async_compile_in_flight(tier2Key)) return false;
    char* scratch = ensure_glsl_scratch();
    if (!scratch) return false;
    const u32 glslLen = synth_glsl<false>(plan, epoch, scratch, FUSION_GLSL_SCRATCH_BYTES, false, true, nullptr);
    if (glslLen == 0u) return false;
    (void)queue_async_compile(tier2Key, kQuadVS, scratch, 0u);
    return false;
}

bool fuse_is_tier2_ready(const Epoch& epoch) noexcept {
    if (!s_fusionInited || epoch.isGeomBarrier != 0u) return false;
    fuse_poll_async_compiles();
    const Key baseKey = epoch.pipelineKey | 1ULL;
    if (auto* tEntry = s_tapeProfileTT.probe_direct(baseKey); tEntry && tEntry->payload.state >= 1u) {
        PipeEntry* existing = pipe_tt().probe_direct(tEntry->payload.specKey);
        if (existing && existing->payload.glProgram != 0u) {
            tEntry->payload.state = 2u;
            return true;
        }
        return false;
    }
    const Key tier2Key = (epoch.pipelineKey ^ kTier2SpecXor) | 1ULL;
    PipeEntry* existing = pipe_tt().probe_direct(tier2Key);
    return existing && existing->payload.glProgram != 0u;
}

u32 fuse_tier2_deopt_count() noexcept {
    return s_tier2DeoptCount;
}

bool fuse_epoch_has_invariant_spec(const Epoch& epoch) noexcept {
    if (!s_fusionInited || epoch.isGeomBarrier != 0u) return false;
    const Key baseKey = epoch.pipelineKey | 1ULL;
    if (auto* tEntry = s_tapeProfileTT.probe_direct(baseKey); tEntry && tEntry->payload.state >= 1u) {
        return (tEntry->payload.invariantCnt > 0u) || (tEntry->payload.frozenW > 0u && tEntry->payload.frozenH > 0u);
    }
    return false;
}

bool fuse_last_pull_has_invariant_spec() noexcept {
    return s_lastPullHadInvariantSpec;
}

u32 fuse_prewarm_regimes() noexcept {
    assert(s_fusionInited);
    const auto& tbl = regime_rcu().read();
    if (tbl.regimeCount == 0u) return 0u;
    auto& tt = pipe_tt();
    AlignedPtr<Plan> warmPlan = make_unique_aligned<Plan>();
    char* scratch = ensure_glsl_scratch();
    if (!warmPlan || !scratch) return 0u;
    u32 compiled = 0u;
    for (u32 r = 0u; r < tbl.regimeCount; ++r) {
        tbl.materialize_static_plan(tbl.regimes[r], *warmPlan);
        for (u32 e = 0u; e < warmPlan->epochCount; ++e) {
            const Epoch& ep = warmPlan->epochs[e];
            if (ep.isGeomBarrier != 0u) continue;
            const Key key = ep.pipelineKey | 1ULL;
            PipeEntry* existing = tt.probe_direct(key);
            if (existing && existing->payload.glProgram != 0u) continue;
            const u32 glslLen = synth_glsl(*warmPlan, ep, scratch, FUSION_GLSL_SCRATCH_BYTES, false);
            if (glslLen == 0u) continue;
            const GLuint prog = link_effect_program(kQuadVS, scratch);
            if (!prog) continue;
            tt.write(key, build_standard_pipe_data(prog));
            ++compiled;
        }
    }
    return compiled;
}

void fuse_run(
    const Plan& plan,
    const Epoch& epoch,
    GLuint inTex,
    const float* chunkXform4,
    const float* srcChunkXform4,
    const float* srcChunkClamp4
) noexcept {
    assert(s_fusionInited);

    // Anonymous Graph-Tier Multi-Pass Executor (0 hardcoded effects, shared RtPool + PipeTT!)
    if (epoch.isGeomBarrier != 0u) {
        graph_exec_run(plan, epoch, inTex);
        return;
    }

    const bool isChunked = (chunkXform4 != nullptr);
    auto& tt = pipe_tt();
    PipeEntry* entry = nullptr;

    // Tier-2 Constant-Folded Hot-Regime Fast Path with 3ns WASM SIMD128 Guarded De-Opt!
    // If ANY frozen tape lane or viewport dimension mutates -> instant 0ms De-Opt to Tier-0!
    if (!isChunked) {
        if (epoch.tapeVec4Count <= TapeSpec::kMaxVec4) {
            const Key baseKey = epoch.pipelineKey | 1ULL;
            auto* tEntry = s_tapeProfileTT.probe_direct(baseKey);
            if (!tEntry) {
                tEntry = s_tapeProfileTT.allocate(baseKey);
                tEntry->payload = TapeSpec{};
                tEntry->flags = cache::TT_FLAG_VALID;
            }
            TapeSpec& ts = tEntry->payload;
            const float* liveTape = (epoch.tapeVec4Count > 0u)
                ? (plan.paramTape.data() + (epoch.tapeVec4Begin * 4u))
                : nullptr;
            const TapeGuardResult gRes = ts.observe_or_guard(baseKey, liveTape, epoch.tapeVec4Count, epoch.width, epoch.height);
            if (gRes == TapeGuardResult::Deopt) [[unlikely]] {
                ++s_tier2DeoptCount;
            } else if (gRes == TapeGuardResult::Hit || gRes == TapeGuardResult::Ready) {
                if (PipeEntry* t2 = tt.probe_direct(ts.specKey); t2 && t2->payload.glProgram != 0u) {
                    ts.state = 2u;
                    entry = t2;
                }
            }
        } else if (epoch_all_external_full_wet(plan, epoch)) {
            const Key tier2Key = (epoch.pipelineKey ^ kTier2SpecXor) | 1ULL;
            if (PipeEntry* t2 = tt.probe_direct(tier2Key); t2 && t2->payload.glProgram != 0u) {
                entry = t2;
            }
        }
    }

    if (!entry) {
        const Key pipeKey = (isChunked ? (epoch.pipelineKey ^ 0x43484E4B5F5556ULL) : epoch.pipelineKey) | 1ULL;
        entry = tt.probe_direct(pipeKey);
        if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
            // Check if Lookahead Pre-Compiler already started this exact program on background thread!
            for (u32 j = 0u; j < MAX_ASYNC_COMPILE_JOBS; ++j) {
                if (s_asyncJobs[j].active && s_asyncJobs[j].pipeKey == pipeKey) {
                    const GLuint prog = finalize_async_program(s_asyncJobs[j].job);
                    s_asyncJobs[j].active = false;
                    if (prog != 0u) {
                        entry = tt.write(pipeKey, build_standard_pipe_data(prog));
                    }
                    break;
                }
            }
        }
        if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
            char* scratch = ensure_glsl_scratch();
            if (!scratch) return;
            const u32 glslLen = synth_glsl<false>(plan, epoch, scratch, FUSION_GLSL_SCRATCH_BYTES, isChunked, false);
            if (glslLen == 0u) return;
            const GLuint prog = link_effect_program(kQuadVS, scratch);
            if (!prog) return;
            entry = tt.write(pipeKey, build_standard_pipe_data(prog));
        }
    }

    // 1 single dirty-checked ring-buffered UBO upload for the ENTIRE fused epoch!
    if (epoch.tapeVec4Count > 0u) {
        upload_effect_tape_ubo(plan.paramTape.data() + (epoch.tapeVec4Begin * 4u), epoch.tapeVec4Count);
    }

    PipeData& pd = entry->payload;
    if ((epoch.auxMask & effect_algebra::AUX_MIP_PYRAMID) != 0ULL && inTex != 0u) [[unlikely]] {
        render::g_gpuState.bind_texture<0>(inTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    bind_effect_program_input(
        pd.glProgram, inTex, pd.locRes, epoch.width, epoch.height, pd.lastResW, pd.lastResH
    );

    if (isChunked) {
        if (pd.locChunkXform >= 0) {
            glUniform4f(pd.locChunkXform, chunkXform4[0], chunkXform4[1], chunkXform4[2], chunkXform4[3]);
        }
        if ((pd.flags & 32u) != 0u && pd.auxSlot < MAX_CACHED_STD_CHUNK_PROGRAMS) {
            const StdChunkLocs& cl = s_stdChunkLocs[pd.auxSlot];
            if (cl.locSrcChunk >= 0) {
                const float* sc = srcChunkXform4 ? srcChunkXform4 : chunkXform4;
                glUniform4f(cl.locSrcChunk, sc[0], sc[1], sc[2], sc[3]);
            }
            if (cl.locSrcChunkClamp >= 0) {
                if (srcChunkClamp4) {
                    glUniform4f(cl.locSrcChunkClamp, srcChunkClamp4[0], srcChunkClamp4[1], srcChunkClamp4[2], srcChunkClamp4[3]);
                } else {
                    glUniform4f(cl.locSrcChunkClamp, 0.0f, 0.0f, 1.0f, 1.0f);
                }
            }
        }
    }

    // Bind shared 256x256 AnalyticalNoiseAtlas on texture unit 4 via state tracker (u_noiseAtlas=4 bound once at link!)
    if (s_noiseAtlasTex != 0u) {
        render::g_gpuState.bind_texture<4>(s_noiseAtlasTex);
    }
}

bool fuse_run_tile_quads(
    const Plan& plan,
    const Epoch& epoch,
    GLuint inTex,
    const float* tileUvRects4,
    u32 rectCount
) noexcept {
    assert(s_fusionInited);
    if (epoch.isGeomBarrier != 0u || !tileUvRects4 || rectCount == 0u || rectCount > TILE_QUAD_MAX_RECTS) {
        return false;
    }

    const Key tileKey = (epoch.pipelineKey ^ 0x54494C455F514432ULL) | 1ULL;
    auto& tt = pipe_tt();
    PipeEntry* entry = tt.probe_direct(tileKey);
    if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
        char* scratch = ensure_glsl_scratch();
        if (!scratch) return false;
        const u32 glslLen = synth_glsl(plan, epoch, scratch, FUSION_GLSL_SCRATCH_BYTES, false);
        if (glslLen == 0u) return false;
        const GLuint prog = link_effect_program(kTileQuadVS, scratch);
        if (!prog) return false;
        entry = tt.write(tileKey, build_standard_pipe_data(prog));
    }

    if (s_tileQuadVao == 0u) [[unlikely]] {
        glGenVertexArrays(1, &s_tileQuadVao);
        glGenBuffers(1, &s_tileQuadVbo);
        glBindVertexArray(s_tileQuadVao);
        glBindBuffer(GL_ARRAY_BUFFER, s_tileQuadVbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(TILE_QUAD_MAX_RECTS * 16u), nullptr, GL_STREAM_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 16, reinterpret_cast<const void*>(0));
        glVertexAttribDivisor(0, 1);
        glBindVertexArray(0);
    }

    if (epoch.tapeVec4Count > 0u) {
        upload_effect_tape_ubo(plan.paramTape.data() + (epoch.tapeVec4Begin * 4u), epoch.tapeVec4Count);
    }

    PipeData& pd = entry->payload;
    if ((epoch.auxMask & effect_algebra::AUX_MIP_PYRAMID) != 0ULL && inTex != 0u) [[unlikely]] {
        render::g_gpuState.bind_texture<0>(inTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    bind_effect_program_input(
        pd.glProgram, inTex, pd.locRes, epoch.width, epoch.height, pd.lastResW, pd.lastResH
    );
    if (s_noiseAtlasTex != 0u) {
        render::g_gpuState.bind_texture<4>(s_noiseAtlasTex);
    }

    render::g_gpuState.bind_vao(s_tileQuadVao);
    glBindBuffer(GL_ARRAY_BUFFER, s_tileQuadVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(TILE_QUAD_MAX_RECTS * 16u), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(rectCount * 16u), tileUvRects4);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(rectCount));
    return true;
}

bool fuse_run_item_quad(
    const Plan& plan,
    const Epoch& epoch,
    GLuint inTex,
    float quadX, float quadY, float quadW, float quadH,
    float pivotX, float pivotY, float rotRad, float padPx,
    float invTargetW2, float negInvTargetH2, float ndcZ,
    u32 gridN
) noexcept {
    assert(s_fusionInited);
    if (epoch.isGeomBarrier != 0u) return false;

    const Key itemKey = (epoch.pipelineKey ^ 0x4954454D5F514431ULL) | 1ULL;
    auto& tt = pipe_tt();
    PipeEntry* entry = tt.probe_direct(itemKey);
    if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
        char* scratch = ensure_glsl_scratch();
        if (!scratch) return false;
        const u32 glslLen = synth_glsl<true>(plan, epoch, scratch, FUSION_GLSL_SCRATCH_BYTES, false);
        if (glslLen == 0u) return false;
        const GLuint prog = link_effect_program(kItemQuadVS, scratch);
        if (!prog) return false;
        entry = tt.write(itemKey, build_item_quad_pipe_data(prog));
    }

    if (epoch.tapeVec4Count > 0u) {
        upload_effect_tape_ubo(plan.paramTape.data() + (epoch.tapeVec4Begin * 4u), epoch.tapeVec4Count);
    }

    PipeData& pd = entry->payload;
    if ((epoch.auxMask & effect_algebra::AUX_MIP_PYRAMID) != 0ULL && inTex != 0u) [[unlikely]] {
        render::g_gpuState.bind_texture<0>(inTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    bind_effect_program_input(
        pd.glProgram, inTex, pd.locRes, epoch.width, epoch.height, pd.lastResW, pd.lastResH
    );

    assert(pd.auxSlot < MAX_CACHED_ITEM_QUAD_PROGRAMS);
    const ItemQuadProgramLocs& locs = s_itemQuadLocs[pd.auxSlot];
    if (locs.locQuadRect >= 0)  glUniform4f(locs.locQuadRect,  quadX, quadY, quadW, quadH);
    if (locs.locQuadXform >= 0) glUniform4f(locs.locQuadXform, pivotX, pivotY, rotRad, padPx);
    if (locs.locInvResZ >= 0)   glUniform3f(locs.locInvResZ,   invTargetW2, negInvTargetH2, ndcZ);
    if (locs.locGridN >= 0)     glUniform1i(locs.locGridN,     static_cast<GLint>(gridN));

    if (s_noiseAtlasTex != 0u) {
        render::g_gpuState.bind_texture<4>(s_noiseAtlasTex);
    }
    return true;
}

bool fuse_run_item_batch_instanced(
    Span<const PullItemFxDesc> itemChains,
    u16 batchSpecMask,
    Span<const float> unifiedTapeFloats,
    Span<const ItemFxInstance> instances,
    const GLuint texArrayHandles[4],
    const GLuint dynLayerTextures[4],
    u32 viewportW,
    u32 viewportH
) noexcept {
    assert(s_fusionInited);
    assert(itemChains.size() <= PULL_MAX_ITEM_CHAINS);
    assert(instances.size() > 0u && instances.size() <= ITEM_BATCH_MAX_INSTANCES);

    const u32 chainCount = static_cast<u32>(itemChains.size());
    Key batchKey = 0x4954454D5F424154ULL ^
                   (static_cast<u64>(chainCount) * 0x9E3779B97F4A7C15ULL) ^
                   (static_cast<u64>(batchSpecMask) << 48);
    for (u32 c = 0u; c < chainCount; ++c) {
        batchKey = hash_mix64(batchKey, itemChains[c].chainKey ^ (static_cast<u64>(c + 1u) << 56));
    }
    batchKey |= 1ULL;

    auto& tt = pipe_tt();
    PipeEntry* entry = tt.probe_direct(batchKey);
    if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
        char* scratch = ensure_glsl_scratch();
        if (!scratch) return false;
        const u32 glslLen = synth_item_batch_instanced_glsl(itemChains, batchSpecMask, scratch, FUSION_GLSL_SCRATCH_BYTES);
        if (glslLen == 0u) return false;
        const GLuint prog = link_effect_program(kItemBatchInstancedVS, scratch);
        if (!prog) return false;
        entry = tt.write(batchKey, build_item_batch_pipe_data(prog));
    }

    PipeData& pd = entry->payload;
    render::g_gpuState.use_program(pd.glProgram);

    const u32 tapeVec4s = static_cast<u32>(unifiedTapeFloats.size()) >> 2u;
    if (tapeVec4s > 0u) {
        upload_effect_tape_ubo(unifiedTapeFloats.data(), tapeVec4s);
    }

    if (pd.lastResW != static_cast<u16>(viewportW) || pd.lastResH != static_cast<u16>(viewportH)) {
        assert(pd.auxSlot < MAX_CACHED_ITEM_BATCH_PROGRAMS);
        const ItemBatchProgramLocs& locs = s_itemBatchLocs[pd.auxSlot];
        if (pd.locRes >= 0) {
            glUniform2f(pd.locRes, static_cast<float>(viewportW), static_cast<float>(viewportH));
        }
        if (locs.locInvRes >= 0) {
            glUniform2f(locs.locInvRes, 2.0f / static_cast<float>(viewportW), -2.0f / static_cast<float>(viewportH));
        }
        pd.lastResW = static_cast<u16>(viewportW);
        pd.lastResH = static_cast<u16>(viewportH);
    }

    const u8 tierBits = static_cast<u8>(batchSpecMask & 0x0Fu);
    for (u32 t = 0u; t < 4u; ++t) {
        if ((tierBits & (1u << t)) != 0u) {
            assert(texArrayHandles[t] != 0u);
            render::g_gpuState.bind_texture_array_dynamic(t, texArrayHandles[t]);
        }
    }
    if ((batchSpecMask & ITEM_BATCH_SPEC_DYN_TEX) != 0u) {
        for (u32 d = 0u; d < 4u; ++d) {
            assert(dynLayerTextures[d] != 0u);
            render::g_gpuState.bind_texture_dynamic(4u + d, dynLayerTextures[d]);
        }
    }
    if (s_boundTex8 != s_noiseAtlasTex) [[unlikely]] {
        assert(s_noiseAtlasTex != 0u);
        glActiveTexture(GL_TEXTURE8);
        glBindTexture(GL_TEXTURE_2D, s_noiseAtlasTex);
        s_boundTex8 = s_noiseAtlasTex;
        glActiveTexture(GL_TEXTURE0);
        render::g_gpuState.currentActiveTexUnit = GL_TEXTURE0;
    }

    s_itemBatchVaoRing.advance();
    s_itemBatchVboRing.advance();
    const GLuint vbo = s_itemBatchVboRing.current();
    const GLuint vao = s_itemBatchVaoRing.current();
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(ITEM_BATCH_MAX_INSTANCES * sizeof(ItemFxInstance)),
                 nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0,
                    static_cast<GLsizeiptr>(instances.size() * sizeof(ItemFxInstance)),
                    instances.data());
    render::g_gpuState.bind_vao(vao);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(instances.size()));
    return true;
}

bool fuse_run_pull_direct(
    const Plan* stagePlan,
    const Epoch* stageEpoch,
    Span<const PullItemFxDesc> itemChains,
    Span<const float> unifiedTapeFloats,
    Span<const PullLayerDesc> layersFrontToBack,
    u32 blendSplitIdx,
    const GLuint texArrayHandles[4],
    const GLuint dynLayerTextures[4],
    u32 viewportW,
    u32 viewportH,
    float bgR, float bgG, float bgB, float bgA,
    const PullGroupClip* groupClip,
    u8* ioPullTier2State
) noexcept {
    assert(s_fusionInited);
    assert(layersFrontToBack.size() <= PULL_MAX_LAYERS);
    assert(itemChains.size() <= PULL_MAX_ITEM_CHAINS);
    assert(!stageEpoch || (stageEpoch->isGeomBarrier == 0u && stageEpoch->hasSampleStage == 0u));

    const u32 n = static_cast<u32>(layersFrontToBack.size());
    const u32 splitIdx = min(blendSplitIdx, n);
    const bool hasNonOver = (splitIdx < n);
    const bool isGroupPull = (groupClip != nullptr);
    const u32 chainCount = static_cast<u32>(itemChains.size());

    // Exact Active-Feature Bitmask for Tier-0 & Tier-2 Pull-Compositor Specialization (< 15ns!)
    u16 pullSpecMask = 0u;
    for (u32 i = 0u; i < n; ++i) {
        const u32 pm   = layersFrontToBack[i].packed_meta();
        const u32 tier = (pm >> 12u) & 0x7u;
        const u32 mode = (pm >> 20u) & 0x3u;
        if (mode == 0u) {
            pullSpecMask |= PULL_SPEC_MODE_SOLID;
        } else {
            if (tier < 4u)  pullSpecMask |= static_cast<u16>(1u << tier);
            else            pullSpecMask |= PULL_SPEC_DYN_TEX;
        }
    }
    for (u32 c = 0u; c < chainCount; ++c) {
        if (itemChains[c].epoch->hasSampleStage != 0u) {
            pullSpecMask |= PULL_SPEC_DYN_TEX;
            break;
        }
    }
    if ((pullSpecMask & 0x1Fu) == 0u) pullSpecMask |= 0x01u;

    const u8 tier0Cap = (n <= 4u) ? 4u : ((n <= 8u) ? 8u : ((n <= 16u) ? 16u : 32u));
    const u16 tier0SpecMask = static_cast<u16>(pullSpecMask | PULL_SPEC_CAP_LAYERS);

    Key pullKey = (stageEpoch ? stageEpoch->pipelineKey : 0x9E3779B97F4A7C15ULL) ^
                  0x50554C4C5F464232ULL ^
                  (static_cast<u64>(pullSpecMask) << 48) ^
                  (static_cast<u64>(tier0Cap) << 40);
    if (hasNonOver) pullKey ^= 0x424C454E445F4859ULL;
    if (isGroupPull) pullKey ^= 0x4752505F50554C4CULL;
    for (u32 c = 0u; c < chainCount; ++c) {
        pullKey = hash_mix64(pullKey, itemChains[c].chainKey ^ (static_cast<u64>(c + 1u) << 56));
    }
    pullKey |= 1ULL;

    auto& tt = pipe_tt();
    PipeEntry* entry = nullptr;

    // Tier-2 Pull-Compositor Constant-Folding + Unrolled Fixed-Layer-Count Specialization + 3ns SIMD128 Guard!
    if (!isGroupPull) {
        s_lastPullHadInvariantSpec = false;
        const u32 stageVec4s = (stagePlan && stageEpoch) ? static_cast<u32>(stageEpoch->tapeVec4Count) : 0u;
        if (n > 0u && n <= PULL_MAX_LAYERS && stageVec4s <= TapeSpec::kMaxVec4) {
            const Key profileKey = hash_mix64(pullKey ^ 0x504C5F54325F5350ULL, static_cast<u64>(n)) | 1ULL;
            auto* tEntry = s_tapeProfileTT.probe_direct(profileKey);
            if (!tEntry) {
                tEntry = s_tapeProfileTT.allocate(profileKey);
                tEntry->payload = TapeSpec{};
                tEntry->flags = cache::TT_FLAG_VALID;
            }
            TapeSpec& ts = tEntry->payload;
            const float* liveStageTape = (stageVec4s > 0u)
                ? (stagePlan->paramTape.data() + (stageEpoch->tapeVec4Begin * 4u))
                : nullptr;
            const TapeGuardResult gRes = ts.observe_or_guard(profileKey, liveStageTape, stageVec4s, viewportW, viewportH);
            if (gRes == TapeGuardResult::Deopt) [[unlikely]] {
                ++s_tier2DeoptCount;
                if (ioPullTier2State) *ioPullTier2State = 0u;
            } else if (gRes == TapeGuardResult::Observing) {
                if (ioPullTier2State && *ioPullTier2State == 3u) *ioPullTier2State = 0u;
            } else if (gRes == TapeGuardResult::Hit || gRes == TapeGuardResult::Ready) {
                s_lastPullHadInvariantSpec = true;
                fuse_poll_async_compiles();
                if (PipeEntry* t2 = tt.probe_direct(ts.specKey); t2 && t2->payload.glProgram != 0u) {
                    ts.state = 2u;
                    entry = t2;
                    if (ioPullTier2State) *ioPullTier2State = 3u; // JIT_TIER_HOT_SPEC
                } else if (ioPullTier2State && (*ioPullTier2State == 1u || *ioPullTier2State == 2u)) {
                    if (is_async_compile_in_flight(ts.specKey)) {
                        *ioPullTier2State = 2u; // JIT_TIER_COMPILING (0ns wait)
                    } else if (char* scratch = ensure_glsl_scratch()) {
                        u16 t2SpecMask = pullSpecMask;
                        if (stagePlan && stageEpoch && epoch_all_external_full_wet_invariant(*stagePlan, *stageEpoch, ts)) {
                            t2SpecMask |= PULL_SPEC_FULL_WET;
                        }
                        const u8 fixedN = static_cast<u8>(n);
                        const u32 glslLen = hasNonOver
                            ? synth_pull_compositor_glsl<true,  false>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, t2SpecMask, fixedN, &ts)
                            : synth_pull_compositor_glsl<false, false>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, t2SpecMask, fixedN, &ts);
                        if (glslLen > 0u && queue_async_compile(ts.specKey, kQuadVS, scratch, 1u)) {
                            *ioPullTier2State = 2u; // JIT_TIER_COMPILING
                        }
                    }
                }
            }
        }
    }

    if (!entry) {
        entry = tt.probe_direct(pullKey);
        if (!entry || entry->payload.glProgram == 0u) [[unlikely]] {
            char* scratch = ensure_glsl_scratch();
            if (!scratch) return false;
            const u32 glslLen = isGroupPull
                ? (hasNonOver
                    ? synth_pull_compositor_glsl<true,  true>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, tier0SpecMask, tier0Cap, nullptr)
                    : synth_pull_compositor_glsl<false, true>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, tier0SpecMask, tier0Cap, nullptr))
                : (hasNonOver
                    ? synth_pull_compositor_glsl<true,  false>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, tier0SpecMask, tier0Cap, nullptr)
                    : synth_pull_compositor_glsl<false, false>(stagePlan, stageEpoch, itemChains, scratch, FUSION_GLSL_SCRATCH_BYTES, tier0SpecMask, tier0Cap, nullptr));
            if (glslLen == 0u) return false;
            const GLuint prog = link_effect_program(kQuadVS, scratch);
            if (!prog) return false;
            entry = tt.write(pullKey, build_pull_pipe_data(prog));
        }
    }

    PipeData& pd = entry->payload;
    render::g_gpuState.use_program(pd.glProgram);

    // 1 DMA for EffectTape UBO + 1 DMA for PullLayers UBO (0 defensive null checks!)
    const u32 tapeVec4s = static_cast<u32>(unifiedTapeFloats.size()) >> 2u;
    if (tapeVec4s > 0u) {
        upload_effect_tape_ubo(unifiedTapeFloats.data(), tapeVec4s);
    }
    if (n > 0u) {
        upload_pull_layers_ubo(layersFrontToBack);
    }

    if (pd.locRes >= 0 && (pd.lastResW != static_cast<u16>(viewportW) || pd.lastResH != static_cast<u16>(viewportH))) {
        glUniform2f(pd.locRes, static_cast<float>(viewportW), static_cast<float>(viewportH));
        pd.lastResW = static_cast<u16>(viewportW);
        pd.lastResH = static_cast<u16>(viewportH);
    }
    assert(pd.auxSlot < MAX_CACHED_PULL_PROGRAMS);
    const PullProgramLocs& locs = s_pullLocs[pd.auxSlot];
    if (locs.locBg >= 0) glUniform4f(locs.locBg, bgR, bgG, bgB, bgA);
    if (locs.locCount >= 0) glUniform1i(locs.locCount, static_cast<GLint>(n));
    if (hasNonOver && locs.locSplit >= 0) {
        glUniform1i(locs.locSplit, static_cast<GLint>(splitIdx));
    }
    if (isGroupPull) {
        if (locs.locGrpClipRect >= 0) {
            glUniform4f(locs.locGrpClipRect, groupClip->clipX0, groupClip->clipY0, groupClip->clipX1, groupClip->clipY1);
        }
        if (locs.locGrpMod >= 0) {
            glUniform4f(locs.locGrpMod, groupClip->opacity, groupClip->radiusPx, groupClip->clipMode, 1.0f);
        }
    }

    // Bind ONLY active texture array tiers & dynamic 2D textures matching pullSpecMask!
    const u8 tierBits = static_cast<u8>(pullSpecMask & 0x0Fu);
    for (u32 t = 0u; t < 4u; ++t) {
        if ((tierBits & (1u << t)) != 0u) {
            assert(texArrayHandles[t] != 0u);
            render::g_gpuState.bind_texture_array_dynamic(t, texArrayHandles[t]);
        }
    }
    if ((pullSpecMask & PULL_SPEC_DYN_TEX) != 0u) {
        for (u32 d = 0u; d < 4u; ++d) {
            assert(dynLayerTextures[d] != 0u);
            render::g_gpuState.bind_texture_dynamic(4u + d, dynLayerTextures[d]);
        }
    }

    if (s_boundTex8 != s_noiseAtlasTex) [[unlikely]] {
        assert(s_noiseAtlasTex != 0u);
        glActiveTexture(GL_TEXTURE8);
        glBindTexture(GL_TEXTURE_2D, s_noiseAtlasTex);
        s_boundTex8 = s_noiseAtlasTex;
        glActiveTexture(GL_TEXTURE0);
        render::g_gpuState.currentActiveTexUnit = GL_TEXTURE0;
    }
    return true;
}

void fuse_run_one(
    const FxCall& inv,
    GLuint inTex,
    u32 width,
    u32 height
) noexcept {
    auto& plan = plan_buf();
    plan.compile_chain(&inv, 1u, width, height, TileSum::full_active());
    if (plan.epochCount > 0u) {
        fuse_run(plan, plan.epochs[0], inTex, nullptr);
    }
}
#endif

} // namespace effect

namespace effect_algebra {

const char* fx_defaults_json(u32* outLen) noexcept {
    constexpr u32 kJsonBufCap = 32768u;
    static AlignedPtr<char[]> s_jsonBuf;
    static u32 s_jsonLen = 0u;
    static u32 s_lastGen = 0xFFFFFFFFu;
    if (!s_jsonBuf) [[unlikely]] {
        s_jsonBuf = make_unique_aligned_uninit<char[]>(kJsonBufCap);
        if (!s_jsonBuf) { if (outLen) *outLen = 0u; return "{}"; }
        s_jsonBuf[0] = '\0';
    }
    const auto& reg = effect_registry::EffectRegistry::instance();
    const u32 curGen = reg.generation();
    if (s_jsonLen == 0u || s_lastGen != curGen) {
        const auto& dFlk = fx_default(static_cast<u8>(EffectKind::Flicker));
        const auto& dZm  = fx_default(static_cast<u8>(EffectKind::Zoom));
        const auto& dShk = fx_default(static_cast<u8>(EffectKind::Shake));
        const auto& dBlm = fx_default(static_cast<u8>(EffectKind::Bloom));

        char* p = s_jsonBuf.get();
        const u32 cap = kJsonBufCap;
        u32 off = 0u;
        auto emit = [&](int n) noexcept {
            if (n > 0) off = (off + static_cast<u32>(n) < cap) ? (off + static_cast<u32>(n)) : (cap - 1u);
        };

        // 1. Irreducible native engine primitives (0 effect-specific multi-pass hardcode!)
        emit(std::snprintf(p + off, cap - off,
            "{"
            "\"zoom\":{\"type\":\"effect\",\"effect\":\"zoom\",\"amplitude\":%.6g,\"speed\":%.6g},"
            "\"zoom-bass\":{\"type\":\"effect\",\"effect\":\"zoom\",\"source\":\"bass\",\"amplitude\":%.6g},"
            "\"shake\":{\"type\":\"effect\",\"effect\":\"shake\",\"speed\":%.6g,\"amplitude\":%.6g,\"tilt\":%.6g,\"fade\":%.6g},"
            "\"bloom\":{\"type\":\"effect\",\"effect\":\"bloom\",\"color\":\"#ffffff\",\"tolerance\":%.6g,\"intensity\":%.6g,\"threshold\":%.6g,\"radius\":%.6g,\"bloomFactor\":%.6g,\"fade\":%.6g},"
            "\"flicker\":{\"type\":\"effect\",\"effect\":\"flicker\",\"speed\":%.6g,\"brightness\":%.6g,\"shape\":\"sine\"},"
            "\"flicker-bass\":{\"type\":\"effect\",\"effect\":\"flicker\",\"source\":\"bass\",\"brightness\":%.6g,\"cutoff\":%.6g},"
            "\"intro\":{\"type\":\"effect\",\"effect\":\"intro\"},"
            "\"outro\":{\"type\":\"effect\",\"effect\":\"outro\"},"
            "\"bg-bass\":{\"type\":\"background\",\"source\":\"bass\",\"colors\":[{\"background-color\":\"#000\",\"color\":\"#fff\"},{\"background-color\":\"#fff\",\"color\":\"#000\"}]}",
            dZm.amplitude, dZm.speed,
            dZm.extra0,
            dShk.speed, dShk.amplitude, dShk.tilt, dShk.fade,
            dBlm.tilt, dBlm.amplitude, dBlm.phase, dBlm.radius, dBlm.base, dBlm.fade,
            dFlk.speed, dFlk.amplitude,
            dFlk.extra0, dFlk.extra1
        ));

        // 2. Dynamically registered EffectCenter .zip / .glsl schemas (auto-emits JSON-A "inlines" for grouped schemas!)
        auto emit_opt_value = [&](const effect_registry::EffectOption& opt, const float* defs) noexcept {
            const char* pName = reg.param_name(opt);
            if (!pName || !pName[0] || !defs || opt.regOff == 0xFFFFu) return;
            const u16 rOff = opt.regOff;
            if (opt.kind == static_cast<u8>(effect_registry::ParamKind::Bool)) {
                emit(std::snprintf(p + off, cap - off, ",\"%s\":%s", pName, (defs[rOff] >= 0.5f) ? "true" : "false"));
            } else if (opt.kind == static_cast<u8>(effect_registry::ParamKind::Enum)) {
                const auto* ents = reg.enum_entries(opt);
                const char* lbl = nullptr;
                for (u32 ei = 0u; ents && ei < opt.enumCount; ++ei) {
                    if (std::fabs(ents[ei].value - defs[rOff]) < 0.5f) { lbl = reg.name_at(ents[ei].labelOff); break; }
                }
                if (lbl && lbl[0]) emit(std::snprintf(p + off, cap - off, ",\"%s\":\"%s\"", pName, lbl));
                else emit(std::snprintf(p + off, cap - off, ",\"%s\":%.6g", pName, defs[rOff]));
            } else if (opt.compCount == 1u) {
                emit(std::snprintf(p + off, cap - off, ",\"%s\":%.6g", pName, defs[rOff]));
            } else if (opt.compCount == 2u) {
                emit(std::snprintf(p + off, cap - off, ",\"%s\":[%.6g,%.6g]", pName, defs[rOff], defs[rOff + 1u]));
            } else if (opt.compCount == 3u) {
                emit(std::snprintf(p + off, cap - off, ",\"%s\":[%.6g,%.6g,%.6g]", pName, defs[rOff], defs[rOff + 1u], defs[rOff + 2u]));
            } else if (opt.compCount == 4u) {
                emit(std::snprintf(p + off, cap - off, ",\"%s\":[%.6g,%.6g,%.6g,%.6g]", pName, defs[rOff], defs[rOff + 1u], defs[rOff + 2u], defs[rOff + 3u]));
            }
        };

        const u32 scCount = reg.schema_count();
        for (u32 sid = 1u; sid <= scCount && off + 256u < cap; ++sid) {
            const auto* sc = reg.get_schema(static_cast<u16>(sid));
            const char* sName = reg.schema_name(static_cast<u16>(sid));
            if (!sc || !sName || !sName[0]) continue;
            emit(std::snprintf(p + off, cap - off, ",\"%s\":{\"type\":\"effect\",\"effect\":\"%s\"", sName, sName));
            u32 pCount = 0u;
            const auto* opts = reg.schema_params(static_cast<u16>(sid), pCount);
            const float* defs = reg.schema_default_regs(static_cast<u16>(sid));
            bool hasGroups = false;
            for (u32 pi = 0u; pi < pCount && off + 96u < cap; ++pi) {
                if (opts[pi].kind == static_cast<u8>(effect_registry::ParamKind::Group)) { hasGroups = true; continue; }
                if (opts[pi].groupId != 0xFFu) continue;
                emit_opt_value(opts[pi], defs);
            }
            if (hasGroups && off + 128u < cap) {
                emit(std::snprintf(p + off, cap - off, ",\"inlines\":["));
                bool firstG = true;
                for (u32 gi = 0u; gi < pCount && off + 128u < cap; ++gi) {
                    if (opts[gi].kind != static_cast<u8>(effect_registry::ParamKind::Group)) continue;
                    const u8 gid = opts[gi].uiOrder;
                    const char* gName = reg.param_name(opts[gi]);
                    const bool defOn = (opts[gi].flags & effect_registry::opt_f::DEFAULT_ON) != 0u;
                    emit(std::snprintf(p + off, cap - off, "%s{\"layer\":\"%s\",\"enabled\":%s",
                                       firstG ? "" : ",", gName, defOn ? "true" : "false"));
                    firstG = false;
                    for (u32 ci = 0u; ci < pCount && off + 96u < cap; ++ci) {
                        if (opts[ci].groupId == gid && opts[ci].kind != static_cast<u8>(effect_registry::ParamKind::Group)) {
                            emit_opt_value(opts[ci], defs);
                        }
                    }
                    emit(std::snprintf(p + off, cap - off, "}"));
                }
                emit(std::snprintf(p + off, cap - off, "]"));
            }
            emit(std::snprintf(p + off, cap - off, "}"));
        }

        emit(std::snprintf(p + off, cap - off, "}"));
        s_jsonLen = off;
        s_lastGen = curGen;
    }
    if (outLen) *outLen = s_jsonLen;
    return s_jsonBuf.get();
}

} // namespace effect_algebra
} // namespace stockcut
