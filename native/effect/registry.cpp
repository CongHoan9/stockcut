// ============================================================================
// native/effect/registry.cpp
// LOAD-ONCE DISK .shader.glsl PARSER, AUTO-PACKER & FUSIBLE GLSL TRANSPILER
// ============================================================================
#include "registry.h"
#include "algebra.h"
#include "../core/hash.h"
#include "../core/zip.h"
#include "../core/vm.h"
#include "../property/color.h"
#include "../core/manifest_json.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace stockcut {
namespace effect_registry {

namespace {

inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_ident_start(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_char(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool str_eq_n(const char* a, u32 aLen, const char* b) noexcept {
    u32 i = 0u;
    while (i < aLen && b[i] != '\0') {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return (i == aLen && b[i] == '\0');
}

template <usize N>
inline bool str_ieq_contains(const char* s, u32 len, const char (&sub)[N]) noexcept {
    constexpr u32 subLen = static_cast<u32>(N - 1u);
    if constexpr (subLen == 0u) return false;
    if (subLen > len) return false;
    for (u32 i = 0u; i + subLen <= len; ++i) {
        bool ok = true;
        for (u32 j = 0u; j < subLen; ++j) {
            char a = s[i + j];
            char b = sub[j];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + 32);
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b + 32);
            if (a != b) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

inline bool starts_with_n(const char* s, u32 len, const char* prefix) noexcept {
    u32 i = 0u;
    while (prefix[i] != '\0') {
        if (i >= len || s[i] != prefix[i]) return false;
        ++i;
    }
    return true;
}

struct StrBuf {
    char* dst;
    u32   cap;
    u32   len;

    inline void push_char(char c) noexcept {
        if (len + 1u < cap) {
            dst[len++] = c;
            dst[len] = '\0';
        }
    }
    inline void push_n(const char* s, u32 n) noexcept {
        if (!s || n == 0u || len + 1u >= cap) return;
        const u32 avail = cap - 1u - len;
        const u32 cp = (n < avail) ? n : avail;
        std::memcpy(dst + len, s, cp);
        len += cp;
        dst[len] = '\0';
    }
    inline void push(StringSpan s) noexcept {
        push_n(s.data, s.length);
    }
    inline void push_u32(u32 v) noexcept {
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
        while (n > 0u) push_char(tmp[--n]);
    }
};

struct ParsedUniform {
    const char* name;
    u32         nameLen;
    ParamKind   kind;
    u8          compCount;
    u16         arrayLen;   // 0 = scalar/vector, >0 = uniform array[N]
    u16         regOff;     // Assigned by deterministic std140 bin-packer
};

struct ParsedSampler {
    const char* name;
    u32         nameLen;
    bool        isPrimarySrc;
    bool        isMask;
    bool        isCube;
};

using ParsedGlobalVar = Span<const char>;

struct ParsedVarying {
    const char* name;
    u32         nameLen;
    u8          compCount; // 1=float, 2=vec2, 3=vec3, 4=vec4
    bool        isColor;
};

using RawSlice = Span<const char>;

struct ParsedMetaParam {
    const char* name;
    u32         nameLen;
    u32         nameHash;
    u32         aliasHash;
    ParamKind   kind;
    u8          compCount;
    bool        hasDefault;
    float       defVals[4];
};

inline bool parse_f32_span(const char* s, u32 len, float& out) noexcept {
    if (!s || len == 0u || len >= 48u) return false;
    char tmp[48];
    std::memcpy(tmp, s, len);
    tmp[len] = '\0';
    char* endPtr = nullptr;
    const float v = std::strtof(tmp, &endPtr);
    if (!endPtr || endPtr == tmp) return false;
    out = v;
    return true;
}

inline bool is_system_uniform(const char* name, u32 len) noexcept {
    return str_eq_n(name, len, "_cur_time") ||
           str_eq_n(name, len, "_prev_time") ||
           str_eq_n(name, len, "_resolution") ||
           str_eq_n(name, len, "_node_size") ||
           str_eq_n(name, len, "_ScreenParams") ||
           str_eq_n(name, len, "_viewport_ratio") ||
           str_eq_n(name, len, "_SourceTex_TexelSize") ||
           str_eq_n(name, len, "_MainTex_TexelSize") ||
           str_eq_n(name, len, "_use_inner_mask") ||
           str_eq_n(name, len, "_b_clip_mask") ||
           str_eq_n(name, len, "_show_inner_mask") ||
           starts_with_n(name, len, "hlslcc_") ||
           starts_with_n(name, len, "unity_");
}

inline bool is_primary_source_sampler(const char* name, u32 len) noexcept {
    return str_eq_n(name, len, "_SourceTex") ||
           str_eq_n(name, len, "_source") ||
           str_eq_n(name, len, "_MainTex") ||
           str_eq_n(name, len, "_SourceTexMirror") ||
           str_eq_n(name, len, "_bluredTex") ||
           str_eq_n(name, len, "_outputTexture") ||
           str_eq_n(name, len, "_displacement_source");
}

inline bool parse_glsl_type(const char* tok, u32 len, ParamKind& outKind, u8& outComps, bool& outIsSampler, bool& outIsCube) noexcept {
    outIsSampler = false;
    outIsCube = false;
    if (str_eq_n(tok, len, "float")) { outKind = ParamKind::Float; outComps = 1u; return true; }
    if (str_eq_n(tok, len, "int") || str_eq_n(tok, len, "uint") || str_eq_n(tok, len, "bool")) {
        outKind = ParamKind::Int; outComps = 1u; return true;
    }
    if (str_eq_n(tok, len, "vec2") || str_eq_n(tok, len, "ivec2")) { outKind = ParamKind::Vec2; outComps = 2u; return true; }
    if (str_eq_n(tok, len, "vec3") || str_eq_n(tok, len, "ivec3")) { outKind = ParamKind::Vec3; outComps = 3u; return true; }
    if (str_eq_n(tok, len, "vec4") || str_eq_n(tok, len, "ivec4")) { outKind = ParamKind::Vec4; outComps = 4u; return true; }
    if (str_eq_n(tok, len, "sampler2D"))   { outIsSampler = true; outIsCube = false; return true; }
    if (str_eq_n(tok, len, "samplerCube")) { outIsSampler = true; outIsCube = true;  return true; }
    return false;
}

inline bool is_glsl_var_type(const char* tok, u32 len) noexcept {
    return str_eq_n(tok, len, "float") || str_eq_n(tok, len, "int") || str_eq_n(tok, len, "uint") ||
           str_eq_n(tok, len, "bool")  || str_eq_n(tok, len, "vec2") || str_eq_n(tok, len, "vec3") ||
           str_eq_n(tok, len, "vec4")  || str_eq_n(tok, len, "ivec2") || str_eq_n(tok, len, "ivec3") ||
           str_eq_n(tok, len, "ivec4") || str_eq_n(tok, len, "uvec2") || str_eq_n(tok, len, "uvec3") ||
           str_eq_n(tok, len, "uvec4") || str_eq_n(tok, len, "bvec2") || str_eq_n(tok, len, "bvec3") ||
           str_eq_n(tok, len, "bvec4") || str_eq_n(tok, len, "mat2")  || str_eq_n(tok, len, "mat3")  ||
           str_eq_n(tok, len, "mat4");
}

// Extract the first #ifdef FRAGMENT ... #endif block (tracking nested #if/#ifdef/#ifndef),
// or the entire source if no #ifdef FRAGMENT marker exists.
inline RawSlice extract_fragment_section(const char* src, u32 len) noexcept {
    u32 pos = 0u;
    u32 fragStart = 0u;
    bool foundFrag = false;

    while (pos < len) {
        u32 lineStart = pos;
        while (pos < len && src[pos] != '\n') ++pos;
        u32 lineEnd = pos;
        if (pos < len && src[pos] == '\n') ++pos;

        u32 t = lineStart;
        while (t < lineEnd && is_space(src[t])) ++t;
        if (starts_with_n(src + t, lineEnd - t, "#ifdef FRAGMENT")) {
            foundFrag = true;
            fragStart = pos;
            break;
        }
    }

    if (!foundFrag) {
        return { src, len };
    }

    i32 depth = 1;
    u32 fragEnd = len;
    while (pos < len) {
        u32 lineStart = pos;
        while (pos < len && src[pos] != '\n') ++pos;
        u32 lineEnd = pos;
        if (pos < len && src[pos] == '\n') ++pos;

        u32 t = lineStart;
        while (t < lineEnd && is_space(src[t])) ++t;
        const u32 rem = lineEnd - t;
        if (starts_with_n(src + t, rem, "// --- SubProgram")) {
            fragEnd = lineStart;
            break;
        }
        if (starts_with_n(src + t, rem, "#if")) {
            ++depth;
        } else if (starts_with_n(src + t, rem, "#endif")) {
            --depth;
            if (depth <= 0) {
                fragEnd = lineStart;
                break;
            }
        }
    }
    return { src + fragStart, (fragEnd >= fragStart) ? (fragEnd - fragStart) : 0u };
}

// Count texture(_SourceTex, ...) calls and check whether ALL calls strictly sample unmodified vs_TEXCOORD0[.xy]
inline void analyze_source_sampling(
    const char* body, u32 bodyLen,
    u32& outSourceSampleCount,
    bool& outAllUnmodifiedUv,
    bool& outUsesTime,
    bool& outUsesAuxTex
) noexcept {
    outSourceSampleCount = 0u;
    outAllUnmodifiedUv = true;
    outUsesTime = false;
    outUsesAuxTex = false;

    for (u32 i = 0u; i < bodyLen; ++i) {
        if (!is_ident_start(body[i])) continue;
        const u32 tokStart = i;
        while (i < bodyLen && is_ident_char(body[i])) ++i;
        const u32 tokLen = i - tokStart;
        const char* tok = body + tokStart;

        if (str_eq_n(tok, tokLen, "_cur_time") || str_eq_n(tok, tokLen, "_prev_time") || str_eq_n(tok, tokLen, "_evolution")) {
            outUsesTime = true;
        } else if (starts_with_n(tok, tokLen, "_texture") || str_eq_n(tok, tokLen, "_GradTex") ||
                   str_eq_n(tok, tokLen, "_pattern_tex") || str_eq_n(tok, tokLen, "_sdfTexture")) {
            outUsesAuxTex = true;
        } else if (str_eq_n(tok, tokLen, "texture") || str_eq_n(tok, tokLen, "textureLod")) {
            u32 p = i;
            while (p < bodyLen && is_space(body[p])) ++p;
            if (p >= bodyLen || body[p] != '(') continue;
            ++p;
            while (p < bodyLen && is_space(body[p])) ++p;
            const u32 sStart = p;
            while (p < bodyLen && is_ident_char(body[p])) ++p;
            const u32 sLen = p - sStart;
            if (!is_primary_source_sampler(body + sStart, sLen)) continue;

            // Check if sampling a blur/aux source (forces ABI_SAMPLE)
            if (str_eq_n(body + sStart, sLen, "_bluredTex") || str_eq_n(body + sStart, sLen, "_displacement_source")) {
                outAllUnmodifiedUv = false;
            }
            ++outSourceSampleCount;
            while (p < bodyLen && is_space(body[p])) ++p;
            if (p >= bodyLen || body[p] != ',') { outAllUnmodifiedUv = false; continue; }
            ++p;
            while (p < bodyLen && is_space(body[p])) ++p;
            // Read 2nd argument up to matching ')' or ','
            const u32 argStart = p;
            i32 paren = 0;
            while (p < bodyLen) {
                if (body[p] == '(') ++paren;
                else if (body[p] == ')') {
                    if (paren == 0) break;
                    --paren;
                } else if (body[p] == ',' && paren == 0) {
                    break;
                }
                ++p;
            }
            u32 argEnd = p;
            while (argEnd > argStart && is_space(body[argEnd - 1u])) --argEnd;
            const u32 argLen = argEnd - argStart;
            const bool isPlainUv =
                str_eq_n(body + argStart, argLen, "vs_TEXCOORD0.xy") ||
                str_eq_n(body + argStart, argLen, "vs_TEXCOORD0");
            if (!isPlainUv) {
                outAllUnmodifiedUv = false;
            }
        }
    }
}

// Formal Sound Static Verifier for ABI_COLOR Alpha Preservation (Zero False Positives):
// Proves: (1) no `discard`, (2) no alpha channel write on `col` or `SV_Target0`,
//         (3) any `col` declaration initializes strictly from `_fx_inCol`,
//         (4) whole-vector writes to `SV_Target0` are strictly `SV_Target0 = col;` or `_fx_inCol;`.
// Guarantees outColor.a === _fx_inCol.a for ALL inputs -> unlocks Hardware Early-Z & CPU Occlusion!
inline bool prove_preserves_alpha(const char* body, u32 bodyLen) noexcept {
    const auto skip_ws_and_comments = [&](u32& p) noexcept {
        while (p < bodyLen) {
            if (is_space(body[p])) { ++p; continue; }
            if (p + 1u < bodyLen && body[p] == '/' && body[p + 1u] == '/') {
                p += 2u;
                while (p < bodyLen && body[p] != '\n') ++p;
                continue;
            }
            if (p + 1u < bodyLen && body[p] == '/' && body[p + 1u] == '*') {
                p += 2u;
                while (p + 1u < bodyLen && !(body[p] == '*' && body[p + 1u] == '/')) ++p;
                if (p + 1u < bodyLen) p += 2u;
                continue;
            }
            break;
        }
    };
    const auto is_assign_op_at = [&](u32 p) noexcept -> bool {
        if (p >= bodyLen) return false;
        const char c = body[p];
        if (c == '=') {
            return !(p + 1u < bodyLen && body[p + 1u] == '=');
        }
        if (p + 1u < bodyLen) {
            const char c1 = body[p + 1u];
            if ((c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '&' || c == '|' || c == '^') && c1 == '=') {
                return true;
            }
            if ((c == '+' && c1 == '+') || (c == '-' && c1 == '-')) {
                return true;
            }
        }
        if (p + 2u < bodyLen && ((c == '<' && body[p + 1u] == '<') || (c == '>' && body[p + 1u] == '>')) && body[p + 2u] == '=') {
            return true;
        }
        return false;
    };
    const auto is_rgb_only_swizzle = [](const char* sw, u32 swLen) noexcept -> bool {
        if (swLen == 0u || swLen > 4u) return false;
        for (u32 k = 0u; k < swLen; ++k) {
            const char c = sw[k];
            if (c != 'r' && c != 'g' && c != 'b' && c != 'x' && c != 'y' && c != 'z') return false;
        }
        return true;
    };

    bool colTracksInCol = false;
    bool colSeenDecl    = false;
    u32  prevTokStart   = 0u;
    u32  prevTokLen     = 0u;
    bool prevWasIncDec  = false;
    u32  i = 0u;

    while (i < bodyLen) {
        skip_ws_and_comments(i);
        if (i >= bodyLen) break;

        if (!is_ident_start(body[i])) {
            if (i + 1u < bodyLen && ((body[i] == '+' && body[i + 1u] == '+') || (body[i] == '-' && body[i + 1u] == '-'))) {
                prevWasIncDec = true;
                prevTokLen = 0u;
                i += 2u;
                continue;
            }
            prevWasIncDec = false;
            prevTokLen = 0u;
            ++i;
            continue;
        }

        const u32 tokStart = i;
        while (i < bodyLen && is_ident_char(body[i])) ++i;
        const u32 tokLen = i - tokStart;
        const char* tok = body + tokStart;

        if (str_eq_n(tok, tokLen, "discard")) {
            return false;
        }
        if (str_eq_n(tok, tokLen, "return")) {
            u32 p = i;
            skip_ws_and_comments(p);
            if (p >= bodyLen || body[p] != ';') return false;
            prevTokStart = tokStart; prevTokLen = tokLen; prevWasIncDec = false;
            continue;
        }

        const bool isTarget = str_eq_n(tok, tokLen, "SV_Target0");
        const bool isCol    = str_eq_n(tok, tokLen, "col");
        if (isTarget || isCol) {
            const bool precededByType = (prevTokLen > 0u && is_glsl_var_type(body + prevTokStart, prevTokLen));
            u32 p = i;
            skip_ws_and_comments(p);

            if (precededByType) {
                // Redeclaring SV_Target0 or declaring `col` twice is rejected conservatively
                if (isTarget || colSeenDecl) return false;
                if (!str_eq_n(body + prevTokStart, prevTokLen, "vec4")) return false;
                if (p >= bodyLen || body[p] != '=' || (p + 1u < bodyLen && body[p + 1u] == '=')) return false;
                ++p;
                skip_ws_and_comments(p);
                const u32 rhsStart = p;
                while (p < bodyLen && is_ident_char(body[p])) ++p;
                const u32 rhsLen = p - rhsStart;
                skip_ws_and_comments(p);
                if (!str_eq_n(body + rhsStart, rhsLen, "_fx_inCol") || p >= bodyLen || body[p] != ';') {
                    return false;
                }
                colSeenDecl = true;
                colTracksInCol = true;
                i = p + 1u;
                prevTokLen = 0u; prevWasIncDec = false;
                continue;
            }

            // Subscript access (e.g. col[3] = 0.0) conservatively rejected
            if (p < bodyLen && body[p] == '[') return false;

            if (p < bodyLen && body[p] == '.') {
                ++p;
                skip_ws_and_comments(p);
                const u32 swStart = p;
                while (p < bodyLen && is_ident_char(body[p])) ++p;
                const u32 swLen = p - swStart;
                skip_ws_and_comments(p);
                if (prevWasIncDec || is_assign_op_at(p)) {
                    if (!is_rgb_only_swizzle(body + swStart, swLen)) return false;
                }
                i = p;
                prevTokLen = 0u; prevWasIncDec = false;
                continue;
            }

            if (prevWasIncDec) return false;

            if (is_assign_op_at(p)) {
                // Only whole-vector assignment allowed: exact `SV_Target0 = col;` (when colTracksInCol) or `SV_Target0 = _fx_inCol;`
                if (!isTarget || body[p] != '=') return false;
                ++p;
                skip_ws_and_comments(p);
                const u32 rhsStart = p;
                while (p < bodyLen && is_ident_char(body[p])) ++p;
                const u32 rhsLen = p - rhsStart;
                skip_ws_and_comments(p);
                const bool okRhs =
                    (colTracksInCol && str_eq_n(body + rhsStart, rhsLen, "col")) ||
                    str_eq_n(body + rhsStart, rhsLen, "_fx_inCol");
                if (!okRhs || p >= bodyLen || body[p] != ';') return false;
                i = p + 1u;
                prevTokLen = 0u; prevWasIncDec = false;
                continue;
            }
        }

        prevTokStart = tokStart;
        prevTokLen = tokLen;
        prevWasIncDec = false;
    }
    return true;
}

// Emit transpiled main() body:
// - Rewrites standalone `return;` -> `return SV_Target0;`
// - If replacePlainSourceWithInCol is true (ABI_COLOR optimization):
//   rewrites `texture(_SourceTex, vs_TEXCOORD0.xy)` -> `_fx_inCol` (0 extra texture fetch!)
inline void emit_transpiled_body(
    StrBuf& out,
    const char* body,
    u32 bodyLen,
    bool replacePlainSourceWithInCol
) noexcept {
    u32 i = 0u;
    while (i < bodyLen) {
        // Preserve line comments
        if (body[i] == '/' && i + 1u < bodyLen && body[i + 1u] == '/') {
            const u32 s = i;
            while (i < bodyLen && body[i] != '\n') ++i;
            out.push_n(body + s, i - s);
            continue;
        }
        // Preserve block comments
        if (body[i] == '/' && i + 1u < bodyLen && body[i + 1u] == '*') {
            const u32 s = i;
            i += 2u;
            while (i + 1u < bodyLen && !(body[i] == '*' && body[i + 1u] == '/')) ++i;
            if (i + 1u < bodyLen) i += 2u;
            out.push_n(body + s, i - s);
            continue;
        }
        if (is_ident_start(body[i])) {
            const u32 tokStart = i;
            while (i < bodyLen && is_ident_char(body[i])) ++i;
            const u32 tokLen = i - tokStart;
            const char* tok = body + tokStart;

            // 1. Rewrite standalone `return;` -> `return SV_Target0;`
            if (str_eq_n(tok, tokLen, "return")) {
                u32 p = i;
                while (p < bodyLen && is_space(body[p])) ++p;
                if (p < bodyLen && body[p] == ';') {
                    out.push("return SV_Target0;");
                    i = p + 1u;
                    continue;
                }
            }

            // 2. For pure ABI_COLOR shaders, replace texture(_SourceTex, vs_TEXCOORD0[.xy]) -> _fx_inCol
            if (replacePlainSourceWithInCol && str_eq_n(tok, tokLen, "texture")) {
                u32 p = i;
                while (p < bodyLen && is_space(body[p])) ++p;
                if (p < bodyLen && body[p] == '(') {
                    ++p;
                    while (p < bodyLen && is_space(body[p])) ++p;
                    const u32 sStart = p;
                    while (p < bodyLen && is_ident_char(body[p])) ++p;
                    const u32 sLen = p - sStart;
                    if (is_primary_source_sampler(body + sStart, sLen)) {
                        while (p < bodyLen && is_space(body[p])) ++p;
                        if (p < bodyLen && body[p] == ',') {
                            ++p;
                            while (p < bodyLen && is_space(body[p])) ++p;
                            const u32 uStart = p;
                            while (p < bodyLen && (is_ident_char(body[p]) || body[p] == '.')) ++p;
                            const u32 uLen = p - uStart;
                            while (p < bodyLen && is_space(body[p])) ++p;
                            if (p < bodyLen && body[p] == ')' &&
                                (str_eq_n(body + uStart, uLen, "vs_TEXCOORD0.xy") ||
                                 str_eq_n(body + uStart, uLen, "vs_TEXCOORD0"))) {
                                out.push("_fx_inCol");
                                i = p + 1u;
                                continue;
                            }
                        }
                    }
                }
            }

            out.push_n(tok, tokLen);
            continue;
        }
        out.push_char(body[i++]);
    }
}

inline void emit_vec4_swizzle(StrBuf& out, u16 regOff, u8 comps) noexcept {
    // u_tape[o + 0] is header vec4(timeSec, env, width, height)
    // Parameter registers start at u_tape[o + 1]
    const u32 v4Idx = 1u + (static_cast<u32>(regOff) >> 2);
    const u32 lane  = static_cast<u32>(regOff) & 3u;
    out.push("u_tape[o + ");
    out.push_u32(v4Idx);
    out.push("]");
    if (comps == 4u && lane == 0u) return;
    static constexpr const char kLanes[5] = "xyzw";
    out.push_char('.');
    for (u32 c = 0u; c < comps && (lane + c) < 4u; ++c) {
        out.push_char(kLanes[lane + c]);
    }
}

inline void assign_smart_default(const ParsedUniform& u, float* dst) noexcept {
    dst[0] = 0.0f;
    if (u.compCount > 1u) dst[1] = 0.0f;
    if (u.compCount > 2u) dst[2] = 0.0f;
    if (u.compCount > 3u) dst[3] = 0.0f;

    if (u.compCount == 4u) {
        if (str_ieq_contains(u.name, u.nameLen, "color") || str_ieq_contains(u.name, u.nameLen, "tint")) {
            dst[0] = 1.0f; dst[1] = 1.0f; dst[2] = 1.0f; dst[3] = 1.0f;
        }
        return;
    }
    if (u.compCount == 3u) {
        if (str_ieq_contains(u.name, u.nameLen, "color") || str_ieq_contains(u.name, u.nameLen, "tint")) {
            dst[0] = 1.0f; dst[1] = 1.0f; dst[2] = 1.0f;
        }
        return;
    }
    if (u.compCount == 2u) {
        if (str_ieq_contains(u.name, u.nameLen, "center")) {
            dst[0] = 0.5f; dst[1] = 0.5f;
        } else if (str_ieq_contains(u.name, u.nameLen, "scale") || str_ieq_contains(u.name, u.nameLen, "size")) {
            dst[0] = 1.0f; dst[1] = 1.0f;
        }
        return;
    }
    // Scalar float / int smart non-degenerate defaults
    if (u.kind == ParamKind::Int) {
        if (str_ieq_contains(u.name, u.nameLen, "enable")) dst[0] = 1.0f;
        else if (str_ieq_contains(u.name, u.nameLen, "samples")) dst[0] = 16.0f;
        return;
    }
    if (str_ieq_contains(u.name, u.nameLen, "intensity") ||
        str_ieq_contains(u.name, u.nameLen, "strength") ||
        str_ieq_contains(u.name, u.nameLen, "scale") ||
        str_ieq_contains(u.name, u.nameLen, "zoom") ||
        str_ieq_contains(u.name, u.nameLen, "brightness") ||
        str_ieq_contains(u.name, u.nameLen, "contrast") ||
        str_ieq_contains(u.name, u.nameLen, "blend") ||
        str_ieq_contains(u.name, u.nameLen, "speed") ||
        str_ieq_contains(u.name, u.nameLen, "frequency") ||
        str_ieq_contains(u.name, u.nameLen, "octaves")) {
        dst[0] = 1.0f;
    } else if (str_ieq_contains(u.name, u.nameLen, "radius") ||
               str_ieq_contains(u.name, u.nameLen, "separate") ||
               str_ieq_contains(u.name, u.nameLen, "amount") ||
               str_ieq_contains(u.name, u.nameLen, "amplitude")) {
        dst[0] = 0.5f;
    }
}

} // namespace

// ============================================================================
// EffectRegistry METHODS
// ============================================================================
EffectRegistry::EffectRegistry() noexcept {
    dir_ = make_unique_aligned<Dir>();
    dir_->fill(0ULL);
    paramDirKeys_.ensure_zeroed(256u);
    paramDirVals_.ensure_zeroed(256u);
    paramDirMask_  = 255u;
    paramDirCount_ = 0u;
    schemas_.ensure_zeroed(64u);
    namePool_.ensure_zeroed(4096u);
    namePool_[0] = '\0';
    nameUsed_ = 1u;
}

EffectRegistry& EffectRegistry::instance() noexcept {
    static EffectRegistry reg;
    return reg;
}

void EffectRegistry::clear() noexcept {
    assert(dir_ != nullptr);
    dir_->fill(0ULL);
    const u32 pdCap = paramDirMask_ + 1u;
    std::memset(paramDirKeys_.data(), 0, static_cast<usize>(pdCap) * sizeof(u64));
    std::memset(paramDirVals_.data(), 0, static_cast<usize>(pdCap) * sizeof(u16));
    paramDirCount_  = 0u;
    schemaCount_    = 0u;
    paramUsed_      = 0u;
    defaultUsed_    = 0u;
    nameUsed_       = 1u;
    namePool_[0]    = '\0';
    glslUsed_       = 0u;
    passUsed_       = 0u;
    enumUsed_       = 0u;
    graphCount_     = 0u;
    prepassUsed_    = 0u;
    rtUsed_         = 0u;
    passNodeUsed_   = 0u;
    uniformBindUsed_ = 0u;
    specRuleUsed_   = 0u;
    emitterUsed_    = 0u;
    assetUsed_      = 0u;
    for (u32 i = 0u; i < assetPixelCount_; ++i) {
        assetPixels_[i].png.reset();
        assetPixels_[i].pngLen = 0u;
    }
    assetPixelCount_ = 0u;
    missingCount_   = 0u;
    ++generation_;
}

namespace {
[[nodiscard]] [[gnu::always_inline]] inline u64 param_dir_tag(u16 schemaId, u8 bucket, u32 keyHash) noexcept {
    return (static_cast<u64>(schemaId) << 40) | (static_cast<u64>(bucket) << 32) | static_cast<u64>(keyHash);
}
[[nodiscard]] [[gnu::always_inline]] inline u32 param_dir_slot(u64 tag, u32 mask) noexcept {
    u64 x = tag ^ (tag >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    return static_cast<u32>(x) & mask;
}
} // namespace

void EffectRegistry::param_dir_grow() noexcept {
    const u32 oldCap  = paramDirMask_ + 1u;
    const u32 newCap  = oldCap * 2u;
    const u32 newMask = newCap - 1u;
    MultiArray<u64[], 256> nextK;
    MultiArray<u16[], 256> nextV;
    nextK.ensure_zeroed(newCap);
    nextV.ensure_zeroed(newCap);
    for (u32 i = 0u; i < oldCap; ++i) {
        const u64 k = paramDirKeys_[i];
        if (k == 0ULL) continue;
        u32 idx = param_dir_slot(k, newMask);
        while (nextK[idx] != 0ULL) idx = (idx + 1u) & newMask;
        nextK[idx] = k;
        nextV[idx] = paramDirVals_[i];
    }
    paramDirKeys_ = std::move(nextK);
    paramDirVals_ = std::move(nextV);
    paramDirMask_ = newMask;
}

void EffectRegistry::param_dir_insert(
    u16 schemaId, u8 bucket, u32 keyHash, u16 paramIdx, bool isAlias, u16 minValidIdx
) noexcept {
    if (schemaId == 0u || keyHash == 0u) return;
    if ((paramDirCount_ + 1u) * 2u > (paramDirMask_ + 1u)) [[unlikely]] {
        param_dir_grow();
    }
    const u64 tag    = param_dir_tag(schemaId, bucket, keyHash);
    const u16 packed = static_cast<u16>(((paramIdx + 1u) & 0x3FFFu) | (isAlias ? 0x4000u : 0u));
    const u32 mask   = paramDirMask_;
    u32 idx = param_dir_slot(tag, mask);
    for (u32 p = 0u; p <= mask; ++p) {
        const u64 cur = paramDirKeys_[idx];
        if (cur == 0ULL) {
            paramDirKeys_[idx] = tag;
            paramDirVals_[idx] = packed;
            ++paramDirCount_;
            return;
        }
        if (cur == tag) {
            const u16 oldV       = paramDirVals_[idx];
            const u16 oldIdx     = static_cast<u16>((oldV & 0x3FFFu) - 1u);
            const bool oldAlias  = (oldV & 0x4000u) != 0u;
            if (oldIdx < minValidIdx || (oldAlias && !isAlias)) {
                paramDirVals_[idx] = packed;
            }
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

void EffectRegistry::param_dir_index_option(u16 schemaId, u16 paramIdx, u16 paramBegin) noexcept {
    const EffectOption& o = params_[paramIdx];
    if (o.kind == static_cast<u8>(ParamKind::Group)) {
        param_dir_insert(schemaId, 0xFEu, o.nameHash, paramIdx, false, paramBegin);
        if (o.uniformHash != o.nameHash) {
            param_dir_insert(schemaId, 0xFEu, o.uniformHash, paramIdx, false, paramBegin);
        }
        return;
    }
    param_dir_insert(schemaId, o.groupId, o.nameHash, paramIdx, false, paramBegin);
    if (o.uniformHash != o.nameHash) {
        param_dir_insert(schemaId, o.groupId, o.uniformHash, paramIdx, false, paramBegin);
    }
    if (o.groupId != 0xFFu) {
        param_dir_insert(schemaId, 0xFDu, o.uniformHash, paramIdx, false, paramBegin);
    }
}

void EffectRegistry::param_dir_index_alias(u16 schemaId, u32 aliasHash, u16 paramIdx, u16 paramBegin) noexcept {
    if (aliasHash == 0u || paramIdx >= paramUsed_) return;
    const EffectOption& o = params_[paramIdx];
    if (o.kind == static_cast<u8>(ParamKind::Group)) {
        param_dir_insert(schemaId, 0xFEu, aliasHash, paramIdx, true, paramBegin);
        return;
    }
    param_dir_insert(schemaId, o.groupId, aliasHash, paramIdx, true, paramBegin);
    if (o.groupId != 0xFFu) {
        param_dir_insert(schemaId, 0xFDu, aliasHash, paramIdx, true, paramBegin);
    }
}

const EffectOption* EffectRegistry::param_dir_find(
    u16 schemaId, u8 bucket, u32 keyHash, u16 paramBegin, u16 paramEnd
) const noexcept {
    const u64 tag  = param_dir_tag(schemaId, bucket, keyHash);
    const u32 mask = paramDirMask_;
    u32 idx = param_dir_slot(tag, mask);
    for (u32 p = 0u; p <= mask; ++p) {
        const u64 cur = paramDirKeys_[idx];
        if (cur == 0ULL) return nullptr;
        if (cur == tag) {
            const u16 pIdx = static_cast<u16>((paramDirVals_[idx] & 0x3FFFu) - 1u);
            return (pIdx >= paramBegin && pIdx < paramEnd) ? &params_[pIdx] : nullptr;
        }
        idx = (idx + 1u) & mask;
    }
    return nullptr;
}

void EffectRegistry::bind_param_alias(u16 schemaId, u32 canonKeyHash, u32 aliasHash) noexcept {
    if (schemaId == 0u || schemaId > schemaCount_ || canonKeyHash == 0u || aliasHash == 0u) return;
    const EffectOption* o = find_option(schemaId, canonKeyHash);
    if (!o) o = find_group(schemaId, canonKeyHash);
    if (!o) return;
    const u16 pIdx = static_cast<u16>(o - params_.data());
    param_dir_index_alias(schemaId, aliasHash, pIdx, schemas_[schemaId].paramBegin);
}

void EffectRegistry::dir_insert(u32 hash, u16 schemaId) noexcept {
    if (hash == 0u || schemaId == 0u) return;
    u32 idx = hash & 1023u;
    for (u32 p = 0u; p < 1024u; ++p) {
        const u32 cur = static_cast<u32>((*dir_)[idx]);
        if (cur == 0u || cur == hash) {
            (*dir_)[idx] = (static_cast<u64>(schemaId) << 32) | static_cast<u64>(hash);
            return;
        }
        idx = (idx + 1u) & 1023u;
    }
}

void EffectRegistry::bind_alias(u16 schemaId, u32 aliasHash) noexcept {
    if (schemaId == 0u || schemaId > schemaCount_ || aliasHash == 0u) return;
    if (schemas_[schemaId].aliasHash == 0u) {
        schemas_[schemaId].aliasHash = aliasHash;
    }
    dir_insert(aliasHash, schemaId);
}

u16 EffectRegistry::find_by_hash(u32 canonHash) const noexcept {
    if (canonHash == 0u) return 0u;
    u32 idx = canonHash & 1023u;
    for (u32 p = 0u; p < 1024u; ++p) {
        const u64 word = (*dir_)[idx];
        const u32 cur = static_cast<u32>(word);
        if (cur == 0u) return 0u;
        if (cur == canonHash) return static_cast<u16>(word >> 32);
        idx = (idx + 1u) & 1023u;
    }
    return 0u;
}

u32 EffectRegistry::alloc_name(const char* s, u32 len) noexcept {
    if (!s || len == 0u || nameUsed_ + len + 1u > MAX_NAME_POOL_BYTES) return 0u;
    if (nameUsed_ + len + 1u > namePool_.capacity()) [[unlikely]] {
        namePool_.ensure_zeroed(nameUsed_ + len + 1u);
    }
    const u32 off = nameUsed_;
    std::memcpy(namePool_.data() + off, s, len);
    namePool_[off + len] = '\0';
    nameUsed_ += len + 1u;
    return off;
}

u16 EffectRegistry::register_glsl(
    StringSpan canonicalName,
    u32 aliasHash,
    const char* glslSource,
    u32 glslLen,
    const DefaultOverride* defaults,
    u32 defaultCount
) noexcept {
    if (canonicalName.empty() || !glslSource || glslLen == 0u) return 0u;

    const u32 effectHash = fnv1a_canon_span(canonicalName);
    const u32 srcHash    = fnv1a_lower_n(glslSource, glslLen);

    // Load-Once Fast Hit: if exact same effect & source is already registered, return immediately!
    const u16 existingId = find_by_hash(effectHash);
    if (existingId != 0u && schemas_[existingId].sourceHash == srcHash) {
        if (aliasHash != 0u) bind_alias(existingId, aliasHash);
        return existingId;
    }

    u16 schemaId = existingId;
    if (schemaId == 0u) {
        if (schemaCount_ + 1u >= MAX_SCHEMAS) return 0u;
        schemaId = static_cast<u16>(++schemaCount_);
    }

    // 1. Optional //@fx & //@param directives from header comments + detect //@pass multi-pass shaders
    i32 explicitAbi = -1; // -1=auto, 0=UV, 1=SAMPLE, 2=COLOR, 3=GEOM
    u64 explicitDom = 0ULL;
    u64 explicitAux = 0ULL;
    u8  explicitShape = effect_algebra::SHAPE_FULL;
    bool explicitProjective = false;
    bool explicitParallel   = false;
    bool explicitScalarsFirst = false;
    i32  explicitFreqTier   = -1; // -1=auto from algebraWord, 0=sharp, 1=mid, 2=low, 3=temporal
    u32 headerAliasHash = 0u;
    MultiArray<ParsedMetaParam, 64> metaParams{};
    u32 metaParamCount = 0u;
    bool hasPassDirectives = false;
    {
        u32 p = 0u;
        while (p < glslLen) {
            u32 ls = p;
            while (p < glslLen && glslSource[p] != '\n') ++p;
            u32 le = p;
            if (p < glslLen && glslSource[p] == '\n') ++p;
            u32 t = ls;
            while (t < le && is_space(glslSource[t])) ++t;
            u32 e = le;
            while (e > t && is_space(glslSource[e - 1u])) --e;
            const u32 rem = e - t;
            if (rem == 0u) continue;
            const char* d = glslSource + t;

            if (starts_with_n(d, rem, "//@pass ")) {
                hasPassDirectives = true;
                break;
            }
            if (starts_with_n(d, rem, "#ifdef FRAGMENT")) break;

            if (starts_with_n(d, rem, "//@fx")) {
                if (str_ieq_contains(d, rem, "abi=UV"))          explicitAbi = 0;
                else if (str_ieq_contains(d, rem, "abi=SAMPLE")) explicitAbi = 1;
                else if (str_ieq_contains(d, rem, "abi=COLOR"))  explicitAbi = 2;
                else if (str_ieq_contains(d, rem, "abi=GEOM"))   explicitAbi = 3;
                if (str_ieq_contains(d, rem, "D1"))              explicitDom |= effect_algebra::DOM_D1_BOUNDED;
                if (str_ieq_contains(d, rem, "D2"))              explicitDom |= effect_algebra::DOM_D2_HALO;
                if (str_ieq_contains(d, rem, "D3"))              explicitDom |= effect_algebra::DOM_D3_SPARSE;
                if (str_ieq_contains(d, rem, "D4"))              explicitDom |= effect_algebra::DOM_D4_MULTISCALE;
                if (str_ieq_contains(d, rem, "D5"))              explicitDom |= effect_algebra::DOM_D5_TEMPORAL;
                if (str_ieq_contains(d, rem, "aux=NOISE"))       explicitAux |= effect_algebra::AUX_NOISE_ATLAS;
                if (str_ieq_contains(d, rem, "aux=MIP"))         explicitAux |= effect_algebra::AUX_MIP_PYRAMID;
                if (str_ieq_contains(d, rem, "aux=FFT"))         explicitAux |= effect_algebra::AUX_AUDIO_FFT;
                if (str_ieq_contains(d, rem, "aux=PREV"))        explicitAux |= effect_algebra::AUX_HISTORY_RING;
                if (str_ieq_contains(d, rem, "shape=DISK"))      explicitShape = effect_algebra::SHAPE_RADIAL_DISK;
                else if (str_ieq_contains(d, rem, "shape=STRIP")) explicitShape = effect_algebra::SHAPE_SCAN_STRIP;
                else if (str_ieq_contains(d, rem, "shape=BORDER")) explicitShape = effect_algebra::SHAPE_BORDER_RING;
                if (str_ieq_contains(d, rem, "projective"))      explicitProjective = true;
                if (str_ieq_contains(d, rem, "parallel"))        explicitParallel   = true;
                if (str_ieq_contains(d, rem, "scalars_first"))   explicitScalarsFirst = true;
                if (str_ieq_contains(d, rem, "tier=sharp"))         explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_FULL_SHARP);
                else if (str_ieq_contains(d, rem, "tier=mid"))      explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_MID_FREQ);
                else if (str_ieq_contains(d, rem, "tier=low"))      explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_LOW_FREQ);
                else if (str_ieq_contains(d, rem, "tier=temporal")) explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_TEMPORAL_SLOW);

                // Optional `alias=<name>`
                for (u32 k = 5u; k + 6u < rem; ++k) {
                    if (is_space(d[k - 1u]) && starts_with_n(d + k, rem - k, "alias=")) {
                        u32 as = k + 6u;
                        u32 ae = as;
                        while (ae < rem && !is_space(d[ae]) && d[ae] != ',') ++ae;
                        if (ae > as) headerAliasHash = fnv1a_canon_n(d + as, ae - as);
                        break;
                    }
                }
                continue;
            }

            if (starts_with_n(d, rem, "//@tier") || starts_with_n(d, rem, "// @tier")) {
                if (str_ieq_contains(d, rem, "sharp"))         explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_FULL_SHARP);
                else if (str_ieq_contains(d, rem, "mid"))      explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_MID_FREQ);
                else if (str_ieq_contains(d, rem, "low"))      explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_LOW_FREQ);
                else if (str_ieq_contains(d, rem, "temporal")) explicitFreqTier = static_cast<i32>(effect_algebra::FREQ_TIER_TEMPORAL_SLOW);
                continue;
            }

            if (starts_with_n(d, rem, "//@param ") && metaParamCount < 64u) {
                u32 q = 9u;
                auto next_ws_tok = [&](const char*& ts, u32& tl) -> bool {
                    while (q < rem && is_space(d[q])) ++q;
                    if (q >= rem) return false;
                    ts = d + q;
                    const u32 s = q;
                    while (q < rem && !is_space(d[q])) ++q;
                    tl = q - s;
                    return tl > 0u;
                };
                const char* pName = nullptr; u32 pNameLen = 0u;
                const char* pType = nullptr; u32 pTypeLen = 0u;
                if (!next_ws_tok(pName, pNameLen) || !next_ws_tok(pType, pTypeLen)) continue;
                // Skip dotted group sub-params (e.g. static1.amount -> handled by RainCfg/inlines)
                bool isDotted = false;
                for (u32 ci = 0u; ci < pNameLen; ++ci) {
                    if (pName[ci] == '.') { isDotted = true; break; }
                }
                if (isDotted) continue;

                ParamKind pk = ParamKind::Float;
                u8 comps = 1u;
                bool isSmp = false, isCube = false;
                if (starts_with_n(pType, pTypeLen, "enum")) {
                    pk = ParamKind::Int; comps = 1u;
                } else if (!parse_glsl_type(pType, pTypeLen, pk, comps, isSmp, isCube) || isSmp) {
                    continue;
                }

                ParsedMetaParam mp{};
                mp.name       = pName;
                mp.nameLen    = pNameLen;
                mp.nameHash   = fnv1a_canon_n(pName, pNameLen);
                mp.aliasHash  = 0u;
                mp.kind       = pk;
                mp.compCount  = comps;
                mp.hasDefault = false;
                mp.defVals[0] = mp.defVals[1] = mp.defVals[2] = mp.defVals[3] = 0.0f;

                const char* attr = nullptr; u32 attrLen = 0u;
                while (next_ws_tok(attr, attrLen)) {
                    if (starts_with_n(attr, attrLen, "default=")) {
                        const char* vs = attr + 8u;
                        const u32 vl = attrLen - 8u;
                        u32 cIdx = 0u;
                        u32 posV = 0u;
                        while (posV < vl && cIdx < 4u) {
                            const u32 segS = posV;
                            while (posV < vl && vs[posV] != ',') ++posV;
                            float fv = 0.0f;
                            if (parse_f32_span(vs + segS, posV - segS, fv)) {
                                mp.defVals[cIdx++] = fv;
                                mp.hasDefault = true;
                            }
                            if (posV < vl && vs[posV] == ',') ++posV;
                        }
                    } else if (starts_with_n(attr, attrLen, "alias=")) {
                        const char* as = attr + 6u;
                        const u32 al = attrLen - 6u;
                        if (al > 0u) mp.aliasHash = fnv1a_canon_n(as, al);
                    }
                }
                metaParams[metaParamCount++] = mp;
            }
        }
    }

    // 1b. MULTI-PASS //@pass SHADER REGISTRATION PATH (Legacy disk //@pass fallback)
    if (hasPassDirectives) {
        MultiArray<ParsedUniform, 96> mpUniforms{};
        u32 mpUniformCount = 0u;
        for (u32 i = 0u; i < metaParamCount && mpUniformCount < 96u; ++i) {
            mpUniforms[mpUniformCount++] = ParsedUniform{
                metaParams[i].name, metaParams[i].nameLen,
                metaParams[i].kind, metaParams[i].compCount, 0u, 0u
            };
        }

        MultiArray<u8, 24> laneMask{};
        laneMask.fill(0u);
        u32 maxRegUsed = 0u;
        auto alloc_lanes_mp = [&](u8 comps) noexcept -> u16 {
            if (comps == 4u) {
                for (u32 v = 0u; v < 23u; ++v) {
                    if (laneMask[v] == 0u) {
                        laneMask[v] = 0x0Fu;
                        const u32 r = v * 4u;
                        if (r + 4u > maxRegUsed) maxRegUsed = r + 4u;
                        return static_cast<u16>(r);
                    }
                }
            } else if (comps == 3u) {
                for (u32 v = 0u; v < 23u; ++v) {
                    if ((laneMask[v] & 0x07u) == 0u) {
                        laneMask[v] |= 0x07u;
                        const u32 r = v * 4u;
                        if (r + 3u > maxRegUsed) maxRegUsed = r + 3u;
                        return static_cast<u16>(r);
                    }
                }
            } else if (comps == 2u) {
                for (u32 v = 0u; v < 23u; ++v) {
                    if ((laneMask[v] & 0x03u) == 0u) {
                        laneMask[v] |= 0x03u;
                        const u32 r = v * 4u;
                        if (r + 2u > maxRegUsed) maxRegUsed = r + 2u;
                        return static_cast<u16>(r);
                    }
                    if ((laneMask[v] & 0x0Cu) == 0u) {
                        laneMask[v] |= 0x0Cu;
                        const u32 r = v * 4u + 2u;
                        if (r + 2u > maxRegUsed) maxRegUsed = r + 2u;
                        return static_cast<u16>(r);
                    }
                }
            } else {
                for (u32 v = 0u; v < 23u; ++v) {
                    for (u32 b = 0u; b < 4u; ++b) {
                        if ((laneMask[v] & (1u << b)) == 0u) {
                            laneMask[v] |= static_cast<u8>(1u << b);
                            const u32 r = v * 4u + b;
                            if (r + 1u > maxRegUsed) maxRegUsed = r + 1u;
                            return static_cast<u16>(r);
                        }
                    }
                }
            }
            return 0xFFFFu;
        };

        for (u8 targetC = 4u; targetC >= 1u; --targetC) {
            for (u32 i = 0u; i < mpUniformCount; ++i) {
                if (mpUniforms[i].compCount == targetC) {
                    mpUniforms[i].regOff = alloc_lanes_mp(targetC);
                }
            }
        }

        const u8 floatCount = static_cast<u8>((maxRegUsed + 3u) & ~3u);
        const u8 tapeVec4Count = static_cast<u8>(1u + (floatCount >> 2));
        if (paramUsed_ + mpUniformCount > MAX_TOTAL_PARAMS ||
            defaultUsed_ + floatCount > MAX_DEFAULT_FLOATS) {
            return 0u;
        }
        if (schemaId >= schemas_.capacity()) [[unlikely]] schemas_.ensure_zeroed(schemaId + 1u);
        if (mpUniformCount > 0u && paramUsed_ + mpUniformCount > params_.capacity()) [[unlikely]] {
            params_.ensure_zeroed(paramUsed_ + mpUniformCount);
        }
        if (floatCount > 0u && defaultUsed_ + floatCount > defaultRegs_.capacity()) [[unlikely]] {
            defaultRegs_.ensure_zeroed(defaultUsed_ + floatCount);
        }

        const u16 paramBegin = static_cast<u16>(paramUsed_);
        const u32 defRegOff  = defaultUsed_;
        if (floatCount > 0u) {
            std::memset(defaultRegs_.data() + defRegOff, 0, static_cast<usize>(floatCount) * sizeof(float));
            defaultUsed_ += floatCount;
        }

        u8 gateRegIdx = 0xFFu;
        u16 storedParams = 0u;
        for (u32 i = 0u; i < mpUniformCount; ++i) {
            const ParsedUniform& pu = mpUniforms[i];
            if (pu.regOff == 0xFFFFu) continue;
            const u32 pHash = fnv1a_canon_n(pu.name, pu.nameLen);
            const u32 nOff  = alloc_name(pu.name, pu.nameLen);
            const u16 pSlotIdx = static_cast<u16>(paramUsed_);
            params_[paramUsed_++] = EffectOption{
                pHash, pHash, nOff, pu.regOff, 0u, -1e30f, 1e30f,
                static_cast<u8>(pu.kind), pu.compCount, 0xFFu, 0xFFu, 0u, 0u, static_cast<u8>(storedParams)
            };
            param_dir_index_option(schemaId, pSlotIdx, paramBegin);
            ++storedParams;

            if (pu.regOff + pu.compCount <= floatCount) {
                assign_smart_default(pu, defaultRegs_.data() + defRegOff + pu.regOff);
                if (metaParams[i].hasDefault) {
                    for (u8 c = 0u; c < pu.compCount && c < 4u; ++c) {
                        defaultRegs_[defRegOff + pu.regOff + c] = metaParams[i].defVals[c];
                    }
                }
                for (u32 d = 0u; d < defaultCount; ++d) {
                    if (defaults && (defaults[d].nameHash == pHash ||
                        (metaParams[i].aliasHash != 0u && defaults[d].nameHash == metaParams[i].aliasHash))) {
                        const u8 cpy = (defaults[d].compCount < pu.compCount) ? defaults[d].compCount : pu.compCount;
                        for (u8 c = 0u; c < cpy; ++c) {
                            defaultRegs_[defRegOff + pu.regOff + c] = defaults[d].v[c];
                        }
                        break;
                    }
                }
            }
            if (metaParams[i].aliasHash != 0u && metaParams[i].aliasHash != pHash) {
                param_dir_index_alias(schemaId, metaParams[i].aliasHash, pSlotIdx, paramBegin);
            }
            if (gateRegIdx == 0xFFu && pu.compCount == 1u && pu.kind == ParamKind::Float &&
                (str_ieq_contains(pu.name, pu.nameLen, "intensity") ||
                 str_ieq_contains(pu.name, pu.nameLen, "strength"))) {
                gateRegIdx = static_cast<u8>(pu.regOff);
            }
        }

        // Extract every `//@pass <passName>` section verbatim into glslPool_
        const u16 passBegin = static_cast<u16>(passUsed_);
        u8 storedPasses = 0u;
        {
            u32 pos = 0u;
            bool inPass = false;
            u32 curPassNameHash = 0u;
            u32 curPassBodyStart = 0u;

            auto flush_pass = [&](u32 bodyEnd) noexcept {
                if (!inPass || bodyEnd <= curPassBodyStart) return;
                u32 bs = curPassBodyStart;
                u32 be = bodyEnd;
                while (bs < be && is_space(glslSource[bs])) ++bs;
                while (be > bs && is_space(glslSource[be - 1u])) --be;
                const u32 blen = be - bs;
                if (blen == 0u || glslUsed_ + blen + 1u > MAX_GLSL_POOL_BYTES) return;
                if (glslUsed_ + blen + 1u > glslPool_.capacity()) [[unlikely]] {
                    glslPool_.ensure_zeroed(glslUsed_ + blen + 1u);
                }
                const u32 dstOff = glslUsed_;
                std::memcpy(glslPool_.data() + dstOff, glslSource + bs, blen);
                glslPool_[dstOff + blen] = '\0';
                glslUsed_ += blen + 1u;

                if (passUsed_ + 1u > passes_.capacity()) [[unlikely]] {
                    passes_.ensure_zeroed(passUsed_ + 1u);
                }
                passes_[passUsed_++] = {{ curPassNameHash, dstOff, blen, static_cast<u32>(schemaId) }};
                ++storedPasses;
            };

            while (pos < glslLen) {
                const u32 ls = pos;
                while (pos < glslLen && glslSource[pos] != '\n') ++pos;
                const u32 le = pos;
                if (pos < glslLen && glslSource[pos] == '\n') ++pos;

                u32 t = ls;
                while (t < le && is_space(glslSource[t])) ++t;
                if (starts_with_n(glslSource + t, le - t, "//@pass ")) {
                    flush_pass(ls);
                    u32 ns = t + 8u;
                    while (ns < le && is_space(glslSource[ns])) ++ns;
                    u32 ne = ns;
                    while (ne < le && !is_space(glslSource[ne])) ++ne;
                    if (ne > ns) {
                        curPassNameHash = fnv1a_canon_n(glslSource + ns, ne - ns);
                        curPassBodyStart = pos;
                        inPass = true;
                    } else {
                        inPass = false;
                    }
                }
            }
            flush_pass(glslLen);
        }
        if (storedPasses == 0u) return 0u;

        const u64 domBits = (explicitDom != 0ULL) ? explicitDom
                          : (effect_algebra::DOM_D2_HALO | effect_algebra::DOM_D4_MULTISCALE);
        const u64 traitBits = (gateRegIdx != 0xFFu) ? effect_algebra::TRAIT_IDENTITY_GATE : 0ULL;
        const u64 algWord = effect_algebra::pack_algebra_word(
            effect_algebra::ABI_GEOM, domBits, traitBits, explicitAux,
            0xFFu, gateRegIdx, 64u, explicitShape,
            effect_algebra::KERNEL_ORD_EXTERNAL
        );

        const u32 schemaNameOff = alloc_name(canonicalName.data, canonicalName.length);

        EffectSchema& sc = schemas_[schemaId];
        sc = EffectSchema{};
        sc.algebraWord    = algWord;
        sc.effectHash     = effectHash;
        sc.aliasHash      = (aliasHash != 0u) ? aliasHash : headerAliasHash;
        sc.defaultRegOff  = defRegOff;
        sc.glslFnOff      = passes_[passBegin][1];
        sc.glslFnLen      = 0u; // Multi-pass: passes live in passes_[passBegin .. passBegin+passCount)
        sc.nameOff        = schemaNameOff;
        sc.schemaId       = schemaId;
        sc.paramBegin     = paramBegin;
        sc.paramCount     = storedParams;
        sc.floatCount     = floatCount;
        sc.tapeVec4Count  = tapeVec4Count;
        sc.abiStage       = 3u; // ABI_GEOM
        sc.flags          = static_cast<u8>(
            SCHEMA_FLAG_LOADED | SCHEMA_FLAG_MULTI_PASS |
            ((domBits & effect_algebra::DOM_D5_TEMPORAL) ? SCHEMA_FLAG_HAS_TIME : 0u)
        );
        sc.gateRegIdx     = gateRegIdx;
        sc.boundedRegIdx  = 0xFFu;
        sc.sourceHash     = srcHash;
        sc.auxSamplerMask = static_cast<u32>(effect_algebra::aux_bits(algWord));
        sc.set_freq_tier((explicitFreqTier >= 0)
            ? static_cast<u8>(explicitFreqTier)
            : effect_algebra::derive_freq_tier(algWord, 3u));
        sc.passBegin      = passBegin;
        sc.passCount      = storedPasses;
        sc.graphId        = 0u;
        sc.stageMeta      = 0xFFFFFFFFu;
        sc.schemaRevision = generation_ + 1u;

        dir_insert(effectHash, schemaId);
        if (aliasHash != 0u) dir_insert(aliasHash, schemaId);
        if (headerAliasHash != 0u) dir_insert(headerAliasHash, schemaId);
        ++generation_;
        return schemaId;
    }

    // 2. Extract #ifdef FRAGMENT block
    const RawSlice frag = extract_fragment_section(glslSource, glslLen);
    if (frag.size() == 0u) return 0u;

    // 3. Locate `void main()` (or `vec2 fx_main` / `vec4 fx_main`)
    u32 mainDeclPos = static_cast<u32>(frag.size());
    u32 mainOpenBrace = static_cast<u32>(frag.size());
    u32 mainCloseBrace = static_cast<u32>(frag.size());
    bool isCustomFxMain = false;
    {
        for (u32 i = 0u; i + 4u < frag.size(); ++i) {
            if (!is_ident_start(frag.data()[i])) continue;
            if (i > 0u && is_ident_char(frag.data()[i - 1u])) continue;
            const u32 ts = i;
            while (i < frag.size() && is_ident_char(frag.data()[i])) ++i;
            const u32 tl = i - ts;
            if (str_eq_n(frag.data() + ts, tl, "main") || str_eq_n(frag.data() + ts, tl, "fx_main")) {
                u32 p = i;
                while (p < frag.size() && is_space(frag.data()[p])) ++p;
                if (p < frag.size() && frag.data()[p] == '(') {
                    // Find matching ')'
                    i32 par = 1;
                    ++p;
                    while (p < frag.size() && par > 0) {
                        if (frag.data()[p] == '(') ++par;
                        else if (frag.data()[p] == ')') --par;
                        ++p;
                    }
                    while (p < frag.size() && is_space(frag.data()[p])) ++p;
                    if (p < frag.size() && frag.data()[p] == '{') {
                        // Walk back to start of line containing return type
                        u32 ls = ts;
                        while (ls > 0u && frag.data()[ls - 1u] != '\n') --ls;
                        mainDeclPos = ls;
                        mainOpenBrace = p;
                        isCustomFxMain = str_eq_n(frag.data() + ts, tl, "fx_main");
                        // Find matching '}'
                        i32 depth = 1;
                        u32 q = p + 1u;
                        while (q < frag.size() && depth > 0) {
                            if (frag.data()[q] == '/' && q + 1u < frag.size() && frag.data()[q + 1u] == '/') {
                                while (q < frag.size() && frag.data()[q] != '\n') ++q;
                                continue;
                            }
                            if (frag.data()[q] == '{') ++depth;
                            else if (frag.data()[q] == '}') {
                                --depth;
                                if (depth == 0) { mainCloseBrace = q; break; }
                            }
                            ++q;
                        }
                        break;
                    }
                }
            }
        }
    }
    if (mainOpenBrace >= mainCloseBrace || mainCloseBrace >= frag.size()) return 0u;

    // 4. Parse preamble (before mainDeclPos): uniforms, samplers, global scratch vars
    MultiArray<ParsedUniform, 96>   uniforms{};
    u32                             uniformCount = 0u;
    MultiArray<ParsedSampler, 16>   samplers{};
    u32                             samplerCount = 0u;
    MultiArray<ParsedGlobalVar, 128> globals{};
    u32                             globalCount = 0u;
    MultiArray<ParsedVarying, 16>   varyings{};
    u32                             varyingCount = 0u;

    bool hasSystemTimeUniform = false;
    bool hasAuxTexSampler     = false;
    bool declaredTexcoord0    = false;

    {
        u32 pos = 0u;
        i32 skipFnBrace = 0;
        while (pos < mainDeclPos) {
            const u32 ls = pos;
            while (pos < mainDeclPos && frag.data()[pos] != '\n') ++pos;
            const u32 le = pos;
            if (pos < mainDeclPos && frag.data()[pos] == '\n') ++pos;

            u32 t = ls;
            while (t < le && is_space(frag.data()[t])) ++t;
            u32 e = le;
            while (e > t && is_space(frag.data()[e - 1u])) --e;
            const u32 rem = e - t;
            if (rem == 0u) continue;
            const char* line = frag.data() + t;

            // Skip helper functions like `int op_not(...) { ... }` (already provided globally in kGlslHeader!)
            if (skipFnBrace > 0) {
                for (u32 k = 0u; k < rem; ++k) {
                    if (line[k] == '{') ++skipFnBrace;
                    else if (line[k] == '}') --skipFnBrace;
                }
                continue;
            }

            if (line[0] == '#' || (rem >= 2u && line[0] == '/' && line[1] == '/')) continue;
            if (starts_with_n(line, rem, "precision ") || starts_with_n(line, rem, "out ")) continue;
            if (starts_with_n(line, rem, "in ")) {
                // Capture fragment inputs (`in highp vec2/vec3/vec4 vs_TEXCOORD0;`, `vs_COLOR0`, etc.)
                u32 pIn = 3u;
                auto next_in_tok = [&](const char*& tOut, u32& lOut) -> bool {
                    while (pIn < rem && is_space(line[pIn])) ++pIn;
                    if (pIn >= rem || !is_ident_start(line[pIn])) return false;
                    tOut = line + pIn;
                    u32 s = pIn;
                    while (pIn < rem && is_ident_char(line[pIn])) ++pIn;
                    lOut = pIn - s;
                    return true;
                };
                const char* tTyp = nullptr; u32 lTyp = 0u;
                while (next_in_tok(tTyp, lTyp)) {
                    if (str_eq_n(tTyp, lTyp, "highp") || str_eq_n(tTyp, lTyp, "mediump") ||
                        str_eq_n(tTyp, lTyp, "lowp")  || str_eq_n(tTyp, lTyp, "flat") ||
                        str_eq_n(tTyp, lTyp, "smooth") || str_eq_n(tTyp, lTyp, "centroid")) {
                        continue;
                    }
                    break;
                }
                u8 vComps = 0u;
                if (tTyp) {
                    if (str_eq_n(tTyp, lTyp, "float")) vComps = 1u;
                    else if (str_eq_n(tTyp, lTyp, "vec2")) vComps = 2u;
                    else if (str_eq_n(tTyp, lTyp, "vec3")) vComps = 3u;
                    else if (str_eq_n(tTyp, lTyp, "vec4")) vComps = 4u;
                }
                const char* tVar = nullptr; u32 lVar = 0u;
                if (vComps > 0u && next_in_tok(tVar, lVar) && varyingCount < 16u) {
                    if (str_eq_n(tVar, lVar, "vs_TEXCOORD0")) declaredTexcoord0 = true;
                    const bool isCol = str_ieq_contains(tVar, lVar, "COLOR");
                    varyings[varyingCount++] = ParsedVarying{ tVar, lVar, vComps, isCol };
                }
                continue;
            }

            // Skip layout(...) out ...
            if (starts_with_n(line, rem, "layout")) {
                bool isOut = str_ieq_contains(line, rem, " out ");
                if (isOut) continue;
            }

            // Detect uniform line (may start with UNITY_LOCATION(...) or layout(...))
            u32 uPos = 0u;
            bool isUniform = false;
            for (u32 k = 0u; k + 7u <= rem; ++k) {
                if ((k == 0u || !is_ident_char(line[k - 1u])) &&
                    starts_with_n(line + k, rem - k, "uniform") &&
                    (k + 7u < rem && is_space(line[k + 7u]))) {
                    isUniform = true;
                    uPos = k + 7u;
                    break;
                }
            }

            if (isUniform) {
                auto next_tok = [&](u32& cur, const char*& outTok, u32& outLen) -> bool {
                    while (cur < rem && is_space(line[cur])) ++cur;
                    if (cur >= rem || !is_ident_start(line[cur])) return false;
                    outTok = line + cur;
                    u32 s = cur;
                    while (cur < rem && is_ident_char(line[cur])) ++cur;
                    outLen = cur - s;
                    return true;
                };
                const char* tok = nullptr;
                u32 tokLen = 0u;
                while (next_tok(uPos, tok, tokLen)) {
                    if (str_eq_n(tok, tokLen, "highp") || str_eq_n(tok, tokLen, "mediump") ||
                        str_eq_n(tok, tokLen, "lowp")  || str_eq_n(tok, tokLen, "UNITY_UNIFORM")) {
                        continue;
                    }
                    break;
                }
                ParamKind pk = ParamKind::Float;
                u8 comps = 1u;
                bool isSampler = false;
                bool isCube = false;
                if (!tok || !parse_glsl_type(tok, tokLen, pk, comps, isSampler, isCube)) continue;

                const char* nameTok = nullptr;
                u32 nameLen = 0u;
                if (!next_tok(uPos, nameTok, nameLen)) continue;

                // Optional array [N]
                u16 arrayLen = 0u;
                while (uPos < rem && is_space(line[uPos])) ++uPos;
                if (uPos < rem && line[uPos] == '[') {
                    ++uPos;
                    while (uPos < rem && line[uPos] >= '0' && line[uPos] <= '9') {
                        arrayLen = static_cast<u16>(arrayLen * 10u + static_cast<u16>(line[uPos] - '0'));
                        ++uPos;
                    }
                }

                if (isSampler) {
                    if (samplerCount < 16u) {
                        const bool isSrc  = is_primary_source_sampler(nameTok, nameLen);
                        const bool isMask = str_eq_n(nameTok, nameLen, "_Mask");
                        samplers[samplerCount++] = ParsedSampler{ nameTok, nameLen, isSrc, isMask, isCube };
                        if (!isSrc && !isMask && !isCube) hasAuxTexSampler = true;
                    }
                    continue;
                }
                if (is_system_uniform(nameTok, nameLen)) {
                    if (str_eq_n(nameTok, nameLen, "_cur_time") || str_eq_n(nameTok, nameLen, "_prev_time")) {
                        hasSystemTimeUniform = true;
                    }
                    continue;
                }
                if (uniformCount < 96u) {
                    uniforms[uniformCount++] = ParsedUniform{ nameTok, nameLen, pk, comps, arrayLen, 0u };
                }
                continue;
            }

            // Detect helper function definition before main() (e.g. `int op_not(int value) {`)
            bool hasOpenParen = false;
            bool hasSemi = false;
            for (u32 k = 0u; k < rem; ++k) {
                if (line[k] == '(') hasOpenParen = true;
                if (line[k] == ';') hasSemi = true;
            }
            if (hasOpenParen && !hasSemi) {
                for (u32 k = 0u; k < rem; ++k) {
                    if (line[k] == '{') ++skipFnBrace;
                    else if (line[k] == '}') --skipFnBrace;
                }
                if (skipFnBrace == 0) skipFnBrace = 1; // opening '{' on next line
                continue;
            }

            // Collect global scratch variable declarations (`vec4 u_xlat0;`, `bool u_xlatb1;`, ...)
            if (hasSemi && !hasOpenParen && globalCount < 128u) {
                u32 k = 0u;
                const char* t0 = line;
                while (k < rem && is_ident_char(line[k])) ++k;
                if (str_eq_n(t0, k, "highp") || str_eq_n(t0, k, "mediump") || str_eq_n(t0, k, "lowp")) {
                    while (k < rem && is_space(line[k])) ++k;
                    t0 = line + k;
                    u32 ks = k;
                    while (k < rem && is_ident_char(line[k])) ++k;
                    k -= ks;
                }
                if (is_glsl_var_type(t0, k)) {
                    globals[globalCount++] = ParsedGlobalVar{ line, rem };
                }
            }
        }
    }

    // 5. Deterministic std140 vec4 Bin-Packing (ZERO split vec2/vec3, ZERO wasted lanes!)
    //    Lane occupancy bitmap per vec4 slot (up to 23 vec4s = 92 floats)
    MultiArray<u8, 24> laneMask{};
    laneMask.fill(0u);
    u32 maxRegUsed = 0u;

    auto alloc_lanes = [&](u8 comps) noexcept -> u16 {
        if (comps == 4u) {
            for (u32 v = 0u; v < 23u; ++v) {
                if (laneMask[v] == 0u) {
                    laneMask[v] = 0x0Fu;
                    const u32 r = v * 4u;
                    if (r + 4u > maxRegUsed) maxRegUsed = r + 4u;
                    return static_cast<u16>(r);
                }
            }
        } else if (comps == 3u) {
            for (u32 v = 0u; v < 23u; ++v) {
                if ((laneMask[v] & 0x07u) == 0u) {
                    laneMask[v] |= 0x07u;
                    const u32 r = v * 4u;
                    if (r + 3u > maxRegUsed) maxRegUsed = r + 3u;
                    return static_cast<u16>(r);
                }
            }
        } else if (comps == 2u) {
            for (u32 v = 0u; v < 23u; ++v) {
                if ((laneMask[v] & 0x03u) == 0u) {
                    laneMask[v] |= 0x03u;
                    const u32 r = v * 4u;
                    if (r + 2u > maxRegUsed) maxRegUsed = r + 2u;
                    return static_cast<u16>(r);
                }
                if ((laneMask[v] & 0x0Cu) == 0u) {
                    laneMask[v] |= 0x0Cu;
                    const u32 r = v * 4u + 2u;
                    if (r + 2u > maxRegUsed) maxRegUsed = r + 2u;
                    return static_cast<u16>(r);
                }
            }
        } else {
            for (u32 v = 0u; v < 23u; ++v) {
                for (u32 b = 0u; b < 4u; ++b) {
                    if ((laneMask[v] & (1u << b)) == 0u) {
                        laneMask[v] |= static_cast<u8>(1u << b);
                        const u32 r = v * 4u + b;
                        if (r + 1u > maxRegUsed) maxRegUsed = r + 1u;
                        return static_cast<u16>(r);
                    }
                }
            }
        }
        return 0xFFFFu;
    };

    if (explicitScalarsFirst) {
        // Zero-waste scalar-quartet-first packing (opt-in via `//@fx ... scalars_first`) so
        // shaders with >16 total floats keep ALL keyframable scalar controls inside regOff 0..15.
        u32 scalarTotal = 0u;
        for (u32 i = 0u; i < uniformCount; ++i) {
            if (uniforms[i].arrayLen == 0u && uniforms[i].compCount == 1u) ++scalarTotal;
        }
        const u32 scalarQuartetLimit = scalarTotal & ~3u;
        u32 scalarPacked = 0u;
        for (u32 i = 0u; i < uniformCount && scalarPacked < scalarQuartetLimit; ++i) {
            if (uniforms[i].arrayLen == 0u && uniforms[i].compCount == 1u) {
                uniforms[i].regOff = alloc_lanes(1u);
                ++scalarPacked;
            }
        }
        for (u8 targetC = 3u; targetC >= 2u; --targetC) {
            for (u32 i = 0u; i < uniformCount; ++i) {
                if (uniforms[i].arrayLen > 0u) continue;
                if (uniforms[i].compCount == targetC) {
                    uniforms[i].regOff = alloc_lanes(targetC);
                }
            }
        }
        for (u32 i = 0u; i < uniformCount; ++i) {
            if (uniforms[i].arrayLen == 0u && uniforms[i].compCount == 1u && uniforms[i].regOff == 0xFFFFu) {
                uniforms[i].regOff = alloc_lanes(1u);
            }
        }
        for (u32 i = 0u; i < uniformCount; ++i) {
            if (uniforms[i].arrayLen == 0u && uniforms[i].compCount == 4u) {
                uniforms[i].regOff = alloc_lanes(4u);
            }
        }
    } else {
        // Default: Pack descending by alignment size (vec4 -> vec3 -> vec2 -> scalar) for optimal density!
        for (u8 targetC = 4u; targetC >= 1u; --targetC) {
            for (u32 i = 0u; i < uniformCount; ++i) {
                if (uniforms[i].arrayLen > 0u) continue;
                if (uniforms[i].compCount == targetC) {
                    uniforms[i].regOff = alloc_lanes(targetC);
                }
            }
        }
    }

    const u8 floatCount = static_cast<u8>((maxRegUsed + 3u) & ~3u);
    const u8 tapeVec4Count = static_cast<u8>(1u + (floatCount >> 2));

    // 6. Store ParamSlot[] & DefaultRegs[] in Registry pools
    if (paramUsed_ + uniformCount > MAX_TOTAL_PARAMS ||
        defaultUsed_ + floatCount > MAX_DEFAULT_FLOATS) {
        return 0u;
    }
    if (schemaId >= schemas_.capacity()) [[unlikely]] {
        schemas_.ensure_zeroed(schemaId + 1u);
    }
    if (uniformCount > 0u && paramUsed_ + uniformCount > params_.capacity()) [[unlikely]] {
        params_.ensure_zeroed(paramUsed_ + uniformCount);
    }
    if (floatCount > 0u && defaultUsed_ + floatCount > defaultRegs_.capacity()) [[unlikely]] {
        defaultRegs_.ensure_zeroed(defaultUsed_ + floatCount);
    }

    const u16 paramBegin = static_cast<u16>(paramUsed_);
    const u32 defRegOff  = defaultUsed_;
    if (floatCount > 0u) {
        std::memset(defaultRegs_.data() + defRegOff, 0, static_cast<usize>(floatCount) * sizeof(float));
        defaultUsed_ += floatCount;
    }

    u8 gateRegIdx    = 0xFFu;
    u8 boundedRegIdx = 0xFFu;
    u16 storedParams = 0u;

    for (u32 i = 0u; i < uniformCount; ++i) {
        const ParsedUniform& pu = uniforms[i];
        if (pu.arrayLen > 0u || pu.regOff == 0xFFFFu) continue;
        const u32 pHash = fnv1a_canon_n(pu.name, pu.nameLen);
        const u32 nOff  = alloc_name(pu.name, pu.nameLen);
        const u16 pSlotIdx = static_cast<u16>(paramUsed_);
        params_[paramUsed_++] = EffectOption{
            pHash, pHash, nOff, pu.regOff, 0u, -1e30f, 1e30f,
            static_cast<u8>(pu.kind), pu.compCount, 0xFFu, 0xFFu, 0u, 0u, static_cast<u8>(storedParams)
        };
        param_dir_index_option(schemaId, pSlotIdx, paramBegin);
        ++storedParams;

        // Assign smart default -> //@param default -> caller-supplied catalog defaults
        if (pu.regOff + pu.compCount <= floatCount) {
            assign_smart_default(pu, defaultRegs_.data() + defRegOff + pu.regOff);
            u32 matchedAlias = 0u;
            for (u32 m = 0u; m < metaParamCount; ++m) {
                if (metaParams[m].nameHash == pHash) {
                    if (metaParams[m].hasDefault) {
                        for (u8 c = 0u; c < pu.compCount && c < 4u; ++c) {
                            defaultRegs_[defRegOff + pu.regOff + c] = metaParams[m].defVals[c];
                        }
                    }
                    matchedAlias = metaParams[m].aliasHash;
                    break;
                }
            }
            if (matchedAlias != 0u && matchedAlias != pHash) {
                param_dir_index_alias(schemaId, matchedAlias, pSlotIdx, paramBegin);
            }
            // Apply caller-supplied catalog defaults if matched
            for (u32 d = 0u; d < defaultCount; ++d) {
                if (defaults && (defaults[d].nameHash == pHash ||
                    (matchedAlias != 0u && defaults[d].nameHash == matchedAlias))) {
                    const u8 cpy = (defaults[d].compCount < pu.compCount) ? defaults[d].compCount : pu.compCount;
                    for (u8 c = 0u; c < cpy; ++c) {
                        defaultRegs_[defRegOff + pu.regOff + c] = defaults[d].v[c];
                    }
                    break;
                }
            }
        }

        // Detect gate & bounded registers automatically
        if (gateRegIdx == 0xFFu && pu.compCount == 1u && pu.kind == ParamKind::Float &&
            (str_ieq_contains(pu.name, pu.nameLen, "intensity") ||
             str_ieq_contains(pu.name, pu.nameLen, "amount") ||
             str_ieq_contains(pu.name, pu.nameLen, "strength") ||
             str_ieq_contains(pu.name, pu.nameLen, "separate"))) {
            gateRegIdx = static_cast<u8>(pu.regOff);
        }
        if (boundedRegIdx == 0xFFu && pu.compCount == 1u && pu.kind == ParamKind::Float &&
            str_ieq_contains(pu.name, pu.nameLen, "radius")) {
            boundedRegIdx = static_cast<u8>(pu.regOff);
        }
    }

    // 7. Analyze body for Fusion Algebra (ABI_UV / ABI_SAMPLE / ABI_COLOR, Domain, Traits, Aux)
    const char* bodyPtr = frag.data() + mainOpenBrace + 1u;
    const u32   bodyLen = mainCloseBrace - mainOpenBrace - 1u;
    u32  srcSamples = 0u;
    bool allPlainUv = true;
    bool bodyUsesTime = false;
    bool bodyUsesAux = false;
    analyze_source_sampling(bodyPtr, bodyLen, srcSamples, allPlainUv, bodyUsesTime, bodyUsesAux);

    u8 abiStage = 1u; // default ABI_SAMPLE
    bool replacePlainSourceWithInCol = false;
    if (explicitAbi >= 0) {
        abiStage = static_cast<u8>(explicitAbi);
        if (abiStage == 2u && srcSamples > 0u && allPlainUv) replacePlainSourceWithInCol = true;
    } else if (srcSamples == 0u) {
        abiStage = 2u; // Pure procedural ABI_COLOR!
    } else if (allPlainUv) {
        abiStage = 2u; // Pure pixel-local ABI_COLOR! (replaces texture(_SourceTex, vs_TEXCOORD0.xy) -> _fx_inCol)
        replacePlainSourceWithInCol = true;
    } else {
        abiStage = 1u; // Multi-tap / UV-distorted ABI_SAMPLE!
    }

    const u64 abiBit = (abiStage == 0u) ? effect_algebra::ABI_UV
                     : (abiStage == 1u) ? effect_algebra::ABI_SAMPLE
                                        : effect_algebra::ABI_COLOR;
    u64 domBits = (explicitDom != 0ULL) ? explicitDom : effect_algebra::DOM_D0_FULL;
    if (abiStage == 1u) domBits |= effect_algebra::DOM_D2_HALO;
    if (hasSystemTimeUniform || bodyUsesTime) domBits |= effect_algebra::DOM_D5_TEMPORAL;

    u64 auxBits = explicitAux | ((hasAuxTexSampler || bodyUsesAux) ? effect_algebra::AUX_NOISE_ATLAS : 0ULL);
    if (str_ieq_contains(bodyPtr, bodyLen, "fx_fft") || str_ieq_contains(bodyPtr, bodyLen, "u_fft")) {
        auxBits |= effect_algebra::AUX_AUDIO_FFT;
    }
    if (str_ieq_contains(bodyPtr, bodyLen, "fx_tex_noise") || str_ieq_contains(bodyPtr, bodyLen, "u_noiseAtlas")) {
        auxBits |= effect_algebra::AUX_NOISE_ATLAS;
    }
    if (str_ieq_contains(bodyPtr, bodyLen, "textureLod")) {
        auxBits |= effect_algebra::AUX_MIP_PYRAMID;
    }
    if (str_ieq_contains(bodyPtr, bodyLen, "u_prevTex")) {
        auxBits |= effect_algebra::AUX_HISTORY_RING;
        domBits |= effect_algebra::DOM_D5_TEMPORAL;
    }
    const u64 traitBits = (gateRegIdx != 0xFFu) ? effect_algebra::TRAIT_IDENTITY_GATE : 0ULL;
    const u64 algWord   = effect_algebra::pack_algebra_word(
        abiBit, domBits, traitBits, auxBits,
        boundedRegIdx, gateRegIdx, 32u, explicitShape,
        effect_algebra::KERNEL_ORD_EXTERNAL
    );

    // 8. Transpile ONCE into scoped fusible pure GLSL function `fx_ext_<schemaId>(...)`
    const u32 glslFnOff = glslUsed_;
    if (glslFnOff + 256u >= MAX_GLSL_POOL_BYTES) return 0u;
    const u32 estBytes = min<u32>(MAX_GLSL_POOL_BYTES - glslFnOff, bodyLen * 2u + 4096u + uniformCount * 96u + globalCount * 128u);
    if (glslFnOff + estBytes > glslPool_.capacity()) [[unlikely]] {
        glslPool_.ensure_zeroed(glslFnOff + estBytes);
    }
    const u32 availGlsl = min<u32>(MAX_GLSL_POOL_BYTES - glslFnOff, glslPool_.capacity() - glslFnOff);
    StrBuf w{ glslPool_.data() + glslFnOff, availGlsl, 0u };

    w.push("\n// === LOAD-ONCE EXTERNAL EFFECT #");
    w.push_u32(schemaId);
    w.push(": ");
    w.push_n(canonicalName.data, canonicalName.length);
    w.push(" ===\n");

    // Scoped system #defines
    w.push("#define _cur_time (u_tape[o].x)\n");
    w.push("#define _prev_time max(0.0, u_tape[o].x - 0.0166667)\n");
    w.push("#define _resolution u_res\n");
    w.push("#define _node_size u_res\n");
    w.push("#define _ScreenParams vec4(u_res, 1.0 + 1.0 / max(u_res.x, 1.0), 1.0 + 1.0 / max(u_res.y, 1.0))\n");
    w.push("#define _viewport_ratio vec2(u_res.x / max(u_res.y, 1.0), 1.0)\n");
    w.push("#define _SourceTex_TexelSize (vec2(1.0) / max(u_res, vec2(1.0)))\n");
    w.push("#define _MainTex_TexelSize (vec2(1.0) / max(u_res, vec2(1.0)))\n");
    w.push("#define _use_inner_mask 0\n");
    w.push("#define _b_clip_mask 0\n");
    w.push("#define _show_inner_mask 0\n");

    // Scoped sampler #defines
    for (u32 i = 0u; i < samplerCount; ++i) {
        const ParsedSampler& sm = samplers[i];
        if (sm.isCube) continue;
        w.push("#define ");
        w.push_n(sm.name, sm.nameLen);
        if (sm.isPrimarySrc || sm.isMask) {
            if (abiStage == 1u) w.push(" _fx_src\n"); else w.push(" u_noiseAtlas\n");
        } else {
            w.push(" u_noiseAtlas\n");
        }
    }

    // Scoped parameter #defines reading directly from flat std140 u_tape[o + k]
    for (u32 i = 0u; i < uniformCount; ++i) {
        const ParsedUniform& pu = uniforms[i];
        if (pu.arrayLen > 0u || pu.regOff == 0xFFFFu) continue;
        w.push("#define ");
        w.push_n(pu.name, pu.nameLen);
        if (pu.kind == ParamKind::Int) {
            w.push(" int(");
            emit_vec4_swizzle(w, pu.regOff, 1u);
            w.push(")\n");
        } else {
            w.push(" (");
            emit_vec4_swizzle(w, pu.regOff, pu.compCount);
            w.push(")\n");
        }
    }

    // Function signature matching the 4-ABI fusion contract
    if (abiStage == 0u) {
        w.push("vec2 fx_ext_");
        w.push_u32(schemaId);
        w.push("(vec2 _fx_uv, int o) {\n    vec2 SV_TargetUV = _fx_uv;\n");
    } else if (abiStage == 1u) {
        w.push("vec4 fx_ext_");
        w.push_u32(schemaId);
        w.push("(sampler2D _fx_src, vec2 _fx_uv, int o) {\n    vec4 SV_Target0 = vec4(0.0);\n");
    } else {
        w.push("vec4 fx_ext_");
        w.push_u32(schemaId);
        w.push("(vec4 _fx_inCol, vec2 _fx_uv, int o) {\n    vec4 SV_Target0 = _fx_inCol;\n");
    }

    // Emit exact-typed local varyings (supports vec2/vec3/vec4 vs_TEXCOORD0..5 & vs_COLOR0..1!)
    if (!declaredTexcoord0) {
        w.push("    vec2 vs_TEXCOORD0 = _fx_uv;\n");
    }
    for (u32 i = 0u; i < varyingCount; ++i) {
        const ParsedVarying& pv = varyings[i];
        if (pv.compCount == 1u) {
            w.push("    float ");
            w.push_n(pv.name, pv.nameLen);
            w.push(" = 0.0;\n");
        } else if (pv.compCount == 2u) {
            w.push("    vec2 ");
            w.push_n(pv.name, pv.nameLen);
            w.push(" = _fx_uv;\n");
        } else if (pv.compCount == 3u) {
            w.push("    vec3 ");
            w.push_n(pv.name, pv.nameLen);
            if (pv.isColor) w.push(" = vec3(1.0);\n"); else w.push(" = vec3(_fx_uv, 0.0);\n");
        } else {
            w.push("    vec4 ");
            w.push_n(pv.name, pv.nameLen);
            if (pv.isColor) w.push(" = vec4(1.0);\n"); else w.push(" = vec4(_fx_uv, 0.0, 1.0);\n");
        }
    }

    // Emit zero-initialized local arrays for any rare uniform array[N]
    for (u32 i = 0u; i < uniformCount; ++i) {
        const ParsedUniform& pu = uniforms[i];
        if (pu.arrayLen == 0u) continue;
        w.push("    ");
        if (pu.kind == ParamKind::Vec4) w.push("vec4 ");
        else if (pu.kind == ParamKind::Vec3) w.push("vec3 ");
        else if (pu.kind == ParamKind::Vec2) w.push("vec2 ");
        else if (pu.kind == ParamKind::Int)  w.push("int ");
        else w.push("float ");
        w.push_n(pu.name, pu.nameLen);
        w.push("[");
        w.push_u32(pu.arrayLen);
        w.push("];\n");
    }

    // Emit global scratch vars (u_xlat*) strictly inside local function scope -> 0 collision on fusion!
    for (u32 i = 0u; i < globalCount; ++i) {
        w.push("    ");
        w.push_n(globals[i].data(), static_cast<u32>(globals[i].size()));
        w.push("\n");
    }

    // Emit main() body
    if (isCustomFxMain && abiStage == 0u) {
        w.push_n(bodyPtr, bodyLen);
        w.push("\n    return SV_TargetUV;\n}\n");
    } else {
        emit_transpiled_body(w, bodyPtr, bodyLen, replacePlainSourceWithInCol);
        w.push("\n    return SV_Target0;\n}\n");
    }

    // Scoped #undefs so zero macros ever leak across fused shaders in PipeTT!
    for (u32 i = 0u; i < uniformCount; ++i) {
        const ParsedUniform& pu = uniforms[i];
        if (pu.arrayLen > 0u || pu.regOff == 0xFFFFu) continue;
        w.push("#undef ");
        w.push_n(pu.name, pu.nameLen);
        w.push("\n");
    }
    for (u32 i = 0u; i < samplerCount; ++i) {
        if (samplers[i].isCube) continue;
        w.push("#undef ");
        w.push_n(samplers[i].name, samplers[i].nameLen);
        w.push("\n");
    }
    w.push("#undef _cur_time\n#undef _prev_time\n#undef _resolution\n");
    w.push("#undef _node_size\n#undef _ScreenParams\n#undef _viewport_ratio\n");
    w.push("#undef _SourceTex_TexelSize\n#undef _MainTex_TexelSize\n");
    w.push("#undef _use_inner_mask\n#undef _b_clip_mask\n#undef _show_inner_mask\n");

    glslUsed_ += w.len + 1u; // include NUL terminator

    // 9. Commit EffectSchema record & hash directory bindings
    const u32 schemaNameOff = alloc_name(canonicalName.data, canonicalName.length);

    EffectSchema& sc = schemas_[schemaId];
    sc = EffectSchema{};
    sc.algebraWord   = algWord;
    sc.effectHash    = effectHash;
    sc.aliasHash     = (aliasHash != 0u) ? aliasHash : headerAliasHash;
    sc.defaultRegOff = defRegOff;
    sc.glslFnOff     = glslFnOff;
    sc.glslFnLen     = w.len;
    sc.nameOff       = schemaNameOff;
    sc.schemaId      = schemaId;
    sc.paramBegin    = paramBegin;
    sc.paramCount    = storedParams;
    sc.floatCount    = floatCount;
    sc.tapeVec4Count = tapeVec4Count;
    sc.abiStage      = abiStage;
    const bool isOpaqueOut = (abiStage == 2u) && !explicitProjective && prove_preserves_alpha(bodyPtr, bodyLen);
    sc.flags         = static_cast<u8>(
        SCHEMA_FLAG_LOADED |
        ((hasSystemTimeUniform || bodyUsesTime) ? SCHEMA_FLAG_HAS_TIME : 0u) |
        ((hasAuxTexSampler || bodyUsesAux) ? SCHEMA_FLAG_AUX_NOISE : 0u) |
        (isOpaqueOut ? SCHEMA_FLAG_OPAQUE_OUT : 0u) |
        (explicitProjective ? SCHEMA_FLAG_PROJECTIVE : 0u)
    );
    sc.gateRegIdx     = gateRegIdx;
    sc.boundedRegIdx  = boundedRegIdx;
    sc.sourceHash     = srcHash;
    sc.auxSamplerMask = static_cast<u32>(effect_algebra::aux_bits(algWord));
    sc.set_freq_tier((explicitFreqTier >= 0)
        ? static_cast<u8>(explicitFreqTier)
        : effect_algebra::derive_freq_tier(algWord, abiStage));
    sc.passBegin      = 0u;
    sc.passCount      = 1u;
    sc.graphId        = 0u;
    sc.stageMeta      = 0xFFFFFFFFu;
    if (explicitProjective) {
        auto findReg = [&](u32 h0, u32 h1 = 0u, u32 h2 = 0u) noexcept -> u8 {
            if (const EffectOption* o = find_option(schemaId, h0); o && o->regOff < 255u) return static_cast<u8>(o->regOff);
            if (h1 != 0u) if (const EffectOption* o = find_option(schemaId, h1); o && o->regOff < 255u) return static_cast<u8>(o->regOff);
            if (h2 != 0u) if (const EffectOption* o = find_option(schemaId, h2); o && o->regOff < 255u) return static_cast<u8>(o->regOff);
            return 0xFFu;
        };
        const u8 rC   = findReg(fnv1a_canon("center"),     fnv1a_canon("origin"));
        const u8 rA   = findReg(fnv1a_canon("a"),          fnv1a_canon("distance_a"), fnv1a_canon("dist_a"));
        const u8 rB   = findReg(fnv1a_canon("b"),          fnv1a_canon("distance_b"), fnv1a_canon("dist_b"));
        const u8 rOff = findReg(fnv1a_canon("offset"),     fnv1a_canon("off"),        fnv1a_canon("shift"));
        const u8 rBl  = findReg(fnv1a_canon("blur"),       fnv1a_canon("radius"),     fnv1a_canon("softness"));
        const u8 rM   = findReg(fnv1a_canon("layer_mode"), fnv1a_canon("mode"));
        const bool isParallel = explicitParallel ||
                                (rC >= PROJ_REG_NONE && rA >= PROJ_REG_NONE && rB >= PROJ_REG_NONE);
        sc.stageMeta = pack_proj_regs(rC, rA, rB, rOff, rBl, rM, isParallel);
    }
    sc.schemaRevision = generation_ + 1u;

    dir_insert(effectHash, schemaId);
    if (aliasHash != 0u) dir_insert(aliasHash, schemaId);
    if (headerAliasHash != 0u) dir_insert(headerAliasHash, schemaId);
    ++generation_;
    return schemaId;
}

const EffectOption* EffectRegistry::find_option(u16 schemaId, u32 keyCanonHash, u8 groupId) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_ || keyCanonHash == 0u) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.paramCount == 0u) return nullptr;
    const u16 b = sc.paramBegin;
    const u16 e = static_cast<u16>(b + sc.paramCount);
    if (const EffectOption* o = param_dir_find(schemaId, groupId, keyCanonHash, b, e)) return o;
    if (groupId == 0xFFu) return param_dir_find(schemaId, 0xFDu, keyCanonHash, b, e);
    return nullptr;
}

const EffectOption* EffectRegistry::find_group(u16 schemaId, u32 keyCanonHash) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_ || keyCanonHash == 0u) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.paramCount == 0u) return nullptr;
    const u16 b = sc.paramBegin;
    const u16 e = static_cast<u16>(b + sc.paramCount);
    return param_dir_find(schemaId, 0xFEu, keyCanonHash, b, e);
}

bool EffectRegistry::resolve_enum(const EffectOption& opt, u32 labelCanonHash, float& outVal) const noexcept {
    if (opt.enumCount == 0u || !enumEntries_.data()) return false;
    const u32 end = min<u32>(enumUsed_, static_cast<u32>(opt.enumBegin) + static_cast<u32>(opt.enumCount));
    for (u32 i = opt.enumBegin; i < end; ++i) {
        if (enumEntries_[i].labelHash == labelCanonHash) {
            outVal = enumEntries_[i].value;
            return true;
        }
    }
    return false;
}

const OptionEnumEntry* EffectRegistry::enum_entries(const EffectOption& opt) const noexcept {
    return (opt.enumCount > 0u && enumEntries_.data() && opt.enumBegin < enumUsed_)
        ? &enumEntries_[opt.enumBegin] : nullptr;
}

Span<const char> EffectRegistry::pass_source_by_index(u16 passIdx) const noexcept {
    if (!passes_.data() || !glslPool_.data() || passIdx >= passUsed_) return {};
    const PassSlice& ps = passes_[passIdx];
    return Span<const char>{ glslPool_.data() + ps[1], ps[2] };
}

Span<const char> EffectRegistry::find_pass_source(u16 schemaId, u32 passNameHash) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_ || passNameHash == 0u ||
        !passes_.data() || !glslPool_.data()) {
        return {};
    }
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.passCount == 0u || (sc.flags & SCHEMA_FLAG_MULTI_PASS) == 0u) return {};
    const u32 begin = sc.passBegin;
    const u32 end   = min<u32>(passUsed_, begin + static_cast<u32>(sc.passCount));
    for (u32 i = begin; i < end; ++i) {
        if (static_cast<u16>(passes_[i][3] & 0xFFFFu) == schemaId && passes_[i][0] == passNameHash) {
            return Span<const char>{ glslPool_.data() + passes_[i][1], passes_[i][2] };
        }
    }
    return {};
}

const EffectOption* EffectRegistry::schema_params(u16 schemaId, u32& outCount) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_) {
        outCount = 0u;
        return nullptr;
    }
    const EffectSchema& sc = schemas_[schemaId];
    outCount = sc.paramCount;
    return (sc.paramCount > 0u && params_.data()) ? &params_[sc.paramBegin] : nullptr;
}

const float* EffectRegistry::schema_default_regs(u16 schemaId) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.floatCount == 0u || !defaultRegs_.data()) return nullptr;
    return defaultRegs_.data() + sc.defaultRegOff;
}

u64 EffectRegistry::schema_default_bits(u16 schemaId) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_) return 0ULL;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.graphId != 0u && sc.graphId <= graphCount_ && graphs_.data()) {
        return graphs_[sc.graphId].defaultBits;
    }
    return 0ULL;
}

const char* EffectRegistry::schema_name(u16 schemaId) const noexcept {
    if (schemaId == 0u || schemaId > schemaCount_) return "";
    return namePool_.data() + schemas_[schemaId].nameOff;
}

const char* EffectRegistry::param_name(const EffectOption& p) const noexcept {
    return namePool_.data() + p.nameOff;
}

bool EffectRegistry::decode_asset_rgba(
    const BundleAsset& asset, AlignedPtr<u8[]>& outRgba, u32& outW, u32& outH
) const noexcept {
    outW = 0u; outH = 0u;
    if (asset.pixelIdx >= assetPixelCount_ || !assetPixels_) return false;
    const AssetPixelBuf& buf = assetPixels_[asset.pixelIdx];
    if (!buf.png || buf.pngLen == 0u) return false;
    const bool flipY = (asset.flags & 4u) != 0u;
    return zip::decode_png_rgba8(Span<const u8>(buf.png.get(), buf.pngLen), outRgba, outW, outH, flipY);
}

void EffectRegistry::reset_all_asset_gl_handles() noexcept {
    if (!assets_.data()) return;
    for (u32 i = 0u; i < assetUsed_; ++i) {
        assets_[i].glTexId = 0u;
        assets_[i].flags &= ~2u;
    }
}

u16 EffectRegistry::store_pass_source(u16 schemaId, u32 nameHash, const char* src, u32 len) noexcept {
    if (!src || len == 0u || glslUsed_ + len + 1u > MAX_GLSL_POOL_BYTES) return 0xFFFFu;
    if (glslUsed_ + len + 1u > glslPool_.capacity()) [[unlikely]] {
        glslPool_.ensure_zeroed(glslUsed_ + len + 1u);
    }
    const u32 dstOff = glslUsed_;
    std::memcpy(glslPool_.data() + dstOff, src, len);
    glslPool_[dstOff + len] = '\0';
    glslUsed_ += len + 1u;
    if (passUsed_ + 1u > passes_.capacity()) [[unlikely]] {
        passes_.ensure_zeroed(passUsed_ + 1u);
    }
    const u16 idx = static_cast<u16>(passUsed_++);
    passes_[idx] = {{ nameHash, dstOff, len, static_cast<u32>(schemaId) }};
    return idx;
}

void EffectRegistry::record_missing(const char* name, u32 canonHash) noexcept {
    if (!name || !name[0] || canonHash == 0u) return;
    for (u32 i = 0u; i < missingCount_; ++i) {
        if (missing_[i].hash == canonHash) return;
    }
    if (missingCount_ >= MAX_MISSING_EFFECTS) return;
    if (missingCount_ >= missing_.capacity()) [[unlikely]] {
        missing_.ensure_zeroed(missingCount_ + 1u);
    }
    MissingEffectEntry& e = missing_[missingCount_++];
    e.hash = canonHash;
    u32 i = 0u;
    while (name[i] && i + 1u < e.name.size()) {
        e.name[i] = name[i];
        ++i;
    }
    e.name[i] = '\0';
}

char* EffectRegistry::shader_upload_scratch() noexcept {
    if (!uploadScratch_) [[unlikely]] {
        uploadScratch_ = make_unique_aligned_uninit<char[]>(SHADER_SCRATCH_CAP);
    }
    return uploadScratch_.get();
}

DefaultOverride* EffectRegistry::defaults_upload_scratch() noexcept {
    if (!defaultsScratch_) [[unlikely]] {
        defaultsScratch_ = make_unique_aligned_uninit<DefaultOverride[]>(DEFAULTS_SCRATCH_CAP);
    }
    return defaultsScratch_.get();
}

u8* EffectRegistry::zip_upload_scratch(u32 byteLen) noexcept {
    if (byteLen == 0u || byteLen > (64u * 1024u * 1024u)) return nullptr;
    if (!zipScratch_ || byteLen > zipScratchCap_) {
        zipScratch_ = make_unique_aligned_uninit<u8[]>(byteLen);
        zipScratchCap_ = zipScratch_ ? byteLen : 0u;
    }
    return zipScratch_.get();
}

void EffectRegistry::release_zip_upload_scratch() noexcept {
    zipScratch_.reset();
    zipScratchCap_ = 0u;
}

// ============================================================================
// ANONYMOUS .ZIP BUNDLE LOADER (manifest.json + shaders/*.glsl + textures/*.png)
// ============================================================================
namespace {

inline bool parse_hex_color(StringSpan s, float out[4], bool toLinear) noexcept {
    if (s.empty()) return false;
    ColorRGBA c;
    if (!rgba::parse_hex(s, c)) return false;
    auto srgb2lin = [](float v) noexcept -> float {
        return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    out[0] = toLinear ? srgb2lin(c.x) : c.x;
    out[1] = toLinear ? srgb2lin(c.y) : c.y;
    out[2] = toLinear ? srgb2lin(c.z) : c.z;
    out[3] = c.w;
    return true;
}

inline bool read_json_bool(const manifest::ManifestJson& jr, u32 objStart, const char* key, bool defVal) noexcept {
    u32 vs = 0u, ve = 0u;
    if (!jr.field(objStart, key, vs, ve)) return defVal;
    MultiArray<char, 16> buf{};
    u32 n = 0u;
    if (jr.copySpan(vs, ve, buf.data(), 15u, n)) {
        buf[n] = '\0';
        if (str_eq_n(buf.data(), n, "true")) return true;
        if (str_eq_n(buf.data(), n, "false")) return false;
    }
    double dv = 0.0;
    if (jr.valueNumber(vs, ve, dv)) return dv != 0.0;
    return defVal;
}

// Unified consteval Manifest Hash LUTs (Axioms H3 & H4 — replaces 78 strcmp/strncmp ladders!)
static constexpr auto kRtRefLut = build_hash_lut<16>(MultiArray<u64, 4>{{
    (static_cast<u64>(fnv1a_32_norm("full"))     << 32) | 0xFEULL,
    (static_cast<u64>(fnv1a_32_norm("mip_prev")) << 32) | 0xFDULL,
    (static_cast<u64>(fnv1a_32_norm("mip_cur"))  << 32) | 0xFCULL,
    (static_cast<u64>(fnv1a_32_norm("mip_0"))    << 32) | 0xFBULL
}});

static constexpr auto kParamTypeLut = build_hash_lut<32>(MultiArray<u64, 8>{{
    (static_cast<u64>(fnv1a_32_norm("int"))   << 32) | (1ULL << 8) | static_cast<u64>(ParamKind::Int),
    (static_cast<u64>(fnv1a_32_norm("bool"))  << 32) | (1ULL << 8) | static_cast<u64>(ParamKind::Bool),
    (static_cast<u64>(fnv1a_32_norm("vec2"))  << 32) | (2ULL << 8) | static_cast<u64>(ParamKind::Vec2),
    (static_cast<u64>(fnv1a_32_norm("vec3"))  << 32) | (3ULL << 8) | static_cast<u64>(ParamKind::Vec3),
    (static_cast<u64>(fnv1a_32_norm("vec4"))  << 32) | (4ULL << 8) | static_cast<u64>(ParamKind::Vec4),
    (static_cast<u64>(fnv1a_32_norm("color")) << 32) | (4ULL << 8) | static_cast<u64>(ParamKind::Color),
    (static_cast<u64>(fnv1a_32_norm("enum"))  << 32) | (1ULL << 8) | static_cast<u64>(ParamKind::Enum),
    (static_cast<u64>(fnv1a_32_norm("group")) << 32) | (0ULL << 8) | static_cast<u64>(ParamKind::Group)
}});

static constexpr auto kRtSizeLut = build_hash_lut<16>(MultiArray<u64, 5>{{
    (static_cast<u64>(fnv1a_32_norm("half"))      << 32) | static_cast<u64>(RtSizeMode::Half),
    (static_cast<u64>(fnv1a_32_norm("quarter"))   << 32) | static_cast<u64>(RtSizeMode::Quarter),
    (static_cast<u64>(fnv1a_32_norm("mip_chain")) << 32) | static_cast<u64>(RtSizeMode::MipChain),
    (static_cast<u64>(fnv1a_32_norm("mixed_wh"))  << 32) | static_cast<u64>(RtSizeMode::MixedWH),
    (static_cast<u64>(fnv1a_32_norm("fixed"))     << 32) | static_cast<u64>(RtSizeMode::Fixed)
}});

static constexpr auto kRtFmtLut = build_hash_lut<8>(MultiArray<u64, 2>{{
    (static_cast<u64>(fnv1a_32_norm("rgba16f")) << 32) | static_cast<u64>(RtFormat::RGBA16F),
    (static_cast<u64>(fnv1a_32_norm("r8"))      << 32) | static_cast<u64>(RtFormat::R8)
}});

static constexpr auto kEmModeLut = build_hash_lut<8>(MultiArray<u64, 2>{{
    (static_cast<u64>(fnv1a_32_norm("billboard")) << 32) | static_cast<u64>(EmitterGeomMode::BillboardQuad),
    (static_cast<u64>(fnv1a_32_norm("grid"))      << 32) | static_cast<u64>(EmitterGeomMode::GridMesh)
}});

static constexpr auto kPassBlendLut = build_hash_lut<16>(MultiArray<u64, 4>{{
    (static_cast<u64>(fnv1a_32_norm("alpha"))    << 32) | static_cast<u64>(PassBlendMode::Alpha),
    (static_cast<u64>(fnv1a_32_norm("premul"))   << 32) | static_cast<u64>(PassBlendMode::PremulOver),
    (static_cast<u64>(fnv1a_32_norm("additive")) << 32) | static_cast<u64>(PassBlendMode::Additive),
    (static_cast<u64>(fnv1a_32_norm("max"))      << 32) | static_cast<u64>(PassBlendMode::Max)
}});

static constexpr auto kPassClearLut = build_hash_lut<8>(MultiArray<u64, 2>{{
    (static_cast<u64>(fnv1a_32_norm("zero"))     << 32) | static_cast<u64>(PassClearMode::ClearZero),
    (static_cast<u64>(fnv1a_32_norm("preserve")) << 32) | static_cast<u64>(PassClearMode::Preserve)
}});

static constexpr auto kDomainLut = build_hash_lut<16>(MultiArray<u64, 5>{{
    (static_cast<u64>(fnv1a_32_norm("d1")) << 32) | 0ULL,
    (static_cast<u64>(fnv1a_32_norm("d2")) << 32) | 1ULL,
    (static_cast<u64>(fnv1a_32_norm("d3")) << 32) | 2ULL,
    (static_cast<u64>(fnv1a_32_norm("d4")) << 32) | 3ULL,
    (static_cast<u64>(fnv1a_32_norm("d5")) << 32) | 4ULL
}});
static constexpr MultiArray<u64, 5> kDomainMasks = {{
    effect_algebra::DOM_D1_BOUNDED,
    effect_algebra::DOM_D2_HALO,
    effect_algebra::DOM_D3_SPARSE,
    effect_algebra::DOM_D4_MULTISCALE,
    effect_algebra::DOM_D5_TEMPORAL
}};

static constexpr auto kBuiltinUniformLut = build_hash_lut<32>(MultiArray<u64, 11>{{
    (static_cast<u64>(fnv1a_32_norm("inv_res"))        << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::InvRes),
    (static_cast<u64>(fnv1a_32_norm("res"))            << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::Res),
    (static_cast<u64>(fnv1a_32_norm("vp_ratio"))       << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::VpRatio),
    (static_cast<u64>(fnv1a_32_norm("in0_texel"))      << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::In0Texel),
    (static_cast<u64>(fnv1a_32_norm("axis_h"))         << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::AxisStepH),
    (static_cast<u64>(fnv1a_32_norm("axis_v"))         << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::AxisStepV),
    (static_cast<u64>(fnv1a_32_norm("ortho_half"))     << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::OrthoHalf),
    (static_cast<u64>(fnv1a_32_norm("inv_ortho_half")) << 32) | (static_cast<u64>(UniformComp::Vec2)  << 8) | static_cast<u64>(BuiltinUniform::InvOrthoHalf),
    (static_cast<u64>(fnv1a_32_norm("const_white"))    << 32) | (static_cast<u64>(UniformComp::Vec4)  << 8) | static_cast<u64>(BuiltinUniform::ConstWhite),
    (static_cast<u64>(fnv1a_32_norm("time"))           << 32) | (static_cast<u64>(UniformComp::Float) << 8) | static_cast<u64>(BuiltinUniform::TimeSec),
    (static_cast<u64>(fnv1a_32_norm("env"))            << 32) | (static_cast<u64>(UniformComp::Float) << 8) | static_cast<u64>(BuiltinUniform::Env)
}});

inline u8 parse_rt_ref(StringSpan s, const MultiArray<u32, 16>& rtHashes, u32 rtCnt) noexcept {
    if (s.empty()) return 0xFFu;
    const u8 builtIn = probe_hash_lut<16>(kRtRefLut, fnv1a_32_norm_n(s.data, s.length), 0xFFu);
    if (builtIn != 0xFFu) return builtIn;
    const u32 h = fnv1a_canon_span(s);
    for (u32 i = 0u; i < rtCnt; ++i) {
        if (rtHashes[i] == h) return static_cast<u8>(i);
    }
    return 0xFFu;
}

inline i8 parse_mip_bracket_delta(StringSpan br) noexcept {
    if (br.length >= 3u && br.data[0] == 'i') {
        if (br.data[1] == '+' && br.data[2] == '1') return 1;
        if (br.data[1] == '-' && br.data[2] == '1') return -1;
    }
    if (br.length >= 1u && br.data[0] == '0') return -127;
    return 0;
}

} // namespace

u16 EffectRegistry::register_zip(Span<const u8> zipBytes, u32 extraAliasHash) noexcept {
    if (zipBytes.size() < 22u) return 0u;
    zip::ZipView zv;
    if (!zv.open(zipBytes)) return 0u;

    zip::ZipEntry manEntry{};
    if (!zv.find("manifest.json", manEntry) || manEntry.uncompSize == 0u || manEntry.uncompSize > 262144u) {
        return 0u;
    }
    AlignedPtr<char[]> manBuf = make_unique_aligned_uninit<char[]>(manEntry.uncompSize + 1u);
    if (!manBuf) return 0u;
    usize manLen = 0u;
    if (!zv.extract(manEntry, reinterpret_cast<u8*>(manBuf.get()), manEntry.uncompSize, manLen)) return 0u;
    manBuf[manLen] = '\0';

    manifest::ManifestJson jr(manBuf.get(), static_cast<u32>(manLen));
    if (!jr.isObjectDocument()) return 0u;
    u32 rootPos = 0u;
    while (rootPos < manLen && is_space(manBuf[rootPos])) ++rootPos;
    if (rootPos >= manLen || manBuf[rootPos] != '{') return 0u;

    MultiArray<char, 64> idBuf{};
    u32 idLen = 0u;
    u32 fs = 0u, fe = 0u;
    if (!jr.field(rootPos, "id", fs, fe) || !jr.readStringValue(fs, fe, idBuf.data(), 64u, idLen) || idLen == 0u) {
        return 0u;
    }

    const u32 effectHash = fnv1a_canon_n(idBuf.data(), idLen);
    const u32 srcHash    = fnv1a_32_bytes(reinterpret_cast<const char*>(zipBytes.data()), static_cast<u32>(zipBytes.size()));

    // Collect aliases from manifest
    MultiArray<u32, 16> aliasHashes{};
    u32 aliasCnt = 0u;
    if (extraAliasHash != 0u) aliasHashes[aliasCnt++] = extraAliasHash;
    if (jr.field(rootPos, "aliases", fs, fe) && jr.isArray(fs, fe)) {
        u32 ap = fs + 1u, es = 0u, ee = 0u;
        MultiArray<char, 64> ab{};
        while (aliasCnt < 16u && jr.nextArrayValue(ap, fe, es, ee)) {
            u32 abLen = 0u;
            if (jr.readStringValue(es, ee, ab.data(), 64u, abLen) && abLen > 0u) {
                aliasHashes[aliasCnt++] = fnv1a_canon_n(ab.data(), abLen);
            }
        }
    }

    const u16 existingId = find_by_hash(effectHash);
    if (existingId != 0u && schemas_[existingId].sourceHash == srcHash) {
        for (u32 i = 0u; i < aliasCnt; ++i) bind_alias(existingId, aliasHashes[i]);
        return existingId;
    }

    // Check Fast-Tier 1-pass `.zip` ("shader": "shaders/foo.glsl" without "passes")
    u32 passesS = 0u, passesE = 0u;
    const bool hasPasses = jr.field(rootPos, "passes", passesS, passesE) && jr.isArray(passesS, passesE);
    if (!hasPasses) {
        u32 shS = 0u, shE = 0u;
        MultiArray<char, 128> shPath{};
        if (!jr.field(rootPos, "shader", shS, shE) || !jr.readStringValue(shS, shE, shPath.data(), 128u)) {
            return 0u;
        }
        zip::ZipEntry shEntry{};
        if (!zv.find(shPath.data(), shEntry) || shEntry.uncompSize == 0u || shEntry.uncompSize > SHADER_SCRATCH_CAP) {
            return 0u;
        }
        AlignedPtr<char[]> shBuf = make_unique_aligned_uninit<char[]>(shEntry.uncompSize + 1u);
        if (!shBuf) return 0u;
        usize shLen = 0u;
        if (!zv.extract(shEntry, reinterpret_cast<u8*>(shBuf.get()), shEntry.uncompSize, shLen)) return 0u;
        shBuf[shLen] = '\0';

        const u16 sid = register_glsl(StringSpan{idBuf.data(), idLen}, (aliasCnt > 0u) ? aliasHashes[0] : 0u, shBuf.get(), static_cast<u32>(shLen));
        if (sid == 0u) return 0u;
        for (u32 i = 0u; i < aliasCnt; ++i) bind_alias(sid, aliasHashes[i]);
        schemas_[sid].sourceHash = srcHash;
        schemas_[sid].flags |= SCHEMA_FLAG_ZIP_BUNDLE;

        // Apply optional manifest "options" range / aliases / defaults onto registered Fast-Tier options
        u32 optS = 0u, optE = 0u;
        if (jr.field(rootPos, "options", optS, optE) && jr.isArray(optS, optE)) {
            u32 op = optS + 1u, os = 0u, oe = 0u;
            const EffectSchema& sc = schemas_[sid];
            while (jr.nextArrayValue(op, optE, os, oe)) {
                if (!jr.isObject(os, oe)) continue;
                MultiArray<char, 64> keyB{}, uniB{};
                u32 ks = 0u, ke = 0u, kLen = 0u, uLen = 0u;
                if (!jr.field(os, "key", ks, ke) || !jr.readStringValue(ks, ke, keyB.data(), 64u, kLen)) continue;
                const u32 kHash = fnv1a_canon_n(keyB.data(), kLen);
                u32 uHash = kHash;
                if (jr.field(os, "uniform", ks, ke) && jr.readStringValue(ks, ke, uniB.data(), 64u, uLen) && uLen > 0u) {
                    uHash = fnv1a_canon_n(uniB.data(), uLen);
                }
                const EffectOption* foundOpt = find_option(sid, uHash);
                if (!foundOpt && kHash != uHash) foundOpt = find_option(sid, kHash);
                if (!foundOpt) continue;
                const u16 pi = static_cast<u16>(foundOpt - params_.data());
                if (kHash != params_[pi].nameHash) {
                    param_dir_index_alias(sid, kHash, pi, sc.paramBegin);
                }
                if (jr.field(os, "range", ks, ke) && jr.isArray(ks, ke)) {
                    u32 rp = ks + 1u, rs = 0u, re = 0u;
                    double mn = 0.0, mx = 1.0;
                    if (jr.nextArrayValue(rp, ke, rs, re) && jr.valueNumber(rs, re, mn) &&
                        jr.nextArrayValue(rp, ke, rs, re) && jr.valueNumber(rs, re, mx)) {
                        params_[pi].minVal = static_cast<float>(mn);
                        params_[pi].maxVal = static_cast<float>(mx);
                        params_[pi].flags |= opt_f::CLAMP_RANGE;
                    }
                }
                if (jr.field(os, "aliases", ks, ke) && jr.isArray(ks, ke)) {
                    u32 ap2 = ks + 1u, as2 = 0u, ae2 = 0u;
                    MultiArray<char, 64> ab2{};
                    while (jr.nextArrayValue(ap2, ke, as2, ae2)) {
                        u32 al2 = 0u;
                        if (jr.readStringValue(as2, ae2, ab2.data(), 64u, al2) && al2 > 0u) {
                            param_dir_index_alias(sid, fnv1a_canon_n(ab2.data(), al2), pi, sc.paramBegin);
                        }
                    }
                }
            }
        }
        {
            u32 ps = 0u, pe = 0u;
            MultiArray<char, 16> pb{};
            u32 pLen = 0u;
            if (jr.field(rootPos, "projective", ps, pe) &&
                jr.copySpan(ps, pe, pb.data(), 16u, pLen) && pLen < 16u) {
                pb[pLen] = '\0';
                if (pb[0] == 't' || pb[0] == 'T' || pb[0] == '1') {
                    schemas_[sid].flags = static_cast<u8>((schemas_[sid].flags | SCHEMA_FLAG_PROJECTIVE) & ~SCHEMA_FLAG_OPAQUE_OUT);
                }
            }
            bool zipParallel = proj_is_parallel(schemas_[sid].stageMeta);
            if (jr.field(rootPos, "parallel", ps, pe) &&
                jr.copySpan(ps, pe, pb.data(), 16u, pLen) && pLen < 16u) {
                pb[pLen] = '\0';
                if (pb[0] == 't' || pb[0] == 'T' || pb[0] == '1') {
                    zipParallel = true;
                    schemas_[sid].flags = static_cast<u8>((schemas_[sid].flags | SCHEMA_FLAG_PROJECTIVE) & ~SCHEMA_FLAG_OPAQUE_OUT);
                }
            }
            if ((schemas_[sid].flags & SCHEMA_FLAG_PROJECTIVE) != 0u) {
                auto findOptReg = [&](u32 h0, u32 h1 = 0u, u32 h2 = 0u) noexcept -> u8 {
                    if (const EffectOption* o = find_option(sid, h0)) return static_cast<u8>(o->regOff & 0xFFu);
                    if (h1 != 0u) if (const EffectOption* o = find_option(sid, h1)) return static_cast<u8>(o->regOff & 0xFFu);
                    if (h2 != 0u) if (const EffectOption* o = find_option(sid, h2)) return static_cast<u8>(o->regOff & 0xFFu);
                    return PROJ_REG_NONE;
                };
                const u8 rC   = findOptReg(fnv1a_canon("center"),     fnv1a_canon("origin"));
                const u8 rA   = findOptReg(fnv1a_canon("a"),          fnv1a_canon("distance_a"), fnv1a_canon("dist_a"));
                const u8 rB   = findOptReg(fnv1a_canon("b"),          fnv1a_canon("distance_b"), fnv1a_canon("dist_b"));
                const u8 rOff = findOptReg(fnv1a_canon("offset"),     fnv1a_canon("off"),        fnv1a_canon("shift"));
                const u8 rBl  = findOptReg(fnv1a_canon("blur"),       fnv1a_canon("radius"),     fnv1a_canon("softness"));
                const u8 rM   = findOptReg(fnv1a_canon("layer_mode"), fnv1a_canon("mode"));
                const bool isPar = zipParallel ||
                                   (rC >= PROJ_REG_NONE && rA >= PROJ_REG_NONE && rB >= PROJ_REG_NONE);
                schemas_[sid].stageMeta = pack_proj_regs(rC, rA, rB, rOff, rBl, rM, isPar);
            }
        }
        return sid;
    }

    // ========================================================================
    // GRAPH-TIER MULTI-PASS .ZIP BUNDLE REGISTRATION (0 HARDCODED EFFECTS!)
    // ========================================================================
    u16 schemaId = existingId;
    if (schemaId == 0u) {
        if (schemaCount_ + 1u >= MAX_SCHEMAS || graphCount_ + 1u >= 255u) return 0u;
        schemaId = static_cast<u16>(++schemaCount_);
    }
    if (schemaId >= schemas_.capacity()) [[unlikely]] schemas_.ensure_zeroed(schemaId + 1u);

    const u8 graphId = static_cast<u8>(++graphCount_);
    if (graphId >= graphs_.capacity()) [[unlikely]] graphs_.ensure_zeroed(static_cast<u32>(graphId) + 1u);
    EffectGraphDesc gDesc{};
    gDesc.schemaId = schemaId;

    // 1. Parse & Decode Embedded PNG Assets (synchronous C++20 -> RGBA8)
    gDesc.assetBegin = static_cast<u16>(assetUsed_);
    MultiArray<u32, 16> assetHashes{};
    u32 localAssetCnt = 0u;
    {
        u32 asS = 0u, asE = 0u;
        if (jr.field(rootPos, "assets", asS, asE) && jr.isObject(asS, asE)) {
            u32 cur = asS + 1u, ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> keyB{};
            MultiArray<char, 128> fileB{};
            while (localAssetCnt < 16u && jr.nextObjectField(cur, asE, ks, ke, vs, ve)) {
                u32 keyLen = 0u;
                if (!jr.readStringValue(ks, ke, keyB.data(), 64u, keyLen) || !jr.isObject(vs, ve)) continue;
                u32 fS = 0u, fE = 0u;
                if (!jr.field(vs, "file", fS, fE) || !jr.readStringValue(fS, fE, fileB.data(), 128u)) continue;
                zip::ZipEntry imgE{};
                if (!zv.find(fileB.data(), imgE) || imgE.uncompSize == 0u) continue;

                Span<const u8> pngView = zv.raw_stored_view(imgE);
                AlignedPtr<u8[]> pngCopy = make_unique_aligned_uninit<u8[]>(imgE.uncompSize);
                if (!pngCopy) continue;
                usize pngLen = 0u;
                if (!pngView.empty()) {
                    std::memcpy(pngCopy.get(), pngView.data(), imgE.uncompSize);
                    pngLen = imgE.uncompSize;
                } else {
                    if (!zv.extract(imgE, pngCopy.get(), imgE.uncompSize, pngLen) || pngLen == 0u) continue;
                }

                u32 iw = 0u, ih = 0u;
                if (!zip::peek_png_dimensions(Span<const u8>(pngCopy.get(), pngLen), iw, ih)) continue;

                if (assetPixelCount_ >= assetPixelCap_) {
                    const u32 newCap = (assetPixelCap_ == 0u) ? 16u : (assetPixelCap_ * 2u);
                    AlignedPtr<AssetPixelBuf[]> nextP = make_unique_aligned<AssetPixelBuf[]>(newCap);
                    for (u32 k = 0u; k < assetPixelCount_; ++k) {
                        nextP[k].png    = std::move(assetPixels_[k].png);
                        nextP[k].pngLen = assetPixels_[k].pngLen;
                    }
                    assetPixels_ = std::move(nextP);
                    assetPixelCap_ = newCap;
                }
                const u32 pIdx = assetPixelCount_++;
                assetPixels_[pIdx].png    = std::move(pngCopy);
                assetPixels_[pIdx].pngLen = static_cast<u32>(pngLen);

                u8 wrapMode = 0u;
                if (jr.field(vs, "wrap", fS, fE) && jr.hash_canon_value(fS, fE) == fnv1a_32_norm("repeat")) wrapMode = 1u;
                u8 filtMode = 0u;
                if (jr.field(vs, "filter", fS, fE) && jr.hash_canon_value(fS, fE) == fnv1a_32_norm("nearest")) filtMode = 1u;
                const bool flipY = read_json_bool(jr, vs, "flip_y", true);

                if (assetUsed_ + 1u > assets_.capacity()) assets_.ensure_zeroed(assetUsed_ + 1u);
                const u32 aHash = fnv1a_canon_n(keyB.data(), keyLen);
                assets_[assetUsed_++] = BundleAsset{
                    aHash, 0u, iw, ih, pIdx, wrapMode, filtMode,
                    static_cast<u8>(1u | (flipY ? 4u : 0u)), 0u, schemaId, 0u, 0u
                };
                assetHashes[localAssetCnt++] = aHash;
            }
        }
    }
    gDesc.assetCount = static_cast<u8>(localAssetCnt);

    // 2. Parse Options (root + nested "group" children -> EffectOption[], defaultRegs_, defaultBits!)
    const u16 paramBegin = static_cast<u16>(paramUsed_);
    const u32 defRegOff  = defaultUsed_;
    u32 regCursor = 0u;
    u8 nextGroupId = 0u;
    u8 nextBitIdx  = 0u;
    u8 gateRegIdx  = 0xFFu;
    u64 defaultBits = 0ULL;
    u16 storedParams = 0u;
    float tempDefs[MAX_EFFECT_FLOATS]{};

    // Local symbol table for resolving option & group names in prepass / emitters / passes
    struct OptSym { u32 fullHash; u16 regOff; u8 compCount; u8 bitIdx; u8 kind; u8 groupId; };
    MultiArray<OptSym, 96> optSyms{};
    u32 optSymCnt = 0u;
    MultiArray<u32, 32> groupNameHashes{};
    MultiArray<u8, 32>  groupBitIdxs{};
    MultiArray<u32, 128> pendingAliasHash{};
    MultiArray<u16, 128> pendingAliasSlot{};
    u32 pendingAliasCnt = 0u;

    auto parse_one_option = [&](u32 oStart, u8 parentGrpId, const char* parentGrpName) noexcept {
        if (storedParams >= 96u || paramUsed_ + 1u >= MAX_TOTAL_PARAMS) return;
        MultiArray<char, 64> keyB{}, uniB{}, strB{};
        u32 fS = 0u, fE = 0u, keyLen = 0u, uniLen = 0u;
        if (!jr.field(oStart, "key", fS, fE) || !jr.readStringValue(fS, fE, keyB.data(), 64u, keyLen) || keyLen == 0u) return;
        const u32 keyHash = fnv1a_canon_n(keyB.data(), keyLen);
        u32 uniHash = keyHash;
        if (jr.field(oStart, "uniform", fS, fE) && jr.readStringValue(fS, fE, uniB.data(), 64u, uniLen) && uniLen > 0u) {
            uniHash = fnv1a_canon_n(uniB.data(), uniLen);
        }
        ParamKind pk = ParamKind::Float;
        u8 comps = 1u;
        if (jr.field(oStart, "type", fS, fE)) {
            const u64 e = probe_hash_lut_raw<32>(kParamTypeLut, jr.hash_canon_value(fS, fE));
            if (e != 0ULL) {
                pk    = static_cast<ParamKind>(e & 0xFFu);
                comps = static_cast<u8>((e >> 8) & 0xFFu);
            }
        }

        u16 oFlags = 0u;
        if (read_json_bool(jr, oStart, "keyframable", false))   oFlags |= opt_f::KEYFRAMABLE;
        if (read_json_bool(jr, oStart, "srgb_to_lin", false))   oFlags |= opt_f::SRGB_TO_LIN;
        if (read_json_bool(jr, oStart, "affects_spec", false))  oFlags |= opt_f::AFFECTS_SPEC;
        if (read_json_bool(jr, oStart, "gate", false))          oFlags |= opt_f::IDENTITY_GATE;
        if (read_json_bool(jr, oStart, "custom_flag", false))   oFlags |= opt_f::CUSTOM_FLAG;

        float mnV = -1e30f, mxV = 1e30f;
        if (jr.field(oStart, "range", fS, fE) && jr.isArray(fS, fE)) {
            u32 rp = fS + 1u, rs = 0u, re = 0u;
            double a = 0.0, b = 1.0;
            if (jr.nextArrayValue(rp, fE, rs, re) && jr.valueNumber(rs, re, a) &&
                jr.nextArrayValue(rp, fE, rs, re) && jr.valueNumber(rs, re, b)) {
                mnV = static_cast<float>(a); mxV = static_cast<float>(b);
                oFlags |= opt_f::CLAMP_RANGE;
            }
        }

        u16 enumBegin = static_cast<u16>(enumUsed_);
        u8  enumCnt   = 0u;
        if (pk == ParamKind::Enum && jr.field(oStart, "values", fS, fE) && jr.isArray(fS, fE)) {
            u32 vp = fS + 1u, vs = 0u, ve = 0u;
            while (jr.nextArrayValue(vp, fE, vs, ve)) {
                if (!jr.isArray(vs, ve)) continue;
                u32 ip = vs + 1u, ls = 0u, le = 0u, ns = 0u, ne = 0u, strLen = 0u;
                double nv = 0.0;
                if (jr.nextArrayValue(ip, ve, ls, le) && jr.readStringValue(ls, le, strB.data(), 64u, strLen) &&
                    jr.nextArrayValue(ip, ve, ns, ne) && jr.valueNumber(ns, ne, nv)) {
                    if (enumUsed_ + 1u > enumEntries_.capacity()) enumEntries_.ensure_zeroed(enumUsed_ + 1u);
                    const u32 lOff = alloc_name(strB.data(), strLen);
                    enumEntries_[enumUsed_++] = OptionEnumEntry{ fnv1a_canon_n(strB.data(), strLen), lOff, static_cast<float>(nv), 0u };
                    ++enumCnt;
                }
            }
        }

        u16 myRegOff = 0xFFFFu;
        u8  myBitIdx = 0xFFu;
        u8  myUiOrd  = static_cast<u8>(storedParams);
        if (pk == ParamKind::Group) {
            myUiOrd = nextGroupId++;
            myBitIdx = (nextBitIdx < 64u) ? (nextBitIdx++) : 0xFFu;
            oFlags |= opt_f::INLINE_GROUP;
            gDesc.flags |= 1u;
            const bool defOn = read_json_bool(jr, oStart, "default", false);
            if (defOn && myBitIdx < 64u) { defaultBits |= (1ULL << myBitIdx); oFlags |= opt_f::DEFAULT_ON; }
            if (myUiOrd < 32u) { groupNameHashes[myUiOrd] = keyHash; groupBitIdxs[myUiOrd] = myBitIdx; }
        } else {
            if (regCursor + comps > MAX_EFFECT_FLOATS) return;
            myRegOff = static_cast<u16>(regCursor);
            regCursor += comps;
            if (pk == ParamKind::Bool || (oFlags & opt_f::CUSTOM_FLAG) != 0u) {
                myBitIdx = (nextBitIdx < 64u) ? (nextBitIdx++) : 0xFFu;
            }
            // Parse default value
            if (jr.field(oStart, "default", fS, fE)) {
                u32 strLen = 0u;
                if (pk == ParamKind::Bool) {
                    const bool bv = read_json_bool(jr, oStart, "default", false);
                    tempDefs[myRegOff] = bv ? 1.0f : 0.0f;
                    if (bv && myBitIdx < 64u) { defaultBits |= (1ULL << myBitIdx); oFlags |= opt_f::DEFAULT_ON; }
                } else if (pk == ParamKind::Enum) {
                    double dv = 0.0;
                    if (jr.valueNumber(fS, fE, dv)) {
                        tempDefs[myRegOff] = static_cast<float>(dv);
                    } else if (jr.readStringValue(fS, fE, strB.data(), 64u, strLen)) {
                        const u32 lh = fnv1a_canon_n(strB.data(), strLen);
                        for (u32 ei = enumBegin; ei < static_cast<u32>(enumBegin) + enumCnt; ++ei) {
                            if (enumEntries_[ei].labelHash == lh) { tempDefs[myRegOff] = enumEntries_[ei].value; break; }
                        }
                    }
                } else if (jr.isArray(fS, fE)) {
                    u32 ap2 = fS + 1u, es = 0u, ee = 0u;
                    u8 c = 0u;
                    while (c < comps && jr.nextArrayValue(ap2, fE, es, ee)) {
                        double dv = 0.0;
                        if (jr.valueNumber(es, ee, dv)) tempDefs[myRegOff + c] = static_cast<float>(dv);
                        ++c;
                    }
                } else if (pk == ParamKind::Color && jr.readStringValue(fS, fE, strB.data(), 32u, strLen)) {
                    float rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    if (parse_hex_color(StringSpan{strB.data(), strLen}, rgba, (oFlags & opt_f::SRGB_TO_LIN) != 0u)) {
                        for (u8 c = 0u; c < comps; ++c) tempDefs[myRegOff + c] = rgba[c];
                    }
                } else {
                    double dv = 0.0;
                    if (jr.valueNumber(fS, fE, dv)) {
                        for (u8 c = 0u; c < comps; ++c) tempDefs[myRegOff + c] = static_cast<float>(dv);
                    }
                }
            }
            if ((oFlags & opt_f::IDENTITY_GATE) != 0u && gateRegIdx == 0xFFu && comps == 1u) {
                gateRegIdx = static_cast<u8>(myRegOff);
            }
        }

        if (paramUsed_ + 1u > params_.capacity()) params_.ensure_zeroed(paramUsed_ + 1u);
        const u32 nOff = alloc_name(keyB.data(), keyLen);
        const u16 pSlotIdx = static_cast<u16>(paramUsed_);
        params_[paramUsed_++] = EffectOption{
            keyHash, uniHash, nOff, myRegOff, oFlags, mnV, mxV,
            static_cast<u8>(pk), comps, parentGrpId, myBitIdx, enumBegin, enumCnt, myUiOrd
        };
        ++storedParams;

        // Defer option & alias indexing until Step 7 commit (atomic hot-reload on malformed .zip!)
        if (jr.field(oStart, "aliases", fS, fE) && jr.isArray(fS, fE)) {
            u32 ap2 = fS + 1u, es = 0u, ee = 0u;
            while (jr.nextArrayValue(ap2, fE, es, ee)) {
                u32 al = 0u;
                if (jr.readStringValue(es, ee, strB.data(), 64u, al) && al > 0u && pendingAliasCnt < 128u) {
                    pendingAliasHash[pendingAliasCnt] = fnv1a_canon_n(strB.data(), al);
                    pendingAliasSlot[pendingAliasCnt] = pSlotIdx;
                    ++pendingAliasCnt;
                }
            }
        }

        // Record local symbol ("key" or "group.key") for manifest resolution
        if (optSymCnt < 96u) {
            MultiArray<char, 96> fullName{};
            u32 fullLen = 0u;
            if (parentGrpName && parentGrpName[0]) {
                const int fn = std::snprintf(fullName.data(), 96u, "%s.%.*s", parentGrpName, static_cast<int>(keyLen), keyB.data());
                fullLen = (fn > 0) ? min<u32>(static_cast<u32>(fn), 95u) : 0u;
            } else {
                fullLen = min<u32>(keyLen, 95u);
                std::memcpy(fullName.data(), keyB.data(), fullLen);
                fullName[fullLen] = '\0';
            }
            optSyms[optSymCnt++] = OptSym{ fnv1a_lower_n(fullName.data(), fullLen), myRegOff, comps, myBitIdx, static_cast<u8>(pk), parentGrpId };
        }
    };

    {
        u32 optS = 0u, optE = 0u;
        if (jr.field(rootPos, "options", optS, optE) && jr.isArray(optS, optE)) {
            u32 op = optS + 1u, os = 0u, oe = 0u;
            while (jr.nextArrayValue(op, optE, os, oe)) {
                if (!jr.isObject(os, oe)) continue;
                const u16 beforeIdx = static_cast<u16>(paramUsed_);
                parse_one_option(os, 0xFFu, nullptr);
                if (paramUsed_ > beforeIdx && params_[beforeIdx].kind == static_cast<u8>(ParamKind::Group)) {
                    const u8 gIdx = params_[beforeIdx].uiOrder;
                    const char* gName = namePool_.data() + params_[beforeIdx].nameOff;
                    u32 chS = 0u, chE = 0u;
                    if (jr.field(os, "children", chS, chE) && jr.isArray(chS, chE)) {
                        u32 cp = chS + 1u, cs = 0u, ce = 0u;
                        while (jr.nextArrayValue(cp, chE, cs, ce)) {
                            if (jr.isObject(cs, ce)) parse_one_option(cs, gIdx, gName);
                        }
                    }
                }
            }
        }
    }

    const u8 floatCount = static_cast<u8>((regCursor + 3u) & ~3u);
    const u8 tapeVec4Count = static_cast<u8>(1u + (floatCount >> 2));
    if (defaultUsed_ + floatCount > MAX_DEFAULT_FLOATS) return 0u;
    if (floatCount > 0u && defaultUsed_ + floatCount > defaultRegs_.capacity()) {
        defaultRegs_.ensure_zeroed(defaultUsed_ + floatCount);
    }
    if (floatCount > 0u) {
        std::memcpy(defaultRegs_.data() + defRegOff, tempDefs, static_cast<usize>(floatCount) * sizeof(float));
        defaultUsed_ += floatCount;
    }
    gDesc.defaultBits = defaultBits;

    auto find_opt_sym = [&](StringSpan path, u8& outLane) noexcept -> const OptSym* {
        outLane = 0u;
        if (path.empty()) return nullptr;
        const u32 len = path.length;
        const u32 h0 = fnv1a_lower_n(path.data, len);
        for (u32 i = 0u; i < optSymCnt; ++i) if (optSyms[i].fullHash == h0) return &optSyms[i];
        // Check trailing .x / .y / .z / .w
        if (len > 2u && path.data[len - 2u] == '.') {
            const char lc = path.data[len - 1u];
            if (lc == 'x' || lc == 'r') outLane = 0u;
            else if (lc == 'y' || lc == 'g') outLane = 1u;
            else if (lc == 'z' || lc == 'b') outLane = 2u;
            else if (lc == 'w' || lc == 'a') outLane = 3u;
            else return nullptr;
            const u32 h1 = fnv1a_lower_n(path.data, len - 2u);
            for (u32 i = 0u; i < optSymCnt; ++i) if (optSyms[i].fullHash == h1) return &optSyms[i];
        }
        return nullptr;
    };

    // 3. Parse PrePass VM Tapes (compile @opt / @bit / @scr / @out -> 32-bit vm::VM bytecode ONCE!)
    struct ScrSym { u32 nameHash; u16 base; u16 floats; };
    MultiArray<ScrSym, 64> scrSyms{};
    u32 scrSymCnt = 0u;
    u16 scrCursor = 0u;
    auto find_scr_sym = [&](StringSpan name) noexcept -> const ScrSym* {
        const u32 h = fnv1a_lower_n(name.data, name.length);
        for (u32 i = 0u; i < scrSymCnt; ++i) if (scrSyms[i].nameHash == h) return &scrSyms[i];
        return nullptr;
    };

    gDesc.prePassBegin = static_cast<u16>(prepassUsed_);
    u8 localPreCnt = 0u;
    {
        u32 ppS = 0u, ppE = 0u;
        if (jr.field(rootPos, "prepass", ppS, ppE) && jr.isArray(ppS, ppE)) {
            u32 pp = ppS + 1u, ps = 0u, pe = 0u;
            AlignedPtr<char[]> rawExpr = make_unique_aligned_uninit<char[]>(8192u);
            AlignedPtr<char[]> expExpr = make_unique_aligned_uninit<char[]>(16384u);
            while (jr.nextArrayValue(pp, ppE, ps, pe)) {
                if (!jr.isObject(ps, pe)) continue;
                const u16 myScrBase = scrCursor;
                u32 fS = 0u, fE = 0u;
                // Allocate named output scratch slots ("iters", "uP[7]" -> 28 floats, "uS0[10]" -> 40 floats)
                if (jr.field(ps, "out", fS, fE) && jr.isArray(fS, fE)) {
                    u32 op = fS + 1u, os = 0u, oe = 0u;
                    MultiArray<char, 64> oname{};
                    while (jr.nextArrayValue(op, fE, os, oe)) {
                        u32 oLen = 0u;
                        if (!jr.readStringValue(os, oe, oname.data(), 64u, oLen) || oLen == 0u) continue;
                        u16 allocF = 1u;
                        u32 nameLen = oLen;
                        for (u32 ci = 0u; ci < oLen; ++ci) {
                            if (oname[ci] == '[') {
                                nameLen = ci;
                                const int vec4s = std::atoi(oname.data() + ci + 1u);
                                if (vec4s > 0) allocF = static_cast<u16>(vec4s * 4);
                                break;
                            }
                        }
                        if (scrCursor + allocF > GRAPH_FRAME_SCRATCH_FLOATS) break;
                        if (scrSymCnt < 64u) {
                            scrSyms[scrSymCnt++] = ScrSym{ fnv1a_lower_n(oname.data(), nameLen), scrCursor, allocF };
                        }
                        scrCursor += allocF;
                    }
                }
                const u16 myScrFloats = scrCursor - myScrBase;

                u16 loopCnt = 1u;
                u8  strideF = 0u;
                u8  condBit = 0xFFu;
                double dv = 0.0;
                if (jr.field(ps, "loop", fS, fE) && jr.valueNumber(fS, fE, dv) && dv >= 1.0) {
                    loopCnt = static_cast<u16>(dv + 0.5);
                }
                if (jr.field(ps, "stride", fS, fE) && jr.valueNumber(fS, fE, dv) && dv >= 0.0) {
                    strideF = static_cast<u8>(dv + 0.5);
                }
                if (jr.field(ps, "cond_bit", fS, fE)) {
                    MultiArray<char, 64> cb{};
                    u32 cbLen = 0u;
                    if (jr.readStringValue(fS, fE, cb.data(), 64u, cbLen)) {
                        u8 lane = 0u;
                        if (const OptSym* osym = find_opt_sym(StringSpan{cb.data(), cbLen}, lane)) condBit = osym->bitIdx;
                    }
                }

                u32 rawLen = 0u;
                if (!jr.field(ps, "expr", fS, fE) || !jr.readStringValue(fS, fE, rawExpr.get(), 8192u, rawLen)) continue;

                // Expand @opt.<sym>, @bit.<sym>, @scr.<sym>[k], @out.<sym>[k] -> p[N], b[N], s[N], arr[N]
                u32 w = 0u;
                const char* q = rawExpr.get();
                const char* const qEnd = q + rawLen;
                while (q < qEnd && w + 32u < 16384u) {
                    if (*q == '@' && (qEnd - q) >= 5 && q[4] == '.') {
                        const u32 tagH = fnv1a_32_norm_n(q + 1, 3u);
                        if (tagH == fnv1a_32_norm("opt") || tagH == fnv1a_32_norm("bit") ||
                            tagH == fnv1a_32_norm("scr") || tagH == fnv1a_32_norm("out")) {
                            const char* ns = q + 5;
                            const char* ne = ns;
                            while (ne < qEnd && (is_ident_char(*ne) || *ne == '.')) ++ne;
                            const StringSpan symSp{ns, static_cast<u32>(ne - ns)};
                            u32 elemOff = 0u;
                            if (ne < qEnd && *ne == '[') {
                                ++ne;
                                elemOff = static_cast<u32>(std::atoi(ne));
                                while (ne < qEnd && *ne != ']') ++ne;
                                if (ne < qEnd && *ne == ']') ++ne;
                            }
                            char rep[32]{};
                            int rLen = 0;
                            if (tagH == fnv1a_32_norm("opt")) {
                                u8 lane = 0u;
                                const OptSym* osym = find_opt_sym(symSp, lane);
                                const u32 idx = osym ? (static_cast<u32>(osym->regOff) + lane + elemOff) : 0u;
                                rLen = std::snprintf(rep, sizeof(rep), "p[%u]", idx);
                            } else if (tagH == fnv1a_32_norm("bit")) {
                                u8 lane = 0u;
                                const OptSym* osym = find_opt_sym(symSp, lane);
                                const u32 idx = (osym && osym->bitIdx < 64u) ? osym->bitIdx : 0u;
                                rLen = std::snprintf(rep, sizeof(rep), "b[%u]", idx);
                            } else if (tagH == fnv1a_32_norm("scr")) {
                                const ScrSym* ssym = find_scr_sym(symSp);
                                const u32 idx = ssym ? (static_cast<u32>(ssym->base) + elemOff) : 0u;
                                rLen = std::snprintf(rep, sizeof(rep), "s[%u]", idx);
                            } else { // @out.
                                const ScrSym* ssym = find_scr_sym(symSp);
                                const u32 rel = ssym ? (static_cast<u32>(ssym->base - myScrBase) + elemOff) : elemOff;
                                rLen = std::snprintf(rep, sizeof(rep), "arr[%u]", rel);
                            }
                            if (rLen > 0) {
                                const u32 cpy = min<u32>(static_cast<u32>(rLen), 16383u - w);
                                std::memcpy(expExpr.get() + w, rep, cpy);
                                w += cpy;
                            }
                            q = ne;
                            continue;
                        }
                    }
                    expExpr[w++] = *q++;
                }
                expExpr[w] = '\0';

                const u16 tapeId = vm::VM::get().compile(StringSpan{expExpr.get(), w}, static_cast<u8>(HK_FX_UPD));
                if (tapeId == 0u) continue;
                if (prepassUsed_ + 1u > prepasses_.capacity()) prepasses_.ensure_zeroed(prepassUsed_ + 1u);
                prepasses_[prepassUsed_++] = PrePassDesc{
                    tapeId, myScrBase, myScrFloats, loopCnt, strideF, condBit, 0u, 0u, {0u,0u,0u,0u,0u}
                };
                ++localPreCnt;
            }
        }
    }
    gDesc.prePassCount = localPreCnt;

    // 4. Parse Virtual Render Targets ("rts")
    gDesc.rtBegin = static_cast<u16>(rtUsed_);
    MultiArray<u32, 16> rtHashes{};
    u32 localRtCnt = 0u;
    {
        u32 rtS = 0u, rtE = 0u;
        if (jr.field(rootPos, "rts", rtS, rtE) && jr.isArray(rtS, rtE)) {
            u32 rp = rtS + 1u, rs = 0u, re = 0u;
            MultiArray<char, 64> sB{};
            while (localRtCnt < 16u && jr.nextArrayValue(rp, rtE, rs, re)) {
                if (!jr.isObject(rs, re)) continue;
                u32 fS = 0u, fE = 0u, sLen = 0u;
                if (!jr.field(rs, "id", fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) continue;
                RtDecl rd{};
                rd.rtId = static_cast<u8>(localRtCnt);
                rd.nameHash = fnv1a_canon_n(sB.data(), sLen);
                rd.refRtW = 0xFFu; rd.refRtH = 0xFFu;
                rd.mipCountMax = 1u;
                if (jr.field(rs, "size", fS, fE)) {
                    const u8 sm = probe_hash_lut<16>(kRtSizeLut, jr.hash_canon_value(fS, fE), 0xFFu);
                    if (sm != 0xFFu) {
                        rd.sizeMode = sm;
                        if (sm == static_cast<u8>(RtSizeMode::MipChain)) rd.mipCountMax = 8u;
                    }
                }
                if (jr.field(rs, "format", fS, fE)) {
                    rd.format = probe_hash_lut<8>(kRtFmtLut, jr.hash_canon_value(fS, fE), rd.format);
                }
                if (jr.field(rs, "filter", fS, fE) && jr.hash_canon_value(fS, fE) == fnv1a_32_norm("nearest")) {
                    rd.filterWrap |= 1u;
                }
                if (jr.field(rs, "wrap", fS, fE) && jr.hash_canon_value(fS, fE) == fnv1a_32_norm("repeat")) {
                    rd.filterWrap |= 2u;
                }
                double dv = 0.0;
                if (jr.field(rs, "max_levels", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.mipCountMax = static_cast<u8>(clamp<i32>(static_cast<i32>(dv), 1, 8));
                if (jr.field(rs, "w", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.fixedW = static_cast<u16>(dv);
                if (jr.field(rs, "h", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.fixedH = static_cast<u16>(dv);
                if (jr.field(rs, "ref_w", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) rd.refRtW = parse_rt_ref(StringSpan{sB.data(), sLen}, rtHashes, localRtCnt);
                if (jr.field(rs, "ref_h", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) rd.refRtH = parse_rt_ref(StringSpan{sB.data(), sLen}, rtHashes, localRtCnt);

                if (rtUsed_ + 1u > rts_.capacity()) rts_.ensure_zeroed(rtUsed_ + 1u);
                rts_[rtUsed_++] = rd;
                rtHashes[localRtCnt++] = rd.nameHash;
            }
        }
    }
    gDesc.rtCount = static_cast<u8>(localRtCnt);

    // 5. Parse Stateless Emitters ("emitters")
    gDesc.emitterBegin = static_cast<u16>(emitterUsed_);
    MultiArray<u32, 8> emitterHashes{};
    u32 localEmCnt = 0u;
    {
        u32 emS = 0u, emE = 0u;
        if (jr.field(rootPos, "emitters", emS, emE) && jr.isArray(emS, emE)) {
            u32 ep = emS + 1u, es = 0u, ee = 0u;
            MultiArray<char, 64> sB{};
            auto opt_reg = [&](u32 objS, const char* fld, u8 extraLane = 0u) noexcept -> u16 {
                u32 fS = 0u, fE = 0u, sLen = 0u;
                if (!jr.field(objS, fld, fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) return 0xFFFFu;
                u8 lane = 0u;
                const OptSym* osym = find_opt_sym(StringSpan{sB.data(), sLen}, lane);
                return (osym && osym->regOff != 0xFFFFu) ? static_cast<u16>(osym->regOff + lane + extraLane) : 0xFFFFu;
            };
            while (localEmCnt < 8u && jr.nextArrayValue(ep, emE, es, ee)) {
                if (!jr.isObject(es, ee)) continue;
                u32 fS = 0u, fE = 0u, sLen = 0u;
                if (!jr.field(es, "id", fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) continue;
                emitterHashes[localEmCnt] = fnv1a_canon_n(sB.data(), sLen);

                EmitterDesc ed{};
                ed.geomMode = static_cast<u8>(EmitterGeomMode::MotionRibbon);
                ed.histSamples = 10u; ed.preSteps = 8u; ed.maxParticles = 128u;
                ed.prewarmBitIdx = 0xFFFFu;
                ed.trailSpanSec = 0.62f; ed.noiseFreq = 0.85f; ed.noiseXWeight = 2.0f;
                ed.noiseYWeight = 0.25f; ed.fadeInFrac = 0.08f; ed.fadeOutFrac = 0.22f;
                ed.spawnBoxX = 0.0f; ed.spawnBoxY = 0.0f;
                ed.velYMin = 0.0f; ed.velYMax = 0.0f;
                ed.speedModifier = 1.0f; ed.radialScale = 0.35f; ed.widthScale = 0.36f;
                ed.sizeSlope0 = 0.0f; ed.sizeSlope1 = 0.0f;
                ed.noiseScroll = 0.0f; ed.noisePosAmt = 1.0f; ed.sizeCapFrac = 0.32f;
                ed.simDt = 1.0f / 60.0f; ed.curlGain = 3.5f;
                if (jr.field(es, "mode", fS, fE)) {
                    ed.geomMode = probe_hash_lut<8>(kEmModeLut, jr.hash_canon_value(fS, fE), ed.geomMode);
                }
                double dv = 0.0;
                if (jr.field(es, "hist_samples", fS, fE) && jr.valueNumber(fS, fE, dv)) ed.histSamples = static_cast<u8>(clamp<i32>(static_cast<i32>(dv), 2, 192));
                if (jr.field(es, "pre_steps", fS, fE) && jr.valueNumber(fS, fE, dv)) ed.preSteps = static_cast<u8>(clamp<i32>(static_cast<i32>(dv), 0, 32));
                if (jr.field(es, "max_particles", fS, fE) && jr.valueNumber(fS, fE, dv)) ed.maxParticles = static_cast<u16>(clamp<i32>(static_cast<i32>(dv), 1, 512));
                if (read_json_bool(jr, es, "taper_tip", true))            ed.flags |= 2u;
                if (read_json_bool(jr, es, "mitered", false))             ed.flags |= 4u;
                if (read_json_bool(jr, es, "size_affects_life", false))   ed.flags |= 8u;
                if (read_json_bool(jr, es, "uv_along_x", false))          ed.flags |= 16u;
                if (read_json_bool(jr, es, "const_trail_alpha", false))   ed.flags |= 128u;
                if (read_json_bool(jr, es, "dir_x_random", false))        ed.extraFlags |= 1u;
                if (read_json_bool(jr, es, "fixed_step", false))          ed.extraFlags |= 2u;
                if (read_json_bool(jr, es, "curl_noise", false))          ed.extraFlags |= 4u;
                if (read_json_bool(jr, es, "keep_trail_on_death", false)) ed.extraFlags |= 8u;
                if (read_json_bool(jr, es, "arc_len_uv", false))          ed.extraFlags |= 16u;
                if (read_json_bool(jr, es, "uniform_trail_width", false)) ed.extraFlags |= 32u;
                if (read_json_bool(jr, es, "sort_oldest_first", false))   ed.extraFlags |= 64u;
                if (jr.field(es, "prewarm", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(StringSpan{sB.data(), sLen}, ln); osym && osym->bitIdx < 64u) {
                        ed.prewarmBitIdx = osym->bitIdx;
                        ed.flags |= 1u;
                    }
                }
                ed.rRate       = opt_reg(es, "rate");
                ed.rSpeedScale = opt_reg(es, "speed_scale");
                ed.rLifeMin    = opt_reg(es, "life", 0u);
                ed.rLifeMax    = opt_reg(es, "life", 1u);
                ed.rSizeMin    = opt_reg(es, "size", 0u);
                ed.rSizeMax    = opt_reg(es, "size", 1u);
                ed.rSpeedMin   = opt_reg(es, "speed", 0u);
                ed.rSpeedMax   = opt_reg(es, "speed", 1u);
                ed.rSpread     = opt_reg(es, "spread");
                ed.rScale      = opt_reg(es, "scale");
                ed.rDirX       = opt_reg(es, "dir_x");
                ed.rRadial     = opt_reg(es, "radial");
                ed.rOffsetY    = opt_reg(es, "offset_y");
                ed.rNoiseAmp   = opt_reg(es, "noise_amp");
                ed.rSeed       = opt_reg(es, "seed");
                if (jr.field(es, "trail_span", fS, fE) && jr.valueNumber(fS, fE, dv))     ed.trailSpanSec  = static_cast<float>(dv);
                if (jr.field(es, "noise_freq", fS, fE) && jr.valueNumber(fS, fE, dv))     ed.noiseFreq     = static_cast<float>(dv);
                if (jr.field(es, "noise_x", fS, fE) && jr.valueNumber(fS, fE, dv))        ed.noiseXWeight  = static_cast<float>(dv);
                if (jr.field(es, "noise_y", fS, fE) && jr.valueNumber(fS, fE, dv))        ed.noiseYWeight  = static_cast<float>(dv);
                if (jr.field(es, "fade_in", fS, fE) && jr.valueNumber(fS, fE, dv))        ed.fadeInFrac    = static_cast<float>(dv);
                if (jr.field(es, "fade_out", fS, fE) && jr.valueNumber(fS, fE, dv))       ed.fadeOutFrac   = static_cast<float>(dv);
                if (jr.field(es, "speed_modifier", fS, fE) && jr.valueNumber(fS, fE, dv)) ed.speedModifier = static_cast<float>(dv);
                if (jr.field(es, "radial_scale", fS, fE) && jr.valueNumber(fS, fE, dv))   ed.radialScale   = static_cast<float>(dv);
                if (jr.field(es, "width_scale", fS, fE) && jr.valueNumber(fS, fE, dv))    ed.widthScale    = static_cast<float>(dv);
                if (jr.field(es, "noise_scroll", fS, fE) && jr.valueNumber(fS, fE, dv))   ed.noiseScroll   = static_cast<float>(dv);
                if (jr.field(es, "noise_pos_amt", fS, fE) && jr.valueNumber(fS, fE, dv))  ed.noisePosAmt   = static_cast<float>(dv);
                if (jr.field(es, "size_cap_frac", fS, fE) && jr.valueNumber(fS, fE, dv))  ed.sizeCapFrac   = static_cast<float>(dv);
                if (jr.field(es, "sim_dt", fS, fE) && jr.valueNumber(fS, fE, dv))         ed.simDt         = clamp(static_cast<float>(dv), 0.004f, 0.1f);
                if (jr.field(es, "curl_gain", fS, fE) && jr.valueNumber(fS, fE, dv))      ed.curlGain      = clamp(static_cast<float>(dv), 0.1f, 20.0f);
                auto read_pair = [&](const char* key, float& outA, float& outB) noexcept -> bool {
                    u32 aS = 0u, aE = 0u;
                    if (!jr.field(es, key, aS, aE) || !jr.isArray(aS, aE)) return false;
                    u32 ap = aS + 1u, vs = 0u, ve = 0u;
                    double a = 0.0, b = 0.0;
                    if (jr.nextArrayValue(ap, aE, vs, ve) && jr.valueNumber(vs, ve, a) &&
                        jr.nextArrayValue(ap, aE, vs, ve) && jr.valueNumber(vs, ve, b)) {
                        outA = static_cast<float>(a);
                        outB = static_cast<float>(b);
                        return true;
                    }
                    return false;
                };
                if (read_pair("spawn_box", ed.spawnBoxX, ed.spawnBoxY) && ed.spawnBoxX > 0.0f && ed.spawnBoxY > 0.0f) {
                    ed.flags |= 32u;
                }
                read_pair("vel_y", ed.velYMin, ed.velYMax);
                if (read_pair("size_slopes", ed.sizeSlope0, ed.sizeSlope1)) {
                    ed.flags |= 64u;
                }

                if (emitterUsed_ + 1u > emitters_.capacity()) emitters_.ensure_zeroed(emitterUsed_ + 1u);
                emitters_[emitterUsed_++] = ed;
                ++localEmCnt;
            }
        }
    }
    gDesc.emitterCount = static_cast<u8>(localEmCnt);

    // 6. Parse RenderGraph Passes + Extract referenced .glsl files from ZIP
    const u16 passSliceBegin = static_cast<u16>(passUsed_);
    u8 storedPassSlices = 0u;
    MultiArray<MultiArray<u32, 2>, 32> loadedShaders{}; // [0]=pathHash, [1]=passIdx
    u32 loadedShaderCnt = 0u;

    auto load_zip_shader = [&](StringSpan relPath) noexcept -> u16 {
        if (relPath.empty()) return 0xFFFFu;
        const u32 ph = fnv1a_lower_n(relPath.data, relPath.length);
        for (u32 i = 0u; i < loadedShaderCnt; ++i) {
            if (loadedShaders[i][0] == ph) return static_cast<u16>(loadedShaders[i][1]);
        }
        zip::ZipEntry se{};
        if (!zv.find(relPath.data, se) || se.uncompSize == 0u || se.uncompSize > SHADER_SCRATCH_CAP) return 0xFFFFu;
        AlignedPtr<char[]> buf = make_unique_aligned_uninit<char[]>(se.uncompSize + 1u);
        if (!buf) return 0xFFFFu;
        usize outL = 0u;
        if (!zv.extract(se, reinterpret_cast<u8*>(buf.get()), se.uncompSize, outL)) return 0xFFFFu;
        buf[outL] = '\0';
        const u16 pidx = store_pass_source(schemaId, fnv1a_canon_span(relPath), buf.get(), static_cast<u32>(outL));
        if (pidx != 0xFFFFu) {
            ++storedPassSlices;
            if (loadedShaderCnt < 32u) loadedShaders[loadedShaderCnt++] = {{ ph, pidx }};
        }
        return pidx;
    };

    auto parse_one_pass = [&](u32 pStart) noexcept -> bool {
        PassNode pn{};
        pn.vsPassIdx = 0xFFFFu;
        pn.fsPassIdx = 0xFFFFu;
        pn.outRefW   = 0xFFu;
        pn.outRefH   = 0xFFu;
        pn.altCondBit = 0xFFu;
        u32 fS = 0u, fE = 0u, sLen = 0u;
        MultiArray<char, 128> sB{};

        if (jr.field(pStart, "vs", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u, sLen)) {
            pn.vsPassIdx = load_zip_shader(StringSpan{sB.data(), sLen});
        }
        if (jr.field(pStart, "fs", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u, sLen)) {
            pn.fsPassIdx = load_zip_shader(StringSpan{sB.data(), sLen});
        }
        if (pn.fsPassIdx == 0xFFFFu) return false;

        if (jr.field(pStart, "exec", fS, fE) && jr.hash_canon_value(fS, fE) == fnv1a_32_norm("emitter")) {
            pn.execKind = static_cast<u8>(PassExecKind::EmitterMesh);
        }
        if (jr.field(pStart, "emitter", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) {
            const u32 eh = fnv1a_canon_n(sB.data(), sLen);
            for (u32 i = 0u; i < localEmCnt; ++i) if (emitterHashes[i] == eh) { pn.emitterIdx = static_cast<u8>(i); break; }
        }
        if (read_json_bool(jr, pStart, "reuse_mesh", false)) pn.flags |= 1u;
        if (read_json_bool(jr, pStart, "clear_empty", false)) pn.flags |= 2u;

        if (jr.field(pStart, "blend", fS, fE)) {
            pn.blendMode = probe_hash_lut<16>(kPassBlendLut, jr.hash_canon_value(fS, fE), pn.blendMode);
        }
        if (jr.field(pStart, "clear", fS, fE)) {
            pn.clearMode = probe_hash_lut<8>(kPassClearLut, jr.hash_canon_value(fS, fE), pn.clearMode);
        }

        // Condition ("bit:trail", "bit_clear:trail2", "scratch_gt:spread", "any_or_reg:static1,static2,dynamic,trail|blur|!trail2")
        if (jr.field(pStart, "cond", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u, sLen)) {
            u32 col = 0u;
            while (col < sLen && sB[col] != ':') ++col;
            if (col < sLen) {
                const u32 pfxH = fnv1a_32_norm_n(sB.data(), col);
                const StringSpan arg{sB.data() + col + 1u, sLen - col - 1u};
                if (pfxH == fnv1a_32_norm("bit")) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(arg, ln); osym && osym->bitIdx < 64u) {
                        pn.condKind = static_cast<u8>(PassCondKind::BitSet);
                        pn.condSrc  = osym->bitIdx;
                    }
                } else if (pfxH == fnv1a_32_norm("bit_clear")) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(arg, ln); osym && osym->bitIdx < 64u) {
                        pn.condKind = static_cast<u8>(PassCondKind::BitClear);
                        pn.condSrc  = osym->bitIdx;
                    }
                } else if (pfxH == fnv1a_32_norm("scratch_gt")) {
                    if (const ScrSym* ssym = find_scr_sym(arg)) {
                        pn.condKind = static_cast<u8>(PassCondKind::ScratchGtEps);
                        pn.condSrc  = static_cast<u8>(ssym->base);
                    }
                } else if (pfxH == fnv1a_32_norm("any_or_reg")) {
                    pn.condKind = static_cast<u8>(PassCondKind::AnyBitsOrRegGtOrBitClear);
                    pn.condSrc  = 0xFFu;
                    pn.altCondBit = 0xFFu;
                    u32 b1 = 0u;
                    while (b1 < arg.length && arg.data[b1] != '|') ++b1;
                    u32 p = 0u;
                    while (p < b1) {
                        u32 cm = p;
                        while (cm < b1 && arg.data[cm] != ',') ++cm;
                        u8 ln = 0u;
                        if (const OptSym* osym = find_opt_sym(StringSpan{arg.data + p, cm - p}, ln); osym && osym->bitIdx < 32u) {
                            pn.condMask |= (1u << osym->bitIdx);
                        }
                        p = (cm < b1) ? (cm + 1u) : b1;
                    }
                    if (b1 < arg.length) {
                        const u32 rStart = b1 + 1u;
                        u32 b2 = rStart;
                        while (b2 < arg.length && arg.data[b2] != '|') ++b2;
                        u8 ln = 0u;
                        if (const OptSym* osym = find_opt_sym(StringSpan{arg.data + rStart, b2 - rStart}, ln); osym && osym->regOff != 0xFFFFu) {
                            pn.condSrc = static_cast<u8>(osym->regOff);
                        }
                        if (b2 + 1u < arg.length && arg.data[b2 + 1u] == '!') {
                            if (const OptSym* osym = find_opt_sym(StringSpan{arg.data + b2 + 2u, arg.length - (b2 + 2u)}, ln); osym && osym->bitIdx < 64u) {
                                pn.altCondBit = osym->bitIdx;
                            }
                        }
                    }
                }
            }
        }

        // Inputs: { "samplerName": "scene" | "prev_or_scene" | "asset:noise" | "rt:mip[i]" | "rt:tmpH" }
        if (jr.field(pStart, "in", fS, fE) && jr.isObject(fS, fE)) {
            u32 ic = fS + 1u, ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            u32 unit = 0u;
            MultiArray<char, 64> sampB{}, srcB{};
            while (unit < 4u && jr.nextObjectField(ic, fE, ks, ke, vs, ve)) {
                u32 sampLen = 0u, srcLen = 0u;
                if (!jr.readStringValue(ks, ke, sampB.data(), 64u, sampLen) ||
                    !jr.readStringValue(vs, ve, srcB.data(), 64u, srcLen)) continue;
                pn.samplerNames[unit] = alloc_name(sampB.data(), sampLen);
                u32 col = 0u;
                while (col < srcLen && srcB[col] != ':') ++col;
                if (col == srcLen) {
                    const u32 sh = fnv1a_32_norm_n(srcB.data(), srcLen);
                    if (sh == fnv1a_32_norm("scene")) pn.inKind[unit] = static_cast<u8>(TexSourceKind::SceneInput);
                    else if (sh == fnv1a_32_norm("prev_or_scene")) pn.inKind[unit] = static_cast<u8>(TexSourceKind::PrevOrScene);
                } else {
                    const u32 pfxH = fnv1a_32_norm_n(srcB.data(), col);
                    const StringSpan rest{srcB.data() + col + 1u, srcLen - col - 1u};
                    if (pfxH == fnv1a_32_norm("asset")) {
                        pn.inKind[unit] = static_cast<u8>(TexSourceKind::BundleAsset);
                        const u32 ah = fnv1a_canon_span(rest);
                        for (u32 ai = 0u; ai < localAssetCnt; ++ai) if (assetHashes[ai] == ah) { pn.inIdx[unit] = static_cast<u8>(ai); break; }
                    } else if (pfxH == fnv1a_32_norm("rt")) {
                        pn.inKind[unit] = static_cast<u8>(TexSourceKind::VirtualRt);
                        u32 lb = 0u;
                        while (lb < rest.length && rest.data[lb] != '[') ++lb;
                        const i8 delta = (lb < rest.length) ? parse_mip_bracket_delta(StringSpan{rest.data + lb + 1u, rest.length - lb - 1u}) : 0;
                        const u32 rh = fnv1a_canon_n(rest.data, lb);
                        for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.inIdx[unit] = static_cast<u8>(ri); break; }
                        pn.inMipDelta[unit] = delta;
                    }
                }
                ++unit;
            }
        }

        // Output: "final" | "rt:<id>" | "rt:<id>[0|i+1|i-1]" | "select:<bit>?rt:<id>:final"
        if (jr.field(pStart, "out", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u, sLen)) {
            u32 col = 0u;
            while (col < sLen && sB[col] != ':') ++col;
            if (col == sLen) {
                if (fnv1a_32_norm_n(sB.data(), sLen) == fnv1a_32_norm("final")) {
                    pn.outKind = static_cast<u8>(PassOutKind::FinalOutput);
                }
            } else {
                const u32 pfxH = fnv1a_32_norm_n(sB.data(), col);
                const StringSpan rest{sB.data() + col + 1u, sLen - col - 1u};
                if (pfxH == fnv1a_32_norm("select")) {
                    pn.outKind = static_cast<u8>(PassOutKind::SelectRtOrFinal);
                    u32 qm = 0u;
                    while (qm < rest.length && rest.data[qm] != '?') ++qm;
                    if (qm < rest.length) {
                        u8 ln = 0u;
                        if (const OptSym* osym = find_opt_sym(StringSpan{rest.data, qm}, ln); osym && osym->bitIdx < 64u) {
                            pn.altCondBit = osym->bitIdx;
                        }
                        const StringSpan rhs{rest.data + qm + 1u, rest.length - qm - 1u};
                        if (rhs.length >= 3u && rhs.data[0] == 'r' && rhs.data[1] == 't' && rhs.data[2] == ':') {
                            u32 c2 = 3u;
                            while (c2 < rhs.length && rhs.data[c2] != ':') ++c2;
                            const u32 rh = fnv1a_canon_n(rhs.data + 3u, c2 - 3u);
                            for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.outRtId = static_cast<u8>(ri); break; }
                        }
                    }
                } else if (pfxH == fnv1a_32_norm("rt")) {
                    u32 lb = 0u;
                    while (lb < rest.length && rest.data[lb] != '[') ++lb;
                    if (lb < rest.length) {
                        pn.outKind = static_cast<u8>(PassOutKind::MipChain);
                        pn.outMipDelta = parse_mip_bracket_delta(StringSpan{rest.data + lb + 1u, rest.length - lb - 1u});
                    } else {
                        pn.outKind = static_cast<u8>(PassOutKind::VirtualRt);
                    }
                    const u32 rh = fnv1a_canon_n(rest.data, lb);
                    for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.outRtId = static_cast<u8>(ri); break; }
                }
            }
        }
        if (jr.field(pStart, "out_ref_w", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) {
            pn.outRefW = parse_rt_ref(StringSpan{sB.data(), sLen}, rtHashes, localRtCnt);
        }
        if (jr.field(pStart, "out_ref_h", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u, sLen)) {
            pn.outRefH = parse_rt_ref(StringSpan{sB.data(), sLen}, rtHashes, localRtCnt);
        }

        // Spec rules ("spec": [ { "define": "SPEC_STATIC1", "bit": "static1" }, ... ])
        pn.specBegin = static_cast<u16>(specRuleUsed_);
        u8 localSpecCnt = 0u;
        if (jr.field(pStart, "spec", fS, fE) && jr.isArray(fS, fE)) {
            u32 sp = fS + 1u, ss = 0u, se = 0u;
            while (localSpecCnt < 8u && jr.nextArrayValue(sp, fE, ss, se)) {
                if (!jr.isObject(ss, se)) continue;
                u32 ds = 0u, de = 0u, dLen = 0u;
                if (!jr.field(ss, "define", ds, de) || !jr.readStringValue(ds, de, sB.data(), 64u, dLen)) continue;
                SpecRule sr{};
                sr.defineNameOff = alloc_name(sB.data(), dLen);
                sr.bitPos = localSpecCnt;
                if (jr.field(ss, "bit", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u, dLen)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(StringSpan{sB.data(), dLen}, ln); osym && osym->bitIdx < 64u) {
                        sr.condKind = static_cast<u8>(SpecCondKind::BitSet);
                        sr.srcIdx   = osym->bitIdx;
                    }
                } else if (jr.field(ss, "reg_gt", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u, dLen)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(StringSpan{sB.data(), dLen}, ln); osym && osym->regOff != 0xFFFFu) {
                        sr.srcIdx = static_cast<u8>(osym->regOff);
                        double cv = 0.0;
                        if (jr.field(ss, "val", ds, de) && jr.valueNumber(ds, de, cv)) sr.cmpVal = static_cast<float>(cv);
                        if (jr.field(ss, "reg_eq0", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u, dLen)) {
                            if (const OptSym* os2 = find_opt_sym(StringSpan{sB.data(), dLen}, ln); os2 && os2->regOff != 0xFFFFu) {
                                sr.condKind = static_cast<u8>(SpecCondKind::RegGtAndRegEq);
                                sr.auxIdx   = static_cast<u8>(os2->regOff);
                            }
                        } else {
                            sr.condKind = static_cast<u8>(SpecCondKind::RegGt);
                        }
                    }
                }
                if (specRuleUsed_ + 1u > specRules_.capacity()) specRules_.ensure_zeroed(specRuleUsed_ + 1u);
                specRules_[specRuleUsed_++] = sr;
                ++localSpecCnt;
            }
        }
        pn.specCount = localSpecCnt;

        // Uniform bindings ("uniforms": { "uName": "opt:..." | "scr:..." | "builtin:..." })
        pn.bindBegin = static_cast<u16>(uniformBindUsed_);
        u16 localBindCnt = 0u;
        if (jr.field(pStart, "uniforms", fS, fE) && jr.isObject(fS, fE)) {
            u32 uc = fS + 1u, ks = 0u, ke = 0u, vs = 0u, ve = 0u;
            MultiArray<char, 64> uNameB{}, valB{};
            while (jr.nextObjectField(uc, fE, ks, ke, vs, ve)) {
                u32 uNameLen = 0u, valLen = 0u;
                if (!jr.readStringValue(ks, ke, uNameB.data(), 64u, uNameLen) ||
                    !jr.readStringValue(vs, ve, valB.data(), 64u, valLen)) continue;
                UniformBind ub{};
                ub.nameHash = fnv1a_lower_n(uNameB.data(), uNameLen);
                ub.nameOff  = alloc_name(uNameB.data(), uNameLen);
                ub.count    = 1u;
                u32 col = 0u;
                while (col < valLen && valB[col] != ':') ++col;
                if (col >= valLen) continue;
                const u32 pfxH = fnv1a_32_norm_n(valB.data(), col);
                const StringSpan rest{valB.data() + col + 1u, valLen - col - 1u};
                if (pfxH == fnv1a_32_norm("opt") || pfxH == fnv1a_32_norm("opt_bool") || pfxH == fnv1a_32_norm("opt_int")) {
                    const bool isBool = (pfxH == fnv1a_32_norm("opt_bool"));
                    const bool isInt  = (pfxH == fnv1a_32_norm("opt_int"));
                    u8 ln = 0u;
                    const OptSym* osym = find_opt_sym(rest, ln);
                    if (!osym || osym->regOff == 0xFFFFu) continue;
                    ub.srcSpace = static_cast<u8>(UniformSpace::RegSlab);
                    ub.srcOff   = static_cast<u16>(osym->regOff + ln);
                    if (isBool) ub.compType = static_cast<u8>(UniformComp::BoolInt);
                    else if (isInt) ub.compType = static_cast<u8>(UniformComp::Int);
                    else if (osym->compCount == 4u) ub.compType = static_cast<u8>(UniformComp::Vec4);
                    else if (osym->compCount == 2u) ub.compType = static_cast<u8>(UniformComp::Vec2);
                    else ub.compType = static_cast<u8>(UniformComp::Float);
                } else if (pfxH == fnv1a_32_norm("scr") || pfxH == fnv1a_32_norm("scr_vec2") ||
                           pfxH == fnv1a_32_norm("scr_vec4") || pfxH == fnv1a_32_norm("scr_vec4_arr")) {
                    ub.srcSpace = static_cast<u8>(UniformSpace::FrameScratch);
                    if (pfxH == fnv1a_32_norm("scr_vec4_arr")) {
                        ub.compType = static_cast<u8>(UniformComp::Vec4Array);
                        u32 c2 = 0u;
                        while (c2 < rest.length && rest.data[c2] != ':') ++c2;
                        if (c2 < rest.length) {
                            ub.count = static_cast<u16>(max(1, std::atoi(rest.data + c2 + 1u)));
                        }
                        const ScrSym* ssym = find_scr_sym(StringSpan{rest.data, c2});
                        if (!ssym) continue;
                        ub.srcOff = ssym->base;
                    } else {
                        if (pfxH == fnv1a_32_norm("scr_vec2")) ub.compType = static_cast<u8>(UniformComp::Vec2);
                        else if (pfxH == fnv1a_32_norm("scr_vec4")) ub.compType = static_cast<u8>(UniformComp::Vec4);
                        else ub.compType = static_cast<u8>(UniformComp::Float);
                        const ScrSym* ssym = find_scr_sym(rest);
                        if (!ssym) continue;
                        ub.srcOff = ssym->base;
                    }
                } else if (pfxH == fnv1a_32_norm("builtin")) {
                    ub.srcSpace = static_cast<u8>(UniformSpace::Builtin);
                    u32 c2 = 0u;
                    while (c2 < rest.length && rest.data[c2] != ':') ++c2;
                    if (c2 == rest.length) {
                        const u64 be = probe_hash_lut_raw<32>(kBuiltinUniformLut, fnv1a_32_norm_n(rest.data, rest.length));
                        if (be == 0ULL) continue;
                        ub.srcOff   = static_cast<u16>(be & 0xFFu);
                        ub.compType = static_cast<u8>((be >> 8) & 0xFFu);
                    } else {
                        const u32 bPfx = fnv1a_32_norm_n(rest.data, c2);
                        const StringSpan bArg{rest.data + c2 + 1u, rest.length - c2 - 1u};
                        if (bPfx == fnv1a_32_norm("const_int")) {
                            ub.srcOff   = static_cast<u16>(BuiltinUniform::ConstInt);
                            ub.compType = static_cast<u8>(UniformComp::Int);
                            ub.extra    = static_cast<u16>(std::atoi(bArg.data));
                        } else if (bPfx == fnv1a_32_norm("step_x") || bPfx == fnv1a_32_norm("loop_step_y") || bPfx == fnv1a_32_norm("mip0_step_y")) {
                            const ScrSym* ssym = find_scr_sym(bArg);
                            if (!ssym) continue;
                            ub.srcOff = (bPfx == fnv1a_32_norm("step_x")) ? static_cast<u16>(BuiltinUniform::In0TexelX_MulScratch)
                                      : (bPfx == fnv1a_32_norm("loop_step_y")) ? static_cast<u16>(BuiltinUniform::LoopSrcTexelY_MulScr)
                                      : static_cast<u16>(BuiltinUniform::Mip0TexelY_MulScratch);
                            ub.compType = static_cast<u8>(UniformComp::Float);
                            ub.extra    = ssym->base;
                        } else continue;
                    }
                } else continue;

                if (uniformBindUsed_ + 1u > uniformBinds_.capacity()) uniformBinds_.ensure_zeroed(uniformBindUsed_ + 1u);
                uniformBinds_[uniformBindUsed_++] = ub;
                ++localBindCnt;
            }
        }
        pn.bindCount = localBindCnt;

        if (passNodeUsed_ + 1u > passNodes_.capacity()) passNodes_.ensure_zeroed(passNodeUsed_ + 1u);
        passNodes_[passNodeUsed_++] = pn;
        return true;
    };

    gDesc.passBegin = static_cast<u16>(passNodeUsed_);
    u8 localPassNodeCnt = 0u;
    {
        u32 pp = passesS + 1u, ps = 0u, pe = 0u;
        while (jr.nextArrayValue(pp, passesE, ps, pe)) {
            if (!jr.isObject(ps, pe)) continue;
            u32 lS = 0u, lE = 0u;
            if (jr.field(ps, "loop", lS, lE) && jr.isObject(lS, lE)) {
                PassNode hdr{};
                hdr.vsPassIdx = 0xFFFFu; hdr.fsPassIdx = 0xFFFFu;
                hdr.outRefW = 0xFFu; hdr.outRefH = 0xFFu; hdr.altCondBit = 0xFFu;
                MultiArray<char, 64> cntB{};
                u32 dS = 0u, dE = 0u, cntLen = 0u;
                hdr.execKind = static_cast<u8>(PassExecKind::LoopUp);
                if (jr.field(lS, "dir", dS, dE) && jr.hash_canon_value(dS, dE) == fnv1a_32_norm("down")) {
                    hdr.execKind = static_cast<u8>(PassExecKind::LoopDown);
                }
                if (jr.field(lS, "count", dS, dE) && jr.readStringValue(dS, dE, cntB.data(), 64u, cntLen)) {
                    if (const ScrSym* ssym = find_scr_sym(StringSpan{cntB.data(), cntLen})) hdr.loopRegIdx = static_cast<u8>(ssym->base);
                }
                const u32 hdrIdx = passNodeUsed_;
                if (passNodeUsed_ + 1u > passNodes_.capacity()) passNodes_.ensure_zeroed(passNodeUsed_ + 1u);
                passNodes_[passNodeUsed_++] = hdr;
                ++localPassNodeCnt;

                u8 subCnt = 0u;
                u32 stS = 0u, stE = 0u;
                if (jr.field(ps, "steps", stS, stE) && jr.isArray(stS, stE)) {
                    u32 sp = stS + 1u, ss = 0u, se = 0u;
                    while (jr.nextArrayValue(sp, stE, ss, se)) {
                        if (jr.isObject(ss, se) && parse_one_pass(ss)) { ++subCnt; ++localPassNodeCnt; }
                    }
                } else if (parse_one_pass(ps)) {
                    ++subCnt; ++localPassNodeCnt;
                }
                passNodes_[hdrIdx].loopSubCount = subCnt;
            } else {
                if (parse_one_pass(ps)) ++localPassNodeCnt;
            }
        }
    }
    gDesc.passCount = localPassNodeCnt;
    if (localPassNodeCnt == 0u) return 0u;

    // 7. Commit EffectGraphDesc + 64B EffectSchema
    graphs_[graphId] = gDesc;

    u64 domBits = 0ULL;
    u32 dS = 0u, dE = 0u;
    if (jr.field(rootPos, "domains", dS, dE) && jr.isArray(dS, dE)) {
        u32 dp = dS + 1u, ds = 0u, de = 0u;
        while (jr.nextArrayValue(dp, dE, ds, de)) {
            const u8 dIdx = probe_hash_lut<16>(kDomainLut, jr.hash_canon_value(ds, de), 0xFFu);
            if (dIdx < 5u) domBits |= kDomainMasks[dIdx];
        }
    }
    if (domBits == 0ULL) domBits = effect_algebra::DOM_D2_HALO | effect_algebra::DOM_D4_MULTISCALE;
    const u64 traitBits = (gateRegIdx != 0xFFu) ? effect_algebra::TRAIT_IDENTITY_GATE : 0ULL;
    const u64 algWord = effect_algebra::pack_algebra_word(
        effect_algebra::ABI_GEOM, domBits, traitBits, 0ULL,
        0xFFu, gateRegIdx, 64u, effect_algebra::SHAPE_FULL,
        effect_algebra::KERNEL_ORD_EXTERNAL
    );

    const u32 schemaNameOff = alloc_name(idBuf.data(), idLen);
    EffectSchema& sc = schemas_[schemaId];
    sc = EffectSchema{};
    sc.algebraWord    = algWord;
    sc.effectHash     = effectHash;
    sc.aliasHash      = (aliasCnt > 0u) ? aliasHashes[0] : 0u;
    sc.defaultRegOff  = defRegOff;
    sc.glslFnOff      = (storedPassSlices > 0u) ? passes_[passSliceBegin][1] : 0u;
    sc.glslFnLen      = 0u;
    sc.nameOff        = schemaNameOff;
    sc.schemaId       = schemaId;
    sc.paramBegin     = paramBegin;
    sc.paramCount     = storedParams;
    sc.floatCount     = floatCount;
    sc.tapeVec4Count  = tapeVec4Count;
    sc.abiStage       = 3u; // ABI_GEOM -> Graph-Tier
    sc.flags          = static_cast<u8>(
        SCHEMA_FLAG_LOADED | SCHEMA_FLAG_MULTI_PASS | SCHEMA_FLAG_ZIP_BUNDLE |
        ((domBits & effect_algebra::DOM_D5_TEMPORAL) ? SCHEMA_FLAG_HAS_TIME : 0u)
    );
    sc.gateRegIdx     = gateRegIdx;
    sc.boundedRegIdx  = 0xFFu;
    sc.sourceHash     = srcHash;
    sc.auxSamplerMask = 0u;
    sc.set_freq_tier(effect_algebra::derive_freq_tier(algWord, 3u));
    sc.passBegin      = passSliceBegin;
    sc.passCount      = storedPassSlices;
    sc.graphId        = graphId;
    sc.stageMeta      = 0xFFFFFFFFu;
    sc.schemaRevision = generation_ + 1u;

    for (u16 pi = 0u; pi < storedParams; ++pi) {
        param_dir_index_option(schemaId, static_cast<u16>(paramBegin + pi), paramBegin);
    }
    for (u32 ai = 0u; ai < pendingAliasCnt; ++ai) {
        param_dir_index_alias(schemaId, pendingAliasHash[ai], pendingAliasSlot[ai], paramBegin);
    }
    dir_insert(effectHash, schemaId);
    for (u32 i = 0u; i < aliasCnt; ++i) dir_insert(aliasHashes[i], schemaId);
    ++generation_;
    return schemaId;
}

u16 EffectRegistry::ensure_builtin(u32 canonHash) noexcept {
    if (canonHash == 0u) return 0u;
    if (const u16 existing = find_by_hash(canonHash); existing != 0u) return existing;

    // 1. Unified Surface Projection Built-in — Central Projection (Phép Chiếu Xuyên Tâm):
    //    Law: P'(P) = C + ((A + B) / A) * (P - C) + offset (invisible math center C; crisp 1:1 solid projection, NEVER blurred!)
    static constexpr u32 kProjH0 = fnv1a_canon("projection");
    static constexpr u32 kProjH1 = fnv1a_canon("central_projection");
    static constexpr u32 kProjH2 = fnv1a_canon("chieu_xuyen_tam");
    if (canonHash == kProjH0 || canonHash == kProjH1 || canonHash == kProjH2) {
        static constexpr const char kBuiltinProjectionGlsl[] =
            "//@fx name=projection abi=COLOR projective alias=central_projection\n"
            "//@param _center     vec2  default=0.5,0.5         alias=center\n"
            "//@param _a          float default=500.0           alias=a\n"
            "//@param _b          float default=250.0           alias=b\n"
            "//@param _offset     vec2  default=0.0,0.0         alias=offset\n"
            "//@param _opacity    float default=1.0             alias=opacity\n"
            "//@param _silhouette float default=0.0             alias=silhouette\n"
            "//@param _layer_mode float default=0.0             alias=layer_mode\n"
            "//@param _color      vec4  default=1.0,1.0,1.0,1.0 alias=color\n"
            "#ifdef FRAGMENT\n"
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform vec2  _center;\n"
            "uniform float _a;\n"
            "uniform float _b;\n"
            "uniform vec2  _offset;\n"
            "uniform float _opacity;\n"
            "uniform float _silhouette;\n"
            "uniform float _layer_mode;\n"
            "uniform vec4  _color;\n"
            "in highp vec2 vs_TEXCOORD0;\n"
            "layout(location = 0) out highp vec4 SV_Target0;\n"
            "void main() {\n"
            "    vec4 col  = SV_Target0;\n"
            "    float op  = clamp(_opacity, 0.0, 1.0) * clamp(_color.a, 0.0, 1.0);\n"
            "    float sil = clamp(_silhouette, 0.0, 1.0);\n"
            "    vec3 trueRgb = col.rgb * _color.rgb;\n"
            "    vec3 silRgb  = _color.rgb * col.a;\n"
            "    vec3 outRgb  = mix(trueRgb, silRgb, sil) * op;\n"
            "    SV_Target0 = vec4(outRgb, col.a * op);\n"
            "}\n"
            "#endif\n";
        const u16 sid = register_glsl(
            "projection", kProjH1, kBuiltinProjectionGlsl,
            static_cast<u32>(sizeof(kBuiltinProjectionGlsl) - 1u));
        if (sid != 0u) {
            bind_alias(sid, kProjH2);
            bind_param_alias(sid, fnv1a_canon("a"),          fnv1a_canon("distance_a"));
            bind_param_alias(sid, fnv1a_canon("a"),          fnv1a_canon("dist_a"));
            bind_param_alias(sid, fnv1a_canon("b"),          fnv1a_canon("distance_b"));
            bind_param_alias(sid, fnv1a_canon("b"),          fnv1a_canon("dist_b"));
            bind_param_alias(sid, fnv1a_canon("offset"),     fnv1a_canon("off"));
            bind_param_alias(sid, fnv1a_canon("offset"),     fnv1a_canon("shift"));
            bind_param_alias(sid, fnv1a_canon("color"),      fnv1a_canon("tint"));
            bind_param_alias(sid, fnv1a_canon("layer_mode"), fnv1a_canon("mode"));
        }
        return sid;
    }

    // 2. Unified Surface Projection Built-in — Parallel Projection / Drop-Shadow (Bóng Đổ):
    //    Exact same physical law with center C = infinity (k = 1): P'(P) = P + offset, custom color & blur!
    static constexpr u32 kShadH0 = fnv1a_canon("shadow");
    static constexpr u32 kShadH1 = fnv1a_canon("drop_shadow");
    static constexpr u32 kShadH2 = fnv1a_canon("bong_do");
    static constexpr u32 kShadH3 = fnv1a_canon("parallel_projection");
    if (canonHash == kShadH0 || canonHash == kShadH1 || canonHash == kShadH2 || canonHash == kShadH3) {
        static constexpr const char kBuiltinShadowGlsl[] =
            "//@fx name=shadow abi=COLOR projective parallel alias=drop_shadow\n"
            "//@param _offset     vec2  default=8.0,12.0        alias=offset\n"
            "//@param _blur       float default=14.0            alias=blur\n"
            "//@param _opacity    float default=0.65            alias=opacity\n"
            "//@param _silhouette float default=1.0             alias=silhouette\n"
            "//@param _layer_mode float default=1.0             alias=layer_mode\n"
            "//@param _color      vec4  default=0.0,0.0,0.0,1.0 alias=color\n"
            "#ifdef FRAGMENT\n"
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform vec2  _offset;\n"
            "uniform float _blur;\n"
            "uniform float _opacity;\n"
            "uniform float _silhouette;\n"
            "uniform float _layer_mode;\n"
            "uniform vec4  _color;\n"
            "in highp vec2 vs_TEXCOORD0;\n"
            "layout(location = 0) out highp vec4 SV_Target0;\n"
            "void main() {\n"
            "    vec4 col  = SV_Target0;\n"
            "    float op  = clamp(_opacity, 0.0, 1.0) * clamp(_color.a, 0.0, 1.0);\n"
            "    float sil = clamp(_silhouette, 0.0, 1.0);\n"
            "    vec3 trueRgb = col.rgb * _color.rgb;\n"
            "    vec3 silRgb  = _color.rgb * col.a;\n"
            "    vec3 outRgb  = mix(trueRgb, silRgb, sil) * op;\n"
            "    SV_Target0 = vec4(outRgb, col.a * op);\n"
            "}\n"
            "#endif\n";
        const u16 sid = register_glsl(
            "shadow", kShadH1, kBuiltinShadowGlsl,
            static_cast<u32>(sizeof(kBuiltinShadowGlsl) - 1u));
        if (sid != 0u) {
            bind_alias(sid, kShadH2);
            bind_alias(sid, kShadH3);
            bind_param_alias(sid, fnv1a_canon("offset"),     fnv1a_canon("off"));
            bind_param_alias(sid, fnv1a_canon("offset"),     fnv1a_canon("shift"));
            bind_param_alias(sid, fnv1a_canon("blur"),       fnv1a_canon("radius"));
            bind_param_alias(sid, fnv1a_canon("blur"),       fnv1a_canon("softness"));
            bind_param_alias(sid, fnv1a_canon("color"),      fnv1a_canon("tint"));
            bind_param_alias(sid, fnv1a_canon("color"),      fnv1a_canon("shadCol"));
            bind_param_alias(sid, fnv1a_canon("layer_mode"), fnv1a_canon("mode"));
        }
        return sid;
    }

    // 3. Shared SSOT 1D Separable Gaussian Blur (used by BOTH CSS `filter: blur()` AND blurred `Proj`!)
    static constexpr u32 kBlurH0 = fnv1a_canon("css_blur_1d");
    if (canonHash == kBlurH0) {
        static constexpr const char kBuiltinBlur1DGlsl[] =
            "//@fx name=css_blur_1d abi=SAMPLE D2\n"
            "//@param _axis   vec2  default=1.0,0.0 alias=axis\n"
            "//@param _radius float default=0.0     alias=radius\n"
            "#ifdef FRAGMENT\n"
            "uniform sampler2D _SourceTex;\n"
            "uniform vec4 _SourceTex_TexelSize;\n"
            "uniform vec2 _axis;\n"
            "uniform float _radius;\n"
            "void main() {\n"
            "    vec2 uv = vs_TEXCOORD0;\n"
            "    float r = max(_radius, 0.0);\n"
            "    if (r < 0.1) {\n"
            "        vec2 inB = step(vec2(0.0), uv) * step(uv, vec2(1.0));\n"
            "        SV_Target0 = texture(_SourceTex, clamp(uv, vec2(0.0), vec2(1.0))) * (inB.x * inB.y);\n"
            "        return;\n"
            "    }\n"
            "    vec2 stepPx = _axis * _SourceTex_TexelSize.xy * (r / 4.0);\n"
            "    float sig = max(r * 0.5, 0.25);\n"
            "    float inv2s2 = 1.0 / (2.0 * sig * sig);\n"
            "    vec4 acc = vec4(0.0);\n"
            "    float wSum = 0.0;\n"
            "    for (int i = -4; i <= 4; ++i) {\n"
            "        float d = float(i) * (r / 4.0);\n"
            "        float w = exp(-(d * d) * inv2s2);\n"
            "        vec2 p = uv + stepPx * float(i);\n"
            "        vec2 inB = step(vec2(0.0), p) * step(p, vec2(1.0));\n"
            "        acc += texture(_SourceTex, clamp(p, vec2(0.0), vec2(1.0))) * (inB.x * inB.y) * w;\n"
            "        wSum += w;\n"
            "    }\n"
            "    SV_Target0 = acc / max(wSum, 1e-5);\n"
            "}\n"
            "#endif\n";
        return register_glsl(
            "css_blur_1d", 0u, kBuiltinBlur1DGlsl,
            static_cast<u32>(sizeof(kBuiltinBlur1DGlsl) - 1u));
    }

    // 4. Axiom G1: Linear-Projection Level-Set & Boundary-Distribution Operator (`field_transfer`)
    //    1:1 algebraic mirror of law::eval_field_transfer in native/property/law.h.
    //    Unifies: Threshold/Ink Stamp, Duotone, Levels, Luma-to-Alpha, Inv-Luma-to-Alpha,
    //    Alpha Erosion, Burning/Glowing Edge Dissolve, and Contour Rim with ZERO hardcode!
    static constexpr u32 kTrH0 = fnv1a_canon("field_transfer");
    static constexpr u32 kTrH1 = fnv1a_canon("transfer");
    static constexpr u32 kTrH2 = fnv1a_canon("luma_transfer");
    static constexpr u32 kTrH3 = fnv1a_canon("level_set");
    if (canonHash == kTrH0 || canonHash == kTrH1 || canonHash == kTrH2 || canonHash == kTrH3) {
        static constexpr const char kBuiltinFieldTransferGlsl[] =
            "//@fx name=field_transfer abi=COLOR scalars_first alias=transfer\n"
            "//@param _threshold    float default=0.5                 alias=threshold\n"
            "//@param _softness     float default=0.5                 alias=softness\n"
            "//@param _edge_width   float default=0.0                 alias=edge_width\n"
            "//@param _bias         float default=0.0                 alias=bias\n"
            "//@param _preserve_rgb float default=0.0                 alias=preserve_rgb\n"
            "//@param _alpha_mode   float default=0.0                 alias=alpha_mode\n"
            "//@param _smooth       float default=0.0                 alias=smooth\n"
            "//@param _src_alpha    float default=1.0                 alias=src_alpha\n"
            "//@param _noise_amp    float default=0.0                 alias=noise_amp\n"
            "//@param _noise_scale  float default=12.0                alias=noise_scale\n"
            "//@param _noise_seed   float default=0.0                 alias=noise_seed\n"
            "//@param _edge_gain    float default=1.0                 alias=edge_gain\n"
            "//@param _weights      vec4  default=0.2126,0.7152,0.0722,0.0 alias=weights\n"
            "//@param _low_color    vec4  default=0.0,0.0,0.0,1.0     alias=low_color\n"
            "//@param _high_color   vec4  default=1.0,1.0,1.0,1.0     alias=high_color\n"
            "//@param _edge_color   vec4  default=0.0,0.0,0.0,0.0     alias=edge_color\n"
            "#ifdef FRAGMENT\n"
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform float _threshold;\n"
            "uniform float _softness;\n"
            "uniform float _edge_width;\n"
            "uniform float _bias;\n"
            "uniform float _preserve_rgb;\n"
            "uniform float _alpha_mode;\n"
            "uniform float _smooth;\n"
            "uniform float _src_alpha;\n"
            "uniform float _noise_amp;\n"
            "uniform float _noise_scale;\n"
            "uniform float _noise_seed;\n"
            "uniform float _edge_gain;\n"
            "uniform vec4  _weights;\n"
            "uniform vec4  _low_color;\n"
            "uniform vec4  _high_color;\n"
            "uniform vec4  _edge_color;\n"
            "in highp vec2 vs_TEXCOORD0;\n"
            "layout(location = 0) out highp vec4 SV_Target0;\n"
            "void main() {\n"
            "    vec4 col = SV_Target0;\n"
            "    float a = clamp(col.a, 0.0, 1.0);\n"
            "    float hasA = step(1e-5, a);\n"
            "    vec3 c = clamp(col.rgb * (hasA / max(a, 1e-5)), vec3(0.0), vec3(1.0));\n"
            "    float nOff = 0.0;\n"
            "    if (abs(_noise_amp) > 1e-5) {\n"
            "        vec2 np = vs_TEXCOORD0 * max(_noise_scale, 0.01);\n"
            "        float n0 = fx_tex_noise(np + vec2(_noise_seed, _noise_seed * 0.71));\n"
            "        float n1 = fx_tex_noise(np * 2.13 - vec2(_noise_seed * 1.37, _noise_seed * 0.53));\n"
            "        nOff = _noise_amp * ((n0 * 0.67 + n1 * 0.33) - 0.5);\n"
            "    }\n"
            "    float s = clamp(dot(_weights.xyz, c) + _weights.w * a + _bias + nOff, 0.0, 1.0);\n"
            "    float sig = max(_softness, 1e-5);\n"
            "    float sm = clamp(_smooth, 0.0, 1.0);\n"
            "    float q = clamp((s - (_threshold - sig)) / (2.0 * sig), 0.0, 1.0);\n"
            "    float u = mix(q, q * q * (3.0 - 2.0 * q), sm);\n"
            "    float hasE = step(1e-5, _edge_width);\n"
            "    float band = clamp(1.0 - abs(s - _threshold) / max(_edge_width, 1e-5), 0.0, 1.0) * hasE;\n"
            "    float e = mix(band, band * band * (3.0 - 2.0 * band), sm);\n"
            "    vec4 ramp = mix(_low_color, _high_color, u);\n"
            "    vec3 baseRgb = mix(ramp.rgb, c, clamp(_preserve_rgb, 0.0, 1.0));\n"
            "    float aGate = mix(1.0, a, clamp(_src_alpha, 0.0, 1.0));\n"
            "    float aOut = clamp(aGate * mix(1.0, ramp.a, clamp(_alpha_mode, 0.0, 1.0)), 0.0, 1.0);\n"
            "    float aEdge = clamp(aGate * clamp(_edge_color.a * e, 0.0, 1.0), 0.0, 1.0);\n"
            "    float aFinal = max(aOut, aEdge);\n"
            "    vec3 outRgb = clamp(baseRgb * aOut + (_edge_color.rgb * max(_edge_gain, 0.0)) * aEdge, vec3(0.0), vec3(1.0));\n"
            "    SV_Target0 = vec4(outRgb, aFinal);\n"
            "}\n"
            "#endif\n";
        const u16 sid = register_glsl(
            "field_transfer", kTrH1, kBuiltinFieldTransferGlsl,
            static_cast<u32>(sizeof(kBuiltinFieldTransferGlsl) - 1u));
        if (sid != 0u) {
            bind_alias(sid, kTrH2);
            bind_alias(sid, kTrH3);
            bind_param_alias(sid, fnv1a_canon("threshold"),  fnv1a_canon("cutoff"));
            bind_param_alias(sid, fnv1a_canon("softness"),   fnv1a_canon("feather"));
            bind_param_alias(sid, fnv1a_canon("edge_width"), fnv1a_canon("rim_width"));
            bind_param_alias(sid, fnv1a_canon("low_color"),  fnv1a_canon("dark_color"));
            bind_param_alias(sid, fnv1a_canon("high_color"), fnv1a_canon("light_color"));
            bind_param_alias(sid, fnv1a_canon("edge_color"), fnv1a_canon("rim_color"));
            bind_param_alias(sid, fnv1a_canon("edge_gain"),  fnv1a_canon("rim_gain"));
        }
        return sid;
    }

    // 5. Axiom G2: Chromatic Subspace Metric & Selective Partition Operator (`chroma_gate`)
    //    1:1 algebraic mirror of law::eval_chroma_gate in native/property/law.h.
    //    Unifies: Selective Color (B&W + isolated hue), Chroma Key (green/blue screen),
    //    Color Replacement, and Chromatic Alpha Matte with ZERO hardcode!
    static constexpr u32 kCgH0 = fnv1a_canon("chroma_gate");
    static constexpr u32 kCgH1 = fnv1a_canon("color_gate");
    static constexpr u32 kCgH2 = fnv1a_canon("selective_color");
    static constexpr u32 kCgH3 = fnv1a_canon("chroma_key");
    if (canonHash == kCgH0 || canonHash == kCgH1 || canonHash == kCgH2 || canonHash == kCgH3) {
        static constexpr const char kBuiltinChromaGateGlsl[] =
            "//@fx name=chroma_gate abi=COLOR scalars_first alias=color_gate\n"
            "//@param _tolerance   float default=0.30            alias=tolerance\n"
            "//@param _softness    float default=0.10            alias=softness\n"
            "//@param _min_chroma  float default=0.15            alias=min_chroma\n"
            "//@param _angular     float default=1.0             alias=angular\n"
            "//@param _invert      float default=0.0             alias=invert\n"
            "//@param _match_alpha float default=1.0             alias=match_alpha\n"
            "//@param _other_alpha float default=1.0             alias=other_alpha\n"
            "//@param _other_desat float default=1.0             alias=other_desat\n"
            "//@param _match_gain  float default=1.0             alias=match_gain\n"
            "//@param _key_color   vec3  default=1.0,0.0,0.0     alias=key_color\n"
            "//@param _match_color vec4  default=0.0,0.0,0.0,0.0 alias=match_color\n"
            "//@param _other_color vec4  default=0.0,0.0,0.0,0.0 alias=other_color\n"
            "#ifdef FRAGMENT\n"
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform float _tolerance;\n"
            "uniform float _softness;\n"
            "uniform float _min_chroma;\n"
            "uniform float _angular;\n"
            "uniform float _invert;\n"
            "uniform float _match_alpha;\n"
            "uniform float _other_alpha;\n"
            "uniform float _other_desat;\n"
            "uniform float _match_gain;\n"
            "uniform vec3  _key_color;\n"
            "uniform vec4  _match_color;\n"
            "uniform vec4  _other_color;\n"
            "in highp vec2 vs_TEXCOORD0;\n"
            "layout(location = 0) out highp vec4 SV_Target0;\n"
            "void main() {\n"
            "    vec4 col = SV_Target0;\n"
            "    float a = clamp(col.a, 0.0, 1.0);\n"
            "    float hasA = step(1e-5, a);\n"
            "    vec3 c = clamp(col.rgb * (hasA / max(a, 1e-5)), vec3(0.0), vec3(1.0));\n"
            "    float dEuc = length(c - _key_color);\n"
            "    float cosA = dot(c, _key_color) / max(length(c) * length(_key_color), 1e-5);\n"
            "    float dAng = clamp(1.0 - cosA, 0.0, 1.0);\n"
            "    float dist = mix(dEuc, dAng, clamp(_angular, 0.0, 1.0));\n"
            "    float chroma = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));\n"
            "    float sig = max(_softness, 1e-5);\n"
            "    float qd = clamp((dist - (_tolerance - sig)) / (2.0 * sig), 0.0, 1.0);\n"
            "    float qs = clamp((chroma - (_min_chroma - sig)) / (2.0 * sig), 0.0, 1.0);\n"
            "    float gd = 1.0 - qd * qd * (3.0 - 2.0 * qd);\n"
            "    float gs = qs * qs * (3.0 - 2.0 * qs);\n"
            "    float mu0 = gd * gs;\n"
            "    float mu = mix(mu0, 1.0 - mu0, clamp(_invert, 0.0, 1.0));\n"
            "    vec3 inRgb = mix(clamp(c * max(_match_gain, 0.0), vec3(0.0), vec3(1.0)), _match_color.rgb, clamp(_match_color.a, 0.0, 1.0));\n"
            "    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
            "    vec3 dRgb = mix(c, vec3(luma), clamp(_other_desat, 0.0, 1.0));\n"
            "    vec3 outRgb = mix(dRgb, _other_color.rgb, clamp(_other_color.a, 0.0, 1.0));\n"
            "    vec3 finRgb = clamp(mix(outRgb, inRgb, mu), vec3(0.0), vec3(1.0));\n"
            "    float finA = a * clamp(mix(clamp(_other_alpha, 0.0, 1.0), clamp(_match_alpha, 0.0, 1.0), mu), 0.0, 1.0);\n"
            "    SV_Target0 = vec4(finRgb * finA, finA);\n"
            "}\n"
            "#endif\n";
        const u16 sid = register_glsl(
            "chroma_gate", kCgH1, kBuiltinChromaGateGlsl,
            static_cast<u32>(sizeof(kBuiltinChromaGateGlsl) - 1u));
        if (sid != 0u) {
            bind_alias(sid, kCgH2);
            bind_alias(sid, kCgH3);
            bind_param_alias(sid, fnv1a_canon("key_color"),   fnv1a_canon("key"));
            bind_param_alias(sid, fnv1a_canon("key_color"),   fnv1a_canon("color"));
            bind_param_alias(sid, fnv1a_canon("tolerance"),   fnv1a_canon("radius"));
            bind_param_alias(sid, fnv1a_canon("softness"),    fnv1a_canon("feather"));
            bind_param_alias(sid, fnv1a_canon("other_desat"), fnv1a_canon("desaturate"));
        }
        return sid;
    }

    // 6. Axiom G3: Affine Vector-Field Directional Convolution (`affine_blur`)
    //    1:1 algebraic mirror of law::eval_affine_field + law::eval_gaussian_weight in law.h.
    //    Unifies: Linear Motion / Whip-Pan Blur, Radial Zoom Blur, Spin Blur,
    //    Spiral Vortex Blur, and Optical Chromatic Dispersion Streaks with ZERO hardcode!
    static constexpr u32 kAbH0 = fnv1a_canon("affine_blur");
    static constexpr u32 kAbH1 = fnv1a_canon("field_blur");
    static constexpr u32 kAbH2 = fnv1a_canon("directional_blur");
    static constexpr u32 kAbH3 = fnv1a_canon("radial_blur");
    static constexpr u32 kAbH4 = fnv1a_canon("motion_blur");
    static constexpr u32 kAbH5 = fnv1a_canon("spin_blur");
    if (canonHash == kAbH0 || canonHash == kAbH1 || canonHash == kAbH2 ||
        canonHash == kAbH3 || canonHash == kAbH4 || canonHash == kAbH5) {
        static constexpr const char kBuiltinAffineBlurGlsl[] =
            "//@fx name=affine_blur abi=SAMPLE D2 alias=field_blur\n"
            "//@param _radial     float default=0.0     alias=radial\n"
            "//@param _spin       float default=0.0     alias=spin\n"
            "//@param _dispersion float default=0.0     alias=dispersion\n"
            "//@param _sigma      float default=0.45    alias=sigma\n"
            "//@param _edge_clamp float default=1.0     alias=edge_clamp\n"
            "//@param _dir        vec2  default=0.0,0.0 alias=dir\n"
            "//@param _center     vec2  default=0.5,0.5 alias=center\n"
            "#ifdef FRAGMENT\n"
            "uniform sampler2D _SourceTex;\n"
            "uniform vec4 _SourceTex_TexelSize;\n"
            "uniform float _radial;\n"
            "uniform float _spin;\n"
            "uniform float _dispersion;\n"
            "uniform float _sigma;\n"
            "uniform float _edge_clamp;\n"
            "uniform vec2 _dir;\n"
            "uniform vec2 _center;\n"
            "void main() {\n"
            "    vec2 uv = vs_TEXCOORD0;\n"
            "    vec2 r = uv - _center;\n"
            "    vec2 v = _dir * _SourceTex_TexelSize.xy + _radial * r + _spin * vec2(-r.y, r.x);\n"
            "    float ec = clamp(_edge_clamp, 0.0, 1.0);\n"
            "    if (dot(v, v) < 1e-10) {\n"
            "        vec2 inB = step(vec2(0.0), uv) * step(uv, vec2(1.0));\n"
            "        float m = mix(inB.x * inB.y, 1.0, ec);\n"
            "        SV_Target0 = texture(_SourceTex, clamp(uv, vec2(0.0), vec2(1.0))) * m;\n"
            "        return;\n"
            "    }\n"
            "    float sig = max(_sigma, 0.05);\n"
            "    float inv2s2 = 1.0 / (2.0 * sig * sig);\n"
            "    vec4 acc = vec4(0.0);\n"
            "    float wSum = 0.0;\n"
            "    bool hasDisp = abs(_dispersion) > 1e-5;\n"
            "    for (int i = -8; i <= 8; ++i) {\n"
            "        float s = float(i) * 0.125;\n"
            "        float w = exp(-(s * s) * inv2s2);\n"
            "        vec2 q = uv + v * s;\n"
            "        vec2 inB = step(vec2(0.0), q) * step(q, vec2(1.0));\n"
            "        float m = mix(inB.x * inB.y, 1.0, ec);\n"
            "        vec4 smp = texture(_SourceTex, clamp(q, vec2(0.0), vec2(1.0))) * m;\n"
            "        if (hasDisp) {\n"
            "            vec2 qR = uv + v * (s + _dispersion);\n"
            "            vec2 qB = uv + v * (s - _dispersion);\n"
            "            vec2 bR = step(vec2(0.0), qR) * step(qR, vec2(1.0));\n"
            "            vec2 bB = step(vec2(0.0), qB) * step(qB, vec2(1.0));\n"
            "            smp.r = texture(_SourceTex, clamp(qR, vec2(0.0), vec2(1.0))).r * mix(bR.x * bR.y, 1.0, ec);\n"
            "            smp.b = texture(_SourceTex, clamp(qB, vec2(0.0), vec2(1.0))).b * mix(bB.x * bB.y, 1.0, ec);\n"
            "        }\n"
            "        acc += smp * w;\n"
            "        wSum += w;\n"
            "    }\n"
            "    SV_Target0 = acc / max(wSum, 1e-5);\n"
            "}\n"
            "#endif\n";
        const u16 sid = register_glsl(
            "affine_blur", kAbH1, kBuiltinAffineBlurGlsl,
            static_cast<u32>(sizeof(kBuiltinAffineBlurGlsl) - 1u));
        if (sid != 0u) {
            bind_alias(sid, kAbH2);
            bind_alias(sid, kAbH3);
            bind_alias(sid, kAbH4);
            bind_alias(sid, kAbH5);
            bind_param_alias(sid, fnv1a_canon("dir"),        fnv1a_canon("velocity"));
            bind_param_alias(sid, fnv1a_canon("dir"),        fnv1a_canon("direction"));
            bind_param_alias(sid, fnv1a_canon("radial"),     fnv1a_canon("zoom"));
            bind_param_alias(sid, fnv1a_canon("spin"),       fnv1a_canon("rotation"));
            bind_param_alias(sid, fnv1a_canon("dispersion"), fnv1a_canon("chromatic"));
        }
        return sid;
    }
    return 0u;
}

void EffectRegistry::clear_project_hooks() noexcept {
    if (shaderHookCount_ > 0u) ++generation_;
    shaderHookCount_ = 0u;
    hookPoolUsed_ = 0u;
    shaderHookHash_ = 0ULL;
}

bool EffectRegistry::register_project_hook(StringSpan effectName, u32 stage, StringSpan glslBody) noexcept {
    if (stage >= 4u || glslBody.empty() || shaderHookCount_ >= 64u) return false;
    u32 targetHash = 0u;
    if (!(effectName.empty() || (effectName.length == 1u && effectName.data[0] == '*'))) {
        targetHash = fnv1a_canon_span(effectName);
    }
    if (shaderHookCount_ >= shaderHooks_.capacity()) shaderHooks_.ensure_zeroed(shaderHookCount_ + 16u);
    if (hookPoolUsed_ + glslBody.length + 1u > hookPool_.capacity()) {
        hookPool_.ensure_capacity(hookPoolUsed_ + glslBody.length + 1024u);
    }
    const u32 off = hookPoolUsed_;
    std::memcpy(hookPool_.data() + off, glslBody.data, glslBody.length);
    hookPool_[off + glslBody.length] = '\0';
    hookPoolUsed_ += glslBody.length + 1u;
    shaderHooks_[shaderHookCount_++] = ShaderHookRec{{targetHash, stage, off, glslBody.length}};
    const u64 mix = (static_cast<u64>(targetHash) << 32u) ^
                    (static_cast<u64>(stage) << 24u) ^
                    static_cast<u64>(fnv1a_lower_n(glslBody.data, glslBody.length));
    shaderHookHash_ = (shaderHookHash_ * 0x100000001B3ULL) ^ mix ^ 0x9E3779B97F4A7C15ULL;
    ++generation_;
    return true;
}

StringSpan EffectRegistry::project_hook_at(u32 idx, u32& outTargetHash, u32& outStage) const noexcept {
    outTargetHash = 0u;
    outStage = 0u;
    if (idx >= shaderHookCount_ || !shaderHooks_.data() || !hookPool_.data()) return StringSpan{};
    const ShaderHookRec& h = shaderHooks_[idx];
    outTargetHash = h[0];
    outStage = h[1];
    return StringSpan{hookPool_.data() + h[2], h[3]};
}

} // namespace effect_registry
} // namespace stockcut
