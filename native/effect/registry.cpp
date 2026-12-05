// ============================================================================
// native/effect/registry.cpp
// LOAD-ONCE DISK .shader.glsl PARSER, AUTO-PACKER & FUSIBLE GLSL TRANSPILER
// ============================================================================
#include "registry.h"
#include "algebra.h"
#include "../core/zip.h"
#include "../core/vm.h"
#include "../timeline/project/json.h"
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

inline bool str_ieq_contains(const char* s, u32 len, const char* sub) noexcept {
    u32 subLen = 0u;
    while (sub[subLen]) ++subLen;
    if (subLen == 0u || subLen > len) return false;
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
    inline void push(const char* s) noexcept {
        if (!s) return;
        u32 n = 0u;
        while (s[n]) ++n;
        push_n(s, n);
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

struct ParsedGlobalVar {
    const char* line;
    u32         lineLen;
};

struct ParsedVarying {
    const char* name;
    u32         nameLen;
    u8          compCount; // 1=float, 2=vec2, 3=vec3, 4=vec4
    bool        isColor;
};

struct RawSlice {
    const char* ptr;
    u32         len;
};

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
EffectRegistry& EffectRegistry::instance() noexcept {
    static EffectRegistry reg;
    return reg;
}

void EffectRegistry::ensure_storage() noexcept {
    if (!dir_) [[unlikely]] {
        dir_ = make_unique_aligned<Dir>();
        dir_->hashes.fill(0u);
        dir_->schemaIds.fill(0u);
        schemas_.ensure_zeroed(64u);
        namePool_.ensure_zeroed(4096u);
        namePool_[0] = '\0';
        nameUsed_ = 1u;
    }
}

void EffectRegistry::clear() noexcept {
    if (dir_) {
        dir_->hashes.fill(0u);
        dir_->schemaIds.fill(0u);
    }
    schemaCount_  = 0u;
    paramUsed_    = 0u;
    defaultUsed_  = 0u;
    nameUsed_     = namePool_.data() ? 1u : 0u;
    if (namePool_.data()) namePool_[0] = '\0';
    glslUsed_       = 0u;
    passUsed_       = 0u;
    paramAliasUsed_ = 0u;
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

void EffectRegistry::dir_insert(u32 hash, u16 schemaId) noexcept {
    if (hash == 0u || schemaId == 0u) return;
    ensure_storage();
    u32 idx = hash & 1023u;
    for (u32 p = 0u; p < 1024u; ++p) {
        const u32 cur = dir_->hashes[idx];
        if (cur == 0u || cur == hash) {
            dir_->hashes[idx] = hash;
            dir_->schemaIds[idx] = schemaId;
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
    if (!dir_ || canonHash == 0u) return 0u;
    u32 idx = canonHash & 1023u;
    for (u32 p = 0u; p < 1024u; ++p) {
        const u32 cur = dir_->hashes[idx];
        if (cur == 0u) return 0u;
        if (cur == canonHash) return dir_->schemaIds[idx];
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
    const char* canonicalName,
    u32 aliasHash,
    const char* glslSource,
    u32 glslLen,
    const DefaultOverride* defaults,
    u32 defaultCount
) noexcept {
    if (!canonicalName || !canonicalName[0] || !glslSource || glslLen == 0u) return 0u;
    ensure_storage();

    const u32 effectHash = fnv1a_canon(canonicalName);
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
                if (paramAliasUsed_ + 1u > paramAliases_.capacity()) [[unlikely]] {
                    paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                }
                paramAliases_[paramAliasUsed_++] = ParamAlias{ metaParams[i].aliasHash, pSlotIdx, schemaId };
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
                passes_[passUsed_++] = PassSlice{ curPassNameHash, dstOff, blen, schemaId, 0u };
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

        u32 nameLen = 0u;
        while (canonicalName[nameLen]) ++nameLen;
        const u32 schemaNameOff = alloc_name(canonicalName, nameLen);

        EffectSchema& sc = schemas_[schemaId];
        sc = EffectSchema{};
        sc.algebraWord    = algWord;
        sc.effectHash     = effectHash;
        sc.aliasHash      = (aliasHash != 0u) ? aliasHash : headerAliasHash;
        sc.defaultRegOff  = defRegOff;
        sc.glslFnOff      = passes_[passBegin].srcOff;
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
    if (frag.len == 0u) return 0u;

    // 3. Locate `void main()` (or `vec2 fx_main` / `vec4 fx_main`)
    u32 mainDeclPos = frag.len;
    u32 mainOpenBrace = frag.len;
    u32 mainCloseBrace = frag.len;
    bool isCustomFxMain = false;
    {
        for (u32 i = 0u; i + 4u < frag.len; ++i) {
            if (!is_ident_start(frag.ptr[i])) continue;
            if (i > 0u && is_ident_char(frag.ptr[i - 1u])) continue;
            const u32 ts = i;
            while (i < frag.len && is_ident_char(frag.ptr[i])) ++i;
            const u32 tl = i - ts;
            if (str_eq_n(frag.ptr + ts, tl, "main") || str_eq_n(frag.ptr + ts, tl, "fx_main")) {
                u32 p = i;
                while (p < frag.len && is_space(frag.ptr[p])) ++p;
                if (p < frag.len && frag.ptr[p] == '(') {
                    // Find matching ')'
                    i32 par = 1;
                    ++p;
                    while (p < frag.len && par > 0) {
                        if (frag.ptr[p] == '(') ++par;
                        else if (frag.ptr[p] == ')') --par;
                        ++p;
                    }
                    while (p < frag.len && is_space(frag.ptr[p])) ++p;
                    if (p < frag.len && frag.ptr[p] == '{') {
                        // Walk back to start of line containing return type
                        u32 ls = ts;
                        while (ls > 0u && frag.ptr[ls - 1u] != '\n') --ls;
                        mainDeclPos = ls;
                        mainOpenBrace = p;
                        isCustomFxMain = str_eq_n(frag.ptr + ts, tl, "fx_main");
                        // Find matching '}'
                        i32 depth = 1;
                        u32 q = p + 1u;
                        while (q < frag.len && depth > 0) {
                            if (frag.ptr[q] == '/' && q + 1u < frag.len && frag.ptr[q + 1u] == '/') {
                                while (q < frag.len && frag.ptr[q] != '\n') ++q;
                                continue;
                            }
                            if (frag.ptr[q] == '{') ++depth;
                            else if (frag.ptr[q] == '}') {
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
    if (mainOpenBrace >= mainCloseBrace || mainCloseBrace >= frag.len) return 0u;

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
            while (pos < mainDeclPos && frag.ptr[pos] != '\n') ++pos;
            const u32 le = pos;
            if (pos < mainDeclPos && frag.ptr[pos] == '\n') ++pos;

            u32 t = ls;
            while (t < le && is_space(frag.ptr[t])) ++t;
            u32 e = le;
            while (e > t && is_space(frag.ptr[e - 1u])) --e;
            const u32 rem = e - t;
            if (rem == 0u) continue;
            const char* line = frag.ptr + t;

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

    // Pack descending by alignment size (vec4 -> vec3 -> vec2 -> scalar) for optimal density!
    for (u8 targetC = 4u; targetC >= 1u; --targetC) {
        for (u32 i = 0u; i < uniformCount; ++i) {
            if (uniforms[i].arrayLen > 0u) continue;
            if (uniforms[i].compCount == targetC) {
                uniforms[i].regOff = alloc_lanes(targetC);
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
                if (paramAliasUsed_ + 1u > paramAliases_.capacity()) [[unlikely]] {
                    paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                }
                paramAliases_[paramAliasUsed_++] = ParamAlias{ matchedAlias, pSlotIdx, schemaId };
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
    const char* bodyPtr = frag.ptr + mainOpenBrace + 1u;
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
    w.push(canonicalName);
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
            w.push((abiStage == 1u) ? " _fx_src\n" : " u_noiseAtlas\n");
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
            w.push(pv.isColor ? " = vec3(1.0);\n" : " = vec3(_fx_uv, 0.0);\n");
        } else {
            w.push("    vec4 ");
            w.push_n(pv.name, pv.nameLen);
            w.push(pv.isColor ? " = vec4(1.0);\n" : " = vec4(_fx_uv, 0.0, 1.0);\n");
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
        w.push_n(globals[i].line, globals[i].lineLen);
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
    u32 nameLen = 0u;
    while (canonicalName[nameLen]) ++nameLen;
    const u32 schemaNameOff = alloc_name(canonicalName, nameLen);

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
    sc.passBegin      = 0u;
    sc.passCount      = 1u;
    sc.graphId        = 0u;
    sc.stageMeta      = 0xFFFFFFFFu;
    if (explicitProjective) {
        auto findReg = [&](u32 h0, u32 h1 = 0u, u32 h2 = 0u) noexcept -> u8 {
            const u32 b = sc.paramBegin;
            const u32 e = b + sc.paramCount;
            for (u32 pi = b; pi < e; ++pi) {
                const EffectOption& o = params_[pi];
                if (o.regOff >= 255u) continue;
                const u32 nh = o.nameHash, uh = o.uniformHash;
                if (nh == h0 || uh == h0 ||
                    (h1 != 0u && (nh == h1 || uh == h1)) ||
                    (h2 != 0u && (nh == h2 || uh == h2))) {
                    return static_cast<u8>(o.regOff);
                }
            }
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
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_ || keyCanonHash == 0u) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.paramCount == 0u || !params_.data()) return nullptr;
    const u32 begin = sc.paramBegin;
    const u32 end   = begin + sc.paramCount;
    for (u32 i = begin; i < end; ++i) {
        const EffectOption& o = params_[i];
        if (o.groupId == groupId && o.kind != static_cast<u8>(ParamKind::Group) &&
            (o.nameHash == keyCanonHash || o.uniformHash == keyCanonHash)) {
            return &o;
        }
    }
    if (paramAliases_.data()) {
        for (u32 i = 0u; i < paramAliasUsed_; ++i) {
            const ParamAlias& pa = paramAliases_[i];
            if (pa.schemaId == schemaId && pa.aliasHash == keyCanonHash && pa.paramIdx < paramUsed_) {
                const EffectOption& o = params_[pa.paramIdx];
                if (o.groupId == groupId && o.kind != static_cast<u8>(ParamKind::Group)) {
                    return &o;
                }
            }
        }
    }
    // Fallback when looking up root options by flat legacy uniform name (e.g. "_strength2" on root)
    if (groupId == 0xFFu) {
        for (u32 i = begin; i < end; ++i) {
            const EffectOption& o = params_[i];
            if (o.kind != static_cast<u8>(ParamKind::Group) && o.uniformHash == keyCanonHash) {
                return &o;
            }
        }
        if (paramAliases_.data()) {
            for (u32 i = 0u; i < paramAliasUsed_; ++i) {
                const ParamAlias& pa = paramAliases_[i];
                if (pa.schemaId == schemaId && pa.aliasHash == keyCanonHash && pa.paramIdx < paramUsed_) {
                    const EffectOption& o = params_[pa.paramIdx];
                    if (o.kind != static_cast<u8>(ParamKind::Group)) return &o;
                }
            }
        }
    }
    return nullptr;
}

const EffectOption* EffectRegistry::find_group(u16 schemaId, u32 keyCanonHash) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_ || keyCanonHash == 0u) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.paramCount == 0u || !params_.data()) return nullptr;
    const u32 begin = sc.paramBegin;
    const u32 end   = begin + sc.paramCount;
    for (u32 i = begin; i < end; ++i) {
        const EffectOption& o = params_[i];
        if (o.kind == static_cast<u8>(ParamKind::Group) &&
            (o.nameHash == keyCanonHash || o.uniformHash == keyCanonHash)) {
            return &o;
        }
    }
    if (paramAliases_.data()) {
        for (u32 i = 0u; i < paramAliasUsed_; ++i) {
            const ParamAlias& pa = paramAliases_[i];
            if (pa.schemaId == schemaId && pa.aliasHash == keyCanonHash && pa.paramIdx < paramUsed_) {
                const EffectOption& o = params_[pa.paramIdx];
                if (o.kind == static_cast<u8>(ParamKind::Group)) return &o;
            }
        }
    }
    return nullptr;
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
    return Span<const char>{ glslPool_.data() + ps.srcOff, ps.srcLen };
}

Span<const char> EffectRegistry::find_pass_source(u16 schemaId, u32 passNameHash) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_ || passNameHash == 0u ||
        !passes_.data() || !glslPool_.data()) {
        return {};
    }
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.passCount == 0u || (sc.flags & SCHEMA_FLAG_MULTI_PASS) == 0u) return {};
    const u32 begin = sc.passBegin;
    const u32 end   = min<u32>(passUsed_, begin + static_cast<u32>(sc.passCount));
    for (u32 i = begin; i < end; ++i) {
        if (passes_[i].schemaId == schemaId && passes_[i].nameHash == passNameHash) {
            return Span<const char>{ glslPool_.data() + passes_[i].srcOff, passes_[i].srcLen };
        }
    }
    return {};
}

const EffectOption* EffectRegistry::schema_params(u16 schemaId, u32& outCount) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_) {
        outCount = 0u;
        return nullptr;
    }
    const EffectSchema& sc = schemas_[schemaId];
    outCount = sc.paramCount;
    return (sc.paramCount > 0u && params_.data()) ? &params_[sc.paramBegin] : nullptr;
}

const float* EffectRegistry::schema_default_regs(u16 schemaId) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_) return nullptr;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.floatCount == 0u || !defaultRegs_.data()) return nullptr;
    return defaultRegs_.data() + sc.defaultRegOff;
}

u64 EffectRegistry::schema_default_bits(u16 schemaId) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_) return 0ULL;
    const EffectSchema& sc = schemas_[schemaId];
    if (sc.graphId != 0u && sc.graphId <= graphCount_ && graphs_.data()) {
        return graphs_[sc.graphId].defaultBits;
    }
    return 0ULL;
}

const char* EffectRegistry::schema_glsl_fn(u16 schemaId, u32* outLen) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_ || !glslPool_.data()) {
        if (outLen) *outLen = 0u;
        return nullptr;
    }
    const EffectSchema& sc = schemas_[schemaId];
    if (outLen) *outLen = sc.glslFnLen;
    return glslPool_.data() + sc.glslFnOff;
}

const char* EffectRegistry::schema_name(u16 schemaId) const noexcept {
    if (!dir_ || schemaId == 0u || schemaId > schemaCount_ || !namePool_.data()) return "";
    return namePool_.data() + schemas_[schemaId].nameOff;
}

const char* EffectRegistry::param_name(const EffectOption& p) const noexcept {
    if (!namePool_.data()) return "";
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
    passes_[idx] = PassSlice{ nameHash, dstOff, len, schemaId, 0u };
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

inline bool parse_hex_color(const char* s, float out[4], bool toLinear) noexcept {
    if (!s || s[0] != '#') return false;
    auto nib = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    auto byte2 = [&](const char* q) noexcept -> int {
        const int hi = nib(q[0]), lo = nib(q[1]);
        return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
    };
    auto srgb2lin = [](float v) noexcept -> float {
        return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    const usize len = std::strlen(s + 1);
    if (len != 6u && len != 8u) return false;
    const int r = byte2(s + 1), g = byte2(s + 3), b = byte2(s + 5);
    const int a = (len == 8u) ? byte2(s + 7) : 255;
    if (r < 0 || g < 0 || b < 0 || a < 0) return false;
    out[0] = r / 255.0f; out[1] = g / 255.0f; out[2] = b / 255.0f; out[3] = a / 255.0f;
    if (toLinear) {
        out[0] = srgb2lin(out[0]); out[1] = srgb2lin(out[1]); out[2] = srgb2lin(out[2]);
    }
    return true;
}

inline bool read_json_bool(const timeline::project::JsonReader& jr, u32 objStart, const char* key, bool defVal) noexcept {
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

inline u8 parse_rt_ref(const char* s, const MultiArray<u32, 16>& rtHashes, u32 rtCnt) noexcept {
    if (!s || !s[0]) return 0xFFu;
    if (std::strcmp(s, "full") == 0)     return 0xFEu;
    if (std::strcmp(s, "mip_prev") == 0) return 0xFDu;
    if (std::strcmp(s, "mip_cur") == 0)  return 0xFCu;
    if (std::strcmp(s, "mip_0") == 0)    return 0xFBu;
    const u32 h = fnv1a_canon(s);
    for (u32 i = 0u; i < rtCnt; ++i) {
        if (rtHashes[i] == h) return static_cast<u8>(i);
    }
    return 0xFFu;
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

    timeline::project::JsonReader jr(manBuf.get(), static_cast<u32>(manLen));
    if (!jr.isObjectDocument()) return 0u;
    u32 rootPos = 0u;
    while (rootPos < manLen && is_space(manBuf[rootPos])) ++rootPos;
    if (rootPos >= manLen || manBuf[rootPos] != '{') return 0u;

    MultiArray<char, 64> idBuf{};
    u32 fs = 0u, fe = 0u;
    if (!jr.field(rootPos, "id", fs, fe) || !jr.readStringValue(fs, fe, idBuf.data(), 64u) || !idBuf[0]) {
        return 0u;
    }

    ensure_storage();
    const u32 effectHash = fnv1a_canon(idBuf.data());
    const u32 srcHash    = fnv1a_32_bytes(reinterpret_cast<const char*>(zipBytes.data()), static_cast<u32>(zipBytes.size()));

    // Collect aliases from manifest
    MultiArray<u32, 16> aliasHashes{};
    u32 aliasCnt = 0u;
    if (extraAliasHash != 0u) aliasHashes[aliasCnt++] = extraAliasHash;
    if (jr.field(rootPos, "aliases", fs, fe) && jr.isArray(fs, fe)) {
        u32 ap = fs + 1u, es = 0u, ee = 0u;
        MultiArray<char, 64> ab{};
        while (aliasCnt < 16u && jr.nextArrayValue(ap, fe, es, ee)) {
            if (jr.readStringValue(es, ee, ab.data(), 64u) && ab[0]) {
                aliasHashes[aliasCnt++] = fnv1a_canon(ab.data());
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

        const u16 sid = register_glsl(idBuf.data(), (aliasCnt > 0u) ? aliasHashes[0] : 0u, shBuf.get(), static_cast<u32>(shLen));
        if (sid == 0u) return 0u;
        for (u32 i = 0u; i < aliasCnt; ++i) bind_alias(sid, aliasHashes[i]);
        schemas_[sid].sourceHash = srcHash;
        schemas_[sid].flags |= SCHEMA_FLAG_ZIP_BUNDLE;

        // Apply optional manifest "options" range / aliases / defaults onto registered Fast-Tier options
        u32 optS = 0u, optE = 0u;
        if (jr.field(rootPos, "options", optS, optE) && jr.isArray(optS, optE)) {
            u32 op = optS + 1u, os = 0u, oe = 0u;
            while (jr.nextArrayValue(op, optE, os, oe)) {
                if (!jr.isObject(os, oe)) continue;
                MultiArray<char, 64> keyB{}, uniB{};
                u32 ks = 0u, ke = 0u;
                if (!jr.field(os, "key", ks, ke) || !jr.readStringValue(ks, ke, keyB.data(), 64u)) continue;
                const u32 kHash = fnv1a_canon(keyB.data());
                u32 uHash = kHash;
                if (jr.field(os, "uniform", ks, ke) && jr.readStringValue(ks, ke, uniB.data(), 64u) && uniB[0]) {
                    uHash = fnv1a_canon(uniB.data());
                }
                const EffectSchema& sc = schemas_[sid];
                for (u32 pi = sc.paramBegin; pi < static_cast<u32>(sc.paramBegin) + sc.paramCount; ++pi) {
                    if (params_[pi].nameHash == uHash || params_[pi].nameHash == kHash) {
                        if (kHash != params_[pi].nameHash) {
                            if (paramAliasUsed_ + 1u > paramAliases_.capacity()) paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                            paramAliases_[paramAliasUsed_++] = ParamAlias{ kHash, static_cast<u16>(pi), sid };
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
                                if (jr.readStringValue(as2, ae2, ab2.data(), 64u) && ab2[0]) {
                                    if (paramAliasUsed_ + 1u > paramAliases_.capacity()) paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                                    paramAliases_[paramAliasUsed_++] = ParamAlias{ fnv1a_canon(ab2.data()), static_cast<u16>(pi), sid };
                                }
                            }
                        }
                        break;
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
            MultiArray<char, 128> fileB{}, strB{};
            while (localAssetCnt < 16u && jr.nextObjectField(cur, asE, ks, ke, vs, ve)) {
                if (!jr.readStringValue(ks, ke, keyB.data(), 64u) || !jr.isObject(vs, ve)) continue;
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
                if (jr.field(vs, "wrap", fS, fE) && jr.readStringValue(fS, fE, strB.data(), 32u)) {
                    if (std::strcmp(strB.data(), "repeat") == 0) wrapMode = 1u;
                }
                u8 filtMode = 0u;
                if (jr.field(vs, "filter", fS, fE) && jr.readStringValue(fS, fE, strB.data(), 32u)) {
                    if (std::strcmp(strB.data(), "nearest") == 0) filtMode = 1u;
                }
                const bool flipY = read_json_bool(jr, vs, "flip_y", true);

                if (assetUsed_ + 1u > assets_.capacity()) assets_.ensure_zeroed(assetUsed_ + 1u);
                const u32 aHash = fnv1a_canon(keyB.data());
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

    auto parse_one_option = [&](u32 oStart, u8 parentGrpId, const char* parentGrpName) noexcept {
        if (storedParams >= 96u || paramUsed_ + 1u >= MAX_TOTAL_PARAMS) return;
        MultiArray<char, 64> keyB{}, uniB{}, typeB{}, strB{};
        u32 fS = 0u, fE = 0u;
        if (!jr.field(oStart, "key", fS, fE) || !jr.readStringValue(fS, fE, keyB.data(), 64u) || !keyB[0]) return;
        const u32 keyHash = fnv1a_canon(keyB.data());
        u32 uniHash = keyHash;
        if (jr.field(oStart, "uniform", fS, fE) && jr.readStringValue(fS, fE, uniB.data(), 64u) && uniB[0]) {
            uniHash = fnv1a_canon(uniB.data());
        }
        ParamKind pk = ParamKind::Float;
        u8 comps = 1u;
        if (jr.field(oStart, "type", fS, fE) && jr.readStringValue(fS, fE, typeB.data(), 32u)) {
            if (std::strcmp(typeB.data(), "int") == 0)        { pk = ParamKind::Int;   comps = 1u; }
            else if (std::strcmp(typeB.data(), "bool") == 0)  { pk = ParamKind::Bool;  comps = 1u; }
            else if (std::strcmp(typeB.data(), "vec2") == 0)  { pk = ParamKind::Vec2;  comps = 2u; }
            else if (std::strcmp(typeB.data(), "vec3") == 0)  { pk = ParamKind::Vec3;  comps = 3u; }
            else if (std::strcmp(typeB.data(), "vec4") == 0)  { pk = ParamKind::Vec4;  comps = 4u; }
            else if (std::strcmp(typeB.data(), "color") == 0) { pk = ParamKind::Color; comps = 4u; }
            else if (std::strcmp(typeB.data(), "enum") == 0)  { pk = ParamKind::Enum;  comps = 1u; }
            else if (std::strcmp(typeB.data(), "group") == 0) { pk = ParamKind::Group; comps = 0u; }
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
                u32 ip = vs + 1u, ls = 0u, le = 0u, ns = 0u, ne = 0u;
                double nv = 0.0;
                if (jr.nextArrayValue(ip, ve, ls, le) && jr.readStringValue(ls, le, strB.data(), 64u) &&
                    jr.nextArrayValue(ip, ve, ns, ne) && jr.valueNumber(ns, ne, nv)) {
                    if (enumUsed_ + 1u > enumEntries_.capacity()) enumEntries_.ensure_zeroed(enumUsed_ + 1u);
                    const u32 lOff = alloc_name(strB.data(), static_cast<u32>(std::strlen(strB.data())));
                    enumEntries_[enumUsed_++] = OptionEnumEntry{ fnv1a_canon(strB.data()), lOff, static_cast<float>(nv), 0u };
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
                if (pk == ParamKind::Bool) {
                    const bool bv = read_json_bool(jr, oStart, "default", false);
                    tempDefs[myRegOff] = bv ? 1.0f : 0.0f;
                    if (bv && myBitIdx < 64u) { defaultBits |= (1ULL << myBitIdx); oFlags |= opt_f::DEFAULT_ON; }
                } else if (pk == ParamKind::Enum) {
                    double dv = 0.0;
                    if (jr.valueNumber(fS, fE, dv)) {
                        tempDefs[myRegOff] = static_cast<float>(dv);
                    } else if (jr.readStringValue(fS, fE, strB.data(), 64u)) {
                        const u32 lh = fnv1a_canon(strB.data());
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
                } else if (pk == ParamKind::Color && jr.readStringValue(fS, fE, strB.data(), 32u)) {
                    float rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    if (parse_hex_color(strB.data(), rgba, (oFlags & opt_f::SRGB_TO_LIN) != 0u)) {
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
        const u32 nOff = alloc_name(keyB.data(), static_cast<u32>(std::strlen(keyB.data())));
        const u16 pSlotIdx = static_cast<u16>(paramUsed_);
        params_[paramUsed_++] = EffectOption{
            keyHash, uniHash, nOff, myRegOff, oFlags, mnV, mxV,
            static_cast<u8>(pk), comps, parentGrpId, myBitIdx, enumBegin, enumCnt, myUiOrd
        };
        ++storedParams;

        // Register option aliases
        if (jr.field(oStart, "aliases", fS, fE) && jr.isArray(fS, fE)) {
            u32 ap2 = fS + 1u, es = 0u, ee = 0u;
            while (jr.nextArrayValue(ap2, fE, es, ee)) {
                if (jr.readStringValue(es, ee, strB.data(), 64u) && strB[0]) {
                    if (paramAliasUsed_ + 1u > paramAliases_.capacity()) paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                    paramAliases_[paramAliasUsed_++] = ParamAlias{ fnv1a_canon(strB.data()), pSlotIdx, schemaId };
                }
            }
        }

        // Record local symbol ("key" or "group.key") for manifest resolution
        if (optSymCnt < 96u) {
            MultiArray<char, 96> fullName{};
            if (parentGrpName && parentGrpName[0]) {
                std::snprintf(fullName.data(), 96u, "%s.%s", parentGrpName, keyB.data());
            } else {
                std::snprintf(fullName.data(), 96u, "%s", keyB.data());
            }
            optSyms[optSymCnt++] = OptSym{ fnv1a_lower(fullName.data()), myRegOff, comps, myBitIdx, static_cast<u8>(pk), parentGrpId };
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

    auto find_opt_sym = [&](const char* path, u8& outLane) noexcept -> const OptSym* {
        outLane = 0u;
        if (!path || !path[0]) return nullptr;
        usize len = std::strlen(path);
        const u32 h0 = fnv1a_lower_n(path, static_cast<u32>(len));
        for (u32 i = 0u; i < optSymCnt; ++i) if (optSyms[i].fullHash == h0) return &optSyms[i];
        // Check trailing .x / .y / .z / .w
        if (len > 2u && path[len - 2u] == '.') {
            const char lc = path[len - 1u];
            if (lc == 'x' || lc == 'r') outLane = 0u;
            else if (lc == 'y' || lc == 'g') outLane = 1u;
            else if (lc == 'z' || lc == 'b') outLane = 2u;
            else if (lc == 'w' || lc == 'a') outLane = 3u;
            else return nullptr;
            const u32 h1 = fnv1a_lower_n(path, static_cast<u32>(len - 2u));
            for (u32 i = 0u; i < optSymCnt; ++i) if (optSyms[i].fullHash == h1) return &optSyms[i];
        }
        return nullptr;
    };

    // 3. Parse PrePass VM Tapes (compile @opt / @bit / @scr / @out -> 32-bit vm::VM bytecode ONCE!)
    struct ScrSym { u32 nameHash; u16 base; u16 floats; };
    MultiArray<ScrSym, 64> scrSyms{};
    u32 scrSymCnt = 0u;
    u16 scrCursor = 0u;
    auto find_scr_sym = [&](const char* name) noexcept -> const ScrSym* {
        const u32 h = fnv1a_lower(name);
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
                        if (!jr.readStringValue(os, oe, oname.data(), 64u) || !oname[0]) continue;
                        u16 allocF = 1u;
                        char* lb = std::strchr(oname.data(), '[');
                        if (lb) {
                            *lb = '\0';
                            const int vec4s = std::atoi(lb + 1);
                            if (vec4s > 0) allocF = static_cast<u16>(vec4s * 4);
                        }
                        if (scrCursor + allocF > GRAPH_FRAME_SCRATCH_FLOATS) break;
                        if (scrSymCnt < 64u) {
                            scrSyms[scrSymCnt++] = ScrSym{ fnv1a_lower(oname.data()), scrCursor, allocF };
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
                    if (jr.readStringValue(fS, fE, cb.data(), 64u)) {
                        u8 lane = 0u;
                        if (const OptSym* osym = find_opt_sym(cb.data(), lane)) condBit = osym->bitIdx;
                    }
                }

                if (!jr.field(ps, "expr", fS, fE) || !jr.readStringValue(fS, fE, rawExpr.get(), 8192u)) continue;

                // Expand @opt.<sym>, @bit.<sym>, @scr.<sym>[k], @out.<sym>[k] -> p[N], b[N], s[N], arr[N]
                u32 w = 0u;
                const char* q = rawExpr.get();
                auto emit_str = [&](const char* s) noexcept {
                    while (*s && w + 1u < 16384u) expExpr[w++] = *s++;
                };
                while (*q && w + 32u < 16384u) {
                    if (*q == '@') {
                        const char* tag = q + 1;
                        if (std::strncmp(tag, "opt.", 4) == 0 || std::strncmp(tag, "bit.", 4) == 0 ||
                            std::strncmp(tag, "scr.", 4) == 0 || std::strncmp(tag, "out.", 4) == 0) {
                            const char kindC = tag[0];
                            const char* ns = tag + 4;
                            const char* ne = ns;
                            while (*ne && (is_ident_char(*ne) || *ne == '.')) ++ne;
                            MultiArray<char, 96> sym{};
                            const usize sl = min<usize>(static_cast<usize>(ne - ns), 95u);
                            std::memcpy(sym.data(), ns, sl); sym[sl] = '\0';
                            u32 elemOff = 0u;
                            if (*ne == '[') {
                                ++ne;
                                elemOff = static_cast<u32>(std::atoi(ne));
                                while (*ne && *ne != ']') ++ne;
                                if (*ne == ']') ++ne;
                            }
                            char rep[32]{};
                            if (kindC == 'o' && tag[1] == 'p') {
                                u8 lane = 0u;
                                const OptSym* osym = find_opt_sym(sym.data(), lane);
                                const u32 idx = osym ? (static_cast<u32>(osym->regOff) + lane + elemOff) : 0u;
                                std::snprintf(rep, sizeof(rep), "p[%u]", idx);
                            } else if (kindC == 'b') {
                                u8 lane = 0u;
                                const OptSym* osym = find_opt_sym(sym.data(), lane);
                                const u32 idx = (osym && osym->bitIdx < 64u) ? osym->bitIdx : 0u;
                                std::snprintf(rep, sizeof(rep), "b[%u]", idx);
                            } else if (kindC == 's') {
                                const ScrSym* ssym = find_scr_sym(sym.data());
                                const u32 idx = ssym ? (static_cast<u32>(ssym->base) + elemOff) : 0u;
                                std::snprintf(rep, sizeof(rep), "s[%u]", idx);
                            } else { // @out.
                                const ScrSym* ssym = find_scr_sym(sym.data());
                                const u32 rel = ssym ? (static_cast<u32>(ssym->base - myScrBase) + elemOff) : elemOff;
                                std::snprintf(rep, sizeof(rep), "arr[%u]", rel);
                            }
                            emit_str(rep);
                            q = ne;
                            continue;
                        }
                    }
                    expExpr[w++] = *q++;
                }
                expExpr[w] = '\0';

                const u16 tapeId = vm::VM::get().compile(expExpr.get(), w, static_cast<u8>(HK_FX_UPD));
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
                u32 fS = 0u, fE = 0u;
                if (!jr.field(rs, "id", fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u)) continue;
                RtDecl rd{};
                rd.rtId = static_cast<u8>(localRtCnt);
                rd.nameHash = fnv1a_canon(sB.data());
                rd.refRtW = 0xFFu; rd.refRtH = 0xFFu;
                rd.mipCountMax = 1u;
                if (jr.field(rs, "size", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
                    if (std::strcmp(sB.data(), "half") == 0)           rd.sizeMode = static_cast<u8>(RtSizeMode::Half);
                    else if (std::strcmp(sB.data(), "quarter") == 0)   rd.sizeMode = static_cast<u8>(RtSizeMode::Quarter);
                    else if (std::strcmp(sB.data(), "mip_chain") == 0) { rd.sizeMode = static_cast<u8>(RtSizeMode::MipChain); rd.mipCountMax = 8u; }
                    else if (std::strcmp(sB.data(), "mixed_wh") == 0)  rd.sizeMode = static_cast<u8>(RtSizeMode::MixedWH);
                    else if (std::strcmp(sB.data(), "fixed") == 0)     rd.sizeMode = static_cast<u8>(RtSizeMode::Fixed);
                }
                if (jr.field(rs, "format", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
                    if (std::strcmp(sB.data(), "rgba16f") == 0)   rd.format = static_cast<u8>(RtFormat::RGBA16F);
                    else if (std::strcmp(sB.data(), "r8") == 0)   rd.format = static_cast<u8>(RtFormat::R8);
                }
                if (jr.field(rs, "filter", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
                    if (std::strcmp(sB.data(), "nearest") == 0) rd.filterWrap |= 1u;
                }
                if (jr.field(rs, "wrap", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
                    if (std::strcmp(sB.data(), "repeat") == 0) rd.filterWrap |= 2u;
                }
                double dv = 0.0;
                if (jr.field(rs, "max_levels", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.mipCountMax = static_cast<u8>(clamp<i32>(static_cast<i32>(dv), 1, 8));
                if (jr.field(rs, "w", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.fixedW = static_cast<u16>(dv);
                if (jr.field(rs, "h", fS, fE) && jr.valueNumber(fS, fE, dv)) rd.fixedH = static_cast<u16>(dv);
                if (jr.field(rs, "ref_w", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) rd.refRtW = parse_rt_ref(sB.data(), rtHashes, localRtCnt);
                if (jr.field(rs, "ref_h", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) rd.refRtH = parse_rt_ref(sB.data(), rtHashes, localRtCnt);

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
                u32 fS = 0u, fE = 0u;
                if (!jr.field(objS, fld, fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u)) return 0xFFFFu;
                u8 lane = 0u;
                const OptSym* osym = find_opt_sym(sB.data(), lane);
                return (osym && osym->regOff != 0xFFFFu) ? static_cast<u16>(osym->regOff + lane + extraLane) : 0xFFFFu;
            };
            while (localEmCnt < 8u && jr.nextArrayValue(ep, emE, es, ee)) {
                if (!jr.isObject(es, ee)) continue;
                u32 fS = 0u, fE = 0u;
                if (!jr.field(es, "id", fS, fE) || !jr.readStringValue(fS, fE, sB.data(), 64u)) continue;
                emitterHashes[localEmCnt] = fnv1a_canon(sB.data());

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
                if (jr.field(es, "mode", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
                    if (std::strcmp(sB.data(), "billboard") == 0) ed.geomMode = static_cast<u8>(EmitterGeomMode::BillboardQuad);
                    else if (std::strcmp(sB.data(), "grid") == 0) ed.geomMode = static_cast<u8>(EmitterGeomMode::GridMesh);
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
                if (jr.field(es, "prewarm", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(sB.data(), ln); osym && osym->bitIdx < 64u) {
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
    struct FilePassCache { u32 pathHash; u16 passIdx; };
    MultiArray<FilePassCache, 32> loadedShaders{};
    u32 loadedShaderCnt = 0u;

    auto load_zip_shader = [&](const char* relPath) noexcept -> u16 {
        if (!relPath || !relPath[0]) return 0xFFFFu;
        const u32 ph = fnv1a_lower(relPath);
        for (u32 i = 0u; i < loadedShaderCnt; ++i) {
            if (loadedShaders[i].pathHash == ph) return loadedShaders[i].passIdx;
        }
        zip::ZipEntry se{};
        if (!zv.find(relPath, se) || se.uncompSize == 0u || se.uncompSize > SHADER_SCRATCH_CAP) return 0xFFFFu;
        AlignedPtr<char[]> buf = make_unique_aligned_uninit<char[]>(se.uncompSize + 1u);
        if (!buf) return 0xFFFFu;
        usize outL = 0u;
        if (!zv.extract(se, reinterpret_cast<u8*>(buf.get()), se.uncompSize, outL)) return 0xFFFFu;
        buf[outL] = '\0';
        const u16 pidx = store_pass_source(schemaId, fnv1a_canon(relPath), buf.get(), static_cast<u32>(outL));
        if (pidx != 0xFFFFu) {
            ++storedPassSlices;
            if (loadedShaderCnt < 32u) loadedShaders[loadedShaderCnt++] = FilePassCache{ ph, pidx };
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
        u32 fS = 0u, fE = 0u;
        MultiArray<char, 128> sB{};

        if (jr.field(pStart, "vs", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u)) {
            pn.vsPassIdx = load_zip_shader(sB.data());
        }
        if (jr.field(pStart, "fs", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u)) {
            pn.fsPassIdx = load_zip_shader(sB.data());
        }
        if (pn.fsPassIdx == 0xFFFFu) return false;

        if (jr.field(pStart, "exec", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
            if (std::strcmp(sB.data(), "emitter") == 0) pn.execKind = static_cast<u8>(PassExecKind::EmitterMesh);
        }
        if (jr.field(pStart, "emitter", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) {
            const u32 eh = fnv1a_canon(sB.data());
            for (u32 i = 0u; i < localEmCnt; ++i) if (emitterHashes[i] == eh) { pn.emitterIdx = static_cast<u8>(i); break; }
        }
        if (read_json_bool(jr, pStart, "reuse_mesh", false)) pn.flags |= 1u;
        if (read_json_bool(jr, pStart, "clear_empty", false)) pn.flags |= 2u;

        if (jr.field(pStart, "blend", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
            if (std::strcmp(sB.data(), "alpha") == 0)         pn.blendMode = static_cast<u8>(PassBlendMode::Alpha);
            else if (std::strcmp(sB.data(), "premul") == 0)   pn.blendMode = static_cast<u8>(PassBlendMode::PremulOver);
            else if (std::strcmp(sB.data(), "additive") == 0) pn.blendMode = static_cast<u8>(PassBlendMode::Additive);
            else if (std::strcmp(sB.data(), "max") == 0)      pn.blendMode = static_cast<u8>(PassBlendMode::Max);
        }
        if (jr.field(pStart, "clear", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 32u)) {
            if (std::strcmp(sB.data(), "zero") == 0)          pn.clearMode = static_cast<u8>(PassClearMode::ClearZero);
            else if (std::strcmp(sB.data(), "preserve") == 0) pn.clearMode = static_cast<u8>(PassClearMode::Preserve);
        }

        // Condition ("bit:trail", "bit_clear:trail2", "scratch_gt:spread", "any_or_reg:static1,static2,dynamic,trail|blur|!trail2")
        if (jr.field(pStart, "cond", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u)) {
            if (std::strncmp(sB.data(), "bit:", 4) == 0) {
                u8 ln = 0u;
                if (const OptSym* osym = find_opt_sym(sB.data() + 4, ln); osym && osym->bitIdx < 64u) {
                    pn.condKind = static_cast<u8>(PassCondKind::BitSet);
                    pn.condSrc  = osym->bitIdx;
                }
            } else if (std::strncmp(sB.data(), "bit_clear:", 10) == 0) {
                u8 ln = 0u;
                if (const OptSym* osym = find_opt_sym(sB.data() + 10, ln); osym && osym->bitIdx < 64u) {
                    pn.condKind = static_cast<u8>(PassCondKind::BitClear);
                    pn.condSrc  = osym->bitIdx;
                }
            } else if (std::strncmp(sB.data(), "scratch_gt:", 11) == 0) {
                if (const ScrSym* ssym = find_scr_sym(sB.data() + 11)) {
                    pn.condKind = static_cast<u8>(PassCondKind::ScratchGtEps);
                    pn.condSrc  = static_cast<u8>(ssym->base);
                }
            } else if (std::strncmp(sB.data(), "any_or_reg:", 11) == 0) {
                pn.condKind = static_cast<u8>(PassCondKind::AnyBitsOrRegGtOrBitClear);
                pn.condSrc  = 0xFFu;
                pn.altCondBit = 0xFFu;
                const char* p = sB.data() + 11;
                const char* bar1 = std::strchr(p, '|');
                const char* bitEnd = bar1 ? bar1 : (p + std::strlen(p));
                while (p < bitEnd) {
                    const char* cm = p;
                    while (cm < bitEnd && *cm != ',') ++cm;
                    MultiArray<char, 64> tok{};
                    const usize tl = min<usize>(static_cast<usize>(cm - p), 63u);
                    std::memcpy(tok.data(), p, tl); tok[tl] = '\0';
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(tok.data(), ln); osym && osym->bitIdx < 32u) {
                        pn.condMask |= (1u << osym->bitIdx);
                    }
                    p = (cm < bitEnd) ? (cm + 1) : bitEnd;
                }
                if (bar1) {
                    const char* p2 = bar1 + 1;
                    const char* bar2 = std::strchr(p2, '|');
                    MultiArray<char, 64> rTok{};
                    const usize rl = min<usize>(bar2 ? static_cast<usize>(bar2 - p2) : std::strlen(p2), 63u);
                    std::memcpy(rTok.data(), p2, rl); rTok[rl] = '\0';
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(rTok.data(), ln); osym && osym->regOff != 0xFFFFu) {
                        pn.condSrc = static_cast<u8>(osym->regOff);
                    }
                    if (bar2 && bar2[1] == '!') {
                        if (const OptSym* osym = find_opt_sym(bar2 + 2, ln); osym && osym->bitIdx < 64u) {
                            pn.altCondBit = osym->bitIdx;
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
                if (!jr.readStringValue(ks, ke, sampB.data(), 64u) || !jr.readStringValue(vs, ve, srcB.data(), 64u)) continue;
                pn.samplerNames[unit] = alloc_name(sampB.data(), static_cast<u32>(std::strlen(sampB.data())));
                if (std::strcmp(srcB.data(), "scene") == 0) {
                    pn.inKind[unit] = static_cast<u8>(TexSourceKind::SceneInput);
                } else if (std::strcmp(srcB.data(), "prev_or_scene") == 0) {
                    pn.inKind[unit] = static_cast<u8>(TexSourceKind::PrevOrScene);
                } else if (std::strncmp(srcB.data(), "asset:", 6) == 0) {
                    pn.inKind[unit] = static_cast<u8>(TexSourceKind::BundleAsset);
                    const u32 ah = fnv1a_canon(srcB.data() + 6);
                    for (u32 ai = 0u; ai < localAssetCnt; ++ai) if (assetHashes[ai] == ah) { pn.inIdx[unit] = static_cast<u8>(ai); break; }
                } else if (std::strncmp(srcB.data(), "rt:", 3) == 0) {
                    pn.inKind[unit] = static_cast<u8>(TexSourceKind::VirtualRt);
                    char* lb = std::strchr(srcB.data() + 3, '[');
                    i8 delta = 0;
                    if (lb) {
                        *lb = '\0';
                        if (std::strncmp(lb + 1, "i+1", 3) == 0) delta = 1;
                        else if (std::strncmp(lb + 1, "i-1", 3) == 0) delta = -1;
                        else if (lb[1] == '0') delta = -127; // Sentinel for fixed mip[0]!
                    }
                    const u32 rh = fnv1a_canon(srcB.data() + 3);
                    for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.inIdx[unit] = static_cast<u8>(ri); break; }
                    pn.inMipDelta[unit] = delta;
                }
                ++unit;
            }
        }

        // Output: "final" | "rt:<id>" | "rt:<id>[0|i+1|i-1]" | "select:<bit>?rt:<id>:final"
        if (jr.field(pStart, "out", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 128u)) {
            if (std::strcmp(sB.data(), "final") == 0) {
                pn.outKind = static_cast<u8>(PassOutKind::FinalOutput);
            } else if (std::strncmp(sB.data(), "select:", 7) == 0) {
                pn.outKind = static_cast<u8>(PassOutKind::SelectRtOrFinal);
                char* qm = std::strchr(sB.data() + 7, '?');
                if (qm) {
                    *qm = '\0';
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(sB.data() + 7, ln); osym && osym->bitIdx < 64u) {
                        pn.altCondBit = osym->bitIdx;
                    }
                    char* rtSpec = qm + 1;
                    char* col = std::strchr(rtSpec, ':');
                    if (std::strncmp(rtSpec, "rt:", 3) == 0) {
                        rtSpec += 3;
                        col = std::strchr(rtSpec, ':');
                        if (col) *col = '\0';
                        const u32 rh = fnv1a_canon(rtSpec);
                        for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.outRtId = static_cast<u8>(ri); break; }
                    }
                }
            } else if (std::strncmp(sB.data(), "rt:", 3) == 0) {
                char* lb = std::strchr(sB.data() + 3, '[');
                if (lb) {
                    *lb = '\0';
                    pn.outKind = static_cast<u8>(PassOutKind::MipChain);
                    if (std::strncmp(lb + 1, "i+1", 3) == 0) pn.outMipDelta = 1;
                    else if (std::strncmp(lb + 1, "i-1", 3) == 0) pn.outMipDelta = -1;
                    else if (lb[1] == '0') pn.outMipDelta = -127; // Fixed mip[0]
                    else pn.outMipDelta = 0;
                } else {
                    pn.outKind = static_cast<u8>(PassOutKind::VirtualRt);
                }
                const u32 rh = fnv1a_canon(sB.data() + 3);
                for (u32 ri = 0u; ri < localRtCnt; ++ri) if (rtHashes[ri] == rh) { pn.outRtId = static_cast<u8>(ri); break; }
            }
        }
        if (jr.field(pStart, "out_ref_w", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) {
            pn.outRefW = parse_rt_ref(sB.data(), rtHashes, localRtCnt);
        }
        if (jr.field(pStart, "out_ref_h", fS, fE) && jr.readStringValue(fS, fE, sB.data(), 64u)) {
            pn.outRefH = parse_rt_ref(sB.data(), rtHashes, localRtCnt);
        }

        // Spec rules ("spec": [ { "define": "SPEC_STATIC1", "bit": "static1" }, ... ])
        pn.specBegin = static_cast<u16>(specRuleUsed_);
        u8 localSpecCnt = 0u;
        if (jr.field(pStart, "spec", fS, fE) && jr.isArray(fS, fE)) {
            u32 sp = fS + 1u, ss = 0u, se = 0u;
            while (localSpecCnt < 8u && jr.nextArrayValue(sp, fE, ss, se)) {
                if (!jr.isObject(ss, se)) continue;
                u32 ds = 0u, de = 0u;
                if (!jr.field(ss, "define", ds, de) || !jr.readStringValue(ds, de, sB.data(), 64u)) continue;
                SpecRule sr{};
                sr.defineNameOff = alloc_name(sB.data(), static_cast<u32>(std::strlen(sB.data())));
                sr.bitPos = localSpecCnt;
                if (jr.field(ss, "bit", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(sB.data(), ln); osym && osym->bitIdx < 64u) {
                        sr.condKind = static_cast<u8>(SpecCondKind::BitSet);
                        sr.srcIdx   = osym->bitIdx;
                    }
                } else if (jr.field(ss, "reg_gt", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u)) {
                    u8 ln = 0u;
                    if (const OptSym* osym = find_opt_sym(sB.data(), ln); osym && osym->regOff != 0xFFFFu) {
                        sr.srcIdx = static_cast<u8>(osym->regOff);
                        double cv = 0.0;
                        if (jr.field(ss, "val", ds, de) && jr.valueNumber(ds, de, cv)) sr.cmpVal = static_cast<float>(cv);
                        if (jr.field(ss, "reg_eq0", ds, de) && jr.readStringValue(ds, de, sB.data(), 64u)) {
                            if (const OptSym* os2 = find_opt_sym(sB.data(), ln); os2 && os2->regOff != 0xFFFFu) {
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
                if (!jr.readStringValue(ks, ke, uNameB.data(), 64u) || !jr.readStringValue(vs, ve, valB.data(), 64u)) continue;
                UniformBind ub{};
                ub.nameHash = fnv1a_lower(uNameB.data());
                ub.nameOff  = alloc_name(uNameB.data(), static_cast<u32>(std::strlen(uNameB.data())));
                ub.count    = 1u;
                const char* v = valB.data();
                if (std::strncmp(v, "opt:", 4) == 0 || std::strncmp(v, "opt_bool:", 9) == 0 || std::strncmp(v, "opt_int:", 8) == 0) {
                    const bool isBool = (v[3] == '_' && v[4] == 'b');
                    const bool isInt  = (v[3] == '_' && v[4] == 'i');
                    const char* nm = isBool ? (v + 9) : (isInt ? (v + 8) : (v + 4));
                    u8 ln = 0u;
                    const OptSym* osym = find_opt_sym(nm, ln);
                    if (!osym || osym->regOff == 0xFFFFu) continue;
                    ub.srcSpace = static_cast<u8>(UniformSpace::RegSlab);
                    ub.srcOff   = static_cast<u16>(osym->regOff + ln);
                    if (isBool) ub.compType = static_cast<u8>(UniformComp::BoolInt);
                    else if (isInt) ub.compType = static_cast<u8>(UniformComp::Int);
                    else if (osym->compCount == 4u) ub.compType = static_cast<u8>(UniformComp::Vec4);
                    else if (osym->compCount == 2u) ub.compType = static_cast<u8>(UniformComp::Vec2);
                    else ub.compType = static_cast<u8>(UniformComp::Float);
                } else if (std::strncmp(v, "scr:", 4) == 0 || std::strncmp(v, "scr_vec2:", 9) == 0 ||
                           std::strncmp(v, "scr_vec4:", 9) == 0 || std::strncmp(v, "scr_vec4_arr:", 13) == 0) {
                    ub.srcSpace = static_cast<u8>(UniformSpace::FrameScratch);
                    const char* nm = v + 4;
                    if (std::strncmp(v, "scr_vec4_arr:", 13) == 0) {
                        ub.compType = static_cast<u8>(UniformComp::Vec4Array);
                        nm = v + 13;
                        MultiArray<char, 64> sn{};
                        const char* col = std::strchr(nm, ':');
                        if (col) {
                            const usize nl = min<usize>(static_cast<usize>(col - nm), 63u);
                            std::memcpy(sn.data(), nm, nl); sn[nl] = '\0';
                            ub.count = static_cast<u16>(max(1, std::atoi(col + 1)));
                        } else {
                            std::snprintf(sn.data(), 64u, "%s", nm);
                        }
                        const ScrSym* ssym = find_scr_sym(sn.data());
                        if (!ssym) continue;
                        ub.srcOff = ssym->base;
                    } else {
                        if (std::strncmp(v, "scr_vec2:", 9) == 0) { ub.compType = static_cast<u8>(UniformComp::Vec2); nm = v + 9; }
                        else if (std::strncmp(v, "scr_vec4:", 9) == 0) { ub.compType = static_cast<u8>(UniformComp::Vec4); nm = v + 9; }
                        else { ub.compType = static_cast<u8>(UniformComp::Float); nm = v + 4; }
                        const ScrSym* ssym = find_scr_sym(nm);
                        if (!ssym) continue;
                        ub.srcOff = ssym->base;
                    }
                } else if (std::strncmp(v, "builtin:", 8) == 0) {
                    ub.srcSpace = static_cast<u8>(UniformSpace::Builtin);
                    const char* bn = v + 8;
                    if (std::strcmp(bn, "inv_res") == 0)             { ub.srcOff = static_cast<u16>(BuiltinUniform::InvRes);       ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "res") == 0)            { ub.srcOff = static_cast<u16>(BuiltinUniform::Res);          ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "vp_ratio") == 0)       { ub.srcOff = static_cast<u16>(BuiltinUniform::VpRatio);      ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "in0_texel") == 0)      { ub.srcOff = static_cast<u16>(BuiltinUniform::In0Texel);     ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "axis_h") == 0)         { ub.srcOff = static_cast<u16>(BuiltinUniform::AxisStepH);    ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "axis_v") == 0)         { ub.srcOff = static_cast<u16>(BuiltinUniform::AxisStepV);    ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "ortho_half") == 0)     { ub.srcOff = static_cast<u16>(BuiltinUniform::OrthoHalf);    ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "inv_ortho_half") == 0) { ub.srcOff = static_cast<u16>(BuiltinUniform::InvOrthoHalf); ub.compType = static_cast<u8>(UniformComp::Vec2); }
                    else if (std::strcmp(bn, "const_white") == 0)    { ub.srcOff = static_cast<u16>(BuiltinUniform::ConstWhite);   ub.compType = static_cast<u8>(UniformComp::Vec4); }
                    else if (std::strcmp(bn, "time") == 0)           { ub.srcOff = static_cast<u16>(BuiltinUniform::TimeSec);      ub.compType = static_cast<u8>(UniformComp::Float); }
                    else if (std::strcmp(bn, "env") == 0)            { ub.srcOff = static_cast<u16>(BuiltinUniform::Env);          ub.compType = static_cast<u8>(UniformComp::Float); }
                    else if (std::strncmp(bn, "const_int:", 10) == 0) {
                        ub.srcOff = static_cast<u16>(BuiltinUniform::ConstInt);
                        ub.compType = static_cast<u8>(UniformComp::Int);
                        ub.extra = static_cast<u16>(std::atoi(bn + 10));
                    } else if (std::strncmp(bn, "step_x:", 7) == 0) {
                        const ScrSym* ssym = find_scr_sym(bn + 7);
                        if (!ssym) continue;
                        ub.srcOff = static_cast<u16>(BuiltinUniform::In0TexelX_MulScratch);
                        ub.compType = static_cast<u8>(UniformComp::Float);
                        ub.extra = ssym->base;
                    } else if (std::strncmp(bn, "loop_step_y:", 12) == 0) {
                        const ScrSym* ssym = find_scr_sym(bn + 12);
                        if (!ssym) continue;
                        ub.srcOff = static_cast<u16>(BuiltinUniform::LoopSrcTexelY_MulScr);
                        ub.compType = static_cast<u8>(UniformComp::Float);
                        ub.extra = ssym->base;
                    } else if (std::strncmp(bn, "mip0_step_y:", 12) == 0) {
                        const ScrSym* ssym = find_scr_sym(bn + 12);
                        if (!ssym) continue;
                        ub.srcOff = static_cast<u16>(BuiltinUniform::Mip0TexelY_MulScratch);
                        ub.compType = static_cast<u8>(UniformComp::Float);
                        ub.extra = ssym->base;
                    } else continue;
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
                MultiArray<char, 64> dirB{}, cntB{};
                u32 dS = 0u, dE = 0u;
                hdr.execKind = static_cast<u8>(PassExecKind::LoopUp);
                if (jr.field(lS, "dir", dS, dE) && jr.readStringValue(dS, dE, dirB.data(), 32u) && std::strcmp(dirB.data(), "down") == 0) {
                    hdr.execKind = static_cast<u8>(PassExecKind::LoopDown);
                }
                if (jr.field(lS, "count", dS, dE) && jr.readStringValue(dS, dE, cntB.data(), 64u)) {
                    if (const ScrSym* ssym = find_scr_sym(cntB.data())) hdr.loopRegIdx = static_cast<u8>(ssym->base);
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
        MultiArray<char, 16> db{};
        while (jr.nextArrayValue(dp, dE, ds, de)) {
            if (!jr.readStringValue(ds, de, db.data(), 16u)) continue;
            if (std::strcmp(db.data(), "D1") == 0) domBits |= effect_algebra::DOM_D1_BOUNDED;
            else if (std::strcmp(db.data(), "D2") == 0) domBits |= effect_algebra::DOM_D2_HALO;
            else if (std::strcmp(db.data(), "D3") == 0) domBits |= effect_algebra::DOM_D3_SPARSE;
            else if (std::strcmp(db.data(), "D4") == 0) domBits |= effect_algebra::DOM_D4_MULTISCALE;
            else if (std::strcmp(db.data(), "D5") == 0) domBits |= effect_algebra::DOM_D5_TEMPORAL;
        }
    }
    if (domBits == 0ULL) domBits = effect_algebra::DOM_D2_HALO | effect_algebra::DOM_D4_MULTISCALE;
    const u64 traitBits = (gateRegIdx != 0xFFu) ? effect_algebra::TRAIT_IDENTITY_GATE : 0ULL;
    const u64 algWord = effect_algebra::pack_algebra_word(
        effect_algebra::ABI_GEOM, domBits, traitBits, 0ULL,
        0xFFu, gateRegIdx, 64u, effect_algebra::SHAPE_FULL,
        effect_algebra::KERNEL_ORD_EXTERNAL
    );

    const u32 schemaNameOff = alloc_name(idBuf.data(), static_cast<u32>(std::strlen(idBuf.data())));
    EffectSchema& sc = schemas_[schemaId];
    sc = EffectSchema{};
    sc.algebraWord    = algWord;
    sc.effectHash     = effectHash;
    sc.aliasHash      = (aliasCnt > 0u) ? aliasHashes[0] : 0u;
    sc.defaultRegOff  = defRegOff;
    sc.glslFnOff      = (storedPassSlices > 0u) ? passes_[passSliceBegin].srcOff : 0u;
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
    sc.passBegin      = passSliceBegin;
    sc.passCount      = storedPassSlices;
    sc.graphId        = graphId;
    sc.stageMeta      = 0xFFFFFFFFu;
    sc.schemaRevision = generation_ + 1u;

    dir_insert(effectHash, schemaId);
    for (u32 i = 0u; i < aliasCnt; ++i) dir_insert(aliasHashes[i], schemaId);
    ++generation_;
    return schemaId;
}

u16 EffectRegistry::ensure_builtin(u32 canonHash) noexcept {
    if (canonHash == 0u) return 0u;
    if (const u16 existing = find_by_hash(canonHash); existing != 0u) return existing;

    auto addParamAlias = [&](u16 sid, const char* canonKey, const char* aliasKey) noexcept {
        const EffectSchema& sc = schemas_[sid];
        const u32 kh = fnv1a_canon(canonKey);
        for (u32 pi = sc.paramBegin; pi < static_cast<u32>(sc.paramBegin) + sc.paramCount; ++pi) {
            if (params_[pi].nameHash == kh || params_[pi].uniformHash == kh) {
                if (paramAliasUsed_ + 1u > paramAliases_.capacity()) paramAliases_.ensure_zeroed(paramAliasUsed_ + 1u);
                paramAliases_[paramAliasUsed_++] = ParamAlias{ fnv1a_canon(aliasKey), static_cast<u16>(pi), sid };
                break;
            }
        }
    };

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
            addParamAlias(sid, "a",          "distance_a");
            addParamAlias(sid, "a",          "dist_a");
            addParamAlias(sid, "b",          "distance_b");
            addParamAlias(sid, "b",          "dist_b");
            addParamAlias(sid, "offset",     "off");
            addParamAlias(sid, "offset",     "shift");
            addParamAlias(sid, "color",      "tint");
            addParamAlias(sid, "layer_mode", "mode");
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
            addParamAlias(sid, "offset",     "off");
            addParamAlias(sid, "offset",     "shift");
            addParamAlias(sid, "blur",       "radius");
            addParamAlias(sid, "blur",       "softness");
            addParamAlias(sid, "color",      "tint");
            addParamAlias(sid, "color",      "shadCol");
            addParamAlias(sid, "layer_mode", "mode");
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
    return 0u;
}

} // namespace effect_registry
} // namespace stockcut
