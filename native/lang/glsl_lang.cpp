// ============================================================================
// native/lang/glsl_lang.cpp
// SHADER.GLSL FRONTEND: @effect REGISTRATION + @hook SINGLE-PASS FUSION
// ----------------------------------------------------------------------------
// Parses `shader.glsl` (and inline <shader> tags):
//   1. `// @effect <name>` + `// @param <type> <name> [= default] [range(a, b)]`
//      + `vec4 effect(vec2 uv, float t)` -> compiles directly into
//      EffectRegistry::register_glsl() usable via `<fx use="name" .../>`.
//   2. `// @hook <effect_id>:<stage>` (uv_warp | pre_sample | post_color |
//      mask_alpha) -> registers into EffectRegistry project hooks injected
//      straight into Fuse::synth_glsl() in 1 GPU pass (0 extra FBO!).
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include "../effect/registry.h"
#include <cstring>

namespace stockcut::lang {
namespace {

[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] inline char to_low(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

[[nodiscard]] inline StringSpan trim_ws(StringSpan s) noexcept {
    u32 a = 0u;
    while (a < s.length && is_ws(s.data[a])) ++a;
    u32 b = s.length;
    while (b > a && is_ws(s.data[b - 1u])) --b;
    return StringSpan{s.data + a, b - a};
}

template <usize N>
[[nodiscard]] inline bool starts_ieq(StringSpan s, const char (&lit)[N]) noexcept {
    if (s.length < static_cast<u32>(N - 1u)) return false;
    for (u32 i = 0u; i < N - 1u; ++i) {
        if (to_low(s.data[i]) != lit[i]) return false;
    }
    return true;
}

template <usize N>
[[nodiscard]] inline bool ieq(StringSpan s, const char (&lit)[N]) noexcept {
    if (s.length != static_cast<u32>(N - 1u)) return false;
    for (u32 i = 0u; i < N - 1u; ++i) {
        if (to_low(s.data[i]) != lit[i]) return false;
    }
    return true;
}

template <usize Cap>
inline void append_str(MultiArray<char[], Cap>& dst, u32& used, const char* s, u32 len) noexcept {
    if (len == 0u) return;
    if (used + len + 1u > dst.capacity()) dst.ensure_capacity(used + len + 1024u);
    std::memcpy(dst.data() + used, s, len);
    used += len;
    dst[used] = '\0';
}

template <usize Cap, usize N>
inline void append_lit(MultiArray<char[], Cap>& dst, u32& used, const char (&lit)[N]) noexcept {
    append_str(dst, used, lit, static_cast<u32>(N - 1u));
}

[[nodiscard]] inline bool contains_ident(StringSpan body, const char* ident, u32 idLen) noexcept {
    if (idLen == 0u || body.length < idLen) return false;
    for (u32 i = 0u; i + idLen <= body.length; ++i) {
        if (std::memcmp(body.data + i, ident, idLen) == 0) {
            const bool leftOk = (i == 0u) || !(
                (body.data[i - 1u] >= 'a' && body.data[i - 1u] <= 'z') ||
                (body.data[i - 1u] >= 'A' && body.data[i - 1u] <= 'Z') ||
                (body.data[i - 1u] >= '0' && body.data[i - 1u] <= '9') ||
                body.data[i - 1u] == '_');
            const bool rightOk = (i + idLen == body.length) || !(
                (body.data[i + idLen] >= 'a' && body.data[i + idLen] <= 'z') ||
                (body.data[i + idLen] >= 'A' && body.data[i + idLen] <= 'Z') ||
                (body.data[i + idLen] >= '0' && body.data[i + idLen] <= '9') ||
                body.data[i + idLen] == '_');
            if (leftOk && rightOk) return true;
        }
    }
    return false;
}

// Lower one `// @effect <name>` block into EffectRegistry-compatible GLSL ES 3.00
inline bool emit_and_register_effect(StringSpan name, StringSpan body, bool registerInEngine) noexcept {
    if (name.empty() || body.empty()) return false;
    MultiArray<char[], 4096> out{};
    u32 outLen = 0u;

    MultiArray<char[], 1024> uniformsBuf{};
    u32 uniformsLen = 0u;

    // 1. Scan lines for `// @param <type> <name> [= <default>] [range(a, b)]` or `//@param ...`
    u32 p = 0u;
    const char* const s = body.data;
    const u32 n = body.length;
    while (p < n) {
        const u32 ls = p;
        while (p < n && s[p] != '\n') ++p;
        const u32 le = p;
        if (p < n && s[p] == '\n') ++p;
        const StringSpan line = trim_ws(StringSpan{s + ls, le - ls});
        if (starts_ieq(line, "//@fx") || starts_ieq(line, "// @fx")) {
            append_lit(out, outLen, "//@fx");
            const u32 off = starts_ieq(line, "//@fx") ? 5u : 6u;
            append_str(out, outLen, line.data + off, line.length - off);
            append_lit(out, outLen, "\n");
            continue;
        }
        bool isParam = false;
        u32 q = 0u;
        if (starts_ieq(line, "//@param ")) { isParam = true; q = 9u; }
        else if (starts_ieq(line, "// @param ")) { isParam = true; q = 10u; }
        if (!isParam) continue;

        auto next_tok = [&](StringSpan& tok) noexcept -> bool {
            while (q < line.length && is_ws(line.data[q])) ++q;
            if (q >= line.length) return false;
            const u32 ts = q;
            while (q < line.length && !is_ws(line.data[q]) && line.data[q] != '=') ++q;
            tok = StringSpan{line.data + ts, q - ts};
            return !tok.empty();
        };

        StringSpan t1{}, t2{};
        if (!next_tok(t1) || !next_tok(t2)) continue;
        // Support BOTH `// @param float strength = 1.0` AND `//@param strength float default=1.0`
        const bool t1IsType = ieq(t1, "float") || ieq(t1, "int") || ieq(t1, "bool") ||
                              ieq(t1, "vec2") || ieq(t1, "vec3") || ieq(t1, "vec4") || ieq(t1, "color");
        const StringSpan pType = t1IsType ? t1 : t2;
        const StringSpan pName = t1IsType ? t2 : t1;
        const StringSpan glslType = ieq(pType, "color") ? StringSpan{"vec4", 4u} : pType;

        StringSpan defVal{};
        while (q < line.length && is_ws(line.data[q])) ++q;
        if (q < line.length && line.data[q] == '=') {
            ++q;
            while (q < line.length && is_ws(line.data[q])) ++q;
            const u32 ds = q;
            u32 pd = 0u;
            while (q < line.length) {
                if (line.data[q] == '(') ++pd;
                else if (line.data[q] == ')' && pd > 0u) --pd;
                else if (pd == 0u && is_ws(line.data[q])) break;
                ++q;
            }
            defVal = StringSpan{line.data + ds, q - ds};
        } else if (starts_ieq(StringSpan{line.data + q, line.length - q}, "default=")) {
            q += 8u;
            const u32 ds = q;
            while (q < line.length && !is_ws(line.data[q])) ++q;
            defVal = StringSpan{line.data + ds, q - ds};
        }

        append_lit(out, outLen, "//@param ");
        append_str(out, outLen, pName.data, pName.length);
        append_lit(out, outLen, " ");
        append_str(out, outLen, glslType.data, glslType.length);
        if (!defVal.empty()) {
            append_lit(out, outLen, " default=");
            append_str(out, outLen, defVal.data, defVal.length);
        }
        append_lit(out, outLen, "\n");

        // Emit uniform declaration if user didn't declare it manually
        if (!contains_ident(body, "uniform", 7u)) {
            append_lit(uniformsBuf, uniformsLen, "uniform ");
            append_str(uniformsBuf, uniformsLen, glslType.data, glslType.length);
            append_lit(uniformsBuf, uniformsLen, " ");
            append_str(uniformsBuf, uniformsLen, pName.data, pName.length);
            append_lit(uniformsBuf, uniformsLen, ";\n");
        }
    }

    const bool hasMain = contains_ident(body, "main", 4u);
    const bool hasEffectMainFn = contains_ident(body, "effect_main", 11u);
    const bool hasEffectFn = contains_ident(body, "effect", 6u);
    const bool hasFragGuard = contains_ident(body, "FRAGMENT", 8u);

    if (!hasFragGuard) append_lit(out, outLen, "#ifdef FRAGMENT\n");
    append_lit(out, outLen, "#define sampleSrc(u) texture(_SourceTex, (u))\n");
    append_lit(out, outLen, "#define u_time _cur_time\n");
    append_lit(out, outLen, "#define u_resolution _resolution\n");
    if (uniformsLen > 0u) append_str(out, outLen, uniformsBuf.data(), uniformsLen);
    append_str(out, outLen, body.data, body.length);
    append_lit(out, outLen, "\n");
    if (!hasMain && hasEffectMainFn) {
        append_lit(out, outLen, "void main() {\n    gl_FragColor = effect_main(sampleSrc(v_texCoord), v_texCoord, _cur_time);\n}\n");
    } else if (!hasMain && hasEffectFn) {
        append_lit(out, outLen, "void main() {\n    gl_FragColor = effect(v_texCoord, _cur_time);\n}\n");
    }
    if (!hasFragGuard) append_lit(out, outLen, "#endif\n");

    if (!registerInEngine) return true;
    const u16 sid = effect_registry::EffectRegistry::instance().register_glsl(
        name, 0u, out.data(), outLen
    );
    return sid != 0u;
}

[[nodiscard]] inline u32 parse_hook_stage(StringSpan stageName) noexcept {
    if (ieq(stageName, "uv_warp") || ieq(stageName, "uv")) return 0u;
    if (ieq(stageName, "pre_sample") || ieq(stageName, "pre") || ieq(stageName, "sample")) return 1u;
    if (ieq(stageName, "post_color") || ieq(stageName, "post") || ieq(stageName, "color")) return 2u;
    if (ieq(stageName, "mask_alpha") || ieq(stageName, "alpha") || ieq(stageName, "mask")) return 3u;
    return INVALID_U32;
}

} // namespace

bool compile_glsl_tab(LangCtx& ctx, StringSpan src, u32 tabId, bool registerInEngine) noexcept {
    if (src.empty()) return true;
    // Skip UTF-8 BOM
    if (src.length >= 3u && static_cast<u8>(src.data[0]) == 0xEFu &&
        static_cast<u8>(src.data[1]) == 0xBBu && static_cast<u8>(src.data[2]) == 0xBFu) {
        src = StringSpan{src.data + 3u, src.length - 3u};
    }

    // Track active section: 0=none, 1=@effect, 2=@hook
    u32 curKind = 0u;
    StringSpan curName{};
    u32 curStage = 0u;
    u32 secStart = 0u;

    auto flush_section = [&](u32 secEnd) noexcept {
        if (curKind == 0u || secEnd <= secStart) return;
        const StringSpan body = trim_ws(StringSpan{src.data + secStart, secEnd - secStart});
        if (body.empty()) return;
        if (curKind == 1u) {
            (void)emit_and_register_effect(curName, body, registerInEngine);
        } else if (curKind == 2u && registerInEngine) {
            (void)effect_registry::EffectRegistry::instance().register_project_hook(curName, curStage, body);
        }
    };

    const char* const s = src.data;
    const u32 n = src.length;
    u32 p = 0u;
    u32 lineNo = 1u;
    u32 braceDepth = 0u;
    bool inBlockComment = false;

    while (p < n) {
        const u32 ls = p;
        while (p < n && s[p] != '\n') ++p;
        const u32 le = p;
        if (p < n && s[p] == '\n') ++p;

        const StringSpan line = trim_ws(StringSpan{s + ls, le - ls});
        if (!inBlockComment && (starts_ieq(line, "// @effect ") || starts_ieq(line, "//@effect "))) {
            flush_section(ls);
            const u32 off = starts_ieq(line, "//@effect ") ? 10u : 11u;
            StringSpan rest = trim_ws(StringSpan{line.data + off, line.length - off});
            u32 nmLen = 0u;
            while (nmLen < rest.length && !is_ws(rest.data[nmLen])) ++nmLen;
            curKind = 1u;
            curName = StringSpan{rest.data, nmLen};
            secStart = p;
            ++lineNo;
            continue;
        }
        if (!inBlockComment && (starts_ieq(line, "// @hook ") || starts_ieq(line, "//@hook "))) {
            flush_section(ls);
            const u32 off = starts_ieq(line, "//@hook ") ? 8u : 9u;
            StringSpan rest = trim_ws(StringSpan{line.data + off, line.length - off});
            u32 colon = INVALID_U32;
            for (u32 i = 0u; i < rest.length; ++i) {
                if (rest.data[i] == ':') { colon = i; break; }
            }
            if (colon != INVALID_U32) {
                const StringSpan fxName = trim_ws(StringSpan{rest.data, colon});
                const StringSpan stageSp = trim_ws(StringSpan{rest.data + colon + 1u, rest.length - colon - 1u});
                const u32 st = parse_hook_stage(stageSp);
                if (st != INVALID_U32) {
                    curKind = 2u;
                    curName = fxName;
                    curStage = st;
                    secStart = p;
                } else {
                    ctx.set_error(LANG_ERR_SHADER, tabId, lineNo, 1u, StringSpan{"Unknown @hook stage", 19u});
                }
            }
            ++lineNo;
            continue;
        }

        // Track balanced braces for basic GLSL syntax validation
        for (u32 i = ls; i < le; ++i) {
            if (inBlockComment) {
                if (i + 1u < le && s[i] == '*' && s[i + 1u] == '/') { inBlockComment = false; ++i; }
                continue;
            }
            if (i + 1u < le && s[i] == '/' && s[i + 1u] == '/') break;
            if (i + 1u < le && s[i] == '/' && s[i + 1u] == '*') { inBlockComment = true; ++i; continue; }
            if (s[i] == '{') ++braceDepth;
            else if (s[i] == '}') {
                if (braceDepth == 0u) {
                    ctx.set_error(LANG_ERR_SHADER, tabId, lineNo, (i - ls) + 1u, StringSpan{"Unmatched '}' in GLSL", 21u});
                    return false;
                }
                --braceDepth;
            }
        }
        ++lineNo;
    }

    flush_section(n);
    if (braceDepth != 0u) {
        ctx.set_error(LANG_ERR_SHADER, tabId, lineNo, 1u, StringSpan{"Unclosed '{' in GLSL", 20u});
        return false;
    }
    return true;
}

} // namespace stockcut::lang
