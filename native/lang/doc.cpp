// ============================================================================
// native/lang/doc.cpp
// BINARY DOCARENA + .STK ZIP UNPACKER + CSS CASCADE + DOM-TO-DOC LOWERER
// ----------------------------------------------------------------------------
// Single-Pipeline Project Compiler Frontend (ZERO JSON Project Parsing!):
//   - Accepts `.stk` ZIP archives (PK\x03\x04 via core/zip.h) or HTML/CSS/JS/GLSL.
//   - Immediately REJECTS raw JSON ('{' / '[') project payloads.
//   - Executes HTML5 -> CSS3 -> GLSL (@effect/@hook) -> ES2023 JS (inline &
//     main.js) -> CSS Cascade (--var, specificity, !important, @keyframes, @at)
//     -> Flat Binary DocArena (zero JSON serialization!).
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include "../core/zip.h"
#include "../core/ctrl.h"
#include "../effect/registry.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace stockcut::lang {
namespace {

[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f';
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
[[nodiscard]] inline bool ieq(StringSpan s, const char (&lit)[N]) noexcept {
    if (s.length != static_cast<u32>(N - 1u)) return false;
    for (u32 i = 0u; i < N - 1u; ++i) {
        if (to_low(s.data[i]) != lit[i]) return false;
    }
    return true;
}
template <usize N>
[[nodiscard]] inline bool eq(StringSpan s, const char (&lit)[N]) noexcept {
    return s.length == static_cast<u32>(N - 1u) && std::memcmp(s.data, lit, N - 1u) == 0;
}

inline bool parse_number_strict(StringSpan raw, double& outVal) noexcept {
    const StringSpan s = trim_ws(raw);
    if (s.empty() || s.length >= 63u) return false;
    MultiArray<char, 64> buf{};
    std::memcpy(buf.data(), s.data, s.length);
    buf[s.length] = '\0';
    char* ep = nullptr;
    const double v = std::strtod(buf.data(), &ep);
    if (!ep || ep == buf.data() || *ep != '\0' || !std::isfinite(v)) return false;
    outVal = v;
    return true;
}

inline bool parse_percent_strict(StringSpan raw, double& outPct) noexcept {
    const StringSpan s = trim_ws(raw);
    if (s.length < 2u || s.data[s.length - 1u] != '%') return false;
    const StringSpan num = trim_ws(StringSpan{s.data, s.length - 1u});
    if (num.empty() || num.data[0] == '+') return false;
    const char c0 = num.data[0];
    if (!((c0 >= '0' && c0 <= '9') || c0 == '.' || c0 == '-')) return false;
    if (num.length >= 2u && c0 == '0' && (num.data[1] == 'x' || num.data[1] == 'X')) return false;
    return parse_number_strict(num, outPct);
}

// Persistent static frontend context & .stk asset pool (Cold Path only, 0 extra structs)
LangCtx& shared_lang_ctx() noexcept {
    static LangCtx ctx{};
    return ctx;
}
LangDiag& last_diag_ref() noexcept {
    static LangDiag d{{LANG_OK, 0u, 1u, 1u}};
    return d;
}
MultiArray<char, 256>& last_diag_msg_ref() noexcept {
    static MultiArray<char, 256> m{};
    return m;
}
MultiArray<StkAssetSlice[], 64>& stk_assets() noexcept {
    static MultiArray<StkAssetSlice[], 64> a{};
    return a;
}
u32& stk_asset_used() noexcept {
    static u32 u = 0u;
    return u;
}
MultiArray<char[], 4096>& stk_path_pool() noexcept {
    static MultiArray<char[], 4096> p{};
    return p;
}
u32& stk_path_used() noexcept {
    static u32 u = 0u;
    return u;
}
MultiArray<u8[], 65536>& stk_data_pool() noexcept {
    static MultiArray<u8[], 65536> d{};
    return d;
}
u32& stk_data_used() noexcept {
    static u32 u = 0u;
    return u;
}

inline void clear_stk_assets() noexcept {
    stk_asset_used() = 0u;
    stk_path_used() = 0u;
    stk_data_used() = 0u;
}

inline void store_stk_asset(StringSpan path, const u8* bytes, u32 len) noexcept {
    auto& paths = stk_path_pool();
    auto& data  = stk_data_pool();
    auto& list  = stk_assets();
    u32& pUsed  = stk_path_used();
    u32& dUsed  = stk_data_used();
    u32& cnt    = stk_asset_used();

    if (pUsed + path.length + 1u > paths.capacity()) paths.ensure_capacity(pUsed + path.length + 2048u);
    if (dUsed + len + 1u > data.capacity()) data.ensure_capacity(dUsed + len + 32768u);
    if (cnt >= list.capacity()) list.ensure_zeroed(cnt + 32u);

    const u32 pOff = pUsed;
    std::memcpy(paths.data() + pOff, path.data, path.length);
    paths[pOff + path.length] = '\0';
    pUsed += path.length + 1u;

    const u32 dOff = dUsed;
    if (bytes && len > 0u) std::memcpy(data.data() + dOff, bytes, len);
    dUsed += len;

    list[cnt++] = StkAssetSlice{{pOff, path.length, dOff, len}};
}

// ── Unpack .stk ZIP OR raw HTML into 6 text slices ───────────────────────────
// outTabs: [0]=config.html, [1]=timeline.html, [2]=style.css, [3]=main.js, [4]=shader.glsl, [5]=lyrics.txt
bool unpack_project_input(
    const char* source,
    u32 length,
    MultiArray<StringSpan, 6>& outTabs,
    MultiArray<char[], 16384>& inflateScratch,
    u32& inflateUsed,
    LangDiag& outDiag,
    char* outMsg,
    u32 msgCap
) noexcept {
    outTabs = MultiArray<StringSpan, 6>{};
    inflateUsed = 0u;
    clear_stk_assets();

    auto fail = [&](u32 code, u32 tab, StringSpan msg) noexcept -> bool {
        outDiag = LangDiag{{code, tab, 1u, 1u}};
        if (outMsg && msgCap > 1u) {
            const u32 m = (msg.length < msgCap - 1u) ? msg.length : (msgCap - 1u);
            if (m > 0u) std::memcpy(outMsg, msg.data, m);
            outMsg[m] = '\0';
        }
        return false;
    };

    if (!source || length == 0u) {
        return fail(LANG_ERR_EMPTY, TAB_TIMELINE, StringSpan{"Empty project source", 20u});
    }

    // 1. Check for `.stk` ZIP magic (`PK\x03\x04`)
    if (length >= 22u &&
        static_cast<u8>(source[0]) == 0x50u && static_cast<u8>(source[1]) == 0x4Bu &&
        static_cast<u8>(source[2]) == 0x03u && static_cast<u8>(source[3]) == 0x04u) {
        zip::ZipView zv{};
        if (!zv.open(Span<const u8>(reinterpret_cast<const u8*>(source), length))) {
            return fail(LANG_ERR_STK_INVALID, TAB_STK, StringSpan{"Invalid .stk ZIP archive", 24u});
        }
        zv.for_each([&](const zip::ZipEntry& ent) noexcept -> bool {
            const StringSpan nm{ent.namePtr, ent.nameLen};
            if (nm.empty() || nm.data[nm.length - 1u] == '/') return true;

            // Match trailing filename (allowing optional root folder inside zip)
            u32 baseStart = 0u;
            for (u32 k = 0u; k < nm.length; ++k) {
                if (nm.data[k] == '/' || nm.data[k] == '\\') baseStart = k + 1u;
            }
            const StringSpan base{nm.data + baseStart, nm.length - baseStart};
            u32 targetTab = INVALID_U32;
            if (ieq(base, "config.html"))        targetTab = 0u;
            else if (ieq(base, "timeline.html")) targetTab = 1u;
            else if (ieq(base, "style.css"))     targetTab = 2u;
            else if (ieq(base, "main.js"))       targetTab = 3u;
            else if (ieq(base, "shader.glsl"))   targetTab = 4u;
            else if (ieq(base, "lyrics.txt"))    targetTab = 5u;

            if (targetTab != INVALID_U32) {
                if (ent.method == 0u) {
                    const Span<const u8> v = zv.raw_stored_view(ent);
                    if (v.data() != nullptr) {
                        outTabs[targetTab] = StringSpan{reinterpret_cast<const char*>(v.data()), static_cast<u32>(v.size())};
                    }
                } else if (ent.method == 8u) {
                    const u32 need = ent.uncompSize + 1u;
                    if (inflateUsed + need > inflateScratch.capacity()) {
                        inflateScratch.ensure_capacity(inflateUsed + need + 8192u);
                    }
                    usize written = 0u;
                    if (zv.extract(ent, reinterpret_cast<u8*>(inflateScratch.data() + inflateUsed), ent.uncompSize, written)) {
                        const u32 off = inflateUsed;
                        inflateScratch[off + written] = '\0';
                        inflateUsed += static_cast<u32>(written) + 1u;
                        outTabs[targetTab] = StringSpan{inflateScratch.data() + off, static_cast<u32>(written)};
                    }
                }
            } else {
                // Embedded binary/media asset (e.g. assets/HotelRoom.png, assets/audio.mp3)
                if (ent.method == 0u) {
                    const Span<const u8> v = zv.raw_stored_view(ent);
                    if (!v.empty()) {
                        store_stk_asset(nm, v.data(), static_cast<u32>(v.size()));
                    }
                } else if (ent.method == 8u && ent.uncompSize > 0u && ent.uncompSize <= 8u * 1024u * 1024u) {
                    AlignedPtr<u8[]> tmp = make_unique_aligned_uninit<u8[]>(ent.uncompSize);
                    usize written = 0u;
                    if (zv.extract(ent, tmp.get(), ent.uncompSize, written)) {
                        store_stk_asset(nm, tmp.get(), static_cast<u32>(written));
                    }
                }
            }
            return true;
        });
        return true;
    }

    // 2. Skip UTF-8 BOM & ASCII whitespace -> STRICTLY REJECT RAW JSON!
    u32 start = 0u;
    if (length >= 3u && static_cast<u8>(source[0]) == 0xEFu &&
        static_cast<u8>(source[1]) == 0xBBu && static_cast<u8>(source[2]) == 0xBFu) {
        start = 3u;
    }
    while (start < length && is_ws(source[start])) ++start;
    if (start >= length) {
        return fail(LANG_ERR_EMPTY, TAB_TIMELINE, StringSpan{"Empty project source", 20u});
    }
    if (source[start] == '{' || source[start] == '[') {
        return fail(LANG_ERR_JSON_REMOVED, TAB_TIMELINE,
                    StringSpan{"JSON project format removed; use HTML/CSS/JS/GLSL or .stk", 57u});
    }

    // 3. Single HTML document mode (supports <config>, <timeline>, <style>, <script>, <shader>)
    outTabs[1] = StringSpan{source + start, length - start};
    return true;
}

// ── CSS Custom Property (--var) Resolution & Cascade Helpers ─────────────────
// Collect all --var definitions from :root CSS rules + ancestor chain of `domNode`
bool resolve_css_var_name(const LangCtx& ctx, u32 domNode, StringSpan varName, StringSpan& outVal) noexcept {
    // 1. Walk up DOM ancestors checking inline style --var first
    u32 cur = domNode;
    u32 guard = 0u;
    while (cur != INVALID_U32 && cur < ctx.domNodeUsed && guard++ < 64u) {
        if (ctx.dom_get_attr(cur, varName, outVal, true)) return true;
        StringSpan stAttr{};
        if (ctx.dom_get_attr(cur, StringSpan{"style", 5u}, stAttr, false)) {
            // Quick scan inline style for `--var:`
            u32 p = 0u;
            while (p + varName.length + 1u < stAttr.length) {
                if (std::memcmp(stAttr.data + p, varName.data, varName.length) == 0) {
                    u32 q = p + varName.length;
                    while (q < stAttr.length && is_ws(stAttr.data[q])) ++q;
                    if (q < stAttr.length && stAttr.data[q] == ':') {
                        ++q;
                        const u32 vs = q;
                        while (q < stAttr.length && stAttr.data[q] != ';') ++q;
                        outVal = trim_ws(StringSpan{stAttr.data + vs, q - vs});
                        return !outVal.empty();
                    }
                }
                ++p;
            }
        }
        cur = ctx.domNodes[cur][3];
    }
    // 2. Check global CSS rules matching :root (or matching ancestors, last wins)
    bool found = false;
    for (u32 r = 0u; r < ctx.cssRuleUsed; ++r) {
        if (ctx.cssRules[r][5] != INVALID_U32) continue;
        const StringSpan sel = ctx.str(ctx.cssRules[r][0], ctx.cssRules[r][1]);
        const bool isRoot = ieq(sel, ":root") || eq(sel, "*");
        bool match = isRoot;
        if (!match && domNode < ctx.domNodeUsed) {
            u32 sa = 0u, sb = 0u, sc = 0u;
            match = css_selector_matches(ctx, domNode, sel, sa, sb, sc);
        }
        if (!match) continue;
        for (u32 d = ctx.cssRules[r][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            if ((ctx.cssDecls[d][4] & 2u) == 0u) continue;
            const StringSpan pn = ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]);
            if (pn.length == varName.length && std::memcmp(pn.data, varName.data, varName.length) == 0) {
                outVal = ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]);
                found = true;
            }
        }
    }
    return found;
}

StringSpan expand_css_vars(
    const LangCtx& ctx, u32 domNode, StringSpan val, MultiArray<char[], 256>& scratch, u32 depth = 0u
) noexcept {
    if (depth > 8u || val.length < 6u) return val;
    bool hasVar = false;
    for (u32 i = 0u; i + 4u <= val.length; ++i) {
        if (to_low(val.data[i]) == 'v' && to_low(val.data[i + 1u]) == 'a' &&
            to_low(val.data[i + 2u]) == 'r' && val.data[i + 3u] == '(') {
            hasVar = true; break;
        }
    }
    if (!hasVar) return val;

    if (val.length + 64u > scratch.capacity()) scratch.ensure_capacity(val.length + 128u);
    u32 w = 0u;
    u32 p = 0u;
    while (p < val.length) {
        if (p + 4u <= val.length && to_low(val.data[p]) == 'v' && to_low(val.data[p + 1u]) == 'a' &&
            to_low(val.data[p + 2u]) == 'r' && val.data[p + 3u] == '(') {
            u32 q = p + 4u;
            u32 pd = 1u;
            u32 commaPos = INVALID_U32;
            while (q < val.length && pd > 0u) {
                if (val.data[q] == '(') ++pd;
                else if (val.data[q] == ')') { --pd; if (pd == 0u) break; }
                else if (pd == 1u && val.data[q] == ',' && commaPos == INVALID_U32) commaPos = q;
                ++q;
            }
            const u32 argEnd = q;
            const StringSpan vName = trim_ws(StringSpan{val.data + p + 4u, (commaPos != INVALID_U32 ? commaPos : argEnd) - (p + 4u)});
            const StringSpan fallback = (commaPos != INVALID_U32) ? trim_ws(StringSpan{val.data + commaPos + 1u, argEnd - (commaPos + 1u)}) : StringSpan{};
            StringSpan resolved{};
            if (!resolve_css_var_name(ctx, domNode, vName, resolved)) resolved = fallback;
            MultiArray<char[], 256> subScratch{};
            resolved = expand_css_vars(ctx, domNode, resolved, subScratch, depth + 1u);
            if (resolved.length > 0u) {
                if (w + resolved.length + 4u > scratch.capacity()) scratch.ensure_capacity(w + resolved.length + 64u);
                std::memcpy(scratch.data() + w, resolved.data, resolved.length);
                w += resolved.length;
            }
            p = (argEnd < val.length && val.data[argEnd] == ')') ? (argEnd + 1u) : argEnd;
            continue;
        }
        if (w + 4u > scratch.capacity()) scratch.ensure_capacity(w + 64u);
        scratch[w++] = val.data[p++];
    }
    return StringSpan{scratch.data(), w};
}

// Convert a DOM/CSS value string into the best binary DocArena scalar (Number / Bool / String)
// Map strict canonical kebab-case HTML/CSS attribute names (plus W3C SVG viewBox) -> internal engine keys.
// Zero non-standard duplicate syntax aliases!
[[nodiscard]] inline StringSpan canon_engine_key(StringSpan raw) noexcept {
    if (ieq(raw, "viewbox"))         return StringSpan{"viewBox", 7u};
    if (ieq(raw, "start-offset"))    return StringSpan{"startOffset", 11u};
    if (ieq(raw, "text-path"))       return StringSpan{"textPath", 8u};
    if (ieq(raw, "text-anchor"))     return StringSpan{"textAnchor", 10u};
    if (ieq(raw, "baseline-offset")) return StringSpan{"baselineOffset", 14u};
    if (ieq(raw, "transition-out"))  return StringSpan{"transitionOut", 13u};
    if (ieq(raw, "transition-in"))   return StringSpan{"transitionIn", 12u};
    if (ieq(raw, "trim-start"))      return StringSpan{"trimStart", 9u};
    if (ieq(raw, "trim-end"))        return StringSpan{"trimEnd", 7u};
    if (ieq(raw, "flow-before"))     return StringSpan{"flowBefore", 10u};
    if (ieq(raw, "flow-weight"))     return StringSpan{"flowWeight", 10u};
    if (ieq(raw, "unit-duration"))   return StringSpan{"unitDuration", 12u};
    if (ieq(raw, "duration-ms"))     return StringSpan{"durationMs", 10u};
    if (ieq(raw, "bloom-factor"))    return StringSpan{"bloomFactor", 11u};
    if (ieq(raw, "on-eval"))         return StringSpan{"onEval", 6u};
    if (ieq(raw, "on-eval-unit"))    return StringSpan{"onEvalUnit", 10u};
    if (ieq(raw, "on-emit"))         return StringSpan{"onEmit", 6u};
    if (ieq(raw, "on-add"))          return StringSpan{"onAdd", 5u};
    if (ieq(raw, "on-init"))         return StringSpan{"onInit", 6u};
    if (ieq(raw, "on-sample"))       return StringSpan{"onSample", 8u};
    if (ieq(raw, "on-render"))       return StringSpan{"onRender", 8u};
    if (ieq(raw, "on-geom"))         return StringSpan{"onGeom", 6u};
    if (ieq(raw, "on-unit"))         return StringSpan{"onUnit", 6u};
    return raw;
}

u32 make_doc_scalar(DocArena& doc, StringSpan propName, StringSpan rawVal, bool isImportant) noexcept {
    const StringSpan v = trim_ws(rawVal);
    if (isImportant) {
        MultiArray<char[], 128> tmp{};
        const u32 nlen = v.length + 11u;
        if (nlen + 2u > tmp.capacity()) tmp.ensure_capacity(nlen + 32u);
        if (v.length > 0u) std::memcpy(tmp.data(), v.data, v.length);
        std::memcpy(tmp.data() + v.length, " !important", 11u);
        return doc.make_string(StringSpan{tmp.data(), nlen}, DF_IMPORTANT);
    }
    // Preserve exact string for content/text/src/id/class/font-family/d/path/textPath/viewBox/effect/color/logic!
    if (ieq(propName, "content") || ieq(propName, "text") || ieq(propName, "src") ||
        ieq(propName, "id") || ieq(propName, "class") || ieq(propName, "font-family") ||
        ieq(propName, "d") || ieq(propName, "path") || ieq(propName, "textPath") ||
        ieq(propName, "viewBox") || ieq(propName, "effect") ||
        ieq(propName, "logic") || ieq(propName, "when") || ieq(propName, "onEval") ||
        ieq(propName, "onEvalUnit") || ieq(propName, "onGeom") || ieq(propName, "onEmit") ||
        ieq(propName, "onSample") || ieq(propName, "onRender") || ieq(propName, "onUnit") ||
        ieq(propName, "type")) {
        return doc.make_string(v);
    }
    if (eq(v, "true"))  return doc.make_bool(true);
    if (eq(v, "false")) return doc.make_bool(false);
    // Parse time units (`500ms`, `2.5s`) for start/end/duration/at
    if (ieq(propName, "start") || ieq(propName, "end") || ieq(propName, "duration") ||
        ieq(propName, "durationMs") || ieq(propName, "at") || ieq(propName, "fade")) {
        double pctTmp = 0.0;
        if (parse_percent_strict(v, pctTmp)) {
            return doc.make_string(v, DF_PERCENT);
        }
        if (v.length >= 3u && to_low(v.data[v.length - 2u]) == 'm' && to_low(v.data[v.length - 1u]) == 's') {
            double ms = 0.0;
            if (parse_number_strict(StringSpan{v.data, v.length - 2u}, ms)) return doc.make_number(ms);
        } else if (v.length >= 2u && to_low(v.data[v.length - 1u]) == 's' && v.data[v.length - 2u] != 'm') {
            double sec = 0.0;
            if (parse_number_strict(StringSpan{v.data, v.length - 1u}, sec)) return doc.make_number(sec * 1000.0);
        }
    }
    // Parse bracketed array `[12, 0]` (numeric vec2/3/4) or `[onEval, onGeom]` (string list for detach)
    if (v.length >= 3u && v.data[0] == '[' && v.data[v.length - 1u] == ']') {
        const u32 arr = doc.make_array();
        u32 cnt = 0u;
        u32 p = 1u;
        const u32 end = v.length - 1u;
        while (p < end && cnt < 16u) {
            while (p < end && (is_ws(v.data[p]) || v.data[p] == ',')) ++p;
            if (p >= end) break;
            const u32 ts = p;
            while (p < end && !is_ws(v.data[p]) && v.data[p] != ',') ++p;
            StringSpan tok{v.data + ts, p - ts};
            if (tok.length >= 2u && ((tok.data[0] == '"' && tok.data[tok.length - 1u] == '"') ||
                                     (tok.data[0] == '\'' && tok.data[tok.length - 1u] == '\''))) {
                tok = StringSpan{tok.data + 1u, tok.length - 2u};
            }
            double numV = 0.0;
            if (parse_number_strict(tok, numV)) doc.push_elem(arr, doc.make_number(numV));
            else doc.push_elem(arr, doc.make_string(tok));
            ++cnt;
        }
        if (cnt > 0u) return arr;
    }
    double num = 0.0;
    if (parse_number_strict(v, num)) {
        return doc.make_number(num, v);
    }
    // Strip outer quotes only when the entire value is a single quoted literal (not multi-quoted lists like grid-template-areas)
    if (v.length >= 2u && ((v.data[0] == '"' && v.data[v.length - 1u] == '"') ||
                           (v.data[0] == '\'' && v.data[v.length - 1u] == '\''))) {
        const char q = v.data[0];
        bool singleQuoted = true;
        for (u32 qi = 1u; qi + 1u < v.length; ++qi) {
            if (v.data[qi] == '\\' && qi + 2u < v.length) { ++qi; continue; }
            if (v.data[qi] == q) { singleQuoted = false; break; }
        }
        if (singleQuoted) {
            return doc.make_string(StringSpan{v.data + 1u, v.length - 2u});
        }
    }
    u8 flags = 0u;
    double pctTail = 0.0;
    if (parse_percent_strict(v, pctTail)) flags |= DF_PERCENT;
    return doc.make_string(v, flags);
}

// Helper: emit CSS @keyframes + JS el.animate() points into `targetKey` ("tracks" or "spanTracks")
void emit_tracks_for_dom(
    const LangCtx& ctx, DocArena& doc, u32 domId, u32 itemObjId, StringSpan animPropVal,
    StringSpan targetKey = StringSpan{"tracks", 6u}, bool includeJsPts = true
) noexcept {
    // 1. Check CSS `animation: <name> ...` / `animation-name: <name>`
    u32 tracksObj = INVALID_U32;
    auto ensure_tracks = [&]() noexcept -> u32 {
        if (tracksObj == INVALID_U32) {
            if (!doc.field_span(itemObjId, targetKey, tracksObj)) {
                tracksObj = doc.make_object();
                doc.set_field(itemObjId, targetKey, tracksObj);
            }
        }
        return tracksObj;
    };
    auto add_track_point = [&](StringSpan rawProp, StringSpan at, StringSpan val, StringSpan curve) noexcept {
        if (rawProp.empty() || ieq(rawProp, "animation-timing-function")) return;
        const StringSpan prop = canon_engine_key(rawProp);
        const u32 tObj = ensure_tracks();
        u32 propArr = INVALID_U32;
        if (!doc.field_span(tObj, prop, propArr)) {
            propArr = doc.make_array();
            doc.set_field(tObj, prop, propArr);
        }
        const u32 ptObj = doc.make_object();
        doc.set_field(ptObj, StringSpan{"at", 2u}, make_doc_scalar(doc, StringSpan{"at", 2u}, at, false));
        doc.set_field(ptObj, StringSpan{"value", 5u}, make_doc_scalar(doc, prop, val, false));
        if (!curve.empty()) doc.set_field_str(ptObj, StringSpan{"curve", 5u}, curve);
        doc.push_elem(propArr, ptObj);
    };

    if (!animPropVal.empty()) {
        // Parse space-separated animation shorthand tokens: first matching @keyframes name wins,
        // optional timing function (linear, ease, ease-in, ease-out, cubic-bezier(...), spring(...), steps(...))
        StringSpan animName{};
        StringSpan defaultTiming{};
        u32 p = 0u;
        while (p < animPropVal.length) {
            while (p < animPropVal.length && is_ws(animPropVal.data[p])) ++p;
            if (p >= animPropVal.length) break;
            const u32 ts = p;
            u32 pd = 0u;
            while (p < animPropVal.length) {
                if (animPropVal.data[p] == '(') ++pd;
                else if (animPropVal.data[p] == ')' && pd > 0u) --pd;
                else if (pd == 0u && (is_ws(animPropVal.data[p]) || animPropVal.data[p] == ',')) break;
                ++p;
            }
            const StringSpan tok{animPropVal.data + ts, p - ts};
            if (p < animPropVal.length && animPropVal.data[p] == ',') ++p;
            if (tok.empty()) continue;

            // Check if tok matches any @keyframes name
            if (animName.empty()) {
                for (u32 k = 0u; k < ctx.cssKfAnimUsed; ++k) {
                    const StringSpan kn = ctx.str(ctx.cssKfAnims[k][0], ctx.cssKfAnims[k][1]);
                    if (kn.length == tok.length && std::memcmp(kn.data, tok.data, tok.length) == 0) {
                        animName = tok;
                        break;
                    }
                }
            }
            if (ieq(tok, "linear") || ieq(tok, "ease") || ieq(tok, "ease-in") || ieq(tok, "ease-out") ||
                ieq(tok, "ease-in-out") || (tok.length > 6u && (tok.data[tok.length - 1u] == ')'))) {
                defaultTiming = tok;
            }
        }
        if (!animName.empty()) {
            for (u32 k = 0u; k < ctx.cssKfAnimUsed; ++k) {
                const StringSpan kn = ctx.str(ctx.cssKfAnims[k][0], ctx.cssKfAnims[k][1]);
                if (kn.length != animName.length || std::memcmp(kn.data, animName.data, animName.length) != 0) continue;
                u32 st = ctx.cssKfAnims[k][2];
                while (st != INVALID_U32 && st < ctx.cssKfStopUsed) {
                    const StringSpan atSp = ctx.str(ctx.cssKfStops[st][0], ctx.cssKfStops[st][1]);
                    const StringSpan stCurve = (ctx.cssKfStops[st][5] > 0u)
                        ? ctx.str(ctx.cssKfStops[st][4], ctx.cssKfStops[st][5])
                        : defaultTiming;
                    for (u32 d = ctx.cssKfStops[st][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
                        const StringSpan pn = ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]);
                        MultiArray<char[], 256> vs{};
                        const StringSpan pv = expand_css_vars(ctx, domId, ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), vs);
                        add_track_point(pn, atSp, pv, stCurve);
                    }
                    st = ctx.cssKfStops[st][3];
                }
                break;
            }
        } else {
            doc.set_field_str(itemObjId, StringSpan{"animation", 9u}, animPropVal);
        }
    }

    // 2. Append any JS `el.animate(...)` track points for this DOM node
    if (includeJsPts) {
        for (u32 i = 0u; i < ctx.jsTrackPtUsed; ++i) {
            const JsTrackPt& pt = ctx.jsTrackPts[i];
            if (pt[0] != domId) continue;
            add_track_point(
                ctx.str(pt[1], pt[2]),
                ctx.str(pt[3], pt[4]),
                ctx.str(pt[5], pt[6]),
                ctx.str(pt[7], pt[8])
            );
        }
    }
}

// Cascade all matching CSS rules + inline style + JS el.style onto a DocArena item object!
void apply_cascaded_styles_to_doc(
    LangCtx& ctx, DocArena& doc, u32 domId, u32 objId, StringSpan& outAnimVal
) noexcept {
    outAnimVal = StringSpan{};
    // Collect matching global rules with specificity key: (a<<20)|(b<<10)|c, tiebreak by sourceOrder
    // Anonymous match pair: [0]=ruleIdx, [1]=specKey
    MultiArray<MultiArray<u32, 2>, 64> matched{};
    u32 matchCnt = 0u;
    for (u32 r = 0u; r < ctx.cssRuleUsed && matchCnt < 64u; ++r) {
        if (ctx.cssRules[r][5] != INVALID_U32) continue; // skip @at temporal rules here
        const StringSpan sel = ctx.str(ctx.cssRules[r][0], ctx.cssRules[r][1]);
        u32 sa = 0u, sb = 0u, sc = 0u;
        if (css_selector_matches(ctx, domId, sel, sa, sb, sc)) {
            const u32 spec = ((sa & 0x3FFu) << 20u) | ((sb & 0x3FFu) << 10u) | (sc & 0x3FFu);
            matched[matchCnt++] = MultiArray<u32, 2>{{r, spec}};
        }
    }
    // Stable insertion sort by specificity (equal specificity keeps CSS source order!)
    for (u32 i = 1u; i < matchCnt; ++i) {
        const auto key = matched[i];
        u32 j = i;
        while (j > 0u && matched[j - 1u][1] > key[1]) {
            matched[j] = matched[j - 1u];
            --j;
        }
        matched[j] = key;
    }

    auto apply_decl = [&](StringSpan rawPn, StringSpan rawV, bool imp) noexcept {
        if (rawPn.empty() || (rawPn.length >= 2u && rawPn.data[0] == '-' && rawPn.data[1] == '-')) return;
        const StringSpan pn = canon_engine_key(rawPn);
        MultiArray<char[], 256> vs{};
        const StringSpan pv = expand_css_vars(ctx, domId, rawV, vs);
        if (ieq(pn, "animation") || ieq(pn, "animation-name")) {
            outAnimVal = ctx.str(ctx.intern(pv), pv.length);
            return;
        }
        doc.set_field(objId, pn, make_doc_scalar(doc, pn, pv, imp));
    };

    // Layer 1: Normal author CSS rules (sorted by specificity)
    for (u32 i = 0u; i < matchCnt; ++i) {
        const u32 r = matched[i][0];
        for (u32 d = ctx.cssRules[r][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            if ((ctx.cssDecls[d][4] & 1u) == 0u) {
                apply_decl(ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]), ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), false);
            }
        }
    }

    // Layer 2: HTML attributes (excluding `style` which is parsed in Layer 3)
    for (u32 a = ctx.domNodes[domId][8]; a != INVALID_U32 && a < ctx.domAttrUsed; a = ctx.domAttrs[a][4]) {
        if ((ctx.domAttrs[a][5] & 1u) != 0u) continue;
        const StringSpan rawAn = ctx.str(ctx.domAttrs[a][0], ctx.domAttrs[a][1]);
        const StringSpan av = ctx.str(ctx.domAttrs[a][2], ctx.domAttrs[a][3]);
        if (ieq(rawAn, "style")) continue;
        if (ieq(rawAn, "use")) {
            doc.set_field_str(objId, StringSpan{"effect", 6u}, av);
            continue;
        }
        if (ieq(rawAn, "animation") || ieq(rawAn, "animation-name")) {
            outAnimVal = av;
            continue;
        }
        const StringSpan an = canon_engine_key(rawAn);
        doc.set_field(objId, an, make_doc_scalar(doc, an, av, false));
    }

    // Layer 3: Inline HTML `style="..."` attribute (normal decls)
    u32 inF = INVALID_U32, inL = INVALID_U32;
    StringSpan inlineStyleAttr{};
    if (ctx.dom_get_attr(domId, StringSpan{"style", 5u}, inlineStyleAttr, false) && !inlineStyleAttr.empty()) {
        parse_inline_style_decls(ctx, inlineStyleAttr, inF, inL);
        for (u32 d = inF; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            if ((ctx.cssDecls[d][4] & 1u) == 0u) {
                apply_decl(ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]), ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), false);
            }
        }
    }

    // Layer 4: JS `el.style.*` normal overrides
    for (u32 a = ctx.domNodes[domId][8]; a != INVALID_U32 && a < ctx.domAttrUsed; a = ctx.domAttrs[a][4]) {
        if ((ctx.domAttrs[a][5] & 1u) == 0u || (ctx.domAttrs[a][5] & 2u) != 0u) continue;
        apply_decl(ctx.str(ctx.domAttrs[a][0], ctx.domAttrs[a][1]), ctx.str(ctx.domAttrs[a][2], ctx.domAttrs[a][3]), false);
    }

    // Layer 5: !important CSS rules
    for (u32 i = 0u; i < matchCnt; ++i) {
        const u32 r = matched[i][0];
        for (u32 d = ctx.cssRules[r][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            if ((ctx.cssDecls[d][4] & 1u) != 0u) {
                apply_decl(ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]), ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), true);
            }
        }
    }

    // Layer 6: Inline HTML !important + JS `setProperty(..., 'important')`
    for (u32 d = inF; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
        if ((ctx.cssDecls[d][4] & 1u) != 0u) {
            apply_decl(ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]), ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), true);
        }
    }
    for (u32 a = ctx.domNodes[domId][8]; a != INVALID_U32 && a < ctx.domAttrUsed; a = ctx.domAttrs[a][4]) {
        if ((ctx.domAttrs[a][5] & 1u) != 0u && (ctx.domAttrs[a][5] & 2u) != 0u) {
            apply_decl(ctx.str(ctx.domAttrs[a][0], ctx.domAttrs[a][1]), ctx.str(ctx.domAttrs[a][2], ctx.domAttrs[a][3]), true);
        }
    }

    // Layer 7: Attached JS hooks (onEval / onEvalUnit / onAdd)
    for (u32 i = 0u; i < ctx.domHookUsed; ++i) {
        const DomHookRec& hk = ctx.domHooks[i];
        if (hk[0] != domId) continue;
        const StringSpan expr = ctx.str(hk[2], hk[3]);
        if (hk[1] == 0u) {
            doc.set_field_str(objId, StringSpan{"onEval", 6u}, expr);
        } else if (hk[1] == 1u) {
            doc.set_field_str(objId, StringSpan{"onEvalUnit", 10u}, expr);
        } else if (hk[1] == 2u) {
            const u32 oa = doc.make_object();
            if (!expr.empty()) doc.set_field_str(oa, StringSpan{"logic", 5u}, expr);
            if ((hk[4] & 1u) != 0u) {
                doc.set_field_num(oa, StringSpan{"flowBefore", 10u}, static_cast<double>(std::bit_cast<float>(hk[5])));
            }
            doc.set_field(objId, StringSpan{"onAdd", 5u}, oa);
        }
    }
}

[[nodiscard]] inline bool is_indent_only_text(StringSpan s) noexcept {
    bool hasNl = false;
    for (u32 i = 0u; i < s.length; ++i) {
        if (s.data[i] == '\n') hasNl = true;
        else if (!is_ws(s.data[i])) return false;
    }
    return hasNl;
}

void collect_plain_text(const LangCtx& ctx, u32 node, MultiArray<char[], 256>& buf, u32& len, u32 depth = 0u) noexcept {
    if (node >= ctx.domNodeUsed || depth > 64u) return;
    const u8 kind = static_cast<u8>(ctx.domNodes[node][0] & 0xFFu);
    if (kind == DOM_TEXT) {
        const StringSpan sp = ctx.str(ctx.domNodes[node][1], ctx.domNodes[node][2]);
        if (sp.length > 0u) {
            if (len + sp.length + 2u > buf.capacity()) buf.ensure_capacity(len + sp.length + 128u);
            std::memcpy(buf.data() + len, sp.data, sp.length);
            len += sp.length;
        }
        return;
    }
    if (kind == DOM_ELEMENT) {
        const StringSpan tag = ctx.str(ctx.domNodes[node][1], ctx.domNodes[node][2]);
        if (ieq(tag, "br")) {
            if (len + 2u > buf.capacity()) buf.ensure_capacity(len + 64u);
            buf[len++] = '\n';
            return;
        }
        if (ieq(tag, "effect") || ieq(tag, "script") || ieq(tag, "style") || ieq(tag, "shader")) return;
    }
    u32 ch = ctx.domNodes[node][4];
    while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
        collect_plain_text(ctx, ch, buf, len, depth + 1u);
        ch = ctx.domNodes[ch][6];
    }
}

// Strict 1:1 canonical HTML/CSS tag mapping (ZERO multi-syntax aliases like bg/fx/image/seq/trans/adj!)
[[nodiscard]] inline StringSpan map_tag_to_type(StringSpan tag) noexcept {
    if (ieq(tag, "div"))        return StringSpan{"div", 3u};
    if (ieq(tag, "text"))       return StringSpan{"text", 4u};
    if (ieq(tag, "img"))        return StringSpan{"image", 5u};
    if (ieq(tag, "video"))      return StringSpan{"video", 5u};
    if (ieq(tag, "audio"))      return StringSpan{"audio", 5u};
    if (ieq(tag, "background")) return StringSpan{"background", 10u};
    if (ieq(tag, "path"))       return StringSpan{"path", 4u};
    if (ieq(tag, "effect"))     return StringSpan{"effect", 6u};
    if (ieq(tag, "sequence"))   return StringSpan{"sequence", 8u};
    if (ieq(tag, "transition")) return StringSpan{"transition", 10u};
    if (ieq(tag, "adjustment")) return StringSpan{"adjustment", 10u};
    return StringSpan{};
}

// Emit one <effect> element as a binary DocArena object (returns INVALID_U32 if bare empty stub)
// isStandalone = true ONLY for stage/timeline-level effects (sets "type":"effect");
// child effects attached to an item's `effects[]` omit `"type":"effect"` so compiler Path A/B dispatch stays exact!
u32 emit_effect_obj(LangCtx& ctx, DocArena& doc, u32 domId, bool isStandalone, bool allowBare, u32 depth = 0u) noexcept {
    if (depth > 8u) return INVALID_U32;
    const u32 obj = doc.make_object();
    if (isStandalone) {
        doc.set_field_str(obj, StringSpan{"type", 4u}, StringSpan{"effect", 6u});
    }
    StringSpan animVal{};
    apply_cascaded_styles_to_doc(ctx, doc, domId, obj, animVal);
    emit_tracks_for_dom(ctx, doc, domId, obj, animVal);

    // Check nested <layer>, <unit-effect>, AND nested <effect> sub-effects
    u32 inlArr = INVALID_U32;
    u32 subFxArr = INVALID_U32;
    u32 unitFxArr = INVALID_U32;
    for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
        if ((ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) continue;
        const StringSpan ct = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
        if (ieq(ct, "layer")) {
            if (inlArr == INVALID_U32) inlArr = doc.make_array();
            const u32 lo = doc.make_object();
            StringSpan dummy{};
            apply_cascaded_styles_to_doc(ctx, doc, ch, lo, dummy);
            doc.push_elem(inlArr, lo);
        } else if (ieq(ct, "unit-effect")) {
            if (unitFxArr == INVALID_U32) unitFxArr = doc.make_array();
            const u32 uo = doc.make_object();
            StringSpan dummy{};
            apply_cascaded_styles_to_doc(ctx, doc, ch, uo, dummy);
            emit_tracks_for_dom(ctx, doc, ch, uo, dummy);
            doc.push_elem(unitFxArr, uo);
        } else if (ieq(ct, "effect")) {
            const u32 subObj = emit_effect_obj(ctx, doc, ch, false, allowBare, depth + 1u);
            if (subObj != INVALID_U32) {
                if (subFxArr == INVALID_U32) subFxArr = doc.make_array();
                doc.push_elem(subFxArr, subObj);
            }
        }
    }
    if (inlArr != INVALID_U32) doc.set_field(obj, StringSpan{"inlines", 7u}, inlArr);
    if (subFxArr != INVALID_U32) doc.set_field(obj, StringSpan{"effects", 7u}, subFxArr);
    if (unitFxArr != INVALID_U32) doc.set_field(obj, StringSpan{"unitEffects", 11u}, unitFxArr);

    u32 effNameId = INVALID_U32;
    if (!allowBare && !doc.field(obj, "effect", effNameId) && !doc.field(obj, "name", effNameId) &&
        !doc.field(obj, "onEval", effNameId) && !doc.field(obj, "onEvalUnit", effNameId) &&
        !doc.field(obj, "logic", effNameId) && !doc.field(obj, "blend", effNameId) &&
        unitFxArr == INVALID_U32 &&
        !doc.field(obj, "split", effNameId) && !doc.field(obj, "grid", effNameId)) {
        return INVALID_U32; // Tolerate bare `<effect></effect>` cleanly without failing compile!
    }
    return obj;
}

// Helper: does child `<effect>` inside a `<div>` represent an inline scoped stage effect (has z-index/start/end) vs div-own post-FX?
[[nodiscard]] inline bool is_scoped_stage_effect(const LangCtx& ctx, u32 domId) noexcept {
    StringSpan dummy{};
    if (ctx.dom_get_attr(domId, StringSpan{"z-index", 7u}, dummy, false)) return true;
    if (ctx.dom_get_attr(domId, StringSpan{"z-index", 7u}, dummy, true)) return true;
    StringSpan st{};
    if (ctx.dom_get_attr(domId, StringSpan{"style", 5u}, st, false)) {
        for (u32 i = 0u; i + 7u <= st.length; ++i) {
            if (ieq(StringSpan{st.data + i, 7u}, "z-index")) return true;
        }
    }
    return false;
}

// Recursively emit a visual DOM element into `targetArray` in binary DocArena
void emit_dom_element(LangCtx& ctx, DocArena& doc, u32 domId, u32 targetArr, bool isRootLevel, u32 depth = 0u) noexcept {
    if (ctx.diag[0] != LANG_OK || domId >= ctx.domNodeUsed || depth > 48u) return;
    if ((ctx.domNodes[domId][0] & 0xFFu) != DOM_ELEMENT) return;

    const StringSpan tag = ctx.str(ctx.domNodes[domId][1], ctx.domNodes[domId][2]);
    // Skip non-visual metadata tags
    if (ieq(tag, "config") || ieq(tag, "control") ||
        ieq(tag, "curve") || ieq(tag, "style") || ieq(tag, "script") ||
        ieq(tag, "shader") || ieq(tag, "head") || ieq(tag, "meta") || ieq(tag, "link") ||
        ieq(tag, "title") || ieq(tag, "noscript")) {
        return;
    }
    // Transparent document/timeline wrappers
    if (ieq(tag, "timeline") || ieq(tag, "html") || ieq(tag, "body")) {
        for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
            emit_dom_element(ctx, doc, ch, targetArr, isRootLevel, depth + 1u);
            if (ctx.diag[0] != LANG_OK) return;
        }
        return;
    }

    StringSpan mType = map_tag_to_type(tag);
    if (mType.empty()) {
        // Support custom `<control name="Foo">` or C++-registered custom CtrlReg controls (`cid >= builtin_count()`)
        for (u32 cn = 1u; cn < ctx.domNodeUsed; ++cn) {
            if ((ctx.domNodes[cn][0] & 0xFFu) != DOM_ELEMENT) continue;
            if (!ieq(ctx.str(ctx.domNodes[cn][1], ctx.domNodes[cn][2]), "control")) continue;
            StringSpan cName{};
            if (ctx.dom_get_attr(cn, StringSpan{"name", 4u}, cName, false) && ctx.span_iequals(cName, tag)) {
                mType = cName;
                break;
            }
        }
        if (mType.empty()) {
            const auto& creg = CtrlReg::get();
            const u16 cid = creg.find(tag);
            if (cid > creg.builtin_count()) {
                mType = tag;
            }
        }
    }
    if (mType.empty()) {
        // Unknown HTML tag (or removed non-standard alias) -> do not instantiate a visual slot
        return;
    }

    if (eq(mType, "effect")) {
        const u32 fxObj = emit_effect_obj(ctx, doc, domId, true, false);
        if (fxObj != INVALID_U32) {
            doc.push_elem(targetArr, fxObj);
        }
        return;
    }

    const u32 obj = doc.make_object();
    doc.set_field_str(obj, StringSpan{"type", 4u}, mType);

    StringSpan animVal{};
    apply_cascaded_styles_to_doc(ctx, doc, domId, obj, animVal);
    emit_tracks_for_dom(ctx, doc, domId, obj, animVal);

    // Attach child `<effect>` elements directly to this item's `effects` array!
    // Supports irregular nesting: `<div><effect></effect><effect use="bloom"></effect><script>...</script></div>`
    // Exception inside `<div>`: a child `<effect z-index="...">` is a scoped inner stage pass -> goes into `inlines[]`!
    const bool isContainer = eq(mType, "div") || eq(mType, "sequence");
    u32 fxArr = INVALID_U32;
    for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
        if ((ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) continue;
        const StringSpan ct = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
        if (ieq(ct, "effect")) {
            if (isContainer && is_scoped_stage_effect(ctx, ch)) continue;
            const u32 fxObj = emit_effect_obj(ctx, doc, ch, false, false);
            if (fxObj != INVALID_U32) {
                if (fxArr == INVALID_U32) fxArr = doc.make_array();
                doc.push_elem(fxArr, fxObj);
            }
        }
    }
    if (fxArr != INVALID_U32) doc.set_field(obj, StringSpan{"effects", 7u}, fxArr);

    // Container children: `div` & `sequence` -> `inlines` array (ONLY when non-empty so leaf painted divs stay leaves!)
    if (isContainer) {
        u32 inlArr = doc.make_array();
        for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
            if ((ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) continue;
            const StringSpan ct = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
            if (ieq(ct, "effect") && !is_scoped_stage_effect(ctx, ch)) continue; // attached to `effects`
            emit_dom_element(ctx, doc, ch, inlArr, false, depth + 1u);
            if (ctx.diag[0] != LANG_OK) return;
        }
        if (doc.first_elem(inlArr) != INVALID_U32) {
            doc.set_field(obj, StringSpan{"inlines", 7u}, inlArr);
        }
    }
    // Text element (or custom CtrlReg text subclass like <KaraokeText>): check for `<span>` children -> `spans` array!
    else if (eq(mType, "text") || [&]() noexcept {
                 const u16 cid = CtrlReg::get().find(mType);
                 const CtrlDef* cd = (cid > CtrlReg::get().builtin_count()) ? CtrlReg::get().def(cid) : nullptr;
                 return cd != nullptr && cd->kind() == Kind::Text;
             }()) {
        bool hasSpanChild = false;
        for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
            if ((ctx.domNodes[ch][0] & 0xFFu) == DOM_ELEMENT &&
                ieq(ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]), "span")) {
                hasSpanChild = true;
                break;
            }
        }
        if (hasSpanChild) {
            const u32 spArr = doc.make_array();
            for (u32 ch = ctx.domNodes[domId][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
                const u8 ck = static_cast<u8>(ctx.domNodes[ch][0] & 0xFFu);
                if (ck == DOM_TEXT) {
                    const StringSpan ts = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
                    if (ts.empty() || is_indent_only_text(ts)) continue;
                    const u32 so = doc.make_object();
                    doc.set_field_str(so, StringSpan{"content", 7u}, ts);
                    doc.push_elem(spArr, so);
                } else if (ck == DOM_ELEMENT) {
                    const StringSpan ct = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
                    if (ieq(ct, "br")) {
                        const u32 so = doc.make_object();
                        doc.set_field_str(so, StringSpan{"content", 7u}, StringSpan{"\n", 1u});
                        doc.push_elem(spArr, so);
                        continue;
                    }
                    if (!ieq(ct, "span")) continue;
                    const u32 so = doc.make_object();
                    StringSpan spAnim{};
                    apply_cascaded_styles_to_doc(ctx, doc, ch, so, spAnim);
                    emit_tracks_for_dom(ctx, doc, ch, so, spAnim);
                    // Strict Contract: Hand-written HTML <span> MUST declare explicit `end`!
                    // JS-generated spans (DOM_FLAG_JS_CREATED) default cleanly to parent's 100%.
                    u32 spanEndTmp = INVALID_U32;
                    const bool isJsSpan = (ctx.domNodes[ch][0] & DOM_FLAG_JS_CREATED) != 0u;
                    if (!isJsSpan && !doc.field(so, "end", spanEndTmp)) {
                        const u32 ln = (ctx.domPos[ch] >> 12u) & 0xFFFFFu;
                        const u32 cl = ctx.domPos[ch] & 0xFFFu;
                        ctx.set_error(LANG_ERR_HTML_SYNTAX, TAB_TIMELINE, ln, cl,
                                      StringSpan{"Hand-written <span> inside <text> requires explicit end attribute", 65u});
                        return;
                    }
                    // Nested <effect> inside <span>!
                    u32 spFxArr = INVALID_U32;
                    for (u32 sch = ctx.domNodes[ch][4]; sch != INVALID_U32 && sch < ctx.domNodeUsed; sch = ctx.domNodes[sch][6]) {
                        if ((ctx.domNodes[sch][0] & 0xFFu) == DOM_ELEMENT) {
                            const StringSpan sct = ctx.str(ctx.domNodes[sch][1], ctx.domNodes[sch][2]);
                            if (ieq(sct, "effect")) {
                                const u32 fxo = emit_effect_obj(ctx, doc, sch, false, false);
                                if (fxo != INVALID_U32) {
                                    if (spFxArr == INVALID_U32) spFxArr = doc.make_array();
                                    doc.push_elem(spFxArr, fxo);
                                }
                            }
                        }
                    }
                    if (spFxArr != INVALID_U32) doc.set_field(so, StringSpan{"effects", 7u}, spFxArr);
                    MultiArray<char[], 256> tb{};
                    u32 tl = 0u;
                    collect_plain_text(ctx, ch, tb, tl);
                    doc.set_field_str(so, StringSpan{"content", 7u}, StringSpan{tb.data(), tl});
                    doc.push_elem(spArr, so);
                }
            }
            doc.set_field(obj, StringSpan{"spans", 5u}, spArr);
        } else {
            u32 dummy = INVALID_U32;
            if (!doc.field(obj, "content", dummy) && !doc.field(obj, "text", dummy)) {
                MultiArray<char[], 256> tb{};
                u32 tl = 0u;
                collect_plain_text(ctx, domId, tb, tl);
                // Trim leading/trailing pure-indentation newlines when multi-line HTML wraps plain text
                StringSpan ts{tb.data(), tl};
                if (ts.length > 0u && (ts.data[0] == '\n' || ts.data[0] == '\r')) ts = trim_ws(ts);
                doc.set_field_str(obj, StringSpan{"content", 7u}, ts);
            }
        }
    }

    (void)isRootLevel;
    doc.push_elem(targetArr, obj);
}

// Lower all 6 unpacked slices (config, timeline, style, js, shader, lyrics) -> Binary DocArena!
bool compile_tabs_to_doc(
    const MultiArray<StringSpan, 6>& tabs,
    DocArena& outDoc,
    LangDiag& outDiag,
    char* outDiagMsg,
    u32 diagCap
) noexcept {
    LangCtx& ctx = shared_lang_ctx();
    ctx.reset();
    ctx.lyricsSpan = tabs[5];

    // 1. Reset project-scoped shader hooks before compiling shader.glsl + inline <shader>
    effect_registry::EffectRegistry::instance().clear_project_hooks();

    // 2. Parse config.html & timeline.html into DomTree (collecting inline <style>, <script>, <shader>)
    if (!tabs[0].empty()) (void)parse_html_into(ctx, 0u, tabs[0], TAB_CONFIG, true);
    if (!tabs[1].empty()) (void)parse_html_into(ctx, 0u, tabs[1], TAB_TIMELINE, true);

    // 3. Parse style.css + inline <style> blocks
    if (!tabs[2].empty()) (void)parse_css_into(ctx, tabs[2], TAB_STYLE);
    for (u32 i = 0u; i < ctx.inlineBlockUsed; ++i) {
        if (ctx.inlineBlocks[i][0] == 0u) {
            (void)parse_css_into(ctx, ctx.str(ctx.inlineBlocks[i][2], ctx.inlineBlocks[i][3]), TAB_TIMELINE);
        }
    }

    // 4. Compile shader.glsl + inline <shader> blocks -> EffectRegistry (@effect & @hook)
    if (!tabs[4].empty()) {
        (void)compile_glsl_tab(ctx, tabs[4], TAB_SHADER, true);
    }
    for (u32 i = 0u; i < ctx.inlineBlockUsed; ++i) {
        if (ctx.inlineBlocks[i][0] == 2u) {
            (void)compile_glsl_tab(ctx, ctx.str(ctx.inlineBlocks[i][2], ctx.inlineBlocks[i][3]), TAB_TIMELINE, true);
        }
    }

    // 5. Execute inline <script> blocks (scoped to parent DOM element!) + main.js
    for (u32 i = 0u; i < ctx.inlineBlockUsed; ++i) {
        if (ctx.inlineBlocks[i][0] == 1u) {
            if (!eval_js_on_dom(ctx, ctx.str(ctx.inlineBlocks[i][2], ctx.inlineBlocks[i][3]), TAB_TIMELINE, ctx.inlineBlocks[i][1])) {
                break;
            }
        }
    }
    if (ctx.diag[0] == LANG_OK && !tabs[3].empty()) {
        (void)eval_js_on_dom(ctx, tabs[3], TAB_JS, 0u);
    }

    if (ctx.diag[0] != LANG_OK) {
        outDiag = ctx.diag;
        if (outDiagMsg && diagCap > 1u) {
            u32 ml = 0u;
            while (ml + 1u < diagCap && ml < 255u && ctx.diagMsg[ml]) { outDiagMsg[ml] = ctx.diagMsg[ml]; ++ml; }
            outDiagMsg[ml] = '\0';
        }
        return false;
    }

    // 6. Emit flat Binary DocArena: { config, curves, style, timeline }
    outDoc.clear();
    const u32 rootObj = outDoc.make_object();
    outDoc.set_root(rootObj);

    // 6a. config object from <config .../> elements
    const u32 cfgObj = outDoc.make_object();
    const u32 vpObj  = outDoc.make_object();
    bool hasVp = false;
    for (u32 n = 1u; n < ctx.domNodeUsed; ++n) {
        if ((ctx.domNodes[n][0] & 0xFFu) != DOM_ELEMENT) continue;
        const StringSpan tag = ctx.str(ctx.domNodes[n][1], ctx.domNodes[n][2]);
        if (!ieq(tag, "config")) continue;
        for (u32 a = ctx.domNodes[n][8]; a != INVALID_U32 && a < ctx.domAttrUsed; a = ctx.domAttrs[a][4]) {
            const StringSpan an = ctx.str(ctx.domAttrs[a][0], ctx.domAttrs[a][1]);
            const StringSpan av = ctx.str(ctx.domAttrs[a][2], ctx.domAttrs[a][3]);
            if (ieq(an, "duration")) {
                outDoc.set_field(cfgObj, StringSpan{"durationMs", 10u}, make_doc_scalar(outDoc, StringSpan{"durationMs", 10u}, av, false));
            } else if (ieq(an, "aspect-ratio")) {
                outDoc.set_field_str(cfgObj, StringSpan{"aspectRatio", 11u}, av);
            } else if (ieq(an, "preview-resolution")) {
                outDoc.set_field_str(cfgObj, StringSpan{"previewResolution", 17u}, av);
            } else if (ieq(an, "viewport-x")) {
                outDoc.set_field(vpObj, StringSpan{"x", 1u}, make_doc_scalar(outDoc, StringSpan{"x", 1u}, av, false)); hasVp = true;
            } else if (ieq(an, "viewport-y")) {
                outDoc.set_field(vpObj, StringSpan{"y", 1u}, make_doc_scalar(outDoc, StringSpan{"y", 1u}, av, false)); hasVp = true;
            } else if (ieq(an, "viewport-zoom")) {
                outDoc.set_field(vpObj, StringSpan{"zoom", 4u}, make_doc_scalar(outDoc, StringSpan{"zoom", 4u}, av, false)); hasVp = true;
            } else {
                outDoc.set_field(cfgObj, an, make_doc_scalar(outDoc, an, av, false));
            }
        }
    }
    if (hasVp) outDoc.set_field(cfgObj, StringSpan{"viewport", 8u}, vpObj);
    outDoc.set_field(rootObj, StringSpan{"config", 6u}, cfgObj);

    // 6b. Named curves from <curve name="..." value="..." /> AND :root --curve-* custom properties
    const u32 curvesObj = outDoc.make_object();
    bool hasCurves = false;
    for (u32 n = 1u; n < ctx.domNodeUsed; ++n) {
        if ((ctx.domNodes[n][0] & 0xFFu) != DOM_ELEMENT) continue;
        if (!ieq(ctx.str(ctx.domNodes[n][1], ctx.domNodes[n][2]), "curve")) continue;
        StringSpan nm{}, vl{};
        if (ctx.dom_get_attr(n, StringSpan{"name", 4u}, nm, false) &&
            ctx.dom_get_attr(n, StringSpan{"value", 5u}, vl, false)) {
            outDoc.set_field_str(curvesObj, nm, vl);
            hasCurves = true;
        }
    }
    for (u32 r = 0u; r < ctx.cssRuleUsed; ++r) {
        if (ctx.cssRules[r][5] != INVALID_U32) continue;
        for (u32 d = ctx.cssRules[r][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            const StringSpan pn = ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]);
            if (pn.length > 8u && std::memcmp(pn.data, "--curve-", 8u) == 0) {
                outDoc.set_field_str(curvesObj, StringSpan{pn.data + 8u, pn.length - 8u}, ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]));
                hasCurves = true;
            }
        }
    }
    if (hasCurves) outDoc.set_field(rootObj, StringSpan{"curves", 6u}, curvesObj);

    // 6c. Temporal @at(...) style scopes -> root `style` array
    if (ctx.cssRegimeUsed > 0u) {
        const u32 styleArr = outDoc.make_array();
        for (u32 r = 0u; r < ctx.cssRegimeUsed; ++r) {
            const CssRegime& rgm = ctx.cssRegimes[r];
            const u32 scObj = outDoc.make_object();
            outDoc.set_field(scObj, StringSpan{"start", 5u}, make_doc_scalar(outDoc, StringSpan{"start", 5u}, ctx.str(rgm[0], rgm[1]), false));
            outDoc.set_field(scObj, StringSpan{"end", 3u},   make_doc_scalar(outDoc, StringSpan{"end", 3u},   ctx.str(rgm[2], rgm[3]), false));
            const u32 setArr = outDoc.make_array();
            for (u32 ri = rgm[4]; ri < rgm[4] + rgm[5] && ri < ctx.cssRuleUsed; ++ri) {
                const StringSpan sel = trim_ws(ctx.str(ctx.cssRules[ri][0], ctx.cssRules[ri][1]));
                const StringSpan mType = map_tag_to_type(sel);
                if (mType.empty()) continue;
                const u32 ruleObj = outDoc.make_object();
                outDoc.set_field_str(ruleObj, StringSpan{"type", 4u}, mType);
                for (u32 d = ctx.cssRules[ri][2]; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
                    const StringSpan pn = ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]);
                    MultiArray<char[], 256> vs{};
                    const StringSpan pv = expand_css_vars(ctx, 0u, ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), vs);
                    outDoc.set_field(ruleObj, pn, make_doc_scalar(outDoc, pn, pv, (ctx.cssDecls[d][4] & 1u) != 0u));
                }
                outDoc.push_elem(setArr, ruleObj);
            }
            outDoc.set_field(scObj, StringSpan{"set", 3u}, setArr);
            outDoc.push_elem(styleArr, scObj);
        }
        outDoc.set_field(rootObj, StringSpan{"style", 5u}, styleArr);
    }

    // 6c2. Reusable <control> declarations -> root `controls` array for CtrlReg
    u32 ctrlArr = INVALID_U32;
    for (u32 n = 1u; n < ctx.domNodeUsed; ++n) {
        if ((ctx.domNodes[n][0] & 0xFFu) != DOM_ELEMENT) continue;
        const StringSpan tag = ctx.str(ctx.domNodes[n][1], ctx.domNodes[n][2]);
        if (!ieq(tag, "control")) continue;
        if (ctrlArr == INVALID_U32) ctrlArr = outDoc.make_array();
        const u32 cObj = outDoc.make_object();
        StringSpan cAnim{};
        apply_cascaded_styles_to_doc(ctx, outDoc, n, cObj, cAnim);
        emit_tracks_for_dom(ctx, outDoc, n, cObj, cAnim);
        StringSpan spAnim{};
        if (ctx.dom_get_attr(n, StringSpan{"span-animation", 14u}, spAnim, false) && !spAnim.empty()) {
            emit_tracks_for_dom(ctx, outDoc, n, cObj, spAnim, StringSpan{"spanTracks", 10u}, false);
        }
        u32 fxArr = INVALID_U32;
        for (u32 ch = ctx.domNodes[n][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
            if ((ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) continue;
            const StringSpan ct = ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]);
            if (ieq(ct, "effect")) {
                const u32 fxObj = emit_effect_obj(ctx, outDoc, ch, false, false);
                if (fxObj != INVALID_U32) {
                    if (fxArr == INVALID_U32) fxArr = outDoc.make_array();
                    outDoc.push_elem(fxArr, fxObj);
                }
            }
        }
        if (fxArr != INVALID_U32) outDoc.set_field(cObj, StringSpan{"effects", 7u}, fxArr);
        // Map `name="..."` -> `class` if `class` absent so CtrlReg registers the control name
        u32 dummyC = INVALID_U32, nameNode = INVALID_U32;
        if (!outDoc.field(cObj, "class", dummyC) && outDoc.field(cObj, "name", nameNode)) {
            outDoc.set_field(cObj, StringSpan{"class", 5u}, nameNode);
        }
        outDoc.push_elem(ctrlArr, cObj);
    }
    if (ctrlArr != INVALID_U32) outDoc.set_field(rootObj, StringSpan{"controls", 8u}, ctrlArr);

    // 6d. Timeline items from root DOM children (omit `timeline` if neither hand-written `<timeline>` nor visual items exist!)
    bool hasExplicitTimelineTag = false;
    for (u32 n = 1u; n < ctx.domNodeUsed; ++n) {
        if ((ctx.domNodes[n][0] & 0xFFu) == DOM_ELEMENT &&
            (ctx.domNodes[n][0] & DOM_FLAG_JS_CREATED) == 0u &&
            ieq(ctx.str(ctx.domNodes[n][1], ctx.domNodes[n][2]), "timeline")) {
            hasExplicitTimelineTag = true;
            break;
        }
    }
    const u32 tlArr = outDoc.make_array();
    for (u32 ch = ctx.domNodes[0][4]; ch != INVALID_U32 && ch < ctx.domNodeUsed; ch = ctx.domNodes[ch][6]) {
        emit_dom_element(ctx, outDoc, ch, tlArr, true, 0u);
        if (ctx.diag[0] != LANG_OK) break;
    }
    if (ctx.diag[0] != LANG_OK) {
        outDoc.clear();
        outDiag = ctx.diag;
        if (outDiagMsg && diagCap > 1u) {
            u32 ml = 0u;
            while (ml + 1u < diagCap && ml < 255u && ctx.diagMsg[ml]) { outDiagMsg[ml] = ctx.diagMsg[ml]; ++ml; }
            outDiagMsg[ml] = '\0';
        }
        return false;
    }
    if (hasExplicitTimelineTag || outDoc.first_elem(tlArr) != INVALID_U32) {
        outDoc.set_field(rootObj, StringSpan{"timeline", 8u}, tlArr);
    }

    outDiag = LangDiag{{LANG_OK, 0u, 1u, 1u}};
    if (outDiagMsg && diagCap > 0u) outDiagMsg[0] = '\0';
    return true;
}

} // namespace

// ============================================================================
// DocArena Binary Methods
// ============================================================================
void DocArena::clear() noexcept {
    nodeUsed_ = 0u;
    fieldUsed_ = 0u;
    elemUsed_ = 0u;
    strUsed_ = 0u;
    rootId_ = INVALID_U32;
}

u32 DocArena::intern_str(const char* s, u32 len) noexcept {
    if (strUsed_ + len + 1u > strPool_.capacity()) strPool_.ensure_capacity(strUsed_ + len + 4096u);
    const u32 off = strUsed_;
    if (s && len > 0u) std::memcpy(strPool_.data() + off, s, len);
    strPool_[off + len] = '\0';
    strUsed_ += len + 1u;
    return off;
}

u32 DocArena::make_null() noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{DN_NULL, 0u, 0u, 0u, 0u, 0u}};
    return id;
}

u32 DocArena::make_object() noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{DN_OBJECT, INVALID_U32, INVALID_U32, 0u, 0u, 0u}};
    return id;
}

u32 DocArena::make_array() noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{DN_ARRAY, INVALID_U32, INVALID_U32, 0u, 0u, 0u}};
    return id;
}

u32 DocArena::make_string(StringSpan s, u8 extraFlags) noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    const u32 off = intern_str(s.data, s.length);
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{static_cast<u32>(DN_STRING) | (static_cast<u32>(extraFlags) << 8u), off, s.length, 0u, 0u, 0u}};
    return id;
}

u32 DocArena::make_number(double v, StringSpan rawText) noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    u32 off = 0u, len = 0u;
    if (!rawText.empty()) {
        off = intern_str(rawText.data, rawText.length);
        len = rawText.length;
    } else {
        MultiArray<char, 48> b{};
        const int n = std::snprintf(b.data(), b.size(), "%.12g", v);
        len = (n > 0 && static_cast<u32>(n) < 48u) ? static_cast<u32>(n) : 1u;
        if (n <= 0) b[0] = '0';
        off = intern_str(b.data(), len);
    }
    const u64 bits = std::bit_cast<u64>(v);
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{
        static_cast<u32>(DN_NUMBER) | (static_cast<u32>(DF_NUMERIC) << 8u),
        off, len, 0u,
        static_cast<u32>(bits & 0xFFFFFFFFULL), static_cast<u32>(bits >> 32u)
    }};
    return id;
}

u32 DocArena::make_bool(bool b) noexcept {
    if (nodeUsed_ >= nodes_.capacity()) nodes_.ensure_zeroed(nodeUsed_ + 256u);
    const u32 off = b ? intern_str("true", 4u) : intern_str("false", 5u);
    const u32 len = b ? 4u : 5u;
    const u32 id = nodeUsed_++;
    nodes_[id] = DocNode{{DN_BOOL, off, len, b ? 1u : 0u, 0u, 0u}};
    return id;
}

void DocArena::set_field(u32 objId, StringSpan key, u32 valId) noexcept {
    if (!isObject(objId) || key.empty()) return;
    const u32 kh = doc_hash_key(key.data, key.length);
    u32 cur = nodes_[objId][1];
    while (cur != INVALID_U32 && cur < fieldUsed_) {
        if (fields_[cur][2] == kh && fields_[cur][1] == key.length &&
            std::memcmp(strPool_.data() + fields_[cur][0], key.data, key.length) == 0) {
            fields_[cur][3] = valId;
            return;
        }
        cur = fields_[cur][4];
    }
    append_field(objId, key, valId);
}

void DocArena::append_field(u32 objId, StringSpan key, u32 valId) noexcept {
    if (!isObject(objId) || key.empty()) return;
    if (fieldUsed_ >= fields_.capacity()) fields_.ensure_zeroed(fieldUsed_ + 512u);
    const u32 kOff = intern_str(key.data, key.length);
    const u32 kh   = doc_hash_key(key.data, key.length);
    const u32 fid  = fieldUsed_++;
    fields_[fid] = DocField{{kOff, key.length, kh, valId, INVALID_U32}};
    const u32 last = nodes_[objId][2];
    if (last == INVALID_U32) {
        nodes_[objId][1] = fid;
        nodes_[objId][2] = fid;
    } else {
        fields_[last][4] = fid;
        nodes_[objId][2] = fid;
    }
    ++nodes_[objId][3];
}

void DocArena::push_elem(u32 arrId, u32 valId) noexcept {
    if (!isArray(arrId)) return;
    if (elemUsed_ >= elems_.capacity()) elems_.ensure_zeroed(elemUsed_ + 512u);
    const u32 eid = elemUsed_++;
    elems_[eid] = DocElem{{valId, INVALID_U32}};
    const u32 last = nodes_[arrId][2];
    if (last == INVALID_U32) {
        nodes_[arrId][1] = eid;
        nodes_[arrId][2] = eid;
    } else {
        elems_[last][1] = eid;
        nodes_[arrId][2] = eid;
    }
    ++nodes_[arrId][3];
}

u32 DocArena::clone_subtree(const DocArena& src, u32 srcNodeId) noexcept {
    if (!src.valid_node(srcNodeId)) return make_null();
    const u8 k = src.node_kind(srcNodeId);
    const u8 f = src.node_flags(srcNodeId);
    if (k == DN_NULL) return make_null();
    if (k == DN_BOOL) return make_bool(src.nodes_[srcNodeId][3] != 0u);
    if (k == DN_NUMBER) {
        const u64 bits = static_cast<u64>(src.nodes_[srcNodeId][4]) | (static_cast<u64>(src.nodes_[srcNodeId][5]) << 32u);
        return make_number(std::bit_cast<double>(bits), src.valueSpan(srcNodeId));
    }
    if (k == DN_STRING) return make_string(src.valueSpan(srcNodeId), f);
    if (k == DN_ARRAY) {
        const u32 dst = make_array();
        u32 cur = src.first_elem(srcNodeId);
        u32 ev = INVALID_U32;
        while (src.nextArrayValue(cur, ev)) push_elem(dst, clone_subtree(src, ev));
        return dst;
    }
    if (k == DN_OBJECT) {
        const u32 dst = make_object();
        u32 cur = src.first_field(srcNodeId);
        StringSpan ks{};
        u32 fv = INVALID_U32;
        while (src.nextObjectField(cur, ks, fv)) append_field(dst, ks, clone_subtree(src, fv));
        return dst;
    }
    return make_null();
}

bool DocArena::field_span(u32 objId, StringSpan key, u32& outValId) const noexcept {
    outValId = INVALID_U32;
    if (!isObject(objId) || key.empty()) return false;
    const u32 kh = doc_hash_key(key.data, key.length);
    u32 cur = nodes_[objId][1];
    while (cur != INVALID_U32 && cur < fieldUsed_) {
        if (fields_[cur][2] == kh && fields_[cur][1] == key.length &&
            std::memcmp(strPool_.data() + fields_[cur][0], key.data, key.length) == 0) {
            outValId = fields_[cur][3];
            return true;
        }
        cur = fields_[cur][4];
    }
    return false;
}

bool DocArena::field_cstr(u32 objId, const char* key, u32& outValId) const noexcept {
    if (!key) return false;
    u32 len = 0u;
    while (len < 128u && key[len] != '\0') ++len;
    return field_span(objId, StringSpan{key, len}, outValId);
}

bool DocArena::nextObjectField(u32& cursor, StringSpan& outKey, u32& outValId) const noexcept {
    if (cursor == INVALID_U32 || cursor >= fieldUsed_) return false;
    const DocField& f = fields_[cursor];
    outKey = StringSpan{strPool_.data() + f[0], f[1]};
    outValId = f[3];
    cursor = f[4];
    return true;
}

bool DocArena::nextObjectField(u32& cursor, u32, u32& outKeyRef, u32& outKeyEnd, u32& outValId, u32& outValEnd) const noexcept {
    if (cursor == INVALID_U32 || cursor >= fieldUsed_) return false;
    const u32 fid = cursor;
    const DocField& f = fields_[fid];
    outKeyRef = DOC_KEY_REF_BIT | fid;
    outKeyEnd = outKeyRef + 1u;
    outValId  = f[3];
    outValEnd = outValId + 1u;
    cursor    = f[4];
    return true;
}

bool DocArena::nextArrayValue(u32& cursor, u32& outValId) const noexcept {
    if (cursor == INVALID_U32 || cursor >= elemUsed_) return false;
    outValId = elems_[cursor][0];
    cursor = elems_[cursor][1];
    return true;
}

bool DocArena::nextArrayValue(u32& cursor, u32, u32& outValId, u32& outValEnd) const noexcept {
    if (cursor == INVALID_U32 || cursor >= elemUsed_) return false;
    outValId  = elems_[cursor][0];
    outValEnd = outValId + 1u;
    cursor    = elems_[cursor][1];
    return true;
}

StringSpan DocArena::valueSpan(u32 valId) const noexcept {
    if (valId >= nodeUsed_) return StringSpan{};
    const u8 k = node_kind(valId);
    if (k == DN_STRING || k == DN_NUMBER || k == DN_BOOL) {
        const u32 off = nodes_[valId][1];
        const u32 len = nodes_[valId][2];
        if (len > 0u && off + len <= strUsed_) return StringSpan{strPool_.data() + off, len};
    }
    return StringSpan{};
}

StringSpan DocArena::keyOrValueSpan(u32 idOrKeyRef) const noexcept {
    if (is_key_ref(idOrKeyRef)) {
        const u32 fid = idOrKeyRef & ~DOC_KEY_REF_BIT;
        if (fid < fieldUsed_) {
            const u32 off = fields_[fid][0];
            const u32 len = fields_[fid][1];
            if (len > 0u && off + len <= strUsed_) return StringSpan{strPool_.data() + off, len};
        }
        return StringSpan{};
    }
    return valueSpan(idOrKeyRef);
}

bool DocArena::copySpan(u32 idOrKeyRef, u32, char* out, u32 cap, u32& used) const noexcept {
    if (!out || used > cap) return false;
    const StringSpan sp = keyOrValueSpan(idOrKeyRef);
    if (sp.length > cap - used) return false;
    if (sp.length > 0u) std::memcpy(out + used, sp.data, sp.length);
    used += sp.length;
    return true;
}

bool DocArena::readStringValue(u32 valId, char* out, u32 cap, u32& outLen) const noexcept {
    outLen = 0u;
    if (!out || cap == 0u) return false;
    out[0] = '\0';
    if (is_key_ref(valId)) {
        const StringSpan sp = keyOrValueSpan(valId);
        if (sp.length >= cap) return false;
        if (sp.length > 0u) std::memcpy(out, sp.data, sp.length);
        out[sp.length] = '\0';
        outLen = sp.length;
        return true;
    }
    if (valId >= nodeUsed_) return false;
    const u8 k = node_kind(valId);
    if (k != DN_STRING && k != DN_NUMBER && k != DN_BOOL) return false;
    const StringSpan sp = valueSpan(valId);
    if (sp.length >= cap) return false;
    if (sp.length > 0u) std::memcpy(out, sp.data, sp.length);
    out[sp.length] = '\0';
    outLen = sp.length;
    return true;
}

bool DocArena::stringValueEquals(u32 valId, StringSpan expected) const noexcept {
    const StringSpan sp = keyOrValueSpan(valId);
    return sp.length == expected.length && (sp.length == 0u || std::memcmp(sp.data, expected.data, sp.length) == 0);
}

bool DocArena::stringValueEquals(u32 valId, u32, const char* expected) const noexcept {
    if (!expected) return false;
    u32 len = 0u;
    while (len < 256u && expected[len] != '\0') ++len;
    return stringValueEquals(valId, StringSpan{expected, len});
}

bool DocArena::stringFieldEquals(u32 objId, const char* key, const char* expected) const noexcept {
    u32 v = INVALID_U32;
    return field_cstr(objId, key, v) && stringValueEquals(v, 0u, expected);
}

u32 DocArena::hash_canon_value(u32 valId) const noexcept {
    const StringSpan sp = trim_ws(keyOrValueSpan(valId));
    if (sp.empty()) return 0u;
    return effect_catalog::fnv1a_canon_n(sp.data, sp.length);
}

bool DocArena::valueNumber(u32 valId, double& outVal) const noexcept {
    if (valId >= nodeUsed_) return false;
    const u8 k = node_kind(valId);
    if (k == DN_NUMBER) {
        const u64 bits = static_cast<u64>(nodes_[valId][4]) | (static_cast<u64>(nodes_[valId][5]) << 32u);
        outVal = std::bit_cast<double>(bits);
        return std::isfinite(outVal);
    }
    if (k == DN_BOOL) { outVal = nodes_[valId][3] ? 1.0 : 0.0; return true; }
    if (k == DN_STRING) return parse_number_strict(valueSpan(valId), outVal);
    return false;
}

bool DocArena::valueBool(u32 valId, bool& outVal) const noexcept {
    if (valId >= nodeUsed_) return false;
    const u8 k = node_kind(valId);
    if (k == DN_BOOL) { outVal = nodes_[valId][3] != 0u; return true; }
    if (k == DN_NUMBER) { double d = 0.0; if (valueNumber(valId, d)) { outVal = (d != 0.0); return true; } }
    if (k == DN_STRING) {
        const StringSpan sp = trim_ws(valueSpan(valId));
        if (ieq(sp, "true") || eq(sp, "1"))  { outVal = true; return true; }
        if (ieq(sp, "false") || eq(sp, "0")) { outVal = false; return true; }
    }
    return false;
}

bool DocArena::valueIsPercent(u32 valId) const noexcept {
    if (valId >= nodeUsed_) return false;
    if ((node_flags(valId) & DF_PERCENT) != 0u) return true;
    double pct = 0.0;
    return parse_percent_strict(valueSpan(valId), pct);
}

bool DocArena::timeValue(u32 valId, double& outMs) const noexcept {
    if (valId >= nodeUsed_) return false;
    if (node_kind(valId) == DN_NUMBER) return valueNumber(valId, outMs);
    const StringSpan s = trim_ws(valueSpan(valId));
    if (s.empty()) return false;
    double pct = 0.0;
    if (parse_percent_strict(s, pct)) {
        outMs = pct * (DEFAULT_DURATION_1H_MS / 100.0);
        return std::isfinite(outMs);
    }
    if (s.length >= 2u && s.data[s.length - 1u] == '%') return false;
    if (s.length >= 3u && to_low(s.data[s.length - 2u]) == 'm' && to_low(s.data[s.length - 1u]) == 's') {
        return parse_number_strict(StringSpan{s.data, s.length - 2u}, outMs);
    }
    if (s.length >= 2u && to_low(s.data[s.length - 1u]) == 's') {
        double sec = 0.0;
        if (parse_number_strict(StringSpan{s.data, s.length - 1u}, sec)) { outMs = sec * 1000.0; return true; }
        return false;
    }
    if (s.length >= 2u && to_low(s.data[s.length - 1u]) == 'm') {
        double mins = 0.0;
        if (parse_number_strict(StringSpan{s.data, s.length - 1u}, mins)) { outMs = mins * 60000.0; return true; }
        return false;
    }
    return parse_number_strict(s, outMs);
}

u64 DocArena::hashSubtree(u32 nodeId, u64 seed) const noexcept {
    if (nodeId >= nodeUsed_) return seed ^ 0x9E3779B97F4A7C15ULL;
    u64 h = seed ^ (static_cast<u64>(nodes_[nodeId][0]) * 0x100000001B3ULL);
    const u8 k = node_kind(nodeId);
    if (k == DN_STRING || k == DN_NUMBER || k == DN_BOOL) {
        const StringSpan sp = valueSpan(nodeId);
        if (sp.length > 0u) h = fnv1a_64_bytes(sp.data, sp.length, h);
    } else if (k == DN_ARRAY) {
        u32 cur = first_elem(nodeId), ev = INVALID_U32;
        while (nextArrayValue(cur, ev)) h = hashSubtree(ev, h * 0x100000001B3ULL);
    } else if (k == DN_OBJECT) {
        u32 cur = first_field(nodeId), fv = INVALID_U32;
        StringSpan ks{};
        while (nextObjectField(cur, ks, fv)) {
            h = fnv1a_64_bytes(ks.data, ks.length, h);
            h = hashSubtree(fv, h ^ 0x517CC1B727220A95ULL);
        }
    }
    return h;
}

// ============================================================================
// Public Project Frontend Entry Points
// ============================================================================
char* projectSourceBuffer() noexcept {
    static AlignedPtr<char[]> buf = make_unique_aligned_uninit<char[]>(PROJECT_SOURCE_CAPACITY);
    return buf.get();
}

u32 projectSourceCapacity() noexcept {
    return PROJECT_SOURCE_CAPACITY;
}

const LangDiag& last_project_diag() noexcept { return last_diag_ref(); }
const char* last_project_diag_msg() noexcept { return last_diag_msg_ref().data(); }

void set_last_project_diag(const LangDiag& d, StringSpan msg) noexcept {
    last_diag_ref() = d;
    auto& buf = last_diag_msg_ref();
    const u32 n = (msg.length < 255u) ? msg.length : 255u;
    if (n > 0u && msg.data) std::memcpy(buf.data(), msg.data, n);
    buf[n] = '\0';
}

bool compile_project_source(
    const char* source,
    u32 length,
    DocArena& outDoc,
    LangDiag& outDiag,
    char* outDiagMsg,
    u32 diagCap
) noexcept {
    MultiArray<StringSpan, 6> tabs{};
    MultiArray<char[], 16384> inflateScratch{};
    u32 inflateUsed = 0u;
    if (!unpack_project_input(source, length, tabs, inflateScratch, inflateUsed, outDiag, outDiagMsg, diagCap)) {
        u32 ml = 0u;
        if (outDiagMsg) while (ml + 1u < diagCap && outDiagMsg[ml]) ++ml;
        set_last_project_diag(outDiag, StringSpan{outDiagMsg, ml});
        return false;
    }
    const bool ok = compile_tabs_to_doc(tabs, outDoc, outDiag, outDiagMsg, diagCap);
    u32 ml = 0u;
    if (outDiagMsg) while (ml + 1u < diagCap && outDiagMsg[ml]) ++ml;
    set_last_project_diag(outDiag, StringSpan{outDiagMsg, ml});
    return ok;
}

bool ide_compile_active_tabs(
    DocArena& outDoc, LangDiag& outDiag, char* outDiagMsg, u32 diagCap, bool forceFull
) noexcept {
    const u32 dirty = ide_dirty_tab_mask();
    // Tab-isolated fast path: if ONLY shader.glsl changed & full doc already exists, ONLY recompile shaders!
    if (!forceFull && dirty == (1u << TAB_SHADER) && outDoc.isObjectDocument()) {
        LangCtx& ctx = shared_lang_ctx();
        ctx.diag = LangDiag{{LANG_OK, TAB_SHADER, 1u, 1u}};
        ctx.diagMsg[0] = '\0';
        effect_registry::EffectRegistry::instance().clear_project_hooks();
        bool ok = compile_glsl_tab(ctx, ide_tab_text(TAB_SHADER), TAB_SHADER, true);
        // Replay any inline <shader> blocks preserved from timeline.html in the exact same order as full compile.
        for (u32 i = 0u; i < ctx.inlineBlockUsed && ok; ++i) {
            if (ctx.inlineBlocks[i][0] == 2u) {
                ok = compile_glsl_tab(ctx, ctx.str(ctx.inlineBlocks[i][2], ctx.inlineBlocks[i][3]), TAB_TIMELINE, true);
            }
        }
        if (!ok) {
            outDiag = ctx.diag;
            u32 ml = 0u;
            if (outDiagMsg && diagCap > 1u) {
                while (ml + 1u < diagCap && ml < 255u && ctx.diagMsg[ml]) { outDiagMsg[ml] = ctx.diagMsg[ml]; ++ml; }
                outDiagMsg[ml] = '\0';
            }
            set_last_project_diag(outDiag, StringSpan{outDiagMsg, ml});
            return false;
        }
        ide_clear_dirty_tab_mask();
        outDiag = LangDiag{{LANG_OK, 0u, 1u, 1u}};
        if (outDiagMsg && diagCap > 0u) outDiagMsg[0] = '\0';
        set_last_project_diag(outDiag, StringSpan{});
        return true;
    }

    MultiArray<StringSpan, 6> tabs{};
    for (u32 i = 0u; i < 5u; ++i) tabs[i] = ide_tab_text(i);
    const bool ok = compile_tabs_to_doc(tabs, outDoc, outDiag, outDiagMsg, diagCap);
    if (ok) ide_clear_dirty_tab_mask();
    u32 ml = 0u;
    if (outDiagMsg) while (ml + 1u < diagCap && outDiagMsg[ml]) ++ml;
    set_last_project_diag(outDiag, StringSpan{outDiagMsg, ml});
    return ok;
}

bool validate_language_syntax(
    u32 syntaxKind,
    const char* source,
    u32 length,
    LangDiag& outDiag,
    char* outDiagMsg,
    u32 diagCap
) noexcept {
    outDiag = LangDiag{{LANG_OK, syntaxKind, 1u, 1u}};
    if (outDiagMsg && diagCap > 0u) outDiagMsg[0] = '\0';
    if (!source || length == 0u) return true;
    const StringSpan src{source, length};

    if (syntaxKind == SYNTAX_JS) {
        return parse_js_syntax_only(src, TAB_JS, outDiag, outDiagMsg, diagCap);
    }
    LangCtx& ctx = shared_lang_ctx();
    ctx.reset();
    bool ok = true;
    if (syntaxKind == SYNTAX_HTML) {
        ok = parse_html_into(ctx, 0u, src, TAB_TIMELINE, true);
        // Also validate any embedded <style>, <script>, <shader> blocks in arbitrary HTML!
        for (u32 i = 0u; i < ctx.inlineBlockUsed && ok; ++i) {
            const StringSpan blk = ctx.str(ctx.inlineBlocks[i][2], ctx.inlineBlocks[i][3]);
            if (ctx.inlineBlocks[i][0] == 0u) ok = parse_css_into(ctx, blk, TAB_STYLE);
            else if (ctx.inlineBlocks[i][0] == 1u) {
                LangDiag jsD{};
                ok = parse_js_syntax_only(blk, TAB_JS, jsD, outDiagMsg, diagCap);
                if (!ok) { outDiag = jsD; return false; }
            } else if (ctx.inlineBlocks[i][0] == 2u) ok = compile_glsl_tab(ctx, blk, TAB_SHADER, false);
        }
    } else if (syntaxKind == SYNTAX_CSS) {
        ok = parse_css_into(ctx, src, TAB_STYLE);
    } else if (syntaxKind == SYNTAX_GLSL) {
        ok = compile_glsl_tab(ctx, src, TAB_SHADER, false);
    }
    if (!ok || ctx.diag[0] != LANG_OK) {
        outDiag = ctx.diag;
        if (outDiagMsg && diagCap > 1u) {
            u32 ml = 0u;
            while (ml + 1u < diagCap && ml < 255u && ctx.diagMsg[ml]) { outDiagMsg[ml] = ctx.diagMsg[ml]; ++ml; }
            outDiagMsg[ml] = '\0';
        }
        return false;
    }
    return true;
}

u32 stk_asset_count() noexcept { return stk_asset_used(); }

StringSpan stk_asset_path(u32 idx) noexcept {
    if (idx >= stk_asset_used()) return StringSpan{};
    const StkAssetSlice& s = stk_assets()[idx];
    return StringSpan{stk_path_pool().data() + s[0], s[1]};
}

const u8* stk_asset_bytes_at(u32 idx, u32& outLen) noexcept {
    outLen = 0u;
    if (idx >= stk_asset_used()) return nullptr;
    const StkAssetSlice& s = stk_assets()[idx];
    outLen = s[3];
    return stk_data_pool().data() + s[2];
}

const u8* stk_asset_bytes(StringSpan path, u32& outLen) noexcept {
    outLen = 0u;
    const u32 cnt = stk_asset_used();
    for (u32 i = 0u; i < cnt; ++i) {
        const StringSpan p = stk_asset_path(i);
        if (p.length == path.length && std::memcmp(p.data, path.data, path.length) == 0) {
            return stk_asset_bytes_at(i, outLen);
        }
        // Also match stripped `assets/` prefix cleanly
        if (p.length > 7u && std::memcmp(p.data, "assets/", 7u) == 0 &&
            p.length - 7u == path.length && std::memcmp(p.data + 7u, path.data, path.length) == 0) {
            return stk_asset_bytes_at(i, outLen);
        }
    }
    return nullptr;
}

} // namespace stockcut::lang
