// ============================================================================
// native/lang/css.cpp
// FULL-SYNTAX RESILIENT CSS3 PARSER, SELECTOR MATCHER & CASCADE ENGINE
// ----------------------------------------------------------------------------
// - Parses arbitrary real-world CSS3 cleanly without crashing:
//   /* comments */, strings, url(...), nested functions, !important,
//   custom properties (--var), @keyframes, @at(start..end) temporal regimes,
//   @media/@supports/@layer/@container/@font-face/@import/@charset/@property,
//   CSS nesting (&), complex selectors (tag, #id, .class, [attr op val],
//   :first-child, :last-child, :nth-child(), :not(), :is(), :where(),
//   combinators ' ', '>', '+', '~', comma lists), and specificity (a,b,c).
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include <cstring>

namespace stockcut::lang {
namespace {

constexpr u32 CSS_MAX_DEPTH = 64u;

[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f';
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
[[nodiscard]] inline bool starts_ieq(StringSpan s, const char (&lit)[N]) noexcept {
    if (s.length < static_cast<u32>(N - 1u)) return false;
    for (u32 i = 0u; i < N - 1u; ++i) {
        if (to_low(s.data[i]) != lit[i]) return false;
    }
    return true;
}

inline void skip_ws_and_comments(const char* s, u32& p, u32 n) noexcept {
    while (p < n) {
        if (is_ws(s[p])) { ++p; continue; }
        if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < n && !(s[p] == '*' && s[p + 1u] == '/')) ++p;
            p = (p + 1u < n) ? (p + 2u) : n;
            continue;
        }
        break;
    }
}

inline void skip_quoted(const char* s, u32& p, u32 n) noexcept {
    const char q = s[p++];
    while (p < n) {
        if (s[p] == '\\' && p + 1u < n) { p += 2u; continue; }
        if (s[p] == q) { ++p; return; }
        ++p;
    }
}

// Find matching '}' starting AFTER opening '{'
inline u32 find_matching_brace(const char* s, u32 p, u32 n) noexcept {
    u32 depth = 1u;
    while (p < n && depth > 0u) {
        if (s[p] == '"' || s[p] == '\'') { skip_quoted(s, p, n); continue; }
        if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < n && !(s[p] == '*' && s[p + 1u] == '/')) ++p;
            p = (p + 1u < n) ? (p + 2u) : n;
            continue;
        }
        if (s[p] == '{') ++depth;
        else if (s[p] == '}') { --depth; if (depth == 0u) return p; }
        ++p;
    }
    return n;
}

// Append one CSS declaration to a linked list (firstDecl, lastDecl) in LangCtx
inline void push_css_decl(
    LangCtx& ctx,
    StringSpan propRaw,
    StringSpan valRaw,
    u32& firstDecl,
    u32& lastDecl
) noexcept {
    const StringSpan prop = trim_ws(propRaw);
    StringSpan val = trim_ws(valRaw);
    if (prop.empty() || val.empty()) return;

    u32 flags = 0u;
    // Strip trailing !important (case-insensitive)
    if (val.length >= 10u) {
        u32 end = val.length;
        // Walk back past "important"
        u32 k = end;
        if (k >= 9u && ieq(StringSpan{val.data + k - 9u, 9u}, "important")) {
            k -= 9u;
            while (k > 0u && is_ws(val.data[k - 1u])) --k;
            if (k > 0u && val.data[k - 1u] == '!') {
                --k;
                val = trim_ws(StringSpan{val.data, k});
                flags |= 1u;
            }
        }
    }
    if (prop.length >= 2u && prop.data[0] == '-' && prop.data[1] == '-') {
        flags |= 2u; // CSS custom property
    }
    if (val.empty()) return;

    if (ctx.cssDeclUsed >= ctx.cssDecls.capacity()) ctx.cssDecls.ensure_zeroed(ctx.cssDeclUsed + 1u);
    const u32 pOff = (flags & 2u) ? ctx.intern(prop) : ctx.intern_lower(prop);
    const u32 vOff = ctx.intern(val);
    const u32 did = ctx.cssDeclUsed++;
    ctx.cssDecls[did] = CssDecl{{pOff, prop.length, vOff, val.length, flags, INVALID_U32}};
    if (lastDecl == INVALID_U32) {
        firstDecl = did;
        lastDecl = did;
    } else {
        ctx.cssDecls[lastDecl][5] = did;
        lastDecl = did;
    }
}

// Strip /* ... */ comments from a raw slice into scratch buffer if needed
inline StringSpan strip_comments_span(StringSpan raw, MultiArray<char[], 256>& scratch) noexcept {
    bool hasCmt = false;
    for (u32 i = 0u; i + 1u < raw.length; ++i) {
        if (raw.data[i] == '/' && raw.data[i + 1u] == '*') { hasCmt = true; break; }
    }
    if (!hasCmt) return trim_ws(raw);
    if (raw.length + 4u > scratch.capacity()) scratch.ensure_capacity(raw.length + 32u);
    u32 out = 0u;
    u32 p = 0u;
    while (p < raw.length) {
        if (raw.data[p] == '"' || raw.data[p] == '\'') {
            const char q = raw.data[p];
            scratch[out++] = raw.data[p++];
            while (p < raw.length) {
                if (raw.data[p] == '\\' && p + 1u < raw.length) {
                    scratch[out++] = raw.data[p++];
                    scratch[out++] = raw.data[p++];
                    continue;
                }
                scratch[out++] = raw.data[p];
                if (raw.data[p++] == q) break;
            }
            continue;
        }
        if (p + 1u < raw.length && raw.data[p] == '/' && raw.data[p + 1u] == '*') {
            p += 2u;
            while (p + 1u < raw.length && !(raw.data[p] == '*' && raw.data[p + 1u] == '/')) ++p;
            p = (p + 1u < raw.length) ? (p + 2u) : raw.length;
            scratch[out++] = ' ';
            continue;
        }
        scratch[out++] = raw.data[p++];
    }
    return trim_ws(StringSpan{scratch.data(), out});
}

// Parse keyframes body: `from / 0% / 50% / 100% / to { decls... }`
inline void parse_keyframes_body(LangCtx& ctx, StringSpan animName, StringSpan body) noexcept {
    if (animName.empty() || body.empty()) return;
    if (ctx.cssKfAnimUsed >= ctx.cssKfAnims.capacity()) ctx.cssKfAnims.ensure_zeroed(ctx.cssKfAnimUsed + 1u);
    const u32 animIdx = ctx.cssKfAnimUsed++;
    const u32 nameOff = ctx.intern(animName);
    ctx.cssKfAnims[animIdx] = CssKfAnim{{nameOff, animName.length, INVALID_U32, 0u}};
    u32 lastStop = INVALID_U32;

    const char* const s = body.data;
    const u32 n = body.length;
    u32 p = 0u;
    while (p < n) {
        skip_ws_and_comments(s, p, n);
        if (p >= n) break;
        const u32 hdrStart = p;
        while (p < n && s[p] != '{') {
            if (s[p] == '"' || s[p] == '\'') skip_quoted(s, p, n);
            else ++p;
        }
        if (p >= n) break;
        const StringSpan stopsList = trim_ws(StringSpan{s + hdrStart, p - hdrStart});
        ++p; // consume '{'
        const u32 bEnd = find_matching_brace(s, p, n);
        const StringSpan declBody{s + p, bEnd - p};
        p = (bEnd < n) ? (bEnd + 1u) : n;

        u32 fDecl = INVALID_U32, lDecl = INVALID_U32;
        parse_inline_style_decls(ctx, declBody, fDecl, lDecl);
        if (fDecl == INVALID_U32) continue;

        // Extract optional animation-timing-function on this stop as segment curve (strict W3C CSS)
        StringSpan stopCurve{};
        for (u32 d = fDecl; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
            const StringSpan pn = ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]);
            if (ieq(pn, "animation-timing-function")) {
                stopCurve = ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]);
            }
        }

        // Split comma-separated keyframe offsets (e.g. `0%, 100%` or `from` / `to`)
        u32 sp = 0u;
        while (sp < stopsList.length) {
            const u32 stS = sp;
            while (sp < stopsList.length && stopsList.data[sp] != ',') ++sp;
            StringSpan tok = trim_ws(StringSpan{stopsList.data + stS, sp - stS});
            if (sp < stopsList.length && stopsList.data[sp] == ',') ++sp;
            if (tok.empty()) continue;
            if (ieq(tok, "from")) tok = StringSpan{"0%", 2u};
            else if (ieq(tok, "to")) tok = StringSpan{"100%", 4u};

            if (ctx.cssKfStopUsed >= ctx.cssKfStops.capacity()) ctx.cssKfStops.ensure_zeroed(ctx.cssKfStopUsed + 1u);
            const u32 stopId = ctx.cssKfStopUsed++;
            const u32 atOff = ctx.intern(tok);
            const u32 cOff = stopCurve.empty() ? 0u : ctx.intern(stopCurve);
            ctx.cssKfStops[stopId] = CssKfStop{{atOff, tok.length, fDecl, INVALID_U32, cOff, stopCurve.length}};
            if (lastStop == INVALID_U32) ctx.cssKfAnims[animIdx][2] = stopId;
            else                         ctx.cssKfStops[lastStop][3] = stopId;
            lastStop = stopId;
            ++ctx.cssKfAnims[animIdx][3];
        }
    }
}

// Forward declaration for recursive block parsing (@media, @layer, @at, CSS nesting)
void parse_css_block(
    LangCtx& ctx,
    StringSpan block,
    StringSpan parentSel,
    u32 regimeIdx,
    u32& outParentFirstDecl,
    u32& outParentLastDecl,
    u32 depth
) noexcept;

inline StringSpan combine_nested_selector(
    LangCtx& ctx, StringSpan parentSel, StringSpan childSel, MultiArray<char[], 256>& tmp
) noexcept {
    if (parentSel.empty()) return childSel;
    // Check if childSel contains '&'
    bool hasAmp = false;
    for (u32 i = 0u; i < childSel.length; ++i) {
        if (childSel.data[i] == '&') { hasAmp = true; break; }
    }
    const u32 need = parentSel.length + childSel.length + 16u;
    if (need > tmp.capacity()) tmp.ensure_capacity(need);
    u32 w = 0u;
    if (hasAmp) {
        for (u32 i = 0u; i < childSel.length; ++i) {
            if (childSel.data[i] == '&') {
                if (w + parentSel.length + 4u > tmp.capacity()) tmp.ensure_capacity(w + parentSel.length + 64u);
                std::memcpy(tmp.data() + w, parentSel.data, parentSel.length);
                w += parentSel.length;
            } else {
                if (w + 4u > tmp.capacity()) tmp.ensure_capacity(w + 64u);
                tmp[w++] = childSel.data[i];
            }
        }
    } else {
        std::memcpy(tmp.data(), parentSel.data, parentSel.length);
        w = parentSel.length;
        tmp[w++] = ' ';
        std::memcpy(tmp.data() + w, childSel.data, childSel.length);
        w += childSel.length;
    }
    const u32 off = ctx.intern(tmp.data(), w);
    return ctx.str(off, w);
}

void parse_css_block(
    LangCtx& ctx,
    StringSpan block,
    StringSpan parentSel,
    u32 regimeIdx,
    u32& outParentFirstDecl,
    u32& outParentLastDecl,
    u32 depth
) noexcept {
    if (block.empty() || depth > CSS_MAX_DEPTH) return;
    const char* const s = block.data;
    const u32 n = block.length;
    u32 p = 0u;
    MultiArray<char[], 256> tmpScratch{};
    MultiArray<char[], 256> nestScratch{};

    while (p < n) {
        skip_ws_and_comments(s, p, n);
        if (p >= n) break;
        if (s[p] == ';') { ++p; continue; }

        // At-rule: @keyframes, @at, @regime, @media, @supports, @layer, @container, @font-face, @import, ...
        if (s[p] == '@') {
            const u32 atStart = p;
            u32 parenDepth = 0u;
            while (p < n) {
                if (s[p] == '"' || s[p] == '\'') { skip_quoted(s, p, n); continue; }
                if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
                    p += 2u;
                    while (p + 1u < n && !(s[p] == '*' && s[p + 1u] == '/')) ++p;
                    p = (p + 1u < n) ? (p + 2u) : n;
                    continue;
                }
                if (s[p] == '(') ++parenDepth;
                else if (s[p] == ')' && parenDepth > 0u) --parenDepth;
                else if (parenDepth == 0u && (s[p] == '{' || s[p] == ';')) break;
                ++p;
            }
            const StringSpan prelude = strip_comments_span(StringSpan{s + atStart, p - atStart}, tmpScratch);
            if (p >= n || s[p] == ';') {
                if (p < n) ++p;
                continue; // statement at-rule (@import, @charset, @namespace, @layer foo;)
            }
            // Block at-rule `{ ... }`
            ++p; // consume '{'
            const u32 bEnd = find_matching_brace(s, p, n);
            const StringSpan body{s + p, bEnd - p};
            p = (bEnd < n) ? (bEnd + 1u) : n;

            // Parse at-rule name
            u32 nmEnd = 1u;
            while (nmEnd < prelude.length && !is_ws(prelude.data[nmEnd]) && prelude.data[nmEnd] != '(') ++nmEnd;
            const StringSpan atName{prelude.data + 1u, nmEnd - 1u};
            const StringSpan atArgs = trim_ws(StringSpan{prelude.data + nmEnd, prelude.length - nmEnd});

            if (ieq(atName, "keyframes") || ieq(atName, "-webkit-keyframes")) {
                parse_keyframes_body(ctx, atArgs, body);
            } else if (ieq(atName, "at")) {
                // @at(0ms..3399ms) { ... } or @at(0ms..3399ms, text) { ... }
                StringSpan inner = atArgs;
                if (inner.length >= 2u && inner.data[0] == '(' && inner.data[inner.length - 1u] == ')') {
                    inner = trim_ws(StringSpan{inner.data + 1u, inner.length - 2u});
                }
                // Split optional comma selector: `0ms..3399ms, .lyric`
                StringSpan rangePart = inner;
                StringSpan selPart{};
                for (u32 k = 0u; k < inner.length; ++k) {
                    if (inner.data[k] == ',') {
                        rangePart = trim_ws(StringSpan{inner.data, k});
                        selPart = trim_ws(StringSpan{inner.data + k + 1u, inner.length - k - 1u});
                        break;
                    }
                }
                // Split start..end (supports `..`, `-`, `to`)
                StringSpan startSp{"0", 1u};
                StringSpan endSp{"100%", 4u};
                bool splitFound = false;
                for (u32 k = 0u; k + 1u < rangePart.length; ++k) {
                    if (rangePart.data[k] == '.' && rangePart.data[k + 1u] == '.') {
                        startSp = trim_ws(StringSpan{rangePart.data, k});
                        endSp = trim_ws(StringSpan{rangePart.data + k + 2u, rangePart.length - k - 2u});
                        splitFound = true;
                        break;
                    }
                }
                if (!splitFound) {
                    for (u32 k = 1u; k < rangePart.length; ++k) {
                        if (rangePart.data[k] == '-' && is_ws(rangePart.data[k - 1u])) {
                            startSp = trim_ws(StringSpan{rangePart.data, k});
                            endSp = trim_ws(StringSpan{rangePart.data + k + 1u, rangePart.length - k - 1u});
                            break;
                        }
                    }
                }
                if (ctx.cssRegimeUsed >= ctx.cssRegimes.capacity()) ctx.cssRegimes.ensure_zeroed(ctx.cssRegimeUsed + 1u);
                const u32 rIdx = ctx.cssRegimeUsed++;
                const u32 sOff = ctx.intern(startSp);
                const u32 eOff = ctx.intern(endSp);
                ctx.cssRegimes[rIdx] = CssRegime{{sOff, startSp.length, eOff, endSp.length, ctx.cssRuleUsed, 0u}};
                if (!selPart.empty()) {
                    u32 fD = INVALID_U32, lD = INVALID_U32;
                    parse_inline_style_decls(ctx, body, fD, lD);
                    if (fD != INVALID_U32) {
                        if (ctx.cssRuleUsed >= ctx.cssRules.capacity()) ctx.cssRules.ensure_zeroed(ctx.cssRuleUsed + 1u);
                        const u32 rid = ctx.cssRuleUsed++;
                        const u32 selO = ctx.intern(selPart);
                        ctx.cssRules[rid] = CssRule{{selO, selPart.length, fD, lD, rid, rIdx}};
                        ++ctx.cssRegimes[rIdx][5];
                    }
                } else {
                    u32 dummyF = INVALID_U32, dummyL = INVALID_U32;
                    parse_css_block(ctx, body, StringSpan{}, rIdx, dummyF, dummyL, depth + 1u);
                    ctx.cssRegimes[rIdx][5] = ctx.cssRuleUsed - ctx.cssRegimes[rIdx][4];
                }
            } else if (ieq(atName, "media") || ieq(atName, "supports") || ieq(atName, "layer") ||
                       ieq(atName, "container") || ieq(atName, "scope")) {
                // Recurse so rules inside @layer / @media / @supports are cleanly parsed!
                u32 dummyF = INVALID_U32, dummyL = INVALID_U32;
                parse_css_block(ctx, body, parentSel, regimeIdx, dummyF, dummyL, depth + 1u);
            }
            // Other at-rules (@font-face, @property, @page, @counter-style, etc.) cleanly skipped
            continue;
        }

        // Scan until '{' or ';' or '}' at paren/bracket depth 0 to distinguish declaration vs rule!
        const u32 itemStart = p;
        u32 pDepth = 0u;
        u32 bDepth = 0u;
        u32 colonPos = INVALID_U32;
        while (p < n) {
            if (s[p] == '"' || s[p] == '\'') { skip_quoted(s, p, n); continue; }
            if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
                p += 2u;
                while (p + 1u < n && !(s[p] == '*' && s[p + 1u] == '/')) ++p;
                p = (p + 1u < n) ? (p + 2u) : n;
                continue;
            }
            if (s[p] == '(') ++pDepth;
            else if (s[p] == ')' && pDepth > 0u) --pDepth;
            else if (s[p] == '[') ++bDepth;
            else if (s[p] == ']' && bDepth > 0u) --bDepth;
            else if (pDepth == 0u && bDepth == 0u) {
                if (s[p] == ':' && colonPos == INVALID_U32) colonPos = p;
                if (s[p] == '{' || s[p] == ';') break;
            }
            ++p;
        }

        if (p < n && s[p] == '{') {
            // Qualified CSS rule: selector { body }
            const StringSpan rawSel = strip_comments_span(StringSpan{s + itemStart, p - itemStart}, tmpScratch);
            ++p; // consume '{'
            const u32 bEnd = find_matching_brace(s, p, n);
            const StringSpan ruleBody{s + p, bEnd - p};
            p = (bEnd < n) ? (bEnd + 1u) : n;

            if (!rawSel.empty()) {
                const StringSpan fullSel = combine_nested_selector(ctx, parentSel, rawSel, nestScratch);
                if (ctx.cssRuleUsed >= ctx.cssRules.capacity()) ctx.cssRules.ensure_zeroed(ctx.cssRuleUsed + 1u);
                const u32 rid = ctx.cssRuleUsed++;
                const u32 selOff = ctx.intern(fullSel);
                ctx.cssRules[rid] = CssRule{{selOff, fullSel.length, INVALID_U32, INVALID_U32, rid, regimeIdx}};
                u32 fD = INVALID_U32, lD = INVALID_U32;
                parse_css_block(ctx, ruleBody, fullSel, regimeIdx, fD, lD, depth + 1u);
                ctx.cssRules[rid][2] = fD;
                ctx.cssRules[rid][3] = lD;
            }
        } else {
            // Declaration inside a rule body: `prop: value;`
            const u32 declEnd = p;
            if (p < n && s[p] == ';') ++p;
            if (colonPos != INVALID_U32 && colonPos > itemStart && colonPos < declEnd) {
                const StringSpan prop = strip_comments_span(StringSpan{s + itemStart, colonPos - itemStart}, tmpScratch);
                MultiArray<char[], 256> valScratch{};
                const StringSpan val = strip_comments_span(StringSpan{s + colonPos + 1u, declEnd - (colonPos + 1u)}, valScratch);
                push_css_decl(ctx, prop, val, outParentFirstDecl, outParentLastDecl);
            }
        }
    }
}

// ── CSS Selector Matching ────────────────────────────────────────────────────
[[nodiscard]] inline bool is_ident_char(char c) noexcept {
    const u8 u = static_cast<u8>(c);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '-' || c == '_' || u >= 0x80u;
}

[[nodiscard]] inline bool tag_matches_selector(StringSpan domTag, StringSpan selTag) noexcept {
    if (selTag.length == 1u && selTag.data[0] == '*') return true;
    return LangCtx::span_iequals(domTag, selTag);
}

[[nodiscard]] inline bool has_class_token(StringSpan classAttr, StringSpan cls) noexcept {
    if (classAttr.empty() || cls.empty()) return false;
    u32 i = 0u;
    while (i < classAttr.length) {
        while (i < classAttr.length && is_ws(classAttr.data[i])) ++i;
        const u32 s = i;
        while (i < classAttr.length && !is_ws(classAttr.data[i])) ++i;
        if (i - s == cls.length && std::memcmp(classAttr.data + s, cls.data, cls.length) == 0) return true;
    }
    return false;
}

[[nodiscard]] inline u32 element_child_index(const LangCtx& ctx, u32 node, u32& outTotal) noexcept {
    outTotal = 0u;
    if (node >= ctx.domNodeUsed) return 0u;
    const u32 parent = ctx.domNodes[node][3];
    if (parent == INVALID_U32 || parent >= ctx.domNodeUsed) return 0u;
    u32 idx = 0u;
    u32 cur = ctx.domNodes[parent][4];
    while (cur != INVALID_U32 && cur < ctx.domNodeUsed) {
        if ((ctx.domNodes[cur][0] & 0xFFu) == DOM_ELEMENT) {
            ++outTotal;
            if (cur == node) idx = outTotal;
        }
        cur = ctx.domNodes[cur][6];
    }
    return idx;
}

[[nodiscard]] inline bool match_nth_expr(StringSpan expr, u32 index1) noexcept {
    expr = trim_ws(expr);
    if (expr.empty() || index1 == 0u) return false;
    if (ieq(expr, "odd"))  return (index1 & 1u) == 1u;
    if (ieq(expr, "even")) return (index1 & 1u) == 0u;
    // Parse an+b or plain integer
    i32 a = 0, b = 0;
    u32 nPos = INVALID_U32;
    for (u32 i = 0u; i < expr.length; ++i) {
        if (expr.data[i] == 'n' || expr.data[i] == 'N') { nPos = i; break; }
    }
    auto parse_i32 = [](StringSpan sp, i32 def) noexcept -> i32 {
        sp = trim_ws(sp);
        if (sp.empty()) return def;
        if (sp.length == 1u && sp.data[0] == '+') return 1;
        if (sp.length == 1u && sp.data[0] == '-') return -1;
        i32 sign = 1;
        u32 p = 0u;
        if (sp.data[0] == '-') { sign = -1; ++p; }
        else if (sp.data[0] == '+') { ++p; }
        i32 v = 0;
        while (p < sp.length && sp.data[p] >= '0' && sp.data[p] <= '9') {
            v = v * 10 + (sp.data[p] - '0');
            ++p;
        }
        return sign * v;
    };
    if (nPos == INVALID_U32) {
        b = parse_i32(expr, 0);
        return static_cast<i32>(index1) == b;
    }
    a = parse_i32(StringSpan{expr.data, nPos}, 1);
    if (nPos + 1u < expr.length) {
        // Compact spaces around +/-
        MultiArray<char, 32> buf{};
        u32 w = 0u;
        for (u32 i = nPos + 1u; i < expr.length && w < 31u; ++i) {
            if (!is_ws(expr.data[i])) buf[w++] = expr.data[i];
        }
        b = parse_i32(StringSpan{buf.data(), w}, 0);
    }
    const i32 diff = static_cast<i32>(index1) - b;
    if (a == 0) return diff == 0;
    if (a > 0) return diff >= 0 && (diff % a) == 0;
    return diff <= 0 && ((-diff) % (-a)) == 0;
}

bool match_compound_selector(
    const LangCtx& ctx, u32 node, StringSpan comp, u32& specA, u32& specB, u32& specC, u32 depth = 0u
) noexcept {
    if (node >= ctx.domNodeUsed || (ctx.domNodes[node][0] & 0xFFu) != DOM_ELEMENT || comp.empty() || depth > 8u) {
        return false;
    }
    const StringSpan domTag = ctx.str(ctx.domNodes[node][1], ctx.domNodes[node][2]);
    u32 p = 0u;
    const u32 n = comp.length;

    // Optional leading type / universal selector
    if (p < n && (comp.data[p] == '*' || is_ident_char(comp.data[p]))) {
        const u32 s = p;
        if (comp.data[p] == '*') ++p;
        else while (p < n && is_ident_char(comp.data[p])) ++p;
        const StringSpan tSel{comp.data + s, p - s};
        if (!tag_matches_selector(domTag, tSel)) return false;
        if (!(tSel.length == 1u && tSel.data[0] == '*')) ++specC;
    }

    while (p < n) {
        const char c = comp.data[p];
        if (c == '#') {
            ++p;
            const u32 s = p;
            while (p < n && is_ident_char(comp.data[p])) ++p;
            const StringSpan idSel{comp.data + s, p - s};
            StringSpan idVal{};
            if (!ctx.dom_get_attr(node, StringSpan{"id", 2u}, idVal) ||
                idVal.length != idSel.length || std::memcmp(idVal.data, idSel.data, idSel.length) != 0) {
                return false;
            }
            ++specA;
        } else if (c == '.') {
            ++p;
            const u32 s = p;
            while (p < n && is_ident_char(comp.data[p])) ++p;
            const StringSpan clsSel{comp.data + s, p - s};
            StringSpan clsVal{};
            if (!ctx.dom_get_attr(node, StringSpan{"class", 5u}, clsVal) || !has_class_token(clsVal, clsSel)) {
                return false;
            }
            ++specB;
        } else if (c == '[') {
            ++p;
            while (p < n && is_ws(comp.data[p])) ++p;
            const u32 aS = p;
            while (p < n && comp.data[p] != ']' && comp.data[p] != '=' &&
                   comp.data[p] != '~' && comp.data[p] != '|' && comp.data[p] != '^' &&
                   comp.data[p] != '$' && comp.data[p] != '*' && !is_ws(comp.data[p])) ++p;
            const StringSpan aName{comp.data + aS, p - aS};
            while (p < n && is_ws(comp.data[p])) ++p;
            char op = 0;
            StringSpan expected{};
            if (p < n && comp.data[p] != ']') {
                if (comp.data[p] == '=') { op = '='; ++p; }
                else if (p + 1u < n && comp.data[p + 1u] == '=') { op = comp.data[p]; p += 2u; }
                while (p < n && is_ws(comp.data[p])) ++p;
                if (p < n && (comp.data[p] == '"' || comp.data[p] == '\'')) {
                    const char q = comp.data[p++];
                    const u32 vS = p;
                    while (p < n && comp.data[p] != q) ++p;
                    expected = StringSpan{comp.data + vS, p - vS};
                    if (p < n && comp.data[p] == q) ++p;
                } else {
                    const u32 vS = p;
                    while (p < n && comp.data[p] != ']' && !is_ws(comp.data[p])) ++p;
                    expected = StringSpan{comp.data + vS, p - vS};
                }
            }
            while (p < n && comp.data[p] != ']') ++p;
            if (p < n && comp.data[p] == ']') ++p;

            StringSpan actual{};
            if (!ctx.dom_get_attr(node, aName, actual)) return false;
            if (op == '=') {
                if (actual.length != expected.length || std::memcmp(actual.data, expected.data, expected.length) != 0) return false;
            } else if (op == '^') {
                if (actual.length < expected.length || std::memcmp(actual.data, expected.data, expected.length) != 0) return false;
            } else if (op == '$') {
                if (actual.length < expected.length || std::memcmp(actual.data + (actual.length - expected.length), expected.data, expected.length) != 0) return false;
            } else if (op == '*') {
                bool found = false;
                if (expected.length <= actual.length) {
                    for (u32 k = 0u; k + expected.length <= actual.length; ++k) {
                        if (std::memcmp(actual.data + k, expected.data, expected.length) == 0) { found = true; break; }
                    }
                }
                if (!found) return false;
            } else if (op == '~') {
                if (!has_class_token(actual, expected)) return false;
            }
            ++specB;
        } else if (c == ':') {
            ++p;
            const bool isPseudoEl = (p < n && comp.data[p] == ':');
            if (isPseudoEl) ++p;
            const u32 ps = p;
            while (p < n && is_ident_char(comp.data[p])) ++p;
            const StringSpan pName{comp.data + ps, p - ps};
            StringSpan pArg{};
            if (p < n && comp.data[p] == '(') {
                ++p;
                const u32 aS = p;
                u32 pd = 1u;
                while (p < n && pd > 0u) {
                    if (comp.data[p] == '(') ++pd;
                    else if (comp.data[p] == ')') { --pd; if (pd == 0u) break; }
                    ++p;
                }
                pArg = StringSpan{comp.data + aS, p - aS};
                if (p < n && comp.data[p] == ')') ++p;
            }
            if (isPseudoEl) return false; // ::before / ::after don't match element itself
            if (ieq(pName, "root")) {
                if (ctx.domNodes[node][3] != 0u && !ieq(domTag, "timeline") && !ieq(domTag, "html")) return false;
                ++specB;
            } else if (ieq(pName, "first-child")) {
                u32 tot = 0u;
                if (element_child_index(ctx, node, tot) != 1u) return false;
                ++specB;
            } else if (ieq(pName, "last-child")) {
                u32 tot = 0u;
                const u32 idx = element_child_index(ctx, node, tot);
                if (idx == 0u || idx != tot) return false;
                ++specB;
            } else if (ieq(pName, "nth-child")) {
                u32 tot = 0u;
                if (!match_nth_expr(pArg, element_child_index(ctx, node, tot))) return false;
                ++specB;
            } else if (ieq(pName, "nth-last-child")) {
                u32 tot = 0u;
                const u32 idx = element_child_index(ctx, node, tot);
                if (idx == 0u || !match_nth_expr(pArg, tot - idx + 1u)) return false;
                ++specB;
            } else if (ieq(pName, "empty")) {
                if (ctx.domNodes[node][4] != INVALID_U32) return false;
                ++specB;
            } else if (ieq(pName, "not")) {
                u32 ia = 0u, ib = 0u, ic = 0u;
                if (match_compound_selector(ctx, node, trim_ws(pArg), ia, ib, ic, depth + 1u)) return false;
                specA += ia; specB += ib; specC += ic;
            } else if (ieq(pName, "is") || ieq(pName, "where")) {
                u32 ia = 0u, ib = 0u, ic = 0u;
                if (!css_selector_matches(ctx, node, pArg, ia, ib, ic)) return false;
                if (!ieq(pName, "where")) { specA += ia; specB += ib; specC += ic; }
            } else {
                // Interactive pseudo-classes (:hover, :focus, :active, ...) never match static frame
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

bool match_complex_selector(
    const LangCtx& ctx, u32 node, StringSpan complexSel, u32& specA, u32& specB, u32& specC
) noexcept {
    // Tokenize complex selector into parts and combinators: ' ', '>', '+', '~'
    constexpr u32 MAX_PARTS = 16u;
    MultiArray<StringSpan, MAX_PARTS> parts{};
    MultiArray<char, MAX_PARTS> combs{}; // comb[i] is combinator between parts[i-1] and parts[i]
    u32 partCnt = 0u;

    u32 p = 0u;
    const u32 n = complexSel.length;
    while (p < n && is_ws(complexSel.data[p])) ++p;
    while (p < n && partCnt < MAX_PARTS) {
        const u32 s = p;
        u32 pDepth = 0u, bDepth = 0u;
        while (p < n) {
            const char c = complexSel.data[p];
            if (c == '"' || c == '\'') { skip_quoted(complexSel.data, p, n); continue; }
            if (c == '(') ++pDepth;
            else if (c == ')' && pDepth > 0u) --pDepth;
            else if (c == '[') ++bDepth;
            else if (c == ']' && bDepth > 0u) --bDepth;
            else if (pDepth == 0u && bDepth == 0u && (is_ws(c) || c == '>' || c == '+' || c == '~')) break;
            ++p;
        }
        parts[partCnt] = StringSpan{complexSel.data + s, p - s};
        if (parts[partCnt].empty()) return false;
        ++partCnt;

        char comb = ' ';
        bool sawSpace = false;
        while (p < n && (is_ws(complexSel.data[p]) || complexSel.data[p] == '>' ||
                         complexSel.data[p] == '+' || complexSel.data[p] == '~')) {
            if (complexSel.data[p] == '>' || complexSel.data[p] == '+' || complexSel.data[p] == '~') {
                comb = complexSel.data[p];
            } else {
                sawSpace = true;
            }
            ++p;
        }
        if (p < n && partCnt < MAX_PARTS) {
            combs[partCnt] = (comb != ' ') ? comb : (sawSpace ? ' ' : ' ');
        }
    }
    if (partCnt == 0u) return false;

    // Match right-to-left from parts[partCnt - 1]
    u32 curNode = node;
    if (!match_compound_selector(ctx, curNode, parts[partCnt - 1u], specA, specB, specC)) return false;

    for (u32 i = partCnt - 1u; i > 0u; --i) {
        const char comb = combs[i];
        const StringSpan want = parts[i - 1u];
        if (comb == '>') {
            curNode = ctx.domNodes[curNode][3];
            if (curNode == INVALID_U32 || !match_compound_selector(ctx, curNode, want, specA, specB, specC)) return false;
        } else if (comb == ' ') {
            u32 anc = ctx.domNodes[curNode][3];
            bool found = false;
            while (anc != INVALID_U32 && anc < ctx.domNodeUsed) {
                u32 ta = 0u, tb = 0u, tc = 0u;
                if (match_compound_selector(ctx, anc, want, ta, tb, tc)) {
                    specA += ta; specB += tb; specC += tc;
                    curNode = anc;
                    found = true;
                    break;
                }
                anc = ctx.domNodes[anc][3];
            }
            if (!found) return false;
        } else if (comb == '+') {
            u32 prev = ctx.domNodes[curNode][7];
            while (prev != INVALID_U32 && prev < ctx.domNodeUsed && (ctx.domNodes[prev][0] & 0xFFu) != DOM_ELEMENT) {
                prev = ctx.domNodes[prev][7];
            }
            if (prev == INVALID_U32 || !match_compound_selector(ctx, prev, want, specA, specB, specC)) return false;
            curNode = prev;
        } else if (comb == '~') {
            u32 prev = ctx.domNodes[curNode][7];
            bool found = false;
            while (prev != INVALID_U32 && prev < ctx.domNodeUsed) {
                if ((ctx.domNodes[prev][0] & 0xFFu) == DOM_ELEMENT) {
                    u32 ta = 0u, tb = 0u, tc = 0u;
                    if (match_compound_selector(ctx, prev, want, ta, tb, tc)) {
                        specA += ta; specB += tb; specC += tc;
                        curNode = prev;
                        found = true;
                        break;
                    }
                }
                prev = ctx.domNodes[prev][7];
            }
            if (!found) return false;
        }
    }
    return true;
}

} // namespace

void parse_inline_style_decls(LangCtx& ctx, StringSpan styleText, u32& outFirstDecl, u32& outLastDecl) noexcept {
    outFirstDecl = INVALID_U32;
    outLastDecl = INVALID_U32;
    if (styleText.empty()) return;
    u32 p = 0u;
    const char* const s = styleText.data;
    const u32 n = styleText.length;
    MultiArray<char[], 256> tmpA{};
    MultiArray<char[], 256> tmpB{};
    while (p < n) {
        skip_ws_and_comments(s, p, n);
        if (p >= n) break;
        const u32 dStart = p;
        u32 pDepth = 0u;
        u32 colon = INVALID_U32;
        while (p < n) {
            if (s[p] == '"' || s[p] == '\'') { skip_quoted(s, p, n); continue; }
            if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
                p += 2u;
                while (p + 1u < n && !(s[p] == '*' && s[p + 1u] == '/')) ++p;
                p = (p + 1u < n) ? (p + 2u) : n;
                continue;
            }
            if (s[p] == '(') ++pDepth;
            else if (s[p] == ')' && pDepth > 0u) --pDepth;
            else if (pDepth == 0u) {
                if (s[p] == ':' && colon == INVALID_U32) colon = p;
                else if (s[p] == ';') break;
            }
            ++p;
        }
        const u32 dEnd = p;
        if (p < n && s[p] == ';') ++p;
        if (colon != INVALID_U32 && colon > dStart && colon < dEnd) {
            const StringSpan prop = strip_comments_span(StringSpan{s + dStart, colon - dStart}, tmpA);
            const StringSpan val  = strip_comments_span(StringSpan{s + colon + 1u, dEnd - (colon + 1u)}, tmpB);
            push_css_decl(ctx, prop, val, outFirstDecl, outLastDecl);
        }
    }
}

bool parse_css_into(LangCtx& ctx, StringSpan src, u32 tabId) noexcept {
    (void)tabId;
    if (src.empty()) return true;
    // Skip UTF-8 BOM
    if (src.length >= 3u && static_cast<u8>(src.data[0]) == 0xEFu &&
        static_cast<u8>(src.data[1]) == 0xBBu && static_cast<u8>(src.data[2]) == 0xBFu) {
        src = StringSpan{src.data + 3u, src.length - 3u};
    }
    u32 dummyF = INVALID_U32, dummyL = INVALID_U32;
    parse_css_block(ctx, src, StringSpan{}, INVALID_U32, dummyF, dummyL, 0u);
    return true;
}

bool css_selector_matches(
    const LangCtx& ctx, u32 domNode, StringSpan selectorList, u32& outSpecA, u32& outSpecB, u32& outSpecC
) noexcept {
    outSpecA = 0u; outSpecB = 0u; outSpecC = 0u;
    if (selectorList.empty()) return false;
    bool matched = false;
    u32 p = 0u;
    const u32 n = selectorList.length;
    while (p < n) {
        const u32 s = p;
        u32 pDepth = 0u, bDepth = 0u;
        while (p < n) {
            const char c = selectorList.data[p];
            if (c == '"' || c == '\'') { skip_quoted(selectorList.data, p, n); continue; }
            if (c == '(') ++pDepth;
            else if (c == ')' && pDepth > 0u) --pDepth;
            else if (c == '[') ++bDepth;
            else if (c == ']' && bDepth > 0u) --bDepth;
            else if (pDepth == 0u && bDepth == 0u && c == ',') break;
            ++p;
        }
        const StringSpan one = trim_ws(StringSpan{selectorList.data + s, p - s});
        if (p < n && selectorList.data[p] == ',') ++p;
        if (one.empty()) continue;

        u32 sa = 0u, sb = 0u, sc = 0u;
        if (match_complex_selector(ctx, domNode, one, sa, sb, sc)) {
            if (!matched || (sa > outSpecA) || (sa == outSpecA && sb > outSpecB) ||
                (sa == outSpecA && sb == outSpecB && sc > outSpecC)) {
                outSpecA = sa; outSpecB = sb; outSpecC = sc;
            }
            matched = true;
        }
    }
    return matched;
}

} // namespace stockcut::lang
