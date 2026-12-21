// ============================================================================
// native/lang/html.cpp
// FULL-SYNTAX RESILIENT HTML5 TOKENIZER & TREE BUILDER
// ----------------------------------------------------------------------------
// - Handles arbitrary real-world HTML5 documents cleanly without crashing:
//   DOCTYPE, comments, CDATA, XML PI, void elements, self-closing tags,
//   raw-text elements (<script>, <style>, <shader>, <textarea>, <title>, <xmp>),
//   single/double/unquoted/boolean attributes, HTML entities (named & numeric
//   UTF-8), mismatched/unclosed tags, and arbitrary irregular nesting like:
//     <div><effect></effect><effect></effect><script></script></div>
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include <cstring>

namespace stockcut::lang {
namespace {

constexpr u32 HTML_MAX_DEPTH = 256u;

[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f';
}

[[nodiscard]] inline bool is_tag_start(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

[[nodiscard]] inline bool is_tag_char(char c) noexcept {
    return is_tag_start(c) || (c >= '0' && c <= '9') || c == '-' || c == ':' || c == '.';
}

[[nodiscard]] inline bool is_attr_char(char c) noexcept {
    const u8 u = static_cast<u8>(c);
    return u > 0x20u && c != '/' && c != '>' && c != '=' && c != '"' && c != '\'';
}

[[nodiscard]] inline char to_low(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

[[nodiscard]] inline bool ieq_lit(StringSpan s, const char* lit, u32 litLen) noexcept {
    if (s.length != litLen) return false;
    for (u32 i = 0u; i < litLen; ++i) {
        if (to_low(s.data[i]) != lit[i]) return false;
    }
    return true;
}

template <usize N>
[[nodiscard]] inline bool ieq(StringSpan s, const char (&lit)[N]) noexcept {
    return ieq_lit(s, lit, static_cast<u32>(N - 1u));
}

[[nodiscard]] inline bool is_void_tag(StringSpan tag) noexcept {
    // True HTML5 void elements ONLY (note: <effect>, <fx>, <config>, <bg>, <video>, <audio>
    // support BOTH self-closing <effect /> AND paired <effect></effect>!).
    return ieq(tag, "area") || ieq(tag, "base") || ieq(tag, "br") ||
           ieq(tag, "col") || ieq(tag, "embed") || ieq(tag, "hr") ||
           ieq(tag, "img") || ieq(tag, "input") || ieq(tag, "link") ||
           ieq(tag, "meta") || ieq(tag, "param") || ieq(tag, "source") ||
           ieq(tag, "track") || ieq(tag, "wbr");
}

[[nodiscard]] inline bool is_raw_text_tag(StringSpan tag) noexcept {
    return ieq(tag, "script") || ieq(tag, "style") || ieq(tag, "shader") ||
           ieq(tag, "textarea") || ieq(tag, "title") || ieq(tag, "xmp");
}

inline void advance_pos(const char* s, u32& pos, u32 end, u32& line, u32& col, u32 count = 1u) noexcept {
    for (u32 k = 0u; k < count && pos < end; ++k) {
        if (s[pos] == '\n') {
            ++line;
            col = 1u;
        } else {
            ++col;
        }
        ++pos;
    }
}

inline void append_utf8(MultiArray<char[], 256>& buf, u32& len, u32 cp) noexcept {
    if (len + 4u >= buf.capacity()) buf.ensure_capacity(len + 64u);
    if (cp <= 0x7Fu) {
        buf[len++] = static_cast<char>(cp);
    } else if (cp <= 0x7FFu) {
        buf[len++] = static_cast<char>(0xC0u | (cp >> 6u));
        buf[len++] = static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        buf[len++] = static_cast<char>(0xE0u | (cp >> 12u));
        buf[len++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
        buf[len++] = static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0x10FFFFu) {
        buf[len++] = static_cast<char>(0xF0u | (cp >> 18u));
        buf[len++] = static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu));
        buf[len++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
        buf[len++] = static_cast<char>(0x80u | (cp & 0x3Fu));
    }
}

inline StringSpan decode_entities(StringSpan raw, MultiArray<char[], 256>& scratch, u32& outLen) noexcept {
    outLen = 0u;
    bool hasAmp = false;
    for (u32 i = 0u; i < raw.length; ++i) {
        if (raw.data[i] == '&') { hasAmp = true; break; }
    }
    if (!hasAmp) {
        outLen = raw.length;
        return raw;
    }
    if (raw.length + 8u > scratch.capacity()) scratch.ensure_capacity(raw.length + 64u);
    u32 i = 0u;
    while (i < raw.length) {
        if (raw.data[i] != '&') {
            if (outLen + 2u >= scratch.capacity()) scratch.ensure_capacity(outLen + 64u);
            scratch[outLen++] = raw.data[i++];
            continue;
        }
        u32 semi = i + 1u;
        while (semi < raw.length && semi - i <= 12u && raw.data[semi] != ';' && !is_ws(raw.data[semi]) && raw.data[semi] != '&') {
            ++semi;
        }
        if (semi < raw.length && raw.data[semi] == ';') {
            const StringSpan ent{raw.data + i + 1u, semi - (i + 1u)};
            u32 cp = 0u;
            bool ok = false;
            if (ent.length >= 2u && ent.data[0] == '#') {
                if (ent.data[1] == 'x' || ent.data[1] == 'X') {
                    ok = (ent.length > 2u);
                    for (u32 k = 2u; k < ent.length && ok; ++k) {
                        const char c = ent.data[k];
                        u32 d = 0u;
                        if (c >= '0' && c <= '9') d = static_cast<u32>(c - '0');
                        else if (c >= 'a' && c <= 'f') d = 10u + static_cast<u32>(c - 'a');
                        else if (c >= 'A' && c <= 'F') d = 10u + static_cast<u32>(c - 'A');
                        else { ok = false; break; }
                        cp = (cp << 4u) | d;
                    }
                } else {
                    ok = true;
                    for (u32 k = 1u; k < ent.length; ++k) {
                        const char c = ent.data[k];
                        if (c < '0' || c > '9') { ok = false; break; }
                        cp = cp * 10u + static_cast<u32>(c - '0');
                    }
                }
            } else if (ieq(ent, "amp"))  { cp = '&';  ok = true; }
            else if (ieq(ent, "lt"))     { cp = '<';  ok = true; }
            else if (ieq(ent, "gt"))     { cp = '>';  ok = true; }
            else if (ieq(ent, "quot"))   { cp = '"';  ok = true; }
            else if (ieq(ent, "apos"))   { cp = '\''; ok = true; }
            else if (ieq(ent, "nbsp"))   { cp = 0xA0u; ok = true; }
            else if (ieq(ent, "copy"))   { cp = 0xA9u; ok = true; }
            else if (ieq(ent, "mdash"))  { cp = 0x2014u; ok = true; }
            else if (ieq(ent, "ndash"))  { cp = 0x2013u; ok = true; }
            else if (ieq(ent, "hellip")) { cp = 0x2026u; ok = true; }
            if (ok && cp > 0u && cp <= 0x10FFFFu) {
                append_utf8(scratch, outLen, cp);
                i = semi + 1u;
                continue;
            }
        }
        if (outLen + 2u >= scratch.capacity()) scratch.ensure_capacity(outLen + 64u);
        scratch[outLen++] = raw.data[i++];
    }
    return StringSpan{scratch.data(), outLen};
}

inline bool match_close_raw_tag(const char* s, u32 pos, u32 end, StringSpan tag) noexcept {
    if (pos + 2u + tag.length > end) return false;
    if (s[pos] != '<' || s[pos + 1u] != '/') return false;
    for (u32 i = 0u; i < tag.length; ++i) {
        if (to_low(s[pos + 2u + i]) != to_low(tag.data[i])) return false;
    }
    const u32 after = pos + 2u + tag.length;
    if (after >= end) return true;
    const char c = s[after];
    return is_ws(c) || c == '>' || c == '/';
}

} // namespace

bool parse_html_into(LangCtx& ctx, u32 parentDomNode, StringSpan src, u32 tabId, bool collectInlineBlocks) noexcept {
    (void)tabId;
    if (src.empty()) return true;

    const char* const s = src.data;
    const u32 n = src.length;
    u32 pos = 0u;
    u32 line = 1u;
    u32 col = 1u;

    // Skip UTF-8 BOM if present
    if (n >= 3u && static_cast<u8>(s[0]) == 0xEFu && static_cast<u8>(s[1]) == 0xBBu && static_cast<u8>(s[2]) == 0xBFu) {
        pos = 3u;
    }

    MultiArray<u32, HTML_MAX_DEPTH> stack{};
    u32 depth = 0u;
    stack[depth++] = parentDomNode;

    MultiArray<char[], 256> decodeScratch{};

    while (pos < n) {
        if (s[pos] != '<') {
            const u32 tStart = pos;
            const u32 tLine = line;
            const u32 tCol = col;
            while (pos < n && s[pos] != '<') advance_pos(s, pos, n, line, col, 1u);
            u32 decLen = 0u;
            const StringSpan decoded = decode_entities(StringSpan{s + tStart, pos - tStart}, decodeScratch, decLen);
            if (!decoded.empty()) {
                const u32 tNode = ctx.alloc_dom_node(DOM_TEXT, decoded, tLine, tCol);
                ctx.dom_append(stack[depth - 1u], tNode);
            }
            continue;
        }

        // Comment <!-- ... -->
        if (pos + 3u < n && s[pos + 1u] == '!' && s[pos + 2u] == '-' && s[pos + 3u] == '-') {
            advance_pos(s, pos, n, line, col, 4u);
            while (pos < n) {
                if (pos + 2u < n && s[pos] == '-' && s[pos + 1u] == '-' && s[pos + 2u] == '>') {
                    advance_pos(s, pos, n, line, col, 3u);
                    break;
                }
                advance_pos(s, pos, n, line, col, 1u);
            }
            continue;
        }

        // CDATA <![CDATA[ ... ]]>
        if (pos + 8u < n && s[pos + 1u] == '!' && s[pos + 2u] == '[' &&
            ieq(StringSpan{s + pos + 3u, 5u}, "cdata") && s[pos + 8u] == '[') {
            advance_pos(s, pos, n, line, col, 9u);
            const u32 cStart = pos;
            const u32 cLine = line;
            const u32 cCol = col;
            u32 cEnd = pos;
            while (pos < n) {
                if (pos + 2u < n && s[pos] == ']' && s[pos + 1u] == ']' && s[pos + 2u] == '>') {
                    cEnd = pos;
                    advance_pos(s, pos, n, line, col, 3u);
                    break;
                }
                advance_pos(s, pos, n, line, col, 1u);
                cEnd = pos;
            }
            if (cEnd > cStart) {
                const u32 tNode = ctx.alloc_dom_node(DOM_TEXT, StringSpan{s + cStart, cEnd - cStart}, cLine, cCol);
                ctx.dom_append(stack[depth - 1u], tNode);
            }
            continue;
        }

        // DOCTYPE / XML PI / Declaration (<! ... > or <? ... ?>)
        if (pos + 1u < n && (s[pos + 1u] == '!' || s[pos + 1u] == '?')) {
            advance_pos(s, pos, n, line, col, 2u);
            char q = 0;
            while (pos < n) {
                const char c = s[pos];
                if (q != 0) {
                    if (c == q) q = 0;
                } else {
                    if (c == '"' || c == '\'') q = c;
                    else if (c == '>') { advance_pos(s, pos, n, line, col, 1u); break; }
                }
                advance_pos(s, pos, n, line, col, 1u);
            }
            continue;
        }

        // Closing tag </tagName>
        if (pos + 1u < n && s[pos + 1u] == '/') {
            advance_pos(s, pos, n, line, col, 2u);
            while (pos < n && is_ws(s[pos])) advance_pos(s, pos, n, line, col, 1u);
            const u32 nmStart = pos;
            while (pos < n && is_tag_char(s[pos])) advance_pos(s, pos, n, line, col, 1u);
            const StringSpan closeTag{s + nmStart, pos - nmStart};
            while (pos < n && s[pos] != '>') advance_pos(s, pos, n, line, col, 1u);
            if (pos < n && s[pos] == '>') advance_pos(s, pos, n, line, col, 1u);

            if (!closeTag.empty() && depth > 1u) {
                // Find closest matching open ancestor on stack (resilient to unclosed intermediate tags!)
                u32 matchIdx = 0u;
                for (u32 d = depth - 1u; d >= 1u; --d) {
                    const u32 nid = stack[d];
                    const StringSpan openTag = ctx.str(ctx.domNodes[nid][1], ctx.domNodes[nid][2]);
                    if (LangCtx::span_iequals(openTag, closeTag)) {
                        matchIdx = d;
                        break;
                    }
                }
                if (matchIdx >= 1u) {
                    depth = matchIdx;
                }
            }
            continue;
        }

        // Stray '<' not followed by a valid tag start char -> emit as literal text!
        if (pos + 1u >= n || !is_tag_start(s[pos + 1u])) {
            const u32 tNode = ctx.alloc_dom_node(DOM_TEXT, StringSpan{s + pos, 1u}, line, col);
            ctx.dom_append(stack[depth - 1u], tNode);
            advance_pos(s, pos, n, line, col, 1u);
            continue;
        }

        // Opening tag <tagName ...>
        const u32 tagLine = line;
        const u32 tagCol = col;
        advance_pos(s, pos, n, line, col, 1u); // consume '<'
        const u32 nmStart = pos;
        while (pos < n && is_tag_char(s[pos])) advance_pos(s, pos, n, line, col, 1u);
        const StringSpan tagName{s + nmStart, pos - nmStart};

        const u32 elNode = ctx.alloc_dom_node(DOM_ELEMENT, tagName, tagLine, tagCol);
        const u32 parentId = stack[depth - 1u];
        ctx.dom_append(parentId, elNode);

        bool selfClosing = false;
        while (pos < n) {
            while (pos < n && is_ws(s[pos])) advance_pos(s, pos, n, line, col, 1u);
            if (pos >= n) break;
            if (s[pos] == '>') {
                advance_pos(s, pos, n, line, col, 1u);
                break;
            }
            if (s[pos] == '/' && pos + 1u < n && s[pos + 1u] == '>') {
                selfClosing = true;
                advance_pos(s, pos, n, line, col, 2u);
                break;
            }
            if (s[pos] == '/') {
                advance_pos(s, pos, n, line, col, 1u);
                continue;
            }
            // Attribute name
            const u32 aStart = pos;
            while (pos < n && is_attr_char(s[pos])) advance_pos(s, pos, n, line, col, 1u);
            const StringSpan attrName{s + aStart, pos - aStart};
            if (attrName.empty()) {
                advance_pos(s, pos, n, line, col, 1u);
                continue;
            }
            while (pos < n && is_ws(s[pos])) advance_pos(s, pos, n, line, col, 1u);
            StringSpan attrVal{"true", 4u};
            if (pos < n && s[pos] == '=') {
                advance_pos(s, pos, n, line, col, 1u);
                while (pos < n && is_ws(s[pos])) advance_pos(s, pos, n, line, col, 1u);
                if (pos < n && (s[pos] == '"' || s[pos] == '\'')) {
                    const char quote = s[pos];
                    advance_pos(s, pos, n, line, col, 1u);
                    const u32 vStart = pos;
                    while (pos < n && s[pos] != quote) advance_pos(s, pos, n, line, col, 1u);
                    u32 decLen = 0u;
                    attrVal = decode_entities(StringSpan{s + vStart, pos - vStart}, decodeScratch, decLen);
                    if (pos < n && s[pos] == quote) advance_pos(s, pos, n, line, col, 1u);
                } else {
                    const u32 vStart = pos;
                    while (pos < n && !is_ws(s[pos]) && s[pos] != '>' &&
                           !(s[pos] == '/' && pos + 1u < n && s[pos + 1u] == '>')) {
                        advance_pos(s, pos, n, line, col, 1u);
                    }
                    u32 decLen = 0u;
                    attrVal = decode_entities(StringSpan{s + vStart, pos - vStart}, decodeScratch, decLen);
                }
            }
            ctx.dom_set_attr_raw(elNode, attrName, attrVal, 0u);
        }

        if (selfClosing || is_void_tag(tagName)) {
            continue;
        }

        // Raw-text elements (<script>, <style>, <shader>, <textarea>, <title>, <xmp>)
        if (is_raw_text_tag(tagName)) {
            const u32 bodyStart = pos;
            const u32 bodyLine = line;
            const u32 bodyCol = col;
            u32 bodyEnd = pos;
            while (pos < n) {
                if (s[pos] == '<' && match_close_raw_tag(s, pos, n, tagName)) {
                    bodyEnd = pos;
                    advance_pos(s, pos, n, line, col, 2u + tagName.length);
                    while (pos < n && s[pos] != '>') advance_pos(s, pos, n, line, col, 1u);
                    if (pos < n && s[pos] == '>') advance_pos(s, pos, n, line, col, 1u);
                    break;
                }
                advance_pos(s, pos, n, line, col, 1u);
                bodyEnd = pos;
            }
            const StringSpan body{s + bodyStart, bodyEnd - bodyStart};
            if (!body.empty()) {
                const u32 tNode = ctx.alloc_dom_node(DOM_TEXT, body, bodyLine, bodyCol);
                ctx.dom_append(elNode, tNode);
                if (collectInlineBlocks) {
                    if (ieq(tagName, "style")) {
                        ctx.add_inline_block(0u, parentId, body, bodyLine, bodyCol);
                    } else if (ieq(tagName, "script")) {
                        ctx.add_inline_block(1u, parentId, body, bodyLine, bodyCol);
                    } else if (ieq(tagName, "shader")) {
                        ctx.add_inline_block(2u, parentId, body, bodyLine, bodyCol);
                    }
                }
            }
            continue;
        }

        // Push onto open element stack (bounded cleanly at HTML_MAX_DEPTH)
        if (depth < HTML_MAX_DEPTH) {
            stack[depth++] = elNode;
        }
    }

    return true;
}

} // namespace stockcut::lang
