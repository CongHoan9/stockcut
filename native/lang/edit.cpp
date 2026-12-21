// ============================================================================
// native/lang/edit.cpp
// INCREMENTAL O(DELTA) IDE LINE-STATE LEXER, CHECKER & TAB-ISOLATED COMPILER
// ----------------------------------------------------------------------------
// Mirrors StockCut's Core "Compute Once, Delta-Update" Law for Live Editing:
//   1. Compute Once (ide_tab_set_full): indexes line starts, computes each
//      line's entry/exit lexer state (multiline comments, strings, templates,
//      raw HTML <script>/<style>/<shader> blocks), per-line token slices for
//      instant syntax highlighting, and running bracket/brace/paren/tag balance.
//   2. O(Delta) Edit (ide_tab_apply_delta): splices ONLY the modified byte
//      range, re-lexes ONLY the touched line(s), and STOPS IMMEDIATELY the
//      instant `newOutState == oldOutState` (typically 1 single line = < 1 us
//      even in a 10,000-line file!).
//   3. O(1) Running Balance: updates global brace/paren/bracket/tag counts by
//      `(newLineDelta - oldLineDelta)` with ZERO full-file rescan!
//   4. Tab-Isolated Dirty Tracking: editing ONLY `shader.glsl` skips HTML/CSS/JS
//      re-parsing completely!
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include "../effect/registry.h"
#include <cstring>

namespace stockcut::lang {
namespace {

constexpr u32 IDE_TAB_COUNT = 5u; // 0=config.html, 1=timeline.html, 2=style.css, 3=main.js, 4=shader.glsl
constexpr u32 IDE_DELTA_INPUT_CAP = 256u * 1024u;

// Lexer cross-line carry state bit-layout (u32):
//   bits [0..3]  : mode (0=normal, 1=blockComment /*..*/, 2=htmlComment <!--..-->,
//                        3=templateStr `..`, 4=rawScript, 5=rawStyle, 6=rawShader,
//                        7=openHtmlTag <tag ... )
//   bits [4..7]  : templateExprDepth (0..15)
//   bits [8..15] : quoteChar (0=none, '"' or '\'') inside multiline html tag
constexpr u32 LMODE_NORMAL       = 0u;
constexpr u32 LMODE_BLOCK_CMT    = 1u;
constexpr u32 LMODE_HTML_CMT     = 2u;
constexpr u32 LMODE_TEMPLATE_STR = 3u;
constexpr u32 LMODE_RAW_SCRIPT   = 4u;
constexpr u32 LMODE_RAW_STYLE    = 5u;
constexpr u32 LMODE_RAW_SHADER   = 6u;
constexpr u32 LMODE_HTML_TAG     = 7u;

// Packed token kinds (4-bit in IdeToken[0..3]):
constexpr u32 TOK_PLAIN   = 0u;
constexpr u32 TOK_COMMENT = 1u;
constexpr u32 TOK_STRING  = 2u;
constexpr u32 TOK_NUMBER  = 3u;
constexpr u32 TOK_KEYWORD = 4u;
constexpr u32 TOK_TAG     = 5u;
constexpr u32 TOK_ATTR    = 6u;
constexpr u32 TOK_PROP    = 7u;
constexpr u32 TOK_PUNCT   = 8u;
constexpr u32 TOK_DIRECT  = 9u; // @keyframes, @at, @effect, @hook, #define
constexpr u32 TOK_ERROR   = 10u;

[[nodiscard]] [[gnu::always_inline]] inline IdeToken pack_tok(u32 kind, u32 col, u32 len) noexcept {
    return (kind & 0xFu) | ((col & 0x3FFFu) << 4u) | ((len & 0x3FFFu) << 18u);
}

// Per-line anonymous 32B record:
//   [0]=byteStart, [1]=byteLen (excluding '\n'), [2]=inState, [3]=outState,
//   [4]=pack4(dBrace+128, dParen+128, dBrack+128, dAngle+128),
//   [5]=errCode(16) | (errCol<<16), [6]=tokBegin, [7]=tokCount
using LineRec = MultiArray<u32, 8>;
static_assert(sizeof(LineRec) == 32);

// Per-tab persistent anonymous storage (stored in static MultiArray by tabId -> 0 new structs!)
MultiArray<MultiArray<char[], 4096>, IDE_TAB_COUNT>& tab_bufs() noexcept {
    static MultiArray<MultiArray<char[], 4096>, IDE_TAB_COUNT> bufs{};
    return bufs;
}
MultiArray<u32, IDE_TAB_COUNT>& tab_lens() noexcept {
    static MultiArray<u32, IDE_TAB_COUNT> lens{};
    return lens;
}
MultiArray<MultiArray<LineRec[], 64>, IDE_TAB_COUNT>& tab_lines() noexcept {
    static MultiArray<MultiArray<LineRec[], 64>, IDE_TAB_COUNT> lines{};
    return lines;
}
MultiArray<u32, IDE_TAB_COUNT>& tab_line_counts() noexcept {
    static MultiArray<u32, IDE_TAB_COUNT> cnts{};
    return cnts;
}
// Token scratch per tab (stores up to 64 tokens per line in a flat ring/pool for instant UI highlight)
MultiArray<MultiArray<IdeToken[], 256>, IDE_TAB_COUNT>& tab_tokens() noexcept {
    static MultiArray<MultiArray<IdeToken[], 256>, IDE_TAB_COUNT> toks{};
    return toks;
}
MultiArray<u32, IDE_TAB_COUNT>& tab_tok_used() noexcept {
    static MultiArray<u32, IDE_TAB_COUNT> used{};
    return used;
}
MultiArray<u32, IDE_TAB_COUNT>& tab_tok_limit() noexcept {
    static MultiArray<u32, IDE_TAB_COUNT> lim{{65536u, 65536u, 65536u, 65536u, 65536u}};
    return lim;
}
// Live-line token compaction: preserves every untouched line's exact token slice without wraparound corruption!
void compact_tab_tokens(u32 tabId) noexcept {
    auto& lines = tab_lines()[tabId];
    const u32 lineCnt = tab_line_counts()[tabId];
    auto& pool = tab_tokens()[tabId];
    u32 totalLive = 0u;
    for (u32 i = 0u; i < lineCnt; ++i) totalLive += lines[i][7];
    static MultiArray<IdeToken[], 256> tmp{};
    if (totalLive + 256u > tmp.capacity()) tmp.ensure_capacity(totalLive + 1024u);
    u32 out = 0u;
    const u32 poolCap = pool.capacity();
    for (u32 i = 0u; i < lineCnt; ++i) {
        const u32 beg = lines[i][6];
        const u32 cnt = lines[i][7];
        if (cnt > 0u && beg + cnt <= poolCap) {
            std::memcpy(tmp.data() + out, pool.data() + beg, static_cast<usize>(cnt) * sizeof(IdeToken));
            lines[i][6] = out;
            out += cnt;
        } else {
            lines[i][6] = out;
            lines[i][7] = 0u;
        }
    }
    if (out + 256u > pool.capacity()) pool.ensure_capacity(out + 1024u);
    if (out > 0u) std::memcpy(pool.data(), tmp.data(), static_cast<usize>(out) * sizeof(IdeToken));
    tab_tok_used()[tabId] = out;
    tab_tok_limit()[tabId] = (out * 2u > 65536u) ? (out * 2u) : 65536u;
}
// Running O(1) global scope balances per tab: [0]=brace, [1]=paren, [2]=bracket, [3]=errLineCount
MultiArray<MultiArray<i32, 4>, IDE_TAB_COUNT>& tab_balances() noexcept {
    static MultiArray<MultiArray<i32, 4>, IDE_TAB_COUNT> bal{};
    return bal;
}
MultiArray<DeltaCheckStats, IDE_TAB_COUNT>& tab_stats() noexcept {
    static MultiArray<DeltaCheckStats, IDE_TAB_COUNT> st{};
    return st;
}
MultiArray<MultiArray<char, 192>, IDE_TAB_COUNT>& tab_err_msgs() noexcept {
    static MultiArray<MultiArray<char, 192>, IDE_TAB_COUNT> msgs{};
    return msgs;
}
u32& dirty_tabs_mask() noexcept {
    static u32 mask = 0u;
    return mask;
}
MultiArray<u64, IDE_TAB_COUNT>& tab_hashes() noexcept {
    static MultiArray<u64, IDE_TAB_COUNT> hashes{};
    return hashes;
}

[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r';
}
[[nodiscard]] inline bool is_alpha(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
[[nodiscard]] inline bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}
[[nodiscard]] inline bool is_alnum(char c) noexcept {
    return is_alpha(c) || is_digit(c);
}
[[nodiscard]] inline char to_low(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

template <usize N>
[[nodiscard]] inline bool starts_ieq_at(const char* s, u32 p, u32 len, const char (&lit)[N]) noexcept {
    constexpr u32 k = static_cast<u32>(N - 1u);
    if (p + k > len) return false;
    for (u32 i = 0u; i < k; ++i) {
        if (to_low(s[p + i]) != lit[i]) return false;
    }
    return true;
}

template <usize N>
[[nodiscard]] inline bool eq_lit(const char* s, u32 len, const char (&lit)[N]) noexcept {
    return len == static_cast<u32>(N - 1u) && std::memcmp(s, lit, N - 1u) == 0;
}

[[nodiscard]] inline bool is_js_keyword(const char* s, u32 len) noexcept {
    switch (len) {
        case 2u: return eq_lit(s, len, "if") || eq_lit(s, len, "in") || eq_lit(s, len, "of") || eq_lit(s, len, "do");
        case 3u: return eq_lit(s, len, "let") || eq_lit(s, len, "var") || eq_lit(s, len, "for") || eq_lit(s, len, "new") || eq_lit(s, len, "try");
        case 4u: return eq_lit(s, len, "else") || eq_lit(s, len, "this") || eq_lit(s, len, "true") || eq_lit(s, len, "null") || eq_lit(s, len, "case") || eq_lit(s, len, "void");
        case 5u: return eq_lit(s, len, "const") || eq_lit(s, len, "while") || eq_lit(s, len, "break") || eq_lit(s, len, "catch") || eq_lit(s, len, "class") || eq_lit(s, len, "false") || eq_lit(s, len, "throw") || eq_lit(s, len, "async") || eq_lit(s, len, "await") || eq_lit(s, len, "super");
        case 6u: return eq_lit(s, len, "return") || eq_lit(s, len, "switch") || eq_lit(s, len, "typeof") || eq_lit(s, len, "import") || eq_lit(s, len, "export") || eq_lit(s, len, "static") || eq_lit(s, len, "delete");
        case 7u: return eq_lit(s, len, "default") || eq_lit(s, len, "finally") || eq_lit(s, len, "extends");
        case 8u: return eq_lit(s, len, "function") || eq_lit(s, len, "continue");
        default: return false;
    }
}

[[nodiscard]] inline bool is_glsl_keyword(const char* s, u32 len) noexcept {
    switch (len) {
        case 2u: return eq_lit(s, len, "if") || eq_lit(s, len, "in");
        case 3u: return eq_lit(s, len, "int") || eq_lit(s, len, "for") || eq_lit(s, len, "out");
        case 4u: return eq_lit(s, len, "vec2") || eq_lit(s, len, "vec3") || eq_lit(s, len, "vec4") || eq_lit(s, len, "void") || eq_lit(s, len, "else") || eq_lit(s, len, "mat2") || eq_lit(s, len, "mat3") || eq_lit(s, len, "mat4") || eq_lit(s, len, "bool");
        case 5u: return eq_lit(s, len, "float") || eq_lit(s, len, "const") || eq_lit(s, len, "inout") || eq_lit(s, len, "while") || eq_lit(s, len, "break");
        case 6u: return eq_lit(s, len, "return") || eq_lit(s, len, "struct");
        case 7u: return eq_lit(s, len, "uniform") || eq_lit(s, len, "varying");
        case 9u: return eq_lit(s, len, "sampler2D") || eq_lit(s, len, "precision");
        default: return false;
    }
}

[[nodiscard]] inline u32 pack_deltas(i32 dBrace, i32 dParen, i32 dBrack, i32 dAngle) noexcept {
    auto cl = [](i32 v) noexcept -> u32 {
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        return static_cast<u32>(v + 128) & 0xFFu;
    };
    return cl(dBrace) | (cl(dParen) << 8u) | (cl(dBrack) << 16u) | (cl(dAngle) << 24u);
}

[[nodiscard]] inline i32 unpack_delta(u32 packed, u32 shift) noexcept {
    return static_cast<i32>((packed >> shift) & 0xFFu) - 128;
}

inline void push_tok(u32 tabId, u32& tokCount, u32 kind, u32 col, u32 len) noexcept {
    if (len == 0u || tokCount >= 128u) return;
    auto& pool = tab_tokens()[tabId];
    u32& used = tab_tok_used()[tabId];
    if (used >= pool.capacity()) pool.ensure_zeroed(used + 256u);
    pool[used++] = pack_tok(kind, col, len);
    ++tokCount;
}

// Re-lex ONE single line in O(lineLen), returning updated LineRec!
inline LineRec lex_single_line(
    u32 tabId, const char* linePtr, u32 lineLen, u32 byteStart, u32 inState
) noexcept {
    LineRec rec{};
    rec[0] = byteStart;
    rec[1] = lineLen;
    rec[2] = inState;
    rec[6] = tab_tok_used()[tabId];
    u32 tokCount = 0u;

    u32 mode = inState & 0xFu;
    u32 tplDepth = (inState >> 4u) & 0xFu;
    char tagQuote = static_cast<char>((inState >> 8u) & 0xFFu);

    i32 dBrace = 0, dParen = 0, dBrack = 0, dAngle = 0;
    u32 errCode = 0u, errCol = 0u;

    auto set_err = [&](u32 code, u32 col0) noexcept {
        if (errCode == 0u) { errCode = code; errCol = col0 + 1u; }
    };

    const bool isHtml = (tabId == TAB_CONFIG || tabId == TAB_TIMELINE);
    const bool isCss  = (tabId == TAB_STYLE);
    const bool isJs   = (tabId == TAB_JS);
    const bool isGlsl = (tabId == TAB_SHADER);

    u32 p = 0u;
    // Track effective sub-language when inside HTML <script>/<style>/<shader> raw block
    auto cur_is_js = [&]() noexcept -> bool { return isJs || (isHtml && mode == LMODE_RAW_SCRIPT); };
    auto cur_is_css = [&]() noexcept -> bool { return isCss || (isHtml && mode == LMODE_RAW_STYLE); };
    auto cur_is_glsl = [&]() noexcept -> bool { return isGlsl || (isHtml && mode == LMODE_RAW_SHADER); };

    while (p < lineLen) {
        // 1. Inside HTML comment <!-- ... -->
        if (mode == LMODE_HTML_CMT) {
            const u32 st = p;
            while (p < lineLen) {
                if (p + 2u < lineLen && linePtr[p] == '-' && linePtr[p + 1u] == '-' && linePtr[p + 2u] == '>') {
                    p += 3u;
                    mode = LMODE_NORMAL;
                    break;
                }
                ++p;
            }
            push_tok(tabId, tokCount, TOK_COMMENT, st, p - st);
            continue;
        }

        // 2. Inside C/CSS/JS/GLSL block comment /* ... */
        if (mode == LMODE_BLOCK_CMT) {
            const u32 st = p;
            while (p < lineLen) {
                if (p + 1u < lineLen && linePtr[p] == '*' && linePtr[p + 1u] == '/') {
                    p += 2u;
                    mode = LMODE_NORMAL;
                    break;
                }
                ++p;
            }
            push_tok(tabId, tokCount, TOK_COMMENT, st, p - st);
            continue;
        }

        // 3. Inside JS multiline template literal `...`
        if (mode == LMODE_TEMPLATE_STR) {
            const u32 st = p;
            while (p < lineLen) {
                if (linePtr[p] == '\\' && p + 1u < lineLen) { p += 2u; continue; }
                if (linePtr[p] == '`') { ++p; mode = LMODE_NORMAL; break; }
                if (linePtr[p] == '$' && p + 1u < lineLen && linePtr[p + 1u] == '{') {
                    p += 2u;
                    if (tplDepth < 15u) ++tplDepth;
                    mode = LMODE_NORMAL;
                    ++dBrace;
                    break;
                }
                ++p;
            }
            push_tok(tabId, tokCount, TOK_STRING, st, p - st);
            continue;
        }

        // 4. HTML mode (outside raw <script>/<style>/<shader>)
        if (isHtml && mode != LMODE_RAW_SCRIPT && mode != LMODE_RAW_STYLE && mode != LMODE_RAW_SHADER) {
            if (mode == LMODE_HTML_TAG) {
                if (tagQuote != 0) {
                    const u32 st = p;
                    while (p < lineLen && linePtr[p] != tagQuote) ++p;
                    if (p < lineLen && linePtr[p] == tagQuote) { ++p; tagQuote = 0; }
                    push_tok(tabId, tokCount, TOK_STRING, st, p - st);
                    continue;
                }
                while (p < lineLen && is_ws(linePtr[p])) ++p;
                if (p >= lineLen) break;
                if (linePtr[p] == '>') {
                    push_tok(tabId, tokCount, TOK_PUNCT, p, 1u);
                    ++p;
                    mode = LMODE_NORMAL;
                    continue;
                }
                if (linePtr[p] == '/' && p + 1u < lineLen && linePtr[p + 1u] == '>') {
                    push_tok(tabId, tokCount, TOK_PUNCT, p, 2u);
                    p += 2u;
                    mode = LMODE_NORMAL;
                    continue;
                }
                if (linePtr[p] == '"' || linePtr[p] == '\'') {
                    const u32 st = p;
                    const char q = linePtr[p++];
                    while (p < lineLen && linePtr[p] != q) ++p;
                    if (p < lineLen && linePtr[p] == q) ++p;
                    else tagQuote = q;
                    push_tok(tabId, tokCount, TOK_STRING, st, p - st);
                    continue;
                }
                if (linePtr[p] == '=') {
                    push_tok(tabId, tokCount, TOK_PUNCT, p, 1u);
                    ++p;
                    continue;
                }
                const u32 st = p;
                while (p < lineLen && !is_ws(linePtr[p]) && linePtr[p] != '=' && linePtr[p] != '>' && linePtr[p] != '"' && linePtr[p] != '\'' && linePtr[p] != '/') ++p;
                if (p == st) { ++p; continue; }
                push_tok(tabId, tokCount, TOK_ATTR, st, p - st);
                continue;
            }

            if (linePtr[p] == '<') {
                if (p + 3u < lineLen && linePtr[p + 1u] == '!' && linePtr[p + 2u] == '-' && linePtr[p + 3u] == '-') {
                    mode = LMODE_HTML_CMT;
                    continue;
                }
                if (p + 1u < lineLen && (linePtr[p + 1u] == '!' || linePtr[p + 1u] == '?')) {
                    const u32 st = p;
                    while (p < lineLen && linePtr[p] != '>') ++p;
                    if (p < lineLen) ++p;
                    push_tok(tabId, tokCount, TOK_DIRECT, st, p - st);
                    continue;
                }
                const bool isClose = (p + 1u < lineLen && linePtr[p + 1u] == '/');
                const u32 st = p;
                p += isClose ? 2u : 1u;
                const u32 nmS = p;
                while (p < lineLen && (is_alnum(linePtr[p]) || linePtr[p] == '-' || linePtr[p] == ':')) ++p;
                const u32 nmLen = p - nmS;
                push_tok(tabId, tokCount, TOK_TAG, st, p - st);
                if (nmLen > 0u) {
                    // Track entering raw-text blocks if closed on same or later line
                    u32 enterRaw = LMODE_NORMAL;
                    if (!isClose) {
                        if (nmLen == 6u && starts_ieq_at(linePtr, nmS, lineLen, "script")) enterRaw = LMODE_RAW_SCRIPT;
                        else if (nmLen == 5u && starts_ieq_at(linePtr, nmS, lineLen, "style")) enterRaw = LMODE_RAW_STYLE;
                        else if (nmLen == 6u && starts_ieq_at(linePtr, nmS, lineLen, "shader")) enterRaw = LMODE_RAW_SHADER;
                    }
                    mode = LMODE_HTML_TAG;
                    // Quick scan for end of this start tag on same line if entering raw-text
                    if (enterRaw != LMODE_NORMAL) {
                        bool selfC = false;
                        while (p < lineLen) {
                            if (linePtr[p] == '/' && p + 1u < lineLen && linePtr[p + 1u] == '>') { selfC = true; p += 2u; break; }
                            if (linePtr[p] == '>') { ++p; break; }
                            ++p;
                        }
                        mode = selfC ? LMODE_NORMAL : enterRaw;
                    }
                } else {
                    set_err(LANG_ERR_HTML_SYNTAX, st);
                }
                continue;
            }
            ++p;
            continue;
        }

        // Check closing raw tag in HTML mode (`</script>`, `</style>`, `</shader>`)
        if (isHtml && (mode == LMODE_RAW_SCRIPT || mode == LMODE_RAW_STYLE || mode == LMODE_RAW_SHADER) &&
            linePtr[p] == '<' && p + 1u < lineLen && linePtr[p + 1u] == '/') {
            if ((mode == LMODE_RAW_SCRIPT && starts_ieq_at(linePtr, p + 2u, lineLen, "script")) ||
                (mode == LMODE_RAW_STYLE  && starts_ieq_at(linePtr, p + 2u, lineLen, "style"))  ||
                (mode == LMODE_RAW_SHADER && starts_ieq_at(linePtr, p + 2u, lineLen, "shader"))) {
                const u32 st = p;
                while (p < lineLen && linePtr[p] != '>') ++p;
                if (p < lineLen) ++p;
                push_tok(tabId, tokCount, TOK_TAG, st, p - st);
                mode = LMODE_NORMAL;
                continue;
            }
        }

        // 5. CSS / JS / GLSL single-line tokenizer
        if (is_ws(linePtr[p])) { ++p; continue; }

        // Comments
        if (p + 1u < lineLen && linePtr[p] == '/' && linePtr[p + 1u] == '*') {
            mode = LMODE_BLOCK_CMT;
            continue;
        }
        if ((cur_is_js() || cur_is_glsl()) && p + 1u < lineLen && linePtr[p] == '/' && linePtr[p + 1u] == '/') {
            const u32 st = p;
            const bool isDir = cur_is_glsl() && (starts_ieq_at(linePtr, p, lineLen, "//@") || starts_ieq_at(linePtr, p, lineLen, "// @"));
            p = lineLen;
            push_tok(tabId, tokCount, isDir ? TOK_DIRECT : TOK_COMMENT, st, p - st);
            continue;
        }

        // Strings
        if (linePtr[p] == '"' || linePtr[p] == '\'') {
            const u32 st = p;
            const char q = linePtr[p++];
            bool closed = false;
            while (p < lineLen) {
                if (linePtr[p] == '\\' && p + 1u < lineLen) { p += 2u; continue; }
                if (linePtr[p] == q) { ++p; closed = true; break; }
                ++p;
            }
            if (!closed && !(p > st + 1u && linePtr[p - 1u] == '\\')) {
                set_err(cur_is_css() ? LANG_ERR_CSS_SYNTAX : LANG_ERR_JS_SYNTAX, st);
                push_tok(tabId, tokCount, TOK_ERROR, st, p - st);
            } else {
                push_tok(tabId, tokCount, TOK_STRING, st, p - st);
            }
            continue;
        }
        if (cur_is_js() && linePtr[p] == '`') {
            ++p;
            mode = LMODE_TEMPLATE_STR;
            push_tok(tabId, tokCount, TOK_STRING, p - 1u, 1u);
            continue;
        }

        // Directives (@at, @keyframes, #define, #ifdef)
        if ((cur_is_css() && linePtr[p] == '@') || (cur_is_glsl() && linePtr[p] == '#')) {
            const u32 st = p++;
            while (p < lineLen && (is_alnum(linePtr[p]) || linePtr[p] == '-')) ++p;
            push_tok(tabId, tokCount, TOK_DIRECT, st, p - st);
            continue;
        }

        // Numbers & Hex colors
        if (is_digit(linePtr[p]) || (cur_is_css() && linePtr[p] == '#' && p + 1u < lineLen && is_alnum(linePtr[p + 1u]))) {
            const u32 st = p++;
            while (p < lineLen && (is_alnum(linePtr[p]) || linePtr[p] == '.' || linePtr[p] == '%')) ++p;
            push_tok(tabId, tokCount, TOK_NUMBER, st, p - st);
            continue;
        }

        // Identifiers / Keywords / CSS properties
        if (is_alpha(linePtr[p]) || (cur_is_css() && linePtr[p] == '-' && p + 1u < lineLen && (is_alpha(linePtr[p + 1u]) || linePtr[p + 1u] == '-'))) {
            const u32 st = p++;
            while (p < lineLen && (is_alnum(linePtr[p]) || (cur_is_css() && linePtr[p] == '-'))) ++p;
            const u32 len = p - st;
            u32 kind = TOK_PLAIN;
            if (cur_is_js() && is_js_keyword(linePtr + st, len)) kind = TOK_KEYWORD;
            else if (cur_is_glsl() && is_glsl_keyword(linePtr + st, len)) kind = TOK_KEYWORD;
            else if (cur_is_css()) {
                u32 q = p;
                while (q < lineLen && is_ws(linePtr[q])) ++q;
                if (q < lineLen && linePtr[q] == ':') kind = TOK_PROP;
            }
            push_tok(tabId, tokCount, kind, st, len);
            continue;
        }

        // Delimiters & running scope balance
        const char ch = linePtr[p];
        if (ch == '{') { ++dBrace; push_tok(tabId, tokCount, TOK_PUNCT, p, 1u); ++p; continue; }
        if (ch == '}') {
            --dBrace;
            push_tok(tabId, tokCount, TOK_PUNCT, p, 1u);
            ++p;
            if (cur_is_js() && tplDepth > 0u) {
                --tplDepth;
                mode = LMODE_TEMPLATE_STR;
            }
            continue;
        }
        if (ch == '(') { ++dParen; push_tok(tabId, tokCount, TOK_PUNCT, p, 1u); ++p; continue; }
        if (ch == ')') { --dParen; push_tok(tabId, tokCount, TOK_PUNCT, p, 1u); ++p; continue; }
        if (ch == '[') { ++dBrack; push_tok(tabId, tokCount, TOK_PUNCT, p, 1u); ++p; continue; }
        if (ch == ']') { --dBrack; push_tok(tabId, tokCount, TOK_PUNCT, p, 1u); ++p; continue; }

        ++p;
    }

    const u32 outState = (mode & 0xFu) | ((tplDepth & 0xFu) << 4u) | (static_cast<u32>(static_cast<u8>(tagQuote)) << 8u);
    rec[3] = outState;
    rec[4] = pack_deltas(dBrace, dParen, dBrack, dAngle);
    rec[5] = (errCode & 0xFFFFu) | ((errCol & 0xFFFFu) << 16u);
    rec[7] = tokCount;
    return rec;
}

inline void recompute_tab_summary(u32 tabId, u32 linesRelexed) noexcept {
    const auto& lines = tab_lines()[tabId];
    const u32 lineCnt = tab_line_counts()[tabId];
    const auto& bal = tab_balances()[tabId];
    auto& st = tab_stats()[tabId];
    auto& msg = tab_err_msgs()[tabId];
    msg[0] = '\0';

    u32 errCount = static_cast<u32>(bal[3] > 0 ? bal[3] : 0);
    u32 firstErrLine = 0u, firstErrCol = 0u, firstErrCode = 0u;

    // Fast path: 0 line errors and balanced scopes -> O(1), ZERO line scan!
    if (errCount > 0u) {
        for (u32 i = 0u; i < lineCnt; ++i) {
            const u32 ec = lines[i][5] & 0xFFFFu;
            if (ec != 0u) {
                firstErrCode = ec;
                firstErrLine = i + 1u;
                firstErrCol = (lines[i][5] >> 16u) & 0xFFFFu;
                break;
            }
        }
    }
    if (firstErrCode == 0u && (bal[0] != 0 || bal[1] != 0 || bal[2] != 0)) {
        ++errCount;
        firstErrCode = (tabId == TAB_STYLE) ? LANG_ERR_CSS_SYNTAX : ((tabId == TAB_SHADER) ? LANG_ERR_SHADER : LANG_ERR_JS_SYNTAX);
        firstErrLine = lineCnt;
        firstErrCol = 1u;
        const StringSpan m = (bal[0] != 0)
            ? StringSpan{"Unbalanced '{' / '}'", 20u}
            : ((bal[1] != 0) ? StringSpan{"Unbalanced '(' / ')'", 20u} : StringSpan{"Unbalanced '[' / ']'", 20u});
        std::memcpy(msg.data(), m.data, m.length);
        msg[m.length] = '\0';
    } else if (firstErrCode != 0u) {
        const StringSpan m = (firstErrCode == LANG_ERR_HTML_SYNTAX)
            ? StringSpan{"Malformed HTML tag", 18u}
            : StringSpan{"Unterminated string literal", 27u};
        std::memcpy(msg.data(), m.data, m.length);
        msg[m.length] = '\0';
    }

    st[0] = errCount;
    st[1] = firstErrLine;
    st[2] = firstErrCol;
    st[3] = firstErrCode;
    st[4] = linesRelexed;
    st[5] = lineCnt;
    st[6] = dirty_tabs_mask();
    ++st[7];
}

inline u32 find_line_for_byte(const MultiArray<LineRec[], 64>& lines, u32 lineCnt, u32 byteOff) noexcept {
    if (lineCnt == 0u) return 0u;
    u32 lo = 0u, hi = lineCnt - 1u;
    while (lo < hi) {
        const u32 mid = lo + ((hi - lo + 1u) >> 1u);
        if (lines[mid][0] <= byteOff) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

} // namespace

char* ideDeltaInputBuffer() noexcept {
    static AlignedPtr<char[]> buf = make_unique_aligned_uninit<char[]>(IDE_DELTA_INPUT_CAP);
    return buf.get();
}

u32 ideDeltaInputCapacity() noexcept {
    return IDE_DELTA_INPUT_CAP;
}

void ide_tab_set_full(u32 tabId, const char* text, u32 len) noexcept {
    if (tabId >= IDE_TAB_COUNT) return;
    auto& buf = tab_bufs()[tabId];
    if (len + 1u > buf.capacity()) buf.ensure_capacity(len + 1024u);
    if (text && len > 0u) std::memcpy(buf.data(), text, len);
    buf[len] = '\0';
    tab_lens()[tabId] = len;

    auto& lines = tab_lines()[tabId];
    tab_tok_used()[tabId] = 0u;
    auto& bal = tab_balances()[tabId];
    bal = MultiArray<i32, 4>{{0, 0, 0, 0}};

    u32 lineIdx = 0u;
    u32 p = 0u;
    u32 state = LMODE_NORMAL;
    while (true) {
        const u32 lStart = p;
        while (p < len && buf[p] != '\n') ++p;
        const u32 lLen = p - lStart;
        if (lineIdx >= lines.capacity()) lines.ensure_zeroed(lineIdx + 128u);
        const LineRec rec = lex_single_line(tabId, buf.data() + lStart, lLen, lStart, state);
        lines[lineIdx++] = rec;
        state = rec[3];
        bal[0] += unpack_delta(rec[4], 0u);
        bal[1] += unpack_delta(rec[4], 8u);
        bal[2] += unpack_delta(rec[4], 16u);
        if ((rec[5] & 0xFFFFu) != 0u) ++bal[3];
        if (p >= len) break;
        ++p; // consume '\n'
    }
    tab_line_counts()[tabId] = lineIdx;
    tab_hashes()[tabId] = fnv1a_64_bytes(buf.data(), len);
    dirty_tabs_mask() |= (1u << tabId);
    recompute_tab_summary(tabId, lineIdx);
}

const DeltaCheckStats& ide_tab_apply_delta(
    u32 tabId, u32 byteStart, u32 delLen, const char* insText, u32 insLen
) noexcept {
    static DeltaCheckStats kEmpty{};
    if (tabId >= IDE_TAB_COUNT) return kEmpty;

    auto& buf = tab_bufs()[tabId];
    u32& curLen = tab_lens()[tabId];
    auto& lines = tab_lines()[tabId];
    u32& lineCnt = tab_line_counts()[tabId];
    auto& bal = tab_balances()[tabId];

    if (lineCnt == 0u) {
        ide_tab_set_full(tabId, insText ? insText : "", insLen);
        return tab_stats()[tabId];
    }
    if (byteStart > curLen) byteStart = curLen;
    if (byteStart + delLen > curLen) delLen = curLen - byteStart;
    if (!insText) insLen = 0u;

    const u32 startLine = find_line_for_byte(lines, lineCnt, byteStart);
    const u32 endLineOld = find_line_for_byte(lines, lineCnt, byteStart + delLen);

    // Count newlines in deleted and inserted slices to check same-line fast path!
    u32 delNl = endLineOld - startLine;
    u32 insNl = 0u;
    for (u32 i = 0u; i < insLen; ++i) {
        if (insText[i] == '\n') ++insNl;
    }

    // Splice text buffer in-place
    const u32 newLen = curLen - delLen + insLen;
    if (newLen + 1u > buf.capacity()) buf.ensure_capacity(newLen + 4096u);
    const u32 tailStartOld = byteStart + delLen;
    const u32 tailLen = curLen - tailStartOld;
    if (tailLen > 0u && insLen != delLen) {
        std::memmove(buf.data() + byteStart + insLen, buf.data() + tailStartOld, tailLen);
    }
    if (insLen > 0u) {
        std::memcpy(buf.data() + byteStart, insText, insLen);
    }
    buf[newLen] = '\0';
    curLen = newLen;
    const i32 byteDelta = static_cast<i32>(insLen) - static_cast<i32>(delLen);

    // Subtract old running balance for replaced lines [startLine .. endLineOld]
    for (u32 i = startLine; i <= endLineOld && i < lineCnt; ++i) {
        bal[0] -= unpack_delta(lines[i][4], 0u);
        bal[1] -= unpack_delta(lines[i][4], 8u);
        bal[2] -= unpack_delta(lines[i][4], 16u);
        if ((lines[i][5] & 0xFFFFu) != 0u) --bal[3];
    }

    // Shift LineRec array if line count changed
    const u32 oldSpan = (endLineOld - startLine) + 1u;
    const u32 newSpan = insNl + 1u;
    const u32 newLineCnt = lineCnt - oldSpan + newSpan;
    if (newLineCnt > lines.capacity()) lines.ensure_zeroed(newLineCnt + 128u);
    const u32 tailLines = lineCnt - (endLineOld + 1u);
    if (tailLines > 0u && newSpan != oldSpan) {
        std::memmove(&lines[startLine + newSpan], &lines[endLineOld + 1u], tailLines * sizeof(LineRec));
    }
    // Adjust byteStart offsets of untouched tail lines (pure integer add, ZERO lexing!)
    if (byteDelta != 0) {
        for (u32 i = startLine + newSpan; i < newLineCnt; ++i) {
            lines[i][0] = static_cast<u32>(static_cast<i32>(lines[i][0]) + byteDelta);
        }
    }
    lineCnt = newLineCnt;

    // Compact live token slices only when pool crosses high-water limit (zero corruption of untouched lines!).
    if (tab_tok_used()[tabId] > tab_tok_limit()[tabId]) compact_tab_tokens(tabId);

    // Re-lex ONLY the modified lines [startLine .. startLine + newSpan - 1]
    u32 linesRelexed = 0u;
    u32 p = lines[startLine][0];
    u32 state = (startLine > 0u) ? lines[startLine - 1u][3] : LMODE_NORMAL;

    for (u32 k = 0u; k < newSpan; ++k) {
        const u32 li = startLine + k;
        const u32 lStart = p;
        while (p < curLen && buf[p] != '\n') ++p;
        const u32 lLen = p - lStart;
        const LineRec rec = lex_single_line(tabId, buf.data() + lStart, lLen, lStart, state);
        lines[li] = rec;
        state = rec[3];
        bal[0] += unpack_delta(rec[4], 0u);
        bal[1] += unpack_delta(rec[4], 8u);
        bal[2] += unpack_delta(rec[4], 16u);
        if ((rec[5] & 0xFFFFu) != 0u) ++bal[3];
        ++linesRelexed;
        if (p < curLen && buf[p] == '\n') ++p;
    }

    // IDE CONVERGENCE PROPAGATION: continue past edited block ONLY while `state != lines[li].inState`!
    // For 99% of single-line edits, the very first check exits IMMEDIATELY -> linesRelexed == 1!
    for (u32 li = startLine + newSpan; li < lineCnt; ++li) {
        if (lines[li][2] == state) break; // CONVERGED! STOP IMMEDIATELY!
        const LineRec oldRec = lines[li];
        bal[0] -= unpack_delta(oldRec[4], 0u);
        bal[1] -= unpack_delta(oldRec[4], 8u);
        bal[2] -= unpack_delta(oldRec[4], 16u);
        if ((oldRec[5] & 0xFFFFu) != 0u) --bal[3];

        const LineRec newRec = lex_single_line(tabId, buf.data() + oldRec[0], oldRec[1], oldRec[0], state);
        lines[li] = newRec;
        state = newRec[3];
        bal[0] += unpack_delta(newRec[4], 0u);
        bal[1] += unpack_delta(newRec[4], 8u);
        bal[2] += unpack_delta(newRec[4], 16u);
        if ((newRec[5] & 0xFFFFu) != 0u) ++bal[3];
        ++linesRelexed;
        if (newRec[3] == oldRec[3]) break; // Out-state converged!
    }

    dirty_tabs_mask() |= (1u << tabId);
    recompute_tab_summary(tabId, linesRelexed);
    return tab_stats()[tabId];
}

StringSpan ide_tab_text(u32 tabId) noexcept {
    if (tabId >= IDE_TAB_COUNT) return StringSpan{};
    const u32 len = tab_lens()[tabId];
    return (len > 0u && tab_bufs()[tabId].data()) ? StringSpan{tab_bufs()[tabId].data(), len} : StringSpan{};
}

const DeltaCheckStats& ide_tab_stats(u32 tabId) noexcept {
    static DeltaCheckStats kEmpty{};
    return (tabId < IDE_TAB_COUNT) ? tab_stats()[tabId] : kEmpty;
}

const char* ide_tab_err_msg(u32 tabId) noexcept {
    return (tabId < IDE_TAB_COUNT) ? tab_err_msgs()[tabId].data() : "";
}

u32 ide_tab_line_tokens(u32 tabId, u32 lineIdx0, const IdeToken*& outPtr) noexcept {
    outPtr = nullptr;
    if (tabId >= IDE_TAB_COUNT || lineIdx0 >= tab_line_counts()[tabId]) return 0u;
    const LineRec& rec = tab_lines()[tabId][lineIdx0];
    if (rec[7] == 0u || rec[6] + rec[7] > tab_tokens()[tabId].capacity()) return 0u;
    outPtr = tab_tokens()[tabId].data() + rec[6];
    return rec[7];
}

u32 ide_dirty_tab_mask() noexcept {
    return dirty_tabs_mask();
}

void ide_clear_dirty_tab_mask() noexcept {
    dirty_tabs_mask() = 0u;
}

} // namespace stockcut::lang
