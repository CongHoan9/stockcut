// ============================================================================
// native/lang/js_lang.cpp
// FULL ES2023 LEXER/PARSER + OMNIPOTENT COMPILE-TIME DOM/STYLE EVALUATOR
// + C++ VM BYTECODE LOWERER (ZERO JS RUNTIME IN 60 FPS HOT PATH!)
// ----------------------------------------------------------------------------
// 1. parse_js_syntax_only(): full ES2023 recursive-descent parser (handles
//    arbitrary real-world JS files: ES modules, classes, private #fields,
//    async/await, generators, regex literals, template literals, destructuring,
//    optional chaining, nullish coalescing, spread, BigInt, ASI, etc.).
// 2. eval_js_on_dom(): bounded deterministic Cold-Path evaluator operating
//    directly on LangCtx's DomTree & CssSheet:
//    - Full DOM API (querySelector/All, createElement, append/prepend/remove/
//      insertBefore/cloneNode, innerHTML, textContent, classList, dataset)
//    - Omnipotent el.style.<anyProp> (camelCase -> kebab-case, !important)
//    - Lyric & per-character styling: <span>, el.splitChars(), el.chars,
//      el.splitWords(), el.words, el.addText(), [...str] UTF-8 graphemes!
//    - el.animate() -> KfArena tracks; el.onFrame/onEval/onEvalUnit/onAdd ->
//      lowered from JS AST to C++ vm::VM SIMD128 bytecode; at(t0,t1,fn) -> @at!
// - Zero new structs (Law Q8), zero std::strlen/strcmp/strstr (Law Q12).
// ============================================================================
#include "internal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>

namespace stockcut::lang {
namespace {

constexpr u32 JS_MAX_DEPTH = 96u;
constexpr u32 JS_MAX_STEPS = 250000u;

// ── Token Kinds ──────────────────────────────────────────────────────────────
enum TokKind : u8 {
    TK_EOF = 0u, TK_IDENT, TK_NUM, TK_STR, TK_TPL_FULL, TK_TPL_HEAD, TK_TPL_MID, TK_TPL_TAIL, TK_REGEX,
    // Punctuators
    TK_LPAREN, TK_RPAREN, TK_LBRACE, TK_RBRACE, TK_LBRACK, TK_RBRACK,
    TK_SEMI, TK_COMMA, TK_DOT, TK_ELLIPSIS, TK_COLON, TK_QMARK, TK_QDOT, TK_QQ, TK_ARROW,
    TK_PLUS, TK_MINUS, TK_STAR, TK_STARSTAR, TK_SLASH, TK_PERCENT,
    TK_PLUSPLUS, TK_MINUSMINUS, TK_BANG, TK_TILDE,
    TK_LT, TK_LE, TK_GT, TK_GE, TK_EQEQ, TK_NEQ, TK_EQEQEQ, TK_NEQEQ,
    TK_SHL, TK_SHR, TK_USHR, TK_AMP, TK_PIPE, TK_CARET, TK_AND, TK_OR,
    TK_ASSIGN, TK_PLUS_EQ, TK_MINUS_EQ, TK_STAR_EQ, TK_SLASH_EQ, TK_MOD_EQ,
    TK_STARSTAR_EQ, TK_SHL_EQ, TK_SHR_EQ, TK_USHR_EQ, TK_AMP_EQ, TK_PIPE_EQ, TK_CARET_EQ,
    TK_AND_EQ, TK_OR_EQ, TK_QQ_EQ,
    // Keywords
    TK_VAR, TK_LET, TK_CONST, TK_FUNCTION, TK_RETURN, TK_IF, TK_ELSE,
    TK_FOR, TK_WHILE, TK_DO, TK_SWITCH, TK_CASE, TK_DEFAULT, TK_BREAK, TK_CONTINUE,
    TK_TRY, TK_CATCH, TK_FINALLY, TK_THROW, TK_NEW, TK_THIS, TK_SUPER,
    TK_CLASS, TK_EXTENDS, TK_IMPORT, TK_EXPORT, TK_TRUE, TK_FALSE, TK_NULL,
    TK_TYPEOF, TK_VOID, TK_DELETE, TK_IN, TK_INSTANCEOF, TK_AWAIT, TK_YIELD,
    TK_DEBUGGER, TK_WITH
};

// Anonymous 16B JsTok: [0]=kind | (flags<<8) [bit0=precededByNewline], [1]=off, [2]=len, [3]=(line<<12)|col
using JsTok = MultiArray<u32, 4>;

// ── AST Node Kinds ───────────────────────────────────────────────────────────
enum AstKind : u8 {
    AST_NOP = 0u, AST_PROGRAM, AST_BLOCK, AST_VAR_DECL, AST_EXPR_STMT,
    AST_IF, AST_FOR, AST_FOR_OF, AST_FOR_IN, AST_WHILE, AST_DO_WHILE,
    AST_SWITCH, AST_CASE, AST_BREAK, AST_CONTINUE, AST_RETURN, AST_THROW, AST_TRY,
    AST_FN_DECL, AST_CLASS, AST_IMPORT, AST_EXPORT, AST_LABELED,
    // Expressions
    AST_NUM, AST_STR, AST_BOOL, AST_NULL, AST_THIS, AST_IDENT, AST_REGEX,
    AST_TPL, AST_ARRAY, AST_OBJECT, AST_PROP, AST_SPREAD,
    AST_UNARY, AST_UPDATE, AST_BINARY, AST_LOGICAL, AST_ASSIGN, AST_COND,
    AST_MEMBER, AST_INDEX, AST_CALL, AST_NEW, AST_FN_EXPR, AST_SEQ,
    AST_PAT_ARR, AST_PAT_OBJ, AST_PAT_DEFAULT, AST_PAT_REST
};

// Anonymous 24B JsNode: [0]=kind(8) | (op<<8) | (flags<<16), [1]=a, [2]=b, [3]=c, [4]=d, [5]=lineCol
using JsNode = MultiArray<u32, 6>;
// Anonymous 8B list link: [0]=nodeId, [1]=next
using JsLink = MultiArray<u32, 2>;

// ── Runtime Value Representation (Anonymous 16B MultiArray<u32, 4>) ──────────
enum ValKind : u8 {
    JV_UNDEF = 0u, JV_NULL, JV_BOOL, JV_NUM, JV_STR,
    JV_ARR, JV_OBJ, JV_FN, JV_DOM, JV_STYLE, JV_CLASSLIST, JV_DATASET, JV_NATIVE
};
// JsVal: [0]=kind(8) | (sub<<8), [1]=lo/id/off, [2]=hi/len/envId, [3]=aux(receiverId)
using JsVal = MultiArray<u32, 4>;

[[nodiscard]] [[gnu::always_inline]] inline JsVal v_undef() noexcept { return JsVal{{JV_UNDEF, 0u, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_null() noexcept  { return JsVal{{JV_NULL, 0u, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_bool(bool b) noexcept { return JsVal{{JV_BOOL, b ? 1u : 0u, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_num(double d) noexcept {
    const u64 bits = std::bit_cast<u64>(d);
    return JsVal{{JV_NUM, static_cast<u32>(bits & 0xFFFFFFFFULL), static_cast<u32>(bits >> 32u), 0u}};
}
[[nodiscard]] [[gnu::always_inline]] inline double v_as_num_raw(const JsVal& v) noexcept {
    const u64 bits = static_cast<u64>(v[1]) | (static_cast<u64>(v[2]) << 32u);
    return std::bit_cast<double>(bits);
}
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_str(u32 off, u32 len) noexcept { return JsVal{{JV_STR, off, len, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_arr(u32 id) noexcept { return JsVal{{JV_ARR, id, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_obj(u32 id) noexcept { return JsVal{{JV_OBJ, id, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_fn(u32 astId, u32 envId) noexcept { return JsVal{{JV_FN, astId, envId, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_dom(u32 domId) noexcept { return JsVal{{JV_DOM, domId, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_style(u32 domId) noexcept { return JsVal{{JV_STYLE, domId, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_classlist(u32 domId) noexcept { return JsVal{{JV_CLASSLIST, domId, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_dataset(u32 domId) noexcept { return JsVal{{JV_DATASET, domId, 0u, 0u}}; }
[[nodiscard]] [[gnu::always_inline]] inline JsVal v_native(u32 fnId, u8 recKind = 0u, u32 recId = 0u) noexcept {
    return JsVal{{static_cast<u32>(JV_NATIVE) | (static_cast<u32>(recKind) << 8u), fnId, recId, 0u}};
}

// ── Character & String Helpers (Zero strlen/strcmp/strstr!) ──────────────────
[[nodiscard]] inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}
[[nodiscard]] inline bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
[[nodiscard]] inline bool is_hex(char c) noexcept {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
[[nodiscard]] inline bool is_id_start(char c) noexcept {
    const u8 u = static_cast<u8>(c);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$' || c == '#' || u >= 0x80u;
}
[[nodiscard]] inline bool is_id_cont(char c) noexcept {
    const u8 u = static_cast<u8>(c);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || is_digit(c) || c == '_' || c == '$' || u >= 0x80u;
}
template <usize N>
[[nodiscard]] inline bool eq_lit(StringSpan s, const char (&lit)[N]) noexcept {
    return s.length == static_cast<u32>(N - 1u) && std::memcmp(s.data, lit, N - 1u) == 0;
}
template <usize N>
[[nodiscard]] inline bool ieq_lit(StringSpan s, const char (&lit)[N]) noexcept {
    if (s.length != static_cast<u32>(N - 1u)) return false;
    for (u32 i = 0u; i < N - 1u; ++i) {
        char c = s.data[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        if (c != lit[i]) return false;
    }
    return true;
}

[[nodiscard]] inline TokKind classify_kw(StringSpan s) noexcept {
    switch (s.length) {
        case 2u:
            if (eq_lit(s, "if")) return TK_IF;
            if (eq_lit(s, "in")) return TK_IN;
            if (eq_lit(s, "do")) return TK_DO;
            break;
        case 3u:
            if (eq_lit(s, "var")) return TK_VAR;
            if (eq_lit(s, "let")) return TK_LET;
            if (eq_lit(s, "for")) return TK_FOR;
            if (eq_lit(s, "new")) return TK_NEW;
            if (eq_lit(s, "try")) return TK_TRY;
            break;
        case 4u:
            if (eq_lit(s, "else")) return TK_ELSE;
            if (eq_lit(s, "this")) return TK_THIS;
            if (eq_lit(s, "true")) return TK_TRUE;
            if (eq_lit(s, "null")) return TK_NULL;
            if (eq_lit(s, "case")) return TK_CASE;
            if (eq_lit(s, "void")) return TK_VOID;
            if (eq_lit(s, "with")) return TK_WITH;
            break;
        case 5u:
            if (eq_lit(s, "const")) return TK_CONST;
            if (eq_lit(s, "while")) return TK_WHILE;
            if (eq_lit(s, "break")) return TK_BREAK;
            if (eq_lit(s, "catch")) return TK_CATCH;
            if (eq_lit(s, "class")) return TK_CLASS;
            if (eq_lit(s, "false")) return TK_FALSE;
            if (eq_lit(s, "throw")) return TK_THROW;
            if (eq_lit(s, "super")) return TK_SUPER;
            if (eq_lit(s, "await")) return TK_AWAIT;
            if (eq_lit(s, "yield")) return TK_YIELD;
            break;
        case 6u:
            if (eq_lit(s, "return")) return TK_RETURN;
            if (eq_lit(s, "switch")) return TK_SWITCH;
            if (eq_lit(s, "typeof")) return TK_TYPEOF;
            if (eq_lit(s, "delete")) return TK_DELETE;
            if (eq_lit(s, "import")) return TK_IMPORT;
            if (eq_lit(s, "export")) return TK_EXPORT;
            break;
        case 7u:
            if (eq_lit(s, "default")) return TK_DEFAULT;
            if (eq_lit(s, "finally")) return TK_FINALLY;
            if (eq_lit(s, "extends")) return TK_EXTENDS;
            break;
        case 8u:
            if (eq_lit(s, "function")) return TK_FUNCTION;
            if (eq_lit(s, "continue")) return TK_CONTINUE;
            if (eq_lit(s, "debugger")) return TK_DEBUGGER;
            break;
        case 10u:
            if (eq_lit(s, "instanceof")) return TK_INSTANCEOF;
            break;
        default: break;
    }
    return TK_IDENT;
}

[[nodiscard]] inline bool prev_tok_allows_regex(TokKind prev) noexcept {
    switch (prev) {
        case TK_IDENT: case TK_NUM: case TK_STR: case TK_TPL_FULL: case TK_TPL_TAIL:
        case TK_REGEX: case TK_TRUE: case TK_FALSE: case TK_NULL: case TK_THIS: case TK_SUPER:
        case TK_RPAREN: case TK_RBRACK: case TK_PLUSPLUS: case TK_MINUSMINUS:
            return false;
        default:
            return true;
    }
}

// ── Flat Arena Storage for Parser (reused across compiles, 0 new structs!) ───
// Parser workspace arrays stored in function-local statics (Cold Path, 1-shot reuse)
MultiArray<JsTok[], 1024>&  p_toks() noexcept  { static MultiArray<JsTok[], 1024> a{}; return a; }
MultiArray<JsNode[], 1024>& p_nodes() noexcept { static MultiArray<JsNode[], 1024> a{}; return a; }
MultiArray<JsLink[], 1024>& p_links() noexcept { static MultiArray<JsLink[], 1024> a{}; return a; }
MultiArray<char[], 8192>&   p_strs() noexcept  { static MultiArray<char[], 8192> a{}; return a; }

inline u32 p_intern(u32& strUsed, const char* s, u32 len) noexcept {
    auto& ps = p_strs();
    if (strUsed + len + 1u > ps.capacity()) ps.ensure_capacity(strUsed + len + 4096u);
    const u32 off = strUsed;
    if (s && len > 0u) std::memcpy(ps.data() + off, s, len);
    ps[off + len] = '\0';
    strUsed += len + 1u;
    return off;
}

inline StringSpan p_str(u32 off, u32 len) noexcept {
    if (len == 0u) return StringSpan{};
    return StringSpan{p_strs().data() + off, len};
}

inline u32 p_alloc_node(u32& nodeUsed, u8 kind, u8 op = 0u, u32 a = 0u, u32 b = 0u, u32 c = 0u, u32 d = 0u, u32 lc = 0u) noexcept {
    auto& pn = p_nodes();
    if (nodeUsed >= pn.capacity()) pn.ensure_zeroed(nodeUsed + 512u);
    const u32 id = nodeUsed++;
    pn[id] = JsNode{{static_cast<u32>(kind) | (static_cast<u32>(op) << 8u), a, b, c, d, lc}};
    return id;
}

inline void p_push_link(u32& linkUsed, u32& head, u32& tail, u32 nodeId) noexcept {
    auto& pl = p_links();
    if (linkUsed >= pl.capacity()) pl.ensure_zeroed(linkUsed + 512u);
    const u32 lid = linkUsed++;
    pl[lid] = JsLink{{nodeId, INVALID_U32}};
    if (tail == INVALID_U32) { head = lid; tail = lid; }
    else                     { pl[tail][1] = lid; tail = lid; }
}

// Decode JS string/template escape sequences into p_strs()
inline u32 decode_js_str(u32& strUsed, const char* s, u32 len, u32& outLen) noexcept {
    MultiArray<char[], 256> tmp{};
    if (len + 8u > tmp.capacity()) tmp.ensure_capacity(len + 64u);
    u32 w = 0u;
    for (u32 i = 0u; i < len; ) {
        if (s[i] == '\\' && i + 1u < len) {
            ++i;
            const char e = s[i++];
            if (w + 8u > tmp.capacity()) tmp.ensure_capacity(w + 64u);
            if (e == 'n') tmp[w++] = '\n';
            else if (e == 'r') tmp[w++] = '\r';
            else if (e == 't') tmp[w++] = '\t';
            else if (e == '0') tmp[w++] = '\0';
            else if (e == '\n') { /* line continuation */ }
            else if (e == '\r') { if (i < len && s[i] == '\n') ++i; }
            else if (e == 'x' && i + 2u <= len) {
                u32 v = 0u;
                for (u32 k = 0u; k < 2u; ++k) {
                    const char h = s[i + k];
                    v = (v << 4u) | (is_digit(h) ? static_cast<u32>(h - '0') : ((h >= 'a' && h <= 'f') ? 10u + static_cast<u32>(h - 'a') : 10u + static_cast<u32>(h - 'A')));
                }
                i += 2u;
                tmp[w++] = static_cast<char>(v & 0xFFu);
            } else if (e == 'u') {
                u32 cp = 0u;
                if (i < len && s[i] == '{') {
                    ++i;
                    while (i < len && s[i] != '}' && is_hex(s[i])) {
                        const char h = s[i++];
                        cp = (cp << 4u) | (is_digit(h) ? static_cast<u32>(h - '0') : ((h >= 'a' && h <= 'f') ? 10u + static_cast<u32>(h - 'a') : 10u + static_cast<u32>(h - 'A')));
                    }
                    if (i < len && s[i] == '}') ++i;
                } else if (i + 4u <= len) {
                    for (u32 k = 0u; k < 4u; ++k) {
                        const char h = s[i + k];
                        cp = (cp << 4u) | (is_digit(h) ? static_cast<u32>(h - '0') : ((h >= 'a' && h <= 'f') ? 10u + static_cast<u32>(h - 'a') : 10u + static_cast<u32>(h - 'A')));
                    }
                    i += 4u;
                }
                if (cp <= 0x7Fu) tmp[w++] = static_cast<char>(cp);
                else if (cp <= 0x7FFu) { tmp[w++] = static_cast<char>(0xC0u | (cp >> 6u)); tmp[w++] = static_cast<char>(0x80u | (cp & 0x3Fu)); }
                else if (cp <= 0xFFFFu) { tmp[w++] = static_cast<char>(0xE0u | (cp >> 12u)); tmp[w++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)); tmp[w++] = static_cast<char>(0x80u | (cp & 0x3Fu)); }
                else if (cp <= 0x10FFFFu) { tmp[w++] = static_cast<char>(0xF0u | (cp >> 18u)); tmp[w++] = static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)); tmp[w++] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)); tmp[w++] = static_cast<char>(0x80u | (cp & 0x3Fu)); }
            } else {
                tmp[w++] = e;
            }
        } else {
            if (w + 4u > tmp.capacity()) tmp.ensure_capacity(w + 64u);
            tmp[w++] = s[i++];
        }
    }
    outLen = w;
    return p_intern(strUsed, tmp.data(), w);
}

// ── Full ES2023 Lexer ────────────────────────────────────────────────────────
bool lex_js(
    StringSpan src, u32 tabId, u32& tokCount, u32& strUsed,
    LangDiag& outDiag, char* outDiagMsg, u32 diagCap
) noexcept {
    tokCount = 0u;
    auto& toks = p_toks();
    const char* const s = src.data;
    const u32 n = src.length;
    u32 p = 0u, line = 1u, col = 1u;

    auto set_err = [&](u32 ln, u32 cl, StringSpan msg) noexcept {
        outDiag = LangDiag{{LANG_ERR_JS_SYNTAX, tabId, ln, cl}};
        if (outDiagMsg && diagCap > 1u) {
            const u32 m = (msg.length < diagCap - 1u) ? msg.length : (diagCap - 1u);
            if (m > 0u) std::memcpy(outDiagMsg, msg.data, m);
            outDiagMsg[m] = '\0';
        }
    };
    auto push_tk = [&](TokKind k, u32 off, u32 len, u32 ln, u32 cl, bool nlBefore) noexcept {
        if (tokCount >= toks.capacity()) toks.ensure_zeroed(tokCount + 1024u);
        toks[tokCount++] = JsTok{{static_cast<u32>(k) | (nlBefore ? 256u : 0u), off, len, ((ln & 0xFFFFFu) << 12u) | (cl & 0xFFFu)}};
    };

    // Skip UTF-8 BOM & hashbang #!
    if (n >= 3u && static_cast<u8>(s[0]) == 0xEFu && static_cast<u8>(s[1]) == 0xBBu && static_cast<u8>(s[2]) == 0xBFu) p = 3u;
    if (p + 1u < n && s[p] == '#' && s[p + 1u] == '!') {
        while (p < n && s[p] != '\n') ++p;
    }

    // Track brace depths for template literal `${ ... }` nesting!
    MultiArray<u32, 32> tplBraceStack{};
    u32 tplDepth = 0u;
    u32 curBraceDepth = 0u;
    TokKind prevKind = TK_SEMI;

    auto scan_template = [&](bool isHead, bool nlBefore) noexcept -> bool {
        const u32 ln = line, cl = col;
        const u32 st = p;
        while (p < n) {
            if (s[p] == '\\' && p + 1u < n) {
                if (s[p + 1u] == '\n') { ++line; col = 1u; } else col += 2u;
                p += 2u;
                continue;
            }
            if (s[p] == '`') {
                u32 decLen = 0u;
                const u32 off = decode_js_str(strUsed, s + st, p - st, decLen);
                ++p; ++col;
                const TokKind k = isHead ? TK_TPL_FULL : TK_TPL_TAIL;
                push_tk(k, off, decLen, ln, cl, nlBefore);
                prevKind = k;
                return true;
            }
            if (s[p] == '$' && p + 1u < n && s[p + 1u] == '{') {
                u32 decLen = 0u;
                const u32 off = decode_js_str(strUsed, s + st, p - st, decLen);
                p += 2u; col += 2u;
                const TokKind k = isHead ? TK_TPL_HEAD : TK_TPL_MID;
                push_tk(k, off, decLen, ln, cl, nlBefore);
                prevKind = k;
                if (tplDepth < 32u) tplBraceStack[tplDepth++] = curBraceDepth;
                ++curBraceDepth;
                return true;
            }
            if (s[p] == '\n') { ++line; col = 1u; } else ++col;
            ++p;
        }
        set_err(ln, cl, StringSpan{"Unterminated template literal", 29u});
        return false;
    };

    while (p < n) {
        bool sawNl = false;
        while (p < n) {
            if (s[p] == '\n') { sawNl = true; ++line; col = 1u; ++p; continue; }
            if (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\f' || s[p] == '\v') { ++col; ++p; continue; }
            if (p + 1u < n && s[p] == '/' && s[p + 1u] == '/') {
                p += 2u; col += 2u;
                while (p < n && s[p] != '\n') { ++p; ++col; }
                continue;
            }
            if (p + 1u < n && s[p] == '/' && s[p + 1u] == '*') {
                const u32 cln = line, ccl = col;
                p += 2u; col += 2u;
                bool closed = false;
                while (p + 1u < n) {
                    if (s[p] == '*' && s[p + 1u] == '/') { p += 2u; col += 2u; closed = true; break; }
                    if (s[p] == '\n') { sawNl = true; ++line; col = 1u; } else ++col;
                    ++p;
                }
                if (!closed) { set_err(cln, ccl, StringSpan{"Unterminated block comment", 26u}); return false; }
                continue;
            }
            // HTML comment in JS (`<!--` / `-->` at start of line, Annex B!)
            if (p + 3u < n && s[p] == '<' && s[p + 1u] == '!' && s[p + 2u] == '-' && s[p + 3u] == '-') {
                while (p < n && s[p] != '\n') { ++p; ++col; }
                continue;
            }
            break;
        }
        if (p >= n) break;

        const u32 ln = line, cl = col;
        const char c = s[p];

        // Template literal start
        if (c == '`') {
            ++p; ++col;
            if (!scan_template(true, sawNl)) return false;
            continue;
        }

        // String literal
        if (c == '"' || c == '\'') {
            const char q = c;
            ++p; ++col;
            const u32 st = p;
            bool closed = false;
            while (p < n) {
                if (s[p] == '\\' && p + 1u < n) {
                    if (s[p + 1u] == '\n') { ++line; col = 1u; } else col += 2u;
                    p += 2u;
                    continue;
                }
                if (s[p] == q) { closed = true; break; }
                if (s[p] == '\n') break;
                ++p; ++col;
            }
            if (!closed) { set_err(ln, cl, StringSpan{"Unterminated string literal", 27u}); return false; }
            u32 decLen = 0u;
            const u32 off = decode_js_str(strUsed, s + st, p - st, decLen);
            ++p; ++col;
            push_tk(TK_STR, off, decLen, ln, cl, sawNl);
            prevKind = TK_STR;
            continue;
        }

        // Number (decimal, hex, octal, binary, float, exponent, numeric sep _, BigInt n)
        if (is_digit(c) || (c == '.' && p + 1u < n && is_digit(s[p + 1u]))) {
            const u32 st = p;
            if (c == '0' && p + 1u < n && (s[p + 1u] == 'x' || s[p + 1u] == 'X' || s[p + 1u] == 'b' || s[p + 1u] == 'B' || s[p + 1u] == 'o' || s[p + 1u] == 'O')) {
                p += 2u; col += 2u;
                while (p < n && (is_hex(s[p]) || s[p] == '_')) { ++p; ++col; }
            } else {
                while (p < n && (is_digit(s[p]) || s[p] == '_')) { ++p; ++col; }
                if (p < n && s[p] == '.' && !(p + 1u < n && s[p + 1u] == '.')) {
                    ++p; ++col;
                    while (p < n && (is_digit(s[p]) || s[p] == '_')) { ++p; ++col; }
                }
                if (p < n && (s[p] == 'e' || s[p] == 'E')) {
                    ++p; ++col;
                    if (p < n && (s[p] == '+' || s[p] == '-')) { ++p; ++col; }
                    while (p < n && (is_digit(s[p]) || s[p] == '_')) { ++p; ++col; }
                }
            }
            if (p < n && s[p] == 'n') { ++p; ++col; } // BigInt suffix
            const u32 off = p_intern(strUsed, s + st, p - st);
            push_tk(TK_NUM, off, p - st, ln, cl, sawNl);
            prevKind = TK_NUM;
            continue;
        }

        // Identifier / Keyword / #private
        if (is_id_start(c)) {
            const u32 st = p;
            ++p; ++col;
            while (p < n && is_id_cont(s[p])) { ++p; ++col; }
            const StringSpan id{s + st, p - st};
            const TokKind kw = (prevKind == TK_DOT || prevKind == TK_QDOT) ? TK_IDENT : classify_kw(id);
            const u32 off = p_intern(strUsed, id.data, id.length);
            push_tk(kw, off, id.length, ln, cl, sawNl);
            prevKind = kw;
            continue;
        }

        // Regex literal vs '/' / '/='
        if (c == '/' && prev_tok_allows_regex(prevKind)) {
            const u32 st = p;
            ++p; ++col;
            bool inClass = false;
            bool closed = false;
            while (p < n && s[p] != '\n') {
                if (s[p] == '\\' && p + 1u < n) { p += 2u; col += 2u; continue; }
                if (s[p] == '[') inClass = true;
                else if (s[p] == ']') inClass = false;
                else if (s[p] == '/' && !inClass) { ++p; ++col; closed = true; break; }
                ++p; ++col;
            }
            if (closed) {
                while (p < n && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) { ++p; ++col; }
                const u32 off = p_intern(strUsed, s + st, p - st);
                push_tk(TK_REGEX, off, p - st, ln, cl, sawNl);
                prevKind = TK_REGEX;
                continue;
            }
            // Fall back to division if unclosed (e.g. edge-case after brace)
            p = st; col = cl;
        }

        // Braces with template literal continuation!
        if (c == '{') {
            ++curBraceDepth;
            ++p; ++col;
            push_tk(TK_LBRACE, 0u, 1u, ln, cl, sawNl);
            prevKind = TK_LBRACE;
            continue;
        }
        if (c == '}') {
            if (curBraceDepth > 0u) --curBraceDepth;
            if (tplDepth > 0u && curBraceDepth == tplBraceStack[tplDepth - 1u]) {
                --tplDepth;
                ++p; ++col;
                if (!scan_template(false, false)) return false;
                continue;
            }
            ++p; ++col;
            push_tk(TK_RBRACE, 0u, 1u, ln, cl, sawNl);
            prevKind = TK_RBRACE;
            continue;
        }

        // Multi-char & single-char punctuators
        auto match3 = [&](char a, char b, char d) noexcept -> bool {
            return p + 2u < n && s[p] == a && s[p + 1u] == b && s[p + 2u] == d;
        };
        auto match2 = [&](char a, char b) noexcept -> bool {
            return p + 1u < n && s[p] == a && s[p + 1u] == b;
        };

        TokKind tk = TK_SEMI;
        u32 adv = 1u;
        if (p + 3u < n && s[p] == '>' && s[p + 1u] == '>' && s[p + 2u] == '>' && s[p + 3u] == '=') { tk = TK_USHR_EQ; adv = 4u; }
        else if (match3('.', '.', '.')) { tk = TK_ELLIPSIS; adv = 3u; }
        else if (match3('=', '=', '=')) { tk = TK_EQEQEQ; adv = 3u; }
        else if (match3('!', '=', '=')) { tk = TK_NEQEQ; adv = 3u; }
        else if (match3('>', '>', '>')) { tk = TK_USHR; adv = 3u; }
        else if (match3('*', '*', '=')) { tk = TK_STARSTAR_EQ; adv = 3u; }
        else if (match3('<', '<', '=')) { tk = TK_SHL_EQ; adv = 3u; }
        else if (match3('>', '>', '=')) { tk = TK_SHR_EQ; adv = 3u; }
        else if (match3('&', '&', '=')) { tk = TK_AND_EQ; adv = 3u; }
        else if (match3('|', '|', '=')) { tk = TK_OR_EQ; adv = 3u; }
        else if (match3('?', '?', '=')) { tk = TK_QQ_EQ; adv = 3u; }
        else if (match2('=', '>')) { tk = TK_ARROW; adv = 2u; }
        else if (match2('?', '.') && !(p + 2u < n && is_digit(s[p + 2u]))) { tk = TK_QDOT; adv = 2u; }
        else if (match2('?', '?')) { tk = TK_QQ; adv = 2u; }
        else if (match2('+', '+')) { tk = TK_PLUSPLUS; adv = 2u; }
        else if (match2('-', '-')) { tk = TK_MINUSMINUS; adv = 2u; }
        else if (match2('*', '*')) { tk = TK_STARSTAR; adv = 2u; }
        else if (match2('<', '<')) { tk = TK_SHL; adv = 2u; }
        else if (match2('>', '>')) { tk = TK_SHR; adv = 2u; }
        else if (match2('<', '=')) { tk = TK_LE; adv = 2u; }
        else if (match2('>', '=')) { tk = TK_GE; adv = 2u; }
        else if (match2('=', '=')) { tk = TK_EQEQ; adv = 2u; }
        else if (match2('!', '=')) { tk = TK_NEQ; adv = 2u; }
        else if (match2('&', '&')) { tk = TK_AND; adv = 2u; }
        else if (match2('|', '|')) { tk = TK_OR; adv = 2u; }
        else if (match2('+', '=')) { tk = TK_PLUS_EQ; adv = 2u; }
        else if (match2('-', '=')) { tk = TK_MINUS_EQ; adv = 2u; }
        else if (match2('*', '=')) { tk = TK_STAR_EQ; adv = 2u; }
        else if (match2('/', '=')) { tk = TK_SLASH_EQ; adv = 2u; }
        else if (match2('%', '=')) { tk = TK_MOD_EQ; adv = 2u; }
        else if (match2('&', '=')) { tk = TK_AMP_EQ; adv = 2u; }
        else if (match2('|', '=')) { tk = TK_PIPE_EQ; adv = 2u; }
        else if (match2('^', '=')) { tk = TK_CARET_EQ; adv = 2u; }
        else {
            switch (c) {
                case '(': tk = TK_LPAREN; break;
                case ')': tk = TK_RPAREN; break;
                case '[': tk = TK_LBRACK; break;
                case ']': tk = TK_RBRACK; break;
                case ';': tk = TK_SEMI; break;
                case ',': tk = TK_COMMA; break;
                case '.': tk = TK_DOT; break;
                case ':': tk = TK_COLON; break;
                case '?': tk = TK_QMARK; break;
                case '+': tk = TK_PLUS; break;
                case '-': tk = TK_MINUS; break;
                case '*': tk = TK_STAR; break;
                case '/': tk = TK_SLASH; break;
                case '%': tk = TK_PERCENT; break;
                case '!': tk = TK_BANG; break;
                case '~': tk = TK_TILDE; break;
                case '<': tk = TK_LT; break;
                case '>': tk = TK_GT; break;
                case '&': tk = TK_AMP; break;
                case '|': tk = TK_PIPE; break;
                case '^': tk = TK_CARET; break;
                case '=': tk = TK_ASSIGN; break;
                default:
                    // Tolerate decorators `@` or stray chars cleanly during arbitrary syntax scan
                    if (c == '@') { ++p; ++col; continue; }
                    set_err(ln, cl, StringSpan{"Unexpected character in JS", 26u});
                    return false;
            }
        }
        p += adv; col += adv;
        push_tk(tk, 0u, adv, ln, cl, sawNl);
        prevKind = tk;
    }

    push_tk(TK_EOF, 0u, 0u, line, col, true);
    return true;
}

// ── Recursive-Descent ES2023 Parser (0 new structs: state in MultiArray!) ────
// PState: [0]=pos, [1]=tokCount, [2]=nodeUsed, [3]=linkUsed, [4]=strUsed, [5]=tabId, [6]=errFlag, [7]=depth
using PState = MultiArray<u32, 8>;

[[nodiscard]] inline TokKind pk(const PState& ps, u32 offset = 0u) noexcept {
    const u32 i = ps[0] + offset;
    return (i < ps[1]) ? static_cast<TokKind>(p_toks()[i][0] & 0xFFu) : TK_EOF;
}
[[nodiscard]] inline bool nl_before(const PState& ps) noexcept {
    return (ps[0] < ps[1]) ? ((p_toks()[ps[0]][0] & 256u) != 0u) : true;
}
[[nodiscard]] inline JsTok cur_tok(const PState& ps) noexcept {
    return (ps[0] < ps[1]) ? p_toks()[ps[0]] : JsTok{{TK_EOF, 0u, 0u, 0u}};
}
[[nodiscard]] inline StringSpan tok_str(const JsTok& t) noexcept {
    return p_str(t[1], t[2]);
}
inline JsTok bump(PState& ps) noexcept {
    const JsTok t = cur_tok(ps);
    if (ps[0] + 1u < ps[1]) ++ps[0];
    return t;
}
inline bool eat(PState& ps, TokKind k) noexcept {
    if (pk(ps) == k) { bump(ps); return true; }
    return false;
}
inline void p_error(PState& ps, LangDiag& diag, char* msgBuf, u32 msgCap, StringSpan msg) noexcept {
    if (ps[6] != 0u) return;
    ps[6] = 1u;
    const JsTok t = cur_tok(ps);
    diag = LangDiag{{LANG_ERR_JS_SYNTAX, ps[5], (t[3] >> 12u) & 0xFFFFFu, t[3] & 0xFFFu}};
    if (msgBuf && msgCap > 1u) {
        const u32 m = (msg.length < msgCap - 1u) ? msg.length : (msgCap - 1u);
        if (m > 0u) std::memcpy(msgBuf, msg.data, m);
        msgBuf[m] = '\0';
    }
}
inline void expect_tk(PState& ps, TokKind k, LangDiag& d, char* mb, u32 mc, StringSpan msg) noexcept {
    if (!eat(ps, k)) p_error(ps, d, mb, mc, msg);
}
inline void eat_semi(PState& ps) noexcept {
    if (pk(ps) == TK_SEMI) bump(ps);
    // Automatic Semicolon Insertion (ASI): allowed at newline, '}', or EOF
}

// Forward declarations
u32 parse_stmt(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept;
u32 parse_expr(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept;
u32 parse_assign(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept;
u32 parse_pattern(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept;
u32 parse_block(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept;
u32 parse_fn_body(PState& ps, u32 nameOff, u32 nameLen, bool isExpr, LangDiag& d, char* mb, u32 mc) noexcept;

[[nodiscard]] inline bool is_prop_name_tok(TokKind k) noexcept {
    return k == TK_IDENT || k == TK_STR || k == TK_NUM || (k >= TK_VAR && k <= TK_WITH);
}

// Lookahead to detect arrow function `(params) =>`
bool is_arrow_ahead(const PState& ps) noexcept {
    u32 i = ps[0];
    if (i >= ps[1]) return false;
    // async (x) =>  OR  async x =>
    if (pk(ps) == TK_IDENT && eq_lit(tok_str(p_toks()[i]), "async")) {
        ++i;
        if (i < ps[1] && (p_toks()[i][0] & 256u) != 0u) return false;
    }
    if (i >= ps[1]) return false;
    const TokKind k = static_cast<TokKind>(p_toks()[i][0] & 0xFFu);
    if (k == TK_IDENT) {
        return (i + 1u < ps[1]) && static_cast<TokKind>(p_toks()[i + 1u][0] & 0xFFu) == TK_ARROW &&
               ((p_toks()[i + 1u][0] & 256u) == 0u);
    }
    if (k != TK_LPAREN) return false;
    u32 depth = 1u;
    ++i;
    while (i < ps[1] && depth > 0u) {
        const TokKind ck = static_cast<TokKind>(p_toks()[i][0] & 0xFFu);
        if (ck == TK_LPAREN) ++depth;
        else if (ck == TK_RPAREN) --depth;
        ++i;
    }
    return (i < ps[1]) && static_cast<TokKind>(p_toks()[i][0] & 0xFFu) == TK_ARROW &&
           ((p_toks()[i][0] & 256u) == 0u);
}

u32 parse_param_list(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    u32 head = INVALID_U32, tail = INVALID_U32;
    while (pk(ps) != TK_RPAREN && pk(ps) != TK_EOF && ps[6] == 0u) {
        u32 pat = 0u;
        if (eat(ps, TK_ELLIPSIS)) {
            const u32 inner = parse_pattern(ps, d, mb, mc);
            pat = p_alloc_node(ps[2], AST_PAT_REST, 0u, inner);
        } else {
            pat = parse_pattern(ps, d, mb, mc);
            if (eat(ps, TK_ASSIGN)) {
                const u32 def = parse_assign(ps, d, mb, mc);
                pat = p_alloc_node(ps[2], AST_PAT_DEFAULT, 0u, pat, def);
            }
        }
        p_push_link(ps[3], head, tail, pat);
        if (!eat(ps, TK_COMMA)) break;
    }
    return head;
}

u32 parse_pattern(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    if (ps[7] >= JS_MAX_DEPTH) { p_error(ps, d, mb, mc, StringSpan{"JS recursion limit", 18u}); return 0u; }
    ++ps[7];
    u32 res = 0u;
    if (eat(ps, TK_LBRACK)) {
        u32 head = INVALID_U32, tail = INVALID_U32;
        while (pk(ps) != TK_RBRACK && pk(ps) != TK_EOF && ps[6] == 0u) {
            if (pk(ps) == TK_COMMA) {
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_NOP));
                bump(ps);
                continue;
            }
            u32 elem = 0u;
            if (eat(ps, TK_ELLIPSIS)) {
                elem = p_alloc_node(ps[2], AST_PAT_REST, 0u, parse_pattern(ps, d, mb, mc));
            } else {
                elem = parse_pattern(ps, d, mb, mc);
                if (eat(ps, TK_ASSIGN)) elem = p_alloc_node(ps[2], AST_PAT_DEFAULT, 0u, elem, parse_assign(ps, d, mb, mc));
            }
            p_push_link(ps[3], head, tail, elem);
            if (!eat(ps, TK_COMMA)) break;
        }
        expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
        res = p_alloc_node(ps[2], AST_PAT_ARR, 0u, head);
    } else if (eat(ps, TK_LBRACE)) {
        u32 head = INVALID_U32, tail = INVALID_U32;
        while (pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
            if (eat(ps, TK_ELLIPSIS)) {
                const u32 r = p_alloc_node(ps[2], AST_PAT_REST, 0u, parse_pattern(ps, d, mb, mc));
                p_push_link(ps[3], head, tail, r);
                eat(ps, TK_COMMA);
                break;
            }
            u32 keyNode = 0u;
            if (eat(ps, TK_LBRACK)) {
                keyNode = parse_assign(ps, d, mb, mc);
                expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
            } else if (is_prop_name_tok(pk(ps))) {
                const JsTok kt = bump(ps);
                keyNode = p_alloc_node(ps[2], AST_STR, 0u, kt[1], kt[2], 0u, 0u, kt[3]);
            } else {
                p_error(ps, d, mb, mc, StringSpan{"Expected property pattern", 25u});
                break;
            }
            u32 valPat = 0u;
            if (eat(ps, TK_COLON)) {
                valPat = parse_pattern(ps, d, mb, mc);
            } else {
                valPat = p_alloc_node(ps[2], AST_IDENT, 0u, p_nodes()[keyNode][1], p_nodes()[keyNode][2]);
            }
            if (eat(ps, TK_ASSIGN)) {
                valPat = p_alloc_node(ps[2], AST_PAT_DEFAULT, 0u, valPat, parse_assign(ps, d, mb, mc));
            }
            p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_PROP, 0u, keyNode, valPat));
            if (!eat(ps, TK_COMMA)) break;
        }
        expect_tk(ps, TK_RBRACE, d, mb, mc, StringSpan{"Expected '}'", 12u});
        res = p_alloc_node(ps[2], AST_PAT_OBJ, 0u, head);
    } else if (pk(ps) == TK_IDENT || (pk(ps) >= TK_VAR && pk(ps) <= TK_WITH)) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_IDENT, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else {
        p_error(ps, d, mb, mc, StringSpan{"Expected identifier or pattern", 30u});
    }
    --ps[7];
    return res;
}

u32 parse_class_body(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    // Optional name & extends
    if (pk(ps) == TK_IDENT) bump(ps);
    if (eat(ps, TK_EXTENDS)) (void)parse_assign(ps, d, mb, mc);
    expect_tk(ps, TK_LBRACE, d, mb, mc, StringSpan{"Expected '{' in class", 21u});
    while (pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
        if (eat(ps, TK_SEMI)) continue;
        // static / async / get / set / *
        if (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "static")) {
            bump(ps);
            if (pk(ps) == TK_LBRACE) { (void)parse_block(ps, d, mb, mc); continue; } // static {} block
        }
        if (pk(ps) == TK_IDENT && (eq_lit(tok_str(cur_tok(ps)), "async") || eq_lit(tok_str(cur_tok(ps)), "get") || eq_lit(tok_str(cur_tok(ps)), "set"))) {
            const TokKind nxt = pk(ps, 1u);
            if (nxt != TK_LPAREN && nxt != TK_ASSIGN && nxt != TK_SEMI && nxt != TK_RBRACE) bump(ps);
        }
        eat(ps, TK_STAR);
        if (eat(ps, TK_LBRACK)) {
            (void)parse_assign(ps, d, mb, mc);
            expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
        } else if (is_prop_name_tok(pk(ps))) {
            bump(ps);
        } else {
            p_error(ps, d, mb, mc, StringSpan{"Unexpected token in class", 25u});
            break;
        }
        if (pk(ps) == TK_LPAREN) {
            bump(ps);
            (void)parse_param_list(ps, d, mb, mc);
            expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            (void)parse_block(ps, d, mb, mc);
        } else {
            if (eat(ps, TK_ASSIGN)) (void)parse_assign(ps, d, mb, mc);
            eat_semi(ps);
        }
    }
    expect_tk(ps, TK_RBRACE, d, mb, mc, StringSpan{"Expected '}' closing class", 26u});
    return p_alloc_node(ps[2], AST_CLASS);
}

u32 parse_fn_body(PState& ps, u32 nameOff, u32 nameLen, bool isExpr, LangDiag& d, char* mb, u32 mc) noexcept {
    eat(ps, TK_STAR); // generator function*
    if (nameLen == 0u && pk(ps) == TK_IDENT) {
        const JsTok nt = bump(ps);
        nameOff = nt[1]; nameLen = nt[2];
    }
    expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '(' in function", 24u});
    const u32 params = parse_param_list(ps, d, mb, mc);
    expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')' in function", 24u});
    const u32 body = parse_block(ps, d, mb, mc);
    return p_alloc_node(ps[2], isExpr ? AST_FN_EXPR : AST_FN_DECL, 0u, nameOff, nameLen, params, body);
}

u32 parse_primary(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    if (ps[7] >= JS_MAX_DEPTH) { p_error(ps, d, mb, mc, StringSpan{"JS recursion limit", 18u}); return 0u; }
    ++ps[7];
    u32 res = 0u;
    const TokKind k = pk(ps);

    // Arrow function detection
    if (is_arrow_ahead(ps)) {
        if (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "async")) bump(ps);
        u32 params = INVALID_U32;
        if (eat(ps, TK_LPAREN)) {
            params = parse_param_list(ps, d, mb, mc);
            expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        } else {
            const JsTok pt = bump(ps);
            u32 tail = INVALID_U32;
            p_push_link(ps[3], params, tail, p_alloc_node(ps[2], AST_IDENT, 0u, pt[1], pt[2], 0u, 0u, pt[3]));
        }
        expect_tk(ps, TK_ARROW, d, mb, mc, StringSpan{"Expected '=>'", 13u});
        u32 body = 0u;
        u8 arrowFlag = 0u;
        if (pk(ps) == TK_LBRACE) {
            body = parse_block(ps, d, mb, mc);
        } else {
            body = parse_assign(ps, d, mb, mc);
            arrowFlag = 1u; // expression-body arrow
        }
        --ps[7];
        return p_alloc_node(ps[2], AST_FN_EXPR, arrowFlag, 0u, 0u, params, body);
    }

    if (k == TK_NUM) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_NUM, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else if (k == TK_STR) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_STR, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else if (k == TK_REGEX) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_REGEX, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else if (k == TK_TPL_FULL) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_STR, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else if (k == TK_TPL_HEAD) {
        u32 head = INVALID_U32, tail = INVALID_U32;
        const JsTok h = bump(ps);
        p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_STR, 0u, h[1], h[2], 0u, 0u, h[3]));
        while (ps[6] == 0u && pk(ps) != TK_EOF) {
            p_push_link(ps[3], head, tail, parse_expr(ps, d, mb, mc));
            if (pk(ps) == TK_TPL_MID) {
                const JsTok m = bump(ps);
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_STR, 0u, m[1], m[2], 0u, 0u, m[3]));
            } else if (pk(ps) == TK_TPL_TAIL) {
                const JsTok tl = bump(ps);
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_STR, 0u, tl[1], tl[2], 0u, 0u, tl[3]));
                break;
            } else {
                p_error(ps, d, mb, mc, StringSpan{"Expected template continuation", 30u});
                break;
            }
        }
        res = p_alloc_node(ps[2], AST_TPL, 0u, head);
    } else if (k == TK_TRUE || k == TK_FALSE) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_BOOL, (k == TK_TRUE) ? 1u : 0u, 0u, 0u, 0u, 0u, t[3]);
    } else if (k == TK_NULL) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_NULL, 0u, 0u, 0u, 0u, 0u, t[3]);
    } else if (k == TK_THIS || k == TK_SUPER) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_THIS, 0u, 0u, 0u, 0u, 0u, t[3]);
    } else if (k == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "async") && pk(ps, 1u) == TK_FUNCTION && !((p_toks()[ps[0] + 1u][0] & 256u) != 0u)) {
        bump(ps); bump(ps);
        res = parse_fn_body(ps, 0u, 0u, true, d, mb, mc);
    } else if (k == TK_IDENT) {
        const JsTok t = bump(ps);
        res = p_alloc_node(ps[2], AST_IDENT, 0u, t[1], t[2], 0u, 0u, t[3]);
    } else if (k == TK_FUNCTION) {
        bump(ps);
        res = parse_fn_body(ps, 0u, 0u, true, d, mb, mc);
    } else if (k == TK_CLASS) {
        bump(ps);
        res = parse_class_body(ps, d, mb, mc);
    } else if (k == TK_IMPORT) {
        // Dynamic import(...) or import.meta
        bump(ps);
        if (eat(ps, TK_DOT)) { bump(ps); res = p_alloc_node(ps[2], AST_NULL); }
        else if (eat(ps, TK_LPAREN)) { (void)parse_assign(ps, d, mb, mc); expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u}); res = p_alloc_node(ps[2], AST_NULL); }
        else res = p_alloc_node(ps[2], AST_NULL);
    } else if (eat(ps, TK_LPAREN)) {
        res = parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
    } else if (eat(ps, TK_LBRACK)) {
        u32 head = INVALID_U32, tail = INVALID_U32;
        while (pk(ps) != TK_RBRACK && pk(ps) != TK_EOF && ps[6] == 0u) {
            if (pk(ps) == TK_COMMA) {
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_NOP));
                bump(ps);
                continue;
            }
            if (eat(ps, TK_ELLIPSIS)) {
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_SPREAD, 0u, parse_assign(ps, d, mb, mc)));
            } else {
                p_push_link(ps[3], head, tail, parse_assign(ps, d, mb, mc));
            }
            if (!eat(ps, TK_COMMA)) break;
        }
        expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
        res = p_alloc_node(ps[2], AST_ARRAY, 0u, head);
    } else if (eat(ps, TK_LBRACE)) {
        u32 head = INVALID_U32, tail = INVALID_U32;
        while (pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
            if (eat(ps, TK_ELLIPSIS)) {
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_SPREAD, 0u, parse_assign(ps, d, mb, mc)));
            } else {
                // Handle shorthand methods, async/get/set/generator methods, computed keys, shorthand props
                bool isAccessor = false;
                if (pk(ps) == TK_IDENT && (eq_lit(tok_str(cur_tok(ps)), "async") || eq_lit(tok_str(cur_tok(ps)), "get") || eq_lit(tok_str(cur_tok(ps)), "set"))) {
                    const TokKind n1 = pk(ps, 1u);
                    if (n1 != TK_COLON && n1 != TK_COMMA && n1 != TK_RBRACE && n1 != TK_LPAREN) {
                        bump(ps);
                        isAccessor = true;
                    }
                }
                eat(ps, TK_STAR);
                u32 keyNode = 0u;
                u8 propFlags = 0u;
                if (eat(ps, TK_LBRACK)) {
                    keyNode = parse_assign(ps, d, mb, mc);
                    expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
                    propFlags = 1u; // computed key
                } else if (is_prop_name_tok(pk(ps))) {
                    const JsTok kt = bump(ps);
                    keyNode = p_alloc_node(ps[2], AST_STR, 0u, kt[1], kt[2], 0u, 0u, kt[3]);
                } else {
                    p_error(ps, d, mb, mc, StringSpan{"Expected object property", 24u});
                    break;
                }
                u32 valNode = 0u;
                if (eat(ps, TK_COLON)) {
                    valNode = parse_assign(ps, d, mb, mc);
                } else if (pk(ps) == TK_LPAREN) {
                    bump(ps);
                    const u32 params = parse_param_list(ps, d, mb, mc);
                    expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
                    const u32 body = parse_block(ps, d, mb, mc);
                    valNode = p_alloc_node(ps[2], AST_FN_EXPR, 0u, 0u, 0u, params, body);
                } else {
                    (void)isAccessor;
                    valNode = p_alloc_node(ps[2], AST_IDENT, 0u, p_nodes()[keyNode][1], p_nodes()[keyNode][2]);
                    if (eat(ps, TK_ASSIGN)) {
                        // Destructuring default in cover grammar ({a = 1} = x)
                        (void)parse_assign(ps, d, mb, mc);
                    }
                }
                p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_PROP, propFlags, keyNode, valNode));
            }
            if (!eat(ps, TK_COMMA)) break;
        }
        expect_tk(ps, TK_RBRACE, d, mb, mc, StringSpan{"Expected '}'", 12u});
        res = p_alloc_node(ps[2], AST_OBJECT, 0u, head);
    } else {
        p_error(ps, d, mb, mc, StringSpan{"Unexpected token in expression", 30u});
    }
    --ps[7];
    return res;
}

u32 parse_call_member(PState& ps, bool allowCall, LangDiag& d, char* mb, u32 mc) noexcept {
    u32 expr = 0u;
    if (eat(ps, TK_NEW)) {
        if (eat(ps, TK_DOT)) { bump(ps); expr = p_alloc_node(ps[2], AST_NULL); } // new.target
        else {
            const u32 callee = parse_call_member(ps, false, d, mb, mc);
            u32 args = INVALID_U32, tail = INVALID_U32;
            if (eat(ps, TK_LPAREN)) {
                while (pk(ps) != TK_RPAREN && pk(ps) != TK_EOF && ps[6] == 0u) {
                    const u32 a = eat(ps, TK_ELLIPSIS)
                        ? p_alloc_node(ps[2], AST_SPREAD, 0u, parse_assign(ps, d, mb, mc))
                        : parse_assign(ps, d, mb, mc);
                    p_push_link(ps[3], args, tail, a);
                    if (!eat(ps, TK_COMMA)) break;
                }
                expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            }
            expr = p_alloc_node(ps[2], AST_NEW, 0u, callee, args);
        }
    } else {
        expr = parse_primary(ps, d, mb, mc);
    }

    while (ps[6] == 0u) {
        const bool opt = eat(ps, TK_QDOT);
        if (opt) {
            if (eat(ps, TK_LBRACK)) {
                const u32 idx = parse_expr(ps, d, mb, mc);
                expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
                expr = p_alloc_node(ps[2], AST_INDEX, 1u, expr, idx);
                continue;
            }
            if (allowCall && eat(ps, TK_LPAREN)) {
                u32 args = INVALID_U32, tail = INVALID_U32;
                while (pk(ps) != TK_RPAREN && pk(ps) != TK_EOF && ps[6] == 0u) {
                    const u32 a = eat(ps, TK_ELLIPSIS)
                        ? p_alloc_node(ps[2], AST_SPREAD, 0u, parse_assign(ps, d, mb, mc))
                        : parse_assign(ps, d, mb, mc);
                    p_push_link(ps[3], args, tail, a);
                    if (!eat(ps, TK_COMMA)) break;
                }
                expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
                expr = p_alloc_node(ps[2], AST_CALL, 1u, expr, args);
                continue;
            }
            if (is_prop_name_tok(pk(ps))) {
                const JsTok prop = bump(ps);
                expr = p_alloc_node(ps[2], AST_MEMBER, 1u, expr, prop[1], prop[2]);
                continue;
            }
            p_error(ps, d, mb, mc, StringSpan{"Expected property after '?.'", 28u});
            break;
        }
        if (eat(ps, TK_DOT)) {
            if (!is_prop_name_tok(pk(ps))) { p_error(ps, d, mb, mc, StringSpan{"Expected property name", 22u}); break; }
            const JsTok prop = bump(ps);
            expr = p_alloc_node(ps[2], AST_MEMBER, 0u, expr, prop[1], prop[2]);
        } else if (eat(ps, TK_LBRACK)) {
            const u32 idx = parse_expr(ps, d, mb, mc);
            expect_tk(ps, TK_RBRACK, d, mb, mc, StringSpan{"Expected ']'", 12u});
            expr = p_alloc_node(ps[2], AST_INDEX, 0u, expr, idx);
        } else if (allowCall && eat(ps, TK_LPAREN)) {
            u32 args = INVALID_U32, tail = INVALID_U32;
            while (pk(ps) != TK_RPAREN && pk(ps) != TK_EOF && ps[6] == 0u) {
                const u32 a = eat(ps, TK_ELLIPSIS)
                    ? p_alloc_node(ps[2], AST_SPREAD, 0u, parse_assign(ps, d, mb, mc))
                    : parse_assign(ps, d, mb, mc);
                p_push_link(ps[3], args, tail, a);
                if (!eat(ps, TK_COMMA)) break;
            }
            expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            expr = p_alloc_node(ps[2], AST_CALL, 0u, expr, args);
        } else if (pk(ps) == TK_TPL_FULL || pk(ps) == TK_TPL_HEAD) {
            // Tagged template literal: tag`...`
            const u32 tpl = parse_primary(ps, d, mb, mc);
            u32 args = INVALID_U32, tail = INVALID_U32;
            p_push_link(ps[3], args, tail, tpl);
            expr = p_alloc_node(ps[2], AST_CALL, 0u, expr, args);
        } else {
            break;
        }
    }
    return expr;
}

u32 parse_unary(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    if (ps[7] >= JS_MAX_DEPTH) { p_error(ps, d, mb, mc, StringSpan{"JS recursion limit", 18u}); return 0u; }
    const TokKind k = pk(ps);
    if (k == TK_PLUSPLUS || k == TK_MINUSMINUS) {
        bump(ps);
        ++ps[7];
        const u32 arg = parse_unary(ps, d, mb, mc);
        --ps[7];
        return p_alloc_node(ps[2], AST_UPDATE, (k == TK_PLUSPLUS) ? 1u : 2u, arg, 1u); // prefix=1
    }
    if (k == TK_BANG || k == TK_TILDE || k == TK_PLUS || k == TK_MINUS ||
        k == TK_TYPEOF || k == TK_VOID || k == TK_DELETE || k == TK_AWAIT) {
        bump(ps);
        ++ps[7];
        const u32 arg = parse_unary(ps, d, mb, mc);
        --ps[7];
        return p_alloc_node(ps[2], AST_UNARY, static_cast<u8>(k), arg);
    }
    if (k == TK_YIELD) {
        bump(ps);
        eat(ps, TK_STAR);
        u32 arg = 0u;
        if (!nl_before(ps) && pk(ps) != TK_SEMI && pk(ps) != TK_RBRACE && pk(ps) != TK_RPAREN && pk(ps) != TK_COMMA && pk(ps) != TK_EOF) {
            ++ps[7]; arg = parse_assign(ps, d, mb, mc); --ps[7];
        }
        return p_alloc_node(ps[2], AST_UNARY, static_cast<u8>(TK_YIELD), arg);
    }
    u32 expr = parse_call_member(ps, true, d, mb, mc);
    if (!nl_before(ps) && (pk(ps) == TK_PLUSPLUS || pk(ps) == TK_MINUSMINUS)) {
        const TokKind uk = bump(ps)[0] & 0xFFu ? static_cast<TokKind>(p_toks()[ps[0] - 1u][0] & 0xFFu) : TK_PLUSPLUS;
        expr = p_alloc_node(ps[2], AST_UPDATE, (uk == TK_PLUSPLUS) ? 1u : 2u, expr, 0u); // postfix=0
    }
    return expr;
}

[[nodiscard]] inline u32 bin_prec(TokKind k) noexcept {
    switch (k) {
        case TK_QQ: return 1u;
        case TK_OR: return 2u;
        case TK_AND: return 3u;
        case TK_PIPE: return 4u;
        case TK_CARET: return 5u;
        case TK_AMP: return 6u;
        case TK_EQEQ: case TK_NEQ: case TK_EQEQEQ: case TK_NEQEQ: return 7u;
        case TK_LT: case TK_LE: case TK_GT: case TK_GE: case TK_IN: case TK_INSTANCEOF: return 8u;
        case TK_SHL: case TK_SHR: case TK_USHR: return 9u;
        case TK_PLUS: case TK_MINUS: return 10u;
        case TK_STAR: case TK_SLASH: case TK_PERCENT: return 11u;
        case TK_STARSTAR: return 12u;
        default: return 0u;
    }
}

u32 parse_binary(PState& ps, u32 minPrec, bool allowIn, LangDiag& d, char* mb, u32 mc) noexcept {
    u32 lhs = parse_unary(ps, d, mb, mc);
    while (ps[6] == 0u) {
        const TokKind op = pk(ps);
        if (!allowIn && op == TK_IN) break;
        const u32 prec = bin_prec(op);
        if (prec == 0u || prec < minPrec) break;
        bump(ps);
        const u32 nextMin = (op == TK_STARSTAR) ? prec : (prec + 1u);
        const u32 rhs = parse_binary(ps, nextMin, allowIn, d, mb, mc);
        const u8 kind = (op == TK_AND || op == TK_OR || op == TK_QQ) ? AST_LOGICAL : AST_BINARY;
        lhs = p_alloc_node(ps[2], kind, static_cast<u8>(op), lhs, rhs);
    }
    return lhs;
}

u32 parse_assign_impl(PState& ps, bool allowIn, LangDiag& d, char* mb, u32 mc) noexcept {
    if (is_arrow_ahead(ps)) return parse_primary(ps, d, mb, mc);
    u32 lhs = parse_binary(ps, 1u, allowIn, d, mb, mc);
    if (eat(ps, TK_QMARK)) {
        const u32 tExpr = parse_assign_impl(ps, true, d, mb, mc);
        expect_tk(ps, TK_COLON, d, mb, mc, StringSpan{"Expected ':' in ternary", 23u});
        const u32 fExpr = parse_assign_impl(ps, allowIn, d, mb, mc);
        return p_alloc_node(ps[2], AST_COND, 0u, lhs, tExpr, fExpr);
    }
    const TokKind k = pk(ps);
    if (k >= TK_ASSIGN && k <= TK_QQ_EQ) {
        bump(ps);
        const u32 rhs = parse_assign_impl(ps, allowIn, d, mb, mc);
        return p_alloc_node(ps[2], AST_ASSIGN, static_cast<u8>(k), lhs, rhs);
    }
    return lhs;
}

u32 parse_assign(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    return parse_assign_impl(ps, true, d, mb, mc);
}

u32 parse_expr(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    u32 e = parse_assign(ps, d, mb, mc);
    if (pk(ps) != TK_COMMA) return e;
    u32 head = INVALID_U32, tail = INVALID_U32;
    p_push_link(ps[3], head, tail, e);
    while (eat(ps, TK_COMMA)) {
        p_push_link(ps[3], head, tail, parse_assign(ps, d, mb, mc));
    }
    return p_alloc_node(ps[2], AST_SEQ, 0u, head);
}

u32 parse_block(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    expect_tk(ps, TK_LBRACE, d, mb, mc, StringSpan{"Expected '{'", 12u});
    u32 head = INVALID_U32, tail = INVALID_U32;
    while (pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
        p_push_link(ps[3], head, tail, parse_stmt(ps, d, mb, mc));
    }
    expect_tk(ps, TK_RBRACE, d, mb, mc, StringSpan{"Expected '}'", 12u});
    return p_alloc_node(ps[2], AST_BLOCK, 0u, head);
}

u32 parse_var_decl(PState& ps, u8 declKind, bool allowIn, LangDiag& d, char* mb, u32 mc) noexcept {
    u32 head = INVALID_U32, tail = INVALID_U32;
    while (ps[6] == 0u) {
        const u32 pat = parse_pattern(ps, d, mb, mc);
        u32 init = INVALID_U32;
        if (eat(ps, TK_ASSIGN)) init = parse_assign_impl(ps, allowIn, d, mb, mc);
        p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_VAR_DECL, declKind, pat, init));
        if (!eat(ps, TK_COMMA)) break;
    }
    return p_alloc_node(ps[2], AST_BLOCK, 1u, head); // flags=1 => var decl list (no new scope)
}

u32 parse_stmt(PState& ps, LangDiag& d, char* mb, u32 mc) noexcept {
    if (ps[7] >= JS_MAX_DEPTH) { p_error(ps, d, mb, mc, StringSpan{"JS nesting limit", 16u}); return 0u; }
    ++ps[7];
    u32 res = 0u;
    const TokKind k = pk(ps);

    if (eat(ps, TK_SEMI)) {
        res = p_alloc_node(ps[2], AST_NOP);
    } else if (k == TK_LBRACE) {
        res = parse_block(ps, d, mb, mc);
    } else if (k == TK_VAR || k == TK_LET || k == TK_CONST) {
        bump(ps);
        res = parse_var_decl(ps, static_cast<u8>(k), true, d, mb, mc);
        eat_semi(ps);
    } else if (k == TK_FUNCTION || (k == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "async") && pk(ps, 1u) == TK_FUNCTION && !((p_toks()[ps[0] + 1u][0] & 256u) != 0u))) {
        if (k == TK_IDENT) bump(ps);
        bump(ps);
        res = parse_fn_body(ps, 0u, 0u, false, d, mb, mc);
    } else if (k == TK_CLASS) {
        bump(ps);
        res = parse_class_body(ps, d, mb, mc);
    } else if (k == TK_IF) {
        bump(ps);
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '(' after if", 21u});
        const u32 cond = parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        const u32 thenS = parse_stmt(ps, d, mb, mc);
        const u32 elseS = eat(ps, TK_ELSE) ? parse_stmt(ps, d, mb, mc) : INVALID_U32;
        res = p_alloc_node(ps[2], AST_IF, 0u, cond, thenS, elseS);
    } else if (k == TK_WHILE) {
        bump(ps);
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '(' after while", 24u});
        const u32 cond = parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        const u32 body = parse_stmt(ps, d, mb, mc);
        res = p_alloc_node(ps[2], AST_WHILE, 0u, cond, body);
    } else if (k == TK_DO) {
        bump(ps);
        const u32 body = parse_stmt(ps, d, mb, mc);
        expect_tk(ps, TK_WHILE, d, mb, mc, StringSpan{"Expected 'while'", 16u});
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '('", 12u});
        const u32 cond = parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        eat_semi(ps);
        res = p_alloc_node(ps[2], AST_DO_WHILE, 0u, body, cond);
    } else if (k == TK_FOR) {
        bump(ps);
        eat(ps, TK_AWAIT); // for await (const x of y)
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '(' after for", 22u});
        u32 init = INVALID_U32;
        bool isForOf = false, isForIn = false;
        u32 iterTarget = 0u;
        if (pk(ps) != TK_SEMI) {
            if (pk(ps) == TK_VAR || pk(ps) == TK_LET || pk(ps) == TK_CONST) {
                const TokKind dk = static_cast<TokKind>(bump(ps)[0] & 0xFFu);
                const u32 pat = parse_pattern(ps, d, mb, mc);
                if (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "of")) {
                    bump(ps); isForOf = true; iterTarget = pat;
                } else if (eat(ps, TK_IN)) {
                    isForIn = true; iterTarget = pat;
                } else {
                    u32 head = INVALID_U32, tail = INVALID_U32;
                    u32 iv = eat(ps, TK_ASSIGN) ? parse_assign_impl(ps, false, d, mb, mc) : INVALID_U32;
                    p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_VAR_DECL, static_cast<u8>(dk), pat, iv));
                    while (eat(ps, TK_COMMA)) {
                        const u32 p2 = parse_pattern(ps, d, mb, mc);
                        const u32 iv2 = eat(ps, TK_ASSIGN) ? parse_assign_impl(ps, false, d, mb, mc) : INVALID_U32;
                        p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_VAR_DECL, static_cast<u8>(dk), p2, iv2));
                    }
                    init = p_alloc_node(ps[2], AST_BLOCK, 1u, head);
                }
            } else {
                const u32 lhs = parse_assign_impl(ps, false, d, mb, mc);
                if (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "of")) {
                    bump(ps); isForOf = true; iterTarget = lhs;
                } else if (eat(ps, TK_IN)) {
                    isForIn = true; iterTarget = lhs;
                } else {
                    if (pk(ps) == TK_COMMA) {
                        u32 h = INVALID_U32, t = INVALID_U32;
                        p_push_link(ps[3], h, t, lhs);
                        while (eat(ps, TK_COMMA)) p_push_link(ps[3], h, t, parse_assign_impl(ps, false, d, mb, mc));
                        init = p_alloc_node(ps[2], AST_SEQ, 0u, h);
                    } else init = lhs;
                }
            }
        }
        if (isForOf || isForIn) {
            const u32 iterExpr = parse_expr(ps, d, mb, mc);
            expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            const u32 body = parse_stmt(ps, d, mb, mc);
            res = p_alloc_node(ps[2], isForOf ? AST_FOR_OF : AST_FOR_IN, 0u, iterTarget, iterExpr, body);
        } else {
            expect_tk(ps, TK_SEMI, d, mb, mc, StringSpan{"Expected ';' in for", 19u});
            const u32 cond = (pk(ps) != TK_SEMI) ? parse_expr(ps, d, mb, mc) : INVALID_U32;
            expect_tk(ps, TK_SEMI, d, mb, mc, StringSpan{"Expected ';' in for", 19u});
            const u32 upd = (pk(ps) != TK_RPAREN) ? parse_expr(ps, d, mb, mc) : INVALID_U32;
            expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            const u32 body = parse_stmt(ps, d, mb, mc);
            res = p_alloc_node(ps[2], AST_FOR, 0u, init, cond, upd, body);
        }
    } else if (k == TK_SWITCH) {
        bump(ps);
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '('", 12u});
        const u32 disc = parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        expect_tk(ps, TK_LBRACE, d, mb, mc, StringSpan{"Expected '{'", 12u});
        u32 head = INVALID_U32, tail = INVALID_U32;
        while (pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
            u32 test = INVALID_U32;
            if (eat(ps, TK_CASE)) test = parse_expr(ps, d, mb, mc);
            else if (eat(ps, TK_DEFAULT)) test = INVALID_U32;
            else { p_error(ps, d, mb, mc, StringSpan{"Expected case/default", 21u}); break; }
            expect_tk(ps, TK_COLON, d, mb, mc, StringSpan{"Expected ':'", 12u});
            u32 ch = INVALID_U32, ct = INVALID_U32;
            while (pk(ps) != TK_CASE && pk(ps) != TK_DEFAULT && pk(ps) != TK_RBRACE && pk(ps) != TK_EOF && ps[6] == 0u) {
                p_push_link(ps[3], ch, ct, parse_stmt(ps, d, mb, mc));
            }
            p_push_link(ps[3], head, tail, p_alloc_node(ps[2], AST_CASE, 0u, test, ch));
        }
        expect_tk(ps, TK_RBRACE, d, mb, mc, StringSpan{"Expected '}'", 12u});
        res = p_alloc_node(ps[2], AST_SWITCH, 0u, disc, head);
    } else if (k == TK_RETURN) {
        bump(ps);
        u32 arg = INVALID_U32;
        if (!nl_before(ps) && pk(ps) != TK_SEMI && pk(ps) != TK_RBRACE && pk(ps) != TK_EOF) {
            arg = parse_expr(ps, d, mb, mc);
        }
        eat_semi(ps);
        res = p_alloc_node(ps[2], AST_RETURN, 0u, arg);
    } else if (k == TK_THROW) {
        bump(ps);
        const u32 arg = parse_expr(ps, d, mb, mc);
        eat_semi(ps);
        res = p_alloc_node(ps[2], AST_THROW, 0u, arg);
    } else if (k == TK_BREAK || k == TK_CONTINUE) {
        bump(ps);
        if (!nl_before(ps) && pk(ps) == TK_IDENT) bump(ps);
        eat_semi(ps);
        res = p_alloc_node(ps[2], (k == TK_BREAK) ? AST_BREAK : AST_CONTINUE);
    } else if (k == TK_TRY) {
        bump(ps);
        const u32 tryB = parse_block(ps, d, mb, mc);
        u32 catchPat = INVALID_U32, catchB = INVALID_U32, finB = INVALID_U32;
        if (eat(ps, TK_CATCH)) {
            if (eat(ps, TK_LPAREN)) {
                catchPat = parse_pattern(ps, d, mb, mc);
                expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
            }
            catchB = parse_block(ps, d, mb, mc);
        }
        if (eat(ps, TK_FINALLY)) finB = parse_block(ps, d, mb, mc);
        res = p_alloc_node(ps[2], AST_TRY, 0u, tryB, catchPat, catchB, finB);
    } else if (k == TK_IMPORT) {
        // ES module import declaration (tolerated cleanly for arbitrary JS files!)
        if (pk(ps, 1u) == TK_LPAREN || pk(ps, 1u) == TK_DOT) {
            res = p_alloc_node(ps[2], AST_EXPR_STMT, 0u, parse_expr(ps, d, mb, mc));
            eat_semi(ps);
        } else {
            bump(ps);
            u32 bDepth = 0u;
            while (pk(ps) != TK_EOF) {
                if (pk(ps) == TK_LBRACE) ++bDepth;
                else if (pk(ps) == TK_RBRACE && bDepth > 0u) --bDepth;
                if (bDepth == 0u && pk(ps) == TK_STR) { bump(ps); break; }
                if (bDepth == 0u && pk(ps) == TK_SEMI) break;
                bump(ps);
            }
            // Optional import attributes `with { type: "json" }`
            if (pk(ps) == TK_WITH || (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "assert"))) {
                bump(ps);
                if (pk(ps) == TK_LBRACE) (void)parse_primary(ps, d, mb, mc);
            }
            eat_semi(ps);
            res = p_alloc_node(ps[2], AST_IMPORT);
        }
    } else if (k == TK_EXPORT) {
        bump(ps);
        if (eat(ps, TK_DEFAULT)) {
            if (pk(ps) == TK_FUNCTION || pk(ps) == TK_CLASS) res = parse_stmt(ps, d, mb, mc);
            else { res = p_alloc_node(ps[2], AST_EXPORT, 0u, parse_assign(ps, d, mb, mc)); eat_semi(ps); }
        } else if (pk(ps) == TK_VAR || pk(ps) == TK_LET || pk(ps) == TK_CONST || pk(ps) == TK_FUNCTION || pk(ps) == TK_CLASS ||
                   (pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "async") && pk(ps, 1u) == TK_FUNCTION)) {
            res = parse_stmt(ps, d, mb, mc);
        } else {
            // export { a, b } [from '...'] or export * [as ns] from '...'
            u32 bDepth = 0u;
            while (pk(ps) != TK_EOF) {
                if (pk(ps) == TK_LBRACE) ++bDepth;
                else if (pk(ps) == TK_RBRACE) {
                    if (bDepth > 0u) --bDepth;
                    bump(ps);
                    if (bDepth == 0u && !(pk(ps) == TK_IDENT && eq_lit(tok_str(cur_tok(ps)), "from"))) break;
                    continue;
                }
                if (bDepth == 0u && pk(ps) == TK_SEMI) break;
                if (bDepth == 0u && pk(ps) == TK_STR) { bump(ps); break; }
                bump(ps);
            }
            eat_semi(ps);
            res = p_alloc_node(ps[2], AST_EXPORT);
        }
    } else if (k == TK_DEBUGGER) {
        bump(ps); eat_semi(ps); res = p_alloc_node(ps[2], AST_NOP);
    } else if (k == TK_WITH) {
        bump(ps);
        expect_tk(ps, TK_LPAREN, d, mb, mc, StringSpan{"Expected '('", 12u});
        (void)parse_expr(ps, d, mb, mc);
        expect_tk(ps, TK_RPAREN, d, mb, mc, StringSpan{"Expected ')'", 12u});
        res = parse_stmt(ps, d, mb, mc);
    } else if (k == TK_IDENT && pk(ps, 1u) == TK_COLON) {
        bump(ps); bump(ps);
        res = p_alloc_node(ps[2], AST_LABELED, 0u, parse_stmt(ps, d, mb, mc));
    } else {
        const u32 e = parse_expr(ps, d, mb, mc);
        eat_semi(ps);
        res = p_alloc_node(ps[2], AST_EXPR_STMT, 0u, e);
    }
    --ps[7];
    return res;
}

bool parse_js_program(
    StringSpan src, u32 tabId, u32& outRootAst, PState& ps,
    LangDiag& outDiag, char* outDiagMsg, u32 diagCap
) noexcept {
    ps = PState{{0u, 0u, 0u, 0u, 0u, tabId, 0u, 0u}};
    if (!lex_js(src, tabId, ps[1], ps[4], outDiag, outDiagMsg, diagCap)) return false;
    u32 head = INVALID_U32, tail = INVALID_U32;
    while (pk(ps) != TK_EOF && ps[6] == 0u) {
        p_push_link(ps[3], head, tail, parse_stmt(ps, outDiag, outDiagMsg, diagCap));
    }
    if (ps[6] != 0u) return false;
    outRootAst = p_alloc_node(ps[2], AST_PROGRAM, 0u, head);
    return true;
}

// ============================================================================
// PART 2: OMNIPOTENT COMPILE-TIME JS EVALUATOR + VM BYTECODE LOWERER
// (Runs once at Cold Path on LangCtx::domNodes & cssRules — ZERO runtime JS!)
// ============================================================================
// Anonymous pools for evaluator (0 new structs!):
//   EnvRec: [0]=parentEnv, [1]=firstBinding
using EnvRec  = MultiArray<u32, 2>;
//   BindRec: [0]=nameOff, [1]=nameLen, [2]=valIdx, [3]=nextBind
using BindRec = MultiArray<u32, 4>;
//   ObjRec: [0]=firstProp
using ObjRec  = MultiArray<u32, 1>;
//   ArrRec: [0]=firstElem, [1]=lastElem, [2]=length
using ArrRec  = MultiArray<u32, 3>;
//   ArrEl:  [0]=valIdx, [1]=nextElem
using ArrEl   = MultiArray<u32, 2>;

MultiArray<JsVal[], 2048>&  e_vals() noexcept  { static MultiArray<JsVal[], 2048> a{}; return a; }
MultiArray<EnvRec[], 256>&  e_envs() noexcept  { static MultiArray<EnvRec[], 256> a{}; return a; }
MultiArray<BindRec[], 1024>& e_binds() noexcept { static MultiArray<BindRec[], 1024> a{}; return a; }
MultiArray<ObjRec[], 512>&  e_objs() noexcept  { static MultiArray<ObjRec[], 512> a{}; return a; }
MultiArray<ArrRec[], 512>&  e_arrs() noexcept  { static MultiArray<ArrRec[], 512> a{}; return a; }
MultiArray<ArrEl[], 2048>&  e_aels() noexcept  { static MultiArray<ArrEl[], 2048> a{}; return a; }
MultiArray<char[], 16384>&  e_strs() noexcept  { static MultiArray<char[], 16384> a{}; return a; }

// EState: [0]=valUsed, [1]=envUsed, [2]=bindUsed, [3]=objUsed, [4]=arrUsed, [5]=aelUsed,
//         [6]=strUsed, [7]=steps, [8]=flowCtrl(0=norm,1=ret,2=brk,3=cont,4=throw),
//         [9]=flowValIdx, [10]=activeRegimeIdx, [11]=rngState, [12]=boundThisDom, [13]=tabId
using EState = MultiArray<u32, 14>;

enum NativeFnId : u32 {
    NF_NONE = 0u,
    // Document / global
    NF_DOC_QS, NF_DOC_QSA, NF_DOC_BY_ID, NF_DOC_BY_CLS, NF_DOC_BY_TAG, NF_DOC_CREATE, NF_DOC_CREATE_TEXT,
    NF_AT_REGIME, NF_STYLE_RULE,
    // Element DOM
    NF_EL_QS, NF_EL_QSA, NF_EL_MATCHES, NF_EL_APPEND, NF_EL_PREPEND, NF_EL_INSERT_BEFORE,
    NF_EL_REMOVE, NF_EL_REMOVE_CHILD, NF_EL_REPLACE_CHILDREN, NF_EL_CLONE,
    NF_EL_SET_ATTR, NF_EL_GET_ATTR, NF_EL_REM_ATTR, NF_EL_HAS_ATTR,
    NF_EL_SPLIT_CHARS, NF_EL_SPLIT_WORDS, NF_EL_ADD_TEXT,
    NF_EL_ANIMATE, NF_EL_ON_FRAME, NF_EL_ON_EVAL_UNIT, NF_EL_ON_ADD,
    // Style & ClassList
    NF_STYLE_SET_PROP, NF_STYLE_GET_PROP, NF_STYLE_REM_PROP,
    NF_CL_ADD, NF_CL_REMOVE, NF_CL_TOGGLE, NF_CL_CONTAINS,
    // Stdlib: Math, Global, Object, Array, String
    NF_MATH_SIN, NF_MATH_COS, NF_MATH_TAN, NF_MATH_ASIN, NF_MATH_ACOS, NF_MATH_ATAN, NF_MATH_ATAN2,
    NF_MATH_ABS, NF_MATH_FLOOR, NF_MATH_CEIL, NF_MATH_ROUND, NF_MATH_TRUNC, NF_MATH_SQRT,
    NF_MATH_POW, NF_MATH_EXP, NF_MATH_LOG, NF_MATH_LOG2, NF_MATH_MIN, NF_MATH_MAX, NF_MATH_SIGN, NF_MATH_RANDOM,
    NF_CLAMP, NF_MIX, NF_SMOOTHSTEP,
    NF_NUMBER, NF_PARSE_INT, NF_PARSE_FLOAT, NF_STRING, NF_BOOLEAN, NF_IS_NAN, NF_IS_FINITE, NF_NOOP,
    NF_OBJ_KEYS, NF_OBJ_VALUES, NF_OBJ_ENTRIES, NF_OBJ_ASSIGN,
    NF_ARR_IS_ARRAY, NF_ARR_FROM,
    // Array prototype
    NF_A_PUSH, NF_A_POP, NF_A_SHIFT, NF_A_UNSHIFT, NF_A_SLICE, NF_A_SPLICE, NF_A_CONCAT, NF_A_JOIN,
    NF_A_REVERSE, NF_A_INDEX_OF, NF_A_INCLUDES, NF_A_FOR_EACH, NF_A_MAP, NF_A_FILTER,
    NF_A_FIND, NF_A_FIND_INDEX, NF_A_SOME, NF_A_EVERY, NF_A_REDUCE,
    // String prototype
    NF_S_SPLIT, NF_S_TRIM, NF_S_SLICE, NF_S_SUBSTRING, NF_S_UPPER, NF_S_LOWER,
    NF_S_REPLACE, NF_S_REPLACE_ALL, NF_S_INCLUDES, NF_S_STARTS_WITH, NF_S_ENDS_WITH,
    NF_S_INDEX_OF, NF_S_CHAR_AT, NF_S_CHAR_CODE_AT, NF_S_REPEAT, NF_S_PAD_START, NF_S_PAD_END
};

inline u32 e_intern(EState& es, const char* s, u32 len) noexcept {
    auto& ps = e_strs();
    if (es[6] + len + 1u > ps.capacity()) ps.ensure_capacity(es[6] + len + 4096u);
    const u32 off = es[6];
    if (s && len > 0u) std::memcpy(ps.data() + off, s, len);
    ps[off + len] = '\0';
    es[6] += len + 1u;
    return off;
}
inline StringSpan e_str(const JsVal& v) noexcept {
    if ((v[0] & 0xFFu) != JV_STR || v[2] == 0u) return StringSpan{};
    return StringSpan{e_strs().data() + v[1], v[2]};
}
inline u32 e_alloc_val(EState& es, const JsVal& v) noexcept {
    auto& vs = e_vals();
    if (es[0] >= vs.capacity()) vs.ensure_zeroed(es[0] + 1024u);
    const u32 id = es[0]++;
    vs[id] = v;
    return id;
}
inline u32 e_new_env(EState& es, u32 parentEnv) noexcept {
    auto& envs = e_envs();
    if (es[1] >= envs.capacity()) envs.ensure_zeroed(es[1] + 128u);
    const u32 id = es[1]++;
    envs[id] = EnvRec{{parentEnv, INVALID_U32}};
    return id;
}
inline u32 e_new_obj(EState& es) noexcept {
    auto& objs = e_objs();
    if (es[3] >= objs.capacity()) objs.ensure_zeroed(es[3] + 256u);
    const u32 id = es[3]++;
    objs[id] = ObjRec{{INVALID_U32}};
    return id;
}
inline u32 e_new_arr(EState& es) noexcept {
    auto& arrs = e_arrs();
    if (es[4] >= arrs.capacity()) arrs.ensure_zeroed(es[4] + 256u);
    const u32 id = es[4]++;
    arrs[id] = ArrRec{{INVALID_U32, INVALID_U32, 0u}};
    return id;
}
inline void e_arr_push(EState& es, u32 arrId, const JsVal& v) noexcept {
    if (arrId >= es[4]) return;
    auto& aels = e_aels();
    if (es[5] >= aels.capacity()) aels.ensure_zeroed(es[5] + 1024u);
    const u32 vid = e_alloc_val(es, v);
    const u32 eid = es[5]++;
    aels[eid] = ArrEl{{vid, INVALID_U32}};
    auto& ar = e_arrs()[arrId];
    if (ar[1] == INVALID_U32) { ar[0] = eid; ar[1] = eid; }
    else                      { aels[ar[1]][1] = eid; ar[1] = eid; }
    ++ar[2];
}
inline JsVal e_arr_get(const EState& es, u32 arrId, u32 idx) noexcept {
    if (arrId >= es[4] || idx >= e_arrs()[arrId][2]) return v_undef();
    u32 cur = e_arrs()[arrId][0];
    for (u32 i = 0u; i < idx && cur != INVALID_U32; ++i) cur = e_aels()[cur][1];
    return (cur != INVALID_U32) ? e_vals()[e_aels()[cur][0]] : v_undef();
}
inline void e_arr_set(EState& es, u32 arrId, u32 idx, const JsVal& v) noexcept {
    if (arrId >= es[4]) return;
    while (e_arrs()[arrId][2] <= idx) e_arr_push(es, arrId, v_undef());
    u32 cur = e_arrs()[arrId][0];
    for (u32 i = 0u; i < idx && cur != INVALID_U32; ++i) cur = e_aels()[cur][1];
    if (cur != INVALID_U32) e_vals()[e_aels()[cur][0]] = v;
}

inline void e_env_define(EState& es, u32 envId, StringSpan name, const JsVal& val) noexcept {
    if (envId >= es[1]) return;
    // Update if already in this exact env
    u32 cur = e_envs()[envId][1];
    while (cur != INVALID_U32) {
        const BindRec b = e_binds()[cur];
        if (b[1] == name.length && std::memcmp(e_strs().data() + b[0], name.data, name.length) == 0) {
            e_vals()[b[2]] = val;
            return;
        }
        cur = b[3];
    }
    auto& binds = e_binds();
    if (es[2] >= binds.capacity()) binds.ensure_zeroed(es[2] + 512u);
    const u32 nOff = e_intern(es, name.data, name.length);
    const u32 vIdx = e_alloc_val(es, val);
    const u32 bid = es[2]++;
    binds[bid] = BindRec{{nOff, name.length, vIdx, e_envs()[envId][1]}};
    e_envs()[envId][1] = bid;
}

inline JsVal e_env_get(const EState& es, u32 envId, StringSpan name, bool* found = nullptr) noexcept {
    u32 e = envId;
    while (e != INVALID_U32 && e < es[1]) {
        u32 cur = e_envs()[e][1];
        while (cur != INVALID_U32) {
            const BindRec b = e_binds()[cur];
            if (b[1] == name.length && std::memcmp(e_strs().data() + b[0], name.data, name.length) == 0) {
                if (found) *found = true;
                return e_vals()[b[2]];
            }
            cur = b[3];
        }
        e = e_envs()[e][0];
    }
    if (found) *found = false;
    return v_undef();
}

inline void e_env_set(EState& es, u32 envId, StringSpan name, const JsVal& val) noexcept {
    u32 e = envId;
    while (e != INVALID_U32 && e < es[1]) {
        u32 cur = e_envs()[e][1];
        while (cur != INVALID_U32) {
            const BindRec b = e_binds()[cur];
            if (b[1] == name.length && std::memcmp(e_strs().data() + b[0], name.data, name.length) == 0) {
                e_vals()[b[2]] = val;
                return;
            }
            cur = b[3];
        }
        e = e_envs()[e][0];
    }
    e_env_define(es, envId, name, val);
}

inline void e_obj_set(EState& es, u32 objId, StringSpan key, const JsVal& val) noexcept {
    if (objId >= es[3]) return;
    u32 cur = e_objs()[objId][0];
    while (cur != INVALID_U32) {
        const BindRec b = e_binds()[cur];
        if (b[1] == key.length && std::memcmp(e_strs().data() + b[0], key.data, key.length) == 0) {
            e_vals()[b[2]] = val;
            return;
        }
        cur = b[3];
    }
    auto& binds = e_binds();
    if (es[2] >= binds.capacity()) binds.ensure_zeroed(es[2] + 512u);
    const u32 kOff = e_intern(es, key.data, key.length);
    const u32 vIdx = e_alloc_val(es, val);
    const u32 bid = es[2]++;
    binds[bid] = BindRec{{kOff, key.length, vIdx, e_objs()[objId][0]}};
    e_objs()[objId][0] = bid;
}

inline JsVal e_obj_get(const EState& es, u32 objId, StringSpan key, bool* found = nullptr) noexcept {
    if (objId >= es[3]) { if (found) *found = false; return v_undef(); }
    u32 cur = e_objs()[objId][0];
    while (cur != INVALID_U32) {
        const BindRec b = e_binds()[cur];
        if (b[1] == key.length && std::memcmp(e_strs().data() + b[0], key.data, key.length) == 0) {
            if (found) *found = true;
            return e_vals()[b[2]];
        }
        cur = b[3];
    }
    if (found) *found = false;
    return v_undef();
}

// Type conversions
inline bool to_bool(const JsVal& v) noexcept {
    switch (v[0] & 0xFFu) {
        case JV_UNDEF: case JV_NULL: return false;
        case JV_BOOL: return v[1] != 0u;
        case JV_NUM: { const double d = v_as_num_raw(v); return d != 0.0 && !std::isnan(d); }
        case JV_STR: return v[2] > 0u;
        default: return true;
    }
}

inline double parse_num_span(StringSpan s) noexcept {
    u32 a = 0u;
    while (a < s.length && is_ws(s.data[a])) ++a;
    u32 b = s.length;
    while (b > a && is_ws(s.data[b - 1u])) --b;
    if (a == b) return 0.0;
    MultiArray<char, 64> buf{};
    u32 w = 0u;
    for (u32 i = a; i < b && w < 63u; ++i) {
        if (s.data[i] != '_' && !(i + 1u == b && s.data[i] == 'n')) buf[w++] = s.data[i];
    }
    buf[w] = '\0';
    if (w >= 2u && buf[0] == '0' && (buf[1] == 'x' || buf[1] == 'X')) {
        return static_cast<double>(std::strtoull(buf.data() + 2, nullptr, 16));
    }
    if (w >= 2u && buf[0] == '0' && (buf[1] == 'b' || buf[1] == 'B')) {
        return static_cast<double>(std::strtoull(buf.data() + 2, nullptr, 2));
    }
    if (w >= 2u && buf[0] == '0' && (buf[1] == 'o' || buf[1] == 'O')) {
        return static_cast<double>(std::strtoull(buf.data() + 2, nullptr, 8));
    }
    char* ep = nullptr;
    const double d = std::strtod(buf.data(), &ep);
    return (ep && ep != buf.data() && *ep == '\0') ? d : static_cast<double>(NAN);
}

inline double to_num(const JsVal& v) noexcept {
    switch (v[0] & 0xFFu) {
        case JV_UNDEF: return static_cast<double>(NAN);
        case JV_NULL:  return 0.0;
        case JV_BOOL:  return v[1] ? 1.0 : 0.0;
        case JV_NUM:   return v_as_num_raw(v);
        case JV_STR:   return parse_num_span(e_str(v));
        default:       return static_cast<double>(NAN);
    }
}

inline JsVal to_str_val(EState& es, const JsVal& v) noexcept {
    switch (v[0] & 0xFFu) {
        case JV_STR: return v;
        case JV_UNDEF: return v_str(e_intern(es, "undefined", 9u), 9u);
        case JV_NULL:  return v_str(e_intern(es, "null", 4u), 4u);
        case JV_BOOL:  return v[1] ? v_str(e_intern(es, "true", 4u), 4u) : v_str(e_intern(es, "false", 5u), 5u);
        case JV_NUM: {
            const double d = v_as_num_raw(v);
            if (std::isnan(d)) return v_str(e_intern(es, "NaN", 3u), 3u);
            if (!std::isfinite(d)) return d < 0.0 ? v_str(e_intern(es, "-Infinity", 9u), 9u) : v_str(e_intern(es, "Infinity", 8u), 8u);
            MultiArray<char, 48> b{};
            const int n = std::snprintf(b.data(), b.size(), "%.12g", d);
            const u32 len = (n > 0 && static_cast<u32>(n) < 48u) ? static_cast<u32>(n) : 0u;
            return v_str(e_intern(es, b.data(), len), len);
        }
        case JV_ARR: {
            MultiArray<char[], 256> out{};
            u32 len = 0u;
            const u32 cnt = e_arrs()[v[1]][2];
            for (u32 i = 0u; i < cnt; ++i) {
                if (i > 0u) { if (len + 2u > out.capacity()) out.ensure_capacity(len + 64u); out[len++] = ','; }
                const JsVal s = to_str_val(es, e_arr_get(es, v[1], i));
                const StringSpan sp = e_str(s);
                if (len + sp.length + 2u > out.capacity()) out.ensure_capacity(len + sp.length + 64u);
                if (sp.length > 0u) std::memcpy(out.data() + len, sp.data, sp.length);
                len += sp.length;
            }
            return v_str(e_intern(es, out.data(), len), len);
        }
        default: return v_str(e_intern(es, "[object]", 8u), 8u);
    }
}

inline bool strict_eq(const JsVal& a, const JsVal& b) noexcept {
    const u8 ka = static_cast<u8>(a[0] & 0xFFu);
    const u8 kb = static_cast<u8>(b[0] & 0xFFu);
    if (ka != kb) return false;
    switch (ka) {
        case JV_UNDEF: case JV_NULL: return true;
        case JV_BOOL: return a[1] == b[1];
        case JV_NUM: return v_as_num_raw(a) == v_as_num_raw(b);
        case JV_STR: {
            const StringSpan sa = e_str(a), sb = e_str(b);
            return sa.length == sb.length && (sa.length == 0u || std::memcmp(sa.data, sb.data, sa.length) == 0);
        }
        default: return a[1] == b[1];
    }
}

// ── UTF-8 Grapheme Cluster Helpers (Vietnamese Diacritic Safe!) ──────────────
[[nodiscard]] inline bool is_utf8_combining(u32 cp) noexcept {
    return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

inline u32 next_grapheme_end(const char* s, u32 pos, u32 len) noexcept {
    auto step_cp = [&](u32 p, u32& cp) noexcept -> u32 {
        const u8 b0 = static_cast<u8>(s[p]);
        if (b0 < 0x80u) { cp = b0; return p + 1u; }
        if ((b0 & 0xE0u) == 0xC0u && p + 1u < len) {
            cp = ((b0 & 0x1Fu) << 6u) | (static_cast<u8>(s[p + 1u]) & 0x3Fu); return p + 2u;
        }
        if ((b0 & 0xF0u) == 0xE0u && p + 2u < len) {
            cp = ((b0 & 0x0Fu) << 12u) | ((static_cast<u8>(s[p + 1u]) & 0x3Fu) << 6u) | (static_cast<u8>(s[p + 2u]) & 0x3Fu); return p + 3u;
        }
        if ((b0 & 0xF8u) == 0xF0u && p + 3u < len) {
            cp = ((b0 & 0x07u) << 18u) | ((static_cast<u8>(s[p + 1u]) & 0x3Fu) << 12u) |
                 ((static_cast<u8>(s[p + 2u]) & 0x3Fu) << 6u) | (static_cast<u8>(s[p + 3u]) & 0x3Fu); return p + 4u;
        }
        cp = b0; return p + 1u;
    };
    u32 cp = 0u;
    u32 end = step_cp(pos, cp);
    while (end < len) {
        u32 ncp = 0u;
        const u32 nend = step_cp(end, ncp);
        if (is_utf8_combining(ncp)) end = nend;
        else break;
    }
    return end;
}

// ── DOM Text & Per-Character Helpers ─────────────────────────────────────────
void collect_dom_text(const LangCtx& ctx, u32 node, MultiArray<char[], 256>& out, u32& len, u32 depth = 0u) noexcept {
    if (node >= ctx.domNodeUsed || depth > 64u) return;
    const u8 kind = static_cast<u8>(ctx.domNodes[node][0] & 0xFFu);
    if (kind == DOM_TEXT) {
        const StringSpan sp = ctx.str(ctx.domNodes[node][1], ctx.domNodes[node][2]);
        if (sp.length > 0u) {
            if (len + sp.length + 2u > out.capacity()) out.ensure_capacity(len + sp.length + 128u);
            std::memcpy(out.data() + len, sp.data, sp.length);
            len += sp.length;
        }
        return;
    }
    if (kind == DOM_ELEMENT && ieq_lit(ctx.str(ctx.domNodes[node][1], ctx.domNodes[node][2]), "br")) {
        if (len + 2u > out.capacity()) out.ensure_capacity(len + 64u);
        out[len++] = '\n';
        return;
    }
    u32 ch = ctx.domNodes[node][4];
    while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
        collect_dom_text(ctx, ch, out, len, depth + 1u);
        ch = ctx.domNodes[ch][6];
    }
}

void query_dom_recursive(
    const LangCtx& ctx, EState& es, u32 root, StringSpan sel, bool firstOnly, u32 outArrId, u32& firstHit, u32 depth = 0u
) noexcept {
    if (root >= ctx.domNodeUsed || depth > 64u) return;
    if (firstOnly && firstHit != INVALID_U32) return;
    u32 ch = ctx.domNodes[root][4];
    while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
        if ((ctx.domNodes[ch][0] & 0xFFu) == DOM_ELEMENT) {
            u32 sa = 0u, sb = 0u, sc = 0u;
            if (css_selector_matches(ctx, ch, sel, sa, sb, sc)) {
                if (firstOnly) { firstHit = ch; return; }
                e_arr_push(es, outArrId, v_dom(ch));
            }
            query_dom_recursive(ctx, es, ch, sel, firstOnly, outArrId, firstHit, depth + 1u);
            if (firstOnly && firstHit != INVALID_U32) return;
        }
        ch = ctx.domNodes[ch][6];
    }
}

// Split an element's text/spans into individual per-character <span> elements (UTF-8 grapheme safe!)
u32 dom_split_to_spans(LangCtx& ctx, EState& es, u32 domId, bool byWords) noexcept {
    const u32 arrId = e_new_arr(es);
    if (domId >= ctx.domNodeUsed) return arrId;
    // Collect existing text & inherit any per-span inline style attributes!
    // Snapshot child list first since we will replace children cleanly.
    MultiArray<char[], 256> txtBuf{};
    u32 txtLen = 0u;
    collect_dom_text(ctx, domId, txtBuf, txtLen);
    ctx.dom_clear_children(domId);

    u32 p = 0u;
    while (p < txtLen) {
        u32 segEnd = p;
        if (byWords) {
            const bool spRun = (txtBuf[p] == ' ' || txtBuf[p] == '\t' || txtBuf[p] == '\n');
            if (spRun) {
                while (segEnd < txtLen && (txtBuf[segEnd] == ' ' || txtBuf[segEnd] == '\t' || txtBuf[segEnd] == '\n')) ++segEnd;
            } else {
                while (segEnd < txtLen && txtBuf[segEnd] != ' ' && txtBuf[segEnd] != '\t' && txtBuf[segEnd] != '\n') ++segEnd;
            }
        } else {
            segEnd = next_grapheme_end(txtBuf.data(), p, txtLen);
        }
        const u32 spNode = ctx.alloc_dom_node(DOM_ELEMENT, StringSpan{"span", 4u}, 1u, 1u);
        ctx.domNodes[spNode][0] |= DOM_FLAG_JS_CREATED;
        const u32 tNode  = ctx.alloc_dom_node(DOM_TEXT, StringSpan{txtBuf.data() + p, segEnd - p}, 1u, 1u);
        ctx.dom_append(spNode, tNode);
        ctx.dom_append(domId, spNode);
        e_arr_push(es, arrId, v_dom(spNode));
        p = segEnd;
    }
    return arrId;
}

// ── JS AST -> StockCut vm::VM Expression Lowerer (for el.onFrame / onEval / onEvalUnit!) ──
void lower_ast_to_vm_expr(
    const EState& es, u32 envId, u32 astId, MultiArray<char[], 512>& out, u32& outLen, u32 depth = 0u
) noexcept {
    if (astId == INVALID_U32 || depth > 32u) return;
    auto app = [&](const char* s, u32 n) noexcept {
        if (n == 0u) return;
        if (outLen + n + 4u > out.capacity()) out.ensure_capacity(outLen + n + 256u);
        std::memcpy(out.data() + outLen, s, n);
        outLen += n;
        out[outLen] = '\0';
    };
    auto app_lit = [&](StringSpan sp) noexcept { app(sp.data, sp.length); };

    const JsNode nd = p_nodes()[astId];
    const u8 kind = static_cast<u8>(nd[0] & 0xFFu);
    const u8 op   = static_cast<u8>((nd[0] >> 8u) & 0xFFu);

    switch (kind) {
        case AST_BLOCK: {
            u32 cur = nd[1];
            while (cur != INVALID_U32) {
                lower_ast_to_vm_expr(es, envId, p_links()[cur][0], out, outLen, depth + 1u);
                app_lit(StringSpan{"; ", 2u});
                cur = p_links()[cur][1];
            }
            break;
        }
        case AST_EXPR_STMT:
            lower_ast_to_vm_expr(es, envId, nd[1], out, outLen, depth + 1u);
            break;
        case AST_RETURN:
            if (nd[1] != INVALID_U32) lower_ast_to_vm_expr(es, envId, nd[1], out, outLen, depth + 1u);
            break;
        case AST_VAR_DECL: {
            const JsNode pat = p_nodes()[nd[1]];
            if ((pat[0] & 0xFFu) == AST_IDENT && nd[2] != INVALID_U32) {
                const StringSpan nm = p_str(pat[1], pat[2]);
                app(nm.data, nm.length);
                app_lit(StringSpan{" = ", 3u});
                lower_ast_to_vm_expr(es, envId, nd[2], out, outLen, depth + 1u);
            }
            break;
        }
        case AST_ASSIGN: {
            // Map `el.style.opacity = ...` / `el.style.translateX = ...` / `u.dx = ...` -> VM output registers!
            const JsNode lhs = p_nodes()[nd[1]];
            StringSpan vmOut{};
            if ((lhs[0] & 0xFFu) == AST_MEMBER) {
                const StringSpan prop = p_str(lhs[2], lhs[3]);
                if (eq_lit(prop, "opacity") || eq_lit(prop, "alpha")) vmOut = StringSpan{"alpha", 5u};
                else if (eq_lit(prop, "translateX") || eq_lit(prop, "dx") || eq_lit(prop, "x")) vmOut = StringSpan{"dx", 2u};
                else if (eq_lit(prop, "translateY") || eq_lit(prop, "dy") || eq_lit(prop, "y")) vmOut = StringSpan{"dy", 2u};
                else if (eq_lit(prop, "scaleX") || eq_lit(prop, "sx") || eq_lit(prop, "scale")) vmOut = StringSpan{"sx", 2u};
                else if (eq_lit(prop, "scaleY") || eq_lit(prop, "sy")) vmOut = StringSpan{"sy", 2u};
                else if (eq_lit(prop, "rotate") || eq_lit(prop, "rot")) vmOut = StringSpan{"rot", 3u};
                else if (eq_lit(prop, "flow") || eq_lit(prop, "flowWeight")) vmOut = StringSpan{"flow", 4u};
                else if (eq_lit(prop, "r") || eq_lit(prop, "g") || eq_lit(prop, "b") || eq_lit(prop, "a")) vmOut = prop;
            } else if ((lhs[0] & 0xFFu) == AST_IDENT) {
                vmOut = p_str(lhs[1], lhs[2]);
            }
            if (!vmOut.empty()) {
                app(vmOut.data, vmOut.length);
                app_lit(StringSpan{" = ", 3u});
                lower_ast_to_vm_expr(es, envId, nd[2], out, outLen, depth + 1u);
                // If `scale` was assigned, also mirror sy = sx!
                if ((lhs[0] & 0xFFu) == AST_MEMBER && eq_lit(p_str(lhs[2], lhs[3]), "scale")) {
                    app_lit(StringSpan{"; sy = sx", 9u});
                }
            }
            break;
        }
        case AST_NUM: {
            const StringSpan ns = p_str(nd[1], nd[2]);
            app(ns.data, ns.length);
            break;
        }
        case AST_IDENT: {
            const StringSpan nm = p_str(nd[1], nd[2]);
            // Constant-fold closed-over outer JS numeric variables!
            bool found = false;
            const JsVal cv = e_env_get(es, envId, nm, &found);
            if (found && (cv[0] & 0xFFu) == JV_NUM) {
                MultiArray<char, 48> nb{};
                const int nl = std::snprintf(nb.data(), nb.size(), "%.9g", v_as_num_raw(cv));
                if (nl > 0) app(nb.data(), static_cast<u32>(nl));
            } else if (eq_lit(nm, "tMs") || eq_lit(nm, "timeMs") || eq_lit(nm, "time")) {
                app_lit(StringSpan{"tMs", 3u});
            } else if (eq_lit(nm, "t") || eq_lit(nm, "tSec")) {
                app_lit(StringSpan{"t", 1u});
            } else {
                app(nm.data, nm.length);
            }
            break;
        }
        case AST_MEMBER: {
            const StringSpan prop = p_str(nd[2], nd[3]);
            const JsNode obj = p_nodes()[nd[1]];
            if ((obj[0] & 0xFFu) == AST_IDENT && eq_lit(p_str(obj[1], obj[2]), "Math")) {
                if (eq_lit(prop, "PI")) app_lit(StringSpan{"3.14159265", 10u});
                else app(prop.data, prop.length);
            } else {
                app(prop.data, prop.length);
            }
            break;
        }
        case AST_CALL: {
            const JsNode cal = p_nodes()[nd[1]];
            if ((cal[0] & 0xFFu) == AST_MEMBER) {
                const StringSpan fn = p_str(cal[2], cal[3]);
                app(fn.data, fn.length);
            } else if ((cal[0] & 0xFFu) == AST_IDENT) {
                const StringSpan fn = p_str(cal[1], cal[2]);
                app(fn.data, fn.length);
            }
            app_lit(StringSpan{"(", 1u});
            u32 cur = nd[2];
            bool first = true;
            while (cur != INVALID_U32) {
                if (!first) app_lit(StringSpan{", ", 2u});
                first = false;
                lower_ast_to_vm_expr(es, envId, p_links()[cur][0], out, outLen, depth + 1u);
                cur = p_links()[cur][1];
            }
            app_lit(StringSpan{")", 1u});
            break;
        }
        case AST_UNARY: {
            if (op == TK_MINUS) app_lit(StringSpan{"(-", 2u});
            else if (op == TK_BANG) app_lit(StringSpan{"(!", 2u});
            else app_lit(StringSpan{"(", 1u});
            lower_ast_to_vm_expr(es, envId, nd[1], out, outLen, depth + 1u);
            app_lit(StringSpan{")", 1u});
            break;
        }
        case AST_BINARY:
        case AST_LOGICAL: {
            app_lit(StringSpan{"(", 1u});
            lower_ast_to_vm_expr(es, envId, nd[1], out, outLen, depth + 1u);
            switch (static_cast<TokKind>(op)) {
                case TK_PLUS:    app_lit(StringSpan{" + ", 3u}); break;
                case TK_MINUS:   app_lit(StringSpan{" - ", 3u}); break;
                case TK_STAR:    app_lit(StringSpan{" * ", 3u}); break;
                case TK_SLASH:   app_lit(StringSpan{" / ", 3u}); break;
                case TK_PERCENT: app_lit(StringSpan{" % ", 3u}); break;
                case TK_LT:      app_lit(StringSpan{" < ", 3u}); break;
                case TK_LE:      app_lit(StringSpan{" <= ", 4u}); break;
                case TK_GT:      app_lit(StringSpan{" > ", 3u}); break;
                case TK_GE:      app_lit(StringSpan{" >= ", 4u}); break;
                case TK_EQEQ: case TK_EQEQEQ: app_lit(StringSpan{" == ", 4u}); break;
                case TK_NEQ: case TK_NEQEQ:   app_lit(StringSpan{" != ", 4u}); break;
                case TK_AND:     app_lit(StringSpan{" && ", 4u}); break;
                case TK_OR:      app_lit(StringSpan{" || ", 4u}); break;
                default:         app_lit(StringSpan{" + ", 3u}); break;
            }
            lower_ast_to_vm_expr(es, envId, nd[2], out, outLen, depth + 1u);
            app_lit(StringSpan{")", 1u});
            break;
        }
        case AST_COND: {
            app_lit(StringSpan{"(", 1u});
            lower_ast_to_vm_expr(es, envId, nd[1], out, outLen, depth + 1u);
            app_lit(StringSpan{" ? ", 3u});
            lower_ast_to_vm_expr(es, envId, nd[2], out, outLen, depth + 1u);
            app_lit(StringSpan{" : ", 3u});
            lower_ast_to_vm_expr(es, envId, nd[3], out, outLen, depth + 1u);
            app_lit(StringSpan{")", 1u});
            break;
        }
        default: break;
    }
}

// Forward declarations for evaluator mutual recursion
JsVal eval_node(LangCtx& ctx, EState& es, u32 envId, u32 astId, u32 depth) noexcept;
JsVal call_value(LangCtx& ctx, EState& es, const JsVal& fnVal, const JsVal& thisVal, const JsVal* args, u32 argc, u32 depth) noexcept;
void  bind_pattern(LangCtx& ctx, EState& es, u32 envId, u32 patId, const JsVal& val, bool isDecl, u32 depth) noexcept;

inline void set_dom_prop(LangCtx& ctx, EState& es, u32 domId, StringSpan prop, const JsVal& val) noexcept {
    if (domId >= ctx.domNodeUsed) return;
    if (eq_lit(prop, "textContent") || eq_lit(prop, "innerText")) {
        const JsVal sv = to_str_val(es, val);
        const StringSpan sp = e_str(sv);
        ctx.dom_clear_children(domId);
        if (!sp.empty()) {
            const u32 tn = ctx.alloc_dom_node(DOM_TEXT, sp, 1u, 1u);
            ctx.dom_append(domId, tn);
        }
        return;
    }
    if (eq_lit(prop, "innerHTML")) {
        const JsVal sv = to_str_val(es, val);
        const StringSpan sp = e_str(sv);
        ctx.dom_clear_children(domId);
        if (!sp.empty()) {
            const u32 prevUsed = ctx.domNodeUsed;
            (void)parse_html_into(ctx, domId, sp, es[13], false);
            for (u32 ni = prevUsed; ni < ctx.domNodeUsed; ++ni) {
                ctx.domNodes[ni][0] |= DOM_FLAG_JS_CREATED;
            }
        }
        return;
    }
    if (eq_lit(prop, "id")) {
        const JsVal sv = to_str_val(es, val);
        ctx.dom_set_attr_raw(domId, StringSpan{"id", 2u}, e_str(sv), 0u);
        return;
    }
    if (eq_lit(prop, "className")) {
        const JsVal sv = to_str_val(es, val);
        ctx.dom_set_attr_raw(domId, StringSpan{"class", 5u}, e_str(sv), 0u);
        return;
    }
    // Generic attribute assignment (e.g. el.src = '...', el.start = 500, el.end = 3000)
    const JsVal sv = to_str_val(es, val);
    ctx.dom_set_attr_raw(domId, prop, e_str(sv), 0u);
}

inline JsVal get_member(LangCtx& ctx, EState& es, const JsVal& obj, StringSpan key) noexcept {
    const u8 ok = static_cast<u8>(obj[0] & 0xFFu);
    if (ok == JV_OBJ) return e_obj_get(es, obj[1], key);
    if (ok == JV_ARR) {
        if (eq_lit(key, "length")) return v_num(static_cast<double>(e_arrs()[obj[1]][2]));
        if (eq_lit(key, "push")) return v_native(NF_A_PUSH, JV_ARR, obj[1]);
        if (eq_lit(key, "pop")) return v_native(NF_A_POP, JV_ARR, obj[1]);
        if (eq_lit(key, "shift")) return v_native(NF_A_SHIFT, JV_ARR, obj[1]);
        if (eq_lit(key, "unshift")) return v_native(NF_A_UNSHIFT, JV_ARR, obj[1]);
        if (eq_lit(key, "slice")) return v_native(NF_A_SLICE, JV_ARR, obj[1]);
        if (eq_lit(key, "splice")) return v_native(NF_A_SPLICE, JV_ARR, obj[1]);
        if (eq_lit(key, "concat")) return v_native(NF_A_CONCAT, JV_ARR, obj[1]);
        if (eq_lit(key, "join")) return v_native(NF_A_JOIN, JV_ARR, obj[1]);
        if (eq_lit(key, "reverse")) return v_native(NF_A_REVERSE, JV_ARR, obj[1]);
        if (eq_lit(key, "indexOf")) return v_native(NF_A_INDEX_OF, JV_ARR, obj[1]);
        if (eq_lit(key, "includes")) return v_native(NF_A_INCLUDES, JV_ARR, obj[1]);
        if (eq_lit(key, "forEach")) return v_native(NF_A_FOR_EACH, JV_ARR, obj[1]);
        if (eq_lit(key, "map")) return v_native(NF_A_MAP, JV_ARR, obj[1]);
        if (eq_lit(key, "filter")) return v_native(NF_A_FILTER, JV_ARR, obj[1]);
        if (eq_lit(key, "find")) return v_native(NF_A_FIND, JV_ARR, obj[1]);
        if (eq_lit(key, "findIndex")) return v_native(NF_A_FIND_INDEX, JV_ARR, obj[1]);
        if (eq_lit(key, "some")) return v_native(NF_A_SOME, JV_ARR, obj[1]);
        if (eq_lit(key, "every")) return v_native(NF_A_EVERY, JV_ARR, obj[1]);
        if (eq_lit(key, "reduce")) return v_native(NF_A_REDUCE, JV_ARR, obj[1]);
        const double idx = parse_num_span(key);
        if (std::isfinite(idx) && idx >= 0.0) return e_arr_get(es, obj[1], static_cast<u32>(idx));
        return v_undef();
    }
    if (ok == JV_STR) {
        const StringSpan sp = e_str(obj);
        if (eq_lit(key, "length")) {
            // Count UTF-8 codepoints (matches JS string length for BMP & Vietnamese!)
            u32 cnt = 0u, i = 0u;
            while (i < sp.length) {
                const u8 b = static_cast<u8>(sp.data[i]);
                i += (b < 0x80u) ? 1u : ((b & 0xE0u) == 0xC0u ? 2u : ((b & 0xF0u) == 0xE0u ? 3u : 4u));
                ++cnt;
            }
            return v_num(static_cast<double>(cnt));
        }
        if (eq_lit(key, "split")) return v_native(NF_S_SPLIT, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "trim")) return v_native(NF_S_TRIM, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "slice")) return v_native(NF_S_SLICE, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "substring")) return v_native(NF_S_SUBSTRING, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "toUpperCase")) return v_native(NF_S_UPPER, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "toLowerCase")) return v_native(NF_S_LOWER, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "replace")) return v_native(NF_S_REPLACE, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "replaceAll")) return v_native(NF_S_REPLACE_ALL, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "includes")) return v_native(NF_S_INCLUDES, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "startsWith")) return v_native(NF_S_STARTS_WITH, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "endsWith")) return v_native(NF_S_ENDS_WITH, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "indexOf")) return v_native(NF_S_INDEX_OF, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "charAt")) return v_native(NF_S_CHAR_AT, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "charCodeAt")) return v_native(NF_S_CHAR_CODE_AT, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "repeat")) return v_native(NF_S_REPEAT, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "padStart")) return v_native(NF_S_PAD_START, JV_STR, e_alloc_val(es, obj));
        if (eq_lit(key, "padEnd")) return v_native(NF_S_PAD_END, JV_STR, e_alloc_val(es, obj));
        const double idx = parse_num_span(key);
        if (std::isfinite(idx) && idx >= 0.0) {
            u32 cur = 0u, p = 0u, target = static_cast<u32>(idx);
            while (p < sp.length) {
                const u32 ne = next_grapheme_end(sp.data, p, sp.length);
                if (cur == target) return v_str(e_intern(es, sp.data + p, ne - p), ne - p);
                p = ne; ++cur;
            }
        }
        return v_undef();
    }
    if (ok == JV_STYLE) {
        const u32 domId = obj[1];
        if (eq_lit(key, "setProperty")) return v_native(NF_STYLE_SET_PROP, JV_STYLE, domId);
        if (eq_lit(key, "getPropertyValue")) return v_native(NF_STYLE_GET_PROP, JV_STYLE, domId);
        if (eq_lit(key, "removeProperty")) return v_native(NF_STYLE_REM_PROP, JV_STYLE, domId);
        // Convert camelCase -> kebab-case and lookup inline JS style
        const u32 ko = ctx.intern_kebab(key);
        const u32 kl = ctx.strUsed - ko - 1u;
        StringSpan v{};
        if (ctx.dom_get_attr(domId, ctx.str(ko, kl), v, true)) return v_str(e_intern(es, v.data, v.length), v.length);
        return v_str(e_intern(es, "", 0u), 0u);
    }
    if (ok == JV_CLASSLIST) {
        if (eq_lit(key, "add")) return v_native(NF_CL_ADD, JV_CLASSLIST, obj[1]);
        if (eq_lit(key, "remove")) return v_native(NF_CL_REMOVE, JV_CLASSLIST, obj[1]);
        if (eq_lit(key, "toggle")) return v_native(NF_CL_TOGGLE, JV_CLASSLIST, obj[1]);
        if (eq_lit(key, "contains")) return v_native(NF_CL_CONTAINS, JV_CLASSLIST, obj[1]);
        return v_undef();
    }
    if (ok == JV_DATASET) {
        MultiArray<char, 80> attr{};
        std::memcpy(attr.data(), "data-", 5u);
        const u32 ko = ctx.intern_kebab(key);
        const u32 kl = ctx.strUsed - ko - 1u;
        const u32 cp = (kl < 74u) ? kl : 74u;
        std::memcpy(attr.data() + 5u, ctx.strPool.data() + ko, cp);
        StringSpan v{};
        if (ctx.dom_get_attr(obj[1], StringSpan{attr.data(), 5u + cp}, v, false)) {
            return v_str(e_intern(es, v.data, v.length), v.length);
        }
        return v_undef();
    }
    if (ok == JV_DOM) {
        const u32 domId = obj[1];
        if (eq_lit(key, "style")) return v_style(domId);
        if (eq_lit(key, "classList")) return v_classlist(domId);
        if (eq_lit(key, "dataset")) return v_dataset(domId);
        if (eq_lit(key, "querySelector")) return v_native(NF_EL_QS, JV_DOM, domId);
        if (eq_lit(key, "querySelectorAll")) return v_native(NF_EL_QSA, JV_DOM, domId);
        if (eq_lit(key, "matches")) return v_native(NF_EL_MATCHES, JV_DOM, domId);
        if (eq_lit(key, "append") || eq_lit(key, "appendChild")) return v_native(NF_EL_APPEND, JV_DOM, domId);
        if (eq_lit(key, "prepend")) return v_native(NF_EL_PREPEND, JV_DOM, domId);
        if (eq_lit(key, "insertBefore")) return v_native(NF_EL_INSERT_BEFORE, JV_DOM, domId);
        if (eq_lit(key, "remove")) return v_native(NF_EL_REMOVE, JV_DOM, domId);
        if (eq_lit(key, "removeChild")) return v_native(NF_EL_REMOVE_CHILD, JV_DOM, domId);
        if (eq_lit(key, "replaceChildren")) return v_native(NF_EL_REPLACE_CHILDREN, JV_DOM, domId);
        if (eq_lit(key, "cloneNode")) return v_native(NF_EL_CLONE, JV_DOM, domId);
        if (eq_lit(key, "setAttribute")) return v_native(NF_EL_SET_ATTR, JV_DOM, domId);
        if (eq_lit(key, "getAttribute")) return v_native(NF_EL_GET_ATTR, JV_DOM, domId);
        if (eq_lit(key, "removeAttribute")) return v_native(NF_EL_REM_ATTR, JV_DOM, domId);
        if (eq_lit(key, "hasAttribute")) return v_native(NF_EL_HAS_ATTR, JV_DOM, domId);
        if (eq_lit(key, "splitChars")) return v_native(NF_EL_SPLIT_CHARS, JV_DOM, domId);
        if (eq_lit(key, "splitWords")) return v_native(NF_EL_SPLIT_WORDS, JV_DOM, domId);
        if (eq_lit(key, "addText") || eq_lit(key, "addSpan")) return v_native(NF_EL_ADD_TEXT, JV_DOM, domId);
        if (eq_lit(key, "animate")) return v_native(NF_EL_ANIMATE, JV_DOM, domId);
        if (eq_lit(key, "onFrame") || eq_lit(key, "onEval")) return v_native(NF_EL_ON_FRAME, JV_DOM, domId);
        if (eq_lit(key, "onEvalUnit")) return v_native(NF_EL_ON_EVAL_UNIT, JV_DOM, domId);
        if (eq_lit(key, "onAdd")) return v_native(NF_EL_ON_ADD, JV_DOM, domId);

        if (domId >= ctx.domNodeUsed) return v_undef();
        if (eq_lit(key, "tagName")) {
            const StringSpan t = ctx.str(ctx.domNodes[domId][1], ctx.domNodes[domId][2]);
            return v_str(e_intern(es, t.data, t.length), t.length);
        }
        if (eq_lit(key, "id")) {
            StringSpan v{};
            ctx.dom_get_attr(domId, StringSpan{"id", 2u}, v, false);
            return v_str(e_intern(es, v.data, v.length), v.length);
        }
        if (eq_lit(key, "className")) {
            StringSpan v{};
            ctx.dom_get_attr(domId, StringSpan{"class", 5u}, v, false);
            return v_str(e_intern(es, v.data, v.length), v.length);
        }
        if (eq_lit(key, "textContent") || eq_lit(key, "innerText")) {
            MultiArray<char[], 256> tb{};
            u32 tl = 0u;
            collect_dom_text(ctx, domId, tb, tl);
            return v_str(e_intern(es, tb.data(), tl), tl);
        }
        if (eq_lit(key, "chars")) {
            // If already has only single-char <span> children, return them; else split into per-char <span>s!
            bool alreadyChars = false;
            u32 ch = ctx.domNodes[domId][4];
            if (ch != INVALID_U32) {
                alreadyChars = true;
                while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
                    if ((ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT ||
                        !ieq_lit(ctx.str(ctx.domNodes[ch][1], ctx.domNodes[ch][2]), "span")) {
                        alreadyChars = false; break;
                    }
                    ch = ctx.domNodes[ch][6];
                }
            }
            if (alreadyChars) {
                const u32 arr = e_new_arr(es);
                ch = ctx.domNodes[domId][4];
                while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
                    e_arr_push(es, arr, v_dom(ch));
                    ch = ctx.domNodes[ch][6];
                }
                return v_arr(arr);
            }
            return v_arr(dom_split_to_spans(ctx, es, domId, false));
        }
        if (eq_lit(key, "words")) {
            return v_arr(dom_split_to_spans(ctx, es, domId, true));
        }
        if (eq_lit(key, "children")) {
            const u32 arr = e_new_arr(es);
            u32 ch = ctx.domNodes[domId][4];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
                if ((ctx.domNodes[ch][0] & 0xFFu) == DOM_ELEMENT) e_arr_push(es, arr, v_dom(ch));
                ch = ctx.domNodes[ch][6];
            }
            return v_arr(arr);
        }
        if (eq_lit(key, "childNodes")) {
            const u32 arr = e_new_arr(es);
            u32 ch = ctx.domNodes[domId][4];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed) {
                e_arr_push(es, arr, v_dom(ch));
                ch = ctx.domNodes[ch][6];
            }
            return v_arr(arr);
        }
        if (eq_lit(key, "parentElement") || eq_lit(key, "parentNode")) {
            const u32 par = ctx.domNodes[domId][3];
            return (par != INVALID_U32 && par < ctx.domNodeUsed) ? v_dom(par) : v_null();
        }
        if (eq_lit(key, "firstElementChild")) {
            u32 ch = ctx.domNodes[domId][4];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed && (ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) ch = ctx.domNodes[ch][6];
            return (ch != INVALID_U32) ? v_dom(ch) : v_null();
        }
        if (eq_lit(key, "lastElementChild")) {
            u32 ch = ctx.domNodes[domId][5];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed && (ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) ch = ctx.domNodes[ch][7];
            return (ch != INVALID_U32) ? v_dom(ch) : v_null();
        }
        if (eq_lit(key, "nextElementSibling")) {
            u32 ch = ctx.domNodes[domId][6];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed && (ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) ch = ctx.domNodes[ch][6];
            return (ch != INVALID_U32) ? v_dom(ch) : v_null();
        }
        if (eq_lit(key, "previousElementSibling")) {
            u32 ch = ctx.domNodes[domId][7];
            while (ch != INVALID_U32 && ch < ctx.domNodeUsed && (ctx.domNodes[ch][0] & 0xFFu) != DOM_ELEMENT) ch = ctx.domNodes[ch][7];
            return (ch != INVALID_U32) ? v_dom(ch) : v_null();
        }
        StringSpan attrVal{};
        if (ctx.dom_get_attr(domId, key, attrVal, false)) {
            return v_str(e_intern(es, attrVal.data, attrVal.length), attrVal.length);
        }
        return v_undef();
    }
    return v_undef();
}

inline void set_member(LangCtx& ctx, EState& es, const JsVal& obj, StringSpan key, const JsVal& val) noexcept {
    const u8 ok = static_cast<u8>(obj[0] & 0xFFu);
    if (ok == JV_OBJ) { e_obj_set(es, obj[1], key, val); return; }
    if (ok == JV_ARR) {
        const double idx = parse_num_span(key);
        if (std::isfinite(idx) && idx >= 0.0) e_arr_set(es, obj[1], static_cast<u32>(idx), val);
        return;
    }
    if (ok == JV_STYLE) {
        const u32 domId = obj[1];
        const JsVal sv = to_str_val(es, val);
        const StringSpan sp = e_str(sv);
        if (eq_lit(key, "cssText")) {
            u32 fD = INVALID_U32, lD = INVALID_U32;
            parse_inline_style_decls(ctx, sp, fD, lD);
            for (u32 d = fD; d != INVALID_U32 && d < ctx.cssDeclUsed; d = ctx.cssDecls[d][5]) {
                const u32 fl = 1u | 4u | ((ctx.cssDecls[d][4] & 1u) ? 2u : 0u);
                ctx.dom_set_attr_raw(domId, ctx.str(ctx.cssDecls[d][0], ctx.cssDecls[d][1]), ctx.str(ctx.cssDecls[d][2], ctx.cssDecls[d][3]), fl);
            }
            return;
        }
        // Check trailing !important in value
        StringSpan cleanV = sp;
        u32 flags = 1u | 4u; // isInlineStyle | isJsStyle
        if (cleanV.length >= 10u) {
            u32 k = cleanV.length;
            while (k > 0u && is_ws(cleanV.data[k - 1u])) --k;
            if (k >= 9u && ieq_lit(StringSpan{cleanV.data + k - 9u, 9u}, "important")) {
                k -= 9u;
                while (k > 0u && is_ws(cleanV.data[k - 1u])) --k;
                if (k > 0u && cleanV.data[k - 1u] == '!') {
                    --k;
                    while (k > 0u && is_ws(cleanV.data[k - 1u])) --k;
                    cleanV = StringSpan{cleanV.data, k};
                    flags |= 2u;
                }
            }
        }
        ctx.dom_set_attr_raw(domId, key, cleanV, flags);
        return;
    }
    if (ok == JV_DATASET) {
        MultiArray<char, 80> attr{};
        std::memcpy(attr.data(), "data-", 5u);
        const u32 ko = ctx.intern_kebab(key);
        const u32 kl = ctx.strUsed - ko - 1u;
        const u32 cp = (kl < 74u) ? kl : 74u;
        std::memcpy(attr.data() + 5u, ctx.strPool.data() + ko, cp);
        const JsVal sv = to_str_val(es, val);
        ctx.dom_set_attr_raw(obj[1], StringSpan{attr.data(), 5u + cp}, e_str(sv), 0u);
        return;
    }
    if (ok == JV_DOM) {
        set_dom_prop(ctx, es, obj[1], key, val);
    }
}

void bind_pattern(LangCtx& ctx, EState& es, u32 envId, u32 patId, const JsVal& val, bool isDecl, u32 depth) noexcept {
    if (patId == INVALID_U32 || depth > 32u) return;
    const JsNode pn = p_nodes()[patId];
    const u8 kind = static_cast<u8>(pn[0] & 0xFFu);
    if (kind == AST_IDENT) {
        const StringSpan nm = p_str(pn[1], pn[2]);
        if (isDecl) e_env_define(es, envId, nm, val);
        else        e_env_set(es, envId, nm, val);
    } else if (kind == AST_PAT_DEFAULT) {
        const JsVal eff = ((val[0] & 0xFFu) == JV_UNDEF) ? eval_node(ctx, es, envId, pn[2], depth + 1u) : val;
        bind_pattern(ctx, es, envId, pn[1], eff, isDecl, depth + 1u);
    } else if (kind == AST_PAT_ARR) {
        u32 idx = 0u;
        u32 cur = pn[1];
        while (cur != INVALID_U32) {
            const u32 el = p_links()[cur][0];
            const u8 ek = static_cast<u8>(p_nodes()[el][0] & 0xFFu);
            if (ek == AST_PAT_REST) {
                const u32 restArr = e_new_arr(es);
                if ((val[0] & 0xFFu) == JV_ARR) {
                    const u32 len = e_arrs()[val[1]][2];
                    for (u32 k = idx; k < len; ++k) e_arr_push(es, restArr, e_arr_get(es, val[1], k));
                }
                bind_pattern(ctx, es, envId, p_nodes()[el][1], v_arr(restArr), isDecl, depth + 1u);
                break;
            }
            if (ek != AST_NOP) {
                JsVal ev = v_undef();
                if ((val[0] & 0xFFu) == JV_ARR) ev = e_arr_get(es, val[1], idx);
                else if ((val[0] & 0xFFu) == JV_STR) {
                    MultiArray<char, 16> kb{};
                    const int kl = std::snprintf(kb.data(), kb.size(), "%u", idx);
                    ev = get_member(ctx, es, val, StringSpan{kb.data(), static_cast<u32>(kl > 0 ? kl : 0)});
                }
                bind_pattern(ctx, es, envId, el, ev, isDecl, depth + 1u);
            }
            ++idx;
            cur = p_links()[cur][1];
        }
    } else if (kind == AST_PAT_OBJ) {
        u32 cur = pn[1];
        while (cur != INVALID_U32) {
            const u32 pr = p_links()[cur][0];
            const JsNode prn = p_nodes()[pr];
            if ((prn[0] & 0xFFu) == AST_PROP) {
                const JsNode kn = p_nodes()[prn[1]];
                const StringSpan kSp = ((kn[0] & 0xFFu) == AST_STR) ? p_str(kn[1], kn[2]) : e_str(to_str_val(es, eval_node(ctx, es, envId, prn[1], depth + 1u)));
                const JsVal pv = get_member(ctx, es, val, kSp);
                bind_pattern(ctx, es, envId, prn[2], pv, isDecl, depth + 1u);
            }
            cur = p_links()[cur][1];
        }
    }
}

JsVal call_native(
    LangCtx& ctx, EState& es, u32 fnId, u8 recKind, u32 recId, const JsVal* args, u32 argc, u32 depth
) noexcept {
    auto arg = [&](u32 i) noexcept -> JsVal { return (i < argc) ? args[i] : v_undef(); };

    switch (static_cast<NativeFnId>(fnId)) {
        case NF_DOC_QS:
        case NF_EL_QS: {
            const u32 root = (fnId == NF_DOC_QS) ? 0u : recId;
            const JsVal sv = to_str_val(es, arg(0u));
            const StringSpan sel = e_str(sv);
            u32 hit = INVALID_U32;
            query_dom_recursive(ctx, es, root, sel, true, 0u, hit);
            if (hit == INVALID_U32 && fnId == NF_DOC_QS && ieq_lit(sel, "timeline")) {
                hit = ctx.ensure_singleton_timeline();
            }
            return (hit != INVALID_U32) ? v_dom(hit) : v_null();
        }
        case NF_DOC_QSA:
        case NF_EL_QSA: {
            const u32 root = (fnId == NF_DOC_QSA) ? 0u : recId;
            const JsVal sv = to_str_val(es, arg(0u));
            const u32 arr = e_new_arr(es);
            u32 dummy = INVALID_U32;
            query_dom_recursive(ctx, es, root, e_str(sv), false, arr, dummy);
            return v_arr(arr);
        }
        case NF_DOC_BY_ID: {
            const JsVal sv = to_str_val(es, arg(0u));
            const StringSpan idSp = e_str(sv);
            MultiArray<char, 96> sel{};
            sel[0] = '#';
            const u32 cp = (idSp.length < 94u) ? idSp.length : 94u;
            if (cp > 0u) std::memcpy(sel.data() + 1u, idSp.data, cp);
            u32 hit = INVALID_U32;
            query_dom_recursive(ctx, es, 0u, StringSpan{sel.data(), 1u + cp}, true, 0u, hit);
            return (hit != INVALID_U32) ? v_dom(hit) : v_null();
        }
        case NF_DOC_BY_CLS: {
            const JsVal sv = to_str_val(es, arg(0u));
            const StringSpan cSp = e_str(sv);
            MultiArray<char, 96> sel{};
            sel[0] = '.';
            const u32 cp = (cSp.length < 94u) ? cSp.length : 94u;
            if (cp > 0u) std::memcpy(sel.data() + 1u, cSp.data, cp);
            const u32 arr = e_new_arr(es);
            u32 dummy = INVALID_U32;
            query_dom_recursive(ctx, es, 0u, StringSpan{sel.data(), 1u + cp}, false, arr, dummy);
            return v_arr(arr);
        }
        case NF_DOC_BY_TAG: {
            const JsVal sv = to_str_val(es, arg(0u));
            const u32 arr = e_new_arr(es);
            u32 dummy = INVALID_U32;
            query_dom_recursive(ctx, es, 0u, e_str(sv), false, arr, dummy);
            return v_arr(arr);
        }
        case NF_DOC_CREATE: {
            const JsVal sv = to_str_val(es, arg(0u));
            const u32 nd = ctx.alloc_dom_node(DOM_ELEMENT, e_str(sv), 1u, 1u);
            ctx.domNodes[nd][0] |= DOM_FLAG_JS_CREATED;
            return v_dom(nd);
        }
        case NF_DOC_CREATE_TEXT: {
            const JsVal sv = to_str_val(es, arg(0u));
            const u32 nd = ctx.alloc_dom_node(DOM_TEXT, e_str(sv), 1u, 1u);
            return v_dom(nd);
        }
        case NF_AT_REGIME: {
            const JsVal sVal = to_str_val(es, arg(0u));
            const JsVal eVal = to_str_val(es, arg(1u));
            const JsVal cb   = arg(2u);
            if (ctx.cssRegimeUsed >= ctx.cssRegimes.capacity()) ctx.cssRegimes.ensure_zeroed(ctx.cssRegimeUsed + 1u);
            const u32 rIdx = ctx.cssRegimeUsed++;
            const u32 sOff = ctx.intern(e_str(sVal));
            const u32 eOff = ctx.intern(e_str(eVal));
            ctx.cssRegimes[rIdx] = CssRegime{{sOff, e_str(sVal).length, eOff, e_str(eVal).length, ctx.cssRuleUsed, 0u}};
            const u32 prevReg = es[10];
            es[10] = rIdx;
            if ((cb[0] & 0xFFu) == JV_FN) (void)call_value(ctx, es, cb, v_undef(), nullptr, 0u, depth + 1u);
            es[10] = prevReg;
            ctx.cssRegimes[rIdx][5] = ctx.cssRuleUsed - ctx.cssRegimes[rIdx][4];
            return v_undef();
        }
        case NF_STYLE_RULE: {
            // style(selector, { color: '#000', ... }) -> emits CssRule into active @at regime (or global)
            const JsVal selV = to_str_val(es, arg(0u));
            const JsVal propsV = arg(1u);
            if ((propsV[0] & 0xFFu) != JV_OBJ) return v_undef();
            u32 fD = INVALID_U32, lD = INVALID_U32;
            u32 cur = e_objs()[propsV[1]][0];
            while (cur != INVALID_U32) {
                const BindRec b = e_binds()[cur];
                const StringSpan kSp{e_strs().data() + b[0], b[1]};
                const JsVal vv = to_str_val(es, e_vals()[b[2]]);
                const StringSpan vSp = e_str(vv);
                if (ctx.cssDeclUsed >= ctx.cssDecls.capacity()) ctx.cssDecls.ensure_zeroed(ctx.cssDeclUsed + 1u);
                const u32 pOff = ctx.intern_kebab(kSp);
                const u32 pLen = ctx.strUsed - pOff - 1u;
                const u32 vOff = ctx.intern(vSp);
                const u32 did = ctx.cssDeclUsed++;
                ctx.cssDecls[did] = CssDecl{{pOff, pLen, vOff, vSp.length, 0u, INVALID_U32}};
                if (lD == INVALID_U32) { fD = did; lD = did; }
                else { ctx.cssDecls[lD][5] = did; lD = did; }
                cur = b[3];
            }
            if (fD != INVALID_U32) {
                if (ctx.cssRuleUsed >= ctx.cssRules.capacity()) ctx.cssRules.ensure_zeroed(ctx.cssRuleUsed + 1u);
                const u32 rid = ctx.cssRuleUsed++;
                const u32 so = ctx.intern(e_str(selV));
                ctx.cssRules[rid] = CssRule{{so, e_str(selV).length, fD, lD, rid, es[10]}};
            }
            return v_undef();
        }
        case NF_EL_MATCHES: {
            const JsVal sv = to_str_val(es, arg(0u));
            u32 sa = 0u, sb = 0u, sc = 0u;
            return v_bool(css_selector_matches(ctx, recId, e_str(sv), sa, sb, sc));
        }
        case NF_EL_APPEND: {
            JsVal last = v_undef();
            for (u32 i = 0u; i < argc; ++i) {
                if ((args[i][0] & 0xFFu) == JV_DOM) {
                    ctx.dom_append(recId, args[i][1]);
                    last = args[i];
                } else {
                    const JsVal sv = to_str_val(es, args[i]);
                    const u32 tn = ctx.alloc_dom_node(DOM_TEXT, e_str(sv), 1u, 1u);
                    ctx.dom_append(recId, tn);
                    last = v_dom(tn);
                }
            }
            return last;
        }
        case NF_EL_PREPEND: {
            for (u32 i = argc; i > 0u; --i) {
                const JsVal a = args[i - 1u];
                if ((a[0] & 0xFFu) == JV_DOM) ctx.dom_prepend(recId, a[1]);
                else {
                    const JsVal sv = to_str_val(es, a);
                    ctx.dom_prepend(recId, ctx.alloc_dom_node(DOM_TEXT, e_str(sv), 1u, 1u));
                }
            }
            return v_undef();
        }
        case NF_EL_INSERT_BEFORE: {
            if (argc >= 1u && (args[0][0] & 0xFFu) == JV_DOM) {
                const u32 refId = (argc >= 2u && (args[1][0] & 0xFFu) == JV_DOM) ? args[1][1] : INVALID_U32;
                ctx.dom_insert_before(recId, args[0][1], refId);
                return args[0];
            }
            return v_undef();
        }
        case NF_EL_REMOVE:
            ctx.dom_detach(recId);
            return v_undef();
        case NF_EL_REMOVE_CHILD:
            if (argc >= 1u && (args[0][0] & 0xFFu) == JV_DOM) ctx.dom_detach(args[0][1]);
            return arg(0u);
        case NF_EL_REPLACE_CHILDREN: {
            ctx.dom_clear_children(recId);
            for (u32 i = 0u; i < argc; ++i) {
                if ((args[i][0] & 0xFFu) == JV_DOM) ctx.dom_append(recId, args[i][1]);
                else {
                    const JsVal sv = to_str_val(es, args[i]);
                    ctx.dom_append(recId, ctx.alloc_dom_node(DOM_TEXT, e_str(sv), 1u, 1u));
                }
            }
            return v_undef();
        }
        case NF_EL_CLONE: {
            const bool deep = (argc >= 1u) ? to_bool(args[0]) : false;
            const u32 c = ctx.dom_clone(recId, deep, 0u, true);
            return (c != INVALID_U32) ? v_dom(c) : v_null();
        }
        case NF_EL_SET_ATTR: {
            const JsVal k = to_str_val(es, arg(0u));
            const JsVal v = to_str_val(es, arg(1u));
            ctx.dom_set_attr_raw(recId, e_str(k), e_str(v), 0u);
            return v_undef();
        }
        case NF_EL_GET_ATTR: {
            const JsVal k = to_str_val(es, arg(0u));
            StringSpan v{};
            if (ctx.dom_get_attr(recId, e_str(k), v, false)) return v_str(e_intern(es, v.data, v.length), v.length);
            return v_null();
        }
        case NF_EL_REM_ATTR: {
            const JsVal k = to_str_val(es, arg(0u));
            ctx.dom_remove_attr(recId, e_str(k), false);
            return v_undef();
        }
        case NF_EL_HAS_ATTR: {
            const JsVal k = to_str_val(es, arg(0u));
            StringSpan v{};
            return v_bool(ctx.dom_get_attr(recId, e_str(k), v, false));
        }
        case NF_EL_SPLIT_CHARS: return v_arr(dom_split_to_spans(ctx, es, recId, false));
        case NF_EL_SPLIT_WORDS: return v_arr(dom_split_to_spans(ctx, es, recId, true));
        case NF_EL_ADD_TEXT: {
            // el.addText("word", { start: 300, color: '#ff0', fontSize: '140px', style: {...} })
            const JsVal txtV = to_str_val(es, arg(0u));
            const u32 spNode = ctx.alloc_dom_node(DOM_ELEMENT, StringSpan{"span", 4u}, 1u, 1u);
            ctx.domNodes[spNode][0] |= DOM_FLAG_JS_CREATED;
            const u32 tNode  = ctx.alloc_dom_node(DOM_TEXT, e_str(txtV), 1u, 1u);
            ctx.dom_append(spNode, tNode);
            ctx.dom_append(recId, spNode);
            if (argc >= 2u && (args[1][0] & 0xFFu) == JV_OBJ) {
                u32 cur = e_objs()[args[1][1]][0];
                while (cur != INVALID_U32) {
                    const BindRec b = e_binds()[cur];
                    const StringSpan kSp{e_strs().data() + b[0], b[1]};
                    const JsVal vv = e_vals()[b[2]];
                    if (eq_lit(kSp, "style") && (vv[0] & 0xFFu) == JV_OBJ) {
                        u32 sc = e_objs()[vv[1]][0];
                        while (sc != INVALID_U32) {
                            const BindRec sb = e_binds()[sc];
                            set_member(ctx, es, v_style(spNode), StringSpan{e_strs().data() + sb[0], sb[1]}, e_vals()[sb[2]]);
                            sc = sb[3];
                        }
                    } else if (eq_lit(kSp, "start") || eq_lit(kSp, "end") || eq_lit(kSp, "class") || eq_lit(kSp, "id") || eq_lit(kSp, "flowBefore") || eq_lit(kSp, "flow") || eq_lit(kSp, "split")) {
                        const JsVal sv = to_str_val(es, vv);
                        ctx.dom_set_attr_raw(spNode, kSp, e_str(sv), 0u);
                    } else {
                        set_member(ctx, es, v_style(spNode), kSp, vv);
                    }
                    cur = b[3];
                }
            }
            return v_dom(spNode);
        }
        case NF_EL_ANIMATE: {
            // el.animate([{ opacity: 0, rotate: '0deg', at: '0%' }, { opacity: 1, rotate: '360deg' }], { duration, easing })
            if (argc < 1u || (args[0][0] & 0xFFu) != JV_ARR) return v_undef();
            const u32 kfArr = args[0][1];
            const u32 kfCnt = e_arrs()[kfArr][2];
            if (kfCnt == 0u) return v_undef();
            StringSpan defCurve{};
            if (argc >= 2u && (args[1][0] & 0xFFu) == JV_OBJ) {
                const JsVal ea = e_obj_get(es, args[1][1], StringSpan{"easing", 6u});
                if ((ea[0] & 0xFFu) == JV_STR) defCurve = e_str(ea);
            }
            for (u32 i = 0u; i < kfCnt; ++i) {
                const JsVal pt = e_arr_get(es, kfArr, i);
                if ((pt[0] & 0xFFu) != JV_OBJ) continue;
                MultiArray<char, 32> atBuf{};
                StringSpan atSp{};
                const JsVal atV = e_obj_get(es, pt[1], StringSpan{"at", 2u});
                const JsVal offV = e_obj_get(es, pt[1], StringSpan{"offset", 6u});
                if ((atV[0] & 0xFFu) != JV_UNDEF) {
                    atSp = e_str(to_str_val(es, atV));
                } else if ((offV[0] & 0xFFu) != JV_UNDEF) {
                    const int nl = std::snprintf(atBuf.data(), atBuf.size(), "%.4g%%", to_num(offV) * 100.0);
                    atSp = StringSpan{atBuf.data(), static_cast<u32>(nl > 0 ? nl : 0)};
                } else {
                    const double pct = (kfCnt > 1u) ? (static_cast<double>(i) * 100.0 / static_cast<double>(kfCnt - 1u)) : 100.0;
                    const int nl = std::snprintf(atBuf.data(), atBuf.size(), "%.4g%%", pct);
                    atSp = StringSpan{atBuf.data(), static_cast<u32>(nl > 0 ? nl : 0)};
                }
                StringSpan ptCurve = defCurve;
                const JsVal cv = e_obj_get(es, pt[1], StringSpan{"curve", 5u});
                const JsVal ev = e_obj_get(es, pt[1], StringSpan{"easing", 6u});
                if ((cv[0] & 0xFFu) == JV_STR) ptCurve = e_str(cv);
                else if ((ev[0] & 0xFFu) == JV_STR) ptCurve = e_str(ev);

                u32 cur = e_objs()[pt[1]][0];
                while (cur != INVALID_U32) {
                    const BindRec b = e_binds()[cur];
                    const StringSpan kSp{e_strs().data() + b[0], b[1]};
                    if (!eq_lit(kSp, "at") && !eq_lit(kSp, "offset") && !eq_lit(kSp, "curve") && !eq_lit(kSp, "easing")) {
                        const JsVal vv = to_str_val(es, e_vals()[b[2]]);
                        ctx.add_js_track_pt(recId, kSp, atSp, e_str(vv), ptCurve);
                    }
                    cur = b[3];
                }
            }
            return v_undef();
        }
        case NF_EL_ON_FRAME:
        case NF_EL_ON_EVAL_UNIT: {
            const u32 hk = (fnId == NF_EL_ON_FRAME) ? 0u : 1u;
            if (argc >= 1u && (args[0][0] & 0xFFu) == JV_STR) {
                ctx.add_dom_hook(recId, hk, e_str(args[0]));
            } else if (argc >= 1u && (args[0][0] & 0xFFu) == JV_FN) {
                const JsNode fnd = p_nodes()[args[0][1]];
                MultiArray<char[], 512> expr{};
                u32 exprLen = 0u;
                lower_ast_to_vm_expr(es, args[0][2], fnd[4], expr, exprLen);
                if (exprLen > 0u) ctx.add_dom_hook(recId, hk, StringSpan{expr.data(), exprLen});
            }
            return v_undef();
        }
        case NF_EL_ON_ADD: {
            if (argc >= 1u && (args[0][0] & 0xFFu) == JV_OBJ) {
                const JsVal lg = e_obj_get(es, args[0][1], StringSpan{"logic", 5u});
                const JsVal fb = e_obj_get(es, args[0][1], StringSpan{"flowBefore", 10u});
                u32 auxF = 0u, auxV = 0u;
                if ((fb[0] & 0xFFu) != JV_UNDEF) {
                    auxF = 1u;
                    auxV = std::bit_cast<u32>(static_cast<float>(to_num(fb)));
                }
                if ((lg[0] & 0xFFu) == JV_STR || auxF != 0u) {
                    ctx.add_dom_hook(recId, 2u, ((lg[0] & 0xFFu) == JV_STR) ? e_str(lg) : StringSpan{}, auxF, auxV);
                }
            } else if (argc >= 1u && (args[0][0] & 0xFFu) == JV_STR) {
                ctx.add_dom_hook(recId, 2u, e_str(args[0]), 0u, 0u);
            } else if (argc >= 1u && (args[0][0] & 0xFFu) == JV_FN) {
                const JsNode fnd = p_nodes()[args[0][1]];
                MultiArray<char[], 512> expr{};
                u32 exprLen = 0u;
                lower_ast_to_vm_expr(es, args[0][2], fnd[4], expr, exprLen);
                if (exprLen > 0u) ctx.add_dom_hook(recId, 2u, StringSpan{expr.data(), exprLen}, 0u, 0u);
            }
            return v_undef();
        }
        case NF_STYLE_SET_PROP: {
            const JsVal p = to_str_val(es, arg(0u));
            const JsVal v = to_str_val(es, arg(1u));
            const bool imp = (argc >= 3u) && ieq_lit(e_str(to_str_val(es, args[2])), "important");
            ctx.dom_set_attr_raw(recId, e_str(p), e_str(v), 1u | 4u | (imp ? 2u : 0u));
            return v_undef();
        }
        case NF_STYLE_GET_PROP: return get_member(ctx, es, v_style(recId), e_str(to_str_val(es, arg(0u))));
        case NF_STYLE_REM_PROP: {
            const JsVal p = to_str_val(es, arg(0u));
            ctx.dom_remove_attr(recId, e_str(p), true);
            return v_undef();
        }
        case NF_CL_ADD:
        case NF_CL_REMOVE:
        case NF_CL_TOGGLE:
        case NF_CL_CONTAINS: {
            StringSpan cur{};
            ctx.dom_get_attr(recId, StringSpan{"class", 5u}, cur, false);
            const JsVal tkV = to_str_val(es, arg(0u));
            const StringSpan tok = e_str(tkV);
            // Check presence
            bool has = false;
            u32 i = 0u;
            while (i < cur.length) {
                while (i < cur.length && is_ws(cur.data[i])) ++i;
                const u32 st = i;
                while (i < cur.length && !is_ws(cur.data[i])) ++i;
                if (i - st == tok.length && std::memcmp(cur.data + st, tok.data, tok.length) == 0) { has = true; break; }
            }
            if (fnId == NF_CL_CONTAINS) return v_bool(has);
            const bool wantAdd = (fnId == NF_CL_ADD) || (fnId == NF_CL_TOGGLE && !has);
            if (wantAdd && !has && !tok.empty()) {
                MultiArray<char[], 128> nb{};
                const u32 nlen = cur.length + (cur.empty() ? 0u : 1u) + tok.length;
                if (nlen + 2u > nb.capacity()) nb.ensure_capacity(nlen + 32u);
                u32 w = 0u;
                if (!cur.empty()) { std::memcpy(nb.data(), cur.data, cur.length); w = cur.length; nb[w++] = ' '; }
                std::memcpy(nb.data() + w, tok.data, tok.length); w += tok.length;
                ctx.dom_set_attr_raw(recId, StringSpan{"class", 5u}, StringSpan{nb.data(), w}, 0u);
            } else if (!wantAdd && has) {
                MultiArray<char[], 128> nb{};
                if (cur.length + 2u > nb.capacity()) nb.ensure_capacity(cur.length + 32u);
                u32 w = 0u, p = 0u;
                while (p < cur.length) {
                    while (p < cur.length && is_ws(cur.data[p])) ++p;
                    const u32 st = p;
                    while (p < cur.length && !is_ws(cur.data[p])) ++p;
                    if (p > st && !(p - st == tok.length && std::memcmp(cur.data + st, tok.data, tok.length) == 0)) {
                        if (w > 0u) nb[w++] = ' ';
                        std::memcpy(nb.data() + w, cur.data + st, p - st);
                        w += p - st;
                    }
                }
                ctx.dom_set_attr_raw(recId, StringSpan{"class", 5u}, StringSpan{nb.data(), w}, 0u);
            }
            return (fnId == NF_CL_TOGGLE) ? v_bool(wantAdd) : v_undef();
        }
        // Math stdlib
        case NF_MATH_SIN:   return v_num(std::sin(to_num(arg(0u))));
        case NF_MATH_COS:   return v_num(std::cos(to_num(arg(0u))));
        case NF_MATH_TAN:   return v_num(std::tan(to_num(arg(0u))));
        case NF_MATH_ASIN:  return v_num(std::asin(to_num(arg(0u))));
        case NF_MATH_ACOS:  return v_num(std::acos(to_num(arg(0u))));
        case NF_MATH_ATAN:  return v_num(std::atan(to_num(arg(0u))));
        case NF_MATH_ATAN2: return v_num(std::atan2(to_num(arg(0u)), to_num(arg(1u))));
        case NF_MATH_ABS:   return v_num(std::fabs(to_num(arg(0u))));
        case NF_MATH_FLOOR: return v_num(std::floor(to_num(arg(0u))));
        case NF_MATH_CEIL:  return v_num(std::ceil(to_num(arg(0u))));
        case NF_MATH_ROUND: return v_num(std::round(to_num(arg(0u))));
        case NF_MATH_TRUNC: return v_num(std::trunc(to_num(arg(0u))));
        case NF_MATH_SQRT:  return v_num(std::sqrt(to_num(arg(0u))));
        case NF_MATH_POW:   return v_num(std::pow(to_num(arg(0u)), to_num(arg(1u))));
        case NF_MATH_EXP:   return v_num(std::exp(to_num(arg(0u))));
        case NF_MATH_LOG:   return v_num(std::log(to_num(arg(0u))));
        case NF_MATH_LOG2:  return v_num(std::log2(to_num(arg(0u))));
        case NF_MATH_SIGN: { const double x = to_num(arg(0u)); return v_num(x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0)); }
        case NF_MATH_MIN: {
            if (argc == 0u) return v_num(static_cast<double>(INFINITY));
            double m = to_num(args[0]);
            for (u32 i = 1u; i < argc; ++i) { const double x = to_num(args[i]); if (x < m || std::isnan(x)) m = x; }
            return v_num(m);
        }
        case NF_MATH_MAX: {
            if (argc == 0u) return v_num(-static_cast<double>(INFINITY));
            double m = to_num(args[0]);
            for (u32 i = 1u; i < argc; ++i) { const double x = to_num(args[i]); if (x > m || std::isnan(x)) m = x; }
            return v_num(m);
        }
        case NF_MATH_RANDOM: {
            // Deterministic xorshift32 (100% reproducible renders!)
            u32 x = es[11] ? es[11] : 0x6D2B79F5u;
            x ^= x << 13u; x ^= x >> 17u; x ^= x << 5u;
            es[11] = x;
            return v_num(static_cast<double>(x) / 4294967296.0);
        }
        case NF_CLAMP: {
            const double x = to_num(arg(0u)), lo = to_num(arg(1u)), hi = to_num(arg(2u));
            return v_num(x < lo ? lo : (x > hi ? hi : x));
        }
        case NF_MIX: {
            const double a = to_num(arg(0u)), b = to_num(arg(1u)), t = to_num(arg(2u));
            return v_num(a + (b - a) * t);
        }
        case NF_SMOOTHSTEP: {
            const double e0 = to_num(arg(0u)), e1 = to_num(arg(1u)), x = to_num(arg(2u));
            double t = (e1 != e0) ? ((x - e0) / (e1 - e0)) : 0.0;
            if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
            return v_num(t * t * (3.0 - 2.0 * t));
        }
        case NF_NUMBER: return v_num(to_num(arg(0u)));
        case NF_PARSE_INT: {
            const JsVal sv = to_str_val(es, arg(0u));
            const i32 radix = (argc >= 2u) ? static_cast<i32>(to_num(args[1])) : 10;
            MultiArray<char, 64> b{};
            const StringSpan sp = e_str(sv);
            const u32 cp = (sp.length < 63u) ? sp.length : 63u;
            if (cp > 0u) std::memcpy(b.data(), sp.data, cp);
            b[cp] = '\0';
            return v_num(static_cast<double>(std::strtoll(b.data(), nullptr, (radix >= 2 && radix <= 36) ? radix : 10)));
        }
        case NF_PARSE_FLOAT: {
            const JsVal sv = to_str_val(es, arg(0u));
            MultiArray<char, 64> b{};
            const StringSpan sp = e_str(sv);
            const u32 cp = (sp.length < 63u) ? sp.length : 63u;
            if (cp > 0u) std::memcpy(b.data(), sp.data, cp);
            b[cp] = '\0';
            return v_num(std::strtod(b.data(), nullptr));
        }
        case NF_STRING: return to_str_val(es, arg(0u));
        case NF_BOOLEAN: return v_bool(to_bool(arg(0u)));
        case NF_IS_NAN: return v_bool(std::isnan(to_num(arg(0u))));
        case NF_IS_FINITE: return v_bool(std::isfinite(to_num(arg(0u))));
        case NF_NOOP: return v_undef();
        case NF_OBJ_KEYS:
        case NF_OBJ_VALUES:
        case NF_OBJ_ENTRIES: {
            const u32 arr = e_new_arr(es);
            if (argc >= 1u && (args[0][0] & 0xFFu) == JV_OBJ) {
                u32 cur = e_objs()[args[0][1]][0];
                while (cur != INVALID_U32) {
                    const BindRec b = e_binds()[cur];
                    if (fnId == NF_OBJ_KEYS) e_arr_push(es, arr, v_str(b[0], b[1]));
                    else if (fnId == NF_OBJ_VALUES) e_arr_push(es, arr, e_vals()[b[2]]);
                    else {
                        const u32 pair = e_new_arr(es);
                        e_arr_push(es, pair, v_str(b[0], b[1]));
                        e_arr_push(es, pair, e_vals()[b[2]]);
                        e_arr_push(es, arr, v_arr(pair));
                    }
                    cur = b[3];
                }
            }
            return v_arr(arr);
        }
        case NF_OBJ_ASSIGN: {
            if (argc < 1u) return v_undef();
            const JsVal dst = args[0];
            for (u32 i = 1u; i < argc; ++i) {
                if ((args[i][0] & 0xFFu) != JV_OBJ) continue;
                u32 cur = e_objs()[args[i][1]][0];
                while (cur != INVALID_U32) {
                    const BindRec b = e_binds()[cur];
                    set_member(ctx, es, dst, StringSpan{e_strs().data() + b[0], b[1]}, e_vals()[b[2]]);
                    cur = b[3];
                }
            }
            return dst;
        }
        case NF_ARR_IS_ARRAY: return v_bool(argc >= 1u && (args[0][0] & 0xFFu) == JV_ARR);
        case NF_ARR_FROM: {
            const u32 arr = e_new_arr(es);
            if (argc >= 1u) {
                if ((args[0][0] & 0xFFu) == JV_ARR) {
                    const u32 len = e_arrs()[args[0][1]][2];
                    for (u32 i = 0u; i < len; ++i) e_arr_push(es, arr, e_arr_get(es, args[0][1], i));
                } else if ((args[0][0] & 0xFFu) == JV_STR) {
                    const StringSpan sp = e_str(args[0]);
                    u32 p = 0u;
                    while (p < sp.length) {
                        const u32 ne = next_grapheme_end(sp.data, p, sp.length);
                        e_arr_push(es, arr, v_str(e_intern(es, sp.data + p, ne - p), ne - p));
                        p = ne;
                    }
                } else if ((args[0][0] & 0xFFu) == JV_OBJ) {
                    const u32 len = static_cast<u32>(to_num(e_obj_get(es, args[0][1], StringSpan{"length", 6u})));
                    for (u32 i = 0u; i < len && i < 4096u; ++i) {
                        JsVal v = v_undef();
                        if (argc >= 2u && (args[1][0] & 0xFFu) == JV_FN) {
                            JsVal ca[2] = {v_undef(), v_num(static_cast<double>(i))};
                            v = call_value(ctx, es, args[1], v_undef(), ca, 2u, depth + 1u);
                        }
                        e_arr_push(es, arr, v);
                    }
                }
            }
            return v_arr(arr);
        }
        // Array prototype methods
        case NF_A_PUSH:
            for (u32 i = 0u; i < argc; ++i) e_arr_push(es, recId, args[i]);
            return v_num(static_cast<double>(e_arrs()[recId][2]));
        case NF_A_POP: {
            const u32 len = e_arrs()[recId][2];
            if (len == 0u) return v_undef();
            const JsVal last = e_arr_get(es, recId, len - 1u);
            if (len == 1u) { e_arrs()[recId] = ArrRec{{INVALID_U32, INVALID_U32, 0u}}; }
            else {
                u32 cur = e_arrs()[recId][0];
                for (u32 i = 0u; i + 2u < len; ++i) cur = e_aels()[cur][1];
                e_aels()[cur][1] = INVALID_U32;
                e_arrs()[recId][1] = cur;
                --e_arrs()[recId][2];
            }
            return last;
        }
        case NF_A_SLICE: {
            const u32 len = e_arrs()[recId][2];
            i32 s = (argc >= 1u) ? static_cast<i32>(to_num(args[0])) : 0;
            i32 e = (argc >= 2u && (args[1][0] & 0xFFu) != JV_UNDEF) ? static_cast<i32>(to_num(args[1])) : static_cast<i32>(len);
            if (s < 0) s = static_cast<i32>(len) + s;
            if (e < 0) e = static_cast<i32>(len) + e;
            if (s < 0) s = 0; if (e > static_cast<i32>(len)) e = static_cast<i32>(len);
            const u32 out = e_new_arr(es);
            for (i32 i = s; i < e; ++i) e_arr_push(es, out, e_arr_get(es, recId, static_cast<u32>(i)));
            return v_arr(out);
        }
        case NF_A_JOIN: {
            const JsVal sepV = (argc >= 1u && (args[0][0] & 0xFFu) != JV_UNDEF) ? to_str_val(es, args[0]) : v_str(e_intern(es, ",", 1u), 1u);
            const StringSpan sep = e_str(sepV);
            MultiArray<char[], 256> out{};
            u32 len = 0u;
            const u32 cnt = e_arrs()[recId][2];
            for (u32 i = 0u; i < cnt; ++i) {
                if (i > 0u && sep.length > 0u) {
                    if (len + sep.length + 2u > out.capacity()) out.ensure_capacity(len + sep.length + 128u);
                    std::memcpy(out.data() + len, sep.data, sep.length); len += sep.length;
                }
                const JsVal sv = to_str_val(es, e_arr_get(es, recId, i));
                const StringSpan sp = e_str(sv);
                if (sp.length > 0u) {
                    if (len + sp.length + 2u > out.capacity()) out.ensure_capacity(len + sp.length + 128u);
                    std::memcpy(out.data() + len, sp.data, sp.length); len += sp.length;
                }
            }
            return v_str(e_intern(es, out.data(), len), len);
        }
        case NF_A_FOR_EACH:
        case NF_A_MAP:
        case NF_A_FILTER:
        case NF_A_FIND:
        case NF_A_FIND_INDEX:
        case NF_A_SOME:
        case NF_A_EVERY: {
            const u32 cnt = e_arrs()[recId][2];
            const u32 outArr = (fnId == NF_A_MAP || fnId == NF_A_FILTER) ? e_new_arr(es) : 0u;
            for (u32 i = 0u; i < cnt && es[8] == 0u; ++i) {
                const JsVal el = e_arr_get(es, recId, i);
                JsVal ca[3] = {el, v_num(static_cast<double>(i)), v_arr(recId)};
                const JsVal r = call_value(ctx, es, arg(0u), v_undef(), ca, 3u, depth + 1u);
                if (fnId == NF_A_MAP) e_arr_push(es, outArr, r);
                else if (fnId == NF_A_FILTER) { if (to_bool(r)) e_arr_push(es, outArr, el); }
                else if (fnId == NF_A_FIND) { if (to_bool(r)) return el; }
                else if (fnId == NF_A_FIND_INDEX) { if (to_bool(r)) return v_num(static_cast<double>(i)); }
                else if (fnId == NF_A_SOME) { if (to_bool(r)) return v_bool(true); }
                else if (fnId == NF_A_EVERY) { if (!to_bool(r)) return v_bool(false); }
            }
            if (fnId == NF_A_MAP || fnId == NF_A_FILTER) return v_arr(outArr);
            if (fnId == NF_A_FIND_INDEX) return v_num(-1.0);
            if (fnId == NF_A_SOME) return v_bool(false);
            if (fnId == NF_A_EVERY) return v_bool(true);
            return v_undef();
        }
        case NF_A_REDUCE: {
            const u32 cnt = e_arrs()[recId][2];
            u32 start = 0u;
            JsVal acc = (argc >= 2u) ? args[1] : (cnt > 0u ? (start = 1u, e_arr_get(es, recId, 0u)) : v_undef());
            for (u32 i = start; i < cnt && es[8] == 0u; ++i) {
                JsVal ca[4] = {acc, e_arr_get(es, recId, i), v_num(static_cast<double>(i)), v_arr(recId)};
                acc = call_value(ctx, es, arg(0u), v_undef(), ca, 4u, depth + 1u);
            }
            return acc;
        }
        case NF_A_INCLUDES:
        case NF_A_INDEX_OF: {
            const u32 cnt = e_arrs()[recId][2];
            for (u32 i = 0u; i < cnt; ++i) {
                if (strict_eq(e_arr_get(es, recId, i), arg(0u))) {
                    return (fnId == NF_A_INCLUDES) ? v_bool(true) : v_num(static_cast<double>(i));
                }
            }
            return (fnId == NF_A_INCLUDES) ? v_bool(false) : v_num(-1.0);
        }
        case NF_A_CONCAT: {
            const u32 out = e_new_arr(es);
            for (u32 i = 0u; i < e_arrs()[recId][2]; ++i) e_arr_push(es, out, e_arr_get(es, recId, i));
            for (u32 a = 0u; a < argc; ++a) {
                if ((args[a][0] & 0xFFu) == JV_ARR) {
                    for (u32 k = 0u; k < e_arrs()[args[a][1]][2]; ++k) e_arr_push(es, out, e_arr_get(es, args[a][1], k));
                } else e_arr_push(es, out, args[a]);
            }
            return v_arr(out);
        }
        // String prototype methods
        case NF_S_SPLIT: {
            const StringSpan s = e_str(e_vals()[recId]);
            const u32 out = e_new_arr(es);
            if (argc == 0u || (args[0][0] & 0xFFu) == JV_UNDEF) {
                e_arr_push(es, out, e_vals()[recId]);
                return v_arr(out);
            }
            const StringSpan sep = e_str(to_str_val(es, args[0]));
            if (sep.empty()) {
                // Split into UTF-8 grapheme characters!
                u32 p = 0u;
                while (p < s.length) {
                    const u32 ne = next_grapheme_end(s.data, p, s.length);
                    e_arr_push(es, out, v_str(e_intern(es, s.data + p, ne - p), ne - p));
                    p = ne;
                }
                return v_arr(out);
            }
            u32 p = 0u, seg = 0u;
            while (p + sep.length <= s.length) {
                if (std::memcmp(s.data + p, sep.data, sep.length) == 0) {
                    e_arr_push(es, out, v_str(e_intern(es, s.data + seg, p - seg), p - seg));
                    p += sep.length;
                    seg = p;
                } else ++p;
            }
            e_arr_push(es, out, v_str(e_intern(es, s.data + seg, s.length - seg), s.length - seg));
            return v_arr(out);
        }
        case NF_S_TRIM: {
            const StringSpan s = e_str(e_vals()[recId]);
            u32 a = 0u; while (a < s.length && is_ws(s.data[a])) ++a;
            u32 b = s.length; while (b > a && is_ws(s.data[b - 1u])) --b;
            return v_str(e_intern(es, s.data + a, b - a), b - a);
        }
        case NF_S_UPPER:
        case NF_S_LOWER: {
            const StringSpan s = e_str(e_vals()[recId]);
            MultiArray<char[], 128> b{};
            if (s.length + 2u > b.capacity()) b.ensure_capacity(s.length + 32u);
            for (u32 i = 0u; i < s.length; ++i) {
                char c = s.data[i];
                if (fnId == NF_S_UPPER && c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
                else if (fnId == NF_S_LOWER && c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
                b[i] = c;
            }
            return v_str(e_intern(es, b.data(), s.length), s.length);
        }
        case NF_S_SLICE:
        case NF_S_SUBSTRING: {
            const StringSpan s = e_str(e_vals()[recId]);
            i32 st = (argc >= 1u) ? static_cast<i32>(to_num(args[0])) : 0;
            i32 en = (argc >= 2u && (args[1][0] & 0xFFu) != JV_UNDEF) ? static_cast<i32>(to_num(args[1])) : static_cast<i32>(s.length);
            if (fnId == NF_S_SLICE) {
                if (st < 0) st = static_cast<i32>(s.length) + st;
                if (en < 0) en = static_cast<i32>(s.length) + en;
            }
            if (st < 0) st = 0; if (en < 0) en = 0;
            if (st > static_cast<i32>(s.length)) st = static_cast<i32>(s.length);
            if (en > static_cast<i32>(s.length)) en = static_cast<i32>(s.length);
            if (en <= st) return v_str(e_intern(es, "", 0u), 0u);
            return v_str(e_intern(es, s.data + st, static_cast<u32>(en - st)), static_cast<u32>(en - st));
        }
        case NF_S_INCLUDES:
        case NF_S_INDEX_OF: {
            const StringSpan s = e_str(e_vals()[recId]);
            const StringSpan sub = e_str(to_str_val(es, arg(0u)));
            if (sub.empty()) return (fnId == NF_S_INCLUDES) ? v_bool(true) : v_num(0.0);
            for (u32 i = 0u; i + sub.length <= s.length; ++i) {
                if (std::memcmp(s.data + i, sub.data, sub.length) == 0) {
                    return (fnId == NF_S_INCLUDES) ? v_bool(true) : v_num(static_cast<double>(i));
                }
            }
            return (fnId == NF_S_INCLUDES) ? v_bool(false) : v_num(-1.0);
        }
        case NF_S_STARTS_WITH: {
            const StringSpan s = e_str(e_vals()[recId]);
            const StringSpan sub = e_str(to_str_val(es, arg(0u)));
            return v_bool(s.length >= sub.length && std::memcmp(s.data, sub.data, sub.length) == 0);
        }
        case NF_S_ENDS_WITH: {
            const StringSpan s = e_str(e_vals()[recId]);
            const StringSpan sub = e_str(to_str_val(es, arg(0u)));
            return v_bool(s.length >= sub.length && std::memcmp(s.data + s.length - sub.length, sub.data, sub.length) == 0);
        }
        case NF_S_REPLACE:
        case NF_S_REPLACE_ALL: {
            const StringSpan s = e_str(e_vals()[recId]);
            const StringSpan pat = e_str(to_str_val(es, arg(0u)));
            const StringSpan rep = e_str(to_str_val(es, arg(1u)));
            if (pat.empty()) return e_vals()[recId];
            MultiArray<char[], 256> out{};
            u32 len = 0u, p = 0u;
            bool done = false;
            while (p < s.length) {
                if (!done && p + pat.length <= s.length && std::memcmp(s.data + p, pat.data, pat.length) == 0) {
                    if (len + rep.length + 4u > out.capacity()) out.ensure_capacity(len + rep.length + 128u);
                    if (rep.length > 0u) std::memcpy(out.data() + len, rep.data, rep.length);
                    len += rep.length;
                    p += pat.length;
                    if (fnId == NF_S_REPLACE) done = true;
                } else {
                    if (len + 4u > out.capacity()) out.ensure_capacity(len + 128u);
                    out[len++] = s.data[p++];
                }
            }
            return v_str(e_intern(es, out.data(), len), len);
        }
        case NF_S_CHAR_AT: {
            const StringSpan s = e_str(e_vals()[recId]);
            const i32 idx = static_cast<i32>(to_num(arg(0u)));
            if (idx < 0) return v_str(e_intern(es, "", 0u), 0u);
            u32 cur = 0u, p = 0u;
            while (p < s.length) {
                const u32 ne = next_grapheme_end(s.data, p, s.length);
                if (cur == static_cast<u32>(idx)) return v_str(e_intern(es, s.data + p, ne - p), ne - p);
                p = ne; ++cur;
            }
            return v_str(e_intern(es, "", 0u), 0u);
        }
        default: (void)recKind; return v_undef();
    }
}

JsVal call_value(LangCtx& ctx, EState& es, const JsVal& fnVal, const JsVal& thisVal, const JsVal* args, u32 argc, u32 depth) noexcept {
    if (depth > JS_MAX_DEPTH || es[7] >= JS_MAX_STEPS) return v_undef();
    const u8 fk = static_cast<u8>(fnVal[0] & 0xFFu);
    if (fk == JV_NATIVE) {
        return call_native(ctx, es, fnVal[1], static_cast<u8>((fnVal[0] >> 8u) & 0xFFu), fnVal[2], args, argc, depth + 1u);
    }
    if (fk != JV_FN) return v_undef();
    const JsNode fnd = p_nodes()[fnVal[1]];
    const u32 callEnv = e_new_env(es, fnVal[2]);
    if ((thisVal[0] & 0xFFu) != JV_UNDEF) e_env_define(es, callEnv, StringSpan{"this", 4u}, thisVal);

    // Bind formal parameters
    u32 pCur = fnd[3];
    u32 idx = 0u;
    while (pCur != INVALID_U32) {
        const u32 pat = p_links()[pCur][0];
        if ((p_nodes()[pat][0] & 0xFFu) == AST_PAT_REST) {
            const u32 rest = e_new_arr(es);
            for (u32 k = idx; k < argc; ++k) e_arr_push(es, rest, args[k]);
            bind_pattern(ctx, es, callEnv, p_nodes()[pat][1], v_arr(rest), true, depth + 1u);
            break;
        }
        const JsVal av = (idx < argc) ? args[idx] : v_undef();
        bind_pattern(ctx, es, callEnv, pat, av, true, depth + 1u);
        ++idx;
        pCur = p_links()[pCur][1];
    }

    const u8 isExprArrow = static_cast<u8>((fnd[0] >> 8u) & 0xFFu);
    const u32 prevFlow = es[8];
    const u32 prevFVal = es[9];
    es[8] = 0u;
    JsVal ret = eval_node(ctx, es, callEnv, fnd[4], depth + 1u);
    if (es[8] == 1u) {
        ret = e_vals()[es[9]];
        es[8] = prevFlow;
        es[9] = prevFVal;
        return ret;
    }
    if (es[8] == 4u) return v_undef(); // propagate throw
    es[8] = prevFlow;
    es[9] = prevFVal;
    return isExprArrow ? ret : v_undef();
}

JsVal eval_node(LangCtx& ctx, EState& es, u32 envId, u32 astId, u32 depth) noexcept {
    if (astId == INVALID_U32 || depth > JS_MAX_DEPTH || es[8] != 0u) return v_undef();
    if (++es[7] >= JS_MAX_STEPS) {
        ctx.set_error(LANG_ERR_JS_RUNTIME, es[13], 1u, 1u, StringSpan{"JS compile-time step limit exceeded", 35u});
        es[8] = 4u;
        return v_undef();
    }
    const JsNode nd = p_nodes()[astId];
    const u8 kind = static_cast<u8>(nd[0] & 0xFFu);
    const u8 op   = static_cast<u8>((nd[0] >> 8u) & 0xFFu);

    switch (kind) {
        case AST_NOP: case AST_IMPORT: case AST_EXPORT: case AST_CLASS:
            return v_undef();
        case AST_PROGRAM:
        case AST_BLOCK: {
            const u32 blkEnv = (kind == AST_BLOCK && op == 0u) ? e_new_env(es, envId) : envId;
            // Hoist function declarations in this block
            for (u32 c = nd[1]; c != INVALID_U32; c = p_links()[c][1]) {
                const u32 sn = p_links()[c][0];
                if ((p_nodes()[sn][0] & 0xFFu) == AST_FN_DECL && p_nodes()[sn][2] > 0u) {
                    e_env_define(es, blkEnv, p_str(p_nodes()[sn][1], p_nodes()[sn][2]), v_fn(sn, blkEnv));
                }
            }
            JsVal last = v_undef();
            for (u32 c = nd[1]; c != INVALID_U32 && es[8] == 0u; c = p_links()[c][1]) {
                last = eval_node(ctx, es, blkEnv, p_links()[c][0], depth + 1u);
            }
            return last;
        }
        case AST_VAR_DECL: {
            const JsVal iv = (nd[2] != INVALID_U32) ? eval_node(ctx, es, envId, nd[2], depth + 1u) : v_undef();
            bind_pattern(ctx, es, envId, nd[1], iv, true, depth + 1u);
            return v_undef();
        }
        case AST_FN_DECL:
            if (nd[2] > 0u) e_env_define(es, envId, p_str(nd[1], nd[2]), v_fn(astId, envId));
            return v_undef();
        case AST_FN_EXPR:
            return v_fn(astId, envId);
        case AST_EXPR_STMT:
            return eval_node(ctx, es, envId, nd[1], depth + 1u);
        case AST_LABELED:
            return eval_node(ctx, es, envId, nd[1], depth + 1u);
        case AST_IF: {
            if (to_bool(eval_node(ctx, es, envId, nd[1], depth + 1u))) {
                return eval_node(ctx, es, envId, nd[2], depth + 1u);
            }
            if (nd[3] != INVALID_U32) return eval_node(ctx, es, envId, nd[3], depth + 1u);
            return v_undef();
        }
        case AST_WHILE: {
            while (es[8] == 0u && es[7] < JS_MAX_STEPS && to_bool(eval_node(ctx, es, envId, nd[1], depth + 1u))) {
                (void)eval_node(ctx, es, envId, nd[2], depth + 1u);
                if (es[8] == 2u) { es[8] = 0u; break; }
                if (es[8] == 3u) { es[8] = 0u; }
            }
            return v_undef();
        }
        case AST_DO_WHILE: {
            do {
                (void)eval_node(ctx, es, envId, nd[1], depth + 1u);
                if (es[8] == 2u) { es[8] = 0u; break; }
                if (es[8] == 3u) { es[8] = 0u; }
            } while (es[8] == 0u && es[7] < JS_MAX_STEPS && to_bool(eval_node(ctx, es, envId, nd[2], depth + 1u)));
            return v_undef();
        }
        case AST_FOR: {
            const u32 fEnv = e_new_env(es, envId);
            if (nd[1] != INVALID_U32) (void)eval_node(ctx, es, fEnv, nd[1], depth + 1u);
            while (es[8] == 0u && es[7] < JS_MAX_STEPS) {
                if (nd[2] != INVALID_U32 && !to_bool(eval_node(ctx, es, fEnv, nd[2], depth + 1u))) break;
                (void)eval_node(ctx, es, fEnv, nd[4], depth + 1u);
                if (es[8] == 2u) { es[8] = 0u; break; }
                if (es[8] == 3u) { es[8] = 0u; }
                if (es[8] != 0u) break;
                if (nd[3] != INVALID_U32) (void)eval_node(ctx, es, fEnv, nd[3], depth + 1u);
            }
            return v_undef();
        }
        case AST_FOR_OF: {
            const JsVal seq = eval_node(ctx, es, envId, nd[2], depth + 1u);
            if ((seq[0] & 0xFFu) == JV_ARR) {
                const u32 cnt = e_arrs()[seq[1]][2];
                for (u32 i = 0u; i < cnt && es[8] == 0u && es[7] < JS_MAX_STEPS; ++i) {
                    const u32 itEnv = e_new_env(es, envId);
                    bind_pattern(ctx, es, itEnv, nd[1], e_arr_get(es, seq[1], i), true, depth + 1u);
                    (void)eval_node(ctx, es, itEnv, nd[3], depth + 1u);
                    if (es[8] == 2u) { es[8] = 0u; break; }
                    if (es[8] == 3u) { es[8] = 0u; }
                }
            } else if ((seq[0] & 0xFFu) == JV_STR) {
                const StringSpan sp = e_str(seq);
                u32 p = 0u;
                while (p < sp.length && es[8] == 0u && es[7] < JS_MAX_STEPS) {
                    const u32 ne = next_grapheme_end(sp.data, p, sp.length);
                    const u32 itEnv = e_new_env(es, envId);
                    bind_pattern(ctx, es, itEnv, nd[1], v_str(e_intern(es, sp.data + p, ne - p), ne - p), true, depth + 1u);
                    (void)eval_node(ctx, es, itEnv, nd[3], depth + 1u);
                    if (es[8] == 2u) { es[8] = 0u; break; }
                    if (es[8] == 3u) { es[8] = 0u; }
                    p = ne;
                }
            }
            return v_undef();
        }
        case AST_FOR_IN: {
            const JsVal obj = eval_node(ctx, es, envId, nd[2], depth + 1u);
            if ((obj[0] & 0xFFu) == JV_OBJ) {
                for (u32 cur = e_objs()[obj[1]][0]; cur != INVALID_U32 && es[8] == 0u; cur = e_binds()[cur][3]) {
                    const u32 itEnv = e_new_env(es, envId);
                    bind_pattern(ctx, es, itEnv, nd[1], v_str(e_binds()[cur][0], e_binds()[cur][1]), true, depth + 1u);
                    (void)eval_node(ctx, es, itEnv, nd[3], depth + 1u);
                    if (es[8] == 2u) { es[8] = 0u; break; }
                    if (es[8] == 3u) { es[8] = 0u; }
                }
            }
            return v_undef();
        }
        case AST_SWITCH: {
            const JsVal disc = eval_node(ctx, es, envId, nd[1], depth + 1u);
            bool matched = false;
            u32 defCur = INVALID_U32;
            for (u32 c = nd[2]; c != INVALID_U32 && es[8] == 0u; c = p_links()[c][1]) {
                const JsNode cn = p_nodes()[p_links()[c][0]];
                if (cn[1] == INVALID_U32) { defCur = c; continue; }
                if (!matched && strict_eq(disc, eval_node(ctx, es, envId, cn[1], depth + 1u))) matched = true;
                if (matched) {
                    for (u32 s = cn[2]; s != INVALID_U32 && es[8] == 0u; s = p_links()[s][1]) {
                        (void)eval_node(ctx, es, envId, p_links()[s][0], depth + 1u);
                    }
                    if (es[8] == 2u) { es[8] = 0u; break; }
                }
            }
            if (!matched && defCur != INVALID_U32 && es[8] == 0u) {
                const JsNode cn = p_nodes()[p_links()[defCur][0]];
                for (u32 s = cn[2]; s != INVALID_U32 && es[8] == 0u; s = p_links()[s][1]) {
                    (void)eval_node(ctx, es, envId, p_links()[s][0], depth + 1u);
                }
                if (es[8] == 2u) es[8] = 0u;
            }
            return v_undef();
        }
        case AST_RETURN: {
            const JsVal rv = (nd[1] != INVALID_U32) ? eval_node(ctx, es, envId, nd[1], depth + 1u) : v_undef();
            es[8] = 1u;
            es[9] = e_alloc_val(es, rv);
            return rv;
        }
        case AST_BREAK:    es[8] = 2u; return v_undef();
        case AST_CONTINUE: es[8] = 3u; return v_undef();
        case AST_THROW: {
            const JsVal tv = eval_node(ctx, es, envId, nd[1], depth + 1u);
            es[8] = 4u; es[9] = e_alloc_val(es, tv);
            return v_undef();
        }
        case AST_TRY: {
            (void)eval_node(ctx, es, envId, nd[1], depth + 1u);
            if (es[8] == 4u && nd[3] != INVALID_U32) {
                const JsVal err = e_vals()[es[9]];
                es[8] = 0u;
                const u32 cEnv = e_new_env(es, envId);
                if (nd[2] != INVALID_U32) bind_pattern(ctx, es, cEnv, nd[2], err, true, depth + 1u);
                (void)eval_node(ctx, es, cEnv, nd[3], depth + 1u);
            }
            if (nd[4] != INVALID_U32) {
                const u32 pf = es[8], pv = es[9];
                es[8] = 0u;
                (void)eval_node(ctx, es, envId, nd[4], depth + 1u);
                if (es[8] == 0u) { es[8] = pf; es[9] = pv; }
            }
            return v_undef();
        }
        case AST_NUM:   return v_num(parse_num_span(p_str(nd[1], nd[2])));
        case AST_STR:   return v_str(e_intern(es, p_str(nd[1], nd[2]).data, nd[2]), nd[2]);
        case AST_REGEX: return v_str(e_intern(es, p_str(nd[1], nd[2]).data, nd[2]), nd[2]);
        case AST_BOOL:  return v_bool(op != 0u);
        case AST_NULL:  return v_null();
        case AST_THIS: {
            bool found = false;
            const JsVal tv = e_env_get(es, envId, StringSpan{"this", 4u}, &found);
            if (found) return tv;
            return (es[12] != INVALID_U32) ? v_dom(es[12]) : v_undef();
        }
        case AST_IDENT: return e_env_get(es, envId, p_str(nd[1], nd[2]));
        case AST_TPL: {
            MultiArray<char[], 256> out{};
            u32 len = 0u;
            for (u32 c = nd[1]; c != INVALID_U32; c = p_links()[c][1]) {
                const JsVal pv = to_str_val(es, eval_node(ctx, es, envId, p_links()[c][0], depth + 1u));
                const StringSpan sp = e_str(pv);
                if (sp.length > 0u) {
                    if (len + sp.length + 4u > out.capacity()) out.ensure_capacity(len + sp.length + 128u);
                    std::memcpy(out.data() + len, sp.data, sp.length);
                    len += sp.length;
                }
            }
            return v_str(e_intern(es, out.data(), len), len);
        }
        case AST_ARRAY: {
            const u32 arr = e_new_arr(es);
            for (u32 c = nd[1]; c != INVALID_U32; c = p_links()[c][1]) {
                const u32 en = p_links()[c][0];
                if ((p_nodes()[en][0] & 0xFFu) == AST_SPREAD) {
                    const JsVal spv = eval_node(ctx, es, envId, p_nodes()[en][1], depth + 1u);
                    if ((spv[0] & 0xFFu) == JV_ARR) {
                        for (u32 i = 0u; i < e_arrs()[spv[1]][2]; ++i) e_arr_push(es, arr, e_arr_get(es, spv[1], i));
                    } else if ((spv[0] & 0xFFu) == JV_STR) {
                        // `[...str]` splits into grapheme-cluster-safe UTF-8 characters!
                        const StringSpan s = e_str(spv);
                        u32 p = 0u;
                        while (p < s.length) {
                            const u32 ne = next_grapheme_end(s.data, p, s.length);
                            e_arr_push(es, arr, v_str(e_intern(es, s.data + p, ne - p), ne - p));
                            p = ne;
                        }
                    }
                } else {
                    e_arr_push(es, arr, eval_node(ctx, es, envId, en, depth + 1u));
                }
            }
            return v_arr(arr);
        }
        case AST_OBJECT: {
            const u32 obj = e_new_obj(es);
            for (u32 c = nd[1]; c != INVALID_U32; c = p_links()[c][1]) {
                const u32 pn = p_links()[c][0];
                const JsNode pnd = p_nodes()[pn];
                if ((pnd[0] & 0xFFu) == AST_SPREAD) {
                    const JsVal spv = eval_node(ctx, es, envId, pnd[1], depth + 1u);
                    if ((spv[0] & 0xFFu) == JV_OBJ) {
                        for (u32 b = e_objs()[spv[1]][0]; b != INVALID_U32; b = e_binds()[b][3]) {
                            e_obj_set(es, obj, StringSpan{e_strs().data() + e_binds()[b][0], e_binds()[b][1]}, e_vals()[e_binds()[b][2]]);
                        }
                    }
                } else if ((pnd[0] & 0xFFu) == AST_PROP) {
                    const u8 comp = static_cast<u8>((pnd[0] >> 8u) & 0xFFu);
                    StringSpan kSp{};
                    if (comp) kSp = e_str(to_str_val(es, eval_node(ctx, es, envId, pnd[1], depth + 1u)));
                    else      kSp = p_str(p_nodes()[pnd[1]][1], p_nodes()[pnd[1]][2]);
                    e_obj_set(es, obj, kSp, eval_node(ctx, es, envId, pnd[2], depth + 1u));
                }
            }
            return v_obj(obj);
        }
        case AST_MEMBER: {
            const JsVal obj = eval_node(ctx, es, envId, nd[1], depth + 1u);
            if (op == 1u && ((obj[0] & 0xFFu) == JV_NULL || (obj[0] & 0xFFu) == JV_UNDEF)) return v_undef();
            return get_member(ctx, es, obj, p_str(nd[2], nd[3]));
        }
        case AST_INDEX: {
            const JsVal obj = eval_node(ctx, es, envId, nd[1], depth + 1u);
            if (op == 1u && ((obj[0] & 0xFFu) == JV_NULL || (obj[0] & 0xFFu) == JV_UNDEF)) return v_undef();
            const JsVal idx = eval_node(ctx, es, envId, nd[2], depth + 1u);
            if ((obj[0] & 0xFFu) == JV_ARR && (idx[0] & 0xFFu) == JV_NUM) {
                const i32 i = static_cast<i32>(v_as_num_raw(idx));
                return (i >= 0) ? e_arr_get(es, obj[1], static_cast<u32>(i)) : v_undef();
            }
            return get_member(ctx, es, obj, e_str(to_str_val(es, idx)));
        }
        case AST_CALL:
        case AST_NEW: {
            JsVal thisV = v_undef();
            JsVal callee = v_undef();
            const JsNode cn = p_nodes()[nd[1]];
            if ((cn[0] & 0xFFu) == AST_MEMBER) {
                thisV = eval_node(ctx, es, envId, cn[1], depth + 1u);
                if (op == 1u && ((thisV[0] & 0xFFu) == JV_NULL || (thisV[0] & 0xFFu) == JV_UNDEF)) return v_undef();
                callee = get_member(ctx, es, thisV, p_str(cn[2], cn[3]));
            } else if ((cn[0] & 0xFFu) == AST_INDEX) {
                thisV = eval_node(ctx, es, envId, cn[1], depth + 1u);
                const JsVal k = eval_node(ctx, es, envId, cn[2], depth + 1u);
                callee = get_member(ctx, es, thisV, e_str(to_str_val(es, k)));
            } else {
                callee = eval_node(ctx, es, envId, nd[1], depth + 1u);
            }
            if (op == 1u && ((callee[0] & 0xFFu) == JV_NULL || (callee[0] & 0xFFu) == JV_UNDEF)) return v_undef();
            MultiArray<JsVal, 32> args{};
            u32 argc = 0u;
            for (u32 c = nd[2]; c != INVALID_U32 && argc < 32u; c = p_links()[c][1]) {
                const u32 an = p_links()[c][0];
                if ((p_nodes()[an][0] & 0xFFu) == AST_SPREAD) {
                    const JsVal spv = eval_node(ctx, es, envId, p_nodes()[an][1], depth + 1u);
                    if ((spv[0] & 0xFFu) == JV_ARR) {
                        for (u32 i = 0u; i < e_arrs()[spv[1]][2] && argc < 32u; ++i) args[argc++] = e_arr_get(es, spv[1], i);
                    }
                } else {
                    args[argc++] = eval_node(ctx, es, envId, an, depth + 1u);
                }
            }
            return call_value(ctx, es, callee, thisV, args.data(), argc, depth + 1u);
        }
        case AST_UNARY: {
            const JsVal a = eval_node(ctx, es, envId, nd[1], depth + 1u);
            switch (static_cast<TokKind>(op)) {
                case TK_BANG:  return v_bool(!to_bool(a));
                case TK_MINUS: return v_num(-to_num(a));
                case TK_PLUS:  return v_num(to_num(a));
                case TK_TILDE: return v_num(static_cast<double>(~static_cast<i32>(to_num(a))));
                case TK_VOID:  return v_undef();
                case TK_TYPEOF: {
                    const u8 k = static_cast<u8>(a[0] & 0xFFu);
                    if (k == JV_UNDEF) return v_str(e_intern(es, "undefined", 9u), 9u);
                    if (k == JV_BOOL)  return v_str(e_intern(es, "boolean", 7u), 7u);
                    if (k == JV_NUM)   return v_str(e_intern(es, "number", 6u), 6u);
                    if (k == JV_STR)   return v_str(e_intern(es, "string", 6u), 6u);
                    if (k == JV_FN || k == JV_NATIVE) return v_str(e_intern(es, "function", 8u), 8u);
                    return v_str(e_intern(es, "object", 6u), 6u);
                }
                default: return a;
            }
        }
        case AST_UPDATE: {
            const double delta = (op == 1u) ? 1.0 : -1.0;
            const bool isPre = (nd[2] != 0u);
            const JsNode tn = p_nodes()[nd[1]];
            const double oldV = to_num(eval_node(ctx, es, envId, nd[1], depth + 1u));
            const JsVal newV = v_num(oldV + delta);
            if ((tn[0] & 0xFFu) == AST_IDENT) e_env_set(es, envId, p_str(tn[1], tn[2]), newV);
            else if ((tn[0] & 0xFFu) == AST_MEMBER) set_member(ctx, es, eval_node(ctx, es, envId, tn[1], depth + 1u), p_str(tn[2], tn[3]), newV);
            else if ((tn[0] & 0xFFu) == AST_INDEX) set_member(ctx, es, eval_node(ctx, es, envId, tn[1], depth + 1u), e_str(to_str_val(es, eval_node(ctx, es, envId, tn[2], depth + 1u))), newV);
            return isPre ? newV : v_num(oldV);
        }
        case AST_LOGICAL: {
            const JsVal l = eval_node(ctx, es, envId, nd[1], depth + 1u);
            if (op == TK_AND) return to_bool(l) ? eval_node(ctx, es, envId, nd[2], depth + 1u) : l;
            if (op == TK_OR)  return to_bool(l) ? l : eval_node(ctx, es, envId, nd[2], depth + 1u);
            if (op == TK_QQ)  return ((l[0] & 0xFFu) != JV_NULL && (l[0] & 0xFFu) != JV_UNDEF) ? l : eval_node(ctx, es, envId, nd[2], depth + 1u);
            return l;
        }
        case AST_COND:
            return to_bool(eval_node(ctx, es, envId, nd[1], depth + 1u))
                ? eval_node(ctx, es, envId, nd[2], depth + 1u)
                : eval_node(ctx, es, envId, nd[3], depth + 1u);
        case AST_SEQ: {
            JsVal last = v_undef();
            for (u32 c = nd[1]; c != INVALID_U32; c = p_links()[c][1]) {
                last = eval_node(ctx, es, envId, p_links()[c][0], depth + 1u);
            }
            return last;
        }
        case AST_BINARY: {
            const JsVal l = eval_node(ctx, es, envId, nd[1], depth + 1u);
            const JsVal r = eval_node(ctx, es, envId, nd[2], depth + 1u);
            if (op == TK_PLUS) {
                if ((l[0] & 0xFFu) == JV_STR || (r[0] & 0xFFu) == JV_STR) {
                    const StringSpan sl = e_str(to_str_val(es, l));
                    const StringSpan sr = e_str(to_str_val(es, r));
                    MultiArray<char[], 256> b{};
                    if (sl.length + sr.length + 2u > b.capacity()) b.ensure_capacity(sl.length + sr.length + 64u);
                    if (sl.length > 0u) std::memcpy(b.data(), sl.data, sl.length);
                    if (sr.length > 0u) std::memcpy(b.data() + sl.length, sr.data, sr.length);
                    return v_str(e_intern(es, b.data(), sl.length + sr.length), sl.length + sr.length);
                }
                return v_num(to_num(l) + to_num(r));
            }
            if (op == TK_EQEQEQ) return v_bool(strict_eq(l, r));
            if (op == TK_NEQEQ)  return v_bool(!strict_eq(l, r));
            if (op == TK_EQEQ || op == TK_NEQ) {
                bool eq = strict_eq(l, r);
                if (!eq) {
                    const u8 kl = static_cast<u8>(l[0] & 0xFFu), kr = static_cast<u8>(r[0] & 0xFFu);
                    if ((kl == JV_NULL && kr == JV_UNDEF) || (kl == JV_UNDEF && kr == JV_NULL)) eq = true;
                    else if ((kl == JV_NUM || kl == JV_BOOL || kl == JV_STR) && (kr == JV_NUM || kr == JV_BOOL || kr == JV_STR)) {
                        eq = (to_num(l) == to_num(r));
                    }
                }
                return v_bool(op == TK_EQEQ ? eq : !eq);
            }
            const double dl = to_num(l), dr = to_num(r);
            switch (static_cast<TokKind>(op)) {
                case TK_MINUS:    return v_num(dl - dr);
                case TK_STAR:     return v_num(dl * dr);
                case TK_SLASH:    return v_num(dl / dr);
                case TK_PERCENT:  return v_num(std::fmod(dl, dr));
                case TK_STARSTAR: return v_num(std::pow(dl, dr));
                case TK_LT:       return v_bool(dl < dr);
                case TK_LE:       return v_bool(dl <= dr);
                case TK_GT:       return v_bool(dl > dr);
                case TK_GE:       return v_bool(dl >= dr);
                case TK_SHL:      return v_num(static_cast<double>(static_cast<i32>(dl) << (static_cast<u32>(static_cast<i32>(dr)) & 31u)));
                case TK_SHR:      return v_num(static_cast<double>(static_cast<i32>(dl) >> (static_cast<u32>(static_cast<i32>(dr)) & 31u)));
                case TK_USHR:     return v_num(static_cast<double>(static_cast<u32>(static_cast<i32>(dl)) >> (static_cast<u32>(static_cast<i32>(dr)) & 31u)));
                case TK_AMP:      return v_num(static_cast<double>(static_cast<i32>(dl) & static_cast<i32>(dr)));
                case TK_PIPE:     return v_num(static_cast<double>(static_cast<i32>(dl) | static_cast<i32>(dr)));
                case TK_CARET:    return v_num(static_cast<double>(static_cast<i32>(dl) ^ static_cast<i32>(dr)));
                default:          return v_undef();
            }
        }
        case AST_ASSIGN: {
            const JsVal r = eval_node(ctx, es, envId, nd[2], depth + 1u);
            JsVal finalVal = r;
            if (op != TK_ASSIGN) {
                const JsVal cur = eval_node(ctx, es, envId, nd[1], depth + 1u);
                if (op == TK_PLUS_EQ) {
                    if ((cur[0] & 0xFFu) == JV_STR || (r[0] & 0xFFu) == JV_STR) {
                        const StringSpan sl = e_str(to_str_val(es, cur));
                        const StringSpan sr = e_str(to_str_val(es, r));
                        MultiArray<char[], 256> b{};
                        if (sl.length + sr.length + 2u > b.capacity()) b.ensure_capacity(sl.length + sr.length + 64u);
                        if (sl.length > 0u) std::memcpy(b.data(), sl.data, sl.length);
                        if (sr.length > 0u) std::memcpy(b.data() + sl.length, sr.data, sr.length);
                        finalVal = v_str(e_intern(es, b.data(), sl.length + sr.length), sl.length + sr.length);
                    } else finalVal = v_num(to_num(cur) + to_num(r));
                } else if (op == TK_MINUS_EQ) finalVal = v_num(to_num(cur) - to_num(r));
                else if (op == TK_STAR_EQ)    finalVal = v_num(to_num(cur) * to_num(r));
                else if (op == TK_SLASH_EQ)   finalVal = v_num(to_num(cur) / to_num(r));
                else if (op == TK_MOD_EQ)     finalVal = v_num(std::fmod(to_num(cur), to_num(r)));
                else if (op == TK_QQ_EQ)      finalVal = ((cur[0] & 0xFFu) != JV_NULL && (cur[0] & 0xFFu) != JV_UNDEF) ? cur : r;
                else if (op == TK_OR_EQ)      finalVal = to_bool(cur) ? cur : r;
                else if (op == TK_AND_EQ)     finalVal = to_bool(cur) ? r : cur;
            }
            const JsNode ln = p_nodes()[nd[1]];
            const u8 lk = static_cast<u8>(ln[0] & 0xFFu);
            if (lk == AST_IDENT) {
                e_env_set(es, envId, p_str(ln[1], ln[2]), finalVal);
            } else if (lk == AST_MEMBER) {
                const JsVal obj = eval_node(ctx, es, envId, ln[1], depth + 1u);
                set_member(ctx, es, obj, p_str(ln[2], ln[3]), finalVal);
            } else if (lk == AST_INDEX) {
                const JsVal obj = eval_node(ctx, es, envId, ln[1], depth + 1u);
                const JsVal key = eval_node(ctx, es, envId, ln[2], depth + 1u);
                if ((obj[0] & 0xFFu) == JV_ARR && (key[0] & 0xFFu) == JV_NUM) {
                    const i32 idx = static_cast<i32>(v_as_num_raw(key));
                    if (idx >= 0) e_arr_set(es, obj[1], static_cast<u32>(idx), finalVal);
                } else {
                    set_member(ctx, es, obj, e_str(to_str_val(es, key)), finalVal);
                }
            } else if (lk == AST_PAT_ARR || lk == AST_PAT_OBJ) {
                bind_pattern(ctx, es, envId, nd[1], finalVal, false, depth + 1u);
            }
            return finalVal;
        }
        default: return v_undef();
    }
}

void install_globals(LangCtx& ctx, EState& es, u32 gEnv, u32 boundThisDom) noexcept {
    // 1. document / doc object
    const u32 docObj = e_new_obj(es);
    e_obj_set(es, docObj, StringSpan{"querySelector", 13u},          v_native(NF_DOC_QS));
    e_obj_set(es, docObj, StringSpan{"querySelectorAll", 16u},       v_native(NF_DOC_QSA));
    e_obj_set(es, docObj, StringSpan{"getElementById", 14u},         v_native(NF_DOC_BY_ID));
    e_obj_set(es, docObj, StringSpan{"getElementsByClassName", 22u}, v_native(NF_DOC_BY_CLS));
    e_obj_set(es, docObj, StringSpan{"getElementsByTagName", 20u},   v_native(NF_DOC_BY_TAG));
    e_obj_set(es, docObj, StringSpan{"createElement", 13u},          v_native(NF_DOC_CREATE));
    e_obj_set(es, docObj, StringSpan{"createTextNode", 14u},         v_native(NF_DOC_CREATE_TEXT));

    // Locate singleton <timeline> (auto-creating for pure-JS projects), <config>, <body>
    u32 tlNode = INVALID_U32, cfgNode = INVALID_U32, bodyNode = INVALID_U32;
    query_dom_recursive(ctx, es, 0u, StringSpan{"timeline", 8u}, true, 0u, tlNode);
    query_dom_recursive(ctx, es, 0u, StringSpan{"config", 6u},   true, 0u, cfgNode);
    query_dom_recursive(ctx, es, 0u, StringSpan{"body", 4u},     true, 0u, bodyNode);
    if (tlNode == INVALID_U32) {
        tlNode = (bodyNode != INVALID_U32) ? bodyNode : ctx.ensure_singleton_timeline();
    }
    e_obj_set(es, docObj, StringSpan{"timeline", 8u}, v_dom(tlNode));
    e_obj_set(es, docObj, StringSpan{"body", 4u},     v_dom(tlNode));
    if (cfgNode != INVALID_U32) e_obj_set(es, docObj, StringSpan{"config", 6u}, v_dom(cfgNode));
    e_obj_set(es, docObj, StringSpan{"lyrics", 6u},   v_str(e_intern(es, ctx.lyricsSpan.data, ctx.lyricsSpan.length), ctx.lyricsSpan.length));

    e_env_define(es, gEnv, StringSpan{"document", 8u}, v_obj(docObj));
    e_env_define(es, gEnv, StringSpan{"doc", 3u},      v_obj(docObj));
    e_env_define(es, gEnv, StringSpan{"timeline", 8u}, v_dom(tlNode));
    if (cfgNode != INVALID_U32) e_env_define(es, gEnv, StringSpan{"config", 6u}, v_dom(cfgNode));
    e_env_define(es, gEnv, StringSpan{"LYRICS", 6u},   v_str(e_intern(es, ctx.lyricsSpan.data, ctx.lyricsSpan.length), ctx.lyricsSpan.length));

    // Convenience global shorthands: $, $$, at, style
    e_env_define(es, gEnv, StringSpan{"$", 1u},     v_native(NF_DOC_QS));
    e_env_define(es, gEnv, StringSpan{"$$", 2u},    v_native(NF_DOC_QSA));
    e_env_define(es, gEnv, StringSpan{"at", 2u},    v_native(NF_AT_REGIME));
    e_env_define(es, gEnv, StringSpan{"style", 5u}, v_native(NF_STYLE_RULE));

    // Scoped bindings for inline `<script>` inside `<div>` / `<text>` / etc.!
    if (boundThisDom != INVALID_U32 && boundThisDom < ctx.domNodeUsed) {
        const JsVal tv = v_dom(boundThisDom);
        e_env_define(es, gEnv, StringSpan{"this", 4u},           tv);
        e_env_define(es, gEnv, StringSpan{"el", 2u},             tv);
        e_env_define(es, gEnv, StringSpan{"element", 7u},        tv);
        e_env_define(es, gEnv, StringSpan{"parent", 6u},         tv);
        e_env_define(es, gEnv, StringSpan{"currentElement", 14u}, tv);
    }

    // 2. Math
    const u32 mObj = e_new_obj(es);
    e_obj_set(es, mObj, StringSpan{"PI", 2u},     v_num(3.14159265358979323846));
    e_obj_set(es, mObj, StringSpan{"E", 1u},      v_num(2.71828182845904523536));
    e_obj_set(es, mObj, StringSpan{"TAU", 3u},    v_num(6.28318530717958647692));
    e_obj_set(es, mObj, StringSpan{"sin", 3u},    v_native(NF_MATH_SIN));
    e_obj_set(es, mObj, StringSpan{"cos", 3u},    v_native(NF_MATH_COS));
    e_obj_set(es, mObj, StringSpan{"tan", 3u},    v_native(NF_MATH_TAN));
    e_obj_set(es, mObj, StringSpan{"asin", 4u},   v_native(NF_MATH_ASIN));
    e_obj_set(es, mObj, StringSpan{"acos", 4u},   v_native(NF_MATH_ACOS));
    e_obj_set(es, mObj, StringSpan{"atan", 4u},   v_native(NF_MATH_ATAN));
    e_obj_set(es, mObj, StringSpan{"atan2", 5u},  v_native(NF_MATH_ATAN2));
    e_obj_set(es, mObj, StringSpan{"abs", 3u},    v_native(NF_MATH_ABS));
    e_obj_set(es, mObj, StringSpan{"floor", 5u},  v_native(NF_MATH_FLOOR));
    e_obj_set(es, mObj, StringSpan{"ceil", 4u},   v_native(NF_MATH_CEIL));
    e_obj_set(es, mObj, StringSpan{"round", 5u},  v_native(NF_MATH_ROUND));
    e_obj_set(es, mObj, StringSpan{"trunc", 5u},  v_native(NF_MATH_TRUNC));
    e_obj_set(es, mObj, StringSpan{"sqrt", 4u},   v_native(NF_MATH_SQRT));
    e_obj_set(es, mObj, StringSpan{"pow", 3u},    v_native(NF_MATH_POW));
    e_obj_set(es, mObj, StringSpan{"exp", 3u},    v_native(NF_MATH_EXP));
    e_obj_set(es, mObj, StringSpan{"log", 3u},    v_native(NF_MATH_LOG));
    e_obj_set(es, mObj, StringSpan{"log2", 4u},   v_native(NF_MATH_LOG2));
    e_obj_set(es, mObj, StringSpan{"min", 3u},    v_native(NF_MATH_MIN));
    e_obj_set(es, mObj, StringSpan{"max", 3u},    v_native(NF_MATH_MAX));
    e_obj_set(es, mObj, StringSpan{"sign", 4u},   v_native(NF_MATH_SIGN));
    e_obj_set(es, mObj, StringSpan{"random", 6u}, v_native(NF_MATH_RANDOM));
    e_env_define(es, gEnv, StringSpan{"Math", 4u}, v_obj(mObj));

    // 3. Object, Array, console & global functions
    const u32 oObj = e_new_obj(es);
    e_obj_set(es, oObj, StringSpan{"keys", 4u},    v_native(NF_OBJ_KEYS));
    e_obj_set(es, oObj, StringSpan{"values", 6u},  v_native(NF_OBJ_VALUES));
    e_obj_set(es, oObj, StringSpan{"entries", 7u}, v_native(NF_OBJ_ENTRIES));
    e_obj_set(es, oObj, StringSpan{"assign", 6u},  v_native(NF_OBJ_ASSIGN));
    e_env_define(es, gEnv, StringSpan{"Object", 6u}, v_obj(oObj));

    const u32 aObj = e_new_obj(es);
    e_obj_set(es, aObj, StringSpan{"isArray", 7u}, v_native(NF_ARR_IS_ARRAY));
    e_obj_set(es, aObj, StringSpan{"from", 4u},    v_native(NF_ARR_FROM));
    e_env_define(es, gEnv, StringSpan{"Array", 5u}, v_obj(aObj));

    const u32 cObj = e_new_obj(es);
    e_obj_set(es, cObj, StringSpan{"log", 3u},   v_native(NF_NOOP));
    e_obj_set(es, cObj, StringSpan{"warn", 4u},  v_native(NF_NOOP));
    e_obj_set(es, cObj, StringSpan{"error", 5u}, v_native(NF_NOOP));
    e_env_define(es, gEnv, StringSpan{"console", 7u}, v_obj(cObj));

    e_env_define(es, gEnv, StringSpan{"clamp", 5u},      v_native(NF_CLAMP));
    e_env_define(es, gEnv, StringSpan{"mix", 3u},        v_native(NF_MIX));
    e_env_define(es, gEnv, StringSpan{"lerp", 4u},       v_native(NF_MIX));
    e_env_define(es, gEnv, StringSpan{"smoothstep", 10u},v_native(NF_SMOOTHSTEP));
    e_env_define(es, gEnv, StringSpan{"Number", 6u},     v_native(NF_NUMBER));
    e_env_define(es, gEnv, StringSpan{"parseInt", 8u},   v_native(NF_PARSE_INT));
    e_env_define(es, gEnv, StringSpan{"parseFloat", 10u},v_native(NF_PARSE_FLOAT));
    e_env_define(es, gEnv, StringSpan{"String", 6u},     v_native(NF_STRING));
    e_env_define(es, gEnv, StringSpan{"Boolean", 7u},    v_native(NF_BOOLEAN));
    e_env_define(es, gEnv, StringSpan{"isNaN", 5u},      v_native(NF_IS_NAN));
    e_env_define(es, gEnv, StringSpan{"isFinite", 8u},   v_native(NF_IS_FINITE));
    e_env_define(es, gEnv, StringSpan{"undefined", 9u},  v_undef());
    e_env_define(es, gEnv, StringSpan{"NaN", 3u},        v_num(static_cast<double>(NAN)));
    e_env_define(es, gEnv, StringSpan{"Infinity", 8u},   v_num(static_cast<double>(INFINITY)));
}

} // namespace

bool parse_js_syntax_only(StringSpan src, u32 tabId, LangDiag& outDiag, char* outDiagMsg, u32 diagCap) noexcept {
    outDiag = LangDiag{{LANG_OK, tabId, 1u, 1u}};
    if (outDiagMsg && diagCap > 0u) outDiagMsg[0] = '\0';
    if (src.empty()) return true;
    u32 rootAst = 0u;
    PState ps{};
    return parse_js_program(src, tabId, rootAst, ps, outDiag, outDiagMsg, diagCap);
}

bool eval_js_on_dom(LangCtx& ctx, StringSpan src, u32 tabId, u32 boundThisDomNode) noexcept {
    if (src.empty()) return true;
    u32 rootAst = 0u;
    PState ps{};
    LangDiag d{{LANG_OK, tabId, 1u, 1u}};
    MultiArray<char, 256> msg{};
    msg[0] = '\0';
    if (!parse_js_program(src, tabId, rootAst, ps, d, msg.data(), static_cast<u32>(msg.size()))) {
        u32 ml = 0u;
        while (ml < 255u && msg[ml]) ++ml;
        ctx.set_error(d[0], d[1], d[2], d[3], StringSpan{msg.data(), ml});
        return false;
    }

    EState es{};
    es[10] = INVALID_U32;     // activeRegimeIdx = none
    es[11] = 0x1337C0DEu;     // deterministic PRNG seed
    es[12] = boundThisDomNode;
    es[13] = tabId;
    const u32 gEnv = e_new_env(es, INVALID_U32);
    install_globals(ctx, es, gEnv, boundThisDomNode);
    (void)eval_node(ctx, es, gEnv, rootAst, 0u);
    return ctx.diag[0] == LANG_OK;
}

} // namespace stockcut::lang
