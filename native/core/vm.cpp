// ============================================================================
// native/core/vm.cpp
// DUAL-TARGET EXPRESSION COMPILER, STATIC ANALYZER & 4-WIDE SIMD128 REGISTER VM
// ============================================================================
#include "vm.h"
#include "calc.h"
#include "hash.h"
#include "../audio/script.h"
#include "../effect/registry.h"
#include "../effect/algebra.h"
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace vm {

namespace {

enum Tk : u8 {
    TK_EOF = 0u, TK_ID, TK_NUM,
    TK_LP, TK_RP, TK_LB, TK_RB, TK_LC, TK_RC,
    TK_COMMA, TK_SEMI, TK_DOT, TK_QUEST, TK_COLON,
    TK_ADD, TK_SUB, TK_MUL, TK_DIV, TK_MOD,
    TK_SET, TK_ADDEQ, TK_SUBEQ, TK_MULEQ, TK_DIVEQ,
    TK_EQ, TK_NE, TK_LT, TK_LE, TK_GT, TK_GE,
    TK_AND, TK_OR, TK_NOT
};

struct Tok { u8 k, isInt; u16 len; u32 off; float v; };

constexpr u32 MAX_TOKS = 1024u;

inline bool is_ws(char c) noexcept  { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
inline bool is_id0(char c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
inline bool is_dig(char c) noexcept { return c >= '0' && c <= '9'; }
inline bool is_id(char c) noexcept  { return is_id0(c) || is_dig(c); }
inline bool is_assign(u8 k) noexcept { return k >= TK_SET && k <= TK_DIVEQ; }

inline bool eq(const char* src, const Tok& t, const char* s) noexcept {
    u32 i = 0u;
    while (i < t.len && s[i]) { if (src[t.off + i] != s[i]) return false; ++i; }
    return i == t.len && s[i] == '\0';
}

[[nodiscard]] inline u32 tok_hash(const char* src, const Tok& t) noexcept {
    return fnv1a_32_n(src + t.off, t.len);
}

[[nodiscard]] constexpr i32 in_of(u32 h) noexcept {
    switch (h) {
        case fnv1a_32_str("t"):         return IN_T;
        case fnv1a_32_str("tMs"):       return IN_T_MS;
        case fnv1a_32_str("dur"):       return IN_DUR;
        case fnv1a_32_str("durMs"):     return IN_DUR_MS;
        case fnv1a_32_str("rem"):       case fnv1a_32_str("remain"):   return IN_REM;
        case fnv1a_32_str("remMs"):     case fnv1a_32_str("remainMs"): return IN_REM_MS;
        case fnv1a_32_str("u"):         return IN_U;
        case fnv1a_32_str("now"):       return IN_NOW;
        case fnv1a_32_str("bass"):      return IN_BASS;
        case fnv1a_32_str("i"):         case fnv1a_32_str("idx"):       case fnv1a_32_str("unitIdx"):   return IN_IDX;
        case fnv1a_32_str("n"):         case fnv1a_32_str("unitCount"): return IN_CNT;
        case fnv1a_32_str("ui"):        case fnv1a_32_str("unitNorm"):  return IN_NORM;
        case fnv1a_32_str("start"):     case fnv1a_32_str("unitStart"): return IN_START;
        case fnv1a_32_str("unitDur"):   return IN_UDUR;
        case fnv1a_32_str("dt"):        return IN_DT;
        case fnv1a_32_str("cx"):        return IN_CX;
        case fnv1a_32_str("cy"):        return IN_CY;
        case fnv1a_32_str("lineIdx"):   return IN_LINE;
        case fnv1a_32_str("seed"):      return IN_SEED;
        case fnv1a_32_str("w"):         return IN_W;
        case fnv1a_32_str("h"):         return IN_H;
        case fnv1a_32_str("x"):         return IN_X;
        case fnv1a_32_str("y"):         return IN_Y;
        case fnv1a_32_str("mediaT"):    return IN_MEDIA_T;
        case fnv1a_32_str("env"):       return IN_ENV;
        case fnv1a_32_str("v0"):        return IN_V0;
        case fnv1a_32_str("v1"):        return IN_V1;
        default:                        return -1;
    }
}

[[nodiscard]] constexpr i32 out_of(u32 h) noexcept {
    switch (h) {
        case fnv1a_32_str("dx"):        return OUT_DX;
        case fnv1a_32_str("dy"):        return OUT_DY;
        case fnv1a_32_str("sx"):        return OUT_SX;
        case fnv1a_32_str("sy"):        return OUT_SY;
        case fnv1a_32_str("rot"):       return OUT_ROT;
        case fnv1a_32_str("alpha"):     case fnv1a_32_str("opacity"):   return OUT_ALPHA;
        case fnv1a_32_str("r"):         return OUT_R;
        case fnv1a_32_str("g"):         return OUT_G;
        case fnv1a_32_str("b"):         return OUT_B;
        case fnv1a_32_str("mediaT"):    return OUT_MEDIA_T;
        case fnv1a_32_str("trimStart"): return OUT_TRIM_S;
        case fnv1a_32_str("trimEnd"):   return OUT_TRIM_E;
        case fnv1a_32_str("flow"):      case fnv1a_32_str("flowWeight"): return OUT_FLOW;
        default:                        return -1;
    }
}

[[nodiscard]] constexpr i32 unary_of(u32 h) noexcept {
    switch (h) {
        case fnv1a_32_str("abs"):            return OP_ABS;
        case fnv1a_32_str("sign"):           return OP_SIGN;
        case fnv1a_32_str("floor"):          return OP_FLOOR;
        case fnv1a_32_str("ceil"):           return OP_CEIL;
        case fnv1a_32_str("trunc"):          return OP_TRUNC;
        case fnv1a_32_str("fract"):          return OP_FRACT;
        case fnv1a_32_str("sqrt"):           return OP_SQRT;
        case fnv1a_32_str("exp"):            return OP_EXP;
        case fnv1a_32_str("log2"):           return OP_LOG2;
        case fnv1a_32_str("sin"):            return OP_SIN;
        case fnv1a_32_str("cos"):            return OP_COS;
        case fnv1a_32_str("saturate"):       return OP_SAT;
        case fnv1a_32_str("hash11"):         return OP_HASH11;
        case fnv1a_32_str("easeOutQuad"):    return OP_EASE_OUT_QUAD;
        case fnv1a_32_str("easeInQuad"):     return OP_EASE_IN_QUAD;
        case fnv1a_32_str("easeOutCubic"):   return OP_EASE_OUT_CUBIC;
        case fnv1a_32_str("easeInOutCubic"): return OP_EASE_INOUT_CUBIC;
        case fnv1a_32_str("easeOutExpo"):    return OP_EASE_OUT_EXPO;
        case fnv1a_32_str("easeOutBack"):    return OP_EASE_OUT_BACK;
        case fnv1a_32_str("bounce"):         return OP_BOUNCE;
        default:                             return -1;
    }
}

[[nodiscard]] constexpr i32 bin_of(u32 h) noexcept {
    switch (h) {
        case fnv1a_32_str("min"):   return OP_MIN;
        case fnv1a_32_str("max"):   return OP_MAX;
        case fnv1a_32_str("mod"):   return OP_MOD;
        case fnv1a_32_str("pow"):   return OP_POW;
        case fnv1a_32_str("step"):  return OP_STEP;
        case fnv1a_32_str("atan2"): return OP_ATAN2;
        default:                    return -1;
    }
}

inline i32 p_index(const char* src, const Tok& t) noexcept {
    if (t.k != TK_ID || t.len < 2u || t.len > 3u || src[t.off] != 'p' || !is_dig(src[t.off + 1u])) return -1;
    i32 v = src[t.off + 1u] - '0';
    if (t.len == 3u) {
        if (!is_dig(src[t.off + 2u])) return -1;
        v = v * 10 + (src[t.off + 2u] - '0');
    }
    return (v >= 0 && v < static_cast<i32>(MAX_PARAMS)) ? v : -1;
}

inline float parse_f32(const char* s, u32 len) noexcept {
    double v = 0.0;
    u32 i = 0u;
    while (i < len && is_dig(s[i])) v = v * 10.0 + (s[i++] - '0');
    if (i < len && s[i] == '.') {
        ++i;
        for (double sc = 0.1; i < len && is_dig(s[i]); sc *= 0.1) v += (s[i++] - '0') * sc;
    }
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        const bool neg = (i < len && s[i] == '-');
        if (i < len && (s[i] == '+' || s[i] == '-')) ++i;
        int e = 0;
        while (i < len && is_dig(s[i])) e = e * 10 + (s[i++] - '0');
        double p10 = 1.0;
        for (int k = 0; k < e && k < 38; ++k) p10 *= 10.0;
        v = neg ? (v / p10) : (v * p10);
    }
    return static_cast<float>(v);
}

u32 tokenize(const char* src, u32 len, Tok* out, u32 cap, bool& outOverflow) noexcept {
    outOverflow = false;
    u32 n = 0u, i = 0u;
    while (i < len && n + 1u < cap) {
        const char c = src[i];
        if (is_ws(c)) { ++i; continue; }
        if (c == '/' && i + 1u < len && src[i + 1u] == '/') { i += 2u; while (i < len && src[i] != '\n') ++i; continue; }
        if (c == '/' && i + 1u < len && src[i + 1u] == '*') {
            i += 2u;
            while (i + 1u < len && !(src[i] == '*' && src[i + 1u] == '/')) ++i;
            if (i + 1u < len) i += 2u;
            continue;
        }
        const u32 st = i;
        if (is_id0(c)) {
            while (i < len && is_id(src[i])) ++i;
            out[n++] = Tok{ TK_ID, 0u, static_cast<u16>(i - st), st, 0.0f };
            continue;
        }
        if (is_dig(c) || (c == '.' && i + 1u < len && is_dig(src[i + 1u]))) {
            bool fp = false;
            while (i < len && is_dig(src[i])) ++i;
            if (i < len && src[i] == '.') { fp = true; ++i; while (i < len && is_dig(src[i])) ++i; }
            if (i < len && (src[i] == 'e' || src[i] == 'E')) {
                fp = true; ++i;
                if (i < len && (src[i] == '+' || src[i] == '-')) ++i;
                while (i < len && is_dig(src[i])) ++i;
            }
            const u32 nl = i - st;
            if (i < len && (src[i] == 'f' || src[i] == 'F')) ++i;
            out[n++] = Tok{ TK_NUM, static_cast<u8>(!fp), static_cast<u16>(nl), st, parse_f32(src + st, nl) };
            continue;
        }
        const char c2 = (i + 1u < len) ? src[i + 1u] : '\0';
        u8 tk = TK_EOF;
        u32 adv = 1u;
        if (c2 == '=') {
            if (c == '=')      { tk = TK_EQ;    adv = 2u; }
            else if (c == '!') { tk = TK_NE;    adv = 2u; }
            else if (c == '<') { tk = TK_LE;    adv = 2u; }
            else if (c == '>') { tk = TK_GE;    adv = 2u; }
            else if (c == '+') { tk = TK_ADDEQ; adv = 2u; }
            else if (c == '-') { tk = TK_SUBEQ; adv = 2u; }
            else if (c == '*') { tk = TK_MULEQ; adv = 2u; }
            else if (c == '/') { tk = TK_DIVEQ; adv = 2u; }
        } else if (c == '&' && c2 == '&') { tk = TK_AND; adv = 2u; }
        else if (c == '|' && c2 == '|')   { tk = TK_OR;  adv = 2u; }
        if (tk == TK_EOF) {
            switch (c) {
                case '(': tk = TK_LP; break;    case ')': tk = TK_RP; break;
                case '[': tk = TK_LB; break;    case ']': tk = TK_RB; break;
                case '{': tk = TK_LC; break;    case '}': tk = TK_RC; break;
                case ',': tk = TK_COMMA; break; case ';': tk = TK_SEMI; break;
                case '.': tk = TK_DOT; break;   case '?': tk = TK_QUEST; break;
                case ':': tk = TK_COLON; break; case '+': tk = TK_ADD; break;
                case '-': tk = TK_SUB; break;   case '*': tk = TK_MUL; break;
                case '/': tk = TK_DIV; break;   case '%': tk = TK_MOD; break;
                case '=': tk = TK_SET; break;   case '<': tk = TK_LT; break;
                case '>': tk = TK_GT; break;    case '!': tk = TK_NOT; break;
                default: ++i; continue;
            }
        }
        out[n++] = Tok{ tk, 0u, static_cast<u16>(adv), st, 0.0f };
        i += adv;
    }
    while (i < len && is_ws(src[i])) ++i;
    if (i < len && n + 1u >= cap) outOverflow = true;
    out[n] = Tok{ TK_EOF, 0u, 0u, len, 0.0f };
    return n;
}

// ============================================================================
// COMPILE-TIME BOUNDED FOR-LOOP PARSER (THEOREM 5: 1..MAX_LOOP_ITERS = 16)
// Shared by Static Scanner, GPU GLSL Transpiler, and CPU SSA Unroller!
// Accepts: for ( [let|int|float] i = A; i < B; i += S )  (also <=, >, >=, -=, i = i +/- S)
// ============================================================================
struct ForSpec {
    u32   varOff   = 0u;
    u16   varLen   = 0u;
    u8    cmpOp    = TK_LT; // TK_LT, TK_LE, TK_GT, TK_GE
    u8    iters    = 0u;
    u32   varHash  = 0u;
    u32   afterRp  = 0u;
    float startVal = 0.0f;
    float endVal   = 0.0f;
    float stepVal  = 0.0f;
};

inline bool parse_signed_const(const Tok* t, u32 n, u32& p, float& outVal) noexcept {
    float sign = 1.0f;
    if (p < n && t[p].k == TK_SUB) { sign = -1.0f; ++p; }
    else if (p < n && t[p].k == TK_ADD) { ++p; }
    if (p >= n || t[p].k != TK_NUM) return false;
    outVal = sign * t[p].v;
    ++p;
    return true;
}

inline bool parse_const_for_header(
    const char* src, const Tok* t, u32 n, u32 forIdx, ForSpec& out
) noexcept {
    u32 p = forIdx + 1u;
    if (p >= n || t[p].k != TK_LP) return false;
    ++p;
    if (p < n && t[p].k == TK_ID &&
        (eq(src, t[p], "let") || eq(src, t[p], "int") || eq(src, t[p], "float"))) {
        ++p;
    }
    if (p >= n || t[p].k != TK_ID) return false;
    const Tok varTk = t[p++];
    if (p >= n || t[p].k != TK_SET) return false;
    ++p;
    float startV = 0.0f;
    if (!parse_signed_const(t, n, p, startV)) return false;
    if (p >= n || t[p].k != TK_SEMI) return false;
    ++p;

    if (p >= n || t[p].k != TK_ID || t[p].len != varTk.len ||
        std::memcmp(src + t[p].off, src + varTk.off, varTk.len) != 0) return false;
    ++p;
    if (p >= n || !(t[p].k == TK_LT || t[p].k == TK_LE || t[p].k == TK_GT || t[p].k == TK_GE)) return false;
    const u8 cmpOp = t[p++].k;
    float endV = 0.0f;
    if (!parse_signed_const(t, n, p, endV)) return false;
    if (p >= n || t[p].k != TK_SEMI) return false;
    ++p;

    if (p >= n || t[p].k != TK_ID || t[p].len != varTk.len ||
        std::memcmp(src + t[p].off, src + varTk.off, varTk.len) != 0) return false;
    ++p;
    float stepV = 0.0f;
    if (p < n && (t[p].k == TK_ADDEQ || t[p].k == TK_SUBEQ)) {
        const bool isSub = (t[p].k == TK_SUBEQ);
        ++p;
        if (!parse_signed_const(t, n, p, stepV)) return false;
        if (isSub) stepV = -stepV;
    } else if (p < n && t[p].k == TK_SET) {
        ++p;
        if (p >= n || t[p].k != TK_ID || t[p].len != varTk.len ||
            std::memcmp(src + t[p].off, src + varTk.off, varTk.len) != 0) return false;
        ++p;
        if (p >= n || !(t[p].k == TK_ADD || t[p].k == TK_SUB)) return false;
        const bool isSub = (t[p].k == TK_SUB);
        ++p;
        if (!parse_signed_const(t, n, p, stepV)) return false;
        if (isSub) stepV = -stepV;
    } else {
        return false;
    }
    if (p >= n || t[p].k != TK_RP) return false;
    ++p;

    u32 iters = 0u;
    if (cmpOp == TK_LT || cmpOp == TK_LE) {
        if (stepV <= 1e-6f) return false;
        const float span = endV - startV;
        if (cmpOp == TK_LT) {
            if (span <= 1e-6f) return false;
            const double raw = std::floor(static_cast<double>(span - 1e-6f) / static_cast<double>(stepV)) + 1.0;
            if (raw < 1.0 || raw > static_cast<double>(MAX_LOOP_ITERS)) return false;
            iters = static_cast<u32>(raw);
        } else {
            if (span < -1e-6f) return false;
            const double raw = std::floor(static_cast<double>(span + 1e-6f) / static_cast<double>(stepV)) + 1.0;
            if (raw < 1.0 || raw > static_cast<double>(MAX_LOOP_ITERS)) return false;
            iters = static_cast<u32>(raw);
        }
    } else {
        if (stepV >= -1e-6f) return false;
        const float posStep = -stepV;
        const float span = startV - endV;
        if (cmpOp == TK_GT) {
            if (span <= 1e-6f) return false;
            const double raw = std::floor(static_cast<double>(span - 1e-6f) / static_cast<double>(posStep)) + 1.0;
            if (raw < 1.0 || raw > static_cast<double>(MAX_LOOP_ITERS)) return false;
            iters = static_cast<u32>(raw);
        } else {
            if (span < -1e-6f) return false;
            const double raw = std::floor(static_cast<double>(span + 1e-6f) / static_cast<double>(posStep)) + 1.0;
            if (raw < 1.0 || raw > static_cast<double>(MAX_LOOP_ITERS)) return false;
            iters = static_cast<u32>(raw);
        }
    }

    out.varOff   = varTk.off;
    out.varLen   = varTk.len;
    out.varHash  = tok_hash(src, varTk);
    out.cmpOp    = cmpOp;
    out.iters    = static_cast<u8>(iters);
    out.afterRp  = p;
    out.startVal = startV;
    out.endVal   = endV;
    out.stepVal  = stepV;
    return true;
}

// ============================================================================
// STATIC ALGEBRAIC SCANNER (Hook, Blend, padPx, paramMask, AUX_*, Loop Bounds)
// ============================================================================
struct Scan {
    bool readsUnit = false, readsTime = false, readsAudio = false;
    bool readsUv = false, writesUv = false, writesVtx = false, writesCol = false;
    bool readsBg = false, bgOffset = false, callsTex = false, callsSdf = false;
    bool writesCpu = false;
    bool usesFft = false, usesNoise = false, usesMip = false, usesPrev = false;
    bool loopBoundErr = false;
    u32  loopBoundOff = 0u;
    u8   pureBlend = 0u, paramCount = 0u;
    u16  padPx = 0u;
    u32  paramMask = 0u;
};

Scan scan_toks(const char* src, const Tok* t, u32 n) noexcept {
    Scan s{};
    u32 loopVarHashes[8]{};
    u32 loopVarCnt = 0u;
    auto is_loop_var = [&](u32 h) noexcept -> bool {
        for (u32 k = 0u; k < loopVarCnt; ++k) if (loopVarHashes[k] == h) return true;
        return false;
    };
    auto rec_p = [&](i32 idx) noexcept {
        if (idx >= 0 && idx < static_cast<i32>(MAX_PARAMS)) {
            s.paramMask |= (1u << static_cast<u32>(idx));
            if (static_cast<u8>(idx + 1) > s.paramCount) s.paramCount = static_cast<u8>(idx + 1);
        }
    };
    for (u32 i = 0u; i < n; ++i) {
        if (t[i].k != TK_ID) continue;
        if (eq(src, t[i], "for") && i + 1u < n && t[i + 1u].k == TK_LP) {
            ForSpec fs{};
            if (!parse_const_for_header(src, t, n, i, fs)) {
                s.loopBoundErr = true;
                s.loopBoundOff = t[i].off;
            } else {
                if (loopVarCnt < 8u && !is_loop_var(fs.varHash)) loopVarHashes[loopVarCnt++] = fs.varHash;
                i = (fs.afterRp > 0u) ? (fs.afterRp - 1u) : i;
            }
            continue;
        }
        if (eq(src, t[i], "arr") && i + 1u < n && t[i + 1u].k == TK_LB) {
            s.writesCpu = true;
            continue;
        }
        if (eq(src, t[i], "p") && i + 3u < n && t[i + 1u].k == TK_LB && t[i + 2u].k == TK_NUM && t[i + 3u].k == TK_RB) {
            rec_p(static_cast<i32>(t[i + 2u].v + 0.5f));
            continue;
        }
        const i32 pi = p_index(src, t[i]);
        if (pi >= 0) { rec_p(pi); continue; }

        u32 nx = i + 1u;
        if (nx + 1u < n && t[nx].k == TK_DOT && t[nx + 1u].k == TK_ID) nx += 2u;
        const bool lhs = (nx < n && is_assign(t[nx].k));

        const u32 th = tok_hash(src, t[i]);
        if (!is_loop_var(th)) {
            const i32 ic = in_of(th);
            if (ic >= 0) {
                if (ic <= IN_NOW || ic == IN_DT) s.readsTime = true;
                if (ic == IN_BASS) s.readsAudio = true;
                if (ic >= IN_IDX && ic <= IN_SEED) s.readsUnit = true;
            }
        }
        switch (th) {
            case fnv1a_32_str("uv"):       s.readsUv = true; if (lhs) s.writesUv = true; break;
            case fnv1a_32_str("vtx"):      if (lhs) s.writesVtx = true; break;
            case fnv1a_32_str("col"):      if (lhs) s.writesCol = true; break;
            case fnv1a_32_str("tex"):      s.callsTex = true; break;
            case fnv1a_32_str("sdf"):      s.callsSdf = true; break;
            case fnv1a_32_str("fft"):      s.usesFft = true; s.readsAudio = true; break;
            case fnv1a_32_str("noise"):    s.usesNoise = true; break;
            case fnv1a_32_str("mip"):      s.usesMip = true; s.callsTex = true; break;
            case fnv1a_32_str("prev"):     s.usesPrev = true; s.readsTime = true; break;
            case fnv1a_32_str("backdrop"):
                s.readsBg = true;
                if (i + 3u < n && t[i + 1u].k == TK_LP) {
                    if (!(t[i + 2u].k == TK_ID && (eq(src, t[i + 2u], "screenUV") || eq(src, t[i + 2u], "uv")) && t[i + 3u].k == TK_RP)) {
                        s.bgOffset = true;
                    }
                }
                break;
            default:
                if (lhs && !is_loop_var(th) && (out_of(th) >= 0 || th == fnv1a_32_str("scale") || th == fnv1a_32_str("color"))) {
                    s.writesCpu = true;
                }
                break;
        }
    }

    // Algebraic 0-FBO hardware blend recognition
    if (!s.writesUv && !s.writesVtx && !s.callsTex && !s.callsSdf && !s.bgOffset && !s.usesPrev && !s.usesMip) {
        if (n <= 4u && n > 0u) {
            const u32 li = (t[n - 1u].k == TK_SEMI && n >= 2u) ? (n - 2u) : (n - 1u);
            if (t[li].k == TK_ID) {
                s.pureBlend = blend_from_hash(fnv1a_32_norm_n(src + t[li].off, t[li].len));
            }
        }
        if (s.pureBlend == 0u && s.readsBg && s.writesCol) {
            bool oneMinusBg = false, nonLin = false;
            for (u32 i = 0u; i < n; ++i) {
                if (t[i].k == TK_ID && i + 1u < n && t[i + 1u].k == TK_LP && !eq(src, t[i], "backdrop")) {
                    nonLin = true; break;
                }
                if (t[i].k == TK_NUM && abs_val(t[i].v - 1.0f) < 1e-4f &&
                    i + 2u < n && t[i + 1u].k == TK_SUB && t[i + 2u].k == TK_ID && eq(src, t[i + 2u], "backdrop")) {
                    oneMinusBg = true;
                }
            }
            if (!nonLin && oneMinusBg) s.pureBlend = static_cast<u8>(Blend::Invert);
        }
    }

    if (s.writesUv || s.writesVtx) {
        float amp = 0.0f;
        for (u32 i = 0u; i < n; ++i) {
            if (t[i].k == TK_NUM) {
                const float v = abs_val(t[i].v);
                if (v > 0.0005f && v <= 0.25f && v > amp) amp = v;
            }
        }
        s.padPx = (amp > 0.0f) ? static_cast<u16>(clamp<u32>(static_cast<u32>(amp * 1920.0f + 2.0f), 4u, 96u)) : 16u;
    }
    return s;
}

// ============================================================================
// GPU BACKEND: GLSL ES 3.00 TRANSPILER -> EffectRegistry::register_glsl()
// ============================================================================
struct Writer {
    char* d; u32 cap, len;
    inline void ch(char c) noexcept { if (len + 1u < cap) { d[len++] = c; d[len] = '\0'; } }
    inline void str(const char* s) noexcept { while (s && *s && len + 1u < cap) d[len++] = *s++; if (len < cap) d[len] = '\0'; }
    inline void strn(const char* s, u32 n) noexcept { for (u32 i = 0u; i < n && len + 1u < cap; ++i) d[len++] = s[i]; if (len < cap) d[len] = '\0'; }
    inline void dec(u32 v) noexcept {
        char b[16]; u32 n = 0u;
        do { b[n++] = static_cast<char>('0' + (v % 10u)); v /= 10u; } while (v > 0u && n < 15u);
        while (n > 0u) ch(b[--n]);
    }
    inline void flt(float v) noexcept {
        char b[32];
        const int m = std::snprintf(b, sizeof(b), "%.6g", static_cast<double>(v));
        if (m <= 0) return;
        bool hasDotOrExp = false;
        for (int k = 0; k < m; ++k) {
            if (b[k] == '.' || b[k] == 'e' || b[k] == 'E') { hasDotOrExp = true; break; }
        }
        strn(b, static_cast<u32>(m));
        if (!hasDotOrExp) str(".0");
    }
};

struct GlslLocalType { u32 hash; u8 comps; };

inline u8 swizzle_comps(const Tok* t, u32 dotIdx, u32 b) noexcept {
    if (dotIdx + 1u < b && t[dotIdx].k == TK_DOT && t[dotIdx + 1u].k == TK_ID) {
        const u16 sl = t[dotIdx + 1u].len;
        if (sl >= 1u && sl <= 4u) return static_cast<u8>(sl);
    }
    return 0u;
}

inline const char* glsl_type_name(u8 comps) noexcept {
    return (comps == 4u) ? "vec4" : (comps == 3u ? "vec3" : (comps == 2u ? "vec2" : "float"));
}

u8 infer_glsl_comps(
    const char* src, const Tok* t, u32 a, u32 b,
    const GlslLocalType* ltypes, u32 lcnt
) noexcept {
    if (a < b && t[a].k == TK_ID &&
        (eq(src, t[a], "length") || eq(src, t[a], "distance") || eq(src, t[a], "dot") ||
         eq(src, t[a], "fft") || eq(src, t[a], "noise"))) {
        return 1u;
    }
    u8 best = 1u;
    for (u32 i = a; i < b; ++i) {
        if (t[i].k != TK_ID) continue;
        u8 cur = 0u;
        u32 nextIdx = i + 1u;
        if (eq(src, t[i], "vec4") || eq(src, t[i], "tex") || eq(src, t[i], "mip") ||
            eq(src, t[i], "prev") || eq(src, t[i], "backdrop")) {
            cur = 4u;
        } else if (eq(src, t[i], "vec3")) {
            cur = 3u;
        } else if (eq(src, t[i], "vec2")) {
            cur = 2u;
        } else if (eq(src, t[i], "col")) {
            cur = 4u;
        } else if (eq(src, t[i], "uv") || eq(src, t[i], "screenUV") || eq(src, t[i], "res") || eq(src, t[i], "vtx")) {
            cur = 2u;
        } else if (ltypes) {
            const u32 th = tok_hash(src, t[i]);
            for (u32 k = 0u; k < lcnt; ++k) {
                if (ltypes[k].hash == th) { cur = ltypes[k].comps; break; }
            }
        }
        if (cur == 0u) continue;
        // Skip call argument list (...) so swizzle after call is inspected and inner vec args don't pollute scalar calls!
        if (nextIdx < b && t[nextIdx].k == TK_LP) {
            for (i32 dep = 1; ++nextIdx < b && dep > 0; ) {
                if (t[nextIdx].k == TK_LP) ++dep;
                else if (t[nextIdx].k == TK_RP) --dep;
            }
            const u8 sw = swizzle_comps(t, nextIdx, b);
            if (sw > 0u) { cur = sw; i = nextIdx + 1u; }
            else         { i = nextIdx - 1u; }
        } else {
            const u8 sw = swizzle_comps(t, nextIdx, b);
            if (sw > 0u) { cur = sw; i = nextIdx + 1u; }
        }
        if (cur > best) best = cur;
    }
    return best;
}

u16 emit_gpu(u64 key, const char* src, const Tok* t, u32 n, const Scan& s, char* buf, u32 cap, u64& outAlg) noexcept {
    Writer w{ buf, cap, 0u };
    if (cap) buf[0] = '\0';
    const bool pureUv = (s.writesUv || s.writesVtx) && !s.writesCol && !s.callsTex && !s.readsBg && !s.usesPrev;
    const bool sample = s.callsTex || s.readsBg;

    w.str(pureUv ? "//@fx abi=UV" : (sample ? "//@fx abi=SAMPLE dom=D2" : "//@fx abi=COLOR"));
    if (s.readsTime || s.usesPrev) w.str(" dom=D5");
    if (s.usesNoise) w.str(" aux=NOISE");
    if (s.usesMip)   w.str(" aux=MIP");
    if (s.usesFft)   w.str(" aux=FFT");
    if (s.usesPrev)  w.str(" aux=PREV");
    w.ch('\n');
    if (s.callsTex) w.str("uniform sampler2D _SourceTex;\n");
    for (u32 k = 0u; k < MAX_PARAMS; ++k) {
        if (s.paramMask & (1u << k)) { w.str("uniform float p_"); w.dec(k); w.str(";\n"); }
    }
    w.str(pureUv ? "vec2 fx_main() {\n    vec2 uv = _fx_uv;\n    vec2 vtx = vec2(0.0);\n"
                 : (s.callsTex ? "void main() {\n    vec2 uv = _fx_uv;\n    vec4 col = texture(_SourceTex, uv);\n"
                               : "void main() {\n    vec2 uv = _fx_uv;\n    vec4 col = _fx_inCol;\n"));
    w.str("    float t = _cur_time, tMs = _cur_time * 1000.0, now = _cur_time, bass = u_tape[o].z;\n"
          "    vec2 res = u_res, screenUV = gl_FragCoord.xy / max(u_res, vec2(1.0));\n"
          "    float pi = 3.14159265, tau = 6.28318530;\n    ");

    GlslLocalType ltypes[32]{};
    u32 lcnt = 0u;

    for (u32 i = 0u; i < n; ++i) {
        const Tok& tk = t[i];
        if (tk.k == TK_ID && eq(src, tk, "for") && i + 1u < n && t[i + 1u].k == TK_LP) {
            ForSpec fs{};
            if (parse_const_for_header(src, t, n, i, fs)) {
                const char* cmpStr = (fs.cmpOp == TK_LT) ? " < " : (fs.cmpOp == TK_LE ? " <= " : (fs.cmpOp == TK_GT ? " > " : " >= "));
                w.str("for (float ");
                w.strn(src + fs.varOff, fs.varLen);
                w.str(" = ");
                w.flt(fs.startVal);
                w.str("; ");
                w.strn(src + fs.varOff, fs.varLen);
                w.str(cmpStr);
                w.flt(fs.endVal);
                w.str("; ");
                w.strn(src + fs.varOff, fs.varLen);
                w.str(" += ");
                w.flt(fs.stepVal);
                w.str(") ");
                i = fs.afterRp - 1u;
                continue;
            }
        }
        if (tk.k == TK_ID && eq(src, tk, "let") && i + 2u < n && t[i + 1u].k == TK_ID) {
            const u32 vh = tok_hash(src, t[i + 1u]);
            u32 eqp = i + 2u; while (eqp < n && t[eqp].k != TK_SET && t[eqp].k != TK_SEMI) ++eqp;
            u32 sm = eqp;     while (sm < n && t[sm].k != TK_SEMI) ++sm;
            const u8 comps = infer_glsl_comps(src, t, eqp + 1u, sm, ltypes, lcnt);
            if (lcnt < 32u) ltypes[lcnt++] = GlslLocalType{ vh, comps };
            w.str(glsl_type_name(comps)); w.ch(' '); continue;
        }
        if (tk.k == TK_ID && eq(src, tk, "p") && i + 3u < n && t[i + 1u].k == TK_LB && t[i + 2u].k == TK_NUM && t[i + 3u].k == TK_RB) {
            w.str("p_"); w.dec(static_cast<u32>(clamp<i32>(static_cast<i32>(t[i + 2u].v + 0.5f), 0, 15)));
            i += 3u; continue;
        }
        const i32 pi = p_index(src, tk);
        if (pi >= 0) { w.str("p_"); w.dec(static_cast<u32>(pi)); continue; }
        if (tk.k == TK_ID) {
            if (eq(src, tk, "tex") && i + 1u < n && t[i + 1u].k == TK_LP)      { w.str("texture(_SourceTex, "); ++i; continue; }
            if (eq(src, tk, "mip") && i + 1u < n && t[i + 1u].k == TK_LP)      { w.str("textureLod(_SourceTex, "); ++i; continue; }
            if (eq(src, tk, "prev") && i + 1u < n && t[i + 1u].k == TK_LP)     { w.str("texture(u_prevTex, "); ++i; continue; }
            if (eq(src, tk, "backdrop") && i + 1u < n && t[i + 1u].k == TK_LP) { w.str("texture(u_backdropTex, "); ++i; continue; }
            if (eq(src, tk, "fft") && i + 1u < n && t[i + 1u].k == TK_LP)      { w.str("fx_fft("); ++i; continue; }
            if (eq(src, tk, "noise") && i + 1u < n && t[i + 1u].k == TK_LP)    { w.str("fx_tex_noise("); ++i; continue; }
            if (eq(src, tk, "hash11")) { w.str("fx_hash1"); continue; }
            if (eq(src, tk, "lerp"))   { w.str("mix"); continue; }
            if (eq(src, tk, "alpha") && (i == 0u || t[i - 1u].k != TK_DOT)) { w.str("col.a"); continue; }
            if (eq(src, tk, "saturate") && i + 1u < n && t[i + 1u].k == TK_LP) {
                w.str("fx_sat"); continue;
            }
            w.strn(src + tk.off, tk.len);
            if (i + 1u < n && (t[i + 1u].k == TK_ID || t[i + 1u].k == TK_NUM)) w.ch(' ');
            continue;
        }
        if (tk.k == TK_NUM)  { w.strn(src + tk.off, tk.len); if (tk.isInt) w.str(".0"); continue; }
        if (tk.k == TK_SEMI) { w.str(";\n    "); continue; }
        w.strn(src + tk.off, tk.len);
        if (tk.k == TK_COMMA) w.ch(' ');
    }
    if (n > 0u && t[n - 1u].k != TK_SEMI && t[n - 1u].k != TK_RC) w.str(";\n    ");
    w.str(pureUv ? "SV_TargetUV = uv;\n}\n" : "SV_Target0 = col;\n}\n");

    char name[32];
    const int nLen = std::snprintf(name, sizeof(name), "_vm_%08x%08x",
                  static_cast<u32>(key >> 32), static_cast<u32>(key & 0xFFFFFFFFULL));
    const u32 nameLen = (nLen > 0) ? min<u32>(static_cast<u32>(nLen), static_cast<u32>(sizeof(name) - 1u)) : 0u;
    auto& reg = effect_registry::EffectRegistry::instance();
    const u16 sid = reg.register_glsl(StringSpan{name, nameLen}, 0u, w.d, w.len, nullptr, 0u);
    if (sid != 0u) if (const auto* sc = reg.get_schema(sid)) outAlg = sc->algebraWord;
    return sid;
}

// ============================================================================
// CPU BACKEND: RECURSIVE-DESCENT COMPILER -> VIRTUAL SSA -> LINEAR-SCAN 32-REG
// ============================================================================
constexpr u32 MAX_VREGS    = 512u;
constexpr u32 MAX_IR_INSTS = 768u;
constexpr u32 MAX_LOCALS   = 64u;
constexpr u32 MAX_CSE      = 128u;
constexpr u16 INVALID_VREG = 0xFFFFu;

struct Local  { u32 hash; u16 reg; };
struct IrInst { u8 op, im; u16 d, a, b, c; };

[[nodiscard]] constexpr u8 op_arity(u8 op) noexcept {
    if (op <= OP_LOAD_P || op == OP_LOAD_BIT || op == OP_LOAD_SCRATCH) return 0u;
    if (op == OP_STORE_OUT || op == OP_STORE_ARR || op == OP_MOV || op == OP_NEG || op == OP_NOT ||
        (op >= OP_ABS && op <= OP_BOUNCE) || op == OP_LOG2 || op == OP_TRUNC ||
        op == OP_MOD_K || op == OP_SPRING_U || op == OP_SPRING_C || op == OP_FFT) return 1u;
    if ((op >= OP_ADD && op <= OP_MOD) || (op >= OP_LT && op <= OP_OR) ||
        (op >= OP_MIN && op <= OP_ATAN2) || op == OP_NOISE2) return 2u;
    return 3u; // OP_CLAMP, OP_MIX, OP_SMOOTHSTEP, OP_SELECT, OP_SPRING, OP_MAD
}

inline bool is_var_in(u8 ch) noexcept {
    return (ch >= IN_IDX && ch <= IN_SEED) || ch == IN_DT;
}

struct Compiler {
    const char* src = nullptr;
    const Tok*  t   = nullptr;
    u32    n = 0u, pos = 0u, instCap = 0u, instLen = 0u, hoistLen = 0u, bodyLen = 0u, constCap = 0u, constLen = 0u;
    u32*   insts  = nullptr;
    float* consts = nullptr;
    IrInst hoistIr[MAX_IR_INSTS]{};
    IrInst bodyIr[MAX_IR_INSTS]{};
    u64    cseKey[MAX_CSE]{};
    u16    cseReg[MAX_CSE]{};
    u32    cseCnt = 0u;
    Local  locs[MAX_LOCALS]{};
    u32    locCnt = 0u, outMask = 0u, inMask = 0u, paramMask = 0u, loopProd = 1u;
    u64    knownBits[8]{};
    u64    varBits[8]{};
    float  knownVal[MAX_VREGS]{};
    u16    outReg[OUT_NB];
    u16    constReg[64];
    u16    inReg[IN_NB];
    u16    pReg[256];
    u16    sReg[256];
    u16    bReg[64];
    u8     physOutReg[10];
    u16    nextVreg = 0u, lastFreshMul = INVALID_VREG;
    u8     paramCnt = 0u, maxReg = 0u;
    u16    errCode = ERR_NONE;
    u32    errOff  = 0u;
    bool   err = false, periodic = false, hasSettle = false, scalarSeq = false;
    float  settleMs = 0.0f;

    inline const Tok& peek(u32 o = 0u) const noexcept { return (pos + o < n) ? t[pos + o] : t[n]; }
    inline bool eof() const noexcept { return pos >= n || t[pos].k == TK_EOF; }
    inline bool eat(u8 k) noexcept { if (peek().k == k) { ++pos; return true; } return false; }

    inline void fail(u16 code, u32 off) noexcept {
        if (!err) { err = true; errCode = code; errOff = off; }
    }
    [[nodiscard]] inline bool is_known(u16 v) const noexcept {
        return v < MAX_VREGS && ((knownBits[v >> 6] >> (v & 63u)) & 1ULL) != 0ULL;
    }
    inline void set_known(u16 v, float val) noexcept {
        if (v < MAX_VREGS) { knownBits[v >> 6] |= (1ULL << (v & 63u)); knownVal[v] = val; }
    }
    [[nodiscard]] inline bool is_var(u16 v) const noexcept {
        return v < MAX_VREGS && ((varBits[v >> 6] >> (v & 63u)) & 1ULL) != 0ULL;
    }
    inline void set_var(u16 v) noexcept {
        if (v < MAX_VREGS) varBits[v >> 6] |= (1ULL << (v & 63u));
    }

    inline u16 reg() noexcept {
        if (nextVreg >= MAX_VREGS) { fail(ERR_REG_OVERFLOW, peek().off); return MAX_VREGS - 1u; }
        const u16 r = nextVreg++;
        knownBits[r >> 6] &= ~(1ULL << (r & 63u));
        varBits[r >> 6]   &= ~(1ULL << (r & 63u));
        return r;
    }
    inline void emit_raw(u8 op, u16 d, u16 a, u16 b, u16 c, u8 im, bool isVar) noexcept {
        const IrInst ins{ op, im, d, a, b, c };
        if (isVar || scalarSeq) {
            lastFreshMul = (op == OP_MUL) ? d : INVALID_VREG;
            if (op != OP_STORE_OUT && op != OP_STORE_ARR) set_var(d);
            if (bodyLen >= MAX_IR_INSTS) { fail(ERR_INST_OVERFLOW, peek().off); return; }
            bodyIr[bodyLen++] = ins;
        } else {
            if (hoistLen >= MAX_IR_INSTS) { fail(ERR_INST_OVERFLOW, peek().off); return; }
            hoistIr[hoistLen++] = ins;
        }
    }
    inline void emit(u8 op, u16 d, u16 a = 0u, u16 b = 0u, u16 c = 0u, u8 im = 0u) noexcept {
        bool v = false;
        if (op == OP_STORE_OUT || op == OP_STORE_ARR) {
            v = true;
        } else if (op == OP_CONST || op == OP_LOAD_P || op == OP_LOAD_BIT || op == OP_LOAD_SCRATCH) {
            v = false;
        } else if (op == OP_LOAD_IN) {
            v = is_var_in(im);
        } else {
            const u8 ar = op_arity(op);
            v = (ar >= 1u && is_var(a)) || (ar >= 2u && is_var(b)) || (ar >= 3u && is_var(c));
        }
        emit_raw(op, d, a, b, c, im, v);
    }
    inline i32 alloc_consts(const float* vals, u32 cnt) noexcept {
        if (constLen + cnt > constCap || constLen + cnt > 64u) return -1;
        const u32 base = constLen;
        for (u32 i = 0u; i < cnt; ++i) consts[constLen++] = vals[i];
        return static_cast<i32>(base);
    }
    inline u16 imm(float v) noexcept {
        u32 ci = constLen;
        for (u32 i = 0u; i < constLen; ++i) {
            if (std::bit_cast<u32>(consts[i]) == std::bit_cast<u32>(v)) { ci = i; break; }
        }
        if (ci == constLen) {
            if (constLen >= constCap || constLen >= 64u) { fail(ERR_CONST_OVERFLOW, peek().off); return 0u; }
            consts[constLen++] = v;
        }
        if (!scalarSeq && constReg[ci] != INVALID_VREG) return constReg[ci];
        const u16 r = reg();
        emit_raw(OP_CONST, r, 0u, 0u, 0u, static_cast<u8>(ci), false);
        if (!scalarSeq) constReg[ci] = r;
        set_known(r, v);
        return r;
    }
    inline u16 load_in(u8 ch) noexcept {
        inMask |= (1u << ch);
        if (!scalarSeq && ch < IN_NB && inReg[ch] != INVALID_VREG) return inReg[ch];
        const u16 r = reg();
        emit_raw(OP_LOAD_IN, r, 0u, 0u, 0u, ch, is_var_in(ch));
        if (!scalarSeq && ch < IN_NB) inReg[ch] = r;
        return r;
    }
    inline u16 load_p(u32 idx) noexcept {
        idx = min<u32>(idx, 255u);
        if (idx < MAX_PARAMS) paramMask |= (1u << idx);
        if (idx + 1u > paramCnt) paramCnt = static_cast<u8>(min<u32>(idx + 1u, 255u));
        if (!scalarSeq && pReg[idx] != INVALID_VREG) return pReg[idx];
        const u16 r = reg();
        emit_raw(OP_LOAD_P, r, static_cast<u16>(idx >> 6), 0u, 0u, static_cast<u8>(idx & 63u), false);
        if (!scalarSeq) pReg[idx] = r;
        return r;
    }
    inline u16 load_b(u32 idx) noexcept {
        idx = min<u32>(idx, 63u);
        if (!scalarSeq && bReg[idx] != INVALID_VREG) return bReg[idx];
        const u16 r = reg();
        emit_raw(OP_LOAD_BIT, r, 0u, 0u, 0u, static_cast<u8>(idx), false);
        if (!scalarSeq) bReg[idx] = r;
        return r;
    }
    inline u16 load_s(u32 idx) noexcept {
        idx = min<u32>(idx, 255u);
        if (!scalarSeq && sReg[idx] != INVALID_VREG) return sReg[idx];
        const u16 r = reg();
        emit_raw(OP_LOAD_SCRATCH, r, static_cast<u16>(idx >> 6), 0u, 0u, static_cast<u8>(idx & 63u), false);
        if (!scalarSeq) sReg[idx] = r;
        return r;
    }
    inline u16 out_r(u8 ch) noexcept {
        if (outReg[ch] != INVALID_VREG) return outReg[ch];
        const float def = (ch == OUT_SX || ch == OUT_SY || ch == OUT_ALPHA ||
                           (ch >= OUT_R && ch <= OUT_A) || ch == OUT_TRIM_E || ch == OUT_FLOW) ? 1.0f : 0.0f;
        outReg[ch] = (ch == OUT_MEDIA_T) ? load_in(IN_MEDIA_T) : imm(def);
        return outReg[ch];
    }
    inline i32 find_loc(u32 h) const noexcept {
        for (u32 i = 0u; i < locCnt; ++i) if (locs[i].hash == h) return static_cast<i32>(i);
        return -1;
    }
    inline u16 bin(u8 op, u16 l, u16 r) noexcept {
        const bool lk = is_known(l);
        const bool rk = is_known(r);
        if (lk && rk) {
            const float a = knownVal[l], b = knownVal[r];
            switch (op) {
                case OP_ADD: return imm(a + b);
                case OP_SUB: return imm(a - b);
                case OP_MUL: return imm(a * b);
                case OP_DIV: return imm(abs_val(b) > 1e-6f ? (a / b) : 0.0f);
                case OP_MOD: return imm(abs_val(b) > 1e-6f ? (a - b * std::floor(a / b)) : 0.0f);
                case OP_MIN: return imm(min(a, b));
                case OP_MAX: return imm(max(a, b));
                case OP_LT:  return imm(a <  b ? 1.0f : 0.0f);
                case OP_LE:  return imm(a <= b ? 1.0f : 0.0f);
                case OP_GT:  return imm(a >  b ? 1.0f : 0.0f);
                case OP_GE:  return imm(a >= b ? 1.0f : 0.0f);
                case OP_EQ:  return imm(abs_val(a - b) <= 1e-5f ? 1.0f : 0.0f);
                case OP_NE:  return imm(abs_val(a - b) >  1e-5f ? 1.0f : 0.0f);
                default: break;
            }
        }
        // Compile-time algebraic strength reduction (zero runtime div/mod!)
        if (rk) {
            const float rv = knownVal[r];
            if (op == OP_ADD && rv == 0.0f) return l;
            if (op == OP_SUB && rv == 0.0f) return l;
            if (op == OP_MUL && rv == 1.0f) return l;
            if (op == OP_MUL && rv == 0.0f) return imm(0.0f);
            if (op == OP_DIV && rv == 1.0f) return l;
            if (op == OP_DIV && abs_val(rv) > 1e-6f) return bin(OP_MUL, l, imm(1.0f / rv));
            if (op == OP_MOD && abs_val(rv) > 1e-6f) {
                const float kv[2] = { rv, 1.0f / rv };
                const i32 ci = alloc_consts(kv, 2u);
                if (ci >= 0) {
                    const u16 d = reg();
                    emit_raw(OP_MOD_K, d, l, 0u, 0u, static_cast<u8>(ci), is_var(l));
                    return d;
                }
            }
        } else if (lk) {
            const float lv = knownVal[l];
            if (op == OP_ADD && lv == 0.0f) return r;
            if (op == OP_MUL && lv == 1.0f) return r;
            if (op == OP_MUL && lv == 0.0f) return imm(0.0f);
        }
        const u64 ck = (static_cast<u64>(op) << 32) | (static_cast<u64>(l) << 16) | static_cast<u64>(r);
        for (u32 i = 0u; i < cseCnt; ++i) {
            if (cseKey[i] == ck) { lastFreshMul = INVALID_VREG; return cseReg[i]; }
        }
        // In-place peephole: fuse freshly emitted anonymous OP_MUL + OP_ADD -> single OP_MAD
        if (op == OP_ADD && bodyLen > 0u && l != r && (lastFreshMul == l || lastFreshMul == r)) {
            IrInst& prev = bodyIr[bodyLen - 1u];
            const u16 pd = prev.d;
            if (prev.op == OP_MUL && pd == lastFreshMul) {
                bool aliased = false;
                for (u32 i = 0u; i < locCnt && !aliased; ++i) aliased = (locs[i].reg == pd);
                for (u32 c = 0u; c < OUT_NB && !aliased; ++c) aliased = (outReg[c] == pd);
                if (!aliased) {
                    const u16 other = (pd == l) ? r : l;
                    prev.op = OP_MAD;
                    prev.c  = other;
                    if (cseCnt > 0u && cseReg[cseCnt - 1u] == pd) --cseCnt;
                    lastFreshMul = INVALID_VREG;
                    return pd;
                }
            }
        }
        const u16 d = reg(); emit(op, d, l, r);
        if (cseCnt < MAX_CSE) { cseKey[cseCnt] = ck; cseReg[cseCnt++] = d; }
        return d;
    }

    u16 expr() noexcept {
        const u16 c = log_or();
        if (!eat(TK_QUEST)) return c;
        const u16 tv = expr();
        if (!eat(TK_COLON)) { fail(ERR_SYNTAX, peek().off); return c; }
        const u16 fv = expr();
        if (is_known(c)) return (knownVal[c] != 0.0f) ? tv : fv;
        const u16 d = reg(); emit(OP_SELECT, d, c, tv, fv); return d;
    }
    u16 log_or()  noexcept { u16 l = log_and(); while (eat(TK_OR))  l = bin(OP_OR,  l, log_and()); return l; }
    u16 log_and() noexcept { u16 l = eq_expr(); while (eat(TK_AND)) l = bin(OP_AND, l, eq_expr()); return l; }
    u16 eq_expr() noexcept {
        u16 l = rel();
        while (peek().k == TK_EQ || peek().k == TK_NE) {
            const u8 op = (peek().k == TK_EQ) ? OP_EQ : OP_NE; ++pos;
            l = bin(op, l, rel());
        }
        return l;
    }
    u16 rel() noexcept {
        u16 l = add();
        while (peek().k >= TK_LT && peek().k <= TK_GE) {
            const u8 op = static_cast<u8>(OP_LT + (peek().k - TK_LT)); ++pos;
            l = bin(op, l, add());
        }
        return l;
    }
    u16 add() noexcept {
        u16 l = mul();
        while (peek().k == TK_ADD || peek().k == TK_SUB) {
            const u8 op = (peek().k == TK_ADD) ? OP_ADD : OP_SUB; ++pos;
            l = bin(op, l, mul());
        }
        return l;
    }
    u16 mul() noexcept {
        u16 l = unary();
        while (peek().k == TK_MUL || peek().k == TK_DIV || peek().k == TK_MOD) {
            const u8 op = (peek().k == TK_MUL) ? OP_MUL : (peek().k == TK_DIV ? OP_DIV : OP_MOD); ++pos;
            l = bin(op, l, unary());
        }
        return l;
    }
    u16 unary() noexcept {
        if (eat(TK_SUB)) {
            if (peek().k == TK_NUM) { const float v = -peek().v; ++pos; return imm(v); }
            const u16 a = unary(), d = reg(); emit(OP_NEG, d, a); return d;
        }
        if (eat(TK_ADD)) return unary();
        if (eat(TK_NOT)) { const u16 a = unary(), d = reg(); emit(OP_NOT, d, a); return d; }
        return primary();
    }
    u16 call(const Tok& fn) noexcept {
        eat(TK_LP);
        u16 a[4]{}; u32 ac = 0u;
        if (!eat(TK_RP)) {
            while (!eof() && ac < 4u) { a[ac++] = expr(); if (!eat(TK_COMMA)) break; }
            if (!eat(TK_RP)) { fail(ERR_SYNTAX, peek().off); return 0u; }
        }
        const auto arg = [&](u32 k, float def = 0.0f) noexcept -> u16 { return (k < ac) ? a[k] : imm(def); };
        const u32 fh = tok_hash(src, fn);
        const i32 uo = unary_of(fh);
        if (uo >= 0) {
            if (uo == OP_SIN || uo == OP_COS) periodic = true;
            const u16 d = reg(); emit(static_cast<u8>(uo), d, arg(0u)); return d;
        }
        if (fh == fnv1a_32_str("sin_exact")) {
            periodic = true;
            const u16 d = reg(); emit(OP_SIN, d, arg(0u), 0u, 0u, 1u); return d;
        }
        if (fh == fnv1a_32_str("cos_exact")) {
            periodic = true;
            const u16 d = reg(); emit(OP_COS, d, arg(0u), 0u, 0u, 1u); return d;
        }
        if (fh == fnv1a_32_str("atan")) {
            const u16 d = reg();
            if (ac >= 2u) emit(OP_ATAN2, d, a[0], a[1]); else emit(OP_ATAN, d, arg(0u));
            return d;
        }
        const i32 bo = bin_of(fh);
        if (bo >= 0) return bin(static_cast<u8>(bo), arg(0u), arg(1u));
        if (fh == fnv1a_32_str("clamp")) { const u16 d = reg(); emit(OP_CLAMP, d, arg(0u), arg(1u, 0.0f), arg(2u, 1.0f)); return d; }
        if (fh == fnv1a_32_str("mix") || fh == fnv1a_32_str("lerp")) { const u16 d = reg(); emit(OP_MIX, d, arg(0u), arg(1u, 1.0f), arg(2u)); return d; }
        if (fh == fnv1a_32_str("select")) { const u16 d = reg(); emit(OP_SELECT, d, arg(0u), arg(1u), arg(2u)); return d; }
        if (fh == fnv1a_32_str("smoothstep")) {
            const u16 a0 = arg(0u), a1 = arg(1u, 1.0f), a2 = arg(2u);
            if (is_known(a1) && knownVal[a1] > 0.0f && knownVal[a1] < 60.0f) {
                settleMs = max(settleMs, knownVal[a1] * 1000.0f); hasSettle = true;
            }
            const u16 d = reg(); emit(OP_SMOOTHSTEP, d, a0, a1, a2); return d;
        }
        if (fh == fnv1a_32_str("spring")) {
            const u16 dtR = ac > 0u ? a[0] : load_in(IN_DT);
            const u16 kR  = arg(1u, 180.0f), dR = arg(2u, 14.0f);
            const bool kKnown = is_known(kR);
            const bool dKnown = is_known(dR);
            const float kv = kKnown ? knownVal[kR] : 180.0f;
            const float dv = dKnown ? knownVal[dR] : 14.0f;
            settleMs = max(settleMs, VM::spring_settle_ms(kv, dv));
            hasSettle = true;
            if (kKnown && dKnown) {
                const float w0 = sqrt_f32(max(0.01f, kv));
                const float ze = max(0.01f, dv) / (2.0f * w0);
                constexpr float kLog2E = 1.4426950408889634f;
                if (ze < 0.999f) {
                    const float sq = sqrt_f32(max(1e-5f, 1.0f - ze * ze));
                    const float kv4[4] = { w0 * sq, -ze * w0 * kLog2E, std::atan2(sq, ze), 1.0f / sq };
                    const i32 ci = alloc_consts(kv4, 4u);
                    if (ci >= 0) {
                        const u16 d = reg();
                        emit_raw(OP_SPRING_U, d, dtR, 0u, 0u, static_cast<u8>(ci), is_var(dtR));
                        return d;
                    }
                } else {
                    const float kv2[2] = { w0, -w0 * kLog2E };
                    const i32 ci = alloc_consts(kv2, 2u);
                    if (ci >= 0) {
                        const u16 d = reg();
                        emit_raw(OP_SPRING_C, d, dtR, 0u, 0u, static_cast<u8>(ci), is_var(dtR));
                        return d;
                    }
                }
            }
            const u16 d = reg(); emit(OP_SPRING, d, dtR, kR, dR); return d;
        }
        if (fh == fnv1a_32_str("fft")) {
            inMask |= (1u << IN_BASS);
            const u16 bR = arg(0u, 0.0f);
            const u16 d = reg();
            emit(OP_FFT, d, bR);
            return d;
        }
        if (fh == fnv1a_32_str("noise")) {
            const u16 xR = arg(0u, 0.0f);
            const u16 yR = arg(1u, 0.0f);
            const u16 d = reg();
            emit(OP_NOISE2, d, xR, yR);
            return d;
        }
        fail(ERR_UNKNOWN_CALL, fn.off); return 0u;
    }
    u16 primary() noexcept {
        const Tok tk = peek();
        if (tk.k == TK_NUM) { ++pos; return imm(tk.v); }
        if (tk.k == TK_LP)  { ++pos; const u16 r = expr(); if (!eat(TK_RP)) fail(ERR_SYNTAX, peek().off); return r; }
        if (tk.k == TK_ID) {
            ++pos;
            if (eq(src, tk, "true"))  return imm(1.0f);
            if (eq(src, tk, "false")) return imm(0.0f);
            if (eq(src, tk, "pi"))    return imm(PI_VAL);
            if (eq(src, tk, "tau"))   return imm(TWO_PI_F32);
            if (peek().k == TK_LP) return call(tk);
            if (eq(src, tk, "p") && peek().k == TK_LB) {
                ++pos;
                const i32 idx = (peek().k == TK_NUM) ? static_cast<i32>(peek().v + 0.5f) : 0;
                if (peek().k == TK_NUM) ++pos;
                eat(TK_RB);
                return load_p(static_cast<u32>(clamp(idx, 0, 255)));
            }
            if (eq(src, tk, "b") && peek().k == TK_LB) {
                ++pos;
                const i32 idx = (peek().k == TK_NUM) ? static_cast<i32>(peek().v + 0.5f) : 0;
                if (peek().k == TK_NUM) ++pos;
                eat(TK_RB);
                return load_b(static_cast<u32>(clamp(idx, 0, 63)));
            }
            if (eq(src, tk, "s") && peek().k == TK_LB) {
                ++pos;
                const i32 idx = (peek().k == TK_NUM) ? static_cast<i32>(peek().v + 0.5f) : 0;
                if (peek().k == TK_NUM) ++pos;
                eat(TK_RB);
                return load_s(static_cast<u32>(clamp(idx, 0, 255)));
            }
            const i32 pi = p_index(src, tk);
            if (pi >= 0) return load_p(static_cast<u8>(pi));
            const u32 th = tok_hash(src, tk);
            const i32 li = find_loc(th);
            if (li >= 0) return locs[li].reg;
            const i32 oc = out_of(th);
            if (oc >= 0 && outReg[oc] != INVALID_VREG) return outReg[oc];
            const i32 ic = in_of(th);
            if (ic >= 0) return load_in(static_cast<u8>(ic));
            if (oc >= 0) return out_r(static_cast<u8>(oc));
            fail(ERR_UNKNOWN_ID, tk.off); return 0u;
        }
        fail(ERR_SYNTAX, tk.off); return 0u;
    }
    void set_out(u8 ch, u8 ak, u16 rhs) noexcept {
        if (ak == TK_SET) outReg[ch] = rhs;
        else {
            const u8 op = (ak == TK_ADDEQ) ? OP_ADD : (ak == TK_SUBEQ ? OP_SUB : (ak == TK_MULEQ ? OP_MUL : OP_DIV));
            outReg[ch] = bin(op, out_r(ch), rhs);
        }
        outMask |= (1u << ch);
    }
    void block_or_stmt() noexcept {
        if (eat(TK_LC)) { while (!eof() && peek().k != TK_RC && !err) stmt(); if (!eat(TK_RC)) fail(ERR_SYNTAX, peek().off); }
        else stmt();
    }
    void stmt() noexcept {
        while (eat(TK_SEMI)) {}
        if (eof() || peek().k == TK_RC) return;

        if (peek().k == TK_ID && eq(src, peek(), "for") && peek(1u).k == TK_LP) {
            ForSpec fs{};
            if (!parse_const_for_header(src, t, n, pos, fs) || (loopProd * static_cast<u32>(fs.iters) > 32u)) {
                fail(ERR_LOOP_BOUND, peek().off);
                return;
            }
            const u32 bodyStart = fs.afterRp;
            u32 bodyEnd = bodyStart;
            const u32 preLC = locCnt;
            const i32 prevIdx = find_loc(fs.varHash);
            const u16 prevReg = (prevIdx >= 0) ? locs[prevIdx].reg : INVALID_VREG;
            u32 varSlot = (prevIdx >= 0) ? static_cast<u32>(prevIdx) : locCnt;
            if (prevIdx < 0) {
                if (locCnt >= MAX_LOCALS) { fail(ERR_REG_OVERFLOW, peek().off); return; }
                locs[locCnt++] = Local{ fs.varHash, 0u };
            }
            const u32 iterLC = locCnt;
            const u32 savedProd = loopProd;
            loopProd *= static_cast<u32>(fs.iters);
            for (u32 it = 0u; it < static_cast<u32>(fs.iters) && !err; ++it) {
                const float curV = fs.startVal + static_cast<float>(it) * fs.stepVal;
                locs[varSlot].reg = imm(curV);
                locCnt = iterLC;
                pos = bodyStart;
                block_or_stmt();
                bodyEnd = pos;
            }
            loopProd = savedProd;
            if (prevIdx >= 0) locs[prevIdx].reg = prevReg;
            locCnt = preLC;
            pos = bodyEnd;
            return;
        }
        if (peek().k == TK_ID && eq(src, peek(), "if")) {
            ++pos; eat(TK_LP); const u16 cond = expr(); eat(TK_RP);
            u16 preO[OUT_NB]; std::memcpy(preO, outReg, sizeof(preO));
            const u32 preM = outMask, preLC = locCnt;
            Local preL[MAX_LOCALS]; std::memcpy(preL, locs, sizeof(Local) * preLC);
            block_or_stmt();
            u16 thenO[OUT_NB]; std::memcpy(thenO, outReg, sizeof(thenO));
            const u32 thenM = outMask;
            Local thenL[MAX_LOCALS]; std::memcpy(thenL, locs, sizeof(Local) * preLC);
            std::memcpy(outReg, preO, sizeof(preO));
            std::memcpy(locs, preL, sizeof(Local) * preLC); locCnt = preLC;
            if (peek().k == TK_ID && eq(src, peek(), "else")) { ++pos; block_or_stmt(); }
            const u32 m = preM | thenM | outMask;
            for (u32 c = 0u; c < OUT_NB; ++c) {
                if (!(m & (1u << c))) continue;
                const u16 tr = (thenO[c] != INVALID_VREG) ? thenO[c] : out_r(static_cast<u8>(c));
                const u16 er = (outReg[c] != INVALID_VREG) ? outReg[c] : out_r(static_cast<u8>(c));
                if (tr != er) { const u16 d = reg(); emit(OP_SELECT, d, cond, tr, er); outReg[c] = d; }
                else outReg[c] = tr;
            }
            outMask = m;
            for (u32 i = 0u; i < preLC; ++i) {
                if (thenL[i].reg != locs[i].reg) {
                    const u16 d = reg(); emit(OP_SELECT, d, cond, thenL[i].reg, locs[i].reg); locs[i].reg = d;
                }
            }
            locCnt = preLC;
            return;
        }
        if (peek().k == TK_ID && (eq(src, peek(), "let") || eq(src, peek(), "float"))) {
            ++pos;
            if (peek().k != TK_ID) { fail(ERR_SYNTAX, peek().off); return; }
            const Tok nm = peek(); ++pos;
            if (!eat(TK_SET)) { fail(ERR_SYNTAX, peek().off); return; }
            const u16 rhs = expr();
            const u32 h = fnv1a_32_bytes(src + nm.off, nm.len);
            const i32 li = find_loc(h);
            if (li >= 0) locs[li].reg = rhs; else if (locCnt < MAX_LOCALS) locs[locCnt++] = Local{ h, rhs };
            eat(TK_SEMI); return;
        }
        if (peek().k == TK_ID && eq(src, peek(), "arr") && peek(1u).k == TK_LB) {
            const u32 sv = pos; pos += 2u;
            const i32 idx = (peek().k == TK_NUM) ? static_cast<i32>(peek().v + 0.5f) : -1;
            if (idx >= 0 && idx < 256 && peek(1u).k == TK_RB && peek(2u).k == TK_SET) {
                pos += 3u;
                const u16 valR = expr();
                emit_raw(OP_STORE_ARR, 0u, valR, static_cast<u16>(idx >> 6), 0u, static_cast<u8>(idx & 63u), true);
                eat(TK_SEMI);
                return;
            }
            pos = sv;
        }
        if (peek().k == TK_ID && (eq(src, peek(), "out") || eq(src, peek(), "p")) && peek(1u).k == TK_LB) {
            const bool isP = eq(src, peek(), "p");
            const u32 sv = pos; pos += 2u;
            const i32 idx = (peek().k == TK_NUM) ? static_cast<i32>(peek().v + 0.5f) : -1;
            if (idx >= 0 && idx < 16 && peek(1u).k == TK_RB && is_assign(peek(2u).k)) {
                const u8 ak = peek(2u).k; pos += 3u;
                const u8 ch = static_cast<u8>(OUT_P0 + idx);
                if (isP && ak != TK_SET && outReg[ch] == INVALID_VREG) outReg[ch] = load_p(static_cast<u8>(idx));
                set_out(ch, ak, expr()); eat(TK_SEMI); return;
            }
            pos = sv;
        }
        if (peek().k == TK_ID) {
            const Tok lhs = peek();
            if ((eq(src, lhs, "col") || eq(src, lhs, "color")) && peek(1u).k == TK_DOT &&
                peek(2u).k == TK_ID && is_assign(peek(3u).k)) {
                const Tok sw = peek(2u); const u8 ak = peek(3u).k; pos += 4u;
                const u16 rhs = expr();
                if (eq(src, sw, "r")) set_out(OUT_R, ak, rhs);
                else if (eq(src, sw, "g")) set_out(OUT_G, ak, rhs);
                else if (eq(src, sw, "b")) set_out(OUT_B, ak, rhs);
                else if (eq(src, sw, "a")) set_out(OUT_A, ak, rhs);
                eat(TK_SEMI); return;
            }
            if (is_assign(peek(1u).k)) {
                const u8 ak = peek(1u).k; pos += 2u;
                if ((eq(src, lhs, "color") || eq(src, lhs, "col")) && ak == TK_SET && peek().k == TK_ID &&
                    (eq(src, peek(), "vec4") || eq(src, peek(), "vec3") || eq(src, peek(), "rgba"))) {
                    const bool v3 = eq(src, peek(), "vec3"); ++pos; eat(TK_LP);
                    const u16 r0 = expr(); eat(TK_COMMA); const u16 r1 = expr(); eat(TK_COMMA); const u16 r2 = expr();
                    const u16 r3 = (!v3 && eat(TK_COMMA)) ? expr() : imm(1.0f);
                    eat(TK_RP);
                    set_out(OUT_R, TK_SET, r0); set_out(OUT_G, TK_SET, r1);
                    set_out(OUT_B, TK_SET, r2); set_out(OUT_A, TK_SET, r3);
                    eat(TK_SEMI); return;
                }
                const u16 rhs = expr();
                const u32 lh = tok_hash(src, lhs);
                if (lh == fnv1a_32_str("scale")) { set_out(OUT_SX, ak, rhs); set_out(OUT_SY, ak, rhs); }
                else if (const i32 pi = p_index(src, lhs); pi >= 0) {
                    const u8 ch = static_cast<u8>(OUT_P0 + pi);
                    if (ak != TK_SET && outReg[ch] == INVALID_VREG) outReg[ch] = load_p(static_cast<u8>(pi));
                    set_out(ch, ak, rhs);
                } else if (const i32 oc = out_of(lh); oc >= 0) {
                    set_out(static_cast<u8>(oc), ak, rhs);
                } else {
                    const i32 li = find_loc(lh);
                    if (li >= 0) {
                        if (ak == TK_SET) locs[li].reg = rhs;
                        else {
                            const u8 op = (ak == TK_ADDEQ) ? OP_ADD : (ak == TK_SUBEQ ? OP_SUB : (ak == TK_MULEQ ? OP_MUL : OP_DIV));
                            locs[li].reg = bin(op, locs[li].reg, rhs);
                        }
                    } else if (locCnt < MAX_LOCALS) locs[locCnt++] = Local{ lh, rhs };
                }
                eat(TK_SEMI); return;
            }
        }
        if (peek().k == TK_ID && eq(src, peek(), "return")) ++pos;
        set_out(OUT_PRED, TK_SET, expr());
        eat(TK_SEMI);
    }
    void run() noexcept {
        for (u32 i = 0u; i < OUT_NB; ++i) outReg[i]   = INVALID_VREG;
        for (u32 i = 0u; i < 64u; ++i)    constReg[i] = INVALID_VREG;
        for (u32 i = 0u; i < IN_NB; ++i)  inReg[i]    = INVALID_VREG;
        for (u32 i = 0u; i < 256u; ++i)   pReg[i]     = INVALID_VREG;
        for (u32 i = 0u; i < 256u; ++i)   sReg[i]     = INVALID_VREG;
        for (u32 i = 0u; i < 64u; ++i)    bReg[i]     = INVALID_VREG;
        std::memset(physOutReg, 0xFF, sizeof(physOutReg));
        while (!eof() && !err) {
            const u32 b = pos; stmt();
            if (pos == b && !err) { fail(ERR_SYNTAX, peek().off); break; }
        }
        if (err) return;

        // OUT_DX..OUT_A (0..9) bind directly via Tape::outReg[0..9] (0 OP_STORE_OUT in SIMD loop!)
        for (u32 c = 10u; c < OUT_NB; ++c) {
            if ((outMask & (1u << c)) && outReg[c] != INVALID_VREG) {
                emit_raw(OP_STORE_OUT, 0u, outReg[c], 0u, 0u, static_cast<u8>(c), true);
            }
        }
        if (err) return;

        const u32 total = hoistLen + bodyLen;
        if (total == 0u) return;

        // Pass 1: Backward Liveness & Dead-Code Elimination over [hoistIr | bodyIr]
        auto irAt = [&](u32 ip) noexcept -> const IrInst& {
            return (ip < hoistLen) ? hoistIr[ip] : bodyIr[ip - hoistLen];
        };
        u16 lastUse[MAX_VREGS];
        for (u32 v = 0u; v < nextVreg; ++v) lastUse[v] = INVALID_VREG;
        for (u32 c = 0u; c < 10u; ++c) {
            if ((outMask & (1u << c)) && outReg[c] < nextVreg) {
                lastUse[outReg[c]] = static_cast<u16>(total);
            }
        }
        u8 alive[MAX_IR_INSTS * 2u]{};
        for (i32 ip = static_cast<i32>(total) - 1; ip >= 0; --ip) {
            const IrInst& ins = irAt(static_cast<u32>(ip));
            if (ins.op != OP_STORE_OUT && ins.op != OP_STORE_ARR) {
                if (ins.d >= nextVreg || lastUse[ins.d] == INVALID_VREG) continue; // DCE!
            }
            alive[ip] = 1u;
            const u8 ar = op_arity(ins.op);
            if (ar >= 1u && ins.a < nextVreg && lastUse[ins.a] == INVALID_VREG) lastUse[ins.a] = static_cast<u16>(ip);
            if (ar >= 2u && ins.b < nextVreg && lastUse[ins.b] == INVALID_VREG) lastUse[ins.b] = static_cast<u16>(ip);
            if (ar >= 3u && ins.c < nextVreg && lastUse[ins.c] == INVALID_VREG) lastUse[ins.c] = static_cast<u16>(ip);
        }

        // Pin hoist-defined vregs that cross into body loop (must survive all SIMD bucket iterations!)
        for (u32 ip = 0u; ip < hoistLen; ++ip) {
            if (!alive[ip]) continue;
            const u16 vd = hoistIr[ip].d;
            if (vd < nextVreg && lastUse[vd] != INVALID_VREG && lastUse[vd] >= hoistLen) {
                lastUse[vd] = static_cast<u16>(total);
            }
        }

        // Pass 2: Forward Linear-Scan Register Allocation onto physical [0..MAX_REGS-1] via u32 freeMask
        u8 phys[MAX_VREGS];
        std::memset(phys, 0xFF, sizeof(phys));
        u32 freeMask = 0xFFFFFFFFu;
        u32 outHoist = 0u, outBody = 0u;
        maxReg = 0u;

        for (u32 ip = 0u; ip < total; ++ip) {
            if (!alive[ip]) continue;
            const IrInst& ins = irAt(ip);
            const u8 ar = op_arity(ins.op);
            u8 pa = (ar >= 1u && ins.a < nextVreg) ? phys[ins.a] : 0u;
            u8 pb = (ar >= 2u && ins.b < nextVreg) ? phys[ins.b] : 0u;
            const u8 pc = (ar >= 3u && ins.c < nextVreg) ? phys[ins.c] : 0u;
            if (ins.op == OP_LOAD_P || ins.op == OP_LOAD_SCRATCH) pa = static_cast<u8>(ins.a & 0x1Fu);
            if (ins.op == OP_STORE_ARR)                           pb = static_cast<u8>(ins.b & 0x1Fu);

            u32 dyingMask = 0u;
            if (ar >= 1u && ins.a < nextVreg && lastUse[ins.a] == ip && pa < MAX_REGS) dyingMask |= (1u << pa);
            if (ar >= 2u && ins.b < nextVreg && lastUse[ins.b] == ip && pb < MAX_REGS) dyingMask |= (1u << pb);
            if (ar >= 3u && ins.c < nextVreg && lastUse[ins.c] == ip && pc < MAX_REGS) dyingMask |= (1u << pc);

            u8 pd = 0u;
            if (ins.op != OP_STORE_OUT && ins.op != OP_STORE_ARR) {
                u32 avail = freeMask;
                if (avail == 0u) avail = dyingMask;
                if (avail == 0u) { fail(ERR_REG_OVERFLOW, 0u); return; }
                pd = static_cast<u8>(__builtin_ctz(avail));
                freeMask  &= ~(1u << pd);
                dyingMask &= ~(1u << pd);
                phys[ins.d] = pd;
                if (static_cast<u32>(pd) + 1u > maxReg) maxReg = static_cast<u8>(pd + 1u);
            }
            freeMask |= dyingMask;

            if (outHoist + outBody >= instCap) { fail(ERR_INST_OVERFLOW, 0u); return; }
            insts[outHoist + outBody] = pack(ins.op, pd, pa, pb, pc, ins.im);
            if (ip < hoistLen) ++outHoist; else ++outBody;
        }

        for (u32 c = 0u; c < 10u; ++c) {
            if ((outMask & (1u << c)) && outReg[c] < nextVreg && phys[outReg[c]] < MAX_REGS) {
                physOutReg[c] = phys[outReg[c]];
            }
        }
        hoistLen = outHoist;
        bodyLen  = outBody;
        instLen  = outHoist + outBody;
    }
};

// ============================================================================
// ANALYTICAL PHYSICS & EASING (SCALAR + 4-WIDE SIMD128)
// ============================================================================
[[nodiscard]] [[gnu::always_inline]] inline float cpu_hash2_f(float x, float y) noexcept {
    const float s = std::sin(x * 12.9898f + y * 78.233f) * 43758.5453f;
    return s - std::floor(s);
}

[[nodiscard]] inline float cpu_val_noise_f(float x, float y) noexcept {
    const float ix = std::floor(x), iy = std::floor(y);
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    const float a = cpu_hash2_f(ix, iy);
    const float b = cpu_hash2_f(ix + 1.0f, iy);
    const float c = cpu_hash2_f(ix, iy + 1.0f);
    const float d = cpu_hash2_f(ix + 1.0f, iy + 1.0f);
    const float ab = a + (b - a) * fx;
    const float cd = c + (d - c) * fx;
    return ab + (cd - ab) * fy;
}

[[nodiscard]] [[gnu::always_inline]] inline float bounce_f(float u) noexcept {
    u = clamp(u, 0.0f, 1.0f);
    constexpr float n1 = 7.5625f, d1 = 2.75f;
    if (u < 1.0f / d1) return n1 * u * u;
    if (u < 2.0f / d1) { u -= 1.5f / d1;   return n1 * u * u + 0.75f; }
    if (u < 2.5f / d1) { u -= 2.25f / d1;  return n1 * u * u + 0.9375f; }
    u -= 2.625f / d1;
    return n1 * u * u + 0.984375f;
}

#if defined(__wasm_simd128__)
struct alignas(32) V2 { v128_t lo, hi; };

[[nodiscard]] [[gnu::always_inline]] inline v128_t exp2_clamped_x4(v128_t z) noexcept {
    const v128_t n = wasm_f32x4_floor(z), f = wasm_f32x4_sub(z, n);
    v128_t p = wasm_f32x4_add(wasm_f32x4_mul(f, wasm_f32x4_splat(0.0135557f)), wasm_f32x4_splat(0.0520323f));
    p = wasm_f32x4_add(wasm_f32x4_mul(f, p), wasm_f32x4_splat(0.2413793f));
    p = wasm_f32x4_add(wasm_f32x4_mul(f, p), wasm_f32x4_splat(0.6930321f));
    p = wasm_f32x4_add(wasm_f32x4_mul(f, p), wasm_f32x4_splat(1.0f));
    const v128_t pow2 = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, pow2);
}

[[gnu::always_inline]] inline void exp2_clamped_x8(v128_t z0, v128_t z1, v128_t& e0, v128_t& e1) noexcept {
    const v128_t c4 = wasm_f32x4_splat(0.0135557f), c3 = wasm_f32x4_splat(0.0520323f);
    const v128_t c2 = wasm_f32x4_splat(0.2413793f), c1 = wasm_f32x4_splat(0.6930321f);
    const v128_t c0 = wasm_f32x4_splat(1.0f),       b127 = wasm_i32x4_splat(127);
    const v128_t n0 = wasm_f32x4_floor(z0),         n1 = wasm_f32x4_floor(z1);
    const v128_t f0 = wasm_f32x4_sub(z0, n0),       f1 = wasm_f32x4_sub(z1, n1);
    v128_t p0 = wasm_f32x4_add(wasm_f32x4_mul(f0, c4), c3);
    v128_t p1 = wasm_f32x4_add(wasm_f32x4_mul(f1, c4), c3);
    p0 = wasm_f32x4_add(wasm_f32x4_mul(f0, p0), c2);
    p1 = wasm_f32x4_add(wasm_f32x4_mul(f1, p1), c2);
    p0 = wasm_f32x4_add(wasm_f32x4_mul(f0, p0), c1);
    p1 = wasm_f32x4_add(wasm_f32x4_mul(f1, p1), c1);
    p0 = wasm_f32x4_add(wasm_f32x4_mul(f0, p0), c0);
    p1 = wasm_f32x4_add(wasm_f32x4_mul(f1, p1), c0);
    const v128_t w0 = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n0), b127), 23);
    const v128_t w1 = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n1), b127), 23);
    e0 = wasm_f32x4_mul(p0, w0);
    e1 = wasm_f32x4_mul(p1, w1);
}

[[gnu::always_inline]] inline void fast_sin_x8(v128_t x0, v128_t x1, v128_t& y0, v128_t& y1) noexcept {
    const v128_t vSign = wasm_i32x4_splat(static_cast<i32>(0x80000000u));
    const v128_t vInv  = wasm_f32x4_splat(INV_TWO_PI_F32);
    const v128_t vBias = wasm_f32x4_splat(0x1.fffffep-2f);
    const v128_t v2Pi  = wasm_f32x4_splat(TWO_PI_F32);
    const v128_t vHPi  = wasm_f32x4_splat(0.5f * PI_VAL);
    const v128_t vPi   = wasm_f32x4_splat(PI_VAL);
    const v128_t u0    = wasm_f32x4_mul(x0, vInv);
    const v128_t u1    = wasm_f32x4_mul(x1, vInv);
    const v128_t q0    = wasm_f32x4_trunc(wasm_f32x4_add(u0, wasm_v128_or(vBias, wasm_v128_and(u0, vSign))));
    const v128_t q1    = wasm_f32x4_trunc(wasm_f32x4_add(u1, wasm_v128_or(vBias, wasm_v128_and(u1, vSign))));
    x0 = wasm_f32x4_sub(x0, wasm_f32x4_mul(q0, v2Pi));
    x1 = wasm_f32x4_sub(x1, wasm_f32x4_mul(q1, v2Pi));
    x0 = wasm_v128_bitselect(wasm_f32x4_sub(wasm_v128_or(vPi, wasm_v128_and(x0, vSign)), x0), x0, wasm_f32x4_gt(wasm_f32x4_abs(x0), vHPi));
    x1 = wasm_v128_bitselect(wasm_f32x4_sub(wasm_v128_or(vPi, wasm_v128_and(x1, vSign)), x1), x1, wasm_f32x4_gt(wasm_f32x4_abs(x1), vHPi));
    const v128_t xx0 = wasm_f32x4_mul(x0, x0), xx1 = wasm_f32x4_mul(x1, x1);
    const v128_t k5 = wasm_f32x4_splat(1.0f / 39916800.0f), k4 = wasm_f32x4_splat(1.0f / 362880.0f);
    const v128_t k3 = wasm_f32x4_splat(1.0f / 5040.0f),     k2 = wasm_f32x4_splat(1.0f / 120.0f);
    const v128_t k1 = wasm_f32x4_splat(1.0f / 6.0f),        k0 = wasm_f32x4_splat(1.0f);
    v128_t p0 = wasm_f32x4_sub(k4, wasm_f32x4_mul(xx0, k5));
    v128_t p1 = wasm_f32x4_sub(k4, wasm_f32x4_mul(xx1, k5));
    p0 = wasm_f32x4_sub(k3, wasm_f32x4_mul(xx0, p0));
    p1 = wasm_f32x4_sub(k3, wasm_f32x4_mul(xx1, p1));
    p0 = wasm_f32x4_sub(k2, wasm_f32x4_mul(xx0, p0));
    p1 = wasm_f32x4_sub(k2, wasm_f32x4_mul(xx1, p1));
    p0 = wasm_f32x4_sub(k1, wasm_f32x4_mul(xx0, p0));
    p1 = wasm_f32x4_sub(k1, wasm_f32x4_mul(xx1, p1));
    p0 = wasm_f32x4_sub(k0, wasm_f32x4_mul(xx0, p0));
    p1 = wasm_f32x4_sub(k0, wasm_f32x4_mul(xx1, p1));
    y0 = wasm_f32x4_mul(x0, p0);
    y1 = wasm_f32x4_mul(x1, p1);
}

[[nodiscard]] [[gnu::always_inline]] inline v128_t exp_x4(v128_t x) noexcept {
    x = wasm_f32x4_pmax(wasm_f32x4_splat(-20.0f), wasm_f32x4_pmin(wasm_f32x4_splat(20.0f), x));
    return exp2_clamped_x4(wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f)));
}
[[nodiscard]] [[gnu::always_inline]] inline v128_t spring_x4(v128_t dt, v128_t k, v128_t d) noexcept {
    const v128_t z = wasm_f32x4_splat(0.0f), o = wasm_f32x4_splat(1.0f);
    const v128_t t = wasm_f32x4_pmax(z, dt);
    const v128_t w0 = wasm_f32x4_sqrt(wasm_f32x4_pmax(wasm_f32x4_splat(0.01f), k));
    const v128_t ze = wasm_f32x4_div(wasm_f32x4_pmax(wasm_f32x4_splat(0.01f), d), wasm_f32x4_mul(wasm_f32x4_splat(2.0f), w0));
    const v128_t zc = wasm_f32x4_pmin(ze, wasm_f32x4_splat(0.998f));
    const v128_t sq = wasm_f32x4_sqrt(wasm_f32x4_sub(o, wasm_f32x4_mul(zc, zc)));
    const v128_t wdt = wasm_f32x4_mul(wasm_f32x4_mul(w0, sq), t);
    const v128_t decU = exp_x4(wasm_f32x4_neg(wasm_f32x4_mul(wasm_f32x4_mul(zc, w0), t)));
    const v128_t uv = wasm_f32x4_sub(o, wasm_f32x4_mul(decU, wasm_f32x4_add(
        fast_sin_x4(wasm_f32x4_add(wdt, wasm_f32x4_splat(0.5f * PI_VAL))),
        wasm_f32x4_mul(wasm_f32x4_div(zc, sq), fast_sin_x4(wdt)))));
    const v128_t w0t = wasm_f32x4_mul(w0, t);
    const v128_t cv  = wasm_f32x4_sub(o, wasm_f32x4_mul(exp_x4(wasm_f32x4_neg(w0t)), wasm_f32x4_add(o, w0t)));
    return wasm_v128_bitselect(wasm_v128_bitselect(uv, cv, wasm_f32x4_lt(ze, wasm_f32x4_splat(0.999f))), z, wasm_f32x4_gt(dt, z));
}
[[nodiscard]] [[gnu::noinline]] v128_t eval_slow_x4(
    u8 op, v128_t a, v128_t b, double nowMs = 0.0, const AudioMap* audio = nullptr
) noexcept {
    alignas(16) float ta[4], tb[4], td[4];
    wasm_v128_store(ta, a);
    wasm_v128_store(tb, b);
    for (u32 k = 0u; k < 4u; ++k) {
        if (op == OP_FFT) {
            const i32 bi = clamp<i32>(static_cast<i32>(ta[k] + 0.5f), 0, static_cast<i32>(AUDIO_FFT_BANDS - 1u));
            td[k] = audio ? audio->sample_band(nowMs >= 0.0 ? nowMs : 0.0, static_cast<u32>(bi)) : 0.0f;
        } else if (op == OP_NOISE2) {
            td[k] = cpu_val_noise_f(ta[k], tb[k]);
        } else {
            td[k] = (op == OP_BOUNCE) ? bounce_f(ta[k])
                  : (op == OP_POW    ? std::pow(max(0.0f, ta[k]), tb[k])
                  : (op == OP_ATAN   ? std::atan(ta[k]) : std::atan2(ta[k], tb[k])));
        }
    }
    return wasm_v128_load(td);
}

[[gnu::noinline]] void store_color_x4(
    unit::Dyn* slotDyn, const u16* ord, u32 base, u32 lanes, bool contig, u32 om,
    v128_t vR, v128_t vG, v128_t vB, v128_t vA
) noexcept {
    alignas(16) float oR[4], oG[4], oB[4], oA[4];
    wasm_v128_store(oR, vR); wasm_v128_store(oG, vG);
    wasm_v128_store(oB, vB); wasm_v128_store(oA, vA);
    const auto q8 = [](float v) noexcept { return static_cast<u32>(clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
    for (u32 k = 0u; k < lanes; ++k) {
        unit::Dyn& dy = contig ? slotDyn[base + k] : slotDyn[ord[base + k]];
        dy.color = q8((om & (1u << OUT_R)) ? oR[k] : 1.0f) |
                   (q8((om & (1u << OUT_G)) ? oG[k] : 1.0f) << 8) |
                   (q8((om & (1u << OUT_B)) ? oB[k] : 1.0f) << 16) |
                   (q8((om & (1u << OUT_A)) ? oA[k] : 1.0f) << 24);
        dy.flags |= unit::dyn_f::COLOR;
    }
}

[[gnu::always_inline]] inline void store_dyn_x4(
    unit::Dyn* slotDyn, const u16* ord, u32 base, u32 rem, bool contig, u32 xfFlag,
    v128_t vDx, v128_t vDy, v128_t vSx, v128_t vSy, v128_t vRt, v128_t vAl
) noexcept {
    const v128_t t0   = wasm_i32x4_shuffle(vDx, vDy, 0, 4, 1, 5);
    const v128_t t1   = wasm_i32x4_shuffle(vDx, vDy, 2, 6, 3, 7);
    const v128_t t2   = wasm_i32x4_shuffle(vSx, vSy, 0, 4, 1, 5);
    const v128_t t3   = wasm_i32x4_shuffle(vSx, vSy, 2, 6, 3, 7);
    const v128_t q0   = wasm_i32x4_shuffle(t0,  t2,  0, 1, 4, 5);
    const v128_t q1   = wasm_i32x4_shuffle(t0,  t2,  2, 3, 6, 7);
    const v128_t q2   = wasm_i32x4_shuffle(t1,  t3,  0, 1, 4, 5);
    const v128_t q3   = wasm_i32x4_shuffle(t1,  t3,  2, 3, 6, 7);
    const v128_t ra01 = wasm_i32x4_shuffle(vRt, vAl, 0, 4, 1, 5);
    const v128_t ra23 = wasm_i32x4_shuffle(vRt, vAl, 2, 6, 3, 7);
    if (__builtin_expect(rem >= 4u, 1)) {
        if (__builtin_expect(contig, 1)) {
            unit::Dyn* d = slotDyn + base;
            wasm_v128_store(&d[0].dx, q0); wasm_v128_store64_lane(&d[0].rot, ra01, 0); d[0].flags |= xfFlag;
            wasm_v128_store(&d[1].dx, q1); wasm_v128_store64_lane(&d[1].rot, ra01, 1); d[1].flags |= xfFlag;
            wasm_v128_store(&d[2].dx, q2); wasm_v128_store64_lane(&d[2].rot, ra23, 0); d[2].flags |= xfFlag;
            wasm_v128_store(&d[3].dx, q3); wasm_v128_store64_lane(&d[3].rot, ra23, 1); d[3].flags |= xfFlag;
        } else {
            unit::Dyn& d0 = slotDyn[ord[base + 0u]];
            unit::Dyn& d1 = slotDyn[ord[base + 1u]];
            unit::Dyn& d2 = slotDyn[ord[base + 2u]];
            unit::Dyn& d3 = slotDyn[ord[base + 3u]];
            wasm_v128_store(&d0.dx, q0); wasm_v128_store64_lane(&d0.rot, ra01, 0); d0.flags |= xfFlag;
            wasm_v128_store(&d1.dx, q1); wasm_v128_store64_lane(&d1.rot, ra01, 1); d1.flags |= xfFlag;
            wasm_v128_store(&d2.dx, q2); wasm_v128_store64_lane(&d2.rot, ra23, 0); d2.flags |= xfFlag;
            wasm_v128_store(&d3.dx, q3); wasm_v128_store64_lane(&d3.rot, ra23, 1); d3.flags |= xfFlag;
        }
    } else {
        const v128_t qs[4] = { q0, q1, q2, q3 };
        for (u32 k = 0u; k < rem; ++k) {
            unit::Dyn& dy = contig ? slotDyn[base + k] : slotDyn[ord[base + k]];
            wasm_v128_store(&dy.dx, qs[k]);
            if (k == 0u)      wasm_v128_store64_lane(&dy.rot, ra01, 0);
            else if (k == 1u) wasm_v128_store64_lane(&dy.rot, ra01, 1);
            else              wasm_v128_store64_lane(&dy.rot, ra23, 0);
            dy.flags |= xfFlag;
        }
    }
}
#endif

} // namespace

float VM::spring(float dt, float k, float d) noexcept {
    if (dt <= 0.0f) return 0.0f;
    const float w0 = sqrt_f32(max(0.01f, k)), ze = max(0.01f, d) / (2.0f * w0);
    if (ze < 0.999f) {
        const float sq = sqrt_f32(max(1e-5f, 1.0f - ze * ze)), wd = w0 * sq;
        return 1.0f - std::exp(-clamp(ze * w0 * dt, 0.0f, 20.0f)) * (fast_cos(wd * dt) + (ze / sq) * fast_sin(wd * dt));
    }
    const float w0t = w0 * dt;
    return 1.0f - std::exp(-clamp(w0t, 0.0f, 20.0f)) * (1.0f + w0t);
}

float VM::spring_settle_ms(float k, float d) noexcept {
    const float w0 = sqrt_f32(max(0.01f, k));
    const float ze = clamp(max(0.01f, d) / (2.0f * w0), 0.05f, 2.0f);
    return clamp((6.2f / max(0.1f, min(ze, 1.0f) * w0)) * 1000.0f, 100.0f, 10000.0f);
}

VM& VM::get() noexcept { static VM s; return s; }

void VM::ensure() noexcept {
    if (!kt_) [[unlikely]] {
        kt_ = make_unique_aligned<KeyTab>();
        std::memset(kt_->keys.data(), 0, sizeof(u64) * HASH_BUCKETS);
        std::memset(kt_->ids.data(), 0, sizeof(u16) * HASH_BUCKETS);
        CtrlReg::get().set_bc_runner(&VM::run_bc);
    }
}

void VM::clear() noexcept {
    tapeCount_ = instUsed_ = constUsed_ = 0u;
    lastDiag_ = VmDiag{};
    if (kt_) {
        std::memset(kt_->keys.data(), 0, sizeof(u64) * HASH_BUCKETS);
        std::memset(kt_->ids.data(), 0, sizeof(u16) * HASH_BUCKETS);
    }
}

u16 VM::find_key(u64 key) const noexcept {
    if (!kt_ || key == 0ULL) return 0u;
    for (u32 p = 0u, idx = static_cast<u32>(key) & (HASH_BUCKETS - 1u); p < HASH_BUCKETS; ++p, idx = (idx + 1u) & (HASH_BUCKETS - 1u)) {
        if (kt_->keys[idx] == 0ULL) return 0u;
        if (kt_->keys[idx] == key) return kt_->ids[idx];
    }
    return 0u;
}

void VM::put_key(u64 key, u16 id) noexcept {
    if (!kt_ || key == 0ULL || id == 0u) return;
    for (u32 p = 0u, idx = static_cast<u32>(key) & (HASH_BUCKETS - 1u); p < HASH_BUCKETS; ++p, idx = (idx + 1u) & (HASH_BUCKETS - 1u)) {
        if (kt_->keys[idx] == 0ULL || kt_->keys[idx] == key) { kt_->keys[idx] = key; kt_->ids[idx] = id; return; }
    }
}

const Tape* VM::at(u16 id) const noexcept {
    return (tapes_.data() && id > 0u && id <= tapeCount_) ? &tapes_[id] : nullptr;
}

u16 VM::compile(const char* src, u32 len, u8 hintHook) noexcept {
    lastDiag_ = VmDiag{};
    if (!src || len == 0u) { lastDiag_ = VmDiag{ ERR_EMPTY, 0u }; return 0u; }
    ensure();
    // Transient Cold-path token slab (0B permanent RAM, 0 WASM stack pressure)
    AlignedPtr<Tok[]> toksPtr = make_unique_aligned_uninit<Tok[]>(MAX_TOKS + 1u);
    Tok* const toks = toksPtr.get();
    bool tokOverflow = false;
    const u32 n = tokenize(src, len, toks, MAX_TOKS, tokOverflow);
    if (tokOverflow) { lastDiag_ = VmDiag{ ERR_TOKEN_OVERFLOW, static_cast<u16>(min<u32>(len, 65535u)) }; return 0u; }
    if (n == 0u)     { lastDiag_ = VmDiag{ ERR_EMPTY, 0u }; return 0u; }

    u64 key = HASH_GOLDEN_64 ^ (static_cast<u64>(hintHook) * ZOBRIST_MUL_B);
    for (u32 i = 0u; i < n; ++i) {
        key = hash_mix64(key, toks[i].k);
        key = fnv1a_64_bytes(src + toks[i].off, toks[i].len, key);
    }
    if (key == 0ULL) key = 1ULL;
    if (const u16 ex = find_key(key); ex != 0u) return ex;
    if (tapeCount_ + 1u >= 65535u) { lastDiag_ = VmDiag{ ERR_TAPE_OVERFLOW, 0u }; return 0u; }

    const Scan s = scan_toks(src, toks, n);
    if (s.loopBoundErr) {
        lastDiag_ = VmDiag{ ERR_LOOP_BOUND, static_cast<u16>(min<u32>(s.loopBoundOff, 65535u)) };
        return 0u;
    }
    const bool expGpu = (hintHook == static_cast<u8>(HK_SAMPLE) || hintHook == static_cast<u8>(HK_RENDER));
    const bool hwBlend = (s.pureBlend != 0u);
    const bool isGpu = !hwBlend && (expGpu || s.writesUv || s.writesVtx || s.callsTex || s.readsBg ||
                                    s.usesMip || s.usesPrev ||
                                    (s.writesCol && !s.writesCpu && (s.readsUv || s.usesNoise || s.usesFft)));

    const u16 id = static_cast<u16>(tapeCount_ + 1u);
    Tape tp{};
    tp.key        = key;
    tp.paramMask  = static_cast<u16>(s.paramMask);
    tp.paramCount = s.paramCount;
    tp.padPx      = s.padPx;
    tp.blend      = s.pureBlend;
    std::memset(tp.outReg, 0xFF, sizeof(tp.outReg));

    u8 deps = static_cast<u8>(
        (s.readsTime ? DEP_TIME : 0u) | (s.readsAudio ? DEP_AUDIO : 0u) |
        (s.readsUnit ? DEP_GLYPH : 0u) | (s.paramCount ? DEP_FX : 0u));

    if (hwBlend) {
        tp.hook  = static_cast<u8>(HK_RENDER);
        tp.flags = static_cast<u16>(tf::VALID | tf::HW_BLEND);
        tp.deps  = deps;
    } else if (isGpu) {
        // Transient cold-only GLSL synthesis buffer (0 permanent RAM!)
        constexpr u32 kGlslCap = 32768u;
        AlignedPtr<char[]> glslBuf = make_unique_aligned_uninit<char[]>(kGlslCap);
        u64 alg = 0ULL;
        const u16 sid = emit_gpu(key, src, toks, n, s, glslBuf.get(), kGlslCap, alg);
        if (sid == 0u) { lastDiag_ = VmDiag{ ERR_GPU_REGISTER, 0u }; return 0u; }
        tp.schema  = sid;
        tp.algebra = alg;
        tp.hook    = (hintHook < static_cast<u8>(HK_NB)) ? hintHook
                     : static_cast<u8>((s.writesUv || s.writesVtx || s.callsTex) ? HK_SAMPLE : HK_RENDER);
        tp.flags   = static_cast<u16>(tf::VALID | tf::GPU | (s.readsBg ? tf::BACKDROP : 0u) |
                                      (s.callsSdf ? tf::SDF : 0u) | (s.callsTex ? tf::TEX : 0u));
        if (s.readsBg)   tp.blend = static_cast<u8>(Blend::Shader);
        if (s.writesVtx) tp.gridN = 16u;
        tp.haloPx = s.callsTex ? 16u : 0u;
        tp.deps   = deps;
    } else {
        if (instUsed_ + (MAX_IR_INSTS * 2u) > insts_.capacity()) [[unlikely]] insts_.ensure_zeroed(instUsed_ + (MAX_IR_INSTS * 2u));
        if (constUsed_ + 64u > consts_.capacity()) [[unlikely]] consts_.ensure_zeroed(constUsed_ + 64u);
        // Transient Cold-path Compiler (0B permanent RAM, 0 WASM stack overflow!)
        AlignedPtr<Compiler> ccPtr = make_unique_aligned<Compiler>();
        Compiler& cc = *ccPtr;
        cc.src = src; cc.t = toks; cc.n = n;
        for (u32 ti = 0u; ti + 1u < n; ++ti) {
            if (toks[ti].k == TK_ID && eq(src, toks[ti], "arr") && toks[ti + 1u].k == TK_LB) {
                cc.scalarSeq = true;
                break;
            }
        }
        cc.insts = insts_.data() + instUsed_; cc.instCap = insts_.capacity() - instUsed_;
        cc.consts = consts_.data() + constUsed_; cc.constCap = min<u32>(64u, consts_.capacity() - constUsed_);
        cc.run();
        if (cc.err || cc.instLen == 0u) {
            lastDiag_ = VmDiag{
                cc.err ? cc.errCode : static_cast<u16>(ERR_EMPTY),
                static_cast<u16>(min<u32>(cc.errOff, 65535u))
            };
            return 0u;
        }

        tp.instBegin  = instUsed_;
        tp.instCount  = static_cast<u16>(cc.instLen);
        tp.hoistCount = static_cast<u16>(cc.hoistLen);
        tp.constBegin = static_cast<u16>(constUsed_);
        tp.outMask    = cc.outMask;
        tp.inMask     = cc.inMask;
        tp.paramMask  = static_cast<u16>(cc.paramMask);
        tp.paramCount = cc.paramCnt;
        tp.maxReg     = cc.maxReg;
        for (u32 c = 0u; c < 10u; ++c) tp.outReg[c] = cc.physOutReg[c];

        if (cc.inMask & ((1u << IN_T) | (1u << IN_T_MS) | (1u << IN_U) | (1u << IN_NOW) | (1u << IN_DT) |
                         (1u << IN_REM) | (1u << IN_REM_MS))) deps |= DEP_TIME;
        if (cc.inMask & (1u << IN_BASS)) deps |= DEP_AUDIO;
        if (cc.inMask & 0xFF00u) deps |= DEP_GLYPH;
        if (cc.paramCnt) deps |= DEP_FX;
        tp.deps = deps;

        const bool wXf   = (cc.outMask & 0x1Fu) != 0u;
        const bool wCol  = (cc.outMask & (0xFu << OUT_R)) != 0u;
        const bool wAl   = (cc.outMask & (1u << OUT_ALPHA)) != 0u;
        const bool wFlow = (cc.outMask & (1u << OUT_FLOW)) != 0u;
        const bool wGeom = (cc.outMask & (7u << OUT_MEDIA_T)) != 0u;
        const bool wMeta = (cc.outMask & (0xFFFFu << OUT_P0)) != 0u;

        tp.hook = (hintHook < static_cast<u8>(HK_NB)) ? hintHook
                : (wMeta ? static_cast<u8>(HK_FX_UPD)
                : (wGeom ? static_cast<u8>(HK_GEOM)
                : ((s.readsUnit || (deps & DEP_GLYPH)) ? static_cast<u8>(HK_UNIT) : static_cast<u8>(HK_EVAL))));

        if (cc.hasSettle && !cc.periodic && !(deps & DEP_AUDIO) && !(cc.inMask & (1u << IN_NOW))) {
            tp.settleMs = cc.settleMs;
            tp.flags |= tf::SETTLE;
        }
        tp.flags |= static_cast<u16>(tf::VALID | tf::CPU | (cc.outMask == (1u << OUT_PRED) ? tf::PRED : 0u) |
                                     (wXf ? tf::XFORM : 0u) | (wCol ? tf::COLOR : 0u) | (wAl ? tf::ALPHA : 0u) |
                                     (wFlow ? tf::FLOW : 0u));
        instUsed_  += cc.instLen;
        constUsed_ += cc.constLen;
    }

    if (static_cast<u32>(id) >= tapes_.capacity()) [[unlikely]] tapes_.ensure_zeroed(static_cast<u32>(id) + 1u);
    tapeCount_ = id;
    tapes_[id] = tp;
    put_key(key, id);
    return id;
}

static void eval_scalar_range(
    const u32* code, const float* consts, u32 ip0, u32 ip1, Env& env, float* r
) noexcept {
    for (u32 ip = ip0; ip < ip1; ++ip) {
        const u32 w = code[ip];
        const u8 op = op_of(w), d = dst_of(w), a = a_of(w), b = b_of(w), c = c_of(w), im = imm_of(w);
        switch (op) {
            case OP_CONST:     r[d] = consts[im]; break;
            case OP_LOAD_IN:   r[d] = (im < IN_NB) ? env.in[im] : 0.0f; break;
            case OP_LOAD_P: {
                const u32 pIdx = static_cast<u32>(im) | (static_cast<u32>(a) << 6u);
                r[d] = (env.params && pIdx < env.paramCount) ? env.params[pIdx] : 0.0f;
                break;
            }
            case OP_LOAD_BIT:  r[d] = ((env.bits >> im) & 1ULL) ? 1.0f : 0.0f; break;
            case OP_LOAD_SCRATCH: {
                const u32 sIdx = static_cast<u32>(im) | (static_cast<u32>(a) << 6u);
                r[d] = (env.scratchIn && sIdx < env.scratchInCount) ? env.scratchIn[sIdx] : 0.0f;
                break;
            }
            case OP_STORE_OUT:
                if (im < OUT_NB) env.out[im] = r[a];
                if (im >= OUT_P0 && env.outParams && static_cast<u32>(im - OUT_P0) < env.outParamCount)
                    env.outParams[im - OUT_P0] = r[a];
                break;
            case OP_STORE_ARR: {
                const u32 dstIdx = (static_cast<u32>(im) | (static_cast<u32>(b) << 6u)) + env.arrOffset;
                if (env.outParams && dstIdx < env.outParamCount) env.outParams[dstIdx] = r[a];
                break;
            }
            case OP_MOV:   r[d] = r[a]; break;
            case OP_ADD:   r[d] = r[a] + r[b]; break;
            case OP_SUB:   r[d] = r[a] - r[b]; break;
            case OP_MUL:   r[d] = r[a] * r[b]; break;
            case OP_DIV:   r[d] = (abs_val(r[b]) > 1e-6f) ? (r[a] / r[b]) : 0.0f; break;
            case OP_MOD:   r[d] = (abs_val(r[b]) > 1e-6f) ? (r[a] - r[b] * std::floor(r[a] / r[b])) : 0.0f; break;
            case OP_MOD_K: r[d] = r[a] - consts[im] * std::floor(r[a] * consts[im + 1u]); break;
            case OP_NEG:   r[d] = -r[a]; break;
            case OP_LT:    r[d] = r[a] <  r[b] ? 1.0f : 0.0f; break;
            case OP_LE:    r[d] = r[a] <= r[b] ? 1.0f : 0.0f; break;
            case OP_GT:    r[d] = r[a] >  r[b] ? 1.0f : 0.0f; break;
            case OP_GE:    r[d] = r[a] >= r[b] ? 1.0f : 0.0f; break;
            case OP_EQ:    r[d] = abs_val(r[a] - r[b]) <= 1e-5f ? 1.0f : 0.0f; break;
            case OP_NE:    r[d] = abs_val(r[a] - r[b]) >  1e-5f ? 1.0f : 0.0f; break;
            case OP_AND:   r[d] = (r[a] != 0.0f && r[b] != 0.0f) ? 1.0f : 0.0f; break;
            case OP_OR:    r[d] = (r[a] != 0.0f || r[b] != 0.0f) ? 1.0f : 0.0f; break;
            case OP_NOT:   r[d] = (r[a] == 0.0f) ? 1.0f : 0.0f; break;
            case OP_ABS:   r[d] = abs_val(r[a]); break;
            case OP_SIGN:  r[d] = r[a] > 0.0f ? 1.0f : (r[a] < 0.0f ? -1.0f : 0.0f); break;
            case OP_FLOOR: r[d] = std::floor(r[a]); break;
            case OP_CEIL:  r[d] = std::ceil(r[a]); break;
            case OP_TRUNC: r[d] = std::trunc(r[a]); break;
            case OP_FRACT: r[d] = r[a] - std::floor(r[a]); break;
            case OP_SQRT:  r[d] = sqrt_f32(max(0.0f, r[a])); break;
            case OP_EXP:   r[d] = std::exp(clamp(r[a], -20.0f, 20.0f)); break;
            case OP_LOG2:  r[d] = std::log2(max(abs_val(r[a]), 1e-20f)); break;
            case OP_SIN:   r[d] = im ? std::sin(r[a]) : fast_sin(r[a]); break;
            case OP_COS:   r[d] = im ? std::cos(r[a]) : fast_cos(r[a]); break;
            case OP_ATAN:  r[d] = std::atan(r[a]); break;
            case OP_SAT:   r[d] = clamp(r[a], 0.0f, 1.0f); break;
            case OP_HASH11: { const float h = fast_sin(r[a] * 12.9898f) * 43758.5453f; r[d] = h - std::floor(h); break; }
            case OP_EASE_OUT_QUAD:    { const float u = 1.0f - clamp(r[a], 0.0f, 1.0f); r[d] = 1.0f - u * u; break; }
            case OP_EASE_IN_QUAD:     { const float u = clamp(r[a], 0.0f, 1.0f); r[d] = u * u; break; }
            case OP_EASE_OUT_CUBIC:   { const float u = 1.0f - clamp(r[a], 0.0f, 1.0f); r[d] = 1.0f - u * u * u; break; }
            case OP_EASE_INOUT_CUBIC: { const float u = clamp(r[a], 0.0f, 1.0f), f = -2.0f * u + 2.0f; r[d] = u < 0.5f ? 4.0f * u * u * u : 1.0f - 0.5f * f * f * f; break; }
            case OP_EASE_OUT_EXPO:    { const float u = clamp(r[a], 0.0f, 1.0f); r[d] = u >= 1.0f ? 1.0f : 1.0f - std::exp(-6.9314718f * u); break; }
            case OP_EASE_OUT_BACK:    { const float m = clamp(r[a], 0.0f, 1.0f) - 1.0f; r[d] = 1.0f + 2.70158f * m * m * m + 1.70158f * m * m; break; }
            case OP_BOUNCE: r[d] = bounce_f(r[a]); break;
            case OP_MIN:    r[d] = min(r[a], r[b]); break;
            case OP_MAX:    r[d] = max(r[a], r[b]); break;
            case OP_POW:    r[d] = std::pow(max(0.0f, r[a]), r[b]); break;
            case OP_STEP:   r[d] = r[b] >= r[a] ? 1.0f : 0.0f; break;
            case OP_ATAN2:  r[d] = std::atan2(r[a], r[b]); break;
            case OP_CLAMP:  r[d] = clamp(r[a], r[b], r[c]); break;
            case OP_MIX:    r[d] = r[a] + (r[b] - r[a]) * r[c]; break;
            case OP_SMOOTHSTEP: {
                const float sp = r[b] - r[a];
                const float u = (abs_val(sp) > 1e-6f) ? clamp((r[c] - r[a]) / sp, 0.0f, 1.0f) : (r[c] >= r[b] ? 1.0f : 0.0f);
                r[d] = u * u * (3.0f - 2.0f * u); break;
            }
            case OP_SELECT:   r[d] = (r[a] != 0.0f) ? r[b] : r[c]; break;
            case OP_SPRING:   r[d] = VM::spring(r[a], r[b], r[c]); break;
            case OP_SPRING_U: r[d] = (r[a] > 0.0f) ? (1.0f - std::exp2(max(-28.8539008f, r[a] * consts[im + 1u])) * consts[im + 3u] * fast_sin(r[a] * consts[im] + consts[im + 2u])) : 0.0f; break;
            case OP_SPRING_C: { const float wt = r[a] * consts[im]; r[d] = (r[a] > 0.0f) ? (1.0f - std::exp2(max(-28.8539008f, r[a] * consts[im + 1u])) * (1.0f + wt)) : 0.0f; break; }
            case OP_MAD:      r[d] = r[a] * r[b] + r[c]; break;
            case OP_FFT: {
                const double nowMs = (env.in[IN_NOW] > 0.0f) ? static_cast<double>(env.in[IN_NOW]) * 1000.0 : 0.0;
                const i32 bi = clamp<i32>(static_cast<i32>(r[a] + 0.5f), 0, static_cast<i32>(AUDIO_FFT_BANDS - 1u));
                r[d] = env.audio ? env.audio->sample_band(nowMs, static_cast<u32>(bi)) : 0.0f;
                break;
            }
            case OP_NOISE2:   r[d] = cpu_val_noise_f(r[a], r[b]); break;
            default: break;
        }
    }
}

bool VM::exec(u16 id, Env& env) const noexcept {
    const Tape* tp = at(id);
    if (!tp || !(tp->flags & tf::CPU)) return false;
    const u32*   code   = insts_.data() + tp->instBegin;
    const float* consts = consts_.data() + tp->constBegin;
    float r[MAX_REGS];
    eval_scalar_range(code, consts, 0u, tp->instCount, env, r);
    const u32 dynMask = tp->outMask & 0x3FFu;
    if (dynMask != 0u) {
        u32 rem = dynMask;
        while (rem != 0u) {
            const u32 c = static_cast<u32>(__builtin_ctz(rem));
            rem &= (rem - 1u);
            assert(tp->outReg[c] < MAX_REGS);
            env.out[c] = r[tp->outReg[c]];
        }
    }
    return true;
}

bool VM::pred(u16 id, u32 idx, u32 cnt, u32 line, float cx, float cy, float seed) const noexcept {
    if (id == 0u) return true;
    Env e{};
    e.in[IN_IDX]  = static_cast<float>(idx);
    e.in[IN_CNT]  = static_cast<float>(cnt);
    e.in[IN_NORM] = (cnt > 1u) ? (static_cast<float>(idx) / static_cast<float>(cnt - 1u)) : 0.0f;
    e.in[IN_LINE] = static_cast<float>(line);
    e.in[IN_CX]   = cx; e.in[IN_CY] = cy; e.in[IN_SEED] = seed;
    return exec(id, e) && e.out[OUT_PRED] != 0.0f;
}

void VM::exec_bucket(
    u16 id, const unit::Arena& arena, u32 slotBegin, const unit::Bucket& bucket,
    float tSec, float durSec, float nowSec, float bass,
    float x, float y, float w, float h,
    const float* params, u32 paramCount, unit::Dyn* outDyn,
    const AudioMap* audio
) const noexcept {
    assert(outDyn != nullptr && bucket.count > 0u);
    const Tape* tp = at(id);
    if (!tp || !(tp->flags & tf::CPU)) return;

    const u32* code     = insts_.data() + tp->instBegin;
    const float* consts = consts_.data() + tp->constBegin;
    const u16* ord      = arena.order(bucket.orderBegin);
    const u32 pOff      = bucket.packBegin;
    const float* sIdx   = arena.soa_idx(pOff);
    const float* sNorm  = arena.soa_norm(pOff);
    const float* sStart = arena.soa_start(pOff);
    const float* sDur   = arena.soa_dur(pOff);
    const float* sCx    = arena.soa_cx(pOff);
    const float* sCy    = arena.soa_cy(pOff);
    const float* sLine  = arena.soa_line(pOff);
    const float* sSeed  = arena.soa_seed(pOff);
    const float uGlob   = (durSec > 1e-6f) ? clamp(tSec / durSec, 0.0f, 1.0f) : 0.0f;
    const float cntF    = static_cast<float>(arena.slot(un::owner(*arena.units(slotBegin)))->count);
    const u32 om        = tp->outMask;

#if defined(__wasm_simd128__)
    const v128_t z   = wasm_f32x4_splat(0.0f), o   = wasm_f32x4_splat(1.0f);
    const v128_t eps = wasm_f32x4_splat(1e-6f), eqe = wasm_f32x4_splat(1e-5f);
    const v128_t vT  = wasm_f32x4_splat(tSec);
    V2 r[MAX_REGS];

    // 1. Evaluate loop-invariant hoisted prefix ONCE in scalar, then splat into V2 registers (0 duplicate SIMD switch!)
    if (tp->hoistCount > 0u) {
        Env hEnv{};
        hEnv.params = params; hEnv.paramCount = paramCount; hEnv.audio = audio;
        hEnv.in[IN_T] = tSec; hEnv.in[IN_T_MS] = tSec * 1000.0f; hEnv.in[IN_DUR] = durSec;
        hEnv.in[IN_DUR_MS] = durSec * 1000.0f;
        const float hRemSec = max(0.0f, durSec - tSec);
        hEnv.in[IN_REM] = hRemSec; hEnv.in[IN_REM_MS] = hRemSec * 1000.0f;
        hEnv.in[IN_U] = uGlob; hEnv.in[IN_NOW] = nowSec; hEnv.in[IN_BASS] = bass; hEnv.in[IN_CNT] = cntF;
        hEnv.in[IN_W] = w; hEnv.in[IN_H] = h; hEnv.in[IN_X] = x; hEnv.in[IN_Y] = y; hEnv.in[IN_MEDIA_T] = tSec;
        float sr[MAX_REGS];
        eval_scalar_range(code, consts, 0u, tp->hoistCount, hEnv, sr);
        u32 hoistMask = 0u;
        for (u32 ip = 0u; ip < tp->hoistCount; ++ip) {
            hoistMask |= (1u << dst_of(code[ip]));
        }
        while (hoistMask != 0u) {
            const u32 d = static_cast<u32>(__builtin_ctz(hoistMask));
            hoistMask &= (hoistMask - 1u);
            const v128_t v = wasm_f32x4_splat(sr[d]);
            r[d] = V2{ v, v };
        }
    }

    static_assert(offsetof(unit::Dyn, dx) == 0 && offsetof(unit::Dyn, dy) == 4 &&
                  offsetof(unit::Dyn, sx) == 8 && offsetof(unit::Dyn, sy) == 12 &&
                  offsetof(unit::Dyn, rot) == 16 && offsetof(unit::Dyn, alpha) == 20,
                  "unit::Dyn SIMD128 4x4 transpose store ABI contract");

    const bool wCol    = (tp->flags & tf::COLOR) != 0u;
    const u32  xfFlag  = (tp->flags & tf::XFORM) ? unit::dyn_f::XFORM : 0u;
    const bool contig  = (bucket.flags & unit::BK_CONTIGUOUS) != 0u;
    const u8 rDx = tp->outReg[OUT_DX], rDy = tp->outReg[OUT_DY];
    const u8 rSx = tp->outReg[OUT_SX], rSy = tp->outReg[OUT_SY];
    const u8 rRt = tp->outReg[OUT_ROT], rAl = tp->outReg[OUT_ALPHA];
    const bool hasDx = (om & (1u << OUT_DX)) != 0u, hasDy = (om & (1u << OUT_DY)) != 0u;
    const bool hasSx = (om & (1u << OUT_SX)) != 0u, hasSy = (om & (1u << OUT_SY)) != 0u;
    const bool hasRt = (om & (1u << OUT_ROT)) != 0u, hasAl = (om & (1u << OUT_ALPHA)) != 0u;
    const u32 ip0 = tp->hoistCount, ip1 = tp->instCount;
    unit::Dyn* const slotDyn = outDyn + slotBegin;

    // 2. Single 8-Wide Dual-Vector SIMD128 Bytecode Loop (2x fewer dispatches, 2x hardware ILP!)
    for (u32 base = 0u; base < bucket.count; base += 8u) {
        for (u32 ip = ip0; ip < ip1; ++ip) {
            const u32 wi = code[ip];
            const u8 op = op_of(wi), d = dst_of(wi), a = a_of(wi), b = b_of(wi), c = c_of(wi), im = imm_of(wi);
            switch (op) {
                case OP_LOAD_IN: {
                    const float* ptr = nullptr;
                    switch (im) {
                        case IN_DT:
                            r[d].lo = wasm_f32x4_sub(vT, wasm_v128_load(sStart + base));
                            r[d].hi = wasm_f32x4_sub(vT, wasm_v128_load(sStart + base + 4u));
                            continue;
                        case IN_IDX:   ptr = sIdx;   break;
                        case IN_NORM:  ptr = sNorm;  break;
                        case IN_START: ptr = sStart; break;
                        case IN_UDUR:  ptr = sDur;   break;
                        case IN_CX:    ptr = sCx;    break;
                        case IN_CY:    ptr = sCy;    break;
                        case IN_LINE:  ptr = sLine;  break;
                        case IN_SEED:  ptr = sSeed;  break;
                        default:       r[d] = V2{ z, z }; continue;
                    }
                    r[d].lo = wasm_v128_load(ptr + base);
                    r[d].hi = wasm_v128_load(ptr + base + 4u);
                    break;
                }
                case OP_MOV:   r[d] = r[a]; break;
                case OP_ADD:   r[d].lo = wasm_f32x4_add(r[a].lo, r[b].lo); r[d].hi = wasm_f32x4_add(r[a].hi, r[b].hi); break;
                case OP_SUB:   r[d].lo = wasm_f32x4_sub(r[a].lo, r[b].lo); r[d].hi = wasm_f32x4_sub(r[a].hi, r[b].hi); break;
                case OP_MUL:   r[d].lo = wasm_f32x4_mul(r[a].lo, r[b].lo); r[d].hi = wasm_f32x4_mul(r[a].hi, r[b].hi); break;
                case OP_MAD:
                    r[d].lo = wasm_f32x4_add(wasm_f32x4_mul(r[a].lo, r[b].lo), r[c].lo);
                    r[d].hi = wasm_f32x4_add(wasm_f32x4_mul(r[a].hi, r[b].hi), r[c].hi);
                    break;
                case OP_MOD_K: {
                    const v128_t kv = wasm_f32x4_splat(consts[im]);
                    const v128_t iv = wasm_f32x4_splat(consts[im + 1u]);
                    r[d].lo = wasm_f32x4_sub(r[a].lo, wasm_f32x4_mul(kv, wasm_f32x4_floor(wasm_f32x4_mul(r[a].lo, iv))));
                    r[d].hi = wasm_f32x4_sub(r[a].hi, wasm_f32x4_mul(kv, wasm_f32x4_floor(wasm_f32x4_mul(r[a].hi, iv))));
                    break;
                }
                case OP_DIV: {
                    const v128_t nz0 = wasm_f32x4_gt(wasm_f32x4_abs(r[b].lo), eps);
                    const v128_t nz1 = wasm_f32x4_gt(wasm_f32x4_abs(r[b].hi), eps);
                    r[d].lo = wasm_v128_bitselect(wasm_f32x4_div(r[a].lo, wasm_v128_bitselect(r[b].lo, o, nz0)), z, nz0);
                    r[d].hi = wasm_v128_bitselect(wasm_f32x4_div(r[a].hi, wasm_v128_bitselect(r[b].hi, o, nz1)), z, nz1);
                    break;
                }
                case OP_MOD: {
                    const v128_t nz0 = wasm_f32x4_gt(wasm_f32x4_abs(r[b].lo), eps), sb0 = wasm_v128_bitselect(r[b].lo, o, nz0);
                    const v128_t nz1 = wasm_f32x4_gt(wasm_f32x4_abs(r[b].hi), eps), sb1 = wasm_v128_bitselect(r[b].hi, o, nz1);
                    r[d].lo = wasm_v128_bitselect(wasm_f32x4_sub(r[a].lo, wasm_f32x4_mul(sb0, wasm_f32x4_floor(wasm_f32x4_div(r[a].lo, sb0)))), z, nz0);
                    r[d].hi = wasm_v128_bitselect(wasm_f32x4_sub(r[a].hi, wasm_f32x4_mul(sb1, wasm_f32x4_floor(wasm_f32x4_div(r[a].hi, sb1)))), z, nz1);
                    break;
                }
                case OP_NEG:   r[d].lo = wasm_f32x4_neg(r[a].lo); r[d].hi = wasm_f32x4_neg(r[a].hi); break;
                case OP_LT:    r[d].lo = wasm_v128_and(wasm_f32x4_lt(r[a].lo, r[b].lo), o); r[d].hi = wasm_v128_and(wasm_f32x4_lt(r[a].hi, r[b].hi), o); break;
                case OP_LE:    r[d].lo = wasm_v128_and(wasm_f32x4_le(r[a].lo, r[b].lo), o); r[d].hi = wasm_v128_and(wasm_f32x4_le(r[a].hi, r[b].hi), o); break;
                case OP_GT:    r[d].lo = wasm_v128_and(wasm_f32x4_gt(r[a].lo, r[b].lo), o); r[d].hi = wasm_v128_and(wasm_f32x4_gt(r[a].hi, r[b].hi), o); break;
                case OP_GE:    r[d].lo = wasm_v128_and(wasm_f32x4_ge(r[a].lo, r[b].lo), o); r[d].hi = wasm_v128_and(wasm_f32x4_ge(r[a].hi, r[b].hi), o); break;
                case OP_EQ:
                    r[d].lo = wasm_v128_and(wasm_f32x4_le(wasm_f32x4_abs(wasm_f32x4_sub(r[a].lo, r[b].lo)), eqe), o);
                    r[d].hi = wasm_v128_and(wasm_f32x4_le(wasm_f32x4_abs(wasm_f32x4_sub(r[a].hi, r[b].hi)), eqe), o);
                    break;
                case OP_NE:
                    r[d].lo = wasm_v128_and(wasm_f32x4_gt(wasm_f32x4_abs(wasm_f32x4_sub(r[a].lo, r[b].lo)), eqe), o);
                    r[d].hi = wasm_v128_and(wasm_f32x4_gt(wasm_f32x4_abs(wasm_f32x4_sub(r[a].hi, r[b].hi)), eqe), o);
                    break;
                case OP_AND:
                    r[d].lo = wasm_v128_and(wasm_v128_and(wasm_f32x4_ne(r[a].lo, z), wasm_f32x4_ne(r[b].lo, z)), o);
                    r[d].hi = wasm_v128_and(wasm_v128_and(wasm_f32x4_ne(r[a].hi, z), wasm_f32x4_ne(r[b].hi, z)), o);
                    break;
                case OP_OR:
                    r[d].lo = wasm_v128_and(wasm_v128_or(wasm_f32x4_ne(r[a].lo, z), wasm_f32x4_ne(r[b].lo, z)), o);
                    r[d].hi = wasm_v128_and(wasm_v128_or(wasm_f32x4_ne(r[a].hi, z), wasm_f32x4_ne(r[b].hi, z)), o);
                    break;
                case OP_NOT:
                    r[d].lo = wasm_v128_and(wasm_f32x4_eq(r[a].lo, z), o);
                    r[d].hi = wasm_v128_and(wasm_f32x4_eq(r[a].hi, z), o);
                    break;
                case OP_ABS:   r[d].lo = wasm_f32x4_abs(r[a].lo); r[d].hi = wasm_f32x4_abs(r[a].hi); break;
                case OP_SIGN:
                    r[d].lo = wasm_f32x4_sub(wasm_v128_and(wasm_f32x4_gt(r[a].lo, z), o), wasm_v128_and(wasm_f32x4_lt(r[a].lo, z), o));
                    r[d].hi = wasm_f32x4_sub(wasm_v128_and(wasm_f32x4_gt(r[a].hi, z), o), wasm_v128_and(wasm_f32x4_lt(r[a].hi, z), o));
                    break;
                case OP_FLOOR: r[d].lo = wasm_f32x4_floor(r[a].lo); r[d].hi = wasm_f32x4_floor(r[a].hi); break;
                case OP_CEIL:  r[d].lo = wasm_f32x4_ceil(r[a].lo);  r[d].hi = wasm_f32x4_ceil(r[a].hi);  break;
                case OP_FRACT:
                    r[d].lo = wasm_f32x4_sub(r[a].lo, wasm_f32x4_floor(r[a].lo));
                    r[d].hi = wasm_f32x4_sub(r[a].hi, wasm_f32x4_floor(r[a].hi));
                    break;
                case OP_SQRT:
                    r[d].lo = wasm_f32x4_sqrt(wasm_f32x4_pmax(z, r[a].lo));
                    r[d].hi = wasm_f32x4_sqrt(wasm_f32x4_pmax(z, r[a].hi));
                    break;
                case OP_EXP: {
                    const v128_t loB = wasm_f32x4_splat(-20.0f), hiB = wasm_f32x4_splat(20.0f), l2e = wasm_f32x4_splat(1.4426950408889634f);
                    exp2_clamped_x8(
                        wasm_f32x4_mul(wasm_f32x4_pmax(loB, wasm_f32x4_pmin(hiB, r[a].lo)), l2e),
                        wasm_f32x4_mul(wasm_f32x4_pmax(loB, wasm_f32x4_pmin(hiB, r[a].hi)), l2e),
                        r[d].lo, r[d].hi
                    );
                    break;
                }
                case OP_SIN: fast_sin_x8(r[a].lo, r[a].hi, r[d].lo, r[d].hi); break;
                case OP_COS: {
                    const v128_t hpi = wasm_f32x4_splat(0.5f * PI_VAL);
                    fast_sin_x8(wasm_f32x4_add(r[a].lo, hpi), wasm_f32x4_add(r[a].hi, hpi), r[d].lo, r[d].hi);
                    break;
                }
                case OP_SAT:
                    r[d].lo = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo));
                    r[d].hi = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi));
                    break;
                case OP_HASH11: {
                    const v128_t kA = wasm_f32x4_splat(12.9898f), kB = wasm_f32x4_splat(43758.5453f);
                    v128_t s0, s1;
                    fast_sin_x8(wasm_f32x4_mul(r[a].lo, kA), wasm_f32x4_mul(r[a].hi, kA), s0, s1);
                    const v128_t h0 = wasm_f32x4_mul(s0, kB), h1 = wasm_f32x4_mul(s1, kB);
                    r[d].lo = wasm_f32x4_sub(h0, wasm_f32x4_floor(h0));
                    r[d].hi = wasm_f32x4_sub(h1, wasm_f32x4_floor(h1));
                    break;
                }
                case OP_EASE_OUT_QUAD: {
                    const v128_t u0 = wasm_f32x4_sub(o, wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo)));
                    const v128_t u1 = wasm_f32x4_sub(o, wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi)));
                    r[d].lo = wasm_f32x4_sub(o, wasm_f32x4_mul(u0, u0));
                    r[d].hi = wasm_f32x4_sub(o, wasm_f32x4_mul(u1, u1));
                    break;
                }
                case OP_EASE_IN_QUAD: {
                    const v128_t u0 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo));
                    const v128_t u1 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi));
                    r[d].lo = wasm_f32x4_mul(u0, u0);
                    r[d].hi = wasm_f32x4_mul(u1, u1);
                    break;
                }
                case OP_EASE_OUT_CUBIC: {
                    const v128_t u0 = wasm_f32x4_sub(o, wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo)));
                    const v128_t u1 = wasm_f32x4_sub(o, wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi)));
                    r[d].lo = wasm_f32x4_sub(o, wasm_f32x4_mul(wasm_f32x4_mul(u0, u0), u0));
                    r[d].hi = wasm_f32x4_sub(o, wasm_f32x4_mul(wasm_f32x4_mul(u1, u1), u1));
                    break;
                }
                case OP_EASE_INOUT_CUBIC: {
                    const v128_t m2 = wasm_f32x4_splat(-2.0f), p2 = wasm_f32x4_splat(2.0f), p4 = wasm_f32x4_splat(4.0f), h5 = wasm_f32x4_splat(0.5f);
                    const v128_t u0 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo)), f0 = wasm_f32x4_add(wasm_f32x4_mul(m2, u0), p2);
                    const v128_t u1 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi)), f1 = wasm_f32x4_add(wasm_f32x4_mul(m2, u1), p2);
                    r[d].lo = wasm_v128_bitselect(wasm_f32x4_mul(p4, wasm_f32x4_mul(wasm_f32x4_mul(u0, u0), u0)), wasm_f32x4_sub(o, wasm_f32x4_mul(h5, wasm_f32x4_mul(wasm_f32x4_mul(f0, f0), f0))), wasm_f32x4_lt(u0, h5));
                    r[d].hi = wasm_v128_bitselect(wasm_f32x4_mul(p4, wasm_f32x4_mul(wasm_f32x4_mul(u1, u1), u1)), wasm_f32x4_sub(o, wasm_f32x4_mul(h5, wasm_f32x4_mul(wasm_f32x4_mul(f1, f1), f1))), wasm_f32x4_lt(u1, h5));
                    break;
                }
                case OP_EASE_OUT_EXPO: {
                    const v128_t kE = wasm_f32x4_splat(-10.0f); // -6.9314718 * log2(e) = -10.0!
                    const v128_t u0 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo));
                    const v128_t u1 = wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi));
                    v128_t e0, e1;
                    exp2_clamped_x8(wasm_f32x4_mul(kE, u0), wasm_f32x4_mul(kE, u1), e0, e1);
                    r[d].lo = wasm_v128_bitselect(o, wasm_f32x4_sub(o, e0), wasm_f32x4_ge(u0, o));
                    r[d].hi = wasm_v128_bitselect(o, wasm_f32x4_sub(o, e1), wasm_f32x4_ge(u1, o));
                    break;
                }
                case OP_EASE_OUT_BACK: {
                    const v128_t c3 = wasm_f32x4_splat(2.70158f), c2 = wasm_f32x4_splat(1.70158f);
                    const v128_t m0 = wasm_f32x4_sub(wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].lo)), o), m02 = wasm_f32x4_mul(m0, m0);
                    const v128_t m1 = wasm_f32x4_sub(wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[a].hi)), o), m12 = wasm_f32x4_mul(m1, m1);
                    r[d].lo = wasm_f32x4_add(o, wasm_f32x4_add(wasm_f32x4_mul(c3, wasm_f32x4_mul(m02, m0)), wasm_f32x4_mul(c2, m02)));
                    r[d].hi = wasm_f32x4_add(o, wasm_f32x4_add(wasm_f32x4_mul(c3, wasm_f32x4_mul(m12, m1)), wasm_f32x4_mul(c2, m12)));
                    break;
                }
                case OP_MIN:    r[d].lo = wasm_f32x4_pmin(r[a].lo, r[b].lo); r[d].hi = wasm_f32x4_pmin(r[a].hi, r[b].hi); break;
                case OP_MAX:    r[d].lo = wasm_f32x4_pmax(r[a].lo, r[b].lo); r[d].hi = wasm_f32x4_pmax(r[a].hi, r[b].hi); break;
                case OP_STEP:   r[d].lo = wasm_v128_and(wasm_f32x4_ge(r[b].lo, r[a].lo), o); r[d].hi = wasm_v128_and(wasm_f32x4_ge(r[b].hi, r[a].hi), o); break;
                case OP_CLAMP:
                    r[d].lo = wasm_f32x4_pmax(r[b].lo, wasm_f32x4_pmin(r[c].lo, r[a].lo));
                    r[d].hi = wasm_f32x4_pmax(r[b].hi, wasm_f32x4_pmin(r[c].hi, r[a].hi));
                    break;
                case OP_MIX:
                    r[d].lo = wasm_f32x4_add(r[a].lo, wasm_f32x4_mul(wasm_f32x4_sub(r[b].lo, r[a].lo), r[c].lo));
                    r[d].hi = wasm_f32x4_add(r[a].hi, wasm_f32x4_mul(wasm_f32x4_sub(r[b].hi, r[a].hi), r[c].hi));
                    break;
                case OP_SMOOTHSTEP: {
                    const v128_t k3 = wasm_f32x4_splat(3.0f), k2 = wasm_f32x4_splat(2.0f);
                    const v128_t sp0 = wasm_f32x4_sub(r[b].lo, r[a].lo), nz0 = wasm_f32x4_gt(wasm_f32x4_abs(sp0), eps);
                    const v128_t sp1 = wasm_f32x4_sub(r[b].hi, r[a].hi), nz1 = wasm_f32x4_gt(wasm_f32x4_abs(sp1), eps);
                    const v128_t u0 = wasm_v128_bitselect(wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, wasm_f32x4_div(wasm_f32x4_sub(r[c].lo, r[a].lo), wasm_v128_bitselect(sp0, o, nz0)))), wasm_v128_and(wasm_f32x4_ge(r[c].lo, r[b].lo), o), nz0);
                    const v128_t u1 = wasm_v128_bitselect(wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, wasm_f32x4_div(wasm_f32x4_sub(r[c].hi, r[a].hi), wasm_v128_bitselect(sp1, o, nz1)))), wasm_v128_and(wasm_f32x4_ge(r[c].hi, r[b].hi), o), nz1);
                    r[d].lo = wasm_f32x4_mul(wasm_f32x4_mul(u0, u0), wasm_f32x4_sub(k3, wasm_f32x4_mul(k2, u0)));
                    r[d].hi = wasm_f32x4_mul(wasm_f32x4_mul(u1, u1), wasm_f32x4_sub(k3, wasm_f32x4_mul(k2, u1)));
                    break;
                }
                case OP_SELECT:
                    r[d].lo = wasm_v128_bitselect(r[b].lo, r[c].lo, wasm_f32x4_ne(r[a].lo, z));
                    r[d].hi = wasm_v128_bitselect(r[b].hi, r[c].hi, wasm_f32x4_ne(r[a].hi, z));
                    break;
                case OP_SPRING:
                    r[d].lo = spring_x4(r[a].lo, r[b].lo, r[c].lo);
                    r[d].hi = spring_x4(r[a].hi, r[b].hi, r[c].hi);
                    break;
                case OP_SPRING_U: {
                    // Interleaved 8-wide phase-amplitude analytical spring: shared splats, 2x Horner ILP, 0 div/sqrt!
                    const v128_t t0   = wasm_f32x4_pmax(z, r[a].lo);
                    const v128_t t1   = wasm_f32x4_pmax(z, r[a].hi);
                    const v128_t kMin = wasm_f32x4_splat(-28.8539008f);
                    const v128_t kDec = wasm_f32x4_splat(consts[im + 1u]);
                    const v128_t kAmp = wasm_f32x4_splat(consts[im + 3u]);
                    const v128_t kWd  = wasm_f32x4_splat(consts[im]);
                    const v128_t kPhi = wasm_f32x4_splat(consts[im + 2u]);
                    v128_t e0, e1, s0, s1;
                    exp2_clamped_x8(wasm_f32x4_pmax(kMin, wasm_f32x4_mul(t0, kDec)),
                                    wasm_f32x4_pmax(kMin, wasm_f32x4_mul(t1, kDec)), e0, e1);
                    fast_sin_x8(wasm_f32x4_add(wasm_f32x4_mul(t0, kWd), kPhi),
                                wasm_f32x4_add(wasm_f32x4_mul(t1, kWd), kPhi), s0, s1);
                    r[d].lo = wasm_v128_bitselect(wasm_f32x4_sub(o, wasm_f32x4_mul(wasm_f32x4_mul(e0, kAmp), s0)), z, wasm_f32x4_gt(r[a].lo, z));
                    r[d].hi = wasm_v128_bitselect(wasm_f32x4_sub(o, wasm_f32x4_mul(wasm_f32x4_mul(e1, kAmp), s1)), z, wasm_f32x4_gt(r[a].hi, z));
                    break;
                }
                case OP_SPRING_C: {
                    const v128_t t0   = wasm_f32x4_pmax(z, r[a].lo), t1 = wasm_f32x4_pmax(z, r[a].hi);
                    const v128_t kMin = wasm_f32x4_splat(-28.8539008f);
                    const v128_t kW0  = wasm_f32x4_splat(consts[im]);
                    const v128_t kDec = wasm_f32x4_splat(consts[im + 1u]);
                    v128_t e0, e1;
                    exp2_clamped_x8(wasm_f32x4_pmax(kMin, wasm_f32x4_mul(t0, kDec)),
                                    wasm_f32x4_pmax(kMin, wasm_f32x4_mul(t1, kDec)), e0, e1);
                    r[d].lo = wasm_v128_bitselect(wasm_f32x4_sub(o, wasm_f32x4_mul(e0, wasm_f32x4_add(o, wasm_f32x4_mul(t0, kW0)))), z, wasm_f32x4_gt(r[a].lo, z));
                    r[d].hi = wasm_v128_bitselect(wasm_f32x4_sub(o, wasm_f32x4_mul(e1, wasm_f32x4_add(o, wasm_f32x4_mul(t1, kW0)))), z, wasm_f32x4_gt(r[a].hi, z));
                    break;
                }
                case OP_BOUNCE: case OP_POW: case OP_ATAN: case OP_ATAN2: case OP_FFT: case OP_NOISE2:
                    r[d].lo = eval_slow_x4(op, r[a].lo, r[b].lo, static_cast<double>(nowSec) * 1000.0, audio);
                    r[d].hi = eval_slow_x4(op, r[a].hi, r[b].hi, static_cast<double>(nowSec) * 1000.0, audio);
                    break;
                default: break;
            }
        }

        const u32 rem = bucket.count - base;
        store_dyn_x4(
            slotDyn, ord, base, rem, contig, xfFlag,
            hasDx ? r[rDx].lo : z, hasDy ? r[rDy].lo : z,
            hasSx ? r[rSx].lo : o, hasSy ? r[rSy].lo : o,
            hasRt ? r[rRt].lo : z, hasAl ? wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[rAl].lo)) : o
        );
        if (__builtin_expect(rem > 4u, 1)) {
            store_dyn_x4(
                slotDyn, ord, base + 4u, rem - 4u, contig, xfFlag,
                hasDx ? r[rDx].hi : z, hasDy ? r[rDy].hi : z,
                hasSx ? r[rSx].hi : o, hasSy ? r[rSy].hi : o,
                hasRt ? r[rRt].hi : z, hasAl ? wasm_f32x4_pmax(z, wasm_f32x4_pmin(o, r[rAl].hi)) : o
            );
        }
        if (__builtin_expect(wCol, 0)) {
            store_color_x4(
                slotDyn, ord, base, min<u32>(4u, rem), contig, om,
                (om & (1u << OUT_R)) ? r[tp->outReg[OUT_R]].lo : o,
                (om & (1u << OUT_G)) ? r[tp->outReg[OUT_G]].lo : o,
                (om & (1u << OUT_B)) ? r[tp->outReg[OUT_B]].lo : o,
                (om & (1u << OUT_A)) ? r[tp->outReg[OUT_A]].lo : o
            );
            if (rem > 4u) {
                store_color_x4(
                    slotDyn, ord, base + 4u, min<u32>(4u, rem - 4u), contig, om,
                    (om & (1u << OUT_R)) ? r[tp->outReg[OUT_R]].hi : o,
                    (om & (1u << OUT_G)) ? r[tp->outReg[OUT_G]].hi : o,
                    (om & (1u << OUT_B)) ? r[tp->outReg[OUT_B]].hi : o,
                    (om & (1u << OUT_A)) ? r[tp->outReg[OUT_A]].hi : o
                );
            }
        }
    }
#else
    Env e{}; e.params = params; e.paramCount = paramCount; e.audio = audio;
    e.in[IN_T] = tSec; e.in[IN_T_MS] = tSec * 1000.0f; e.in[IN_DUR] = durSec; e.in[IN_U] = uGlob;
    e.in[IN_DUR_MS] = durSec * 1000.0f;
    const float remSec = max(0.0f, durSec - tSec);
    e.in[IN_REM] = remSec; e.in[IN_REM_MS] = remSec * 1000.0f;
    e.in[IN_NOW] = nowSec; e.in[IN_BASS] = bass; e.in[IN_CNT] = cntF;
    e.in[IN_W] = w; e.in[IN_H] = h; e.in[IN_X] = x; e.in[IN_Y] = y; e.in[IN_MEDIA_T] = tSec;
    for (u32 i = 0u; i < bucket.count; ++i) {
        const u32 u = ord[i];
        e.in[IN_IDX] = sIdx[i]; e.in[IN_NORM] = sNorm[i]; e.in[IN_START] = sStart[i]; e.in[IN_UDUR] = sDur[i];
        e.in[IN_DT] = tSec - sStart[i]; e.in[IN_CX] = sCx[i]; e.in[IN_CY] = sCy[i];
        e.in[IN_LINE] = sLine[i]; e.in[IN_SEED] = sSeed[i];
        exec(id, e);
        unit::Dyn& dy = outDyn[slotBegin + u];
        if (om & (1u << OUT_DX))    dy.dx    = e.out[OUT_DX];
        if (om & (1u << OUT_DY))    dy.dy    = e.out[OUT_DY];
        if (om & (1u << OUT_SX))    dy.sx    = e.out[OUT_SX];
        if (om & (1u << OUT_SY))    dy.sy    = e.out[OUT_SY];
        if (om & (1u << OUT_ROT))   dy.rot   = e.out[OUT_ROT];
        if (om & (1u << OUT_ALPHA)) dy.alpha = clamp(e.out[OUT_ALPHA], 0.0f, 1.0f);
        if (tp->flags & tf::XFORM)  dy.flags |= unit::dyn_f::XFORM;
        if (tp->flags & tf::COLOR) {
            const auto q8 = [](float v) noexcept { return static_cast<u32>(clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
            dy.color = q8((om & (1u << OUT_R)) ? e.out[OUT_R] : 1.0f) | (q8((om & (1u << OUT_G)) ? e.out[OUT_G] : 1.0f) << 8) |
                       (q8((om & (1u << OUT_B)) ? e.out[OUT_B] : 1.0f) << 16) | (q8((om & (1u << OUT_A)) ? e.out[OUT_A] : 1.0f) << 24);
            dy.flags |= unit::dyn_f::COLOR;
        }
    }
#endif
}

void VM::run_bc(u16 id, HookCtx& ctx) noexcept {
    const VM& v = get();
    const Tape* tp = v.at(id);
    if (!tp) return;
    if (ctx.arg && (tp->flags & (tf::HW_BLEND | tf::GPU))) {
        auto* sp = static_cast<Spec*>(ctx.arg);
        if (tp->flags & tf::HW_BLEND) sp->blendVal = tp->blend;
        if (tp->schema) {
            if (const auto* sc = effect_registry::EffectRegistry::instance().get_schema(tp->schema);
                sc && sc->glslFnLen > 0u && sc->algebraWord != 0ULL) {
                u8 extraF = 0u;
                if (tp->flags & tf::BACKDROP) { extraF |= spec_f::BACKDROP; sp->blendVal = static_cast<u8>(Blend::Shader); }
                if (tp->flags & tf::SDF)      extraF |= spec_f::SDF;
                const GpuFxEntry entry{
                    sc->algebraWord,
                    sc->effectHash,
                    0u,
                    tp->schema,
                    INVALID_U16,
                    0u,
                    sc->abiStage,
                    gpu_fx_f::INLINE,
                    sc->sourceHash,
                    static_cast<u32>(sc->tapeVec4Count) |
                        (static_cast<u32>(sc->gateRegIdx) << 8u) |
                        (static_cast<u32>(sc->boundedRegIdx) << 16u) |
                        (static_cast<u32>(sc->flags) << 24u)
                };
                assert(ctx.specs != nullptr && "VM GPU spec hook contract: ctx.specs must point to owning Position::specs()");
                static_cast<Specs*>(ctx.specs)->push_gpu_fx(
                    *sp, entry, effect_algebra::aux_bits(sc->algebraWord),
                    tp->padPx, tp->haloPx, tp->gridN, extraF);
            }
        }
        sp->rehash();
        return;
    }
    if (!(tp->flags & tf::CPU)) return;
    Env e{};
    e.audio      = static_cast<const AudioMap*>(ctx.audio);
    e.in[IN_NOW] = static_cast<float>(ctx.t * 0.001);
    e.in[IN_T]   = e.in[IN_MEDIA_T] = static_cast<float>(ctx.lt * 0.001);
    e.in[IN_T_MS]= static_cast<float>(ctx.lt);
    e.in[IN_BASS]= ctx.bass;
    e.in[IN_IDX] = static_cast<float>(ctx.sub);
    float* blk = ctx.blk ? reinterpret_cast<float*>(static_cast<u8*>(ctx.blk) + 16u) : nullptr;
    if (blk) {
        e.in[IN_X] = blk[0];
        e.in[IN_Y] = blk[1];
        e.in[IN_W] = blk[2] - blk[0];
        e.in[IN_H] = blk[3] - blk[1];
    }
    if (!v.exec(id, e)) return;
    if (ctx.arg && (tp->outMask & (1u << OUT_MEDIA_T))) {
        auto* sp = static_cast<Spec*>(ctx.arg);
        sp->timeRemapMs = e.out[OUT_MEDIA_T] * 1000.0f;
        sp->flags |= spec_f::TIME_REMAP;
    } else if (ctx.arg && (tp->outMask & ((1u << OUT_TRIM_S) | (1u << OUT_TRIM_E)))) {
        auto* sp = static_cast<Spec*>(ctx.arg);
        if (tp->outMask & (1u << OUT_TRIM_S)) sp->tintR = e.out[OUT_TRIM_S];
        if (tp->outMask & (1u << OUT_TRIM_E)) sp->tintG = e.out[OUT_TRIM_E];
        sp->flags |= spec_f::TRIM;
    } else if (blk) {
        if (tp->outMask & (1u << OUT_DX)) { blk[0] += e.out[OUT_DX]; blk[2] += e.out[OUT_DX]; }
        if (tp->outMask & (1u << OUT_DY)) { blk[1] += e.out[OUT_DY]; blk[3] += e.out[OUT_DY]; }
        if (tp->outMask & (1u << OUT_SX)) {
            const float cx = (blk[0] + blk[2]) * 0.5f, hw = (blk[2] - blk[0]) * 0.5f * e.out[OUT_SX];
            blk[0] = cx - hw; blk[2] = cx + hw;
            blk[5] *= e.out[OUT_SX];
        }
        if (tp->outMask & (1u << OUT_SY)) {
            const float cy = (blk[1] + blk[3]) * 0.5f, hh = (blk[3] - blk[1]) * 0.5f * e.out[OUT_SY];
            blk[1] = cy - hh; blk[3] = cy + hh;
        }
        if (tp->outMask & (1u << OUT_ROT))   blk[4] += e.out[OUT_ROT];
        if (tp->outMask & (1u << OUT_ALPHA)) blk[6] *= clamp(e.out[OUT_ALPHA], 0.0f, 1.0f);
        if (tp->flags & tf::COLOR) {
            const auto q8 = [](float f) noexcept { return static_cast<u32>(clamp(f, 0.0f, 1.0f) * 255.0f + 0.5f); };
            const u32 om = tp->outMask;
            const u32 rgba = q8((om & (1u << OUT_R)) ? e.out[OUT_R] : 1.0f) |
                             (q8((om & (1u << OUT_G)) ? e.out[OUT_G] : 1.0f) << 8) |
                             (q8((om & (1u << OUT_B)) ? e.out[OUT_B] : 1.0f) << 16) |
                             (q8((om & (1u << OUT_A)) ? e.out[OUT_A] : 1.0f) << 24);
            std::memcpy(&blk[16], &rgba, sizeof(u32));
        }
    }
}

} // namespace vm

namespace curve {

float eval_vm_tape(
    u16 tapeId,
    float u,
    float relSec,
    float spanSec,
    float nowSec,
    float bass,
    float v0,
    float v1,
    const AudioMap* audio
) noexcept {
    if (tapeId == 0u) return u;
    const vm::VM& v = vm::VM::get();
    const vm::Tape* tp = v.at(tapeId);
    if (!tp || !(tp->flags & vm::tf::CPU)) return u;
    vm::Env e{};
    e.audio              = audio;
    e.in[vm::IN_U]       = u;
    e.in[vm::IN_T]       = relSec;
    e.in[vm::IN_T_MS]    = relSec * 1000.0f;
    e.in[vm::IN_DUR]     = spanSec;
    e.in[vm::IN_DUR_MS]  = spanSec * 1000.0f;
    const float remSec   = (spanSec > relSec) ? (spanSec - relSec) : 0.0f;
    e.in[vm::IN_REM]     = remSec;
    e.in[vm::IN_REM_MS]  = remSec * 1000.0f;
    e.in[vm::IN_NOW]     = nowSec;
    e.in[vm::IN_BASS]    = bass;
    e.in[vm::IN_V0]      = v0;
    e.in[vm::IN_V1]      = v1;
    if (!v.exec(tapeId, e)) return u;
    const float res = e.out[vm::OUT_PRED];
    return std::isfinite(res) ? res : u;
}

u32 compile_fn_spec(
    KfArena& arena,
    const char* exprPtr,
    u32 exprLen
) noexcept {
    if (!exprPtr || exprLen == 0u) return CURVE_INVALID;
    const u16 tid = vm::VM::get().compile(exprPtr, exprLen, static_cast<u8>(HK_EVAL));
    if (tid == 0u) return CURVE_INVALID;
    const vm::Tape* tp = vm::VM::get().at(tid);
    if (!tp || !(tp->flags & vm::tf::CPU) || (tp->outMask & (1u << vm::OUT_PRED)) == 0u) {
        return CURVE_INVALID;
    }
    constexpr u32 kPureUMask = (1u << vm::IN_U);
    constexpr u32 kValMask   = (1u << vm::IN_V0) | (1u << vm::IN_V1);
    if ((tp->inMask & ~kPureUMask) == 0u && (tp->deps & DEP_AUDIO) == 0u && tp->paramCount == 0u) {
        const u64 lutKey = mix64_curve(0x564D464E4C5554ULL, tp->key);
        return bake_lut16(arena, lutKey != 0ULL ? lutKey : 1ULL, [tid](double ud) noexcept -> double {
            return static_cast<double>(eval_vm_tape(
                tid, static_cast<float>(ud), 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, nullptr));
        });
    }
    u32 flags = CURVE_FLAG_OVERSHOOT | CURVE_FLAG_DYNAMIC;
    if ((tp->inMask & kValMask) != 0u) flags |= CURVE_FLAG_VALUE_SPACE;
    return CURVE_VM_TAPE | flags | (static_cast<u32>(tid) << 8u);
}

} // namespace curve
} // namespace stockcut
