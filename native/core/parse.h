// ============================================================================
// CoreEngine - Unified StringSpan, ASCII/CSS, Angle, Color & UTF-8 Primitives
// ============================================================================
#pragma once
#include "types.h"
#include "hash.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace stockcut
{
    // ------------------------------------------------------------------------
    // 1. Canonical Non-Owning StringSpan (Replaces all ad-hoc Span structs)
    // ------------------------------------------------------------------------
    struct StringSpan
    {
        const char* data   = "";
        u32         length = 0;

        constexpr StringSpan() noexcept = default;
        template <usize N>
        constexpr StringSpan(const char (&lit)[N]) noexcept
            : data(lit), length(static_cast<u32>(N - 1u)) {}
        constexpr StringSpan(const char* ptr, u32 len) noexcept
            : data(ptr ? ptr : ""), length(ptr ? len : 0u) {}
        constexpr StringSpan(const char* first, const char* last) noexcept
            : data(first ? first : ""),
              length((first && last && last > first) ? static_cast<u32>(last - first) : 0u) {}

        static constexpr StringSpan from_cstr(const char* s) noexcept
        {
            if (!s) return {};
            return {s, static_cast<u32>(__builtin_strlen(s))};
        }

        [[nodiscard]] constexpr bool empty() const noexcept { return length == 0; }
        [[nodiscard]] constexpr char operator[](u32 idx) const noexcept { return data[idx]; }
        [[nodiscard]] constexpr const char* begin() const noexcept { return data; }
        [[nodiscard]] constexpr const char* end() const noexcept { return data + length; }
    };

    // ------------------------------------------------------------------------
    // 2. Unified ASCII Character, Trim & Case-Insensitive Comparison Helpers
    // ------------------------------------------------------------------------
    [[nodiscard]] constexpr bool is_ascii_space(char c) noexcept
    {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    }

    [[nodiscard]] constexpr bool is_ascii_upper(char c) noexcept
    {
        return c >= 'A' && c <= 'Z';
    }

    [[nodiscard]] constexpr char ascii_lower(char c) noexcept
    {
        return is_ascii_upper(c) ? static_cast<char>(c + ('a' - 'A')) : c;
    }

    [[nodiscard]] constexpr char ascii_upper(char c) noexcept
    {
        return (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
    }

    [[nodiscard]] constexpr i32 hex_nibble(char c) noexcept
    {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    constexpr void lower_ascii_inplace(char* value) noexcept
    {
        if (!value) return;
        for (char* p = value; *p; ++p) *p = ascii_lower(*p);
    }

    constexpr void trim_cstr_inplace(char* value) noexcept
    {
        if (!value) return;
        u32 first = 0;
        while (value[first] && is_ascii_space(value[first])) ++first;
        u32 last = first;
        while (value[last]) ++last;
        while (last > first && is_ascii_space(value[last - 1])) --last;
        u32 out = 0;
        while (first < last) value[out++] = value[first++];
        value[out] = '\0';
    }

    [[nodiscard]] constexpr StringSpan trim_span(StringSpan s) noexcept
    {
        while (s.length && is_ascii_space(s.data[0])) {
            ++s.data;
            --s.length;
        }
        while (s.length && is_ascii_space(s.data[s.length - 1])) {
            --s.length;
        }
        return s;
    }

    // Strips trailing CSS "!important" (case-insensitive, arbitrary spacing) zero-alloc.
    [[nodiscard]] constexpr StringSpan strip_important_suffix(StringSpan raw, bool& outImportant) noexcept
    {
        outImportant = false;
        StringSpan s = trim_span(raw);
        if (s.length >= 10u) {
            constexpr const char kImp[9] = {'i', 'm', 'p', 'o', 'r', 't', 'a', 'n', 't'};
            const u32 end = s.length;
            bool matchImp = true;
            for (u32 i = 0u; i < 9u; ++i) {
                if (ascii_lower(s.data[end - 9u + i]) != kImp[i]) {
                    matchImp = false;
                    break;
                }
            }
            if (matchImp) {
                u32 pos = end - 9u;
                while (pos > 0u && is_ascii_space(s.data[pos - 1u])) {
                    --pos;
                }
                if (pos > 0u && s.data[pos - 1u] == '!') {
                    outImportant = true;
                    return trim_span(StringSpan{s.data, pos - 1u});
                }
            }
        }
        return s;
    }

    // Universal CSS Length & Math Law (Zero-Allocation, O(1) Compile-Time LUT for 30 W3C Units + calc/min/max/clamp)
    namespace detail {
        enum class UnitRef : u8 {
            Fixed = 0u, RefPct = 1u,
            ContW = 2u, ContH = 3u, CqMin = 4u, CqMax = 5u,
            StageW = 6u, StageH = 7u, VMin = 8u, VMax = 9u, Font = 10u
        };
        struct UnitRule { UnitRef ref; double scale; };
        inline constexpr UnitRule kLengthUnits[30] = {
            {UnitRef::Fixed,  1.0},          //  0: px
            {UnitRef::RefPct, 0.01},         //  1: %
            {UnitRef::ContW,  0.01},         //  2: cqw
            {UnitRef::ContW,  0.01},         //  3: cqi
            {UnitRef::ContH,  0.01},         //  4: cqh
            {UnitRef::ContH,  0.01},         //  5: cqb
            {UnitRef::CqMin,  0.01},         //  6: cqmin
            {UnitRef::CqMax,  0.01},         //  7: cqmax
            {UnitRef::StageW, 0.01},         //  8: vw
            {UnitRef::StageW, 0.01},         //  9: dvw
            {UnitRef::StageW, 0.01},         // 10: svw
            {UnitRef::StageW, 0.01},         // 11: lvw
            {UnitRef::StageH, 0.01},         // 12: vh
            {UnitRef::StageH, 0.01},         // 13: dvh
            {UnitRef::StageH, 0.01},         // 14: svh
            {UnitRef::StageH, 0.01},         // 15: lvh
            {UnitRef::VMin,   0.01},         // 16: vmin
            {UnitRef::VMax,   0.01},         // 17: vmax
            {UnitRef::Font,   1.0},          // 18: em
            {UnitRef::Font,   1.0},          // 19: rem
            {UnitRef::Font,   0.5},          // 20: ch
            {UnitRef::Font,   0.5},          // 21: ex
            {UnitRef::Font,   0.72},         // 22: cap
            {UnitRef::Font,   1.0},          // 23: ic
            {UnitRef::Fixed,  96.0 / 72.0},  // 24: pt
            {UnitRef::Fixed,  16.0},         // 25: pc
            {UnitRef::Fixed,  96.0},         // 26: in
            {UnitRef::Fixed,  96.0 / 2.54},  // 27: cm
            {UnitRef::Fixed,  96.0 / 25.4},  // 28: mm
            {UnitRef::Fixed,  96.0 / 101.6}  // 29: q
        };
        inline constexpr MultiArray<u64, 64> kLengthUnitLut = build_hash_lut<64>(MultiArray<u64, 30>{{
            (static_cast<u64>(fnv1a_32_norm("px"))    << 32) | 0ULL,
            (static_cast<u64>(fnv1a_32_norm("%"))     << 32) | 1ULL,
            (static_cast<u64>(fnv1a_32_norm("cqw"))   << 32) | 2ULL,
            (static_cast<u64>(fnv1a_32_norm("cqi"))   << 32) | 3ULL,
            (static_cast<u64>(fnv1a_32_norm("cqh"))   << 32) | 4ULL,
            (static_cast<u64>(fnv1a_32_norm("cqb"))   << 32) | 5ULL,
            (static_cast<u64>(fnv1a_32_norm("cqmin")) << 32) | 6ULL,
            (static_cast<u64>(fnv1a_32_norm("cqmax")) << 32) | 7ULL,
            (static_cast<u64>(fnv1a_32_norm("vw"))    << 32) | 8ULL,
            (static_cast<u64>(fnv1a_32_norm("dvw"))   << 32) | 9ULL,
            (static_cast<u64>(fnv1a_32_norm("svw"))   << 32) | 10ULL,
            (static_cast<u64>(fnv1a_32_norm("lvw"))   << 32) | 11ULL,
            (static_cast<u64>(fnv1a_32_norm("vh"))    << 32) | 12ULL,
            (static_cast<u64>(fnv1a_32_norm("dvh"))   << 32) | 13ULL,
            (static_cast<u64>(fnv1a_32_norm("svh"))   << 32) | 14ULL,
            (static_cast<u64>(fnv1a_32_norm("lvh"))   << 32) | 15ULL,
            (static_cast<u64>(fnv1a_32_norm("vmin"))  << 32) | 16ULL,
            (static_cast<u64>(fnv1a_32_norm("vmax"))  << 32) | 17ULL,
            (static_cast<u64>(fnv1a_32_norm("em"))    << 32) | 18ULL,
            (static_cast<u64>(fnv1a_32_norm("rem"))   << 32) | 19ULL,
            (static_cast<u64>(fnv1a_32_norm("ch"))    << 32) | 20ULL,
            (static_cast<u64>(fnv1a_32_norm("ex"))    << 32) | 21ULL,
            (static_cast<u64>(fnv1a_32_norm("cap"))   << 32) | 22ULL,
            (static_cast<u64>(fnv1a_32_norm("ic"))    << 32) | 23ULL,
            (static_cast<u64>(fnv1a_32_norm("pt"))    << 32) | 24ULL,
            (static_cast<u64>(fnv1a_32_norm("pc"))    << 32) | 25ULL,
            (static_cast<u64>(fnv1a_32_norm("in"))    << 32) | 26ULL,
            (static_cast<u64>(fnv1a_32_norm("cm"))    << 32) | 27ULL,
            (static_cast<u64>(fnv1a_32_norm("mm"))    << 32) | 28ULL,
            (static_cast<u64>(fnv1a_32_norm("q"))     << 32) | 29ULL
        }});

        struct MathEval {
            const char* p;
            u32 len;
            u32 pos;
            double ref;
            double contW;
            double contH;
            double stageW;
            double stageH;
            double fontPx;

            inline void skip_ws() noexcept {
                while (pos < len && is_ascii_space(p[pos])) ++pos;
            }

            template <usize N>
            inline bool match_fn(const char (&name)[N]) noexcept {
                constexpr u32 kLen = static_cast<u32>(N - 1u);
                if (pos + kLen >= len || p[pos + kLen] != '(') return false;
                for (u32 k = 0u; k < kLen; ++k) {
                    if (ascii_lower(p[pos + k]) != name[k]) return false;
                }
                pos += kLen + 1u;
                return true;
            }

            inline bool resolve_unit(const char* unit, u32 uLen, double& number) const noexcept {
                if (uLen == 0u) return true;
                const u8 idx = probe_hash_lut<64>(kLengthUnitLut, fnv1a_32_norm_n(unit, uLen), 0xFFu);
                if (idx >= 30u) return false;
                const UnitRule& u = kLengthUnits[idx];
                const double bases[11] = {
                    1.0, ref, contW, contH,
                    (contW < contH) ? contW : contH,
                    (contW > contH) ? contW : contH,
                    stageW, stageH,
                    (stageW < stageH) ? stageW : stageH,
                    (stageW > stageH) ? stageW : stageH,
                    (fontPx > 0.0) ? fontPx : 16.0
                };
                number *= bases[static_cast<u32>(u.ref)] * u.scale;
                return true;
            }

            inline bool eval_expr(double& out, u32 depth) noexcept {
                if (depth > 16u || !eval_term(out, depth + 1u)) return false;
                for (;;) {
                    skip_ws();
                    if (pos >= len) break;
                    const char op = p[pos];
                    if (op != '+' && op != '-') break;
                    ++pos;
                    double rhs = 0.0;
                    if (!eval_term(rhs, depth + 1u)) return false;
                    out = (op == '+') ? (out + rhs) : (out - rhs);
                }
                return std::isfinite(out);
            }

            inline bool eval_term(double& out, u32 depth) noexcept {
                if (depth > 16u || !eval_primary(out, depth + 1u)) return false;
                for (;;) {
                    skip_ws();
                    if (pos >= len) break;
                    const char op = p[pos];
                    if (op != '*' && op != '/') break;
                    ++pos;
                    double rhs = 0.0;
                    if (!eval_primary(rhs, depth + 1u)) return false;
                    if (op == '*') {
                        out *= rhs;
                    } else {
                        if (std::fabs(rhs) < 1e-12) return false;
                        out /= rhs;
                    }
                }
                return std::isfinite(out);
            }

            inline bool eval_primary(double& out, u32 depth) noexcept {
                if (depth > 16u) return false;
                skip_ws();
                if (pos >= len) return false;
                if (p[pos] == '(') {
                    ++pos;
                    if (!eval_expr(out, depth + 1u)) return false;
                    skip_ws();
                    if (pos >= len || p[pos] != ')') return false;
                    ++pos;
                    return true;
                }
                if (match_fn("calc")) {
                    if (!eval_expr(out, depth + 1u)) return false;
                    skip_ws();
                    if (pos >= len || p[pos] != ')') return false;
                    ++pos;
                    return true;
                }
                const bool isMin = match_fn("min");
                const bool isMax = !isMin && match_fn("max");
                if (isMin || isMax) {
                    if (!eval_expr(out, depth + 1u)) return false;
                    for (;;) {
                        skip_ws();
                        if (pos < len && p[pos] == ',') {
                            ++pos;
                            double v = 0.0;
                            if (!eval_expr(v, depth + 1u)) return false;
                            out = isMin ? ((v < out) ? v : out) : ((v > out) ? v : out);
                        } else break;
                    }
                    skip_ws();
                    if (pos >= len || p[pos] != ')') return false;
                    ++pos;
                    return true;
                }
                if (match_fn("clamp")) {
                    double lo = 0.0, mid = 0.0, hi = 0.0;
                    if (!eval_expr(lo, depth + 1u)) return false;
                    skip_ws(); if (pos >= len || p[pos] != ',') return false; ++pos;
                    if (!eval_expr(mid, depth + 1u)) return false;
                    skip_ws(); if (pos >= len || p[pos] != ',') return false; ++pos;
                    if (!eval_expr(hi, depth + 1u)) return false;
                    skip_ws(); if (pos >= len || p[pos] != ')') return false; ++pos;
                    out = (mid < lo) ? lo : ((mid > hi) ? hi : mid);
                    return true;
                }

                bool negative = false;
                if (p[pos] == '-') { negative = true; ++pos; skip_ws(); }
                else if (p[pos] == '+') { ++pos; skip_ws(); }
                if (pos < len && (p[pos] == '(' || (ascii_lower(p[pos]) >= 'a' && ascii_lower(p[pos]) <= 'z'))) {
                    double sub = 0.0;
                    if (!eval_primary(sub, depth + 1u)) return false;
                    out = negative ? -sub : sub;
                    return true;
                }

                double number = 0.0;
                bool hasDigits = false;
                while (pos < len && p[pos] >= '0' && p[pos] <= '9') {
                    number = number * 10.0 + static_cast<double>(p[pos++] - '0');
                    hasDigits = true;
                }
                if (pos < len && p[pos] == '.') {
                    ++pos;
                    double factor = 0.1;
                    while (pos < len && p[pos] >= '0' && p[pos] <= '9') {
                        number += static_cast<double>(p[pos++] - '0') * factor;
                        factor *= 0.1;
                        hasDigits = true;
                    }
                }
                if (!hasDigits) return false;
                char unit[8]{};
                u32 uLen = 0u;
                while (pos < len && uLen + 1u < 8u &&
                       (p[pos] == '%' || (ascii_lower(p[pos]) >= 'a' && ascii_lower(p[pos]) <= 'z'))) {
                    unit[uLen++] = ascii_lower(p[pos++]);
                }
                unit[uLen] = '\0';
                if (negative) number = -number;
                if (!resolve_unit(unit, uLen, number)) return false;
                out = number;
                return true;
            }
        };
    } // namespace detail

    // Universal CSS length + math parser (26 W3C units incl. Container Query cqw/cqh/cqi/cqb/cqmin/cqmax + calc/min/max/clamp).
    [[nodiscard]] inline bool parse_length(
        StringSpan raw,
        double reference,
        double stageW,
        double stageH,
        double fontPx,
        double fallback,
        double& result,
        double contW = -1.0,
        double contH = -1.0) noexcept
    {
        bool isImp = false;
        const StringSpan s = strip_important_suffix(raw, isImp);
        if (!s.data || s.length == 0u) {
            result = fallback;
            return false;
        }
        const double cw = (contW >= 0.0) ? contW : reference;
        const double ch = (contH >= 0.0) ? contH : reference;
        detail::MathEval ev{s.data, s.length, 0u, reference, cw, ch, stageW, stageH, fontPx};
        double val = 0.0;
        if (!ev.eval_primary(val, 0u)) {
            result = fallback;
            return false;
        }
        ev.skip_ws();
        if (ev.pos != ev.len || !std::isfinite(val)) {
            result = fallback;
            return false;
        }
        result = val;
        return true;
    }

    // Shared CSS length parser (delegates to universal parse_length law — zero duplicate unit code).
    [[nodiscard]] inline bool parse_scene_length(
        StringSpan raw,
        double reference,
        double fallback,
        double& result) noexcept
    {
        return parse_length(raw, reference, reference, reference, 16.0, fallback, result);
    }

    [[nodiscard]] inline double parse_leading_number(StringSpan raw, double fallback) noexcept
    {
        bool isImp = false;
        const StringSpan s = strip_important_suffix(raw, isImp);
        if (!s.data || s.length == 0u) return fallback;
        char buf[64];
        const u32 n = (s.length < 63u) ? s.length : 63u;
        std::memcpy(buf, s.data, n);
        buf[n] = '\0';
        char* end = nullptr;
        const double val = std::strtod(buf, &end);
        return (end != buf && std::isfinite(val)) ? val : fallback;
    }

    [[nodiscard]] [[gnu::always_inline]] constexpr bool cstr_equal(const char* left, const char* right) noexcept
    {
        if (left == right) return true;
        if (!left || !right) return false;
        while (*left && *left == *right) {
            ++left;
            ++right;
        }
        return *left == *right;
    }

    // ------------------------------------------------------------------------
    // Compile-Time Literal Matching (Zero-Loop, Unrolled, Zero Memory Allocation)
    // ------------------------------------------------------------------------
    template <usize N>
    [[nodiscard]] [[gnu::always_inline]] constexpr bool match_suffix(const char* s, const char (&lit)[N]) noexcept
    {
        // lit có N bytes bao gồm ký tự kết thúc '\0'.
        // s[0] đã được kiểm tra bởi switch(s[0]). Ta so sánh s[1..N-1].
        #pragma clang loop unroll(full)
        for (usize i = 1; i < N; ++i) {
            if (s[i] != lit[i]) return false;
        }
        return true;
    }

    template <usize N>
    [[nodiscard]] [[gnu::always_inline]] constexpr bool match_literal(const char* s, const char (&lit)[N]) noexcept
    {
        if (!s) return false;
        #pragma clang loop unroll(full)
        for (usize i = 0; i < N; ++i) {
            if (s[i] != lit[i]) return false;
        }
        return true;
    }

    [[nodiscard]] inline bool cstr_equal_n(const char* left, const char* right, usize len) noexcept
    {
        if (len == 0) return true;
        if (!left || !right) return false;
        return __builtin_memcmp(left, right, len) == 0;
    }

    [[nodiscard]] constexpr bool cstr_iequal(const char* left, const char* right) noexcept
    {
        if (!left || !right) return left == right;
        while (*left && *right && ascii_lower(*left) == ascii_lower(*right)) {
            ++left;
            ++right;
        }
        return *left == '\0' && *right == '\0';
    }

    constexpr usize copy_cstr_bounded(char* dst, usize dstCap, const char* src) noexcept
    {
        if (!dst || dstCap == 0) return 0;
        if (!src) {
            dst[0] = '\0';
            return 0;
        }
        usize i = 0;
        const usize limit = dstCap - 1;
        while (i < limit && src[i] != '\0') {
            dst[i] = src[i];
            ++i;
        }
        dst[i] = '\0';
        return i;
    }

    [[nodiscard]] constexpr bool cstr_equal_icase_n(const char* value, const char* expected, u32 length) noexcept
    {
        if (!value || !expected) return false;
        for (u32 i = 0; i < length; ++i) {
            if (!value[i] || ascii_lower(value[i]) != ascii_lower(expected[i])) return false;
        }
        return true;
    }

    [[nodiscard]] inline bool span_equals_n(StringSpan value, const char* expected, u32 length) noexcept
    {
        return value.length == length &&
               (length == 0 || __builtin_memcmp(value.data, expected, length) == 0);
    }

    template <usize N>
    [[nodiscard]] [[gnu::always_inline]] constexpr bool span_equals(StringSpan value, const char (&expected)[N]) noexcept
    {
        constexpr u32 expectedLen = static_cast<u32>(N - 1);
        if (value.length != expectedLen) return false;
        #pragma clang loop unroll(full)
        for (usize i = 0; i < expectedLen; ++i) {
            if (value.data[i] != expected[i]) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr bool span_equals(StringSpan value, const char* expected) noexcept
    {
        if (!expected) return false;
        u32 i = 0;
        while (expected[i]) {
            if (i >= value.length || value.data[i] != expected[i]) return false;
            ++i;
        }
        return i == value.length;
    }

    // ========================================================================
    // Stockfish-Style Centralized MediaType Descriptor & make_media_type Mapping
    // ========================================================================
    constexpr const char* kMediaTypeNames[MEDIA_TYPE_NB] = {
        "none",        // 0: None
        "background",  // 1: Background
        "video",       // 2: Video
        "image",       // 3: Image
        "path",        // 4: Path
        "text",        // 5: Text
        "audio"        // 6: Audio
    };

    // Ánh xạ O(1) từ enum index (Stockfish make_piece style: zero-branch direct cast)
    template <typename T>
        requires std::is_integral_v<T>
    [[nodiscard]] constexpr MediaType make_media_type(T idx) noexcept
    {
        return static_cast<MediaType>(idx);
    }

    template <MediaType T>
    [[nodiscard]] constexpr MediaType make_media_type() noexcept
    {
        return T;
    }

    [[nodiscard]] constexpr const char* media_type_name(MediaType type) noexcept
    {
        return kMediaTypeNames[static_cast<u32>(type)];
    }

    template <MediaType T>
    [[nodiscard]] constexpr const char* media_type_name() noexcept
    {
        return kMediaTypeNames[static_cast<u32>(T)];
    }

    [[nodiscard]] constexpr bool is_valid_media_type(MediaType type) noexcept
    {
        return static_cast<u32>(type) > 0 && static_cast<u32>(type) < MEDIA_TYPE_NB;
    }

    // Ánh xạ từ C-string (Stockfish parser style: Zero-Loop, Unrolled Literal Suffix Matching)
    template <bool CheckNull = true>
    [[nodiscard]] [[gnu::always_inline]] constexpr MediaType make_media_type(const char* name) noexcept
    {
        if constexpr (CheckNull) {
            if (!name) return MediaType::None;
        }
        // Physical Gatekeeper: Ký tự '\0' tự nhiên rơi vào default: return None.
        // Tuyệt đối không cần kiểm tra name[0] == '\0' trước!
        switch (name[0]) {
            case 'v': return match_suffix(name, "video") ? MediaType::Video : MediaType::None;
            case 'i': return match_suffix(name, "image") ? MediaType::Image : MediaType::None;
            case 'p': return match_suffix(name, "path") ? MediaType::Path : MediaType::None;
            case 't': return match_suffix(name, "text") ? MediaType::Text : MediaType::None;
            case 'a': return match_suffix(name, "audio") ? MediaType::Audio
                             : match_suffix(name, "adjustment") ? MediaType::Background : MediaType::None;
            case 'e': return MediaType::None; // Effect là autonomous struct Effect riêng biệt, không thuộc MediaType
            case 'b': return match_suffix(name, "background") ? MediaType::Background : MediaType::None;
            case 'd': return match_suffix(name, "div") ? MediaType::Background : MediaType::None;
            case 'n': return match_suffix(name, "none") ? MediaType::None : MediaType::None;
            default:  return MediaType::None;
        }
    }

    // Ánh xạ từ StringSpan (Góc độ vật lý: 1 thứ rỗng không có kích thước không gian -> không tương tác,
    // switch (span.length) nhảy thẳng default: return None trong 1 chu kỳ vi xử lý,
    // 0 kiểm tra non-null, 0 chi phí duyệt bộ nhớ!)
    [[nodiscard]] [[gnu::always_inline]] constexpr MediaType make_media_type(StringSpan span) noexcept
    {
        switch (span.length) {
            case 3:
                return (span.data[0]=='d' && span.data[1]=='i' && span.data[2]=='v') ? MediaType::Background : MediaType::None;
            case 4:
                switch (span.data[0]) {
                    case 'p': return (span.data[1]=='a' && span.data[2]=='t' && span.data[3]=='h') ? MediaType::Path : MediaType::None;
                    case 't': return (span.data[1]=='e' && span.data[2]=='x' && span.data[3]=='t') ? MediaType::Text : MediaType::None;
                    case 'n': return (span.data[1]=='o' && span.data[2]=='n' && span.data[3]=='e') ? MediaType::None : MediaType::None;
                    default:  return MediaType::None;
                }
            case 5:
                switch (span.data[0]) {
                    case 'v': return (span.data[1]=='i' && span.data[2]=='d' && span.data[3]=='e' && span.data[4]=='o') ? MediaType::Video : MediaType::None;
                    case 'i': return (span.data[1]=='m' && span.data[2]=='a' && span.data[3]=='g' && span.data[4]=='e') ? MediaType::Image : MediaType::None;
                    case 'a': return (span.data[1]=='u' && span.data[2]=='d' && span.data[3]=='i' && span.data[4]=='o') ? MediaType::Audio : MediaType::None;
                    default:  return MediaType::None;
                }
            case 6:
                return MediaType::None; // Effect là autonomous struct Effect riêng biệt, không thuộc MediaType
            case 10:
                if (span.data[0]=='b' && span.data[1]=='a' && span.data[2]=='c' && span.data[3]=='k' &&
                    span.data[4]=='g' && span.data[5]=='r' && span.data[6]=='o' && span.data[7]=='u' &&
                    span.data[8]=='n' && span.data[9]=='d') return MediaType::Background;
                if (span.data[0]=='a' && span.data[1]=='d' && span.data[2]=='j' && span.data[3]=='u' &&
                    span.data[4]=='s' && span.data[5]=='t' && span.data[6]=='m' && span.data[7]=='e' &&
                    span.data[8]=='n' && span.data[9]=='t') return MediaType::Background;
                return MediaType::None;
            default:
                return MediaType::None;
        }
    }

    // ========================================================================
    // Stockfish-Style Centralized EffectKind Descriptor & make_effect_kind Mapping
    // Chỉ giữ các primitive không thể giản lược (CPU Monoid / Multi-Pass ABI_GEOM).
    // Mọi hiệu ứng shader khác đều định tuyến sạch về EffectKind::External (đọc .shader.glsl đĩa)!
    // ========================================================================
    constexpr const char* kEffectKindNames[EFFECT_KIND_NB] = {
        "none",          // 0: None
        "blur",          // 1: GaussianBlur
        "glow",          // 2: Glow
        "flicker",       // 3: Flicker
        "zoom",          // 4: Zoom
        "shake",         // 5: Shake
        "bloom",         // 6: Bloom
        "intro",         // 7: Intro
        "outro",         // 8: Outro
        "external"       // 9: External (.zip / .glsl EffectCenter)
    };

    struct EffectAlias {
        const char* alias;
        EffectKind kind;
    };

    constexpr EffectAlias kEffectAliases[] = {
        {"gaussian-blur", EffectKind::GaussianBlur},
        {"gaussianblur", EffectKind::GaussianBlur}
    };

    // Ánh xạ O(1) từ enum index (Stockfish make_piece style: zero-branch direct cast)
    template <typename T>
        requires std::is_integral_v<T>
    [[nodiscard]] constexpr EffectKind make_effect_kind(T idx) noexcept
    {
        return static_cast<EffectKind>(idx);
    }

    template <EffectKind E>
    [[nodiscard]] constexpr EffectKind make_effect_kind() noexcept
    {
        return E;
    }

    [[nodiscard]] constexpr const char* effect_kind_name(EffectKind kind) noexcept
    {
        const u32 idx = static_cast<u32>(kind);
        return (idx < EFFECT_KIND_NB) ? kEffectKindNames[idx] : "none";
    }

    template <EffectKind E>
    [[nodiscard]] constexpr const char* effect_kind_name() noexcept
    {
        return kEffectKindNames[static_cast<u32>(E)];
    }

    [[nodiscard]] constexpr bool is_valid_effect_kind(EffectKind kind) noexcept
    {
        return static_cast<u32>(kind) > 0 && static_cast<u32>(kind) < EFFECT_KIND_NB;
    }

    [[nodiscard]] constexpr u64 effect_mask(EffectKind kind) noexcept
    {
        return 1ULL << static_cast<u8>(kind);
    }

    // Ánh xạ từ C-string: chỉ khớp 9 primitive lõi; mọi tên hiệu ứng khác -> EffectKind::External!
    [[nodiscard]] [[gnu::always_inline]] constexpr EffectKind make_effect_kind(const char* name) noexcept
    {
        if (!name || !name[0]) return EffectKind::None;
        switch (name[0]) {
            case 'z':
                if (match_suffix(name, "zoom")) return EffectKind::Zoom;
                break;
            case 's':
                if (match_suffix(name, "shake")) return EffectKind::Shake;
                break;
            case 'f':
                if (match_suffix(name, "flicker")) return EffectKind::Flicker;
                break;
            case 'b':
                if (match_suffix(name, "blur")) return EffectKind::GaussianBlur;
                if (match_suffix(name, "bloom")) return EffectKind::Bloom;
                break;
            case 'g':
                if (match_suffix(name, "gaussian-blur") || match_suffix(name, "gaussianblur")) return EffectKind::GaussianBlur;
                break;
            case 'i':
                if (match_suffix(name, "intro")) return EffectKind::Intro;
                break;
            case 'o':
                if (match_suffix(name, "outro")) return EffectKind::Outro;
                break;
            default:
                break;
        }
        return EffectKind::External;
    }

    // Ánh xạ từ StringSpan
    [[nodiscard]] [[gnu::always_inline]] constexpr EffectKind make_effect_kind(StringSpan span) noexcept
    {
        if (span.empty()) return EffectKind::None;
        switch (span.data[0]) {
            case 'z':
                if (span_equals(span, "zoom")) return EffectKind::Zoom;
                break;
            case 's':
                if (span_equals(span, "shake")) return EffectKind::Shake;
                break;
            case 'f':
                if (span_equals(span, "flicker")) return EffectKind::Flicker;
                break;
            case 'b':
                if (span_equals(span, "blur")) return EffectKind::GaussianBlur;
                if (span_equals(span, "bloom")) return EffectKind::Bloom;
                break;
            case 'g':
                if (span_equals(span, "gaussian-blur") || span_equals(span, "gaussianblur")) return EffectKind::GaussianBlur;
                break;
            case 'i':
                if (span_equals(span, "intro")) return EffectKind::Intro;
                break;
            case 'o':
                if (span_equals(span, "outro")) return EffectKind::Outro;
                break;
            default:
                break;
        }
        return EffectKind::External;
    }

    // Stockfish-Style Unified Alias: make_effect == make_effect_kind
    template <typename... Args>
    [[nodiscard]] constexpr EffectKind make_effect(Args&&... args) noexcept
    {
        return make_effect_kind(std::forward<Args>(args)...);
    }

    [[nodiscard]] constexpr bool span_equals_icase_n(StringSpan value, const char* expectedLower, u32 length) noexcept
    {
        value = trim_span(value);
        if (value.length != length) return false;
        for (u32 i = 0; i < length; ++i) {
            if (ascii_lower(value.data[i]) != ascii_lower(expectedLower[i])) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr bool span_equals_icase(StringSpan value, const char* expected) noexcept
    {
        value = trim_span(value);
        u32 i = 0;
        while (expected[i]) {
            if (i >= value.length || ascii_lower(value.data[i]) != ascii_lower(expected[i])) return false;
            ++i;
        }
        return i == value.length;
    }

    [[nodiscard]] inline bool span_ends_with(StringSpan value, const char* suffix, u32 suffixLength) noexcept
    {
        return value.length >= suffixLength &&
               (suffixLength == 0 || __builtin_memcmp(value.data + value.length - suffixLength, suffix, suffixLength) == 0);
    }

    [[nodiscard]] constexpr bool span_contains_icase(StringSpan value, const char* needleLower, u32 length) noexcept
    {
        if (!length || value.length < length) return false;
        for (u32 start = 0; start <= value.length - length; ++start) {
            u32 matched = 0;
            while (matched < length && ascii_lower(value.data[start + matched]) == needleLower[matched]) {
                ++matched;
            }
            if (matched == length) return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // 3. Unified CSS Number & Transform `rotate(...)` Angle Parser
    // ------------------------------------------------------------------------
    inline bool parse_css_number_prefix(StringSpan value, double& result, u32* outConsumed = nullptr) noexcept
    {
        value = trim_span(value);
        u32 pos = 0;
        bool negative = false;
        if (pos < value.length && (value.data[pos] == '-' || value.data[pos] == '+')) {
            negative = (value.data[pos++] == '-');
        }
        double mantissa = 0.0;
        bool hasDigit = false;
        while (pos < value.length && value.data[pos] >= '0' && value.data[pos] <= '9') {
            mantissa = mantissa * 10.0 + static_cast<double>(value.data[pos++] - '0');
            hasDigit = true;
        }
        if (pos < value.length && value.data[pos] == '.') {
            ++pos;
            double place = 0.1;
            while (pos < value.length && value.data[pos] >= '0' && value.data[pos] <= '9') {
                mantissa += static_cast<double>(value.data[pos++] - '0') * place;
                place *= 0.1;
                hasDigit = true;
            }
        }
        if (!hasDigit) return false;
        i32 exponent = 0;
        bool expNeg = false;
        if (pos < value.length && (value.data[pos] == 'e' || value.data[pos] == 'E')) {
            u32 expPos = pos + 1;
            if (expPos < value.length && (value.data[expPos] == '-' || value.data[expPos] == '+')) {
                expNeg = (value.data[expPos++] == '-');
            }
            const u32 firstExp = expPos;
            while (expPos < value.length && value.data[expPos] >= '0' && value.data[expPos] <= '9') {
                if (exponent < 308) exponent = exponent * 10 + (value.data[expPos] - '0');
                ++expPos;
            }
            if (expPos != firstExp) {
                pos = expPos;
                if (exponent > 308) exponent = 308;
            }
        }
        double scale = 1.0;
        for (i32 i = 0; i < exponent; ++i) scale *= 10.0;
        result = mantissa * (expNeg ? (1.0 / scale) : scale);
        if (negative) result = -result;
        if (outConsumed) *outConsumed = pos;
        return true;
    }

    // Unified CSS `rotate(...)` extractor supporting deg, rad, grad, turn
    template <bool ReturnRadians>
    inline bool parse_css_transform_rotate(StringSpan transform, double& outAngle) noexcept
    {
        for (u32 i = 0; i + 7 <= transform.length; ++i) {
            if (i > 0) {
                const char prev = ascii_lower(transform.data[i - 1]);
                if ((prev >= 'a' && prev <= 'z') || prev == '-') continue;
            }
            if (!cstr_equal_icase_n(transform.data + i, "rotate", 6)) continue;
            u32 pos = i + 6;
            while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
            if (pos >= transform.length || transform.data[pos] != '(') continue;
            ++pos;
            u32 close = pos;
            while (close < transform.length && transform.data[close] != ')') ++close;
            if (close >= transform.length) return false;
            StringSpan arg = trim_span({transform.data + pos, close - pos});
            double val = 0.0;
            u32 consumed = 0;
            if (!parse_css_number_prefix(arg, val, &consumed)) return false;
            StringSpan unit = trim_span({arg.data + consumed, arg.length - consumed});
            double deg = val;
            if (span_equals_icase_n(unit, "rad", 3)) {
                deg = val * (180.0 / PI_F64);
            } else if (span_equals_icase_n(unit, "grad", 4)) {
                deg = val * 0.9;
            } else if (span_equals_icase_n(unit, "turn", 4)) {
                deg = val * 360.0;
            }
            outAngle = ReturnRadians ? (deg * DEG_TO_RAD_F64) : deg;
            return true;
        }
        return false;
    }

    // Shared CSS Angle Law (deg / rad / grad / turn -> radians)
    [[nodiscard]] inline bool parse_angle_rad(StringSpan raw, double& outRad) noexcept
    {
        bool isImp = false;
        const StringSpan s = strip_important_suffix(raw, isImp);
        if (s.empty()) return false;
        double val = 0.0;
        u32 consumed = 0u;
        if (!parse_css_number_prefix(s, val, &consumed)) return false;
        const StringSpan unit = trim_span({s.data + consumed, s.length - consumed});
        if (unit.empty() || span_equals_icase_n(unit, "deg", 3u))  { outRad = val * DEG_TO_RAD_F64; return true; }
        if (span_equals_icase_n(unit, "rad", 3u))                  { outRad = val; return true; }
        if (span_equals_icase_n(unit, "grad", 4u))                 { outRad = val * (PI_F64 / 200.0); return true; }
        if (span_equals_icase_n(unit, "turn", 4u))                 { outRad = val * (2.0 * PI_F64); return true; }
        return false;
    }

    // Parses skew(ax[, ay]), skewX(ax), skewY(ay) from CSS transform string (returns radians)
    [[nodiscard]] inline bool parse_css_transform_skew(StringSpan transform, double& outSkewXRad, double& outSkewYRad) noexcept
    {
        bool found = false;
        for (u32 i = 0u; i + 5u <= transform.length; ++i) {
            if (i > 0u) {
                const char prev = ascii_lower(transform.data[i - 1u]);
                if ((prev >= 'a' && prev <= 'z') || prev == '-') continue;
            }
            if (!cstr_equal_icase_n(transform.data + i, "skew", 4u)) continue;
            u32 pos = i + 4u;
            u8 axis = 0u; // 0 = skew(x[,y]), 1 = skewX, 2 = skewY
            if (pos < transform.length && ascii_lower(transform.data[pos]) == 'x') { axis = 1u; ++pos; }
            else if (pos < transform.length && ascii_lower(transform.data[pos]) == 'y') { axis = 2u; ++pos; }
            while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
            if (pos >= transform.length || transform.data[pos] != '(') continue;
            ++pos;
            u32 close = pos;
            while (close < transform.length && transform.data[close] != ')') ++close;
            if (close >= transform.length) break;
            const StringSpan args = trim_span({transform.data + pos, close - pos});
            if (axis == 1u) {
                double rad = 0.0;
                if (parse_angle_rad(args, rad)) { outSkewXRad = rad; found = true; }
            } else if (axis == 2u) {
                double rad = 0.0;
                if (parse_angle_rad(args, rad)) { outSkewYRad = rad; found = true; }
            } else {
                u32 comma = 0u;
                while (comma < args.length && args.data[comma] != ',') ++comma;
                double rx = 0.0, ry = 0.0;
                if (parse_angle_rad(trim_span({args.data, comma}), rx)) {
                    outSkewXRad = rx;
                    found = true;
                    if (comma < args.length && parse_angle_rad(trim_span({args.data + comma + 1u, args.length - comma - 1u}), ry)) {
                        outSkewYRad = ry;
                    }
                }
            }
            i = close;
        }
        return found;
    }

    // ------------------------------------------------------------------------
    // CSS Transform Origin Parser
    // Formats:
    //   "(300, 300)", "(300px, 300px)", "(50%, 50%)"
    //   "300px 300px", "300 300", "50% 50%", "50%, 50%"
    //   "center", "center center", "top left", "bottom right", etc.
    // ------------------------------------------------------------------------
    struct CssTransformOrigin {
        double x = 0.5;
        double y = 0.5;
        bool isPixelX = false;
        bool isPixelY = false;

        inline void resolve(double baseW, double baseH, double& outPxX, double& outPxY) const noexcept {
            outPxX = isPixelX ? x : (x * baseW);
            outPxY = isPixelY ? y : (y * baseH);
        }
    };

    inline bool parse_css_transform_origin(StringSpan value, CssTransformOrigin& outOrigin) noexcept
    {
        value = trim_span(value);
        if (value.empty()) return false;
        if (value.data[0] == '(' && value.data[value.length - 1] == ')') {
            value = trim_span({value.data + 1, value.length - 2});
        }
        if (value.empty()) return false;

        const auto parseOriginToken = [](StringSpan tok, double& outVal, bool& outIsPx) -> bool {
            tok = trim_span(tok);
            if (tok.empty()) return false;
            if (span_equals_icase_n(tok, "center", 6)) {
                outVal = 0.5; outIsPx = false; return true;
            } else if (span_equals_icase_n(tok, "top", 3) || span_equals_icase_n(tok, "left", 4)) {
                outVal = 0.0; outIsPx = false; return true;
            } else if (span_equals_icase_n(tok, "bottom", 6) || span_equals_icase_n(tok, "right", 5)) {
                outVal = 1.0; outIsPx = false; return true;
            }
            double num = 0.0;
            u32 consumed = 0;
            if (!parse_css_number_prefix(tok, num, &consumed)) return false;
            StringSpan unit = trim_span({tok.data + consumed, tok.length - consumed});
            if (unit.length && unit.data[0] == '%') {
                outVal = num / 100.0;
                outIsPx = false;
            } else {
                outVal = num;
                outIsPx = true;
            }
            return true;
        };

        u32 firstEnd = 0;
        while (firstEnd < value.length && !is_ascii_space(value.data[firstEnd]) && value.data[firstEnd] != ',') {
            ++firstEnd;
        }
        StringSpan tok1 = {value.data, firstEnd};
        double v1 = 0.5; bool isPx1 = false;
        if (!parseOriginToken(tok1, v1, isPx1)) return false;

        u32 secondStart = firstEnd;
        while (secondStart < value.length && (is_ascii_space(value.data[secondStart]) || value.data[secondStart] == ',')) {
            ++secondStart;
        }
        if (secondStart >= value.length) {
            if (span_equals_icase_n(tok1, "top", 3) || span_equals_icase_n(tok1, "bottom", 6)) {
                outOrigin.x = 0.5; outOrigin.isPixelX = false;
                outOrigin.y = v1;  outOrigin.isPixelY = isPx1;
            } else {
                outOrigin.x = v1;  outOrigin.isPixelX = isPx1;
                outOrigin.y = isPx1 ? v1 : 0.5; outOrigin.isPixelY = isPx1;
            }
            return true;
        }

        u32 secondEnd = secondStart;
        while (secondEnd < value.length && !is_ascii_space(value.data[secondEnd]) && value.data[secondEnd] != ',') {
            ++secondEnd;
        }
        StringSpan tok2 = {value.data + secondStart, secondEnd - secondStart};
        double v2 = 0.5; bool isPx2 = false;
        if (!parseOriginToken(tok2, v2, isPx2)) return false;

        if ((span_equals_icase_n(tok1, "top", 3) || span_equals_icase_n(tok1, "bottom", 6)) &&
            (span_equals_icase_n(tok2, "left", 4) || span_equals_icase_n(tok2, "right", 5))) {
            outOrigin.x = v2; outOrigin.isPixelX = isPx2;
            outOrigin.y = v1; outOrigin.isPixelY = isPx1;
        } else {
            outOrigin.x = v1; outOrigin.isPixelX = isPx1;
            outOrigin.y = v2; outOrigin.isPixelY = isPx2;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // CSS Scale Parser (Standalone Property & Transform Functions)
    // ------------------------------------------------------------------------
    inline bool parse_css_scale_property(StringSpan value, double& outSx, double& outSy) noexcept
    {
        value = trim_span(value);
        if (value.empty()) return false;
        double s1 = 1.0;
        u32 consumed = 0;
        if (!parse_css_number_prefix(value, s1, &consumed)) return false;
        outSx = s1;
        outSy = s1;

        u32 pos = consumed;
        while (pos < value.length && (is_ascii_space(value.data[pos]) || value.data[pos] == ',')) ++pos;
        if (pos < value.length) {
            double s2 = 1.0;
            if (parse_css_number_prefix({value.data + pos, value.length - pos}, s2)) {
                outSy = s2;
            }
        }
        return true;
    }

    inline bool parse_css_transform_scale(StringSpan transform, double& outSx, double& outSy) noexcept
    {
        bool found = false;
        for (u32 i = 0; i + 5 <= transform.length; ++i) {
            if (i > 0) {
                const char prev = ascii_lower(transform.data[i - 1]);
                if ((prev >= 'a' && prev <= 'z') || prev == '-') continue;
            }
            if (i + 6 <= transform.length && cstr_equal_icase_n(transform.data + i, "scaleX", 6)) {
                u32 pos = i + 6;
                while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                if (pos < transform.length && transform.data[pos] == '(') {
                    ++pos;
                    u32 close = pos;
                    while (close < transform.length && transform.data[close] != ')') ++close;
                    if (close < transform.length) {
                        double val = 1.0;
                        if (parse_css_number_prefix({transform.data + pos, close - pos}, val)) {
                            outSx = val;
                            found = true;
                        }
                    }
                }
            } else if (i + 6 <= transform.length && cstr_equal_icase_n(transform.data + i, "scaleY", 6)) {
                u32 pos = i + 6;
                while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                if (pos < transform.length && transform.data[pos] == '(') {
                    ++pos;
                    u32 close = pos;
                    while (close < transform.length && transform.data[close] != ')') ++close;
                    if (close < transform.length) {
                        double val = 1.0;
                        if (parse_css_number_prefix({transform.data + pos, close - pos}, val)) {
                            outSy = val;
                            found = true;
                        }
                    }
                }
            } else if (cstr_equal_icase_n(transform.data + i, "scale", 5)) {
                const char nextC = (i + 5 < transform.length) ? ascii_lower(transform.data[i + 5]) : '\0';
                if (nextC != 'x' && nextC != 'y' && nextC != 'z' && nextC != '3') {
                    u32 pos = i + 5;
                    while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                    if (pos < transform.length && transform.data[pos] == '(') {
                        ++pos;
                        u32 close = pos;
                        while (close < transform.length && transform.data[close] != ')') ++close;
                        if (close < transform.length) {
                            StringSpan args = trim_span({transform.data + pos, close - pos});
                            double s1 = 1.0;
                            u32 c1 = 0;
                            if (parse_css_number_prefix(args, s1, &c1)) {
                                outSx = s1;
                                outSy = s1;
                                found = true;
                                u32 p2 = c1;
                                while (p2 < args.length && (is_ascii_space(args.data[p2]) || args.data[p2] == ',')) ++p2;
                                if (p2 < args.length) {
                                    double s2 = 1.0;
                                    if (parse_css_number_prefix({args.data + p2, args.length - p2}, s2)) {
                                        outSy = s2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return found;
    }

    inline bool parse_anchor_token(StringSpan arg, double& outAnchor) noexcept
    {
        arg = trim_span(arg);
        if (arg.empty()) return false;
        if (arg.data[arg.length - 1] == '%') {
            double pct = 0.0;
            if (parse_css_number_prefix({arg.data, arg.length - 1}, pct)) {
                outAnchor = -pct / 100.0;
                return true;
            }
        } else {
            double num = 0.0;
            if (parse_css_number_prefix(arg, num) && num == 0.0) {
                outAnchor = 0.0;
                return true;
            }
        }
        return false;
    }

    inline bool parse_translate_token(
        StringSpan arg, double stageW, double stageH,
        double& outAnchor, double& outPxOffset
    ) noexcept {
        arg = trim_span(arg);
        if (arg.empty()) return false;
        double num = 0.0;
        u32 consumed = 0;
        if (!parse_css_number_prefix(arg, num, &consumed)) return false;
        StringSpan unit = trim_span({arg.data + consumed, arg.length - consumed});
        if (unit.length == 1u && unit.data[0] == '%') {
            outAnchor = -num / 100.0;
            outPxOffset = 0.0;
            return true;
        }
        if (unit.empty() && num == 0.0) {
            outAnchor = 0.0;
            outPxOffset = 0.0;
            return true;
        }
        if (span_equals_icase_n(unit, "vw", 2)) {
            outPxOffset = num * (stageW / 100.0);
            return true;
        }
        if (span_equals_icase_n(unit, "vh", 2)) {
            outPxOffset = num * (stageH / 100.0);
            return true;
        }
        if (unit.empty() || span_equals_icase_n(unit, "px", 2)) {
            outPxOffset = num;
            return true;
        }
        return false;
    }

    inline bool parse_css_translate_property(
        StringSpan value, double& anchorX, double& anchorY,
        double* outTxPx = nullptr, double* outTyPx = nullptr,
        double stageW = 1920.0, double stageH = 1080.0
    ) noexcept {
        value = trim_span(value);
        if (value.empty()) return false;
        u32 firstEnd = 0;
        while (firstEnd < value.length && !is_ascii_space(value.data[firstEnd]) &&
               value.data[firstEnd] != ',') ++firstEnd;
        StringSpan tok1 = trim_span({value.data, firstEnd});
        bool found = false;
        double tx = outTxPx ? *outTxPx : 0.0;
        double ty = outTyPx ? *outTyPx : 0.0;
        if (outTxPx) {
            if (parse_translate_token(tok1, stageW, stageH, anchorX, tx)) found = true;
        } else if (parse_anchor_token(tok1, anchorX)) {
            found = true;
        }
        u32 secondStart = firstEnd;
        while (secondStart < value.length &&
               (is_ascii_space(value.data[secondStart]) || value.data[secondStart] == ','))
            ++secondStart;
        u32 secondEnd = secondStart;
        while (secondEnd < value.length && !is_ascii_space(value.data[secondEnd]) &&
               value.data[secondEnd] != ',') ++secondEnd;
        if (secondEnd > secondStart) {
            StringSpan tok2 = trim_span({value.data + secondStart, secondEnd - secondStart});
            if (outTyPx) {
                if (parse_translate_token(tok2, stageW, stageH, anchorY, ty)) found = true;
            } else if (parse_anchor_token(tok2, anchorY)) {
                found = true;
            }
        }
        if (outTxPx) *outTxPx = tx;
        if (outTyPx) *outTyPx = ty;
        return found;
    }

    inline bool parse_css_transform_translate(
        StringSpan transform, double& outAnchorX, double& outAnchorY,
        double* outTxPx = nullptr, double* outTyPx = nullptr,
        double stageW = 1920.0, double stageH = 1080.0
    ) noexcept {
        bool found = false;
        double tx = outTxPx ? *outTxPx : 0.0;
        double ty = outTyPx ? *outTyPx : 0.0;
        for (u32 i = 0; i + 9 <= transform.length; ++i) {
            if (i > 0) {
                const char prev = ascii_lower(transform.data[i - 1]);
                if ((prev >= 'a' && prev <= 'z') || prev == '-') continue;
            }
            if (i + 10 <= transform.length && cstr_equal_icase_n(transform.data + i, "translateX", 10)) {
                u32 pos = i + 10;
                while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                if (pos < transform.length && transform.data[pos] == '(') {
                    ++pos;
                    u32 close = pos;
                    while (close < transform.length && transform.data[close] != ')') ++close;
                    if (close < transform.length) {
                        StringSpan arg = trim_span({transform.data + pos, close - pos});
                        if (outTxPx) {
                            if (parse_translate_token(arg, stageW, stageH, outAnchorX, tx)) found = true;
                        } else if (parse_anchor_token(arg, outAnchorX)) {
                            found = true;
                        }
                    }
                }
            } else if (i + 10 <= transform.length && cstr_equal_icase_n(transform.data + i, "translateY", 10)) {
                u32 pos = i + 10;
                while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                if (pos < transform.length && transform.data[pos] == '(') {
                    ++pos;
                    u32 close = pos;
                    while (close < transform.length && transform.data[close] != ')') ++close;
                    if (close < transform.length) {
                        StringSpan arg = trim_span({transform.data + pos, close - pos});
                        if (outTyPx) {
                            if (parse_translate_token(arg, stageW, stageH, outAnchorY, ty)) found = true;
                        } else if (parse_anchor_token(arg, outAnchorY)) {
                            found = true;
                        }
                    }
                }
            } else if (cstr_equal_icase_n(transform.data + i, "translate", 9)) {
                const char nextC = (i + 9 < transform.length) ? ascii_lower(transform.data[i + 9]) : '\0';
                if (nextC != 'x' && nextC != 'y' && nextC != 'z' && nextC != '3') {
                    u32 pos = i + 9;
                    while (pos < transform.length && is_ascii_space(transform.data[pos])) ++pos;
                    if (pos < transform.length && transform.data[pos] == '(') {
                        ++pos;
                        u32 close = pos;
                        while (close < transform.length && transform.data[close] != ')') ++close;
                        if (close < transform.length) {
                            StringSpan args = trim_span({transform.data + pos, close - pos});
                            u32 firstEnd = 0;
                            while (firstEnd < args.length && !is_ascii_space(args.data[firstEnd]) && args.data[firstEnd] != ',') ++firstEnd;
                            StringSpan xArg = trim_span({args.data, firstEnd});
                            if (outTxPx) {
                                if (parse_translate_token(xArg, stageW, stageH, outAnchorX, tx)) found = true;
                            } else if (parse_anchor_token(xArg, outAnchorX)) {
                                found = true;
                            }
                            u32 secondStart = firstEnd;
                            while (secondStart < args.length && (is_ascii_space(args.data[secondStart]) || args.data[secondStart] == ',')) ++secondStart;
                            if (secondStart < args.length) {
                                StringSpan yArg = trim_span({args.data + secondStart, args.length - secondStart});
                                if (outTyPx) {
                                    if (parse_translate_token(yArg, stageW, stageH, outAnchorY, ty)) found = true;
                                } else if (parse_anchor_token(yArg, outAnchorY)) {
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (outTxPx) *outTxPx = tx;
        if (outTyPx) *outTyPx = ty;
        return found;
    }

    // ------------------------------------------------------------------------
    // 4. Unified SSOT CSS Color Level 4 Parser & RGBA Unpacking (0xAABBGGRR)
    //    Single source of truth for ALL color parsing (Text, Div, Path, Effects,
    //    Bloom, Timeline, Composite). Supports:
    //      - All 148 W3C CSS Color Level 4 named colors + "transparent" (O(1) switch)
    //      - Hex: #RGB, #RGBA, #RRGGBB, #RRGGBBAA
    //      - CSS4 rgb() / rgba() (comma & space/slash syntax, % or 0..255)
    //      - CSS4 hsl() / hsla() (deg/rad/grad/turn, comma & space/slash syntax)
    //    Returns { rgba, ok } — NEVER silently swallows invalid syntax!
    // ------------------------------------------------------------------------
    struct ColorParseResult
    {
        u32    rgba;  // 0xAABBGGRR (matches GPU little-endian & ColorRGBA::from_packed)
        double alpha; // Exact unquantized alpha [0.0 .. 1.0] (for high-precision composite blending)
        bool   ok;
    };

    [[nodiscard]] constexpr u32 pack_rgba8(u32 r, u32 g, u32 b, u32 a = 255u) noexcept
    {
        return ((a & 0xFFu) << 24) | ((b & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (r & 0xFFu);
    }

    [[nodiscard]] constexpr u32 pack_rgb24_opaque(u32 rgb24) noexcept
    {
        return pack_rgba8((rgb24 >> 16) & 0xFFu, (rgb24 >> 8) & 0xFFu, rgb24 & 0xFFu, 255u);
    }

    [[nodiscard]] constexpr u32 fnv1a_32_lower_cstr(const char* s) noexcept
    {
        u32 h = 2166136261u;
        for (; s && *s; ++s) {
            h ^= static_cast<u8>(ascii_lower(*s));
            h *= 16777619u;
        }
        return h;
    }

    [[nodiscard]] constexpr u32 fnv1a_32_lower_span(StringSpan s) noexcept
    {
        u32 h = 2166136261u;
        for (u32 i = 0u; i < s.length; ++i) {
            h ^= static_cast<u8>(ascii_lower(s.data[i]));
            h *= 16777619u;
        }
        return h;
    }

    template <usize N>
    [[nodiscard]] constexpr bool span_iequals_lit(StringSpan s, const char (&lit)[N]) noexcept
    {
        if (s.length != static_cast<u32>(N - 1u)) return false;
        for (u32 i = 0u; i < static_cast<u32>(N - 1u); ++i) {
            if (ascii_lower(s.data[i]) != lit[i]) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr ColorParseResult lookup_css_named_color(StringSpan s) noexcept
    {
        if (s.empty() || s.length > 20u) return {0u, 0.0, false};
        const u32 h = fnv1a_32_lower_span(s);
#define SC_CSS_COL(name, rgb24) \
        case fnv1a_32_lower_cstr(name): \
            return span_iequals_lit(s, name) ? ColorParseResult{pack_rgb24_opaque(rgb24), 1.0, true} : ColorParseResult{0u, 0.0, false}
        switch (h) {
            case fnv1a_32_lower_cstr("transparent"):
                return span_iequals_lit(s, "transparent") ? ColorParseResult{0u, 0.0, true} : ColorParseResult{0u, 0.0, false};
            SC_CSS_COL("aliceblue",            0xF0F8FFu);
            SC_CSS_COL("antiquewhite",         0xFAEBD7u);
            SC_CSS_COL("aqua",                 0x00FFFFu);
            SC_CSS_COL("aquamarine",           0x7FFFD4u);
            SC_CSS_COL("azure",                0xF0FFFFu);
            SC_CSS_COL("beige",                0xF5F5DCu);
            SC_CSS_COL("bisque",               0xFFE4C4u);
            SC_CSS_COL("black",                0x000000u);
            SC_CSS_COL("blanchedalmond",       0xFFEBCDu);
            SC_CSS_COL("blue",                 0x0000FFu);
            SC_CSS_COL("blueviolet",           0x8A2BE2u);
            SC_CSS_COL("brown",                0xA52A2Au);
            SC_CSS_COL("burlywood",            0xDEB887u);
            SC_CSS_COL("cadetblue",            0x5F9EA0u);
            SC_CSS_COL("chartreuse",           0x7FFF00u);
            SC_CSS_COL("chocolate",            0xD2691Eu);
            SC_CSS_COL("coral",                0xFF7F50u);
            SC_CSS_COL("cornflowerblue",       0x6495EDu);
            SC_CSS_COL("cornsilk",             0xFFF8DCu);
            SC_CSS_COL("crimson",              0xDC143Cu);
            SC_CSS_COL("cyan",                 0x00FFFFu);
            SC_CSS_COL("darkblue",             0x00008Bu);
            SC_CSS_COL("darkcyan",             0x008B8Bu);
            SC_CSS_COL("darkgoldenrod",        0xB8860Bu);
            SC_CSS_COL("darkgray",             0xA9A9A9u);
            SC_CSS_COL("darkgreen",            0x006400u);
            SC_CSS_COL("darkgrey",             0xA9A9A9u);
            SC_CSS_COL("darkkhaki",            0xBDB76Bu);
            SC_CSS_COL("darkmagenta",          0x8B008Bu);
            SC_CSS_COL("darkolivegreen",       0x556B2Fu);
            SC_CSS_COL("darkorange",           0xFF8C00u);
            SC_CSS_COL("darkorchid",           0x9932CCu);
            SC_CSS_COL("darkred",              0x8B0000u);
            SC_CSS_COL("darksalmon",           0xE9967Au);
            SC_CSS_COL("darkseagreen",         0x8FBC8Fu);
            SC_CSS_COL("darkslateblue",        0x483D8Bu);
            SC_CSS_COL("darkslategray",        0x2F4F4Fu);
            SC_CSS_COL("darkslategrey",        0x2F4F4Fu);
            SC_CSS_COL("darkturquoise",        0x00CED1u);
            SC_CSS_COL("darkviolet",           0x9400D3u);
            SC_CSS_COL("deeppink",             0xFF1493u);
            SC_CSS_COL("deepskyblue",          0x00BFFFu);
            SC_CSS_COL("dimgray",              0x696969u);
            SC_CSS_COL("dimgrey",              0x696969u);
            SC_CSS_COL("dodgerblue",           0x1E90FFu);
            SC_CSS_COL("firebrick",            0xB22222u);
            SC_CSS_COL("floralwhite",          0xFFFAF0u);
            SC_CSS_COL("forestgreen",          0x228B22u);
            SC_CSS_COL("fuchsia",              0xFF00FFu);
            SC_CSS_COL("gainsboro",            0xDCDCDCu);
            SC_CSS_COL("ghostwhite",           0xF8F8FFu);
            SC_CSS_COL("gold",                 0xFFD700u);
            SC_CSS_COL("goldenrod",            0xDAA520u);
            SC_CSS_COL("gray",                 0x808080u);
            SC_CSS_COL("green",                0x008000u);
            SC_CSS_COL("greenyellow",          0xADFF2Fu);
            SC_CSS_COL("grey",                 0x808080u);
            SC_CSS_COL("honeydew",             0xF0FFF0u);
            SC_CSS_COL("hotpink",              0xFF69B4u);
            SC_CSS_COL("indianred",            0xCD5C5Cu);
            SC_CSS_COL("indigo",               0x4B0082u);
            SC_CSS_COL("ivory",                0xFFFFF0u);
            SC_CSS_COL("khaki",                0xF0E68Cu);
            SC_CSS_COL("lavender",             0xE6E6FAu);
            SC_CSS_COL("lavenderblush",        0xFFF0F5u);
            SC_CSS_COL("lawngreen",            0x7CFC00u);
            SC_CSS_COL("lemonchiffon",         0xFFFACDu);
            SC_CSS_COL("lightblue",            0xADD8E6u);
            SC_CSS_COL("lightcoral",           0xF08080u);
            SC_CSS_COL("lightcyan",            0xE0FFFFu);
            SC_CSS_COL("lightgoldenrodyellow", 0xFAFAD2u);
            SC_CSS_COL("lightgray",            0xD3D3D3u);
            SC_CSS_COL("lightgreen",           0x90EE90u);
            SC_CSS_COL("lightgrey",            0xD3D3D3u);
            SC_CSS_COL("lightpink",            0xFFB6C1u);
            SC_CSS_COL("lightsalmon",          0xFFA07Au);
            SC_CSS_COL("lightseagreen",        0x20B2AAu);
            SC_CSS_COL("lightskyblue",         0x87CEFAu);
            SC_CSS_COL("lightslategray",       0x778899u);
            SC_CSS_COL("lightslategrey",       0x778899u);
            SC_CSS_COL("lightsteelblue",       0xB0C4DEu);
            SC_CSS_COL("lightyellow",          0xFFFFE0u);
            SC_CSS_COL("lime",                 0x00FF00u);
            SC_CSS_COL("limegreen",            0x32CD32u);
            SC_CSS_COL("linen",                0xFAF0E6u);
            SC_CSS_COL("magenta",              0xFF00FFu);
            SC_CSS_COL("maroon",               0x800000u);
            SC_CSS_COL("mediumaquamarine",     0x66CDAAu);
            SC_CSS_COL("mediumblue",           0x0000CDu);
            SC_CSS_COL("mediumorchid",         0xBA55D3u);
            SC_CSS_COL("mediumpurple",         0x9370DBu);
            SC_CSS_COL("mediumseagreen",       0x3CB371u);
            SC_CSS_COL("mediumslateblue",      0x7B68EEu);
            SC_CSS_COL("mediumspringgreen",    0x00FA9Au);
            SC_CSS_COL("mediumturquoise",      0x48D1CCu);
            SC_CSS_COL("mediumvioletred",      0xC71585u);
            SC_CSS_COL("midnightblue",         0x191970u);
            SC_CSS_COL("mintcream",            0xF5FFFAu);
            SC_CSS_COL("mistyrose",            0xFFE4E1u);
            SC_CSS_COL("moccasin",             0xFFE4B5u);
            SC_CSS_COL("navajowhite",          0xFFDEADu);
            SC_CSS_COL("navy",                 0x000080u);
            SC_CSS_COL("oldlace",              0xFDF5E6u);
            SC_CSS_COL("olive",                0x808000u);
            SC_CSS_COL("olivedrab",            0x6B8E23u);
            SC_CSS_COL("orange",               0xFFA500u);
            SC_CSS_COL("orangered",            0xFF4500u);
            SC_CSS_COL("orchid",               0xDA70D6u);
            SC_CSS_COL("palegoldenrod",        0xEEE8AAu);
            SC_CSS_COL("palegreen",            0x98FB98u);
            SC_CSS_COL("paleturquoise",        0xAFEEEEu);
            SC_CSS_COL("palevioletred",        0xDB7093u);
            SC_CSS_COL("papayawhip",           0xFFEFD5u);
            SC_CSS_COL("peachpuff",            0xFFDAB9u);
            SC_CSS_COL("peru",                 0xCD853Fu);
            SC_CSS_COL("pink",                 0xFFC0CBu);
            SC_CSS_COL("plum",                 0xDDA0DDu);
            SC_CSS_COL("powderblue",           0xB0E0E6u);
            SC_CSS_COL("purple",               0x800080u);
            SC_CSS_COL("rebeccapurple",        0x663399u);
            SC_CSS_COL("red",                  0xFF0000u);
            SC_CSS_COL("rosybrown",            0xBC8F8Fu);
            SC_CSS_COL("royalblue",            0x4169E1u);
            SC_CSS_COL("saddlebrown",          0x8B4513u);
            SC_CSS_COL("salmon",               0xFA8072u);
            SC_CSS_COL("sandybrown",           0xF4A460u);
            SC_CSS_COL("seagreen",             0x2E8B57u);
            SC_CSS_COL("seashell",             0xFFF5EEu);
            SC_CSS_COL("sienna",               0xA0522Du);
            SC_CSS_COL("silver",               0xC0C0C0u);
            SC_CSS_COL("skyblue",              0x87CEEBu);
            SC_CSS_COL("slateblue",            0x6A5ACDu);
            SC_CSS_COL("slategray",            0x708090u);
            SC_CSS_COL("slategrey",            0x708090u);
            SC_CSS_COL("snow",                 0xFFFAFAu);
            SC_CSS_COL("springgreen",          0x00FF7Fu);
            SC_CSS_COL("steelblue",            0x4682B4u);
            SC_CSS_COL("tan",                  0xD2B48Cu);
            SC_CSS_COL("teal",                 0x008080u);
            SC_CSS_COL("thistle",              0xD8BFD8u);
            SC_CSS_COL("tomato",               0xFF6347u);
            SC_CSS_COL("turquoise",            0x40E0D0u);
            SC_CSS_COL("violet",               0xEE82EEu);
            SC_CSS_COL("wheat",                0xF5DEB3u);
            SC_CSS_COL("white",                0xFFFFFFu);
            SC_CSS_COL("whitesmoke",           0xF5F5F5u);
            SC_CSS_COL("yellow",               0xFFFF00u);
            SC_CSS_COL("yellowgreen",          0x9ACD32u);
            default:
                return {0u, 0.0, false};
        }
#undef SC_CSS_COL
    }

    [[nodiscard]] constexpr u32 clamp_u8_f64(double v) noexcept
    {
        if (v <= 0.0) return 0u;
        if (v >= 255.0) return 255u;
        return static_cast<u32>(v + 0.5);
    }

    [[nodiscard]] inline ColorParseResult parse_css_color(StringSpan raw) noexcept
    {
        const StringSpan s = trim_span(raw);
        if (s.empty()) return {0u, 0.0, false};

        // 1. Hex: #RGB, #RGBA, #RRGGBB, #RRGGBBAA
        if (s.data[0] == '#') {
            const u32 hexLen = s.length - 1u;
            const char* h = s.data + 1;
            if (hexLen == 3u || hexLen == 4u) {
                const i32 r = hex_nibble(h[0]);
                const i32 g = hex_nibble(h[1]);
                const i32 b = hex_nibble(h[2]);
                const i32 a = (hexLen == 4u) ? hex_nibble(h[3]) : 15;
                if (r < 0 || g < 0 || b < 0 || a < 0) return {0u, 0.0, false};
                const u32 a8 = static_cast<u32>(a * 17);
                return {pack_rgba8(static_cast<u32>(r * 17), static_cast<u32>(g * 17),
                                   static_cast<u32>(b * 17), a8),
                        (hexLen == 4u) ? (static_cast<double>(a8) / 255.0) : 1.0,
                        true};
            }
            if (hexLen == 6u || hexLen == 8u) {
                u32 ch[4] = {0u, 0u, 0u, 255u};
                const u32 cnt = (hexLen == 8u) ? 4u : 3u;
                for (u32 i = 0u; i < cnt; ++i) {
                    const i32 hi = hex_nibble(h[i * 2u]);
                    const i32 lo = hex_nibble(h[i * 2u + 1u]);
                    if (hi < 0 || lo < 0) return {0u, 0.0, false};
                    ch[i] = static_cast<u32>((hi << 4) | lo);
                }
                return {pack_rgba8(ch[0], ch[1], ch[2], ch[3]),
                        (hexLen == 8u) ? (static_cast<double>(ch[3]) / 255.0) : 1.0,
                        true};
            }
            return {0u, 0.0, false};
        }

        // 2. Functional rgb()/rgba() and hsl()/hsla() (CSS Color Level 4: comma OR space/slash syntax)
        u32 parenPos = 0u;
        while (parenPos < s.length && s.data[parenPos] != '(') ++parenPos;
        if (parenPos < s.length && s.data[s.length - 1u] == ')') {
            const StringSpan fnName = trim_span({s.data, parenPos});
            const bool isRgb = span_iequals_lit(fnName, "rgb") || span_iequals_lit(fnName, "rgba");
            const bool isHsl = !isRgb && (span_iequals_lit(fnName, "hsl") || span_iequals_lit(fnName, "hsla"));
            if (!isRgb && !isHsl) return {0u, 0.0, false};

            const StringSpan inner = trim_span({s.data + parenPos + 1u, s.length - parenPos - 2u});
            if (inner.empty()) return {0u, 0.0, false};

            u32 pos = 0u;
            const auto skipWs = [&]() noexcept {
                while (pos < inner.length && is_ascii_space(inner.data[pos])) ++pos;
            };
            const auto readToken = [&](StringSpan& outTok) noexcept -> bool {
                skipWs();
                if (pos >= inner.length) return false;
                const u32 st = pos;
                while (pos < inner.length && !is_ascii_space(inner.data[pos]) &&
                       inner.data[pos] != ',' && inner.data[pos] != '/') {
                    ++pos;
                }
                if (pos == st) return false;
                outTok = {inner.data + st, pos - st};
                return true;
            };

            StringSpan toks[4]{};
            bool usedComma = false;
            bool usedSlash = false;
            u32 tokCount = 0u;

            for (u32 i = 0u; i < 3u; ++i) {
                if (!readToken(toks[i])) return {0u, 0.0, false};
                ++tokCount;
                skipWs();
                if (i < 2u) {
                    if (pos < inner.length && inner.data[pos] == ',') {
                        if (i == 1u && !usedComma) return {0u, 0.0, false};
                        usedComma = true;
                        ++pos;
                    } else if (usedComma) {
                        return {0u, 0.0, false};
                    }
                }
            }
            skipWs();
            if (pos < inner.length) {
                if (inner.data[pos] == ',') {
                    if (!usedComma) return {0u, 0.0, false};
                    ++pos;
                } else if (inner.data[pos] == '/') {
                    if (usedComma) return {0u, 0.0, false};
                    usedSlash = true;
                    ++pos;
                } else {
                    return {0u, 0.0, false};
                }
                if (!readToken(toks[3])) return {0u, 0.0, false};
                ++tokCount;
                skipWs();
                if (pos != inner.length) return {0u, 0.0, false};
            }
            (void)usedSlash;

            const auto parseNumUnit = [](StringSpan tok, double& outVal, StringSpan& outUnit) noexcept -> bool {
                u32 consumed = 0u;
                if (!parse_css_number_prefix(tok, outVal, &consumed)) return false;
                outUnit = trim_span({tok.data + consumed, tok.length - consumed});
                return true;
            };

            double alphaNorm = 1.0;
            u32 alpha8 = 255u;
            if (tokCount == 4u) {
                double aVal = 1.0;
                StringSpan aUnit{};
                if (!parseNumUnit(toks[3], aVal, aUnit)) return {0u, 0.0, false};
                if (aUnit.length == 1u && aUnit.data[0] == '%') {
                    alphaNorm = (aVal <= 0.0) ? 0.0 : ((aVal >= 100.0) ? 1.0 : (aVal * 0.01));
                } else if (aUnit.empty()) {
                    alphaNorm = (aVal <= 0.0) ? 0.0 : ((aVal >= 1.0) ? 1.0 : aVal);
                } else {
                    return {0u, 0.0, false};
                }
                alpha8 = clamp_u8_f64(alphaNorm * 255.0);
            }

            if (isRgb) {
                u32 ch[3]{};
                for (u32 i = 0u; i < 3u; ++i) {
                    double v = 0.0;
                    StringSpan u{};
                    if (!parseNumUnit(toks[i], v, u)) return {0u, 0.0, false};
                    if (u.length == 1u && u.data[0] == '%') {
                        ch[i] = clamp_u8_f64((v * 0.01) * 255.0);
                    } else if (u.empty()) {
                        ch[i] = clamp_u8_f64(v);
                    } else {
                        return {0u, 0.0, false};
                    }
                }
                return {pack_rgba8(ch[0], ch[1], ch[2], alpha8), alphaNorm, true};
            }

            // hsl()/hsla()
            double hVal = 0.0, sVal = 0.0, lVal = 0.0;
            StringSpan hU{}, sU{}, lU{};
            if (!parseNumUnit(toks[0], hVal, hU) ||
                !parseNumUnit(toks[1], sVal, sU) ||
                !parseNumUnit(toks[2], lVal, lU)) {
                return {0u, 0.0, false};
            }
            double hDeg = hVal;
            if (hU.empty() || span_iequals_lit(hU, "deg")) {
                hDeg = hVal;
            } else if (span_iequals_lit(hU, "rad")) {
                hDeg = hVal * (180.0 / PI_F64);
            } else if (span_iequals_lit(hU, "grad")) {
                hDeg = hVal * 0.9;
            } else if (span_iequals_lit(hU, "turn")) {
                hDeg = hVal * 360.0;
            } else {
                return {0u, 0.0, false};
            }
            if (!(sU.empty() || (sU.length == 1u && sU.data[0] == '%'))) return {0u, 0.0, false};
            if (!(lU.empty() || (lU.length == 1u && lU.data[0] == '%'))) return {0u, 0.0, false};
            hDeg -= __builtin_floor(hDeg / 360.0) * 360.0;
            if (hDeg < 0.0 || hDeg >= 360.0) hDeg = 0.0;
            const double sat = (sVal <= 0.0) ? 0.0 : ((sVal >= 100.0) ? 1.0 : (sVal * 0.01));
            const double lig = (lVal <= 0.0) ? 0.0 : ((lVal >= 100.0) ? 1.0 : (lVal * 0.01));
            const double abs2l1 = (2.0 * lig - 1.0 < 0.0) ? -(2.0 * lig - 1.0) : (2.0 * lig - 1.0);
            const double c = (1.0 - abs2l1) * sat;
            const double hp = hDeg / 60.0;
            const double mod2 = hp - __builtin_floor(hp * 0.5) * 2.0;
            const double xDiff = mod2 - 1.0;
            const double x = c * (1.0 - ((xDiff < 0.0) ? -xDiff : xDiff));
            const double m = lig - c * 0.5;
            double r1 = 0.0, g1 = 0.0, b1 = 0.0;
            if (hp < 1.0)      { r1 = c; g1 = x; b1 = 0.0; }
            else if (hp < 2.0) { r1 = x; g1 = c; b1 = 0.0; }
            else if (hp < 3.0) { r1 = 0.0; g1 = c; b1 = x; }
            else if (hp < 4.0) { r1 = 0.0; g1 = x; b1 = c; }
            else if (hp < 5.0) { r1 = x; g1 = 0.0; b1 = c; }
            else               { r1 = c; g1 = 0.0; b1 = x; }
            return {pack_rgba8(clamp_u8_f64((r1 + m) * 255.0),
                               clamp_u8_f64((g1 + m) * 255.0),
                               clamp_u8_f64((b1 + m) * 255.0),
                               alpha8),
                    alphaNorm, true};
        }

        // 3. All 148 W3C CSS Color Level 4 Named Colors + "transparent"
        return lookup_css_named_color(s);
    }

    constexpr void unpack_rgba_f32(u32 rgba, float& r, float& g, float& b, float& a) noexcept
    {
        r = static_cast<float>(rgba & 0xFFu) * INV_255_F32;
        g = static_cast<float>((rgba >> 8) & 0xFFu) * INV_255_F32;
        b = static_cast<float>((rgba >> 16) & 0xFFu) * INV_255_F32;
        a = static_cast<float>((rgba >> 24) & 0xFFu) * INV_255_F32;
    }

    constexpr void unpack_rgba_f64(u32 rgba, double& r, double& g, double& b, double& a) noexcept
    {
        r = static_cast<double>(rgba & 0xFFu) * INV_255_F64;
        g = static_cast<double>((rgba >> 8) & 0xFFu) * INV_255_F64;
        b = static_cast<double>((rgba >> 16) & 0xFFu) * INV_255_F64;
        a = static_cast<double>((rgba >> 24) & 0xFFu) * INV_255_F64;
    }

    // ------------------------------------------------------------------------
    // 4b. Cold-Path JSON Color Diagnostic Gate (SSOT — Zero Silent Swallows)
    //     All JSON color validation executes ONCE in the Cold Path. Any invalid
    //     CSS color string is recorded directly into JsonColorDiag and surfaced
    //     to the JSON editor / status bar instead of silently falling back.
    // ------------------------------------------------------------------------
    struct JsonColorDiag
    {
        static constexpr u32 CAPACITY = 512u;
        char message[CAPACITY]{};
        u32  length = 0u;
        u32  count  = 0u;

        void clear() noexcept
        {
            message[0] = '\0';
            length = 0u;
            count  = 0u;
        }

        void append_formatted(const char* line, u32 lineLen) noexcept
        {
            if (lineLen == 0u) return;
            std::fprintf(stderr, "%s\n", line);
            if (length + 1u >= CAPACITY) return;
            if (length > 0u) {
                if (length + 3u >= CAPACITY) return;
                message[length++] = ' ';
                message[length++] = '|';
                message[length++] = ' ';
            }
            const u32 avail = (CAPACITY - 1u) - length;
            const u32 copyLen = (lineLen < avail) ? lineLen : avail;
            std::memcpy(message + length, line, copyLen);
            length += copyLen;
            message[length] = '\0';
        }

        void report_invalid(const char* field, StringSpan raw) noexcept
        {
            ++count;
            const char* f = (field && field[0]) ? field : "color";
            char tmp[CAPACITY]{};
            const int n = std::snprintf(
                tmp, CAPACITY,
                "[JSON Color Error] Mau khong hop le '%.*s' tai truong '%s'",
                static_cast<int>(raw.length), raw.data, f
            );
            if (n > 0) {
                append_formatted(tmp, static_cast<u32>(n) < CAPACITY ? static_cast<u32>(n) : (CAPACITY - 1u));
            }
        }

        void report_error(const char* tag, const char* field, StringSpan raw) noexcept
        {
            ++count;
            const char* t = (tag && tag[0]) ? tag : "JSON Error";
            const char* f = (field && field[0]) ? field : "field";
            char tmp[CAPACITY]{};
            const int n = std::snprintf(
                tmp, CAPACITY,
                "[%s] Gia tri khong hop le '%.*s' tai truong '%s'",
                t, static_cast<int>(raw.length), raw.data, f
            );
            if (n > 0) {
                append_formatted(tmp, static_cast<u32>(n) < CAPACITY ? static_cast<u32>(n) : (CAPACITY - 1u));
            }
        }

        static JsonColorDiag& instance() noexcept
        {
            static JsonColorDiag diag{};
            return diag;
        }
    };

    [[nodiscard]] inline u32 parse_cold_json_color(
        StringSpan raw, const char* field, u32 defaultRgba
    ) noexcept {
        const StringSpan trimmed = trim_span(raw);
        if (trimmed.empty()) return defaultRgba;
        const ColorParseResult parsed = parse_css_color(trimmed);
        if (parsed.ok) return parsed.rgba;
        JsonColorDiag::instance().report_invalid(field, trimmed);
        return defaultRgba;
    }

    template <bool ToLinear = false>
    inline bool parse_cold_json_color_f32(
        StringSpan raw, const char* field, float outRgba[4]
    ) noexcept {
        const StringSpan trimmed = trim_span(raw);
        if (trimmed.empty()) return false;
        const ColorParseResult parsed = parse_css_color(trimmed);
        if (!parsed.ok) {
            JsonColorDiag::instance().report_invalid(field, trimmed);
            return false;
        }
        unpack_rgba_f32(parsed.rgba, outRgba[0], outRgba[1], outRgba[2], outRgba[3]);
        if constexpr (ToLinear) {
            for (u32 c = 0u; c < 3u; ++c) {
                const double srgb = static_cast<double>(outRgba[c]);
                outRgba[c] = static_cast<float>(
                    srgb <= 0.04045
                        ? (srgb / 12.92)
                        : std::pow((srgb + 0.055) / 1.055, 2.4)
                );
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // 5. Unified UTF-8 & Vietnamese/Latin Extended Unicode Case Folding
    // ------------------------------------------------------------------------
    constexpr void utf8_lead_byte_info(u8 b0, u32& outByteCount, u32& outUtf16Units) noexcept
    {
        if ((b0 & 0xF8u) == 0xF0u) {
            outByteCount = 4u;
            outUtf16Units = 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            outByteCount = 3u;
            outUtf16Units = 1u;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            outByteCount = 2u;
            outUtf16Units = 1u;
        } else {
            outByteCount = 1u;
            outUtf16Units = 1u;
        }
    }

    inline u32 utf8_decode_next(const char*& p, const char* end) noexcept
    {
        const u8 b0 = static_cast<u8>(*p++);
        if (b0 < 0x80u) return b0;
        if ((b0 & 0xE0u) == 0xC0u && p < end) {
            const u32 b1 = static_cast<u8>(*p++) & 0x3Fu;
            return ((b0 & 0x1Fu) << 6) | b1;
        }
        if ((b0 & 0xF0u) == 0xE0u && p + 1 < end) {
            const u32 b1 = static_cast<u8>(*p++) & 0x3Fu;
            const u32 b2 = static_cast<u8>(*p++) & 0x3Fu;
            return ((b0 & 0x0Fu) << 12) | (b1 << 6) | b2;
        }
        if ((b0 & 0xF8u) == 0xF0u && p + 2 < end) {
            const u32 b1 = static_cast<u8>(*p++) & 0x3Fu;
            const u32 b2 = static_cast<u8>(*p++) & 0x3Fu;
            const u32 b3 = static_cast<u8>(*p++) & 0x3Fu;
            return ((b0 & 0x07u) << 18) | (b1 << 12) | (b2 << 6) | b3;
        }
        return 0xFFFDu;
    }

    inline u32 utf8_encode_cp(u32 cp, char* out) noexcept
    {
        if (cp < 0x80u) {
            out[0] = static_cast<char>(cp);
            return 1u;
        }
        if (cp < 0x800u) {
            out[0] = static_cast<char>(0xC0u | (cp >> 6));
            out[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
            return 2u;
        }
        if (cp < 0x10000u) {
            out[0] = static_cast<char>(0xE0u | (cp >> 12));
            out[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
            out[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
            return 3u;
        }
        out[0] = static_cast<char>(0xF0u | (cp >> 18));
        out[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 4u;
    }

    template <TextTransformMode Mode>
    [[nodiscard]] constexpr u32 transform_unicode_case(u32 cp) noexcept
    {
        if constexpr (Mode == TextTransformMode::Uppercase) {
            if (cp >= 'a' && cp <= 'z') return cp - 32u;
            if (cp >= 0x00E0u && cp <= 0x00FEu && cp != 0x00F7u) return cp - 32u;
            if (cp == 0x00FFu) return 0x0178u;
            if (cp >= 0x0100u && cp <= 0x0177u) {
                if (cp == 0x0131u) return 'I';
                return (cp & 1u) ? (cp - 1u) : cp;
            }
            if (cp == 0x01A1u || cp == 0x01B0u) return cp - 1u;
            if (cp >= 0x1E00u && cp <= 0x1EFFu) return (cp & 1u) ? (cp - 1u) : cp;
            return cp;
        } else if constexpr (Mode == TextTransformMode::Lowercase) {
            if (cp >= 'A' && cp <= 'Z') return cp + 32u;
            if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) return cp + 32u;
            if (cp == 0x0178u) return 0x00FFu;
            if (cp >= 0x0100u && cp <= 0x0177u) {
                if (cp == 0x0130u) return 'i';
                return ((cp & 1u) == 0u) ? (cp + 1u) : cp;
            }
            if (cp == 0x01A0u || cp == 0x01AFu) return cp + 1u;
            if (cp >= 0x1E00u && cp <= 0x1EFFu) return ((cp & 1u) == 0u) ? (cp + 1u) : cp;
            return cp;
        } else {
            return cp;
        }
    }
} // namespace stockcut
