// ============================================================================
// CoreEngine - Vector 2D Path Types & Architecture (Stockfish DOD)
// ----------------------------------------------------------------------------
// [STOCKFISH DATA-STRUCTURE-CENTRIC & 2D VECTOR SPECIFICATION]:
// - Thiết kế phân tầng hỗ trợ nguyên mẫu đồ họa vector 2D (<Path>) chuẩn CSS/SVG.
// - Hoàn toàn độc lập, div làm container cha chứa các path.
// - 100% Zero-Allocation trong vòng lặp runtime 60 FPS, căn lề 64 bytes L1 Cache.
// - Không sử dụng {} trên khai báo mảng để triệt tiêu áp lực memset.
// ============================================================================
#pragma once
#include "../core/types.h"
#include "../core/memory.h"
#include <algorithm>
#include <cstring>
#include <cmath>

namespace stockcut {
namespace path {

// ----------------------------------------------------------------------------
// 1. CÁC HẰNG SỐ & ENUM CHUẨN CSS / SVG CHO VECTOR PATH
// ----------------------------------------------------------------------------
enum class PathFillRule : u8 {
    NonZero = 0,
    EvenOdd = 1
};

enum class PathLineCap : u8 {
    Butt   = 0,
    Round  = 1,
    Square = 2
};

enum class PathLineJoin : u8 {
    Miter = 0,
    Round = 1,
    Bevel = 2
};

constexpr usize MAX_PATH_STRING_CAP = 512;

// ----------------------------------------------------------------------------
// 2. PathArena: Bộ Đệm Chuỗi Lệnh SVG d Contiguous (Zero Allocation)
// ----------------------------------------------------------------------------
class alignas(64) PathArena {
public:
    AlignedPtr<char[]> stringsPtr;
    MultiArray<u16[], MAX_TIMELINE_SLOTS> lengths;
    u32 slotCap_ = 0u;

    [[gnu::noinline]] void ensure_slot_capacity(u32 needed) noexcept {
        if (needed <= slotCap_ && stringsPtr) return;
        u32 newCap = (slotCap_ > 0u) ? slotCap_ : static_cast<u32>(MAX_TIMELINE_SLOTS);
        while (newCap < needed) newCap <<= 1u;
        newCap = (newCap + 63u) & ~63u;
        AlignedPtr<char[]> next = make_unique_aligned_uninit<char[]>(static_cast<usize>(newCap) * MAX_PATH_STRING_CAP);
        if (stringsPtr && slotCap_ > 0u) {
            std::memcpy(next.get(), stringsPtr.get(), static_cast<usize>(slotCap_) * MAX_PATH_STRING_CAP);
        }
        std::memset(next.get() + static_cast<usize>(slotCap_) * MAX_PATH_STRING_CAP, 0,
                    static_cast<usize>(newCap - slotCap_) * MAX_PATH_STRING_CAP);
        stringsPtr = std::move(next);
        lengths.ensure_zeroed(newCap);
        slotCap_ = newCap;
    }

    inline char* slot_buf(u32 slot) noexcept {
        if (slot >= slotCap_ || !stringsPtr) [[unlikely]] ensure_slot_capacity(slot + 1u);
        return stringsPtr.get() + static_cast<usize>(slot) * MAX_PATH_STRING_CAP;
    }

    static PathArena& instance() noexcept {
        static PathArena s_arena;
        return s_arena;
    }

    inline void set_path(u32 slot, const char* str, usize len) noexcept {
        const usize copyLen = std::min(len, static_cast<usize>(MAX_PATH_STRING_CAP - 1));
        char* dst = slot_buf(slot);
        std::memcpy(dst, str, copyLen);
        dst[copyLen] = '\0';
        lengths[slot] = static_cast<u16>(copyLen);
    }

    [[nodiscard]] inline const char* get_path(u32 slot) const noexcept {
        if (!stringsPtr || slot >= slotCap_) return "";
        return stringsPtr.get() + static_cast<usize>(slot) * MAX_PATH_STRING_CAP;
    }

    [[nodiscard]] inline u16 get_length(u32 slot) const noexcept {
        return (slot < lengths.capacity()) ? lengths[slot] : 0u;
    }

    inline void clear_slot(u32 slot) noexcept {
        if (stringsPtr && slot < slotCap_) stringsPtr.get()[static_cast<usize>(slot) * MAX_PATH_STRING_CAP] = '\0';
        if (slot < lengths.capacity()) lengths[slot] = 0u;
    }

    inline void reset() noexcept {
        for (u32 i = 0u; i < slotCap_; ++i) {
            if (stringsPtr) stringsPtr.get()[static_cast<usize>(i) * MAX_PATH_STRING_CAP] = '\0';
        }
        lengths.clear();
    }
};

// ----------------------------------------------------------------------------
// 4. PathBounds: Spec-Compliant Zero-Allocation SVG Path Bounds & ViewBox Parser
//    - Handles all 20 SVG commands (M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z)
//    - Exact analytical extrema for Quadratic & Cubic Bezier curves
//    - Exact compact arc flag parsing (0/1 without separators)
// ----------------------------------------------------------------------------
struct PathBounds {
    static inline void skip_sep(const char* s, usize len, usize& idx) noexcept {
        while (idx < len) {
            const char c = s[idx];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') ++idx;
            else break;
        }
    }

    static inline bool is_cmd_letter(char c) noexcept {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }

    static inline bool read_num(const char* s, usize len, usize& idx, float& out) noexcept {
        skip_sep(s, len, idx);
        if (idx >= len || s[idx] == '\0' || is_cmd_letter(s[idx])) return false;
        char* endPtr = nullptr;
        const float v = std::strtof(s + idx, &endPtr);
        if (endPtr == s + idx) return false;
        idx = static_cast<usize>(endPtr - s);
        out = v;
        return true;
    }

    static inline bool read_flag(const char* s, usize len, usize& idx, int& out) noexcept {
        skip_sep(s, len, idx);
        if (idx >= len) return false;
        if (s[idx] == '0' || s[idx] == '1') {
            out = s[idx] - '0';
            ++idx;
            return true;
        }
        return false;
    }

    static inline void expand_quad_1d(float p0, float p1, float p2, float& lo, float& hi) noexcept {
        lo = std::min(lo, std::min(p0, p2));
        hi = std::max(hi, std::max(p0, p2));
        const float denom = p0 - 2.0f * p1 + p2;
        if (std::fabs(denom) > 1e-6f) {
            const float t = (p0 - p1) / denom;
            if (t > 0.0f && t < 1.0f) {
                const float mt = 1.0f - t;
                const float v = mt * mt * p0 + 2.0f * mt * t * p1 + t * t * p2;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
    }

    static inline void expand_cubic_1d(float p0, float p1, float p2, float p3, float& lo, float& hi) noexcept {
        lo = std::min(lo, std::min(p0, p3));
        hi = std::max(hi, std::max(p0, p3));
        // Derivative: 3*(a*t^2 + 2*b*t + c) = 0
        const float a = -p0 + 3.0f * p1 - 3.0f * p2 + p3;
        const float b = 2.0f * (p0 - 2.0f * p1 + p2);
        const float c = p1 - p0;
        const auto evalCubic = [&](float t) noexcept {
            if (t > 0.0f && t < 1.0f) {
                const float mt = 1.0f - t;
                const float v = mt * mt * mt * p0 + 3.0f * mt * mt * t * p1 +
                                3.0f * mt * t * t * p2 + t * t * t * p3;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        };
        if (std::fabs(a) < 1e-6f) {
            if (std::fabs(b) > 1e-6f) evalCubic(-c / b);
            return;
        }
        const float disc = b * b - 4.0f * a * c;
        if (disc >= 0.0f) {
            const float sq = std::sqrt(disc);
            const float inv2a = 0.5f / a;
            evalCubic((-b + sq) * inv2a);
            evalCubic((-b - sq) * inv2a);
        }
    }

    static bool parse_viewbox(const char* vb, usize len, float outBounds[4]) noexcept {
        if (!vb || len == 0) return false;
        usize idx = 0;
        float vx = 0.0f, vy = 0.0f, vw = 0.0f, vh = 0.0f;
        if (!read_num(vb, len, idx, vx) || !read_num(vb, len, idx, vy) ||
            !read_num(vb, len, idx, vw) || !read_num(vb, len, idx, vh)) {
            return false;
        }
        if (!(vw > 0.0f) || !(vh > 0.0f)) return false;
        outBounds[0] = vx;
        outBounds[1] = vy;
        outBounds[2] = vx + vw;
        outBounds[3] = vy + vh;
        return true;
    }

    static void compute_bounds(const char* d, usize len, float outBounds[4]) noexcept {
        outBounds[0] = 0.0f;
        outBounds[1] = 0.0f;
        outBounds[2] = 0.0f;
        outBounds[3] = 0.0f;
        if (!d || len == 0) return;

        float curX = 0.0f, curY = 0.0f;
        float subX = 0.0f, subY = 0.0f;
        float lastCtrlX = 0.0f, lastCtrlY = 0.0f;
        char lastCmd = 0;
        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        bool hasPoints = false;

        const auto includePt = [&](float x, float y) noexcept {
            minX = std::min(minX, x);
            minY = std::min(minY, y);
            maxX = std::max(maxX, x);
            maxY = std::max(maxY, y);
            hasPoints = true;
        };

        usize idx = 0;
        char cmd = 0;
        while (idx < len && d[idx] != '\0') {
            skip_sep(d, len, idx);
            if (idx >= len || d[idx] == '\0') break;

            if (is_cmd_letter(d[idx])) {
                cmd = d[idx++];
            } else if (cmd == 0) {
                break;
            }

            if (cmd == 'Z' || cmd == 'z') {
                curX = subX;
                curY = subY;
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
                cmd = 0;
                continue;
            }

            const bool rel = (cmd >= 'a' && cmd <= 'z');
            const char uc = rel ? static_cast<char>(cmd - ('a' - 'A')) : cmd;

            if (uc == 'M') {
                float x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x) || !read_num(d, len, idx, y)) break;
                curX = rel ? (curX + x) : x;
                curY = rel ? (curY + y) : y;
                subX = curX;
                subY = curY;
                includePt(curX, curY);
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
                // Per SVG spec: subsequent coordinate pairs after M/m are implicit L/l
                cmd = rel ? 'l' : 'L';
            } else if (uc == 'L') {
                float x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x) || !read_num(d, len, idx, y)) break;
                curX = rel ? (curX + x) : x;
                curY = rel ? (curY + y) : y;
                includePt(curX, curY);
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'H') {
                float x = 0.0f;
                if (!read_num(d, len, idx, x)) break;
                curX = rel ? (curX + x) : x;
                includePt(curX, curY);
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'V') {
                float y = 0.0f;
                if (!read_num(d, len, idx, y)) break;
                curY = rel ? (curY + y) : y;
                includePt(curX, curY);
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'C') {
                float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f, x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x1) || !read_num(d, len, idx, y1) ||
                    !read_num(d, len, idx, x2) || !read_num(d, len, idx, y2) ||
                    !read_num(d, len, idx, x)  || !read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x1 += bx; y1 += by; x2 += bx; y2 += by; x += bx; y += by; }
                expand_cubic_1d(bx, x1, x2, x, minX, maxX);
                expand_cubic_1d(by, y1, y2, y, minY, maxY);
                hasPoints = true;
                lastCtrlX = x2;
                lastCtrlY = y2;
                curX = x;
                curY = y;
                lastCmd = cmd;
            } else if (uc == 'S') {
                float x2 = 0.0f, y2 = 0.0f, x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x2) || !read_num(d, len, idx, y2) ||
                    !read_num(d, len, idx, x)  || !read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                const bool prevCubic = (lastCmd == 'C' || lastCmd == 'c' || lastCmd == 'S' || lastCmd == 's');
                const float x1 = prevCubic ? (2.0f * bx - lastCtrlX) : bx;
                const float y1 = prevCubic ? (2.0f * by - lastCtrlY) : by;
                if (rel) { x2 += bx; y2 += by; x += bx; y += by; }
                expand_cubic_1d(bx, x1, x2, x, minX, maxX);
                expand_cubic_1d(by, y1, y2, y, minY, maxY);
                hasPoints = true;
                lastCtrlX = x2;
                lastCtrlY = y2;
                curX = x;
                curY = y;
                lastCmd = cmd;
            } else if (uc == 'Q') {
                float x1 = 0.0f, y1 = 0.0f, x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x1) || !read_num(d, len, idx, y1) ||
                    !read_num(d, len, idx, x)  || !read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x1 += bx; y1 += by; x += bx; y += by; }
                expand_quad_1d(bx, x1, x, minX, maxX);
                expand_quad_1d(by, y1, y, minY, maxY);
                hasPoints = true;
                lastCtrlX = x1;
                lastCtrlY = y1;
                curX = x;
                curY = y;
                lastCmd = cmd;
            } else if (uc == 'T') {
                float x = 0.0f, y = 0.0f;
                if (!read_num(d, len, idx, x) || !read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                const bool prevQuad = (lastCmd == 'Q' || lastCmd == 'q' || lastCmd == 'T' || lastCmd == 't');
                const float x1 = prevQuad ? (2.0f * bx - lastCtrlX) : bx;
                const float y1 = prevQuad ? (2.0f * by - lastCtrlY) : by;
                if (rel) { x += bx; y += by; }
                expand_quad_1d(bx, x1, x, minX, maxX);
                expand_quad_1d(by, y1, y, minY, maxY);
                hasPoints = true;
                lastCtrlX = x1;
                lastCtrlY = y1;
                curX = x;
                curY = y;
                lastCmd = cmd;
            } else if (uc == 'A') {
                float rx = 0.0f, ry = 0.0f, xRot = 0.0f, x = 0.0f, y = 0.0f;
                int largeArc = 0, sweep = 0;
                if (!read_num(d, len, idx, rx) || !read_num(d, len, idx, ry) ||
                    !read_num(d, len, idx, xRot) || !read_flag(d, len, idx, largeArc) ||
                    !read_flag(d, len, idx, sweep) || !read_num(d, len, idx, x) ||
                    !read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x += bx; y += by; }
                // Exact SVG elliptical arc endpoint-to-center parameterization for tight arc bounds
                rx = std::fabs(rx);
                ry = std::fabs(ry);
                includePt(bx, by);
                includePt(x, y);
                if (rx > 1e-5f && ry > 1e-5f && (std::fabs(x - bx) > 1e-5f || std::fabs(y - by) > 1e-5f)) {
                    const float phi = xRot * (3.14159265358979323846f / 180.0f);
                    const float cPhi = std::cos(phi);
                    const float sPhi = std::sin(phi);
                    const float dx2 = 0.5f * (bx - x);
                    const float dy2 = 0.5f * (by - y);
                    const float x1p = cPhi * dx2 + sPhi * dy2;
                    const float y1p = -sPhi * dx2 + cPhi * dy2;
                    float rx2 = rx * rx, ry2 = ry * ry;
                    const float x1p2 = x1p * x1p, y1p2 = y1p * y1p;
                    const float lambda = x1p2 / rx2 + y1p2 / ry2;
                    if (lambda > 1.0f) {
                        const float sl = std::sqrt(lambda);
                        rx *= sl; ry *= sl;
                        rx2 = rx * rx; ry2 = ry * ry;
                    }
                    const float num = std::max(0.0f, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
                    const float den = rx2 * y1p2 + ry2 * x1p2;
                    const float coef = ((largeArc == sweep) ? -1.0f : 1.0f) *
                                       ((den > 1e-9f) ? std::sqrt(num / den) : 0.0f);
                    const float cxp = coef * (rx * y1p / ry);
                    const float cyp = coef * (-ry * x1p / rx);
                    const float cx = cPhi * cxp - sPhi * cyp + 0.5f * (bx + x);
                    const float cy = sPhi * cxp + cPhi * cyp + 0.5f * (by + y);
                    const auto vecAngle = [](float ux, float uy, float vx, float vy) noexcept -> float {
                        const float dot = ux * vx + uy * vy;
                        const float len2 = std::sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy));
                        const float cs = (len2 > 1e-9f) ? std::clamp(dot / len2, -1.0f, 1.0f) : 1.0f;
                        const float ang = std::acos(cs);
                        return (ux * vy - uy * vx < 0.0f) ? -ang : ang;
                    };
                    const float ux = (x1p - cxp) / rx, uy = (y1p - cyp) / ry;
                    const float vx = (-x1p - cxp) / rx, vy = (-y1p - cyp) / ry;
                    const float theta1 = vecAngle(1.0f, 0.0f, ux, uy);
                    float dTheta = vecAngle(ux, uy, vx, vy);
                    constexpr float kTwoPi = 6.28318530717958647692f;
                    if (!sweep && dTheta > 0.0f) dTheta -= kTwoPi;
                    if (sweep && dTheta < 0.0f) dTheta += kTwoPi;
                    const auto testAngle = [&](float t) noexcept {
                        float relT = t - theta1;
                        if (dTheta >= 0.0f) {
                            relT -= std::floor(relT / kTwoPi) * kTwoPi;
                            if (relT <= dTheta) {
                                const float ct = std::cos(t), st = std::sin(t);
                                includePt(cx + rx * cPhi * ct - ry * sPhi * st,
                                          cy + rx * sPhi * ct + ry * cPhi * st);
                            }
                        } else {
                            relT -= std::ceil(relT / kTwoPi) * kTwoPi;
                            if (relT >= dTheta) {
                                const float ct = std::cos(t), st = std::sin(t);
                                includePt(cx + rx * cPhi * ct - ry * sPhi * st,
                                          cy + rx * sPhi * ct + ry * cPhi * st);
                            }
                        }
                    };
                    // Analytical x and y extrema angles of rotated ellipse
                    const float tx0 = std::atan2(-ry * sPhi, rx * cPhi);
                    const float ty0 = std::atan2(ry * cPhi, rx * sPhi);
                    constexpr float kPi = 3.14159265358979323846f;
                    testAngle(tx0); testAngle(tx0 + kPi);
                    testAngle(ty0); testAngle(ty0 + kPi);
                }
                curX = x;
                curY = y;
                lastCtrlX = curX;
                lastCtrlY = curY;
                lastCmd = cmd;
            } else {
                break;
            }
        }

        if (hasPoints) {
            outBounds[0] = minX;
            outBounds[1] = minY;
            outBounds[2] = std::max(minX, maxX);
            outBounds[3] = std::max(minY, maxY);
        }
    }
};

} // namespace path
} // namespace stockcut
