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
    u32 slotCap_     = 0u;
    u32 activeCount_ = 0u;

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

    inline void set_path(u32 slot, const char* str, usize len) noexcept {
        const u16 prevLen = get_length(slot);
        const usize copyLen = std::min(len, static_cast<usize>(MAX_PATH_STRING_CAP - 1));
        char* dst = slot_buf(slot);
        std::memcpy(dst, str, copyLen);
        dst[copyLen] = '\0';
        lengths[slot] = static_cast<u16>(copyLen);
        if (prevLen == 0u && copyLen > 0u) ++activeCount_;
        else if (prevLen > 0u && copyLen == 0u && activeCount_ > 0u) --activeCount_;
    }

    [[nodiscard]] inline const char* get_path(u32 slot) const noexcept {
        if (!stringsPtr || slot >= slotCap_) return "";
        return stringsPtr.get() + static_cast<usize>(slot) * MAX_PATH_STRING_CAP;
    }

    [[nodiscard]] inline u16 get_length(u32 slot) const noexcept {
        return (slot < lengths.capacity()) ? lengths[slot] : 0u;
    }

    [[nodiscard]] inline u32 active_count() const noexcept {
        return activeCount_;
    }

    inline void clear_slot(u32 slot) noexcept {
        if (stringsPtr && slot < slotCap_) stringsPtr.get()[static_cast<usize>(slot) * MAX_PATH_STRING_CAP] = '\0';
        if (slot < lengths.capacity()) {
            if (lengths[slot] > 0u && activeCount_ > 0u) --activeCount_;
            lengths[slot] = 0u;
        }
    }

    inline void reset() noexcept {
        for (u32 i = 0u; i < slotCap_; ++i) {
            if (stringsPtr) stringsPtr.get()[static_cast<usize>(i) * MAX_PATH_STRING_CAP] = '\0';
        }
        lengths.clear();
        activeCount_ = 0u;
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

// ----------------------------------------------------------------------------
// 5. PathRasterizer: Native C++20 Analytical SVG Path Rasterizer (Zero 2D Canvas)
//    - Flattens all 20 SVG commands (M/L/H/V/C/S/Q/T/A/Z) into line segments
//    - 4x4 supersampled NonZero / EvenOdd winding scanline fill
//    - Analytical SDF capsule stroke (Butt / Round / Square line caps)
//    - Outputs premultiplied RGBA8 ready for glTexImage2D (zero JS / zero Path2D)
// ----------------------------------------------------------------------------
struct PathRasterizer {
    struct Edge {
        float x0, y0, x1, y1;
        i8    dir;   // +1 downward, -1 upward (0 if horizontal)
        u8    closed;
    };

    static constexpr u32 MAX_SEGMENTS = 8192u;
    static constexpr u32 MAX_XINGS    = 256u;

    static void flatten_path(
        const char* d, usize len,
        float scale, float tx, float ty,
        Edge* outEdges, u32& outCount) noexcept
    {
        outCount = 0u;
        if (!d || len == 0u || !outEdges) return;

        auto emitSeg = [&](float ax, float ay, float bx, float by, bool isClosed) noexcept {
            if (outCount >= MAX_SEGMENTS) return;
            const float x0 = ax * scale + tx;
            const float y0 = ay * scale + ty;
            const float x1 = bx * scale + tx;
            const float y1 = by * scale + ty;
            if (std::fabs(x1 - x0) < 1e-4f && std::fabs(y1 - y0) < 1e-4f) return;
            Edge& e = outEdges[outCount++];
            e.x0 = x0; e.y0 = y0; e.x1 = x1; e.y1 = y1;
            e.dir = (y1 > y0) ? 1 : ((y1 < y0) ? -1 : 0);
            e.closed = isClosed ? 1u : 0u;
        };

        auto emitQuad = [&](float x0, float y0, float x1, float y1, float x2, float y2) noexcept {
            const float dpx = std::max(std::fabs(x1 - x0), std::fabs(x2 - x1)) * scale;
            const float dpy = std::max(std::fabs(y1 - y0), std::fabs(y2 - y1)) * scale;
            const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::sqrt(dpx + dpy) * 1.4f)), 4u, 32u);
            float px = x0, py = y0;
            const float inv = 1.0f / static_cast<float>(steps);
            for (u32 i = 1u; i <= steps; ++i) {
                const float t = static_cast<float>(i) * inv;
                const float mt = 1.0f - t;
                const float nx = mt * mt * x0 + 2.0f * mt * t * x1 + t * t * x2;
                const float ny = mt * mt * y0 + 2.0f * mt * t * y1 + t * t * y2;
                emitSeg(px, py, nx, ny, false);
                px = nx; py = ny;
            }
        };

        auto emitCubic = [&](float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3) noexcept {
            const float span = (std::fabs(x3 - x0) + std::fabs(y3 - y0) + std::fabs(x1 - x0) + std::fabs(x2 - x3)) * scale;
            const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::sqrt(span) * 1.6f)), 6u, 48u);
            float px = x0, py = y0;
            const float inv = 1.0f / static_cast<float>(steps);
            for (u32 i = 1u; i <= steps; ++i) {
                const float t = static_cast<float>(i) * inv;
                const float mt = 1.0f - t;
                const float mt2 = mt * mt, t2 = t * t;
                const float nx = mt2 * mt * x0 + 3.0f * mt2 * t * x1 + 3.0f * mt * t2 * x2 + t2 * t * x3;
                const float ny = mt2 * mt * y0 + 3.0f * mt2 * t * y1 + 3.0f * mt * t2 * y2 + t2 * t * y3;
                emitSeg(px, py, nx, ny, false);
                px = nx; py = ny;
            }
        };

        float curX = 0.0f, curY = 0.0f;
        float subX = 0.0f, subY = 0.0f;
        float lastCtrlX = 0.0f, lastCtrlY = 0.0f;
        char lastCmd = 0;
        usize idx = 0;
        char cmd = 0;
        while (idx < len && d[idx] != '\0') {
            PathBounds::skip_sep(d, len, idx);
            if (idx >= len || d[idx] == '\0') break;
            if (PathBounds::is_cmd_letter(d[idx])) {
                cmd = d[idx++];
            } else if (cmd == 0) {
                break;
            }
            if (cmd == 'Z' || cmd == 'z') {
                emitSeg(curX, curY, subX, subY, true);
                curX = subX; curY = subY;
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd; cmd = 0;
                continue;
            }
            const bool rel = (cmd >= 'a' && cmd <= 'z');
            const char uc = rel ? static_cast<char>(cmd - ('a' - 'A')) : cmd;
            if (uc == 'M') {
                float x = 0.0f, y = 0.0f;
                if (!PathBounds::read_num(d, len, idx, x) || !PathBounds::read_num(d, len, idx, y)) break;
                curX = rel ? (curX + x) : x;
                curY = rel ? (curY + y) : y;
                subX = curX; subY = curY;
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
                cmd = rel ? 'l' : 'L';
            } else if (uc == 'L') {
                float x = 0.0f, y = 0.0f;
                if (!PathBounds::read_num(d, len, idx, x) || !PathBounds::read_num(d, len, idx, y)) break;
                const float nx = rel ? (curX + x) : x;
                const float ny = rel ? (curY + y) : y;
                emitSeg(curX, curY, nx, ny, false);
                curX = nx; curY = ny;
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'H') {
                float x = 0.0f;
                if (!PathBounds::read_num(d, len, idx, x)) break;
                const float nx = rel ? (curX + x) : x;
                emitSeg(curX, curY, nx, curY, false);
                curX = nx; lastCtrlX = curX; lastCtrlY = curY; lastCmd = cmd;
            } else if (uc == 'V') {
                float y = 0.0f;
                if (!PathBounds::read_num(d, len, idx, y)) break;
                const float ny = rel ? (curY + y) : y;
                emitSeg(curX, curY, curX, ny, false);
                curY = ny; lastCtrlX = curX; lastCtrlY = curY; lastCmd = cmd;
            } else if (uc == 'C') {
                float x1 = 0, y1 = 0, x2 = 0, y2 = 0, x = 0, y = 0;
                if (!PathBounds::read_num(d, len, idx, x1) || !PathBounds::read_num(d, len, idx, y1) ||
                    !PathBounds::read_num(d, len, idx, x2) || !PathBounds::read_num(d, len, idx, y2) ||
                    !PathBounds::read_num(d, len, idx, x)  || !PathBounds::read_num(d, len, idx, y)) break;
                if (rel) { x1 += curX; y1 += curY; x2 += curX; y2 += curY; x += curX; y += curY; }
                emitCubic(curX, curY, x1, y1, x2, y2, x, y);
                lastCtrlX = x2; lastCtrlY = y2; curX = x; curY = y; lastCmd = cmd;
            } else if (uc == 'S') {
                float x2 = 0, y2 = 0, x = 0, y = 0;
                if (!PathBounds::read_num(d, len, idx, x2) || !PathBounds::read_num(d, len, idx, y2) ||
                    !PathBounds::read_num(d, len, idx, x)  || !PathBounds::read_num(d, len, idx, y)) break;
                const bool prevC = (lastCmd == 'C' || lastCmd == 'c' || lastCmd == 'S' || lastCmd == 's');
                const float x1 = prevC ? (2.0f * curX - lastCtrlX) : curX;
                const float y1 = prevC ? (2.0f * curY - lastCtrlY) : curY;
                if (rel) { x2 += curX; y2 += curY; x += curX; y += curY; }
                emitCubic(curX, curY, x1, y1, x2, y2, x, y);
                lastCtrlX = x2; lastCtrlY = y2; curX = x; curY = y; lastCmd = cmd;
            } else if (uc == 'Q') {
                float x1 = 0, y1 = 0, x = 0, y = 0;
                if (!PathBounds::read_num(d, len, idx, x1) || !PathBounds::read_num(d, len, idx, y1) ||
                    !PathBounds::read_num(d, len, idx, x)  || !PathBounds::read_num(d, len, idx, y)) break;
                if (rel) { x1 += curX; y1 += curY; x += curX; y += curY; }
                emitQuad(curX, curY, x1, y1, x, y);
                lastCtrlX = x1; lastCtrlY = y1; curX = x; curY = y; lastCmd = cmd;
            } else if (uc == 'T') {
                float x = 0, y = 0;
                if (!PathBounds::read_num(d, len, idx, x) || !PathBounds::read_num(d, len, idx, y)) break;
                const bool prevQ = (lastCmd == 'Q' || lastCmd == 'q' || lastCmd == 'T' || lastCmd == 't');
                const float x1 = prevQ ? (2.0f * curX - lastCtrlX) : curX;
                const float y1 = prevQ ? (2.0f * curY - lastCtrlY) : curY;
                if (rel) { x += curX; y += curY; }
                emitQuad(curX, curY, x1, y1, x, y);
                lastCtrlX = x1; lastCtrlY = y1; curX = x; curY = y; lastCmd = cmd;
            } else if (uc == 'A') {
                float rx = 0, ry = 0, xRot = 0, x = 0, y = 0;
                int largeArc = 0, sweep = 0;
                if (!PathBounds::read_num(d, len, idx, rx) || !PathBounds::read_num(d, len, idx, ry) ||
                    !PathBounds::read_num(d, len, idx, xRot) || !PathBounds::read_flag(d, len, idx, largeArc) ||
                    !PathBounds::read_flag(d, len, idx, sweep) || !PathBounds::read_num(d, len, idx, x) ||
                    !PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x += bx; y += by; }
                rx = std::fabs(rx); ry = std::fabs(ry);
                if (rx > 1e-5f && ry > 1e-5f && (std::fabs(x - bx) > 1e-5f || std::fabs(y - by) > 1e-5f)) {
                    const float phi = xRot * (3.14159265358979323846f / 180.0f);
                    const float cPhi = std::cos(phi), sPhi = std::sin(phi);
                    const float dx2 = 0.5f * (bx - x), dy2 = 0.5f * (by - y);
                    const float x1p = cPhi * dx2 + sPhi * dy2;
                    const float y1p = -sPhi * dx2 + cPhi * dy2;
                    float rx2 = rx * rx, ry2 = ry * ry;
                    const float lam = (x1p * x1p) / rx2 + (y1p * y1p) / ry2;
                    if (lam > 1.0f) { const float sl = std::sqrt(lam); rx *= sl; ry *= sl; rx2 = rx * rx; ry2 = ry * ry; }
                    const float num = std::max(0.0f, rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p);
                    const float den = rx2 * y1p * y1p + ry2 * x1p * x1p;
                    const float coef = ((largeArc == sweep) ? -1.0f : 1.0f) * ((den > 1e-9f) ? std::sqrt(num / den) : 0.0f);
                    const float cxp = coef * (rx * y1p / ry), cyp = coef * (-ry * x1p / rx);
                    const float cx = cPhi * cxp - sPhi * cyp + 0.5f * (bx + x);
                    const float cy = sPhi * cxp + cPhi * cyp + 0.5f * (by + y);
                    auto vAng = [](float ux, float uy, float vx, float vy) noexcept -> float {
                        const float dot = ux * vx + uy * vy;
                        const float l2 = std::sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy));
                        const float a = std::acos((l2 > 1e-9f) ? std::clamp(dot / l2, -1.0f, 1.0f) : 1.0f);
                        return (ux * vy - uy * vx < 0.0f) ? -a : a;
                    };
                    const float ux = (x1p - cxp) / rx, uy = (y1p - cyp) / ry;
                    const float vx = (-x1p - cxp) / rx, vy = (-y1p - cyp) / ry;
                    const float th1 = vAng(1.0f, 0.0f, ux, uy);
                    float dTh = vAng(ux, uy, vx, vy);
                    constexpr float kTwoPi = 6.28318530717958647692f;
                    if (!sweep && dTh > 0.0f) dTh -= kTwoPi;
                    if (sweep && dTh < 0.0f) dTh += kTwoPi;
                    const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::fabs(dTh) * 10.0f)), 6u, 64u);
                    float px = bx, py = by;
                    for (u32 i = 1u; i <= steps; ++i) {
                        const float ang = th1 + dTh * (static_cast<float>(i) / static_cast<float>(steps));
                        const float ca = std::cos(ang), sa = std::sin(ang);
                        const float nx = cx + rx * cPhi * ca - ry * sPhi * sa;
                        const float ny = cy + rx * sPhi * ca + ry * cPhi * sa;
                        emitSeg(px, py, nx, ny, false);
                        px = nx; py = ny;
                    }
                } else {
                    emitSeg(bx, by, x, y, false);
                }
                curX = x; curY = y; lastCtrlX = curX; lastCtrlY = curY; lastCmd = cmd;
            } else {
                break;
            }
        }
    }

    struct Scratch {
        AlignedPtr<Edge[]> edges{};
        AlignedPtr<u8[]> covRow{};
        u32 covCap = 0u;
        AlignedPtr<u8[]> strokeCov{};
        usize strokeCap = 0u;
    };

    static void rasterize(
        const char* d, usize len,
        u32 cw, u32 ch,
        float vbX, float vbY, float vbW, float vbH,
        u32 fillRgba, u32 strokeRgba, float strokeWidth,
        PathFillRule fillRule, PathLineCap lineCap,
        bool flipY, u8* outRgba,
        Scratch* extScratch = nullptr) noexcept
    {
        if (!outRgba || cw == 0u || ch == 0u) return;
        std::memset(outRgba, 0, static_cast<usize>(cw) * ch * 4u);
        if (!d || len == 0u) return;

        float bx0 = vbX, by0 = vbY, bw = vbW, bh = vbH;
        if (!(bw > 0.0f) || !(bh > 0.0f)) {
            float b[4] = {0, 0, 0, 0};
            PathBounds::compute_bounds(d, len, b);
            bx0 = b[0]; by0 = b[1];
            bw = std::max(b[2] - b[0], 1.0f);
            bh = std::max(b[3] - b[1], 1.0f);
        }

        const bool hasFill   = ((fillRgba >> 24) & 0xFFu) > 0u;
        const bool hasStroke = (((strokeRgba >> 24) & 0xFFu) > 0u) && (strokeWidth > 0.0f);
        const float rawScale = std::min(static_cast<float>(cw) / bw, static_cast<float>(ch) / bh);
        const float pad = hasStroke
            ? std::min(static_cast<float>(std::min(cw, ch)) * 0.25f, std::ceil(strokeWidth * 0.5f * rawScale + 2.0f))
            : 2.0f;
        const float scale = std::min((static_cast<float>(cw) - pad * 2.0f) / bw,
                                     (static_cast<float>(ch) - pad * 2.0f) / bh);
        const float tx = (static_cast<float>(cw) - bw * scale) * 0.5f - bx0 * scale;
        const float ty = (static_cast<float>(ch) - bh * scale) * 0.5f - by0 * scale;

        Scratch localScratch{};
        Scratch& scBuf = extScratch ? *extScratch : localScratch;
        if (!scBuf.edges) [[unlikely]] scBuf.edges = make_unique_aligned_uninit<Edge[]>(MAX_SEGMENTS);
        u32 edgeCount = 0u;
        flatten_path(d, len, scale, tx, ty, scBuf.edges.get(), edgeCount);
        if (edgeCount == 0u) return;

        // 1. 4x4 Supersampled Analytical Scanline Fill
        if (hasFill) {
            const float fR = static_cast<float>((fillRgba) & 0xFFu) * (1.0f / 255.0f);
            const float fG = static_cast<float>((fillRgba >> 8) & 0xFFu) * (1.0f / 255.0f);
            const float fB = static_cast<float>((fillRgba >> 16) & 0xFFu) * (1.0f / 255.0f);
            const float fA = static_cast<float>((fillRgba >> 24) & 0xFFu) * (1.0f / 255.0f);
            if (cw > scBuf.covCap) { scBuf.covRow = make_unique_aligned_uninit<u8[]>(cw); scBuf.covCap = cw; }
            u8* cov = scBuf.covRow.get();
            struct Xing { float x; i8 dir; };
            Xing xings[MAX_XINGS];
            constexpr float kSubY[4] = { 0.125f, 0.375f, 0.625f, 0.875f };
            for (u32 y = 0u; y < ch; ++y) {
                std::memset(cov, 0, cw);
                for (u32 sy = 0u; sy < 4u; ++sy) {
                    const float yf = static_cast<float>(y) + kSubY[sy];
                    u32 xn = 0u;
                    for (u32 ei = 0u; ei < edgeCount && xn < MAX_XINGS; ++ei) {
                        const Edge& e = scBuf.edges[ei];
                        if (e.dir == 0) continue;
                        const float yMin = (e.dir > 0) ? e.y0 : e.y1;
                        const float yMax = (e.dir > 0) ? e.y1 : e.y0;
                        if (yf < yMin || yf >= yMax) continue;
                        const float t = (yf - e.y0) / (e.y1 - e.y0);
                        xings[xn++] = { e.x0 + t * (e.x1 - e.x0), e.dir };
                    }
                    if (xn < 2u) continue;
                    // Insertion sort (small xn)
                    for (u32 i = 1u; i < xn; ++i) {
                        const Xing key = xings[i];
                        u32 j = i;
                        while (j > 0u && xings[j - 1u].x > key.x) { xings[j] = xings[j - 1u]; --j; }
                        xings[j] = key;
                    }
                    i32 wind = 0;
                    for (u32 i = 0u; i + 1u < xn; ++i) {
                        wind += xings[i].dir;
                        const bool inside = (fillRule == PathFillRule::EvenOdd) ? ((wind & 1) != 0) : (wind != 0);
                        if (!inside) continue;
                        const float xa = std::clamp(xings[i].x, 0.0f, static_cast<float>(cw));
                        const float xb = std::clamp(xings[i + 1u].x, 0.0f, static_cast<float>(cw));
                        if (xb <= xa) continue;
                        const u32 px0 = static_cast<u32>(std::floor(xa));
                        const u32 px1 = std::min(cw, static_cast<u32>(std::ceil(xb)));
                        for (u32 px = px0; px < px1; ++px) {
                            const float lo = std::max(xa, static_cast<float>(px));
                            const float hi = std::min(xb, static_cast<float>(px + 1u));
                            const u32 add = static_cast<u32>(std::clamp((hi - lo) * 4.0f + 0.5f, 0.0f, 4.0f));
                            cov[px] = static_cast<u8>(std::min<u32>(16u, static_cast<u32>(cov[px]) + add));
                        }
                    }
                }
                const u32 dstY = flipY ? (ch - 1u - y) : y;
                u8* row = outRgba + static_cast<usize>(dstY) * cw * 4u;
                for (u32 x = 0u; x < cw; ++x) {
                    if (cov[x] == 0u) continue;
                    const float a = (static_cast<float>(cov[x]) * (1.0f / 16.0f)) * fA;
                    row[x * 4u + 0u] = static_cast<u8>(std::clamp(fR * a * 255.0f + 0.5f, 0.0f, 255.0f));
                    row[x * 4u + 1u] = static_cast<u8>(std::clamp(fG * a * 255.0f + 0.5f, 0.0f, 255.0f));
                    row[x * 4u + 2u] = static_cast<u8>(std::clamp(fB * a * 255.0f + 0.5f, 0.0f, 255.0f));
                    row[x * 4u + 3u] = static_cast<u8>(std::clamp(a * 255.0f + 0.5f, 0.0f, 255.0f));
                }
            }
        }

        // 2. Analytical Anti-Aliased SDF Capsule Stroke (composited SrcOver fill)
        if (hasStroke) {
            const float halfW = std::max(0.5f, strokeWidth * 0.5f * scale);
            const float sR = static_cast<float>((strokeRgba) & 0xFFu) * (1.0f / 255.0f);
            const float sG = static_cast<float>((strokeRgba >> 8) & 0xFFu) * (1.0f / 255.0f);
            const float sB = static_cast<float>((strokeRgba >> 16) & 0xFFu) * (1.0f / 255.0f);
            const float sA = static_cast<float>((strokeRgba >> 24) & 0xFFu) * (1.0f / 255.0f);
            const float radPad = halfW + 1.5f;
            const usize totalPx = static_cast<usize>(cw) * ch;
            if (totalPx > scBuf.strokeCap) { scBuf.strokeCov = make_unique_aligned_uninit<u8[]>(totalPx); scBuf.strokeCap = totalPx; }
            u8* sc = scBuf.strokeCov.get();
            std::memset(sc, 0, totalPx);

            for (u32 ei = 0u; ei < edgeCount; ++ei) {
                const Edge& e = scBuf.edges[ei];
                const float dx = e.x1 - e.x0, dy = e.y1 - e.y0;
                const float lenSq = dx * dx + dy * dy;
                if (lenSq < 1e-8f) continue;
                const float invLenSq = 1.0f / lenSq;
                const float invLen = std::sqrt(invLenSq);
                const float ux = dx * invLen, uy = dy * invLen;
                const i32 minX = std::max<i32>(0, static_cast<i32>(std::floor(std::min(e.x0, e.x1) - radPad)));
                const i32 maxX = std::min<i32>(static_cast<i32>(cw) - 1, static_cast<i32>(std::ceil(std::max(e.x0, e.x1) + radPad)));
                const i32 minY = std::max<i32>(0, static_cast<i32>(std::floor(std::min(e.y0, e.y1) - radPad)));
                const i32 maxY = std::min<i32>(static_cast<i32>(ch) - 1, static_cast<i32>(std::ceil(std::max(e.y0, e.y1) + radPad)));
                for (i32 py = minY; py <= maxY; ++py) {
                    const float pfy = static_cast<float>(py) + 0.5f;
                    u8* scRow = sc + static_cast<usize>(py) * cw;
                    for (i32 px = minX; px <= maxX; ++px) {
                        const float pfx = static_cast<float>(px) + 0.5f;
                        const float vx = pfx - e.x0, vy = pfy - e.y0;
                        float dist;
                        if (lineCap == PathLineCap::Butt) {
                            const float proj = vx * ux + vy * uy;
                            const float segLen = std::sqrt(lenSq);
                            const float perp = std::fabs(vx * (-uy) + vy * ux);
                            const float axDist = std::max(-proj, proj - segLen);
                            dist = std::max(perp - halfW, axDist);
                        } else if (lineCap == PathLineCap::Square) {
                            const float proj = vx * ux + vy * uy;
                            const float segLen = std::sqrt(lenSq);
                            const float perp = std::fabs(vx * (-uy) + vy * ux);
                            const float axDist = std::max(-proj - halfW, proj - segLen - halfW);
                            dist = std::max(perp - halfW, axDist);
                        } else {
                            const float t = std::clamp((vx * dx + vy * dy) * invLenSq, 0.0f, 1.0f);
                            const float cx = e.x0 + t * dx - pfx;
                            const float cy = e.y0 + t * dy - pfy;
                            dist = std::sqrt(cx * cx + cy * cy) - halfW;
                        }
                        const float covF = std::clamp(0.5f - dist, 0.0f, 1.0f);
                        const u8 covU8 = static_cast<u8>(covF * 255.0f + 0.5f);
                        if (covU8 > scRow[px]) scRow[px] = covU8;
                    }
                }
            }
            for (u32 y = 0u; y < ch; ++y) {
                const u8* scRow = sc + static_cast<usize>(y) * cw;
                const u32 dstY = flipY ? (ch - 1u - y) : y;
                u8* row = outRgba + static_cast<usize>(dstY) * cw * 4u;
                for (u32 x = 0u; x < cw; ++x) {
                    if (scRow[x] == 0u) continue;
                    const float a = static_cast<float>(scRow[x]) * (1.0f / 255.0f) * sA;
                    const float inv = 1.0f - a;
                    u8* p = row + static_cast<usize>(x) * 4u;
                    const float oR = sR * a + static_cast<float>(p[0]) * (1.0f / 255.0f) * inv;
                    const float oG = sG * a + static_cast<float>(p[1]) * (1.0f / 255.0f) * inv;
                    const float oB = sB * a + static_cast<float>(p[2]) * (1.0f / 255.0f) * inv;
                    const float oA = a      + static_cast<float>(p[3]) * (1.0f / 255.0f) * inv;
                    p[0] = static_cast<u8>(std::clamp(oR * 255.0f + 0.5f, 0.0f, 255.0f));
                    p[1] = static_cast<u8>(std::clamp(oG * 255.0f + 0.5f, 0.0f, 255.0f));
                    p[2] = static_cast<u8>(std::clamp(oB * 255.0f + 0.5f, 0.0f, 255.0f));
                    p[3] = static_cast<u8>(std::clamp(oA * 255.0f + 0.5f, 0.0f, 255.0f));
                }
            }
        }
    }
};

} // namespace path
} // namespace stockcut
