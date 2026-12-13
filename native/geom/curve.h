// ============================================================================
// native/geom/curve.h
// DIFFERENTIAL GEOMETRY ARC-LENGTH CURVED TEXT ENGINE (`ArcCurve` & `CurveArena`)
// ----------------------------------------------------------------------------
// Implements Axioms B1, B2, B3 (math/02_arc_length_curved_text.md):
//   - Cold Path: Parses ALL 20 W3C SVG path commands (M/L/H/V/C/S/Q/T/A/Z,
//     incl. negative arc radii `a -250,250`), flattens into arc-length polyline,
//     and resamples into a 256-entry L1-resident uniform LUT (4 KiB).
//   - Hot Path `ArcCurve::sample()`     : O(1), 0 runtime `if`, 0 `for` loops!
//   - Hot Path `ArcCurve::place_glyph()`: O(1), 0 runtime `if`, 0 `for` loops!
//     Frenet-Serret frame (T, N) + SE(2) rigid composition with parent rotation.
//   - Lazy `CurveArena`: 0 bytes allocated when project has no curved text!
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/mask.h"
#include "path.h"
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace curve_path {

constexpr u32 kLutPow2    = 8u;
constexpr u32 kLutSamples = 1u << kLutPow2; // 256 uniform arc-length intervals (257 knots = 4,112B in L1!)
constexpr u32 kLutMask    = kLutSamples - 1u;

struct GlyphPlacement {
    float quadX;
    float quadY;
    float pivotX;
    float pivotY;
    float rotRad;
    float visMask; // 1.0f visible, 0.0f clipped off open path
};

// ============================================================================
// 1. ArcCurve: Self-Contained Arc-Length Parameterized SVG Curve (Cold-Baked)
//    - Hot LUT: 257 x Vec4f {x, y, tx, ty} (unit tangent pre-normalized!)
//    - Hot sample() & place_glyph(): 0 runtime `if`, 0 `for` loops, SIMD128!
// ============================================================================
struct alignas(64) ArcCurve {
    // Cacheline 0 (64B): Hot immutable curve metadata
    float totalLength    = 0.0f;  //  0.. 3: L (arc length in viewBox/curve units)
    float invStep        = 0.0f;  //  4.. 7: kLutSamples / L
    float vbMinX         = 0.0f;  //  8..11: ViewBox origin X
    float vbMinY         = 0.0f;  // 12..15: ViewBox origin Y
    float vbW            = 1.0f;  // 16..19: ViewBox width (> 0)
    float vbH            = 1.0f;  // 20..23: ViewBox height (> 0)
    float startOffsetVal = 0.0f;  // 24..27: Either fraction [0..1] (if pct) or curve px
    float startOffsetPct = 0.0f;  // 28..31: 1.0f if percentage of L, 0.0f if px
    float sideSign       = 1.0f;  // 32..35: +1.0f normal side, -1.0f reversed/flipped
    float baselineShift  = 0.0f;  // 36..39: Extra normal offset (px in box space)
    float wrapFloat      = 0.0f;  // 40..43: 1.0f closed/wrap, 0.0f open/clamp
    float anchorFactor   = 0.0f;  // 44..47: 0.0=start, 0.5=middle, 1.0=end (or <0 -> use text-align)
    u32   wrapMaskU32    = 0u;    // 48..51: 0xFFFFFFFFu when closed/wrap, 0u when open
    u32   hasExplicitVb  = 0u;    // 52..55: 1 if explicit viewBox supplied
    u32   valid          = 0u;    // 56..59: 1 iff totalLength > 1e-4f
    u32   flags          = 0u;    // 60..63: Bit 0 = closed subpath

    // Uniform arc-length LUT: samples[m] = { x(s_m), y(s_m), tx(s_m), ty(s_m) }
    // Index 256 duplicates end point (or index 0 when closed) for 0-branch open interpolation.
    alignas(64) MultiArray<Vec4f, kLutSamples + 1u> samples{};

    // ------------------------------------------------------------------------
    // AXIOM B2: O(1) Hot-Path Arc-Length Sampler
    // Strictly 0 runtime `if`, strictly 0 `for`/`while` loops!
    // ------------------------------------------------------------------------
    [[gnu::always_inline]] inline void sample(
        float s,
        float& outX, float& outY,
        float& outTx, float& outTy,
        float& outVisMask
    ) const noexcept {
        const float u = s * invStep;

        // Branchless wrapped indices (closed path)
        const float uFloorWrap = __builtin_floorf(u);
        const i32   wBase      = static_cast<i32>(uFloorWrap);
        const u32   w0         = static_cast<u32>(wBase) & kLutMask;
        const u32   w1         = (w0 + 1u) & kLutMask;
        const float fWrap      = u - uFloorWrap;

        // Branchless clamped indices (open path)
        constexpr float kMaxU  = static_cast<float>(kLutSamples) - 1e-4f;
        const float uLo        = u * static_cast<float>(u > 0.0f);
        const float uOpen      = uLo + (kMaxU - uLo) * static_cast<float>(uLo > kMaxU);
        const float uFloorOpen = __builtin_floorf(uOpen);
        const u32   o0         = static_cast<u32>(static_cast<i32>(uFloorOpen));
        const u32   o1         = o0 + 1u;
        const float fOpen      = uOpen - uFloorOpen;

        // Bitwise branchless open/wrap selection
        const u32 i0 = (w0 & wrapMaskU32) | (o0 & ~wrapMaskU32);
        const u32 i1 = (w1 & wrapMaskU32) | (o1 & ~wrapMaskU32);
        const float f = fOpen + (fWrap - fOpen) * wrapFloat;

#if defined(__wasm_simd128__)
        const v128_t v0 = wasm_v128_load(samples[i0].data());
        const v128_t v1 = wasm_v128_load(samples[i1].data());
        const v128_t vf = wasm_f32x4_splat(f);
        const v128_t vr = wasm_f32x4_add(v0, wasm_f32x4_mul(wasm_f32x4_sub(v1, v0), vf));
        alignas(16) float out4[4];
        wasm_v128_store(out4, vr);
        outX = out4[0];
        outY = out4[1];
        const float rtx = out4[2];
        const float rty = out4[3];
#else
        const Vec4f& p0 = samples[i0];
        const Vec4f& p1 = samples[i1];
        outX = p0.x + (p1.x - p0.x) * f;
        outY = p0.y + (p1.y - p0.y) * f;
        const float rtx = p0.z + (p1.z - p0.z) * f;
        const float rty = p0.w + (p1.w - p0.w) * f;
#endif
        const float tLen = std::sqrt(rtx * rtx + rty * rty + 1e-12f);
        const float invT = 1.0f / tLen;
        outTx = rtx * invT;
        outTy = rty * invT;

        // Open path visibility gate: 1 when wrapped OR s in [0, totalLength]
        const float inRange = static_cast<float>((s >= 0.0f) & (s <= totalLength));
        outVisMask = inRange + (1.0f - inRange) * wrapFloat;
    }

    // ------------------------------------------------------------------------
    // AXIOM B3: O(1) Frenet-Serret Glyph Placement + SE(2) Rigid Composition
    // Strictly 0 runtime `if`, strictly 0 `for`/`while` loops!
    // ------------------------------------------------------------------------
    [[nodiscard]] [[gnu::always_inline]] inline GlyphPlacement place_glyph(
        float glyphMidX,         // Glyph center X along line (stage px)
        float glyphNormalOff,    // Glyph center Y relative to baseline (stage px, +down)
        float glyphW, float glyphH,
        float lineWidthPx,       // Total width of this line (stage px)
        float lineIndexF,        // Line index (0, 1, ...)
        float lineHeightPx,      // Line height (stage px)
        float effAlignFactor,    // 0.0=start, 0.5=middle, 1.0=end
        float liveStartOffPx,    // Start offset in stage px (allows keyframe animation!)
        float boxX, float boxY,  // Target text box origin in stage px
        float scaleX, float scaleY, // ViewBox -> box scale (invScale converts stage px -> curve s)
        float invCurveScale,     // Average 1 / scale to convert stage px arc advance -> curve units
        float parentPivotX, float parentPivotY,
        float parentCos, float parentSin, float parentRotRad
    ) const noexcept {
        // 1. Arc-length coordinate along curve
        const float advancePx = liveStartOffPx + sideSign * (glyphMidX - effAlignFactor * lineWidthPx);
        const float sCurve    = advancePx * invCurveScale;

        // 2. O(1) branchless Frenet-Serret frame sampling
        float cx = 0.0f, cy = 0.0f, tx = 1.0f, ty = 0.0f, vis = 1.0f;
        sample(sCurve, cx, cy, tx, ty, vis);

        // Apply sideSign flip to tangent (reversed text flows backwards and upright)
        const float stx = tx * sideSign;
        const float sty = ty * sideSign;

        // Scale tangent into stage aspect space and re-normalize for exact visual orthogonality
        const float atx = stx * scaleX;
        const float aty = sty * scaleY;
        const float aLen = std::sqrt(atx * atx + aty * aty + 1e-12f);
        const float utx = atx / aLen;
        const float uty = aty / aLen;
        // Screen-space Y-down right-hand normal: N = (-Ty, Tx) points "downward" from baseline
        const float unx = -uty;
        const float uny =  utx;

        // 3. Map curve point from viewBox -> stage box + normal baseline offset
        const float stageX = boxX + (cx - vbMinX) * scaleX;
        const float stageY = boxY + (cy - vbMinY) * scaleY;
        const float nOff   = glyphNormalOff + baselineShift + lineIndexF * lineHeightPx;
        const float localCx = stageX + unx * nOff;
        const float localCy = stageY + uny * nOff;

        // 4. SE(2) Monoid composition with parent text item rotation around (parentPivotX, parentPivotY)
        const float dx = localCx - parentPivotX;
        const float dy = localCy - parentPivotY;
        const float worldCx = parentPivotX + dx * parentCos - dy * parentSin;
        const float worldCy = parentPivotY + dx * parentSin + dy * parentCos;
        const float worldRot = parentRotRad + std::atan2(uty, utx);

        return GlyphPlacement{
            worldCx - glyphW * 0.5f,
            worldCy - glyphH * 0.5f,
            worldCx,
            worldCy,
            worldRot,
            vis
        };
    }

    // ------------------------------------------------------------------------
    // AXIOM B1: Cold-Path SVG Path Compilation -> 256-Sample Uniform Arc LUT
    // Supports all 20 W3C SVG commands (M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z).
    // Executed ONCE at compile/load time!
    // ------------------------------------------------------------------------
    bool compile_svg_path(
        const char* d, usize len,
        const float* explicitVb, // nullptr => auto-fit curve bounds
        float startOffVal, bool startOffIsPct,
        float side, bool forceWrap, bool hasForceWrap,
        float baseShift, float anchorFac
    ) noexcept {
        valid = 0u;
        totalLength = 0.0f;
        invStep = 0.0f;
        if (!d || len == 0u) return false;

        constexpr u32 kMaxPoly = 2048u;
        MultiArray<float, kMaxPoly> px{};
        MultiArray<float, kMaxPoly> py{};
        MultiArray<float, kMaxPoly> cumLen{};
        u32 pCount = 0u;
        bool isClosed = false;

        auto pushPt = [&](float x, float y) noexcept {
            if (pCount >= kMaxPoly) return;
            if (pCount > 0u) {
                const float dx = x - px[pCount - 1u];
                const float dy = y - py[pCount - 1u];
                const float seg = std::sqrt(dx * dx + dy * dy);
                if (seg < 1e-4f) return;
                cumLen[pCount] = cumLen[pCount - 1u] + seg;
            } else {
                cumLen[0] = 0.0f;
            }
            px[pCount] = x;
            py[pCount] = y;
            ++pCount;
        };

        auto emitQuad = [&](float x0, float y0, float x1, float y1, float x2, float y2) noexcept {
            const float span = std::fabs(x1 - x0) + std::fabs(y1 - y0) + std::fabs(x2 - x1) + std::fabs(y2 - y1);
            const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::sqrt(span) * 2.0f)), 8u, 64u);
            const float inv = 1.0f / static_cast<float>(steps);
            for (u32 i = 1u; i <= steps; ++i) {
                const float t = static_cast<float>(i) * inv;
                const float mt = 1.0f - t;
                pushPt(mt * mt * x0 + 2.0f * mt * t * x1 + t * t * x2,
                       mt * mt * y0 + 2.0f * mt * t * y1 + t * t * y2);
            }
        };

        auto emitCubic = [&](float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3) noexcept {
            const float span = std::fabs(x1 - x0) + std::fabs(y1 - y0) + std::fabs(x2 - x1) +
                               std::fabs(y2 - y1) + std::fabs(x3 - x2) + std::fabs(y3 - y2);
            const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::sqrt(span) * 2.2f)), 12u, 96u);
            const float inv = 1.0f / static_cast<float>(steps);
            for (u32 i = 1u; i <= steps; ++i) {
                const float t = static_cast<float>(i) * inv;
                const float mt = 1.0f - t;
                const float mt2 = mt * mt, t2 = t * t;
                pushPt(mt2 * mt * x0 + 3.0f * mt2 * t * x1 + 3.0f * mt * t2 * x2 + t2 * t * x3,
                       mt2 * mt * y0 + 3.0f * mt2 * t * y1 + 3.0f * mt * t2 * y2 + t2 * t * y3);
            }
        };

        auto emitArc = [&](float bx, float by, float rx, float ry, float xRot, int largeArc, int sweep, float x, float y) noexcept {
            rx = std::fabs(rx);
            ry = std::fabs(ry);
            if (rx < 1e-5f || ry < 1e-5f || (std::fabs(x - bx) < 1e-5f && std::fabs(y - by) < 1e-5f)) {
                pushPt(x, y);
                return;
            }
            constexpr float kPi = 3.14159265358979323846f;
            constexpr float kTwoPi = 6.28318530717958647692f;
            const float phi = xRot * (kPi / 180.0f);
            const float cPhi = std::cos(phi), sPhi = std::sin(phi);
            const float dx2 = 0.5f * (bx - x), dy2 = 0.5f * (by - y);
            const float x1p = cPhi * dx2 + sPhi * dy2;
            const float y1p = -sPhi * dx2 + cPhi * dy2;
            float rx2 = rx * rx, ry2 = ry * ry;
            const float x1p2 = x1p * x1p, y1p2 = y1p * y1p;
            const float lam = x1p2 / rx2 + y1p2 / ry2;
            if (lam > 1.0f) {
                const float sl = std::sqrt(lam);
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
            auto vecAng = [](float ux, float uy, float vx, float vy) noexcept -> float {
                const float dot = ux * vx + uy * vy;
                const float l2 = std::sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy));
                const float cs = (l2 > 1e-9f) ? std::clamp(dot / l2, -1.0f, 1.0f) : 1.0f;
                const float ang = std::acos(cs);
                return (ux * vy - uy * vx < 0.0f) ? -ang : ang;
            };
            const float ux = (x1p - cxp) / rx, uy = (y1p - cyp) / ry;
            const float vx = (-x1p - cxp) / rx, vy = (-y1p - cyp) / ry;
            const float theta1 = vecAng(1.0f, 0.0f, ux, uy);
            float dTheta = vecAng(ux, uy, vx, vy);
            if (!sweep && dTheta > 0.0f) dTheta -= kTwoPi;
            if (sweep && dTheta < 0.0f)  dTheta += kTwoPi;
            const u32 steps = std::clamp(static_cast<u32>(std::ceil(std::fabs(dTheta) * 48.0f / kPi)), 12u, 192u);
            const float dt = dTheta / static_cast<float>(steps);
            for (u32 i = 1u; i <= steps; ++i) {
                const float a = theta1 + dt * static_cast<float>(i);
                const float ca = std::cos(a), sa = std::sin(a);
                pushPt(cx + rx * cPhi * ca - ry * sPhi * sa,
                       cy + rx * sPhi * ca + ry * cPhi * sa);
            }
        };

        float curX = 0.0f, curY = 0.0f;
        float subX = 0.0f, subY = 0.0f;
        float lastCtrlX = 0.0f, lastCtrlY = 0.0f;
        char lastCmd = 0;
        usize idx = 0u;
        char cmd = 0;

        while (idx < len && d[idx] != '\0') {
            path::PathBounds::skip_sep(d, len, idx);
            if (idx >= len || d[idx] == '\0') break;
            if (path::PathBounds::is_cmd_letter(d[idx])) {
                cmd = d[idx++];
            } else if (cmd == 0) {
                break;
            }
            if (cmd == 'Z' || cmd == 'z') {
                pushPt(subX, subY);
                curX = subX; curY = subY;
                lastCtrlX = curX; lastCtrlY = curY;
                isClosed = true;
                lastCmd = cmd;
                cmd = 0;
                continue;
            }
            const bool rel = (cmd >= 'a' && cmd <= 'z');
            const char uc = rel ? static_cast<char>(cmd - ('a' - 'A')) : cmd;
            if (uc == 'M') {
                float x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x) || !path::PathBounds::read_num(d, len, idx, y)) break;
                curX = rel ? (curX + x) : x;
                curY = rel ? (curY + y) : y;
                subX = curX; subY = curY;
                // Handle SVG pattern `M 250,250 m 250,0 a ...`: consecutive M moves start point without line!
                if (pCount == 1u) {
                    px[0] = curX; py[0] = curY; cumLen[0] = 0.0f;
                } else if (pCount == 0u) {
                    pushPt(curX, curY);
                }
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
                cmd = rel ? 'l' : 'L';
            } else if (uc == 'L') {
                float x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x) || !path::PathBounds::read_num(d, len, idx, y)) break;
                curX = rel ? (curX + x) : x;
                curY = rel ? (curY + y) : y;
                pushPt(curX, curY);
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'H') {
                float x = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x)) break;
                curX = rel ? (curX + x) : x;
                pushPt(curX, curY);
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'V') {
                float y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, y)) break;
                curY = rel ? (curY + y) : y;
                pushPt(curX, curY);
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
            } else if (uc == 'C') {
                float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f, x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x1) || !path::PathBounds::read_num(d, len, idx, y1) ||
                    !path::PathBounds::read_num(d, len, idx, x2) || !path::PathBounds::read_num(d, len, idx, y2) ||
                    !path::PathBounds::read_num(d, len, idx, x)  || !path::PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x1 += bx; y1 += by; x2 += bx; y2 += by; x += bx; y += by; }
                emitCubic(bx, by, x1, y1, x2, y2, x, y);
                lastCtrlX = x2; lastCtrlY = y2;
                curX = x; curY = y;
                lastCmd = cmd;
            } else if (uc == 'S') {
                float x2 = 0.0f, y2 = 0.0f, x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x2) || !path::PathBounds::read_num(d, len, idx, y2) ||
                    !path::PathBounds::read_num(d, len, idx, x)  || !path::PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                const bool prevC = (lastCmd == 'C' || lastCmd == 'c' || lastCmd == 'S' || lastCmd == 's');
                const float x1 = prevC ? (2.0f * bx - lastCtrlX) : bx;
                const float y1 = prevC ? (2.0f * by - lastCtrlY) : by;
                if (rel) { x2 += bx; y2 += by; x += bx; y += by; }
                emitCubic(bx, by, x1, y1, x2, y2, x, y);
                lastCtrlX = x2; lastCtrlY = y2;
                curX = x; curY = y;
                lastCmd = cmd;
            } else if (uc == 'Q') {
                float x1 = 0.0f, y1 = 0.0f, x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x1) || !path::PathBounds::read_num(d, len, idx, y1) ||
                    !path::PathBounds::read_num(d, len, idx, x)  || !path::PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x1 += bx; y1 += by; x += bx; y += by; }
                emitQuad(bx, by, x1, y1, x, y);
                lastCtrlX = x1; lastCtrlY = y1;
                curX = x; curY = y;
                lastCmd = cmd;
            } else if (uc == 'T') {
                float x = 0.0f, y = 0.0f;
                if (!path::PathBounds::read_num(d, len, idx, x) || !path::PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                const bool prevQ = (lastCmd == 'Q' || lastCmd == 'q' || lastCmd == 'T' || lastCmd == 't');
                const float x1 = prevQ ? (2.0f * bx - lastCtrlX) : bx;
                const float y1 = prevQ ? (2.0f * by - lastCtrlY) : by;
                if (rel) { x += bx; y += by; }
                emitQuad(bx, by, x1, y1, x, y);
                lastCtrlX = x1; lastCtrlY = y1;
                curX = x; curY = y;
                lastCmd = cmd;
            } else if (uc == 'A') {
                float rx = 0.0f, ry = 0.0f, xRot = 0.0f, x = 0.0f, y = 0.0f;
                int largeArc = 0, sweep = 0;
                if (!path::PathBounds::read_num(d, len, idx, rx) || !path::PathBounds::read_num(d, len, idx, ry) ||
                    !path::PathBounds::read_num(d, len, idx, xRot) || !path::PathBounds::read_flag(d, len, idx, largeArc) ||
                    !path::PathBounds::read_flag(d, len, idx, sweep) || !path::PathBounds::read_num(d, len, idx, x) ||
                    !path::PathBounds::read_num(d, len, idx, y)) break;
                const float bx = curX, by = curY;
                if (rel) { x += bx; y += by; }
                emitArc(bx, by, rx, ry, xRot, largeArc, sweep, x, y);
                curX = x; curY = y;
                lastCtrlX = curX; lastCtrlY = curY;
                lastCmd = cmd;
            } else {
                break;
            }
        }

        if (pCount < 2u) return false;
        const float L = cumLen[pCount - 1u];
        if (!(L > 1e-4f)) return false;

        // Detect geometric closure even when SVG omits explicit 'Z' (e.g. 2-arc circle path!)
        const float closeDx = px[pCount - 1u] - px[0];
        const float closeDy = py[pCount - 1u] - py[0];
        if ((closeDx * closeDx + closeDy * closeDy) < 1.0f) {
            isClosed = true;
        }

        // Compute tight bounding box if explicit viewBox not supplied
        float minX = px[0], minY = py[0], maxX = px[0], maxY = py[0];
        for (u32 i = 1u; i < pCount; ++i) {
            minX = std::min(minX, px[i]);
            minY = std::min(minY, py[i]);
            maxX = std::max(maxX, px[i]);
            maxY = std::max(maxY, py[i]);
        }

        if (explicitVb && explicitVb[2] > explicitVb[0] && explicitVb[3] > explicitVb[1]) {
            vbMinX = explicitVb[0];
            vbMinY = explicitVb[1];
            vbW    = explicitVb[2] - explicitVb[0];
            vbH    = explicitVb[3] - explicitVb[1];
            hasExplicitVb = 1u;
        } else {
            vbMinX = minX;
            vbMinY = minY;
            vbW    = std::max(1.0f, maxX - minX);
            vbH    = std::max(1.0f, maxY - minY);
            hasExplicitVb = 0u;
        }

        // Resample polyline into 256+1 uniform arc-length LUT entries with smooth unit tangents
        const float stepLen = L / static_cast<float>(kLutSamples);
        u32 segIdx = 0u;
        for (u32 m = 0u; m <= kLutSamples; ++m) {
            const float targetS = (m == kLutSamples) ? L : (static_cast<float>(m) * stepLen);
            while (segIdx + 1u < pCount - 1u && cumLen[segIdx + 1u] < targetS) {
                ++segIdx;
            }
            const float s0 = cumLen[segIdx];
            const float s1 = cumLen[segIdx + 1u];
            const float span = std::max(1e-6f, s1 - s0);
            const float t = std::clamp((targetS - s0) / span, 0.0f, 1.0f);
            const float x = px[segIdx] + (px[segIdx + 1u] - px[segIdx]) * t;
            const float y = py[segIdx] + (py[segIdx + 1u] - py[segIdx]) * t;
            samples[m] = Vec4f{ x, y, 1.0f, 0.0f };
        }
        if (isClosed) {
            samples[kLutSamples] = samples[0];
        }

        // Central-difference smooth unit tangents (C1 continuous across segment boundaries!)
        for (u32 m = 0u; m <= kLutSamples; ++m) {
            u32 prev = (m > 0u) ? (m - 1u) : (isClosed ? (kLutSamples - 1u) : 0u);
            u32 next = (m < kLutSamples) ? (m + 1u) : (isClosed ? 1u : kLutSamples);
            if (isClosed && m == kLutSamples) {
                prev = kLutSamples - 1u;
                next = 1u;
            }
            const float dx = samples[next].x - samples[prev].x;
            const float dy = samples[next].y - samples[prev].y;
            const float l  = std::sqrt(dx * dx + dy * dy + 1e-12f);
            samples[m].z = dx / l;
            samples[m].w = dy / l;
        }

        const bool effWrap = hasForceWrap ? forceWrap : isClosed;
        totalLength    = L;
        invStep        = static_cast<float>(kLutSamples) / L;
        startOffsetVal = startOffVal;
        startOffsetPct = startOffIsPct ? 1.0f : 0.0f;
        sideSign       = (side < 0.0f) ? -1.0f : 1.0f;
        baselineShift  = baseShift;
        wrapFloat      = effWrap ? 1.0f : 0.0f;
        wrapMaskU32    = effWrap ? 0xFFFFFFFFu : 0u;
        anchorFactor   = anchorFac;
        flags          = isClosed ? 1u : 0u;
        valid          = 1u;
        return true;
    }
};
static_assert(alignof(ArcCurve) == 64 && std::is_trivially_copyable_v<ArcCurve>);

// ============================================================================
// 2. CurveArena: Lazy Existence-Driven Curved-Text Store (0B when unused!)
// ============================================================================
class alignas(64) CurveArena {
public:
    inline void clear() noexcept {
        activeBB_.clear();
        count_ = 0u;
    }

    inline void clear_slot(u32 slot) noexcept {
        activeBB_.clear_bit(slot);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has(u32 slot) const noexcept {
        return activeBB_.test_bit(slot);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool any() const noexcept {
        return activeBB_.any();
    }

    [[nodiscard]] inline const ArcCurve* find(u32 slot) const noexcept {
        if (!activeBB_.test_bit(slot)) return nullptr;
        const u32 idx = slotToIdx_[slot];
        return (idx < count_) ? &pool_[idx] : nullptr;
    }

    [[nodiscard]] inline ArcCurve* find_mut(u32 slot) noexcept {
        if (!activeBB_.test_bit(slot)) return nullptr;
        const u32 idx = slotToIdx_[slot];
        return (idx < count_) ? &pool_[idx] : nullptr;
    }

    inline ArcCurve& emplace(u32 slot) noexcept {
        if (slot >= slotToIdx_.capacity()) [[unlikely]] {
            slotToIdx_.ensure_capacity(slot + 1u, INVALID_U32);
        }
        if (activeBB_.test_bit(slot) && slotToIdx_[slot] < count_) {
            return pool_[slotToIdx_[slot]];
        }
        const u32 idx = count_++;
        if (count_ > pool_.capacity()) [[unlikely]] {
            pool_.ensure_zeroed(count_);
        }
        slotToIdx_[slot] = idx;
        activeBB_.set_bit(slot, true);
        return pool_[idx];
    }

private:
    DefaultSlotMask              activeBB_{};
    MultiArray<u32[], 0>         slotToIdx_{};
    MultiArray<ArcCurve[], 0>    pool_{};
    u32                          count_ = 0u;
};

} // namespace curve_path
} // namespace stockcut
