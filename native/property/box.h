// ============================================================================
// native/property/box.h
// PURE-MATH CSS BOX ALGEBRA & CHANNEL-FIRST MASKING KERNELS
// ----------------------------------------------------------------------------
// Implements Axioms A1, A2, A3, A4 (math/01_css_box_algebra.md) & C3
// (math/03_unified_geometry_monoid.md):
//   - BoxPad (16B alignas(16)): Dual Border/Content Box conservation for Text
//   - apply_scoped_margin()   : 0-if, 0-for Scoped Margin Functor (inDiv only)
//   - solve_axis_margin_auto(): 0-if, 0-for Branchless Auto-Margin Solver
//   - resolve_text_boxes()    : 0-if, 0-for Border <-> Content box projection
//   - split_css_shorthand_tokens(): Paren-depth-preserving 1..4 CSS tokenizer
//   - eval_mask_channel()     : 0-if, 0-for Channel-First Dot-Product Masking
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/parse.h"
#include <algorithm>
#include <cmath>
#include <type_traits>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace box {

// ============================================================================
// 1. BoxPad (16 Bytes = 1 SIMD128 register: [top, right, bottom, left])
//    Lazy Sparse storage in Scene -> 0 bytes when text has no padding!
// ============================================================================
struct alignas(16) BoxPad {
    float top    = 0.0f;
    float right  = 0.0f;
    float bottom = 0.0f;
    float left   = 0.0f;

    [[nodiscard]] [[gnu::always_inline]] constexpr float horiz() const noexcept { return left + right; }
    [[nodiscard]] [[gnu::always_inline]] constexpr float vert()  const noexcept { return top + bottom; }
    [[nodiscard]] [[gnu::always_inline]] constexpr bool  any()   const noexcept {
        return (top > 0.0f) | (right > 0.0f) | (bottom > 0.0f) | (left > 0.0f);
    }

    [[nodiscard]] [[gnu::always_inline]] constexpr BoxPad scaled(float sx, float sy) const noexcept {
        return BoxPad{ top * sy, right * sx, bottom * sy, left * sx };
    }
};
static_assert(sizeof(BoxPad) == 16 && alignof(BoxPad) == 16 &&
              std::is_standard_layout_v<BoxPad> && std::is_trivially_copyable_v<BoxPad>);

// ============================================================================
// 2. AXIOM A1: Scoped Margin Functor — Margin ONLY exists when inside a `div`!
//    Runtime branches: 0 if, 0 for.
// ============================================================================
[[gnu::always_inline]] inline void apply_scoped_margin(
    bool inDiv,
    double margin[4],
    bool marginAuto[4]
) noexcept {
    const double chi = static_cast<double>(inDiv);
    margin[0] *= chi;
    margin[1] *= chi;
    margin[2] *= chi;
    margin[3] *= chi;
    marginAuto[0] = marginAuto[0] & inDiv;
    marginAuto[1] = marginAuto[1] & inDiv;
    marginAuto[2] = marginAuto[2] & inDiv;
    marginAuto[3] = marginAuto[3] & inDiv;
}

// ============================================================================
// 3. AXIOM A2: Branchless Auto-Margin Solver (1 Axis, all 4 auto states)
//    Runtime branches: 0 if, 0 for, 0 divisions.
//    Given slot [slotStart, slotStart + slotSize], itemSize, fixed margins
//    (mStart, mEnd) and auto flags (autoStart, autoEnd):
//      eff_k = (1 - a_k) * m_k
//      free  = max(0, slotSize - itemSize - eff_0 - eff_1)
//      mStart* = eff_0 + a_0 * kAutoShare[a_0 | (a_1 << 1)] * free
//      mEnd*   = eff_1 + a_1 * kAutoShare[a_0 | (a_1 << 1)] * free
// ============================================================================
struct AxisMarginResult {
    double pos;
    double resolvedStart;
    double resolvedEnd;
};

[[nodiscard]] [[gnu::always_inline]] inline AxisMarginResult solve_axis_margin_auto(
    double slotStart,
    double slotSize,
    double itemSize,
    double mStart,
    double mEnd,
    bool autoStart,
    bool autoEnd
) noexcept {
    static constexpr double kAutoShare[4] = { 0.0, 1.0, 1.0, 0.5 };
    const u32 a0 = static_cast<u32>(autoStart);
    const u32 a1 = static_cast<u32>(autoEnd);
    const double f0 = static_cast<double>(a0);
    const double f1 = static_cast<double>(a1);
    const double fixed0 = (1.0 - f0) * mStart;
    const double fixed1 = (1.0 - f1) * mEnd;
    const double rawFree = slotSize - itemSize - fixed0 - fixed1;
    const double freeSpace = rawFree * static_cast<double>(rawFree > 0.0);
    const double share = kAutoShare[a0 | (a1 << 1u)] * freeSpace;
    const double rStart = fixed0 + f0 * share;
    const double rEnd   = fixed1 + f1 * share;
    return AxisMarginResult{ slotStart + rStart, rStart, rEnd };
}

// ============================================================================
// 4. AXIOM A3: Dual Border / Content Box Conservation for Text Padding
//    Runtime branches: 0 if, 0 for.
//    Computes exact Border Box & Content Box preserving anchor (ax, ay).
// ============================================================================
struct ResolvedTextBoxes {
    float borderX, borderY, borderW, borderH;
    float contentX, contentY, contentW, contentH;
};

[[nodiscard]] [[gnu::always_inline]] inline ResolvedTextBoxes resolve_text_boxes(
    float boundsX, float boundsY, float boundsW, float boundsH,
    float contentMeasW, float contentMeasH,
    float anchorX, float anchorY,
    bool hasExplicitW, bool hasExplicitH,
    const BoxPad& pad
) noexcept {
    const float padH = pad.horiz();
    const float padV = pad.vert();
    const float hasMeasW = static_cast<float>(contentMeasW > 0.0f);
    const float hasMeasH = static_cast<float>(contentMeasH > 0.0f);
    const float autoW = hasMeasW * (contentMeasW + padH) + (1.0f - hasMeasW) * boundsW;
    const float autoH = hasMeasH * (contentMeasH + padV) + (1.0f - hasMeasH) * boundsH;
    const float expW = static_cast<float>(hasExplicitW);
    const float expH = static_cast<float>(hasExplicitH);

    const float borderW = expW * boundsW + (1.0f - expW) * autoW;
    const float borderH = expH * boundsH + (1.0f - expH) * autoH;
    const float originX = boundsX + anchorX * boundsW;
    const float originY = boundsY + anchorY * boundsH;
    const float borderX = expW * boundsX + (1.0f - expW) * (originX - anchorX * borderW);
    const float borderY = expH * boundsY + (1.0f - expH) * (originY - anchorY * borderH);

    const float rawCW = borderW - padH;
    const float rawCH = borderH - padV;
    const float contentW = rawCW * static_cast<float>(rawCW > 0.0f);
    const float contentH = rawCH * static_cast<float>(rawCH > 0.0f);
    return ResolvedTextBoxes{
        borderX, borderY, borderW, borderH,
        borderX + pad.left, borderY + pad.top, contentW, contentH
    };
}

// ============================================================================
// 5. AXIOM A4: Parenthesis-Depth-Preserving CSS Shorthand Tokenizer (1..4 toks)
//    Handles `calc(10px + 2%) auto`, `clamp(8px, 2vw, 24px) -10px`, etc.
//    Static 4x4 CSS side index map Pi[count-1][side] eliminates tc if-else chain!
// ============================================================================
inline constexpr u8 kShorthandSideMap[4][4] = {
    { 0u, 0u, 0u, 0u }, // 1 value : T=0, R=0, B=0, L=0
    { 0u, 1u, 0u, 1u }, // 2 values: T=0, R=1, B=0, L=1
    { 0u, 1u, 2u, 1u }, // 3 values: T=0, R=1, B=2, L=1
    { 0u, 1u, 2u, 3u }  // 4 values: T=0, R=1, B=2, L=3
};

[[nodiscard]] inline u32 split_css_shorthand_tokens(
    StringSpan sp,
    StringSpan outToks[4]
) noexcept {
    sp = trim_span(sp);
    u32 tc = 0u;
    u32 cur = 0u;
    while (cur < sp.length && tc < 4u) {
        while (cur < sp.length && is_ascii_space(sp.data[cur])) ++cur;
        if (cur >= sp.length) break;
        const u32 st = cur;
        u32 depth = 0u;
        while (cur < sp.length) {
            const char ch = sp.data[cur];
            if (ch == '(') {
                ++depth;
            } else if (ch == ')') {
                depth -= static_cast<u32>(depth > 0u);
            } else if (depth == 0u && is_ascii_space(ch)) {
                break;
            }
            ++cur;
        }
        outToks[tc++] = StringSpan{ sp.data + st, cur - st };
    }
    return tc;
}

// ============================================================================
// 6. AXIOM C3: Channel-First Masking Algebra (0 if, 0 for — 1 Dot + FMA!)
//    Unifies None, Alpha, InvAlpha, Luminance (Rec.709), InvLuminance.
// ============================================================================
enum class MaskChannel : u8 {
    None         = 0u,
    Alpha        = 1u,
    InvAlpha     = 2u,
    Luminance    = 3u,
    InvLuminance = 4u,
    Count        = 5u
};

struct alignas(16) MaskChannelWeight {
    float wr, wg, wb, wa;
    float bias;
    float pad0, pad1, pad2;
};
static_assert(sizeof(MaskChannelWeight) == 32);

inline constexpr MaskChannelWeight kMaskChannelWeights[5] = {
    {  0.0000f,  0.0000f,  0.0000f,  0.0f, 1.0f, 0.0f, 0.0f, 0.0f }, // None (identity = 1.0)
    {  0.0000f,  0.0000f,  0.0000f,  1.0f, 0.0f, 0.0f, 0.0f, 0.0f }, // Alpha
    {  0.0000f,  0.0000f,  0.0000f, -1.0f, 1.0f, 0.0f, 0.0f, 0.0f }, // InvAlpha
    {  0.2126f,  0.7152f,  0.0722f,  0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, // Luminance
    { -0.2126f, -0.7152f, -0.0722f,  0.0f, 1.0f, 0.0f, 0.0f, 0.0f }  // InvLuminance
};

[[nodiscard]] [[gnu::always_inline]] inline float eval_mask_channel(
    float r, float g, float b, float a,
    MaskChannel mode,
    float baseAlpha
) noexcept {
    const u32 idx = static_cast<u32>(mode) * static_cast<u32>(static_cast<u32>(mode) < 5u);
    const MaskChannelWeight& w = kMaskChannelWeights[idx];
    const float raw = r * w.wr + g * w.wg + b * w.wb + a * w.wa + w.bias;
    const float lo  = raw * static_cast<float>(raw > 0.0f);
    const float cl  = lo + (1.0f - lo) * static_cast<float>(lo > 1.0f);
    return baseAlpha * cl;
}

} // namespace box
} // namespace stockcut
