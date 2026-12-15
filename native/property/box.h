// ============================================================================
// native/property/box.h
// PURE-MATH CSS BOX ALGEBRA & CHANNEL-FIRST MASKING KERNELS
// ----------------------------------------------------------------------------
// Implements Axioms A1, A2, A3, A4 (math/01_css_box_algebra.md) & C3
// (math/03_unified_geometry_monoid.md):
//   - BoxPad = Vec4f (16B alignas(16)): Dual Border/Content Box conservation
//   - apply_scoped_margin()   : 0-if, 0-for Scoped Margin Functor (inDiv only)
//   - solve_axis_margin_auto(): 0-if, 0-for Branchless Auto-Margin Solver
//   - resolve_text_boxes()    : 0-if, 0-for Border <-> Content box projection
//   - split_css_shorthand_tokens(): Paren-depth-preserving 1..4 CSS tokenizer
//   - eval_mask_channel()     : 0-if, 0-for Channel-First Dot-Product Masking
//   - eval_porter_duff()      : 0-if, 0-for SIMD128 Boolean Compositing
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/ds.h"
#include "../core/parse.h"
#include "block.h"
#include <algorithm>
#include <cmath>
#include <type_traits>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace box {

// ============================================================================
// 1. BoxPad = Anonymous Vec4f [x=top, y=right, z=bottom, w=left] (16B SIMD128)
//    Lazy Sparse storage in Scene -> 0 bytes when text has no padding!
// ============================================================================
using BoxPad = Vec4f;
static_assert(sizeof(BoxPad) == 16 && alignof(BoxPad) == 16 &&
              std::is_standard_layout_v<BoxPad> && std::is_trivially_copyable_v<BoxPad>);

[[nodiscard]] [[gnu::always_inline]] inline constexpr float pad_horiz(const BoxPad& p) noexcept {
    return p.w + p.y;
}
[[nodiscard]] [[gnu::always_inline]] inline constexpr float pad_vert(const BoxPad& p) noexcept {
    return p.x + p.z;
}
[[nodiscard]] [[gnu::always_inline]] inline constexpr bool pad_any(const BoxPad& p) noexcept {
    return (p.x > 0.0f) | (p.y > 0.0f) | (p.z > 0.0f) | (p.w > 0.0f);
}
[[nodiscard]] [[gnu::always_inline]] inline constexpr BoxPad pad_scaled(
    const BoxPad& p, float sx, float sy
) noexcept {
    return BoxPad{ p.x * sy, p.y * sx, p.z * sy, p.w * sx };
}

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
// Anonymous 3-scalar axis solution: [0]=pos, [1]=resolvedStart, [2]=resolvedEnd
using AxisMargin = MultiArray<double, 3>;

[[nodiscard]] [[gnu::always_inline]] inline AxisMargin solve_axis_margin_auto(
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
    return AxisMargin{ { slotStart + rStart, rStart, rEnd } };
}

// ============================================================================
// 4. AXIOM A3: Dual Border / Content Box Conservation for Text Padding
//    Runtime branches: 0 if, 0 for.
//    Anonymous 2xVec4f: [0]={borderX, borderY, borderW, borderH},
//                       [1]={contentX, contentY, contentW, contentH}.
// ============================================================================
using TextBoxes = MultiArray<Vec4f, 2>;

[[nodiscard]] [[gnu::always_inline]] inline TextBoxes resolve_text_boxes(
    float boundsX, float boundsY, float boundsW, float boundsH,
    float contentMeasW, float contentMeasH,
    float anchorX, float anchorY,
    bool hasExplicitW, bool hasExplicitH,
    const BoxPad& pad
) noexcept {
    const float padH = pad_horiz(pad);
    const float padV = pad_vert(pad);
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
    return TextBoxes{ {
        Vec4f{ borderX, borderY, borderW, borderH },
        Vec4f{ borderX + pad.w, borderY + pad.x, contentW, contentH }
    } };
}

// Pure Arithmetic Block-to-Bake Text Box Solver (Axiom F6: 0 if, 0 for, 0 alloc, 100% get_value!)
// Reads directly from frozen TextBlock registers reg[0..3] (x0,y0,x1,y1) & reg[7..8] (anchorX,anchorY).
[[nodiscard]] [[gnu::always_inline]] inline TextBoxes solve_text_block_boxes(
    const Block<24, 1>& tb,
    float contentMeasW,
    float contentMeasH,
    bool hasExplicitW,
    bool hasExplicitH,
    const BoxPad& pad
) noexcept {
    const Vec4f r = tb.template get_value<Vec4f, 0u>();
    return resolve_text_boxes(
        r.x, r.y, r.z - r.x, r.w - r.y,
        contentMeasW, contentMeasH,
        tb.template get_value<float, 7u>(), tb.template get_value<float, 8u>(),
        hasExplicitW, hasExplicitH,
        pad);
}

// Pure Arithmetic Register-to-Bake Projection (Axiom F6: 0 if, 0 for, 100% get_value/set_value SIMD128!)
// Projects frozen Block<24,1> registers straight into FrameBlock<12,1> without leaking Path DATA_HASH into TEXT_BG.
template <bool IsText = true>
[[gnu::always_inline]] inline void project_block_to_frame(
    const Block<24, 1>& src,
    Block<12, 1>& dstBake
) noexcept {
    dstBake.template set_value<0u>(src.template get_value<Vec4f, 0u>());
    dstBake.template set_value<4u>(src.template get_value<float, 4u>());
    dstBake.template set_value<6u>(src.template get_value<float, 6u>());
    dstBake.template set_value<9u>(src.template get_value<u32, 16u>());
    if constexpr (IsText) {
        dstBake.template set_value<10u>(src.template get_value<u32, 18u>());
    } else {
        dstBake.template set_value<10u>(0u);
    }
}

// Pure Arithmetic W3C CSS Box Inset-to-Frame Writer (Axiom A5 -> FrameBlock, 0 if, 0 for, 100% set_value!)
// Matches W3C §10.3.7 including over-constrained (hasL && hasR && hasW -> effAnc = 0) & non-negative size clamp.
[[gnu::always_inline]] inline void solve_box_inset_to_frame(
    float parentX, float parentY, float parentW, float parentH,
    float leftPx, float topPx, float rightPx, float bottomPx,
    float explicitW, float explicitH,
    bool hasL, bool hasT, bool hasR, bool hasB,
    bool hasW, bool hasH,
    float anchorX, float anchorY,
    Block<12, 1>& outBake
) noexcept {
    const float bothX    = static_cast<float>(hasL & hasR);
    const float stretchX = static_cast<float>(hasL & hasR & !hasW);
    const float rPinX    = static_cast<float>(!hasL & hasR);
    const float lPinX    = 1.0f - stretchX - rPinX;
    const float rawStrW  = parentW - leftPx - rightPx;
    const float strW     = rawStrW * static_cast<float>(rawStrW > 0.0f);
    const float clExpW   = explicitW * static_cast<float>(explicitW > 0.0f);
    const float w        = stretchX * strW + (1.0f - stretchX) * clExpW;
    const float effAncX  = (1.0f - bothX) * anchorX;
    const float x0       = parentX + lPinX * (leftPx - effAncX * w)
                                   + rPinX * (parentW - rightPx - w)
                                   + stretchX * leftPx;

    const float bothY    = static_cast<float>(hasT & hasB);
    const float stretchY = static_cast<float>(hasT & hasB & !hasH);
    const float bPinY    = static_cast<float>(!hasT & hasB);
    const float tPinY    = 1.0f - stretchY - bPinY;
    const float rawStrH  = parentH - topPx - bottomPx;
    const float strH     = rawStrH * static_cast<float>(rawStrH > 0.0f);
    const float clExpH   = explicitH * static_cast<float>(explicitH > 0.0f);
    const float h        = stretchY * strH + (1.0f - stretchY) * clExpH;
    const float effAncY  = (1.0f - bothY) * anchorY;
    const float y0       = parentY + tPinY * (topPx - effAncY * h)
                                   + bPinY * (parentH - bottomPx - h)
                                   + stretchY * topPx;

    outBake.template set_value<0u>(Vec4f{ x0, y0, x0 + w, y0 + h });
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

// Anonymous 16B-aligned Vec4f weight bank [5][2]:
//   [m][0] = { wr, wg, wb, wa },  [m][1] = { bias, 0, 0, 0 }
inline constexpr Vec4f kMaskChannelWeights[5][2] = {
    { {  0.0000f,  0.0000f,  0.0000f,  0.0f }, { 1.0f, 0.0f, 0.0f, 0.0f } }, // None (identity = 1.0)
    { {  0.0000f,  0.0000f,  0.0000f,  1.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } }, // Alpha
    { {  0.0000f,  0.0000f,  0.0000f, -1.0f }, { 1.0f, 0.0f, 0.0f, 0.0f } }, // InvAlpha
    { {  0.2126f,  0.7152f,  0.0722f,  0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } }, // Luminance
    { { -0.2126f, -0.7152f, -0.0722f,  0.0f }, { 1.0f, 0.0f, 0.0f, 0.0f } }  // InvLuminance
};

[[nodiscard]] [[gnu::always_inline]] inline float eval_mask_channel(
    float r, float g, float b, float a,
    MaskChannel mode,
    float baseAlpha
) noexcept {
    const u32 idx = static_cast<u32>(mode) * static_cast<u32>(static_cast<u32>(mode) < 5u);
    const Vec4f& w = kMaskChannelWeights[idx][0];
    const float raw = r * w.x + g * w.y + b * w.z + a * w.w + kMaskChannelWeights[idx][1].x;
    const float lo  = raw * static_cast<float>(raw > 0.0f);
    const float cl  = lo + (1.0f - lo) * static_cast<float>(lo > 1.0f);
    return baseAlpha * cl;
}

// ============================================================================
// 7. AXIOM E2: Porter-Duff Boolean Compositing Algebra (0 if, 0 for, 0 switch!)
//    Anonymous 16B-aligned Vec4f weight bank [13][2]:
//      [m][0] = { cs1, csDa, cd1, cdSa } -> F_src = cs1 + csDa*dstA, F_dst = cd1 + cdSa*srcA
//      [m][1] = { as1, asDa, ad1, adSa } -> A_src = as1 + asDa*dstA, A_dst = ad1 + adSa*srcA
// ============================================================================
inline constexpr Vec4f kPorterDuffWeights[13][2] = {
    { { 1.0f,  0.0f, 1.0f, -1.0f }, { 1.0f,  0.0f, 1.0f, -1.0f } }, //  0: Normal / Union (SrcOver)
    { { 1.0f,  0.0f, 1.0f, -1.0f }, { 1.0f,  0.0f, 1.0f, -1.0f } }, //  1: Invert (RGB-dependent; Over fallback)
    { { 1.0f,  0.0f, 1.0f, -1.0f }, { 1.0f,  0.0f, 1.0f, -1.0f } }, //  2: Multiply (RGB-dependent; Over fallback)
    { { 1.0f,  0.0f, 1.0f, -1.0f }, { 1.0f,  0.0f, 1.0f, -1.0f } }, //  3: Screen (RGB-dependent; Over fallback)
    { { 1.0f,  0.0f, 1.0f,  0.0f }, { 0.0f,  0.0f, 1.0f,  0.0f } }, //  4: Add (Additive)
    { { 0.0f,  0.0f, 1.0f, -1.0f }, { 0.0f,  0.0f, 1.0f, -1.0f } }, //  5: Erase / Subtract (A \ B, dst-out)
    { { 1.0f,  0.0f, 1.0f, -1.0f }, { 1.0f,  0.0f, 1.0f, -1.0f } }, //  6: Shader (Over fallback)
    { { 0.0f,  1.0f, 1.0f, -1.0f }, { 0.0f,  0.0f, 1.0f,  0.0f } }, //  7: Sweep (Light Sweep replace, source-atop)
    { { 0.0f,  1.0f, 1.0f,  0.0f }, { 0.0f,  0.0f, 1.0f,  0.0f } }, //  8: SweepAdd (Light Sweep glow, atop-add)
    { { 0.0f,  1.0f, 0.0f,  0.0f }, { 0.0f,  1.0f, 0.0f,  0.0f } }, //  9: Intersect (B inside A, source-in)
    { { 0.0f,  0.0f, 0.0f,  1.0f }, { 0.0f,  0.0f, 0.0f,  1.0f } }, // 10: Clip (A inside B, dst-in)
    { { 1.0f, -1.0f, 0.0f,  0.0f }, { 1.0f, -1.0f, 0.0f,  0.0f } }, // 11: SubtractInv (B \ A, source-out)
    { { 1.0f, -1.0f, 1.0f, -1.0f }, { 1.0f, -1.0f, 1.0f, -1.0f } }  // 12: Exclude (A xor B, xor)
};

[[nodiscard]] [[gnu::always_inline]] inline Vec4f eval_porter_duff(
    const Vec4f& dst,
    const Vec4f& src,
    u8 blendVal
) noexcept {
    const u32 idx = static_cast<u32>(blendVal) * static_cast<u32>(blendVal < 13u);
    const Vec4f& wc = kPorterDuffWeights[idx][0];
    const Vec4f& wa = kPorterDuffWeights[idx][1];
    const float fs = wc.x + wc.y * dst.w;
    const float fd = wc.z + wc.w * src.w;
    const float as = wa.x + wa.y * dst.w;
    const float ad = wa.z + wa.w * src.w;
#if defined(__wasm_simd128__)
    const v128_t vSrc = wasm_v128_load(&src);
    const v128_t vDst = wasm_v128_load(&dst);
    const v128_t vFs  = wasm_f32x4_make(fs, fs, fs, as);
    const v128_t vFd  = wasm_f32x4_make(fd, fd, fd, ad);
    const v128_t vRaw = wasm_f32x4_add(wasm_f32x4_mul(vSrc, vFs), wasm_f32x4_mul(vDst, vFd));
    const v128_t vCl  = wasm_f32x4_pmin(wasm_f32x4_splat(1.0f),
                                        wasm_f32x4_pmax(wasm_f32x4_splat(0.0f), vRaw));
    Vec4f out{};
    wasm_v128_store(&out, vCl);
    return out;
#else
    const float rr  = src.x * fs + dst.x * fd;
    const float rg  = src.y * fs + dst.y * fd;
    const float rb  = src.z * fs + dst.z * fd;
    const float ra  = src.w * as + dst.w * ad;
    const float cr0 = rr * static_cast<float>(rr > 0.0f);
    const float cg0 = rg * static_cast<float>(rg > 0.0f);
    const float cb0 = rb * static_cast<float>(rb > 0.0f);
    const float ca0 = ra * static_cast<float>(ra > 0.0f);
    return Vec4f{
        cr0 + (1.0f - cr0) * static_cast<float>(cr0 > 1.0f),
        cg0 + (1.0f - cg0) * static_cast<float>(cg0 > 1.0f),
        cb0 + (1.0f - cb0) * static_cast<float>(cb0 > 1.0f),
        ca0 + (1.0f - ca0) * static_cast<float>(ca0 > 1.0f)
    };
#endif
}

// ============================================================================
// 8. AXIOM E3: Transition Cut-Point Interval Algebra (0 if, 0 for, 0 switch!)
//    Returns anonymous 2-lane MultiArray<double, 2> = { t0, t1 } (0 new structs!).
// ============================================================================
using Window = MultiArray<double, 2>;

[[nodiscard]] [[gnu::always_inline]] inline Window solve_transition_window(
    double sA, double eA, double sB, double eB,
    double durationMs, double align, bool isDual
) noexcept {
    (void)sB;
    const double aLo   = align * static_cast<double>(align > 0.0);
    const double a     = aLo + (1.0 - aLo) * static_cast<double>(aLo > 1.0);
    const double d     = durationMs * static_cast<double>(durationMs > 0.0);
    const double mDual = static_cast<double>(isDual);
    const double effA  = a * mDual + (1.0 - mDual);
    const double raw0  = eA - effA * d;
    const double raw1  = eA + (1.0 - effA) * d;
    const double t0    = raw0 + (sA - raw0) * static_cast<double>(sA > raw0);
    const double hiB   = eB * mDual + eA * (1.0 - mDual);
    const double t1    = raw1 + (hiB - raw1) * static_cast<double>(hiB < raw1);
    return Window{{ t0, t1 }};
}

// ============================================================================
// 9. AXIOM A5: Unified 1D CSS Spatial Box Constraint Algebra (0 if, 0 for, 0 sw!)
//    Unifies W3C CSS Visual Formatting Model §10.3.7/§10.6.4 (left/right/top/bottom,
//    inset, dual-edge stretch, margin:auto, min/max clamp, translate/transform
//    anchor) and StockCut's canvas center-anchor law into ONE pure affine kernel!
//    Returns anonymous AxisBox = { pos, size, anchor, isExplicitSize }.
// ============================================================================
using AxisBox = MultiArray<double, 4>;

[[nodiscard]] [[gnu::always_inline]] inline AxisBox solve_axis_box(
    double cbOrigin,
    double cbSize,
    double staticPos,
    double startVal,
    double endVal,
    bool hasStart,
    bool hasEnd,
    double explicitSize,
    double intrinsicSize,
    bool hasSize,
    double minSize,
    double maxSize,
    double mStart,
    double mEnd,
    bool autoStart,
    bool autoEnd,
    bool isCssEdgeFlow,
    double defaultAnchor,
    bool hasAnchorOverride,
    double customAnchor,
    double translatePx
) noexcept {
    const u32 bS = static_cast<u32>(hasStart);
    const u32 bE = static_cast<u32>(hasEnd);
    const u32 bW = static_cast<u32>(hasSize);
    const u32 edgeMask = bS | (bE << 1u);

    const double fS       = static_cast<double>(bS);
    const double fE       = static_cast<double>(bE);
    const double fW       = static_cast<double>(bW);
    const double fAuto0   = static_cast<double>(autoStart);
    const double fAuto1   = static_cast<double>(autoEnd);
    const double fHasAuto = static_cast<double>(autoStart | autoEnd);
    const double fEdge    = static_cast<double>(isCssEdgeFlow);
    const double fOvr     = static_cast<double>(hasAnchorOverride);

    // 1. Exact 3-bit size resolution (explicit > dual-edge stretch > intrinsic) + W3C §5.2 clamp (min beats max)
    const double fixedM0    = (1.0 - fAuto0) * mStart;
    const double fixedM1    = (1.0 - fAuto1) * mEnd;
    const double rawStretch = cbSize - startVal - endVal - fixedM0 - fixedM1;
    const double stretchW   = rawStretch * static_cast<double>(rawStretch > 0.0);
    const double isStretch  = fS * fE * (1.0 - fW);
    const double rawW       = fW * explicitSize + (1.0 - fW) * (isStretch * stretchW + (1.0 - isStretch) * intrinsicSize);
    const double hiW        = rawW + (maxSize - rawW) * static_cast<double>(rawW > maxSize);
    const double loW        = hiW  + (minSize - hiW)  * static_cast<double>(hiW < minSize);
    const double w          = loW  * static_cast<double>(loW > 0.0);
    const double isExpSize  = static_cast<double>(bW | (bS & bE));

    // 2. Auto-margin solutions for whole CB (edgeMask != 3) and dual-edge inset slot (edgeMask == 3)
    const double autoCbPos = solve_axis_margin_auto(
        cbOrigin, cbSize, w, mStart, mEnd, autoStart, autoEnd)[0];
    const double rawSlot = cbSize - startVal - endVal;
    const double slotSize = rawSlot * static_cast<double>(rawSlot > 0.0);
    const double autoInsetPos = solve_axis_margin_auto(
        cbOrigin + startVal, slotSize, w, mStart, mEnd, autoStart, autoEnd)[0];

    // 3. Per-edge-state (pos, anchor) LUT over 4 states:
    //    0: none   (CSS edge -> staticPos; canvas -> CB center; margin:auto -> autoCbPos)
    //    1: start  (left/top -> start-anchored in CSS edge, defaultAnchor in canvas)
    //    2: end    (right/bottom -> ALWAYS end-edge anchored: anchor = 1.0 + cssTranslateShift!)
    //    3: both   (left+right / top+bottom / inset -> W3C §10.3.7 inset slot + auto margin)
    const double baseAnc01 = (1.0 - fEdge) * defaultAnchor;
    const double effAnc01  = fOvr * customAnchor + (1.0 - fOvr) * baseAnc01;
    const double effAnc2   = 1.0 + fOvr * customAnchor;
    const double effAnc3   = fOvr * customAnchor;

    static constexpr double kAutoAnchor[4] = { 0.0, 1.0, 0.0, 0.5 };
    const u32 autoMask = static_cast<u32>(autoStart) | (static_cast<u32>(autoEnd) << 1u);
    const double mDelta1  = fEdge * fixedM0 + (1.0 - fEdge) * (fixedM0 - fixedM1);
    const double p0NoAuto = fEdge * (staticPos - effAnc01 * w + translatePx) +
                            (1.0 - fEdge) * (cbOrigin + 0.5 * cbSize + fixedM0 - fixedM1 - effAnc01 * w + translatePx);
    const double p0       = fHasAuto * (autoCbPos - effAnc3 * w + translatePx) + (1.0 - fHasAuto) * p0NoAuto;
    const double a0       = fHasAuto * (kAutoAnchor[autoMask] + effAnc3) + (1.0 - fHasAuto) * effAnc01;

    // W3C §10.3.7: when only one edge is non-auto (edgeMask 1 or 2), auto margins resolve to 0
    const double p1       = cbOrigin + startVal + mDelta1 - effAnc01 * w + translatePx;
    const double a1       = effAnc01;

    const double p2       = cbOrigin + cbSize - endVal - fixedM1 - effAnc2 * w + translatePx;
    const double a2       = effAnc2;

    const double p3       = autoInsetPos - effAnc3 * w + translatePx;
    const double a3       = effAnc3;

    const double posTab[4] = { p0, p1, p2, p3 };
    const double ancTab[4] = { a0, a1, a2, a3 };
    return AxisBox{{ posTab[edgeMask], w, ancTab[edgeMask], isExpSize }};
}

// AXIOM A5b: Branchless W3C §9.4.3 Relative Offset (left wins over right, top wins over bottom; 0 if, 0 for!)
[[nodiscard]] [[gnu::always_inline]] inline double solve_relative_axis(
    bool isRelative,
    double startVal,
    double endVal,
    bool hasStart,
    bool hasEnd
) noexcept {
    const double fRel = static_cast<double>(isRelative);
    const double fS   = static_cast<double>(hasStart);
    const double fE   = static_cast<double>(hasEnd);
    return fRel * (fS * startVal - (1.0 - fS) * fE * endVal);
}

} // namespace box
} // namespace stockcut
