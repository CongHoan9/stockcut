// ============================================================================
// native/property/law.h
// DIFFERENTIAL-EVOLUTION INVARIANT LAWS & STRICT BLOCK ACCESS (AXIOMS F2, F3, F6)
// ----------------------------------------------------------------------------
// Zero new structs (pure Block<12,1> alias + constexpr MediaType law kernels):
//   - AffineBox = Block<12, 1> (64B = 1 L1 cacheline) storing canonical 6-coeff
//     affine box equations per axis compiled ONCE at Genesis JSON load.
//   - eval_affine_box()          : 0 if, 0 for, 0 hasSize flags!
//   - propagate_delta_translate(): 0 if, 0 for, 1 SIMD128 add_value!
//   - propagate_delta_affine()   : 0 if, 0 for, pure differential propagation!
//   - apply_media_law<MT>()      : Compile-time MediaType specialization (100% get/set_value)
//   - resolve_sharp_text_bg()    : Unified SSOT opacity-modulated sharp text background
// ============================================================================
#pragma once

#include "block.h"
#include "media.h"
#include "text.h"
#include "color.h"
#include <cmath>
#include <type_traits>

namespace stockcut {

// Canonical 64B Affine Box Law Block (0 new structs — pure Block<12, 1> alias!)
// X-axis: reg[0..5] = { alphaW, betaW, gammaW, alphaP, betaP, lambdaP }
// Y-axis: reg[6..11] = { alphaW, betaW, gammaW, alphaP, betaP, lambdaP }
using AffineBox = Block<12, 1>;
static_assert(sizeof(AffineBox) == 64 && alignof(AffineBox) == 16 &&
              std::is_standard_layout_v<AffineBox> && std::is_trivially_copyable_v<AffineBox>,
              "AffineBox must be exact 64B Block<12, 1>");

namespace aff_reg {
    constexpr usize ALPHA_W_X = 0u;  // Parent-width coupling coefficient (1 for stretch, pct for % width, 0 else)
    constexpr usize BETA_W_X  = 1u;  // Constant width offset (px explicit or -(start+end+margins) for stretch)
    constexpr usize GAMMA_W_X = 2u;  // Intrinsic width coupling (1 for auto-sized text/media, 0 for explicit/stretch)
    constexpr usize ALPHA_X   = 3u;  // Parent-width position coupling (0.5 center, 1-endPct right, startPct left)
    constexpr usize BETA_X    = 4u;  // Constant position offset (px)
    constexpr usize LAMBDA_X  = 5u;  // Self-width anchor coupling (0 left, 0.5 center, 1 right)

    constexpr usize ALPHA_W_Y = 6u;
    constexpr usize BETA_W_Y  = 7u;
    constexpr usize GAMMA_W_Y = 8u;
    constexpr usize ALPHA_Y   = 9u;
    constexpr usize BETA_Y    = 10u;
    constexpr usize LAMBDA_Y  = 11u;
} // namespace aff_reg

namespace law {

// Cold Genesis Baker (runs ONCE at JSON ingest): folds W3C CSS box constraints into 6 pure affine floats.
// Hot path NEVER sees hasStart/hasEnd/hasSize/autoStart/autoEnd again!
template <bool IsYAxis = false>
[[gnu::always_inline]] inline void bake_affine_axis(
    AffineBox& out,
    float startPct, float startPx,
    float endPct,   float endPx,
    bool hasStart,  bool hasEnd,
    float sizePct,  float sizePx,
    bool hasSize,
    float mStart,   float mEnd,
    bool autoStart, bool autoEnd,
    bool isCssEdgeFlow,
    float defaultAnchor,
    bool hasAnchorOverride,
    float customAnchor,
    float staticOffPx,
    float translatePx
) noexcept {
    constexpr usize kBase = IsYAxis ? aff_reg::ALPHA_W_Y : aff_reg::ALPHA_W_X;
    static constexpr float kAutoShare[4]  = { 0.0f, 1.0f, 1.0f, 0.5f };
    static constexpr float kAutoAnchor[4] = { 0.0f, 1.0f, 0.0f, 0.5f };

    const u32 bS = static_cast<u32>(hasStart);
    const u32 bE = static_cast<u32>(hasEnd);
    const u32 bW = static_cast<u32>(hasSize);
    const u32 edgeMask = bS | (bE << 1u);
    const u32 autoMask = static_cast<u32>(autoStart) | (static_cast<u32>(autoEnd) << 1u);

    const float fS       = static_cast<float>(bS);
    const float fE       = static_cast<float>(bE);
    const float fW       = static_cast<float>(bW);
    const float fAuto0   = static_cast<float>(autoStart);
    const float fAuto1   = static_cast<float>(autoEnd);
    const float fHasAuto = static_cast<float>(autoStart | autoEnd);
    const float fEdge    = static_cast<float>(isCssEdgeFlow);
    const float fOvr     = static_cast<float>(hasAnchorOverride);

    const float fixedM0  = (1.0f - fAuto0) * mStart;
    const float fixedM1  = (1.0f - fAuto1) * mEnd;
    const float isStretch = fS * fE * (1.0f - fW);
    const float isIntr    = (1.0f - fW) * (1.0f - isStretch);

    // 1. Width affine law: w_raw = alphaW * Pw + betaW + gammaW * intrW
    const float alphaW = fW * sizePct + isStretch * (1.0f - startPct - endPct);
    const float betaW  = fW * sizePx  + isStretch * (-(startPx + endPx + fixedM0 + fixedM1));
    const float gammaW = isIntr;

    // 2. Position affine law across all 4 edge states (0=none, 1=start, 2=end, 3=both)
    const float baseAnc01 = (1.0f - fEdge) * defaultAnchor;
    const float effAnc01  = fOvr * customAnchor + (1.0f - fOvr) * baseAnc01;
    const float effAnc2   = 1.0f + fOvr * customAnchor;
    const float effAnc3   = fOvr * customAnchor;

    const float share    = fAuto0 * kAutoShare[autoMask];
    const float autoAnc  = kAutoAnchor[autoMask];
    const float mDelta1  = fEdge * fixedM0 + (1.0f - fEdge) * (fixedM0 - fixedM1);

    // State 0 (none): auto-margin over CB vs CSS static vs canvas center
    const float aP0NoA   = (1.0f - fEdge) * 0.5f;
    const float bP0NoA   = fEdge * (staticOffPx + translatePx) + (1.0f - fEdge) * (fixedM0 - fixedM1 + translatePx);
    const float aP0      = fHasAuto * share + (1.0f - fHasAuto) * aP0NoA;
    const float bP0      = fHasAuto * (fixedM0 - share * (fixedM0 + fixedM1) + translatePx) + (1.0f - fHasAuto) * bP0NoA;
    const float lam0     = fHasAuto * (autoAnc + effAnc3) + (1.0f - fHasAuto) * effAnc01;

    // State 1 (start only): left/top
    const float aP1      = startPct;
    const float bP1      = startPx + mDelta1 + translatePx;
    const float lam1     = effAnc01;

    // State 2 (end only): right/bottom (right/bottom edge locked!)
    const float aP2      = 1.0f - endPct;
    const float bP2      = -endPx - fixedM1 + translatePx;
    const float lam2     = effAnc2;

    // State 3 (both edges): inset slot [start, Pw - end] + auto-margin
    const float slotPct  = 1.0f - startPct - endPct;
    const float aP3      = startPct + share * slotPct;
    const float bP3      = startPx + fixedM0 + share * (-(startPx + endPx + fixedM0 + fixedM1)) + translatePx;
    const float lam3     = share + effAnc3;

    const float aPTab[4]  = { aP0, aP1, aP2, aP3 };
    const float bPTab[4]  = { bP0, bP1, bP2, bP3 };
    const float lamTab[4] = { lam0, lam1, lam2, lam3 };

    out.template set_value<kBase + 0u>(alphaW);
    out.template set_value<kBase + 1u>(betaW);
    out.template set_value<kBase + 2u>(gammaW);
    out.template set_value<kBase + 3u>(aPTab[edgeMask]);
    out.template set_value<kBase + 4u>(bPTab[edgeMask]);
    out.template set_value<kBase + 5u>(lamTab[edgeMask]);
}

// AXIOM F2 + F6: Pure-Math Invariant Affine Box Evaluator
// ZERO runtime if, ZERO for/while, ZERO existence flags (hasSize/hasLeft/hasRight)!
// Reads 100% via Block::get_value, writes 100% via Block::set_value (SIMD128)!
[[gnu::always_inline]] inline void eval_affine_box(
    const AffineBox& aff,
    const Vec4f& parentBox,
    float intrW,
    float intrH,
    const Vec4f& minMaxWH, // { minW, maxW, minH, maxH } (defaults: { 0, FLT_MAX, 0, FLT_MAX })
    Block<12, 1>& live
) noexcept {
    const float pw = parentBox.z - parentBox.x;
    const float ph = parentBox.w - parentBox.y;

    const float rawW = aff.template get_value<float, aff_reg::ALPHA_W_X>() * pw
                     + aff.template get_value<float, aff_reg::BETA_W_X>()
                     + aff.template get_value<float, aff_reg::GAMMA_W_X>() * intrW;
    const float rawH = aff.template get_value<float, aff_reg::ALPHA_W_Y>() * ph
                     + aff.template get_value<float, aff_reg::BETA_W_Y>()
                     + aff.template get_value<float, aff_reg::GAMMA_W_Y>() * intrH;

    const float hiW = rawW + (minMaxWH.y - rawW) * static_cast<float>(rawW > minMaxWH.y);
    const float loW = hiW  + (minMaxWH.x - hiW)  * static_cast<float>(hiW < minMaxWH.x);
    const float w   = loW  * static_cast<float>(loW > 0.0f);

    const float hiH = rawH + (minMaxWH.w - rawH) * static_cast<float>(rawH > minMaxWH.w);
    const float loH = hiH  + (minMaxWH.z - hiH)  * static_cast<float>(hiH < minMaxWH.z);
    const float h   = loH  * static_cast<float>(loH > 0.0f);

    const float x0 = parentBox.x
                   + aff.template get_value<float, aff_reg::ALPHA_X>() * pw
                   + aff.template get_value<float, aff_reg::BETA_X>()
                   - aff.template get_value<float, aff_reg::LAMBDA_X>() * w;
    const float y0 = parentBox.y
                   + aff.template get_value<float, aff_reg::ALPHA_Y>() * ph
                   + aff.template get_value<float, aff_reg::BETA_Y>()
                   - aff.template get_value<float, aff_reg::LAMBDA_Y>() * h;

    live.template set_value<0u>(Vec4f{ x0, y0, x0 + w, y0 + h });
}

// AXIOM F2 + F6: Pure Translation Delta Propagation (1 SIMD128 instruction: live += delta!)
[[gnu::always_inline]] inline void propagate_delta_translate(
    float dPx,
    float dPy,
    Block<12, 1>& live
) noexcept {
    live.template add_value<0u>(Vec4f{ dPx, dPy, dPx, dPy });
}

// AXIOM F2 + F6: Pure Differential Affine Evolution (0 if, 0 for, 100% get_value / add_value!)
// Propagates parent box delta (dParentBox) and/or intrinsic size delta (dIntrW, dIntrH) directly into live!
[[gnu::always_inline]] inline void propagate_delta_affine(
    const AffineBox& aff,
    const Vec4f& dParentBox, // { dPx0, dPy0, dPx1, dPy1 }
    float dIntrW,
    float dIntrH,
    Block<12, 1>& live
) noexcept {
    const float dPw = dParentBox.z - dParentBox.x;
    const float dPh = dParentBox.w - dParentBox.y;

    const float dW  = aff.template get_value<float, aff_reg::ALPHA_W_X>() * dPw
                    + aff.template get_value<float, aff_reg::GAMMA_W_X>() * dIntrW;
    const float dH  = aff.template get_value<float, aff_reg::ALPHA_W_Y>() * dPh
                    + aff.template get_value<float, aff_reg::GAMMA_W_Y>() * dIntrH;

    const float dX0 = dParentBox.x
                    + aff.template get_value<float, aff_reg::ALPHA_X>() * dPw
                    - aff.template get_value<float, aff_reg::LAMBDA_X>() * dW;
    const float dY0 = dParentBox.y
                    + aff.template get_value<float, aff_reg::ALPHA_Y>() * dPh
                    - aff.template get_value<float, aff_reg::LAMBDA_Y>() * dH;

    live.template add_value<0u>(Vec4f{ dX0, dY0, dX0 + dW, dY0 + dH });
}

// AXIOM F3 + F6: Compile-Time Specialized MediaType Invariant Law (0 runtime if, 100% get_value / set_value!)
template <MediaType MT>
[[gnu::always_inline]] inline void apply_media_law(
    const Block<24, 1>& src,
    Block<12, 1>& live
) noexcept {
    live.template set_value<0u>(src.template get_value<Vec4f, 0u>());
    live.template set_value<4u>(src.template get_value<float, 4u>());
    live.template set_value<6u>(src.template get_value<float, 6u>());
    if constexpr (MT == MediaType::Image || MT == MediaType::Video) {
        live.template set_value<9u>(0xFFFFFFFFu);
        live.template set_value<10u>(0u);
        live.template set_value<11u>(0.0f);
    } else if constexpr (MT == MediaType::Text) {
        live.template set_value<9u>(src.template get_value<u32, text_reg::COLOR>());
        live.template set_value<10u>(src.template get_value<u32, text_reg::BG_COLOR>());
        live.template set_value<11u>(src.template get_value<float, text_reg::SHADOW_BLUR>());
    } else if constexpr (MT == MediaType::Path || MT == MediaType::Background) {
        live.template set_value<9u>(src.template get_value<u32, reg::COLOR>());
        live.template set_value<10u>(0u);
        live.template set_value<11u>(0.0f);
    } else {
        live.template set_value<9u>(0u);
        live.template set_value<10u>(0u);
        live.template set_value<11u>(0.0f);
    }
}

// AXIOM F5 + F6 (Dissolves BLOCKER 4): Single SSOT Opacity-Modulated Sharp Text Background Resolver
// Always reads TEXT_BG (reg 10) & OPACITY (reg 6) strictly through Block::get_value!
[[nodiscard]] [[gnu::always_inline]] inline ColorRGBA resolve_sharp_text_bg(
    const Block<12, 1>& live
) noexcept {
    const u32 packed = live.template get_value<u32, 10u>();
    ColorRGBA c = rgba::from_packed(packed);
    c.w *= live.template get_value<float, 6u>();
    return c;
}

} // namespace law
} // namespace stockcut
