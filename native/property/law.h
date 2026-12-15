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

// ============================================================================
// ATOMIC COMPOSITOR ALGEBRA (AXIOMS G1 - G4)
// Zero new structs (pure Block<24, 1> = 112B aliases), 0 runtime if, 0 loops,
// 100% Block::get_value / set_value (Law Q11). 1:1 algebraically identical to
// lazy GLSL laws in native/effect/registry.cpp (`field_transfer`, `chroma_gate`,
// `affine_blur`).
// ============================================================================
using FieldTransferLaw = Block<24, 1>;
using ChromaGateLaw    = Block<24, 1>;
static_assert(sizeof(FieldTransferLaw) == 112 && alignof(FieldTransferLaw) == 16 &&
              std::is_standard_layout_v<FieldTransferLaw> && std::is_trivially_copyable_v<FieldTransferLaw>,
              "FieldTransferLaw must be exact 112B Block<24, 1>");
static_assert(sizeof(ChromaGateLaw) == 112 && alignof(ChromaGateLaw) == 16 &&
              std::is_standard_layout_v<ChromaGateLaw> && std::is_trivially_copyable_v<ChromaGateLaw>,
              "ChromaGateLaw must be exact 112B Block<24, 1>");

namespace transfer_reg {
    constexpr usize THRESHOLD    = 0u;  // Level-set threshold t (default 0.5)
    constexpr usize SOFTNESS     = 1u;  // Transition half-width sigma >= 0 (default 0.5)
    constexpr usize EDGE_WIDTH   = 2u;  // Boundary distribution half-width delta >= 0 (default 0.0)
    constexpr usize BIAS         = 3u;  // Scalar projection offset b (default 0.0)
    constexpr usize PRESERVE_RGB = 4u;  // 0=use [LOW..HIGH] ramp, 1=preserve input RGB (default 0.0)
    constexpr usize ALPHA_MODE   = 5u;  // 0=keep src alpha, 1=modulate alpha by ramp.a (default 0.0)
    constexpr usize SMOOTH       = 6u;  // 0=linear ramp, 1=cubic Hermite smoothstep (default 0.0)
    constexpr usize SRC_ALPHA    = 7u;  // 1=gate output by src alpha, 0=ignore src alpha (default 1.0)
    constexpr usize WEIGHT_R     = 8u;  // Vec4f projection weights {wr, wg, wb, wa}
    constexpr usize WEIGHT_G     = 9u;
    constexpr usize WEIGHT_B     = 10u;
    constexpr usize WEIGHT_A     = 11u;
    constexpr usize LOW_R        = 12u; // Vec4f lower state C0 {r, g, b, a}
    constexpr usize LOW_G        = 13u;
    constexpr usize LOW_B        = 14u;
    constexpr usize LOW_A        = 15u;
    constexpr usize HIGH_R       = 16u; // Vec4f upper state C1 {r, g, b, a}
    constexpr usize HIGH_G       = 17u;
    constexpr usize HIGH_B       = 18u;
    constexpr usize HIGH_A       = 19u;
    constexpr usize EDGE_R       = 20u; // Vec4f boundary contour Ce {r, g, b, a}
    constexpr usize EDGE_G       = 21u;
    constexpr usize EDGE_B       = 22u;
    constexpr usize EDGE_A       = 23u;
} // namespace transfer_reg

namespace chroma_reg {
    constexpr usize TOLERANCE    = 0u;  // Metric acceptance radius tau (default 0.30)
    constexpr usize SOFTNESS     = 1u;  // Smooth feather half-width sigma (default 0.10)
    constexpr usize MIN_CHROMA   = 2u;  // Minimum chroma floor S_min (default 0.15)
    constexpr usize ANGULAR      = 3u;  // 0=Euclidean RGB distance, 1=Angular hue distance (default 1.0)
    constexpr usize INVERT       = 4u;  // 0=isolate key subspace, 1=complement subspace (default 0.0)
    constexpr usize MATCH_GAIN   = 5u;  // Scalar gain on matched subspace (default 1.0)
    constexpr usize MATCH_ALPHA  = 6u;  // Alpha factor on matched subspace (default 1.0; 0=chroma key)
    constexpr usize OTHER_ALPHA  = 7u;  // Alpha factor on complement (default 1.0; 0=color matte)
    constexpr usize OTHER_DESAT  = 8u;  // Complement desaturation to BT.709 luma (default 1.0)
    constexpr usize KEY_R        = 9u;  // Target chromatic vector K {r, g, b}
    constexpr usize KEY_G        = 10u;
    constexpr usize KEY_B        = 11u;
    constexpr usize MATCH_R      = 12u; // Vec4f matched recolor M {r, g, b, mixWeight}
    constexpr usize MATCH_G      = 13u;
    constexpr usize MATCH_B      = 14u;
    constexpr usize MATCH_MIX    = 15u;
    constexpr usize OTHER_R      = 16u; // Vec4f complement tint F {r, g, b, mixWeight}
    constexpr usize OTHER_G      = 17u;
    constexpr usize OTHER_B      = 18u;
    constexpr usize OTHER_MIX    = 19u;
} // namespace chroma_reg

namespace law {

[[nodiscard]] [[gnu::always_inline]] inline float clamp01(float x) noexcept {
    const float lo = x * static_cast<float>(x > 0.0f);
    return lo + (1.0f - lo) * static_cast<float>(lo > 1.0f);
}

[[nodiscard]] [[gnu::always_inline]] inline float max_f(float a, float b) noexcept {
    return a + (b - a) * static_cast<float>(b > a);
}

[[nodiscard]] [[gnu::always_inline]] inline float min_f(float a, float b) noexcept {
    return a + (b - a) * static_cast<float>(b < a);
}

[[nodiscard]] [[gnu::always_inline]] inline float hermite_blend(float q, float smooth) noexcept {
    const float h = q * q * (3.0f - 2.0f * q);
    return q + (h - q) * smooth;
}

[[nodiscard]] [[gnu::always_inline]] inline FieldTransferLaw make_default_field_transfer() noexcept {
    FieldTransferLaw p{};
    p.clear();
    p.template set_value<transfer_reg::THRESHOLD>(Vec4f{ 0.5f, 0.5f, 0.0f, 0.0f });
    p.template set_value<transfer_reg::PRESERVE_RGB>(Vec4f{ 0.0f, 0.0f, 0.0f, 1.0f });
    p.template set_value<transfer_reg::WEIGHT_R>(Vec4f{ 0.2126f, 0.7152f, 0.0722f, 0.0f });
    p.template set_value<transfer_reg::LOW_R>(Vec4f{ 0.0f, 0.0f, 0.0f, 1.0f });
    p.template set_value<transfer_reg::HIGH_R>(Vec4f{ 1.0f, 1.0f, 1.0f, 1.0f });
    p.template set_value<transfer_reg::EDGE_R>(Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f });
    return p;
}

[[nodiscard]] [[gnu::always_inline]] inline ChromaGateLaw make_default_chroma_gate() noexcept {
    ChromaGateLaw p{};
    p.clear();
    p.template set_value<chroma_reg::TOLERANCE>(Vec4f{ 0.30f, 0.10f, 0.15f, 1.0f });
    p.template set_value<chroma_reg::INVERT>(Vec4f{ 0.0f, 1.0f, 1.0f, 1.0f });
    p.template set_value<chroma_reg::OTHER_DESAT>(Vec4f{ 1.0f, 1.0f, 0.0f, 0.0f });
    p.template set_value<chroma_reg::MATCH_R>(Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f });
    p.template set_value<chroma_reg::OTHER_R>(Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f });
    return p;
}

// AXIOM G1: Linear-Projection Level-Set & Boundary-Distribution Operator (`field_transfer`)
// 0 runtime if, 0 loops, 100% Block::get_value, premultiplied RGBA in/out.
[[nodiscard]] [[gnu::always_inline]] inline Vec4f eval_field_transfer(
    const FieldTransferLaw& p,
    const Vec4f& premulCol,
    float spatialNoise = 0.0f
) noexcept {
    constexpr float kEps = 1e-5f;
    const float a    = clamp01(premulCol.w);
    const float hasA = static_cast<float>(a > kEps);
    const float invA = hasA / max_f(a, kEps);
    const float cr   = clamp01(premulCol.x * invA);
    const float cg   = clamp01(premulCol.y * invA);
    const float cb   = clamp01(premulCol.z * invA);

    const Vec4f w    = p.template get_value<Vec4f, transfer_reg::WEIGHT_R>();
    const Vec4f lo   = p.template get_value<Vec4f, transfer_reg::LOW_R>();
    const Vec4f hi   = p.template get_value<Vec4f, transfer_reg::HIGH_R>();
    const Vec4f ed   = p.template get_value<Vec4f, transfer_reg::EDGE_R>();

    const float t    = p.template get_value<float, transfer_reg::THRESHOLD>();
    const float sig  = max_f(p.template get_value<float, transfer_reg::SOFTNESS>(), kEps);
    const float ew   = p.template get_value<float, transfer_reg::EDGE_WIDTH>();
    const float bias = p.template get_value<float, transfer_reg::BIAS>();
    const float pres = clamp01(p.template get_value<float, transfer_reg::PRESERVE_RGB>());
    const float amod = clamp01(p.template get_value<float, transfer_reg::ALPHA_MODE>());
    const float sm   = clamp01(p.template get_value<float, transfer_reg::SMOOTH>());
    const float srcA = clamp01(p.template get_value<float, transfer_reg::SRC_ALPHA>());

    const float s    = clamp01(w.x * cr + w.y * cg + w.z * cb + w.w * a + bias + spatialNoise);
    const float q    = clamp01((s - (t - sig)) / (2.0f * sig));
    const float u    = hermite_blend(q, sm);

    const float hasE = static_cast<float>(ew > kEps);
    const float band = clamp01(1.0f - std::fabs(s - t) / max_f(ew, kEps)) * hasE;
    const float e    = hermite_blend(band, sm);

    const float rR   = lo.x + (hi.x - lo.x) * u;
    const float rG   = lo.y + (hi.y - lo.y) * u;
    const float rB   = lo.z + (hi.z - lo.z) * u;
    const float rA   = lo.w + (hi.w - lo.w) * u;

    const float bR   = rR + (cr - rR) * pres;
    const float bG   = rG + (cg - rG) * pres;
    const float bB   = rB + (cb - rB) * pres;

    const float aGate  = 1.0f + (a - 1.0f) * srcA;
    const float aOut   = clamp01(aGate * (1.0f + (rA - 1.0f) * amod));
    const float aEdge  = clamp01(aGate * clamp01(ed.w * e));
    const float aFinal = max_f(aOut, aEdge);

    return Vec4f{
        clamp01(bR * aOut + ed.x * aEdge),
        clamp01(bG * aOut + ed.y * aEdge),
        clamp01(bB * aOut + ed.z * aEdge),
        aFinal
    };
}

// AXIOM G2: Chromatic Subspace Metric & Selective Partition Operator (`chroma_gate`)
// 0 runtime if, 0 loops, 100% Block::get_value, premultiplied RGBA in/out.
[[nodiscard]] [[gnu::always_inline]] inline Vec4f eval_chroma_gate(
    const ChromaGateLaw& p,
    const Vec4f& premulCol
) noexcept {
    constexpr float kEps = 1e-5f;
    const float a    = clamp01(premulCol.w);
    const float hasA = static_cast<float>(a > kEps);
    const float invA = hasA / max_f(a, kEps);
    const float cr   = clamp01(premulCol.x * invA);
    const float cg   = clamp01(premulCol.y * invA);
    const float cb   = clamp01(premulCol.z * invA);

    const float tol     = p.template get_value<float, chroma_reg::TOLERANCE>();
    const float sig     = max_f(p.template get_value<float, chroma_reg::SOFTNESS>(), kEps);
    const float minC    = p.template get_value<float, chroma_reg::MIN_CHROMA>();
    const float angMix  = clamp01(p.template get_value<float, chroma_reg::ANGULAR>());
    const float invGate = clamp01(p.template get_value<float, chroma_reg::INVERT>());
    const float mGain   = max_f(p.template get_value<float, chroma_reg::MATCH_GAIN>(), 0.0f);
    const float mAlpha  = clamp01(p.template get_value<float, chroma_reg::MATCH_ALPHA>());
    const float oAlpha  = clamp01(p.template get_value<float, chroma_reg::OTHER_ALPHA>());
    const float oDesat  = clamp01(p.template get_value<float, chroma_reg::OTHER_DESAT>());

    const float kr   = p.template get_value<float, chroma_reg::KEY_R>();
    const float kg   = p.template get_value<float, chroma_reg::KEY_G>();
    const float kb   = p.template get_value<float, chroma_reg::KEY_B>();
    const Vec4f mc   = p.template get_value<Vec4f, chroma_reg::MATCH_R>();
    const Vec4f oc   = p.template get_value<Vec4f, chroma_reg::OTHER_R>();

    const float dr   = cr - kr;
    const float dg   = cg - kg;
    const float db   = cb - kb;
    const float dEuc = std::sqrt(dr * dr + dg * dg + db * db);
    const float lenC = std::sqrt(cr * cr + cg * cg + cb * cb);
    const float lenK = std::sqrt(kr * kr + kg * kg + kb * kb);
    const float cosA = (cr * kr + cg * kg + cb * kb) / max_f(lenC * lenK, kEps);
    const float dAng = clamp01(1.0f - cosA);
    const float dist = dEuc + (dAng - dEuc) * angMix;

    const float cMax   = max_f(cr, max_f(cg, cb));
    const float cMin   = min_f(cr, min_f(cg, cb));
    const float chroma = cMax - cMin;

    const float qd   = clamp01((dist - (tol - sig)) / (2.0f * sig));
    const float qs   = clamp01((chroma - (minC - sig)) / (2.0f * sig));
    const float gd   = 1.0f - hermite_blend(qd, 1.0f);
    const float gs   = hermite_blend(qs, 1.0f);
    const float mu0  = gd * gs;
    const float mu   = mu0 + ((1.0f - mu0) - mu0) * invGate;

    const float mW   = clamp01(mc.w);
    const float gR   = clamp01(cr * mGain);
    const float gG   = clamp01(cg * mGain);
    const float gB   = clamp01(cb * mGain);
    const float inR  = gR + (mc.x - gR) * mW;
    const float inG  = gG + (mc.y - gG) * mW;
    const float inB  = gB + (mc.z - gB) * mW;

    const float luma = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;
    const float dR   = cr + (luma - cr) * oDesat;
    const float dG   = cg + (luma - cg) * oDesat;
    const float dB   = cb + (luma - cb) * oDesat;
    const float oW   = clamp01(oc.w);
    const float outR = dR + (oc.x - dR) * oW;
    const float outG = dG + (oc.y - dG) * oW;
    const float outB = dB + (oc.z - dB) * oW;

    const float fR   = clamp01(outR + (inR - outR) * mu);
    const float fG   = clamp01(outG + (inG - outG) * mu);
    const float fB   = clamp01(outB + (inB - outB) * mu);
    const float fA   = a * clamp01(oAlpha + (mAlpha - oAlpha) * mu);
    return Vec4f{ fR * fA, fG * fA, fB * fA, fA };
}

// AXIOM G3: Affine Vector-Field Directional Convolution Velocity v(p) = d + k_rad*(p-C) + k_spin*(p-C)^perp
// 0 runtime if, 0 loops. Returns { vx, vy, rx, ry }.
[[nodiscard]] [[gnu::always_inline]] inline Vec4f eval_affine_field(
    const Vec4f& pCenter,    // { px, py, cx, cy }
    const Vec4f& dirRadSpin  // { dx, dy, kRad, kSpin }
) noexcept {
    const float rx = pCenter.x - pCenter.z;
    const float ry = pCenter.y - pCenter.w;
    const float vx = dirRadSpin.x + dirRadSpin.z * rx - dirRadSpin.w * ry;
    const float vy = dirRadSpin.y + dirRadSpin.z * ry + dirRadSpin.w * rx;
    return Vec4f{ vx, vy, rx, ry };
}

// AXIOM G3: Normalized Gaussian Kernel Weight w(s) = exp(-s^2 / (2 * sigma^2))
// 0 runtime if, 0 loops.
[[nodiscard]] [[gnu::always_inline]] inline float eval_gaussian_weight(
    float normDist,
    float sigma
) noexcept {
    const float s = max_f(sigma, 0.05f);
    return std::exp(-(normDist * normDist) / (2.0f * s * s));
}

// AXIOM G4: Scoped Backdrop Adjustment Interpolation I_after = mix(B, F(B), alpha_M)
// 0 runtime if, 0 loops. Exact algebraic counterpart of hardware GL_CONSTANT_ALPHA / GL_ONE_MINUS_CONSTANT_ALPHA.
[[nodiscard]] [[gnu::always_inline]] inline Vec4f eval_adjustment_mix(
    const Vec4f& backdrop,
    const Vec4f& filtered,
    float maskAlpha
) noexcept {
    const float a = clamp01(maskAlpha);
    return Vec4f{
        backdrop.x + (filtered.x - backdrop.x) * a,
        backdrop.y + (filtered.y - backdrop.y) * a,
        backdrop.z + (filtered.z - backdrop.z) * a,
        backdrop.w + (filtered.w - backdrop.w) * a
    };
}

} // namespace law
} // namespace stockcut
