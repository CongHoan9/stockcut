// ============================================================================
// native/text/flow.cpp
// AUTONOMOUS TEXT-SPAN ENGINE IMPLEMENTATION
// (StepArena + SpanMeta 64B + SpanBuilder + Cross-Span Continuous HarfBuzz
//  Shaping + Continuous FLOW_WEIGHT Layout + Per-Span SIMD128 Units)
// ============================================================================
#include "flow.h"
#include "font.h"
#include "fmap.h"
#include "../core/parse.h"
#include "../core/calc.h"
#include "../core/unit.h"
#include "../core/vm.h"
#include "../effect/arena.h"
#include "../effect/registry.h"
#include "../effect/algebra.h"
#include "../render/spec.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace stockcut {
namespace txt {

namespace {

inline u64 mix64(u64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline bool is_ws_byte(u8 b) noexcept {
    return b == ' ' || b == '\t';
}

// Unicode combining diacritical marks (keeps Vietnamese combining accents on the same Grapheme charIdx!)
inline bool is_combining_mark(u32 cp) noexcept {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

inline u32 apply_text_transform_cp(u32 cp, u8 mode) noexcept {
    using CaseFn = u32 (*)(u32) noexcept;
    static constexpr MultiArray<CaseFn, 4> kCaseLut = {{
        [](u32 c) noexcept -> u32 { return c; },
        &transform_unicode_case<TextTransformMode::Uppercase>,
        &transform_unicode_case<TextTransformMode::Lowercase>,
        &transform_unicode_case<TextTransformMode::Capitalize>
    }};
    return kCaseLut[mode & 3u](cp);
}

inline u16 resolve_loaded_font_file_id(const char* family, u16 weight, bool isItalic, u16 preferredId) noexcept {
    auto& fm = font::FontMap::instance();
    u16 fileId = preferredId;
    if (fileId == 0u || !fm.lookupByFileId(fileId).buffer) {
        const char* fam = (family && family[0]) ? family : "sans-serif";
        const u16 rid = isItalic ? fm.resolveFontFileId<true>(fam, weight)
                                 : fm.resolveFontFileId<false>(fam, weight);
        if (rid != 0u) fileId = rid;
    }
    if (fileId == 0u || !fm.lookupByFileId(fileId).buffer) {
        for (u32 fi = 1u; fi <= fm.fileCount(); ++fi) {
            if (fm.lookupByFileId(static_cast<u16>(fi)).buffer) {
                return static_cast<u16>(fi);
            }
        }
    }
    return (fileId != 0u && fm.lookupByFileId(fileId).buffer) ? fileId : 0u;
}

inline SpanStyle make_neutral_span_style(const TextBlock& parentBlock) noexcept {
    SpanStyle s = parentBlock;
    s.set_value<text_reg::X0>(0.0f);          // local translateX
    s.set_value<text_reg::Y0>(0.0f);          // local translateY
    s.set_value<text_reg::X1>(1.0f);          // unused / spare scaleX mirror
    s.set_value<text_reg::Y1>(1.0f);          // local scaleY
    s.set_value<text_reg::ROTATE_DEG>(0.0f);  // local rotateDeg
    s.set_value<text_reg::SCALE_X>(1.0f);     // local scaleX
    s.set_value<text_reg::OPACITY>(1.0f);     // local opacity multiplier
    s.set_value<text_reg::FLOW_WEIGHT>(1.0f); // local flowWeight
    return s;
}

inline void classify_span_fx(SpanMeta& sp, const effect_catalog::FxArena& fxArena) noexcept {
    sp.flags &= static_cast<u8>(~(SF_HAS_FX | SF_FX_TIER2));
    if (sp.fxHead == INVALID_U16 || sp.fxCount == 0u) return;
    const auto& fxReg   = effect_registry::EffectRegistry::instance();
    u16 cur = sp.fxHead;
    u32 guard = 0u;
    bool anyValid = false;
    bool needTier2 = false;
    while (cur != INVALID_U16 && cur < fxArena.instanceCount && guard < 16u) {
        const Fx& fx = fxArena.item(cur);
        const u16 sid = fx.schema();
        if (sid != 0u) {
            if (const auto* sc = fxReg.get_schema(sid); sc && (sc->glslFnLen > 0u || sc->graphId > 0u) && sc->algebraWord != 0ULL) {
                anyValid = true;
                if (sc->graphId > 0u ||
                    (sc->algebraWord & (effect_algebra::ABI_GEOM | effect_algebra::ABI_SAMPLE | effect_algebra::DOM_D2_HALO)) != 0ULL) {
                    needTier2 = true;
                }
            }
        }
        cur = fx.next_fx();
        ++guard;
    }
    if (anyValid) {
        sp.flags |= SF_HAS_FX;
        // All shader effects on R8 glyph atlas run through Tight-RT fusion cleanly; mark Tier2 when halo/geom/sample present.
        if (needTier2) sp.flags |= SF_FX_TIER2;
    }
}

} // namespace

// ============================================================================
// 1. StepArena IMPLEMENTATION (PURE OVERWRITE CONTENT KEYFRAMES)
// ============================================================================
void StepArena::clear() noexcept {
    tracks_.clear();
    stepUsed_ = 0u;
    strUsed_  = 0u;
}

void StepArena::clear_slot(u32 slot) noexcept {
    if (slot < tracks_.capacity()) {
        tracks_[slot] = StepTrack{ { 0u, 0u, static_cast<u16>(static_cast<i16>(-1)) } };
    }
}

void StepArena::begin_slot(u32 slot) noexcept {
    if (slot >= tracks_.capacity()) {
        tracks_.ensure_zeroed(slot + 1u);
    }
    tracks_[slot] = StepTrack{ { static_cast<u16>(stepUsed_), 0u, static_cast<u16>(static_cast<i16>(-1)) } };
}

bool StepArena::add_step(u32 slot, i32 offsetMs, const char* utf8, u32 utf8Len) noexcept {
    if (slot >= tracks_.capacity()) tracks_.ensure_zeroed(slot + 1u);
    if (stepUsed_ >= steps_.capacity()) [[unlikely]] steps_.ensure_zeroed(stepUsed_ + 1u);
    if (strUsed_ + utf8Len + 1u > strings_.capacity()) [[unlikely]] strings_.ensure_zeroed(strUsed_ + utf8Len + 1u);

    const u32 sOff = strUsed_;
    if (utf8 && utf8Len > 0u) {
        std::memcpy(strings_.data() + sOff, utf8, utf8Len);
    }
    strings_[sOff + utf8Len] = '\0';
    strUsed_ += utf8Len + 1u;

    steps_[stepUsed_++] = Step{ { static_cast<u32>(offsetMs), sOff, utf8Len } };
    tracks_[slot][1]++;
    return true;
}

void StepArena::finalize_slot(u32 slot) noexcept {
    if (!steps_.data() || slot >= tracks_.capacity()) return;
    StepTrack& tr = tracks_[slot];
    if (tr[1] <= 1u) return;
    Step* base = steps_.data() + tr[0];
    for (u32 i = 1u; i < tr[1]; ++i) {
        const Step key = base[i];
        u32 j = i;
        while (j > 0u && static_cast<i32>(base[j - 1u][0]) > static_cast<i32>(key[0])) {
            base[j] = base[j - 1u];
            --j;
        }
        base[j] = key;
    }
    u32 out = 0u;
    for (u32 i = 0u; i < tr[1]; ++i) {
        if (out > 0u && static_cast<i32>(base[out - 1u][0]) == static_cast<i32>(base[i][0])) {
            base[out - 1u] = base[i];
        } else {
            base[out++] = base[i];
        }
    }
    tr[1] = static_cast<u16>(out);
    tr[2] = static_cast<u16>(static_cast<i16>(-1));
}

bool StepArena::has_steps(u32 slot) const noexcept {
    return (slot < tracks_.capacity()) && (tracks_[slot][1] > 0u);
}

u32 StepArena::step_count(u32 slot) const noexcept {
    return (slot < tracks_.capacity()) ? static_cast<u32>(tracks_[slot][1]) : 0u;
}

i32 StepArena::resolve_active_step(u32 slot, i32 relMs) const noexcept {
    if (!steps_.data() || slot >= tracks_.capacity()) return -1;
    const StepTrack& tr = tracks_[slot];
    if (tr[1] == 0u) return -1;
    const Step* base = steps_.data() + tr[0];
    i32 active = 0;
    for (u32 i = 0u; i < tr[1]; ++i) {
        if (relMs >= static_cast<i32>(base[i][0])) active = static_cast<i32>(i);
        else break;
    }
    return active;
}

const char* StepArena::get_step_utf8(u32 slot, u32 stepIdx, u32& outLen) const noexcept {
    outLen = 0u;
    if (!steps_.data() || slot >= tracks_.capacity()) return "";
    const StepTrack& tr = tracks_[slot];
    if (stepIdx >= tr[1]) return "";
    const Step& st = steps_[tr[0] + stepIdx];
    outLen = st[2];
    return strings_.data() + st[1];
}

i16 StepArena::last_applied_step(u32 slot) const noexcept {
    return (slot < tracks_.capacity()) ? static_cast<i16>(tracks_[slot][2]) : -1;
}

void StepArena::set_last_applied_step(u32 slot, i16 stepIdx) noexcept {
    if (slot < tracks_.capacity()) tracks_[slot][2] = static_cast<u16>(stepIdx);
}

// ============================================================================
// 2. FlowArena IMPLEMENTATION (AUTONOMOUS TEXT-SPAN ENGINE)
// ============================================================================
void FlowArena::clear() noexcept {
    slots_.clear();
    spanKfArena_.reset_cursor();
    spanUsed_  = 0u;
    styleUsed_ = 0u;
    trackUsed_ = 0u;
    glyphUsed_ = 0u;
    dynUsed_   = 0u;
    strUsed_   = 0u;
    ++epoch_;
    if (hornerKeys_.data()) std::memset(hornerKeys_.data(), 0, FLOW_HORNER_CACHE * sizeof(u64));
}

void FlowArena::clear_slot(u32 slot) noexcept {
    if (slot < slots_.capacity()) {
        slots_[slot] = FlowSlot{};
    }
}

void FlowArena::begin_flow(
    u32 slot,
    double parentStartMs,
    double parentEndMs,
    u8 textAlign,
    u8 flowFlags,
    float explicitW,
    float explicitH,
    float wordGap,
    const char* fontFamily
) noexcept {
    if (slot >= slots_.capacity()) slots_.ensure_zeroed(slot + 1u);
    FlowSlot& fs = slots_[slot];
    fs = FlowSlot{};
    fs.parentStartMs = parentStartMs;
    fs.parentEndMs   = max(parentStartMs, parentEndMs);
    fs.spanBegin     = spanUsed_;
    fs.spanCount     = 0u;
    fs.textAlign     = textAlign & 3u;
    fs.flowFlags     = flowFlags;
    fs.explicitW     = explicitW;
    fs.explicitH     = explicitH;
    fs.wordGap       = (wordGap > 0.0f && std::isfinite(wordGap)) ? wordGap : 0.0f;
    fs.active        = 1u;
    fs.dirty         = 1u;
    fs.lastFlowSig   = ~0ULL;
    fs.lastActiveBB  = 0ULL;
    fs.lastActiveMask.clear();
    fs.dynBegin      = INVALID_U32;
    fs.dynCap        = 0u;
    fs.fontFamily[0] = '\0';
    if (fontFamily && fontFamily[0]) {
        copy_cstr_bounded(fs.fontFamily.data(), fs.fontFamily.size(), fontFamily);
    }
}

u32 FlowArena::intern_string(const char* utf8, u32 len) noexcept {
    if (strUsed_ + len + 1u > strings_.capacity()) [[unlikely]] {
        strings_.ensure_zeroed(strUsed_ + len + 1u);
    }
    const u32 off = strUsed_;
    if (utf8 && len > 0u) {
        std::memcpy(strings_.data() + off, utf8, len);
    }
    strings_[off + len] = '\0';
    strUsed_ += len + 1u;
    return off;
}

const char* FlowArena::string_at(u32 off) const noexcept {
    if (!strings_.data() || off >= strUsed_) return "";
    return strings_.data() + off;
}

void FlowArena::clear_slot_spans(u32 slot) noexcept {
    if (slot >= slots_.capacity() || !slots_[slot].active) return;
    FlowSlot& fs = slots_[slot];
    if (fs.spanBegin + fs.spanCount == spanUsed_) {
        spanUsed_ = fs.spanBegin;
    } else {
        fs.spanBegin = spanUsed_;
    }
    fs.spanCount    = 0u;
    fs.hasFlowAnim  = 0u;
    fs.hasSpanUnits = 0u;
    fs.dirty        = 1u;
    fs.lastFlowSig  = ~0ULL;
}

u32 FlowArena::add_span(u32 parentSlot, const SpanDesc& desc, const effect_catalog::FxArena* fxArena) noexcept {
    if (parentSlot >= slots_.capacity()) return INVALID_U32;
    FlowSlot& fs = slots_[parentSlot];
    if (!fs.active) return INVALID_U32;
    if (fs.spanCount >= MAX_SPANS_PER_SLOT) {
        std::fprintf(stderr, "[StockCut TextSpan] Slot %u exceeded MAX_SPANS_PER_SLOT (%u)\n",
                     parentSlot, MAX_SPANS_PER_SLOT);
        return INVALID_U32;
    }
    if (fs.spanBegin + fs.spanCount != spanUsed_) {
        std::fprintf(stderr, "[StockCut TextSpan] Slot %u non-contiguous span allocation rejected\n",
                     parentSlot);
        return INVALID_U32;
    }
    if (spanUsed_ >= spans_.capacity()) [[unlikely]] spans_.ensure_zeroed(spanUsed_ + 1u);

    const u32 sOff = intern_string(desc.text.data, desc.text.length);
    u32 fOff = INVALID_U32;
    if (desc.fontFamily && desc.fontFamily[0]) {
        const u32 fLen = static_cast<u32>(std::strlen(desc.fontFamily));
        fOff = intern_string(desc.fontFamily, fLen);
    }

    const i32 parentDurMs = static_cast<i32>(std::llround(max(0.0, fs.parentEndMs - fs.parentStartMs)));
    const i32 sRel = max<i32>(0, min<i32>(desc.startRelMs, parentDurMs));
    const i32 eRel = (desc.endRelMs < 0) ? parentDurMs : max<i32>(sRel, min<i32>(desc.endRelMs, parentDurMs));

    const u32 gIdx = spanUsed_++;
    SpanMeta& sp = spans_[gIdx];
    std::memset(&sp, 0, sizeof(SpanMeta));
    sp.startRelMs  = sRel;
    sp.endRelMs    = eRel;
    sp.utf8Off     = sOff;
    sp.utf8Len     = static_cast<u16>(min<u32>(desc.text.length, 65535u));
    sp.flowBefore  = clamp(desc.flowBefore, 0.0f, 1.0f);
    sp.flowDefault = clamp(desc.flowDefault, 0.0f, 1.0f);
    sp.styleIdx    = INVALID_U32;
    sp.trackIdx    = INVALID_U32;
    sp.fontNameOff = fOff;
    sp.fxHead      = desc.fxHead;
    sp.spanTape    = desc.spanTape;
    sp.staggerMsQ  = desc.staggerMs;
    sp.unitTape    = desc.unitTape;
    sp.fxCount     = desc.fxCount;
    sp.blendMode   = desc.blendMode;
    sp.splitMode   = desc.splitMode;
    sp.flags       = static_cast<u8>(
        (desc.styleFlags & (SF_COLOR | SF_BG | SF_FONT)) |
        ((fOff != INVALID_U32) ? SF_FONT : 0u));

    if (desc.hasStyle) {
        if (styleUsed_ >= styles_.capacity()) [[unlikely]] styles_.ensure_zeroed(styleUsed_ + 1u);
        sp.styleIdx = styleUsed_++;
        styles_[sp.styleIdx] = desc.style;
    }

    if (sp.spanTape != 0u) {
        if (const vm::Tape* tp = vm::VM::get().at(sp.spanTape); tp && (tp->flags & vm::tf::FLOW)) {
            sp.flags |= SF_FLOW_ANIM;
        }
    }
    if (sp.splitMode > 0u || sp.unitTape != 0u) {
        sp.flags |= SF_HAS_UNITS;
    }
    if (fxArena != nullptr) classify_span_fx(sp, *fxArena);

    fs.spanCount++;
    if (sp.flags & SF_FLOW_ANIM) fs.hasFlowAnim  = 1u;
    if (sp.flags & SF_HAS_UNITS) fs.hasSpanUnits = 1u;
    fs.dirty       = 1u;
    fs.lastFlowSig = ~0ULL;
    return gIdx;
}

SpanStyle* FlowArena::ensure_span_style(u32 globalSpanIdx, const TextBlock& parentBlock) noexcept {
    if (!spans_.data() || globalSpanIdx >= spanUsed_) return nullptr;
    SpanMeta& sp = spans_[globalSpanIdx];
    if (sp.styleIdx == INVALID_U32) {
        if (styleUsed_ >= styles_.capacity()) [[unlikely]] styles_.ensure_zeroed(styleUsed_ + 1u);
        sp.styleIdx = styleUsed_++;
        styles_[sp.styleIdx] = make_neutral_span_style(parentBlock);
    }
    return &styles_[sp.styleIdx];
}

const SpanStyle* FlowArena::get_span_style(u32 styleIdx) const noexcept {
    if (!styles_.data() || styleIdx == INVALID_U32 || styleIdx >= styleUsed_) return nullptr;
    return &styles_[styleIdx];
}

SpanStyle* FlowArena::get_span_style_mut(u32 styleIdx) noexcept {
    if (!styles_.data() || styleIdx == INVALID_U32 || styleIdx >= styleUsed_) return nullptr;
    return &styles_[styleIdx];
}

bool FlowArena::add_span_track(
    u32 globalSpanIdx,
    const TextBlock& parentBlock,
    const Keyframe<SpanMedia>* kfs,
    u32 kfCount,
    u32 defaultCurve,
    Mask<u64[1]> forceAnimMask,
    bool resetChain
) noexcept {
    if (!spans_.data() || globalSpanIdx >= spanUsed_ || !kfs || kfCount == 0u) return false;
    SpanMeta& sp = spans_[globalSpanIdx];
    SpanStyle* st = ensure_span_style(globalSpanIdx, parentBlock);
    if (!st) return false;
    if (resetChain) sp.trackIdx = INVALID_U32;

    const u32 newIdx = trackUsed_++;
    if (trackUsed_ > tracks_.capacity()) [[unlikely]] {
        tracks_.ensure_zeroed(trackUsed_);
        trackNext_.ensure_capacity(trackUsed_, INVALID_U32);
    }
    tracks_[newIdx]    = SpanTrack{};
    trackNext_[newIdx] = sp.trackIdx;

    const u32 clamped = min<u32>(kfCount, MAX_KEYFRAMES_PER_SLOT);
    SpanMedia baseM{};
    static_cast<TextBlock&>(baseM) = *st;
    const bool ok = tracks_[newIdx].bake_from_keyframes<SpanMedia>(
        spanKfArena_, kfs, clamped, baseM, defaultCurve, 0u, false, forceAnimMask);
    if (ok) {
        sp.trackIdx = newIdx;
        sp.flags |= SF_HAS_TRACK;
        if ((tracks_[newIdx].animRegMaskLo & (1u << text_reg::FLOW_WEIGHT)) != 0u) {
            sp.flags |= SF_FLOW_ANIM;
        }
        ++epoch_;
    }
    return ok;
}

const SpanTrack* FlowArena::get_span_track(u32 trackIdx) const noexcept {
    if (!tracks_.data() || trackIdx == INVALID_U32 || trackIdx >= trackUsed_) return nullptr;
    return &tracks_[trackIdx];
}

u32 FlowArena::next_span_track(u32 trackIdx) const noexcept {
    if (!trackNext_.data() || trackIdx == INVALID_U32 || trackIdx >= trackUsed_) return INVALID_U32;
    return trackNext_[trackIdx];
}

void FlowArena::refresh_slot_flags(u32 slot, const effect_catalog::FxArena& fxArena) noexcept {
    if (!spans_.data() || slot >= slots_.capacity() || !slots_[slot].active) return;
    FlowSlot& fs = slots_[slot];
    u8 anyFlow = 0u, anyUnits = 0u;
    for (u32 i = 0u; i < fs.spanCount; ++i) {
        SpanMeta& sp = spans_[fs.spanBegin + i];
        classify_span_fx(sp, fxArena);
        if (sp.spanTape != 0u) {
            if (const vm::Tape* tp = vm::VM::get().at(sp.spanTape); tp && (tp->flags & vm::tf::FLOW)) {
                sp.flags |= SF_FLOW_ANIM;
            }
        }
        if (sp.trackIdx != INVALID_U32 && tracks_.data()) {
            for (u32 ti = sp.trackIdx; ti != INVALID_U32 && ti < trackUsed_; ti = next_span_track(ti)) {
                if ((tracks_[ti].animRegMaskLo & (1u << text_reg::FLOW_WEIGHT)) != 0u) {
                    sp.flags |= SF_FLOW_ANIM;
                    break;
                }
            }
        }
        if (sp.splitMode > 0u || sp.unitTape != 0u) sp.flags |= SF_HAS_UNITS;
        if (sp.flags & SF_FLOW_ANIM) anyFlow  = 1u;
        if (sp.flags & SF_HAS_UNITS) anyUnits = 1u;
    }
    fs.hasFlowAnim  = anyFlow;
    fs.hasSpanUnits = anyUnits;
}

bool FlowArena::is_flow(u32 slot) const noexcept {
    return (slot < slots_.capacity()) && (slots_[slot].active != 0u) && (slots_[slot].spanCount > 0u);
}

const FlowSlot* FlowArena::get_slot(u32 slot) const noexcept {
    if (slot >= slots_.capacity() || !slots_[slot].active) return nullptr;
    return &slots_[slot];
}

FlowSlot* FlowArena::get_slot_mut(u32 slot) noexcept {
    if (slot >= slots_.capacity() || !slots_[slot].active) return nullptr;
    return &slots_[slot];
}

const SpanMeta* FlowArena::get_span(u32 globalIdx) const noexcept {
    if (!spans_.data() || globalIdx >= spanUsed_) return nullptr;
    return &spans_[globalIdx];
}

SpanMeta* FlowArena::get_span_mut(u32 globalIdx) noexcept {
    if (!spans_.data() || globalIdx >= spanUsed_) return nullptr;
    return &spans_[globalIdx];
}

const FlowGlyph* FlowArena::glyphs_data() const noexcept {
    return glyphs_.data();
}

const GlyphDyn* FlowArena::dyn_data() const noexcept {
    return dyn_.data();
}

GlyphDyn* FlowArena::dyn_data_mut() noexcept {
    return dyn_.data();
}

u64 FlowArena::compute_paint_mask(u32 slot, double nowMs) const noexcept {
    if (!spans_.data() || slot >= slots_.capacity()) return 0ULL;
    const FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.spanCount == 0u) return 0ULL;
    const double relMs = nowMs - fs.parentStartMs;
    u64 mask = 0ULL;
    const SpanMeta* spans = spans_.data() + fs.spanBegin;
    const u32 lim = min<u32>(fs.spanCount, 64u);
    for (u32 i = 0u; i < lim; ++i) {
        if (relMs >= static_cast<double>(spans[i].startRelMs) &&
            relMs <  static_cast<double>(spans[i].endRelMs)) {
            mask |= (1ULL << i);
        }
    }
    return mask;
}

Mask<u64[4]> FlowArena::compute_paint_mask_256(u32 slot, double nowMs) const noexcept {
    Mask<u64[4]> mask{};
    if (!spans_.data() || slot >= slots_.capacity()) return mask;
    const FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.spanCount == 0u) return mask;
    const double relMs = nowMs - fs.parentStartMs;
    const SpanMeta* spans = spans_.data() + fs.spanBegin;
    const u32 lim = min<u32>(fs.spanCount, MAX_SPANS_PER_SLOT);
    for (u32 i = 0u; i < lim; ++i) {
        if (relMs >= static_cast<double>(spans[i].startRelMs) &&
            relMs <  static_cast<double>(spans[i].endRelMs)) {
            mask.set_bit(i);
        }
    }
    return mask;
}

bool FlowArena::eval_span_block(
    u32 globalSpanIdx,
    double parentStartMs,
    double nowMs,
    const TextBlock& parentBlock,
    TextBlock& outBlock,
    float bass
) const noexcept {
    if (!spans_.data() || globalSpanIdx >= spanUsed_) return false;
    const SpanMeta& sp = spans_[globalSpanIdx];
    if (sp.styleIdx != INVALID_U32 && styles_.data()) {
        outBlock = styles_[sp.styleIdx];
    } else {
        outBlock = make_neutral_span_style(parentBlock);
    }
    if (sp.trackIdx == INVALID_U32 || !tracks_.data() || !spanKfArena_.buffer) {
        return false;
    }
    if (!hornerItems_.data()) [[unlikely]] {
        hornerItems_.ensure_zeroed(FLOW_HORNER_CACHE);
        hornerKeys_.ensure_zeroed(FLOW_HORNER_CACHE);
    }
    const i32 spanLocalMs = static_cast<i32>(std::llround((nowMs - parentStartMs) - static_cast<double>(sp.startRelMs)));
    const float nowSec    = static_cast<float>(nowMs * 0.001);
    bool anyEvaluated     = false;
    for (u32 ti = sp.trackIdx; ti != INVALID_U32 && ti < trackUsed_; ti = next_span_track(ti)) {
        const SpanTrack& tr = tracks_[ti];
        if (tr.count == 0u || !tr.has_frames()) continue;
        const u32 hSlot = ti & (FLOW_HORNER_CACHE - 1u);
        bool isRamping = false;
        if (tr.eval_into(
                spanKfArena_, spanLocalMs, outBlock,
                hornerItems_[hSlot], hornerKeys_[hSlot],
                epoch_, static_cast<u16>(ti & 0xFFFFu), isRamping, nullptr, bass, nowSec)) {
            anyEvaluated = true;
        }
    }
    return anyEvaluated;
}

float FlowArena::eval_span_flow_weight(
    u32 slot, u32 localIdx, double nowMs, const TextBlock& parentBlock, float bass
) const noexcept {
    if (!spans_.data() || slot >= slots_.capacity()) return 0.0f;
    const FlowSlot& fs = slots_[slot];
    if (!fs.active || localIdx >= fs.spanCount) return 0.0f;
    const u32 gIdx = fs.spanBegin + localIdx;
    const SpanMeta& sp = spans_[gIdx];
    const double relMs = nowMs - fs.parentStartMs;

    // Before span paint start -> flowBefore (0.0 for add/push-in, 1.0 for pre-reserved)
    if (relMs < static_cast<double>(sp.startRelMs)) {
        return sp.flowBefore;
    }
    // After span paint end: static reserve holds flowBefore (0 reflow!), add/animated collapses cleanly
    if (relMs >= static_cast<double>(sp.endRelMs)) {
        if ((sp.flags & SF_FLOW_ANIM) == 0u && sp.flowBefore >= 0.9999f && sp.flowDefault >= 0.9999f) {
            return sp.flowDefault;
        }
        return 0.0f;
    }

    float w = sp.flowDefault;
    if ((sp.flags & SF_FLOW_ANIM) == 0u) return w;

    if ((sp.flags & SF_HAS_TRACK) != 0u && sp.trackIdx != INVALID_U32 && tracks_.data()) {
        TextBlock ev;
        if (eval_span_block(gIdx, fs.parentStartMs, nowMs, parentBlock, ev, bass)) {
            w = ev.get_value<float, text_reg::FLOW_WEIGHT>();
        }
    }
    if (sp.spanTape != 0u) {
        const auto& engine = vm::VM::get();
        if (const vm::Tape* tp = engine.at(sp.spanTape); tp && (tp->flags & vm::tf::FLOW)) {
            const float dtSec  = static_cast<float>((relMs - static_cast<double>(sp.startRelMs)) * 0.001);
            const float durSec = max(0.001f, static_cast<float>(sp.endRelMs - sp.startRelMs) * 0.001f);
            const float remSec = max(0.0f, durSec - dtSec);
            vm::Env env{};
            env.in[vm::IN_T]      = dtSec;
            env.in[vm::IN_T_MS]   = dtSec * 1000.0f;
            env.in[vm::IN_DT]     = dtSec;
            env.in[vm::IN_DUR]    = durSec;
            env.in[vm::IN_DUR_MS] = durSec * 1000.0f;
            env.in[vm::IN_REM]    = remSec;
            env.in[vm::IN_REM_MS] = remSec * 1000.0f;
            env.in[vm::IN_UDUR]   = durSec;
            env.in[vm::IN_U]     = clamp(dtSec / durSec, 0.0f, 1.0f);
            env.in[vm::IN_NOW]   = static_cast<float>(nowMs * 0.001);
            env.in[vm::IN_BASS]  = bass;
            env.in[vm::IN_IDX]   = static_cast<float>(localIdx);
            env.in[vm::IN_CNT]   = static_cast<float>(fs.spanCount);
            env.in[vm::IN_NORM]  = (fs.spanCount > 1u) ? (static_cast<float>(localIdx) / static_cast<float>(fs.spanCount - 1u)) : 0.0f;
            env.in[vm::IN_START] = static_cast<float>(sp.startRelMs) * 0.001f;
            const u32 sh = murmur3_fmix32((slot + 1u) * 73856093u ^ (localIdx + 1u) * 19349663u);
            env.in[vm::IN_SEED]  = static_cast<float>(sh & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            if (engine.exec(sp.spanTape, env)) {
                w = env.out[vm::OUT_FLOW];
            }
        }
    }
    return clamp(w, 0.0f, 1.0f);
}

void FlowArena::eval_span_state(
    u32 slot,
    u32 localIdx,
    double nowMs,
    const TextBlock& parentBlock,
    float bass,
    SpanEval& outEval
) const noexcept {
    outEval = span_eval_identity();
    if (!spans_.data() || slot >= slots_.capacity()) return;
    const FlowSlot& fs = slots_[slot];
    if (!fs.active || localIdx >= fs.spanCount) return;

    const u32 gIdx = fs.spanBegin + localIdx;
    const SpanMeta& sp = spans_[gIdx];
    u8 deco = 0u, hasColor = 0u, hasBg = 0u;
    const u8 blendMode = sp.blendMode;
    outEval[1].z = sp.flowDefault;

    if (sp.styleIdx != INVALID_U32 || sp.trackIdx != INVALID_U32) {
        TextBlock ev;
        eval_span_block(gIdx, fs.parentStartMs, nowMs, parentBlock, ev, bass);
        const float evSx = ev.get_value<float, text_reg::SCALE_X>();
        const float evSy = ev.get_value<float, text_reg::Y1>();
        const float sx = (evSx > 0.001f) ? evSx : 1.0f;
        const float sy = (evSy > 0.001f) ? evSy : sx;
        outEval[0] = Vec4f{ ev.get_value<float, text_reg::X0>(), ev.get_value<float, text_reg::Y0>(), sx, sy };
        outEval[1].x = ev.get_value<float, text_reg::ROTATE_DEG>() * DEG_TO_RAD_F32;
        outEval[1].y = clamp(ev.get_value<float, text_reg::OPACITY>(), 0.0f, 1.0f);
        deco = ev.get_value<u8, text_bit::DECORATION_UNDERLINE, 3>();
        se_set_color(outEval, ev.get_value<u32, text_reg::COLOR>());
        se_set_bg(outEval, ev.get_value<u32, text_reg::BG_COLOR>());
        bool trackHasColor = false;
        bool trackHasFlow  = false;
        for (u32 ti = sp.trackIdx; ti != INVALID_U32 && ti < trackUsed_; ti = next_span_track(ti)) {
            if (tracks_[ti].colorCh != 0u) trackHasColor = true;
            if ((tracks_[ti].animRegMaskLo & (1u << text_reg::FLOW_WEIGHT)) != 0u) trackHasFlow = true;
        }
        hasColor = static_cast<u8>(((sp.flags & SF_COLOR) != 0u) || trackHasColor);
        hasBg    = static_cast<u8>((sp.flags & SF_BG) != 0u);
        if ((sp.flags & SF_HAS_TRACK) != 0u && trackHasFlow) {
            outEval[1].z = clamp(ev.get_value<float, text_reg::FLOW_WEIGHT>(), 0.0f, 1.0f);
        }
    } else {
        deco = parentBlock.get_value<u8, text_bit::DECORATION_UNDERLINE, 3>();
    }

    if (sp.spanTape != 0u) {
        const auto& engine = vm::VM::get();
        if (const vm::Tape* tp = engine.at(sp.spanTape); tp && (tp->flags & vm::tf::CPU)) {
            const double relMs = nowMs - fs.parentStartMs;
            const float dtSec  = static_cast<float>((relMs - static_cast<double>(sp.startRelMs)) * 0.001);
            const float durSec = max(0.001f, static_cast<float>(sp.endRelMs - sp.startRelMs) * 0.001f);
            const float remSec = max(0.0f, durSec - dtSec);
            vm::Env env{};
            env.in[vm::IN_T]      = dtSec;
            env.in[vm::IN_T_MS]   = dtSec * 1000.0f;
            env.in[vm::IN_DT]     = dtSec;
            env.in[vm::IN_DUR]    = durSec;
            env.in[vm::IN_DUR_MS] = durSec * 1000.0f;
            env.in[vm::IN_REM]    = remSec;
            env.in[vm::IN_REM_MS] = remSec * 1000.0f;
            env.in[vm::IN_UDUR]   = durSec;
            env.in[vm::IN_U]     = clamp(dtSec / durSec, 0.0f, 1.0f);
            env.in[vm::IN_NOW]   = static_cast<float>(nowMs * 0.001);
            env.in[vm::IN_BASS]  = bass;
            env.in[vm::IN_IDX]   = static_cast<float>(localIdx);
            env.in[vm::IN_CNT]   = static_cast<float>(fs.spanCount);
            env.in[vm::IN_NORM]  = (fs.spanCount > 1u) ? (static_cast<float>(localIdx) / static_cast<float>(fs.spanCount - 1u)) : 0.0f;
            env.in[vm::IN_START] = static_cast<float>(sp.startRelMs) * 0.001f;
            const u32 sh = murmur3_fmix32((slot + 1u) * 73856093u ^ (localIdx + 1u) * 19349663u);
            env.in[vm::IN_SEED]  = static_cast<float>(sh & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            if (engine.exec(sp.spanTape, env)) {
                const u32 om = tp->outMask;
                if (om & (1u << vm::OUT_DX))    outEval[0].x += env.out[vm::OUT_DX];
                if (om & (1u << vm::OUT_DY))    outEval[0].y += env.out[vm::OUT_DY];
                if (om & (1u << vm::OUT_SX))    outEval[0].z *= env.out[vm::OUT_SX];
                if (om & (1u << vm::OUT_SY))    outEval[0].w *= env.out[vm::OUT_SY];
                if (om & (1u << vm::OUT_ROT))   outEval[1].x += env.out[vm::OUT_ROT];
                if (om & (1u << vm::OUT_ALPHA)) outEval[1].y *= clamp(env.out[vm::OUT_ALPHA], 0.0f, 1.0f);
                if (om & (1u << vm::OUT_FLOW))  outEval[1].z = clamp(env.out[vm::OUT_FLOW], 0.0f, 1.0f);
                if (tp->flags & vm::tf::COLOR) {
                    const auto q8 = [](float v) noexcept -> u32 {
                        return static_cast<u32>(clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
                    };
                    se_set_color(outEval, pack_rgba8(
                        q8((om & (1u << vm::OUT_R)) ? env.out[vm::OUT_R] : 1.0f),
                        q8((om & (1u << vm::OUT_G)) ? env.out[vm::OUT_G] : 1.0f),
                        q8((om & (1u << vm::OUT_B)) ? env.out[vm::OUT_B] : 1.0f),
                        q8((om & (1u << vm::OUT_A)) ? env.out[vm::OUT_A] : 1.0f)));
                    hasColor = 1u;
                }
            }
        }
    }
    se_set_meta(outEval, deco, hasColor, hasBg, blendMode);
}

u64 FlowArena::compute_state_hash(u32 slot, double nowMs, const TextBlock& parentBlock, float bass) const noexcept {
    if (!spans_.data() || slot >= slots_.capacity()) return 0ULL;
    const FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.spanCount == 0u) return 0ULL;

    const Mask<u64[4]> paintMask = compute_paint_mask_256(slot, nowMs);
    Mask<u64[4]> flowMask{};
    u64 h = mix64(paintMask.words[0] ^ paintMask.words[1] ^ paintMask.words[2] ^ paintMask.words[3] ^
                  (static_cast<u64>(fs.spanCount) * 0x517CC1B727220A95ULL));
    const SpanMeta* spans = spans_.data() + fs.spanBegin;
    for (u32 i = 0u; i < fs.spanCount; ++i) {
        const SpanMeta& sp = spans[i];
        const float fw = eval_span_flow_weight(slot, i, nowMs, parentBlock, bass);
        if (fw > 1e-4f) flowMask.set_bit(i);
        if (fw > 1e-4f && fw < 0.9999f) {
            h ^= mix64((static_cast<u64>(i) << 32) ^ static_cast<u64>(static_cast<u32>(fw * 1024.0f + 0.5f)));
        }
        if (paintMask.test_bit(i) && ((sp.flags & SF_HAS_TRACK) != 0u || sp.spanTape != 0u)) {
            SpanEval ev;
            eval_span_state(slot, i, nowMs, parentBlock, bass, ev);
            const u64 q0 = static_cast<u64>(static_cast<i32>(ev[1].y * 1024.0f)) |
                           (static_cast<u64>(static_cast<i32>(ev[0].z * 1024.0f)) << 16) |
                           (static_cast<u64>(static_cast<i32>(ev[1].x * 512.0f)) << 32) |
                           (static_cast<u64>(se_color(ev)) << 48);
            const u64 q1 = static_cast<u64>(static_cast<i32>(ev[0].x * 16.0f)) ^
                           (static_cast<u64>(static_cast<i32>(ev[0].y * 16.0f)) << 24) ^
                           (static_cast<u64>(static_cast<i32>(ev[0].w * 1024.0f)) << 48);
            h ^= mix64(q0 ^ (q1 * 0x9E3779B97F4A7C15ULL) ^ static_cast<u64>(i));
        }
    }
    return h ^ mix64((flowMask.words[0] ^ (flowMask.words[1] * 3ULL) ^ (flowMask.words[2] * 5ULL) ^ (flowMask.words[3] * 7ULL)) * 0x9E3779B97F4A7C15ULL);
}

void FlowArena::invalidate_all() noexcept {
    const u32 cap = slots_.capacity();
    for (u32 i = 0u; i < cap; ++i) {
        if (slots_[i].active) {
            slots_[i].dirty       = 1u;
            slots_[i].lastFlowSig = ~0ULL;
        }
    }
}

void FlowArena::invalidate_slot(u32 slot) noexcept {
    if (slot < slots_.capacity() && slots_[slot].active) {
        slots_[slot].dirty       = 1u;
        slots_[slot].lastFlowSig = ~0ULL;
    }
}

// ============================================================================
// CROSS-SPAN CONTINUOUS HARFBUZZ SHAPING + CONTINUOUS FLOW_WEIGHT SOLVER
// ============================================================================
bool FlowArena::solve_flow(
    u32 slot, double nowMs, float scaleX, const TextBlock& parentBlock,
    unit::Arena& ua, Specs& specs, effect_catalog::FxArena& fxArena,
    float bass
) noexcept {
    if (!spans_.data() || slot >= slots_.capacity()) return false;
    FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.spanCount == 0u) return false;

    const float safeSx = (scaleX > 0.01f && std::isfinite(scaleX)) ? scaleX : 1.0f;
    const u32 curFontFiles = font::FontMap::instance().loadedFileCount();

    // Compute per-span continuous flowWeight [0..1] + paintActive + deterministic flowSig (256 spans!)
    MultiArray<float, MAX_SPANS_PER_SLOT> spanFlow{};
    const Mask<u64[4]> paintMask = compute_paint_mask_256(slot, nowMs);
    Mask<u64[4]> activeMask{};
    Mask<u64[4]> flowPosMask{};
    u64 flowSig = 0x243F6A8885A308D3ULL;
    for (u32 c = 0u; c < fs.spanCount; ++c) {
        const float fw = eval_span_flow_weight(slot, c, nowMs, parentBlock, bass);
        spanFlow[c] = fw;
        const bool isPaint = paintMask.test_bit(c);
        if (fw > 1e-4f) flowPosMask.set_bit(c);
        if (fw > 1e-4f || isPaint) activeMask.set_bit(c);
        if (fw > 1e-4f && fw < 0.9999f) {
            flowSig ^= mix64((static_cast<u64>(c) << 32) | static_cast<u64>(static_cast<u32>(fw * 1024.0f + 0.5f)));
        }
    }
    for (u32 w = 0u; w < 4u; ++w) {
        flowSig ^= mix64(activeMask.words[w] ^ (flowPosMask.words[w] * 0x517CC1B727220A95ULL) ^ (static_cast<u64>(w) << 56));
    }

    // O(1) Cache Hit (0 ns reflow when flow weights & scale unchanged!)
    if (!fs.dirty &&
        fs.lastFlowSig == flowSig &&
        std::abs(fs.lastScaleX - safeSx) < 0.005f &&
        fs.lastFontFileCount == curFontFiles) {
        return fs.resolvedLineCount > 0u;
    }

    const float parentFontSize  = parentBlock.get_value<float, text_reg::FONT_SIZE>();
    const float fontSize        = (parentFontSize > 1.0f) ? parentFontSize : 48.0f;
    const float rawLH           = parentBlock.get_value<float, text_reg::LINE_HEIGHT>();
    const float lineHeightRatio = (rawLH > 0.2f) ? rawLH : 1.25f;
    const float letterSpacingPx = parentBlock.get_value<float, text_reg::LETTER_SPACING>() * safeSx;
    const float pixelSize       = std::max(1.0f, fontSize * safeSx);
    const float lineHeightPx    = std::max(1.0f, fontSize * lineHeightRatio * safeSx);
    const u8    parentTransform = parentBlock.get_value<u8, text_bit::TEXT_TRANSFORM_LO, 2>();

    const u16  prefFileId   = static_cast<u16>(parentBlock.get_value<u32, text_reg::RESOLVED_FONT_ID>());
    const u16  parentWeight = static_cast<u16>(parentBlock.get_value<u32, text_reg::FONT_WEIGHT>());
    const bool parentItalic = parentBlock.get_value<bool, text_bit::IS_ITALIC, 1>();
    const u16  fileId       = resolve_loaded_font_file_id(fs.fontFamily.data(), parentWeight, parentItalic, prefFileId);
    const bool hasNativeFont = (fileId != 0u) && (text_font_load_by_file_id(fileId) != 0u);

    float ascender = hasNativeFont ? text_font_get_baseline_offset() : (pixelSize * 0.78f);
    if (!(ascender > 0.0f)) ascender = lineHeightPx * 0.75f;
    const float descender = ascender * 0.125f;
    const float resolvedBaseline = (lineHeightPx + ascender - descender) * 0.5f;

    fs.lineHeightPx     = lineHeightPx;
    fs.ascender         = ascender;
    fs.resolvedBaseline = resolvedBaseline;
    fs.hasEllipsis      = 0u;

    // ------------------------------------------------------------------------
    // STEP 1: Cross-Span Continuous HarfBuzz Shaping (ONCE per scale/font!)
    // Adjacent spans sharing (fontFileId, pxSize, letterSpacing, textTransform)
    // are shaped in 1 single HarfBuzz call -> 100% kerning & Vietnamese marks!
    // ------------------------------------------------------------------------
    const bool needReshape = fs.dirty || (std::abs(fs.lastScaleX - safeSx) >= 0.005f) ||
                             (fs.lastShapedFileId != fileId);
    SpanMeta* spans = spans_.data() + fs.spanBegin;

    if (needReshape) {
        // Shape single '.' glyph ONCE for Zero-Alloc "hel..." ellipsis
        fs.dotW = 0u; fs.dotH = 0u;
        if (hasNativeFont) {
            u8* utf8Buf = text_font_get_utf8_buffer();
            utf8Buf[0] = '.';
            text_font_set_keyframe_map_count(0u);
            const u32 nDot = text_font_shape(1u, pixelSize);
            if (nDot > 0u) {
                const Glyph& dg = text_font_get_glyph_buffer()[0];
                fs.dotAdv      = dg.advanceX + letterSpacingPx;
                fs.dotBearingX = dg.x;
                fs.dotBearingY = dg.y;
                fs.dotAtlasX   = static_cast<u16>(dg.atlasX);
                fs.dotAtlasY   = static_cast<u16>(dg.atlasY);
                fs.dotW        = static_cast<u16>(dg.atlasWidth);
                fs.dotH        = static_cast<u16>(dg.atlasHeight);
            } else {
                fs.dotAdv = pixelSize * 0.28f;
            }
        } else {
            fs.dotAdv = pixelSize * 0.28f;
        }

        u32 writeCursor = (fs.ownGlyphCap > 0u) ? fs.ownGlyphBegin : glyphUsed_;
        u32 writeLimit  = (fs.ownGlyphCap > 0u) ? (fs.ownGlyphBegin + fs.ownGlyphCap) : MAX_FLOW_GLYPHS;
        const bool reusingSlice = (fs.ownGlyphCap > 0u);
        u32 totalWritten = 0u;
        bool overflowedReuse = false;

        auto push_glyph = [&](const FlowGlyph& g) noexcept {
            if (reusingSlice && writeCursor >= writeLimit) {
                if (!overflowedReuse) {
                    overflowedReuse = true;
                    const u32 newBegin = glyphUsed_;
                    if (newBegin + totalWritten < MAX_FLOW_GLYPHS) {
                        if (newBegin + totalWritten >= glyphs_.capacity()) [[unlikely]] {
                            glyphs_.ensure_zeroed(newBegin + totalWritten + 64u);
                        }
                        std::memcpy(glyphs_.data() + newBegin,
                                    glyphs_.data() + fs.ownGlyphBegin,
                                    totalWritten * sizeof(FlowGlyph));
                        const i32 delta = static_cast<i32>(newBegin) - static_cast<i32>(fs.ownGlyphBegin);
                        for (u32 pc = 0u; pc < fs.spanCount; ++pc) {
                            if (spans[pc].glyphCount > 0u || spans[pc].glyphBegin >= fs.ownGlyphBegin) {
                                spans[pc].glyphBegin = static_cast<u32>(static_cast<i32>(spans[pc].glyphBegin) + delta);
                            }
                        }
                        fs.ownGlyphBegin = newBegin;
                        writeCursor = newBegin + totalWritten;
                        writeLimit  = MAX_FLOW_GLYPHS;
                    }
                }
            }
            if (writeCursor < MAX_FLOW_GLYPHS) {
                if (writeCursor >= glyphs_.capacity()) [[unlikely]] {
                    glyphs_.ensure_zeroed(writeCursor + 64u);
                }
                glyphs_[writeCursor++] = g;
                ++totalWritten;
            }
        };

        if (!reusingSlice) fs.ownGlyphBegin = glyphUsed_;

        // Pre-resolve shaping key for each span
        struct ShapeKey {
            u16   fontFileId;
            u8    textTransform;
            u8    pad;
            float pxSize;
            float lsPx;
            float lineH;
            float initAsc;
        };
        MultiArray<ShapeKey, MAX_SPANS_PER_SLOT> sKeys{};
        for (u32 c = 0u; c < fs.spanCount; ++c) {
            const SpanMeta& sp = spans[c];
            const TextBlock& st = (sp.styleIdx != INVALID_U32 && styles_.data()) ? styles_[sp.styleIdx] : parentBlock;
            const float chFs     = st.get_value<float, text_reg::FONT_SIZE>();
            const float effFs    = (chFs > 1.0f) ? chFs : fontSize;
            const float chLH     = st.get_value<float, text_reg::LINE_HEIGHT>();
            const float effLH    = (chLH > 0.2f) ? chLH : lineHeightRatio;
            const float chLS     = st.get_value<float, text_reg::LETTER_SPACING>() * safeSx;
            const float chPxSize = std::max(1.0f, effFs * safeSx);
            const float chLineH  = std::max(1.0f, effFs * effLH * safeSx);
            const u8    chTT     = (sp.styleIdx != INVALID_U32)
                                       ? st.get_value<u8, text_bit::TEXT_TRANSFORM_LO, 2>()
                                       : parentTransform;

            u16 runFileId = fileId;
            if (hasNativeFont && sp.styleIdx != INVALID_U32) {
                const u16 rw = static_cast<u16>(st.get_value<u32, text_reg::FONT_WEIGHT>());
                const bool ri = st.get_value<bool, text_bit::IS_ITALIC, 1>();
                const bool customFont = ((sp.flags & SF_FONT) != 0u) || (rw != parentWeight) || (ri != parentItalic);
                if (customFont) {
                    const char* rFam = (sp.fontNameOff != INVALID_U32) ? string_at(sp.fontNameOff) : fs.fontFamily.data();
                    const u16 resolved = resolve_loaded_font_file_id(rFam, rw, ri, 0u);
                    if (resolved != 0u) runFileId = resolved;
                }
            }
            float initAsc = chPxSize * 0.78f;
            if (hasNativeFont && std::abs(chPxSize - pixelSize) < 0.01f && runFileId == fileId) {
                initAsc = ascender;
            }
            sKeys[c] = ShapeKey{ runFileId, chTT, 0u, chPxSize, chLS, chLineH, initAsc };
            spans[c].runAsc      = initAsc;
            spans[c].runLineH    = chLineH;
            spans[c].glyphBegin  = writeCursor;
            spans[c].glyphCount  = 0u;
            spans[c].naturalAdvW = 0.0f;
        }

        u16 curFontLoaded = hasNativeFont ? fileId : 0u;
        u16 globalCharIdx = 0u;
        constexpr u32 kGrpBufCap = 2048u;
        MultiArray<FlowGlyph, kGrpBufCap> grpBuf{};

        u32 gStart = 0u;
        while (gStart < fs.spanCount) {
            const ShapeKey& gk = sKeys[gStart];
            u32 gEnd = gStart + 1u;
            while (gEnd < fs.spanCount) {
                const ShapeKey& nk = sKeys[gEnd];
                if (nk.fontFileId != gk.fontFileId ||
                    nk.textTransform != gk.textTransform ||
                    std::abs(nk.pxSize - gk.pxSize) >= 0.01f ||
                    std::abs(nk.lsPx - gk.lsPx) >= 0.01f) {
                    break;
                }
                ++gEnd;
            }

            if (hasNativeFont && gk.fontFileId != 0u && gk.fontFileId != curFontLoaded) {
                if (text_font_load_by_file_id(gk.fontFileId) != 0u) curFontLoaded = gk.fontFileId;
            }
            const bool groupNative = (curFontLoaded != 0u);
            u32 grpGlyphCnt = 0u;

            if (groupNative) {
                char* const dstBuf = reinterpret_cast<char*>(text_font_get_utf8_buffer());
                const u32 dstCap = min<u32>(text_font_get_utf8_capacity(), 2048u);
                MultiArray<u16, 2048> byteToChar{};
                MultiArray<u8,  2048> byteToSpan{};
                u32 encLen = 0u;
                u16 segCharBase = globalCharIdx;
                u16 curChar = segCharBase;
                bool hasAnyChar = false;

                auto flush_native_chunk = [&]() noexcept {
                    if (encLen == 0u) return;
                    if (hasAnyChar) globalCharIdx = static_cast<u16>(curChar + 1u);
                    text_font_set_keyframe_map_count(0u);
                    const u32 gCount = text_font_shape(encLen, gk.pxSize);
                    const float shapedAsc = text_font_get_baseline_offset();
                    if (shapedAsc > 0.0f) {
                        for (u32 s = gStart; s < gEnd; ++s) spans[s].runAsc = shapedAsc;
                    }
                    const Glyph* hbGlyphs = text_font_get_glyph_buffer();
                    float penAcc = 0.0f;
                    for (u32 gi = 0u; gi < gCount && grpGlyphCnt < kGrpBufCap; ++gi) {
                        const Glyph& hg = hbGlyphs[gi];
                        const bool isSp   = (hg.cluster < encLen) && is_ws_byte(static_cast<u8>(dstBuf[hg.cluster]));
                        const bool hasBmp = (hg.atlasWidth > 0u && hg.atlasHeight > 0u);
                        const float bearX = hg.x - penAcc;
                        penAcc += hg.advanceX;
                        u8 fl = GF_VIS;
                        if (isSp)   fl |= GF_SPACE;
                        if (hasBmp) fl |= GF_BMP;
                        const u16 gCharIdx  = (hg.cluster < 2048u) ? byteToChar[hg.cluster] : segCharBase;
                        const u8  ownerSpan = (hg.cluster < 2048u) ? byteToSpan[hg.cluster] : static_cast<u8>(gStart);
                        grpBuf[grpGlyphCnt++] = FlowGlyph{
                            bearX,
                            hg.y,
                            hg.advanceX + (isSp ? 0.0f : gk.lsPx),
                            0.0f, 0.0f,
                            static_cast<u16>(hg.atlasX),
                            static_cast<u16>(hg.atlasY),
                            static_cast<u16>(hg.atlasWidth),
                            static_cast<u16>(hg.atlasHeight),
                            FlowGlyph::pack_char_span(gCharIdx, ownerSpan),
                            FlowGlyph::pack_meta(0u, ownerSpan, fl)
                        };
                    }
                    encLen = 0u;
                    segCharBase = globalCharIdx;
                    curChar = segCharBase;
                    hasAnyChar = false;
                };

                for (u32 s = gStart; s < gEnd; ++s) {
                    const char* rawStr = strings_.data() + spans[s].utf8Off;
                    const u32   rawLen = spans[s].utf8Len;
                    const char* cur = rawStr;
                    const char* const rawEnd = rawStr + rawLen;
                    while (cur < rawEnd) {
                        if (*cur == '\n') {
                            flush_native_chunk();
                            if (grpGlyphCnt < kGrpBufCap) {
                                grpBuf[grpGlyphCnt++] = FlowGlyph{
                                    0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                    0u, 0u, 0u, 0u,
                                    FlowGlyph::pack_char_span(globalCharIdx++, static_cast<u8>(s)),
                                    FlowGlyph::pack_meta(0u, static_cast<u8>(s), GF_NL)
                                };
                            }
                            segCharBase = globalCharIdx;
                            curChar = segCharBase;
                            hasAnyChar = false;
                            ++cur;
                            continue;
                        }
                        if (encLen + 4u > dstCap) flush_native_chunk();
                        const u32 cp  = utf8_decode_next(cur, rawEnd);
                        const u32 xcp = apply_text_transform_cp(cp, gk.textTransform);
                        if (hasAnyChar && !is_combining_mark(xcp)) {
                            ++curChar;
                        }
                        hasAnyChar = true;
                        const u32 bStart = encLen;
                        encLen += utf8_encode_cp(xcp, dstBuf + encLen);
                        for (u32 b = bStart; b < encLen && b < 2048u; ++b) {
                            byteToChar[b] = curChar;
                            byteToSpan[b] = static_cast<u8>(s);
                        }
                    }
                }
                flush_native_chunk();
            } else {
                // Headless fallback (no font file loaded): still tracks continuous grapheme clusters across spans!
                bool hasAny = false;
                u16 curChar = globalCharIdx;
                for (u32 s = gStart; s < gEnd; ++s) {
                    const char* rawStr = strings_.data() + spans[s].utf8Off;
                    const char* cur    = rawStr;
                    const char* rawEnd = rawStr + spans[s].utf8Len;
                    while (cur < rawEnd && grpGlyphCnt < kGrpBufCap) {
                        if (*cur == '\n') {
                            if (hasAny) { globalCharIdx = static_cast<u16>(curChar + 1u); hasAny = false; }
                            grpBuf[grpGlyphCnt++] = FlowGlyph{
                                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                0u, 0u, 0u, 0u,
                                FlowGlyph::pack_char_span(globalCharIdx++, static_cast<u8>(s)),
                                FlowGlyph::pack_meta(0u, static_cast<u8>(s), GF_NL)
                            };
                            curChar = globalCharIdx;
                            ++cur;
                            continue;
                        }
                        const u32 cp = utf8_decode_next(cur, rawEnd);
                        const bool isComb = is_combining_mark(cp);
                        if (hasAny && !isComb) ++curChar;
                        hasAny = true;
                        if (isComb) continue;
                        const bool isSp = (cp == ' ' || cp == '\t');
                        const float adv = isSp ? (gk.pxSize * 0.30f) : (gk.pxSize * 0.55f + gk.lsPx);
                        const u8 fl = GF_VIS | (isSp ? GF_SPACE : GF_BMP);
                        grpBuf[grpGlyphCnt++] = FlowGlyph{
                            0.0f,
                            -spans[s].runAsc,
                            adv,
                            0.0f, 0.0f,
                            0u, 0u,
                            isSp ? static_cast<u16>(0u) : static_cast<u16>(gk.pxSize * 0.50f),
                            isSp ? static_cast<u16>(0u) : static_cast<u16>(gk.pxSize * 0.78f),
                            FlowGlyph::pack_char_span(curChar, static_cast<u8>(s)),
                            FlowGlyph::pack_meta(0u, static_cast<u8>(s), fl)
                        };
                    }
                }
                if (hasAny) globalCharIdx = static_cast<u16>(curChar + 1u);
            }

            // Commit shaped group glyphs contiguously per span & compute naturalAdvW
            for (u32 s = gStart; s < gEnd; ++s) {
                spans[s].glyphBegin  = writeCursor;
                spans[s].glyphCount  = 0u;
                spans[s].naturalAdvW = 0.0f;
                for (u32 k = 0u; k < grpGlyphCnt; ++k) {
                    if (grpBuf[k].span() == static_cast<u8>(s)) {
                        push_glyph(grpBuf[k]);
                        spans[s].glyphCount++;
                        if (!(grpBuf[k].flags() & GF_NL)) {
                            spans[s].naturalAdvW += grpBuf[k].adv;
                        }
                    }
                }
            }
            gStart = gEnd;
        }

        fs.totalChars = globalCharIdx;
        if (!reusingSlice || overflowedReuse) {
            glyphUsed_ = std::max(glyphUsed_, writeCursor);
            fs.ownGlyphCap = totalWritten;
        }
        fs.lastShapedFileId = fileId;
    }

    // ------------------------------------------------------------------------
    // STEP 2: Continuous FLOW_WEIGHT Inline Placement (0 HarfBuzz reshape!)
    //   - fw == 1.0 : full natural advance (classic wrap/justify/ellipsis)
    //   - 0 < fw < 1: smooth box expansion (w_eff = naturalAdvW * fw) with
    //                 natural internal glyph spacing centered in slot
    //   - fw == 0 && paintActive: floating overlay at curX, advancing 0 px!
    // ------------------------------------------------------------------------
    constexpr u32 kMaxFlatGlyphs = 2048u;
    MultiArray<u32, kMaxFlatGlyphs> activeGlyphIdx;
    u32 flatCount = 0u;
    const float wordGapPx = fs.wordGap * safeSx;

    for (u32 c = 0u; c < fs.spanCount; ++c) {
        if (!activeMask.test_bit(c)) continue;
        const SpanMeta& sp = spans[c];
        for (u32 g = 0u; g < sp.glyphCount && flatCount < kMaxFlatGlyphs; ++g) {
            const u32 gIdx = sp.glyphBegin + g;
            glyphs_[gIdx].or_flag(GF_VIS);
            activeGlyphIdx[flatCount++] = gIdx;
        }
    }

    if (flatCount == 0u) {
        fs.resolvedBoxW      = (fs.flowFlags & FLOW_EXPLICIT_W) ? (fs.explicitW * safeSx) : 0.0f;
        fs.resolvedBoxH      = (fs.flowFlags & FLOW_EXPLICIT_H) ? (fs.explicitH * safeSx) : 0.0f;
        fs.resolvedLineCount = 0u;
        fs.lastFlowSig       = flowSig;
        fs.lastActiveBB      = activeMask.words[0];
        fs.lastActiveMask    = activeMask;
        fs.lastScaleX        = safeSx;
        fs.lastFontFileCount = curFontFiles;
        fs.dirty             = 0u;
        ++fs.reflowCount;
        return false;
    }

    const bool hasExplicitW = (fs.flowFlags & FLOW_EXPLICIT_W) != 0u && fs.explicitW > 1.0f;
    const bool hasExplicitH = (fs.flowFlags & FLOW_EXPLICIT_H) != 0u && fs.explicitH > 1.0f;
    const bool noWrap       = (fs.flowFlags & FLOW_NOWRAP) != 0u;
    const bool wantEllipsis = (fs.flowFlags & FLOW_ELLIPSIS) != 0u;

    const float contentExplicitW = std::max(1.0f, fs.explicitW - box::pad_horiz(fs.pad));
    const float contentExplicitH = std::max(1.0f, fs.explicitH - box::pad_vert(fs.pad));
    const float maxW = hasExplicitW ? (contentExplicitW * safeSx) : 1.0e9f;
    u32 maxLines = MAX_FLOW_LINES;
    if (noWrap) {
        maxLines = 1u;
    } else if (hasExplicitH) {
        const u32 fitLines = static_cast<u32>(std::floor((contentExplicitH * safeSx) / lineHeightPx));
        maxLines = std::max(1u, std::min(MAX_FLOW_LINES, fitLines));
    }

    MultiArray<u8, MAX_FLOW_LINES>    lineHardBreak{};
    MultiArray<float, MAX_FLOW_LINES> lineTrimmedW{};
    MultiArray<u32, MAX_FLOW_LINES>   lineSpaceCnt{};
    MultiArray<float, MAX_FLOW_LINES> lineMaxAsc{};
    MultiArray<float, MAX_FLOW_LINES> lineMaxH{};
    lineHardBreak.fill(0u);
    lineTrimmedW.fill(0.0f);
    lineSpaceCnt.fill(0u);
    lineMaxAsc.fill(ascender);
    lineMaxH.fill(lineHeightPx);

    auto eff_adv = [&](const FlowGlyph& g) noexcept -> float {
        return g.adv * spanFlow[g.span()];
    };

    u32 curLine = 0u;
    float curX = 0.0f;
    bool overflowed = false;
    u8 prevSpanIdx = 0xFFu;

    u32 fi = 0u;
    while (fi < flatCount) {
        FlowGlyph& g0 = glyphs_[activeGlyphIdx[fi]];
        const u8 sIdx0 = g0.span();
        const float fw0 = spanFlow[sIdx0];

        if (wordGapPx > 0.0f && prevSpanIdx != 0xFFu && sIdx0 != prevSpanIdx && curX > 0.0f && fw0 > 1e-4f) {
            curX += wordGapPx * fw0;
        }
        prevSpanIdx = sIdx0;

        if (g0.flags() & GF_NL) {
            g0.set_line(static_cast<u8>(curLine));
            g0.clear_flag(GF_VIS);
            if (curLine < MAX_FLOW_LINES) lineHardBreak[curLine] = 1u;
            if (curLine + 1u < maxLines) {
                ++curLine;
                curX = 0.0f;
            } else {
                overflowed = true;
                for (u32 k = fi + 1u; k < flatCount; ++k) {
                    glyphs_[activeGlyphIdx[k]].clear_flag(GF_VIS);
                }
                break;
            }
            ++fi;
            continue;
        }

        // Smooth partial-flow or floating-overlay span (0 <= fw < 1):
        // Keeps natural internal kerning centered in its allocated [curX .. curX + wEff] slot!
        if (fw0 < 0.9999f) {
            u32 spEnd = fi;
            float natW = 0.0f;
            while (spEnd < flatCount) {
                const FlowGlyph& sg = glyphs_[activeGlyphIdx[spEnd]];
                if (sg.span() != sIdx0 || (sg.flags() & GF_NL)) break;
                natW += sg.adv;
                ++spEnd;
            }
            const float wEff = natW * fw0;
            if (hasExplicitW && !noWrap && curX > 0.0f && fw0 > 1e-4f && (curX + wEff > maxW + 0.01f)) {
                if (curLine + 1u < maxLines) {
                    ++curLine;
                    curX = 0.0f;
                } else {
                    overflowed = true;
                }
            }
            float slotShift = 0.0f;
            if (fs.textAlign == 1u) slotShift = (wEff - natW) * 0.5f;
            else if (fs.textAlign == 2u) slotShift = (wEff - natW);
            float localPen = 0.0f;
            for (u32 k = fi; k < spEnd; ++k) {
                FlowGlyph& sg = glyphs_[activeGlyphIdx[k]];
                sg.set_line(static_cast<u8>(curLine));
                sg.x = curX + slotShift + localPen;
                localPen += sg.adv;
            }
            curX += wEff;
            if (fw0 > 1e-4f && curLine < MAX_FLOW_LINES) {
                lineTrimmedW[curLine] = std::max(lineTrimmedW[curLine], curX);
            }
            fi = spEnd;
            continue;
        }

        if (g0.flags() & GF_SPACE) {
            g0.set_line(static_cast<u8>(curLine));
            g0.x = curX;
            curX += g0.adv;
            ++fi;
            continue;
        }

        u32 wordEnd = fi;
        float wordW = 0.0f;
        while (wordEnd < flatCount) {
            const FlowGlyph& wg = glyphs_[activeGlyphIdx[wordEnd]];
            if ((wg.flags() & (GF_SPACE | GF_NL)) || spanFlow[wg.span()] < 0.9999f) break;
            wordW += wg.adv;
            ++wordEnd;
        }

        if (hasExplicitW && !noWrap && curX > 0.0f && (curX + wordW > maxW + 0.01f)) {
            if (curLine + 1u < maxLines) {
                for (i32 b = static_cast<i32>(fi) - 1; b >= 0; --b) {
                    FlowGlyph& prev = glyphs_[activeGlyphIdx[static_cast<u32>(b)]];
                    if (prev.line() != curLine) break;
                    if (prev.flags() & GF_SPACE) prev.clear_flag(GF_VIS);
                    else break;
                }
                ++curLine;
                curX = 0.0f;
            } else {
                overflowed = true;
            }
        }

        for (u32 k = fi; k < wordEnd; ++k) {
            FlowGlyph& wg = glyphs_[activeGlyphIdx[k]];
            const float ga = eff_adv(wg);
            if (hasExplicitW && (curX + ga > maxW + 0.01f)) {
                if (!noWrap && curX > 0.0f && curLine + 1u < maxLines) {
                    ++curLine;
                    curX = 0.0f;
                } else {
                    overflowed = true;
                    if (!wantEllipsis) {
                        wg.set_line(static_cast<u8>(curLine));
                        wg.clear_flag(GF_VIS);
                        curX += ga;
                        continue;
                    }
                }
            }
            wg.set_line(static_cast<u8>(curLine));
            wg.x = curX;
            curX += ga;
        }
        prevSpanIdx = glyphs_[activeGlyphIdx[wordEnd - 1u]].span();
        fi = wordEnd;
    }

    const u32 lineCount = std::min(curLine + 1u, maxLines);

    // ------------------------------------------------------------------------
    // STEP 2B: Mixed-Font / Mixed-Size Baseline Alignment per Line
    // ------------------------------------------------------------------------
    for (u32 k = 0u; k < flatCount; ++k) {
        const FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
        if (!(g.flags() & GF_VIS)) continue;
        const u32 l = g.line();
        if (l >= lineCount) continue;
        const SpanMeta& sp = spans[g.span()];
        if (sp.runAsc   > lineMaxAsc[l]) lineMaxAsc[l] = sp.runAsc;
        if (sp.runLineH > lineMaxH[l])   lineMaxH[l]   = sp.runLineH;
    }

    MultiArray<float, MAX_FLOW_LINES> lineBaseY{};
    float totalLinesH = 0.0f;
    for (u32 l = 0u; l < lineCount; ++l) {
        const float lAsc  = lineMaxAsc[l];
        const float lDesc = lAsc * 0.125f;
        const float lH    = lineMaxH[l];
        lineBaseY[l] = totalLinesH + (lH + lAsc - lDesc) * 0.5f;
        totalLinesH += lH;
    }
    for (u32 k = 0u; k < flatCount; ++k) {
        FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
        const u32 l = g.line();
        if (l < lineCount) g.y = lineBaseY[l];
    }

    // ------------------------------------------------------------------------
    // STEP 3: Zero-Allocation Glyph-Level "hel..." Ellipsis Truncation
    // ------------------------------------------------------------------------
    const float ellipsisTotalW = 3.0f * fs.dotAdv;
    if (overflowed && wantEllipsis && hasExplicitW && lineCount > 0u) {
        const u32 lastL = lineCount - 1u;
        const float budget = std::max(0.0f, maxW - ellipsisTotalW);
        float keptEndX = 0.0f;
        for (u32 k = 0u; k < flatCount; ++k) {
            FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
            if (g.line() > lastL) {
                g.clear_flag(GF_VIS);
                continue;
            }
            if (g.line() == lastL && (g.flags() & GF_VIS)) {
                if (g.x + g.adv <= budget + 0.01f) {
                    if (!(g.flags() & GF_SPACE)) keptEndX = g.x + g.adv;
                } else {
                    g.clear_flag(GF_VIS);
                }
            }
        }
        for (i32 k = static_cast<i32>(flatCount) - 1; k >= 0; --k) {
            FlowGlyph& g = glyphs_[activeGlyphIdx[static_cast<u32>(k)]];
            if (g.line() != lastL || !(g.flags() & GF_VIS)) continue;
            if (g.flags() & GF_SPACE) g.clear_flag(GF_VIS);
            else {
                keptEndX = g.x + g.adv;
                break;
            }
        }
        fs.hasEllipsis  = 1u;
        fs.ellipsisLine = static_cast<u8>(lastL);
        fs.ellipsisX    = keptEndX;
        fs.ellipsisY    = lineBaseY[lastL];
    }

    // ------------------------------------------------------------------------
    // STEP 4: Trimmed Line Widths & 4 Word Alignments (Left/Center/Right/Justify)
    // ------------------------------------------------------------------------
    MultiArray<i32, MAX_FLOW_LINES> lastNonSpaceFlat{};
    lastNonSpaceFlat.fill(-1);
    for (u32 k = 0u; k < flatCount; ++k) {
        const FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
        const u32 l = g.line();
        if (!(g.flags() & GF_VIS) || l >= lineCount) continue;
        if (spanFlow[g.span()] >= 0.9999f && !(g.flags() & GF_SPACE)) {
            lineTrimmedW[l] = std::max(lineTrimmedW[l], g.x + g.adv);
            lastNonSpaceFlat[l] = static_cast<i32>(k);
        }
    }
    if (fs.hasEllipsis && fs.ellipsisLine < lineCount) {
        lineTrimmedW[fs.ellipsisLine] = std::max(lineTrimmedW[fs.ellipsisLine], fs.ellipsisX + ellipsisTotalW);
    }

    for (u32 k = 0u; k < flatCount; ++k) {
        const FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
        const u32 l = g.line();
        if (!(g.flags() & GF_VIS) || l >= lineCount) continue;
        if ((g.flags() & GF_SPACE) && static_cast<i32>(k) < lastNonSpaceFlat[l]) {
            lineSpaceCnt[l]++;
        }
    }

    float maxLineW = 0.0f;
    for (u32 l = 0u; l < lineCount; ++l) {
        if (lineTrimmedW[l] > maxLineW) maxLineW = lineTrimmedW[l];
    }

    const float resolvedBoxW = hasExplicitW ? maxW : maxLineW;
    const float resolvedBoxH = hasExplicitH ? (fs.explicitH * safeSx) : totalLinesH;

    MultiArray<float, MAX_FLOW_LINES> lineExtraSpace{};
    MultiArray<float, MAX_FLOW_LINES> lineShiftX{};
    lineExtraSpace.fill(0.0f);
    lineShiftX.fill(0.0f);

    for (u32 l = 0u; l < lineCount; ++l) {
        const float delta = std::max(0.0f, resolvedBoxW - lineTrimmedW[l]);
        if (fs.textAlign == 1u) {
            lineShiftX[l] = delta * 0.5f;
        } else if (fs.textAlign == 2u) {
            lineShiftX[l] = delta;
        } else if (fs.textAlign == 3u) {
            const bool isLastLine  = (l + 1u == lineCount);
            const bool isEllipLine = (fs.hasEllipsis != 0u && l == fs.ellipsisLine);
            if (!isLastLine && !lineHardBreak[l] && !isEllipLine && lineSpaceCnt[l] > 0u) {
                lineExtraSpace[l] = delta / static_cast<float>(lineSpaceCnt[l]);
            }
        }
    }

    MultiArray<float, MAX_FLOW_LINES> justifyAcc{};
    justifyAcc.fill(0.0f);
    for (u32 k = 0u; k < flatCount; ++k) {
        FlowGlyph& g = glyphs_[activeGlyphIdx[k]];
        const u32 l = g.line();
        if (!(g.flags() & GF_VIS) || l >= lineCount) continue;
        g.x += lineShiftX[l] + justifyAcc[l];
        if ((g.flags() & GF_SPACE) && lineExtraSpace[l] > 0.0f && static_cast<i32>(k) < lastNonSpaceFlat[l]) {
            justifyAcc[l] += lineExtraSpace[l];
        }
    }
    if (fs.hasEllipsis && fs.ellipsisLine < lineCount) {
        fs.ellipsisX += lineShiftX[fs.ellipsisLine];
    }

    fs.resolvedBoxW      = resolvedBoxW;
    fs.resolvedBoxH      = resolvedBoxH;
    fs.resolvedLineCount = lineCount;
    fs.lastFlowSig       = flowSig;
    fs.lastActiveBB      = activeMask.words[0];
    fs.lastActiveMask    = activeMask;
    fs.lastScaleX        = safeSx;
    fs.lastFontFileCount = curFontFiles;
    fs.dirty             = 0u;
    ++fs.reflowCount;

    if (ua.has_rules(slot) || fs.hasSpanUnits != 0u) {
        emit_units(slot, ua, specs, fxArena, 0u, nullptr);
    }
    return true;
}

void FlowArena::ensure_dyn_slice(u32 slot, u32 glyphCnt) noexcept {
    if (slot >= slots_.capacity() || glyphCnt == 0u) return;
    FlowSlot& fs = slots_[slot];
    if (fs.dynCap < glyphCnt) {
        const u32 needed = dynUsed_ + glyphCnt;
        if (needed > dyn_.capacity()) [[unlikely]] dyn_.ensure_capacity(needed, GlyphDyn::identity());
        fs.dynBegin = dynUsed_;
        fs.dynCap   = glyphCnt;
        dynUsed_    = needed;
    }
}

u32 FlowArena::emit_units(
    u32 slot,
    unit::Arena& ua, Specs& specs, effect_catalog::FxArena& fxArena,
    u16 ctrlTypeId, void* posPtr
) noexcept {
    if (!glyphs_.data() || slot >= slots_.capacity()) return 0u;
    FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.ownGlyphCap == 0u) return 0u;

    auto& engine = vm::VM::get();
    const bool hasSlotRules = ua.has_rules(slot);
    const unit::Slot* sd0 = ua.slot(slot);
    const u32 gTotal   = fs.ownGlyphCap;
    const FlowGlyph* gl = glyphs_.data() + fs.ownGlyphBegin;

    struct UnitSlice {
        u16   b;
        u16   e;
        u16   line;
        u16   sub;
        u16   tape;
        float startMs;
        float endMs;
    };
    constexpr u32 MAX_LOCAL_UNITS = 1024u;
    UnitSlice slices[MAX_LOCAL_UNITS];
    u32 sliceCnt = 0u;

    auto append_split_range = [&](u32 rBegin, u32 rEnd, u8 splitCode, u16 tape, float baseStartMs, float baseDurMs, float staggerMs) noexcept {
        if (rEnd <= rBegin) return;
        u32 localSub = 0u;
        if (splitCode == 1u) {
            u32 i = rBegin;
            u16 curLine = 0u, wordInLine = 0u;
            while (i < rEnd && sliceCnt < MAX_LOCAL_UNITS) {
                const u8 fl = gl[i].flags();
                if (!(fl & GF_VIS) || (fl & (GF_SPACE | GF_NL))) { ++i; continue; }
                const u32 b = i;
                const u8 l0 = gl[i].line();
                if (l0 != curLine) { curLine = l0; wordInLine = 0u; }
                while (i < rEnd) {
                    const u8 fi = gl[i].flags();
                    if (!(fi & GF_VIS) || (fi & (GF_SPACE | GF_NL)) || gl[i].line() != l0) break;
                    ++i;
                }
                const float st = baseStartMs + static_cast<float>(localSub++) * staggerMs;
                slices[sliceCnt++] = UnitSlice{ static_cast<u16>(b), static_cast<u16>(i), l0, wordInLine++, tape, st, st + baseDurMs };
            }
        } else if (splitCode == 2u) {
            u32 i = rBegin;
            u16 curLine = 0u, subInLine = 0u;
            while (i < rEnd && sliceCnt < MAX_LOCAL_UNITS) {
                const u8 fl = gl[i].flags();
                if (!(fl & GF_VIS) || (fl & (GF_SPACE | GF_NL))) { ++i; continue; }
                const u32 b = i;
                const u16 cid = gl[i].char_index();
                const u8  l0  = gl[i].line();
                if (l0 != curLine) { curLine = l0; subInLine = 0u; }
                while (i < rEnd && gl[i].char_index() == cid && (gl[i].flags() & GF_VIS) && !(gl[i].flags() & (GF_SPACE | GF_NL))) {
                    ++i;
                }
                const float st = baseStartMs + static_cast<float>(localSub++) * staggerMs;
                slices[sliceCnt++] = UnitSlice{ static_cast<u16>(b), static_cast<u16>(i), l0, subInLine++, tape, st, st + baseDurMs };
            }
        } else if (splitCode == 3u) {
            u32 i = rBegin;
            while (i < rEnd && sliceCnt < MAX_LOCAL_UNITS) {
                if (!(gl[i].flags() & GF_VIS) || (gl[i].flags() & GF_NL)) { ++i; continue; }
                const u32 b = i;
                const u8 l0 = gl[i].line();
                while (i < rEnd && gl[i].line() == l0) ++i;
                const float st = baseStartMs + static_cast<float>(localSub++) * staggerMs;
                slices[sliceCnt++] = UnitSlice{ static_cast<u16>(b), static_cast<u16>(i), l0, 0u, tape, st, st + baseDurMs };
            }
        } else if (sliceCnt < MAX_LOCAL_UNITS) {
            slices[sliceCnt++] = UnitSlice{ static_cast<u16>(rBegin), static_cast<u16>(rEnd), 0u, 0u, tape, baseStartMs, baseStartMs + baseDurMs };
        }
    };

    if (hasSlotRules || fs.hasSpanUnits == 0u) {
        const u8 splitCode  = sd0 ? sd0->split : 0u;
        const float defStag = sd0 ? sd0->staggerMs : 0.0f;
        const float defDur  = sd0 ? sd0->durMs : 0.0f;
        append_split_range(0u, gTotal, splitCode, 0u, 0.0f, defDur, defStag);
    } else {
        // Per-span autonomous sub-unit splitting (each Span can independently choose split: word/char + stagger + unitTape!)
        const SpanMeta* spans = spans_.data() + fs.spanBegin;
        for (u32 c = 0u; c < fs.spanCount; ++c) {
            const SpanMeta& sp = spans[c];
            if (sp.glyphCount == 0u || !(sp.flags & SF_HAS_UNITS)) continue;
            if (sp.glyphBegin < fs.ownGlyphBegin) continue;
            const u32 rb = sp.glyphBegin - fs.ownGlyphBegin;
            const u32 re = min<u32>(rb + sp.glyphCount, gTotal);
            const float durMs = max(1.0f, static_cast<float>(sp.endRelMs - sp.startRelMs));
            append_split_range(rb, re, sp.splitMode, sp.unitTape,
                               static_cast<float>(sp.startRelMs), durMs, static_cast<float>(sp.staggerMsQ));
        }
    }

    if (sliceCnt == 0u) return 0u;
    if (!ua.begin_emit(slot, sliceCnt)) return 0u;

    unit::Slot* sd = ua.slot_mut(slot);
    const unit::Rule* rules = (sd && sd->ruleCount > 0u) ? ua.rules(sd->ruleBegin) : nullptr;
    const u32 ruleCnt       = sd ? sd->ruleCount : 0u;
    float maxSettle         = 0.0f;

    const CtrlDef* cd = (ctrlTypeId != 0u) ? CtrlReg::get().def(ctrlTypeId) : nullptr;
    const bool hasAddHook = (cd != nullptr) && ((cd->hooks() & hk_bit(HK_ADD)) != 0u);

    for (u32 idx = 0u; idx < sliceCnt; ++idx) {
        const UnitSlice& sp = slices[idx];
        float minX = 1e9f, maxX = -1e9f, avgY = 0.0f;
        u32 visCnt = 0u;
        for (u32 g = sp.b; g < sp.e; ++g) {
            if (!(gl[g].flags() & GF_VIS)) continue;
            if (gl[g].x < minX) minX = gl[g].x;
            if (gl[g].x + gl[g].adv > maxX) maxX = gl[g].x + gl[g].adv;
            avgY += gl[g].y;
            ++visCnt;
        }
        const float cx = (visCnt > 0u) ? ((minX + maxX) * 0.5f) : 0.0f;
        const float cy = (visCnt > 0u) ? (avgY / static_cast<float>(visCnt)) : 0.0f;
        const u32 sh = murmur3_fmix32((slot + 1u) * 73856093u ^ (idx + 1u) * 19349663u);
        const float seed = static_cast<float>(sh & 0x00FFFFFFu) * (1.0f / 16777216.0f);

        Unit u;
        un::init(u, 0u, static_cast<u16>(slot));
        un::set_slice(u, sp.b, sp.e);
        un::set_timing(u, sp.startMs, sp.endMs);
        if (sp.tape != 0u) {
            un::set_tape(u, sp.tape);
            if (const vm::Tape* tp = engine.at(sp.tape); tp && tp->settleMs > 0.0f) {
                maxSettle = max(maxSettle, sp.startMs + tp->settleMs);
            }
        }

        for (u32 r = 0u; r < ruleCnt; ++r) {
            const unit::Rule& rule = rules[r];
            if (!engine.pred(rule.whenTape, idx, sliceCnt, sp.line, cx, cy, seed)) continue;
            if (rule.flags & 1u) {
                const float rs = static_cast<float>(idx) * rule.staggerMs;
                un::set_timing(u, rs, rs + rule.durMs);
            }
            if (rule.cpuTape != 0u) un::set_tape(u, rule.cpuTape);
            if (rule.gpuSchema != 0u) un::set_schema(u, rule.gpuSchema);
            if (rule.fxSlot != INVALID_U16) {
                un::set_fx_head(u, rule.fxSlot);
                un::set_fx_cnt(u, static_cast<u8>(min<u32>(255u, un::fx_cnt(u) + 1u)));
            }
            if (rule.blend != 0u) un::set_blend(u, rule.blend);
            if (rule.settleMs > 0.0f) {
                const float endH = un::start_ms(u) + rule.settleMs;
                if (endH > maxSettle) maxSettle = endH;
            }
        }

        const unit::Meta meta = unit::make_meta(
            static_cast<u16>(idx), static_cast<u16>(sliceCnt),
            sp.line, sp.sub, cx, cy
        );
        u32 localIdx = 0u;
        Unit* pushed = ua.push(slot, u, meta, localIdx);

        if (hasAddHook && pushed != nullptr) {
            HookCtx ctx{};
            ctx.pos   = posPtr;
            ctx.fx    = &fxArena;
            ctx.specs = &specs;
            ctx.arg   = pushed;
            ctx.slot  = slot;
            ctx.sub   = localIdx;
            CtrlReg::get().call(ctrlTypeId, HK_ADD, ctx);
        }
    }

    ua.finalize(slot);
    if (const unit::Slot* fsd = ua.slot(slot)) {
        bool allSettle = (fsd->bucketCount > 0u) && (maxSettle > 0.0f);
        const unit::Bucket* bks = ua.buckets(fsd->bucketBegin);
        for (u32 b = 0u; b < fsd->bucketCount && allSettle; ++b) {
            const vm::Tape* tp = engine.at(bks[b].tape);
            if (!tp || !(tp->flags & vm::tf::SETTLE) ||
                (bks[b].fxSlot != INVALID_U16 && fxArena.has_sub(bks[b].fxSlot))) {
                allSettle = false;
            }
        }
        ua.set_horizon(slot, maxSettle, allSettle);
        if ((fsd->flags & (unit::sf::HAS_BLEND | unit::sf::HAS_GPU)) != 0u) {
            Spec& spec = specs.mut(slot);
            if (fsd->flags & unit::sf::HAS_BLEND) spec.flags |= spec_f::UNIT_BLEND;
            if (fsd->flags & unit::sf::HAS_GPU)   spec.flags |= spec_f::UNIT_GPU;
            spec.settleMs = max(spec.settleMs, maxSettle);
            spec.rehash();
        }
    }

    ensure_dyn_slice(slot, gTotal);
    return sliceCnt;
}

bool FlowArena::eval_units_to_glyph_dyn(
    u32 slot,
    double nowMs,
    double startMs,
    double durMs,
    float bass,
    float itemX, float itemY, float itemW, float itemH,
    unit::Arena& ua,
    effect_catalog::FxArena& fxArena,
    const AudioMap* audio
) noexcept {
    if (!ua.has(slot)) return false;
    if (slot >= slots_.capacity()) return false;

    FlowSlot& fs = slots_[slot];
    if (!fs.active || fs.ownGlyphCap == 0u) return false;
    ensure_dyn_slice(slot, fs.ownGlyphCap);
    if (fs.dynBegin == INVALID_U32) return false;

    const unit::Slot* sd = ua.slot(slot);
    if (!sd || sd->count == 0u) return false;

    const float localMs = static_cast<float>(nowMs - startMs);
    const bool extLive  = !(sd->flags & unit::sf::CAN_SETTLE) && (bass != 0.0f || fxArena.has_sub());
    if (ua.can_skip_eval(slot, localMs, extLive)) return true;

    const float localTimeSec = localMs * 0.001f;
    const float durSec       = static_cast<float>(max(0.0, durMs) * 0.001);
    const float nowSec       = static_cast<float>(nowMs * 0.001);

    const auto& engine = vm::VM::get();
    unit::Dyn* unitDynBase = ua.dyn_mut(0u);
    const unit::Bucket* buckets = ua.buckets(sd->bucketBegin);

    for (u32 b = 0u; b < sd->bucketCount; ++b) {
        const unit::Bucket& bk = buckets[b];
        if (bk.tape == 0u || bk.count == 0u) continue;
        const float* pPtr = nullptr;
        u32 pCnt = 0u;
        if (bk.fxSlot != INVALID_U16 && bk.fxSlot < fxArena.instanceCount) {
            if (fxArena.has_sub(bk.fxSlot)) {
                fxArena.eval_sub(bk.fxSlot, localTimeSec, durSec, nowSec, bass);
            }
            const Fx& fx = fxArena.item(bk.fxSlot);
            pCnt = fx.floats();
            pPtr = (pCnt > 0u) ? fxArena.reg_ptr(fx.roff()) : nullptr;
        }
        engine.exec_bucket(
            bk.tape, ua, sd->begin, bk,
            localTimeSec, durSec, nowSec, bass,
            itemX, itemY, itemW, itemH,
            pPtr, pCnt, unitDynBase, audio
        );
    }

    GlyphDyn* gDyn         = dyn_.data() + fs.dynBegin;
    const Unit* units      = ua.units(sd->begin);
    const unit::Dyn* uDyns = ua.dyn(sd->begin);

    // Direct-overwrite contract: GlyphDyn === unit::Dyn (32B exact -> 0 FP math, 0 CharRange merge!)
    if (sd->count > 1u || un::begin(units[0]) > 0u || un::end(units[0]) < fs.ownGlyphCap) {
        for (u32 i = 0u; i < fs.ownGlyphCap; ++i) gDyn[i] = GlyphDyn::identity();
    }
    for (u32 ui = 0u; ui < sd->count; ++ui) {
        const Unit& u       = units[ui];
        const unit::Dyn& ud = uDyns[ui];
        const u32 gb = min<u32>(un::begin(u), fs.ownGlyphCap);
        const u32 ge = min<u32>(un::end(u), fs.ownGlyphCap);
        for (u32 g = gb; g < ge; ++g) gDyn[g] = ud;
    }
    ua.commit_eval(slot, localMs);
    return true;
}

// ============================================================================
// 3. SpanBuilder IMPLEMENTATION (SINGLE CONSTRUCTION GATE)
// ============================================================================
u32 SpanBuilder::add(StringSpan utf8, i32 startRelMs, i32 endRelMs) noexcept {
    SpanDesc desc{};
    desc.text       = utf8;
    desc.startRelMs = startRelMs;
    desc.endRelMs   = endRelMs;
    return add(desc);
}

u32 SpanBuilder::add(const SpanDesc& desc) noexcept {
    if (!arena || !parentStyle) return INVALID_U32;
    SpanDesc eff = desc;
    if (!eff.hasFlowBefore && (addDefaults.flags & 1u)) {
        eff.flowBefore = addDefaults.flowBefore;
    }
    if (!eff.hasFlowDefault && (addDefaults.flags & 2u)) {
        eff.flowDefault = addDefaults.flowDefault;
    }
    if (eff.spanTape == 0u && (addDefaults.flags & 4u)) {
        eff.spanTape = addDefaults.spanTape;
    }
    if (!eff.hasSplit && (addDefaults.flags & 8u)) {
        eff.splitMode = addDefaults.splitMode;
        eff.staggerMs = addDefaults.staggerMs;
    }
    if (eff.unitTape == 0u && (addDefaults.flags & 8u)) {
        eff.unitTape = addDefaults.unitTape;
    }

    const u32 localIdx = span_count();
    const u32 gIdx = arena->add_span(slot, eff, fxArena);
    if (gIdx == INVALID_U32) return INVALID_U32;

    if (eff.keyframes != nullptr && eff.kfCount > 0u) {
        arena->set_span_keyframes(gIdx, *parentStyle, eff.keyframes, eff.kfCount, eff.defaultCurve);
    }

    // Fire Control HK_ADD (OnAdd interceptor) so C++ hooks can customize timing, flow, style, tape, or effects!
    if (ctrlTypeId != 0u) {
        if (const CtrlDef* cd = CtrlReg::get().def(ctrlTypeId); cd && (cd->hooks() & hk_bit(HK_ADD))) {
            SpanMeta* sp = arena->get_span_mut(gIdx);
            SpanStyle* st = (sp && sp->styleIdx != INVALID_U32) ? arena->get_span_style_mut(sp->styleIdx) : nullptr;
            HookCtx ctx{};
            ctx.pos   = posPtr;
            ctx.fx    = fxArena;
            ctx.specs = specs;
            ctx.blk   = st;
            ctx.arg   = sp;
            ctx.t     = parentStart;
            ctx.lt    = static_cast<double>(sp ? sp->startRelMs : 0);
            ctx.slot  = slot;
            ctx.sub   = localIdx;
            CtrlReg::get().call(ctrlTypeId, HK_ADD, ctx);
        }
    }
    assert(fxArena != nullptr && "SpanBuilder contract: fxArena must point to owning Position::fx_arena()");
    arena->refresh_slot_flags(slot, *fxArena);
    return gIdx;
}

u32 SpanBuilder::add_batch(Span<const SpanDesc> batch) noexcept {
    u32 added = 0u;
    for (usize i = 0u; i < batch.size(); ++i) {
        if (add(batch[i]) != INVALID_U32) ++added;
    }
    return added;
}

SpanMeta* SpanBuilder::get_mut(u32 localIdx) noexcept {
    if (!arena) return nullptr;
    const FlowSlot* fs = arena->get_slot(slot);
    if (!fs || localIdx >= fs->spanCount) return nullptr;
    return arena->get_span_mut(fs->spanBegin + localIdx);
}

SpanStyle* SpanBuilder::ensure_style(u32 localIdx) noexcept {
    if (!arena || !parentStyle) return nullptr;
    const FlowSlot* fs = arena->get_slot(slot);
    if (!fs || localIdx >= fs->spanCount) return nullptr;
    return arena->ensure_span_style(fs->spanBegin + localIdx, *parentStyle);
}

bool SpanBuilder::add_track(
    u32 localIdx,
    const Keyframe<SpanMedia>* kfs,
    u32 kfCount,
    u32 defaultCurve,
    Mask<u64[1]> forceAnimMask,
    bool resetChain
) noexcept {
    if (!arena || !parentStyle) return false;
    const FlowSlot* fs = arena->get_slot(slot);
    if (!fs || localIdx >= fs->spanCount) return false;
    const bool ok = arena->add_span_track(
        fs->spanBegin + localIdx, *parentStyle, kfs, kfCount, defaultCurve, forceAnimMask, resetChain);
    if (ok) {
        assert(fxArena != nullptr);
        arena->refresh_slot_flags(slot, *fxArena);
    }
    return ok;
}

bool SpanBuilder::set_keyframes(u32 localIdx, const Keyframe<SpanMedia>* kfs, u32 kfCount, u32 defaultCurve) noexcept {
    return add_track(localIdx, kfs, kfCount, defaultCurve, Mask<u64[1]>{}, true);
}

void SpanBuilder::clear_spans() noexcept {
    if (arena) arena->clear_slot_spans(slot);
}

u32 SpanBuilder::span_count() const noexcept {
    if (!arena) return 0u;
    const FlowSlot* fs = arena->get_slot(slot);
    return fs ? static_cast<u32>(fs->spanCount) : 0u;
}

} // namespace txt
} // namespace stockcut
