// ============================================================================
// CoreEngine - Engine Manager & WASM Composite Orchestrator Implementation
// ============================================================================
#include "manager.h"
#include "parse.h"
#include "hash.h"
#include "nnue.h"
#include "dsp.h"
#include "audio/script.h"
#include "comp.h"
#include "tracker.h"
#include "position.h"
#include "render/renderer.h"
#include "text/fmap.h"
#include "text/preset.h"
#include "timeline/project/compiler.h"
#include "lang/doc.h"
#include "timeline/runtime/runtime.h"
#include <cmath>
#include <cstdio>
#include <limits>

namespace stockcut {
namespace {
constexpr TimePoint REVERSE_SEEK_UNDO_WINDOW_MS = 25;
constexpr u32       STATIC_PREFIX_MIN_STILL     = 2u;
constexpr double    I64_DOUBLE_LIMIT            = 9223372036854775808.0;

// Compile-Time WASM ABI & Shared-Memory Stride Proofs (Law Q10)
static_assert(sizeof(DurationResult) == 16, "DurationResult ABI must remain 16B");
static_assert(sizeof(timeline::runtime::RenderPass) == 40, "RenderPass ABI must remain 40B");
static_assert(sizeof(timeline::runtime::BlurKernel) == 136, "BlurKernel ABI must remain 136B");
static_assert(sizeof(timeline::runtime::FrameItem) == 32, "FrameItem ABI must remain 32B");
static_assert(sizeof(timeline::project::CompileResult) == 32, "CompileResult ABI must remain 32B");
static_assert(sizeof(timeline::project::CompNode) == 20, "CompNode ABI must remain 20B");
static_assert(sizeof(timeline::project::CompileOptions) == 16, "CompileOptions ABI must remain 16B");

inline double normalizeStageDimension(double val, double fallback) noexcept {
    constexpr double maxStageDimension = static_cast<double>(std::numeric_limits<float>::max());
    return (std::isfinite(val) && val > 0.0 && val <= maxStageDimension) ? val : fallback;
}

inline void ensureFontManifestLoaded() {
    if (font::FontMap::instance().familyCount() == 0) {
        font::FontMap::instance().loadManifestFile(DEFAULT_FONT_MANIFEST_PATH);
        font::FontMap::instance().loadAllManifestFonts();
    }
}

bool parseFullNumber(StringSpan value, double& result) {
    value = trim_span(value);
    if (!value.length) {
        result = 0.0;
        return true;
    }
    if (value.length > 2 && value.data[0] == '0') {
        u32 radix = 0;
        if (value.data[1] == 'x' || value.data[1] == 'X') radix = 16;
        else if (value.data[1] == 'b' || value.data[1] == 'B') radix = 2;
        else if (value.data[1] == 'o' || value.data[1] == 'O') radix = 8;
        if (radix) {
            double parsed = 0.0;
            for (u32 i = 2; i < value.length; ++i) {
                const i32 nib = hex_nibble(value.data[i]);
                if (nib < 0 || static_cast<u32>(nib) >= radix) return false;
                parsed = parsed * radix + static_cast<double>(nib);
            }
            result = parsed;
            return true;
        }
    }
    u32 consumed = 0;
    if (!parse_css_number_prefix(value, result, &consumed)) return false;
    return consumed == value.length;
}

bool parseStrictPercent(StringSpan value, double& result) {
    value = trim_span(value);
    if (!span_ends_with(value, "%", 1)) return false;
    StringSpan number = trim_span({value.data, value.length - 1});
    if (!number.length || number.data[0] == '+') return false;
    u32 pos = number.data[0] == '-' ? 1u : 0u;
    bool hasInteger = false;
    while (pos < number.length && number.data[pos] >= '0' && number.data[pos] <= '9') {
        ++pos;
        hasInteger = true;
    }
    bool hasFraction = false;
    if (pos < number.length && number.data[pos] == '.') {
        ++pos;
        const u32 fractionStart = pos;
        while (pos < number.length && number.data[pos] >= '0' && number.data[pos] <= '9')
            ++pos;
        hasFraction = pos > fractionStart;
        if (!hasFraction) return false;
    }
    if (pos != number.length || (!hasInteger && !hasFraction)) return false;
    return parse_css_number_prefix(number, result);
}

double cssDimension(StringSpan value, double reference, double fallback,
                    double stageW, double stageH) {
    const double sw = (stageW != 0.0) ? stageW : DEFAULT_STAGE_WIDTH;
    const double sh = (stageH != 0.0) ? stageH : DEFAULT_STAGE_HEIGHT;
    double out = fallback;
    return stockcut::parse_length(value, reference, sw, sh, 16.0, fallback, out) ? out : fallback;
}

u32 parseTimelineFontCategory(StringSpan family) {
    if (span_contains_icase(family, "condensed", 9) ||
        span_contains_icase(family, "anton", 5) ||
        span_contains_icase(family, "bebas", 5) ||
        span_contains_icase(family, "teko", 4) ||
        span_contains_icase(family, "impact", 6)) return static_cast<u32>(FontCategory::Condensed);
    if (span_contains_icase(family, "serif", 5) ||
        span_contains_icase(family, "playfair", 8) ||
        span_contains_icase(family, "times", 5) ||
        span_contains_icase(family, "merriweather", 12) ||
        span_contains_icase(family, "lora", 4)) return static_cast<u32>(FontCategory::Serif);
    if (span_contains_icase(family, "mono", 4) ||
        span_contains_icase(family, "courier", 7) ||
        span_contains_icase(family, "consolas", 8) ||
        span_contains_icase(family, "code", 4)) return static_cast<u32>(FontCategory::Mono);
    if (span_contains_icase(family, "script", 6) ||
        span_contains_icase(family, "pacifico", 8) ||
        span_contains_icase(family, "cursive", 7) ||
        span_contains_icase(family, "handwriting", 11)) return static_cast<u32>(FontCategory::Script);
    return static_cast<u32>(FontCategory::Sans);
}

u32 parseTimelineFontWeight(StringSpan weight) {
    weight = trim_span(weight);
    if (!weight.length) return 400u;
    if (span_equals_icase_n(weight, "bold", 4)) return 700u;
    if (span_equals_icase_n(weight, "normal", 6)) return 400u;
    if (span_equals_icase_n(weight, "light", 5)) return 300u;
    if (span_equals_icase_n(weight, "black", 5) ||
        span_equals_icase_n(weight, "heavy", 5)) return 900u;
    u32 pos = 0;
    bool negative = false;
    if (weight.data[pos] == '-' || weight.data[pos] == '+')
        negative = weight.data[pos++] == '-';
    u32 parsed = 0;
    bool hasDigit = false;
    while (pos < weight.length && weight.data[pos] >= '0' && weight.data[pos] <= '9') {
        parsed = parsed * 10u + static_cast<u32>(weight.data[pos++] - '0');
        hasDigit = true;
    }
    if (!hasDigit) return 400u;
    return negative ? static_cast<u32>(-static_cast<i32>(parsed)) : parsed;
}

u32 parseTimelineColorValue(StringSpan color, u32 fallback) {
    return parse_cold_json_color(color, "color", fallback);
}

bool equalsAt(StringSpan value, u32 offset, const char* text, u32 length) {
    return offset <= value.length && length <= value.length - offset &&
           __builtin_memcmp(value.data + offset, text, length) == 0;
}

bool findCssFunction(StringSpan value, const char* name, u32 nameLength, u32& openParen) {
    for (u32 i = 0; i + nameLength <= value.length; ++i) {
        if (!equalsAt(value, i, name, nameLength)) continue;
        u32 pos = i + nameLength;
        while (pos < value.length && is_ascii_space(value.data[pos])) ++pos;
        if (pos < value.length && value.data[pos] == '(') {
            openParen = pos;
            return true;
        }
    }
    return false;
}

template <bool Second>
StringSpan functionArgument(StringSpan value, u32 openParen) {
    u32 start = openParen + 1;
    u32 end = start;
    while (end < value.length && value.data[end] != ')' &&
           !(Second && value.data[end] == ',')) ++end;
    if constexpr (!Second) {
        u32 comma = start;
        while (comma < end && value.data[comma] != ',') ++comma;
        end = comma;
    } else {
        if (end >= value.length || value.data[end] != ',') return {};
        start = end + 1;
        end = start;
        while (end < value.length && value.data[end] != ')') ++end;
    }
    return trim_span({value.data + start, end - start});
}

bool percentAnchor(StringSpan value, double& result) {
    return parse_anchor_token(value, result);
}
} // namespace

void parseTranslateProperty(StringSpan value, double& anchorX, double& anchorY) {
    value = trim_span(value);
    u32 firstEnd = 0;
    while (firstEnd < value.length && !is_ascii_space(value.data[firstEnd]) &&
           value.data[firstEnd] != ',') ++firstEnd;
    percentAnchor({value.data, firstEnd}, anchorX);
    u32 secondStart = firstEnd;
    while (secondStart < value.length &&
           (is_ascii_space(value.data[secondStart]) || value.data[secondStart] == ','))
        ++secondStart;
    u32 secondEnd = secondStart;
    while (secondEnd < value.length && !is_ascii_space(value.data[secondEnd]) &&
           value.data[secondEnd] != ',') ++secondEnd;
    if (secondEnd > secondStart)
        percentAnchor({value.data + secondStart, secondEnd - secondStart}, anchorY);
}

void parseTransformAnchors(StringSpan transform, double& anchorX, double& anchorY) {
    u32 openParen = 0;
    if (findCssFunction(transform, "translate", 9, openParen)) {
        const StringSpan x = functionArgument<false>(transform, openParen);
        if (x.length) {
            percentAnchor(x, anchorX);
            const StringSpan y = functionArgument<true>(transform, openParen);
            if (y.length) percentAnchor(y, anchorY);
            return;
        }
    }
    if (findCssFunction(transform, "translateX", 10, openParen))
        percentAnchor(functionArgument<false>(transform, openParen), anchorX);
    if (findCssFunction(transform, "translateY", 10, openParen))
        percentAnchor(functionArgument<false>(transform, openParen), anchorY);
}

EngineManager& engineManager() {
    static EngineManager manager;
    return manager;
}

timeline::runtime::RuntimeLoadStatus& projectRuntimeStatusRef() {
    static timeline::runtime::RuntimeLoadStatus status =
        timeline::runtime::RUNTIME_LOAD_INVALID_COMPILED_RECORD;
    return status;
}

void EngineManager::resetPostLoadCaches() noexcept {
    computation_cache_clear();
    gpuQuadStream_.reset();
    activeDurationResult_ = pendingDurationResult_;
    ++projectGeneration_;
}

u32 EngineManager::beginLoadProject(
    u32 length,
    double stageW,
    double stageH
) {
    JsonColorDiag::instance().clear();
    const double normalizedStageW = normalizeStageDimension(stageW, DEFAULT_STAGE_WIDTH);
    const double normalizedStageH = normalizeStageDimension(stageH, DEFAULT_STAGE_HEIGHT);
    auto& comp = timeline::project::defaultCompiler();
    if (length > lang::projectSourceCapacity()) {
        projectCompileStatus_ = timeline::project::PROJECT_COMPILE_INPUT_CAPACITY_EXCEEDED;
        pendingDurationResult_ = {-1.0, 0, 0};
        comp.abort_ingest(projectCompileStatus_);
        return comp.ingest_progress()[3];
    }
    ensureFontManifestLoaded();
    const u32 gen = comp.begin_ingest(
        lang::projectSourceBuffer(), length,
        timeline_position(), projectRuntime(), *this, default_render(),
        {{normalizedStageW, normalizedStageH}}, &projectRuntimeStatusRef());
    if (comp.ingest_progress()[0] == timeline::project::INGEST_ERROR) {
        projectCompileStatus_ = comp.last_compile_result().status;
        pendingDurationResult_ = {-1.0, 0, 0};
    }
    return gen;
}

u32 EngineManager::stepLoadProject(u32 itemBudget) {
    auto& comp = timeline::project::defaultCompiler();
    const timeline::project::IngestState st = comp.step_ingest(itemBudget);
    if (st == timeline::project::INGEST_DONE) {
        const auto& compiled = comp.last_compile_result();
        projectCompileStatus_ = compiled.status;
        pendingDurationResult_ = compiled.duration;
        NnueBrain::instance().on_project_loaded(timeline_position());
        resetPostLoadCaches();
    } else if (st == timeline::project::INGEST_ERROR) {
        projectCompileStatus_ = comp.last_compile_result().status;
        pendingDurationResult_ = {-1.0, 0, 0};
    }
    return static_cast<u32>(st);
}

void EngineManager::abortLoadProject() noexcept {
    auto& comp = timeline::project::defaultCompiler();
    const u32 curSt = comp.ingest_progress()[0];
    if (curSt >= timeline::project::INGEST_EXPANDING &&
        curSt <= timeline::project::INGEST_FINALIZING) {
        comp.abort_ingest(timeline::project::PROJECT_COMPILE_OK);
    }
}

const u32* EngineManager::loadProgressPtr() noexcept {
    return timeline::project::defaultCompiler().ingest_progress_ptr();
}

DurationResult EngineManager::loadProject(
    u32 length,
    double stageW,
    double stageH
) {
    (void)beginLoadProject(length, stageW, stageH);
    u32 st = stepLoadProject(0xFFFFFFFFu);
    while (st >= timeline::project::INGEST_EXPANDING &&
           st <= timeline::project::INGEST_FINALIZING) {
        st = stepLoadProject(0xFFFFFFFFu);
    }
    return pendingDurationResult_;
}

bool EngineManager::beginTimeline(float stageW, float stageH) {
    if (pendingDurationResult_.durationMs < 0.0 ||
        !std::isfinite(stageW) || !std::isfinite(stageH) ||
        stageW <= 0.0f || stageH <= 0.0f)
        return false;
    default_render().reset_project_state();
    effect_registry::EffectRegistry::instance().clear_missing();
    timeline_position_reset();
    Position<>& position = timeline_position();
    position.music_script().reset();
    position.set_duration(static_cast<TimePoint>(pendingDurationResult_.durationMs));
    position.set_stage_dimensions(stageW, stageH);
    ensureFontManifestLoaded();
    timeline::project::resetMerkle();
    timeline::project::applyTimeline(stageW, stageH);
    NnueBrain::instance().on_project_loaded(position);
    resetPostLoadCaches();
    return true;
}

DurationResult EngineManager::doProjectMove(
    u32 length,
    double stageW,
    double stageH
) {
    JsonColorDiag::instance().clear();
    const double normalizedStageW = normalizeStageDimension(stageW, DEFAULT_STAGE_WIDTH);
    const double normalizedStageH = normalizeStageDimension(stageH, DEFAULT_STAGE_HEIGHT);
    if (length > lang::projectSourceCapacity()) {
        projectCompileStatus_ = timeline::project::PROJECT_COMPILE_INPUT_CAPACITY_EXCEEDED;
        pendingDurationResult_ = {-1.0, 0, 0};
        return pendingDurationResult_;
    }
    ensureFontManifestLoaded();
    {
        auto& comp = timeline::project::defaultCompiler();
        const u32 curSt = comp.ingest_progress()[0];
        if (curSt >= timeline::project::INGEST_EXPANDING &&
            curSt <= timeline::project::INGEST_FINALIZING) {
            comp.abort_ingest(timeline::project::PROJECT_COMPILE_OK);
        }
    }
    Position<>& position = timeline_position();
    const TimePoint savedTimeMs = position.time();
    timeline::project::CompileResult compiled =
        timeline::project::compileProject(
            lang::projectSourceBuffer(), length,
            {{normalizedStageW, normalizedStageH}});
    projectCompileStatus_ = compiled.status;
    if (compiled.status != timeline::project::PROJECT_COMPILE_OK) {
        pendingDurationResult_ = {-1.0, 0, 0};
        return pendingDurationResult_;
    }
    timeline::project::configureCompiledAudioTracks(compiled.duration.durationMs);
    pendingDurationResult_ = compiled.duration;
    position.set_duration(static_cast<TimePoint>(pendingDurationResult_.durationMs));
    position.set_stage_dimensions(
        static_cast<float>(normalizedStageW),
        static_cast<float>(normalizedStageH));
    effect_registry::EffectRegistry::instance().clear_missing();
    const auto patch = timeline::project::patchTimeline(
        normalizedStageW, normalizedStageH);
    NnueBrain::instance().on_delta_move(position);
    (patch.textShapeDirtyBB | patch.removedSlotsBB).for_each_active([](u32 s) {
        default_render().invalidate_slot_text_cache(s);
    });
    gpuQuadStream_.reset();
    activeDurationResult_ = pendingDurationResult_;
    ++projectGeneration_;
    if (savedTimeMs > 0) {
        timeline_position_advance(savedTimeMs);
    }
    return pendingDurationResult_;
}

DurationResult EngineManager::commitIdeTabs(
    double stageW,
    double stageH,
    bool forceFull
) {
    JsonColorDiag::instance().clear();
    const double normalizedStageW = normalizeStageDimension(stageW, DEFAULT_STAGE_WIDTH);
    const double normalizedStageH = normalizeStageDimension(stageH, DEFAULT_STAGE_HEIGHT);
    ensureFontManifestLoaded();
    Position<>& position = timeline_position();
    const TimePoint savedTimeMs = position.time();
    auto& comp = timeline::project::defaultCompiler();
    const timeline::project::CompileResult compiled =
        comp.compile_ide_tabs(forceFull, {{normalizedStageW, normalizedStageH}});
    projectCompileStatus_ = compiled.status;
    if (compiled.status != timeline::project::PROJECT_COMPILE_OK) {
        pendingDurationResult_ = {-1.0, 0, 0};
        return pendingDurationResult_;
    }
    timeline::project::configureCompiledAudioTracks(compiled.duration.durationMs);
    pendingDurationResult_ = compiled.duration;
    position.set_duration(static_cast<TimePoint>(pendingDurationResult_.durationMs));
    position.set_stage_dimensions(
        static_cast<float>(normalizedStageW),
        static_cast<float>(normalizedStageH));
    effect_registry::EffectRegistry::instance().clear_missing();
    const auto patch = timeline::project::patchTimeline(normalizedStageW, normalizedStageH);
    NnueBrain::instance().on_delta_move(position);
    (patch.textShapeDirtyBB | patch.removedSlotsBB).for_each_active([](u32 s) {
        default_render().invalidate_slot_text_cache(s);
    });
    gpuQuadStream_.reset();
    activeDurationResult_ = pendingDurationResult_;
    ++projectGeneration_;
    if (savedTimeMs > 0) {
        timeline_position_advance(savedTimeMs);
    }
    return pendingDurationResult_;
}

u64 EngineManager::advanceTimeline(i64 nowMs) {
    Position<>& position = timeline_position();
    const TimePoint target = static_cast<TimePoint>(nowMs);
    const TimePoint current = position.time();
    if (target < current && current - target <= REVERSE_SEEK_UNDO_WINDOW_MS && position.undo_step()) {
        const TimePoint restored = position.time();
        const TimePoint difference = restored < target ? target - restored : restored - target;
        if (difference > 1) {
            timeline_position_advance(target);
        }
    } else {
        timeline_position_advance(target);
    }
    return position.active_items().word(0);
}

template <bool SceneValid>
CompositeFrameMode EngineManager::selectCompositeFrameMode(
    double dirtyArea, double fullArea, u32 dirtyCount
) const {
    if constexpr (!SceneValid) {
        return CompositeFrameMode::FullRedraw;
    } else {
        if (dirtyArea > fullArea * DIRTY_AREA_FULL_RATIO)
            return CompositeFrameMode::FullRedraw;
        if (dirtyCount == 0u)
            return CompositeFrameMode::ReuseScene;
        return CompositeFrameMode::DirtyRedraw;
    }
}
template CompositeFrameMode EngineManager::selectCompositeFrameMode<false>(double, double, u32) const;
template CompositeFrameMode EngineManager::selectCompositeFrameMode<true>(double, double, u32) const;

u32 EngineManager::selectStaticCompositePrefix(u32 commandCount) const {
    const u32 available = gpuQuadStream_.count();
    const u32 limit = commandCount < available ? commandCount : available;
    u32 i = 0;
    for (const QuadMeta* m = gpuQuadStream_.meta_data(); m->opCode != static_cast<u8>(CMD_SENTINEL_END) && i < limit; ++m, ++i) {
        const u32 stillN = slotTracker_.get_state(m->slot, 0u).stillN;
        if (stillN < STATIC_PREFIX_MIN_STILL) return i;
    }
    return i;
}

u32 EngineManager::compositeRenderCulledCount() const {
    return gpuQuadStream_.culled_count();
}

FxOrder* EngineManager::compositeEffectOrderInputBuffer() {
    return compositeEffectOrderInput_.data();
}

u32* EngineManager::compositeEffectOrderOutputBuffer() {
    return compositeEffectOrderOutput_.data();
}

u32 EngineManager::orderCompositeEffects(u32 count) {
    compositeEffectOrderCount_ =
        count < COMPOSITE_EFFECT_CAPACITY ? count : COMPOSITE_EFFECT_CAPACITY;
    for (u32 i = 0; i < compositeEffectOrderCount_; ++i)
        compositeEffectOrderOutput_[i] = i;
    for (u32 i = 1; i < compositeEffectOrderCount_; ++i) {
        const u32 candidate = compositeEffectOrderOutput_[i];
        const FxOrder& candidateEntry = compositeEffectOrderInput_[candidate];
        u32 insertAt = i;
        while (insertAt > 0) {
            const u32 previous = compositeEffectOrderOutput_[insertAt - 1];
            const FxOrder& previousEntry = compositeEffectOrderInput_[previous];
            const bool candidateBefore =
                (candidateEntry.isTransition < previousEntry.isTransition) ||
                (candidateEntry.isTransition == previousEntry.isTransition &&
                 (candidateEntry.isTransition
                      ? candidateEntry.sequence < previousEntry.sequence
                      : (candidateEntry.zIndex < previousEntry.zIndex ||
                         (candidateEntry.zIndex == previousEntry.zIndex &&
                          candidateEntry.sequence < previousEntry.sequence))));
            if (!candidateBefore) break;
            compositeEffectOrderOutput_[insertAt] = previous;
            --insertAt;
        }
        compositeEffectOrderOutput_[insertAt] = candidate;
    }
    for (u32 i = 0; i < compositeEffectOrderCount_; ++i) {
        const u32 entryIndex = compositeEffectOrderOutput_[i];
        compositeEffectOrderOutput_[i] = compositeEffectOrderInput_[entryIndex].sourceIndex;
    }
    return compositeEffectOrderCount_;
}

u32 EngineManager::computeCompositeStaticKey(
    u32 commandCount, double red, double green, double blue, double alpha
) const {
    const u32 hash = gpuQuadStream_.compute_static_key(
        commandCount,
        static_cast<float>(red),
        static_cast<float>(green),
        static_cast<float>(blue),
        static_cast<float>(alpha));
    return hash == 0u ? 1u : hash;
}

char* EngineManager::compositeCssColorBuffer() {
    return compositeCssColorBuffer_.data();
}

double* EngineManager::compositeCssColorResultBuffer() {
    return compositeCssColorResult_.data();
}

double* EngineManager::parseCompositeCssColor(u32 length, double opacity) {
    if (length > COMPOSITE_CSS_COLOR_CAPACITY || length == 0u) {
        compositeCssColorResult_.clear();
        return compositeCssColorResult_.data();
    }
    const StringSpan raw{compositeCssColorBuffer_.data(), length};
    const ColorParseResult parsed = parse_css_color(raw);
    double red = 0.0, green = 0.0, blue = 0.0, alpha = 1.0;
    if (parsed.ok) {
        red   = static_cast<double>(parsed.rgba & 0xFFu) / 255.0;
        green = static_cast<double>((parsed.rgba >> 8) & 0xFFu) / 255.0;
        blue  = static_cast<double>((parsed.rgba >> 16) & 0xFFu) / 255.0;
        alpha = parsed.alpha;
    } else {
        JsonColorDiag::instance().report_invalid("composite.color", raw);
    }
    compositeCssColorResult_[0] = red;
    compositeCssColorResult_[1] = green;
    compositeCssColorResult_[2] = blue;
    compositeCssColorResult_[3] = alpha * opacity;
    return compositeCssColorResult_.data();
}

char* EngineManager::timelineSetupInputBuffer() {
    return timelineSetupInputBuffer_.data();
}

double* EngineManager::computeTimelineGeometrySpans(
    u32 flags, double stageW, double stageH,
    double intrinsicW, double intrinsicH,
    StringSpan widthValue, StringSpan heightValue,
    StringSpan leftValue, StringSpan topValue,
    StringSpan transformValue, StringSpan translateValue
) {
    const bool hasWidth  = (flags & TIMELINE_GEOMETRY_HAS_WIDTH) != 0;
    const bool hasHeight = (flags & TIMELINE_GEOMETRY_HAS_HEIGHT) != 0;
    const bool hasLeft   = (flags & TIMELINE_GEOMETRY_HAS_LEFT) != 0;
    const bool hasTop    = (flags & TIMELINE_GEOMETRY_HAS_TOP) != 0;

    double width = intrinsicW;
    double height = intrinsicH;
    if (hasWidth && widthValue.length > 0) {
        width = cssDimension(widthValue, stageW, intrinsicW, stageW, stageH);
    }
    if (hasHeight && heightValue.length > 0) {
        height = cssDimension(heightValue, stageH, intrinsicH, stageW, stageH);
    }

    // Chính sách toàn hệ thống: Mọi item mặc định left = 50%, top = 50%
    double x = (hasLeft && leftValue.length > 0)
        ? cssDimension(leftValue, stageW, 0.5 * stageW, stageW, stageH)
        : (0.5 * stageW);
    double y = (hasTop && topValue.length > 0)
        ? cssDimension(topValue, stageH, 0.5 * stageH, stageW, stageH)
        : (0.5 * stageH);

    // Mọi item mặc định anchor = (0.5, 0.5), tương đương translate(-50%, -50%)
    double anchorX = 0.5;
    double anchorY = 0.5;
    double txPx = 0.0;
    double tyPx = 0.0;
    if (translateValue.length > 0) {
        parse_css_translate_property(translateValue, anchorX, anchorY, &txPx, &tyPx, stageW, stageH);
    }
    if (transformValue.length > 0) {
        parse_css_transform_translate(transformValue, anchorX, anchorY, &txPx, &tyPx, stageW, stageH);
    }

    x = x - anchorX * width + txPx;
    y = y - anchorY * height + tyPx;

    timelineGeometryResult_[0] = x;
    timelineGeometryResult_[1] = y;
    timelineGeometryResult_[2] = width;
    timelineGeometryResult_[3] = height;
    timelineGeometryResult_[4] = anchorX;
    timelineGeometryResult_[5] = anchorY;
    return timelineGeometryResult_.data();
}

double* EngineManager::computeTimelineGeometry(
    u32 flags, double stageW, double stageH,
    double intrinsicW, double intrinsicH,
    u32 widthLength, u32 heightLength, u32 leftLength, u32 topLength,
    u32 transformLength, u32 translateLength
) {
    const u32 totalLength = widthLength + heightLength + leftLength + topLength +
                            transformLength + translateLength;
    if (totalLength > TIMELINE_SETUP_INPUT_CAPACITY) return nullptr;
    const char* cursor = timelineSetupInputBuffer_.data();
    const StringSpan widthValue{cursor, widthLength};         cursor += widthLength;
    const StringSpan heightValue{cursor, heightLength};       cursor += heightLength;
    const StringSpan leftValue{cursor, leftLength};           cursor += leftLength;
    const StringSpan topValue{cursor, topLength};             cursor += topLength;
    const StringSpan transformValue{cursor, transformLength}; cursor += transformLength;
    const StringSpan translateValue{cursor, translateLength};
    return computeTimelineGeometrySpans(
        flags, stageW, stageH, intrinsicW, intrinsicH,
        widthValue, heightValue, leftValue, topValue, transformValue, translateValue);
}

double* EngineManager::computeTimelineKeyframeGeometry(
    u32 flags, double stageW, double stageH, double anchorX, double anchorY,
    double baseX, double baseY, double baseW, double baseH,
    u32 widthLength, u32 heightLength, u32 leftLength, u32 topLength
) {
    const u32 totalLength = widthLength + heightLength + leftLength + topLength;
    if (totalLength > TIMELINE_SETUP_INPUT_CAPACITY) return nullptr;
    const char* cursor = timelineSetupInputBuffer_.data();
    const StringSpan widthValue{cursor, widthLength};   cursor += widthLength;
    const StringSpan heightValue{cursor, heightLength}; cursor += heightLength;
    const StringSpan leftValue{cursor, leftLength};     cursor += leftLength;
    const StringSpan topValue{cursor, topLength};

    const bool hasWidth  = (flags & TIMELINE_GEOMETRY_HAS_WIDTH) != 0;
    const bool hasHeight = (flags & TIMELINE_GEOMETRY_HAS_HEIGHT) != 0;
    const bool hasLeft   = (flags & TIMELINE_GEOMETRY_HAS_LEFT) != 0;
    const bool hasTop    = (flags & TIMELINE_GEOMETRY_HAS_TOP) != 0;
    double x = baseX;
    double y = baseY;
    double width = baseW;
    double height = baseH;
    if (hasLeft) {
        x = cssDimension(leftValue, stageW, baseX, stageW, stageH);
        if (anchorX != 0.0) x -= anchorX * width;
    }
    if (hasTop) {
        y = cssDimension(topValue, stageH, baseY, stageW, stageH);
        if (anchorY != 0.0) y -= anchorY * height;
    }
    if (hasWidth)  width  = cssDimension(widthValue, stageW, baseW, stageW, stageH);
    if (hasHeight) height = cssDimension(heightValue, stageH, baseH, stageW, stageH);
    timelineGeometryResult_[0] = x;
    timelineGeometryResult_[1] = y;
    timelineGeometryResult_[2] = width;
    timelineGeometryResult_[3] = height;
    timelineGeometryResult_[4] = anchorX;
    timelineGeometryResult_[5] = anchorY;
    return timelineGeometryResult_.data();
}

u32* EngineManager::normalizeTimelineTextStyle(
    u32 fontLength, u32 weightLength, u32 alignLength,
    u32 transformLength, u32 easingLength
) {
    const u32 totalLength = fontLength + weightLength + alignLength +
                            transformLength + easingLength;
    if (totalLength > TIMELINE_SETUP_INPUT_CAPACITY) return nullptr;
    const char* cursor = timelineSetupInputBuffer_.data();
    const StringSpan font{cursor, fontLength};             cursor += fontLength;
    const StringSpan weight{cursor, weightLength};         cursor += weightLength;
    const StringSpan align{cursor, alignLength};           cursor += alignLength;
    const StringSpan transform{cursor, transformLength};   cursor += transformLength;
    const StringSpan easing{cursor, easingLength};

    u32 alignCode = static_cast<u32>(TextAlignMode::Left);
    if (span_equals_icase_n(align, "center", 6)) alignCode = static_cast<u32>(TextAlignMode::Center);
    else if (span_equals_icase_n(align, "right", 5) ||
             span_equals_icase_n(align, "end", 3)) alignCode = static_cast<u32>(TextAlignMode::Right);
    else if (span_equals_icase_n(align, "justify", 7)) alignCode = static_cast<u32>(TextAlignMode::Justify);

    u32 transformCode = static_cast<u32>(TextTransformMode::None);
    if (span_equals_icase_n(transform, "uppercase", 9)) transformCode = static_cast<u32>(TextTransformMode::Uppercase);
    else if (span_equals_icase_n(transform, "lowercase", 9)) transformCode = static_cast<u32>(TextTransformMode::Lowercase);

    u32 easingCode = static_cast<u32>(EasingCurve::Linear);
    if (span_equals_n(easing, "ease-in", 7)) easingCode = static_cast<u32>(EasingCurve::EaseIn);
    else if (span_equals_n(easing, "ease-out", 8)) easingCode = static_cast<u32>(EasingCurve::EaseOut);
    else if (span_equals_n(easing, "ease-in-out", 11)) easingCode = static_cast<u32>(EasingCurve::EaseInOut);

    timelineTextStyleResult_[0] = parseTimelineFontWeight(weight);
    timelineTextStyleResult_[1] = alignCode;
    timelineTextStyleResult_[2] = parseTimelineFontCategory(font);
    timelineTextStyleResult_[3] = transformCode;
    timelineTextStyleResult_[4] = easingCode;
    return timelineTextStyleResult_.data();
}

u32 EngineManager::parseTimelineColor(u32 length, u32 fallback) const {
    if (length > TIMELINE_SETUP_INPUT_CAPACITY) return fallback;
    return parseTimelineColorValue({timelineSetupInputBuffer_.data(), length}, fallback);
}

double* EngineManager::timelineTimeResultBuffer() {
    return timelineTimeResult_.data();
}

template <TimelineTimeMode Mode>
double* EngineManager::resolveTimelineTime(
    u32 valueLength, double numericValue, double reference
) {
    timelineTimeResult_[0] = 0.0;
    timelineTimeResult_[1] = 0.0;
    if (valueLength > TIMELINE_SETUP_INPUT_CAPACITY) return nullptr;
    const StringSpan value{timelineSetupInputBuffer_.data(), valueLength};
    double resolved = 0.0;
    if constexpr (Mode == TimelineTimeMode::BoundedDuration) {
        const StringSpan trimmed = trim_span(value);
        if (span_ends_with(trimmed, "%", 1)) {
            double percentage = 0.0;
            const StringSpan number{trimmed.data, trimmed.length - 1};
            resolved = parse_css_number_prefix(number, percentage)
                ? (percentage * reference / 100.0)
                : 0.0;
        } else {
            resolved = valueLength ? 0.0 : numericValue;
            if (valueLength && !parseFullNumber(value, resolved)) resolved = 0.0;
        }
        if (!__builtin_isfinite(resolved) || resolved < 0.0) resolved = 0.0;
        if (resolved > reference) resolved = reference;
        timelineTimeResult_[0] = resolved;
        timelineTimeResult_[1] = reference > 0.0 ? resolved / reference * 100.0 : 0.0;
        return timelineTimeResult_.data();
    } else {
        double percentage = 0.0;
        if (parseStrictPercent(value, percentage)) {
            const double basis = reference > 0.0 ? reference : DEFAULT_DURATION_1H_MS;
            resolved = percentage * basis / 100.0;
            timelineTimeResult_[0] = resolved;
            timelineTimeResult_[1] = 1.0;
            return timelineTimeResult_.data();
        }
        if (valueLength) {
            if (!parseFullNumber(value, resolved)) return timelineTimeResult_.data();
        } else {
            resolved = numericValue;
        }
        if (__builtin_isfinite(resolved)) {
            timelineTimeResult_[0] = resolved;
            timelineTimeResult_[1] = 1.0;
        }
        return timelineTimeResult_.data();
    }
}
template double* EngineManager::resolveTimelineTime<TimelineTimeMode::StartOrOffset>(u32, double, double);
template double* EngineManager::resolveTimelineTime<TimelineTimeMode::BoundedDuration>(u32, double, double);

double* EngineManager::timelineGeometryResultBuffer() {
    return timelineGeometryResult_.data();
}

u32* EngineManager::timelineTextStyleResultBuffer() {
    return timelineTextStyleResult_.data();
}

u32 EngineManager::timelineSetupInputCapacity() const {
    return TIMELINE_SETUP_INPUT_CAPACITY;
}

DurationResult& EngineManager::projectDurationResult() {
    return pendingDurationResult_;
}

u32 EngineManager::projectCompileStatus() const {
    return projectCompileStatus_;
}

u32 EngineManager::projectGeneration() const {
    return projectGeneration_;
}

timeline::runtime::Timeline<>& projectRuntime() {
    static struct DefaultRuntime {
        timeline::runtime::Timeline<> rt{};
        DefaultRuntime() noexcept {
            rt.bind_scene(timeline_position());
        }
    } instance{};
    return instance.rt;
}
} // namespace stockcut

namespace {
using stockcut::projectRuntime;
using stockcut::projectRuntimeStatusRef;
stockcut::EngineManager& manager() {
    return stockcut::engineManager();
}
stockcut::timeline::runtime::Frame<>& projectRuntimeFrame() {
    static stockcut::timeline::runtime::Frame<> frame{};
    return frame;
}
} // namespace

namespace stockcut {
timeline::runtime::Frame<>& runtime_frame() {
    return projectRuntimeFrame();
}
} // namespace stockcut stockcut

WASM_EXPORT(wasm_manager_load_project) void
wasm_manager_load_project(
    stockcut::u32 length,
    double stageW,
    double stageH
) {
    const stockcut::DurationResult loaded =
        manager().loadProject(length, stageW, stageH);
    if (loaded.durationMs < 0.0) {
        projectRuntimeStatusRef() =
            stockcut::timeline::runtime::RUNTIME_LOAD_COMPILE_FAILED;
    }
}

WASM_EXPORT(wasm_manager_begin_load_project) stockcut::u32
wasm_manager_begin_load_project(
    stockcut::u32 length,
    double stageW,
    double stageH
) {
    return manager().beginLoadProject(length, stageW, stageH);
}

WASM_EXPORT(wasm_manager_step_load_project) stockcut::u32
wasm_manager_step_load_project(stockcut::u32 itemBudget) {
    return manager().stepLoadProject(itemBudget);
}

WASM_EXPORT(wasm_manager_abort_load_project) void
wasm_manager_abort_load_project() {
    manager().abortLoadProject();
}

WASM_EXPORT(wasm_manager_get_load_progress_ptr) const stockcut::u32*
wasm_manager_get_load_progress_ptr() {
    return manager().loadProgressPtr();
}

WASM_EXPORT(wasm_manager_get_project_compile_status) stockcut::u32
wasm_manager_get_project_compile_status() {
    return manager().projectCompileStatus();
}

WASM_EXPORT(wasm_timeline_runtime_get_load_status) stockcut::u32
wasm_timeline_runtime_get_load_status() {
    return static_cast<stockcut::u32>(projectRuntimeStatusRef());
}

WASM_EXPORT(wasm_timeline_runtime_render_at) stockcut::u32
wasm_timeline_runtime_render_at(
    double timeMs, stockcut::u32 width, stockcut::u32 height
) {
    if (projectRuntimeStatusRef() != stockcut::timeline::runtime::RUNTIME_LOAD_OK)
        return 0u;
    return projectRuntime().renderAt(
        timeMs, width, height, projectRuntimeFrame()) ? 1u : 0u;
}

WASM_EXPORT(wasm_timeline_runtime_set_bass_envelope) stockcut::u32
wasm_timeline_runtime_set_bass_envelope(
    stockcut::u32 slot, double hop, stockcut::u32 totalCount,
    stockcut::u32 offset, stockcut::u32 count,
    const float* interleaved
) {
    return projectRuntime().setBassEnvelopeChunk(
        slot, hop, totalCount, offset, count, interleaved) ? 1u : 0u;
}

WASM_EXPORT(wasm_timeline_runtime_get_pass_count) stockcut::u32
wasm_timeline_runtime_get_pass_count() {
    return projectRuntimeFrame().passCount;
}

WASM_EXPORT(wasm_timeline_runtime_get_target_count) stockcut::u32
wasm_timeline_runtime_get_target_count() {
    return stockcut::timeline::runtime::RUNTIME_RENDER_TARGET_COUNT;
}

WASM_EXPORT(wasm_timeline_runtime_get_passes)
stockcut::timeline::runtime::RenderPass*
wasm_timeline_runtime_get_passes() {
    return projectRuntimeFrame().passes.data();
}

WASM_EXPORT(wasm_timeline_runtime_get_kernels)
stockcut::timeline::runtime::BlurKernel*
wasm_timeline_runtime_get_kernels() {
    return projectRuntimeFrame().kernels.data();
}

WASM_EXPORT(wasm_timeline_runtime_get_item_count)
stockcut::u32 wasm_timeline_runtime_get_item_count() {
    return projectRuntimeFrame().itemCount;
}

WASM_EXPORT(wasm_timeline_runtime_get_items)
stockcut::timeline::runtime::FrameItem*
wasm_timeline_runtime_get_items() {
    return projectRuntimeFrame().items.data();
}

WASM_EXPORT(wasm_timeline_runtime_get_stage_fx_count)
stockcut::u32 wasm_timeline_runtime_get_stage_fx_count() {
    return projectRuntimeFrame().stageFxCount;
}

WASM_EXPORT(wasm_timeline_runtime_get_stage_fx_slot)
stockcut::u32 wasm_timeline_runtime_get_stage_fx_slot(stockcut::u32 idx) {
    const auto& frame = projectRuntimeFrame();
    return (idx < frame.stageFxCount) ? static_cast<stockcut::u32>(frame.stageFxCalls[idx].slot) : 0xFFFFu;
}

WASM_EXPORT(wasm_timeline_runtime_is_supported_render_plan) stockcut::u32
wasm_timeline_runtime_is_supported_render_plan() {
    const auto& frame = projectRuntimeFrame();
    // [FAST-PATH O(1)]: Nếu không có Effect và không có Bass-Reactive item, 100% plan hợp lệ
    if (!frame.hasBassReactiveItem && frame.activeEffectCount == 0) {
        return 1u;
    }
    const auto& rt = projectRuntime();
    const bool hasScript = (stockcut::timeline_position().music_script().totalSamples > 0u);
    // Duyệt qua frame.items để kiểm tra effect hợp lệ nếu activeEffectCount > 0
    if (frame.activeEffectCount > 0) {
        for (stockcut::u32 index = 0; index < frame.itemCount; ++index) {
            const stockcut::u32 itemSlot = frame.items[index].slot;
            const auto* meta = rt.item(itemSlot);
            if (!meta || meta->effect == stockcut::EffectKind::None) continue;
            if (!stockcut::is_valid_effect_kind(meta->effect))
                return 0u;
        }
    }
    if (frame.hasBassReactiveItem && !hasScript) {
        for (stockcut::u32 index = 0; index < frame.itemCount; ++index) {
            const stockcut::u32 itemSlot = frame.items[index].slot;
            const auto* meta = rt.item(itemSlot);
            if (meta && meta->effectBassSource() && rt.bass_sample_count(itemSlot) == 0)
                return 0u;
        }
    }
    return 1u;
}

WASM_EXPORT(wasm_manager_begin_timeline) stockcut::u32
wasm_manager_begin_timeline(float stageW, float stageH) {
    return manager().beginTimeline(stageW, stageH) ? 1u : 0u;
}

WASM_EXPORT(wasm_manager_advance_timeline) stockcut::u64
wasm_manager_advance_timeline(stockcut::i64 nowMs) {
    return manager().advanceTimeline(nowMs);
}

WASM_EXPORT(wasm_manager_select_composite_frame_mode) stockcut::u32
wasm_manager_select_composite_frame_mode(
    stockcut::u32 sceneValid, double dirtyArea, double fullArea,
    stockcut::u32 dirtyCount
) {
    return static_cast<stockcut::u32>(
        sceneValid != 0u
            ? manager().selectCompositeFrameMode<true>(dirtyArea, fullArea, dirtyCount)
            : manager().selectCompositeFrameMode<false>(dirtyArea, fullArea, dirtyCount));
}

WASM_EXPORT(wasm_manager_select_static_composite_prefix) stockcut::u32
wasm_manager_select_static_composite_prefix(stockcut::u32 commandCount) {
    return manager().selectStaticCompositePrefix(commandCount);
}

WASM_EXPORT(wasm_manager_get_composite_render_culled_count) stockcut::u32
wasm_manager_get_composite_render_culled_count() {
    return manager().compositeRenderCulledCount();
}

WASM_EXPORT(wasm_manager_get_composite_effect_order_input_buffer)
stockcut::FxOrder*
wasm_manager_get_composite_effect_order_input_buffer() {
    return manager().compositeEffectOrderInputBuffer();
}

WASM_EXPORT(wasm_manager_get_composite_effect_order_output_buffer)
stockcut::u32* wasm_manager_get_composite_effect_order_output_buffer() {
    return manager().compositeEffectOrderOutputBuffer();
}

WASM_EXPORT(wasm_manager_order_composite_effects) stockcut::u32
wasm_manager_order_composite_effects(stockcut::u32 count) {
    return manager().orderCompositeEffects(count);
}

WASM_EXPORT(wasm_manager_compute_composite_static_key) stockcut::u32
wasm_manager_compute_composite_static_key(
    stockcut::u32 commandCount,
    double red, double green, double blue, double alpha
) {
    return manager().computeCompositeStaticKey(commandCount, red, green, blue, alpha);
}

WASM_EXPORT(wasm_manager_get_composite_css_color_buffer) char*
wasm_manager_get_composite_css_color_buffer() {
    return manager().compositeCssColorBuffer();
}

WASM_EXPORT(wasm_manager_get_composite_css_color_result_buffer) double*
wasm_manager_get_composite_css_color_result_buffer() {
    return manager().compositeCssColorResultBuffer();
}

WASM_EXPORT(wasm_manager_parse_composite_css_color) double*
wasm_manager_parse_composite_css_color(stockcut::u32 length, double opacity) {
    return manager().parseCompositeCssColor(length, opacity);
}

WASM_EXPORT(wasm_manager_get_timeline_setup_input_buffer) char*
wasm_manager_get_timeline_setup_input_buffer() {
    return manager().timelineSetupInputBuffer();
}

WASM_EXPORT(wasm_manager_get_timeline_geometry_result_buffer) double*
wasm_manager_get_timeline_geometry_result_buffer() {
    return manager().timelineGeometryResultBuffer();
}

WASM_EXPORT(wasm_manager_get_timeline_setup_input_capacity) stockcut::u32
wasm_manager_get_timeline_setup_input_capacity() {
    return manager().timelineSetupInputCapacity();
}

WASM_EXPORT(wasm_manager_get_timeline_text_style_result_buffer) stockcut::u32*
wasm_manager_get_timeline_text_style_result_buffer() {
    return manager().timelineTextStyleResultBuffer();
}

WASM_EXPORT(wasm_manager_compute_timeline_geometry) double*
wasm_manager_compute_timeline_geometry(
    stockcut::u32 flags, double stageW, double stageH,
    double intrinsicW, double intrinsicH,
    stockcut::u32 widthLength, stockcut::u32 heightLength,
    stockcut::u32 leftLength, stockcut::u32 topLength,
    stockcut::u32 transformLength, stockcut::u32 translateLength
) {
    return manager().computeTimelineGeometry(
        flags, stageW, stageH, intrinsicW, intrinsicH,
        widthLength, heightLength, leftLength, topLength,
        transformLength, translateLength);
}

WASM_EXPORT(wasm_manager_compute_timeline_keyframe_geometry) double*
wasm_manager_compute_timeline_keyframe_geometry(
    stockcut::u32 flags, double stageW, double stageH,
    double anchorX, double anchorY, double baseX, double baseY,
    double baseW, double baseH, stockcut::u32 widthLength,
    stockcut::u32 heightLength, stockcut::u32 leftLength,
    stockcut::u32 topLength
) {
    return manager().computeTimelineKeyframeGeometry(
        flags, stageW, stageH, anchorX, anchorY, baseX, baseY, baseW, baseH,
        widthLength, heightLength, leftLength, topLength);
}

WASM_EXPORT(wasm_manager_normalize_timeline_text_style) stockcut::u32*
wasm_manager_normalize_timeline_text_style(
    stockcut::u32 fontLength, stockcut::u32 weightLength,
    stockcut::u32 alignLength, stockcut::u32 transformLength,
    stockcut::u32 easingLength
) {
    return manager().normalizeTimelineTextStyle(
        fontLength, weightLength, alignLength,
        transformLength, easingLength);
}

WASM_EXPORT(wasm_manager_parse_timeline_color) stockcut::u32
wasm_manager_parse_timeline_color(stockcut::u32 length, stockcut::u32 fallback) {
    return manager().parseTimelineColor(length, fallback);
}

WASM_EXPORT(wasm_manager_get_timeline_time_result_buffer) double*
wasm_manager_get_timeline_time_result_buffer() {
    return manager().timelineTimeResultBuffer();
}

WASM_EXPORT(wasm_manager_resolve_timeline_time) double*
wasm_manager_resolve_timeline_time(
    stockcut::u32 valueLength, double numericValue,
    double reference, stockcut::u32 mode
) {
    return (mode & 1u) != 0u
        ? manager().resolveTimelineTime<stockcut::TimelineTimeMode::BoundedDuration>(
              valueLength, numericValue, reference)
        : manager().resolveTimelineTime<stockcut::TimelineTimeMode::StartOrOffset>(
              valueLength, numericValue, reference);
}

WASM_EXPORT(wasm_manager_classify_timeline_item_tier) stockcut::u32
wasm_manager_classify_timeline_item_tier(
    stockcut::u32 mediaType, stockcut::u32 flags,
    stockcut::u32 keyframeCount, stockcut::u32 hasDynamicContent
) {
    using stockcut::MediaType;
    if (mediaType == static_cast<stockcut::u32>(MediaType::Audio) ||
        mediaType >= stockcut::MEDIA_TYPE_NB)
        return 0u;
    if (mediaType == static_cast<stockcut::u32>(MediaType::Video) ||
        (flags & (stockcut::TIER_FLAG_SPIN | stockcut::TIER_FLAG_SILK | stockcut::TIER_FLAG_INFINITE_ANIM)) != 0u)
        return 3u;
    if ((flags & (stockcut::TIER_FLAG_BASS_BG | stockcut::TIER_FLAG_ANIMATION)) != 0u ||
        keyframeCount != 0u || hasDynamicContent != 0u)
        return 2u;
    return 1u;
}

WASM_EXPORT(wasm_manager_get_project_duration_result_ptr)
stockcut::timeline::project::DurationResult*
wasm_manager_get_project_duration_result_ptr() {
    return &manager().projectDurationResult();
}

WASM_EXPORT(wasm_manager_get_compiled_item_count) stockcut::u32
wasm_manager_get_compiled_item_count() {
    return stockcut::timeline::project::compiledItemCount();
}

namespace {
[[nodiscard]] stockcut::u32 compiled_slot_node(const stockcut::lang::DocArena& doc, stockcut::u32 slot) noexcept {
    const stockcut::u32 root = doc.root();
    if (root == stockcut::INVALID_U32 || !doc.isArray(root)) return stockcut::INVALID_U32;
    stockcut::u32 cur = doc.first_elem(root);
    stockcut::u32 valId = stockcut::INVALID_U32;
    stockcut::u32 idx = 0u;
    while (doc.nextArrayValue(cur, valId)) {
        if (idx == slot) return valId;
        ++idx;
    }
    return stockcut::INVALID_U32;
}
[[nodiscard]] stockcut::StringSpan compiled_slot_field_span(stockcut::u32 slot, stockcut::u32 fieldKind) noexcept {
    const stockcut::lang::DocArena& doc = stockcut::timeline::project::compiledDoc();
    const stockcut::u32 node = compiled_slot_node(doc, slot);
    if (node == stockcut::INVALID_U32 || !doc.isObject(node)) return {};
    static constexpr const char* kKeys[12] = {
        "type", "id", "src", "effect", "font-family", "d",
        "fill", "stroke", "stroke-width", "viewBox", "fill-rule", "stroke-linecap"
    };
    if (fieldKind >= 12u) return {};
    stockcut::u32 vId = stockcut::INVALID_U32;
    if (!doc.field_cstr(node, kKeys[fieldKind], vId)) {
        if (fieldKind == 5u) (void)doc.field_cstr(node, "path", vId);
        else if (fieldKind == 6u) (void)doc.field_cstr(node, "color", vId);
        if (vId == stockcut::INVALID_U32) return {};
    }
    return doc.valueSpan(vId);
}
} // namespace

WASM_EXPORT(wasm_manager_get_slot_type) stockcut::u32
wasm_manager_get_slot_type(stockcut::u32 slot) {
    const stockcut::StringSpan s = compiled_slot_field_span(slot, 0u);
    if (s.empty()) return 0u;
    const stockcut::u32 h = stockcut::effect_catalog::fnv1a_canon_n(s.data, s.length);
    if (h == stockcut::effect_catalog::fnv1a_canon_n("audio", 5u)) return 1u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("background", 10u)) return 2u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("text", 4u)) return 3u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("image", 5u)) return 4u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("video", 5u)) return 5u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("effect", 6u)) return 8u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("div", 3u)) return 9u;
    if (h == stockcut::effect_catalog::fnv1a_canon_n("path", 4u)) return 10u;
    return 0u;
}

WASM_EXPORT(wasm_manager_get_slot_flags) stockcut::u32
wasm_manager_get_slot_flags(stockcut::u32 slot) {
    const stockcut::lang::DocArena& doc = stockcut::timeline::project::compiledDoc();
    const stockcut::u32 node = compiled_slot_node(doc, slot);
    if (node == stockcut::INVALID_U32 || !doc.isObject(node)) return 0u;
    stockcut::u32 flags = 0u;
    stockcut::u32 v = stockcut::INVALID_U32;
    bool b = false;
    if (doc.field(node, "muted", v) && doc.valueBool(v, b) && b) flags |= 1u;
    if ((doc.field(node, "source", v) && doc.stringValueEquals(v, "bass")) ||
        (doc.field(node, "params", v) && doc.isObject(v) && doc.stringFieldEquals(v, "source", "bass"))) flags |= 2u;
    if (doc.field(node, "tracks", v) && doc.isObject(v)) {
        flags |= 16u;
        stockcut::u32 tv = stockcut::INVALID_U32;
        if (doc.field(v, "volume", tv)) flags |= 4u;
    }
    if (doc.field(node, "spans", v) && doc.isArray(v)) flags |= 32u;
    double vol = 1.0;
    if (doc.field(node, "volume", v) && doc.valueNumber(v, vol) && vol <= 0.0) flags |= 64u;
    return flags;
}

WASM_EXPORT(wasm_manager_get_slot_field_ptr) const char*
wasm_manager_get_slot_field_ptr(stockcut::u32 slot, stockcut::u32 fieldKind) {
    return compiled_slot_field_span(slot, fieldKind).data;
}

WASM_EXPORT(wasm_manager_get_slot_field_len) stockcut::u32
wasm_manager_get_slot_field_len(stockcut::u32 slot, stockcut::u32 fieldKind) {
    return compiled_slot_field_span(slot, fieldKind).length;
}

WASM_EXPORT(wasm_manager_get_project_source_ptr) char*
wasm_manager_get_project_source_ptr() {
    return stockcut::lang::projectSourceBuffer();
}

WASM_EXPORT(wasm_manager_get_project_source_capacity) stockcut::u32
wasm_manager_get_project_source_capacity() {
    return stockcut::lang::projectSourceCapacity();
}

WASM_EXPORT(wasm_manager_get_project_generation) stockcut::u32
wasm_manager_get_project_generation() {
    return manager().projectGeneration();
}

WASM_EXPORT(wasm_manager_get_compile_error_count) stockcut::u32
wasm_manager_get_compile_error_count() {
    return stockcut::JsonColorDiag::instance().count;
}

WASM_EXPORT(wasm_manager_get_compile_error_ptr) const char*
wasm_manager_get_compile_error_ptr() {
    return stockcut::JsonColorDiag::instance().message;
}

WASM_EXPORT(wasm_manager_get_compile_error_len) stockcut::u32
wasm_manager_get_compile_error_len() {
    return stockcut::JsonColorDiag::instance().length;
}

WASM_EXPORT(wasm_text_preset_catalog_ptr) const char*
wasm_text_preset_catalog_ptr() {
    stockcut::u32 len = 0u;
    return stockcut::txt::preset_catalog_json(len);
}

WASM_EXPORT(wasm_text_preset_catalog_len) stockcut::u32
wasm_text_preset_catalog_len() {
    stockcut::u32 len = 0u;
    (void)stockcut::txt::preset_catalog_json(len);
    return len;
}

WASM_EXPORT(wasm_text_motion_preview_eval_all) const float*
wasm_text_motion_preview_eval_all(float nowMs) {
    return stockcut::txt::eval_motion_previews(nowMs);
}

WASM_EXPORT(wasm_text_motion_preview_stride) stockcut::u32
wasm_text_motion_preview_stride() {
    return stockcut::txt::PREVIEW_MOTION_STRIDE;
}

WASM_EXPORT(wasm_text_visual_preview_glsl_ptr) const char*
wasm_text_visual_preview_glsl_ptr(stockcut::u32 visualIdx) {
    stockcut::u32 len = 0u;
    return stockcut::txt::visual_preview_glsl(visualIdx, len);
}

WASM_EXPORT(wasm_text_visual_preview_glsl_len) stockcut::u32
wasm_text_visual_preview_glsl_len(stockcut::u32 visualIdx) {
    stockcut::u32 len = 0u;
    (void)stockcut::txt::visual_preview_glsl(visualIdx, len);
    return len;
}

WASM_EXPORT(wasm_text_visual_preview_tape_ptr) const float*
wasm_text_visual_preview_tape_ptr(stockcut::u32 visualIdx) {
    return stockcut::txt::visual_preview_tape(visualIdx);
}

WASM_EXPORT(wasm_manager_do_project_move) double
wasm_manager_do_project_move(stockcut::u32 length, double stageW, double stageH) {
    const stockcut::DurationResult loaded =
        manager().doProjectMove(length, stageW, stageH);
    if (loaded.durationMs < 0.0) {
        projectRuntimeStatusRef() =
            stockcut::timeline::runtime::RUNTIME_LOAD_COMPILE_FAILED;
        return -1.0;
    }
    return loaded.durationMs;
}

// ============================================================================
// O(DELTA) IDE INCREMENTAL EDITOR, SYNTAX VALIDATOR & .STK ASSET EXPORTS
// ============================================================================
WASM_EXPORT(wasm_edit_get_input_ptr) char* wasm_edit_get_input_ptr() {
    return stockcut::lang::ideDeltaInputBuffer();
}
WASM_EXPORT(wasm_edit_get_input_cap) stockcut::u32 wasm_edit_get_input_cap() {
    return stockcut::lang::ideDeltaInputCapacity();
}
WASM_EXPORT(wasm_edit_set_tab) void wasm_edit_set_tab(stockcut::u32 tabId, stockcut::u32 length) {
    const char* src = (length <= stockcut::lang::ideDeltaInputCapacity())
        ? stockcut::lang::ideDeltaInputBuffer()
        : stockcut::lang::projectSourceBuffer();
    stockcut::lang::ide_tab_set_full(tabId, src, length);
}
WASM_EXPORT(wasm_edit_set_tab_from_source) void wasm_edit_set_tab_from_source(stockcut::u32 tabId, stockcut::u32 length) {
    stockcut::lang::ide_tab_set_full(tabId, stockcut::lang::projectSourceBuffer(), length);
}
WASM_EXPORT(wasm_edit_apply_delta) stockcut::u32 wasm_edit_apply_delta(
    stockcut::u32 tabId, stockcut::u32 byteStart, stockcut::u32 delLen, stockcut::u32 insLen
) {
    const auto& st = stockcut::lang::ide_tab_apply_delta(
        tabId, byteStart, delLen, stockcut::lang::ideDeltaInputBuffer(), insLen);
    return st[0];
}
WASM_EXPORT(wasm_edit_get_stats_ptr) const stockcut::u32* wasm_edit_get_stats_ptr(stockcut::u32 tabId) {
    return stockcut::lang::ide_tab_stats(tabId).data();
}
WASM_EXPORT(wasm_edit_get_err_msg_ptr) const char* wasm_edit_get_err_msg_ptr(stockcut::u32 tabId) {
    return stockcut::lang::ide_tab_err_msg(tabId);
}
WASM_EXPORT(wasm_edit_get_line_tokens_ptr) const stockcut::u32* wasm_edit_get_line_tokens_ptr(
    stockcut::u32 tabId, stockcut::u32 lineIdx0
) {
    const stockcut::lang::IdeToken* ptr = nullptr;
    (void)stockcut::lang::ide_tab_line_tokens(tabId, lineIdx0, ptr);
    return ptr;
}
WASM_EXPORT(wasm_edit_get_line_tokens_count) stockcut::u32 wasm_edit_get_line_tokens_count(
    stockcut::u32 tabId, stockcut::u32 lineIdx0
) {
    const stockcut::lang::IdeToken* ptr = nullptr;
    return stockcut::lang::ide_tab_line_tokens(tabId, lineIdx0, ptr);
}
WASM_EXPORT(wasm_edit_commit_tabs) double wasm_edit_commit_tabs(
    double stageW, double stageH, stockcut::u32 forceFull
) {
    const stockcut::DurationResult loaded =
        manager().commitIdeTabs(stageW, stageH, forceFull != 0u);
    if (loaded.durationMs < 0.0) {
        projectRuntimeStatusRef() =
            stockcut::timeline::runtime::RUNTIME_LOAD_COMPILE_FAILED;
        return -1.0;
    }
    return loaded.durationMs;
}
WASM_EXPORT(wasm_lang_validate_syntax) stockcut::u32 wasm_lang_validate_syntax(
    stockcut::u32 syntaxKind, stockcut::u32 length
) {
    stockcut::lang::LangDiag diag{};
    stockcut::MultiArray<char, 256> msg{};
    const bool ok = stockcut::lang::validate_language_syntax(
        syntaxKind, stockcut::lang::projectSourceBuffer(), length, diag, msg.data(), 256u);
    stockcut::u32 ml = 0u;
    while (ml < 255u && msg[ml]) ++ml;
    stockcut::lang::set_last_project_diag(diag, stockcut::StringSpan{msg.data(), ml});
    return ok ? 1u : 0u;
}
WASM_EXPORT(wasm_lang_get_diag_ptr) const stockcut::u32* wasm_lang_get_diag_ptr() {
    return stockcut::lang::last_project_diag().data();
}
WASM_EXPORT(wasm_lang_get_diag_msg_ptr) const char* wasm_lang_get_diag_msg_ptr() {
    return stockcut::lang::last_project_diag_msg();
}
WASM_EXPORT(wasm_stk_asset_count) stockcut::u32 wasm_stk_asset_count() {
    return stockcut::lang::stk_asset_count();
}
WASM_EXPORT(wasm_stk_asset_path_ptr) const char* wasm_stk_asset_path_ptr(stockcut::u32 idx) {
    return stockcut::lang::stk_asset_path(idx).data;
}
WASM_EXPORT(wasm_stk_asset_path_len) stockcut::u32 wasm_stk_asset_path_len(stockcut::u32 idx) {
    return stockcut::lang::stk_asset_path(idx).length;
}
WASM_EXPORT(wasm_stk_asset_bytes_ptr) const stockcut::u8* wasm_stk_asset_bytes_ptr(stockcut::u32 idx) {
    stockcut::u32 len = 0u;
    return stockcut::lang::stk_asset_bytes_at(idx, len);
}
WASM_EXPORT(wasm_stk_asset_bytes_len) stockcut::u32 wasm_stk_asset_bytes_len(stockcut::u32 idx) {
    stockcut::u32 len = 0u;
    (void)stockcut::lang::stk_asset_bytes_at(idx, len);
    return len;
}

// ============================================================================
// STOCKFISH UCI-STYLE CONCISE WASM EXPORTS (Zero Overhead Aliases)
// ============================================================================
WASM_EXPORT(wasm_buf_setup) char* wasm_buf_setup() {
    return manager().timelineSetupInputBuffer();
}
WASM_EXPORT(wasm_buf_geom) double* wasm_buf_geom() {
    return manager().timelineGeometryResultBuffer();
}
WASM_EXPORT(wasm_buf_text) stockcut::u32* wasm_buf_text() {
    return manager().timelineTextStyleResultBuffer();
}
WASM_EXPORT(wasm_buf_time) double* wasm_buf_time() {
    return manager().timelineTimeResultBuffer();
}
WASM_EXPORT(wasm_plan_valid) stockcut::u32 wasm_plan_valid() {
    return wasm_timeline_runtime_is_supported_render_plan();
}
