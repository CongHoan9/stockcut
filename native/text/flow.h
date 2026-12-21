// ============================================================================
// native/text/flow.h
// AUTONOMOUS TEXT-SPAN ENGINE (SpanMeta 64B + SpanBuilder + Continuous Shaping)
// ----------------------------------------------------------------------------
// Stockfish Data-Structure-Centric Architecture:
// 1. StepArena: pure overwrite content keyframes for simple leaf Text.
// 2. FlowArena:
//    - SpanMeta  (64B = 1 L1 cacheline, HOT): timing, glyph slice, flowWeight,
//      lazy styleIdx/trackIdx, fxHead, spanTape/unitTape, splitMode, blendMode.
//    - SpanStyle = TextBlock (112B, LAZY: 0B if Span inherits parent style!)
//    - SpanTrack = Track     ( 32B, LAZY: 0B if Span has no keyframes!)
//    - FlowGlyph (32B static: Cross-Span Continuous HarfBuzz Shaping preserving
//      100% kerning, ligatures, and Vietnamese combining marks across spans!)
//    - GlyphDyn  = unit::Dyn ( 32B, LAZY: 0B unless units / HK_GLYPH active!)
//    - SpanBuilder: Single Construction Gate for JSON "spans", OnInit, OnAdd.
//    - ZERO layoutMode anywhere in engine — driven continuously by FLOW_WEIGHT.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "../core/memory.h"
#include "../core/ds.h"
#include "../core/parse.h"
#include "../core/unit.h"
#include "../render/spec.h"
#include "../effect/arena.h"
#include "../property/block.h"
#include "../property/media.h"
#include "../property/text.h"
#include "../property/box.h"

namespace stockcut {
namespace txt {

constexpr u32 MAX_STEP_SLOTS      = 4096u;
constexpr u32 MAX_STEPS_TOTAL     = 4096u;
constexpr u32 MAX_STEP_STR_BYTES  = 256u * 1024u;

constexpr u32 MAX_SPANS           = 16384u;
constexpr u32 MAX_FLOW_GLYPHS     = 65536u;
constexpr u32 MAX_FLOW_STR_BYTES  = 512u * 1024u;
constexpr u32 MAX_SPANS_PER_SLOT  = 256u;
constexpr u32 MAX_FLOW_LINES      = 64u;
constexpr u32 FLOW_HORNER_CACHE   = 256u;

// FlowSlot flags (raw bits — ZERO layoutMode!)
constexpr u8 FLOW_NONE       = 0u;
constexpr u8 FLOW_NOWRAP     = 1u << 0; // white-space: nowrap
constexpr u8 FLOW_ELLIPSIS   = 1u << 1; // text-overflow: ellipsis ("hel...")
constexpr u8 FLOW_EXPLICIT_W = 1u << 2; // explicit CSS width set
constexpr u8 FLOW_EXPLICIT_H = 1u << 3; // explicit CSS height set

// FlowGlyph 4-bit flags packed into meta[12..15]
constexpr u8 GF_SPACE = 1u << 0;
constexpr u8 GF_NL    = 1u << 1;
constexpr u8 GF_VIS   = 1u << 2;
constexpr u8 GF_BMP   = 1u << 3;

// SpanMeta 8-bit capability flags (pre-baked at Cold Path -> 0 guessing in Hot Path)
constexpr u8 SF_NONE      = 0u;
constexpr u8 SF_COLOR     = 1u << 0; // Span overrides text color
constexpr u8 SF_BG        = 1u << 1; // Span overrides background color
constexpr u8 SF_FONT      = 1u << 2; // Span overrides font family/weight/style
constexpr u8 SF_FLOW_ANIM = 1u << 3; // Span animates flowWeight via Track or VM Tape
constexpr u8 SF_HAS_TRACK = 1u << 4; // trackIdx != INVALID_U32
constexpr u8 SF_HAS_FX    = 1u << 5; // fxHead != INVALID_U16 && fxCount > 0
constexpr u8 SF_FX_TIER2  = 1u << 6; // Span .effects[] requires Tight-RT (halo/sample/geom)
constexpr u8 SF_HAS_UNITS = 1u << 7; // Span has splitMode > 0 or unitTape != 0

// GlyphDyn flags (unified 1:1 with unit::dyn_f)
constexpr u32 GD_COLOR = unit::dyn_f::COLOR;
constexpr u32 GD_XFORM = unit::dyn_f::XFORM;

// ============================================================================
// 1. PURE CONTENT-STEP OVERWRITE ARENA (Anonymous MultiArray<u32,3> / <u16,3>)
//    Step      = [0]=bit(i32 offsetMs), [1]=utf8Off, [2]=utf8Len (12B)
//    StepTrack = [0]=stepBegin, [1]=stepCount, [2]=u16(i16 lastAppliedStep) (6B)
// ============================================================================
using Step      = MultiArray<u32, 3>;
using StepTrack = MultiArray<u16, 3>;
static_assert(sizeof(Step) == 12 && sizeof(StepTrack) == 6);

class StepArena {
public:
    void clear() noexcept;
    void clear_slot(u32 slot) noexcept;

    void begin_slot(u32 slot) noexcept;
    bool add_step(u32 slot, i32 offsetMs, const char* utf8, u32 utf8Len) noexcept;
    void finalize_slot(u32 slot) noexcept;

    [[nodiscard]] bool has_steps(u32 slot) const noexcept;
    [[nodiscard]] u32  step_count(u32 slot) const noexcept;
    [[nodiscard]] i32  resolve_active_step(u32 slot, i32 relMs) const noexcept;
    [[nodiscard]] const char* get_step_utf8(u32 slot, u32 stepIdx, u32& outLen) const noexcept;
    [[nodiscard]] i16  last_applied_step(u32 slot) const noexcept;
    void               set_last_applied_step(u32 slot, i16 stepIdx) noexcept;

private:
    MultiArray<Step[], 64>       steps_{};
    MultiArray<char[], 2048>     strings_{};
    MultiArray<StepTrack[], 64>  tracks_{};
    u32 stepUsed_ = 0u;
    u32 strUsed_  = 0u;
};

// ============================================================================
// 2. AUTONOMOUS TEXT-SPAN DATA STRUCTURES (TEMPLATE -> USING, 0 DUPLICATION)
// ============================================================================
using SpanMedia = Media<MediaType::Text, TextBlock>;
using SpanStyle = TextBlock; // 112B LAZY slab (0B when Span inherits parent style)
using SpanTrack = Track;     //  32B LAZY slab (0B when Span has no keyframes)
using GlyphDyn  = unit::Dyn; //  32B LAZY slab (0B unless units or HK_GLYPH active)

static_assert(sizeof(SpanStyle) == 112 && std::is_standard_layout_v<SpanStyle>);
static_assert(sizeof(SpanTrack) == 32  && std::is_standard_layout_v<SpanTrack>);
static_assert(sizeof(GlyphDyn)  == 32  && std::is_standard_layout_v<GlyphDyn>);

// 32B Static Shaped Glyph (Cold/Warm Path — 1/2 L1 Cacheline)
struct alignas(32) FlowGlyph {
    float bx;      //  0.. 3 : bearingX (px)
    float by;      //  4.. 7 : bearingY (px)
    float adv;     //  8..11 : advanceX (px, natural at flowWeight = 1.0)
    float x;       // 12..15 : resolved layoutX inside Text box (px)
    float y;       // 16..19 : resolved baseline layoutY inside Text box (px)
    u16   ax;      // 20..21 : atlasX
    u16   ay;      // 22..23 : atlasY
    u16   gw;      // 24..25 : bitmap width
    u16   gh;      // 26..27 : bitmap height
    u16   charIdx; // 28..29 : [0..11] Grapheme Cluster index (0..4095) | [12..13] spanIdx high 2 bits
    u16   meta;    // 30..31 : [0..5] lineIdx(6b) | [6..11] spanIdx low 6 bits | [12..15] flags(4b)

    [[nodiscard]] constexpr u8 line()  const noexcept { return static_cast<u8>(meta & 0x3Fu); }
    [[nodiscard]] constexpr u8 span()  const noexcept {
        return static_cast<u8>(((meta >> 6u) & 0x3Fu) | (((charIdx >> 12u) & 0x03u) << 6u));
    }
    [[nodiscard]] constexpr u16 char_index() const noexcept { return static_cast<u16>(charIdx & 0x0FFFu); }
    [[nodiscard]] constexpr u8 flags() const noexcept { return static_cast<u8>((meta >> 12u) & 0x0Fu); }
    constexpr void set_line(u8 l) noexcept   { meta = static_cast<u16>((meta & ~0x003Fu) | (l & 0x3Fu)); }
    constexpr void set_span(u8 s) noexcept   {
        meta    = static_cast<u16>((meta & ~0x0FC0u) | ((static_cast<u16>(s) & 0x3Fu) << 6u));
        charIdx = static_cast<u16>((charIdx & ~0x3000u) | (((static_cast<u16>(s) >> 6u) & 0x03u) << 12u));
    }
    constexpr void set_flags(u8 f) noexcept  { meta = static_cast<u16>((meta & ~0xF000u) | ((static_cast<u16>(f) & 0x0Fu) << 12u)); }
    constexpr void or_flag(u8 f) noexcept    { meta = static_cast<u16>(meta | ((static_cast<u16>(f) & 0x0Fu) << 12u)); }
    constexpr void clear_flag(u8 f) noexcept { meta = static_cast<u16>(meta & ~((static_cast<u16>(f) & 0x0Fu) << 12u)); }

    [[nodiscard]] static constexpr u16 pack_char_span(u16 cIdx, u8 s) noexcept {
        return static_cast<u16>((cIdx & 0x0FFFu) | (((static_cast<u16>(s) >> 6u) & 0x03u) << 12u));
    }
    [[nodiscard]] static constexpr u16 pack_meta(u8 l, u8 s, u8 f) noexcept {
        return static_cast<u16>((l & 0x3Fu) | ((static_cast<u16>(s) & 0x3Fu) << 6u) | ((static_cast<u16>(f) & 0x0Fu) << 12u));
    }
};
static_assert(sizeof(FlowGlyph) == 32 && std::is_standard_layout_v<FlowGlyph>);

// ============================================================================
// HOT PATH: SpanMeta — EXACT 64 BYTES (1 L1 Cacheline!), 0 dead padding
// ============================================================================
struct alignas(64) SpanMeta {
    i32   startRelMs;     //  0.. 3 : Parent-relative paint start (ms)
    i32   endRelMs;       //  4.. 7 : Parent-relative paint end (ms)
    u32   utf8Off;        //  8..11 : Offset in FlowArena::strings_
    u32   glyphBegin;     // 12..15 : First FlowGlyph index in FlowArena::glyphs_
    u16   utf8Len;        // 16..17
    u16   glyphCount;     // 18..19
    float runAsc;         // 20..23 : Shaped ascender (px, mixed-font baseline)
    float runLineH;       // 24..27 : Shaped line height (px, mixed-font baseline)
    float naturalAdvW;    // 28..31 : Sum of shaped glyph advances (px) at flowWeight = 1.0
    float flowBefore;     // 32..35 : flowWeight when relMs < startRelMs (e.g. 0.0 or 1.0)
    float flowDefault;    // 36..39 : flowWeight when relMs >= startRelMs (default 1.0)
    u32   styleIdx;       // 40..43 : Index into lazy styles_[] (INVALID_U32 => inherit parent = 0B!)
    u32   trackIdx;       // 44..47 : Index into lazy tracks_[] (INVALID_U32 => no keyframes = 0B!)
    u32   fontNameOff;    // 48..51 : Interned offset in strings_ (INVALID_U32 => parent font)
    u16   fxHead;         // 52..53 : Intrusive EffectArena head for per-span .effects[]
    u16   spanTape;       // 54..55 : Compiled vm::Tape for per-span autonomous motion/flow (0=none)
    u16   staggerMsQ;     // 56..57 : Per-span unit stagger (ms)
    u16   unitTape;       // 58..59 : Compiled vm::Tape for sub-units inside this span (0=none)
    u8    fxCount;        // 60     : Count of per-span .effects[]
    u8    blendMode;      // 61     : Per-span hardware Blend (0=Normal)
    u8    splitMode;      // 62     : 0=WholeSpan, 1=Word, 2=Char(Grapheme)
    u8    flags;          // 63     : SF_*
};
static_assert(sizeof(SpanMeta) == 64 && alignof(SpanMeta) == 64 && std::is_standard_layout_v<SpanMeta>);

// Anonymous 3xVec4f Span Evaluation Packet (48B alignas(16), 0 heap allocation):
//   [0] = { tx, ty, sx, sy }
//   [1] = { rotRad, opacity, flowWeight, 0.0f }
//   [2] = { bit(color), bit(bgColor), bit(deco | (hasColor<<8) | (hasBg<<16) | (blendMode<<24)), 0.0f }
using SpanEval = MultiArray<Vec4f, 3>;
static_assert(sizeof(SpanEval) == 48 && alignof(SpanEval) == 16);

[[nodiscard]] [[gnu::always_inline]] inline SpanEval span_eval_identity() noexcept {
    return SpanEval{ {
        Vec4f{ 0.0f, 0.0f, 1.0f, 1.0f },
        Vec4f{ 0.0f, 1.0f, 1.0f, 0.0f },
        Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f }
    } };
}
[[nodiscard]] [[gnu::always_inline]] inline u32 se_color(const SpanEval& e) noexcept    { return std::bit_cast<u32>(e[2].x); }
[[nodiscard]] [[gnu::always_inline]] inline u32 se_bg(const SpanEval& e) noexcept       { return std::bit_cast<u32>(e[2].y); }
[[nodiscard]] [[gnu::always_inline]] inline u32 se_meta(const SpanEval& e) noexcept     { return std::bit_cast<u32>(e[2].z); }
[[nodiscard]] [[gnu::always_inline]] inline u8  se_deco(const SpanEval& e) noexcept     { return static_cast<u8>(se_meta(e) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8  se_has_color(const SpanEval& e) noexcept{ return static_cast<u8>((se_meta(e) >> 8u) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8  se_has_bg(const SpanEval& e) noexcept   { return static_cast<u8>((se_meta(e) >> 16u) & 0xFFu); }
[[nodiscard]] [[gnu::always_inline]] inline u8  se_blend(const SpanEval& e) noexcept    { return static_cast<u8>((se_meta(e) >> 24u) & 0xFFu); }
[[gnu::always_inline]] inline void se_set_color(SpanEval& e, u32 col) noexcept          { e[2].x = std::bit_cast<float>(col); }
[[gnu::always_inline]] inline void se_set_bg(SpanEval& e, u32 col) noexcept             { e[2].y = std::bit_cast<float>(col); }
[[gnu::always_inline]] inline void se_set_meta(SpanEval& e, u8 deco, u8 hasCol, u8 hasBg, u8 blend) noexcept {
    const u32 p = static_cast<u32>(deco) | (static_cast<u32>(hasCol) << 8u) |
                  (static_cast<u32>(hasBg) << 16u) | (static_cast<u32>(blend) << 24u);
    e[2].z = std::bit_cast<float>(p);
}

// Cold-Path Authoring Descriptor passed to SpanBuilder::add(...)
struct SpanDesc {
    StringSpan                 text{};
    i32                        startRelMs     = 0;
    i32                        endRelMs       = -1;   // < 0 => parentDurMs
    float                      flowBefore     = 1.0f;
    float                      flowDefault    = 1.0f;
    bool                       hasFlowBefore  = false;
    bool                       hasFlowDefault = false;
    bool                       hasStyle       = false;
    SpanStyle                  style{};
    u8                         styleFlags     = 0u;   // SF_COLOR | SF_BG | SF_FONT
    const char*                fontFamily     = nullptr;
    const Keyframe<SpanMedia>* keyframes      = nullptr;
    u32                        kfCount        = 0u;
    u32                        defaultCurve   = curve::CURVE_LINEAR;
    u8                         splitMode      = 0u;
    bool                       hasSplit       = false;
    u16                        staggerMs      = 0u;
    u8                         blendMode      = 0u;
    u16                        spanTape       = 0u;
    u16                        unitTape       = 0u;
    u16                        fxHead         = INVALID_U16;
    u8                         fxCount        = 0u;
};

struct FlowSlot {
    double parentStartMs     = 0.0;
    double parentEndMs       = 0.0;
    u32    spanBegin         = 0u;
    u16    spanCount         = 0u;
    u8     textAlign         = 0u; // 0=Left, 1=Center, 2=Right, 3=Justify
    u8     flowFlags         = 0u; // FLOW_*
    float  explicitW         = 0.0f;
    float  explicitH         = 0.0f;
    box::BoxPad pad{};
    float  wordGap           = 0.0f;
    float  resolvedBoxW      = 0.0f;
    float  resolvedBoxH      = 0.0f;
    float  lineHeightPx      = 0.0f;
    float  ascender          = 0.0f;
    float  resolvedBaseline  = 0.0f;
    u32    resolvedLineCount = 0u;
    u64    lastFlowSig       = ~0ULL; // Quantized flowWeight + visibility signature (0 reflow when equal!)
    u64    lastActiveBB      = 0ULL;  // Low 64 spans active mask (backwards compatible)
    Mask<u64[4]> lastActiveMask{};    // Full 256-span active mask (per-character lyric styling!)
    float  lastScaleX        = 0.0f;
    u32    lastFontFileCount = 0u;
    u32    lastShapedFileId  = 0u;
    u8     active            = 0u;
    u8     dirty             = 1u;
    u8     hasEllipsis       = 0u;
    u8     ellipsisLine      = 0u;
    float  ellipsisX         = 0.0f;
    float  ellipsisY         = 0.0f;
    float  dotAdv            = 0.0f;
    float  dotBearingX       = 0.0f;
    float  dotBearingY       = 0.0f;
    u16    dotAtlasX         = 0u;
    u16    dotAtlasY         = 0u;
    u16    dotW              = 0u;
    u16    dotH              = 0u;
    u32    reflowCount       = 0u;
    u32    ownGlyphBegin     = 0u;
    u32    ownGlyphCap       = 0u;
    u16    totalChars        = 0u;
    u8     hasFlowAnim       = 0u; // 1 if ANY span in slot has SF_FLOW_ANIM
    u8     hasSpanUnits      = 0u; // 1 if ANY span in slot has SF_HAS_UNITS
    u32    dynBegin          = INVALID_U32;
    u32    dynCap            = 0u;
    MultiArray<char, 64> fontFamily{};
};

class FlowArena {
public:
    void clear() noexcept;
    void clear_slot(u32 slot) noexcept;

    void begin_flow(
        u32 slot,
        double parentStartMs,
        double parentEndMs,
        u8 textAlign,
        u8 flowFlags,
        float explicitW,
        float explicitH,
        float wordGap,
        const char* fontFamily
    ) noexcept;

    // Single low-level span allocation entry (called by SpanBuilder::add)
    u32 add_span(u32 parentSlot, const SpanDesc& desc, const effect_catalog::FxArena* fxArena = nullptr) noexcept;

    // Lazy SpanStyle allocation/lookup (0B if Span inherits parent style!)
    [[nodiscard]] SpanStyle*       ensure_span_style(u32 globalSpanIdx, const TextBlock& parentBlock) noexcept;
    [[nodiscard]] const SpanStyle* get_span_style(u32 styleIdx) const noexcept;
    [[nodiscard]] SpanStyle*       get_span_style_mut(u32 styleIdx) noexcept;

    // Lazy SpanTrack allocation/bake (supports multi-track chains per Span!)
    bool add_span_track(
        u32 globalSpanIdx,
        const TextBlock& parentBlock,
        const Keyframe<SpanMedia>* kfs,
        u32 kfCount,
        u32 defaultCurve = curve::CURVE_LINEAR,
        Mask<u64[1]> forceAnimMask = Mask<u64[1]>{},
        bool resetChain = false
    ) noexcept;

    bool set_span_keyframes(
        u32 globalSpanIdx,
        const TextBlock& parentBlock,
        const Keyframe<SpanMedia>* kfs,
        u32 kfCount,
        u32 defaultCurve = curve::CURVE_LINEAR
    ) noexcept {
        return add_span_track(globalSpanIdx, parentBlock, kfs, kfCount, defaultCurve, Mask<u64[1]>{}, true);
    }

    [[nodiscard]] const SpanTrack* get_span_track(u32 trackIdx) const noexcept;
    [[nodiscard]] u32              next_span_track(u32 trackIdx) const noexcept;
    [[nodiscard]] KfArena&         span_kf_arena_mut() noexcept { return spanKfArena_; }
    [[nodiscard]] const KfArena&   span_kf_arena() const noexcept { return spanKfArena_; }

    // Clear all spans on an active FlowSlot (e.g. from OnInit before rebuilding)
    void clear_slot_spans(u32 slot) noexcept;

    // Intern a font name string in strings_ (replaces char[48] per Span!)
    u32 intern_string(const char* utf8, u32 len) noexcept;
    [[nodiscard]] const char* string_at(u32 off) const noexcept;

    [[nodiscard]] bool             is_flow(u32 slot) const noexcept;
    [[nodiscard]] const FlowSlot*  get_slot(u32 slot) const noexcept;
    [[nodiscard]] FlowSlot*        get_slot_mut(u32 slot) noexcept;
    [[nodiscard]] const SpanMeta*  get_span(u32 globalIdx) const noexcept;
    [[nodiscard]] SpanMeta*        get_span_mut(u32 globalIdx) noexcept;
    [[nodiscard]] const FlowGlyph* glyphs_data() const noexcept;
    [[nodiscard]] const GlyphDyn*  dyn_data() const noexcept;
    [[nodiscard]] GlyphDyn*        dyn_data_mut() noexcept;

    // Continuous flowWeight [0..1] + Active Masks (64-span fast & 256-span full!)
    [[nodiscard]] float        eval_span_flow_weight(u32 slot, u32 localIdx, double nowMs, const TextBlock& parentBlock, float bass = 0.0f) const noexcept;
    [[nodiscard]] u64          compute_paint_mask(u32 slot, double nowMs) const noexcept;
    [[nodiscard]] Mask<u64[4]> compute_paint_mask_256(u32 slot, double nowMs) const noexcept;

    // Evaluate Span's Track + VM Tape into SpanEval (0 heap alloc, SIMD128 Horner + VM)
    void eval_span_state(
        u32 slot,
        u32 localIdx,
        double nowMs,
        const TextBlock& parentBlock,
        float bass,
        SpanEval& outEval
    ) const noexcept;

    // Evaluate Span's lazy Track chain directly into outBlock (helper for HK_CHILD / audit)
    bool eval_span_block(u32 globalSpanIdx, double parentStartMs, double nowMs, const TextBlock& parentBlock, TextBlock& outBlock, float bass = 0.0f) const noexcept;

    // Deterministic 64-bit Zobrist hash of Text Flow visual state at nowMs (includes quantized flowWeight!)
    [[nodiscard]] u64 compute_state_hash(u32 slot, double nowMs, const TextBlock& parentBlock, float bass = 0.0f) const noexcept;

    // Cross-Span Continuous HarfBuzz Shaping + Continuous FLOW_WEIGHT Inline Flow Solver
    bool solve_flow(
        u32 slot, double nowMs, float scaleX, const TextBlock& parentBlock,
        unit::Arena& ua, Specs& specs, effect_catalog::FxArena& fxArena,
        float bass = 0.0f
    ) noexcept;

    // Unit Pipeline: slot-level + per-span split (Word/Char) -> 4-Wide SIMD128 eval into GlyphDyn[]
    u32  emit_units(
        u32 slot,
        unit::Arena& ua, Specs& specs, effect_catalog::FxArena& fxArena,
        u16 ctrlTypeId = 0u, void* posPtr = nullptr
    ) noexcept;
    bool eval_units_to_glyph_dyn(
        u32 slot,
        double nowMs,
        double startMs,
        double durMs,
        float bass,
        float itemX, float itemY, float itemW, float itemH,
        unit::Arena& ua,
        effect_catalog::FxArena& fxArena,
        const AudioMap* audio = nullptr
    ) noexcept;

    // Sync span metadata flags (SF_FLOW_ANIM / SF_HAS_FX / SF_FX_TIER2 / SF_HAS_UNITS)
    void refresh_slot_flags(u32 slot, const effect_catalog::FxArena& fxArena) noexcept;

    void invalidate_all() noexcept;
    void invalidate_slot(u32 slot) noexcept;

private:
    void ensure_dyn_slice(u32 slot, u32 glyphCnt) noexcept;

    // Hot/Cold split dynamic slabs (styles_/tracks_/dyn_/horner* = 0B until actually used!)
    MultiArray<FlowSlot[], 64>       slots_{};
    MultiArray<SpanMeta[], 64>       spans_{};   // 64B each (4x smaller than legacy 256B Run!)
    MultiArray<SpanStyle[], 32>      styles_{};    // Truly LAZY: 0B if Spans inherit parent!
    MultiArray<SpanTrack[], 32>      tracks_{};    // Truly LAZY: 0B if Spans have no tracks!
    MultiArray<u32[], 32>            trackNext_{}; // Intrusive multi-track chain per Span!
    MultiArray<FlowGlyph[], 512>     glyphs_{};
    MultiArray<GlyphDyn[], 128>      dyn_{};     // Truly LAZY: 0B unless units / HK_GLYPH active!
    MultiArray<char[], 4096>         strings_{};
    mutable MultiArray<Horner<8>[], 0> hornerItems_{}; // Truly LAZY: 0B unless keyframed spans evaluated!
    mutable MultiArray<u64[], 0>       hornerKeys_{};
    KfArena                          spanKfArena_{};
    u32 spanUsed_  = 0u;
    u32 styleUsed_ = 0u;
    u32 trackUsed_ = 0u;
    u32 glyphUsed_ = 0u;
    u32 dynUsed_   = 0u;
    u32 strUsed_   = 0u;
    u32 epoch_     = 1u;
};

// ============================================================================
// 3. SpanBuilder — SINGLE CONSTRUCTION GATE FOR JSON, OnInit & OnAdd
//    Passed as ctx.arg in HK_INIT (OnInit) for Kind::Text!
//    OnInit can call: b.add("for", 0); b.add("get", 350); or b.add(SpanDesc{...})
// ============================================================================
struct SpanBuilder {
    FlowArena*                          arena       = nullptr;
    effect_catalog::FxArena*  fxArena     = nullptr;
    Specs*                              specs       = nullptr;
    void*                               posPtr      = nullptr; // Position<>* (opaque to avoid circular include)
    const TextBlock*                    parentStyle = nullptr;
    u32              slot        = 0u;
    u16              ctrlTypeId  = 0u;
    double           parentStart = 0.0;
    double           parentEnd   = 0.0;
    CtrlAddDefaults  addDefaults{};

    // Minimal sugar: b.add("for", 0); b.add("get", 350); -> contiguous "forget" (0 auto-space!)
    u32 add(StringSpan utf8, i32 startRelMs = 0, i32 endRelMs = -1) noexcept;
    u32 add(const char* utf8Cstr, i32 startRelMs = 0, i32 endRelMs = -1) noexcept {
        return add(StringSpan::from_cstr(utf8Cstr), startRelMs, endRelMs);
    }

    // Full autonomous Span descriptor (timing, flow, style, keyframes, split, tape, effects)
    u32 add(const SpanDesc& desc) noexcept;

    // Batch add (e.g. multiple words entering simultaneously with distinct directions)
    u32 add_batch(Span<const SpanDesc> batch) noexcept;

    // Mutate / inspect / clear spans during OnInit
    [[nodiscard]] SpanMeta*  get_mut(u32 localIdx) noexcept;
    [[nodiscard]] SpanStyle* ensure_style(u32 localIdx) noexcept;
    bool set_keyframes(u32 localIdx, const Keyframe<SpanMedia>* kfs, u32 kfCount, u32 defaultCurve = curve::CURVE_LINEAR) noexcept;
    bool add_track(u32 localIdx, const Keyframe<SpanMedia>* kfs, u32 kfCount, u32 defaultCurve = curve::CURVE_LINEAR, Mask<u64[1]> forceAnimMask = Mask<u64[1]>{}, bool resetChain = false) noexcept;
    void clear_spans() noexcept;
    [[nodiscard]] u32 span_count() const noexcept;
};

} // namespace txt
} // namespace stockcut
