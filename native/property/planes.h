// ============================================================================
// native/property/planes.h
// 3-TIER FREQUENCY-PARTITIONED SoA PLANES & DECLARATIVE CSS LAW ENGINE
// ----------------------------------------------------------------------------
// Singular namespace-scoped nouns (`namespace css`):
//   - css::Plane  : 22 frequency-stratified SoA Vec4 planes (Static/Layout/Frame)
//   - css::Eval   : Algebraic evaluation mode (Step/Lerp/Color/Mul/Angle)
//   - css::Law    : Declarative 1:1 binding from prop::Key -> (Plane, lane, Tier)
//   - css::Bind   : Zero-size compile-time law::Spec token
//   - css::Planes : 4,096-node SIMD128 SoA container with table-driven sync_from_bag()
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/concepts.h"
#include "../core/ssot.h"
#include "../core/parse.h"
#include "props.h"
#include "box.h"
#include <cmath>
#include <cstring>
#include <algorithm>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace stockcut {
namespace css {

// ============================================================================
// 1. DECLARATIVE CSS LAW TABLE (Compile-Time Verified 1:1 with prop::kSchemas)
// ============================================================================
enum class Plane : u8 {
    // Tier 0: Static
    Meta    = 0u,
    Paint   = 1u,
    Ui      = 2u,
    // Tier 1: Layout
    Padding = 3u,
    Margin  = 4u,
    Inset   = 5u,
    Clamp   = 6u,
    Flex    = 7u,
    Basis   = 8u,
    Grid    = 9u,
    Typo    = 10u,
    Flags   = 11u,
    // Tier 2: Frame (60-240 FPS SIMD128 Hot Lanes)
    Rect    = 12u,
    Scale   = 13u, // [scaleX, scaleY, skewX, skewY]
    Pose    = 14u, // [rotateRad, translateX, translateY, perspective]
    Radius  = 15u, // [tl, tr, br, bl]
    Border  = 16u, // [topW, rightW, bottomW, leftW]
    Clip    = 17u,
    Grade   = 18u, // [brightness, contrast, saturation, opacity]
    Filter  = 19u, // [blurPx, hueRotateRad, grayscale, invert]
    Time    = 20u, // [startMs, endMs, delayMs, durationMs]
    Curve   = 21u, // [x1, y1, x2, y2]
    Count   = 22u
};

enum class Eval : u8 {
    Step  = 0u, // Discrete enum / bitfield (no interpolation)
    Lerp  = 1u, // Linear / eased float interpolation
    Color = 2u, // Premultiplied RGBA8 color interpolation
    Mul   = 3u, // Multiplicative parent*child composition (opacity, grade)
    Angle = 4u  // Shortest-arc radian rotation interpolation
};

enum class Parse : u8 {
    Number = 0u, // Leading scalar float
    Length = 1u, // Universal CSS length + math (calc/min/max/clamp + 22 units)
    Ratio  = 2u, // Scalar or percentage (100% -> 1.0)
    Angle  = 3u  // CSS angle (deg/rad/grad/turn -> radians)
};

struct Law {
    u16       id;
    prop::Key propId;
    Plane     plane;
    u8        lane;              // 0..3 inside Vec4
    law::Tier tier;
    Eval      eval;
    Parse     parse;
    bool      inherits;
    bool      invalidatesLayout;
    float     defaultVal;
    float     minVal;
    float     maxVal;
};
static_assert(std::is_trivially_copyable_v<Law> && std::is_standard_layout_v<Law>);

// Canonical Law Table: adding a CSS property = 1 declarative row, 0 bespoke switch cases!
inline constexpr Law kLaws[] = {
    // Group 1: Box Model & Spacing (Tier 1 Layout)
    {  0u, prop::PROP_PADDING_TOP,              Plane::Padding, 0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  16384.0f },
    {  1u, prop::PROP_PADDING_RIGHT,            Plane::Padding, 1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  16384.0f },
    {  2u, prop::PROP_PADDING_BOTTOM,           Plane::Padding, 2u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  16384.0f },
    {  3u, prop::PROP_PADDING_LEFT,             Plane::Padding, 3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  16384.0f },
    {  4u, prop::PROP_MARGIN_TOP,               Plane::Margin,  0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -16384.0f, 16384.0f },
    {  5u, prop::PROP_MARGIN_RIGHT,             Plane::Margin,  1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -16384.0f, 16384.0f },
    {  6u, prop::PROP_MARGIN_BOTTOM,            Plane::Margin,  2u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -16384.0f, 16384.0f },
    {  7u, prop::PROP_MARGIN_LEFT,              Plane::Margin,  3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -16384.0f, 16384.0f },
    {  8u, prop::PROP_MIN_WIDTH,                Plane::Clamp,   0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  65536.0f },
    {  9u, prop::PROP_MAX_WIDTH,                Plane::Clamp,   1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true, 65536.0f,  0.0f,  65536.0f },
    { 10u, prop::PROP_MIN_HEIGHT,               Plane::Clamp,   2u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,  65536.0f },
    { 11u, prop::PROP_MAX_HEIGHT,               Plane::Clamp,   3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true, 65536.0f,  0.0f,  65536.0f },

    // Group 2: Flexbox, Grid & Inset (Tier 1 Layout)
    { 12u, prop::PROP_ROW_GAP,                  Plane::Flex,    0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,   4096.0f },
    { 13u, prop::PROP_COLUMN_GAP,               Plane::Flex,    1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f,     0.0f,   4096.0f },
    { 14u, prop::PROP_FLEX_GROW,                Plane::Flex,    2u, law::Tier::Layout, Eval::Lerp,  Parse::Number, false, true,  0.0f,     0.0f,   1000.0f },
    { 15u, prop::PROP_FLEX_SHRINK,              Plane::Flex,    3u, law::Tier::Layout, Eval::Lerp,  Parse::Number, false, true,  1.0f,     0.0f,   1000.0f },
    { 16u, prop::PROP_FLEX_BASIS,               Plane::Basis,   0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true, -1.0f,    -1.0f,  65536.0f },
    { 17u, prop::PROP_ORDER,                    Plane::Basis,   1u, law::Tier::Layout, Eval::Step,  Parse::Number, false, true,  0.0f,  -4096.0f,   4096.0f },
    { 18u, prop::PROP_ASPECT_RATIO,             Plane::Basis,   2u, law::Tier::Layout, Eval::Lerp,  Parse::Number, false, true,  0.0f,     0.0f,    100.0f },
    { 19u, prop::PROP_OUTLINE_OFFSET,           Plane::Basis,   3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, false, 0.0f,  -1024.0f,   1024.0f },
    { 20u, prop::PROP_TOP,                      Plane::Inset,   0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -65536.0f,  65536.0f },
    { 21u, prop::PROP_RIGHT,                    Plane::Inset,   1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -65536.0f,  65536.0f },
    { 22u, prop::PROP_BOTTOM,                   Plane::Inset,   2u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -65536.0f,  65536.0f },
    { 23u, prop::PROP_LEFT,                     Plane::Inset,   3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, false, true,  0.0f, -65536.0f,  65536.0f },

    // Group 3: Typography (Tier 1 Layout)
    { 24u, prop::PROP_FONT_SIZE,                Plane::Typo,    0u, law::Tier::Layout, Eval::Lerp,  Parse::Length, true,  true, 48.0f,     1.0f,   2048.0f },
    { 25u, prop::PROP_LINE_HEIGHT,              Plane::Typo,    1u, law::Tier::Layout, Eval::Lerp,  Parse::Number, true,  true,  1.2f,     0.1f,     10.0f },
    { 26u, prop::PROP_LETTER_SPACING,           Plane::Typo,    2u, law::Tier::Layout, Eval::Lerp,  Parse::Length, true,  true,  0.0f,  -512.0f,    512.0f },
    { 27u, prop::PROP_WORD_GAP,                 Plane::Typo,    3u, law::Tier::Layout, Eval::Lerp,  Parse::Length, true,  true,  0.0f,  -512.0f,    512.0f },

    // Group 4: Borders & Radius (Tier 2 Frame)
    { 28u, prop::PROP_BORDER_TOP_LEFT_RADIUS,   Plane::Radius,  0u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   8192.0f },
    { 29u, prop::PROP_BORDER_TOP_RIGHT_RADIUS,  Plane::Radius,  1u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   8192.0f },
    { 30u, prop::PROP_BORDER_BOTTOM_RIGHT_RADIUS,Plane::Radius, 2u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   8192.0f },
    { 31u, prop::PROP_BORDER_BOTTOM_LEFT_RADIUS,Plane::Radius,  3u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   8192.0f },
    { 32u, prop::PROP_BORDER_TOP_WIDTH,         Plane::Border,  0u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   1024.0f },
    { 33u, prop::PROP_BORDER_RIGHT_WIDTH,       Plane::Border,  1u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   1024.0f },
    { 34u, prop::PROP_BORDER_BOTTOM_WIDTH,      Plane::Border,  2u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   1024.0f },
    { 35u, prop::PROP_BORDER_LEFT_WIDTH,        Plane::Border,  3u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   1024.0f },

    // Group 5: Transform, Compositing, Grade & Filters (Tier 2 Frame)
    { 36u, prop::PROP_SCALE_X,                  Plane::Scale,   0u, law::Tier::Frame,  Eval::Lerp,  Parse::Number, false, false, 1.0f, -100.0f,    100.0f },
    { 37u, prop::PROP_SCALE_Y,                  Plane::Scale,   1u, law::Tier::Frame,  Eval::Lerp,  Parse::Number, false, false, 1.0f, -100.0f,    100.0f },
    { 38u, prop::PROP_SKEW_X,                   Plane::Scale,   2u, law::Tier::Frame,  Eval::Angle, Parse::Angle,  false, false, 0.0f,   -1.5f,      1.5f },
    { 39u, prop::PROP_SKEW_Y,                   Plane::Scale,   3u, law::Tier::Frame,  Eval::Angle, Parse::Angle,  false, false, 0.0f,   -1.5f,      1.5f },
    { 40u, prop::PROP_ROTATE,                   Plane::Pose,    0u, law::Tier::Frame,  Eval::Angle, Parse::Angle,  false, false, 0.0f, -628.0f,    628.0f },
    { 41u, prop::PROP_TRANSLATE_X,              Plane::Pose,    1u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,-65536.0f,  65536.0f },
    { 42u, prop::PROP_TRANSLATE_Y,              Plane::Pose,    2u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,-65536.0f,  65536.0f },
    { 43u, prop::PROP_PERSPECTIVE,              Plane::Pose,    3u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,   65536.0f },
    { 44u, prop::PROP_BRIGHTNESS,               Plane::Grade,   0u, law::Tier::Frame,  Eval::Mul,   Parse::Ratio,  false, false, 1.0f,    0.0f,       8.0f },
    { 45u, prop::PROP_CONTRAST,                 Plane::Grade,   1u, law::Tier::Frame,  Eval::Mul,   Parse::Ratio,  false, false, 1.0f,    0.0f,       8.0f },
    { 46u, prop::PROP_SATURATE,                 Plane::Grade,   2u, law::Tier::Frame,  Eval::Mul,   Parse::Ratio,  false, false, 1.0f,    0.0f,       8.0f },
    { 47u, prop::PROP_OPACITY,                  Plane::Grade,   3u, law::Tier::Frame,  Eval::Mul,   Parse::Ratio,  false, false, 1.0f,    0.0f,       1.0f },
    { 48u, prop::PROP_BLUR,                     Plane::Filter,  0u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,     512.0f },
    { 49u, prop::PROP_HUE_ROTATE,               Plane::Filter,  1u, law::Tier::Frame,  Eval::Angle, Parse::Angle,  false, false, 0.0f,  -62.8f,      62.8f },
    { 50u, prop::PROP_GRAYSCALE,                Plane::Filter,  2u, law::Tier::Frame,  Eval::Lerp,  Parse::Ratio,  false, false, 0.0f,    0.0f,       1.0f },
    { 51u, prop::PROP_INVERT,                   Plane::Filter,  3u, law::Tier::Frame,  Eval::Lerp,  Parse::Ratio,  false, false, 0.0f,    0.0f,       1.0f },

    // Group 6: Timing & Curve (Tier 2 Frame)
    { 52u, prop::PROP_START,                    Plane::Time,    0u, law::Tier::Frame,  Eval::Step,  Parse::Number, false, false, 0.0f,    0.0f,       1e9f },
    { 53u, prop::PROP_END,                      Plane::Time,    1u, law::Tier::Frame,  Eval::Step,  Parse::Number, false, false, 0.0f,    0.0f,       1e9f },
    { 54u, prop::PROP_TRIM_START,               Plane::Time,    2u, law::Tier::Frame,  Eval::Step,  Parse::Number, false, false, 0.0f,    0.0f,       1e9f },
    { 55u, prop::PROP_DURATION,                 Plane::Time,    3u, law::Tier::Frame,  Eval::Step,  Parse::Number, false, false, 1.0f,    1.0f,       1e9f },
    { 56u, prop::PROP_SEPIA,                    Plane::Clip,    0u, law::Tier::Frame,  Eval::Lerp,  Parse::Ratio,  false, false, 0.0f,    0.0f,       1.0f },
    { 57u, prop::PROP_TEXT_INDENT,              Plane::Clip,    1u, law::Tier::Layout, Eval::Lerp,  Parse::Length, true,  true,  0.0f, -4096.0f,    4096.0f },
    { 58u, prop::PROP_OUTLINE_WIDTH,            Plane::Clip,    2u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,    1024.0f },
    { 59u, prop::PROP_STROKE_WIDTH,             Plane::Clip,    3u, law::Tier::Frame,  Eval::Lerp,  Parse::Length, false, false, 0.0f,    0.0f,    1024.0f },

    // Group 7: CSS Grid Placement Longhands (Tier 1 Layout -> Plane::Grid)
    { 60u, prop::PROP_GRID_COLUMN_START,        Plane::Grid,    0u, law::Tier::Layout, Eval::Step,  Parse::Number, false, true,  0.0f, -4096.0f,   4096.0f },
    { 61u, prop::PROP_GRID_COLUMN_END,          Plane::Grid,    1u, law::Tier::Layout, Eval::Step,  Parse::Number, false, true,  0.0f, -4096.0f,   4096.0f },
    { 62u, prop::PROP_GRID_ROW_START,           Plane::Grid,    2u, law::Tier::Layout, Eval::Step,  Parse::Number, false, true,  0.0f, -4096.0f,   4096.0f },
    { 63u, prop::PROP_GRID_ROW_END,             Plane::Grid,    3u, law::Tier::Layout, Eval::Step,  Parse::Number, false, true,  0.0f, -4096.0f,   4096.0f },
};

inline constexpr usize kLawCount = sizeof(kLaws) / sizeof(kLaws[0]);
inline constexpr u16   kNoLaw    = 0xFFFFu;

// O(1) Compile-Time Reverse Map: prop::Key -> index into css::kLaws (0 duplicate lookups!)
consteval MultiArray<u16, prop::STANDARD_PROP_COUNT> build_law_map() noexcept {
    MultiArray<u16, prop::STANDARD_PROP_COUNT> map{};
    for (u32 i = 0u; i < prop::STANDARD_PROP_COUNT; ++i) map[i] = kNoLaw;
    for (usize i = 0u; i < kLawCount; ++i) {
        map[static_cast<u32>(kLaws[i].propId)] = static_cast<u16>(i);
    }
    return map;
}
inline constexpr MultiArray<u16, prop::STANDARD_PROP_COUNT> kLawOfProp = build_law_map();

consteval bool validate_laws() noexcept {
    bool seen[prop::STANDARD_PROP_COUNT]{};
    for (usize i = 0u; i < kLawCount; ++i) {
        const Law& l = kLaws[i];
        if (l.id != static_cast<u16>(i)) return false;
        const u32 pid = static_cast<u32>(l.propId);
        if (pid >= prop::STANDARD_PROP_COUNT) return false;
        if (seen[pid]) return false;
        seen[pid] = true;
        if (l.lane >= 4u) return false;
        if (static_cast<u8>(l.plane) >= static_cast<u8>(Plane::Count)) return false;
        if (l.minVal > l.defaultVal || l.defaultVal > l.maxVal) return false;
        const bool schemaInh = (prop::kSchemas[pid].flags & prop::PROP_FLAG_INHERITABLE) != 0u;
        if (l.inherits != schemaInh) return false;
    }
    return true;
}
static_assert(validate_laws(), "css::kLaws must align 1:1 with prop::kSchemas at compile time");

// Zero-size compile-time Law Binding satisfying C++20 `law::Spec`
template <u16 LawIdx>
struct Bind {
    static_assert(LawIdx < kLawCount, "LawIdx out of css::kLaws range");
    static constexpr law::Tier kTier   = kLaws[LawIdx].tier;
    static constexpr u8        kPlane  = static_cast<u8>(kLaws[LawIdx].plane);
    static constexpr u8        kLane   = kLaws[LawIdx].lane;
    static constexpr u8        kImpact = kLaws[LawIdx].invalidatesLayout ? 1u : 2u;
    static constexpr Eval      kEval   = kLaws[LawIdx].eval;
};
static_assert(law::Spec<Bind<0u>>);   // padding-top (Layout)
static_assert(law::Spec<Bind<28u>>);  // border-top-left-radius (Frame)
static_assert(law::Spec<Bind<32u>>);  // border-top-width (Frame)
static_assert(law::Spec<Bind<44u>>);  // brightness (Frame Mul)
static_assert(law::Spec<Bind<52u>>);  // startMs (Frame Time)

// Compile-time Monomorphized Evaluator (Zero Hot-Path Switch)
template <Eval Mode>
[[nodiscard]] [[gnu::always_inline]] inline float eval_scalar(float a, float b, float t) noexcept {
    if constexpr (Mode == Eval::Step) {
        return (t < 1.0f) ? a : b;
    } else if constexpr (Mode == Eval::Lerp) {
        return a + (b - a) * t;
    } else if constexpr (Mode == Eval::Mul) {
        return a * b;
    } else if constexpr (Mode == Eval::Angle) {
        constexpr float kTwoPi = 6.28318530717958647692f;
        constexpr float kPi    = 3.14159265358979323846f;
        float d = std::fmod(b - a + kPi, kTwoPi);
        if (d < 0.0f) d += kTwoPi;
        return a + (d - kPi) * t;
    } else {
        return a + (b - a) * t;
    }
}

// ============================================================================
// 2. 3-TIER FREQUENCY-PARTITIONED SoA PLANES (`css::Planes<Capacity>`)
// ============================================================================
template <u32 Capacity = limits::Timeline::MAX_HIER_SLOTS>
struct alignas(64) Planes {
    static_assert((Capacity % 64u) == 0u && Capacity >= 64u, "css::Planes Capacity must be a multiple of 64");
    static constexpr u32 kCapacity = Capacity;

    // Unified Hierarchical Bitboards (SSOT = DefaultSlotMask, 144B total instead of 1,728B duplicate!)
    DefaultSlotMask active{};
    DefaultSlotMask layoutDirty{};
    DefaultSlotMask frameDirty{};

    // Tier 0: Static (0 B/frame hot traffic)
    law::Slab<Vec4u, law::Tier::Static, Capacity> meta{};
    law::Slab<Vec4u, law::Tier::Static, Capacity> paint{};
    law::Slab<Vec4u, law::Tier::Static, Capacity> ui{};

    // Tier 1: Layout (recomputed ONLY when layoutDirty bit is set)
    law::Slab<Vec4f, law::Tier::Layout, Capacity> padding{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> margin{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> inset{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> clamp{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> flex{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> basis{};
    law::Slab<Vec4i, law::Tier::Layout, Capacity> grid{};
    law::Slab<Vec4f, law::Tier::Layout, Capacity> typo{};
    law::Slab<Vec4u, law::Tier::Layout, Capacity> flags{};

    // Tier 2: Frame (60-240 FPS hot animated SoA Vec4f lanes)
    law::Slab<Vec4f, law::Tier::Frame, Capacity> rect{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> scale{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> pose{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> radius{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> border{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> clip{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> grade{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> filter{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> time{};
    law::Slab<Vec4f, law::Tier::Frame, Capacity> curve{};

    u32 count = 0u;
    u32 cap_ = 0u;
    u32 allocMask_ = 0u; // Bit p = Plane p is allocated to cap_ (on-demand zero-waste slab allocation!)
    MultiArray<void*, static_cast<usize>(Plane::Count)> ptrs_{};

    struct PlaneOp {
        void (*ensure)(Planes& self) noexcept;
        void (*reset_slot)(Planes& self, u32 slot) noexcept;
    };

    template <Plane P>
    static consteval auto plane_default() noexcept {
        if constexpr (P == Plane::Meta)       return Vec4u{ 0u, 400u, 0u, 0u };
        else if constexpr (P == Plane::Paint) return Vec4u{ 0u, 0xFFFFFFFFu, 0u, 0u };
        else if constexpr (P == Plane::Ui)    return Vec4u{ 0u, 0u, 0u, INVALID_U32 };
        else if constexpr (P == Plane::Clamp) return Vec4f{ 0.0f, 65536.0f, 0.0f, 65536.0f };
        else if constexpr (P == Plane::Flex)  return Vec4f{ 0.0f, 0.0f, 0.0f, 1.0f };
        else if constexpr (P == Plane::Basis) return Vec4f{ -1.0f, 0.0f, 0.0f, 0.0f };
        else if constexpr (P == Plane::Typo)  return Vec4f{ 48.0f, 1.2f, 0.0f, 0.0f };
        else if constexpr (P == Plane::Scale) return Vec4f{ 1.0f, 1.0f, 0.0f, 0.0f };
        else if constexpr (P == Plane::Grade) return Vec4f{ 1.0f, 1.0f, 1.0f, 1.0f };
        else if constexpr (P == Plane::Time)  return Vec4f{ 0.0f, 0.0f, 0.0f, 1.0f };
        else if constexpr (P == Plane::Curve) return Vec4f{ 0.25f, 0.1f, 0.25f, 1.0f };
        else if constexpr (P == Plane::Grid)  return Vec4i{ 0, 0, 0, 0 };
        else if constexpr (P == Plane::Flags) return Vec4u{ 0u, 0u, 0u, 0u };
        else                                  return Vec4f{ 0.0f, 0.0f, 0.0f, 0.0f };
    }

    template <auto MemberPtr, Plane Pid, bool ZeroDefault>
    static consteval PlaneOp make_plane_op() noexcept {
        constexpr u8 kIdx = static_cast<u8>(Pid);
        return PlaneOp{
            [](Planes& self) noexcept {
                auto& slab = self.*MemberPtr;
                if constexpr (ZeroDefault) {
                    if (slab.allocated < self.cap_) slab.ensure_allocated(self.cap_);
                } else {
                    const u32 prev = slab.allocated;
                    if (prev < self.cap_) {
                        slab.ensure_allocated(self.cap_);
                        constexpr auto kDef = plane_default<Pid>();
                        for (u32 i = prev; i < slab.allocated; ++i) slab[i] = kDef;
                    }
                }
                self.ptrs_[kIdx] = slab.data();
            },
            [](Planes& self, u32 slot) noexcept {
                (self.*MemberPtr)[slot] = plane_default<Pid>();
            }
        };
    }

    static constexpr MultiArray<PlaneOp, static_cast<usize>(Plane::Count)> kPlaneOps = {{
        make_plane_op<&Planes::meta,    Plane::Meta,    false>(),
        make_plane_op<&Planes::paint,   Plane::Paint,   false>(),
        make_plane_op<&Planes::ui,      Plane::Ui,      false>(),
        make_plane_op<&Planes::padding, Plane::Padding, true>(),
        make_plane_op<&Planes::margin,  Plane::Margin,  true>(),
        make_plane_op<&Planes::inset,   Plane::Inset,   true>(),
        make_plane_op<&Planes::clamp,   Plane::Clamp,   false>(),
        make_plane_op<&Planes::flex,    Plane::Flex,    false>(),
        make_plane_op<&Planes::basis,   Plane::Basis,   false>(),
        make_plane_op<&Planes::grid,    Plane::Grid,    true>(),
        make_plane_op<&Planes::typo,    Plane::Typo,    false>(),
        make_plane_op<&Planes::flags,   Plane::Flags,   true>(),
        make_plane_op<&Planes::rect,    Plane::Rect,    true>(),
        make_plane_op<&Planes::scale,   Plane::Scale,   false>(),
        make_plane_op<&Planes::pose,    Plane::Pose,    true>(),
        make_plane_op<&Planes::radius,  Plane::Radius,  true>(),
        make_plane_op<&Planes::border,  Plane::Border,  true>(),
        make_plane_op<&Planes::clip,    Plane::Clip,    true>(),
        make_plane_op<&Planes::grade,   Plane::Grade,   false>(),
        make_plane_op<&Planes::filter,  Plane::Filter,  true>(),
        make_plane_op<&Planes::time,    Plane::Time,    false>(),
        make_plane_op<&Planes::curve,   Plane::Curve,   false>()
    }};

    inline void ensure_plane(Plane pid, u32 minCount = 0u) noexcept {
        const u8 idx = static_cast<u8>(pid);
        if (idx >= static_cast<u8>(Plane::Count)) return;
        const u32 wantReq = (minCount > cap_) ? minCount : ((cap_ > 0u) ? cap_ : 16u);
        const u32 want = std::min(Capacity, (wantReq + 15u) & ~15u);
        if (want > cap_) cap_ = want;
        kPlaneOps[idx].ensure(*this);
        allocMask_ |= (1u << idx);
    }

    inline void ensure_capacity(u32 minCount) noexcept {
        if (minCount == 0u) return;
        const u32 want = std::min(Capacity, (minCount + 15u) & ~15u);
        const bool grew = (want > cap_);
        if (grew) cap_ = want;
        // Core always-active planes: Rect & Time (2 slabs = 128KB @ 4096 instead of 22 slabs = 1.44MB!)
        constexpr u32 kCoreMask = (1u << static_cast<u8>(Plane::Rect)) | (1u << static_cast<u8>(Plane::Time));
        u32 todo = grew ? (allocMask_ | kCoreMask) : (kCoreMask & ~allocMask_);
        while (todo != 0u) {
            const u32 p = static_cast<u32>(__builtin_ctz(todo));
            todo &= (todo - 1u);
            ensure_plane(static_cast<Plane>(p), cap_);
        }
    }

    inline void reset() noexcept {
        active.clear();
        layoutDirty.clear();
        frameDirty.clear();
        count = 0u;
    }

    inline void reset_slot(u32 slot) noexcept {
        ensure_capacity(slot + 1u);
        // Reset ONLY planes currently allocated in allocMask_ (11x less write traffic on large projects!)
        u32 m = allocMask_;
        while (m != 0u) {
            const u32 p = static_cast<u32>(__builtin_ctz(m));
            m &= (m - 1u);
            kPlaneOps[p].reset_slot(*this, slot);
        }
        active.set_bit(slot);
        layoutDirty.set_bit(slot);
        frameDirty.set_bit(slot);
        if (slot + 1u > count) count = slot + 1u;
    }

    using ParseFn = bool (*)(StringSpan, double, double, double, double&) noexcept;
    static constexpr MultiArray<ParseFn, 4u> kParseOps = {{
        // Parse::Number
        [](StringSpan sp, double, double, double, double& v) noexcept -> bool {
            v = parse_leading_number(sp, v);
            return true;
        },
        // Parse::Length
        [](StringSpan sp, double refDim, double stageW, double stageH, double& v) noexcept -> bool {
            return parse_length(sp, refDim, stageW, stageH, 16.0, v, v);
        },
        // Parse::Ratio
        [](StringSpan sp, double, double, double, double& v) noexcept -> bool {
            double num = v;
            u32 c = 0u;
            const StringSpan tr = trim_span(sp);
            if (!parse_css_number_prefix(tr, num, &c)) return false;
            const StringSpan u = trim_span(StringSpan{tr.data + c, tr.length - c});
            if (!u.empty() && u.data[0] == '%') num *= 0.01;
            v = num;
            return true;
        },
        // Parse::Angle
        [](StringSpan sp, double, double, double, double& v) noexcept -> bool {
            return parse_angle_rad(sp, v);
        }
    }};

    // ------------------------------------------------------------------------
    // 3. DECLARATIVE BAG -> PLANES SYNCHRONIZER (0 HARDCODE, 0 SWITCH, O(popcount)!)
    //    Populates every registered CSS law directly from prop::Bag into SoA lanes!
    // ------------------------------------------------------------------------
    inline void sync_from_bag(
        u32 slot,
        const prop::Bag& bag,
        float x0, float y0, float w, float h,
        float stageW, float stageH,
        float startMs, float endMs
    ) noexcept {
        if (slot >= Capacity) return;
        reset_slot(slot);
        rect[slot] = Vec4f{ x0, y0, x0 + w, y0 + h };
        time[slot] = Vec4f{ startMs, endMs, 0.0f, std::max(1.0f, endMs - startMs) };

        const double refDim = std::min(static_cast<double>(w), static_cast<double>(h));
        auto syncBoxShorthand = [&](prop::Key shortP, const prop::Key sideP[4], Plane targetPlane, float minV, float maxV) noexcept {
            if (!bag.has(shortP)) return;
            const u16 sPrec = bag.precedence(shortP);
            StringSpan toks[4]{};
            const u32 tc = box::split_css_shorthand_tokens(bag.span(shortP), toks);
            if (tc == 0u) return;
            if ((allocMask_ & (1u << static_cast<u8>(targetPlane))) == 0u) [[unlikely]] {
                ensure_plane(targetPlane, slot + 1u);
            }
            auto* planeArr = static_cast<Vec4f*>(ptrs_[static_cast<u8>(targetPlane)]);
            for (u32 side = 0u; side < 4u; ++side) {
                if (bag.has(sideP[side]) && bag.precedence(sideP[side]) >= sPrec) continue;
                const StringSpan tk = toks[box::kShorthandSideMap[tc - 1u][side]];
                if (span_equals_icase_n(tk, "auto", 4u)) continue;
                double v = 0.0;
                if (parse_length(tk, static_cast<double>(w), static_cast<double>(stageW), static_cast<double>(stageH), 16.0, v, v)) {
                    planeArr[slot].data()[side] = std::clamp(static_cast<float>(v), minV, maxV);
                }
            }
            layoutDirty.set_bit(slot);
        };
        static constexpr prop::Key kPadSides[4] = {
            prop::PROP_PADDING_TOP, prop::PROP_PADDING_RIGHT, prop::PROP_PADDING_BOTTOM, prop::PROP_PADDING_LEFT
        };
        static constexpr prop::Key kMarSides[4] = {
            prop::PROP_MARGIN_TOP, prop::PROP_MARGIN_RIGHT, prop::PROP_MARGIN_BOTTOM, prop::PROP_MARGIN_LEFT
        };
        syncBoxShorthand(prop::PROP_PADDING, kPadSides, Plane::Padding, 0.0f, 16384.0f);
        syncBoxShorthand(prop::PROP_MARGIN,  kMarSides, Plane::Margin, -16384.0f, 16384.0f);

        bag.found.for_each_active([&](u32 pid) noexcept {
            const u16 lawIdx = kLawOfProp[pid];
            if (lawIdx == kNoLaw) return;
            const Law& l = kLaws[lawIdx];
            const StringSpan sp = bag.span(pid);
            double v = static_cast<double>(l.defaultVal);
            if (!kParseOps[static_cast<u8>(l.parse)](sp, refDim, static_cast<double>(stageW), static_cast<double>(stageH), v)) return;
            const float clamped = std::clamp(static_cast<float>(v), l.minVal, l.maxVal);
            if ((allocMask_ & (1u << static_cast<u8>(l.plane))) == 0u) [[unlikely]] {
                ensure_plane(l.plane, slot + 1u);
            }
            auto* planeArr = static_cast<Vec4f*>(ptrs_[static_cast<u8>(l.plane)]);
            planeArr[slot].data()[l.lane] = clamped;
            if (l.tier == law::Tier::Layout) layoutDirty.set_bit(slot);
            else if (l.tier == law::Tier::Frame) frameDirty.set_bit(slot);
        });
    }

    // ------------------------------------------------------------------------
    // 4. PHYSICAL WASM SIMD128 VECTORIZED PLANE KERNELS
    // ------------------------------------------------------------------------
    [[gnu::always_inline]] static inline void clamp_radius_node(Vec4f& rad, float w, float h) noexcept {
        const float topSum   = rad.x + rad.y;
        const float botSum   = rad.z + rad.w;
        const float leftSum  = rad.x + rad.w;
        const float rightSum = rad.y + rad.z;
        float f = 1.0f;
        if (topSum   > w && topSum   > 1e-5f) f = std::min(f, w / topSum);
        if (botSum   > w && botSum   > 1e-5f) f = std::min(f, w / botSum);
        if (leftSum  > h && leftSum  > 1e-5f) f = std::min(f, h / leftSum);
        if (rightSum > h && rightSum > 1e-5f) f = std::min(f, h / rightSum);
#if defined(__wasm_simd128__)
        v128_t vR = wasm_v128_load(rad.data());
        v128_t vZero = wasm_f32x4_splat(0.0f);
        v128_t vF = wasm_f32x4_splat(f);
        wasm_v128_store(rad.data(), wasm_f32x4_mul(wasm_f32x4_max(vR, vZero), vF));
#else
        rad.x = std::max(rad.x, 0.0f) * f;
        rad.y = std::max(rad.y, 0.0f) * f;
        rad.z = std::max(rad.z, 0.0f) * f;
        rad.w = std::max(rad.w, 0.0f) * f;
#endif
    }

    [[gnu::always_inline]] static inline Vec4f compose_grade_simd(const Vec4f& parentG, const Vec4f& childG) noexcept {
        Vec4f out;
#if defined(__wasm_simd128__)
        v128_t a = wasm_v128_load(parentG.data());
        v128_t b = wasm_v128_load(childG.data());
        v128_t zero = wasm_f32x4_splat(0.0f);
        v128_t res = wasm_f32x4_max(wasm_f32x4_mul(a, b), zero);
        wasm_v128_store(out.data(), res);
#else
        out.x = std::max(0.0f, parentG.x * childG.x);
        out.y = std::max(0.0f, parentG.y * childG.y);
        out.z = std::max(0.0f, parentG.z * childG.z);
        out.w = std::max(0.0f, parentG.w * childG.w);
#endif
        return out;
    }

    inline void apply_layout_clamps() noexcept {
        if (!layoutDirty.any()) return;
        const bool hasClamp  = (allocMask_ & (1u << static_cast<u8>(Plane::Clamp))) != 0u;
        const bool hasRadius = (allocMask_ & (1u << static_cast<u8>(Plane::Radius))) != 0u;
        if (!hasClamp && !hasRadius) {
            layoutDirty.clear();
            return;
        }
        if (hasClamp) {
            law::dispatch<law::Tier::Layout>(
                layoutDirty, clamp,
                [&](auto& clampPlane, u32 idx) noexcept {
                    const Vec4f cl = clampPlane[idx]; // [minW, maxW, minH, maxH]
                    Vec4f r = rect[idx];              // [x0, y0, x1, y1]
                    const float clampedW = std::clamp(r.z - r.x, cl.x, cl.y);
                    const float clampedH = std::clamp(r.w - r.y, cl.z, cl.w);
                    r.z = r.x + clampedW;
                    r.w = r.y + clampedH;
                    rect[idx] = r;
                    if (hasRadius) clamp_radius_node(radius[idx], clampedW, clampedH);
                    frameDirty.set_bit(idx);
                }
            );
        } else {
            layoutDirty.for_each_active([&](u32 idx) noexcept {
                const Vec4f r = rect[idx];
                clamp_radius_node(radius[idx], std::max(0.0f, r.z - r.x), std::max(0.0f, r.w - r.y));
                frameDirty.set_bit(idx);
            });
        }
        layoutDirty.clear();
    }

    inline u32 eval_time_slice_simd(law::Slice sl, float nowMs, float* outProgress) const noexcept {
        const u32 lim = std::min(sl.end, count);
        if (sl.begin >= lim || !outProgress) return 0u;
        const Vec4f* const tw = time.data();
        u32 activeCount = 0u;
        u32 i = sl.begin;
#if defined(__wasm_simd128__)
        const v128_t vNow  = wasm_f32x4_splat(nowMs);
        const v128_t vZero = wasm_f32x4_splat(0.0f);
        const v128_t vOne  = wasm_f32x4_splat(1.0f);
        const v128_t vEps  = wasm_f32x4_splat(1e-4f);
        for (; i + 4u <= lim; i += 4u) {
            if (i + 8u < lim) [[likely]] __builtin_prefetch(&tw[i + 8u], 0, 1);
            const v128_t r0 = wasm_v128_load(tw[i + 0u].data());
            const v128_t r1 = wasm_v128_load(tw[i + 1u].data());
            const v128_t r2 = wasm_v128_load(tw[i + 2u].data());
            const v128_t r3 = wasm_v128_load(tw[i + 3u].data());
            const v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
            const v128_t t1 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
            const v128_t t2 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
            const v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
            const v128_t vStart = wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5);
            const v128_t vDelay = wasm_i32x4_shuffle(t2, t3, 0, 1, 4, 5);
            const v128_t vDur   = wasm_f32x4_max(wasm_i32x4_shuffle(t2, t3, 2, 3, 6, 7), vEps);
            const v128_t vElap  = wasm_f32x4_sub(vNow, wasm_f32x4_add(vStart, vDelay));
            const v128_t vProg  = wasm_f32x4_min(wasm_f32x4_max(wasm_f32x4_div(vElap, vDur), vZero), vOne);
            wasm_v128_store(outProgress + i, vProg);
            const v128_t vGt0   = wasm_f32x4_gt(vProg, vZero);
            activeCount += static_cast<u32>(__builtin_popcount(static_cast<unsigned>(wasm_i32x4_bitmask(vGt0))));
        }
#endif
        for (; i < lim; ++i) {
            const float dur = std::max(tw[i].w, 1e-4f);
            const float p = std::clamp((nowMs - (tw[i].x + tw[i].z)) / dur, 0.0f, 1.0f);
            outProgress[i] = p;
            if (p > 0.0f) ++activeCount;
        }
        return activeCount;
    }

    inline u32 eval_time_windows_simd(float nowMs, float* outProgress, u32 n) const noexcept {
        return eval_time_slice_simd(law::Slice{ 0u, std::min(n, count) }, nowMs, outProgress);
    }

    inline u32 eval_time_slice_simd(
        u32 workerIdx, u32 workerCount, float nowMs, float* outProgress, u32 n
    ) const noexcept {
        return eval_time_slice_simd(law::Slice::partition(std::min(n, count), workerIdx, workerCount), nowMs, outProgress);
    }

    [[nodiscard]] inline void* plane_ptr(Plane pid) noexcept {
        if ((allocMask_ & (1u << static_cast<u8>(pid))) == 0u) [[unlikely]] {
            ensure_plane(pid, std::max(cap_, count));
        }
        return ptrs_[static_cast<u8>(pid)];
    }
};

static_assert(law::Plane<law::Slab<Vec4f, law::Tier::Frame,  4096u>>);
static_assert(law::Plane<law::Slab<Vec4f, law::Tier::Layout, 4096u>>);
static_assert(law::Plane<law::Slab<Vec4u, law::Tier::Static, 4096u>>);
static_assert(alignof(Planes<4096u>) == 64u);

} // namespace css
} // namespace stockcut
