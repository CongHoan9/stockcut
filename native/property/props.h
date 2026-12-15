// ============================================================================
// native/property/props.h
// Unified CSS Schema, Logical Shorthand Law & Custom-Property Cascade Bag
// ----------------------------------------------------------------------------
// 1. kSchemas is the SINGLE declarative registry for all canonical CSS properties:
//    - Auto-generates O(1) FNV-1a compile-time lookup table kTable.
//    - Auto-projects Masks -> Block / Surface registers & bits (0 manual if chains).
//    - Auto-drives generic scalar/color keyframe compilation.
// 2. Factored Root x Axis/LaneMask Algebra (Axiom E1, kAxisFamilies[]) decouples
//    directional/axis keys (padding-x/y/t/r/b/l/inline/block, px/py, margin-*,
//    inset-*, border-*, radius-tl/tr/br/bl/t/b/l/r, gap-x/y, scale-x/y, etc.)
//    at parse time with ZERO Cartesian enum bloat (replaces PairRule!).
// 3. CSS Custom Properties (--var & nested var(--name, fallback)) live in
//    prop::Bag with exact CSS Cascade precedence (!important / origin / order).
// ============================================================================
#pragma once
#include "types.h"
#include "memory.h"
#include "core/hash.h"
#include "core/mask.h"
#include "core/parse.h"
#include "box.h"
#include "text.h"
#include "surface.h"
#include <array>
#include <utility>

namespace stockcut {
namespace prop {

using Id = u32;
constexpr Id  INVALID_PROPERTY_ID       = INVALID_U32;
constexpr u32 MAX_REGISTERED_PROPERTIES = 256;
constexpr u32 PROPERTY_NAME_MAX_LEN     = 64;

// Zero-Translation Anonymous Address Bands:
//   Band 0 (  0.. 23): 1:1 physical identity with Block<24,1>::reg[0..23]
//   Band 1 ( 24.. 36): 1:1 physical identity with Surface::reg[0..12]
//   Band 2+( 37..181): Compound / shorthand / layout / SVG / mask / grading / logical
inline constexpr u32 kSurfPropBase = 24u;

enum Key : Id {
    // Band 0 (0..23): Direct Physical Block<24,1>::reg[0..23] Identity Addresses
    PROP_LEFT               = 0,  // reg::X0
    PROP_TOP                = 1,  // reg::Y0
    PROP_WIDTH              = 2,  // reg::X1
    PROP_HEIGHT             = 3,  // reg::Y1
    PROP_ROTATE             = 4,  // reg::ROTATE_DEG
    PROP_SCALE              = 5,  // reg::SCALE_X
    PROP_OPACITY            = 6,  // reg::OPACITY
    PROP_ORIGIN_X           = 7,  // reg::ANCHOR_X
    PROP_ORIGIN_Y           = 8,  // reg::ANCHOR_Y
    PROP_FONT_SIZE          = 9,  // text_reg::FONT_SIZE
    PROP_LINE_HEIGHT        = 10, // text_reg::LINE_HEIGHT
    PROP_LETTER_SPACING     = 11, // text_reg::LETTER_SPACING
    PROP_STROKE_WIDTH       = 12, // reg::STROKE_WIDTH
    PROP_BLUR               = 13, // text_reg::SHADOW_BLUR
    PROP_TEXT_SHADOW        = 14, // text_reg::SHADOW_OFFSET_X/Y
    PROP_CONTENT            = 15, // Meta (text content)
    PROP_COLOR              = 16, // reg::COLOR
    PROP_STROKE_COLOR       = 17, // reg::STROKE_COLOR
    PROP_BACKGROUND_COLOR   = 18, // reg::BG_COLOR
    PROP_FONT_FAMILY        = 19, // text_reg::FONT_HASH | RESOLVED_FONT_ID
    PROP_FONT_WEIGHT        = 20, // text_reg::FONT_WEIGHT
    PROP_WORD_GAP           = 21, // text_reg::WORD_GAP (also word-spacing)
    PROP_FLOW_WEIGHT        = 22, // text_reg::FLOW_WEIGHT
    PROP_FILTER             = 23, // text_reg::RESOLVED_FONT_ID

    // Band 1 (24..36): Direct Physical Surface::reg[0..12] Identity Addresses
    PROP_BORDER_TOP_LEFT_RADIUS     = 24, // surf::reg::RADIUS_TL (0)
    PROP_BORDER_TOP_RIGHT_RADIUS    = 25, // surf::reg::RADIUS_TR (1)
    PROP_BORDER_BOTTOM_RIGHT_RADIUS = 26, // surf::reg::RADIUS_BR (2)
    PROP_BORDER_BOTTOM_LEFT_RADIUS  = 27, // surf::reg::RADIUS_BL (3)
    PROP_BORDER_WIDTH               = 28, // surf::reg::BORDER_WIDTH (4)
    PROP_SHADOW_BLUR                = 29, // surf::reg::SHADOW_BLUR (5)
    PROP_SHADOW_OFFSET_X            = 30, // surf::reg::SHADOW_OFF_X (6)
    PROP_SHADOW_OFFSET_Y            = 31, // surf::reg::SHADOW_OFF_Y (7)
    PROP_BOX_SHADOW                 = 32, // surf::reg::SHADOW_SPREAD (8, compound)
    PROP_OBJECT_FIT                 = 33, // surf::reg::OBJ_POS_X (9, compound)
    PROP_OBJECT_POSITION            = 34, // surf::reg::OBJ_POS_Y (10, compound)
    PROP_BORDER_COLOR               = 35, // surf::reg::BORDER_COLOR (11)
    PROP_SHADOW_COLOR               = 36, // surf::reg::SHADOW_COLOR (12)

    // Band 2 (37..47): Compound Transform, Surface Shorthands & Masking
    PROP_TRANSFORM          = 37,
    PROP_BACKGROUND         = 38,
    PROP_TEXT_ALIGN         = 39,
    PROP_TEXT_OVERFLOW      = 40,
    PROP_BORDER             = 41,
    PROP_BORDER_RADIUS      = 42,
    PROP_BORDER_STYLE       = 43,
    PROP_CLIP_PATH          = 44,
    PROP_MASK_IMAGE         = 45,
    PROP_BLEND_MODE         = 46,
    PROP_TRANSFORM_ORIGIN   = 47,

    // Band 3 (48..63): Dynamics, Audio, Timing & Metadata
    PROP_SPIN_SPEED         = 48,
    PROP_VOLUME             = 49,
    PROP_Z_INDEX            = 50,
    PROP_BASS_ACTIVE        = 51,
    PROP_TRIM_START         = 52,
    PROP_TIER               = 53,
    PROP_FLAGS              = 54,
    PROP_PLAYBACK_RATE      = 55,
    PROP_START              = 56,
    PROP_END                = 57,
    PROP_DURATION           = 58,
    PROP_CLASS_NAME         = 59,
    PROP_SRC                = 60,
    PROP_TYPE               = 61,
    PROP_EFFECT             = 62,
    PROP_MUTED              = 63,

    // Band 4 (64..78): Layout Core, Overflow & Typography Ext
    PROP_TRANSLATE          = 64,
    PROP_FONT_STYLE         = 65,
    PROP_TEXT_TRANSFORM     = 66,
    PROP_WHITE_SPACE        = 67,
    PROP_ANIMATION          = 68,
    PROP_PADDING            = 69,
    PROP_MARGIN             = 70,
    PROP_DISPLAY            = 71,
    PROP_FLEX_DIRECTION     = 72,
    PROP_GAP                = 73,
    PROP_COLUMN_GAP         = 74,
    PROP_ROW_GAP            = 75,
    PROP_GRID_TEMPLATE_COLS = 76,
    PROP_GRID_TEMPLATE_ROWS = 77,
    PROP_OVERFLOW           = 78,

    // Band 5 (79..87): Vector Graphics & SVG Path
    PROP_PATH_DATA          = 79,
    PROP_FILL               = 80,
    PROP_FILL_RULE          = 81,
    PROP_STROKE             = 82,
    PROP_STROKE_LINECAP     = 83,
    PROP_STROKE_LINEJOIN    = 84,
    PROP_STROKE_MITERLIMIT  = 85,
    PROP_STROKE_DASHARRAY   = 86,
    PROP_STROKE_DASHOFFSET  = 87,

    // Band 6 (88..105): Positioning, Box Model & Sizing
    PROP_POSITION           = 88,
    PROP_RIGHT              = 89,
    PROP_BOTTOM             = 90,
    PROP_INSET              = 91,
    PROP_BOX_SIZING         = 92,
    PROP_MIN_WIDTH          = 93,
    PROP_MAX_WIDTH          = 94,
    PROP_MIN_HEIGHT         = 95,
    PROP_MAX_HEIGHT         = 96,
    PROP_ASPECT_RATIO       = 97,
    PROP_MARGIN_TOP         = 98,
    PROP_MARGIN_RIGHT       = 99,
    PROP_MARGIN_BOTTOM      = 100,
    PROP_MARGIN_LEFT        = 101,
    PROP_PADDING_TOP        = 102,
    PROP_PADDING_RIGHT      = 103,
    PROP_PADDING_BOTTOM     = 104,
    PROP_PADDING_LEFT       = 105,

    // Band 7 (106..127): Flexbox & Grid Container/Child
    PROP_FLEX_WRAP          = 106,
    PROP_FLEX_FLOW          = 107,
    PROP_FLEX               = 108,
    PROP_FLEX_GROW          = 109,
    PROP_FLEX_SHRINK        = 110,
    PROP_FLEX_BASIS         = 111,
    PROP_ORDER              = 112,
    PROP_JUSTIFY_CONTENT    = 113,
    PROP_ALIGN_ITEMS        = 114,
    PROP_ALIGN_CONTENT      = 115,
    PROP_ALIGN_SELF         = 116,
    PROP_JUSTIFY_ITEMS      = 117,
    PROP_JUSTIFY_SELF       = 118,
    PROP_PLACE_ITEMS        = 119,
    PROP_PLACE_CONTENT      = 120,
    PROP_PLACE_SELF         = 121,
    PROP_GRID_AUTO_FLOW     = 122,
    PROP_GRID_AUTO_COLS     = 123,
    PROP_GRID_AUTO_ROWS     = 124,
    PROP_GRID_COLUMN        = 125,
    PROP_GRID_ROW           = 126,
    PROP_GRID_AREA          = 127,

    // Band 8 (128..139): Visibility, Transform Splits, Text Decoration & Mask Ext
    PROP_VISIBILITY          = 128,
    PROP_BACKGROUND_SIZE     = 129,
    PROP_BACKGROUND_POSITION = 130,
    PROP_SCALE_X             = 131,
    PROP_SCALE_Y             = 132,
    PROP_TRANSLATE_X         = 133,
    PROP_TRANSLATE_Y         = 134,
    PROP_TEXT_DECORATION     = 135,
    PROP_MASK_MODE           = 136,
    PROP_MASK_SIZE           = 137,
    PROP_MASK_POSITION       = 138,
    PROP_MASK_REPEAT         = 139,

    // Band 9 (140..186): Color Grading, Border Sides, Outline, Text, 3D, Grid, Path & Boolean Composite
    PROP_BRIGHTNESS          = 140,
    PROP_CONTRAST            = 141,
    PROP_SATURATE            = 142,
    PROP_GRAYSCALE           = 143,
    PROP_SEPIA               = 144,
    PROP_INVERT              = 145,
    PROP_HUE_ROTATE          = 146,
    PROP_BACKDROP_FILTER     = 147,
    PROP_BORDER_TOP          = 148,
    PROP_BORDER_RIGHT        = 149,
    PROP_BORDER_BOTTOM       = 150,
    PROP_BORDER_LEFT         = 151,
    PROP_BORDER_TOP_WIDTH    = 152,
    PROP_BORDER_RIGHT_WIDTH  = 153,
    PROP_BORDER_BOTTOM_WIDTH = 154,
    PROP_BORDER_LEFT_WIDTH   = 155,
    PROP_OUTLINE             = 156,
    PROP_OUTLINE_WIDTH       = 157,
    PROP_OUTLINE_STYLE       = 158,
    PROP_OUTLINE_COLOR       = 159,
    PROP_OUTLINE_OFFSET      = 160,
    PROP_TEXT_STROKE         = 161,
    PROP_TEXT_INDENT         = 162,
    PROP_TEXT_DECORATION_COLOR = 163,
    PROP_WRITING_MODE        = 164,
    PROP_DIRECTION           = 165,
    PROP_SKEW_X              = 166,
    PROP_SKEW_Y              = 167,
    PROP_PERSPECTIVE         = 168,
    PROP_ISOLATION           = 169,
    PROP_OVERFLOW_X          = 170,
    PROP_OVERFLOW_Y          = 171,
    PROP_BACKGROUND_IMAGE    = 172,
    PROP_BACKGROUND_REPEAT   = 173,
    PROP_BACKGROUND_CLIP     = 174,
    PROP_POINTER_EVENTS      = 175,
    PROP_GRID_COLUMN_START   = 176,
    PROP_GRID_COLUMN_END     = 177,
    PROP_GRID_ROW_START      = 178,
    PROP_GRID_ROW_END        = 179,
    PROP_GRID_TEMPLATE       = 180,
    PROP_GRID_TEMPLATE_AREAS = 181,
    PROP_TEXT_PATH           = 182,
    PROP_START_OFFSET        = 183,
    PROP_TEXT_ANCHOR         = 184,
    PROP_PATH_SIDE           = 185,
    PROP_COMPOSITE           = 186,

    STANDARD_PROP_COUNT      = 187
};

[[nodiscard]] constexpr u32 block_reg_addr(Key id) noexcept { return static_cast<u32>(id); }
[[nodiscard]] constexpr u32 surf_reg_addr(Key id) noexcept  { return static_cast<u32>(id) - kSurfPropBase; }

inline constexpr u32 kPropWords = (static_cast<u32>(STANDARD_PROP_COUNT) + 63u) / 64u;
inline constexpr u32 kPropSlots = (static_cast<u32>(STANDARD_PROP_COUNT) + 7u) & ~7u;
static_assert(kPropWords == 3u, "192 properties fit cleanly in 3x64-bit Mask words (0 extra memory)");
using Bits = Mask<u64[kPropWords]>;

[[nodiscard]] constexpr bool is_custom_property_id(Id id) noexcept {
    return id >= STANDARD_PROP_COUNT && id != INVALID_PROPERTY_ID;
}

enum Flags : u16 {
    PROP_FLAG_NONE        = 0,
    PROP_FLAG_INHERITABLE = 1u << 0,
    PROP_FLAG_KEYFRAMABLE = 1u << 1,
    PROP_FLAG_STYLE_RULE  = 1u << 2,
    PROP_FLAG_ARRAY       = 1u << 3,
    PROP_FLAG_SURFACE     = 1u << 4,
    PROP_FLAG_POS_GT0     = 1u << 5,
    PROP_FLAG_NON_NEG     = 1u << 6,
};

enum class Channel : u8 {
    None      = 0u,
    Meta      = 1u,
    Geom      = 2u,
    Transform = 3u,
    Scalar    = 4u,
    Color     = 5u,
    Bg        = 6u,
    Stroke    = 7u,
    Bit       = 8u,
    SurfReg   = 9u,
    SurfColor = 10u
};

enum Origin : u8 {
    ORIGIN_AGENT      = 1u,
    ORIGIN_ITEM       = 3u,
    ORIGIN_STYLE      = 4u,
    ORIGIN_CSS        = 5u,
    ORIGIN_RULE       = 6u,
    ORIGIN_INLINE_IMP = 7u
};

struct Schema {
    Key         id;
    u16         flags;
    Channel     chan;
    u8          slot;
    u32         regMask;
    u64         bitMask;
    const char* kebab;
    const char* camel;
    const char* alias;
    const char* alt;

    [[nodiscard]] constexpr u32 block_regs(bool isBg) const noexcept {
        if (chan == Channel::Bg) {
            return 1u << (isBg ? text_reg::COLOR : text_reg::BG_COLOR);
        }
        return regMask;
    }
    [[nodiscard]] constexpr u64 block_bits() const noexcept {
        return bitMask;
    }
};

namespace detail {
    constexpr u32 rbit(usize r) noexcept { return 1u << r; }
    constexpr u64 bmask(usize lo, usize w = 1u) noexcept {
        return (((w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL)) << lo);
    }
} // namespace detail

inline constexpr MultiArray<Schema, STANDARD_PROP_COUNT> kSchemas = {{
    // Band 0 (0..23): Direct Physical Block<24,1>::reg[0..23] Identity Addresses
    {PROP_LEFT,             PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::X0,                 detail::rbit(reg::X0) | detail::rbit(reg::X1),             0ULL, "left",      nullptr, "inset-inline-start", "insetInlineStart"},
    {PROP_TOP,              PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::Y0,                 detail::rbit(reg::Y0) | detail::rbit(reg::Y1),             0ULL, "top",       nullptr, "inset-block-start",  "insetBlockStart"},
    {PROP_WIDTH,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::X1,                 detail::rbit(reg::X1),                                     0ULL, "width",     nullptr, "inline-size",        "inlineSize"},
    {PROP_HEIGHT,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::Y1,                 detail::rbit(reg::Y1),                                     0ULL, "height",    nullptr, "block-size",         "blockSize"},
    {PROP_ROTATE,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Transform, reg::ROTATE_DEG,         detail::rbit(reg::ROTATE_DEG),                             0ULL, "rotate",    nullptr, nullptr, nullptr},
    {PROP_SCALE,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Transform, reg::SCALE_X,            detail::rbit(reg::SCALE_X),                                0ULL, "scale",     nullptr, nullptr, nullptr},
    {PROP_OPACITY,          PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Transform, reg::OPACITY,            detail::rbit(reg::OPACITY),                                0ULL, "opacity",   nullptr, nullptr, nullptr},
    {PROP_ORIGIN_X,         PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Transform, reg::ANCHOR_X,           detail::rbit(reg::ANCHOR_X) | detail::rbit(reg::ANCHOR_Y), 0ULL, "origin-x",  "originX", nullptr, nullptr},
    {PROP_ORIGIN_Y,         PROP_FLAG_STYLE_RULE,                         Channel::Transform, reg::ANCHOR_Y,           detail::rbit(reg::ANCHOR_X) | detail::rbit(reg::ANCHOR_Y), 0ULL, "origin-y",  "originY", nullptr, nullptr},
    {PROP_FONT_SIZE,        PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_POS_GT0, Channel::Scalar, text_reg::FONT_SIZE,      detail::rbit(text_reg::FONT_SIZE),      0ULL, "font-size",      "fontSize",      nullptr, nullptr},
    {PROP_LINE_HEIGHT,      PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_POS_GT0, Channel::Scalar, text_reg::LINE_HEIGHT,    detail::rbit(text_reg::LINE_HEIGHT),    0ULL, "line-height",    "lineHeight",    nullptr, nullptr},
    {PROP_LETTER_SPACING,   PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                     Channel::Scalar, text_reg::LETTER_SPACING, detail::rbit(text_reg::LETTER_SPACING), 0ULL, "letter-spacing", "letterSpacing", nullptr, nullptr},
    {PROP_STROKE_WIDTH,     PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,                         Channel::Scalar, reg::STROKE_WIDTH,        detail::rbit(reg::STROKE_WIDTH),        0ULL, "stroke-width",   "strokeWidth",   "-webkit-text-stroke-width", nullptr},
    {PROP_BLUR,             PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,                         Channel::Scalar, text_reg::SHADOW_BLUR,    detail::rbit(text_reg::SHADOW_BLUR),    0ULL, "blur",           "blur",          nullptr, nullptr},
    {PROP_TEXT_SHADOW,      PROP_FLAG_STYLE_RULE,                                                                     Channel::Meta,   0u,                       0u,                                     0ULL, "text-shadow",    "textShadow",    nullptr, nullptr},
    {PROP_CONTENT,          PROP_FLAG_KEYFRAMABLE,                                                                    Channel::Meta,   0u,                       0u,                                     0ULL, "content",        "content",       "text",  nullptr},
    {PROP_COLOR,            PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                     Channel::Color,  reg::COLOR,               detail::rbit(reg::COLOR),               0ULL, "color",          nullptr,         nullptr, nullptr},
    {PROP_STROKE_COLOR,     PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Stroke, reg::STROKE_COLOR,        detail::rbit(reg::STROKE_COLOR),        0ULL, "-webkit-text-stroke-color", "textStrokeColor", "text-stroke-color", nullptr},
    {PROP_BACKGROUND_COLOR, PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Bg,     reg::BG_COLOR,            0u,                                     0ULL, "background-color",          "backgroundColor", nullptr,             nullptr},
    {PROP_FONT_FAMILY,      PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::FONT_HASH,      detail::rbit(text_reg::FONT_HASH) | detail::rbit(text_reg::RESOLVED_FONT_ID), 0ULL, "font-family", "fontFamily", nullptr, nullptr},
    {PROP_FONT_WEIGHT,      PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::FONT_WEIGHT,    detail::rbit(text_reg::FONT_WEIGHT),    0ULL, "font-weight",    "fontWeight",    nullptr, nullptr},
    {PROP_WORD_GAP,         PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::WORD_GAP,       detail::rbit(text_reg::WORD_GAP),       0ULL, "word-gap",       "wordGap",       "word-spacing", "wordSpacing"},
    {PROP_FLOW_WEIGHT,      PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::FLOW_WEIGHT,    detail::rbit(text_reg::FLOW_WEIGHT),    0ULL, "flow-weight",    "flowWeight",    "flow",  nullptr},
    {PROP_FILTER,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::RESOLVED_FONT_ID, detail::rbit(text_reg::RESOLVED_FONT_ID), 0ULL, "filter",       nullptr,         nullptr, nullptr},

    // Band 1 (24..36): Direct Physical Surface::reg[0..12] Identity Addresses
    {PROP_BORDER_TOP_LEFT_RADIUS,     PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_TL,    0u, 0ULL, "border-top-left-radius",     "borderTopLeftRadius",     "border-start-start-radius", "borderStartStartRadius"},
    {PROP_BORDER_TOP_RIGHT_RADIUS,    PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_TR,    0u, 0ULL, "border-top-right-radius",    "borderTopRightRadius",    "border-start-end-radius",   "borderStartEndRadius"},
    {PROP_BORDER_BOTTOM_RIGHT_RADIUS, PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_BR,    0u, 0ULL, "border-bottom-right-radius", "borderBottomRightRadius", "border-end-end-radius",     "borderEndEndRadius"},
    {PROP_BORDER_BOTTOM_LEFT_RADIUS,  PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_BL,    0u, 0ULL, "border-bottom-left-radius",  "borderBottomLeftRadius",  "border-end-start-radius",   "borderEndStartRadius"},
    {PROP_BORDER_WIDTH,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::BORDER_WIDTH, 0u, 0ULL, "border-width",               "borderWidth",             nullptr, nullptr},
    {PROP_SHADOW_BLUR,                PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::SHADOW_BLUR,  0u, 0ULL, "shadow-blur",                "shadowBlur",              nullptr, nullptr},
    {PROP_SHADOW_OFFSET_X,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::SurfReg,   surf::reg::SHADOW_OFF_X, 0u, 0ULL, "shadow-offset-x",            "shadowOffsetX",           nullptr, nullptr},
    {PROP_SHADOW_OFFSET_Y,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::SurfReg,   surf::reg::SHADOW_OFF_Y, 0u, 0ULL, "shadow-offset-y",            "shadowOffsetY",           nullptr, nullptr},
    {PROP_BOX_SHADOW,                 PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::None,      0u,                      0u, 0ULL, "box-shadow",                 "boxShadow",               nullptr, nullptr},
    {PROP_OBJECT_FIT,                 PROP_FLAG_STYLE_RULE  | PROP_FLAG_SURFACE,                                            Channel::None,      0u,                      0u, 0ULL, "object-fit",                 "objectFit",               nullptr, nullptr},
    {PROP_OBJECT_POSITION,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::None,      0u,                      0u, 0ULL, "object-position",            "objectPosition",          nullptr, nullptr},
    {PROP_BORDER_COLOR,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::SurfColor, surf::reg::BORDER_COLOR, 0u, 0ULL, "border-color",               "borderColor",             nullptr, nullptr},
    {PROP_SHADOW_COLOR,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                     Channel::SurfColor, surf::reg::SHADOW_COLOR, 0u, 0ULL, "shadow-color",               "shadowColor",             nullptr, nullptr},

    // Band 2 (37..47): Compound Transform, Surface Shorthands & Masking
    {PROP_TRANSFORM,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                     Channel::Transform, 0u, 0u, 0ULL, "transform",        nullptr,         nullptr,              nullptr},
    {PROP_BACKGROUND,       PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE, Channel::Bg,        reg::BG_COLOR, 0u, 0ULL, "background", nullptr,        nullptr,              nullptr},
    {PROP_TEXT_ALIGN,       PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                     Channel::Bit,       text_bit::TEXT_ALIGN_LO, 0u, detail::bmask(text_bit::TEXT_ALIGN_LO, 2u), "text-align", "textAlign", nullptr, nullptr},
    {PROP_TEXT_OVERFLOW,    PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                     Channel::Meta,      0u, 0u, 0ULL, "text-overflow",    "textOverflow",  nullptr,              nullptr},
    {PROP_BORDER,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE, Channel::None,      0u, 0u, 0ULL, "border",           nullptr,         nullptr,              nullptr},
    {PROP_BORDER_RADIUS,    PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE, Channel::None,      0u, 0u, 0ULL, "border-radius",    "borderRadius",  nullptr,              nullptr},
    {PROP_BORDER_STYLE,     PROP_FLAG_STYLE_RULE  | PROP_FLAG_SURFACE,                        Channel::None,      0u, 0u, 0ULL, "border-style",     "borderStyle",   nullptr,              nullptr},
    {PROP_CLIP_PATH,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE, Channel::None,      0u, 0u, 0ULL, "clip-path",        "clipPath",      nullptr,              nullptr},
    {PROP_MASK_IMAGE,       PROP_FLAG_STYLE_RULE  | PROP_FLAG_SURFACE,                        Channel::Meta,      0u, 0u, 0ULL, "mask-image",       "maskImage",     "-webkit-mask-image", "webkitMaskImage"},
    {PROP_BLEND_MODE,       PROP_FLAG_STYLE_RULE,                                             Channel::Meta,      0u, 0u, 0ULL, "blend-mode",       "blendMode",     "mix-blend-mode",     "mixBlendMode"},
    {PROP_TRANSFORM_ORIGIN, PROP_FLAG_STYLE_RULE,                                             Channel::Transform, 0u, detail::rbit(reg::ANCHOR_X) | detail::rbit(reg::ANCHOR_Y), 0ULL, "transform-origin", "transformOrigin", nullptr, nullptr},

    // Band 3 (48..63): Dynamics, Audio, Timing & Metadata
    {PROP_SPIN_SPEED,    PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "spin-speed",    "spinSpeed",    "spin",       nullptr},
    {PROP_VOLUME,        PROP_FLAG_KEYFRAMABLE, Channel::Meta, 0u, 0u, 0ULL, "volume",        "volume",       nullptr,      nullptr},
    {PROP_Z_INDEX,       PROP_FLAG_STYLE_RULE, Channel::Meta, 0u, 0u, 0ULL, "z-index",       "zIndex",       nullptr,      nullptr},
    {PROP_BASS_ACTIVE,   PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "bass-active",   "bassActive",   nullptr,      nullptr},
    {PROP_TRIM_START,    PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "trim-start",    "trimStart",    "trim",       nullptr},
    {PROP_TIER,          PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "tier",          "tier",         nullptr,      nullptr},
    {PROP_FLAGS,         PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "flags",         "flags",        nullptr,      nullptr},
    {PROP_PLAYBACK_RATE, PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "playback-rate", "playbackRate", nullptr,      nullptr},
    {PROP_START,         PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "start",         "start",        nullptr,      nullptr},
    {PROP_END,           PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "end",           "end",          nullptr,      nullptr},
    {PROP_DURATION,      PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "duration",      "duration",     "durationMs", nullptr},
    {PROP_CLASS_NAME,    PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "class",         "className",    nullptr,      nullptr},
    {PROP_SRC,           PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "src",           "src",          "source",     nullptr},
    {PROP_TYPE,          PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "type",          "type",         nullptr,      nullptr},
    {PROP_EFFECT,        PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "effect",        "effect",       nullptr,      nullptr},
    {PROP_MUTED,         PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "muted",         "muted",        nullptr,      nullptr},

    // Band 4 (64..78): Layout Core, Overflow & Typography Ext
    {PROP_TRANSLATE,          PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Transform, 0u, detail::rbit(reg::X0)|detail::rbit(reg::X1)|detail::rbit(reg::Y0)|detail::rbit(reg::Y1), 0ULL, "translate", nullptr, nullptr, nullptr},
    {PROP_FONT_STYLE,         PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE, Channel::Bit,       text_bit::IS_ITALIC,         0u, detail::bmask(text_bit::IS_ITALIC, 1u),         "font-style",     "fontStyle",     nullptr, nullptr},
    {PROP_TEXT_TRANSFORM,     PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE, Channel::Bit,       text_bit::TEXT_TRANSFORM_LO, 0u, detail::bmask(text_bit::TEXT_TRANSFORM_LO, 2u), "text-transform", "textTransform", nullptr, nullptr},
    {PROP_WHITE_SPACE,        PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE, Channel::Meta,      0u, 0u, 0ULL, "white-space",           "whiteSpace",          nullptr, nullptr},
    {PROP_ANIMATION,          PROP_FLAG_NONE,                               Channel::Meta,      0u, 0u, 0ULL, "animation",             nullptr,               nullptr, nullptr},
    {PROP_PADDING,            PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "padding",               nullptr,               nullptr, nullptr},
    {PROP_MARGIN,             PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "margin",                nullptr,               nullptr, nullptr},
    {PROP_DISPLAY,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      0u, 0u, detail::bmask(bit::CSS_HIDDEN, 1u), "display", nullptr, nullptr, nullptr},
    {PROP_FLEX_DIRECTION,     PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "flex-direction",        "flexDirection",       nullptr, nullptr},
    {PROP_GAP,                PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "gap",                   "grid-gap",            "gridGap",    nullptr},
    {PROP_COLUMN_GAP,         PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "column-gap",            "columnGap",           "grid-column-gap", "gridColumnGap"},
    {PROP_ROW_GAP,            PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "row-gap",               "rowGap",              "grid-row-gap",    "gridRowGap"},
    {PROP_GRID_TEMPLATE_COLS, PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,       Channel::Geom,      0u, 0u, 0ULL, "grid-template-columns", "gridTemplateColumns", nullptr, nullptr},
    {PROP_GRID_TEMPLATE_ROWS, PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,       Channel::Geom,      0u, 0u, 0ULL, "grid-template-rows",    "gridTemplateRows",    nullptr, nullptr},
    {PROP_OVERFLOW,           PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "overflow",              nullptr,               nullptr, nullptr},

    // Band 5 (79..87): Vector Graphics & SVG Path
    {PROP_PATH_DATA,         PROP_FLAG_NONE,                               Channel::Meta,   0u,                0u,                              0ULL, "d",                 "pathData",         "path",         nullptr},
    {PROP_FILL,              PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Color,  reg::COLOR,        detail::rbit(reg::COLOR),        0ULL, "fill",              "fillColor",        "fill-color",   nullptr},
    {PROP_FILL_RULE,         PROP_FLAG_NONE,                               Channel::Meta,   0u,                0u,                              0ULL, "fill-rule",         "fillRule",         nullptr,        nullptr},
    {PROP_STROKE,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Stroke, reg::STROKE_COLOR, detail::rbit(reg::STROKE_COLOR), 0ULL, "stroke",            "strokeColor",      "stroke-color", nullptr},
    {PROP_STROKE_LINECAP,    PROP_FLAG_NONE,                               Channel::Meta,   0u,                0u,                              0ULL, "stroke-linecap",    "strokeLinecap",    nullptr,        nullptr},
    {PROP_STROKE_LINEJOIN,   PROP_FLAG_NONE,                               Channel::Meta,   0u,                0u,                              0ULL, "stroke-linejoin",   "strokeLinejoin",   nullptr,        nullptr},
    {PROP_STROKE_MITERLIMIT, PROP_FLAG_KEYFRAMABLE,                        Channel::Meta,   0u,                0u,                              0ULL, "stroke-miterlimit", "strokeMiterlimit", nullptr,        nullptr},
    {PROP_STROKE_DASHARRAY,  PROP_FLAG_ARRAY,                              Channel::Meta,   0u,                0u,                              0ULL, "stroke-dasharray",  "strokeDasharray",  nullptr,        nullptr},
    {PROP_STROKE_DASHOFFSET, PROP_FLAG_KEYFRAMABLE,                        Channel::Meta,   0u,                0u,                              0ULL, "stroke-dashoffset", "strokeDashoffset", nullptr,        nullptr},

    // Band 6 (88..105): Positioning, Box Model & Sizing (with Logical Single-Axis Aliases!)
    {PROP_POSITION,      PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "position",       nullptr,         nullptr,                nullptr},
    {PROP_RIGHT,         PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "right",          nullptr,         "inset-inline-end",     "insetInlineEnd"},
    {PROP_BOTTOM,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "bottom",         nullptr,         "inset-block-end",      "insetBlockEnd"},
    {PROP_INSET,         PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "inset",          nullptr,         nullptr,                nullptr},
    {PROP_BOX_SIZING,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "box-sizing",     "boxSizing",     nullptr,                nullptr},
    {PROP_MIN_WIDTH,     PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "min-width",      "minWidth",      "min-inline-size",      "minInlineSize"},
    {PROP_MAX_WIDTH,     PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "max-width",      "maxWidth",      "max-inline-size",      "maxInlineSize"},
    {PROP_MIN_HEIGHT,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "min-height",     "minHeight",     "min-block-size",       "minBlockSize"},
    {PROP_MAX_HEIGHT,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "max-height",     "maxHeight",     "max-block-size",       "maxBlockSize"},
    {PROP_ASPECT_RATIO,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "aspect-ratio",   "aspectRatio",   nullptr,                nullptr},
    {PROP_MARGIN_TOP,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-top",     "marginTop",     "margin-block-start",   "marginBlockStart"},
    {PROP_MARGIN_RIGHT,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-right",   "marginRight",   "margin-inline-end",    "marginInlineEnd"},
    {PROP_MARGIN_BOTTOM, PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-bottom",  "marginBottom",  "margin-block-end",     "marginBlockEnd"},
    {PROP_MARGIN_LEFT,   PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-left",    "marginLeft",    "margin-inline-start",  "marginInlineStart"},
    {PROP_PADDING_TOP,   PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-top",    "paddingTop",    "padding-block-start",  "paddingBlockStart"},
    {PROP_PADDING_RIGHT, PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-right",  "paddingRight",  "padding-inline-end",   "paddingInlineEnd"},
    {PROP_PADDING_BOTTOM,PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-bottom", "paddingBottom", "padding-block-end",    "paddingBlockEnd"},
    {PROP_PADDING_LEFT,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-left",   "paddingLeft",   "padding-inline-start", "paddingInlineStart"},

    // Band 7 (106..127): Flexbox & Grid Container/Child
    {PROP_FLEX_WRAP,       PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex-wrap",          "flexWrap",          nullptr, nullptr},
    {PROP_FLEX_FLOW,       PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex-flow",          "flexFlow",          nullptr, nullptr},
    {PROP_FLEX,            PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex",               nullptr,             nullptr, nullptr},
    {PROP_FLEX_GROW,       PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex-grow",          "flexGrow",          nullptr, nullptr},
    {PROP_FLEX_SHRINK,     PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex-shrink",        "flexShrink",        nullptr, nullptr},
    {PROP_FLEX_BASIS,      PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "flex-basis",         "flexBasis",         nullptr, nullptr},
    {PROP_ORDER,           PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "order",              nullptr,             nullptr, nullptr},
    {PROP_JUSTIFY_CONTENT, PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "justify-content",    "justifyContent",    nullptr, nullptr},
    {PROP_ALIGN_ITEMS,     PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "align-items",        "alignItems",        nullptr, nullptr},
    {PROP_ALIGN_CONTENT,   PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "align-content",      "alignContent",      nullptr, nullptr},
    {PROP_ALIGN_SELF,      PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "align-self",         "alignSelf",         nullptr, nullptr},
    {PROP_JUSTIFY_ITEMS,   PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "justify-items",      "justifyItems",      nullptr, nullptr},
    {PROP_JUSTIFY_SELF,    PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "justify-self",       "justifySelf",       nullptr, nullptr},
    {PROP_PLACE_ITEMS,     PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "place-items",        "placeItems",        nullptr, nullptr},
    {PROP_PLACE_CONTENT,   PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "place-content",      "placeContent",      nullptr, nullptr},
    {PROP_PLACE_SELF,      PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "place-self",         "placeSelf",         nullptr, nullptr},
    {PROP_GRID_AUTO_FLOW,  PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "grid-auto-flow",     "gridAutoFlow",      nullptr, nullptr},
    {PROP_GRID_AUTO_COLS,  PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "grid-auto-columns",  "gridAutoColumns",   nullptr, nullptr},
    {PROP_GRID_AUTO_ROWS,  PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "grid-auto-rows",     "gridAutoRows",      nullptr, nullptr},
    {PROP_GRID_COLUMN,     PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "grid-column",        "gridColumn",        nullptr, nullptr},
    {PROP_GRID_ROW,        PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "grid-row",           "gridRow",           nullptr, nullptr},
    {PROP_GRID_AREA,       PROP_FLAG_STYLE_RULE,                  Channel::Geom, 0u, 0u, 0ULL, "grid-area",          "gridArea",          nullptr, nullptr},

    // Band 8 (128..139): Visibility, Transform Splits, Text Decoration & Mask Ext
    {PROP_VISIBILITY,          PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Bit,       bit::CSS_HIDDEN, 0u, detail::bmask(bit::CSS_HIDDEN, 1u), "visibility", nullptr, nullptr, nullptr},
    {PROP_BACKGROUND_SIZE,     PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-size",     "backgroundSize",     nullptr, nullptr},
    {PROP_BACKGROUND_POSITION, PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-position", "backgroundPosition", nullptr, nullptr},
    {PROP_SCALE_X,             PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::SCALE_X), 0ULL, "scale-x", "scaleX", nullptr, nullptr},
    {PROP_SCALE_Y,             PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, 0u, 0ULL, "scale-y", "scaleY", nullptr, nullptr},
    {PROP_TRANSLATE_X,         PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::X0) | detail::rbit(reg::X1), 0ULL, "translate-x", "translateX", "dx", "x"},
    {PROP_TRANSLATE_Y,         PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::Y0) | detail::rbit(reg::Y1), 0ULL, "translate-y", "translateY", "dy", "y"},
    {PROP_TEXT_DECORATION,     PROP_FLAG_STYLE_RULE,                                                 Channel::Bit,       text_bit::DECORATION_UNDERLINE, 0u, detail::bmask(text_bit::DECORATION_UNDERLINE, 3u), "text-decoration", "textDecoration", "text-decoration-line", "textDecorationLine"},
    {PROP_MASK_MODE,           PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-mode",     "maskMode",     "-webkit-mask-mode",     "webkitMaskMode"},
    {PROP_MASK_SIZE,           PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-size",     "maskSize",     "-webkit-mask-size",     "webkitMaskSize"},
    {PROP_MASK_POSITION,       PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-position", "maskPosition", "-webkit-mask-position", "webkitMaskPosition"},
    {PROP_MASK_REPEAT,         PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-repeat",   "maskRepeat",   "-webkit-mask-repeat",   "webkitMaskRepeat"},

    // Band 9 (140..186): Color Grading, Border Sides, Outline, Text, 3D, Grid, Path & Boolean Composite
    {PROP_BRIGHTNESS,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "brightness",           nullptr,               nullptr, nullptr},
    {PROP_CONTRAST,             PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "contrast",             nullptr,               nullptr, nullptr},
    {PROP_SATURATE,             PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "saturate",             "saturation",          nullptr, nullptr},
    {PROP_GRAYSCALE,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "grayscale",            nullptr,               nullptr, nullptr},
    {PROP_SEPIA,                PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "sepia",                nullptr,               nullptr, nullptr},
    {PROP_INVERT,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Meta,      0u, 0u, 0ULL, "invert",               nullptr,               nullptr, nullptr},
    {PROP_HUE_ROTATE,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "hue-rotate",           "hueRotate",           nullptr, nullptr},
    {PROP_BACKDROP_FILTER,      PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "backdrop-filter",      "backdropFilter",      "-webkit-backdrop-filter", nullptr},
    {PROP_BORDER_TOP,           PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "border-top",           "borderTop",           "border-block-start",  "borderBlockStart"},
    {PROP_BORDER_RIGHT,         PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "border-right",         "borderRight",         "border-inline-end",   "borderInlineEnd"},
    {PROP_BORDER_BOTTOM,        PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "border-bottom",        "borderBottom",        "border-block-end",    "borderBlockEnd"},
    {PROP_BORDER_LEFT,          PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "border-left",          "borderLeft",          "border-inline-start", "borderInlineStart"},
    {PROP_BORDER_TOP_WIDTH,     PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG,         Channel::None,      0u, 0u, 0ULL, "border-top-width",     "borderTopWidth",      nullptr, nullptr},
    {PROP_BORDER_RIGHT_WIDTH,   PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG,         Channel::None,      0u, 0u, 0ULL, "border-right-width",   "borderRightWidth",    nullptr, nullptr},
    {PROP_BORDER_BOTTOM_WIDTH,  PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG,         Channel::None,      0u, 0u, 0ULL, "border-bottom-width",  "borderBottomWidth",   nullptr, nullptr},
    {PROP_BORDER_LEFT_WIDTH,    PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG,         Channel::None,      0u, 0u, 0ULL, "border-left-width",    "borderLeftWidth",     nullptr, nullptr},
    {PROP_OUTLINE,              PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "outline",              nullptr,               nullptr, nullptr},
    {PROP_OUTLINE_WIDTH,        PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG,         Channel::None,      0u, 0u, 0ULL, "outline-width",        "outlineWidth",        nullptr, nullptr},
    {PROP_OUTLINE_STYLE,        PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "outline-style",        "outlineStyle",        nullptr, nullptr},
    {PROP_OUTLINE_COLOR,        PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "outline-color",        "outlineColor",        nullptr, nullptr},
    {PROP_OUTLINE_OFFSET,       PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::None,      0u, 0u, 0ULL, "outline-offset",       "outlineOffset",       nullptr, nullptr},
    {PROP_TEXT_STROKE,          PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "-webkit-text-stroke",  "webkitTextStroke",    "text-stroke", "textStroke"},
    {PROP_TEXT_INDENT,          PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "text-indent",          "textIndent",          nullptr, nullptr},
    {PROP_TEXT_DECORATION_COLOR,PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "text-decoration-color","textDecorationColor", nullptr, nullptr},
    {PROP_WRITING_MODE,         PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "writing-mode",         "writingMode",         nullptr, nullptr},
    {PROP_DIRECTION,            PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "direction",            nullptr,               nullptr, nullptr},
    {PROP_SKEW_X,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                         Channel::Transform, 0u, 0u, 0ULL, "skew-x",               "skewX",               nullptr, nullptr},
    {PROP_SKEW_Y,               PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                         Channel::Transform, 0u, 0u, 0ULL, "skew-y",               "skewY",               nullptr, nullptr},
    {PROP_PERSPECTIVE,          PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_NON_NEG,     Channel::Transform, 0u, 0u, 0ULL, "perspective",          nullptr,               nullptr, nullptr},
    {PROP_ISOLATION,            PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "isolation",            nullptr,               nullptr, nullptr},
    {PROP_OVERFLOW_X,           PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "overflow-x",           "overflowX",           nullptr, nullptr},
    {PROP_OVERFLOW_Y,           PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "overflow-y",           "overflowY",           nullptr, nullptr},
    {PROP_BACKGROUND_IMAGE,     PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "background-image",     "backgroundImage",     nullptr, nullptr},
    {PROP_BACKGROUND_REPEAT,    PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-repeat",    "backgroundRepeat",    nullptr, nullptr},
    {PROP_BACKGROUND_CLIP,      PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-clip",      "backgroundClip",      "-webkit-background-clip", nullptr},
    {PROP_POINTER_EVENTS,       PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "pointer-events",       "pointerEvents",       nullptr, nullptr},
    {PROP_GRID_COLUMN_START,    PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "grid-column-start",    "gridColumnStart",     nullptr, nullptr},
    {PROP_GRID_COLUMN_END,      PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "grid-column-end",      "gridColumnEnd",       nullptr, nullptr},
    {PROP_GRID_ROW_START,       PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "grid-row-start",       "gridRowStart",        nullptr, nullptr},
    {PROP_GRID_ROW_END,         PROP_FLAG_STYLE_RULE,                                                 Channel::Geom,      0u, 0u, 0ULL, "grid-row-end",         "gridRowEnd",          nullptr, nullptr},
    {PROP_GRID_TEMPLATE,        PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,                               Channel::Geom,      0u, 0u, 0ULL, "grid-template",        "gridTemplate",        nullptr, nullptr},
    {PROP_GRID_TEMPLATE_AREAS,  PROP_FLAG_ARRAY | PROP_FLAG_STYLE_RULE,                               Channel::Geom,      0u, 0u, 0ULL, "grid-template-areas",  "gridTemplateAreas",   nullptr, nullptr},
    {PROP_TEXT_PATH,            PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "text-path",            "textPath",            nullptr, nullptr},
    {PROP_START_OFFSET,         PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "start-offset",         "startOffset",         "path-offset", "pathOffset"},
    {PROP_TEXT_ANCHOR,          PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "text-anchor",          "textAnchor",          nullptr, nullptr},
    {PROP_PATH_SIDE,            PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "path-side",            "pathSide",            "side", nullptr},
    {PROP_COMPOSITE,            PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "composite",            "boolean",             "compose", nullptr}
}};

// ============================================================================
// AXIOM E1: Anonymous Bit-Packed Factored Property-Axis Algebra (0 structs, 0 enums!)
//   - KeyPack = u32: low 16b = lane0, high 16b = lane1 (0xFFFFu = empty)
//   - LaneWord = u64: 4 x 16-bit canonical prop::Key packed in 1 register
//   - O(1) FNV-1a root dispatch replaces both legacy PairRule & linear loops!
// ============================================================================
using KeyPack = u32;
inline constexpr KeyPack kEmptyPack = 0xFFFFFFFFu;

[[nodiscard]] constexpr KeyPack pack_key(Id a) noexcept {
    return (a & 0xFFFFu) | 0xFFFF0000u;
}
[[nodiscard]] constexpr KeyPack pack_pair(Id a, Id b) noexcept {
    return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16u);
}
[[nodiscard]] constexpr Id key_lane0(KeyPack p) noexcept { return static_cast<Id>(p & 0xFFFFu); }
[[nodiscard]] constexpr Id key_lane1(KeyPack p) noexcept { return static_cast<Id>(p >> 16u); }
[[nodiscard]] constexpr bool key_is_single(KeyPack p) noexcept {
    return key_lane0(p) < STANDARD_PROP_COUNT && key_lane1(p) >= STANDARD_PROP_COUNT;
}
[[nodiscard]] constexpr u64 pack_lanes4(Key a, Key b, Key c, Key d) noexcept {
    return static_cast<u64>(a) |
           (static_cast<u64>(b) << 16u) |
           (static_cast<u64>(c) << 32u) |
           (static_cast<u64>(d) << 48u);
}
[[nodiscard]] constexpr Id lane4_at(u64 word, u32 i) noexcept {
    return static_cast<Id>((word >> (i * 16u)) & 0xFFFFu);
}

// Anonymous 4-lane family words (u64) + kind tag (0=Box4, 1=Corner4, 2=Axis2, 3=Span2)
inline constexpr u64 kLanesPadding     = pack_lanes4(PROP_PADDING_TOP, PROP_PADDING_RIGHT, PROP_PADDING_BOTTOM, PROP_PADDING_LEFT);
inline constexpr u64 kLanesMargin      = pack_lanes4(PROP_MARGIN_TOP,  PROP_MARGIN_RIGHT,  PROP_MARGIN_BOTTOM,  PROP_MARGIN_LEFT);
inline constexpr u64 kLanesInset       = pack_lanes4(PROP_TOP,         PROP_RIGHT,         PROP_BOTTOM,         PROP_LEFT);
inline constexpr u64 kLanesBorderWidth = pack_lanes4(PROP_BORDER_TOP_WIDTH, PROP_BORDER_RIGHT_WIDTH, PROP_BORDER_BOTTOM_WIDTH, PROP_BORDER_LEFT_WIDTH);
inline constexpr u64 kLanesRadius      = pack_lanes4(PROP_BORDER_TOP_LEFT_RADIUS, PROP_BORDER_TOP_RIGHT_RADIUS, PROP_BORDER_BOTTOM_RIGHT_RADIUS, PROP_BORDER_BOTTOM_LEFT_RADIUS);
inline constexpr u64 kLanesBorder      = pack_lanes4(PROP_BORDER_TOP,  PROP_BORDER_RIGHT,  PROP_BORDER_BOTTOM,  PROP_BORDER_LEFT);
inline constexpr u64 kLanesGap         = pack_lanes4(PROP_COLUMN_GAP,  PROP_ROW_GAP,       STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesOverflow    = pack_lanes4(PROP_OVERFLOW_X,  PROP_OVERFLOW_Y,    STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesScale       = pack_lanes4(PROP_SCALE_X,     PROP_SCALE_Y,       STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesTranslate   = pack_lanes4(PROP_TRANSLATE_X, PROP_TRANSLATE_Y,   STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesSkew        = pack_lanes4(PROP_SKEW_X,      PROP_SKEW_Y,        STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesGridCol     = pack_lanes4(PROP_GRID_COLUMN_START, PROP_GRID_COLUMN_END, STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);
inline constexpr u64 kLanesGridRow     = pack_lanes4(PROP_GRID_ROW_START,    PROP_GRID_ROW_END,    STANDARD_PROP_COUNT, STANDARD_PROP_COUNT);

consteval u64 axis_entry(u8 kind, const char* name, u8 a, u8 b = 0xFu) noexcept {
    return (static_cast<u64>(fnv1a_32_norm(name)) << 32) |
           (static_cast<u64>(kind) << 16) |
           (1ULL << 8) |
           static_cast<u64>((b << 4) | a);
}

consteval MultiArray<u64, 128> build_axis_suffix_lut() noexcept {
    constexpr u64 kRaw[] = {
        // kind=0 (Box4: {T=0, R=1, B=2, L=3})
        axis_entry(0u, "top",          0u), axis_entry(0u, "t",            0u),
        axis_entry(0u, "block_start",  0u), axis_entry(0u, "bs",           0u),
        axis_entry(0u, "right",        1u), axis_entry(0u, "r",            1u),
        axis_entry(0u, "inline_end",   1u), axis_entry(0u, "ie",           1u),
        axis_entry(0u, "bottom",       2u), axis_entry(0u, "b",            2u),
        axis_entry(0u, "block_end",    2u), axis_entry(0u, "be",           2u),
        axis_entry(0u, "left",         3u), axis_entry(0u, "l",            3u),
        axis_entry(0u, "inline_start", 3u), axis_entry(0u, "is",           3u),
        axis_entry(0u, "x",            3u, 1u), axis_entry(0u, "inline",   3u, 1u),
        axis_entry(0u, "horiz",        3u, 1u), axis_entry(0u, "horizontal", 3u, 1u),
        axis_entry(0u, "y",            0u, 2u), axis_entry(0u, "block",    0u, 2u),
        axis_entry(0u, "vert",         0u, 2u), axis_entry(0u, "vertical", 0u, 2u),
        // kind=1 (Corner4: {TL=0, TR=1, BR=2, BL=3})
        axis_entry(1u, "tl",           0u), axis_entry(1u, "top_left",     0u), axis_entry(1u, "start_start", 0u),
        axis_entry(1u, "tr",           1u), axis_entry(1u, "top_right",    1u), axis_entry(1u, "start_end",   1u),
        axis_entry(1u, "br",           2u), axis_entry(1u, "bottom_right", 2u), axis_entry(1u, "end_end",     2u),
        axis_entry(1u, "bl",           3u), axis_entry(1u, "bottom_left",  3u), axis_entry(1u, "end_start",   3u),
        axis_entry(1u, "t",            0u, 1u), axis_entry(1u, "top",      0u, 1u),
        axis_entry(1u, "b",            3u, 2u), axis_entry(1u, "bottom",   3u, 2u),
        axis_entry(1u, "l",            0u, 3u), axis_entry(1u, "left",     0u, 3u),
        axis_entry(1u, "r",            1u, 2u), axis_entry(1u, "right",    1u, 2u),
        // kind=2 (Axis2: {X=0, Y=1})
        axis_entry(2u, "x",            0u), axis_entry(2u, "col",          0u),
        axis_entry(2u, "column",       0u), axis_entry(2u, "inline",       0u),
        axis_entry(2u, "y",            1u), axis_entry(2u, "row",          1u),
        axis_entry(2u, "block",        1u),
        // kind=3 (Span2: {Start=0, End=1})
        axis_entry(3u, "start",        0u), axis_entry(3u, "s",            0u),
        axis_entry(3u, "end",          1u), axis_entry(3u, "e",            1u)
    };
    MultiArray<u64, 128> tbl{};
    for (const u64 e : kRaw) {
        const u32 h = static_cast<u32>(e >> 32);
        const u32 k = static_cast<u32>((e >> 16) & 0xFFu);
        u32 idx = (h ^ (h >> 16) ^ (k * 31u)) & 127u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 127u;
        tbl[idx] = e;
    }
    return tbl;
}
inline constexpr MultiArray<u64, 128> kAxisSuffixLut = build_axis_suffix_lut();

[[nodiscard]] constexpr KeyPack decode_axis_pack(u8 kind, u64 lanes, StringSpan suf) noexcept {
    if (!suf.data || suf.length == 0u) return kEmptyPack;
    const u32 h = fnv1a_32_norm_n(suf.data, suf.length);
    u32 idx = (h ^ (h >> 16) ^ (static_cast<u32>(kind) * 31u)) & 127u;
    for (;;) {
        const u64 e = kAxisSuffixLut[idx];
        if (e == 0ULL) return kEmptyPack;
        if (static_cast<u32>(e >> 32) == h && static_cast<u8>((e >> 16) & 0xFFu) == kind) {
            const u8 a = static_cast<u8>(e & 0xFu);
            const u8 b = static_cast<u8>((e >> 4) & 0xFu);
            return (b == 0xFu) ? pack_key(lane4_at(lanes, a))
                               : pack_pair(lane4_at(lanes, a), lane4_at(lanes, b));
        }
        idx = (idx + 1u) & 127u;
    }
}

constexpr bool verify_schemas() noexcept {
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        if (static_cast<u32>(kSchemas[i].id) != i) return false;
    }
    return true;
}
static_assert(verify_schemas(), "kSchemas must exactly match prop::Key");

consteval bool verify_identity_addresses() noexcept {
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        const Schema& s = kSchemas[i];
        if (s.chan == Channel::Scalar) {
            if (i >= 24u || static_cast<u32>(s.slot) != i) return false;
        } else if (s.chan == Channel::SurfReg || s.chan == Channel::SurfColor) {
            if (i < kSurfPropBase || (i - kSurfPropBase) != static_cast<u32>(s.slot)) return false;
        }
    }
    if (static_cast<u32>(PROP_ROTATE) != reg::ROTATE_DEG ||
        static_cast<u32>(PROP_SCALE) != reg::SCALE_X ||
        static_cast<u32>(PROP_OPACITY) != reg::OPACITY ||
        static_cast<u32>(PROP_ORIGIN_X) != reg::ANCHOR_X ||
        static_cast<u32>(PROP_ORIGIN_Y) != reg::ANCHOR_Y ||
        static_cast<u32>(PROP_STROKE_WIDTH) != reg::STROKE_WIDTH ||
        static_cast<u32>(PROP_COLOR) != reg::COLOR ||
        static_cast<u32>(PROP_STROKE_COLOR) != reg::STROKE_COLOR ||
        static_cast<u32>(PROP_BACKGROUND_COLOR) != reg::BG_COLOR) {
        return false;
    }
    return true;
}
static_assert(verify_identity_addresses(), "Band 0/1 properties must match Block::reg and Surface::reg 1:1");

consteval u64 compute_direct_block_prop_mask() noexcept {
    u64 m = 0ULL;
    for (u32 i = 0u; i < 24u; ++i) {
        const Schema& s = kSchemas[i];
        if (s.chan != Channel::Bg && s.bitMask == 0ULL && s.regMask == (1u << i)) {
            m |= (1ULL << i);
        }
    }
    return m;
}
inline constexpr u64 kDirectBlockPropMask = compute_direct_block_prop_mask();
static_assert(kDirectBlockPropMask != 0ULL, "Expected non-empty zero-translation identity register mask");

constexpr usize count_flagged_props(u16 flagMask) noexcept {
    usize c = 0u;
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        if ((kSchemas[i].flags & flagMask) != 0u) ++c;
    }
    return c;
}
inline constexpr usize INHERITABLE_PROP_COUNT = count_flagged_props(PROP_FLAG_INHERITABLE);
static_assert(INHERITABLE_PROP_COUNT == 17u, "Expected 17 CSS inheritable properties");

constexpr MultiArray<Key, INHERITABLE_PROP_COUNT> build_inheritable_props() noexcept {
    MultiArray<Key, INHERITABLE_PROP_COUNT> out{};
    usize idx = 0u;
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        if ((kSchemas[i].flags & PROP_FLAG_INHERITABLE) != 0u) out[idx++] = kSchemas[i].id;
    }
    return out;
}
inline constexpr MultiArray<Key, INHERITABLE_PROP_COUNT> kInheritablePropIds = build_inheritable_props();

struct Bucket {
    u32 h   = 0u;
    u16 len = 0u;
    u16 id  = 0xFFFFu;
};

inline constexpr u32 kTableBits = (STANDARD_PROP_COUNT <= 256u) ? 10u : (STANDARD_PROP_COUNT <= 1024u ? 12u : 14u);
inline constexpr u32 kTableCap  = 1u << kTableBits;
inline constexpr u32 kTableMask = kTableCap - 1u;

[[nodiscard]] constexpr bool cstr_eq_len(const char* a, const char* b, u32 len) noexcept {
    if (!a || !b) return false;
    for (u32 i = 0u; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return a[len] == '\0';
}

[[nodiscard]] constexpr bool schema_matches(const Schema& s, StringSpan span) noexcept {
    return (s.kebab && cstr_eq_len(s.kebab, span.data, span.length)) ||
           (s.camel && cstr_eq_len(s.camel, span.data, span.length)) ||
           (s.alias && cstr_eq_len(s.alias, span.data, span.length)) ||
           (s.alt   && cstr_eq_len(s.alt,   span.data, span.length));
}

consteval MultiArray<Bucket, kTableCap> build_table() noexcept {
    MultiArray<Bucket, kTableCap> tbl{};
    auto add = [&](const char* str, u16 propId) {
        if (!str || !str[0]) return;
        u32 len = 0u;
        while (str[len]) ++len;
        const u32 h = fnv1a_32_n(str, len);
        u32 idx = (h ^ (h >> 16)) & kTableMask;
        while (tbl[idx].id != 0xFFFFu) {
            if (tbl[idx].h == h && tbl[idx].len == len &&
                schema_matches(kSchemas[tbl[idx].id], StringSpan{str, len})) {
                return;
            }
            idx = (idx + 1u) & kTableMask;
        }
        tbl[idx] = Bucket{h, static_cast<u16>(len), propId};
    };
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        const auto& s = kSchemas[i];
        const u16 pid = static_cast<u16>(s.id);
        add(s.kebab, pid);
        add(s.camel, pid);
        add(s.alias, pid);
        add(s.alt,   pid);
    }
    return tbl;
}

inline constexpr MultiArray<Bucket, kTableCap> kTable = build_table();

[[nodiscard]] constexpr Id lookup(StringSpan s) noexcept {
    if (!s.data || s.length == 0u) return INVALID_PROPERTY_ID;
    const u32 h = fnv1a_32_n(s.data, s.length);
    u32 idx = (h ^ (h >> 16)) & kTableMask;
    for (;;) {
        const Bucket& b = kTable[idx];
        if (b.id == 0xFFFFu) return INVALID_PROPERTY_ID;
        if (b.h == h && b.len == s.length && schema_matches(kSchemas[b.id], s)) {
            return static_cast<Id>(b.id);
        }
        idx = (idx + 1u) & kTableMask;
    }
}

[[nodiscard]] constexpr Id lookup(const char* str) noexcept {
    if (!str || !*str) return INVALID_PROPERTY_ID;
    return lookup(StringSpan::from_cstr(str));
}

constexpr bool verify_table() noexcept {
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        const auto& s = kSchemas[i];
        if (s.kebab && lookup(s.kebab) != s.id) return false;
        if (s.camel && lookup(s.camel) != s.id) return false;
        if (s.alias && lookup(s.alias) != s.id) return false;
        if (s.alt   && lookup(s.alt)   != s.id) return false;
    }
    return true;
}
static_assert(verify_table(), "Compile-time LUT kTable must resolve 100% of kSchemas names/aliases");

// Unified Compile-Time Root Dispatch Tables (0 switch, 0 new structs!)
// Packed u64 entry: [63..32]=hash, [15..8]=mode (0=axisDecode, 1=sizeProp, 2=borderInfix), [7..0]=tableIdx/propKey
inline constexpr MultiArray<u64, 13> kRootLanesExt = {{
    kLanesPadding, kLanesMargin, kLanesInset, kLanesBorder,
    kLanesBorderWidth, kLanesRadius, kLanesGap, kLanesOverflow,
    kLanesScale, kLanesTranslate, kLanesSkew, kLanesGridCol, kLanesGridRow
}};
inline constexpr MultiArray<u8, 13> kRootAxisKind = {{
    0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 2u, 2u, 3u, 3u
}};

consteval MultiArray<u64, 32> build_root2_lut() noexcept {
    constexpr MultiArray<u64, 8> kRaw = {{
        (static_cast<u64>(fnv1a_32_norm("border_width"))  << 32) | (0ULL << 8) | 4ULL,
        (static_cast<u64>(fnv1a_32_norm("border_radius")) << 32) | (0ULL << 8) | 5ULL,
        (static_cast<u64>(fnv1a_32_norm("grid_column"))   << 32) | (0ULL << 8) | 11ULL,
        (static_cast<u64>(fnv1a_32_norm("grid_row"))      << 32) | (0ULL << 8) | 12ULL,
        (static_cast<u64>(fnv1a_32_norm("min_inline"))    << 32) | (1ULL << 8) | static_cast<u64>(PROP_MIN_WIDTH),
        (static_cast<u64>(fnv1a_32_norm("max_inline"))    << 32) | (1ULL << 8) | static_cast<u64>(PROP_MAX_WIDTH),
        (static_cast<u64>(fnv1a_32_norm("min_block"))     << 32) | (1ULL << 8) | static_cast<u64>(PROP_MIN_HEIGHT),
        (static_cast<u64>(fnv1a_32_norm("max_block"))     << 32) | (1ULL << 8) | static_cast<u64>(PROP_MAX_HEIGHT)
    }};
    MultiArray<u64, 32> tbl{};
    for (usize i = 0u; i < 8u; ++i) {
        const u32 h = static_cast<u32>(kRaw[i] >> 32);
        u32 idx = (h ^ (h >> 16)) & 31u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 31u;
        tbl[idx] = kRaw[i] | (1ULL << 16);
    }
    return tbl;
}

consteval MultiArray<u64, 32> build_root1_lut() noexcept {
    constexpr MultiArray<u64, 12> kRaw = {{
        (static_cast<u64>(fnv1a_32_norm("padding"))   << 32) | (0ULL << 8) | 0ULL,
        (static_cast<u64>(fnv1a_32_norm("margin"))    << 32) | (0ULL << 8) | 1ULL,
        (static_cast<u64>(fnv1a_32_norm("inset"))     << 32) | (0ULL << 8) | 2ULL,
        (static_cast<u64>(fnv1a_32_norm("radius"))    << 32) | (0ULL << 8) | 5ULL,
        (static_cast<u64>(fnv1a_32_norm("inline"))    << 32) | (1ULL << 8) | static_cast<u64>(PROP_WIDTH),
        (static_cast<u64>(fnv1a_32_norm("block"))     << 32) | (1ULL << 8) | static_cast<u64>(PROP_HEIGHT),
        (static_cast<u64>(fnv1a_32_norm("border"))    << 32) | (2ULL << 8) | 3ULL,
        (static_cast<u64>(fnv1a_32_norm("gap"))       << 32) | (0ULL << 8) | 6ULL,
        (static_cast<u64>(fnv1a_32_norm("overflow"))  << 32) | (0ULL << 8) | 7ULL,
        (static_cast<u64>(fnv1a_32_norm("scale"))     << 32) | (0ULL << 8) | 8ULL,
        (static_cast<u64>(fnv1a_32_norm("translate")) << 32) | (0ULL << 8) | 9ULL,
        (static_cast<u64>(fnv1a_32_norm("skew"))      << 32) | (0ULL << 8) | 10ULL
    }};
    MultiArray<u64, 32> tbl{};
    for (usize i = 0u; i < 12u; ++i) {
        const u32 h = static_cast<u32>(kRaw[i] >> 32);
        u32 idx = (h ^ (h >> 16)) & 31u;
        while (tbl[idx] != 0ULL) idx = (idx + 1u) & 31u;
        tbl[idx] = kRaw[i] | (1ULL << 16);
    }
    return tbl;
}

inline constexpr MultiArray<u64, 32> kRoot2Lut = build_root2_lut();
inline constexpr MultiArray<u64, 32> kRoot1Lut = build_root1_lut();

[[nodiscard]] constexpr u64 lookup_root_lut(const MultiArray<u64, 32>& tbl, u32 h) noexcept {
    u32 idx = (h ^ (h >> 16)) & 31u;
    for (;;) {
        const u64 e = tbl[idx];
        if (e == 0ULL) return 0ULL;
        if (static_cast<u32>(e >> 32) == h) return e;
        idx = (idx + 1u) & 31u;
    }
}

// Unified O(1) Direct LUT + O(1) FNV-1a Factored Root x Axis Resolver (Axiom E1, 0 switches, 0 structs!)
[[nodiscard]] constexpr KeyPack resolve_key(StringSpan rawKey) noexcept {
    if (!rawKey.data || rawKey.length == 0u) return kEmptyPack;
    const Id direct = lookup(rawKey);
    if (direct < STANDARD_PROP_COUNT) return pack_key(direct);

    char norm[PROPERTY_NAME_MAX_LEN]{};
    u32 nlen = 0u;
    u32 d0 = 0u, d1 = 0u; // First & second '-' indices for O(1) root/suffix slicing
    for (u32 i = 0u; i < rawKey.length; ++i) {
        const char ch = rawKey.data[i];
        if (ch >= 'A' && ch <= 'Z') {
            const bool prevUpper = (i > 0u && rawKey.data[i - 1u] >= 'A' && rawKey.data[i - 1u] <= 'Z');
            const bool prevDash  = (nlen == 0u || norm[nlen - 1u] == '-');
            if (!prevDash && !prevUpper) {
                if (nlen + 2u >= PROPERTY_NAME_MAX_LEN) return kEmptyPack;
                if (d0 == 0u) d0 = nlen; else if (d1 == 0u) d1 = nlen;
                norm[nlen++] = '-';
            } else if (nlen + 1u >= PROPERTY_NAME_MAX_LEN) {
                return kEmptyPack;
            }
            norm[nlen++] = static_cast<char>(ch + ('a' - 'A'));
        } else {
            if (nlen + 1u >= PROPERTY_NAME_MAX_LEN) return kEmptyPack;
            const char outCh = (ch == '_') ? '-' : ch;
            if (outCh == '-') {
                if (d0 == 0u) d0 = nlen; else if (d1 == 0u) d1 = nlen;
            }
            norm[nlen++] = outCh;
        }
    }
    const Id normDirect = lookup(StringSpan{ norm, nlen });
    if (normDirect < STANDARD_PROP_COUNT) return pack_key(normDirect);

    // Compact 2-char Box4 shorthands: px/py/pt/pr/pb/pl -> padding-*, mx/my/mt/mr/mb/ml -> margin-*
    if (nlen == 2u && (norm[0] == 'p' || norm[0] == 'm')) {
        return decode_axis_pack(0u, (norm[0] == 'p') ? kLanesPadding : kLanesMargin, StringSpan{ norm + 1u, 1u });
    }
    if (d0 == 0u || d0 + 1u >= nlen) return kEmptyPack;

    // O(1) 2-segment compound root split via kRoot2Lut
    if (d1 > d0 && d1 + 1u < nlen) {
        const u64 e2 = lookup_root_lut(kRoot2Lut, fnv1a_32_norm_n(norm, d1));
        if (e2 != 0ULL) {
            const StringSpan suf2{ norm + d1 + 1u, nlen - d1 - 1u };
            const u32 mode = static_cast<u32>((e2 >> 8) & 0xFFu);
            const u32 pay  = static_cast<u32>(e2 & 0xFFu);
            if (mode == 0u) return decode_axis_pack(kRootAxisKind[pay], kRootLanesExt[pay], suf2);
            return (fnv1a_32_norm_n(suf2.data, suf2.length) == fnv1a_32_norm("size"))
                ? pack_key(static_cast<Key>(pay)) : kEmptyPack;
        }
    }
    // O(1) 1-segment root split via kRoot1Lut (+ infix border-<axis>-width, logical inline/block-size)
    const u64 e1 = lookup_root_lut(kRoot1Lut, fnv1a_32_norm_n(norm, d0));
    if (e1 == 0ULL) return kEmptyPack;
    const StringSpan suf1{ norm + d0 + 1u, nlen - d0 - 1u };
    const u32 mode = static_cast<u32>((e1 >> 8) & 0xFFu);
    const u32 pay  = static_cast<u32>(e1 & 0xFFu);
    if (mode == 0u) return decode_axis_pack(kRootAxisKind[pay], kRootLanesExt[pay], suf1);
    if (mode == 1u) {
        return (fnv1a_32_norm_n(suf1.data, suf1.length) == fnv1a_32_norm("size"))
            ? pack_key(static_cast<Key>(pay)) : kEmptyPack;
    }
    if (suf1.length > 6u && fnv1a_32_norm_n(norm + nlen - 6u, 6u) == fnv1a_32_norm("_width")) {
        const KeyPack bw = decode_axis_pack(0u, kLanesBorderWidth, StringSpan{ suf1.data, suf1.length - 6u });
        if (bw != kEmptyPack) return bw;
    }
    return decode_axis_pack(0u, kLanesBorder, suf1);
}

[[nodiscard]] constexpr KeyPack resolve_key(const char* str) noexcept {
    return (str && *str) ? resolve_key(StringSpan::from_cstr(str)) : kEmptyPack;
}

consteval bool verify_factored_keys() noexcept {
    auto eq1 = [](const char* k, Key a) { return resolve_key(k) == pack_key(a); };
    auto eq2 = [](const char* k, Key a, Key b) { return resolve_key(k) == pack_pair(a, b); };
    return eq2("padding-x",       PROP_PADDING_LEFT, PROP_PADDING_RIGHT) &&
           eq2("paddingX",        PROP_PADDING_LEFT, PROP_PADDING_RIGHT) &&
           eq2("padding-inline",  PROP_PADDING_LEFT, PROP_PADDING_RIGHT) &&
           eq2("paddingInline",   PROP_PADDING_LEFT, PROP_PADDING_RIGHT) &&
           eq2("padding-y",       PROP_PADDING_TOP,  PROP_PADDING_BOTTOM) &&
           eq2("padding-block",   PROP_PADDING_TOP,  PROP_PADDING_BOTTOM) &&
           eq2("px",              PROP_PADDING_LEFT, PROP_PADDING_RIGHT) &&
           eq2("py",              PROP_PADDING_TOP,  PROP_PADDING_BOTTOM) &&
           eq1("pl",              PROP_PADDING_LEFT) &&
           eq1("padding-l",       PROP_PADDING_LEFT) &&
           eq2("margin-x",        PROP_MARGIN_LEFT,  PROP_MARGIN_RIGHT) &&
           eq2("margin-block",    PROP_MARGIN_TOP,   PROP_MARGIN_BOTTOM) &&
           eq2("mx",              PROP_MARGIN_LEFT,  PROP_MARGIN_RIGHT) &&
           eq2("inset-x",         PROP_LEFT,         PROP_RIGHT) &&
           eq2("inset-block",     PROP_TOP,          PROP_BOTTOM) &&
           eq1("inset-inline-start", PROP_LEFT) &&
           eq1("inset-inline-end",   PROP_RIGHT) &&
           eq1("inset-block-start",  PROP_TOP) &&
           eq1("inset-block-end",    PROP_BOTTOM) &&
           eq1("inline-size",     PROP_WIDTH) &&
           eq1("block-size",      PROP_HEIGHT) &&
           eq1("min-inline-size", PROP_MIN_WIDTH) &&
           eq1("max-inline-size", PROP_MAX_WIDTH) &&
           eq1("min-block-size",  PROP_MIN_HEIGHT) &&
           eq1("max-block-size",  PROP_MAX_HEIGHT) &&
           eq2("border-x",        PROP_BORDER_LEFT,  PROP_BORDER_RIGHT) &&
           eq2("border-x-width",  PROP_BORDER_LEFT_WIDTH, PROP_BORDER_RIGHT_WIDTH) &&
           eq2("border-width-y",  PROP_BORDER_TOP_WIDTH,  PROP_BORDER_BOTTOM_WIDTH) &&
           eq1("radius-tl",       PROP_BORDER_TOP_LEFT_RADIUS) &&
           eq1("radiusTL",        PROP_BORDER_TOP_LEFT_RADIUS) &&
           eq2("border-radius-t", PROP_BORDER_TOP_LEFT_RADIUS, PROP_BORDER_TOP_RIGHT_RADIUS) &&
           eq1("gap-x",           PROP_COLUMN_GAP) &&
           eq1("gap-y",           PROP_ROW_GAP) &&
           eq1("overflow-x",      PROP_OVERFLOW_X) &&
           eq1("scale-y",         PROP_SCALE_Y) &&
           eq1("translate-x",     PROP_TRANSLATE_X) &&
           eq1("skew-y",          PROP_SKEW_Y) &&
           eq1("grid-column-s",   PROP_GRID_COLUMN_START) &&
           eq1("composite",       PROP_COMPOSITE) &&
           resolve_key("nonexistent-prop") == kEmptyPack;
}
static_assert(verify_factored_keys(), "Axiom E1 Factored Root x Axis resolver compile-time verification failed");

inline void project_masks(const Bits& mask, bool isBg, u32& outRegMask, u64& outBitMask) noexcept {
    outRegMask = 0u;
    outBitMask = 0ULL;
    if (mask.empty()) return;
    outRegMask = static_cast<u32>(mask.words[0] & kDirectBlockPropMask);
    Bits rem = mask;
    rem.words[0] &= ~kDirectBlockPropMask;
    if (rem.empty()) return;
    rem.for_each_active([&](u32 id) noexcept {
        if (id < STANDARD_PROP_COUNT) {
            const Schema& s = kSchemas[id];
            outRegMask |= s.block_regs(isBg);
            outBitMask |= s.block_bits();
        }
    });
}

constexpr u16 make_prec_key(u8 origin, u16 order, bool important) noexcept {
    const u8 effOrig = (important && (origin == ORIGIN_STYLE || origin == ORIGIN_CSS))
                         ? static_cast<u8>(ORIGIN_INLINE_IMP)
                         : origin;
    return static_cast<u16>((important ? 0x8000u : 0u) |
                            (static_cast<u16>(effOrig & 0x7u) << 12u) |
                            (order & 0x0FFFu));
}

[[nodiscard]] constexpr bool is_custom_var_name(StringSpan name) noexcept {
    return name.length >= 3u && name.data && name.data[0] == '-' && name.data[1] == '-';
}

struct Bag {
    static constexpr u32 kInlineSlabCap = 1536u;
    static constexpr u32 kMaxVars       = 32u;

    struct Entry {
        u32 off  = 0u;
        u16 len  = 0u;
        u16 prec = 0u;
    };

    struct Var {
        u32 hash = 0u;
        u32 off  = 0u;
        u16 len  = 0u;
        u16 prec = 0u;
    };

    Bits found{};
    Bits important{};
    Bits hasVarRef{};
    u32 offsetStart  = 0u, offsetEnd  = 0u;
    u32 contentStart = 0u, contentEnd = 0u;
    u32 styleStart   = 0u, styleEnd   = 0u;
    u32 cssStart     = 0u, cssEnd     = 0u;
    bool hasOffset   = false;
    bool hasContent  = false;
    bool hasStyle    = false;
    bool hasCss      = false;
    u16  declSeq     = 0u;
    u8   varCount    = 0u;
    u32  slabUsed    = 0u;
    u32  heapCap     = 0u;
    AlignedPtr<char[]> heapSlab{};
    MultiArray<char, kInlineSlabCap> inlineSlab{};
    MultiArray<Entry, STANDARD_PROP_COUNT> entries{};
    MultiArray<Var, kMaxVars> vars{};

    inline void reset() noexcept {
        found.clear();
        important.clear();
        hasVarRef.clear();
        offsetStart = offsetEnd = 0u;
        contentStart = contentEnd = 0u;
        styleStart = styleEnd = 0u;
        cssStart = cssEnd = 0u;
        hasOffset = hasContent = hasStyle = hasCss = false;
        declSeq = 0u;
        varCount = 0u;
        slabUsed = 0u;
    }

    [[nodiscard]] [[gnu::always_inline]] inline const char* slab_ptr() const noexcept {
        return heapSlab ? heapSlab.get() : inlineSlab.data();
    }

    inline char* alloc_slab(u32 need) noexcept {
        if (!heapSlab && slabUsed + need <= kInlineSlabCap) {
            char* dst = inlineSlab.data() + slabUsed;
            slabUsed += need;
            return dst;
        }
        const u32 totalNeed = slabUsed + need;
        if (totalNeed > heapCap) [[unlikely]] {
            u32 newCap = (heapCap > 0u) ? (heapCap << 1u) : (kInlineSlabCap << 1u);
            while (newCap < totalNeed) newCap <<= 1u;
            AlignedPtr<char[]> next = make_unique_aligned_uninit<char[]>(newCap);
            if (!next) return nullptr;
            if (slabUsed > 0u) {
                std::memcpy(next.get(), heapSlab ? heapSlab.get() : inlineSlab.data(), slabUsed);
            }
            heapSlab = std::move(next);
            heapCap = newCap;
        }
        char* dst = heapSlab.get() + slabUsed;
        slabUsed += need;
        return dst;
    }

    [[nodiscard]] static inline bool contains_var_call(StringSpan s) noexcept {
        if (!s.data || s.length < 6u) return false;
        for (u32 i = 0u; i + 4u <= s.length; ++i) {
            if (ascii_lower(s.data[i]) == 'v' &&
                ascii_lower(s.data[i + 1u]) == 'a' &&
                ascii_lower(s.data[i + 2u]) == 'r' &&
                s.data[i + 3u] == '(') {
                return true;
            }
        }
        return false;
    }

    inline void set_var(StringSpan name, StringSpan rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        if (!is_custom_var_name(name) || !rawVal.data) return;
        bool isImp = false;
        const StringSpan clean = strip_important_suffix(rawVal, isImp);
        if (clean.length == 0u) return;
        const u32 h = fnv1a_32_n(name.data, name.length);
        const u16 newPrec = make_prec_key(origin, ++declSeq, isImp);
        for (u8 i = 0u; i < varCount; ++i) {
            if (vars[i].hash == h) {
                if (newPrec < vars[i].prec) return;
                const u32 off = slabUsed;
                char* dst = alloc_slab(clean.length + 1u);
                if (!dst) return;
                std::memcpy(dst, clean.data, clean.length);
                dst[clean.length] = '\0';
                vars[i] = Var{h, off, static_cast<u16>(clean.length > 0xFFFFu ? 0xFFFFu : clean.length), newPrec};
                return;
            }
        }
        if (varCount >= kMaxVars) return;
        const u32 off = slabUsed;
        char* dst = alloc_slab(clean.length + 1u);
        if (!dst) return;
        std::memcpy(dst, clean.data, clean.length);
        dst[clean.length] = '\0';
        vars[varCount++] = Var{h, off, static_cast<u16>(clean.length > 0xFFFFu ? 0xFFFFu : clean.length), newPrec};
    }

    [[nodiscard]] inline bool find_var(StringSpan name, StringSpan& outVal) const noexcept {
        if (!is_custom_var_name(name) || varCount == 0u) return false;
        const u32 h = fnv1a_32_n(name.data, name.length);
        const char* sl = slab_ptr();
        for (u8 i = 0u; i < varCount; ++i) {
            if (vars[i].hash == h) {
                outVal = StringSpan{sl + vars[i].off, static_cast<u32>(vars[i].len)};
                return true;
            }
        }
        return false;
    }

    // Zero-allocation recursive var(--name, fallback) expander (works inside calc(), borders, colors, etc.)
    [[nodiscard]] inline u32 expand_vars(StringSpan raw, char* dst, u32 cap, u32 depth = 0u) const noexcept {
        if (!raw.data || raw.length == 0u || !dst || cap == 0u) return 0u;
        if (depth >= 8u || !contains_var_call(raw)) {
            const u32 n = (raw.length < cap - 1u) ? raw.length : (cap - 1u);
            std::memcpy(dst, raw.data, n);
            dst[n] = '\0';
            return n;
        }
        u32 out = 0u;
        u32 i = 0u;
        while (i < raw.length && out + 1u < cap) {
            if (i + 4u <= raw.length &&
                ascii_lower(raw.data[i]) == 'v' &&
                ascii_lower(raw.data[i + 1u]) == 'a' &&
                ascii_lower(raw.data[i + 2u]) == 'r' &&
                raw.data[i + 3u] == '(') {
                u32 p = i + 4u;
                i32 d = 1;
                u32 comma = INVALID_U32;
                while (p < raw.length && d > 0) {
                    if (raw.data[p] == '(') ++d;
                    else if (raw.data[p] == ')') --d;
                    else if (raw.data[p] == ',' && d == 1 && comma == INVALID_U32) comma = p;
                    if (d > 0) ++p;
                }
                if (d == 0) {
                    const u32 nameEnd = (comma != INVALID_U32) ? comma : p;
                    const StringSpan vName = trim_span(StringSpan{raw.data + i + 4u, nameEnd - (i + 4u)});
                    StringSpan vVal{};
                    if (find_var(vName, vVal)) {
                        out += expand_vars(vVal, dst + out, cap - out, depth + 1u);
                    } else if (comma != INVALID_U32 && p > comma + 1u) {
                        const StringSpan fb = trim_span(StringSpan{raw.data + comma + 1u, p - (comma + 1u)});
                        out += expand_vars(fb, dst + out, cap - out, depth + 1u);
                    }
                    i = p + 1u;
                    continue;
                }
            }
            dst[out++] = raw.data[i++];
        }
        dst[out] = '\0';
        return out;
    }

    inline void set_raw(Id id, StringSpan clean, bool isImp, u8 origin) noexcept {
        const u16 newPrec = make_prec_key(origin, ++declSeq, isImp);
        if (found.test_bit(id) && newPrec < entries[id].prec) return;
        const u32 off = slabUsed;
        char* dst = alloc_slab(clean.length + 1u);
        if (!dst) return;
        std::memcpy(dst, clean.data, clean.length);
        dst[clean.length] = '\0';
        entries[id] = Entry{off, static_cast<u16>(clean.length > 0xFFFFu ? 0xFFFFu : clean.length), newPrec};
        found.set_bit(id);
        important.set_bit(id, isImp);
        hasVarRef.set_bit(id, contains_var_call(clean));
    }

    inline void set(Id id, StringSpan rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        if (id >= STANDARD_PROP_COUNT || !rawVal.data) return;
        bool isImp = false;
        const StringSpan clean = strip_important_suffix(rawVal, isImp);
        if (clean.length == 0u) return;
        set_raw(id, clean, isImp, origin);
    }

    inline void set_factored(KeyPack kp, StringSpan rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        if (kp == kEmptyPack || !rawVal.data) return;
        bool isImp = false;
        const StringSpan clean = strip_important_suffix(rawVal, isImp);
        if (clean.length == 0u) return;
        const Id l0 = key_lane0(kp);
        const Id l1 = key_lane1(kp);
        if (l1 >= STANDARD_PROP_COUNT) {
            if (l0 < STANDARD_PROP_COUNT) set_raw(l0, clean, isImp, origin);
            return;
        }
        StringSpan toks[4]{};
        const u32 tc = box::split_css_shorthand_tokens(clean, toks);
        if (tc == 0u) return;
        const StringSpan tok0 = toks[0];
        const StringSpan tok1 = (tc >= 2u) ? toks[1] : toks[0];
        if (l0 < STANDARD_PROP_COUNT && !tok0.empty()) set_raw(l0, tok0, isImp, origin);
        if (l1 < STANDARD_PROP_COUNT && !tok1.empty()) set_raw(l1, tok1, isImp, origin);
    }

    inline bool set_by_key(StringSpan key, StringSpan rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        const KeyPack kp = resolve_key(key);
        if (kp == kEmptyPack) return false;
        set_factored(kp, rawVal, origin);
        return true;
    }

    inline bool set_by_key(const char* key, const char* rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        if (!key || !rawVal) return false;
        return set_by_key(StringSpan::from_cstr(key), StringSpan::from_cstr(rawVal), origin);
    }

    // Resolves all pending var(--x, fallback) references in O(popcount(hasVarRef))!
    inline void resolve_vars_inplace() noexcept {
        if (hasVarRef.empty()) return;
        char tmp[512];
        Bits pending = hasVarRef;
        hasVarRef.clear();
        pending.for_each_active([&](u32 id) noexcept {
            if (!found.test_bit(id)) return;
            const Entry e = entries[id];
            const StringSpan src{slab_ptr() + e.off, static_cast<u32>(e.len)};
            const u32 n = expand_vars(src, tmp, static_cast<u32>(sizeof(tmp)));
            if (n > 0u) {
                const u32 off = slabUsed;
                char* dst = alloc_slab(n + 1u);
                if (!dst) return;
                std::memcpy(dst, tmp, n + 1u);
                entries[id] = Entry{off, static_cast<u16>(n), e.prec};
            }
        });
    }

    inline void copy_from(const Bag& o) noexcept {
        if (this == &o) return;
        reset();
        found = o.found;
        important = o.important;
        hasVarRef = o.hasVarRef;
        offsetStart = o.offsetStart; offsetEnd = o.offsetEnd;
        contentStart = o.contentStart; contentEnd = o.contentEnd;
        styleStart = o.styleStart; styleEnd = o.styleEnd;
        cssStart = o.cssStart; cssEnd = o.cssEnd;
        hasOffset = o.hasOffset; hasContent = o.hasContent;
        hasStyle = o.hasStyle; hasCss = o.hasCss;
        declSeq = o.declSeq;
        varCount = o.varCount;
        if (o.slabUsed > 0u) {
            char* dst = alloc_slab(o.slabUsed);
            if (dst) std::memcpy(dst, o.slab_ptr(), o.slabUsed);
        }
        found.for_each_active([&](u32 id) noexcept {
            entries[id] = o.entries[id];
        });
        for (u8 i = 0u; i < varCount; ++i) vars[i] = o.vars[i];
    }

    inline void merge(const Bag& overlay) noexcept {
        const char* oSlab = overlay.slab_ptr();
        for (u8 i = 0u; i < overlay.varCount; ++i) {
            const Var& ov = overlay.vars[i];
            bool updated = false;
            for (u8 j = 0u; j < varCount; ++j) {
                if (vars[j].hash == ov.hash) {
                    updated = true;
                    if (ov.prec >= vars[j].prec) {
                        const u32 off = slabUsed;
                        char* dst = alloc_slab(static_cast<u32>(ov.len) + 1u);
                        if (dst) {
                            std::memcpy(dst, oSlab + ov.off, static_cast<usize>(ov.len) + 1u);
                            vars[j] = Var{ov.hash, off, ov.len, ov.prec};
                        }
                    }
                    break;
                }
            }
            if (!updated && varCount < kMaxVars) {
                const u32 off = slabUsed;
                char* dst = alloc_slab(static_cast<u32>(ov.len) + 1u);
                if (dst) {
                    std::memcpy(dst, oSlab + ov.off, static_cast<usize>(ov.len) + 1u);
                    vars[varCount++] = Var{ov.hash, off, ov.len, ov.prec};
                }
            }
        }
        if (overlay.found.empty()) return;
        overlay.found.for_each_active([&](u32 id) noexcept {
            const Entry& oe = overlay.entries[id];
            if (found.test_bit(id) && oe.prec < entries[id].prec) return;
            const u32 off = slabUsed;
            char* dst = alloc_slab(static_cast<u32>(oe.len) + 1u);
            if (!dst) return;
            std::memcpy(dst, oSlab + oe.off, static_cast<usize>(oe.len) + 1u);
            entries[id] = Entry{off, oe.len, oe.prec};
            found.set_bit(id);
            important.set_bit(id, (oe.prec & 0x8000u) != 0u);
            hasVarRef.set_bit(id, overlay.hasVarRef.test_bit(id));
        });
    }

    [[nodiscard]] inline const Bag& cascade_with(const Bag* overlay, Bag& scratch) const noexcept {
        if (!overlay || (overlay->found.empty() && overlay->varCount == 0u)) {
            if (!hasVarRef.empty()) {
                scratch.copy_from(*this);
                scratch.resolve_vars_inplace();
                return scratch;
            }
            return *this;
        }
        scratch.copy_from(*this);
        scratch.merge(*overlay);
        scratch.resolve_vars_inplace();
        return scratch;
    }

    [[nodiscard]] [[gnu::always_inline]] inline Id best_of(Id a, Id b) const noexcept {
        const bool ha = has(a), hb = has(b);
        if (!ha && !hb) return INVALID_PROPERTY_ID;
        if (!hb) return a;
        if (!ha) return b;
        return (entries[a].prec >= entries[b].prec) ? a : b;
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has(Id id) const noexcept {
        return (id < STANDARD_PROP_COUNT) && found.test_bit(id);
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool is_important(Id id) const noexcept {
        return (id < STANDARD_PROP_COUNT) && important.test_bit(id);
    }

    [[nodiscard]] [[gnu::always_inline]] inline const char* cstr(Id id) const noexcept {
        return has(id) ? (slab_ptr() + entries[id].off) : "";
    }

    [[nodiscard]] [[gnu::always_inline]] inline StringSpan span(Id id) const noexcept {
        if (!has(id)) return StringSpan{};
        const Entry& e = entries[id];
        return StringSpan{slab_ptr() + e.off, static_cast<u32>(e.len)};
    }

    [[nodiscard]] [[gnu::always_inline]] inline u16 precedence(Id id) const noexcept {
        return has(id) ? entries[id].prec : 0u;
    }

    [[nodiscard]] inline double lead_num(Id id, double fallback) const noexcept {
        return has(id) ? parse_leading_number(span(id), fallback) : fallback;
    }

    [[nodiscard]] inline double scene_len(Id id, double ref, double fallback) const noexcept {
        double res = fallback;
        if (has(id)) (void)parse_scene_length(span(id), ref, fallback, res);
        return res;
    }
};

} // namespace prop
} // namespace stockcut
