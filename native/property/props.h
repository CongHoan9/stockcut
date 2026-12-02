// ============================================================================
// CoreEngine - Unified CSS Schema & Cascade Bag (Single Source of Truth)
// ----------------------------------------------------------------------------
// 1. kSchemas is the SINGLE declarative registry for all CSS properties:
//    - Auto-generates O(1) FNV-1a + exact-match compile-time lookup table kTable
//    - Auto-projects Masks -> Block / Surface registers & bits (0 manual if chains)
//    - Auto-drives generic scalar/color keyframe compilation (1,000-prop ready)
// 2. CSS Cascade Bag merges Origins + Specificities + !important in O(popcount)
// ============================================================================
#pragma once
#include "types.h"
#include "memory.h"
#include "core/hash.h"
#include "core/mark.h"
#include "core/parse.h"
#include "text.h"
#include "surface.h"
#include <array>
#include <utility>

namespace stockcut {
namespace prop {

using Id = u32;
using PropertyId = Id;
constexpr Id INVALID_PROPERTY_ID       = INVALID_U32;
constexpr u32 MAX_REGISTERED_PROPERTIES = 256;
constexpr u32 PROPERTY_NAME_MAX_LEN     = 64;

// Zero-Translation Anonymous Address Bands:
//   Band 0 ( 0..23): 1:1 physical identity with Block<24,1>::reg[0..23] (id == reg addr!)
//   Band 1 (24..36): 1:1 physical identity with Surface::reg[0..12]     (id - kSurfPropBase == surf::reg addr!)
//   Band 2+(37..139): Compound / shorthand / layout / SVG / mask properties (0 dead holes!)
inline constexpr u32 kSurfPropBase = 24u;

enum StandardPropId : Id {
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
    PROP_STROKE_WIDTH       = 12, // reg::STROKE_WIDTH (unified Text & Path)
    PROP_BLUR               = 13, // text_reg::SHADOW_BLUR
    PROP_TEXT_SHADOW        = 14, // text_reg::SHADOW_OFFSET_X/Y
    PROP_CONTENT            = 15, // Meta (text content)
    PROP_COLOR              = 16, // reg::COLOR (unified Bg, Text & Path)
    PROP_STROKE_COLOR       = 17, // reg::STROKE_COLOR (unified Text & Path)
    PROP_BACKGROUND_COLOR   = 18, // reg::BG_COLOR (unified Bg/Text)
    PROP_FONT_FAMILY        = 19, // text_reg::FONT_HASH | RESOLVED_FONT_ID
    PROP_FONT_WEIGHT        = 20, // text_reg::FONT_WEIGHT
    PROP_WORD_GAP           = 21, // text_reg::WORD_GAP
    PROP_FLOW_WEIGHT        = 22, // text_reg::FLOW_WEIGHT
    PROP_FILTER             = 23, // text_reg::RESOLVED_FONT_ID (eliminates dead slot 23!)

    // Band 1 (24..36): Direct Physical Surface::reg[0..12] Identity Addresses (id - 24 == surf::reg)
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

    // Band 8 (128..139): Visibility, Transform Splits, Text Decoration & Mask Ext (word[2])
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
    STANDARD_PROP_COUNT      = 140
};

[[nodiscard]] constexpr u32 block_reg_addr(StandardPropId id) noexcept { return static_cast<u32>(id); }
[[nodiscard]] constexpr u32 surf_reg_addr(StandardPropId id) noexcept  { return static_cast<u32>(id) - kSurfPropBase; }

inline constexpr u32 kPropWords = (static_cast<u32>(STANDARD_PROP_COUNT) + 63u) / 64u;
inline constexpr u32 kPropSlots = (static_cast<u32>(STANDARD_PROP_COUNT) + 7u) & ~7u;
using Bits     = Mask<u64[kPropWords]>;
using PropMask = Bits;

[[nodiscard]] constexpr bool is_custom_property_id(Id id) noexcept {
    return id >= STANDARD_PROP_COUNT && id != INVALID_PROPERTY_ID;
}

enum Flags : u16 {
    PROP_FLAG_NONE        = 0,
    PROP_FLAG_INHERITABLE = 1u << 0,
    PROP_FLAG_KEYFRAMABLE = 1u << 1,
    PROP_FLAG_STYLE_RULE  = 1u << 2,
    PROP_FLAG_ARRAY       = 1u << 3,
    PROP_FLAG_SURFACE     = 1u << 4, // Drives Surface Block<20, 1>
    PROP_FLAG_POS_GT0     = 1u << 5, // Clamp scalar keyframes > minimum (e.g. font-size)
    PROP_FLAG_NON_NEG     = 1u << 6, // Clamp scalar >= 0
};
using PropSchemaFlags = Flags;

enum class Channel : u8 {
    None      = 0u,
    Meta      = 1u,
    Geom      = 2u,
    Transform = 3u,
    Scalar    = 4u, // Block float register at `slot`
    Color     = 5u, // Primary Fill/Text RGBA at text_reg::COLOR
    Bg        = 6u, // Background RGBA (Bg item -> COLOR, Text item -> BG_COLOR)
    Stroke    = 7u, // Stroke RGBA at text_reg::STROKE_COLOR
    Bit       = 8u, // Block::bits bitfield at `bitMask`
    SurfReg   = 9u, // Surface float register at `slot`
    SurfColor = 10u // Surface u32 RGBA register at `slot`
};

// Cascade origins ordered strictly by CSS priority
enum Origin : u8 {
    ORIGIN_AGENT = 1u,
    ORIGIN_ITEM  = 3u,
    ORIGIN_STYLE = 4u,
    ORIGIN_CSS   = 5u,
    ORIGIN_RULE  = 6u,
    ORIGIN_INLINE_IMP = 7u
};

struct Schema {
    StandardPropId id;
    u16            flags;
    Channel        chan;
    u8             slot;    // target reg index or text_bit offset
    u32            regMask; // text_reg bitmask when mapped onto Block
    u64            bitMask; // text_bit bitmask when mapped onto Block
    const char*    kebab;
    const char*    camel;
    const char*    alias;
    const char*    alt;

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
using PropDescriptor = Schema;

namespace detail {
    constexpr u32 rbit(usize r) noexcept { return 1u << r; }
    constexpr u64 bmask(usize lo, usize w = 1u) noexcept {
        return (((w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL)) << lo);
    }
} // namespace detail

inline constexpr MultiArray<Schema, STANDARD_PROP_COUNT> kSchemas = {{
    // Band 0 (0..23): Direct Physical Block<24,1>::reg[0..23] Identity Addresses
    {PROP_LEFT,             PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::X0,                 detail::rbit(reg::X0) | detail::rbit(reg::X1),             0ULL, "left",      nullptr, nullptr, nullptr},
    {PROP_TOP,              PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::Y0,                 detail::rbit(reg::Y0) | detail::rbit(reg::Y1),             0ULL, "top",       nullptr, nullptr, nullptr},
    {PROP_WIDTH,            PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::X1,                 detail::rbit(reg::X1),                                     0ULL, "width",     nullptr, nullptr, nullptr},
    {PROP_HEIGHT,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Geom,      reg::Y1,                 detail::rbit(reg::Y1),                                     0ULL, "height",    nullptr, nullptr, nullptr},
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
    {PROP_WORD_GAP,         PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::WORD_GAP,       detail::rbit(text_reg::WORD_GAP),       0ULL, "word-gap",       "wordGap",       nullptr, nullptr},
    {PROP_FLOW_WEIGHT,      PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::FLOW_WEIGHT,    detail::rbit(text_reg::FLOW_WEIGHT),    0ULL, "flow-weight",    "flowWeight",    "flow",  nullptr},
    {PROP_FILTER,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                                             Channel::Meta,   text_reg::RESOLVED_FONT_ID, detail::rbit(text_reg::RESOLVED_FONT_ID), 0ULL, "filter",       nullptr,         nullptr, nullptr},

    // Band 1 (24..36): Direct Physical Surface::reg[0..12] Identity Addresses (id - kSurfPropBase == surf::reg)
    {PROP_BORDER_TOP_LEFT_RADIUS,     PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_TL,    0u, 0ULL, "border-top-left-radius",     "borderTopLeftRadius",     nullptr, nullptr},
    {PROP_BORDER_TOP_RIGHT_RADIUS,    PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_TR,    0u, 0ULL, "border-top-right-radius",    "borderTopRightRadius",    nullptr, nullptr},
    {PROP_BORDER_BOTTOM_RIGHT_RADIUS, PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_BR,    0u, 0ULL, "border-bottom-right-radius", "borderBottomRightRadius", nullptr, nullptr},
    {PROP_BORDER_BOTTOM_LEFT_RADIUS,  PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE | PROP_FLAG_NON_NEG, Channel::SurfReg,   surf::reg::RADIUS_BL,    0u, 0ULL, "border-bottom-left-radius",  "borderBottomLeftRadius",  nullptr, nullptr},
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
    {PROP_TRANSFORM,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,                         Channel::Transform, 0u, 0u, 0ULL, "transform",        nullptr,         nullptr,              nullptr},
    {PROP_BACKGROUND,       PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,     Channel::Bg,        reg::BG_COLOR, 0u, 0ULL, "background", nullptr,        nullptr,              nullptr},
    {PROP_TEXT_ALIGN,       PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Bit,       text_bit::TEXT_ALIGN_LO, 0u, detail::bmask(text_bit::TEXT_ALIGN_LO, 2u), "text-align", "textAlign", nullptr, nullptr},
    {PROP_TEXT_OVERFLOW,    PROP_FLAG_INHERITABLE | PROP_FLAG_STYLE_RULE,                         Channel::Meta,      0u, 0u, 0ULL, "text-overflow",    "textOverflow",  nullptr,              nullptr},
    {PROP_BORDER,           PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,     Channel::None,      0u, 0u, 0ULL, "border",           nullptr,         nullptr,              nullptr},
    {PROP_BORDER_RADIUS,    PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,     Channel::None,      0u, 0u, 0ULL, "border-radius",    "borderRadius",  nullptr,              nullptr},
    {PROP_BORDER_STYLE,     PROP_FLAG_STYLE_RULE  | PROP_FLAG_SURFACE,                            Channel::None,      0u, 0u, 0ULL, "border-style",     "borderStyle",   nullptr,              nullptr},
    {PROP_CLIP_PATH,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,     Channel::None,      0u, 0u, 0ULL, "clip-path",        "clipPath",      nullptr,              nullptr},
    {PROP_MASK_IMAGE,       PROP_FLAG_STYLE_RULE  | PROP_FLAG_SURFACE,                            Channel::Meta,      0u, 0u, 0ULL, "mask-image",       "maskImage",     "-webkit-mask-image", "webkitMaskImage"},
    {PROP_BLEND_MODE,       PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "blend-mode",       "blendMode",     "mix-blend-mode",     "mixBlendMode"},
    {PROP_TRANSFORM_ORIGIN, PROP_FLAG_STYLE_RULE,                                                 Channel::Transform, 0u, detail::rbit(reg::ANCHOR_X) | detail::rbit(reg::ANCHOR_Y), 0ULL, "transform-origin", "transformOrigin", nullptr, nullptr},

    // Band 3 (48..63): Dynamics, Audio, Timing & Metadata
    {PROP_SPIN_SPEED,    PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "spin-speed",    "spinSpeed",    "spin",       nullptr},
    {PROP_VOLUME,        PROP_FLAG_NONE,       Channel::Meta, 0u, 0u, 0ULL, "volume",        "volume",       "volunm",     nullptr},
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
    {PROP_GAP,                PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "gap",                   nullptr,               nullptr, nullptr},
    {PROP_COLUMN_GAP,         PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "column-gap",            "columnGap",           nullptr, nullptr},
    {PROP_ROW_GAP,            PROP_FLAG_STYLE_RULE,                         Channel::Geom,      0u, 0u, 0ULL, "row-gap",               "rowGap",              nullptr, nullptr},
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

    // Band 6 (88..105): Positioning, Box Model & Sizing
    {PROP_POSITION,      PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "position",       nullptr,         nullptr, nullptr},
    {PROP_RIGHT,         PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "right",          nullptr,         nullptr, nullptr},
    {PROP_BOTTOM,        PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE,Channel::Geom, 0u, 0u, 0ULL, "bottom",         nullptr,         nullptr, nullptr},
    {PROP_INSET,         PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "inset",          nullptr,         nullptr, nullptr},
    {PROP_BOX_SIZING,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "box-sizing",     "boxSizing",     nullptr, nullptr},
    {PROP_MIN_WIDTH,     PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "min-width",      "minWidth",      nullptr, nullptr},
    {PROP_MAX_WIDTH,     PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "max-width",      "maxWidth",      nullptr, nullptr},
    {PROP_MIN_HEIGHT,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "min-height",     "minHeight",     nullptr, nullptr},
    {PROP_MAX_HEIGHT,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "max-height",     "maxHeight",     nullptr, nullptr},
    {PROP_ASPECT_RATIO,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "aspect-ratio",   "aspectRatio",   nullptr, nullptr},
    {PROP_MARGIN_TOP,    PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-top",     "marginTop",     nullptr, nullptr},
    {PROP_MARGIN_RIGHT,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-right",   "marginRight",   nullptr, nullptr},
    {PROP_MARGIN_BOTTOM, PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-bottom",  "marginBottom",  nullptr, nullptr},
    {PROP_MARGIN_LEFT,   PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "margin-left",    "marginLeft",    nullptr, nullptr},
    {PROP_PADDING_TOP,   PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-top",    "paddingTop",    nullptr, nullptr},
    {PROP_PADDING_RIGHT, PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-right",  "paddingRight",  nullptr, nullptr},
    {PROP_PADDING_BOTTOM,PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-bottom", "paddingBottom", nullptr, nullptr},
    {PROP_PADDING_LEFT,  PROP_FLAG_STYLE_RULE,                        Channel::Geom, 0u, 0u, 0ULL, "padding-left",   "paddingLeft",   nullptr, nullptr},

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

    // Band 8 (128..139): Visibility, Transform Splits, Text Decoration & Mask Ext (word[2])
    {PROP_VISIBILITY,          PROP_FLAG_INHERITABLE | PROP_FLAG_KEYFRAMABLE | PROP_FLAG_STYLE_RULE, Channel::Bit,       bit::CSS_HIDDEN, 0u, detail::bmask(bit::CSS_HIDDEN, 1u), "visibility", nullptr, nullptr, nullptr},
    {PROP_BACKGROUND_SIZE,     PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-size",     "backgroundSize",     nullptr, nullptr},
    {PROP_BACKGROUND_POSITION, PROP_FLAG_STYLE_RULE,                                                 Channel::Meta,      0u, 0u, 0ULL, "background-position", "backgroundPosition", nullptr, nullptr},
    {PROP_SCALE_X,             PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::SCALE_X), 0ULL, "scale-x", "scaleX", nullptr, nullptr},
    {PROP_SCALE_Y,             PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, 0u, 0ULL, "scale-y", "scaleY", nullptr, nullptr},
    {PROP_TRANSLATE_X,         PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::X0) | detail::rbit(reg::X1), 0ULL, "translate-x", "translateX", "dx", nullptr},
    {PROP_TRANSLATE_Y,         PROP_FLAG_KEYFRAMABLE,                                                Channel::Transform, 0u, detail::rbit(reg::Y0) | detail::rbit(reg::Y1), 0ULL, "translate-y", "translateY", "dy", nullptr},
    {PROP_TEXT_DECORATION,     PROP_FLAG_STYLE_RULE,                                                 Channel::Bit,       text_bit::DECORATION_UNDERLINE, 0u, detail::bmask(text_bit::DECORATION_UNDERLINE, 3u), "text-decoration", "textDecoration", nullptr, nullptr},
    {PROP_MASK_MODE,           PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-mode",     "maskMode",     "-webkit-mask-mode",     "webkitMaskMode"},
    {PROP_MASK_SIZE,           PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-size",     "maskSize",     "-webkit-mask-size",     "webkitMaskSize"},
    {PROP_MASK_POSITION,       PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-position", "maskPosition", "-webkit-mask-position", "webkitMaskPosition"},
    {PROP_MASK_REPEAT,         PROP_FLAG_STYLE_RULE | PROP_FLAG_SURFACE,                             Channel::Meta,      0u, 0u, 0ULL, "mask-repeat",   "maskRepeat",   "-webkit-mask-repeat",   "webkitMaskRepeat"}
}};
inline constexpr auto& kPropSchemas = kSchemas;

constexpr bool verify_schemas() noexcept {
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        if (static_cast<u32>(kSchemas[i].id) != i) return false;
    }
    return true;
}
static_assert(verify_schemas(), "kSchemas must exactly match StandardPropId");

// Compile-Time Proof of Zero-Translation Identity Addressing (Band 0 == Block::reg, Band 1 == Surface::reg)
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
static_assert(verify_identity_addresses(), "Band 0/1 properties must match physical Block::reg and Surface::reg addresses 1-to-1");

// Auto-derived 64-bit mask of Band 0 properties where bit(id) == bit(Block::reg) with 0 translation!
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
static_assert(INHERITABLE_PROP_COUNT == 13, "Expected 13 CSS inheritable typography/flow/visibility properties");

constexpr MultiArray<StandardPropId, INHERITABLE_PROP_COUNT> build_inheritable_props() noexcept {
    MultiArray<StandardPropId, INHERITABLE_PROP_COUNT> out{};
    usize idx = 0u;
    for (u32 i = 0u; i < STANDARD_PROP_COUNT; ++i) {
        if ((kSchemas[i].flags & PROP_FLAG_INHERITABLE) != 0u) out[idx++] = kSchemas[i].id;
    }
    return out;
}
inline constexpr MultiArray<StandardPropId, INHERITABLE_PROP_COUNT> kInheritablePropIds = build_inheritable_props();

// Auto-sized compile-time open-addressing lookup table directly from kSchemas (0 duplicate files!)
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

#include "prop_switch.inl"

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
static_assert(verify_table(), "Compile-time property LUT kTable must resolve 100% of kSchemas names/aliases");

// Zero-Translation Bitboard Mask Projection:
// 1. All 1:1 Band-0 Block register props project in ONE single CPU AND instruction (0 loops, 0 table lookups!)
// 2. Only remaining compound / bit / bg properties iterate sparsely via pop_lsb.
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

// Single-Noun Cascade Property Bag:
// 16-bit Cascade PrecKey: [15: !important][14..12: origin][11..0: declaration order]
// Inline !important (style/css) maps to origin=7 so it beats stylesheet Rule !important (origin=6) per CSS Cascade!
constexpr u16 make_prec_key(u8 origin, u16 order, bool important) noexcept {
    const u8 effOrig = (important && (origin == ORIGIN_STYLE || origin == ORIGIN_CSS))
                         ? static_cast<u8>(ORIGIN_INLINE_IMP)
                         : origin;
    return static_cast<u16>((important ? 0x8000u : 0u) |
                            (static_cast<u16>(effOrig & 0x7u) << 12u) |
                            (order & 0x0FFFu));
}

struct Bag {
    static constexpr u32 kInlineSlabCap = 1536u;

    struct Entry {
        u32 off  = 0u;
        u16 len  = 0u;
        u16 prec = 0u;
    };

    Bits found{};
    Bits important{};
    u32 offsetStart  = 0u, offsetEnd  = 0u;
    u32 contentStart = 0u, contentEnd = 0u;
    u32 styleStart   = 0u, styleEnd   = 0u;
    u32 cssStart     = 0u, cssEnd     = 0u;
    bool hasOffset   = false;
    bool hasContent  = false;
    bool hasStyle    = false;
    bool hasCss      = false;
    u16  declSeq     = 0u;
    u32  slabUsed    = 0u;
    u32  heapCap     = 0u;
    AlignedPtr<char[]> heapSlab{};
    MultiArray<char, kInlineSlabCap> inlineSlab{};
    MultiArray<Entry, STANDARD_PROP_COUNT> entries{};

    inline void reset() noexcept {
        found.clear();
        important.clear();
        offsetStart = offsetEnd = 0u;
        contentStart = contentEnd = 0u;
        styleStart = styleEnd = 0u;
        cssStart = cssEnd = 0u;
        hasOffset = hasContent = hasStyle = hasCss = false;
        declSeq = 0u;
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

    inline void set(Id id, StringSpan rawVal, u8 origin = ORIGIN_ITEM) noexcept {
        if (id >= STANDARD_PROP_COUNT || !rawVal.data) return;
        bool isImp = false;
        const StringSpan clean = strip_important_suffix(rawVal, isImp);
        if (clean.length == 0u) return;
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
    }

    inline void copy_from(const Bag& o) noexcept {
        if (this == &o) return;
        reset();
        found = o.found;
        important = o.important;
        offsetStart = o.offsetStart; offsetEnd = o.offsetEnd;
        contentStart = o.contentStart; contentEnd = o.contentEnd;
        styleStart = o.styleStart; styleEnd = o.styleEnd;
        cssStart = o.cssStart; cssEnd = o.cssEnd;
        hasOffset = o.hasOffset; hasContent = o.hasContent;
        hasStyle = o.hasStyle; hasCss = o.hasCss;
        declSeq = o.declSeq;
        if (o.slabUsed > 0u) {
            char* dst = alloc_slab(o.slabUsed);
            if (dst) std::memcpy(dst, o.slab_ptr(), o.slabUsed);
        }
        found.for_each_active([&](u32 id) noexcept {
            entries[id] = o.entries[id];
        });
    }

    // CSS Cascade merge: higher prec (including !important / origin / order) wins in O(popcount)!
    inline void merge(const Bag& overlay) noexcept {
        if (overlay.found.empty()) return;
        const char* oSlab = overlay.slab_ptr();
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
        });
    }

    [[nodiscard]] inline const Bag& cascade_with(const Bag* overlay, Bag& scratch) const noexcept {
        if (!overlay || overlay->found.empty()) return *this;
        scratch.copy_from(*this);
        scratch.merge(*overlay);
        return scratch;
    }

    // Picks whichever property ID has higher Cascade precedence (resolves shorthands/aliases cleanly!)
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
