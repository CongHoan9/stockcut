// ============================================================================
// native/property/text.h
// PURE ANONYMOUS TEXT ONTOLOGY (CANH GIOI VO DANH TUYET DOI)
// ----------------------------------------------------------------------------
// Tuân thủ 100% BIT_AND_REGISTER_DICTIONARY.txt:
// 1. TextBlock = Block<24, 1> (112 bytes)
// 2. Không struct trung gian, không typed wrappers lãng phí.
// 3. Đọc/ghi trực tiếp qua register & bit addresses.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "block.h"
#include "media.h"

namespace stockcut {

// ----------------------------------------------------------------------------
// 1. CANONICAL REGISTER & BIT ADDRESSES CHO TEXTBLOCK = BLOCK<24, 1>
// Inherits universal stockcut::reg & stockcut::bit (SSOT — zero duplication!)
// ----------------------------------------------------------------------------
namespace text_reg {
    using reg::X0;
    using reg::Y0;
    using reg::X1;
    using reg::Y1;
    using reg::ROTATE_DEG;
    using reg::SCALE_X;
    using reg::OPACITY;
    using reg::ANCHOR_X;
    using reg::ANCHOR_Y;
    constexpr usize FONT_SIZE           = 9;  // Font size in pixels (CSC 1920x1080)
    constexpr usize LINE_HEIGHT         = 10; // Line height ratio (e.g. 1.25f)
    constexpr usize LETTER_SPACING      = 11; // Letter spacing in pixels
    using reg::STROKE_WIDTH;                  // 12 — unified across Text & Path
    constexpr usize SHADOW_BLUR         = 13; // Shadow blur radius
    constexpr usize SHADOW_OFFSET_X     = 14; // Shadow offset X
    constexpr usize SHADOW_OFFSET_Y     = 15; // Shadow offset Y
    using reg::COLOR;                         // 16 — unified primary RGBA8
    using reg::STROKE_COLOR;                  // 17 — unified stroke RGBA8
    using reg::BG_COLOR;                      // 18 — unified exterior background RGBA8
    constexpr usize SHADOW_COLOR        = reg::BG_COLOR; // 18 — alias for shadow/exterior bg
    constexpr usize FONT_HASH           = 19; // FNV-1a hash of font family string (u32)
    constexpr usize FONT_WEIGHT         = 20; // Font weight 100..900 (float / u32)
    constexpr usize WORD_GAP            = 21; // Optional extra gap between Text spans (px, default 0)
    constexpr usize FLOW_WEIGHT         = 22; // Continuous keyframeable inline flow weight [0..1] (default 1)
    constexpr usize RESOLVED_FONT_ID    = 23; // Pre-baked font file ID (u32)

    // Register mask of text attributes that require HarfBuzz glyph reshaping when animated
    constexpr u32 kShapeRegMask =
        (1u << FONT_SIZE) | (1u << LINE_HEIGHT) | (1u << LETTER_SPACING) |
        (1u << FONT_HASH) | (1u << FONT_WEIGHT) | (1u << WORD_GAP) | (1u << RESOLVED_FONT_ID);
}

namespace text_bit {
    using bit::VISIBLE;                       // 0 — unified across all MediaTypes
    constexpr usize IS_ITALIC           = 1;  // Italic flag (0/1)
    constexpr usize DECORATION_UNDERLINE= 2;  // TextDecoration underline
    constexpr usize DECORATION_STRIKE   = 3;  // TextDecoration strikethrough
    constexpr usize DECORATION_SUPER    = 4;  // TextDecoration superscript
    constexpr usize INHERIT_COLOR       = 5;  // 1 = inherit from active Background
    constexpr usize TEXT_ALIGN_LO       = 6;  // 2 bits: 0=Left, 1=Center, 2=Right, 3=Justify
    constexpr usize TEXT_ALIGN_HI       = 7;
    constexpr usize TEXT_TRANSFORM_LO   = 8;  // 2 bits: 0=None, 1=Uppercase, 2=Lowercase, 3=Capitalize
    constexpr usize TEXT_TRANSFORM_HI   = 9;
    constexpr usize WHITE_SPACE_NOWRAP  = 10; // 0=normal (wrap), 1=nowrap (single line)
    constexpr usize TEXT_OVERFLOW_ELLIP = 11; // 0=clip, 1=ellipsis ("hel...")
    using bit::CSS_HIDDEN;                    // 12 — unified visibility:hidden / display:none
    constexpr usize FLOW_EXPLICIT_W     = 13; // 1=explicit CSS width set
    constexpr usize FONT_CATEGORY_LO    = 14; // 3 bits: 0=Sans, 1=Serif, 2=Mono, 3=Condensed, 4=Script
    constexpr usize FONT_CATEGORY_MD    = 15;
    constexpr usize FONT_CATEGORY_HI    = 16;
    constexpr usize LINE_COUNT_BASE     = 17; // 8 bits lineCount (17..24)
}

namespace TextDecoration {
    constexpr u8 None          = 0;
    constexpr u8 Underline     = 1u << 0;
    constexpr u8 Strikethrough = 1u << 1;
    constexpr u8 Superscript   = 1u << 2;
    constexpr u8 Mask          = Underline | Strikethrough | Superscript;
}

} // namespace stockcut
