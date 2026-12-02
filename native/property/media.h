// ============================================================================
// CoreEngine - Pure Anonymous Media Ontology (Media<MediaType, Block>)
// ----------------------------------------------------------------------------
// Kiến trúc Vô Danh Tuyệt Đối (Zero Decoders / Zero Symbolic Struct Wrappers):
// 1. get_block<MediaType>:
//    - Hoàn toàn KHÔNG dùng struct trung gian (No MediaTypeBlockTraits).
//    - Suy diễn kích thước Block trực tiếp tại compile-time:
//      + Text / Path: Block<24, 1>
//      + Image / Video / Audio / Background / Root: Block<16, 1>
// 2. Media<MediaType, Block>:
//    - Vỏ bọc duy nhất chứa struct Block trực tiếp cho mọi Media Type thực thụ.
//    - Đọc/ghi thuần túy qua raw address: get_value<T, Size>(addr) / set_value(addr, val).
// 3. Autonomous struct Effect (effect.h):
//    - Tách riêng biệt khỏi MediaType, nén toàn bộ metadata/thuộc tính ngoài vào Block,
//      kèm con trỏ hàm dung hợp Monoid (foldFn) O(1) không rẽ nhánh.
// Mọi quy ước địa chỉ thanh ghi reg[] và bit[] nằm duy nhất trong:
// BIT_AND_REGISTER_DICTIONARY.txt
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "block.h"
#include "../core/ctrl.h"
#include "../effect/monoid.h"

namespace stockcut {

// ============================================================================
// 1. ZERO-STRUCT COMPILE-TIME BLOCK DEDUCTION (0 STRUCT TRUNG GIAN)
// ============================================================================
template <MediaType M>
constexpr usize media_float_count() noexcept {
    if constexpr (M == MediaType::Text || M == MediaType::Path) {
        return 24;
    } else {
        return 16;
    }
}

template <MediaType M>
constexpr usize media_bit_blocks() noexcept {
    return 1;
}

template <MediaType M>
using get_block = Block<media_float_count<M>(), media_bit_blocks<M>()>;

// ============================================================================
// 2. CẤU TRÚC MEDIA VÔ DANH (MEDIA<MEDIATYPE, BLOCK>)
// Kế thừa trực tiếp Block + 3 Compile-Time Physics Masks cho Keyframe<Media<M>>:
// - kLerpMask  : Thanh ghi float liên tục (Horner SIMD128 FMA)
// - kColorMask : Thanh ghi u32 RGBA8 (4-lane SIMD128 u8x4 lerp)
// - kStepMask  : Thanh ghi u32 rời rạc (Hash, Font ID, Weight -> Step semantics)
// ============================================================================
template <MediaType M, usize FloatCount>
consteval u64 media_lerp_mask_lo() noexcept {
    if constexpr (M == MediaType::Path) {
        return 0x00783FFFULL; // 0..13 (spatial, strokeW..trimStart) + 19..22 (viewBox)
    } else if constexpr (M == MediaType::Text || FloatCount >= 24u) {
        return 0x0060FFFFULL; // 0..15 (spatial, fontSize..shadowOffY) + 21..22 (wordGap, clipProgress)
    } else {
        return 0x0000FFFFULL; // 0..15 continuous floats
    }
}

template <MediaType M, usize FloatCount>
consteval u64 media_color_mask_lo() noexcept {
    if constexpr (M == MediaType::Path) {
        return 0x0003C000ULL; // 14..17 (base/effective fill & stroke RGBA8)
    } else if constexpr (M == MediaType::Text || FloatCount >= 24u) {
        return 0x00070000ULL; // 16..18 (color, strokeColor, shadow/bgColor RGBA8)
    } else {
        return 0ULL;
    }
}

template <MediaType M, usize FloatCount>
consteval u64 media_step_mask_lo() noexcept {
    if constexpr (M == MediaType::Path) {
        return 0x00840000ULL; // 18 (dataHash), 23 (dataLen)
    } else if constexpr (M == MediaType::Text || FloatCount >= 24u) {
        return 0x00980000ULL; // 19 (fontHash), 20 (fontWeight u32), 23 (resolvedFontId)
    } else {
        return 0ULL;
    }
}

template <MediaType M, typename B = get_block<M>>
struct alignas(alignof(B)) Media : public B {
    static constexpr MediaType mediaType = M;
    static constexpr Mask<u64[B::kRegBlocks]> kLerpMask  = Mask<u64[B::kRegBlocks]>(media_lerp_mask_lo<M, B::kFloatCount>());
    static constexpr Mask<u64[B::kRegBlocks]> kColorMask = Mask<u64[B::kRegBlocks]>(media_color_mask_lo<M, B::kFloatCount>());
    static constexpr Mask<u64[B::kRegBlocks]> kStepMask  = Mask<u64[B::kRegBlocks]>(media_step_mask_lo<M, B::kFloatCount>());
};

// ----------------------------------------------------------------------------
// 3. UNIVERSAL ANONYMOUS REGISTER & BIT MAP (SHARED IDENTICAL ADDRESSES ACROSS
//    ALL MEDIATYPES — Image, Video, Background, Text, Path, Root!)
// Grouped by 16-byte SIMD128 Vec4f lanes for 1-instruction L1 loads/stores:
//   Vec4[0] ( 0.. 3): Spatial AABB      [X0, Y0, X1, Y1]
//   Vec4[1] ( 4.. 7): Core Transform    [ROTATE_DEG, SCALE_X, OPACITY, ANCHOR_X]
//   Vec4[2] ( 8..11): AnchorY + Domain  [ANCHOR_Y, <media-specific 9..11>]
//   Vec4[3] (12..15): Stroke + Aux      [STROKE_WIDTH, <media-specific 13..15>]
//   Vec4[4] (16..19): Unified RGBA8     [COLOR, STROKE_COLOR, BG_COLOR, <19>]
//   Vec4[5] (20..23): Discrete / Meta   [<media-specific 20..23>]
// ----------------------------------------------------------------------------
namespace reg {
    constexpr usize X0           = 0;  // Spatial AABB x0 (All Visual MediaTypes)
    constexpr usize Y0           = 1;  // Spatial AABB y0 (All Visual MediaTypes)
    constexpr usize X1           = 2;  // Spatial AABB x1 (All Visual MediaTypes)
    constexpr usize Y1           = 3;  // Spatial AABB y1 (All Visual MediaTypes)
    constexpr usize ROTATE_DEG   = 4;  // Rotation in degrees (All Visual MediaTypes)
    constexpr usize SCALE_X      = 5;  // Scale factor X (All Visual MediaTypes)
    constexpr usize OPACITY      = 6;  // Opacity 0.0 .. 1.0 (All Visual MediaTypes)
    constexpr usize ANCHOR_X     = 7;  // Transform origin X [0..1] (All Visual MediaTypes)
    constexpr usize ANCHOR_Y     = 8;  // Transform origin Y [0..1] (All Visual MediaTypes)
    constexpr usize STROKE_WIDTH = 12; // Unified stroke width (Text & Path share reg 12!)
    constexpr usize COLOR        = 16; // Primary Fill / Text / Bg RGBA8 (0xAABBGGRR)
    constexpr usize STROKE_COLOR = 17; // Stroke RGBA8 (0xAABBGGRR)
    constexpr usize BG_COLOR     = 18; // Secondary / Exterior Background RGBA8 (0xAABBGGRR)
} // namespace reg

namespace bit {
    constexpr usize VISIBLE      = 0;  // Universal visibility bit (All MediaTypes)
    constexpr usize CSS_HIDDEN   = 12; // Universal visibility:hidden / display:none bit
} // namespace bit

// ----------------------------------------------------------------------------
// 4. CANONICAL REGISTER & BIT CONSTANTS CHO MEDIA<MEDIATYPE::PATH>
// Inherits universal reg::* & bit::* (0 duplicate definitions, unified reg 12/16/17!)
// ----------------------------------------------------------------------------
namespace path_reg {
    using reg::X0;
    using reg::Y0;
    using reg::X1;
    using reg::Y1;
    using reg::ROTATE_DEG;
    using reg::SCALE_X;
    using reg::OPACITY;
    using reg::ANCHOR_X;
    using reg::ANCHOR_Y;
    using reg::STROKE_WIDTH;                  // 12 — unified with text_reg::STROKE_WIDTH!
    constexpr usize STROKE_MITERLIMIT  = 9;   // CSS stroke-miterlimit (Vec4[2].y)
    constexpr usize STROKE_DASHOFFSET  = 10;  // CSS stroke-dashoffset (Vec4[2].z)
    constexpr usize TRIM_START         = 11;  // Vector path trim start (Vec4[2].w)
    constexpr usize EFFECTIVE_STROKE_W = reg::STROKE_WIDTH; // 12 — runtime resolved stroke width
    constexpr usize BASE_STROKE_W      = 13;  // Original authored stroke-width
    constexpr usize BASE_FILL_COLOR    = 14;  // Base fill color (u32 RGBA)
    constexpr usize BASE_STROKE_COLOR  = 15;  // Base stroke color (u32 RGBA)
    constexpr usize EFFECTIVE_FILL_COL = reg::COLOR;        // 16 — unified with text_reg::COLOR!
    constexpr usize EFFECTIVE_STROKE_C = reg::STROKE_COLOR; // 17 — unified with text_reg::STROKE_COLOR!
    constexpr usize DATA_HASH          = 18;  // 32-bit FNV-1a hash of SVG d string
    constexpr usize VIEWBOX_MIN_X      = 19;  // ViewBox minX
    constexpr usize VIEWBOX_MIN_Y      = 20;  // ViewBox minY
    constexpr usize VIEWBOX_MAX_X      = 21;  // ViewBox maxX
    constexpr usize VIEWBOX_MAX_Y      = 22;  // ViewBox maxY
    constexpr usize DATA_LEN           = 23;  // Length of SVG d string
}

namespace path_bit {
    using bit::VISIBLE;
    constexpr usize FILL_RULE          = 1;  // 0 = NonZero, 1 = EvenOdd
    constexpr usize LINE_CAP_LO        = 2;  // 2 bits: 0 = Butt, 1 = Round, 2 = Square
    constexpr usize LINE_CAP_HI        = 3;
    constexpr usize LINE_JOIN_LO       = 4;  // 2 bits: 0 = Miter, 1 = Round, 2 = Bevel
    constexpr usize LINE_JOIN_HI       = 5;
    constexpr usize HAS_FILL           = 6;  // 1 if fill is enabled
    constexpr usize HAS_STROKE         = 7;  // 1 if stroke is enabled
    constexpr usize INHERIT_FILL       = 8;  // 1 if fill is inherited from Style/Role
    constexpr usize INHERIT_STROKE     = 9;  // 1 if stroke is inherited from Style/Role
    constexpr usize CLOSED_PATH        = 10; // 1 if path has Z/z closed loop
    using bit::CSS_HIDDEN;                   // 12 — unified with text_bit::CSS_HIDDEN!
}

} // namespace stockcut
