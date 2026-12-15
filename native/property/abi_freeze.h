// ============================================================================
// native/property/abi_freeze.h
// CONVERGENCE 3: COMPILE-TIME ABI FREEZE SEAL FOR BIT_AND_REGISTER_DICTIONARY.txt
// ----------------------------------------------------------------------------
// Zero runtime structures, zero runtime cost.
// Locks every physical Block size, alignment, bit offset, register index, and
// CSS schema mapping against BIT_AND_REGISTER_DICTIONARY.txt at compile time.
// Any accidental layout drift fails compilation immediately via static_assert.
// ============================================================================
#pragma once

#include "block.h"
#include "media.h"
#include "text.h"
#include "surface.h"
#include "props.h"
#include "box.h"
#include "law.h"
#include "../core/ctrl.h"
#include "../timeline/pose.h"

namespace stockcut::abi_freeze {

// ----------------------------------------------------------------------------
// 1. FROZEN PHYSICAL BLOCK SIZES & ALIGNMENTS (BIT_AND_REGISTER_DICTIONARY 2.x)
// ----------------------------------------------------------------------------
static_assert(sizeof(get_block<MediaType::Image>) == 80  && alignof(get_block<MediaType::Image>) == 16, "Frozen ABI: Image Block = 80B");
static_assert(sizeof(get_block<MediaType::Video>) == 80  && alignof(get_block<MediaType::Video>) == 16, "Frozen ABI: Video Block = 80B");
static_assert(sizeof(get_block<MediaType::Audio>) == 80  && alignof(get_block<MediaType::Audio>) == 16, "Frozen ABI: Audio Block = 80B");
static_assert(sizeof(get_block<MediaType::Text>)  == 112 && alignof(get_block<MediaType::Text>)  == 16, "Frozen ABI: Text Block = 112B");
static_assert(sizeof(get_block<MediaType::Path>)  == 112 && alignof(get_block<MediaType::Path>)  == 16, "Frozen ABI: Path Block = 112B");
static_assert(sizeof(TextBlock)  == 112 && alignof(TextBlock)  == 16, "Frozen ABI: TextBlock = 112B");
static_assert(sizeof(Surface)    == 96  && alignof(Surface)    == 16, "Frozen ABI: Surface = 96B (Block<20,1>)");
static_assert(sizeof(CtrlNode)   == 32  && alignof(CtrlNode)   == 16, "Frozen ABI: CtrlNode = 32B");
static_assert(sizeof(Fx)         == 32  && alignof(Fx)         == 32, "Frozen ABI: Fx = 32B align32");
static_assert(sizeof(FrameBlock) == 64  && alignof(FrameBlock) == 16, "Frozen ABI: FrameBlock = 64B (Block<12,1>)");
static_assert(sizeof(AffineBox)  == 64  && alignof(AffineBox)  == 16, "Frozen ABI: AffineBox = 64B (Block<12,1>)");

// ----------------------------------------------------------------------------
// 2. FROZEN COMMON SPATIAL PREFIX (Section 2.1: Shared across ALL Media & Bake)
// ----------------------------------------------------------------------------
static_assert(reg::X0 == 0u && reg::Y0 == 1u && reg::X1 == 2u && reg::Y1 == 3u, "Frozen Prefix reg[0..3]");
static_assert(reg::ROTATE_DEG == 4u && reg::SCALE_X == 5u && reg::OPACITY == 6u, "Frozen Prefix reg[4..6]");
static_assert(reg::ANCHOR_X == 7u && reg::ANCHOR_Y == 8u, "Frozen Prefix reg[7..8]");
static_assert(reg::STROKE_WIDTH == 12u && reg::COLOR == 16u && reg::STROKE_COLOR == 17u && reg::BG_COLOR == 18u,
              "Frozen Prefix reg[12,16,17,18]");

// ----------------------------------------------------------------------------
// 3. FROZEN TEXTBLOCK REGISTERS & BITS (Section 2.3)
// ----------------------------------------------------------------------------
static_assert(text_reg::FONT_SIZE == 9u && text_reg::LINE_HEIGHT == 10u && text_reg::LETTER_SPACING == 11u &&
              text_reg::STROKE_WIDTH == 12u && text_reg::SHADOW_BLUR == 13u &&
              text_reg::SHADOW_OFFSET_X == 14u && text_reg::SHADOW_OFFSET_Y == 15u &&
              text_reg::COLOR == 16u && text_reg::STROKE_COLOR == 17u && text_reg::BG_COLOR == 18u &&
              text_reg::FONT_HASH == 19u && text_reg::FONT_WEIGHT == 20u && text_reg::WORD_GAP == 21u &&
              text_reg::FLOW_WEIGHT == 22u && text_reg::RESOLVED_FONT_ID == 23u,
              "Frozen TextBlock reg[9..23]");
static_assert(text_bit::VISIBLE == 0u && text_bit::IS_ITALIC == 1u &&
              text_bit::DECORATION_UNDERLINE == 2u && text_bit::DECORATION_STRIKE == 3u &&
              text_bit::DECORATION_SUPER == 4u && text_bit::INHERIT_COLOR == 5u &&
              text_bit::TEXT_ALIGN_LO == 6u && text_bit::TEXT_ALIGN_HI == 7u &&
              text_bit::TEXT_TRANSFORM_LO == 8u && text_bit::TEXT_TRANSFORM_HI == 9u &&
              text_bit::WHITE_SPACE_NOWRAP == 10u && text_bit::TEXT_OVERFLOW_ELLIP == 11u &&
              text_bit::CSS_HIDDEN == 12u && text_bit::FLOW_EXPLICIT_W == 13u &&
              text_bit::FONT_CATEGORY_LO == 14u && text_bit::FONT_CATEGORY_HI == 16u &&
              text_bit::LINE_COUNT_BASE == 17u,
              "Frozen TextBlock bits[0..24]");

// ----------------------------------------------------------------------------
// 4. FROZEN PATH, SURFACE, FRAMEBLOCK & AFFINEBOX (Sections 2.4, 2.6, 2.7, 2.10, 2.11)
// ----------------------------------------------------------------------------
static_assert(path_reg::STROKE_MITERLIMIT == 9u && path_reg::STROKE_DASHOFFSET == 10u &&
              path_reg::TRIM_START == 11u && path_reg::EFFECTIVE_STROKE_W == 12u &&
              path_reg::BASE_STROKE_W == 13u && path_reg::BASE_FILL_COLOR == 14u &&
              path_reg::BASE_STROKE_COLOR == 15u && path_reg::EFFECTIVE_FILL_COL == 16u &&
              path_reg::EFFECTIVE_STROKE_C == 17u && path_reg::DATA_HASH == 18u &&
              path_reg::VIEWBOX_MIN_X == 19u && path_reg::VIEWBOX_MIN_Y == 20u &&
              path_reg::VIEWBOX_MAX_X == 21u && path_reg::VIEWBOX_MAX_Y == 22u &&
              path_reg::DATA_LEN == 23u,
              "Frozen PathBlock reg[9..23]");
static_assert(path_bit::VISIBLE == 0u && path_bit::FILL_RULE == 1u &&
              path_bit::LINE_CAP_LO == 2u && path_bit::LINE_CAP_HI == 3u &&
              path_bit::LINE_JOIN_LO == 4u && path_bit::LINE_JOIN_HI == 5u &&
              path_bit::HAS_FILL == 6u && path_bit::HAS_STROKE == 7u &&
              path_bit::INHERIT_FILL == 8u && path_bit::INHERIT_STROKE == 9u &&
              path_bit::CLOSED_PATH == 10u && path_bit::CSS_HIDDEN == 12u,
              "Frozen PathBlock bits[0..12]");
static_assert(surf::reg::RADIUS_TL == 0u && surf::reg::RADIUS_TR == 1u &&
              surf::reg::RADIUS_BR == 2u && surf::reg::RADIUS_BL == 3u &&
              surf::reg::BORDER_WIDTH == 4u && surf::reg::SHADOW_BLUR == 5u &&
              surf::reg::SHADOW_OFF_X == 6u && surf::reg::SHADOW_OFF_Y == 7u &&
              surf::reg::SHADOW_SPREAD == 8u && surf::reg::OBJ_POS_X == 9u &&
              surf::reg::OBJ_POS_Y == 10u && surf::reg::BORDER_COLOR == 11u &&
              surf::reg::SHADOW_COLOR == 12u && surf::reg::CLIP_P0 == 13u &&
              surf::reg::CLIP_P1 == 14u && surf::reg::CLIP_P2 == 15u &&
              surf::reg::CLIP_P3 == 16u && surf::reg::CLIP_P4 == 17u &&
              surf::reg::MASK_HANDLE == 18u,
              "Frozen Surface reg[0..18]");
static_assert(surf::bit::FIT_LO == 0u && surf::bit::STROKE_LO == 3u &&
              surf::bit::SHADOW_IN == 5u && surf::bit::CLIP_LO == 6u &&
              surf::bit::HAS_RADIUS == 8u && surf::bit::HAS_BORDER == 9u &&
              surf::bit::HAS_SHADOW == 10u && surf::bit::HAS_CLIP == 11u &&
              surf::bit::HAS_MASK == 12u,
              "Frozen Surface bits[0..12]");
static_assert(aff_reg::ALPHA_W_X == 0u && aff_reg::BETA_W_X == 1u && aff_reg::GAMMA_W_X == 2u &&
              aff_reg::ALPHA_X == 3u && aff_reg::BETA_X == 4u && aff_reg::LAMBDA_X == 5u &&
              aff_reg::ALPHA_W_Y == 6u && aff_reg::BETA_W_Y == 7u && aff_reg::GAMMA_W_Y == 8u &&
              aff_reg::ALPHA_Y == 9u && aff_reg::BETA_Y == 10u && aff_reg::LAMBDA_Y == 11u,
              "Frozen AffineBox reg[0..11]");
static_assert(fb_reg::X0 == reg::X0 && fb_reg::Y0 == reg::Y0 &&
              fb_reg::X1 == reg::X1 && fb_reg::Y1 == reg::Y1 &&
              fb_reg::ROTATE_DEG == reg::ROTATE_DEG && fb_reg::OPACITY == reg::OPACITY &&
              fb_reg::PIVOT_X == 5u && fb_reg::PIVOT_Y == 7u &&
              fb_reg::RESOURCE_ID == 8u && fb_reg::COLOR_RGBA == 9u &&
              fb_reg::TEXT_BG == 10u && fb_reg::SHADOW_BLUR == 11u,
              "Frozen FrameBlock reg[0..11] 1:1 prefix identity");
static_assert(fb_bit::VISIBLE == 0u && fb_bit::CUSTOM_PIVOT == 1u && fb_bit::NON_ZERO_ROT == 2u &&
              fb_bit::PURE_BOX == 3u && fb_bit::HAS_SURFACE == 4u && fb_bit::HAS_SPEC == 5u &&
              fb_bit::HW_BLEND == 6u && fb_bit::NO_PULL == 7u && fb_bit::HAS_UNITS == 8u &&
              fb_bit::FLOW_TEXT == 9u && fb_bit::HAS_TEXT_BG == 10u && fb_bit::PATH_STROKE == 11u &&
              fb_bit::CAN_OPAQUE == 12u && fb_bit::HAS_PROJECT == 13u &&
              fb_bit::OPCODE_LO == 16u && fb_bit::ANIM_PLANES == 24u &&
              fb_bit::TRACK_MODE_LO == 32u && fb_bit::MEDIA_TYPE_LO == 36u && fb_bit::META_FLAGS_LO == 40u,
              "Frozen FrameBlock bits[0..55]");

// ----------------------------------------------------------------------------
// 5. FROZEN CORE CSS SCHEMA & COMPILE-TIME ABI FINGERPRINT (FNV-1a 64-bit)
// ----------------------------------------------------------------------------
static_assert(prop::STANDARD_PROP_COUNT == 187u, "Frozen CSS Core Property Count = 187");
static_assert(prop::kSurfPropBase == 24u, "Frozen Surface Band Base = 24");
static_assert(prop::INHERITABLE_PROP_COUNT == 17u, "Frozen CSS Inheritable Count = 17");

consteval u64 compute_register_abi_hash() noexcept {
    u64 h = 14695981039346656037ULL;
    auto mix = [&](u64 v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(sizeof(get_block<MediaType::Image>));
    mix(sizeof(get_block<MediaType::Video>));
    mix(sizeof(get_block<MediaType::Audio>));
    mix(sizeof(get_block<MediaType::Text>));
    mix(sizeof(get_block<MediaType::Path>));
    mix(sizeof(Surface));
    mix(sizeof(CtrlNode));
    mix(sizeof(Fx));
    mix(sizeof(FrameBlock));
    mix(sizeof(AffineBox));
    mix(prop::STANDARD_PROP_COUNT);
    mix(prop::kDirectBlockPropMask);
    for (u32 i = 0u; i < prop::STANDARD_PROP_COUNT; ++i) {
        const auto& s = prop::kSchemas[i];
        mix(static_cast<u64>(s.id));
        mix(static_cast<u64>(s.chan));
        mix(static_cast<u64>(s.slot));
        mix(static_cast<u64>(s.flags));
        mix(static_cast<u64>(s.regMask));
        mix(s.bitMask);
    }
    // Full TextBlock bits[0..24]
    mix((static_cast<u64>(text_bit::VISIBLE) << 0) |
        (static_cast<u64>(text_bit::IS_ITALIC) << 4) |
        (static_cast<u64>(text_bit::DECORATION_UNDERLINE) << 8) |
        (static_cast<u64>(text_bit::DECORATION_STRIKE) << 12) |
        (static_cast<u64>(text_bit::DECORATION_SUPER) << 16) |
        (static_cast<u64>(text_bit::INHERIT_COLOR) << 20) |
        (static_cast<u64>(text_bit::TEXT_ALIGN_LO) << 24) |
        (static_cast<u64>(text_bit::TEXT_TRANSFORM_LO) << 28) |
        (static_cast<u64>(text_bit::WHITE_SPACE_NOWRAP) << 32) |
        (static_cast<u64>(text_bit::TEXT_OVERFLOW_ELLIP) << 36) |
        (static_cast<u64>(text_bit::CSS_HIDDEN) << 40) |
        (static_cast<u64>(text_bit::FLOW_EXPLICIT_W) << 44) |
        (static_cast<u64>(text_bit::FONT_CATEGORY_LO) << 48) |
        (static_cast<u64>(text_bit::LINE_COUNT_BASE) << 56));
    // Full PathBlock reg[9..23] + bits[0..12]
    mix((static_cast<u64>(path_reg::STROKE_MITERLIMIT) << 0) |
        (static_cast<u64>(path_reg::STROKE_DASHOFFSET) << 5) |
        (static_cast<u64>(path_reg::TRIM_START) << 10) |
        (static_cast<u64>(path_reg::EFFECTIVE_STROKE_W) << 15) |
        (static_cast<u64>(path_reg::BASE_STROKE_W) << 20) |
        (static_cast<u64>(path_reg::BASE_FILL_COLOR) << 25) |
        (static_cast<u64>(path_reg::BASE_STROKE_COLOR) << 30) |
        (static_cast<u64>(path_reg::EFFECTIVE_FILL_COL) << 35) |
        (static_cast<u64>(path_reg::EFFECTIVE_STROKE_C) << 40) |
        (static_cast<u64>(path_reg::DATA_HASH) << 45) |
        (static_cast<u64>(path_reg::VIEWBOX_MIN_X) << 50) |
        (static_cast<u64>(path_reg::DATA_LEN) << 55));
    mix((static_cast<u64>(path_bit::VISIBLE) << 0) |
        (static_cast<u64>(path_bit::FILL_RULE) << 4) |
        (static_cast<u64>(path_bit::LINE_CAP_LO) << 8) |
        (static_cast<u64>(path_bit::LINE_JOIN_LO) << 12) |
        (static_cast<u64>(path_bit::HAS_FILL) << 16) |
        (static_cast<u64>(path_bit::HAS_STROKE) << 20) |
        (static_cast<u64>(path_bit::INHERIT_FILL) << 24) |
        (static_cast<u64>(path_bit::INHERIT_STROKE) << 28) |
        (static_cast<u64>(path_bit::CLOSED_PATH) << 32) |
        (static_cast<u64>(path_bit::CSS_HIDDEN) << 36));
    // Full Surface reg[0..18] + bits[0..12]
    mix((static_cast<u64>(surf::reg::RADIUS_TL) << 0) |
        (static_cast<u64>(surf::reg::BORDER_WIDTH) << 5) |
        (static_cast<u64>(surf::reg::SHADOW_BLUR) << 10) |
        (static_cast<u64>(surf::reg::OBJ_POS_X) << 15) |
        (static_cast<u64>(surf::reg::BORDER_COLOR) << 20) |
        (static_cast<u64>(surf::reg::SHADOW_COLOR) << 25) |
        (static_cast<u64>(surf::reg::CLIP_P0) << 30) |
        (static_cast<u64>(surf::reg::CLIP_P4) << 35) |
        (static_cast<u64>(surf::reg::MASK_HANDLE) << 40));
    mix((static_cast<u64>(surf::bit::FIT_LO) << 0) |
        (static_cast<u64>(surf::bit::STROKE_LO) << 4) |
        (static_cast<u64>(surf::bit::SHADOW_IN) << 8) |
        (static_cast<u64>(surf::bit::CLIP_LO) << 12) |
        (static_cast<u64>(surf::bit::HAS_RADIUS) << 16) |
        (static_cast<u64>(surf::bit::HAS_BORDER) << 20) |
        (static_cast<u64>(surf::bit::HAS_SHADOW) << 24) |
        (static_cast<u64>(surf::bit::HAS_CLIP) << 28) |
        (static_cast<u64>(surf::bit::HAS_MASK) << 32));
    // Full AffineBox reg[0..11]
    mix((static_cast<u64>(aff_reg::ALPHA_W_X) << 0) | (static_cast<u64>(aff_reg::BETA_W_X) << 4) |
        (static_cast<u64>(aff_reg::GAMMA_W_X) << 8) | (static_cast<u64>(aff_reg::ALPHA_X) << 12) |
        (static_cast<u64>(aff_reg::BETA_X) << 16) | (static_cast<u64>(aff_reg::LAMBDA_X) << 20) |
        (static_cast<u64>(aff_reg::ALPHA_W_Y) << 24) | (static_cast<u64>(aff_reg::BETA_W_Y) << 28) |
        (static_cast<u64>(aff_reg::GAMMA_W_Y) << 32) | (static_cast<u64>(aff_reg::ALPHA_Y) << 36) |
        (static_cast<u64>(aff_reg::BETA_Y) << 40) | (static_cast<u64>(aff_reg::LAMBDA_Y) << 44));
    // Full FrameBlock reg[0..11] + bits[0..55]
    mix((static_cast<u64>(fb_reg::X0) << 0) | (static_cast<u64>(fb_reg::Y0) << 4) |
        (static_cast<u64>(fb_reg::X1) << 8) | (static_cast<u64>(fb_reg::Y1) << 12) |
        (static_cast<u64>(fb_reg::ROTATE_DEG) << 16) | (static_cast<u64>(fb_reg::PIVOT_X) << 20) |
        (static_cast<u64>(fb_reg::OPACITY) << 24) | (static_cast<u64>(fb_reg::PIVOT_Y) << 28) |
        (static_cast<u64>(fb_reg::RESOURCE_ID) << 32) | (static_cast<u64>(fb_reg::COLOR_RGBA) << 36) |
        (static_cast<u64>(fb_reg::TEXT_BG) << 40) | (static_cast<u64>(fb_reg::SHADOW_BLUR) << 44));
    mix((static_cast<u64>(fb_bit::VISIBLE) << 0) | (static_cast<u64>(fb_bit::CUSTOM_PIVOT) << 4) |
        (static_cast<u64>(fb_bit::NON_ZERO_ROT) << 8) | (static_cast<u64>(fb_bit::PURE_BOX) << 12) |
        (static_cast<u64>(fb_bit::HAS_SURFACE) << 16) | (static_cast<u64>(fb_bit::HAS_SPEC) << 20) |
        (static_cast<u64>(fb_bit::HW_BLEND) << 24) | (static_cast<u64>(fb_bit::NO_PULL) << 28) |
        (static_cast<u64>(fb_bit::HAS_UNITS) << 32) | (static_cast<u64>(fb_bit::FLOW_TEXT) << 36) |
        (static_cast<u64>(fb_bit::HAS_TEXT_BG) << 40) | (static_cast<u64>(fb_bit::PATH_STROKE) << 44) |
        (static_cast<u64>(fb_bit::CAN_OPAQUE) << 48) | (static_cast<u64>(fb_bit::HAS_PROJECT) << 52));
    mix((static_cast<u64>(fb_bit::OPCODE_LO) << 0) | (static_cast<u64>(fb_bit::ANIM_PLANES) << 8) |
        (static_cast<u64>(fb_bit::TRACK_MODE_LO) << 16) | (static_cast<u64>(fb_bit::MEDIA_TYPE_LO) << 24) |
        (static_cast<u64>(fb_bit::META_FLAGS_LO) << 32));
    return h;
}

inline constexpr u64 kFrozenRegisterAbiHash         = compute_register_abi_hash();
inline constexpr u64 kExpectedFrozenRegisterAbiHash = 0x7AB72E2FBEAF986DULL;
static_assert(kFrozenRegisterAbiHash == kExpectedFrozenRegisterAbiHash,
              "ABI FREEZE VIOLATION: Register dictionary drifted from BIT_AND_REGISTER_DICTIONARY.txt!");

} // namespace stockcut::abi_freeze
