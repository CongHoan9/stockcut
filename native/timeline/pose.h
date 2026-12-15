// ============================================================================
// native/timeline/pose.h
// CoreEngine - Pure SoA Evaluated Frame Pose (Box / Xform / Meta / Mask::Bank)
// ----------------------------------------------------------------------------
// Single-Noun Architecture:
//   - Pose<Mask>::Meta : 16B per-slot resource / filter / opcode / flags / blur
//   - Pose<Mask>::View : Non-owning C++ zero-copy view over SoA planes
//   - Pose<Mask>::Abi  : 32B WASM ABI descriptor for JS Debug Inspector
//   - Pose<Mask>::mask : Contiguous Mask::Bank storing 8 runtime bit-planes
// ============================================================================
#pragma once

#include "../core/types.h"
#include "../core/consts.h"
#include "../core/ds.h"
#include "../core/mask.h"
#include "../core/concepts.h"
#include "../geom/rect.h"
#include "../property/block.h"
#include "../property/law.h"
#include <cstring>
#include <type_traits>

namespace stockcut {

// ============================================================================
// CONVERGENCE 2: UNIFIED FLAT FRAME UNIFORM BLOCK (64B = 1 L1 CACHELINE)
// Physical ABI frozen in BIT_AND_REGISTER_DICTIONARY.txt (Section 2.10) &
// native/property/abi_freeze.h. Zero bespoke struct (pure Block<12, 1> alias).
// ============================================================================
using FrameBlock = Block<12, 1>;
static_assert(sizeof(FrameBlock) == 64 && alignof(FrameBlock) == 16 &&
              std::is_standard_layout_v<FrameBlock> && std::is_trivially_copyable_v<FrameBlock>,
              "FrameBlock must be exactly 64 bytes (1 L1 cacheline, GPU Uniform Buffer layout)");

namespace fb_bit {
    constexpr usize VISIBLE       = 0u;  // 1b: Evaluated viewport visibility (Pose::Visible)
    constexpr usize CUSTOM_PIVOT  = 1u;  // 1b: Custom transform-origin active (Pose::Pivot)
    constexpr usize NON_ZERO_ROT  = 2u;  // 1b: Non-zero rotation (Pose::Rot)
    constexpr usize PURE_BOX      = 3u;  // 1b: Pure-AABB moving quad (Regime::PureBox)
    constexpr usize HAS_SURFACE   = 4u;  // 1b: Slot owns CSS Surface (Scene::surfaces)
    constexpr usize HAS_SPEC      = 5u;  // 1b: Slot has Specs GPU FX / cancel / auxMask
    constexpr usize HW_BLEND      = 6u;  // 1b: Slot has non-Normal hardware blend
    constexpr usize NO_PULL       = 7u;  // 1b: UnifiedPull exclusion flag
    constexpr usize HAS_UNITS     = 8u;  // 1b: Slot has unit::Arena Grid/Unit decomposition
    constexpr usize FLOW_TEXT     = 9u;  // 1b: Unified TextFlow autonomous spans
    constexpr usize HAS_TEXT_BG   = 10u; // 1b: Non-transparent text background color
    constexpr usize PATH_STROKE   = 11u; // 1b: Path stroke enabled (path_bit::HAS_STROKE)
    constexpr usize CAN_OPAQUE    = 12u; // 1b: Static opaque eligibility (0 Spec/Units/Surf/Blend conflicts)
    constexpr usize HAS_PROJECT   = 13u; // 1b: Slot has Projective-stage GPU FX (Spec::has_project)
    constexpr usize OPCODE_LO     = 16u; // 8b [16..23]: CMD_DRAW_*
    constexpr usize ANIM_PLANES   = 24u; // 8b [24..31]: Regime::Slot::animPlanes (Plane::*)
    constexpr usize TRACK_MODE_LO = 32u; // 4b [32..35]: TrackMode
    constexpr usize MEDIA_TYPE_LO = 36u; // 4b [36..39]: MediaType
    constexpr usize META_FLAGS_LO = 40u; // 16b [40..55]: Pose::Meta::flags
} // namespace fb_bit

namespace fb_reg {
    constexpr usize X0          = 0u;  // f32: evaluated x0 (matches reg::X0)
    constexpr usize Y0          = 1u;  // f32: evaluated y0 (matches reg::Y0)
    constexpr usize X1          = 2u;  // f32: evaluated x1 (matches reg::X1)
    constexpr usize Y1          = 3u;  // f32: evaluated y1 (matches reg::Y1)
    constexpr usize ROTATE_DEG  = 4u;  // f32: evaluated rotation degrees (matches reg::ROTATE_DEG)
    constexpr usize PIVOT_X     = 5u;  // f32: custom pivot X
    constexpr usize OPACITY     = 6u;  // f32: evaluated opacity (matches reg::OPACITY)
    constexpr usize PIVOT_Y     = 7u;  // f32: custom pivot Y
    constexpr usize RESOURCE_ID = 8u;  // u32 (bit_cast): resourceId / texture handle
    constexpr usize COLOR_RGBA  = 9u;  // u32 (bit_cast): pre-resolved RGBA8 color (incl. Bass & Style)
    constexpr usize TEXT_BG     = 10u; // u32 (bit_cast): pre-resolved text background RGBA8
    constexpr usize SHADOW_BLUR = 11u; // f32: evaluated shadow blur
} // namespace fb_reg

namespace pose {
struct alignas(16) Meta {
    u32   resourceId; // 0..3:   RGBA color or texture handle at time T
    u32   filter;     // 4..7:   Packed mask / reveal filter
    u16   opCode;     // 8..9:   CMD_DRAW_*
    u16   flags;      // 10..11: Rotate packed / progress permille
    float shadowBlur; // 12..15: Live animated text shadow blur
};
static_assert(law::Packet<Meta> && sizeof(Meta) == 16,
              "Pose::Meta must be a 16-byte SIMD packet (4 slots / L1 cacheline)");

struct View {
    const Vec4f* box;
    const Vec4f* xform;
    const Meta*  meta;
    u32          capacity;
};

struct alignas(8) Abi {
    u32 box4Ptr;      // 0..3:   Vec4f*      (16B/slot: x0, y0, x1, y1)
    u32 xform4Ptr;    // 4..7:   Vec4f*      (16B/slot: rotDeg, opacity, pivotOx, pivotOy)
    u32 metaPtr;      // 8..11:  Pose::Meta* (16B/slot: resourceId, filter, opCode, flags, shadowBlur)
    u32 slotCap;      // 12..15: live slot capacity
    u32 visWordsPtr;  // 16..19: u64* Pose::Visible row words
    u32 dynWordsPtr;  // 20..23: u64* Pose::Dyn row words
    u32 zRankPtr;     // 24..27: SlotIdx* slotToRank
    u32 visDepth;     // 28..31: word count per bit row
};
static_assert(sizeof(Abi) == 32 && std::is_standard_layout_v<Abi>);
} // namespace pose

template <law::Bitset Mask = DefaultSlotMask>
struct alignas(64) Pose {
    using Meta = pose::Meta;
    using View = pose::View;
    using Abi  = pose::Abi;
    static constexpr usize CAPACITY    = Mask::BITS;
    static constexpr usize BLOCK_COUNT = Mask::BLOCK_COUNT;
    static constexpr u32   kFixedWords = static_cast<u32>(BLOCK_COUNT);

    template <typename T>
    using SlotVec   = std::conditional_t<Mask::kIsDynamic, MultiArray<T[], CAPACITY>, MultiArray<T, CAPACITY>>;
    using Bank      = typename stockcut::Mask<u64[], BLOCK_COUNT>::Bank;
    using ViewMask  = stockcut::Mask<u64*, BLOCK_COUNT>;
    using ConstMask = stockcut::Mask<const u64*, BLOCK_COUNT>;

    enum Bit : u32 {
        Visible   = 0u,
        Init      = 1u,
        Pivot     = 2u,
        Rot       = 3u,
        Dyn       = 4u,
        Ramp      = 5u,
        PrevKf      = 6u,
        WarmDirty   = 7u,
        BakeDirty   = 8u, // Pull-cleared LiveBlock sync dirty bits (Axiom F5)
        RenderDirty = 9u, // Pull-cleared QuadStream/Render consumer dirty bits (Axiom F5)
        BitCount    = 10u
    };

    SlotVec<Vec4f>      box;       // Plane 0 (HOTTEST, 16B/slot): [x0, y0, x1, y1]
    SlotVec<Vec4f>      xform;     // Plane 1 (WARM,    16B/slot): [rotDeg, opacity, pivotOx, pivotOy]
    SlotVec<Meta>       meta;      // Plane 2 (COLD,    16B/slot): [resourceId, filter, opCode, flags, shadowBlur]
    SlotVec<u32>        slotStamp; // Per-slot sync stamp vs Scene::stamp
    SlotVec<FrameBlock> bake;      // Unified Flat Pre-Decoded Frame Uniform Buffer (64B Block<12,1>/slot)
    Bank                mask;      // Plane 3 (BITS): 10 contiguous runtime bit-planes
    mutable Abi         abi{};     // Zero-copy WASM ABI descriptor
    u32                 bakeSceneEpoch = INVALID_U32;
    u32                 bakeTopoEpoch  = INVALID_U32;
    u32                 bakeSpecsEpoch = INVALID_U32;
    u32                 bakeUnitsEpoch = INVALID_U32;
    bool                bakeFullDirty  = true;

    [[nodiscard]] [[gnu::always_inline]] inline const FrameBlock* baked_blocks() const noexcept {
        return bake.data();
    }
    inline void invalidate_bake() noexcept {
        bakeFullDirty  = true;
        bakeSceneEpoch = INVALID_U32;
        bakeTopoEpoch  = INVALID_U32;
        bakeSpecsEpoch = INVALID_U32;
        bakeUnitsEpoch = INVALID_U32;
    }

    [[nodiscard]] [[gnu::always_inline]] inline ViewMask row(Bit b) noexcept {
        return mask[static_cast<u32>(b)];
    }
    [[nodiscard]] [[gnu::always_inline]] inline ConstMask row(Bit b) const noexcept {
        return mask[static_cast<u32>(b)];
    }

    inline void clear(u32 capSlots) noexcept {
        const u32 maskDepth = (capSlots + 63u) >> 6;
        if constexpr (Mask::kIsDynamic) {
            box.ensure_zeroed(capSlots);
            xform.ensure_zeroed(capSlots);
            meta.ensure_zeroed(capSlots);
            slotStamp.ensure_zeroed(capSlots);
            bake.ensure_zeroed(capSlots);
        }
        std::memset(box.data(), 0, static_cast<usize>(capSlots) * sizeof(Vec4f));
        std::memset(xform.data(), 0, static_cast<usize>(capSlots) * sizeof(Vec4f));
        std::memset(meta.data(), 0, static_cast<usize>(capSlots) * sizeof(Meta));
        std::memset(slotStamp.data(), 0, static_cast<usize>(capSlots) * sizeof(u32));
        std::memset(bake.data(), 0, static_cast<usize>(capSlots) * sizeof(FrameBlock));
        mask.reshape(static_cast<u32>(BitCount), maskDepth);
        mask.clear_all();
        invalidate_bake();
    }

    inline void grow(u32 oldCap, u32 newCap) noexcept {
        if constexpr (Mask::kIsDynamic) {
            box.ensure_zeroed(newCap);
            xform.ensure_zeroed(newCap);
            meta.ensure_zeroed(newCap);
            slotStamp.ensure_zeroed(newCap);
            bake.ensure_zeroed(newCap);
            for (u32 i = oldCap; i < newCap; ++i) {
                box[i]       = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                xform[i]     = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                meta[i]      = Meta{0u, 0u, 0u, 0u, 0.0f};
                slotStamp[i] = 0u;
                bake[i].clear();
            }
            mask.reshape(static_cast<u32>(BitCount), (newCap + 63u) >> 6);
            invalidate_bake();
        }
    }

    inline void reset_slot(u32 slot) noexcept {
        box[slot]       = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        xform[slot]     = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        meta[slot]      = Meta{0u, 0u, 0u, 0u, 0.0f};
        slotStamp[slot] = 0u;
        bake[slot].clear();
        row(Visible).clear_bit(slot);
        row(Init).clear_bit(slot);
        row(Pivot).clear_bit(slot);
        row(Rot).clear_bit(slot);
        row(Dyn).clear_bit(slot);
        row(BakeDirty).set_bit(slot);
        row(RenderDirty).set_bit(slot);
    }

    inline void clear_eval_visibility() noexcept {
        mask.clear_rows(static_cast<u32>(Visible), 2u);
    }

    [[nodiscard]] [[gnu::always_inline]] inline View view(u32 capSlots) const noexcept {
        return View{ box.data(), xform.data(), meta.data(), capSlots };
    }

    [[nodiscard]] inline const Abi* fill_abi(u32 capSlots, const void* zRankPtr) const noexcept {
        abi.box4Ptr     = static_cast<u32>(reinterpret_cast<usize>(box.data()));
        abi.xform4Ptr   = static_cast<u32>(reinterpret_cast<usize>(xform.data()));
        abi.metaPtr     = static_cast<u32>(reinterpret_cast<usize>(meta.data()));
        abi.slotCap     = capSlots;
        abi.visWordsPtr = static_cast<u32>(reinterpret_cast<usize>(row(Visible).data()));
        abi.dynWordsPtr = static_cast<u32>(reinterpret_cast<usize>(row(Dyn).data()));
        abi.zRankPtr    = static_cast<u32>(reinterpret_cast<usize>(zRankPtr));
        abi.visDepth    = mask.stride_depth();
        return &abi;
    }
};

} // namespace stockcut
