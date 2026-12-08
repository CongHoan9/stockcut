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
#include <cstring>
#include <type_traits>

namespace stockcut {

namespace detail {
struct PoseTypes {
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
};
} // namespace detail

template <law::Bitset Mask = DefaultSlotMask>
struct alignas(64) Pose : detail::PoseTypes {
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
        PrevKf    = 6u,
        WarmDirty = 7u,
        BitCount  = 8u
    };

    SlotVec<Vec4f> box;       // Plane 0 (HOTTEST, 16B/slot): [x0, y0, x1, y1]
    SlotVec<Vec4f> xform;     // Plane 1 (WARM,    16B/slot): [rotDeg, opacity, pivotOx, pivotOy]
    SlotVec<Meta>  meta;      // Plane 2 (COLD,    16B/slot): [resourceId, filter, opCode, flags, shadowBlur]
    SlotVec<u32>   slotStamp; // Per-slot sync stamp vs Scene::stamp
    Bank           mask;      // Plane 3 (BITS): 8 contiguous runtime bit-planes
    mutable Abi    abi{};     // Zero-copy WASM ABI descriptor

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
        }
        std::memset(box.data(), 0, static_cast<usize>(capSlots) * sizeof(Vec4f));
        std::memset(xform.data(), 0, static_cast<usize>(capSlots) * sizeof(Vec4f));
        std::memset(meta.data(), 0, static_cast<usize>(capSlots) * sizeof(Meta));
        std::memset(slotStamp.data(), 0, static_cast<usize>(capSlots) * sizeof(u32));
        mask.reshape(static_cast<u32>(BitCount), maskDepth);
        mask.clear_all();
    }

    inline void grow(u32 oldCap, u32 newCap) noexcept {
        if constexpr (Mask::kIsDynamic) {
            box.ensure_zeroed(newCap);
            xform.ensure_zeroed(newCap);
            meta.ensure_zeroed(newCap);
            slotStamp.ensure_zeroed(newCap);
            for (u32 i = oldCap; i < newCap; ++i) {
                box[i]       = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                xform[i]     = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
                meta[i]      = Meta{0u, 0u, 0u, 0u, 0.0f};
                slotStamp[i] = 0u;
            }
            mask.reshape(static_cast<u32>(BitCount), (newCap + 63u) >> 6);
        }
    }

    inline void reset_slot(u32 slot) noexcept {
        box[slot]       = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        xform[slot]     = Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        meta[slot]      = Meta{0u, 0u, 0u, 0u, 0.0f};
        slotStamp[slot] = 0u;
        row(Visible).clear_bit(slot);
        row(Init).clear_bit(slot);
        row(Pivot).clear_bit(slot);
        row(Rot).clear_bit(slot);
        row(Dyn).clear_bit(slot);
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
