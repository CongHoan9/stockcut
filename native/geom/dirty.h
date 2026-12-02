#pragma once
#include "types.h"
#include "ds.h"
#include "timeline/bitboard.h"
#include "core/diff.h"

namespace stockcut {

// ============================================================================
// CoreEngine - FrameDirty (Stockfish-Style Differential Hot Path Engine)
// ----------------------------------------------------------------------------
// [KỸ THUẬT STOCKFISH ĐỒNG BỘ]:
// 1. Kế thừa từ Differential<Mask<Blocks>, Bitboard>:
//    - entities : Mask các slot có tọa độ, thuộc tính thực sự thay đổi (dirtySlotsBB).
//    - bounds   : Lưới 8x8 các ô gạch bị bẩn trên màn hình 1920x1080 (dirtyTilesBB).
// 2. Dual-Axis Dynamic Bitboards (ByDynamicNatureBB & ByDynamicAxisBB):
//    - Phân tách rõ Dynamic Bản Chất (IntrinsicDynamic: Video, Audio, Effect, Spin, Bass)
//      và Dynamic Keyframe (KeyframeDynamic: các slot đang có keyframe/reveal biến đổi).
//    - Loại trừ hoàn toàn Audio khỏi dirtyTilesBB thị giác.
// 3. 8x8 Screen Tile Grid (SpatialTileBB): Toàn bộ trạng thái bẩn của màn hình
//    1920x1080 gói gọn trong 1 số nguyên 64-bit (1 ô gạch = 240x135 px).
// 4. O(1) Scissor Box Generation: Builtins __builtin_ctzll / __builtin_clzll
//    chuyển đổi 64-bit bitboard thành glScissor box trong < 10 nanoseconds.
// ============================================================================
template <usize Slots = MAX_TIMELINE_SLOTS, typename SpatialT = Bitboard>
struct alignas(64) FrameDirty : public Differential<Mask<u64[], ((Slots + 63u) / 64u)>, SpatialT> {
    using Base = Differential<Mask<u64[], ((Slots + 63u) / 64u)>, SpatialT>;
    using SlotMask = Mask<u64[], ((Slots + 63u) / 64u)>;

    // 1. Dấu chân không gian của từng slot (Spatial<8,8> / Bitboard hoặc Spatial<16,16> — mở rộng vô hạn!)
    MultiArray<SpatialT[], Slots> layerTilesBB;
    MultiArray<SpatialT[], Slots> prevLayerTilesBB;
    // Sparse masks tracking only touched slots for O(activeLayers) frame begin instead of O(capacity) memset/memcpy
    SlotMask touchedSlotsMask{};
    SlotMask prevTouchedMask{};

    // Persistent FBO seed metadata (dùng cho cập nhật từng phần không mất dấu chân)
    u32 seededW = 0u;
    u32 seededH = 0u;
    u32 lastRootColorPacked = 0u;
    bool seeded = false;

    // Toạ độ Scissor Box đã tính toán sẵn cho OpenGL (8x8 bounding scissor path)
    double scissorX = 0.0;
    double scissorY = 0.0;
    double scissorW = 0.0;
    double scissorH = 0.0;
    bool hasScissor = false;
    bool isFullRedraw = true;
    bool forceFullRedraw = true;

    FrameDirty() noexcept {
        layerTilesBB.ensure_zeroed(static_cast<u32>(Slots));
        prevLayerTilesBB.ensure_zeroed(static_cast<u32>(Slots));
    }

    inline void ensure_slot_capacity(u32 needed) noexcept {
        if (needed > layerTilesBB.capacity()) [[unlikely]] {
            layerTilesBB.ensure_zeroed(needed);
            prevLayerTilesBB.ensure_zeroed(needed);
        }
    }

    [[nodiscard]] inline SpatialT& dirty_tiles_bb() noexcept { return this->bounds; }
    [[nodiscard]] inline const SpatialT& dirty_tiles_bb() const noexcept { return this->bounds; }
    [[nodiscard]] inline SlotMask& dirty_slots_bb() noexcept { return this->entities; }
    [[nodiscard]] inline const SlotMask& dirty_slots_bb() const noexcept { return this->entities; }

    // O(activeLayers) sparse frame transition: rolls current -> prev and zeroes only touched slots!
    inline void begin_frame(u32 slotCap) noexcept {
        ensure_slot_capacity(slotCap);
        Base::clear();
        (prevTouchedMask - touchedSlotsMask).for_each_active([&](u32 s) noexcept {
            prevLayerTilesBB[s].clear();
        });
        touchedSlotsMask.for_each_active([&](u32 s) noexcept {
            prevLayerTilesBB[s] = layerTilesBB[s];
            layerTilesBB[s].clear();
        });
        prevTouchedMask = touchedSlotsMask;
        touchedSlotsMask.clear();
        scissorX = scissorY = scissorW = scissorH = 0.0;
        hasScissor = false;
        isFullRedraw = forceFullRedraw;
    }

    inline void begin_seed(u32 slotCap) noexcept {
        ensure_slot_capacity(slotCap);
        touchedSlotsMask.for_each_active([&](u32 s) noexcept { layerTilesBB[s].clear(); });
        prevTouchedMask.for_each_active([&](u32 s) noexcept { prevLayerTilesBB[s].clear(); });
        touchedSlotsMask.clear();
        prevTouchedMask.clear();
    }

    inline void seed_slot_tiles(u32 slot, const SpatialT& tiles) noexcept {
        assert(slot < layerTilesBB.capacity());
        layerTilesBB[slot] |= tiles;
        prevLayerTilesBB[slot] |= tiles;
        touchedSlotsMask.set_bit(slot);
        prevTouchedMask.set_bit(slot);
    }

    inline void mark_seed(u32 w, u32 h, u32 rootColorPacked) noexcept {
        seeded = true;
        seededW = w;
        seededH = h;
        lastRootColorPacked = rootColorPacked;
    }

    [[nodiscard]] inline bool matches_seed(u32 w, u32 h, u32 rootColorPacked) const noexcept {
        return seeded && seededW == w && seededH == h && lastRootColorPacked == rootColorPacked;
    }

    inline void invalidate_seed() noexcept {
        seeded = false;
        seededW = 0u;
        seededH = 0u;
        lastRootColorPacked = 0u;
        touchedSlotsMask.for_each_active([&](u32 s) noexcept { layerTilesBB[s].clear(); });
        prevTouchedMask.for_each_active([&](u32 s) noexcept { prevLayerTilesBB[s].clear(); });
        touchedSlotsMask.clear();
        prevTouchedMask.clear();
    }

    inline void mark_slot_tiles(u32 slot, const SpatialT& tiles) noexcept {
        assert(slot < layerTilesBB.capacity());
        layerTilesBB[slot] |= tiles;
        touchedSlotsMask.set_bit(slot);
    }

    template <detail::BitSource ChangedSrc>
    [[nodiscard]] inline SpatialT accumulate_dirty(const ChangedSrc& movingSlots) noexcept {
        SpatialT acc{};
        const u32 cap = layerTilesBB.capacity();
        const SlotMask changed = movingSlots | (touchedSlotsMask ^ prevTouchedMask);
        changed.for_each_active([&](u32 s) noexcept {
            if (s < cap) {
                acc |= layerTilesBB[s];
                acc |= prevLayerTilesBB[s];
            }
        });
        this->bounds = acc;
        this->epoch++;
        return acc;
    }

    inline void clear_all() noexcept {
        this->clear();
        prevLayerTilesBB.clear();
        prevTouchedMask.clear();
        seeded = false;
        seededW = 0u;
        seededH = 0u;
        lastRootColorPacked = 0u;
        scissorX = scissorY = scissorW = scissorH = 0.0;
        hasScissor = false;
        isFullRedraw = true;
        forceFullRedraw = true;
    }

    inline void clear() noexcept {
        Base::clear();
        layerTilesBB.clear();
        touchedSlotsMask.clear();
        scissorX = scissorY = scissorW = scissorH = 0.0;
        hasScissor = false;
        isFullRedraw = forceFullRedraw;
    }

    // Kiểm tra xem slot có giao cắt với ô gạch bẩn không (0 modulo wrap, 0 giới hạn 256)
    [[nodiscard]] inline bool is_slot_dirty(u32 slot) const noexcept {
        assert(slot < layerTilesBB.capacity());
        if constexpr (std::is_same_v<SpatialT, Bitboard>) {
            const u64 slotMask = layerTilesBB[slot].value | prevLayerTilesBB[slot].value;
            return isFullRedraw | ((slotMask & this->bounds.value) != 0ULL);
        } else {
            return isFullRedraw || (layerTilesBB[slot] | prevLayerTilesBB[slot]).intersects(this->bounds);
        }
    }

    // Kiểm tra xem slot có hoàn toàn tĩnh trong frame này không
    [[nodiscard]] inline bool is_slot_static(u32 slot) const noexcept {
        return !this->is_entity_dirty(slot);
    }

    // Tính toán lại dirtyTilesBB bằng Lazy 1-Pass BitExpr (0 copy, 0 malloc, hỗ trợ mọi BitSource)
    template <detail::BitSource DirtySrc = SlotMask, detail::BitSource ExclSrc = SlotMask>
    inline void eval_dirty(
        double W,
        double H,
        const DirtySrc& stepDirtySlots = SlotMask{},
        const ExclSrc& excludedNonVisual = SlotMask{}
    ) noexcept requires std::is_same_v<SpatialT, Bitboard> {
        assert(W > 0.0 && H > 0.0);
        // Loại trừ tuyệt đối Audio khỏi dấu chân gạch 2D của layer
        this->entities = stepDirtySlots - excludedNonVisual;
        u64 accumulatedTiles = 0ULL;
        const u32 tileCap = layerTilesBB.capacity();
        this->entities.for_each_active([&](u32 slot) {
            assert(slot < tileCap);
            accumulatedTiles |= (layerTilesBB[slot].value | prevLayerTilesBB[slot].value);
        });

        const bool isForce = forceFullRedraw;
        forceFullRedraw = false;

        // Nếu force full redraw: coi như toàn bộ 64 ô bị bẩn
        const u64 forceMask = static_cast<u64>((static_cast<i64>(isForce) << 63) >> 63);
        const SpatialBit64 effectiveSpatial(accumulatedTiles | forceMask);
        u32 cMinU = 0u, rMinU = 0u, cMaxU = 0u, rMaxU = 0u;
        const bool hasTiles = effectiveSpatial.bounding_tile_box(cMinU, rMinU, cMaxU, rMaxU);
        const int cMin = static_cast<int>(cMinU);
        const int cMax = static_cast<int>(cMaxU);
        const int rMin = static_cast<int>(rMinU);
        const int rMax = static_cast<int>(rMaxU);
        this->bounds = Bitboard(hasTiles ? SpatialBit64::from_tile_box(cMinU, rMinU, cMaxU, rMaxU).value : 0ULL);

        const int count = static_cast<int>(BitOps<u64>::popcount64(this->bounds.value));
        // Full redraw nếu bị force hoặc diện tích bẩn >= DIRTY_TILE_FULL_THRESHOLD (7/8 màn hình)
        const bool fullRedrawCond = isForce | (count >= DIRTY_TILE_FULL_THRESHOLD);
        const bool scissorCond = hasTiles & (!fullRedrawCond);

        isFullRedraw = fullRedrawCond;
        hasScissor = scissorCond;

        const double tileW = W * 0.125;
        const double tileH = H * 0.125;

        // Đại số trọng số (Algebraic Weights) gán scissor box không cần if:
        const double fFull = static_cast<double>(fullRedrawCond);
        const double fScis = static_cast<double>(scissorCond);

        scissorX = (cMin * tileW) * fScis;
        scissorY = (H - (rMax + 1) * tileH) * fScis;
        scissorW = (W * fFull) + ((cMax - cMin + 1) * tileW) * fScis;
        scissorH = (H * fFull) + ((rMax - rMin + 1) * tileH) * fScis;
        this->epoch++;
    }
};

// Singleton / Global Spatial Frame Dirties Instance
inline FrameDirty<MAX_TIMELINE_SLOTS>& frame_dirty() noexcept {
    static FrameDirty<MAX_TIMELINE_SLOTS> instance;
    return instance;
}

} // namespace stockcut
