// ============================================================================
// CoreEngine - SlotTrack (Stockfish-Grade Zero-Map Delta Tracker)
// ============================================================================
#pragma once

#include "types.h"
#include "shared.h"
#include "ds.h"
#include "mask.h"
#include "concepts.h"

namespace stockcut {

constexpr u32   SLOT_TRACKER_SUBSLOTS    = 2u;
constexpr u32   SLOT_TRACKER_MASK        = MAX_TIMELINE_SLOTS - 1u;
constexpr float SLOT_POS_MOVE_EPSILON    = 0.5f;
constexpr float SLOT_ROT_MOVE_EPSILON    = 0.01f;

struct alignas(16) SlotDelta {
    float x0;
    float y0;
    float x1;
    float y1;
    float opacity;
    float rotDeg;
    float spinDeg;
    u32   extraKey;
    u32   seenFrame;
    u32   stillN;
    bool  active;
};

template <law::Bitset Mask> class Position;

class SlotTrack {
public:
    using SlotPair = MultiArray<SlotDelta, SLOT_TRACKER_SUBSLOTS>;

    SlotTrack();
    void reset();

    u32 evaluate_delta(
        const Position<DefaultSlotMask>& pos,
        u32 frameTick,
        float stageW,
        float stageH,
        double* outDirtyBuf,
        u32 maxDirtyRects
    );

    const SlotDelta& get_state(u32 slot, u32 subSlot) const {
        static constexpr SlotDelta kZero{};
        return (slot < states_.capacity()) ? states_[slot][subSlot & 1u] : kZero;
    }

    static void push_rect(double* buf, u32& count, u32 maxN, float x0, float y0, float x1, float y1);

private:
    MultiArray<SlotPair[], MAX_TIMELINE_SLOTS> states_;
    Mask<u64[], ((MAX_TIMELINE_SLOTS + 63u) / 64u)> activeMask_;
    u32 lastFrameTick_ = 0;
};

} // namespace stockcut
