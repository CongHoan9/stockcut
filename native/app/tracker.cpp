// ============================================================================
// CoreEngine - SlotTrack Implementation (Direct Evaluated Read)
// ============================================================================
#include "tracker.h"
#include "calc.h"
#include "rect.h"
#include "position.h"
#include "manager.h"

namespace stockcut {

SlotTrack::SlotTrack()
    : activeMask_()
    , lastFrameTick_(0)
{
    states_.ensure_zeroed(MAX_TIMELINE_SLOTS);
    reset();
}

void SlotTrack::reset() {
    states_.clear();
    activeMask_.clear();
    lastFrameTick_ = 0;
}

void SlotTrack::push_rect(double* buf, u32& count, u32 maxN, float x0, float y0, float x1, float y1) {
    if (count >= maxN) return;
    const u32 idx = count << 2;
    buf[idx + 0] = static_cast<double>(x0);
    buf[idx + 1] = static_cast<double>(y0);
    buf[idx + 2] = static_cast<double>(x1);
    buf[idx + 3] = static_cast<double>(y1);
    ++count;
}

u32 SlotTrack::evaluate_delta(
    const Position<DefaultSlotMask>& pos,
    u32 frameTick,
    float stageW,
    float stageH,
    double* outDirtyBuf,
    u32 maxDirtyRects
) {
    u32 dirtyCount = 0;
    if (pos.has_items()) {
        const float scaleX = (pos.stage_w() > 0.0f) ? (stageW / pos.stage_w()) : 1.0f;
        const float scaleY = (pos.stage_h() > 0.0f) ? (stageH / pos.stage_h()) : 1.0f;
        const StateInfo<>& st = *pos.state();
        const auto activeVisExpr =
            ((pos.active_items() - pos.by_type_bb<MediaType::Audio>()) - st.occludedSlotsBB) &
            pos.eval_visible_bb();

        // 1. Newly entered slots (activeVisExpr - activeMask_): 0 heap alloc, 0 64-bit limit!
        (activeVisExpr - activeMask_).for_each_active([&](u32 slot) {
            if (slot >= states_.capacity()) [[unlikely]] states_.ensure_zeroed(slot + 1u);
            const Vec4f& xf = pos.eval_xform4(slot);
            const EvalMeta& mt = pos.eval_meta(slot);
            Rect<float> bounds;
            bool isContinuous = false;
            u32 extraKey = 0u;
            pos.resolve_slot_visual_bounds(
                slot, stageW, stageH, scaleX, scaleY, bounds, isContinuous, extraKey);
            const float rotDeg = (pos.item(slot).type == MediaType::Text)
                ? (mt.filter > 0u ? 0.0f : static_cast<float>(mt.flags))
                : xf.x;

            SlotDelta& dst = states_[slot][0];
            dst.x0 = bounds.x0; dst.y0 = bounds.y0; dst.x1 = bounds.x1; dst.y1 = bounds.y1;
            dst.opacity = xf.y; dst.rotDeg = rotDeg; dst.extraKey = extraKey;
            dst.seenFrame = frameTick; dst.stillN = 0; dst.active = true;
            push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, bounds.x0, bounds.y0, bounds.x1, bounds.y1);
        });

        // 2. Staying slots (activeVisExpr & activeMask_): check delta only
        (activeVisExpr & activeMask_).for_each_active([&](u32 slot) {
            if (slot >= states_.capacity()) [[unlikely]] states_.ensure_zeroed(slot + 1u);
            const Vec4f& xf = pos.eval_xform4(slot);
            const EvalMeta& mt = pos.eval_meta(slot);
            Rect<float> bounds;
            bool isContinuous = false;
            u32 extraKey = 0u;
            pos.resolve_slot_visual_bounds(
                slot, stageW, stageH, scaleX, scaleY, bounds, isContinuous, extraKey);
            const float rotDeg = (pos.item(slot).type == MediaType::Text)
                ? (mt.filter > 0u ? 0.0f : static_cast<float>(mt.flags))
                : xf.x;
            const float opacity = xf.y;

            SlotDelta& dst = states_[slot][0];
            const bool moved = (abs_val(dst.x0 - bounds.x0) > SLOT_POS_MOVE_EPSILON) |
                               (abs_val(dst.y0 - bounds.y0) > SLOT_POS_MOVE_EPSILON) |
                               (abs_val(dst.x1 - bounds.x1) > SLOT_POS_MOVE_EPSILON) |
                               (abs_val(dst.y1 - bounds.y1) > SLOT_POS_MOVE_EPSILON) |
                               (abs_val(dst.opacity - opacity) > DELTA_EPSILON) |
                               (abs_val(dst.rotDeg - rotDeg) > SLOT_ROT_MOVE_EPSILON) |
                               (dst.extraKey != extraKey) |
                               isContinuous;
            if (moved) {
                push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, dst.x0, dst.y0, dst.x1, dst.y1);
                push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, bounds.x0, bounds.y0, bounds.x1, bounds.y1);
                dst.x0 = bounds.x0; dst.y0 = bounds.y0; dst.x1 = bounds.x1; dst.y1 = bounds.y1;
                dst.opacity = opacity; dst.rotDeg = rotDeg; dst.extraKey = extraKey;
                dst.stillN = 0;
            } else {
                ++dst.stillN;
            }
            dst.seenFrame = frameTick;
        });

        // 3. Exited slots (activeMask_ - activeVisExpr): O(popcount(exited)) across arbitrary depth
        (activeMask_ - activeVisExpr).for_each_active([&](u32 slot) {
            if (slot >= states_.capacity()) return;
            SlotDelta& dst = states_[slot][0];
            push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, dst.x0, dst.y0, dst.x1, dst.y1);
            dst.active = false;
            dst.stillN = 0;
        });

        activeMask_ = activeVisExpr;
    } else if (activeMask_.any()) {
        activeMask_.for_each_active([&](u32 slot) {
            if (slot >= states_.capacity()) return;
            SlotDelta& dst = states_[slot][0];
            push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, dst.x0, dst.y0, dst.x1, dst.y1);
            dst.active = false;
            dst.stillN = 0;
        });
        activeMask_.clear();
    }

    lastFrameTick_ = frameTick;
    return dirtyCount;
}

} // namespace stockcut

extern "C" {

WASM_EXPORT(wasm_slot_tracker_reset) void wasm_slot_tracker_reset() {
    stockcut::engineManager().slot_tracker().reset();
}

WASM_EXPORT(wasm_slot_tracker_evaluate) stockcut::u32 wasm_slot_tracker_evaluate(
    stockcut::u32 frameTick, float stageW, float stageH, stockcut::u32 maxDirtyRects
) {
    using namespace stockcut;
    double* dirtyBuf = reinterpret_cast<double*>(dirty_get_buf());
    return engineManager().slot_tracker().evaluate_delta(
        timeline_position(), frameTick, stageW, stageH, dirtyBuf, maxDirtyRects);
}

WASM_EXPORT(wasm_slot_tracker_get_still_n) stockcut::u32 wasm_slot_tracker_get_still_n(stockcut::u32 slot, stockcut::u32 subSlot) {
    return stockcut::engineManager().slot_tracker().get_state(slot, subSlot).stillN;
}

WASM_EXPORT(wasm_slot_tracker_get_bounds) void wasm_slot_tracker_get_bounds(
    stockcut::u32 slot, stockcut::u32 subSlot, float* out4
) {
    if (!out4) return;
    const auto& st = stockcut::engineManager().slot_tracker().get_state(slot, subSlot);
    out4[0] = st.x0;
    out4[1] = st.y0;
    out4[2] = st.x1;
    out4[3] = st.y1;
}

} // extern "C"
