// ============================================================================
// CoreEngine - SlotTrack Implementation (Direct Evaluated Read)
// ============================================================================
#include "tracker.h"
#include "calc.h"
#include "rect.h"
#include "position.h"

namespace stockcut {

SlotTrack g_slotTracker;

SlotTrack::SlotTrack()
    : m_activeMask()
    , m_lastFrameTick(0)
{
    m_states.ensure_zeroed(MAX_TIMELINE_SLOTS);
    reset();
}

void SlotTrack::reset() {
    m_states.clear();
    m_activeMask.clear();
    m_lastFrameTick = 0;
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
    u32 frameTick,
    float stageW,
    float stageH,
    double* outDirtyBuf,
    u32 maxDirtyRects
) {
    u32 dirtyCount = 0;
    Mask<u64[], ((MAX_TIMELINE_SLOTS + 63u) / 64u)> activeVisMask{};
    Position<>* const pos = timeline_position_get_instance();
    if (pos && pos->has_items()) {
        const float scaleX = (pos->stage_w() > 0.0f) ? (stageW / pos->stage_w()) : 1.0f;
        const float scaleY = (pos->stage_h() > 0.0f) ? (stageH / pos->stage_h()) : 1.0f;
        const StateInfo<>* st = pos->state();
        activeVisMask = pos->active_items() - pos->by_type_bb<MediaType::Audio>();
        if (st) {
            activeVisMask -= st->occludedSlotsBB;
        }
        activeVisMask &= pos->eval_visible_bb();

        // 1. Newly entered slots (activeVisMask - m_activeMask): 0 64-bit limit, 0 temp mask!
        (activeVisMask - m_activeMask).for_each_active([&](u32 slot) {
            if (slot >= m_states.capacity()) [[unlikely]] m_states.ensure_zeroed(slot + 1u);
            const Vec4f& xf = pos->eval_xform4(slot);
            const EvalMeta& mt = pos->eval_meta(slot);
            Rect<float> bounds;
            bool isContinuous = false;
            u32 extraKey = 0u;
            pos->resolve_slot_visual_bounds(
                slot, stageW, stageH, scaleX, scaleY, bounds, isContinuous, extraKey);
            const float rotDeg = (pos->item(slot).type == MediaType::Text)
                ? (mt.filter > 0u ? 0.0f : static_cast<float>(mt.flags))
                : xf.x;

            SlotDelta& dst = m_states[slot][0];
            dst.x0 = bounds.x0; dst.y0 = bounds.y0; dst.x1 = bounds.x1; dst.y1 = bounds.y1;
            dst.opacity = xf.y; dst.rotDeg = rotDeg; dst.extraKey = extraKey;
            dst.seenFrame = frameTick; dst.stillN = 0; dst.active = true;
            push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, bounds.x0, bounds.y0, bounds.x1, bounds.y1);
        });

        // 2. Staying slots (activeVisMask & m_activeMask): check delta only
        (activeVisMask & m_activeMask).for_each_active([&](u32 slot) {
            if (slot >= m_states.capacity()) [[unlikely]] m_states.ensure_zeroed(slot + 1u);
            const Vec4f& xf = pos->eval_xform4(slot);
            const EvalMeta& mt = pos->eval_meta(slot);
            Rect<float> bounds;
            bool isContinuous = false;
            u32 extraKey = 0u;
            pos->resolve_slot_visual_bounds(
                slot, stageW, stageH, scaleX, scaleY, bounds, isContinuous, extraKey);
            const float rotDeg = (pos->item(slot).type == MediaType::Text)
                ? (mt.filter > 0u ? 0.0f : static_cast<float>(mt.flags))
                : xf.x;
            const float opacity = xf.y;

            SlotDelta& dst = m_states[slot][0];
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
    }

    // 3. Exited slots (m_activeMask - activeVisMask): O(popcount(exited)) across arbitrary depth
    (m_activeMask - activeVisMask).for_each_active([&](u32 slot) {
        if (slot >= m_states.capacity()) return;
        SlotDelta& dst = m_states[slot][0];
        push_rect(outDirtyBuf, dirtyCount, maxDirtyRects, dst.x0, dst.y0, dst.x1, dst.y1);
        dst.active = false;
        dst.stillN = 0;
    });

    m_activeMask = activeVisMask;
    m_lastFrameTick = frameTick;
    return dirtyCount;
}

} // namespace stockcut

extern "C" {

WASM_EXPORT(wasm_slot_tracker_reset) void wasm_slot_tracker_reset() {
    stockcut::g_slotTracker.reset();
}

WASM_EXPORT(wasm_slot_tracker_evaluate) stockcut::u32 wasm_slot_tracker_evaluate(
    stockcut::u32 frameTick, float stageW, float stageH, stockcut::u32 maxDirtyRects
) {
    using namespace stockcut;
    double* dirtyBuf = reinterpret_cast<double*>(dirty_get_buf());
    return g_slotTracker.evaluate_delta(frameTick, stageW, stageH, dirtyBuf, maxDirtyRects);
}

WASM_EXPORT(wasm_slot_tracker_get_still_n) stockcut::u32 wasm_slot_tracker_get_still_n(stockcut::u32 slot, stockcut::u32 subSlot) {
    return stockcut::g_slotTracker.get_state(slot, subSlot).stillN;
}

WASM_EXPORT(wasm_slot_tracker_get_bounds) void wasm_slot_tracker_get_bounds(
    stockcut::u32 slot, stockcut::u32 subSlot, float* out4
) {
    if (!out4) return;
    const auto& st = stockcut::g_slotTracker.get_state(slot, subSlot);
    out4[0] = st.x0;
    out4[1] = st.y0;
    out4[2] = st.x1;
    out4[3] = st.y1;
}

} // extern "C"
