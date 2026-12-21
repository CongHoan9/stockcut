// ============================================================================
// CoreEngine - CutProject Coordinator Implementation (Stockfish Position Heritage)
// Unified HTML/CSS/JS/GLSL & O(Delta) IDE Tab Editing — ZERO JSON!
// ============================================================================
#include "proj.h"
#include "manager.h"
#include "templates.h"
#include "parse.h"
#include "lang/doc.h"
#include "timeline/project/compiler.h"
#include "property/props.h"
#include <cstdlib>
#include <cstring>

namespace stockcut {
namespace {
constexpr u32 CONFIG_SNAPSHOT_BUF_BYTES = 1024u;
constexpr u32 TEMPLATE_DIRTY_BIT        = 2u;
} // namespace

CutProject& CutProject::instance() noexcept {
    static CutProject project;
    return project;
}

bool CutProject::can_undo() const noexcept {
    return ProjectHistory::instance().can_undo();
}

bool CutProject::can_redo() const noexcept {
    return ProjectHistory::instance().can_redo();
}

template<>
bool CutProject::do_edit<CONFIG>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    ConfigOptionsMap& cfg = engineManager().config_options();
    if (!cfg.load_config_html(payload, len)) return false;
    lang::ide_tab_set_full(lang::TAB_CONFIG, payload, len);

    UndoNode& newSt = ProjectHistory::instance().allocate_step<CONFIG>();
    MultiArray<char, CONFIG_SNAPSHOT_BUF_BYTES> snapBuf;
    const u32 sLen = cfg.to_config_html(snapBuf.data(), CONFIG_SNAPSHOT_BUF_BYTES);
    newSt.set_snapshot(snapBuf.data(), sLen);
    newSt.dirty.clear();

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) outDirty->clear();
    return true;
}

template<>
bool CutProject::do_edit<TIMELINE>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    char* buf = lang::projectSourceBuffer();
    const u32 cap = lang::projectSourceCapacity();
    if (len >= cap) return false;

    std::memcpy(buf, payload, len);
    buf[len] = '\0';

    UndoNode& newSt = ProjectHistory::instance().allocate_step<TIMELINE>();
    newSt.set_snapshot(payload, len);
    newSt.dirty.mutatedSlotsBB = NnueBrain::instance().last_dirty_bb();
    newSt.projectKey = NnueBrain::instance().project_key();

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) *outDirty = newSt.dirty;
    return true;
}

template<>
bool CutProject::do_edit<TEMPLATE>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    lang::ide_tab_set_full(lang::TAB_STYLE, payload, len);

    UndoNode& newSt = ProjectHistory::instance().allocate_step<TEMPLATE>();
    newSt.set_snapshot(payload, len);
    newSt.dirty.clear();
    newSt.dirty.configDirtyMask |= TEMPLATE_DIRTY_BIT;

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) *outDirty = newSt.dirty;
    return true;
}

template<>
bool CutProject::do_edit<FULL_PROJECT>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    (void)engineManager().config_options().load_config_html(payload, len);

    char* buf = lang::projectSourceBuffer();
    const u32 cap = lang::projectSourceCapacity();
    if (len >= cap) return false;

    std::memcpy(buf, payload, len);
    buf[len] = '\0';

    UndoNode& newSt = ProjectHistory::instance().allocate_step<FULL_PROJECT>();
    newSt.set_snapshot(payload, len);
    newSt.dirty.mutatedSlotsBB = NnueBrain::instance().last_dirty_bb();
    newSt.projectKey = NnueBrain::instance().project_key();

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) *outDirty = newSt.dirty;
    return true;
}

template <bool IsRedo>
bool CutProject::step_edit(HistDirty* outDirty) noexcept {
    UndoNode* target = ProjectHistory::instance().step<IsRedo>();
    if (!target) return false;

    if (target->action == CONFIG) {
        if (target->snapshot) {
            engineManager().config_options().restore(target->snapshot, target->snapshotLen);
            lang::ide_tab_set_full(lang::TAB_CONFIG, target->snapshot, target->snapshotLen);
        }
        if (outDirty) outDirty->clear();
    } else if (target->action == TIMELINE || target->action == FULL_PROJECT) {
        if (target->snapshot && target->snapshotLen > 0u) {
            char* buf = lang::projectSourceBuffer();
            const u32 cap = lang::projectSourceCapacity();
            const u32 copyLen = target->snapshotLen < cap ? target->snapshotLen : cap - 1u;
            std::memcpy(buf, target->snapshot, copyLen);
            buf[copyLen] = '\0';
            const Position<>& pos = timeline_position();
            const double stageW = (pos.stage_w() > 0.0f) ? static_cast<double>(pos.stage_w()) : DEFAULT_STAGE_WIDTH;
            const double stageH = (pos.stage_h() > 0.0f) ? static_cast<double>(pos.stage_h()) : DEFAULT_STAGE_HEIGHT;
            engineManager().doProjectMove(copyLen, stageW, stageH);
        }
        if (outDirty) *outDirty = target->dirty;
    } else if (target->action == TEMPLATE) {
        if (target->snapshot && target->snapshotLen > 0u) {
            lang::ide_tab_set_full(lang::TAB_STYLE, target->snapshot, target->snapshotLen);
            const Position<>& pos = timeline_position();
            const double stageW = (pos.stage_w() > 0.0f) ? static_cast<double>(pos.stage_w()) : DEFAULT_STAGE_WIDTH;
            const double stageH = (pos.stage_h() > 0.0f) ? static_cast<double>(pos.stage_h()) : DEFAULT_STAGE_HEIGHT;
            engineManager().commitIdeTabs(stageW, stageH, false);
        }
        if (outDirty) *outDirty = target->dirty;
    }

    return true;
}

template bool CutProject::step_edit<false>(HistDirty*) noexcept;
template bool CutProject::step_edit<true>(HistDirty*) noexcept;

} // namespace stockcut
