// ============================================================================
// CoreEngine - CutProject Coordinator Implementation (Stockfish Position Heritage)
// ============================================================================
#include "proj.h"
#include "manager.h"
#include "templates.h"
#include "parse.h"
#include "timeline/project/compiler.h"
#include "timeline/project/json.h"
#include "property/props.h"
#include <cstdlib>
#include <cstring>

namespace stockcut {
namespace {
constexpr u32 CONFIG_SNAPSHOT_BUF_BYTES = 1024u;
constexpr u32 TEMPLATE_DIRTY_BIT        = 2u;

inline bool isReservedTemplateKey(const char* key) noexcept {
    return cstr_equal(key, "name") || cstr_equal(key, "id") ||
           cstr_equal(key, "class") || cstr_equal(key, "type") ||
           cstr_equal(key, "parent");
}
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
    if (!cfg.load_json(payload, len)) return false;

    UndoNode& newSt = ProjectHistory::instance().allocate_step<CONFIG>();
    MultiArray<char, CONFIG_SNAPSHOT_BUF_BYTES> snapBuf;
    const u32 sLen = cfg.to_json(snapBuf.data(), CONFIG_SNAPSHOT_BUF_BYTES);
    newSt.set_snapshot(snapBuf.data(), sLen);
    newSt.dirty.clear();

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) outDirty->clear();
    return true;
}

template<>
bool CutProject::do_edit<TIMELINE>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    char* buf = timeline::project::projectJsonBuffer();
    const u32 cap = timeline::project::projectJsonCapacity();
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

    UndoNode& newSt = ProjectHistory::instance().allocate_step<TEMPLATE>();
    newSt.set_snapshot(payload, len);
    newSt.dirty.clear();
    newSt.dirty.configDirtyMask |= TEMPLATE_DIRTY_BIT;

    timeline::project::JsonReader json(payload, len);
    if (json.isObjectDocument()) {
        u32 nameStart = 0, nameEnd = 0;
        MultiArray<char, 64> tmplName;
        tmplName[0] = '\0';
        if (json.field(0, "name", nameStart, nameEnd) ||
            json.field(0, "id", nameStart, nameEnd) ||
            json.field(0, "class", nameStart, nameEnd)) {
            json.readStringValue(nameStart, nameEnd, tmplName.data(), tmplName.size());
        }

        auto& tmplArena = timeline::project::defaultCompiler().templates();
        TemplateNode* target = tmplArena.find_template(tmplName.data());
        if (target) {
            prop::Bits diffMask;
            u32 cursor = 1;
            while (cursor < len - 1) {
                u32 kStart = 0, kEnd = 0, vStart = 0, vEnd = 0;
                if (!json.nextObjectField(cursor, len - 1, kStart, kEnd, vStart, vEnd)) break;
                MultiArray<char, 48> key;
                key[0] = '\0';
                u32 keyLen = 0u;
                json.readStringValue(kStart, kEnd, key.data(), static_cast<u32>(key.size()), keyLen);
                if (isReservedTemplateKey(key.data())) continue;

                MultiArray<char, 64> val;
                val[0] = '\0';
                u32 valLen = 0u;
                json.readStringValue(vStart, vEnd, val.data(), static_cast<u32>(val.size()), valLen);
                bool isImp = false;
                const StringSpan cleanVal = strip_important_suffix(StringSpan{val.data(), valLen}, isImp);
                if (isImp && cleanVal.length < val.size()) {
                    std::memmove(val.data(), cleanVal.data, cleanVal.length);
                    val[cleanVal.length] = '\0';
                }
                double numVal = 0.0;
                bool isNum = json.numberField(0, key.data(), numVal);
                if (!isNum && isImp && !cleanVal.empty()) {
                    char* endP = nullptr;
                    const double parsed = std::strtod(val.data(), &endP);
                    if (endP && endP != val.data() && (*endP == '\0' || std::strcmp(endP, "px") == 0)) {
                        numVal = parsed;
                        isNum = true;
                    }
                }

                const prop::Id pId = prop::lookup(StringSpan{key.data(), keyLen});
                if (pId < TemplateNode::MAX_PROPS) {
                    if (isNum) {
                        target->set_defined_property<true>(pId, key.data(), val.data(), numVal, isImp);
                    } else {
                        target->set_defined_property<false>(pId, key.data(), val.data(), 0.0, isImp);
                    }
                    diffMask.set_bit(pId);
                }
            }

            DefaultSlotMask mutatedSlots;
            tmplArena.update_template_diff(target, diffMask, mutatedSlots);
            newSt.dirty.mutatedSlotsBB |= mutatedSlots;
        }
    }

    ProjectHistory::instance().commit_step(newSt);
    if (outDirty) *outDirty = newSt.dirty;
    return true;
}

template<>
bool CutProject::do_edit<FULL_PROJECT>(const char* payload, u32 len, HistDirty* outDirty) noexcept {
    if (!payload || len == 0u) return false;

    engineManager().config_options().load_json(payload, len);

    char* buf = timeline::project::projectJsonBuffer();
    const u32 cap = timeline::project::projectJsonCapacity();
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
        }
        if (outDirty) outDirty->clear();
    } else if (target->action == TIMELINE || target->action == FULL_PROJECT) {
        if (target->snapshot && target->snapshotLen > 0u) {
            char* buf = timeline::project::projectJsonBuffer();
            const u32 cap = timeline::project::projectJsonCapacity();
            const u32 copyLen = target->snapshotLen < cap ? target->snapshotLen : cap - 1u;
            std::memcpy(buf, target->snapshot, copyLen);
            buf[copyLen] = '\0';
            const Position<>& pos = timeline_position();
            const double stageW = (pos.stage_w() > 0.0f) ? static_cast<double>(pos.stage_w()) : DEFAULT_STAGE_WIDTH;
            const double stageH = (pos.stage_h() > 0.0f) ? static_cast<double>(pos.stage_h()) : DEFAULT_STAGE_HEIGHT;
            engineManager().doProjectJsonMove(copyLen, stageW, stageH);
        }
        if (outDirty) *outDirty = target->dirty;
    } else if (target->action == TEMPLATE) {
        if (outDirty) *outDirty = target->dirty;
    }

    return true;
}

template bool CutProject::step_edit<false>(HistDirty*) noexcept;
template bool CutProject::step_edit<true>(HistDirty*) noexcept;

} // namespace stockcut
