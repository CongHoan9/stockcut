// ============================================================================
// CoreEngine - Central Project Coordinator (Stockfish Position Heritage)
// ============================================================================
#pragma once

#include "types.h"
#include "undo.h"
#include "nnue.h"

namespace stockcut {

class CutProject {
public:
    static CutProject& instance() noexcept;

    template <EditAction Action>
    bool do_edit(const char* payload, u32 len, HistDirty* outDirty = nullptr) noexcept;

    template <bool IsRedo>
    bool step_edit(HistDirty* outDirty = nullptr) noexcept;

    bool can_undo() const noexcept;
    bool can_redo() const noexcept;

private:
    CutProject() noexcept = default;
};

inline CutProject& cutProject() noexcept {
    return CutProject::instance();
}

template<>
bool CutProject::do_edit<CONFIG>(const char* payload, u32 len, HistDirty* outDirty) noexcept;

template<>
bool CutProject::do_edit<TIMELINE>(const char* payload, u32 len, HistDirty* outDirty) noexcept;

template<>
bool CutProject::do_edit<TEMPLATE>(const char* payload, u32 len, HistDirty* outDirty) noexcept;

template<>
bool CutProject::do_edit<FULL_PROJECT>(const char* payload, u32 len, HistDirty* outDirty) noexcept;

inline bool dispatch_do_edit(u32 actionType, const char* payload, u32 len, HistDirty* outDirty = nullptr) noexcept {
    static_assert(TIMELINE == 0u && TEMPLATE == 1u && CONFIG == 2u && FULL_PROJECT == 3u && EDIT_ACTION_NB == 4u,
                  "EditAction dense ordinal LUT invariant");
    using EditFn = bool (*)(const char*, u32, HistDirty*) noexcept;
    static constexpr MultiArray<EditFn, EDIT_ACTION_NB> kEditLut = {{
        +[](const char* p, u32 l, HistDirty* d) noexcept { return cutProject().do_edit<TIMELINE>(p, l, d); },
        +[](const char* p, u32 l, HistDirty* d) noexcept { return cutProject().do_edit<TEMPLATE>(p, l, d); },
        +[](const char* p, u32 l, HistDirty* d) noexcept { return cutProject().do_edit<CONFIG>(p, l, d); },
        +[](const char* p, u32 l, HistDirty* d) noexcept { return cutProject().do_edit<FULL_PROJECT>(p, l, d); }
    }};
    return (actionType < static_cast<u32>(EDIT_ACTION_NB))
        ? kEditLut[actionType](payload, len, outDirty)
        : false;
}

} // namespace stockcut
