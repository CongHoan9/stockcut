// ============================================================================
// native/timeline/position/pos.cpp
// CoreEngine - Default WASM Timeline Shell (Scene + Regime + Position)
// ============================================================================
#include "position.h"

namespace stockcut {
namespace {

struct alignas(64) Shell {
    alignas(64) Scene<>    scene{};
    alignas(64) Regime<>   regime{};
    alignas(64) Position<> position{ scene, regime };
    u32                    resetEpoch = 0u;

    Shell() noexcept {
        position.clear();
    }
};

inline Shell& default_shell() noexcept {
    static Shell shell{};
    return shell;
}

} // namespace

Scene<>& timeline_scene() noexcept {
    return default_shell().scene;
}

Regime<>& timeline_regime() noexcept {
    return default_shell().regime;
}

Position<>& timeline_position() noexcept {
    return default_shell().position;
}

void timeline_position_reset() {
    Shell& sh = default_shell();
    sh.position.clear();
    ++sh.resetEpoch;
}

u32 timeline_position_reset_epoch() noexcept {
    return default_shell().resetEpoch;
}

State<>* timeline_position_alloc_state() {
    return &default_shell().position.next_state_slot();
}

State<>* timeline_position_advance(TimePoint timeMs) {
    return &default_shell().position.advance(timeMs);
}

} // namespace stockcut
