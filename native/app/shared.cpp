// ============================================================================
// CoreEngine - Shared State & Master Clock Driver
// ============================================================================
#include "shared.h"
#include "position.h"
#include "telemetry.h"
#include "manager.h"

namespace stockcut {

namespace {
struct alignas(64) SharedClockShell {
    alignas(64) SharedState state = {
        .currentTimeMs       = 0.0,
        .projectDurationMs   = DEFAULT_PROJECT_DURATION_MS,
        .playbackState       = PLAYBACK_STOPPED,
        .activeItemsCount    = 0,
        .activeMask          = 0ULL,
        .frameIndex          = 0,
        .playbackRate        = 1.0f,
        .commandCount        = 0,
        .zobristHashLow      = 0,
        .zobristHashHigh     = 0,
        .renderDecision      = 0,
        .flags               = SHARED_FLAG_NONE,
        .activeBgColorRgba   = 0,
        .activeTextColorRgba = 0,
        .activeBassHitIdx    = 0,
        .stateTransferPolicy = static_cast<u32>(Transfer::FullTransfer),
        .gpuUploadedBytes    = 0,
        .gpuTransferCmdCount = 0,
        .dirtyPagesSynced    = 0,
        .dirtySlotsMaskLo    = 0,
        .dirtySlotsMaskHi    = 0,
        .ufeDrawCalls        = 0,
        .ufeStageFxCount     = 0,
        .ufeBloomOps         = 0,
        .ufeCpuFolded        = 0,
        .ufeDirectPullFrames = 0,
        .activeQuadCount     = 0,
        .activeVisualCount   = 0,
        .abiRevision         = 2
    };
    alignas(64) RenderState renderState{};
    alignas(64) law::Clock masterClock{};

    inline void publish_clock() noexcept {
        masterClock.frameCounter = state.frameIndex;
        masterClock.publish(
            state.playbackState == PLAYBACK_PLAYING,
            state.currentTimeMs,
            0.0,
            state.projectDurationMs,
            state.playbackRate,
            state.flags
        );
    }
};

inline SharedClockShell& shared_clock_shell() noexcept {
    static SharedClockShell shell{};
    return shell;
}
} // namespace

SharedState* engine_get_shared_state() {
    return &shared_clock_shell().state;
}

law::Clock* engine_get_master_clock() {
    return &shared_clock_shell().masterClock;
}

RenderState* render_state() {
    return &shared_clock_shell().renderState;
}

template <bool EmitQuadStream, bool BumpFrameIndex>
static u32 sync_clock_position(double timeMs) {
    SharedClockShell& sh = shared_clock_shell();
    Position<>& pos = timeline_position();
    StateInfo<>& nextSt = *timeline_position_advance(static_cast<i64>(timeMs));
    u32 cmdCount = 0u;
    if constexpr (EmitQuadStream) {
        cmdCount = engineManager().gpuQuadStream().build_from_position(pos, nextSt);
        sh.state.commandCount = cmdCount;
    }
    sh.state.activeMask = nextSt.activeBB.word(0);
    sh.state.activeItemsCount = nextSt.activeCount;
    if constexpr (BumpFrameIndex) {
        ++sh.state.frameIndex;
    }
    return cmdCount;
}

template <bool EmitQuadStream>
static u32 tick_clock(double deltaMs) {
    SharedClockShell& sh = shared_clock_shell();
    if (sh.state.playbackState == PLAYBACK_PLAYING) {
        sh.state.currentTimeMs += deltaMs * static_cast<double>(sh.state.playbackRate);
        if (sh.state.projectDurationMs > 0.0 && sh.state.currentTimeMs >= sh.state.projectDurationMs) {
            sh.state.currentTimeMs = 0.0;
            sh.state.flags |= SHARED_FLAG_LOOPED;
            timeline_position().invalidate_history();
            engineManager().gpuQuadStream().reset();
        }
    }
    Telemetry& telem = *telemetry_get_ptr();
    telem.nowMs = sh.state.currentTimeMs;
    telem.flags = (sh.state.playbackState == PLAYBACK_PLAYING) ? 1u : 0u;
    const u32 cmdCount = sync_clock_position<EmitQuadStream, true>(sh.state.currentTimeMs);
    sh.publish_clock();
    return cmdCount;
}

} // namespace stockcut

using namespace stockcut;

extern "C" {

WASM_EXPORT(wasm_get_shared_state_ptr) SharedState* wasm_get_shared_state_ptr() {
    return &shared_clock_shell().state;
}

WASM_EXPORT(wasm_get_master_clock_ptr) law::Clock* wasm_get_master_clock_ptr() {
    return &shared_clock_shell().masterClock;
}

WASM_EXPORT(wasm_clock_play) void wasm_clock_play() {
    SharedClockShell& sh = shared_clock_shell();
    sh.state.playbackState = PLAYBACK_PLAYING;
    sh.publish_clock();
}

WASM_EXPORT(wasm_clock_pause) void wasm_clock_pause() {
    SharedClockShell& sh = shared_clock_shell();
    sh.state.playbackState = PLAYBACK_PAUSED;
    sh.publish_clock();
}

WASM_EXPORT(wasm_clock_stop) void wasm_clock_stop() {
    SharedClockShell& sh = shared_clock_shell();
    sh.state.playbackState = PLAYBACK_STOPPED;
    sh.state.currentTimeMs = 0.0;
    sh.publish_clock();
}

WASM_EXPORT(wasm_clock_set_rate) void wasm_clock_set_rate(float rate) {
    if (rate > 0.0f && rate <= MAX_PLAYBACK_RATE) {
        SharedClockShell& sh = shared_clock_shell();
        sh.state.playbackRate = rate;
        sh.publish_clock();
    }
}

WASM_EXPORT(wasm_clock_set_duration) void wasm_clock_set_duration(double durMs) {
    if (durMs >= 0.0) {
        SharedClockShell& sh = shared_clock_shell();
        sh.state.projectDurationMs = durMs;
        sh.publish_clock();
    }
}

WASM_EXPORT(wasm_clock_seek) u32 wasm_clock_seek(double timeMs) {
    SharedClockShell& sh = shared_clock_shell();
    if (timeMs < 0.0) timeMs = 0.0;
    if (sh.state.projectDurationMs > 0.0 && timeMs > sh.state.projectDurationMs) {
        timeMs = sh.state.projectDurationMs;
    }
    sh.state.currentTimeMs = timeMs;
    sh.state.flags |= SHARED_FLAG_SEEKED;
    timeline_position().invalidate_history();
    engineManager().gpuQuadStream().reset();
    const u32 cmdCount = sync_clock_position<true, false>(timeMs);
    sh.publish_clock();
    return cmdCount;
}

WASM_EXPORT(wasm_clock_tick) u32 wasm_clock_tick(double deltaMs) { return tick_clock<true>(deltaMs); }
WASM_EXPORT(wasm_clock_tick_preview) void wasm_clock_tick_preview(double deltaMs) { tick_clock<false>(deltaMs); }

} // extern "C"
