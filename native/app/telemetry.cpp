// ============================================================================
// CoreEngine - O(1) Sliding-Window Telemetry Implementation (Zero-Branch Hot Path)
// ============================================================================
#include "telemetry.h"

namespace stockcut {

struct TelemetryTracker {
    alignas(64) Telemetry state{};
    MultiArray<double, FPS_WINDOW_SIZE_CPP> fpsDeltas{};
    u32    fpsHead  = 0u;
    u32    fpsCount = 0u;
    double fpsSum   = 0.0;

    void reset() noexcept {
        std::memset(&state, 0, sizeof(Telemetry));
        fpsDeltas.clear();
        fpsHead  = 0u;
        fpsCount = 0u;
        fpsSum   = 0.0;
    }

    double record_frame_time(double deltaMs) noexcept {
        fpsSum -= fpsDeltas[fpsHead];
        fpsDeltas[fpsHead] = deltaMs;
        fpsSum += deltaMs;
        fpsHead = (fpsHead + 1u) & (FPS_WINDOW_SIZE_CPP - 1u);
        fpsCount += static_cast<u32>(fpsCount < FPS_WINDOW_SIZE_CPP);
        state.fps = (MS_PER_SECOND * static_cast<double>(fpsCount)) / fpsSum;
        state.frameTimeMs = deltaMs;
        return state.fps;
    }
};

namespace {
inline TelemetryTracker& default_telemetry() noexcept {
    static TelemetryTracker tracker{};
    return tracker;
}
} // namespace

Telemetry* telemetry_get_ptr() noexcept {
    return &default_telemetry().state;
}

void telemetry_reset() noexcept {
    default_telemetry().reset();
}

// Hot-Path Telemetry Record: Pure branchless O(1) execution
// Input deltaMs is guaranteed positive and validated by the gatekeeper or internal timer.
double telemetry_record_frame_time(double deltaMs) noexcept {
    return default_telemetry().record_frame_time(deltaMs);
}

} // namespace stockcut

extern "C" {
// The Gatekeeper (Boundary Sanitizer): Guards the external API border
WASM_EXPORT(wasm_telemetry_record_frame_time) double wasm_telemetry_record_frame_time(double deltaMs) {
    if (deltaMs <= 0.0 || deltaMs > stockcut::MAX_FRAME_DELTA_MS) {
        return stockcut::telemetry_get_ptr()->fps;
    }
    return stockcut::telemetry_record_frame_time(deltaMs);
}
} // extern "C"
