// ============================================================================
// native/timeline/project/duration.h
// PURE BINARY DOCARENA PROJECT DURATION SOLVER (ZERO JSON!)
// ============================================================================
#pragma once
#include "types.h"
#include "lang/doc.h"

namespace stockcut::timeline::project {
constexpr u32 PROJECT_DURATION_HAS_PERCENT_TIMES = 1u << 0;
struct DurationResult {
    double durationMs;
    u32 flags;
    u32 itemCount;
};
// Computes project duration directly from compiled binary DocArena.
DurationResult computeProjectDurationDoc(const lang::DocArena& doc) noexcept;
// Compiles HTML/CSS/JS/GLSL or .stk source into binary DocArena and computes duration (rejects JSON!).
DurationResult computeProjectDuration(const char* source, u32 length);
} // namespace stockcut::timeline::project
