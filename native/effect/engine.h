// ============================================================================
// CoreEngine - Physical Transition Analytical LUT Evaluator (Zero-Enum)
// ----------------------------------------------------------------------------
// Refactored: Legacy enum class EffectType & EffectType templates DELETED.
// All effect identity / RoI / spatial support queries live in effect/algebra.h
// driven purely by 64-bit anonymous algebraWord.
// ============================================================================
#pragma once
#include "types.h"
#include "calc.h"
#include "ds.h"

namespace stockcut {

struct alignas(16) IntroState {
    float m;
    float flip;
    float tau;
    float progress;
    MultiArray<float, 4> warpX;
    MultiArray<float, 4> warpY;
    MultiArray<float, 4> ring1;
    MultiArray<float, 4> ring2;
    MultiArray<float, 4> bar1;
    MultiArray<float, 4> bar2;
    MultiArray<float, 4> line1;
    MultiArray<float, 4> line2;
    u32   active;
};

void effect_engine_init();

// Compile-time specialized analytical transition evaluator (Reference Contract: 0 null fallback)
template<bool IsOutro>
bool effect_compute_intro_outro_state(float u, IntroState& outState);

} // namespace stockcut
