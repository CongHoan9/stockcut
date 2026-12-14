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
#include <bit>

namespace stockcut {

// Pure anonymous 10xVec4f transition state (160B alignas(16), exact C/GPU tape ABI):
//   [0] = { m, flip, tau, progress }
//   [1] = warpX, [2] = warpY, [3] = ring1, [4] = ring2
//   [5] = bar1,  [6] = bar2,  [7] = line1, [8] = line2
//   [9].x = bit_cast<float>(u32(active)) (word[36] in {0u, 1u} — exact comp.cpp ABI!)
using IntroState = MultiArray<Vec4f, 10>;
static_assert(sizeof(IntroState) == 160 && alignof(IntroState) == 16);

[[nodiscard]] [[gnu::always_inline]] inline u32 intro_state_active(const IntroState& st) noexcept {
    return std::bit_cast<u32>(st[9].x);
}

void effect_engine_init();

// Compile-time specialized analytical transition evaluator (Reference Contract: 0 null fallback)
template<bool IsOutro>
bool effect_compute_intro_outro_state(float u, IntroState& outState);

} // namespace stockcut
