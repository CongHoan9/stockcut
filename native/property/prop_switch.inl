// ============================================================================
// CoreEngine - Zero-Duplication Property Lookup Bridge
// ----------------------------------------------------------------------------
// All lookup logic lives in compile-time generated prop::kTable (props.h).
// ============================================================================
#pragma once

[[nodiscard]] constexpr Id find_prop_id(StringSpan s) noexcept {
    return lookup(s);
}

[[nodiscard]] constexpr Id find_prop_id(const char* str) noexcept {
    return lookup(str);
}
