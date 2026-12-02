// ============================================================================
// native/property/bass.h
// BASS-REACTIVE AUDIO PARAMETERS & HIT ARENA
// ----------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <cstring>
#include "../core/types.h"
#include "../core/ds.h"

namespace stockcut {

constexpr u32 MAX_BASS_COLORS = 16;
constexpr u32 MAX_BASS_HITS = 8192;

struct alignas(16) BassCfg {
    float hop;                       // Hop duration (s), default 0.05f
    u32 hitCount;                    // Sample count in hit array (0..MAX_BASS_HITS)
    u32 colorCount;                  // Theme color count (0..MAX_BASS_COLORS)
    u32 isBassActive;                // 1 if slot is bass-reactive
    u32 hitOffset;                   // Start index inside BassHitArena
    MultiArray<u32, MAX_BASS_COLORS> colorsBg;   // RGBA packed 0xAABBGGRR
    MultiArray<u32, MAX_BASS_COLORS> colorsText; // RGBA packed 0xAABBGGRR

    inline void clear() noexcept {
        hop = DEFAULT_BASS_HOP_F32;
        hitCount = 0;
        colorCount = 0;
        isBassActive = 0;
        hitOffset = 0;
        colorsBg.fill(0u);
        colorsText.fill(0u);
    }
};

// Compact On-Demand Arena for Bass Hits (eliminates 4..16 MB static 2D array bloat when SLOTS >= 256)
struct alignas(64) BassHitArena {
    AlignedPtr<u16[]> data{};
    u32 used = 0u;
    u32 cap  = 0u;

    inline void clear() noexcept {
        used = 0u;
    }

    inline u32 append(const u16* src, u32 count) noexcept {
        if (!src || count == 0u) return 0u;
        const u32 n = (count <= MAX_BASS_HITS) ? count : MAX_BASS_HITS;
        if (used + n > cap) {
            u32 newCap = (cap == 0u) ? 4096u : cap;
            while (newCap < used + n) newCap <<= 1u;
            AlignedPtr<u16[]> next = make_unique_aligned_uninit<u16[]>(newCap);
            if (used > 0u && data) {
                std::memcpy(next.get(), data.get(), static_cast<usize>(used) * sizeof(u16));
            }
            data = std::move(next);
            cap = newCap;
        }
        const u32 off = used;
        std::memcpy(data.get() + off, src, static_cast<usize>(n) * sizeof(u16));
        used += n;
        return off;
    }

    [[nodiscard]] [[gnu::always_inline]] inline const u16* slice(u32 offset) const noexcept {
        return data ? (data.get() + offset) : nullptr;
    }
};

extern BassHitArena g_bassHits;

} // namespace stockcut
