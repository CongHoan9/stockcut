// ============================================================================
// CoreEngine - Music & Audio Analysis Script (Stockfish Temporal Bitboard Architecture)
// ============================================================================
#pragma once

#include "types.h"
#include "ds.h"
#include "core/qwave.h"
#include <cmath>

namespace stockcut {

constexpr u32    MUSIC_CHUNK_SHIFT_MS          = limits::Timeline::TIME_CHUNK_SHIFT; // 256ms = 1 << 8
constexpr u32    MUSIC_CHUNK_SIZE_MS           = 1u << MUSIC_CHUNK_SHIFT_MS; // 256ms
constexpr u32    MUSIC_BIT_RESOLUTION_MS       = 4u;                         // 256ms / 64 = 4ms
constexpr u32    MUSIC_BITS_PER_CHUNK          = 64u;
constexpr u32    MAX_MUSIC_CHUNKS              = 4096u;
constexpr u32    MAX_SCRIPT_SAMPLES            = 65536u;
constexpr double DEFAULT_MUSIC_HOP_SEC         = 0.010;
constexpr double MIN_MUSIC_HOP_SEC             = 0.0001;
constexpr double MUSIC_MS_PER_SEC              = 1000.0;
constexpr u8     MUSIC_BASS_ENERGY_MIN_U8      = 12u;
constexpr u32    AUDIO_FFT_BANDS               = 32u;

struct alignas(16) MusicChunk {
    u64 hitBitboard;
    u32 sampleOffset;
    u16 accumulatedHits;
    u8  peakEnergyU8;
    u8  hasBass;

    [[nodiscard]] inline u32 hit_count() const noexcept {
        return BitOps<u64>::popcount64(hitBitboard);
    }
};
static_assert(sizeof(MusicChunk) == 16, "MusicChunk must be exactly 16 bytes");

class alignas(64) AudioMap {
public:
    double durationMs   = 0.0;
    double hopSec       = DEFAULT_MUSIC_HOP_SEC;
    double maxMs        = 1e18;   // Nướng 1 lần ở bake() (Edit-Time)
    double invHopMs     = 0.0;    // 1.0 / (hopSec * 1000.0); 0.0 khi rỗng -> idx = 0 (0 if!)
    double chunkMaxMs   = 1e18;
    u32    totalSamples = 0;
    u32    safeSampleMod = 1u;    // max(1, totalSamples) -> không bao giờ chia 0
    u32    totalHits    = 0;
    u32    safeTotalHits = 1u;    // max(1, totalHits)
    u32    chunkCount   = 0;

    // Quantum-Entangled Zero Sentinel: when idle (0B heap), levelsPtr_ -> emptyLevels_[2] = {0,0},
    // hitsPtr_ -> emptyHits_[1] = {0}, spectrumPtr_ -> emptySpectrum_[64] = {0} (100% 0-if hot path!)
    const float* levelsPtr_   = emptyLevels_;
    const u16*   hitsPtr_     = emptyHits_;
    const u8*    spectrumPtr_ = emptySpectrum_;
    float        emptyLevels_[2] = { 0.0f, 0.0f };
    u16          emptyHits_[1]   = { 0u };
    u16          spectrumActive_ = 0u;
    u8           emptySpectrum_[AUDIO_FFT_BANDS * 2u] = {};

    // Lazy heap buffers (0 bytes BSS; allocated only when bake() / JS staging runs!)
    AlignedPtr<float[]>      levelsBuf_;
    AlignedPtr<u16[]>        hitsBuf_;
    AlignedPtr<MusicChunk[]> chunksBuf_;
    AlignedPtr<u8[]>         spectrumBuf_;
    u32                      sampleCap_       = 0u;
    u32                      chunkCap_        = 0u;
    u32                      spectrumCap_     = 0u;
    u32                      spectrumSamples_ = 0u;
    u32                      safeSpectrumMod_ = 1u;

    inline void swap_with(AudioMap& o) noexcept {
        std::swap(durationMs, o.durationMs);
        std::swap(hopSec, o.hopSec);
        std::swap(maxMs, o.maxMs);
        std::swap(invHopMs, o.invHopMs);
        std::swap(chunkMaxMs, o.chunkMaxMs);
        std::swap(totalSamples, o.totalSamples);
        std::swap(safeSampleMod, o.safeSampleMod);
        std::swap(totalHits, o.totalHits);
        std::swap(safeTotalHits, o.safeTotalHits);
        std::swap(chunkCount, o.chunkCount);
        std::swap(spectrumActive_, o.spectrumActive_);
        std::swap(levelsBuf_, o.levelsBuf_);
        std::swap(hitsBuf_, o.hitsBuf_);
        std::swap(chunksBuf_, o.chunksBuf_);
        std::swap(spectrumBuf_, o.spectrumBuf_);
        std::swap(sampleCap_, o.sampleCap_);
        std::swap(chunkCap_, o.chunkCap_);
        std::swap(spectrumCap_, o.spectrumCap_);
        std::swap(spectrumSamples_, o.spectrumSamples_);
        std::swap(safeSpectrumMod_, o.safeSpectrumMod_);
        auto reseat = [](AudioMap& a) noexcept {
            a.levelsPtr_   = (a.totalSamples > 0u && a.levelsBuf_)       ? a.levelsBuf_.get()   : a.emptyLevels_;
            a.hitsPtr_     = (a.totalSamples > 0u && a.hitsBuf_)         ? a.hitsBuf_.get()     : a.emptyHits_;
            a.spectrumPtr_ = (a.spectrumActive_ != 0u && a.spectrumBuf_) ? a.spectrumBuf_.get() : a.emptySpectrum_;
        };
        reseat(*this);
        reseat(o);
    }

    void ensure_sample_buffers(u32 needed) noexcept;
    void ensure_chunk_buffer(u32 needed) noexcept;
    void ensure_spectrum_buffer(u32 needed) noexcept;
    [[nodiscard]] float* levels_mut(u32 needed = MAX_SCRIPT_SAMPLES) noexcept {
        ensure_sample_buffers(needed);
        return levelsBuf_.get();
    }
    [[nodiscard]] u16* hits_mut(u32 needed = MAX_SCRIPT_SAMPLES) noexcept {
        ensure_sample_buffers(needed);
        return hitsBuf_.get();
    }
    [[nodiscard]] u8* spectrum_mut(u32 needed = MAX_SCRIPT_SAMPLES) noexcept {
        ensure_spectrum_buffer(needed);
        return spectrumBuf_.get();
    }

    void reset() noexcept;

    bool bake(
        const float* inLevels,
        const u16* inHits,
        u32 sampleCount,
        double inHopSec,
        double inDurationMs
    ) noexcept;

    bool bake_spectrum(
        const u8* inBands32,
        u32 sampleCount,
        double inHopSec = 0.0,
        double inDurationMs = 0.0
    ) noexcept;

    [[nodiscard]] inline bool has_spectrum() const noexcept { return spectrumActive_ != 0u; }

    [[nodiscard]] [[gnu::always_inline]] static inline double wrap_loop_time_ms(
        double nowMs, double maxMsVal, u32* outLoopCount = nullptr
    ) noexcept {
        if (outLoopCount) {
            *outLoopCount = static_cast<u32>(nowMs / maxMsVal);
        }
        return (nowMs >= maxMsVal) ? std::fmod(nowMs, maxMsVal) : nowMs;
    }

    // Straight-Line 0-if Sampling (Edit-Time Baked invHopMs + Sentinel Wrap Slot!)
    [[nodiscard]] [[gnu::always_inline]] inline float sample_level(double nowMs) const noexcept {
        assert(nowMs >= 0.0);
        const double effectiveMs = (nowMs >= maxMs) ? std::fmod(nowMs, maxMs) : nowMs;
        const double samplePos = effectiveMs * invHopMs;
        const u32 posInt = static_cast<u32>(samplePos);
        const u32 idx = posInt % safeSampleMod;
        const float fr = static_cast<float>(samplePos - static_cast<double>(posInt));
        return levelsPtr_[idx] + (levelsPtr_[idx + 1u] - levelsPtr_[idx]) * fr;
    }

    [[nodiscard]] [[gnu::always_inline]] inline u32 sample_hit_index(double nowMs) const noexcept {
        assert(nowMs >= 0.0);
        u32 loopCount = 0u;
        const double effectiveMs = wrap_loop_time_ms(nowMs, maxMs, &loopCount);
        const u32 idx = static_cast<u32>(effectiveMs * invHopMs) % safeSampleMod;
        return (loopCount * safeTotalHits) + hitsPtr_[idx];
    }

    [[nodiscard]] [[gnu::always_inline]] inline bool has_hit_at(double nowMs) const noexcept {
        assert(nowMs >= 0.0);
        if (chunkCount == 0u) return false;
        const double effectiveMs = (nowMs >= chunkMaxMs) ? std::fmod(nowMs, chunkMaxMs) : nowMs;
        const u32 chunkIdx = static_cast<u32>(effectiveMs) >> MUSIC_CHUNK_SHIFT_MS;
        assert(chunkIdx < chunkCount && chunksBuf_);
        const MusicChunk& chunk = chunksBuf_[chunkIdx];
        const u32 localMs = static_cast<u32>(effectiveMs) & (MUSIC_CHUNK_SIZE_MS - 1u);
        const u32 bitIdx = localMs >> 2u; // MUSIC_BIT_RESOLUTION_MS == 4
        return (chunk.hitBitboard & (1ULL << bitIdx)) != 0ULL;
    }

    static constexpr float rotation_sign(u32 hit) noexcept {
        return static_cast<float>(static_cast<i32>((hit & 1u) << 1) - 1);
    }

    [[nodiscard]] [[gnu::always_inline]] inline float sample_rotation_sign(double nowMs) const noexcept {
        return rotation_sign(sample_hit_index(nowMs));
    }

    [[nodiscard]] [[gnu::always_inline]] inline u8 sample_quantum_phase(double nowMs) const noexcept {
        const u32 hit = sample_hit_index(nowMs);
        return static_cast<u8>(hit & 3u);
    }

    // Straight-Line 0-if 32-Band FFT Spectrum Sampling (Play == Seek bit-exact!)
    [[nodiscard]] [[gnu::always_inline]] inline float sample_band(double nowMs, u32 band) const noexcept {
        assert(nowMs >= 0.0);
        const u32 b = (band < AUDIO_FFT_BANDS) ? band : (AUDIO_FFT_BANDS - 1u);
        const double effectiveMs = (nowMs >= maxMs) ? std::fmod(nowMs, maxMs) : nowMs;
        const double samplePos = effectiveMs * invHopMs;
        const u32 posInt = static_cast<u32>(samplePos);
        const u32 idx = posInt % safeSpectrumMod_;
        const float fr = static_cast<float>(samplePos - static_cast<double>(posInt));
        const float v0 = static_cast<float>(spectrumPtr_[idx * AUDIO_FFT_BANDS + b]);
        const float v1 = static_cast<float>(spectrumPtr_[(idx + 1u) * AUDIO_FFT_BANDS + b]);
        return (v0 + (v1 - v0) * fr) * (1.0f / 255.0f);
    }

    inline void sample_spectrum_32(double nowMs, float out32[AUDIO_FFT_BANDS]) const noexcept {
        const double clampedMs = (nowMs >= 0.0) ? nowMs : 0.0;
        const double effectiveMs = (clampedMs >= maxMs) ? std::fmod(clampedMs, maxMs) : clampedMs;
        const double samplePos = effectiveMs * invHopMs;
        const u32 posInt = static_cast<u32>(samplePos);
        const u32 idx = posInt % safeSpectrumMod_;
        const float fr = static_cast<float>(samplePos - static_cast<double>(posInt));
        const u8* r0 = spectrumPtr_ + static_cast<usize>(idx) * AUDIO_FFT_BANDS;
        const u8* r1 = r0 + AUDIO_FFT_BANDS;
        constexpr float kInv255 = 1.0f / 255.0f;
        for (u32 b = 0u; b < AUDIO_FFT_BANDS; ++b) {
            const float v0 = static_cast<float>(r0[b]);
            const float v1 = static_cast<float>(r1[b]);
            out32[b] = (v0 + (v1 - v0) * fr) * kInv255;
        }
    }

    [[nodiscard]] inline float sample_pulse(double nowMs, float, float) const noexcept {
        const float lvl = sample_level(nowMs);
        if (lvl <= OPACITY_EPSILON) return 0.0f;
        return has_hit_at(nowMs) ? 1.0f : lvl;
    }
};

} // namespace stockcut
