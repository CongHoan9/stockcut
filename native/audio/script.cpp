// ============================================================================
// CoreEngine - Music & Audio Analysis Script Implementation
// ============================================================================
#include "script.h"
#include "timeline/position.h"

namespace stockcut {

void AudioMap::ensure_sample_buffers(u32 needed) noexcept {
    const u32 want = min(max(needed, 64u), MAX_SCRIPT_SAMPLES);
    if (want <= sampleCap_ && levelsBuf_ && hitsBuf_) return;
    u32 newCap = (sampleCap_ > 0u) ? sampleCap_ : 1024u;
    while (newCap < want) newCap <<= 1u;
    if (newCap > MAX_SCRIPT_SAMPLES) newCap = MAX_SCRIPT_SAMPLES;
    AlignedPtr<float[]> nextLvl = make_unique_aligned_uninit<float[]>(newCap + 1u);
    AlignedPtr<u16[]>   nextHit = make_unique_aligned_uninit<u16[]>(newCap);
    if (!nextLvl || !nextHit) return;
    if (levelsBuf_ && sampleCap_ > 0u) {
        std::memcpy(nextLvl.get(), levelsBuf_.get(), static_cast<usize>(sampleCap_ + 1u) * sizeof(float));
        std::memcpy(nextHit.get(), hitsBuf_.get(), static_cast<usize>(sampleCap_) * sizeof(u16));
    } else {
        nextLvl[0] = 0.0f;
        nextLvl[1] = 0.0f;
        nextHit[0] = 0u;
    }
    levelsBuf_ = std::move(nextLvl);
    hitsBuf_   = std::move(nextHit);
    sampleCap_ = newCap;
    if (totalSamples > 0u) {
        levelsPtr_ = levelsBuf_.get();
        hitsPtr_   = hitsBuf_.get();
    }
}

void AudioMap::ensure_chunk_buffer(u32 needed) noexcept {
    const u32 want = min(max(needed, 16u), MAX_MUSIC_CHUNKS);
    if (want <= chunkCap_ && chunksBuf_) return;
    u32 newCap = (chunkCap_ > 0u) ? chunkCap_ : 128u;
    while (newCap < want) newCap <<= 1u;
    if (newCap > MAX_MUSIC_CHUNKS) newCap = MAX_MUSIC_CHUNKS;
    AlignedPtr<MusicChunk[]> next = make_unique_aligned_uninit<MusicChunk[]>(newCap);
    if (!next) return;
    chunksBuf_ = std::move(next);
    chunkCap_  = newCap;
}

void AudioMap::ensure_spectrum_buffer(u32 needed) noexcept {
    const u32 want = min(max(needed, 64u), MAX_SCRIPT_SAMPLES);
    if (want <= spectrumCap_ && spectrumBuf_) return;
    u32 newCap = (spectrumCap_ > 0u) ? spectrumCap_ : 1024u;
    while (newCap < want) newCap <<= 1u;
    if (newCap > MAX_SCRIPT_SAMPLES) newCap = MAX_SCRIPT_SAMPLES;
    AlignedPtr<u8[]> next = make_unique_aligned_uninit<u8[]>(static_cast<usize>(newCap + 1u) * AUDIO_FFT_BANDS);
    if (!next) return;
    if (spectrumBuf_ && spectrumCap_ > 0u) {
        std::memcpy(next.get(), spectrumBuf_.get(), static_cast<usize>(spectrumCap_ + 1u) * AUDIO_FFT_BANDS);
    } else {
        std::memset(next.get(), 0, static_cast<usize>(AUDIO_FFT_BANDS) * 2u);
    }
    spectrumBuf_ = std::move(next);
    spectrumCap_ = newCap;
    if (spectrumSamples_ > 0u) {
        spectrumPtr_ = spectrumBuf_.get();
    }
}

void AudioMap::reset() noexcept {
    durationMs       = 0.0;
    hopSec           = DEFAULT_MUSIC_HOP_SEC;
    maxMs            = 1e18;
    invHopMs         = 0.0;
    chunkMaxMs       = 1e18;
    totalSamples     = 0;
    safeSampleMod    = 1u;
    totalHits        = 0;
    safeTotalHits    = 1u;
    chunkCount       = 0;
    levelsPtr_       = emptyLevels_;
    hitsPtr_         = emptyHits_;
    spectrumPtr_     = emptySpectrum_;
    spectrumSamples_ = 0u;
    safeSpectrumMod_ = 1u;
    spectrumActive_  = 0u;
}

bool AudioMap::bake_spectrum(
    const u8* inBands32,
    u32 sampleCount,
    double inHopSec,
    double inDurationMs
) noexcept {
    if (!inBands32 || sampleCount == 0u) {
        spectrumPtr_     = emptySpectrum_;
        spectrumSamples_ = 0u;
        safeSpectrumMod_ = 1u;
        spectrumActive_  = 0u;
        return false;
    }
    const u32 count = min(sampleCount, MAX_SCRIPT_SAMPLES);
    const bool aliasSpec = (spectrumBuf_ && inBands32 == spectrumBuf_.get());
    if (count > spectrumCap_ || !spectrumBuf_) {
        ensure_spectrum_buffer(count);
        if (!spectrumBuf_) return false;
        if (aliasSpec) inBands32 = spectrumBuf_.get();
    }
    u8* dst = spectrumBuf_.get();
    if (inBands32 != dst) {
        std::memcpy(dst, inBands32, static_cast<usize>(count) * AUDIO_FFT_BANDS);
    }
    // Sentinel wrap row [count] == row [0] -> 0-if linear interpolation at loop boundary!
    std::memcpy(dst + static_cast<usize>(count) * AUDIO_FFT_BANDS, dst, AUDIO_FFT_BANDS);
    spectrumPtr_     = dst;
    spectrumSamples_ = count;
    safeSpectrumMod_ = count;
    spectrumActive_  = 1u;
    if (invHopMs <= 0.0) {
        const double h = (inHopSec > MIN_MUSIC_HOP_SEC) ? inHopSec : DEFAULT_MUSIC_HOP_SEC;
        hopSec     = h;
        invHopMs   = 1.0 / (h * MUSIC_MS_PER_SEC);
        maxMs      = static_cast<double>(count) * h * MUSIC_MS_PER_SEC;
        durationMs = (inDurationMs > 0.0) ? inDurationMs : maxMs;
    }
    return true;
}

bool AudioMap::bake(
    const float* inLevels,
    const u16* inHits,
    u32 sampleCount,
    double inHopSec,
    double inDurationMs
) noexcept {
    if (!inLevels || sampleCount == 0 || inHopSec <= MIN_MUSIC_HOP_SEC) {
        reset();
        return false;
    }
    const u32 count = min(sampleCount, MAX_SCRIPT_SAMPLES);
    // Note: inLevels/inHits may alias levelsBuf_/hitsBuf_ (bake_inplace) — only grow if needed!
    const bool aliasLvl = (levelsBuf_ && inLevels == levelsBuf_.get());
    const bool aliasHit = (hitsBuf_   && inHits   == hitsBuf_.get());
    if (count > sampleCap_ || !levelsBuf_ || !hitsBuf_) {
        ensure_sample_buffers(count);
        if (!levelsBuf_ || !hitsBuf_) { reset(); return false; }
        if (aliasLvl) inLevels = levelsBuf_.get();
        if (aliasHit) inHits   = hitsBuf_.get();
    }
    float* dstLvl = levelsBuf_.get();
    u16*   dstHit = hitsBuf_.get();
    totalSamples  = count;
    safeSampleMod = count;
    hopSec        = inHopSec;
    invHopMs      = 1.0 / (inHopSec * MUSIC_MS_PER_SEC);
    maxMs         = static_cast<double>(count) * inHopSec * MUSIC_MS_PER_SEC;
    durationMs    = inDurationMs > 0.0 ? inDurationMs : maxMs;

    for (u32 i = 0; i < count; ++i) {
        dstLvl[i] = clamp(inLevels[i], 0.0f, 1.0f);
        dstHit[i] = inHits ? inHits[i] : 0u;
    }
    dstLvl[count] = dstLvl[0]; // Sentinel wrap slot (0 modulo on sample_level!)
    levelsPtr_    = dstLvl;
    hitsPtr_      = dstHit;
    totalHits     = inHits ? dstHit[count - 1u] : 0u;
    safeTotalHits = totalHits > 0u ? totalHits : 1u;

    const u32 neededChunks = min(
        MAX_MUSIC_CHUNKS,
        static_cast<u32>((durationMs + MUSIC_CHUNK_SIZE_MS - 1) / MUSIC_CHUNK_SIZE_MS)
    );
    chunkCount = neededChunks;
    chunkMaxMs = neededChunks > 0u ? static_cast<double>(neededChunks * MUSIC_CHUNK_SIZE_MS) : 1e18;
    if (neededChunks > 0u) {
        ensure_chunk_buffer(neededChunks);
        if (!chunksBuf_) { chunkCount = 0u; return true; }
    }

    for (u32 c = 0; c < neededChunks; ++c) {
        MusicChunk& chunk = chunksBuf_[c];
        const double chunkStartMs = static_cast<double>(c * MUSIC_CHUNK_SIZE_MS);
        const double chunkEndMs   = chunkStartMs + static_cast<double>(MUSIC_CHUNK_SIZE_MS);
        const u32 sampleStart = min(count - 1u, static_cast<u32>(chunkStartMs * invHopMs));
        const u32 sampleEnd   = min(count - 1u, static_cast<u32>(chunkEndMs * invHopMs));
        chunk.sampleOffset    = sampleStart;
        chunk.accumulatedHits = dstHit[sampleStart];

        float maxVal = 0.0f;
        for (u32 s = sampleStart; s <= sampleEnd; ++s) {
            if (dstLvl[s] > maxVal) maxVal = dstLvl[s];
        }
        chunk.peakEnergyU8 = static_cast<u8>(clamp(maxVal * 255.0f, 0.0f, 255.0f));
        chunk.hasBass      = (chunk.peakEnergyU8 > MUSIC_BASS_ENERGY_MIN_U8) ? 1u : 0u;

        u64 bitboard = 0ULL;
        if (inHits) {
            u16 prevHit = (sampleStart > 0u) ? dstHit[sampleStart - 1u] : 0u;
            for (u32 bit = 0; bit < MUSIC_BITS_PER_CHUNK; ++bit) {
                const double sliceTimeMs = chunkStartMs + static_cast<double>(bit * MUSIC_BIT_RESOLUTION_MS);
                const u32 s = min(count - 1u, static_cast<u32>(sliceTimeMs * invHopMs));
                const u16 currHit = dstHit[s];
                if (currHit > prevHit) {
                    bitboard |= (1ULL << bit);
                    prevHit = currHit;
                }
            }
        }
        chunk.hitBitboard = bitboard;
    }
    return true;
}

} // namespace stockcut

extern "C" {

WASM_EXPORT(wasm_music_script_bake)
stockcut::u32 wasm_music_script_bake(
    const float* levels,
    const stockcut::u16* hits,
    stockcut::u32 sampleCount,
    double hopSec,
    double durationMs
) {
    auto& pos = stockcut::timeline_position();
    const bool ok = pos.music_script().bake(levels, hits, sampleCount, hopSec, durationMs);
    pos.notify_audio_mutated();
    return ok ? 1u : 0u;
}

WASM_EXPORT(wasm_music_script_get_levels_ptr)
float* wasm_music_script_get_levels_ptr() {
    return stockcut::timeline_position().music_script().levels_mut(stockcut::MAX_SCRIPT_SAMPLES);
}

WASM_EXPORT(wasm_music_script_get_hits_ptr)
stockcut::u16* wasm_music_script_get_hits_ptr() {
    return stockcut::timeline_position().music_script().hits_mut(stockcut::MAX_SCRIPT_SAMPLES);
}

WASM_EXPORT(wasm_music_script_get_capacity)
stockcut::u32 wasm_music_script_get_capacity() {
    return stockcut::MAX_SCRIPT_SAMPLES;
}

WASM_EXPORT(wasm_music_script_bake_inplace)
stockcut::u32 wasm_music_script_bake_inplace(
    stockcut::u32 sampleCount,
    double hopSec,
    double durationMs
) {
    auto& pos = stockcut::timeline_position();
    auto& script = pos.music_script();
    const bool ok = script.bake(script.levels_mut(sampleCount), script.hits_mut(sampleCount), sampleCount, hopSec, durationMs);
    pos.notify_audio_mutated();
    return ok ? 1u : 0u;
}

WASM_EXPORT(wasm_music_script_reset)
void wasm_music_script_reset() {
    auto& pos = stockcut::timeline_position();
    pos.music_script().reset();
    pos.notify_audio_mutated();
}

WASM_EXPORT(wasm_music_script_sample_level)
float wasm_music_script_sample_level(double nowMs) {
    return (nowMs >= 0.0) ? stockcut::timeline_position().music_script().sample_level(nowMs) : 0.0f;
}

WASM_EXPORT(wasm_music_script_sample_hit)
stockcut::u32 wasm_music_script_sample_hit(double nowMs) {
    return (nowMs >= 0.0) ? stockcut::timeline_position().music_script().sample_hit_index(nowMs) : 0u;
}

WASM_EXPORT(wasm_music_script_has_hit)
stockcut::u32 wasm_music_script_has_hit(double nowMs) {
    return (nowMs >= 0.0 && stockcut::timeline_position().music_script().has_hit_at(nowMs)) ? 1u : 0u;
}

WASM_EXPORT(wasm_music_script_get_chunk_count)
stockcut::u32 wasm_music_script_get_chunk_count() {
    return stockcut::timeline_position().music_script().chunkCount;
}

WASM_EXPORT(wasm_music_script_get_spectrum_ptr)
stockcut::u8* wasm_music_script_get_spectrum_ptr() {
    return stockcut::timeline_position().music_script().spectrum_mut(stockcut::MAX_SCRIPT_SAMPLES);
}

WASM_EXPORT(wasm_music_script_bake_spectrum)
stockcut::u32 wasm_music_script_bake_spectrum(
    stockcut::u32 sampleCount,
    double hopSec,
    double durationMs
) {
    auto& script = stockcut::timeline_position().music_script();
    return script.bake_spectrum(script.spectrum_mut(sampleCount), sampleCount, hopSec, durationMs) ? 1u : 0u;
}

WASM_EXPORT(wasm_music_script_sample_band)
float wasm_music_script_sample_band(double nowMs, stockcut::u32 band) {
    return (nowMs >= 0.0) ? stockcut::timeline_position().music_script().sample_band(nowMs, band) : 0.0f;
}

} // extern "C"
