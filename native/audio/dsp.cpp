// ============================================================================
// CoreEngine - Audio DSP & Fast FFT Implementation
// ============================================================================
#include "dsp.h"
#include "calc.h"
#include "script.h"
#include "timeline/position.h"
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace stockcut {

constexpr float  AUDIO_PLAY_DRIFT_THRESHOLD_SEC  = 0.45f;
constexpr double AUDIO_PLAY_SEEK_COOLDOWN_MS     = 400.0;
constexpr float  AUDIO_SCRUB_DRIFT_THRESHOLD_SEC = 0.05f;
constexpr double AUDIO_SCRUB_SEEK_COOLDOWN_MS    = 90.0;
constexpr double AUDIO_INITIAL_SEEK_WALL_MS      = -10000.0;
constexpr u32    SUPERFLUX_ANALYSIS_FPS          = 100u;
constexpr float  CONCERT_PITCH_A4_HZ             = 440.0f;
constexpr u32    MAX_LOG_BANDS                   = 64u;
constexpr u32    MAX_FILTER_WEIGHTS              = 128u;
constexpr u32    MAX_FREQ_SCRATCH                = 128u;

template <usize FFT_SIZE = FFT_FRAME_SIZE>
class FastFFT2048 {
public:
    alignas(16) MultiArray<float, FFT_SIZE / 2> cosTable{};
    alignas(16) MultiArray<float, FFT_SIZE / 2> sinTable{};
    alignas(16) MultiArray<float, FFT_SIZE>     hannWindow{};
    MultiArray<u16, FFT_SIZE>                   bitRev{};

    void init() {
        for (usize i = 0; i < FFT_SIZE; ++i) {
            u16 rev = 0, x = static_cast<u16>(i);
            for (usize j = 0; j < FFT_LOG2_SIZE; ++j) {
                rev = static_cast<u16>((rev << 1) | (x & 1u));
                x >>= 1;
            }
            bitRev[i] = rev;
            hannWindow[i] = 0.5f * (1.0f - static_cast<float>(std::cos(TWO_PI_F64 * static_cast<double>(i) / static_cast<double>(FFT_SIZE))));
        }
        for (usize i = 0; i < FFT_SIZE / 2; ++i) {
            const double theta = -TWO_PI_F64 * static_cast<double>(i) / static_cast<double>(FFT_SIZE);
            cosTable[i] = static_cast<float>(std::cos(theta));
            sinTable[i] = static_cast<float>(std::sin(theta));
        }
    }

    void transform(const float* __restrict samples, usize validCount, float* __restrict outMag) const {
        alignas(16) MultiArray<float, FFT_SIZE> re;
        alignas(16) MultiArray<float, FFT_SIZE> im;
        for (usize i = 0; i < FFT_SIZE; ++i) {
            const usize rev = bitRev[i];
            re[rev] = (i < validCount) ? (samples[i] * hannWindow[i]) : 0.0f;
            im[rev] = 0.0f;
        }
        for (usize halfSize = 1; halfSize < FFT_SIZE; halfSize <<= 1) {
            const usize step = halfSize << 1;
            const usize tableStep = FFT_SIZE / step;
            for (usize i = 0; i < FFT_SIZE; i += step) {
                for (usize j = 0; j < halfSize; ++j) {
                    const usize k = j * tableStep;
                    const float c = cosTable[k];
                    const float s = sinTable[k];
                    const float tr = re[i + j + halfSize] * c - im[i + j + halfSize] * s;
                    const float ti = re[i + j + halfSize] * s + im[i + j + halfSize] * c;
                    re[i + j + halfSize] = re[i + j] - tr;
                    im[i + j + halfSize] = im[i + j] - ti;
                    re[i + j] += tr;
                    im[i + j] += ti;
                }
            }
        }
#if HAS_WASM_SIMD
        for (usize i = 0; i < FFT_SIZE / 2; i += 4) {
            const v128_t r = wasm_v128_load(&re[i]);
            const v128_t m = wasm_v128_load(&im[i]);
            const v128_t mag_sq = wasm_f32x4_add(wasm_f32x4_mul(r, r), wasm_f32x4_mul(m, m));
            wasm_v128_store(&outMag[i], wasm_f32x4_sqrt(mag_sq));
        }
        outMag[FFT_SIZE / 2] = sqrt_f32(re[FFT_SIZE / 2] * re[FFT_SIZE / 2] + im[FFT_SIZE / 2] * im[FFT_SIZE / 2]);
#else
        for (usize i = 0; i <= FFT_SIZE / 2; ++i) {
            outMag[i] = sqrt_f32(re[i] * re[i] + im[i] * im[i]);
        }
#endif
    }
};

struct AudioDsp {
    alignas(64) FastFFT2048<FFT_FRAME_SIZE> fft{};
    alignas(16) MultiArray<float, AUDIO_MAG_BUF_SIZE> magBuf{};
    alignas(16) MultiArray<float, FFT_FRAME_SIZE>     sampleBuf{};
    alignas(64) MultiArray<AudioSlot, MAX_AUDIO_TRACKS> tracks{};
    alignas(16) SyncInfo                                syncResult{};
    alignas(16) MultiArray<VolEnv, MAX_AUDIO_TRACKS>    volumeEnvelopes{};
    KfArena kfArena{};

    inline AudioSlot& track_slot(u32 slot) noexcept {
        return tracks[slot & (MAX_AUDIO_TRACKS - 1u)];
    }

    static void bake_volume_sentinels(AudioSlot& tr) noexcept {
        const u32 n = (tr.volKfCount <= MAX_AUDIO_VOL_KF) ? tr.volKfCount : MAX_AUDIO_VOL_KF;
        if (n == 0u) {
            tr.bakedOffsetMs.left_sentinel()   = KF_GATEKEEPER_MIN_I32;
            tr.bakedOffsetMs.right_sentinel(0) = KF_GATEKEEPER_MAX_I32;
            tr.bakedVal.left_sentinel()        = tr.baseVolume;
            tr.bakedVal.right_sentinel(0)      = tr.baseVolume;
            tr.bakedInvSpan.left_sentinel()    = 0.0f;
            tr.bakedInvSpan.right_sentinel(0)  = 0.0f;
            tr.bakedCurve.left_sentinel()      = curve::CURVE_LINEAR;
            tr.bakedCurve.right_sentinel(0)    = curve::CURVE_LINEAR;
            tr.lastKfCursor                    = 0u;
            return;
        }
        const i32* srcOff   = tr.volKfOffsetMs.data();
        const float* srcVal = tr.volKfVal.data();
        const u32* srcCrv   = tr.volKfCurve.data();
        i32* dstOff         = tr.bakedOffsetMs.data();
        float* dstVal       = tr.bakedVal.data();
        float* dstInv       = tr.bakedInvSpan.data();
        u32* dstCrv         = tr.bakedCurve.data();
        for (u32 k = 0; k < n; ++k) {
            dstOff[k] = srcOff[k];
            dstVal[k] = srcVal[k] * tr.baseVolume;
            dstCrv[k] = srcCrv[k];
            if (k + 1u < n && (srcCrv[k] & curve::CURVE_KIND_MASK) != curve::CURVE_HOLD) {
                const i32 span = srcOff[k + 1u] - srcOff[k];
                dstInv[k] = (span > 0) ? (1.0f / static_cast<float>(span)) : 0.0f;
            } else {
                dstInv[k] = 0.0f;
            }
        }
        tr.bakedOffsetMs.left_sentinel()   = KF_GATEKEEPER_MIN_I32;
        tr.bakedVal.left_sentinel()        = dstVal[0];
        tr.bakedInvSpan.left_sentinel()    = 0.0f;
        tr.bakedCurve.left_sentinel()      = curve::CURVE_LINEAR;
        tr.bakedOffsetMs.right_sentinel(n) = KF_GATEKEEPER_MAX_I32;
        tr.bakedVal.right_sentinel(n)      = dstVal[n - 1u];
        tr.bakedInvSpan.right_sentinel(n)  = 0.0f;
        tr.bakedCurve.right_sentinel(n)    = curve::CURVE_LINEAR;
        if (tr.lastKfCursor > n) tr.lastKfCursor = 0u;
    }

    void update_volume_envelope(u32 slot) noexcept {
        AudioSlot& track = tracks[slot];
        bake_volume_sentinels(track);
        VolEnv& envelope = volumeEnvelopes[slot];
        if (!track.activeFlag) {
            envelope.initialVolume = 0.0f;
            envelope.count = 0u;
            return;
        }
        const bool hasKf = (track.volKfCount > 0u);
        if (track.mediaType == static_cast<u16>(MediaType::Audio)) {
            hasKf ? timeline_build_audio_volume_envelope<MediaType::Audio, true>(track, envelope)
                  : timeline_build_audio_volume_envelope<MediaType::Audio, false>(track, envelope);
        } else if (track.mediaType == static_cast<u16>(MediaType::Video)) {
            hasKf ? timeline_build_audio_volume_envelope<MediaType::Video, true>(track, envelope)
                  : timeline_build_audio_volume_envelope<MediaType::Video, false>(track, envelope);
        } else {
            envelope.initialVolume = 0.0f;
            envelope.count = 0u;
        }
    }

    void reset_tracks() noexcept {
        tracks.clear();
        kfArena.reset_cursor();
        std::memset(&syncResult, 0, sizeof(syncResult));
        volumeEnvelopes.clear();
        for (AudioSlot* tr = tracks.begin(), *const trEnd = tracks.end(); tr < trEnd; ++tr) {
            tr->baseVolume     = 1.0f;
            tr->lastAppliedVol = -1.0f;
            tr->lastSeekWallMs = AUDIO_INITIAL_SEEK_WALL_MS;
            bake_volume_sentinels(*tr);
        }
    }

    template <MediaType Type>
    void configure_track(u32 slot, i64 startMs, i64 endMs, float trimOffsetSec, float baseVolume, u32 volKfCount) noexcept {
        static_assert(Type == MediaType::Audio || Type == MediaType::Video);
        AudioSlot& tr = track_slot(slot);
        tr.mediaType      = static_cast<u16>(Type);
        tr.startMs        = startMs;
        tr.endMs          = endMs;
        tr.trimOffsetSec  = trimOffsetSec;
        tr.baseVolume     = baseVolume;
        tr.volKfCount     = (volKfCount > MAX_AUDIO_VOL_KF) ? MAX_AUDIO_VOL_KF : volKfCount;
        tr.activeFlag     = 1u;
        tr.lastAppliedVol = -1.0f;
        update_volume_envelope(slot & (MAX_AUDIO_TRACKS - 1u));
    }

    void set_vol_kf(u32 slot, u32 kfIdx, i32 offsetMs, float volume, u32 curveTok = 0u) noexcept {
        AudioSlot& tr = track_slot(slot);
        const u32 safeKf = kfIdx & (MAX_AUDIO_VOL_KF - 1u);
        tr.volKfOffsetMs[safeKf] = offsetMs;
        tr.volKfVal[safeKf]      = volume;
        tr.volKfCurve[safeKf]    = curveTok;
        update_volume_envelope(slot & (MAX_AUDIO_TRACKS - 1u));
    }
};

namespace {
inline AudioDsp& default_audio_dsp() noexcept {
    static AudioDsp dsp{};
    return dsp;
}
} // namespace

void audio_fft_init() {
    default_audio_dsp().fft.init();
}

float* audio_get_sample_buf() {
    return default_audio_dsp().sampleBuf.data();
}

float* audio_get_mag_buf() {
    return default_audio_dsp().magBuf.data();
}

void audio_fft_transform_frame(u32 validCount) {
    auto& dsp = default_audio_dsp();
    dsp.fft.transform(dsp.sampleBuf.data(), validCount, dsp.magBuf.data());
}

[[nodiscard]] static inline float compute_superflux_sum(const float* currBands, const float* prevBands, u32 numBands) noexcept {
    if (!currBands || !prevBands || numBands == 0u) return 0.0f;
    float diffSum = 0.0f;
    const usize lastBand = static_cast<usize>(numBands - 1u);
    for (usize b = 0; b < numBands; ++b) {
        const usize b0 = (b > 0) ? (b - 1) : 0;
        const usize b1 = min(lastBand, b + 1);
        const float prevMax = max(prevBands[b0], max(prevBands[b], prevBands[b1]));
        const float d = currBands[b] - prevMax;
        diffSum += max(0.0f, d);
    }
    return diffSum;
}

void audio_compute_superflux(const float* currBands, const float* prevBands, u32 numBands, float* outDiff) {
    const float diffSum = compute_superflux_sum(currBands, prevBands, numBands);
    if (outDiff) *outDiff = diffSum;
}

void audio_tracks_reset() {
    default_audio_dsp().reset_tracks();
}

KfArena& audio_kf_arena() noexcept {
    return default_audio_dsp().kfArena;
}

template <MediaType Type>
void audio_track_configure(u32 slot, i64 startMs, i64 endMs, float trimOffsetSec, float baseVolume, u32 volKfCount) {
    default_audio_dsp().configure_track<Type>(slot, startMs, endMs, trimOffsetSec, baseVolume, volKfCount);
}

template void audio_track_configure<MediaType::Audio>(u32, i64, i64, float, float, u32);
template void audio_track_configure<MediaType::Video>(u32, i64, i64, float, float, u32);

void audio_track_set_vol_kf(u32 slot, u32 kfIdx, i32 offsetMs, float volume, u32 curveTok) {
    default_audio_dsp().set_vol_kf(slot, kfIdx, offsetMs, volume, curveTok);
}

SyncInfo* audio_get_sync_result_ptr() {
    return &default_audio_dsp().syncResult;
}

VolEnv* audio_get_volume_envelopes_ptr() {
    return default_audio_dsp().volumeEnvelopes.data();
}

inline float evaluate_audio_volume(AudioSlot& tr, double timelineNowMs) noexcept {
    const i32 relMs = static_cast<i32>(timelineNowMs - static_cast<double>(tr.startMs));
    const u32 idx = tr.bakedOffsetMs.walk_cursor(tr.lastKfCursor, relMs, [](i32 t) noexcept { return t; });
    tr.lastKfCursor = idx;
    const float invSpan = tr.bakedInvSpan.sentinel_at(idx);
    const float v0      = tr.bakedVal.sentinel_at(idx);
    if (invSpan == 0.0f) return v0;
    const float v1      = tr.bakedVal.sentinel_at(idx + 1u);
    const i32   t0      = tr.bakedOffsetMs.sentinel_at(idx);
    const i32   t1      = tr.bakedOffsetMs.sentinel_at(idx + 1u);
    const float alpha   = static_cast<float>(relMs - t0) * invSpan;
    const u32   segTok  = tr.bakedCurve.sentinel_at(idx);
    if (segTok == curve::CURVE_LINEAR) {
        return v0 + (v1 - v0) * alpha;
    }
    const auto& pos    = timeline_position();
    const auto& arena  = default_audio_dsp().kfArena;
    const float relSec = static_cast<float>(relMs - t0) * 0.001f;
    const float spSec  = static_cast<float>(t1 - t0) * 0.001f;
    const float nowSec = static_cast<float>(timelineNowMs * 0.001);
    const float bass   = ((segTok & curve::CURVE_FLAG_DYNAMIC) != 0u)
        ? pos.music_script().sample_level(timelineNowMs)
        : 0.0f;
    if ((segTok & curve::CURVE_FLAG_VALUE_SPACE) != 0u) {
        return clamp(curve::eval_scalar(
            segTok, arena, alpha, relSec, spSec, nowSec, bass, v0, v1, &pos.music_script()), 0.0f, 4.0f);
    }
    const float w = curve::eval_scalar(
        segTok, arena, alpha, relSec, spSec, nowSec, bass, 0.0f, 1.0f, &pos.music_script());
    return clamp(v0 + (v1 - v0) * w, 0.0f, 4.0f);
}

template <bool PlayMode, bool IsPaused, bool IsSeeking>
inline u32 audio_sync_slot_T(
    AudioSlot& tr,
    SyncInfo& outSync,
    double timelineNowMs,
    double mediaCurrentSec,
    double wallNowMs
) {
    u32 mask = (PlayMode && IsPaused) ? AUDIO_ACT_PLAY
             : ((!PlayMode && !IsPaused) ? AUDIO_ACT_PAUSE : AUDIO_ACT_NONE);
    const double relSec = (timelineNowMs - static_cast<double>(tr.startMs)) * 0.001;
    const float targetSec = static_cast<float>((relSec > 0.0 ? relSec : 0.0) + static_cast<double>(tr.trimOffsetSec));
    const float targetVol = evaluate_audio_volume(tr, timelineNowMs);
    if (abs_val(targetVol - tr.lastAppliedVol) > DELTA_EPSILON) {
        tr.lastAppliedVol = targetVol;
        mask |= AUDIO_ACT_SET_VOLUME;
    }
    if constexpr (PlayMode || !IsSeeking) {
        const float rawDrift = targetSec - static_cast<float>(mediaCurrentSec);
        if constexpr (PlayMode) {
            tr.driftGravity << static_cast<i32>(rawDrift * 1000.0f);
            tr.driftEma = static_cast<float>(static_cast<i32>(tr.driftGravity)) * 0.001f;
        } else {
            tr.driftGravity = 0;
            tr.driftEma = 0.0f;
        }
        if constexpr (!IsSeeking) {
            constexpr float  kDriftThr = PlayMode ? AUDIO_PLAY_DRIFT_THRESHOLD_SEC : AUDIO_SCRUB_DRIFT_THRESHOLD_SEC;
            constexpr double kCooldown = PlayMode ? AUDIO_PLAY_SEEK_COOLDOWN_MS    : AUDIO_SCRUB_SEEK_COOLDOWN_MS;
            if (abs_val(rawDrift) > kDriftThr && (wallNowMs - tr.lastSeekWallMs) > kCooldown) {
                tr.lastSeekWallMs = wallNowMs;
                if constexpr (PlayMode) {
                    tr.driftGravity = 0;
                    tr.driftEma = 0.0f;
                }
                mask |= AUDIO_ACT_SEEK;
            }
        }
    } else {
        tr.driftGravity = 0;
        tr.driftEma = 0.0f;
    }
    outSync.actionMask   = mask;
    outSync.targetSec    = targetSec;
    outSync.targetVolume = targetVol;
    outSync.driftEma     = tr.driftEma;
    return mask;
}

using AudioSyncFn = u32 (*)(AudioSlot&, SyncInfo&, double, double, double);
static constexpr MultiArray<AudioSyncFn, 8> kAudioSyncTable = {{
    &audio_sync_slot_T<false, false, false>,
    &audio_sync_slot_T<false, false, true>,
    &audio_sync_slot_T<false, true,  false>,
    &audio_sync_slot_T<false, true,  true>,
    &audio_sync_slot_T<true,  false, false>,
    &audio_sync_slot_T<true,  false, true>,
    &audio_sync_slot_T<true,  true,  false>,
    &audio_sync_slot_T<true,  true,  true>
}};

u32 audio_track_sync(u32 slot, double timelineNowMs, double mediaCurrentSec, double wallNowMs, u32 isPlaying, u32 isPaused, u32 isSeeking) {
    const u32 modeIdx = ((isPlaying != 0u) ? 4u : 0u) |
                        ((isPaused != 0u)  ? 2u : 0u) |
                        ((isSeeking != 0u) ? 1u : 0u);
    auto& dsp = default_audio_dsp();
    return kAudioSyncTable[modeIdx](dsp.track_slot(slot), dsp.syncResult, timelineNowMs, mediaCurrentSec, wallNowMs);
}

// ============================================================================
// NATIVE MADMOM SUPERFLUX DSP PIPELINE (100% C++ INTERNAL ENGINE)
// ============================================================================
struct LogFilterbank {
    u32 count = 0;
    MultiArray<u16, MAX_LOG_BANDS, 2> bounds{}; // [b][0]=startBin, [b][1]=numBins
    MultiArray<float, MAX_LOG_BANDS, MAX_FILTER_WEIGHTS> weights{};

    void build(float sr, u32 fftSize, float fmin, float fmax, u32 bandsPerOct) {
        count = 0;
        const int left  = static_cast<int>(std::floor(std::log2(fmin / CONCERT_PITCH_A4_HZ) * static_cast<float>(bandsPerOct)));
        const int right = static_cast<int>(std::ceil(std::log2(fmax / CONCERT_PITCH_A4_HZ) * static_cast<float>(bandsPerOct)));
        MultiArray<float, MAX_FREQ_SCRATCH> freqs;
        u32 freqCount = 0;
        for (int i = left; i <= right && freqCount < (MAX_FREQ_SCRATCH - 2u); ++i) {
            const float f = CONCERT_PITCH_A4_HZ * std::pow(2.0f, static_cast<float>(i) / static_cast<float>(bandsPerOct));
            if (f >= fmin && f <= fmax) {
                freqs[freqCount++] = f;
            }
        }
        if (freqCount == 0u) {
            freqs[freqCount++] = fmin;
            freqs[freqCount++] = fmax;
        }
        const float binFreqStep = sr / static_cast<float>(fftSize);
        MultiArray<u32, MAX_FREQ_SCRATCH> uniqueBins;
        u32 ubCount = 0;
        for (u32 i = 0; i < freqCount; ++i) {
            const u32 b = static_cast<u32>(std::round(freqs[i] / binFreqStep));
            if (ubCount == 0u || b > uniqueBins[ubCount - 1u]) {
                uniqueBins[ubCount++] = b;
            }
        }
        if (ubCount < 3u) {
            ubCount = 0u;
            uniqueBins[ubCount++] = max(1u, static_cast<u32>(std::floor(fmin / binFreqStep)));
            uniqueBins[ubCount++] = max(2u, static_cast<u32>(std::round((fmin + fmax) * 0.5f / binFreqStep)));
            uniqueBins[ubCount++] = max(3u, static_cast<u32>(std::ceil(fmax / binFreqStep)));
        }
        for (u32 i = 0; i + 2u < ubCount && count < MAX_LOG_BANDS; ++i) {
            const u32 start  = uniqueBins[i];
            const u32 center = uniqueBins[i + 1u];
            const u32 stop   = uniqueBins[i + 2u];
            if (stop <= start || center <= start || stop <= center) continue;
            const u32 len = min(stop - start, MAX_FILTER_WEIGHTS);
            bounds[count][0] = static_cast<u16>(start);
            bounds[count][1] = static_cast<u16>(len);
            float* fw = weights[count].data();
            float total = 0.0f;
            for (u32 k = start; k < center && (k - start) < len; ++k) {
                const float w = static_cast<float>(k - start) / static_cast<float>(center - start);
                fw[k - start] = w;
                total += w;
            }
            for (u32 k = center; k < stop && (k - start) < len; ++k) {
                const float w = static_cast<float>(stop - k) / static_cast<float>(stop - center);
                fw[k - start] = w;
                total += w;
            }
            if (total > 0.0f) {
                const float invTotal = 1.0f / total;
                for (u32 j = 0; j < len; ++j) {
                    fw[j] *= invTotal;
                }
                ++count;
            }
        }
    }
};

u32 audio_analyze_pcm_into(
    AudioMap& script,
    const float* pcmSamples,
    u32 numSamples,
    u32 sampleRate,
    const SuperFluxParams& params
) {
    if (!pcmSamples || numSamples == 0u || sampleRate == 0u) return 0u;
    auto localFft = make_unique_aligned<FastFFT2048<FFT_FRAME_SIZE>>();
    localFft->init();
    MultiArray<float, AUDIO_MAG_BUF_SIZE> localMagBuf{};

    const u32 hopSize = max(1u, static_cast<u32>(std::round(static_cast<float>(sampleRate) / static_cast<float>(SUPERFLUX_ANALYSIS_FPS))));
    const u32 numFrames = min(MAX_SCRIPT_SAMPLES, static_cast<u32>(numSamples / hopSize));
    if (numFrames == 0u) return 0u;

    const float fmin = 30.0f;
    const float pCutoff = static_cast<float>(params[0]);
    const float fmax = min(static_cast<float>(sampleRate) * 0.45f, max(120.0f, pCutoff > 0.0f ? pCutoff : 180.0f));
    LogFilterbank bassFilterbank;
    bassFilterbank.build(static_cast<float>(sampleRate), static_cast<u32>(FFT_FRAME_SIZE), fmin, fmax, 12u);
    const u32 numBands = bassFilterbank.count;

    LogFilterbank midFilterbank;
    midFilterbank.build(static_cast<float>(sampleRate), static_cast<u32>(FFT_FRAME_SIZE), 350.0f, 2200.0f, 4u);
    const u32 numMidBands = midFilterbank.count;

    // Transient analysis scratch sized strictly to numFrames (0 bytes permanent BSS!)
    AlignedPtr<float[]> superflux = make_unique_aligned_uninit<float[]>(numFrames);
    AlignedPtr<float[]> midFlux   = make_unique_aligned_uninit<float[]>(numFrames);
    AlignedPtr<float[]> midLog    = make_unique_aligned_uninit<float[]>(numFrames);
    AlignedPtr<u8[]>    isHit     = make_unique_aligned_uninit<u8[]>(numFrames);
    MultiArray<float, MAX_LOG_BANDS> currBands{};
    MultiArray<float, MAX_LOG_BANDS> prevBands{};
    if (!superflux || !midFlux || !midLog || !isHit) return 0u;

    std::memset(superflux.get(), 0, sizeof(float) * numFrames);
    std::memset(midFlux.get(), 0, sizeof(float) * numFrames);
    std::memset(midLog.get(), 0, sizeof(float) * numFrames);
    prevBands.clear();
    std::memset(isHit.get(), 0, sizeof(u8) * numFrames);

    float maxFlux = 1.0f;
    for (u32 t = 0; t < numFrames; ++t) {
        const u32 sampleOffset = t * hopSize;
        const u32 remain = (sampleOffset < numSamples) ? (numSamples - sampleOffset) : 0u;
        const u32 valid  = min(static_cast<u32>(FFT_FRAME_SIZE), remain);
        localFft->transform(pcmSamples + sampleOffset, valid, localMagBuf.data());

        for (u32 b = 0; b < numBands; ++b) {
            const u32 sb = bassFilterbank.bounds[b][0];
            const u32 nb = bassFilterbank.bounds[b][1];
            const float* fw = bassFilterbank.weights[b].data();
            float sum = 0.0f;
            for (u32 k = 0; k < nb; ++k) {
                sum += localMagBuf[sb + k] * fw[k];
            }
            currBands[b] = std::log10(1.0f + sum * 10.0f);
        }

        float midSum = 0.0f;
        for (u32 b = 0; b < numMidBands; ++b) {
            const u32 sb = midFilterbank.bounds[b][0];
            const u32 nb = midFilterbank.bounds[b][1];
            const float* fw = midFilterbank.weights[b].data();
            for (u32 k = 0; k < nb; ++k) {
                midSum += localMagBuf[sb + k] * fw[k];
            }
        }
        midLog[t] = std::log10(1.0f + midSum * 5.0f);

        if (t > 0u) {
            const float diffSum = compute_superflux_sum(currBands.data(), prevBands.data(), numBands);
            superflux[t] = diffSum;
            if (diffSum > maxFlux) maxFlux = diffSum;
            const float md = midLog[t] - midLog[t - 1u];
            midFlux[t] = max(0.0f, md);
        }
        std::memcpy(prevBands.data(), currBands.data(), sizeof(float) * numBands);
    }

    const float sens      = clamp(static_cast<float>(params[1]), 0.1f, 10.0f);
    const float userTh    = clamp(static_cast<float>(params[2]), 0.01f, 0.95f);
    const float threshold = (0.22f / sqrt_f32(sens)) * (1.0f + (userTh - 0.2f) * 1.5f);
    const i32 preAvg      = static_cast<i32>(std::round(0.12f * static_cast<float>(SUPERFLUX_ANALYSIS_FPS)));
    const i32 postAvg     = static_cast<i32>(std::round(0.04f * static_cast<float>(SUPERFLUX_ANALYSIS_FPS)));
    const i32 preMax      = static_cast<i32>(std::round(0.03f * static_cast<float>(SUPERFLUX_ANALYSIS_FPS)));
    const i32 postMax     = static_cast<i32>(std::round(0.03f * static_cast<float>(SUPERFLUX_ANALYSIS_FPS)));
    const i32 combine     = max(5, static_cast<i32>(std::round(0.06f * static_cast<float>(SUPERFLUX_ANALYSIS_FPS))));

    float* lvlDst = script.levels_mut(numFrames);
    u16*   hitDst = script.hits_mut(numFrames);
    if (!lvlDst || !hitDst) return 0u;

    u32 count = 0u;
    i32 lastHit = -combine;
    for (u32 t = 0; t < numFrames; ++t) {
        const i32 tLo = max(0, static_cast<i32>(t) - preAvg);
        const i32 tHi = min(static_cast<i32>(numFrames - 1u), static_cast<i32>(t) + postAvg);
        float sumAvg = 0.0f;
        for (i32 j = tLo; j <= tHi; ++j) {
            sumAvg += superflux[static_cast<u32>(j)];
        }
        const float avg = sumAvg / static_cast<float>(tHi - tLo + 1);
        if (superflux[t] >= avg + threshold) {
            const i32 mLo = max(0, static_cast<i32>(t) - preMax);
            const i32 mHi = min(static_cast<i32>(numFrames - 1u), static_cast<i32>(t) + postMax);
            bool isMax = true;
            for (i32 j = mLo; j <= mHi; ++j) {
                if (superflux[static_cast<u32>(j)] > superflux[t]) {
                    isMax = false;
                    break;
                }
            }
            const bool passesVocal = (superflux[t] > midFlux[t] * 0.85f) || (midFlux[t] < 0.50f);
            if (isMax && passesVocal && (static_cast<i32>(t) - lastHit >= combine)) {
                ++count;
                lastHit = static_cast<i32>(t);
                isHit[t] = 1u;
            }
        }
        hitDst[t] = static_cast<u16>(count & INVALID_U16);
    }

    const float pRelease   = static_cast<float>(params[3]);
    const float release    = pRelease > 0.0f ? pRelease : 180.0f;
    const float decayMs    = clamp(release * 0.45f, 35.0f, 250.0f);
    const float hopSec     = static_cast<float>(hopSize) / static_cast<float>(sampleRate);
    const float decayCoeff = std::exp(-hopSec * 1000.0f / decayMs);
    float pulse = 0.0f;
    for (u32 t = 0; t < numFrames; ++t) {
        pulse = isHit[t] ? 1.0f : (pulse * decayCoeff);
        const float continuous = superflux[t] / (maxFlux > 0.0f ? maxFlux : 1.0f);
        lvlDst[t] = min(1.0f, pulse * 0.85f + continuous * 0.15f);
    }

    const double finalDurationMs = params[4] > 0.0 ? params[4] : (numFrames * hopSec * 1000.0);
    script.bake(lvlDst, hitDst, numFrames, hopSec, finalDurationMs);
    return numFrames;
}

u32 audio_analyze_pcm_and_bake(
    const float* pcmSamples,
    u32 numSamples,
    u32 sampleRate,
    const SuperFluxParams& params
) {
    return audio_analyze_pcm_into(timeline_position().music_script(), pcmSamples, numSamples, sampleRate, params);
}

template <MediaType Type, bool HasKeyframes>
void timeline_build_audio_volume_envelope(
    const AudioSlot& track,
    VolEnv& envelope
) {
    static_assert(Type == MediaType::Audio || Type == MediaType::Video);
    const u32 count = HasKeyframes
        ? (track.volKfCount < MAX_AUDIO_VOL_KF ? track.volKfCount : MAX_AUDIO_VOL_KF)
        : 0u;
    envelope.initialVolume = track.baseVolume;
    envelope.count = 0u;
    if constexpr (HasKeyframes) {
        // Match preview's sentinel evaluation at t=0. Holding the first point
        // before its timestamp avoids an export-only ramp from baseVolume.
        const u32 cursor = track.bakedOffsetMs.walk_cursor(0u, 0, [](i32 t) noexcept { return t; });
        const float invSpan = track.bakedInvSpan.sentinel_at(cursor);
        const float v0      = track.bakedVal.sentinel_at(cursor);
        if (invSpan == 0.0f) {
            envelope.initialVolume = v0;
        } else {
            const float v1    = track.bakedVal.sentinel_at(cursor + 1u);
            const i32   t0    = track.bakedOffsetMs.sentinel_at(cursor);
            const i32   t1    = track.bakedOffsetMs.sentinel_at(cursor + 1u);
            const float alpha = -static_cast<float>(t0) * invSpan;
            const u32 segTok  = track.bakedCurve.sentinel_at(cursor);
            if (segTok == curve::CURVE_LINEAR) {
                envelope.initialVolume = v0 + (v1 - v0) * alpha;
            } else {
                const float w = ((segTok & curve::CURVE_FLAG_VALUE_SPACE) != 0u)
                    ? curve::eval_scalar(
                          segTok, default_audio_dsp().kfArena, alpha,
                          -static_cast<float>(t0) * 0.001f, static_cast<float>(t1 - t0) * 0.001f,
                          static_cast<float>(track.startMs) * 0.001f, 0.0f, v0, v1, nullptr)
                    : (v0 + (v1 - v0) * curve::eval_scalar(
                          segTok, default_audio_dsp().kfArena, alpha,
                          -static_cast<float>(t0) * 0.001f, static_cast<float>(t1 - t0) * 0.001f,
                          static_cast<float>(track.startMs) * 0.001f, 0.0f, 0.0f, 1.0f, nullptr));
                envelope.initialVolume = clamp(w, 0.0f, 4.0f);
            }
        }
        for (u32 i = 0; i < count; ++i) {
            // Past points are already represented by initialVolume, so WebAudio
            // never receives automation events before the clip starts.
            if (track.volKfOffsetMs[i] < 0) continue;
            VolPt& point = envelope.points[envelope.count++];
            point.offsetMs = track.volKfOffsetMs[i];
            point.volume = track.volKfVal[i] * track.baseVolume;
        }
    }
}

template void timeline_build_audio_volume_envelope<MediaType::Audio, false>(
    const AudioSlot&, VolEnv&);
template void timeline_build_audio_volume_envelope<MediaType::Audio, true>(
    const AudioSlot&, VolEnv&);
template void timeline_build_audio_volume_envelope<MediaType::Video, false>(
    const AudioSlot&, VolEnv&);
template void timeline_build_audio_volume_envelope<MediaType::Video, true>(
    const AudioSlot&, VolEnv&);

} // namespace stockcut

extern "C" {

WASM_EXPORT(wasm_audio_alloc_pcm)
float* wasm_audio_alloc_pcm(stockcut::u32 sampleCount) {
    if (sampleCount == 0u || sampleCount > stockcut::MAX_PCM_ALLOC_SAMPLES) return nullptr;
    return static_cast<float*>(std::malloc(sampleCount * sizeof(float)));
}

WASM_EXPORT(wasm_audio_free_pcm)
void wasm_audio_free_pcm(float* ptr) {
    if (ptr) std::free(ptr);
}

WASM_EXPORT(wasm_audio_analyze_and_bake)
stockcut::u32 wasm_audio_analyze_and_bake(
    const float* pcmSamples,
    stockcut::u32 numSamples,
    stockcut::u32 sampleRate,
    float cutoff,
    float sensitivity,
    float threshold,
    float release,
    double durationMs
) {
    stockcut::SuperFluxParams params{{static_cast<double>(cutoff), static_cast<double>(sensitivity), static_cast<double>(threshold), static_cast<double>(release), durationMs}};
    const stockcut::u32 res = stockcut::audio_analyze_pcm_and_bake(pcmSamples, numSamples, sampleRate, params);
    stockcut::timeline_position().notify_audio_mutated();
    return res;
}

} // extern "C"
