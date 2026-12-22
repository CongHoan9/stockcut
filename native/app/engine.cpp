// ============================================================================
// [ĐÁNH GIÁ ĐIỂM NGHẼN HỆ THỐNG]:
// 1. Phân mảnh dữ liệu bộ nhớ và truy cập L1 Cache rời rạc:
//    - Cấu trúc đối tượng rời rạc và việc kiểm tra phòng thủ lặp lại trong Hot Path 60 FPS
//      làm tăng tỉ lệ trượt L1 Cache và gây lãng phí chu kỳ vi xử lý.
// 2. Chi phí cấp phát heap động (Heap Thrashing):
//    - Cấp phát heap trong vòng lặp chính làm phát sinh áp lực dọn rác và phân mảnh RAM.
//
// [HƯỚNG KHẮC PHỤC TRIỆT ĐỂ — KHÔNG VÁ]:
// 1. Kiến trúc mảng phẳng DOD (Data-Oriented Design) & Căn lề Cacheline:
//    - Căn lề dữ liệu 64-byte (alignas(64)), nạp dữ liệu liên tục theo đường truyền SIMD.
// 2. Straight-line Execution & Zero-Allocation:
//    - Loại bỏ kiểm tra hợp lệ phòng thủ trong Hot Path; 0 malloc/free ở tần số 60 FPS.
// ============================================================================
// ============================================================================
// CoreEngine - WebAssembly Export Dispatcher & ABI Boundary
// ----------------------------------------------------------------------------
// [KỸ THUẬT STOCKFISH ÁP DỤNG]:
// 1. C-ABI Freestanding WASM Export Boundary
//    - Kiểu bài toán: Giao tiếp JS/WASM trực tiếp qua con trỏ bộ nhớ tuyến tính phẳng (0-copy)
//    - Tham chiếu Stockfish: Stockfish/src/uci.cpp (UCI string/command interface)
// 2. Zero-Allocation C++ Dispatcher
//    - Kiểu bài toán: Mọi hàm export chỉ đọc/ghi trực tiếp vào buffers căn chỉnh 64-bit
//    - Tham chiếu Stockfish: Stockfish/src/types.h
// Tra cứu thêm tại: native/phan_loai_nghiep_vu_stockfish.txt (Mục 1 đến Mục 8)
// ============================================================================
#include "types.h"
#include "fmap.h"
#include "io/registry.h"
#include "calc.h"
#include "zobrist.h"
#include "algebra.h"
#include "fuse.h"
#include "rect.h"
#include "dsp.h"
#include "geom/spatial.h"
#include "telemetry.h"
#include "layout.h"
#include "engine.h"
#include "fxmath.h"
#include "comp.h"
#include "mat4.h"
#include "effect/algebra.h"
#include "render/renderer.h"
#include "timeline/transfer.h"
#include "position.h"
#include "hash.h"
#include "ds.h"
#include "abi.h"
#include "jit/wasm.h"
using namespace stockcut;
static const AbiContractValues& abi_contract() noexcept;
// The adapter validates this contract once, before reading native memory.
WASM_EXPORT(wasm_get_abi_json_ptr) const char* wasm_get_abi_json_ptr() {
    return abi::description(abi_contract()).data();
}
WASM_EXPORT(wasm_get_abi_json_length) u32 wasm_get_abi_json_length() {
    return static_cast<u32>(abi::description(abi_contract()).size());
}
constexpr u32 EFFECT_SCRATCH_FLOATS       = 4u;
constexpr u32 COMPUTATION_CACHE_INFO_WORDS = 7u;
constexpr u32 BATCH_EVAL_MAX_FRAMES       = 16384u;
// Preserves exact float/double inputs in content-addressed computation keys.
static u64 effectFloatBits(float value) {
    return __builtin_bit_cast(u32, value);
}
static u64 effectDoubleBits(double value) {
    return __builtin_bit_cast(u64, value);
}

// 1. Zobrist
WASM_EXPORT(wasm_zobrist_init) void wasm_zobrist_init(u64 seed) {
    zobrist_init(seed);
}
WASM_EXPORT(wasm_get_item_keys_buf) Key* wasm_get_item_keys_buf() {
    return zobrist_get_item_keys_buf();
}
WASM_EXPORT(wasm_get_item_keys_capacity) u32 wasm_get_item_keys_capacity() {
    return zobrist_get_item_keys_capacity();
}
WASM_EXPORT(wasm_compute_zobrist) u64 wasm_compute_zobrist(
    u32 W, u32 H, u32 styleEpoch, u32 fontsVer,
    u32 styleVer, u32 mediaVer, u32 bgHash, u32 count
) {
    return zobrist_compute(W, H, styleEpoch, fontsVer, styleVer, mediaVer, bgHash, count);
}
// 3. Dirty Coalescer
WASM_EXPORT(wasm_get_dirty_buf) Rect<double>* wasm_get_dirty_buf() {
    return dirty_get_buf();
}
WASM_EXPORT(wasm_get_area_ptr) double* wasm_get_area_ptr() {
    return dirty_get_area_ptr();
}
WASM_EXPORT(wasm_coalesce_dirty) usize wasm_coalesce_dirty(usize count, double W, double H) {
    return dirty_coalesce(count, W, H);
}
// 4. Audio DSP & Native Audio Clock Engine
WASM_EXPORT(wasm_fft_init) void wasm_fft_init() {
    audio_fft_init();
    audio_tracks_reset();
}
WASM_EXPORT(wasm_get_sample_buf) float* wasm_get_sample_buf() {
    return audio_get_sample_buf();
}
WASM_EXPORT(wasm_get_mag_buf) float* wasm_get_mag_buf() {
    return audio_get_mag_buf();
}
WASM_EXPORT(wasm_fft_transform_frame) void wasm_fft_transform_frame(u32 validCount) {
    audio_fft_transform_frame(validCount);
}
WASM_EXPORT(wasm_compute_superflux) void wasm_compute_superflux(const float* currBands, const float* prevBands, u32 numBands, float* outDiff) {
    audio_compute_superflux(currBands, prevBands, numBands, outDiff);
}
WASM_EXPORT(wasm_audio_get_volume_envelopes_ptr) VolEnv* wasm_audio_get_volume_envelopes_ptr() {
    return audio_get_volume_envelopes_ptr();
}
WASM_EXPORT(wasm_audio_get_sync_result_ptr) SyncInfo* wasm_audio_get_sync_result_ptr() {
    return audio_get_sync_result_ptr();
}
WASM_EXPORT(wasm_audio_sync_track) u32 wasm_audio_sync_track(
    u32 slot, double timelineNowMs, double mediaCurrentSec, double wallNowMs, u32 isPlaying, u32 isPaused, u32 isSeeking
) {
    return audio_track_sync(slot, timelineNowMs, mediaCurrentSec, wallNowMs, isPlaying, isPaused, isSeeking);
}
// 5. Spatial Bitboard
WASM_EXPORT(wasm_spatial_aabb_mask) u64 wasm_spatial_aabb_mask(double x0, double y0, double x1, double y1, double W, double H) {
    return Bitboard::FromAABBT<SpatialCoverage::ExactAABB>(x0, y0, x1, y1, W, H);
}
// 6. Telemetry
WASM_EXPORT(wasm_get_telemetry_ptr) Telemetry* wasm_get_telemetry_ptr() {
    return telemetry_get_ptr();
}
WASM_EXPORT(wasm_telemetry_reset) void wasm_telemetry_reset() {
    telemetry_reset();
}
// 10. Text Layout & Typography Engine
WASM_EXPORT(wasm_text_get_input_buf) u32* wasm_text_get_input_buf() {
    return text_get_input_buf();
}
WASM_EXPORT(wasm_text_get_glyphs_ptr) LayoutGlyph* wasm_text_get_glyphs_ptr() {
    return text_get_glyphs_ptr();
}
WASM_EXPORT(wasm_text_get_result_ptr) TextBox* wasm_text_get_result_ptr() {
    return text_get_result_ptr();
}
WASM_EXPORT(wasm_text_layout) void wasm_text_layout(
    u32 charCount,
    float fontSize,
    float maxWidth,
    float letterSpacing,
    float lineHeight,
    u32 textAlign,
    u32 fontCategory,
    u32 textTransform
) {
    text_layout(charCount, fontSize, maxWidth, letterSpacing, lineHeight, textAlign, fontCategory, textTransform);
}
WASM_EXPORT(wasm_text_register_glyph_metric) void wasm_text_register_glyph_metric(u32 fontCategory, u32 unicode, float advance) {
    text_register_glyph_metric(fontCategory, unicode, advance);
}
WASM_EXPORT(wasm_text_layout_hash) u64 wasm_text_layout_hash(
    u32 charCount,
    float fontSize,
    float maxWidth,
    float letterSpacing,
    float lineHeight,
    u32 textAlign
) {
    return text_layout_hash(charCount, fontSize, maxWidth, letterSpacing, lineHeight, textAlign);
}
// 11. Effect Engine & Physical Transitions (Natron RoI & Analytical State)
namespace {
struct alignas(64) WasmEngineShell {
    IntroState introOutroState{};
    alignas(16) MultiArray<float, EFFECT_SCRATCH_FLOATS> effectScratch{};
    alignas(16) MultiArray<u32, COMPUTATION_CACHE_INFO_WORDS> computationCacheInfo{};
    RoiPlan natronPlan{};
    MatrixStack matrixStack{};
    AlignedPtr<u64[]> batchHashes{};

    u64* ensure_batch_hashes() noexcept {
        if (!batchHashes) [[unlikely]] {
            batchHashes = make_unique_aligned_uninit<u64[]>(BATCH_EVAL_MAX_FRAMES);
        }
        return batchHashes.get();
    }
};

inline WasmEngineShell& wasm_engine_shell() noexcept {
    static WasmEngineShell shell{};
    return shell;
}
} // namespace
WASM_EXPORT(wasm_effect_engine_init) void wasm_effect_engine_init() {
    effect_engine_init();
}
WASM_EXPORT(wasm_get_intro_outro_state_buf) IntroState* wasm_get_intro_outro_state_buf() {
    return &wasm_engine_shell().introOutroState;
}
// Returns dedicated aligned storage for small effect results, never the dirty-area scalar.
WASM_EXPORT(wasm_get_effect_scratch_ptr) float* wasm_get_effect_scratch_ptr() {
    return wasm_engine_shell().effectScratch.data();
}
// Returns dedicated shared storage for the complete computation-cache status record.
WASM_EXPORT(wasm_get_computation_cache_info_buf) u32* wasm_get_computation_cache_info_buf() {
    return wasm_engine_shell().computationCacheInfo.data();
}
// Reuses the deterministic transition-state POD and publishes its cold-cache metadata.
WASM_EXPORT(wasm_compute_intro_outro_state) u32 wasm_compute_intro_outro_state(u32 isOutro, float u) {
    IntroState& introOutro = wasm_engine_shell().introOutroState;
    const MultiArray<u64, 2> inputs{ { isOutro ? 1ULL : 0ULL, effectFloatBits(u) } };
    computation_cache_eval_T<ComputationCacheDomain::IntroOutroState>(
        inputs.data(), 2u, &introOutro,
        [&]() noexcept {
            if (isOutro) {
                effect_compute_intro_outro_state<true>(u, introOutro);
            } else {
                effect_compute_intro_outro_state<false>(u, introOutro);
            }
        }
    );
    return intro_state_active(introOutro) ? 1u : 0u;
}
WASM_EXPORT(wasm_effect_resolve_algebra_word) u64 wasm_effect_resolve_algebra_word(u32 effectHash) {
    return effect_algebra::fx_word_by_hash(effectHash);
}
WASM_EXPORT(wasm_effect_get_defaults_json_ptr) const char* wasm_effect_get_defaults_json_ptr() {
    return effect_algebra::fx_defaults_json(nullptr);
}
WASM_EXPORT(wasm_effect_get_defaults_json_len) u32 wasm_effect_get_defaults_json_len() {
    u32 len = 0u;
    (void)effect_algebra::fx_defaults_json(&len);
    return len;
}
WASM_EXPORT(wasm_effect_is_identity) u32 wasm_effect_is_identity(
    u64 algebraWord, double nowMs, double startMs, double endMs, float param0, float param1
) {
    return effect_algebra::fx_is_id(algebraWord, nowMs, startMs, endMs, param0, param1) ? 1u : 0u;
}
// Computes or reuses the RoI for a complete anonymous algebraWord/time/geometry signature.
WASM_EXPORT(wasm_effect_compute_roi) void wasm_effect_compute_roi(
    u64 algebraWord, double nowMs, double startMs, double endMs,
    float W, float H, float inX0, float inY0, float inX1, float inY1,
    float* outRoI4Floats
) {
    const MultiArray<u64, 10> inputs{ {
        algebraWord, effectDoubleBits(nowMs), effectDoubleBits(startMs),
        effectDoubleBits(endMs), effectFloatBits(W), effectFloatBits(H),
        effectFloatBits(inX0), effectFloatBits(inY0),
        effectFloatBits(inX1), effectFloatBits(inY1)
    } };
    MultiArray<float, 4> result{};
    computation_cache_eval_T<ComputationCacheDomain::EffectRoi>(
        inputs.data(), 10u, result.data(),
        [&]() noexcept {
            Rect<float> roi;
            effect_algebra::fx_roi(
                algebraWord,
                nowMs, startMs, endMs, W, H,
                inX0, inY0, inX1, inY1,
                roi
            );
            result[0] = roi.x0;
            result[1] = roi.y0;
            result[2] = roi.x1;
            result[3] = roi.y1;
        }
    );
    if (outRoI4Floats) {
        outRoI4Floats[0] = result[0];
        outRoI4Floats[1] = result[1];
        outRoI4Floats[2] = result[2];
        outRoI4Floats[3] = result[3];
    }
}
// 13. Natron Proxy RenderScale
WASM_EXPORT(wasm_render_scale_set) void wasm_render_scale_set(float sx, float sy) {
    render_scale_set(sx, sy);
}
WASM_EXPORT(wasm_render_scale_set_level) void wasm_render_scale_set_level(u32 level) {
    render_scale_set_level(level);
}
WASM_EXPORT(wasm_render_scale_get) void wasm_render_scale_get(float* outScale2Floats) {
    RenderScale s = render_scale_get();
    if (outScale2Floats) {
        outScale2Floats[0] = s.x;
        outScale2Floats[1] = s.y;
    }
}
WASM_EXPORT(wasm_render_scale_is_identity) u32 wasm_render_scale_is_identity() {
    return render_scale_is_identity() ? 1u : 0u;
}
// 14. Heavy Mathematical Effect Simulations (Ported from JS to C++)
// Evaluates a periodic zoom state and shares cache status for the async cold tier.
WASM_EXPORT(wasm_zoom_evaluate_periodic) void wasm_zoom_evaluate_periodic(
    float speed, float amplitude, float phase, float tilt, u32 mirror,
    double tMs, float* outScaleRotMirror3
) {
    const MultiArray<u64, 6> inputs{ {
        effectFloatBits(speed), effectFloatBits(amplitude), effectFloatBits(phase),
        effectFloatBits(tilt), mirror ? 1ULL : 0ULL, effectDoubleBits(tMs)
    } };
    MultiArray<float, 3> result{};
    computation_cache_eval_T<ComputationCacheDomain::ZoomPeriodic>(
        inputs.data(), 6u, result.data(),
        [&]() noexcept {
            ZoomVal res{};
            if (mirror) {
                zoom_evaluate_periodic<true>(speed, amplitude, phase, tilt, tMs, res);
            } else {
                zoom_evaluate_periodic<false>(speed, amplitude, phase, tilt, tMs, res);
            }
            result[0] = res.x;
            result[1] = res.y;
            result[2] = res.z;
        }
    );
    if (outScaleRotMirror3) {
        outScaleRotMirror3[0] = result[0];
        outScaleRotMirror3[1] = result[1];
        outScaleRotMirror3[2] = result[2];
    }
}
WASM_EXPORT(wasm_zoom_evaluate_peaks) void wasm_zoom_evaluate_peaks(
    const ZoomPeak* peaks, u32 peakCount, float speed, float baseScale,
    double tMs, float* outScaleRot2
) {
    ZoomVal res;
    zoom_evaluate_peaks(peaks, peakCount, speed, baseScale, tMs, &res);
    if (outScaleRot2) {
        outScaleRot2[0] = res.x;
        outScaleRot2[1] = res.y;
    }
}
// Evaluates all shake harmonics from its full deterministic parameter signature.
WASM_EXPORT(wasm_shake_evaluate) void wasm_shake_evaluate(
    float speed, float amplitude, float tilt, float fadeMs,
    double tMs, double durMs, float W, float H,
    float* outDxDyRotScale4
) {
    const MultiArray<u64, 8> inputs{ {
        effectFloatBits(speed), effectFloatBits(amplitude), effectFloatBits(tilt),
        effectFloatBits(fadeMs), effectDoubleBits(tMs), effectDoubleBits(durMs),
        effectFloatBits(W), effectFloatBits(H)
    } };
    MultiArray<float, 4> result{};
    computation_cache_eval_T<ComputationCacheDomain::Shake>(
        inputs.data(), 8u, result.data(),
        [&]() noexcept {
            ShakeVal res{};
            if (fadeMs > OPACITY_EPSILON) {
                shake_evaluate<true>(speed, amplitude, tilt, fadeMs, tMs, durMs, W, H, res);
            } else {
                shake_evaluate<false>(speed, amplitude, tilt, fadeMs, tMs, durMs, W, H, res);
            }
            result[0] = res.x;
            result[1] = res.y;
            result[2] = res.z;
            result[3] = res.w;
        }
    );
    if (outDxDyRotScale4) {
        outDxDyRotScale4[0] = result[0];
        outDxDyRotScale4[1] = result[1];
        outDxDyRotScale4[2] = result[2];
        outDxDyRotScale4[3] = result[3];
    }
}
WASM_EXPORT(wasm_shake_scale_boost) float wasm_shake_scale_boost(
    float amplitude, float tiltDeg, float W, float H
) {
    return shake_scale_boost(amplitude, tiltDeg, W, H);
}
// Evaluates periodic flicker while caching only its current numeric result.
WASM_EXPORT(wasm_flicker_evaluate_periodic) float wasm_flicker_evaluate_periodic(
    float speed, float brightness, float baseVal, u32 isSquare, double tMs
) {
    const MultiArray<u64, 5> inputs{ {
        effectFloatBits(speed), effectFloatBits(brightness),
        effectFloatBits(baseVal), isSquare ? 1ULL : 0ULL, effectDoubleBits(tMs)
    } };
    float result = 0.0f;
    computation_cache_eval_T<ComputationCacheDomain::FlickerPeriodic>(
        inputs.data(), 5u, &result,
        [&]() noexcept {
            result = isSquare
                ? flicker_evaluate_periodic<true>(speed, brightness, baseVal, tMs)
                : flicker_evaluate_periodic<false>(speed, brightness, baseVal, tMs);
        }
    );
    return result;
}
// Exposes the latest effect-cache record metadata without crossing 64-bit ABI boundaries.
WASM_EXPORT(wasm_computation_cache_last_info) void wasm_computation_cache_last_info(u32* outInfo) {
    const CacheStat& status = computation_cache_last_status();
    auto& info = wasm_engine_shell().computationCacheInfo;
    info[0] = static_cast<u32>(status.key);
    info[1] = static_cast<u32>(status.key >> 32);
    info[2] = status.domain;
    info[3] = status.size;
    info[4] = status.checksum;
    info[5] = status.hit;
    info[6] = status.persist;
    if (!outInfo) return;
    for (u32 index = 0; index < COMPUTATION_CACHE_INFO_WORDS; ++index) {
        outInfo[index] = info[index];
    }
}
// Imports a validated cold-cache record into the fixed native hot cache.
WASM_EXPORT(wasm_computation_cache_import) u32 wasm_computation_cache_import(
    u32 keyLow, u32 keyHigh, u32 domain, u32 size, u32 checksum, const void* payload
) {
    const u64 key = (static_cast<u64>(keyHigh) << 32) | keyLow;
    return computation_cache_import(key, domain, size, checksum, payload) ? 1u : 0u;
}
// Completes or retries the cold-store request for one still-resident native entry.
WASM_EXPORT(wasm_computation_cache_persist_result) void wasm_computation_cache_persist_result(
    u32 keyLow, u32 keyHigh, u32 domain, u32 succeeded
) {
    const u64 key = (static_cast<u64>(keyHigh) << 32) | keyLow;
    if (succeeded == 1u) {
        computation_cache_persist_result_T<true>(key, domain);
    } else {
        computation_cache_persist_result_T<false>(key, domain);
    }
}
// Returns the preallocated transfer buffer used by the IndexedDB adapter.
WASM_EXPORT(wasm_computation_cache_transfer_buffer) u8* wasm_computation_cache_transfer_buffer() {
    return computation_cache_transfer_buffer();
}
// Returns the stable snapshot of the last result for asynchronous cold-tier writes.
WASM_EXPORT(wasm_computation_cache_last_payload) const u8* wasm_computation_cache_last_payload() {
    return computation_cache_last_payload();
}
// Exposes the fixed memory cost for benchmark and runtime audit reporting.
WASM_EXPORT(wasm_computation_cache_memory_bytes) u32 wasm_computation_cache_memory_bytes() {
    return static_cast<u32>(
        computation_cache_memory_bytes() +
        sizeof(WasmEngineShell::effectScratch) + sizeof(WasmEngineShell::computationCacheInfo)
    );
}
// Clears only computation records; display-list and timeline state remain unchanged.
WASM_EXPORT(wasm_computation_cache_clear) void wasm_computation_cache_clear() {
    computation_cache_clear();
}
WASM_EXPORT(wasm_effect_render_intro_field) u32 wasm_effect_render_intro_field(
    float tau, float m, float flip,
    float ringR,
    float barY0, float barY1, float barPIn, float barPOut, float barTIn, float barTOut, float barSp, u32 barActive,
    float lineYc, float linePlateau, float lineCore, float lineHw1, float lineHw2, u32 lineState, u32 lineActive,
    u32 lw, u32 lh,
    float W, float H,
    float baseW, float baseH,
    u32* outPixelsRGBA
) {
    return effect_render_intro_field_cpp(
        tau, m, flip,
        ringR,
        barY0, barY1, barPIn, barPOut, barTIn, barTOut, barSp, barActive,
        lineYc, linePlateau, lineCore, lineHw1, lineHw2, lineState, lineActive,
        lw, lh,
        W, H,
        baseW, baseH,
        outPixelsRGBA
    );
}
// 15. OBS Studio Matrix Pipeline & Stack (WASM C-API shell local adapter)
WASM_EXPORT(wasm_matrix_stack_reset) void wasm_matrix_stack_reset() {
    wasm_engine_shell().matrixStack.reset();
}
WASM_EXPORT(wasm_matrix_stack_push) void wasm_matrix_stack_push() {
    wasm_engine_shell().matrixStack.push();
}
WASM_EXPORT(wasm_matrix_stack_pop) void wasm_matrix_stack_pop() {
    wasm_engine_shell().matrixStack.pop();
}
WASM_EXPORT(wasm_matrix_stack_translate) void wasm_matrix_stack_translate(float tx, float ty, float tz) {
    wasm_engine_shell().matrixStack.translate(tx, ty, tz);
}
WASM_EXPORT(wasm_matrix_stack_scale) void wasm_matrix_stack_scale(float sx, float sy, float sz) {
    wasm_engine_shell().matrixStack.scale(sx, sy, sz);
}
WASM_EXPORT(wasm_matrix_stack_rotate_z) void wasm_matrix_stack_rotate_z(float rad) {
    wasm_engine_shell().matrixStack.rotate_z(rad);
}
WASM_EXPORT(wasm_matrix_stack_get_current) const float* wasm_matrix_stack_get_current() {
    return reinterpret_cast<const float*>(&wasm_engine_shell().matrixStack.current());
}
WASM_EXPORT(wasm_matrix4_ortho) void wasm_matrix4_ortho(
    float left, float right, float bottom, float top, float zNear, float zFar,
    float* out16Floats
) {
    if (!out16Floats) return;
    Matrix4 m;
    Matrix4::ortho(m, left, right, bottom, top, zNear, zFar);
    for (u32 i = 0; i < 16; i++) {
        out16Floats[i] = reinterpret_cast<const float*>(&m)[i];
    }
}
WASM_EXPORT(wasm_matrix4_perspective) void wasm_matrix4_perspective(
    float fovYDeg, float aspect, float zNear, float zFar,
    float* out16Floats
) {
    if (!out16Floats) return;
    Matrix4 m;
    Matrix4::perspective(m, fovYDeg, aspect, zNear, zFar);
    for (u32 i = 0; i < 16; i++) {
        out16Floats[i] = reinterpret_cast<const float*>(&m)[i];
    }
}
// 16. Natron Reverse-DAG RoD / RoI Optimization Engine
WASM_EXPORT(wasm_natron_optimize_render_plan) const RoiPlan* wasm_natron_optimize_render_plan(
    u64 algebraWord,
    float reqX1, float reqY1, float reqX2, float reqY2,
    float rodX1, float rodY1, float rodX2, float rodY2,
    double nowMs, double startMs, double endMs,
    float param0, float param1,
    float W, float H
) {
    RoiPlan& plan = wasm_engine_shell().natronPlan;
    Rect<float> req(reqX1, reqY1, reqX2, reqY2);
    Rect<float> rod(rodX1, rodY1, rodX2, rodY2);
    eval_roi_plan(
        algebraWord,
        req, rod,
        nowMs, startMs, endMs,
        param0, param1,
        W, H,
        plan
    );
    return &plan;
}
WASM_EXPORT(wasm_get_tier_enum) u32 wasm_get_tier_enum()
{
    return static_cast<u32>(MediaTier::Static) | (static_cast<u32>(MediaTier::Finite) << 8) | (static_cast<u32>(MediaTier::Continuous) << 16);
}
// 17. Native OpenGL ES 3.0 / WebGL2 Direct Renderer & GPU Transfer Queue
WASM_EXPORT(wasm_render_init) u32 wasm_render_init() {
    auto& r = default_render();
    if (r.init("#engine-canvas")) return 1u;
    return r.init("#native-gl-canvas") ? 1u : 0u;
}
WASM_EXPORT(wasm_render_has_context) u32 wasm_render_has_context() {
    return default_render().has_context() ? 1u : 0u;
}
WASM_EXPORT(wasm_render_set_hw_caps) void wasm_render_set_hw_caps(u32 capsMask) {
    default_render().set_hw_caps(capsMask);
}
WASM_EXPORT(wasm_render_get_hw_caps) u32 wasm_render_get_hw_caps() {
    return default_render().get_hw_caps();
}
WASM_EXPORT(wasm_render_set_export_mode) void wasm_render_set_export_mode(u32 enabled) {
    default_render().set_export_mode(enabled != 0u);
}
WASM_EXPORT(wasm_render_get_export_mode) u32 wasm_render_get_export_mode() {
    return default_render().is_export_mode() ? 1u : 0u;
}
WASM_EXPORT(wasm_render_get_arch_id) u32 wasm_render_get_arch_id() {
    return Render::get_arch_id();
}
WASM_EXPORT(wasm_render_sync_glyph_atlas) void wasm_render_sync_glyph_atlas() {
    default_render().sync_glyph_atlas();
}
WASM_EXPORT(wasm_render_alloc_texture) u32 wasm_render_alloc_texture() {
    return default_render().alloc_texture();
}
WASM_EXPORT(wasm_render_bind_texture) void wasm_render_bind_texture(u32 texId) {
    default_render().bind_texture(texId);
}
WASM_EXPORT(wasm_render_free_texture) void wasm_render_free_texture(u32 texId) {
    default_render().free_texture(texId);
}
WASM_EXPORT(wasm_render_prepare_upload) void wasm_render_prepare_upload(u32 texId, u32 flipY, u32 premulAlpha) {
    default_render().prepare_texture_upload(texId, flipY != 0u, premulAlpha != 0u);
}
WASM_EXPORT(wasm_render_notify_slot_media_updated) void wasm_render_notify_slot_media_updated(u32 slot) {
    default_render().notify_slot_media_updated(slot);
}
WASM_EXPORT(wasm_render_vsync_begin) u32 wasm_render_vsync_begin(double vsyncTs, u32 isInteractive) {
    return default_render().on_vsync_begin(vsyncTs, isInteractive);
}
WASM_EXPORT(wasm_render_get_late_latch_ms) float wasm_render_get_late_latch_ms() {
    return default_render().get_late_latch_ms();
}
WASM_EXPORT(wasm_render_get_vsync_period_ms) float wasm_render_get_vsync_period_ms() {
    return default_render().get_vsync_period_ms();
}
WASM_EXPORT(wasm_render_jit_step_lookahead) u32 wasm_render_jit_step_lookahead(double nowMs, double horizonMs) {
    return default_render().step_jit_lookahead(nowMs, horizonMs);
}
WASM_EXPORT(wasm_render_read_scene_rgba) u32 wasm_render_read_scene_rgba(u8* dstRgba, u32 width, u32 height) {
    return default_render().read_scene_rgba(dstRgba, width, height);
}
WASM_EXPORT(wasm_render_effect_preview) u32 wasm_render_effect_preview(
    const char* effectId,
    u32 srcTexId,
    u32 width,
    u32 height,
    double nowMs,
    double durMs,
    float bassLevelOverride,
    i32 bassHitOverride,
    u8* dstRgba
) {
    return default_render().render_effect_preview(
        effectId, srcTexId, width, height, nowMs, durMs,
        bassLevelOverride, bassHitOverride, dstRgba);
}
WASM_EXPORT(wasm_render_set_texture_opaque) void wasm_render_set_texture_opaque(u32 texId, u32 isOpaque) {
    default_render().set_texture_opaque(texId, isOpaque != 0u);
}
WASM_EXPORT(wasm_render_register_texture_dims) u32 wasm_render_register_texture_dims(u32 texId, u32 width, u32 height, u32 isDynamic) {
    return default_render().register_texture_dims(texId, width, height, isDynamic != 0u) ? 1u : 0u;
}
WASM_EXPORT(wasm_render_register_planar_video) u32 wasm_render_register_planar_video(u32 yTexId, u32 uvTexId, u32 width, u32 height, u32 yuvMatrixMode) {
    return default_render().register_planar_video_textures(yTexId, uvTexId, width, height, yuvMatrixMode) ? 1u : 0u;
}
WASM_EXPORT(wasm_render_upload_compressed_slice) u32 wasm_render_upload_compressed_slice(
    u32 texId, u32 glFormat, u32 width, u32 height, u32 mipCount, const u8* packedMips, const u32* mipSizes
) {
    return default_render().upload_compressed_texture_array_slice(texId, glFormat, width, height, mipCount, packedMips, mipSizes) ? 1u : 0u;
}
WASM_EXPORT(wasm_fx_register_static_texture) void wasm_fx_register_static_texture(u32 slot, u32 texId, u32 width, u32 height) {
    default_render().bind_static_texture(slot, texId, width, height);
}
WASM_EXPORT(wasm_render_get_glyph_atlas_tex_id) u32 wasm_render_get_glyph_atlas_tex_id() {
    return default_render().get_glyph_atlas_tex_id();
}
WASM_EXPORT(wasm_render_get_scene_fbo_id) u32 wasm_render_get_scene_fbo_id() {
    return default_render().get_scene_fbo_id();
}
WASM_EXPORT(wasm_render_get_scene_tex_id) u32 wasm_render_get_scene_tex_id() {
    return default_render().get_scene_tex_id();
}
WASM_EXPORT(wasm_render_get_glyph_upload_scratch) float* wasm_render_get_glyph_upload_scratch() {
    return default_render().get_glyph_upload_scratch();
}
WASM_EXPORT(wasm_render_get_line_widths_scratch) float* wasm_render_get_line_widths_scratch() {
    return default_render().get_line_widths_scratch();
}
WASM_EXPORT(wasm_render_store_glyph_cache) void wasm_render_store_glyph_cache(
    u32 cacheSlot,
    u32 glyphCount,
    u32 lineCount,
    float lineHeight,
    u32 alignCode,
    float baselineOffset
) {
    auto& r = default_render();
    r.store_glyph_cache(
        cacheSlot,
        r.get_glyph_upload_scratch(),
        glyphCount,
        r.get_line_widths_scratch(),
        lineCount,
        lineHeight,
        alignCode,
        baselineOffset
    );
}
WASM_EXPORT(wasm_render_execute_frame) u32 wasm_render_execute_frame(
    u32 width, u32 height,
    u32 compositeMode,
    u32 useNativeRenderPlan,
    u32 commandCount,
    u32 staticPrefixCount,
    u32 staticKey,
    u32 dirtyRectCount,
    float bgR, float bgG, float bgB, float bgA,
    u32 blitToScreen
) {
    return default_render().execute_frame(
        width, height,
        compositeMode,
        useNativeRenderPlan,
        commandCount,
        staticPrefixCount,
        staticKey,
        dirtyRectCount,
        bgR, bgG, bgB, bgA,
        blitToScreen
    );
}
WASM_EXPORT(wasm_render_timeline_frame) u32 wasm_render_timeline_frame(
    double nowMs,
    u32 width, u32 height,
    u32 frameTick,
    u32 sceneValid,
    float bgR, float bgG, float bgB, float bgA,
    u32 blitToScreen
) {
    return default_render().render_timeline_frame(
        nowMs, width, height,
        frameTick, sceneValid,
        bgR, bgG, bgB, bgA,
        blitToScreen
    );
}
WASM_EXPORT(wasm_render_set_slot_texture) void wasm_render_set_slot_texture(u32 slot, u32 texId) {
    default_render().set_slot_texture(slot, texId);
}
WASM_EXPORT(wasm_render_rasterize_path_slot) u32 wasm_render_rasterize_path_slot(
    u32 slot, u32 cw, u32 ch,
    float vbX, float vbY, float vbW, float vbH,
    u32 fillRgba, u32 strokeRgba, float strokeWidth,
    u32 fillRule, u32 lineCap)
{
    return default_render().rasterize_path_slot(slot, cw, ch, vbX, vbY, vbW, vbH, fillRgba, strokeRgba, strokeWidth, fillRule, lineCap);
}
WASM_EXPORT(wasm_render_get_path_raster_dim) u32 wasm_render_get_path_raster_dim(u32 slot) {
    return default_render().get_path_raster_dim(slot);
}
WASM_EXPORT(wasm_render_ensure_path_resolution) u32 wasm_render_ensure_path_resolution(u32 slot, float screenW, float screenH) {
    return default_render().ensure_path_slot_resolution(slot, screenW, screenH) ? 1u : 0u;
}
WASM_EXPORT(wasm_render_get_slot_textures_ptr) u32* wasm_render_get_slot_textures_ptr() {
    return default_render().get_slot_textures_ptr();
}
WASM_EXPORT(wasm_render_set_resource_texture) void wasm_render_set_resource_texture(u32 resourceId, u32 texId) {
    default_render().set_resource_texture(resourceId, texId);
}
WASM_EXPORT(wasm_res_commit_texture) void wasm_res_commit_texture(
    u32 resourceId, u32 texId, u32 width, u32 height, u32 bytes
) {
    resource_registry().commit_texture(
        resourceId, texId, static_cast<u16>(width), static_cast<u16>(height), bytes);
    default_render().set_resource_texture(resourceId, texId);
}
WASM_EXPORT(wasm_res_commit_font) u32 wasm_res_commit_font(
    u32 resourceId, const char* path, u32 pathLen, u32 byteCount
) {
    const u16 fileId = font::FontMap::instance().commitUpload(path, pathLen, byteCount);
    if (fileId != 0u) {
        resource_registry().commit_loaded(resourceId, byteCount);
        default_render().invalidate_all_text_caches();
    } else {
        resource_registry().mark_absent(resourceId);
    }
    return static_cast<u32>(fileId);
}
WASM_EXPORT(wasm_res_schedule_project_fonts) void wasm_res_schedule_project_fonts() {
    default_render().schedule_project_fonts();
}
WASM_EXPORT(wasm_render_calculate_resource_id) u32 wasm_render_calculate_resource_id(const char* src) {
    if (!src || !*src) return 0u;
    return hash31_bytes(src, std::strlen(src));
}
WASM_EXPORT(wasm_render_set_slot_glyph_cache) void wasm_render_set_slot_glyph_cache(u32 slot, u32 cacheSlot) {
    default_render().set_slot_glyph_cache(slot, cacheSlot);
}
WASM_EXPORT(wasm_render_get_glyph_cache_count) u32 wasm_render_get_glyph_cache_count(u32 cacheSlot) {
    return default_render().get_glyph_cache_count(cacheSlot);
}
WASM_EXPORT(wasm_render_reset_project_state) void wasm_render_reset_project_state() {
    default_render().reset_project_state();
}
WASM_EXPORT(wasm_flush_gpu_transfer_queue) void wasm_flush_gpu_transfer_queue() {
    engineManager().gpu_queue().flush(default_render().has_context());
}
WASM_EXPORT(wasm_get_transfer_queue_count) u32 wasm_get_transfer_queue_count() {
    return engineManager().gpu_queue().count;
}
WASM_EXPORT(wasm_render_get_batch_buffer_ptr) u64* wasm_render_get_batch_buffer_ptr() {
    return wasm_engine_shell().ensure_batch_hashes();
}
WASM_EXPORT(wasm_pos_css_planes_ensure) void wasm_pos_css_planes_ensure(u32 minCount) {
    auto& pl = timeline_position().planes();
    pl.ensure_capacity(minCount);
    if (minCount > pl.count) pl.count = std::min(minCount, limits::Timeline::MAX_HIER_SLOTS);
}
WASM_EXPORT(wasm_pos_get_css_plane_ptr) void* wasm_pos_get_css_plane_ptr(u32 planeId) {
    if (planeId >= static_cast<u32>(css::Plane::Count)) return nullptr;
    return timeline_position().planes().plane_ptr(static_cast<css::Plane>(planeId));
}
WASM_EXPORT(wasm_pos_css_planes_apply_layout_clamps) void wasm_pos_css_planes_apply_layout_clamps() {
    timeline_position().planes().apply_layout_clamps();
}
WASM_EXPORT(wasm_pos_css_planes_eval_time_windows) u32 wasm_pos_css_planes_eval_time_windows(float nowMs, float* outProgress, u32 n) {
    return timeline_position().planes().eval_time_windows_simd(nowMs, outProgress, n);
}
WASM_EXPORT(wasm_pos_planes_eval_slice) u32 wasm_pos_planes_eval_slice(
    u32 workerIdx, u32 workerCount, float nowMs, float* outProgress, u32 n
) {
    return timeline_position().planes().eval_time_slice_simd(workerIdx, workerCount, nowMs, outProgress, n);
}
// Tier-2 Native WASM 2.0 + SIMD128 Micro-JIT Compiler Exports
WASM_EXPORT(wasm_jit_compile_expr) u32 wasm_jit_compile_expr(const char* src, u32 len) {
    if (!src || len == 0u) return static_cast<u32>(jit::Status::InvalidTape);
    const u16 tapeId = vm::VM::get().compile(StringSpan{src, len});
    if (tapeId == 0u) return static_cast<u32>(jit::Status::InvalidTape);
    return static_cast<u32>(jit::Wasm::instance().compile_tape(tapeId));
}
WASM_EXPORT(wasm_jit_compile_tape) u32 wasm_jit_compile_tape(u32 tapeId) {
    return static_cast<u32>(jit::Wasm::instance().compile_tape(static_cast<u16>(tapeId)));
}
WASM_EXPORT(wasm_jit_get_binary_ptr) const u8* wasm_jit_get_binary_ptr() {
    return jit::Wasm::instance().binary_ptr();
}
WASM_EXPORT(wasm_jit_get_binary_len) u32 wasm_jit_get_binary_len() {
    return jit::Wasm::instance().binary_len();
}
WASM_EXPORT(wasm_jit_get_binary_hash) u64 wasm_jit_get_binary_hash() {
    return jit::Wasm::instance().binary_hash();
}
WASM_EXPORT(wasm_jit_eval_vm_scalar_ref) u32 wasm_jit_eval_vm_scalar_ref(const char* src, u32 len, const float* inVec4Chunk, float* outVec4Chunk) {
    if (!src || len == 0u || !inVec4Chunk || !outVec4Chunk) return 0u;
    const u16 tapeId = vm::VM::get().compile(StringSpan{src, len});
    if (tapeId == 0u) return 0u;
    for (u32 lane = 0u; lane < 4u; ++lane) {
        vm::Env env{};
        for (u32 i = 0u; i < vm::IN_NB; ++i) env.in[i] = inVec4Chunk[i * 4u + lane];
        vm::VM::get().exec(tapeId, env);
        for (u32 o = 0u; o < jit::Wasm::kOutCount; ++o) outVec4Chunk[o * 4u + lane] = env.out[o];
    }
    return 1u;
}
WASM_EXPORT(wasm_render_batch_evaluate)
u32 wasm_render_batch_evaluate(double startMs, double endMs, double stepMs, u32 maxFrames) {
    assert(stepMs > 0.0 && startMs <= endMs && maxFrames > 0u);
    u64* dst = wasm_engine_shell().ensure_batch_hashes();
    if (!dst) return 0u;
    const u32 limit = (maxFrames < BATCH_EVAL_MAX_FRAMES) ? maxFrames : BATCH_EVAL_MAX_FRAMES;
    u32 frameCount = 0u;
    for (double t = startMs; t <= endMs && frameCount < limit; t += stepMs) {
        const TimePoint timeMs = static_cast<TimePoint>(t);
        const StateInfo<>& st = *timeline_position_advance(timeMs);
        dst[frameCount++] = st.key;
    }
    return frameCount;
}

// ============================================================================
// SINGLE SOURCE OF TRUTH (SSOT) ENGINE CONTRACT EXPORT (C++ -> JS ONCE ON INIT)
// ============================================================================
static constexpr AbiContractValues kAbiContract = {
    1u,                                                           // abiVersion
    limits::Stage::DEFAULT_W,                                     // defaultStageW
    limits::Stage::DEFAULT_H,                                     // defaultStageH
    limits::Stage::MAX_EXPORT_W,                                  // maxExportW
    limits::Stage::MAX_EXPORT_H,                                  // maxExportH
    limits::Timeline::MAX_SLOTS,                                  // maxTimelineSlots
    limits::Timeline::MAX_DISPLAY_COMMANDS,                       // maxDisplayCommands
    limits::Timeline::MAX_KEYFRAMES_PER_SLOT,                     // maxKeyframesPerSlot
    limits::Text::GLYPH_CACHE_SLOTS,                              // maxGlyphCacheSlots
    limits::Text::MAX_RENDER_GLYPHS,                              // maxRenderGlyphs
    limits::Text::ATLAS_DIM,                                      // glyphAtlasDim
    limits::Timeline::TIME_CHUNK_SHIFT,                           // timeChunkShift
    limits::Spatial::TILE_GRID_COLS,                              // tileGridCols
    static_cast<u32>(limits::Spatial::DIRTY_TILE_FULL_COUNT),     // dirtyTileFullCount
    limits::Gpu::MAX_TEX_UNITS,                                   // maxTexUnits
    limits::Spatial::CHUNK_GPU_L2_BYTES,                          // chunkGpuL2Bytes
    limits::Spatial::CHUNK_CPU_L2_BYTES,                          // chunkCpuL2Bytes
    limits::Spatial::SLAB_HEADER_BYTES,                           // slabHeaderBytes
    static_cast<u32>(limits::Stage::GPU_TT_MAX_FRAME_BYTES >> 20),// gpuTtMaxFrameMiB
    static_cast<u32>(limits::Timeline::SEEK_DELTA_MS),            // seekDeltaThresholdMs
    static_cast<u16>(offsetof(SlabHeader, frameSeq)),             // slabOffFrameSeq
    static_cast<u16>(offsetof(SlabHeader, chunkId)),              // slabOffChunkId
    static_cast<u16>(offsetof(SlabHeader, coreW)),                // slabOffCoreW
    static_cast<u16>(offsetof(SlabHeader, coreH)),                // slabOffCoreH
    static_cast<u16>(offsetof(SlabHeader, dstX)),                 // slabOffDstX
    static_cast<u16>(offsetof(SlabHeader, dstY)),                 // slabOffDstY
    static_cast<u16>(offsetof(SlabHeader, haloL)),                // slabOffHaloL
    static_cast<u16>(offsetof(SlabHeader, haloT)),                // slabOffHaloT
    static_cast<u16>(offsetof(SlabHeader, haloW)),                // slabOffHaloW
    static_cast<u16>(offsetof(SlabHeader, haloH)),                // slabOffHaloH
    static_cast<u16>(offsetof(SlabHeader, fullW)),                // slabOffFullW
    static_cast<u16>(offsetof(SlabHeader, fullH)),                // slabOffFullH
    static_cast<u16>(offsetof(SlabHeader, strideBytes)),          // slabOffStride
    static_cast<u16>(offsetof(SlabHeader, payloadBytes)),         // slabOffPayload
    static_cast<u16>(offsetof(SlabHeader, flags)),                // slabOffFlags
    static_cast<u16>(limits::SharedChannel::CMD_SLOT_BASE),       // sharedCmdSlotBase
    static_cast<u16>(limits::SharedChannel::CMD_SLOT_STRIDE),     // sharedCmdSlotStride
    static_cast<u16>(sizeof(QuadMeta)),                           // quadMetaBytes
    static_cast<u32>(sizeof(StateInfo<Mask<u64[1]>>)),            // stateInfoBytes
    effect::FUSION_MAX_STAGES,                                    // maxFusedStages
    effect::FUSION_MAX_EPOCHS                                     // maxFusedEpochs
};

static const AbiContractValues& abi_contract() noexcept { return kAbiContract; }
