// Cold ABI handshake. Layout is derived from the actual C++ types, never JS offsets.
#pragma once
#include "telemetry.h"
#include "shared.h"
#include "dsp.h"
#include "ssot.h"
#include <string>
#include <type_traits>

namespace stockcut::abi {
// Bump for incompatible field semantics or exported API changes. Layout moves are
// discovered through offsetof and do not require handwritten JS offsets.
inline constexpr u32 API_VERSION = 2u;

template<class T> constexpr const char* scalar_type() {
    if constexpr (std::is_same_v<T, float>) return "f32";
    else if constexpr (std::is_same_v<T, double>) return "f64";
    else if constexpr (std::is_integral_v<T> && sizeof(T) == 2 && std::is_unsigned_v<T>) return "u16";
    else if constexpr (std::is_integral_v<T> && sizeof(T) == 4) return std::is_unsigned_v<T> ? "u32" : "i32";
    else if constexpr (std::is_integral_v<T> && sizeof(T) == 8 && std::is_unsigned_v<T>) return "u64";
    else return "bytes";
}

inline const std::string& description(const AbiContractValues& contract) {
    static const std::string value = [&] {
        std::string out = "{\"apiVersion\":" + std::to_string(API_VERSION) +
            ",\"pointerBytes\":" + std::to_string(sizeof(void*)) + ",\"littleEndian\":true,\"constants\":{\"maxAudioTracks\":" +
            std::to_string(MAX_AUDIO_TRACKS) + ",\"masterAudioSlot\":" + std::to_string(MAX_AUDIO_TRACKS - 1u) +
            ",\"maxAudioVolKeyframes\":" + std::to_string(MAX_AUDIO_VOL_KF) + "},\"contract\":{";
        bool firstContractField = true;
        auto contractField = [&](const char* name, auto fieldValue) {
            if (!firstContractField) out += ',';
            firstContractField = false;
            out += '"'; out += name; out += "\":";
            out += std::to_string(fieldValue);
        };
        auto begin = [&](const char* name, usize size, usize alignment) {
            if (out.back() == '}') out += ',';
            out += '"'; out += name;
            out += "\":{\"size\":" + std::to_string(size) + ",\"align\":" + std::to_string(alignment) + ",\"fields\":{";
        };
        auto field = [&](const char* name, const char* type, usize offset, usize size) {
            if (out.back() == '}') out += ',';
            out += '"'; out += name; out += "\":{\"type\":\""; out += type;
            out += "\",\"offset\":" + std::to_string(offset) + ",\"size\":" + std::to_string(size) + '}';
        };
#define ABI_BEGIN(T) static_assert(std::is_standard_layout_v<T>); begin(#T, sizeof(T), alignof(T))
#define ABI_FIELD(T, F) field(#F, scalar_type<decltype(T::F)>(), offsetof(T, F), sizeof(T::F))
#define ABI_VALUE(F) contractField(#F, contract.F)
    ABI_VALUE(abiVersion);
    ABI_VALUE(defaultStageW);
    ABI_VALUE(defaultStageH);
    ABI_VALUE(maxExportW);
    ABI_VALUE(maxExportH);
    ABI_VALUE(maxTimelineSlots);
    ABI_VALUE(maxDisplayCommands);
    ABI_VALUE(maxKeyframesPerSlot);
    ABI_VALUE(maxGlyphCacheSlots);
    ABI_VALUE(maxRenderGlyphs);
    ABI_VALUE(glyphAtlasDim);
    ABI_VALUE(timeChunkShift);
    ABI_VALUE(tileGridCols);
    ABI_VALUE(dirtyTileFullCount);
    ABI_VALUE(maxTexUnits);
    ABI_VALUE(chunkGpuL2Bytes);
    ABI_VALUE(chunkCpuL2Bytes);
    ABI_VALUE(slabHeaderBytes);
    ABI_VALUE(gpuTtMaxFrameMiB);
    ABI_VALUE(seekDeltaThresholdMs);
    ABI_VALUE(slabOffFrameSeq);
    ABI_VALUE(slabOffChunkId);
    ABI_VALUE(slabOffCoreW);
    ABI_VALUE(slabOffCoreH);
    ABI_VALUE(slabOffDstX);
    ABI_VALUE(slabOffDstY);
    ABI_VALUE(slabOffHaloL);
    ABI_VALUE(slabOffHaloT);
    ABI_VALUE(slabOffHaloW);
    ABI_VALUE(slabOffHaloH);
    ABI_VALUE(slabOffFullW);
    ABI_VALUE(slabOffFullH);
    ABI_VALUE(slabOffStride);
    ABI_VALUE(slabOffPayload);
    ABI_VALUE(slabOffFlags);
    ABI_VALUE(sharedCmdSlotBase);
    ABI_VALUE(sharedCmdSlotStride);
    ABI_VALUE(quadMetaBytes);
    ABI_VALUE(stateInfoBytes);
    ABI_VALUE(maxFusedStages);
    ABI_VALUE(maxFusedEpochs);
    out += "},\"layouts\":{";
        ABI_BEGIN(Telemetry);
        ABI_FIELD(Telemetry, fps);
        ABI_FIELD(Telemetry, frameTimeMs);
        ABI_FIELD(Telemetry, cpuTimeMs);
        ABI_FIELD(Telemetry, nowMs);
        ABI_FIELD(Telemetry, currentHash);
        ABI_FIELD(Telemetry, frameIndex);
        ABI_FIELD(Telemetry, renderMode);
        ABI_FIELD(Telemetry, dirtyN);
        ABI_FIELD(Telemetry, culledCount);
        ABI_FIELD(Telemetry, activeFxCount);
        ABI_FIELD(Telemetry, activeLayersCount);
        ABI_FIELD(Telemetry, styleEpoch);
        ABI_FIELD(Telemetry, fontsVer);
        ABI_FIELD(Telemetry, mediaVer);
        ABI_FIELD(Telemetry, baseW);
        ABI_FIELD(Telemetry, baseH);
        ABI_FIELD(Telemetry, previewW);
        ABI_FIELD(Telemetry, previewH);
        ABI_FIELD(Telemetry, scale);
        ABI_FIELD(Telemetry, dpr);
        ABI_FIELD(Telemetry, ttHits);
        ABI_FIELD(Telemetry, ttMisses);
        ABI_FIELD(Telemetry, zobristBreakers);
        ABI_FIELD(Telemetry, dirtyAreaPx);
        ABI_FIELD(Telemetry, flags);
        ABI_FIELD(Telemetry, heartbeat);
        ABI_FIELD(Telemetry, fullCount);
        ABI_FIELD(Telemetry, dirtyCount);
        ABI_FIELD(Telemetry, noneCount);
        ABI_FIELD(Telemetry, unifiedPullCount);
        ABI_FIELD(Telemetry, stageFxFusedCount);
        ABI_FIELD(Telemetry, bloomOpCount);
        ABI_FIELD(Telemetry, cpuFoldedFxCount);
        ABI_FIELD(Telemetry, directScreenCount);
        ABI_FIELD(Telemetry, regimePlanHits);
        ABI_FIELD(Telemetry, gpuTimeMs);
        ABI_FIELD(Telemetry, presentFps);
        ABI_FIELD(Telemetry, lateLatchMs);
        ABI_FIELD(Telemetry, vsyncPeriodMs);
        ABI_FIELD(Telemetry, jitActiveArm);
        ABI_FIELD(Telemetry, jitTierState);
        ABI_FIELD(Telemetry, jitArmSwitches);
        ABI_FIELD(Telemetry, gpuInFlight);
        out += "}}";
        ABI_BEGIN(SharedState);
        ABI_FIELD(SharedState, currentTimeMs);
        ABI_FIELD(SharedState, projectDurationMs);
        ABI_FIELD(SharedState, playbackState);
        ABI_FIELD(SharedState, activeItemsCount);
        ABI_FIELD(SharedState, activeMask);
        ABI_FIELD(SharedState, frameIndex);
        ABI_FIELD(SharedState, playbackRate);
        ABI_FIELD(SharedState, commandCount);
        ABI_FIELD(SharedState, zobristHashLow);
        ABI_FIELD(SharedState, zobristHashHigh);
        ABI_FIELD(SharedState, renderDecision);
        ABI_FIELD(SharedState, flags);
        ABI_FIELD(SharedState, activeBgColorRgba);
        ABI_FIELD(SharedState, activeTextColorRgba);
        ABI_FIELD(SharedState, activeBassHitIdx);
        ABI_FIELD(SharedState, stateTransferPolicy);
        ABI_FIELD(SharedState, gpuUploadedBytes);
        ABI_FIELD(SharedState, gpuTransferCmdCount);
        ABI_FIELD(SharedState, dirtyPagesSynced);
        ABI_FIELD(SharedState, dirtySlotsMaskLo);
        ABI_FIELD(SharedState, dirtySlotsMaskHi);
        ABI_FIELD(SharedState, ufeDrawCalls);
        ABI_FIELD(SharedState, ufeStageFxCount);
        ABI_FIELD(SharedState, ufeBloomOps);
        ABI_FIELD(SharedState, ufeCpuFolded);
        ABI_FIELD(SharedState, ufeDirectPullFrames);
        ABI_FIELD(SharedState, activeQuadCount);
        ABI_FIELD(SharedState, activeVisualCount);
        ABI_FIELD(SharedState, abiRevision);
        out += "}}";
        ABI_BEGIN(VolPt);
        ABI_FIELD(VolPt, offsetMs);
        ABI_FIELD(VolPt, volume);
        out += "}}";
        ABI_BEGIN(VolEnv);
        ABI_FIELD(VolEnv, initialVolume);
        ABI_FIELD(VolEnv, count);
        ABI_FIELD(VolEnv, points);
        out += "}}";
        ABI_BEGIN(SyncInfo);
        ABI_FIELD(SyncInfo, actionMask);
        ABI_FIELD(SyncInfo, targetSec);
        ABI_FIELD(SyncInfo, targetVolume);
        ABI_FIELD(SyncInfo, driftEma);
        out += "}}";
#undef ABI_FIELD
#undef ABI_VALUE
#undef ABI_BEGIN
        out += "}}";
        return out;
    }();
    return value;
}
} // namespace stockcut::abi
