// Validated once per WASM instance. Offsets and strides come from C++ offsetof/sizeof.
(function (global) {
    'use strict';
    const API_VERSION = 2;
    const TYPE_BYTES = Object.freeze({ u16: 2, i32: 4, u32: 4, u64: 8, f32: 4, f64: 8, bytes: 1 });
    // Required names and scalar types are the JS API; byte offsets are not.
    const CONTRACT_FIELDS = {
        "abiVersion": "u32",
        "defaultStageW": "u32",
        "defaultStageH": "u32",
        "maxExportW": "u32",
        "maxExportH": "u32",
        "maxTimelineSlots": "u32",
        "maxDisplayCommands": "u32",
        "maxKeyframesPerSlot": "u32",
        "maxGlyphCacheSlots": "u32",
        "maxRenderGlyphs": "u32",
        "glyphAtlasDim": "u32",
        "timeChunkShift": "u32",
        "tileGridCols": "u32",
        "dirtyTileFullCount": "u32",
        "maxTexUnits": "u32",
        "chunkGpuL2Bytes": "u32",
        "chunkCpuL2Bytes": "u32",
        "slabHeaderBytes": "u32",
        "gpuTtMaxFrameMiB": "u32",
        "seekDeltaThresholdMs": "u32",
        "slabOffFrameSeq": "u16",
        "slabOffChunkId": "u16",
        "slabOffCoreW": "u16",
        "slabOffCoreH": "u16",
        "slabOffDstX": "u16",
        "slabOffDstY": "u16",
        "slabOffHaloL": "u16",
        "slabOffHaloT": "u16",
        "slabOffHaloW": "u16",
        "slabOffHaloH": "u16",
        "slabOffFullW": "u16",
        "slabOffFullH": "u16",
        "slabOffStride": "u16",
        "slabOffPayload": "u16",
        "slabOffFlags": "u16",
        "sharedCmdSlotBase": "u16",
        "sharedCmdSlotStride": "u16",
        "quadMetaBytes": "u16",
        "stateInfoBytes": "u32",
        "maxFusedStages": "u32",
        "maxFusedEpochs": "u32"
    };
    const REQUIRED = {
    "Telemetry": {
        "fps": "f64",
        "frameTimeMs": "f64",
        "cpuTimeMs": "f64",
        "nowMs": "f64",
        "currentHash": "u64",
        "frameIndex": "u32",
        "renderMode": "u32",
        "dirtyN": "u32",
        "culledCount": "u32",
        "activeFxCount": "u32",
        "activeLayersCount": "u32",
        "styleEpoch": "u32",
        "fontsVer": "u32",
        "mediaVer": "u32",
        "baseW": "u32",
        "baseH": "u32",
        "previewW": "u32",
        "previewH": "u32",
        "scale": "f32",
        "dpr": "f32",
        "ttHits": "u32",
        "ttMisses": "u32",
        "zobristBreakers": "u32",
        "dirtyAreaPx": "u32",
        "flags": "u32",
        "heartbeat": "u32",
        "fullCount": "u32",
        "dirtyCount": "u32",
        "noneCount": "u32",
        "unifiedPullCount": "u32",
        "stageFxFusedCount": "u32",
        "bloomOpCount": "u32",
        "cpuFoldedFxCount": "u32",
        "directScreenCount": "u32",
        "regimePlanHits": "u32",
        "gpuTimeMs": "f32",
        "presentFps": "f32",
        "lateLatchMs": "f32",
        "vsyncPeriodMs": "f32",
        "jitActiveArm": "u32",
        "jitTierState": "u32",
        "jitArmSwitches": "u32",
        "gpuInFlight": "u32"
    },
    "SharedState": {
        "currentTimeMs": "f64",
        "projectDurationMs": "f64",
        "playbackState": "u32",
        "activeItemsCount": "u32",
        "activeMask": "u64",
        "frameIndex": "u32",
        "playbackRate": "f32",
        "commandCount": "u32",
        "zobristHashLow": "u32",
        "zobristHashHigh": "u32",
        "renderDecision": "u32",
        "flags": "u32",
        "activeBgColorRgba": "u32",
        "activeTextColorRgba": "u32",
        "activeBassHitIdx": "u32",
        "stateTransferPolicy": "u32",
        "gpuUploadedBytes": "u32",
        "gpuTransferCmdCount": "u32",
        "dirtyPagesSynced": "u32",
        "dirtySlotsMaskLo": "u32",
        "dirtySlotsMaskHi": "u32",
        "ufeDrawCalls": "u32",
        "ufeStageFxCount": "u32",
        "ufeBloomOps": "u32",
        "ufeCpuFolded": "u32",
        "ufeDirectPullFrames": "u32",
        "activeQuadCount": "u32",
        "activeVisualCount": "u32",
        "abiRevision": "u32"
    },
    "VolPt": {
        "offsetMs": "i32",
        "volume": "f32"
    },
    "VolEnv": {
        "initialVolume": "f32",
        "count": "u32",
        "points": "bytes"
    },
    "SyncInfo": {
        "actionMask": "u32",
        "targetSec": "f32",
        "targetVolume": "f32",
        "driftEma": "f32"
    }
};

    function fail(message) { throw new Error('[Stockcut ABI] ' + message); }

    function validate(description) {
        if (!description || description.apiVersion !== API_VERSION || description.pointerBytes !== 4 || description.littleEndian !== true)
            fail('Incompatible runtime. Reload matching JavaScript and WASM artifacts.');
        const layouts = {};
        for (const [name, fields] of Object.entries(REQUIRED)) {
            const source = description.layouts && description.layouts[name];
            if (!source || !Number.isSafeInteger(source.size) || source.size <= 0 ||
                !Number.isSafeInteger(source.align) || source.align <= 0 || source.size % source.align)
                fail('Invalid layout: ' + name);
            const indices = {}, bytes = {};
            const occupied = [];
            for (const [field, type] of Object.entries(fields)) {
                const entry = source.fields && source.fields[field];
                const width = TYPE_BYTES[type];
                if (!entry || entry.type !== type || !Number.isSafeInteger(entry.offset) || entry.offset < 0 ||
                    !Number.isSafeInteger(entry.size) || entry.size <= 0 || entry.offset % width ||
                    (type !== 'bytes' && entry.size !== width) || entry.offset + entry.size > source.size)
                    fail('Invalid field: ' + name + '.' + field);
                if (occupied.some(([start, end]) => entry.offset < end && entry.offset + entry.size > start))
                    fail('Overlapping field: ' + name + '.' + field);
                occupied.push([entry.offset, entry.offset + entry.size]);
                indices[field] = entry.offset / width;
                bytes[field] = entry.offset;
            }
            // Split u64 reads use u32 views without allocating a BigInt per frame.
            for (const [field, type] of Object.entries(fields)) if (type === 'u64') {
                indices[field + 'Lo'] = bytes[field] / 4;
                indices[field + 'Hi'] = bytes[field] / 4 + 1;
            }
            layouts[name] = Object.freeze({ size: source.size, align: source.align,
                index: Object.freeze(indices), byte: Object.freeze(bytes) });
        }
        const c = description.constants;
        if (!c || !Number.isInteger(c.maxAudioTracks) || c.maxAudioTracks < 2 ||
            c.masterAudioSlot !== c.maxAudioTracks - 1 || !Number.isInteger(c.maxAudioVolKeyframes) || c.maxAudioVolKeyframes < 1 ||
            description.layouts.VolEnv.fields.points.size !== c.maxAudioVolKeyframes * layouts.VolPt.size)
            fail('Invalid audio capacities.');
        const rawContract = description.contract;
        const contract = {};
        for (const [field, type] of Object.entries(CONTRACT_FIELDS)) {
            const value = rawContract && rawContract[field];
            const max = type === 'u16' ? 0xFFFF : 0xFFFFFFFF;
            if (!Number.isSafeInteger(value) || value < 0 || value > max)
                fail('Invalid contract value: ' + field);
            contract[field] = value;
        }
        if (contract.abiVersion !== 1) fail('Unsupported contract semantics.');
        return Object.freeze({ layouts: Object.freeze(layouts), constants: Object.freeze({ ...c }),
            contract: Object.freeze(contract), apiVersion: API_VERSION });
    }

    function region(module, ptr, length, alignment = 1) {
        if (!Number.isSafeInteger(ptr) || ptr <= 0 || ptr % alignment || !Number.isSafeInteger(length) || length <= 0 ||
            ptr + length > module.HEAPU8.buffer.byteLength) fail('Invalid native memory region.');
    }

    function bind(module) {
        if (!module._wasm_get_abi_json_ptr || !module._wasm_get_abi_json_length)
            fail('Runtime has no versioned ABI. Rebuild and publish matching artifacts.');
        const ptr = module._wasm_get_abi_json_ptr() >>> 0;
        const length = module._wasm_get_abi_json_length() >>> 0;
        region(module, ptr, length);
        const abi = validate(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(module.HEAPU8.subarray(ptr, ptr + length))));
        const getters = { Telemetry: '_wasm_get_telemetry_ptr', SharedState: '_wasm_get_shared_state_ptr',
            VolEnv: '_wasm_audio_get_volume_envelopes_ptr', SyncInfo: '_wasm_audio_get_sync_result_ptr' };
        const pointers = {};
        for (const [name, getter] of Object.entries(getters)) {
            if (typeof module[getter] !== 'function') fail('Missing export: ' + getter);
            pointers[name] = module[getter]() >>> 0;
            const layout = abi.layouts[name];
            region(module, pointers[name], layout.size * (name === 'VolEnv' ? abi.constants.maxAudioTracks : 1), layout.align);
        }
        const contract = abi.contract;
        const view = new DataView(module.HEAPU8.buffer);
        if (view.getUint32(pointers.SharedState + abi.layouts.SharedState.byte.abiRevision, true) !== 2)
            fail('Unsupported contract/state semantics.');
        const slabOff = {};
        for (const key of ['FrameSeq', 'ChunkId', 'CoreW', 'CoreH', 'DstX', 'DstY', 'HaloL', 'HaloT', 'HaloW', 'HaloH', 'FullW', 'FullH', 'Stride', 'Payload', 'Flags'])
            slabOff[key[0].toLowerCase() + key.slice(1)] = contract['slabOff' + key];
        const limits = Object.freeze({ ...contract, slabOff: Object.freeze(slabOff) });
        return Object.freeze({ ...abi, pointers: Object.freeze(pointers), limits });
    }

    const api = Object.freeze({ bind, validate });
    global.StockcutAbi = api;
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
