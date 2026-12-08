'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const runtimeFactory = require(path.join(ROOT, 'js', 'stockcut_runtime.js'));
const wasmBytes = fs.readFileSync(path.join(ROOT, 'js', 'stockcut.wasm'));

async function main() {
    let hostMemory = null;
    const mod = await runtimeFactory({
        noInitialRun: true,
        instantiateWasm(imports, successCallback) {
            WebAssembly.instantiate(wasmBytes, imports).then((res) => {
                hostMemory = Object.values(res.instance.exports).find(v => v instanceof WebAssembly.Memory)
                    || Object.values(imports.env || {}).find(v => v instanceof WebAssembly.Memory)
                    || null;
                successCallback(res.instance, res.module);
            });
            return {};
        }
    });
    assert.ok(hostMemory instanceof WebAssembly.Memory);
    mod.wasmMemory = hostMemory;
    const enc = new TextEncoder();

    function loadJson(obj, stageW = 1920.0, stageH = 1080.0) {
        const text = typeof obj === 'string' ? obj : JSON.stringify(obj);
        const bytes = enc.encode(text);
        const ptr = mod._wasm_manager_get_project_json_ptr() >>> 0;
        const cap = mod._wasm_manager_get_project_json_capacity() >>> 0;
        assert.ok(bytes.length + 1 <= cap);
        mod.HEAPU8.set(bytes, ptr);
        mod.HEAPU8[ptr + bytes.length] = 0;
        mod._wasm_manager_load_project_json(bytes.length, stageW, stageH);
        return mod._wasm_manager_get_project_compile_status() >>> 0;
    }

    function readSlotState(slot) {
        const abiPtr = mod._wasm_pos_get_eval_planes_ptr() >>> 0;
        const dv = new DataView(mod.wasmMemory.buffer, abiPtr, 32);
        const box4Ptr   = dv.getUint32(0, true);
        const xform4Ptr = dv.getUint32(4, true);
        const fBox   = new Float32Array(mod.wasmMemory.buffer, box4Ptr + slot * 16, 4);
        const fXform = new Float32Array(mod.wasmMemory.buffer, xform4Ptr + slot * 16, 4);
        return {
            x0: fBox[0], y0: fBox[1], x1: fBox[2], y1: fBox[3],
            cx: (fBox[0] + fBox[2]) * 0.5,
            cy: (fBox[1] + fBox[3]) * 0.5,
            w: fBox[2] - fBox[0],
            h: fBox[3] - fBox[1],
            rotDeg: fXform[0],
            opacity: fXform[1]
        };
    }

    function readBatchHash(ms) {
        mod._wasm_render_batch_evaluate(ms, ms + 1.0, 10.0, 1);
        const hPtr = mod._wasm_render_get_batch_buffer_ptr() >>> 0;
        return new BigUint64Array(mod.wasmMemory.buffer, hPtr, 1)[0];
    }

    // ========================================================================
    // 1. FULL USER-REQUESTED SCHEMA + ALL 6 CURVE FAMILIES + SCOPED "curves"
    // ========================================================================
    {
        const project = {
            config: { durationMs: 5000 },
            curves: {
                softSpring: 'spring(140, 14, 1)',
                bassPulse:  'fn(u + 0.18 * sin(u * 6.283185) * (1.0 - u) * bass)'
            },
            timeline: [
                {
                    type: 'background',
                    id: 'hero-box',
                    start: 0,
                    end: 4000,
                    left: '960px',
                    top: '540px',
                    width: '200px',
                    height: '200px',
                    color: '#43ad6a',
                    tracks: {
                        x: [
                            { at: '0%',   value: '-400px', curve: 'cubic-bezier(0.16, 1, 0.3, 1)' },
                            { at: '35%',  value: '0px',    curve: 'hold' },
                            { at: '75%',  value: '0px',    curve: 'in-back(1.7)' },
                            { at: '100%', value: '600px' }
                        ],
                        scale: [
                            { at: '0ms',    value: 0.6, curve: 'softSpring' },
                            { at: '900ms',  value: 1.0, curve: 'bassPulse' },
                            { at: '4000ms', value: 1.0 }
                        ],
                        opacity: [
                            { at: '0%',   value: 0.0, curve: 'out-cubic' },
                            { at: '15%',  value: 1.0, curve: 'hold' },
                            { at: '88%',  value: 1.0, curve: 'fn(1.0 - u * u)' },
                            { at: '100%', value: 0.0 }
                        ],
                        rotate: [
                            { at: '0%',   value: '0deg',   outSlope: 2.5, inSlope: 0.0 },
                            { at: '50%',  value: '180deg', curve: 'steps(6, end)' },
                            { at: '100%', value: '360deg' }
                        ]
                    }
                }
            ]
        };

        assert.equal(loadJson(project), 0, 'Canonical curves+tracks schema must compile with status 0');
        mod._wasm_clock_set_duration(5000.0);

        function seek(ms) {
            mod._wasm_clock_seek(ms);
            return readSlotState(0);
        }

        // Reset music script so bass = 0 first
        mod._wasm_music_script_reset();

        const s0 = seek(1.0);
        assert.ok(Math.abs(s0.opacity - 0.0) < 0.02, `t=1ms opacity expected ~0, got ${s0.opacity}`);
        // Note: opacity ~ 0 at t=1ms -> evalVisible may be 0, check non-zero frame s50 too!
        const s50 = seek(50.0);
        assert.ok(s50.opacity > 0.0, `t=50ms opacity expected >0, got ${s50.opacity}`);

        // Hold plateau check on x [35%=1400ms .. 75%=3000ms]
        const s1600 = seek(1600.0);
        const s2800 = seek(2800.0);
        assert.ok(Math.abs(s1600.cx - 960) < 1.0 && Math.abs(s2800.cx - 960) < 1.0,
            `Hold segment on x must keep cx==960: s1600=${s1600.cx}, s2800=${s2800.cx}`);
        assert.ok(Math.abs(s1600.opacity - 1.0) < 1e-4 && Math.abs(s2800.opacity - 1.0) < 1e-4,
            `Hold segment on opacity must stay 1.0: ${s1600.opacity}, ${s2800.opacity}`);

        // Hermite outSlope=2.5 on rotate at t=25% (1000ms -> u=0.5 between 0deg and 180deg)
        const s1000 = seek(1000.0);
        assert.ok(Math.abs(s1000.rotDeg - 180 * 0.8125) < 1.0,
            `Hermite outSlope=2.5,inSlope=0 at u=0.5 expected ~146.25deg, got ${s1000.rotDeg}`);

        // in-back(1.7) overshoot check on x between 3000ms (75%) and 4000ms (100%): early in segment dips negative (< 960)!
        const sBack = seek(3250.0);
        assert.ok(sBack.cx < 960.0, `in-back(1.7) overshoot must pull cx < 960 before advancing to 1560, got ${sBack.cx}`);

        // steps(6, end) on rotate at 50%..100% (2000ms..4000ms): 6 steps from 180 to 360 -> step 1 is u in [1/6, 2/6) -> 180 + 30 = 210deg
        const sStep1 = seek(2400.0);
        const sStep1b = seek(2600.0);
        assert.ok(Math.abs(sStep1.rotDeg - 210.0) < 1e-2 && Math.abs(sStep1b.rotDeg - 210.0) < 1e-2,
            `steps(6, end) plateau expected 210deg, got ${sStep1.rotDeg}, ${sStep1b.rotDeg}`);

        // fn(1.0 - u * u) on opacity between 88% (3520ms) and 100% (4000ms):
        // Note fn(1.0 - u * u) evaluates f(0.5) = 0.75 => opacity lerp(1.0 -> 0.0, 0.75) = 0.25
        const sFnOp = seek(3760.0);
        assert.ok(Math.abs(sFnOp.opacity - 0.25) < 0.02,
            `fn(1.0 - u * u) opacity at u=0.5 expected ~0.25, got ${sFnOp.opacity}`);

        // Live Audio bassPulse verification
        const bassProject = {
            config: { durationMs: 4000 },
            curves: {
                bassPulse: 'fn(u + 0.25 * sin(u * 6.283185) * (1.0 - u) * bass)'
            },
            timeline: [{
                type: 'background', id: 'bass-box', start: 0, end: 4000,
                left: '500px', top: '500px', width: '100px', height: '100px', color: '#ffffff',
                tracks: {
                    scale: [
                        { at: '0ms', value: 1.0, curve: 'bassPulse' },
                        { at: '4000ms', value: 2.0 }
                    ]
                }
            }]
        };
        assert.equal(loadJson(bassProject), 0);
        mod._wasm_clock_set_duration(4000.0);
        mod._wasm_music_script_reset();
        const wNoBass = seek(1000.0).w; // u = 0.25, expected 100 * 1.25 = 125

        // Inject bass = 1.0 into MusicScript (100 chunks * 50ms = 5000ms)
        const levelsPtr = mod._wasm_music_script_get_levels_ptr() >>> 0;
        const lvlF32 = new Float32Array(mod.wasmMemory.buffer, levelsPtr, 100);
        lvlF32.fill(1.0);
        mod._wasm_music_script_bake_inplace(100, 0.05, 5000.0);
        const wWithBass = seek(1000.0).w; // u + 0.25 * 1 * 0.75 * 1 = 0.4375 -> scale = 1.4375 -> w = 143.75
        assert.ok(Math.abs(wNoBass - 125.0) < 0.5, `bass=0 width expected 125, got ${wNoBass}`);
        assert.ok(Math.abs(wWithBass - 143.75) < 1.0, `bass=1 bassPulse width expected ~143.75, got ${wWithBass}`);
        const h1 = readBatchHash(1000);
        const h2 = readBatchHash(1050);
        assert.notEqual(h1, h2, 'Dynamic curve Zobrist hash must differentiate distinct active frames');
        mod._wasm_music_script_reset();
    }

    // ========================================================================
    // 2. AUDIO VOLUME CURVE + FX PARAMETER TRACKS + DIV + SPAN TRACKS + OFFSET SHADER PARAM
    // ========================================================================
    {
        const multiProject = {
            config: { durationMs: 4000 },
            curves: { snapOut: 'out-cubic' },
            timeline: [
                {
                    type: 'div',
                    start: 0, end: 4000, left: '50%', top: '50%', width: '600px', height: '600px',
                    tracks: {
                        rotate: [
                            { at: '0%', value: '0deg', curve: 'snapOut' },
                            { at: '100%', value: '90deg' }
                        ]
                    },
                    inlines: [
                        {
                            type: 'image', src: 'Asset/image/HotelRoom.png',
                            width: '100px', height: '100px',
                            effects: [
                                { effect: 'heat_wave', offset: [0, 0], tracks: { intensity: [{ at: '0%', value: 0.0, curve: 'snapOut' }, { at: '100%', value: 1.0 }] } }
                            ]
                        }
                    ]
                },
                {
                    type: 'text', start: 0, end: 3000, left: '50%', top: '50%',
                    content: 'Hello World',
                    spanTracks: {
                        opacity: [{ at: '0ms', value: 0.0, curve: 'out-quad' }, { at: '300ms', value: 1.0 }]
                    }
                },
                {
                    type: 'audio', src: 'Audio/test.mp3', start: 0, end: 4000, volume: 1.0,
                    tracks: {
                        volume: [
                            { at: '0ms', value: 1.0, curve: 'out-cubic' },
                            { at: '2000ms', value: 0.2 }
                        ]
                    }
                }
            ]
        };
        assert.equal(loadJson(multiProject), 0, 'Multi-subsystem project (div + shader offset + fx tracks + spanTracks + audio tracks) must compile with status 0');
        mod._wasm_audio_sync_track(2, 1000.0, 0.0, 10000.0, 0, 1, 0);
        const syncPtr = mod._wasm_audio_get_sync_result_ptr() >>> 0;
        const targetVol = new Float32Array(mod.wasmMemory.buffer, syncPtr, 4)[2];
        // out-cubic at u=0.5: w = 1 - 0.125 = 0.875 => 1.0 + (0.2 - 1.0) * 0.875 = 0.30! (linear would be 0.60!)
        assert.ok(Math.abs(targetVol - 0.30) < 0.02, `Audio out-cubic volume at t=1000ms expected ~0.30, got ${targetVol}`);
    }

    // ========================================================================
    // 3. STRICT CONTRACT REJECTION (PROJECT_COMPILE_INVALID_SYNTAX = 10)
    // ========================================================================
    const invalidCases = [
        ['legacy keyframes on item', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, keyframes: [{ offset: 0, opacity: 1 }] }] }],
        ['legacy easing on item', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, easing: 'ease-out' }] }],
        ['legacy spanKeyframes on item', { config: { durationMs: 1000 }, timeline: [{ type: 'text', start: 0, end: 1000, content: 'Hi', spanKeyframes: [{ offset: 0, opacity: 0 }] }] }],
        ['legacy keyFrames on span', { config: { durationMs: 1000 }, timeline: [{ type: 'text', start: 0, end: 1000, spans: [{ content: 'Hi', start: 0, keyFrames: [] }] }] }],
        ['legacy v alias on track point', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, tracks: { opacity: [{ at: '0%', v: 1 }] } }] }],
        ['legacy offset key on track point', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, tracks: { opacity: [{ offset: '0%', value: 1 }] } }] }],
        ['legacy easing key on track point', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, tracks: { opacity: [{ at: '0%', value: 1, easing: 'linear' }] } }] }],
        ['unknown curve name', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, tracks: { opacity: [{ at: '0%', value: 0, curve: 'doesNotExist' }, { at: '100%', value: 1 }] } }] }],
        ['invalid curves spec at root', { config: { durationMs: 1000 }, curves: { bad: 'notACurve()' }, timeline: [{ type: 'background', start: 0, end: 1000 }] }],
        ['empty track array', { config: { durationMs: 1000 }, timeline: [{ type: 'background', start: 0, end: 1000, tracks: { opacity: [] } }] }]
    ];
    for (const [label, payload] of invalidCases) {
        const st = loadJson(payload);
        assert.equal(st, 10, `Strict syntax validator must reject [${label}] with status 10 (INVALID_SYNTAX), got ${st}`);
    }

    // ========================================================================
    // 4. ALL 7 MIGRATED REAL PROJECT TIMELINES COMPILE CLEANLY (STATUS = 0)
    // ========================================================================
    const realProjects = [
        'Chúng Ta Không Thuộc Về Nhau',
        'Cupid',
        'Hotel Room',
        'OMG',
        'Obsessed',
        'Replay',
        'Solo'
    ];
    for (const dir of realProjects) {
        const timelinePath = path.join(ROOT, 'src', dir, 'timeline.json');
        const items = JSON.parse(fs.readFileSync(timelinePath, 'utf8'));
        const wrapped = { config: { aspectRatio: '9:16' }, timeline: items };
        const st = loadJson(wrapped, 1080.0, 1920.0);
        assert.equal(st, 0, `Migrated project src/${dir}/timeline.json must compile cleanly (got status=${st})`);
    }

    console.log('PASS: Curves & Tracks Contract (6 Curve Families + Bass + Audio + FX + Div + Span + Strict Reject + All 7 Real Timelines)');
}

main().catch((err) => {
    console.error('FAIL:', err);
    process.exit(1);
});
