'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const ARCH_SUFFIX = (process.env.STOCKCUT_ARCH === 'mobile') ? '_mobile' : '';
const runtimeFactory = require(path.join(ROOT, 'js', ARCH_SUFFIX ? `stockcut${ARCH_SUFFIX}.js` : 'stockcut_runtime.js'));
const wasmBytes = fs.readFileSync(path.join(ROOT, 'js', `stockcut${ARCH_SUFFIX}.wasm`));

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

    function loadSource(srcOrBytes, stageW = 1920.0, stageH = 1080.0) {
        const bytes = (srcOrBytes instanceof Uint8Array) ? srcOrBytes : enc.encode(String(srcOrBytes));
        const ptr = mod._wasm_manager_get_project_source_ptr() >>> 0;
        const cap = mod._wasm_manager_get_project_source_capacity() >>> 0;
        assert.ok(bytes.length + 1 <= cap);
        mod.HEAPU8.set(bytes, ptr);
        mod.HEAPU8[ptr + bytes.length] = 0;
        mod._wasm_manager_load_project(bytes.length, stageW, stageH);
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
    // 1. ALL 6 CURVE FAMILIES + SCOPED <curve> IN WEB-NATIVE HTML/CSS/JS
    // ========================================================================
    {
        const html = `
<config duration="5000"></config>
<curve name="softSpring" value="spring(140, 14, 1)" />
<curve name="bassPulse" value="fn(u + 0.18 * sin(u * 6.283185) * (1.0 - u) * bass)" />
<style>
  @keyframes hero-x {
    0%   { x: -400px; animation-timing-function: cubic-bezier(0.16, 1, 0.3, 1); }
    35%  { x: 0px;    animation-timing-function: hold; }
    75%  { x: 0px;    animation-timing-function: in-back(1.7); }
    100% { x: 600px; }
  }
</style>
<timeline>
  <background id="hero-box" start="0" end="4000"
              style="left:960px; top:540px; width:200px; height:200px; color:#43ad6a; animation:hero-x">
    <script>
      this.animate([
        { at: '0ms',    scale: 0.6, curve: 'softSpring' },
        { at: '900ms',  scale: 1.0, curve: 'bassPulse' },
        { at: '4000ms', scale: 1.0 }
      ]);
      this.animate([
        { at: '0%',   opacity: 0.0, curve: 'out-cubic' },
        { at: '15%',  opacity: 1.0, curve: 'hold' },
        { at: '88%',  opacity: 1.0, curve: 'fn(1.0 - u * u)' },
        { at: '100%', opacity: 0.0 }
      ]);
      this.animate([
        { at: '0%',   rotate: '0deg',   curve: 'hermite(2.5, 0.0)' },
        { at: '50%',  rotate: '180deg', curve: 'steps(6, end)' },
        { at: '100%', rotate: '360deg' }
      ]);
    </script>
  </background>
</timeline>`;
        assert.equal(loadSource(html), 0, 'Web-Native curves+tracks schema must compile with status 0');
        mod._wasm_clock_set_duration(5000.0);

        function seek(ms) {
            mod._wasm_clock_seek(ms);
            return readSlotState(0);
        }

        mod._wasm_music_script_reset();
        const s0 = seek(1.0);
        assert.ok(Math.abs(s0.opacity - 0.0) < 0.02, `t=1ms opacity expected ~0, got ${s0.opacity}`);
        const s50 = seek(50.0);
        assert.ok(s50.opacity > 0.0, `t=50ms opacity expected >0, got ${s50.opacity}`);

        const s1600 = seek(1600.0);
        const s2800 = seek(2800.0);
        assert.ok(Math.abs(s1600.cx - 960) < 1.0 && Math.abs(s2800.cx - 960) < 1.0,
            `Hold segment on x must keep cx==960: s1600=${s1600.cx}, s2800=${s2800.cx}`);
        assert.ok(Math.abs(s1600.opacity - 1.0) < 1e-4 && Math.abs(s2800.opacity - 1.0) < 1e-4,
            `Hold segment on opacity must stay 1.0: ${s1600.opacity}, ${s2800.opacity}`);

        const s1000 = seek(1000.0);
        assert.ok(Math.abs(s1000.rotDeg - 180 * 0.8125) < 1.0,
            `Hermite(2.5,0) at u=0.5 expected ~146.25deg, got ${s1000.rotDeg}`);

        const sBack = seek(3250.0);
        assert.ok(sBack.cx < 960.0, `in-back(1.7) overshoot must pull cx < 960, got ${sBack.cx}`);

        const sStep1 = seek(2400.0);
        const sStep1b = seek(2600.0);
        assert.ok(Math.abs(sStep1.rotDeg - 210.0) < 1e-2 && Math.abs(sStep1b.rotDeg - 210.0) < 1e-2,
            `steps(6, end) plateau expected 210deg, got ${sStep1.rotDeg}, ${sStep1b.rotDeg}`);

        const sFnOp = seek(3760.0);
        assert.ok(Math.abs(sFnOp.opacity - 0.25) < 0.02,
            `fn(1.0 - u * u) opacity at u=0.5 expected ~0.25, got ${sFnOp.opacity}`);

        // Live Audio bassPulse verification
        const bassHtml = `
<config duration="4000"></config>
<curve name="bassPulse" value="fn(u + 0.25 * sin(u * 6.283185) * (1.0 - u) * bass)" />
<style>@keyframes bass-scale { 0ms { scale: 1.0; animation-timing-function: bassPulse; } 4000ms { scale: 2.0; } }</style>
<timeline>
  <background id="bass-box" start="0" end="4000" style="left:500px; top:500px; width:100px; height:100px; color:#ffffff; animation:bass-scale"></background>
</timeline>`;
        assert.equal(loadSource(bassHtml), 0);
        mod._wasm_clock_set_duration(4000.0);
        mod._wasm_music_script_reset();
        const wNoBass = seek(1000.0).w;

        const levelsPtr = mod._wasm_music_script_get_levels_ptr() >>> 0;
        const lvlF32 = new Float32Array(mod.wasmMemory.buffer, levelsPtr, 100);
        lvlF32.fill(1.0);
        mod._wasm_music_script_bake_inplace(100, 0.05, 5000.0);
        const wWithBass = seek(1000.0).w;
        assert.ok(Math.abs(wNoBass - 125.0) < 0.5, `bass=0 width expected 125, got ${wNoBass}`);
        assert.ok(Math.abs(wWithBass - 143.75) < 1.0, `bass=1 bassPulse width expected ~143.75, got ${wWithBass}`);
        const h1 = readBatchHash(1000);
        const h2 = readBatchHash(1050);
        assert.notEqual(h1, h2, 'Dynamic curve Zobrist hash must differentiate distinct active frames');
        mod._wasm_music_script_reset();
    }

    // ========================================================================
    // 2. AUDIO VOLUME CURVE + FX TRACKS + DIV + SPAN + REAL HOTEL ROOM .STK
    // ========================================================================
    {
        const multiHtml = `
<config duration="4000"></config>
<curve name="snapOut" value="out-cubic" />
<style>
  @keyframes div-rot  { 0% { rotate: 0deg; animation-timing-function: snapOut; } 100% { rotate: 90deg; } }
  @keyframes fx-int   { 0% { intensity: 0.0; animation-timing-function: snapOut; } 100% { intensity: 1.0; } }
  @keyframes aud-vol  { 0ms { volume: 1.0; animation-timing-function: out-cubic; } 2000ms { volume: 0.2; } }
</style>
<timeline>
  <div start="0" end="4000" style="left:50%; top:50%; width:600px; height:600px; animation:div-rot">
    <img src="Asset/image/HotelRoom.png" style="width:100px; height:100px">
      <effect use="heat_wave" offset="[0, 0]" animation="fx-int"></effect>
    </img>
  </div>
  <text start="0" end="3000" style="left:50%; top:50%"><span start="0" end="100%">Hello World</span></text>
  <audio src="Audio/test.mp3" start="0" end="4000" volume="1.0" animation="aud-vol"></audio>
</timeline>`;
        assert.equal(loadSource(multiHtml), 0, 'Multi-subsystem Web-Native project must compile with status 0');
        mod._wasm_audio_sync_track(2, 1000.0, 0.0, 10000.0, 0, 1, 0);
        const syncPtr = mod._wasm_audio_get_sync_result_ptr() >>> 0;
        const targetVol = new Float32Array(mod.wasmMemory.buffer, syncPtr, 4)[2];
        assert.ok(Math.abs(targetVol - 0.30) < 0.02, `Audio out-cubic volume at t=1000ms expected ~0.30, got ${targetVol}`);
    }

    // ========================================================================
    // 3. STRICT CONTRACT REJECTION (ZERO LEGACY JSON & STRICT SYNTAX)
    // ========================================================================
    assert.notEqual(loadSource('{"config":{"durationMs":1000},"timeline":[]}'), 0, 'Raw JSON object MUST be rejected!');
    assert.notEqual(loadSource('[{"type":"background","start":0,"end":1000}]'), 0, 'Raw JSON array MUST be rejected!');
    assert.equal(
        loadSource('<config duration="1000"></config><curve name="bad" value="notACurve()" /><timeline><background start="0" end="1000"></background></timeline>'),
        10,
        'Invalid curve spec must fail with PROJECT_COMPILE_INVALID_SYNTAX (10)'
    );
    assert.equal(
        loadSource('<config duration="1000"></config><timeline><text start="0" end="1000"><span start="0">MISSING END</span></text></timeline>'),
        10,
        'Hand-written <span> without end must fail with PROJECT_COMPILE_INVALID_SYNTAX (10)'
    );

    // ========================================================================
    // 4. REAL WEB-NATIVE HOTEL ROOM .STK ARCHIVE COMPILES CLEANLY (STATUS = 0)
    // ========================================================================
    const stkPath = path.join(ROOT, 'src', 'Hotel Room', 'Hotel Room.stk');
    const stkBytes = fs.readFileSync(stkPath);
    assert.equal(loadSource(stkBytes, 1920.0, 1080.0), 0, 'src/Hotel Room/Hotel Room.stk must compile cleanly');

    console.log('PASS: Curves & Tracks Contract (Web-Native HTML/CSS/JS + 6 Curve Families + Bass + Audio + Strict Reject + Hotel Room .stk)');
}

main().catch((err) => {
    console.error('FAIL:', err);
    process.exit(1);
});
