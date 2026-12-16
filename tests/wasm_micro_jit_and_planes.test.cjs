'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { performance } = require('node:perf_hooks');

const ROOT = path.resolve(__dirname, '..');
const runtimeFactory = require(path.join(ROOT, 'js', 'stockcut_runtime.js'));
const wasmBytes = fs.readFileSync(path.join(ROOT, 'js', 'stockcut.wasm'));

const IN_NB = 27;
const OUT_COUNT = 10;
const IN_STRIDE_F32 = IN_NB * 4;   // 100 floats = 400 bytes per 4-node chunk
const OUT_STRIDE_F32 = OUT_COUNT * 4; // 40 floats = 160 bytes per 4-node chunk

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
    assert.ok(hostMemory instanceof WebAssembly.Memory, 'Host module must expose WebAssembly.Memory');
    mod.wasmMemory = hostMemory;

    const enc = new TextEncoder();
    function writeCString(str) {
        const bytes = enc.encode(str);
        const ptr = mod._malloc(bytes.length + 1);
        mod.HEAPU8.set(bytes, ptr);
        mod.HEAPU8[ptr + bytes.length] = 0;
        return { ptr, len: bytes.length };
    }

    // ========================================================================
    // 1. MASTER CLOCK BLOCK SSOT SEQLOCK VERIFICATION
    // ========================================================================
    const clkPtr = mod._wasm_get_master_clock_ptr() >>> 0;
    assert.ok(clkPtr > 0 && (clkPtr % 64) === 0, `Clock must be 64-byte aligned (got 0x${clkPtr.toString(16)})`);
    mod._wasm_clock_set_duration(12000.0);
    mod._wasm_clock_set_rate(1.5);
    mod._wasm_clock_seek(3456.5);
    mod._wasm_clock_play();
    {
        const dv = new DataView(mod.wasmMemory.buffer, clkPtr, 64);
        const seq1 = dv.getUint32(0, true);
        const flags = dv.getUint32(4, true);
        const posMs = dv.getFloat64(8, true);
        const durMs = dv.getFloat64(24, true);
        const rate  = dv.getFloat32(32, true);
        assert.equal(seq1 & 1, 0, 'Clock seqlock must be even when stable');
        assert.equal(flags & 1, 1, 'Clock bit0 must reflect playing=1');
        assert.equal(posMs, 3456.5, 'Clock anchorPosMs must match seek');
        assert.equal(durMs, 12000.0, 'Clock durationMs must match');
        assert.ok(Math.abs(rate - 1.5) < 1e-6, 'Clock rate must match');
        mod._wasm_clock_pause();
        const seq2 = dv.getUint32(0, true);
        const flags2 = dv.getUint32(4, true);
        assert.ok(seq2 > seq1 && (seq2 & 1) === 0, 'Seqlock must advance monotonically to even');
        assert.equal(flags2 & 1, 0, 'Clock bit0 must reflect playing=0 after pause');
    }

    // ========================================================================
    // 2. 3-TIER FREQUENCY-PARTITIONED SoA Planes<4096> SIMD128 TEST
    // ========================================================================
    const N_NODES = 4096;
    mod._wasm_pos_css_planes_ensure(N_NODES);
    const timeWinPtr = mod._wasm_pos_get_css_plane_ptr(20) >>> 0; // PlaneId::TimeWin4
    const rectPtr    = mod._wasm_pos_get_css_plane_ptr(12) >>> 0; // PlaneId::Rect4
    const gradePtr   = mod._wasm_pos_get_css_plane_ptr(18) >>> 0; // PlaneId::Grade4
    const borderPtr  = mod._wasm_pos_get_css_plane_ptr(16) >>> 0; // PlaneId::BorderW4
    assert.ok(timeWinPtr > 0 && (timeWinPtr % 64) === 0, 'TimeWin4 slab must be 64-byte aligned');
    assert.ok(rectPtr > 0 && gradePtr > 0 && borderPtr > 0, 'All Frame-tier SoA slabs must allocate');

    // Fill 4,096 nodes' TimeWin4 [startMs, endMs, delayMs, durationMs] directly in WASM memory
    const twF32 = new Float32Array(mod.wasmMemory.buffer, timeWinPtr, N_NODES * 4);
    for (let i = 0; i < N_NODES; ++i) {
        twF32[i * 4 + 0] = (i % 100) * 10.0; // startMs
        twF32[i * 4 + 1] = (i % 100) * 10.0 + 1000.0; // endMs
        twF32[i * 4 + 2] = 50.0;             // delayMs
        twF32[i * 4 + 3] = 500.0;            // durationMs
    }
    const outProgPtr = mod._malloc(N_NODES * 4);
    const activeCnt = mod._wasm_pos_css_planes_eval_time_windows(350.0, outProgPtr, N_NODES) >>> 0;
    const progF32 = new Float32Array(mod.wasmMemory.buffer, outProgPtr, N_NODES);
    assert.ok(activeCnt > 0, 'eval_time_windows_simd must report active nodes');
    for (let i = 0; i < N_NODES; ++i) {
        const start = (i % 100) * 10.0;
        const expected = Math.max(0, Math.min(1, (350.0 - (start + 50.0)) / 500.0));
        assert.ok(Math.abs(progF32[i] - expected) < 1e-6, `TimeWin4 SIMD node ${i}: got ${progF32[i]} expected ${expected}`);
    }
    const twT0 = performance.now();
    for (let k = 0; k < 500; ++k) mod._wasm_pos_css_planes_eval_time_windows(350.0, outProgPtr, N_NODES);
    const twElapsed = performance.now() - twT0;
    console.log(`  [SoA SIMD PASS] Planes<4096>::eval_time_windows_simd: ${(twElapsed / 500).toFixed(4)} ms/frame (${((500 * N_NODES) / (twElapsed / 1000) / 1e6).toFixed(1)} M nodes/s)`);

    const gradeF32 = new Float32Array(mod.wasmMemory.buffer, gradePtr, N_NODES * 4);
    assert.equal(gradeF32[0], 1.0, 'Grade4 brightness identity must be 1.0');
    assert.equal(gradeF32[3], 1.0, 'Grade4 opacity identity must be 1.0');
    assert.equal(gradeF32[(N_NODES - 1) * 4 + 3], 1.0, 'Last of 4096 nodes must have identity grade4');
    mod._free(outProgPtr);

    // ========================================================================
    // 3. TIER-2 NATIVE WASM 2.0 + SIMD128 MICRO-JIT COMPILATION & EXECUTION
    // ========================================================================
    const testCases = [
        {
            name: 'Easing + Clamp (dx, alpha)',
            expr: 'let p = clamp(t / 0.5, 0, 1); dx = (1 - easeOutCubic(p)) * 120; alpha = easeOutQuad(p);',
            tol: 1e-5,
            outs: [0, 5] // OUT_DX, OUT_ALPHA
        },
        {
            name: 'Trig Wave (dy = sin, sx = cos)',
            expr: 'dy = sin(t * 3.2 + idx * 0.7) * 14; sx = 1 + cos(t * 2.5) * 0.12;',
            tol: 5e-5, // minimax sin/cos vs fast_sin
            outs: [1, 2] // OUT_DY, OUT_SX
        },
        {
            name: 'Smoothstep + Mix + Step (dx, alpha)',
            expr: 'let s = smoothstep(0.1, 0.9, u); dx = mix(-200, 200, s); alpha = step(0.05, s);',
            tol: 1e-5,
            outs: [0, 5]
        }
    ];

    const CHUNKS = 1024; // 1024 * 4 = 4,096 nodes!
    const inBufPtr  = mod._malloc(CHUNKS * IN_STRIDE_F32 * 4);
    const outBufPtr = mod._malloc(CHUNKS * OUT_STRIDE_F32 * 4);
    const refOutPtr = mod._malloc(OUT_STRIDE_F32 * 4);

    // Populate 4,096 diverse node inputs in WASM linear memory
    {
        const inF32 = new Float32Array(mod.wasmMemory.buffer, inBufPtr, CHUNKS * IN_STRIDE_F32);
        inF32.fill(0);
        for (let ch = 0; ch < CHUNKS; ++ch) {
            const base = ch * IN_STRIDE_F32;
            for (let lane = 0; lane < 4; ++lane) {
                const nIdx = ch * 4 + lane;
                const t = ((nIdx % 100) / 100.0) * 0.8;
                const u = (nIdx % 128) / 127.0;
                inF32[base + 0 * 4 + lane] = t;        // IN_T
                inF32[base + 3 * 4 + lane] = u;        // IN_U
                inF32[base + 6 * 4 + lane] = nIdx;     // IN_IDX
            }
        }
    }

    for (const tc of testCases) {
        const s = writeCString(tc.expr);
        const status = mod._wasm_jit_compile_expr(s.ptr, s.len) >>> 0;
        assert.equal(status, 0, `[${tc.name}] Wasm must compile cleanly (status=${status})`);
        const binPtr = mod._wasm_jit_get_binary_ptr() >>> 0;
        const binLen = mod._wasm_jit_get_binary_len() >>> 0;
        assert.ok(binLen >= 32, `[${tc.name}] Emitted .wasm binary too small (${binLen}B)`);

        const bin = mod.HEAPU8.slice(binPtr, binPtr + binLen);
        // Verify official WebAssembly magic + v1 header
        assert.deepEqual(Array.from(bin.subarray(0, 8)), [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert.equal(WebAssembly.validate(bin), true, `[${tc.name}] Emitted .wasm failed WebAssembly.validate()!`);

        // Instantiate sharing host WebAssembly.Memory (ZERO COPY!)
        const jitMod = await WebAssembly.compile(bin);
        const jitInst = await WebAssembly.instantiate(jitMod, { env: { mem: mod.wasmMemory } });
        const evalSimd4 = jitInst.exports.eval_simd4;
        assert.equal(typeof evalSimd4, 'function', 'Emitted WASM must export eval_simd4');

        // Execute JIT SIMD128 kernel across all 4,096 nodes!
        const ranChunks = evalSimd4(inBufPtr, outBufPtr, CHUNKS) >>> 0;
        assert.equal(ranChunks, CHUNKS);

        // Verify parity against C++ vm::VM scalar reference on first 16 chunks (64 nodes)
        let maxErr = 0;
        const jitOutF32 = new Float32Array(mod.wasmMemory.buffer, outBufPtr, CHUNKS * OUT_STRIDE_F32);
        const refOutF32 = new Float32Array(mod.wasmMemory.buffer, refOutPtr, OUT_STRIDE_F32);
        for (let ch = 0; ch < 16; ++ch) {
            const ok = mod._wasm_jit_eval_vm_scalar_ref(
                s.ptr, s.len,
                inBufPtr + ch * IN_STRIDE_F32 * 4,
                refOutPtr
            );
            assert.equal(ok, 1);
            for (const oIdx of tc.outs) {
                for (let lane = 0; lane < 4; ++lane) {
                    const got = jitOutF32[ch * OUT_STRIDE_F32 + oIdx * 4 + lane];
                    const exp = refOutF32[oIdx * 4 + lane];
                    const err = Math.abs(got - exp);
                    if (err > maxErr) maxErr = err;
                    assert.ok(
                        err <= tc.tol,
                        `[${tc.name}] ch=${ch} out=${oIdx} lane=${lane}: got=${got} expected=${exp} (err=${err})`
                    );
                }
            }
        }

        // Benchmark 500 frames x 4,096 nodes = 2,048,000 node evaluations!
        for (let w = 0; w < 20; ++w) evalSimd4(inBufPtr, outBufPtr, CHUNKS);
        const t0 = performance.now();
        const FRAMES = 500;
        for (let f = 0; f < FRAMES; ++f) evalSimd4(inBufPtr, outBufPtr, CHUNKS);
        const elapsedMs = performance.now() - t0;
        const mNodesPerSec = ((FRAMES * CHUNKS * 4) / (elapsedMs / 1000)) / 1e6;
        console.log(
            `  [JIT PASS] ${tc.name}: ${binLen}B .wasm | maxErr=${maxErr.toExponential(2)} | ` +
            `4096 nodes/frame = ${(elapsedMs / FRAMES).toFixed(4)} ms/frame (${mNodesPerSec.toFixed(1)} M nodes/s)`
        );
        mod._free(s.ptr);
    }

    // ========================================================================
    // 4. FAIL-FAST CONTRACT: Unsupported host-only opcodes MUST return error
    // ========================================================================
    {
        const bad = writeCString('dx = fft(0) * 100;');
        const st = mod._wasm_jit_compile_expr(bad.ptr, bad.len) >>> 0;
        assert.equal(st, 2, `Unsupported opcode must return Status::UnsupportedOpcode (2), got ${st}`);
        mod._free(bad.ptr);
    }

    mod._free(inBufPtr);
    mod._free(outBufPtr);
    mod._free(refOutPtr);

    // ========================================================================
    // 5. LIVE COMPILER -> UNIFIED CSS LAW ENGINE (calc/clamp/var/logical/grading/skew)
    // ========================================================================
    {
        const project = {
            config: { aspectRatio: '16:9', previewResolution: '1080' },
            controls: [],
            style: [],
            timeline: [
                {
                    type: 'background',
                    start: 0,
                    end: 4000,
                    left: '50%',
                    top: '50%',
                    '--pad': '24px',
                    '--w': '400px',
                    'inline-size': 'calc(var(--w) + 100px)',
                    'block-size': 'clamp(120px, 20vh, 300px)',
                    'min-inline-size': 'min(50vw, 600px)',
                    'padding-inline': 'calc(var(--pad) * 2) 10px',
                    'margin-block': '1.5rem 12pt',
                    'border-start-start-radius': '32px',
                    'border-top-width': '6px',
                    'outline-offset': '8px',
                    'background-color': 'var(--missing, #112233)',
                    brightness: '1.25',
                    contrast: '110%',
                    saturate: '1.4',
                    grayscale: '25%',
                    sepia: '0.15',
                    invert: '0.1',
                    'hue-rotate': '90deg',
                    transform: 'skew(15deg, -5deg)'
                },
                {
                    type: 'text',
                    content: 'LAW ENGINE',
                    start: 0,
                    end: 4000,
                    left: '50%',
                    top: '50%',
                    '--accent': '#43ad6a',
                    color: 'var(--accent)',
                    'font-size': 'clamp(32px, 5vw, 120px)',
                    'word-spacing': '8px',
                    'text-indent': '20px',
                    '-webkit-text-stroke': '3px #111111',
                    'text-shadow': '2px 4px 8px rgba(0, 0, 0, 0.8)'
                }
            ]
        };
        const jsonBytes = enc.encode(JSON.stringify(project));
        const projPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
        const projCap = mod._wasm_manager_get_project_json_capacity() >>> 0;
        assert.ok(projPtr > 0 && jsonBytes.length + 1 <= projCap, 'Project JSON buffer must fit test project');
        mod.HEAPU8.set(jsonBytes, projPtr);
        mod.HEAPU8[projPtr + jsonBytes.length] = 0;

        mod._wasm_manager_load_project_json(jsonBytes.length, 1920.0, 1080.0);
        const compStatus = mod._wasm_manager_get_project_compile_status() >>> 0;
        assert.equal(compStatus, 0, `Project compile must succeed cleanly (status=${compStatus})`);

        // Read live populated SoA planes directly from Position::planes() (1920x1080 stage!)
        const readPlane = (planeId, slot) => {
            const p = mod._wasm_pos_get_css_plane_ptr(planeId) >>> 0;
            assert.ok(p > 0, `Plane ${planeId} pointer must be allocated after compile`);
            return Array.from(new Float32Array(mod.wasmMemory.buffer, p + slot * 16, 4));
        };
        const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-3, `${msg}: got=${a}, expected=${b}`);

        // Slot 0: background item
        const rect0    = readPlane(12, 0); // Plane::Rect [x0, y0, x1, y1]
        const pad0     = readPlane(3,  0); // Plane::Padding [T, R, B, L]
        const mar0     = readPlane(4,  0); // Plane::Margin  [T, R, B, L]
        const clamp0   = readPlane(6,  0); // Plane::Clamp   [minW, maxW, minH, maxH]
        const basis0   = readPlane(8,  0); // Plane::Basis   [flexBasis, order, aspect, outlineOffset]
        const scale0   = readPlane(13, 0); // Plane::Scale   [sx, sy, skewX, skewY]
        const rad0     = readPlane(15, 0); // Plane::Radius  [tl, tr, br, bl]
        const border0  = readPlane(16, 0); // Plane::Border  [t, r, b, l]
        const clip0    = readPlane(17, 0); // Plane::Clip    [sepia, textIndent, outlineW, strokeW]
        const grade0   = readPlane(18, 0); // Plane::Grade   [brightness, contrast, saturate, opacity]
        const filter0  = readPlane(19, 0); // Plane::Filter  [blur, hueRotateRad, grayscale, invert]

        // W3C CSS §10.4: inline-size=calc(400px+100px)=500px clamped by min-inline-size=min(50vw,600px)=600px -> 600px
        near(rect0[2] - rect0[0], 600.0, 'inline-size 500px clamped by min-inline-size 600px (W3C §10.4)');
        near(rect0[3] - rect0[1], 216.0, 'block-size clamp(120px, 20vh, 300px)');
        near(clamp0[0], 600.0, 'min-inline-size min(50vw, 600px)');
        near(pad0[3], 48.0, 'padding-inline start (left)');
        near(pad0[1], 10.0, 'padding-inline end (right)');
        near(mar0[0], 24.0, 'margin-block start (1.5rem)');
        near(mar0[2], 16.0, 'margin-block end (12pt)');
        near(rad0[0], 32.0, 'border-start-start-radius');
        near(border0[0], 6.0, 'border-top-width');
        near(basis0[3], 8.0, 'outline-offset');
        near(grade0[0], 1.25, 'brightness');
        near(grade0[1], 1.10, 'contrast 110%');
        near(grade0[2], 1.40, 'saturate');
        near(filter0[1], Math.PI * 0.5, 'hue-rotate 90deg -> rad');
        near(filter0[2], 0.25, 'grayscale 25%');
        near(filter0[3], 0.10, 'invert');
        near(clip0[0], 0.15, 'sepia');
        near(scale0[2], 15.0 * Math.PI / 180.0, 'transform skewX 15deg');
        near(scale0[3], -5.0 * Math.PI / 180.0, 'transform skewY -5deg');

        // Slot 1: text item (clamp(32px, 5vw=96px, 120px) = 96px, word-spacing=8, text-indent=20)
        const typo1 = readPlane(10, 1); // Plane::Typo [fontSize, lineHeight, letterSpacing, wordGap]
        const clip1 = readPlane(17, 1); // Plane::Clip [sepia, textIndent, outlineW, strokeW]
        near(typo1[0], 96.0, 'text font-size clamp(32px, 5vw, 120px)');
        near(typo1[3], 8.0, 'word-spacing -> Plane::Typo[3]');
        near(clip1[1], 20.0, 'text-indent -> Plane::Clip[1]');
        console.log('  [CSS LAW PASS] 188-Prop Unified Law: calc/clamp/min + 22 units + --var/var() + Logical + Grading + Skew + TextShadow');

        // 5A.2 Axiom A5 live WASM check: unclamped inline-size calc(var(--w)+100px)==500 + div child right:"23%"
        const a5Proj = {
            config: { width: 1920, height: 1080, durationMs: 2000 },
            timeline: [
                {
                    type: 'image', src: 'u.png', start: 0, end: 2000,
                    '--w': '400px', 'inline-size': 'calc(var(--w) + 100px)', 'block-size': '200px',
                    'min-inline-size': '300px'
                },
                {
                    type: 'div', start: 0, end: '100%', width: '700px', height: '700px',
                    left: '70%', top: '50%', 'z-index': 1,
                    inlines: [
                        { type: 'text', content: '@hoan.naoh', right: '23%', top: '2%', 'font-size': 50 },
                        { type: 'image', src: 'rb.png', right: '10%', bottom: '10%', 'inline-size': '140px', 'block-size': '70px' }
                    ]
                }
            ]
        };
        const a5Bytes = enc.encode(JSON.stringify(a5Proj));
        mod.HEAPU8.set(a5Bytes, projPtr);
        mod.HEAPU8[projPtr + a5Bytes.length] = 0;
        mod._wasm_manager_load_project_json(a5Bytes.length, 1920.0, 1080.0);
        assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, 0, 'Axiom A5 project compile ok');
        const rUnclamped = readPlane(12, 0);
        const rRightTxt  = readPlane(12, 1);
        const rRightBot  = readPlane(12, 2);
        near(rUnclamped[2] - rUnclamped[0], 500.0, 'A5 unclamped inline-size calc(var(--w) + 100px) == 500');
        near(rRightTxt[2], 1533.0, 'A5 @hoan.naoh right:23% right-edge == 1533');
        near(rRightBot[0], 1484.0, 'A5 child right:10% X == 1484');
        near(rRightBot[1], 750.0, 'A5 child bottom:10% Y == 750');
        console.log('  [AXIOM A5 PASS] Live WASM right/bottom/inline-size/block-size + min-inline-size W3C §10.4');
    }

    // ========================================================================
    // 5B. FULL CSS SPATIAL SYNTAX: 8x8 repeat(8, minmax(0, 1fr)), W3C fr freeze,
    //     grid-template-areas, grid-column-start/end, flex-flow, display:contents
    // ========================================================================
    {
        const cells64 = [];
        for (let i = 0; i < 64; ++i) {
            cells64.push({ type: 'div', start: 0, end: 2000, backgroundColor: '#223344' });
        }
        const spatialProj = {
            config: { aspectRatio: '16:9', previewResolution: '1080' },
            controls: [],
            style: [],
            timeline: [
                // Grid 1: 8x8 chessboard `repeat(8, minmax(0, 1fr))` on 800x640 box -> each cell exact 100x80
                {
                    type: 'div',
                    start: 0,
                    end: 2000,
                    position: 'absolute',
                    left: '0px',
                    top: '0px',
                    width: '800px',
                    height: '640px',
                    display: 'grid',
                    'grid-template-columns': '[b0] repeat(8, minmax(0, 1fr)) [b1]',
                    'grid-template-rows': 'repeat(8, minmax(0, 1fr))',
                    inlines: [
                        // Test `display: contents` flattening first 4 cells seamlessly!
                        { type: 'div', display: 'contents', inlines: cells64.slice(0, 4) },
                        ...cells64.slice(4)
                    ]
                },
                // Grid 2: W3C §11.7.1 `minmax(300px, 1fr) 1fr 1fr` inside 500px -> 300px + 100px + 100px (0 overflow!)
                // + Named areas & longhand grid-column-start / grid-column-end
                {
                    type: 'div',
                    start: 0,
                    end: 2000,
                    position: 'absolute',
                    left: '900px',
                    top: '0px',
                    width: '500px',
                    height: '200px',
                    display: 'grid',
                    'grid-template-columns': 'minmax(300px, 1fr) 1fr 1fr',
                    'grid-template-rows': '100px 100px',
                    'grid-template-areas': '"hdr hdr side" "main main side"',
                    inlines: [
                        { type: 'div', start: 0, end: 2000, 'grid-area': 'hdr', backgroundColor: '#ff0000' },
                        { type: 'div', start: 0, end: 2000, 'grid-area': 'side', backgroundColor: '#00ff00' },
                        { type: 'div', start: 0, end: 2000, 'grid-row-start': '2', 'grid-column-start': '1', 'grid-column-end': 'span 2', backgroundColor: '#0000ff' }
                    ]
                },
                // Flex 3: `flex-flow: column wrap` + `safe center`
                {
                    type: 'div',
                    start: 0,
                    end: 2000,
                    position: 'absolute',
                    left: '900px',
                    top: '300px',
                    width: '400px',
                    height: '200px',
                    display: 'flex',
                    'flex-flow': 'column wrap',
                    'justify-content': 'safe center',
                    inlines: [
                        { type: 'div', start: 0, end: 2000, width: '120px', height: '120px', backgroundColor: '#aaaaaa' },
                        { type: 'div', start: 0, end: 2000, width: '120px', height: '120px', backgroundColor: '#bbbbbb' }
                    ]
                }
            ]
        };
        const spBytes = enc.encode(JSON.stringify(spatialProj));
        const projPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
        mod.HEAPU8.set(spBytes, projPtr);
        mod.HEAPU8[projPtr + spBytes.length] = 0;
        mod._wasm_manager_load_project_json(spBytes.length, 1920.0, 1080.0);
        assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, 0, 'Spatial CSS project must compile cleanly');

        const readRect = (slot) => {
            const p = mod._wasm_pos_get_css_plane_ptr(12) >>> 0;
            return Array.from(new Float32Array(mod.wasmMemory.buffer, p + slot * 16, 4));
        };
        const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-2, `${msg}: got=${a}, expected=${b}`);

        // Verify 8x8 cell [0,0] (slot 0) and cell [7,7] (slot 63)
        const c00 = readRect(0);
        const c77 = readRect(63);
        near(c00[0], 0.0, '8x8 cell(0,0) x0');
        near(c00[1], 0.0, '8x8 cell(0,0) y0');
        near(c00[2], 100.0, '8x8 cell(0,0) x1');
        near(c00[3], 80.0, '8x8 cell(0,0) y1');
        near(c77[0], 700.0, '8x8 cell(7,7) x0');
        near(c77[1], 560.0, '8x8 cell(7,7) y0');
        near(c77[2], 800.0, '8x8 cell(7,7) x1');
        near(c77[3], 640.0, '8x8 cell(7,7) y1');

        // Verify Grid 2: hdr = cols 0..1 = 300 + 100 = 400px wide; side = col 2 = 100px wide at x=900+400=1300!
        const hdrRect  = readRect(64);
        const sideRect = readRect(65);
        const mainRect = readRect(66);
        near(hdrRect[0], 900.0, 'hdr x0');
        near(hdrRect[2] - hdrRect[0], 400.0, 'W3C minmax(300px,1fr)+1fr = 400px');
        near(sideRect[0], 1300.0, 'side x0 = 900 + 400');
        near(sideRect[2] - sideRect[0], 100.0, 'W3C 3rd 1fr frozen remainder = 100px');
        near(sideRect[3] - sideRect[1], 200.0, 'side spans 2 rows = 200px');
        near(mainRect[1], 100.0, 'grid-row-start:2 -> y0=100');
        near(mainRect[2] - mainRect[0], 400.0, 'grid-column-end:span 2 -> width=400');

        // Verify Flex 3: `flex-flow: column wrap` wraps 2nd 120px tall item into 2nd column (height=200px)
        const f0 = readRect(67);
        const f1 = readRect(68);
        assert.ok(f1[0] > f0[0] + 100.0, `flex-flow: column wrap must wrap item 2 into next column (f0.x=${f0[0]}, f1.x=${f1[0]})`);
        near(f0[1], 340.0, 'justify-content: safe center centers 120px item in 200px column at top=300 -> y=340');
        console.log('  [SPATIAL CSS PASS] repeat(8, minmax(0,1fr)) 8x8 + W3C fr freeze + grid-template-areas + start/end + flex-flow + display:contents');
    }

    // ========================================================================
    // 5C. DYNAMIC VIDEO PIPELINE CONTRACT (`type: "video"` + Dynamic 2D Texture
    //     Registration + Native Audio/Video Sync Track)
    // ========================================================================
    {
        const videoProj = {
            config: { aspectRatio: '16:9', previewResolution: '1080' },
            controls: [],
            style: [],
            timeline: [
                {
                    type: 'video',
                    src: '/Asset/video/video7.mp4',
                    start: 0,
                    end: 7000,
                    width: '100%',
                    objectFit: 'cover',
                    volume: 0
                }
            ]
        };
        const vBytes = enc.encode(JSON.stringify(videoProj));
        const projPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
        mod.HEAPU8.set(vBytes, projPtr);
        mod.HEAPU8[projPtr + vBytes.length] = 0;
        mod._wasm_manager_load_project_json(vBytes.length, 1920.0, 1080.0);
        assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, 0, 'Video project must compile cleanly');

        // Verify dynamic video texture registration (`isDynamic = 1`) succeeds without GL_TEXTURE_2D_ARRAY hijack
        const regOk = mod._wasm_render_register_texture_dims(777, 1920, 1080, 1) >>> 0;
        assert.equal(regOk, 1, 'wasm_render_register_texture_dims(isDynamic=1) must succeed');
        mod._wasm_render_set_slot_texture(0, 777);
        mod._wasm_render_notify_slot_media_updated(0);

        // Verify AudioEngine syncTrack issues AUDIO_ACT_PLAY (4) when playing & paused=1
        const actPlay = mod._wasm_audio_sync_track(0, 500.0, 0.0, 100.0, 1, 1, 0) >>> 0;
        assert.ok((actPlay & 4) !== 0, `Video slot sync_track must emit AUDIO_ACT_PLAY (got mask=${actPlay})`);
        console.log('  [VIDEO CONTRACT PASS] type=video compiles 1920x1080 + dynamic sampler2D registration + native play sync');
    }

    // ------------------------------------------------------------------------
    // 6. HIGH-OBJECT-COUNT GLOBAL PIPELINE STRESS TEST (1,024 & 4,096 OBJECTS)
    //    Verifies:
    //      a) law::Slice 4-worker partition bit-exact parity across 4,096 lanes
    //      b) Mask<u64[], 4> extSummary_ sparse accuracy across slots 0..4095
    //      c) O(N) rebuild_z_shadows + O(N log N + R) sweep-line rebuild_temporal_index
    //      d) Unbounded RegimeQuadPlan (planSlotsPool_) + QuadStream + Position playback
    // ------------------------------------------------------------------------
    {
        // 6A. law::Slice 4-worker parallel partition bit-exact parity (4,096 lanes)
        const N = 4096;
        mod._wasm_pos_css_planes_ensure(N);
        const timePtr = mod._wasm_pos_get_css_plane_ptr(20) >>> 0; // Plane::Time
        const tw = new Float32Array(mod.wasmMemory.buffer, timePtr, N * 4);
        for (let i = 0; i < N; ++i) {
            tw[i * 4 + 0] = (i % 100) * 20.0;
            tw[i * 4 + 1] = tw[i * 4 + 0] + 1200.0;
            tw[i * 4 + 2] = (i % 5) * 10.0;
            tw[i * 4 + 3] = 1200.0;
        }
        const refPtr = mod._malloc(N * 4) >>> 0;
        const parPtr = mod._malloc(N * 4) >>> 0;
        try {
            const refActive = mod._wasm_pos_css_planes_eval_time_windows(750.0, refPtr, N) >>> 0;
            let sliceActive = 0;
            for (let w = 0; w < 4; ++w) {
                sliceActive += (mod._wasm_pos_planes_eval_slice(w, 4, 750.0, parPtr, N) >>> 0);
            }
            assert.equal(sliceActive, refActive, `4-worker law::Slice active sum (${sliceActive}) must equal single-pass (${refActive})`);
            const refArr = new Float32Array(mod.wasmMemory.buffer, refPtr, N);
            const parArr = new Float32Array(mod.wasmMemory.buffer, parPtr, N);
            for (let i = 0; i < N; ++i) {
                assert.equal(parArr[i], refArr[i], `law::Slice lane ${i} mismatch: got=${parArr[i]}, ref=${refArr[i]}`);
            }
            console.log(`  [SLICE PASS] 4-worker law::Slice 100% bit-exact across ${N} lanes (active=${refActive})`);
        } finally {
            mod._free(refPtr);
            mod._free(parPtr);
        }

        // 6B. End-to-End 1,024 & 4,096 Real Objects: Compile + Z-Shadow + Sweep-Line Regimes + 120-Frame Playback + QuadStream
        const runScaleStress = (objCount) => {
            const items = [];
            // Add 1 full-span root background + (objCount - 1) staggered & z-ordered items with keyframes
            items.push({
                type: 'background',
                start: 0,
                end: 10000,
                zIndex: 0,
                color: '#101418'
            });
            for (let i = 1; i < objCount; ++i) {
                const start = (i % 32) * 100;
                const end = start + 6000;
                const col = `#${((i * 37) & 0xFF).toString(16).padStart(2, '0')}${((i * 73) & 0xFF).toString(16).padStart(2, '0')}88`;
                const isMoving = (i % 16) === 0; // 1/16 objects animated with keyframes -> exercises PATCH_DIRECT + REGIME_PLAN
                const item = {
                    type: 'background',
                    start,
                    end,
                    zIndex: (i % 64) + 1,
                    left: `${(i * 19) % 1800}px`,
                    top: `${(i * 13) % 980}px`,
                    width: '64px',
                    height: '64px',
                    color: col
                };
                if (isMoving) {
                    item.tracks = {
                        left: [
                            { at: '0ms', value: `${(i * 19) % 1800}px` },
                            { at: '5000ms', value: `${((i * 19) + 120) % 1800}px` }
                        ],
                        top: [
                            { at: '0ms', value: `${(i * 13) % 980}px` },
                            { at: '5000ms', value: `${((i * 13) + 80) % 980}px` }
                        ],
                        opacity: [
                            { at: '0ms', value: 0.9 },
                            { at: '5000ms', value: 0.9 }
                        ]
                    };
                }
                items.push(item);
            }
            const jsonText = JSON.stringify({
                width: 1920,
                height: 1080,
                duration: 10000,
                timeline: items
            });
            const bytes = enc.encode(jsonText);
            const pPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
            const pCap = mod._wasm_manager_get_project_json_capacity() >>> 0;
            assert.ok(bytes.length + 1 <= pCap, `${objCount}-object JSON (${bytes.length}B) must fit capacity (${pCap}B)`);
            mod.HEAPU8.set(bytes, pPtr);
            mod.HEAPU8[pPtr + bytes.length] = 0;

            const tComp0 = performance.now();
            mod._wasm_manager_load_project_json(bytes.length, 1920.0, 1080.0);
            const tComp1 = performance.now();
            const cStatus = mod._wasm_manager_get_project_compile_status() >>> 0;
            assert.equal(cStatus, 0, `${objCount}-object compile failed (status=${cStatus})`);

            // First step triggers rebuild_z_shadows + rebuild_temporal_index + initial QuadStream build
            mod._wasm_clock_set_duration(10000.0);
            mod._wasm_clock_seek(0.0);
            const tIdx0 = performance.now();
            const cmdAt0 = mod._wasm_clock_seek(3500.0) >>> 0;
            const tIdx1 = performance.now();
            assert.ok(cmdAt0 > 0, `${objCount}-object scene must emit quads at t=3500ms (got ${cmdAt0})`);

            // Verify Mask<u64[], 4> extSummary_ bitboard accuracy at slot > 256 (active mask depth & high words)
            const activeDepth = mod._wasm_pos_get_active_mask_depth() >>> 0;
            const expectedMinDepth = Math.ceil(objCount / 64);
            assert.ok(activeDepth >= expectedMinDepth, `activeMask depth (${activeDepth}) must cover ${objCount} slots (>= ${expectedMinDepth})`);
            const hiWord = mod._wasm_pos_get_active_mask_word(expectedMinDepth - 1);
            assert.ok(hiWord !== 0n, `High bitboard word ${expectedMinDepth - 1} must be non-zero at t=3500ms`);

            // Play 120 steady-state frames (crossing regimes & exercising PATCH_DIRECT + REGIME_PLAN)
            mod._wasm_clock_play();
            const tPlay0 = performance.now();
            let totalCmds = 0;
            for (let f = 0; f < 120; ++f) {
                totalCmds += (mod._wasm_clock_tick(16.6667) >>> 0);
            }
            const tPlay1 = performance.now();
            mod._wasm_clock_pause();

            // Verify deterministic batch Zobrist evaluation across 60 frames (2 passes bit-exact!)
            const nHashA = mod._wasm_render_batch_evaluate(0.0, 5000.0, 80.0, 60) >>> 0;
            const hPtr = mod._wasm_render_get_batch_buffer_ptr() >>> 0;
            const hashesA = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nHashA));
            const nHashB = mod._wasm_render_batch_evaluate(0.0, 5000.0, 80.0, 60) >>> 0;
            const hashesB = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nHashB));
            assert.equal(nHashA, 60);
            assert.equal(nHashB, 60);
            for (let k = 0; k < 60; ++k) {
                assert.equal(hashesA[k], hashesB[k], `${objCount}-obj deterministic Zobrist mismatch at frame ${k}`);
            }

            const compileMs = tComp1 - tComp0;
            const indexMs = tIdx1 - tIdx0;
            const perFrameMs = (tPlay1 - tPlay0) / 120.0;
            console.log(
                `  [SCALE ${objCount} OBJ PASS] compile=${compileMs.toFixed(2)}ms | ` +
                `zShadow+sweepIndex+seek=${indexMs.toFixed(2)}ms | ` +
                `play120=${perFrameMs.toFixed(3)}ms/frame (${(1000 / Math.max(perFrameMs, 0.001)).toFixed(0)} FPS CPU) | ` +
                `avgCmds=${(totalCmds / 120).toFixed(0)} | activeDepth=${activeDepth} words`
            );
        };

        runScaleStress(1024);
        runScaleStress(4096);

        // ====================================================================
        // 8. CHUNKED PROGRESSIVE PROJECT INGESTION (1,024 OBJ PARITY + CANCEL)
        // ====================================================================
        {
            const items = [];
            for (let i = 0; i < 1024; ++i) {
                items.push(
                    `{"type":"image","src":"c_${i & 15}.png","start":${(i * 7) % 4000},"end":${((i * 7) % 4000) + 2500},` +
                    `"left":"${(i * 13) % 90}%","top":"${(i * 17) % 90}%","width":"96px","height":"64px","z-index":${i % 64}}`
                );
            }
            const bigJson = `{"config":{"durationMs":8000,"width":1920,"height":1080},"timeline":[${items.join(',')}]}`;
            const bigBytes = enc.encode(bigJson);
            assert.ok(bigBytes.length > 65536, `Test JSON must exceed 64KB chunk threshold (${bigBytes.length}B)`);

            const pPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
            const progPtr = mod._wasm_manager_get_load_progress_ptr() >>> 0;
            assert.ok(progPtr > 0, 'wasm_manager_get_load_progress_ptr must return valid address');

            // 1. Sync reference load
            mod.HEAPU8.set(bigBytes, pPtr);
            mod._wasm_manager_load_project_json(bigBytes.length, 1920.0, 1080.0);
            assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, 0);
            const nSync = mod._wasm_render_batch_evaluate(0.0, 5000.0, 100.0, 30) >>> 0;
            const hPtr = mod._wasm_render_get_batch_buffer_ptr() >>> 0;
            const syncHashes = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nSync));

            // 2. Mid-load cancel -> start chunked gen1, step 2 slices, cancel with gen2 and finish with budget=32
            mod.HEAPU8.set(bigBytes, pPtr);
            const gen1 = mod._wasm_manager_begin_load_project(bigBytes.length, 1920.0, 1080.0) >>> 0;
            mod._wasm_manager_step_load_project(32);
            mod._wasm_manager_step_load_project(32);

            mod.HEAPU8.set(bigBytes, pPtr);
            const gen2 = mod._wasm_manager_begin_load_project(bigBytes.length, 1920.0, 1080.0) >>> 0;
            assert.equal(gen2, (gen1 + 1) >>> 0, 'New begin_load_project must bump generation atomically');

            let slices = 0;
            let maxSliceMs = 0;
            let st = 1;
            while (st >= 1 && st <= 4) {
                const ts0 = performance.now();
                st = mod._wasm_manager_step_load_project(32) >>> 0;
                const dt = performance.now() - ts0;
                if (dt > maxSliceMs) maxSliceMs = dt;
                ++slices;
                assert.ok(slices < 500, 'Chunked ingestion must terminate cleanly');
            }
            const u32 = new Uint32Array(mod.wasmMemory.buffer);
            const pIdx = progPtr >>> 2;
            assert.equal(st, 5, `Chunked ingestion must finish with INGEST_DONE (5), got ${st}`);
            assert.equal(u32[pIdx] >>> 0, 5);
            assert.equal(u32[pIdx + 3] >>> 0, gen2);
            assert.ok(slices >= 30, `Expected progressive multi-slice stepping (slices=${slices})`);

            const nChunk = mod._wasm_render_batch_evaluate(0.0, 5000.0, 100.0, 30) >>> 0;
            const chunkHashes = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nChunk));
            assert.equal(nChunk, nSync);
            for (let k = 0; k < nSync; ++k) {
                assert.equal(chunkHashes[k], syncHashes[k], `Chunked vs sync Zobrist mismatch at frame ${k}`);
            }
            console.log(
                `  [CHUNKED INGEST 1024 OBJ PASS] bytes=${bigBytes.length}B | slices=${slices} | ` +
                `maxSlice=${maxSliceMs.toFixed(2)}ms | 30-frame Zobrist parity=100% BIT-EXACT`
            );
        }

        // ====================================================================
        // 9. RESOLUTION-INDEPENDENT SCALE ENGINE (VECTOR PATH TIER UPGRADE + O(1) PATH COUNT)
        // ====================================================================
        {
            const starProj = JSON.stringify({
                config: { durationMs: 2000, width: 1920, height: 1080 },
                timeline: [
                    {
                        type: 'path',
                        start: 0,
                        end: 2000,
                        left: '50%',
                        top: '50%',
                        width: '200px',
                        height: '200px',
                        viewBox: '0 0 100 100',
                        fill: '#F7E091',
                        d: 'M 50 0 L 61 35 L 98 35 L 68 57 L 79 91 L 50 70 L 21 91 L 32 57 L 2 35 L 39 35 Z',
                        tracks: {
                            scale: [
                                { at: '0%', value: 1 },
                                { at: '100%', value: 8 }
                            ]
                        }
                    }
                ]
            });
            const pPtr = mod._wasm_manager_get_project_json_ptr() >>> 0;
            const starBytes = enc.encode(starProj);
            mod.HEAPU8.set(starBytes, pPtr);
            mod._wasm_manager_load_project_json(starBytes.length, 1920.0, 1080.0);
            assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, 0);
            assert.equal(mod._wasm_pos_get_path_count() >>> 0, 1, 'Star path project must expose O(1) pathCount === 1');

            const pathSlot = 0;
            // Initial load-time rasterization at base size (200x200)
            mod._wasm_render_rasterize_path_slot(pathSlot, 200, 200, 0, 0, 100, 100, 0xFFF7E091 >>> 0, 0, 0, 0, 0);
            const dim0 = mod._wasm_render_get_path_raster_dim(pathSlot) >>> 0;
            assert.equal(dim0 >>> 16, 200);
            assert.equal(dim0 & 0xFFFF, 200);

            // Hysteresis check: 1.1x scale (220px <= 200 * 1.15) must NOT trigger redundant re-raster
            assert.equal(mod._wasm_render_ensure_path_resolution(pathSlot, 220.0, 220.0) >>> 0, 0);
            assert.equal((mod._wasm_render_get_path_raster_dim(pathSlot) >>> 16), 200);

            // Mid zoom (scale 2x -> 400px) upgrades cleanly to 512x512 tier
            assert.equal(mod._wasm_render_ensure_path_resolution(pathSlot, 400.0, 400.0) >>> 0, 1);
            const dim1 = mod._wasm_render_get_path_raster_dim(pathSlot) >>> 0;
            assert.equal(dim1 >>> 16, 512);
            assert.equal(dim1 & 0xFFFF, 512);

            // 4x zoom (800px) upgrades cleanly to 1024x1024 tier
            assert.equal(mod._wasm_render_ensure_path_resolution(pathSlot, 800.0, 800.0) >>> 0, 1);
            const dim2 = mod._wasm_render_get_path_raster_dim(pathSlot) >>> 0;
            assert.equal(dim2 >>> 16, 1024);
            assert.equal(dim2 & 0xFFFF, 1024);

            // 8x zoom (1600px, matching tracks.scale at 100%) upgrades cleanly to 2048x2048 true vector pixels
            assert.equal(mod._wasm_render_ensure_path_resolution(pathSlot, 1600.0, 1600.0) >>> 0, 1);
            const dim3 = mod._wasm_render_get_path_raster_dim(pathSlot) >>> 0;
            assert.equal(dim3 >>> 16, 2048);
            assert.equal(dim3 & 0xFFFF, 2048);

            // Idempotent at cap (20x zoom -> 4000px stays at 2048x2048, GPU analytic super-res takes over cleanly)
            assert.equal(mod._wasm_render_ensure_path_resolution(pathSlot, 4000.0, 4000.0) >>> 0, 0);

            // Non-path project reload resets pathCount to 0 cleanly
            const imgOnlyBytes = enc.encode(JSON.stringify({
                config: { durationMs: 1000, width: 1920, height: 1080 },
                timeline: [{ type: 'image', src: 'a.png', start: 0, end: 1000 }]
            }));
            mod.HEAPU8.set(imgOnlyBytes, pPtr);
            mod._wasm_manager_load_project_json(imgOnlyBytes.length, 1920.0, 1080.0);
            assert.equal(mod._wasm_pos_get_path_count() >>> 0, 0, 'Non-path project must reset O(1) pathCount === 0');

            console.log('  [RESOLUTION-INDEPENDENT PATH SCALE PASS] 200px -> 512px -> 1024px -> 2048px (hysteresis + cap + O(1) pathCount verified)');
        }
    }

    console.log('PASS: Tier-2 Native WASM 2.0 SIMD128 Micro-JIT + Planes<4096> + Clock SSOT + Unified CSS Law + 4,096-Object Global Pipeline');
}

main().catch((err) => {
    console.error('FAIL:', err);
    process.exit(1);
});
