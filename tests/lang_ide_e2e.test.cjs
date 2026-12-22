'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { performance } = require('node:perf_hooks');

const ROOT = path.resolve(__dirname, '..');
const ARCH_SUFFIX = (process.env.STOCKCUT_ARCH === 'mobile') ? '_mobile' : '';
const runtimeFactory = require(path.join(ROOT, 'js', ARCH_SUFFIX ? `stockcut${ARCH_SUFFIX}.js` : 'stockcut_runtime.js'));
const wasmBytes = fs.readFileSync(path.join(ROOT, 'js', `stockcut${ARCH_SUFFIX}.wasm`));

const TAB_CONFIG   = 0;
const TAB_TIMELINE = 1;
const TAB_STYLE    = 2;
const TAB_JS       = 3;
const TAB_SHADER   = 4;

const SYNTAX_HTML = 0;
const SYNTAX_CSS  = 1;
const SYNTAX_JS   = 2;
const SYNTAX_GLSL = 3;

const LANG_ERR_JSON_REMOVED = 2;
const LANG_ERR_HTML_SYNTAX  = 4;
const PROJECT_COMPILE_OK             = 0;
const PROJECT_COMPILE_INVALID_SOURCE = 1;
const PROJECT_COMPILE_INVALID_SYNTAX = 10;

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
    const dec = new TextDecoder();

    const writeSource = (src) => {
        const bytes = (src instanceof Uint8Array) ? src : enc.encode(src);
        const ptr = mod._wasm_manager_get_project_source_ptr() >>> 0;
        const cap = mod._wasm_manager_get_project_source_capacity() >>> 0;
        assert.ok(ptr > 0 && bytes.length + 1 <= cap, `Source (${bytes.length}B) must fit capacity (${cap}B)`);
        mod.HEAPU8.set(bytes, ptr);
        mod.HEAPU8[ptr + bytes.length] = 0;
        return bytes.length;
    };

    const loadProject = (src, w = 1920.0, h = 1080.0) => {
        const len = writeSource(src);
        mod._wasm_manager_load_project(len, w, h);
        const durPtr = mod._wasm_manager_get_project_duration_result_ptr() >>> 0;
        const dur = durPtr ? new Float64Array(mod.wasmMemory.buffer, durPtr, 1)[0] : -1.0;
        const status = mod._wasm_manager_get_project_compile_status() >>> 0;
        const diagPtr = mod._wasm_lang_get_diag_ptr() >>> 0;
        const diag = Array.from(new Uint32Array(mod.wasmMemory.buffer, diagPtr, 4));
        return { dur, status, diag };
    };

    const readCstr = (ptr) => {
        if (!ptr) return '';
        const u8 = mod.HEAPU8;
        let end = ptr;
        while (u8[end] !== 0) ++end;
        return dec.decode(u8.subarray(ptr, end));
    };

    // ========================================================================
    // 1. ZERO DUAL PARSER: Legacy JSON exports & raw JSON payloads MUST FAIL
    // ========================================================================
    assert.equal(typeof mod._wasm_manager_load_project_json, 'undefined', 'Legacy _wasm_manager_load_project_json export must NOT exist');
    assert.equal(typeof mod._wasm_manager_get_project_json_ptr, 'undefined', 'Legacy _wasm_manager_get_project_json_ptr export must NOT exist');
    {
        const rObj = loadProject('{"config":{"durationMs":1000},"timeline":[]}');
        assert.equal(rObj.status, PROJECT_COMPILE_INVALID_SOURCE);
        assert.equal(rObj.diag[0], LANG_ERR_JSON_REMOVED);
        const rawErrMsg = readCstr(mod._wasm_lang_get_diag_msg_ptr() >>> 0);
        assert.ok(rawErrMsg.endsWith('.stk'), `Error message must not be truncated (got: "${rawErrMsg}")`);

        const rArr = loadProject('[{"type":"text","content":"legacy"}]');
        assert.equal(rArr.status, PROJECT_COMPILE_INVALID_SOURCE);
        assert.equal(rArr.diag[0], LANG_ERR_JSON_REMOVED);
        console.log('  [1. ZERO DUAL PARSER PASS] Legacy JSON exports removed; raw JSON object & array rejected (LANG_ERR_JSON_REMOVED)');
    }

    // ========================================================================
    // 2. STRICT CANONICAL TAGS & STANDARD CSS (NO MULTI-SYNTAX ALIASES)
    // ========================================================================
    {
        const rAlias = loadProject('<config duration="2000"></config><timeline><bg start="0" end="2000" style="background:#111"></bg><fx use="bloom" start="0" end="2000"></fx><image src="a.png" start="0" end="2000"></image></timeline>');
        assert.equal(rAlias.status, PROJECT_COMPILE_OK);
        assert.equal(mod._wasm_pos_get_top_level_count() >>> 0, 0, 'Legacy alias tags (<bg>, <fx>, <image>) must NOT instantiate items');

        // CSS selectors & JS querySelector MUST NOT match legacy tag aliases (bg/image/fx)!
        const rCssAlias = loadProject(`
<config duration="2000"></config>
<style>
  bg { opacity: 0.25; }
  image { opacity: 0.35; }
</style>
<timeline>
  <background start="0" end="2000" style="left:100px; top:100px; width:200px; height:200px; background-color:#112233"></background>
  <img src="a.png" start="0" end="2000" style="left:500px; top:100px; width:200px; height:200px" />
</timeline>
<script>
  if (document.querySelector('bg')) {
    const leak = document.createElement('background');
    leak.setAttribute('start', '0'); leak.setAttribute('end', '2000');
    document.timeline.appendChild(leak);
  }
  if (document.querySelector('image')) {
    const leak2 = document.createElement('background');
    leak2.setAttribute('start', '0'); leak2.setAttribute('end', '2000');
    document.timeline.appendChild(leak2);
  }
</script>`);
        assert.equal(rCssAlias.status, PROJECT_COMPILE_OK);
        assert.equal(mod._wasm_pos_get_top_level_count() >>> 0, 2, 'querySelector(bg/image) must NOT match <background>/<img>');
        mod._wasm_clock_set_duration(2000.0);
        mod._wasm_clock_seek(500.0);
        const abiPtrA = mod._wasm_pos_get_eval_planes_ptr() >>> 0;
        const xformPtrA = new DataView(mod.wasmMemory.buffer, abiPtrA, 32).getUint32(4, true);
        const opBg = new Float32Array(mod.wasmMemory.buffer, xformPtrA + 0 * 16, 4)[1];
        const opImg = new Float32Array(mod.wasmMemory.buffer, xformPtrA + 1 * 16, 4)[1];
        assert.ok(Math.abs(opBg - 1.0) < 1e-3, `CSS bg{} must NOT style <background> (got op=${opBg})`);
        assert.ok(Math.abs(opImg - 1.0) < 1e-3, `CSS image{} must NOT style <img> (got op=${opImg})`);
        console.log('  [2. STRICT CANONICAL TAGS PASS] Legacy aliases (<bg>/<fx>/<image>) produce 0 items and never match CSS/querySelector');
    }

    // ========================================================================
    // 3. EXPLICIT `end` ON HAND-WRITTEN `<span>` vs JS-CREATED `<span>`
    // ========================================================================
    {
        const rMissingEnd = loadProject('<config duration="2000"></config><timeline><text start="0" end="2000"><span start="0">for</span></text></timeline>');
        assert.equal(rMissingEnd.status, PROJECT_COMPILE_INVALID_SYNTAX, `Hand-written <span> without end must fail with INVALID_SYNTAX (got ${rMissingEnd.status})`);
        assert.equal(rMissingEnd.diag[0], LANG_ERR_HTML_SYNTAX);

        // Hand-written <span> with duration but missing explicit `end` MUST also fail!
        const rDurNoEnd = loadProject('<config duration="2000"></config><timeline><text start="0" end="2000"><span start="0" duration="1s">for</span></text></timeline>');
        assert.equal(rDurNoEnd.status, PROJECT_COMPILE_INVALID_SYNTAX, 'Hand-written <span> with duration but no end must fail');
        assert.equal(rDurNoEnd.diag[0], LANG_ERR_HTML_SYNTAX);

        const rExplicitEnd = loadProject('<config duration="2000"></config><timeline><text start="0" end="2000"><span start="0" end="100%">for</span><span start="15%" end="100%">get</span></text></timeline>');
        assert.equal(rExplicitEnd.status, PROJECT_COMPILE_OK, 'Hand-written <span> with explicit end="100%" must compile');

        const rJsSpan = loadProject(`
<config width="1920" height="1080" duration="2000"></config>
<script>
  const t = document.createElement('text');
  t.setAttribute('id', 'js-lyric');
  t.setAttribute('start', '0');
  t.setAttribute('end', '2000');
  t.innerHTML = '<span start="0">via-innerHTML</span>';
  const sp = document.createElement('span');
  sp.setAttribute('start', '10%');
  sp.textContent = 'auto-end-js';
  t.appendChild(sp);
  document.timeline.appendChild(t);
</script>`);
        assert.equal(rJsSpan.status, PROJECT_COMPILE_OK, 'JS-created & innerHTML <span> may omit end and auto-create singleton <timeline>');
        assert.equal(mod._wasm_pos_get_top_level_count() >>> 0, 1);
        console.log('  [3. SPAN END & PURE-JS TIMELINE PASS] Hand-written missing end rejected; explicit end & JS createElement/innerHTML span + singleton document.timeline OK');
    }

    // ========================================================================
    // 4. IRREGULAR NESTING & <text> vs ATOMIC <div> POST-BAKE OPACITY LAW
    // ========================================================================
    {
        const rIrreg = loadProject(`
<config width="1920" height="1080" duration="4000"></config>
<timeline>
  <div id="wrap" start="0" end="4000" style="width:600px; height:400px">
    <effect></effect>
    <effect use="bloom" radius="8"></effect>
    <script>this.style.opacity = 0.75;</script>
    <img src="a.png" style="width:100%; height:100%" />
  </div>
  <text id="indep" start="0" end="4000" style="opacity:0; font-size:48px">
    <span start="0" end="100%" style="opacity:1">ALIVE</span>
  </text>
</timeline>`);
        assert.equal(rIrreg.status, PROJECT_COMPILE_OK, 'Irregular <div><effect/><effect/><script/></div> must compile cleanly');
        mod._wasm_clock_set_duration(4000.0);
        mod._wasm_clock_seek(1000.0);
        const visWord = mod._wasm_pos_get_eval_visible_word(0);
        assert.ok((visWord & 1n) !== 0n, 'Atomic <div> child img must be visible');
        assert.ok((visWord & 2n) !== 0n, 'Standalone <text opacity:0> with <span opacity:1> must remain visible');

        // Pure-transform <div> (rotate / scale / static translate / animated) MUST isolate into BeginGroup..EndGroup!
        const divTransformCases = [
            '<div start="0" end="2000" style="left:100px; top:100px; width:400px; height:300px; transform:rotate(30deg)"><background start="0" end="2000" style="background-color:#ff0000"></background></div>',
            '<div start="0" end="2000" style="left:100px; top:100px; width:400px; height:300px; transform:scale(1.5)"><background start="0" end="2000" style="background-color:#ff0000"></background></div>',
            '<div start="0" end="2000" style="left:100px; top:100px; width:400px; height:300px; transform:translate(200px, 100px)"><background start="0" end="2000" style="background-color:#ff0000"></background></div>'
        ];
        for (const dc of divTransformCases) {
            const rd = loadProject(`<config width="1920" height="1080" duration="2000"></config><timeline>${dc}</timeline>`);
            assert.equal(rd.status, PROJECT_COMPILE_OK);
            mod._wasm_timeline_runtime_render_at(500.0, 1920, 1080);
            const pCnt = mod._wasm_timeline_runtime_get_pass_count() >>> 0;
            const pPtr = mod._wasm_timeline_runtime_get_passes() >>> 0;
            const kinds = [];
            for (let pi = 0; pi < pCnt; ++pi) kinds.push(mod.HEAPU8[pPtr + pi * 40]);
            // BeginGroup = 11, EndGroup = 12
            assert.ok(kinds.includes(11) && kinds.includes(12), `Transform <div> must isolate via BeginGroup(11)..EndGroup(12) (got kinds=${JSON.stringify(kinds)})`);
        }
        // Verify static translate(200px, 100px) actually shifts child box from centered (100-200=-100 -> +200=+100)
        const boxP = mod._wasm_pos_get_css_plane_ptr(12) >>> 0;
        const trBox = Array.from(new Float32Array(mod.wasmMemory.buffer, boxP, 4));
        assert.ok(Math.abs(trBox[0] - 100.0) < 1.0 && Math.abs(trBox[1] - 50.0) < 1.0, `Static translate(200px,100px) must shift child box cleanly (got ${JSON.stringify(trBox)})`);
        console.log('  [4. IRREGULAR NESTING + OPACITY & TRANSFORM LAW PASS] <div><effect/><effect/><script/></div> + independent <text> vs atomic transform/opacity <div>');
    }

    // ========================================================================
    // 5. ARBITRARY REAL-WORLD HTML5 / CSS3 / ES2023 JS SYNTAX TOLERANCE
    // ========================================================================
    {
        const filesToCheck = [
            { kind: SYNTAX_HTML, rel: 'index.html' },
            { kind: SYNTAX_CSS,  rel: 'css/app.css' },
            { kind: SYNTAX_JS,   rel: 'js/editor.js' },
            { kind: SYNTAX_JS,   rel: 'js/project.js' },
            { kind: SYNTAX_JS,   rel: 'js/render-worker.js' },
            { kind: SYNTAX_JS,   rel: 'js/wasm-bridge.js' }
        ];
        for (const f of filesToCheck) {
            const raw = fs.readFileSync(path.join(ROOT, f.rel));
            const len = writeSource(raw);
            const ok = mod._wasm_lang_validate_syntax(f.kind, len) >>> 0;
            const errMsg = readCstr(mod._wasm_lang_get_diag_msg_ptr() >>> 0);
            assert.equal(ok, 1, `Real-world file ${f.rel} (${raw.length}B) failed syntax tolerance: ${errMsg}`);
        }
        const trickyHtml = '<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>T</title></head><body><!-- c --><input disabled><svg viewBox="0 0 10 10"><path d="M0 0"/></svg><div data-a="1">a &amp; b <br></div></body></html>';
        const trickyCss  = '@supports (display: grid) { @media (min-width: 768px) { :root { --c: #43ad6a; } .a > #b[data-k="v"]:not(.x)::before { content: "hi"; transform: translate3d(1px, 2px, 0); } } }';
        const trickyJs   = 'export default class Foo { #x = 1n; async *gen(a = [1, ...b], {k: v = `hi ${a?.b ?? 0}`} = {}) { const re = /[a-z]+/gi; return a ??= 2 ** 3; } }';
        assert.equal(mod._wasm_lang_validate_syntax(SYNTAX_HTML, writeSource(trickyHtml)) >>> 0, 1);
        assert.equal(mod._wasm_lang_validate_syntax(SYNTAX_CSS,  writeSource(trickyCss))  >>> 0, 1);
        assert.equal(mod._wasm_lang_validate_syntax(SYNTAX_JS,   writeSource(trickyJs))   >>> 0, 1);
        console.log(`  [5. ARBITRARY SYNTAX TOLERANCE PASS] Validated ${filesToCheck.length} real repo files + tricky HTML5/CSS3/ES2023 cleanly`);
    }

    // ========================================================================
    // 6. OMNIPOTENT main.js: Add Text to Lyric + Style 100 Characters 1-by-1
    // ========================================================================
    {
        const rOmni = loadProject(`
<config width="1920" height="1080" duration="5000"></config>
<timeline>
  <text id="lyr" class="lyric" start="0" end="5000" style="font-size:64px">BASE</text>
</timeline>
<script>
  const lyr = document.querySelector('.lyric');
  const added = document.createElement('span');
  added.textContent = ' EXTRA';
  added.style.color = '#00ff88';
  added.style.fontSize = '80px';
  lyr.appendChild(added);

  let s100 = '';
  for (let i = 0; i < 100; i++) s100 += 'X';
  const perChar = document.createElement('text');
  perChar.setAttribute('id', 'per-char-100');
  perChar.setAttribute('start', '0');
  perChar.setAttribute('end', '5000');
  perChar.textContent = s100;
  const chars = perChar.splitChars();
  for (let i = 0; i < chars.length; i++) {
    chars[i].style.fontSize = (24 + (i % 40)) + 'px';
    chars[i].style.color = (i % 2 === 0) ? '#ff2244' : '#43ad6a';
  }
  document.timeline.appendChild(perChar);
</script>`);
        assert.equal(rOmni.status, PROJECT_COMPILE_OK);
        assert.equal(mod._wasm_pos_get_top_level_count() >>> 0, 2);
        console.log('  [6. OMNIPOTENT main.js PASS] Added & styled lyric span + 100 per-character styles via splitChars()');
    }

    // ========================================================================
    // 7. O(DELTA) INCREMENTAL IDE ENGINE (2,000-Line Tab -> 1-Line Relex + Commit)
    // ========================================================================
    {
        const lines = [];
        for (let i = 0; i < 2000; ++i) lines.push(`const v${i} = ${i};`);
        const bigJs = lines.join('\n') + '\n';
        const bigLen = writeSource(bigJs);
        mod._wasm_edit_set_tab_from_source(TAB_JS, bigLen);

        const inPtr = mod._wasm_edit_get_input_ptr() >>> 0;
        const midByte = bigJs.indexOf('const v1000 = 1000;') + 'const v1000 = '.length;
        const rep = enc.encode('9999');
        mod.HEAPU8.set(rep, inPtr);

        const t0 = performance.now();
        const errCode = mod._wasm_edit_apply_delta(TAB_JS, midByte, 4, rep.length) >>> 0;
        const dtMs = performance.now() - t0;

        const statsPtr = mod._wasm_edit_get_stats_ptr(TAB_JS) >>> 0;
        const st1 = Array.from(new Uint32Array(mod.wasmMemory.buffer, statsPtr, 8));
        assert.equal(errCode, 0, 'O(Delta) 1-line edit must succeed with 0 syntax error');
        assert.equal(st1[4], 1, `1-line edit on 2,000-line file must re-lex ONLY 1 line (got ${st1[4]})`);
        assert.equal(st1[5], 2001, `totalLines must be 2001 (got ${st1[5]})`);

        const tokCount = mod._wasm_edit_get_line_tokens_count(TAB_JS, 1000) >>> 0;
        const tokPtr = mod._wasm_edit_get_line_tokens_ptr(TAB_JS, 1000) >>> 0;
        assert.ok(tokCount >= 2 && tokPtr > 0, `Edited line 1000 must expose packed highlight tokens (count=${tokCount})`);

        // Block comment propagation stops cleanly at `*/` (bounded linesRelexed, never whole file)
        const closeByte = bigJs.indexOf('const v1005 = 1005;');
        const closeTok = enc.encode('*/ ');
        mod.HEAPU8.set(closeTok, inPtr);
        mod._wasm_edit_apply_delta(TAB_JS, closeByte, 0, closeTok.length);

        const openByte = bigJs.indexOf('const v1000 = 1000;');
        const openTok = enc.encode('/* ');
        mod.HEAPU8.set(openTok, inPtr);
        mod._wasm_edit_apply_delta(TAB_JS, openByte, 0, openTok.length);
        const stBlk = Array.from(new Uint32Array(mod.wasmMemory.buffer, statsPtr, 8));
        assert.ok(stBlk[4] >= 5 && stBlk[4] <= 8, `Multiline /* ... */ must converge in 5..8 lines (got ${stBlk[4]})`);

        // Token pool compaction stress: >65536 tokens across 600 edits on line 1 MUST NOT corrupt untouched line 0!
        const wrapSrc = 'const alpha = "hello";\n' + 'const x = 1; '.repeat(30) + '\n';
        mod._wasm_edit_set_tab_from_source(TAB_JS, writeSource(wrapSrc));
        const cnt0Before = mod._wasm_edit_get_line_tokens_count(TAB_JS, 0) >>> 0;
        const ptr0Before = mod._wasm_edit_get_line_tokens_ptr(TAB_JS, 0) >>> 0;
        const tok0Before = Array.from(new Uint32Array(mod.wasmMemory.buffer, ptr0Before, cnt0Before));
        const line1Start = wrapSrc.indexOf('\n') + 1;
        for (let ei = 0; ei < 600; ++ei) {
            const digit = enc.encode(String((ei % 9) + 1));
            mod.HEAPU8.set(digit, inPtr);
            mod._wasm_edit_apply_delta(TAB_JS, line1Start + 10, 1, 1);
        }
        const cnt0After = mod._wasm_edit_get_line_tokens_count(TAB_JS, 0) >>> 0;
        const ptr0After = mod._wasm_edit_get_line_tokens_ptr(TAB_JS, 0) >>> 0;
        const tok0After = Array.from(new Uint32Array(mod.wasmMemory.buffer, ptr0After, cnt0After));
        assert.deepEqual(tok0After, tok0Before, 'Token pool compaction after 600 edits must NEVER corrupt untouched line 0 tokens');

        // 5-Tab IDE Commit directly from C++ tab buffers (including @effect/@hook shader tab)
        const setTab = (tabId, txt) => {
            const len = writeSource(txt);
            mod._wasm_edit_set_tab_from_source(tabId, len);
        };
        setTab(TAB_CONFIG,   '<config width="1920" height="1080" duration="3000"></config>');
        setTab(TAB_TIMELINE, '<timeline><background start="0" end="3000" style="background:#18181d"></background><effect use="ide_grade" start="0" end="3000" gain="0.3"></effect><shader>// @hook ide_grade:pre\ncolor.rgb *= 1.02;\n</shader></timeline>');
        setTab(TAB_STYLE,    'text { color: #f2f2f8; }');
        setTab(TAB_JS,       'const badge = document.createElement("text"); badge.setAttribute("start","0"); badge.setAttribute("end","3000"); badge.textContent = "IDE"; document.timeline.appendChild(badge);');
        const shaderTxt = '// @effect ide_grade\n// @param gain float 0.2\nvec4 effect_main(vec4 c, vec2 uv, float t){ return vec4(c.rgb + gain, c.a); }\n// @hook ide_grade:post\ncolor.rgb *= 0.95;\n';
        setTab(TAB_SHADER,   shaderTxt);

        const commitDur = mod._wasm_edit_commit_tabs(1920.0, 1080.0, 1);
        assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, PROJECT_COMPILE_OK);
        assert.equal(commitDur, 3000.0);

        // Shader-only fast path (forceFull=0): edit ONLY shader.glsl via delta & commit without losing inline <shader> hooks
        const shDeltaPos = shaderTxt.indexOf('0.95');
        const shRep = enc.encode('0.92');
        mod.HEAPU8.set(shRep, inPtr);
        assert.equal(mod._wasm_edit_apply_delta(TAB_SHADER, shDeltaPos, 4, 4) >>> 0, 0);
        const fastDur = mod._wasm_edit_commit_tabs(1920.0, 1080.0, 0);
        assert.equal(mod._wasm_manager_get_project_compile_status() >>> 0, PROJECT_COMPILE_OK);
        assert.equal(fastDur, 3000.0);
        console.log(`  [7. O(DELTA) IDE PASS] 2000-line 1-line edit: linesRelexed=${st1[4]} (${dtMs.toFixed(3)}ms), block-comment converge=${stBlk[4]} lines, 5-tab + shader-only fast commit=3000ms`);
    }

    // ========================================================================
    // 8. REAL .stk BINARY ARCHIVE E2E (`src/Hotel Room/Hotel Room.stk`)
    // ========================================================================
    {
        const stkPath = path.join(ROOT, 'src', 'Hotel Room', 'Hotel Room.stk');
        assert.ok(fs.existsSync(stkPath), 'src/Hotel Room/Hotel Room.stk must exist');
        const stkBytes = new Uint8Array(fs.readFileSync(stkPath));
        const rStk = loadProject(stkBytes, 1920.0, 1080.0);
        assert.equal(rStk.status, PROJECT_COMPILE_OK, `Hotel Room.stk must compile cleanly (status=${rStk.status}, diag=${JSON.stringify(rStk.diag)})`);
        assert.ok(rStk.dur > 10000.0, `Hotel Room.stk duration must be >10s (got ${rStk.dur})`);

        const assetCount = mod._wasm_stk_asset_count() >>> 0;
        const nFramesA = mod._wasm_render_batch_evaluate(0.0, 5000.0, 100.0, 20) >>> 0;
        const hPtr = mod._wasm_render_get_batch_buffer_ptr() >>> 0;
        const hashesA = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nFramesA));
        const nFramesB = mod._wasm_render_batch_evaluate(0.0, 5000.0, 100.0, 20) >>> 0;
        const hashesB = Array.from(new BigUint64Array(mod.wasmMemory.buffer, hPtr, nFramesB));
        assert.equal(nFramesA, 20);
        assert.deepEqual(hashesA, hashesB, 'Hotel Room.stk 20-frame Zobrist replay must be 100% deterministic');
        console.log(`  [8. HOTEL ROOM .STK E2E PASS] size=${stkBytes.length}B | dur=${rStk.dur}ms | assets=${assetCount} | 20-frame Zobrist=100% deterministic`);
    }

    console.log('PASS: Web-Native Language + O(Delta) IDE + .stk Archive E2E Suite');
}

main().catch((err) => {
    console.error('FAIL:', err);
    process.exit(1);
});
