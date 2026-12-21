'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ROOT = path.resolve(__dirname, '..');

function loadScriptInSandbox(relPath, sandbox) {
    const code = fs.readFileSync(path.join(ROOT, relPath), 'utf8');
    vm.runInNewContext(code, sandbox, { filename: relPath });
}

// ---------------------------------------------------------------------------
// 1. ResourceSystem: External /Asset/ preservation + Kind-Agnostic LinkMap +
//    Host-Agnostic Probe + BoundedLruCache + VirtualGrid (10,000 items)
// ---------------------------------------------------------------------------
async function testResourceSystemAndUI() {
    const warnings = [];
    const profileDb = new Map();
    let fetchCalls = [];

    const mockFetch = async (url) => {
        fetchCalls.push(url);
        if (url === '/@stockcut/bootstrap') {
            return { ok: false, status: 404, headers: { get: () => 'text/html' } };
        }
        return { ok: false, status: 404, headers: { get: () => 'text/plain' } };
    };

    const sandbox = {
        console: {
            log() {},
            warn: (...args) => warnings.push(args.join(' ')),
            error: (...args) => warnings.push(args.join(' '))
        },
        location: { protocol: 'https:', hostname: 'studio.example.com', href: 'https://studio.example.com/' },
        document: {
            baseURI: 'https://studio.example.com/',
            querySelector: () => null,
            createDocumentFragment: () => ({
                _children: [],
                appendChild(c) { this._children.push(c); return c; }
            })
        },
        fetch: mockFetch,
        URL,
        TextEncoder,
        TextDecoder,
        Map,
        Set,
        WeakSet,
        Uint8Array,
        Float64Array,
        Promise,
        setTimeout,
        clearTimeout,
        requestAnimationFrame: (cb) => { cb(); return 1; },
        cancelAnimationFrame: () => {},
        getProfileItem: async (k) => profileDb.get(k) ?? null,
        saveProfileItem: async (k, v) => { profileDb.set(k, v); }
    };
    sandbox.window = sandbox;
    sandbox.globalThis = sandbox;
    sandbox.self = sandbox;

    loadScriptInSandbox('js/resource-system.js', sandbox);
    const {
        resolveFileUrl,
        isBuiltinServerAsset,
        setWorkspaceRoot,
        StockCutDiskBridge,
        StockCutProfile,
        StockCutUI,
        ResourceSystem,
        inferResourceKind
    } = sandbox;

    // 1A. Host-agnostic capability probe: even on non-localhost domain, probes ONCE and locks static on 404
    const bootRes = await StockCutDiskBridge.bootstrap();
    assert.strictEqual(bootRes, null, '404 bootstrap must resolve null');
    assert.strictEqual(StockCutDiskBridge.isStaticWeb(), true, 'Must enter static mode after single 404 probe');
    const callsAfterProbe = fetchCalls.length;
    await StockCutDiskBridge.bootstrap();
    await StockCutDiskBridge.updateWorkspace({ activeProjectName: 'Demo' });
    await StockCutDiskBridge.addLinks([{ path: 'D:/foo.mp4' }]);
    assert.strictEqual(fetchCalls.length, callsAfterProbe, 'Zero additional /@stockcut/* fetches once locked static');

    // 1B. External user disk folder containing /Asset/ must NOT be hijacked to built-in /Asset/!
    setWorkspaceRoot('C:/Users/84352/Desktop/Video');
    assert.strictEqual(isBuiltinServerAsset('Asset/image/cd.png'), true);
    assert.strictEqual(isBuiltinServerAsset('/Asset/audio/song.mp3'), true);
    assert.strictEqual(isBuiltinServerAsset('C:/Users/84352/Desktop/Video/Asset/font/a.ttf'), true);
    assert.strictEqual(isBuiltinServerAsset('D:/MyGame/Asset/hero.png'), false, 'External D:/MyGame/Asset/ must NOT be treated as built-in!');
    assert.strictEqual(resolveFileUrl('D:/MyGame/Asset/hero.png'), '/@fs/D:/MyGame/Asset/hero.png', 'External disk Asset folder must resolve to /@fs/D:/...');
    assert.strictEqual(resolveFileUrl('C:/Users/84352/Desktop/Video/Asset/image/cd.png'), '/Asset/image/cd.png');

    // 1C. Kind-agnostic inferResourceKind + Unified LinkMap + Settings + Console-only Missing Report
    assert.strictEqual(inferResourceKind('clip.mp4'), 'video');
    assert.strictEqual(inferResourceKind('cover.png'), 'image');
    assert.strictEqual(inferResourceKind('track.mp3'), 'audio');
    assert.strictEqual(inferResourceKind('Roboto.ttf'), 'font');
    assert.strictEqual(inferResourceKind('glow.zip'), 'effect');
    assert.strictEqual(inferResourceKind('lyrics.txt'), 'text');

    await ResourceSystem.settings.set({ targetFps: 120, effectPreviewLruLimit: 64 });
    assert.strictEqual(ResourceSystem.settings.get('targetFps'), 120);
    assert.strictEqual(profileDb.get('settings').targetFps, 120, 'Settings must mirror into IndexedDB stockcut_profile');

    ResourceSystem.linkMap.upsert({ key: 'D:/Fonts/Custom.ttf', kind: 'font', size: 12345 }, false);
    ResourceSystem.linkMap.upsert({ key: 'D:/FX/prism.zip', kind: 'effect', size: 9999 }, false);
    ResourceSystem.linkMap.upsert({ key: 'D:/Media/shot.mp4', kind: 'video', size: 88888 }, false);
    assert.strictEqual(ResourceSystem.linkMap.list('font').length, 1);
    assert.strictEqual(ResourceSystem.linkMap.list('effect').length, 1);
    assert.strictEqual(ResourceSystem.linkMap.list('video').length, 1);

    const warnBefore = warnings.length;
    ResourceSystem.reportMissingResource('D:/Deleted/missing.mp3', '/@fs/D:/Deleted/missing.mp3', 'HTTP 404', false, 'audio');
    ResourceSystem.reportMissingResource('D:/Deleted/missing.mp3', '/@fs/D:/Deleted/missing.mp3', 'HTTP 404', false, 'audio');
    assert.strictEqual(warnings.length, warnBefore + 1, 'Missing resource must log ONCE to console (deduplicated)');
    assert.ok(warnings[warnings.length - 1].includes('(audio,'), 'Console warning must include resource kind');
    assert.strictEqual(ResourceSystem.linkMap.get('D:/Deleted/missing.mp3').missing, true, 'LinkMap must mark deleted resource missing=true');

    // 1D. BoundedLruCache evicts LRU entries and invokes onEvict (e.g. ImageBitmap.close)
    const evicted = [];
    const lru = new StockCutUI.BoundedLruCache(3, (val, key) => evicted.push(key));
    lru.set('a', 1);
    lru.set('b', 2);
    lru.set('c', 3);
    assert.strictEqual(lru.get('a'), 1); // touch 'a', so 'b' becomes LRU
    lru.set('d', 4);
    assert.deepStrictEqual(evicted, ['b'], 'LRU eviction must evict least-recently-used key');
    assert.strictEqual(lru.size, 3);
    assert.strictEqual(lru.has('b'), false);
    assert.strictEqual(lru.has('a'), true);

    // 1E. VirtualGrid mounts O(viewport) nodes for 10,000 items and recycles cleanly on scroll
    function makeStyleObj() {
        const props = new Map();
        return {
            setProperty(k, v) { props.set(k, v); },
            removeProperty(k) { props.delete(k); },
            getPropertyValue(k) { return props.get(k) || ''; },
            _props: props
        };
    }
    const scrollEl = {
        clientWidth: 320,
        clientHeight: 500,
        scrollTop: 0,
        dataset: {},
        setAttribute() {},
        getAttribute: () => '',
        getBoundingClientRect: () => ({ width: 400, height: 400 }),
        addEventListener() {},
        removeEventListener() {}
    };
    const contentEl = {
        clientWidth: 320,
        offsetTop: 0,
        offsetParent: scrollEl,
        style: makeStyleObj(),
        children: [],
        appendChild(frag) {
            for (const c of (frag._children || [frag])) this.children.push(c);
        }
    };
    let createdCount = 0;
    let boundIndices = [];
    const vg = new StockCutUI.VirtualGrid({
        scrollEl,
        contentEl,
        cols: 4,
        gapX: 10,
        gapY: 10,
        getRowHeight: (w) => Math.ceil(w) + 23,
        overscanRows: 2,
        createNode: () => ({ id: ++createdCount, style: makeStyleObj() }),
        bindNode: (node, item, idx) => { node._idx = idx; boundIndices.push(idx); }
    });
    const tenThousand = Array.from({ length: 10000 }, (_, i) => ({ id: `fx_${i}` }));
    vg.setItems(tenThousand, true);
    assert.ok(vg.mountedCount > 0 && vg.mountedCount <= 44, `Expected <= 44 mounted nodes for 10,000 items, got ${vg.mountedCount}`);
    const initialCreated = createdCount;
    scrollEl.scrollTop = 50000;
    vg.renderNow(false);
    const steadyCreated = createdCount;
    assert.ok(vg.mountedCount > 0 && vg.mountedCount <= 48, `Expected <= 48 mounted nodes at mid-list, got ${vg.mountedCount}`);
    scrollEl.scrollTop = 100000;
    vg.renderNow(false);
    scrollEl.scrollTop = 200000;
    vg.renderNow(false);
    assert.strictEqual(createdCount, steadyCreated, `VirtualGrid must create ZERO new DOM nodes once pool warms up (created ${createdCount} vs steady ${steadyCreated})`);

    console.log(`PASS: ResourceSystem + Host-Agnostic Probe + LinkMap + BoundedLruCache + VirtualGrid (10,000 items -> ${vg.mountedCount} mounted / ${createdCount} total nodes)`);
}

// ---------------------------------------------------------------------------
// 2. RenderWorker: Kind-Agnostic Missing Resources (Image, Mask, Font) +
//    External D:/MyGame/Asset/ URL Preservation
// ---------------------------------------------------------------------------
async function testWorkerKindAgnosticMissing() {
    const posted = [];
    const fetchLog = [];

    const sandbox = {
        self: null,
        console: { log() {}, warn() {}, error() {} },
        performance: { now: () => 0 },
        TextEncoder,
        TextDecoder,
        Uint8Array,
        Uint16Array,
        Uint32Array,
        Int32Array,
        Float32Array,
        Float64Array,
        DataView,
        Map,
        Set,
        Promise,
        setTimeout,
        clearTimeout,
        createImageBitmap: async () => ({ width: 8, height: 8, close() {} }),
        fetch: async (url) => {
            fetchLog.push(url);
            return { ok: false, status: 404, blob: async () => new Blob([]), arrayBuffer: async () => new ArrayBuffer(0) };
        },
        importScripts() {}
    };
    sandbox.self = sandbox;
    sandbox.postMessage = (msg) => posted.push(msg);

    loadScriptInSandbox('js/render-worker.js', sandbox);

    // Inject workspaceRoot + minimal gl/wasmModule mocks to exercise ensureWorkerImageForItem & fetchFontFileInWorker
    vm.runInNewContext(`
        workerWorkspaceRoot = 'C:/Users/84352/Desktop/Video';
        gl = { TEXTURE_2D: 3553, RGBA: 6408, UNSIGNED_BYTE: 5121, texImage2D() {} };
        wasmModule = { _wasm_render_alloc_texture: () => 1 };
    `, sandbox);

    // 2A. External D:/MyGame/Asset/ must NOT hijack to /Asset/
    const extUrl = vm.runInNewContext(`resolveWorkerMediaUrl('D:/MyGame/Asset/hero.png')`, sandbox);
    assert.strictEqual(extUrl, '/@fs/D:/MyGame/Asset/hero.png', 'Worker must preserve external D:/MyGame/Asset/ path');
    const wsUrl = vm.runInNewContext(`resolveWorkerMediaUrl('C:/Users/84352/Desktop/Video/Asset/image/cd.png')`, sandbox);
    assert.strictEqual(wsUrl, '/Asset/image/cd.png', 'Worker must map workspace Asset/ to /Asset/');

    // 2B. Missing image, mask, and font all emit RESOURCE_MISSING with exact kind and deduplicate retries!
    vm.runInNewContext(`
        ensureWorkerImageForItem({ src: 'D:/Gone/photo.png', type: 'image' }, 0);
        ensureWorkerImageForItem({ src: 'D:/Gone/mask.png', _resId: 77 }, -1);
        fetchFontFileInWorker('D:/Gone/MissingFont.ttf');
    `, sandbox);
    await new Promise((r) => setTimeout(r, 30));

    const missingMsgs = posted.filter(m => m.type === 'RESOURCE_MISSING');
    assert.strictEqual(missingMsgs.length, 3, `Expected 3 RESOURCE_MISSING events (image, mask, font), got ${missingMsgs.length}`);
    const kinds = new Set(missingMsgs.map(m => m.kind));
    assert.ok(kinds.has('image'), 'Must report kind=image');
    assert.ok(kinds.has('mask'), 'Must report kind=mask');
    assert.ok(kinds.has('font'), 'Must report kind=font');

    // Re-triggering same missing URLs must perform ZERO extra fetches
    const fetchesBeforeRetry = fetchLog.length;
    vm.runInNewContext(`
        ensureWorkerImageForItem({ src: 'D:/Gone/photo.png', type: 'image' }, 0);
        ensureWorkerImageForItem({ src: 'D:/Gone/mask.png', _resId: 77 }, -1);
        fetchFontFileInWorker('D:/Gone/MissingFont.ttf');
    `, sandbox);
    await new Promise((r) => setTimeout(r, 20));
    assert.strictEqual(fetchLog.length, fetchesBeforeRetry, 'Missing URLs across image/mask/font must not retry-spam');

    console.log('PASS: RenderWorker kind-agnostic missing resources (image, mask, font) + external /Asset/ preservation');
}

// ---------------------------------------------------------------------------
// 3. Async JS -> C++ Pipeline Contract:
//    - T=0 __STOCKCUT_BOOT__.bootstrapPromise reuse (0 duplicate bootstrap HTTP)
//    - Zero O(N) JSON.parse in Worker when C++ ResReg owns demands & pathCount == 0
//    - Worker emits MISSING_EFFECTS immediately after C++ compile
//    - Multi-job concurrent Worker loader pool (saturates > POOL_SIZE jobs in flight)
// ---------------------------------------------------------------------------
async function testAsyncJsToCppPipeline() {
    // 3A. T=0 pre-flight bootstrapPromise reuse (0 extra fetch calls!)
    let bootFetchCount = 0;
    const bootSandbox = {
        console: { log() {}, warn() {}, error() {} },
        location: { protocol: 'http:', hostname: '127.0.0.1', href: 'http://127.0.0.1:8080/' },
        document: { baseURI: 'http://127.0.0.1:8080/', querySelector: () => null },
        __STOCKCUT_BOOT__: {
            version: '20261221_v1',
            bootstrapPromise: Promise.resolve({
                ok: true,
                status: 200,
                headers: { get: () => 'application/json' },
                json: async () => ({ anchor: { workspaceRoot: 'C:/Users/84352/Desktop/Video' }, activeProject: { name: 'Demo', timeline: [] } })
            })
        },
        fetch: async () => { bootFetchCount++; return { ok: false, status: 404, headers: { get: () => 'text/plain' } }; },
        URL, TextEncoder, TextDecoder, Map, Set, WeakSet, Uint8Array, Float64Array, Promise, setTimeout, clearTimeout
    };
    bootSandbox.window = bootSandbox;
    bootSandbox.globalThis = bootSandbox;
    bootSandbox.self = bootSandbox;
    loadScriptInSandbox('js/resource-system.js', bootSandbox);
    const bootData = await bootSandbox.StockCutDiskBridge.bootstrap();
    assert.ok(bootData && bootData.activeProject && bootData.activeProject.name === 'Demo', 'Must reuse T=0 pre-flight bootstrap payload');
    assert.strictEqual(bootFetchCount, 0, 'Must perform ZERO duplicate /@stockcut/bootstrap fetch when __STOCKCUT_BOOT__.bootstrapPromise exists');

    // 3B. Worker finalizeWorkerProjectLoad: 0 JSON.parse + HEAPU32 ResReg demand drain + MISSING_EFFECTS push + multi-job pool
    const posted = [];
    const loaderMessages = [];
    class MockLoaderWorker {
        constructor(url) { this.url = url; this.onmessage = null; this.onerror = null; }
        postMessage(msg) { loaderMessages.push({ worker: this, msg }); }
    }
    let jsonParseCalls = 0;
    const origParse = JSON.parse;
    const trackedJson = {
        parse(...args) { jsonParseCalls++; return origParse(...args); },
        stringify: JSON.stringify
    };

    const heapBuf = new ArrayBuffer(4096);
    const heapU8 = new Uint8Array(heapBuf);
    const heapU32 = new Uint32Array(heapBuf);
    // Write 6 image paths & 1 missing effect name into WASM heap
    const writeCstr = (offset, str) => {
        const b = new TextEncoder().encode(str);
        heapU8.set(b, offset);
        heapU8[offset + b.length] = 0;
        return offset;
    };
    const pathPtrs = [
        writeCstr(256, '/Asset/image/a.png'),
        writeCstr(320, '/Asset/image/b.png'),
        writeCstr(384, '/Asset/image/c.png'),
        writeCstr(448, '/Asset/image/d.png'),
        writeCstr(512, '/Asset/image/e.png'),
        writeCstr(576, '/Asset/image/f.png')
    ];
    const missingFxPtr = writeCstr(640, 'custom_burn');
    // Demand ring at byte offset 1024 (6 resourceIds: 101..106)
    const demandOffset = 1024;
    for (let i = 0; i < 6; i++) heapU32[(demandOffset >>> 2) + i] = 101 + i;
    let demandCount = 6;
    const dummyCompiledJsonPtr = writeCstr(1536, '[{"type":"image","src":"/Asset/image/a.png"}]');
    const dummyCompiledJsonLen = 45;

    const wSandbox = {
        self: null,
        console: { log() {}, warn() {}, error() {} },
        performance: { now: () => 1 },
        navigator: { hardwareConcurrency: 4 }, // POOL_SIZE = 2, MAX_JOBS_PER_WORKER = 4 -> capacity 8 concurrent!
        Worker: MockLoaderWorker,
        JSON: trackedJson,
        TextEncoder, TextDecoder,
        Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, Float64Array, DataView,
        Map, Set, Promise, setTimeout, clearTimeout,
        importScripts() {}
    };
    wSandbox.self = wSandbox;
    wSandbox.postMessage = (msg) => posted.push(msg);
    loadScriptInSandbox('js/render-worker.js', wSandbox);

    vm.runInNewContext(`
        gl = { TEXTURE_2D: 3553, RGBA: 6408, UNSIGNED_BYTE: 5121, texImage2D() {} };
        offscreenCanvas = { width: 1920, height: 1080, transferToImageBitmap() { return null; } };
        wasmReady = true;
        wasmModule = {
            HEAPU8: heapU8,
            HEAPU32: heapU32,
            _wasm_res_demand_count: () => demandCount,
            _wasm_res_demand_ptr: () => ${demandOffset},
            _wasm_res_demand_clear: () => { demandCount = 0; },
            _wasm_res_get_entry_path: (id) => pathPtrs[id - 101] || 0,
            _wasm_res_get_entry_media_type: () => 1,
            _wasm_res_commit_texture: () => {},
            _wasm_res_mark_absent: () => {},
            _wasm_render_alloc_texture: () => 7,
            _wasm_pos_get_path_count: () => 0,
            _wasm_fx_get_missing_count: () => 1,
            _wasm_fx_get_missing_name_ptr: () => ${missingFxPtr},
            _wasm_manager_get_compiled_items_json_ptr: () => ${dummyCompiledJsonPtr},
            _wasm_manager_get_compiled_items_json_length: () => ${dummyCompiledJsonLen}
        };
        finalizeWorkerProjectLoad(new TextEncoder().encode('<config></config><timeline></timeline>'), 1920, 1080, true, false, null);
    `, Object.assign(wSandbox, { heapU8, heapU32, pathPtrs, get demandCount() { return demandCount; }, set demandCount(v) { demandCount = v; } }));

    assert.strictEqual(jsonParseCalls, 0, `Worker must perform ZERO JSON.parse on project load when pathCount == 0 & Debug closed (got ${jsonParseCalls})`);
    assert.strictEqual(loaderMessages.length, 6, `Multi-job loader pool (2 workers x 4 jobs) must dispatch ALL 6 assets concurrently in 1 wave (got ${loaderMessages.length})`);
    const fxMsg = posted.find(m => m.type === 'MISSING_EFFECTS');
    assert.ok(fxMsg && Array.isArray(fxMsg.names) && fxMsg.names[0] === 'custom_burn', 'Worker must push MISSING_EFFECTS immediately after C++ compile');

    console.log('PASS: Async JS->C++ pipeline (T=0 bootstrap reuse, 0 Worker JSON.parse, 6-way concurrent loader pool, MISSING_EFFECTS push)');
}

async function testNonBlockingListsAndEditorInit() {
    // 1. Editor cold-start syncProjectTabsFromRam must NEVER recurse infinitely (regression for RangeError)
    const mkEl = () => ({
        value: '',
        className: '',
        innerHTML: '',
        textContent: '',
        scrollTop: 0,
        scrollLeft: 0,
        style: {},
        children: [],
        parentNode: null,
        closest: () => null,
        querySelector: () => null,
        querySelectorAll: () => [],
        appendChild(c) { this.children.push(c); c.parentNode = this; return c; },
        insertBefore(c) { this.children.push(c); c.parentNode = this; return c; },
        prepend(c) { this.children.unshift(c); c.parentNode = this; },
        after(c) { if (this.parentNode) this.parentNode.appendChild(c); },
        append(c) { this.appendChild(c); },
        remove() {},
        focus() {},
        classList: {
            _set: new Set(),
            remove(c) { this._set.delete(c); },
            add(c) { this._set.add(c); },
            contains(c) { return this._set.has(c); },
            toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); }
        },
        dataset: {},
        setAttribute() {},
        getAttribute: () => '',
        getBoundingClientRect: () => ({ width: 400, height: 400 }),
        addEventListener() {}
    });
    const editorHost = mkEl();
    const editorEl = mkEl();
    editorHost.appendChild(editorEl);
    const edSandbox = {
        window: null,
        self: null,
        console: { log() {}, warn() {}, error() {} },
        document: {
            readyState: 'complete',
            createElement: () => mkEl(),
            getElementById: () => null,
            querySelectorAll: () => [],
            dataset: {},
        setAttribute() {},
        getAttribute: () => '',
        getBoundingClientRect: () => ({ width: 400, height: 400 }),
        addEventListener() {}
        },
        requestAnimationFrame: () => 0,
        cancelAnimationFrame: () => {},
        HTMLTextAreaElement: { prototype: {} },
        getComputedStyle: () => ({ getPropertyValue: () => '', fontSize: '13px', lineHeight: '20px', paddingTop: '0px', paddingLeft: '0px', fontFamily: 'monospace' }),
        UI: { jsonEditor: editorEl },
        state: { config: {}, ram: { tabs: { config: '', timeline: '', style: '', script: '', shader: '' } } },
        setTimeout, clearTimeout,
        TextEncoder, TextDecoder, Uint8Array,
        Set, Map, Array, Object, JSON, Number, String, Boolean, RegExp, Math, Date, Promise
    };
    edSandbox.window = edSandbox;
    edSandbox.self = edSandbox;
    edSandbox.addEventListener = () => {};
    const edCtx = vm.createContext(edSandbox);
    vm.runInContext(fs.readFileSync(path.join(ROOT, 'js/editor.js'), 'utf8'), edCtx, { filename: 'js/editor.js' });
    const sampleTabs = {
        config: '<config aspect-ratio="16:9"></config>',
        timeline: '<timeline><text class="lyric" start="0" end="1000">Hello</text></timeline>',
        style: '.lyric { font-size: 64px; }',
        script: 'const x = 1;',
        shader: '// @effect demo'
    };
    // Mock WasmBridge.edit returning packed u32 IdeTokens + stats to verify live highlight unpacking & diagnostics
    const packedJsLine = new Uint32Array([
        (4) | (0 << 4) | (5 << 18),      // "const" -> KEYWORD (4), col=0, len=5
        (3) | (10 << 4) | (1 << 18)      // "1"     -> NUMBER (3),  col=10, len=1
    ]);
    edSandbox.WasmBridge = {
        isReady: () => true,
        edit: {
            setTab: () => ({ errCount: 0, errLine: 0, errCol: 0, errCode: 0, errMsg: '', linesRelexed: 1, totalLines: 1, dirtyTabMask: 0, tabRevision: 1 }),
            applyDelta: () => ({ errCount: 1, errLine: 2, errCol: 7, errCode: 6, errMsg: 'Unclosed brace', linesRelexed: 1, totalLines: 2, dirtyTabMask: 8, tabRevision: 2 }),
            getStats: () => ({ errCount: 0, errLine: 0, errCol: 0, errCode: 0, errMsg: '', linesRelexed: 1, totalLines: 1, dirtyTabMask: 0, tabRevision: 1 }),
            getLineTokens: (tabId, lineIdx) => (tabId === 3 && lineIdx === 0) ? packedJsLine : null
        }
    };
    edSandbox.syncProjectTabsFromRam(sampleTabs);
    assert.ok(editorEl.value.includes('Hello'), 'Editor must populate active timeline tab immediately without stack overflow');
    edSandbox.setCodeEditorTab('js');
    edSandbox.hydrateAllTabsIntoCxx();
    const hlLine = edSandbox.highlightSingleLineFromCxx('js', 0, 'const x = 1;');
    assert.ok(hlLine.includes('<span class="hl-bool">const</span>') && hlLine.includes('<span class="hl-number">1</span>'),
        `Packed Uint32Array IdeTokens must unpack into real highlight spans (got: ${hlLine})`);
    edSandbox.updateTabDiagFromStats('js', { errCount: 1, errLine: 2, errCol: 7, errCode: 6, errMsg: 'Unclosed brace' });
    const diagMsgJs = vm.runInContext('tabDiagMsg.js', edCtx);
    assert.ok(diagMsgJs.includes('main.js:2:7') && diagMsgJs.includes('Unclosed brace') && !diagMsgJs.includes('undefined'),
        `Diagnostics must use errLine/errCol/errMsg with zero undefined (got: ${diagMsgJs})`);
    edSandbox.setCodeEditorTab('style');
    assert.ok(editorEl.value.includes('.lyric'), 'Inactive Web-Native tab must switch cleanly without recursion');

    // 2. ResourceSystem.loadManifest must NEVER wait on slow IndexedDB Profile or User Vault
    const makeSubSandbox = (extra) => {
        const sb = {
            console: { log() {}, warn() {}, error() {} },
            location: { protocol: 'http:', hostname: '127.0.0.1', href: 'http://127.0.0.1:8080/' },
            document: { baseURI: 'http://127.0.0.1:8080/', querySelector: () => null },
            URL, TextEncoder, TextDecoder, Map, Set, WeakSet,
            Uint8Array, Uint16Array, Uint32Array, Int32Array, Float32Array, Float64Array, DataView,
            Promise, setTimeout, clearTimeout,
            addEventListener() {}, dispatchEvent() {},
            ...extra
        };
        sb.window = sb;
        sb.globalThis = sb;
        sb.self = sb;
        return sb;
    };
    const neverResolving = new Promise(() => {});
    const rsSandbox = makeSubSandbox({
        getProfileItem: () => neverResolving,
        getVaultEntries: () => neverResolving,
        fetch: async (url) => {
            if (String(url).includes('/@stockcut/bootstrap')) {
                return {
                    ok: true,
                    status: 200,
                    headers: { get: () => 'application/json' },
                    async json() {
                        return {
                            ok: true,
                            builtinManifest: {
                                video: [{ name: 'v1.mp4', path: '/Asset/video/v1.mp4' }],
                                image: [{ name: 'i1.png', path: '/Asset/image/i1.png' }],
                                audio: { Recommended: [{ name: 'a1.mp3', path: '/Asset/audio/a1.mp3' }] }
                            },
                            media: [],
                            audio: []
                        };
                    }
                };
            }
            return { ok: false, status: 404, headers: { get: () => 'text/plain' }, async json() { return {}; } };
        }
    });
    loadScriptInSandbox('js/resource-system.js', rsSandbox);
    const manifestData = await Promise.race([
        rsSandbox.ResourceSystem.loadManifest('Asset/manifest.json'),
        new Promise((_, reject) => setTimeout(() => reject(new Error('loadManifest blocked on IndexedDB!')), 500))
    ]);
    assert.ok(manifestData && Array.isArray(manifestData.video), 'loadManifest must resolve immediately without waiting for IndexedDB');
    assert.strictEqual(rsSandbox.ResourceSystem.list('video').length, 1);
    assert.strictEqual(rsSandbox.ResourceSystem.list('image').length, 1);
    assert.strictEqual(rsSandbox.ResourceSystem.list('audio').length, 1);

    // 3. WasmBridge.fxRegistry.preloadEffectNames uses effects/index.json as SSOT (0 hardcoded lists, 0 HEAD 404 fallbacks!)
    const bridgeSrc = fs.readFileSync(path.join(ROOT, 'js/wasm-bridge.js'), 'utf8');
    const verMatch = bridgeSrc.match(/ABI_BUILD_VERSION\s*=\s*['"]([^'"]+)['"]/);
    const bridgeVer = verMatch ? verMatch[1] : '20261221_v1';
    const fxFetches = [];
    const fxSandbox = makeSubSandbox({
        __STOCKCUT_BOOT__: {
            wasmUrl: `js/stockcut.wasm?v=${bridgeVer}`,
            wasmModulePromise: new Promise(() => {}),
            effectIndexPromise: Promise.resolve({
                ok: true,
                effects: { glow: { name: 'glow', format: 'zip', url: 'effects/glow.zip', defaults: [] } },
                aliases: {}
            })
        },
        fetch: async (url, opts) => {
            fxFetches.push({ url: String(url), method: (opts && opts.method) || 'GET' });
            if (String(url).includes('effects/glow.zip')) {
                return { ok: true, status: 200, async arrayBuffer() { return new Uint8Array([80, 75, 3, 4]).buffer; } };
            }
            return { ok: false, status: 404 };
        },
        CanvasCompositor: { WorkerPresenter: { registerZipEffect() {}, registerGlslEffect() {} } }
    });
    loadScriptInSandbox('js/wasm-bridge.js', fxSandbox);
    fxFetches.length = 0;
    await fxSandbox.WasmBridge.fxRegistry.preloadEffectNames(['intro', 'outro', 'zoom', 'bloom']);
    assert.strictEqual(fxFetches.length, 0, `Pure native built-in effects must trigger 0 HTTP requests (got ${JSON.stringify(fxFetches)})`);
    await fxSandbox.WasmBridge.fxRegistry.preloadEffectNames(['intro', 'outro', 'glow', 'nonexistent_custom']);
    assert.strictEqual(fxFetches.length, 1, `Authoritative index must only fetch known external glow.zip with 0 HEAD 404 probes (got ${JSON.stringify(fxFetches)})`);
    assert.ok(fxFetches[0].url.includes('effects/glow.zip'));

    console.log('PASS: Non-blocking list hydration + Editor zero-recursion init + 0 native-effect 404 probes');
}

(async () => {
    await testResourceSystemAndUI();
    await testWorkerKindAgnosticMissing();
    await testAsyncJsToCppPipeline();
    await testNonBlockingListsAndEditorInit();
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
