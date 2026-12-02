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

(async () => {
    await testResourceSystemAndUI();
    await testWorkerKindAgnosticMissing();
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
