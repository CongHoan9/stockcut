'use strict';

// Exercise the real Worker source with deterministic fetch/decode completion.
// No browser, generated WASM, or network access is needed for this race test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { TextEncoder, TextDecoder } = require('node:util');
const source = fs.readFileSync(path.join(__dirname, '../js/render-worker.js'), 'utf8');
const settle = () => new Promise(resolve => setImmediate(resolve));

function deferred() {
    let resolve;
    const promise = new Promise(done => { resolve = done; });
    return { promise, resolve };
}

function harness() {
    const requests = [];
    const calls = { uploads: [], slots: [], resources: [], closed: [], messages: [] };
    const sandbox = {
        TextEncoder, TextDecoder, console,
        setTimeout, clearTimeout,
        self: { postMessage: message => calls.messages.push(message) },
        fetch: url => {
            const response = deferred();
            const decode = deferred();
            requests.push({ url, response, decode });
            return response.promise;
        },
        createImageBitmap: blob => blob.decode.promise,
        __calls: calls,
    };
    const context = vm.createContext(sandbox);
    vm.runInContext(source, context, { filename: 'render-worker.js' });
    vm.runInContext(`
        gl = {
            TEXTURE_2D: 1, RGBA: 2, UNSIGNED_BYTE: 3,
            texImage2D(...args) { __calls.uploads.push(args[5].name); }
        };
        wasmModule = {
            HEAPU8: new Uint8Array(2048),
            _wasm_render_alloc_texture: () => 7,
            _wasm_render_prepare_upload: () => {},
            _wasm_render_set_slot_texture: (slot, tex) => __calls.slots.push([slot, tex]),
            _wasm_render_set_resource_texture: (resource, tex) => __calls.resources.push([resource, tex]),
            _wasm_manager_get_project_source_ptr: () => 16,
            _wasm_manager_get_project_source_capacity: () => 1024,
            _wasm_manager_load_project: () => {},
            _wasm_render_reset_project_state: () => {},
            _wasm_clock_pause: () => {}
        };
        globalThis.testApi = {
            image: (src, slot) => ensureWorkerImageForItem({src}, slot),
            pending: () => workerImagePending.size,
            send: data => self.onmessage({data})
        };
    `, context);
    const api = sandbox.testApi;
    const beginDecode = async index => {
        const request = requests[index];
        request.response.resolve({ ok: true, blob: () => Promise.resolve({ decode: request.decode }) });
        await settle();
    };
    const finishDecode = async (index, name) => {
        requests[index].decode.resolve({ name, width: 10, height: 10, close: () => calls.closed.push(name) });
        await settle();
    };
    return { api, requests, calls, beginDecode, finishDecode };
}

async function main() {
    {
        const h = harness();
        h.api.image('/same.png', 1);
        h.api.image('/same.png', 2);
        assert.equal(h.requests.length, 1, 'same-project waiters share a request');
        await h.beginDecode(0);
        await h.finishDecode(0, 'current');
        assert.deepEqual(h.calls.uploads, ['current']);
        assert.deepEqual(h.calls.slots.map(v => v[0]), [1, 2]);
        assert.deepEqual(h.calls.closed, ['current']);
        assert.equal(h.api.pending(), 0);
    }
    {
        const h = harness();
        h.api.image('/removed.png', 1);
        await h.beginDecode(0);
        await h.api.send({ type: 'RESET_PROJECT' });
        await h.finishDecode(0, 'stale');
        assert.deepEqual(h.calls.uploads, [], 'reset prevents stale texture allocation/upload');
        assert.deepEqual(h.calls.slots, []);
        assert.deepEqual(h.calls.resources, []);
        assert.deepEqual(h.calls.closed, ['stale'], 'discarded decoded bitmap is closed');
        assert.equal(h.api.pending(), 0);
    }
    for (const replacement of [
        { type: 'RESET_PROJECT' },
        { type: 'SET_PROJECT_SOURCE', sourceText: '<timeline></timeline>' },
    ]) {
        const h = harness();
        h.api.image('/same.png', 1);
        await h.beginDecode(0);
        await h.api.send(replacement);
        h.api.image('/same.png', 3);
        await h.beginDecode(1);
        await h.finishDecode(0, 'old');
        assert.equal(h.api.pending(), 1, 'old finally must preserve replacement request');
        h.api.image('/same.png', 4);
        assert.equal(h.requests.length, 2, 'replacement request still deduplicates waiters');
        await h.finishDecode(1, 'new');
        assert.deepEqual(h.calls.uploads, ['new']);
        assert.deepEqual(h.calls.slots.map(v => v[0]), [3, 4], 'only new project slots receive texture');
        assert.deepEqual(h.calls.closed, ['old', 'new']);
        assert.equal(h.api.pending(), 0);
    }
    console.log('PASS: worker asset lifecycle (dedup, reset, replacement, stale completion cleanup)');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
