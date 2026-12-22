'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const runtimePath = process.env.STOCKCUT_RUNTIME || '../native/.build/staged/stockcut.js';
const createModule = require(path.resolve(__dirname, runtimePath));
const stockcutAbi = require('../js/native-abi.js');

async function verifyInstance(mod, expectedArchId) {
    const abi = stockcutAbi.bind(mod);
    assert.equal(abi.apiVersion, 2);
    assert.equal(abi.limits.defaultStageW, 1920);
    assert.equal(abi.layouts.Telemetry.size, 192);
    assert.equal(typeof mod._wasm_get_engine_contract_ptr, 'undefined');
    assert.equal(typeof mod._wasm_get_engine_contract_size, 'undefined');

    // Phase 0: Compile-time target arch ID & 1-shot HW capability bitmask
    assert.equal(typeof mod._wasm_render_get_arch_id, 'function');
    assert.equal(typeof mod._wasm_render_set_hw_caps, 'function');
    assert.equal(typeof mod._wasm_render_get_hw_caps, 'function');
    if (expectedArchId !== null) {
        assert.equal(mod._wasm_render_get_arch_id() >>> 0, expectedArchId);
    }
    mod._wasm_render_set_hw_caps(0x55);
    assert.equal(mod._wasm_render_get_hw_caps() >>> 0, 0x55);
    mod._wasm_render_set_hw_caps(0);
    assert.equal(mod._wasm_render_get_hw_caps() >>> 0, 0);

    // Phase 2C/2D: Planar video & compressed texture array slice exports + cap gate
    assert.equal(typeof mod._wasm_render_register_planar_video, 'function');
    assert.equal(typeof mod._wasm_render_upload_compressed_slice, 'function');
    assert.equal(mod._wasm_render_register_planar_video(0, 0, 1920, 1080, 0), 0);
    // Must reject compressed slice when hwCapsMask == 0 (no GL context / missing extension)
    assert.equal(mod._wasm_render_upload_compressed_slice(1, 0x93B0, 256, 256, 1, 0, 0), 0);

    // Phase 4: Strict Export Gate toggle (disables Mobile LMR & Temporal Reprojection)
    assert.equal(typeof mod._wasm_render_set_export_mode, 'function');
    assert.equal(typeof mod._wasm_render_get_export_mode, 'function');
    assert.equal(mod._wasm_render_get_export_mode(), 0);
    mod._wasm_render_set_export_mode(1);
    assert.equal(mod._wasm_render_get_export_mode(), 1);
    mod._wasm_render_set_export_mode(0);
    assert.equal(mod._wasm_render_get_export_mode(), 0);
}

async function main() {
    const defaultMod = await createModule({ noInitialRun: true });
    await verifyInstance(defaultMod, process.env.STOCKCUT_RUNTIME ? null : 0);

    // When both published dual-arch bundles exist, verify desktop(0) AND mobile(1) contracts together
    const desktopJs = path.resolve(__dirname, '../js/stockcut_desktop.js');
    const mobileJs  = path.resolve(__dirname, '../js/stockcut_mobile.js');
    if (!process.env.STOCKCUT_RUNTIME && fs.existsSync(desktopJs) && fs.existsSync(mobileJs)) {
        const desktopMod = await require(desktopJs)({ noInitialRun: true });
        const mobileMod  = await require(mobileJs)({ noInitialRun: true });
        await verifyInstance(desktopMod, 0);
        await verifyInstance(mobileMod, 1);

        // Verify desktop binary does NOT contain Mobile-only LMR/Reprojection shader symbols
        const desktopWasm = fs.readFileSync(path.resolve(__dirname, '../js/stockcut_desktop.wasm'));
        const mobileWasm  = fs.readFileSync(path.resolve(__dirname, '../js/stockcut_mobile.wasm'));
        assert.equal(desktopWasm.includes(Buffer.from('u_guideTex')), false, 'DESKTOP WASM must have 0 bytes of Mobile bilateral upsample shader');
        assert.equal(desktopWasm.includes(Buffer.from('u_invTrans')), false, 'DESKTOP WASM must have 0 bytes of Mobile temporal reprojection shader');
        assert.equal(mobileWasm.includes(Buffer.from('u_guideTex')), true, 'MOBILE WASM must include Mobile bilateral upsample shader');
        assert.equal(mobileWasm.includes(Buffer.from('u_invTrans')), true, 'MOBILE WASM must include Mobile temporal reprojection shader');
    }

    console.log('PASS: WASM ABI v2 + Dual-Arch (Desktop/Mobile) Phase 0-4 contracts verified');
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});