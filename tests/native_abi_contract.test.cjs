'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const runtimePath = process.env.STOCKCUT_RUNTIME || '../native/.build/staged/stockcut.js';
const createModule = require(path.resolve(__dirname, runtimePath));
const stockcutAbi = require('../js/native-abi.js');

async function main() {
    const module = await createModule({ noInitialRun: true });
    const abi = stockcutAbi.bind(module);

    assert.equal(abi.apiVersion, 2);
    assert.equal(abi.limits.defaultStageW, 1920);
    assert.equal(abi.layouts.Telemetry.size, 192);
    assert.equal(typeof module._wasm_get_engine_contract_ptr, 'undefined');
    assert.equal(typeof module._wasm_get_engine_contract_size, 'undefined');

    console.log('PASS: WASM ABI v2 contract and layouts bind without legacy exports');
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});