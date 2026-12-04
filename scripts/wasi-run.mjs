// Runs a wasm32-wasip1 binary under Node's WASI, as a cargo runner for the WebAssembly tests:
//
//   CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
//   RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const [, , file, ...args] = process.argv;
const wasi = new WASI({ version: 'preview1', args: [file, ...args], env: process.env, preopens: {} });
const wasm = await WebAssembly.compile(await readFile(file));
const imports = wasi.getImportObject ? wasi.getImportObject() : { wasi_snapshot_preview1: wasi.wasiImport };
const instance = await WebAssembly.instantiate(wasm, imports);
process.exitCode = wasi.start(instance);
