// Web Worker driving the mimi C API compiled to wasm (mimi.js / mimi.wasm).
// Runs off the main thread so the page stays responsive during inference.
/* global importScripts, createMimi */
importScripts('mimi.js');

const FRAME = 1920;
const CARD = 2048;
let M = null;   // Emscripten module
let ctx = 0;    // MimiContext*
let K = 0;      // codebooks

const lastError = () => M.UTF8ToString(M._mimi_last_error());

function malloc(bytes) {
  const p = M._malloc(bytes);
  if (!p) throw new Error(`wasm out of memory (${bytes} bytes)`);
  return p;
}

function copyIn(bytes) {
  const p = malloc(bytes.length);
  M.HEAPU8.set(bytes, p);
  return p;
}

// Streaming encode of `pcm` in `chunk`-sample pieces; returns Int32Array tokens.
function encodeAll(pcm, chunk, onFrames) {
  const maxFrames = Math.ceil(pcm.length / FRAME) + 1;
  const pIn = malloc(chunk * 4);
  const pTok = malloc(Math.ceil(chunk / FRAME + 1) * K * 4);
  const tokens = new Int32Array(maxFrames * K);
  let nf = 0;
  try {
    for (let pos = 0; pos < pcm.length; pos += chunk) {
      const piece = pcm.subarray(pos, Math.min(pos + chunk, pcm.length));
      M.HEAPF32.set(piece, pIn >> 2);
      const r = M._mimi_encode(ctx, pIn, piece.length, pTok);
      if (r < 0) throw new Error(`mimi_encode: ${lastError()} (${r})`);
      tokens.set(M.HEAP32.subarray(pTok >> 2, (pTok >> 2) + r * K), nf * K);
      nf += r;
      if (r && onFrames) onFrames(nf);
    }
    const r = M._mimi_encode_flush(ctx, pTok);
    if (r < 0) throw new Error(`mimi_encode_flush: ${lastError()} (${r})`);
    tokens.set(M.HEAP32.subarray(pTok >> 2, (pTok >> 2) + r * K), nf * K);
    nf += r;
  } finally {
    M._free(pIn);
    M._free(pTok);
  }
  return tokens.slice(0, nf * K);
}

// Decode one 80 ms frame at a time, as a receiver would.
function decodeAll(tokens, onFrames) {
  const frames = tokens.length / K;
  const pTok = malloc(K * 4);
  const pOut = malloc(FRAME * 4);
  const out = new Float32Array(frames * FRAME);
  try {
    for (let f = 0; f < frames; f++) {
      M.HEAP32.set(tokens.subarray(f * K, (f + 1) * K), pTok >> 2);
      const r = M._mimi_decode(ctx, pTok, 1, pOut);
      if (r !== FRAME) throw new Error(`mimi_decode: ${lastError()} (${r})`);
      out.set(M.HEAPF32.subarray(pOut >> 2, (pOut >> 2) + FRAME), f * FRAME);
      if (onFrames && (f % 10 === 9 || f === frames - 1)) onFrames(f + 1);
    }
  } finally {
    M._free(pTok);
    M._free(pOut);
  }
  return out;
}

const handlers = {
  async init({ enc, dec }) {
    const t0 = performance.now();
    if (!M) M = await createMimi();
    if (ctx) { M._mimi_destroy(ctx); ctx = 0; }
    const pE = copyIn(new Uint8Array(enc));
    const pD = copyIn(new Uint8Array(dec));
    ctx = M._mimi_create_from_memory(pE, enc.byteLength, pD, dec.byteLength);
    M._free(pE);
    M._free(pD);
    if (!ctx) throw new Error(`mimi_create_from_memory: ${lastError()}`);
    K = M._mimi_num_codebooks(ctx);
    return { result: { codebooks: K, loadMs: performance.now() - t0, heapMB: M.HEAPU8.length / 1048576 } };
  },

  roundtrip({ pcm, chunk }, progress) {
    M._mimi_reset(ctx);
    const total = Math.ceil(pcm.length / FRAME);
    let t0 = performance.now();
    const tokens = encodeAll(pcm, chunk, (n) => progress({ stage: 'encode', done: n, total }));
    const encMs = performance.now() - t0;
    t0 = performance.now();
    const out = decodeAll(tokens, (n) => progress({ stage: 'decode', done: n, total: tokens.length / K }));
    const decMs = performance.now() - t0;
    return { result: { tokens, out, encMs, decMs, codebooks: K }, transfer: [tokens.buffer, out.buffer] };
  },

  selftest({ pcm }) {
    const results = [];
    const check = (name, pass, detail = '') => results.push({ name, pass: !!pass, detail });
    const n = Math.min(pcm.length, 10 * 24000);
    const x = pcm.subarray(0, n);

    M._mimi_reset(ctx);
    const a = encodeAll(x, n);
    check('frame count', a.length / K === Math.ceil(n / FRAME), `${a.length / K} frames for ${n} samples`);
    check('token range', a.every((t) => t >= 0 && t < CARD));

    for (const chunk of [FRAME, 777, 480]) {
      M._mimi_reset(ctx);
      const b = encodeAll(x, chunk);
      let diff = 0;
      for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) diff++;
      check(`chunk ${chunk} == one call`, a.length === b.length && diff === 0, `${diff} mismatches`);
    }

    M._mimi_reset(ctx);
    const out = decodeAll(a);
    check('decode length', out.length === (a.length / K) * FRAME);
    check('decode finite', out.every(Number.isFinite));

    // error paths
    const pTok = malloc(K * 4);
    const pOut = malloc(FRAME * 4);
    const pIn = malloc(100 * 4);
    try {
      M.HEAP32.fill(0, pTok >> 2, (pTok >> 2) + K);
      M.HEAP32[pTok >> 2] = CARD;
      check('rejects out-of-range token', M._mimi_decode(ctx, pTok, 1, pOut) === -1, lastError());
      M._mimi_reset(ctx);
      M.HEAPF32.fill(0, pIn >> 2, (pIn >> 2) + 100);
      const r1 = M._mimi_encode(ctx, pIn, 100, pTok);
      const r2 = M._mimi_encode_flush(ctx, pTok);
      const r3 = M._mimi_encode_flush(ctx, pTok);
      check('partial frame buffered, flush pads', r1 === 0 && r2 === 1 && r3 === 0, `${r1}, ${r2}, ${r3}`);
    } finally {
      M._free(pTok); M._free(pOut); M._free(pIn);
    }
    M._mimi_reset(ctx);
    return { result: { results } };
  },
};

onmessage = async (e) => {
  const { id, cmd, args } = e.data;
  const progress = (p) => postMessage({ id, progress: p });
  try {
    const { result, transfer = [] } = await handlers[cmd](args, progress);
    postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
