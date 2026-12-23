# mimi — portable C API for the Kyutai Mimi codec

One C header (`include/mimi.h`) and one source file (`src/mimi_ort.c`), on top of
the ONNX Runtime C API. The same code builds for Linux, Android, iOS and WebAssembly.

```c
MimiContext *ctx = mimi_create("models");            /* or mimi_create_from_memory() */
int K = mimi_num_codebooks(ctx);                      /* 8 */

int32_t tok[MIMI_ENCODE_MAX_FRAMES(480) * 8];
int n = mimi_encode(ctx, pcm, 480, tok);              /* any chunk size; returns frames ready */

float out[MIMI_FRAME_SIZE];
mimi_decode(ctx, tok, 1, out);                        /* 1 frame = 80 ms = 1920 samples */

mimi_destroy(ctx);
```

* 24 kHz mono float PCM; 12.5 frames/s; tokens `[frame][codebook]`, values 0..2047.
  With 8 codebooks that is 8 × 11 bits × 12.5 = 1.1 kbit/s.
* Streaming and stateful. Partial frames are buffered. `mimi_encode_flush()`
  zero-pads the tail, and `mimi_reset()` starts a new stream.
* Output does not depend on how you split the input: one call, 20 ms chunks or
  frame by frame give identical tokens (checked by the test).
* Encoder and decoder states are independent. You can encode on one thread and
  decode on another. If you only send or only receive, ship just one of the two
  `.onnx` files to halve memory use.
* Errors are negative return codes (`MIMI_ERR_*`) plus `mimi_last_error()`,
  which is per thread.

## Model

`scripts/fetch_models.sh [variant] [dir]` downloads the streaming ONNX export
[`BMekiker/mimi-onnx-streaming`](https://huggingface.co/BMekiker/mimi-onnx-streaming)
(CC-BY-4.0, from `kyutai/mimi`). The default variant is `streaming-8cb-fp16`:
encoder 125 MB and decoder 97 MB on disk, computed in fp32. The 16-codebook
variants also work, because codebook count and state shapes are read from the model.

That export grows its transformer KV cache forever. It also stores keys already
rotated by RoPE at absolute positions. The wrapper keeps un-rotated keys,
limits the cache to Mimi's 250-token window (10 s) and re-applies RoPE before
each run. This is exact sliding-window attention, so memory and CPU stay
constant on streams of any length. The rotation convention (HF `rotate_half`,
θ = 10000) was checked against the model to within 1e-6.

## Building

You need ONNX Runtime ≥ 1.16. On Linux, CMake uses the system package by
default: it tries the `onnxruntime::onnxruntime` CMake config first, then
pkg-config `libonnxruntime`. For cross builds, or a vendor copy, set
`ONNXRUNTIME_ROOT`, or `ONNXRUNTIME_INCLUDE_DIR` + `ONNXRUNTIME_LIBRARY`.
Setting either one turns off the system lookup.
Set `MIMI_NUM_THREADS` in the environment to cap intra-op threads (native only).

### Linux

```sh
sudo apt install libonnxruntime-dev     # Debian 13+ / recent Ubuntu
# (libonnx-dev is the ONNX *model format* library; it cannot run models)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
scripts/fetch_models.sh
./build/mimi_test models
./build/mimi_cli models roundtrip samples/jfk_24k.wav out.wav   # also: encode / decode (see samples/)
```

### Android

Unzip `com.microsoft.onnxruntime:onnxruntime-android` (the AAR from Maven
Central). It contains `headers/` and `jni/<abi>/libonnxruntime.so`, and CMake
finds both. In a Gradle module you can also depend on the AAR and set
`ONNXRUNTIME_ROOT` from `externalNativeBuild`.

```sh
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DONNXRUNTIME_ROOT=/path/to/unzipped-aar -DBUILD_SHARED_LIBS=ON
cmake --build build-android
```

Package `libonnxruntime.so` next to `libmimi.so`. For models in `assets/`, read
them with `AAssetManager` and call `mimi_create_from_memory()`, or copy them to
`filesDir` once and call `mimi_create()`. A JNI wrapper is a few lines per
function and isn't included.

### iOS

Simplest route: add `pod 'onnxruntime-c'` and put `include/mimi.h` and
`src/mimi_ort.c` in your target. The source accepts both
`<onnxruntime_c_api.h>` and the pod's `<onnxruntime/onnxruntime_c_api.h>`.
Put the two `.onnx` files in the bundle and pass their directory
(`Bundle.main.resourcePath`) to `mimi_create()`. Swift can call the C API
through a bridging header.

### WebAssembly (Emscripten)

ONNX Runtime has no prebuilt C library for wasm, so build the static one once.
`wasm/build_ort.sh` clones the latest release of `github.com/microsoft/onnxruntime`
(1.32.0 as of December 2026; pin one with `ORT_VERSION=1.32.0`), along with its
pinned Emscripten SDK (4.0.23 for 1.32.0), then runs ONNX Runtime's own wasm
build. If GitHub is unreachable, it falls back to Debian's copy of the release
(`onnxruntime_<ver>+dfsg.orig.tar.xz`). That copy exists only for versions
Debian packages (up to 1.27.1 today). `ORT_SOURCE=debian` forces the fallback.
You need CMake ≥ 3.28, about 6 GB of disk and about an hour:

```sh
wasm/build_ort.sh ~/ort-wasm      # -> ~/ort-wasm/onnxruntime/build/Linux/Release/libonnxruntime_webassembly.a
wasm/build.sh ~/ort-wasm/onnxruntime
```

`wasm/build.sh` reuses that Emscripten SDK and produces `wasm/mimi.js` and
`wasm/mimi.wasm`. To build by hand instead:

```sh
emcmake cmake -S . -B build-wasm \
  -DONNXRUNTIME_INCLUDE_DIR=/path/to/onnxruntime/include/onnxruntime/core/session \
  -DONNXRUNTIME_LIBRARY=/path/to/libonnxruntime_webassembly.a
cmake --build build-wasm
```

Link your module with `-sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB`. Export
`_mimi_*`, `_malloc` and `_free`. In the browser, `fetch()` the two models and
pass the bytes to `mimi_create_from_memory()`:

```js
const enc = new Uint8Array(await (await fetch('encoder_model.onnx')).arrayBuffer());
const dec = new Uint8Array(await (await fetch('decoder_model.onnx')).arrayBuffer());
const pE = Module._malloc(enc.length); Module.HEAPU8.set(enc, pE);
const pD = Module._malloc(dec.length); Module.HEAPU8.set(dec, pD);
const ctx = Module._mimi_create_from_memory(pE, enc.length, pD, dec.length);
Module._free(pE); Module._free(pD);
```

Wasm runs single-threaded. Run the codec in a Web Worker or AudioWorklet so it
never blocks the UI.

#### Test page

`wasm/index.html` loads the models and takes the JFK sample, an audio file or
5 s from the microphone. It runs a streaming encode and then decodes one 80 ms
packet at a time. It shows bitrate and speed, plays the original and decoded
audio side by side, and can download the result as `.wav` or `.mimi`. A
self-test button checks that tokens don't depend on chunking, along with
flush and error handling. `wasm/worker.js` shows how to call the C API from
JavaScript.

```sh
wasm/build_ort.sh ~/ort-wasm && wasm/build.sh ~/ort-wasm/onnxruntime   # once, ~1 h
scripts/fetch_models.sh                # if not done yet
python3 -m http.server 8000            # from the repository root
# open http://localhost:8000/wasm/
```

## Status

| Platform | State |
|---|---|
| Linux x86-64 | built and tested with ORT 1.32.0 (latest) and 1.20.1 (`ONNXRUNTIME_ROOT`): `mimi_test` passes, real speech round-trips. Compiles against Debian 13 `libonnxruntime-dev` 1.21 (not run here: needs glibc 2.38) |
| Android | CMake package lookup checked against the 1.20.0 AAR; not compiled (no NDK here) |
| iOS | not compiled (no Xcode here) |
| WebAssembly | `wasm/build_ort.sh` built the ONNX Runtime 1.27.1 wasm lib on a user machine; 1.32.0 not built yet. `mimi_web` link not yet confirmed. Test page JS checked against a mock module |

Speed on the 8-core Linux test machine with ORT 1.32.0: encode 7.2× real time,
decode in 80 ms packets 7.1× real time (1.20.1: 6× and 3.8×). Check this on the slowest phone you target. A
single-threaded wasm build will be slower.
