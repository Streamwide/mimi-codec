#!/bin/sh
# Build the browser module (wasm/mimi.js + wasm/mimi.wasm) for wasm/index.html.
#
# Needs ONNX Runtime built as a wasm static library: run wasm/build_ort.sh first.
# The Emscripten SDK it installed is reused, so both are built with the same compiler.
#
# Usage: wasm/build.sh /path/to/onnxruntime
#        (the tree built by build_ort.sh; or set ORT_INCLUDE_DIR and ORT_WASM_LIB)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
ORT_SRC=${1:-}
ORT_INCLUDE_DIR=${ORT_INCLUDE_DIR:-$ORT_SRC/include/onnxruntime/core/session}
ORT_WASM_LIB=${ORT_WASM_LIB:-$ORT_SRC/build/Linux/Release/libonnxruntime_webassembly.a}

[ -f "$ORT_INCLUDE_DIR/onnxruntime_c_api.h" ] || { echo "no onnxruntime_c_api.h in $ORT_INCLUDE_DIR" >&2; exit 1; }
[ -f "$ORT_WASM_LIB" ] || { echo "no $ORT_WASM_LIB (build ORT with --build_wasm_static_lib)" >&2; exit 1; }

# The library must be linked with the same Emscripten that compiled ONNX Runtime:
# a different one ships a different libc++ (e.g. "undefined symbol: std::__2::align").
ORT_EMSDK=${ORT_SRC:+$(cd "$ORT_SRC" 2>/dev/null && pwd)/cmake/external/emsdk}
if [ -n "$ORT_EMSDK" ] && [ -f "$ORT_EMSDK/emsdk_env.sh" ]; then
  # Under a POSIX sh, emsdk_env.sh can only locate itself from the current directory.
  OLDPWD_=$(pwd)
  cd "$ORT_EMSDK"
  EMSDK_QUIET=1 . ./emsdk_env.sh
  cd "$OLDPWD_"
  case "$(command -v emcc || true)" in
    "$ORT_EMSDK"/*) ;;
    *) echo "error: emcc is $(command -v emcc || echo missing), not the Emscripten in $ORT_EMSDK" >&2
       echo "       that built ONNX Runtime. Run: cd $ORT_EMSDK && . ./emsdk_env.sh" >&2
       exit 1 ;;
  esac
  echo "using $(emcc --version | head -1) from $ORT_EMSDK"
else
  echo "warning: no Emscripten SDK next to ONNX Runtime; using $(command -v emcc || echo none)." >&2
  echo "         It must be the exact version ONNX Runtime was built with." >&2
fi
command -v emcmake >/dev/null || { echo "emcmake not found: source emsdk_env.sh first" >&2; exit 1; }

# Start from a clean tree: CMake keeps the compiler of the first configure.
rm -rf "$ROOT/build-wasm"
emcmake cmake -S "$ROOT" -B "$ROOT/build-wasm" -DCMAKE_BUILD_TYPE=Release -DMIMI_BUILD_TOOLS=OFF \
  -DONNXRUNTIME_INCLUDE_DIR="$ORT_INCLUDE_DIR" -DONNXRUNTIME_LIBRARY="$ORT_WASM_LIB"
cmake --build "$ROOT/build-wasm" --target mimi_web -j
cp "$ROOT/build-wasm/mimi.js" "$ROOT/build-wasm/mimi.wasm" "$HERE/"
echo
echo "Done. Serve the repository root and open the page:"
echo "  cd $ROOT && python3 -m http.server 8000"
echo "  http://localhost:8000/wasm/"
