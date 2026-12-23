#!/bin/sh
# Build ONNX Runtime as a WebAssembly static library (libonnxruntime_webassembly.a).
#
# Source: the official repository (github.com/microsoft/onnxruntime). By default
# the newest release tag is used; set ORT_VERSION (e.g. 1.32.0) to pin one.
# If GitHub can't be reached (the repo was briefly offline in Dec 2026), the
# script falls back to Debian's copy of the release
# (onnxruntime_<ver>+dfsg.orig.tar.xz, the complete upstream tree), which only
# exists for versions Debian packages. Third-party dependencies are downloaded
# by ONNX Runtime's CMake (cmake/deps.txt).
#
# Needs: python3, git, curl, xz, CMake >= 3.28, ~6 GB of disk, ~1 h on 8 cores.
# Usage: wasm/build_ort.sh [dest_dir]          (default: ~/ort-wasm, outside the repo)
#        ORT_VERSION=latest (default) or e.g. 1.32.0; ORT_SOURCE=debian forces the fallback
# Then:  wasm/build.sh <dest_dir>/onnxruntime
set -eu
VERSION=${ORT_VERSION:-latest}
REPO=https://github.com/microsoft/onnxruntime.git
if [ "$VERSION" = latest ]; then
  # Highest vX.Y.Z tag (release candidates have suffixes and are skipped).
  VERSION=$(git ls-remote --tags --refs "$REPO" 'v*' 2>/dev/null |
            sed -n 's|.*refs/tags/v\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)$|\1|p' | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)
  [ -n "$VERSION" ] || { echo "cannot list ONNX Runtime releases on GitHub; set ORT_VERSION" >&2; exit 1; }
fi
echo "ONNX Runtime $VERSION"
DEST=${1:-$HOME/ort-wasm}
SOURCE=${ORT_SOURCE:-github}

fetch_debian() {
  tarball=onnxruntime_${VERSION}+dfsg.orig.tar.xz
  url=https://deb.debian.org/debian/pool/main/o/onnxruntime/$tarball
  echo "fetching $url"
  curl -fL --retry 3 -o "$tarball" "$url" ||
    { echo "Debian has no source tarball for ONNX Runtime $VERSION" >&2; exit 1; }
  rm -rf onnxruntime
  mkdir onnxruntime
  tar xJf "$tarball" -C onnxruntime --strip-components=1
  rm "$tarball"
}

mkdir -p "$DEST"
cd "$DEST"
if [ -d onnxruntime ] && [ "$(cat onnxruntime/VERSION_NUMBER 2>/dev/null)" != "$VERSION" ]; then
  echo "$DEST/onnxruntime holds ONNX Runtime $(cat onnxruntime/VERSION_NUMBER 2>/dev/null || echo '?'), not $VERSION:" >&2
  echo "remove it or use another dest_dir" >&2
  exit 1
fi
if [ ! -d onnxruntime ]; then
  if [ "$SOURCE" = github ] && git clone --depth 1 --branch "v$VERSION" \
       "$REPO" onnxruntime; then
    # Only the emsdk submodule is needed for a wasm build.
    git -C onnxruntime submodule update --init --depth 1 cmake/external/emsdk ||
      git -C onnxruntime submodule update --init cmake/external/emsdk
  else
    echo "GitHub clone unavailable, using Debian's source tarball" >&2
    fetch_debian
  fi
fi
cd onnxruntime

# The wasm build drives Emscripten from cmake/external/emsdk (a submodule).
if [ ! -x cmake/external/emsdk/emsdk ]; then
  rm -rf cmake/external/emsdk
  git clone --depth 1 https://github.com/emscripten-core/emsdk.git cmake/external/emsdk
fi

./build.sh --config Release --build_wasm_static_lib --skip_tests \
  --disable_wasm_exception_catching --disable_rtti --parallel \
  --skip_submodule_sync --allow_running_as_root

ls -la build/Linux/Release/libonnxruntime_webassembly.a
echo "Next: wasm/build.sh $(pwd)"
