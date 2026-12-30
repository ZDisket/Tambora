#!/bin/sh
# NVIDIA's NRD for macOS (docs/BUILDING.md): both libraries that src/render/denoise_nrd.cpp loads, with SPIR-V shaders only, and the licence text that has to go with them.
# build_nrd.sh [FOLDER]: writes FOLDER/mac, for tools/package.py --nrd FOLDER. Needs CMake 3.30, Ninja, git, and dxc of the Vulkan SDK on the PATH or in DXC
set -e; d=${1:-$(dirname "$0")/../../../tools/nrd}; mkdir -p "$d"; d=$(cd "$d" && pwd); dxc=${DXC:-$(command -v dxc || true)}
[ -x "$dxc" ] || { echo "dxc not found: put the bin folder of the Vulkan SDK on the PATH" >&2; exit 1; }
c=ea22fc325b56c5016cfe0e3b443a038af564557c # 4.18.1, the version of the headers in third_party/nrd, has no tag
[ -d "$d/src" ] || { git init -q "$d/src"; git -C "$d/src" fetch -q --depth 1 https://github.com/NVIDIA-RTX/NRD.git $c; git -C "$d/src" -c advice.detachedHead=false checkout -q FETCH_HEAD; }
mkdir -p "$d/mac"; cp "$d/src/LICENSE.txt" "$d/mac/"
for v in "" -noquads; do # one after the other: NRD writes its settings into its own source folder
  q=ON; [ -z "$v" ] || q=OFF
  cmake -S "$d/src" -B "$d/build$v" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0 -DNRD_SUPPORTS_QUAD_INTRINSICS=$q -DNRD_NORMAL_ENCODING=2 -DNRD_ROUGHNESS_ENCODING=1 \
    -DSHADERMAKE_DXC_VK_PATH="$dxc" -DNRD_SHADERS_PATH="$d/build$v/shaders" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$d/build$v/out" -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$d/build$v/out" >/dev/null
  cmake --build "$d/build$v" --target NRD ${JOBS:+-j "$JOBS"} >/dev/null
  cp "$d/build$v/out/libNRD.dylib" "$d/mac/libNRD$v.dylib"; install_name_tool -id "@rpath/libNRD$v.dylib" "$d/mac/libNRD$v.dylib"; codesign -f -s - "$d/mac/libNRD$v.dylib" 2>/dev/null
done
ls -l "$d/mac"
