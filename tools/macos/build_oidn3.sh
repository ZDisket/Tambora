#!/bin/sh
# Open Image Denoise 3 with its Vulkan backend for macOS (docs/BUILDING.md): the three libraries and the network of the 3D view that src/render/denoise_oidn3.cpp loads, with the licence texts that have to go with them.
# build_oidn3.sh [FOLDER]: writes FOLDER/mac, for tools/package.py --oidn3 FOLDER. Needs CMake, Ninja, Python 3 and git; its shaders come compiled
set -e; d=${1:-$(dirname "$0")/../../../tools/oidn3}; mkdir -p "$d"; d=$(cd "$d" && pwd)
c=3b14ebc78fcdcc1868d96edeb2a87dd73e4e045a
[ -d "$d/src" ] || { git init -q "$d/src"; git -C "$d/src" fetch -q --depth 1 https://github.com/ZDisket/oidn3-vulkan.git $c; git -C "$d/src" -c advice.detachedHead=false checkout -q FETCH_HEAD; }
# Names of their own, because Blender has version 2 loaded ; the libraries look for each other in their own folder
cmake -S "$d/src" -B "$d/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0 -DOIDN_LIBRARY_NAME=OpenImageDenoise3 -DOIDN_LIBRARY_VERSIONED=OFF -DOIDN_APPS=OFF \
  -DCMAKE_SKIP_BUILD_RPATH=ON -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,@loader_path >/dev/null
cmake --build "$d/build" ${JOBS:+-j "$JOBS"} >/dev/null
mkdir -p "$d/mac"; for l in "" _core _device_vulkan; do cp "$d/build/libOpenImageDenoise3$l.dylib" "$d/mac/"; done
cp "$d/src/weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_game_i8.tza" "$d/mac/oidn3_game_c5d.tza"
cp "$d/src/LICENSE.txt" "$d/src/third-party-programs.txt" "$d/"; cp "$d/src/NOTICE.md" "$d/NOTICE.txt"
ls -l "$d/mac"
