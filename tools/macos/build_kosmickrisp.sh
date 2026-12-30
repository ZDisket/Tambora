#!/bin/sh
# KosmicKrisp with ray queries for macOS: Mesa's Vulkan driver on top of Metal, at the commit of merge request 43303 (https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/43303) with kosmickrisp.patch.
# build_kosmickrisp.sh SDK [FOLDER]: SDK is the macOS folder of the Vulkan SDK (static SPIRV-Tools). FOLDER/out is what tools/package.py --vulkan takes.
# Needs: brew install llvm libclc spirv-llvm-translator pkgconf ninja, and python3 with venv (PYTHON names another one).
set -e; here=$(cd "$(dirname "$0")" && pwd); sdk=$(cd "${1:?folder of the Vulkan SDK, .../macOS}" && pwd); d=${2:-$here/../../../tools/kosmickrisp}; mkdir -p "$d"; d=$(cd "$d" && pwd); commit=d872f93cbdef14ae12c523c280a48ce38dd2b4ca
if [ ! -d "$d/mesa/.git" ]; then git init -q "$d/mesa"; git -C "$d/mesa" fetch -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git $commit; git -C "$d/mesa" -c advice.detachedHead=false checkout -q FETCH_HEAD; git -C "$d/mesa" apply "$here/kosmickrisp.patch"; fi
[ -x "$d/venv/bin/meson" ] || { "${PYTHON:-python3}" -m venv --clear "$d/venv"; "$d/venv/bin/pip" install -q meson mako packaging pyyaml; }
mkdir -p "$d/pc"; for f in SPIRV-Tools SPIRV-Tools-shared; do sed "s#^prefix=.*#prefix=$sdk#" "$sdk/lib/pkgconfig/$f.pc" > "$d/pc/$f.pc"; done
export PATH="$d/venv/bin:$(brew --prefix llvm)/bin:$PATH" PKG_CONFIG_PATH="${PKG_CONFIG_PATH:-}:$d/pc:$(brew --prefix libclc)/share/pkgconfig:$(brew --prefix spirv-llvm-translator)/lib/pkgconfig"
[ -f "$d/build/build.ninja" ] || meson setup "$d/build" "$d/mesa" --buildtype=release -Dplatforms=macos -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false -Dzstd=disabled --prefer-static
ninja -C "$d/build" src/kosmickrisp/vulkan/libvulkan_kosmickrisp.dylib
rm -rf "$d/out"; mkdir "$d/out"; cp "$d/build/src/kosmickrisp/vulkan/libvulkan_kosmickrisp.dylib" "$d/out"; cp "$d/mesa/licenses/MIT" "$d/out/Mesa-MIT.txt"; cp "$d/mesa/docs/license.rst" "$d/out/Mesa-license.txt"
install_name_tool -id @rpath/libvulkan_kosmickrisp.dylib "$d/out/libvulkan_kosmickrisp.dylib" 2>/dev/null; codesign -f -s - "$d/out/libvulkan_kosmickrisp.dylib"; otool -L "$d/out/libvulkan_kosmickrisp.dylib"; echo "$d/out"
