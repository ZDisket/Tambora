# Building Tambora

Most people do not need this: ready-made zips are on the [download page](https://github.com/ZDisket/Tambora/releases/latest).

## Linux

You need CMake 3.24, Ninja, a C++20 compiler, Python 3, git, Blender 5.3, and the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 1.4.370.0.

```sh
git clone https://github.com/ZDisket/Tambora
cd Tambora
sh tools/shaderbuild/get_shadercomp.sh      # fetches the shader compiler sources into ../tools
cmake -B build -G Ninja -DTAMBORA_SDK=/path/to/vulkansdk/1.4.370.0/x86_64
ninja -C build
python3 tools/package.py --lib build/tambora.so --blender /path/to/blender
```

This writes `dist/tambora.zip`. Install it as the [README](../README.md#install) describes.

## macOS (experimental)

macOS has no Vulkan of its own. Tambora runs there on [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html), Mesa's Vulkan driver on top of Metal 4: Apple silicon and macOS 26 or newer.
You need the Xcode command line tools, CMake 3.24, Ninja, Python 3, Blender 5.3 and the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 1.4.370.0.

```sh
sh tools/shaderbuild/get_shadercomp.sh
brew install llvm libclc spirv-llvm-translator pkgconf ninja
sh tools/macos/build_kosmickrisp.sh /path/to/vulkansdk/1.4.370.0/macOS      # the driver, into ../tools/kosmickrisp/out
cmake -B build -G Ninja -DTAMBORA_SDK=/path/to/vulkansdk/1.4.370.0/macOS
ninja -C build
python3 tools/package.py --lib build/tambora.dylib --vulkan ../tools/kosmickrisp/out --blender /Applications/Blender.app/Contents/MacOS/Blender
```

`--vulkan` puts the driver into the zip, beside the library. To try another one, set `TAMBORA_VULKAN` to its file.

**Why an own build of the driver?** Released versions have no ray queries yet: they are a [draft in Mesa](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/43303). The script builds that draft with three small changes, explained at the top of `tools/macos/kosmickrisp.patch`. Tambora also runs on the driver of the Vulkan SDK, but then every quality renders as **Raster**.

## Open Image Denoise 3

The denoiser of the 3D view and of animations comes from [its own project](https://github.com/ZDisket/oidn3-vulkan). Without it, Tambora uses simpler ones.
The easiest way to get it is from a ready-made zip: copy its folder `lib/oidn3` beside your `tambora.so`. You can also point the variable `TAMBORA_OIDN3` at `libOpenImageDenoise3.so`.
On macOS, `sh tools/macos/build_oidn3.sh` fetches and builds it into `../tools/oidn3`; add `--oidn3 ../tools/oidn3` to the call of `tools/package.py`.

## NRD

Cards without fast cooperative matrices use NVIDIA's [NRD](https://github.com/NVIDIA-RTX/NRD) 4.18 in the 3D view and in Preview Animation. It is a separate library, `libNRD.so`, `NRD.dll` or `libNRD.dylib`, beside Tambora's own, and a second build of it, `libNRD-noquads.so`, `NRD-noquads.dll` or `libNRD-noquads.dylib` (`NRD_SUPPORTS_QUAD_INTRINSICS=OFF`), for drivers without `VK_KHR_compute_shader_derivatives`; the ready-made zips have both. Without it, a simple built-in filter takes over.
On macOS, `sh tools/macos/build_nrd.sh` fetches and builds both into `../tools/nrd/mac`; add `--nrd ../tools/nrd` to the call of `tools/package.py`. KosmicKrisp uses the `-noquads` one.

## Windows

The Windows library is cross-compiled on Linux with MinGW-w64, see `cmake/`.
