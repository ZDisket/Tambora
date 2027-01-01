# Optional Windows Vulkan provider for DLSS

Tambora builds and runs without this provider. The regular Blender extension
does not include the provider or the NVIDIA SDK. Super Resolution and Ray
Reconstruction are opt-in. Viewport motion interpolation runs independently.

## Building

The provider uses the [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS/tree/9981c6350dc58c0ce21f024fd65e31e851c31689).
Review its [license](https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/LICENSE.txt)
before building or distributing it. Use Visual Studio with the x64 C++ tools
and the Windows SDK.

1. Copy the SDK headers from `include/` and the x64 static library
   `lib/Windows_x86_64/x64/nvsdk_ngx_s.lib` into this directory.
2. Create a local `project_id.h` that defines `TB_NGX_PROJECT_ID` as a quoted,
   stable project GUID for your application. Use the same ID when building the
   probe and the provider. The local header and SDK files are ignored by Git.
3. Run `build_provider.cmd`. It uses the Vulkan headers from this repository.
   Set `VULKAN_INCLUDE` to override the include directory.
4. For a local test, place the resulting `tb_ngx6.dll` and the SDK release
   runtimes `nvngx_dlss.dll` and `nvngx_dlssd.dll` from
   `lib/Windows_x86_64/rel/` with the NVIDIA license in
   `%LOCALAPPDATA%\Tambora\DLSS\5.3\`. The latter runtime is for Ray
   Reconstruction. The provider uses `%LOCALAPPDATA%\Tambora_NGX` for NGX data.

Run `build_provider.cmd probe` to build the optional extension query tool.
From the runtime directory, run `ngx_probe.exe` for Super Resolution and
`ngx_probe.exe rr` for Ray Reconstruction. The probe enumerates required
Vulkan extensions and does not run inference.

## Image contract

The host owns the Vulkan device, images and command buffer. Image layout is
`GENERAL`. All slots use the internal render size except output slot 3.

| Slot | Format | Contents |
|---|---|---|
| 0 | RGBA16F | Linear HDR color |
| 1 | R32F | Reversed hardware depth |
| 2 | RG16F | Normalized motion, scaled by input dimensions in the provider |
| 3 | RGBA16F | Reconstructed output |
| 4 | RGBA16F | Diffuse albedo |
| 5 | RGBA16F | Specular albedo |
| 6 | RGBA16F | World normal and linear roughness |
| 7 | R16F | Specular hit distance, 65504 for sky |

Slots 4–7 are used only for Ray Reconstruction. The two unjittered matrices
use row-major storage with row vectors. Finish submitting and waiting for
recorded work before closing the NGX session.
