# Third-party code and data

Tambora itself is under the GNU GPL, version 3 or later (`LICENSE`).

Small adapted pieces only. Every file that contains them names its source in its header.

| Where in Tambora | Source | Licence | What was taken |
|---|---|---|---|
| `src/core/gpu.h`, `gpu.cpp` (device setup, helpers), `shaders/lib/trace.glsl` (ray guard, step limit) | Slipstream Viewer, `indra/vktest/vk_device.*`, `indra/vqbench/vqb_vk.*`, `clean_rt_common.glsl`, `clean_rt_closest.glsl`; Copyright (C) 2026 Slipstream Viewer contributors | LGPL-2.1, used here under the GNU GPL 3 as its section 3 allows | Adapted: errors throw, volk and VMA, one bindless descriptor set |
| `shaders/lib/bsdf_fresnel.glsl`, `bsdf.glsl` (GGX compensation, velvet, toon) | Cycles (Blender 5.3.1) `kernel/closure/bsdf_util.h`, `bsdf_microfacet.h`, `bsdf_toon.h`, `bsdf_ashikhmin_velvet.h` | BSD-3-Clause (text below) | Fresnel terms, F82 and Gulbrandsen mapping, thin film Airy summation, energy compensation, table parameterisation; rewritten for GLSL, vectorised, other table layout |
| `shaders/lib/bsdf_hair.glsl` | Cycles `kernel/closure/bsdf_hair.h` | BSD-3-Clause (text below) | Hair BSDF node lobes |
| `shaders/lib/bsdf_hair.glsl` | Cycles `kernel/closure/bsdf_principled_hair_chiang.h` | Apache-2.0 | Chiang hair model, parameter mappings; longitudinal term and R-lobe sampling changed |
| `shaders/lib/bsdf.glsl`, `bsdf_closures.glsl` | Cycles `kernel/svm/closure.h`, `kernel/closure/bsdf.h`, `bsdf_oren_nayar.h`, `bsdf_sheen.h` | Apache-2.0 | Layering order and parameter meaning of the closure nodes, shading normal correction, Oren-Nayar terms, sheen evaluation; restructured into one lobe loop |
| `shaders/lib/fibre.glsl`, `src/scene/curves.cpp`, `shaders/lib/nodes/inputs.glsl` (Hair Info, Point Info) | Cycles `blender/curves.cpp`, `kernel/geom/curve.h`, `curve_intersect.h`, `point.h`, `point_intersect.h` | Apache-2.0 | Definitions only (what intercept, length, thickness, random, tangent normal, point radius mean; which points a curve passes; outside-only spheres); the geometry code is new |
| `shaders/lib/phase.glsl` | Cycles `kernel/closure/volume_util.h` | Apache-2.0 | Phase functions of the volume nodes. Sampling of the Draine phase function goes back to HLSL by NVIDIA (Jendersie and d'Eon 2023, https://research.nvidia.com/labs/rtr/approximate-mie/) |
| `src/render/sheen_ltc.inc` | Cycles `scene/shader.tables`, `table_sheen_ltc` | Apache-2.0 | Copied table (3072 floats) |
| `shaders/lib/sss.glsl`, `shaders/passes/pt_sss.comp` | Cycles `kernel/closure/bssrdf.h`, `kernel/integrator/subsurface.h`, `subsurface_random_walk.h`, `subsurface_disk.h` | Apache-2.0 | Albedo inversion fits, radius scaling, Burley profile sampling, the walk with its guided direction and similarity step; rewritten as wavefront passes with bounded steps |
| `shaders/passes/film_resolve.comp` (modes 9 and 10), shadow catcher hooks in `pt_shade.comp` | Cycles `kernel/film/read.h`, `kernel/integrator/shadow_catcher.h` | Apache-2.0 | Formulas that combine the split paths, rule where a path splits; no text copied |
| `shaders/lib/vm_rays.glsl` (Bevel) | Cycles `kernel/svm/bevel.h` | Apache-2.0 | Cubic falloff, its sampling, three axis projection and weights; written for inline ray queries |
| `shaders/lib/bsdf_ashikhmin.glsl` | Cycles `kernel/closure/bsdf_ashikhmin_shirley.h` | Apache-2.0 | Ashikhmin-Shirley lobe: exponents, evaluation, pdf, quadrant sampling |
| `shaders/lib/ao_add.glsl` | Cycles `kernel/integrator/shade_surface.h` (`integrate_surface_ao`), `surface_shader_ao` | Apache-2.0 | Fast GI in Add mode: one cosine ray per surface, diffuse weight times AO factor |
| `src/render/cie_cmf.inc` | CIE 1931 2-degree colour matching functions, doi 10.25039/CIE.DS.xvudnb9b, rounded to 4 decimals | published standard data | 81 x 3 values |
| `third_party/nrd/*.h`, `shaders/lib/nrd_pack.glsl`, separate library `libNRD.so` / `NRD.dll` | NVIDIA Real-Time Denoisers (NRD) 4.18.1 | NVIDIA RTX SDKs licence (`third_party/nrd/LICENSE.txt`) | API headers unchanged; input and output packing of `NRD.hlsli` ported to GLSL. This software contains source code provided by NVIDIA Corporation. |
| `src/render/denoise.cpp`; optional files `lib/oidn/lib` in the package | Open Image Denoise 2.5.1, Copyright 2018 Intel Corporation | Apache-2.0; the package carries its licence files | Function names and constants of the C API; the library itself is loaded at run time, unchanged |
| `src/render/denoise_oidn3.cpp`; separate files `lib/oidn3` in the package | Open Image Denoise 3.0 alpha, branch `oidn3`, commit b5a6e46, Copyright Intel Corporation; network weights of the same project. `oidn3_film_spp.tza` (saved animations): Intel's full weights, fine-tuned by ZDisket for 8 to 32 samples, with a learned detail correction in the last filter step (the library has a matching addition). `ignis.bin`: Ignis (`src/render/ignis.cpp`), a network by ZDisket that runs after it, designed after NAFNet (Chen et al. 2022, MIT); our own kernels | Apache-2.0 (code and weights); the package carries the licence files (`tambora-licenses/OpenImageDenoise3`) | Modified: a Vulkan backend was added (`devices/vulkan`, written for this project after Intel's own backends), the library renamed `OpenImageDenoise3`, SYCL switched off. `tools/oidn3/README.md` lists the changes. Beside the libraries lies `oidn3_game_c5d.tza`, a pruned network derived from Intel's weights (Apache-2.0, licence in the package), for the 3D view. Loaded at run time |
| `src/render/matcompile.cpp`, built from source into the Linux and Windows libraries (`CMakeLists.txt`, sources in `tools/shadercomp` next to the repository, fetched by `tools/shaderbuild/get_shadercomp.sh`) | glslang, SPIRV-Tools and SPIRV-Headers, KhronosGroup, tag vulkan-sdk-1.4.370.0 | SPIRV-Tools Apache-2.0; SPIRV-Headers MIT; glslang BSD-3-Clause and others (its LICENSE.txt and LICENSES/ list them, among them GPL-3.0 with the Bison exception for the generated parser) | Linked as static libraries, unchanged: GLSL to SPIR-V and the optimiser for compiled materials. The Windows package carries their licence files (`tambora-licenses/glslang`, `SPIRV-Tools`, `SPIRV-Headers`) |
| `shaders/passes/adapt.comp` | Cycles `kernel/film/adaptive_sampling.h`, `integrator/adaptive_sampling.cpp` | Apache-2.0 | Error measure (after Dammertz et al. 2010) and the automatic minimum sample count |

Implemented from papers, no code taken: rotation minimising frames by double reflection (Wang et al. 2008), precise ray/sphere test (Haines et al., Ray Tracing Gems 2019), Owen scrambling by hashing (Laine and Karras 2011), screen-space sequence order
(Ahmed and Wonka 2020), sample classes from index bits (Christensen et al. 2018), spherical-cap VNDF sampling (Dupuy and Benyoub 2023), bounded VNDF sampling (Tokuyoshi and Eto 2023), thin-wall glass and
coat absorption (OpenPBR Surface specification), thin-wall roughness (Kulla and Conty 2017), normalised diffusion (Burley 2015),
curved PN triangles (Vlachos, Peters, Boyd, Mitchell 2001, `src/scene/dicing.cpp`).

Cycles: Copyright 2011-2022 Blender Foundation. Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0

## BSD-3-Clause notice for the parts derived from Open Shading Language through Cycles

Copyright 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved. Copyright 2011-2022 Blender Foundation.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## AMD FidelityFX Super Resolution 3.1 (upscaler of the 3D view)

| Files here | Source | Licence, copyright |
|---|---|---|
| `third_party/mikktspace/*.hh` (unmodified) | Blender 5.3.1, `intern/mikktspace/` | Apache-2.0, 2011 Morten S. Mikkelsen, 2012-2021 Meta Platforms, Inc. and affiliates, 2020-2023 Blender Authors |
| `third_party/ffx_fsr3/` (unmodified) | FidelityFX SDK 1.1.4, `sdk/include/FidelityFX/gpu/` (commit c6efa6bf7f2027b3ec94f28578bb5965eabb9e55) | MIT, 2024 Advanced Micro Devices, Inc. |
| `src/render/upscale.cpp`, `shaders/lib/fsr3_callbacks.glsl`, `shaders/passes/fsr3.comp` | written for Tambora after `ffx_fsr3upscaler.cpp` and `ffx_fsr3upscaler_callbacks_glsl.h` of the same SDK: order of the passes, constants, formats | MIT, 2024 Advanced Micro Devices, Inc. |

This file is part of the FidelityFX SDK.

Copyright (C) 2024 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files(the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and /or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions :

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

## Material VM (nodes, compiler, sky)

| Files here | Source (Blender 5.3.1 / `blender-v5.3-release`) | Licence, copyright |
|---|---|---|
| `shaders/lib/nodes/*.glsl`, node semantics in `shaders/lib/vm.glsl` and `addon/tambora/vm.py` | `intern/cycles/kernel/svm/*.h`, `kernel/geom/*.h`, `kernel/util/{image_2d,ies}.h`, `kernel/tables.h`, `util/{hash,math_float,math_float3,color}.h`, `scene/{shader_nodes,image}.cpp`, `blender/shader.cpp` | Apache-2.0, 2011-2025 Blender Foundation / Blender Authors |
| `shaders/lib/nodes/voronoi.glsl` | `kernel/svm/voronoi.h`, smooth and edge distance code | additionally MIT, 2013 Inigo Quilez |
| Perlin noise in `shaders/lib/nodes/noise.glsl`, wavelength and blackbody in `procedural.glsl` and `vm.py`, wireframe and Fresnel in `inputs.glsl`, environment projections in `image.glsl` | `kernel/svm/{noise,wavelength,blackbody,wireframe}.h`, `kernel/closure/bsdf_util.h`, `kernel/camera/projection.h`, adapted there from Open Shading Language | BSD-3-Clause, 2009-2010 Sony Pictures Imageworks Inc., et al.; changes 2011-2022 Blender Foundation |
| `addon/tambora/vm_tables.py` (single scattering sky, sky precompute, IES parser) | `intern/sky/source/sky_single_scattering.cpp`, `intern/cycles/scene/shader_nodes.cpp`, `util/ies.cpp` | Apache-2.0, 2011-2025 Blender Foundation / Blender Authors |
| `addon/tambora/vm_tables.py` (`_Multi`) | `intern/sky/source/sky_multiple_scattering.cpp` | MIT, 2022 Fernando García Liñán, 2011-2025 Blender Authors |
| `addon/tambora/vm_tables.py` (`sky_hosek`), `addon/tambora/vm_data.npz` (arrays `hosek`, `hosek_rad`) | `intern/sky/source/sky_hosek.cpp`, `sky_hosek_data.h` | BSD-3-Clause, 2012-2013 Lukas Hosek and Alexander Wilkie |
| `addon/tambora/vm_data.npz` (array `cie`) | `kernel/tables.h`, CIE 1931 colour matching functions | Apache-2.0, Blender Foundation |

Changes: translated to GLSL or numpy, variants merged, tables embedded in the program code instead of separate textures. Each file names its sources in the header.

**Apache-2.0**: <https://www.apache.org/licenses/LICENSE-2.0>

**MIT**: Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

**BSD-3-Clause**: Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: (1) Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. (2) Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. (3) Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
