# Shader and module interfaces

Fixed contracts between modules.

## Binding model
One pipeline layout: set 0 = bindless (0 sampled 2D images, 1 eight fixed samplers, 2 sampled 3D images, 3 storage images), 128 B push constants (`Push` in `shaders/lib/common.glsl`). All other data is reached through buffer addresses in `Frame` (`shaders/shared/types.h`, scalar layout, shared with C++).
Samplers: 0 repeat/linear, 1 repeat/nearest, 2 clamp/linear, 3 clamp/nearest, 4 transparent border/linear, 5 border/nearest, 6 mirror/linear, 7 mirror/nearest.

## Conventions
World space is Blender's: right handed, Z up, metres. Camera looks down -Z with +Y up. Image row 0 is the **bottom** row (Blender's order) in every buffer handed to the host. Colours are linear Rec.709 scene values. `wo` points from the surface to the viewer, `wi` from the surface to the light.
Blender light units: point/spot radiance = power / (4 pi^2 r^2) (spot without the cone factor), area radiance = power / (pi area), sun irradiance = strength (W/m2).

## `shaders/lib/bsdf.glsl` (pure maths, no scene access except the LUT buffer `F.luts`)
```glsl
struct Lobe { ... };               // 64 bytes, packed; layout in bsdf.glsl, private to the library
struct Bsdf {                      // filled by the material VM
    Lobe lobes[MAX_LOBES]; int count; float pickSum;
    vec3 emission; vec3 transparent; float holdout;   // transparent: straight-through transmittance weight
    vec3 sssWeight, sssRadius; float sssAniso, sssIor; vec3 sssN; uint sssMethod; // one merged subsurface entry point
    vec3 sssAlbedo; float sssAlpha;
    vec3 Ng, Ns; uint flags;       // Ng: geometric normal, facing wo. Ns: smooth un-bumped shading normal, facing wo. flags: BFL_*
    bool entering, thin;
};
struct BsdfSample { vec3 wi; vec3 f; float pdf; uint kind; float roughness; float eta; }; // f = bsdf*|cos| (NOT divided by pdf); singular, transparent and sss samples: pdf = 0 and f already is the throughput factor
// kind bits
const uint BK_DIFFUSE=1, BK_GLOSSY=2, BK_TRANSMIT=4, BK_SINGULAR=8, BK_TRANSPARENT=16, BK_SSS=32;
void  bsdfInit(BSDF_REF Bsdf b, vec3 Ng, bool entering);                  // then set b.Ns and b.flags, then add closures
void  bsdfAddClosure(BSDF_REF Bsdf b, uint cl, vec3 weight, Principled p, vec4 x, vec3 wo); // any closure CL_*; the VM should call only this (one copy of the GGX code)
void  bsdfAdd*(BSDF_REF Bsdf b, vec3 weight, vec3 color, ..., vec3 wo);   // one wrapper per Cycles closure
void  bsdfAddPrincipled(BSDF_REF Bsdf b, vec3 weight, Principled p, vec3 wo); // Principled = constant block of OP_CL_PRINCIPLED (VM.md) + mode + wavelength
vec3  bsdfEval(BSDF_REF Bsdf b, vec3 wo, vec3 wi, out float pdf, out vec3 diffusePart); // f*|cos| over all non-singular lobes
bool  bsdfSample(BSDF_REF Bsdf b, vec3 wo, vec3 u, out BsdfSample s);     // false: absorbed, end the path
vec3  bsdfThroughput(const BsdfSample s);                                 // f/pdf, also right for singular samples
vec3  bsdfAlbedo(BSDF_REF Bsdf b, vec3 wo, out vec3 diffuse, out vec3 specular, out float roughness, out vec3 N); // proxies for G-buffer, denoiser, passes
void  bsdfSssToDiffuse(BSDF_REF Bsdf b, vec3 wo); void bsdfBlur(BSDF_REF Bsdf b, float alpha); // tiers without subsurface; roughness floor for deep paths
```
`BSDF_REF` is `spirv_by_reference inout` (no lobe array copies). Use it, always with the `inout`, for your own functions that take a `Bsdf`. Macros for the including shader: `MAX_LOBES` (8), `BSDF_FEATURES` (BF_* bits).
`F.luts` is the buffer from `Luts::bake(gpu, graph)` (`src/render/luts.h`), layout in `shaders/shared/lut_layout.h`.
Cycles is the visual target: same parameterisation and layering as Principled v2 (sheen over coat over metal/dielectric over diffuse/SSS/transmission), energy preserving.

## `shaders/lib/vm.glsl`
`void vmSurface(uint pc, inout ShadeData sd, inout Bsdf b)`, plus `vmAlpha`, `vmVolume`, `vmDisplace`, `vmLight`, `vmBackground`. Encoding: docs/VM.md.

## Rendering calls, light groups, light linking (`include/tambora.h`)
`tbRenderBegin` always starts a new, empty image. `tbRenderSamples` adds to it and returns the total. `tbRenderEnd` finishes what is there (denoising) and may be followed by more samples, so a viewport calls `Begin` once per change of view or scene and then `Samples`, `End`, `ReadPass` per redraw. `resetHistory` only concerns temporal data of earlier images.
Film exposure scales the combined image, light passes, emission, environment, volume and light groups when they are read; colours, data passes and AOVs stay as they are. Code that replaces the combined image (denoiser) works on unexposed values.
Light groups: `lightGroup` on lamps, instances (emission) and world, `lightGroupCount` in `tbSettings`, `TB_PASS_LIGHTGROUP0 + i`. Every place that adds light to `FS_COMBINED` must also call `filmGroup(px, group, L)`; `lightGroupOf(id)` gives the group of a light sample. Tier 0 does not fill them.
Light linking: an instance is in one receiver set and one blocker set (0..31), a lamp holds a bit mask of the sets it lights and of the sets that shadow it (0 = all; a set nobody is in = none). Light sampling skips lamps with `!lightReaches(id, l.flags, receiver)`; shadow rays towards lamps use `traceShadowLinked(..., lightBlockers(id))`; paths carry the receiver set of their last vertex in flag bits 24-28. Lamps with blocker sets are lit by light sampling only, so sharp mirrors do not show them. Emissive meshes cannot be linked.
The Vector pass expects `matrixPrev`/`matrixNext` of the previous and next frame; without `FR_MOTION` in `tbSettings.flags` nothing is blurred then.

## Shaders by hand, for measurements
- `TAMBORA_SHADER_LOG=1` prints every compile with the constants it was specialised with and its seconds. For shaders that run materials these are registers, node families, lobes, BSDF features, whether transparency programs exist, and the four words of instructions (`shaders/lib/spec.glsl`).
- `TAMBORA_SPEC=registers,families,lobes,features[,instructions x4]` raises all of them to at least this; without the last four every instruction is on.
- `TAMBORA_SPEC_FOR="pt_trace.comp=32,57489,1,0,1,15936419,287,261,32;rt_hit.comp=..."` gives single shaders exactly these constants (0 to 4294967295 each). Less than a scene needs gives wrong pictures. With `TAMBORA_TIMINGS=1` (milliseconds of every pass) this shows which switch costs what.
- `TAMBORA_STAND_INS=0` waits for the exact shaders instead of beginning with general ones, `TAMBORA_COMPILED_MATERIALS=wait` also for the materials that get code of their own: without both, a short measurement times the stand-ins.

## Light transport options (tier 3 unless noted)
- `tbSettings.glassShadows`: 0 caustics (Cycles), 1 tinted (default of the add-on; `FR_GLASS_TINTED`, tier 0 always when not 2), 2 opaque. `lib/glass.glsl`: a path or shadow ray that left a diffuse lobe passes glass straight on with the share `glassShare(...)`; the same share is taken from the refracted path, so both sum to one. `ShadowReq.cat`: bits 0-2 category, 3 indirect, 14-15 film route, 16-31 that share (65535 = all). Whoever writes a `ShadowReq` must set it; 0 makes glass opaque.
- `tbSettings.subsurface`: 0 walk / Burley probe (`pt_sss.comp`, three passes of growing length per bounce), 1 diffuse stand-in. A mesh with subsurface materials owns a TLAS in object space (`Mesh.sssTlas`, `subsurface.cpp`). `PS_SSS_EXIT`: the hit record is the exit point, `pt_trace` skips the path and `pt_shade` treats it as white Lambert.
- Motion and displacement: meshes that deform or displace have live vertex buffers (`motion.cpp`, `displacement.cpp`). `Mesh.pos` and `Instance.toWorld` on the GPU always hold the pose of `F.shutterTime`; shaders never interpolate. `Scene::buildTlas(t)` brings everything to time t and must run before every accumulated frame with `FR_MOTION`. `MESH_REST`: an `.orco` attribute holds rest positions.
- `tbMeshDesc.triMaterial` bit 31: flat face (its normals stay flat when they are recomputed). `tbMeshDesc.dicing`: adaptive subdivision before upload (`dicing.cpp`).
- Shadow catchers (`INST_SHADOW_CATCHER`): the first camera vertex on a catcher splits the path. The original goes on with `PS_CATCHER_HIT`, its twin (`PS_CATCHER_PASS`) is traced afterwards in a second `bounceLoop` whose frame constants hold a TLAS of catchers only (`catcher.cpp`) and `FR_CATCHER_PASS`. Light goes through `filmBeauty(px, filmRoute(flags), v)`, never straight to `FS_COMBINED`; `F.catcherSlot` + `CS_*` are the film slots, `film_resolve.comp` modes 7 and 8 combine them.
- `TB_PASS_AO`: `F.filmPasses` bit 1; one extra `ShadowReq` of category `CAT_AO` per camera vertex, distance `aoDistance`; tier 0 writes its screen-space term.

- `tbInstancesAt(rows, values)`: some instances of the last `tbInstances` call anew, same mesh, same materials. Much quicker than all when a few of very many move; the library decides itself when it has to take the whole way.

## Memory check: when the card stands still
A shader that reads outside of all buffers gets no answer, and the shader core waits for good. After 60 s the render ends with "GPU work did not finish" or "device lost", without a hint. Three of the four hangs found so far were such reads, each through a number that was `NONE`.
`MEMORY=pt_shade.comp tests/run.py --memory NAME` runs a suite with GPU-assisted validation: in the named shaders the layer checks every memory access and texture number on the card, skips a bad one and prints the address, the shader and the SPIR-V instruction.
The shaders have to be named, because the driver compiles the checks with them: a few seconds for the small ones, 2 to 9 minutes each for the big ones in Junk Shop (`pt_shade`, `rt_hit`, `rt_gbuf`, `rt_shade`, `data_passes`, `rt_vis`), side by side and kept in `.cache/memory`;
in a small test scene `pt_shade.comp` was not ready after 1000 s. A name has to match in full, `*` stands for anything:
`pt_shade.comp` is only the plain variant (Reference, and Quality and Speed in scenes with subsurface scattering), `pt_shade.comp:STILL` the one for other stills, `rt_*` everything that begins like this. In a settings file of your own write `*` instead of `:`, the layer splits its list at colons. For a render in Blender:
```
TAMBORA_VALIDATION=1 TAMBORA_CACHE=.cache/memory VK_LAYER_SETTINGS_PATH=tests/out/run/vk_layer_settings.txt $BLENDER -b scene.blend -P script.py     # the settings file is written by run.py --memory
```
`TAMBORA_TIMINGS=1` names the pass that never ended, which tells what to put into `MEMORY`. From address to cause: (address - start of the table) / size of an entry. 4294967295 there means that someone looked up `NONE`; the rest is the offset of the field.

### The other tools for hangs
- **Every number that picks an entry of a table is bounded** (`inTable` in shaders/lib/common.glsl): a wrong one gets the last entry of the table instead of nothing at all, so the picture may be wrong there but the card goes on.
  New shader code reads instances, meshes, materials, lights, glowing triangles, volumes, grids and programs only through the functions in lib/surface.glsl, lib/lights.glsl and lib/volume.glsl, or bounds its number itself. Numbers made from floats are clamped after the conversion: a NaN can become any integer.
- **Table check.** A bound hides the mistake, so there is a build that counts: `cmake -G Ninja -S . -B build_check -DTAMBORA_CHECK=ON`, `ninja -C build_check`, then any test or render with `TAMBORA_LIB=$PWD/build_check/tambora.so`.
  A number outside of its table becomes a validation error with the shader, the table and the number. It costs little (a few percent, where the memory check costs minutes of compiling), covers every shader at once and needs no guess about which one.
- `TAMBORA_STEP=1` runs every pass as a piece of work of its own and prints its name before it starts: the last name before a crash or hang is the pass. Slow.
- `TAMBORA_LONGEST=150` prints every piece of work that kept the card busy for longer than so many milliseconds, with its slowest passes. Windows resets the card after 2 s, and a card of the 3080 Ti class needs about three times as long as the RTX 5090.
- `TAMBORA_FAULT=1`: after a lost card the log says which step it was, for each queue the last pass that began and the last that ended, and for a bad address the name of our buffer there, also of one that has been given back (needs `VK_EXT_device_fault` and `VK_NV_device_diagnostic_checkpoints`; NVIDIA has both). Costs next to nothing: the first thing to switch on when a card is lost.
- `TAMBORA_LOSE_AT=n` acts as if the card was lost at the n-th piece of work: what do the add-on and Blender do then?
- `TAMBORA_NO_COOPMAT=1` makes the engine treat the card as one without cooperative matrices: Auto then takes NRD in the 3D view and in Preview Animation. `TAMBORA_NO_DERIVATIVES=1`: as one without compute shader derivatives, which needs the `-noquads` build of NRD.
- `TAMBORA_PIECE=ms` is the longest piece of work the engine plans for (default 120). A frame that took longer the last time is cut between its passes, which changes nothing in the picture.
- **Calls that must not wait.** With `RTS_NO_WAIT` in `tbSettings.flags`, `tbRenderBegin`, `tbRenderSamples` and `tbRenderEnd` end with result 7 when a shader is not in memory yet: it is queued, and the caller asks again later, beginning with `tbRenderBegin`. `tbPrepareView` never waits either: it returns how
  many programs are still missing. The 3D view uses the flag. Final renders ask `tbPrepareView` until nothing is missing, because between two questions they can be stopped. A new pass needs its shader in `Renderer::prepareView`; `tests/test_view_waits.py` renders everything there is with cold caches and finds the ones that are not on the list.
- **Reading a scene** is a generator (`Exporter.steps`): every `yield` is a place where the window gets its turn or the render is stopped. What works on Blender's own memory must not hold it across a `yield` (`MeshData.own`).
- `tests/addon/t_stress.py` does random things in a window: `python3 tests/test_addon.py stress` with the stand-in library, `stress_real` with the real one, `TAMBORA_STRESS="5 6 7"` for other seeds. After a crash the last `ACT` lines tell what it did, `LONG` lines where the window stood still.
- `tests/test_broken.py` renders over 500 scenes with NaN, infinity, zero and huge numbers in every place that takes one, in all four tiers. A new kind of input belongs in there.
