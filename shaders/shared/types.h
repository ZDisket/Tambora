// Structures shared by C++ and GLSL (scalar layout). Keep every struct a multiple of 4 bytes, uint64_t members 8-aligned.
#ifndef TB_TYPES_H
#define TB_TYPES_H
#ifdef __cplusplus
#include <cstdint>
namespace tb { namespace gpu {
typedef uint32_t uint;
struct vec2 { float x, y; }; struct vec3 { float x, y, z; }; struct vec4 { float x, y, z, w; }; struct uvec2 { uint x, y; }; struct uvec4 { uint x, y, z, w; };
#endif

// Affine 3x4 row-major matrices: rows r0,r1,r2; p' = (dot(r0,(p,1)), dot(r1,(p,1)), dot(r2,(p,1))).
struct Affine { vec4 r0, r1, r2; };

// --- geometry ---------------------------------------------------------------------------------------------------------
// attribute domains: 0 vertex, 1 corner, 2 face(triangle), 3 whole mesh, 4 curve. types: component count 1..4 float; +8 = packed unorm8x4 sRGB-decoded? (bit3: RGBA8 unorm)
struct Attr { uint name; uint domain; uint type; uint pad; uint64_t data; };
const uint ATTR_STEP_PREV = 0x6efdab59u, ATTR_STEP_NEXT = 0xfd122165u; // fnv1a(".step_prev"), (".step_next"): Vector pass only, the way of a point to the frame before and after
const uint ATTR_REST = 0x5fe2720au, ATTR_UNDISPLACED = 0x2c7a11e1u, ATTR_UNDISPLACED_N = 0x2c7a11e2u; // names: fnv1a(".orco") ; engine made, displaced meshes only: positions (vertex) and packed normals (corner) before displacement
struct Mesh {
    uint64_t idx;        // uint[3*tris] vertex index per corner
    uint64_t pos;        // vec3[verts]
    uint64_t posNext;    // vec3[verts] position at shutter close (= pos when static)
    uint64_t nrm;        // uint[3*tris] octahedral snorm16x2 corner normals, object space
    uint64_t triMat;     // uint[tris]: material slot (low 16) | flags (high 16: 1 = smooth)
    uint64_t attrs;      // Attr[attrCount]
    uint64_t curve;      // curves: CurveVtx[verts] (one per ring), then {float length; uint first ring}[curves] ; point clouds: float radius[verts] ; else 0
    uint attrCount, triCount, vertCount, flags;
    vec3 orcoLoc; float fibreDensity; vec3 orcoSize; uint reshaped; // "Generated" = (p - loc)/size*0.5+0.5 ; reshaped: Scene::posed when the mesh last took a new pose under its old id, 0 never
    uint uvAttr, firstTri, curveTris; float curveKappa;   // index into attrs of the active UV map (~0 none); firstTri: global id for emissive tables ; curves: BLAS triangles per segment, tube radius / fibre radius
    uint64_t sssTlas;    // this mesh alone in object space, for subsurface rays (0 = none)
};
const uint MESH_HAS_MOTION = 1u, MESH_CURVES = 2u, MESH_HAS_ISLANDS = 4u, MESH_POINTS = 8u, MESH_OBJECT_DENSITY = 16u, MESH_LINEAR = 32u, MESH_REST = 64u; // OBJECT_DENSITY: volume density counts per object unit ; LINEAR: straight cones, the normal follows the taper ; REST: the vertex attribute ".orco" holds undeformed positions (Generated coordinates)
const uint MESH_FIBRES = MESH_CURVES | MESH_POINTS;
// Curves: a primitive is one segment between two rings, idx = (ring, ring + 1, ring + 1), pos = centre line. Hits carry bary = (u - h, h): u along the
// segment, h = lateral offset / radius in [-1, 1], so every user of idx and bary interpolates along the strand without knowing about curves.
// Point clouds: a primitive is one point, idx = (point, point, point), bary = octahedral object space normal.
struct CurveVtx { float radius; uint tangent; float intercept; uint curve; float frame; }; // object space, true radius ; tangent octahedral ; frame: angle of the rotation minimising frame against basis(tangent)

struct Instance {
    Affine toWorld, toObject, toWorldNext, toWorldPrev; // Next: shutter close; Prev: previous frame (motion vectors)
    uint mesh, materialBase, flags, objectIndex;        // materialBase: first entry in matTable (one per slot)
    uint mask, random, passObject, lightTriBase;        // random: float bits 0..1; lightTriBase: first emissive record or ~0
    vec4 color;                                         // object color + alpha
    vec3 duplOrco; float duplUVx; vec3 objLoc; float duplUVy;
    vec3 particleLoc; float particleAge; vec3 particleVel; float particleLifetime; vec3 particleAngVel; float particleSize;
    uint particleIndex; float particleRandom; uint cryptoObject, cryptoAsset;
    uint linkSets; float terminatorOffset; uint lightGroup; uint volumeMat; // linkSets: receiver set | blocker set << 8
};
const uint INST_SHADOW_CATCHER = 1u, INST_HOLDOUT = 2u, INST_NEGATIVE_SCALE = 4u, INST_IS_INSTANCE = 8u, INST_HAS_ALPHA = 16u, INST_HAS_EMISSION = 32u, INST_LIGHT = 64u, INST_HAS_VOLUME = 128u, INST_CAMERA_INSIDE = 256u, INST_HAS_REFRACT = 512u, INST_VOLUME_ONLY = 1024u;
// TLAS masks = ray kinds (Blender ray visibility)
const uint RAY_CAMERA = 1u, RAY_DIFFUSE = 2u, RAY_GLOSSY = 4u, RAY_TRANSMIT = 8u, RAY_VOLUME = 16u, RAY_SHADOW = 32u, RAY_SSS = 64u;

// --- materials --------------------------------------------------------------------------------------------------------
struct Material {
    uint pcSurface, pcAlpha, pcVolume, pcDisplace;  // word offsets into the code buffer, ~0 = none
    uint flags, passIndex, cryptoHash, maxLobes;
    vec3 viewColor; float ior;                      // fallback color, ior of the dominant dielectric
};
const uint MAT_HAS_ALPHA = 1u, MAT_EMISSIVE = 2u, MAT_HAS_VOLUME = 4u, MAT_REFRACTS = 8u, MAT_SSS = 16u, MAT_NO_LIGHT_SAMPLING = 32u, MAT_HOMOGENEOUS_VOLUME = 64u, MAT_CULL_BACK = 128u, MAT_SPATIAL_EMISSION = 256u, MAT_OPAQUE_SHADOW = 512u, MAT_THIN = 1024u, MAT_VOLUME_ONLY = 2048u /* no surface, rays pass the boundary */, MAT_VOLUME_NO_EXTINCTION = 4096u /* the volume program only emits: no closure in it absorbs or scatters */, MAT_VOLUME_CAMERA_ONLY = 8192u /* for every ray that is not a camera ray the volume program is empty */, MAT_EMISSION_FIXED = 16384u /* emission varies over the surface, but looks the same from everywhere */, MAT_KEY_SHIFT = 24u /* the top 8 bits are set by the library: sort key of pt_sort.comp */;

// --- lights -----------------------------------------------------------------------------------------------------------
const uint LIGHT_POINT = 0u, LIGHT_SPOT = 1u, LIGHT_RECT = 2u, LIGHT_ELLIPSE = 3u, LIGHT_SUN = 4u, LIGHT_ENV = 5u, LIGHT_TRI = 6u;
struct Light {
    vec3 pos; uint type;
    vec3 axisX; float sizeX;      // axes are unit and perpendicular, except: X and Y of an area lamp may be skewed (areaUV), X and Y of a spot hold the scale of its cone (spotFactor); sizes are half extents (radius for point/spot; tan-half-angle scaled radius for sun)
    vec3 axisY; float sizeY;
    vec3 dir; float spread;       // emission direction (-Z of the object); spread in radians (area) or sun half angle
    vec3 radiance; uint pc;       // emitted radiance (area/sphere/sun); pc: light shader program or ~0 (multiplies radiance / gain)
    float spotCos, spotSmooth, area, gain; // gain: mean of the program, contained in radiance
    uint flags, instance, lightGroup, maxBounces;
    vec4 factors;                 // diffuse, specular, transmission, volume multipliers
};
const uint LIGHT_CAST_SHADOW = 1u, LIGHT_DELTA = 2u, LIGHT_MIS = 4u, LIGHT_SOFT_FALLOFF = 8u, LIGHT_CAUSTICS = 16u, LIGHT_SQUARE_SPOT = 32u, LIGHT_LINKED = 64u, LIGHT_SHADOW_LINKED = 128u, LIGHT_PORTAL = 256u; // PORTAL: no lamp, an opening that lets the sky in (Scene::portals) ; LINKED: F.lightLinks restricts receivers, SHADOW_LINKED: blockers
// One record per emissive triangle of an instance
struct EmTri { uint instance, prim; float power; uint flags; vec3 Le; uint pad; }; // Le: mean radiance; flags: EM_*
const uint EM_PROGRAM = 1u, EM_PLUS = 2u, EM_MINUS = 4u, EM_FIXED = 8u; // FIXED: MAT_EMISSION_FIXED ; PROGRAM: varies over the triangle or between its sides (pt_emit finds the exact value) ; PLUS, MINUS: emits only to this side of cross(v1 - v0, v2 - v0) in world space
struct AliasEntry { float q; uint alias; float pdf, aliasPdf; }; // pdf of this entry and of its alternate

// --- camera -----------------------------------------------------------------------------------------------------------
const uint CAM_PERSP = 0u, CAM_ORTHO = 1u, CAM_EQUIRECT = 2u, CAM_FISHEYE_EQUIDIST = 3u, CAM_FISHEYE_EQUISOLID = 4u, CAM_MIRRORBALL = 5u;
struct Camera {
    Affine toWorld, toWorldNext, toWorldPrev; // camera looks down -Z, +Y up (Blender convention)
    vec4 frustum;       // left,right,bottom,top at z = -1 (persp) or in world units (ortho)
    vec4 frustumPrev;
    float nearClip, farClip, focusDist, lensRadius;
    float bladeRot, apertureRatio; uint blades, type;
    vec4 pano;          // fov, lens, lat/long limits by type
    vec4 pano2;
};

// --- render settings as seen by shaders ----------------------------------------------------------------------------------
struct Frame {
    Camera cam;
    Affine worldToCam, worldToCamPrev, worldToCamNext;
    uint64_t instances, meshes, materials, matTable, code, lights, lightAlias, emTris, envAlias, emPos; // emPos: optional static emitter positions (3 vec3 per triangle)
    uint64_t tlas, luts, tileTable, curvesTable;
    uint width, height, sampleIndex, seed;
    vec2 jitter; float shutterTime, time;
    uint instanceCount, lightCount, emTriCount, aliasCount;
    uint envTex, envW, envH, envPc;         // envTex: baked equirect radiance for lighting; envPc: exact program for camera rays
    vec3 envAverage; float envPickProb;
    uint maxBounces, diffuseBounces, glossyBounces, transmissionBounces;
    uint transparentBounces, volumeBounces, flags, tier;
    float clampDirect, clampIndirect, filterGlossy, textureLodBias;
    uint lightCandidates, worldVolumePc, shadowCandidates, rrStart;
    float aoDistance, aoFactor, exposure, pixelSpread;
    vec3 sceneMin; float sceneRadius; vec3 sceneMax; float rayEps;
    vec2 filmOffset; float filterWidth; uint filterType;
    uint blueNoise, lutTex, frameIndex, volumeSteps;
    uint shadowAtlas, shadowCount;          // tier 0: bindless slot, atlas tiles
    uint envTexGlossy, envTexTransmit;      // as envTex, for reflected and for refracted rays; the same slot unless the world tells them apart (Light Path node)
    vec4 envSH[9];                                          // irradiance/pi, real SH order 2
    uint64_t film; uint filmStride, filmPasses;               // filmPasses != 0: light passes are recorded
    float filterCdf[33]; uint portalCount;                           // inverse CDF of the 1D pixel filter, in pixels; entry k stands for e * e * (3 - 2 * e), e = k / 32 ; portalCount: light portals, Light records after the lamps
    uint64_t t0Proxies;                                     // Light[]: one rectangle or sphere per emissive object, for tier 0 highlights
    uint64_t shadowTiles, t0Lights, envPre;                 // ShadowTile[], T0Light[], prefiltered environment (vec4, ENV_PRE_W x ENV_PRE_H x ENV_PRE_LEVELS; where the world tells rays apart, three of them: diffuse, glossy, transmission)
    uint sunCount, transparentSegments;                     // suns are lights [0, sunCount)
    uint envHidden, aovCount, aovValueMask, dataSlot;       // envHidden: RAY_* kinds that do not see the world ; dataSlot: first data pass slot or ~0
    uint cryptoSlot, cryptoLevels, cryptoMask; float mistStart;  // cryptoSlot: cryptoLevels slots per requested type (mask: 1 object 2 material 4 asset)
    float mistInvDepth; uint mistFalloff; uint aovHash[16];
    uint t0Samples, t0Pad;                                  // frames this render will average
    uint64_t lightLinks; uint lightGroupSlot, lightGroupCount, worldLightGroup, normalSlot; // lightLinks: uvec2 per light: receiver sets, blocker sets ; slots: first film slot
    uint t0LightCount, t0Flags;                             // t0Flags: 1 environment is sampled with shadows, 2 percentage-closer soft shadows, 4 SSAO, 8 SSR
    uint64_t adapt, rest; uint sampleBits, adaptStep, lightCandidatesLater, instAttrCols;     // instAttrCols: columns of instAttrs ; adapt: AdaptPx per pixel or 0 ; rest: RestPx per pixel or 0 ; sampleBits: log2 of the sequence block of one pixel (at most 16)
    uint64_t volumes, volumeGrids, vtlas;                   // VolumeInst[], VolumeGrid[], acceleration structure of the objects with a volume
    uint volumeCount, worldVolume;                          // worldVolume: VolumeInst of the world or ~0
    uint catcherSlot, shineSlot; uint64_t catcherPaths, catcherHits, catcherQueue; // film slots CS_* of shadow catchers or ~0 ; film slot of the light seen in shiny surfaces, for film_gather.comp, or ~0 ; where their split-off paths wait
    float filmGlassRoughness; uint glassAtlas;              // FR_FILM_GLASS limit ; tier 0: tint of refractive occluders (rgb, depth of the one nearest to the light)
    uint64_t instAttrs;                                     // per instance attributes: name hashes padded to 16 bytes, then instAttrCols vec4 per instance
    uint64_t rt;                                            // RtFrame (rt_types.h), tiers 1 and 2
    uint instLast, meshLast, matLast, matTableLast, codeLast, lightLast, emTriLast, volumeLast, gridLast, lastPad; // last number in each table, see inTable in lib/common.glsl ; lightLast: with the portals
    uint64_t checks;                                        // counters of numbers outside of a table (library built with TAMBORA_CHECK), or 0
    uint64_t wfilm;                                         // wavefronts of several samples: filmStride vec4 per path slot, the light of that path (film_wave.comp adds them to the film), or 0
};
// Tables whose reads are bounded, and what a library built with TAMBORA_CHECK counts per table: CheckRec[TBL_COUNT] at Frame.checks
const uint TBL_INST = 0u, TBL_MESH = 1u, TBL_MAT = 2u, TBL_SLOT = 3u, TBL_CODE = 4u, TBL_LIGHT = 5u, TBL_EMTRI = 6u, TBL_VOLUME = 7u, TBL_GRID = 8u, TBL_PRIM = 9u, TBL_TEX = 10u, TBL_TEX3D = 11u, TBL_STRAND = 12u, TBL_COUNT = 13u;
struct CheckRec { uint count, number, last, shader; }; // of the first one: the number, the last valid one, which shader (order of kShaders)
const uint MAX_TEX = 8192u, MAX_TEX3D = 256u; // sizes of the texture tables ; every slot without a picture holds a small black one (Gpu::removeTexture)
struct RestLight { vec3 diffDir, diffInd, glossDir, glossInd, transDir; }; // the same light for the render passes, behind the records of all pixels (Frame.filmPasses)
struct RestPx { vec3 sum, half_; uint count; }; // tiers 1 and 2, the two parts of a sample counted apart (Renderer::spread): what the light samples and the diffuse ray add (rt_shade.comp), kept out of the film until the end. With it AdaptPx.count is about the sharp ray and the surface itself
struct AdaptPx { vec4 half_; uint count; }; // half_: sum over the samples of class A ; count: samples taken, top bit: converged, takes no more
const uint FR_TRANSPARENT_FILM = 1u, FR_CAUSTICS_REFLECT = 2u, FR_CAUSTICS_REFRACT = 4u, FR_HAS_ALPHA = 8u, FR_HAS_VOLUME = 16u, FR_ENV_CONST = 32u, FR_GLASS_TINTED = 64u, FR_MOTION = 128u, FR_DOF = 256u, FR_FAST_GI = 512u, FR_FILM_GLASS = 1024u, FR_GLASS_OPAQUE = 2048u, FR_SSS = 4096u, FR_CATCHER_PASS = 8192u, FR_HAS_FIBRES = 16384u, FR_LIGHT_CACHE = 32768u, FR_COARSE_FAR = 65536u; /* LIGHT_CACHE: stills of tiers 1 and 2 end later bounces in the light cache */ // FILM_GLASS: smooth glass is transparent in the film alpha // COARSE_FAR: materials behind a rough bounce run without bump (BFL_COARSE); the resampled tiers
const uint FR_AO_ADD = 1u << 17, FR_ALPHA_KEPT = 1u << 18, FR_FINE_RELIEF = 1u << 19; // FINE_RELIEF (final renders): images behind Bump and Normal Map are read at full size, a mip level turns fine cloth into coarse bumps ; ALPHA_KEPT (real time and stills of tiers 1 and 2): the raster draws partly transparent surfaces everywhere, and the sharp ray goes on behind them

const uint ENV_PRE_W = 256u, ENV_PRE_H = 128u, ENV_PRE_LEVELS = 8u;
// --- film: per pixel vec4 slots, `filmStride` of them -------------------------------------------------------------------
const uint FS_COMBINED = 0u, FS_ALBEDO = 1u, FS_NORMAL = 2u, FS_EMIT = 3u, FS_ENV = 4u, FS_DIFF_DIR = 5u, FS_DIFF_IND = 6u, FS_GLOSS_DIR = 7u, FS_GLOSS_IND = 8u, FS_TRANS_DIR = 9u, FS_TRANS_IND = 10u,
           FS_VOL_DIR = 11u, FS_VOL_IND = 12u, FS_DIFF_COL = 13u, FS_GLOSS_COL = 14u, FS_TRANS_COL = 15u, FS_CATCHER = 16u, FS_AO = 17u, FS_AOV0 = 18u; // then data slots: 0 depth, object index, material index ; 1 position ; 2 uv, 1-mist ; 3 motion ; then cryptomatte
// Shadow catchers: light of paths that met a catcher, the same without the other objects (a: number of such paths), world behind it (opaque film)
const uint CS_HIT = 0u, CS_CATCHER = 1u, CS_BACKGROUND = 2u, CS_COUNT = 3u;
struct ShadowTile { Affine view; vec4 proj; vec4 rect; float texelWorld, nearZ, farZ; uint kind; }; // proj: sx, sy, ox, oy ; rect: uv scale xy, offset zw ; kind 0 perspective 1 ortho
// Tier 0 light list, rebuilt by the host for every accumulated frame. kind 0: position on a light, 1: sun direction, 2: environment direction
struct T0Light { vec3 q; uint id; vec3 E; float weight; uint firstTile, tileCount, kind; float size; vec3 n; uint pad; }; // kind 3: point q with normal n on an emissive mesh, E = radiance * area, id indexes F.t0Proxies, pad bit0: on a shadow catcher, bit1: dark behind n
// // E: irradiance of an environment direction ; weight: 1/p of the per-frame light subset ; size: penumbra radius (world) or tan of the half angle
// --- participating media: one record per (instance, material slot) plus one for the world -------------------------------------
struct VolumeGrid { Affine toUv; uint name, tex, components, pad; }; // toUv: object space -> texture coordinates ; name: hash the material asks for
struct VolumeInst {
    uint inst, material, pc, flags;             // inst: ~0 for the world ; pc: volume program or ~0 (slot without volume)
    uint canon, firstGrid, gridCount; float scale; // canon: first record of the same instance and material ; scale: density factor
    vec3 lo; uint resX; vec3 cells; uint resY;  // bounds grid: cell = (Pobj - lo) * cells
    uint64_t bounds; uint resZ; float maxAll;   // VolumeCell[] ; maxAll: bound outside the grid (world only)
    vec3 sigmaA; uint phase; vec3 sigmaS; float p0; vec3 emission; float p1; // coefficients of homogeneous media, baked once
};
struct VolumeCell { float lo, hi; uint meanRG, meanBO; }; // extinction bounds ; half floats: mean extinction rgb, occupied fraction of the cell
const uint VOL_HETERO = 1u, VOL_WORLD = 2u, VOL_BOX = 4u, VOL_GLOW = 8u; // BOX: the boundary is the bounding box
// Screen-space ray request: direction, weight, roughness of the dominant reflective and refractive lobe
struct SsrReq { uint Rd, Td; float rough, trough; vec3 Rw; float occ; vec3 Tw; float z; vec3 emit; uint pad; }; // directions octahedral ; emit: emission that tier 0 also treats as a light (reflections must not count it twice)

struct T0Sss { vec3 E; uint inst; vec3 weight; uint N; vec3 d; float pad; }; // tier 0 subsurface: diffuse light without albedo, instance + 1 (0 none), subsurface weight, normal, Burley mean free path (world)

#ifdef __cplusplus
}} // namespace tb::gpu
#endif
#endif
