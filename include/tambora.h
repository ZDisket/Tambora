/* Tambora C API. Plain C, loaded by the Blender add-on through ctypes (no Python ABI dependency).
 * All functions return TB_OK or an error code; tbLastError() gives the message for the calling thread.
 * A context is single-threaded: serialize calls. Input arrays are copied before a call returns.
 * Every descriptor starts with `structSize` = sizeof(struct) so an old caller is detected, never misread. */
#ifndef TAMBORA_H
#define TAMBORA_H
#include <stdint.h>
#ifdef _WIN32
#define TB_EXPORT __declspec(dllexport)
#else
#define TB_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define TB_API_VERSION 1
typedef struct tbContext tbContext;
typedef int32_t tbResult; /* 0 ok, 1 generic, 2 out of memory, 3 device lost, 4 no device, 5 bad argument, 6 cancelled, 7 not ready: shaders are still being compiled (only with tbSettings.flags bit 31, see tbPrepareView) */

typedef struct { uint32_t structSize, validation, forceNoRayTracing; int32_t device; const char* cacheDir; const char* card; } tbCreateInfo; /* card: tbCard.id of the one to use, null or empty: the library chooses. TAMBORA_DEVICE goes before it, device (0 or more) before both */
typedef struct { uint32_t structSize, rayQuery; uint64_t vram; char name[256], id[36]; } tbCard; /* id: 32 hex digits, the same after a restart */
typedef struct { uint32_t structSize, apiVersion, rayQuery, validationErrors; char device[256], driver[256]; uint64_t vramUsed, vramTotal, vramAllocated, vramPeak;
    uint32_t historyAge; /* real time (tiers 1 and 2): frames in the temporal history that the render begun last builds on. 0: it starts from nothing, whatever resetHistory said
                                 (the scene changed in a way the history does not survive): let it settle as a first frame */
    float samplesPerPixel; /* mean samples taken across all pixels, including pixels stopped early */
    uint32_t materialsCompiled; /* material programs that one pass of the last frame ran as compiled code, the most of any pass (the interpreter ran the rest) */
    uint32_t oidn3;        /* denoiser 10: 0 its library is missing or does not run here 1 runs, slowly 2 runs fast (the card has fast cooperative matrices) */
    uint32_t starting;     /* denoiser 10 with tbSettings.flags bit 30 starts in the background, and denoiser 5 stands in for it: 1 not ready yet 2 ready, the next render uses it 0 neither */
} tbInfo;

TB_EXPORT tbResult tbCreate(const tbCreateInfo* ci, tbContext** out);
TB_EXPORT void tbDestroy(tbContext* c);
/* The graphics cards that can be used, without a context. count: room in `out`, then how many there are. */
TB_EXPORT tbResult tbCards(tbCard* out, uint32_t* count);
/* Discard the entire scene, all IDs, histories and results. The device and compiled pipelines stay available. */
TB_EXPORT tbResult tbResetScene(tbContext* c);
/* The same, but the listed meshes and images move into the new, otherwise empty scene under their old ids: geometry with its acceleration structure and
 * textures as uploaded, nothing derived from materials, instances or the camera. The library keeps only what the next scene could not tell from a fresh
 * upload; the ids of everything else (moving, displaced or volume meshes, reduced textures, a scene that was never rendered) become 0xffffffff in the lists. */
TB_EXPORT tbResult tbRecycleScene(tbContext* c, uint32_t* meshes, uint32_t meshCount, uint32_t* images, uint32_t imageCount);
TB_EXPORT const char* tbLastError(void);
/* Keys of unchanged data, without a context: out[g] (16 bytes) is the key of the buffers first[g] to first[g+1]-1 together, in that order (first: groups+1
 * entries). Buffers are hashed in pieces of 1 MiB on several threads (XXH64 of each piece, then of the lengths and piece values with two seeds), so the
 * key does not depend on the number of threads. For comparing a buffer with itself later, not against anyone who wants to make two keys equal. */
TB_EXPORT tbResult tbHashBuffers(uint32_t count, const void* const* data, const uint64_t* bytes, uint32_t groups, const uint32_t* first, uint8_t* out);
/* Key of a Blender node tree read in place, without a context (addon/tambora/export/nodekey.py, which gets the layout from the running Blender). layout: 20 byte
 * offsets in the order of `NodeLayout` in capi.cpp, then 16 entries by socket type: size of the default value, 0 for a type that cannot be read here, or
 * 0x80000000 + offset of a text. outside: names of node types that have no key, each ended by a zero, the list by another one. key: 16 bytes over all nodes,
 * sockets and links. special: the nodes (by place) with more to them than is read here, which the caller has to add; specialCount becomes 0xffffffff when the
 * tree cannot be read here at all. socketTypes: bit per socket type met. */
TB_EXPORT tbResult tbNodeTreeKey(const uint32_t* layout, const char* outside, const void* tree, uint8_t* key, uint32_t* special, uint32_t specialMax, uint32_t* specialCount, uint32_t* socketTypes);
/* Connected parts of a mesh, without a context: root[v] is the vertex that stands for the part of vertex v. edges: pairs of vertices. Which vertex of a part it is follows
 * from the order of the edges by the rule Cycles uses (sets joined by rank), so Random Per Island, a hash of it, gives every part the value it has there. */
TB_EXPORT tbResult tbMeshIslands(const int32_t* edges, uint64_t edgeCount, uint32_t vertexCount, uint32_t* root);
/* Pointiness of the Geometry node as Cycles defines it, without a context: the angle between the normal of a vertex and the mean direction of its edges, 0 to 1, then averaged
 * once with the neighbours. Vertices at the same place count as one. positions, normals: 3 floats per vertex. out: 1 float per vertex. */
TB_EXPORT tbResult tbMeshPointiness(const float* positions, const float* normals, uint32_t vertexCount, const int32_t* edges, uint64_t edgeCount, float* out);
/* A Blender mesh read where it lies, without a context and on several threads: triangles, normals, attributes, tangents, in the form tbMesh takes them. Follows Blender's own rules, so that
 * the result is what Blender would have handed out. The input is only looked at, during the call. */
typedef struct {
    const void* data; /* per element: type 0 to 3: that many floats + 1 ; 4: int32 5: int8 6: bool 7: 4 bytes of sRGB colour 8: 2 x int32 9: 2 x int16 */
    uint32_t type, domain, flags; /* domain 0 vertex 1 corner 2 face ; flags: 1 = UV map 2 = its tangents are wanted 4 = one value for all */
} tbReadAttribute;
typedef struct { const float* data; uint64_t count; uint32_t components, domain; } tbReadArray; /* count: elements ; domain as in tbAttribute */
typedef struct {
    uint32_t structSize, vertCount, edgeCount, faceCount, cornerCount, attributeCount, flags; /* flags: 1 = flat shaded 2 = pointiness 4 = island */
    const float* positions;     /* vec3[vertCount] */
    const float* rest;          /* vec3[vertCount], optional: the undeformed shape, as (rest * restSize + restLoc) */
    const int32_t *edges, *faces, *cornerVerts, *cornerEdges; /* pairs of vertices ; first corner of every face ; of each corner its vertex and the edge to the next one */
    const int32_t* triCorners;  /* Blender's triangles, needed for faces with more than four corners only: 3*(cornerCount - 2*faceCount) */
    const float* cornerNormals; /* vec3[cornerCount], optional: custom normals */
    const int32_t* materials;   /* per face, optional */
    const void *sharpFaces, *sharpEdges; /* a byte each, optional */
    const tbReadAttribute* attributes;
    float restLoc[3], restSize[3];
} tbReadMeshDesc;
typedef struct {
    uint32_t structSize, vertCount, triCount, flags; /* flags: 1 = positions 2 = normals with invalid numbers 4 = invalid rest coordinates replaced */
    void* handle;               /* owns all arrays: tbFreeMesh */
    const float* positions; const uint32_t* indices; const float* normals; const uint32_t* triMaterial; /* as in tbMeshDesc ; null where not needed */
    const float *rest, *pointiness, *island; /* per vertex, only where it differs from the positions ; per vertex ; per triangle */
    const tbReadArray *attributes, *tangents; /* one per attribute asked for ; tangents: count 0 where not wanted */
    float lo[3], hi[3];
} tbReadMeshOut;
TB_EXPORT tbResult tbReadMesh(const tbReadMeshDesc* d, tbReadMeshOut* out);
TB_EXPORT tbResult tbFreeMesh(void* handle);
TB_EXPORT tbResult tbGetInfo(tbContext* c, tbInfo* out);
TB_EXPORT tbResult tbTestTriangle(tbContext* c, uint32_t w, uint32_t h, float* rgba); /* phase 1 gate */
/* BSDF library tests (tests/test_bsdf.py). mode 0 integrate, 1 fuzz, 2 reciprocity, 3 contact sheet, 4 lookup tables, 5 contact sheet under a white sky (closed-sphere furnace).
 * cases: caseCount records of 64 words, layout `Case` in shaders/passes/bsdf_test.comp. out receives outWords floats. ms: GPU time, pipeline creation time, table bake GPU and wall time. */
TB_EXPORT tbResult tbTestBsdf(tbContext* c, uint32_t mode, const void* cases, uint32_t caseCount, uint32_t samples, uint32_t width, uint32_t height, uint32_t columns, uint32_t seed, float* out, uint32_t outWords, float* ms);

/* Volume grid bound to a mesh: `name` is the attribute name materials look up ("density", "flame", ...), `texture` a 3D image id from tbImage,
 * `matrix` (row-major 3x4) maps object space to texture coordinates 0..1. The mesh is the bounding surface of the volume. */
typedef struct { const char* name; uint32_t texture, components; float matrix[12]; } tbVolumeGrid;

/* Adaptive subdivision before the mesh is stored. rate: edge length in pixels (space 0) or object units (space 1). frustum as in tbCameraDesc. maxTriangles 0 = 16 million */
typedef struct { uint32_t structSize, space, maxSubdivisions, width, height, cameraType, maxTriangles; float rate, offscreenScale, matrix[12], worldToCamera[12], frustum[4]; } tbDicing;

/* Geometry. ids are chosen by the engine (written to *id); pass an existing id to replace, or 0xffffffff to create. */
typedef struct { const char* name; uint32_t domain, components; const float* data; } tbAttribute; /* domain 0 vertex 1 corner 2 triangle 3 mesh */
typedef struct {
    uint32_t structSize, vertCount, triCount, attributeCount, flags; /* flags: 1 = deforms between frames (fast build + refit) */
    const float* positions;       /* vec3[vertCount] */
    const float* positionsNext;   /* optional: positions at shutter close */
    const uint32_t* indices;      /* 3*triCount */
    const float* cornerNormals;   /* vec3[3*triCount], optional (flat when null) */
    const uint32_t* triMaterial;  /* slot per triangle, optional ; bit 31: flat shaded whatever cornerNormals says */
    const tbAttribute* attributes;
    const char* activeUV;
    float texspaceLoc[3], texspaceSize[3];
    const tbVolumeGrid* grids; uint32_t gridCount; /* optional */
    const tbDicing* dicing; /* optional */
} tbMeshDesc;
typedef struct {
    uint32_t structSize, curveCount, pointCount, attributeCount, shape; /* 0 thick (Catmull-Rom), 1 ribbon (Catmull-Rom, also shaded as a round fibre), 2 thick linear with round ends, 3 point cloud: spheres, curveCount and offsets are ignored */
    const uint32_t* offsets;      /* curveCount+1 */
    const float* points;          /* vec3 */
    const float* pointsNext;
    const float* radii;
    const uint32_t* curveMaterial; /* slot per curve (point clouds: per point), optional */
    const tbAttribute* attributes; /* domain 0 = per point, 2 = per curve, 3 = whole object */
    const char* activeUV;
    float texspaceLoc[3], texspaceSize[3];
} tbCurvesDesc;
TB_EXPORT tbResult tbMesh(tbContext*, const tbMeshDesc*, uint32_t* id);
TB_EXPORT tbResult tbCurves(tbContext*, const tbCurvesDesc*, uint32_t* id);
TB_EXPORT tbResult tbMeshRemove(tbContext*, uint32_t id);

/* GRAY8 is a linear 2D texture whose sampled value is (r,r,r,1). R8 remains (r,0,0,1). */
enum { TB_IMAGE_RGBA8, TB_IMAGE_RGBA16F, TB_IMAGE_RGBA32F, TB_IMAGE_R32F, TB_IMAGE_R8, TB_IMAGE_GRAY8 };
typedef struct {
    uint32_t structSize, width, height, depth; /* depth > 1: volume grid (single channel or rgba) */
    uint32_t format;   /* TB_IMAGE_* */
    uint32_t srgb, mips;
    const void* data;
} tbImageDesc;
TB_EXPORT tbResult tbImage(tbContext*, const tbImageDesc*, uint32_t* id); /* id is the texture slot used in VM code */
TB_EXPORT tbResult tbImageRemove(tbContext*, uint32_t id);

typedef struct { uint32_t structSize, pcSurface, pcAlpha, pcVolume, pcDisplace, flags, passIndex, cryptoHash, maxLobes; float ior; const uint32_t* code; uint32_t codeWords, registers, families; } tbMaterialDesc; /* pcs are relative to code; registers and families (VF_* in vm.glsl) as the compiler counted them, 0 = unknown */
TB_EXPORT tbResult tbMaterial(tbContext*, const tbMaterialDesc*, uint32_t* id);

typedef struct {
    float matrix[12], matrixNext[12], matrixPrev[12]; /* row-major 3x4 */
    uint32_t mesh, materialOffset, materialCount, flags, mask, objectIndex, passObject, cryptoObject, cryptoAsset, lightGroup, particleIndex;
    float random, particleRandom, color[4], duplOrco[3], duplUV[2], objLoc[3], particleLoc[3], particleVel[3], particleAngVel[3], particleAge, particleLifetime, particleSize, terminatorOffset;
    uint32_t receiverSet, blockerSet; /* light linking: set 0..31 this object belongs to, see tbLight */
} tbInstance;
/* replaces the whole instance list; materials[] holds material ids, sliced by materialOffset/materialCount */
TB_EXPORT tbResult tbInstances(tbContext*, const tbInstance* instances, uint32_t count, uint32_t stride, const uint32_t* materials, uint32_t materialCount);
/* Some instances of the last tbInstances call anew: rows (rising) says which ones, values[k] takes the place of instance rows[k] and has its mesh and its materials
   (materialOffset and materialCount are not looked at). Much quicker than sending all when a few of very many move. */
TB_EXPORT tbResult tbInstancesAt(tbContext*, const uint32_t* rows, const tbInstance* values, uint32_t count, uint32_t stride);
/* Per-instance attributes ("@object:name", "@instancer:name") for the instances of the last tbInstances call: 4 floats per name, instance by instance.
   NaN in the first float: that instance does not have the attribute. nameCount 0 removes the table; a new tbInstances call with another count disables it. */
TB_EXPORT tbResult tbInstanceAttributes(tbContext*, const char* const* names, uint32_t nameCount, const float* values, uint32_t instanceCount);

typedef struct {
    float matrix[12]; uint32_t type; /* 0 point 1 spot 2 rect 3 ellipse 4 sun */
    float color[3], power;           /* Blender energy (W; W/m2 for sun), color already includes temperature and exposure */
    float radius, sizeX, sizeY, spread, spotSize, spotBlend, angle;
    uint32_t flags, normalize, mask, material, lightGroup, maxBounces; /* material: light program or ~0 ; flags: gpu::LIGHT_* ; 256, rect and ellipse only: a light portal */
    float factors[4];
    uint32_t receivers, blockers; /* light linking, one bit per set: objects this light shines on, objects that cast shadows from it; 0 = all */
} tbLight;
TB_EXPORT tbResult tbLights(tbContext*, const tbLight* lights, uint32_t count, uint32_t stride);

typedef struct { uint32_t structSize, material; float color[3], strength; uint32_t mapResolution, flags, lightGroup; } tbWorldDesc; /* material ~0: constant; flags: RAY_* kinds that do NOT see the world (0 = visible to all) */
TB_EXPORT tbResult tbWorld(tbContext*, const tbWorldDesc*);

typedef struct {
    uint32_t structSize, type; float matrix[12], matrixNext[12], matrixPrev[12], frustum[4], frustumPrev[4];
    float nearClip, farClip, focusDist, lensRadius, bladeRotation, apertureRatio; uint32_t blades; float pano[4], pano2[4];
    /* frustum already contains border, shift, zoom and pixel aspect. persp: at z = -1, ortho: world units, equisolid: sensor mm,
     * equidistant and mirror ball: film coordinates (-1..1 is the full image). pano: equirect longitude min,max latitude min,max (border applied); fisheye fov, lens mm. */
} tbCameraDesc;
TB_EXPORT tbResult tbCamera(tbContext*, const tbCameraDesc*);

typedef struct {
    uint32_t structSize, width, height, tier, samples, seed;
    /* per-effect knobs; 0xffffffff = tier default */
    uint32_t shadows;      /* 0 off 1 shadow maps 2 ray traced */
    uint32_t ao;           /* 0 off 1 screen space 2 ray traced */
    uint32_t reflections;  /* 0 environment 1 screen space 2 ray traced half res 3 ray traced full res */
    uint32_t indirect;     /* 0 off 1 environment/AO 2 probes 3 ReSTIR GI 4 path traced */
    uint32_t direct;       /* 0 all lights loop 1 RIS 2 ReSTIR DI */
    uint32_t denoiser;     /* 0 none 1 temporal (tiers 1, 2: real time) 2 OIDN 3 OIDN fast 4 NRD RELAX 5 NRD REBLUR 6 built-in temporal 7 temporal path reconstruction (tier 3, consecutive frameIndex values and resetHistory on cuts) 8, 9 OIDN, OIDN fast over the light of several frames (animations of few samples per frame: resetHistory on cuts, another seed per frame) 10 OIDN 3 (tiers 1, 2: real time), which also does the antialiasing and, with antialiasing 2, the upscaling; without it 5. 11 the same with rounded arithmetic, a little faster (for the 3D view). 12 (tiers 1, 2: animations of few samples per frame, as 8) OIDN 3 over the picture of all samples of a frame, which it cleans with the help of the frames before; without it, with a shadow catcher or a panorama 8. With minSamples between 0 and `samples`: every pixel takes minSamples, and up to `samples` where that is not enough: where a surface was not in view in the frame before, or the light changed ; all of them take `samples` with resetHistory 1. Tier default: 2 for tier 3, 5 for real time, none for tier 0. OIDN runs in tbRenderEnd and changes TB_PASS_COMBINED only:
                              the light passes stay as rendered and add up to TB_PASS_NOISY, as in Cycles. Without the library the picture stays noisy and tbGetNotes says so. */
    uint32_t antialiasing; /* 0 none 1 TAA 2 AMD FSR 3.1: real time (tiers 1 and 2) only. Renders width x height; tbReadView hands out outputWidth x outputHeight, up to 3 times as wide. Passes stay at width x height, without antialiasing */
    uint32_t maxBounces, diffuseBounces, glossyBounces, transmissionBounces, transparentBounces, volumeBounces;
    uint32_t flags;        /* gpu::FR_* bits that the host controls, plus ReSTIR options (direct=2): bit 26 compatible neighbors, bit 27 duplication maps */
    float clampDirect, clampIndirect, filterGlossy, textureLodBias, filterWidth, shutterPosition, shutter, exposure;
    uint32_t filterType, volumeSteps, lightCandidates, passMask, aovCount, hasDof;
    float aoDistance, aoFactor, noiseThreshold, shadowCatcherPad;
    uint32_t frameIndex, resetHistory; /* 1: start from nothing. 2, real time only: go on even where materials, textures or the world changed (they do in animations); new light blends in over some frames */
    float mistStart, mistDepth; uint32_t mistFalloff; /* 0 quadratic 1 linear 2 inverse quadratic */
    uint32_t aovValueMask; const uint32_t* aovHashes; /* aovCount FNV-1a hashes of the AOV names, in pass order (TB_PASS_AOV0 + i); bit i set: the pass takes the value input, not the colour */
    uint32_t cryptoLevels; /* RGBA layers per cryptomatte type, 0 = 3 */
    uint32_t minSamples;   /* adaptive sampling (noiseThreshold > 0; tier 3, and stills of tiers 1 and 2 with noiseAfterDenoising) starts to stop pixels here; 0 = from the threshold, as Cycles does */
    uint32_t lightGroupCount; /* TB_PASS_LIGHTGROUP0 + i: the share of the combined image that comes from lights, emitters and world with lightGroup i; at most 64 */
    uint32_t glassShadows; /* light through glass after a diffuse bounce: 0 refracted paths (caustics, as Cycles) 1 tinted straight shadows 2 opaque shadows. Tier 0 is always tinted unless opaque */
    uint32_t subsurface; /* 0 transport inside the object, 1 fast: diffuse shading */
    float filmGlassRoughness; /* with FR_FILM_GLASS: glass up to this roughness is transparent in the film */
    uint32_t noiseAfterDenoising; /* adaptive sampling: 0 noiseThreshold is the noise of each pixel, as in Cycles. 1: it is the noise a denoiser cannot remove (the error of the mean over the
                                     neighbours that look alike), for pictures that are denoised: far fewer samples, the single pixels stay noisy until tbRenderEnd.
                                     2: stills of tiers 1 and 2 with denoiser 2 or 3: OIDN itself is asked at a quarter and at half of the samples. noiseThreshold is then the error allowed
                                     in the finished picture as a screen shows it (1: white). Below 64 samples, or where OIDN cannot share our memory, rule 1 with its own limits takes over.
                                     3: as 2, but then every pixel takes all samples (animations: rule 1 makes foliage shimmer)
                                     4: stills of tiers 1 and 2 without a denoiser: the noise of minSamples samples per pixel in less time, with up to `samples` where the picture is noisy and fewer
                                     where it is clean. noiseThreshold only has to be above 0. Where that gains little, or cannot be used, every pixel takes minSamples; tbRenderSamples then ends
                                     there. The film is complete after tbRenderEnd */
    float samplesOverMean; /* end rendering at the first adaptive check when active pixels have taken this many times the mean sample count.
                              0 disables this limit */
    uint32_t outputWidth, outputHeight; /* antialiasing 2 only: size of the finished picture, at least width x height */
    float upscaleSharpness; /* antialiasing 2, and denoiser 12 (there without enlarging): 0 none to 1 strongest */
} tbSettings;
/* passes, also bit numbers in passMask */
enum { TB_PASS_COMBINED, TB_PASS_DEPTH, TB_PASS_NORMAL, TB_PASS_POSITION, TB_PASS_UV, TB_PASS_VECTOR, TB_PASS_OBJECT_INDEX, TB_PASS_MATERIAL_INDEX, TB_PASS_MIST,
       TB_PASS_DIFF_DIR, TB_PASS_DIFF_IND, TB_PASS_DIFF_COL, TB_PASS_GLOSS_DIR, TB_PASS_GLOSS_IND, TB_PASS_GLOSS_COL, TB_PASS_TRANS_DIR, TB_PASS_TRANS_IND, TB_PASS_TRANS_COL,
       TB_PASS_VOLUME_DIR, TB_PASS_VOLUME_IND, TB_PASS_EMIT, TB_PASS_ENV, TB_PASS_AO, TB_PASS_SHADOW_CATCHER, TB_PASS_DENOISE_ALBEDO, TB_PASS_DENOISE_NORMAL, TB_PASS_NOISY, TB_PASS_SAMPLE_COUNT,
       TB_PASS_CRYPTO_OBJECT, TB_PASS_CRYPTO_MATERIAL, TB_PASS_CRYPTO_ASSET, TB_PASS_AOV0 = 40, TB_PASS_LIGHTGROUP0 = 64 };
TB_EXPORT tbResult tbRenderBegin(tbContext*, const tbSettings*);
TB_EXPORT tbResult tbRenderSamples(tbContext*, uint32_t count, uint32_t* done); /* blocking; call repeatedly, check for cancel between calls */
TB_EXPORT tbResult tbRenderEnd(tbContext*);                                     /* denoise + resolve. Every pass but TB_PASS_COMBINED is final, and can be read, when the last tbRenderSamples returns */
/* Optional, after the materials are set: compiles the large tier 3 kernels in the background while the caller goes on with meshes and images */
TB_EXPORT tbResult tbPrepare(tbContext*);
/* Viewport only. Poll before beginning a new picture. A nonzero pending count means the previous picture can stay on screen. Never waits for a compile, however long the driver needs.
   With bit 31 of tbSettings.flags tbRenderBegin and tbRenderSamples do not either: should a shader be missing after all, they return 7. Begin again later, with resetHistory. */
TB_EXPORT tbResult tbPrepareView(tbContext*, const tbSettings*, uint32_t* pending);
TB_EXPORT tbResult tbViewPicture(tbContext*, const uint16_t** rgba); /* what tbReadView copies, in place: valid until the next call with this context; readable up to a multiple of 16 bytes */
TB_EXPORT tbResult tbViewPacked(tbContext*, const uint32_t** words, uint32_t* count, uint32_t* alpha); /* the same in half the bytes: RGB9E5 per pixel (9 bits each, red lowest, then a shared exponent, bias 15), then if alpha is 1 one byte of it per pixel, four in a word. Valid and readable like tbViewPicture */
/* The finished pictures as an MP4 video (H.264, BT.709), encoded by the graphics card while the caller goes on: tbVideoOpen, tbVideoFrame after the last tbRenderSamples of each picture, tbVideoClose.
 * table: what a colour looks like, tableSize^3 RGB triples in 0..1, red fastest; entry i along a side stands for the scene colour ((512*4096+1)^(i/(tableSize-1)) - 1) / 4096.
 * smallWidth, smallHeight: size of the picture tbVideoFrame returns (binary16 RGBA in scene colours, bottom row first, valid until the next call). sound: an AAC file with ADTS frames, or NULL. Paths are UTF-8.
 * tbVideoTest puts two grey pictures through the encoder and writes nothing (table, sizes of the small picture and paths are not needed): an error says why this card or driver cannot do it.
 * An open video is finished, and can be played, when the context goes away. */
typedef struct { uint32_t structSize, width, height, fpsNum, fpsDen, smallWidth, smallHeight, tableSize; const float* table; const char* path; const char* sound; } tbVideoDesc;
TB_EXPORT tbResult tbVideoTest(tbContext*, const tbVideoDesc*);
TB_EXPORT tbResult tbVideoOpen(tbContext*, const tbVideoDesc*);
TB_EXPORT tbResult tbVideoFrame(tbContext*, const uint16_t** small);
TB_EXPORT tbResult tbVideoClose(tbContext*, uint32_t* frames);
TB_EXPORT tbResult tbReadView(tbContext*, uint16_t* rgba); /* bottom-up combined RGBA, width*height*4 binary16 values */
TB_EXPORT tbResult tbReadPass(tbContext*, uint32_t pass, uint32_t channels, float* out); /* bottom-up rows, width*height*channels */
/* Several passes in one go, without a copy: data[i] points at width*height*channels[i] floats in memory of the library, valid until the call after the next one
 * that reads passes (two calls take turns with two buffers: the caller may copy the passes of one call while the next one is under way, from another thread), or
 * until the next render. NULL: every value is zero (nothing was moved), unless status[i] is an error: that pass cannot be delivered, the others can. */
TB_EXPORT tbResult tbReadPasses(tbContext*, uint32_t count, const uint32_t* passes, const uint32_t* channels, const float** data, tbResult* status);

/* Messages about renders that worked but not as asked (textures reduced to fit, denoiser not available, ...), one per line. out NULL: only *size (bytes needed).
 * Otherwise copies at most *size bytes and forgets the messages. Read it after tbRenderEnd and tbReadPass. */
TB_EXPORT tbResult tbGetNotes(tbContext*, char* out, uint32_t* size);
typedef struct { char name[48]; double ms; uint32_t count; } tbTiming;
/* GPU timestamps are enabled by default for API clients. Disable them to avoid two queries per pass. */
TB_EXPORT tbResult tbSetPassTiming(tbContext*, uint32_t enabled);
TB_EXPORT tbResult tbGetTimings(tbContext*, tbTiming* out, uint32_t* count);

/* Test bench of the material VM: runs one program over an image of `mesh` (brute-force traced, at most 20000 triangles) seen by `camera`. */
typedef struct {
    uint32_t structSize, width, height, kind; /* kind 0 surface (emission) 1 alpha 2 volume 3 displacement 4 world 5 light 6 recorded closures */
    uint32_t pc, codeWords, registers, families, pathFlags, depth, passIndex, imageCount;
    const uint32_t* code;
    const tbMeshDesc* mesh; const tbInstance* instance; const tbCameraDesc* camera; /* mesh and instance may be null for kinds 4 and 5 */
    const tbImageDesc* images; const uint32_t* imageWords;                          /* code[imageWords[i]] receives the slot of images[i] */
    float* out;                   /* 8 floats per pixel, bottom-up: rgb, status (-1 miss, 0 ok, else unknown opcode + 1), second value */
    double pipelineMs, gpuMs;     /* written; pipelineMs is 0 when the pipeline already existed */
} tbVmTest;
/* Measurement: compiles one compute kernel with these specialization constants, past every cache of the library. bytes: its size in a pipeline cache */
TB_EXPORT tbResult tbTestShader(tbContext*, const char* shader, const uint32_t* spec, uint32_t specCount, double* ms, uint64_t* bytes);
TB_EXPORT tbResult tbTestVm(tbContext*, tbVmTest*);
/* Test bench of the denoisers for saved animations, one frame after the other: in 44 bytes a pixel (shaders/passes/film_oidn3.comp), out 4 half floats a pixel, both bottom-up. detailer: its weights, null: Open Image Denoise 3 alone.
 * restart: forget the frames before. base (may be null): the picture of Open Image Denoise 3, which then does not run, and kept (may be null) what it keeps of the frame, 4 half floats a pixel each. exposure: for the detailer, 0: its own. ms: time on the card */
TB_EXPORT tbResult tbTestFilmDenoiser(tbContext*, const char* detailer, uint32_t width, uint32_t height, uint32_t restart, const void* in, const void* base, const void* kept, float exposure, void* out, double* ms);

/* Shader preparation. Pipelines are kept on disk (in cacheDir, per GPU and driver); these calls compile what is not there in the background, on a
 * few threads of lower priority, so that a render finds them ready. Renders use the exact pipeline of their scene when it is ready, else a general
 * one that renders the same picture a little slower while the exact one compiles, and only compile while waiting when neither exists.
 * A plan is what a render will need: tier, mode and what the material compiler reported of each program (world and lights included; code not needed). */
typedef struct { uint32_t pcSurface, pcAlpha, pcVolume, pcDisplace, flags, maxLobes, registers, families; const uint32_t* code; uint32_t codeWords; } tbShaderMaterial; /* code: read during the call; without it the shaders hold every node */
enum { TB_PLAN_LIVE = 1, TB_PLAN_FINAL = 2, TB_PLAN_MOTION = 4, TB_PLAN_PANORAMA = 8, TB_PLAN_DOF = 16, TB_PLAN_GLASS_TINTED = 32, TB_PLAN_LIGHT_PROGRAMS = 64,
       TB_PLAN_LIGHT_GROUPS = 128, TB_PLAN_CATCHER = 256, TB_PLAN_RECONSTRUCT = 512, TB_PLAN_DATA_PASSES = 1024, TB_PLAN_ADAPTIVE = 2048, TB_PLAN_WORLD = 4096, TB_PLAN_MEDIA = 8192, TB_PLAN_FIBRES = 16384,
       TB_PLAN_STILL_CACHE = 32768 /* the light cache for stills is on (tbSettings flags) and indirect light deeper than probes */,
       TB_PLAN_PORTALS = 65536 /* the scene has light portals (tbLight flag 256): shaders with the code for them */ };
typedef struct { uint32_t structSize, tier, flags, materialCount; const tbShaderMaterial* materials; } tbShaderPlan;
/* priority: 2 an edit, 3 a final render, 4 the viewport, 7 anything else (lower first). group != 0: what this group queued earlier and is not
 * asked for now is dropped. Thread-safe, returns at once. */
TB_EXPORT tbResult tbShadersFloor(const uint32_t ops[4]); /* opcodes (one bit each, shared/vm_ops.h) that every shader holds from now on, used or not. The shaders of a scene hold only the nodes it uses, which compiles fast; whoever edits materials would wait for new ones with every new kind of node: then all bits, once */
TB_EXPORT tbResult tbShadersPlan(tbContext*, const tbShaderPlan* plans, uint32_t count, uint32_t priority, uint32_t group);
TB_EXPORT tbResult tbShadersGeneral(tbContext*); /* queues the general set: pipelines that render any scene. Known without a scene */
typedef struct { uint32_t structSize, total, done, queued, running, failed, outside, waited, generalTotal, generalReady; uint64_t diskBytes, diskFiles; } tbShaderStatus;
/* total/done: of the work queued since the queue was last empty. outside: pipelines asked for by renders that no general one covers
 * (TAMBORA_SHADER_CHECK=1, tests). waited: compiles that renders in this process had to wait for. generalReady: of the general set, on disk; counting it reads the folder. */
TB_EXPORT tbResult tbShadersStatus(tbContext*, tbShaderStatus*);
/* Before tbDestroy: drops what is queued in the background, this context prepares nothing more. running: compiles in the driver, which nothing can interrupt; tbDestroy waits
   for them, up to a minute. A process that is about to end leaves a context with some of them behind instead (the library ends the process under them). May be called again. */
TB_EXPORT tbResult tbShadersStop(tbContext*, uint32_t* running);
#ifdef __cplusplus
}
#endif
#endif
