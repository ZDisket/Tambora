// Tiers 1 and 2 (src/render/realtime.cpp, shaders/passes/rt_*.comp): per-frame constants and per-pixel records. Same rules as types.h.
#ifndef TB_RT_TYPES_H
#define TB_RT_TYPES_H
#ifdef __cplusplus
#include "shared/types.h"
namespace tb { namespace gpu {
#endif
const uint RT_PAIRINGS = 2u, RT_PAIR_SIZE = 128u, RT_PAIR_TILES = 4u;
// tbSettings.flags enable these independently. RX_* are also the TAMBORA_RESTIR override bits.
const uint RTS_COMPAT = 1u << 26, RTS_DUP = 1u << 27;
const uint RX_QUADS = 1u, RX_DUP = 4u;
struct RtFrame {
    uint64_t hits, surf, surfPrev, gbuf, di, diPrev, gi, giPrev; // per pixel, see lib/reservoir.glsl
    uint64_t x2, rays, vis, emitK, pairs, tail, shadow, glow, medT;    // x2: first indirect vertex ; rays: GI rays (Path) ; vis: packed transmittance, 2 per pairing ; emitK: exact / mean emission ; tail: light gathered beyond x2 ; glow: emission of media along the GI ray
    uint flags, frame, pairings, restir;
    uvec4 pairXf[2];                                             // per pairing: shift x, shift y, flip bits, tile
    // real time only
    uint64_t sfilm, lit, cache, cacheAcc, color, taa, taaPrev, film; // film: the real one (frameSharp hides it) ; sfilm: SF_SLOTS vec4 per pixel from the sharp path ; lit: 2 x vec4, resampled diffuse and specular light ; color: composed frame
    vec2 jitterPrev; float cellPx, taaAlpha;                         // cellPx: cache cell size in pixels
    uint age, capDI, capGI, tailMod;                                 // age: frames since the history started ; caps: confidence limits ; tailMod: one pixel in tailMod feeds the cache
    uint cacheMask, cacheCap, imgMv, imgNr, imgZ, imgDiff, imgSpec, imgODiff; // storage image slots
    uint imgOSpec, denoiser, filmStride, filmPasses;
    uint imgConf; float cacheMin; uint reshaped; float confCap; /* cacheMin: samples a cell needs before a still, or a sharp path of the 3D view, trusts it ; first frame of a picture after a change: meshes with Mesh.reshaped above `reshaped` took a new pose since the picture before, and no history counts for more than confCap */                                 // history confidence, valid with RTF_CHANGED; last frame's until rt_change ran: RTF_CONF
    uint64_t tiles, tileOf; uint tilesX, tileCap, tileGlobal, tileHidden; // light lists per 8 x 8 tile (lib/rt_tiles.glsl) ; tileOf: per pixel, the list rt_di_init drew from | candidates drawn from the whole scene << 24 ; tileCap: lights a list keeps ; tileGlobal: share of the candidates from the whole scene, in 64ths ; tileHidden (float): factor on the target of lights not on the list
    uint64_t pick, quads; // reciprocal partner per pairing and group table
    uint64_t steps, poses; float poseCap, mirrorLeast; /* stills: least chance of the sharp ray for each of the two sides of clear glass, what it mirrors and what lies behind; 0: by their share */ // meshes that took a new pose since the picture before (real time, first frame of a picture; steps 0: none whose old points are known) ; steps: per pixel, half4: from the surface to where it was then, w 1 known ; poses: a Pose per mesh ; poseCap: as confCap, for their pixels
};
// slots of the sharp path's film: 0-2 as FS_* (colour, albedo, normal of the first surface that is not a mirror), then
const uint SFS_GUIDE = 3u, SFS_SHARP = 4u, SF_SLOTS = 5u; // GUIDE: first hit distance, path length to the first non-mirror surface, its roughness ; SHARP: light seen through mirrors only, never filtered
struct CacheCell { uint key, idle; uvec2 B; float n; uint pad; }; // B: mean radiance arriving from the upper half space (irradiance / pi), indirect part only ; n: samples behind it
const uint CACHE_BITS = 20u; const float CACHE_FIX = 1024.0;
const uint DN_NONE = 0u, DN_RELAX = 1u, DN_REBLUR = 2u, DN_OWN = 3u, DN_OIDN3 = 4u;
const uint RTF_TRACED = 1u, RTF_REALTIME = 2u, RTF_TAIL = 4u, RTF_EMITK = 8u, RTF_DI_OFF = 16u, RTF_GI_OFF = 32u, RTF_HIST_DI = 64u, RTF_HIST_GI = 128u, RTF_CHANGED = 256u, RTF_HALF = 512u, RTF_ENV = 1024u, RTF_OPEN = 2048u, RTF_CONF = 4096u, RTF_GLOW = 8192u, RTF_DIM = 16384u, RTF_DIM_FIRST = 32768u, RTF_STILLCACHE = 65536u, RTF_SETTLED = 131072u, RTF_NOCACHE = 262144u, RTF_FEW = 1u << 19; /* FEW: final renders of tier 1: few samples, and light seen in mirrors and through glass ends in the light cache at the first rough surface */ /* NOCACHE: real time, for measurements: every pixel follows its own path beyond x2 instead of reading the light cache */ /* SETTLED: real time, a later frame of the same picture: nothing has moved since the frame before, whatever the instances say of the picture before */ // DIM: media absorb or scatter; DIM_FIRST: stills, the light of the first surface is dimmed where it is found (real time: in rt_compose); RT.medT holds how much of the first surface is left behind them (vec4, w: mean) // HALF: one GI ray per 2 x 2 pixels ; ENV: indirect light from the background only ; OPEN: no shadows ; CHANGED: something in the scene moved or changed since the last frame
// primary surface as reservoirs and filters see it
struct Pose { uint64_t pos, curve; uint rings, strands; }; // arrays of a mesh in the picture before: positions (0 unknown), and for hair the CurveVtx of its rings, then the strands (Mesh::curve)
struct Surf { vec3 P; uint Ng; vec3 Pl; uint N; uint dsLum; uint af; uint inst; float t; }; // Pl: shadow ray start lifted over the shadow terminator ; dsLum: half2 luminance of diffuse and non-singular specular albedo ; af: alpha unorm16 | SF_* << 16 ; t: distance from the camera
const uint SF_CLEAR = 512u; // partly transparent, nothing sharp to mirror: the sharp ray shows what lies behind
const uint SF_TURNS = 1024u; // clear coat over a rougher gloss in real time: odd pixels hold what the coat mirrors, even ones all other light (mirrorTurn), each with guides of its own for the filter; rt_compose adds the two up
const uint SF_BACK = 2048u, SF_THROUGH = 4096u; // Open Image Denoise 3, clear layers in real time. THROUGH: the lot sent the ray of this pixel to what lies behind ; BACK: to the reflection, though the layer shows mostly what lies behind: rt_pack describes it like its neighbours
const uint SF_LIT_NEAR = 8192u; // lit for the small lamps in a slightly rough mirror alone (nearMirrorEval): a mirror for everything else
const uint SF_SPLIT = 256u; // clear glass in real time: even pixels show what lies behind it, odd ones the reflection, each at twice its share; rt_compose puts them together
const uint SF_VALID = 1u, SF_TRANSMITS = 2u, SF_GI = 4u, SF_SPEC = 8u, SF_LIT = 16u, SF_HALF = 32u;
// Light lists and lighting at half resolution (lib/rt_tiles.glsl, lib/rt_lowres.glsl). LISTS: light candidates come partly from the list of the pixel's tile ; LISTS_NEW: no list yet (first frame) ; LOWRES: one pixel in 2 x 2 is lit, the others take its light (SF_OFF)
const uint RTF_SHARP_ONLY = 1u << 27; // stills: no pixel takes light samples and diffuse rays any more (Frame.rest)
const uint RTF_LISTS = 1u << 24, RTF_LISTS_NEW = 1u << 25, RTF_LOWRES = 1u << 26, SF_OFF = 64u, SF_PEND = 128u; // OFF: this pixel takes its light from a lit neighbour ; PEND: its G ray waits, rt_lowres starts it if no neighbour is alike
const uint RTS_LISTS = 1u << 28, RTS_HALF_LIGHT = 1u << 29, RTS_LATER = 1u << 30, RTS_NO_WAIT = 1u << 31; // tbSettings.flags: optional tile light lists and half-resolution lighting in tiers 1 and 2 ; LATER: denoiser 10 starts in the background, REBLUR until then (tbInfo.starting) ; NO_WAIT: a shader that is not compiled yet ends the call with result 7 instead of being waited for
struct GBuf { vec3 D; float width; uvec2 fd, fs; uint dAlb, sAlb; vec2 pad; }; // D: primary ray ; fd, fs: throughput of the GI ray (diffuse, rough specular) ; albedos RGB9E5 ; pad: (light sample of the last frame changed its visibility, it was tested)
struct ResDI { uint id; vec2 u; float W; float c; float p; };                 // W in (light id, u) measure, 0 = no light ; c: confidence
struct ResGI { vec3 x2; uint n2; uvec2 Lo; float W; float c; uint inst2; uint duplication; }; // duplication: DI/GI scores packed as unorm2x16. W in area measure at x2 ; Lo: diffuse radiance leaving x2
struct X2 { vec3 P; uint n; uvec2 Ld, Ls, Td, Ts, E; float pdf; uint inst; uint kind; uint pad; }; // Ld, Ls: light leaving x2 by its diffuse / other lobes ; Td, Ts: weight of the tail in both ; E: light found directly by the GI ray
const uint X2_NONE = 0u, X2_SURFACE = 1u, X2_TAIL = 2u; // TAIL: the whole rest of the path is in the tail (coloured transparency in the way)
#ifdef __cplusplus
static_assert(sizeof(Surf) == 48); static_assert(sizeof(GBuf) == 48); static_assert(sizeof(ResDI) == 24); static_assert(sizeof(ResGI) == 40); static_assert(sizeof(X2) == 72); static_assert(sizeof(CacheCell) == 24); static_assert(sizeof(RtFrame) % 8 == 0);
}}
#endif
#endif
