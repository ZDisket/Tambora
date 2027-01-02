// Wavefront path state, queues and film access
#ifndef TB_PATH_GLSL
#define TB_PATH_GLSL
#include "lib/common.glsl"
struct HitRec { float t; uint inst, prim; vec2 bary; };
// depths: bits 0-5 total, 6-11 diffuse, 12-17 glossy, 18-23 transmission, 24-31 transparent
struct Path { vec3 O; float pdf; vec3 D; uint flags; vec3 T; uint depths; float width, spread, minPdf, tmin; }; // tmin: transparent surfaces already passed; O stays at the last real vertex so light pdfs keep their reference point
// path flags: bits 0-7 PF_* of the last bounce; category of the first bounce in bits 8-10; others below
const uint CAT_SHIFT = 8u, CAT_NONE = 0u, CAT_DIFFUSE = 1u, CAT_GLOSSY = 2u, CAT_TRANS = 3u, CAT_VOLUME = 4u, CAT_AO = 7u; // AO: shadow request of the ambient occlusion pass
const uint PS_SINGULAR_ONLY = 1u << 11, PS_DIFFUSE_SEEN = 1u << 12, PS_NO_LIGHTS = 1u << 13, PS_AUX_DONE = 1u << 14, PS_SSS_EXIT = 1u << 15, PS_CATCHER_HIT = 1u << 16, PS_GLASS_STRAIGHT = 1u << 17, PS_CAMERA_TRANSPARENT = 1u << 18, PS_LAST = 1u << 19, PS_FILM_GLASS = 1u << 20, PS_CATCHER_PASS = 1u << 21, PS_CATCHER_BG = 1u << 22, PS_NEAR_MIRROR = 1u << 23; // GLASS_STRAIGHT: glass filters instead of bending (lib/glass.glsl) ; FILM_GLASS: only clear glass since the camera ; NEAR_MIRROR: just left a slightly rough mirror, which has the light of small lamps already (lampByLightSample) ; LAST: bounce limit reached, the ray only collects light
const uint RECEIVER_SHIFT = 24u; // bits 24-28: light linking set of the last real vertex
struct ShadowReq { vec3 O; float tmax; vec3 D; uint pixel; vec3 L; uint light; vec3 Ldiff; uint cat; vec2 uv; float width, spread; }; // L: full contribution; Ldiff: diffuse share (passes)
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer HitBuf { HitRec h; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer PathBuf { Path p; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer ShadowBuf { ShadowReq r; };
const uint64_t SZ_HIT = 20ul, SZ_PATH = 64ul, SZ_SHADOW = 80ul;
// counters: uint[16]; indirect args: uint[3] per queue at byte 64
// queue index of this invocation: large queues use rows of 1024 groups (64 wide)
#define QUEUE_INDEX (gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65536u)
// Few paths: each runs alone in a subgroup (32 invocations per path, the first one works). A path then waits for no neighbour that runs another material
// or another branch; the GPU has room for it. rt_args and rt_step write the arguments of slot CNT_WIDE for the queue they move into CNT_CUR (pt_trace and pt_shade, u[4] = 1)
const uint CNT_WIDE = 13u, WIDE_PATHS = 2048u;
uint wideThreads(uint n) { return n <= WIDE_PATHS ? n * 32u : n; }
// Compiled materials in parts (src/render/matgen.h): a dispatch of a sorted queue runs the entries of its sort keys only, from table T that
// rt_gbuf_parts.comp made (entries, runs, then per run its first index in the sorted queue and the entries before it). q: the thread's
// number in the dispatch -> its index in the sorted queue, NONE past the end
uint partEntries(uint64_t T) { return U32(T).v; }
uint partIndex(uint64_t T, uint q) {
    if (q >= U32(T).v) return NONE;
    uint lo = 0u, hi = U32(T + 4ul).v - 1u; while (lo < hi) { const uint m = (lo + hi + 1u) >> 1u; if (U32(T + 12ul + 8ul * m).v <= q) lo = m; else hi = m - 1u; } // the last run starting at or before q
    return U32(T + 8ul + 8ul * lo).v + q - U32(T + 12ul + 8ul * lo).v;
}
const uint CNT_NEXT = 0u, CNT_SHADOW = 1u, CNT_SSS = 2u, CNT_CUR = 3u, CNT_SSS_CUR = 6u, CNT_CATCHER = 7u, CNT_ACTIVE = 8u; // ACTIVE: pixels that have not converged

// Behind a rough bounce (spread grows by 0.25 * roughness per bounce; the G lobes of lib/groups.glsl have roughness >= 0.5) bump detail averages out: the material may run its coarse twin
bool coarseFar(float spread) { return (F.flags & FR_COARSE_FAR) != 0u && spread >= 0.124; }
// px: the slot of a path. With F.wfilm every path sums its light by itself and film_wave.comp takes the sums to the film in the order of the samples: paths of
// the same pixel run side by side in a wavefront of several samples, and the order in which they would reach the film is not the same twice
// What one sample may add: any number of them still adds up to a finite sum. Broken numbers add nothing
vec3 countable(vec3 v) { return finite3(v) ? clamp(v, vec3(-1e30), vec3(1e30)) : vec3(0); }
void filmAdd(uint px, uint slot, vec4 v) { if (!finite3(v.rgb)) return; v.rgb = countable(v.rgb); RwV4 r = RwV4((F.wfilm != 0ul ? F.wfilm : F.film) + 16ul * (uint64_t(px) * F.filmStride + slot)); r.v += v; }
void filmDirect(uint pixel, uint slot, vec4 v) { if (!finite3(v.rgb)) return; v.rgb = countable(v.rgb); RwV4 r = RwV4(F.film + 16ul * (uint64_t(pixel) * F.filmStride + slot)); r.v += v; } // passes that run once per sample and pixel
void filmGroup(uint px, uint group, vec3 v) { if (group < F.lightGroupCount) filmAdd(px, F.lightGroupSlot + group, vec4(v, 0)); }
void filmLight(uint px, uint slot, vec3 v) { if (F.filmPasses != 0u) filmAdd(px, slot, vec4(v, 0)); }
void filmShine(uint px, vec3 v) { if (F.shineSlot != NONE) filmAdd(px, F.shineSlot, vec4(v, 0)); } // light seen in a shiny surface (not through it), once more by itself
// Where a path's light goes. 0: the picture ; 1: it met a shadow catcher (PS_CATCHER_HIT) ; 2: its twin that sees only catchers (PS_CATCHER_PASS). film_resolve divides 1 by 2
uint filmRoute(uint flags) { return (flags & PS_CATCHER_PASS) != 0u ? 2u : (flags & PS_CATCHER_HIT) != 0u ? 1u : 0u; }
void filmBeauty(uint px, uint route, vec4 v) { if (route == 2u) v.a = 0.0; filmAdd(px, route == 0u ? FS_COMBINED : F.catcherSlot + route - 1u, v); }
// Clamp like Cycles (sum of channels against 3 * limit); limit 0 = off
vec3 clampContribution(vec3 L, bool indirect) { float lim = indirect ? F.clampIndirect : F.clampDirect; float s = L.r + L.g + L.b; return lim > 0.0 && s > 3.0 * lim ? L * (3.0 * lim / s) : L; }
#endif
