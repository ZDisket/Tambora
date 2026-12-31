// Shadow rays between a primary surface and a stored light sample or x2
#ifndef TB_RT_VISIBILITY_GLSL
#define TB_RT_VISIBILITY_GLSL
#extension GL_EXT_control_flow_attributes : require
#include "lib/trace.glsl"
#include "lib/reservoir.glsl"
#include "lib/volume_shadow.glsl"
// What media leave of the light on a shadow ray of these tiers: from the grids of mean extinction, not the programs, so it is cheap and free of noise.
vec3 mediaLeft(vec3 O, vec3 D, float tm, uint key) { return (RT.flags & RTF_DIM) == 0u ? vec3(1) : volShadow(O, D, tm, u01(hash2(hash2(key, F.seed), F.sampleIndex)), 8u); }
// Every call of traceShadow carries a copy of the material interpreter, and the driver needs seconds for each: a pass collects its segments and traces them in one loop.
struct Seg { vec3 O, D; float tm; uint kind, blockers; float share; }; // kind: 0 blocked, 1 open, 2 trace, 3 trace and let coloured filters block ; share: of the light that glass on the way only filters
// Rays from a hair strand start where they leave its tube (fibreExit), as in pt_shade; the primary hit of pixel i is still in RT.hits
float hairOut(Surf s, uint i, vec3 w) { if ((F.flags & FR_HAS_FIBRES) == 0u) return 0.0; HitRec h = HitBuf(RT.hits + SZ_HIT * uint64_t(i)).h; return fibreExit(h.inst, h.prim, h.bary, unpackN(s.Ng), w, F.shutterTime); }
Seg segLight(Surf s, uint i, uint id, vec2 u) {
    Seg r = Seg(vec3(0), vec3(0), 0.0, 0u, lightBlockers(id), 0.0); LightSample l = evalLight(id, u, s.P); if (!l.valid) return r; if ((l.flags & LIGHT_CAST_SHADOW) == 0u || (RT.flags & RTF_OPEN) != 0u) { r.kind = 1u; return r; } vec3 Ng = unpackN(s.Ng); r.O = offsetOrigin(dot(l.wi, Ng) < 0.0 ? s.P : s.Pl, Ng, l.wi) + l.wi * min(hairOut(s, i, l.wi), 0.999 * l.dist); r.kind = 2u; r.share = surfGlassShare(s, -GBUF(i).D, l.wi);
    if (l.dist >= 1e29) { r.D = l.wi; r.tm = 1e30; return r; } vec3 to = s.P + l.wi * l.dist - r.O; float d = length(to); r.D = to / max(d, 1e-20); r.tm = d * (1.0 - 1e-4); return r; // aimed from the lifted origin, or the ray overshoots a slanted emitter and hits it
}
// Segment to x2. Light through coloured filters is gathered by the pixel's own path (X2_TAIL), never reused.
Seg segX2(Surf s, uint i, vec3 x2, vec3 n2) { vec3 w = safeNormalize(x2 - s.P, n2), O = offsetOrigin(s.P, unpackN(s.Ng), w) + w * min(hairOut(s, i, w), 0.999 * distance(x2, s.P)), D = offsetOrigin(x2, n2, -w) - O; float d = length(D); return Seg(O, D / max(d, 1e-20), d * (1.0 - 1e-4), 3u, ~0u, 0.0); }
vec3 traceSeg(Seg s, float width) { if (s.kind < 2u) return vec3(s.kind); 
#ifdef GLASS
    vec3 T = traceGlass(s.O, s.D, s.tm, width, 0.0, s.share, s.blockers);
#else
    vec3 T = traceShadowLinked(s.O, s.D, 0.0, s.tm, width, 0.0, s.blockers);
#endif
    return s.kind == 3u && maxc(T) - minc(T) > 0.02 ? vec3(0) : T; }
#endif
