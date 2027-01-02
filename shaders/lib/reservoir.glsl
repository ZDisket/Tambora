// Records, target functions and pairing of the resampled tiers. No material code in here.
// A light sample is (light id, u) with u uniform in the unit square: that measure belongs to no receiver, so reuse needs no Jacobian.
// An indirect sample is a point x2 in area measure, for the same reason.
#ifndef TB_RESERVOIR_GLSL
#define TB_RESERVOIR_GLSL
#include "lib/lights.glsl"
#include "lib/path.glsl"
#include "shared/rt_types.h"
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer RtRef { RtFrame r; };
#define RT RtRef(F.rt).r
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer SurfRef { Surf v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer GBufRef { GBuf v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer DiRef { ResDI v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer GiRef { ResGI v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer X2Ref { X2 v; };
#define SURF(base, i) SurfRef((base) + 48ul * uint64_t(i)).v
#define GBUF(i) GBufRef(RT.gbuf + 48ul * uint64_t(i)).v
#define DI(base, i) DiRef((base) + 24ul * uint64_t(i)).v
#define GI(base, i) GiRef((base) + 40ul * uint64_t(i)).v
#define X2R(i) X2Ref(RT.x2 + 72ul * uint64_t(i)).v

// 3 x 18 bit mantissa, 10 bit shared exponent: accurate enough to average thousands of frames, no overflow at bright suns
uvec2 packC(vec3 c) {
    c = max(c, vec3(0)); float m = maxc(c); if (!(m > 1e-30) || !finite1(m)) return uvec2(0); int e; frexp(m, e);
    uvec3 q = min(uvec3(ldexp(c, ivec3(18 - e)) + 0.5), uvec3(262143u)); return uvec2(q.x | q.y << 18, q.y >> 14 | q.z << 4 | uint(e + 512) << 22);
}
vec3 unpackC(uvec2 v) { if (v.y == 0u) return vec3(0); return ldexp(vec3(v.x & 262143u, v.x >> 18 | (v.y & 15u) << 14, v.y >> 4 & 262143u), ivec3(int(v.y >> 22) - 512 - 18)); }
uint packE5(vec3 c) { // RGB9E5
    c = clamp(c, vec3(0), vec3(65408.0)); float m = maxc(c); int e = max(-16, m > 0.0 ? int(floor(log2(m))) : -16) + 16; float d = exp2(float(e - 24)); if (floor(m / d + 0.5) >= 512.0) { d *= 2.0; e++; } uvec3 q = uvec3(floor(c / d + 0.5)); return q.x | q.y << 9 | q.z << 18 | uint(e) << 27;
}
vec3 unpackE5(uint v) { return vec3(v & 511u, v >> 9 & 511u, v >> 18 & 511u) * exp2(float(v >> 27) - 24.0); }

const uint EMITK_OWN = 1u << 27; // in RtFrame.emitK, never written by packE5: this value of a partner's light sample is the one the partner found itself
uint surfFlags(Surf s) { return s.af >> 16; }
bool mirrorTurn(ivec2 c) { return ((c.x + c.y) & 1) != 0; } // SF_TURNS: this pixel holds what the coat mirrors, its four neighbours all other light
float surfAlpha(Surf s) { return float(s.af & 0xffffu) / 65535.0; }
vec3 surfWo(Surf s, vec3 eye) { return safeNormalize(eye - s.P, unpackN(s.Ng)); }

// Tail light of pixel i, per light group: slot 0 holds all of it
uint tailStride() { return (RT.flags & RTF_REALTIME) != 0u ? 1u : 1u + F.lightGroupCount; }
vec3 tailLight(uint i, uint slot) { return V4(RT.tail + 16ul * (uint64_t(i) * tailStride() + slot)).v.rgb; }

// --- target functions: luminance of the reflected light with a simplified material ---
// Any function works as long as it is positive wherever the surface can reflect (direct light) and zero where the ray sampler never goes (indirect).
float proxyBsdf(Surf s, vec3 wo, vec3 wi, vec2 k, bool rays) { // k: factors on diffuse and specular
    vec3 N = unpackN(s.N), Ng = unpackN(s.Ng); vec2 ds = unpackHalf2x16(s.dsLum) * k; float c = dot(N, wi), g = dot(Ng, wi); uint f = surfFlags(s);
    if (g <= 0.0) return (f & SF_TRANSMITS) != 0u ? (rays ? max(-c, 0.0) : max(abs(c), 0.05)) * 0.5 * (ds.x + ds.y) * INV_PI : 0.0;
    if (rays && c <= 0.0) return 0.0; c = max(c, rays ? 0.0 : 0.05); float a = max(surfAlpha(s), 0.05); if (rays && a < 0.25) return c * (ds.x + 0.05 * ds.y) * INV_PI; // sharp lobes have their own ray
    float nh = saturate(dot(N, safeNormalize(wo + wi, N))), a2 = a * a, D = a2 / (PI * sqr(nh * nh * (a2 - 1.0) + 1.0)); return c * (ds.x * INV_PI + ds.y * D * 0.25 + 0.05 * (ds.x + ds.y) * INV_PI);
}
// glassShare (lib/glass.glsl) with the simplified material: light samples and the first bounce ray split the light behind glass alike
float surfGlassShare(Surf s, vec3 wo, vec3 wi) {
    if ((F.flags & FR_GLASS_TINTED) == 0u) return 0.0; vec2 ds = unpackHalf2x16(s.dsLum); if (dot(unpackN(s.Ng), wi) <= 0.0) return ds.x / max(ds.x + ds.y, 1e-20);
    vec3 N = unpackN(s.N); float a2 = sqr(max(surfAlpha(s), 0.05)), nh = saturate(dot(N, safeNormalize(wo + wi, N))), d = ds.x * INV_PI; return d / max(d + ds.y * a2 / (PI * sqr(nh * nh * (a2 - 1.0) + 1.0)) * 0.25, 1e-20);
}
float targetDI(Surf s, vec3 wo, uint id, vec2 u, out LightSample l) {
    l = evalLight(id, u, s.P); if (!l.valid || !lightReaches(id, l.flags, getInst(s.inst).linkSets & 31u)) return 0.0; bool back = dot(unpackN(s.Ng), l.wi) <= 0.0;
    float p = lum(l.Le) * proxyBsdf(s, wo, l.wi, vec2(l.factors.x * lum(l.toDiffuse), back ? l.factors.z * lum(l.toTransmit) : l.factors.y * lum(l.toGlossy)), false) / l.pdf * l.aim; return finite1(p) ? p : 0.0;
}
// geometry term between a receiver and x2 ; 0 from behind
float geomX2(vec3 P, ResGI r, out vec3 wi, out float d) { vec3 v = r.x2 - P; float d2 = dot(v, v); d = sqrt(d2); wi = v / max(d, 1e-20); return d2 > 0.0 ? max(-dot(unpackN(r.n2), wi), 0.0) / d2 : 0.0; }
float targetGI(Surf s, vec3 wo, ResGI r) { vec3 wi; float d, g = geomX2(s.P, r, wi, d); if (g <= 0.0) return 0.0; float p = lum(unpackC(r.Lo)) * proxyBsdf(s, wo, wi, vec2(1), true) * g; return finite1(p) ? p : 0.0; }
// Reconnecting to a very close x2 blows up (corners). Lin 2026: compare the sampling footprint at x2 with the primary one.
bool reconnectable(Surf s, vec3 wo, ResGI r) { vec3 wi; float d, g = geomX2(s.P, r, wi, d); float c0 = max(dot(unpackN(s.Ng), wo), 0.05); return g * max(abs(dot(unpackN(s.N), wi)), 1e-4) * 8e-4 * s.t * s.t <= c0; }

// --- pairs: an involution, if j = pair(i) then i = pair(j) ---
uint partnerStride() { return (RT.flags & RTF_LOWRES) != 0u ? (F.width + 1u) / 2u : F.width; }
int pairOf(ivec2 px, uint k) { // -1: no partner
    if ((RT.restir & RX_QUADS) != 0u) return int(U32(RT.pick + 4ul * (uint64_t(uint(px.y) * partnerStride() + uint(px.x)) * RT_PAIRINGS + k)).v); // chosen by rt_quads.comp
    uvec4 x = RT.pairXf[k]; ivec2 m = ivec2(int(RT_PAIR_SIZE) - 1), q = (px + ivec2(x.xy)) & m; if ((x.z & 1u) != 0u) q.x = m.x - q.x; if ((x.z & 2u) != 0u) q.y = m.y - q.y; if ((x.z & 4u) != 0u) q = q.yx;
    uint v = U32(RT.pairs + 4ul * (x.w * RT_PAIR_SIZE * RT_PAIR_SIZE + uint(q.y) * RT_PAIR_SIZE + uint(q.x))).v; ivec2 o = ivec2(int(v & 0xffffu), int(v >> 16)) - 32768;
    if ((x.z & 4u) != 0u) o = o.yx; if ((x.z & 1u) != 0u) o.x = -o.x; if ((x.z & 2u) != 0u) o.y = -o.y; if (o == ivec2(0)) return -1;
    ivec2 p = px + o; return any(lessThan(p, ivec2(0))) || p.x >= int(F.width) || p.y >= int(F.height) ? -1 : p.y * int(F.width) + p.x;
}
bool pairOk(Surf a, Surf b) { // symmetric, looks at surfaces only
    uint fa = surfFlags(a), fb = surfFlags(b); if ((fa & fb & SF_VALID) == 0u || ((fa ^ fb) & (SF_TRANSMITS | SF_GI)) != 0u || dot(unpackN(a.N), unpackN(b.N)) < 0.906 || dot(unpackN(a.Ng), unpackN(b.Ng)) < 0.8) return false;
    vec3 d = b.P - a.P; float lim = 0.01 * min(a.t, b.t); return abs(dot(unpackN(a.Ng), d)) < lim && abs(dot(unpackN(b.Ng), d)) < lim;
}
vec3 eyePos(uint i) { Surf s = SURF(RT.surf, i); return s.P - GBUF(i).D * s.t; }
#define VIS(i, k) RwU32(RT.vis + 4ul * (uint64_t(i) * 6ul + uint64_t(k))).v // 0: own light sample ; 1, 2: partner's light sample ; 3, 4: partner's x2
#endif
