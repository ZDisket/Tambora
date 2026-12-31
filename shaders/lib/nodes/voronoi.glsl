// Voronoi texture. Ported from Blender 5.3.1 Cycles kernel/svm/voronoi.h, Copyright 2011-2022 Blender Foundation, Apache-2.0, with code
// Copyright 2013 Inigo Quilez, MIT (docs/THIRD_PARTY.md). Changed: GLSL, the four dimension variants merged into one over vec4.
#ifndef TB_NODES_VORONOI
#define TB_NODES_VORONOI
#include "lib/nodes/noise.glsl"
struct VoroP { uint dims, metric; float expo, smoothness, randomness; };
vec4 voroHash(uint d, ivec4 cell) {
    if (d == 1u) return vec4(hf1(float(cell.x)), 0, 0, 0);
    if (d == 2u) return vec4(pcg2(cell.xy), 0, 0);
    if (d == 3u) return vec4(pcg3(cell.xyz), 0);
    return pcg4(cell);
}
vec3 voroColor(uint d, ivec4 cell) {
    if (d == 1u) { float x = float(cell.x); return vec3(hf1(x), hf2(x, 1.0), hf2(x, 2.0)); }
    if (d == 2u) return pcg3(ivec3(cell.xy, 0));
    if (d == 3u) return pcg3(cell.xyz);
    return pcg4(cell).xyz;
}
float voroDist(VoroP q, vec4 v) {
    v = abs(v);
    if (q.dims == 1u) return v.x;
    if (q.metric == 0u) return length(v);
    if (q.metric == 1u) return v.x + v.y + v.z + v.w;
    if (q.metric == 2u) return max(max(v.x, v.y), max(v.z, v.w));
    float s = 0.0; for (uint i = 0u; i < q.dims; i++) s += cpow(v[i], q.expo);
    return cpow(s, 1.0 / q.expo);
}
// neighbour k of a (2r+1)^dims window, x fastest (the smooth variant depends on this order)
ivec4 voroCell(uint d, int k, int r) { int n = 2 * r + 1; ivec4 c = ivec4(k % n, (k / n) % n, (k / (n * n)) % n, k / (n * n * n)) - r; return ivec4(c.x, d > 1u ? c.y : 0, d > 2u ? c.z : 0, d > 3u ? c.w : 0); }
int voroCount(uint d, int r) { int n = 2 * r + 1, c = n; for (uint i = 1u; i < d; i++) c *= n; return c; }
struct VoroO { float dist; vec3 color; vec4 pos; };
// feature: 0 F1, 1 F2, 2 smooth F1
VoroO voroF(VoroP q, uint feature, vec4 coord) {
    vec4 cf = floor(coord), loc = coord - cf; ivec4 C = ivec4(cf); uint d = q.dims; VoroO o;
    if (feature == 2u) {
        float sd = 0.0, h = -1.0; vec3 sc = vec3(0); vec4 sp = vec4(0); int n = voroCount(d, 2);
        for (int k = 0; k < n; k++) {
            ivec4 off = voroCell(d, k, 2); vec4 p = vec4(off) + voroHash(d, C + off) * q.randomness;
            float dd = voroDist(q, p - loc);
            h = h == -1.0 ? 1.0 : smooth01(0.5 + 0.5 * (sd - dd) / q.smoothness);
            float cor = q.smoothness * h * (1.0 - h);
            sd = mix(sd, dd, h) - cor; cor /= 1.0 + 3.0 * q.smoothness;
            sc = mix(sc, voroColor(d, C + off), h) - cor; sp = mix(sp, p, h) - cor;
        }
        o.dist = sd; o.color = sc; o.pos = cf + vec4(sp.x, d > 1u ? sp.y : 0.0, d > 2u ? sp.z : 0.0, d > 3u ? sp.w : 0.0); return o;
    }
    float d1 = FLT_BIG, d2 = FLT_BIG; ivec4 o1 = ivec4(0), o2 = ivec4(0); vec4 p1 = vec4(0), p2 = vec4(0); int n = voroCount(d, 1);
    for (int k = 0; k < n; k++) {
        ivec4 off = voroCell(d, k, 1); vec4 p = vec4(off) + voroHash(d, C + off) * q.randomness; float dd = voroDist(q, p - loc);
        if (dd < d1) { d2 = d1; o2 = o1; p2 = p1; d1 = dd; o1 = off; p1 = p; }
        else if (dd < d2) { d2 = dd; o2 = off; p2 = p; }
    }
    if (feature == 1u) { d1 = d2; o1 = o2; p1 = p2; }
    o.dist = d1; o.color = voroColor(d, C + o1); o.pos = p1 + cf; return o;
}
// mode 0: distance to the cell edge; 1: n-sphere radius
float voroEdge(VoroP q, uint mode, vec4 coord) {
    vec4 cf = floor(coord), loc = coord - cf; ivec4 C = ivec4(cf); uint d = q.dims; int n = voroCount(d, 1);
    if (d == 1u && mode == 0u) { float h = q.randomness, m = hf1(cf.x) * h; return min(abs((m - 1.0 + hf1(cf.x - 1.0) * h) / 2.0 - loc.x), abs((m + 1.0 + hf1(cf.x + 1.0) * h) / 2.0 - loc.x)); }
    float best = FLT_BIG; vec4 c0 = vec4(0); ivec4 o0 = ivec4(0);
    for (int k = 0; k < n; k++) { ivec4 off = voroCell(d, k, 1); vec4 p = vec4(off) + voroHash(d, C + off) * q.randomness - loc; float dd = dot(p, p); if (dd < best) { best = dd; c0 = p; o0 = off; } }
    best = FLT_BIG;
    for (int k = 0; k < n; k++) {
        ivec4 off = voroCell(d, k, 1);
        if (mode == 1u) { if (off == ivec4(0)) continue; off += o0; }
        vec4 p = vec4(off) + voroHash(d, C + off) * q.randomness - loc, e = p - c0; float dd = dot(e, e);
        if (mode == 1u) best = min(best, dd);
        else if (dd > 0.0001) best = min(best, dot((c0 + p) / 2.0, normalize(e)));
    }
    return mode == 1u ? sqrt(best) / 2.0 : best;
}
// The usual cases on their own, with straight distances: F1 and F2 in two and three dimensions, the distance to the edge in three. The general
// functions above ask for dimension and metric in every cell and carry colour, cell and position of the best two; here only the numbers of the
// cells go round, and distances are compared as squares. The same cells and the same results (Apple M5, a film shot: 8 % of the G-buffer pass).
#define VORO_NEXT2(o) { o.x++; if (o.x > 1) { o.x = -1; o.y++; } }
#define VORO_NEXT3(o) { VORO_NEXT2(o) if (o.y > 1) { o.y = -1; o.z++; } }
#define VORO_KEEP(d, k) { bool first = d < d1, next = d < d2; d2 = first ? d1 : next ? d : d2; c2 = first ? c1 : next ? k : c2; d1 = first ? d : d1; c1 = first ? k : c1; }
VoroO voroF2D(float r, bool second, vec2 coord) {
    vec2 cf = floor(coord), loc = coord - cf; ivec2 C = ivec2(cf), o = ivec2(-1); float d1 = FLT_BIG, d2 = FLT_BIG; int c1 = 0, c2 = 0;
    for (int k = 0; k < 9; k++) { vec2 v = vec2(o) + pcg2(C + o) * r - loc; float d = dot(v, v); VORO_KEEP(d, k) VORO_NEXT2(o) }
    const int k = second ? c2 : c1; o = ivec2(k % 3, k / 3) - 1; return VoroO(sqrt(second ? d2 : d1), pcg3(ivec3(C + o, 0)), vec4(vec2(o) + pcg2(C + o) * r + cf, 0, 0));
}
VoroO voroF3D(float r, bool second, vec3 coord) {
    vec3 cf = floor(coord), loc = coord - cf; ivec3 C = ivec3(cf), o = ivec3(-1); float d1 = FLT_BIG, d2 = FLT_BIG; int c1 = 0, c2 = 0;
    for (int k = 0; k < 27; k++) { vec3 v = vec3(o) + pcg3(C + o) * r - loc; float d = dot(v, v); VORO_KEEP(d, k) VORO_NEXT3(o) }
    const int k = second ? c2 : c1; o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1; const vec3 h = pcg3(C + o); return VoroO(sqrt(second ? d2 : d1), h, vec4(vec3(o) + h * r + cf, 0));
}
float voroEdge3D(float r, vec3 coord) {
    vec3 cf = floor(coord), loc = coord - cf, c0 = vec3(0); ivec3 C = ivec3(cf), o = ivec3(-1); float best = FLT_BIG;
    for (int k = 0; k < 27; k++) { vec3 v = vec3(o) + pcg3(C + o) * r - loc; float d = dot(v, v); if (d < best) { best = d; c0 = v; } VORO_NEXT3(o) }
    best = FLT_BIG; o = ivec3(-1);
    for (int k = 0; k < 27; k++) { vec3 v = vec3(o) + pcg3(C + o) * r - loc, e = v - c0; if (dot(e, e) > 0.0001) best = min(best, dot((c0 + v) / 2.0, normalize(e))); VORO_NEXT3(o) }
    return best;
}
// feature: 0 F1, 1 F2, 2 smooth F1, 3 distance to edge, 4 n-sphere radius. Returns distance (or radius), colour, position, w.
VoroO voronoiTex(uint dims, uint feature, uint metric, bool normalizeIt, vec3 v, float w, float scale, float detail, float rough, float lac, float smoothness, float expo, float randomness) {
    detail = clamp(detail, 0.0, 15.0); rough = saturate(rough);
    VoroP q = VoroP(dims, metric, expo, clamp(smoothness / 2.0, 0.0, 0.5), saturate(randomness));
    vec4 p = (dims == 1u ? vec4(w, 0, 0, 0) : dims == 2u ? vec4(v.xy, 0, 0) : dims == 3u ? vec4(v, 0) : vec4(v, w)) * scale;
    VoroO o = VoroO(0.0, vec3(0), vec4(0)), c;
    if (feature == 4u) { o.dist = voroEdge(q, 1u, p); return o; }
    if (feature == 2u && q.smoothness == 0.0) feature = 0u;
    const bool straight = metric == 0u && feature < 2u; bool edge = feature == 3u, single = detail == 0.0 || rough == 0.0; float half_ = 0.5 + 0.5 * q.randomness, amp = 1.0, s = 1.0, rmd = detail - floor(detail);
    float maxDist = edge ? half_ : voroDist(q, vec4(half_, dims > 1u ? half_ : 0.0, dims > 2u ? half_ : 0.0, dims > 3u ? half_ : 0.0)) * (feature == 1u ? 2.0 : 1.0);
    float maxAmp = edge ? maxDist : 0.0; if (edge) o.dist = 8.0;
    for (int i = 0; i <= int(ceil(detail)); i++) {
        if (edge) { if (dims == 3u) c.dist = voroEdge3D(q.randomness, p.xyz * s); else c.dist = voroEdge(q, 0u, p * s); c.color = vec3(0); c.pos = vec4(0); }
        else if (straight && dims == 2u) c = voroF2D(q.randomness, feature == 1u, p.xy * s);
        else if (straight && dims == 3u) c = voroF3D(q.randomness, feature == 1u, p.xyz * s);
        else c = voroF(q, feature, p * s);
        if (single) { if (!edge) maxAmp = 1.0; o = c; break; }
        bool rem = float(i) > detail; float la = edge ? mix(maxAmp, maxDist / s, amp) : maxAmp + amp;
        if (edge) { float ld = mix(o.dist, min(o.dist, c.dist / s), amp); o.dist = rem ? mix(o.dist, min(o.dist, ld), rmd) : ld; }
        else {
            vec4 lp = mix(o.pos, c.pos / s, amp); float k = rem ? rmd : 1.0;
            o.dist += c.dist * amp * k; o.color += c.color * amp * k; o.pos = rem ? mix(o.pos, lp, rmd) : lp;
        }
        maxAmp = rem ? mix(maxAmp, la, rmd) : la; s *= lac; amp *= rough;
    }
    if (normalizeIt) { if (edge) o.dist /= maxAmp; else { o.dist /= maxAmp * maxDist; o.color /= maxAmp; } }
    if (!edge) { o.pos = scale != 0.0 ? o.pos / scale : vec4(0); if (dims == 1u) o.pos = vec4(0, 0, 0, o.pos.x); }
    return o;
}
#endif
