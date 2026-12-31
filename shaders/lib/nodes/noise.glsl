// Hashes, Perlin noise and its fractals, white noise. Ported from Blender 5.3.1 Cycles: util/hash.h, kernel/svm/{noise,fractal_noise,noisetex,white_noise}.h,
// Copyright 2011-2022 Blender Foundation, Apache-2.0 (docs/THIRD_PARTY.md). Noise is after OSL / Ken Perlin, the integer hash after Bob Jenkins (lookup3),
// PCG from "Hash Functions for GPU Rendering", JCGT 2020. Changed: GLSL, dimensions merged into one function family over vec4, corners hashed 4 at a time.
// Perlin noise (kernel/svm/noise.h): BSD-3-Clause, Copyright 2009-2010 Sony Pictures Imageworks Inc., et al.
#ifndef TB_NODES_NOISE
#define TB_NODES_NOISE
#include "lib/nodes/math.glsl"
#define JROT(x, k) (((x) << (k)) | ((x) >> (32 - (k))))
#define JMIX(a, b, c) { a -= c; a ^= JROT(c, 4); c += b; b -= a; b ^= JROT(a, 6); a += c; c -= b; c ^= JROT(b, 8); b += a; a -= c; a ^= JROT(c, 16); c += b; b -= a; b ^= JROT(a, 19); a += c; c -= b; c ^= JROT(b, 4); b += a; }
#define JFIN(a, b, c) { c ^= b; c -= JROT(b, 14); a ^= c; a -= JROT(c, 11); b ^= a; b -= JROT(a, 25); c ^= b; c -= JROT(b, 16); a ^= c; a -= JROT(c, 4); b ^= a; b -= JROT(a, 14); c ^= b; c -= JROT(b, 24); }
uint jhash1(uint x) { uint a = 0xdeadbeefu + 4u + 13u, b = a, c = a; a += x; JFIN(a, b, c) return c; }
uint jhash2(uint x, uint y) { uint a = 0xdeadbeefu + 8u + 13u, b = a, c = a; b += y; a += x; JFIN(a, b, c) return c; }
uint jhash3(uint x, uint y, uint z) { uint a = 0xdeadbeefu + 12u + 13u, b = a, c = a; c += z; b += y; a += x; JFIN(a, b, c) return c; }
uint jhash4(uint x, uint y, uint z, uint w) { uint a = 0xdeadbeefu + 16u + 13u, b = a, c = a; a += x; b += y; c += z; JMIX(a, b, c) a += w; JFIN(a, b, c) return c; }
uvec4 jhash2v(uvec4 x, uvec4 y) { uvec4 a = uvec4(0xdeadbeefu + 8u + 13u), b = a, c = a; b += y; a += x; JFIN(a, b, c) return c; }
uvec4 jhash3v(uvec4 x, uvec4 y, uvec4 z) { uvec4 a = uvec4(0xdeadbeefu + 12u + 13u), b = a, c = a; c += z; b += y; a += x; JFIN(a, b, c) return c; }
uvec4 jhash4v(uvec4 x, uvec4 y, uvec4 z, uvec4 w) { uvec4 a = uvec4(0xdeadbeefu + 16u + 13u), b = a, c = a; a += x; b += y; c += z; JMIX(a, b, c) a += w; JFIN(a, b, c) return c; }
float uincl(uint n) { return float(n) * (1.0 / 4294967295.0); }
float hf1(float a) { return uincl(jhash1(floatBitsToUint(a))); }
float hf2(float a, float b) { return uincl(jhash2(floatBitsToUint(a), floatBitsToUint(b))); }
float hf3(float a, float b, float c) { return uincl(jhash3(floatBitsToUint(a), floatBitsToUint(b), floatBitsToUint(c))); }
float hf4(float a, float b, float c, float d) { return uincl(jhash4(floatBitsToUint(a), floatBitsToUint(b), floatBitsToUint(c), floatBitsToUint(d))); }
vec2 pcg2(ivec2 v) { v = v * 1664525 + 1013904223; v.x += v.y * 1664525; v.y += v.x * 1664525; v = v ^ (v >> 16); v.x += v.y * 1664525; v.y += v.x * 1664525; return vec2(v & 0x7fffffff) * (1.0 / 2147483647.0); }
vec3 pcg3(ivec3 v) { v = v * 1664525 + 1013904223; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v = v ^ (v >> 16); v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return vec3(v & 0x7fffffff) * (1.0 / 2147483647.0); }
vec4 pcg4(ivec4 v) {
    v = v * 1664525 + 1013904223; v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z; v = v ^ (v >> 16);
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z; return vec4(v & 0x7fffffff) * (1.0 / 2147483647.0);
}
vec4 whiteNoise(uint dims, vec3 v, float w) { // value, colour
    if (dims == 1u) return vec4(hf1(w), hf1(w), hf2(w, 1.0), hf2(w, 2.0));
    if (dims == 2u) return vec4(hf2(v.x, v.y), hf2(v.x, v.y), hf3(v.x, v.y, 1.0), hf3(v.x, v.y, 2.0));
    if (dims == 3u) return vec4(hf3(v.x, v.y, v.z), hf3(v.x, v.y, v.z), hf4(v.x, v.y, v.z, 1.0), hf4(v.x, v.y, v.z, 2.0));
    return vec4(hf4(v.x, v.y, v.z, w), hf4(v.x, v.y, v.z, w), hf4(v.z, v.x, w, v.y), hf4(w, v.z, v.y, v.x));
}
#ifndef VM_NO_NOISE_NODES
vec4 fade4(vec4 t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
vec4 negIf(vec4 v, uvec4 h, uint bit) { return uintBitsToFloat(floatBitsToUint(v) ^ (((h >> bit) & 1u) << 31)); }
vec4 grad2v(uvec4 h, vec4 x, vec4 y) { bvec4 c = lessThan(h & 7u, uvec4(4)); return negIf(mix(y, x, c), h, 0u) + negIf(2.0 * mix(x, y, c), h, 1u); }
vec4 grad3v(uvec4 h, vec4 x, vec4 y, float z) {
    h &= 15u; vec4 u = mix(y, x, lessThan(h, uvec4(8)));
    vec4 vt = mix(vec4(z), x, equal(h & 13u, uvec4(12)));
    return negIf(u, h, 0u) + negIf(mix(vt, y, lessThan(h, uvec4(4))), h, 1u);
}
vec4 grad4v(uvec4 h, vec4 x, vec4 y, float z, float w) {
    h &= 31u; return negIf(mix(y, x, lessThan(h, uvec4(24))), h, 0u) + negIf(mix(vec4(z), y, lessThan(h, uvec4(16))), h, 1u) + negIf(mix(vec4(w), vec4(z), lessThan(h, uvec4(8))), h, 2u);
}
float bimix(vec4 g, vec2 f) { vec2 a = mix(g.xz, g.yw, f.x); return mix(a.x, a.y, f.y); }
float grad1(uint h, float x) { float g = float(1u + (h & 7u)); return ((h & 8u) != 0u ? -g : g) * x; }
// signed noise in [-1, 1]; the unused components of p are ignored
float snoise(uint dims, vec4 p) {
    p = cfmod4(p, 100000.0) + 0.5 * vec4(greaterThanEqual(abs(p), vec4(1000000.0)));
    vec4 i = floor(p), f = p - i, u = fade4(f); ivec4 I = ivec4(i);
    if (dims == 1u) return 0.25 * mix(grad1(jhash1(uint(I.x)), f.x), grad1(jhash1(uint(I.x + 1)), f.x - 1.0), u.x);
    uvec4 X = uvec4(ivec4(I.x) + ivec4(0, 1, 0, 1)), Y = uvec4(ivec4(I.y) + ivec4(0, 0, 1, 1));
    vec4 fx = f.x - vec4(0, 1, 0, 1), fy = f.y - vec4(0, 0, 1, 1);
    if (dims == 2u) return 0.6616 * bimix(grad2v(jhash2v(X, Y), fx, fy), u.xy);
    uvec4 Z0 = uvec4(I.z), Z1 = uvec4(I.z + 1);
    if (dims == 3u) return 0.9820 * mix(bimix(grad3v(jhash3v(X, Y, Z0), fx, fy, f.z), u.xy), bimix(grad3v(jhash3v(X, Y, Z1), fx, fy, f.z - 1.0), u.xy), u.z);
    float r[2];
    for (int k = 0; k < 2; k++) {
        uvec4 W = uvec4(I.w + k); float w = f.w - float(k);
        r[k] = mix(bimix(grad4v(jhash4v(X, Y, Z0, W), fx, fy, f.z, w), u.xy), bimix(grad4v(jhash4v(X, Y, Z1, W), fx, fy, f.z - 1.0, w), u.xy), u.z);
    }
    return 0.8344 * mix(r[0], r[1], u.w);
}
// Three-dimensional fBM on its own (Blender's default, and most noise nodes of a scene): the general functions below ask for dimension and
// type in every octave and carry a fourth coordinate. The same results (Apple M5, a film shot: 5 % of the G-buffer pass).
float snoise3D(vec3 p) {
    p = p - 100000.0 * trunc(p / 100000.0) + 0.5 * vec3(greaterThanEqual(abs(p), vec3(1000000.0)));
    vec3 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); ivec3 I = ivec3(i);
    uvec4 X = uvec4(ivec4(I.x) + ivec4(0, 1, 0, 1)), Y = uvec4(ivec4(I.y) + ivec4(0, 0, 1, 1)); vec4 fx = f.x - vec4(0, 1, 0, 1), fy = f.y - vec4(0, 0, 1, 1);
    return 0.9820 * mix(bimix(grad3v(jhash3v(X, Y, uvec4(I.z)), fx, fy, f.z), u.xy), bimix(grad3v(jhash3v(X, Y, uvec4(I.z + 1)), fx, fy, f.z - 1.0), u.xy), u.z);
}
float noiseFbm3D(bool normalizeIt, vec3 p, float detail, float rough, float lac) {
    float pwr = 1.0, value = 0.0, maxamp = 0.0; int n = int(detail); float rmd = detail - floor(detail);
    for (int i = 0; i <= n; i++) { value += snoise3D(p) * pwr; maxamp += pwr; pwr *= rough; p *= lac; }
    float r = normalizeIt ? 0.5 * value / maxamp + 0.5 : value; if (rmd == 0.0) return r;
    value += snoise3D(p) * pwr; return mix(r, normalizeIt ? 0.5 * value / (maxamp + pwr) + 0.5 : value, rmd);
}
// fractal type: 0 multifractal, 1 fBM, 2 hybrid, 3 ridged, 4 hetero terrain (Cycles' NodeNoiseType order). One loop, so one copy of snoise.
float noiseFractal(uint dims, uint type, bool normalizeIt, vec4 p, float detail, float rough, float lac, float offs, float gain) {
    float pwr = type >= 3u ? rough : 1.0, value = type == 0u ? 1.0 : 0.0, weight = 1.0, maxamp = 0.0, signal = 0.0; int n = int(detail); float rmd = detail - floor(detail);
    int last = (rmd != 0.0 && type != 3u) ? n + 1 : n;
    for (int i = 0; i <= last; i++) {
        bool rem = i > n; float k = rem ? rmd : 1.0;
        if (type == 2u && !(weight > 0.001)) break;
        float t = snoise(dims, p);
        if (type == 0u) { value *= k * pwr * t + 1.0; pwr *= rough; }
        else if (type == 1u) {
            if (rem) { float s2 = value + t * pwr; value = normalizeIt ? mix(0.5 * value / maxamp + 0.5, 0.5 * s2 / (maxamp + pwr) + 0.5, rmd) : mix(value, s2, rmd); return value; }
            value += t * pwr; maxamp += pwr; pwr *= rough;
        } else if (type == 2u) { weight = min(weight, 1.0); signal = (t + offs) * pwr; pwr *= rough; value += k * weight * signal; weight *= gain * signal; }
        else if (type == 3u) {
            float s = offs - abs(t); s *= s;
            if (i == 0) value = s; else { s *= saturate(signal * gain); value += s * pwr; pwr *= rough; }
            signal = s;
        } else if (i == 0) value = offs + t;
        else { value += k * (t + offs) * pwr * value; pwr *= rough; }
        p *= lac;
    }
    return type == 1u && normalizeIt ? 0.5 * value / maxamp + 0.5 : value;
}
vec4 noiseOffset(uint dims, float seed) { return dims == 1u ? vec4(100.0 + hf1(seed) * 100.0, 0, 0, 0) : 100.0 + 100.0 * vec4(hf2(seed, 0.0), hf2(seed, 1.0), hf2(seed, 2.0), hf2(seed, 3.0)); }
vec4 noiseTex(uint dims, uint type, bool normalizeIt, bool wantColor, vec3 v, float w, float scale, float detail, float rough, float lac, float offs, float gain, float dist) {
    detail = clamp(detail, 0.0, 15.0); rough = max(rough, 0.0);
    if (dims == 3u && type == 1u) {
        vec3 q = v * scale, c;
        if (dist != 0.0) {
            const vec3 o0 = noiseOffset(3u, 0.0).xyz, o1 = noiseOffset(3u, 1.0).xyz, o2 = noiseOffset(3u, 2.0).xyz; vec3 e;
            for (int i = 0; i < 3; i++) { float n = snoise3D(q + (i == 0 ? o0 : i == 1 ? o1 : o2)); if (i == 0) e.x = n; else if (i == 1) e.y = n; else e.z = n; }
            q += e * dist;
        }
        for (uint i = 0u; i < (wantColor ? 3u : 1u); i++) c[i] = noiseFbm3D(normalizeIt, i == 0u ? q : q + noiseOffset(3u, float(2u + i)).xyz, detail, rough, lac);
        return vec4(c.x, c);
    }
    vec4 p = (dims == 1u ? vec4(w, 0, 0, 0) : dims == 2u ? vec4(v.xy, 0, 0) : dims == 3u ? vec4(v, 0) : vec4(v, w)) * scale;
    if (dist != 0.0) { vec4 d = vec4(0); for (uint i = 0u; i < dims; i++) d[i] = snoise(dims, p + noiseOffset(dims, float(i))) * dist; p += d; }
    vec3 c; uint base = dims == 1u ? 0u : dims - 1u;
    for (uint i = 0u; i < (wantColor ? 3u : 1u); i++) {
        vec4 q = p; if (i > 0u) q += noiseOffset(dims, float(base + i));
        c[i] = noiseFractal(dims, type, normalizeIt, q, detail, rough, lac, offs, gain);
    }
    return vec4(c.x, c);
}
#endif
#endif
