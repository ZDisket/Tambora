// Included first by every Tambora shader: extensions, push constants, scene access, math, sampling.
#ifndef TB_COMMON_GLSL
#define TB_COMMON_GLSL
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_control_flow_attributes : require
#include "shared/types.h"

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer FrameRef { Frame f; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer InstRef { Instance i; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer MeshRef { Mesh m; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer MatRef { Material m; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer LightRef { Light l; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer AttrRef { Attr a; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer AliasRef { AliasEntry e; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer EmTriRef { EmTri t; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer CurveRef { CurveVtx c; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32 { uint v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer F32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer V2 { vec2 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer V3 { vec3 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer V4 { vec4 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwU32 { uint v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwF32 { float v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwV2 { vec2 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwV3 { vec3 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwV4 { vec4 v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwUv4 { uvec4 v; };

layout(push_constant, scalar) uniform Push { FrameRef frame; uint64_t p[10]; uint u[8]; } pc;
#define F pc.frame.f
layout(set = 0, binding = 0) uniform texture2D uTex[];
layout(set = 0, binding = 1) uniform sampler uSmp[8];
layout(set = 0, binding = 2) uniform texture3D uTex3D[];

// Every table is read through a bounded number. A read outside of all buffers is no error on NVIDIA cards: the shader waits for memory that does not exist, the card
// is lost, and Blender stands still until then (docs/KNOWN_ISSUES.md, "hangs"). Three of the four hangs of December 2026 were NONE or a number nobody had written,
// used on a table. Now such a number reads the last record: a wrong colour in the worst case. Every table has at least one record. The library built with
// TAMBORA_CHECK counts these numbers and names the shader, so that they are found all the same.
#ifdef TB_CHECK
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer CheckRef { CheckRec r; };
uint inTableCounted(uint i, uint last, uint table) {
    if (i > last && F.checks != 0ul) { CheckRef c = CheckRef(F.checks + 16ul * table); if (atomicAdd(c.r.count, 1u) == 0u) { c.r.number = i; c.r.last = last; c.r.shader = TB_CHECK; } }
    return min(i, last);
}
#define inTable(i, last, table) inTableCounted(i, last, table)
#else
#define inTable(i, last, table) min(i, last)
#endif

const float PI = 3.14159265358979, INV_PI = 0.318309886183791, TWO_PI = 6.28318530717959;
const uint NONE = 0xffffffffu;

float sqr(float x) { return x * x; }
float maxc(vec3 v) { return max(v.x, max(v.y, v.z)); }
float minc(vec3 v) { return min(v.x, min(v.y, v.z)); }
float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec3 saturate3(vec3 x) { return clamp(x, vec3(0), vec3(1)); }
vec3 safeNormalize(vec3 v, vec3 fallback) { float l = dot(v, v); return l > 1e-24 ? v * inversesqrt(l) : fallback; }
// the driver may fold isnan(); test bits (lesson from Slipstream)
bool finite1(float x) { return (floatBitsToUint(x) & 0x7f800000u) != 0x7f800000u; }
bool finite3(vec3 v) { return finite1(v.x) && finite1(v.y) && finite1(v.z); }
vec3 xfPoint(Affine m, vec3 p) { return vec3(dot(m.r0, vec4(p, 1)), dot(m.r1, vec4(p, 1)), dot(m.r2, vec4(p, 1))); }
vec3 xfVec(Affine m, vec3 v) { return vec3(dot(m.r0.xyz, v), dot(m.r1.xyz, v), dot(m.r2.xyz, v)); }
// normal transform: multiply by the transpose of the inverse
vec3 xfNormal(Affine inv, vec3 n) { return inv.r0.xyz * n.x + inv.r1.xyz * n.y + inv.r2.xyz * n.z; }
Affine mixAffine(Affine a, Affine b, float t) { return Affine(mix(a.r0, b.r0, t), mix(a.r1, b.r1, t), mix(a.r2, b.r2, t)); }
void basis(vec3 n, out vec3 t, out vec3 b) { // Duff et al. 2017
    float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x); b = vec3(c, s + n.y * n.y * a, -n.y);
}
vec2 octEnc(vec3 n) { n /= abs(n.x) + abs(n.y) + abs(n.z); if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1 : -1, n.y >= 0.0 ? 1 : -1); return n.xy; }
vec3 octDec(vec2 e) { vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y)); float t = max(-n.z, 0.0); n.x += n.x >= 0.0 ? -t : t; n.y += n.y >= 0.0 ? -t : t; return normalize(n); }
uint packN(vec3 n) { return packSnorm2x16(octEnc(n)); }
vec3 unpackN(uint u) { return octDec(unpackSnorm2x16(u)); }

// --- sampling: Owen-scrambled Sobol pairs, padded per dimension (Burley 2020, Laine-Karras hash) ---
// Pixels of a 256 x 256 tile take consecutive blocks of 2^F.sampleBits points of ONE sequence in Morton order (after Ahmed and Wonka 2020). A pixel alone
// converges as with its own sequence (every aligned block of a scrambled Sobol sequence is a net), but the errors of neighbours cancel: blue noise at the full sample count.
struct Rng { uint pixel, index, dim; };
uint hash32(uint x) { x ^= x >> 16; x *= 0x21f0aaadu; x ^= x >> 15; x *= 0xd35a2d97u; x ^= x >> 15; return x; }
uint hash2(uint a, uint b) { return hash32(a ^ (hash32(b) + 0x9e3779b9u + (a << 6) + (a >> 2))); }
uint owenRev(uint x, uint seed) { x ^= x * 0x3d20adeau; x += seed; x *= (seed >> 16) | 1u; x ^= x * 0x05526c56u; x ^= x * 0x53a22864u; return bitfieldReverse(x); } // input already bit-reversed
uint sobol1Rev(uint i) { i ^= i >> 16; i ^= (i >> 8) & 0x00ff00ffu; i ^= (i >> 4) & 0x0f0f0f0fu; i ^= (i >> 2) & 0x33333333u; i ^= (i >> 1) & 0x55555555u; return i; } // second Sobol dimension, bit-reversed: the Pascal matrix mod 2 as a butterfly
float u01(uint x) { return min(float(x >> 8) * 5.9604644775390625e-8, 0.99999994); }
vec2 rand2(inout Rng r) {
    uint s = hash2(r.pixel, r.dim); r.dim++;
    uint i = owenRev(bitfieldReverse(r.index), s);
    return vec2(u01(owenRev(i, hash32(s ^ 0x55555555u))), u01(owenRev(sobol1Rev(i), hash32(s ^ 0xaaaaaaaau))));
}
float rand1(inout Rng r) { uint s = hash2(r.pixel, r.dim); r.dim++; uint i = owenRev(bitfieldReverse(r.index), s); return u01(owenRev(i, hash32(s ^ 0x55555555u))); }
vec3 rand3(inout Rng r) { vec2 a = rand2(r); return vec3(a, rand1(r)); }
uint morton8(uvec2 p) { p &= 255u; p = (p | p << 4) & 0x0f0fu; p = (p | p << 2) & 0x3333u; p = (p | p << 1) & 0x5555u; return p.x | p.y << 1; }
// A wavefront may carry several samples of the picture (see Renderer::pathTraceSample). Its paths are numbered as if the picture were that many
// times as high: row y stands for row y % height of sample F.sampleIndex + y / height. gStream is the second term, for code that needs the sample of this thread.
// Every random number must come from the pixel and the sample, never from the slot or from F.sampleIndex alone: which samples share a wavefront depends on time and memory.
uint gStream = 0u;
uint slotPixel(uint slot) { return F.wfilm == 0ul ? slot : F.slots != 0ul ? U32(F.slots + 8ul * slot).v : slot % (F.width * F.height); } // F.slots: a table says which pixel and sample (pt_park.comp)
uint slotSample(uint slot) { gStream = F.wfilm == 0ul ? 0u : F.slots != 0ul ? U32(F.slots + 8ul * slot + 4ul).v - F.sampleIndex : slot / (F.width * F.height); return F.sampleIndex + gStream; } // for passes that do not call rngInit
Rng rngInit(uvec2 px, uint sampleIndex, uint seed, uint dim) { if (F.wfilm != 0ul) { if (F.slots != 0ul) { const uint slot = px.y * F.width + px.x, at = slotPixel(slot); sampleIndex = slotSample(slot); px = uvec2(at % F.width, at / F.width); } else if (px.y >= F.height) { gStream = px.y / F.height; px.y -= gStream * F.height; sampleIndex += gStream; } } uint m = (1u << F.sampleBits) - 1u; return Rng(hash2((px.x >> 8) | (px.y >> 8) << 16, hash2(seed, sampleIndex & ~m)), morton8(px) << F.sampleBits | (sampleIndex & m), dim); }

vec3 sampleCosine(vec2 u, vec3 n) { float r = sqrt(u.x), p = TWO_PI * u.y; vec3 t, b; basis(n, t, b); return safeNormalize(t * (r * cos(p)) + b * (r * sin(p)) + n * sqrt(max(0.0, 1.0 - u.x)), n); }
vec2 sampleDisk(vec2 u) { // concentric
    vec2 o = 2.0 * u - 1.0; if (o.x == 0.0 && o.y == 0.0) return vec2(0);
    float r, t; if (abs(o.x) > abs(o.y)) { r = o.x; t = (PI / 4.0) * (o.y / o.x); } else { r = o.y; t = PI / 2.0 - (PI / 4.0) * (o.x / o.y); }
    return r * vec2(cos(t), sin(t));
}
#endif
