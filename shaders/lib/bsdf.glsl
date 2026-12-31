// Surface scattering: every Cycles closure as a compact lobe, plus evaluation, sampling and albedo of their sum. Contract: docs/INTERFACES.md.
// Behaviour follows Cycles (Blender 5.3.1) intern/cycles/kernel/closure/*.h and svm/closure.h; small parts are adapted from there
// (Apache-2.0 / BSD-3-Clause, Copyright Blender Foundation and Sony Pictures Imageworks, see docs/THIRD_PARTY.md).
//
// Conventions. wo: to the viewer, wi: to the light, both unit. f always contains |cos|. All lobes are "one sample" mixtures: bsdfEval's pdf
// is the exact density of what bsdfSample returns for non-singular lobes; its integral is 1 minus singular mass minus rejected samples.
// Radiance is NOT scaled by eta^2 at refraction (like Cycles: entering and leaving cancel, a smooth glass slab has f/pdf = T).
// Singular samples (BK_SINGULAR, also BK_TRANSPARENT and BK_SSS): pdf = 0 and f already IS the throughput factor (divided by the choice
// probability). bsdfThroughput() hides the difference.
//
// Setup: bsdfInit(b, Ng, entering); then set b.Ns = the smooth (un-bumped) shading normal, then add closures. With b.Ns left at Ng, light is
// required to be on the correct side of the facet, which is strict but shows facets on smooth meshes; with the smooth normal it matches Cycles.
// For curves pass Ng = Ns = the curve's shading normal.
// Optional switches for the including shader: MAX_LOBES, BSDF_FEATURES (both may name a specialization constant).
#ifndef TB_BSDF_GLSL
#define TB_BSDF_GLSL
#ifndef MAX_LOBES
#define MAX_LOBES 8
#endif
// Every Bsdf parameter uses this. With it nested calls hand the same variable through instead of copying the lobe array at each level. The inout is
// required: spirv_by_reference alone behaves like a plain `in` parameter in glslang and silently drops all writes.
// A local variable is still copied at every call that gets it, so a kernel declares its Bsdf in main() and does everything else in a function that takes it.
#extension GL_EXT_spirv_intrinsics : require
#define BSDF_REF spirv_by_reference inout
#include "shared/vm_ops.h"
#ifndef BSDF_FEATURES
#define BSDF_FEATURES BF_ALL
#endif
#include "lib/bsdf_fresnel.glsl"
#include "lib/bsdf_ggx.glsl"
#include "lib/bsdf_hair.glsl"

// families (bits 0..2 of Lobe.type)
const uint LT_DIFFUSE = 0u, LT_GGX = 1u, LT_SHEEN = 2u, LT_VELVET = 3u, LT_TOON = 4u, LT_HAIR = 5u, LT_CHIANG = 6u;
const uint LF_R = 8u, LF_T = 16u;            // reflects / transmits
const uint LF_FLIP = 32u;                    // transmission modelled as a reflection mirrored at the surface plane (translucent, thin wall)
const uint LF_SINGULAR = 64u, LF_DIFFUSE = 128u, LF_FILM = 256u;
const uint LF_NEAR = 2048u;                  // a slightly rough reflection that counts as a mirror (nearMirrors in lib/groups.glsl)
const uint LF_FRESNEL = 0x600u, FK_ONE = 0u, FK_DIEL = 0x200u, FK_F82 = 0x400u, FK_COND = 0x600u;

// 64 bytes. weight excludes `scale` (multiscatter energy compensation); half-float pairs are packed with packHalf2x16.
struct Lobe {
    uint type; float pick;                   // pick: selection weight = mean(weight * albedo)
    vec3 weight; float scale;
    vec3 N; uint T;                          // T: octahedral tangent, NONE = isotropic. Chiang hair: N = fibre tangent
    float ior; uint ab;                      // ior: n_transmitted/n_incident. ab: GGX alpha x,y | sheen LTC a,b | toon size,smooth (rad) | hair roughness 1,2 | velvet sigma | chiang sqrt(variance), s
    uint c0, c1, c2;                         // six halves A.xyz, B.xyz: FK_DIEL f0, transmission tint | FK_F82 f0, b | FK_COND n, k | diffuse multiscatter | chiang sigma, (sqrt(v0), h, tilt)
    uint e;                                  // film thickness nm, film ior | diffuse sigma | hair offset | chiang radial roughness
};
const uint BFL_NO_REFLECT_CAUSTICS = 1u, BFL_NO_REFRACT_CAUSTICS = 2u; // set on diffuse paths when the scene disables caustics
const uint BFL_THIN_TRANSPARENT = 4u;        // set for non-camera rays: smooth thin-wall glass becomes transparency (Cycles does this)
const uint BFL_NO_BUMP_FIX = 8u;             // material option "Bump Map Correction" off
                                             // 16: BFL_COARSE of lib/vm.glsl
struct Bsdf {
#ifdef SHADOW_TRANSMISSION
    vec3 transmitted; // shadow rays only need the sum of the transmitted lobes
#endif
    Lobe lobes[MAX_LOBES]; int count; float pickSum;
    vec3 emission; vec3 transparent; float holdout;
    vec3 sssWeight, sssRadius; float sssAniso, sssIor; vec3 sssN; uint sssMethod; // radius = mean free path in metres as set in the node (no method-specific rescale)
    vec3 sssAlbedo; float sssAlpha;          // surface colour for inverting the random walk albedo; roughness (alpha) of the entry refraction
    vec3 Ng, Ns; uint flags;
    bool entering, thin;
};
const uint BK_DIFFUSE = 1u, BK_GLOSSY = 2u, BK_TRANSMIT = 4u, BK_SINGULAR = 8u, BK_TRANSPARENT = 16u, BK_SSS = 32u, BK_NEAR = 64u; // NEAR: from a lobe with LF_NEAR
struct BsdfSample { vec3 wi; vec3 f; float pdf; uint kind; float roughness; float eta; vec3 fd; }; // fd: diffuse part of f (non-singular) ; roughness: sqrt(alpha), 1 diffuse, 0 singular; eta: n_t/n_i when refracted, else 1

const float BSDF_CUTOFF = 1e-5;              // lobes below this weight are dropped (CLOSURE_WEIGHT_CUTOFF)
const float ALPHA_SINGULAR = 2e-4;           // roughness 0.014; below this GGX is a mirror
const float FILM_CUTOFF = 0.1;               // nm
const float FRESNEL_MIN = 1e-20;             // less reflects nothing: black metal seen head-on reaches numbers below 2^-126, and Vulkan does not say what dividing by those gives

void setAB(inout Lobe l, vec3 a, vec3 b) { l.c0 = packHalf2x16(a.xy); l.c1 = packHalf2x16(vec2(a.z, b.x)); l.c2 = packHalf2x16(b.yz); }
vec3 lobeA(const Lobe l) { return vec3(unpackHalf2x16(l.c0), unpackHalf2x16(l.c1).x); }
vec3 lobeB(const Lobe l) { return vec3(unpackHalf2x16(l.c1).y, unpackHalf2x16(l.c2)); }
uint lobeFamily(uint type) { return type & 7u; }

void bsdfInit(BSDF_REF Bsdf b, vec3 Ng, bool entering) {
#ifdef SHADOW_TRANSMISSION
    b.transmitted = vec3(0);
#endif
    b.count = 0; b.pickSum = 0.0; b.emission = b.transparent = vec3(0); b.holdout = 0.0; b.sssWeight = b.sssRadius = vec3(0); b.sssAniso = 0.0; b.sssIor = 1.4; b.sssN = Ng; b.sssMethod = 0u;
    b.sssAlbedo = vec3(0); b.sssAlpha = 1.0; b.Ng = b.Ns = Ng; b.flags = 0u; b.entering = entering; b.thin = false;
}
float bsdfThroughputPdf(const BsdfSample s) { return (s.kind & (BK_SINGULAR | BK_TRANSPARENT | BK_SSS)) != 0u ? 1.0 : s.pdf; }
vec3 bsdfThroughput(const BsdfSample s) { return s.f / bsdfThroughputPdf(s); }

Lobe lobeNew(uint type, vec3 weight, vec3 N) { return Lobe(type, 0.0, max(weight, vec3(0)), 1.0, N, NONE, 1.0, 0u, 0u, 0u, 0u, 0u); }
void bsdfPush(BSDF_REF Bsdf b, Lobe l, vec3 albedo) {
    l.pick = avg3(l.weight * albedo); if (!(avg3(l.weight) >= BSDF_CUTOFF) || !finite1(l.pick) || b.count >= MAX_LOBES) return; // written so that NaN is rejected
#ifndef SHADOW_TRANSMISSION
    l.pick = max(l.pick, 1e-7); b.lobes[b.count] = l; b.pickSum += l.pick;
#endif
    b.count++;
}

// --- normals and frames ---
vec3 rotateAbout(vec3 v, vec3 k, float a) { float c = cos(a), s = sin(a); return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c)); }
void lobeFrame(vec3 N, uint T, out vec3 X, out vec3 Y) {
    basis(N, X, Y); if ((BSDF_FEATURES & BF_ANISOTROPY) == 0u || T == NONE) return;
    vec3 y = cross(N, unpackN(T)); float d = dot(y, y); if (d > 1e-8) { Y = y * inversesqrt(d); X = cross(Y, N); }
}
// frame with wo in the XZ plane
void azimuthFrame(vec3 N, vec3 wo, out vec3 X, out vec3 Y) { basis(N, X, Y); vec3 y = cross(N, wo); float d = dot(y, y); if (d > 1e-8) { Y = y * inversesqrt(d); X = cross(Y, N); } }
// Raises N towards Ng until the mirror direction is just above the surface (Cycles ensure_valid_specular_reflection; removes black rims and spots).
vec3 validReflectionNormal(vec3 Ng, vec3 I, vec3 N) {
    float Iz = max(dot(I, Ng), 1e-6), NI = dot(N, I), threshold = min(0.9 * Iz, 0.01); if (dot(Ng, 2.0 * NI * N - I) >= threshold) return N;
    vec3 t, u; basis(Ng, t, u); vec3 X = safeNormalize(N - dot(N, Ng) * Ng, t); float Ix = dot(I, X), a = max(Ix * Ix + Iz * Iz, 1e-12), b = 2.0 * (a + Iz * threshold), c = sqr(threshold + Iz), d = ssqrt(b * b - 4.0 * a * c);
    float Nz2 = clamp(0.25 * (Ix < 0.0 ? b + d : b - d) / a, 0.0, 1.0); return safeNormalize(sqrt(1.0 - Nz2) * X + sqrt(Nz2) * Ng, Ng);
}
#include "lib/bsdf_ashikhmin.glsl"
vec3 closureNormal(BSDF_REF Bsdf b, vec3 N) { return safeNormalize(N, b.Ns); } // N = 0 means "not connected"

// --- Fresnel of one lobe: reflected and transmitted fraction at half-vector cosine c ---
void lobeFresnel(const Lobe l, float c, out vec3 R, out vec3 T) {
    vec3 A = lobeA(l), B = lobeB(l); uint mode = l.type & LF_FRESNEL; R = vec3(1); T = vec3(0); bool film = (BSDF_FEATURES & BF_FILM) != 0u && (l.type & LF_FILM) != 0u;
    if (mode == FK_DIEL) {
        float F0 = f0FromIor(l.ior); R = mix(A, vec3(1), saturate((fresnelDielectric(c, l.ior) - F0) / max(1.0 - F0, 1e-6)));
    } else if ((BSDF_FEATURES & BF_METAL) != 0u) {
        if (mode == FK_F82) R = fresnelF82(c, A, B);
        else if (mode == FK_COND) R = fresnelConductor(c, A, B);
    }
    if (film) {
        vec2 fl = unpackHalf2x16(l.e); vec3 n = vec3(l.ior), k = vec3(0), g = vec3(0);
        if (mode == FK_F82) { g = fresnelF82(1.0 / 7.0, A, B); conductorFromF82(A, g, n, k); } else if (mode == FK_COND) { n = A; k = B; }
        R = fresnelFilm(mode == FK_DIEL ? 0u : mode == FK_F82 ? 2u : 1u, c, fl.x, fl.y, n, k, g);
        float F0 = f0FromIor(l.ior); if (mode == FK_DIEL && F0 > 1e-5 && minc(R) < 1.0) R *= mix(vec3(1), A / F0, saturate3((R - 1.0) / min(F0 - 1.0, -1e-6))); // user scaling of F0, strongest near F0
        R = saturate3(R);
    }
    if ((l.type & LF_T) != 0u && (l.type & LF_FLIP) == 0u) T = mode == FK_DIEL ? B * (1.0 - R) : vec3(fresnelDielectric(c, l.ior) < 1.0 ? 1.0 : 0.0);
    if ((l.type & LF_R) == 0u && (l.type & LF_FLIP) == 0u) R = vec3(0);
}
// Thin film on a rough dielectric: no table can hold it, so compare film and no film on 8 fixed visible normals. The common error cancels in the ratio.
// R = mean reflected fraction, E = ratio of the single-scatter energies of the whole lobe.
void filmAverages(Lobe l, float cosO, float alpha, out vec3 R, out float E) {
    vec3 o = vec3(ssqrt(1.0 - cosO * cosO), 0, max(cosO, 1e-4)), sr = vec3(0); float lo = ggxLen(o, alpha, alpha), e0 = 0.0, e1 = 0.0, w0 = 0.0; l.type |= LF_R;
    for (uint k = 0u; k < 8u; k++) {
        vec3 h = ggxSampleVndf(o, alpha, alpha, 1.0, vec2((float(k) + 0.5) / 8.0, (float(bitfieldReverse(k) >> 29) + 0.5) / 8.0)), RR, TT; float c = clamp(dot(h, o), 0.0, 1.0), fr = fresnelDielectric(c, l.ior), g = 1.0 / l.ior, ct = refractCos2(c, l.ior); lobeFresnel(l, c, RR, TT);
        vec3 w = 2.0 * c * h - o; float wr = w.z > 0.0 ? ggxG2G1(lo, ggxLen(w, alpha, alpha), o.z, w.z) : 0.0, wt = 0.0; if (ct > 0.0) { w = (g * c - sqrt(ct)) * h - g * o; if (w.z < 0.0) wt = ggxG2G1(lo, ggxLen(w, alpha, alpha), o.z, -w.z); }
        sr += RR * wr; w0 += wr; e0 += mix(wt, wr, fr); e1 += mix(wt, wr, avg3(RR));
    }
    R = saturate3(sr / max(w0, 1e-6)); E = e0 > 0.0 ? e1 / e0 : 1.0;
}
// Directional albedo of the Fresnel term relative to the white lobe (energy compensation makes the white lobe 1).
void lobeGgxAlbedo(const Lobe l, float cosO, out vec3 R, out vec3 T) {
    vec2 a = unpackHalf2x16(l.ab); float alpha = sqrt(a.x * a.y), rough = sqrt(alpha), c = saturate(cosO); uint mode = l.type & LF_FRESNEL; bool film = (BSDF_FEATURES & BF_FILM) != 0u && (l.type & LF_FILM) != 0u;
    if (mode != FK_ONE && alpha >= 1e-3) {
        if (mode == FK_DIEL || (!film && mode == FK_F82)) {
            vec3 A = lobeA(l), B = lobeB(l), t = mode == FK_DIEL ? vec3(0, lutGlass(rough, c, l.ior).y, 0) : lutGgx(rough, c); float e;
            if (film) filmAverages(l, c, alpha, R, e); else R = saturate3(mix(A, vec3(1), t.y) - (mode == FK_F82 ? B * t.z : vec3(0)));
            T = (l.type & LF_T) != 0u ? B * (1.0 - R) : vec3(0); if ((l.type & LF_R) == 0u) R = vec3(0); return;
        }
        c = 1.0 - pow(saturate(lutGgx(rough, c).y), 0.2); // no table possible: evaluate at the cosine that gives the same mean Schlick term
    }
    lobeFresnel(l, c, R, T); // smooth lobes: exact
}
// Multiscatter energy compensation (Cycles microfacet_ggx_preserve_energy, after Kulla & Conty 2017). Fss: average single-scatter Fresnel.
// Beyond Cycles: anisotropic lobes have their own tables, and thin films correct the glass energy for their different reflection / transmission split.
void lobeCompensate(inout Lobe l, vec3 wo, vec3 Fss) {
    if ((l.type & LF_SINGULAR) != 0u) return; vec2 a = unpackHalf2x16(l.ab); float alpha = sqrt(a.x * a.y), rough = sqrt(alpha), cosO = dot(l.N, wo), E, Ea; bool glass = (l.type & (LF_T | LF_FLIP)) == LF_T;
    if ((BSDF_FEATURES & BF_ANISOTROPY) != 0u && l.T != NONE) { vec3 X, Y; lobeFrame(l.N, l.T, X, Y); E = lutAniso(glass, a.x, a.y, vec3(dot(X, wo), dot(Y, wo), cosO), l.ior); } else E = glass ? lutGlass(rough, cosO, l.ior).x : lutGgx(rough, cosO).x;
    Ea = glass ? lutGlassEavg(rough, l.ior) : lutEavg(rough);
    if ((BSDF_FEATURES & BF_FILM) != 0u && glass && (l.type & LF_FILM) != 0u) { vec3 R; float k; filmAverages(l, cosO, alpha, R, k); E *= k; }
    E = clamp(E, 0.05, 1.0); float miss = (1.0 - E) / E; l.scale = 1.0 + miss;
    vec3 Fms = Fss * Ea / max(1.0 - Fss * (1.0 - Ea), vec3(1e-4)); l.weight *= (1.0 + Fms * miss) / l.scale;
}

// --- evaluation of one lobe: f*|cos| without weight ---
vec3 evalGgx(const Lobe l, vec3 wo, vec3 wi, float cosO, float cosI, out float pdf) {
    pdf = 0.0; bool tr = cosI < 0.0; if (cosO <= 0.0 || (l.type & LF_SINGULAR) != 0u || (l.type & (tr ? LF_T : LF_R | LF_FLIP)) == 0u || (tr && (l.type & LF_FLIP) != 0u)) return vec3(0);
    vec2 al = unpackHalf2x16(l.ab); vec3 X, Y; lobeFrame(l.N, l.T, X, Y); vec3 o = vec3(dot(X, wo), dot(Y, wo), cosO), i = vec3(dot(X, wi), dot(Y, wi), cosI);
    vec3 h = o + (tr ? l.ior : 1.0) * i; float h2 = dot(h, h); if (!(h2 > 1e-14)) return vec3(0); h *= (h.z < 0.0 ? -1.0 : 1.0) * inversesqrt(h2);
    float co = min(dot(h, o), 1.0), ci = dot(h, i); if (co <= 0.0 || (tr && ci >= 0.0)) return vec3(0);
    vec3 R, T; lobeFresnel(l, co, R, T); float r = avg3(R), t = avg3(T); if (r + t <= FRESNEL_MIN) return vec3(0); float pr = r / (r + t), pt = t / (r + t); // not 1 - pr: GPU division may round pr above 1
    float D = ggxD(h, al.x, al.y), lo = ggxLen(o, al.x, al.y), li = ggxLen(i, al.x, al.y), vis = ggxVis(lo, li, cosO, abs(cosI));
    if (tr) { float J = 4.0 * l.ior * l.ior * abs(co * ci) / h2; pdf = pt * D * J * 0.5 / (cosO + lo); return T * (D * J * vis); }
    pdf = pr * D * 0.5 / (((l.type & (LF_T | LF_FLIP)) == LF_T ? 1.0 : ggxBoundK(o, al.x, al.y)) * cosO + lo); return R * (D * vis);
}
float orenNayarG(float c) { // Fujii's improved Oren-Nayar, directional albedo term
    if (c < 1e-4) return (PI * 0.5 - 2.0 / 3.0) - c; float s = ssqrt(1.0 - c * c), th = acos(min(c, 1.0)); return s * (th - 2.0 / 3.0 - s * c) + (2.0 / 3.0) * (s / c) * (1.0 - s * s * s);
}
void orenNayarAB(float sigma, out float a, out float b) { a = 1.0 / (PI + sigma * (PI * 0.5 - 2.0 / 3.0)); b = sigma * a; }
vec3 evalDiffuse(const Lobe l, vec3 wo, vec3 wi, float cosO, float cosI, out float pdf) {
    pdf = cosI * INV_PI; float sigma = unpackHalf2x16(l.e).x; if ((BSDF_FEATURES & BF_ROUGH_DIFFUSE) == 0u || sigma < 1e-5) return vec3(pdf);
    float a, b; orenNayarAB(sigma, a, b); cosO = max(cosO, 0.0); float t = dot(wi, wo) - cosI * cosO; if (t > 0.0) t /= max(max(cosI, cosO), 1e-7);
    return max(cosI * (a + b * t + lobeA(l) * (1.0 - a * PI - b * orenNayarG(cosI))), vec3(0));
}
float coneAngle(vec3 a, vec3 b) { return 2.0 * asin(min(0.5 * length(a - b), 1.0)); } // accurate for small angles
float toonShape(vec2 s, float angle) { return s.y > 0.0 ? saturate(1.0 - (angle - s.x) / s.y) : 1.0; }
vec3 lobeEval(BSDF_REF Bsdf b, const Lobe l, vec3 wo, vec3 wi, out float pdf) {
    pdf = 0.0; uint fam = lobeFamily(l.type);
    if ((BSDF_FEATURES & BF_HAIR) != 0u && fam == LT_CHIANG) {
        vec3 Y = safeNormalize(cross(l.N, wo), b.Ns), Z = cross(l.N, Y), B = lobeB(l); vec2 vs = unpackHalf2x16(l.ab); float so = dot(l.N, wo), si = dot(l.N, wi), dphi = atan(dot(Z, wi), dot(Y, wi)) - atan(dot(Z, wo), dot(Y, wo));
        return chiangEval(chiangSetup(so, lobeA(l), l.ior, B.y, B.z, vs.x * vs.x, B.x * B.x, vs.y), si, dphi, pdf);
    }
    float cosI = dot(l.N, wi), cosO = dot(l.N, wo), sI = dot(b.Ns, wi), shade = 1.0;
    if (cosI * sI * dot(b.Ns, l.N) <= 0.0 || (l.type & (cosI > 0.0 ? LF_R : LF_T)) == 0u) return vec3(0); // wrong side of the lobe normal or of the smooth surface (a lobe normal may point to its other side: Incoming as a normal)
    if ((BSDF_FEATURES & BF_HAIR) != 0u && fam == LT_HAIR) {
        vec3 T = unpackN(l.T); vec2 r = unpackHalf2x16(l.ab); float so = dot(T, wo), si = dot(T, wi); vec3 po = safeNormalize(wo - T * so, l.N), pi = safeNormalize(wi - T * si, l.N);
        pdf = hairClassicPdf((l.type & LF_T) != 0u, hairAngle(so), hairAngle(si), acos(clamp(dot(po, pi), -1.0, 1.0)), r.x, r.y, unpackHalf2x16(l.e).x); return vec3(pdf);
    }
    if ((l.type & LF_DIFFUSE) != 0u && (b.flags & BFL_NO_BUMP_FIX) == 0u) { // bump terminator softening (Estevez, Lecocq, Stein 2019); 1 when N = Ns
        float ci2 = sI * sI, cd = min(abs(dot(b.Ns, l.N)), 1.0), td2 = 1.0 / max(cd * cd, 1e-6) - 1.0; if (td2 > 1e-5) shade = 2.0 / (1.0 + sqrt(1.0 + saturate(0.125 * td2) * max(1.0 / max(ci2, 1e-12) - 1.0, 0.0)));
    }
    if ((l.type & LF_FLIP) != 0u) { wi -= 2.0 * cosI * l.N; cosI = -cosI; }
    if (fam == LT_DIFFUSE) return shade * evalDiffuse(l, wo, wi, cosO, cosI, pdf);
    if (fam == LT_GGX) return evalGgx(l, wo, wi, cosO, cosI, pdf);
    if ((BSDF_FEATURES & BF_SHEEN) != 0u && fam == LT_SHEEN) { // LTC, Zeltner et al. 2022
        vec2 ab = unpackHalf2x16(l.ab); vec3 X, Y; azimuthFrame(l.N, wo, X, Y); vec3 i = vec3(dot(X, wi), dot(Y, wi), cosI), m = vec3(ab.x * i.x + ab.y * i.z, ab.x * i.y, i.z);
        pdf = INV_PI * i.z * sqr(ab.x / dot(m, m)); return vec3(shade * pdf);
    }
    if ((BSDF_FEATURES & BF_TOON_VELVET) != 0u) {
        vec2 s = unpackHalf2x16(l.ab);
        if (fam == LT_TOON) {
            if ((l.type & LF_DIFFUSE) == 0u && cosO <= 0.0) return vec3(0); vec3 axis = (l.type & LF_DIFFUSE) != 0u ? l.N : 2.0 * cosO * l.N - wo; float ang = coneAngle(axis, wi), lim = min(s.x + s.y, PI * 0.5);
            if (ang >= lim) return vec3(0); pdf = 1.0 / (TWO_PI * 2.0 * sqr(sin(0.5 * lim))); return vec3(shade * pdf * toonShape(s, ang));
        }
        if (fam == LT_ASHIKHMIN) return evalAshikhmin(l, wo, wi, cosO, cosI, pdf);
        if (fam == LT_VELVET) { // Ashikhmin
            pdf = 0.5 * INV_PI; vec3 h = safeNormalize(wi + wo, l.N), xh = cross(l.N, h); float ch = dot(l.N, h), ho = abs(dot(wo, h)), s2 = dot(xh, xh); if (cosO <= 1e-5 || s2 < 1e-5 || ho < 1e-5) return vec3(0);
            float g = 2.0 * max(ch / ho, 1e-5), is2 = 1.0 / (s.x * s.x), D = exp(-ch * ch / s2 * is2) * is2 * INV_PI / (s2 * s2), G = min(1.0, min(g * cosO, g * cosI)); return vec3(shade * 0.25 * D * G / cosO);
        }
    }
    return vec3(0);
}

// --- public: evaluate, sample, albedo ---
float bsdfPickTotal(BSDF_REF Bsdf b) { return b.pickSum + avg3(b.transparent) + avg3(b.sssWeight); }
vec3 bsdfEval(BSDF_REF Bsdf b, vec3 wo, vec3 wi, out float pdf, out vec3 diffusePart) {
    vec3 sum = vec3(0); diffusePart = vec3(0); pdf = 0.0;
    for (int k = 0; k < b.count; k++) {
        Lobe l = b.lobes[k]; float p; vec3 f = lobeEval(b, l, wo, wi, p) * l.weight * l.scale;
        sum += f; pdf += l.pick * p; if ((l.type & LF_DIFFUSE) != 0u) diffusePart += f;
    }
    pdf /= max(bsdfPickTotal(b), 1e-20); return sum;
}
// Direction from one non-singular lobe; false = no valid direction. u in [0,1)^3
// For GGX, fresnel = chosen branch's Fresnel factor / its probability (needed by singular lobes only).
bool lobeSample(const Lobe l, vec3 wo, vec3 u, vec3 Ns, out vec3 wi, out vec3 fresnel) {
    uint fam = lobeFamily(l.type); vec3 X, Y, w; float cosO = dot(l.N, wo); bool flip = (l.type & LF_FLIP) != 0u; wi = l.N; fresnel = vec3(1);
    if (fam == LT_GGX) {
        if (cosO <= 0.0) return false; vec2 a = unpackHalf2x16(l.ab); lobeFrame(l.N, l.T, X, Y); vec3 o = vec3(dot(X, wo), dot(Y, wo), cosO);
        bool sing = (l.type & LF_SINGULAR) != 0u; vec3 h = sing ? vec3(0, 0, 1) : ggxSampleVndf(o, a.x, a.y, (l.type & LF_T) != 0u && !flip ? 1.0 : ggxBoundK(o, a.x, a.y), u.xy);
        float c = clamp(dot(h, o), 0.0, 1.0); vec3 R, T; lobeFresnel(l, c, R, T); float r = avg3(R), t = avg3(T), pr = r / max(r + t, FRESNEL_MIN); if (r + t <= FRESNEL_MIN) return false;
        if (sing && flip) { wi = -wo; return true; } // smooth thin sheet: straight through
        if (u.z < pr) { w = 2.0 * c * h - o; fresnel = R / pr; if (w.z <= 0.0) return false; }
        else { float g = 1.0 / l.ior, ct = refractCos2(c, l.ior); fresnel = T / max(1.0 - pr, 1e-20); if (ct <= 0.0) return false; w = (g * c - sqrt(ct)) * h - g * o; if (w.z >= 0.0) return false; }
    } else if (fam == LT_DIFFUSE) { wi = sampleCosine(u.xy, l.N); if (flip) wi -= 2.0 * dot(wi, l.N) * l.N; return true; }
    else if ((BSDF_FEATURES & BF_SHEEN) != 0u && fam == LT_SHEEN) {
        vec2 ab = unpackHalf2x16(l.ab); azimuthFrame(l.N, wo, X, Y); vec2 d = sampleDisk(u.xy); float z = ssqrt(1.0 - dot(d, d)); w = vec3(d.x - z * ab.y, d.y, z * ab.x);
    } else if ((BSDF_FEATURES & BF_HAIR) != 0u && fam == LT_CHIANG) {
        Y = safeNormalize(cross(l.N, wo), Ns); vec3 Z = cross(l.N, Y), B = lobeB(l); vec2 vs = unpackHalf2x16(l.ab); float si, dphi;
        Chiang ch = chiangSetup(dot(l.N, wo), lobeA(l), l.ior, B.y, B.z, vs.x * vs.x, B.x * B.x, vs.y); chiangSample(ch, u, si, dphi); fresnel = vec3(u.z < ch.q[0] ? 0.0 : 1.0); /* did it enter the fibre */ dphi += atan(dot(Z, wo), dot(Y, wo));
        wi = safeNormalize(l.N * si + cosSin(si) * (cos(dphi) * Y + sin(dphi) * Z), Y); return true;
    } else if ((BSDF_FEATURES & BF_HAIR) != 0u && fam == LT_HAIR) {
        vec3 T = unpackN(l.T); vec2 r = unpackHalf2x16(l.ab); float so = dot(T, wo), ti, phi; vec3 po = safeNormalize(wo - T * so, l.N), q = cross(T, po);
        hairClassicSample((l.type & LF_T) != 0u, hairAngle(so), r.x, r.y, unpackHalf2x16(l.e).x, u.xy, ti, phi); wi = safeNormalize(cos(ti) * (cos(phi) * po + sin(phi) * q) + sin(ti) * T, po); return true;
    } else if ((BSDF_FEATURES & BF_TOON_VELVET) != 0u) {
        if (fam == LT_ASHIKHMIN) return sampleAshikhmin(l, wo, u.xy, wi);
        vec2 s = unpackHalf2x16(l.ab); vec3 axis = l.N; float m = 1.0; // m = 1 - cos(cone)
        if (fam == LT_TOON) { m = 2.0 * sqr(sin(0.5 * min(s.x + s.y, PI * 0.5))); if ((l.type & LF_DIFFUSE) == 0u) { if (cosO <= 0.0) return false; axis = 2.0 * cosO * l.N - wo; } }
        float q = u.x * m, r = sqrt(q * (2.0 - q)), p = TWO_PI * u.y; basis(axis, X, Y); wi = safeNormalize(X * (r * cos(p)) + Y * (r * sin(p)) + axis * (1.0 - q), axis); return true;
    } else return false;
    if (flip) w.z = -w.z; wi = safeNormalize(X * w.x + Y * w.y + l.N * w.z, l.N); return true;
}
bool bsdfSample(BSDF_REF Bsdf b, vec3 wo, vec3 u, out BsdfSample s) {
    s.wi = -wo; s.f = vec3(0); s.pdf = 0.0; s.kind = 0u; s.roughness = 0.0; s.eta = 1.0; s.fd = vec3(0); float total = bsdfPickTotal(b), r = u.z * total; if (!(total > 1e-12)) return false;
    float pt = avg3(b.transparent), ps = avg3(b.sssWeight);
    if (r < pt) { s.kind = BK_TRANSPARENT | BK_TRANSMIT | BK_SINGULAR; s.f = b.transparent * (total / pt); return true; } r -= pt;
    if (r < ps) { s.kind = BK_SSS; s.f = b.sssWeight * (total / ps); s.wi = sampleCosine(u.xy, b.sssN); s.roughness = 1.0; return true; } r -= ps;
    if (b.count == 0) return false; int k = 0; for (; k < b.count - 1; k++) { if (r < b.lobes[k].pick) break; r -= b.lobes[k].pick; }
    Lobe l = b.lobes[k]; u.z = clamp(r / l.pick, 0.0, 0.99999994); uint fam = lobeFamily(l.type); vec2 ab = unpackHalf2x16(l.ab);
    vec3 fr; if (!lobeSample(l, wo, u, b.Ns, s.wi, fr)) return false;
    float side = dot(l.N, s.wi), g = dot(b.Ng, s.wi); bool tr = fam == LT_CHIANG ? fr.x > 0.5 : fam == LT_HAIR ? (l.type & LF_T) != 0u : side < 0.0; // fibres: by lobe, as Cycles counts bounces
    if (fam < LT_HAIR && side * g <= 0.0) return false; // never leave through the wrong side of the geometry
    if (tr && fam == LT_GGX && (l.type & LF_FLIP) == 0u) s.eta = l.ior;
    if ((l.type & LF_SINGULAR) != 0u) { s.kind = BK_GLOSSY | BK_SINGULAR | (tr ? BK_TRANSMIT : 0u) | ((l.type & LF_NEAR) != 0u ? BK_NEAR : 0u); s.f = l.weight * l.scale * fr * (total / l.pick); return true; }
    s.f = bsdfEval(b, wo, s.wi, s.pdf, s.fd); if (!(s.pdf > 0.0) || !finite3(s.f) || !finite1(s.pdf)) return false;
    s.kind = ((l.type & LF_DIFFUSE) != 0u ? BK_DIFFUSE : BK_GLOSSY) | (tr ? BK_TRANSMIT : 0u);
    s.roughness = fam == LT_GGX || fam == LT_ASHIKHMIN ? sqrt(sqrt(ab.x * ab.y)) : fam == LT_CHIANG ? sqrt(ab.x) : fam == LT_HAIR ? ab.x : 1.0; return true;
}
// Light returned under uniform white illumination, per lobe (reflection and transmission together).
vec3 lobeAlbedo(const Lobe l, vec3 wo) {
    uint fam = lobeFamily(l.type); if (fam == LT_GGX) { vec3 R, T; lobeGgxAlbedo(l, dot(l.N, wo), R, T); return R + T; }
    if (fam == LT_CHIANG) { vec3 B = lobeB(l); return min(exp(-sqrt(lobeA(l)) * hairAlbedoScale(unpackHalf2x16(l.e).x)) + fresnelDielectric(cosSin(dot(l.N, wo)) * cosSin(B.y), l.ior), vec3(1)); }
    return vec3(1);
}
// Returns the total (transparency excluded). diffuse includes subsurface and sheen, specular includes glass transmission.
// roughness: perceptual, albedo-weighted over specular lobes (1 when there are none). N: albedo-weighted shading normal.
vec3 bsdfAlbedo(BSDF_REF Bsdf b, vec3 wo, out vec3 diffuse, out vec3 specular, out float roughness, out vec3 N) {
    diffuse = b.sssWeight; specular = vec3(0); N = b.sssN * avg3(b.sssWeight); roughness = 0.0; float w = 0.0;
    for (int k = 0; k < b.count; k++) {
        Lobe l = b.lobes[k]; vec3 a = l.weight * lobeAlbedo(l, wo); float m = avg3(a); uint fam = lobeFamily(l.type); N += (fam == LT_CHIANG ? b.Ns : l.N) * m;
        if ((l.type & LF_DIFFUSE) != 0u) diffuse += a; else { vec2 ab = unpackHalf2x16(l.ab); specular += a; w += m; roughness += m * (fam == LT_GGX || fam == LT_ASHIKHMIN ? ((l.type & LF_SINGULAR) != 0u ? 0.0 : sqrt(sqrt(ab.x * ab.y))) : fam == LT_TOON ? 1.0 : sqrt(min(ab.x, 1.0))); }
    }
    roughness = w > 0.0 ? roughness / w : 1.0; N = safeNormalize(N, b.Ns); return diffuse + specular;
}
// The part of `specular` above that is transmitted light
vec3 bsdfTransmitAlbedo(BSDF_REF Bsdf b, vec3 wo) {
    vec3 t = vec3(0);
    for (int k = 0; k < b.count; k++) { Lobe l = b.lobes[k]; if ((l.type & LF_DIFFUSE) != 0u || (l.type & LF_T) == 0u) continue; if (lobeFamily(l.type) != LT_GGX) t += l.weight * lobeAlbedo(l, wo); else { vec3 R, T; lobeGgxAlbedo(l, dot(l.N, wo), R, T); t += l.weight * ((l.type & LF_FLIP) != 0u ? R + T : T); } }
    return t;
}
// Filter Glossy: raise the roughness of all specular lobes to at least `alpha`.
void bsdfBlur(BSDF_REF Bsdf b, float alpha) {
    if (alpha <= ALPHA_SINGULAR) return;
    for (int k = 0; k < b.count; k++) {
        uint t = b.lobes[k].type, fam = lobeFamily(t); if (fam != LT_GGX && fam != LT_CHIANG && fam != LT_ASHIKHMIN) continue;
        vec2 a = max(unpackHalf2x16(b.lobes[k].ab), vec2(fam == LT_CHIANG ? sqrt(alpha) : alpha)); b.lobes[k].ab = packHalf2x16(a); if ((t & LF_T) == 0u || (t & LF_FLIP) != 0u || abs(b.lobes[k].ior - 1.0) * alpha > 4e-4) b.lobes[k].type = t & ~LF_SINGULAR;
    }
}
#include "lib/bsdf_closures.glsl"
#endif
