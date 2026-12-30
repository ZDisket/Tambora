// Splits a surface's lobes between the two rays of the resampled tiers. G: diffuse and rough lobes, sampled by the ray that feeds the GI reservoir.
// S: sharp, refracting and fibre lobes and straight-through transparency, sampled by the specular ray. Light sampling covers both, with one MIS partner each.
#ifndef TB_GROUPS_GLSL
#define TB_GROUPS_GLSL
#include "lib/bsdf.glsl"
const float SHARP_ALPHA = 0.25;
bool lobeSharp(const Lobe l) {
    if ((l.type & LF_SINGULAR) != 0u) return true; uint f = lobeFamily(l.type); if (f >= LT_HAIR) return true; if (f != LT_GGX) return false;
    if ((l.type & (LF_T | LF_FLIP)) == LF_T) return true; vec2 a = unpackHalf2x16(l.ab); return a.x * a.y < SHARP_ALPHA * SHARP_ALPHA;
}
// Real time: reflections up to a roughness of 0.032 are mirrors. They blur by a pixel or two at most, but as rough lobes they scatter their one ray, and with it the guides of the filter: ragged edges
void nearMirrors(BSDF_REF Bsdf b) {
    for (int k = 0; k < b.count; k++) { uint f = b.lobes[k].type; if (lobeFamily(f) != LT_GGX || (f & (LF_T | LF_FLIP)) != 0u) continue; vec2 a = unpackHalf2x16(b.lobes[k].ab); if (a.x * a.y <= 1.05e-6 && (f & LF_SINGULAR) == 0u) b.lobes[k].type |= LF_SINGULAR | LF_NEAR; }
}
bool hasNearMirror(BSDF_REF Bsdf b) { for (int k = 0; k < b.count; k++) if ((b.lobes[k].type & LF_NEAR) != 0u && b.lobes[k].pick > 0.0) return true; return false; }
// What those mirrors show of a small lamp in direction wi, with their true roughness. The mirror ray finds small lamps too rarely, point lamps never.
// dx, dy: how the normal turns from this pixel to the next. On small round things the highlight is much smaller than a pixel, and hardly a sample meets it: it is given the size of the pixel, as a Gaussian
// over the normals in it (after Tokuyoshi and Kaplanyan 2019). The light in it stays the same, and on an edge that is round in one direction it widens in that one alone
vec3 nearMirrorEval(BSDF_REF Bsdf b, vec3 wo, vec3 wi, vec3 dx, vec3 dy) {
    vec3 f = vec3(0), h = normalize(wo + wi); float bend = (dot(dx, dx) + dot(dy, dy)) / 12.0; // variance of a pixel wide box: 1/12
    for (int k = 0; k < b.count; k++) {
        Lobe l = b.lobes[k]; if ((l.type & LF_NEAR) == 0u) continue; vec2 a = unpackHalf2x16(l.ab); float a2 = a.x * a.y, w2 = a2 + bend, c = dot(h, l.N), k2 = 1.0; if (c <= 0.0) continue;
        if (bend > 0.0) { // from the GGX of that width, which has long tails, to the Gaussian
            vec3 t, s; basis(l.N, t, s); vec2 u = vec2(dot(dx, t), dot(dx, s)), v = vec2(dot(dy, t), dot(dy, s)), m = vec2(dot(h, t), dot(h, s)) / c; float xx = 0.5 * a2 + (u.x * u.x + v.x * v.x) / 12.0, yy = 0.5 * a2 + (u.y * u.y + v.y * v.y) / 12.0, xy = (u.x * u.y + v.x * v.y) / 12.0;
            float det = max(xx * yy - xy * xy, 0.25 * a2 * a2), g = exp(-0.5 * (yy * m.x * m.x - 2.0 * xy * m.x * m.y + xx * m.y * m.y) / det) / (TWO_PI * sqrt(det)), tan2 = dot(m, m), d = w2 / (PI * (w2 + tan2) * (w2 + tan2)); k2 = mix(1.0, g / d, bend / w2);
        }
        l.type &= ~LF_SINGULAR; l.ab = packHalf2x16(sqrt(a * a + bend)); float p; f += lobeEval(b, l, wo, wi, p) * l.weight * (l.scale * k2);
    }
    return f;
}
struct Groups { float g, s; }; // selection totals
vec3 gWalk = vec3(0); // subsurface weight that walks through the object (lib/sss_start.glsl). It belongs to group S, not to the Lambert lobe of b.sssWeight
Groups groupTotals(BSDF_REF Bsdf b) { Groups r = Groups(avg3(b.sssWeight), avg3(b.transparent) + avg3(gWalk)); for (int k = 0; k < b.count; k++) if (lobeSharp(b.lobes[k])) r.s += b.lobes[k].pick; else r.g += b.lobes[k].pick; return r; }
struct GroupEval { vec3 gd, gs, s; float pg, ps; }; // f * |cos|: G diffuse, G specular, S ; densities of the two rays
GroupEval groupEval(BSDF_REF Bsdf b, vec3 wo, vec3 wi, Groups t) {
    GroupEval r = GroupEval(vec3(0), vec3(0), vec3(0), 0.0, 0.0);
    for (int k = 0; k < b.count; k++) { Lobe l = b.lobes[k]; float p; vec3 f = lobeEval(b, l, wo, wi, p) * l.weight * l.scale; if (lobeSharp(l)) { r.s += f; r.ps += l.pick * p; } else { r.pg += l.pick * p; if ((l.type & LF_DIFFUSE) != 0u) r.gd += f; else r.gs += f; } }
    if (maxc(b.sssWeight) > 0.0) { float c = max(dot(b.sssN, wi), 0.0) * INV_PI; r.gd += b.sssWeight * c; r.pg += avg3(b.sssWeight) * c; } // subsurface is a Lambert lobe here, as in pt_shade
    r.pg /= max(t.g, 1e-20); r.ps /= max(t.s, 1e-20); return r;
}
// The same, only for the lobes of one group: the values of the other group stay 0
GroupEval groupEvalOne(BSDF_REF Bsdf b, vec3 wo, vec3 wi, Groups t, bool sharp) {
    GroupEval r = GroupEval(vec3(0), vec3(0), vec3(0), 0.0, 0.0);
    for (int k = 0; k < b.count; k++) { if (lobeSharp(b.lobes[k]) != sharp) continue; Lobe l = b.lobes[k]; float p; vec3 f = lobeEval(b, l, wo, wi, p) * l.weight * l.scale; if (sharp) { r.s += f; r.ps += l.pick * p; } else { r.pg += l.pick * p; if ((l.type & LF_DIFFUSE) != 0u) r.gd += f; else r.gs += f; } }
    if (!sharp && maxc(b.sssWeight) > 0.0) { float c = max(dot(b.sssN, wi), 0.0) * INV_PI; r.gd += b.sssWeight * c; r.pg += avg3(b.sssWeight) * c; }
    r.pg /= max(t.g, 1e-20); r.ps /= max(t.s, 1e-20); return r;
}
// Samples one group. The other group's lobes are hidden from the choice and put back.
bool groupSample(BSDF_REF Bsdf b, vec3 wo, vec3 u, vec2 u2, Groups t, bool sharp, out BsdfSample s, out GroupEval e) {
    e = GroupEval(vec3(0), vec3(0), vec3(0), 0.0, 0.0); s.kind = 0u; if ((sharp ? t.s : t.g) <= 1e-12) return false; float keep[MAX_LOBES], ks = b.pickSum, sum = 0.0; vec3 kw = b.sssWeight, kt = b.transparent; int n = b.count, last = -1;
    for (int k = 0; k < n; k++) { keep[k] = b.lobes[k].pick; if (lobeSharp(b.lobes[k]) != sharp) b.lobes[k].pick = 0.0; else { sum += keep[k]; last = k; } }
    b.pickSum = sum; b.count = last + 1; if (sharp) b.sssWeight = gWalk; else b.transparent = vec3(0); bool ok = bsdfSample(b, wo, u, s);
    b.pickSum = ks; b.count = n; b.sssWeight = kw; b.transparent = kt; for (int k = 0; k < n; k++) b.lobes[k].pick = keep[k];
    if (!ok) return false; if ((s.kind & (BK_SINGULAR | BK_TRANSPARENT)) != 0u || (sharp && (s.kind & BK_SSS) != 0u)) return true;
    if ((s.kind & BK_SSS) != 0u) { s.wi = sampleCosine(u2, b.sssN); s.kind = BK_DIFFUSE; s.roughness = 1.0; if (dot(s.wi, b.Ng) <= 0.0) return false; }
    e = groupEvalOne(b, wo, s.wi, t, sharp); s.pdf = sharp ? e.ps : e.pg; s.f = sharp ? e.s : e.gd + e.gs; return s.pdf > 0.0 && finite1(s.pdf) && finite3(s.f);
}
struct SurfProps { vec3 diffuse, specular; float ns, alpha; vec3 N; bool transmits, lit; }; // ns: luminance of the non-singular specular part ; alpha: its mean ; lit: something a light sample can reach
SurfProps surfProps(BSDF_REF Bsdf b, vec3 wo) { // same sums as bsdfAlbedo, with the parts the target functions need
    SurfProps r; r.diffuse = b.sssWeight; r.specular = vec3(0); r.N = b.sssN * avg3(b.sssWeight); r.ns = 0.0; r.alpha = 0.0; r.transmits = false; float w = 0.0; r.lit = maxc(b.sssWeight) > 0.0;
    for (int k = 0; k < b.count; k++) {
        Lobe l = b.lobes[k]; vec3 a = l.weight * lobeAlbedo(l, wo); float m = avg3(a); uint f = lobeFamily(l.type); r.N += (f == LT_CHIANG ? b.Ns : l.N) * m; if ((l.type & LF_DIFFUSE) != 0u) r.diffuse += a; else r.specular += a; if ((l.type & LF_SINGULAR) != 0u) continue;
        r.lit = true; if ((l.type & LF_T) != 0u || f == LT_CHIANG) r.transmits = true; if ((l.type & LF_DIFFUSE) != 0u) continue; vec2 ab = unpackHalf2x16(l.ab); r.ns += lum(a); w += m; r.alpha += m * (f == LT_GGX ? sqrt(ab.x * ab.y) : f >= LT_HAIR ? 0.2 : 1.0);
    }
    r.alpha = w > 0.0 ? r.alpha / w : 1.0; r.N = safeNormalize(r.N, b.Ns); return r;
}
#endif
