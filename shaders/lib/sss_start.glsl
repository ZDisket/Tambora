// Entry of a subsurface walk, shared by the path shader and the G-buffer of tiers 1 and 2. Include after bsdf.glsl, lights.glsl (offsetOrigin) and path.glsl.
#ifndef TB_SSS_START_GLSL
#define TB_SSS_START_GLSL
#include "lib/sss.glsl"
// Precision at the entry point, independent of distant geometry or lights.
// A scene-sized bias can skip through thin ears or disable a walk altogether.
float sssBias(vec3 P) { return max(maxc(abs(P)), 1.0) * 6e-7; }
// Is the subsurface part of this surface walked? Else it is a Lambert lobe: shorter paths than the ray offset cannot be followed.
bool sssWalks(BSDF_REF Bsdf b, const ShadeData s, bool diffSeen) { return (F.flags & FR_SSS) != 0u && s.mesh != NONE && getMesh(s.mesh).sssTlas != 0ul && !(b.sssMethod == SSS_BURLEY && diffSeen) && maxc(b.sssRadius) > 8.0 * sssBias(s.P); }
// Into the object: refraction through the GGX interface (no Fresnel, as in Cycles) or the skin model's diffuse half. false: no way in
bool sssStart(BSDF_REF Bsdf b, const ShadeData s, vec3 wo, vec3 f, inout Rng g, inout Path p, out SssRec r) {
    r.method = b.sssMethod; r.radius = sssScaledRadius(b.sssMethod, b.sssRadius, b.sssAlbedo, b.sssIor); r.g = b.sssAniso; r.albedo = b.sssAlbedo; r.inst = s.inst; r.N = s.Ng; r.step = r.method == SSS_BURLEY && s.backface ? 0x80000000u : 0u; vec3 D = -s.Ng;
        if (r.method != SSS_BURLEY) {
            vec2 u = rand2(g); bool cosine = r.method == SSS_SKIN && u.x < 0.5; if (r.method == SSS_SKIN) u.x = fract(u.x * 2.0);
            if (cosine) D = sampleCosine(u, -b.sssN); else { vec3 X, Y; basis(b.sssN, X, Y); vec3 o = vec3(dot(X, wo), dot(Y, wo), dot(b.sssN, wo)); if (o.z <= 0.0) return false; float a = max(b.sssAlpha, 1e-4), e = 1.0 / b.sssIor; vec3 q = ggxSampleVndf(o, a, a, 1.0, u), H = X * q.x + Y * q.y + b.sssN * q.z; float c = dot(H, wo); D = normalize((e * c - sqrt(max(1.0 - e * e * (1.0 - c * c), 1e-7))) * H - e * wo); }
            if (dot(D, s.Ng) >= 0.0) return false;
        }
    p.T *= f; p.O = r.method == SSS_BURLEY ? s.P : s.P - s.Ng * sssBias(s.P); p.D = D; p.width = s.coneWidth; p.tmin = 0.0; return finite3(p.T) && maxc(p.T) > 0.0;
}
#endif
