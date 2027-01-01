// Subsurface transport: random walk inside one object, or one Burley disk probe. Rays stay in the object: an acceleration structure per mesh, in object space.
// Shared by pt_sss.comp (queues of walks) and the loop mode of pt_shade.comp (a path walks on the spot): same random numbers, same decisions.
#ifndef TB_SSS_WALK_GLSL
#define TB_SSS_WALK_GLSL
#include "lib/surface.glsl"
#include "lib/sss.glsl"
#extension GL_EXT_ray_query : require
const uint WALK_LOST = 0u, WALK_OUT = 1u, WALK_ON = 2u;
uint gWalk = 0u; float walkRnd() { gWalk += 0x9e3779b9u; return u01(hash32(gWalk)); }
vec3 walkNormal(Instance I, Affine X, Mesh m, uint prim) { uvec3 ix = triIdx(m, prim); vec3 a = meshPos(m, ix.x, F.shutterTime), n = cross(xfVec(X, meshPos(m, ix.y, F.shutterTime) - a), xfVec(X, meshPos(m, ix.z, F.shutterTime) - a)); return safeNormalize((I.flags & INST_NEGATIVE_SCALE) != 0u ? -n : n, vec3(0, 0, 1)); }
// N: side the light leaves from. PS_SSS_EXIT: the next shading treats the exit as a white Lambert surface
void walkExit(inout Path p, out HitRec h, uint inst, uint prim, vec2 bary, vec3 N) { h.t = 0.0; h.inst = inst; h.prim = prim; h.bary = bary; p.D = -N; p.flags |= PS_SSS_EXIT; }
// Up to `steps` more steps of the walk of path px. WALK_OUT: p and h are the exit; WALK_ON: not done yet, p and r say where to go on
uint sssWalk(uint px, inout Path p, inout SssRec r, uint steps, out HitRec h) {
    Instance I = getInst(r.inst); Mesh m = getMesh(I.mesh); Affine X = I.toWorld, inv = I.toObject;
    gWalk = hash2(hash2(slotPixel(px), F.seed), hash2(slotSample(px), p.depths * 1031u + r.step)); rayQueryEXT q;
    // Keep the first two decisions stratified in sample space, including
    // wavefront slots. Long walks and reservoir choices use independent draws.
    Rng entry = rngInit(uvec2(px % F.width, px / F.width), F.sampleIndex,
                        F.seed, 0x200000u + hash32(p.depths));
    vec2 pick = rand2(entry);
    if (r.method == SSS_BURLEY) { // King et al. 2013: probe along one of three axes, weight every hit, keep one
        vec3 d = r.radius, N = r.N, T, B, aN, aT, aB, pk; basis(N, T, B); float ax = pick.x; if (ax < 0.5) { aN = N; aT = T; aB = B; pk = vec3(0.5, 0.25, 0.25); } else if (ax < 0.75) { aN = T; aT = N; aB = B; pk = vec3(0.25, 0.5, 0.25); } else { aN = B; aT = T; aB = N; pk = vec3(0.25, 0.25, 0.5); }
        bvec3 on = greaterThan(d, vec3(0)); float nc = float(on.x) + float(on.y) + float(on.z); if (nc == 0.0) return WALK_LOST; int k = min(int(pick.y * nc), 2), c = 0; for (int j = 0; j < 3; j++) if (on[j]) { if (k == 0) c = j; k--; }
        vec2 disk = rand2(entry);
        float rd = burleyRadius(max(disk.x, 1e-6)) * d[c], hh = sqrt(max(sqr(BURLEY_CUT * d[c]) - rd * rd, 0.0)), ph = TWO_PI * disk.y; if (!(hh > 0.0)) return WALK_LOST;
        vec3 O = p.O + aN * hh + aT * (rd * cos(ph)) + aB * (rd * sin(ph)), o = xfPoint(inv, O), dd = xfVec(inv, -aN); if (!finite3(o) || !finite3(dd) || dot(dd, dd) <= 0.0) return WALK_LOST;
        rayQueryInitializeEXT(q, accelerationStructureEXT(m.sssTlas), gl_RayFlagsNoOpaqueEXT, 255u, o, 0.0, dd, 2.0 * hh); uint n = 0u, prim = NONE; float sum = 0.0; vec2 bary = vec2(0); vec3 W = vec3(0), Ng = N, P = O;
        while (rayQueryProceedEXT(q)) {
            if (++n > 1024u) break; uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(q, false); vec3 hN = walkNormal(I, X, m, pi), hP = O - aN * rayQueryGetIntersectionTEXT(q, false), a = pk * abs(vec3(dot(aN, hN), dot(aT, hN), dot(aB, hN)));
            // Balance the three projected area densities at the actual hit.
            // Radial PDF -> area PDF requires 1/(2*pi*projectedRadius).
            // Each channel only reaches hits inside its own truncated sphere.
            float z = hh - rayQueryGetIntersectionTEXT(q, false);
            float dist = max(length(vec2(rd, z)), 1e-16);
            vec3 support = mix(vec3(0), vec3(1.0 / nc), lessThan(vec3(dist), BURLEY_CUT * d));
            vec3 projected = vec3(rd, length(vec2(z, rd * sin(ph))), length(vec2(z, rd * cos(ph))));
            vec3 density = vec3(dot(support, burleyDisk(projected.x, d)),
                                dot(support, burleyDisk(projected.y, d)),
                                dot(support, burleyDisk(projected.z, d)));
            float pdf = dot(a, density / max(projected / dist, vec3(1e-7)));
            if (!(pdf > 0.0)) continue;
            vec3 w = burleyDisk(dist, d) / pdf;
            float s = (w.x + w.y + w.z) / 3.0; sum += s; if (s > 0.0 && walkRnd() * sum < s) { prim = pi; bary = rayQueryGetIntersectionBarycentricsEXT(q, false); W = w / s; Ng = hN; P = hP; }
        }
        if (prim == NONE || !(sum > 0.0)) return WALK_LOST; if ((r.step & 0x80000000u) != 0u) Ng = -Ng; p.T *= W * sum; p.O = P; walkExit(p, h, r.inst, prim, bary, Ng); return WALK_OUT;
    }
    vec3 st, al, T = p.T, P = p.O, D = p.D; sssCoefficients(r, st, al); float g = r.g;
    vec3 lowA = min(al / 0.2, vec3(1)); if (r.step == 0u) T = mix(vec3(0), T / max(r.albedo, vec3(1e-8)), greaterThan(r.albedo, vec3(0))) * lowA; al = max(al, vec3(0.2)); // the surface colour comes back through the scattering ; very dark media scatter more with less weight
    uint end = min(r.step + steps, SSS_MAX_STEPS);
    for (; r.step < end; r.step++) {
        vec3 t_ = st, s_ = st * al; if (r.step > 9u && g != 0.0) { vec3 q_ = s_ * (1.0 - g); t_ = st - s_ + q_; s_ = q_; g = 0.0; st = t_; al = s_ / t_; } // similarity theory: isotropic after ten steps
        vec3 pk = abs(T * al); float ps = pk.x + pk.y + pk.z; if (!(ps > 1e-7) || !finite1(ps)) return WALK_LOST; pk /= ps; float u = r.step == 0u ? pick.x : walkRnd(); int c = u < pk.x ? 0 : u < pk.x + pk.y ? 1 : 2;
        float t = -log(max(1e-7, 1.0 - (r.step == 0u ? pick.y : walkRnd()))) / t_[c]; vec3 o = xfPoint(inv, P), d = xfVec(inv, D); if (!finite3(o) || !finite3(d) || !finite1(t) || dot(d, d) <= 0.0) return WALK_LOST;
        rayQueryInitializeEXT(q, accelerationStructureEXT(m.sssTlas), gl_RayFlagsOpaqueEXT, 255u, o, 0.0, d, max(t, 1e-30)); for (uint k = 0u; k < 4u && rayQueryProceedEXT(q); k++) { }
        if (rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
            t = rayQueryGetIntersectionTEXT(q, true); vec3 Tr = exp(-t_ * t); p.T = T * Tr / max(dot(pk, Tr), 1e-30); if (!finite3(p.T)) return WALK_LOST; uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true); vec3 N = walkNormal(I, X, m, prim); p.O = P + D * t; walkExit(p, h, r.inst, prim, rayQueryGetIntersectionBarycentricsEXT(q, true), dot(N, D) < 0.0 ? -N : N); return WALK_OUT;
        }
        vec3 Tr = exp(-t_ * t); T *= s_ * Tr / max(dot(pk, t_ * Tr), 1e-30); P += D * t; D = sampleHG(D, g, vec2(walkRnd(), walkRnd()));
        float mx = maxc(T); if (mx < 0.05) { if (walkRnd() >= 0.25 + mx * 15.0) return WALK_LOST; T /= 0.25 + mx * 15.0; } // roulette
    }
    if (r.step >= SSS_MAX_STEPS) return WALK_LOST; p.T = T; p.O = P; p.D = D; return WALK_ON;
}
#endif
