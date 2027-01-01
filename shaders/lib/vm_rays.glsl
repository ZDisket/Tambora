// Rays cast by shader nodes: Ambient Occlusion, Bevel, Raycast. Include after vm.glsl and trace.glsl. Every surface counts as opaque here.
#ifndef TB_VM_RAYS_GLSL
#define TB_VM_RAYS_GLSL
uint gNodeSeed = 0u; // set per path vertex
bool nprNodeRay(vec3 O, vec3 D, float tmin, float tmax, bool local, uint self, uint mask, out Hit h) {
    h.t = tmax; h.inst = NONE; h.prim = 0u; h.bary = vec2(0); if (!raySane(O, D, tmin, tmax)) return false; rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(F.tlas), gl_RayFlagsNoOpaqueEXT | (mask == RAY_SSS ? 0u : gl_RayFlagsCullBackFacingTrianglesEXT), mask, O, tmin, D, tmax); uint n = 0u;
    while (rayQueryProceedEXT(q)) { if (++n > MAX_BOXES) break; uint id = rayQueryGetIntersectionInstanceIdEXT(q, false); if (id >= F.instanceCount || (local && id != self)) continue; if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT) { rayQueryConfirmIntersectionEXT(q); continue; }
        float t; vec2 b; if (fibreBox(id, rayQueryGetIntersectionPrimitiveIndexEXT(q, false), O, D, tmin, rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT ? rayQueryGetIntersectionTEXT(q, true) : tmax, t, b)) rayQueryGenerateIntersectionEXT(q, t); }
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) return false; h.t = rayQueryGetIntersectionTEXT(q, true); h.inst = rayQueryGetIntersectionInstanceIdEXT(q, true); h.prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true); if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) { h.bary = rayQueryGetIntersectionBarycentricsEXT(q, true); fibreRemap(h.inst, h.prim, h.bary, D); } else { float t; fibreBox(h.inst, h.prim, O, D, -1e30, 1e30, t, h.bary); } return true;
}
// Bevel after Cycles (kernel/svm/bevel.h, Apache-2.0, Blender Foundation): surrounding normals weighted with a cubic falloff, disk samples projected along
// three axes (King et al. 2013). Radius / bevel radius that solves 10x^2 - 20x^3 + 15x^4 - 4x^5 = xi.
bool nodeRay(vec3 O, vec3 D, float tmin, float tmax, bool local, uint self, out Hit h) {
    return nprNodeRay(O,D,tmin,tmax,local,self,127u,h);
}
#include "lib/npr.glsl"
float bevelRadius(float xi) {
    float x = 0.25;
    for (int i = 0; i < 10; i++) { float x2 = x * x, n = 1.0 - x, f = x2 * (10.0 - 20.0 * x + 15.0 * x2 - 4.0 * x2 * x) - xi, d = 20.0 * x * n * n * n; if (abs(f) < 1e-6 || d == 0.0) break; x = clamp(x - f / d, 0.0, 1.0); }
    return x;
}
VmHit vmTraceHook(uint kind, vec3 P, vec3 N, vec3 dir, float dist, uint samples, uint flags, const ShadeData sd) {
    VmHit o = VmHit(false, false, dist, vec3(0), N, 1.0); bool local = (flags & 2u) != 0u; Hit h; Rng g = Rng(hash2(gNodeSeed, hash2(kind, samples)), F.sampleIndex + gStream, 0u);
    if (kind == VM_RAY_CAST) { vec3 O = P == sd.P ? offsetOrigin(P, sd.Ng, dir) : P; if (nodeRay(O, normalize(dir), P == sd.P ? min(fibreExit(sd.inst, sd.prim, sd.bary, sd.Ng, normalize(dir), sd.time), 0.999 * dist) : 0.0, dist, local, sd.inst, h)) { ShadeData q = loadSurface(h.inst, h.prim, h.bary, normalize(dir), h.t, 0.0, F.shutterTime); o.hit = true; o.self = h.inst == sd.inst; o.t = h.t; o.P = q.P; o.N = q.N; } return o; }
    uint n = clamp(samples, 1u, 4u); // AO is a plain average: the rest comes from accumulation
    if (kind == VM_RAY_AO) { vec3 a = (flags & 1u) != 0u ? -N : N, c = (flags & 1u) != 0u ? -sd.Ng : sd.Ng; float s = 0.0; for (uint i = 0u; i < n; i++) { vec3 d = sampleCosine(rand2(g), a); if (dot(d, c) <= 0.0) continue; float far = dist <= 0.0 ? 1e30 : dist; s += nodeRay(offsetOrigin(P, sd.Ng, d), d, min(fibreExit(sd.inst, sd.prim, sd.bary, sd.Ng, d, sd.time), 0.999 * far), far, local, sd.inst, h) ? 0.0 : 1.0; } o.ao = s / float(n); return o; }
    if (sd.mesh != NONE && (getMesh(sd.mesh).flags & MESH_FIBRES) != 0u) return o; // strands and points have no edges to round
    vec3 sum = vec3(0), T, B; basis(sd.Ng, T, B); n = clamp(samples, 1u, 16u); // normalised per evaluation: fewer samples than the node asks for would change the mean, not only the noise
    for (uint i = 0u; i < n; i++) {
        vec3 r = rand3(g), X, Y, Z, pick = vec3(0.25); if (r.z < 0.5) { Z = sd.Ng; X = T; Y = B; pick.x = 0.5; } else if (r.z < 0.75) { Z = T; X = sd.Ng; Y = B; pick.y = 0.5; } else { Z = B; X = T; Y = sd.Ng; pick.z = 0.5; }
        float rd = dist * bevelRadius(r.x), hh = sqrt(max(dist * dist - rd * rd, 0.0)), ph = TWO_PI * r.y; vec3 O = P + X * (rd * cos(ph)) + Y * (rd * sin(ph)) + Z * hh; if (!raySane(O, -Z, 0.0, 2.0 * hh)) continue;
        rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(F.tlas), gl_RayFlagsNoOpaqueEXT, 127u, O, 0.0, -Z, 2.0 * hh); uint c = 0u;
        while (rayQueryProceedEXT(q)) { // every surface of the object along the ray counts, so nothing is committed
            if (++c > MAX_CANDIDATES) break; if (rayQueryGetIntersectionTypeEXT(q, false) != gl_RayQueryCandidateIntersectionTriangleEXT || rayQueryGetIntersectionInstanceIdEXT(q, false) != sd.inst) continue;
            ShadeData v = loadSurface(sd.inst, rayQueryGetIntersectionPrimitiveIndexEXT(q, false), rayQueryGetIntersectionBarycentricsEXT(q, false), -Z, rayQueryGetIntersectionTEXT(q, false), 0.0, F.shutterTime);
            vec3 pd = pick * abs(vec3(dot(sd.Ng, v.Ng), dot(T, v.Ng), dot(B, v.Ng))); float own = r.z < 0.5 ? pd.x : r.z < 0.75 ? pd.y : pd.z, k = max(dist - length(v.P - P), 0.0) / max(dist - rd, 1e-6 * dist); // power heuristic over the axes, cubic falloff
            sum += (v.backface ? -v.N : v.N) * (own / max(dot(pd, pd), 1e-12) * k * k * k);
        }
    }
    if (sd.backface) sum = -sum;
    o.N = safeNormalize(sum, N); return o;
}
#endif
