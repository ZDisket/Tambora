// Ray queries. One closest-hit walk and one shadow walk; alpha is evaluated through the VM (ALPHA_PROGRAM).
// Ray guard and iteration cap follow Slipstream's clean_rt_common.glsl / clean_rt_closest.glsl (LGPL-2.1, used here under the GNU GPL 3): NaN, zero
// direction or tmin > tmax can hang NVIDIA traversal.
#ifndef TB_TRACE_GLSL
#define TB_TRACE_GLSL
#extension GL_EXT_ray_query : require
#include "lib/surface.glsl"
#include "lib/lights.glsl"
#ifndef ALPHA_PROGRAM
#define ALPHA_PROGRAM(inst, prim, b, D, t, width, flags) vec3(0)
#define ALPHA_PRESENT(inst, prim) false
#endif
struct Hit { float t; uint inst, prim; vec2 bary; }; // inst: NONE miss; >= instanceCount: light shape (inst - instanceCount)
const uint MAX_CANDIDATES = 1024u, MAX_BOXES = 16384u; // spheres that are only near the ray cost a box each
// Strand triangle -> segment and (u, h). Meshes pass through.
void fibreRemap(uint inst, inout uint prim, inout vec2 b, vec3 D) { if ((F.flags & FR_HAS_FIBRES) == 0u) return; Instance I = getInst(inst); Mesh m = getMesh(I.mesh); if ((m.flags & MESH_CURVES) != 0u) curveHit(I, m, prim, b, D); }
bool fibreBox(uint inst, uint prim, vec3 O, vec3 D, float tmin, float tmax, out float t, out vec2 b) { Instance I = getInst(inst); return pointHit(I, getMesh(I.mesh), prim, O, D, tmin, tmax, F.shutterTime, 0.0, t, b); }
bool raySane(vec3 O, vec3 D, float tmin, float tmax) { return finite3(O) && finite3(D) && finite1(tmin) && tmax > tmin && dot(D, D) > 0.5; }

// TRACE_MAIN_SURFACE (defined before the include): the surface that a pixel mainly shows, looking past everything that lets half of the light or more through (tracePane: the nearest of these that still shows, a pane) ; xi does not matter
#ifdef TRACE_MAIN_SURFACE
float tracePane = 3.4028235e38;
#endif
// xi < 0: keep every partly transparent surface but strands, whoever shades the hit decides between it and what lies behind (alphaKept in alpha_resolve.glsl)
Hit traceClosest(vec3 O, vec3 D, float tmin, float tmax, uint mask, float width0, float spread, uint pathFlags, float xi) {
    Hit h; h.t = tmax; h.inst = NONE; h.prim = 0u; h.bary = vec2(0); if (!raySane(O, D, tmin, tmax)) return h;
    rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(F.tlas), gl_RayFlagsCullBackFacingTrianglesEXT, mask, O, tmin, D, tmax); uint n = 0u, boxes = 0u; // only strand tubes allow culling, every other instance switches it off
    while (rayQueryProceedEXT(q)) {
        if (++n > MAX_CANDIDATES) { rayQueryTerminateEXT(q); break; }
        uint id = rayQueryGetIntersectionInstanceIdEXT(q, false); bool aabb = rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionAABBEXT; float t = aabb ? 0.0 : rayQueryGetIntersectionTEXT(q, false);
        if (id >= F.instanceCount) {
            uint li = id - F.instanceCount; Light l = getLight(li); if ((l.instance & mask) == 0u) continue; // Light.instance = visibility mask
            float th; if (lightShapeHit(l, O, D, tmin, rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT ? rayQueryGetIntersectionTEXT(q, true) : tmax, th)) { if (aabb) rayQueryGenerateIntersectionEXT(q, th); else rayQueryConfirmIntersectionEXT(q); }
            continue;
        }
        uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, false); vec2 b; if (aabb) { if (++boxes > MAX_BOXES) { rayQueryTerminateEXT(q); break; } n--; if (!fibreBox(id, prim, O, D, tmin, rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT ? rayQueryGetIntersectionTEXT(q, true) : tmax, t, b)) continue; } else { b = rayQueryGetIntersectionBarycentricsEXT(q, false); fibreRemap(id, prim, b, D); }
        vec3 tr = ALPHA_PROGRAM(id, prim, b, D, t, width0 + spread * t, pathFlags); float a = (tr.x + tr.y + tr.z) / 3.0;
        // grey transparency is resolved stochastically here; coloured transparency must be shaded, so the hit is kept
        bool kept = xi < 0.0 && (getMesh(getInst(id).mesh).flags & MESH_CURVES) == 0u; if (kept && a >= 0.9999) continue;
#ifdef TRACE_MAIN_SURFACE
        const bool hit = a < 0.5; // no chance: what makes up most of the pixel. One number for all rays would let every triangle of a pane decide differently
        if (!hit && a < 0.99) tracePane = min(tracePane, t);
#else
        const bool hit = kept || maxc(tr) - minc(tr) > 0.02 || a <= 0.0 || u01(hash2(floatBitsToUint(xi), id * 7919u + prim)) >= a;
#endif
        if (hit) { if (aabb) rayQueryGenerateIntersectionEXT(q, t); else rayQueryConfirmIntersectionEXT(q); }
    }
    if (rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT) { h.t = rayQueryGetIntersectionTEXT(q, true); h.inst = rayQueryGetIntersectionInstanceIdEXT(q, true); if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) { h.prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true); h.bary = rayQueryGetIntersectionBarycentricsEXT(q, true); if (h.inst < F.instanceCount) fibreRemap(h.inst, h.prim, h.bary, D); } else if (h.inst < F.instanceCount) { h.prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true); float t; fibreBox(h.inst, h.prim, O, D, -1e30, 1e30, t, h.bary); } }
    return h;
}
// Transmittance along a segment (order independent product over every transparent candidate)
// blockers: light linking sets that cast shadows, ~0 = all
vec3 traceShadowLinked(vec3 O, vec3 D, float tmin, float tmax, float width0, float spread, uint blockers) {
    if (!raySane(O, D, tmin, tmax)) return vec3(0);
    rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(F.tlas), gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT | (blockers != ~0u ? gl_RayFlagsNoOpaqueEXT : 0u), RAY_SHADOW, O, tmin, D, tmax); vec3 T = vec3(1); uint n = 0u, boxes = 0u;
    // Transparent surfaces are noted first and their programs run afterwards: something opaque further along the ray often makes them unnecessary.
    // In portions, so that no number of leaves is too many; same surfaces in the same order, same result.
    const uint KEEP = 6u; uint ids[KEEP], prims[KEEP]; vec3 at[KEEP]; bool more = true;
    while (more) {
        uint kept = 0u;
        while (kept < KEEP) {
            more = rayQueryProceedEXT(q); if (!more) break;
            if (++n > MAX_CANDIDATES) { rayQueryTerminateEXT(q); return vec3(0); }
            uint id = rayQueryGetIntersectionInstanceIdEXT(q, false); if (id >= F.instanceCount || (blockers >> (getInst(id).linkSets >> 8u) & 1u) == 0u) continue;
            uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, false); vec2 b; float t; if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionAABBEXT) { if (++boxes > MAX_BOXES) { rayQueryTerminateEXT(q); return vec3(0); } n--; if (!fibreBox(id, prim, O, D, tmin, tmax, t, b)) continue; } else { t = rayQueryGetIntersectionTEXT(q, false); b = rayQueryGetIntersectionBarycentricsEXT(q, false); fibreRemap(id, prim, b, D); }
            if (!ALPHA_PRESENT(id, prim)) { rayQueryTerminateEXT(q); return vec3(0); }
            ids[kept] = id; prims[kept] = prim; at[kept++] = vec3(b, t);
        }
        if (!more && rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT) return vec3(0);
        for (uint i = 0u; i < kept; i++) { T *= ALPHA_PROGRAM(ids[i], prims[i], at[i].xy, D, at[i].z, width0 + spread * at[i].z, PF_SHADOW); if (maxc(T) < 1e-4) return vec3(0); }
    }
    return T;
}
vec3 traceShadow(vec3 O, vec3 D, float tmin, float tmax, float width0, float spread) { return traceShadowLinked(O, D, tmin, tmax, width0, spread, ~0u); }
#endif
