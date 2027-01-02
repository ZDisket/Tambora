// Shadow rays with tinted glass shadows: refractive surfaces filter the light, which needs their closures (lib/glass.glsl).
// Include first, before anything that includes surface.glsl; compile for the programs of Scene::Runs::Glass.
#ifndef TB_TRACE_GLASS_GLSL
#define TB_TRACE_GLASS_GLSL
#define VM_NO_RAYS 1
#define SHADOW_TRANSMISSION 1
#include "lib/spec.glsl"
#include "lib/surface.glsl"
#include "lib/vm.glsl"
#include "lib/trace.glsl"
// Transmittance for light that meets glass straight on (share of it) and for light that glass would bend away (the rest)
vec3 traceGlass(vec3 O, vec3 D, float tmax, float width0, float spread, float share, uint blockers) {
    if (!raySane(O, D, 0.0, tmax)) return vec3(0); vec3 A = vec3(1), V = vec3(1); uint n = 0u, boxes = 0u;
    rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(F.tlas), gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT | (blockers != ~0u ? gl_RayFlagsNoOpaqueEXT : 0u), RAY_SHADOW, O, 0.0, D, tmax);
    // An opaque hit usually makes all the transparency work unnecessary. Keep a
    // small batch in traversal order. Flush full batches even on deep foliage,
    // so there is no limit on the number of layers apart from MAX_CANDIDATES.
    const uint KEEP = 6u;
    uint ids[KEEP], prims[KEEP]; vec3 hits[KEEP];
    bool more = true;
    while (more) {
        uint kept = 0u;
        while (kept < KEEP) {
            more = rayQueryProceedEXT(q);
            if (!more) break;
            if (++n > MAX_CANDIDATES) { rayQueryTerminateEXT(q); return vec3(0); } uint id = rayQueryGetIntersectionInstanceIdEXT(q, false); if (id >= F.instanceCount || (blockers >> (getInst(id).linkSets >> 8u) & 1u) == 0u) continue; // light linking: as traceShadowLinked
            uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, false); vec2 b; float t; if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionAABBEXT) { if (++boxes > MAX_BOXES) { rayQueryTerminateEXT(q); return vec3(0); } n--; if (!fibreBox(id, prim, O, D, 0.0, tmax, t, b)) continue; } else { t = rayQueryGetIntersectionTEXT(q, false); b = rayQueryGetIntersectionBarycentricsEXT(q, false); fibreRemap(id, prim, b, D); }
            Instance I = getInst(id); Material M = getMat(instMaterial(I, getMesh(I.mesh), prim));
            // A non-diffuse light sample can only see straight through an alpha closure.
            // Avoid loading the surface and interpreting solid glass for those paths.
            uint transparent = MAT_HAS_ALPHA | (share > 0.0 ? MAT_REFRACTS : 0u);
            if ((M.flags & transparent) == 0u || M.pcSurface == NONE) { rayQueryTerminateEXT(q); return vec3(0); }
            ids[kept] = id; prims[kept] = prim; hits[kept++] = vec3(b, t);
        }
        if (!more && rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT) return vec3(0);
        for (uint i = 0u; i < kept; i++) {
            uint id = ids[i], prim = prims[i]; vec2 b = hits[i].xy; float t = hits[i].z;
            Instance I = getInst(id); Material M = getMat(instMaterial(I, getMesh(I.mesh), prim));
            ShadeData s = loadSurface(id, prim, b, D, t, width0 + spread * t, F.shutterTime); s.pathFlags = PF_SHADOW;
            Bsdf f; bsdfInit(f, s.Ng, true); f.Ns = s.N; f.flags |= BFL_THIN_TRANSPARENT;
            // For non-refractive materials the alpha program already computes the filter.
            uint program = (M.flags & MAT_REFRACTS) == 0u && M.pcAlpha != NONE ? M.pcAlpha : M.pcSurface;
            vmSurface(program, s, f); A *= saturate3(f.transparent); V *= saturate3(f.transparent + f.transmitted);
            // With zero straight-through share only ordinary transparency contributes.
            if (maxc(V) < 1e-4 || (share == 0.0 && maxc(A) == 0.0)) return vec3(0);
        }
    }
    return mix(A, V, share);
}
#endif
