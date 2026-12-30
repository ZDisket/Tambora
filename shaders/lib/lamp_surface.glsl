// The point on a lamp that its nodes see, as Cycles has it (light_normal_uv_from_position): Normal, Object, UV and Parametric are in the space of the lamp, so a picture turns, moves and scales with it.
// Before: s.P, s.I (from the lamp to what it lights), s.prim (the lamp) and s.bary (the place on an area lamp)
#ifndef TB_LAMP_SURFACE_GLSL
#define TB_LAMP_SURFACE_GLSL
#include "lib/surface.glsl"
#include "lib/lights.glsl"
void lampSurface(Light l, inout ShadeData s) {
    const uint64_t at = F.lightLinks + 8ul * F.lightCount + 48ul * s.prim; Affine m; m.r0 = V4(at).v; m.r1 = V4(at + 16ul).v; m.r2 = V4(at + 32ul).v; // Scene::uploadLights: the inverse matrices, after the links
    s.N = s.I; if (l.type >= LIGHT_RECT && l.type != LIGHT_SUN) s.N = l.dir; else if (l.type == LIGHT_SUN) s.P = s.I; else if ((l.flags & (LIGHT_SOFT_FALLOFF | LIGHT_DELTA)) == 0u) s.N = safeNormalize(s.P - l.pos, s.I);
    s.Ng = s.N; s.Pobj = s.P; s.Nobj = s.N; vec3 q = vec3(dot(m.r0.xyz, m.r0.xyz), dot(m.r1.xyz, m.r1.xyz), dot(m.r2.xyz, m.r2.xyz)); if (!(min(q.x, min(q.y, q.z)) > 0.0)) return; // a lamp scaled to nothing
    s.Pobj = xfPoint(m, s.P); s.Nobj = safeNormalize(xfVec(m, s.N) / q, s.N); vec3 v = xfVec(m, s.I);
    if (l.type == LIGHT_SPOT) { float f = -0.5 * l.spotCos / (max(sqrt(max(1.0 - l.spotCos * l.spotCos, 0.0)), 1e-6) * v.z); s.bary = v.z < 0.0 ? 0.5 + v.xy * f : vec2(0.5); } // the whole picture fills the cone
    else if (l.type == LIGHT_POINT) { v = safeNormalize(xfVec(m, s.N), vec3(0, 0, 1)); s.bary = vec2(v.x == 0.0 && v.y == 0.0 ? 0.0 : 0.5 - atan(v.x, v.y) / TWO_PI, 1.0 - acos(clamp(v.z, -1.0, 1.0)) * INV_PI); }
    else if (l.type == LIGHT_SUN) s.bary = 0.5 - ((l.flags & LIGHT_DELTA) != 0u ? vec2(0) : v.xy * (0.5 / (sin(0.5 * l.spread) * max(length(s.I + l.dir), 1e-6))));
}
#endif
