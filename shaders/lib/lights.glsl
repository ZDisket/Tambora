// Light sampling. Every light is a map from the unit square to a direction, so a light sample is fully described by (id, uv):
// reservoirs store that pair and any pixel can re-evaluate it without a Jacobian (the density is evaluated at the new point).
// ids: [0, lightCount) analytic | [lightCount, lightCount + emTriCount) emissive triangles | last = environment
#ifndef TB_LIGHTS_GLSL
#define TB_LIGHTS_GLSL
#include "lib/surface.glsl"
// The code for light portals makes shaders compile up to 60 % longer, and few scenes have any: only those get it. Shaders without specialisation ask the frame alone
#ifdef TB_SPEC_GLSL
#define HAS_PORTALS ((SC_BSDF_FEATURES & BF_PORTALS) != 0u && F.portalCount > 0u)
#else
#define HAS_PORTALS (F.portalCount > 0u)
#endif
struct LightSample { vec3 wi; float dist; vec3 Le; float pdf; vec4 factors; bool delta; bool valid; uint flags, maxBounces; bool program; vec2 uv; float aim; vec3 toDiffuse, toGlossy, toTransmit; }; // aim: factor for the choice between samples only (never for their light), see portalAim
// `program`: Le is only the mean (textured emitter or light nodes); emit.comp replaces it with the exact value for the chosen sample at `uv`
Light getLight(uint i) { return LightRef(F.lights + uint64_t(inTable(i, F.lightLast, TBL_LIGHT)) * 128ul).l; }
EmTri getEmTri(uint i) { return EmTriRef(F.emTris + uint64_t(inTable(i, F.emTriLast, TBL_EMTRI)) * 32ul).t; }
uint envId() { return F.lightCount + F.emTriCount; }
uint lightGroupOf(uint id) { return id < F.lightCount ? getLight(id).lightGroup : id == envId() ? F.worldLightGroup : getInst(getEmTri(id - F.lightCount).instance).lightGroup; }
// light linking: lamp `id` shines on receiver set `set` (0..31)
bool lightReaches(uint id, uint flags, uint set) { return (flags & LIGHT_LINKED) == 0u || id >= F.lightCount || (U32(F.lightLinks + 8ul * id).v >> set & 1u) != 0u; }
uint lightBlockers(uint id) { return id < F.lightCount && (getLight(id).flags & LIGHT_SHADOW_LINKED) != 0u ? U32(F.lightLinks + 8ul * id + 4ul).v : ~0u; }

// the coin must not come from the low bits of u: with 2M entries a 24-bit u leaves 3 bits there, which biases the pick
uint aliasPick(uint64_t table, uint n, float u, float coin, out float pdf) {
    uint i = min(uint(u * float(n)), n - 1u); AliasEntry e = AliasRef(table + 16ul * i).e;
    // Both outcomes are in the same 16-byte record, even for a scattered environment pick.
    bool alt = coin >= e.q; pdf = alt ? e.aliasPdf : e.pdf; return alt ? e.alias : i;
}
float lightPickPdf(uint id) { return id < F.aliasCount ? AliasRef(F.lightAlias + 16ul * id).e.pdf : 0.0; }

// --- environment ---
vec2 dirToEquirect(vec3 d) { return vec2(-atan(d.y, d.x) / TWO_PI + 0.5, atan(d.z, length(d.xy)) / PI + 0.5); } // Cycles' mapping, v up
vec3 equirectToDir(vec2 uv) { float ph = -TWO_PI * (uv.x - 0.5), th = PI * (uv.y - 0.5); return vec3(cos(th) * cos(ph), cos(th) * sin(ph), sin(th)); }
uvec2 envTexel(vec3 d) { vec2 uv = dirToEquirect(d); return min(uvec2(uv * vec2(F.envW, F.envH)), uvec2(F.envW - 1u, F.envH - 1u)); }
vec3 envRadiance(vec3 d) {
    if ((F.flags & FR_ENV_CONST) != 0u) return F.envAverage;
    return texelFetch(sampler2D(uTex[F.envTex], uSmp[1]), ivec2(envTexel(d)), 0).rgb;
}
bool envKinds() { return F.envTexGlossy != F.envTex || F.envTexTransmit != F.envTex; } // the world looks different to reflected or refracted rays
vec3 envRadianceOf(uint slot, vec3 d) { return texelFetch(sampler2D(uTex[nonuniformEXT(slot)], uSmp[1]), ivec2(envTexel(d)), 0).rgb; }
vec3 envRadianceTo(vec3 d, uint flags) { // for a ray with these path flags
    if (!envKinds() || (flags & (PF_DIFFUSE | PF_VOLUME)) != 0u) return envRadiance(d);
    return envRadianceOf((flags & PF_TRANSMIT) != 0u ? F.envTexTransmit : F.envTexGlossy, d);
}
float envMapPdf(vec3 d) { // solid angle density of the importance map, without the pick probability
    if (F.envPickProb == 0.0) return 0.0; // black worlds have only a placeholder record
    // bakeWorld uses 4x2 texels for constant worlds. Both rows have equal solid angle.
    uvec2 px = uvec2(0); float p = 0.125;
    if ((F.flags & FR_ENV_CONST) == 0u) { px = envTexel(d); p = AliasRef(F.envAlias + 16ul * (px.y * F.envW + px.x)).e.pdf; }
    float st = cos(PI * ((float(px.y) + 0.5) / float(F.envH) - 0.5)), h = PI / float(F.envH);
    // texel solid angle = dphi * (sin(th1) - sin(th0)) = dphi * 2 cos(th) sin(h/2)
    return p / max(TWO_PI / float(F.envW) * 2.0 * st * sin(0.5 * h), 1e-12);
}
vec3 envMapSample(vec2 u, out float pdf) {
    if (F.envPickProb == 0.0) { pdf = 0.0; return vec3(0, 0, 1); }
    float pp; uint n = F.envW * F.envH, i;
    // Every alias threshold is exactly 1 in the constant 4x2 map. Keep the same index and jitter.
    if ((F.flags & FR_ENV_CONST) != 0u) { i = min(uint(u.x * float(n)), n - 1u); pp = 0.125; }
    else i = aliasPick(F.envAlias, n, u.x, fract(u.y * 4096.0), pp);
    uvec2 px = uvec2(i % F.envW, i / F.envW);
    // jitter inside the texel: y from u.y, x from a hash of both (u.x has no bits left)
    float jx = u01(hash2(floatBitsToUint(u.x), floatBitsToUint(u.y))); float y0 = PI * (float(px.y) / float(F.envH) - 0.5), y1 = PI * (float(px.y + 1u) / float(F.envH) - 0.5), s = mix(sin(y0), sin(y1), u.y);
    vec2 uv = vec2((float(px.x) + jx) / float(F.envW), asin(clamp(s, -1.0, 1.0)) / PI + 0.5); pdf = pp / max(TWO_PI / float(F.envW) * (sin(y1) - sin(y0)), 1e-12); return equirectToDir(uv);
}

// --- shapes ---
vec3 sampleCone(vec2 u, vec3 axis, float omc) { float q = u.x * omc, c = 1.0 - q, s = sqrt(max(0.0, q * (2.0 - q))), p = TWO_PI * u.y; vec3 t, b; basis(axis, t, b); return normalize(t * (s * cos(p)) + b * (s * sin(p)) + axis * c); }
float spotFactor(Light l, vec3 wi) { // wi: shading point -> light
    vec3 d = -wi, q = vec3(dot(d, l.axisX), dot(d, l.axisY), dot(d, l.dir)); if (q.z <= 0.0) return 0.0; float z = q.z / length(q); // X and Y axes are scaled: the cone of a scaled spot is an ellipse
    vec2 xy = q.xy / q.z; float t = sqrt(max(1.0 - l.spotCos * l.spotCos, 0.0)) / max(l.spotCos, 1e-4);
    if ((l.flags & LIGHT_SQUARE_SPOT) != 0u) { vec2 a = abs(xy) / t; float m = max(a.x, a.y); return m >= 1.0 ? 0.0 : smoothstep(0.0, 1.0, clamp((inversesqrt(1.0 + sqr(m * t)) - l.spotCos) * l.spotSmooth, 0.0, 1.0)); }
    return smoothstep(0.0, 1.0, clamp((z - l.spotCos) * l.spotSmooth, 0.0, 1.0));
}
float areaSpread(Light l, float cosL) { // Cycles area_light_spread_attenuation
    if (l.spread >= PI - 1e-4) return 1.0; float h = 0.5 * l.spread; if (h <= 0.0) return 0.0; float th = tan(h), tl = sqrt(max(0.0, 1.0 - cosL * cosL)) / max(cosL, 1e-6);
    float n = h > 0.05 ? 1.0 / (th - h) : 3.0 / (h * h * h); return max(0.0, (th - tl) * n);
}
// Position q (relative to the centre, in the plane of the lamp) in units of its half axes; the axes are skewed under a non-uniformly scaled parent
vec2 areaUV(Light l, vec3 q) { float c = dot(l.axisX, l.axisY), u = dot(q, l.axisX), v = dot(q, l.axisY); return vec2(u - c * v, v - c * u) / max(1.0 - c * c, 1e-6) / vec2(l.sizeX, l.sizeY); }
// Urena et al. 2013, "An Area-Preserving Parametrization for Spherical Rectangles"
// The part of an area lamp with a narrow beam that can light P at all: a rectangle around the circle from which P is inside the beam (as in Cycles). Samples of the whole lamp would nearly all be black.
// An ellipse becomes that rectangle where it is the smaller one; its corners outside the ellipse are black
Light beamPart(Light l, vec3 P) {
    if (l.spread >= 2.6 || (l.type != LIGHT_RECT && l.type != LIGHT_ELLIPSE) || abs(dot(l.axisX, l.axisY)) > 1e-3) return l;
    vec3 d = P - l.pos; float r = dot(d, l.dir) * tan(0.5 * l.spread) * 1.0001; if (r <= 0.0) return l; vec2 m = vec2(dot(d, l.axisX), dot(d, l.axisY)), h = vec2(l.sizeX, l.sizeY), a = max(m - r, -h), b = min(m + r, h), e = 0.5 * (b - a);
    if (min(e.x, e.y) <= 0.0) return l; float area = 4.0 * e.x * e.y; if (area >= l.area) return l; m = 0.5 * (a + b); l.pos += l.axisX * m.x + l.axisY * m.y; l.sizeX = e.x; l.sizeY = e.y; l.area = area; l.type = LIGHT_RECT; return l;
}
struct SphQuad { vec3 o, x, y, z; float z0, z0sq, x0, y0, y0sq, x1, y1, y1sq, b0, b1, b0sq, k, S; };
SphQuad sphQuad(vec3 s, vec3 ex, vec3 ey, vec3 o) {
    SphQuad q; q.o = o; float xl = length(ex), yl = length(ey); q.x = ex / xl; q.y = ey / yl; q.z = cross(q.x, q.y); vec3 d = s - o; q.z0 = dot(d, q.z); if (q.z0 > 0.0) { q.z = -q.z; q.z0 = -q.z0; }
    q.z0sq = q.z0 * q.z0; q.x0 = dot(d, q.x); q.y0 = dot(d, q.y); q.x1 = q.x0 + xl; q.y1 = q.y0 + yl; q.y0sq = q.y0 * q.y0; q.y1sq = q.y1 * q.y1;
    vec3 v00 = vec3(q.x0, q.y0, q.z0), v01 = vec3(q.x0, q.y1, q.z0), v10 = vec3(q.x1, q.y0, q.z0), v11 = vec3(q.x1, q.y1, q.z0);
    vec3 n0 = normalize(cross(v00, v10)), n1 = normalize(cross(v10, v11)), n2 = normalize(cross(v11, v01)), n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0)), g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0)), g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0)), g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    q.b0 = n0.z; q.b1 = n2.z; q.b0sq = q.b0 * q.b0; q.k = TWO_PI - g2 - g3; q.S = g0 + g1 - q.k; return q;
}
vec3 sphQuadSample(SphQuad q, vec2 u) {
    float au = u.x * q.S + q.k, fu = (cos(au) * q.b0 - q.b1) / sin(au), cu = clamp(1.0 / sqrt(fu * fu + q.b0sq) * (fu > 0.0 ? 1.0 : -1.0), -1.0, 1.0);
    float xu = clamp(-(cu * q.z0) / max(sqrt(1.0 - cu * cu), 1e-7), q.x0, q.x1), d = sqrt(xu * xu + q.z0sq), h0 = q.y0 / sqrt(d * d + q.y0sq), h1 = q.y1 / sqrt(d * d + q.y1sq), hv = h0 + u.y * (h1 - h0), h2 = hv * hv, yv = h2 < 1.0 - 1e-6 ? hv * d / sqrt(1.0 - h2) : q.y1;
    return q.o + xu * q.x + yv * q.y + q.z0 * q.z;
}
bool quadUsesSolidAngle(Light l, vec3 P, out SphQuad q) { // tiny solid angles lose all precision: sample area there
    vec3 ex = l.axisX * (2.0 * l.sizeX), ey = l.axisY * (2.0 * l.sizeY); float d2 = dot(P - l.pos, P - l.pos); if (l.area < 0.01 * d2 || abs(dot(l.axisX, l.axisY)) > 1e-3) return false; // and the method needs a right angle
    q = sphQuad(l.pos - 0.5 * ex - 0.5 * ey, ex, ey, P); return q.S > 1e-3 && abs(q.z0) > 1e-5 * (l.sizeX + l.sizeY) && finite1(q.S);
}

void emitterLive(EmTri t, out vec3 a, out vec3 b, out vec3 c) {
    Instance I = getInst(t.instance); Mesh m = getMesh(I.mesh); uvec3 ix = triIdx(m, t.prim);
    Affine X = instXf(I, (F.flags & FR_MOTION) != 0u ? F.shutterTime : 0.0);
    a = xfPoint(X, meshPos(m, ix.x, F.shutterTime)); b = xfPoint(X, meshPos(m, ix.y, F.shutterTime)); c = xfPoint(X, meshPos(m, ix.z, F.shutterTime));
}
// Static emitters already have world-space positions from the light-table bake. If anything moves, the resampled tiers write them anew for the
// time of each sample (rt_empos.comp). Other tiers with motion and oversized tables use the live instance and mesh.
void emitterVertices(uint index, EmTri t, out vec3 a, out vec3 b, out vec3 c) {
    if (F.emPos != 0ul) {
        uint64_t p = F.emPos + 36ul * inTable(index, F.emTriLast, TBL_EMTRI);
        a = V3(p).v; b = V3(p + 12ul).v; c = V3(p + 24ul).v;
    } else emitterLive(t, a, b, c);
}

// Point and spot lamps, as in Cycles. Soft falloff: a disk through the centre that faces the receiver, so nothing is ever inside the lamp; otherwise a sphere, which also lights what is inside it.
bool lampDisk(Light l) { return (l.flags & LIGHT_SOFT_FALLOFF) != 0u; }
bool lampInside(Light l, float d2) { return !lampDisk(l) && d2 <= l.sizeX * l.sizeX * 1.0001; }
float lampCone(Light l, float d2) { float x = l.sizeX * l.sizeX / d2; if (lampDisk(l)) { float h = sqrt(1.0 + x); return x / (h * (h + 1.0)); } return x / (1.0 + sqrt(max(0.0, 1.0 - x))); } // 1 - cos of the half angle seen from distance^2 d2, without cancellation
float lampOmega(Light l, float d2) { float a = PI * sqr(l.sizeX); return lampDisk(l) ? a / (d2 + sqr(l.sizeX)) : min(a / max(d2, 1e-12), TWO_PI); } // solid angle times mean cosine of a lamp straight ahead (tier 0)
vec3 envSample(vec3 P, vec2 u, out float pdf); float portalAim(vec3 P, vec3 d);
LightSample evalLight(uint id, vec2 u, vec3 P) { // pdf: solid angle density, without the pick probability
    LightSample s; s.valid = false; s.delta = false; s.program = false; s.uv = vec2(0); s.factors = vec4(1); s.pdf = 0.0; s.Le = vec3(0); s.wi = vec3(0, 0, 1); s.dist = 0.0; s.flags = LIGHT_CAST_SHADOW | LIGHT_MIS; s.maxBounces = 1024u; s.aim = 1.0; s.toDiffuse = s.toGlossy = s.toTransmit = vec3(1);
    if (id == envId()) { if (F.envHidden != 0u) s.factors = vec4((F.envHidden & RAY_DIFFUSE) != 0u ? 0.0 : 1.0, (F.envHidden & RAY_GLOSSY) != 0u ? 0.0 : 1.0, (F.envHidden & RAY_TRANSMIT) != 0u ? 0.0 : 1.0, (F.envHidden & RAY_VOLUME) != 0u ? 0.0 : 1.0); s.wi = envSample(P, u, s.pdf); s.dist = 1e30; s.Le = envRadiance(s.wi); s.valid = s.pdf > 0.0;
        if (envKinds()) { vec3 a = s.Le, b = envRadianceOf(F.envTexGlossy, s.wi), c = envRadianceOf(F.envTexTransmit, s.wi); s.Le = max(a, max(b, c)); vec3 q = 1.0 / max(s.Le, vec3(1e-20)); s.toDiffuse = a * q; s.toGlossy = b * q; s.toTransmit = c * q; } // Le: the most any of them gets
        if (HAS_PORTALS && s.valid) s.aim = portalAim(P, s.wi); return s; }
    if (id >= F.lightCount) {
        uint index = id - F.lightCount; EmTri t = getEmTri(index);
        if (!(maxc(t.Le) > 0.0)) return s; // non-emitting material slots have no baked positions
        if ((F.flags & FR_CATCHER_PASS) != 0u && (getInst(t.instance).flags & INST_SHADOW_CATCHER) == 0u) return s;
        vec3 a, v1, v2; emitterVertices(index, t, a, v1, v2);
        vec3 e1 = v1 - a, e2 = v2 - a; float r = sqrt(u.x); vec2 b = vec2(r * (1.0 - u.y), r * u.y);
        vec3 d = a + b.x * e1 + b.y * e2 - P, n = cross(e1, e2); float d2 = dot(d, d), A2 = length(n); if (d2 <= 0.0 || A2 <= 0.0) return s; s.dist = sqrt(d2); s.wi = d / s.dist; float cn = dot(n, s.wi), c = abs(cn) / A2; if (c < 1e-6 || (t.flags & (cn > 0.0 ? EM_PLUS : EM_MINUS)) != 0u) return s; // edge-on or seen from its dark side
        s.pdf = d2 / (c * 0.5 * A2); s.Le = t.Le; s.valid = true; s.program = (t.flags & EM_PROGRAM) != 0u; s.uv = b; return s;
    }
    Light l = getLight(id); s.factors = l.factors; s.flags = l.flags; s.maxBounces = l.maxBounces; s.delta = (l.flags & LIGHT_DELTA) != 0u; vec2 uv = vec2(0);
    if (l.type == LIGHT_SUN) { s.wi = s.delta ? -l.dir : sampleCone(u, -l.dir, l.sizeY); s.dist = 1e30; s.pdf = 1.0 / l.area; s.Le = l.radiance; if (HAS_PORTALS) s.aim = portalAim(P, s.wi); }
    else if (l.type == LIGHT_POINT || l.type == LIGHT_SPOT) {
        vec3 d = l.pos - P; float d2 = dot(d, d), r2 = l.sizeX * l.sizeX; if (d2 <= 0.0) return s; bool inside = lampInside(l, d2); float D = sqrt(d2), om = inside ? 2.0 : lampCone(l, d2);
        float ct = 1.0 - u.x * om, st2 = max(0.0, u.x * om * (2.0 - u.x * om)), ph = TWO_PI * u.y; vec3 ax = d / D, t, b; basis(ax, t, b); s.wi = normalize(sqrt(st2) * (cos(ph) * t + sin(ph) * b) + ct * ax);
        s.dist = lampDisk(l) ? D / ct : D * ct - (inside ? -1.0 : 1.0) * sqrt(max(0.0, r2 - d2 * st2)); s.pdf = 1.0 / (TWO_PI * om); s.Le = l.radiance; if (l.type == LIGHT_SPOT && !inside) s.Le *= spotFactor(l, s.wi);
    } else {
        const Light whole = l; l = beamPart(l, P); SphQuad q; vec3 p; bool sa = l.type == LIGHT_RECT && quadUsesSolidAngle(l, P, q);
        if (sa) { p = sphQuadSample(q, u); s.pdf = 1.0 / q.S; } else if (l.type == LIGHT_RECT) p = l.pos + l.axisX * (l.sizeX * (2.0 * u.x - 1.0)) + l.axisY * (l.sizeY * (2.0 * u.y - 1.0)); else { vec2 k = sampleDisk(u); p = l.pos + l.axisX * (l.sizeX * k.x) + l.axisY * (l.sizeY * k.y); }
        vec3 d = p - P; float d2 = dot(d, d); if (d2 <= 0.0) return s; s.dist = sqrt(d2); s.wi = d / s.dist; float c = dot(-s.wi, l.dir); if (c <= 1e-6) return s; if (!sa) s.pdf = d2 / (c * l.area);
        s.Le = l.radiance * areaSpread(l, c); uv = areaUV(whole, p - whole.pos); if (whole.type == LIGHT_ELLIPSE && dot(uv, uv) > 1.0) return s; uv = uv * 0.5 + 0.5;
    }
    s.program = l.pc != NONE; s.uv = uv;
    s.valid = s.pdf > 0.0 && maxc(s.Le) > 0.0; return s;
}

// A ray from P along wi hit light shape `id` at distance t: emitted radiance and the density evalLight would have had.
bool hitLight(uint id, vec3 P, vec3 wi, float t, out vec3 Le, out float pdf, out vec2 luv) {
    Light l = getLight(id); luv = vec2(0); Le = l.radiance; vec2 uv = vec2(0);
    if (l.type == LIGHT_POINT || l.type == LIGHT_SPOT) { vec3 d = l.pos - P; float d2 = dot(d, d); if (d2 <= 0.0) return false; bool inside = lampInside(l, d2); pdf = 1.0 / (TWO_PI * (inside ? 2.0 : lampCone(l, d2))); if (l.type == LIGHT_SPOT && !inside) Le *= spotFactor(l, wi); }
    else { float c = dot(-wi, l.dir); if (c <= 1e-6) return false; SphQuad q; Light part = beamPart(l, P); pdf = part.type == LIGHT_RECT && quadUsesSolidAngle(part, P, q) ? 1.0 / q.S : t * t / (c * part.area); Le *= areaSpread(l, c); vec3 p = P + wi * t - l.pos; uv = areaUV(l, p) * 0.5 + 0.5; }
    luv = uv;
    return true;
}
// Lamps that slightly rough mirrors get from light samples and not from the mirror ray (nearMirrorEval in lib/groups.glsl): those that look small from P, and those without MIS, which no ray shows
bool lampByLightSample(uint id, vec3 P) {
    if (id >= F.lightCount) return false; Light l = getLight(id); if ((l.flags & LIGHT_DELTA) != 0u || (l.flags & LIGHT_MIS) == 0u) return true;
    return l.type == LIGHT_SUN ? l.sizeY < 7.2e-5 : max(l.sizeX, l.type <= LIGHT_SPOT ? 0.0 : l.sizeY) < 0.012 * length(l.pos - P); // half the angle below 0.7 degrees
}
// Distance that the nodes of a lamp see: to the disk of a lamp with soft falloff
float lampRayLength(Light l, vec3 O, vec3 D, float t) { vec3 d = l.pos - O; float c = dot(d, D); return l.type <= LIGHT_SPOT && (l.flags & LIGHT_SOFT_FALLOFF) != 0u && c > 0.0 ? dot(d, d) / c : t; }
// Nearest intersection with the shape of a lamp. Area lights emit from one side and are invisible from behind.
bool lightShapeHit(Light l, vec3 O, vec3 D, float tmin, float tmax, out float t) {
    t = 0.0; if (l.type == LIGHT_SUN || (l.flags & LIGHT_DELTA) != 0u) return false; vec3 oc = O - l.pos;
    if (l.type <= LIGHT_SPOT) {
        float b = dot(oc, D), r2 = l.sizeX * l.sizeX, d2 = dot(oc, oc); if (lampDisk(l)) { if (b >= 0.0) return false; t = -d2 / b; vec3 q = oc + D * t; return dot(q, q) <= r2 && t > tmin && t < tmax; }
        vec3 q = oc - b * D; float h = r2 - dot(q, q); if (h <= 0.0) return false; t = -b - (lampInside(l, d2) ? -1.0 : 1.0) * sqrt(h); return t > tmin && t < tmax;
    }
    float c = dot(D, l.dir); if (c >= 0.0) return false; t = -dot(oc, l.dir) / c; if (!(t > tmin && t < tmax)) return false; vec3 p = oc + D * t; vec2 k = areaUV(l, p); return l.type == LIGHT_RECT ? max(abs(k.x), abs(k.y)) <= 1.0 : dot(k, k) <= 1.0;
}

// --- the sky through light portals ---
// From inside a room most of the sky is hidden, and samples of its map end at the walls. Where the scene has portals, half of the samples go through those that face P, chosen by about the solid
// angle they fill, the other half through the map as before. The density counts both ways, so a portal in a wrong place costs samples but no light. Rays that hit the sky ask envPdf from where they started.
const float PORTAL_SHARE = 0.5;
float portalWeight(Light l, vec3 P) { vec3 d = P - l.pos; float h = dot(d, l.dir), r = sqrt(dot(d, d) + 0.25 * l.area); return h > 0.0 ? l.area * h / (r * r * r) : 0.0; }
float portalPdf(uint k, vec3 P, vec3 d) { float t, q; vec3 Le; vec2 uv; return lightShapeHit(getLight(F.lightCount + k), P, d, 0.0, 1e30, t) && hitLight(F.lightCount + k, P, d, t, Le, q, uv) ? q : 0.0; }
float envPdf(vec3 P, vec3 d) { // solid angle density of samples of the sky seen from P, without the pick probability
    float m = envMapPdf(d); if (!HAS_PORTALS || !(m > 0.0) && F.envPickProb == 0.0) return m; float sum = 0.0, q = 0.0;
    for (uint k = 0u; k < F.portalCount; k++) { float w = portalWeight(getLight(F.lightCount + k), P); if (w <= 0.0) continue; sum += w; q += w * portalPdf(k, P, d); }
    return sum > 0.0 ? mix(m, q / sum, PORTAL_SHARE) : m;
}
// One of several samples is kept, the one that would be brightest if nothing stood in its way. In a room that is the sun or the brightest part of the sky, behind a wall most of the time. Where a portal
// faces P, directions that miss all of them count for little in this choice. What is kept is weighted for it, so light through an opening without a portal is noisier, not darker.
float portalAim(vec3 P, vec3 d) {
    bool faced = false; for (uint k = 0u; k < F.portalCount; k++) { Light l = getLight(F.lightCount + k); if (portalWeight(l, P) <= 0.0) continue; faced = true; float t; if (lightShapeHit(l, P, d, 0.0, 1e30, t)) return 1.0; }
    return faced ? 0.05 : 1.0;
}
vec3 envSample(vec3 P, vec2 u, out float pdf) {
    if (!HAS_PORTALS || F.envPickProb == 0.0) return envMapSample(u, pdf);
    float sum = 0.0; for (uint k = 0u; k < F.portalCount; k++) sum += portalWeight(getLight(F.lightCount + k), P); if (!(sum > 0.0)) return envMapSample(u, pdf);
    if (u.x >= PORTAL_SHARE) { vec3 d = envMapSample(vec2(min((u.x - PORTAL_SHARE) / (1.0 - PORTAL_SHARE), 0.99999994), u.y), pdf); if (pdf > 0.0) pdf = envPdf(P, d); return d; }
    float x = u.x / PORTAL_SHARE * sum, w = 0.0; uint j = 0u; for (uint k = 0u; k < F.portalCount; k++) { float v = portalWeight(getLight(F.lightCount + k), P); if (v <= 0.0) continue; if (w > 0.0) { if (x < w) break; x -= w; } j = k; w = v; }
    Light l = getLight(F.lightCount + j); vec2 v = vec2(clamp(x / w, 0.0, 0.99999994), u.y); SphQuad q; bool sa = l.type == LIGHT_RECT && quadUsesSolidAngle(l, P, q); vec3 p;
    if (sa) p = sphQuadSample(q, v); else if (l.type == LIGHT_RECT) p = l.pos + l.axisX * (l.sizeX * (2.0 * v.x - 1.0)) + l.axisY * (l.sizeY * (2.0 * v.y - 1.0)); else { vec2 k = sampleDisk(v); p = l.pos + l.axisX * (l.sizeX * k.x) + l.axisY * (l.sizeY * k.y); }
    vec3 d = p - P; float d2 = dot(d, d), own; pdf = 0.0; if (d2 <= 0.0) return vec3(0, 0, 1); d /= sqrt(d2); float c = dot(-d, l.dir); if (c <= 1e-6) return d; own = sa ? 1.0 / q.S : d2 / (c * l.area);
    float all = w * own; for (uint k = 0u; k < F.portalCount; k++) if (k != j) { float o = portalWeight(getLight(F.lightCount + k), P); if (o > 0.0) all += o * portalPdf(k, P, d); } // its own density is known: rounding at the edge of the opening must not lose it
    pdf = mix(envMapPdf(d), all / sum, PORTAL_SHARE); return d;
}
// Radiance and pdf of sun `id` in direction wi; false outside its disk
bool hitSun(uint id, vec3 wi, out vec3 Le, out float pdf) { Light l = getLight(id); Le = l.radiance; pdf = 1.0 / l.area; vec3 d = wi + l.dir; return (l.flags & LIGHT_DELTA) == 0u && dot(d, d) <= 2.0 * l.sizeY; } // |wi - axis|^2 = 2 (1 - cos)
// Same for an emissive triangle (Le comes from the surface program of the hit)
float emissiveTriPdf(uint inst, uint prim, vec3 wi, float t, float time) {
    Instance I = getInst(inst); Mesh m = getMesh(I.mesh); uvec3 ix = triIdx(m, prim); Affine X = instXf(I, time); vec3 a = xfPoint(X, meshPos(m, ix.x, time));
    vec3 n = cross(xfPoint(X, meshPos(m, ix.y, time)) - a, xfPoint(X, meshPos(m, ix.z, time)) - a); float A2 = length(n); return A2 > 0.0 ? t * t / max(abs(dot(n, wi)) * 0.5, 1e-20) : 0.0;
}
#endif
