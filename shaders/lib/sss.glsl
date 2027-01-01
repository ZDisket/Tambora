// Subsurface scattering. Parameters and fits follow Cycles (Blender 5.3.1) kernel/closure/bssrdf.h and
// kernel/integrator/subsurface*.h, Apache-2.0, Copyright 2011-2022 Blender Foundation, adapted; see docs/THIRD_PARTY.md.
#ifndef TB_SSS_GLSL
#define TB_SSS_GLSL
#include "lib/path.glsl"
const uint SSS_BURLEY = 0u, SSS_WALK = 1u, SSS_SKIN = 2u, SSS_LEGACY = 3u;
struct SssRec { vec3 radius; float g; vec3 albedo; uint inst; vec3 N; uint method, step; }; // position, direction and throughput live in the Path ; N: geometric normal at the entry (Burley)
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer SssBuf { SssRec r; };
const uint64_t SZ_SSS = 52ul;
const uint SSS_MAX_STEPS = 256u;

// --- parameters ---
float dipoleAlpha(float rd, float A43) { // reduced albedo of the dipole model for a diffuse reflectance, by bisection
    if (rd < 1e-4) return 0.0; if (rd >= 0.995) return 0.999999; float a = 0.0, b = 1.0, m = 0.5;
    for (int i = 0; i < 12; i++) { m = 0.5 * (a + b); float s = sqrt(3.0 * (1.0 - m)); if (0.5 * m * (1.0 + exp(-A43 * s)) * exp(-s) < rd) a = m; else b = m; } return m;
}
vec3 sssScaledRadius(uint method, vec3 r, vec3 albedo, float ior) {
    if (method == SSS_WALK) return r; if (method != SSS_SKIN) return r * (0.25 * INV_PI);
    float e = 1.0 / ior, Fdr = e * (-1.440 * e + 0.710) + 0.668 + 0.0636 * ior, A43 = (4.0 / 3.0) * (1.0 + Fdr) / (1.0 - Fdr);
    return r * sqrt(3.0 * (1.0 - vec3(dipoleAlpha(albedo.r, A43), dipoleAlpha(albedo.g, A43), dipoleAlpha(albedo.b, A43))));
}
float chiangAlpha(float A, float g) { // Chiang, Kutz, Burley 2016 with the anisotropic fit of Cycles
    float g2 = g * g, g3 = g2 * g, g4 = g3 * g, g5 = g4 * g, g6 = g5 * g, g7 = g6 * g;
    float a = 1.8260523782 - 1.28451056436 * g - 1.79904629312 * g2 + 9.19393289202 * g3 - 22.8215585862 * g4 + 32.0234874259 * g5 - 23.6264803333 * g6 + 7.21067002658 * g7;
    float b = 4.98511194385 + 0.127355959438 * exp(31.1491581433 * g - 201.847017512 * g2 + 841.576016723 * g3 - 2018.09288505 * g4 + 2731.71560286 * g5 - 1935.41424244 * g6 + 559.009054474 * g7);
    float c = 1.09686102424 - 0.394704063468 * g + 1.05258115941 * g2 - 8.83963712726 * g3 + 28.8643230661 * g4 - 46.8802913581 * g5 + 38.5402837518 * g6 - 12.7181042538 * g7;
    float d = 0.496310210422 + 0.360146581622 * g - 2.15139309747 * g2 + 17.8896899217 * g3 - 55.2984010333 * g4 + 82.065982243 * g5 - 58.5106008578 * g6 + 15.8478295021 * g7;
    float e = 4.23190299701 + 0.00310603949088 * exp(76.7316253952 * g - 594.356773233 * g2 + 2448.8834203 * g3 - 5576.68528998 * g4 + 7116.60171912 * g5 - 4763.54467887 * g6 + 1303.5318055 * g7);
    float f = 2.40602999408 - 2.51814844609 * g + 9.18494908356 * g2 - 79.2191708682 * g3 + 259.082868209 * g4 - 403.613804597 * g5 + 302.85712436 * g6 - 87.4370473567 * g7;
    float k = pow(A, 0.25); return clamp((1.0 - k) * a * pow(atan(b * A), c) + k * d * pow(atan(e * A), f), 0.0, 0.999999);
}
void sssCoefficients(SssRec r, out vec3 sigmaT, out vec3 alpha) {
    sigmaT = 1.0 / max(r.radius, vec3(1e-16));
    if (r.method == SSS_WALK || r.g < 0.0) { vec3 A = r.albedo, s = 4.20863 * A - sqrt(9.59217 + 41.6808 * A + 17.7126 * A * A) + 4.09712, s2 = s * s; alpha = clamp((1.0 - s2) / max(1.0 - r.g * s2, vec3(1e-6)), vec3(0), vec3(0.999999)); } // van de Hulst (d'Eon, Hitchhiker's Guide, eq. 53.7)
    else { alpha = vec3(chiangAlpha(r.albedo.r, r.g), chiangAlpha(r.albedo.g, r.g), chiangAlpha(r.albedo.b, r.g)); sigmaT /= 1.0 - r.g; }
}

// --- Christensen-Burley profile, d = mean free path as stored in SssRec.radius. Profile per area: burleyDisk(r, d) / (2 pi r) ---
const float BURLEY_CUT = 16.0, BURLEY_CDF = 0.9963790093708328; // truncated at 16 d
vec3 burleyDisk(float r, vec3 d) { vec3 e = exp(-r / (3.0 * max(d, vec3(1e-20)))); return mix(vec3(0), (e * e * e + e) / (4.0 * max(d, vec3(1e-20))) / BURLEY_CDF, lessThan(vec3(r), BURLEY_CUT * d)); }
float burleyRadius(float u) { // inverse CDF in units of d, Newton from a fitted start
    u *= BURLEY_CDF; float r = u <= 0.9 ? exp(u * u * 2.4) - 1.0 : 15.0;
    for (int i = 0; i < 10; i++) { float a = exp(-r / 3.0), b = a * a * a, f = 1.0 - 0.25 * b - 0.75 * a - u, g = 0.25 * (a + b); if (abs(f) < 1e-6 || g <= 0.0) break; r = max(r - f / g, 0.0); } return r;
}

vec3 sampleHG(vec3 D, float g, vec2 u) {
    float c = abs(g) < 1e-3 ? 1.0 - 2.0 * u.x : 0.0; if (abs(g) >= 1e-3) { float k = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x); c = (1.0 + g * g - k * k) / (2.0 * g); } c = clamp(c, -1.0, 1.0);
    vec3 t, b; basis(D, t, b); float s = sqrt(max(0.0, 1.0 - c * c)), p = TWO_PI * u.y; return normalize(t * (s * cos(p)) + b * (s * sin(p)) + D * c);
}
// Equivalent Burley d per unit radius for the screen-space filter: measured mean exit distance of each method against surface albedo
float sssEquivalent(uint method, float A) {
    if (method == SSS_BURLEY) return 0.0796; const float x[7] = float[7](0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95);
    const float y[21] = float[21](0.257, 0.394, 0.558, 0.818, 1.017, 1.245, 1.32, 0.315, 0.219, 0.150, 0.101, 0.072, 0.035, 0.037, 0.023, 0.031, 0.049, 0.066, 0.082, 0.106, 0.109);
    int o = int(method - 1u) * 7, i = 0; for (; i < 5 && A > x[i + 1]; i++) { } return mix(y[o + i], y[o + i + 1], saturate((A - x[i]) / (x[i + 1] - x[i])));
}
// Profile shared by raster diffusion and the local Shader to RGB estimate.
vec3 sssProfile(uint method, vec3 radius, vec3 color) {
    vec3 A = saturate3(color);
    return max(radius, vec3(0)) * vec3(sssEquivalent(method, A.r),
        sssEquivalent(method, A.g), sssEquivalent(method, A.b));
}
// Integrated normalized diffusion profile beyond the measured thickness.
// Split between the two faces of a thin sheet to limit grazing glow.
vec3 sssThrough(float thickness, vec3 d) {
    vec3 q = exp(-max(thickness, 0.0) / (3.0 * max(d, vec3(1e-12))));
    vec3 tail = saturate3((0.25 * q*q*q + 0.75 * q - (1.0 - BURLEY_CDF)) / BURLEY_CDF);
    return mix(vec3(0), tail / (1.0 + tail), greaterThan(d, vec3(1e-10)));
}
#endif
