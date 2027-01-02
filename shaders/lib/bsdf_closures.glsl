// Closure constructors, included by bsdf.glsl.
// bsdfAddClosure() builds every closure, including the layered Principled BSDF. All microfacet lobes pass through one loop body, so a shader that can
// meet any closure (the material VM) contains the expensive table and Fresnel code once. Prefer it over the bsdfAdd* wrappers below, which fill the
// parameter block for a single closure and are meant for callers that know their closure at compile time.
// Parameterisation and layering follow Cycles (Blender 5.3.1) kernel/svm/closure.h and kernel/closure/*.h, Apache-2.0, see docs/THIRD_PARTY.md.
#ifndef TB_BSDF_CLOSURES_GLSL
#define TB_BSDF_CLOSURES_GLSL
// Parameter block. Member order = constant block of OP_CL_PRINCIPLED (docs/VM.md), 50 floats. N/coatN/T: 0 = not connected (smooth normal / N / isotropic).
// Other closures use the members named in the CL_* table; colours and weights multiply.
struct Principled {
    vec3 baseColor; float metallic, roughness, ior, alpha, diffuseRoughness, sssWeight; vec3 sssRadius; float sssScale, sssIor, sssAniso, specLevel; vec3 specTint; float anisotropic, anisoRotation;
    float transmission, dispScale, dispAbbe, coatWeight, coatRoughness, coatIor; vec3 coatTint; float sheenWeight, sheenRoughness; vec3 sheenTint; vec3 emissionColor; float emissionStrength, filmNm, filmIor; vec3 N, coatN, T;
    uint mode;        // VM mode bits: 1 multiscatter GGX (else plain GGX; Beckmann maps to plain GGX), bits 1-2 subsurface method (0 Burley, 1 random walk, 2 skin), 8 thin wall
    float wavelength; // um; > 0: evaluate dispersion for this wavelength (the integrator picks one per path and tints the throughput); 0 = none
};
const uint CL_DIFFUSE = 0u;      // baseColor, roughness, N
const uint CL_TRANSLUCENT = 1u;  // baseColor, N
const uint CL_GLOSSY = 2u;       // baseColor, roughness, anisotropic (-1..1), anisoRotation, N, T; mode bit 0 multiscatter, bit 4 Ashikhmin-Shirley
const uint CL_F82 = 3u;          // Metallic node: baseColor, specTint = edge tint, roughness, anisotropic (0..1), anisoRotation, film*, N, T
const uint CL_CONDUCTOR = 4u;    // Metallic node, physical: baseColor = n, specTint = k, rest as CL_F82
const uint CL_GLASS = 5u;        // baseColor, roughness, ior, anisotropic (-1..1), anisoRotation, film*, N, T
const uint CL_REFRACT = 6u;      // baseColor, roughness, ior, N
const uint CL_SHEEN = 7u;        // baseColor, roughness, N (microfiber)
const uint CL_VELVET = 8u;       // baseColor, roughness = sigma, N (Ashikhmin)
const uint CL_TOON_D = 9u, CL_TOON_G = 10u; // baseColor, N; x.x = size, x.y = smooth
const uint CL_HAIR_R = 11u, CL_HAIR_T = 12u; // baseColor, roughness = roughness u, T = fibre tangent; x.x = roughness v, x.y = offset (radians)
const uint CL_CHIANG = 13u;      // Principled Hair: baseColor = absorption sigma (hairSigmaFrom*), roughness, ior, T = fibre tangent; x = radial roughness, offset, h, coat. The Huang model is not implemented; use this one.
                                 // h in [-1,1] is the offset of the hit across the fibre: dot(cross(Ng, T), cross(T, normalize(cross(T, wo)))) for tubes, the cross coordinate for ribbons
const uint CL_PRINCIPLED = 14u;
const uint CL_THIN = 15u;        // infinitely thin glass sheet: baseColor = transmission tint, specTint = reflection tint, roughness, ior, film*, N
Principled principledDefault() {
    return Principled(vec3(0.8), 0.0, 0.5, 1.5, 1.0, 0.0, 0.0, vec3(1, 0.2, 0.1), 0.005, 1.4, 0.0, 0.5, vec3(1), 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.03, 1.5, vec3(1), 0.0, 0.5, vec3(1), vec3(1), 0.0, 0.0, 1.33, vec3(0), vec3(0), vec3(0), 3u, 0.0);
}

void bsdfAddEmission(BSDF_REF Bsdf b, vec3 e) { b.emission += e; }
void bsdfAddTransparent(BSDF_REF Bsdf b, vec3 weight) { weight = max(weight, vec3(0)); if (avg3(weight) >= BSDF_CUTOFF) b.transparent += weight; }
void bsdfAddHoldout(BSDF_REF Bsdf b, float weight) { b.holdout += max(weight, 0.0); }
void addDiffuseLobe(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float roughness, bool translucent, vec3 wo) {
    Lobe l = lobeNew(LT_DIFFUSE | LF_DIFFUSE | (translucent ? LF_T | LF_FLIP : LF_R), weight, N); roughness = saturate(roughness);
    if ((BSDF_FEATURES & BF_ROUGH_DIFFUSE) != 0u && roughness >= 1e-5) { // energy-preserving Oren-Nayar (Fujii + OpenPBR multiscatter term)
        float a, c; orenNayarAB(roughness, a, c); vec3 alb = saturate3(color); float Ea = a * PI + (TWO_PI - 5.6) / 3.0 * c, Ev = a * PI + c * orenNayarG(max(dot(N, wo), 0.0));
        setAB(l, max(INV_PI * alb * (Ea / (1.0 - Ea)) / (1.0 - alb * (1.0 - Ea)) * (1.0 - Ev), vec3(0)), vec3(0)); l.e = packHalf2x16(vec2(roughness, 0));
    }
    bsdfPush(b, l, vec3(1));
}
// Subsurface: merges into the one entry point of the Bsdf. radius = socket radius * scale (metres).
void bsdfAddSss(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, vec3 radius, float ior, float anisotropy, float alpha, uint method, vec3 wo) {
    N = closureNormal(b, N); vec3 w = max(weight * color, vec3(0)); bvec3 tiny = lessThan(radius, vec3(1e-8)); vec3 d = mix(vec3(0), w, tiny); w -= d; if (any(tiny)) addDiffuseLobe(b, d, color, N, 0.0, false, wo);
    float a = avg3(w); if (!(a >= BSDF_CUTOFF)) return; float o = avg3(b.sssWeight), t = a / (a + o); vec3 sum = b.sssWeight + w;
    b.sssRadius = mix(b.sssRadius, (b.sssRadius * b.sssWeight + radius * w) / max(sum, vec3(1e-20)), greaterThan(sum, vec3(0))); b.sssAlbedo = mix(b.sssAlbedo, saturate3(color), t); b.sssWeight = sum;
    b.sssN = safeNormalize(mix(b.sssN, validReflectionNormal(b.Ng, wo, N), t), N); b.sssIor = mix(b.sssIor, clamp(ior, 1.01, 3.8), t); b.sssAniso = mix(b.sssAniso, clamp(anisotropy, -0.99, method == 1u ? 0.99 : 0.9), t); b.sssAlpha = mix(b.sssAlpha, method == 2u ? 1.0 : alpha, t); b.sssMethod = method;
}
// For deep bounces or tiers without subsurface transport: shade it as diffuse.
void bsdfSssToDiffuse(BSDF_REF Bsdf b, vec3 wo) { vec3 w = b.sssWeight; b.sssWeight = vec3(0); addDiffuseLobe(b, w, vec3(1), b.sssN, 0.0, false, wo); }

void lobeSetFilm(inout Lobe l, float nm, float ior) { if (nm > FILM_CUTOFF) { l.type |= LF_FILM; l.e = packHalf2x16(vec2(min(nm, 60000.0), max(ior, 1e-3))); } }
// Infinitely thin dielectric sheet (OpenPBR thin-walled): reflectance and transmittance with all internal bounces summed. tintT = transmittance at normal incidence.
void thinSheet(float c, float ior, vec3 tintR, vec3 tintT, float filmNm, float filmIor, out vec3 RR, out vec3 TT) {
    Lobe s = lobeNew(LT_GGX | LF_R | LF_T | FK_DIEL, vec3(1), vec3(0, 0, 1)); setAB(s, saturate3(f0FromIor(ior) * tintR), vec3(1)); float ct2 = refractCos2(c, ior), ct = sqrt(max(ct2, 1e-8)); vec3 R[2], T;
    for (int k = 0; k < 2; k++) { s.ior = k == 0 ? ior : 1.0 / ior; lobeSetFilm(s, k == 0 ? filmNm : filmNm * ior, k == 0 ? filmIor : filmIor / ior); lobeFresnel(s, k == 0 ? c : ct, R[k], T); } // front face, then the back face seen from inside
    vec3 col = pow(clamp(tintT, vec3(0), vec3(1)), vec3(1.0 / ct)), r = R[1] * col; TT = ct2 <= 0.0 ? vec3(0) : col * (1.0 - R[0]) * (1.0 - R[1]) / max(1.0 - r * r, vec3(1e-6)); RR = R[0] + TT * r;
}
void anisoAlpha(bool principled, float roughness, float t, bool hasT, out float ax, out float ay) { // Principled and Metallic: 0..1, Glossy and Glass: -1..1
    float a = sqr(saturate(roughness)); ax = ay = a; if (!hasT) return;
    if (principled) { float s = sqrt(1.0 - saturate(t) * 0.9); ax = a / s; ay = a * s; }
    else { t = clamp(t, -0.99, 0.99); float k = 1.0 - abs(t); ax = t < 0.0 ? a / k : a * k; ay = t < 0.0 ? a * k : a / k; }
}
vec3 layerBelow(vec3 w, vec3 albedo) { return clamp(w - albedo, vec3(0), w); }

void lobeSetGgxShape(inout Lobe l, vec2 al, vec3 tangent, bool coat) {
    al = clamp(al, vec2(0), vec2(1)); float g = sqrt(al.x * al.y), dev = (l.type & (LF_T | LF_FLIP)) == LF_T ? abs(l.ior - 1.0) : 1.0;
    // Transmission at near-unit ior deflects by less than 0.03 degrees.
    if (g <= ALPHA_SINGULAR || g * dev < 4e-4) l.type |= LF_SINGULAR;
    al = max(al, vec2(ALPHA_SINGULAR)); l.ab = packHalf2x16(al); if (al.x != al.y && !coat) l.T = packN(normalize(tangent));
}

// Lambert and single-scatter isotropic Glossy both have unit selection albedo.
// Glossy uses FK_ONE and needs neither Fresnel data nor energy compensation.
void bsdfAddSimple(BSDF_REF Bsdf b, bool glossy, vec3 weight, float roughness, vec3 N, vec3 wo) {
    Lobe l = lobeNew(glossy ? LT_GGX | LF_R : LT_DIFFUSE | LF_R | LF_DIFFUSE, weight, closureNormal(b, N));
    if (glossy) { l.N = validReflectionNormal(b.Ng, wo, l.N); lobeSetGgxShape(l, vec2(sqr(saturate(roughness))), vec3(0), false); }
    bsdfPush(b, l, vec3(1));
}

const uint ST_COAT = 0u, ST_METAL = 1u, ST_GLASS = 2u, ST_THIN_T = 3u, ST_SPEC = 4u, ST_PLAIN = 5u; // microfacet stages, in layering order
void bsdfAddClosure(BSDF_REF Bsdf b, uint cl, vec3 weight, Principled p, vec4 x, vec3 wo) {
    bool pr = cl == CL_PRINCIPLED, refl = (b.flags & BFL_NO_REFLECT_CAUSTICS) == 0u, refr = (b.flags & BFL_NO_REFRACT_CAUSTICS) == 0u, multi = (p.mode & 1u) != 0u, thin = pr ? (p.mode & 8u) != 0u : cl == CL_THIN;
    vec3 N = closureNormal(b, p.N), cN = safeNormalize(p.coatN, N), w = vec3(1), col = max(p.baseColor, vec3(0)), base = min(col, vec3(1)), sTint = max(p.specTint, vec3(0)), sheenTint = max(p.sheenTint, vec3(0)); // w: what reaches the current layer
    float ior = max(p.ior, 1e-3), coat = pr ? max(p.coatWeight, 0.0) : 0.0, sheen = pr ? max(p.sheenWeight, 0.0) : 0.0, metallic = pr ? saturate(p.metallic) : 1.0, trans = pr ? saturate(p.transmission) : 1.0, rough = p.roughness, sheenRough = p.sheenRoughness, eta = ior, f0 = f0FromIor(ior);
    bool ash = (BSDF_FEATURES & BF_TOON_VELVET) != 0u && cl == CL_GLOSSY && (p.mode & 16u) != 0u && rough > 0.12; // mode bit 16: Ashikhmin-Shirley. Sharper lobes (exponent above 9000) are GGX: they look the same and stay numerically sound
    vec3 sheenN = N, tintT = vec3(1); uint st = 0u; // bit mask of stages
    if (pr) {
        b.thin = b.thin || thin; float alpha = saturate(p.alpha); bsdfAddTransparent(b, weight * (1.0 - alpha)); w *= alpha; sheenN = safeNormalize(mix(N, cN, min(coat, 1.0)), N);
        float level = max(p.specLevel, 0.0); if (level != 0.5) { eta = iorFromF0(f0 * 2.0 * level); if (ior < 1.0) eta = 1.0 / eta; }
        st = (coat > BSDF_CUTOFF ? 1u << ST_COAT : 0u) | (metallic > BSDF_CUTOFF ? 1u << ST_METAL : 0u) | (trans > BSDF_CUTOFF ? (thin ? 3u : 1u) << ST_GLASS : 0u) | (eta != 1.0 || p.filmNm > FILM_CUTOFF ? 1u << ST_SPEC : 0u);
    } else if (cl == CL_SHEEN) { sheen = 1.0; sheenTint = col; sheenRough = rough; }
    else if (cl == CL_F82 || cl == CL_CONDUCTOR) st = 1u << ST_METAL; else if (cl == CL_GLASS) st = 1u << ST_GLASS; else if (cl == CL_THIN) st = 3u << ST_GLASS; else if (cl == CL_GLOSSY && !ash || cl == CL_REFRACT) st = 1u << ST_PLAIN;

    if ((BSDF_FEATURES & BF_SHEEN) != 0u && sheen > BSDF_CUTOFF) { // sheen lies on top of the coat
        vec3 t = lutSheen(dot(sheenN, wo), clamp(sheenRough, 1e-3, 1.0));
        if (abs(t.x) >= 1e-3 && t.z >= 1e-5) { vec3 sw = w * sheen * sheenTint * t.z; Lobe l = lobeNew(LT_SHEEN | LF_R | LF_DIFFUSE, weight * sw, sheenN); l.ab = packHalf2x16(t.xy); bsdfPush(b, l, vec3(1)); w = layerBelow(w, vec3(maxc(sw))); }
    }
    vec3 wEmit = w, T = p.T, wT = vec3(0); bool hasT = (BSDF_FEATURES & BF_ANISOTROPY) != 0u && dot(T, T) > 1e-12 && p.anisotropic != 0.0; float ax, ay; anisoAlpha(pr || cl == CL_F82 || cl == CL_CONDUCTOR, rough, p.anisotropic, hasT, ax, ay); if (hasT && p.anisoRotation != 0.0) T = rotateAbout(normalize(T), N, p.anisoRotation * TWO_PI);
    if (cl == CL_REFRACT) ax = ay = sqr(saturate(rough));
    for (; st != 0u; st &= st - 1u) {
        uint s = uint(findLSB(st)); Lobe l = lobeNew(LT_GGX | LF_R | FK_DIEL, w, N); vec2 al = vec2(ax, ay); vec3 A = vec3(0), B = vec3(0), Fss = vec3(1); bool comp = multi, on = refl; float filmNm = p.filmNm, filmIor = p.filmIor;
        if (s == ST_COAT) { l.N = cN; l.weight *= coat; l.ior = max(p.coatIor, 1.0); al = vec2(sqr(saturate(p.coatRoughness))); A = vec3(f0FromIor(l.ior)); Fss = vec3(fresnelDielectricAvg(l.ior)); comp = l.ior > 1.0; filmNm = 0.0; }
        else if ((BSDF_FEATURES & BF_METAL) != 0u && s == ST_METAL) {
            l.weight *= metallic; l.type ^= FK_DIEL ^ (cl == CL_CONDUCTOR ? FK_COND : FK_F82);
            if (cl == CL_CONDUCTOR) { A = min(col, vec3(1e3)); B = min(sTint, vec3(1e3)); Fss = fresnelConductorAvg(A, B); } else { A = base; B = f82B(A, mix(A, vec3(1), F82_S5) * min(sTint, vec3(1))); Fss = fresnelF82Avg(A, B); }
        } else if (!thin && (s == ST_GLASS || s == ST_THIN_T)) {
            if (s == ST_GLASS) wT = w; l.weight = wT * (pr ? vec3(trans) : col); float n = ior; if (p.wavelength > 0.0 && p.dispScale > 0.0) n = max(ior + (ior - 1.0) * saturate(p.dispScale) / max(p.dispAbbe, 1e-3) * 0.52345 * (1.0 / sqr(p.wavelength) - 2.8963), 1e-3); // Cauchy, OpenPBR eq. 55-56
            l.ior = b.entering ? n : 1.0 / n; l.type ^= (refl ? 0u : LF_R) | (refr ? LF_T : 0u); on = refl || refr; A = f0 * (pr ? sTint : vec3(1)); B = pr ? sqrt(base) : vec3(1); Fss = pr ? B : base; if (!b.entering) { filmIor /= n; filmNm *= n; } // film seen from inside, in units of the glass: the optical path stays the same, which keeps the interface reciprocal (Cycles rescales the ior only; spheres differ by < 0.3 %)
            // An ior near 1 (water set to 1.1) hardly bends what passes: that part stays sharp (lobeSetGgxShape), but the reflection keeps its blur. Two lobes then: the reflection here, the rest in the stage that thin sheets use for theirs. A blurred and a sharp part do not add up to 1 where the reflectance changes within the blur: nearer still to 1, and from inside close to total reflection. All sharp there
            float g = sqrt(ax * ay), dev = abs(l.ior - 1.0), cg = dot(N, wo); if (refl && refr && g >= 4e-4 && g * dev < 4e-4 && g * g < 2e-3 * dev && (b.entering || 1.0 - (1.0 - cg * cg) / (l.ior * l.ior) > 16.0 * cg * g)) { comp = false; if (s == ST_GLASS) { l.type ^= LF_T; st |= 1u << ST_THIN_T; } else l.type ^= LF_R; }
        } else if (s == ST_GLASS) { // thin sheet: mirror lobe, remembers the transmitted part for the next stage
            vec3 RR, TT; thinSheet(clamp(dot(validReflectionNormal(b.Ng, wo, N), wo), 0.0, 1.0), ior, sTint, base, p.filmNm, p.filmIor, RR, TT); wT = w * trans * TT; l.weight *= trans * RR; l.type &= ~LF_FRESNEL; al = vec2(sqr(saturate(rough))); Fss = min(sTint, vec3(1)); filmNm = 0.0;
        } else if (s == ST_THIN_T) {
            float a = saturate(sqr(saturate(rough)) * 3.4 * (ior - 1.0) * sqr(ior - 0.5) / (ior * ior * ior)); al = vec2(a); l.weight = wT; l.type = LT_GGX | LF_T | LF_FLIP | FK_ONE; on = refr; filmNm = 0.0; // two refractions widen the lobe (Kulla & Conty 2017)
            if (refr && a <= ALPHA_SINGULAR && (b.flags & BFL_THIN_TRANSPARENT) != 0u) { bsdfAddTransparent(b, weight * wT); on = false; }
        } else if (s == ST_SPEC) { l.ior = eta; A = min(f0 * 2.0 * max(p.specLevel, 0.0) * sTint, vec3(1)); float r0 = f0FromIor(eta); Fss = mix(A, vec3(1), saturate((fresnelDielectricAvg(eta) - r0) / max(1.0 - r0, 1e-6))); }
        else { l.weight *= col; l.type &= ~LF_FRESNEL; Fss = base; filmNm = 0.0; if (cl == CL_REFRACT) { l.type ^= LF_R | LF_T; l.ior = b.entering ? ior : 1.0 / ior; comp = false; on = refr; } }

        // shared finish: shape, Fresnel data, energy compensation, albedo
        l.N = validReflectionNormal(b.Ng, wo, l.N); float cosO = dot(l.N, wo); lobeSetGgxShape(l, al, T, s == ST_COAT);
        setAB(l, A, B); lobeSetFilm(l, filmNm, filmIor); vec3 before = l.weight, R = vec3(0), Tr = vec3(0);
        if (on) { if (comp) lobeCompensate(l, wo, Fss); lobeGgxAlbedo(l, cosO, R, Tr); if ((l.type & LF_FLIP) != 0u) Tr = vec3(0); vec3 dark = l.weight; l.weight *= weight;
#ifdef SHADOW_TRANSMISSION
            // Reuse the Fresnel result, respecting the same cutoff and lobe limit as glassToTransparent.
            int previous = b.count;
#endif
            bsdfPush(b, l, R + Tr);
#ifdef SHADOW_TRANSMISSION
            if (b.count != previous && (l.type & LF_T) != 0u) b.transmitted += l.weight * ((l.type & LF_FLIP) != 0u ? R : Tr);
#endif
            l.weight = dark;
        }
        // what is left for the layers below
        if (s == ST_COAT) { vec3 tint = pow(clamp(p.coatTint, vec3(0), vec3(1)), vec3(l.ior / sqrt(max(l.ior * l.ior - 1.0 + cosO * cosO, 1e-4)))); w = layerBelow(w, (1.0 - tint * (1.0 - R)) * before); wEmit = w; } // absorption along the refracted path (OpenPBR 3.4.2)
        else if (s == ST_METAL) w *= 1.0 - metallic; else if (s == ST_GLASS) w *= 1.0 - trans; else if (s == ST_SPEC && on) w = layerBelow(w, l.weight * maxc(R));
    }
    if (pr) {
        b.emission += weight * wEmit * p.emissionColor * p.emissionStrength; float sss = saturate(p.sssWeight); vec3 dw = weight * w * col * (1.0 - sss), sw = weight * w * sss, tw = vec3(0); uint method = (p.mode >> 1) & 3u;
        if (sss > BSDF_CUTOFF) { if (thin) { float an = clamp(p.sssAniso, -1.0, 1.0); dw += sw * base * (0.5 - 0.5 * an); tw = sw * base * (0.5 + 0.5 * an); } else bsdfAddSss(b, sw, base, N, max(p.sssRadius * p.sssScale, vec3(0)), method == 2u ? p.sssIor : eta, p.sssAniso, sqr(saturate(rough)), method, wo); }
        for (int k = 0; k < 2; k++) addDiffuseLobe(b, k == 0 ? dw : tw, col, N, p.diffuseRoughness, k == 1, wo);
    } else if (cl <= CL_TRANSLUCENT) addDiffuseLobe(b, weight * col, col, cl == CL_TRANSLUCENT ? validReflectionNormal(b.Ng, wo, N) : N, cl == CL_TRANSLUCENT ? 0.0 : rough, cl == CL_TRANSLUCENT, wo);
    else if ((BSDF_FEATURES & BF_TOON_VELVET) != 0u && cl >= CL_VELVET && cl <= CL_TOON_G) {
        Lobe l = lobeNew((cl == CL_VELVET ? LT_VELVET : LT_TOON) | LF_R | (cl == CL_TOON_G ? 0u : LF_DIFFUSE), weight * col, N); l.ab = packHalf2x16(cl == CL_VELVET ? vec2(clamp(rough, 0.01, 1.0), 0) : vec2(clamp(x.x, 2e-3, 1.0), saturate(x.y)) * (PI * 0.5)); if (cl != CL_TOON_G || refl) bsdfPush(b, l, vec3(1));
    } else if (ash) {
        Lobe l = lobeNew(LT_ASHIKHMIN | LF_R, weight * col, validReflectionNormal(b.Ng, wo, N)); l.ab = packHalf2x16(clamp(vec2(ax, ay), vec2(1e-4), vec2(1))); if (ax != ay) l.T = packN(normalize(T)); if (refl) bsdfPush(b, l, vec3(1));
    } else if ((BSDF_FEATURES & BF_HAIR) != 0u && cl >= CL_HAIR_R && cl <= CL_CHIANG) {
        vec3 X, Y; basis(b.Ns, X, Y); X = safeNormalize(p.T, X); Lobe l = lobeNew(LT_HAIR | (cl == CL_HAIR_T ? LF_T : LF_R), weight, validReflectionNormal(b.Ng, wo, b.Ns));
        if (cl == CL_CHIANG) {
            float v = clamp(rough, 1e-3, 1.0), s = clamp(x.x, 1e-3, 1.0), v0 = clamp((1.0 - saturate(x.w)) * v, 1e-3, 1.0); l.type = LT_CHIANG | LF_R | LF_T; l.N = X; l.ior = max(p.ior, 1.001);
            l.ab = packHalf2x16(vec2(hairBetaM(v), hairBetaN(s))); setAB(l, min(col, vec3(1e4)), vec3(hairBetaM(v0), clamp(x.z, -1.0, 1.0), -x.y)); l.e = packHalf2x16(vec2(s, 0)); bsdfPush(b, l, lobeAlbedo(l, wo));
        } else { l.weight *= col; l.T = packN(X); l.ab = packHalf2x16(clamp(vec2(rough, x.x), vec2(1e-3), vec2(1))); l.e = packHalf2x16(vec2(-x.y, 0)); bsdfPush(b, l, vec3(1)); }
    }
}

// --- wrappers: one per closure node ---
const uint DIST_SINGLE = 0u, DIST_MULTI = 1u;
Principled closureParams(vec3 color, vec3 N, float roughness, uint dist) { Principled p = principledDefault(); p.baseColor = color; p.N = N; p.roughness = roughness; p.mode = dist; return p; }
void bsdfAddPrincipled(BSDF_REF Bsdf b, vec3 weight, Principled p, vec3 wo) { bsdfAddClosure(b, CL_PRINCIPLED, weight, p, vec4(0), wo); }
void bsdfAddDiffuse(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float roughness, vec3 wo) { addDiffuseLobe(b, weight * color, color, closureNormal(b, N), roughness, false, wo); }
void bsdfAddTranslucent(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, vec3 wo) { addDiffuseLobe(b, weight * color, color, validReflectionNormal(b.Ng, wo, closureNormal(b, N)), 0.0, true, wo); }
void bsdfAddGlossy(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, vec3 T, float roughness, float anisotropy, float rotation, uint dist, vec3 wo) {
    Principled p = closureParams(color, N, roughness, dist); p.T = T; p.anisotropic = anisotropy; p.anisoRotation = rotation; bsdfAddClosure(b, CL_GLOSSY, weight, p, vec4(0), wo);
}
void bsdfAddMetallic(BSDF_REF Bsdf b, vec3 weight, vec3 colorOrN, vec3 tintOrK, bool physical, vec3 N, vec3 T, float roughness, float anisotropy, float rotation, float filmNm, float filmIor, uint dist, vec3 wo) {
    Principled p = closureParams(colorOrN, N, roughness, dist); p.specTint = tintOrK; p.T = T; p.anisotropic = anisotropy; p.anisoRotation = rotation; p.filmNm = filmNm; p.filmIor = filmIor; bsdfAddClosure(b, physical ? CL_CONDUCTOR : CL_F82, weight, p, vec4(0), wo);
}
void bsdfAddGlass(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, vec3 T, float roughness, float anisotropy, float rotation, float ior, float filmNm, float filmIor, uint dist, vec3 wo) {
    Principled p = closureParams(color, N, roughness, dist); p.T = T; p.anisotropic = anisotropy; p.anisoRotation = rotation; p.ior = ior; p.filmNm = filmNm; p.filmIor = filmIor; bsdfAddClosure(b, CL_GLASS, weight, p, vec4(0), wo);
}
void bsdfAddRefraction(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float roughness, float ior, vec3 wo) { Principled p = closureParams(color, N, roughness, DIST_SINGLE); p.ior = ior; bsdfAddClosure(b, CL_REFRACT, weight, p, vec4(0), wo); }
void bsdfAddThinGlass(BSDF_REF Bsdf b, vec3 weight, vec3 tintR, vec3 tintT, vec3 N, float roughness, float ior, float filmNm, float filmIor, uint dist, vec3 wo) {
    Principled p = closureParams(tintT, N, roughness, dist); p.specTint = tintR; p.ior = ior; p.filmNm = filmNm; p.filmIor = filmIor; bsdfAddClosure(b, CL_THIN, weight, p, vec4(0), wo);
}
void bsdfAddSheen(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float roughness, vec3 wo) { bsdfAddClosure(b, CL_SHEEN, weight, closureParams(color, N, roughness, 0u), vec4(0), wo); }
void bsdfAddVelvet(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float sigma, vec3 wo) { bsdfAddClosure(b, CL_VELVET, weight, closureParams(color, N, sigma, 0u), vec4(0), wo); }
void bsdfAddToon(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 N, float size, float smoothing, bool glossy, vec3 wo) { bsdfAddClosure(b, glossy ? CL_TOON_G : CL_TOON_D, weight, closureParams(color, N, 0.0, 0u), vec4(size, smoothing, 0, 0), wo); }
void bsdfAddHair(BSDF_REF Bsdf b, vec3 weight, vec3 color, vec3 T, float roughnessU, float roughnessV, float offset, bool transmission, vec3 wo) {
    Principled p = closureParams(color, vec3(0), roughnessU, 0u); p.T = T; bsdfAddClosure(b, transmission ? CL_HAIR_T : CL_HAIR_R, weight, p, vec4(roughnessV, offset, 0, 0), wo);
}
void bsdfAddHairPrincipled(BSDF_REF Bsdf b, vec3 weight, vec3 sigma, vec3 T, float h, float roughness, float radialRoughness, float coat, float ior, float offset, vec3 wo) {
    Principled p = closureParams(sigma, vec3(0), roughness, 0u); p.T = T; p.ior = ior; bsdfAddClosure(b, CL_CHIANG, weight, p, vec4(radialRoughness, offset, h, coat), wo);
}
#endif
