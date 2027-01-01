// SPDX-License-Identifier: GPL-3.0-or-later
// Secondary queries from Shader to RGB. Never recursively enter vmRun.
// The compact hit material is stored before pcSurface by npr_surface.py.
#ifndef TB_NPR_GLSL
#define TB_NPR_GLSL
struct NprHit { vec3 diffuse; vec3 emission; vec3 transmission; };
const uint NPR_RECORD = 32768u;
const uint NPR_HEADER = 16u;
const uint NPR_LAYERS = 12u;
vec3 nprRead3(uint i) { return uintBitsToFloat(uvec3(vmC.w[i], vmC.w[i+1u], vmC.w[i+2u])); }

NprHit nprRead(Hit hit, bool shadow) {
    Instance inst = getInst(hit.inst);
    Mesh mesh = getMesh(inst.mesh);
    Material m = getMat(instMaterial(inst, mesh, hit.prim));
    NprHit a = NprHit(vec3(0.8),vec3(0),vec3(0));
    if ((m.flags & MAT_VOLUME_ONLY) != 0u) return NprHit(vec3(0),vec3(0),vec3(1));
    if ((m.flags & NPR_RECORD) == 0u || m.pcSurface < NPR_HEADER || m.pcSurface > F.codeLast) return a;
    uint base = m.pcSurface - NPR_HEADER;
    if (vmC.w[base] != 0x4e505232u) return a;
    a.diffuse = nprRead3(base + 1u);
    a.emission = nprRead3(base + 4u);
    a.transmission = nprRead3(base + 7u);
    uint bits = vmC.w[base+10u];
    if (shadow && (bits & 32u)!=0u) return NprHit(vec3(0),vec3(0),vec3(0));
    if ((bits & 31u) != 0u) {
        Attr attr;
        if (findAttr(mesh,vmC.w[base+12u],attr)) {
            vec2 uv = fetchAttrAt(attr,mesh,hit.prim,hit.bary).xy;
            vec4 sampleValue = imgFetch(vmC.w[base+11u],uv,vec2(0),vec2(0));
            if ((bits & 1u)!=0u) a.diffuse *= sampleValue.rgb;
            if ((bits & 2u)!=0u) a.emission *= sampleValue.rgb;
            if ((bits & 4u)!=0u) {
                float f = (bits & 8u)!=0u ? 1.0 - sampleValue.a : sampleValue.a;
                a.transmission = mix(nprRead3(base+13u),a.transmission,f);
                a.diffuse *= f;
                a.emission *= f;
            }
            if ((bits & 16u)!=0u) a.transmission *= sampleValue.rgb;
        }
    }
    a.diffuse = saturate3(a.diffuse);
    a.transmission = saturate3(a.transmission);
    return a;
}

// Walk the nearest surfaces in increasing t order, including alpha mapped meshes.
// Keep the origin fixed so tmax is still the distance to the sampled light point.
vec3 nprVisibility(vec3 O,vec3 D,float farT,bool tinted) {
    vec3 tr = vec3(1);
    float nearT = 0.0;
    for (uint layer=0u;layer<NPR_LAYERS;layer++) {
        Hit h;
        if (!nprNodeRay(O,D,nearT,farT,false,NONE,RAY_SHADOW,h)) return tr;
        if (!tinted) return vec3(0);
        tr *= nprRead(h,true).transmission;
        if (maxc(tr)<1e-4) return vec3(0);
        nearT = h.t + max(1e-6,abs(h.t)*2e-6);
        if (nearT >= farT) return tr;
    }
    return vec3(0);
}

vec2 nprSequence(uint i,uint count,uint salt) {
    // Stratified radius and golden-angle rotation. A shared rotation for a
    // whole flat receiver produces moving polygonal copies of the emitter.
    // Keep each pixel's rotation stable across frames and decorrelate bounces.
    uint seed = hash2(gNodeSeed,salt);
    float k = float((F.sampleIndex + gStream)&65535u);
    vec2 shift = fract(vec2(u01(seed),u01(hash32(seed))) + k*vec2(0.754877666,0.569840291));
    return vec2((float(i)+shift.x)/float(count),fract(float(i)*0.618033989+shift.y));
}

vec3 nprShadow(const ShadeData sd,vec3 P,vec3 delta,vec3 X,vec3 Y,float radius,float softness,uint mode,uint samples) {
    uint shape = mode & 3u;
    bool distant = shape == 1u;
    bool tinted = (mode & 4u) != 0u;
    uint count = softness <= 0.0 ? 1u : clamp(samples,1u,32u);
    vec3 dir = safeNormalize(delta,sd.Ng);
    if (shape < 2u) {
        basis(dir,X,Y);
        X *= radius; Y *= radius;
    }
    vec3 tr = vec3(0);
    for (uint i=0u;i<count;i++) {
        vec2 u = nprSequence(i,count,1u);
        vec2 q = shape == 2u ? 2.0*u-1.0 : sqrt(u.x)*vec2(cos(TWO_PI*u.y),sin(TWO_PI*u.y));
        vec3 d = delta + (count>1u ? softness : 0.0)*(X*q.x+Y*q.y);
        float dlen = length(d);
        if (!(dlen>1e-8)) { tr+=vec3(1); continue; }
        vec3 D=d/dlen;
        vec3 O=offsetOrigin(P,sd.Ng,D);
        float farT=distant ? 1e30 : max(0.0,dlen-dot(O-P,D)-max(dlen*1e-5,1e-6));
        tr += nprVisibility(O,D,farT,tinted);
    }
    return tr / float(count);
}

#ifdef TB_NPR_RAYS
#include "lib/sss.glsl"
// Signed correction to direct diffuse lighting before Color Ramp / emission.
// Inputs in world units, no recursive material evaluation. Backlighting exits
// through the same object, then checks intervening opaque and tinted casters.
vec3 nprSubsurface(const ShadeData sd,vec3 N,vec3 delta,vec3 color,vec3 radius,vec3 visibility,uint mode,uint samples) {
    if (sd.inst == NONE || sd.mesh == NONE || sd.depth > 1u) return vec3(0);
    float eps = max(maxc(abs(sd.P)), 1.0) * 6e-7;
    vec3 d = sssProfile(mode & 3u, radius, color);
    float reach = maxc(d) * BURLEY_CUT;
    float len = length(delta);
    if (!(reach > 4.0 * eps) || !(len > eps)) return vec3(0);
    vec3 L = delta / len;
    N = safeNormalize(N, sd.N);
    float cosine = dot(N,L);
    bool distant = (mode & 4u) != 0u, shadows = (mode & 8u) != 0u, tinted = (mode & 16u) != 0u;
    float farT = distant ? 1e30 : len - max(len * 1e-5, eps);
    if (cosine < 0.0 && dot(sd.Ng,L) < 0.0) {
        Hit exitHit;
        if (!nprNodeRay(sd.P,L,eps * 2.0,min(reach,farT),true,sd.inst,RAY_SSS,exitHit)) return vec3(0);
        float skip = exitHit.t + 4.0 * eps;
        vec3 tr = vec3(1);
        if (shadows && skip < farT) tr = nprVisibility(sd.P + skip * L,L,farT - skip,tinted);
        return -cosine * tr * sssThrough(exitHit.t,d);
    }
    if (!shadows || cosine <= 0.0 || dot(sd.Ng,L) <= 0.0) return vec3(0);
    // Reproject a stratified Burley disk onto the local surface. Reject
    // disconnected samples and avoid baking the albedo into the estimator.
    vec3 T,B; basis(sd.Ng,T,B);
    vec3 sum = vec3(0), mass = vec3(0);
    uint count = clamp(samples, 1u, 8u);
    for (uint k=0u; k<count; k++) {
        vec2 u = nprSequence(k,count,11u);
        uint channel = (k + F.sampleIndex + gStream + hash32(gNodeSeed)) % 3u;
        float r = burleyRadius(u.x) * d[channel];
        if (r < eps * 3.0) continue;
        float a = TWO_PI * u.y;
        float lift = max(4.0 * eps, 0.35 * r);
        vec3 O = sd.P + r * (T*cos(a) + B*sin(a)) + lift * sd.Ng;
        Hit h;
        if (!nprNodeRay(O,-sd.Ng,0.0,2.0*lift,true,sd.inst,RAY_SSS,h)) continue;
        vec3 P = O - sd.Ng * h.t;
        vec3 dir = distant ? L : safeNormalize(sd.P+delta-P,L);
        float end = distant ? 1e30 : max(length(sd.P+delta-P) - 3.0*eps, eps);
        vec3 tr = nprVisibility(P + sd.Ng * (2.0*eps),dir,end,tinted);
        vec3 pr = burleyDisk(r,d);
        vec3 w = pr / max(pr.x + pr.y + pr.z,1e-20);
        sum += w * (tr - visibility);
        mass += w;
    }
    return cosine * sum / (mass + vec3(0.5));
}
#endif

// Estimate uncoloured diffuse response. The primary-material albedo is applied
// exactly once after the integration. Secondary hits sample real scene lights.
vec3 nprGather(const ShadeData sd,vec3 normal,uint mode,uint samples,uint limit) {
    uint count = clamp(samples,1u,32u);
    uint depth = clamp((mode >> 1u)&3u,1u,3u);
    bool tinted = (mode & 1u) != 0u;
    vec3 N0 = safeNormalize(normal,sd.N);
    vec3 total = vec3(0);
    uint lights = min(F.lightCount,clamp(limit,1u,16u));
    for (uint i=0u;i<count;i++) {
        vec3 D = sampleCosine(nprSequence(i,count,3u),N0);
        if (dot(D,sd.Ng)<=0.0) continue;
        vec3 O=offsetOrigin(sd.P,sd.Ng,D);
        vec3 weight=vec3(1);
        uint bounce=0u;
        float nearT=0.0;
        // A terminal segment can still reach the environment or an emitter.
        for (uint stepNo=0u;stepNo<depth+NPR_LAYERS+1u;stepNo++) {
            Hit h;
            if (!nprNodeRay(O,D,nearT,1e30,false,NONE,RAY_DIFFUSE,h)) {
                if ((F.envHidden & RAY_DIFFUSE)==0u) total+=weight*envRadiance(D);
                break;
            }
            NprHit a=nprRead(h,false);
            total+=weight*a.emission;
            float passProb=clamp(maxc(a.transmission),0.0,1.0);
            if (passProb>0.0) {
                float pick=u01(hash2(hash2(gNodeSeed, F.sampleIndex+gStream), 257u*i+stepNo));
                if (pick<passProb) {
                    weight*=a.transmission/passProb;
                    nearT=h.t+max(1e-6,h.t*2e-6);
                    continue;
                }
                weight/=max(1.0-passProb,1e-6);
            }
            if (bounce>=depth) break;
            weight*=a.diffuse;
            if (maxc(weight)<1e-4) break;
            ShadeData hit=loadSurface(h.inst,h.prim,h.bary,D,h.t,0.0,sd.time);
            vec3 N=hit.N;
            for (uint j=0u;j<lights;j++) {
                vec2 lampUV = nprSequence(i,count,64u+16u*bounce+j);
                LightSample ls=evalLight(j,fract(vec2(lampUV.y,lampUV.x+lampUV.y*0.75487766)),hit.P);
                if (!ls.valid || ls.factors.x<=0.0 || dot(ls.wi,hit.Ng)<=0.0) continue;
                float f=max(0.0,dot(N,ls.wi))*INV_PI*ls.factors.x/max(ls.pdf,1e-20);
                if (!(f>0.0)) continue;
                vec3 tr=vec3(1);
                if ((ls.flags & LIGHT_CAST_SHADOW)!=0u) {
                    tr=nprVisibility(offsetOrigin(hit.P,hit.Ng,ls.wi),ls.wi,ls.dist*0.9999,tinted);
                }
                total+=weight*tr*ls.Le*f;
            }
            bounce++;
            vec2 u=nprSequence(i,count,19u+bounce);
            D=sampleCosine(fract(vec2(u.y,u.x+u.y*0.75487766)),N);
            if (dot(D,hit.Ng)<=0.0) break;
            O=offsetOrigin(hit.P,hit.Ng,D); nearT=0.0;
        }
    }
    return finite3(total) ? max(total/float(count),vec3(0)) : vec3(0);
}
#endif
