// SPDX-License-Identifier: GPL-3.0-or-later
// Included only in t0_shade, where the atlas and the resolved visibility
// buffer are both available. No ray queries, new render targets or VM calls.
#ifndef TB_NPR_RASTER_GLSL
#define TB_NPR_RASTER_GLSL

// setupLights preserves the order of analytic lamps in its compact list.
// Emissive meshes and the environment are appended after those lamps.
// The upper bytes of the VM word are 1 + the analytic ID, independent of the
// artist's ordering of the NPR lights. The list may change every sample.
bool nprRasterLamp(uint id,out T0Light lamp) {
    uint lo = 0u, hi = min(F.t0LightCount,id+1u);
    while (lo < hi) {
        uint mid = (lo+hi) >> 1;
        T0Light t = T0Ref(F.t0Lights + 64ul*mid).l;
        if (t.kind > 1u || t.id > id) hi = mid;
        else if (t.id < id) lo = mid+1u;
        else { lamp = t; return true; }
    }
    return false;
}

float nprRasterPhase() {
    return fract(ign(vec2(gl_GlobalInvocationID.xy)) + 0.61803398875*float(F.sampleIndex));
}

vec3 nprRasterVisibility(T0Light lamp,vec3 P,vec3 Ng,float phase,float softness,bool tinted) {
    vec3 L = lamp.kind == 1u ? lamp.q : safeNormalize(lamp.q-P,Ng);
    float size = (F.t0Flags & 2u) != 0u ? lamp.size*softness : 0.0;
    float tr = shadowLookup(lamp.firstTile,lamp.tileCount,P,Ng,L,phase,size);
    if (tr <= 0.0) return vec3(0);
    vec3 value = vec3(tr*lamp.weight);
    if (F.glassAtlas != 0u) {
        vec3 glass = glassLookup(lamp.firstTile,lamp.tileCount,P,Ng,L,phase,size);
        value *= tinted ? glass : vec3(float(min(glass.x,min(glass.y,glass.z)) >= 0.9999));
    }
    return value;
}

vec3 nprRasterShadow(const ShadeData sd,vec3 P,float softness,uint mode,uint lampSamples) {
    uint id = (lampSamples >> 8) - 1u;
    if (sd.inst >= F.instanceCount || sd.mesh == NONE || id >= F.lightCount ||
        F.shadowCount == 0u || F.t0Lights == 0ul || F.shadowTiles == 0ul) return vec3(1);
    if (!lightReaches(id,getLight(id).flags,getInst(sd.inst).linkSets & 31u)) return vec3(0);
    T0Light lamp;
    if (!nprRasterLamp(id,lamp)) return vec3(0); // resampled out this frame
    if (lamp.tileCount == 0u) return vec3(1);
    P += terminatorLift(sd) - sd.P;
    return nprRasterVisibility(lamp,P,sd.Ng,nprRasterPhase(),softness,(mode & 4u) != 0u);
}

// Correct direct diffuse before the downstream ramp. The center tap already
// contributes via NPR_SHADOW. Return a signed difference to preserve the
// diffuse response on a uniformly lit patch, including partial SSS weight.
vec3 nprRasterSss(const ShadeData sd,vec3 N,vec3 delta,vec3 color,vec3 radius,vec3 visibility,uint mode,uint lampSamples) {
    uint id = (lampSamples >> 8) - 1u;
    if (sd.inst >= F.instanceCount || sd.mesh == NONE || id >= F.lightCount ||
        pc.p[5] == 0ul || pc.p[0] == 0ul || (mode & 8u) == 0u || F.shadowCount == 0u ||
        F.t0Lights == 0ul || F.shadowTiles == 0ul) return vec3(0);
    Instance inst = getInst(sd.inst);
    if (!lightReaches(id,getLight(id).flags,inst.linkSets & 31u)) return vec3(0);
    T0Light lamp;
    if (!nprRasterLamp(id,lamp) || lamp.tileCount == 0u) return vec3(0);
    Mesh mesh = getMesh(sd.mesh);
    if ((mesh.flags & MESH_FIBRES) != 0u || !(dot(delta,delta)>1e-18)) return vec3(0);
    vec3 d = sssProfile(mode & 3u,radius,color);
    if (!(maxc(d) > 1e-10)) return vec3(0);
    vec3 sampledL = lamp.kind == 1u ? lamp.q : safeNormalize(lamp.q-sd.P,sd.Ng);
    float cosine = dot(safeNormalize(N,sd.N),normalize(delta));
    bool tinted = (mode & 16u) != 0u;
    float phase = nprRasterPhase();
    if (cosine < 0.0 && dot(sd.Ng,sampledL) < 0.0) {
        // Use the same displaced lamp as the depth map, not its center.
        // A shadow bias here would wipe out the thickness of thin sheets.
        vec3 tr = sssBacklight(lamp,sd.P,d,sssExitLimit(sd,sampledL));
        if (F.glassAtlas != 0u && maxc(tr)>0.0) {
            vec3 glass = glassLookup(lamp.firstTile,lamp.tileCount,sd.P,sd.Ng,sampledL,phase,0.0);
            tr *= tinted ? glass : vec3(float(min(glass.x,min(glass.y,glass.z)) >= 0.9999));
        }
        return -cosine * lamp.weight * tr;
    }
    if (cosine <= 0.0 || dot(sd.Ng,sampledL) <= 0.0) return vec3(0);
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    float pixel = max(abs(F.pixelSpread * (F.cam.type == CAM_ORTHO ? 1.0 : viewDepth(px,sd.rayLength))),1e-10);
    if (3.0*maxc(d) <= 0.35*pixel) return vec3(0);
    vec3 T,B; basis(sd.Ng,T,B);
    vec3 sum = vec3(0), mass = vec3(0);
    uint count = clamp(lampSamples & 255u,1u,8u);
    uint seed = hash2(uint(px.y)*F.width+uint(px.x),F.seed);
    float shift = fract(u01(seed)+0.754877666*float(F.sampleIndex));
    for (uint k=0u; k<count; ++k) {
        // One stratified disk sample shared by all three channels via
        // mixture weights. Invert the Burley CDF as in t0_sss.comp.
        uint ch = (k+seed+F.sampleIndex)%3u;
        float u = (float(k)+shift)*(BURLEY_CDF/float(count));
        float r = -3.0*log(max(2.0*sinh(asinh(2.0*(1.0-u))/3.0),0.001))*d[ch];
        if (r <= 1e-10) continue;
        vec3 pr = burleyDisk(r,d);
        vec3 w = pr/max(pr.x+pr.y+pr.z,1e-20);
        float a = 2.39996323*float(k)+TWO_PI*phase;
        vec3 q = worldToPixel(sd.P+r*(T*cos(a)+B*sin(a)));
        if (!(q.z>0.0) || any(lessThan(q.xy,vec2(0))) || any(greaterThanEqual(q.xy,vec2(F.width,F.height)))) continue;
        ivec2 other = ivec2(q.xy);
        if (other == px) { mass += w; continue; }
        HitRec h = hitAt(pc.p[0],other);
        if (h.inst != sd.inst || h.prim >= mesh.triCount || instMaterial(inst,mesh,h.prim) != sd.material) continue;
        uvec3 ix = triIdx(mesh,h.prim);
        vec3 p0 = meshPos(mesh,ix.x,sd.time);
        vec3 e1 = meshPos(mesh,ix.y,sd.time)-p0, e2 = meshPos(mesh,ix.z,sd.time)-p0;
        vec3 P = xfPoint(inst.toWorld,p0+h.bary.x*e1+h.bary.y*e2);
        vec3 dp = P-sd.P;
        float dist = max(length(dp),0.25*pixel);
        float plane = abs(dot(dp,sd.Ng))/max(dist,pixel);
        if (plane >= 0.85 || dist > r*1.75+pixel) continue;
        vec3 Ng = safeNormalize(xfNormal(inst.toObject,cross(e1,e2)),sd.Ng);
        if (sd.backface) Ng = -Ng;
        float accept = (1.0-smoothstep(0.38,0.85,plane))*smoothstep(0.05,0.65,dot(sd.Ng,Ng));
        if (accept <= 0.0) continue;
        w *= accept;
        // The accumulated shadow maps already sample the area of the
        // emitter. Keep neighbouring taps at normal depth-filter cost.
        vec3 tr = nprRasterVisibility(lamp,P,Ng,phase,0.0,tinted);
        sum += w*(tr-visibility);
        mass += w;
    }
    return cosine * (sum/(mass+vec3(0.5))) * smoothstep(vec3(0.35),vec3(1.5),3.0*d/pixel);
}
#endif
