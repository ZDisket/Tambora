// Material bytecode interpreter. Encoding: docs/VM.md, opcode table: shaders/shared/vm_ops.h, compiler: addon/tambora/vm.py.
//
// Entry points (call ONE of them, once, per shader: each call inlines the whole interpreter):
//   vmSurface(pc, sd, b)      materials, worlds and lights; closures go to b, emitted light to b.emission
//   vmAlpha(pc, sd)           transparency (1 - opacity) of the alpha program
//   vmVolume(pc, sd)          absorption, scattering, emission and phase function at sd.P
//   vmDisplace(pc, sd)        world space displacement vector
//   vmBackground / vmLight    emitted radiance of a world / light program (surface program without closures)
// Compile-time switches, define before including:
//   VM_NO_CLOSURES       no BSDF code; vmSurface is unavailable, the other entry points need nothing else (alpha, volume, displacement shaders)
//   VM_EMISSION_ONLY     vmSurface collects emission and transparency, closures are skipped (world bake, emissive triangle tables)
//   VM_NO_RAYS           ambient occlusion, bevel and raycast return their unoccluded defaults; otherwise the includer must define vmTraceHook
//   VM_NO_NOISE_NODES, VM_NO_GABOR   leave the family out of the SPIR-V altogether
//   VM_VOLUME_ATTR(hash, missing, sd)   replaces the default volume attribute lookup (sd.volumeDensity = density, flame, temperature)
//   VM_AOV(hash, color, value)          receives AOV Output nodes
// Specialization constants: VM_REGS (registers, Program.registers rounded up), VM_FAMILIES (VF_* bits used by the scene), VM_OPS0..3 (one bit per opcode that the programs
// of the scene can reach, Scene::reach): the driver strips the rest. Fewer opcodes compile faster, much more than in proportion.
#ifndef TB_VM_GLSL
#define TB_VM_GLSL
#include "lib/shade_data.glsl"
#include "shared/vm_ops.h"
const uint BFL_COARSE = 16u; // Bsdf.flags, set before the material runs, behind a rough bounce: the program may skip normal detail that averages out there (OP_COARSE)
#ifndef VM_SPEC_REGS
#define VM_SPEC_REGS 20
#define VM_SPEC_FAMILIES 21
#define VM_SPEC_OPS0 22 // the test kernel
#define VM_SPEC_OPS1 23
#define VM_SPEC_OPS2 24
#define VM_SPEC_OPS3 25
#elif !defined(VM_SPEC_OPS0)
#define VM_SPEC_OPS0 5 // Scene::specOf; 4: SC_TRACE_ALPHA of lib/vm_entry.glsl
#define VM_SPEC_OPS1 6
#define VM_SPEC_OPS2 7
#define VM_SPEC_OPS3 8
#endif
layout(constant_id = VM_SPEC_REGS) const uint VM_REGS = 256u;
layout(constant_id = VM_SPEC_FAMILIES) const uint VM_FAMILIES = 0xffffffffu;
layout(constant_id = VM_SPEC_OPS0) const uint VM_OPS0 = 0xffffffffu;
layout(constant_id = VM_SPEC_OPS1) const uint VM_OPS1 = 0xffffffffu;
layout(constant_id = VM_SPEC_OPS2) const uint VM_OPS2 = 0xffffffffu;
layout(constant_id = VM_SPEC_OPS3) const uint VM_OPS3 = 0xffffffffu;
const uint VF_NOISE = 1u, VF_VORONOI = 2u, VF_PATTERN = 4u, VF_GABOR = 8u, VF_IMAGE = 16u, VF_HAIR = 32u, VF_VOLUME = 64u, VF_CLOSURES = 128u, VF_SKY = 256u, VF_COLOR = 512u, VF_RARE = 1024u, VF_RAYS = 2048u, VF_PRINCIPLED = 4096u, VF_BUMP = 8192u;
#define VF(x) ((VM_FAMILIES & (x)) != 0u)
#define VO(op) (((((op) < 32u ? VM_OPS0 : (op) < 64u ? VM_OPS1 : (op) < 96u ? VM_OPS2 : VM_OPS3) >> ((op) & 31u)) & 1u) != 0u)
#include "lib/nodes/math.glsl"
#include "lib/nodes/noise.glsl"
#include "lib/nodes/voronoi.glsl"
#include "lib/nodes/procedural.glsl"
#include "lib/nodes/radial_tiling.glsl"
#include "lib/nodes/image.glsl"
#include "lib/nodes/inputs.glsl"

#ifdef TB_NPR_RAYS
vec3 nprShadow(const ShadeData sd,vec3 P,vec3 delta,vec3 X,vec3 Y,float radius,float softness,uint mode,uint samples);
vec3 nprSubsurface(const ShadeData sd,vec3 N,vec3 delta,vec3 color,vec3 radius,vec3 visibility,uint mode,uint samples);
vec3 nprGather(const ShadeData sd,vec3 normal,uint mode,uint samples,uint limit);
#elif defined(TB_NPR_RASTER)
vec3 nprRasterShadow(const ShadeData sd,vec3 P,float softness,uint mode,uint lampSamples);
vec3 nprRasterSss(const ShadeData sd,vec3 N,vec3 delta,vec3 color,vec3 radius,vec3 visibility,uint mode,uint lampSamples);
#endif
struct VmHit { bool hit, self; float t; vec3 P, N; float ao; };
const uint VM_RAY_AO = 0u, VM_RAY_BEVEL = 1u, VM_RAY_CAST = 2u;
// kind VM_RAY_AO: ao = fraction of unoccluded directions within `dist` around N; flags bit0 inside, bit1 only local ; VM_RAY_BEVEL: N = averaged normal within
// radius `dist` ; VM_RAY_CAST: nearest hit from P along dir ; flags bit1 only local. samples: the node's sample count.
#ifdef VM_NO_RAYS
VmHit vmTraceHook(uint kind, vec3 P, vec3 N, vec3 dir, float dist, uint samples, uint flags, const ShadeData sd) { return VmHit(false, false, dist, vec3(0), kind == VM_RAY_BEVEL ? N : vec3(0), 1.0); }
#else
VmHit vmTraceHook(uint kind, vec3 P, vec3 N, vec3 dir, float dist, uint samples, uint flags, const ShadeData sd);
#endif
struct VolumeCoeffs { vec3 sigmaA, sigmaS, emission; uint phase; float p0, p1; }; // phase: 0 Henyey-Greenstein(p0 = g) 1 Fournier-Forand(ior, backscatter) 2 Draine(g, alpha) 3 Rayleigh 4 Mie(diameter um). Mixed HG lobes are averaged by weight; otherwise the strongest phase wins.
#ifndef VM_VOLUME_ATTR_CL // lookups of the Principled Volume itself ; temp: temperature, which only drives emission
#define VM_VOLUME_ATTR_CL(hash, missing, sd, temp) VM_VOLUME_ATTR(hash, missing, sd)
#endif
#ifndef VM_VOLUME_ATTR
#define VM_VOLUME_ATTR(hash, missing, sd) vmVolumeAttr(hash, missing, sd)
vec4 vmVolumeAttr(uint h, vec4 missing, const ShadeData s) {
    uint i = h == 0x72b9059bu ? 0u : h == 0x86584d00u ? 1u : h == 0xe9f2a935u ? 2u : 3u; // FNV-1a of density, flame, temperature
    return i < 3u ? vec4(vec3(s.volumeDensity[i]), 1) : missing;
}
#endif
#ifndef VM_AOV
#define VM_AOV(hash, color, value)
#endif

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VmCode { uint w[]; };
VmCode vmC;
#ifdef VM_SHARED_LANES
// Each invocation owns one column. Material-sorted lanes reading the same operand
// hit distinct banks, without cross-lane communication or barriers. Large programs
// fall back to private storage to stay within Vulkan's 16 KiB shared memory floor.
const bool vmShared = VM_REGS <= 64u;
shared float vmScratch[vmShared ? VM_REGS * VM_SHARED_LANES : 1u];
float vmLocal[vmShared ? 1u : VM_REGS];
float vmRead(uint r) { if (vmShared) return vmScratch[r * VM_SHARED_LANES + gl_LocalInvocationIndex]; return vmLocal[r]; }
void W1(uint d, float v) { if (vmShared) vmScratch[d * VM_SHARED_LANES + gl_LocalInvocationIndex] = v; else vmLocal[d] = v; }
#else
float vmLocal[VM_REGS];
float vmRead(uint r) { return vmLocal[r]; }
void W1(uint d, float v) { vmLocal[d] = v; }
#endif
#ifdef VM_COMPILED
// Compiled materials (src/render/matgen.cpp): the includer pastes vmRun's code for each instruction with the words of the program written in,
// and these in place of vmRead and W1 to W4. Every register number is then a constant, and with a fixed size the optimiser turns the registers
// into variables. The compiler writes the count here. Programs left to the interpreter keep vmLocal. The compiler's constants read pc.u[7]: the includer keeps it 0
const uint VM_COMPILED_REGS = 256u;
float vmFixed[VM_COMPILED_REGS];
float fRead(uint r) { return vmFixed[r]; }
void F1(uint d, float v) { vmFixed[d] = v; }
void F3(uint d, vec3 v) { F1(d, v.x); F1(d + 1u, v.y); F1(d + 2u, v.z); }
void F4(uint d, vec4 v) { F3(d, v.xyz); F1(d + 3u, v.w); }
#endif
uint vO, vK; // operand words and constant block of the current instruction
vec3 vmEmis, vmTransp, vmOut, vmP, vmPobj, vmDx, vmDy; bool vmMoved = false; float vmHold; VolumeCoeffs vmVol; float vmScatterSum; uint vmBad; // vmBad: first unknown opcode + 1, checked by the tests
uint opr(uint i) { return (vmC.w[vO + (i >> 2)] >> ((i & 3u) * 8u)) & 255u; }
float A1(uint i, uint k) { uint r = opr(i); return r == 255u ? uintBitsToFloat(vmC.w[vK + k]) : vmRead(r); }
vec3 A3(uint i, uint k) { uint r = opr(i); k += vK; return r == 255u ? uintBitsToFloat(uvec3(vmC.w[k], vmC.w[k + 1u], vmC.w[k + 2u])) : vec3(vmRead(r), vmRead(r + 1u), vmRead(r + 2u)); }
uint IM(uint k) { return vmC.w[vK + k]; }
float IF(uint k) { return uintBitsToFloat(vmC.w[vK + k]); }
uint64_t vmTable(uint k) { uint at = vK + k; return uint64_t(vmC) + 4ul * uint64_t(at + vmC.w[at]); } // table offsets count from the word that holds them
void W3(uint d, vec3 v) { W1(d, v.x); W1(d + 1u, v.y); W1(d + 2u, v.z); }
void W4(uint d, vec4 v) { W3(d, v.xyz); W1(d + 3u, v.w); }
vec3 tab3(uint64_t t, uint i) { return V3(t + 12ul * i).v; }

void vmAddPhase(uint phase, vec3 s, float p0, float p1) {
    float w = s.x + s.y + s.z, t = vmScatterSum + w; if (!(w > 0.0)) return;
    if (phase == 0u && (vmVol.phase == 0u || vmScatterSum == 0.0)) { vmVol.p0 = mix(vmVol.p0, p0, w / t); vmVol.phase = 0u; }
    else if (w > vmScatterSum) { vmVol.phase = phase; vmVol.p0 = p0; vmVol.p1 = p1; }
    vmVol.sigmaS += s; vmScatterSum = t;
}
// operand count n, constant floats c (docs/VM.md P-form)
#define OPS(n) vO = ip + 1u; vK = vO + ((n) + 3u) / 4u
#define COPS(n) vO = ip + 2u; vK = vO + ((n) + 3u) / 4u

#if !defined(VM_NO_CLOSURES)
#include "lib/bsdf.glsl"
vec3 vmFibreTangent(const ShadeData s, vec3 t) {
    if (dot(t, t) > 0.0) return normalize(t); if (isCurve(s)) return geomTangent(s);
    vec3 a, b; basis(s.N, a, b); return safeNormalize(geomTangent(s), a);
}
void vmRun(uint ip, inout ShadeData sd, BSDF_REF Bsdf b) {
#else
void vmRun(uint ip, inout ShadeData sd) {
#endif
    vmC = VmCode(F.code); vmEmis = vmTransp = vmOut = vec3(0); vmHold = vmScatterSum = 0.0; vmBad = 0u; vmVol = VolumeCoeffs(vec3(0), vec3(0), vec3(0), 0u, 0.0, 0.0);
    // no program (NONE) or a number from nowhere: not one instruction, as after 8192 of them, instead of running through memory
    for (uint guard = inTable(ip, F.codeLast, TBL_CODE) == ip ? 0u : 8192u; guard < 8192u; guard++) {
        uint w0 = vmC.w[ip], op = w0 & 255u, d = (w0 >> 8) & 255u, mode = (w0 >> 16) & 255u, next = ip + (w0 >> 24);
        if (op >= OP_CL_DIFFUSE && op <= OP_CL_METALLIC) { // ---- closures: gather parameters, then one shared call ----
            float w = mode == 255u ? 1.0 : vmRead(mode); mode = vmC.w[ip + 1u] >> 24;
            #define CLN(n, c, m) COPS(n)
            const uint sz[21] = uint[21](TB_CL_WORDS); next = ip + sz[op - OP_CL_DIFFUSE];
#if !defined(VM_NO_CLOSURES) && !defined(VM_EMISSION_ONLY)
#ifdef TB_BSDF_CLOSURES_GLSL
            // Read the short forms directly, without filling the layered Principled
            // parameter block. The VM recorder keeps the original closure arguments.
            if (VF(VF_CLOSURES) && (op == OP_CL_DIFFUSE || (op == OP_CL_GLOSSY && (mode & 1u) == 0u))) {
                bool glossy = op == OP_CL_GLOSSY;
                if (!(w > 0.0) || (glossy && (b.flags & BFL_NO_REFLECT_CAUSTICS) != 0u)) { ip = next; continue; }
                vO = ip + 2u; vK = vO + (glossy ? 2u : 1u);
                float rough = A1(1u, 3u);
                if (glossy ? ((BSDF_FEATURES & BF_ANISOTROPY) == 0u || A1(2u, 4u) == 0.0)
                           : ((BSDF_FEATURES & BF_ROUGH_DIFFUSE) == 0u || rough == 0.0)) {
                    vec3 N = A3(glossy ? 4u : 2u, glossy ? 6u : 4u);
                    bsdfAddSimple(b, glossy, w * max(A3(0u, 0u), vec3(0)), rough, dot(N, N) == 0.0 ? sd.N : N, sd.I);
                    ip = next; continue;
                }
            }
#endif
            uint cl = NONE; Principled p; vec4 x = vec4(0); if (VF(VF_CLOSURES | VF_PRINCIPLED)) p = principledDefault();
            #define VM_FULL 1
#else
            #define VM_FULL 0
#endif
            [[branch]] switch (op) {
            case OP_CL_EMISSION: case OP_CL_BACKGROUND: if (VO(OP_CL_EMISSION) || VO(OP_CL_BACKGROUND)) { CLN(2u, 4u, 0u); vmEmis += w * A3(0u, 0u) * A1(1u, 3u); } break;
            case OP_CL_TRANSPARENT: if (VO(OP_CL_TRANSPARENT)) { CLN(1u, 3u, 0u); vmTransp += w * A3(0u, 0u); } break;
            case OP_CL_HOLDOUT: if (VO(OP_CL_HOLDOUT)) { CLN(0u, 0u, 0u); vmHold += w; } break;
            case OP_CL_PRINCIPLED: if (VF(VF_PRINCIPLED) && VO(OP_CL_PRINCIPLED)) { vO = ip + 2u; vK = vO + 10u; if (w <= 0.0) break;
#if VM_FULL
                cl = CL_PRINCIPLED; p.baseColor = A3(0u, 0u); p.metallic = A1(1u, 3u); p.roughness = A1(2u, 4u); p.ior = A1(3u, 5u); p.alpha = A1(4u, 6u); p.diffuseRoughness = A1(5u, 7u); p.sssWeight = A1(6u, 8u); p.sssRadius = A3(7u, 9u); p.sssScale = A1(8u, 12u); p.sssIor = A1(9u, 13u); p.sssAniso = A1(10u, 14u);
                p.specLevel = A1(11u, 15u); p.specTint = A3(12u, 16u); p.anisotropic = A1(13u, 19u); p.anisoRotation = A1(14u, 20u); p.transmission = A1(15u, 21u); p.dispScale = A1(16u, 22u); p.dispAbbe = A1(17u, 23u); p.coatWeight = A1(18u, 24u); p.coatRoughness = A1(19u, 25u); p.coatIor = A1(20u, 26u); p.coatTint = A3(21u, 27u);
                p.sheenWeight = A1(22u, 30u); p.sheenRoughness = A1(23u, 31u); p.sheenTint = A3(24u, 32u); p.emissionColor = A3(25u, 35u); p.emissionStrength = A1(26u, 38u); p.filmNm = A1(27u, 39u); p.filmIor = A1(28u, 40u); p.N = A3(29u, 41u); p.coatN = A3(30u, 44u); p.T = A3(31u, 47u); p.mode = mode;
#else
                float al = saturate(A1(4u, 6u)); vmTransp += vec3(w * (1.0 - al)); vmEmis += w * al * A3(25u, 35u) * A1(26u, 38u); // coat and sheen attenuation ignored
#endif
                } break;
#if VM_FULL
            case OP_CL_DIFFUSE: if (VF(VF_CLOSURES) && VO(OP_CL_DIFFUSE)) { CLN(3u, 7u, 0u); cl = CL_DIFFUSE; p.baseColor = A3(0u, 0u); p.roughness = A1(1u, 3u); p.N = A3(2u, 4u); } break;
            case OP_CL_TRANSLUCENT: if (VF(VF_CLOSURES) && VO(OP_CL_TRANSLUCENT)) { CLN(2u, 6u, 0u); cl = CL_TRANSLUCENT; p.baseColor = A3(0u, 0u); p.N = A3(1u, 3u); } break;
            case OP_CL_GLOSSY: if (VF(VF_CLOSURES) && VO(OP_CL_GLOSSY)) { CLN(6u, 12u, 0u); cl = CL_GLOSSY; p.mode = mode == 3u ? 16u : mode & 1u; p.baseColor = A3(0u, 0u); p.roughness = A1(1u, 3u); p.anisotropic = A1(2u, 4u); p.anisoRotation = A1(3u, 5u); p.N = A3(4u, 6u); p.T = A3(5u, 9u); } break;
            case OP_CL_METALLIC: if (VF(VF_CLOSURES) && VO(OP_CL_METALLIC)) { CLN(9u, 17u, 0u); cl = (mode & 4u) != 0u ? CL_CONDUCTOR : CL_F82; p.mode = mode & 1u; p.baseColor = A3(0u, 0u); p.specTint = A3(1u, 3u); p.roughness = A1(2u, 6u); p.anisotropic = A1(3u, 7u); p.anisoRotation = A1(4u, 8u); p.N = A3(5u, 9u); p.T = A3(6u, 12u); p.filmNm = A1(7u, 15u); p.filmIor = A1(8u, 16u); } break;
            case OP_CL_GLASS: if (VF(VF_CLOSURES) && VO(OP_CL_GLASS)) { CLN(9u, 15u, 0u); cl = CL_GLASS; p.mode = mode & 1u; p.baseColor = A3(0u, 0u); p.roughness = A1(1u, 3u); p.anisotropic = A1(2u, 4u); p.anisoRotation = A1(3u, 5u); p.N = A3(4u, 6u); p.T = A3(5u, 9u); p.ior = A1(6u, 12u); p.filmNm = A1(7u, 13u); p.filmIor = A1(8u, 14u); } break;
            case OP_CL_REFRACT: if (VF(VF_CLOSURES) && VO(OP_CL_REFRACT)) { CLN(4u, 8u, 0u); cl = CL_REFRACT; p.mode = 0u; p.baseColor = A3(0u, 0u); p.roughness = A1(1u, 3u); p.ior = A1(2u, 4u); p.N = A3(3u, 5u); } break;
            case OP_CL_SHEEN: if (VF(VF_CLOSURES) && VO(OP_CL_SHEEN)) { CLN(3u, 7u, 0u); cl = mode == 0u ? CL_SHEEN : CL_VELVET; p.baseColor = A3(0u, 0u); p.roughness = A1(1u, 3u); p.N = A3(2u, 4u); } break;
            case OP_CL_TOON: if (VF(VF_CLOSURES) && VO(OP_CL_TOON)) { CLN(4u, 8u, 0u); cl = mode == 0u ? CL_TOON_D : CL_TOON_G; p.baseColor = A3(0u, 0u); x.xy = vec2(A1(1u, 3u), A1(2u, 4u)); p.N = A3(3u, 5u); } break;
            case OP_CL_HAIR: if (VF(VF_HAIR) && VO(OP_CL_HAIR)) { CLN(5u, 9u, 0u); cl = mode == 0u ? CL_HAIR_R : CL_HAIR_T; p.baseColor = A3(0u, 0u); x = vec4(A1(3u, 5u), isCurve(sd) ? A1(1u, 3u) : 0.0, 0, 0); p.roughness = A1(2u, 4u); p.T = vmFibreTangent(sd, A3(4u, 6u)); } break;
            case OP_CL_HAIR_PRINCIPLED: if (VF(VF_HAIR) && VO(OP_CL_HAIR_PRINCIPLED)) { CLN(13u, 19u, 0u); cl = CL_CHIANG;
                float rnd = 2.0 * (A1(12u, 18u) - 0.5), fr = 1.0 + rnd * A1(11u, 17u), ro = A1(5u, 11u) * fr, rr = A1(6u, 12u) * fr; if ((mode >> 2) != 0u) rr = ro; vec3 sig = A3(4u, 8u);
                if ((mode & 3u) == 2u) sig = hairSigmaFromColor(A3(0u, 0u), rr);
                else if ((mode & 3u) == 1u) { float me = A1(1u, 3u) * (1.0 + rnd * saturate(A1(10u, 16u))), red = A1(2u, 4u); me = -log(max(1.0 - me, 1e-4)); sig = hairSigmaFromMelanin(me * (1.0 - red), me * red) + hairSigmaFromColor(A3(3u, 5u), rr); }
                p.baseColor = sig; p.roughness = ro; p.ior = A1(8u, 14u); p.T = vmFibreTangent(sd, vec3(0)); vec3 q = cross(p.T, sd.I); float ql = length(q);
                x = vec4(rr, A1(9u, 15u), ql > 0.0 ? dot(cross(sd.Ng, p.T), cross(p.T, q / ql)) : 0.0, A1(7u, 13u)); } break;
            case OP_CL_SSS: if (VF(VF_CLOSURES) && VO(OP_CL_SSS)) { CLN(7u, 13u, 0u); if (w > 0.0) { vec3 N = A3(6u, 10u); bsdfAddSss(b, vec3(w), max(A3(0u, 0u), vec3(0)), dot(N, N) > 0.0 ? normalize(N) : sd.N, max(A3(2u, 4u) * A1(1u, 3u), vec3(0)), A1(3u, 7u), A1(5u, 9u), saturate(A1(4u, 8u)), mode, sd.I); } } break;
#endif
            case OP_CL_VOL_ABSORB: if (VF(VF_VOLUME) && VO(OP_CL_VOL_ABSORB)) { CLN(2u, 4u, 0u); vmVol.sigmaA += w * max(A1(1u, 3u), 0.0) * (1.0 - A3(0u, 0u)); } break;
            case OP_CL_VOL_SCATTER: if (VF(VF_VOLUME) && VO(OP_CL_VOL_SCATTER)) { CLN(4u, 6u, 0u); vmAddPhase(mode, w * max(A1(1u, 3u), 0.0) * A3(0u, 0u), A1(2u, 4u), A1(3u, 5u)); } break;
            case OP_CL_VOL_COEFF: if (VF(VF_VOLUME) && VO(OP_CL_VOL_COEFF)) { CLN(5u, 11u, 0u); vmVol.sigmaA += w * A3(0u, 0u); vmAddPhase(mode, w * A3(1u, 3u), A1(3u, 9u), A1(4u, 10u)); vmEmis += w * A3(2u, 6u); } break;
            case OP_CL_VOL_PRINCIPLED: if (VF(VF_VOLUME) && VO(OP_CL_VOL_PRINCIPLED)) { CLN(9u, 17u, 3u);
                vec3 c = A3(0u, 0u); float den = max(A1(1u, 3u), 0.0); uint hd = IM(17u), hc = IM(18u), ht = IM(19u);
                if (hd != 0u) den = max(den * VM_VOLUME_ATTR_CL(hd, vec4(1), sd, false).x, 0.0); if (hc != 0u) c *= VM_VOLUME_ATTR_CL(hc, vec4(1), sd, false).rgb;
                vmAddPhase(0u, w * den * c, A1(2u, 4u), 0.0); vmVol.sigmaA += w * den * max(1.0 - c, vec3(0)) * max(1.0 - sqrt(max(A3(3u, 5u), vec3(0))), vec3(0));
                float e = A1(4u, 8u), bb = A1(6u, 12u); if (e > 0.0) vmEmis += w * e * A3(5u, 9u);
                if (bb > 0.0) { float T = A1(8u, 16u); if (ht != 0u) T *= max(VM_VOLUME_ATTR_CL(ht, vec4(1), sd, true).x, 0.0); T = max(T, 0.0); float I = 5.670373e-14 / PI * mix(1.0, T * T * T * T, bb); if (I > 0.0) vmEmis += w * I * A3(7u, 13u) * blackbodyRGB(T); } } break;
            default: break; // closures this shader does not need
            }
#if VM_FULL
            if (dot(p.N, p.N) == 0.0) p.N = sd.N; // not connected: the normal SETNORMAL left; b.Ns is the same one, or the smooth one, for the shadow terminator
            if (cl != NONE && w > 0.0) bsdfAddClosure(b, cl, vec3(w), p, x, sd.I);
#endif
            ip = next; continue;
        }
        [[branch]] switch (op) {
        case OP_END: return;
        case OP_JZERO: if (vmRead(mode) <= 0.0) next += vmC.w[ip + 1u]; break;
#if !defined(VM_NO_CLOSURES)
        case OP_COARSE: if ((b.flags & BFL_COARSE) != 0u) next += vmC.w[ip + 1u]; break;
#endif
        case OP_CONST1: OPS(1u); W1(d, A1(0u, 0u)); break;
        case OP_CONST3: OPS(1u); W3(d, A3(0u, 0u)); break;
        case OP_MATH: if (VO(OP_MATH)) { OPS(3u); W1(d, nmath(mode, A1(0u, 0u), A1(1u, 1u), A1(2u, 2u))); } break;
        case OP_IMATH: if (VF(VF_RARE) && VO(OP_IMATH)) { OPS(3u); W1(d, nimath(mode, int(A1(0u, 0u)), int(A1(1u, 1u)), int(A1(2u, 2u)))); } break;
        case OP_VMATH: if (VO(OP_VMATH)) { OPS(4u); W3(d, nvmath(mode, A3(0u, 0u), A3(1u, 3u), A3(2u, 6u), A1(3u, 9u))); } break;
        case OP_MIXRGB: if (VO(OP_MIXRGB)) { OPS(3u); float t = A1(2u, 6u); if ((mode & 32u) != 0u) t = saturate(t); vec3 c = nmix(mode & 31u, t, A3(0u, 0u), A3(1u, 3u)); W3(d, (mode & 64u) != 0u ? saturate3(c) : c); } break;
        case OP_MIX1: if (VO(OP_MIX1)) { OPS(3u); float t = A1(2u, 2u); if (mode != 0u) t = saturate(t); W1(d, (1.0 - t) * A1(0u, 0u) + t * A1(1u, 1u)); } break;
        case OP_MIX3: if (VO(OP_MIX3)) { OPS(3u); vec3 t = A3(2u, 6u); if (mode != 0u) t = saturate3(t); W3(d, (1.0 - t) * A3(0u, 0u) + t * A3(1u, 3u)); } break;
        case OP_CLAMP: if (VO(OP_CLAMP)) { OPS(3u); float a = A1(1u, 1u), c = A1(2u, 2u); if (mode == 1u && a > c) { float t = a; a = c; c = t; } W1(d, min(max(A1(0u, 0u), a), c)); } break;
        case OP_MAPRANGE: if (VO(OP_MAPRANGE)) { OPS(6u); W1(d, nmapRange1(mode, A1(0u, 0u), A1(1u, 1u), A1(2u, 2u), A1(3u, 3u), A1(4u, 4u), A1(5u, 5u))); } break;
        case OP_MAPRANGE3: if (VO(OP_MAPRANGE3)) { OPS(6u); vec3 v = A3(0u, 0u), a = A3(1u, 3u), c = A3(2u, 6u), e = A3(3u, 9u), g = A3(4u, 12u), s = A3(5u, 15u); vec3 r;
            for (int k = 0; k < 3; k++) r[k] = nmapRange3(mode & 3u, v[k], a[k], c[k], e[k], g[k], s[k]); if ((mode & 4u) != 0u) r = clamp(r, min(e, g), max(e, g)); W3(d, r); } break;
        case OP_RGB2BW: if (VO(OP_RGB2BW)) { OPS(1u); vec3 c = A3(0u, 0u); W1(d, mode == 0u ? lum(c) : (c.x + c.y + c.z) * (1.0 / 3.0)); } break;
        case OP_HSV: if (VF(VF_COLOR) && VO(OP_HSV)) { OPS(5u); W3(d, nhsv(A3(0u, 0u), A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u))); } break;
        case OP_GAMMA: if (VO(OP_GAMMA)) { OPS(2u); W3(d, ngamma(A3(0u, 0u), A1(1u, 3u))); } break;
        case OP_BRIGHTCON: if (VO(OP_BRIGHTCON)) { OPS(3u); float ct = A1(2u, 4u); W3(d, max((1.0 + ct) * A3(0u, 0u) + (A1(1u, 3u) - ct * 0.5), vec3(0))); } break;
        case OP_INVERT: if (VO(OP_INVERT)) { OPS(2u); vec3 c = A3(0u, 0u); W3(d, mix(c, 1.0 - c, A1(1u, 3u))); } break;
        case OP_SEPCOL: if (VF(VF_COLOR) && VO(OP_SEPCOL)) { OPS(1u); vec3 c = A3(0u, 0u); W3(d, mode == 1u ? rgb2hsv(c) : rgb2hsl(c)); } break;
        case OP_COMBCOL: if (VF(VF_COLOR) && VO(OP_COMBCOL)) { OPS(1u); vec3 c = A3(0u, 0u); W3(d, mode == 1u ? hsv2rgb(c) : hsl2rgb(c)); } break;
        case OP_COMB3: if (VO(OP_COMB3)) { OPS(3u); W3(d, vec3(A1(0u, 0u), A1(1u, 1u), A1(2u, 2u))); } break;
        case OP_RAMP: if (VO(OP_RAMP)) { OPS(1u); uint64_t t = vmTable(1u); uint n = IM(2u); float f = saturate(A1(0u, 0u)) * float(n - 1u); uint i = min(uint(f), n - 1u); float q = f - float(i); vec4 c = V4(t + 16ul * i).v; if (mode == 0u && q > 0.0) c = mix(c, V4(t + 16ul * min(i + 1u, n - 1u)).v, q); W4(d, c); } break;
        case OP_CURVES: if (VO(OP_CURVES)) { OPS(2u); uint64_t t = vmTable(4u); uint n = IM(5u); float lo = IF(6u), hi = IF(7u); vec3 c = A3(0u, 0u), rel = (c - lo) / (hi - lo), r;
            for (int k = 0; k < 3; k++) { float f = rel[k], o = 0.0; if ((mode & 1u) != 0u && (f < 0.0 || f > 1.0)) { vec3 a = f < 0.0 ? tab3(t, 0u) : tab3(t, n - 1u), s = f < 0.0 ? a - tab3(t, 1u) : a - tab3(t, n - 2u); o = s[k] * (f < 0.0 ? -f : f - 1.0) * float(n - 1u); f = f < 0.0 ? 0.0 : 1.0; }
                f = saturate(f) * float(n - 1u); uint i = min(uint(f), n - 1u); r[k] = mix(tab3(t, i)[k], tab3(t, min(i + 1u, n - 1u))[k], f - float(i)) + o; if ((mode & 2u) != 0u) { r = r.xxx; break; } }
            W3(d, mix(c, r, A1(1u, 3u))); } break;
        case OP_MAPPING: if (VO(OP_MAPPING)) { OPS(4u); W3(d, nmapping(mode, A3(0u, 0u), A3(1u, 3u), A3(2u, 6u), A3(3u, 9u))); } break;
        case OP_VROTATE: if (VF(VF_COLOR) && VO(OP_VROTATE)) { OPS(5u); W3(d, nvrotate(mode & 7u, (mode & 8u) != 0u, A3(0u, 0u), A3(1u, 3u), A3(2u, 6u), A1(3u, 9u), A3(4u, 10u))); } break;
        case OP_VTRANSFORM: if (VO(OP_VTRANSFORM)) { OPS(1u); W3(d, vtransform(sd, mode & 3u, (mode >> 2) & 3u, (mode >> 4) & 3u, A3(0u, 0u))); } break;
        case OP_BLACKBODY: if (VF(VF_COLOR) && VO(OP_BLACKBODY)) { OPS(1u); W3(d, blackbodyRGB(A1(0u, 0u))); } break;
        case OP_WAVELENGTH: if (VF(VF_RARE) && VO(OP_WAVELENGTH)) { OPS(1u); W3(d, wavelengthRGB(vmTable(1u), A1(0u, 0u))); } break;
        case OP_SQUEEZE: if (VF(VF_RARE) && VO(OP_SQUEEZE)) { OPS(3u); W1(d, 1.0 / (1.0 + pow(2.71828183, -((A1(0u, 0u) - A1(2u, 2u)) * A1(1u, 1u))))); } break;
        // ---- scene inputs ----
        case OP_GEOM: if (VO(OP_GEOM)) { OPS(0u); W3(d, geomNode(sd, mode & 63u, mode >> 6, IF(0u))); } break;
        case OP_ATTR: if (VO(OP_ATTR)) { OPS(2u); W4(d, attrNode(sd, IM(4u), vec4(A3(0u, 0u), A1(1u, 3u)), mode, IF(5u))); } break;
        case OP_TEXCOORD: if (VO(OP_TEXCOORD)) { OPS(0u); W3(d, texcoordNode(sd, mode & 63u, IM(0u) == NONE ? 0ul : vmTable(0u), mode >> 6, IF(1u))); } break;
        case OP_LIGHTPATH: if (VO(OP_LIGHTPATH)) { W1(d, lightPathNode(sd, mode)); } break;
        case OP_FALLOFF: if (VF(VF_RARE) && VO(OP_FALLOFF)) { OPS(2u); W1(d, falloffNode(sd, mode, A1(0u, 0u), A1(1u, 1u))); } break;
        case OP_OBJINFO: if (VO(OP_OBJINFO)) { W4(d, objInfoNode(sd, mode)); } break;
        case OP_PARTICLE: if (VF(VF_RARE) && VO(OP_PARTICLE)) W3(d, particleNode(sd, mode)); break;
        case OP_HAIRINFO: if (VF(VF_HAIR) && VO(OP_HAIRINFO)) W3(d, hairNode(sd, mode)); break;
        case OP_POINTINFO: if (VF(VF_RARE) && VO(OP_POINTINFO)) W3(d, pointNode(sd, mode)); break;
        case OP_CAMERA: if (VO(OP_CAMERA)) { vec3 c = toCamPoint(sd.P); float l = length(c); W3(d, l > 0.0 ? c / l : c); W1(d + 3u, c.z); W1(d + 4u, l); } break;
        case OP_FRESNEL: if (VO(OP_FRESNEL)) { OPS(2u); float e = max(A1(0u, 0u), 1e-5); W1(d, fresnelCos(dot(sd.I, orNormal(sd, A3(1u, 1u))), sd.backface ? 1.0 / e : e)); } break;
        case OP_LAYERWEIGHT: if (VO(OP_LAYERWEIGHT)) { OPS(2u); vec2 r = layerWeight(sd, A1(0u, 0u), orNormal(sd, A3(1u, 1u))); W1(d, r.x); W1(d + 1u, r.y); } break;
        case OP_TANGENT: if (VO(OP_TANGENT)) { OPS(0u); W3(d, tangentNode(sd, mode, IM(0u), IM(1u))); } break;
        case OP_NORMALMAP: if (VF(VF_BUMP) && VO(OP_NORMALMAP)) { OPS(2u); W3(d, normalMapNode(sd, mode & 7u, (mode & 8u) != 0u, A3(0u, 0u), A1(1u, 3u), IM(4u), IM(5u))); } break;
        case OP_BUMP: if (VF(VF_BUMP) && VO(OP_BUMP)) { OPS(7u); W3(d, bumpNode(sd, mode != 0u, A1(0u, 0u), A1(1u, 1u), A1(2u, 2u), A1(3u, 3u), A1(4u, 4u), A1(5u, 5u), A3(6u, 6u))); } break;
        case OP_SETNORMAL: if (VO(OP_SETNORMAL)) { OPS(1u);
            if (mode != 1u) { if (VF(VF_BUMP) && vmMoved) { sd.P = vmP; sd.Pobj = vmPobj; sd.dPdx = vmDx; sd.dPdy = vmDy; vmMoved = false; } sd.N = safeNormalize(A3(0u, 0u), sd.N); }
            else if (VF(VF_BUMP)) { vmP = sd.P; vmPobj = sd.Pobj; vmDx = sd.dPdx; vmDy = sd.dPdy; vmMoved = enterUndisplaced(sd); } } break;
        case OP_DISPLACE: if (VF(VF_BUMP) && VO(OP_DISPLACE)) { OPS(4u); W3(d, displaceNode(sd, mode, A3(0u, 0u), A1(1u, 3u), A1(2u, 4u), A3(3u, 5u))); } break;
        case OP_WIREFRAME: if (VF(VF_RARE) && VO(OP_WIREFRAME)) { OPS(1u); W1(d, wireframeNode(sd, A1(0u, 0u), mode != 0u)); } break;
        case OP_AO: if (VF(VF_RAYS) && VO(OP_AO)) { OPS(2u); float l = A1(0u, 0u); vec3 N = safeNormalize(A3(1u, 1u), sd.N); W1(d, vmTraceHook(VM_RAY_AO, sd.P, N, N, l, IM(4u), mode, sd).ao); } break;
        case OP_BEVEL: if (VF(VF_RAYS) && VO(OP_BEVEL)) { OPS(2u); float l = A1(0u, 0u); vec3 N = safeNormalize(A3(1u, 1u), sd.N); vec3 r = l > 0.0 ? vmTraceHook(VM_RAY_BEVEL, sd.P, sd.N, sd.N, l, IM(4u), 2u, sd).N : sd.N; W3(d, safeNormalize(N + r - sd.N, N)); } break;
#ifdef TB_NPR_RAYS
        case OP_NPR_SHADOW: if (VF(VF_RAYS) && VO(OP_NPR_SHADOW)) {
            OPS(6u);
            vec3 trans = nprShadow(sd,A3(0u,0u),A3(1u,3u),A3(2u,6u),A3(3u,9u),A1(4u,12u),A1(5u,13u),mode,IM(14u) & 255u);
            W3(d,trans);
        } break;
        case OP_NPR_SSS: if (VF(VF_RAYS) && VO(OP_NPR_SSS)) {
            OPS(5u);
            vec3 scatter = nprSubsurface(sd,A3(0u,0u),A3(1u,3u),A3(2u,6u),A3(3u,9u),A3(4u,12u),mode,IM(15u) & 255u);
            W3(d,scatter);
        } break;
        case OP_NPR_GI: if (VF(VF_RAYS) && VO(OP_NPR_GI)) {
            OPS(1u); vec3 radiance = nprGather(sd,A3(0u,0u),mode,IM(3u),IM(4u)); W3(d,radiance);
        } break;
#elif defined(TB_NPR_RASTER)
        case OP_NPR_SHADOW: if (VF(VF_RAYS) && VO(OP_NPR_SHADOW)) {
            OPS(6u);
            vec3 trans = nprRasterShadow(sd,A3(0u,0u),A1(5u,13u),mode,IM(14u));
            W3(d,trans);
        } break;
        case OP_NPR_SSS: if (VF(VF_RAYS) && VO(OP_NPR_SSS)) {
            OPS(5u);
            vec3 scatter = nprRasterSss(sd,A3(0u,0u),A3(1u,3u),A3(2u,6u),A3(3u,9u),A3(4u,12u),mode,IM(15u));
            W3(d,scatter);
        } break;
        case OP_NPR_GI: W3(d,vec3(0)); break;
#else
        case OP_NPR_SHADOW: W3(d,vec3(1)); break;
        case OP_NPR_GI:
        case OP_NPR_SSS: W3(d,vec3(0)); break;
#endif
        case OP_RAYCAST: if (VF(VF_RAYS) && VO(OP_RAYCAST)) { OPS(3u); float l = A1(2u, 6u); vec3 P = A3(0u, 0u), D = A3(1u, 3u); VmHit h = VmHit(false, false, l, vec3(0), vec3(0), 1.0); if (l > 0.0) h = vmTraceHook(VM_RAY_CAST, P, sd.N, D, l, 1u, mode << 1, sd);
            W1(d, h.hit ? 1.0 : 0.0); W1(d + 1u, h.hit && h.self ? 1.0 : 0.0); W1(d + 2u, h.hit ? h.t : l); W3(d + 3u, h.hit ? P + D * h.t : vec3(0)); W3(d + 6u, h.hit ? h.N : vec3(0)); } break;
        case OP_VOLATTR: if (VF(VF_VOLUME) && VO(OP_VOLATTR)) { OPS(2u); vec4 v = VM_VOLUME_ATTR(IM(4u), vec4(A3(0u, 0u), A1(1u, 3u)), sd); W4(d, v); } break;
        case OP_RADIALTILE: if (VF(VF_RARE) && VO(OP_RADIALTILE)) { OPS(3u); vec3 p = A3(0u, 0u); float n = max(A1(1u, 3u), 2.0); vec4 o = calculate_out_variables(true, true, mode != 0u, n, saturate(A1(2u, 4u)), p.xy); o = mix(clamp(o, -1e8, 1e8), vec4(0), isnan(o)); W3(d, vec3(o.y, o.x, 0)); W1(d + 3u, calculate_out_segment_id(n, p.xy)); W1(d + 4u, o.z); W1(d + 5u, o.w); } break;
        // ---- textures ----
        case OP_TEX_IMAGE: if (VF(VF_IMAGE) && VO(OP_TEX_IMAGE)) { OPS(1u); vec3 p = A3(0u, 0u); uint src = IM(6u); if ((src & 8u) != 0u && (F.flags & FR_FINE_RELIEF) != 0u) src = 0u; src &= 7u; float sc = IF(8u); vec2 gu = vec2(0), gv = vec2(0); // lod source 0 none 1 uv map 2 object space 3 generated 4 world/camera
            if (src == 1u) { uvFootprint(sd, IM(7u), gu, gv); gu *= sc; gv *= sc; }
            else if (src >= 2u) { vec3 q = sd.mesh == NONE ? vec3(1) : src == 4u ? vec3(1) : src == 2u ? vec3(1) : 0.5 / max(VM_MESH(sd).orcoSize, vec3(1e-6)); vec3 a = src == 4u ? sd.dPdx : toObjVec(sd, sd.dPdx), c = src == 4u ? sd.dPdy : toObjVec(sd, sd.dPdy); gu = gv = vec2(length(a * q), length(c * q)) * (sc * 0.70710678); }
            W4(d, imageTex(mode, IM(3u), IM(5u) == NONE ? 0ul : vmTable(5u), IF(4u), p, gu, gv, mode == 1u ? toObjNormal(sd, sd.N) : vec3(0))); } break;
        case OP_TEX_ENV: if (VF(VF_IMAGE) && VO(OP_TEX_ENV)) { OPS(1u); W4(d, envTex(mode, IM(3u), A3(0u, 0u))); } break;
#ifndef VM_NO_NOISE_NODES
        case OP_TEX_NOISE: if (VF(VF_NOISE) && VO(OP_TEX_NOISE)) {
            OPS(9u);
            // Specialization folds out the other dimensions, fractals and distortion loop
            // when every noise node uses Blender's normalized 3D fBM without distortion.
            bool basic = VF(VF_FEATURES_KNOWN) && !VF(VF_GENERAL_NOISE);
            W4(d, noiseTex(basic ? 3u : (mode & 3u) + 1u, basic ? 1u : (mode >> 2) & 7u, basic || (mode & 32u) != 0u, (mode & 64u) != 0u,
                A3(0u, 0u), basic ? 0.0 : A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u), A1(5u, 7u),
                basic ? 0.0 : A1(6u, 8u), basic ? 0.0 : A1(7u, 9u), basic ? 0.0 : A1(8u, 10u)));
        } break;
        case OP_TEX_WAVE: if (VF(VF_NOISE) && VO(OP_TEX_WAVE)) { OPS(7u); W1(d, waveTex(mode & 1u, (mode >> 1) & 3u, mode >> 3, A3(0u, 0u) * A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u), A1(5u, 7u), A1(6u, 8u))); } break;
#endif
        case OP_TEX_VORONOI: if (VF(VF_VORONOI) && VO(OP_TEX_VORONOI)) { OPS(9u); VoroO v = voronoiTex((mode & 3u) + 1u, (mode >> 2) & 7u, (mode >> 5) & 3u, (mode & 128u) != 0u, A3(0u, 0u), A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u), A1(5u, 7u), A1(6u, 8u), A1(7u, 9u), A1(8u, 10u)); W1(d, v.dist); W3(d + 1u, v.color); W4(d + 4u, v.pos); } break;
        case OP_TEX_MAGIC: if (VF(VF_PATTERN) && VO(OP_TEX_MAGIC)) { OPS(3u); W3(d, magicTex(A3(0u, 0u), A1(1u, 3u), mode, A1(2u, 4u))); } break;
        case OP_TEX_CHECKER: if (VO(OP_TEX_CHECKER)) { OPS(2u); W1(d, checkerTex(A3(0u, 0u) * A1(1u, 3u))); } break;
        case OP_TEX_BRICK: if (VF(VF_PATTERN) && VO(OP_TEX_BRICK)) { OPS(7u); vec2 r = brickTex(A3(0u, 0u) * A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u), A1(5u, 7u), A1(6u, 8u), IF(9u), int(IM(10u)), IF(11u), int(IM(12u))); W1(d, r.x); W1(d + 1u, r.y); } break;
        case OP_TEX_GRADIENT: if (VO(OP_TEX_GRADIENT)) { OPS(1u); W1(d, gradientTex(mode, A3(0u, 0u))); } break;
        case OP_TEX_WHITENOISE: if (VO(OP_TEX_WHITENOISE)) { OPS(2u); W4(d, whiteNoise(mode + 1u, A3(0u, 0u), A1(1u, 3u))); } break;
        case OP_TEX_SKY: if (VF(VF_SKY) && VO(OP_TEX_SKY)) { OPS(1u); W3(d, skyTex(vmTable(3u), A3(0u, 0u), true)); } break;
#ifndef VM_NO_GABOR
        case OP_TEX_GABOR: if (VF(VF_GABOR) && VO(OP_TEX_GABOR)) { OPS(6u); W3(d, gaborTex(mode, A3(0u, 0u), A1(1u, 3u), A1(2u, 4u), A1(3u, 5u), A1(4u, 6u), A3(5u, 7u))); } break;
#endif
        case OP_TEX_IES: if (VF(VF_SKY) && VO(OP_TEX_IES)) { OPS(2u); W1(d, A1(1u, 3u) * iesTex(vmTable(4u), A3(0u, 0u))); } break;
        case OP_OUT3: OPS(1u); vmOut += A3(0u, 0u); break;
        case OP_AOV: if (VO(OP_AOV)) { OPS(2u); VM_AOV(IM(4u), A3(0u, 0u), A1(1u, 3u)); } break;
        default: vmBad = op + 1u; return;
        }
        ip = next;
    }
    vmBad = 999u;
}
#ifndef VM_NO_CLOSURES
void vmSurface(uint pc_, inout ShadeData sd, BSDF_REF Bsdf b) {
    vmRun(pc_, sd, b); b.Ns = sd.N; // after SETNORMAL (bump from displacement) the shadow terminator is judged against the new normal, as in Cycles (sd->N)
    b.emission += vmEmis; if (maxc(vmTransp) > 0.0) bsdfAddTransparent(b, vmTransp); if (vmHold > 0.0) bsdfAddHoldout(b, vmHold);
}
#define VM_CALL(p, s) Bsdf b_; bsdfInit(b_, (s).Ng, true); vmRun(p, s, b_)
#define VM_EMITTED (vmEmis + b_.emission)
#else
#define VM_CALL(p, s) vmRun(p, s)
#define VM_EMITTED vmEmis
#endif
vec3 vmAlpha(uint pc_, inout ShadeData sd) { VM_CALL(pc_, sd); return saturate3(vmTransp); }
vec3 vmDisplace(uint pc_, inout ShadeData sd) { VM_CALL(pc_, sd); return vmOut; }
vec3 vmBackground(uint pc_, inout ShadeData sd) { VM_CALL(pc_, sd); return VM_EMITTED; }
vec3 vmLight(uint pc_, inout ShadeData sd) { VM_CALL(pc_, sd); return VM_EMITTED; }
VolumeCoeffs vmVolume(uint pc_, inout ShadeData sd) { VM_CALL(pc_, sd); vmVol.emission = VM_EMITTED; return vmVol; }
#endif
