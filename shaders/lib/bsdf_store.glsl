// The finished closures of a pixel, kept from rt_gbuf for rt_shade so that the material program runs once. Nothing is rounded: fields that have the
// value lobeNew gave them are left out, the others keep their bits. Only what groupTotals and groupEval
// read is kept (gWalk too): whoever makes them read more must add it here.
// Buffer: one word per pixel (where its record starts, NONE = there was no room, run the material again), then the records. The records of up to 32
// threads of a subgroup are interleaved word by word: one store of the subgroup then fills whole cache lines. Both passes run in the same 8x8 tiles, so
// the reads are just as coherent.
#ifndef TB_BSDF_STORE_GLSL
#define TB_BSDF_STORE_GLSL
#include "lib/groups.glsl"
#include "lib/path.glsl"
const uint CNT_MAT = 13u, LP_N = 1u << 16, LP_T = 1u << 17, LP_SCALE = 1u << 18, LP_SHAPE = 1u << 19, LP_COLOR = 1u << 20, LP_E = 1u << 21, LP_SAME = 1u << 22, LP_ALL = 127u << 16; // parts of a lobe, above its type bits. LP_SAME: its normal is that of the lobe before (no words)
const uint BP_SSS = 1u << 8, BP_NS = 1u << 9, BP_TRANSPARENT = 1u << 10, BP_WALK = 1u << 11;                                                                                       // parts of the record, above the lobe count ; BFL_* from bit 16
uint64_t bsAt; // next word
const uint BS_LANES = 32u; const uint64_t BS_STEP = 4ul * BS_LANES;
void putW(uint v) { RwU32(bsAt).v = v; bsAt += BS_STEP; }
void putF(float v) { putW(floatBitsToUint(v)); }
void put3(vec3 v) { putF(v.x); putF(v.y); putF(v.z); }
uint getW() { uint v = U32(bsAt).v; bsAt += BS_STEP; return v; }
float getF() { return uintBitsToFloat(getW()); }
vec3 get3() { vec3 v; v.x = getF(); v.y = getF(); v.z = getF(); return v; }
uint lobeParts(const Lobe l, vec3 Ns, vec3 last) { return (l.N == Ns ? 0u : l.N == last ? LP_SAME : LP_N) | (l.T != NONE ? LP_T : 0u) | (l.scale != 1.0 ? LP_SCALE : 0u) | (l.ior != 1.0 || l.ab != 0u ? LP_SHAPE : 0u) | ((l.c0 | l.c1 | l.c2) != 0u ? LP_COLOR : 0u) | (l.e != 0u ? LP_E : 0u); }
uint partWords(uint p) { return ((p & LP_N) != 0u ? 3u : 0u) + ((p & LP_T) != 0u ? 1u : 0u) + ((p & LP_SCALE) != 0u ? 1u : 0u) + ((p & LP_SHAPE) != 0u ? 2u : 0u) + ((p & LP_COLOR) != 0u ? 3u : 0u) + ((p & LP_E) != 0u ? 1u : 0u); }
// cap: words for records
void bsdfStore(BSDF_REF Bsdf b, uint64_t buf, uint px, uint pixels, uint cap, uint64_t counters) {
    uint h = uint(b.count) | (maxc(b.sssWeight) > 0.0 ? BP_SSS : 0u) | (b.Ns != b.Ng ? BP_NS : 0u) | (maxc(b.transparent) > 0.0 ? BP_TRANSPARENT : 0u) | (maxc(gWalk) > 0.0 ? BP_WALK : 0u) | b.flags << 16;
    uint n = 4u + ((h & BP_SSS) != 0u ? 6u : 0u) + ((h & BP_NS) != 0u ? 3u : 0u) + ((h & BP_TRANSPARENT) != 0u ? 3u : 0u) + ((h & BP_WALK) != 0u ? 3u : 0u); vec3 last = b.Ns; for (int k = 0; k < b.count; k++) { n += 5u + partWords(lobeParts(b.lobes[k], b.Ns, last)); last = b.lobes[k].N; }
    uint words = subgroupMax(n), lane = subgroupExclusiveAdd(1u), blocks = (subgroupAdd(1u) + BS_LANES - 1u) / BS_LANES, base = NONE; RwU32 c = RwU32(counters + 4ul * CNT_MAT);
    if (subgroupElect()) { if (c.v < cap) base = atomicAdd(c.v, blocks * words * BS_LANES); } base = subgroupBroadcastFirst(base); // not counted any further once full: the counter must not wrap
    if (base == NONE || base + blocks * words * BS_LANES > cap) { RwU32(buf + 4ul * px).v = NONE; return; }
    base += lane / BS_LANES * words * BS_LANES + lane % BS_LANES; RwU32(buf + 4ul * px).v = base; bsAt = buf + 4ul * (uint64_t(pixels) + base); putW(h); put3(b.Ng); if ((h & BP_NS) != 0u) put3(b.Ns); if ((h & BP_SSS) != 0u) { put3(b.sssWeight); put3(b.sssN); } if ((h & BP_TRANSPARENT) != 0u) put3(b.transparent); if ((h & BP_WALK) != 0u) put3(gWalk);
    last = b.Ns; for (int k = 0; k < b.count; k++) {
        Lobe l = b.lobes[k]; uint p = lobeParts(l, b.Ns, last); last = l.N; putW(l.type | p); putF(l.pick); put3(l.weight); if ((p & LP_N) != 0u) put3(l.N); if ((p & LP_T) != 0u) putW(l.T); if ((p & LP_SCALE) != 0u) putF(l.scale); if ((p & LP_SHAPE) != 0u) { putF(l.ior); putW(l.ab); } if ((p & LP_COLOR) != 0u) { putW(l.c0); putW(l.c1); putW(l.c2); } if ((p & LP_E) != 0u) putW(l.e);
    }
}
bool bsdfRestore(BSDF_REF Bsdf b, uint64_t buf, uint px, uint pixels) { // b after it: good for groupTotals and groupEval
    uint o = U32(buf + 4ul * px).v; if (o == NONE) return false; bsAt = buf + 4ul * (uint64_t(pixels) + o); uint h = getW(); bsdfInit(b, get3(), true); b.flags = h >> 16; if ((h & BP_NS) != 0u) b.Ns = get3(); if ((h & BP_SSS) != 0u) { b.sssWeight = get3(); b.sssN = get3(); } if ((h & BP_TRANSPARENT) != 0u) b.transparent = get3(); gWalk = vec3(0); if ((h & BP_WALK) != 0u) gWalk = get3();
    b.count = int(h & 255u); vec3 last = b.Ns; for (int k = 0; k < b.count; k++) {
        uint p = getW(); Lobe l = lobeNew(p & ~LP_ALL, vec3(0), b.Ns); l.pick = getF(); l.weight = get3(); if ((p & LP_N) != 0u) l.N = get3(); else if ((p & LP_SAME) != 0u) l.N = last; last = l.N; if ((p & LP_T) != 0u) l.T = getW(); if ((p & LP_SCALE) != 0u) l.scale = getF(); if ((p & LP_SHAPE) != 0u) { l.ior = getF(); l.ab = getW(); } if ((p & LP_COLOR) != 0u) { l.c0 = getW(); l.c1 = getW(); l.c2 = getW(); } if ((p & LP_E) != 0u) l.e = getW(); b.lobes[k] = l;
    }
    return true;
}
#endif
