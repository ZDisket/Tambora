#include <atomic>
#include "scene.h"
#include "core/shaders.h"
#include "dicing.h"
#include "shared/vm_ops.h"
#include <algorithm>
#include <cstdlib>
#include <tuple>
#include <set>
#include <cmath>
#include <cstring>
#include <limits>
#include <chrono>
#include <mutex>

namespace tb {
using namespace gpu;

uint32_t fnv1a(const char* s) { uint32_t h = 2166136261u; for (; *s; s++) { h ^= (uint8_t)*s; h *= 16777619u; } return h; }

RawVec<AliasEntry> buildAlias(const RawVec<double>& w, double& sum) {
    sum = 0; for (double x : w) sum += x;
    const size_t n = w.size();
    if (!n || !(sum > 0)) { sum = 0; return {}; }
    RawVec<AliasEntry> t(n); RawVec<double> q(n); RawVec<uint32_t> s, l; s.reserve(n); l.reserve(n);
    parallel(n, [&](size_t i, size_t e) { for (; i < e; i++) { q[i] = w[i] * n / sum; t[i].pdf = float(w[i] / sum); } }, 1u << 16);
    for (size_t i = 0; i < n; i++) (q[i] < 1 ? s : l).push_back((uint32_t)i);
    while (!s.empty() && !l.empty()) {
        uint32_t a = s.back(), b = l.back(); s.pop_back();
        t[a].q = (float)q[a]; t[a].alias = b; t[a].aliasPdf = t[b].pdf;
        q[b] -= 1 - q[a]; if (q[b] < 1) { l.pop_back(); s.push_back(b); }
    }
    // leftovers are 1 up to rounding; an entry of zero weight must never be returned
    uint32_t any = 0; for (size_t i = 0; i < n; i++) if (w[i] > 0) { any = (uint32_t)i; break; }
    for (auto* v : {&s, &l}) for (uint32_t i : *v) {
        t[i].q = w[i] > 0 ? 1.f : 0.f; t[i].alias = w[i] > 0 ? i : any;
        t[i].aliasPdf = t[t[i].alias].pdf;
    }
    return t;
}

// Uploader ------------------------------------------------------------------------------------------------------------
void Uploader::write(const Buffer& dst, VkDeviceSize off, const void* data, size_t bytes) {
    if (!bytes) return;
    if (bytes > kCap) { flush(); g_.write(dst, off, data, bytes); return; }
    if (used_ + bytes > kCap) flush();
    copyBig((char*)g_.uploadRing(kCap).mapped + used_, data, bytes);
    { std::lock_guard l(g_.waitingLock); copies_.push_back({dst.buf, {used_, off, bytes}}); } used_ = (used_ + bytes + 15) & ~size_t(15);
}
void Uploader::flush() {
    if (copies_.empty()) return; const auto t0 = std::chrono::steady_clock::now();
    g_.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); for (auto& k : copies_) vkCmdCopyBuffer(c, g_.uploadRing(kCap).buf, k.dst, 1, &k.r); Gpu::barrierAll(c); }, (std::to_string(copies_.size()) + " parts, " + std::to_string(used_ >> 20) + " MB to the card").c_str());
    { std::lock_guard l(g_.waitingLock); copies_.clear(); } used_ = 0; flushMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Scene ---------------------------------------------------------------------------------------------------------------
Scene::Scene(Gpu& gp, Graph& gr) : g(gp), graph(gr), up(gp) {
    world.structSize = sizeof world; world.material = ~0u; world.color[0] = world.color[1] = world.color[2] = 0.05f; world.strength = 1; world.mapResolution = 1024;
    for (int k = 0; k < 3; k++) { lo[k] = -1; hi[k] = 1; }
}
Scene::~Scene() {
    if (g.lost) return; // resources of a lost device go down with it
    for (auto& m : meshes) freeGeo(m);
    for (auto& i : images_) if (i.alive) { g.removeTexture(i.slot, i.is3D); g.destroy(i.img); }
    freeVolumes(); freeBlas(quadBlas_); freeBlas(sphereBlas_); g.destroy(quadGeo_); g.destroy(sphereGeo_);
    if (tlas) vkDestroyAccelerationStructureKHR(g.dev, tlas, nullptr); freeCatcherTlas();
    for (Buffer* b : {&bInst, &bMesh, &bMat, &bMatTable, &bCode, &bLight, &bLightLinks, &bAlias, &bEmTri, &bEmPos, &bEnvAlias, &bEnvPre, &bRemap, &bTlas, &bTlasInst, &bTlasScratch, &bObjTlas_, &bObjInst_, &bObjScratch_, &bPose_, &bRefit_, &bInstAttr_}) g.destroy(*b);
    for (auto a : objTlas_) vkDestroyAccelerationStructureKHR(g.dev, a, nullptr);
    if (envImg) { g.removeTexture(envSlot, false); envSlot = ~0u; g.destroy(envImg); }
}
Buffer Scene::replace(Buffer& old, const void* data, size_t bytes, const char* name, VkBufferUsageFlags extra) {
    if (!old || old.size < bytes || old.size > bytes * 4 + 4096) { g.destroy(old); old = g.buffer(std::max<size_t>(bytes, 16), name, Mem::Device, extra); }
    up.write(old, 0, data, bytes); return old;
}
void Scene::freeBlas(Blas& b) { if (b.as) vkDestroyAccelerationStructureKHR(g.dev, b.as, nullptr); g.destroy(b.buf); g.destroy(b.input); b = Blas{}; }

static uint32_t packOct(const float* n) {
    float x = n[0], y = n[1], z = n[2], l = std::fabs(x) + std::fabs(y) + std::fabs(z); if (!(l > 1e-20f)) { x = y = 0; z = l = 1; }
    x /= l; y /= l; if (z < 0) { float a = (1 - std::fabs(y)) * (x >= 0 ? 1 : -1), b = (1 - std::fabs(x)) * (y >= 0 ? 1 : -1); x = a; y = b; }
    // rounds half away from zero like std::lround, without the library call (the sum is exact in double)
    auto q = [](float v) { const double s = (double)(std::clamp(v, -1.f, 1.f) * 32767.f); return (uint32_t)(uint16_t)(int16_t)(s >= 0 ? (int)(s + 0.5) : -(int)(0.5 - s)); }; return q(x) | q(y) << 16;
}


uint32_t Scene::setMesh(const tbMeshDesc& d, uint32_t id) {
    if (!d.vertCount || !d.triCount || !d.positions || !d.indices) throw Error(Err::BadArgument, "empty mesh");
    auto now = [] { return std::chrono::steady_clock::now(); }; auto t0 = now(); auto lap = [&](const char* n) { const auto t = now(); host(n, std::chrono::duration<double, std::milli>(t - t0).count()); t0 = t; };
    for (size_t i = 0, n = (size_t)d.triCount * 3; i < n; i++) if (d.indices[i] >= d.vertCount) throw Error(Err::BadArgument, "mesh index out of range");
    for (uint32_t a = 0; a < d.attributeCount; a++) { const auto& t = d.attributes[a]; if (t.domain > 3 || t.components < 1 || t.components > 4 || !t.data || !t.name) throw Error(Err::BadArgument, "bad attribute"); }
    lap("mesh: indices checked");
    { CleanMesh c; if (cleanMesh(d, c)) { g.note(std::to_string(c.broken) + " corners of a mesh have no valid position (NaN or infinite). The faces there are left out."); return setMesh(c.d, id); } }
    if (d.dicing) { Diced fine; if (dice(d, fine)) return setMesh(fine.desc, id); }
    id = freeSlot(meshes, id); MeshRes& m = meshes[id];
    // The same object again: in another pose, or (Blender evaluates some meshes with UVs that differ in the last bits from one time to the next: Classroom, boiteLarge) as it was.
    // Real-time history survives both; only a new pose restarts the pixels of the mesh. One pass over the positions, 8 bytes a step.
    uint64_t shape = 14695981039346656037ull ^ ((uint64_t)d.vertCount << 32 | d.triCount); for (const float* q : {d.positions, d.positionsNext}) if (q) { const size_t n = (size_t)d.vertCount * 12; const char* p = (const char*)q; size_t i = 0; for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, p + i, 8); shape = (shape ^ v) * 1099511628211ull; } for (; i < n; i++) shape = (shape ^ (uint8_t)p[i]) * 1099511628211ull; }
    const bool again = m.alive && (d.flags & 1); if (again) reshaped++; uint32_t stamp = again ? m.rec.reshaped : 0; if (again && m.shape != shape) stamp = (uint32_t)++posed;
    Buffer was; uint64_t wasPos = 0; // same points, elsewhere: what the picture before showed stays for one frame (sent twice in between: the first one counts)
    if (keepPoses && again && m.shape != shape && m.geo && m.rec.vertCount == d.vertCount && m.rec.triCount == d.triCount && !(m.rec.flags & MESH_FIBRES)) {
        if (m.rec.reshaped > poseSeen) { was = m.was; wasPos = m.wasPos; m.was = Buffer{}; } else if (!m.live) { was = m.geo; wasPos = m.rec.pos; m.geo = Buffer{}; } else if ((m.rec.flags & MESH_HAS_MOTION) && poseTime_ == .5f) { was = m.live; wasPos = m.rec.pos; m.live = Buffer{}; } // motion blur: it stands as in the middle of that shutter time (Renderer::middle)
    }
    if (m.alive) freeGeo(m);
    m = MeshRes{}; m.was = was; m.wasPos = wasPos; m.alive = true; m.shape = shape; m.dynamic = d.flags & 1; m.rec.reshaped = stamp; meshDirty_ = instDirty_ = true; version++, look++;
    try {
    const size_t nv = d.vertCount, nt = d.triCount;
    // layout: idx | pos | posNext | nrm | triMat | attribute records | attribute data
    size_t o = 0; auto place = [&](size_t bytes) { size_t at = o; o = (o + bytes + 15) & ~size_t(15); return at; };
    const size_t oIdx = place(nt * 12), oPos = place(nv * 12), oNext = d.positionsNext ? place(nv * 12) : oPos, oNrm = place(nt * 12), oMat = place(nt * 4), oRec = place(d.attributeCount * sizeof(Attr));
    std::vector<size_t> oAttr(d.attributeCount), bAttr(d.attributeCount);
    for (uint32_t a = 0; a < d.attributeCount; a++) {
        const auto& t = d.attributes[a];
        const size_t n = t.domain == 0 ? nv : t.domain == 1 ? nt * 3 : t.domain == 2 ? nt : 1; bAttr[a] = n * t.components * 4; oAttr[a] = place(bAttr[a]);
    }
    m.geo = withShrink([&] { return g.buffer(o, "mesh", Mem::Device, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | (g.caps.rayQuery ? VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR : 0)); });
    lap("mesh: buffer made"); up.write(m.geo, oIdx, d.indices, nt * 12); up.write(m.geo, oPos, d.positions, nv * 12);
    if (d.positionsNext) up.write(m.geo, oNext, d.positionsNext, nv * 12);
    lap("mesh: arrays copied"); std::vector<uint32_t> n(nt * 3), tm(nt);
    auto sub = [](const float* a, const float* b, float* r) { for (int k = 0; k < 3; k++) r[k] = a[k] - b[k]; };
    std::mutex slots; parallel(nt, [&](size_t first, size_t last) { std::vector<uint8_t> used; // the same per triangle as on one thread: only the order changes
    for (size_t t = first; t < last; t++) {
        const float *a = d.positions + 3ull * d.indices[t * 3], *b = d.positions + 3ull * d.indices[t * 3 + 1], *c = d.positions + 3ull * d.indices[t * 3 + 2];
        float e1[3], e2[3]; sub(b, a, e1); sub(c, a, e2);
        float gn[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const uint32_t f = d.cornerNormals ? 0 : packOct(gn); bool smooth = false;
        for (int k = 0; k < 3; k++) { n[t * 3 + k] = d.cornerNormals ? packOct(d.cornerNormals + 9 * t + 3 * k) : f; smooth |= d.cornerNormals && (n[t * 3 + k] != n[t * 3]); }
        // a triangle is "flat" when its three corner normals agree with the face normal
        if (d.cornerNormals && !smooth) { const float* q = d.cornerNormals + 9 * t; float l = std::sqrt(gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]); smooth = l > 0 && (q[0] * gn[0] + q[1] * gn[1] + q[2] * gn[2]) < 0.9999f * l; }
        const uint32_t tmv = d.triMaterial ? d.triMaterial[t] : 0, slot = std::min(tmv & 0x7fffffffu, 0xffffu); if (tmv >> 31) smooth = false; tm[t] = slot | (smooth ? 1u << 16 : 0) | (d.cornerNormals && !(tmv >> 31) ? 1u << 17 : 0); // 16: shade with corner normals, 17: smooth by intent
        if (slot >= used.size()) used.resize(slot + 1); used[slot] = 1;
    }
    std::lock_guard<std::mutex> lock(slots); if (used.size() > m.slotUsed.size()) m.slotUsed.resize(used.size()); for (size_t k = 0; k < used.size(); k++) if (used[k]) m.slotUsed[k] = 1;
    }, 8192);
    lap("mesh: normals packed"); up.write(m.geo, oNrm, n.data(), nt * 12); up.write(m.geo, oMat, tm.data(), nt * 4);
    std::vector<Attr> rec(d.attributeCount); m.rec.uvAttr = ~0u; const uint32_t act = d.activeUV ? fnv1a(d.activeUV) : 0;
    for (uint32_t a = 0; a < d.attributeCount; a++) {
        const auto& t = d.attributes[a]; rec[a] = {fnv1a(t.name), t.domain, t.components, 0, m.geo.addr + oAttr[a]}; up.write(m.geo, oAttr[a], t.data, bAttr[a]);
        if (act && rec[a].name == act) m.rec.uvAttr = a; m.ownRest |= rec[a].name == ATTR_REST && t.domain == 0 && t.components == 3;
    }
    up.write(m.geo, oRec, rec.data(), rec.size() * sizeof(Attr)); lap("mesh: arrays copied");
    for (int k = 0; k < 3; k++) { m.lo[k] = std::numeric_limits<float>::max(); m.hi[k] = -m.lo[k]; }
    for (int pass = 0; pass < (d.positionsNext ? 2 : 1); pass++) { const float* p = pass ? d.positionsNext : d.positions; for (size_t i = 0; i < nv; i++) for (int k = 0; k < 3; k++) { const float x = p[i * 3 + k]; if (std::isfinite(x)) { m.lo[k] = std::min(m.lo[k], x); m.hi[k] = std::max(m.hi[k], x); } } }
    auto& r = m.rec; r.idx = m.geo.addr + oIdx; r.pos = m.geo.addr + oPos; r.posNext = m.geo.addr + oNext; r.nrm = m.geo.addr + oNrm; r.triMat = m.geo.addr + oMat; r.attrs = m.geo.addr + oRec;
    r.attrCount = d.attributeCount; r.triCount = d.triCount; r.vertCount = d.vertCount; r.flags = (d.positionsNext ? MESH_HAS_MOTION : 0) | (m.ownRest ? MESH_REST : 0) | (d.flags & 2 ? MESH_OBJECT_DENSITY : 0); m.baseNrm = r.nrm; m.nextOff = oNext; m.attrOff = oRec; m.attrCount = d.attributeCount; m.cornerNormals = d.cornerNormals; std::memcpy(m.lo0, m.lo, 12); std::memcpy(m.hi0, m.hi, 12);
    if (d.grids) for (uint32_t k = 0; k < d.gridCount; k++) { const tbVolumeGrid& q = d.grids[k]; if (!q.name || !(q.texture & 0x80000000u)) continue; VolumeGrid v{}; std::memcpy(&v.toUv, q.matrix, 48); if (!seen(inverse(tame(v.toUv)))) v.toUv = Affine{{0, 0, 0, -10}, {0, 0, 0, -10}, {0, 0, 0, -10}}; /* at no place: every point lies outside of it. Left out it would count as an object without a grid, which is full of even fog */ v.name = fnv1a(q.name); v.tex = q.texture & 0x7fffffffu; v.components = q.components; m.grids.push_back(v); }
    r.orcoLoc = {d.texspaceLoc[0], d.texspaceLoc[1], d.texspaceLoc[2]}; r.orcoSize = {d.texspaceSize[0], d.texspaceSize[1], d.texspaceSize[2]};
    if (d.positionsNext) { double mv = 0, dg = 0; for (size_t i = 0; i < nv; i++) { double q = 0; for (int k = 0; k < 3; k++) { const double e = d.positionsNext[i * 3 + k] - d.positions[i * 3 + k]; q += e * e; } if (std::isfinite(q)) mv = std::max(mv, q); } for (int k = 0; k < 3; k++) dg += (m.hi[k] - m.lo[k]) * (m.hi[k] - m.lo[k]); m.refit = mv < 0.0625 * dg; } // larger moves degrade a refitted BLAS
    m.idxOff = oIdx; m.posOff = oPos; m.triMatOff = oMat; lap("mesh: bounds"); if (up.flushMs > 0) { host("mesh: of the copies, waiting for the GPU", up.flushMs); up.flushMs = 0; }
    } catch (...) { freeGeo(m); m = MeshRes{}; throw; } // the slot is free again; instances of a dead mesh draw nothing
    return id;
}
// What passes from one scene to the next is only what a fresh upload of the same arrays would give: buffers, textures and acceleration structures that
// depend on nothing but the mesh. Displacement and motion write into a mesh, so those are left to die with the old scene.
void Scene::takeAssets(Scene& old, uint32_t* mi, uint32_t nm, uint32_t* ii, uint32_t ni) {
    const bool clean = !old.meshDirty_ && !old.instDirty_ && !old.matDirty_ && old.up.idle() && !old.shrunk_; // false: not committed, uploads may be missing, or memory was too short for the textures
    meshes.resize(old.meshes.size()); images_.resize(old.images_.size());
    for (uint32_t k = 0; k < nm; k++) {
        const uint32_t id = mi[k]; if (id >= old.meshes.size()) { mi[k] = ~0u; continue; } MeshRes& m = old.meshes[id];
        if (!clean || !m.alive || m.blasDirty != !g.caps.rayQuery || m.dynamic || m.live || m.displaceKey || !m.grids.empty() || (m.rec.flags & MESH_HAS_MOTION)) { mi[k] = ~0u; continue; }
        meshes[id] = std::move(m); m = MeshRes{}; MeshRes& n = meshes[id]; n.sss = false; n.rec.sssTlas = 0; n.carried = true;
    }
    for (uint32_t k = 0; k < ni; k++) {
        const uint32_t id = ii[k]; if (!clean || id >= old.images_.size() || !old.images_[id].alive || old.images_[id].is3D) { ii[k] = ~0u; continue; }
        images_[id] = old.images_[id]; old.images_[id] = {};
    }
    if (clean && !old.lightDirty_) { std::swap(bEmTri, old.bEmTri); std::swap(bAlias, old.bAlias); emList_.swap(old.emList_); emPower_.swap(old.emPower_); aliasKey_.swap(old.aliasKey_); aliasCount = old.aliasCount; envPick = old.envPick;
        if (old.haveEmitters_) { emBefore_.tris.swap(old.emTris); emBefore_.pos.swap(old.emPos); emBefore_.cdf.swap(old.emCdf); emBefore_.emitters.swap(old.emitters); old.haveEmitters_ = false; } } // buildLights compares what they were made from
}
void Scene::removeMesh(uint32_t id) {
    if (id >= meshes.size() || !meshes[id].alive) throw Error(Err::BadArgument, "unknown mesh id");
    freeGeo(meshes[id]); meshes[id] = MeshRes{}; meshDirty_ = instDirty_ = true; version++, look++;
}

// 2x2 box filter on the host, colours averaged in linear light
static std::vector<uint8_t> halveImage(const void* src, uint32_t w, uint32_t h, uint32_t fmt, bool srgb) {
    static const int ch[5] = {4, 4, 4, 1, 1}, sz[5] = {1, 2, 4, 4, 1}; const int c = ch[fmt], b = sz[fmt]; const uint32_t W = std::max(w / 2, 1u), H = std::max(h / 2, 1u); std::vector<uint8_t> out((size_t)W * H * c * b); const uint8_t* s = (const uint8_t*)src;
    static const auto lin = [] { std::vector<float> t(256); for (int i = 0; i < 256; i++) { const float x = i / 255.f; t[i] = x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f); } return t; }();
    auto h2f = [](uint16_t v) { const int e = v >> 10 & 31, m = v & 1023; const float f = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? 0.f : 65504.f) : std::ldexp((float)(m | 1024), e - 25); return v >> 15 ? -f : f; };
    auto f2h = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); const uint32_t s = u >> 16 & 0x8000; const float a = std::fabs(f); if (!(a > 0)) return (uint16_t)s; if (a >= 65504.f) return uint16_t(s | 0x7bff); int e; std::frexp(a, &e); e = std::max(e, -13); return uint16_t(s + ((uint32_t)(e + 13) << 10) + (uint32_t)std::lrint(std::ldexp(a, 11 - e))); };
    for (uint32_t y = 0; y < H; y++) for (uint32_t x = 0; x < W; x++) for (int k = 0; k < c; k++) {
        float v = 0; const bool col = srgb && b == 1 && k < 3;
        for (int j = 0; j < 4; j++) { const size_t i = ((size_t)std::min(2 * y + (j >> 1), h - 1) * w + std::min(2 * x + (j & 1), w - 1)) * c + k; if (b == 1) v += col ? lin[s[i]] : s[i] / 255.f; else if (b == 2) { uint16_t q; std::memcpy(&q, s + 2 * i, 2); v += h2f(q); } else { float q; std::memcpy(&q, s + 4 * i, 4); v += q; } }
        v *= 0.25f; const size_t o = ((size_t)y * W + x) * c + k; if (b == 1) out[o] = (uint8_t)std::lrint(255 * std::clamp(col ? (v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f) : v, 0.f, 1.f)); else if (b == 2) { const uint16_t q = f2h(v); std::memcpy(&out[2 * o], &q, 2); } else std::memcpy(&out[4 * o], &v, 4);
    }
    return out;
}
bool Scene::shrinkTexture(uint64_t need) {
    constexpr uint32_t kMin = 256; ImageRes* best = nullptr; uint64_t gain = 0;
    for (auto& i : images_) if (i.alive && !i.is3D && i.img.mips > 1 && std::max(i.img.w, i.img.h) > kMin) { double b = i.bytes * 4.0 / 3; for (uint32_t s = std::max(i.img.w, i.img.h); s > kMin; s /= 2) b /= 4; gain += i.bytes * 4 / 3 - (uint64_t)b; if (!best || i.bytes > best->bytes) best = &i; }
    if (!best || gain < need) return false;
    Image& a = best->img; const VkImageUsageFlags us = VK_IMAGE_USAGE_SAMPLED_BIT; const uint32_t w = std::max(a.w / 2, 1u), h = std::max(a.h / 2, 1u), m = a.mips - 1; std::vector<VkBufferImageCopy> r(m); VkDeviceSize o = 0;
    for (uint32_t l = 0; l < m; l++) { r[l] = {}; r[l].bufferOffset = o; r[l].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l + 1, 0, 1}; r[l].imageExtent = {std::max(a.w >> (l + 1), 1u), std::max(a.h >> (l + 1), 1u), 1}; o += ((VkDeviceSize)r[l].imageExtent.width * r[l].imageExtent.height * (best->bytes / ((uint64_t)a.w * a.h)) + 15) & ~15ull; }
    Buffer st; Image n; const VkFormat f = a.format;
    try { // by way of system memory, so that the old image can go before the new one comes
        st = g.buffer(o, "texture move", Mem::Readback); g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdCopyImageToBuffer(c, a.img, VK_IMAGE_LAYOUT_GENERAL, st.buf, m, r.data()); Gpu::barrierAll(c); });
        emStamps_.clear(); lightDirty_ = true;
        const uint32_t slot = best->slot; g.destroy(a); try { n = g.image(w, h, f, us, "texture", m, 1, best->gray); } catch (const Error&) { n = g.image(w, h, f, us, "texture", m, 1, best->gray); } // one more try: this is smaller than what was just freed
        for (auto& q : r) q.imageSubresource.mipLevel--; g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdCopyBufferToImage(c, st.buf, n.img, VK_IMAGE_LAYOUT_GENERAL, m, r.data()); Gpu::barrierAll(c); });
        a = n; best->bytes /= 4; g.setTexture(slot, a);
    } catch (...) { g.destroy(st); g.destroy(n); if (!a) { g.removeTexture(best->slot, false); *best = {}; } return false; }
    g.destroy(st); shrunk_++; version++; g.note("Not enough GPU memory: textures were reduced in size to fit"); return true;
}

uint32_t Scene::setImage(const tbImageDesc& d, uint32_t id) {
    static const VkFormat fmts[5][2] = {{VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB}, {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT}, {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT}, {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT}, {VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM}};
    static const size_t bpp[5] = {4, 8, 16, 4, 1};
    const bool gray = d.format == TB_IMAGE_GRAY8;
    const uint32_t format = gray ? uint32_t(TB_IMAGE_R8) : d.format;
    if ((gray && (d.srgb || d.depth > 1)) || format > TB_IMAGE_R8 || !d.width || !d.height || !d.data) throw Error(Err::BadArgument, "bad image");
    const uint32_t depth = std::max(d.depth, 1u), lim = depth > 1 ? g.props.limits.maxImageDimension3D : g.props.limits.maxImageDimension2D;
    if (d.width > lim || d.height > lim || depth > lim) throw Error(Err::BadArgument, "image larger than the GPU limit");
    uint32_t mips = 1; if (d.mips && depth == 1) while ((std::max(d.width, d.height) >> mips) != 0) mips++;
    if (id != ~0u) { const size_t at = id & 0x80000000u ? kMaxTextures + (id & 0x7fffffffu) : id; if (at >= images_.size() || !images_[at].alive) throw Error(Err::BadArgument, "unknown image id"); }
    Image im; uint32_t w = d.width, h = d.height; const void* data = d.data; std::vector<uint8_t> half; // a texture that does not fit comes in at a lower resolution instead of ending the render
    for (;;) {
        try { im = g.image(w, h, fmts[format][d.srgb ? 1 : 0], VK_IMAGE_USAGE_SAMPLED_BIT, "texture", mips, depth, gray); g.writeImage(im, data, (size_t)w * h * depth * bpp[format], bpp[format], mips > 1); break; }
        catch (const Error& e) {
            g.destroy(im); if (e.code != Err::OutOfMemory) throw; uint64_t big = 0; for (auto& i : images_) if (i.alive && !i.is3D) big = std::max(big, (uint64_t)i.img.w * i.img.h);
            if (big > (uint64_t)w * h && shrinkTexture(e.need)) continue; if (depth > 1 || std::max(w, h) <= 64) throw;
            half = halveImage(data, w, h, format, d.srgb); data = half.data(); w = std::max(w / 2, 1u); h = std::max(h / 2, 1u); if (mips > 1) mips--; shrunk_++; g.note("Not enough GPU memory: textures were reduced in size to fit");
        }
    }
    static std::atomic<uint64_t> pictures{0}; if (id != ~0u) removeImage(id);
    ImageRes r{true, im, ~0u, depth > 1, (uint64_t)w * h * depth * bpp[format], gray, ++pictures}; try { r.slot = depth > 1 ? g.addTexture3D(im) : g.addTexture(im); } catch (...) { g.destroy(im); throw; }
    // the public id is the bindless slot; 3D grids live in their own table, tagged with the top bit
    const uint32_t key = r.slot | (r.is3D ? 0x80000000u : 0); const size_t at = r.is3D ? kMaxTextures + r.slot : r.slot;
    if (images_.size() <= at) images_.resize(at + 1);
    images_[at] = r; if (r.is3D) instDirty_ = true; lightDirty_ = pixelsDirty_ = true; version++, look++, repainted++; return key;
}
void Scene::removeImage(uint32_t id) {
    const size_t at = id & 0x80000000u ? kMaxTextures + (id & 0x7fffffffu) : id; if (at >= images_.size() || !images_[at].alive) throw Error(Err::BadArgument, "unknown image id");
    g.removeTexture(images_[at].slot, images_[at].is3D); g.destroy(images_[at].img); images_[at] = {}; lightDirty_ = true; version++, look++, repainted++;
}

uint32_t Scene::setMaterial(const tbMaterialDesc& d, uint32_t id) {
    if (id == ~0u) { id = (uint32_t)matRes_.size(); matRes_.emplace_back(); } else if (id >= matRes_.size()) throw Error(Err::BadArgument, "unknown material id");
    if (d.codeWords && !d.code) throw Error(Err::BadArgument, "material without code");
    matRes_[id].code.assign(d.code, d.code + d.codeWords); matRes_[id].d = d; matRes_[id].d.code = nullptr; matRes_[id].stamp = version + 1;
    matRes_[id].d = normalized(matRes_[id].d); matRes_[id].reach = reachOf(matRes_[id].code.data(), (uint32_t)matRes_[id].code.size(), matRes_[id].d);
    matDirty_ = instDirty_ = worldDirty_ = true; version++, look++, repainted++; return id;
}

static Affine aff(const float* m) { return {{m[0], m[1], m[2], m[3]}, {m[4], m[5], m[6], m[7]}, {m[8], m[9], m[10], m[11]}}; }
static float det3(const Affine& a) { return a.r0.x * (a.r1.y * a.r2.z - a.r1.z * a.r2.y) - a.r0.y * (a.r1.x * a.r2.z - a.r1.z * a.r2.x) + a.r0.z * (a.r1.x * a.r2.y - a.r1.y * a.r2.x); }
Affine inverse(const Affine& a) {
    const Affine none{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}; double d = det3(a);
    if (!(std::fabs(d) > 1e-30) || !std::isfinite(d)) { d = a.r0.x * ((double)a.r1.y * a.r2.z - (double)a.r1.z * a.r2.y) - a.r0.y * ((double)a.r1.x * a.r2.z - (double)a.r1.z * a.r2.x) + a.r0.z * ((double)a.r1.x * a.r2.y - (double)a.r1.y * a.r2.x); if (!(std::fabs(d) > 0) || !std::isfinite(d)) return none; } // very small or large: a float cannot hold the product of three lengths
    const double i = 1 / d; Affine r;
    r.r0 = {float((a.r1.y * a.r2.z - a.r1.z * a.r2.y) * i), float((a.r0.z * a.r2.y - a.r0.y * a.r2.z) * i), float((a.r0.y * a.r1.z - a.r0.z * a.r1.y) * i), 0};
    r.r1 = {float((a.r1.z * a.r2.x - a.r1.x * a.r2.z) * i), float((a.r0.x * a.r2.z - a.r0.z * a.r2.x) * i), float((a.r0.z * a.r1.x - a.r0.x * a.r1.z) * i), 0};
    r.r2 = {float((a.r1.x * a.r2.y - a.r1.y * a.r2.x) * i), float((a.r0.y * a.r2.x - a.r0.x * a.r2.y) * i), float((a.r0.x * a.r1.y - a.r0.y * a.r1.x) * i), 0};
    for (vec4* v : {&r.r0, &r.r1, &r.r2}) { v->w = -(v->x * a.r0.w + v->y * a.r1.w + v->z * a.r2.w); if (!usable(v->x) || !usable(v->y) || !usable(v->z)) return none; }
    return r;
}

// All but mesh, materials and what follows from those
static void take(const tbInstance& s, Instance& d) {
    d.toWorld = tame(aff(s.matrix)); auto other = [&](const float* m) { return std::memcmp(m, s.matrix, 48) ? tame(aff(m)) : d.toWorld; }; d.toWorldNext = other(s.matrixNext); d.toWorldPrev = other(s.matrixPrev); d.toObject = inverse(d.toWorld);
    d.flags = (s.flags & (INST_SHADOW_CATCHER | INST_HOLDOUT | INST_IS_INSTANCE)) | (det3(d.toWorld) < 0 ? INST_NEGATIVE_SCALE : 0);
    d.objectIndex = s.objectIndex; d.mask = s.mask & 127; std::memcpy(&d.random, &s.random, 4); d.passObject = s.passObject; d.lightTriBase = ~0u;
    std::memcpy(&d.color, s.color, 16); std::memcpy(&d.duplOrco, s.duplOrco, 12); d.duplUVx = s.duplUV[0]; d.duplUVy = s.duplUV[1]; std::memcpy(&d.objLoc, s.objLoc, 12);
    std::memcpy(&d.particleLoc, s.particleLoc, 12); d.particleAge = s.particleAge; std::memcpy(&d.particleVel, s.particleVel, 12); d.particleLifetime = s.particleLifetime; std::memcpy(&d.particleAngVel, s.particleAngVel, 12); d.particleSize = s.particleSize;
    d.particleIndex = s.particleIndex; d.particleRandom = s.particleRandom; d.cryptoObject = s.cryptoObject; d.cryptoAsset = s.cryptoAsset; d.lightGroup = s.lightGroup; d.terminatorOffset = s.terminatorOffset; d.volumeMat = ~0u; d.linkSets = (s.receiverSet & 31) | (s.blockerSet & 31) << 8;
}
void Scene::setInstances(const tbInstance* in, uint32_t n, uint32_t stride, const uint32_t* mt, uint32_t nm) {
    if (n && stride != sizeof(tbInstance)) throw Error(Err::BadArgument, "instance stride mismatch");
    for (uint32_t i = 0; i < n; i++) {
        const tbInstance& s = in[i]; if (s.mesh >= meshes.size() || !meshes[s.mesh].alive) throw Error(Err::BadArgument, "instance " + std::to_string(i) + " uses an unknown mesh");
        if ((uint64_t)s.materialOffset + s.materialCount > nm || !s.materialCount) throw Error(Err::BadArgument, "instance " + std::to_string(i) + " has bad material slots");
    }
    for (uint32_t i = 0; i < nm; i++) if (mt[i] >= matRes_.size()) throw Error(Err::BadArgument, "material table uses an unknown material");
    if (n != insts.size()) emStamps_.clear();
    std::vector<uint32_t> table(mt, mt + nm); insts.resize(n);
    parallel(n, [&](size_t i, size_t e) { for (; i < e; i++) { take(in[i], insts[i]); insts[i].mesh = in[i].mesh; insts[i].materialBase = in[i].materialOffset; } });
    for (uint32_t i = 0; i < n; i++) if (const uint32_t need = (uint32_t)meshes[in[i].mesh].slotUsed.size(), cnt = in[i].materialCount; need > cnt) { // a mesh can use more slots than the object provides: expand the table so every slot resolves
        const uint32_t base = in[i].materialOffset; insts[i].materialBase = (uint32_t)table.size(); for (uint32_t k = 0; k < need; k++) table.push_back(mt[base + std::min(k, cnt - 1)]); // Blender clamps to the last slot
    }
    matTable_ = std::move(table); instDirty_ = true; version++;
}
void Scene::setInstancesAt(const uint32_t* rows, const tbInstance* in, uint32_t n, uint32_t stride) {
    if (n && stride != sizeof(tbInstance)) throw Error(Err::BadArgument, "instance stride mismatch");
    for (uint32_t k = 0; k < n; k++) {
        if (rows[k] >= insts.size() || (k && rows[k] <= rows[k - 1])) throw Error(Err::BadArgument, "rows of instances are not in order or out of range");
        if (in[k].mesh != insts[rows[k]].mesh) throw Error(Err::BadArgument, "instance " + std::to_string(rows[k]) + " has another mesh");
    }
    for (uint32_t k = 0; k < n; k++) {
        constexpr uint32_t made = INST_HAS_ALPHA | INST_HAS_EMISSION | INST_HAS_VOLUME | INST_HAS_REFRACT | INST_VOLUME_ONLY; Instance d{}, &o = insts[rows[k]]; const MeshRes& m = meshes[o.mesh]; auto still = [](const Instance& i) { return !std::memcmp(&i.toWorld, &i.toWorldNext, sizeof(Affine)); };
        take(in[k], d); d.mesh = o.mesh; d.materialBase = o.materialBase; d.lightTriBase = o.lightTriBase; d.volumeMat = o.volumeMat; d.flags |= o.flags & made; const bool there = std::memcmp(&d.toWorld, &o.toWorld, sizeof(Affine)) != 0;
        // What more follows from it than bounds and places takes the whole way: motion blur, other draw lists, media, displacement (which may look at the place)
        instDirty_ |= !still(d) || !still(o) || ((d.mask ^ o.mask) & (RAY_CAMERA | RAY_SHADOW)) || ((d.flags ^ o.flags) & INST_SHADOW_CATCHER) || (there && (o.flags & INST_HAS_VOLUME)) || (there && seen(d.toObject) != seen(o.toObject)) || (m.displaceKey && (there || d.objectIndex != o.objectIndex));
        if (o.flags & INST_HAS_EMISSION) lightDirty_ = true; // its light may come from elsewhere, or depend on what the object says
        if (there || d.mask != o.mask || d.flags != o.flags || d.objectIndex != o.objectIndex) moved_.push_back(rows[k]);
        touched_.push_back(rows[k]); o = d;
    }
    version++;
}

void Scene::setLights(const tbLight* in, uint32_t n, uint32_t stride) {
    if (n && stride != sizeof(tbLight)) throw Error(Err::BadArgument, "light stride mismatch");
    // Re-submitting an identical lamp list is common on animation frames.
    // The derived GPU lights can change at commit, so compare the original input.
    if (n == lampInputs_.size() && (!n || !std::memcmp(lampInputs_.data(), in, size_t(n) * sizeof(tbLight)))) return;
    std::vector<tbLight> next(n);
    if (n) std::memcpy(next.data(), in, size_t(n) * sizeof(tbLight));
    emStamps_.clear();
    lights.clear(); portals.clear();
    const float pi = 3.14159265358979f;
    for (uint32_t i = 0; i < n; i++) {
        tbLight s = in[i]; Light d{}; const Affine m = aff(s.matrix); bool ok = true; for (float x : s.matrix) ok &= usable(x); if (!ok) continue; // a lamp at no place gives no light
        for (float* x : {&s.radius, &s.sizeX, &s.sizeY, &s.spotSize, &s.spotBlend, &s.spread, &s.angle}) if (!usable(*x)) *x = 0;
        auto col = [&](int k) { return vec3{(&m.r0.x)[k], (&m.r1.x)[k], (&m.r2.x)[k]}; };
        auto len = [](vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); };
        auto nrm = [&](vec3 v, vec3 f) { float l = len(v); return l > 1e-20f ? vec3{v.x / l, v.y / l, v.z / l} : f; };
        vec3 X = col(0), Y = col(1), Z = col(2); const float sx = len(X), sy = len(Y);
        d.pos = col(3); d.axisX = nrm(X, {1, 0, 0}); d.axisY = nrm(Y, {0, 1, 0}); vec3 z = nrm(Z, {0, 0, 1}); d.dir = {-z.x, -z.y, -z.z};
        d.type = s.type; d.pc = s.material; d.flags = s.flags; d.lightGroup = s.lightGroup; d.instance = s.mask; d.maxBounces = s.maxBounces; std::memcpy(&d.factors, s.factors, 16);
        float k = 1, skew = 1;
        if (s.type == 0 || s.type == 1) { // point, spot: radius is world units and ignores scale, as in Blender
            d.sizeX = d.sizeY = std::max(s.radius, 0.f); if (d.sizeX < 1e-4f) { d.sizeX = d.sizeY = 1e-4f; d.flags |= LIGHT_DELTA; }
            d.area = 4 * pi * d.sizeX * d.sizeX; k = 1 / (pi * d.area); // radiance of a sphere emitting `power`
            if (!s.normalize) k = 1 / pi;
            if (s.type == 1) { d.spotCos = std::cos(s.spotSize * 0.5f); d.spotSmooth = 1 / std::max((1 - d.spotCos) * s.spotBlend, 1e-6f); d.spread = s.spotSize * 0.5f;
                // the cone is scaled with the object, only ratios count: direction in lamp space = (d.X / sx, d.Y / sy, d.Z / sz); spread becomes the widest half angle (shadow map)
                const float sz = len(Z), kx = sz / std::max(sx, 1e-9f), ky = sz / std::max(sy, 1e-9f); if (sx > 1e-9f && sy > 1e-9f && sz > 1e-9f && (std::fabs(kx - 1) > 1e-4f || std::fabs(ky - 1) > 1e-4f)) {
                    d.axisX = {d.axisX.x * kx, d.axisX.y * kx, d.axisX.z * kx}; d.axisY = {d.axisY.x * ky, d.axisY.y * ky, d.axisY.z * ky}; d.spread = std::atan(std::tan(std::min(d.spread, 1.5607f)) / std::min(kx, ky));
                } }
        } else if (s.type == 2 || s.type == 3) {
            d.sizeX = std::max(std::fabs(s.sizeX * sx) * 0.5f, 1e-5f); d.sizeY = std::max(std::fabs(s.sizeY * sy) * 0.5f, 1e-5f);
            { // the plane normal, on the side of -Z, and the area of a parallelogram: the axes are skewed when a parent is scaled unevenly
                const vec3 a = d.axisX, b = d.axisY; vec3 c{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; skew = len(c); if (skew > 1e-5f) { const float f = (c.x * d.dir.x + c.y * d.dir.y + c.z * d.dir.z < 0 ? -1 : 1) / skew; d.dir = {c.x * f, c.y * f, c.z * f}; } else skew = 1e-5f;
            }
            d.area = (s.type == 2 ? 4.f : pi) * d.sizeX * d.sizeY * skew; k = 1 / (pi * d.area); if (!s.normalize) k = 1 / pi;
            d.spread = std::clamp(s.spread, 0.0f, pi); 
        } else {
            // sun: radiance over the cone; normalized by the projected disk area pi sin^2(h) (Cycles SunLight::area)
            const float h = std::clamp(s.angle * 0.5f, 0.f, pi * 0.5f), sh = std::sin(h * 0.5f); d.spread = h; d.sizeX = std::cos(h); d.sizeY = 2 * sh * sh; d.area = 2 * pi * d.sizeY; // area = solid angle ; sizeY = 1 - cos(h) without cancellation
            if (h < 1e-4f) { d.flags |= LIGHT_DELTA; d.area = 1; d.sizeX = 1; d.sizeY = 0; } else k = s.normalize ? 1 / (pi * std::sin(h) * std::sin(h)) : 1;
        }
        auto light = [&](float c) { const float x = c * s.power * k; return usable(x) ? x : std::isnan(x) ? 0.f : std::copysign(1e18f, x); }; d.radiance = {light(s.color[0]), light(s.color[1]), light(s.color[2])};
        { const uint32_t kind[4] = {RAY_DIFFUSE, RAY_GLOSSY, RAY_TRANSMIT, RAY_VOLUME}; for (int k = 0; k < 4; k++) if (!(d.instance & kind[k])) (&d.factors.x)[k] = 0; } // ray visibility, for light sampling
        if (s.receivers && s.receivers != ~0u) d.flags |= LIGHT_LINKED; if (s.blockers && s.blockers != ~0u) d.flags = (d.flags | LIGHT_SHADOW_LINKED) & ~LIGHT_MIS; // a path that hits the lamp cannot know which objects to ignore
        if ((s.flags & LIGHT_PORTAL) && (s.type == 2 || s.type == 3)) { d.radiance = {0, 0, 0}; d.pc = ~0u; d.gain = 1; if (portals.size() < 32) portals.push_back(d); continue; } // every sample of the sky looks at each of them; more portals only leave the later ones without samples of their own
        d.gain = (float)i; lights.push_back(d);
    }
    std::stable_partition(lights.begin(), lights.end(), [](const Light& l) { return l.type == LIGHT_SUN; }); sunCount = 0; for (auto& l : lights) sunCount += l.type == LIGHT_SUN;
    lightLinks_.clear(); for (auto& l : lights) { const tbLight& s = in[(size_t)l.gain]; lightLinks_.push_back(s.receivers ? s.receivers : ~0u); lightLinks_.push_back(s.blockers ? s.blockers : ~0u); l.gain = 1; }
    lampRadiance_.clear(); for (auto& l : lights) lampRadiance_.push_back(l.radiance);
    lampInputs_.swap(next); ++lampRevision;
    lightDirty_ = tlasDirty_ = true; version++;
}
void Scene::setWorld(const tbWorldDesc& d) { world = d; worldDirty_ = lightDirty_ = true; version++, look++, repainted++; }
void Scene::setCamera(const tbCameraDesc& d) {
    cam.toWorld = aff(d.matrix); cam.toWorldNext = aff(d.matrixNext); cam.toWorldPrev = aff(d.matrixPrev); camMover = std::memcmp(d.matrix, d.matrixNext, sizeof d.matrix) ? std::make_unique<Mover>(cam.toWorld, cam.toWorldNext) : nullptr; std::memcpy(&cam.frustum, d.frustum, 16); std::memcpy(&cam.frustumPrev, d.frustumPrev, 16);
    auto ok = [](float x, float other) { return std::isfinite(x) ? x : other; }; // a number that is none counts as not given
    cam.nearClip = std::clamp(ok(d.nearClip, 0), 1e-6f, 1e30f); cam.farClip = std::max(std::min(std::isnan(d.farClip) ? 1e30f : d.farClip, 1e37f), cam.nearClip * 1.001f); cam.focusDist = std::max(ok(d.focusDist, 1), 1e-4f); cam.lensRadius = std::clamp(ok(d.lensRadius, 0), 0.f, 1e15f);
    cam.bladeRot = ok(d.bladeRotation, 0); cam.apertureRatio = d.apertureRatio > 0 ? std::clamp(d.apertureRatio, 1e-3f, 1e6f) : 1; cam.blades = d.blades; cam.type = d.type;
    std::memcpy(&cam.pano, d.pano, 16); std::memcpy(&cam.pano2, d.pano2, 16); version++;
}

// Acceleration structures -----------------------------------------------------------------------------------------------
VkAccelerationStructureGeometryKHR Scene::blasGeometry(const MeshRes& m) {
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR; geo.flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR; auto& t = geo.geometry.triangles; t = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; t.vertexData.deviceAddress = m.rec.pos; t.vertexStride = 12; t.maxVertex = m.rec.vertCount - 1; t.indexType = VK_INDEX_TYPE_UINT32; t.indexData.deviceAddress = m.rec.idx; return geo;
}
static bool compactable(const MeshRes& m) { return !m.dynamic && !(m.rec.flags & MESH_HAS_MOTION); }
VkAccelerationStructureBuildGeometryInfoKHR Scene::blasInfo(const MeshRes& m, const VkAccelerationStructureGeometryKHR& geo) {
    VkAccelerationStructureBuildGeometryInfoKHR b{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR}; b.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; b.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; b.geometryCount = 1; b.pGeometries = &geo;
    b.flags = m.refit ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : !compactable(m) ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR; return b;
}
void Scene::buildBlases() {
    if (!g.caps.rayQuery) return;
    struct Job { MeshRes* m; VkAccelerationStructureGeometryKHR geo; VkAccelerationStructureBuildRangeInfoKHR range; VkAccelerationStructureBuildSizesInfoKHR sz; VkDeviceSize scratch; };
    std::vector<Job> jobs;
    for (auto& m : meshes) if (m.alive && m.blasDirty) {
        if (m.rec.flags & MESH_FIBRES) { buildFibreBlas(m, -1); continue; }
        freeBlas(m.blas); Job j{}; j.m = &m; j.geo = blasGeometry(m); j.range = {m.rec.triCount, 0, 0, 0}; jobs.push_back(j);
    }
    auto buildInfo = [&](Job& j) { return blasInfo(*j.m, j.geo); };
    const VkDeviceSize al = g.caps.scratchAlign;
    for (auto& j : jobs) { auto b = buildInfo(j); j.sz = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR}; const uint32_t n = j.range.primitiveCount; vkGetAccelerationStructureBuildSizesKHR(g.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, &n, &j.sz); j.scratch = (j.sz.buildScratchSize + al - 1) & ~(al - 1); j.m->scratch = j.m->refit ? (j.sz.updateScratchSize + al - 1) & ~(al - 1) : j.scratch; }
    VkDeviceSize cap = 256ull << 20; size_t i = 0;
    while (i < jobs.size()) { // batches bounded by scratch memory, and by triangles: no piece of work may keep the card for long (Graph::execute)
        size_t e = i; VkDeviceSize s = 0; uint64_t tris = 0; while (e < jobs.size() && (e == i || (s + jobs[e].scratch <= cap && e - i < 1024 && tris + jobs[e].range.primitiveCount <= 4u << 20))) tris += jobs[e].range.primitiveCount, s += jobs[e++].scratch;
        Buffer scratch; try { scratch = g.buffer(s + al, "BLAS scratch"); } catch (const Error& x) { if (x.code != Err::OutOfMemory || e - i < 2) throw; cap = s / 4; continue; } // smaller batches
        VkQueryPool qp = VK_NULL_HANDLE; const uint32_t cnt = uint32_t(e - i);
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR; qi.queryCount = cnt;
        try {
            VKC(vkCreateQueryPool(g.dev, &qi, nullptr, &qp));
            auto create = [&](Blas& b, VkDeviceSize size) { b.buf = g.buffer(size, "BLAS", Mem::Device, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR); VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; ci.buffer = b.buf.buf; ci.size = size; ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; VKC(vkCreateAccelerationStructureKHR(g.dev, &ci, nullptr, &b.as)); VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, b.as}; b.addr = vkGetAccelerationStructureDeviceAddressKHR(g.dev, &ai); };
            for (size_t k = i; k < e; k++) create(jobs[k].m->blas, jobs[k].sz.accelerationStructureSize);
            g.submit([&](VkCommandBuffer c) {
                Gpu::barrierAll(c); vkCmdResetQueryPool(c, qp, 0, cnt); VkDeviceAddress sa = (scratch.addr + al - 1) & ~(al - 1);
                std::vector<VkAccelerationStructureBuildGeometryInfoKHR> bi; std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ri; std::vector<VkAccelerationStructureKHR> as;
                for (size_t k = i; k < e; k++) { auto b = buildInfo(jobs[k]); b.dstAccelerationStructure = jobs[k].m->blas.as; b.scratchData.deviceAddress = sa; sa += jobs[k].scratch; bi.push_back(b); ri.push_back(&jobs[k].range); as.push_back(b.dstAccelerationStructure); }
                vkCmdBuildAccelerationStructuresKHR(c, cnt, bi.data(), ri.data()); Gpu::barrierAll(c);
                // only compactable structures may be queried; dynamic ones are skipped below
                for (uint32_t k = 0; k < cnt; k++) if (compactable(*jobs[i + k].m)) vkCmdWriteAccelerationStructuresPropertiesKHR(c, 1, &as[k], VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qp, k);
                Gpu::barrierAll(c);
            }, (std::to_string(cnt) + " acceleration structures, " + std::to_string(tris) + " triangles").c_str());
            std::vector<std::pair<MeshRes*, Blas>> swap;
            for (uint32_t k = 0; k < cnt; k++) { MeshRes* m = jobs[i + k].m; m->blasDirty = false; if (!compactable(*m)) continue; VkDeviceSize cs = 0; if (vkGetQueryPoolResults(g.dev, qp, k, 1, 8, &cs, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS && cs && cs < m->blas.buf.size * 9 / 10) { Blas nb; try { create(nb, cs); } catch (const Error&) { freeBlas(nb); continue; } /* no room for the copy: the uncompacted one works too */ swap.emplace_back(m, nb); } }
            try { if (!swap.empty()) g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); for (auto& w : swap) { VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, nullptr, w.first->blas.as, w.second.as, VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR}; vkCmdCopyAccelerationStructureKHR(c, &ci); } Gpu::barrierAll(c); }); } catch (...) { for (auto& w : swap) freeBlas(w.second); throw; }
            for (auto& w : swap) { freeBlas(w.first->blas); w.first->blas = w.second; }
        } catch (...) { if (qp) vkDestroyQueryPool(g.dev, qp, nullptr); g.destroy(scratch); throw; }
        vkDestroyQueryPool(g.dev, qp, nullptr); g.destroy(scratch); i = e;
    }
}

void Scene::lightShapeBlases() { // unit quad [-1,1]^2 for area lights, unit AABB for sphere lights
    if (!g.caps.rayQuery || sphereBlas_.as) return; Buffer sc; auto clean = [&] { g.destroy(sc); freeBlas(quadBlas_); freeBlas(sphereBlas_); g.destroy(quadGeo_); g.destroy(sphereGeo_); };
    try {
    const float q[18] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0}; const VkAabbPositionsKHR box{-1, -1, -1, 1, 1, 1};
    quadGeo_ = g.uploadBytes(q, sizeof q, "light quad", VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR); sphereGeo_ = g.uploadBytes(&box, sizeof box, "light sphere", VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
    for (int s = 0; s < 2; s++) {
        VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; VkAccelerationStructureBuildRangeInfoKHR rg{s ? 1u : 2u, 0, 0, 0};
        if (!s) { geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR; auto& t = geo.geometry.triangles; t = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR}; t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; t.vertexData.deviceAddress = quadGeo_.addr; t.vertexStride = 12; t.maxVertex = 5; t.indexType = VK_INDEX_TYPE_NONE_KHR; }
        else { geo.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR; geo.geometry.aabbs = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR}; geo.geometry.aabbs.data.deviceAddress = sphereGeo_.addr; geo.geometry.aabbs.stride = sizeof box; }
        VkAccelerationStructureBuildGeometryInfoKHR b{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR}; b.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; b.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; b.geometryCount = 1; b.pGeometries = &geo;
        VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR}; vkGetAccelerationStructureBuildSizesKHR(g.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, &rg.primitiveCount, &sz);
        Blas& bl = s ? sphereBlas_ : quadBlas_; bl.buf = g.buffer(sz.accelerationStructureSize, "light BLAS", Mem::Device, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
        VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; ci.buffer = bl.buf.buf; ci.size = sz.accelerationStructureSize; ci.type = b.type; VKC(vkCreateAccelerationStructureKHR(g.dev, &ci, nullptr, &bl.as));
        VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, bl.as}; bl.addr = vkGetAccelerationStructureDeviceAddressKHR(g.dev, &ai);
        const VkDeviceSize al = g.caps.scratchAlign; sc = g.buffer(sz.buildScratchSize + al, "scratch"); b.dstAccelerationStructure = bl.as; b.scratchData.deviceAddress = (sc.addr + al - 1) & ~(al - 1);
        const VkAccelerationStructureBuildRangeInfoKHR* pr = &rg; g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdBuildAccelerationStructuresKHR(c, 1, &b, &pr); Gpu::barrierAll(c); }); g.destroy(sc);
    }
    } catch (...) { clean(); throw; }
}

// A matrix without an inverse is not allowed in here
static void place(VkAccelerationStructureInstanceKHR& d, const Affine& a, bool there) { static const Affine unit{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; std::memcpy(&d.transform, there ? &a : &unit, 48); if (!there) { d.mask = 0; d.accelerationStructureReference = 0; } }
VkAccelerationStructureInstanceKHR Scene::tlasInstance(uint32_t i, const Affine* at) const {
    const auto& s = insts[i]; VkAccelerationStructureInstanceKHR d; std::memset(&d, 0, sizeof d); d.instanceCustomIndex = i & 0xffffffu;
    d.mask = s.flags & INST_VOLUME_ONLY ? 0 : s.mask & 127; d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR | (s.flags & (INST_HAS_ALPHA | (glassTint_ ? INST_HAS_REFRACT : 0)) ? VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR : VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR); d.accelerationStructureReference = meshes[s.mesh].blas.addr; if (meshes[s.mesh].lod) d.flags = (d.flags & ~VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR) | VK_GEOMETRY_INSTANCE_TRIANGLE_FRONT_COUNTERCLOCKWISE_BIT_KHR;
    if (at) place(d, *at, seen(inverse(*at))); else place(d, s.toWorld, seen(s.toObject)); return d;
}
void Scene::buildTlas(float time) {
    if (!g.caps.rayQuery) { if (hasMotion && poseTime_ != time) g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); recordPose(c, time); }); return; }
    if (!tlasDirty_ && (time == tlasTime_ || !hasMotion)) return;
    tlasDirty_ = true; // until it is built
    for (auto& m : meshes) if (hasMotion && m.alive && (m.rec.flags & MESH_FIBRES) && (m.rec.flags & MESH_HAS_MOTION) && m.blas.as) { tlasAll_ = true; buildFibreBlas(m, time); } // it may lie elsewhere afterwards
    const uint32_t n = (uint32_t)(insts.size() + lights.size()), cap = std::max(n, 1u);
    if (!bTlasInst || bTlasInst.size < cap * sizeof(VkAccelerationStructureInstanceKHR)) { tlasAll_ = true; g.destroy(bTlasInst); bTlasInst = g.buffer(cap * sizeof(VkAccelerationStructureInstanceKHR), "TLAS instances", Mem::Upload, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR); }
    constexpr size_t rec = sizeof(VkAccelerationStructureInstanceKHR); std::sort(tlasRows_.begin(), tlasRows_.end()); tlasRows_.erase(std::unique(tlasRows_.begin(), tlasRows_.end()), tlasRows_.end());
    const bool all = tlasAll_ || hasCatcher /* it takes the whole list */ || (tlasRows_.size() + moverIds_.size()) * 8 > insts.size(); const size_t from = all ? 0 : insts.size(); std::vector<VkAccelerationStructureInstanceKHR> v(cap - from); std::memset((void*)v.data(), 0, v.size() * rec);
    if (all) { parallel(insts.size(), [&](size_t i, size_t e) { for (; i < e; i++) v[i] = tlasInstance((uint32_t)i, nullptr); }, 8192); for (size_t k = 0; k < movers.size(); k++) { const Affine a = movers[k].at(time); v[moverIds_[k]] = tlasInstance(moverIds_[k], &a); } }
    else { for (uint32_t i : tlasRows_) { const auto d = tlasInstance(i, nullptr); g.write(bTlasInst, i * rec, &d, rec); } if (time != tlasTime_) for (size_t k = 0; k < movers.size(); k++) { const Affine a = movers[k].at(time); const auto d = tlasInstance(moverIds_[k], &a); g.write(bTlasInst, moverIds_[k] * rec, &d, rec); } }
    for (size_t i = 0; i < lights.size(); i++) { // light shapes answer on mask bit 7 only
        const auto& l = lights[i]; auto& d = v[insts.size() - from + i]; const bool area = l.type == LIGHT_RECT || l.type == LIGHT_ELLIPSE, ball = l.type == LIGHT_POINT || l.type == LIGHT_SPOT;
        const float s = l.sizeX; Affine a{{s, 0, 0, l.pos.x}, {0, s, 0, l.pos.y}, {0, 0, s, l.pos.z}};
        if (area) a = {{l.axisX.x * l.sizeX, l.axisY.x * l.sizeY, l.dir.x, l.pos.x}, {l.axisX.y * l.sizeX, l.axisY.y * l.sizeY, l.dir.y, l.pos.y}, {l.axisX.z * l.sizeX, l.axisY.z * l.sizeY, l.dir.z, l.pos.z}};
        d.instanceCustomIndex = (uint32_t)i; d.mask = (area || ball) && !(l.flags & LIGHT_DELTA) ? 128 : 0; d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR | VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR; d.accelerationStructureReference = area ? quadBlas_.addr : sphereBlas_.addr; a = tame(a); place(d, a, seen(inverse(a)));
    }
    g.write(bTlasInst, from * rec, v.data(), v.size() * rec);
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR}; geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR; geo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR}; geo.geometry.instances.data.deviceAddress = bTlasInst.addr;
    VkAccelerationStructureBuildGeometryInfoKHR b{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR}; b.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR; b.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; b.geometryCount = 1; b.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR}; vkGetAccelerationStructureBuildSizesKHR(g.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, &cap, &sz); const VkDeviceSize al = g.caps.scratchAlign;
    if (!tlas || !bTlas || bTlas.size < sz.accelerationStructureSize || tlasCap_ < cap) {
        if (tlas) vkDestroyAccelerationStructureKHR(g.dev, tlas, nullptr); tlas = VK_NULL_HANDLE; g.destroy(bTlas); bTlas = g.buffer(sz.accelerationStructureSize, "TLAS", Mem::Device, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
        VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR}; ci.buffer = bTlas.buf; ci.size = sz.accelerationStructureSize; ci.type = b.type; VKC(vkCreateAccelerationStructureKHR(g.dev, &ci, nullptr, &tlas)); VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, tlas}; tlasAddr = vkGetAccelerationStructureDeviceAddressKHR(g.dev, &ai); tlasCap_ = cap;
    }
    if (!bTlasScratch || bTlasScratch.size < sz.buildScratchSize + al) { g.destroy(bTlasScratch); bTlasScratch = g.buffer(sz.buildScratchSize + al, "TLAS scratch"); }
    b.dstAccelerationStructure = tlas; b.scratchData.deviceAddress = (bTlasScratch.addr + al - 1) & ~(al - 1); VkAccelerationStructureBuildRangeInfoKHR rg{n, 0, 0, 0}; const VkAccelerationStructureBuildRangeInfoKHR* pr = &rg;
    g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); if (hasMotion && poseTime_ != time) recordPose(c, time); vkCmdBuildAccelerationStructuresKHR(c, 1, &b, &pr); Gpu::barrierAll(c); });
    if (hasVolume && (all || time != tlasTime_)) buildVolumeTlas(time); // else no medium went elsewhere
    if (hasCatcher) buildCatcherTlas(std::move(v), n); tlasDirty_ = tlasAll_ = false; tlasRows_.clear(); tlasTime_ = time;
}

// Follows a program from an entry: an instruction is counted when it can run. Jumps only go forward: OP_JZERO over a part, OP_COARSE over the full program to its simpler twin.
static void follow(const uint32_t* code, uint32_t words, uint32_t pc, uint32_t* ops) {
    static const uint32_t closure[] = {TB_CL_WORDS}; std::vector<uint32_t> open{pc}; std::vector<bool> seen(words);
    auto all = [&] { for (int k = 0; k < 4; k++) ops[k] = ~0u; }; // not a program of our compiler: everything
    while (!open.empty()) {
        uint32_t ip = open.back(); open.pop_back();
        while (ip < words && !seen[ip]) {
            seen[ip] = true; const uint32_t w = code[ip], op = w & 255u; if (op > 127) return all(); ops[op >> 5] |= 1u << (op & 31u);
            if (op == OP_END) { if (w >> 24 == 5 && ip + 5 <= words) for (uint32_t k = 0; k < 4; k++) ops[k] |= code[ip + 1 + k]; break; } // behind the end: what the program could hold with other values (vm.py, Builder.could)
            const uint32_t n = op >= OP_CL_DIFFUSE && op <= OP_CL_METALLIC ? closure[op - OP_CL_DIFFUSE] : w >> 24; if (!n) return all();
            if ((op == OP_JZERO || op == OP_COARSE) && ip + 1 < words) open.push_back(ip + n + code[ip + 1]);
            ip += n;
        }
    }
}
Reach Scene::reachOf(const uint32_t* code, uint32_t words, const tbMaterialDesc& d) {
    Reach r; const uint32_t pc[4] = {d.pcSurface, d.pcAlpha, d.pcVolume, d.pcDisplace};
    for (int e = 0; e < 4; e++) if (pc[e] != ~0u) { if (code && words) follow(code, words, pc[e], r.ops[e]); else for (uint32_t& o : r.ops[e]) o = ~0u; }
    return r;
}
std::atomic<uint32_t> Scene::opsFloor[4]{};
// {registers, families, lobes, BSDF features, alpha programs exist, opcodes}: only of what the kernels of this kind run, so that a large opaque material does not size
// the per-thread register array of every ray, and a shader for smoke holds no nodes of surfaces.
std::vector<uint32_t> Scene::specOf(const std::vector<Program>& ms, Runs what) {
    std::vector<uint32_t> v{32, 0, 1, 0, 0, 0, 0, 0, 0}; const bool closures = what == Runs::Surface || what == Runs::Glass; if (closures) v[4] = 1;
    for (const Program& m : ms) {
        const tbMaterialDesc& d = *m.d; const uint32_t pc = what == Runs::Alpha ? d.pcAlpha : what == Runs::Volume ? d.pcVolume : what == Runs::Displace ? d.pcDisplace : d.pcSurface;
        if (what == Runs::Glass ? pc == ~0u || !(d.flags & (MAT_HAS_ALPHA | MAT_REFRACTS)) : what != Runs::Surface && pc == ~0u) continue;
        v[4] = 1; v[0] = std::max(v[0], d.registers ? (d.registers + 31) / 32 * 32 : 256u); const uint32_t f = d.registers ? d.families : ~0u; v[1] |= f & 0xffffu;
        if (closures) { v[2] = std::max(v[2], std::min(d.maxLobes, 12u)); v[3] |= (f >> 16) & BF_ALL; }
        for (int k = 0; k < 4; k++) v[5 + k] |= closures ? m.r->ops[0][k] | m.r->ops[1][k] : m.r->ops[what == Runs::Alpha ? 1 : what == Runs::Volume ? 2 : 3][k];
    }
    if (v[4]) for (int k = 0; k < 4; k++) v[5 + k] |= opsFloor[k];
    // NVIDIA's compiler keeps a register array of up to some 40 floats in registers and picks from it with comparisons: inside a ray's walk through transparent surfaces that
    // takes twice as long as an array in memory (Barbershop's closest hits: 237 ms with 32 registers, 123 with 48, 64 or 128). It decides so for small interpreters only
    if (what == Runs::Alpha && v[4]) v[0] = std::max(v[0], 64u);
    static const std::vector<uint32_t> at = [] { std::vector<uint32_t> r; if (const char* e = std::getenv("TAMBORA_SPEC")) for (const char* p = e; *p;) { char* q; r.push_back((uint32_t)std::strtoul(p, &q, 0)); p = *q ? q + 1 : q; } return r; }();
    if (at.size() >= 4) { v[0] = std::max(v[0], at[0]); v[1] |= at[1]; if (closures) { v[2] = std::max(v[2], at[2]); v[3] |= at[3]; } v[4] = 1; for (size_t k = 0; k < 4; k++) v[5 + k] |= at.size() >= 8 ? at[4 + k] : ~0u; } // measurements: TAMBORA_SPEC=registers,families,lobes,features[,opcodes x4] raises every specialisation to at least this
    return v;
}
std::vector<uint32_t> Scene::spec(Runs what, bool now) const {
    std::vector<uint32_t> v;
    if (now) { std::vector<Program> p; p.reserve(matRes_.size()); for (auto& m : matRes_) p.push_back({&m.d, &m.reach}); v = specOf(p, what); }
    else { v = specs_[(int)what]; if (v.empty()) v = specOf({}, what); for (int k = 0; k < 4; k++) if (v[4]) v[5 + k] |= opsFloor[k]; }
    if (what == Runs::Surface && !portals.empty()) v[3] |= BF_PORTALS; return v;
}
tbMaterialDesc Scene::normalized(tbMaterialDesc d) { // as setMaterial keeps a program
    const bool empty = d.pcSurface == ~0u && d.pcAlpha == ~0u && d.pcVolume == ~0u && d.pcDisplace == ~0u; // a lamp whose nodes do nothing: its 0 registers do not mean "unknown", which asks for 256 registers and all nodes
    if (empty) { d.registers = 1; d.families = VF_FEATURES_KNOWN; }
    else if (!(d.families & VF_FEATURES_KNOWN)) d.families |= (BF_ALL << 16) | VF_GENERAL_NOISE; // legacy feature masks, expanded per material before mixing with newer programs
    return d;
}
void Scene::runCompute(const std::string& sh, const void* push, size_t bytes, uint32_t x, uint32_t y, uint32_t z) {
    static const std::set<std::string> vm = {"displace.comp", "emissive.comp", "emissive.comp:LANES", "bake_world.comp", "lamp_gain.comp"}; // the kernels that run material programs (lib/spec.glsl)
    const auto sp = sh == "displace.comp" ? spec(Runs::Displace) : sh == "vol_bounds.comp" ? spec(Runs::Volume) : vm.count(sh) ? spec(Runs::Surface) : std::vector<uint32_t>{}; std::string key = sh; for (uint32_t v : sp) key += "/" + std::to_string(v); VkPipeline p = pipes_[key];
    if (!p) { bool standIn = false; p = g.shaders->pick(PipeDesc::compute(sh, sp), &standIn); if (standIn) pipes_.erase(key); else pipes_[key] = p; } // a stand-in is not kept: the exact one next time
    g.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipeLayout, 0, 1, &g.set, 0, nullptr); vkCmdPushConstants(c, g.pipeLayout, VK_SHADER_STAGE_ALL, 0, (uint32_t)bytes, push); vkCmdDispatch(c, x, y, z); Gpu::barrierAll(c); }, sh.c_str());
}

// Where an instance is during the shutter time; the arc that a rotating corner draws leaves the boxes of both ends
void Scene::instanceBox(uint32_t id) {
    const Instance& i = insts[id]; const MeshRes& m = meshes[i.mesh]; float* o = &box_[id * 6ull]; for (int k = 0; k < 3; k++) { o[k] = std::numeric_limits<float>::max(); o[3 + k] = -o[k]; }
    auto grow = [&](const Affine& X) { for (int c = 0; c < 8; c++) { const float p[3] = {c & 1 ? m.hi[0] : m.lo[0], c & 2 ? m.hi[1] : m.lo[1], c & 4 ? m.hi[2] : m.lo[2]}; const vec4* r = &X.r0; for (int k = 0; k < 3; k++) { const float w = r[k].x * p[0] + r[k].y * p[1] + r[k].z * p[2] + r[k].w; if (std::isfinite(w)) { o[k] = std::min(o[k], w); o[3 + k] = std::max(o[3 + k], w); } } } };
    if (!std::memcmp(&i.toWorld, &i.toWorldNext, sizeof(Affine))) { if (seen(i.toObject)) grow(i.toWorld); } else { const Mover mv(i.toWorld, i.toWorldNext); for (int k = 0; k <= 8; k++) grow(mv.at(k / 8.0)); }
}
void Scene::bounds() {
    for (int k = 0; k < 3; k++) { lo[k] = std::numeric_limits<float>::max(); hi[k] = -lo[k]; } const float* o = box_.data();
    for (size_t i = 0; i < insts.size(); i++, o += 6) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], o[k]); hi[k] = std::max(hi[k], o[3 + k]); }
    if (!(lo[0] <= hi[0])) for (int k = 0; k < 3; k++) { lo[k] = -1; hi[k] = 1; } // nothing to see
}
// Raster passes cull instances against a view with these
void Scene::entryBox(size_t e) {
    const Instance& i = insts[remap[e]]; const MeshRes& m = meshes[i.mesh]; float* o = &remapBox[e * 28]; if (!(m.lo[0] <= m.hi[0] && m.lo[1] <= m.hi[1] && m.lo[2] <= m.hi[2])) { std::fill(o, o + 28, std::numeric_limits<float>::quiet_NaN()); return; }
    auto corner = [&](const Affine& X, int c, float* w) { const float p[3] = {c & 1 ? m.hi[0] : m.lo[0], c & 2 ? m.hi[1] : m.lo[1], c & 4 ? m.hi[2] : m.lo[2]}; const vec4* r = &X.r0; for (int k = 0; k < 3; k++) w[k] = r[k].x * p[0] + r[k].y * p[1] + r[k].z * p[2] + r[k].w; };
    auto ball = [&] { float m3[3] = {}, r2 = 0; for (int c = 0; c < 8; c++) for (int k = 0; k < 3; k++) m3[k] += o[3 * c + k] / 8; for (int c = 0; c < 8; c++) { float d = 0; for (int k = 0; k < 3; k++) d += (o[3 * c + k] - m3[k]) * (o[3 * c + k] - m3[k]); r2 = std::max(r2, d); } for (int k = 0; k < 3; k++) o[24 + k] = m3[k]; o[27] = std::sqrt(r2) * 1.0001f; };
    if (!std::memcmp(&i.toWorld, &i.toWorldNext, sizeof(Affine))) { for (int c = 0; c < 8; c++) corner(i.toWorld, c, o + 3 * c); ball(); return; }
    float a[3], b[3]; for (int k = 0; k < 3; k++) { a[k] = std::numeric_limits<float>::max(); b[k] = -a[k]; } const Mover mv(i.toWorld, i.toWorldNext); // a moving instance: the box around its arc
    for (int s = 0; s <= 8; s++) { const Affine X = mv.at(s / 8.0); for (int c = 0; c < 8; c++) { float w[3]; corner(X, c, w); for (int k = 0; k < 3; k++) { a[k] = std::min(a[k], w[k]); b[k] = std::max(b[k], w[k]); } } }
    for (int c = 0; c < 8; c++) for (int k = 0; k < 3; k++) o[3 * c + k] = c >> k & 1 ? b[k] : a[k]; ball();
}
// The place of an instance, its mesh, materials and flags as a number; `placed` is the sum of these, so that one can be exchanged
static uint64_t mark(uint64_t row, const Instance& i) {
    uint64_t h = 14695981039346656037ull ^ row * 0x9e3779b97f4a7c15ull; auto mix = [&](const void* p, size_t n) { for (size_t k = 0; k < n; k += 8) { uint64_t v; std::memcpy(&v, (const char*)p + k, 8); h = (h ^ v) * 1099511628211ull; h ^= h >> 32; } };
    mix(&i.toWorld, sizeof i.toWorld); mix(&i.mesh, 16); h = (h ^ h >> 30) * 0xbf58476d1ce4e5b9ull; h = (h ^ h >> 27) * 0x94d049bb133111ebull; return h ^ h >> 31;
}
// After setInstancesAt, when nothing else came: the draw lists are the same, only some of what stands in them is elsewhere
void Scene::commitMoved() {
    auto once = [](std::vector<uint32_t>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }; once(touched_); once(moved_);
    if (!moved_.empty()) {
        if (entryFirst_.size() != insts.size() + 1) { std::vector<uint32_t> at(insts.size() + 1), e; for (auto& L : lists) for (auto& d : L.draws) for (uint32_t k = 0; k < d.count; k++) at[remap[d.first + k]]++; uint32_t sum = 0; for (auto& x : at) { const uint32_t c = x; x = sum; sum += c; }
            e.resize(sum); auto to = at; for (auto& L : lists) for (auto& d : L.draws) for (uint32_t k = 0; k < d.count; k++) e[to[remap[d.first + k]]++] = d.first + k; entry_ = std::move(e); entryFirst_ = std::move(at); }
        for (uint32_t i : moved_) { instanceBox(i); for (uint32_t k = entryFirst_[i]; k < entryFirst_[i + 1]; k++) entryBox(entry_[k]); const uint64_t h = mark(i, insts[i]); placed += h - mark_[i]; mark_[i] = h; }
        float was[6]; std::memcpy(was, lo, 12); std::memcpy(was + 3, hi, 12); bounds(); if (std::memcmp(was, lo, 12) || std::memcmp(was + 3, hi, 12)) { lightDirty_ = true; if (worldVol != ~0u) { listVolumes(); mediaDirty_ = true; } } // sun, sky and a medium that fills the scene go by its size
        tlasRows_.insert(tlasRows_.end(), moved_.begin(), moved_.end()); tlasDirty_ = true;
    }
    const uint32_t gap = hasMotion ? 0 : 8; // a few in between go along ; not with motion blur, whose table on the card is at another time (recordPose)
    for (size_t k = 0; k < touched_.size();) { const uint32_t a = touched_[k]; uint32_t b = a; for (; k < touched_.size() && touched_[k] <= b + gap; k++) b = touched_[k] + 1; up.write(bInst, a * sizeof(Instance), &insts[a], (b - a) * sizeof(Instance)); }
    touched_.clear(); moved_.clear();
}

void Scene::commit(const Buffer& luts) {
    auto t0 = std::chrono::steady_clock::now(); auto lap = [&](const char* n) { const auto t = std::chrono::steady_clock::now(); host(n, std::chrono::duration<double, std::milli>(t - t0).count()); t0 = t; }; // TAMBORA_TIMINGS prints these
    up.flush(); // a commit that failed may have left copies to the buffers written below
    g.dropImageStaging(); // the images of this scene are in: the buffer they went through is not kept over a render
    if (matDirty_) {
        std::vector<uint32_t> code; mats.clear(); code.reserve(1 << 16);
        for (auto& m : matRes_) { const uint32_t base = (uint32_t)code.size(); auto pc = [&](uint32_t p) { return p == ~0u ? ~0u : base + p; }; Material r{}; r.pcSurface = pc(m.d.pcSurface); r.pcAlpha = pc(m.d.pcAlpha); r.pcVolume = pc(m.d.pcVolume); r.pcDisplace = pc(m.d.pcDisplace); r.flags = m.d.flags; r.passIndex = m.d.passIndex; r.cryptoHash = m.d.cryptoHash; r.maxLobes = m.d.maxLobes; r.viewColor = {0.8f, 0.8f, 0.8f}; r.ior = m.d.ior; if (r.pcVolume == ~0u) r.flags &= ~(MAT_HAS_VOLUME | MAT_VOLUME_ONLY); else if (r.pcSurface == ~0u) r.flags |= MAT_VOLUME_ONLY; mats.push_back(r); code.insert(code.end(), m.code.begin(), m.code.end()); }
        for (Runs k : {Runs::Surface, Runs::Alpha, Runs::Glass, Runs::Volume, Runs::Displace}) { std::vector<Program> p; p.reserve(matRes_.size()); for (auto& m : matRes_) p.push_back({&m.d, &m.reach}); specs_[(int)k] = specOf(p, k); }
        // sort key of pt_sort: materials with similar programs get neighbouring keys; 0 and 1 are the world and lamps
        std::vector<uint32_t> o(mats.size()); for (uint32_t i = 0; i < o.size(); i++) o[i] = i; auto rank = [&](uint32_t i) { const auto& d = matRes_[i].d; return std::make_tuple(d.families, d.codeWords, i); }; std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return rank(a) < rank(b); });
        for (size_t k = 0; k < o.size(); k++) mats[o[k]].flags = (mats[o[k]].flags & ((1u << MAT_KEY_SHIFT) - 1)) | uint32_t(2 + (o.size() <= 254 ? k : k * 254 / o.size())) << MAT_KEY_SHIFT;
        if (code.empty()) code.push_back(0); if (mats.empty()) mats.push_back({~0u, ~0u, ~0u, ~0u});
        replace(bCode, code.data(), code.size() * 4, "material code"); codeHost = code; codeVersion++; replace(bMat, mats.data(), mats.size() * sizeof(Material), "materials");
    }
    lap("commit: material table"); if (updateFibreLod()) meshDirty_ = instDirty_ = true;
    if (attrDirty_ || !incrementalEmitters) emStamps_.clear();
    if (attrDirty_) commitInstanceAttributes(); // displacement programs may read Object attributes: the table must be on the GPU first
    if (meshDirty_ || instDirty_ || matDirty_ || pixelsDirty_) { up.flush(); displaceMeshes(luts); pixelsDirty_ = false; } lap("commit: displacement");
    auto meshTable = [&] { std::vector<gpu::Mesh> v; for (auto& m : meshes) v.push_back(m.rec); if (v.empty()) v.emplace_back(); replace(bMesh, v.data(), v.size() * sizeof(gpu::Mesh), "mesh table"); };
    if (meshDirty_) { static std::atomic<uint64_t> revisions{0}; for (auto& m : meshes) if (m.blasDirty || !m.revision) m.revision = ++revisions; up.flush(); prepareMotion(); buildBlases(); tlasDirty_ = true; } // the table follows below: changed meshes always come with instDirty_
    lightShapeBlases(); lap("commit: acceleration structures of meshes");
    if (instDirty_ || matDirty_) {
        const size_t ni = insts.size(); box_.resize(ni * 6); mark_.resize(ni); RawVec<uint32_t> fl(ni), kind(ni), mask(ni); std::vector<uint32_t> per(meshes.size() + 1); constexpr uint32_t kSss = 1u << 31, kBlur = 1u << 30; // compact copies of what the lists are sorted by
        parallel(ni, [&](size_t id, size_t end) { for (; id < end; id++) {
            Instance& i = insts[id]; const MeshRes& m = meshes[i.mesh]; i.flags &= ~(INST_HAS_ALPHA | INST_HAS_EMISSION | INST_HAS_VOLUME | INST_HAS_REFRACT | INST_VOLUME_ONLY); bool only = true, sss = false;
            for (uint32_t s = 0; s < m.slotUsed.size(); s++) if (m.slotUsed[s]) { const uint32_t f = mats[matTable_[i.materialBase + s]].flags; if (f & MAT_HAS_ALPHA) i.flags |= INST_HAS_ALPHA; if (f & MAT_REFRACTS) i.flags |= INST_HAS_REFRACT; sss |= (f & MAT_SSS) && !(m.rec.flags & MESH_FIBRES); if ((f & MAT_EMISSIVE) && !(f & MAT_NO_LIGHT_SAMPLING) && !(m.rec.flags & MESH_FIBRES)) i.flags |= INST_HAS_EMISSION; if (f & MAT_HAS_VOLUME) i.flags |= INST_HAS_VOLUME; only &= !!(f & MAT_VOLUME_ONLY); }
            if (only && (i.flags & INST_HAS_VOLUME)) i.flags |= INST_VOLUME_ONLY; // no surface at all: rays and raster skip it
            if (!seen(i.toObject)) i.flags &= ~INST_HAS_VOLUME; i.lightTriBase = ~0u; // without a way into the object every point would count as inside
            instanceBox((uint32_t)id); fl[id] = i.flags | (sss ? kSss : 0) | (std::memcmp(&i.toWorld, &i.toWorldNext, sizeof(Affine)) || (m.rec.flags & MESH_HAS_MOTION) ? kBlur : 0); kind[id] = i.mesh; mask[id] = i.mask;
        } }, 4096);
        uint32_t emTris = 0, any = 0; for (auto& m : meshes) m.sss = false; for (size_t i = 0; i < ni; i++) { any |= fl[i]; per[kind[i] + 1]++; if (fl[i] & kSss) meshes[kind[i]].sss = true; if (fl[i] & INST_HAS_EMISSION) { insts[i].lightTriBase = emTris; emTris += meshes[kind[i]].rec.triCount; } }
        hasSss = any & kSss; hasMotion = any & kBlur; anyEmissive = any & INST_HAS_EMISSION; hasAlpha = any & INST_HAS_ALPHA; hasRefract = any & INST_HAS_REFRACT; hasCatcher = any & INST_SHADOW_CATCHER; hasVolume = any & INST_HAS_VOLUME; bounds();
        findMovers();
        if (objectTlases() || meshDirty_) meshTable(); emTriCount = emTris; listVolumes(); if (matTable_.empty()) matTable_.push_back(0);
        for (size_t i = 0; i < ni; i++) if ((fl[i] & INST_HAS_VOLUME) && !(insts[i].flags & INST_HAS_VOLUME)) fl[i] &= ~INST_HAS_VOLUME; // listVolumes has a limit
        for (size_t k = 1; k < per.size(); k++) per[k] += per[k - 1]; RawVec<uint32_t> order(ni); for (uint32_t i = 0; i < ni; i++) order[per[kind[i]]++] = i; // by mesh
        remap.clear(); listVersion++; entryFirst_.clear();
        for (int L = 0; L < ListCount; L++) {
            DrawList& dl = lists[L]; dl.draws.clear(); dl.alpha.clear(); const uint32_t need = L == ListShadow || L == ListGlass ? RAY_SHADOW : RAY_CAMERA, test = INST_HAS_ALPHA | (L == ListCamera ? 0 : INST_HAS_REFRACT);
            if (((L == ListBack || L == ListGlass) && !hasRefract) || (L == ListVolume && !hasVolume)) continue;
            for (uint32_t i : order) if (L == ListVolume ? fl[i] & INST_HAS_VOLUME : (mask[i] & need) && !(fl[i] & INST_VOLUME_ONLY) && (L != ListGlass || ((fl[i] & INST_HAS_REFRACT) && !(meshes[kind[i]].rec.flags & MESH_FIBRES)))) {
                if (dl.draws.empty() || dl.draws.back().mesh != kind[i]) { dl.draws.push_back({kind[i], (uint32_t)remap.size(), 0}); dl.alpha.push_back(0); }
                remap.push_back(i); dl.draws.back().count++; dl.alpha.back() |= !!(fl[i] & test);
            }
        }
        remapBox.resize(remap.size() * 28); parallel(remap.size(), [&](size_t e, size_t end) { for (; e < end; e++) entryBox(e); }, 4096); std::atomic<uint64_t> sum{0}; parallel(ni, [&](size_t i, size_t end) { uint64_t s = 0; for (; i < end; i++) s += mark_[i] = mark(i, insts[i]); sum += s; }, 8192); placed = sum;
        if (remap.empty()) { remap.push_back(0); remapBox.assign(28, std::numeric_limits<float>::quiet_NaN()); }
        std::vector<gpu::Instance> one(1); replace(bInst, insts.empty() ? one.data() : insts.data(), std::max<size_t>(insts.size(), 1) * sizeof(gpu::Instance), "instances"); replace(bMatTable, matTable_.data(), matTable_.size() * 4, "material table"); replace(bRemap, remap.data(), remap.size() * 4, "instance remap"); tlasDirty_ = tlasAll_ = lightDirty_ = true; touched_.clear(); moved_.clear();
    } else if (!touched_.empty()) commitMoved();
    lap("commit: instances and draw lists"); if (attrDirty_) commitInstanceAttributes();
    mediaDirty_ |= matDirty_ || meshDirty_ || instDirty_ || worldDirty_; if (worldDirty_ && !matDirty_ && !instDirty_) listVolumes();
    up.flush(); lightDirty_ |= worldDirty_ |= matDirty_; meshDirty_ = instDirty_ = matDirty_ = false; // every flag falls only after its work is done, so a failed commit can be repeated
    lap("commit: attributes, uploads"); if (worldDirty_) { bakeWorld(luts); up.flush(); worldDirty_ = false; } lap("commit: world baked");
    if (lightDirty_ || (wantEmitters && !haveEmitters_)) { lightDirty_ = true; buildLights(luts); } lap("commit: lights");
    if (mediaDirty_) { bakeVolumes(luts); mediaDirty_ = false; }
    // rt_empos writes interpolated positions during motion blur.
    if (hasMotion) emStamps_.clear();
    up.flush(); lightDirty_ = false; lap("commit: volumes");
}

void Scene::fill(Frame& f) const {
    f.cam = cam; f.instances = bInst.addr; f.meshes = bMesh.addr; f.materials = bMat.addr; f.matTable = bMatTable.addr; f.code = bCode.addr; f.lights = bLight.addr; f.lightLinks = bLightLinks.addr; f.worldLightGroup = world.lightGroup; f.lightAlias = bAlias.addr; f.emTris = bEmTri.addr; f.emPos = hasMotion ? 0 : bEmPos.addr; f.envAlias = bEnvAlias.addr; f.tlas = tlasAddr;
    f.instanceCount = (uint32_t)insts.size(); f.lightCount = (uint32_t)lights.size(); f.portalCount = (uint32_t)portals.size(); f.emTriCount = emTriCount; f.sunCount = sunCount; f.aliasCount = aliasCount; f.envTex = envSlot; f.envW = envW; f.envH = envH; f.envPc = world.material < mats.size() ? mats[world.material].pcSurface : ~0u; f.worldVolumePc = world.material < mats.size() ? mats[world.material].pcVolume : ~0u;
    f.envAverage = {envAvg[0], envAvg[1], envAvg[2]}; f.envPickProb = envPick; for (int k = 0; k < 9; k++) f.envSH[k] = envSH[k]; f.envPre = bEnvPre.addr; f.volumes = bVol.addr; f.volumeGrids = bVolGrid.addr; f.vtlas = hasVolume ? vtlasAddr : 0; f.volumeCount = (uint32_t)vols.size(); f.worldVolume = worldVol;
    auto last = [](size_t n) { return n ? uint32_t(n - 1) : 0u; }; // every table holds at least one record, also of an empty scene
    f.instLast = last(insts.size()); f.meshLast = last(meshes.size()); f.matLast = last(mats.size()); f.matTableLast = last(matTable_.size()); f.codeLast = last(codeHost.size()); f.lightLast = last(lights.size() + portals.size()); f.emTriLast = last(emTriCount); f.volumeLast = last(vols.size()); f.gridLast = last(volGrids_.size()); f.checks = g.checks.addr;
    float r = 0; for (int k = 0; k < 3; k++) r += (hi[k] - lo[k]) * (hi[k] - lo[k]); r = std::sqrt(r) * 0.5f;
    if (attrCols_ && attrRows_ == insts.size() && bInstAttr_.addr && !attrDirty_) { f.instAttrs = bInstAttr_.addr; f.instAttrCols = attrCols_; } // never an address the GPU has not got yet
    f.sceneMin = {lo[0], lo[1], lo[2]}; f.sceneMax = {hi[0], hi[1], hi[2]}; f.sceneRadius = std::max(r, 1e-3f); f.rayEps = 1e-5f;
    f.flags = (hasAlpha ? FR_HAS_ALPHA : 0) | (hasMedia() ? FR_HAS_VOLUME : 0) | (envConst ? FR_ENV_CONST : 0) | (hasMotion || camMover ? FR_MOTION : 0) | (hasFibres ? FR_HAS_FIBRES : 0);
}


// Emissive objects as light sources of tier 0: a flat object becomes a rectangle, anything else a sphere of the same area
void Scene::groupEmitters(const RawVec<EmTri>& tris) {
    emCdf.resize(tris.size());
    for (uint32_t i = 0; i < tris.size();) {
        Emitter e; e.first = i; double A = 0, c[3] = {}, N[3] = {}, Na = 0, L[3] = {}; const uint32_t inst = tris[i].instance;
        for (; i < tris.size() && tris[i].instance == inst; i++) {
            const float* p = &emPos[9ull * i]; double u[3], v[3], n[3]; for (int k = 0; k < 3; k++) { u[k] = p[3 + k] - p[k]; v[k] = p[6 + k] - p[k]; } n[0] = u[1] * v[2] - u[2] * v[1]; n[1] = u[2] * v[0] - u[0] * v[2]; n[2] = u[0] * v[1] - u[1] * v[0];
            const double a2 = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); double a = a2 * 0.5; const double pw = std::isfinite(tris[i].power) ? std::max(0.f, tris[i].power) : 0.0; if (!(pw > 0) || !std::isfinite(a)) a = 0; e.power += pw; emCdf[i] = (float)e.power;
            if (a > 0) { const double s = n[0] * N[0] + n[1] * N[1] + n[2] * N[2] < 0 ? -0.5 : 0.5; A += a; Na += a; for (int k = 0; k < 3; k++) { N[k] += n[k] * s; c[k] += a * (p[k] + p[3 + k] + p[6 + k]) / 3; L[k] += a * (&tris[i].Le.x)[k]; } }
        }
        e.count = i - e.first; if (!(e.power > 0) || !(A > 0)) continue; for (int k = 0; k < 3; k++) { c[k] /= A; L[k] /= A; }
        Light& l = e.proxy; l.pc = ~0u; l.factors = {1, 1, 1, 1}; l.pos = {(float)c[0], (float)c[1], (float)c[2]}; l.spread = 3.14159274f; const double nl = std::sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
        if (nl > 0.98 * Na) { // flat: rectangle of the bounding extent along the longest triangle edge, radiance scaled to the covered part
            const double n[3] = {N[0] / nl, N[1] / nl, N[2] / nl}; double x[3] = {}, y[3] = {}, lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0, best = 1e300; uint32_t tried = 0; const uint32_t step = std::max(1u, e.count / 2048);
            for (uint32_t t = e.first; t < i && tried < 64; t++) for (int k = 0; k < 3; k++, tried++) { // tightest rectangle along any of the first edges
                const float* p = &emPos[9ull * t]; double d[3], dn = 0, dl = 0; for (int j = 0; j < 3; j++) { d[j] = p[3 * ((k + 1) % 3) + j] - p[3 * k + j]; dn += d[j] * n[j]; } for (int j = 0; j < 3; j++) { d[j] -= dn * n[j]; dl += d[j] * d[j]; } if (!(dl > 1e-30) || !std::isfinite(dl)) continue; dl = std::sqrt(dl); for (double& q : d) q /= dl;
                const double v[3] = {n[1] * d[2] - n[2] * d[1], n[2] * d[0] - n[0] * d[2], n[0] * d[1] - n[1] * d[0]}; double a0 = 1e300, a1 = -1e300, b0 = 1e300, b1 = -1e300;
                for (uint32_t u = e.first; u < i; u += step) for (int w = 0; w < 3; w++) { const float* q = &emPos[9ull * u + 3 * w]; double f = 0, g2 = 0; for (int j = 0; j < 3; j++) { f += (q[j] - c[j]) * d[j]; g2 += (q[j] - c[j]) * v[j]; } a0 = std::min(a0, f); a1 = std::max(a1, f); b0 = std::min(b0, g2); b1 = std::max(b1, g2); }
                const double ar = (a1 - a0) * (b1 - b0); if (ar < best * 0.999) { best = ar; for (int j = 0; j < 3; j++) { x[j] = d[j]; y[j] = v[j]; } lo0 = a0; hi0 = a1; lo1 = b0; hi1 = b1; }
            }
            l.type = LIGHT_RECT; l.sizeX = (float)std::max((hi0 - lo0) * 0.5, 1e-5); l.sizeY = (float)std::max((hi1 - lo1) * 0.5, 1e-5); l.axisX = {(float)x[0], (float)x[1], (float)x[2]}; l.axisY = {(float)y[0], (float)y[1], (float)y[2]}; l.dir = {(float)n[0], (float)n[1], (float)n[2]}; const double ca = (lo0 + hi0) * 0.5, cb = (lo1 + hi1) * 0.5; for (int k = 0; k < 3; k++) (&l.pos.x)[k] += float(x[k] * ca + y[k] * cb);
            l.area = 4 * l.sizeX * l.sizeY; const double fill = std::min(1.0, A / l.area); for (double& k : L) k *= fill;
        } else { l.type = LIGHT_POINT; l.sizeX = l.sizeY = (float)std::sqrt(A / (4 * 3.14159265358979)); l.axisX = {1, 0, 0}; l.axisY = {0, 1, 0}; l.dir = {0, 0, 1}; l.area = (float)A; }
        l.radiance = {(float)L[0], (float)L[1], (float)L[2]}; emitters.push_back(e);
    }
}

// Lamp programs: material ids become addresses, and the mean of each program goes into the radiance for choosing lamps
void Scene::uploadLights() {
    std::vector<Light> l = lights; for (auto& x : l) x.pc = x.pc < mats.size() ? mats[x.pc].pcSurface : ~0u; l.insert(l.end(), portals.begin(), portals.end()); if (l.empty()) { l.emplace_back(); l[0].pc = ~0u; } replace(bLight, l.data(), l.size() * sizeof(Light), "lights");
}
void Scene::lampGains(const Buffer& luts) {
    bool any = false; for (size_t i = 0; i < lights.size(); i++) { auto& l = lights[i]; l.radiance = lampRadiance_[i]; l.gain = 1; any |= l.pc < mats.size() && mats[l.pc].pcSurface != ~0u; }
    if (!any) return;
    uploadLights(); up.flush(); struct Push { uint64_t frame, out, pad[9]; uint32_t u[8]; } pu{}; Frame f{}; fill(f); f.luts = luts.addr; Buffer fb = g.uploadBytes(&f, sizeof f, "frame (lamps)"), out; std::vector<float> k(lights.size(), 1.f);
    try { out = g.buffer(4 * k.size(), "lamp gains"); pu.frame = fb.addr; pu.out = out.addr; runCompute("lamp_gain.comp", &pu, sizeof pu, ((uint32_t)k.size() + 63) / 64, 1, 1); g.read(out, 0, k.data(), 4 * k.size()); } catch (...) { g.destroy(fb); g.destroy(out); throw; } g.destroy(fb); g.destroy(out);
    for (size_t i = 0; i < k.size(); i++) if (k[i] > 0 && std::isfinite(k[i])) { auto& l = lights[i]; l.gain = k[i]; l.radiance = {l.radiance.x * l.gain, l.radiance.y * l.gain, l.radiance.z * l.gain}; }
}

// Light tables ----------------------------------------------------------------------------------------------------------
static bool sameBytes(const void* a, const void* b, size_t n) { std::atomic<bool> d{false}; parallel(n, [&](size_t i, size_t e) { if (std::memcmp((const char*)a + i, (const char*)b + i, e - i)) d = true; }, 4u << 20); return !d; }
void Scene::buildLights(const Buffer& luts) {
    const double pi = 3.14159265358979; float R = 0; for (int k = 0; k < 3; k++) R += (hi[k] - lo[k]) * (hi[k] - lo[k]); R = std::max(std::sqrt(R) * 0.5f, 1e-3f);
    auto lumv = [](const vec3& c) { return std::max(0.0, 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z); };
    auto t0 = std::chrono::steady_clock::now(); auto lap = [&](const char* n) { const auto t = std::chrono::steady_clock::now(); host(n, std::chrono::duration<double, std::milli>(t - t0).count()); t0 = t; };
    lampGains(luts); lap("lights: lamp gains"); RawVec<double> w;
    for (auto& l : lights) { // estimated flux
        double p = lumv(l.radiance) * l.area * pi;
        if (l.type == LIGHT_SUN) p = lumv(l.radiance) * l.area * pi * R * R;
        else if (l.type == LIGHT_SPOT) p *= std::max(0.02, (1.0 - l.spotCos) * 0.5);
        w.push_back(p);
    }
    RawVec<EmTri> tris; RawVec<float> power; bool same = false; emitters.clear(); emPos.clear(); emCdf.clear(); haveEmitters_ = false;
    // Consume the old stamps before doing any GPU work. An interrupted
    // commit must never reuse a partially overwritten light distribution.
    std::vector<EmStamp> before, after;
    before.swap(emStamps_);
    const bool cache = incrementalEmitters && !hasMotion && !camMover && !wantEmitters &&
                       emTriCount && 36ull * emTriCount <= (16ull << 20) &&
                       insts.size() <= 4096 && matTable_.size() <= 65536;
    if (!emTriCount) g.destroy(bEmPos);
    if (emTriCount) {
        struct Push { uint64_t frame, out, pad[9]; uint32_t u[8]; } pu{}; static_assert(sizeof(Push) == 120);
        std::vector<std::array<uint32_t, 3>> list; for (uint32_t i = 0; i < insts.size(); i++) if (insts[i].lightTriBase != ~0u) list.push_back({i, insts[i].lightTriBase, meshes[insts[i].mesh].rec.triCount});
        bool partial = cache && bEmTri && bEmPos && list == emList_ && before.size() == list.size() &&
                       emPower_.size() == emTriCount && emPaint_ == repainted && matTable_ == emMaterials_ &&
                       !std::memcmp(&emCamera_, &cam, sizeof cam);
        std::vector<std::array<uint32_t, 2>> ranges;
        if (cache) {
            after.reserve(list.size());
            for (const auto& row : list) {
                const auto& inst = insts[row[0]];
                const auto revision = meshes[inst.mesh].revision;
                const size_t slot = after.size();
                after.push_back({revision, inst});
                if (!partial || (before[slot].revision == revision &&
                    !std::memcmp(&before[slot].instance, &inst, sizeof inst))) continue;
                // Dispatch one contiguous range per run of changed emitters.
                if (!ranges.empty() && ranges.back()[0] + ranges.back()[1] == row[1])
                    ranges.back()[1] += row[2];
                else ranges.push_back({row[1], row[2]});
            }
            if (ranges.size() > 12) partial = false;
        }
        if (!partial) { ranges = {{0, emTriCount}}; g.destroy(bEmPos); }
        if (!bEmTri || list != emList_) { // else bEmTri holds this list already: emissive.comp rewrites only the emission of each triangle, the read below all of it
            emList_.clear(); tris.resize(emTriCount); // in the order of lightTriBase
            for (uint32_t i = 0; i < insts.size(); i++) if (const uint32_t b = insts[i].lightTriBase; b != ~0u) parallel(meshes[insts[i].mesh].rec.triCount, [&](size_t t, size_t e) { for (; t < e; t++) tris[b + t] = {i, (uint32_t)t, 0, 0, {0, 0, 0}, 0}; }, 1u << 16);
            lap("lights: emissive triangles listed"); replace(bEmTri, tris.data(), tris.size() * sizeof(EmTri), "emissive triangles"); up.flush(); emList_ = std::move(list); lap("lights: list uploaded");
        } else if (wantEmitters) tris.resize(emTriCount);
        Buffer fb, pb, pw;
        const uint32_t n = emTriCount, batch = 1u << 21; // bounded dispatches keep the watchdog happy
        const bool small = 36ull * n <= (16ull << 20); // with motion rt_empos.comp fills it for each sample
        try {
            if (partial) { std::swap(bEmPos, pb); power = emPower_; }
            else {
                if (small || wantEmitters) pb = g.buffer(36ull * n, "emissive positions");
                power.resize(n);
            }
            uint32_t evaluated = 0;
            if (!ranges.empty()) {
                Frame f{}; fill(f); f.luts = luts.addr;
                fb = g.uploadBytes(&f, sizeof f, "frame (lights)");
                pu.frame = fb.addr; pu.out = bEmTri.addr;
                pw = g.buffer(4ull * n, "emissive powers");
            }
            pu.pad[0] = pb.addr; pu.pad[1] = pw.addr;
            for (const auto& span : ranges) {
                const uint32_t end = span[0] + span[1];
                evaluated += span[1];
                for (uint32_t o = span[0]; o < end; ) {
                    pu.u[0] = o; pu.u[1] = std::min(batch, end - o);
                    const bool lanes = incrementalEmitters && pu.u[1] <= 65536;
                    const uint32_t groups = lanes ? (pu.u[1] + 1) / 2 : (pu.u[1] + 63) / 64;
                    runCompute(lanes ? "emissive.comp:LANES" : "emissive.comp", &pu, sizeof pu, groups, 1, 1);
                    o += pu.u[1];
                }
            }
            lap("lights: emission evaluated on the GPU");
            if (std::getenv("TAMBORA_TIMINGS"))
                std::fprintf(stderr, "[tambora][emitters] %u/%u triangles in %zu runs\n", evaluated, n, ranges.size());
            for (const auto& span : ranges)
                g.read(pw, 4ull * span[0], power.data() + span[0], 4ull * span[1]);
            if (wantEmitters) { emPos.resize(9ull * n); g.read(pb, 0, emPos.data(), emPos.size() * 4); }
            lap("lights: powers and positions read back");
        } catch (...) { g.destroy(fb); g.destroy(pb); g.destroy(pw); throw; }
        g.destroy(pw);
        // Reuse the exact world vertices from emissive.comp while static (fill() hands them out only then). Keep memory bounded
        // for large emissive meshes. A change of instance or mesh rebuilds this table.
        if (small) std::swap(bEmPos, pb);
        g.destroy(fb); g.destroy(pb);
        if (wantEmitters) { g.read(bEmTri, 0, tris.data(), tris.size() * sizeof(EmTri)); lap("lights: triangles read back");
            EmittersBefore& B = emBefore_; same = B.tris.size() == tris.size() && B.pos.size() == emPos.size() && sameBytes(B.tris.data(), tris.data(), tris.size() * sizeof(EmTri)) && sameBytes(B.pos.data(), emPos.data(), emPos.size() * 4);
            if (same) { emitters = std::move(B.emitters); emCdf = std::move(B.cdf); lap("lights: emitters as before"); } else { groupEmitters(tris); lap("lights: emitters grouped"); } } // grouping reads nothing but these two arrays host("lights: emissive triangles, thousands", n / 1e3);
    } else { if (!emList_.empty()) { emList_.clear(); g.destroy(bEmTri); } if (!bEmTri) { EmTri z{}; replace(bEmTri, &z, sizeof z, "emissive triangles"); } }
    const double env = std::max(0.0, 0.2126 * envAvg[0] + 0.7152 * envAvg[1] + 0.0722 * envAvg[2]) * pi * pi * R * R;
    emitPrograms = false; for (float p : power) emitPrograms |= std::signbit(p); for (auto& l : lights) emitPrograms |= l.pc != ~0u;
    std::vector<double> key(w.begin(), w.end()); for (auto& l : lights) key.push_back(l.type == LIGHT_SUN); key.push_back(env);
    if ((!wantEmitters || same) && bAlias && key == aliasKey_ && power.size() == emPower_.size() && !std::memcmp(power.data(), emPower_.data(), power.size() * 4)) { if (wantEmitters) emTris = std::move(tris); else emTris.clear(); haveEmitters_ = wantEmitters; lap("lights: table as before"); }
    else {
        aliasKey_.clear(); const size_t nt = power.size();
        { const size_t b = w.size(); w.resize(b + nt + 1); parallel(nt, [&](size_t i, size_t e) { for (; i < e; i++) w[b + i] = std::isfinite(power[i]) ? std::fabs(power[i]) : 0.0; }, 1u << 16); w.pop_back(); } if (wantEmitters) emTris = std::move(tris); else emTris.clear(); haveEmitters_ = wantEmitters; w.push_back(env);
        { // Flux alone starves lamps next to a sun or sky in large scenes: half of the probability follows flux, half is split evenly between the classes
            double c[3] = {0, 0, 0}; auto cls = [&](size_t i) { return i + 1 == w.size() ? 2 : i < lights.size() && lights[i].type == LIGHT_SUN ? 1 : 0; }; for (size_t i = 0; i < w.size(); i++) c[cls(i)] += w[i];
            const double tot = c[0] + c[1] + c[2]; const int n = (c[0] > 0) + (c[1] > 0) + (c[2] > 0); if (tot > 0) parallel(w.size(), [&](size_t i, size_t e) { for (; i < e; i++) if (w[i] > 0) { const double k = c[cls(i)]; w[i] = w[i] / k * (0.5 * k / tot + 0.5 / n); } }, 1u << 16);
        }
        lap("lights: weights"); double sum; auto a = buildAlias(w, sum); lap("lights: alias table"); aliasCount = (uint32_t)a.size(); envPick = sum > 0 ? float(w.back() / sum) : 0;
        if (a.empty()) a.push_back({0, 0, 0, 0});
        replace(bAlias, a.data(), a.size() * sizeof(AliasEntry), "light alias table"); aliasKey_ = std::move(key); emPower_ = std::move(power);
    }
    if (cache) {
        emCamera_ = cam; emPaint_ = repainted; emMaterials_ = matTable_;
        emStamps_.swap(after);
    }
    emBefore_ = {}; uploadLights(); std::vector<uint32_t> k = lightLinks_; if (k.empty()) k.resize(2, ~0u); replace(bLightLinks, k.data(), k.size() * 4, "light links");
}

static uint32_t mipCount(uint32_t w, uint32_t h) { uint32_t n = 1; while ((w | h) >> n) n++; return n; }

void Scene::bakeWorld(const Buffer& luts) {
    const bool prog = world.material < mats.size() && mats[world.material].pcSurface != ~0u;
    envConst = !prog; const uint32_t res = std::clamp(world.mapResolution ? world.mapResolution : 1024u, 64u, 2048u /* 2^23 texels: random numbers have 24 bits */), W = prog ? res * 2 : 4, H = prog ? res : 2;
    std::vector<vec4> px((size_t)W * H);
    if (prog) {
        struct Push { uint64_t frame, out, pad[9]; uint32_t u[8]; } pu{}; Buffer out = g.buffer((VkDeviceSize)W * H * 16, "world bake"), fb;
        try { Frame f{}; fill(f); f.envTex = ~0u; f.envW = W; f.envH = H; f.luts = luts.addr; fb = g.uploadBytes(&f, sizeof f, "frame (world)"); pu.frame = fb.addr; pu.out = out.addr; pu.u[0] = W; pu.u[1] = H; runCompute("bake_world.comp", &pu, sizeof pu, (W + 7) / 8, (H + 7) / 8, 1); g.read(out, 0, px.data(), px.size() * 16); }
        catch (...) { g.destroy(out); g.destroy(fb); throw; } g.destroy(out); g.destroy(fb);
    } else for (auto& p : px) p = {world.color[0] * world.strength, world.color[1] * world.strength, world.color[2] * world.strength, 1};
    RawVec<double> w(px.size()); double avg[3] = {0, 0, 0}, ws = 0;
    for (uint32_t y = 0; y < H; y++) { const double st = std::sin((y + 0.5) / H * 3.14159265358979); for (uint32_t x = 0; x < W; x++) { vec4& p = px[(size_t)y * W + x]; for (float* c : {&p.x, &p.y, &p.z}) if (!std::isfinite(*c) || *c < 0) *c = 0; w[(size_t)y * W + x] = (0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z) * st; avg[0] += p.x * st; avg[1] += p.y * st; avg[2] += p.z * st; ws += st; } }
    for (int k = 0; k < 3; k++) envAvg[k] = float(avg[k] / ws);
    { // irradiance / pi as real spherical harmonics (Ramamoorthi & Hanrahan 2001)
        double c[9][3] = {}, wt = 0; const double A[9] = {1, 2. / 3, 2. / 3, 2. / 3, .25, .25, .25, .25, .25};
        for (uint32_t y = 0; y < H; y++) { const double th = 3.14159265358979 * ((y + 0.5) / H - 0.5), st = std::cos(th); for (uint32_t x = 0; x < W; x++) { const double ph = -6.28318530717959 * ((x + 0.5) / W - 0.5), dx = st * std::cos(ph), dy = st * std::sin(ph), dz = std::sin(th), Y[9] = {.282095, .488603 * dy, .488603 * dz, .488603 * dx, 1.092548 * dx * dy, 1.092548 * dy * dz, .315392 * (3 * dz * dz - 1), 1.092548 * dx * dz, .546274 * (dx * dx - dy * dy)}; const vec4& p = px[(size_t)y * W + x]; for (int k = 0; k < 9; k++) { const double q = Y[k] * st; c[k][0] += p.x * q; c[k][1] += p.y * q; c[k][2] += p.z * q; } wt += st; } }
        for (int k = 0; k < 9; k++) { const double q = 4 * 3.14159265358979 / wt * A[k]; envSH[k] = {float(c[k][0] * q), float(c[k][1] * q), float(c[k][2] * q), 0}; }
        if (!prog) { for (auto& v : envSH) v = {0, 0, 0, 0}; envSH[0] = {envAvg[0] / .282095f, envAvg[1] / .282095f, envAvg[2] / .282095f, 0}; } // 4 x 2 texels are no quadrature: band 2 would get 0.5 of the constant
    }
    double sum; auto a = buildAlias(w, sum); if (a.empty()) a.assign(1, {1, 0, 0, 0}); envAlias = a;
    envRowCdf.assign(H + 1, 0); envColCdf.assign((size_t)(W + 1) * H, 0); { double rows = 0; for (uint32_t y = 0; y < H; y++) { double c = 0; float* q = &envColCdf[(size_t)(W + 1) * y]; for (uint32_t x = 0; x < W; x++) { c += w[(size_t)y * W + x]; q[x + 1] = (float)c; } if (c > 0) for (uint32_t x = 1; x <= W; x++) q[x] = float(q[x] / c); q[W] = 1; rows += c; envRowCdf[y + 1] = (float)rows; } if (rows > 0) for (auto& v : envRowCdf) v = float(v / rows); envRowCdf[H] = 1; }
    replace(bEnvAlias, a.data(), a.size() * sizeof(AliasEntry), "environment alias table"); up.flush();
    if (envImg && (envImg.w != W || envImg.h != H)) { g.removeTexture(envSlot, false); envSlot = ~0u; g.destroy(envImg); }
    if (!envImg) { envImg = g.image(W, H, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT, "environment", mipCount(W, H)); }
    g.writeImage(envImg, px.data(), px.size() * 16, 16, true); if (envSlot == ~0u) envSlot = g.addTexture(envImg); envW = W; envH = H; envPx = std::move(px);
    struct Push { uint64_t frame, out, pad[9]; uint32_t u[8]; } pu{}; if (!bEnvPre) bEnvPre = g.buffer(16ull * ENV_PRE_W * ENV_PRE_H * ENV_PRE_LEVELS, "prefiltered environment");
    Frame f{}; fill(f); f.luts = luts.addr; Buffer fb = g.uploadBytes(&f, sizeof f, "frame (prefilter)"); pu.frame = fb.addr; pu.out = bEnvPre.addr; pu.u[0] = envImg.mips; try { runCompute("env_prefilter.comp", &pu, sizeof pu, ENV_PRE_W / 8, ENV_PRE_H / 8, ENV_PRE_LEVELS); } catch (...) { g.destroy(fb); throw; } g.destroy(fb);
}

} // namespace tb
