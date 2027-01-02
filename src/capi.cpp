// C API boundary: converts exceptions to error codes. Nothing may throw past this file.
#include "context.h"
#include "core/hash.h"
#include "render/denoiser.h"
#include "scene/meshread.h"
#include "shared/vm_ops.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstring>

static thread_local std::string g_err;
template <class F> static tbResult guard(F&& f) {
    try { f(); g_err.clear(); return 0; }
    catch (const tb::Error& e) { g_err = e.what(); return (tbResult)e.code; }
    catch (const std::bad_alloc&) { g_err = "out of system memory"; return 2; }
    catch (const std::exception& e) { g_err = e.what(); return 1; }
    catch (...) { g_err = "unknown error"; return 1; }
}
template <class T> static void check(const T* d) {
    if (!d) throw tb::Error(tb::Err::BadArgument, "null descriptor");
    if (d->structSize != sizeof(T)) throw tb::Error(tb::Err::BadArgument, "descriptor size mismatch: caller and library versions differ");
}
// Same for calls on a context: passes queued before the error must not run later
template <class F> static tbResult guardC(tbContext* c, F&& f) { const tbResult r = guard(f); if (r && c) c->graph.drop(); return r; }
#define CTX if (!c) throw tb::Error(tb::Err::BadArgument, "null context")

extern "C" {
tbResult tbCreate(const tbCreateInfo* ci, tbContext** out) {
    return guard([&] {
        check(ci); *out = nullptr;
        tb::Gpu::Options o; o.validation = ci->validation || [] { const char* v = std::getenv("TAMBORA_VALIDATION"); return v && *v && *v != '0'; }(); // the variable: tests turn it on inside Blender
        o.forceNoRayTracing = ci->forceNoRayTracing; o.device = ci->device; o.cacheDir = ci->cacheDir ? ci->cacheDir : ""; o.card = ci->card ? ci->card : "";
        *out = new tbContext(o);
    });
}
void tbDestroy(tbContext* c) { guard([&] { delete c; }); }
tbResult tbCards(tbCard* out, uint32_t* count) {
    return guard([&] {
        if (!count || (*count && !out)) throw tb::Error(tb::Err::BadArgument, "null pointer");
        const uint32_t room = *count; *count = 0;
        const auto all = tb::Gpu::cards(); auto real = [](const tb::Gpu::Card& c) { return c.usable && c.props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU; }; const bool any = std::any_of(all.begin(), all.end(), real);
        for (const auto& c : all) if (any ? real(c) : c.usable) { // Vulkan in software is no card, unless there is nothing else
            if (*count < room) { tbCard& t = out[*count]; check(&t); t.rayQuery = c.rayQuery; t.vram = c.vram; std::snprintf(t.name, sizeof t.name, "%s", c.props.deviceName); std::snprintf(t.id, sizeof t.id, "%s", c.id.c_str()); }
            ++*count;
        }
    });
}
tbResult tbResetScene(tbContext* c) { return tbRecycleScene(c, nullptr, 0, nullptr, 0); }
tbResult tbRecycleScene(tbContext* c, uint32_t* meshes, uint32_t meshCount, uint32_t* images, uint32_t imageCount) {
    return guardC(c, [&] {
        CTX; if ((meshCount && !meshes) || (imageCount && !images)) throw tb::Error(tb::Err::BadArgument, "null id list");
        if (c->gpu.checkLost()) throw tb::Error(tb::Err::DeviceLost, "GPU device was lost earlier");
        auto fresh = std::make_unique<tbContext::RenderState>(c->gpu, c->graph, c->luts);
        c->graph.resetScene();
        c->gpu.notes.clear();
        fresh->renderer.takePipelines(c->state->renderer);
        fresh->scene.takePipelines(c->state->scene);
        if (meshCount || imageCount) {
            fresh->scene.takeAssets(c->state->scene, meshes, meshCount, images, imageCount);
            const auto kept = [](const uint32_t* ids, uint32_t n) { return std::any_of(ids, ids + n, [](uint32_t i) { return i != ~0u; }); };
            if (kept(meshes, meshCount) || kept(images, imageCount)) fresh->renderer.takeBuffers(c->state->renderer); // a scene that was never finished hands nothing on
        }
        c->state.swap(fresh);
    });
}
const char* tbLastError(void) { return g_err.c_str(); }
tbResult tbHashBuffers(uint32_t count, const void* const* data, const uint64_t* bytes, uint32_t groups, const uint32_t* first, uint8_t* out) {
    return guard([&] {
        if ((count && (!data || !bytes)) || !first || (groups && !out)) throw tb::Error(tb::Err::BadArgument, "null pointer");
        if (first[0] != 0 || first[groups] != count) throw tb::Error(tb::Err::BadArgument, "groups do not cover the buffers");
        for (uint32_t g = 0; g < groups; g++) if (first[g] > first[g + 1]) throw tb::Error(tb::Err::BadArgument, "groups out of order");
        constexpr uint64_t piece = 1u << 20; std::vector<size_t> at(count + 1, 0); // first piece of each buffer
        for (uint32_t i = 0; i < count; i++) { if (bytes[i] && !data[i]) throw tb::Error(tb::Err::BadArgument, "null buffer"); at[i + 1] = at[i] + (size_t)((bytes[i] + piece - 1) / piece); }
        std::vector<uint64_t> h(at[count]); std::vector<std::pair<uint32_t, uint64_t>> where(at[count]);
        for (uint32_t i = 0; i < count; i++) for (size_t k = at[i]; k < at[i + 1]; k++) where[k] = {i, (k - at[i]) * piece};
        tb::parallel(where.size(), [&](size_t a, size_t b) { for (size_t k = a; k < b; k++) { const auto [i, o] = where[k]; h[k] = tb::xxh64((const char*)data[i] + o, (size_t)std::min(piece, bytes[i] - o)); } }, 16);
        std::vector<uint64_t> seq;
        for (uint32_t g = 0; g < groups; g++) {
            seq.clear(); for (uint32_t i = first[g]; i < first[g + 1]; i++) { seq.push_back(bytes[i]); seq.insert(seq.end(), h.begin() + at[i], h.begin() + at[i + 1]); }
            const uint64_t k[2] = {tb::xxh64(seq.data(), seq.size() * 8, 0), tb::xxh64(seq.data(), seq.size() * 8, 0x9e3779b97f4a7c15ull)}; std::memcpy(out + 16 * (size_t)g, k, 16);
        }
    });
}
tbResult tbMeshIslands(const int32_t* edges, uint64_t edgeCount, uint32_t vertexCount, uint32_t* root) {
    return guard([&] {
        if ((edgeCount && !edges) || (vertexCount && !root)) throw tb::Error(tb::Err::BadArgument, "null pointer");
        std::vector<uint8_t> rank(vertexCount, 0); for (uint32_t v = 0; v < vertexCount; v++) root[v] = v;
        const auto find = [&](uint32_t v) { uint32_t r = v; while (root[r] != r) r = root[r]; while (root[v] != r) { const uint32_t n = root[v]; root[v] = r; v = n; } return r; };
        for (uint64_t i = 0; i < edgeCount; i++) {
            uint32_t a = (uint32_t)edges[2 * i], b = (uint32_t)edges[2 * i + 1]; if (a >= vertexCount || b >= vertexCount) throw tb::Error(tb::Err::BadArgument, "edge outside the mesh");
            a = find(a); b = find(b); if (a == b) continue; if (rank[a] < rank[b]) std::swap(a, b); root[b] = a; if (rank[a] == rank[b]) rank[a]++;
        }
        for (uint32_t v = 0; v < vertexCount; v++) root[v] = find(v);
    });
}
tbResult tbMeshPointiness(const float* positions, const float* normals, uint32_t vertexCount, const int32_t* edges, uint64_t edgeCount, float* out) {
    return guard([&] {
        if ((edgeCount && !edges) || (vertexCount && (!positions || !normals || !out))) throw tb::Error(tb::Err::BadArgument, "null pointer");
        const uint32_t none = ~0u; using D3 = std::array<double, 3>;
        // one number per place: a table of the places met, by the bits of the coordinates
        std::vector<uint32_t> at(vertexCount), first; first.reserve(vertexCount);
        size_t size = 64; while (size < 2 * (size_t)vertexCount) size *= 2;
        std::vector<uint32_t> slots(size, none);
        for (uint32_t v = 0; v < vertexCount; v++) {
            uint32_t k[3]; for (int c = 0; c < 3; c++) { const float f = positions[3 * (size_t)v + c] + 0.f; std::memcpy(&k[c], &f, 4); } // + 0: minus zero is the same place
            uint64_t h = (k[0] * 0x9e3779b97f4a7c15ull) ^ ((k[1] + 0x7f4a7c15ull) * 0xc2b2ae3d27d4eb4full); h = (h ^ (h >> 29) ^ k[2]) * 0x165667b19e3779f9ull; h ^= h >> 32;
            for (size_t i = h & (size - 1);; i = (i + 1) & (size - 1)) {
                if (slots[i] == none) { slots[i] = at[v] = (uint32_t)first.size(); first.push_back(v); break; }
                uint32_t q[3]; for (int c = 0; c < 3; c++) { const float f = positions[3 * (size_t)first[slots[i]] + c] + 0.f; std::memcpy(&q[c], &f, 4); }
                if (!std::memcmp(q, k, 12)) { at[v] = slots[i]; break; }
            }
        }
        const uint32_t n = (uint32_t)first.size(); std::vector<D3> normal(n, D3{}), sum(n, D3{}); std::vector<uint32_t> count(n, 0);
        for (uint32_t v = 0; v < vertexCount; v++) for (int c = 0; c < 3; c++) normal[at[v]][c] += normals[3 * (size_t)v + c];
        // every pair of places once: the edges by their smaller place, and per place a mark on the larger ones met
        std::vector<uint64_t> start((size_t)n + 1, 0);
        for (uint64_t i = 0; i < edgeCount; i++) {
            const uint32_t a = (uint32_t)edges[2 * i], b = (uint32_t)edges[2 * i + 1]; if (a >= vertexCount || b >= vertexCount) throw tb::Error(tb::Err::BadArgument, "edge outside the mesh");
            if (at[a] != at[b]) start[std::min(at[a], at[b]) + 1]++;
        }
        for (uint32_t p = 0; p < n; p++) start[p + 1] += start[p];
        std::vector<uint32_t> other(start[n]), seen(n, none); std::vector<uint64_t> next(start.begin(), start.end() - 1), end(n);
        for (uint64_t i = 0; i < edgeCount; i++) { const uint32_t a = at[edges[2 * i]], b = at[edges[2 * i + 1]]; if (a != b) other[next[std::min(a, b)]++] = std::max(a, b); }
        for (uint32_t a = 0; a < n; a++) {
            uint64_t w = start[a];
            for (uint64_t i = start[a]; i < start[a + 1]; i++) {
                const uint32_t b = other[i]; if (seen[b] == a) continue;
                seen[b] = a; other[w++] = b; count[a]++; count[b]++;
                float d[3]; for (int c = 0; c < 3; c++) d[c] = positions[3 * (size_t)first[b] + c] - positions[3 * (size_t)first[a] + c];
                const float len = std::max(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), 1e-20f);
                for (int c = 0; c < 3; c++) { const float u = d[c] / len; sum[a][c] += u; sum[b][c] -= u; }
            }
            end[a] = w;
        }
        std::vector<double> raw(n, 0.), all(n);
        for (uint32_t p = 0; p < n; p++) {
            if (!count[p]) continue;
            const D3& m = normal[p]; const double len = std::max(std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]), 1e-20);
            raw[p] = std::acos(std::clamp((m[0] * sum[p][0] + m[1] * sum[p][1] + m[2] * sum[p][2]) / len / count[p], -1., 1.)) / 3.14159265358979323846;
        }
        all = raw; for (uint32_t a = 0; a < n; a++) for (uint64_t i = start[a]; i < end[a]; i++) { all[a] += raw[other[i]]; all[other[i]] += raw[a]; }
        for (uint32_t v = 0; v < vertexCount; v++) out[v] = (float)(all[at[v]] / (count[at[v]] + 1.));
    });
}
// Offsets into Blender's structs, as Blender itself reports them. All lists are linked through a pointer at offset 0.
struct NodeLayout { uint32_t nodes, links, inputs, outputs, name, flag, idname, custom, id, storage, prop, systemProp, sockIdentifier, sockName, sockType, sockFlag, sockValue, from, to, linkFlag, value[16]; };
tbResult tbNodeTreeKey(const uint32_t* layout, const char* outside, const void* tree, uint8_t* key, uint32_t* special, uint32_t specialMax, uint32_t* specialCount, uint32_t* socketTypes) {
    return guard([&] {
        if (!layout || !outside || !tree || !key || !special || !specialCount || !socketTypes) throw tb::Error(tb::Err::BadArgument, "null pointer");
        NodeLayout L; std::memcpy(&L, layout, sizeof L); *specialCount = 0; *socketTypes = 0;
        using P = const char*; const auto ptr = [](P p) { P v; std::memcpy(&v, p, sizeof v); return v; }; constexpr uint32_t most = 1u << 20; // a longer list is not a list
        thread_local std::string buf; thread_local std::vector<std::pair<P, uint32_t>> where; buf.clear(); where.clear();
        const auto put = [&](const auto& v) { buf.append((const char*)&v, sizeof v); };
        const auto text = [&](P p, size_t n) { const size_t m = strnlen(p, n); put((uint32_t)m); buf.append(p, m); }; // what follows the end of a text means nothing
        const auto unreadable = [&] { *specialCount = ~0u; };
        uint32_t nodes = 0;
        for (P n = ptr((P)tree + L.nodes); n; n = ptr(n), nodes++) {
            if (nodes >= most) return unreadable();
            const P kind = n + L.idname; for (P o = outside; *o; o += std::strlen(o) + 1) if (!std::strncmp(o, kind, 64)) return unreadable();
            int32_t flag; std::memcpy(&flag, n + L.flag, 4); put(flag & ~1); text(kind, 64); text(n + L.name, 64); buf.append(n + L.custom, 12); // bit 0: selected in the editor
            if (ptr(n + L.id) || ptr(n + L.storage) || ptr(n + L.prop) || ptr(n + L.systemProp)) { if (*specialCount >= specialMax) return unreadable(); special[(*specialCount)++] = nodes; put(1); } else put(0);
            for (const uint32_t side : {L.inputs, L.outputs}) {
                uint32_t k = 0;
                for (P s = ptr(n + side); s; s = ptr(s), k++) {
                    if (k >= most) return unreadable();
                    int16_t type, sf; std::memcpy(&type, s + L.sockType, 2); std::memcpy(&sf, s + L.sockFlag, 2); where.emplace_back(s, (uint32_t)where.size());
                    put(type); put((int16_t)(sf & ~1)); text(s + L.sockIdentifier, 64); text(s + L.sockName, 64);
                    const P v = ptr(s + L.sockValue); put(v != nullptr); const uint32_t size = type >= 0 && type < 16 ? L.value[type] : 0; if (type >= 0 && type < 16) *socketTypes |= 1u << type;
                    if (!v) continue;
                    if (!size) return unreadable();
                    if (size >> 31) text(v + (size & 0x7fffffff), 1024); else buf.append(v, size);
                }
                put(k);
            }
        }
        std::sort(where.begin(), where.end()); uint32_t links = 0;
        const auto place = [&](P s) { const auto i = std::lower_bound(where.begin(), where.end(), std::pair<P, uint32_t>(s, 0)); return i != where.end() && i->first == s ? i->second : ~0u; };
        for (P l = ptr((P)tree + L.links); l; l = ptr(l), links++) { if (links >= most) return unreadable(); int32_t f; std::memcpy(&f, l + L.linkFlag, 4); put(place(ptr(l + L.from))); put(place(ptr(l + L.to))); put(f); }
        put(nodes); put(links); const uint64_t k[2] = {tb::xxh64(buf.data(), buf.size(), 0), tb::xxh64(buf.data(), buf.size(), 0x9e3779b97f4a7c15ull)}; std::memcpy(key, k, 16);
    });
}
tbResult tbReadMesh(const tbReadMeshDesc* d, tbReadMeshOut* out) { return guard([&] { check(d); check(out); tb::readMesh(*d, *out); }); }
tbResult tbFreeMesh(void* handle) { return guard([&] { tb::freeMesh(handle); }); }
tbResult tbGetInfo(tbContext* c, tbInfo* i) {
    return guardC(c, [&] {
        CTX; check(i); auto& g = c->gpu; const uint32_t s = i->structSize; std::memset(i, 0, sizeof *i); i->structSize = s; i->apiVersion = TB_API_VERSION;
        i->rayQuery = g.caps.rayQuery; i->validationErrors = g.validationErrors;
        std::snprintf(i->device, sizeof i->device, "%s", g.caps.deviceName.c_str()); std::snprintf(i->driver, sizeof i->driver, "%s", g.caps.driver.c_str());
        g.budget(i->vramUsed, i->vramTotal); i->vramAllocated = g.allocated(); i->vramPeak = g.peakAllocated(); i->historyAge = c->state->renderer.historyAge(); i->samplesPerPixel = c->state->renderer.samplesPerPixel(); i->materialsCompiled = c->state->renderer.materialsCompiled(); i->oidn3 = tb::oidn3Speed(g); i->starting = c->state->renderer.starting();
    });
}
tbResult tbMesh(tbContext* c, const tbMeshDesc* d, uint32_t* id) { return guardC(c, [&] { CTX; check(d); *id = c->state->scene.setMesh(*d, *id); }); }
tbResult tbCurves(tbContext* c, const tbCurvesDesc* d, uint32_t* id) { return guardC(c, [&] { CTX; check(d); *id = c->state->scene.setCurves(*d, *id); }); }
tbResult tbMeshRemove(tbContext* c, uint32_t id) { return guardC(c, [&] { CTX; c->state->scene.removeMesh(id); }); }
tbResult tbImage(tbContext* c, const tbImageDesc* d, uint32_t* id) { return guardC(c, [&] { CTX; check(d); *id = c->state->scene.setImage(*d, *id); }); }
tbResult tbImageRemove(tbContext* c, uint32_t id) { return guardC(c, [&] { CTX; c->state->scene.removeImage(id); }); }
tbResult tbMaterial(tbContext* c, const tbMaterialDesc* d, uint32_t* id) { return guardC(c, [&] { CTX; check(d); *id = c->state->scene.setMaterial(*d, *id); }); }
tbResult tbInstances(tbContext* c, const tbInstance* i, uint32_t n, uint32_t stride, const uint32_t* m, uint32_t nm) { return guardC(c, [&] { CTX; c->state->scene.setInstances(i, n, stride, m, nm); }); }
tbResult tbInstancesAt(tbContext* c, const uint32_t* rows, const tbInstance* v, uint32_t n, uint32_t stride) { return guardC(c, [&] { CTX; if (n && (!rows || !v)) throw tb::Error(tb::Err::BadArgument, "null instances"); c->state->scene.setInstancesAt(rows, v, n, stride); }); }
tbResult tbInstanceAttributes(tbContext* c, const char* const* names, uint32_t nn, const float* v, uint32_t n) { return guardC(c, [&] { CTX; c->state->scene.setInstanceAttributes(names, nn, v, n); }); }
tbResult tbLights(tbContext* c, const tbLight* l, uint32_t n, uint32_t stride) { return guardC(c, [&] { CTX; c->state->scene.setLights(l, n, stride); }); }
tbResult tbWorld(tbContext* c, const tbWorldDesc* d) { return guardC(c, [&] { CTX; check(d); c->state->scene.setWorld(*d); }); }
tbResult tbCamera(tbContext* c, const tbCameraDesc* d) { return guardC(c, [&] { CTX; check(d); c->state->scene.setCamera(*d); }); }
tbResult tbRenderBegin(tbContext* c, const tbSettings* s) { return guardC(c, [&] {
    CTX;
    // Clients from before the two optional budget fields use the scene's own settings.
    tbSettings previous{};
    if (s && s->structSize == offsetof(tbSettings, noiseAfterDenoising)) {
        std::memcpy(&previous, s, s->structSize); previous.structSize = sizeof previous; s = &previous;
    }
    check(s); c->graph.resetTimings(); c->gpu.resetPeak(); c->state->renderer.begin(*s);
}); }
tbResult tbRenderSamples(tbContext* c, uint32_t n, uint32_t* done) { return guardC(c, [&] { CTX; const uint32_t d = c->state->renderer.samples(n); if (done) *done = d; }); }
tbResult tbPrepare(tbContext* c) { return guardC(c, [&] { CTX; c->state->renderer.prepare(); }); }
tbResult tbRenderEnd(tbContext* c) { return guardC(c, [&] { CTX; c->state->renderer.end(); if (std::getenv("TAMBORA_TIMINGS")) for (auto& t : c->graph.timings()) std::fprintf(stderr, "[tambora][gpu] %-24s %9.2f ms  %u x\n", t.name.c_str(), t.ms, t.count); if (std::getenv("TAMBORA_TIMINGS")) { for (auto& h : c->state->scene.hostMs) std::fprintf(stderr, "[tambora][host] %-24s %9.2f ms\n", h.first, h.second); c->state->scene.hostMs.clear(); static const char* in[5] = {"image: staging made", "image: pixels copied", "image: GPU copy, mip levels", "image: staging freed", "image: MiB"}; for (int k = 0; k < 5; k++) { std::fprintf(stderr, "[tambora][host] %-24s %9.2f ms\n", in[k], c->gpu.imageMs[k]); c->gpu.imageMs[k] = 0; } } }); }
tbResult tbPrepareView(tbContext* c, const tbSettings* s, uint32_t* pending) {
    return guardC(c, [&] { CTX; check(s); if (!pending) throw tb::Error(tb::Err::BadArgument, "null pending count"); *pending = c->state->renderer.prepareView(*s); });
}
tbResult tbViewPicture(tbContext* c, const uint16_t** rgba) { return guardC(c, [&] { CTX; if (!rgba) throw tb::Error(tb::Err::BadArgument, "tbViewPicture requires an output pointer"); *rgba = c->state->renderer.viewPicture(); }); }
tbResult tbViewPacked(tbContext* c, const uint32_t** words, uint32_t* count, uint32_t* alpha) { return guardC(c, [&] { CTX; if (!words || !count || !alpha) throw tb::Error(tb::Err::BadArgument, "tbViewPacked requires its output pointers"); bool a = false; *words = c->state->renderer.viewPacked(count, &a); *alpha = a; }); }
tbResult tbVideoTest(tbContext* c, const tbVideoDesc* d) { return guardC(c, [&] { CTX; check(d); tb::Video v(c->gpu, *d, true); }); }
tbResult tbVideoOpen(tbContext* c, const tbVideoDesc* d) { return guardC(c, [&] { CTX; check(d); c->video.reset(); c->video = std::make_unique<tb::Video>(c->gpu, *d, false); }); }
tbResult tbVideoFrame(tbContext* c, const uint16_t** small) { return guardC(c, [&] { CTX; if (!small) throw tb::Error(tb::Err::BadArgument, "tbVideoFrame requires an output pointer"); if (!c->video) throw tb::Error(tb::Err::BadArgument, "no video is open"); *small = c->state->renderer.videoFrame(*c->video); }); }
tbResult tbVideoClose(tbContext* c, uint32_t* frames) { return guardC(c, [&] { CTX; if (frames) *frames = 0; if (!c->video) return; auto v = std::move(c->video); const uint32_t n = v->finish(); if (frames) *frames = n; }); }
tbResult tbReadView(tbContext* c, uint16_t* rgba) { return guardC(c, [&] { CTX; c->state->renderer.readView(rgba); }); }
tbResult tbReadPass(tbContext* c, uint32_t p, uint32_t ch, float* out) { return guardC(c, [&] { CTX; c->state->renderer.readPass(p, ch, out); }); }
tbResult tbReadPasses(tbContext* c, uint32_t n, const uint32_t* p, const uint32_t* ch, const float** data, tbResult* status) {
    return guardC(c, [&] { CTX; if (n && (!p || !ch || !data || !status)) throw tb::Error(tb::Err::BadArgument, "null pointer"); c->state->renderer.readPasses(n, p, ch, data, (int*)status); });
}
tbResult tbGetNotes(tbContext* c, char* out, uint32_t* size) {
    return guardC(c, [&] { CTX; if (!size) throw tb::Error(tb::Err::BadArgument, "null pointer"); std::string s; for (auto& n : c->gpu.notes) s += (s.empty() ? "" : "\n") + n; const uint32_t cap = out ? *size : 0; *size = (uint32_t)s.size() + 1; if (cap) { std::snprintf(out, cap, "%s", s.c_str()); c->gpu.notes.clear(); } });
}
tbResult tbSetPassTiming(tbContext* c, uint32_t enabled) {
    return guardC(c, [&] { CTX; c->graph.timing = enabled != 0; });
}
tbResult tbGetTimings(tbContext* c, tbTiming* out, uint32_t* count) {
    return guardC(c, [&] { CTX; auto& t = c->graph.timings(); const uint32_t cap = out ? *count : 0; *count = (uint32_t)t.size(); for (uint32_t i = 0; i < std::min<uint32_t>(cap, (uint32_t)t.size()); i++) { std::snprintf(out[i].name, sizeof out[i].name, "%s", t[i].name.c_str()); out[i].ms = t[i].ms; out[i].count = t[i].count; } });
}
tbResult tbTestTriangle(tbContext* c, uint32_t w, uint32_t h, float* rgba) { return guardC(c, [&] { CTX; c->testTriangle(w, h, rgba); }); }
tbResult tbTestBsdf(tbContext* c, uint32_t mode, const void* cases, uint32_t count, uint32_t samples, uint32_t w, uint32_t h, uint32_t cols, uint32_t seed, float* out, uint32_t words, float* ms) {
    return guardC(c, [&] { CTX; if (!out || !ms || (count && !cases)) throw tb::Error(tb::Err::BadArgument, "null pointer"); c->testBsdf(mode, cases, count, samples, w, h, cols, seed, out, words, ms); });
}
static tb::Renderer::Plan planOf(const tbShaderPlan& p) {
    using namespace tb::gpu; std::vector<tbMaterialDesc> ms(p.materialCount); std::vector<tb::Reach> reach(p.materialCount); std::vector<tb::Program> progs; using R = tb::Scene::Runs; uint32_t any = 0; bool displace = false;
    for (uint32_t i = 0; i < p.materialCount; i++) { const tbShaderMaterial& m = p.materials[i]; tbMaterialDesc d{}; d.pcSurface = m.pcSurface; d.pcAlpha = m.pcAlpha; d.pcVolume = m.pcVolume; d.pcDisplace = m.pcDisplace; d.flags = m.flags; d.maxLobes = m.maxLobes; d.registers = m.registers; d.families = m.families; ms[i] = tb::Scene::normalized(d); reach[i] = tb::Scene::reachOf(m.code, m.codeWords, d); any |= d.flags; displace |= d.pcDisplace != ~0u; }
    for (size_t i = 0; i < ms.size(); i++) progs.push_back({&ms[i], &reach[i]});
    const uint32_t f = p.flags; tb::Renderer::Plan P; P.tier = p.tier; P.vm = tb::Scene::specOf(progs, R::Surface); if (f & TB_PLAN_PORTALS) P.vm[3] |= BF_PORTALS; P.trace = tb::Scene::specOf(progs, R::Alpha); P.cut = tb::Scene::specOf(progs, R::Glass); P.vol = tb::Scene::specOf(progs, R::Volume); P.disp = tb::Scene::specOf(progs, R::Displace);
    P.glass = (any & MAT_REFRACTS) && (f & TB_PLAN_GLASS_TINTED);
    P.perspective = !(f & TB_PLAN_PANORAMA); P.live = (p.tier == 1 || p.tier == 2) && (f & TB_PLAN_LIVE) && P.perspective; P.finalRender = (f & TB_PLAN_FINAL) && !P.live; P.motion = f & TB_PLAN_MOTION;
    P.raster = !(f & TB_PLAN_DOF) && P.perspective && !(P.motion && p.tier != 3); P.emit = (f & TB_PLAN_LIGHT_PROGRAMS) || (any & MAT_EMISSIVE); P.lightGroups = f & TB_PLAN_LIGHT_GROUPS; P.sss = any & MAT_SSS;
    P.catcher = f & TB_PLAN_CATCHER; P.reconstruct = f & TB_PLAN_RECONSTRUCT; P.dataPasses = f & TB_PLAN_DATA_PASSES; P.adapt = f & TB_PLAN_ADAPTIVE; P.media = (f & TB_PLAN_MEDIA) || (any & MAT_HAS_VOLUME);
    P.scene = true; P.world = f & TB_PLAN_WORLD; P.displace = displace; P.fibres = f & TB_PLAN_FIBRES;
    P.still = (f & TB_PLAN_STILL_CACHE) && (p.tier == 1 || p.tier == 2) && !P.live && !P.lightGroups && !P.catcher; return P; // as Renderer::stillCache
}
tbResult tbShadersFloor(const uint32_t* ops) { return guard([&] { if (!ops) throw tb::Error(tb::Err::BadArgument, "null pointer"); for (int k = 0; k < 4; k++) tb::Scene::opsFloor[k] = ops[k]; }); }
tbResult tbShadersPlan(tbContext* c, const tbShaderPlan* plans, uint32_t n, uint32_t prio, uint32_t group) {
    return guard([&] {
        CTX; if (n && !plans) throw tb::Error(tb::Err::BadArgument, "null pointer"); std::vector<tb::PipeDesc> v;
        for (uint32_t i = 0; i < n; i++) { check(&plans[i]); if (plans[i].materialCount && !plans[i].materials) throw tb::Error(tb::Err::BadArgument, "null materials"); auto P = planOf(plans[i]); for (auto& d : tb::Renderer::wanted(P)) v.push_back(d); if (P.media) { P.extinct = false; for (auto& d : tb::Renderer::wanted(P)) v.push_back(d); } } // whether media absorb is known after baking: both
        c->gpu.shaders->queue(v, (tb::Prio)std::clamp(prio, 1u, 7u), group);
    });
}
tbResult tbShadersGeneral(tbContext* c) {
    return guard([&] {
        CTX; std::map<tb::Prio, std::vector<tb::PipeDesc>> by; for (auto& [d, p] : tb::Renderer::generalSet()) by[p].push_back(d);
        for (auto& [p, v] : by) c->gpu.shaders->queue(v, p);
    });
}
tbResult tbShadersStatus(tbContext* c, tbShaderStatus* out) {
    return guard([&] {
        CTX; check(out); const auto s = c->gpu.shaders->status(); out->total = s.total; out->done = s.done; out->queued = s.queued; out->running = s.running; out->failed = s.failed; out->outside = s.outside; out->waited = s.waited;
        out->diskBytes = s.diskBytes; out->diskFiles = s.diskFiles; const auto& all = tb::Renderer::generalSet(); out->generalTotal = (uint32_t)all.size(); out->generalReady = 0;
        for (auto& g : all) out->generalReady += c->gpu.shaders->onDisk(g.first);
    });
}
tbResult tbShadersStop(tbContext* c, uint32_t* running) { return guard([&] { CTX; if (!running) throw tb::Error(tb::Err::BadArgument, "null pointer"); *running = c->gpu.shaders->stop(); }); }
tbResult tbTestShader(tbContext* c, const char* shader, const uint32_t* spec, uint32_t n, double* ms, uint64_t* bytes) { // no state of the context is touched: may run on several threads
    return guard([&] {
        CTX; if (!shader || (n && !spec) || !ms || !bytes) throw tb::Error(tb::Err::BadArgument, "null pointer"); auto& g = c->gpu; VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO}; VkPipelineCache pc = VK_NULL_HANDLE; tb::vkCheck(vkCreatePipelineCache(g.dev, &ci, nullptr, &pc), "pipeline cache");
        try {
            const auto t0 = std::chrono::steady_clock::now(); VkPipeline p = tb::makeCompute(g, shader, std::vector<uint32_t>(spec, spec + n), pc); *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); vkDestroyPipeline(g.dev, p, nullptr);
            size_t k = 0; vkGetPipelineCacheData(g.dev, pc, &k, nullptr); *bytes = k;
        } catch (...) { vkDestroyPipelineCache(g.dev, pc, nullptr); throw; }
        vkDestroyPipelineCache(g.dev, pc, nullptr);
    });
}
tbResult tbTestFilmDenoiser(tbContext* c, const char* detailer, uint32_t w, uint32_t h, uint32_t restart, const void* in, const void* base, const void* kept, float exposure, void* out, double* ms) {
    return guardC(c, [&] {
        CTX; if (!in || !out || !ms || !w || !h) throw tb::Error(tb::Err::BadArgument, "null pointer"); auto& g = c->gpu; auto& T = c->filmTest; std::string why; const size_t n = (size_t)w * h; if (!T.oidn && !(T.oidn = tb::makeOidn3(g, false, why, true))) throw tb::Error(tb::Err::Generic, why);
        if (detailer && !T.detailer && !(T.detailer = tb::makeIgnis(g, detailer, why))) throw tb::Error(tb::Err::Generic, why); auto& d = *T.oidn; d.resize(w, h, w, h); g.write(d.in, 0, in, n * 44); tb::Graph gr(g); tb::Buffer k;
        if (base) g.write(d.out, 0, base, n * 8); else gr.pass("Open Image Denoise 3", {tb::Graph::r(d.in, tb::Use::CompR), tb::Graph::r(d.out, tb::Use::CompW)}, [&](VkCommandBuffer cb) { d.record(cb, 0, 0, restart); }); if (kept) k = g.uploadBytes(kept, n * 8, "test: state of the denoiser");
        std::function<uint64_t(uint32_t&)> f; if (base) f = [&](uint32_t& step) { step = w; return k ? k.addr : 0; }; if (detailer) T.detailer->exposure = exposure; if (detailer) T.detailer->passes(gr, d, restart, f);
        gr.execute(); *ms = 0; for (auto& x : gr.timings()) { *ms += x.ms; if (std::getenv("TAMBORA_IGNIS_LOG")) tb::logf("%-36s %3u x %7.3f ms", x.name.c_str(), x.count, x.ms); } g.read(d.out, 0, out, n * 8); g.destroy(k);
    });
}
tbResult tbTestVm(tbContext* c, tbVmTest* d) { return guard([&] { CTX; check(d); c->vmTest.run(*d); }); }
}
