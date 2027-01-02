// The camera's visibility pass in scenes of many triangles: draws only the triangles that can be seen, the picture is the one that drawing everything
// gives. Meshes are split into clusters of neighbouring triangles. Drawn first is what was visible in the frame before, with all strands; clusters
// that are not wholly behind that depth and were not drawn yet follow. Of both, only triangles that hold a pixel centre are drawn (cam_cull.comp).
// TAMBORA_NO_CULL draws everything; TAMBORA_CAM_CULL: triangles from which this is used.
#include "realtime.h"
#include "renderer.h"
#include <algorithm>

namespace tb {
using namespace gpu;
namespace {
struct Chunk { uint32_t inst, box, firstTri, tris; }; struct Slot { uint32_t inst, firstChunk, chunks, firstOut; }; // as in cam_cull.comp
constexpr uint32_t kPer = 128, kRow = 1024, kEnough = 3000000, kMost = 64000000; // kPer, kRow: as in cam_cull.comp ; kEnough: below, drawing everything costs less than the passes here (BMW: 1.7 million triangles, 0.2 ms) ; kMost: the list takes 4 bytes per triangle
} // namespace

bool Renderer::preferPrimaryRays(bool live) const {
    const char* noPr = std::getenv("TAMBORA_NO_PRIMARY_RAYS");
    if (live || set_.tier == 0 || !g_.caps.rayQuery || (noPr && *noPr && *noPr != '0')) return false;
    const char* e = std::getenv("TAMBORA_PRIMARY_RAYS");
    if (e && *e == '0') return false;
    if (e && std::strcmp(e, "1") == 0) return true;
    const uint64_t limit = e && *e && std::strcmp(e, "auto") != 0 ? std::strtoull(e, nullptr, 10) : kMost;
    uint64_t tris = 0;
    for (const auto& d : sc_.lists[Scene::ListCamera].draws)
        if (!(sc_.meshes[d.mesh].rec.flags & MESH_FIBRES))
            tris += (uint64_t)d.count * sc_.meshes[d.mesh].rec.triCount;
    return tris > limit;
}

// The clusters of the camera's list; called when a picture begins, outside the frame that is recorded once and run again.
void Renderer::camClusters() {
    if (set_.tier > 0 && !plan().raster) { freeCamCull(); return; }
    CamCull& C = cam_; const auto& l = sc_.lists[Scene::ListCamera]; const char* e = std::getenv("TAMBORA_CAM_CULL"); const uint64_t enough = e ? std::strtoull(e, nullptr, 10) : kEnough; const bool still = !(rt_ && rt_->live); if (!still && !C.parts.empty() && C.uploaded == sc_.listVersion) return; C.parts.clear(); // still valid: only the camera moved
    uint64_t tris = 0; for (auto& d : l.draws) if (!(sc_.meshes[d.mesh].rec.flags & MESH_FIBRES)) tris += (uint64_t)d.count * sc_.meshes[d.mesh].rec.triCount;
    if (!tris || tris < enough || tris > kMost || f_.cam.type > CAM_ORTHO || std::getenv("TAMBORA_NO_CULL")) { freeCamCull(); return; }
    struct Job { uint32_t mesh, box, count; VkDeviceAddress open, close; }; std::vector<Job> jobs; std::vector<Chunk> ch; std::vector<Slot> sl; uint32_t boxes = 0, out = 0; uint64_t key = 1469598103934665603ull; auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
    for (uint32_t i = 0; i < l.draws.size(); i++) {
        const auto& d = l.draws[i]; const MeshRes& m = sc_.meshes[d.mesh]; const uint32_t n = m.rec.triCount, c = (n + kPer - 1) / kPer; if (!n) continue; if (m.rec.flags & MESH_FIBRES) { C.parts.push_back({i, 0, 0, false}); continue; }
        const bool live = (m.rec.flags & MESH_HAS_MOTION) && m.basePos && m.rec.posNext, alpha = l.alpha[i]; jobs.push_back({d.mesh, boxes, c, live ? m.basePos : 0, live ? m.rec.posNext : 0}); mix(d.mesh); mix(m.revision); mix(n); mix(d.count);
        if (C.parts.empty() || !C.parts.back().slots || C.parts.back().alpha != alpha) C.parts.push_back({i, (uint32_t)sl.size(), 0, alpha}); C.parts.back().slots += d.count;
        for (uint32_t j = 0; j < d.count; j++, out += n) { const uint32_t id = sc_.remap[d.first + j]; sl.push_back({id, (uint32_t)ch.size(), (c + 63) / 64, out}); for (uint32_t k = 0; k < c; k += 64) ch.push_back({id, boxes + k, k * kPer, std::min(n - k * kPer, 64 * kPer)}); }
        boxes += c;
    }
    C.chunkCount = (uint32_t)ch.size(); C.slotCount = (uint32_t)sl.size(); const VkDeviceSize n = ch.size(), s = sl.size(); auto fit = [&](Buffer& b, VkDeviceSize z, const char* nm, VkBufferUsageFlags u = 0) { if (b.size < z) { g_.destroy(b); b = g_.buffer(z, nm, Mem::Device, u); } };
    try {
        if (C.list.size < out * 4ull && g_.headroom() < out * 16ull) { freeCamCull(); return; } // the memory is better used elsewhere
        fit(C.chunks, n * sizeof(Chunk), "camera chunks"); fit(C.slotBuf, s * sizeof(Slot), "camera instances"); fit(C.boxes, boxes * 24ull, "camera cluster bounds"); fit(C.seen, n * 8, "camera clusters seen"); fit(C.todo, n * 8, "camera clusters to draw"); fit(C.tris, n * 1024, "camera triangle masks");
        for (Buffer* b : {&C.seenList, &C.todoList}) fit(*b, 16 + n * 256, "camera cluster list", VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); fit(C.counts, n * 4, "camera triangle counts"); fit(C.first, n * 4, "camera first triangles"); fit(C.list, out * 4ull, "camera triangles"); fit(C.cmds, s * 16, "camera draws", VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    } catch (const Error& x) { if (x.code != Err::OutOfMemory) throw; freeCamCull(); return; }
    const bool fresh = key != C.key; if (C.uploaded != sc_.listVersion || fresh) { sc_.up.write(C.chunks, 0, ch.data(), n * sizeof(Chunk)); sc_.up.write(C.slotBuf, 0, sl.data(), s * sizeof(Slot)); sc_.up.flush(); C.uploaded = sc_.listVersion; }
    if (!fresh && !still) return; C.key = key; // a still starts from nothing, so that it does not depend on the pictures before it
    gr_.pass("camera culling", {Graph::r(C.seen, Use::XferW), Graph::r(C.seenList, Use::XferW)}, [=, this](VkCommandBuffer c) { vkCmdFillBuffer(c, cam_.seen.buf, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(c, cam_.seenList.buf, 0, 16, 0); });
    if (fresh) { Push pu{}; pu.frame = frameAddr(); pu.p[0] = C.boxes.addr; const VkPipeline p = pipe("cam_cull.comp:BOXES"); g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_);
        gr_.pass("camera culling", {Graph::r(C.boxes, Use::CompW)}, [=, this, jobs = std::move(jobs)](VkCommandBuffer c) { bind(c, p, pu); Push q = pu; for (auto& j : jobs) { q.u[0] = j.mesh; q.u[1] = j.box; q.u[2] = j.count; q.p[1] = j.open; q.p[2] = j.close; vkCmdPushConstants(c, g_.pipeLayout, VK_SHADER_STAGE_ALL, 0, sizeof q, &q); vkCmdDispatch(c, (j.count + 31) / 32, 1, 1); } }); }
    gr_.execute();
}

void Renderer::camVis() {
    CamCull& C = cam_; const VkDeviceAddress frame = frameAddr(); const uint32_t chunks = C.chunkCount, slots = C.slotCount; const char* name = "camera culling";
    struct Cells { uint32_t w, h, at; }; std::vector<Cells> lv; uint32_t words = 0; for (uint32_t w = (w_ + 3) / 4, h = (h_ + 3) / 4;; w = (w + 1) / 2, h = (h + 1) / 2) { lv.push_back({w, h, words}); words += w * h; if (w == 1 && h == 1) break; }
    if (C.hzb.size < words * 4ull) { g_.destroy(C.hzb); C.hzb = g_.buffer(words * 4ull, "camera occluders"); }
    auto kind = [&](int k, const std::vector<uint32_t>& spec) { GfxDesc d = visDesc(k, spec); std::string key = d.vert + "|" + d.frag; for (uint32_t s : d.spec) key += "/" + std::to_string(s); auto& p = pipes_[key]; if (!p) p = raster(key, d); return p; };
    const VkPipeline solid = kind(3, {}), cutout = sc_.hasAlpha ? kind(4, alphaSpec()) : VK_NULL_HANDLE;
    auto groups = [this, chunks](VkCommandBuffer c, Push q) { for (uint32_t k = 0; k < chunks; k += 65535) { q.u[0] = k; vkCmdPushConstants(c, g_.pipeLayout, VK_SHADER_STAGE_ALL, 0, sizeof q, &q); vkCmdDispatch(c, std::min(chunks - k, 65535u), 1, 1); } };
    auto draw = [&](const Buffer& mask, const Buffer& todo, bool first) { // first: with the strands, in the order of the scene's list
        gr_.pass(name, {Graph::r(C.counts, Use::XferW)}, [=, this](VkCommandBuffer c) { vkCmdFillBuffer(c, cam_.counts.buf, 0, VK_WHOLE_SIZE, 0); });
        Push a{}; a.frame = frame; a.p[0] = C.chunks.addr; a.p[1] = todo.addr; a.p[2] = C.tris.addr; a.p[3] = C.counts.addr; const VkPipeline pa = pipe("cam_cull.comp:TRIS"), pb = pipe("cam_cull.comp:COUNT"), pd = pipe("cam_cull.comp:EMIT"); const VkBuffer args = todo.buf;
        gr_.pass(name, {Graph::r(todo, Use::Indirect), Graph::r(todo, Use::CompR), Graph::r(C.tris, Use::CompW), Graph::r(C.counts, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, pa, a); vkCmdDispatchIndirect(c, args, 0); });
        Push b{}; b.frame = frame; b.p[0] = C.slotBuf.addr; b.p[1] = C.counts.addr; b.p[2] = C.first.addr; b.p[3] = C.cmds.addr; b.u[1] = slots;
        gr_.pass(name, {Graph::r(C.counts, Use::CompR), Graph::r(C.first, Use::CompW), Graph::r(C.cmds, Use::CompW)}, [=, this](VkCommandBuffer c) { bind(c, pb, b); vkCmdDispatch(c, std::min(slots, kRow), (slots + kRow - 1) / kRow, 1); });
        Push d{}; d.frame = frame; d.p[0] = C.chunks.addr; d.p[1] = mask.addr; d.p[2] = C.tris.addr; d.p[3] = C.first.addr; d.p[4] = C.list.addr;
        gr_.pass(name, {Graph::r(mask, Use::CompR), Graph::r(C.tris, Use::CompR), Graph::r(C.first, Use::CompR), Graph::r(C.list, Use::CompW)}, [=, this](VkCommandBuffer c) { bind(c, pd, d); groups(c, d); });
        gr_.pass("raster visibility", {Graph::r(vis_, Use::Color), Graph::r(depth_, Use::Depth), Graph::r(C.cmds, Use::Indirect), Graph::r(C.list, Use::GfxR)}, [=, this](VkCommandBuffer c) {
            VkRenderingAttachmentInfo t{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}; t.imageView = vis_.view; t.imageLayout = VK_IMAGE_LAYOUT_GENERAL; t.loadOp = first ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD; t.storeOp = VK_ATTACHMENT_STORE_OP_STORE; VkRenderingAttachmentInfo z = t; z.imageView = depth_.view;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO}; ri.renderArea.extent = {w_, h_}; ri.layerCount = 1; ri.colorAttachmentCount = 1; ri.pColorAttachments = &t; ri.pDepthAttachment = &z; vkCmdBeginRendering(c, &ri);
            VkViewport v{0, 0, (float)w_, (float)h_, 0, 1}; VkRect2D s{{0, 0}, {w_, h_}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &s); const auto& l = sc_.lists[Scene::ListCamera]; Push pu{}; pu.frame = frame; pu.p[1] = cam_.slotBuf.addr; pu.p[2] = cam_.list.addr;
            for (const auto& p : cam_.parts) if (p.slots) { bind(c, p.alpha ? cutout : solid, pu, VK_PIPELINE_BIND_POINT_GRAPHICS); vkCmdDrawIndirect(c, cam_.cmds.buf, p.slot * 16ull, p.slots, 16); } else if (first) drawFibres(c, l, p.draw, 0, frame, l.draws[p.draw].first, l.draws[p.draw].count);
            vkCmdEndRendering(c);
        });
    };
    draw(C.seen, C.seenList, true);
    Push ph{}; ph.frame = frame; ph.p[0] = C.hzb.addr; ph.u[3] = depthTex_; const VkPipeline p0 = pipe("cam_hzb.comp"), p1 = pipe("cam_hzb.comp:REDUCE");
    for (size_t k = 0; k < lv.size(); k++) { Push q = ph; q.u[0] = lv[k].w; q.u[1] = lv[k].h; q.u[2] = lv[k].at; if (k) { q.u[4] = lv[k - 1].w; q.u[5] = lv[k - 1].h; q.u[6] = lv[k - 1].at; } const VkPipeline p = k ? p1 : p0;
        std::vector<Graph::Ref> u = {Graph::r(C.hzb, k ? Use::CompRW : Use::CompW)}; if (!k) u.push_back(Graph::r(depth_, Use::CompR)); gr_.pass(name, std::move(u), [=, this](VkCommandBuffer c) { bind(c, p, q); vkCmdDispatch(c, (q.u[0] + 7) / 8, (q.u[1] + 7) / 8, 1); }); }
    gr_.pass(name, {Graph::r(C.seenList, Use::XferW), Graph::r(C.todoList, Use::XferW)}, [=, this](VkCommandBuffer c) { const uint32_t none[4] = {kRow, 0, 1, 0}; for (const Buffer* b : {&cam_.seenList, &cam_.todoList}) vkCmdUpdateBuffer(c, b->buf, 0, 16, none); });
    Push pc{}; pc.frame = frame; pc.p[0] = C.chunks.addr; pc.p[1] = C.boxes.addr; pc.p[2] = C.seen.addr; pc.p[3] = C.todo.addr; pc.p[4] = C.hzb.addr; pc.p[5] = C.seenList.addr; pc.p[6] = C.todoList.addr; pc.u[1] = (uint32_t)lv.size(); const VkPipeline p = pipe("cam_cull.comp");
    gr_.pass(name, {Graph::r(C.boxes, Use::CompR), Graph::r(C.hzb, Use::CompR), Graph::r(C.seen, Use::CompRW), Graph::r(C.todo, Use::CompW), Graph::r(C.seenList, Use::CompRW), Graph::r(C.todoList, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, pc); groups(c, pc); });
    draw(C.todo, C.todoList, false);
}
void Renderer::freeCamCull() { CamCull& C = cam_; for (Buffer* b : {&C.chunks, &C.slotBuf, &C.boxes, &C.seen, &C.todo, &C.seenList, &C.todoList, &C.tris, &C.counts, &C.first, &C.list, &C.cmds, &C.hzb}) g_.destroy(*b); C = {}; }
} // namespace tb
