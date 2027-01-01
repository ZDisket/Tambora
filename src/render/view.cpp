// Resolve the same combined pass as F12, packed for Blender's RGBA16F viewport texture.
#include "render/renderer.h"
#include "render/video.h"
#include <algorithm>
#include <cstring>
namespace tb {
const Buffer* Renderer::viewSource() { // the finished picture in GPU memory, binary16 RGBA, bottom row first
    if (set_.antialiasing == 2 && rtLive()) return (rt_->denoiser == gpu::DN_OIDN3 ? &rt_->clean : &rt_->up.view); // the upscaler has packed it already, at the size of the view
    const VkDeviceSize n = (VkDeviceSize)w_ * h_, bytes = n * 8;
    const auto src = passSource(TB_PASS_COMBINED, 4);
    // Packed in GPU memory, then moved in one piece: a shader that writes to host memory sends four bytes at a time (Classroom 1080p: 145 to 185 ms a frame).
    if (src.host && viewPack_.size < bytes) { g_.destroy(viewPack_); viewPack_ = g_.buffer(bytes, "viewport picture"); } // resolve_ is the source then
    const Buffer& pack = src.host ? viewPack_ : resolve_;
    Push p{};
    p.p[0] = pack.addr;
    p.u[1] = src.a;
    p.u[3] = src.host ? 1u : src.mode;
    p.u[4] = rtLive() ? 1u : done_;
    std::vector<Graph::Ref> use = {Graph::r(film_, Use::CompR), Graph::r(pack, Use::CompW)};
    if (adapt_) use.push_back(Graph::r(adapt_, Use::CompR));
    if (src.host) {
        g_.write(resolve_, 0, clean_.data(), n * 16);
        p.p[1] = resolve_.addr;
        use.push_back(Graph::r(resolve_, Use::CompR));
    }
    full("view picture", "film_resolve.comp:VIEW", p, std::move(use));
    return &pack;
}
const void* Renderer::viewData(bool packed) { // in host memory, until the next call. Blender copies it once more for its own transfer: a copy of ours in between took 1.1 ms at 1080p
    if (!began_ || !done_) throw Error(Err::BadArgument, "tbViewPicture requires a rendered sample");
    NoWait nw(*this);
    const Buffer* up = set_.antialiasing == 2 && rtLive() ? (rt_->denoiser == gpu::DN_OIDN3 ? &rt_->clean : &rt_->up.view) : nullptr; // the upscaler has packed it already, at the size of the view
    const VkDeviceSize n = (up || sr_.session) ? (VkDeviceSize)set_.outputWidth * set_.outputHeight : (VkDeviceSize)w_ * h_, bytes = n * 8, small = (n + (f_.flags & gpu::FR_TRANSPARENT_FILM ? (n + 3) / 4 : 0)) * 4, sent = packed ? small : bytes, room = (sent + 15) & ~VkDeviceSize(15); // Blender's storage buffers want whole 16 bytes
    Buffer& host = g_.passStage[0];
    if (host.size < room) {
        g_.destroy(host);
        host = g_.buffer(room + room / 4, "viewport readback", Mem::Readback);
    }
    const Buffer* from=nullptr;
    if (wantsSR()) {
        if(!sr_.valid) throw Error(Err::Generic,"DLSS reconstruction has no completed image");
        // Raster's reflection requests and the general resolve buffer are idle after each sample.
        // Neither contains history. The next sample writes the requests before reading them.
        Buffer& target=(set_.tier==0 && req_.size>=sent) ? req_ : (resolve_.size>=sent ? resolve_ : viewSmall_);
        if(target.size<sent){g_.destroy(target);target=g_.buffer(sent,"DLSS transfer");}
        Push p{};p.p[1]=target.addr;p.u[0]=uint32_t(n);p.u[2]=packed?1:2;p.u[3]=sr_.W;p.u[4]=sr_.slot[3];
        const VkPipeline pl=pipe("view_pack.comp"); const uint32_t groups=uint32_t((n+255)/256);
        gr_.pass("DLSS picture",{Graph::r(sr_.image[3],Use::CompR),Graph::r(target,Use::CompW)},
                [=,this](VkCommandBuffer c){bind(c,pl,p); vkCmdDispatch(c,std::min(groups,1024u),(groups+1023)/1024,1);});
        from=&target;
    } else from=viewSource();
    if (packed && !sr_.session) { // half the bytes over the bus, here and again when Blender sends them back
        if (viewSmall_.size < small) { g_.destroy(viewSmall_); viewSmall_ = g_.buffer(small, "viewport picture, packed"); }
        Push p{}; p.p[0] = from->addr; p.p[1] = viewSmall_.addr; p.u[0] = (uint32_t)n; p.u[1] = f_.flags & gpu::FR_TRANSPARENT_FILM ? 1 : 0; const VkPipeline pl = pipe("view_pack.comp"); const uint32_t groups = uint32_t((n + 255) / 256);
        gr_.pass("view picture", {Graph::r(*from, Use::CompR), Graph::r(viewSmall_, Use::CompW)}, [=, this](VkCommandBuffer c) { bind(c, pl, p); vkCmdDispatch(c, std::min(groups, 1024u), (groups + 1023) / 1024, 1); }); from = &viewSmall_;
    }
    gr_.pass("view readback", {Graph::r(*from, Use::XferR), Graph::r(host, Use::XferW)}, [from = from->buf, to = host.buf, bytes = sent](VkCommandBuffer c) { VkBufferCopy k{0, 0, bytes}; vkCmdCopyBuffer(c, from, to, 1, &k); });
    gr_.pass("view host access", {Graph::r(host, Use::Host)}, [](VkCommandBuffer) {});
    gr_.execute();
    return g_.mappedRead(host, 0, sent);
}
const uint32_t* Renderer::viewPacked(uint32_t* words, bool* alpha) {
    const void* p = viewData(true); const bool up = wantsSR() || (set_.antialiasing == 2 && rtLive()); const size_t n = up ? size_t(set_.outputWidth) * set_.outputHeight : size_t(w_) * h_; *alpha = f_.flags & gpu::FR_TRANSPARENT_FILM; *words = uint32_t(n + (*alpha ? (n + 3) / 4 : 0)); return static_cast<const uint32_t*>(p);
}
void Renderer::readView(uint16_t* out) {
    if (!out) throw Error(Err::BadArgument, "tbReadView requires an output buffer");
    const uint16_t* p = viewPicture(); const bool up = wantsSR() || (set_.antialiasing == 2 && rtLive()); std::memcpy(out, p, (up ? size_t(set_.outputWidth) * set_.outputHeight : size_t(w_) * h_) * 8);
}
const uint16_t* Renderer::videoFrame(Video& v) {
    if (!began_ || !done_) throw Error(Err::BadArgument, "tbVideoFrame requires a rendered sample");
    const bool up = set_.antialiasing == 2 && rtLive(); if ((up ? set_.outputWidth : w_) != v.w || (up ? set_.outputHeight : h_) != v.h) throw Error(Err::BadArgument, "the picture has another size than the video");
    v.collect(); const Buffer* from = viewSource(); Push p{}; p.p[0] = from->addr; p.p[1] = v.nv12.addr; p.p[2] = v.table.addr; p.u[0] = v.w | v.h << 16; p.u[1] = v.codedW | v.codedH << 16; p.u[2] = v.smallW | v.smallH << 16; p.u[3] = v.tableSize; Push q = p; q.p[1] = v.small.addr;
    const VkPipeline big = pipe("video_nv12.comp", {0}), little = pipe("video_nv12.comp", {1});
    gr_.pass("video picture", {Graph::r(*from, Use::CompR), Graph::r(v.table, Use::CompR), Graph::r(v.nv12, Use::CompW)}, [=, this, x = (v.codedW + 31) / 32, y = (v.codedH + 15) / 16](VkCommandBuffer c) { bind(c, big, p); vkCmdDispatch(c, x, y, 1); });
    gr_.pass("small picture", {Graph::r(*from, Use::CompR), Graph::r(v.small, Use::CompW)}, [=, this, x = (v.smallW + 7) / 8, y = (v.smallH + 7) / 8](VkCommandBuffer c) { bind(c, little, q); vkCmdDispatch(c, x, y, 1); });
    gr_.pass("video copy", {Graph::r(v.nv12, Use::XferR), Graph::r(v.small, Use::XferR), Graph::r(v.smallHost, Use::XferW)}, [&v](VkCommandBuffer c) { v.copy(c); VkBufferCopy k{0, 0, VkDeviceSize(v.smallW) * v.smallH * 8}; vkCmdCopyBuffer(c, v.small.buf, v.smallHost.buf, 1, &k); });
    gr_.pass("video host access", {Graph::r(v.smallHost, Use::Host)}, [](VkCommandBuffer) {});
    gr_.execute(); v.encode(); return static_cast<const uint16_t*>(g_.mappedRead(v.smallHost, 0, size_t(v.smallW) * v.smallH * 8));
}
} // namespace tb
