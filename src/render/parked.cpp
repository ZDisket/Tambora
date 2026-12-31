// The last paths of many samples, followed together.
// After a few bounces hardly a path is left, yet a bounce of a handful takes as long as the slowest of them in every pass: some 6 ms where a full one takes 20 to 100 (a film shot with
// media, walks and glass on an M5 Max: the bounces after the fourth held 2 % of the paths and took 7 % of the time). So the few that are left wait, with their pixel and their sample
// (pt_park.comp), and those of many samples go on in one wavefront. They draw the numbers they would have drawn: the picture is the same, up to the order in which a pixel adds its light.
// The film lacks their light until then. Whoever reads it calls followParked() first.
#include "renderer.h"
#include <algorithm>
#include <cstdlib>
#include <utility>
namespace tb {
void Renderer::freeParked() { Parked& P = parked_; for (Buffer* b : {&P.paths, &P.hits, &P.stacks, &P.ids, &P.queue, &P.film, &P.frame, &P.left}) g_.destroy(*b); P = Parked{}; }

// May paths of this sample wait, and is there room for them?
bool Renderer::parks() {
    Parked& P = parked_; const bool off = std::getenv("TAMBORA_NO_PARK"); // for measurements
    // The processor looks at the queues, so the frame must not be one that is recorded once and replayed (Graph::keep). Twins of shadow catchers and moving things need what is there for their own sample only
    if (off || P.off || P.one || base_ || !g_.caps.recordsAgain || twin_ || streams_ > 1 || sc_.hasCatcher || f_.flags & gpu::FR_MOTION || sc_.hasMotion || sc_.camMover || (!P.used && done_ + 1 >= set_.samples)) return false;
    if (P.paths && P.stride == stride_ && !!P.stacks == !!stacks_ && P.pixels == w_ * h_) return true;
    const VkDeviceSize each = 64 + 20 + 8 + 4 + (stacks_ ? 32 : 0) + 16ull * stride_, most = std::min<VkDeviceSize>(256ull << 20, g_.headroom() / 4); const uint32_t room = (uint32_t)std::min<VkDeviceSize>((VkDeviceSize)w_ * h_, most / each);
    freeParked(); if (room < 1024) { P.off = true; return false; }
    try { P.paths = g_.buffer(room * 64ull, "waiting paths"); P.hits = g_.buffer(room * 20ull, "waiting paths: hits"); P.ids = g_.buffer(room * 8ull, "waiting paths: pixel and sample"); P.queue = g_.buffer(room * 4ull, "waiting paths: queue"); if (stacks_) P.stacks = g_.buffer(room * 32ull, "waiting paths: media"); P.film = g_.buffer(room * 16ull * stride_, "waiting paths: light"); P.frame = g_.buffer(sizeof(gpu::Frame), "frame constants (waiting paths)", Mem::Upload); }
    catch (const Error& e) { freeParked(); P.off = true; if (e.code != Err::OutOfMemory) throw; return false; }
    P.room = room; P.stride = stride_; P.pixels = w_ * h_; return true;
}

// Before bounce `bounce`: true when no path of this sample is left to follow now. The first look comes a bounce before the one that ended the sample before; a look waits for the GPU (0.15 ms)
bool Renderer::park(uint32_t bounce, const Buffer& hits, const Buffer& paths, const Buffer& queue) {
    Parked& P = parked_; if (P.at != ~0u && bounce + 1 < P.at) return false; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); };
    if (!P.left) P.left = g_.buffer(16, "queue lengths left", Mem::Readback);
    gr_.pass("queue length", {R(counters_, Use::XferR), R(P.left, Use::XferW)}, [from = counters_.buf, to = P.left.buf](VkCommandBuffer c) { const VkBufferCopy r{0, 0, 16}; vkCmdCopyBuffer(c, from, to, 1, &r); }); gr_.pass("queue length", {R(P.left, Use::Host)}, [](VkCommandBuffer) {}); gr_.execute();
    const uint32_t* left = static_cast<const uint32_t*>(g_.mappedRead(P.left, 0, 16)), n = left[3]; if (left[0] | left[1] | left[2]) return false; // CNT_NEXT, CNT_SHADOW, CNT_SSS: work of this bounce that is still open (lib/path.glsl)
    if (n > P.room / 8 || n > P.room - P.used) return false;
    if (n) {
        Push p{}; p.p[0] = hits.addr; p.p[1] = paths.addr; p.p[2] = queue.addr; p.p[3] = counters_.addr; p.p[4] = P.paths.addr; p.p[5] = P.hits.addr; p.p[6] = P.stacks ? stacks_.addr : 0; p.p[7] = P.stacks.addr; p.p[8] = P.ids.addr; p.p[9] = P.queue.addr; p.u[0] = P.used;
        std::vector<Graph::Ref> u = {R(hits, Use::CompR), R(paths, Use::CompR), R(queue, Use::CompR), R(P.paths, Use::CompW), R(P.hits, Use::CompW), R(P.ids, Use::CompW), R(P.queue, Use::CompW)}; if (P.stacks) { u.push_back(R(stacks_, Use::CompR)); u.push_back(R(P.stacks, Use::CompW)); }
        indirect("paths wait", "pt_park.comp", p, 3, std::move(u)); P.parts.push_back({P.used, n}); P.used += n; P.from = std::min(P.from, bounce);
    }
    P.at = P.at == ~0u ? bounce : std::min(bounce, P.at + 1); return true;
}

// All that wait, to their end, and their light into the film. `open`: the sample to whose half adapt.comp counts light that comes now
void Renderer::followParked(uint32_t open) {
    Parked& P = parked_; if (!P.used) return; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); };
    const auto parts = std::exchange(P.parts, {}); const uint32_t n = std::exchange(P.used, 0u), from = std::exchange(P.from, ~0u);
    gpu::Frame f = f_; f.wfilm = P.film.addr; f.slots = P.ids.addr; g_.write(P.frame, 0, &f, sizeof f); // the last wavefront of this kind is done: it was waited for
    struct Turn { Renderer& r; uint32_t ring; void swap() { std::swap(r.frame_, r.parked_.frame); std::swap(r.wfilm_, r.parked_.film); if (r.parked_.stacks) std::swap(r.stacks_, r.parked_.stacks); std::swap(r.ring_, ring); } explicit Turn(Renderer& x) : r(x), ring(0) { swap(); } ~Turn() { swap(); } };
    {
        Turn turn(*this);
        gr_.pass("reset queues", {R(counters_, Use::XferW), R(wfilm_, Use::XferW)}, [n, c0 = counters_.buf, film = wfilm_.buf, clear = !P.clean](VkCommandBuffer c) { const uint32_t v[16] = {n}; vkCmdUpdateBuffer(c, c0, 0, sizeof v, v); if (clear) vkCmdFillBuffer(c, film, 0, VK_WHOLE_SIZE, 0); }); P.clean = false;
        args(1); Push p{}; p.p[0] = P.hits.addr; p.p[1] = P.paths.addr; p.p[2] = P.queue.addr; p.p[3] = counters_.addr; p.u[0] = 3; indirect("trace", "pt_trace.comp", p, 3, {R(P.queue, Use::CompR), R(P.paths, Use::CompR), R(P.hits, Use::CompW)}, traceSpec_);
        bounceLoop(P.hits, P.paths, P.queue, from);
        const VkPipeline add = pipe("pt_park.comp:FILM"); for (const auto& [first, count] : parts) { // one sample after the other: within one every pixel is there once
            Push q{}; q.frame = frameAddr(); q.u[0] = first; q.u[1] = count; q.u[2] = open; std::vector<Graph::Ref> u = {R(wfilm_, Use::CompRW), R(film_, Use::CompRW), R(P.ids, Use::CompR)}; if (f_.adapt) u.push_back(R(adapt_, Use::CompRW));
            gr_.pass("add to film", std::move(u), [=, this](VkCommandBuffer c) { bind(c, add, q); vkCmdDispatch(c, (q.u[1] + 63) / 64, 1, 1); });
        }
    }
    gr_.execute(); P.clean = true;
}
} // namespace tb
