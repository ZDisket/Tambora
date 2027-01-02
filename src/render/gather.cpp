#include "render/renderer.h"
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tb {
using gpu::Affine;
// Denoiser 8: Open Image Denoise over the light of several frames. A frame of an animation renders few samples; before it is denoised, each pixel adds
// what the frames before gathered at the same place of the same object (shaders/passes/film_gather.comp). The film's Combined slot is replaced in place,
// so the denoiser and every reader after it see the gathered light. Cameras other than perspective and orthographic: every frame on its own.
// Light seen in shiny surfaces is not shared: reflections slide over a surface that moves, and are fresh in every frame. Things that stand still, a floor or a table, share it from a roughness of 0.3 on: there the reflection moves only with the camera. The film keeps it apart (Frame::shineSlot). Following them (a mirror
// ray, and a search for the pixel that reflected the same point) found them, but in car paint the old light was further off than the noise of 8 samples.
// Motion blur: the middle of the shutter time stands for the frame. The scene is brought there after the last sample, and is compared with the middle of the frame before.
// The second time round the denoised picture is averaged with the denoised pictures of the frames before, moved along with the surfaces: what the denoiser
// makes of few samples is smooth but slightly different in every frame, and that is what flickers. Ultra Speed always, Quality from 32 samples on.
void Renderer::gather(Gathered& G, const Buffer* clean, VkDeviceSize at, Oidn3* next, Push* look) {
    static const auto num = [](const char* n, float d) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : d; }; // for measurements
    static const float frames0 = num("TAMBORA_GATHER_FRAMES", 4), lag0 = num("TAMBORA_GATHER_LAG", 1), rim0 = num("TAMBORA_GATHER_RIM", 2), frames1 = num("TAMBORA_POST_FRAMES", -1), lag1 = num("TAMBORA_POST_LAG", .9f), rim1 = num("TAMBORA_POST_RIM", 8), slack = num("TAMBORA_POST_SLACK", .1f), apart = num("TAMBORA_POST_APART", .25f), shine = num("TAMBORA_POST_SHINE", .5f), rough = num("TAMBORA_GATHER_ROUGH", .6f), roughStill = num("TAMBORA_GATHER_STILL", .3f);
    const float after = frames1 >= 0 ? frames1 : set_.direct != 1 ? (set_.tier == 2 && set_.samples >= 32 ? 2.f : 0.f) /* Quality: for films: calmer glass and edges for a little fine detail */ : set_.samples >= 32 ? 2.f : 8.f, /* with 32 samples and more, 2 frames are about as steady as Cycles with 800 samples, and keep more detail than 4 */ frames = clean ? after : frames0, lag = clean ? lag1 : lag0, rim = clean ? rim1 : rim0; if (after >= 2) sc_.keepPoses = true; if (next || look) sc_.keepPoses = true; if (frames < 2 && !next && !look) { G.valid = f_.cam.type <= gpu::CAM_ORTHO; if (!clean) gathered_ = true; return; }
    const bool blur = f_.flags & gpu::FR_MOTION, can = f_.cam.type <= gpu::CAM_ORTHO && (!blur || g_.caps.rayQuery); if (G.blur != blur) G.valid = false; G.blur = blur; if (blur && can && !clean) middle(); const VkDeviceSize need = VkDeviceSize(w_) * h_ * 64; bool fresh = false;
    for (auto& b : G.buf) if (b.size != need) { g_.destroy(b); b = g_.buffer(need, "gathered light"); fresh = true; }
    Push p{}; p.p[0] = G.buf[0].addr; p.p[1] = G.buf[1].addr; p.p[2] = clean ? clean->addr + at : 0; p.u[1] = done_; p.u[2] = can && G.valid && !fresh && set_.resetHistory != 1; if (next) next3_ = p.u[2] && !restart_; if (next) p.u[2] = 0; /* it wants noise of this frame alone */ p.u[3] = (uint32_t)G.posed; std::memcpy(&p.u[4], &frames, 4); std::memcpy(&p.u[5], &lag, 4); std::memcpy(&p.u[6], &rim, 4); std::memcpy(&p.u[7], &slack, 4); { uint32_t bits[2]; std::memcpy(&bits[0], &apart, 4); std::memcpy(&bits[1], &shine, 4); p.p[4] = bits[0] | uint64_t(bits[1]) << 32; std::memcpy(&bits[0], &rough, 4); std::memcpy(&bits[1], &roughStill, 4); p.p[8] = bits[0] | uint64_t(bits[1]) << 32; }
    // where the points of the meshes in a new pose were in the frame before
    std::vector<uint64_t> was(sc_.meshes.size(), 0); bool any = false; for (size_t k = 0; k < was.size(); k++) if (sc_.meshes[k].was) { was[k] = sc_.meshes[k].wasPos; any = true; }
    if (any && G.posed == sc_.poseSeen) { const size_t bytes = was.size() * 8; if (poses_.size < bytes) { g_.destroy(poses_); poses_ = g_.buffer(bytes, "poses of the frame before"); } g_.write(poses_, 0, was.data(), bytes); p.p[3] = poses_.addr; }
    if (blur && can) p.p[5] = midTable_.addr;
    std::vector<Graph::Ref> a = {Graph::r(film_, Use::CompR), Graph::r(G.buf[1], Use::CompW)}, b = {Graph::r(film_, Use::CompRW), Graph::r(G.buf[0], Use::CompR), Graph::r(G.buf[1], Use::CompRW)}; // the second step reads its neighbours' surfaces and this frame's light, and writes only its own gathered light
    if (adapt_) { a.push_back(Graph::r(adapt_, Use::CompR)); b.push_back(Graph::r(adapt_, Use::CompR)); }
    if (clean) { a.push_back(Graph::r(*clean, Use::CompR)); b.push_back(Graph::r(*clean, Use::CompRW)); }
    if (look) p.p[8] = (p.p[8] >> 32) | (p.p[8] >> 32 << 32); // the same reflections count in every frame, whether a thing stands still or not: else one that stops looks like other light
    full("light of this frame", "film_gather.comp", p, std::move(a), traceSpec_); if (look) { *look = p; return; }
    if (next) { Push q = p; q.p[0] = G.buf[1].addr; q.p[1] = next->in.addr; q.u[0] = 0; q.u[2] = next->counts; std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(G.buf[1], Use::CompR), Graph::r(next->in, Use::CompW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR)); full("denoiser: guides", "film_oidn3.comp", q, std::move(u)); }
    p.u[0] = 1; full("light of the frames before", "film_gather.comp", p, std::move(b), traceSpec_); gr_.execute();
    std::swap(G.buf[0], G.buf[1]); G.valid = can; G.posed = sc_.posed; if (!clean) gathered_ = true;
}
// Denoiser 12: the few samples of this frame go to Open Image Denoise 3, which has seen the frames before and follows the surfaces itself. out: the clean picture, one vec4 a pixel at `at`. false: not here, OIDN 2 does it
bool Renderer::film3() { // Open Image Denoise 3 at the size of the picture ; false: not here
    auto known = [](uint32_t n) { return n == 8 || n == 16 || n == 32; }; const bool counts = known(base_ ? base_ : set_.samples) && known(set_.samples) && oidn3Counts(); if (film3_ && film3_->counts != counts) film3_.reset(); // the network for animations has learned these numbers of samples
    std::string why; if (!film3_) { film3_ = makeOidn3(g_, false, why, counts); if (!film3_) { logf("%s: using Open Image Denoise 2", why.c_str()); return false; } }
    if (film3_->w != w_ || film3_->h != h_) try { GpuTurn turn; film3_->resize(w_, h_, w_, h_); } catch (const Error& e) { film3_.reset(); if (e.code == Err::OutOfMemory) throw; logf("%s: using Open Image Denoise 2", e.what()); return false; }
    if (!counts) ignis_.reset(); else if (!ignisOff_ && !ignisFile().empty()) { // after Open Image Denoise 3, which goes first when memory is short
        if (!ignis_ && !(ignis_ = makeIgnis(g_, ignisFile(), why))) { logf("%s: animations without Ignis", why.c_str()); ignisOff_ = true; }
        if (ignis_) try { ignis_->resize(w_, h_); } catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; dropIgnis(); }
    }
    return true;
}
bool Renderer::dropIgnis() { if (!ignis_) return false; ignis_.reset(); ignisOff_ = true; logf("denoiser: too little GPU memory is left, animations without Ignis"); return true; }
bool Renderer::steady(const Buffer& out, VkDeviceSize at) {
    if (!film3()) return false;
    Oidn3& D = *film3_; gather(past_, nullptr, 0, &D); const bool restart = !next3_; // a new one or a new size begins anew by itself
    Push p{}; p.p[1] = D.in.addr; p.p[2] = D.out.addr; p.p[3] = out.addr + at; p.u[0] = 1; p.u[1] = done_; std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(D.in, Use::CompRW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR));
    static const bool recorded = std::getenv("TAMBORA_CAPTURE_FILM_SPP") != nullptr; p.u[2] = recorded; // for training: the number of samples beside the picture, where the filter does not look
    full("denoiser: noisy picture", "film_oidn3.comp", p, std::move(u)); gr_.pass("Open Image Denoise 3", {Graph::r(D.in, Use::CompR), Graph::r(D.out, Use::CompW)}, [&D, restart](VkCommandBuffer c) { D.record(c, 0, 0, restart); });
    if (ignis_) ignis_->passes(gr_, D, restart);
    std::vector<Graph::Ref> r = {Graph::r(D.out, Use::CompR), Graph::r(D.in, Use::CompR), Graph::r(out, Use::CompW)}; const float strength = set_.upscaleSharpness;
    if (strength > 0) { // crispness
        bool first = restart || !sharpValid_; for (auto& b : sharp_) if (b.size != VkDeviceSize(w_) * h_ * 4) { g_.destroy(b); b = g_.buffer(VkDeviceSize(w_) * h_ * 4, "sharpening: amounts"); first = true; }
        Push q{}; q.p[1] = D.in.addr; q.p[2] = D.out.addr; q.p[3] = sharp_[0].addr; q.p[4] = sharp_[1].addr; q.u[0] = first; std::memcpy(&q.u[1], &strength, 4);
        full("sharpening", "film_sharp.comp", q, {Graph::r(D.out, Use::CompR), Graph::r(D.in, Use::CompR), Graph::r(sharp_[0], Use::CompR), Graph::r(sharp_[1], Use::CompW)}); p.p[4] = sharp_[1].addr; p.u[3] = 1; r.push_back(Graph::r(sharp_[1], Use::CompR)); std::swap(sharp_[0], sharp_[1]);
    }
    sharpValid_ = strength > 0; p.u[0] = 2; full("denoiser: result", "film_oidn3.comp", p, std::move(r)); gr_.execute(); return true;
}
// Denoiser 12, after the first base_ samples: pixels whose light is another one than a frame ago, or that show something for the first time, go on to take more; the others stop (film_more.comp)
void Renderer::more() {
    static const auto num = [](const char* n, float d) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : d; }; static const float from = num("TAMBORA_MORE_FROM", .08f), to = num("TAMBORA_MORE_TO", .25f), sure = num("TAMBORA_MORE_SURE", 4), few = num("TAMBORA_MORE_FEW", .02f), some = num("TAMBORA_MORE_SOME", .1f), cut = num("TAMBORA_MORE_CUT", .6f), dawn = num("TAMBORA_MORE_DAWN", .6f); // for measurements
    const gpu::Frame keep = f_; const VkDeviceSize n = VkDeviceSize(w_) * h_, tiles = VkDeviceSize((w_ + 15) / 16) * ((h_ + 15) / 16) * 48; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); };
    Push p{}; gather(past_, nullptr, 0, nullptr, &p); bool can = p.u[2] && seenValid_;
    for (auto& b : seen_) if (b.size != n * 8) { g_.destroy(b); b = g_.buffer(n * 8, "light of the first samples"); can = false; }
    if (change_.size < tiles) { g_.destroy(change_); change_ = g_.buffer(tiles, "tiles: light against the frame before"); } if (!adapt_ || adapt_.size < n * sizeof(gpu::AdaptPx)) { g_.destroy(adapt_); adapt_ = g_.buffer(n * sizeof(gpu::AdaptPx), "adaptive sampling"); }
    Push q{}; q.p[0] = past_.buf[0].addr; q.p[1] = past_.buf[1].addr; q.p[2] = seen_[0].addr; q.p[3] = seen_[1].addr; q.p[4] = change_.addr; q.p[5] = counters_.addr; q.u[1] = done_; q.u[2] = !can; q.u[3] = set_.samples; std::memcpy(&q.u[4], &from, 4); std::memcpy(&q.u[5], &to, 4); std::memcpy(&q.u[6], &sure, 4);
    auto pass = [&](const char* name, uint32_t mode, std::vector<Graph::Ref> u) { q.u[0] = mode; Push a = q; a.frame = frameAddr(); VkPipeline v = pipe("film_more.comp"); gr_.pass(name, std::move(u), [=, this](VkCommandBuffer c) { bind(c, v, a); vkCmdDispatch(c, (w_ + 15) / 16, (h_ + 15) / 16, 1); }); };
    auto zero = [&] { gr_.pass("reset queues", {R(counters_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 64, 0); }); };
    pass("samples: this frame against the one before", 0, {R(past_.buf[0], Use::CompR), R(past_.buf[1], Use::CompR), R(seen_[0], Use::CompR), R(seen_[1], Use::CompW), R(change_, Use::CompW)});
    uint32_t v[6] = {}; if (can && done_ < set_.samples) {
        f_.adapt = adapt_.addr; g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_); zero(); pass("samples: who needs more", 1, {R(past_.buf[1], Use::CompR), R(seen_[1], Use::CompR), R(change_, Use::CompR), R(counters_, Use::CompRW), R(adapt_, Use::CompW)}); gr_.execute(); g_.read(counters_, 0, v, sizeof v);
    } else gr_.execute();
    std::swap(seen_[0], seen_[1]); seenValid_ = true; f_ = keep; if (f_.flags & gpu::FR_MOTION) g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_);
    const uint32_t need = v[4] + v[5]; if (std::getenv("TAMBORA_MORE_LOG")) logf("more samples: %.2f %% of the pixels (%.2f %% for the most); new in view %.2f %%, other light %.2f %%", 100. * need / n, 100. * v[5] / n, 100. * v[2] / n, 100. * v[3] / n);
    if (!can) return; // nothing to compare with: every pixel takes them all
    if (v[1] && (v[2] > cut * v[1] || v[5] > dawn * v[1])) { restart_ = true; return; } // a cut that nobody announced, or all of the light is another: what the filter remembers would only be in the way
    if (need < few * n) { active_ = 0; f_.adapt = 0; return; }
    if (need < some * n) set_.samples = std::min(set_.samples, 2 * base_); // every further sample costs a round over the whole picture, however few pixels take part
    f_.adapt = adapt_.addr; enough();
}
// The pixels that have the samples they were to get stop
void Renderer::enough() {
    Push q{}; q.p[1] = past_.buf[1].addr; q.p[5] = counters_.addr; q.u[0] = 2; q.u[1] = done_; g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_); q.frame = frameAddr(); gr_.pass("reset queues", {Graph::r(counters_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 64, 0); });
    VkPipeline v = pipe("film_more.comp"); gr_.pass("samples: enough", {Graph::r(adapt_, Use::CompRW), Graph::r(counters_, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, v, q); vkCmdDispatch(c, (w_ + 15) / 16, (h_ + 15) / 16, 1); }); gr_.execute(); g_.read(counters_, 0, &active_, 4); activeParts_ = 2ull * active_;
}
// Motion blur: where every instance was at the middle of the frame before (midTable_), and the scene and the camera at the middle of this one
void Renderer::middle() {
    if (midDone_) { // a second time in this frame: after more samples
        std::vector<Affine> mid(sc_.insts.size()); for (size_t i = 0; i < mid.size(); i++) mid[i] = sc_.insts[i].toWorld; sc_.posesAt(.5f, mid); if (sc_.camMover) f_.cam.toWorld = sc_.camMover->at(.5); f_.worldToCam = camInverse(f_.cam.toWorld); f_.worldToCamPrev = midPrev_; f_.cam.frustumPrev = midPrevFrustum_;
        f_.shutterTime = .5f; sc_.buildTlas(.5f); g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_); return;
    }
    midDone_ = true; midPrev_ = midCam_; midPrevFrustum_ = midFrustum_;
    // An instance is the same as in the frame before when the host says that it stood where the one with its number stood at the opening of that shutter
    const size_t n = sc_.insts.size(); std::vector<Affine> mid(n), open(n), table(std::max<size_t>(n, 1)); for (size_t i = 0; i < n; i++) mid[i] = open[i] = sc_.insts[i].toWorld; sc_.posesAt(.5f, mid);
    for (size_t i = 0; i < n; i++) if (i < midOpen_.size() && !std::memcmp(&sc_.insts[i].toWorldPrev, &midOpen_[i], sizeof(Affine))) table[i] = mid_[i];
    const size_t bytes = table.size() * sizeof(Affine); if (midTable_.size < bytes) { g_.destroy(midTable_); midTable_ = g_.buffer(bytes, "instances of the frame before"); } g_.write(midTable_, 0, table.data(), bytes); mid_ = std::move(mid); midOpen_ = std::move(open);
    if (sc_.camMover) f_.cam.toWorld = sc_.camMover->at(.5); f_.worldToCam = camInverse(f_.cam.toWorld); f_.worldToCamPrev = midCam_; f_.cam.frustumPrev = midFrustum_; midCam_ = f_.worldToCam; midFrustum_ = f_.cam.frustum;
    f_.shutterTime = .5f; sc_.buildTlas(.5f); g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_);
}
} // namespace tb
