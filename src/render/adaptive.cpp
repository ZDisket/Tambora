// Adaptive sampling and the final denoise. Pixels take samples 0, 1, 2, ... without gaps until they stop, so every pixel keeps a full Sobol prefix.
#include "render/renderer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
namespace tb {
void Renderer::beginAdaptive() {
    // Stills of tiers 1 and 2 stop pixels only if the denoised picture is judged. Not with light gathered from other frames or lighting at half resolution: there pixels share their samples
    const bool still = (set_.tier == 1 || set_.tier == 2) && set_.noiseAfterDenoising && set_.samples >= 24 && finalRender() && !gather_ && !rtLowres();
    spread_ = set_.noiseAfterDenoising == 4 && still && !reconstruct_ && !sc_.hasCatcher; if (set_.noiseAfterDenoising == 4 && !spread_) { set_.noiseAfterDenoising = 0; set_.samples = std::max(set_.minSamples, 1u); set_.noiseThreshold = 0; }
    if (reconstruct_ || (set_.tier != 3 && !still)) { set_.noiseAfterDenoising = 0; set_.samplesOverMean = 0; }
    // 2: judged by the denoiser itself, which takes 20 to 30 ms per look: from 64 samples on, and only if it can read our memory. Else rule 1 with a limit that shrinks as the samples grow
    const uint32_t rule = set_.noiseAfterDenoising; judged_ = rule >= 2 && still && set_.samples >= 64 && set_.noiseThreshold > 0 && (set_.denoiser == 2 || set_.denoiser == 3) && oidn_.available() && oidn_.sharing() && !sc_.hasCatcher;
    if (rule == 3 && !judged_) set_.noiseAfterDenoising = 0, set_.noiseThreshold = 0; else if (rule == 2 && !judged_) { set_.noiseAfterDenoising = 1; if (set_.noiseThreshold > 0) set_.noiseThreshold = .01f * std::sqrt(32.f / std::max(set_.samples, 1u)); set_.minSamples = (set_.samples / 2 + 3) & ~3u; }
    const bool denoising = set_.denoiser == ~0u || set_.denoiser == 2 || set_.denoiser == 3;
    if (set_.noiseAfterDenoising && !spread_ && (!denoising || !oidn_.available())) {
        g_.note("Stopping clean pixels early requires Open Image Denoise. Rendering to the sample limit.");
        set_.noiseThreshold = 0;
    }
    active_ = restActive_ = w_ * h_; activeParts_ = 2ull * active_; pixelSamples_ = 0; f_.adapt = f_.rest = 0; const float th = set_.noiseThreshold; if ((set_.tier != 3 && !still) || !(th > 0) || set_.samples < 8 || sc_.hasCatcher) /* the error estimate knows the picture only, not the shadow a catcher adds to it */ { if (!base_) g_.destroy(adapt_); g_.destroy(rest_); return; }
    // Cycles' rule for the automatic minimum: 64 samples at 0.01, 32 at 0.1
    minSamples_ = set_.minSamples ? set_.minSamples : (uint32_t)std::ceil(16 / std::pow(std::min(th, 1.f), 0.3f)); minSamples_ = (std::max(minSamples_, 4u) + 3) & ~3u; if (judged_) minSamples_ = (set_.samples / (set_.samples >= 512 ? 8 : 4) + 3) & ~3u; if (spread_) minSamples_ = std::max(8u, (set_.minSamples / 4 + 3) & ~3u); nextCheck_ = minSamples_;
    const VkDeviceSize n = (VkDeviceSize)w_ * h_ * sizeof(gpu::AdaptPx); if (!adapt_ || adapt_.size < n) { g_.destroy(adapt_); adapt_ = sc_.withShrink([&] { return g_.buffer(n, "adaptive sampling"); }); }
    g_.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdFillBuffer(c, adapt_.buf, 0, VK_WHOLE_SIZE, 0); Gpu::barrierAll(c); }); f_.adapt = adapt_.addr;
    // The sharp ray, and the light samples with the diffuse ray: two parts of a sample whose noise sits in different places. Counted apart where nothing else needs to know which light is whose
    static const bool whole = std::getenv("TAMBORA_WHOLE_SAMPLES"); /* for measurements */
    if (spread_ && !whole && !f_.lightGroupCount && f_.shineSlot == ~0u && !glow() && !dims() && !(f_.flags & gpu::FR_SSS && sc_.hasMedia())) try {
        const VkDeviceSize k = (VkDeviceSize)w_ * h_ * (sizeof(gpu::RestPx) + (f_.filmPasses ? sizeof(gpu::RestLight) : 0)); if (!rest_ || rest_.size < k) { g_.destroy(rest_); rest_ = g_.buffer(k, "light of the diffuse rays"); }
        g_.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdFillBuffer(c, rest_.buf, 0, VK_WHOLE_SIZE, 0); Gpu::barrierAll(c); }); f_.rest = rest_.addr;
    } catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; }
    if (!f_.rest) g_.destroy(rest_); if (spread_ && std::getenv("TAMBORA_TIMINGS")) logf("samples counted in two parts: %s (groups %u, passes %u, shine %u, media %d %d)", f_.rest ? "yes" : "no", f_.lightGroupCount, f_.filmPasses, f_.shineSlot, glow(), dims());
}
bool Renderer::adaptive() { // recorded after every sample; done_ counts it already. True: the pixels that go on were counted, adaptiveResult() reads the number once the work is done
    if (base_ || !f_.adapt || done_ >= set_.samples) return false; auto cls = [](uint32_t k) { return !(__builtin_popcount(k & 0xaaaaaaaau) & 1); }; const bool after = set_.noiseAfterDenoising;
    Push pu{}; pu.p[0] = resolve_.addr; pu.p[3] = counters_.addr; pu.u[1] = done_; std::memcpy(&pu.u[2], &set_.noiseThreshold, 4); pu.u[3] = after ? 3 : 1; pu.u[4] = after; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); };
    const float edge = .25f, top = 4; std::memcpy(&pu.u[5], &edge, 4); std::memcpy(&pu.u[6], &top, 4);
    auto go = [&](uint32_t mode, std::vector<Graph::Ref> u) { pu.u[0] = mode; u.push_back(R(adapt_, mode == 1 ? Use::CompR : Use::CompRW)); u.push_back(R(film_, Use::CompR)); if (f_.rest) u.push_back(R(rest_, Use::CompRW)); full("adaptive", "adapt.comp", pu, std::move(u)); };
    if (cls(done_ - 1) != cls(done_)) go(0, {}); if (done_ < nextCheck_) return false; if (spread_) return spread(); if (judged_) return judge();
    go(1, {R(resolve_, Use::CompW)}); gr_.pass("reset queues", {R(counters_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 64, 0); }); go(2, {R(resolve_, Use::CompR), R(counters_, Use::CompRW)}); return true;
}
// What the denoiser leaves of the noise: it denoises each half of the samples, and where the two pictures agree the finished one needs no more samples
bool Renderer::judge() {
    gr_.execute(); auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const VkDeviceSize k = (VkDeviceSize)w_ * h_ * 16; std::string why; bool ok = true; const auto t = std::chrono::steady_clock::now();
    auto go = [&](uint32_t mode, Push pu, std::vector<Graph::Ref> u) { pu.p[3] = counters_.addr; pu.u[0] = mode; pu.u[1] = done_; u.push_back(R(adapt_, mode == 5 ? Use::CompRW : Use::CompR)); u.push_back(R(film_, Use::CompR)); full("adaptive", "adapt.comp", pu, std::move(u)); };
    try {
        for (uint32_t half = 0; half < 2 && ok; half++) { // the first result waits in the scratch buffer
            Gpu::Exported& m = images(); Push pu{}; pu.p[0] = m.b.addr; pu.u[3] = half; go(3, pu, {R(m.b, Use::CompW)});
            for (uint32_t i = 1; i < 3; i++) { Push pr{}; pr.p[0] = m.b.addr + i * k; pr.u[1] = i == 1 ? gpu::FS_ALBEDO : gpu::FS_NORMAL; pr.u[3] = i == 1 ? 0 : 6; pr.u[4] = done_; full("resolve", "film_resolve.comp", pr, {R(film_, Use::CompR), R(m.b, Use::CompW), R(adapt_, Use::CompR)}); }
            gr_.pass("denoiser hand-over", {}, [this, &m](VkCommandBuffer cb) { g_.handOver(cb, m, false); }); gr_.execute();
            if ((ok = oidn_.runShared(w_, h_, m, true, why))) {
                gr_.pass("denoiser hand-over", {}, [this, &m](VkCommandBuffer cb) { g_.handOver(cb, m, true); });
                if (!half) gr_.pass("adaptive", {R(m.b, Use::XferR), R(resolve_, Use::XferW)}, [this, &m, k](VkCommandBuffer cb) { VkBufferCopy r{3 * k, 0, k}; vkCmdCopyBuffer(cb, m.b.buf, resolve_.buf, 1, &r); });
                else { Push p4{}; p4.p[0] = p4.p[1] = resolve_.addr; p4.p[2] = m.b.addr + 3 * k; go(4, p4, {R(resolve_, Use::CompRW), R(m.b, Use::CompR)}); }
                gr_.execute();
            }
        }
    } catch (const Error& e) { gr_.drop(); if (e.code != Err::OutOfMemory) throw; ok = false; }
    if (std::getenv("TAMBORA_TIMINGS")) gr_.addTiming("early stop judged", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    if (!ok) { nextCheck_ = ~0u; return false; } // no memory for it: every pixel takes all samples
    gr_.pass("reset queues", {R(counters_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 64, 0); });
    Push pu{}; pu.p[0] = resolve_.addr; const float th = set_.noiseThreshold * 255; std::memcpy(&pu.u[2], &th, 4); pu.u[3] = 8; go(5, pu, {R(resolve_, Use::CompR), R(counters_, Use::CompRW)}); return true;
}
// The noise of N samples per pixel with fewer of them: more where the noise is, less elsewhere. Squared noise of the picture: the sum of s^2 / n over the pixels, s: how much one sample scatters. For a given
// number of samples that is least with n in proportion to s. (Stopping where the noise falls below a limit, as Cycles does, gives n in proportion to s^2: noise of the same height everywhere, but no less of it.)
bool Renderer::spread() {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; if (!scatter_) scatter_ = g_.buffer(768, "scatter of the pixels");
    auto go = [&](uint32_t mode, Push pu, std::vector<Graph::Ref> u) { pu.p[0] = resolve_.addr; pu.p[1] = scatter_.addr; pu.p[3] = counters_.addr; pu.u[0] = mode; pu.u[1] = done_; const Use a = mode == 8 ? Use::CompRW : Use::CompR; u.push_back(R(adapt_, a)); if (f_.rest) u.push_back(R(rest_, a)); full("adaptive", "adapt.comp", pu, std::move(u)); };
    gr_.pass("reset bins", {R(scatter_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, scatter_.buf, 0, 768, 0); });
    go(6, {}, {R(film_, Use::CompR), R(resolve_, Use::CompW)}); Push p7{}; p7.u[3] = 4; go(7, p7, {R(resolve_, Use::CompRW), R(scatter_, Use::CompRW)}); gr_.execute();
    uint32_t open[64], shut[64], kept[64]; g_.read(scatter_, 0, open, 256); g_.read(scatter_, 256, shut, 256); g_.read(scatter_, 512, kept, 256); double scat[64], n = 0, s1 = 0, s2 = 0, noise = 0;
    for (int i = 0; i < 64; i++) { const double s = scat[i] = std::exp2((i + .5) / 4 - 4), c = double(open[i]) + shut[i]; n += c; s1 += c * s; s2 += c * s * s; noise += kept[i] * std::exp2((i + .5) / 2 - 12); }
    // k: samples per unit of s, for the noise of minSamples everywhere, with at most `cap` per pixel. What that costs from here on: a sample of the whole picture has a price even if hardly a pixel takes part
    const double goal = s2 / set_.minSamples; static const double base = [] { const char* e = std::getenv("TAMBORA_SPREAD_BASE"); return e ? std::atof(e) : .35; }(); double best = 1e30, hi = 0; uint32_t cap = set_.samples;
    for (uint32_t c = std::max(done_ + 1, 8u); c <= set_.samples; c += std::max(1u, c / 16)) {
        auto each = [&](double k, int i) { return std::clamp(k * scat[i], (double)done_, (double)c); }; auto left = [&](double k) { double e = noise; for (int i = 0; i < 64; i++) e += open[i] * scat[i] * scat[i] / each(k, i); return e; };
        double a = 0, b = 1e6; for (int i = 0; i < 50; i++) { const double k = (a + b) / 2; (left(k) > goal ? a : b) = k; } if (left(b) > goal * 1.001 && c + std::max(1u, c / 16) <= set_.samples) continue; // so few cannot do it
        double m = 0; for (int i = 0; i < 64; i++) m += open[i] * (each(b, i) - done_); const double t = base * (c - done_) + (1 - base) * m / n; if (t < best) best = t, hi = b, cap = c;
    }
    if (done_ == minSamples_) { // Worth it?
        const double even = set_.minSamples - done_; if (std::getenv("TAMBORA_TIMINGS")) logf("samples where the noise is: %.2f of the time, at most %u samples; at best %.2f times fewer", best / even, cap, s1 > 0 ? s2 * n / (s1 * s1) : 1);
        if (best > .93 * even) { mergeParts(); spread_ = false; f_.adapt = 0; set_.samples = set_.minSamples; nextCheck_ = ~0u; return false; } //
    }
    gr_.pass("reset queues", {R(counters_, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 64, 0); });
    Push p8{}; const float k = (float)hi; std::memcpy(&p8.u[2], &k, 4); if (restActive_ < .02 * w_ * h_) p8.u[3] = 1; p8.u[4] = cap; go(8, p8, {R(resolve_, Use::CompR), R(counters_, Use::CompRW)}); return true;
}
// The light that was counted apart joins the picture, weighted for the samples behind each
void Renderer::mergeParts() {
    if (!f_.rest) return; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; Push pu{}; pu.p[0] = resolve_.addr; pu.p[3] = counters_.addr; pu.u[0] = 9; pu.u[1] = done_; std::vector<Graph::Ref> u = {R(film_, Use::CompRW), R(rest_, Use::CompR)}; if (f_.adapt) u.push_back(R(adapt_, Use::CompR));
    full("adaptive", "adapt.comp", pu, std::move(u)); gr_.execute(); f_.rest = 0;
}
void Renderer::adaptiveResult() {
    const uint32_t was = active_; uint32_t v[3]; g_.read(counters_, 32, v, sizeof v); active_ = v[0]; activeParts_ = 2ull * active_; if (spread_ && f_.rest) { activeParts_ = (uint64_t)v[1] + v[2]; restActive_ = v[2]; }
    if (std::getenv("TAMBORA_TIMINGS")) logf("adaptive: %u samples, %.2f %% of the pixels were active, mean %.1f samples per pixel, %u pixels go on", done_, 100.0 * was / ((double)w_ * h_), pixelSamples_ / ((double)w_ * h_), active_);
    // The hardest pixels alone do not go on for long: while the rest waits, each of their samples still costs a whole pass over the queues
    if (set_.samplesOverMean > 0 && done_ * (double)w_ * h_ >= double(set_.samplesOverMean) * pixelSamples_) active_ = 0;
    if (spread_) { if (active_ < .02 * w_ * h_) active_ = 0; /* a pass for so few pixels costs more than it brings */ nextCheck_ = done_ + std::max(4u, done_ / 8 & ~3u); }
    else if (judged_) nextCheck_ = nextCheck_ < set_.samples / 4 ? (set_.samples / 4 + 3) & ~3u : nextCheck_ < set_.samples / 2 ? (set_.samples / 2 + 3) & ~3u : ~0u; // looks at a quarter and at half of the samples, from 512 on at an eighth too
    else if (set_.tier < 3) nextCheck_ = done_ + std::max(4u, set_.samples / 8 & ~3u); // whole groups of four: both halves then hold the same number of samples
    else if (set_.noiseAfterDenoising) { // a look costs little against the samples it saves here: every quarter more
        nextCheck_ = done_ + std::max(8u, done_ / 4 & ~7u);
    } else nextCheck_ = done_ + std::max(16u, done_ / 8 & ~15u); // rarer later on: every look is another chance to stop by luck
}

void Renderer::denoise() {
    if (reconstruct_) { if (!filtered_) reconstruct(); return; }
    const uint32_t d = set_.denoiser == ~0u ? (set_.tier == 3 ? 2u : 0u) : set_.denoiser; if (d < 2 || d > 3 || rtLive() || !clean_.empty()) return; std::string why;
    if (!oidn_.available(&why)) { g_.note("The picture is not denoised: " + why); return; }
    const auto t = std::chrono::steady_clock::now(); const VkDeviceSize k = (VkDeviceSize)w_ * h_ * 16; const auto took = [&] { gr_.addTiming("denoise", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); };
    const auto keep = [&](uint64_t images) { std::vector<float> more; const float* v = resolveView(0, 0, 11, more, images); clean_.resize((size_t)w_ * h_ * 4); copyBig(clean_.data(), v, k); };
    const auto roomy = [&](auto&& f) { // true: done. Too little memory: once more with that of the rays
        for (bool again = false;; again = true) { try { if (f()) return true; if (!oidn_.tight()) return false; } catch (const Error& e) { gr_.drop(); clean_.clear(); if (e.code != Err::OutOfMemory) throw; } catch (const std::bad_alloc&) { gr_.drop(); clean_.clear(); return false; } if ((again || !spare()) && !dropIgnis()) return false; } };
    if (steady_ && !gathered_) {
        if (roomy([&] { if (!images3_) images3_ = g_.buffer(4 * k, "denoiser images"); if (!steady(images3_, 3 * k)) return false;
            Push pu{}; pu.p[0] = images3_.addr; pu.u[1] = gpu::FS_COMBINED; pu.u[3] = 1; pu.u[4] = done_; std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(images3_, Use::CompW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR)); full("resolve", "film_resolve.comp", pu, std::move(u)); keep(images3_.addr); return true; })) { sc_.poseSeen = sc_.posed; took(); return; }
        film3_.reset(); ignis_.reset(); g_.destroy(images3_);
    }
    if (gather_ && !gathered_ && !rtLive()) roomy([&] { gather(past_, nullptr, 0); return true; }); // without room for it every frame stays on its own
    std::vector<float> c, a, n; const uint32_t look = f_.catcherSlot != ~0u ? 9 : 1;
    if (oidn_.sharing() && !roomy([&] { // the filter reads and writes our GPU memory
            Gpu::Exported& m = images(); const uint32_t in[3][2] = {{gpu::FS_COMBINED, look}, {gpu::FS_ALBEDO, 0}, {gpu::FS_NORMAL, 6}};
            for (uint32_t i = 0; i < 3; i++) { Push pu{}; pu.p[0] = m.b.addr + i * k; pu.u[1] = in[i][0]; pu.u[3] = in[i][1]; pu.u[4] = done_; std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(m.b, Use::CompW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR)); full("resolve", "film_resolve.comp", pu, std::move(u)); }
            gr_.pass("denoiser hand-over", {}, [this, &m](VkCommandBuffer cb) { g_.handOver(cb, m, false); }); gr_.execute(); if (!oidn_.runShared(w_, h_, m, d == 3, why)) { g_.destroy(m); return false; }
            gr_.pass("denoiser hand-over", {}, [this, &m](VkCommandBuffer cb) { g_.handOver(cb, m, true); }); if (gather_) gather(pastClean_, &m.b, 3 * k); keep(m.b.addr); return true; })) g_.destroy(images_); // anything wrong: the way through the processor below
    std::string slow; if (clean_.empty()) try { resolve(gpu::FS_COMBINED, 0, look, c); resolve(gpu::FS_ALBEDO, 0, 0, a); resolve(gpu::FS_NORMAL, 0, 6, n); if (oidn_.run(w_, h_, c, a, n, d == 3, why, &slow)) clean_ = std::move(c); }
    catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; why = e.what(); } catch (const std::bad_alloc&) { why = "out of system memory"; } // the noisy picture is better than none
    oidn_.rest(); if (gather_) { sc_.poseSeen = sc_.posed; }
    if (clean_.empty()) { g_.note("The picture is not denoised: " + why); return; } took();
    if (!slow.empty()) g_.note("The processor denoised the picture, which takes much longer (" + slow + "). Close other programs that use the graphics card, or lower the resolution" + (steady_ ? ". The filter over time was left out: the film may flicker here" : ""));
}
} // namespace tb
