// Tiers 1 and 2: resampled direct and indirect light on top of the raster visibility.
// Accumulation (many samples): independent frames, spatial reuse only, paths followed to the end by the tier 3 wavefront, so the average converges to tier 3.
#include "renderer.h"
#include "realtime.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>

namespace tb {
using namespace gpu;
enum { CntNext = 0, CntShadow = 1, CntSss = 2, CntCur = 3, CntS = 8, CntG = 9, CntAgain = 10, CntTail = 11, CntSpare = 12, CntWide = 13 }; // CntWide: arguments only, for queues of few paths (lib/path.glsl)

static const uint32_t SORTED = 10, FEW = 4; // bounces whose paths are sorted by material: deeper ones have too few to pay for it. With rtDeep after FEW already, where few are left by then (RtState::sorted)
static const uint32_t MAT_WORDS = 32; // mean room for closures per pixel (bsdf_store.glsl); pixels that find none left run their material twice
void RtState::releaseLive(Gpu& g) { for (Buffer* b : {&steps, &poses, &sfilm, &lit, &color, &dof, &taa[0], &taa[1], &cache, &cacheAcc, &own[0], &own[1], &ownTmp[0], &ownTmp[1], &surf[1], &di[1], &gi[1]}) g.destroy(*b); for (int k = 0; k < ImgCount; k++) if (img[k]) { g.removeStorageImage(slot[k]); g.destroy(img[k]); } dn.reset(); if (coming.valid()) coming.get(); oidn.reset(); g.destroy(clean); up.release(g); dnKind = ~0u; lw = lh = 0; drop = true; dupMade = false; }
std::vector<Buffer*> RtState::pixel() { return {&surf[0], &gbuf, &di[0], &gi[0], &x2, &rays, &vis, &emitK, &tail, &qG, &hitsB, &tailPaths, &tailQ, &glow, &mat, &medT, &medPaths, &fog, &fogHist[0], &fogHist[1], &shadow2, &exits}; }
void RtState::release(Gpu& g) { releaseLive(g); for (Buffer* b : pixel()) g.destroy(*b); for (Buffer* b : {&tiles, &tileOf, &litLow, &pick}) g.destroy(*b); w = h = tw = th = 0; }
void RtState::destroy(Gpu& g) { release(g); for (Buffer* b : {&frame, &frameTail, &frameSharp, &frameGlow, &pairs, &quads, &counters2, &probe}) g.destroy(*b); }

// Random matching with Gaussian distances on a torus: partner(partner(p)) = p
static std::vector<uint32_t> pairTable() {
    const int N = RT_PAIR_SIZE, T = RT_PAIR_TILES; std::vector<uint32_t> out((size_t)N * N * T); std::mt19937 rng(7); std::normal_distribution<double> nd(0, 12);
    for (int t = 0; t < T; t++) {
        std::vector<int> order(N * N), mate(N * N, -1); for (int i = 0; i < N * N; i++) order[i] = i; for (int i = N * N - 1; i > 0; i--) std::swap(order[i], order[rng() % (i + 1)]);
        auto set = [&](int i, int dx, int dy) { const int x = i % N, y = i / N, j = ((y + dy) & (N - 1)) * N + ((x + dx) & (N - 1)); if (j == i || mate[j] >= 0) return false; mate[i] = j; mate[j] = i; out[(size_t)t * N * N + i] = uint32_t(dx + 32768) | uint32_t(dy + 32768) << 16; out[(size_t)t * N * N + j] = uint32_t(32768 - dx) | uint32_t(32768 - dy) << 16; return true; };
        for (int i : order) if (mate[i] < 0) {
            bool ok = false; for (int k = 0; k < 64 && !ok; k++) { const int dx = (int)std::lround(std::clamp(nd(rng), -48., 48.)), dy = (int)std::lround(std::clamp(nd(rng), -48., 48.)); ok = (dx || dy) && set(i, dx, dy); }
            for (int r = 1; r < N / 2 && !ok; r++) for (int dy = -r; dy <= r && !ok; dy++) for (int dx = -r; dx <= r && !ok; dx += std::abs(dy) == r ? 1 : 2 * r) ok = set(i, dx, dy); // nearest pixel still free
            if (!ok) { mate[i] = i; out[(size_t)t * N * N + i] = 32768u | 32768u << 16; }
        }
    }
    return out;
}

// Each tile is a partition into groups of four. One 64-bit entry per group:
// root x,y, then three signed byte offsets on the torus. Repeating the roots
// over the screen produces one owner per pixel, including across tile seams.
static std::vector<uint32_t> quadTable() {
    constexpr int N = RT_PAIR_SIZE;
    static_assert(N <= 128 && !(N & (N - 1)));
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0, 9.8); // mean pair distance close to pairTable
    std::vector<uint32_t> out;
    for (unsigned t = 0; t < RT_PAIR_TILES; ++t) {
        std::vector<int> order(N * N), used(N * N);
        for (int i = 0; i < N * N; i++) order[i] = i;
        for (int i = N * N - 1; i > 0; i--) std::swap(order[i], order[rng() % (i + 1)]);
        std::vector<uint64_t> groups;
        for (int i : order) if (!used[i]) {
            const int x = i % N, y = i / N;
            uint64_t group = x | (y << 8);
            int n = 1;
            used[i] = 1;
            auto take = [&](int dx, int dy) {
                int j = ((y + dy) & (N - 1)) * N + ((x + dx) & (N - 1));
                if (used[j]) return;
                used[j] = 1;
                group |= (uint64_t(uint8_t(dx)) | (uint64_t(uint8_t(dy)) << 8)) << (16 * n++);
            };
            for (int k = 0; k < 192 && n < 4; k++) {
                int dx = int(std::lround(std::clamp(nd(rng), -40., 40.)));
                int dy = int(std::lround(std::clamp(nd(rng), -40., 40.)));
                take(dx, dy);
            }
            // Visit all remaining positions, including the antipodal row and column.
            for (int r = 1; r <= N / 2 && n < 4; r++)
                for (int dy = -r; dy <= r && n < 4; dy++)
                    for (int dx = -r; dx <= r && n < 4; dx += std::abs(dy) == r ? 1 : 2 * r)
                        take(dx, dy);
            groups.push_back(group);
        }
        // Keep nearby G-buffer loads in the same workgroup.
        std::sort(groups.begin(), groups.end(), [](uint64_t a, uint64_t b) { return uint16_t(a) < uint16_t(b); });
        for (uint64_t g : groups) { out.push_back(uint32_t(g)); out.push_back(uint32_t(g >> 32)); }
    }
    return out;
}

// How long the light samples a pixel keeps from frame to frame may live, in frames. Long, there is less noise, but it stands still: every denoiser takes it for something the picture shows,
// and leaves blotches (Quality, camera on the move, error of the denoised picture with 20 and 10 frames -> 1: Classroom 4.7 -> 3.8, Barbershop 4.7 -> 3.8, Open Image Denoise's full model 5.3 -> 3.7).
static void rtCaps(RtFrame& rf, bool denoised, bool changed) {
    rf.capDI = denoised ? 1 : changed ? 4 : 20; rf.capGI = denoised ? 1 : changed ? 3 : 10;
    if (const char* e = std::getenv("TAMBORA_CAPS")) { unsigned d, g; if (std::sscanf(e, "%u,%u", &d, &g) == 2) { rf.capDI = d; rf.capGI = g; } } // for measurements
}

static uint32_t restirOptions(uint32_t flags) {
    if (const char* e = std::getenv("TAMBORA_RESTIR")) return uint32_t(std::strtoul(e, nullptr, 0)) & (RX_QUADS | RX_DUP);
    return ((flags & RTS_COMPAT) ? RX_QUADS : 0u) | ((flags & RTS_DUP) ? RX_DUP : 0u);
}

// Stills of tiers 1 and 2 that end their later bounces in the light cache: a setting, on by default in the add-on (dim corners next to thin walls come out a few percent brighter)
bool Renderer::stillCache() const {
    static const char* env = std::getenv("TAMBORA_STILL_CACHE"); /* 1 or 0 for measurements */ const bool on = env ? *env == '1' : (f_.flags & FR_LIGHT_CACHE) != 0;
    return on && (set_.tier == 1 || set_.tier == 2) && !(rt_ && rt_->live) && !f_.lightGroupCount && !sc_.hasCatcher && set_.indirect > 1;
}
void Renderer::rtAllocate() {
    RtState& R = *rt_; if (!R.pairs) { const auto make = [&](Buffer& b, VkDeviceSize size, const char* name) { if (!b) b = g_.buffer(size, name, Mem::Upload); }; // each one asked for: a try before may have run out of memory half way
        make(R.frame, sizeof(RtFrame), "realtime constants"); make(R.frameTail, sizeof(Frame), "frame constants (tail)"); make(R.frameSharp, sizeof(Frame), "frame constants (sharp)"); make(R.frameGlow, sizeof(Frame), "frame constants (media)"); static const std::vector<uint32_t> pairs = pairTable(); /* 10 ms of work, the same for every renderer */ R.pairs = g_.upload(pairs, "pixel pairs"); }
    const VkDeviceSize n = (VkDeviceSize)w_ * h_; if (R.live && (R.lw != w_ || R.lh != h_)) {
        auto keep = std::move(R.oidn); auto way = std::move(R.coming); R.releaseLive(g_); R.oidn = std::move(keep); R.coming = std::move(way); try { // it takes another size by itself, and starting it takes long
            R.surf[1] = g_.buffer(n * sizeof(Surf), "surfaces (previous)"); R.di[1] = g_.buffer(n * sizeof(ResDI), "light reservoirs (previous)"); R.gi[1] = g_.buffer(n * sizeof(ResGI), "indirect reservoirs (previous)"); R.sfilm = g_.buffer(n * 16 * SF_SLOTS, "sharp light"); R.lit = g_.buffer(n * 32, "resampled light");
            R.color = g_.buffer(n * 16, "composed frame"); R.steps = g_.buffer(n * 8, "steps of bent surfaces"); for (auto& b : R.taa) b = g_.buffer(n * 16, "antialiasing history"); R.cache = g_.buffer(sizeof(CacheCell) << CACHE_BITS, "light cache"); R.cacheAcc = g_.buffer(16ull << CACHE_BITS, "light cache deposits");
            const VkFormat fm[RtState::ImgCount] = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8_UNORM}; static const char* nm[] = {"motion", "normal and roughness", "view depth", "diffuse light", "specular light", "diffuse light (filtered)", "specular light (filtered)", "history confidence"};
            for (int k = 0; k < RtState::ImgCount; k++) { R.img[k] = g_.image(w_, h_, fm[k], VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, nm[k]); R.slot[k] = g_.addStorageImage(R.img[k]); }
        } catch (...) { R.releaseLive(g_); throw; } R.lw = w_; R.lh = h_; }
    if (R.still && !R.cacheAcc) { if (!R.cache) R.cache = g_.buffer(sizeof(CacheCell) << CACHE_BITS, "light cache"); R.cacheAcc = g_.buffer(16ull << CACHE_BITS, "light cache deposits"); }
    if ((dims() ? R.live : glow()) && R.glow.size < n * 16) { g_.destroy(R.glow); R.glow = g_.buffer(n * 16, "light of media"); }
    if (dims() && R.medT.size < n * 16) { g_.destroy(R.medT); R.medT = g_.buffer(n * 16, "what media leave of surfaces"); }
    const VkDeviceSize half = ((VkDeviceSize)(w_ + 1) / 2) * ((h_ + 1) / 2), paths = R.live ? half : n; if (dims() && R.live && (R.fog.size < half * 16 || std::end(R.fogHist)[-1].size < half * 16)) { g_.destroy(R.fog); R.fog = g_.buffer(half * 16, "bounced light in media"); for (auto& b : R.fogHist) { g_.destroy(b); b = g_.buffer(half * 16, "bounced light in media (history)"); } R.drop = true; }
    if (dims() && R.medPaths.size < paths * 64) { g_.destroy(R.medPaths); R.medPaths = g_.buffer(paths * 64, "paths scattered by media"); }
    const uint32_t groups = R.live ? 0 : f_.lightGroupCount; if (R.w == w_ && R.h == h_ && R.groups >= groups) return; for (Buffer* b : {&R.surf[0], &R.gbuf, &R.di[0], &R.gi[0], &R.x2, &R.rays, &R.vis, &R.emitK, &R.tail, &R.qG, &R.hitsB, &R.tailPaths, &R.tailQ, &R.mat}) g_.destroy(*b); R.w = R.h = 0;
    try {
        R.surf[0] = g_.buffer(n * sizeof(Surf), "surfaces"); R.gbuf = g_.buffer(n * sizeof(GBuf), "G-buffer"); R.di[0] = g_.buffer(n * sizeof(ResDI), "light reservoirs"); R.gi[0] = g_.buffer(n * sizeof(ResGI), "indirect reservoirs");
        R.x2 = g_.buffer(n * sizeof(X2), "indirect vertices"); R.rays = g_.buffer(n * 64, "indirect rays"); R.vis = g_.buffer(n * 24, "pair visibility"); R.emitK = g_.buffer(n * 12, "emission ratios"); R.tail = g_.buffer(n * 16 * (1 + groups), "tail light"); R.qG = g_.buffer(n * 4, "queue G"); R.hitsB = g_.buffer(n * 20, "secondary hits"); R.tailPaths = g_.buffer(n * 64, "tail paths"); R.tailQ = g_.buffer(n * 4, "tail queue");
    } catch (...) { R.release(g_); throw; }
    // Only saves time, so it must not take memory others need (the denoiser comes later): without it rt_shade runs the materials again
    if (const VkDeviceSize need = n * 4 * (1 + MAT_WORDS); g_.headroom() > 3 * need) try { R.mat = g_.buffer(need, "closures of the pixels"); } catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; }
    R.w = w_; R.h = h_; R.groups = groups;
}

void Renderer::rtArgs(uint32_t from, uint32_t to) { // moves a counter (from == to: keeps it) and prepares its dispatch
    Push q{}; q.p[3] = counters_.addr; q.u[0] = from; q.u[1] = to; VkPipeline p = pipe("rt_args.comp"); q.frame = frame_.addr; gr_.pass("args", {Graph::r(counters_, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, q); vkCmdDispatch(c, 1, 1, 1); });
}

// rt_step.comp: the queue counted in `from` becomes the current one, and the shadow rays are counted in CntSpare from here on: shadowCount() is where their shaders look
void Renderer::rtStep(uint32_t from) { Push q{}; q.p[3] = counters_.addr; q.u[0] = from; q.u[1] = CntCur; q.u[2] = CntShadow; q.u[3] = CntSpare; q.frame = frame_.addr; const VkPipeline p = pipe("rt_step.comp"); gr_.pass("args", {Graph::r(counters_, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, q); vkCmdDispatch(c, 1, 1, 1); }); }
static VkDeviceAddress shadowCount(const Buffer& counters) { return counters.addr + 4 * (CntSpare - CntShadow); }
void Renderer::later(std::function<void()> f) { beside_.push_back([this, f = std::move(f), fr = frame_] { const Buffer now = frame_; frame_ = fr; f(); frame_ = now; }); }
void Renderer::beside() { if (beside_.empty()) return; auto f = std::move(beside_.front()); beside_.erase(beside_.begin()); f(); gr_.join(); }
void Renderer::besideAll() { for (auto& f : std::exchange(beside_, {})) f(); }

static bool sortGame() { static const bool on = !std::getenv("TAMBORA_NO_RT_SORT"); return on; } // for measurements
static bool sideBySide() { return !std::getenv("TAMBORA_NO_BESIDE"); } // for measurements
static bool loopMode() { return !std::getenv("TAMBORA_NO_LOOP"); } // for measurements
VkPipeline Renderer::loopPipe() {
    const char* sh = rt_->still ? "pt_shade.comp:STILL_LOOP" : "pt_shade.comp:LOOP"; const auto sp = vmSpec(); std::string k = sh; for (uint32_t v : sp) k += "/" + std::to_string(v);
    if (auto it = pipes_.find(k); it != pipes_.end() && it->second) return it->second;
    static const bool wait = [] { const char* e = std::getenv("TAMBORA_STAND_INS"); return e && *e == '0'; }(); if (wait) return pipe(sh, sp);
    const PipeDesc d = PipeDesc::compute(sh, sp); bool standIn = false; if (VkPipeline p = g_.shaders->ready(d, &standIn)) { pipes_[k] = p; if (standIn) standIns_.insert(k); return p; }
    g_.shaders->queue({d}, Prio::Swap); return VK_NULL_HANDLE;
}
uint32_t Renderer::walkBounces() const { return f_.flags & FR_SSS ? std::min(f_.maxBounces, 4u) : 0; } // a walk takes a turn of its own
uint32_t Renderer::rtSegments() const { return std::min(f_.maxBounces, 62u) + 2 + (sc_.hasAlpha || !sc_.lights.empty() || tintedGlass() ? std::min(f_.transparentBounces, 8u) : 0); }
// Follows queued paths to their end with the tier 3 shaders. `cnt`: append counter that holds the queue length; ready: rtStep has moved it already
static bool rtNoCache() { static const bool on = std::getenv("TAMBORA_RT_NOCACHE") != nullptr; return on; } // for measurements: real time without the light cache beyond x2
void Renderer::rtWavefront(const char* what, const Buffer& paths, const Buffer& queue, uint32_t cnt, const Buffer& film, uint32_t maxSegments, bool cache, bool ready) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const auto sp = vmSpec(); const std::string w = what; const bool sss = f_.flags & FR_SSS, camera = &paths == &paths_; /* only sharp paths still look at the scene from the camera */ const bool walks = sss && camera; const Buffer& hits = walks ? rt_->exits : rt_->hitsB; Push pu{}; pu.p[0] = hits.addr; pu.p[1] = paths.addr; pu.p[3] = counters_.addr; pu.p[5] = shadow_.addr; if (sss) { pu.p[7] = sss_.addr; pu.p[8] = sssQ0_.addr; }
    // Sharp paths in scenes with subsurface walks: no light cache (it takes 1 to 2 % of the light of an interior away, tests of change 65)
    const bool glass = tintedGlass();
    const uint32_t segments = std::min(maxSegments, rtSegments() + walkBounces()); const Buffer *in = &queue, *out = &queue == &qB_ ? &qA_ : &qB_; if (!ready) rtArgs(cnt, CntCur); const bool media = sc_.hasMedia();
    if (media && (camera || glow())) { mediumStacks(pu, queue, paths); }
    const bool side = !media && sideBySide(); // the shadow rays of a bounce and the trace of the next one touch nothing in common, unless media stand between them
    for (uint32_t b = 0; b < segments; b++) {
        if (side && !rt_->live && (b == FEW || b == SORTED + 2)) { const uint32_t at = (camera ? 4 : 0) + (b == FEW ? 8 : 0); gr_.pass("queue length", {R(counters_, Use::XferR), R(rt_->probe, Use::XferW)}, [=, this, from = counters_.buf](VkCommandBuffer c) { VkBufferCopy r{4 * CntCur, at, 4}; vkCmdCopyBuffer(c, from, rt_->probe.buf, 1, &r); }); }
        Push pt = pu; pt.p[2] = in->addr; pt.u[0] = CntCur; pt.u[4] = 1; indirect(w + " trace", "pt_trace.comp", pt, CntWide, {R(*in, Use::CompR), R(paths, Use::CompR), R(hits, Use::CompW)}, traceSpec_); beside();
        if (media && (camera || glow())) mediumStep(pu, *in, *out, hits, paths, film);
        const Buffer& q = b < rt_->sorted && sortGame() ? sorted(*in, hits, w + " sort") : *in; besideAll();
        Push ps = pu; ps.p[2] = q.addr; ps.p[4] = out->addr; ps.u[0] = CntCur; ps.u[4] = 1; if (&film == &rt_->tail && !rt_->live) ps.u[3] = 2; /* light candidates from the third vertex on, see lightK in pt_shade.comp */ std::vector<Graph::Ref> sr = {R(q, Use::CompR), R(hits, Use::CompR), R(paths, Use::CompRW), R(*out, Use::CompW), R(shadow_, Use::CompW), R(film, Use::CompRW)}; if (sss) { sr.push_back(R(sss_, Use::CompW)); sr.push_back(R(sssQ0_, Use::CompW)); } if (cache) sr.push_back(R(film_, Use::CompRW)); if (cache || rt_->still) sr.push_back(R(rt_->cache, Use::CompRW));
        const char* v = cache ? "CACHE" : rt_->still && !walks ? "STILL" : nullptr; const std::string alt = std::string("pt_shade.comp") + (v ? std::string(":") + v : "");
        if (&q != in) materialPass(w + " shade", std::string("pt_shade.comp:COMPILED") + (v ? std::string("_") + v : ""), alt, sp, ps, CntWide, true, sr); else indirect(w + " shade", alt, ps, CntWide, sr, sp);
        if (side) {
            if (sss) sssWalk(pu, *out, paths, hits); /* leaves the shadow requests and the film alone */ rtStep(CntNext); Push sh = pu; sh.p[0] = shadow_.addr; sh.p[3] = shadowCount(counters_);
            if (sc_.emitPrograms) later([=, this] { indirect(w + " emission", "pt_emit.comp", sh, CntShadow, {R(shadow_, Use::CompRW)}, sp); });
            later([=, this, &film] { indirect(w + " shadows", glass ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", sh, CntShadow, {R(shadow_, Use::CompR), R(film, Use::CompRW)}, glass ? shadowSpec_ : traceSpec_); }); std::swap(in, out); continue;
        }
        rtArgs(CntShadow, CntShadow); Push sh = pu; sh.p[0] = shadow_.addr; if (sc_.emitPrograms) indirect(w + " emission", "pt_emit.comp", sh, CntShadow, {R(shadow_, Use::CompRW)}, sp);
        const bool dim = dims(); if (dim) mediumShadow(sh);
        for (uint32_t k = dim ? 1 : 0; k <= (dim ? 2u : 0u); k++) { sh.u[1] = k; indirect(w + " shadows", glass ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", sh, CntShadow, {R(shadow_, Use::CompR), R(film, Use::CompRW)}, glass ? shadowSpec_ : traceSpec_); } /* a path may have two light samples along its way through a medium */ rtArgs(CntShadow, CntSpare); if (sss) sssWalk(pu, *out, paths, hits); rtArgs(CntNext, CntCur); std::swap(in, out);
    }
    besideAll();
}

// The last bounces of both loops side by side. A handful of paths in glass keeps the GPU waiting as long as a full queue does, so two such queues cost what one does.
// The tail paths go on in S.tailQ, the sharp ones in qA_ (after an even number of bounces), each with counters, hits and shadow requests of its own.
void Renderer::rtDeep(uint32_t from, uint32_t to) {
    RtState& S = *rt_; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const auto sp = vmSpec();
    struct Loop { std::string name; const Buffer &paths, &film, &hits; const Buffer *in, *out; } loop[2] = {{"tail", S.tailPaths, S.tail, S.hitsB, &S.tailQ, &qC_}, {"sharp", paths_, film_, f_.flags & FR_SSS ? S.exits : S.rays, &qA_, &qB_}}; // the GI rays are done, their buffer is free
    auto both = [&](auto f) {
        for (int k = 0; k < 2; k++) {
            auto turn = [&] { if (k) { std::swap(counters_, S.counters2); std::swap(shadow_, S.shadow2); } else std::swap(frame_, S.frameTail); }; turn();
            Loop& l = loop[k]; Push pu{}; pu.p[0] = l.hits.addr; pu.p[1] = l.paths.addr; pu.p[3] = counters_.addr; pu.p[5] = shadow_.addr; f(l, pu); if (k) gr_.join(); turn();
        }
    };
    // Loop mode: one dispatch per loop traces, shades and traces the light samples of its paths until they end (pt_shade.comp, u[5] turns). A bounce
    // as passes costs as long as its slowest path plus a pass or three; in one dispatch a path waits for no other. 
    if (S.loop) {
        both([&](Loop& l, Push p) { p.p[2] = l.in->addr; p.p[4] = l.out->addr; p.u[0] = CntCur; p.u[4] = 1; p.u[5] = to - from; if (&l.film == &S.tail) p.u[3] = 2; std::vector<Graph::Ref> u = {R(*l.in, Use::CompR), R(l.paths, Use::CompRW), R(l.film, Use::CompRW)}; if (S.still) u.push_back(R(S.cache, Use::CompRW)); indirect(l.name + " loop", S.loop, p, CntWide, u); });
        return;
    }
    auto emission = [&](Loop& l, Push p) { p.p[0] = shadow_.addr; p.p[3] = shadowCount(counters_); indirect(l.name + " emission", "pt_emit.comp", p, CntShadow, {R(shadow_, Use::CompRW)}, sp); };
    auto shadows = [&](Loop& l, Push p) { p.p[0] = shadow_.addr; p.p[3] = shadowCount(counters_); indirect(l.name + " shadows", tintedGlass() ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", p, CntShadow, {R(shadow_, Use::CompR), R(l.film, Use::CompRW)}, tintedGlass() ? shadowSpec_ : traceSpec_); };
    for (uint32_t b = from; b < to; b++) {
        both([&](Loop& l, Push p) { p.p[2] = l.in->addr; p.u[0] = CntCur; p.u[4] = 1; indirect(l.name + " trace", "pt_trace.comp", p, CntWide, {R(*l.in, Use::CompR), R(l.paths, Use::CompR), R(l.hits, Use::CompW)}, traceSpec_); });
        if (b > from) { if (sc_.emitPrograms) { both(emission); } else { both(shadows); } gr_.join(2); if (sc_.emitPrograms) both(shadows); }
        both([&](Loop& l, Push p) { p.p[2] = l.in->addr; p.p[4] = l.out->addr; p.u[0] = CntCur; p.u[4] = 1; if (&l.film == &S.tail) p.u[3] = 2; /* as in rtWavefront */ std::vector<Graph::Ref> u = {R(*l.in, Use::CompR), R(l.hits, Use::CompR), R(l.paths, Use::CompRW), R(*l.out, Use::CompW), R(shadow_, Use::CompW), R(l.film, Use::CompRW)}; if (S.still) u.push_back(R(S.cache, Use::CompRW)); /* both loops only clear the idle count of the cells they read: the same value */ indirect(l.name + " shade", S.still ? "pt_shade.comp:STILL" : "pt_shade.comp", p, CntWide, u, sp); });
        both([&](Loop& l, Push) { rtStep(CntNext); std::swap(l.in, l.out); });
    }
    if (sc_.emitPrograms) both(emission); both(shadows);
}

static uint64_t fnv(uint64_t h, const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; for (; n >= 8; n -= 8, b += 8) { uint64_t v; std::memcpy(&v, b, 8); h = (h ^ v) * 1099511628211ull; h ^= h >> 32; } while (n--) h = (h ^ *b++) * 1099511628211ull; return h; }
static void mat4(const Affine& a, float* m) { const vec4* r = &a.r0; for (int c = 0; c < 4; c++) { for (int i = 0; i < 3; i++) m[c * 4 + i] = (&r[i].x)[c]; m[c * 4 + 3] = c == 3; } }
static void proj4(const vec4& f, bool ortho, float n, float fa, float* m) { // row 0 of our pictures is the bottom one, so y is turned round for backends that count from the top
    std::memset(m, 0, 64); const float w = f.y - f.x, h = f.w - f.z; m[0] = 2 / w; m[5] = -2 / h;
    if (ortho) { m[12] = -(f.x + f.y) / w; m[13] = (f.z + f.w) / h; m[10] = 1 / (fa - n); m[14] = fa / (fa - n); m[15] = 1; } else { m[8] = (f.x + f.y) / w; m[9] = -(f.z + f.w) / h; m[10] = n / (fa - n); m[14] = n * fa / (fa - n); m[11] = -1; }
}

// Real time or accumulation? `denoiser` decides; without a word from the host a render of fewer than 8 samples is real time.
void Renderer::rtBegin() {
    const uint32_t d = set_.denoiser; const bool on = (set_.tier == 1 || set_.tier == 2) && f_.cam.type <= CAM_ORTHO && !finalRender(); if (rt_) rt_->live = on;
    if (set_.antialiasing == 2) { // tbReadView will hand out another size than the caller's passes have: better no picture than one that does not fit
        if (!on) throw Error(Err::BadArgument, "FSR upscaling is for real-time rendering only (tiers 1 and 2 with a real-time denoiser, no panoramic camera)");
        const uint32_t W = set_.outputWidth, H = set_.outputHeight; if (W < w_ || H < h_ || W > 3 * w_ + 3 || H > 3 * h_ + 3 || W > 32768 || H > 32768) throw Error(Err::BadArgument, "FSR upscaling: the finished picture must be 1 to 3 times as wide and high as the rendered one");
    }
    if (!on) return;
    if (!rt_) { rt_ = std::make_unique<RtState>(); rt_->live = true; } RtState& S = *rt_; f_.flags &= ~FR_MOTION; // shutter blur belongs to accumulation
    S.denoiser = d == 0 ? DN_NONE : d == 4 ? DN_RELAX : d == 6 ? DN_OWN : d == 10 ? DN_OIDN3 : DN_REBLUR; // REBLUR keeps moving shadows smoother than RELAX
    { static const char* e = std::getenv("TAMBORA_RT_DENOISER"); if (e) S.denoiser = (uint32_t)std::atoi(e); } // for measurements: DN_*
    if (S.oidn && S.oidn->fast != oidnFast_) { S.oidn.reset(); S.drop = true; } // the other kind: another history
    if (S.denoiser == DN_OIDN3 && (set_.flags & RTS_LATER) && g_.sideQueue && !S.oidn && S.oidnWhy.empty()) { // the 3D view does not wait for it
        if (!S.coming.valid()) S.coming = startOidn3(g_, oidnFast_, w_, h_, set_.antialiasing == 2 ? set_.outputWidth : w_, set_.antialiasing == 2 ? set_.outputHeight : h_); if (S.came()) S.take(true); if (!S.oidn) S.denoiser = DN_REBLUR;
    }
    const uint64_t look = sc_.look - sc_.reshaped - sc_.repainted; /* a mesh in a new pose keeps the history: it counts as movement */ if (set_.resetHistory == 1 || (set_.resetHistory != 2 && S.paint != sc_.repainted) || S.tier != set_.tier || S.look != look || S.instCount != sc_.insts.size() || S.triCount != sc_.emTriCount || S.lightCount != sc_.lights.size()) S.drop = true;
    S.tier = set_.tier; S.look = look; S.paint = sc_.repainted; S.instCount = (uint32_t)sc_.insts.size(); S.triCount = sc_.emTriCount; S.lightCount = (uint32_t)sc_.lights.size();
}

static bool lensRays() { static const bool on = std::getenv("TAMBORA_LENS_RAYS"); return on; } // for measurements: real time with rays through the whole lens, as before change 61
void Renderer::rtBlur() { // depth of field in real time, see rt_dof.comp
    const Camera& cam = sc_.cam; if (!set_.hasDof || lensRays() || cam.lensRadius <= 0 || cam.type > CAM_ORTHO) return;
    RtState& S = *rt_; const bool bigger = S.denoiser == DN_OIDN3 && set_.antialiasing == 2; /* that denoiser has made the picture of the view already */ const uint32_t W = bigger ? S.oidn->W : w_, H = bigger ? S.oidn->H : h_, tw = (W + 7) / 8, th = (H + 7) / 8; const VkDeviceSize pixels = (VkDeviceSize)W * H * 16, tiles = ((VkDeviceSize)tw * th * 4 + 15) & ~15ull; if (S.dof.size < pixels + 2 * tiles) { g_.destroy(S.dof); S.dof = g_.buffer(pixels + 2 * tiles, "depth of field"); }
    const float scale = cam.lensRadius * float(W) / std::abs(f_.cam.frustum.y - f_.cam.frustum.x) * (cam.type == CAM_ORTHO ? cam.focusDist : 1.f), most = std::max(.05f * float(std::max(W, H)), 4.f); // a larger blur costs more than it shows
    Push p{}; p.p[0] = S.dof.addr; p.p[1] = p.p[0] + pixels; p.p[2] = p.p[1] + tiles; p.p[3] = bigger ? S.clean.addr : 0; p.u[0] = tw; p.u[1] = th; p.u[4] = W; p.u[5] = H; std::memcpy(&p.u[2], &scale, 4); std::memcpy(&p.u[3], &most, 4); p.frame = frameAddr(); const Buffer& surf = S.surf[S.flip];
    for (uint32_t k = 0; k < 4; k++) {
        std::vector<Graph::Ref> u = {Graph::r(S.dof, k == 3 ? Use::CompR : Use::CompRW)}; if (k == 0) for (const Graph::Ref& r : {Graph::r(bigger ? S.clean : S.color, Use::CompR), Graph::r(surf, Use::CompR), Graph::r(S.sfilm, Use::CompR)}) u.push_back(r); if (k == 3) { u.push_back(Graph::r(bigger ? S.clean : S.color, Use::CompRW)); if (!bigger) u.push_back(Graph::r(film_, Use::CompRW)); }
        const uint32_t x = k == 1 || k == 2 ? tw : W, y = k == 1 || k == 2 ? th : H; const VkPipeline pl = pipe("rt_dof.comp", {k}); gr_.pass("depth of field", std::move(u), [=, this](VkCommandBuffer c) { bind(c, pl, p); vkCmdDispatch(c, (x + 7) / 8, (y + 7) / 8, 1); });
    }
}

void Renderer::rtSample() {
    if (!rt_) rt_ = std::make_unique<RtState>(); rt_->still = stillCache(); rtAllocate(); RtState& S = *rt_; auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const auto sp = vmSpec(); const bool live = S.live;
    if (live && !lensRays()) f_.cam.lensRadius = 0; // depth of field comes after the denoiser (rtBlur)
    const bool raster = !(f_.flags & FR_MOTION) && !(set_.hasDof && f_.cam.lensRadius > 0) && f_.cam.type <= CAM_ORTHO && !preferPrimaryRays(live); const uint32_t cur = live ? S.flip : 0, old = cur ^ 1;
    RtFrame rf{}; rf.hits = hits_.addr; rf.surf = S.surf[cur].addr; rf.gbuf = S.gbuf.addr; rf.di = S.di[cur].addr; rf.gi = S.gi[cur].addr; rf.x2 = S.x2.addr; rf.rays = S.rays.addr; rf.vis = S.vis.addr; rf.emitK = S.emitK.addr; rf.pairs = S.pairs.addr; rf.tail = S.tail.addr; rf.shadow = shadow_.addr; rf.glow = S.glow.addr; rf.medT = S.medT.addr;
    rf.frame = done_; const uint32_t direct = set_.direct == ~0u ? (live && (set_.tier == 1 || S.denoiser == DN_OIDN3) ? 1 : 2) /* neighbours that share samples share their noise: Open Image Denoise 3 took it for the grain of the surface */ : set_.direct; const bool low = S.low = rtLowres(), half = live && set_.tier == 1 && set_.reflections != 3 && set_.indirect != 0 && !low && S.denoiser != DN_OIDN3; // (that filter takes a ray that four pixels share for a detail of the picture)
    const uint32_t want = std::min(set_.lightCandidates ? set_.lightCandidates : 8u, 64u); // rt_hit and the tail path behind it must agree, hence the same count for all later vertices
    f_.lightCandidatesLater = direct == 0 ? std::clamp(f_.aliasCount, want, 64u) : want; // direct 0, "all lights": as many candidates as the sampler allows
    f_.lightCandidates = direct != 0 && !set_.lightCandidates ? 32u : f_.lightCandidatesLater; // one of them is kept, for one shadow ray: 32 instead of 8 cost 0.6 ms at 1080p and take 14 % off the variance (Classroom)
    f_.flags |= FR_COARSE_FAR; // materials behind a rough bounce run without bump (OP_COARSE): Barbershop 1415 -> 1233 ms of GPU time for 32 frames, the same error
    // A partly transparent surface in front: whoever shades it decides between it and what lies behind, with one number spread evenly over the samples. Tossed for while the ray was traced, a windscreen
    // was there or not by chance in every sample: 2.3 times the noise of Cycles. The data passes toss for themselves (data_passes.comp:TOSS).
    if (live || !std::getenv("TAMBORA_TOSS_ALPHA")) f_.flags |= FR_ALPHA_KEPT; else f_.flags &= ~FR_ALPHA_KEPT;
    if (live) f_.flags &= ~FR_FINE_RELIEF;
    if (live) f_.flags &= ~FR_SSS; // real time has no subsurface queues: a Lambert lobe, as in rt_hit
    const bool sss = f_.flags & FR_SSS, catcher = !live && sc_.hasCatcher, groups = !live && f_.lightGroupCount; const bool own = catcher || (sss && sc_.hasMedia()); /* the loop of tier 3 follows the sharp paths: it knows the twins of paths that meet a catcher, and walks between media */
    if (sss) { sssAllocate(); if (const VkDeviceSize need = (VkDeviceSize)w_ * h_ * 20; !own && S.exits.size < need) { g_.destroy(S.exits); S.exits = g_.buffer(need, "sharp hits"); } }
    rf.pairings = direct == 2 ? 2 : 0; rf.flags = (raster ? 0 : RTF_TRACED) | RTF_TAIL | (sc_.emitPrograms ? RTF_EMITK : 0) | (half ? RTF_HALF : 0) | (set_.indirect == 0 ? RTF_GI_OFF : set_.indirect == 1 ? RTF_ENV : 0) | (set_.shadows == 0 ? RTF_OPEN : 0) | (glow() && !dims() ? RTF_GLOW : 0) | (dims() ? live ? RTF_DIM : RTF_DIM | RTF_DIM_FIRST | RTF_TRACED : 0); bool changed = false;
    if (!live || S.denoiser == DN_OIDN3) { const char* e = std::getenv("TAMBORA_MIRROR_LEAST"); /* for measurements */ rf.mirrorLeast = e ? (float)std::atof(e) : .2f; }
    if (S.still) { static const auto num = [](const char* n, float d) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : d; }; static const float px = num("TAMBORA_CACHE_PX", 12), least = num("TAMBORA_CACHE_MIN", 32);
        rf.flags |= RTF_STILLCACHE; rf.cache = S.cache.addr; rf.cacheAcc = S.cacheAcc.addr; rf.cellPx = px; rf.cacheMin = least; rf.cacheMask = (1u << CACHE_BITS) - 1; rf.cacheCap = 1u << 20; static const float mod = num("TAMBORA_CACHE_FEED", 4); rf.tailMod = (uint32_t)mod;
        if (set_.tier == 1) { const char* e = std::getenv("TAMBORA_HYBRID_CACHE"); /* for measurements; 0: as tier 2 */ const float few = e ? (float)std::atof(e) : 16; if (few > 0) { rf.flags |= RTF_FEW; rf.cacheMin = few; } } }
    if (live) {
        if (S.denoiser == DN_OIDN3) {
            if (!S.oidn && S.coming.valid()) S.take(); if (!S.oidn && S.oidnWhy.empty()) { S.oidn = makeOidn3(g_, oidnFast_, S.oidnWhy); if (!S.oidn) logf("%s: using REBLUR", S.oidnWhy.c_str()); }
            const bool bigger = set_.antialiasing == 2; const uint32_t W = bigger ? set_.outputWidth : w_, H = bigger ? set_.outputHeight : h_;
            if (S.oidn) try { if (S.oidn->w != w_ || S.oidn->h != h_ || S.oidn->W != W || S.oidn->H != H) { S.drop = true; GpuTurn turn; S.oidn->resize(w_, h_, W, H); } if (const VkDeviceSize n = (VkDeviceSize)W * H * 8; bigger && S.clean.size != ((n + 15) & ~15ull)) { g_.destroy(S.clean); S.clean = g_.buffer(n, "clean picture"); } }
                catch (const Error& e) { S.oidn.reset(); if (e.code == Err::OutOfMemory && (set_.flags & RTS_LATER)) throw; /* the 3D view tries a smaller picture */ S.oidnWhy = e.what(); logf("%s: using REBLUR", e.what()); }
            if (!S.oidn) S.denoiser = DN_REBLUR; else if (S.dnKind != DN_OIDN3) { S.dn.reset(); for (Buffer* b : {&S.own[0], &S.own[1], &S.ownTmp[0], &S.ownTmp[1]}) g_.destroy(*b); /* the one that stood in: 144 bytes a pixel */ S.dnKind = DN_OIDN3; S.up.release(g_); S.drop = true; }
        } else { if (set_.denoiser != 10 && S.came()) S.coming.get(); if (S.oidn) { S.oidn.reset(); g_.destroy(S.clean); S.drop = true; } }
        if (S.denoiser == DN_RELAX || S.denoiser == DN_REBLUR) { // a missing library is no error: the own filter takes over
            if (S.dnKind != S.denoiser) { std::string why; S.dn.reset(); try { S.dn = makeNrd(g_, w_, h_, S.denoiser == DN_RELAX ? NrdKind::Relax : NrdKind::Reblur, why); } catch (const Error& e) { if (e.code != Err::Generic) throw; why = e.what(); } S.dnKind = S.denoiser; if (!S.dn && !S.said) { logf("%s: using the built-in denoiser", why.c_str()); S.said = true; } S.drop = true; }
            if (!S.dn) S.denoiser = DN_OWN;
        }
        if (S.denoiser == DN_OWN && !S.own[0]) { const VkDeviceSize n = (VkDeviceSize)w_ * h_; for (auto& b : S.own) b = g_.buffer(n * 40, "denoiser history"); for (auto& b : S.ownTmp) b = g_.buffer(n * 32, "denoiser scratch"); S.drop = true; }
        // did anything but the camera change? The caller moves instances, lights and materials; the version says whether a closer look is worth it
        const uint64_t posed = S.reshaped; bool shifted = false; // shifted: an object or a lamp is somewhere else, or another lamp shines
        if (S.version != sc_.version) { const uint64_t a = sc_.placed; uint64_t b = 14695981039346656037ull; b = fnv(b, sc_.lights.data(), sc_.lights.size() * sizeof(Light)); shifted = a != S.insts || b != S.lights; changed = shifted || S.reshaped != sc_.posed; S.insts = a; S.lights = b; S.reshaped = sc_.posed; S.version = sc_.version; }
        S.quiet = S.drop || !S.age ? 8 : changed ? 0 : S.quiet + 1; changed = S.quiet < 8; // a few frames longer, until old shadows have left the histories
        if (S.aa != set_.antialiasing) { S.aa = set_.antialiasing; S.drop = true; } if (S.aa != 2 && S.up.w) S.up.release(g_);
        if (S.drop) { S.age = 0; S.drop = false; } const uint32_t q = S.seq % (S.aa == 2 ? Upscaler::phaseCount(w_, set_.outputWidth) : 64) + 1; auto hal = [](uint32_t b, uint32_t i) { double f = 1, r = 0; while (i) { f /= b; r += f * (i % b); i /= b; } return float(r - 0.5); };
        f_.sampleIndex = S.seq; f_.sampleBits = 6; // 64 frames share one well distributed sequence per pixel
        f_.jitter = set_.antialiasing == 0 ? vec2{0, 0} : vec2{hal(2, q), hal(3, q)}; f_.shutterTime = 0; if (S.age == 0) { S.camPrev = f_.cam.toWorld; S.w2cPrev = f_.worldToCam; S.frustumPrev = f_.cam.frustum; S.jitterPrev = f_.jitter; }
        f_.cam.toWorldPrev = S.camPrev; f_.worldToCamPrev = S.w2cPrev; f_.cam.frustumPrev = S.frustumPrev; // the history belongs to the last picture rendered here, whatever the host calls the previous one
        rf.surfPrev = S.surf[old].addr; rf.diPrev = S.di[old].addr; rf.giPrev = S.gi[old].addr; rf.sfilm = S.sfilm.addr; rf.lit = S.lit.addr; rf.cache = S.cache.addr; rf.cacheAcc = S.cacheAcc.addr; rf.color = S.color.addr; rf.taa = S.taa[cur].addr; rf.taaPrev = S.taa[old].addr;
        rf.jitterPrev = S.jitterPrev; rf.cacheMin = 16; rf.cellPx = 12; rf.taaAlpha = 0.06f; { static const char* e = std::getenv("TAMBORA_TAA_ALPHA"); if (e) rf.taaAlpha = (float)std::atof(e); } /* for measurements */ rf.frame = S.seq; rf.age = S.age; rtCaps(rf, S.denoiser != DN_NONE, changed); rf.tailMod = S.age < 4 ? 1 : 4; rf.cacheMask = (1u << CACHE_BITS) - 1; rf.cacheCap = changed ? 256 : 2048; rf.denoiser = S.denoiser; rf.film = film_.addr; rf.filmStride = f_.filmStride; rf.filmPasses = f_.filmPasses;
        rf.imgMv = S.slot[RtState::Mv]; rf.imgNr = S.slot[RtState::Nr]; rf.imgZ = S.slot[RtState::Z]; rf.imgDiff = S.slot[RtState::Diff]; rf.imgSpec = S.slot[RtState::Spec]; rf.imgODiff = S.slot[RtState::ODiff]; rf.imgOSpec = S.slot[RtState::OSpec]; rf.imgConf = S.slot[RtState::Conf];
        // A picture of several frames after a change (animation): what the frames before gathered under other light may count for no more than this picture adds, and never for more than
        // a quarter of a full history, or light and shadows trail. Only where an object or a lamp went elsewhere: a mesh in a new pose restarts its own pixels (rt_change) (toys animation, 8 frames per picture: error 2.4 without a limit, 1.0 with; at 32 frames 1.5 without).
        static const char* capEnv = std::getenv("TAMBORA_CONF_CAP"); /* for measurements */ rf.reshaped = (uint32_t)posed; rf.confCap = done_ || !shifted || set_.samples < 2 ? 1.f : capEnv ? (float)std::atof(capEnv) : std::min(.25f, set_.samples / 32.f);
        // Meshes that bend (characters, cloth): their pixels follow the points of the mesh into the picture before, when that is the picture the scene keeps the old points of
        sc_.keepPoses = sc_.keepStrands = true; if (!done_ && S.age && posed != sc_.posed && posed == sc_.poseSeen) {
            std::vector<Pose> was(sc_.meshes.size()); bool any = false; for (size_t k = 0; k < was.size(); k++) { const MeshRes& m = sc_.meshes[k]; was[k] = {}; if (m.was && m.rec.reshaped > posed) { was[k] = {m.wasPos, m.wasCurve, m.wasRings, m.strands}; any = true; } }
            static const bool off = std::getenv("TAMBORA_NO_POSES"); /* for measurements */ if (any && !off) { const VkDeviceSize bytes = was.size() * sizeof(Pose); if (S.poses.size < bytes) { g_.destroy(S.poses); S.poses = g_.buffer(bytes, "poses of the picture before"); } g_.write(S.poses, 0, was.data(), bytes); rf.poses = S.poses.addr; rf.steps = S.steps.addr; }
            static const char* e = std::getenv("TAMBORA_POSE_CAP"); /* for measurements */ rf.poseCap = e ? (float)std::atof(e) : set_.samples < 2 ? 1.f : std::min(.25f, set_.samples / 32.f);
        }
        sc_.poseSeen = sc_.posed;
        rf.flags |= RTF_REALTIME | (done_ ? RTF_SETTLED : 0) | (S.age && direct == 2 ? RTF_HIST_DI | (half ? 0 : RTF_HIST_GI) : 0) | (changed ? RTF_CHANGED : 0) | (changed && S.conf ? RTF_CONF : 0); S.conf = changed && S.age;
        if (rtNoCache()) { rf.flags |= RTF_NOCACHE; rf.tailMod = 1; }
    }
    const bool sharpOnly = !live && f_.rest && !restActive_; if (sharpOnly) rf.flags |= RTF_SHARP_ONLY; // (Renderer::spread)
    const bool lists = rtLists(direct); rtLightsSetup(rf, lists, live ? S.age == 0 : done_ == 0); const Buffer& litB = live ? S.lit : S.litLow;
    const uint32_t options = rf.pairings ? restirOptions(set_.flags) : 0;
    const uint32_t pw = low ? (w_ + 1) / 2 : w_, ph = low ? (h_ + 1) / 2 : h_;
    if (options & RX_QUADS) {
        if (!S.quads) {
            static const auto groupsOfFour = quadTable();
            S.quads = g_.upload(groupsOfFour, "pixel groups of four");
        }
        const VkDeviceSize bytes = VkDeviceSize(pw) * ph * RT_PAIRINGS * 4;
        if (S.pick.size < bytes) { g_.destroy(S.pick); S.pick = g_.buffer(bytes, "spatial partners"); }
        rf.restir |= RX_QUADS;
        rf.pick = S.pick.addr;
        rf.quads = S.quads.addr;
    }
    // A fresh frame cannot contain temporal copies. Never read a map across
    // resize, reset, a skipped frame or a disabled-to-enabled transition.
    const bool dup = (options & RX_DUP) && (rf.flags & (RTF_HIST_DI | RTF_HIST_GI)) && std::max(rf.capDI, rf.capGI) > 1; // (it shortens long histories)
    if (dup && S.dupMade) rf.restir |= RX_DUP;
    S.dupMade = dup;
    std::mt19937 rng(rf.frame * 7919u + set_.seed * 104729u + 1); for (uint32_t k = 0; k < RT_PAIRINGS; k++) rf.pairXf[k] = {uint32_t(rng() % RT_PAIR_SIZE), uint32_t(rng() % RT_PAIR_SIZE), uint32_t(rng() % 8), uint32_t((rng() % (RT_PAIR_TILES / 2)) * 2 + k)};
    if (live && dims()) setupLights(S.seq); // the smoke in front of the camera is lit as in the raster tier
    const bool movers = sc_.hasMotion && sc_.bEmPos && sc_.emTriCount; f_.emPos = sc_.hasMotion && !movers ? 0 : sc_.bEmPos.addr;
    // Constants of this frame: written by the processor right away, or by the GPU between the frames of a queue (Graph::chain)
    std::vector<Graph::Write> consts; auto put = [&](const Buffer& b, VkDeviceSize at, const void* d, size_t n) { static_assert(sizeof f_ % 4 == 0 && sizeof rf % 4 == 0); const uint32_t* w = static_cast<const uint32_t*>(d); consts.push_back({b.buf, at, {w, w + n / 4}}); };
    put(S.frame, 0, &rf, sizeof rf); f_.rt = S.frame.addr; put(frame_, 0, &f_, sizeof f_); if (catcher) { Frame c = f_; c.tlas = sc_.catcherTlasAddr; c.flags |= FR_CATCHER_PASS; put(frame_, kRing * kFrameStride, &c, sizeof c); } // as in setFrame
    // The scratch films have no slots for render passes or shadow catchers; the tail keeps its light per light group.
    Frame ft = f_; if (low) ft.sampleIndex >>= 2; /* rt_lowres.glsl, litIndex */ ft.film = S.tail.addr; ft.rrStart = live ? 3 : 2; /* accumulating: the tail plays Russian roulette from x3 on; sharp paths keep 3 (glass in front of a dial in Junk Shop: twice the noise) */ ft.filmStride = 1 + (groups ? f_.lightGroupCount : 0); ft.lightGroupSlot = 1; ft.lightGroupCount = groups ? f_.lightGroupCount : 0; ft.filmPasses = 0; ft.aovCount = 0;
    ft.dataSlot = ft.normalSlot = ft.cryptoSlot = ft.catcherSlot = ft.shineSlot = ~0u; ft.clampDirect = ft.clampIndirect = 0; put(S.frameTail, 0, &ft, sizeof ft);
    if (live) { ft.sampleIndex = f_.sampleIndex; /* sharp paths run at full rate */ ft.film = S.sfilm.addr; ft.filmStride = SF_SLOTS; ft.lightGroupCount = 0; ft.clampDirect = f_.clampDirect; ft.clampIndirect = f_.clampIndirect; put(S.frameSharp, 0, &ft, sizeof ft); }
    if (dims() ? live : glow()) { ft = f_; ft.film = dims() ? S.fog.addr : S.glow.addr; ft.filmStride = 1; ft.filmPasses = 0; ft.aovCount = ft.lightGroupCount = 0; ft.catcherSlot = ft.shineSlot = ~0u; ft.clampDirect = ft.clampIndirect = 0; put(S.frameGlow, 0, &ft, sizeof ft); } // what pt_volume finds along the GI rays goes there
    // The frames of a still differ in these constants only: their passes are recorded once. Motion blur moves the acceleration structure in place, and the camera in or out of a medium, which is a push constant.
    // The first one also tells whether both path loops go so deep that their last bounces are worth running side by side (rtDeep), and from where on.
    const bool wipe = live ? S.age == 0 : S.still && done_ == 0;
    const uint32_t segments = rtSegments(); if (!S.probe) S.probe = g_.buffer(16, "queue lengths", Mem::Readback); if (!S.counters2) S.counters2 = g_.buffer(256, "queue counters B", Mem::Device, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    if (!done_ || live) { S.deep = false; S.sorted = SORTED; } else if (done_ == 1 && segments > SORTED + 2 && (!sss || (loopMode() && !tintedGlass() && loopPipe())) /* only loop mode walks */ && !sc_.hasMedia() && !catcher && sideBySide()) {
        const uint32_t* left = static_cast<const uint32_t*>(g_.mappedRead(S.probe, 0, 16)), few = w_ * h_ / 50; const VkDeviceSize need = (VkDeviceSize)w_ * h_ * 80;
        if (std::getenv("TAMBORA_TIMINGS")) logf("path loops: %u diffuse and %u sharp paths at bounce %u, %u and %u at bounce %u", left[2], left[3], FEW, left[0], left[1], SORTED + 2);
        const bool thin = left[2] < few && left[3] < few; // from FEW on already
        if ((left[0] || left[1] || (thin && (left[2] || left[3]))) && !std::getenv("TAMBORA_NO_DEEP")) try { if (S.shadow2.size < need) { g_.destroy(S.shadow2); if (g_.headroom() > 3 * need) S.shadow2 = g_.buffer(need, "shadow requests B"); } S.deep = !!S.shadow2; } catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; }
        if (S.deep && thin) S.sorted = FEW; // alone, without the loops side by side, the sort still pays (Classroom: 1 %)
    }
    S.loop = S.deep && loopMode() && !tintedGlass() /* its shadow rays know no closures */ ? loopPipe() : VK_NULL_HANDLE; if (sss && !S.loop) S.deep = false;
    auto settle = [&] { gr_.flush(); for (const auto& w : consts) for (const Buffer* b : {&frame_, &S.frame, &S.frameTail, &S.frameSharp, &S.frameGlow}) if (b->buf == w.dst) g_.write(*b, w.at, w.data.data(), w.data.size() * 4); };
    const bool noChain = std::getenv("TAMBORA_NO_CHAIN") || std::getenv("TAMBORA_TIMINGS"); const bool chains = !noChain && !(f_.flags & FR_MOTION); // for measurements; pass timings are read frame by frame; motion blur moves the acceleration structure between frames
    if (!live && !(f_.flags & FR_MOTION && sc_.hasMedia()) && !std::getenv("TAMBORA_NO_REPLAY")) { const uint64_t key = sc_.version << 9 | uint64_t(sharpOnly) << 8 | uint64_t(!done_) << 7 /* dataPasses() */ | uint64_t(S.loop != VK_NULL_HANDLE) << 6 | uint64_t(lists) << 5 | uint64_t(low) << 4 /* settings that add passes */ | uint64_t(rf.restir & RX_QUADS) << 3 | uint64_t(wipe) << 2 | (S.sorted == FEW) << 1 | S.deep; /* the first frame of a still with a light cache clears it */ if (chains && gr_.chain(key, consts)) return; settle(); if (gr_.replay(key)) return; gr_.keep(key); } else settle();
    matUsed_ = 0; // the passes of this frame are recorded (a replayed frame runs the same)
    const bool fresh = live && done_ > 0; std::vector<Graph::Ref> cl = {R(counters_, Use::XferW), R(S.tail, Use::XferW)}; if (dims() ? live : glow()) cl.push_back(R(dims() ? S.fog : S.glow, Use::XferW)); if (live) for (const Buffer* b : {&S.sfilm, &S.lit, &film_}) cl.push_back(R(*b, Use::XferW)); if (live || wipe) for (const Buffer* b : {&S.cache, &S.cacheAcc}) cl.push_back(R(*b, Use::XferW));
    gr_.pass("reset queues", cl, [=, this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 256, 0); vkCmdFillBuffer(c, rt_->tail.buf, 0, VK_WHOLE_SIZE, 0); if (dims() ? live : glow()) vkCmdFillBuffer(c, (dims() ? rt_->fog : rt_->glow).buf, 0, VK_WHOLE_SIZE, 0); if (live) { vkCmdFillBuffer(c, rt_->sfilm.buf, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(c, rt_->lit.buf, 0, VK_WHOLE_SIZE, 0); } if (fresh) vkCmdFillBuffer(c, film_.buf, 0, VK_WHOLE_SIZE, 0); if (wipe) { vkCmdFillBuffer(c, rt_->cache.buf, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(c, rt_->cacheAcc.buf, 0, VK_WHOLE_SIZE, 0); } });
    if (movers) { Push pe{}; pe.p[0] = sc_.bEmPos.addr; pe.u[0] = sc_.emTriCount; pe.frame = frame_.addr; const VkPipeline p = pipe("rt_empos.comp"); gr_.pass("light positions", {R(sc_.bEmPos, Use::CompW)}, [=, this](VkCommandBuffer c) { bind(c, p, pe); vkCmdDispatch(c, (pe.u[0] + 63) / 64, 1, 1); });
        gr_.pass("light positions", {R(sc_.bEmPos, Use::CompR)}, [](VkCommandBuffer) {}); } // its barrier covers all that follows
    // primary visibility, material, two rays
    Push pu{}; pu.p[0] = hits_.addr; pu.p[1] = paths_.addr; pu.p[2] = qA_.addr; pu.p[3] = counters_.addr;
    if (raster) { rasterVis(Scene::ListCamera); Push pr = pu; pr.u[0] = visSlot_; full("visibility resolve", "vis_resolve.comp", pr, {Graph::r(vis_, Use::CompR), R(hits_, Use::CompW)}); lightShapes(); }
    else full("primary rays", "pt_init.comp", pu, {R(paths_, Use::CompW), R(qA_, Use::CompW), R(hits_, Use::CompW)}, traceSpec_);
    const bool dim = dims();
    if (dim && live) { rasterShadows(); cameraMedia(); }
    if (dim && !live) { // smoke and fog in front of the surfaces
        if (raster) full("path init", "pt_init.comp:RASTER", pu, {R(paths_, Use::CompW)});
        mediumSplit(); rtArgs(CntShadow, CntShadow); Push sh = pu; sh.p[0] = shadow_.addr; if (sc_.emitPrograms) indirect("media emission", "pt_emit.comp", sh, CntShadow, {R(shadow_, Use::CompRW)}, sp); mediumShadow(sh);
        for (uint32_t k = 1; k <= 2; k++) { sh.u[1] = k; indirect("media shadows", tintedGlass() ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", sh, CntShadow, {R(shadow_, Use::CompR), R(film_, Use::CompRW)}, tintedGlass() ? shadowSpec_ : traceSpec_); } rtArgs(CntShadow, CntSpare);
        rtWavefront("media", S.medPaths, qB_, CntNext, film_);
    }
    dataPasses(); const bool ao = !live && (f_.filmPasses & 2); Push pg = pu; pg.p[4] = S.qG.addr; pg.p[5] = shadow_.addr; pg.p[7] = sss_.addr; pg.p[8] = sssQ0_.addr; std::vector<Graph::Ref> gu = {R(hits_, Use::CompR), R(paths_, Use::CompRW), R(qA_, Use::CompW), R(S.qG, Use::CompW), R(counters_, Use::CompRW), R(S.surf[cur], Use::CompW), R(S.gbuf, Use::CompW), R(S.rays, Use::CompW), R(S.x2, Use::CompW), R(film_, Use::CompRW)}; if (f_.rest) { gu.push_back(R(rest_, Use::CompR)); gu.push_back(R(adapt_, Use::CompR)); } if (ao) gu.push_back(R(shadow_, Use::CompW)); if (sss) { gu.push_back(R(sss_, Use::CompW)); gu.push_back(R(sssQ0_, Use::CompW)); }
    const bool keep = S.mat && !std::getenv("TAMBORA_NO_KEEP"); // for measurements
    Push ps = pu; pg.p[6] = ps.p[6] = S.mat.addr; pg.u[0] = ps.u[0] = keep ? (uint32_t)std::min<uint64_t>((uint64_t)w_ * h_ * MAT_WORDS, 3u << 30) : 0; gu.push_back(R(S.mat, Use::CompW)); if (rf.steps) gu.push_back(R(S.steps, Use::CompW));
    if (sortGame()) { // the pixels in the order of their materials, so that a subgroup runs one program (Barbershop: G-buffer 228 -> 175 ms for 32 frames, sort included)
        const uint32_t n = w_ * h_; gr_.pass("G-buffer order", {R(counters_, Use::XferW)}, [=, this](VkCommandBuffer c) { vkCmdUpdateBuffer(c, counters_.buf, 4 * CntCur, 4, &n); }); rtArgs(CntCur, CntCur);
        static const Buffer all{}; /* no queue: every pixel (pt_sort.comp) */ const Buffer& q = sorted(all, hits_, "G-buffer sort"); pg.p[9] = q.addr; gu.push_back(R(q, Use::CompR)); pg.u[7] = 0; /* lib/vm.glsl, vmFixed */ materialPass("G-buffer", "rt_gbuf.comp:COMPILED", "rt_gbuf.comp:SORTED", sp, pg, CntCur, false, gu);
    } else full("G-buffer", "rt_gbuf.comp", pg, gu, sp); if (sc_.hasMedia() && !dim) cameraMedia();
    if (low) rtLowresPass(0);
    if (ao) { rtArgs(CntShadow, CntShadow); Push sh = pu; sh.p[0] = shadow_.addr; indirect("ambient occlusion", "pt_shadow.comp", sh, CntShadow, {R(shadow_, Use::CompR), R(film_, Use::CompRW)}, traceSpec_); rtArgs(CntShadow, CntSpare); }
    if (sss && !own) sssWalk(pg, qA_, paths_, S.exits, CntS); // walks that started in the G-buffer: their exits join the sharp paths. Now, for the tail needs the same records
    if (own) { // sharp rays first, for the same reason
        if (sss && sc_.hasMedia()) { rtArgs(CntSss, CntCur); mediumStacks(pu, sssQ0_, paths_); rtArgs(CntCur, CntSss); } // walks that started in the G-buffer come out as paths and need the media around them too
        rtArgs(CntS, CntCur); if (sc_.hasMedia()) mediumStacks(pu, qA_, paths_); Push pt = pu; pt.p[0] = S.hitsB.addr; pt.u[0] = CntCur; indirect("sharp trace", "pt_trace.comp", pt, CntCur, {R(qA_, Use::CompR), R(paths_, Use::CompR), R(S.hitsB, Use::CompW)}, traceSpec_); bounceLoop(S.hitsB, paths_, qA_);
        if (catcher) { twin_ = true; args(3); bounceLoop(catHits_, catPaths_, catQ_); twin_ = false; }
    }
    if (sharpOnly) { // no light samples, no diffuse ray: the sharp paths alone
        if (S.deep) {
            rtWavefront("tail", S.tailPaths, S.tailQ, CntTail, S.tail, 0); // its queue is empty
            gr_.pass("args", {R(counters_, Use::XferR), R(S.counters2, Use::XferW)}, [=, this](VkCommandBuffer c) { VkBufferCopy r{0, 0, 256}; vkCmdCopyBuffer(c, counters_.buf, rt_->counters2.buf, 1, &r); });
            std::swap(counters_, S.counters2); rtWavefront("sharp", paths_, qA_, CntS, film_, S.sorted); std::swap(counters_, S.counters2); rtDeep(S.sorted, segments + walkBounces());
        } else { rtWavefront("sharp", paths_, qA_, CntS, film_); gr_.pass("queue length", {R(S.probe, Use::Host)}, [](VkCommandBuffer) {}); }
        return;
    }
    // direct light
    std::vector<Graph::Ref> surf = {R(S.surf[cur], Use::CompR), R(S.gbuf, Use::CompR)}; if (rf.steps) surf.push_back(R(S.steps, Use::CompR));
    if (options & RX_QUADS) {
        constexpr uint32_t N = RT_PAIR_SIZE;
        const uint32_t bx = (pw + N - 1) / N + 1, by = (ph + N - 1) / N + 1;
        Push pq = pu; pq.frame = frameAddr();
        const VkPipeline p = pipe("rt_quads.comp");
        gr_.pass("partners", {R(S.surf[cur], Use::CompR), R(S.quads, Use::CompR), R(S.pick, Use::CompW)}, [=, this](VkCommandBuffer c) {
            bind(c, p, pq);
            vkCmdDispatch(c, N * N / (4 * 64), bx, by * RT_PAIRINGS);
        });
        surf.push_back(R(S.pick, Use::CompR));
    }
    auto with = [&](std::vector<Graph::Ref> a) { a.insert(a.end(), surf.begin(), surf.end()); return a; }; const Buffer &di = S.di[cur], &gi = S.gi[cur];
    std::vector<Graph::Ref> tl; if (lists) tl = {R(S.tiles, Use::CompR), R(S.tileOf, Use::CompRW)}; auto plus = [&](std::vector<Graph::Ref> a) { a.insert(a.end(), tl.begin(), tl.end()); return a; };
    Push pv = pu; pv.u[0] = 0; auto candidates = [&] { full("light candidates", "rt_di_init.comp", pu, plus(with({R(di, Use::CompW)}))); }; auto visible = [&] { full("light visibility", tintedGlass() ? "rt_vis.comp:GLASS" : "rt_vis.comp", pv, with({R(di, Use::CompRW), R(S.vis, Use::CompW)}), tintedGlass() ? shadowSpec_ : traceSpec_); };
    const bool beside = S.loop && !live && sideBySide(); // the loops of the last bounces keep few threads busy: the candidates, which need nothing of theirs, wait for them
    if (!beside) { candidates(); visible(); }
    // indirect light: x2, its light sample, then the rest of the path
    rtArgs(CntG, CntCur); const Buffer *in = &S.qG, *out = &qB_; if (glow() || dim) mediumStacks(pu, S.qG, S.rays); const uint32_t loops = 1 + (sc_.lights.empty() ? 0 : std::min(f_.transparentBounces, 3u));
    for (uint32_t k = 0; k < loops; k++) { // lamps in the way do not stop the ray
        Push pt = pu; pt.p[0] = S.hitsB.addr; pt.p[1] = S.rays.addr; pt.p[2] = in->addr; pt.u[0] = CntCur; indirect("GI trace", "pt_trace.comp", pt, CntCur, {R(*in, Use::CompR), R(S.rays, Use::CompR), R(S.hitsB, Use::CompW)}, traceSpec_);
        if (dim) { Push pc = pt; pc.p[4] = S.tailPaths.addr; pc.p[5] = S.tailQ.addr; pc.p[6] = stacks_.addr; indirect("GI media", "rt_cross.comp", pc, CntCur, {R(*in, Use::CompR), R(S.rays, Use::CompR), R(S.hitsB, Use::CompRW), R(S.tailPaths, Use::CompW), R(S.tailQ, Use::CompW), R(S.x2, Use::CompRW), R(stacks_, Use::CompR)}); }
        else if (glow()) { std::swap(frame_, S.frameGlow); mediumStep(pt, *in, *out, S.hitsB, S.rays, S.glow); std::swap(frame_, S.frameGlow); }
        const Buffer& q = k == 0 && sortGame() ? sorted(*in, S.hitsB, "GI sort") : *in;
        Push ph = pt; ph.p[2] = q.addr; ph.p[4] = out->addr; ph.p[5] = shadow_.addr; ph.p[6] = S.tailPaths.addr; ph.p[7] = S.tailQ.addr; std::vector<Graph::Ref> hu = {R(q, Use::CompR), R(S.hitsB, Use::CompR), R(S.rays, Use::CompRW), R(*out, Use::CompW), R(shadow_, Use::CompW), R(S.tailPaths, Use::CompW), R(S.tailQ, Use::CompW), R(S.x2, Use::CompRW)}; if (groups) { hu.push_back(R(S.gbuf, Use::CompR)); hu.push_back(R(film_, Use::CompRW)); }
        if (S.still) hu.push_back(R(S.cache, Use::CompRW));
        indirect("GI shade", "rt_hit.comp", ph, CntCur, plus(hu), sp); // compiled materials here: Classroom 22 % faster, Barbershop 60 % slower
        if (k + 1 < loops) { rtArgs(CntAgain, CntCur); std::swap(in, out); }
    }
    rtStep(CntTail); Push sh = pu; sh.p[0] = shadow_.addr; sh.p[3] = shadowCount(counters_); if (sc_.emitPrograms) indirect("GI emission", "pt_emit.comp", sh, CntShadow, {R(shadow_, Use::CompRW)}, sp); indirect("GI shadows", tintedGlass() ? "rt_shadow.comp:GLASS" : "rt_shadow.comp", sh, CntShadow, {R(shadow_, Use::CompR), R(S.x2, Use::CompRW)}, tintedGlass() ? shadowSpec_ : traceSpec_); // beside the first tail trace they cost more than one after the other
    std::swap(frame_, S.frameTail); const bool cached = live && !rtNoCache(); rtWavefront(cached ? "cache paths" : "tail", S.tailPaths, S.tailQ, CntTail, S.tail, cached ? (tintedGlass() ? 6 : 2) /* a pane has two sides */ : S.deep ? S.sorted : 64, cached, true);
    std::swap(frame_, S.frameTail);
    if (S.deep) {
        gr_.pass("args", {R(counters_, Use::XferR), R(S.counters2, Use::XferW)}, [=, this](VkCommandBuffer c) { VkBufferCopy r{0, 0, 256}; vkCmdCopyBuffer(c, counters_.buf, rt_->counters2.buf, 1, &r); });
        std::swap(counters_, S.counters2); rtWavefront("sharp", paths_, qA_, CntS, film_, S.sorted); std::swap(counters_, S.counters2); rtDeep(S.sorted, segments + walkBounces()); if (beside) { candidates(); gr_.join(); visible(); }
    } std::vector<Graph::Ref> gin = with({R(gi, Use::CompW), R(S.x2, Use::CompRW), R(S.tail, Use::CompR)});
    if (live || S.still) {
        Push pc = pu; full("cache deposits", "rt_cache.comp", pc, {R(S.x2, Use::CompR), R(S.tail, Use::CompR), R(S.cache, Use::CompRW), R(S.cacheAcc, Use::CompRW)}); pc.u[0] = 1; pc.frame = frame_.addr; VkPipeline p = pipe("rt_cache.comp");
        gr_.pass("cache update", {R(S.cache, Use::CompRW), R(S.cacheAcc, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, pc); vkCmdDispatch(c, (1u << CACHE_BITS) / 64, 1, 1); }); gin.push_back(R(S.cache, Use::CompRW));
    }
    full("GI samples", "rt_gi_init.comp", pu, gin);
    if (half) { Push ph = pu; ph.u[0] = 1; full("GI samples shared", "rt_gi_init.comp", ph, gin); }
    const bool moving = live && S.age && changed; if (live && S.age && (direct == 2 || moving)) {
        full("temporal reuse", tintedGlass() ? "rt_temporal.comp:GLASS" : "rt_temporal.comp", pu, {R(S.steps, Use::CompR), R(S.vis, Use::CompRW), R(S.surf[cur], Use::CompR), R(S.gbuf, Use::CompRW), R(S.surf[old], Use::CompR), R(S.di[old], Use::CompR), R(S.gi[old], Use::CompR), R(di, Use::CompRW), R(gi, Use::CompRW), Graph::r(S.img[RtState::Conf], Use::CompR)}, tintedGlass() ? shadowSpec_ : traceSpec_);
        if (moving) full("history confidence", "rt_change.comp", pu, with({Graph::r(S.img[RtState::Conf], Use::CompRW)}));
    }
    // spatial reuse and final shading
    if (rf.pairings) { pv.u[0] = 1; full("pair visibility", tintedGlass() ? "rt_vis.comp:GLASS" : "rt_vis.comp", pv, with({R(di, Use::CompR), R(gi, Use::CompR), R(S.vis, Use::CompRW)}), tintedGlass() ? shadowSpec_ : traceSpec_); }
    if (sc_.emitPrograms) full("emission at light samples", "rt_emit.comp", pu, with({R(di, Use::CompR), R(S.vis, Use::CompR), R(S.emitK, Use::CompW)}), sp);
    std::vector<Graph::Ref> su = with({R(hits_, Use::CompR), R(di, Use::CompR), R(gi, Use::CompR), R(S.vis, Use::CompR), R(S.emitK, Use::CompR), R(S.x2, Use::CompR), R(S.mat, Use::CompR), R(film_, Use::CompRW)}); if (live || low) su.push_back(R(litB, Use::CompW)); su = plus(su);
    if (groups) su.push_back(R(S.tail, Use::CompR));
    if (f_.rest) su.push_back(R(rest_, Use::CompRW));
    full("resampled shading", groups ? "rt_shade.comp:GROUPS" : "rt_shade.comp", ps, su, sp); if (low) rtLowresPass(1); if (lists) rtTilesBuild();
    if (dup) {
        Push pd = pu; pd.frame = frameAddr();
        const VkPipeline p = pipe("rt_dup.comp");
        gr_.pass("sample duplicates", {R(di, Use::CompR), R(gi, Use::CompRW)}, [=, this](VkCommandBuffer c) {
            bind(c, p, pd);
            vkCmdDispatch(c, (w_ + 15) / 16, (h_ + 15) / 16, 1);
        });
    }
    if (!live && own) return;
    if (!live) { if (!S.deep) { rtWavefront("sharp", paths_, qA_, CntS, film_); gr_.pass("queue length", {R(S.probe, Use::Host)}, [](VkCommandBuffer) {}); } return; }
    std::swap(frame_, S.frameSharp); rtWavefront("sharp", paths_, qA_, CntS, S.sfilm, 12, true); std::swap(frame_, S.frameSharp);
    // denoise, compose, antialias
    auto I = [&](int k, Use u) { return Graph::r(S.img[k], u); }; using St = RtState;
    full("denoiser inputs", "rt_pack.comp", pu, {R(S.steps, Use::CompR), R(S.surf[cur], Use::CompR), R(S.gbuf, Use::CompRW), R(S.sfilm, Use::CompRW), R(S.lit, Use::CompR), I(St::Mv, Use::CompW), I(St::Nr, Use::CompW), I(St::Z, Use::CompW), I(St::Diff, Use::CompW), I(St::Spec, Use::CompW)});
    if (S.denoiser == DN_RELAX || S.denoiser == DN_REBLUR) {
        DenoiseFrame d{}; d.index = S.seq; d.restart = S.age == 0; d.confidence = moving; const bool o = f_.cam.type == CAM_ORTHO; mat4(f_.worldToCam, d.worldToView); mat4(S.w2cPrev, d.worldToViewPrev); proj4(f_.cam.frustum, o, f_.cam.nearClip, f_.cam.farClip, d.viewToClip); proj4(S.frustumPrev, o, f_.cam.nearClip, f_.cam.farClip, d.viewToClipPrev);
        d.jitter[0] = f_.jitter.x; d.jitter[1] = f_.jitter.y; d.jitterPrev[0] = S.jitterPrev.x; d.jitterPrev[1] = S.jitterPrev.y; d.range = 1e7f; S.dn->record(gr_, d, {&S.img[St::Mv], &S.img[St::Nr], &S.img[St::Z], &S.img[St::Diff], &S.img[St::Spec], &S.img[St::ODiff], &S.img[St::OSpec], &S.img[St::Conf]});
    }
    if (S.denoiser == DN_OWN) {
        const std::vector<Graph::Ref> guide = {R(S.surf[cur], Use::CompR), R(S.surf[old], Use::CompR), I(St::Mv, Use::CompR), I(St::Z, Use::CompR), I(St::Diff, Use::CompR), I(St::Spec, Use::CompR), I(St::Conf, Use::CompR), I(St::ODiff, Use::CompW), I(St::OSpec, Use::CompW), R(S.own[old], Use::CompR), R(S.own[cur], Use::CompRW)}; Push po = pu; po.p[0] = S.own[old].addr; po.p[1] = S.own[cur].addr;
        for (uint32_t k = 0; k <= 4; k++) { const Buffer &a = S.ownTmp[(k + 1) & 1], &b = S.ownTmp[k & 1]; po.p[2] = a.addr; po.p[3] = b.addr; po.u[0] = k; po.u[1] = k == 4; auto u = guide; u.push_back(R(a, Use::CompR)); u.push_back(R(b, Use::CompW)); full(k ? "own denoiser blur" : "own denoiser history", "rt_own.comp", po, u); }
    }
    std::vector<Graph::Ref> cu = {R(S.gbuf, Use::CompR), R(S.sfilm, Use::CompR), R(film_, Use::CompRW), R(S.color, Use::CompW), I(St::Z, Use::CompR), I(St::Diff, Use::CompR), I(St::Spec, Use::CompR), I(St::ODiff, Use::CompR), I(St::OSpec, Use::CompR)}; if (dim) { cu.push_back(R(S.medT, Use::CompR)); cu.push_back(R(S.glow, Use::CompR)); }
    full("compose", "rt_compose.comp", pu, cu);
    if (S.denoiser == DN_OIDN3) { // takes the noisy picture, and does the antialiasing and the upscaling as well
        Oidn3& D = *S.oidn; const bool bigger = set_.antialiasing == 2, restart = S.age == 0; Push po = pu; po.p[0] = D.in.addr; po.p[1] = D.out.addr; po.p[2] = bigger ? S.clean.addr : 0; po.u[0] = w_; po.u[1] = h_; po.u[2] = D.W; po.u[3] = D.H; po.frame = frameAddr();
        full("denoiser: guides", "rt_oidn.comp", po, {R(S.color, Use::CompR), R(S.gbuf, Use::CompR), I(St::Mv, Use::CompR), I(St::Nr, Use::CompR), I(St::Z, Use::CompR), R(D.in, Use::CompW)});
        gr_.pass("Open Image Denoise 3", {R(D.in, Use::CompR), R(D.out, Use::CompW)}, [&D, restart, j = f_.jitter](VkCommandBuffer c) { D.record(c, -j.x, -j.y, restart); });
        const VkPipeline p = pipe("rt_oidn.comp:OUT"); gr_.pass("denoiser: result", {R(D.out, Use::CompR), R(S.color, Use::CompRW), bigger ? R(S.clean, Use::CompW) : R(film_, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, po); vkCmdDispatch(c, (po.u[2] + 7) / 8, (po.u[3] + 7) / 8, 1); });
    }
    rtBlur();
    if (S.denoiser == DN_OIDN3) {} else if (set_.antialiasing == 2) rtUpscale(changed);
    else if (set_.antialiasing != 0) full("antialiasing", "rt_taa.comp", pu, {R(S.color, Use::CompR), R(S.taa[old], Use::CompR), R(S.taa[cur], Use::CompW), R(film_, Use::CompRW), I(St::Z, Use::CompR), I(St::Mv, Use::CompR), I(St::Conf, Use::CompR)});
    S.camPrev = f_.cam.toWorld; S.w2cPrev = f_.worldToCam; S.frustumPrev = f_.cam.frustum; S.jitterPrev = f_.jitter; S.flip ^= 1; S.seq++; S.age++;
}
} // namespace tb
