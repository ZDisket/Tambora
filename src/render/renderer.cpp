#include "core/shaders.h"
#include "renderer.h"
#include "core/win_paths.h"
#include <cstdio>
#include "super_resolution.inl"
#include "render/matgen.h"
#include "shared/vm_ops.h"
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace tb {
using namespace gpu;

Renderer::Renderer(Gpu& g, Graph& gr, Scene& s, const Buffer& luts) : g_(g), gr_(gr), sc_(s), luts_(luts), oidn_(g) { frame_ = g.buffer(2 * kRing * kFrameStride, "frame constants", Mem::Upload); try { counters_ = g.buffer(256, "queue counters", Mem::Device, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); } catch (...) { g.destroy(frame_); throw; } }
Renderer::~Renderer() { if (g_.lost) return;
    // a render of one frame (F12 at one sample, a still) counted but did not read the counts: read them now, for the next render of the scene
    if (rt_ && rt_->coming.valid()) rt_->coming.get(); // it uses a queue of the device
    if (matWant_) { vkDeviceWaitIdle(g_.dev); readCoverage(); }
    release(); g_.destroy(used_); if (rt_) rt_->destroy(g_); g_.destroy(lightBuf_); g_.destroy(camLights_); g_.destroy(bins_); g_.destroy(scatter_); for (auto& [n, m] : mats_) for (Buffer* b : {&m.lists, &m.tab, &m.bins}) g_.destroy(*b); for (Buffer& b : matOld_) g_.destroy(b); g_.destroy(frame_); g_.destroy(counters_); }
std::vector<Buffer*> Renderer::pixelBuffers() { return {&film_, &wfilm_, &hits_, &paths_, &qA_, &qB_, &shadow_, &resolve_, &viewPack_, &viewSmall_, &sss_, &sssQ0_, &sssQ1_, &t0Sss_, &color_, &req_, &ao_, &color1_, &req1_, &hits1_, &catPaths_, &catHits_, &catQ_, &adapt_, &rest_, &qC_, &keys_, &stacks_, &stacksNee_, &kbuf_, &volHalf_}; }
void Renderer::takeBuffers(Renderer& old) {
    if (&g_ != &old.g_ || g_.lost || !old.film_ || film_ || rt_ || old.lean_ || old.history_[0] || (old.rt_ && old.rt_->lw)) return;
    auto a = pixelBuffers(), b = old.pixelBuffers(); uint64_t sum = old.stage_.size + old.images_.b.size + old.images3_.size + (uint64_t)old.w_ * old.h_ * 12, used, total; for (Buffer* x : b) sum += x->size; if (old.rt_) for (Buffer* x : old.rt_->pixel()) sum += x->size; g_.budget(used, total);
    if (sum > std::min<uint64_t>(total / 16, 768ull << 20)) return; // larger pictures take so long that 10 ms do not count, and the memory is better free between stills
    for (size_t k = 0; k < a.size(); k++) std::swap(*a[k], *b[k]);
    std::swap(stage_, old.stage_); std::swap(images_, old.images_); std::swap(images3_, old.images3_); std::swap(bins_, old.bins_); std::swap(vis_, old.vis_); std::swap(visSlot_, old.visSlot_); std::swap(depth_, old.depth_); std::swap(depthTex_, old.depthTex_); std::swap(cam_, old.cam_); cam_.uploaded = ~0ull; std::swap(w_, old.w_); std::swap(h_, old.h_); std::swap(stride_, old.stride_); std::swap(streams_, old.streams_);
    rt_ = std::move(old.rt_); if (rt_) rt_->forget();
}
void Renderer::release() {
    dropSR();
    freeAtlas(); freeShadows(); freeCamCull();
    for (auto& b : history_) g_.destroy(b);
    for (auto* G : {&past_, &pastClean_}) for (auto& b : G->buf) g_.destroy(b); for (Buffer* b : {&poses_, &midTable_}) g_.destroy(*b);
    validHistory_ = filtered_ = past_.valid = pastClean_.valid = false;
    g_.destroy(stage_); for (Buffer& b : g_.passStage) if (b.size > (128u << 20)) g_.destroy(b); std::vector<float>().swap(readback_);
    for (Buffer* b : pixelBuffers()) g_.destroy(*b); g_.destroy(images_); g_.destroy(images3_); lean_ = false;
    if (visSlot_ != ~0u) { g_.removeStorageImage(visSlot_); visSlot_ = ~0u; } if (depthTex_ != ~0u) { g_.removeTexture(depthTex_, false); depthTex_ = ~0u; } g_.destroy(vis_); g_.destroy(depth_);
}
VkPipeline Renderer::pipe(const std::string& sh, const std::vector<uint32_t>& spec) {
    std::string k = sh; for (uint32_t s : spec) k += "/" + std::to_string(s); auto& p = pipes_[k]; if (p) return p;
    bool standIn = false; p = g_.shaders->pick(PipeDesc::compute(sh, spec), &standIn); if (standIn) standIns_.insert(k); return p;
}
VkPipeline Renderer::raster(const std::string& key, const GfxDesc& d) { bool standIn = false; VkPipeline p = g_.shaders->pick(PipeDesc::raster(d), &standIn); if (standIn) standIns_.insert(key); return p; }
// Compiled materials ------------------------------------------------------------------------------------------------------
namespace {
struct MatChoice { // per scene code, budget and part size, for the process: a later render of the same code finds it (not per shader:
    // they register one by one in a frame, and a key over them made each render count and compile again, inside its frames)
    struct Part { std::string shader; std::vector<uint32_t> keys; uint32_t programs; };
    bool made = false, counted = false; std::map<std::string, std::vector<double>> weight; std::map<std::string, std::vector<uint32_t>> spec; std::map<std::string, std::vector<Part>> parts; std::map<std::string, bool> covered;
};
VkDeviceSize matListBytes(size_t parts) { return (4 + 1028 * (parts + 1) + 255) & ~VkDeviceSize(255); } // the dispatches' key lists for one ready set
std::mutex gMatM; std::map<uint64_t, MatChoice>& matChoices() { static auto* m = new std::map<uint64_t, MatChoice>; return *m; }
// The code as the frame before had it, for scenes whose materials change from frame to frame: a constant that has changed once is read from the buffer from then on, and the compiled programs last
struct MatShape { std::vector<uint32_t> code; std::vector<uint8_t> words; std::vector<bool> loose; }; // words: materialWords(), made at the first change
std::map<uint64_t, MatShape>& matShapes() { static auto* m = new std::map<uint64_t, MatShape>; return *m; }
double matBudget() { const char* e = std::getenv("TAMBORA_MATGEN_BUDGET"); return e ? std::atof(e) : 25.0; } // estimated seconds of compiling (measured: 0.9 to 1.4 times that, cold)
// Per shader: seconds a part costs more than one of rt_gbuf (cold, measured on the parts of the four demo scenes, within about 30 %); what a
// compiled instruction per entry saves against rt_gbuf (FULL, each shader alone at 25 s: pt_shade 13 to 24 ms per 32 frames in all four
// scenes, rt_gbuf -1 to 25 ms); the fewest instructions worth splitting the pass, and per sort key (rt_gbuf: BMW's 59 made its G-buffer
// slower, and keys of fewer than 6 ran as fast in the interpreter; pt_shade gains from all: BMW's sharp shade 26 -> 21 ms with 6 or more, 15 with all)
MatTarget matTarget(const std::string& base) { MatTarget t; if (!base.compare(0, 8, "pt_shade")) { t.base = 2.5; t.gain = 2; } else { t.floor = 100; t.least = 6; } return t; }
}
bool Renderer::matChoose() { // false: one frame counts the entries per sort key first (readCoverage)
    std::lock_guard<std::mutex> l(gMatM); MatChoice& c = matChoices()[matCode_];
    if (!c.made) {
        if (!c.counted) { if (!matWant_) { matWant_ = true; for (auto& [n, m] : mats_) m.sites = 0; } return false; } // a shader that joins later counts on
        std::vector<std::vector<uint32_t>> kp(256); for (auto& m : sc_.mats) if (m.pcSurface != ~0u) kp[m.flags >> gpu::MAT_KEY_SHIFT].push_back(m.pcSurface);
        kp[0].clear(); kp[1].clear(); // misses and lamps (pt_sort.comp): the world's and the lamps' programs
        // stay with the interpreter: compiled code is close to its pictures, not equal to the bit, and what is compiled depends on what earlier
        // renders counted (a reused session showed another world than a fresh one, tests/addon/t_reuse.py). Misses and lamp hits are cheap
        bool interp[2] = {sc_.world.material < sc_.mats.size() && sc_.mats[sc_.world.material].pcSurface != ~0u, false};
        for (auto& L : sc_.lights) if (L.pc != ~0u) interp[1] = true;
        std::vector<std::string> names; std::vector<MatTarget> ts; uint32_t feat = 0;
        for (auto& [n, w] : c.weight) { MatTarget t = matTarget(n); t.keyPrograms = kp; t.weight = w; names.push_back(n); ts.push_back(std::move(t)); if (c.spec[n].size() > 3) feat |= c.spec[n][3] & gpu::BF_ALL; }
        MatGen g = generateMaterials(sc_.codeHost, ts, matBudget_, feat, &matLoose_); c.made = true;
        if (!g.ok) logf("compiled materials: %s", g.why.c_str());
        else {
            const bool log = std::getenv("TAMBORA_SHADER_LOG"); if (log) logf("compiled materials: %u programs, %u instructions in %zu parts (about %.0f s of compiling), %u left to the interpreter", g.programs, g.instructions, g.parts.size(), g.seconds, g.left);
            for (MatPart& pt : g.parts) {
                const std::string& base = names[pt.target]; const std::string src = materialSource(base, pt, c.spec[base][0]); if (src.empty()) { logf("compiled materials: no source for %s", base.c_str()); continue; }
                uint64_t h = 1469598103934665603ull; for (unsigned char x : src) { h ^= x; h *= 1099511628211ull; }
                char n[40]; std::snprintf(n, sizeof n, ":M%016llx", (unsigned long long)h); const std::string name = base + n;
                if (!hasShader(name)) addShader(name, h, [src](std::vector<uint32_t>& w, std::string& why) { return compileGlsl(src, w, why); });
                if (log) logf("compiled materials: %s: %zu programs, %zu keys, about %.1f s", name.c_str(), pt.programs.size(), pt.keys.size(), pt.seconds);
                c.parts[base].push_back({name, pt.keys, uint32_t(pt.programs.size())});
            }
            for (auto& [base, ps] : c.parts) { // keys without programs (misses without a world program, materials without a surface program) go with the first part
                std::vector<bool> in(256, false); for (auto& p : ps) for (uint32_t k : p.keys) in[k] = true;
                bool all = true; for (uint32_t k = 0; k < 256; k++) if (!in[k]) { if (kp[k].empty() && !(k < 2 && interp[k])) ps[0].keys.push_back(k); else all = false; }
                c.covered[base] = all;
            }
        }
    }
    for (auto& [n, m] : mats_) { // a shader that did not run in the counted frame, or with other constants, is left to the interpreter
        if (m.chosen) continue;
        m.chosen = true; m.ready = 0; m.parts.clear(); m.programs.clear(); m.keys.clear(); m.covered = c.covered.count(n) && c.covered[n];
        if (auto it = c.parts.find(n); it != c.parts.end() && c.spec[n] == m.spec) for (auto& p : it->second) { m.parts.push_back(p.shader); m.programs.push_back(p.programs); m.keys.push_back(p.keys); std::sort(m.keys.back().begin(), m.keys.back().end()); }
        if (m.lists) { matOld_.push_back(m.lists); m.lists = {}; } while (matOld_.size() > 16) { g_.destroy(matOld_.front()); matOld_.erase(matOld_.begin()); } // frames in flight may read the old lists
        if (m.parts.empty()) continue;
        m.lists = g_.buffer(matListBytes(m.parts.size()) * (m.parts.size() + 1), "compiled sort keys", Mem::Upload);
        if (!m.tab) m.tab = g_.buffer(512 + 4096 * (kMatParts + 1), "compiled sort key ranges", Mem::Device, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    }
    return true;
}
void Renderer::materialPass(const std::string& name, const std::string& base, const std::string& alt, const std::vector<uint32_t>& spec, Push pu, uint32_t slot, bool wide, std::vector<Graph::Ref> uses) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const bool gbuf = !base.compare(0, 7, "rt_gbuf");
    auto plain = [&] { indirect(name, alt, pu, slot, uses, spec); };
    // TAMBORA_COMPILED_MATERIALS: 0 off (the interpreter), wait: no stand-in, the first frame waits for the compile. Where pictures are compared
    // (TAMBORA_STAND_INS=0, tests) it waits too: what is cached must not decide which frames ran which code
    const char* e = std::getenv("TAMBORA_COMPILED_MATERIALS"); const char* si = std::getenv("TAMBORA_STAND_INS");
    if (!materialCompiler() || (e && *e == '0') || spec.empty()) return plain();
    const bool wait = (e && !std::strcmp(e, "wait")) || (si && *si == '0');
    if (auto it = mats_.find(base); it == mats_.end() || it->second.spec != spec) { // a shader not seen before: all choose again
        MatShader& m = mats_[base]; for (Buffer* b : {&m.lists, &m.tab, &m.bins}) if (*b) { matOld_.push_back(*b); *b = {}; }
        m = MatShader{}; m.alt = alt; m.spec = spec;
    }
    MatShader& M = mats_[base];
    const char* pe = std::getenv("TAMBORA_MATGEN_PART"); const double part = pe ? std::atof(pe) : 0.0;
    const uint64_t seen = sc_.codeVersion * 0x9E3779B97F4A7C15ull ^ sc_.look * 0xC2B2AE3D27D4EB4Full ^ uint64_t(sc_.lights.size()) << 32 ^ sc_.world.material;
    if (seen != matSeen_ || matBudget() != matBudget_ || part != matPart_) { // the programs changed (a hash, so that the same code finds its choice again)
        matSeen_ = seen; matBudget_ = matBudget(); matPart_ = part; uint64_t h = 1469598103934665603ull; auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        for (auto& m : sc_.mats) { mix(m.pcSurface); mix(m.flags >> gpu::MAT_KEY_SHIFT); }
        mix(sc_.world.material < sc_.mats.size() ? sc_.mats[sc_.world.material].pcSurface : ~0u); for (auto& L : sc_.lights) mix(L.pc);
        const auto& code = sc_.codeHost; mix(code.size()); {
            std::lock_guard<std::mutex> l(gMatM); auto& shapes = matShapes(); if (shapes.size() > 16 && !shapes.count(h)) shapes.clear(); MatShape& s = shapes[h]; if (s.code.size() != code.size()) { s = MatShape{}; s.code = code; }
            std::vector<uint32_t> other; for (uint32_t i = 0; i < code.size(); i++) if (s.code[i] != code[i] && !(i < s.loose.size() && s.loose[i])) other.push_back(i);
            if (!other.empty()) {
                if (s.words.empty()) { std::vector<uint32_t> ps; for (auto& m : sc_.mats) ps.push_back(m.pcSurface); std::sort(ps.begin(), ps.end()); ps.erase(std::unique(ps.begin(), ps.end()), ps.end()); s.words = materialWords(s.code, ps); }
                s.loose.resize(code.size()); for (uint32_t i : other) { if (s.words[i] == 1) { s.words.clear(); s.loose.clear(); break; } s.loose[i] = true; } // other instructions: another scene, which learns anew
                s.code = code;
            }
            matLoose_ = s.loose;
        }
        for (size_t i = 0; i < code.size(); i++) mix(i < matLoose_.size() && matLoose_[i] ? 0x100000000ull : code[i]);
        uint64_t bb; std::memcpy(&bb, &matBudget_, 8); mix(bb); std::memcpy(&bb, &matPart_, 8); mix(bb);
        if (h != matCode_) { matCode_ = h; for (auto& [n, m] : mats_) m.chosen = false; std::lock_guard<std::mutex> l(gMatM); if (auto it = matChoices().find(h); it == matChoices().end() || !it->second.made) { matNew_ = true; matFresh_++; } } // a count under way goes on: it is per shader
    }
    if (!matNew_) matFresh_ = 0; if (!wait && matFresh_ > 3) return plain(); // programs that are others in every frame are gone before they are compiled: the interpreter, until a frame has those of the one before
    if (!M.chosen && !matChoose()) { // this frame counts the entries per sort key of every such shader
        if (matWant_ && M.sites < 16) {
            if (!M.bins) M.bins = g_.buffer(16 * 1028, "material coverage", Mem::Readback);
            const uint32_t i = M.sites++, none = ~0u; g_.write(M.bins, 1028ull * i + 1024, &none, 4);
            gr_.pass(name + " coverage", {R(bins_, Use::XferR), R(counters_, Use::XferR), R(M.bins, Use::XferW)}, [b = bins_.buf, c = counters_.buf, o = M.bins.buf, i](VkCommandBuffer cb) {
                const VkBufferCopy a{1024, 1028ull * i, 1024}, n{4ull * 3 /* CNT_CUR */, 1028ull * i + 1024, 4}; vkCmdCopyBuffer(cb, b, o, 1, &a); vkCmdCopyBuffer(cb, c, o, 1, &n); });
        }
        return plain();
    }
    if (M.parts.empty()) return plain();
    std::vector<size_t> ready; uint32_t used = 0; const size_t np = M.parts.size(); // the parts whose pipeline is ready (or waited for)
    auto key = [&](size_t i) { std::string k = M.parts[i]; for (uint32_t s : spec) k += "/" + std::to_string(s); return k; };
    if (wait) for (size_t i = 0; i < np; i++) { const std::string k = key(i); if (!pipes_.count(k) && matQueued_.insert(k).second) g_.shaders->queue({PipeDesc::compute(M.parts[i], spec)}, Prio::Swap); } // in parallel
    for (size_t i = 0; i < np; i++) {
        const std::string k = key(i); auto& p = pipes_[k];
        if (!p) {
            const PipeDesc d = PipeDesc::compute(M.parts[i], spec); bool standIn = false; VkPipeline r = VK_NULL_HANDLE;
            try { r = g_.shaders->ready(d, &standIn); } catch (const Error&) { r = VK_NULL_HANDLE; }
            if (r && !standIn) p = r;
            else if (wait) { try { p = g_.shaders->get(d); } catch (const Error& x) { logf("compiled materials: %s", x.what()); } }
            else { if (matQueued_.insert(k).second) g_.shaders->queue({d}, Prio::Swap); standIns_.insert(k); pipes_.erase(k); continue; } // asked again when a pipeline becomes ready
            if (!p) { pipes_.erase(k); continue; }
        }
        ready.push_back(i); used += M.programs[i];
    }
    matUsed_ = std::max(matUsed_, used);
    if (ready.size() == np && np == 1 && M.covered) { indirect(name, pipes_[key(0)], pu, slot, std::move(uses)); return; } // one part runs everything: no table
    if (ready.empty()) return plain();
    const bool rest = ready.size() < np || !M.covered; std::vector<bool> in(256, false); std::vector<VkPipeline> pipes; std::vector<uint32_t> modes;
    for (size_t i : ready) { pipes.push_back(pipes_[key(i)]); modes.push_back(1); for (uint32_t x : M.keys[i]) in[x] = true; }
    if (rest) { pipes.push_back(pipe(alt, spec)); modes.push_back(2); } // the interpreter for the keys of no ready part
    const VkDeviceSize at = matListBytes(np) * ready.size(); // the ready set only grows: its size names it
    if (ready.size() > M.ready || !M.ready) {
        std::vector<uint32_t> w(matListBytes(np) / 4, 0u); w[0] = uint32_t(pipes.size()); size_t d = 0;
        auto list = [&](const std::vector<uint32_t>& ks) { // runs of consecutive keys: few entries for the thread to search
            uint32_t* l = w.data() + 1 + 257 * d++; for (size_t i = 0; i < ks.size(); i++) if (!i || ks[i] != ks[i - 1] + 1) { l[1 + 2 * l[0]] = ks[i]; l[2 + 2 * l[0]] = ks[i]; l[0]++; } else l[2 * l[0]] = ks[i]; };
        for (size_t i : ready) list(M.keys[i]);
        if (rest) { std::vector<uint32_t> ks; for (uint32_t k = 0; k < 256; k++) if (!in[k]) ks.push_back(k); list(ks); }
        g_.write(M.lists, at, w.data(), w.size() * 4); M.ready = uint32_t(ready.size());
    }
    Push t{}; t.p[0] = M.lists.addr + at; t.p[1] = M.tab.addr; t.p[3] = counters_.addr; t.p[6] = bins_.addr; t.u[0] = wide; t.frame = frameAddr(); const VkPipeline tp = pipe("rt_gbuf_parts.comp");
    gr_.pass(name + " parts", {R(bins_, Use::CompR), R(counters_, Use::CompR), R(M.tab, Use::CompW)}, [this, tp, t, n = uint32_t(pipes.size())](VkCommandBuffer c) { bind(c, tp, t); vkCmdDispatch(c, n, 1, 1); });
    // one pass without barriers between its dispatches: they shade different entries and append to the queues with atomics, so the GPU
    // overlaps them (with a barrier after each, 6 small parts made BMW's G-buffer 35 % slower)
    uses.push_back(R(M.tab, Use::CompR)); uses.push_back(R(M.tab, Use::Indirect)); pu.frame = frameAddr();
    gr_.pass(name, std::move(uses), [this, pipes, modes, pu, gbuf, tab = M.tab](VkCommandBuffer c) mutable {
        for (size_t d = 0; d < pipes.size(); d++) {
            const VkDeviceAddress T = tab.addr + 512 + 4096 * d;
            if (gbuf) { pu.u[1] = modes[d]; pu.u[2] = uint32_t(T); pu.u[3] = uint32_t(T >> 32); } else pu.p[9] = T; // rt_gbuf.comp; pt_shade.comp
            bind(c, pipes[d], pu); vkCmdDispatchIndirect(c, tab.buf, 12 * d);
        }
    });
}
// After the frame that counted: the entries per sort key of each shader (all its sorted dispatches of that frame) decide the choice
bool Renderer::readCoverage() { // true: the choice can be made, the frame is recorded again
    if (!matWant_) return false;
    std::map<std::string, std::vector<double>> w; std::map<std::string, std::vector<uint32_t>> sp;
    for (auto& [n, m] : mats_) {
        if (!m.sites) continue; std::vector<double>& v = w[n]; v.assign(256, 0.0); sp[n] = m.spec;
        for (uint32_t i = 0; i < m.sites; i++) {
            const uint32_t* b = (const uint32_t*)g_.mappedRead(m.bins, 1028ull * i, 1028); if (b[256] == ~0u) return false; // not copied yet
            for (uint32_t k = 0; k < 256; k++) v[k] += double((k < 255 ? b[k + 1] : b[256]) - b[k]);
        }
    }
    std::lock_guard<std::mutex> l(gMatM); MatChoice& c = matChoices()[matCode_]; c.weight = std::move(w); c.spec = std::move(sp); c.counted = true; matWant_ = false; return true;
}
bool Renderer::swapPipelines() {
    if (readCoverage()) return true;
    if (standIns_.empty() || g_.shaders->generation() == seenGeneration_) return false; seenGeneration_ = g_.shaders->generation();
    bool any = false; for (auto it = standIns_.begin(); it != standIns_.end();) { pipes_.erase(*it); it = standIns_.erase(it); any = true; } // asked again at the next use: exact when ready, else the stand-in again
    return any;
}
void Renderer::bind(VkCommandBuffer c, VkPipeline p, const Push& pu, VkPipelineBindPoint bp) { vkCmdBindPipeline(c, bp, p); vkCmdBindDescriptorSets(c, bp, g_.pipeLayout, 0, 1, &g_.set, 0, nullptr); vkCmdPushConstants(c, g_.pipeLayout, VK_SHADER_STAGE_ALL, 0, sizeof pu, &pu); }
void Renderer::full(const std::string& name, const std::string& sh, Push pu, std::vector<Graph::Ref> uses, const std::vector<uint32_t>& spec) {
    VkPipeline p = pipe(sh, spec); pu.frame = frameAddr(); gr_.pass(name, std::move(uses), [=, this](VkCommandBuffer c) { bind(c, p, pu); vkCmdDispatch(c, (w_ + 7) / 8, (h_ + 7) / 8, 1); });
}
void Renderer::indirect(const std::string& name, const std::string& sh, Push pu, uint32_t slot, std::vector<Graph::Ref> uses, const std::vector<uint32_t>& spec) { indirect(name, pipe(sh, spec), pu, slot, std::move(uses)); }
void Renderer::indirect(const std::string& name, VkPipeline p, Push pu, uint32_t slot, std::vector<Graph::Ref> uses) {
    pu.frame = frameAddr(); uses.push_back(Graph::r(counters_, Use::Indirect)); uses.push_back(Graph::r(counters_, Use::CompRW));
    gr_.pass(name, std::move(uses), [=, this, args = counters_.buf](VkCommandBuffer c) { bind(c, p, pu); vkCmdDispatchIndirect(c, args, 64 + 12 * slot); });
}


// Memory is short once the samples are taken: what only the rays need goes, and begin() makes it anew. The film stays, and what is known of the frames before
bool Renderer::spare() {
    if (lean_ || !paths_ || rtLive() || (done_ < set_.samples && active_)) return false; /* more samples may follow */ gr_.execute(); gr_.drop(); leanMedia_ = !!stacks_; lean_ = true; if (rt_) rt_->release(g_);
    for (Buffer* b : {&wfilm_, &hits_, &paths_, &qA_, &qB_, &qC_, &keys_, &shadow_, &stacks_, &stacksNee_}) g_.destroy(*b); logf("denoiser: too little GPU memory is left, the buffers of the rays make room"); return true;
}
// The denoiser's pictures, colour, albedo, normal and result, are taken at the start of a render and kept for the next frame. Taken at the end they were missing when another program had filled the
// card in the meantime: the processor denoised, ten seconds a picture and without the filter over time
void Renderer::holdDenoiser() {
    const uint32_t d = set_.denoiser == ~0u ? (set_.tier == 3 ? 2u : 0u) : set_.denoiser; const VkDeviceSize k = (VkDeviceSize)w_ * h_ * 64; const bool on = d >= 2 && d <= 3 && !rtLive() && !reconstruct_;
    if (!on || !steady_ || images3_.size != k) g_.destroy(images3_); if (!on || steady_ || images_.b.size < k) g_.destroy(images_); if (!on) return;
    try { if (steady_) sc_.withShrink([&] { if (!images3_) images3_ = g_.buffer(k, "denoiser images"); film3(); }); else if (oidn_.sharing()) images(); }
    catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; logf("denoiser: no room for its pictures at the start (%s)", e.what()); } // denoise() makes some, or says what it did instead
}
Gpu::Exported& Renderer::images() { const VkDeviceSize k = (VkDeviceSize)w_ * h_ * 64; if (images_.b.buf && images_.b.size >= k) g_.exportAgain(images_); else { g_.destroy(images_); images_ = g_.exported(k, "denoiser images"); } return images_; }

// The raster visibility pass writes hits directly. Panoramas use camera rays,
// and extra data passes can require retained alpha paths.
bool Renderer::rasterOnly() const {
    return set_.tier == 0 && sc_.cam.type <= gpu::CAM_ORTHO && !sc_.hasMedia()
        && !(set_.passMask & ~1u) && !set_.aovCount && !set_.lightGroupCount;
}

void Renderer::allocate() {
    const VkDeviceSize n = (VkDeviceSize)w_ * h_, slots = n * streams_; const bool rays = lean_; if (!rays) release(); // rays: the rest is still there, and with it the light of the frames before
    try {
        if (!rays) {
            film_ = g_.buffer(n * 16 * stride_, "film");
            resolve_ = g_.buffer(n * 16, "resolve"); if (!bins_) { bins_ = g_.buffer(2048, "sort bins"); g_.submit([&](VkCommandBuffer c) { vkCmdFillBuffer(c, bins_.buf, 0, VK_WHOLE_SIZE, 0); Gpu::barrierAll(c); }); }
            vis_ = g_.image(w_, h_, VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, "visibility"); visSlot_ = g_.addStorageImage(vis_); depth_ = g_.image(w_, h_, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "depth"); depthTex_ = g_.addTexture(depth_);
        }
        if (streams_ > 1) wfilm_ = g_.buffer(slots * 16 * stride_, "wavefront film");
        hits_ = g_.buffer(slots * 20, "hits");
        if (rasterOnly()) { lean_ = false; return; }
        paths_ = g_.buffer(slots * 64, "paths"); qA_ = g_.buffer(slots * 4, "queue A"); qB_ = g_.buffer(slots * 4, "queue B"); shadow_ = g_.buffer(slots * (sc_.hasMedia() ? 160 : 80), "shadow requests"); if (sc_.hasMedia()) { stacks_ = g_.buffer(slots * 32, "media stacks"); stacksNee_ = g_.buffer(slots * 32, "media stacks at light samples"); } qC_ = g_.buffer(slots * 4, "sorted queue"); keys_ = g_.buffer(slots * 4, "sort keys"); lean_ = false;
    } catch (const Error& e) {
        release(); const std::string px = std::to_string(w_) + " x " + std::to_string(h_); w_ = h_ = 0; if (e.code != Err::OutOfMemory) throw;
        char m[200]; std::snprintf(m, sizeof m, ". The picture of %s pixels needs %.0f MB of GPU memory: lower the resolution, switch off render passes or free memory", px.c_str(), n * ((rasterOnly() ? 96.0 : 256.0) + 16.0 * (stride_ - 3)) / 1048576.0); throw Error(e.code, e.what() + std::string(m), e.need);
    } catch (...) { release(); w_ = h_ = 0; throw; }
}

static double filterWeight(uint32_t type, double x, double w) { // x in [-w/2, w/2], w: support
    if (type == 0) return std::fabs(x) <= 0.5 ? 1 : 0; const double v = 2 * x / w;
    if (type == 1) return std::exp(-18 * v * v); // as in Cycles: exp(-2 (6x/w)^2)
    const double t = 2 * 3.14159265358979 * (x / w + 0.5); return 0.35875 - 0.48829 * std::cos(t) + 0.14128 * std::cos(2 * t) - 0.01168 * std::cos(3 * t);
}

Affine camInverse(const Affine& a) { const vec4 *r = &a.r0; double m[3][3]; for (int i = 0; i < 3; i++) { m[i][0] = r[i].x; m[i][1] = r[i].y; m[i][2] = r[i].z; } const double d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]); if (!(std::fabs(d) > 1e-30)) throw Error(Err::BadArgument, "camera matrix is singular"); Affine o; vec4* q = &o.r0; for (int i = 0; i < 3; i++) { double c[3]; for (int j = 0; j < 3; j++) { const int a0 = (j + 1) % 3, a1 = (j + 2) % 3, b0 = (i + 1) % 3, b1 = (i + 2) % 3; c[j] = (m[a0][b0] * m[a1][b1] - m[a0][b1] * m[a1][b0]) / d; } q[i] = {(float)c[0], (float)c[1], (float)c[2], (float)-(c[0] * r[0].w + c[1] * r[1].w + c[2] * r[2].w)}; } return o; }

void Renderer::begin(const tbSettings& s) {
    if (!s.width || !s.height || s.width > 32768 || s.height > 32768) throw Error(Err::BadArgument, "a picture of " + std::to_string(s.width) + " x " + std::to_string(s.height) + " pixels is not possible: each side must be 1 to 32768");
    if (s.width != set_.width || s.height != set_.height || s.tier != set_.tier) gr_.expectAnew((double)s.width * s.height);
    matNew_ = false; usedKnown_ = began_ = false; clean_.clear(); gr_.drop(); beside_.clear(); set_ = s; oidnFast_ = set_.denoiser == 11; if (oidnFast_) set_.denoiser = 10; steady_ = set_.denoiser == 12 && (set_.tier == 1 || set_.tier == 2) && !sc_.hasCatcher && sc_.cam.type <= gpu::CAM_ORTHO; if (set_.denoiser == 12) set_.denoiser = 8; if (!steady_) { film3_.reset(); for (Buffer* b : {&seen_[0], &seen_[1], &change_}) g_.destroy(*b); seenValid_ = false; } base_ = steady_ && set_.minSamples && set_.minSamples < set_.samples ? set_.minSamples : 0; if (!base_) seenValid_ = false; restart_ = midDone_ = false;
    gather_ = (set_.denoiser == 8 || set_.denoiser == 9) && set_.tier > 0 && !sc_.hasCatcher; gathered_ = false; if (set_.denoiser == 8 || set_.denoiser == 9) set_.denoiser -= 6; /* Open Image Denoise (9: fast), fed by gather() */ sc_.keepStrands = false; if (!gather_) { sc_.keepPoses = false; for (auto* G : {&past_, &pastClean_}) for (auto& b : G->buf) g_.destroy(b); for (Buffer* b : {&poses_, &midTable_}) g_.destroy(*b); past_.valid = pastClean_.valid = false; } if (!g_.caps.rayQuery && set_.tier > 0) { logf("no ray query support: falling back to the raster tier"); set_.tier = 0; }
    if (sr_.session && (sr_.w != s.width || sr_.h != s.height || sr_.W != s.outputWidth || sr_.H != s.outputHeight ||
        sr_.mode != s.antialiasing || sr_.tier != set_.tier)) dropSR();
    // Release incompatible histories before asking for the next frame's buffers.
    const bool realtimeTier = set_.tier == 1 || set_.tier == 2;
    const bool nextLive = realtimeTier && sc_.cam.type <= gpu::CAM_ORTHO && !finalRender();
    if (rt_ && !realtimeTier) {
        rt_->destroy(g_);
        rt_.reset();
    } else if (rt_ && rt_->live && !nextLive) {
        if (s.width != w_ || s.height != h_) rt_->release(g_);
        else rt_->releaseLive(g_);
    } else if (rt_ && (s.width != w_ || s.height != h_)) {
        auto denoiser = std::move(rt_->oidn);
        auto starting = std::move(rt_->coming);
        rt_->release(g_);
        rt_->oidn = std::move(denoiser);
        rt_->coming = std::move(starting);
    }
    sc_.incrementalEmitters = (s.flags & RTS_NO_WAIT) && !std::getenv("TAMBORA_FULL_EMITTERS");
    sc_.fibreWidth = s.width; sc_.wantEmitters = set_.tier == 0 || (nextLive && dims());
    if (!set_.shadows || (set_.tier != 0 && !nextLive) || s.width != w_ || s.height != h_) {
        freeAtlas(); freeShadows();
    }
    sc_.setGlassShadows(set_.tier > 0 ? s.glassShadows : 0); auto tb0 = std::chrono::steady_clock::now(); auto lapB = [&](const char* n) { const auto t = std::chrono::steady_clock::now(); sc_.host(n, std::chrono::duration<double, std::milli>(t - tb0).count()); tb0 = t; }; sc_.withShrink([&] { sc_.commit(luts_); tb0 = std::chrono::steady_clock::now(); sc_.buildTlas(0); }); lapB("begin: scene acceleration structure");
    if (nextLive && dims() && !sc_.haveEmitters_) { sc_.wantEmitters = true; sc_.commit(luts_); } // smoke in real time is lit as in the raster tier, which wants the list of emissive objects
    // Materials and volumes can change without a viewport resize.
    if (set_.tier != 0 && !(nextLive && dims())) {
        freeAtlas(); freeShadows(); g_.destroy(lightBuf_);
    }
    const bool layers = set_.tier == 0 && sc_.cam.type <= gpu::CAM_ORTHO;
    if (set_.tier != 0) for (Buffer* b : {&color_, &req_, &ao_}) g_.destroy(*b);
    if (!layers || !sc_.hasRefract) for (Buffer* b : {&color1_, &req1_, &hits1_}) g_.destroy(*b);
    if (!layers || !sc_.hasSss || set_.subsurface) g_.destroy(t0Sss_);
    const uint32_t aovs = std::min(s.aovCount, 16u), dataBits = 1u << TB_PASS_DEPTH | 1u << TB_PASS_POSITION | 1u << TB_PASS_UV | 1u << TB_PASS_VECTOR | 1u << TB_PASS_OBJECT_INDEX | 1u << TB_PASS_MATERIAL_INDEX | 1u << TB_PASS_MIST, crypto = s.passMask >> TB_PASS_CRYPTO_OBJECT & 7;
    // The depth and index passes commonly enabled in Blender don't need the fifteen lighting slots.
    // Normal is accumulated by the light-pass branch of pt_shade, and AOVs use fixed offsets.
    constexpr uint32_t lightBits = ((1u << (TB_PASS_AO + 1)) - (1u << TB_PASS_DIFF_DIR)) | (1u << TB_PASS_NORMAL);
    const bool light = set_.tier == 3 ? (s.passMask & lightBits) || aovs : (s.passMask & ~1u) || aovs || s.lightGroupCount;
    reconstruct_ = set_.tier == 3 && set_.denoiser == 7;
    filtered_ = false;
    if (!reconstruct_) {
        for (auto& b : history_) if (b) g_.destroy(b);
        validHistory_ = false;
    }
    const bool needData = (s.passMask & dataBits) || reconstruct_;
    uint32_t stride = light ? FS_AOV0 + aovs : 3; const uint32_t dataSlot = needData ? stride : ~0u; if (needData) stride += 4; const uint32_t normalSlot = s.passMask >> TB_PASS_NORMAL & 1 ? stride++ : ~0u, groups = std::min(s.lightGroupCount, 64u), groupSlot = stride; stride += groups; const uint32_t cryptoSlot = crypto ? stride : ~0u, levels = std::clamp(s.cryptoLevels ? s.cryptoLevels : 3u, 1u, 8u); stride += levels * ((crypto & 1) + (crypto >> 1 & 1) + (crypto >> 2 & 1));
    const uint32_t catcherSlot = sc_.hasCatcher ? stride : ~0u; if (sc_.hasCatcher) stride += CS_COUNT;
    static const char* shine0 = std::getenv("TAMBORA_GATHER_SHINE"); /* 1: reflections are shared like all light, for measurements */ const uint32_t shineSlot = gather_ && !(shine0 && *shine0 == '1') ? stride++ : ~0u;
    if (reconstruct_ && sc_.hasCatcher) {
        reconstruct_ = false; validHistory_ = false; set_.denoiser = 3;
        g_.note("Shadow catchers require compositing before denoising. Using fast OIDN.");
    }
    if (reconstruct_) ++stride; // filtered Combined, separate from all the sample sums
    // Keep the width fixed for the render. In particular, never replace buffers
    // after their device addresses have been copied into a Frame.
    const bool aoPass = s.passMask >> TB_PASS_AO & 1;
    uint32_t streams = 1;
    if (const char* env = std::getenv("TAMBORA_STREAMS"); env && set_.tier == 3 && s.samples > 1 &&
        !(s.flags & FR_MOTION) && !sc_.hasMotion && !sc_.camMover) {
        const VkDeviceSize pixels = VkDeviceSize(s.width) * s.height;
        const VkDeviceSize bytes = pixels * (180 + stride * 16 + (aoPass ? 80 : 0) + (sc_.hasMedia() ? 144 : 0)
            + (sc_.hasCatcher ? 88 : 0) + (sc_.hasSss && !s.subsurface ? 60 : 0));
        const uint64_t room = std::min<uint64_t>(g_.headroom() / 4, 2ull << 30);
        const uint32_t requested = uint32_t(std::clamp(std::strtol(env, nullptr, 10), 1L, 16L));
        streams = std::min({requested, s.samples, uint32_t(std::max<uint64_t>(room / bytes, 1))});
        if (s.noiseThreshold > 0 && s.samples >= 8 && !sc_.hasCatcher) streams = std::min(streams, 4u);
    }
    if (const bool other = w_ != s.width || h_ != s.height || stride_ != stride || streams_ != streams || (!lean_ && rasterOnly() == bool(paths_)) || sc_.hasMedia() != (lean_ ? leanMedia_ : !!stacks_); lean_ || other) { if (other) lean_ = false;
        auto alloc = [&] { w_ = s.width; h_ = s.height; stride_ = stride; streams_ = streams; allocate(); };
        // Shrink the batch before considering a lower texture resolution.
        while (streams > 1) {
            try { alloc(); break; }
            catch (const Error& e) { if (e.code != Err::OutOfMemory) throw; streams /= 2; }
        }
        if (streams == 1) sc_.withShrink(alloc);
    }
    const VkDeviceSize px = VkDeviceSize(w_) * h_ * streams_;
    const VkDeviceSize need = px * (sc_.hasMedia() ? 240 : 160); if (aoPass && shadow_.size < need) { g_.destroy(shadow_); shadow_ = sc_.withShrink([&] { return g_.buffer(need, "shadow requests"); }); } // one more ray per pixel
    if (sc_.hasCatcher && set_.tier > 0 && !catQ_) sc_.withShrink([&] { for (Buffer* b : {&catPaths_, &catHits_}) g_.destroy(*b); catPaths_ = g_.buffer(px * 64, "catcher paths"); catHits_ = g_.buffer(px * 20, "catcher hits"); catQ_ = g_.buffer(px * 4, "catcher queue"); });
    holdDenoiser(); lapB("begin: buffers"); g_.submit([&](VkCommandBuffer c) { Gpu::barrierAll(c); vkCmdFillBuffer(c, film_.buf, 0, VK_WHOLE_SIZE, 0); if (wfilm_) vkCmdFillBuffer(c, wfilm_.buf, 0, VK_WHOLE_SIZE, 0); Gpu::barrierAll(c); });
    done_ = 0; ring_ = 0; batch_ = 1; sBase_ = 0;
    f_ = Frame{}; sc_.fill(f_); f_.luts = luts_.addr; f_.film = film_.addr; f_.wfilm = wfilm_.addr; f_.filmStride = stride_; f_.filmPasses = (light ? 1 : 0) | (aoPass ? 2 : 0); f_.aovCount = aovs; f_.aovValueMask = s.aovValueMask; for (uint32_t k = 0; k < aovs; k++) f_.aovHash[k] = s.aovHashes ? s.aovHashes[k] : 0; f_.catcherSlot = catcherSlot; f_.shineSlot = shineSlot; f_.catcherPaths = catPaths_.addr; f_.catcherHits = catHits_.addr; f_.catcherQueue = catQ_.addr; f_.dataSlot = dataSlot; f_.normalSlot = normalSlot; f_.lightGroupSlot = groupSlot; f_.lightGroupCount = groups; f_.exposure = s.exposure > 0 ? s.exposure : 1; f_.cryptoSlot = cryptoSlot; f_.cryptoLevels = levels; f_.cryptoMask = crypto; f_.mistStart = s.mistStart; f_.mistInvDepth = s.mistDepth > 0 ? 1 / s.mistDepth : 0; f_.mistFalloff = s.mistFalloff; f_.envHidden = sc_.world.flags; f_.width = w_; f_.height = h_; f_.seed = set_.seed; f_.tier = set_.tier;
    f_.maxBounces = std::min(s.maxBounces, 62u); f_.diffuseBounces = s.diffuseBounces; f_.glossyBounces = s.glossyBounces; f_.transmissionBounces = s.transmissionBounces; f_.transparentBounces = s.transparentBounces; f_.volumeBounces = s.volumeBounces;
    if (s.flags & FR_MOTION) f_.flags |= FR_MOTION; else if (s.passMask >> TB_PASS_VECTOR & 1) f_.flags &= ~FR_MOTION; // camera-only motion ; for the Vector pass matrixNext is the next frame, not the end of the shutter
    if (s.tier != 0) f_.flags |= FR_FINE_RELIEF; else f_.flags &= ~FR_FINE_RELIEF;
    f_.flags |= (s.flags & (FR_TRANSPARENT_FILM | FR_CAUSTICS_REFLECT | FR_CAUSTICS_REFRACT | FR_FAST_GI | FR_AO_ADD | FR_FILM_GLASS | FR_LIGHT_CACHE)) | (s.glassShadows == 1 ? FR_GLASS_TINTED : s.glassShadows == 2 ? FR_GLASS_OPAQUE : 0); if (sc_.hasSss && !s.subsurface && set_.tier > 0) f_.flags |= FR_SSS; if (!(f_.flags & FR_TRANSPARENT_FILM)) f_.flags &= ~FR_FILM_GLASS; f_.filmGlassRoughness = std::max(s.filmGlassRoughness, 0.f); f_.clampDirect = s.clampDirect; f_.clampIndirect = s.clampIndirect; f_.filterGlossy = s.filterGlossy; f_.textureLodBias = s.textureLodBias;
    f_.lightCandidates = std::clamp(s.lightCandidates ? s.lightCandidates : 8u, 1u, 64u); f_.lightCandidatesLater = std::min(f_.lightCandidates, 2u); /* measured on four scenes: 5 to 7 % faster than 8, 2 % more error */ f_.rrStart = 3; f_.aoDistance = s.aoDistance; f_.aoFactor = s.aoFactor; f_.filterType = s.filterType; f_.filterWidth = s.filterWidth > 0 ? s.filterWidth : 1.5f; f_.volumeSteps = s.volumeSteps; f_.pixelSpread = (sc_.cam.frustum.y - sc_.cam.frustum.x) / w_;
    const int N = 4096; std::vector<double> cdf(N + 1); const double fw = s.filterType == 0 ? 1.0 : f_.filterWidth * (s.filterType == 1 ? 3 : 2); /* as in Cycles: the width setting is the visible size, the support is larger */ for (int i = 0; i < N; i++) cdf[i + 1] = cdf[i] + std::max(0.0, filterWeight(s.filterType, ((i + 0.5) / N - 0.5) * fw, fw));
    for (int k = 0, i = 0; k <= 32; k++) { const double e = k / 32., t = cdf[N] * e * e * (3 - 2 * e) /* dense at both tails: even steps spread the last 3 % of the samples over the whole tail */; while (i < N - 1 && cdf[i + 1] < t) i++; const double d = cdf[i + 1] - cdf[i]; f_.filterCdf[k] = float(((i + (d > 0 ? (t - cdf[i]) / d : 0)) / N - 0.5) * fw); }
    while (f_.sampleBits < 16 && (1u << f_.sampleBits) < s.samples) f_.sampleBits++; beginAdaptive();
    f_.worldToCam = camInverse(sc_.cam.toWorld); f_.worldToCamPrev = camInverse(sc_.cam.toWorldPrev); f_.worldToCamNext = camInverse(sc_.cam.toWorldNext); lapB("begin: frame constants"); rtBegin(); camClusters(); lapB("begin: real-time set-up");
    if (std::getenv("TAMBORA_SHADER_LOG")) { auto show = [](const char* n, const std::vector<uint32_t>& v) { std::string t; for (uint32_t x : v) t += (t.empty() ? "" : ",") + std::to_string(x); logf("spec %s [%s]", n, t.c_str()); }; show("surfaces", vmSpec()); show("alpha", alphaSpec()); show("glass", sc_.spec(Scene::Runs::Glass)); show("media", volSpec()); show("displacement", sc_.spec(Scene::Runs::Displace)); }
    { NoWait nw(*this); warm(); } startSR(); lapB("begin: pipelines warmed"); began_ = true;
}

static double radicalInverse(uint32_t b, uint32_t i) { double f = 1, r = 0; while (i) { f /= b; r += f * (i % b); i /= b; } return r; }

void Renderer::setFrame(uint32_t i) {
    f_.sampleIndex = i; f_.frameIndex = set_.frameIndex;
    auto inv = [&](double u) { const double x = (.5 - std::sin(std::asin(std::clamp(1 - 2 * u, -1., 1.)) / 3)) * 32; /* inverse of e * e * (3 - 2 * e) */ const int k = std::min((int)x, 31); return f_.filterCdf[k] + (f_.filterCdf[k + 1] - f_.filterCdf[k]) * (x - k); };
    const double s0 = (set_.seed * 0.6180339887498949), s1 = (set_.seed * 0.7548776662466927); auto fr = [](double x) { return x - std::floor(x); };
    f_.jitter = {(float)inv(fr(radicalInverse(2, i + 1) + s0)), (float)inv(fr(radicalInverse(3, i + 1) + s1))}; f_.shutterTime = (f_.flags & FR_MOTION) ? (float)fr(radicalInverse(5, i + 1) + s0) : 0;
    if (sr_.session && set_.tier == 0) {
        // A group shares one subpixel location, but lights and shadow sampling continue to vary.
        const uint32_t phase = 1 + i / srGroup();
        f_.jitter = {float(radicalInverse(2,phase) - .5), float(radicalInverse(3,phase) - .5)};
    }
    if (sc_.camMover) { f_.cam.toWorld = sc_.camMover->at(f_.shutterTime); f_.worldToCam = camInverse(f_.cam.toWorld); }
    if (set_.tier == 0) setupLights(i); g_.write(frame_, ring_ * kFrameStride, &f_, sizeof f_); if (sc_.hasCatcher && set_.tier > 0) { Frame c = f_; c.tlas = sc_.catcherTlasAddr; c.flags |= FR_CATCHER_PASS; g_.write(frame_, (kRing + ring_) * kFrameStride, &c, sizeof c); }
}

void Renderer::drawList(VkCommandBuffer c, const Scene::DrawList& l, VkPipeline opaque, VkPipeline alpha, uint32_t tile, VkDeviceAddress frame, uint64_t extra, const std::vector<Run>* runs) { // frame: taken when the pass is recorded; frameAddr() has moved on when the batch runs
    Push pu{}; pu.frame = frame; pu.p[1] = extra; pu.p[0] = sc_.bRemap.addr; pu.u[1] = tile; VkPipeline cur = VK_NULL_HANDLE;
    for (size_t k = 0, n = runs ? runs->size() : l.draws.size(); k < n; k++) { // runs: only the instances a view can see
        const size_t i = runs ? (*runs)[k].draw : k; const auto& dr = l.draws[i]; const uint32_t first = runs ? (*runs)[k].first : dr.first, count = runs ? (*runs)[k].count : dr.count;
        const MeshRes& m = sc_.meshes[dr.mesh]; if (!m.rec.triCount) continue; if (m.rec.flags & MESH_FIBRES) { if (&l != &sc_.lists[Scene::ListVolume]) drawFibres(c, l, i, tile, frame, first, count); cur = VK_NULL_HANDLE; continue; } const VkPipeline p = l.alpha[i] && alpha ? alpha : opaque; pu.u[0] = dr.mesh;
        if (p != cur) { bind(c, p, pu, VK_PIPELINE_BIND_POINT_GRAPHICS); cur = p; } else vkCmdPushConstants(c, g_.pipeLayout, VK_SHADER_STAGE_ALL, 0, sizeof pu, &pu);
        vkCmdBindIndexBuffer(c, m.geo.buf, m.idxOff, VK_INDEX_TYPE_UINT32); vkCmdDrawIndexed(c, m.rec.triCount * 3, count, 0, 0, first);
    }
}

void Renderer::rasterVis(int list) {
    if (list == Scene::ListCamera && !cam_.parts.empty()) return camVis();
    GfxDesc d = visDesc(0, {}); auto& po = pipes_["vis"]; if (!po) po = raster("vis", d); const VkPipeline opaque = po; VkPipeline pa = VK_NULL_HANDLE;
    if (sc_.hasAlpha || list == Scene::ListBack) { d = visDesc(list == Scene::ListBack ? 2 : 1, alphaSpec()); std::string key = d.frag; for (uint32_t s : d.spec) key += "/" + std::to_string(s); auto& p = pipes_[key]; if (!p) p = raster(key, d); pa = p; }
    const VkDeviceAddress frame = frameAddr(); gr_.pass(list == Scene::ListBack ? "raster behind glass" : "raster visibility", {Graph::r(vis_, Use::Color), Graph::r(depth_, Use::Depth)}, [=, this](VkCommandBuffer c) {
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}; a.imageView = vis_.view; a.imageLayout = VK_IMAGE_LAYOUT_GENERAL; a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE; VkRenderingAttachmentInfo z = a; z.imageView = depth_.view;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO}; ri.renderArea.extent = {w_, h_}; ri.layerCount = 1; ri.colorAttachmentCount = 1; ri.pColorAttachments = &a; ri.pDepthAttachment = &z; vkCmdBeginRendering(c, &ri);
        VkViewport v{0, 0, (float)w_, (float)h_, 0, 1}; VkRect2D s{{0, 0}, {w_, h_}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &s); drawList(c, sc_.lists[list], opaque, pa, 0, frame); vkCmdEndRendering(c);
    });
}

void Renderer::args(uint32_t mode) { Push q{}; q.frame = frameAddr(); q.p[3] = counters_.addr; q.u[0] = mode; const VkPipeline p = pipe("pt_args.comp"); gr_.pass("args", {Graph::r(counters_, Use::CompRW)}, [=, this](VkCommandBuffer c) { bind(c, p, q); vkCmdDispatch(c, 1, 1, 1); }); }

uint32_t Renderer::waveSize(uint32_t end) const {
    const uint32_t n = std::min(streams_, end - done_);
    if (n == 1 || !f_.adapt) return n;
    // adaptive() consumes the sum at every class transition and convergence check.
    auto cls = [](uint32_t k) { return __builtin_popcount(k & 0xaaaaaaaau) & 1; };
    uint32_t k = 1;
    while (k < n && done_ + k < nextCheck_ && cls(done_ + k) == cls(done_ + k - 1)) ++k;
    return k;
}

void Renderer::pathTraceSample(uint32_t count) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; matUsed_ = 0;
    const bool raster = !((f_.flags & FR_MOTION) && sc_.hasFibres) && !(set_.hasDof && f_.cam.lensRadius > 0) && f_.cam.type <= CAM_ORTHO; // strands interpolate their own motion (lib/fibre.glsl), the raster does not
    gr_.pass("reset queues", {R(counters_, Use::XferW)}, [=, this](VkCommandBuffer c) { vkCmdFillBuffer(c, counters_.buf, 0, 136, 0); });
    const uint32_t firstRing = ring_;
    for (uint32_t k = 0; k < count; ++k) {
        if (k) { ring_ = firstRing + k; setFrame(done_ + k); }
        sBase_ = VkDeviceSize(k) * w_ * h_;
        Push pu{}; pu.p[0] = hits_.addr + sBase_ * 20; pu.p[1] = paths_.addr + sBase_ * 64; pu.u[7] = uint32_t(sBase_); pu.p[2] = qA_.addr; pu.p[3] = counters_.addr;
        if (raster) {
            rasterVis(Scene::ListCamera); Push pr = pu; pr.u[0] = visSlot_; full("visibility resolve", "vis_resolve.comp", pr, {Graph::r(vis_, Use::CompR), R(hits_, Use::CompW)});
            full("path init", "pt_init.comp:RASTER", pu, {R(paths_, Use::CompW), R(qA_, Use::CompW), R(counters_, Use::CompRW)}); lightShapes();
        } else full("primary rays", "pt_init.comp", pu, {R(paths_, Use::CompW), R(qA_, Use::CompW), R(hits_, Use::CompW), R(counters_, Use::CompRW)}, traceSpec_);
        dataPasses(); if (sc_.hasMedia()) mediumInit(pu);
    }
    sBase_ = 0; ring_ = firstRing;
    args(1); bounceLoop(hits_, paths_, qA_); if (sc_.hasCatcher) { twin_ = true; args(3); bounceLoop(catHits_, catPaths_, catQ_); twin_ = false; }
    if (wfilm_) {
        Push p{}; p.u[0] = count;
        full("add to film", "film_wave.comp", p, {R(wfilm_, Use::CompRW), R(film_, Use::CompRW)});
    }
}
void Renderer::sssAllocate() { const VkDeviceSize n = VkDeviceSize(w_) * h_ * streams_; if ((f_.flags & FR_SSS) && !sssQ1_) { g_.destroy(sss_); g_.destroy(sssQ0_); sss_ = g_.buffer(n * 52, "subsurface state"); sssQ0_ = g_.buffer(n * 4, "subsurface queue A"); sssQ1_ = g_.buffer(n * 4, "subsurface queue B"); } }
void Renderer::sssWalk(const Push& pu, const Buffer& out, const Buffer& paths, const Buffer& hits, uint32_t exits) { // walks of growing length; the queue is compacted in between
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; static const uint32_t steps[3] = {24, 72, 160};
    for (uint32_t k = 0; k < 3; k++) {
        const Buffer &qi = k & 1 ? sssQ1_ : sssQ0_, &qo = k & 1 ? sssQ0_ : sssQ1_; args(4); Push pw = pu; pw.p[0] = hits.addr; pw.p[2] = qi.addr; pw.p[4] = out.addr; pw.p[5] = qo.addr; pw.p[7] = sss_.addr; pw.u[0] = steps[k]; pw.u[1] = exits;
        indirect("subsurface", "pt_sss.comp", pw, 2, {R(qi, Use::CompR), R(qo, Use::CompW), R(out, Use::CompRW), R(paths, Use::CompRW), R(sss_, Use::CompRW), R(hits, Use::CompW)});
    }
}
// Follows the queued paths to their end. twin_: the twins of paths that met a shadow catcher, in a world without the other objects
void Renderer::bounceLoop(const Buffer& hits, const Buffer& paths, const Buffer& queue) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const auto sp = vmSpec(); Push pu{}; pu.p[0] = hits.addr; pu.p[1] = paths.addr; pu.p[3] = counters_.addr;
    const bool media = sc_.hasMedia() && !twin_; // twins see no media: smoke casts its shadow on the catcher
    const bool sss = f_.flags & FR_SSS; sssAllocate();
    const bool glass = sc_.hasRefract && (f_.flags & FR_GLASS_TINTED); const Buffer *in = &queue, *out = &qB_; const uint32_t segments = std::min(f_.maxBounces, 62u) + 2 + (sc_.hasAlpha || !sc_.lights.empty() || glass ? std::min(f_.transparentBounces, 8u) : 0) + (sss ? std::min(f_.maxBounces, 4u) : 0) + (twin_ ? 1 : 0); // a twin first looks up the world behind the catcher
    for (uint32_t b = 0; b < segments; b++) {
        if (sss) { pu.p[7] = sss_.addr; pu.p[8] = sssQ0_.addr; } if (media) mediumStep(pu, *in, *out, hits, paths, pathFilm());
        // Deep bounces usually have too few paths to amortize three sort dispatches.
        // The random sequence and film slots are indexed by pixel, independent of queue order.
        shade(*in, *out, pu, hits, paths, b < 10);
        args(0); Push sh = pu; sh.p[0] = shadow_.addr; if (sc_.emitPrograms) indirect("emission at light samples", "pt_emit.comp", sh, 1, {R(shadow_, Use::CompRW)}, sp); if (media && (sc_.mediaExtinct || std::getenv("TAMBORA_VSHADOW_ALWAYS"))) mediumShadow(sh); // media that only emit leave every shadow ray as it is (test_vol_emit)
        for (uint32_t k = media ? 1 : 0; k <= (media ? 2u : 0u); k++) { sh.u[1] = k; indirect("shadow rays", glass ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", sh, 1, {R(shadow_, Use::CompR), R(pathFilm(), Use::CompRW)}, shadowSpec_); }
        if (sss && b + 1 < segments) sssWalk(pu, *out, paths, hits);
        if (b + 1 == segments) break;
        args(1);
        Push pt = pu; pt.p[2] = out->addr; pt.u[0] = 3; indirect("trace", "pt_trace.comp", pt, 3, {R(*out, Use::CompR), R(paths, Use::CompR), R(hits, Use::CompW)}, traceSpec_); std::swap(in, out);
    }
}

// Lamps the camera can see, drawn over the raster visibility
void Renderer::lightShapes() {
    std::vector<uint32_t> ids; for (uint32_t i = 0; i < sc_.lights.size(); i++) { const auto& l = sc_.lights[i]; if (l.type != LIGHT_SUN && !(l.flags & LIGHT_DELTA) && (l.instance & RAY_CAMERA)) ids.push_back(i); }
    if (ids.empty()) return; if (camLights_.size < ids.size() * 4) { g_.destroy(camLights_); camLights_ = g_.buffer(std::max<size_t>(ids.size() * 4, 256), "visible lamps", Mem::Upload); } if (done_ == 0) g_.write(camLights_, 0, ids.data(), ids.size() * 4);
    Push pu{}; pu.p[0] = hits_.addr + sBase_ * 20; pu.p[4] = camLights_.addr; pu.u[0] = (uint32_t)ids.size(); full("light shapes", "pt_lightvis.comp", pu, {Graph::r(hits_, Use::CompRW)});
}


Renderer::NoWait::NoWait(Renderer& x) : r(x) { r.g_.shaders->patient = !(r.set_.flags & RTS_NO_WAIT); }
Renderer::NoWait::~NoWait() { r.g_.shaders->patient = true; }
uint32_t Renderer::samples(uint32_t count) {
    NoWait nw(*this); try { return samples_(count); } catch (const Error& e) { if (e.code == Err::NotReady) { gr_.drop(); began_ = false; } throw; } // half a frame is recorded: only begin() helps
}
uint32_t Renderer::samples_(uint32_t count) { usedKnown_ = false;
    if (!began_ || (lean_ && done_ < set_.samples && active_)) throw Error(Err::BadArgument, "tbRenderSamples without tbRenderBegin");
    // Path traced samples are recorded several at a time, about 40 ms of work per submission: each submission costs the CPU 1 to 3 ms, and shares the GPU with the screen.
    clean_.clear(); const bool many = set_.tier > 0 && !(f_.flags & FR_MOTION) && !(rt_ && rt_->live && set_.tier < 3); const uint32_t end = std::min(std::max(set_.samples, 1u), done_ + std::min(count, 1u << 30)); uint32_t pending = 0; std::optional<GpuTurn> turn; // from the second submission on: the first one may compile pipelines
    auto run = [&] { if (!pending) return; const auto t = std::chrono::steady_clock::now(); gr_.execute(); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / pending; batch_ = many ? std::clamp((uint32_t)(40 / std::max(ms, 0.01)), 1u, std::min(2 * batch_, kRing)) : 1; pending = ring_ = 0; if (!turn) turn.emplace(); else turn->slice(); };
    if (done_ < end && active_) filtered_ = false;
    using clk = std::chrono::steady_clock; const auto tl0 = clk::now(); const double rec0 = gr_.recordMs, run0 = gr_.runMs;
    while (done_ < std::min(end, std::max(set_.samples, 1u)) && active_) { // (spread() may take back the samples beyond the mean)
        if (swapPipelines()) gr_.forgetKept();
        const uint32_t n = waveSize(end);
        if (set_.tier > 0 && !wholePaths() && gr_.queued()) gr_.execute(); // recorded, not yet run, and there is one set of constants: setFrame would give that frame those of the next
        setFrame(done_); if (f_.flags & FR_MOTION) sc_.buildTlas(f_.shutterTime); if (set_.tier == 0) tier0Sample(); else if (wholePaths()) pathTraceSample(n); else { rtSample(); if (f_.adapt && !base_ && gr_.queued()) gr_.execute(); /* the frame is kept and run again: the passes of adaptive() must not become part of it */ } done_ += n; pending += n; pixelSamples_ += n * activeParts_ / 2; const bool look = adaptive();
        if (streams_ > 1 || look || pending >= batch_) run(); else if (wholePaths()) ring_++; // the ray traced tiers have one set of constants, see Graph::chain
        if (sr_.session && (rtLive() || !(done_ % srGroup()) || done_ >= set_.samples || (!sr_.valid && done_ == end))) {
            run(); evalSR();
        }
        if (look) adaptiveResult(); if (base_ && done_ == base_) { run(); more(); } else if (base_ && f_.adapt && done_ == 2 * base_ && done_ < set_.samples) { run(); enough(); }
    }
    run();
    { const double all = std::chrono::duration<double, std::milli>(clk::now() - tl0).count(), rec = gr_.recordMs - rec0, gpu = gr_.runMs - run0;
      sc_.host("loop: passes set up", all - rec - gpu); sc_.host("loop: commands recorded", rec); sc_.host("loop: submitted, GPU waited", gpu); }
    return done_;
}
void Renderer::end() { usedKnown_ = false; auto t = std::chrono::steady_clock::now(); auto lap = [&](const char* n) { const auto u = std::chrono::steady_clock::now(); sc_.host(n, std::chrono::duration<double, std::milli>(u - t).count()); t = u; };
    g_.savePipelineCache(); lap("end: pipeline cache saved"); if (began_ && done_) { NoWait nw(*this); mergeParts(); denoise(); } lap("end: denoised"); }

void Renderer::dataPasses() {
    if (f_.dataSlot == ~0u && f_.cryptoSlot == ~0u) return;
    // Depth, position and indices use only sample zero. UV, mist, motion vectors and Cryptomatte accumulate.
    constexpr uint32_t accumulate = (1u << TB_PASS_UV) | (1u << TB_PASS_MIST) | (1u << TB_PASS_VECTOR);
    if (!reconstruct_ && set_.tier != 0 && !rtLive() && (done_ || sBase_) && f_.cryptoSlot == ~0u && !(set_.passMask & accumulate)) return;
    Push pu{}; pu.p[0] = hits_.addr + sBase_ * 20; pu.u[0] = rtLive(); std::vector<Graph::Ref> u = {Graph::r(hits_, Use::CompR), Graph::r(film_, Use::CompRW)};
    if (sc_.hasAlpha && f_.flags & FR_ALPHA_KEPT && !rtLive()) { pu.p[1] = paths_.addr; pu.u[1] = f_.flags & FR_MOTION || (set_.hasDof && f_.cam.lensRadius > 0) || f_.cam.type > CAM_ORTHO; u.push_back(Graph::r(paths_, Use::CompR)); full("data passes", "data_passes.comp:TOSS", pu, std::move(u), traceSpec_); return; }
    full("data passes", "data_passes.comp", pu, std::move(u));
}

// The view stays valid until the next resolve. Keep adaptive scratch in device memory.
const float* Renderer::resolveView(uint32_t a, uint32_t b, uint32_t mode, std::vector<float>& fallback, uint64_t images) {
    const size_t n = (size_t)w_ * h_; Push pu{}; pu.p[0] = resolve_.addr; pu.p[1] = images; pu.u[1] = a; pu.u[2] = b; pu.u[3] = mode; pu.u[4] = rtLive() ? 1 : done_; std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(resolve_, Use::CompW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR));
    const size_t bytes = n * 16;
    if (!stage_ && bytes <= (256u << 20)) stage_ = g_.buffer(bytes, "film readback", Mem::Readback);
    full("resolve", "film_resolve.comp", pu, std::move(u));
    if (!stage_) { // Gpu::read chunks transfers above 256 MiB
        gr_.execute(); fallback.resize(n * 4); g_.read(resolve_, 0, fallback.data(), bytes); return fallback.data();
    }
    // Record the transfer with the resolve so the CPU waits for a single fence.
    gr_.pass("film readback", {Graph::r(resolve_, Use::XferR), Graph::r(stage_, Use::XferW)}, [this, bytes](VkCommandBuffer c) {
        VkBufferCopy region{0, 0, bytes}; vkCmdCopyBuffer(c, resolve_.buf, stage_.buf, 1, &region);
    });
    gr_.pass("film host access", {Graph::r(stage_, Use::Host)}, [](VkCommandBuffer) {});
    gr_.execute();
    return static_cast<const float*>(g_.mappedRead(stage_, 0, bytes));
}

void Renderer::resolve(uint32_t a, uint32_t b, uint32_t mode, std::vector<float>& t) {
    const float* view = resolveView(a, b, mode, t);
    if (stage_) t.assign(view, view + (size_t)w_ * h_ * 4);
}

Renderer::PassSource Renderer::passSource(uint32_t pass, uint32_t ch) const {
    PassSource s; auto bad = [&](const char* why) -> PassSource { throw Error(Err::BadArgument, "pass " + std::to_string(pass) + " " + why); }; auto slot = [&](uint32_t a, uint32_t b, uint32_t mode, bool light = false, uint32_t from = 0, uint32_t post = 0) { s.a = a; s.b = b; s.mode = mode; s.light = light; s.from = from; s.post = post; };
    auto data = [&](uint32_t k) { if (f_.dataSlot == ~0u) bad("was not enabled in passMask"); return f_.dataSlot + k; };
    if (pass >= TB_PASS_LIGHTGROUP0) { const uint32_t i = pass - TB_PASS_LIGHTGROUP0; if (i >= f_.lightGroupCount) bad("is no light group"); slot(f_.lightGroupSlot + i, 0, 0, true); }
    else if (pass >= TB_PASS_AOV0) { const uint32_t i = pass - TB_PASS_AOV0; if (i >= f_.aovCount) bad("is no AOV"); slot(FS_AOV0 + i, 0, 6); }
    else if (pass >= TB_PASS_CRYPTO_OBJECT && pass <= TB_PASS_CRYPTO_ASSET) { if (f_.cryptoSlot == ~0u || !(f_.cryptoMask >> (pass - TB_PASS_CRYPTO_OBJECT) & 1) || ch % 4) bad("(Cryptomatte) was not enabled"); s.host = true; return s; }
    else switch (pass) { // the exposure scales light, not colours or data
    case TB_PASS_COMBINED: if (filtered_) { slot(stride_ - 1, 0, 5, true); break; } if (!clean_.empty()) { s.host = true; return s; } [[fallthrough]]; case TB_PASS_NOISY: slot(FS_COMBINED, 0, f_.catcherSlot != ~0u ? 9 : 1, true); break;
    case TB_PASS_DENOISE_ALBEDO: slot(FS_ALBEDO, 0, 0); break; case TB_PASS_DENOISE_NORMAL: slot(FS_NORMAL, 0, 6); break; case TB_PASS_NORMAL: if (f_.normalSlot == ~0u) bad("was not enabled in passMask"); slot(f_.normalSlot, 0, 6); break;
    case TB_PASS_DEPTH: slot(data(0), 0, 5, false, 0, 1); break; case TB_PASS_OBJECT_INDEX: slot(data(0), 0, 5, false, 1); break; case TB_PASS_MATERIAL_INDEX: slot(data(0), 0, 5, false, 2); break;
    case TB_PASS_POSITION: slot(data(1), 0, 5); break; case TB_PASS_UV: slot(data(2), 0, 6, false, 0, 3); break; case TB_PASS_MIST: slot(data(2), 0, 6, false, 2, 2); break; case TB_PASS_VECTOR: slot(data(3), 0, 6); break;
    case TB_PASS_SHADOW_CATCHER: if (f_.catcherSlot == ~0u) slot(0, 0, 12); else slot(FS_COMBINED, 0, 10); break; case TB_PASS_SAMPLE_COUNT: slot(0, 0, 8); break;
    case TB_PASS_EMIT: slot(FS_EMIT, 0, 0, true); break; case TB_PASS_ENV: slot(FS_ENV, 0, 0, true); break; case TB_PASS_AO: slot(FS_AO, 0, 0); break; case TB_PASS_VOLUME_DIR: slot(FS_VOL_DIR, 0, 0, true); break; case TB_PASS_VOLUME_IND: slot(FS_VOL_IND, 0, 0, true); break;
    case TB_PASS_DIFF_DIR: slot(FS_DIFF_DIR, FS_DIFF_COL, 2, true); break; case TB_PASS_DIFF_IND: slot(FS_DIFF_IND, FS_DIFF_COL, 2, true); break; case TB_PASS_DIFF_COL: slot(FS_DIFF_COL, 0, 0); break;
    case TB_PASS_GLOSS_DIR: slot(FS_GLOSS_DIR, FS_GLOSS_COL, 2, true); break; case TB_PASS_GLOSS_IND: slot(FS_GLOSS_IND, FS_GLOSS_COL, 2, true); break; case TB_PASS_GLOSS_COL: slot(FS_GLOSS_COL, 0, 0); break;
    case TB_PASS_TRANS_DIR: slot(FS_TRANS_DIR, FS_TRANS_COL, 2, true); break; case TB_PASS_TRANS_IND: slot(FS_TRANS_IND, FS_TRANS_COL, 2, true); break; case TB_PASS_TRANS_COL: slot(FS_TRANS_COL, 0, 0); break;
    default: bad("is not available");
    }
    if (s.mode != 12 && (s.a >= stride_ || s.b >= stride_ || (!f_.filmPasses && pass >= TB_PASS_DIFF_DIR && pass <= TB_PASS_AO))) bad("was not enabled in passMask"); return s;
}

// What cannot be packed on the GPU: Cryptomatte (sorted per pixel) and a picture whose denoiser ran on the processor.
void Renderer::readHost(uint32_t pass, uint32_t ch, float* out) {
    const size_t n = (size_t)w_ * h_; const float* t = nullptr; auto get = [&](uint32_t a, uint32_t b, uint32_t mode) { t = resolveView(a, b, mode, readback_); };
    if (pass >= TB_PASS_CRYPTO_OBJECT && pass <= TB_PASS_CRYPTO_ASSET) { // ch = 4 per level: id, coverage, id, coverage ; sorted by coverage
        const uint32_t ty = pass - TB_PASS_CRYPTO_OBJECT, L = f_.cryptoLevels; uint32_t s0 = f_.cryptoSlot; for (uint32_t k = 0; k < ty; k++) s0 += (f_.cryptoMask >> k & 1) * L;
        RawVec<float> all; all.resize(n * L * 4); for (uint32_t l = 0; l < L; l++) { get(s0 + l, 0, 7); parallel(n, [&](size_t i, size_t e) { for (; i < e; i++) std::memcpy(&all[(i * L + l) * 4], &t[i * 4], 16); }); }
        parallel(n, [&](size_t i, size_t e) { for (; i < e; i++) { // insertion sort: a handful of pairs, equal coverages keep their order
            float* p = &all[i * L * 4]; for (uint32_t a = 1; a < L * 2; a++) { const float id = p[a * 2], cover = p[a * 2 + 1]; uint32_t b = a; for (; b > 0 && p[b * 2 - 1] < cover; b--) { p[b * 2] = p[b * 2 - 2]; p[b * 2 + 1] = p[b * 2 - 1]; } p[b * 2] = id; p[b * 2 + 1] = cover; }
            for (uint32_t k = 0; k < ch; k++) out[i * ch + k] = k < L * 4 ? p[k] : 0;
        } });
        return;
    }
    parallel(n, [&](size_t i, size_t e) { for (; i < e; i++) for (uint32_t k = 0; k < ch; k++) out[i * ch + k] = k < 4 ? clean_[i * 4 + k] * (k < 3 ? f_.exposure : 1.f) : 0; });
}

// All passes in one submission, packed by the GPU to the channels the caller wants; passes that are zero everywhere are not moved at all.
void Renderer::readPasses(uint32_t count, const uint32_t* passes, const uint32_t* channels, const float** data, int* status) {
    if (!began_) throw Error(Err::BadArgument, "bad pass request"); const auto t0 = std::chrono::steady_clock::now(); const size_t n = (size_t)w_ * h_; std::vector<PassSource> src(count); bool look = false; auto canBeZero = [&](uint32_t i) { const PassSource& s = src[i]; return !s.host && (s.mode == 0 || s.mode == 2 || s.mode == 6) && !s.post && s.from + channels[i] <= 3; };
    for (uint32_t i = 0; i < count; i++) { data[i] = nullptr; status[i] = 0; if (!channels[i]) throw Error(Err::BadArgument, "bad pass request"); try { src[i] = passSource(passes[i], channels[i]); if (channels[i] > 4 && !src[i].host) throw Error(Err::BadArgument, "a pass has at most 4 channels"); look |= canBeZero(i); } catch (const Error& e) { status[i] = (int)e.code; } }
    look &= count > 1 && stride_ <= 128; // a single pass is read faster than it is looked at
    if (look && !usedKnown_) {
        if (!used_) used_ = g_.buffer(16, "film slots in use", Mem::Readback); Push p{}; p.p[0] = used_.addr;
        gr_.pass("reset slots in use", {Graph::r(used_, Use::XferW)}, [=, this](VkCommandBuffer c) { vkCmdFillBuffer(c, used_.buf, 0, 16, 0); }); full("film slots in use", "film_used.comp", p, {Graph::r(film_, Use::CompR), Graph::r(used_, Use::CompRW)}); gr_.pass("film host access", {Graph::r(used_, Use::Host)}, [](VkCommandBuffer) {}); gr_.execute(); g_.read(used_, 0, usedBits_, 16); usedKnown_ = true;
    }
    const auto t1 = std::chrono::steady_clock::now(); std::vector<size_t> at(count, ~size_t(0)); size_t bytes = 0; for (uint32_t i = 0; i < count; i++) if (!status[i] && !(look && canBeZero(i) && !(usedBits_[src[i].a >> 5] >> (src[i].a & 31) & 1))) { at[i] = bytes; bytes += (n * channels[i] * 4 + 255) & ~size_t(255); }
    if (!bytes) return; Buffer& pack = g_.passStage[g_.passTurn]; g_.passTurn ^= 1; if (pack.size < bytes) { g_.destroy(pack); pack = g_.buffer(std::max<size_t>(bytes, 64u << 20), "film readback", Mem::Readback); }
    for (uint32_t i = 0; i < count; i++) if (at[i] != ~size_t(0) && !src[i].host) {
        const PassSource& s = src[i]; const uint32_t ch = channels[i]; const size_t size = n * ch * 4, o = at[i];
        Push p{}; p.p[0] = resolve_.addr; p.u[1] = s.a; p.u[2] = s.b; p.u[3] = s.mode; p.u[4] = rtLive() ? 1 : done_; p.u[5] = ch | s.from << 4 | s.post << 8 | (s.light ? 1u << 12 : 0); std::vector<Graph::Ref> u = {Graph::r(film_, Use::CompR), Graph::r(resolve_, Use::CompW)}; if (adapt_) u.push_back(Graph::r(adapt_, Use::CompR)); full("resolve", "film_resolve.comp:PACK", p, std::move(u));
        gr_.pass("film readback", {Graph::r(resolve_, Use::XferR), Graph::r(pack, Use::XferW)}, [=, this, dst = pack.buf](VkCommandBuffer c) { VkBufferCopy r{0, o, size}; vkCmdCopyBuffer(c, resolve_.buf, dst, 1, &r); });
    }
    gr_.pass("film host access", {Graph::r(pack, Use::Host)}, [](VkCommandBuffer) {}); gr_.execute(); const char* m = (const char*)g_.mappedRead(pack, 0, bytes);
    for (uint32_t i = 0; i < count; i++) if (at[i] != ~size_t(0)) { data[i] = (const float*)(m + at[i]); if (src[i].host) readHost(passes[i], channels[i], (float*)data[i]); }
    if (std::getenv("TAMBORA_TIMINGS")) { uint32_t zero = 0, moved = 0; for (uint32_t i = 0; i < count; i++) if (!status[i]) (data[i] ? moved : zero)++; auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); }; std::fprintf(stderr, "[tambora][read] %u passes, %u all zero, %.1f MB: look %.1f ms, pack and move %.1f ms\n", moved + zero, zero, bytes / 1048576., ms(t0, t1), ms(t1, std::chrono::steady_clock::now())); }
}

void Renderer::readPass(uint32_t pass, uint32_t ch, float* out) {
    if (!began_ || !ch || !out) throw Error(Err::BadArgument, "bad pass request"); const size_t n = (size_t)w_ * h_; if (passSource(pass, ch).host) { readHost(pass, ch, out); return; }
    if (ch > 4) { std::vector<float> t(n * 4); readPass(pass, 4, t.data()); for (size_t i = 0; i < n; i++) for (uint32_t k = 0; k < ch; k++) out[i * ch + k] = k < 4 ? t[i * 4 + k] : 0; return; }
    const float* d; int st; readPasses(1, &pass, &ch, &d, &st); if (st) throw Error((Err)st, "pass " + std::to_string(pass) + " could not be read"); if (d) copyBig(out, d, n * ch * 4); else std::memset(out, 0, n * ch * 4);
}
} // namespace tb
