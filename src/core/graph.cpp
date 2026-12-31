#include "core/shaders.h"
#include "graph.h"
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <cstring>

namespace tb {

namespace {
struct UseInfo { VkPipelineStageFlags2 stage; VkAccessFlags2 read, write; };
UseInfo info(Use u) {
    const auto C = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const auto G = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    const auto SR = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR; const auto SW = VK_ACCESS_2_SHADER_WRITE_BIT;
    const auto ds = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    switch (u) {
    case Use::CompR: return {C, SR, 0};
    case Use::CompW: return {C, 0, SW};
    case Use::CompRW: return {C, SR, SW};
    case Use::GfxR: return {G | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, SR | VK_ACCESS_2_INDEX_READ_BIT, 0};
    case Use::GfxRW: return {G, SR, SW};
    case Use::Color: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
    case Use::Depth: return {ds, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case Use::DepthR: return {ds, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0};
    case Use::Indirect: return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, 0};
    case Use::XferR: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, 0};
    case Use::XferW: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT};
    // AS builds read geometry as SHADER_READ and scratch/AS with the AS access bits
    case Use::AsBuildR: return {VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR, 0};
    case Use::AsBuildW: return {VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
    case Use::Host: return {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT, 0};
    }
    return {};
}
} // namespace

Graph::Graph(Gpu& g) : g_(g) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = kMaxQueries;
    VKC(vkCreateQueryPool(g.dev, &qi, nullptr, &qp_));
}
Graph::~Graph() { if (qp_) vkDestroyQueryPool(g_.dev, qp_, nullptr); }

void Graph::pass(std::string name, std::vector<Ref> uses, std::function<void(VkCommandBuffer)> rec) { passes_.push_back({std::move(name), std::move(uses), std::move(rec)}); }

void Graph::record(VkCommandBuffer c, const std::vector<Pass>& passes, bool ts, size_t first, size_t end) {
    const bool noAs = !g_.caps.rayQuery; // AS bits are invalid without the extension
    if (ts) vkCmdResetQueryPool(c, qp_, (uint32_t)first * 2, (uint32_t)(end - first) * 2);
    for (size_t from = first, to; from < end; from = to) { // passes from..to-1 run side by side
        for (to = from + 1; to < end && passes[to].join; to++) {}
        VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        for (size_t k = from; k < to; k++) for (auto& u : passes[k].uses) {
            UseInfo i = info(u.use); if (noAs) i.read &= ~VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            State& s = state_[u.key];
            if (s.wStage) { // RAW and WAW
                m.srcStageMask |= s.wStage; m.srcAccessMask |= s.wAccess; m.dstStageMask |= i.stage; m.dstAccessMask |= i.read | i.write;
            }
            if (i.write && s.rStage) { m.srcStageMask |= s.rStage; m.dstStageMask |= i.stage; m.dstAccessMask |= i.write; } // WAR: execution dependency
        }
        // Update after scanning all uses. A write stays pending for later readers in *other* stages, hence it is kept until overwritten.
        for (const bool write : {true, false}) for (size_t k = from; k < to; k++) for (auto& u : passes[k].uses) {
            UseInfo i = info(u.use); State& s = state_[u.key]; if (!!i.write != write) continue;
            if (i.write) { s.wStage = i.stage; s.wAccess = i.write; s.rStage = 0; } else s.rStage |= i.stage;
        }
        if (m.srcStageMask) { VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.memoryBarrierCount = 1; d.pMemoryBarriers = &m; vkCmdPipelineBarrier2(c, &d); }
        // Time stamps stand around all of them: one in between would end their overlap
        if (ts) for (size_t k = from; k < to; k++) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp_, (uint32_t)k * 2);
        for (size_t k = from; k < to; k++) { if (g_.marks) g_.mark(c, passes[k].name); passes[k].rec(c); }
        if (ts) for (size_t k = from; k < to; k++) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp_, (uint32_t)k * 2 + 1);
    }
}

void Graph::run(const VkCommandBuffer* c, uint32_t count, const std::vector<Pass>& passes, bool ts, uint32_t times, size_t first, size_t end) {
    auto what = [&] { // for TAMBORA_LONGEST: the passes that took most of it
        std::string s = times > 1 ? std::to_string(times) + " frames, in the last one" : end - first < passes.size() ? "passes " + std::to_string(first + 1) + " to " + std::to_string(end) + " of " + std::to_string(passes.size()) : std::to_string(passes.size()) + " passes";
        std::vector<uint64_t> t((end - first) * 2); if (!ts || vkGetQueryPoolResults(g_.dev, qp_, (uint32_t)first * 2, (uint32_t)t.size(), t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return s;
        std::vector<std::pair<double, size_t>> l; for (size_t i = first; i < end; i++) l.push_back({double(t[(i - first) * 2 + 1] - t[(i - first) * 2]) * g_.caps.timestampPeriod * 1e-6, i});
        std::sort(l.rbegin(), l.rend()); for (size_t i = 0; i < std::min<size_t>(l.size(), 4); i++) { char b[64]; std::snprintf(b, sizeof b, " %.0f", l[i].first); s += (i ? ", " : ": ") + passes[l[i].second].name + b; } return s;
    };
    try { g_.run(c, count, what); } catch (const Error& e) {
        if (ts && e.code == Err::DeviceLost) { // which pass never ended?
            std::vector<uint64_t> r((end - first) * 4, 0); vkGetQueryPoolResults(g_.dev, qp_, (uint32_t)first * 2, (uint32_t)(end - first) * 2, r.size() * 8, r.data(), 16, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            for (size_t i = first; i < end; i++) if (!r[(i - first) * 4 + 3]) { size_t k = 0; for (size_t j = 0; j < i; j++) k += passes[j].name == passes[i].name; logf("GPU work stopped in pass '%s' (pass %llu of %llu, number %llu of that name; started: %s)", passes[i].name.c_str(), (unsigned long long)i, (unsigned long long)passes.size(), (unsigned long long)k, r[(i - first) * 4 + 1] ? "yes" : "no"); break; }
        }
        throw;
    }
}

void Graph::addTimes(const std::vector<Pass>& passes, uint32_t times) {
    std::vector<uint64_t> t(passes.size() * 2); if (vkGetQueryPoolResults(g_.dev, qp_, 0, (uint32_t)t.size(), t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
    for (size_t i = 0, to; i < passes.size(); i = to) { // passes side by side count as one, under their names together
        std::string name = passes[i].name; for (to = i + 1; to < passes.size() && passes[to].join; to++) name += " + " + passes[to].name;
        addTiming(name, double(t[i * 2 + 1] - t[i * 2]) * g_.caps.timestampPeriod * 1e-6 * times, times);
    }
}

static double longest() { const char* e = std::getenv("TAMBORA_PIECE"); return e ? std::max(std::atof(e), 0.01) : 120.; } // of a piece of work, in ms. Far below the 2 s of Windows: the next picture may be ten times as much work as the one measured
void Graph::execute() {
    flush();
    auto passes = std::move(passes_); passes_.clear(); const bool keep = keepNext_; keepNext_ = false;
    if (passes.empty()) return;
    const double most = longest(); const size_t n = passes.size(); const bool ts = timing && n * 2 <= kMaxQueries; const auto [entry, fresh] = took_.try_emplace(n, guess_ * n); double& last = entry->second;
    const bool step = std::getenv("TAMBORA_STEP"); const size_t parts = step ? n : std::max<size_t>(last > most ? std::min(n, size_t(2 * last / most)) : 1, fresh && n >= 8 ? 8 : 1); const bool cut = parts > 1 || step; // never seen: the guess can be wrong by ten times (a meadow in Raster: 532 ms in one piece, on an RTX 5090)
    using clk = std::chrono::steady_clock; auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }; double took = 0;
    if (!keep || cut) {
        if (keep) kept_.clear(); const VkCommandBuffer c = g_.oneShot(); // a long frame is recorded every time: that costs little beside it, and what stays is one piece
        for (size_t first = 0, end, p = 1; first < n; first = end) {
            while (p < parts && n * p / parts <= first) p++;
            end = p < parts ? n * p / parts : n; while (end < n && passes[end].join) end++;
            if (step) for (size_t i = first; i < end; i++) logf("step %zu of %zu: %s", i + 1, n, passes[i].name.c_str());
            const auto t0 = clk::now(); g_.record(c, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, [&](VkCommandBuffer) { record(c, passes, ts, first, end); }); const auto t1 = clk::now(); run(&c, 1, passes, ts, 1, first, end); recordMs += ms(t0, t1); took += ms(t1, clk::now());
        }
    } else {
        kept_.clear(); if (!keptCb_) keptCb_ = g_.commandBuffer();
        // It may follow anything: a full barrier in front, then the states of the first run hold for every run
        g_.record(keptCb_, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, [&](VkCommandBuffer c) { Gpu::barrierAll(c); record(c, passes, ts, 0, n); });
        const auto t1 = clk::now(); keptState_ = state_; keptTs_ = ts; run(&keptCb_, 1, passes, ts, 1, 0, n); took = ms(t1, clk::now());
    }
    runMs += took; last = took; if (ts) addTimes(passes, 1);
    if (keep && !cut) { kept_ = std::move(passes); for (auto& p : kept_) p.rec = nullptr; }
}

bool Graph::replay(uint64_t key) {
    if (kept_.empty() || key != keptKey_ || keptTs_ != (timing && kept_.size() * 2 <= kMaxQueries)) return false;
    flush(); const auto t0 = std::chrono::steady_clock::now(); run(&keptCb_, 1, kept_, keptTs_, 1, 0, kept_.size()); state_ = keptState_; if (keptTs_) addTimes(kept_, 1); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    runMs += ms; took_[kept_.size()] = ms; if (ms > longest()) kept_.clear(); return true; // too long for one piece by now: recorded anew next time
}

bool Graph::chain(uint64_t key, const std::vector<Write>& writes) {
    if (kept_.empty() || key != keptKey_ || keptTs_ != (timing && kept_.size() * 2 <= kMaxQueries)) return false;
    const size_t n = chain_.size() / 2; if (before_.size() <= n) before_.push_back(g_.commandBuffer());
    g_.record(before_[n], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, [&](VkCommandBuffer c) { Gpu::barrierAll(c); for (auto& w : writes) vkCmdUpdateBuffer(c, w.dst, w.at, w.data.size() * 4, w.data.data()); }); // the kept frame starts with a barrier for everything
    chain_.push_back(before_[n]); chain_.push_back(keptCb_); state_ = keptState_; return true;
}
void Graph::flush() {
    if (chain_.empty()) return; const auto c = std::move(chain_); chain_.clear();
    const auto t0 = std::chrono::steady_clock::now(); run(c.data(), (uint32_t)c.size(), kept_, keptTs_, uint32_t(c.size() / 2), 0, kept_.size()); if (keptTs_) addTimes(kept_, uint32_t(c.size() / 2)); runMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Pipelines -----------------------------------------------------------------------------------------------------------
static VkShaderModule module(Gpu& g, const std::string& n) {
    std::vector<uint32_t> w; // "file:x.spv": SPIR-V from a file (tbTestShader, tools/bench/shaders.py), e.g. compiled materials
    if (!n.compare(0, 5, "file:")) if (std::FILE* f = std::fopen(n.c_str() + 5, "rb")) { uint32_t x; while (std::fread(&x, 4, 1, f) == 1) w.push_back(x); std::fclose(f); }
    Spirv s = w.empty() ? findShader(n) : Spirv{w.data(), w.size() * 4};
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, s.bytes, s.code};
    VkShaderModule m; VKC(vkCreateShaderModule(g.dev, &ci, nullptr, &m)); g.name(VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)m, n.c_str()); return m;
}
struct Spec {
    std::vector<VkSpecializationMapEntry> e; VkSpecializationInfo i{};
    explicit Spec(const std::vector<uint32_t>& v) { for (uint32_t k = 0; k < v.size(); k++) e.push_back({k, k * 4, 4}); i = {(uint32_t)e.size(), e.data(), v.size() * 4, v.data()}; }
};

VkPipeline makeCompute(Gpu& g, const std::string& shader, const std::vector<uint32_t>& spec, VkPipelineCache cache) {
    if (!cache) return buildPipeline(g, PipeDesc::compute(shader, spec)); // through the disk cache
    Spec sp(spec); VkShaderModule m = module(g, shader);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", &sp.i}; ci.layout = g.pipeLayout;
    const auto t0 = std::chrono::steady_clock::now(); VkPipeline p = VK_NULL_HANDLE; VkResult r = vkCreateComputePipelines(g.dev, cache, 1, &ci, nullptr, &p);
    if (const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); t > 0.5 || std::getenv("TAMBORA_SHADER_LOG")) { std::string v; for (uint32_t x : spec) v += (v.empty() ? "" : ",") + std::to_string(x); logf("compiled %s [%s] in %.2f s", shader.c_str(), v.c_str(), t); }
    vkDestroyShaderModule(g.dev, m, nullptr); vkCheck(r, shader.c_str()); return p;
}

VkPipeline makeGraphics(Gpu& g, const GfxDesc& d) { return buildPipeline(g, PipeDesc::raster(d)); }

} // namespace tb
