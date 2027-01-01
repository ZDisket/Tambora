// Ignis, the detailer: a second network for saved animations with 8 to 32 samples, after Open Image Denoise 3 (which must have the weights that it was trained behind). It sees the denoised picture, the noisy one, the guides and its own last picture,
// and works at half, a quarter and an eighth of the size (a NAFNet, Chen et al. 2022, MIT, with full 3 x 3 convolutions, and one attention between channels). Weights: a file made by tools/denoiser/ignis.py.
// All kernels are ours (shaders/passes/ignis_*.comp). They need cooperative matrices of half precision (VK_KHR_cooperative_matrix); without them animations stay as Open Image Denoise 3 leaves them.
#include "core/shaders.h"
#include "render/denoiser.h"
#include <cstring>
#include <fstream>
#include <iterator>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include "core/win_paths.h"
#endif
namespace tb {
namespace {
constexpr uint32_t kLevels = 3, kPlanes[kLevels] = {3, 6, 8}, kLines[kLevels] = {4, 2, 2}; // at 1/2, 1/4, 1/8 of the size: planes of 16 channels ; rows that a subgroup convolves at once (ignis_conv.comp)
constexpr uint64_t kMat = 256; // numbers of a matrix, 16 x 16 ; everything in the file starts at a multiple of it
struct Block { uint64_t norm, first, third, thirdAdd, attention, fourth, fifth; };
struct Places { // in the order of the file
    uint64_t at = 0, stem, down[2], ask, mix[12], temperature, give, giveAdd, up[2], head; std::vector<Block> down_[2], middle, up_[2];
    uint64_t take(uint64_t n) { const uint64_t a = at; at += (n + kMat - 1) / kMat * kMat; return a; }
    Places() {
        auto block = [&](uint32_t l) { const uint64_t k = kPlanes[l]; Block b; b.norm = take(32 * k); b.first = take((18 * k * k + 2 * k) * kMat); b.third = take(k * k * kMat); b.thirdAdd = take(k * kMat); b.attention = take(k * k * kMat + 16 * k); b.fourth = take((2 * k * k + 2 * k) * kMat); b.fifth = take((k * k + k) * kMat); return b; };
        auto taps = [&](uint64_t k, uint64_t n) { return take((4 * k * n + n) * kMat); }; auto three = [&](std::vector<Block>& v, uint32_t l) { for (int i = 0; i < 3; i++) v.push_back(block(l)); };
        stem = taps(2, kPlanes[0]); for (uint32_t l = 0; l < 2; l++) { three(down_[l], l); down[l] = taps(kPlanes[l], kPlanes[l + 1]); }
        for (int i = 0; i < 4; i++) { middle.push_back(block(2)); if (i == 1) { ask = take((3 * 64 + 24) * kMat); for (auto& m : mix) m = take((9 * 4 + 2) * kMat); temperature = take(8); give = take(64 * kMat); giveAdd = take(8 * kMat); } }
        for (int l = 1; l >= 0; l--) { const uint64_t k = kPlanes[l + 1], n = kPlanes[l]; up[l] = take((4 * k * n + n * n + n) * kMat); three(up_[l], l); } head = take((2 * 3 + 2) * kMat);
    }
};
const Places& places() { static const Places p; return p; }
std::vector<char> file(const std::string& path) {
#ifdef _WIN32
    std::ifstream f(win::wide(path).c_str(), std::ios::binary);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    return {std::istreambuf_iterator<char>(f), {}};
}
struct Matrices { uint32_t rows = 0, subgroup = 0; bool required = false; }; // pixels of a run, 0: no cooperative matrices of half precision
Matrices matrices(Gpu& g) {
    Matrices m; if (!g.caps.coopMatrixFast || !g.caps.float16) return m; uint32_t n = 0; if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(g.phys, &n, nullptr) != VK_SUCCESS || !n) return m;
    std::vector<VkCooperativeMatrixPropertiesKHR> v(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR}); if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(g.phys, &n, v.data()) != VK_SUCCESS) return m; const auto half = VK_COMPONENT_TYPE_FLOAT16_KHR;
    for (auto& x : v) if (x.scope == VK_SCOPE_SUBGROUP_KHR && x.AType == half && x.BType == half && x.CType == half && x.ResultType == half && x.KSize == 16 && x.NSize == 16 && (x.MSize == 16 || x.MSize == 8)) m.rows = std::max(m.rows, x.MSize);
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES}; VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13}; vkGetPhysicalDeviceProperties2(g.phys, &p2);
    m.subgroup = p2.properties.vendorID == 0x8086 ? 16 : g.caps.subgroupSize; m.required = p13.minSubgroupSize != p13.maxSubgroupSize && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    if (m.subgroup < m.rows || m.subgroup / std::max(m.rows, 1u) > 4) m.rows = 0; return m; // ignis_pixel.comp: up to four invocations share a pixel
}
} // namespace

struct IgnisImpl final : Ignis {
    struct PushN { uint64_t a[9]; uint32_t u[10]; }; static_assert(sizeof(PushN) == 112);
    struct Level { uint32_t w = 0, h = 0, s = 0; uint64_t plane = 0; }; // size, pixels from row to row, bytes of a plane
    Gpu& g; Matrices m; Buffer weights, work, mem[2]; uint32_t w = 0, h = 0; bool fresh = true; Level full, L[kLevels]; uint64_t feat = 0, X[kLevels] = {}, N[kLevels] = {}, T = 0, sums = 0, second = 0, scaled = 0, products = 0, tiles = 0, bright = 0;
    IgnisImpl(Gpu& g_, const std::string& path) : g(g_), m(matrices(g_)) {
        if (!m.rows) throw Error(Err::Generic, "Ignis needs fast cooperative matrices"); const auto f = file(path); const uint64_t n = places().at * 2; if (f.size() != n + 16 || std::memcmp(f.data(), "TBDETL01", 8)) throw Error(Err::Generic, path + " is not a file of tools/denoiser/ignis.py");
        weights = g.uploadBytes(f.data() + 16, n, "Ignis: weights"); logf("denoiser: Ignis from %s (runs of %u pixels, subgroups of %u)", path.c_str(), m.rows, m.subgroup);
        // all its kernels, side by side in the background while the first frame renders
        std::vector<PipeDesc> v = {desc("ignis_conv.comp", {2, 2, 2, 0}), desc("ignis_pixel.comp", {128, 24, 24}), desc("ignis_pixel.comp", {128, 5, 2}), desc("ignis_pixel.comp", {48, 8, 2}), desc("ignis_scale.comp", {2, kPlanes[0], 1}), PipeDesc::compute("ignis_output.comp", {})};
        for (uint32_t i = 0; i < 3; i++) v.push_back(PipeDesc::compute("ignis_input.comp", {i})); for (uint32_t i = 0; i < 2; i++) { v.push_back(PipeDesc::compute("ignis_attend.comp", {i})); v.push_back(desc("ignis_scale.comp", {kPlanes[i], kPlanes[i + 1], 1})); v.push_back(desc("ignis_scale.comp", {kPlanes[i + 1], kPlanes[i], 0})); }
        for (uint32_t l = 0; l < kLevels; l++) { const uint32_t k = kPlanes[l]; v.push_back(desc("ignis_conv.comp", {k, 2 * k, kLines[l], 1})); for (uint32_t i = 0; i < 2; i++) v.push_back(PipeDesc::compute("ignis_mean.comp", {k * 16, i})); for (uint32_t i : {3u, 4u, 7u}) v.push_back(desc("ignis_pixel.comp", {k * 16, i, 2})); }
        std::erase_if(v, [&](const PipeDesc& q) { return g.shaders->here(q); }); g.shaders->queue(v, Prio::Wait);
    }
    PipeDesc desc(const char* shader, std::vector<uint32_t> spec) const { // a kernel that works in runs: four subgroups in a group
        std::vector<uint32_t> s = {m.subgroup * 4, m.subgroup, m.rows, 4}; s.insert(s.end(), spec.begin(), spec.end()); PipeDesc q = PipeDesc::compute(shader, s); q.wholeSubgroups = m.required ? m.subgroup : 1; return q;
    }
    ~IgnisImpl() override { drop(); g.destroy(weights); }
    void drop() { for (Buffer* b : {&work, &mem[0], &mem[1]}) g.destroy(*b); w = h = 0; }
    void resize(uint32_t w_, uint32_t h_) override {
        if (w == w_ && h == h_) return; drop(); const uint32_t W = (w_ + 15) / 16 * 16, H = (h_ + 15) / 16 * 16; auto level = [&](uint32_t d) { Level l; l.w = W >> d; l.h = H >> d; l.s = std::max((l.w + 16) / 16 * 16, (l.w / 2 + 15) / 16 * 32) /* the last run of the level below, enlarged, ends in this row */; l.plane = 32ull * l.s * (l.h + 1); return l; }; full = level(0); for (uint32_t i = 0; i < kLevels; i++) L[i] = level(i + 1);
        uint64_t at = 0; auto take = [&](uint64_t n) { const uint64_t a = at; at += (n + 255) / 256 * 256; return a; }; auto rim = [&](const Level& l, uint32_t planes) { return take(32ull * (l.s + 16) + planes * l.plane + 1024) + 32ull * (l.s + 16); }; // a row and a column of zeros before it
        feat = take(2 * full.plane + 1024); for (uint32_t i = 0; i < kLevels; i++) { X[i] = take(kPlanes[i] * L[i].plane + 1024); N[i] = rim(L[i], kPlanes[i]); } T = rim(L[2], 24); uint64_t most = 0, few = 0; for (uint32_t i = 0; i < kLevels; i++) { const uint64_t r = runs(L[i]); most = std::max(most, r * kPlanes[i] * 64); few = std::max(few, (r + 255) / 256 * kPlanes[i] * 64); }
        sums = take(most); second = take(few); scaled = take(64 * 512); products = take(uint64_t((L[2].w + 63) / 64) * ((L[2].h + 31) / 32) * 4352 * 4); tiles = take(4ull * (W / 16) * (H / 16)); bright = take(16);
        try { work = g.buffer(at, "Ignis: features"); for (auto& b : mem) b = g.buffer(20ull * w_ * h_, "Ignis: memory of the frame before"); } catch (...) { drop(); throw; } for (uint64_t* p : {&feat, &X[0], &X[1], &X[2], &N[0], &N[1], &N[2], &T, &sums, &second, &scaled, &products, &tiles, &bright}) *p += work.addr; w = w_; h = h_; fresh = true;
    }
    uint32_t runs(const Level& l) const { return (l.w + m.rows - 1) / m.rows * l.h; }
    void passes(Graph& gr, Oidn3& d, bool restart, std::function<uint64_t(uint32_t&)> kept) override {
        resize(d.w, d.h); restart |= fresh; Buffer& was = mem[0]; Buffer& now = mem[1]; const Places& P = places(); const uint64_t wt = weights.addr; const std::vector<Graph::Ref> uses = {Graph::r(work, Use::CompRW), Graph::r(d.in, Use::CompR), Graph::r(d.out, Use::CompRW), Graph::r(mem[0], Use::CompRW), Graph::r(mem[1], Use::CompRW)};
        if (fresh) gr.pass("Ignis: zeros", {Graph::r(work, Use::XferW)}, [this](VkCommandBuffer c) { vkCmdFillBuffer(c, work.buf, 0, VK_WHOLE_SIZE, 0); }); fresh = false;
        auto start = [this](VkCommandBuffer c, VkPipeline v, const PushN& p, uint32_t x, uint32_t y) { vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, v); vkCmdPushConstants(c, g.pipeLayout, VK_SHADER_STAGE_ALL, 0, sizeof p, &p); vkCmdDispatch(c, x, y, 1); };
        auto plain = [&](const char* name, const char* shader, std::vector<uint32_t> spec, const PushN& p, uint32_t x, uint32_t y) { VkPipeline v = g.shaders->get(PipeDesc::compute(shader, std::move(spec))); gr.pass(name, uses, [=](VkCommandBuffer c) { start(c, v, p, x, y); }); };
        auto wide = [&](const char* name, const char* shader, std::vector<uint32_t> spec, const PushN& p, uint32_t lines = 1) { VkPipeline v = g.shaders->get(desc(shader, std::move(spec))); const uint32_t n = m.rows * 4, x = (p.u[0] + n - 1) / n, y = p.u[1] / lines; gr.pass(name, uses, [=](VkCommandBuffer c) { start(c, v, p, x, y); }); };
        auto sized = [](const Level& l) { PushN p{}; p.u[0] = l.w; p.u[1] = l.h; p.u[2] = l.s; return p; }; auto before = [](uint64_t at, const Level& l) { return at - 32ull * (l.s + 1); }; const uint64_t G = feat;
        auto pixel = [&](uint32_t l, const Block* tail, const Block* next) {
            PushN p = sized(L[l]); p.a[0] = X[l]; p.a[1] = G; p.a[2] = scaled; if (tail) { p.a[3] = wt + 2 * tail->thirdAdd; p.a[4] = wt + 2 * tail->fourth; p.a[5] = wt + 2 * tail->fifth; } if (next) p.a[6] = wt + 2 * next->norm; p.a[7] = N[l]; wide("Ignis: channels", "ignis_pixel.comp", {kPlanes[l] * 16, (tail ? 3u : 0u) | (next ? 4u : 0u), 2}, p);
        };
        auto blocks = [&](uint32_t l, const Block* v, uint32_t n, bool started = false) {
            const uint32_t k = kPlanes[l], r = runs(L[l]), few = (r + 255) / 256; if (!started) pixel(l, nullptr, v);
            for (uint32_t i = 0; i < n; i++) {
                PushN p = sized(L[l]); p.a[0] = before(N[l], L[l]); p.a[1] = wt + 2 * v[i].first; p.a[2] = G; p.a[3] = sums; p.u[3] = (L[l].w + m.rows - 1) / m.rows; wide("Ignis: neighbours", "ignis_conv.comp", {k, 2 * k, kLines[l], 1}, p, kLines[l]);
                PushN q = sized(L[l]); q.a[0] = sums; q.a[1] = second; q.u[3] = r; plain("Ignis: attention", "ignis_mean.comp", {k * 16, 0}, q, few, 1); q.a[0] = second; q.a[1] = scaled; q.a[2] = wt + 2 * v[i].attention; q.a[3] = wt + 2 * v[i].third; q.u[3] = few; plain("Ignis: attention", "ignis_mean.comp", {k * 16, 1}, q, 1, 1);
                pixel(l, &v[i], i + 1 < n ? &v[i + 1] : nullptr);
            }
        };
        auto scale = [&](const Level& small, const Level& big, uint32_t k, uint32_t n, bool down, uint64_t from, uint64_t where, uint64_t to) { PushN p = sized(small); p.a[0] = from; p.a[1] = wt + 2 * where; p.a[2] = to; p.u[4] = big.h; p.u[5] = big.s; wide("Ignis: levels", "ignis_scale.comp", {k, n, down}, p); };
        // what goes in
        PushN io = sized(full); io.a[0] = d.in.addr; io.a[1] = d.out.addr; io.a[3] = tiles; io.a[4] = bright; io.a[5] = was.addr; io.a[6] = feat; io.u[4] = w; io.u[5] = h; io.u[6] = restart; std::memcpy(&io.u[8], &exposure, 4);
        plain("Ignis: brightness", "ignis_input.comp", {0}, io, (w + 15) / 16, (h + 15) / 16); plain("Ignis: brightness", "ignis_input.comp", {1}, io, 1, 1);
        { VkPipeline v = g.shaders->get(PipeDesc::compute("ignis_input.comp", {2})); Oidn3* o = &d; const uint32_t x = (full.w + 15) / 16, y = (full.h + 3) / 4; gr.pass("Ignis: channels in", uses, [=](VkCommandBuffer c) {
            PushN p = io; uint32_t step = 0; p.a[2] = kept ? kept(step) : o->kept(step); p.u[7] = step; const VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT}; if (p.a[2]) vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr); start(c, v, p, x, y); }); } // that memory belongs to the library: the graph does not know it
        scale(L[0], full, 2, kPlanes[0], true, feat, P.stem, X[0]); for (uint32_t l = 0; l < 2; l++) { blocks(l, P.down_[l].data(), 3); scale(L[l + 1], L[l], kPlanes[l], kPlanes[l + 1], true, X[l], P.down[l], X[l + 1]); }
        blocks(2, P.middle.data(), 2);
        { // attention between the channels
            PushN p = sized(L[2]); p.a[0] = X[2]; p.a[6] = wt + 2 * P.ask; p.a[7] = T; wide("Ignis: attention, smallest level", "ignis_pixel.comp", {128, 24, 24}, p); const uint64_t Q = feat, plane = L[2].plane;
            VkPipeline v = g.shaders->get(desc("ignis_conv.comp", {2, 2, 2, 0})); const uint32_t n = m.rows * 4, x = (L[2].w + n - 1) / n, y = L[2].h / 2; PushN c3 = sized(L[2]); const uint64_t from = before(T, L[2]); gr.pass("Ignis: attention, smallest level", uses, [=, &P](VkCommandBuffer c) { for (uint32_t i = 0; i < 12; i++) { PushN e = c3; e.a[0] = from + 2 * i * plane; e.a[1] = wt + 2 * P.mix[i]; e.a[2] = Q + 2 * i * plane; start(c, v, e, x, y); } });
            PushN a = sized(L[2]); a.a[0] = Q; a.a[1] = products; a.a[2] = wt + 2 * P.give; a.a[3] = scaled; a.a[4] = wt + 2 * P.temperature; const uint32_t gx = (L[2].w + 63) / 64, gy = (L[2].h + 31) / 32; a.u[3] = gx * gy; plain("Ignis: attention, smallest level", "ignis_attend.comp", {0}, a, gx, gy); plain("Ignis: attention, smallest level", "ignis_attend.comp", {1}, a, 1, 1);
            PushN e = sized(L[2]); e.a[0] = X[2]; e.a[1] = Q + 16 * plane; e.a[2] = scaled; e.a[3] = wt + 2 * P.giveAdd; e.a[6] = wt + 2 * P.middle[2].norm; e.a[7] = N[2]; wide("Ignis: attention, smallest level", "ignis_pixel.comp", {128, 5, 2}, e);
        }
        blocks(2, P.middle.data() + 2, 2, true); for (int l = 1; l >= 0; l--) { scale(L[l + 1], L[l], kPlanes[l + 1], kPlanes[l], false, X[l + 1], P.up[l], X[l]); blocks(l, P.up_[l].data(), 3); }
        PushN p = sized(L[0]); p.a[0] = X[0]; p.a[6] = wt + 2 * P.head; p.a[7] = feat; wide("Ignis: channels", "ignis_pixel.comp", {48, 8, 2}, p);
        PushN o = io; o.a[5] = now.addr; o.a[6] = feat; o.u[0] = L[0].w; o.u[1] = L[0].h; o.u[2] = L[0].s; plain("Ignis: picture", "ignis_output.comp", {}, o, (w + 7) / 8, (h + 7) / 8); std::swap(mem[0], mem[1]);
    }
};
std::unique_ptr<Ignis> makeIgnis(Gpu& g, const std::string& path, std::string& why) { try { return std::make_unique<IgnisImpl>(g, path); } catch (const Error& e) { why = e.what(); return nullptr; } }
} // namespace tb
