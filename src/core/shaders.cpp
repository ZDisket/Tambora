// Pipelines without waiting.
//
// Disk: <cache>/shaders/<vendor>_<device>_<driver>_<cache UUID>/<hash>.bin, one file per pipeline: a small header with the length and a checksum,
// then the VkPipelineCache data of a cache that holds only that pipeline. The hash covers the SPIR-V and every value given to the driver, so a
// new library finds its own files and leaves the others alone. A file is written to a temporary name and renamed, so a second Blender, a crash
// or a full disk can leave nothing half written; a file that fails the checks is ignored and written again. Files not used for 14 days are
// deleted (that is how the files of earlier libraries and drivers go).
//
// Compiles: one per pipeline in a process (a second context that wants the same one waits for it, then reads the file). Background compiles
// run on a few threads of lower priority, highest Prio first; a render that needs a pipeline that is not ready compiles it on its own thread.
#include "core/shaders.h"
#include "core/gpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <set>
#include <optional>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#else
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace tb {
namespace fs = std::filesystem;
static constexpr uint32_t kFormat = 1; // of the file and of everything that reaches the driver besides SPIR-V (the pipeline layout, fixed in Gpu)

// The table ---------------------------------------------------------------------------------------------------------------
// Steps measured on Classroom, GPU time of 32 frames in Full against the exact variant (795.6 ms): 256 registers +0 %, all BSDF features +5 %,
// 12 lobes +0 %, the node families of the four benchmark scenes (all but pattern, Gabor, volume and ray nodes) +6 %, everything +26 %. The
// exact variants stay; the general ones only stand in while those compile. Level 1 covers the benchmark scenes, level 2 any scene.
static constexpr uint32_t kCommon = 0xffffu & ~(4u | 8u | 64u | 2048u); // VF_PATTERN, VF_GABOR, VF_VOLUME, VF_RAYS (shaders/lib/vm.glsl)
const std::vector<std::vector<uint32_t>>& generalLevels(size_t n) {
    static const uint32_t a = ~0u; static const std::vector<std::vector<uint32_t>> vm = {{256, kCommon, 12, 127, 1, a, a, a, a}, {256, 0xffff, 12, 127, 1, a, a, a, a}}; // as Scene::specOf
    static const std::vector<std::vector<uint32_t>> none;
    return n == 9 ? vm : none;
}
bool covers(const std::vector<uint32_t>& g, const std::vector<uint32_t>& e) {
    if (g.size() != e.size() || g.size() < 9) return g == e;
    for (size_t k : {1, 3, 5, 6, 7, 8}) if (e[k] & ~g[k]) return false;
    return g[0] >= e[0] && g[2] >= e[2] && g[4] >= e[4];
}

// Keys --------------------------------------------------------------------------------------------------------------------
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) { auto* b = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
// Shaders made at run time
struct Made { uint64_t hash; std::function<bool(std::vector<uint32_t>&, std::string&)> make; std::mutex m; std::vector<uint32_t> spirv; bool tried = false; std::string why; };
static std::mutex gMadeM; static std::map<std::string, std::shared_ptr<Made>>& made() { static auto* m = new std::map<std::string, std::shared_ptr<Made>>; return *m; } // never destroyed: threads may still run at exit
static std::shared_ptr<Made> madeOf(const std::string& n) { std::lock_guard<std::mutex> l(gMadeM); auto it = made().find(n); return it == made().end() ? nullptr : it->second; }
void addShader(const std::string& name, uint64_t hash, std::function<bool(std::vector<uint32_t>&, std::string&)> make) { std::lock_guard<std::mutex> l(gMadeM); auto& x = made()[name]; if (!x) { x = std::make_shared<Made>(); x->hash = hash; x->make = std::move(make); } }
bool hasShader(const std::string& name) { return madeOf(name) != nullptr; }
static uint64_t shaderHash(const std::string& name) { // SPIR-V is part of the library: hashed once per process
    static std::mutex m; static auto* known = new std::map<std::string, uint64_t>; std::lock_guard<std::mutex> l(m); auto it = known->find(name); if (it != known->end()) return it->second;
    if (auto m = madeOf(name)) { const uint64_t h = fnv(&m->hash, 8, 0x6d61646500000000ull); (*known)[name] = h; return h; }
    const Spirv s = findShader(name); const uint64_t h = fnv(s.code, s.bytes); (*known)[name] = h; return h;
}
PipeDesc PipeDesc::compute(std::string s, std::vector<uint32_t> v) {
    static const std::unordered_map<std::string, std::vector<uint32_t>> at = [] { // measurements: TAMBORA_SPEC_FOR="pt_trace.comp=32,57489,1,0,1,...;..." gives single kernels these specialisations
        std::unordered_map<std::string, std::vector<uint32_t>> r; const char* e = std::getenv("TAMBORA_SPEC_FOR"); if (!e) return r; std::string all = e;
        for (size_t b = 0; b < all.size();) { const size_t c = std::min(all.find(';', b), all.size()), q = all.find('=', b); if (q < c) for (const char* p = all.c_str() + q + 1; p < all.c_str() + c;) { char* n; r[all.substr(b, q - b)].push_back((uint32_t)std::strtoul(p, &n, 0)); p = n > p ? n + 1 : all.c_str() + c; } b = c + 1; }
        return r;
    }();
    if (!at.empty() && !v.empty()) if (auto it = at.find(s); it != at.end()) v = it->second;
    PipeDesc d; d.shader = std::move(s); d.spec = std::move(v); return d;
}
std::string PipeDesc::key() const {
    std::string k = graphics ? gfx.vert + "|" + gfx.frag : shader; for (uint32_t v : values()) k += "/" + std::to_string(v);
    if (graphics) { k += "|"; for (VkFormat f : gfx.color) k += std::to_string((int)f) + ","; k += std::to_string((int)gfx.depth) + "," + std::to_string((int)gfx.depthOp) + "," + std::to_string(gfx.depthWrite) + std::to_string(gfx.depthClamp) + std::to_string(gfx.tint) + "," + std::to_string(gfx.cull) + "," + std::to_string(gfx.biasConst) + "," + std::to_string(gfx.biasSlope); }
    return k;
}
uint64_t PipeDesc::hash() const {
    uint64_t h = fnv(&kFormat, 4); const std::string k = key(); h = fnv(k.data(), k.size(), h);
    for (const std::string* s : {&shader, &gfx.vert, &gfx.frag}) if (!s->empty()) { const uint64_t x = shaderHash(*s); h = fnv(&x, 8, h); }
    return h;
}

// Files -------------------------------------------------------------------------------------------------------------------
struct FileHead { uint32_t magic, format; uint64_t bytes, sum; };
static constexpr uint32_t kMagic = 0x31504254; // "TBP1"
static fs::path u8(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
static std::string hex(uint64_t h) { char b[17]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h); return b; }

struct Device { VkDevice dev; VkPipelineLayout layout; fs::path dir; uint32_t vendor, device; uint8_t uuid[VK_UUID_SIZE]; bool named = false, control = false, freeze = false; };
static std::vector<char> readFile(const Device& d, const fs::path& p) {
    std::vector<char> b; FILE* f = nullptr;
#ifdef _WIN32
    f = _wfopen(p.c_str(), L"rb");
#else
    f = std::fopen(p.c_str(), "rb");
#endif
    if (!f) return b;
    FileHead h{}; if (std::fread(&h, sizeof h, 1, f) == 1 && h.magic == kMagic && h.format == kFormat && h.bytes > sizeof(VkPipelineCacheHeaderVersionOne) && h.bytes < (256u << 20)) {
        b.resize(h.bytes); if (std::fread(b.data(), 1, h.bytes, f) != h.bytes || fnv(b.data(), b.size()) != h.sum) b.clear();
    }
    std::fclose(f); VkPipelineCacheHeaderVersionOne v; // a foreign or damaged blob must never reach the driver
    if (!b.empty()) { std::memcpy(&v, b.data(), sizeof v); if (v.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE || v.headerSize != sizeof v || v.vendorID != d.vendor || v.deviceID != d.device || std::memcmp(v.pipelineCacheUUID, d.uuid, VK_UUID_SIZE)) b.clear(); }
    return b;
}
static bool writeFile(const fs::path& p, const std::vector<char>& b) {
    static std::atomic<uint64_t> serial{0}; std::error_code ec; fs::create_directories(p.parent_path(), ec);
    fs::path tmp = p; tmp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(serial++) + ".tmp";
#ifdef _WIN32
    FILE* f = _wfopen(tmp.c_str(), L"wb");
#else
    FILE* f = std::fopen(tmp.c_str(), "wb");
#endif
    if (!f) return false;
    const FileHead h{kMagic, kFormat, b.size(), fnv(b.data(), b.size())}; bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(b.data(), 1, b.size(), f) == b.size(); ok = std::fclose(f) == 0 && ok;
    if (ok) { fs::rename(tmp, p, ec); if (!ec) return true; } // rename replaces atomically on POSIX and with MoveFileEx on Windows
    fs::remove(tmp, ec); return false;
}
static fs::path fileOf(const Device& d, uint64_t h) { return d.dir / (hex(h) + ".bin"); }
static std::atomic<uint64_t> gSpvWritten{0};

// One compile per pipeline in the process: others wait for it and then read its file.
struct Inflight { std::mutex m; std::condition_variable cv; std::set<uint64_t> busy; };
static Inflight& inflight() { static auto* i = new Inflight; return *i; } // never destroyed: threads may still run at exit

struct SpecInfo { std::vector<VkSpecializationMapEntry> e; VkSpecializationInfo i{}; explicit SpecInfo(const std::vector<uint32_t>& v) { for (uint32_t k = 0; k < v.size(); k++) e.push_back({k, k * 4, 4}); i = {(uint32_t)e.size(), e.data(), v.size() * 4, v.data()}; } };
static fs::path spvOf(const Device& d, uint64_t h) { return d.dir / (hex(h) + ".spv"); }
static std::vector<uint32_t> readSpirv(const fs::path& p) { // a file of writeFile: the header, then the words
    std::vector<uint32_t> w; FILE* f = nullptr;
#ifdef _WIN32
    f = _wfopen(p.c_str(), L"rb");
#else
    f = std::fopen(p.c_str(), "rb");
#endif
    if (!f) return w;
    FileHead h{}; if (std::fread(&h, sizeof h, 1, f) == 1 && h.magic == kMagic && h.format == kFormat && h.bytes >= 20 && h.bytes % 4 == 0 && h.bytes < (256u << 20)) {
        w.resize(h.bytes / 4); if (std::fread(w.data(), 4, w.size(), f) != w.size() || fnv(w.data(), h.bytes) != h.sum || w[0] != 0x07230203u) w.clear();
    }
    std::fclose(f); return w;
}
static Spirv spirvOf(const Device& d, const std::string& n) { // a shader of the library or one made at run time (from its file, else made now and written)
    auto m = madeOf(n); if (!m) return findShader(n);
    std::lock_guard<std::mutex> l(m->m);
    if (!m->tried) {
        m->tried = true; const uint64_t h = shaderHash(n); if (!d.dir.empty()) m->spirv = readSpirv(spvOf(d, h));
        if (!m->spirv.empty()) { std::error_code ec; const fs::path p = spvOf(d, h); const auto t = fs::last_write_time(p, ec); if (!ec && fs::file_time_type::clock::now() - t > std::chrono::hours(24)) fs::last_write_time(p, fs::file_time_type::clock::now(), ec); } // in use: kept, as its pipeline
        if (m->spirv.empty()) {
            const auto t0 = std::chrono::steady_clock::now(); if (!m->make(m->spirv, m->why)) m->spirv.clear();
            logf("made %s%s%s in %.2f s", n.c_str(), m->spirv.empty() ? ": " : "", m->why.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (!m->spirv.empty() && !d.dir.empty()) { const char* b = (const char*)m->spirv.data(); if (writeFile(spvOf(d, h), std::vector<char>(b, b + m->spirv.size() * 4))) gSpvWritten += m->spirv.size() * 4 + sizeof(FileHead); }
        }
    }
    if (m->spirv.empty()) throw Error(Err::Generic, "shader " + n + " could not be made: " + m->why);
    return Spirv{m->spirv.data(), m->spirv.size() * 4};
}
static VkShaderModule moduleOf(const Device& d, const std::string& n) { const Spirv s = spirvOf(d, n); VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, s.bytes, s.code}; VkShaderModule m; VKC(vkCreateShaderModule(d.dev, &ci, nullptr, &m));
    if (d.named) { VkDebugUtilsObjectNameInfoEXT i{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, nullptr, VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)m, n.c_str()}; vkSetDebugUtilsObjectNameEXT(d.dev, &i); } // messages of the validation layer name the shader, and the memory check picks shaders by it (tests/run.py --memory)
    return m; }

static std::string frozen(const PipeDesc& d) { // a shader made at run time: d.shader with its specialisation constants written in (ShaderStore::freeze)
    std::string n = d.key() + " frozen"; if (hasShader(n)) return n; const uint64_t h = shaderHash(d.shader);
    addShader(n, fnv(d.spec.data(), d.spec.size() * 4, h ^ 0x66726f7aull), [s = findShader(d.shader), v = d.spec](std::vector<uint32_t>& w, std::string& why) { if (!ShaderStore::freeze(s.code, s.bytes / 4, v, w, why)) w.assign(s.code, s.code + s.bytes / 4); return true; }); return n; // refused: as it is, with the constants beside it
}

static VkResult create(const Device& dv, const PipeDesc& d, VkPipelineCache cache, VkPipeline* out, VkPipelineCreateFlags flags) {
    if (!d.graphics) {
        SpecInfo sp(d.spec); VkShaderModule m = moduleOf(dv, dv.freeze && ShaderStore::freeze && !d.spec.empty() && !madeOf(d.shader) ? frozen(d) : d.shader); VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", &sp.i}; ci.layout = dv.layout; ci.flags = flags;
        const VkResult r = vkCreateComputePipelines(dv.dev, cache, 1, &ci, nullptr, out); vkDestroyShaderModule(dv.dev, m, nullptr);
        return r;
    }
    const GfxDesc& g = d.gfx; SpecInfo sp(g.spec); VkPipelineShaderStageCreateInfo st[2]; uint32_t n = 0;
    st[n++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, moduleOf(dv, g.vert), "main", &sp.i};
    if (!g.frag.empty()) try { st[n] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, moduleOf(dv, g.frag), "main", &sp.i}; n++; } catch (...) { vkDestroyShaderModule(dv.dev, st[0].module, nullptr); throw; }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO}; rs.cullMode = g.cull; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1; rs.depthClampEnable = g.depthClamp;
    rs.depthBiasEnable = g.biasConst != 0 || g.biasSlope != 0; rs.depthBiasConstantFactor = g.biasConst; rs.depthBiasSlopeFactor = g.biasSlope;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO}; ds.depthTestEnable = g.depth != VK_FORMAT_UNDEFINED; ds.depthWriteEnable = g.depthWrite; ds.depthCompareOp = g.depthOp;
    std::vector<VkPipelineColorBlendAttachmentState> ba(g.color.size()); for (auto& b : ba) { b.colorWriteMask = 0xF; if (g.tint) b = {VK_TRUE, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_MAX, 0xF}; }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO}; cb.attachmentCount = (uint32_t)ba.size(); cb.pAttachments = ba.data();
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}; VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dy.dynamicStateCount = 2; dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO}; ri.colorAttachmentCount = (uint32_t)g.color.size(); ri.pColorAttachmentFormats = g.color.data(); ri.depthAttachmentFormat = g.depth;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    ci.flags = flags; ci.stageCount = n; ci.pStages = st; ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia; ci.pViewportState = &vp; ci.pRasterizationState = &rs; ci.pMultisampleState = &ms; ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dy; ci.layout = dv.layout;
    const VkResult r = vkCreateGraphicsPipelines(dv.dev, cache, 1, &ci, nullptr, out); for (uint32_t i = 0; i < n; i++) vkDestroyShaderModule(dv.dev, st[i].module, nullptr); return r;
}

// A compile cannot be interrupted, and a process that exits while one runs lets the driver take its state apart under the compiling thread
// (a crash). The handler below runs before the driver's own, because it is registered after the driver and its compiler were loaded, and ends
// the process at once; Blender has finished its own clean-up by then. Windows ends the other threads and then lets every library clean up, the driver too, which may wait
// for a lock that a compiling thread held: there the handler is one of Blender's C runtime, ours is another one and would be asked last.
static std::atomic<int> gRunning{0}; static std::atomic<bool> gExiting{false}; static thread_local bool tBackground = false;
// A render that waits for a pipeline comes first, in every context of the process: while one waits, and for a few seconds after, the general
// set starts nothing new (compiles already running finish). Some drivers (Wine) compile one pipeline at a time, and a general one takes 5 to 25 s.
static std::atomic<int> gForeground{0}; static std::atomic<int64_t> gQuietFrom{0};
static int64_t nowMs() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Foreground { Foreground() { gForeground++; } ~Foreground() { gQuietFrom = nowMs() + 5000; gForeground--; } };
static bool generalMayStart() { return gForeground.load() == 0 && nowMs() >= gQuietFrom.load(); }
#ifdef __linux__
static void onExit(int status, void*) { gExiting = true; if (gRunning.load() > 0) { std::fflush(nullptr); _exit(status); } }
static void guardExit() { static std::atomic<int> n{0}; if (n.fetch_add(1) < 4) on_exit(onExit, nullptr); } // again after the first compiles: the driver loads its compiler late
#elif defined(__APPLE__)
static void onExit() { gExiting = true; if (gRunning.load() > 0) { std::fflush(nullptr); _exit(0); } } // atexit does not tell the status
static void guardExit() { static std::atomic<int> n{0}; if (n.fetch_add(1) < 4) std::atexit(onExit); }
#else
static void onExit() { gExiting = true; if (gRunning.load() > 0) TerminateProcess(GetCurrentProcess(), 0); }
static void guardExit() {
    static std::atomic<bool> done{false}; if (done.exchange(true)) return;
    if (const HMODULE m = GetModuleHandleA("ucrtbase.dll")) if (const auto add = reinterpret_cast<int (*)(void (*)())>(reinterpret_cast<void*>(GetProcAddress(m, "_crt_atexit")))) add(onExit);
}
#endif

static std::atomic<uint64_t> gWritten{0}; // bytes written by this process, for the status
static std::atomic<uint32_t> gWaited{0}, gOutside{0}; // compiles a render waited for, pipelines outside the general set: in this process, all contexts
// The driver decides whether a file saves the compile: another version may refuse it, and then takes as long as without. So it is asked on condition that it compiles nothing, and a refused file goes.
// A driver that refuses even what this process has just written is not asked any more.
struct Wrote { std::mutex m; std::set<uint64_t> files; std::atomic<bool> ask{true}; }; static Wrote& wrote() { static auto* w = new Wrote; return *w; } // never destroyed: threads may still run at exit
// only: from the file, in milliseconds, or VK_NULL_HANDLE
static VkPipeline build(const Device& dv, const PipeDesc& d, uint64_t h, bool* compiled = nullptr, bool* cached = nullptr, bool only = false) {
    const bool files = !dv.dir.empty(); const fs::path path = files ? fileOf(dv, h) : fs::path(); std::vector<char> blob = files ? readFile(dv, path) : std::vector<char>(); bool mine = false;
    if (only && blob.empty()) { std::error_code ec; if (files && fs::remove(path, ec)) logf("shader file %s was damaged", hex(h).c_str()); return VK_NULL_HANDLE; }
    if (files && blob.empty()) {
        auto& I = inflight(); std::unique_lock<std::mutex> l(I.m);
        while (I.busy.count(h) && blob.empty()) { I.cv.wait(l, [&] { return !I.busy.count(h); }); l.unlock(); blob = readFile(dv, path); l.lock(); }
        if (blob.empty()) { I.busy.insert(h); mine = true; }
    }
    struct Done { bool on; uint64_t h; ~Done() { if (!on) return; auto& I = inflight(); { std::lock_guard<std::mutex> l(I.m); I.busy.erase(h); } I.cv.notify_all(); } } done{mine, h};
    if (!blob.empty()) { std::error_code ec; const auto t = fs::last_write_time(path, ec); if (!ec && fs::file_time_type::clock::now() - t > std::chrono::hours(24)) fs::last_write_time(path, fs::file_time_type::clock::now(), ec); } // in use: kept
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, blob.size(), blob.data()}; VkPipelineCache cache = VK_NULL_HANDLE; VkResult init = vkCreatePipelineCache(dv.dev, &ci, nullptr, &cache);
    if (init != VK_SUCCESS && !blob.empty()) {
        blob.clear(); ci.initialDataSize = 0; ci.pInitialData = nullptr;
        init = vkCreatePipelineCache(dv.dev, &ci, nullptr, &cache);
    }
    vkCheck(init, "vkCreatePipelineCache"); struct Cache { VkDevice dev; VkPipelineCache& c; ~Cache() { if (c) vkDestroyPipelineCache(dev, c, nullptr); } } owner{dv.dev, cache};
    const auto t0 = std::chrono::steady_clock::now(); VkPipeline p = VK_NULL_HANDLE; VkResult r = VK_PIPELINE_COMPILE_REQUIRED;
    if (!blob.empty() && dv.control && wrote().ask) {
        r = create(dv, d, cache, &p, VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
        if (r == VK_PIPELINE_COMPILE_REQUIRED) {
            bool own; { std::lock_guard<std::mutex> l(wrote().m); own = wrote().files.count(h); } if (own) { wrote().ask = false; logf("this driver does not take back the shader files it writes"); }
            else {
                std::error_code ec; fs::remove(path, ec); logf("the driver no longer takes the shader file %s", hex(h).c_str()); if (only) return VK_NULL_HANDLE;
                vkDestroyPipelineCache(dv.dev, cache, nullptr); cache = VK_NULL_HANDLE; blob.clear(); ci.initialDataSize = 0; ci.pInitialData = nullptr; VKC(vkCreatePipelineCache(dv.dev, &ci, nullptr, &cache));
            }
        }
    }
    if (cached) *cached = !blob.empty();
    const bool taken = r != VK_PIPELINE_COMPILE_REQUIRED; // asked, and the driver had it in the file
    if (!taken) r = create(dv, d, cache, &p, 0);
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r == VK_SUCCESS && files && blob.empty()) try {
        size_t n = 0; std::vector<char> b; if (vkGetPipelineCacheData(dv.dev, cache, &n, nullptr) == VK_SUCCESS && n > sizeof(VkPipelineCacheHeaderVersionOne)) { b.resize(n); if (vkGetPipelineCacheData(dv.dev, cache, &n, b.data()) == VK_SUCCESS && writeFile(path, b)) {
            gWritten += n + sizeof(FileHead); if (cached) *cached = true; std::lock_guard<std::mutex> l(wrote().m); wrote().files.insert(h);
        } }
    } catch (const std::exception&) { /* cache writes are optional */ }
    if (compiled) *compiled = blob.empty();
    if (t > 0.5 || std::getenv("TAMBORA_SHADER_LOG")) { std::string v; for (uint32_t x : d.values()) v += (v.empty() ? "" : ",") + std::to_string(x); logf("%s %s [%s] in %.2f s%s", blob.empty() ? (tBackground ? "compiled in the background" : "compiled") : "loaded", d.graphics ? (d.gfx.vert + "|" + d.gfx.frag).c_str() : d.shader.c_str(), v.c_str(), t, !blob.empty() && !taken && t > 0.5 ? " (the driver compiled it again)" : ""); }
    vkCheck(r, d.graphics ? d.gfx.vert.c_str() : d.shader.c_str()); return p;
}

// Store -------------------------------------------------------------------------------------------------------------------
struct ShaderStore::Shared {
    Device dv; std::mutex m; std::condition_variable cv; std::shared_ptr<std::atomic<uint64_t>> gen;
    struct Entry { PipeDesc d; uint64_t hash = 0; int state = 0; VkPipeline p = VK_NULL_HANDLE; int prio = 99; uint32_t group = 0; uint64_t order = 0; bool disk = false; }; // state 0 new, 1 queued, 2 running, 3 ready, 4 failed
    std::map<std::string, Entry> e; uint64_t order = 0; uint32_t threads = 0, running = 0, total = 0, done = 0, failed = 0, outside = 0; std::set<std::string> general, reported; int checking = -1; bool stop = false; std::vector<std::thread> pool; uint32_t general_ = 0, calm = 1, calm_ = 0; /* calm: threads for what no render waits for */ uint64_t diskBytes = 0, diskFiles = 0, writtenBefore = 0;
    Entry& at(const PipeDesc& d) { auto [it, fresh] = e.try_emplace(d.key()); if (fresh) { it->second.d = d; it->second.hash = d.hash(); } return it->second; }
    bool hasFile(Entry& x) { if (!x.disk && !dv.dir.empty()) { std::error_code ec; x.disk = fs::exists(fileOf(dv, x.hash), ec); } return x.disk; } // only a yes is kept: another context may write the file
    static void work(std::shared_ptr<Shared> s);
    static void tidy(std::shared_ptr<Shared> s, fs::path root, std::u8string u); std::thread keeper;
};

static uint64_t systemMemory() {
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof m; return GlobalMemoryStatusEx(&m) ? m.ullTotalPhys : 0;
#else
    const long n = sysconf(_SC_PHYS_PAGES), k = sysconf(_SC_PAGE_SIZE); return n > 0 && k > 0 ? uint64_t(n) * uint64_t(k) : 0;
#endif
}
static void lowerPriority() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, -15); // behind the host's threads, but not QOS_CLASS_UTILITY: Metal's compiler takes the class over and then needs 2.7 times as long
#else
    setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10); // Linux: per thread
#endif
}

void ShaderStore::Shared::work(std::shared_ptr<Shared> s) {
    lowerPriority(); tBackground = true; std::unique_lock<std::mutex> l(s->m);
    for (;;) {
        Entry* best = nullptr;
        auto pick = [&] { // the most urgent; general pipelines only when no render waits, and on at most half the threads
            best = nullptr; const bool general = generalMayStart() && s->general_ < std::max(1u, s->calm / 2), calm = s->calm_ < s->calm;
            for (auto& [k, x] : s->e) if (x.state == 1 && (general || x.prio < (int)Prio::GeneralFinal) && (calm || x.prio <= (int)Prio::Swap) && (!best || x.prio < best->prio || (x.prio == best->prio && x.order < best->order))) best = &x;
            return s->stop || best != nullptr; };
        while (!pick()) s->cv.wait_for(l, std::chrono::milliseconds(500));
        if (s->stop) break;
        const bool gen = best->prio >= (int)Prio::GeneralFinal; s->general_ += gen; const bool slow = best->prio > (int)Prio::Swap; s->calm_ += slow;
        best->state = 2; s->running++; const PipeDesc& d = best->d; const uint64_t h = best->hash; const bool keep = best->prio < (int)Prio::Edit || s->dv.dir.empty(); l.unlock();
        VkPipeline p = VK_NULL_HANDLE; bool ok = true, cached = false; gRunning++;
        if (gExiting) ok = false; // the process is ending: start nothing
        else try { p = build(s->dv, d, h, nullptr, &cached); } catch (...) { ok = false; }
        gRunning--; guardExit(); if (!gen && best->prio <= (int)Prio::Swap) gQuietFrom = std::max(gQuietFrom.load(), nowMs() + 5000);
        l.lock(); s->running--; s->general_ -= gen; s->calm_ -= slow; s->done++; Entry& x = *best; // std::map entries are never erased
        if (s->stop) { if (p) vkDestroyPipeline(s->dv.dev, p, nullptr); x.state = 4; }
        else if (ok && !keep) { vkDestroyPipeline(s->dv.dev, p, nullptr); x.state = 0; x.disk = cached; if (!cached) s->failed++; } // preparation: the file is what counts, a render loads it in milliseconds
        else { x.state = ok ? 3 : 4; x.p = p; x.disk = cached; if (!ok) s->failed++; s->gen->fetch_add(1); }
        s->cv.notify_all();
    }
}

// On a thread of its own: a folder of some thousand files takes 0.15 s, and nobody who renders has to wait for it
void ShaderStore::Shared::tidy(std::shared_ptr<Shared> s, fs::path root, std::u8string u) {
    lowerPriority(); const fs::path dir = s->dv.dir; uint64_t bytes = 0, files = 0; std::error_code ec;
    // Housekeeping: old files and temporary files of crashed writers, also in the folders of earlier versions (half of the ID in the name). The single file of earlier versions (pipelines_*.bin) is left alone:
    // an older Tambora may still use it, and reading it does not change its date
    const auto now = fs::file_time_type::clock::now(); auto old = [&](const fs::path& p, std::chrono::hours age) { std::error_code e2; const auto t = fs::last_write_time(p, e2); return !e2 && now - t > age; };
    struct Kept { fs::file_time_type used; uint64_t size; fs::path path; }; std::vector<Kept> kept; uint64_t total = 0;
    for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->is_symlink(ec)) continue;
        const fs::path p = it->path(); const bool tmp = p.extension() == ".tmp";
        const auto name = p.filename().u8string(), in = p.parent_path().filename().u8string();
        if (p.parent_path().parent_path() != root || (in.size() != u.size() && in.size() + 16 != u.size()) || in.find_first_not_of(u8"0123456789abcdef_") != in.npos ||
            name.size() < 20 || name.substr(0, 16).find_first_not_of(u8"0123456789abcdef") != name.npos ||
            (name.substr(16, 4) != u8".bin" && name.substr(16, 4) != u8".spv") || (tmp ? name[20] != '.' : name.size() != 20)) continue; // .spv: shaders made at run time
        if (tmp ? old(p, std::chrono::hours(24)) : old(p, std::chrono::hours(24 * 14))) { std::error_code e2; fs::remove(p, e2); continue; }
        if (tmp) continue; std::error_code e2; const uint64_t size = it->file_size(e2); if (e2) continue;
        if (p.parent_path() == dir) { bytes += size; files++; }
        total += size; kept.push_back({fs::last_write_time(p, e2), size, p});
    }
    // Every new version and every changed material adds files. Above the limit the ones not used for the longest time go, down to three quarters of it. A file another Blender wanted is compiled again
    uint64_t most = 4096; if (const char* m = std::getenv("TAMBORA_SHADER_CACHE_MB")) most = std::strtoull(m, nullptr, 10);
    if (most <<= 20; total > most) {
        std::sort(kept.begin(), kept.end(), [](const Kept& a, const Kept& b) { return a.used < b.used; });
        for (const Kept& k : kept) {
            if (total <= most / 4 * 3) break; std::error_code e2; if (!fs::remove(k.path, e2)) continue;
            total -= k.size; if (k.path.parent_path() == dir) { bytes -= k.size; files--; }
        }
    }
    std::lock_guard<std::mutex> l(s->m); s->diskBytes = bytes; s->diskFiles = files;
}

ShaderStore::ShaderStore(Gpu& g, const std::string& cacheDir) : s_(std::make_shared<Shared>()), gen_(std::make_shared<std::atomic<uint64_t>>(0)) {
    guardExit(); s_->writtenBefore = gWritten + gSpvWritten; s_->gen = gen_; auto& dv = s_->dv; dv.dev = g.dev; dv.layout = g.pipeLayout; dv.vendor = g.props.vendorID; dv.device = g.props.deviceID; std::memcpy(dv.uuid, g.props.pipelineCacheUUID, VK_UUID_SIZE); dv.named = g.validated(); dv.control = g.caps.cacheControl; dv.freeze = g.caps.recordsAgain && !std::getenv("TAMBORA_NO_FREEZE");
    unsigned hw = std::thread::hardware_concurrency(); s_->calm = std::clamp(hw / 8, 1u, 4u); s_->threads = std::clamp(std::min(hw / 2, uint32_t(systemMemory() >> 31)), std::max(s_->calm, 2u), 12u); /* a compile takes up to ~0.5 GB: a quarter of the memory at most */ if (const char* t = std::getenv("TAMBORA_SHADER_THREADS")) s_->threads = std::clamp((unsigned)std::atoi(t), 1u, 32u), s_->calm = std::min(s_->calm, s_->threads);
    if (cacheDir.empty()) return;
    char id[96]; std::snprintf(id, sizeof id, "%08x_%08x_%08x_", g.props.vendorID, g.props.deviceID, g.props.driverVersion); std::string u = id; for (int i = 0; i < 16; i++) { /* all of it: the second half is another one for Blender with a window than for one without, and each refuses the files of the other */ std::snprintf(id, sizeof id, "%02x", g.props.pipelineCacheUUID[i]); u += id; }
    const fs::path root = u8(cacheDir) / "shaders"; dv.dir = root / u; std::error_code ec; fs::create_directories(dv.dir, ec); if (ec) { dv.dir.clear(); return; }
    const std::u8string name(u.begin(), u.end()); try { s_->keeper = std::thread(Shared::tidy, s_, root, name); } catch (const std::system_error&) { Shared::tidy(s_, root, name); }
}

uint32_t ShaderStore::threads() const { return s_->threads; }
bool ShaderStore::running(const PipeDesc& d) { std::lock_guard<std::mutex> l(s_->m); return s_->at(d).state == 2; }
bool ShaderStore::onDisk(const PipeDesc& d) { std::lock_guard<std::mutex> l(s_->m); auto& x = s_->at(d); return x.state == 3 || s_->hasFile(x); }

VkPipeline ShaderStore::get(const PipeDesc& d) {
    std::optional<Foreground> fg; // a render waits for a compile or a file
    auto& s = *s_; std::unique_lock<std::mutex> l(s.m); Shared::Entry* x = &s.at(d); const std::string key = d.key();
    for (;;) {
        if (x->state == 3) return x->p;
        if (!patient && !tBackground && x->state != 4) { l.unlock(); queue({d}, Prio::Wait); throw Error(Err::NotReady, "shader " + key + " is still being compiled"); }
        if (!fg && !tBackground) fg.emplace();
        if (x->state != 2) break;
        s.cv.wait(l); x = &s.e[key]; // a worker compiles it
    }
    const bool counted = x->state == 1; x->state = 2; const uint64_t h = x->hash; l.unlock();
    VkPipeline p = VK_NULL_HANDLE; bool fresh = false; try { p = build(s.dv, d, h, &fresh); if (fresh) gWaited++; } catch (...) { l.lock(); x = &s.e[key]; x->state = 4; if (counted) { s.done++; s.failed++; } s.cv.notify_all(); throw; }
    l.lock(); x = &s.e[key]; x->state = 3; x->p = p; x->disk = !s.dv.dir.empty(); if (counted) s.done++; s.gen->fetch_add(1); s.cv.notify_all(); return p;
}

bool ShaderStore::failed(const PipeDesc& d) { std::lock_guard<std::mutex> l(s_->m); return s_->at(d).state == 4; }
VkPipeline ShaderStore::load(const PipeDesc& d) { // a file may be gone (another Blender clears the cache), damaged or refused by the driver: then the compile is still to do, and not here
    auto& s = *s_; std::unique_lock<std::mutex> l(s.m); auto& x = s.at(d); if (x.state == 3) return x.p; // (std::map entries are never erased)
    if (x.state == 2 || !s.hasFile(x)) return VK_NULL_HANDLE; const int was = x.state; x.state = 2; l.unlock();
    VkPipeline p = VK_NULL_HANDLE; { std::optional<Foreground> fg; if (!tBackground) fg.emplace(); try { p = build(s.dv, d, x.hash, nullptr, nullptr, true); } catch (...) {} }
    l.lock(); x.state = p ? 3 : was; x.disk = p != VK_NULL_HANDLE; if (p) { x.p = p; if (was == 1) s.done++; s.gen->fetch_add(1); } s.cv.notify_all(); return p;
}

static bool standIns() { static const bool on = [] { const char* e = std::getenv("TAMBORA_STAND_INS"); return !e || *e != '0'; }(); return on; } // tests that compare pictures: 0
bool ShaderStore::here(const PipeDesc& d) {
    std::lock_guard<std::mutex> l(s_->m); auto& x = s_->at(d); if (x.state == 3) return true; if (!standIns() || s_->hasFile(x)) return false;
    const auto& levels = generalLevels(d.values().size()); return std::any_of(levels.begin(), levels.end(), [&](const auto& lv) { return covers(lv, d.values()) && s_->at(d.with(lv)).state == 3; });
}
void ShaderStore::fetch(std::vector<PipeDesc> v) {
    if (standIns()) for (auto& d : v) if (!onDisk(d)) for (const auto& lv : generalLevels(d.values().size())) if (covers(lv, d.values()) && lv != d.values() && onDisk(d.with(lv))) { queue({d}, Prio::Swap); d = d.with(lv); break; }
    queue(v, Prio::Wait);
}
VkPipeline ShaderStore::ready(const PipeDesc& d, bool* standIn) {
    check(d); if (standIn) *standIn = false; if (VkPipeline p = load(d)) return p;
    if (!standIns()) return VK_NULL_HANDLE;
    for (const auto& lv : generalLevels(d.values().size())) {
        if (!covers(lv, d.values()) || lv == d.values()) continue;
        if (VkPipeline p = load(d.with(lv))) { queue({d}, Prio::Swap); if (standIn) *standIn = true; return p; }
    }
    return VK_NULL_HANDLE;
}
VkPipeline ShaderStore::pick(const PipeDesc& d, bool* standIn) { if (VkPipeline p = ready(d, standIn)) return p; return get(d); }

void ShaderStore::queue(const std::vector<PipeDesc>& v, Prio p, uint32_t group) {
    auto& s = *s_; std::lock_guard<std::mutex> l(s.m); if (s.stop) return;
    if (p <= Prio::Swap && !v.empty()) gQuietFrom = std::max(gQuietFrom.load(), nowMs() + 5000); // a render or viewport asked: the general set waits
    if (s.running == 0 && std::none_of(s.e.begin(), s.e.end(), [](auto& x) { return x.second.state == 1; })) s.total = s.done = s.failed = 0; // a new batch for the status line
    std::set<std::string> keep; for (auto& d : v) keep.insert(d.key());
    if (group) for (auto& [k, x] : s.e) if (x.state == 1 && x.group == group && !keep.count(k)) { x.state = 0; s.total--; } // a later edit made it useless
    for (auto& d : v) {
        auto& x = s.at(d); if (x.state == 3 || x.state == 2 || (p >= Prio::Edit && s.hasFile(x))) continue; // prepared already
        if (x.state == 1) { if ((int)p < x.prio) x.prio = (int)p; if (group) x.group = group; continue; }
        x.state = 1; x.prio = (int)p; x.group = group; x.order = s.order++; s.total++;
    }
    if (s.total == s.done) return;
    while (s.pool.size() < s.threads) {
        try { s.pool.emplace_back(Shared::work, s_); }
        catch (const std::system_error&) {
            // If no worker could start, get() will compile on demand.
            if (s.pool.empty()) for (auto& [k, x] : s.e) if (x.state == 1) { x.state = 0; s.done++; s.failed++; }
            break;
        }
    }
    s.cv.notify_all();
}

void ShaderStore::check(const PipeDesc& d) {
    auto& s = *s_; std::lock_guard<std::mutex> l(s.m);
    if (s.checking < 0) { const char* e = std::getenv("TAMBORA_SHADER_CHECK"); s.checking = e && *e && *e != '0' && generalSet; if (s.checking) for (auto& g : generalSet()) s.general.insert(g.key()); }
    if (!s.checking) return;
    PipeDesc g = d; for (const auto& lv : generalLevels(d.values().size())) if (covers(lv, d.values())) { g = d.with(lv); break; }
    if (!s.general.count(g.key()) && s.reported.insert(g.key()).second) { s.outside++; gOutside++; logf("pipeline outside the general set: %s", d.key().c_str()); }
}

ShaderStore::Status ShaderStore::status() {
    auto& s = *s_; std::lock_guard<std::mutex> l(s.m); Status st{s.total, s.done, 0, s.running, s.failed, gOutside.load(), gWaited.load(), s.diskBytes + gWritten.load() + gSpvWritten.load() - s.writtenBefore, s.diskFiles};
    for (auto& [k, x] : s.e) st.queued += x.state == 1; return st;
}

uint32_t ShaderStore::stop() { auto& s = *s_; uint32_t n; { std::lock_guard<std::mutex> l(s.m); s.stop = true; n = s.running; } s.cv.notify_all(); return n; }

ShaderStore::~ShaderStore() {
    auto& s = *s_;
    // Drop queued work. A driver compile already in flight cannot be cancelled,
    // and neither the device nor the host library can be unloaded under it.
    { std::lock_guard<std::mutex> lock(s.m); s.stop = true; }
    s.cv.notify_all();
    for (auto& worker : s.pool) worker.join();
    if (s.keeper.joinable()) s.keeper.join();
    for (auto& [k, x] : s.e) if (x.p) vkDestroyPipeline(s.dv.dev, x.p, nullptr);
}

VkPipeline ShaderStore::make(const PipeDesc& d) { return build(s_->dv, d, d.hash()); }
VkPipeline buildPipeline(Gpu& g, const PipeDesc& d) { if (g.shaders) return g.shaders->make(d); Device dv{g.dev, g.pipeLayout, {}, 0, 0, {}}; return build(dv, d, 0); }
} // namespace tb
