// Open Image Denoise 3 (Apache-2.0, Copyright Intel Corporation; the Vulkan backend is ours, docs/THIRD_PARTY.md): denoises and upscales in one step, on this very device and in our own command buffers.
// It remembers its last picture, so it takes the place of NRD, the antialiasing and FSR together. Loaded at run time beside the version 2 that Blender brings: other file names, symbols kept apart.
#include "render/denoiser.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include "core/win_paths.h"
#else
#include <dlfcn.h>
#endif
namespace tb {
namespace {
enum { FMT_FLOAT = 1, FMT_HALF = 257, FMT_HALF3_ALIGNED = 261 };
struct Api {
    void* lib = nullptr; std::string error, folder; // folder: where the library lies, with the separator
    bool (*IsVulkanDeviceSupported)(VkInstance, VkPhysicalDevice); void* (*NewVulkanDevice)(VkInstance, VkPhysicalDevice, VkDevice, VkQueue, uint32_t); void (*ReleaseDevice)(void*); void (*CommitDevice)(void*); void (*SetDeviceBool)(void*, const char*, bool); int (*GetDeviceInt)(void*, const char*); int (*GetDeviceError)(void*, const char**);
    void* (*NewSharedBufferFromVulkan)(void*, VkBuffer, size_t); void (*ReleaseBuffer)(void*); void* (*NewFilter)(void*, const char*); void (*ReleaseFilter)(void*); void (*SetFilterImage)(void*, const char*, void*, int, size_t, size_t, size_t, size_t, size_t);
    void (*SetSharedFilterData)(void*, const char*, void*, size_t); void (*SetFilterBool)(void*, const char*, bool); void (*SetFilterFloat2)(void*, const char*, float, float); void (*CommitFilter)(void*); void (*ExecuteVulkanFilterAsync)(void*, VkCommandBuffer);
    uint64_t (*GetVulkanFilterHistoryHidden)(void*, size_t*, size_t*) = nullptr; // may be missing
};
Api load() { // TAMBORA_OIDN3: file to use ; otherwise oidn3/ beside our own library
    Api a; std::string path;
#ifdef _WIN32
    path = win::environment(L"TAMBORA_OIDN3"); if (path.empty()) path = win::moduleDirectory() + "oidn3\\OpenImageDenoise3.dll";
    void* l = (void*)LoadLibraryExW(win::wide(path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); auto sym = [&](const char* n) { return (void*)GetProcAddress((HMODULE)l, n); };
#else
    if (const char* e = std::getenv("TAMBORA_OIDN3")) path = e;
    else { Dl_info i{}; if (dladdr((void*)&load, &i) && i.dli_fname) { path = i.dli_fname; path = path.substr(0, path.find_last_of('/') + 1); } path += "oidn3/libOpenImageDenoise3.so"; }
    void* l = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND); auto sym = [&](const char* n) { return dlsym(l, n); };
#endif
    if (!l) { a.error = "no Open Image Denoise 3 at " + path; return a; }
    a.folder = path.substr(0, path.find_last_of("/\\") + 1);
    bool ok = true; auto get = [&](auto& f, const char* n) { f = (std::remove_reference_t<decltype(f)>)sym(n); ok &= f != nullptr; };
#define G(x) get(a.x, "oidn" #x)
    G(IsVulkanDeviceSupported); G(NewVulkanDevice); G(ReleaseDevice); G(CommitDevice); G(SetDeviceBool); G(GetDeviceInt); G(GetDeviceError); G(NewSharedBufferFromVulkan); G(ReleaseBuffer); G(NewFilter); G(ReleaseFilter); G(SetFilterImage); G(SetSharedFilterData); G(SetFilterBool); G(SetFilterFloat2); G(CommitFilter); G(ExecuteVulkanFilterAsync);
#undef G
    a.GetVulkanFilterHistoryHidden = (decltype(a.GetVulkanFilterHistoryHidden))sym("oidnGetVulkanFilterHistoryHidden"); if (ok) a.lib = l; else a.error = path + " is not Open Image Denoise 3 with Vulkan"; return a;
}
const Api& api() { static const Api a = load(); return a; }
std::vector<char> read(const std::string& path) {
#ifdef _WIN32
    std::ifstream f(win::wide(path).c_str(), std::ios::binary);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    return {std::istreambuf_iterator<char>(f), {}};
}
std::string setting(const char* name) {
#ifdef _WIN32
    return win::environment(std::wstring(name, name + std::strlen(name)).c_str());
#else
    const char* e = std::getenv(name); return e ? e : "";
#endif
}
// The networks of the filter with memory ; empty: the one in the library. Kept until the program ends, the filter reads them in place.
// The 3D view (fast) takes C5d, the pruned one: 40 % less time for the filter. Saved animations take the one trained with 8 to 32 samples a pixel, which is told how many each pixel has (film_oidn3.comp). Both lie beside the library.
// For measurements: TAMBORA_OIDN3_WEIGHTS, a file for all or "full", and TAMBORA_OIDN3_FILM, the same for saved animations with 8 to 32 samples
std::vector<char> network(const std::string& own, const char* name, const char* without) {
    if (own == "full") return {}; const std::string p = own.empty() ? api().folder + name : own; auto v = read(p);
    if (v.empty() && !own.empty()) throw Error(Err::Generic, "cannot read the denoiser weights " + p);
    if (v.empty()) logf("denoiser: no %s, %s", p.c_str(), without); else logf("denoiser: weights from %s, %zu bytes", p.c_str(), v.size());
    return v;
}
const std::string& forAll() { static const std::string s = setting("TAMBORA_OIDN3_WEIGHTS"); return s; }
const std::vector<char>& filmWeights() { static const std::vector<char> d = network(setting("TAMBORA_OIDN3_FILM"), "oidn3_film_spp.tza", "animations take the full network"); return d; }
const std::vector<char>& weights(bool fast, bool counts) {
    static const std::vector<char> none; if (counts) return filmWeights(); if (forAll().empty() && !fast) return none;
    static const std::vector<char> d = network(forAll(), "oidn3_game_c5d.tza", "the 3D view takes the full network"); return d;
}
} // namespace
// It has learned from the pictures of the network for animations: with another one (TAMBORA_OIDN3_FILM) it stays away. TAMBORA_IGNIS: another file, or "none"
const std::string& ignisFile() { static const std::string s = [] { const std::string own = setting("TAMBORA_IGNIS"); return own == "none" || !oidn3Counts() ? std::string() : !own.empty() ? own : setting("TAMBORA_OIDN3_FILM").empty() ? api().folder + "ignis.bin" : std::string(); }(); return s; }
bool oidn3Counts() { return api().error.empty() && forAll().empty() && !filmWeights().empty(); }

struct Oidn3Impl final : Oidn3 {
    Gpu& g; void *dev = nullptr, *filter = nullptr, *shared[2] = {}; bool fresh = true;
    Oidn3Impl(Gpu& g_, bool fast_) : g(g_) { fast = fast_; }
    void open(VkQueue q) { // q: for its uploads ; what it denoises goes into our command buffers
        const Api& A = api(); if (!A.IsVulkanDeviceSupported(g.inst, g.phys)) throw Error(Err::Generic, "Open Image Denoise 3 does not run on this graphics card");
        dev = A.NewVulkanDevice(g.inst, g.phys, g.dev, q, g.qfam); if (!dev) check();
        try { A.SetDeviceBool(dev, "vulkanIntegerDotProduct", g.caps.dotProduct); A.SetDeviceBool(dev, "vulkanCooperativeMatrix", g.caps.coopMatrix); A.SetDeviceBool(dev, "vulkanStorageImageWriteWithoutFormat", g.caps.writeWithoutFormat);
            static const char* e = std::getenv("TAMBORA_OIDN3_FP16"); const bool half = g.caps.float16 && !(e && *e == '0'); // 0: not for the first layers. With it they are faster, and the picture is as good but not the same to the bit
            A.SetDeviceBool(dev, "vulkanShaderFloat16", g.caps.float16); A.SetDeviceBool(dev, "vulkanFloat16Input", half); if (fast && half && g.caps.coopMatrix) A.SetDeviceBool(dev, "vulkanFastMode", true); /* rounded arithmetic, 8 bits for what it hands to the next frame: 5 % faster */ A.CommitDevice(dev); check(); } catch (...) { A.ReleaseDevice(dev); dev = nullptr; throw; }
        const int v = A.GetDeviceInt(dev, "version"); logf("denoiser: Open Image Denoise %d.%d.%d on Vulkan%s (%s)", v / 10000, v / 100 % 100, v % 100, fast ? ", fast" : "", g.caps.coopMatrixFast ? "cooperative matrices" : g.caps.dotProduct ? "dot products" : "plain");
    }
    ~Oidn3Impl() override { drop(); if (dev) api().ReleaseDevice(dev); }
    void check() const { const char* m = nullptr; if (const int k = api().GetDeviceError(dev, &m)) throw Error(k == 4 /* OIDN_ERROR_OUT_OF_MEMORY */ ? Err::OutOfMemory : Err::Generic, std::string("Open Image Denoise 3: ") + (m ? m : "error")); }
    void drop() { const Api& A = api(); if (filter) A.ReleaseFilter(filter); filter = nullptr; for (auto& b : shared) { if (b) A.ReleaseBuffer(b); b = nullptr; } g.destroy(in); g.destroy(out); w = h = W = H = 0; }
    void allocate(uint32_t w_, uint32_t h_, uint32_t W_, uint32_t H_) { const size_t n = size_t(w_) * h_, N = size_t(W_) * H_; drop(); try { in = g.buffer(n * 44, "denoiser: noisy picture and guides"); out = g.buffer(N * 8, "denoiser: clean picture"); } catch (...) { drop(); throw; } w = w_; h = h_; W = W_; H = H_; }
    void commit() {
        const Api& A = api(); const size_t n = size_t(w) * h; shared[0] = A.NewSharedBufferFromVulkan(dev, in.buf, in.size); shared[1] = A.NewSharedBufferFromVulkan(dev, out.buf, out.size); check();
        filter = A.NewFilter(dev, "RTViewportTemporalDenoiseUpscale"); check(); if (auto& v = weights(fast, counts); !v.empty()) { A.SetSharedFilterData(filter, "weights", const_cast<char*>(v.data()), v.size()); check(); A.SetFilterBool(filter, "constantWeights", true); const char* m; A.GetDeviceError(dev, &m); /* else every new size prepares them again: 35 ms. Other builds of the library do not know it: no harm */ } const int H3 = FMT_HALF3_ALIGNED;
        auto image = [&](const char* name, int f, size_t at, size_t step) { A.SetFilterImage(filter, name, shared[0], f, w, h, at, step, step * w); };
        image("color", H3, 0, 8); image("diffuseAlbedo", H3, 8 * n, 8); image("specularAlbedo", H3, 16 * n, 8); image("normal", H3, 24 * n, 8); image("roughness", FMT_HALF, 24 * n + 6, 8); image("motion", H3, 32 * n, 8); image("depth", FMT_FLOAT, 40 * n, 4);
        A.SetFilterImage(filter, "output", shared[1], H3, W, H, 0, 8, 8ull * W); check(); A.CommitFilter(filter); check(); fresh = true;
    }
    void resize(uint32_t w_, uint32_t h_, uint32_t W_, uint32_t H_) override {
        if (w == w_ && h == h_ && W == W_ && H == H_) return; allocate(w_, h_, W_, H_); try { commit(); } catch (...) { drop(); throw; }
    }
    void record(VkCommandBuffer c, float jx, float jy, bool restart) override {
        const Api& A = api(); A.SetFilterFloat2(filter, "jitterOffset", jx, jy); if (restart || fresh) A.SetFilterBool(filter, "resetHistory", true); fresh = false;
        A.CommitFilter(filter); A.ExecuteVulkanFilterAsync(filter, c); check();
    }
    uint64_t kept(uint32_t& step) override { step = 0; const Api& A = api(); if (!A.GetVulkanFilterHistoryHidden) return 0; size_t at = 0, row = 0; const uint64_t a = A.GetVulkanFilterHistoryHidden(filter, &at, &row); check(); step = uint32_t(row / 8); return a ? a + at : 0; }
};
uint32_t oidn3Speed(Gpu& g) { static std::mutex m; static VkPhysicalDevice asked = VK_NULL_HANDLE; static bool runs = false; const Api& A = api(); std::lock_guard l(m); if (A.lib && asked != g.phys) { runs = A.IsVulkanDeviceSupported(g.inst, g.phys); asked = g.phys; } return !A.lib || !runs ? 0 : g.caps.coopMatrixFast ? 2 : 1; }
std::unique_ptr<Oidn3> makeOidn3(Gpu& g, bool fast, std::string& why, bool counts) { why = api().error; if (!why.empty()) return nullptr; try { GpuTurn turn; auto o = std::make_unique<Oidn3Impl>(g, fast); o->counts = counts; o->open(g.queue); return o; } catch (const Error& e) { why = e.what(); return nullptr; } }
std::future<Oidn3Start> startOidn3(Gpu& g, bool fast, uint32_t w, uint32_t h, uint32_t W, uint32_t H) {
    std::shared_ptr<Oidn3Impl*> o(new Oidn3Impl*(nullptr), [](Oidn3Impl** p) { delete *p; delete p; }); // a task must be copyable
    try { *o = new Oidn3Impl(g, fast); (*o)->allocate(w, h, W, H); } catch (const Error& e) { std::promise<Oidn3Start> p; p.set_value({nullptr, e.what(), e.code == Err::OutOfMemory}); return p.get_future(); } // memory is counted on the thread of the renderer
    return std::async(std::launch::async, [o, &g]() -> Oidn3Start { try { if (!api().lib) return {nullptr, api().error}; (*o)->open(g.sideQueue); (*o)->commit(); std::unique_ptr<Oidn3> made(*o); *o = nullptr; return {std::move(made), ""}; } catch (const Error& e) { return {nullptr, e.what(), e.code == Err::OutOfMemory}; } catch (const std::exception& e) { return {nullptr, e.what()}; } });
}
} // namespace tb
