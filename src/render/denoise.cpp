// The few Open Image Denoise 2.x entry points we use are declared here, so building needs no SDK. API: Apache-2.0, Copyright 2018 Intel Corporation.
#include "render/denoise.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include "core/win_paths.h"
#else
#include <dlfcn.h>
#endif
namespace tb {
namespace {
enum { DEV_CPU = 1, DEV_METAL = 5, FMT_FLOAT3 = 3, QUALITY_BALANCED = 5, QUALITY_HIGH = 6, ERR_OOM = 4, MEMORY_OPAQUE_FD = 1, MEMORY_OPAQUE_WIN32 = 4 };
#ifdef _WIN32
constexpr int MEMORY_KIND = MEMORY_OPAQUE_WIN32;
#else
constexpr int MEMORY_KIND = MEMORY_OPAQUE_FD;
#endif
struct Api {
    void* lib = nullptr; std::string path;
    void* (*NewDevice)(int); void* (*NewDeviceByUUID)(const void*); void (*ReleaseDevice)(void*); void (*CommitDevice)(void*); void (*SetDeviceBool)(void*, const char*, bool); int (*GetDeviceInt)(void*, const char*); int (*GetDeviceError)(void*, const char**);
    void* (*NewBuffer)(void*, size_t); void* (*NewSharedBufferFromFD)(void*, int, int, size_t); void* (*NewSharedBufferFromWin32Handle)(void*, int, void*, const void*, size_t); void (*ReleaseBuffer)(void*); void (*ReadBuffer)(void*, size_t, size_t, void*); void (*WriteBuffer)(void*, size_t, size_t, const void*);
    void* (*NewFilter)(void*, const char*); void (*ReleaseFilter)(void*); void (*SetFilterImage)(void*, const char*, void*, int, size_t, size_t, size_t, size_t, size_t); void (*SetFilterBool)(void*, const char*, bool); void (*SetFilterInt)(void*, const char*, int); void (*CommitFilter)(void*); void (*ExecuteFilter)(void*);
} A;
#ifdef _WIN32
const char *kLib = "OpenImageDenoise.dll", *kSep = "\\";
void* openLib(const std::string& p) { return (void*)LoadLibraryExW(win::wide(p).c_str(), nullptr, p.find_first_of("/\\") == std::string::npos ? 0 : LOAD_WITH_ALTERED_SEARCH_PATH); }
void* sym(void* l, const char* n) { return (void*)GetProcAddress((HMODULE)l, n); }
std::string ownDir() { std::string d = win::moduleDirectory(); if (d.empty()) return "."; d.pop_back(); return d; }
#else
#ifdef __APPLE__
const char *kLib = "libOpenImageDenoise.dylib", *kSep = "/";
#define RTLD_DEEPBIND 0 // every library keeps to its own symbols here (two-level namespace)
#else
const char *kLib = "libOpenImageDenoise.so.2", *kSep = "/";
#endif
// DEEPBIND: Blender has its own copy of the library loaded; ours must not resolve into it
void* openLib(const std::string& p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL | (p.find('/') == std::string::npos ? 0 : RTLD_DEEPBIND)); }
void* sym(void* l, const char* n) { return dlsym(l, n); }
std::string ownDir() { Dl_info i; if (!dladdr((void*)&ownDir, &i) || !i.dli_fname) return "."; std::string s = i.dli_fname; const size_t k = s.rfind('/'); return k == std::string::npos ? "." : s.substr(0, k); }
#endif
// TAMBORA_OIDN: folder or file to use instead of the usual places ("none" switches it off). Otherwise: beside our own library, then whatever the host application has.
bool load(std::string& why) {
    if (A.lib) return true; std::vector<std::string> at; void* loaded = nullptr;
#ifdef _WIN32
    const std::string overridePath = win::environment(L"TAMBORA_OIDN"); const char* e = overridePath.c_str();
#else
    const char* e = std::getenv("TAMBORA_OIDN");
#endif
    // A copy that the process has loaded already (Blender's) wins. Linux: two versions side by side share their static data (unique symbols), and the devices of the second one end up in the first.
    // Windows: the second one would get the first one's OpenImageDenoise_core.dll, because the loader reuses a loaded module with the same file name.
    if (!(e && !std::strcmp(e, "none")))
#ifdef _WIN32
        GetModuleHandleExA(0, kLib, (HMODULE*)&loaded);
#else
        loaded = dlopen(kLib, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
#endif
    if (e && *e) { const std::string p = e; if (p.find(".so") != std::string::npos || p.find(".dll") != std::string::npos || p.find(".dylib") != std::string::npos) at = {p}; else for (const char* d : {"", "lib", "bin"}) at.push_back(p + kSep + d + (*d ? kSep : "") + kLib); }
    else { const std::string d = ownDir() + kSep; at = {d + kLib, d + "oidn" + kSep + "lib" + kSep + kLib, kLib}; } // the Linux release finds its parts through $ORIGIN/../lib, so its folder must be called lib
    if (loaded) { A.lib = loaded; A.path = std::string(kLib) + ", already loaded"; } else for (auto& p : at) if ((A.lib = openLib(p))) { A.path = p; break; }
    if (!A.lib) { why = std::string("Open Image Denoise was not found (") + (e && *e ? "TAMBORA_OIDN=" + std::string(e) : std::string("no ") + kLib + " in the add-on's lib folder") + ")"; return false; }
    bool ok = true; auto get = [&](auto& f, const char* n) { f = (std::remove_reference_t<decltype(f)>)sym(A.lib, n); ok &= f != nullptr; };
#define G(x) get(A.x, "oidn" #x)
    G(NewDevice); G(NewDeviceByUUID); G(ReleaseDevice); G(CommitDevice); G(SetDeviceBool); G(GetDeviceInt); G(GetDeviceError); G(NewBuffer); G(NewSharedBufferFromFD); G(NewSharedBufferFromWin32Handle); G(ReleaseBuffer); G(ReadBuffer); G(WriteBuffer); G(NewFilter); G(ReleaseFilter); G(SetFilterImage); G(SetFilterBool); G(SetFilterInt); G(CommitFilter); G(ExecuteFilter);
#undef G
    if (!ok) { why = "Open Image Denoise at " + A.path + " is too old: version 2 is needed"; A.lib = nullptr; return false; } return true;
}
} // namespace

void Denoiser::close() { if (dev_) A.ReleaseDevice(dev_); dev_ = nullptr; }
Denoiser::~Denoiser() { close(); }
bool Denoiser::open(bool cpu) {
    if (dev_ && cpu_ == cpu) return true; close(); const char* m = nullptr; A.GetDeviceError(nullptr, &m); // forget old errors
#ifdef __APPLE__
    dev_ = A.NewDevice(cpu ? DEV_CPU : DEV_METAL); // Metal devices have no UUID to compare, and Apple silicon has one graphics card
#else
    dev_ = cpu ? A.NewDevice(DEV_CPU) : A.NewDeviceByUUID(g_.uuid);
#endif
    if (!dev_) { A.GetDeviceError(nullptr, &m); error_ = m ? m : "no device"; return false; }
    if (cpu) A.SetDeviceBool(dev_, "setAffinity", false); // the threads belong to the host application
    A.CommitDevice(dev_); if (A.GetDeviceError(dev_, &m)) { error_ = m ? m : "device error"; close(); return false; }
    static const char* kind[] = {"?", "CPU", "SYCL", "CUDA", "HIP", "Metal"}; const int t = A.GetDeviceInt(dev_, "type"), v = A.GetDeviceInt(dev_, "version"); cpu_ = cpu;
    name_ = std::string(kind[t > 0 && t < 6 ? t : 0]) + " " + std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100); logf("denoiser: Open Image Denoise %s (%s)", name_.c_str(), A.path.c_str()); return true;
}
bool Denoiser::available(std::string* why) { if (!load(error_)) { if (why) *why = error_; return false; } return true; }

bool Denoiser::run(uint32_t w, uint32_t h, std::vector<float>& rgba, const std::vector<float>& albedo, const std::vector<float>& normal, bool fast, std::string& why, std::string* slow) {
    if (!available(&why)) return false; const char* want = std::getenv("TAMBORA_OIDN_DEVICE"); const bool cpuOnly = want && !std::strcmp(want, "cpu");
    if (!cpuOnly && open(false)) { if (filter(w, h, &rgba, &albedo, &normal, nullptr, fast, why)) return true; logf("denoiser: GPU failed (%s), using the CPU", why.c_str()); if (slow) *slow = why; close(); }
    if (!open(true)) { why = "Open Image Denoise: " + error_; return false; }
    return filter(w, h, &rgba, &albedo, &normal, nullptr, fast, why);
}

bool Denoiser::runShared(uint32_t w, uint32_t h, Gpu::Exported& m, bool fast, std::string& why) { return open(false) && filter(w, h, nullptr, nullptr, nullptr, &m, fast, why); }
bool Denoiser::sharing() { const char* want = std::getenv("TAMBORA_OIDN_DEVICE"); return g_.caps.exportMemory && !(want && !std::strcmp(want, "cpu")) && available() && open(false) && (A.GetDeviceInt(dev_, "externalMemoryTypes") & MEMORY_KIND); }

bool Denoiser::filter(uint32_t w, uint32_t h, std::vector<float>* rgba, const std::vector<float>* albedo, const std::vector<float>* normal, Gpu::Exported* shared, bool fast, std::string& why) {
    const size_t n = (size_t)w * h * 16; void *buf[4] = {}, *f[3] = {}; const char* m = nullptr; int mem = -1; struct Fail {}; std::optional<GpuTurn> turn; if (!cpu_) turn.emplace(); tight_ = false;
    auto check = [&] { if (const int e = A.GetDeviceError(dev_, &m)) { tight_ = !cpu_ && e == ERR_OOM; why = std::string("Open Image Denoise: ") + (m ? m : "error"); throw Fail{}; } };
    auto image = [&](void* fl, const char* nm, int k) { A.SetFilterImage(fl, nm, shared ? buf[0] : buf[k], FMT_FLOAT3, w, h, shared ? k * n : 0, 16, (size_t)w * 16); }; // 0 colour, 1 albedo, 2 normal, 3 output
    auto make = [&](int k) { f[k] = A.NewFilter(dev_, "RT"); check(); A.SetFilterInt(f[k], "quality", fast ? QUALITY_BALANCED : QUALITY_HIGH); if (mem >= 0) A.SetFilterInt(f[k], "maxMemoryMB", mem); return f[k]; };
    bool ok = true;
    const bool timing = std::getenv("TAMBORA_TIMINGS") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    auto lap = [&](const char* stage) {
        if (!timing) return;
        const auto t = std::chrono::steady_clock::now();
        logf("denoiser: %-10s %6.1f ms", stage, std::chrono::duration<double, std::milli>(t - t0).count()); t0 = t;
    };
    try {
        const size_t own = shared ? 0 : 4 * n; if (!cpu_) { const uint64_t room = g_.headroom(), need = own + (256ull << 20); if (room < need) { why = "not enough GPU memory left for the denoiser"; tight_ = true; return false; } mem = (int)std::min<uint64_t>((room - own) >> 20, 1u << 20); }
        if (shared) { buf[0] = shared->win ? A.NewSharedBufferFromWin32Handle(dev_, MEMORY_KIND, shared->win, nullptr, shared->b.size) : A.NewSharedBufferFromFD(dev_, MEMORY_KIND, shared->fd, shared->b.size); check(); shared->fd = -1; } // the descriptor is theirs now, an NT handle stays ours
        else {
            for (auto& b : buf) { b = A.NewBuffer(dev_, n); check(); }
            A.WriteBuffer(buf[0], 0, n, rgba->data()); A.WriteBuffer(buf[1], 0, n, albedo->data()); A.WriteBuffer(buf[2], 0, n, normal->data()); check();
        }
        lap(shared ? "import" : "upload");
        if (!fast) for (int k = 1; k < 3; k++) { void* p = make(k); const char* nm = k == 1 ? "albedo" : "normal"; image(p, nm, k); image(p, "output", k); A.CommitFilter(p); check(); lap("commit"); A.ExecuteFilter(p); check(); lap(nm); }
        void* p = make(0); image(p, "color", 0); image(p, "albedo", 1); image(p, "normal", 2); image(p, "output", 3); A.SetFilterBool(p, "hdr", true); A.SetFilterBool(p, "cleanAux", !fast); A.CommitFilter(p); check(); lap("commit"); A.ExecuteFilter(p); check(); lap("colour");
        if (!shared) {
            std::vector<float> o(rgba->size()); A.ReadBuffer(buf[3], 0, n, o.data()); check(); lap("download"); float* c = rgba->data();
            parallel((size_t)w * h, [&](size_t from, size_t to) { for (size_t i = from * 4; i < to * 4; i += 4) { // a pixel where nothing was hit stays empty: no glow on transparent film. film_resolve mode 11 does the same on the GPU
                const bool empty = c[i + 3] == 0 && c[i] == 0 && c[i + 1] == 0 && c[i + 2] == 0; if (empty) continue; for (int k = 0; k < 3; k++) if (o[i + k] - o[i + k] == 0) c[i + k] = std::max(o[i + k], 0.f);
            } }, 1u << 16);
        }
    } catch (const Fail&) { ok = false; }
    for (auto* x : f) if (x) A.ReleaseFilter(x); for (auto* x : buf) if (x) A.ReleaseBuffer(x); return ok;
}
void Denoiser::take(Denoiser& old) { if (&g_ != &old.g_) return; std::swap(dev_, old.dev_); std::swap(cpu_, old.cpu_); std::swap(name_, old.name_); }
void Denoiser::rest() { if (dev_ && !cpu_ && g_.headroom() < (3ull << 30)) close(); }
} // namespace tb
