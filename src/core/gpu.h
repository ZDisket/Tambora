// Tambora GPU context: instance, device, allocator, submission, resources.
// Device setup and helpers are adapted from Slipstream (indra/vktest/vk_device.*, indra/vqbench/vqb_vk.*),
// Copyright (C) 2026 Slipstream Viewer contributors, LGPL-2.1; used here under the GNU GPL 3, as section 3 of the LGPL allows. Changes: errors throw (never abort/exit, we live
// inside Blender's process), volk + VMA, one bindless descriptor set, timestamps, budget preflight.
#pragma once
#include <volk.h>
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include <vk_mem_alloc.h>
#pragma GCC diagnostic pop
#include <atomic>
#include <cstring>
#include <algorithm>
#include <thread>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <mutex>
#include <set>
#include <vector>

namespace tb {
// f(first, last) over the pieces of [0, n), on several threads when n is large. The pieces do not overlap; f must not throw.
inline thread_local uint32_t threadLimit = 32; // of `parallel` on this thread: less where several callers work side by side
inline void parallel(size_t n, const std::function<void(size_t, size_t)>& f, size_t grain = 2048) {
    const size_t k = std::min<size_t>(std::clamp(std::thread::hardware_concurrency(), 1u, threadLimit), n / grain + 1); if (k < 2) return f(0, n);
    std::vector<std::thread> t; for (size_t i = 0; i < k; i++) t.emplace_back([&, i] { f(n * i / k, n * (i + 1) / k); }); for (auto& x : t) x.join();
}

// A vector whose resize() leaves new numbers unset: for large arrays that are filled right after, by `parallel` or from the GPU.
template <class T> struct Unset : std::allocator<T> {
    template <class U> struct rebind { using other = Unset<U>; };
    template <class U, class... A> void construct(U* p, A&&... a) { if constexpr (sizeof...(A) == 0) ::new ((void*)p) U; else ::new ((void*)p) U(std::forward<A>(a)...); }
};
template <class T> using RawVec = std::vector<T, Unset<T>>;

// memcpy for large arrays, in pieces on several threads (one thread moves about 3 GB/s into mapped GPU memory)
inline void copyBig(void* dst, const void* src, size_t bytes) { if (bytes < (8u << 20)) { std::memcpy(dst, src, bytes); return; } parallel(bytes, [&](size_t a, size_t b) { std::memcpy((char*)dst + a, (const char*)src + a, b - a); }, 4u << 20); }


enum class Err { Generic = 1, OutOfMemory = 2, DeviceLost = 3, NoDevice = 4, BadArgument = 5, Cancelled = 6, NotReady = 7 };
struct Error : std::runtime_error {
    Err code; uint64_t need; // need: bytes that were missing (out of memory only, 0 = unknown)
    Error(Err c, const std::string& m, uint64_t n = 0) : std::runtime_error(m), code(c), need(n) {}
};
void vkCheck(VkResult r, const char* what);
#define VKC(x) ::tb::vkCheck((x), #x)
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkDeviceSize size = 0;
    VkDeviceAddress addr = 0;
    void* mapped = nullptr;
    explicit operator bool() const { return buf != VK_NULL_HANDLE; }
};
struct Image {
    VkImage img = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, d = 1, mips = 1;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    explicit operator bool() const { return img != VK_NULL_HANDLE; }
};

enum class Mem { Device, Upload, Readback };

struct GpuCaps {
    bool cacheControl = false /* a pipeline can be asked for on condition that nothing is compiled */, drawCounts = false, rayQuery = false, positionFetch = false, memoryBudget = false, deviceFault = false, atomicFloat = false, computeDerivatives = false, dotProduct = false, float16 = false, coopMatrix = false, coopMatrixFast = false, writeWithoutFormat = false, exportMemory = false; // exportMemory: other GPU libraries in this process can use our buffers
    uint32_t scratchAlign = 128;
    uint64_t maxAlloc = ~0ull; // largest single allocation the driver promises
    float timestampPeriod = 1.f;
    uint32_t subgroupSize = 32;
    std::string deviceName, driver;
};

struct GpuTurn { GpuTurn(); ~GpuTurn(); GpuTurn(const GpuTurn&) = delete; void slice(); }; // see gpu.cpp, test runs only
class ShaderStore;
class Gpu {
public:
    struct Options { bool validation = false; bool forceNoRayTracing = false; int device = -1; std::string cacheDir, card; }; // card: see tbCreateInfo
    struct Card { VkPhysicalDevice device; VkPhysicalDeviceProperties props; std::string id; uint64_t vram; bool rayQuery, usable; }; // usable: has Vulkan 1.3
    static std::vector<Card> cards(); // in the order of the driver
    explicit Gpu(const Options& o);
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    // resources (throw Error on failure; OOM is reported as Err::OutOfMemory)
    Buffer buffer(VkDeviceSize size, const char* name, Mem mem = Mem::Device, VkBufferUsageFlags extra = 0);
    void destroy(Buffer& b);
    // GPU memory that another library of this process imports. `fd` belongs to whoever imports it; destroy closes it if nobody did. Only with caps.exportMemory.
    struct Exported { Buffer b; VkDeviceMemory mem = VK_NULL_HANDLE; int fd = -1; void* win = nullptr; }; // fd on Linux, an NT handle on Windows
    Exported exported(VkDeviceSize size, const char* name);
    void destroy(Exported& e);
    void exportAgain(Exported& e); // the importer took the descriptor: another one for the next use
    void handOver(VkCommandBuffer c, const Exported& e, bool back) const; // memory barrier to (back: from) the other library
    Image image(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage, const char* name, uint32_t mips = 1, uint32_t depth = 1, bool gray = false);
    void destroy(Image& i);
    template <class T> Buffer upload(const std::vector<T>& v, const char* name, VkBufferUsageFlags extra = 0) {
        return uploadBytes(v.data(), v.size() * sizeof(T), name, extra);
    }
    Buffer uploadBytes(const void* data, size_t bytes, const char* name, VkBufferUsageFlags extra = 0);
    void write(const Buffer& dst, VkDeviceSize off, const void* data, size_t bytes);
    bool validated() const { return messenger_ != VK_NULL_HANDLE; }
    void name(VkObjectType t, uint64_t h, const char* n) { if (!messenger_) return; VkDebugUtilsObjectNameInfoEXT i{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, nullptr, t, h, n}; vkSetDebugUtilsObjectNameEXT(dev, &i); }
    const void* mappedRead(const Buffer& src, VkDeviceSize off, size_t bytes); // after a GPU-to-host barrier and queue completion
    void read(const Buffer& src, VkDeviceSize off, void* data, size_t bytes);
    // Staging memory that outlives a scene: making 64 MiB of it costs about 30 ms, and a context serves one render after another.
    Buffer imageStage_; static constexpr VkDeviceSize kStageKeep = 256ull << 20, kStageHold = 64ull << 20; // writeImage: one buffer for the images of a scene
    Buffer readStage_; static constexpr VkDeviceSize kReadKeep = 128ull << 20; // read: kept between reads up to this size (making a mapped buffer of 60 MB took 13 to 18 ms, freeing it 4 ms)
    void dropImageStaging() { if (imageStage_.size > kStageHold || std::getenv("TAMBORA_FRESH_STAGING")) destroy(imageStage_); } // after a scene's uploads: only a small one is kept for the next scene
    Buffer passStage[2]; uint32_t passTurn = 0; // finished passes on their way to the host, host cached: kept for the next render up to 128 MB each, as finding one takes 20 to 50 ms.
                                                // tbReadPasses takes them in turn: the caller still copies out of one while the next transfer fills the other
    Buffer uploadRing_; Buffer& uploadRing(VkDeviceSize bytes) { if (!uploadRing_.buf) uploadRing_ = buffer(bytes, "upload ring", Mem::Upload); return uploadRing_; } // the Uploader of the scene; one scene at a time writes to it
    // Copies that are still to be recorded, of every Uploader. destroy() takes a buffer out of them: a copy into one that is gone loses the card (a new mesh, edited twice and removed before the next picture)
    struct Copy { VkBuffer dst; VkBufferCopy r; }; std::vector<std::vector<Copy>*> waiting; std::mutex waitingLock; // the lock: Open Image Denoise 3 starts on another thread
    double imageMs[5] = {}; // TAMBORA_TIMINGS: staging made, pixels copied, GPU copy and mip levels, staging freed, MiB
    void writeImage(Image& im, const void* data, size_t bytes, size_t texelBytes, bool genMips);

    // blocking one-shot submission
    void submit(const std::function<void(VkCommandBuffer)>& rec, const char* what = "scene data");
    // the same in two steps, for a command buffer that runs more than once; it lives as long as the device
    VkCommandBuffer commandBuffer(); VkCommandBuffer oneShot() const { return oneShot_; }
    void record(VkCommandBuffer c, VkCommandBufferUsageFlags use, const std::function<void(VkCommandBuffer)>& rec);
    // submits and waits ; count > 1: one after the other, in one submission ; what: names it for TAMBORA_LONGEST
    void run(const VkCommandBuffer* c, uint32_t count, const std::function<std::string()>& what);
    static void barrierAll(VkCommandBuffer c); // full memory barrier (build/one-shot paths only)

    // bindless textures: slot lifetime is owned by the caller
    uint32_t addTexture(const Image& im);
    uint32_t addTexture3D(const Image& im);
    void setTexture(uint32_t slot, const Image& im); // same slot, other image
    void removeTexture(uint32_t slot, bool is3D);
    uint32_t addStorageImage(const Image& im);
    Buffer checks; // library built with TAMBORA_CHECK: CheckRec per table, written by inTable (lib/common.glsl) and read after every submission ; else empty
    void removeStorageImage(uint32_t slot);

    // Things the user should know although the call succeeded (smaller textures, no denoiser, ...); read and cleared by tbGetNotes
    std::vector<std::string> notes;
    void note(const std::string& s);

    void budget(uint64_t& used, uint64_t& total) const;
    uint64_t headroom() const;                    // bytes that can still be allocated
    uint64_t allocated() const;                   // bytes live in our allocator
    uint64_t peakAllocated() const { return peak_; }
    void resetPeak() { peak_ = allocated(); }

    VkDevice dev = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkInstance inst = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE, sideQueue = VK_NULL_HANDLE; // sideQueue: a second one of the same family, where there is one, for the background start of Open Image Denoise 3 alone (denoise_oidn3.cpp)
    uint32_t qfam = 0;
    uint32_t vfam = UINT32_MAX; VkQueue vqueue = VK_NULL_HANDLE; // a second queue that encodes H.264, where card and driver have one (render/video.h)
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPipelineCache pipeCache = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE; // the one layout: set 0 bindless + 128 B push constants
    VkDescriptorSet set = VK_NULL_HANDLE;
    GpuCaps caps;
    VkPhysicalDeviceProperties props{};
    std::atomic<uint32_t> validationErrors{0};
    std::string firstValidationError;
    void savePipelineCache(); // of the pipelines not made through `shaders` (NRD's)
    std::unique_ptr<ShaderStore> shaders; // every other pipeline
    bool lost = false;
    bool hung = false; // the GPU did not answer in time: its work may never end, so nothing may wait for it again
    static inline std::atomic<uint32_t> losses{0}; uint32_t lossesSeen = losses; std::atomic<bool> newPipelines{false}; // newPipelines: the cache file is out of date
    uint8_t uuid[16] = {}, luid[8] = {}; bool luidValid = false; // of the physical device, to find it again in other APIs ; luid: Windows only
    // TAMBORA_FAULT: after a lost card the log says which step it was in (VK_NV_device_diagnostic_checkpoints: every step leaves its name in the command buffer) and what address it stumbled over (VK_EXT_device_fault)
    bool marks = false; void mark(VkCommandBuffer c, const std::string& name);
    bool checkLost() { return lost = lost || lossesSeen != losses; } // the driver crashes on calls for other devices of a process that has lost one: treat all as lost

private:
    void createInstance(const Options& o);
    void createDevice(const Options& o);
    void createBindless();
    void preflight(VkDeviceSize size, const char* name) const;
    void faultPoint(const char* name); // fault injection: TAMBORA_FAIL_ALLOC=n makes the n-th allocation after the variable changed fail
    std::string faultKey_; uint64_t faultCount_ = 0;
    void release();
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VmaAllocator vma_ = nullptr;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkSampler samplers_[8] = {};
    Image blank_[2]; // black, flat and with depth: what every texture slot without a picture shows
    uint64_t runs_ = 0; void afterRun();
    struct Span { VkDeviceSize size; std::string name; bool live; }; std::map<uint64_t, Span> book_; std::mutex bookLock_; std::set<std::string> markNames_; // with marks: every buffer by its address, those that are gone too
    std::string autopsy(), place(uint64_t address);
    VkCommandBuffer oneShot_ = VK_NULL_HANDLE;
    VkFence oneShotFence_ = VK_NULL_HANDLE;
    std::vector<uint32_t> freeTex_, freeTex3D_, freeStorage_;
    std::string cachePath_;
    uint64_t peak_ = 0;
};

constexpr uint32_t kMaxTextures = 8192, kMaxTextures3D = 256, kMaxStorageImages = 64;

} // namespace tb
