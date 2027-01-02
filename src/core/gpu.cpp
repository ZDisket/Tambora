// See gpu.h for origin and licence of the adapted parts.
#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <ctime>
#include <new>
#include <unistd.h>
#endif
#include <chrono>
#include <thread>
#include "gpu.h"
#include "shaders.h"
#include "graph.h"
#include "shared/types.h"
#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tb {
// Memory another library can open: file descriptors on Linux, NT handles on Windows
#ifdef _WIN32
static constexpr auto kExportType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT; static const char* const kExportExt = "VK_KHR_external_memory_win32";
struct GetWin32Info { VkStructureType sType; const void* pNext; VkDeviceMemory memory; VkExternalMemoryHandleTypeFlagBits handleType; }; // VkMemoryGetWin32HandleInfoKHR, whose header would pull in windows.h
static bool exportHandle(VkDevice dev, Gpu::Exported& e) {
    auto get = (VkResult(VKAPI_PTR*)(VkDevice, const GetWin32Info*, void**))vkGetDeviceProcAddr(dev, "vkGetMemoryWin32HandleKHR");
    GetWin32Info i{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR, nullptr, e.mem, kExportType}; return get && get(dev, &i, &e.win) == VK_SUCCESS;
}
static void closeHandle(Gpu::Exported& e) { if (e.win) CloseHandle(e.win); e.win = nullptr; }
#else
static constexpr auto kExportType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT; static const char* const kExportExt = "VK_KHR_external_memory_fd";
static bool exportHandle(VkDevice dev, Gpu::Exported& e) { VkMemoryGetFdInfoKHR i{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR}; i.memory = e.mem; i.handleType = kExportType; return vkGetMemoryFdKHR(dev, &i, &e.fd) == VK_SUCCESS; }
static void closeHandle(Gpu::Exported& e) { if (e.fd >= 0) ::close(e.fd); e.fd = -1; }
#endif

// Paths are UTF-8 in the API. The narrow functions of the Windows runtime use the ANSI code page and fail for other user names.
#ifdef _WIN32
static std::wstring wide(const std::string& s) { int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0); std::wstring w(n > 0 ? n : 1, L'\0'); if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n); return w; }
static FILE* openUtf8(const std::string& p, const char* mode) { return _wfopen(wide(p).c_str(), wide(mode).c_str()); }
static bool replaceUtf8(const std::string& from, const std::string& to) { return MoveFileExW(wide(from).c_str(), wide(to).c_str(), MOVEFILE_REPLACE_EXISTING); }
#else
static FILE* openUtf8(const std::string& p, const char* mode) { return std::fopen(p.c_str(), mode); }
static bool replaceUtf8(const std::string& from, const std::string& to) { return std::rename(from.c_str(), to.c_str()) == 0; }
#endif

void logf(const char* fmt, ...) {
    static const bool on = !std::getenv("TAMBORA_QUIET");
    if (!on) return;
    va_list a; va_start(a, fmt); std::fputs("[tambora] ", stderr); std::vfprintf(stderr, fmt, a); std::fputc('\n', stderr); va_end(a);
}

void vkCheck(VkResult r, const char* what) {
    if (r >= 0) return;
    Err e = Err::Generic;
    const char* n = "error";
    switch (r) {
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: e = Err::OutOfMemory; n = "out of GPU memory"; break;
    case VK_ERROR_OUT_OF_HOST_MEMORY: e = Err::OutOfMemory; n = "out of system memory"; break;
    case VK_ERROR_DEVICE_LOST: e = Err::DeviceLost; n = "GPU device lost"; break;
    case VK_ERROR_INCOMPATIBLE_DRIVER: e = Err::NoDevice; n = "incompatible Vulkan driver"; break;
    default: break;
    }
    throw Error(e, std::string(n) + " (VkResult " + std::to_string((int)r) + ") in " + what);
}

static VKAPI_ATTR VkBool32 VKAPI_CALL onDebug(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
                                              const VkDebugUtilsMessengerCallbackDataEXT* d, void* user) {
    Gpu* g = static_cast<Gpu*>(user);
    // GENERAL-only messages come from the loader (e.g. a broken third-party implicit layer), not from our API use
    if (!(type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)) { std::fprintf(stderr, "[tambora][loader] %s\n", d->pMessage); return VK_FALSE; }
    if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (g->validationErrors++ == 0) g->firstValidationError = d->pMessage;
        if (g->validationErrors <= 20) std::fprintf(stderr, "[tambora][VALIDATION] %s\n", d->pMessage);
    } else if (std::getenv("TAMBORA_VVL_WARN")) std::fprintf(stderr, "[tambora][vvl-warn] %s\n", d->pMessage);
    return VK_FALSE;
}

// The function pointers are shared by all devices of the process. The driver's own fit each of them, but with validation a layer sits between: a device without it (the background shader compiler's)
// must not replace them, or the layer's wrapped handles reach the driver and the debug functions are gone. Those of the validated device go through the loader, which looks at the device: they fit both.
static std::atomic<bool> layered{false};
// The same with more than one card: the functions of one driver do not fit the devices of another, and a render can go on with one card while the 3D view moves to the next.
static std::atomic<bool> several{false};
static VkApplicationInfo appInfo() { VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.pApplicationName = "Tambora"; ai.pEngineName = "Tambora"; ai.apiVersion = VK_API_VERSION_1_3; return ai; }
static void loadVulkan() {
    if (volkInitialize() != VK_SUCCESS) throw Error(Err::NoDevice, "no Vulkan loader found; install a GPU driver with Vulkan 1.3 support");
    if (volkGetInstanceVersion() < VK_API_VERSION_1_3) throw Error(Err::NoDevice, "the Vulkan loader is older than 1.3");
}
// One empty instance lives as long as the process: without it every context unloads and reloads the driver, and at the 27th time libnvidia-tls.so finds no room in the static TLS block of the process (VkResult -9, "Found no drivers")
static VkInstance lastingInstance() {
    static std::mutex m; static VkInstance keep = VK_NULL_HANDLE; std::lock_guard<std::mutex> l(m); const VkApplicationInfo ai = appInfo(); VkInstanceCreateInfo k{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; k.pApplicationInfo = &ai;
    if (!keep && vkCreateInstance(&k, nullptr, &keep) == VK_SUCCESS) { volkLoadInstanceOnly(keep); uint32_t n = 0; vkEnumeratePhysicalDevices(keep, &n, nullptr); }
    return keep;
}
void Gpu::createInstance(const Options& o) {
    if (o.validation) layered = true;
    loadVulkan();
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, nullptr);
    std::vector<VkLayerProperties> layers(n);
    vkEnumerateInstanceLayerProperties(&n, layers.data());
    const char* vvl = "VK_LAYER_KHRONOS_validation";
    bool have = std::any_of(layers.begin(), layers.end(), [&](auto& l) { return !std::strcmp(l.layerName, vvl); });
    if (o.validation && !have) throw Error(Err::Generic, "validation requested but VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH)");
    const VkApplicationInfo ai = appInfo();
    std::vector<const char*> exts;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
    mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
    mi.pfnUserCallback = onDebug; mi.pUserData = this;
    const VkBool32 yes = VK_TRUE; const uint32_t zero = 0;
    const VkLayerSettingEXT ls[] = {
        {vvl, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &yes},
        {vvl, "syncval_shader_accesses_heuristic", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &yes},
        {vvl, "duplicate_message_limit", VK_LAYER_SETTING_TYPE_UINT32_EXT, 1, &zero}};
    VkLayerSettingsCreateInfoEXT lsi{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT, &mi, 3, ls};
    if (o.validation) {
        exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME); exts.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        ci.enabledLayerCount = 1; ci.ppEnabledLayerNames = &vvl; ci.pNext = &lsi;
    }
    ci.enabledExtensionCount = (uint32_t)exts.size(); ci.ppEnabledExtensionNames = exts.data();
    lastingInstance();
    VKC(vkCreateInstance(&ci, nullptr, &inst));
    if (o.validation || !layered) volkLoadInstanceOnly(inst);
    if (o.validation) VKC(vkCreateDebugUtilsMessengerEXT(inst, &mi, nullptr, &messenger_));
}

static bool hasExt(const std::vector<VkExtensionProperties>& v, const char* n) {
    return std::any_of(v.begin(), v.end(), [&](auto& e) { return !std::strcmp(e.extensionName, n); });
}

static std::vector<VkExtensionProperties> extensions(VkPhysicalDevice p) {
    uint32_t k = 0; vkEnumerateDeviceExtensionProperties(p, nullptr, &k, nullptr); std::vector<VkExtensionProperties> e(k); vkEnumerateDeviceExtensionProperties(p, nullptr, &k, e.data()); return e;
}
static std::vector<Gpu::Card> cardsOf(VkInstance inst) {
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data()); pds.resize(n); std::vector<Gpu::Card> out;
    for (VkPhysicalDevice d : pds) {
        Gpu::Card c{d, {}, {}, 0, false, false}; vkGetPhysicalDeviceProperties(d, &c.props); c.usable = c.props.apiVersion >= VK_API_VERSION_1_3;
        if (c.usable) {
            VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES}; VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ids, {}}; vkGetPhysicalDeviceProperties2(d, &p2);
            for (uint8_t x : ids.deviceUUID) { char t[3]; std::snprintf(t, sizeof t, "%02x", x); c.id += t; }
            VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(d, &m);
            for (uint32_t h = 0; h < m.memoryHeapCount; h++) if (m.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) c.vram = std::max<uint64_t>(c.vram, m.memoryHeaps[h].size);
            const auto e = extensions(d); c.rayQuery = hasExt(e, "VK_KHR_ray_query") && hasExt(e, "VK_KHR_acceleration_structure");
        }
        out.push_back(std::move(c));
    }
    return out;
}
std::vector<Gpu::Card> Gpu::cards() { loadVulkan(); const VkInstance i = lastingInstance(); if (!i) throw Error(Err::NoDevice, "no Vulkan driver found"); return cardsOf(i); }

// Which card: the number the caller names, else TAMBORA_DEVICE (a number in the order of the driver or a part of the name; "3070" is a name unless there are that many cards),
// else the one chosen in the preferences, else the best: ray query first, then discrete, then VRAM. lost: the chosen one is not there
static int pickCard(const std::vector<Gpu::Card>& all, const Gpu::Options& o, bool& lost) {
    const char* v = o.device < 0 ? std::getenv("TAMBORA_DEVICE") : nullptr; const std::string want = v ? v : ""; int number = o.device; lost = false;
    if (!want.empty() && want.size() < 10 && std::all_of(want.begin(), want.end(), [](unsigned char c) { return std::isdigit(c); }) && std::stoul(want) < all.size()) number = std::stoi(want);
    auto named = [&](std::string_view name) { return std::search(name.begin(), name.end(), want.begin(), want.end(), [](unsigned char x, unsigned char y) { return std::tolower(x) == std::tolower(y); }) != name.end(); };
    if (number < 0 && want.empty() && !o.card.empty()) { for (size_t i = 0; i < all.size(); i++) if (all[i].usable && all[i].id == o.card) return (int)i; lost = true; }
    int best = -1; double bestScore = -1; std::string found;
    for (size_t i = 0; i < all.size(); i++) {
        const auto& c = all[i]; found += (i ? ", " : "") + std::to_string(i) + " = " + c.props.deviceName;
        if (!c.usable || (number >= 0 ? (int)i != number : !want.empty() && !named(c.props.deviceName))) continue;
        const double s = c.vram / 1e12 + (c.rayQuery ? 100 : 0) + (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 10 : c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 5 : 0);
        if (s > bestScore) { best = (int)i; bestScore = s; }
    }
    if (best < 0 && !want.empty()) throw Error(Err::BadArgument, "TAMBORA_DEVICE=" + want + " fits no graphics card with Vulkan 1.3. Found: " + found);
    if (best < 0) throw Error(Err::NoDevice, all.empty() ? "no Vulkan device found" : "no GPU with Vulkan 1.3 support found");
    return best;
}

void Gpu::createDevice(const Options& o) {
    const auto all = cardsOf(inst); if (std::count_if(all.begin(), all.end(), [](const Card& c) { return c.usable; }) > 1) several = true;
    bool lost = false; const Card& card = all[pickCard(all, o, lost)];
    if (lost) note(std::string("The graphics card chosen in the preferences was not found: ") + card.props.deviceName + " is used");
    phys = card.device;
    vkGetPhysicalDeviceProperties(phys, &props);
    auto ep = extensions(phys);

    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf.data());
    const VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    qfam = UINT32_MAX; for (uint32_t i = 0; i < qn; i++) if ((qf[i].queueFlags & need) == need) { qfam = i; break; }
    if (qfam == UINT32_MAX) throw Error(Err::NoDevice, "no graphics+compute queue");

    const bool rtExt = !o.forceNoRayTracing && hasExt(ep, "VK_KHR_ray_query") && hasExt(ep, "VK_KHR_acceleration_structure") && hasExt(ep, "VK_KHR_deferred_host_operations");
    VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rq};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features s13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features s12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &s13};
    VkPhysicalDeviceVulkan11Features s11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &s12};
    VkPhysicalDeviceFeatures2 s2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &s11};
    void** tail = &s13.pNext;
    if (rtExt) { *tail = &as; tail = &rq.pNext; }
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR cd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR}; const bool cdExt = hasExt(ep, "VK_KHR_compute_shader_derivatives"); if (cdExt) { *tail = &cd; tail = &cd.pNext; }
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; const bool cmExt = hasExt(ep, "VK_KHR_cooperative_matrix"); if (cmExt) { *tail = &cm; tail = &cm.pNext; }
    if (hasExt(ep, "VK_EXT_shader_atomic_float")) { *tail = &af; tail = &af.pNext; }
    vkGetPhysicalDeviceFeatures2(phys, &s2);

    // Required features: fail with a readable list instead of a driver error.
    std::string miss;
    auto req = [&](VkBool32 have, const char* nm) { if (!have) miss += std::string(" ") + nm; };
    req(s12.bufferDeviceAddress, "bufferDeviceAddress"); req(s12.scalarBlockLayout, "scalarBlockLayout"); req(s12.runtimeDescriptorArray, "runtimeDescriptorArray");
    req(s12.descriptorBindingPartiallyBound, "partiallyBound"); req(s12.descriptorBindingSampledImageUpdateAfterBind, "updateAfterBind");
    req(s12.shaderSampledImageArrayNonUniformIndexing, "nonUniformIndexing"); req(s12.timelineSemaphore, "timelineSemaphore");
    req(s13.dynamicRendering, "dynamicRendering"); req(s13.synchronization2, "synchronization2"); req(s13.maintenance4, "maintenance4");
    req(s2.features.shaderInt64, "shaderInt64"); req(s2.features.geometryShader || true, ""); req(s11.shaderDrawParameters, "shaderDrawParameters");
    req(s2.features.multiDrawIndirect, "multiDrawIndirect"); caps.drawCounts = s12.drawIndirectCount; req(s2.features.drawIndirectFirstInstance, "drawIndirectFirstInstance");
    req(s2.features.fragmentStoresAndAtomics, "fragmentStoresAndAtomics");
    if (!miss.empty()) throw Error(Err::NoDevice, std::string(props.deviceName) + " lacks required Vulkan features:" + miss);

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    auto& F = f2.features; auto& S = s2.features;
    F.shaderInt64 = 1; F.multiDrawIndirect = 1; F.drawIndirectFirstInstance = 1; F.fragmentStoresAndAtomics = 1;
    F.samplerAnisotropy = S.samplerAnisotropy; F.shaderInt16 = S.shaderInt16; F.depthClamp = S.depthClamp; F.geometryShader = S.geometryShader; F.independentBlend = S.independentBlend;
    F.shaderStorageImageReadWithoutFormat = S.shaderStorageImageReadWithoutFormat; F.shaderStorageImageWriteWithoutFormat = S.shaderStorageImageWriteWithoutFormat;
    f11.shaderDrawParameters = 1; f11.storageBuffer16BitAccess = s11.storageBuffer16BitAccess;
    f12.bufferDeviceAddress = f12.scalarBlockLayout = f12.runtimeDescriptorArray = f12.descriptorIndexing = f12.timelineSemaphore = 1;
    f12.descriptorBindingPartiallyBound = f12.descriptorBindingSampledImageUpdateAfterBind = f12.shaderSampledImageArrayNonUniformIndexing = 1;
    f12.descriptorBindingStorageImageUpdateAfterBind = s12.descriptorBindingStorageImageUpdateAfterBind; f12.descriptorBindingUpdateUnusedWhilePending = s12.descriptorBindingUpdateUnusedWhilePending;
    f12.shaderStorageImageArrayNonUniformIndexing = s12.shaderStorageImageArrayNonUniformIndexing;
    f12.hostQueryReset = s12.hostQueryReset; f12.shaderFloat16 = s12.shaderFloat16; caps.float16 = s12.shaderFloat16; f12.shaderInt8 = s12.shaderInt8; f12.storageBuffer8BitAccess = s12.storageBuffer8BitAccess;
    f12.drawIndirectCount = s12.drawIndirectCount; f12.vulkanMemoryModel = s12.vulkanMemoryModel; f12.vulkanMemoryModelDeviceScope = s12.vulkanMemoryModelDeviceScope;
    f12.shaderBufferInt64Atomics = s12.shaderBufferInt64Atomics;
    f13.pipelineCreationCacheControl = caps.cacheControl = s13.pipelineCreationCacheControl; f13.dynamicRendering = f13.synchronization2 = f13.maintenance4 = 1; f13.shaderDemoteToHelperInvocation = s13.shaderDemoteToHelperInvocation;
    f13.subgroupSizeControl = s13.subgroupSizeControl; f13.computeFullSubgroups = s13.computeFullSubgroups; f13.shaderIntegerDotProduct = s13.shaderIntegerDotProduct; caps.dotProduct = s13.shaderIntegerDotProduct; caps.writeWithoutFormat = S.shaderStorageImageWriteWithoutFormat;

    std::vector<const char*> de;
    tail = &f13.pNext;
    VkPhysicalDeviceRayQueryFeaturesKHR erq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR eas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    caps.rayQuery = rtExt && rq.rayQuery && as.accelerationStructure;
    if (caps.rayQuery) {
        de.insert(de.end(), {"VK_KHR_acceleration_structure", "VK_KHR_ray_query", "VK_KHR_deferred_host_operations"});
        erq.rayQuery = 1; eas.accelerationStructure = 1; eas.pNext = &erq; *tail = &eas; tail = &erq.pNext;
    }
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT eaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    caps.atomicFloat = af.shaderBufferFloat32AtomicAdd;
    if (caps.atomicFloat) { de.push_back("VK_EXT_shader_atomic_float"); eaf.shaderBufferFloat32Atomics = af.shaderBufferFloat32Atomics; eaf.shaderBufferFloat32AtomicAdd = 1; *tail = &eaf; tail = &eaf.pNext; }
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR ecd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR}; caps.computeDerivatives = !std::getenv("TAMBORA_NO_DERIVATIVES") /* tests */ && cdExt && cd.computeDerivativeGroupQuads; // some NRD shaders use them
    if (caps.computeDerivatives) { de.push_back("VK_KHR_compute_shader_derivatives"); ecd.computeDerivativeGroupQuads = 1; *tail = &ecd; tail = &ecd.pNext; }
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; // Open Image Denoise 3 is several times faster with it
    caps.coopMatrix = !std::getenv("TAMBORA_NO_COOPMAT") /* tests: as a card without them */ && cmExt && cm.cooperativeMatrix && s12.shaderInt8 && s12.vulkanMemoryModel && s12.vulkanMemoryModelDeviceScope && s13.subgroupSizeControl && s13.computeFullSubgroups;
    if (caps.coopMatrix) { // some drivers offer them where they are slow or hang: the same choice as VulkanDevice::isCoopMatFast of Open Image Denoise 3 (devices/vulkan/vulkan_device.cpp)
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES}; VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &p13}; VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p12}; vkGetPhysicalDeviceProperties2(phys, &p2);
        const uint32_t v = p2.properties.vendorID; caps.coopMatrixFast = v == 0x10DE || (v == 0x1002 && (p12.driverID == VK_DRIVER_ID_MESA_RADV || p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated)) || (v == 0x8086 && p12.driverID == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA && p13.minSubgroupSize >= 16);
    }
    if (caps.coopMatrix) { de.push_back("VK_KHR_cooperative_matrix"); ecm.cooperativeMatrix = 1; *tail = &ecm; tail = &ecm.pNext; }
    caps.memoryBudget = hasExt(ep, "VK_EXT_memory_budget");
    if (caps.memoryBudget) de.push_back("VK_EXT_memory_budget");
    { // a driver that insists on dedicated allocations is left out: Open Image Denoise cannot say so when it imports
        VkPhysicalDeviceExternalBufferInfo q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO}; q.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; q.handleType = kExportType;
        VkExternalBufferProperties r{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES}; vkGetPhysicalDeviceExternalBufferProperties(phys, &q, &r); const auto f = r.externalMemoryProperties.externalMemoryFeatures;
        caps.exportMemory = hasExt(ep, kExportExt) && (f & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) && !(f & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
    }
    if (caps.exportMemory) de.push_back(kExportExt);
    marks = std::getenv("TAMBORA_FAULT") != nullptr; VkPhysicalDeviceFaultFeaturesEXT ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    if (marks && hasExt(ep, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) { VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &ff}; vkGetPhysicalDeviceFeatures2(phys, &q); caps.deviceFault = ff.deviceFault; ff.deviceFaultVendorBinary = 0; ff.pNext = nullptr; if (caps.deviceFault) { de.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME); *tail = &ff; tail = &ff.pNext; } }
    if (marks && hasExt(ep, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME)) de.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);

    if (hasExt(ep, "VK_KHR_video_queue") && hasExt(ep, "VK_KHR_video_encode_queue") && hasExt(ep, "VK_KHR_video_encode_h264") && !std::getenv("TAMBORA_NO_VIDEO")) { // the variable: tests of the way without it
        std::vector<VkQueueFamilyVideoPropertiesKHR> qv(qn, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR}); std::vector<VkQueueFamilyProperties2> q2(qn); for (uint32_t i = 0; i < qn; i++) q2[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, &qv[i], {}};
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &qn, q2.data());
        for (uint32_t i = 0; i < qn && vfam == UINT32_MAX; i++) if (i != qfam && (qf[i].queueFlags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) && (qv[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR)) vfam = i;
        if (vfam != UINT32_MAX) de.insert(de.end(), {"VK_KHR_video_queue", "VK_KHR_video_encode_queue", "VK_KHR_video_encode_h264"});
    }

    const float prio[2] = {1.f, .5f};
    VkDeviceQueueCreateInfo qi[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}}; for (auto& q : qi) { q.queueCount = 1; q.pQueuePriorities = prio; } if (qf[qfam].queueCount > 1) qi[0].queueCount = 2; qi[0].queueFamilyIndex = qfam; qi[1].queueFamilyIndex = vfam;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dc.queueCreateInfoCount = vfam == UINT32_MAX ? 1 : 2; dc.pQueueCreateInfos = qi; dc.enabledExtensionCount = (uint32_t)de.size(); dc.ppEnabledExtensionNames = de.data();
    VkResult made; for (int t = 0; (made = vkCreateDevice(phys, &dc, nullptr, &dev)) == VK_ERROR_INITIALIZATION_FAILED && t < 8; t++) std::this_thread::sleep_for(std::chrono::milliseconds(250)); // the driver refuses for a moment while many processes create devices
    VKC(made);
    if (o.validation || (several && !layered)) volkLoadInstance(inst); else if (!layered) volkLoadDevice(dev);
    vkGetDeviceQueue(dev, qfam, 0, &queue); if (qi[0].queueCount > 1) vkGetDeviceQueue(dev, qfam, 1, &sideQueue); if (vfam != UINT32_MAX) vkGetDeviceQueue(dev, vfam, 0, &vqueue);

    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, caps.rayQuery ? &asp : nullptr};
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p12};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
    vkGetPhysicalDeviceProperties2(phys, &p2);
    if (caps.rayQuery) caps.scratchAlign = std::max(asp.minAccelerationStructureScratchOffsetAlignment, 16u);
    caps.maxAlloc = p11.maxMemoryAllocationSize; caps.timestampPeriod = props.limits.timestampPeriod; caps.subgroupSize = p11.subgroupSize;
    std::memcpy(uuid, p11.deviceUUID, 16); luidValid = p11.deviceLUIDValid; if (luidValid) std::memcpy(luid, p11.deviceLUID, 8); caps.deviceName = props.deviceName; caps.driver = std::string(p12.driverName) + " " + p12.driverInfo;

    VmaVulkanFunctions vf{};
    VmaAllocatorCreateInfo ac{};
    ac.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT | (caps.memoryBudget ? VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT : 0);
    ac.physicalDevice = phys; ac.device = dev; ac.instance = inst; ac.vulkanApiVersion = VK_API_VERSION_1_3;
    VKC(vmaImportVulkanFunctionsFromVolk(&ac, &vf)); ac.pVulkanFunctions = &vf;
    VKC(vmaCreateAllocator(&ac, &vma_));

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cp.queueFamilyIndex = qfam;
    VKC(vkCreateCommandPool(dev, &cp, nullptr, &pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
    VKC(vkAllocateCommandBuffers(dev, &ca, &oneShot_));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKC(vkCreateFence(dev, &fi, nullptr, &oneShotFence_));
}

void Gpu::createBindless() {
    // samplers: 0 repeat/linear 1 repeat/nearest 2 clamp/linear 3 clamp/nearest 4 border0/linear 5 border0/nearest 6 mirror/linear 7 mirror/nearest
    const VkSamplerAddressMode modes[4] = {VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
    for (int i = 0; i < 8; i++) {
        VkSamplerCreateInfo s{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        s.magFilter = s.minFilter = i & 1 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR; s.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s.addressModeU = s.addressModeV = s.addressModeW = modes[i / 2]; s.maxLod = VK_LOD_CLAMP_NONE; s.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        VKC(vkCreateSampler(dev, &s, nullptr, &samplers_[i]));
    }
    VkDescriptorSetLayoutBinding b[4] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextures, VK_SHADER_STAGE_ALL, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 8, VK_SHADER_STAGE_ALL, samplers_},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextures3D, VK_SHADER_STAGE_ALL, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxStorageImages, VK_SHADER_STAGE_ALL, nullptr}};
    const VkDescriptorBindingFlags pb = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    VkDescriptorBindingFlags bf[4] = {pb, 0, pb, pb};
    VkDescriptorSetLayoutBindingFlagsCreateInfo bi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr, 4, bf};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &bi, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, 4, b};
    VKC(vkCreateDescriptorSetLayout(dev, &li, nullptr, &setLayout));
    VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextures + kMaxTextures3D}, {VK_DESCRIPTOR_TYPE_SAMPLER, 8}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxStorageImages}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, 1, 3, ps};
    VKC(vkCreateDescriptorPool(dev, &pi, nullptr, &dpool_));
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 1, &setLayout};
    VKC(vkAllocateDescriptorSets(dev, &ai, &set));
    VkPushConstantRange pc{VK_SHADER_STAGE_ALL, 0, 128};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &setLayout, 1, &pc};
    VKC(vkCreatePipelineLayout(dev, &pl, nullptr, &pipeLayout));
    for (uint32_t i = kMaxTextures; i-- > 0;) freeTex_.push_back(i);
    for (uint32_t i = kMaxTextures3D; i-- > 0;) freeTex3D_.push_back(i);
    for (uint32_t i = kMaxStorageImages; i-- > 0;) freeStorage_.push_back(i);
    // A material that still names a picture that is gone, or a number from nowhere, reads black: never memory that belongs to nobody
    static_assert(gpu::MAX_TEX == kMaxTextures && gpu::MAX_TEX3D == kMaxTextures3D); blank_[0] = image(1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, "no picture"); blank_[1] = image(1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, "no grid", 1, 2);
    submit([&](VkCommandBuffer c) { const VkClearColorValue k{}; const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; for (auto& b : blank_) vkCmdClearColorImage(c, b.img, VK_IMAGE_LAYOUT_GENERAL, &k, 1, &r); barrierAll(c); });
    for (int k = 0; k < 2; k++) { const std::vector<VkDescriptorImageInfo> all(k ? kMaxTextures3D : kMaxTextures, {VK_NULL_HANDLE, blank_[k].view, VK_IMAGE_LAYOUT_GENERAL}); VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = set; w.dstBinding = k ? 2 : 0; w.descriptorCount = (uint32_t)all.size(); w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; w.pImageInfo = all.data(); vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr); }
#ifdef TB_CHECKED
    checks = buffer(gpu::TBL_COUNT * sizeof(gpu::CheckRec), "table checks", Mem::Readback); std::memset(checks.mapped, 0, checks.size); vmaFlushAllocation(vma_, checks.alloc, 0, checks.size);
#endif
}

Gpu::Gpu(const Options& o) {
    try {
        createInstance(o); createDevice(o); createBindless();
        std::vector<char> blob;
        if (!o.cacheDir.empty()) {
            char id[96]; std::snprintf(id, sizeof id, "/nrd_pipelines_%08x_%08x_%08x_", props.vendorID, props.deviceID, props.driverVersion);
            cachePath_ = o.cacheDir + id; for (uint8_t x : props.pipelineCacheUUID) { std::snprintf(id, sizeof id, "%02x", x); cachePath_ += id; } cachePath_ += ".bin"; // see ShaderStore
            if (FILE* f = openUtf8(cachePath_, "rb")) {
                std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::rewind(f);
                if (n > 32) { blob.resize(n); if (std::fread(blob.data(), 1, n, f) != (size_t)n) blob.clear(); }
                std::fclose(f);
            }
            // header check: a foreign or truncated blob must never reach the driver
            VkPipelineCacheHeaderVersionOne h;
            if (blob.size() >= sizeof h) { std::memcpy(&h, blob.data(), sizeof h); if (h.vendorID != props.vendorID || h.deviceID != props.deviceID || std::memcmp(h.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE)) blob.clear(); }
        }
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, blob.size(), blob.data()};
        VKC(vkCreatePipelineCache(dev, &ci, nullptr, &pipeCache));
        shaders = std::make_unique<ShaderStore>(*this, o.cacheDir);
    } catch (...) { release(); throw; }
}

void Gpu::savePipelineCache() {
    if (cachePath_.empty() || !pipeCache || lost || !newPipelines.exchange(false)) return;
    size_t n = 0; VkResult r = vkGetPipelineCacheData(dev, pipeCache, &n, nullptr); std::vector<char> b(n); if (r == VK_SUCCESS && n) r = vkGetPipelineCacheData(dev, pipeCache, &n, b.data());
    if (r != VK_SUCCESS || !n) { newPipelines = true; logf("the pipeline cache cannot be saved: VkResult %d, %llu bytes", (int)r, (unsigned long long)n); return; } // the next render compiles everything again
    std::string tmp = cachePath_ + "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
    if (FILE* f = openUtf8(tmp, "wb")) {
        bool ok = std::fwrite(b.data(), 1, n, f) == n;
        ok = std::fclose(f) == 0 && ok;
        if (ok && replaceUtf8(tmp, cachePath_)) return;
#ifdef _WIN32
        _wremove(wide(tmp).c_str());
#else
        std::remove(tmp.c_str());
#endif
    }
    newPipelines = true;
}

// After a hang the NVIDIA driver on Linux waits at process exit for the work that never ends. Our handler is registered last, so it runs
// first, after the host application has shut itself down: it ends the process with the same exit status. Windows resets the GPU itself (TDR).
static void endWithoutDriver() {
#ifdef __linux__
    static bool once = false; if (once) return; once = true;
    ::on_exit([](int status, void*) { std::fflush(nullptr); ::_exit(status); }, nullptr);
#endif
}
Gpu::~Gpu() { release(); }
void Gpu::note(const std::string& s) { logf("%s", s.c_str()); if (std::find(notes.begin(), notes.end(), s) == notes.end()) notes.push_back(s); }
void Gpu::release() {
    if (dev) {
        if (!lost) vkDeviceWaitIdle(dev);
        shaders.reset(); // finish active compiles before releasing device resources
        if (hung) { // the driver would wait in vkDestroy* for work that never ends (Linux keeps it running until the process dies): leave the device behind, so the caller gets its error and Blender can go on or quit
            logf("the GPU did not finish its work: its device is left behind"); endWithoutDriver(); dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; messenger_ = VK_NULL_HANDLE; return;
        }
        destroy(imageStage_); destroy(readStage_); destroy(uploadRing_); destroy(passStage[0]); destroy(passStage[1]); destroy(checks); destroy(blank_[0]); destroy(blank_[1]);
        savePipelineCache();
        if (pipeCache) vkDestroyPipelineCache(dev, pipeCache, nullptr);
        if (dpool_) vkDestroyDescriptorPool(dev, dpool_, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
        for (auto s : samplers_) if (s) vkDestroySampler(dev, s, nullptr);
        if (oneShotFence_) vkDestroyFence(dev, oneShotFence_, nullptr);
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        if (vma_) vmaDestroyAllocator(vma_);
        if (messenger_) vkDestroyDebugUtilsMessengerEXT(inst, messenger_, nullptr); messenger_ = VK_NULL_HANDLE;
        if (pipeLayout) vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
        vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; return;
    }
    if (messenger_) vkDestroyDebugUtilsMessengerEXT(inst, messenger_, nullptr);
    if (inst) vkDestroyInstance(inst, nullptr);
    dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; messenger_ = VK_NULL_HANDLE;
}

void Gpu::budget(uint64_t& used, uint64_t& total) const {
    used = total = 0;
    VmaBudget b[VK_MAX_MEMORY_HEAPS]; vmaGetHeapBudgets(vma_, b);
    const VkPhysicalDeviceMemoryProperties* m; vmaGetMemoryProperties(vma_, &m);
    for (uint32_t i = 0; i < m->memoryHeapCount; i++) if ((m->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && b[i].budget > total) { used = b[i].usage; total = b[i].budget; }
}
uint64_t Gpu::allocated() const {
    VmaBudget b[VK_MAX_MEMORY_HEAPS]; vmaGetHeapBudgets(vma_, b);
    const VkPhysicalDeviceMemoryProperties* m; vmaGetMemoryProperties(vma_, &m);
    uint64_t s = 0; for (uint32_t i = 0; i < m->memoryHeapCount; i++) if (m->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) s += b[i].statistics.allocationBytes;
    return s;
}
static uint64_t vramLimit() { const char* e = std::getenv("TAMBORA_VRAM_LIMIT_MB"); return e ? std::strtoull(e, nullptr, 10) << 20 : 0; } // pretend the card is smaller (tests, shared GPUs)
uint64_t Gpu::headroom() const {
    uint64_t used, total; budget(used, total); const uint64_t keep = std::max<uint64_t>(total * 3 / 100, 256ull << 20); uint64_t r = total > used + keep ? total - used - keep : 0;
    if (const uint64_t l = vramLimit()) r = std::min(r, l - std::min(l, allocated())); return r;
}
// Slipstream found the NVIDIA driver crashing inside vkAllocateMemory for large requests beyond the budget: refuse first.
void Gpu::preflight(VkDeviceSize size, const char* name) const {
    const uint64_t limit = vramLimit();
    uint64_t used, total; budget(used, total);
    const bool over = (size >= (64ull << 20) && total && used + size + std::max<uint64_t>(total * 3 / 100, 256ull << 20) > total) || (limit && allocated() + size > limit);
    if (over) {
        char m[256]; std::snprintf(m, sizeof m, "out of GPU memory: '%s' needs %.0f MB, but only %.0f MB are left for this program (it uses %.0f MB)", name, size / 1048576.0, ((limit ? limit : total) - std::min(limit ? limit : total, limit ? allocated() : used)) / 1048576.0, allocated() / 1048576.0);
        const uint64_t have = limit ? limit - std::min(limit, allocated()) : total - std::min(total, used); throw Error(Err::OutOfMemory, m, size > have ? size - have : size);
    }
}
void Gpu::faultPoint(const char* name) {
    const char* e = std::getenv("TAMBORA_FAIL_ALLOC"); if (!e || !*e) { faultKey_.clear(); return; } if (faultKey_ != e) { faultKey_ = e; faultCount_ = 0; }
    if (faultKey_ == "0") { note("allocation " + std::to_string(++faultCount_) + " '" + name + "'"); return; } // 0: only list them
    if (++faultCount_ == std::strtoull(e, nullptr, 10)) { note(std::string("injected fault at '") + name + "'"); throw Error(Err::OutOfMemory, std::string("out of GPU memory: '") + name + "' (injected fault " + e + ")"); }
}

Buffer Gpu::buffer(VkDeviceSize size, const char* name, Mem mem, VkBufferUsageFlags extra) {
    Buffer b; b.size = std::max<VkDeviceSize>((size + 15) & ~15ull, 16);
    faultPoint(name); if (mem == Mem::Device) preflight(b.size, name);
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size = b.size;
    ci.usage = extra | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{}; ai.usage = VMA_MEMORY_USAGE_AUTO;
    if (mem == Mem::Upload) ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    else if (mem == Mem::Readback) { ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT; ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST; ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT; }
    else { ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT; if (b.size > (32u << 20)) ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT; }
    VmaAllocationInfo info;
    VkResult r = vmaCreateBufferWithAlignment(vma_, &ci, &ai, 256, &b.buf, &b.alloc, &info);
    if (r < 0) throw Error(r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY ? Err::OutOfMemory : Err::Generic, std::string(mem == Mem::Device ? "out of GPU memory" : "out of system memory") + ": cannot allocate buffer '" + name + "' (" + std::to_string(size >> 20) + " MB): VkResult " + std::to_string((int)r));
    b.mapped = info.pMappedData;
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.buf}; b.addr = vkGetBufferDeviceAddress(dev, &da);
    if (messenger_) { VkDebugUtilsObjectNameInfoEXT n{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, nullptr, VK_OBJECT_TYPE_BUFFER, (uint64_t)b.buf, name}; vkSetDebugUtilsObjectNameEXT(dev, &n); }
    peak_ = std::max(peak_, allocated());
    if (marks) { std::lock_guard l(bookLock_); auto i = book_.upper_bound(b.addr); if (i != book_.begin() && std::prev(i)->first + std::prev(i)->second.size > b.addr) --i; while (i != book_.end() && i->first < b.addr + b.size) i = book_.erase(i); book_[b.addr] = {b.size, name, true}; }
    return b;
}
Gpu::Exported Gpu::exported(VkDeviceSize size, const char* name) {
    Exported e; e.b.size = size; faultPoint(name); preflight(size, name); const VkExternalMemoryHandleTypeFlagBits type = kExportType;
    VkExternalMemoryBufferCreateInfo xi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, (VkExternalMemoryHandleTypeFlags)type}; VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &xi}; ci.size = size; ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VKC(vkCreateBuffer(dev, &ci, nullptr, &e.b.buf)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, e.b.buf, &mr); VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t t = 0; while (t < mp.memoryTypeCount && !((mr.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) t++;
    VkExportMemoryAllocateInfo ei{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr, (VkExternalMemoryHandleTypeFlags)type}; VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &ei, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi, mr.size, t}; e.b.size = mr.size;
    const bool ok = t < mp.memoryTypeCount && vkAllocateMemory(dev, &ai, nullptr, &e.mem) == VK_SUCCESS && vkBindBufferMemory(dev, e.b.buf, e.mem, 0) == VK_SUCCESS && exportHandle(dev, e);
    if (!ok) { destroy(e); throw Error(Err::OutOfMemory, std::string("out of GPU memory: cannot allocate buffer '") + name + "'"); }
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, e.b.buf}; e.b.addr = vkGetBufferDeviceAddress(dev, &da); return e;
}
void Gpu::exportAgain(Exported& e) {
#ifndef _WIN32
    if (e.fd < 0 && !exportHandle(dev, e)) throw Error(Err::Generic, "cannot share GPU memory with the denoiser");
#else
    (void)e; // an NT handle can be imported again and again
#endif
}
void Gpu::destroy(Exported& e) { closeHandle(e); if (e.b.buf) vkDestroyBuffer(dev, e.b.buf, nullptr); if (e.mem) vkFreeMemory(dev, e.mem, nullptr); e = Exported{}; }
void Gpu::handOver(VkCommandBuffer c, const Exported& e, bool back) const {
    VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2}; b.buffer = e.b.buf; b.size = VK_WHOLE_SIZE; (back ? b.dstStageMask : b.srcStageMask) = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; (back ? b.dstAccessMask : b.srcAccessMask) = back ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.bufferMemoryBarrierCount = 1; d.pBufferMemoryBarriers = &b; b.srcQueueFamilyIndex = back ? VK_QUEUE_FAMILY_EXTERNAL : qfam; b.dstQueueFamilyIndex = back ? qfam : VK_QUEUE_FAMILY_EXTERNAL; vkCmdPipelineBarrier2(c, &d);
}
void Gpu::destroy(Buffer& b) { if (marks && b.buf) { std::lock_guard l(bookLock_); if (auto i = book_.find(b.addr); i != book_.end()) i->second.live = false; } if (b.buf) { { std::lock_guard l(waitingLock); for (auto* w : waiting) if (!w->empty()) std::erase_if(*w, [&](const Copy& c) { return c.dst == b.buf; }); } vmaDestroyBuffer(vma_, b.buf, b.alloc); } b = Buffer{}; }
void Gpu::mark(VkCommandBuffer c, const std::string& name) { if (marks && vkCmdSetCheckpointNV) vkCmdSetCheckpointNV(c, markNames_.insert(name).first->c_str()); }
std::string Gpu::place(uint64_t a) {
    std::lock_guard l(bookLock_); auto i = book_.upper_bound(a); char t[64]; std::string s; auto num = [&](uint64_t v) { std::snprintf(t, sizeof t, "%llu", (unsigned long long)v); return std::string(t); };
    if (i != book_.begin()) { auto b = std::prev(i); const uint64_t off = a - b->first; s = off < b->second.size ? " = byte " + num(off) + " of " + num(b->second.size) + " of '" + b->second.name + "'" : ", " + num(off - b->second.size) + " bytes behind the end of '" + b->second.name + "' (" + num(b->second.size) + " bytes)"; if (!b->second.live) s += ", which was freed"; }
    if (i != book_.end()) s += ", " + num(i->first - a) + " bytes before '" + i->second.name + "'" + (i->second.live ? "" : ", which was freed"); return s;
}
std::string Gpu::autopsy() {
    std::string s; char t[96];
    if (vkGetQueueCheckpointDataNV) { uint32_t n = 0; vkGetQueueCheckpointDataNV(queue, &n, nullptr); std::vector<VkCheckpointDataNV> v(n, {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV}); vkGetQueueCheckpointDataNV(queue, &n, v.data()); for (auto& d : v) s += std::string("\n    ") + (d.stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT ? "begun last: " : d.stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT ? "done last: " : "reached: ") + (d.pCheckpointMarker ? (const char*)d.pCheckpointMarker : "nothing"); }
    if (!caps.deviceFault) return s; VkDeviceFaultCountsEXT n{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT}; if (vkGetDeviceFaultInfoEXT(dev, &n, nullptr) < 0) return s;
    n.vendorBinarySize = 0; std::vector<VkDeviceFaultAddressInfoEXT> a(n.addressInfoCount + 1); std::vector<VkDeviceFaultVendorInfoEXT> v(n.vendorInfoCount + 1); VkDeviceFaultInfoEXT i{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT}; i.pAddressInfos = a.data(); i.pVendorInfos = v.data(); if (vkGetDeviceFaultInfoEXT(dev, &n, &i) < 0) return s;
    static const char* const kinds[] = {"no address", "read", "written", "executed", "program at", "program at (invalid)", "program at (fault)"}; s += std::string("\n    the driver says: ") + i.description;
    for (uint32_t k = 0; k < n.addressInfoCount; k++) { std::snprintf(t, sizeof t, "\n    %s 0x%llx (within %llu)", (uint32_t)a[k].addressType < 7 ? kinds[a[k].addressType] : "?", (unsigned long long)a[k].reportedAddress, (unsigned long long)a[k].addressPrecision); s += t + place(a[k].reportedAddress); }
    for (uint32_t k = 0; k < n.vendorInfoCount; k++) { std::snprintf(t, sizeof t, " (code %llu, data %llx)", (unsigned long long)v[k].vendorFaultCode, (unsigned long long)v[k].vendorFaultData); s += std::string("\n    ") + v[k].description + t; } return s;
}

Image Gpu::image(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage, const char* name, uint32_t mips, uint32_t depth, bool gray) {
    Image im; im.w = w; im.h = h; im.d = depth; im.mips = mips; im.format = f;
    if (f == VK_FORMAT_D32_SFLOAT) im.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO}; ci.imageType = depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D; ci.format = f; ci.extent = {w, h, depth}; ci.mipLevels = mips; ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    faultPoint(name);
    { VkDeviceImageMemoryRequirements q{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, nullptr, &ci, VK_IMAGE_ASPECT_NONE}; VkMemoryRequirements2 m{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2}; vkGetDeviceImageMemoryRequirements(dev, &q, &m); preflight(m.memoryRequirements.size, name); }
    VmaAllocationCreateInfo ai{}; ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VkResult r = vmaCreateImage(vma_, &ci, &ai, &im.img, &im.alloc, nullptr);
    if (r < 0) throw Error(r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY ? Err::OutOfMemory : Err::Generic, std::string("out of GPU memory: cannot allocate image '") + name + "': VkResult " + std::to_string((int)r));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; vi.image = im.img; vi.viewType = depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D; vi.format = f; vi.subresourceRange = {im.aspect, 0, mips, 0, 1};
    if (gray) vi.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE};
    r = vkCreateImageView(dev, &vi, nullptr, &im.view); if (r < 0) { destroy(im); vkCheck(r, name); }
    // every image lives in GENERAL for its whole life: barriers are then plain memory barriers
    try { submit([&](VkCommandBuffer c) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2}; b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT; b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL; b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.image = im.img; b.subresourceRange = {im.aspect, 0, mips, 0, 1};
        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &b; vkCmdPipelineBarrier2(c, &d);
    }, "a new image"); } catch (...) { destroy(im); throw; }
    if (messenger_) { VkDebugUtilsObjectNameInfoEXT n{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, nullptr, VK_OBJECT_TYPE_IMAGE, (uint64_t)im.img, name}; vkSetDebugUtilsObjectNameEXT(dev, &n); }
    peak_ = std::max(peak_, allocated());
    return im;
}
void Gpu::destroy(Image& i) { if (i.view) vkDestroyImageView(dev, i.view, nullptr); if (i.img) vmaDestroyImage(vma_, i.img, i.alloc); i = Image{}; }

void Gpu::barrierAll(VkCommandBuffer c) {
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.memoryBarrierCount = 1; d.pMemoryBarriers = &m; vkCmdPipelineBarrier2(c, &d);
}

// Tests of several processes share one GPU: with TAMBORA_SUBMIT_LOCK=<file> that file lock is held shared during every submission, and through a run of
// samples in slices of up to 0.4 s, so normal work runs side by side. Timings and merge runs hold it exclusively (tests/lib/harness.py). They take
// <file>.gate first, which everyone passes through: otherwise a stream of shared holders would never let them in.
#ifdef __linux__
static int lockFd = -1, lockDepth = 0; static double lockT = 0;
static double nowS() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) + 1e-9 * double(t.tv_nsec); }
GpuTurn::GpuTurn() { if (lockDepth++ || lockFd >= 0) return; if (const char* p = getenv("TAMBORA_SUBMIT_LOCK"); p && *p) { lockFd = open(p, O_RDWR | O_CREAT | O_CLOEXEC, 0666); const int gate = open((std::string(p) + ".gate").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666); auto take = [](int fd) { if (fd >= 0) while (flock(fd, LOCK_SH) != 0 && errno == EINTR) {} }; take(gate); take(lockFd); if (gate >= 0) close(gate); lockT = nowS(); } }
GpuTurn::~GpuTurn() { if (--lockDepth || lockFd < 0) return; close(lockFd); lockFd = -1; usleep(100); } // the pause lets a waiting process take its turn
void GpuTurn::slice() { if (lockDepth == 1 && lockFd >= 0 && nowS() - lockT > 0.4) { this->~GpuTurn(); new (this) GpuTurn(); } }
#else
GpuTurn::GpuTurn() {} GpuTurn::~GpuTurn() {} void GpuTurn::slice() {}
#endif

void Gpu::record(VkCommandBuffer c, VkCommandBufferUsageFlags use, const std::function<void(VkCommandBuffer)>& rec) {
    if (checkLost()) throw Error(Err::DeviceLost, "GPU device was lost earlier");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = use;
    VKC(vkBeginCommandBuffer(c, &bi)); try { rec(c); } catch (...) { vkResetCommandBuffer(c, 0); throw; }
    if (checks.buf) { VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT}; VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.memoryBarrierCount = 1; d.pMemoryBarriers = &m; vkCmdPipelineBarrier2(c, &d); }
    VKC(vkEndCommandBuffer(c));
}
// Windows ends a program whose work keeps the card busy for 2 s in one piece, so no piece may come near that, on slower cards than ours too.
// TAMBORA_LONGEST=ms names each one that took longer (docs/KNOWN_ISSUES.md)
void Gpu::run(const VkCommandBuffer* c, uint32_t count, const std::function<std::string()>& what) {
    if (checkLost()) throw Error(Err::DeviceLost, "GPU device was lost earlier");
    std::vector<VkCommandBufferSubmitInfo> ci(count); for (uint32_t i = 0; i < count; i++) ci[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, c[i], 0};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2}; si.commandBufferInfoCount = count; si.pCommandBufferInfos = ci.data();
    const char* fall = std::getenv("TAMBORA_LOSE_AT"); // tests: as if the card were lost at that submission of a device, counted from when the variable was set
    if (fall && *fall && ++runs_ == std::strtoull(fall, nullptr, 10)) { lost = true; losses++; vkCheck(VK_ERROR_DEVICE_LOST, "GPU submission (simulated)"); }
    static const double most = [] { const char* e = std::getenv("TAMBORA_LONGEST"); return e ? std::atof(e) : 0; }();
    GpuTurn turn; const auto t0 = std::chrono::steady_clock::now(); VkResult r = vkQueueSubmit2(queue, 1, &si, oneShotFence_);
    if (r >= 0) r = vkWaitForFences(dev, 1, &oneShotFence_, VK_TRUE, 60ull * 1000000000ull);
    if (r == VK_TIMEOUT) { lost = hung = true; losses++; throw Error(Err::DeviceLost, "GPU work did not finish within 60 s (hang)"); }
    if (r == VK_ERROR_DEVICE_LOST) { lost = true; losses++; if (marks) logf("the card was lost in: %s%s", what().c_str(), autopsy().c_str()); }
    vkCheck(r, r < 0 ? ("GPU submission: " + what()).c_str() : ""); // the step: a report of a user names it
    if (most > 0) if (const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ms > most) logf("GPU busy for %.0f ms in one piece: %s", ms, what().c_str());
    VKC(vkResetFences(dev, 1, &oneShotFence_)); if (checks.buf) afterRun();
}
// Library built with TAMBORA_CHECK: a number outside of its table is an error, although the shader has read the last record instead (inTable in lib/common.glsl)
void Gpu::afterRun() {
    static const char* const names[gpu::TBL_COUNT] = {"instances", "meshes", "materials", "material slots", "material code", "lamps", "emissive triangles", "media", "smoke grids", "triangles", "textures", "volume textures", "strands"};
    vmaInvalidateAllocation(vma_, checks.alloc, 0, checks.size); auto* k = static_cast<gpu::CheckRec*>(checks.mapped);
    for (uint32_t t = 0; t < gpu::TBL_COUNT; t++) if (k[t].count) { const std::string m = std::string("[check] ") + shaderAt(k[t].shader) + " read number " + std::to_string(k[t].number) + " of the table of " + names[t] + ", the last one is " + std::to_string(k[t].last) + " (" + std::to_string(k[t].count) + " times in one submission)"; if (validationErrors++ == 0) firstValidationError = m; if (validationErrors <= 20) std::fprintf(stderr, "[tambora][VALIDATION] %s\n", m.c_str()); k[t] = {}; }
    vmaFlushAllocation(vma_, checks.alloc, 0, checks.size);
}
void Gpu::submit(const std::function<void(VkCommandBuffer)>& rec, const char* what) { record(oneShot_, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, rec); run(&oneShot_, 1, [&] { return std::string(what); }); }
VkCommandBuffer Gpu::commandBuffer() {
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
    VkCommandBuffer c; VKC(vkAllocateCommandBuffers(dev, &ca, &c)); return c;
}

void Gpu::write(const Buffer& dst, VkDeviceSize off, const void* data, size_t bytes) {
    if (!bytes) return;
    if (dst.mapped) { copyBig((char*)dst.mapped + off, data, bytes); vmaFlushAllocation(vma_, dst.alloc, off, bytes); return; }
    const size_t chunk = 256u << 20; // bounded staging
    Buffer st = buffer(std::min(bytes, chunk), "staging", Mem::Upload);
    try {
        for (size_t o = 0; o < bytes; o += chunk) {
            const size_t n = std::min(chunk, bytes - o);
            copyBig(st.mapped, (const char*)data + o, n); vmaFlushAllocation(vma_, st.alloc, 0, n);
            submit([&](VkCommandBuffer c) { barrierAll(c); VkBufferCopy r{0, off + o, n}; vkCmdCopyBuffer(c, st.buf, dst.buf, 1, &r); barrierAll(c); }, (std::to_string(n >> 20) + " MB to the card").c_str());
        }
    } catch (...) { destroy(st); throw; }
    destroy(st);
}
const void* Gpu::mappedRead(const Buffer& src, VkDeviceSize off, size_t bytes) {
    VKC(vmaInvalidateAllocation(vma_, src.alloc, off, bytes));
    return static_cast<const char*>(src.mapped) + off;
}
void Gpu::read(const Buffer& src, VkDeviceSize off, void* data, size_t bytes) {
    if (!bytes) return;
    if (src.mapped) { copyBig(data, mappedRead(src, off, bytes), bytes); return; }
    const size_t chunk = 256u << 20, need = std::min(bytes, chunk); const bool keep = need <= kReadKeep && !std::getenv("TAMBORA_FRESH_STAGING"); // bounded staging
    if (keep && readStage_.size < need) { destroy(readStage_); readStage_ = buffer(std::max<VkDeviceSize>(need, 16u << 20), "readback", Mem::Readback); }
    Buffer own = keep ? Buffer{} : buffer(need, "readback", Mem::Readback); const Buffer& st = keep ? readStage_ : own;
    try {
        for (size_t o = 0; o < bytes; o += chunk) {
            const size_t n = std::min(chunk, bytes - o); submit([&](VkCommandBuffer c) { barrierAll(c); VkBufferCopy r{off + o, 0, n}; vkCmdCopyBuffer(c, src.buf, st.buf, 1, &r); barrierAll(c); }, (std::to_string(n >> 20) + " MB from the card").c_str());
            copyBig((char*)data + o, mappedRead(st, 0, n), n);
        }
    } catch (...) { destroy(own); throw; }
    destroy(own);
}
Buffer Gpu::uploadBytes(const void* data, size_t bytes, const char* name, VkBufferUsageFlags extra) {
    Buffer b = buffer(bytes, name, Mem::Device, extra);
    try { write(b, 0, data, bytes); } catch (...) { destroy(b); throw; }
    return b;
}
void Gpu::writeImage(Image& im, const void* data, size_t bytes, size_t, bool genMips) {
    auto t0 = std::chrono::steady_clock::now(); auto lap = [&](int k) { const auto t = std::chrono::steady_clock::now(); imageMs[k] += std::chrono::duration<double, std::milli>(t - t0).count(); t0 = t; };
    // One staging buffer serves the images of a scene one after the other (a fresh one each cost as much as the copy into it);
    // Scene::commit lets go of it. Larger images than kStageKeep take one of their own, as before.
    const bool keep = bytes <= kStageKeep; Buffer own; if (keep && imageStage_.size < bytes) { destroy(imageStage_); imageStage_ = buffer(std::max<VkDeviceSize>(bytes, 16u << 20), "staging image", Mem::Upload); }
    if (!keep) own = buffer(bytes, "staging image", Mem::Upload);
    Buffer& st = keep ? imageStage_ : own; lap(0);
    copyBig(st.mapped, data, bytes); vmaFlushAllocation(vma_, st.alloc, 0, bytes); lap(1);
    try { submit([&](VkCommandBuffer c) {
        VkBufferImageCopy r{}; r.imageSubresource = {im.aspect, 0, 0, 1}; r.imageExtent = {im.w, im.h, im.d};
        vkCmdCopyBufferToImage(c, st.buf, im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r); barrierAll(c);
        if (genMips) for (uint32_t m = 1; m < im.mips; m++) {
            auto ext = [&](uint32_t l) { return VkOffset3D{(int)std::max(im.w >> l, 1u), (int)std::max(im.h >> l, 1u), 1}; };
            VkImageBlit b{}; b.srcSubresource = {im.aspect, m - 1, 0, 1}; b.srcOffsets[1] = ext(m - 1); b.dstSubresource = {im.aspect, m, 0, 1}; b.dstOffsets[1] = ext(m);
            vkCmdBlitImage(c, im.img, VK_IMAGE_LAYOUT_GENERAL, im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_LINEAR); barrierAll(c);
        }
    }, ("a texture of " + std::to_string(im.w) + " x " + std::to_string(im.h)).c_str()); } catch (...) { destroy(own); throw; }
    lap(2); destroy(own); lap(3); imageMs[4] += bytes / 1048576.0;
}

static void writeSlot(VkDevice dev, VkDescriptorSet set, uint32_t binding, uint32_t slot, VkDescriptorType t, VkImageView v) {
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w.dstSet = set; w.dstBinding = binding; w.dstArrayElement = slot; w.descriptorCount = 1; w.descriptorType = t; w.pImageInfo = &ii;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
}
static uint32_t take(std::vector<uint32_t>& f, const char* what) { if (f.empty()) throw Error(Err::OutOfMemory, std::string("too many ") + what); uint32_t s = f.back(); f.pop_back(); return s; }
uint32_t Gpu::addTexture(const Image& im) { uint32_t s = take(freeTex_, "textures"); writeSlot(dev, set, 0, s, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, im.view); return s; }
uint32_t Gpu::addTexture3D(const Image& im) { uint32_t s = take(freeTex3D_, "volume grids"); writeSlot(dev, set, 2, s, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, im.view); return s; }
void Gpu::setTexture(uint32_t s, const Image& im) { writeSlot(dev, set, 0, s, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, im.view); }
void Gpu::removeTexture(uint32_t s, bool is3D) { if (!lost) writeSlot(dev, set, is3D ? 2 : 0, s, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, blank_[is3D].view); (is3D ? freeTex3D_ : freeTex_).push_back(s); }
uint32_t Gpu::addStorageImage(const Image& im) { uint32_t s = take(freeStorage_, "storage images"); writeSlot(dev, set, 3, s, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, im.view); return s; }
void Gpu::removeStorageImage(uint32_t s) { freeStorage_.push_back(s); }

} // namespace tb
