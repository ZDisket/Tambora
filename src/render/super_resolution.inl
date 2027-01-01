// SPDX-License-Identifier: GPL-3.0-or-later
// Optional, separately installed Vulkan super-resolution provider. No SDK import library here.
// All passes use the same Vulkan GPU, queue, and GENERAL layout as Tambora.
#include "realtime.h"
namespace tb {
using namespace gpu;
void Renderer::dropSR() {
    if (sr_.module) g_.destroy(viewSmall_);
    if (sr_.session) sr_.close(sr_.session);
    for (int k = 0; k < 5; ++k) {
        if (sr_.slot[k] != ~0u) g_.removeStorageImage(sr_.slot[k]);
        g_.destroy(sr_.image[k]);
    }
#ifdef _WIN32
    if (sr_.module) FreeLibrary((HMODULE)sr_.module);
#endif
    sr_ = SR{};
}
static void checkSR(uint32_t result, const char* operation) {
    if (result) {
        char why[120];
        std::snprintf(why, sizeof why, "DLSS %s failed (NGX 0x%08x)", operation, result);
        throw Error(Err::Generic, why);
    }
}
void Renderer::startSR() {
    if (!wantsSR()) return;
    const uint32_t W = set_.outputWidth, H = set_.outputHeight;
    if (((set_.tier || wantsRR()) && !rtLive()) || f_.cam.type > CAM_ORTHO || sc_.hasCatcher ||
        (f_.flags & FR_TRANSPARENT_FILM) || W < w_ || H < h_ || W > w_ * 3 || H > h_ * 3 ||
        W > 32768 || H > 32768 || w_ < 32 || h_ < 32)
        throw Error(Err::BadArgument, "DLSS incompatible size, camera, film, or rendering mode");
    if (sr_.session) {
        sr_.reset |= !rtLive() || set_.resetHistory == 1;
        if (sr_.reset) sr_.valid=false;
        return;
    }
#ifndef _WIN32
    throw Error(Err::BadArgument,"DLSS provider requires Windows");
#else
    const auto base = win::environment(L"LOCALAPPDATA");
    if (base.empty()) throw Error(Err::Generic, "DLSS provider directory unavailable");
    VkPhysicalDeviceProperties info{};
    vkGetPhysicalDeviceProperties(g_.phys, &info);
    if (info.vendorID != 0x10de) throw Error(Err::BadArgument, "DLSS requires NVIDIA RTX");
    // Account for output, guides and room for driver-owned feature state before creating it.
    const uint64_t guides = uint64_t(w_) * h_ * (wantsRR() ? 18 : 16), out = uint64_t(W) * H * 8;
    if (g_.headroom() < guides + 2*out + ((wantsRR() ? 224ull : 96ull)<<20))
        throw Error(Err::OutOfMemory,"DLSS: out of GPU memory for reconstruction and driver history");
    try {
        const std::string folder = base + "\\Tambora\\DLSS\\5.3\\";
        const auto load = [&](const char* name) {
            return LoadLibraryExW(win::wide(folder + name).c_str(), nullptr,
                                  LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        };
        auto lib = load("tb_ngx6.dll");
        if (!lib && !wantsRR()) lib = load("tb_ngx5.dll");
        if (!lib) throw Error(Err::Generic, "DLSS provider is not installed");
        sr_.module = lib;
        using Open = uint32_t(*)(void**,VkInstance,VkPhysicalDevice,VkDevice,PFN_vkGetInstanceProcAddr,PFN_vkGetDeviceProcAddr,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
        using Create = uint32_t(*)(void*,VkCommandBuffer);
        auto open = reinterpret_cast<Open>(GetProcAddress(lib,"tbNgxOpen"));
        auto create = reinterpret_cast<Create>(GetProcAddress(lib,"tbNgxCreate"));
        sr_.close = reinterpret_cast<decltype(sr_.close)>(GetProcAddress(lib,"tbNgxClose"));
        sr_.eval = reinterpret_cast<decltype(sr_.eval)>(GetProcAddress(lib,"tbNgxEval"));
        sr_.evalRR = reinterpret_cast<decltype(sr_.evalRR)>(GetProcAddress(lib,"tbNgxEvalRR"));
        if ((wantsRR() && !sr_.evalRR) || !open || !create || !sr_.close || !sr_.eval) throw Error(Err::Generic, "DLSS provider ABI mismatch");
        checkSR(open(&sr_.session,g_.inst,g_.phys,g_.dev,vkGetInstanceProcAddr,vkGetDeviceProcAddr,
                     w_,h_,W,H,set_.antialiasing),"initialization");
        if (!sr_.session) throw Error(Err::Generic,"DLSS initialization returned no session");
        const VkFormat fmt[] = {VK_FORMAT_R16G16B16A16_SFLOAT,VK_FORMAT_R32_SFLOAT,VK_FORMAT_R16G16_SFLOAT,VK_FORMAT_R16G16B16A16_SFLOAT,VK_FORMAT_R16_SFLOAT};
        const char* name[] = {"DLSS HDR","DLSS depth","DLSS motion","DLSS output","DLSS specular distance"};
        for (int k = 0; k < (wantsRR()?5:4); ++k) {
            sr_.image[k] = g_.image(k == 3 ? W : w_, k == 3 ? H : h_, fmt[k], VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, name[k]);
            sr_.slot[k] = g_.addStorageImage(sr_.image[k]);
        }
        uint32_t status=0;
        g_.submit([&](VkCommandBuffer c){ status=create(sr_.session,c); Gpu::barrierAll(c); },"DLSS create");
        checkSR(status,"create");
        sr_.w=w_; sr_.h=h_; sr_.W=W; sr_.H=H; sr_.mode=set_.antialiasing; sr_.tier=set_.tier;
    } catch (...) { dropSR(); throw; }
#endif
}
void Renderer::evalSR() {
    if (!sr_.session) throw Error(Err::Generic,"DLSS session missing");
    VkImage im[8]{}; VkImageView iv[8]{};
    for(int k=0;k<4;++k){im[k]=sr_.image[k].img; iv[k]=sr_.image[k].view;}
    uint32_t status=0;
    g_.submit([&](VkCommandBuffer c){
        Gpu::barrierAll(c);
        if (wantsRR()) {
            const Image* guides[] = { &rt_->img[RtState::ODiff], &rt_->img[RtState::OSpec], &rt_->img[RtState::Diff], &sr_.image[4] };
            for (int k=0;k<4;++k) { im[4+k]=guides[k]->img; iv[4+k]=guides[k]->view; }
            status=sr_.evalRR(sr_.session,c,im,iv,-f_.jitter.x,-f_.jitter.y,sr_.reset ? 1u : 0u,
                              sr_.worldToView,sr_.viewToClip);
        } else status=sr_.eval(sr_.session,c,im,iv,-f_.jitter.x,-f_.jitter.y,sr_.reset ? 1u : 0u);
        Gpu::barrierAll(c);
    },"DLSS reconstruct");
    if (status) {dropSR();checkSR(status,"evaluation");}
    if (!sr_.valid) {
        const auto text = (wantsRR() ? "NVIDIA DLSS Ray Reconstruction active " : "NVIDIA DLSS SR active ") + std::to_string(w_) + "x" + std::to_string(h_) + " -> " +
                          std::to_string(sr_.W) + "x" + std::to_string(sr_.H);
        std::fprintf(stderr,"[tambora] %s\n",text.c_str());
    }
    sr_.reset=false; sr_.valid=true;
}
} // namespace tb
