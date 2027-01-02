// State of tiers 1 and 2 that outlives a frame
#pragma once
#include "core/gpu.h"
#include "denoiser.h"
#include "upscale.h"
#include "shared/rt_types.h"
namespace tb {
struct RtState {
    Buffer frame, frameTail, frameSharp, frameGlow, glow, pairs;                                              // constants
    Buffer surf[2], gbuf, di[2], gi[2], x2, rays, vis, emitK, tail, qG, hitsB, tailPaths, tailQ, mat, medT, medPaths, fog, fogHist[2]; // per pixel
    Buffer counters2, shadow2, probe, exits; /* exits: hits of the sharp paths in scenes with subsurface walks: walks from the G-buffer find theirs before the GI rays need hitsB */ bool deep = false; VkPipeline loop = VK_NULL_HANDLE; uint32_t sorted = 10; // for two path loops side by side (rtDeep) ; probe: how many paths of each loop are left after 12 and after 4 bounces ; sorted: an even number of bounces
    uint32_t w = 0, h = 0, groups = 0; // groups: light groups the tail film has room for
    // ---- real time only ----
    bool live = false, still = false; /* still: final renders whose later bounces end in the light cache */ Buffer steps, poses /* RtFrame::steps, poses */, sfilm, lit, color, dof /* rt_dof.comp: prepared pixels, then two sets of tiles */, taa[2], cache, cacheAcc, own[2], ownTmp[2]; uint32_t lw = 0, lh = 0; // own*: the fallback filter
    enum { Mv, Nr, Z, Diff, Spec, ODiff, OSpec, Conf, ImgCount }; Image img[ImgCount]; uint32_t slot[ImgCount] = {};
    uint32_t seq = 0, age = 0, flip = 0, denoiser = 0, dnKind = ~0u; bool drop = true; std::unique_ptr<DenoiserBackend> dn; // seq never restarts, so noise never repeats ; age: frames since the history began
    gpu::Affine camPrev{}, w2cPrev{}; gpu::vec4 frustumPrev{}; gpu::vec2 jitterPrev{}; uint64_t version = 0, look = 0, insts = 0, lights = 0, reshaped = 0, paint = 0; uint32_t instCount = 0, lightCount = 0, triCount = 0, tier = 0, quiet = 8; bool said = false, conf = false; // quiet: frames since something moved ; conf: last frame wrote the confidence image
    Buffer quads, pick; bool dupMade = false; // last frame produced a duplication map
    Buffer tiles, tileOf, litLow; uint32_t tw = 0, th = 0; bool low = false; // light lists per 8 x 8 tile and the list of each pixel (rt_lights.cpp) ; low: lighting at half resolution this frame ; litLow: its resampled light in stills (real time: lit)
    std::unique_ptr<Oidn3> oidn; std::string oidnWhy; std::future<Oidn3Start> coming; /* oidn, on its way */ Buffer clean; /* its picture at the size of the view */ Upscaler up; uint32_t aa = 0; // aa: tbSettings.antialiasing of the last frame
    bool came() const { return coming.valid() && coming.wait_for(std::chrono::seconds(0)) == std::future_status::ready; } void take(bool strict = false) /* strict: no room for it is an error, not a reason for another denoiser */ { Oidn3Start s = coming.get(); if (strict && s.tight) throw Error(Err::OutOfMemory, s.why); oidn = std::move(s.made); oidnWhy = std::move(s.why); if (!oidn) logf("%s: using REBLUR", oidnWhy.c_str()); }
    void releaseLive(Gpu& g); void release(Gpu& g); void destroy(Gpu& g); std::vector<Buffer*> pixel(); // the buffers per pixel that stills use
    void forget() { drop = true; conf = dupMade = false; version = look = insts = lights = 0; age = 0; quiet = 8; } // the buffers serve another scene
};
}
