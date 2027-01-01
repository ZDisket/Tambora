// What the real-time tiers expect from a denoiser of separate diffuse and specular light. Backends: NRD (denoise_nrd.cpp), own filter (realtime.cpp).
#pragma once
#include "core/graph.h"
#include <future>
#include <memory>
namespace tb {
struct DenoiseFrame {
    uint32_t index; bool restart, confidence;                       // index grows by one per frame ; confidence: the image of that name is valid
    float worldToView[16], viewToClip[16], worldToViewPrev[16], viewToClipPrev[16]; // column-major, without jitter
    float jitter[2], jitterPrev[2], range;                          // pixels ; depth beyond range is background
};
// motion: previous minus current position, xy in picture sizes, z in view depth ; normal: packed normal and roughness ; light: rgb + hit distance in the backend's own packing
struct DenoiseImages { const Image *motion, *normal, *depth, *diffuse, *specular, *outDiffuse, *outSpecular, *confidence; }; // confidence: 0 history is worthless .. 1 as good as ever
struct DenoiserBackend { virtual ~DenoiserBackend() = default; virtual void record(Graph& gr, const DenoiseFrame& f, const DenoiseImages& im) = 0; };
enum class NrdKind { Relax, Reblur };
// Open Image Denoise 3: from a noisy picture of w x h pixels with its guides (one buffer, laid out in rt_oidn.comp) to a clean one of W x H, with a history of its own
struct Oidn3 {
    Buffer in, out; uint32_t w = 0, h = 0, W = 0, H = 0; bool fast = false, counts = false; /* counts: its network wants to know how many samples each pixel has */ virtual ~Oidn3() = default;
    virtual void resize(uint32_t w, uint32_t h, uint32_t W, uint32_t H) = 0;                       // throws when it does not fit
    virtual void record(VkCommandBuffer c, float jitterX, float jitterY, bool restart) = 0;        // reads `in`, writes `out`
    virtual uint64_t kept(uint32_t& step) { step = 0; return 0; }                                  // after record(): address of the 4 half floats a pixel that it keeps of this frame, and the pixels from row to row ; 0: not told
};
uint32_t oidn3Speed(Gpu& g); // tbInfo.oidn3
bool oidn3Counts(); // the network for saved animations with 8 to 32 samples is there
std::unique_ptr<Oidn3> makeOidn3(Gpu& g, bool fast, std::string& why, bool counts = false); // fast: a little less exact, for the 3D view
// A second network for saved animations, after Open Image Denoise 3 with its weights for 8 to 32 samples: compares its picture with the noisy one and the guides and puts back detail, straightens edges, calms what flickers (ignis.cpp)
struct Ignis { float exposure = 0; /* tests: instead of its own */ virtual ~Ignis() = default; virtual void resize(uint32_t w, uint32_t h) = 0; virtual void passes(Graph& gr, Oidn3& d, bool restart, std::function<uint64_t(uint32_t&)> kept = {}) = 0; }; // changes d.out in place ; kept: instead of Oidn3::kept (tests)
std::unique_ptr<Ignis> makeIgnis(Gpu& g, const std::string& weights, std::string& why); const std::string& ignisFile(); // its weights, empty: none (denoise_oidn3.cpp)
struct Oidn3Start { std::unique_ptr<Oidn3> made; std::string why; bool tight = false; }; // tight: only GPU memory was missing
std::future<Oidn3Start> startOidn3(Gpu& g, bool fast, uint32_t w, uint32_t h, uint32_t W, uint32_t H); // the same on another thread, at this size and with its kernels compiled ; needs Gpu::sideQueue
// nullptr when the library is missing or unusable ; why: one line for the log
std::unique_ptr<DenoiserBackend> makeNrd(Gpu& g, uint32_t w, uint32_t h, NrdKind kind, std::string& why);
}
