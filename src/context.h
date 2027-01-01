#pragma once
#include "core/gpu.h"
#include "core/graph.h"
#include "render/denoiser.h"
#include "render/luts.h"
#include "render/renderer.h"
#include "render/video.h"
#include "scene/scene.h"
#include "tambora.h"
#include "vm_test.h"
#include <memory>
// Buffer that also goes away when a later member of the context fails to construct
struct OwnedBuffer : tb::Buffer { tb::Gpu& g; OwnedBuffer(tb::Gpu& g, tb::Buffer b) : tb::Buffer(b), g(g) {} ~OwnedBuffer() { if (!g.lost) g.destroy(*this); } };
struct tbContext {
    tb::Gpu gpu;
    tb::Graph graph;
    tb::VmTest vmTest{gpu, graph};
    OwnedBuffer luts;
    // Replacing these together keeps all references valid, even if allocation fails.
    struct RenderState {
        tb::Scene scene;
        tb::Renderer renderer;
        RenderState(tb::Gpu& gpu, tb::Graph& graph, const tb::Buffer& luts)
            : scene(gpu, graph), renderer(gpu, graph, scene, luts) {}
    };
    std::unique_ptr<RenderState> state;
    struct { std::unique_ptr<tb::Oidn3> oidn; std::unique_ptr<tb::Detailer> detailer; } filmTest; // tbTestFilmDenoiser
    std::unique_ptr<tb::Video> video; // the open one; it goes on when the scene is exchanged
    explicit tbContext(const tb::Gpu::Options& o) : gpu(o), graph(gpu), luts(gpu, tb::Luts::bake(gpu, graph)),
        state(std::make_unique<RenderState>(gpu, graph, luts)) {}
    ~tbContext() { gpu.checkLost(); }
    void testTriangle(uint32_t w, uint32_t h, float* rgba);
    void testBsdf(uint32_t mode, const void* cases, uint32_t count, uint32_t samples, uint32_t w, uint32_t h, uint32_t cols, uint32_t seed, float* out, uint32_t words, float* ms);
};
