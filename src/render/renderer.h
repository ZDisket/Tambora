// Frame orchestration for all tiers.
#pragma once
#include <cstdlib>
#include <map>
#include <set>
#include <functional>
#include <future>
#include "render/denoise.h"
#include "core/shaders.h"
#include "scene/scene.h"
#include "realtime.h"
namespace tb {
gpu::Affine camInverse(const gpu::Affine& a);
class Renderer {
public:
    Renderer(Gpu& g, Graph& gr, Scene& s, const Buffer& luts);
    ~Renderer();
    void takePipelines(Renderer& old) { if (&g_ == &old.g_) { pipes_.swap(old.pipes_); standIns_.swap(old.standIns_); } oidn_.take(old.oidn_); } // pipelines belong to Gpu::shaders
    // Call before recording a frame or sample: true when a general stand-in was replaced by the exact pipeline, so that a frame recorded earlier
    // (and replayed) has to be recorded again. Pictures are the same either way; the exact one is faster.
    bool swapPipelines();
    void takeBuffers(Renderer& old); // into a new renderer: the buffers per pixel, without what is in them, when they are small. Making and freeing them takes 10 ms
    void begin(const tbSettings& s);
    void prepare(); // starts compiling the large tier 3 kernels for the materials set so far, in the background
    uint32_t samples(uint32_t count); // returns samples done so far
    void end();
    uint32_t prepareView(const tbSettings& s);
    const uint16_t* viewPicture() { return static_cast<const uint16_t*>(viewData(false)); } const uint32_t* viewPacked(uint32_t* words, bool* alpha); const void* viewData(bool packed); void readView(uint16_t* out);
    const Buffer* viewSource(); const uint16_t* videoFrame(class Video& v); // the finished picture into the video -> the small one, until the next call
    void readPass(uint32_t pass, uint32_t channels, float* out); void readPasses(uint32_t count, const uint32_t* passes, const uint32_t* channels, const float** data, int* status);
    const tbSettings& settings() const { return set_; }
    struct Plan { // what decides the kernels of a render (warm.cpp)
        uint32_t tier = 2; std::vector<uint32_t> vm, trace, cut, vol, disp; // values for the kernels by what they run (Scene::Runs): surfaces, alpha programs, tinted glass, media, displacement
        bool live = false, finalRender = true, motion = false, perspective = true, raster = true, glass = false, emit = false, lightGroups = false, sss = false, catcher = false, reconstruct = false, dataPasses = false, adapt = false, media = false, extinct = true;
        bool upscale = false, sharpen = false, blur = false; // real time: FSR upscaling (upscale.cpp), depth of field (rtBlur)
        bool still = false, parks = false; // stills of tiers 1 and 2 that end later bounces in the light cache (stillCache) ; paths of several samples followed together (parked.cpp)
        void mayPark(const GpuCaps& c) { parks = c.recordsAgain && (tier == 3 || (sss && media)); } // when tier, sss and media are known
        bool scene = false, world = false, displace = false, fibres = false; // scene: also the kernels of Scene::commit and the rasters
    };
    static std::vector<PipeDesc> wanted(const Plan& p);
    struct NoWait { // while a 3D view renders (RTS_NO_WAIT) a missing shader ends the call: Blender's window stands still for as long as it takes. Not while the scene is brought up to date, which must not stop halfway
        Renderer& r; explicit NoWait(Renderer& x); ~NoWait();
    };
    uint32_t samples_(uint32_t count);
    static GfxDesc visDesc(int kind, const std::vector<uint32_t>& spec);    // the visibility raster: 0 opaque, 1 alpha, 2 back faces
    static GfxDesc shadowDesc(int kind, const std::vector<uint32_t>& spec); // shadow maps of tier 0: 0 opaque, 1 alpha, 2 tinted glass, 3/4 clustered opaque/alpha
    static GfxDesc kbufDesc();                                               // crossings of media
    static GfxDesc fibreDesc(bool cloud, bool shadow, bool back, bool alpha, const std::vector<uint32_t>& spec);
    static const std::vector<std::pair<PipeDesc, Prio>>& generalSet(); // with the priority to prepare it at
    Plan plan() const;
    bool oidn3Runs() const { return rt_ && rt_->oidn; }
    uint32_t starting() const { return !rt_ || !rt_->coming.valid() ? 0 : rt_->came() ? 2 : 1; } // tbInfo.starting
    uint32_t historyAge() const { return gather_ ? past_.valid : rt_ && rt_->live && !rt_->drop ? rt_->age : 0; }
    uint32_t materialsCompiled() const { return matUsed_; }
    float samplesPerPixel() const { return w_ && h_ ? float(pixelSamples_ / ((double)w_ * h_)) : 0; }
private:
    Gpu& g_; Graph& gr_; Scene& sc_; const Buffer& luts_;
    tbSettings set_{}; gpu::Frame f_{};
    uint32_t w_ = 0, h_ = 0, done_ = 0, stride_ = 0; bool began_ = false;
    Buffer catPaths_, catHits_, catQ_; // shadow catchers: path state of the second loop
    Buffer frame_, film_, hits_, paths_, qA_, qB_, shadow_, counters_, resolve_, viewPack_, viewSmall_, sss_, sssQ0_, sssQ1_, t0Sss_;
    Image vis_, depth_; uint32_t visSlot_ = ~0u, depthTex_ = ~0u;
    std::map<std::string, VkPipeline> pipes_;
    struct Push { uint64_t frame, p[10]; uint32_t u[8]; };
    static_assert(sizeof(Push) == 120);
    VkPipeline pipe(const std::string& sh, const std::vector<uint32_t>& spec = {});
    VkPipeline loopPipe(); // loop mode of pt_shade.comp, or nothing while it is compiled in the background: its paths then go on in passes
    VkPipeline raster(const std::string& key, const GfxDesc& d); // a graphics pipeline for pipes_[key]
    std::set<std::string> standIns_; uint64_t seenGeneration_ = 0; // keys of pipes_ that hold a general variant while the exact one compiles
    void bind(VkCommandBuffer c, VkPipeline p, const Push& pu, VkPipelineBindPoint bp = VK_PIPELINE_BIND_POINT_COMPUTE);
    void full(const std::string& name, const std::string& sh, Push pu, std::vector<Graph::Ref> uses, const std::vector<uint32_t>& spec = {});
    void indirect(const std::string& name, const std::string& sh, Push pu, uint32_t slot, std::vector<Graph::Ref> uses, const std::vector<uint32_t>& spec = {});
    void indirect(const std::string& name, VkPipeline p, Push pu, uint32_t slot, std::vector<Graph::Ref> uses);
    // Compiled materials (matgen.h): the shaders that run material programs on a queue sorted by material (rt_gbuf, pt_shade) get
    // them compiled in, in parts of bounded size, made and compiled in the background; one choice for all of them within one budget, from
    // the entries per sort key of one frame (readCoverage). materialPass replaces the dispatch of such a shader right after its sort: the
    // interpreter `alt` alone, or the parts that are ready and the interpreter for the rest, each on the entries of its sort keys (the table
    // that rt_gbuf_parts.comp makes from the lists of the ready parts)
    struct MatShader {
        std::string alt; std::vector<uint32_t> spec; bool chosen = false, covered = false; // covered: the parts run every key
        std::vector<std::string> parts; std::vector<uint32_t> programs; std::vector<std::vector<uint32_t>> keys; uint32_t ready = 0; // ready: parts whose lists are written
        Buffer lists, tab, bins; uint32_t sites = 0; // bins: one frame's coverage, a slot per sorted dispatch
    };
    std::map<std::string, MatShader> mats_; std::vector<Buffer> matOld_; std::set<std::string> matQueued_;
    uint64_t matCode_ = 0, matSeen_ = ~0ull; double matBudget_ = -1, matPart_ = -1; bool matWant_ = false, matNew_ = false; std::vector<bool> matLoose_; uint32_t matFresh_ = 0 /* frames in a row whose programs nobody had compiled */, matUsed_ = 0; // matUsed_: most programs one pass of the last frame ran compiled (tbInfo)
    void materialPass(const std::string& name, const std::string& base, const std::string& alt, const std::vector<uint32_t>& spec, Push pu, uint32_t slot, bool wide, std::vector<Graph::Ref> uses);
    bool matChoose(); bool readCoverage();
    void allocate(); void release(); void holdDenoiser(); bool spare(); Gpu::Exported images_; Buffer images3_; bool lean_ = false, leanMedia_ = false; Gpu::Exported& images(); bool film3(); // the denoiser's pictures: taken at the start of a render, kept for the next frame ; lean_: spare() gave the buffers of the rays away
    std::vector<Buffer*> pixelBuffers();
    struct Run { uint32_t draw, first, count; }; // part of one draw of a list: instances first..first+count-1 of the remap table
    void drawList(VkCommandBuffer c, const Scene::DrawList& l, VkPipeline opaque, VkPipeline alpha, uint32_t tile, VkDeviceAddress frame, uint64_t extra = 0, const std::vector<Run>* runs = nullptr);
    void drawFibres(VkCommandBuffer c, const Scene::DrawList& l, size_t i, uint32_t tile, VkDeviceAddress frame, uint32_t first, uint32_t count); // fibres.cpp
    void rasterVis(int list);
    // camcull.cpp: the triangles that the camera sees
    struct CamCull { Buffer chunks, slotBuf, boxes, seen, todo, seenList, todoList, tris, counts, first, list, cmds, hzb; struct Part { uint32_t draw, slot, slots; bool alpha; }; std::vector<Part> parts; uint32_t chunkCount = 0, slotCount = 0; uint64_t key = 0, uploaded = ~0ull; } cam_; // parts: what is drawn one after the other, slots == 0: a draw of the list as it is (strands)
    void camClusters(); void camVis(); void freeCamCull();
    void lightShapes();
    void setupLights(uint32_t sample); void rasterShadows(); void glassTint(); void tier0Sample();
    std::vector<gpu::ShadowTile> tiles_; uint64_t cullNote_ = ~0ull; // the shadow views of this frame, for culling
    std::vector<std::vector<Run>> tileRuns(const Scene::DrawList& l, bool nearClip, uint64_t* all = nullptr, uint64_t* kept = nullptr, const std::vector<uint8_t>* only = nullptr) const; // tier0.cpp
    Image atlas_, tint_; uint32_t tintSlot_ = ~0u, atlasSlot_ = ~0u, atlasSize_ = 0, tileRes_ = 0, tileGrid_ = 1, tileCount_ = 0; Buffer lightBuf_, camLights_, color_, req_, ao_, color1_, req1_, hits1_;
    void pathTraceSample(uint32_t count); void bounceLoop(const Buffer& hits, const Buffer& paths, const Buffer& queue, uint32_t first = 0); /* first: bounces the paths have behind them */ void sssAllocate(); void sssWalk(const Push& pu, const Buffer& out, const Buffer& paths, const Buffer& hits, uint32_t exits = 0); /* exits: the counter of the queue `out` */ void dataPasses(); void args(uint32_t mode);
    // shadows.cpp: clusters_: shadow casting triangle clusters, opaque and with a fragment test
    Buffer chunks_, boxes_, shadowIdx_, recv_, draws_, drawCounts_, hzb_, fchunks_, fboxes_, fdraws_, fcounts_; struct FibreSlot { uint32_t draw, mesh, firstChunk, chunks, cap, offset, box; }; std::vector<FibreSlot> fslots_; uint32_t fTotal_ = 0; uint32_t chunkCount_ = 0, clusters_[2] = {}; uint64_t clusterVersion_ = 0; std::vector<uint32_t> turns_, order_; uint32_t orderSeed_ = 0; void shadowClusters(); void rasterShadows(bool back); void freeShadows();
    // adaptive.cpp
    uint64_t pixelSamples_ = 0;
    bool spread_ = false; Buffer scatter_, rest_; uint64_t activeParts_ = 0; uint32_t restActive_ = 0; bool spread(); void mergeParts(); /* samples where the noise is, for the sharp ray and for the rest of a sample apart (rest_) */ bool judged_ = false; bool judge(); // stop pixels where the denoised halves of the samples agree
    Buffer adapt_; uint32_t minSamples_ = 0, nextCheck_ = 0, active_ = 0; // active_: pixels that still take samples
    std::vector<uint32_t> traceSpec_, shadowSpec_;
    void warm(); // warm.cpp
    void beginAdaptive(); bool adaptive(); void adaptiveResult();
    Buffer qC_, keys_, bins_; const Buffer& sorted(const Buffer& in, const Buffer& hits, const std::string& name); void shade(const Buffer& in, const Buffer& out, const Push& pu, const Buffer& hits, const Buffer& paths, bool sort); // sorted queue, its keys, counts per key
    static constexpr uint32_t kRing = 32; static constexpr VkDeviceSize kFrameStride = (sizeof(gpu::Frame) + 255) & ~255ull; uint32_t ring_ = 0, batch_ = 1; // frame constants of the samples in one submission
    VkDeviceAddress frameAddr() const { return frame_.addr + (ring_ + (twin_ ? kRing : 0)) * kFrameStride; }
    bool twin_ = false; // recording the paths that see shadow catchers only; their constants lie in the second half of frame_
    Buffer history_[2];
    bool reconstruct_ = false, filtered_ = false, validHistory_ = false;
    uint32_t lastFrame_ = 0;
    uint64_t lastLook_ = 0, lastLampRevision_ = 0;
    void reconstruct();
    struct Gathered { Buffer buf[2]; bool valid = false, blur = false; uint64_t posed = 0; } past_, pastClean_; /* light before the denoiser, pictures after it */ bool gather_ = false, gathered_ = false; Buffer poses_; void gather(Gathered& G, const Buffer* clean, VkDeviceSize at, Oidn3* next = nullptr, Push* look = nullptr); /* look: only what each pixel shows and where that was a frame ago */ uint32_t base_ = 0; bool seenValid_ = false, restart_ = false; Buffer seen_[2], change_; void more(); void enough(); /* denoiser 12: samples of every pixel ; more for those that need them */ std::unique_ptr<Oidn3> film3_; bool oidnFast_ = false, steady_ = false, next3_ = false; bool steady(const Buffer& out, VkDeviceSize at); /* denoiser 12 */ void middle(); bool midDone_ = false; gpu::Affine midPrev_{}; gpu::vec4 midPrevFrustum_{}; Buffer midTable_; std::vector<gpu::Affine> mid_, midOpen_; gpu::Affine midCam_{}; gpu::vec4 midFrustum_{}; // denoiser 8: the light of the frames before under the samples of this one (gather.cpp)
    Denoiser oidn_; std::vector<float> clean_; void denoise(); // clean_: denoised combined image, empty when there is none
    Buffer stage_; // one host-cached transfer destination, shared by all resolved passes
    struct PassSource { uint32_t a = 0, b = 0, mode = 0, from = 0, post = 0; bool light = false, host = false; }; PassSource passSource(uint32_t pass, uint32_t ch) const; // film slots of a pass ; post: 1 depth, 2 mist, 3 UV ; light: scaled by the exposure ; host: needs work on the processor
    void readHost(uint32_t pass, uint32_t ch, float* out); Buffer used_; uint32_t usedBits_[4] = {}; bool usedKnown_ = false; // which film slots hold anything but zero
    std::vector<float> readback_; // fallback when a single image exceeds the staging limit
    const float* resolveView(uint32_t a, uint32_t b, uint32_t mode, std::vector<float>& fallback, uint64_t images = 0); // images: mode 11 only
    void resolve(uint32_t a, uint32_t b, uint32_t mode, std::vector<float>& t);
    bool rtLists(uint32_t direct) const; bool rtLowres() const; void rtLightsSetup(gpu::RtFrame& rf, bool lists, bool fresh); void rtLowresPass(uint32_t mode); void rtTilesBuild(); // rt_lights.cpp: light lists per tile, lighting at half resolution
    std::unique_ptr<RtState> rt_; void rtAllocate(); void rtUpscale(bool changed); void rtBlur(); bool stillCache() const; void rtArgs(uint32_t from, uint32_t to); void rtStep(uint32_t from); void rtWavefront(const char* what, const Buffer& paths, const Buffer& queue, uint32_t cnt, const Buffer& film, uint32_t maxSegments = 64, bool cache = false, bool ready = false); void rtSample(); uint32_t rtSegments() const, walkBounces() const; void rtDeep(uint32_t from, uint32_t to); void rtBegin(); bool rtLive() const { return rt_ && rt_->live; } // realtime.cpp
    // Passes that wait to run side by side with later ones that do not touch their data (Graph::join); they keep their order among themselves
    std::vector<std::function<void()>> beside_; void later(std::function<void()> f); void beside(); /* the first of them joins the pass just queued */ void besideAll(); // what is left, on its own
    // participating media (volumes.cpp)
    Buffer stacks_, stacksNee_; bool passThrough_ = false; /* media only dim and glow along the next paths, nothing scatters */ void mediumInit(const Push& pu); void mediumStep(const Push& pu, const Buffer& in, const Buffer& out, const Buffer& hits, const Buffer& paths, const Buffer& film);
    void mediumStacks(const Push& pu, const Buffer& queue, const Buffer& paths); // for paths that start anywhere; the queue length is in counter 3
    bool finalRender() const { const uint32_t d = set_.denoiser; return !(d == 1 || (d >= 4 && d <= 6) || d == 10 || (set_.samples < 8 && (d == 0 || d == ~0u))); }
    bool glow() const { return sc_.hasMedia() && !sc_.mediaCameraOnly; } // do rays that left the camera's path meet media?
    bool dims() const { return sc_.hasMedia() && sc_.mediaExtinct; } // media that absorb or scatter: tiers 1 and 2 weigh the first surface by what they leave of it
    bool wholePaths() const { return set_.tier == 3; }
    void cameraMedia(); void mediumShadow(const Push& pu); void mediumSplit(); Buffer kbuf_, volHalf_; void tier0Volumes();
    void setFrame(uint32_t sample);
    // Tier 3, opt-in. Each path slot belongs to one sample of one pixel.
    uint32_t streams_ = 1;
    VkDeviceSize sBase_ = 0;
    // parked.cpp: the last paths of a sample wait for those of others. at: the bounce where the sample before let them wait ; from: the first of those bounces ; parts: first slot and number for each sample ; clean: `film` holds zeros ; off: not in this render ; one: a 3D view asks for a single sample and shows it
    struct Parked { Buffer paths, hits, stacks, ids, queue, film, frame, left; uint32_t room = 0, used = 0, at = ~0u, from = ~0u, stride = 0, pixels = 0; bool clean = false, off = false, one = false; std::vector<std::pair<uint32_t, uint32_t>> parts; } parked_;
    bool parks(); bool park(uint32_t bounce, const Buffer& hits, const Buffer& paths, const Buffer& queue); void followParked(uint32_t open); void freeParked();
    void allFilm() { if (!parked_.used) return; if (parked_.parts.size() < 2) parked_.off = true; /* one sample at a time is asked for: there is nothing to wait for */ followParked(done_); } // before the film is read
    Buffer wfilm_;
    const Buffer& pathFilm() const { return wfilm_ ? wfilm_ : film_; }
    uint32_t waveSize(uint32_t end) const;
    std::vector<uint32_t> vmSpec() const { return sc_.spec(Scene::Runs::Surface); }
    std::vector<uint32_t> alphaSpec() const { return sc_.spec(Scene::Runs::Alpha); }
    std::vector<uint32_t> volSpec() const { return sc_.spec(Scene::Runs::Volume); }
};
} // namespace tb
