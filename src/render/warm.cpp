// Compiles the pipelines a render needs at the same time instead of one after the other at first use. The list only has to be nearly right:
// a pipeline that is missing here is still made by pipe().
#include "render/renderer.h"
#include "core/shaders.h"
#include <set>
#include <chrono>
#include <cstdlib>
#include <future>
#include <mutex>
#include <condition_variable>
namespace tb {
// What decides the kernels of a render, without a scene: warm() fills it from the scene, preparation from what the add-on knows.
std::vector<PipeDesc> Renderer::wanted(const Plan& P) {
    std::vector<PipeDesc> want; auto add = [&](const char* s, bool vm) { want.push_back(PipeDesc::compute(s, vm ? P.vm : std::vector<uint32_t>{})); };
    auto ray = [&](const char* s, const std::vector<uint32_t>& sp) { want.push_back(PipeDesc::compute(s, sp)); };
    if (P.scene) { // preparation: also what Scene::commit runs, and the small kernels without specialisation (one pipeline each, for every scene)
        if (P.emit) { add("emissive.comp", true); add("lamp_gain.comp", true); } if (P.world) add("bake_world.comp", true); if (P.displace) ray("displace.comp", P.disp);
        for (const char* k : {"film_resolve.comp", "film_resolve.comp:PACK", "film_resolve.comp:VIEW", "view_pack.comp", "film_used.comp", "env_prefilter.comp", "mesh_live.comp", "mesh_live.comp:NORMALS", "curve_tess.comp", "curve_tess.comp:ATTR", "curve_tess.comp:BUILD", "curve_tess.comp:FRAME",
                              "adapt.comp", "data_passes.comp", "vis_resolve.comp", "pt_args.comp", "pt_sort.comp", "pt_sss.comp", "pt_lightvis.comp", "pt_medium_init.comp", "pt_medium_init.comp:QUEUE", "pt_reconstruct.comp", "pt_init.comp:RASTER",
                              "rt_args.comp", "rt_cache.comp", "rt_change.comp", "rt_compose.comp", "rt_cross.comp", "rt_di_init.comp", "rt_gi_init.comp", "rt_fog.comp", "rt_own.comp", "rt_pack.comp", "rt_taa.comp", "rt_oidn.comp", "rt_oidn.comp:OUT", "rt_step.comp", "rt_tiles.comp", "rt_lowres.comp", "rt_quads.comp", "rt_dup.comp", "rt_empos.comp",
                              "fsr3.comp", "fsr3.comp:PREPARE", "fsr3.comp:LUMA", "fsr3.comp:PYRAMID", "fsr3.comp:SHADING", "fsr3.comp:REACT", "fsr3.comp:INSTABILITY", "fsr3.comp:ACCUMULATE", "fsr3.comp:ACCUMULATE_SHARP", "fsr3.comp:SHARPEN", "fsr3.comp:ALPHA", "t0_ao.comp", "t0_composite.comp", "t0_composite.comp:MEDIA", "t0_sss.comp"}) add(k, false);
    }
    if (P.scene && (P.tier == 1 || P.tier == 2) && !P.live) add(P.still ? "pt_shade.comp:STILL_LOOP" : "pt_shade.comp:LOOP", true); // loopPipe() asks for it when a scene needs it
    if (P.scene) { // rasters, made at first draw
        if (P.tier == 0 || P.raster) { for (int k = 0; k < 5; k++) want.push_back(PipeDesc::raster(visDesc(k, k % 3 ? P.trace : std::vector<uint32_t>{}))); for (auto k : {"cam_cull.comp", "cam_cull.comp:BOXES", "cam_cull.comp:TRIS", "cam_cull.comp:COUNT", "cam_cull.comp:EMIT", "cam_hzb.comp", "cam_hzb.comp:REDUCE"}) add(k, false); }
        if (P.tier == 0) {
            for (int k = 0; k < 5; k++) want.push_back(PipeDesc::raster(shadowDesc(k, k == 0 || k == 3 ? std::vector<uint32_t>{} : k == 2 ? P.cut : P.trace)));
            for (auto k : {"shadow_cull.comp", "shadow_cull.comp:BOXES", "shadow_cull.comp:FBOXES", "shadow_cull.comp:FIBRE", "shadow_hzb.comp", "shadow_hzb.comp:REDUCE", "t0_receivers.comp", "t0_receivers.comp:MIPS"}) add(k, false);
        }
        if (P.media) { want.push_back(PipeDesc::raster(kbufDesc())); ray("vol_bounds.comp", P.vol); }
        if (P.fibres) for (int f = 0; f < 16; f++) { const bool alpha = f & 8; if ((f & 4) && (!alpha || (f & 2))) continue; want.push_back(PipeDesc::raster(fibreDesc(f & 1, f & 2, f & 4, alpha, alpha ? P.trace : std::vector<uint32_t>{}))); }
    }
    if (P.tier == 0) {
        add(P.media ? "t0_shade.comp:MEDIA" : "t0_shade.comp", true);
        if (P.media) { ray("t0_volume.comp", P.vol); ray("t0_volume.comp:FILL", P.vol); }
        return want;
    }
    const bool realtime = P.tier != 3, live = P.live && realtime, glass = P.glass;
    const std::vector<uint32_t>& shadow = glass ? P.cut : P.trace;
    if (realtime) {
        add(live ? "pt_shade.comp:CACHE" : P.still ? "pt_shade.comp:STILL" : "pt_shade.comp", true); // the expensive material interpreters together; rt_temporal is needed on the first camera move
        // Older shader bundles implement only the unsorted G-buffer.
        static const bool sortedGbuf = [] {
            if (std::getenv("TAMBORA_NO_RT_SORT")) return false;
            try { findShader("rt_gbuf.comp:SORTED"); return true; }
            catch (const Error&) { return false; }
        }();
        add("rt_hit.comp", true); add(sortedGbuf ? "rt_gbuf.comp:SORTED" : "rt_gbuf.comp", true); add("rt_shade.comp", true);
        if (live) ray("rt_temporal.comp", P.trace);
        if (live && P.blur) for (uint32_t k = 0; k < 4; k++) want.push_back(PipeDesc::compute("rt_dof.comp", {k}));
        if (live && P.upscale) for (const char* k : {"fsr3.comp", "fsr3.comp:PREPARE", "fsr3.comp:LUMA", "fsr3.comp:PYRAMID", "fsr3.comp:SHADING", "fsr3.comp:REACT", "fsr3.comp:INSTABILITY", P.sharpen ? "fsr3.comp:ACCUMULATE_SHARP" : "fsr3.comp:ACCUMULATE", "fsr3.comp:SHARPEN", "fsr3.comp:ALPHA"}) add(k, false);
        ray("rt_vis.comp", P.trace); ray("rt_shadow.comp", P.trace); ray("pt_shadow.comp", P.trace);
        if (P.emit) add("rt_emit.comp", true);
        if (!live) {
            add("pt_sort.comp", false);
            if (P.lightGroups) add("rt_shade.comp:GROUPS", true);
            if (P.sss) { add("pt_sss.comp", false); if (P.still) add("pt_shade.comp", true); /* sharp paths then do without the light cache (rtWavefront) */ }
            if (P.sss || P.catcher) { add("pt_args.comp", false); if (glass) ray("pt_shadow.comp:GLASS", shadow); }
        }
    } else {
        add("pt_shade.comp", true); add("pt_sort.comp", false); ray(glass ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", shadow);
        if (P.sss) add("pt_sss.comp", false);
        add("pt_args.comp", false);
        if (P.reconstruct) add("pt_reconstruct.comp", false);
        if (P.raster) add("pt_init.comp:RASTER", false);
    }
    ray("pt_trace.comp", P.trace);
    if (!P.raster) ray("pt_init.comp", P.trace);
    if (P.emit) add("pt_emit.comp", true);
    add("film_resolve.comp", false);
    if (P.raster) add("vis_resolve.comp", false);
    if (P.dataPasses) { if ((P.tier == 1 || P.tier == 2) && !P.live && P.trace.size() > 4 && P.trace[4]) ray("data_passes.comp:TOSS", P.trace); else add("data_passes.comp", false); }
    if (P.adapt) add("adapt.comp", false);
    if (P.parks) { add("pt_park.comp", false); add("pt_park.comp:FILM", false); }
    if (P.media) { ray("pt_volume.comp", P.vol); if (P.extinct) ray("pt_vshadow.comp", P.vol);
        if (realtime && P.extinct) { add("rt_cross.comp", false); add("pt_medium_init.comp:QUEUE", false); if (P.finalRender) { ray("pt_volume.comp:SPLIT", P.vol); add("pt_medium_init.comp", false); add("pt_init.comp:RASTER", false); } else { ray("t0_volume.comp", P.vol); ray("t0_volume.comp:DIM", P.vol); add("rt_fog.comp", false); } }
        else if (realtime) { ray(P.perspective && !P.motion ? "t0_volume.comp" : "t0_volume.comp:RQ", P.vol); add("pt_medium_init.comp:QUEUE", false); ray("t0_volume.comp:FILL", P.vol); } else add("pt_medium_init.comp", false); }
    return want;
}

GfxDesc Renderer::visDesc(int kind, const std::vector<uint32_t>& spec) {
    GfxDesc d; d.vert = kind >= 3 ? "vis.vert:LIST" : "vis.vert"; d.frag = kind == 4 ? "vis.frag:LIST_ALPHA" : kind == 3 ? "vis.frag:LIST" : kind == 2 ? "vis.frag:BACK" : kind == 1 ? "vis.frag:ALPHA" : "vis.frag"; /* 3, 4: solid and cut-out triangles that camcull.cpp chose */ d.color = {VK_FORMAT_R32G32_UINT}; d.depth = VK_FORMAT_D32_SFLOAT; d.spec = spec; return d;
}
GfxDesc Renderer::shadowDesc(int kind, const std::vector<uint32_t>& spec) {
    GfxDesc d; d.vert = "vis.vert:SHADOW"; d.spec = spec;
    if (kind == 3) d.vert = "vis.vert:CLUSTER";
    if (kind == 4) { d.vert = "vis.vert:SHADOWA"; d.frag = "vis.frag:CLUSTER"; }
    if (kind == 2) { d.frag = "vis.frag:GLASS"; d.color = {VK_FORMAT_R16G16B16A16_SFLOAT}; d.depthClamp = true; d.tint = true; return d; } // depth clamp: no near plane here
    d.depth = VK_FORMAT_D32_SFLOAT; /* no depth clamp: near clipping must remove the emitting face a light point lies on; directional maps start outside the scene */ if (kind == 1) d.frag = "vis.frag:SHADOW"; return d;
}
GfxDesc Renderer::kbufDesc() { GfxDesc d; d.vert = "vol_kbuf.vert"; d.frag = "vol_kbuf.frag"; d.depthWrite = false; d.depthClamp = true; return d; }

// The general set: every pipeline that renders can ask for, at each general level (generalLevels in core/shaders.cpp), for all tiers and modes.
const std::vector<std::pair<PipeDesc, Prio>>& Renderer::generalSet() {
    static const std::vector<std::pair<PipeDesc, Prio>> all = [] {
        std::vector<std::pair<PipeDesc, Prio>> v; std::set<std::string> seen; uint32_t pass = 0;
        auto put = [&](const PipeDesc& d) { if (seen.insert(d.key()).second) v.push_back({d, pass == 0 ? Prio::GeneralFinal : pass == 1 ? Prio::GeneralLive : Prio::Rest}); };
        const auto& L4 = generalLevels(9);
        // order: F12 in Full first, then the viewport in real time, then the rest; smallest level first
        for (pass = 0; pass < 3; pass++) for (size_t l = 0; l < L4.size(); l++) for (uint32_t tier : {2u, 1u, 3u, 0u}) for (uint32_t c = 0; c < 64; c++) {
            Plan P; P.tier = tier; P.vm = P.trace = P.cut = P.vol = P.disp = L4[l];
            P.live = c & 1; P.finalRender = !(c & 1) && !(c & 2); P.raster = c & 4; P.glass = c & 8; P.perspective = c & 16; P.motion = !(c & 16) && (c & 32); P.extinct = c & 32;
            const uint32_t cls = tier == 2 && P.finalRender && !P.live ? 0 : (tier == 1 || tier == 2) && P.live ? 1 : 2; if (cls != pass) continue;
            P.emit = P.lightGroups = P.sss = P.catcher = P.reconstruct = P.dataPasses = P.adapt = P.media = P.scene = P.world = P.displace = P.fibres = true;
            for (auto& d : wanted(P)) put(d);
            if ((tier == 1 || tier == 2) && !P.live) { P.still = true; P.lightGroups = P.catcher = false; for (auto& d : wanted(P)) put(d); } // stills with the light cache
            if (pass == 0 && tier == 2 && c == 0) { // the rasters: visibility, shadow maps of tier 0, media crossings, hair and points
                for (int k = 0; k < 3; k++) { put(PipeDesc::raster(visDesc(k, k ? L4[l] : std::vector<uint32_t>{}))); put(PipeDesc::raster(shadowDesc(k, k ? L4[l] : std::vector<uint32_t>{}))); } for (int k = 3; k < 5; k++) put(PipeDesc::raster(visDesc(k, k == 4 ? L4[l] : std::vector<uint32_t>{})));
                put(PipeDesc::raster(kbufDesc()));
                for (int f = 0; f < 16; f++) { const bool alpha = f & 8; if ((f & 4) && (!alpha || (f & 2))) continue; put(PipeDesc::raster(fibreDesc(f & 1, f & 2, f & 4, alpha, alpha ? L4[l] : std::vector<uint32_t>{}))); }
            }
        }
        return v;
    }();
    return all;
}

static const bool hooked = [] { ShaderStore::generalSet = [] { std::vector<PipeDesc> v; for (auto& g : Renderer::generalSet()) v.push_back(g.first); return v; }; return true; }();

static void fill(Renderer::Plan& P, const Scene& s, bool now) { using R = Scene::Runs; P.vm = s.spec(R::Surface, now); P.trace = s.spec(R::Alpha, now); P.cut = s.spec(R::Glass, now); P.vol = s.spec(R::Volume, now); P.disp = s.spec(R::Displace, now); }

// Poll before begin(), while commit() and the previous picture still have different
// material sets. The store owns both the exact jobs and any compatible stand-ins.
uint32_t Renderer::prepareView(const tbSettings& s) {
    const uint32_t flags = sc_.pendingMaterialFlags();
    const bool lamps = std::any_of(sc_.lights.begin(), sc_.lights.end(), [](const auto& l) { return l.pc != ~0u; });
    Plan P;
    P.tier = g_.caps.rayQuery ? s.tier : 0u;
    fill(P, sc_, true);
    P.glass = (flags & gpu::MAT_REFRACTS) && s.glassShadows == 1;
    // The add-on resolves the automatic viewport denoiser to temporal at begin().
    const bool realtime = P.tier == 1 || P.tier == 2;
    const uint32_t d = realtime && s.denoiser == ~0u ? 1u : s.denoiser;
    P.finalRender = !(d == 1 || (d >= 4 && d <= 6) || d == 10 || d == 11 || (s.samples < 8 && (d == 0 || d == ~0u)));
    P.perspective = sc_.cam.type <= gpu::CAM_ORTHO;
    P.live = realtime && !P.finalRender && P.perspective; P.upscale = s.antialiasing == 2 && !((d == 10 || d == 11) && oidn3Runs()); /* until it has started, REBLUR and FSR do its work: rtBegin */ P.sharpen = s.upscaleSharpness > 0; P.blur = s.hasDof;
    P.motion = !P.live && (s.flags & gpu::FR_MOTION);
    P.raster = !(s.hasDof && !P.live && (sc_.cam.lensRadius > 0 || sc_.insts.empty())) && P.perspective && !(P.motion && (P.tier != 3 || sc_.hasFibres));
    P.emit = lamps || (flags & gpu::MAT_SPATIAL_EMISSION);
    P.lightGroups = s.lightGroupCount != 0;
    P.sss = flags & gpu::MAT_SSS;
    P.catcher = sc_.hasCatcher;
    P.reconstruct = P.tier == 3 && d == 7;
    P.dataPasses = P.reconstruct || (s.passMask & ~1u);
    P.adapt = s.noiseThreshold > 0 && (P.tier == 3 || ((P.tier == 1 || P.tier == 2) && s.noiseAfterDenoising));
    P.media = flags & gpu::MAT_HAS_VOLUME; P.extinct = sc_.pendingExtinction(); P.mayPark(g_.caps);
    const char* cache = std::getenv("TAMBORA_STILL_CACHE");
    P.still = realtime && !P.live && !P.lightGroups && !P.catcher && s.indirect > 1 &&
              (cache ? *cache == '1' : (s.flags & gpu::FR_LIGHT_CACHE) != 0);

    // Include only the scene programs this view needs. P.scene would queue
    // unrelated shadow, fibre and other variants for offline preparation too.
    auto jobs = wanted(P);
    if (sc_.pendingWorldProgram()) jobs.push_back(PipeDesc::compute("bake_world.comp", P.vm));
    if (flags & gpu::MAT_EMISSIVE) jobs.push_back(PipeDesc::compute("emissive.comp", P.vm));
    if (lamps || (P.emit && sc_.lights.empty())) jobs.push_back(PipeDesc::compute("lamp_gain.comp", P.vm)); // lamps come after the materials in a first render
    if (sc_.pendingDisplacement()) jobs.push_back(PipeDesc::compute("displace.comp", P.disp));
    if (P.media) jobs.push_back(PipeDesc::compute("vol_bounds.comp", P.vol));
    if (P.raster || P.tier == 0) {
        jobs.push_back(PipeDesc::raster(visDesc(0, {})));
        if (flags & gpu::MAT_HAS_ALPHA) jobs.push_back(PipeDesc::raster(visDesc(1, P.trace)));
    }
    // The kernels without programs, once per library: each takes seconds too, and what is missing here is found one by one while the frame is recorded (Err::NotReady).
    // tests/test_view_waits.py renders a scene with all of it.
    auto small = [&](std::initializer_list<const char*> l) { for (const char* k : l) jobs.push_back(PipeDesc::compute(k)); };
    const bool alpha = flags & gpu::MAT_HAS_ALPHA, maps = P.tier == 0 || (P.live && P.media), cut = flags & (gpu::MAT_HAS_ALPHA | gpu::MAT_REFRACTS); const std::vector<uint32_t> none; // maps: the light in smoke is looked up in the shadow maps of the raster tier
    if (P.raster || P.tier == 0) {
        jobs.push_back(PipeDesc::raster(visDesc(3, none))); if (alpha) jobs.push_back(PipeDesc::raster(visDesc(4, P.trace))); if (cut || P.media) jobs.push_back(PipeDesc::raster(visDesc(2, P.trace)));
        small({"cam_cull.comp", "cam_cull.comp:BOXES", "cam_cull.comp:TRIS", "cam_cull.comp:COUNT", "cam_cull.comp:EMIT", "cam_hzb.comp", "cam_hzb.comp:REDUCE"});
    }
    for (const bool cloud : {false, true}) if (sc_.pendingFibres(cloud)) {
        for (const bool shadow : {false, true}) for (const bool a : {false, true}) if ((!shadow || maps) && (!a || alpha)) jobs.push_back(PipeDesc::raster(fibreDesc(cloud, shadow, false, a, a ? P.trace : none)));
        if (!cloud) small({"curve_tess.comp", "curve_tess.comp:ATTR", "curve_tess.comp:BUILD", "curve_tess.comp:FRAME"});
    }
    if (sc_.pendingWorldProgram()) small({"env_prefilter.comp"});
    if (!sc_.lights.empty()) small({"pt_lightvis.comp"});
    if (P.live) {
        small({"rt_args.comp", "rt_step.comp", "rt_empos.comp", "rt_quads.comp", "rt_di_init.comp", "rt_cache.comp", "rt_gi_init.comp", "rt_change.comp", "rt_dup.comp", "rt_pack.comp", "rt_compose.comp", "rt_own.comp", "rt_oidn.comp", "rt_oidn.comp:OUT", "rt_taa.comp", "rt_lowres.comp", "rt_tiles.comp", "pt_sort.comp", "pt_init.comp:RASTER"});
        if (P.media) small({"rt_cross.comp", "rt_fog.comp", "pt_medium_init.comp:QUEUE"});
    }
    if (maps) {
        for (int k = 0; k < 5; k++) if (k == 0 || k == 3 || cut) jobs.push_back(PipeDesc::raster(shadowDesc(k, k == 0 || k == 3 ? none : k == 2 ? P.cut : P.trace)));
        small({"shadow_cull.comp", "shadow_cull.comp:BOXES", "shadow_cull.comp:FBOXES", "shadow_cull.comp:FIBRE", "shadow_hzb.comp", "shadow_hzb.comp:REDUCE", "t0_receivers.comp", "t0_receivers.comp:MIPS"});
        if (P.media) jobs.push_back(PipeDesc::raster(kbufDesc()));
    }
    if (P.tier == 0) { small({"t0_ao.comp", "t0_composite.comp"}); if (P.media) small({"t0_composite.comp:MEDIA"}); if (P.sss) small({"t0_sss.comp"}); }
    small({"film_resolve.comp:VIEW", "view_pack.comp"});
    // A program that the driver refuses goes to begin(), which reports why. Asking for it again would keep the view polling forever.
    auto& store = *g_.shaders; std::erase_if(jobs, [&](const PipeDesc& d) { return store.here(d) || store.failed(d); });
    if (jobs.empty()) return 0;
    store.fetch(jobs);
    return static_cast<uint32_t>(jobs.size());
}

Renderer::Plan Renderer::plan() const {
    Plan P; P.tier = set_.tier; fill(P, sc_, false); P.glass = sc_.hasRefract && (f_.flags & gpu::FR_GLASS_TINTED);
    P.live = rtLive(); P.finalRender = finalRender(); P.motion = f_.flags & gpu::FR_MOTION; P.perspective = f_.cam.type <= gpu::CAM_ORTHO;
    P.raster = !(set_.hasDof && !P.live && f_.cam.lensRadius > 0) && P.perspective && !(P.motion && (!wholePaths() || sc_.hasFibres));
    P.emit = sc_.emitPrograms; P.lightGroups = f_.lightGroupCount; P.sss = f_.flags & gpu::FR_SSS; P.catcher = sc_.hasCatcher; P.reconstruct = reconstruct_;
    P.dataPasses = f_.dataSlot != ~0u || f_.cryptoSlot != ~0u; P.adapt = f_.adapt; P.media = sc_.hasMedia(); P.extinct = sc_.mediaExtinct; P.still = stillCache(); P.upscale = set_.antialiasing == 2 && !(set_.denoiser == 10 && oidn3Runs()); P.sharpen = set_.upscaleSharpness > 0; P.blur = set_.hasDof; P.scene = false; P.mayPark(g_.caps); return P;
}

// Makes the pipelines a render needs before it starts, at the same time instead of one after the other at first use. What is ready (in memory or
// on disk) loads at once; for the rest a general variant stands in when one is ready, and only what has neither is compiled here, in parallel.
// The list only has to be nearly right: a pipeline that is missing here is still made by pipe().
void Renderer::warm() {
    const Plan P = plan(); traceSpec_ = P.trace; shadowSpec_ = P.glass ? P.cut : P.trace;
    if (set_.tier == 0) return;
    // Compiles run side by side, in the order of wanted() (the expensive ones first), in real time at most as many as the store has threads (peak compiler memory, up to
    // ~0.5 GB each): the next starts when any one ends, not when a group of four has ended. What a store thread compiles already is only waited for.
    struct Slots { std::mutex m; std::condition_variable cv; int free; uint32_t next = 0; } slots{{}, {}, int(P.tier != 3 ? g_.shaders->threads() : 64u)};
    std::vector<std::pair<std::string, std::future<VkPipeline>>> jobs; std::exception_ptr err; uint32_t tickets = 0;
    if (!g_.shaders->patient) { // a 3D view: all of them at once in the background
        std::vector<PipeDesc> v = wanted(P); std::erase_if(v, [&](const PipeDesc& d) { return g_.shaders->here(d) || g_.shaders->failed(d); });
        if (!v.empty()) { g_.shaders->fetch(v); std::string names; for (const auto& d : v) names += (names.empty() ? "" : ", ") + d.key(); throw Error(Err::NotReady, "shaders are still being compiled: " + names); }
    }
    for (const PipeDesc& d : wanted(P)) {
        std::string k = d.shader; for (uint32_t v : d.spec) k += "/" + std::to_string(v);
        if (pipes_[k] || std::any_of(jobs.begin(), jobs.end(), [&](auto& j) { return j.first == k; })) continue;
        bool standIn = false; if (VkPipeline p = g_.shaders->ready(d, &standIn)) { pipes_[k] = p; if (standIn) standIns_.insert(k); continue; }
        const bool waitOnly = g_.shaders->running(d); const uint32_t ticket = waitOnly ? 0 : tickets++;
        jobs.push_back({k, std::async(std::launch::async | std::launch::deferred, [this, d, waitOnly, ticket, &slots] {
            if (waitOnly) return g_.shaders->get(d);
            { std::unique_lock<std::mutex> l(slots.m); slots.cv.wait(l, [&] { return slots.free > 0 && slots.next == ticket; }); slots.free--; slots.next++; }
            slots.cv.notify_all();
            struct Back { Slots& s; ~Back() { { std::lock_guard<std::mutex> l(s.m); s.free++; } s.cv.notify_all(); } } back{slots};
            return g_.shaders->get(d); })});
    }
    for (auto& [k, j] : jobs) try { pipes_[k] = j.get(); } catch (...) { err = std::current_exception(); }
    if (err) std::rethrow_exception(err);
}
// Starts the compiles of the expensive kernels while the scene is still exported (settings arrive at begin(): Blender's default tinted shadows
// are predicted from the pending materials). They run on the store's threads; warm() takes them over.
void Renderer::prepare() {
    if (!g_.caps.rayQuery) return;
    const uint32_t flags = sc_.pendingMaterialFlags(); const bool glass = flags & gpu::MAT_REFRACTS; using R = Scene::Runs; const auto sp = sc_.spec(R::Surface, true), vol = sc_.spec(R::Volume, true);
    std::vector<PipeDesc> v = {PipeDesc::compute("pt_shade.comp", sp), PipeDesc::compute(glass ? "pt_shadow.comp:GLASS" : "pt_shadow.comp", sc_.spec(glass ? R::Glass : R::Alpha, true)), PipeDesc::compute("pt_trace.comp", sc_.spec(R::Alpha, true))};
    if (flags & gpu::MAT_HAS_VOLUME) { v.push_back(PipeDesc::compute("pt_volume.comp", vol)); v.push_back(PipeDesc::compute("pt_vshadow.comp", vol)); }
    std::erase_if(v, [&](const PipeDesc& d) { bool s = false; return g_.shaders->ready(d, &s) && !s; }); g_.shaders->queue(v, Prio::Wait);
}

// Queue `in` in the order of the materials its paths hit (pt_sort.comp): neighbouring threads then run the same material program. The result
// is qC_; the length stays in the current queue counter (slot 3).
const Buffer& Renderer::sorted(const Buffer& in, const Buffer& hits, const std::string& name) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; Push q{}; q.p[0] = hits.addr; q.p[3] = counters_.addr;
    q.p[2] = in.addr; q.p[4] = qC_.addr; q.p[5] = keys_.addr; q.p[6] = bins_.addr; const std::vector<Graph::Ref> use = {R(in, Use::CompR), R(hits, Use::CompR), R(keys_, Use::CompRW), R(bins_, Use::CompRW), R(qC_, Use::CompW)};
    q.u[0] = 0; indirect(name, "pt_sort.comp", q, 3, use); beside(); q.u[0] = 1; q.frame = frameAddr(); const VkPipeline p = pipe("pt_sort.comp"); gr_.pass(name, {R(bins_, Use::CompRW)}, [this, p, q](VkCommandBuffer c) { bind(c, p, q); vkCmdDispatch(c, 1, 1, 1); });
    q.u[0] = 2; indirect(name, "pt_sort.comp", q, 3, use); return qC_;
}

// Sorts the queue by material, then shades it.
void Renderer::shade(const Buffer& in, const Buffer& out, const Push& pu, const Buffer& hits, const Buffer& paths, bool sort) {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; Push ps = pu;
    const Buffer& queue = sort ? sorted(in, hits, "sort") : in;
    ps.p[2] = queue.addr; ps.p[4] = out.addr; ps.p[5] = shadow_.addr; ps.u[0] = 3;
    std::vector<Graph::Ref> u = {R(queue, Use::CompR), R(hits, Use::CompR), R(paths, Use::CompRW), R(out, Use::CompW), R(shadow_, Use::CompW), R(pathFilm(), Use::CompRW)}; if (f_.flags & gpu::FR_SSS) u.insert(u.end(), {R(sss_, Use::CompW), R(sssQ0_, Use::CompW)}); if (!twin_ && sc_.hasCatcher) u.insert(u.end(), {R(catPaths_, Use::CompW), R(catHits_, Use::CompW), R(catQ_, Use::CompW)});
    ps.u[7] = 0; // pt_init.comp's first slot; compiled materials need 0 here (lib/vm.glsl, vmFixed), pt_shade.comp does not read it
    if (sort) materialPass("shade", "pt_shade.comp:COMPILED", "pt_shade.comp", vmSpec(), ps, 3, false, std::move(u)); else indirect("shade", "pt_shade.comp", ps, 3, std::move(u), vmSpec());
}
} // namespace tb
