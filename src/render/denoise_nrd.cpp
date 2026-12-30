// NVIDIA Real-Time Denoisers, loaded at run time (TAMBORA_NRD, or next to this library). NRD only describes its work: this file creates the textures,
// pipelines and descriptor sets it asks for and records its dispatches. Written after the native integration steps of the NRD README; uses its public headers
// (third_party/nrd, NVIDIA RTX SDKs licence). Nothing links against it: delete this file, third_party/nrd and lib/nrd_pack.glsl to remove it.
#include "denoiser.h"
#include <NRD.h>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include "core/win_paths.h"
#else
#include <dlfcn.h>
#ifdef __APPLE__
#define NRD_FILE "libNRD.dylib"
#else
#define NRD_FILE "libNRD.so"
#endif
#endif

namespace tb {
namespace {
struct Api {
    decltype(&nrd::CreateInstance) create = nullptr; decltype(&nrd::DestroyInstance) destroy = nullptr; decltype(&nrd::GetLibraryDesc) library = nullptr; decltype(&nrd::GetInstanceDesc) instance = nullptr;
    decltype(&nrd::SetCommonSettings) common = nullptr; decltype(&nrd::SetDenoiserSettings) settings = nullptr; decltype(&nrd::GetComputeDispatches) dispatches = nullptr; std::string error;
};
Api load(bool quads) {
        Api a; std::string path; void* lib = nullptr; auto variant = [&] { if (!quads) path.insert(std::min(path.rfind('.'), path.size()), "-noquads"); }; // beside the usual file
#ifdef _WIN32
        path = win::environment(L"TAMBORA_NRD");
        if (path.empty()) {
            path = win::moduleDirectory();
            if (path.empty()) { a.error = "could not find the extension directory"; return a; }
            path += "NRD.dll";
        }
        variant(); lib = (void*)LoadLibraryW(win::wide(path).c_str()); auto sym = [&](const char* n) { return (void*)GetProcAddress((HMODULE)lib, n); };
#else
        if (const char* e = std::getenv("TAMBORA_NRD")) path = e;
        if (path.empty()) { Dl_info i{}; if (dladdr((void*)&makeNrd, &i) && i.dli_fname) { path = i.dli_fname; path = path.substr(0, path.find_last_of('/') + 1) + NRD_FILE; } }
        variant(); lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL); auto sym = [&](const char* n) { return dlsym(lib, n); };
#endif
        if (!lib) { a.error = "no NRD library at " + path; return a; }
        a.create = (decltype(a.create))sym("CreateInstance"); a.destroy = (decltype(a.destroy))sym("DestroyInstance"); a.library = (decltype(a.library))sym("GetLibraryDesc"); a.instance = (decltype(a.instance))sym("GetInstanceDesc"); a.common = (decltype(a.common))sym("SetCommonSettings"); a.settings = (decltype(a.settings))sym("SetDenoiserSettings"); a.dispatches = (decltype(a.dispatches))sym("GetComputeDispatches");
        if (!a.create || !a.destroy || !a.library || !a.instance || !a.common || !a.settings || !a.dispatches) { a.error = path + " lacks NRD functions"; return a; }
        const nrd::LibraryDesc& d = *a.library();
        if (d.versionMajor != NRD_VERSION_MAJOR || d.versionMinor != NRD_VERSION_MINOR) a.error = "NRD " + std::to_string(d.versionMajor) + "." + std::to_string(d.versionMinor) + " found, 4.18 needed"; // struct layouts change between versions
        else if (d.normalEncoding != nrd::NormalEncoding::R10_G10_B10_A2_UNORM || d.roughnessEncoding != nrd::RoughnessEncoding::LINEAR) a.error = "this NRD was built with another normal or roughness encoding";
        return a;
}
// Loaded once, kept until the process ends. quads: the usual build, whose shaders compare the pixels of a 2 x 2 block and need VK_KHR_compute_shader_derivatives for it; the other does without (tools/nrd/build.sh --no-quads)
const Api& api(bool quads) { static const Api with = load(true); if (quads) return with; static const Api without = load(false); return without; }
VkFormat format(nrd::Format f) {
    static const VkFormat t[] = {VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
    static_assert(sizeof t / sizeof *t == (size_t)nrd::Format::MAX_NUM); return t[(size_t)f];
}
void check(nrd::Result r, const char* what) { if (r != nrd::Result::SUCCESS) throw Error(Err::Generic, std::string("NRD: ") + what + " failed"); }

class Nrd final : public DenoiserBackend {
public:
    Nrd(Gpu& g, uint32_t w, uint32_t h, NrdKind k) : api_(api(g.caps.computeDerivatives)), g_(g), w_(w), h_(h), kind_(k) { try { init(); } catch (...) { release(); throw; } }
    ~Nrd() override { release(); }
    void record(Graph& gr, const DenoiseFrame& f, const DenoiseImages& im) override {
        nrd::CommonSettings c; std::memcpy(c.worldToViewMatrix, f.worldToView, 64); std::memcpy(c.worldToViewMatrixPrev, f.worldToViewPrev, 64); std::memcpy(c.viewToClipMatrix, f.viewToClip, 64); std::memcpy(c.viewToClipMatrixPrev, f.viewToClipPrev, 64);
        for (int k = 0; k < 2; k++) { c.cameraJitter[k] = f.jitter[k]; c.cameraJitterPrev[k] = f.jitterPrev[k]; c.motionVectorScale[k] = 1; } c.motionVectorScale[2] = 1;
        c.resourceSize[0] = c.resourceSizePrev[0] = c.rectSize[0] = c.rectSizePrev[0] = (uint16_t)w_; c.resourceSize[1] = c.resourceSizePrev[1] = c.rectSize[1] = c.rectSizePrev[1] = (uint16_t)h_; c.denoisingRange = f.range; c.frameIndex = f.index; c.isHistoryConfidenceAvailable = f.confidence; c.timeDeltaBetweenFrames = 16.6667f; { static const char* e = std::getenv("TAMBORA_NRD_DISOCCLUSION"); if (e) c.disocclusionThreshold = (float)std::atof(e); } /* for measurements */ c.accumulationMode = f.restart ? nrd::AccumulationMode::CLEAR_AND_RESTART : nrd::AccumulationMode::CONTINUE;
        check(api_.common(*inst_, c), "SetCommonSettings"); const nrd::Identifier id = 0;
        // Radii are pixels of a 1080p picture. The light that arrives here is already resampled and fairly clean: a wide pre-pass only washes out contact shadows and hot spots.
        const float px = std::clamp(float(h_) / 1080.f, .25f, 2.f); auto stride = [&](uint32_t v) { return std::max(uint32_t(float(v) * px + .5f), 2u); };
        if (kind_ == NrdKind::Relax) { nrd::RelaxSettings s; s.enableAntiFirefly = true; s.diffusePrepassBlurRadius = 0; s.specularPrepassBlurRadius = 20 * px; s.diffusePhiLuminance = 1; s.historyFixBasePixelStride = s.historyFixAlternatePixelStride = stride(14); check(api_.settings(*inst_, id, &s), "SetDenoiserSettings"); }
        else { nrd::ReblurSettings s; s.diffusePrepassBlurRadius = 0; s.specularPrepassBlurRadius = 20 * px; s.maxBlurRadius = 15 * px; s.historyFixBasePixelStride = s.historyFixAlternatePixelStride = stride(14);
            static const std::string tune = [] { const char* e = std::getenv("TAMBORA_REBLUR"); return std::string(e ? e : ""); }(); // for measurements: name=value,... (radii in pixels of 1080p)
            for (size_t a = 0; a < tune.size();) { size_t b = tune.find(',', a); if (b == std::string::npos) b = tune.size(); const std::string kv = tune.substr(a, b - a); a = b + 1; const size_t q = kv.find('='); if (q == std::string::npos) continue; const std::string k = kv.substr(0, q); const float v = (float)std::atof(kv.c_str() + q + 1);
                if (k == "maxAccumulatedFrameNum") s.maxAccumulatedFrameNum = (uint32_t)v; else if (k == "maxFastAccumulatedFrameNum") s.maxFastAccumulatedFrameNum = (uint32_t)v; else if (k == "maxStabilizedFrameNum") s.maxStabilizedFrameNum = (uint32_t)v; else if (k == "historyFixFrameNum") s.historyFixFrameNum = (uint32_t)v;
                else if (k == "historyFixBasePixelStride") s.historyFixBasePixelStride = s.historyFixAlternatePixelStride = stride((uint32_t)v); else if (k == "luminanceSigmaScale") s.antilagSettings.luminanceSigmaScale = v; else if (k == "luminanceSensitivity") s.antilagSettings.luminanceSensitivity = v;
                else if (k == "fastHistoryClampingSigmaScale") s.fastHistoryClampingSigmaScale = v; else if (k == "diffusePrepassBlurRadius") s.diffusePrepassBlurRadius = v * px; else if (k == "specularPrepassBlurRadius") s.specularPrepassBlurRadius = v * px; else if (k == "minBlurRadius") s.minBlurRadius = v * px; else if (k == "maxBlurRadius") s.maxBlurRadius = v * px;
                else if (k == "minHitDistanceWeight") s.minHitDistanceWeight = v; else if (k == "lobeAngleFraction") s.lobeAngleFraction = v; else if (k == "roughnessFraction") s.roughnessFraction = v; else if (k == "planeDistanceSensitivity") s.planeDistanceSensitivity = v; else if (k == "fireflySuppressorMinRelativeScale") s.fireflySuppressorMinRelativeScale = v;
                else if (k == "enableAntiFirefly") s.enableAntiFirefly = v != 0; else if (k == "usePrepassOnlyForSpecularMotionEstimation") s.usePrepassOnlyForSpecularMotionEstimation = v != 0; else if (k == "convergenceS") s.convergenceSettings.s = v; else if (k == "convergenceB") s.convergenceSettings.b = v; else if (k == "convergenceP") s.convergenceSettings.p = v;
                else if (k == "hitDistanceA") s.hitDistanceParameters.A = v; else if (k == "hitDistanceB") s.hitDistanceParameters.B = v; else if (k == "hitDistanceC") s.hitDistanceParameters.C = v; else if (k == "responsiveRoughness") s.responsiveAccumulationSettings.roughnessThreshold = v; else if (k == "minAccumulatedFrameNum") s.responsiveAccumulationSettings.minAccumulatedFrameNum = (uint32_t)v;
                else { static bool said = false; if (!said) { said = true; fprintf(stderr, "TAMBORA_REBLUR: unknown setting %s\n", k.c_str()); } } }
            check(api_.settings(*inst_, id, &s), "SetDenoiserSettings"); }
        const nrd::DispatchDesc* d = nullptr; uint32_t n = 0; check(api_.dispatches(*inst_, &id, 1, d, n), "GetComputeDispatches"); const nrd::InstanceDesc& I = *api_.instance(*inst_);
        VKC(vkResetDescriptorPool(g_.dev, pool_, 0)); if (n > maxDispatch_) throw Error(Err::Generic, "NRD: more dispatches than announced"); uint32_t at = 0;
        for (uint32_t i = 0; i < n; i++) {
            const nrd::DispatchDesc& q = d[i]; const Pipe& p = pipes_[q.pipelineIndex]; std::vector<Graph::Ref> uses; std::vector<VkDescriptorSet> sets(p.layouts.size()); VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = pool_; ai.descriptorSetCount = (uint32_t)sets.size(); ai.pSetLayouts = p.layouts.data(); VKC(vkAllocateDescriptorSets(g_.dev, &ai, sets.data()));
            if (q.constantBufferDataSize && (!q.constantBufferDataMatchesPreviousDispatch || i == 0)) { if (i) at += cbStride_; std::memcpy((char*)cb_.mapped + at, q.constantBufferData, q.constantBufferDataSize); }
            std::vector<VkDescriptorImageInfo> ii(q.resourcesNum); std::vector<VkWriteDescriptorSet> w; uint32_t tex = 0, sto = 0;
            for (uint32_t k = 0; k < q.resourcesNum; k++) {
                const nrd::ResourceDesc& r = q.resources[k]; const Image& m = image(r, im); const bool s = r.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE; ii[k] = {VK_NULL_HANDLE, m.view, VK_IMAGE_LAYOUT_GENERAL}; uses.push_back(Graph::r(m, s ? Use::CompRW : Use::CompR));
                VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = sets[I.resourcesSpaceIndex]; x.dstBinding = I.resourcesBaseRegisterIndex + (s ? off_.storageTextureAndBufferOffset + sto++ : off_.textureOffset + tex++); x.descriptorCount = 1; x.descriptorType = s ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; x.pImageInfo = &ii[k]; w.push_back(x);
            }
            VkDescriptorBufferInfo bi{cb_.buf, 0, I.constantBufferMaxDataSize}; VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = sets[I.constantBufferAndSamplersSpaceIndex]; x.dstBinding = off_.constantBufferOffset + I.constantBufferRegisterIndex; x.descriptorCount = 1; x.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; x.pBufferInfo = &bi; w.push_back(x);
            vkUpdateDescriptorSets(g_.dev, (uint32_t)w.size(), w.data(), 0, nullptr); const VkPipeline pl = p.pipe; const VkPipelineLayout la = p.layout; const uint32_t o = at, gx = q.gridWidth, gy = q.gridHeight;
            gr.pass(q.name ? std::string("NRD ") + q.name : "NRD", std::move(uses), [=](VkCommandBuffer c) { vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, la, 0, (uint32_t)sets.size(), sets.data(), 1, &o); vkCmdDispatch(c, gx, gy, 1); });
        }
    }
private:
    struct Pipe { std::vector<VkDescriptorSetLayout> layouts; VkPipelineLayout layout = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; };
    const Api& api_; Gpu& g_; uint32_t w_, h_; NrdKind kind_; nrd::Instance* inst_ = nullptr; std::vector<Image> perm_, trans_; std::vector<Pipe> pipes_; VkSampler samp_[2] = {}; VkDescriptorPool pool_ = VK_NULL_HANDLE; Buffer cb_; uint32_t cbStride_ = 0, maxDispatch_ = 0; nrd::SPIRVBindingOffsets off_{};
    const Image& image(const nrd::ResourceDesc& r, const DenoiseImages& im) const {
        switch (r.type) {
        case nrd::ResourceType::IN_MV: return *im.motion; case nrd::ResourceType::IN_DIFF_CONFIDENCE: case nrd::ResourceType::IN_SPEC_CONFIDENCE: return *im.confidence; case nrd::ResourceType::IN_NORMAL_ROUGHNESS: return *im.normal; case nrd::ResourceType::IN_VIEWZ: return *im.depth; case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST: return *im.diffuse; case nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST: return *im.specular;
        case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST: return *im.outDiffuse; case nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST: return *im.outSpecular; case nrd::ResourceType::PERMANENT_POOL: return perm_.at(r.indexInPool); case nrd::ResourceType::TRANSIENT_POOL: return trans_.at(r.indexInPool);
        default: throw Error(Err::Generic, "NRD asks for an input that is not provided (" + std::to_string((uint32_t)r.type) + ")");
        }
    }
    void init() {
        const nrd::DenoiserDesc dd{0, kind_ == NrdKind::Relax ? nrd::Denoiser::RELAX_DIFFUSE_SPECULAR : nrd::Denoiser::REBLUR_DIFFUSE_SPECULAR}; nrd::InstanceCreationDesc ci{}; ci.denoisers = &dd; ci.denoisersNum = 1; check(api_.create(ci, inst_), "CreateInstance");
        const nrd::InstanceDesc& I = *api_.instance(*inst_); off_ = api_.library()->spirvBindingOffsets; const VkImageUsageFlags use = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        auto make = [&](std::vector<Image>& v, const nrd::TextureDesc* t, uint32_t n, const char* name) { for (uint32_t i = 0; i < n; i++) v.push_back(g_.image((w_ + t[i].downsampleFactor - 1) / t[i].downsampleFactor, (h_ + t[i].downsampleFactor - 1) / t[i].downsampleFactor, format(t[i].format), use, name)); };
        make(perm_, I.permanentPool, I.permanentPoolSize, "NRD history"); make(trans_, I.transientPool, I.transientPoolSize, "NRD scratch");
        if (I.samplersNum != 2) throw Error(Err::Generic, "NRD: unexpected samplers"); for (uint32_t k = 0; k < 2; k++) { VkSamplerCreateInfo s{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; const bool lin = I.samplers[k] == nrd::Sampler::LINEAR_CLAMP; s.magFilter = s.minFilter = lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST; s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; s.maxLod = 16; VKC(vkCreateSampler(g_.dev, &s, nullptr, &samp_[k])); }
        const uint32_t nSets = std::max(I.constantBufferAndSamplersSpaceIndex, I.resourcesSpaceIndex) + 1;
        size_t cached0 = 0; vkGetPipelineCacheData(g_.dev, g_.pipeCache, &cached0, nullptr);
        for (uint32_t i = 0; i < I.pipelinesNum; i++) {
            const nrd::PipelineDesc& d = I.pipelines[i]; pipes_.emplace_back(); Pipe& p = pipes_.back(); std::vector<std::vector<VkDescriptorSetLayoutBinding>> b(nSets); const VkShaderStageFlags st = VK_SHADER_STAGE_COMPUTE_BIT;
            auto& a = b[I.constantBufferAndSamplersSpaceIndex]; for (uint32_t k = 0; k < 2; k++) a.push_back({off_.samplerOffset + I.samplersBaseRegisterIndex + k, VK_DESCRIPTOR_TYPE_SAMPLER, 1, st, &samp_[k]}); a.push_back({off_.constantBufferOffset + I.constantBufferRegisterIndex, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, st, nullptr});
            for (uint32_t r = 0; r < d.resourceRangesNum; r++) { const bool s = d.resourceRanges[r].descriptorType == nrd::DescriptorType::STORAGE_TEXTURE; for (uint32_t k = 0; k < d.resourceRanges[r].descriptorsNum; k++) b[I.resourcesSpaceIndex].push_back({(s ? off_.storageTextureAndBufferOffset : off_.textureOffset) + I.resourcesBaseRegisterIndex + k, s ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, st, nullptr}); }
            p.layouts.resize(nSets); for (uint32_t k = 0; k < nSets; k++) { VkDescriptorSetLayoutCreateInfo l{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; l.bindingCount = (uint32_t)b[k].size(); l.pBindings = b[k].data(); VKC(vkCreateDescriptorSetLayout(g_.dev, &l, nullptr, &p.layouts[k])); }
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = nSets; pl.pSetLayouts = p.layouts.data(); VKC(vkCreatePipelineLayout(g_.dev, &pl, nullptr, &p.layout)); if (!d.computeShaderSPIRV.size) throw Error(Err::Generic, "this NRD has no SPIR-V shaders");
            VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; m.codeSize = d.computeShaderSPIRV.size; m.pCode = (const uint32_t*)d.computeShaderSPIRV.bytecode; VkShaderModule mod; VKC(vkCreateShaderModule(g_.dev, &m, nullptr, &mod));
            VkComputePipelineCreateInfo c{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; c.layout = p.layout; c.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, I.shaderEntryPoint, nullptr}; const VkResult r = vkCreateComputePipelines(g_.dev, g_.pipeCache, 1, &c, nullptr, &p.pipe); vkDestroyShaderModule(g_.dev, mod, nullptr); vkCheck(r, d.shaderIdentifier); g_.newPipelines = true;
        }
        size_t cached1 = 0; vkGetPipelineCacheData(g_.dev, g_.pipeCache, &cached1, nullptr); if (cached1 != cached0) g_.newPipelines = true; // NRD's own pipelines stay in the context's single cache file
        const nrd::DescriptorPoolDesc& q = I.descriptorPoolDesc; maxDispatch_ = q.setsMaxNum; const VkDescriptorPoolSize ps[4] = {{VK_DESCRIPTOR_TYPE_SAMPLER, 2 * q.setsMaxNum}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, q.setsMaxNum}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, std::max(q.setsMaxNum * q.perSetTexturesMaxNum, 1u)}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::max(q.setsMaxNum * q.perSetStorageTexturesMaxNum, 1u)}};
        VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pc.maxSets = q.setsMaxNum * nSets; pc.poolSizeCount = 4; pc.pPoolSizes = ps; VKC(vkCreateDescriptorPool(g_.dev, &pc, nullptr, &pool_));
        const uint32_t al = (uint32_t)std::max<VkDeviceSize>(g_.props.limits.minUniformBufferOffsetAlignment, 16); cbStride_ = (I.constantBufferMaxDataSize + al - 1) / al * al; cb_ = g_.buffer((VkDeviceSize)cbStride_ * (maxDispatch_ + 1), "NRD constants", Mem::Upload, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    }
    void release() {
        if (g_.lost) return; for (auto& p : pipes_) { vkDestroyPipeline(g_.dev, p.pipe, nullptr); vkDestroyPipelineLayout(g_.dev, p.layout, nullptr); for (auto l : p.layouts) vkDestroyDescriptorSetLayout(g_.dev, l, nullptr); } pipes_.clear();
        if (pool_) vkDestroyDescriptorPool(g_.dev, pool_, nullptr); pool_ = VK_NULL_HANDLE; for (auto& s : samp_) { if (s) vkDestroySampler(g_.dev, s, nullptr); s = VK_NULL_HANDLE; } for (auto& i : perm_) g_.destroy(i); for (auto& i : trans_) g_.destroy(i); perm_.clear(); trans_.clear(); g_.destroy(cb_); if (inst_) api_.destroy(*inst_); inst_ = nullptr;
    }
};
}
std::unique_ptr<DenoiserBackend> makeNrd(Gpu& g, uint32_t w, uint32_t h, NrdKind kind, std::string& why) { why = api(g.caps.computeDerivatives).error; if (!why.empty()) return nullptr; return std::make_unique<Nrd>(g, w, h, kind); }
} // namespace tb
