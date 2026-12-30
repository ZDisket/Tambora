// Small linear render graph.
// Passes declare resource uses; the graph derives one merged VkMemoryBarrier2 per pass, debug labels and timestamps.
// All images stay in GENERAL, so no layout tracking is needed.
#pragma once
#include "gpu.h"
#include <unordered_map>

namespace tb {

enum class Use : uint8_t { CompR, CompW, CompRW, GfxR, GfxRW, Color, Depth, DepthR, Indirect, XferR, XferW, AsBuildR, AsBuildW, Host };

class Graph {
public:
    explicit Graph(Gpu& g);
    ~Graph();
    struct Ref { uint64_t key; Use use; };
    static Ref r(const Buffer& b, Use u) { return {(uint64_t)b.buf, u}; }
    static Ref r(const Image& i, Use u) { return {(uint64_t)i.img, u}; }

    void pass(std::string name, std::vector<Ref> uses, std::function<void(VkCommandBuffer)> rec);
    // The pass queued last runs side by side with the one before it: one barrier in front of both covers what both use. The caller answers for it that
    // neither writes what the other one touches. Timings have them as one pass, "a + b"
    void join(size_t back = 1) { if (passes_.size() > back) passes_[passes_.size() - back].join = true; } // back: 1 the last pass, 2 the one before it ...
    // Records every queued pass into one submission and waits for it. What is expected to take long goes in several pieces, cut between passes: Windows stops a program that keeps the card
    // busy for 2 s in one piece, and no other window moves meanwhile. Expected is what the same number of passes took last time.
    void execute();
    void expectAnew(double pixels) { took_.clear(); guess_ = pixels * 1.3e-6; } // another picture: nothing measured yet, so per pass what one of a still would take on a card a tenth as fast as an RTX 5090 (ms)
    // A frame that repeats: keep(key) has the next execute() record into a command buffer that stays, replay(key) runs that one again without recording.
    // `key` stands for everything the passes were made from; what changes from run to run must lie in buffers. False: nothing kept under this key.
    void keep(uint64_t key) { keepNext_ = true; keptKey_ = key; }
    bool replay(uint64_t key);
    // The same without waiting: the kept frame is queued behind `writes`, which put this run's constants into buffers the GPU reads (the processor must not write those itself while runs are queued).
    // execute() and whatever else reaches the GPU through this class submit the queue first, in one go. False: nothing kept under this key, nothing done.
    struct Write { VkBuffer dst; VkDeviceSize at; std::vector<uint32_t> data; };
    bool chain(uint64_t key, const std::vector<Write>& writes);
    void flush(); // submits the queued runs and waits for them
    bool queued() const { return !passes_.empty(); }
    void forgetKept() { flush(); kept_.clear(); } // the next keep() records again: a pipeline of the kept frame was replaced
    struct Timing { std::string name; double ms = 0; uint32_t count = 0; };
    const std::vector<Timing>& timings() const { return timings_; }
    void resetScene() { drop(); state_.clear(); resetTimings(); }
    void resetTimings() { timings_.clear(); }
    void drop() { chain_.clear(); passes_.clear(); kept_.clear(); keepNext_ = false; } // forget queued and kept passes: their resources may be gone
    void addTiming(const std::string& name, double ms, uint32_t n = 1) { for (auto& t : timings_) if (t.name == name) { t.ms += ms; t.count += n; return; } timings_.push_back({name, ms, n}); } // work outside the graph
    bool timing = true; double recordMs = 0, runMs = 0; // processor time in execute(): recording the command buffer ; submitting it and waiting for the GPU

private:
    struct Pass { std::string name; std::vector<Ref> uses; std::function<void(VkCommandBuffer)> rec; bool join = false; };
    struct State { VkPipelineStageFlags2 wStage = 0, rStage = 0; VkAccessFlags2 wAccess = 0, rAccess = 0; };
    void record(VkCommandBuffer c, const std::vector<Pass>& passes, bool ts, size_t first, size_t end);
    void run(const VkCommandBuffer* c, uint32_t count, const std::vector<Pass>& passes, bool ts, uint32_t times, size_t first, size_t end); // passes first .. end - 1 ; times: how often they run in it, the time stamps are those of the last
    void addTimes(const std::vector<Pass>& passes, uint32_t times);
    std::unordered_map<size_t, double> took_; double guess_ = 0; // ms, by the number of passes ; for one pass of an unknown picture
    Gpu& g_;
    std::vector<Pass> passes_, kept_; // kept_: what keptCb_ does, empty when there is nothing to run again
    std::vector<VkCommandBuffer> chain_, before_; // queued runs: constants, kept frame, constants, ... ; command buffers for the constants, kept for the next queue
    VkCommandBuffer keptCb_ = VK_NULL_HANDLE; bool keepNext_ = false, keptTs_ = false; uint64_t keptKey_ = 0;
    std::unordered_map<uint64_t, State> keptState_; // after a run of keptCb_
    std::unordered_map<uint64_t, State> state_; // persists across execute(): hazards between submissions stay covered
    VkQueryPool qp_ = VK_NULL_HANDLE;
    std::vector<Timing> timings_;
#ifdef __APPLE__
    static constexpr uint32_t kMaxQueries = 4096; // Metal's counter heaps hold no more
#else
    static constexpr uint32_t kMaxQueries = 16384; // 32 samples of 25 bounces
#endif
    bool timed(size_t passes) const { return timing && qp_ && passes * 2 <= kMaxQueries; }
};

// Pipelines -----------------------------------------------------------------------------------------------------------
struct Spirv { const uint32_t* code; size_t bytes; };
Spirv findShader(const std::string& name); // "file.comp", "file.comp:VARIANT"; throws when unknown
const char* shaderAt(uint32_t number); // the shader that got this number for TB_CHECK (tools/shaderbuild/build.py)
const char* findSource(const std::string& name); // preprocessed text of a `// SOURCE` variant, nullptr when unknown (tools/shaderbuild/build.py)
const char* vmCaseBody(uint32_t op); // vmRun's code for one opcode, cut from that text (nullptr: none)
const char* vmStartBody();          // what vmRun does before its first instruction

VkPipeline makeCompute(Gpu& g, const std::string& shader, const std::vector<uint32_t>& spec = {}, VkPipelineCache cache = VK_NULL_HANDLE); // cache: instead of the common one
struct GfxDesc {
    std::string vert, frag;
    std::vector<uint32_t> spec;
    std::vector<VkFormat> color;
    VkFormat depth = VK_FORMAT_UNDEFINED;
    VkCompareOp depthOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // reversed Z
    bool depthWrite = true, depthClamp = false, tint = false; // tint: colour multiplies, alpha keeps the maximum
    VkCullModeFlags cull = VK_CULL_MODE_NONE;
    float biasConst = 0, biasSlope = 0;
};
VkPipeline makeGraphics(Gpu& g, const GfxDesc& d);

} // namespace tb
