// Pipelines without waiting: a disk cache with one file per pipeline, background compiles at low priority, and general variants that stand in
// for the exact specialisation of a scene until it is ready (see docs in shaders.cpp).
#pragma once
#include "core/graph.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tb {
struct PipeDesc { // one pipeline: the compute kernel `shader`, or a graphics pipeline when `graphics` (then gfx.spec is the specialisation)
    std::string shader; std::vector<uint32_t> spec; GfxDesc gfx; bool graphics = false;
    static PipeDesc compute(std::string s, std::vector<uint32_t> v = {});
    static PipeDesc raster(GfxDesc g) { PipeDesc d; d.gfx = std::move(g); d.graphics = true; return d; }
    const std::vector<uint32_t>& values() const { return graphics ? gfx.spec : spec; }
    PipeDesc with(const std::vector<uint32_t>& v) const { PipeDesc d = *this; (graphics ? d.gfx.spec : d.spec) = v; return d; }
    std::string key() const;   // unique in a process: names and values
    uint64_t hash() const;     // of the SPIR-V and every value that reaches the driver: the file name on disk
};

// General variants (the one table). Specialisations are vectors of 4 (materials: registers, node families, lobes, BSDF features) or
// 5 values (rays without tinting: registers, families, 1, 0, alpha). A level renders every scene whose values it covers, with the same pictures.
const std::vector<std::vector<uint32_t>>& generalLevels(size_t specSize); // smallest first; the last covers everything
bool covers(const std::vector<uint32_t>& general, const std::vector<uint32_t>& exact);

enum class Prio : int { Wait = 0, Swap = 1, Edit = 2, Final = 3, Live = 4, GeneralFinal = 5, GeneralLive = 6, Rest = 7 };

class ShaderStore {
public:
    ShaderStore(Gpu& g, const std::string& cacheDir); // cacheDir empty: no files
    ~ShaderStore();
    VkPipeline get(const PipeDesc& d);                       // the exact pipeline: from memory, disk, a compile under way, or compiled now. Without `patient` nothing is waited for: queued, and Err::NotReady
    bool patient = true;                                     // false while a 3D view renders: Blender's window stands still as long as it waits
    VkPipeline load(const PipeDesc& d);                      // from memory or its file, in milliseconds, or VK_NULL_HANDLE
    bool failed(const PipeDesc& d);                          // the driver refused it: get() says why
    // For the 3D view, which must not wait for the driver: it takes a file in milliseconds, but one after the other, and not while it compiles
    bool here(const PipeDesc& d);                            // in memory, itself or, while it has still to be compiled, a general variant: ready() costs nothing
    void fetch(std::vector<PipeDesc> v);                     // queues what brings that about soonest
    VkPipeline pick(const PipeDesc& d, bool* standIn);       // exact when it is ready or on disk; else a ready general one (exact queued); else get()
    VkPipeline ready(const PipeDesc& d, bool* standIn);      // pick() without compiling: VK_NULL_HANDLE when that would be needed
    uint32_t threads() const; // compiles at once
    void queue(const std::vector<PipeDesc>& v, Prio p, uint32_t group = 0); // in the background; group != 0 replaces what that group still had queued
    uint64_t generation() const { return gen_->load(); }    // grows whenever a queued pipeline becomes ready
    struct Status { uint32_t total, done, queued, running, failed, outside, waited; uint64_t diskBytes, diskFiles; }; // waited: compiles that renders of this process waited for
    Status status();
    uint32_t stop();                                         // nothing more in the background ; -> compiles under way, which nobody can interrupt
    bool onDisk(const PipeDesc& d);
    bool running(const PipeDesc& d);                         // a store thread compiles it now: get() only waits
    VkPipeline make(const PipeDesc& d); // through the disk cache, not kept: the caller owns it
    // Tests (TAMBORA_SHADER_CHECK=1): pipelines that renders ask for are compared with the general set; those it does not cover are counted.
    static inline std::function<std::vector<PipeDesc>()> generalSet;
    void check(const PipeDesc& d);
    // KosmicKrisp only folds the specialisation constants and drops what they switch off; what that leaves unused still goes round the material interpreter's loop with every
    // instruction. So there the values are written into the SPIR-V of the library's shaders and the optimiser runs again. Set by render/matcompile.cpp, which has the optimiser.
    static inline bool (*freeze)(const uint32_t* code, size_t words, const std::vector<uint32_t>& values, std::vector<uint32_t>& spirv, std::string& why) = nullptr;
    struct Shared; // state shared with the worker threads, joined before the device is destroyed
private:
    std::shared_ptr<Shared> s_; std::shared_ptr<std::atomic<uint64_t>> gen_;
};

// Shaders made at run time (compiled materials, src/render/matgen.h): `name` stands for the SPIR-V that `make` returns. hash identifies it
// (its source and how it is compiled) without making it, so that a pipeline on disk needs no compile: the SPIR-V is kept on disk too
// (<hash>.spv next to the pipelines). make runs on the thread that first needs it, once; false: failed, with the reason in the string.
void addShader(const std::string& name, uint64_t hash, std::function<bool(std::vector<uint32_t>&, std::string&)> make);
bool hasShader(const std::string& name);

// Compiles one pipeline through the disk cache; the caller owns it. Thread-safe.
VkPipeline buildPipeline(Gpu& g, const PipeDesc& d);
} // namespace tb
