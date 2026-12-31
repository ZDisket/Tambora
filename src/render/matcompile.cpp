// GLSL -> SPIR-V for compiled materials (matgen.h): glslang, then the SPIR-V optimiser with the passes of `glslc -O`
// (tools/shaderbuild/spvbuild.py), the same as for the library's own shaders. Both are built from source with
// the library (CMakeLists.txt, tools/shadercomp, TB_MATCOMPILE); without them the interpreter runs every material.
#include "render/matgen.h"
#ifdef TB_MATCOMPILE
#include "core/shaders.h"
#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>
#include <spirv-tools/optimizer.hpp>
#include <algorithm>
#include <functional>
#include <mutex>
#include <map>
#include <unordered_map>
#include <set>
#include <cstring>
#endif

namespace tb {
#ifdef TB_MATCOMPILE
bool materialCompiler() { return true; }

// The optimiser inlines every function. A scene's thousand instructions each call a few large helpers (closures, textures), and inlining
// all of them runs out of ids (Classroom). So large helpers that are called from more than one place stay calls through the optimiser (the
// driver inlines what it likes): Function Control DontInline while it runs, cleared after. What touches the fixed registers (vmFixed) is always
// inlined, so that the optimiser turns them into variables. mark false: clear the bits again.
static void keepCalls(std::vector<uint32_t>& w, bool mark) {
    std::map<uint32_t, std::string> names; std::map<uint32_t, uint32_t> calls; std::vector<std::pair<size_t, size_t>> fns; uint32_t regs = ~0u;
    for (size_t i = 5, start = 0; i < w.size() && (w[i] >> 16); i += w[i] >> 16) {
        const uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (op == 5 && n > 2) { names[w[i + 1]] = std::string((const char*)&w[i + 2], strnlen((const char*)&w[i + 2], (n - 2) * 4)); if (names[w[i + 1]] == "vmFixed") regs = w[i + 1]; } // OpName
        if (op == 54) start = i;                                                     // OpFunction
        if (op == 56) fns.emplace_back(start, i);                                    // OpFunctionEnd
        if (op == 57 && n > 3) calls[w[i + 3]]++;                                    // OpFunctionCall
    }
    for (auto [a, b] : fns) {
        uint32_t& control = w[a + 3]; if (!mark) { control &= ~2u; continue; }
        const uint32_t id = w[a + 2]; const std::string& nm = names[id]; size_t size = 0; bool touches = false;
        for (size_t j = a; j < b; j += w[j] >> 16) { size++; for (size_t k = 1; k < (w[j] >> 16) && !touches; k++) touches = w[j + k] == regs; }
        if (size > 60 && calls[id] >= 2 && !touches && nm.rfind("main", 0) != 0 && nm.rfind("vmMat_", 0) != 0 && nm.rfind("vmCompiled", 0) != 0) control = (control & ~1u) | 2u;
    }
}

#ifdef __APPLE__
// Local variables of functions start as zero at every call: fresh_locals() of tools/shaderbuild/spvbuild.py, which says why.
static void freshLocals(std::vector<uint32_t>& w) {
    std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> types; std::map<uint32_t, uint32_t> consts, pointee, null; std::set<uint32_t> entry; uint32_t bound = w[3]; size_t first = 0; bool inside = false; std::vector<uint32_t> body, out(w.begin(), w.begin() + 5);
    const std::function<bool(uint32_t)> plain = [&](uint32_t t) { // no opaque types, no addresses, no large arrays
        const auto it = types.find(t); if (it == types.end()) return false; const auto& [op, a] = it->second;
        if (op == 28) return consts.count(a[1]) && consts[a[1]] <= 8 && plain(a[0]); // array
        return op != 30 || std::all_of(a.begin(), a.end(), plain);                   // struct
    };
    for (size_t i = 5; i < w.size() && (w[i] >> 16); i += w[i] >> 16) {
        const uint32_t n = w[i] >> 16, op = w[i] & 0xffffu, *a = &w[i + 1];
        if (op == 15) entry.insert(a[1]);                                                                            // OpEntryPoint
        if ((op >= 20 && op <= 24) || op == 28 || op == 30) types[a[0]] = {op, std::vector<uint32_t>(a + 1, a + n - 1)}; // bool int float vector matrix array struct
        if (op == 43) consts[a[1]] = a[2];                                                                           // OpConstant
        if (op == 32) pointee[a[0]] = a[2];                                                                          // OpTypePointer
        if (op == 54) { inside = !entry.count(a[1]); if (!first) first = i; }                                        // OpFunction
        std::vector<uint32_t>& to = first ? body : out; const size_t at = to.size(); to.insert(to.end(), w.begin() + i, w.begin() + i + n);
        if (op == 59 && inside && n == 4 && plain(pointee[a[0]])) { uint32_t& z = null[pointee[a[0]]]; if (!z) z = bound++; to[at] = 5u << 16 | 59u; to.push_back(z); } // OpVariable without a start value
    }
    for (auto [t, z] : null) out.insert(out.end(), {3u << 16 | 46u, t, z}); // OpConstantNull
    out[3] = bound; out.insert(out.end(), body.begin(), body.end()); w = std::move(out);
}

// a * b + c is rounded once, where one source expression says so: fuse_multiply_add() of tools/shaderbuild/spvbuild.py, which says why.
static void fuseMultiplyAdd(std::vector<uint32_t>& w) {
    struct Product { uint32_t op, x, y; }; std::unordered_map<uint32_t, Product> products; std::map<uint32_t, uint32_t> size; std::set<uint32_t> exact; uint32_t bound = w[3], glsl = 0; std::vector<uint32_t> out(w.begin(), w.begin() + 5);
    for (size_t i = 5; i < w.size() && (w[i] >> 16); i += w[i] >> 16) {
        const uint32_t n = w[i] >> 16, op = w[i] & 0xffffu, *a = &w[i + 1];
        if (op == 11 && !std::strcmp((const char*)(a + 1), "GLSL.std.450")) glsl = a[0];                             // OpExtInstImport
        else if (op == 22 && a[1] == 32) size[a[0]] = 1;                                                             // OpTypeFloat, OpTypeVector
        else if (op == 23 && size.count(a[1]) && size[a[1]] == 1) size[a[0]] = a[2];
        else if (op == 71 && a[1] == 42) exact.insert(a[0]);                                                         // NoContraction
        else if ((op == 133 || op == 142) && size.count(a[0]) && !exact.count(a[1])) products[a[1]] = {op, a[2], a[3]}; // OpFMul, OpVectorTimesScalar
        else if ((op == 129 || op == 131) && size.count(a[0]) && !exact.count(a[1]) && glsl && (products.count(a[2]) || products.count(a[3]))) { // OpFAdd, OpFSub
            const uint32_t t = a[0], k = products.count(a[2]) ? 2 : 3; Product p = products[a[k]]; uint32_t z = a[5 - k];
            if (p.op == 142) { out.insert(out.end(), {(3 + size[t]) << 16 | 80u, t, bound}); out.insert(out.end(), size[t], p.y); p.y = bound++; }
            if (op == 131) { uint32_t& v = k == 3 ? p.x : z; out.insert(out.end(), {4u << 16 | 127u, t, bound, v}); v = bound++; }
            out.insert(out.end(), {8u << 16 | 12u, t, a[1], glsl, 50u, p.x, p.y, z}); continue;                      // Fma
        }
        out.insert(out.end(), w.begin() + i, w.begin() + i + n);
    }
    out[3] = bound; w = std::move(out);
}
#endif

bool compileGlsl(const std::string& glsl, std::vector<uint32_t>& out, std::string& why) {
    static std::once_flag once; std::call_once(once, [] { glslang::InitializeProcess(); }); // never finalised: compiles may run until the process ends
    std::vector<uint32_t> w;
    {
        glslang::TShader sh(EShLangCompute); const char* text = glsl.c_str(); const int len = (int)glsl.size(); sh.setStringsWithLengths(&text, &len, 1);
        sh.setPreamble("#extension GL_GOOGLE_cpp_style_line_directive : enable\n"); // the source was preprocessed: #line with file names
        sh.setEnvInput(glslang::EShSourceGlsl, EShLangCompute, glslang::EShClientVulkan, 100); sh.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
        sh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6); sh.setEntryPoint("main");
        const EShMessages msg = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
        if (!sh.parse(GetDefaultResources(), 460, false, msg)) { why = sh.getInfoLog(); return false; }
        glslang::TProgram pr; pr.addShader(&sh); if (!pr.link(msg)) { why = pr.getInfoLog(); return false; }
        glslang::SpvOptions so; so.disableOptimizer = true; so.validate = false; spv::SpvBuildLogger log; glslang::GlslangToSpv(*pr.getIntermediate(EShLangCompute), w, &log, &so);
        if (w.empty()) { why = "glslang: no SPIR-V " + log.getAllMessages(); return false; }
    }
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3); std::string msg; std::vector<uint32_t> res;
    const auto errors = [&](spv_message_level_t l, const char*, const spv_position_t&, const char* m) { if (l <= SPV_MSG_ERROR && msg.size() < 4096) msg += std::string(m) + "\n"; };
    spvtools::ValidatorOptions vo; vo.SetScalarBlockLayout(true); // buffer_reference blocks are `scalar` (as glslc -O validates them)
#ifdef __APPLE__
    fuseMultiplyAdd(w);
    spvtools::Optimizer pre(SPV_ENV_VULKAN_1_3); pre.SetMessageConsumer(errors); pre.RegisterPass(spvtools::CreateWrapOpKillPass()).RegisterPass(spvtools::CreateDeadBranchElimPass()).RegisterPass(spvtools::CreateMergeReturnPass());
    if (!pre.Run(w.data(), w.size(), &res, vo, false)) { why = "SPIR-V optimiser: " + msg; return false; }
    freshLocals(res); w.swap(res); res.clear();
#endif
    keepCalls(w, true);
    opt.SetMessageConsumer(errors); opt.RegisterPerformancePasses();
    if (!opt.Run(w.data(), w.size(), &res, vo, false)) { why = "SPIR-V optimiser: " + msg; return false; }
    keepCalls(res, false); out = std::move(res); return true;
}

// Specialisation constants 0, 1, ... become `values`, and the optimiser runs once more (ShaderStore::freeze says what for).
static bool freezeSpec(const uint32_t* code, size_t words, const std::vector<uint32_t>& values, std::vector<uint32_t>& out, std::string& why) {
    std::unordered_map<uint32_t, std::vector<uint32_t>> v; for (uint32_t k = 0; k < values.size(); k++) v[k] = {values[k]};
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3); spvtools::ValidatorOptions vo; vo.SetScalarBlockLayout(true);
    opt.SetMessageConsumer([&](spv_message_level_t l, const char*, const spv_position_t&, const char* m) { if (l <= SPV_MSG_ERROR && why.size() < 4096) why += std::string(m) + "\n"; });
    opt.RegisterPass(spvtools::CreateSetSpecConstantDefaultValuePass(v)).RegisterPass(spvtools::CreateFreezeSpecConstantValuePass()).RegisterPass(spvtools::CreateFoldSpecConstantOpAndCompositePass()).RegisterPerformancePasses();
    return opt.Run(code, words, &out, vo, false);
}
static const bool hooked = [] { ShaderStore::freeze = freezeSpec; return true; }();
#else
bool materialCompiler() { return false; }
bool compileGlsl(const std::string&, std::vector<uint32_t>&, std::string& why) { why = "built without the material compiler"; return false; }
#endif
} // namespace tb
