// Scene storage: host descriptors -> GPU buffers, acceleration structures, light sampling tables.
#pragma once
#include "core/graph.h"
#include "core/gpu.h"
#include "shared/types.h"
#include "tambora.h"
#include <array>
#include <atomic>
#include <memory>

namespace tb {

// Batches small uploads into one staging buffer and one submission.
class Uploader {
public:
    explicit Uploader(Gpu& g) : g_(g) { std::lock_guard l(g.waitingLock); g.waiting.push_back(&copies_); } Uploader(const Uploader&) = delete;
    ~Uploader() { { std::lock_guard l(g_.waitingLock); std::erase(g_.waiting, &copies_); } if (std::getenv("TAMBORA_FRESH_STAGING")) g_.destroy(g_.uploadRing_); } // the ring belongs to the Gpu and serves the next scene
    void write(const Buffer& dst, VkDeviceSize off, const void* data, size_t bytes); // dst may be destroyed before the copy is made
    void flush(); bool idle() const { return copies_.empty(); } double flushMs = 0; // time spent waiting for the GPU copies, for TAMBORA_TIMINGS
private:
    static constexpr size_t kCap = 64u << 20;
    Gpu& g_; size_t used_ = 0;
    std::vector<Gpu::Copy> copies_;
};

struct Blas { VkAccelerationStructureKHR as = VK_NULL_HANDLE; Buffer buf; VkDeviceAddress addr = 0; Buffer input; }; // input: kept triangles of moving fibres

// One transform between shutter open and close: rotation by slerp, scale and shear and translation linear, as Cycles
struct Mover { std::array<std::array<double, 3>, 3> S[2]{}, L[2]{}; double T[2][3]{}, angle = 0; std::array<double, 4> q0{}, q1{}; bool rigid = true, sign[2]{}; Mover(const gpu::Affine& open, const gpu::Affine& close); gpu::Affine at(double t) const; };
gpu::Affine inverse(const gpu::Affine& a); // 0 where there is none: a flat object, a line, a point, or sizes beyond all use
inline bool seen(const gpu::Affine& inv) { return inv.r0.x != 0 || inv.r0.y != 0 || inv.r0.z != 0; } // can rays be taken into the object? What cannot be inverted must stay out of ray tracing structures
// Broken input (broken.cpp)
bool usable(float x); gpu::Affine tame(gpu::Affine a);
struct CleanMesh { tbMeshDesc d; std::vector<float> p, next; std::vector<uint32_t> ix; size_t broken = 0; }; bool cleanMesh(const tbMeshDesc& d, CleanMesh& out); // false: nothing to clean
struct CleanCurves { tbCurvesDesc d; std::vector<float> p, next, r; size_t broken = 0; }; bool cleanCurves(const tbCurvesDesc& d, CleanCurves& out);

struct MeshRes {
    bool alive = false; uint64_t shape = 0; // shape: checksum of the positions
    Buffer geo;                 // all arrays of the mesh, one allocation
    gpu::Mesh rec{};
    VkDeviceSize posOff = 0, idxOff = 0, triMatOff = 0;
    Buffer was; uint64_t wasPos = 0, wasCurve = 0; uint32_t wasRings = 0, strands = 0; /* hair: Pose::curve, rings, strands */ // the arrays this mesh had in the picture before, and where their positions are: only while Scene::keepPoses
    Blas blas; uint64_t revision = 0; /* another number after every change of the geometry, never used twice */ bool blasDirty = true, dynamic = false, sss = false;
    Buffer live; Buffer extra; VkDeviceAddress basePos = 0, baseNrm = 0, adj = 0; VkDeviceSize nextOff = 0, attrOff = 0; uint32_t attrCount = 0; uint64_t displaceKey = 0; bool cornerNormals = false, ownRest = false; float lo0[3], hi0[3]; VkDeviceSize scratch = 0; bool refit = false; // motion.cpp: geometry that changes after upload; rec.pos and rec.nrm then point into live
    float lo[3], hi[3];         // object-space bounds (including motion)
    std::vector<uint8_t> slotUsed; // material slots present
    uint32_t lod = 0, lodWant = 0, lodKeep = 0; bool lodSet = false, carried = false; float radiusMax = 0; // curves: tube sides (0 = crossed strips), largest radius ; carried: taken from the scene before, no hysteresis on its first lod
    std::vector<gpu::VolumeGrid> grids; // volume grids bound to the mesh
};

namespace gpu { struct CurveTess; }
// The opcodes that can run from each entry of a material program (surface, alpha, volume, displacement), one bit each: only these are compiled into the kernels (VO in shaders/lib/vm.glsl)
struct Reach { uint32_t ops[4][4]{}; };
struct Program { const tbMaterialDesc* d; const Reach* r; };
struct Scene {
    Gpu& g; Graph& graph; Uploader up;
    Scene(Gpu& g, Graph& gr);
    ~Scene();
    void takePipelines(Scene& old) { if (&g == &old.g) pipes_.swap(old.pipes_); } // pipelines belong to Gpu::shaders

    void takeAssets(Scene& old, uint32_t* meshIds, uint32_t meshCount, uint32_t* imageIds, uint32_t imageCount); // into an empty scene: meshes and images that are as they were uploaded; other ids become ~0

    uint32_t setMesh(const tbMeshDesc& d, uint32_t id);
    uint32_t setCurves(const tbCurvesDesc& d, uint32_t id);
    void removeMesh(uint32_t id);
    uint32_t setImage(const tbImageDesc& d, uint32_t id);
    void removeImage(uint32_t id);
    uint32_t setMaterial(const tbMaterialDesc& d, uint32_t id);
    void setInstances(const tbInstance* in, uint32_t n, uint32_t stride, const uint32_t* mats, uint32_t nm);
    void setInstancesAt(const uint32_t* rows, const tbInstance* in, uint32_t n, uint32_t stride); // some of them anew, with the same mesh and materials
    void setInstanceAttributes(const char* const* names, uint32_t nameCount, const float* values, uint32_t count); // instance_attrs.cpp
    void setLights(const tbLight* in, uint32_t n, uint32_t stride);
    void setWorld(const tbWorldDesc& d);
    void setCamera(const tbCameraDesc& d);

    // Brings every GPU table and acceleration structure up to date. Cheap when nothing changed.
    void commit(const Buffer& luts);
    void posesAt(float t, std::vector<gpu::Affine>& m) const { for (size_t k = 0; k < movers.size(); k++) m[moverIds_[k]] = movers[k].at(t); } // the moving instances at a shutter time
    void buildTlas(float shutterTime); // brings instances, deforming meshes and the TLAS to a shutter time (0..1)
    void setGlassShadows(uint32_t mode) { if (glassTint_ != (mode == 1)) { glassTint_ = mode == 1; tlasDirty_ = tlasAll_ = true; } } // tinted: shadow rays must stop at refractive surfaces
    void fill(gpu::Frame& f) const;    // scene part of the frame constants
    // Out of memory: halves the largest 2D texture (dropping its finest mip level). False when nothing worth it is left or `need` bytes cannot be reached
    bool shrinkTexture(uint64_t need);
    template <class F> auto withShrink(F&& f) { for (;;) { try { return f(); } catch (const Error& e) { if (e.code != Err::OutOfMemory || !shrinkTexture(e.need)) throw; } } }

    struct DrawRange { uint32_t mesh, first, count; };
    // instances grouped by mesh, via bRemap. alpha[k]: draw needs the per-fragment test
    struct DrawList { std::vector<DrawRange> draws; std::vector<uint8_t> alpha; };
    enum { ListCamera, ListShadow, ListBack, ListVolume, ListGlass, ListCount }; // Back: camera view without refractive surfaces ; Volume: boundaries of all media ; Glass: refractive shadow casters
    DrawList lists[ListCount]; std::vector<uint32_t> remap; uint64_t listVersion = 0; // remap: host copy of bRemap ; listVersion: bumps when the lists or the meshes in them change
    std::vector<std::pair<const char*, double>> hostMs; void host(const char* n, double ms) { for (auto& h : hostMs) if (h.first == n) { h.second += ms; return; } hostMs.push_back({n, ms}); } // processor time of scene set-up by part, for TAMBORA_TIMINGS
    std::vector<float> remapBox; // per entry of the instance remap table, 28 floats: 8 world-space points whose hull holds the instance (all poses of the shutter), then centre and radius of a sphere around them; NaN when unknown
    std::vector<gpu::Instance> insts;  // pose at shutter open
    uint64_t placed = 0; // another number when an instance is somewhere else or another one, as of the last commit; the same again when everything is back
    std::vector<Mover> movers; std::unique_ptr<Mover> camMover; // camMover: set when the camera moves
    std::vector<MeshRes> meshes;
    std::vector<gpu::Material> mats; std::vector<uint32_t> codeHost; uint64_t codeVersion = 0; // codeHost: what bCode holds (compiled materials, src/render/matgen.cpp); codeVersion grows when it changes
    std::vector<gpu::Light> lights;    // analytic lights
    std::vector<gpu::Light> portals;   // light portals: they emit nothing, samples of the sky aim at them (lib/lights.glsl)
    Buffer bInst, bMesh, bMat, bMatTable, bCode, bLight, bLightLinks, bAlias, bEmTri, bEmPos, bEnvAlias, bEnvPre, bRemap, bTlas, bTlasInst, bTlasScratch;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE; VkDeviceAddress tlasAddr = 0;
    gpu::Camera cam{};
    tbWorldDesc world{};
    Image envImg; uint32_t envSlot = ~0u, envW = 0, envH = 0; float envAvg[3] = {0, 0, 0}, envPick = 0; gpu::vec4 envSH[9] = {}; RawVec<gpu::AliasEntry> envAlias; std::vector<gpu::vec4> envPx; bool envConst = true;
    struct Emitter { uint32_t first = 0, count = 0; double power = 0; gpu::Light proxy{}; }; // one per emissive object: triangles [first, first + count) of emTris
    bool incrementalEmitters = false; // interactive views only, set before commit
    bool wantEmitters = false, haveEmitters_ = false; // only the raster tier reads the next line: reading it back took 70 ms with 1.8 million triangles
    std::vector<Emitter> emitters; RawVec<gpu::EmTri> emTris; RawVec<float> emPos, emCdf; // emPos: 9 floats per triangle ; emCdf: running power inside its emitter
    std::vector<float> envRowCdf, envColCdf; // environment as a 2D distribution, for the per-frame directions of tier 0
    uint32_t sunCount = 0, emTriCount = 0, aliasCount = 0;
    float lo[3], hi[3];
    bool hasMotion = false, hasAlpha = false, hasVolume = false, anyEmissive = false, hasRefract = false, hasSss = false, hasCatcher = false; VkDeviceAddress catcherTlasAddr = 0; // shadow catchers: a TLAS without all other objects (catcher.cpp)
    std::vector<uint32_t> specs_[5]; bool emitPrograms = false; // emitPrograms: some light sample needs pt_emit
    bool hasFibres = false; uint32_t fibreWidth = 1920; // image width, decides between strips and tubes
    // --- participating media (scene_volumes.cpp) ---
    std::vector<gpu::VolumeInst> vols; uint32_t worldVol = ~0u; Buffer bVol, bVolGrid, bVolBounds, bVtlas, bVtlasInst, bVtlasScratch; VkDeviceAddress vtlasAddr = 0;
    bool hasMedia() const { return !vols.empty(); }
    bool mediaExtinct = true; // some medium absorbs or scatters (bakeVolumes); false: media only emit, shadow rays pass them unchanged
    bool mediaCameraOnly = false; // only camera rays meet a medium at all (MAT_VOLUME_CAMERA_ONLY)
    bool cameraInVolume(float pad) const;
    uint64_t version = 1;              // bumps on every change that invalidates accumulation
    uint64_t lampRevision = 0;          // invalidates path preview history after edits to analytic lights
    uint64_t look = 1;                 // the same for meshes, materials, images and world only
    bool keepStrands = false; /* the same for hair and point clouds: real time only */ bool keepPoses = false; uint64_t poseSeen = 0; // a mesh that takes a new pose keeps the one of the picture before, for light that is carried from frame to frame ; poseSeen: `posed` at that picture
    uint64_t repainted = 0 /* part of look: materials, textures, world */, reshaped = 0, posed = 0;  // reshaped: how many of those were a mesh sent again under its id (an animation that deforms it): real-time history survives that ; posed: how often its points really were elsewhere

private:
    std::vector<uint32_t> attrData_; uint32_t attrCols_ = 0, attrRows_ = 0; bool attrDirty_ = false; Buffer bInstAttr_; void commitInstanceAttributes();
    struct ImageRes { bool alive = false; Image img; uint32_t slot = ~0u; bool is3D = false; uint64_t bytes = 0; bool gray = false; uint64_t stamp = 0; }; // stamp: another number for every picture that ever came in, also across scenes
    uint32_t shrunk_ = 0;
    struct MatRes { std::vector<uint32_t> code; tbMaterialDesc d; uint64_t stamp = 0; Reach reach; }; // stamp: version at which it was last set
    std::vector<ImageRes> images_;
    std::vector<MatRes> matRes_;
    std::vector<tbLight> lampInputs_;
    std::vector<uint32_t> lightLinks_; std::vector<uint32_t> matTable_;
    // What the draw lists, bounds and ray tracing structures were made from, by instance, so that a few that move among very many do not make everything anew (commitMoved)
    RawVec<float> box_; RawVec<uint64_t> mark_; std::vector<uint32_t> entryFirst_, entry_, touched_ /* sent again */, moved_ /* and somewhere else */, tlasRows_; bool tlasAll_ = true; // entry_[entryFirst_[i]..]: places of instance i in remap ; tlasAll_: more than tlasRows_ is out of date
    void instanceBox(uint32_t i); void entryBox(size_t e); void bounds(); void commitMoved(); VkAccelerationStructureInstanceKHR tlasInstance(uint32_t i, const gpu::Affine* at) const;
    Blas quadBlas_, sphereBlas_; Buffer quadGeo_, sphereGeo_;
    bool meshDirty_ = true, instDirty_ = true, matDirty_ = true, lightDirty_ = true, worldDirty_ = true, tlasDirty_ = true, mediaDirty_ = true, pixelsDirty_ = false; // pixelsDirty_: a picture came in: a displacement may be made from it
    bool glassTint_ = false; float tlasTime_ = -1; uint32_t tlasCap_ = 0;
    std::map<std::string, VkPipeline> pipes_;
    void buildBlases();
    bool objectTlases(); // subsurface.cpp: returns true when the mesh table must be uploaded again
    std::vector<VkAccelerationStructureKHR> objTlas_; std::vector<uint32_t> objMesh_; std::vector<VkDeviceAddress> objBlas_; Buffer bObjTlas_, bObjInst_, bObjScratch_; VkDeviceSize objScratchStride_ = 0; void recordObjectTlases(VkCommandBuffer c, bool movingOnly);
    void tess(const char* shader, const struct gpu::CurveTess& c, uint32_t n, uint32_t mode = 0, uint64_t src = 0, uint64_t dst = 0, uint32_t comps = 0); bool updateFibreLod(); void buildFibreBlas(MeshRes& m, float time); // curves.cpp
    void freeBlas(Blas& b);
    void dropLive(MeshRes& m); void displaceMeshes(const Buffer& luts); // displacement.cpp
    // motion.cpp
    std::vector<uint32_t> moverIds_; Buffer bPose_, bRefit_; float poseTime_ = 0;
    void freeCatcherTlas(); void buildCatcherTlas(std::vector<VkAccelerationStructureInstanceKHR> v, uint32_t n); VkAccelerationStructureKHR catcherTlas_ = VK_NULL_HANDLE; Buffer bCatchInst_, bCatchTlas_, bCatchScratch_;
    void freeGeo(MeshRes& m); void makeLive(MeshRes& m); void prepareMotion(); void findMovers(); void recordPose(VkCommandBuffer c, float t); void recordDeform(VkCommandBuffer c, float t); void recordRefit(VkCommandBuffer c); void recordNormals(VkCommandBuffer c, const MeshRes& m, VkDeviceAddress pos); VkPipeline pipe(const std::string& shader);
    static VkAccelerationStructureGeometryKHR blasGeometry(const MeshRes& m); static VkAccelerationStructureBuildGeometryInfoKHR blasInfo(const MeshRes& m, const VkAccelerationStructureGeometryKHR& geo);
    void lightShapeBlases();
    std::vector<gpu::VolumeGrid> volGrids_; VkAccelerationStructureKHR vtlas_ = VK_NULL_HANDLE;
    bool isBox(const MeshRes& m) const; void occupancy(const MeshRes& m, const gpu::VolumeInst& v, gpu::VolumeCell* out) const; void listVolumes(); void bakeVolumes(const Buffer& luts); void buildVolumeTlas(float time); void freeVolumes();
public:
    // Viewport compilation runs before commit(), so consult the pending descriptors.
    bool pendingWorldProgram() const { return world.material < matRes_.size() && matRes_[world.material].d.pcSurface != ~0u; }
    bool pendingExtinction() const { return std::any_of(matRes_.begin(), matRes_.end(), [](const auto& m) { return (m.d.flags & (gpu::MAT_HAS_VOLUME | gpu::MAT_VOLUME_NO_EXTINCTION)) == gpu::MAT_HAS_VOLUME; }); }
    bool pendingDisplacement() const { return std::any_of(matRes_.begin(), matRes_.end(), [](const auto& m) { return !m.code.empty() && m.d.pcDisplace != ~0u; }); }
    bool pendingFibres(bool cloud) const { return std::any_of(meshes.begin(), meshes.end(), [&](const auto& m) { return m.alive && (m.rec.flags & gpu::MESH_FIBRES) && cloud == !!(m.rec.flags & gpu::MESH_POINTS); }); }
    uint32_t pendingMaterialFlags() const {
        uint32_t flags = 0;
        for (const auto& m : matRes_) flags |= m.d.flags;
        return flags;
    }
    // The values of shaders/lib/spec.glsl for a kernel, from the programs that this kernel runs: Surface (materials, worlds, lamps; also their alpha programs), Alpha, Glass (surfaces of
    // cut-out and refractive materials: tinted shadows), Volume, Displace. now: from the materials as they are set at the moment, else as of the last commit
    enum class Runs { Surface, Alpha, Glass, Volume, Displace };
    std::vector<uint32_t> spec(Runs what, bool now = false) const;
    static std::vector<uint32_t> specOf(const std::vector<Program>& m, Runs what); // the same from programs that are not set (shader preparation)
    static tbMaterialDesc normalized(tbMaterialDesc d);
    static Reach reachOf(const uint32_t* code, uint32_t words, const tbMaterialDesc& d);
    static std::atomic<uint32_t> opsFloor[4]; // opcodes that every kernel gets, used or not (tbShadersFloor)
private:
    void buildLights(const Buffer& luts); void uploadLights(); void lampGains(const Buffer& luts); std::vector<gpu::vec3> lampRadiance_; // without the gain
    void groupEmitters(const RawVec<gpu::EmTri>& tris);
    // What bEmTri and bAlias were made from. The same again, also in the next scene: they stay, and only the emission is evaluated (on the GPU)
    std::vector<std::array<uint32_t, 3>> emList_; RawVec<float> emPower_; std::vector<double> aliasKey_;
    // Host metadata only. The persistent positions and triangle records already
    // belong to the renderer. Each range can be recomputed independently.
    struct EmStamp { uint64_t revision; gpu::Instance instance; };
    std::vector<EmStamp> emStamps_;
    std::vector<uint32_t> emMaterials_;
    gpu::Camera emCamera_{};
    uint64_t emPaint_ = 0;
    struct EmittersBefore { RawVec<gpu::EmTri> tris; RawVec<float> pos, cdf; std::vector<Emitter> emitters; } emBefore_; // the raster tier's emitters of the scene before: kept when the GPU gives the same triangles again
    void bakeWorld(const Buffer& luts);
    Buffer replace(Buffer& old, const void* data, size_t bytes, const char* name, VkBufferUsageFlags extra = 0);
    void runCompute(const std::string& shader, const void* push, size_t pushBytes, uint32_t x, uint32_t y, uint32_t z);
};

uint32_t fnv1a(const char* s);
uint32_t freeSlot(auto& v, uint32_t id) {
    if (id != ~0u) { if (id >= v.size() || !v[id].alive) throw Error(Err::BadArgument, "unknown id"); return id; }
    for (uint32_t i = 0; i < v.size(); i++) if (!v[i].alive) return i;
    v.emplace_back(); return (uint32_t)v.size() - 1;
}
// Walker alias table; weights may be all zero (then empty is returned)
RawVec<gpu::AliasEntry> buildAlias(const RawVec<double>& w, double& sum);

} // namespace tb
