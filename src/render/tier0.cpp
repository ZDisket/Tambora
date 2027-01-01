// Tier 0: shadow atlas, per-frame light list, screen-space passes. No ray tracing.
#include "renderer.h"
#include "shared/vm_ops.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <numeric>
#include <random>

namespace tb {
using namespace gpu;
namespace {
struct D3 { double x, y, z; };
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; } D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; } D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; } D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len(D3 a) { return std::sqrt(dot(a, a)); } D3 norm(D3 a) { return a * (1 / std::max(len(a), 1e-30)); } D3 d3(const vec3& v) { return {v.x, v.y, v.z}; } vec3 f3(D3 v) { return {(float)v.x, (float)v.y, (float)v.z}; }
void frameOf(D3 n, D3& t, D3& b) { t = norm(std::fabs(n.z) < 0.9 ? cross({0, 0, 1}, n) : cross({1, 0, 0}, n)); b = cross(n, t); }
Affine viewOf(D3 eye, D3 fwd, D3 up) { const D3 z = fwd * -1, x = norm(cross(up, z)), y = cross(z, x); auto row = [&](D3 r) { return vec4{(float)r.x, (float)r.y, (float)r.z, (float)-dot(r, eye)}; }; return {row(x), row(y), row(z)}; }
double fr(double x) { return x - std::floor(x); }
double vdc(uint32_t b, uint32_t i) { double f = 1, r = 0; while (i) { f /= b; r += f * (i % b); i /= b; } return r; }
const double PI = 3.14159265358979; constexpr uint32_t kShadowTileCapacity = 64;
constexpr VkDeviceSize kSssBoundsOffset = kShadowTileCapacity * (sizeof(ShadowTile) + sizeof(Light)) + 65536 * sizeof(T0Light);
// Scene::specOf packs opcode masks after the first five specialization constants.
// The NPR node uses mesh bounds but does not request the 48-byte/pixel SSS surface.
bool nprSss(const std::vector<uint32_t>& spec) {
    constexpr size_t word = 5 + OP_NPR_SSS / 32;
    return spec.size() > word && (spec[word] & (1u << (OP_NPR_SSS & 31u)));
}
const uint32_t kLampTiles = 24; // lamp tiles per sample after the first one
} // namespace

void Renderer::freeAtlas() {
    if (atlasSlot_ != ~0u) g_.removeTexture(atlasSlot_, false);
    if (tintSlot_ != ~0u) g_.removeTexture(tintSlot_, false);
    atlasSlot_ = tintSlot_ = ~0u;
    g_.destroy(tint_); g_.destroy(atlas_); g_.destroy(hzb_);
    atlasSize_ = tileCount_ = 0;
}

// Chooses this frame's light positions, sun directions and environment directions and lays out their shadow tiles.
void Renderer::setupLights(uint32_t sample) {
    // Light sequences run in a shuffled order of the samples. In sample order their low digits would follow those of the pixel jitter (same radical inverses), and at a
    // silhouette the samples that land on the object would see a biased set of light directions: a bright rim, 15 % in the furnace test.
    const uint32_t N = std::clamp(set_.samples, 1u, 4096u); if (order_.size() != N || orderSeed_ != set_.seed) { order_.resize(N); std::iota(order_.begin(), order_.end(), 0u); std::shuffle(order_.begin(), order_.end(), std::mt19937(0x9e3779b9u ^ set_.seed)); orderSeed_ = set_.seed; }
    auto ord = [&](uint32_t k) { return k < N ? order_[k] : k; }; const uint32_t q = ord(sample);
    const bool accumulate = set_.samples >= 8, shadows = (set_.shadows == ~0u ? 1u : set_.shadows) != 0; const double ss = fr(set_.seed * 0.6180339887498949);
    std::vector<T0Light> list; std::vector<ShadowTile> tiles; const uint32_t maxTiles = kShadowTileCapacity, envCount = accumulate && !sc_.envPx.empty() && (sc_.envAvg[0] + sc_.envAvg[1] + sc_.envAvg[2]) > 0 && shadows ? 4u : 0u;
    const D3 lo = {sc_.lo[0], sc_.lo[1], sc_.lo[2]}, hi = {sc_.hi[0], sc_.hi[1], sc_.hi[2]}, mid = (lo + hi) * 0.5; const double R = std::max(len(hi - lo) * 0.5, 1e-3);
    auto tile = [&](const Affine& v, double sx, double sy, double n, double f, uint32_t kind) { ShadowTile t{}; t.view = v; t.proj = {(float)sx, (float)sy, 0, 0}; t.nearZ = (float)n; t.farZ = (float)f; t.kind = kind; tiles.push_back(t); };
    // camera frustum slices for directional lights
    const Affine& M = f_.cam.toWorld; const D3 eye = {M.r0.w, M.r1.w, M.r2.w}, cx = {M.r0.x, M.r1.x, M.r2.x}, cy = {M.r0.y, M.r1.y, M.r2.y}, cz = {M.r0.z, M.r1.z, M.r2.z}; const vec4 F = sc_.cam.frustum; const bool ortho = sc_.cam.type == CAM_ORTHO, pano = sc_.cam.type > CAM_ORTHO;
    const double farD = std::min<double>(sc_.cam.farClip, len(eye - mid) + R);
    auto directional = [&](D3 toLight, const std::vector<double>& split, double j0, double j1) {
        D3 t, b; frameOf(toLight, t, b); double z0 = sc_.cam.nearClip;
        for (double s : split) {
            const double z1 = std::max(farD * s, z0 * 1.01); D3 c = mid; double r = R;
            if (!pano && s < 1) { D3 p[8], a{0, 0, 0}; for (int k = 0; k < 8; k++) { const double z = k & 4 ? z1 : z0, q = ortho ? 1 : z, x = k & 1 ? F.y : F.x, y = k & 2 ? F.w : F.z; p[k] = eye + cx * (x * q) + cy * (y * q) - cz * z; a = a + p[k] * 0.125; } double m = 0; for (auto& v : p) m = std::max(m, len(v - a)); if (m < R * 0.95) { c = a; r = m; } else if (split.size() > 1) { z0 = z1; continue; } }
            z0 = z1; r *= 1.03; const double px = 2 * r / 2048; c = c + t * ((j0 - 0.5) * px) + b * ((j1 - 0.5) * px); // sub-texel jitter averages out the raster pattern
            const D3 e = c + toLight * (len(c - mid) + R * 1.05); const double depth = 2 * (len(c - mid) + R * 1.05) + r; tile(viewOf(e, toLight * -1, b), 1 / r, 1 / r, 0, depth, 1);
        }
    };
    // budget: if the lights need more tiles than fit, light them by systematic resampling, weight 1/p
    auto tilesFor = [&](const Light& l) -> uint32_t { if (!shadows || !(l.flags & LIGHT_CAST_SHADOW)) return 0; return l.type == LIGHT_SUN ? 3 : l.type == LIGHT_SPOT && l.spread < 1.0 ? 1 : l.type >= LIGHT_RECT && l.type <= LIGHT_ELLIPSE ? 5 : 6; };
    const size_t nl = sc_.lights.size(); std::vector<double> pr(nl + sc_.emitters.size()); auto tilesAt = [&](size_t i) -> uint32_t { return i < nl ? tilesFor(sc_.lights[i]) : shadows ? 6 : 0; };
    const bool fewer = accumulate && sample > 0; const uint32_t budget = fewer ? kLampTiles : maxTiles - envCount * 2; // the first sample shows all lamps: a moving viewport must not flicker
    { double tot = 0; uint32_t need = 0; std::vector<double> w; for (auto& l : sc_.lights) { const D3 q = d3(l.pos); double f = (l.radiance.x + l.radiance.y + l.radiance.z) * l.area; f /= l.type == LIGHT_SUN ? 1 : std::max(std::pow(len(q - eye), 2), R * R * 0.01); w.push_back(std::max(f, 0.0)); need += tilesFor(l); }
        for (auto& e : sc_.emitters) { w.push_back(e.power / (2 * PI) * 3 / std::max(std::pow(len(d3(e.proxy.pos) - eye), 2), R * R * 0.01)); need += tilesAt(nl); }
        if (need <= budget) std::fill(pr.begin(), pr.end(), 1.0); else { double c = 0; for (int it = 0; it < 24; it++) { tot = 0; double used = 0; for (size_t i = 0; i < w.size(); i++) { pr[i] = it ? std::min(1.0, c * w[i]) : 0; used += pr[i] * tilesAt(i); tot += (pr[i] < 1 ? w[i] : 0) * tilesAt(i); } double rest = budget * 0.95 - used; c = it ? c + rest / std::max(tot, 1e-30) : rest / std::max(tot, 1e-30); c = std::max(c, 0.0); } } }
    // Whose turn is it? Systematic resampling over the samples. Weights are normalised by the turns a light really gets, so its brightness is right at the end, not only on average.
    auto turn = [&](uint32_t smp, auto&& take) { double cum = fr(vdc(2, ord(smp) + 1) + ss); uint32_t used = 0; for (size_t i = 0; i < pr.size(); i++) { const double c0 = cum; cum += pr[i]; if (pr[i] < 1 && std::floor(cum) == std::floor(c0)) continue; const uint32_t nt = tilesAt(i); if (used + nt > budget) continue; used += nt; take(i); } };
    const bool some = std::any_of(pr.begin(), pr.end(), [](double p) { return p < 1; }); const uint32_t from = fewer ? 1 : 0, to = std::min(std::max(set_.samples, 1u), 4096u); // `fewer`: sample 0 had all of them
    if (some && (turns_.size() != pr.size() || sample == from)) { turns_.assign(pr.size(), 0); for (uint32_t k = from; k < to; k++) turn(k, [&](size_t i) { turns_[i]++; }); }
    std::vector<uint8_t> on(pr.size(), !some); if (some) turn(sample, [&](size_t i) { on[i] = 1; }); auto weight = [&](size_t i) { return !some ? 1.f : sample < to && turns_[i] ? float(to - from) / turns_[i] : float(1 / std::max(pr[i], 1e-6)); };
    for (uint32_t i = 0; i < sc_.lights.size(); i++) {
        if (!on[i]) continue;
        const Light& l = sc_.lights[i]; const uint32_t nt = tilesFor(l);
        T0Light t{}; t.id = i; t.weight = weight(i); t.firstTile = (uint32_t)tiles.size(); t.kind = 0; t.size = std::max(l.sizeX, l.type >= LIGHT_RECT && l.type <= LIGHT_ELLIPSE ? l.sizeY : 0.f);
        const double u0 = accumulate ? fr(vdc(3, q + 1) + 0.754877666 * i + ss) : 0.5, u1 = accumulate ? fr(vdc(5, q + 1) + 0.569840291 * i + ss) : 0.5; const D3 dir = d3(l.dir), ax = d3(l.axisX), ay = d3(l.axisY);
        if (l.type == LIGHT_SUN) { t.kind = 1; D3 a, b, L = dir * -1; frameOf(L, a, b); const double r = accumulate ? std::tan(l.spread) * std::sqrt(u0) : 0, p = 2 * PI * u1; L = norm(L + a * (r * std::cos(p)) + b * (r * std::sin(p))); t.q = f3(L); t.size = std::tan(l.spread); if (nt) directional(L, {0.06, 0.25, 1.0}, u0, u1); }
        else {
            D3 q = d3(l.pos); if (accumulate) { if (l.type == LIGHT_RECT) q = q + ax * (l.sizeX * (2 * u0 - 1)) + ay * (l.sizeY * (2 * u1 - 1)); else if (l.type == LIGHT_ELLIPSE) { const double r = std::sqrt(u0), p = 2 * PI * u1; q = q + ax * (l.sizeX * r * std::cos(p)) + ay * (l.sizeY * r * std::sin(p)); } else { const double z = 1 - 2 * u0, r = std::sqrt(std::max(0.0, 1 - z * z)), p = 2 * PI * u1; q = q + D3{r * std::cos(p), r * std::sin(p), z} * (double)l.sizeX; } }
            t.q = f3(q); const double n = std::max(R * 2e-4, 1e-4); D3 a, b; frameOf(dir, a, b);
            if (nt == 1) { const double s = 1 / std::tan(std::min(l.spread * 1.04 + 0.01, 1.4)); tile(viewOf(q, dir, b), s, s, n, 4 * R, 0); }
            else if (nt) { const D3 f[6] = {dir, a, a * -1, b, b * -1, dir * -1}; for (uint32_t k = 0; k < nt; k++) tile(viewOf(q, f[k], k == 0 || k == 5 ? b : dir), 0.97, 0.97, n, 4 * R, 0); }
        }
        t.tileCount = (uint32_t)tiles.size() - t.firstTile; list.push_back(t);
    }
    std::vector<Light> proxies;
    for (uint32_t i = 0; i < sc_.emitters.size(); i++) { // emissive objects: one point per frame, picked by power
        if (!on[nl + i]) continue; const auto& em = sc_.emitters[i]; const uint32_t nt = tilesAt(nl);
        const double u0 = accumulate ? fr(vdc(3, q + 1) + 0.754877666 * (nl + i) + ss) : 0.5, u1 = accumulate ? fr(vdc(5, q + 1) + 0.569840291 * (nl + i) + ss) : 0.3, u2 = accumulate ? fr(vdc(7, q + 1) + 0.438579 * (nl + i) + ss) : 0.5;
        const float* cdf = &sc_.emCdf[em.first]; const uint32_t k = std::min<uint32_t>(uint32_t(std::upper_bound(cdf, cdf + em.count, float(u0 * em.power)) - cdf), em.count - 1), ti = em.first + k; const double pt = (cdf[k] - (k ? cdf[k - 1] : 0)) / em.power; if (!(pt > 0)) continue;
        const float* q = &sc_.emPos[9ull * ti]; const D3 a{q[0], q[1], q[2]}, e1 = D3{q[3], q[4], q[5]} - a, e2 = D3{q[6], q[7], q[8]} - a; const double r = std::sqrt(u1), b1 = r * (1 - u2), b2 = r * u2; const D3 n = cross(e1, e2); const double A = len(n) * 0.5; const D3 nn = norm(n), P = a + e1 * b1 + e2 * b2;
        const EmTri& et = sc_.emTris[ti]; T0Light t{}; t.kind = 3; t.pad = uint32_t((sc_.insts[et.instance].flags & INST_SHADOW_CATCHER) != 0) | (et.flags & (EM_PLUS | EM_MINUS) ? 2 : 0); t.id = (uint32_t)proxies.size(); t.weight = weight(nl + i); t.q = f3(P); t.n = f3(et.flags & EM_MINUS ? nn * -1 : nn); t.E = {float(et.Le.x * A / pt), float(et.Le.y * A / pt), float(et.Le.z * A / pt)}; t.size = std::max(em.proxy.sizeX, em.proxy.sizeY); t.firstTile = (uint32_t)tiles.size(); proxies.push_back(em.proxy);
        D3 x, y; frameOf(nn, x, y); const double nz = std::max(R * 2e-4, 1e-4); const D3 f[6] = {nn, x, x * -1, y, y * -1, nn * -1}; for (uint32_t j = 0; j < nt; j++) tile(viewOf(P, f[j], j == 0 || j == 5 ? y : nn), 0.97, 0.97, nz, 4 * R, 0); t.tileCount = nt; list.push_back(t);
    }
    const uint32_t W = sc_.envW, H = sc_.envH;
    for (uint32_t k = 0; k < envCount; k++) { // environment directions, drawn from the importance table
        const uint32_t n = q * envCount + k + 1; const double u = fr(vdc(2, n) + ss), v = fr(vdc(3, n) + ss); // invert the row distribution, then the column distribution of that row
        auto inv = [](const float* c, uint32_t m, double x, double& f) { const uint32_t j = std::min<uint32_t>(uint32_t(std::max<ptrdiff_t>(std::upper_bound(c, c + m + 1, (float)x) - c - 1, 0)), m - 1); const double d = (double)c[j + 1] - c[j]; f = d > 0 ? std::clamp((x - c[j]) / d, 0.0, 1.0) : 0.5; return j; };
        double fy, fx; const uint32_t iy = inv(sc_.envRowCdf.data(), H, u, fy); const float* col = &sc_.envColCdf[(size_t)(W + 1) * iy]; const uint32_t ix = inv(col, W, v, fx), i = iy * W + ix; const double p = (double(sc_.envRowCdf[iy + 1]) - sc_.envRowCdf[iy]) * (double(col[ix + 1]) - col[ix]); if (!(p > 0)) continue;
        const double s0 = std::sin(PI * ((double)iy / H - 0.5)), s1 = std::sin(PI * ((iy + 1.0) / H - 0.5)), s = s0 + (s1 - s0) * fy, ph = -2 * PI * ((ix + fx) / W - 0.5), c = std::sqrt(std::max(0.0, 1 - s * s)), om = 2 * PI / W * (s1 - s0), g = om / p / envCount;
        const vec4& e = sc_.envPx[i]; T0Light t{}; t.kind = 2; t.weight = 1; t.q = f3({c * std::cos(ph), c * std::sin(ph), s}); t.E = {float(e.x * g), float(e.y * g), float(e.z * g)}; t.firstTile = (uint32_t)tiles.size(); directional(d3(t.q), {0.2, 1.0}, fr(vdc(5, n) + ss), fr(vdc(7, n) + ss)); t.tileCount = (uint32_t)tiles.size() - t.firstTile; list.push_back(t);
    }
    // Plan the atlas together with its optional colour layer, depth pyramid
    // and the screen buffers that tier0Sample still has to allocate. Keep all
    // light samples and shadow tiles even on the smallest allocation.
    uint32_t grid = 1;
    while (grid * grid < tiles.size()) ++grid;
    const uint32_t requested = tiles.empty() ? 0 : std::max(4u, grid) * 1024u;
    // Live volumetric lighting samples depth alone. Only t0_shade reads tint.
    const bool tint = !set_.tier && requested && sc_.hasRefract && !(f_.flags & FR_GLASS_OPAQUE);
    const bool viewport = (set_.flags & RTS_NO_WAIT) != 0;
    uint32_t size = viewport ? std::min(requested, 4096u) : requested;
    if (!requested && !done_ && atlasSize_) { freeAtlas(); freeShadows(); }
    if (requested && (!done_ || !atlasSize_ || tint != bool(tint_))) {
        const uint64_t n = uint64_t(w_) * h_;
        uint64_t pending = 12ull << 20; // light list, draws, staging and alignment
        if (viewport && !viewSmall_) pending += n * 8;
        if (!viewport && !stage_.size) pending += n * 16;
        if (!set_.tier) {
            pending += n * ((!color_ ? 16 : 0) + (!req_ ? 64 : 0) + (!ao_ ? 16 : 0));
            if (sc_.hasRefract && sc_.cam.type <= CAM_ORTHO)
                pending += n * ((!color1_ ? 16 : 0) + (!req1_ ? 64 : 0) + (!hits1_ ? 20 : 0));
            if (sc_.hasSss && !set_.subsurface && sc_.cam.type <= CAM_ORTHO && !t0Sss_) pending += n * 48;
        }
        const uint64_t room = g_.headroom() + 4ull * atlasSize_ * atlasSize_
                            + 8ull * tint_.w * tint_.h + hzb_.size;
        auto cost = [&](uint64_t side) {
            const uint64_t ts = tint ? std::min<uint64_t>(side, 4096) : 0;
            return pending + side * side * 13 / 3 + ts * ts * 8;
        };
        while (size > 512 && cost(size) > room) size = std::max(512u, size / 2);
        if (size != atlasSize_ || tint != bool(tint_)) {
            if (gr_.queued()) gr_.execute();
            freeAtlas();
            for (;;) {
                try {
                    atlas_ = g_.image(size, size, VK_FORMAT_D32_SFLOAT,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "shadow atlas");
                    atlasSlot_ = g_.addTexture(atlas_);
                    if (tint) {
                        const uint32_t ts = std::min(size, 4096u);
                        tint_ = g_.image(ts, ts, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "glass shadow tint");
                        tintSlot_ = g_.addTexture(tint_);
                    }
                    atlasSize_ = size;
                    break;
                } catch (const Error& e) {
                    freeAtlas();
                    if (e.code != Err::OutOfMemory || size <= 512) throw;
                    size = std::max(512u, size / 2);
                }
            }
            if (size != requested) logf("shadow atlas: %u -> %u, %u tiles, %s", requested,
                size, (unsigned)tiles.size(), viewport ? "viewport" : "limited memory");
        }
    }
    f_.glassAtlas = tint ? tintSlot_ + 1 : 0;
    tileRes_ = std::min(size, atlasSize_) / grid;
    tileGrid_ = grid;
    for (size_t i = 0; i < tiles.size(); i++) { auto& t = tiles[i]; const float s = (float)tileRes_ / atlasSize_; t.rect = {s, s, (i % grid) * s, (uint32_t)(i / grid) * s}; t.texelWorld = 2 / (t.proj.x * tileRes_); }
    tileCount_ = (uint32_t)tiles.size(); tiles_ = tiles;
    // Reuse the mapped light upload. Two float4s per mesh bound the travel
    // distance of backlight, so an external blocker cannot act as an exit.
    const bool boundSss = set_.tier == 0 && !set_.subsurface && sc_.cam.type <= CAM_ORTHO && (sc_.hasSss || nprSss(vmSpec()));
    const size_t count = boundSss ? sc_.meshes.size() : 0;
    const VkDeviceSize bytes = kSssBoundsOffset + count * 2 * sizeof(vec4);
    const bool resized = lightBuf_.size < bytes || (!count && lightBuf_.size > bytes + (1u << 20));
    if (resized) {
        g_.destroy(lightBuf_);
        lightBuf_ = g_.buffer(bytes, "tier 0 lights", Mem::Upload);
    }
    if (count && (!done_ || resized)) {
        std::vector<vec4> boxes(count * 2);
        for (size_t k = 0; k < count; ++k) {
            const auto& mesh = sc_.meshes[k];
            if (!mesh.alive) continue;
            boxes[k*2] = {mesh.lo[0], mesh.lo[1], mesh.lo[2], 0};
            boxes[k*2+1] = {mesh.hi[0], mesh.hi[1], mesh.hi[2], 0};
        }
        g_.write(lightBuf_, kSssBoundsOffset, boxes.data(), boxes.size() * sizeof(vec4));
    }
    if (list.size() > 65536) list.resize(65536);
    if (!tiles.empty()) g_.write(lightBuf_, 0, tiles.data(), tiles.size() * sizeof(ShadowTile)); if (!list.empty()) g_.write(lightBuf_, maxTiles * sizeof(ShadowTile), list.data(), list.size() * sizeof(T0Light));
    if (proxies.size() > maxTiles) throw Error(Err::Generic, "too many light proxies"); const VkDeviceSize po = maxTiles * sizeof(ShadowTile) + 65536 * sizeof(T0Light); if (!proxies.empty()) g_.write(lightBuf_, po, proxies.data(), proxies.size() * sizeof(Light)); f_.t0Proxies = lightBuf_.addr + po;
    f_.shadowTiles = lightBuf_.addr; f_.t0Lights = lightBuf_.addr + maxTiles * sizeof(ShadowTile); f_.t0LightCount = (uint32_t)list.size(); f_.shadowAtlas = atlasSlot_ == ~0u ? 0 : atlasSlot_; f_.shadowCount = tileCount_; f_.t0Samples = std::max(set_.samples, 1u);
    const uint32_t ao = set_.ao == ~0u ? 1 : set_.ao, refl = set_.reflections == ~0u ? 1 : set_.reflections; f_.t0Flags = (envCount ? 1 : 0) | (accumulate ? 0 : 2) | (ao && !pano ? 4 : 0) | (refl && !pano ? 8 : 0);
}

// Culling for shadow views (vis.vert:SHADOW). A view keeps what can reach its clip volume: the four side planes and, for a perspective view,
// the near plane (nearClip: the pass clips there, no depth clamp; otherwise only what lies behind the light point goes).
// An instance is 8 points whose hull holds it plus a sphere around them; it is dropped only when all of it lies outside one plane, with a
// margin for the single precision of the GPU. Values that are not finite never count as outside.
struct TileCull {
    float m[3][4], sx, sy, nearZ, len, nx, ny; bool persp, nearClip;
    TileCull(const ShadowTile& t, bool nc) : sx(t.proj.x), sy(t.proj.y), nearZ(t.nearZ), persp(t.kind == 0), nearClip(nc) {
        const vec4* r = &t.view.r0; float s = 0; for (int k = 0; k < 3; k++) { m[k][0] = r[k].x; m[k][1] = r[k].y; m[k][2] = r[k].z; m[k][3] = r[k].w; s = std::max(s, std::sqrt(r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z)); }
        len = s * 1.001f; nx = std::sqrt(sx * sx + 1); ny = std::sqrt(sy * sy + 1); // len: how much the view stretches a radius ; nx, ny: lengths of the side plane normals
    }
    void to(const float* p, float* v) const { for (int k = 0; k < 3; k++) v[k] = m[k][0] * p[0] + m[k][1] * p[1] + m[k][2] * p[2] + m[k][3]; }
    bool misses(const float* q) const { // q: 28 floats of Scene::remapBox
        float v[3]; to(q + 24, v); const float rad = q[27] * len, w = persp ? -v[2] : 1.f, x = v[0] * sx, y = v[1] * sy, e = 1e-4f * (std::fabs(x) + std::fabs(y) + std::fabs(w)) + 1e-6f;
        if (!(rad >= 0) || !std::isfinite(x + y + w)) return false;
        // signed distances of the centre to the planes, positive outside
        const float rx = persp ? rad * nx : rad * std::fabs(sx), ry = persp ? rad * ny : rad * std::fabs(sy), dn = persp ? (nearClip ? nearZ - w : -w) : -1e30f;
        if (x - w > rx + e || -x - w > rx + e || y - w > ry + e || -y - w > ry + e || dn > rad + e) return true; // the sphere is outside one plane
        if (x - w < -rx - e && -x - w < -rx - e && y - w < -ry - e && -y - w < -ry - e && dn < -rad - e) return false; // the sphere is inside all of them
        bool l = true, r = true, b = true, u = true, n = persp;
        for (int c = 0; c < 8 && (l || r || b || u || n); c++) {
            to(q + 3 * c, v); const float cw = persp ? -v[2] : 1.f, cx = v[0] * sx, cy = v[1] * sy, ce = 1e-4f * (std::fabs(cx) + std::fabs(cy) + std::fabs(cw)) + 1e-6f;
            l &= cx < -cw - ce; r &= cx > cw + ce; b &= cy < -cw - ce; u &= cy > cw + ce; n &= persp && (nearClip ? cw < nearZ - ce : cw < -ce);
        }
        return l || r || b || u || n;
    }
};
// Per shadow view: the parts of a draw list whose instances can reach it. Drawing only these gives the same map.
std::vector<std::vector<Renderer::Run>> Renderer::tileRuns(const Scene::DrawList& l, bool nearClip, uint64_t* all, uint64_t* kept, const std::vector<uint8_t>* only) const { // only: the draws to consider, all when null
    std::vector<std::vector<Run>> out(tileCount_); const float* box = sc_.remapBox.data(); const size_t have = std::getenv("TAMBORA_NO_CULL") ? 0 : sc_.remapBox.size() / 28; // the switch is for tests and measurements: every instance in every view
    for (uint32_t t = 0; t < tileCount_; t++) { const TileCull cull(tiles_[t], nearClip); out[t].reserve(l.draws.size());
        for (uint32_t i = 0; i < l.draws.size(); i++) {
            if (only && !(*only)[i]) continue; const auto& dr = l.draws[i]; const uint64_t tris = sc_.meshes[dr.mesh].rec.triCount; uint32_t s = ~0u;
            for (uint32_t j = 0; j <= dr.count; j++) {
                const bool vis = j < dr.count && (dr.first + j >= have || !cull.misses(box + (size_t)(dr.first + j) * 28));
                if (vis && s == ~0u) s = j; else if (!vis && s != ~0u) { out[t].push_back({i, dr.first + s, j - s}); if (kept) *kept += tris * (j - s); s = ~0u; }
            }
            if (all) *all += tris * dr.count;
        }
    }
    return out;
}

void Renderer::rasterShadows() {
    if (!tileCount_) return; GfxDesc d = shadowDesc(0, {}); auto& po = pipes_["shadow"]; if (!po) po = raster("shadow", d);
    d = shadowDesc(1, alphaSpec()); std::string ka = "shadowA"; for (uint32_t v : d.spec) ka += "/" + std::to_string(v); auto& pa = pipes_[ka]; if (!pa && (sc_.hasAlpha || sc_.hasRefract)) pa = raster(ka, d); const VkPipeline o = po, a = pa; const VkDeviceAddress frame = frameAddr();
    const auto tc = std::chrono::steady_clock::now(); uint64_t all = 0, kept = 0; const auto runs = std::make_shared<const std::vector<std::vector<Run>>>(tileRuns(sc_.lists[Scene::ListShadow], true, &all, &kept));
    sc_.host("shadow views culled", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count());
    if (cullNote_ != sc_.version && std::getenv("TAMBORA_TIMINGS")) { cullNote_ = sc_.version; std::fprintf(stderr, "[tambora][cull] shadow views %u, primitives over all views %llu, drawn after culling %llu\n", tileCount_, (unsigned long long)all, (unsigned long long)kept); }
    gr_.pass("shadow maps", {Graph::r(atlas_, Use::Depth)}, [=, this](VkCommandBuffer c) {
        VkRenderingAttachmentInfo z{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}; z.imageView = atlas_.view; z.imageLayout = VK_IMAGE_LAYOUT_GENERAL; z.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; z.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO}; ri.renderArea.extent = {atlasSize_, atlasSize_}; ri.layerCount = 1; ri.pDepthAttachment = &z; vkCmdBeginRendering(c, &ri);
        for (uint32_t t = 0; t < tileCount_; t++) { const int x = int(t % tileGrid_ * tileRes_), y = int(t / tileGrid_ * tileRes_); VkViewport v{(float)x, (float)y, (float)tileRes_, (float)tileRes_, 0, 1}; VkRect2D s{{x, y}, {tileRes_, tileRes_}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &s); drawList(c, sc_.lists[Scene::ListShadow], o, a, t, frame, 0, &(*runs)[t]); }
        vkCmdEndRendering(c);
    });
    glassTint();
}

// Colour that refractive casters leave of each shadow view's light (tint atlas), for both ways of drawing the depth maps.
void Renderer::glassTint() {
    if (!f_.glassAtlas || !tileCount_) return; const VkDeviceAddress frame = frameAddr(); GfxDesc k = shadowDesc(2, sc_.spec(Scene::Runs::Glass)); std::string kg = "shadowG"; for (uint32_t v : k.spec) kg += "/" + std::to_string(v); auto& pg = pipes_[kg]; if (!pg) pg = raster(kg, k); const VkPipeline p = pg; const auto glass = std::make_shared<const std::vector<std::vector<Run>>>(tileRuns(sc_.lists[Scene::ListGlass], false)); // depth clamp: no near plane here
    gr_.pass("glass shadow tint", {Graph::r(tint_, Use::Color)}, [=, this](VkCommandBuffer c) { // no depth test: an opaque occluder hides the tint anyway
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}; a.imageView = tint_.view; a.imageLayout = VK_IMAGE_LAYOUT_GENERAL; a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE; a.clearValue.color = {{1, 1, 1, 0}};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO}; ri.renderArea.extent = {tint_.w, tint_.h}; ri.layerCount = 1; ri.colorAttachmentCount = 1; ri.pColorAttachments = &a; vkCmdBeginRendering(c, &ri); const float r = (float)tileRes_ * tint_.w / atlasSize_;
        for (uint32_t t = 0; t < tileCount_; t++) { const float x = t % tileGrid_ * r, y = t / tileGrid_ * r; VkViewport v{x, y, r, r, 0, 1}; VkRect2D s{{(int)x, (int)y}, {(uint32_t)r, (uint32_t)r}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &s); drawList(c, sc_.lists[Scene::ListGlass], p, VK_NULL_HANDLE, t, frame, 0, &(*glass)[t]); }
        vkCmdEndRendering(c);
    });
}

void Renderer::tier0Sample() {
    auto R = [](const Buffer& b, Use u) { return Graph::r(b, u); }; const auto sp = vmSpec(); const VkDeviceSize n = (VkDeviceSize)w_ * h_; const bool back = sc_.hasRefract && sc_.cam.type <= CAM_ORTHO;
    auto need = [&](Buffer& b, VkDeviceSize s, const char* nm) { if (!b) b = g_.buffer(s, nm); }; // one by one: an allocation that failed last time is tried again
    need(color_, n * 16, "tier 0 colour"); need(req_, n * 64, "reflection requests"); need(ao_, n * 16, "ambient occlusion"); if (back) { need(color1_, n * 16, "tier 0 back colour"); need(req1_, n * 64, "back requests"); need(hits1_, n * 20, "back hits"); }
    const bool sss = sc_.hasSss && !set_.subsurface && sc_.cam.type <= CAM_ORTHO; if (sss) need(t0Sss_, n * 48, "tier 0 subsurface");
    Push pu{};
    auto layer = [&](const Buffer& hits, const Buffer& col, const Buffer& rq, uint32_t k) {
        Push ps{}; ps.p[0] = hits.addr; ps.p[1] = col.addr; ps.p[2] = rq.addr; ps.p[3] = ao_.addr; ps.u[0] = k; std::vector<Graph::Ref> u = {R(hits, Use::CompR), R(col, Use::CompW), R(rq, Use::CompW), R(film_, Use::CompRW), R(ao_, Use::CompR)}; if (tileCount_) u.push_back(Graph::r(atlas_, Use::CompR)); if (f_.glassAtlas) u.push_back(Graph::r(tint_, Use::CompR));
        if (sss && !k) { ps.p[4] = t0Sss_.addr; u.push_back(R(t0Sss_, Use::CompW)); }
        if (!set_.subsurface && sc_.cam.type <= CAM_ORTHO && (sss || nprSss(sp)))
            ps.p[5] = lightBuf_.addr + kSssBoundsOffset;
        full(k ? "shade behind glass" : "shade", sc_.hasMedia() ? "t0_shade.comp:MEDIA" : "t0_shade.comp", ps, u, sp);
    };
    if (sc_.cam.type <= CAM_ORTHO) {
        if (back) { rasterVis(Scene::ListBack); Push pr{}; pr.p[0] = hits1_.addr; pr.u[0] = visSlot_; full("visibility resolve", "vis_resolve.comp", pr, {Graph::r(vis_, Use::CompR), R(hits1_, Use::CompW)}); }
        rasterVis(Scene::ListCamera); Push pr{}; pr.p[0] = hits_.addr; pr.u[0] = visSlot_; full("visibility resolve", "vis_resolve.comp", pr, {Graph::r(vis_, Use::CompR), R(hits_, Use::CompW)});
        lightShapes();
    } else { if (!g_.caps.rayQuery) throw Error(Err::BadArgument, "panoramic cameras need a GPU with ray query support"); pu.p[0] = hits_.addr; pu.p[1] = paths_.addr; pu.p[2] = qA_.addr; full("primary rays", "pt_init.comp", pu, {R(paths_, Use::CompW), R(qA_, Use::CompW), R(hits_, Use::CompW)}, traceSpec_); }
    // Triangle clusters culled on the GPU per view (shadows.cpp); without indirect draw counts, whole instances culled on the host. TAMBORA_NO_CULL
    // (tests, measurements) draws every instance into every view, the reference both must equal.
    if (g_.caps.drawCounts && !std::getenv("TAMBORA_NO_SHADOW_CLUSTERS") && !std::getenv("TAMBORA_NO_CULL"))
        rasterShadows(back);
    else rasterShadows();
    if (back) layer(hits1_, color1_, req1_, 1);
    if ((f_.t0Flags & 4) || (f_.filmPasses & 2)) { Push pa{}; pa.p[0] = hits_.addr; pa.p[1] = ao_.addr; full("ambient occlusion", "t0_ao.comp", pa, {R(hits_, Use::CompR), R(ao_, Use::CompW)}); }
    dataPasses(); if (sc_.hasMedia()) tier0Volumes(); layer(hits_, color_, req_, 0); if (sss) { Push ps{}; ps.p[0] = hits_.addr; ps.p[1] = color_.addr; ps.p[2] = t0Sss_.addr; full("screen-space subsurface", "t0_sss.comp", ps, {R(hits_, Use::CompR), R(color_, Use::CompRW), R(t0Sss_, Use::CompR), R(film_, Use::CompRW)}); }
    Push pc{}; pc.p[0] = hits_.addr; pc.p[1] = color_.addr; pc.p[2] = req_.addr; std::vector<Graph::Ref> u = {R(hits_, Use::CompR), R(color_, Use::CompR), R(req_, Use::CompR), R(film_, Use::CompRW)}; if (back) { pc.p[3] = hits1_.addr; pc.p[4] = color1_.addr; pc.p[5] = req1_.addr; for (auto* b : {&hits1_, &color1_, &req1_}) u.push_back(R(*b, Use::CompR)); } if (sc_.hasMedia()) { pc.p[6] = volHalf_.addr; u.push_back(R(volHalf_, Use::CompR)); }
    if (sr_.session) {
        pc.u[4] = 1 + f_.sampleIndex % srGroup();
        for (uint32_t j=0; j<3; ++j) { pc.u[j]=sr_.slot[j]; u.push_back(Graph::r(sr_.image[j],Use::CompRW)); }
    }
    full("screen-space rays", sc_.hasMedia() ? "t0_composite.comp:MEDIA" : "t0_composite.comp", pc, u);
}
} // namespace tb
