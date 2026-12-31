"""Glass shadows, subsurface scattering, motion blur, displacement, shadow catchers. Usage: test_matx.py [section ...] (lamps media glass sss motion displace catcher blender)"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'lib'))
from scenes import *
import subprocess, os
D = RESULTS / 'matx'; D.mkdir(parents=True, exist_ok=True); CHECKS = []
def check(name, ok, detail=''): CHECKS.append((name, bool(ok), str(detail))); print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True); return bool(ok)
def mean(im): return im[..., :3].reshape(-1, 3).mean(0)
def rnd(x): return [round(float(v), 4) for v in np.ravel(x)]
def rel(a, b): return float(np.abs(np.asarray(a) / np.maximum(np.asarray(b), 1e-9) - 1).max())
CAUSTICS, TINTED, OPAQUE = 0, 1, 2
class Scene(Scene):
    """Every sample is one GPU submission and waits its turn on the shared GPU. Tier 3 therefore renders k x k times larger with 1 / k^2 of the samples and
    averages blocks (with the box filter that is the same estimate). keep: smallest number of samples left; 0 switches it off."""
    def render(self, w, h, tier, n, keep=16, passes=(), **kw):
        k = next((k for k in (8, 4, 2) if keep and n // k ** 2 >= keep and w * k <= 2560), 1) if tier == 3 else 1; x = super().render(w * k, h * k, tier, max(n // k ** 2, 1), passes=passes, **kw)
        blk = lambda a: a.reshape(h, k, w, k, -1).mean((1, 3)); return x if k == 1 else (blk(x[0]), {p: blk(a) for p, a in x[1].items()}) if passes else blk(x)

# ---- glass shadows ---------------------------------------------------------------------------------------------------------
def slab_scene(light, rough=0., ior=1.5, color=(1, .5, .25), glass=True, floor_kw={}):
    """White floor under a horizontal pane, the camera looks at the floor from below the pane."""
    def build(e):
        s = Scene(e); s.add(s.mesh(*quad(30)), s.material(base=(.8, .8, .8), specular=0, **floor_kw))
        if glass: s.add(s.mesh(*box(1)), s.material(base=color, roughness=rough, transmission=1, ior=ior), T(0, 0, 2, (12, 12, .05)))
        s.world((0, 0, 0) if light != 'world' else (1, 1, 1))
        if light == 'sun': s.light('sun', T(0, 0, 10, rx=30), power=3, angle=math.radians(20))
        if light == 'area': s.light('rect', T(1, 0, 5, 1), power=800, size=(4, 4))
        if light == 'mesh': s.add(s.mesh(*box(1)), s.emission(strength=20), T(.5, 0, 5, (1.5, 1.5, .2)))
        s.camera((0, -3, 1.2), (0, 0, 0), fov=25); return s
    return build
KW = dict(clampIndirect=0, flags=6)
def glass_energy():
    for rough, n, tol in ((0., 2048, .03),):
        det, err = {}, 0.
        with gpu_lock(), Engine() as e:
            for L in ('sun', 'area', 'mesh', 'world'): m = [mean(slab_scene(L, rough)(e).render(96, 72, 3, k, glassShadows=g, **KW)) for g, k in ((CAUSTICS, n), (TINTED, 512))]; det[L] = [rnd(m[0]), rnd(m[1])]; err = max(err, rel(m[1], m[0]))
        check(f'floor under a glass pane, roughness {rough}: tinted shadows = path traced caustics ({tol:.0%})', err < tol, det)
def glass_identity():
    det, err = {}, 0.
    with gpu_lock(), Engine() as e:
        for L in ('sun', 'area', 'mesh', 'world'):
            for rough in (0., .5): a, b = (mean(slab_scene(L, rough, 1., (1, 1, 1), g)(e).render(96, 72, 3, 512, glassShadows=TINTED, **KW)) for g in (True, False)); det[f'{L} rough {rough}'] = rnd(a / b); err = max(err, rel(a, b))
        check('glass with IOR 1 changes nothing: no light counted twice or lost (1 %)', err < .01, det)
        a = mean(slab_scene('sun')(e).render(96, 72, 3, 256, glassShadows=OPAQUE, **KW)); check('opaque glass shadows block the light', a.max() < .02, rnd(a))
        # glossy floor: what the glossy lobe sees through glass bends, the diffuse part is filtered; the sum must stay the same
        def gl(g): s = slab_scene('area', 0., 1.5, (1, .5, .25), True)(e); s.add(s.mesh(*quad(5)), s.material(base=(.5, .5, .5), roughness=.3, specular=1.), T(0, 0, .01)); return mean(s.render(96, 72, 3, 2048 if g == 0 else 1024, glassShadows=g, **KW))
        a, b = gl(CAUSTICS), gl(TINTED); check('glossy floor under glass: same energy (3 %)', rel(b, a) < .03, [rnd(a), rnd(b)])
        m = {L: [mean(slab_scene(L)(e).render(96, 72, t, 64 if t == 0 else 512, glassShadows=TINTED, **dict(KW, maxBounces=12 if t == 0 else 0))) for t in (0, 3)] for L in ('sun', 'area')}; check('tier 0 pane shadow = tier 3 direct light (3 %)', max(rel(a, b) for a, b in m.values()) < .03, {k: [rnd(a), rnd(b)] for k, (a, b) in m.items()})
def glass_tiers():
    """Light samples and first bounces of the fast tiers pass glass as the Reference does: they took it for solid once, and what stood behind a pane was half as bright."""
    det, live = {}, {}
    with gpu_lock(), Engine() as e:
        for L in ('sun', 'area', 'mesh', 'world'):
            for name, kw in (('matt', {}), ('glossy', dict(floor_kw=dict(roughness=.3)))):
                pic = lambda tier, n, **q: mean(slab_scene(L, **kw)(e).render(96, 72, tier, n, glassShadows=TINTED, **dict(KW, **q))); ref = pic(3, 256)
                det[f'{L} {name}'] = [round(rel(pic(k, 128), ref), 4) for k in (1, 2)]; live[f'{L} {name}'] = [round(rel(pic(k, 32, denoiser=6), ref), 4) for k in (1, 2)]
        check('Speed and Quality light a floor under glass as the Reference does (3 %)', max(max(v) for v in det.values()) < .03, det)
        check('and so does the 3D view (4 %)', max(max(v) for v in live.values()) < .04, live); check('validation clean', e.info().validationErrors == 0)
def glass_pictures():
    with gpu_lock(), Engine() as e:
        def pic(tier, g, n=512, **q):
            s = Scene(e); s.add(s.mesh(*quad(8)), s.material(base=(.8, .8, .8), specular=0)); v, f, nr = sphere(64)
            s.add(s.mesh(v, f, nr), s.material(base=(.9, .25, .2), roughness=0, transmission=1, ior=1.45), T(-1.1, 0, 1, .9)); s.add(s.mesh(*box(1)), s.material(base=(.2, .55, .95), roughness=0, transmission=1, ior=1.5), T(1.3, .2, 1., (.9, .06, .9), rz=25))
            s.add(s.mesh(v, f, nr), s.material(base=(.8, .7, .2), roughness=.5), T(0, 1.6, .5, .5)); s.light('sun', T(0, 0, 5, rx=-50, rz=25), power=3, angle=math.radians(2)); s.world((.25, .3, .4)); s.camera((.5, -6, 3), (0, .2, .6), fov=38); return s.render(480, 320, tier, n, glassShadows=g, flags=6, **q)
        P = [(n, pic(t, g, k)) for n, t, g, k in (('tier 3 caustics (default)', 3, 0, 1024), ('tier 3 tinted', 3, 1, 512), ('tier 3 opaque', 3, 2, 512), ('tier 0', 0, 0, 64), ('tier 0 opaque', 0, 2, 64), ('tier 0 single frame', 0, 0, 1))]; sheet(D / 'glass.png', P, 3, 'Tinted glass shadows')
        # shadows on the open floor below the sphere and right of it; tier 0 has no light bouncing between floor and glass, so the reference is direct light
        ref = pic(3, 1, 512, maxBounces=0); r = np.s_[275:300, 60:240], np.s_[280:310, 400:470]; d = {k: [rnd(mean(im[b])) for im in (ref, P[3][1])] for k, b in zip(('sphere', 'pane'), r)}; check('tier 0 tint of both shadows = tier 3 tinted direct light (12 %)', max(rel(a, b) for a, b in d.values()) < .12, d)
        al = {}
        for tier in (3, 0):
            for film in (0, 1): s = Scene(e); s.add(s.mesh(*box(1)), s.material(base=(1, 1, 1), roughness=0, transmission=1, ior=1.5), T(0, 0, 0, (1, .05, 1))); s.world((.5, .5, .5)); s.camera((0, -5, 0), (0, 0, 0), fov=40); im = s.render(160, 120, tier, 256, flags=6 | 1 | (1024 if film else 0)); al[f'tier {tier} film glass {film}'] = [round(float(im[60, 80, 3]), 3), rnd(im[60, 80, :3]), float(im[5, 5, 3])]
        # two faces reflect 7.7 %; tier 0 knows the front face only (4 %)
        check('film transparent glass: alpha 1 without, reflected part with', all(al[f'tier {t} film glass 0'][0] > .99 and abs(al[f'tier {t} film glass 1'][0] - a) < .015 and al[f'tier {t} film glass 1'][2] == 0 for t, a in ((3, .077), (0, .04))), al)
        check('validation clean', e.info().validationErrors == 0)
def glass(): glass_energy(); glass_identity(); glass_tiers(); glass_pictures()

# ---- subsurface ------------------------------------------------------------------------------------------------------------
METHODS = dict(BURLEY=0, RANDOM_WALK=1, RANDOM_WALK_SKIN=2, RANDOM_WALK_LEGACY=3)
def sss_mat(s, method='RANDOM_WALK', base=(.8, .8, .8), radius=(1., .2, .1), scale=1., weight=1., roughness=.5, ior=1.5, sss_ior=1.4, aniso=0., specular=0.):
    c = np.zeros(50, np.float32)
    for k, (o, n, d) in PRIN.items(): c[o:o + n] = dict(base=base, sss=weight, sss_radius=radius, sss_scale=scale, roughness=roughness, ior=ior, sss_ior=sss_ior, sss_aniso=aniso, specular=specular).get(k, d)
    return s._mat(np.concatenate([np.array([word0(OPS['OP_CL_PRINCIPLED']), (1 | METHODS[method] << 1) << 24], np.uint32), np.full(10, NONE, np.uint32), c.view(np.uint32), np.array([OPS['OP_END']], np.uint32)]), 0, NONE, F_SSS, ior)
def look(eye, target, up=(0, 0, 1)): eye, target = np.asarray(eye, float), np.asarray(target, float); z = eye - target; z /= np.linalg.norm(z); x = np.cross(up, z); x /= np.linalg.norm(x); M = np.eye(4); M[:3] = np.stack([x, np.cross(z, x), z, eye], 1); return M
def furnace(e, method, A, r=.5, size=5., tier=3, n=256, M=None, baked=False, **kw):
    s = Scene(e); v, f = box(size)[:2]
    if baked: v = v @ M[:3, :3].T; f = np.asarray(f)[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else f; M = None
    s.add(s.mesh(v, f), sss_mat(s, method, (A,) * 3, (r,) * 3, **kw), M); s.world((1, 1, 1)); s.camera((0, -4 * size, 0), (0, 0, 0), fov=10); return float(s.render(48, 48, tier, n, clampIndirect=0, diffuseBounces=12)[..., :3].mean())
def sss_furnace():
    """White world. Burley keeps the albedo; a walk at albedo 1 returns all light and never more than it got."""
    with gpu_lock(), Engine() as e:
        r = {m: [round(furnace(e, m, A), 3) for A in (.5, 1.)] for m in METHODS}; check('white furnace: Burley returns the albedo, the walk everything at albedo 1, nothing more than 1', abs(r['BURLEY'][0] - .5) < .005 and abs(r['BURLEY'][1] - 1) < .005 and abs(r['RANDOM_WALK'][1] - 1) < .005 and max(v[1] for v in r.values()) < 1.005, r)
        a = {m: [round(furnace(e, m, .5, x), 3) for x in (1e-3, 1e-6)] for m in ('BURLEY', 'RANDOM_WALK')}; check('tiny radii on a 10 m cube lose no light', all(.38 < v < .56 for q in a.values() for v in q), a)
        M = T(0, 0, 0, (-1, .5, 1.5), rz=20); m = [round(furnace(e, 'RANDOM_WALK', .8, M=M, baked=k), 3) for k in (0, 1)]; check('mirrored, unevenly scaled object = the same shape as vertices (0.5 %)', abs(m[0] - m[1]) < .005, m)
        # a cube lit from behind, seen from the dark side. Diffusion length at albedo .8: 5.3 radii, so exp(-2 / .105) * lamp = 3e-6 may come through
        def dark(method):
            s = Scene(e); bx = s.mesh(*box(1)); s.add(bx, sss_mat(s, method, radius=(.02, .02, .02))); s.add(bx, sss_mat(s, method, radius=(.3, .3, .3)), T(0, 2, 0)); s.world((0, 0, 0)); s.light('rect', T(0, 6, 0, rx=-90), power=5000, size=(1.9, 1.9))
            s.camera((0, -5, 0), (0, 0, 0), fov=30); return float(s.render(64, 64, 3, 256, clampIndirect=0)[20:44, 20:44, :3].mean())
        d = {m: dark(m) for m in ('BURLEY', 'RANDOM_WALK')}; check('no light through a block 100 mean free paths thick that touches a lit one', max(d.values()) < 1e-4, d); check('validation clean', e.info().validationErrors == 0)
def sss_picture():
    """Spheres with growing radius, the three other methods, a thin slab lit from behind."""
    def sc(e):
        s = Scene(e); s.add(s.mesh(*quad(12)), s.material(base=(.5, .5, .5), specular=0)); v, f, n = sphere(96); b = s.mesh(v, f, n); A, R = (.8, .45, .3), (1., .35, .15)
        for i, (m, r) in enumerate((('RANDOM_WALK', .02), ('RANDOM_WALK', .12), ('RANDOM_WALK', .5), ('BURLEY', .12), ('RANDOM_WALK_SKIN', .12))): s.add(b, sss_mat(s, m, A, R, r, specular=.5, roughness=.35), T(-3 + 1.5 * i, 0, .65, .65))
        s.add(s.mesh(*box(1)), sss_mat(s, 'RANDOM_WALK', A, R, .3), T(0, 1.6, .9, (3.4, .06, .9))); s.world((.12, .14, .18)); s.light('sun', T(0, 0, 5, rx=-60, rz=25), power=4, angle=.05); s.light('rect', T(-3, -5, 4, rx=45, rz=-30), power=250, size=(1.5, 1.5)); s.camera((0, -8, 2.6), (0, .2, .7), fov=56, aspect=2.4); return s
    with gpu_lock(), Engine() as e: W, H = 960, 400; im = [('tier 3: walk .02, .12, .5, Burley, skin; slab lit from behind', sc(e).render(W, H, 3, 512)), ('tier 3, fast subsurface', sc(e).render(W, H, 3, 256, subsurface=1)), ('tier 0', sc(e).render(W, H, 0, 64))]; check('validation clean', e.info().validationErrors == 0)
    sheet(D / 'sss.png', im, 1, 'Subsurface scattering')
def sss(): sss_furnace(); sss_picture()

# ---- motion blur -----------------------------------------------------------------------------------------------------------
def angle_normals(v, f):
    """Per corner normals of a smooth mesh: angle weighted, as Blender."""
    p = v[f]; g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); g /= np.linalg.norm(g, axis=1, keepdims=True); N = np.zeros((len(v), 3))
    for k in range(3): a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]; w = np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)); np.add.at(N, f[:, k], g * w[:, None])
    return (N / np.linalg.norm(N, axis=1, keepdims=True))[f.reshape(-1)]
def weld(v, f): q, i = np.unique(np.round(v, 6), axis=0, return_inverse=True); return q, i.reshape(-1)[f]
def motion_cases():
    """Every case: build(engine, t): t None = blurred (open and closing pose), else the sharp pose at that time, made here without the engine's interpolation."""
    def base(e, cam=None, cam2=None):
        s = Scene(e); s.add(s.mesh(*quad(6)), s.material(base=(.6, .6, .6)), T(0, 0, -1)); s.world((.3, .35, .45)); s.light('sun', T(0, 0, 5, rx=35, rz=40), power=3, angle=.05); s.camera((0, -7, 2.5), (0, 0, 0), fov=36, M=cam, M_next=cam2); return s
    sv, sf = weld(*sphere(32)[:2]); far = sv * (1.25, .8, 1) + np.stack([.9 * sv[:, 2], 0 * sv[:, 0], .35 * np.sin(3 * sv[:, 0])], 1); near_ = sv * (1.02, 1, .97) + np.stack([.25 * sv[:, 2], 0 * sv[:, 0], 0 * sv[:, 0]], 1)
    bar = lambda t: T(-.8 + 1.6 * t, 0, .2 * t, (1.8, .18, .18 + .3 * t), ry=15 + 100 * t)
    def rot(e, t): s = base(e); m = [s.material(base=(.8, .25, .1)), s.material(base=(.1, .3, .8), roughness=.2)]; s.add(s.mesh(*box(1), tri_mat=np.arange(12) // 2 % 2), m, bar(t or 0), bar(1) if t is None else None); return s
    def deform(end):
        def go(e, t): s = base(e); v = sv if t is None else sv * (1 - t) + end * t; s.add(s.mesh(v, sf, angle_normals(v, sf), v_next=end if t is None else None), s.material(base=(.7, .6, .2), roughness=.3)); return s
        return go
    def camera(e, t):
        M = lambda t: T(-1.2 * t, -7, 2.5 + .5 * t, rx=70) @ T(rz=20 * t); s = base(e, M(t or 0), M(1) if t is None else None); s.add(s.mesh(*box(.8)), s.material(base=(.8, .3, .2)), T(rz=30)); return s
    def light(e, t): s = base(e); s.world((.02, .02, .02)); s.lights.clear(); s.add(s.mesh(*box(1)), s.emission((1, .7, .4), 12), T(-2 + 4 * (t or 0), 0, 1.5, .25), T(2, 0, 1.5, .25) if t is None else None); return s
    return {'rotating, growing bar': rot, 'deformed mesh (rebuilt)': deform(far), 'deformed mesh (refitted)': deform(near_), 'moving camera': camera, 'moving emissive box': light}
def motion():
    W, H, items, det, ok = 240, 180, [], {}, True; times = [k / 25 for k in range(1, 25)]; big = lambda s, t, n, **q: s.render(W * 4, H * 4, t, n, keep=0, **q)[..., :3].reshape(H, 4, W, 4, 3).mean((1, 3)) # 24 samples lie exactly at these times (radical inverse, base 5)
    with gpu_lock(), Engine() as e:
        for name, build in motion_cases().items():
            for tier, M in ((3, 2), (0, 24)): # tier 0 shares its light points between all pixels of a sample: both sides need the same set
                if tier == 0 and name not in ('rotating, growing bar', 'moving camera'): continue
                kw = dict(clampIndirect=0, filterType=0); a = big(build(e, None), tier, 24, **kw); b = np.mean([big(build(e, t), tier, M, seed=k if tier else 0, **kw) for k, t in enumerate(times)], 0); d = np.abs(a - b); c = big(build(e, 0), tier, 4, **kw); blur = np.abs(c - b).mean()
                det[f'{name}, tier {tier}'] = r = dict(mean_abs=round(float(d.mean() / b.mean()), 4), p999=round(float(np.quantile(d.max(-1), .999)), 3), blur=round(float(blur / b.mean()), 3), mean=rel(mean(a), mean(b)).__round__(4)); ok &= r['mean_abs'] < .02 and r['mean'] < .006 and r['blur'] > 3 * r['mean_abs']; items += [(f'{name}, tier {tier}, blurred', a), ('mean of 24 sharp frames', b), ('difference x8', d * 8)]
        check('motion blur = mean of sharp frames at the same times (mean difference 2 %, brightness 0.6 %)', ok, det); check('validation clean', e.info().validationErrors == 0)
    sheet(D / 'motion.png', items, 6, 'Motion blur against the mean of sharp frames')

# ---- displacement ----------------------------------------------------------------------------------------------------------
def op(name, dst=0, mode=0, args=(), imm=()):
    """One instruction; args: register number or a tuple of constants. A register operand still owns constant words: (reg, size)."""
    r = [255 if not isinstance(a, list) else a[0] for a in args]; r += [255] * (-len(r) % 4); k = [x for a in args for x in (a if not isinstance(a, list) else [0.] * a[1])]
    w = [r[i] | r[i + 1] << 8 | r[i + 2] << 16 | r[i + 3] << 24 for i in range(0, len(r), 4)] + f2u(k).tolist() + list(imm); return [OPS['OP_' + name] | dst << 8 | mode << 16 | (1 + len(w)) << 24] + w
def displaced(s, amount, mid=.5, noise=3., base=(0, 0, 0), roughness=.5, specular=0.):
    """Principled material whose displacement program is noise (object coordinates) or, with noise 0, a constant height `amount`."""
    c = np.zeros(50, np.float32)
    for k, (o, n, d) in PRIN.items(): c[o:o + n] = dict(base=base, roughness=roughness, specular=specular).get(k, d)
    surf = [word0(OPS['OP_CL_PRINCIPLED']), 1 << 24] + [NONE] * 10 + c.view(np.uint32).tolist() + [OPS['OP_END'] | 1 << 24]
    prog = (op('TEXCOORD', 0, 2, (), (NONE, 0)) + op('TEX_NOISE', 4, 2 | 1 << 2 | 32, ([0, 3], (0.,), (noise,), (3.,), (.5,), (2.,), (0.,), (1.,), (0.,))) if noise else []) + op('DISPLACE', 8, 0, ([4, 3] if noise else (1., 0, 0), (mid if noise else 0.,), (amount,), (0., 0., 0.))) + op('OUT3', 0, 0, ([8, 3],)) + [OPS['OP_END'] | 1 << 24]
    return s._mat(np.array(surf + prog, np.uint32), 0, NONE, 0, 1.5, pcd=len(surf))
def cube_mesh(n, split=False):
    """Cube [-1,1]^3 of 6 n x n faces with hard edges: one vertex per position, or (split) separate faces. Returns v, f, corner normals."""
    g = np.linspace(-1, 1, n + 1); V, Q, N = [], [], []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.meshgrid(g, g, indexing='ij'); p = np.zeros((n + 1, n + 1, 3)); p[..., ax] = sg; p[..., (ax + 1) % 3] = u; p[..., (ax + 2) % 3] = v; i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).reshape(-1) + sum(map(len, V)); a, b, c, d = i, i + n + 1, i + n + 2, i + 1
            q = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); q = q if sg > 0 else q[:, ::-1]; V.append(p.reshape(-1, 3)); Q.append(q); N.append(np.tile(np.eye(3)[ax] * sg, (len(q) * 3, 1)))
    v, f, nr = np.concatenate(V), np.concatenate(Q), np.concatenate(N); return (v, f, nr) if split else (*weld(v, f), nr)
def ball(n=48): v, f = weld(*sphere(n)[:2]); return v, f, angle_normals(v, f)
def lit(im): return int((im[..., :3].max(-1) > 1e-4).sum())
def inside(e, put, n=512):
    """Pixels that see the white world from inside closed black objects: six perspective views per tier."""
    r = {}
    for tier in (3, 0):
        c = 0
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, .01, 1), (0, .01, -1)): s = Scene(e); put(s); s.world((1, 1, 1)); s.camera((.013, .007, .011), np.array(d) + (.013, .007, .011), fov=92, aspect=1, near=.001); c += lit(s.render(n, n, tier, 8, clampIndirect=0))
        r[f'tier {tier}'] = c
    return r
def dicing(space, rate, cam=None, w=512, h=512, M=None, fov=40., mx=10, aspect=1.):
    k = math.tan(math.radians(fov) / 2); I = np.eye(4); return dict(space=space, rate=rate, maxSubdivisions=mx, width=w, height=h, offscreenScale=4., matrix=tuple((I if M is None else M)[:3].reshape(-1)), worldToCamera=tuple(np.linalg.inv(I if cam is None else cam)[:3].reshape(-1)), frustum=(-k, k, -k / aspect, k / aspect))
def displace_cracks():
    cv, cf, cn = cube_mesh(16); sv, sf, sn = ball(48); rng = np.random.default_rng(1); mats = lambda s: [displaced(s, .5), displaced(s, .15), s.material(base=(0, 0, 0), specular=0)]
    inner = look((.013, .007, .011), (.013, 1, .011)); pix = dicing(0, 12., inner, fov=92); obj = dicing(1, .02)
    qv, qf, qn = cube_mesh(2); bv, bf, bn = ball(5); cases = {
        'cube, hard edges, 3 materials': lambda s: s.add(s.mesh(cv, cf, cn, tri_mat=rng.integers(0, 3, len(cf))), mats(s)),
        'cube, flat shaded': lambda s: s.add(s.mesh(cv, cf, tri_mat=rng.integers(0, 3, len(cf))), mats(s)),
        'sphere, 2 materials': lambda s: s.add(s.mesh(sv, sf, sn, tri_mat=(sv[sf][:, :, 0].mean(1) > .1).astype(int)), mats(s)[:2]),
        'mirrored, uneven scale': lambda s: s.add(s.mesh(sv, sf, sn), displaced(s, .4), T(0, 0, 0, (-1.3, .8, 1.), rz=20)),
        'diced cube (pixels)': lambda s: s.add(s.mesh(qv, qf, qn, tri_mat=np.arange(len(qf)) % 3, dicing=pix), mats(s)), 'diced sphere (pixels)': lambda s: s.add(s.mesh(bv, bf, bn, tri_mat=np.arange(len(bf)) % 2, dicing=pix), mats(s)[:2]), 'diced sphere (object)': lambda s: s.add(s.mesh(bv, bf, bn, dicing=obj), displaced(s, .4))}
    uv, uf, un = cube_mesh(16, True)
    with gpu_lock(), Engine() as e:
        r = {k: inside(e, p) for k, p in cases.items()}; ctl = inside(e, lambda s: s.add(s.mesh(uv, uf, un), displaced(s, .5)), 256)
        check('displacement has no cracks: bright pixels seen from inside closed black objects = 0', all(v == 0 for x in r.values() for v in x.values()), r); check('control: faces with separate vertices do open and the count notices it', min(ctl.values()) > 50, ctl); check('validation clean', e.info().validationErrors == 0)
def displace_values():
    sv, sf, sn = ball(64); DP, PP = 1, 3
    with gpu_lock(), Engine() as e:
        def sph(put, tier, **kw): s = Scene(e); put(s); s.world((.2, .25, .3)); s.light('sun', T(0, 0, 5, rx=50, rz=30), power=3, angle=.05); s.camera((0, -6, 1), (0, 0, 0), fov=30, **kw); return s
        d = {}
        for tier in (3, 0): a, b = (sph(p, tier).render(240, 180, tier, 128, clampIndirect=0)[..., :3] for p in (lambda s: s.add(s.mesh(sv, sf, sn), displaced(s, .25, noise=0, base=(.7, .5, .3))), lambda s: s.add(s.mesh(sv * 1.25, sf, sn), s.material(base=(.7, .5, .3), specular=0)))); d[f'tier {tier}'] = round(float(np.abs(a - b).mean() / b.mean()), 5)
        check('constant displacement of a sphere = larger sphere, picture and shading (0.5 %)', max(d.values()) < .005, d)
        # raster and rays must hit the same surface
        put = lambda s: s.add(s.mesh(sv, sf, sn), displaced(s, .6, base=(.7, .5, .3))); z = [sph(put, 3, lens_radius=l).render(240, 180, 3, 1, passes=(DP,), hasDof=int(l > 0), filterType=0, seed=3)[1][DP][..., 0] for l in (0., 1e-7)]; both = (z[0] < 100) & (z[1] < 100) & (z[0] > 0) & (z[1] > 0); q = (z[0] - z[1])[both]; check('raster and ray tracing see the same displaced vertices (depth; the sub-pixel position differs, so steep places may)', abs(np.median(q)) < .001 and np.quantile(np.abs(q), .9) < .03 and both.sum() > 5000, dict(median=float(np.median(q)), q90=float(np.quantile(np.abs(q), .9)), displacement=.6, pixels=int(both.sum())))
        # borders: the lower triangle index decides, for the whole vertex
        g = np.array([[x, y, 0] for y in (-1, 1) for x in (-1, 0, 1)], float); f = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]); r = {}
        for n, sw in (('0.4 | 0.1', (.4, .1)), ('0.1 | 0.4', (.1, .4))): s = Scene(e); s.add(s.mesh(g, f, np.tile([0, 0, 1.], (12, 1)), tri_mat=[0, 0, 1, 1]), [displaced(s, a, noise=0) for a in sw]); s.camera((0, 0, 5), (0, 0, 0), ortho=1.9, aspect=1, up=(0, 1, 0)); p = s.render(191, 191, 3, 1, passes=(PP,), filterType=0)[1][PP]; r[n] = [round(float(p[95, x, 2]), 3) for x in (2, 95, 188)]
        check('material borders take the height of the first triangle (as Cycles)', abs(r['0.4 | 0.1'][1] - .4) < .01 and abs(r['0.1 | 0.4'][1] - .1) < .01, r); check('validation clean', e.info().validationErrors == 0)
def displace_pictures():
    W, H = 360, 270; items = []; cv, cf, cn = cube_mesh(48); bv, bf, bn = ball(6); cam = look((0, -6, 2.2), (0, 0, 0)); M = T(1.35, 0, 0, rz=15)
    with gpu_lock(), Engine() as e:
        for tier in (3, 0):
            for name, fine in (('plain coarse sphere', False), ('adaptive subdivision', True)):
                s = Scene(e); s.add(s.mesh(*quad(8)), s.material(base=(.5, .5, .5)), T(0, 0, -1.3)); s.add(s.mesh(cv, cf, cn, tri_mat=(cv[cf][:, :, 2].mean(1) > 0).astype(int)), [displaced(s, .35, base=(.7, .3, .15)), displaced(s, .12, noise=8., base=(.2, .4, .7), specular=.5, roughness=.3)], T(-1.35, 0, 0, .85, rz=30))
                s.add(s.mesh(bv, bf, bn, dicing=dicing(0, 1.5, cam, W, H, M, 36, aspect=4 / 3) if fine else None), displaced(s, .35, noise=4., base=(.75, .7, .6)), M); s.world((.35, .4, .5)); s.light('sun', T(0, 0, 5, rx=55, rz=40), power=3, angle=.03); s.camera((0, -6, 2.2), (0, 0, 0), fov=36); items.append((f'{name}, tier {tier}', s.render(W, H, tier, 128)[..., :3]))
        check('validation clean', e.info().validationErrors == 0)
    sheet(D / 'displacement.png', items, 2, 'Displaced cube (hard edges, two materials) and sphere')
def displace(): displace_cracks(); displace_values(); displace_pictures()

# ---- shadow catcher, ambient occlusion ---------------------------------------------------------------------------------------
CATCH, DPASS = 1, {'ao': 22, 'catcher': 23}
def catcher_scene(e, light, flags=CATCH, things=True, floor=True, color=(.7, .7, .7), world=(.3, .3, .3)):
    s = Scene(e); v, f, n = sphere(64)
    if floor: s.add(s.mesh(*quad(30)), s.material(base=(.6, .5, .4), specular=0), flags=flags)
    if things: m = s.material(base=color, specular=0); s.add(s.mesh(v, f, n), m, T(-.7, 0, .8, .8)); s.add(s.mesh(*box(1)), m, T(1.2, .6, .5, (.4, .4, .5), rz=30))
    s.world(world)
    if light == 'sun': s.light('sun', T(0, 0, 5, rx=45, rz=40), power=2.5, angle=math.radians(6))
    if light == 'area': s.light('rect', T(-3, -2, 4, rx=-25, ry=-35), power=400, size=(1, 1))
    s.camera((0, -5, 3), (0, 0, .4), fov=40); return s
KC = dict(clampIndirect=0, filterType=0, keep=64) # the shadow is a ratio of two sums: too few samples bias it
def catcher():
    W, H = 320, 240; over = lambda fg, bg: fg[..., :3] + bg[..., :3] * (1 - fg[..., 3:4]); items, det, dark = [], {}, {}
    with gpu_lock(), Engine() as e:
        for tier, n, tol in ((3, 512, .015), (0, 64, .03)):
            for L in ('sun', 'area', 'world'):
                r = lambda fl, **k: catcher_scene(e, L, **k).render(W, H, tier, n, flags=6 | fl, **KC); fg, direct, plate = r(1), r(0, flags=0), r(0, flags=0, things=False); c = over(fg, plate); d = np.abs(c - direct[..., :3]).mean() / direct[..., :3].mean(); det[f'tier {tier} {L}'] = round(float(d), 4)
                dark[f'tier {tier} {L}'] = round(float(fg[..., 3][direct[..., 1] < plate[..., 1] * .7].min()), 3); items += [(f'tier {tier} {L}: composite', c), ('rendered directly', direct[..., :3]), ('difference x8', np.abs(c - direct[..., :3]) * 8), ('alpha', np.repeat(fg[..., 3:4], 3, 2))]
        check('shadow catcher over the empty plate = scene rendered directly (mean difference tier 3 1.5 %, tier 0 3 %)', all(v < (.015 if 'tier 3' in k else .03) for k, v in det.items()), det)
        al = {}
        for tier in (3, 0):
            a = catcher_scene(e, 'sun', things=False).render(W, H, tier, 32, flags=7, **KC); im, p = catcher_scene(e, 'sun').render(W, H, tier, 64, flags=7, passes=(DPASS['catcher'],), **KC); p = p[DPASS['catcher']]
            b = catcher_scene(e, 'sun', flags=0).render(W, H, tier, 64, flags=7, **KC); o = catcher_scene(e, 'sun').render(W, H, tier, 64, flags=6, **KC); w = catcher_scene(e, 'sun', floor=False, world=(0, 0, 0)).render(W, H, tier, 16, flags=7, **KC)
            clear = im[..., 3] < .02; al[f'tier {tier}'] = dict(empty_alpha=float(a[..., 3].max()), empty_rgb=float(a[..., :3].max()), plain_floor_alpha=float(b[..., 3].min()), pass_on_free_floor=rnd([p[clear][:, :3].mean()]), pass_min=rnd([p[..., :3].min()]), opaque_film_free_floor=rnd(mean(o[clear])), opaque_film_shadow=rnd([o[200, 40:120, :3].min()]))
            if tier == 3: items.append(('opaque film: world behind the catcher', o[..., :3])); items.append(('catcher pass', p[..., :3]))
        ok = all(v['empty_alpha'] < 1e-3 and v['empty_rgb'] < 1e-5 and v['plain_floor_alpha'] > .999 and abs(v['pass_on_free_floor'][0] - 1) < .02 and rel(v['opaque_film_free_floor'], (.3, .3, .3)) < .02 for v in al.values()); check('a catcher alone is invisible, its pass is 1, an opaque film shows the world behind it', ok, al)
        # a moving object, transparency in front, catchers among themselves
        s = catcher_scene(e, 'sun', things=False); s.add(s.mesh(*box(1)), s.material(), T(0, 2, 0, (3, .05, 2)), flags=CATCH); m = s.render(W, H, 3, 64, flags=7, **KC); check('catchers do not darken each other (tier 3)', m[..., 3].max() < 1e-3, float(m[..., 3].max()))
        check('validation clean', e.info().validationErrors == 0)
    sheet(D / 'catcher.png', items, 4, 'Shadow catcher composites against direct renders')
def ao():
    # floor point under a sphere of radius r whose centre is h above it: visibility 1 - r^2 h / d^3 (form factor, sphere above the horizon)
    W = 129; r, h = .5, 1.; res = {}; items = []; A = DPASS['ao']
    with gpu_lock(), Engine() as e:
        def im(tier, n, dist=1e3, **k):
            s = Scene(e); v, f, nr = sphere(96); s.add(s.mesh(*quad(50)), s.material(base=(.2, .2, .2)), T(0, 0, 0)); s.add(s.mesh(v, f, nr), s.material(), T(0, 0, h, r), mask=127 & ~1); s.camera((0, 0, 5), (0, 0, 0), ortho=6, aspect=1, up=(0, 1, 0)); s.world((1, 1, 1)); return s.render(W, W, tier, n, passes=(A,), aoDistance=dist, filterType=0, **k)[1][A][..., 0]
        x = np.linspace(-3 + 3 / W, 3 - 3 / W, W); X, Y = np.meshgrid(x, x); want = 1 - r * r * h / (X * X + Y * Y + h * h) ** 1.5; a = im(3, 1024); err = float(np.abs(a - want).mean()); near = float(abs(a[60:69, 60:69].mean() - want[60:69, 60:69].mean())); far = im(3, 256, dist=.3)
        check('ambient occlusion pass under a sphere = analytic visibility (mean .01, below the centre .005); nothing beyond the distance', err < .01 and near < .005 and abs(far.mean() - 1) < 1e-4, dict(mean_abs=round(err, 4), centre=rnd([a[60:69, 60:69].mean(), want[60:69, 60:69].mean()]), short=float(far.mean())))
        pic = lambda t, n: catcher_scene(e, 'world', flags=0).render(320, 240, t, n, passes=(A,), aoDistance=1., flags=6)[1][A][..., :3]; p3, p0 = pic(3, 512), pic(0, 64); check('validation clean', e.info().validationErrors == 0)
    sheet(D / 'ao.png', [('tier 3 pass', p3), ('tier 0 pass', p0), ('difference x4', np.abs(p3 - p0) * 4), ('under a sphere', np.repeat(a[..., None], 3, 2)), ('analytic', np.repeat(want[..., None], 3, 2)), ('difference x20', np.repeat(np.abs(a - want)[..., None], 3, 2) * 20)], 3, 'Ambient occlusion pass')
def catchers(): catcher(); ao()

# ---- through the add-on ------------------------------------------------------------------------------------------------------
def through_blender():
    """Scenes made in Blender, through the add-on with the real library. The sheet is for the eye."""
    f = ROOT / 'tests/lib/matx_blender.py'; out = OUT / 'matx/blender.npz'; out.parent.mkdir(parents=True, exist_ok=True); out.unlink(missing_ok=True)
    r = subprocess.run([os.environ['BLENDER'], '-b', '--factory-startup', '-P', str(f), '--', 'TAMBORA', '64', '2', str(out)], capture_output=True, text=True, timeout=1400, env=dict(os.environ, TAMBORA_LIB=os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so'))))
    check('Blender scenes render through the add-on', out.exists(), '' if out.exists() else (r.stdout + r.stderr)[-2500:])
    if out.exists():
        R = np.load(out); B, N, P = (R[k][..., :3] for k in ('displacement method BUMP', 'bump node', 'no displacement')); d = [round(float(np.abs(a - b).mean()), 5) for a, b in ((B, N), (N, P))]; check('displacement as bump = a Bump node of the same height, and it shows', d[0] < .15 * d[1] and d[1] > .002, dict(to_bump_node=d[0], bump_to_plain=d[1]))
        sheet(D / 'blender.png', [(k, R[k][..., :3] + (.5 * (1 - R[k][..., 3:4]))) for k in R.files], 3, 'Through the add-on (transparent film over grey)')

def media():
    """A box of nearly empty fog around everything sends all paths through the volume passes: nothing may change."""
    def sc(e, fog):
        s = Scene(e); v, f, n = sphere(48); b = s.mesh(v, f, n); s.add(s.mesh(*quad(8)), s.material(base=(.6, .6, .6)), flags=CATCH); s.add(b, s.material(base=(.9, .3, .2), transmission=1, roughness=0), T(-1.4, 0, .7, .6)); s.add(b, sss_mat(s, scale=.2), T(0, 0, .6, .6)); s.add(b, s.material(base=(.2, .4, .8)), T(1.4, -.3, .6, .5), M_next=T(1.4, .4, .6, .5))
        if fog: s.add(s.mesh(*box(1)), s.volume(scatter=(1e-6,) * 3), T(0, 0, 0, (7, 7, 7)))
        s.world((.3, .35, .4)); s.light('rect', T(-2, -2, 4, rx=-20, ry=-20), power=300, size=(1, 1)); s.camera((0, -6, 3), (0, 0, .5), fov=40); return s
    with gpu_lock(), Engine() as e:
        d = {}
        for tier in (3, 0):
            (a, pa), (b, pb) = (sc(e, k).render(400, 300, tier, 512 if tier else 32, passes=(22,), flags=1 | 6, glassShadows=1) for k in (0, 1)); d[f'tier {tier}'] = dict(picture=round(float(np.abs(a - b).mean()), 5), brightness=round(float(abs(b[..., :3].mean() / a[..., :3].mean() - 1)), 5), alpha=round(float(abs(b[..., 3].mean() - a[..., 3].mean())), 5), ao=round(float(np.abs(pa[22] - pb[22]).mean()), 5))
        check('fog of density 1e-6 changes nothing: glass shadows, subsurface, motion, catcher, ambient occlusion', all(x['brightness'] < .004 and x['alpha'] < .004 and x['picture'] < .012 and x['ao'] < .01 for x in d.values()), d); check('validation clean', e.info().validationErrors == 0)

def lamps():
    """A lamp with nodes (linear falloff: radiance x distance) next to a strong plain one. The engine once took the material id for the program address, which left such lamps black."""
    def sc(e, kind):
        s = Scene(e); s.add(s.mesh(*quad(6)), s.material(base=(.8, .8, .8), specular=0)); s.material(); s.camera((0, 0, 9), (0, 0, 0), ortho=6, up=(0, 1, 0), aspect=1); s.world((0, 0, 0))
        code = np.concatenate([np.array([OPS['OP_FALLOFF'] | 1 << 16 | 4 << 24, 0xffffffff], np.uint32), f2u([200., 0.]), np.array([OPS['OP_CL_EMISSION'] | 255 << 16, 0, 0xffff00ff], np.uint32), f2u([1., 1., 1., 0.]), np.array([OPS['OP_END']], np.uint32)])
        if kind < 2: s.light('point', T(0, 0, 2), power=400 if kind == 0 else 1, radius=.05, mask=126)
        if kind == 1: s.lights[-1].material = s._mat(code, 0, NONE, 1, 1.5, fam=128 | 16 | 4096 | 1024)
        s.light('point', T(1, 0, 2), power=150, radius=.05, mask=126); return s
    with gpu_lock(), Engine() as e:
        y, x = np.mgrid[0:120, 0:120]; far = np.sqrt(((x - 59.5) / 20) ** 2 + ((y - 59.5) / 20) ** 2 + 4) / 2 - .025; d = {} # the program sees the distance to the lamp's surface
        for tier in (3, 0): P, N, O = (sc(e, k).render(120, 120, tier, 1024 if tier else 16)[..., 0] for k in (0, 1, 2)); r = (N - O) / np.maximum(P - O, 1e-6); d[f'tier {tier}'] = dict(below=round(float(r[50:70, 50:70].mean()), 4), falloff=round(float((r / far)[10:110, 10:110].mean()), 4))
        check('lamp with nodes: tier 3 exact under the lamp and along the falloff (2 %); tier 0, which uses one mean brightness per lamp (lamp_gain.comp), lit within 25 %', abs(d['tier 3']['falloff'] - 1) < .02 and abs(d['tier 3']['below'] - 1) < .02 and abs(d['tier 0']['below'] - 1) < .25, d); check('validation clean', e.info().validationErrors == 0)

SECTIONS = dict(lamps=lamps, media=media, glass=glass, sss=sss, motion=motion, displace=displace, catcher=catchers, blender=through_blender)
PARTS = dict(catcher_scenes=catcher, ao=ao, glass_energy=glass_energy, glass_identity=glass_identity, glass_tiers=glass_tiers, glass_pictures=glass_pictures, sss_furnace=sss_furnace, sss_picture=sss_picture, displace_cracks=displace_cracks, displace_values=displace_values, displace_pictures=displace_pictures)
def main(names):
    t = time.time()
    for n in names or SECTIONS:
        try: (SECTIONS.get(n) or PARTS[n])()
        except Exception as x: traceback.print_exc(); check(f'section {n}', False, f'{type(x).__name__}: {x}')
    ok = all(c[1] for c in CHECKS); (D / ('checks.json' if not names else f'checks_{"_".join(names)}.json')).write_text(json.dumps(dict(passed=ok, seconds=round(time.time() - t, 1), checks=[dict(name=n, ok=o, detail=d) for n, o, d in CHECKS]), indent=1)); print('MATX', 'PASS' if ok else 'FAIL', f'{sum(c[1] for c in CHECKS)}/{len(CHECKS)}', f'{time.time() - t:.0f}s'); return ok
if __name__ == '__main__': sys.exit(0 if main(sys.argv[1:]) else 1)
