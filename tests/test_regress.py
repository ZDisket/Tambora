"""One check per defect found by reviews; each failed before its fix."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent / 'lib'))
from scenes import *
WHITE = dict(base=(1, 1, 1), specular=0, roughness=1)
def mean(a): return float(a[..., :3].mean())
def main():
    g = Gate(91, 19)
    with gpu_lock(), Engine() as e:
        def floor(s, half=50, **m): s.add(s.mesh(*quad(half)), s.material(**(WHITE | m)))
        def cam(s, eye=(0, 0, 6), fov=8): s.camera(eye, (0, 0, 0), fov, 1., up=(0, 1, 0))
        def world_program():
            r = {}
            for seed in (0, 1, 7):
                for tier, n in ((0, 64), (3, 256)): s = Scene(e); floor(s); s.world((0, 0, 0), 1., material=s.emission((1, 1, 1), 1.)); cam(s); r[f't{tier} seed {seed}'] = mean(s.render(48, 48, tier=tier, samples=n, seed=seed))
            g.check('uniform world made with nodes lights a white floor to 1', all(abs(v - 1) < .02 for v in r.values()), {k: round(v, 3) for k, v in r.items()})
            s = Scene(e); s.add(s.mesh(*sphere(48)), s.material(base=(1, 1, 1), metallic=1, roughness=.1)); s.world((1, 1, 1), 1.); s.camera((0, -5, 0), (0, 0, 0), 20, 1.); s.render(32, 32, tier=0, samples=8)
            s.world((0, 0, 0), 1., material=s.emission((.2, .5, 1), 1.)); r = [s.render(48, 48, tier=t, samples=64)[20:28, 20:28, :3].mean((0, 1)) for t in (0, 3)]; g.check('changing the world replaces its texture', all(np.allclose(x, (.2, .5, 1), atol=.03) for x in r), np.round(r, 3).tolist())
        g.run('world_program', world_program)
        def budget():
            out = []
            for tier, n in ((0, 1024), (3, 1024)):
                s = Scene(e); floor(s); s.world((0, 0, 0), 0.); s.light('rect', T(0, 0, 2), power=100., size=(6, .5))
                for k in range(23): s.light('point', T(60 + 3 * k, 0, 3), power=3000., radius=.2)
                s.camera((0, 0, 12), (0, 0, 0), 36, 4., up=(0, 1, 0)); a = s.render(128, 32, tier=tier, samples=n); out.append(a[12:20, :, 0].reshape(8, 16, 8).mean((0, 2)))
            d = np.abs(out[0] - out[1]) / out[1].max(); g.check('a lamp picked rarely still lights with its whole area', d.max() < .12, f'largest difference {d.max():.3f} of the peak')
        g.run('budget', budget)
        def shapes():
            r = []
            for lamps in ([], [dict(power=1e-6, size=(4, 4))], [dict(power=1e-6, size=(4, 4))] * 5):
                s = Scene(e); floor(s); s.world((1, 1, 1), 1.); [s.light('rect', T(0, 0, 1 + .01 * k), **l) for k, l in enumerate(lamps)]; cam(s, (4, 0, 3)); r.append(mean(s.render(48, 48, samples=512)))
            g.check('lamps do not block light', all(abs(v - 1) < .015 for v in r), np.round(r, 4).tolist())
            s = Scene(e); s.add(s.mesh(*quad(1)), s.emission((0, 0, 1), 1.)); s.light('rect', T(0, 0, 1, rx=180), power=4 * math.pi, size=(1, 1), color=(1, 0, 0)); s.world((0, 0, 0), 0.); s.camera((0, 0, 5), (0, 0, 0), 4, 1., up=(0, 1, 0)); a = s.render(16, 16, samples=16)[..., :3].mean((0, 1)); g.check('what lies behind a lamp shows through', np.allclose(a, (4, 0, 1), atol=.02), a.round(3).tolist())
        g.run('shapes', shapes)
        def visibility():
            R = dict(diffuse=8, glossy=16); rows = {}
            import re as _re; src = (ROOT / 'shaders/shared/types.h').read_text(); K = {m[0]: int(m[1]) for m in _re.findall(r'(RAY_\w+)\s*=\s*(\d+)u', src)}
            for nm, mat, off in (('diffuse', WHITE, 'RAY_DIFFUSE'), ('metal', dict(base=(1, 1, 1), metallic=1, roughness=.3), 'RAY_GLOSSY')):
                for tier, n in ((0, 64), (3, 256)):
                    s = Scene(e); floor(s, **mat); s.world((0, 0, 0), 0.); s.light('rect', T(0, 0, 3), power=200., size=(2, 2), mask=127 & ~K[off]); cam(s, (4, 0, 5)); rows[f'{nm} t{tier}'] = mean(s.render(32, 32, tier=tier, samples=n))
            g.check('lamp hidden from a ray kind gives it no light', all(v < 1e-4 for v in rows.values()), rows)
            s = Scene(e); floor(s); s.world((0, 0, 0), 0.); s.light('rect', T(0, 0, 3), power=200., size=(2, 2)); s.lights[-1].maxBounces = 0; cam(s, (4, 0, 5)); a = mean(s.render(32, 32, samples=512)); s.lights[-1].maxBounces = 1024; b = mean(s.render(32, 32, samples=512)); g.check('lamp with bounce limit 0 still lights what the camera sees', abs(a / b - 1) < .01, f'{a:.4f} {b:.4f}')
        g.run('visibility', visibility)
        def lifetime():
            s = Scene(e); m = s.mesh(*sphere(64)); B.call('tbMeshRemove', e.h, m); s = Scene(e); m2 = s.mesh(*sphere(32))
            for _ in range(3): v, f = sphere(40)[:2]; v = np.ascontiguousarray(v, np.float32); f = np.ascontiguousarray(f, np.uint32); d = B.make('tbMeshDesc', vertCount=len(v), triCount=len(f), positions=s._p(v), indices=s._p(f)); i = C.c_uint32(m2); B.call('tbMesh', e.h, C.byref(d), C.byref(i))
            s.add(m2, s.material()); s.world((1, 1, 1), 1.); s.camera((0, -5, 0), (0, 0, 0), 20, 1.); a = s.render(32, 32, samples=4); g.check('removing and replacing meshes before the first render', np.isfinite(a).all() and a.mean() > .1, f'{a.mean():.3f}')
        g.run('lifetime', lifetime)
        def emitters():
            rows = {}
            for nm, M, hs in (('near', T(0, 0, 2, rx=180), 1.), ('small', T(1, 0, 3, rx=180), .3)):
                out = []
                for tier, n in ((0, 512), (3, 512)): s = Scene(e); floor(s); s.add(s.mesh(*quad(hs)), s.emission((1, 1, 1), 10.), M); s.world((0, 0, 0), 0.); s.camera((6, 0, 1.2), (0, 0, 0), 14, 1.); a = s.render(64, 64, tier=tier, samples=n); out.append(a[32:, :, 0].reshape(4, 8, 8, 8).mean((1, 3)))
                rows[nm] = float(np.abs(out[0] - out[1]).max() / out[1].max())
            g.check('emissive meshes light the scene in the raster tier', all(v < .1 for v in rows.values()), rows)
            out = []
            for tier in (0, 3): s = Scene(e); floor(s, base=(.9, .9, .9), metallic=1, roughness=.35); s.add(s.mesh(*quad(1)), s.emission((1, 1, 1), 10.), T(0, 3, 2, rx=110)); s.world((0, 0, 0), 0.); s.camera((0, -6, 3), (0, 0, 0), 30, 1.); out.append(s.render(64, 64, tier=tier, samples=256))
            r = out[0][30:, :, 0].mean() / out[1][30:, :, 0].mean(); g.check('emissive meshes make highlights in the raster tier', .75 < r < 1.35, f'ratio {r:.3f}')
        g.run('emitters', emitters)
        def holdout():
            r = {}
            src = (ROOT / 'shaders/shared/types.h').read_text(); H = int(re.search(r'INST_HOLDOUT\s*=\s*(\d+)u', src)[1])
            for tier in (0, 3): s = Scene(e); s.add(s.mesh(*quad(1)), s.material(), flags=H); s.world((1, 1, 1), 1.); s.camera((0, 0, 5), (0, 0, 0), 10, 1., up=(0, 1, 0)); r[tier] = float(np.abs(s.render(16, 16, tier=tier, samples=8)).max())
            g.check('holdout objects cut a hole (no colour, no alpha)', max(r.values()) == 0, r)
        g.run('holdout', holdout)
        def history():
            def small(): s = Scene(e); floor(s); s.add(s.mesh(*sphere(24)), s.material(), T(0, 0, 1)); s.world((.1, .1, .1), 1.); s.light('point', T(2, -2, 4), power=300., radius=.1); s.camera((0, -7, 4), (0, 0, .5), 35, 1.); return s.render(96, 96, tier=0, samples=1)
            a = small(); s = Scene(e); floor(s); [s.light('point', T(k, 0, 4), power=100., radius=.1) for k in range(10)]; s.world((0, 0, 0), 0.); cam(s); s.render(32, 32, tier=0, samples=1); g.check('raster tier does not depend on earlier scenes', np.array_equal(a, small()))
        g.run('history', history); g.check('validation clean', e.info().validationErrors == 0, e.info().validationErrors)
        def far():
            r = []
            for o in (0., 1e5): s = Scene(e); s.add(s.mesh(*quad(20)), s.material(), T(o, o, 0)); s.add(s.mesh(*sphere(32)), s.material(), T(o, o, 1)); s.world((1, 1, 1), 1.); s.camera((o, o - 8, 3), (o, o, .8), 30, 1.); r.append(s.render(96, 96, samples=64)[..., :3].mean(-1))
            g.check('100 km from the origin: same picture, black only at the contact line', abs(r[1].mean() / r[0].mean() - 1) < .01 and (r[1] < .02).mean() < .006, f'mean {r[0].mean():.4f} {r[1].mean():.4f}, black pixels {(r[1] < .02).mean():.4f}')
        g.run('far', far)
        def lifted():
            def r(lamp):
                s = Scene(e); s.add(s.mesh(*sphere(6)), s.material(base=(.8, .8, .8), specular=0, roughness=1)); s.world((0, 0, 0), 1.); M = T(0, -1.6, 1.6, rx=80)
                s.light('rect', M, power=math.pi * 4, size=(2, 2)) if lamp else s.add(s.mesh(*quad(1)), s.emission((1, 1, 1), 1.), M)
                s.camera((6, 0, 2), (0, 0, 0), 20, 1.); return s.render(64, 64, tier=3, samples=512, maxBounces=0)
            a, b = r(False), r(True); m = b[..., 1] > .05; q = a[..., 1][m] / b[..., 1][m]; g.check('a glowing mesh lights a coarse smooth surface without bands', np.percentile(q, 5) > .95 and abs(np.median(q) - 1) < .02, f'{m.sum()} pixels, p5 {np.percentile(q, 5):.3f} median {np.median(q):.3f} p95 {np.percentile(q, 95):.3f}')
        g.run('lifted', lifted)
        def selfshadow():
            def r(a):
                s = Scene(e); floor(s, 20, base=(.5, .5, .5)); s.add(s.mesh(*box(.3)), s.emission((1, 1, 1), 2.), T(0, 0, .4, rz=a)); s.world((0, 0, 0), 1.)
                s.camera((0, 0, 9), (0, 0, 0), 40, 1., up=(0, 1, 0)); p = s.render(96, 96, tier=0, samples=256, ao=0)[..., 1]; y, x = np.mgrid[:96, :96]; d = np.hypot(x - 47.5, y - 47.5); return p[(d > 22) & (d < 44)].mean()
            v = [r(a) for a in (0, 7, 13, 25, 31.7, 44, 58, 71)]; g.check('a glowing box is as bright at any rotation (raster tier)', max(v) / min(v) < 1.03, [round(float(q), 5) for q in v])
        g.run('selfshadow', selfshadow)
        def leaving(): # Junk Shop's hang (28 Dec): light leaving an object it was scattered in meets a white surface without a material. Where the way in was dark and smooth, the colour passes looked that material up, far outside of all memory, and the card stood still
            r = {}
            for tier, n in ((3, 64), (2, 32), (1, 16)):
                s = Scene(e); floor(s, 9); s.add(s.mesh(*sphere(48)), s.material(base=(.04, .04, .04), sss=1, sss_radius=(1, 1, 1), sss_scale=.3, roughness=.02), T(0, 0, 1)); s.world((1, 1, 1), 1.); s.camera((0, -6, 2), (0, 0, 1), 25, 1.)
                a, p = s.render(96, 96, tier=tier, samples=n, passes=(11, 14, 17)); r[tier] = float(a[30:60, 34:62, :3].mean()), float(p[11][30:60, 34:62, :3].mean()), float(np.abs(p[17][..., :3]).max()), bool(all(np.isfinite(v).all() for v in (a, *p.values()))) # 11, 14, 17: diffuse, glossy, transmission colour
            g.check('subsurface scattering under a smooth dark surface, with colour passes', all(.02 < m < .2 and abs(d - .0384) < .001 and t == 0 and ok for m, d, t, ok in r.values()), r)
        g.run('leaving', leaving)
        def wide(): # one ground of kilometres left the shadows of everything else a few texels, in Raster: false light along the foot of walls
            def r(size, sun):
                s = Scene(e); w = s.material(base=(.7, .7, .7), specular=0, roughness=1); s.add(s.mesh(*quad(12)), w); b = s.mesh(*box(1))
                if size: s.add(s.mesh(*quad(size)), w, T(0, 0, -.02))
                for at, by in (((0, 1.5, 1), (4, .2, 2)), ((-1.9, 0, 1), (.2, 3, 2)), ((0, 0, 2.05), (4, 3, .1)), *(((-1.2 + .6 * k, .3, .3), (.12, .12, .6)) for k in range(5))): s.add(b, w, T(*at, by))
                s.world((.02,) * 3 if sun else (.6, .75, 1.)); s.light('sun', T(0, 0, 5, rx=50, rz=20), power=3, angle=.02) if sun else 0; s.camera((3, -5, 2), (0, .2, .6), 45, 1.5); return s.render(240, 160, 0, 64)[55:, :, :3]
            d = {}
            for sun in (0, 1): a, b = r(0, sun), r(3500, sun); d['sun' if sun else 'sky'] = round(float(np.abs(a - b).mean() / a.mean()), 4)
            g.check('a ground of 3.5 km does not spoil the shadows of a small room (raster tier, 8 %)', max(d.values()) < .08, d)
        g.run('wide', wide)
    def norays():
        with gpu_lock(), Engine(no_rt=True) as a, Engine() as b:
            r = []
            for x in (a, b): s = Scene(x); s.add(s.mesh(*quad(20)), s.material()); s.light('rect', T(0, 0, 3, rx=60), power=300., size=(1.5, 1.5)); s.light('point', T(2, 1, 1), power=50., radius=.3); s.world((.1, .1, .1), 1.); s.camera((0, -9, 2), (0, 0, 1.5), 45, 1.); r.append(s.render(96, 96, tier=0, samples=16))
            g.check('raster tier is the same without ray tracing', np.array_equal(*r), f'{r[0].mean():.4f} {r[1].mean():.4f}'); g.check('validation clean without ray tracing', a.info().validationErrors == 0)
    g.run('norays', norays); return g.finish()
if __name__ == '__main__': sys.exit(0 if main() else 1)
