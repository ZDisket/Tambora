"""Tiers 1 and 2. python tests/test_realtime.py [part ...]"""
import sys, pathlib, subprocess; from unittest.mock import patch
sys.path.insert(0, str(pathlib.Path(__file__).parent / 'lib'))
from rt_scenes import *
RES = RESULTS / 'realtime'; parts = {}; WHITE = dict(base=(1, 1, 1), specular=0, roughness=1)
def part(f): parts[f.__name__] = f; return f
def mean(a): return float(a[..., :3].mean())
def rms(a, r): return float(np.sqrt(((a - r)[..., :3] ** 2).mean()) / r[..., :3].mean())

@part
def accumulate(g, e):
    """Average of independent tier 2 frames = tier 3"""
    items = []
    for nm, make in SCENES.items():
        s = make(e); r = lit(s, tier=3, samples=4096, clampIndirect=0, seed=11); a = lit(s, tier=2, samples=256, clampIndirect=0); t = lit(s, tier=3, samples=256, clampIndirect=0); b, bt = block_error(a, r), block_error(t, r); q = mean(a) / mean(r)
        g.check(f'accumulated tier 2 = tier 3: {nm}', abs(q - 1) < .01 and np.quantile(b, .99) < .05 and rms(a, r) < 1.05 * rms(t, r), f'mean {q:.4f}, 8x8 blocks p99 {np.quantile(b, .99):.3f} max {b.max():.3f} (tier 3 at 256: {np.quantile(bt, .99):.3f} {bt.max():.3f}), rms {rms(a, r):.3f} (tier 3 {rms(t, r):.3f})')
        items += [(f'{nm}: tier 3, 4096', r), ('tier 2, 256 frames', a), ('difference x5 + .3', np.clip((a - r)[..., :3] * 5 / mean(r) * .3 + .3, 0, 1)), ('tier 3, 256', t)]
    sheet(RES / 'accumulate.png', items, 4, 'Accumulated tier 2 against tier 3, visible emitters removed')

@part
def special(g, e):
    """Transparency, lamps in the way, furnace, film passes, the lifted shadow origin"""
    def cmp(nm, s, n=512, tol=.01, **kw):
        kw = dict(clampIndirect=0, denoiser=0) | kw; r = s.render(128, 128, tier=3, samples=4 * n, seed=5, **kw); a = s.render(128, 128, tier=2, samples=n, **kw); b = block_error(a, r, 16); g.check(f'tier 2 = tier 3: {nm}', abs(mean(a) / mean(r) - 1) < tol and b.max() < .06, f'mean {mean(a) / mean(r):.4f} block {b.max():.3f}'); return a, r
    def ground(**kw): s = Scene(e); s.add(s.mesh(*quad(20)), s.material(**(WHITE | kw))); s.camera((0, -7, 3), (0, 0, .8), 30, 1.); return s
    s = ground(); s.add(s.mesh(*sphere(32)), s.material(**WHITE), T(0, 0, 1)); s.world((1, 1, 1), 1.); a, r = cmp('white furnace', s, maxBounces=62, diffuseBounces=62); g.check('furnace is 1', abs(mean(a) - 1) < .02, f'{mean(a):.4f}')
    s = ground(base=(.6, .6, .6)); q = s.mesh(*quad(1)); s.add(q, s.material(base=(.9, .2, .2), alpha=.4), T(-.8, 0, 1, rx=90)); s.add(q, s.material(transmission=1, base=(.4, .9, .5), roughness=.0), T(1.2, .5, 1, (1, 1, 1), rx=90)); s.add(s.mesh(*sphere(32)), s.material(), T(0, 1.6, 1)); s.light('rect', T(1, -1, 4), power=200., size=(1, 1)); s.world((.3, .4, .5), 1.); cmp('alpha and coloured glass', s)
    s = ground(); s.light('rect', T(0, 0, 1.5, rx=180), power=30., size=(2, 2)); s.light('point', T(1, -1, 2), power=60., radius=.4); s.world((.2, .2, .2), 1.); cmp('lamps in the way of rays', s)
    from functools import partial; D = dict(dd=5, di=6, gd=8, gi=9); s = cornell(e); P = range(5, 14); out = [s.render(96, 96, tier=t, samples=n, denoiser=0, clampIndirect=0, passes=P, passMask=sum(1 << p for p in P) | 1)[1] for t, n in ((2, 512), (3, 2048))]; bad = {p: round(mean(out[0][p]) / mean(out[1][p]), 3) for p in P if mean(out[1][p]) > 1e-4}; g.check('light passes agree', all(abs(v - 1) < .03 for v in bad.values()), bad)
    def r(lamp, t):
        s = Scene(e); s.add(s.mesh(*sphere(6)), s.material(base=(.8, .8, .8), specular=0, roughness=1)); s.world((0, 0, 0), 1.); M = T(0, -1.6, 1.6, rx=80)
        s.light('rect', M, power=math.pi * 4, size=(2, 2)) if lamp else s.add(s.mesh(*quad(1)), s.emission((1, 1, 1), 1.), M)
        s.camera((6, 0, 2), (0, 0, 0), 20, 1.); return s.render(64, 64, tier=t, samples=512, maxBounces=0, denoiser=0)
    for t in (1, 2): a, b = r(False, t), r(True, t); m = b[..., 1] > .05; q = a[..., 1][m] / b[..., 1][m]; g.check(f'a glowing mesh lights a coarse smooth surface without bands, tier {t}', np.percentile(q, 5) > .95 and abs(np.median(q) - 1) < .02, f'p5 {np.percentile(q, 5):.3f} median {np.median(q):.3f} p95 {np.percentile(q, 95):.3f}')

@part
def gate4(g, e):
    """Soft shadows (on the denoised picture), reflections in the right place, tier 1 = tier 0 for direct light on diffuse surfaces"""
    def ground(**kw): s = Scene(e); s.add(s.mesh(*quad(20)), s.material(**(GREY | kw))); s.world((0, 0, 0), 0.); return s
    items = []
    for t in (1, 2):
        widths = []
        for size in (.2, .8, 2.):
            s = ground(); s.add(s.mesh(*quad(1)), s.material(**GREY), T(-1, 0, 1)); s.light('rect', T(-1.5, 0, 4), power=200., size=(size, size)); s.camera((0, -.01, 9), (0, 0, 0), 30, 1.); a = live(s, 32, 512, 512, t, denoiser=5)[-1]; r, m = truth(s, 512, 512, 256)
            # the shadow edge falls 0.5 m beside the caster's, or the caster hides its penumbra from the camera. 512 pixels: at 128 the denoiser's smallest radius is a tenth of the picture.
            # Scaled between darkest and brightest: the lit floor darkens away from the lamp, so its far end is no reference
            def edge(x): l = x[224:288, 264:464].mean((0, 2)); l = (l - l.min()) / (l.max() - l.min()); return float(np.interp(.9, np.maximum.accumulate(l), np.arange(200)) - np.interp(.1, np.maximum.accumulate(l), np.arange(200)))
            widths.append((edge(a), edge(r))); items += [(f'tier {t}, lamp {size} m', a), ('tier 3', r)]
        w = np.array(widths); g.check(f'shadows soften as the lamp grows, tier {t}', w[0, 0] < w[1, 0] < w[2, 0] and np.abs(w[:, 0] - w[:, 1]).max() < np.maximum(1.5, .2 * w[:, 1]).max(), f'10-90 % width in pixels (tier, tier 3): {w.round(1).tolist()}')
        s = ground(base=(.9, .9, .9), metallic=1, roughness=0); s.add(s.mesh(*sphere(48)), s.emission((1, 1, 1), 5.), T(.6, 0, 1, .2)); s.camera((0, -6, 2), (0, 0, 0), 40, 1.); a = live(s, 16, 256, 256, t)[-1][..., 1]
        def at(P): f = np.array((0, 6, -2.)); f /= np.linalg.norm(f); x = np.array((1., 0, 0)); y = np.cross(x, f); d = np.array(P) - (0, -6, 2); k = 128 / math.tan(math.radians(20)) / d.dot(f); return 127.5 + d.dot(x) * k, 127.5 - d.dot(y) * k
        for nm, P in (('ball', (.6, 0, 1)), ('its mirror image', (.6, 0, -1))):
            x, y = at(P); Y, X = np.mgrid[:256, :256]; m = ((X - x) ** 2 + (Y - y) ** 2 < 30 ** 2) & (a > 1); c = (float(X[m].mean()), float(Y[m].mean())) if m.any() else (0, 0); g.check(f'{nm} is where geometry puts it, tier {t}', math.hypot(c[0] - x, c[1] - y) < 1, f'{c[0]:.2f} {c[1]:.2f}, expected {x:.2f} {y:.2f}')
    s = ground(); s.add(s.mesh(*sphere(48)), s.material(**RED), T(0, 0, .6, .6)); s.light('point', T(2, -2, 4), power=300., radius=.02); s.camera((0, -6, 3), (0, 0, .4), 35, 1.); kw = dict(maxBounces=0); a1, a0 = live(s, 32, 256, 256, 1, indirect=0, **kw)[-1], s.render(256, 256, tier=0, samples=32, **(kw | BOX))[..., :3]
    q = a1.sum(2) / np.maximum(a0.sum(2), 1e-6); m = a0.sum(2) > .2 * np.median(a0.sum(2)); g.check('tier 1 = tier 0: direct light on diffuse surfaces', abs(mean(a1) / mean(a0) - 1) < .05 and abs(np.median(q[m]) - 1) < .05, f'mean {mean(a1) / mean(a0):.4f}, pixel ratio p5 {np.percentile(q[m], 5):.3f} p50 {np.median(q[m]):.3f} p95 {np.percentile(q[m], 95):.3f}'); items += [('tier 1', a1), ('tier 0', a0)]
    sheet(RES / 'gate4.png', items, 4, 'Gate 4: lamp size 0.2, 0.8, 2 m; tier 1 against tier 0')

@part
def gate5(g, e):
    """Linearity, colour bleeding, no leaks. Measured on the denoised picture; linearity without the temporal antialiasing, whose neighbourhood clamp works on compressed colours"""
    items = []
    for t in (1, 2):
        s = cornell(e, emitter=False); s.light('rect', T(0, 0, 1.98), power=40., size=(.5, .5)); a = live(s, 24, 128, 128, t, seed=1, denoiser=5, antialiasing=0)[-1]; s.lights[0].power *= 2; b = live(s, 24, 128, 128, t, seed=1, denoiser=5, antialiasing=0)[-1]; g.check(f'twice the light, twice the brightness, tier {t}', abs(mean(b) / mean(a) - 2) < .02, f'{mean(b) / mean(a):.4f}')
        s.lights[0].power /= 2; a = live(s, 32, 512, 512, t, seed=1, denoiser=5)[-1]; r, m = truth(s, 512, 512, 256); near = lambda x: float(x[448:488, 72:120, 0].mean() / x[448:488, 72:120, 1].mean()) / float(x[448:488, 240:272, 0].mean() / x[448:488, 240:272, 1].mean()); g.check(f'red wall colours the floor as in tier 3, tier {t}', near(r) > 1.05 and abs(near(a) / near(r) - 1) < .05, f'red/green near the wall against the middle: {near(a):.3f}, tier 3 {near(r):.3f}'); items += [(f'tier {t}', a), ('tier 3', r)]
        lum_ = []
        for side in (-1, 1): # one sheet of triangles between a lit and a dark half
            s = Scene(e); q, w = room(s, front=True); s.add(q, w, T(0, 0, 1, rx=0, ry=90)); s.light('point', T(-.5, .2, 1.3), power=30., radius=.05); s.world((0, 0, 0), 0.); s.camera((.5 * side, -.9, 1), (.5 * side, 1, .9), 60, 1.); a = live(s, 24, 128, 128, t)[-1]; lum_.append(mean(a)); items.append((f'tier {t} ' + ('lit half' if side < 0 else 'dark half x1000'), a if side < 0 else a * 1000))
        g.check(f'a thin wall does not leak, tier {t}', lum_[1] < 1e-3 * lum_[0], f'dark / lit = {lum_[1] / lum_[0]:.2e}')
        s = Scene(e); room(s, front=True); s.world((1, 1, 1), 1.); s.camera((0, -.9, 1), (0, 1, .9), 60, 1.); a = live(s, 24, 128, 128, t)[-1]; g.check(f'a closed room stays dark in a white world, tier {t}', mean(a) < 1e-3, f'{mean(a):.2e}')
    sheet(RES / 'gate5.png', items, 4, 'Gate 5: colour bleeding, thin wall')

DEN = dict(RELAX=4, REBLUR=5, builtin=6)
@part
def realtime(g, e):
    """Real time with each denoiser: still pictures and a moving ball. One sheet for the eye; numbers only catch gross errors in brightness, flicker and trails"""
    items = []
    for nm in ('cornell', 'many_lights', 'glossy'):
        s = SCENES[nm](e); r, m = truth(s, 384, 384, 512); items.append((f'{nm}: tier 3', r))
        for lab, d in DEN.items():
            a = still(s, 32, 384, 384, denoiser=d); b = still(s, 1, 384, 384, denoiser=d, start=False); q, _, k = compare(a, r, m); boil = compare(b, a, m)[1]; items.append((f'{lab}, 32 frames', a))
            g.check(f'still picture plausible and steady: {nm}, {lab}', abs(q - 1) < .1 and np.quantile(k, .99) < .5 and boil < .03, f'brightness {q:.3f}, 8x8 blocks p99 {np.quantile(k, .99):.2f}, next frame differs by {boil:.4f}')
    s = cornell(e, boxes=False); k = s.add(s.mesh(*sphere(48)), s.material(base=(.8, .8, .8), roughness=1, specular=0), T(-.6, -.3, .5, .25)); P = lambda i: T(-.6 + .05 * i, -.3, .5, .25); N = 16; place(s, k, P(N)); r, m = truth(s, 384, 384, 512); items.append(('ball: tier 3', r))
    for lab, d in DEN.items(): # the floor the shadow has left must be as bright as if the ball had never been there
        place(s, k, P(N)); f0 = still(s, 32, 384, 384, denoiser=d); place(s, k, P(0)); still(s, 16, 384, 384, denoiser=d); f = live(s, N, 384, 384, start=False, denoiser=d, each=lambda j: place(s, k, P(j + 1), P(j))); floor = np.s_[346:359, 50:160]; trail = float(np.abs(f[-1][floor] - f0[floor]).mean() / f0[floor].mean())
        g.check(f'a moving ball leaves no shadow trail: {lab}', trail < .1, f'{trail:.3f} of the floor brightness'); items.append((f'{lab}, frame {N} of motion', f[-1]))
    sheet(RES / 'realtime.png', items, 4, 'Tier 2 in real time: 32 still frames, and the last frame of a ball crossing the room')

def shown(s, w, h): a = np.zeros((h, w, 4), np.float16); B.call('tbReadView', s.e.h, a.ctypes.data_as(C.c_void_p)); return a[::-1].astype(np.float32)
@part
def upscale(g, e):
    """FSR upscaling of the 3D view: right place, brightness and coverage, no trails, and no trace of it once it is off"""
    items = []; W = 384; up = lambda k, **kw: dict(antialiasing=2, outputWidth=W, outputHeight=W, upscaleSharpness=.2, denoiser=6) | kw; kinds = dict(native=W, quality=256, performance=192)
    for nm in ('cornell', 'glossy'):
        s = SCENES[nm](e); r, m = truth(s, W, W, 512); items.append((f'{nm}: tier 3', r)); plain = still(s, 32, W, W, denoiser=6); before = shown(s, W, W); items.append(('without upscaling', plain))
        for lab, n in kinds.items():
            # the measure is the plain picture of as many rendered pixels, enlarged: what the denoiser loses there is not the upscaler's doing
            j = np.arange(W) * n // W; q0, _, k0 = compare(still(s, 32, n, n, denoiser=6)[j][:, j], r, m); k0 = np.quantile(k0, .99); still(s, 32, n, n, **up(n)); a = shown(s, W, W); q, _, k = compare(a[..., :3], r, m); items.append((f'{lab}: {n} to {W}', a))
            g.check(f'upscaled picture plausible: {nm}, {lab}', np.isfinite(a).all() and abs(q / q0 - 1) < .03 and np.quantile(k, .99) < k0 + .25, f'brightness {q:.3f}, 8x8 blocks p99 {np.quantile(k, .99):.2f} (the plain one enlarged: {q0:.3f}, {k0:.2f})')
        s.render(W, W, tier=2, samples=32, denoiser=6, clampIndirect=0, resetHistory=1); d = float(np.abs(shown(s, W, W)[..., :3] - before[..., :3]).mean() / before[..., :3].mean()); g.check(f'nothing is left of it once it is off: {nm}', d < .03, f'{d:.4f}')
    s = cornell(e, boxes=False); k = s.add(s.mesh(*sphere(48)), s.material(base=(.8, .8, .8), roughness=1, specular=0), T(-.6, -.3, .5, .25)); P = lambda i: T(-.6 + .05 * i, -.3, .5, .25); N = 16; floor = np.s_[346:359, 50:160]
    place(s, k, P(N)); still(s, 32, 256, 256, **up(256)); f0 = shown(s, W, W); place(s, k, P(0)); still(s, 16, 256, 256, **up(256)); live(s, N, 256, 256, start=False, each=lambda j: place(s, k, P(j + 1), P(j)), **up(256)); f1 = shown(s, W, W); trail = float(np.abs(f1[floor] - f0[floor]).mean() / f0[floor].mean())
    g.check('upscaling: a moving ball leaves no shadow trail', trail < .1, f'{trail:.3f} of the floor brightness'); items.append((f'frame {N} of motion', f1))
    s = Scene(e); s.add(s.mesh(*sphere(48)), s.material(base=(.8, .3, .2), roughness=.8), T(0, 0, 1, .6)); s.light('sun', T(rx=40), power=3.); s.world((.5, .6, .8), 1.); view(s); y, x = np.mgrid[:W, :W] + .5; rad = .6 / math.sqrt(4.9 ** 2 - .36) / math.tan(math.radians(15)) * W / 2; far = np.hypot(x - W / 2, y - W / 2) - rad
    for lab, n in kinds.items():
        still(s, 24, n, n, **up(n, flags=1 | 2 | 4)); a = shown(s, W, W); al = a[..., 3]; items.append((f'transparent film, {lab}', a)); area = float(al.mean() * W * W / (math.pi * rad * rad))
        g.check(f'transparent film: {lab}', (al[far < -3] > .99).all() and (al[far > 3] < .01).all() and np.abs(a[far > 3][:, :3]).max() < .02 and abs(area - 1) < .01, f'inside {al[far < -3].min():.3f}, outside {al[far > 3].max():.3f}, covered area {area:.4f} of the disc')
    s = SCENES['cornell'](e)
    for why, kw in {'too large a step': dict(outputWidth=2000), 'smaller than rendered': dict(outputWidth=100, outputHeight=100), 'path tracing': dict(tier=3)}.items():
        try: still(s, 1, 256, 256, **up(256, **kw)); ok = False
        except Exception as x: ok = 'upscaling' in str(x)
        g.check(f'refused: {why}', ok)
    still(s, 8, 131, 77, **up(0, outputWidth=197, outputHeight=115)); a = shown(s, 197, 115); g.check('odd sizes, and fine after a refusal', np.isfinite(a).all() and a[..., :3].mean() > .01, a.shape)
    sheet(RES / 'upscale.png', items, 5, 'FSR upscaling: real-time pictures as the 3D view shows them')

@part
def glass(g, e):
    """A window: the room behind it and the lamp panel it mirrors, both in the picture after a few frames, at the right brightness and without dots.
    The same for surfaces with alpha, and what lies behind a pane in the light of the room alone, with both filters"""
    items = []; W = 256
    for nm, pane in (('clear glass', dict(transmission=1, base=(1, 1, 1), roughness=0)), ('green glass', dict(transmission=1, base=(.4, .9, .5), roughness=0)), ('alpha', dict(base=(.8, .3, .2), roughness=0, alpha=.3)), ('glass mixed with transparency', dict(transmission=1, base=(1, 1, 1), roughness=0, alpha=.4)), ('coated glass', dict(transmission=1, base=(1, 1, 1), roughness=0, coat=1, coat_roughness=0))):
        s = Scene(e); s.add(s.mesh(*quad(1)), s.material(**pane), T(0, 0, 1, rx=90)); s.add(s.mesh(*quad(3)), s.material(base=(.2, .5, .8), roughness=1, specular=0), T(0, 3, 1, rx=90)); s.add(s.mesh(*quad(.35)), s.emission((1, .8, .5), 12.), T(1.4, -4, 1.2, rx=90)); s.world((.25, .25, .25), 1.); s.camera((-.7, -3, 1), (0, 0, 1), 34, 1.)
        r, _ = truth(s, W, W, 1024); y, x = np.mgrid[:W, :W]; m = (abs(y - W / 2) < W * .3) & (abs(x - W / 2) < W * .3); lamp = m & (r[..., 0] > np.median(r[m][:, 0]) * 1.5); items.append((f'{nm}: tier 3', r))
        for t in (1, 2):
            a = still(s, 8, W, W, tier=t, denoiser=5); q = [float(a[k][:, :3].mean() / r[k][:, :3].mean()) for k in (m & ~lamp, lamp)]; d = float(np.quantile(np.abs(a - r)[lamp][:, :3].mean(-1), .5) / r[lamp][:, :3].mean()); items.append((f'tier {t}, 8 frames', a))
            g.check(f'{nm} shows the room and the mirrored lamp, tier {t}', lamp.sum() > 200 and abs(q[0] - 1) < .05 and abs(q[1] - 1) < .1 and d < .15, f'behind {q[0]:.3f}, mirrored {q[1]:.3f}, typical pixel of it off by {d:.3f} ({lamp.sum()} pixels)')
    for nm, pane in (('clear glass', dict(transmission=1, base=(1, 1, 1), roughness=0)), ('frosted glass', dict(transmission=1, base=(1, 1, 1), roughness=.3)), ('alpha .2', dict(base=(1, 1, 1), roughness=0, specular=0, alpha=.2)), ('alpha .5, glossy', dict(base=(.8, .3, .2), roughness=.1, alpha=.5)), ('alpha .8', dict(base=(.1, .4, .08), roughness=.5, alpha=.8))):
        for lamp in (0, 1):
            s = Scene(e); s.add(s.mesh(*quad(1)), s.material(**pane), T(0, 0, 1, rx=90)); s.add(s.mesh(*quad(3)), s.material(base=(.2, .5, .8), roughness=1, specular=0), T(0, 3, 1, rx=90)); s.world((1e-4 if lamp else .25,) * 3, 1.); s.camera((-.7, -3, 1), (0, 0, 1), 34, 1.)
            if lamp: s.light('point', T(0, 1.5, 2.5), power=60., radius=.1)
            r, _ = truth(s, W, W, 512); m = (abs(y - W / 2) < W * .25) & (abs(x - W / 2) < W * .25); q = [float(still(s, 24, W, W, tier=1, denoiser=d)[m].mean() / r[m].mean()) for d in (5, 6)]
            g.check(f'brightness behind {nm}, {"a lamp in the room" if lamp else "light from outside"}', all(abs(v - 1) < .05 for v in q), f'NRD {q[0]:.3f}, own filter {q[1]:.3f}')
    sheet(RES / 'glass.png', items, 3, 'Glass in real time')

@part
def coat(g, e):
    """A clear coat over a rougher gloss mirrors thin lamps as unbroken lines, neither dotted nor too bright or dark, still and in every frame; the gloss below keeps its brightness (a broad lamp).
    What does not glow is as sharp in the coat as in a mirror (bars), and a bright base below keeps its light"""
    items = []; W = 256; y, x = np.mgrid[:W, :W]; m = (abs(y - W / 2) < W * .3) & (abs(x - W / 2) < W * .3)
    def scene(width, rough, coat=0., base=(.01, .01, .012)): s = Scene(e); s.add(s.mesh(*quad(1)), s.material(base=base, roughness=rough, coat=1, coat_roughness=coat), T(0, 0, 1, rx=90)); s.world((.02, .02, .02), 1.); s.camera((-.7, -3, 1), (0, 0, 1), 34, 1.); s.add(s.mesh(*quad(1)), s.emission((1, .9, .8), 12.), T(1.4, -4, 1.2, rx=90) @ np.diag((width, 1.2, 1, 1))); return s
    for width, rough, coat_ in ((.02, .1, 0.), (.02, .1, .03), (.5, .05, 0.), (.5, .15, .03)):
        s = scene(width, rough, coat_); r, _ = truth(s, W, W, 1024); l = r[..., :3].mean(-1); on = m & (l > .5 * l[m].max()); items.append((f'lamp {width} wide, coat {coat_}: tier 3', r))
        for t in (1, 2):
            for d, nm in ((5, 'NRD'), (6, 'own filter')):
                for n in (1, 8) if width < .1 else (8,):
                    a = still(s, n, W, W, tier=t, denoiser=d, antialiasing=0); v = a[..., :3].mean(-1)[on] / l[on]; items.append((f'tier {t}, {nm}, {n} frames', a)); why = f'brightness {v.mean():.3f}, varies by {v.std():.3f} ({on.sum()} pixels)'
                    if width < .1: g.check(f'a thin lamp in a clear coat is an unbroken line: coat {coat_}, tier {t}, {nm}, {n} frames', on.sum() > 100 and abs(v.mean() - 1) < (.15 if coat_ == 0 else .2) and v.std() < .4, why)  # a coat of 0.03 counts as a mirror in real time: without its slight blur a line of one pixel is a little brighter
                    else: g.check(f'coat and gloss together have the right brightness: coat {coat_}, tier {t}, {nm}', on.sum() > 1000 and abs(v.mean() - 1) < .04, why)
    for coat_, base, nm0 in ((0., (.01, .01, .012), 'black'), (.03, (.01, .01, .012), 'black'), (.03, (.7, .3, .1), 'orange')):
        s = Scene(e); s.add(s.mesh(*quad(1)), s.material(base=base, roughness=.3, coat=1, coat_roughness=coat_), T(0, 0, 1, rx=90)); s.camera((-.7, -3, 1), (0, 0, 1), 34, 1.); s.world((.02, .02, .02), 1.); s.light('point', T(1.2, -2.6, 3.2), power=300., radius=.1)
        for k in range(7): s.add(s.mesh(*quad(1)), s.material(base=(.9, .9, .9), roughness=1, specular=0), T(.8 + .2 * k, -4, 1.2, rx=90) @ np.diag((.05, .7, 1, 1)))
        r, _ = truth(s, W, W, 2048); items.append((f'bars in a {nm0} coated surface, coat {coat_}: tier 3', r)); l = r[..., :3].mean(-1); edge = lambda a: float(np.abs(np.diff(a[m.any(1)][:, m.any(0)], axis=1)).mean())
        for t in (1, 2):
            a = still(s, 16, W, W, tier=t, denoiser=5, antialiasing=0)[..., :3].mean(-1); q, k, d = float(a[m].mean() / l[m].mean()), edge(a) / edge(l), float(np.abs(a - l)[m].mean() / np.abs(l - np.median(l[m]))[m].mean()); items.append((f'tier {t}, 16 frames', np.repeat(a[..., None], 3, -1)))
            g.check(f'bars in a {nm0} coated surface, coat {coat_}, tier {t}', abs(q - 1) < .04 and .6 < k < 1.25 and d < .35, f'brightness {q:.3f}, contrast of the edges {k:.3f}, error against the contrast of the picture {d:.3f}')
    def ball(lamp, coat=1., cr=.03, metal=0., base=(.05, .2, .8)):
        s = Scene(e); s.add(s.mesh(*sphere(96)), s.material(base=base, metallic=metal, roughness=.03 if metal else .8, specular=.5 if metal else 0, coat=coat, coat_roughness=cr), T(0, 0, 1)); s.world((.02, .02, .02), 1.); s.camera((0, -5, 1), (0, 0, 1), 30, 1.)
        s.light('sun', T(rx=50, ry=25), power=3., angle=.00918) if lamp == 'sun' else s.light('point', T(1.5, -3, 3), power=300., radius=lamp); return s
    for lamp, nm0 in ((0., 'a point lamp'), (.02, 'a lamp of 2 cm'), (.1, 'a lamp of 10 cm'), ('sun', 'the sun')): # issue 2 on GitHub: a coat of 0.03, the default, counts as a mirror, and no ray found small lamps in it
        for metal in (0., 1.):
            r, b = (truth(ball(lamp, c, metal=metal), W, W, 256)[0] for c in ((1., 0.) if not metal else (0., 0.))); l = r[..., :3].mean(-1); cy, cx = np.unravel_index(l.argmax(), l.shape); q = np.s_[max(cy - 6, 0):cy + 7, max(cx - 6, 0):cx + 7]; dark = np.median(l[q]); show = lambda a: float((np.clip(a[..., :3].mean(-1), 0, 2)[q] - dark).clip(0).sum()); items.append((f'{nm0}, metal {metal:.0f}: tier 3', r))
            for t in (1, 2):
                for d, nm in ((5, 'NRD'), (10, 'Open Image Denoise 3')): a = still(ball(lamp, 0. if metal else 1., metal=metal), 32, W, W, tier=t, denoiser=d); items.append((f'tier {t}, {nm}', a)); g.check(f'{nm0} shows in a reflection of roughness 0.03: metal {metal:.0f}, tier {t}, {nm}', .3 * show(r) < show(a) < (1.6 if d == 10 else 10) * show(r) and a[..., :3].mean() < 1.3 * max(float(np.clip(r, 0, 250).mean()), float(np.clip(b, 0, 250).mean())), f'light up to 2 around the highlight {show(a):.2f}, tier 3 {show(r):.2f}')
    def dark(c): s = Scene(e); s.add(s.mesh(*sphere(48)), s.material(base=(0, 0, 0), specular=0, roughness=1, coat=c, coat_roughness=.03), T(0, 0, 1)); s.world((1, 1, 1), 1.); s.camera((0, -5, 1), (0, 0, 1), 12, 1.); return mean(s.render(64, 64, tier=3, samples=256, denoiser=0, clampIndirect=0))
    x = [dark(c) for c in (1., 2., 50.)]; g.check('coat weights above 1 count in full, as in Cycles', abs(x[1] / x[0] - 2) < .05 and abs(x[2] / x[0] - 50) < 1, ' '.join(f'{v:.3f}' for v in x))
    sheet(RES / 'coat.png', items, 5, 'Clear coat in real time')

@part
def coat_floor(g, e):
    """A coat of weight 50 throws more light on the floor than it gets (issue 2 on GitHub); the light passed on at the second surface was cut at 1, and the floor stayed dark.
    Real time still reaches only a part of the glow of tier 3 close to the ball (docs/KNOWN_ISSUES_LOG.md, 30 Dec 2026): the lower limit guards that part, it is not the goal"""
    items = []; W = 256; q = np.s_[int(W * .54):int(W * .66), int(W * .3):int(W * .7)]
    def floor(c): s = Scene(e); s.add(s.mesh(*sphere(48)), s.material(base=(.8, .8, .8), roughness=.5, coat=c, coat_roughness=.03), T(0, 0, 1)); s.add(s.mesh(*quad(6)), s.material(base=(.8, .8, .8), roughness=1, specular=0)); s.world((.5, .5, .5), 1.); s.camera((0, -7, 3.2), (0, -1.2, .4), 40, 1.); return s
    r = [truth(floor(c), W, W, 256, clampIndirect=10)[0] for c in (0., 50.)]; up = float((r[1] - r[0])[q].mean()); items.append(('floor before a coat of weight 50: tier 3', r[1]))
    for k in (1, 2):
        v = [still(floor(c), 32, W, W, tier=k, denoiser=10, clampIndirect=10) for c in (0., 50.)]; items.append((f'tier {k}', v[1])); f = float((v[1] - v[0])[q].mean()) / up; g.check(f'a coat of weight 50 lights the floor before it, tier {k}', up > .2 and .2 < f < 1.4, f'{f:.3f} of the added light in tier 3 ({up:.3f})')
    sheet(RES / 'coat_floor.png', items, 3, 'Floor before a coat of weight 50')

@part
def blotches(g, e):
    """Light samples that live long leave noise that stands still, and a denoiser keeps it: blotches on plain walls while the camera moves. Behind a denoiser they live for one frame, without one for 20 (rtCaps).
    Compared with long life and spatial reuse (direct=2), which had the blotches: Open Image Denoise 3 now does without that reuse, and there long life alone hardly shows any more"""
    items = []; W = 256; N = 10
    for nm, make in (('mirrors and glass', glossy), ('60 lamps', lambda e: many_lights(e, n=60))):
        def run(caps, d, **kw):
            with patch.dict(os.environ, {'TAMBORA_CAPS': caps} if caps else {}): s = make(e); v = live(s, N, W, W, 2, each=lambda k: s.camera((.05 * (k - N + 1), -4.9, 1), (.03 * (k - N + 1), 0, 1), 30, 1.), denoiser=d, **kw)[-1]
            return s, v
        s, _ = run('', 0); r, m = truth(s, W, W, 512); q = np.minimum(r, 4); err = lambda v: float(np.abs(np.minimum(v, 4) - q)[m].mean() / q[m].mean()); items.append((f'{nm}: tier 3', r))
        for d, dn in ((10, 'Open Image Denoise 3'), (5, 'NRD')): v = [run('', d)[1], run('20,10', d, direct=2)[1]]; f = [err(x) for x in v]; items += [(f'{dn}: {f[0]:.3f}', v[0]), (f'{dn}, long life: {f[1]:.3f}', v[1])]; g.check(f'{nm}, camera on the move, {dn}: less error than with long-lived samples', f[0] < .98 * f[1], f'{f[0]:.4f}, long life {f[1]:.4f}')
        f = [err(run(c, 0, antialiasing=0)[1]) for c in ('', '1,1')]; g.check(f'{nm}: without a denoiser they live long, for less noise', f[0] < .97 * f[1], f'error {f[0]:.4f}, with a short life {f[1]:.4f}')
    sheet(RES / 'blotches.png', items, 5, 'Camera on the move in real time, tier 2')

@part
def bend(g, e):
    """A mesh that takes a new pose in every frame (a character, cloth) keeps its history: a patterned board whose points move looks as good as the same board moved as an object"""
    items = []; W = 256; N = 10; n = 24; u = np.linspace(-1, 1, n + 1); X, Y = np.meshgrid(u, u); v = np.stack([X, Y, 0 * X], -1).reshape(-1, 3); a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).reshape(-1)
    f = np.stack([np.stack([a, a + 1, a + n + 2], 1), np.stack([a, a + n + 2, a + n + 1], 1)], 1).reshape(-1, 3); odd = np.repeat((np.arange(n)[:, None] // 2 + np.arange(n) // 2) % 2, 2, 1).reshape(-1); at = lambda k: .043 * k - .2
    for t in (1, 2):
        for d, nm in ((5, 'NRD'), (6, 'own filter')):
            err = {}
            for how in ('as an object', 'by its points'):
                s = Scene(e); m = s.mesh(v, f, tri_mat=odd); s.add(m, [s.material(base=(.8, .2, .1), roughness=.6), s.material(base=(.8, .8, .75), roughness=.6)], T(0, 0, 1, rx=80)); s.add(s.mesh(*quad(9)), s.material(**(WHITE | dict(base=(.5, .5, .5)))), T(0, 2, 0))
                s.light('rect', T(-2, -3, 4, rx=40, ry=-25), power=400., size=(1.5, 1.5)); s.world((.3, .35, .4), .5); s.camera((0, -4.2, 1.1), (0, 0, 1), 40, 1.)
                def step(k):
                    if how == 'as an object': place(s, 0, T(at(k), 0, 1, rx=80), T(at(k - 1), 0, 1, rx=80))
                    elif k: s.mesh(v + np.array([at(k), 0, 0]), f, tri_mat=odd, id=m, flags=1)
                    else: s.mesh(v + np.array([at(k), 0, 0]), f, tri_mat=odd, id=m)
                b = live(s, N, W, W, t, each=step, denoiser=d)[-1]; r, _ = truth(s, W, W, 512); on = np.s_[60:196, 70:190]; err[how] = float(np.abs(b - r)[on].mean() / r[on].mean()); items.append((f'tier {t}, {nm}, moved {how}: {err[how]:.3f}', b))
            o, p = err.values(); g.check(f'a mesh in a new pose keeps its history: tier {t}, {nm}', p < 1.15 * o, f'error {p:.4f}, moved as an object {o:.4f}')
    # hair: the strands of a tuft lean over more and more, so they are cut into more pieces from frame to frame. Moved as an object it leans as it does at the end
    rng = np.random.default_rng(3); H, K = 1500, 6; root = np.stack([rng.uniform(-.8, .8, H), rng.uniform(-.25, .25, H), np.zeros(H)], 1); h = np.linspace(0, 1, K); off = np.arange(H + 1) * K; long = rng.uniform(.9, 1.3, H)
    def tuft(x, lean): return np.stack([root[:, None, 0] + x + lean * h ** 2 * long[:, None], np.repeat(root[:, 1:2], K, 1), h * long[:, None]], -1).reshape(-1, 3).astype(np.float32)
    for t in (1, 2):
        err = {}
        for how in ('as an object', 'by its points', 'by its points, leaning'):
            s = Scene(e); lean = lambda k: .5 - (.02 * (N - 1 - k) if 'leaning' in how else 0); p0 = tuft(at(0), lean(0)) if 'points' in how else tuft(0, .5); m = s.curves(p0, off, .012); s.add(m, s.material(base=(.55, .25, .08), roughness=.5), T(at(0) if how == 'as an object' else 0, 0, .3)); s.add(s.mesh(*quad(9)), s.material(**(WHITE | dict(base=(.5, .5, .5)))), T(0, 2, 0))
            s.light('rect', T(-2, -3, 4, rx=40, ry=-25), power=400., size=(1.5, 1.5)); s.world((.3, .35, .4), .5); s.camera((0, -4.2, 1.1), (0, 0, 1), 40, 1.)
            def step(k):
                if how == 'as an object': place(s, 0, T(at(k), 0, .3), T(at(k - 1), 0, .3))
                elif k: s.curves(tuft(at(k), lean(k)), off, .012, id=m)
            b = live(s, N, W, W, t, each=step, denoiser=5)[-1]; r, _ = truth(s, W, W, 512); on = np.s_[70:200, 70:200]; err[how] = float(np.abs(b - r)[on].mean() / r[on].mean()); items.append((f'tier {t}, hair moved {how}: {err[how]:.3f}', b))
        o, *q = err.values(); g.check(f'hair in a new pose keeps its history: tier {t}', max(q) < 1.15 * o, f'error {q[0]:.4f}, leaning {q[1]:.4f}, moved as an object {o:.4f}')
    sheet(RES / 'bend.png', items, 4, 'A board moved as an object and by its points')

@part
def lens(g, e):
    """Depth of field: what is out of focus, in front and behind, is as wide and as bright as with rays through the whole lens, and its edges are smooth after two frames"""
    items = []; W = 256
    s = Scene(e); s.add(s.mesh(*quad(20)), s.material(**(WHITE | dict(base=(.4, .4, .4)))), T(0, 0, 0)); s.world((.3, .32, .4), 1.)
    for x, y, z, r, c in ((-.45, -2.2, .75, .28, (.8, .1, .1)), (.15, 0, .8, .3, (.1, .6, .2)), (.9, 0, .8, .3, (.9, .9, .9))): s.add(s.mesh(*sphere(48)), s.material(base=c, roughness=1, specular=0), T(x, y, z, r))
    for x in (-1.6, -.4, .8, 2.): s.add(s.mesh(*quad(.35)), s.emission((1, .8, .5), 4.), T(x, 5, 1.6, rx=90))
    for nm, cam in (('perspective', dict(fov=34, lens_radius=.12)), ('orthographic', dict(ortho=5.2, lens_radius=.12)), ('twice as wide', dict(fov=34, lens_radius=.06, ratio=.5)), ('half as wide', dict(fov=34, lens_radius=.12, ratio=2.)), ('three blades', dict(fov=34, lens_radius=.12, blades=3))):
        s.camera((0, -4.5, 1.1), (0, 0, .9), aspect=1., focus=4.5, **cam); r = s.render(W, W, tier=3, samples=2048, seed=11, denoiser=0, clampIndirect=0, hasDof=1, **BOX)[..., :3].copy(); items.append((f'{nm}: tier 3', r)); rough = lambda a: float(np.abs(a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]).mean() / r.mean())
        for t in (1, 2):
            a = still(s, 2, W, W, tier=t, denoiser=5, hasDof=1); b = still(s, 16, W, W, tier=t, denoiser=5, hasDof=1); k = block_error(b, r); items += [(f'tier {t}, 2 frames', a), ('16 frames', b)]
            g.check(f'depth of field, {nm}, tier {t}', abs(mean(b) / mean(r) - 1) < .05 and np.quantile(k, .95) < .15 and rough(a) < 2.5 * rough(r), f'brightness {mean(b) / mean(r):.3f}, 8x8 blocks p95 {np.quantile(k, .95):.3f} p99 {np.quantile(k, .99):.3f}, roughness of the picture after 2 frames {rough(a):.3f} (tier 3: {rough(r):.3f})')
    sheet(RES / 'lens.png', items, 5, 'Depth of field in real time')

@part
def oidn3(g, e):
    """Open Image Denoise 3 (denoiser 10): right brightness and place at every size, no trails, coverage, depth of field, windows; it comes and goes, and without its library ReBLUR takes over"""
    items = []; W = 384; g.check('the library is there, and fast on this card', e.info().oidn3 == 2, e.info().oidn3); up = lambda k, W=W, H=0, **kw: dict(antialiasing=2, outputWidth=W, outputHeight=H or W, upscaleSharpness=.2, denoiser=10) | kw; kinds = dict(native=W, quality=256, performance=192)
    for nm in ('cornell', 'glossy'):
        s = SCENES[nm](e); r, m = truth(s, W, W, 512); items.append((f'{nm}: tier 3', r))
        for t in (1, 2):
            # brightness: the light cache still fills in these frames, so even the noisy pictures are a few percent dark (their mean over 300 later ones: 0.97 to 1.01). No further off than ReBLUR
            q0, _, k0 = compare(still(s, 32, W, W, tier=t, denoiser=5), r, m); a = still(s, 32, W, W, tier=t, denoiser=10); q, _, k = compare(a, r, m); b, b0 = np.quantile(k, .99), np.quantile(k0, .99); items.append((f'tier {t}, its own size', a)); g.check(f'{nm}, tier {t}', np.isfinite(a).all() and abs(q - 1) < max(.03, abs(q0 - 1) + .01) and b < b0 + .05, f'brightness {q:.3f}, 8x8 blocks p99 {b:.2f} (ReBLUR: {q0:.3f}, {b0:.2f})')
        for lab, n in kinds.items():
            j = np.arange(W) * n // W; q0, _, k0 = compare(still(s, 32, n, n, tier=1, denoiser=5)[j][:, j], r, m); k0 = np.quantile(k0, .99); still(s, 32, n, n, tier=1, **up(n)); a = shown(s, W, W); q, _, k = compare(a[..., :3], r, m); items.append((f'{lab}: {n} to {W}', a))
            g.check(f'{nm}, {lab}', np.isfinite(a).all() and abs(q - 1) < max(.03, abs(q0 - 1) + .01) and np.quantile(k, .99) < k0 + .05, f'brightness {q:.3f}, 8x8 blocks p99 {np.quantile(k, .99):.2f} (ReBLUR enlarged: {q0:.3f}, {k0:.2f})')
    s = cornell(e, boxes=False); k = s.add(s.mesh(*sphere(48)), s.material(base=(.8, .8, .8), roughness=1, specular=0), T(-.6, -.3, .5, .25)); P = lambda i: T(-.6 + .05 * i, -.3, .5, .25); N = 16; floor = np.s_[346:359, 50:160]
    place(s, k, P(N)); still(s, 32, 192, 192, tier=1, **up(192)); f0 = shown(s, W, W); place(s, k, P(0)); still(s, 16, 192, 192, tier=1, **up(192)); live(s, N, 192, 192, 1, start=False, each=lambda j: place(s, k, P(j + 1), P(j)), **up(192)); f1 = shown(s, W, W); trail = float(np.abs(f1[floor] - f0[floor]).mean() / f0[floor].mean())
    g.check('a moving ball leaves no shadow trail', trail < .1, f'{trail:.3f} of the floor brightness'); items.append((f'frame {N} of motion', f1))
    s = Scene(e); s.add(s.mesh(*sphere(48)), s.material(base=(.8, .3, .2), roughness=.8), T(0, 0, 1, .6)); s.light('sun', T(rx=40), power=3.); s.world((.5, .6, .8), 1.); view(s); y, x = np.mgrid[:W, :W] + .5; rad = .6 / math.sqrt(4.9 ** 2 - .36) / math.tan(math.radians(15)) * W / 2; far = np.hypot(x - W / 2, y - W / 2) - rad
    for lab, n in kinds.items():
        still(s, 24, n, n, tier=1, **up(n, flags=1 | 2 | 4)); a = shown(s, W, W); al = a[..., 3]; items.append((f'transparent film, {lab}', a)); area = float(al.mean() * W * W / (math.pi * rad * rad))
        g.check(f'transparent film: {lab}', (al[far < -4] > .99).all() and (al[far > 4] < .01).all() and abs(area - 1) < .02, f'inside {al[far < -4].min():.3f}, outside {al[far > 4].max():.3f}, covered area {area:.4f} of the disc')
    s = Scene(e); s.add(s.mesh(*quad(20)), s.material(**(WHITE | dict(base=(.4, .4, .4))))); s.world((.3, .32, .4), 1.)
    for x, y, c in ((-.45, -2.2, (.8, .1, .1)), (.15, 0, (.1, .6, .2)), (.9, 3, (.9, .9, .9))): s.add(s.mesh(*sphere(48)), s.material(base=c, roughness=1, specular=0), T(x, y, .75, .28))
    s.camera((0, -4.5, 1.1), (0, 0, .9), aspect=1., focus=4.5, fov=34, lens_radius=.12); r = s.render(W, W, tier=3, samples=1024, seed=11, denoiser=0, clampIndirect=0, hasDof=1, **BOX)[..., :3].copy(); items.append(('depth of field: tier 3', r))
    sharp = still(s, 16, 192, 192, tier=1, **up(192, hasDof=0)) is not None and shown(s, W, W); kx = np.quantile(block_error(sharp[..., :3], r), .95)
    for lab, n in kinds.items(): still(s, 16, n, n, tier=1, **up(n, hasDof=1)); a = shown(s, W, W)[..., :3]; k = np.quantile(block_error(a, r), .95); items.append((lab, a)); g.check(f'depth of field: {lab}', abs(mean(a) / mean(r) - 1) < .05 and k < .15 and k < .6 * kx, f'brightness {mean(a) / mean(r):.3f}, 8x8 blocks p95 {k:.3f} (without it {kx:.3f})')
    # Here the network itself comes out 5 % too bright: the noisy pictures it gets have the right mean (0.999 over 240 frames)
    s = Scene(e); s.add(s.mesh(*quad(1)), s.material(transmission=1, base=(1, 1, 1), roughness=0), T(0, 0, 1, rx=90)); s.add(s.mesh(*quad(3)), s.material(base=(.2, .5, .8), roughness=1, specular=0), T(0, 3, 1, rx=90)); s.add(s.mesh(*quad(.35)), s.emission((1, .8, .5), 12.), T(1.4, -4, 1.2, rx=90)); s.world((.25, .25, .25), 1.); s.camera((-.7, -3, 1), (0, 0, 1), 34, 1.)
    r, _ = truth(s, W, W, 1024); still(s, 32, 192, 192, tier=1, **up(192, denoiser=5)); b = shown(s, W, W)[..., :3]; still(s, 32, 192, 192, tier=1, **up(192)); a = shown(s, W, W)[..., :3]; items += [('window: tier 3', r), ('ReBLUR', b), ('window', a)]; y, x = np.mgrid[:W, :W]; m = (abs(y - W / 2) < W * .3) & (abs(x - W / 2) < W * .3); q = mean(a[m][None]) / mean(r[m][None]); q0 = mean(b[m][None]) / mean(r[m][None]); k, k0 = (np.quantile(block_error(z, r), .95) for z in (a, b)); g.check('a window: the room behind it and the lamp it mirrors', abs(q - 1) < .08 and k < .2, f'brightness {q:.3f}, 8x8 blocks p95 {k:.3f} (ReBLUR: {q0:.3f}, {k0:.3f})')
    # Ribbed glass (a row of thin clear rods) in motion: what is seen through it is another thing in every pixel, and the picture moves with the rods. The whole scene slides past the camera. Speed loses a third of the light in it, with every filter
    s = Scene(e); k = np.arange(8) * math.pi / 4; v = np.concatenate([np.stack([.02 * np.cos(k) + .04 * i, .02 * np.sin(k), np.full(8, z)], 1) for i in range(-40, 40) for z in (-1., 1.)]); f = np.concatenate([[(16 * i + a, 16 * i + (a + 1) % 8, 16 * i + 8 + (a + 1) % 8), (16 * i + a, 16 * i + 8 + (a + 1) % 8, 16 * i + 8 + a)] for i in range(80) for a in range(8)]); at = [T(0, 0, 1), T(0, 1.5, 1, rx=90), T(.6, 1.4, 1.4, rx=90), T(-.8, -4, 1.3, rx=90)]
    ks = [s.add(s.mesh(v, f), s.material(transmission=1, base=(1, 1, 1), roughness=0, ior=1.33), at[0]), s.add(s.mesh(*quad(3)), s.material(base=(.2, .5, .8), roughness=1, specular=0), at[1]), s.add(s.mesh(*quad(.12)), s.emission((1, .8, .5), 12.), at[2]), s.add(s.mesh(*quad(.35)), s.emission((1, .8, .5), 12.), at[3])]; s.world((.25, .25, .25), 1.); s.camera((0, -3, 1), (0, 0, 1), 30, 1.); N = 20
    for i in range(16): at.append(T(-1.5 + .2 * i, (.3, .9, 1.3)[i % 3], .4, rx=90)); ks.append(s.add(s.mesh(*quad(.1)), s.material(base=((.9, .9, .9), (.8, .1, .05), (.03, .03, .03), (.1, .5, .1))[i % 4], roughness=1, specular=0), at[-1]))
    got = []
    def slide(j, was=None):
        for k, M in zip(ks, at): place(s, k, T(.011 * j) @ M, None if was is None else T(.011 * was) @ M)
    slide(0); still(s, 8, 192, 192, tier=1, **up(192))
    for j in range(1, N + 1): slide(j, j - 1); live(s, 1, 192, 192, 1, start=False, **up(192)); got.append(shown(s, W, W)[..., :3].copy()) if j > N - 4 else None
    slide(N); want = [truth(s, W, W, 512)[0]]
    x, y = (np.stack(q)[:, 235:275, 20:-20].mean(-1) for q in (got, want)); along, q = float(np.abs(np.diff(x, axis=1)).mean() / x.mean()), float(x.mean() / y.mean()); items += [('ribbed glass: tier 3', want[-1]), ('ribbed glass in motion', got[-1])]
    g.check('ribbed glass in motion: every rod is a clean line', along < .045 and q > .6, f'the picture changes by {along:.4f} from pixel to pixel along the rods, brightness {q:.3f}')
    s = SCENES['cornell'](e); a = still(s, 16, 256, 256, tier=1, denoiser=10); still(s, 8, 131, 77, tier=1, **up(0, 197, 115)); b = shown(s, 197, 115); g.check('odd sizes', np.isfinite(b).all() and abs(mean(b) / mean(shown(s, 197, 115)) - 1) < 1e-6 and mean(b) > .01, b.shape)
    still(s, 32, 100, 100, tier=1, **up(0, 300)); b = shown(s, 300, 300); g.check('three times as wide', np.isfinite(b).all() and abs(mean(b) / mean(a) - 1) < .03, f'{mean(b) / mean(a):.3f}')
    still(s, 16, 256, 256, tier=1, denoiser=5); n0 = still(s, 16, 256, 256, tier=1, denoiser=5); own = float(np.abs(still(s, 16, 256, 256, tier=1, denoiser=5) - n0).mean() / n0.mean()); still(s, 16, 256, 256, tier=1, denoiser=10); n1 = still(s, 16, 256, 256, tier=1, denoiser=5); d = float(np.abs(n1 - n0).mean() / n0.mean()); b = still(s, 16, 256, 256, tier=1, denoiser=10); d2 = float(np.abs(b - a).mean() / a.mean()); g.check('ReBLUR before and after is the same, and so is this one', d < 1.5 * own + .005 and d2 < .02, f'{d:.4f}, {d2:.4f} (ReBLUR twice in a row {own:.4f})')
    # A screen behind a thin mirror that covers 20 %, and a bright, busy room behind the camera: one ray per pixel goes by lot to either. The picture that guides the filter must show the screen in all of them, else it crumbles and flickers (a television in the flat, change 88; before it 0.009 and 0.082 here)
    s = Scene(e); rng = np.random.default_rng(3); q = s.mesh(*quad(.1)); s.world((.3, .3, .3), 1.)
    for i in range(12):
        for j in range(12): s.add(q, s.emission(tuple(rng.uniform(.1, 1, 3)), .6), T(-1.1 + .2 * i, 1, -.1 + .2 * j, rx=90)); s.add(q, s.emission(tuple(rng.uniform(0, 1, 3)), 1.5), T(-2.2 + .4 * i, -6, -1.2 + .4 * j, 2., rx=90)) if (i + j) % 2 else None
    s.add(s.mesh(*quad(3)), s.material(base=(.45, .45, .45), metallic=1, roughness=0, alpha=.2), T(0, .999, 1, rx=90)); s.camera((0, -3, 1), (0, 1, 1), 30, 1.); r, _ = truth(s, W, W, 512); items.append(('screen behind a pane: tier 3', r))
    for dn in (10, 11):
        still(s, 32, 192, 192, tier=1, **up(192, denoiser=dn)); f = []
        for _ in range(6): live(s, 1, 192, 192, 1, start=False, **up(192, denoiser=dn)); f.append(shown(s, W, W)[..., :3].copy())
        f = np.stack(f); wob, off = float(np.abs(np.diff(f, axis=0)).mean() / r.mean()), float(np.abs(f.mean(0) - r).mean() / r.mean()); items.append((f'the same, denoiser {dn}', f[-1])); g.check(f'a screen behind a half clear pane keeps still, denoiser {dn}', wob < .0075 and off < .05, f'changes by {wob:.4f} from frame to frame, {off:.3f} off the reference')
    code = "import sys; sys.path.insert(0, 'lib')\nfrom rt_scenes import *\nwith Engine() as e: s = cornell(e); [(print('WITH', d, flush=True), s.render(96, 96, tier=1, samples=2, denoiser=d, resetHistory=1)) for d in (10, 11)]"
    for own, want in (('', [0, 1]), ('full', [0, 0])): # only the 3D view (11) takes the pruned network
        p = subprocess.run([sys.executable, '-u', '-c', code], cwd=pathlib.Path(__file__).parent, env=os.environ | {'TAMBORA_OIDN3_WEIGHTS': own}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout; got = [x.count('oidn3_game_c5d.tza') for x in p.split('WITH ')[1:]]; g.check(f'the pruned network is for the 3D view only{", and can be switched off" if own else ""}', got == want, f'{got} {p[-300:] if got != want else ""}')
    code = "import sys; sys.path.insert(0, 'lib')\nfrom rt_scenes import *\nwith Engine() as e: s = cornell(e); a = s.render(96, 96, tier=1, samples=8, denoiser=10, resetHistory=1); print('INFO', e.info().oidn3, float(a[..., :3].mean()))"
    p = subprocess.run([sys.executable, '-c', code], cwd=pathlib.Path(__file__).parent, env=os.environ | {'TAMBORA_OIDN3': '/nowhere/lib.so'}, capture_output=True, text=True); w = p.stdout.split('INFO')[-1].split(); g.check('without its library: ReBLUR, said once', len(w) == 2 and w[0] == '0' and float(w[1]) > .01 and (p.stdout + p.stderr).count('using REBLUR') == 1, (p.stdout + p.stderr)[-500:])
    with Engine() as o: # as the 3D view asks for it: loads in the background, with ReBLUR until then ; a device of its own, where nothing is loaded yet
        s = SCENES['cornell'](o); later = dict(tier=1, denoiser=10, flags=2 | 4 | 1 << 30, clampIndirect=0); s.render(256, 256, samples=1, tier=1, denoiser=5, resetHistory=1); t0 = time.time(); s.render(256, 256, samples=1, resetHistory=1, **later); first = time.time() - t0; seen = [o.info().starting]; n = 0; slowest = 0.
        while seen[-1] == 1 and time.time() - t0 < 100: t1 = time.time(); s.render(256, 256, samples=1, **later); slowest = max(slowest, time.time() - t1); n += 1; seen.append(o.info().starting)
        ready = time.time() - t0; c = still(s, 16, 256, 256, tier=1, denoiser=10, flags=2 | 4 | 1 << 30); d = float(np.abs(c - a).mean() / a.mean()); g.check('loading in the background: frames go on, then the same picture', seen[-1] in (0, 2) and (seen[0] == 0 or n > 0) and o.info().starting == 0 and d < .02, f'first frame {first:.2f} s, slowest while loading {slowest:.2f} s, loaded after {ready:.2f} s and {n} frames, differs by {d:.4f}')
        still(s, 2, 256, 256, tier=1, denoiser=5); s.render(256, 256, samples=1, **later); s.render(200, 120, samples=1, **later); c = still(s, 16, 200, 120, tier=1, denoiser=10); g.check('another size while it loads', np.isfinite(c).all() and mean(c) > .01, c.shape)
        still(s, 2, 256, 256, tier=1, denoiser=5); s.render(256, 256, samples=1, **later); w = o.info().starting; bad = o.info().validationErrors; g.check('loading in the background: validation clean', bad == 0, bad)
    b = still(SCENES['cornell'](e), 16, 256, 256, tier=1, denoiser=10); d = float(np.abs(b - a).mean() / a.mean()); g.check('closing while it loads leaves others alone', d < .02, f'{d:.4f} (it was loading: {w == 1})')
    sheet(RES / 'oidn3.png', items, 5, 'Open Image Denoise 3 in real time')

@part
def two_devices(g, e):
    """A device without validation (the background shader compiler's) comes and goes next to a validated one, which must go on working: both use the same function pointers"""
    s = SCENES['cornell'](e); a = still(s, 16, 64, 64, denoiser=6)
    with Engine(validation=0) as other: b = still(s, 16, 80, 80, denoiser=6); c = still(SCENES['cornell'](other), 16, 64, 64, denoiser=6)
    d = still(s, 16, 64, 64, denoiser=6); q = [mean(x) / mean(a) for x in (c, d)]; g.check('a second device without validation leaves the first one working', all(abs(x - 1) < .05 for x in q) and np.isfinite(b).all() and mean(b) > 0, ' '.join(f'{x:.3f}' for x in q))

if __name__ == '__main__':
    todo = sys.argv[1:] or list(parts); g = Gate(92, 1)
    for n in todo: # the lock is taken per part, so other worktrees get their turn
        with gpu_lock(), Engine() as e: g.run(n, lambda: parts[n](g, e)); g.check(f'{n}: validation clean', e.info().validationErrors == 0, e.info().validationErrors)
    sys.exit(0 if g.finish() else 1)
