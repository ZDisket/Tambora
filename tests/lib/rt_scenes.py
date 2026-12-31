"""Scenes of the real-time tiers (tests/test_realtime.py). Each returns a Scene; the camera is set, nothing is rendered."""
from scenes import *
os.environ.setdefault('TAMBORA_NRD', str(ROOT.parent / 'tools/nrd' / ('mac/libNRD.dylib' if sys.platform == 'darwin' else 'linux/libNRD.so'))); os.environ.setdefault('TAMBORA_OIDN3', str(ROOT.parent / 'tools/oidn3' / ('mac/libOpenImageDenoise3.dylib' if sys.platform == 'darwin' else 'linux/libOpenImageDenoise3.so')))
GREY, RED, GREEN = dict(base=(.73, .73, .73), roughness=1, specular=0), dict(base=(.65, .05, .05), roughness=1, specular=0), dict(base=(.12, .45, .15), roughness=1, specular=0)

def textured_emission(s, strength):
    """Emission colour = generated coordinates: varies over the surface, so light samples need the exact program."""
    code = np.concatenate([np.array([OPS['OP_TEXCOORD'] | 0 << 8 | 0 << 16 | 3 << 24, NONE], np.uint32), f2u([0.]), np.array([word0(OPS['OP_CL_EMISSION']), 0, 0 | 255 << 8 | 255 << 16 | 255 << 24], np.uint32), f2u([0, 0, 0, strength]), np.array([OPS['OP_END']], np.uint32)])
    return s._mat(code, 0, NONE, F_EMISSIVE | 256, 1.5)

def room(s, mats=None, front=False):
    """2 x 2 x 2 box around (0, 0, 1), open towards -y unless `front`."""
    q = s.mesh(*quad(1)); g, r, n = mats or (s.material(**GREY), s.material(**RED), s.material(**GREEN))
    s.add(q, g); s.add(q, g, T(0, 0, 2, rx=180)); s.add(q, g, T(0, 1, 1, rx=90)); s.add(q, r, T(-1, 0, 1, ry=90)); s.add(q, n, T(1, 0, 1, ry=-90))
    if front: s.add(q, g, T(0, -1, 1, rx=-90))
    return q, g

def view(s, aspect=1.): s.camera((0, -4.9, 1), (0, 0, 1), 30, aspect)

def cornell(e, aspect=1., boxes=True, emitter=True):
    s = Scene(e); q, g = room(s)
    if boxes: b = s.mesh(*box()); s.add(b, g, T(-.35, .3, .6, (.3, .3, .6), rz=18)); s.add(b, g, T(.35, -.3, .3, .3, rz=-17))
    if emitter: s.add(q, s.emission((1, .85, .6), 15.), T(0, 0, 1.995, (.25, .25, 1), rx=180))
    s.world((0, 0, 0), 0.); view(s, aspect); return s

def many_lights(e, aspect=1., n=300):
    s = Scene(e); room(s); rng = np.random.default_rng(3); ball = s.mesh(*sphere(32)); s.add(ball, s.material(base=(.8, .8, .8), roughness=.35), T(-.4, .2, .4, .4)); s.add(ball, s.material(base=(.9, .7, .3), metallic=1, roughness=.6), T(.45, -.2, .3, .3))
    for k in range(n):
        p = rng.uniform((-.95, -.95, .05), (.95, .95, 1.95)); c = np.clip(np.abs(np.sin(rng.uniform(0, 6, 3))) + .1, 0, 1)
        if k % 3 == 0: s.light('rect', T(*p, rx=rng.uniform(0, 360), ry=rng.uniform(0, 360)), color=c, power=.35, size=(.04, .04))
        else: s.light('point', T(*p), color=c, power=.25, radius=.015)
    s.world((0, 0, 0), 0.); view(s, aspect); return s

def textured(e, aspect=1.):
    s = Scene(e); q, g = room(s); s.add(q, textured_emission(s, 4.), T(0, .99, 1, (.7, .7, 1), rx=90)); s.add(s.mesh(*sphere(32)), g, T(0, 0, .4, .4)); s.world((0, 0, 0), 0.); view(s, aspect); return s

def glossy(e, aspect=1.):
    s = Scene(e); q, g = room(s); ball = s.mesh(*sphere(48)); s.add(q, s.emission((1, .9, .8), 12.), T(0, 0, 1.995, (.3, .3, 1), rx=180)); s.add(q, s.material(base=(.6, .6, .6), roughness=.3), T(0, 0, .002))
    for x, y, m in ((-.6, .3, dict(metallic=1, roughness=.0)), (0, .5, dict(metallic=1, roughness=.25)), (.6, .3, dict(metallic=1, roughness=.6)), (-.45, -.4, dict(transmission=1, roughness=0)), (.45, -.4, dict(coat=1, base=(.1, .2, .8), roughness=.5))): s.add(ball, s.material(**(dict(base=(.9, .85, .8)) | m)), T(x, y, .3, .28))
    s.world((.1, .12, .15), 1.); view(s, aspect); return s

SCENES = dict(cornell=cornell, many_lights=many_lights, textured=textured, glossy=glossy)
def block_error(a, b, n=8):
    """Largest difference of n x n block means, relative to the mean of the reference."""
    h, w = a.shape[0] // n * n, a.shape[1] // n * n; f = lambda x: x[:h, :w, :3].reshape(h // n, n, w // n, n, 3).mean((1, 3)); return np.abs(f(a) - f(b)) / b[..., :3].mean()
EMIT, ENV = 20, 21
def lit(s, w=256, h=256, **kw):
    """Picture without what the camera sees glowing: visible emitters are noise-free and would hide an error in the mean."""
    a, p = s.render(w, h, passes=(EMIT, ENV), passMask=1 | 1 << EMIT | 1 << ENV, **(dict(denoiser=0) | kw)); a[..., :3] -= p[EMIT][..., :3] + p[ENV][..., :3]; return a

BOX = dict(filterType=0, filterWidth=1) # a jittered real-time pixel gathers exactly its own square
def live(s, n, w=256, h=256, tier=2, start=True, each=None, **kw):
    """n real-time frames, one render call each; `each(k)` moves things before frame k. Returns all frames."""
    out = []
    for k in range(n):
        if each: each(k)
        out.append(s.render(w, h, **(dict(tier=tier, samples=1, resetHistory=int(start and k == 0), clampIndirect=0) | kw))[..., :3].copy())
    return out
def still(s, n, w=256, h=256, tier=2, denoiser=1, start=True, **kw):
    """Picture after n real-time frames where nothing moves, in one call"""
    return s.render(w, h, **(dict(tier=tier, samples=n, denoiser=denoiser, resetHistory=int(start), clampIndirect=0) | kw))[..., :3].copy()
def grow(m, n=2):
    for _ in range(n): q = np.pad(m, 1); m = np.any([q[1 + a:q.shape[0] - 1 + a, 1 + b:q.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    return m
def truth(s, w=256, h=256, samples=1024, **kw):
    """Tier 3 and the mask of pixels that are not next to something the camera sees glowing: those edges belong to antialiasing, not to lighting"""
    a, p = s.render(w, h, **(dict(tier=3, samples=samples, seed=11, denoiser=0, clampIndirect=0, passes=(EMIT,), passMask=1 | 1 << EMIT) | BOX | kw)); return a[..., :3].copy(), ~grow(p[EMIT][..., :3].max(2) > 0)
def compare(a, r, m):
    """(mean ratio, rms, 8x8 block errors), relative to the mean of the reference, inside the mask"""
    x, y = np.where(m[..., None], a, 0.), np.where(m[..., None], r, 0.); ref = y.sum() / m.sum() / 3; return float(x.sum() / y.sum()), float(np.sqrt(((x - y) ** 2).sum() / m.sum() / 3) / ref), block_error(x, y) * y.mean() / ref
def place(s, k, M, prev=None): s.inst[k].matrix[:] = s.inst[k].matrixNext[:] = np.asarray(M)[:3].ravel().tolist(); s.inst[k].matrixPrev[:] = np.asarray(M if prev is None else prev)[:3].ravel().tolist()
