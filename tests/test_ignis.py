"""Ignis, the detailer of saved animations (src/render/ignis.cpp) against the numbers of its author: a short recording with movement and a cut, with and without the state of Open Image Denoise 3. And: odd sizes, a lamp in a dark room, and places where it must keep out (hair: film_oidn3.comp says so in the fourth channel of the picture).
The model lies beside the repository (tools/ignis: weights of tools/denoiser/ignis.py and the author's example)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).parent / 'lib'))
from harness import *
D = pathlib.Path(os.environ.get('TAMBORA_IGNIS_DIR', ROOT.parent / 'tools' / 'ignis')); WEIGHTS = str(next(D.glob('*.bin')) if D.exists() else sys.exit(f'FAIL no model in {D}: weights from tools/denoiser/ignis.py and the folder example of its author, or TAMBORA_IGNIS_DIR')).encode()
half = lambda *a: np.stack(a, -1).astype(np.float16)
def pack(x, z, spp): # shaders/passes/film_oidn3.comp
    c = lambda i: x[..., i]; extra = np.where(spp == 32, .5, np.where(spp == 16, .25, 0)).astype(np.float32); return b''.join(p.tobytes() for p in (half(c(0), c(1), c(2), np.ones_like(c(0))), half(c(3), c(4), c(5), c(16)), half(c(6), c(7), c(6).astype(np.float32) + extra, c(17)), half(c(9), c(10), c(11), c(12)), half(c(13), c(14), c(15), c(18)), z.astype(np.float32)))
def detail(e, w, h, restart, data, base=None, kept=None, exposure=0., detailer=WEIGHTS):
    out = np.empty((h, w, 4), np.float16); ms = C.c_double(); ptr = lambda a: None if a is None else a.ctypes.data_as(C.c_void_p)
    B.call('tbTestFilmDenoiser', e.h, detailer, w, h, int(restart), data, ptr(base), ptr(kept), C.c_float(exposure), ptr(out), C.byref(ms)); return out[..., :3].astype(np.float32)
shown = lambda v: (lambda q: (q / (1 + q)) ** (1 / 2.2) * 255)(np.clip(v, 0, None))
def main():
    g = Gate('ignis', 6)
    def same():
        I, R = (dict(np.load(D / 'example' / f'{n}.npz')) for n in ('example', 'expected'))
        with gpu_lock(), Engine() as e:
            for lane in ('public', 'with_hidden'):
                most = mean = 0
                for i in range(len(I['x'])):
                    x, z, s = I['x'][i], I['z'][i].reshape(I['x'].shape[1:3]), I['spp'][i]; h, w = z.shape; base = np.concatenate([I['base'][i].astype(np.float16), np.ones((h, w, 1), np.float16)], -1); k = float(np.ravel(I['e'][i])[0])
                    o = detail(e, w, h, np.ravel(I['reset'][i])[0], pack(x, z, s), base, I['mesa_hidden'][i].astype(np.float16) if lane == 'with_hidden' else None, k) * x[..., 16:19]
                    d = np.abs(shown(o * k) - shown(R[lane + '_rgb'][i] * k)); most, mean = max(most, d.max()), max(mean, d.mean())
                g.check(f'the pictures are those of the original ({lane})', mean < .1 and most < 2, f'mean {mean:.3f}, most {most:.2f} of 255')
    def sizes(): # Open Image Denoise 3 in front, sizes that the levels do not divide, a restart
        with gpu_lock(), Engine() as e:
            rng = np.random.default_rng(3); worst = []
            for w, h in ((320, 180), (333, 97), (64, 48), (129, 255)):
                x = np.zeros((h, w, 19), np.float32); x[..., 3:6] = .5; x[..., 6:9] = .04; x[..., 11] = 1; x[..., 12] = .5; x[..., 16:19] = 1; ramp = np.linspace(.05, .6, w)[None, :, None]
                for i in range(4): x[..., :3] = ramp * rng.gamma(8, 1 / 8, (h, w, 1)); o = detail(e, w, h, i == 0, pack(x, np.full((h, w), 5, np.float32), np.full((h, w), 8)))
                assert np.isfinite(o).all(); worst.append(float(np.abs(shown(o) - shown(np.broadcast_to(ramp, o.shape))).max()))
            g.check('a soft ramp stays one at any size, to the rims', max(worst) < 20, [round(v, 1) for v in worst])
            g.check('no validation errors', e.info().validationErrors == 0)
    def out(): # the left half says that the samples of its pixels mix
        I = dict(np.load(D / 'example' / 'example.npz')); x, z, s = I['x'][0], I['z'][0].reshape(I['x'].shape[1:3]), I['spp'][0]; h, w = z.shape; base = np.concatenate([I['base'][0].astype(np.float16), np.ones((h, w, 1), np.float16)], -1); data = bytearray(pack(x, z, s)); pic = np.frombuffer(data, np.float16, h * w * 4).reshape(h, w, 4); pic[:, :w // 2, 3] = 0
        with gpu_lock(), Engine() as e: o = detail(e, w, h, True, bytes(data), base, None, float(np.ravel(I['e'][0])[0])); d = np.abs(shown(o) - shown(base[..., :3].astype(np.float32))).mean(-1); left, right = d[:, :w // 2].max(), d[:, w // 2:].mean(); g.check('it keeps out where it is told to, and only there', left < .5 and right > .5, f'changes {left:.3f} at most, {right:.3f} elsewhere, of 255')
    def dark(): # a white lamp in a dark room
        with gpu_lock(), Engine() as e:
            rng = np.random.default_rng(6); w, h = 320, 192; Y, X = np.mgrid[0:h, 0:w]; r = np.hypot(X - 160, Y - 96)[..., None]; clean = np.where(r < 20, np.float32((9, 10, 13)), np.float32((.002, .0013, .001)) + np.exp(-r / 12) * np.float32((4, 2.4, 2)))
            x = np.zeros((h, w, 19), np.float32); x[..., 3:6] = .5; x[..., 6:9] = .04; x[..., 11] = 1; x[..., 12] = .5; x[..., 16:19] = 1
            for i in range(6): x[..., :3] = clean * rng.gamma(6, 1 / 6, (h, w, 1)) * rng.gamma(20, 1 / 20, (h, w, 3)); o = detail(e, w, h, i == 0, pack(x, np.full((h, w), 5, np.float32), np.full((h, w), 8)))
            near = r[..., 0] < 45; hue = lambda v: v[near] / v[near].sum(-1, keepdims=True); off = np.abs(hue(np.maximum(o, 0) + 1e-6) - hue(clean)).max(-1); far = r[..., 0] > 90; room = float(o[far].mean() / clean[far].mean())
            g.check('a lamp in a dark room keeps its colour, the room its brightness', np.quantile(off, .95) < .06 and .7 < room < 1.45, f'colour off by {np.mean(off):.3f}, 95 % {np.quantile(off, .95):.3f}, room {room:.3f}')
    g.run('same', same); g.run('sizes', sizes); g.run('out', out); g.run('dark', dark); return g.finish()
if __name__ == '__main__': sys.exit(not main())
