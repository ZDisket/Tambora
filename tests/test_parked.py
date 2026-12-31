"""The last paths of a sample wait and are followed together with those of other samples (src/render/parked.cpp; only where frames are not kept and replayed, so far that is macOS). It may not change the picture:
every path draws the numbers it would have drawn, and all of its light arrives. Rendered with and without it (TAMBORA_NO_PARK) and compared pixel by pixel: media, walks, glass, leaves, render passes, light
groups, adaptive sampling (whose two halves must hold the same samples), samples asked for one by one, and the film read half way. `test_parked.py scenes|passes|adaptive`: a part of it."""
import ctypes as C, os, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent / 'lib'))
from scenes import Engine, gpu_lock, B
from test_replay import room

PASSES = (*range(9, 23), 24, 25)  # light and colours of the surfaces and media, emission, world, ambient occlusion, what the denoiser reads
ALL = dict(smoke=True, wax=True, leaves=True)


def main():
    ok = True; parts = sys.argv[1:] or ('scenes', 'passes', 'adaptive')
    def check(label, good, note=''):
        nonlocal ok; print('PASS' if good else 'FAIL', label, note, flush=True); ok &= bool(good)
    if sys.platform != 'darwin': print('PASS no paths wait on this system'); print('GATE parked: PASS'); return 0
    with gpu_lock(), Engine(validation=True) as engine:
        def switch(off): os.environ.update(TAMBORA_NO_PARK='1') if off else os.environ.pop('TAMBORA_NO_PARK', None)
        def render(s, off, **kw):
            switch(off)
            try: r = s.render(320, 240, **{'samples': 16, **kw})
            finally: switch(False)
            return (r[0], *r[1].values()) if isinstance(r, tuple) else (r,)
        def compare(name, x, y, z, part=2e-5): # y: x once more, z: with waiting paths
            again, now, top = (float(np.abs(v).max()) for v in (x - y, x - z, x))
            check(name, np.isfinite(z).all() and now <= max(2 * again, part * top), f'largest difference {now:.3g} of {top:.3g}, between two equal renders {again:.3g}, mean {x[..., :3].mean():.5g} and {z[..., :3].mean():.5g}')
        def same(name, s, clean=False, **kw): # clean: the picture itself went through the denoiser, which works in half floats and makes more of a difference in the last bit
            a, b, c = render(s, True, **kw), render(s, True, **kw), render(s, False, **kw); check(f'{name}: paths wait', 'paths wait' in s.timings())
            for k, v in zip(('', *(f', pass {p}' for p in kw.get('passes', ()))), zip(a, b, c)): compare(name + k, *v, 1e-2 if clean and not k else 2e-5)
        if 'scenes' in parts:
            deep = dict(maxBounces=40, transmissionBounces=40, glossyBounces=40)
            for name, what in (('glass between mirrors', {}), ('leaves', dict(leaves=True)), ('smoke', dict(smoke=True)), ('walks', dict(wax=True)), ('smoke, walks and leaves', ALL)):
                s = room(engine, **what); same(f'{name}, Reference', s, tier=3, **deep)
                if what is ALL: [same(f'{name}, tier {t}', s, tier=t, **deep) for t in (1, 2)]
        s = room(engine, **ALL)
        if 'passes' in parts:
            [same(f'render passes, tier {t}', s, tier=t, passes=PASSES) for t in (3, 2)]
            for k, l in enumerate(s.lights): l.lightGroup = k
            same('light groups', s, tier=2, passes=(64, 65), lightGroupCount=2)
            for l in s.lights: l.lightGroup = 0
            same('one sample per call', s, tier=2, step=1); same('many samples', s, tier=3, samples=100, step=7)
            def halfway(off): # then more samples follow
                switch(off); st = s.settings(320, 240, 2, 24); s.commit(); B.call('tbRenderBegin', engine.h, C.byref(st)); n = C.c_uint32(0); out = []
                for k in (5, 7, 12): B.call('tbRenderSamples', engine.h, k, C.byref(n)); out.append(s.read(0, 320, 240))
                B.call('tbRenderEnd', engine.h); switch(False); return out
            for k, *v in zip((5, 12, 24), halfway(True), halfway(True), halfway(False)): compare(f'read after {k} samples', *v)
        if 'adaptive' in parts:
            same('adaptive sampling, tier 3', s, tier=3, samples=48, noiseThreshold=.05, passes=(27,)); check('  and pixels stopped early', render(s, False, tier=3, samples=48, noiseThreshold=.05, passes=(27,))[1].min() < 48)
            same('adaptive sampling, tier 2', s, clean=True, tier=2, samples=48, noiseThreshold=.02, noiseAfterDenoising=1, minSamples=8, denoiser=3, passes=(26, 27)); check('  and pixels stopped early', render(s, False, tier=2, samples=48, noiseThreshold=.02, noiseAfterDenoising=1, minSamples=8, denoiser=3, passes=(27,))[1].min() < 48)
        check('no validation errors', engine.info().validationErrors == 0, engine.info().validationErrors)
    print('GATE parked:', 'PASS' if ok else 'FAIL'); return 0 if ok else 1


if __name__ == '__main__': sys.exit(main())
