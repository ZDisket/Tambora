"""The 3D view with the real library: a windowed Blender under Xvfb drives navigation and edits and checks what reaches the screen.

    python tests/test_viewport.py

Run as a script it starts Blender; inside Blender (-P) it is the test itself. Few checks, each one behaviour: the picture on screen, accumulation at rest,
short frames while navigating, resolution while moving, background compiles, edits and undo, animation, two views, F12 next to the view, leaks.
Timing limits are loose on purpose: other work shares the GPU. What Xvfb cannot show (feel, vsync, real displays) is listed in docs/KNOWN_ISSUES.md."""
import os, sys, time, pathlib, subprocess
ROOT = pathlib.Path(__file__).resolve().parents[1]

if 'bpy' not in sys.modules:  # driver
    sys.path.insert(0, str(ROOT / 'tests/lib'))
    from harness import gpu_lock
    def main():
        blender = os.environ.get('BLENDER') or next(map(str, (ROOT.parent / 'tools').glob('blender/blender-*/blender'))); out = ROOT / 'tests/out/viewport'; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
        env = dict(os.environ, TAMBORA_LIB=os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so')), TAMBORA_VM=os.environ.get('TAMBORA_VM', 'own'), BLENDER_USER_RESOURCES=str(ROOT / '.cache/blender_user'), TAMBORA_CACHE=str(ROOT / '.cache/pipelines'))
        cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x800x24', blender, '-t', '16', '--gpu-backend', 'vulkan', '--factory-startup', '--disable-autoexec', '-P', __file__]
        with gpu_lock():
            pr = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)  # own group: a timeout must also end Blender and Xvfb, not just xvfb-run
            try: log = pr.communicate(timeout=400)[0].decode('utf-8', 'replace')
            except subprocess.TimeoutExpired:
                os.killpg(pr.pid, 9); log = pr.communicate()[0].decode('utf-8', 'replace') + '\ntimeout'
        (out / 'viewport.log').write_text(log); rows = [l.split('\t') for l in log.splitlines() if l.startswith('CHECK\t')]; done = any(r[1] == 'DONE' for r in rows); rows = [r for r in rows if r[1] != 'DONE']
        if not done: rows.append(['CHECK', 'FAIL', 'script finished', log[-800:].replace('\n', ' | ')])
        for _, s, n, *d in rows: print(f'{s} {n}  {" ".join(d)[:300]}')
        bad = sum(r[1] == 'FAIL' for r in rows); print(f'{len(rows) - bad} passed, {bad} failed, {time.time() - t0:.0f} s'); return bad or not rows
    sys.exit(bool(main()))

# --- inside Blender ------------------------------------------------------------------------------------------------------------
import traceback, resource, fcntl, contextlib
import bpy, numpy as np
from mathutils import Quaternion
sys.path[:0] = [str(ROOT / 'addon')]
import tambora
bpy.context.preferences.view.show_splash = False; tambora.register()
from tambora import engine, viewport
engine.keep_picture = True

@contextlib.contextmanager
def exclusive():
    """The GPU to ourselves for a timed step (as tests/lib/harness.py gpu_lock(exclusive=True)); the library then skips its shared lock. Keep it under a minute."""
    p = os.environ.get('TAMBORA_SUBMIT_LOCK')
    if not p: yield; return
    f = [open(p + '.gate', 'w'), open(p, 'w')]; [fcntl.flock(x, fcntl.LOCK_EX) for x in f]; os.environ['TAMBORA_SUBMIT_LOCK'] = ''
    try: yield
    finally: os.environ['TAMBORA_SUBMIT_LOCK'] = p; [x.close() for x in f]

def check(name, ok, detail=''): print(f'CHECK\t{"PASS" if ok else "FAIL"}\t{name}\t{str(detail)[:300]}'.replace('\n', ' '), flush=True); return bool(ok)

sessions = {}  # engine id -> session, for the checks
_vu = engine.TamboraRender.view_update
def view_update(self, context, depsgraph): _vu(self, context, depsgraph); sessions.pop(id(self), None); sessions.update({id(self): self.session} if self.session is not None else {})  # the last one drawn is the last one in there. Blender checks the argument count: no *args
engine.TamboraRender.view_update = view_update

def views(): w = bpy.context.window_manager.windows[0]; return w, [a for a in w.screen.areas if a.type == 'VIEW_3D']
def region(a): return next(r for r in a.regions if r.type == 'WINDOW')
def redraw(a=None):
    """One redraw of a 3D view as the event loop would do it -> milliseconds."""
    w, vs = views(); a = a or max(vs, key=lambda x: x.width * x.height); t = time.perf_counter()
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.wm.redraw_timer(type='DRAW', iterations=1)
    return (time.perf_counter() - t) * 1e3
def lv(): return engine.last_view
def settle(limit=20.):
    """Redraws until the view has all its samples."""
    t = time.time(); redraw(); redraw()  # a change shows up in the first redraw after it, not in the numbers of the last one
    while time.time() - t < limit and not (lv().get('done', 0) >= lv().get('samples', 1) > 0 and lv().get('size') == full()): redraw()
    return lv().get('done', 0)
def full(): r = region(max(views()[1], key=lambda x: x.width * x.height)); return r.width, r.height
def picture(): return np.array(lv()['image'], np.float32)
def coarse(im, k=16): h, w = im.shape[0] // k * k, im.shape[1] // k * k; return im[:h, :w, :3].reshape(h // k, k, w // k, k, 3).mean((1, 3))
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def script():
    sc = bpy.context.scene; sc.render.engine = 'TAMBORA'; sc.view_settings.view_transform = 'Standard'; t = sc.tambora; t.preview_tier = 'ACCUMULATE'; t.preview_samples = 32
    cube = bpy.data.objects['Cube']; m = bpy.data.materials['Material']; m.node_tree.nodes['Principled BSDF'].inputs[0].default_value = (.8, .2, .1, 1)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1)); plane = bpy.context.object; bpy.data.lights['Light'].energy = 2000
    w, (a,) = views()
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.screen.screen_full_area(use_hide_panels=True)
    yield .5; w, (a,) = views(); v = a.spaces[0]; v.overlay.show_overlays = False; v.show_gizmo = False; r3 = v.region_3d; r3.view_perspective = 'CAMERA'; v.shading.type = 'RENDERED'
    t0 = time.time(); first = None
    while time.time() - t0 < 120 and 'image' not in lv(): redraw(); yield .02
    check('first picture', 'image' in lv(), f'{time.time() - t0:.1f} s'); n = settle(); W, H = full(); check('a resting view accumulates all samples', n >= 32 and lv()['size'] == (W, H), (n, lv().get('size'), (W, H)))

    # what reaches the screen: the unpacked 16 bit picture under Blender's display transform, upright and unscaled (a free view: the camera view darkens the margin)
    r3.view_perspective = 'PERSP'; yield .1; settle(); p = str(ROOT / 'tests/out/viewport/screen.png')
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.screen.screenshot(filepath=p)
    im = bpy.data.images.load(p); b = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(b); b = b.reshape(im.size[1], im.size[0], 4); bpy.data.images.remove(im); rg = region(a); q = b[rg.y:rg.y + rg.height, rg.x:rg.x + rg.width, :3]
    s = sessions[max(sessions)]; ref = s.ctx.read(0, W, H, 4).reshape(H, W, 4)[..., :3]; d = np.abs(q[8:-8, 8:-8] - srgb(ref)[8:-8, 8:-8]); still = picture()
    np.save(ROOT / 'tests/out/viewport/screen.npy', q); np.save(ROOT / 'tests/out/viewport/ref.npy', srgb(ref)); np.save(ROOT / 'tests/out/viewport/view.npy', still)
    check('the screen shows the rendered picture', np.percentile(d, 99) < .02 and ref.std() > .02, f'99th percentile {np.percentile(d, 99):.4f}, mean {d.mean():.4f}')

    # navigation: short frames, lower resolution only while moving
    f = []
    with exclusive():
        for i in range(40): r3.view_rotation = r3.view_rotation @ Quaternion((0, 0, 1), .01); f.append(redraw())
    f = np.array(f[3:]); check('orbit: frames stay short', np.median(f) < 40 and f.max() < 400, f'median {np.median(f):.1f} ms, worst {f.max():.0f} ms')
    viewport.Pace.TARGET = 1e-5; sizes = set()  # a device far too slow: the lowest step
    for i in range(12): r3.view_rotation = r3.view_rotation @ Quaternion((0, 0, 1), .01); redraw(); sizes.add(lv()['size'])
    viewport.Pace.TARGET = .015; small = min(sizes); time.sleep(.2); settle()
    check('a slow device navigates at lower resolution, the resting view is sharp again', small[0] <= W * .4 and lv()['size'] == (W, H), (sorted(sizes), lv()['size']))

    # edits, undo
    r3.view_perspective = 'CAMERA'; settle(); before = coarse(picture())
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.ed.undo_push(message='before')
    cube.location.x += 1.5; m.node_tree.nodes['Principled BSDF'].inputs[0].default_value = (.1, .3, .9, 1); yield .1; settle(); moved = coarse(picture())  # the depsgraph is evaluated by the event loop
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.ed.undo_push(message='edit'); bpy.ops.ed.undo()  # as an operator does: its step after the edit, undo goes back one
    yield .2; settle(); back = coarse(picture()); np.save(ROOT / 'tests/out/viewport/undo.npy', np.stack([before, moved, back])); e1, e2 = np.abs(moved - before).mean(), np.abs(back - before).mean()
    check('an edit shows, undo brings the old picture back', e1 > 5 * e2 and e2 < .01, f'edit {e1:.4f}, after undo {e2:.4f}')
    sc = bpy.context.scene; t = sc.tambora; cube = bpy.data.objects['Cube']; m = bpy.data.materials['Material']  # undo replaced the data-blocks

    # a node family the scene had not used: compiled in the background, frames stay short, then it shows
    base = coarse(picture()); f = []
    with exclusive():
        tex = m.node_tree.nodes.new('ShaderNodeTexWave'); m.node_tree.links.new(tex.outputs['Color'], m.node_tree.nodes['Principled BSDF'].inputs[0]); t0 = time.time()
        while time.time() - t0 < 45:
            f.append(redraw()); yield .01
            if lv().get('done', 0) >= 4 and lv().get('size') == full() and np.abs(coarse(picture()) - base).mean() > .005: break
    check('a new kind of node compiles without freezing Blender', max(f) < 400 and time.time() - t0 < 45, f'{time.time() - t0:.1f} s until shown, worst frame {max(f):.0f} ms')

    # animation: every frame shows the object where the frame puts it
    cube.location = (0, 0, 0); cube.keyframe_insert('location', frame=1); cube.location = (0, 3, 0); cube.keyframe_insert('location', frame=11); ok = True; f = []
    for k in (1, 6, 11):
        sc.frame_set(k); f.append(redraw()); yield .05; ex = sessions[max(sessions)].exporter; i = int(np.argmax([x.name == 'Cube' for x in ex.last_instances.which])) if ex.last_instances.which else -1
        ok &= i >= 0 and abs(ex.array['matrix'][i][7] - cube.matrix_world[1][3]) < 1e-4
    check('animation: each frame moves the object', ok, f'frame times {[round(x) for x in f]} ms')

    # tiers and shading modes
    errs = []
    for tier in ('RASTER', 'ACCUMULATE'):
        t.preview_tier = tier; yield .1; settle(30); errs.append(lv().get('done', 0))
    v.shading.type = 'SOLID'; redraw(); v.shading.type = 'RENDERED'; yield .1; settle(30); errs.append(lv().get('done', 0)); check('tier and shading switches render again', min(errs) >= 32, errs)

    # a card with too little memory for the whole view: a smaller picture, enlarged, instead of none (issue 10)
    def again(): v.shading.type = 'SOLID'; redraw(); engine.last_view.clear(); v.shading.type = 'RENDERED'
    def rest(limit=30.):
        t0 = time.time(); redraw(); redraw()
        while time.time() - t0 < limit and not lv().get('done', 0) >= lv().get('samples', 1) > 0: redraw()
    def held(): return next(s for s in map(sessions.get, reversed(sessions)) if s.ctx.h).ctx.info().vramAllocated >> 20
    for tier in ('HYBRID', 'RASTER'):
        t.preview_tier = tier; got = {}
        for part in (None, .7, .3):  # of what the whole view needs on top of a tiny one
            sc.render.preview_pixel_size = '8'; again(); yield .1; rest(); low = held()
            if part: os.environ['TAMBORA_VRAM_LIMIT_MB'] = str(int(low + (whole - low) * part))
            try: engine.last_view.clear(); sc.render.preview_pixel_size = '1'; yield .1; rest()
            finally: os.environ.pop('TAMBORA_VRAM_LIMIT_MB', None)
            p = picture(); got[part] = lv()['size'], held(), srgb(p[:, :, :3]).mean((0, 1)).round(3).tolist()
            if not part: whole = held()
        sizes = [got[k][0][0] for k in (None, .7, .3)]; means = np.array([x[2] for x in got.values()])
        check(f'{tier}: too little video memory gives a smaller picture, not none', sizes[0] == W > sizes[2] and sizes[0] >= sizes[1] >= sizes[2] and np.ptp(means, 0).max() < .01, got)
    sc.render.preview_pixel_size = 'AUTO'; again(); yield .1; rest(); check('full size again once there is room', lv()['size'] == (W, H), lv()['size'])

    # two views, and a final render while they run
    w, (a,) = views()
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.screen.screen_full_area(use_hide_panels=True)  # no splits in full screen
    yield .3; w, vs = views(); a = max(vs, key=lambda x: x.width * x.height)
    with bpy.context.temp_override(window=w, area=a, region=region(a)): bpy.ops.screen.area_split(direction='VERTICAL', factor=.5)
    for x in views()[1]: x.spaces[0].shading.type = 'RENDERED'
    t0 = time.time(); live = set()
    while time.time() - t0 < 30 and len(live) < 2: [redraw(x) for x in views()[1]]; live = {id(s) for s in sessions.values() if s is not None}; yield .02
    sizes = {(region(x).width, region(x).height) for x in views()[1]}; check('two views render with their own contexts', len(live) >= 2, (len(live), sizes))
    sc.render.resolution_x, sc.render.resolution_y = 320, 180; t.samples = 8; bpy.ops.render.render(); res = engine.last
    for x in views()[1]: redraw(x)
    check('a final render next to running views', res.get('instances', 0) >= 2 and lv().get('done', 0) > 0, (res.get('instances'), lv().get('done')))

    # leaks: many changes of size, material and position must not grow memory
    s = sessions[max(sessions)]; vram = []; rss = []
    for i in range(60):
        cube.location.x = (i % 7) * .2; m.node_tree.nodes['Principled BSDF'].inputs[2].default_value = .1 + (i % 5) * .1; sc.render.preview_pixel_size = ('1', '2', '4')[i % 3]
        for x in views()[1]: redraw(x)
        yield .01
        if i % 20 == 19: vram.append(s.ctx.info().vramUsed); rss.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    check('no memory grows with redraws and edits', vram[-1] <= vram[0] + (8 << 20) and rss[-1] - rss[0] < 200 << 10, f'VRAM {[x >> 20 for x in vram]} MB, peak RSS {[x >> 10 for x in rss]} MB')
    sc.render.preview_pixel_size = 'AUTO'


gen = script()
def step():
    try: return next(gen)
    except StopIteration: pass
    except Exception as e: traceback.print_exc(); check('viewport script', False, f'{type(e).__name__}: {e}')
    print('CHECK\tDONE\t\t', flush=True); bpy.ops.wm.quit_blender()
bpy.app.timers.register(step, first_interval=1.)
