"""Animation renders of Hybrid and Full: history from frame to frame, cuts, trails, flicker, and stills that stay as they are.

    python tests/test_anim.py

One Blender start renders a small room made by script (tools/bench/flicker_scene.py: a rolling ball, a bending pole, a travelling lamp, and a second
camera that takes over in the middle) many times through the add-on, as Render Animation does; the numbers are those of tools/bench/flicker.py.
At the end the scene is saved with the choices of older versions (the animation mode on ReBLUR, a real-time denoiser for final renders) and opened again."""
import json, os, pathlib, re, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / 'tests/out/anim'; FRAMES, SIZE, CUT, STILL = 12, '480x270', 7, 4
sys.path[:0] = [str(ROOT / 'tools/bench')]
RUNS = dict(ref=dict(setup='ref', samples=256), frames=dict(setup='default'), history={'setup': 'reblur'}, control={'setup': 'reblur', 'nohistory': 1},  # the real-time path in final renders: no setting leads there any more (TAMBORA_FINAL_REALTIME), its history is still checked
            gather={'setup': 'default', 't.animation': 'GATHER'}, few={'setup': 'default', 'samples': 8, 'c.use_animated_seed': 1})  # few: the samples of `gather` without the light of the frames before
RUNS.update(ultra={'setup': 'default', 't.tier': 'ULTRA', 't.animation': 'GATHER', 'samples': 8}, ultra_few={'setup': 'default', 't.tier': 'ULTRA', 'samples': 8, 'c.use_animated_seed': 1})  # Ultra Speed also averages the denoised frames
RUNS.update(steady={'setup': 'default', 't.tier': 'ULTRA', 't.animation': 'STEADY', 'samples': 8})  # Denoise Over Time: Open Image Denoise 3
RUNS.update(plain=dict(RUNS['steady'], **{'t.animation_sharpness': 0}))  # the same without sharpening
RUNS.update({'blur_' + k: dict(RUNS[n], blur=1) for k, n in dict(ref='ref', gather='gather', few='few', ultra='ultra', ultra_few='ultra_few', steady='steady').items()})  # the same with motion blur
CAM = 'ref', 'history', 'control', 'gather', 'few', 'ultra', 'ultra_few', 'steady', 'plain', *(k for k in RUNS if k.startswith('blur_'))


SHINE = 'ref', 'gather', 'few', 'ultra', 'ultra_few', 'steady'


PANE = (3.4, 2.04), (6, 4), 3, 35., .06  # size, cells, distance, lens, travel per frame


def pane():
    """A clear pane of many triangles in front of a fine chequered wall, and a camera that slides past: the two move differently (issue 9)."""
    import bpy
    sc = bpy.data.scenes.new('Pane'); bpy.context.window.scene = sc; (w, h), (nx, ny), far, lens, step = PANE
    def grid(name, z, w, h, nx, ny):
        me = bpy.data.meshes.new(name); at = lambda i, j: i + j * (nx + 1)
        me.from_pydata([((i / nx - .5) * w, (j / ny - .5) * h, z) for j in range(ny + 1) for i in range(nx + 1)], [], [t for j in range(ny) for i in range(nx) for t in ((at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1)))])
        o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); m = bpy.data.materials.new(name); m.use_nodes = True; me.materials.append(m); m.node_tree.nodes.clear(); return o, m.node_tree.nodes.new, m.node_tree.links.new
    glass, new, link = grid('Pane', -far, w, h, nx, ny); mix = new('ShaderNodeMixShader'); mix.inputs[0].default_value = .06; link(new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1]); link(new('ShaderNodeBsdfAnisotropic').outputs[0], mix.inputs[2]); link(mix.outputs[0], new('ShaderNodeOutputMaterial').inputs[0])
    _, new, link = grid('Wall', -10, 13, 13, 1, 1); c = new('ShaderNodeTexChecker'); c.inputs['Scale'].default_value = 130; link(new('ShaderNodeTexCoord').outputs['Generated'], c.inputs['Vector']); e = new('ShaderNodeEmission'); link(c.outputs['Color'], e.inputs[0]); link(e.outputs[0], new('ShaderNodeOutputMaterial').inputs[0])
    cam = bpy.data.objects.new('Slide', bpy.data.cameras.new('Slide')); cam.data.lens = lens; sc.collection.objects.link(cam); sc.camera = cam
    for f in range(1, 11): cam.location.x = (f - 5) * step; cam.keyframe_insert('location', frame=f)
    return glass


def inside():
    """In Blender: every set-up on the same scene, then two single pictures."""
    import bpy, numpy as np, flicker_scene as S
    from tambora import engine
    from tambora import properties as P
    print('CONST', json.dumps(dict(ULTRA=P.ULTRA_ANIM_FRAMES, ANIM_FRAMES=P.ANIM_FRAMES, GAME_SAMPLES=P.GAME_SAMPLES, LIVE_FRAMES=engine.LIVE_FRAMES)), flush=True)
    S.tambora.register(); S.N = FRAMES; S.toys(bpy.context.scene, two=True); sc = bpy.context.scene
    from tambora import context
    made = []; init = context.Context.__init__
    def count(self, *a, **k): made.append(1); init(self, *a, **k)
    context.Context.__init__ = count
    def run(name, kv, frames):
        sc.cycles.use_animated_seed = False; sc.tambora.tier = 'FULL'; sc.tambora.property_unset('animation_sharpness'); made.clear(); print('ANIM', name, json.dumps(S.run(dict(kv, out=str(OUT / name), frames=frames, size=SIZE), build=False)), flush=True)  # (a set-up's own settings must not reach the next one)
        print('DEVICES', name, len(made), flush=True)
    from tambora.export import Exporter
    moved = []; send = Exporter._send_instances
    def look(self, a, table): moved.append(int((np.abs(a['matrix'] - a['matrixPrev']).max(1) > 1e-6).sum())); send(self, a, table)
    Exporter._send_instances = look
    for name, kv in RUNS.items(): moved.clear(); run(name, kv, FRAMES); print('MOVED', name, json.dumps(moved), flush=True)
    Exporter._send_instances = send
    S.N = 6; S.toys(sc, camera_only=True)  # the same room, nothing moves but the camera
    for name in CAM: run('cam_' + name, RUNS[name], 6)
    run('ultra_auto', {'setup': 'default', 't.tier': 'ULTRA', 't.animation': 'AUTO'}, 3)  # what Ultra Speed does by itself
    lamp = next(o for o in sc.objects if o.type == 'LIGHT' and o.data.type == 'POINT'); cam = sc.camera; power = lamp.data.energy  # something happens in frame 4 that is no cut: the lamp goes out, the camera is somewhere else with the same direction, nothing
    def event(kind): return lambda sc, *_: (setattr(lamp.data, 'energy', 0 if kind == 'light' and sc.frame_current >= 4 else power), setattr(cam, 'delta_location', (1.5, 0, .4) if kind == 'jump' and sc.frame_current >= 4 else (0, 0, 0)))
    for kind in ('light', 'jump', 'calm'):
        h = event(kind); bpy.app.handlers.frame_change_pre.append(h); run('event_' + kind, {'setup': 'default', 't.tier': 'ULTRA', 't.animation': 'AUTO'}, 6); bpy.app.handlers.frame_change_pre.remove(h)
    lamp.data.energy = power; cam.delta_location = (0, 0, 0)
    ob = next(o for o in sc.objects if o.type == 'MESH'); ob.is_shadow_catcher = True; run('ultra_catcher', {'setup': 'default', 't.tier': 'ULTRA', 't.animation': 'AUTO'}, 3); ob.is_shadow_catcher = False  # the filter over time cannot do these
    S.shine(sc)  # still things that reflect light panels passing by
    for name in SHINE: run('shine_' + name, RUNS[name], 6)
    S.shine(sc, .4)  # the same in satin: on things that stand still the light of such reflections is shared, and must follow the panels
    for name in SHINE: run('satin_' + name, RUNS[name], 6)
    S.N = FRAMES; S.toys(sc, two=True); sc.cycles.use_animated_seed = False; sc.render.use_motion_blur = False  # (the last set-up had it)
    sc.tambora.tier = 'FULL'; sc.tambora.denoiser = 'AUTO'; sc.tambora.samples = 0; sc.frame_set(STILL); im = sc.render.image_settings; im.media_type = 'IMAGE'; im.file_format = 'OPEN_EXR'; im.color_depth = '32'
    for mode in ('FRAMES', 'GATHER'):  # the setting is for animations only
        sc.tambora.animation = mode; sc.render.filepath = str(OUT / f'still_{mode}'); bpy.ops.render.render(write_still=True); st = engine.last; print('STILL', mode, json.dumps(dict(samples=st['samples'], reset=st['reset_history'])), flush=True)
    sc.tambora.animation = 'FRAMES'; sc.tambora.early_stop = False; sc.render.filepath = str(OUT / 'still_whole'); bpy.ops.render.render(write_still=True); sc.tambora.early_stop = True  # animations never stop pixels early
    # choices of older versions: 'Build on the Frame Before' was number 1 of the animation setting, NRD ReBLUR is number 5 of the denoisers
    from tambora import context
    errors = lambda: [s.ctx.info().validationErrors for s in context._pool.values()]; val = errors()  # (opening a file frees every scene: asked before, and after each frame that follows)
    t = sc.tambora; items = lambda name: [i.identifier for i in t.bl_rna.properties[name].enum_items]; refused = []
    for name in ('TEMPORAL', 'RELAX', 'REBLUR', 'BUILTIN'):
        try: t.denoiser = name
        except TypeError: refused.append(name)
        t.preview_denoiser = name
    try: t.animation = 'HISTORY'
    except TypeError: refused.append('HISTORY')
    print('CHOICES', json.dumps(dict(animation=items('animation'), render=items('denoiser'), viewport=items('preview_denoiser'), refused=refused)), flush=True)
    def old(name, frames=2):
        got = []; post = lambda *_: (got.append((engine.last['samples'], engine.last['reset_history'])), val.extend(errors())); bpy.app.handlers.render_post.append(post); s = bpy.context.scene; s.frame_start, s.frame_end = 1, frames; s.render.filepath = str(OUT / name / 'frame_')
        try: bpy.ops.render.render(animation=True)
        finally: bpy.app.handlers.render_post.remove(post)
        return got
    def stale(s): raw = s.tambora.bl_system_properties_get(do_create=True); raw['animation'] = 1; raw['denoiser'] = 5; raw['preview_denoiser'] = 5
    t.animation = 'GATHER'; t.denoiser = 'OIDN'; stale(sc); bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'old.blend')); bpy.ops.wm.open_mainfile(filepath=str(OUT / 'old.blend')); sc = bpy.context.scene; t = sc.tambora
    print('OLD', 'opened', json.dumps(dict(animation=t.animation, denoiser=t.denoiser, viewport=t.preview_denoiser, frames=old('old_opened'))), flush=True)
    stale(sc); print('OLD', 'stale', json.dumps(dict(animation=t.animation, denoiser=t.denoiser, viewport=t.preview_denoiser, frames=old('old_stale'))), flush=True)  # as in a scene that no handler converted
    glass = pane(); sc = bpy.context.scene
    for kind in ('steady', 'gather'):
        for name, hidden in (('bare', True), ('pane', False)): glass.hide_render = hidden; run(f'{name}_{kind}', RUNS[kind], 10); val.extend(errors())
    print('VALIDATION', json.dumps(val), flush=True); print('ANIMDONE', flush=True)


def behind_pane(g, F):
    """Behind a clear pane: as crisp behind each of its triangles. With one random number for all rays some triangles were followed with the pane, others with the wall"""
    import numpy as np
    (w, h), (nx, ny), far, lens, step = PANE; W, H = map(int, SIZE.split('x')); y, x = np.mgrid[:H, :W]; px = far * 36 / lens / W
    for kind in ('steady', 'gather'):
        got = {}
        for f in range(6, 11):
            u, v = (((x + .5 - W / 2) * px + (f - 5) * step) / w + .5) * nx, (-(y + .5 - H / 2) * px / h + .5) * ny; i, j = np.floor(u), np.floor(v); a, b = u - i, v - j; d = np.minimum.reduce([a, 1 - a, b, 1 - b, abs(a - b) / 1.4])
            tri = np.where((d > .05) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny), 2 * (i + j * nx) + (b > a), -1); bare, seen = (F.exr(OUT / n / f'frame_{f:04d}.exr')['Combined'][..., 1] for n in ('bare_gather', f'pane_{kind}'))  # the same bare picture for both: in Fast Animation Ignis makes its own one crisper, which is no fault of the pane
            for t in np.unique(tri[tri >= 0]):
                m = tri == t; hi, lo = m & (bare > .65), m & (bare < .35)
                if hi.sum() > 150 and lo.sum() > 150: got.setdefault(t, []).append((seen[hi].mean() - seen[lo].mean()) / (bare[hi].mean() - bare[lo].mean()))
        c = np.array([np.mean(q) for q in got.values()]); g.check(f'behind a clear pane ({kind}): as crisp behind every triangle', len(c) > 25 and c.min() > .97 * np.median(c) and np.median(c) > dict(steady=.97, gather=.85)[kind], f'contrast against no pane: least {c.min():.3f}, median {np.median(c):.3f}, {len(c)} triangles' if len(c) else 'no triangles')


def main():
    import numpy as np
    from harness import Gate
    import flicker as F
    g = Gate('anim', 50); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    env = dict(os.environ); env['TAMBORA_VALIDATION'] = '1'; env.setdefault('TAMBORA_SUBMIT_LOCK', '/tmp/tambora_gpu.lock')  # the library takes the shared lock per submission; tests/run.py --exclusive holds it for all
    blender = os.environ.get('BLENDER') or str(next((ROOT.parent / 'tools').glob('blender/blender-*/blender')))
    p = subprocess.run([blender, '-b', '--factory-startup', '--disable-autoexec', '-P', __file__, '--', 'inside'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=2000, cwd=ROOT); (OUT / 'log.txt').write_text(p.stdout)
    if not g.check('Blender rendered every set-up', 'ANIMDONE' in p.stdout, p.stdout[-800:]): return g.finish()
    runs = {m[1]: json.loads(m[2]) for m in re.finditer(r'^ANIM (\w+) (\[.*\])$', p.stdout, re.M)}; stills = {m[1]: json.loads(m[2]) for m in re.finditer(r'^STILL (\w+) (\{.*\})$', p.stdout, re.M)}
    K = json.loads(re.search(r'^CONST (\{.*\})$', p.stdout, re.M)[1]); ANIM_FRAMES, LIVE_FRAMES, GAME_SAMPLES = K['ANIM_FRAMES'], K['LIVE_FRAMES'], K['GAME_SAMPLES']
    for k, v in runs.items(): (OUT / k / 'frames.json').write_text(json.dumps(dict(frames=v)))
    m = F.Motion(OUT / 'ref'); r = {k: F.measure(OUT / k, m) for k in ('frames', 'history', 'control', 'gather', 'few', 'ultra', 'ultra_few', 'steady')}; h = runs['history']; cut = CUT - 1
    mc = F.Motion(OUT / 'cam_ref'); rc = {k: F.measure(OUT / ('cam_' + k), mc) for k in ('history', 'control', 'gather', 'few', 'ultra', 'ultra_few', 'steady', 'plain')}
    g.check('the reference sees the cut and follows the rest', m.cuts == {cut} and np.mean([v.mean() for k, v in enumerate(m.valid) if k and k != cut]) > .9, f'cuts before frame {sorted(k + 1 for k in m.cuts)}')
    # history
    g.check('every frame on its own: the default, no history', all(f['reset'] == 1 and f['samples'] == GAME_SAMPLES for f in runs['frames']), [(f['reset'], f['samples']) for f in runs['frames']])
    g.check('history is kept between consecutive frames', all(f['reset'] == 0 and f['samples'] == ANIM_FRAMES for k, f in enumerate(h) if k not in (0, cut)), [(f['reset'], f['samples']) for f in h])
    g.check('history starts with the job and anew at the cut, and those frames settle', all(h[k]['reset'] == 1 and h[k]['samples'] == LIVE_FRAMES for k in (0, cut)), [(h[k]['reset'], h[k]['samples']) for k in (0, cut)])
    a, b = rc['history'], rc['control']
    g.check('a camera move: with history the frames are steadier than the same frames without, and no further from the reference', a['flicker'] < .5 * b['flicker'] and a['boil'] < .8 * b['boil'] and a['error'] < 1.1 * b['error'], f"flicker {a['flicker']:.2f} against {b['flicker']:.2f}, boil {a['boil']:.2f} against {b['boil']:.2f}, error {a['error']:.2f} against {b['error']:.2f}")
    a, b = r['history'], r['control']
    g.check('where light and objects move in every frame the history does no harm', a['error'] < 1.1 * b['error'] and a['boil'] < 1.1 * b['boil'], f"error {a['error']:.2f} against {b['error']:.2f}, boil {a['boil']:.2f} against {b['boil']:.2f}")
    after = a['error_after_cut'][0]; first = float(np.abs(F.display(F.exr(OUT / 'history/frame_0001.exr')['Combined'], m.scale) - F.display(m.rgb[0], m.scale)).mean())
    g.check('the frame after the cut holds nothing of the view before', after < 1.5 * first + .3, f'error {after:.2f}, first frame {first:.2f}')
    # trails and flicker
    d = r['frames']
    g.check('a moving object, a bending mesh and a travelling lamp leave no trail', a['ghost'] < 6 and a['error'] < 2.5, f"error where something was uncovered {a['ghost']:.2f} (every frame on its own {d['ghost']:.2f}), everywhere {a['error']:.2f} ({d['error']:.2f})")
    g.check('the default for animations flickers least', d['flicker'] <= a['flicker'] + .05 and d['boil'] <= a['boil'] and d['flicker'] < .3, f"flicker {d['flicker']:.2f}, boil {d['boil']:.2f}; with history {a['flicker']:.2f}, {a['boil']:.2f}; history without its history {b['flicker']:.2f}, {b['boil']:.2f}")
    # light shared between frames: a quarter of the samples on top of what the frames before gathered, then Open Image Denoise
    q = runs['gather']
    g.check('shared light: few samples per frame, on the light of the frames before', all(f['reset'] == 0 and f['samples'] == ANIM_FRAMES for k, f in enumerate(q) if k not in (0, cut)), [(f['reset'], f['samples']) for f in q])
    g.check('shared light starts with the job and anew at the cut, with the samples of a single picture', all(q[k]['reset'] == 1 and q[k]['samples'] == GAME_SAMPLES for k in (0, cut)), [(q[k]['reset'], q[k]['samples']) for k in (0, cut)])
    a, b = rc['gather'], rc['few']
    g.check('a camera move: shared light is steadier than the same samples alone, and no further from the reference', a['flicker'] < .7 * b['flicker'] and a['boil'] < b['boil'] and a['error'] < 1.05 * b['error'], f"flicker {a['flicker']:.2f} against {b['flicker']:.2f}, boil {a['boil']:.2f} against {b['boil']:.2f}, error {a['error']:.2f} against {b['error']:.2f}")
    a, b = r['gather'], r['few']
    g.check('where light and objects move in every frame shared light leaves no trail and flickers no more', a['ghost'] < 1.3 * b['ghost'] + .3 and a['error'] < 2 * b['error'] + .3 and a['flicker'] < b['flicker'] + .05, f"where something was uncovered {a['ghost']:.2f} against {b['ghost']:.2f}, error {a['error']:.2f} against {b['error']:.2f}, flicker {a['flicker']:.2f} against {b['flicker']:.2f} (every frame on its own {d['ghost']:.2f}, {d['error']:.2f}, {d['flicker']:.2f})")
    g.check('shared light: the frame after the cut holds nothing of the view before', a['error_after_cut'][0] < 1.5 * first + .3, f"error {a['error_after_cut'][0]:.2f}, first frame {first:.2f}")
    # Ultra Speed: 8 samples, and the denoised pictures averaged along the movement
    q = runs['ultra']; g.check('Ultra Speed shares light with the samples of the others', all(f['reset'] == 0 and f['samples'] == ANIM_FRAMES for k, f in enumerate(q) if k not in (0, cut)), [(f['reset'], f['samples']) for f in q])
    for kind, what in dict(light='the light changes', jump='the camera is somewhere else').items():
        n = [f['samples'] for f in runs['event_' + kind]]; g.check(f'denoised over time: more samples in the frame where {what}, few before it and at the end', n[0] == GAME_SAMPLES and n[1:3] == [8, 8] and n[3] > 8 and n[5] <= 16, n)
    n = [f['samples'] for f in runs['event_calm']]; g.check('denoised over time: no further samples where nothing happens', n == [GAME_SAMPLES] + [8] * 5, n)
    q = runs['ultra_auto']; g.check('Automatic: Ultra Speed denoises over time, 8 samples a frame', [(f['reset'], f['samples']) for f in q] == [(1, GAME_SAMPLES), (0, 8), (0, 8)], [(f['reset'], f['samples']) for f in q])
    q = runs['ultra_catcher']; g.check('Automatic with a shadow catcher: Ultra Speed takes 64 samples a frame', K['ULTRA'] == 64 and [f['samples'] for f in q] == [64] * 3, [(f['reset'], f['samples']) for f in q])
    a, b, c = rc['ultra'], rc['ultra_few'], rc['gather']
    g.check('Ultra Speed, a camera move: steadier than the same samples alone and than shared light without the average, and no further from the reference', a['flicker'] < .7 * b['flicker'] and a['flicker'] < c['flicker'] + .02 and a['boil'] < .7 * b['boil'] and a['error'] < 1.05 * b['error'], f"flicker {a['flicker']:.2f} against {b['flicker']:.2f} and {c['flicker']:.2f}, boil {a['boil']:.2f} against {b['boil']:.2f}, error {a['error']:.2f} against {b['error']:.2f}")
    a, b = r['ultra'], r['ultra_few']
    g.check('Ultra Speed, everything moves: no trail', a['ghost'] < 1.3 * b['ghost'] + .3 and a['error'] < 1.3 * b['error'] + .3 and a['flicker'] < b['flicker'] + .05, f"where something was uncovered {a['ghost']:.2f} against {b['ghost']:.2f}, error {a['error']:.2f} against {b['error']:.2f}, flicker {a['flicker']:.2f} against {b['flicker']:.2f}")
    g.check('Ultra Speed: the frame after the cut holds nothing of the view before', a['error_after_cut'][0] < 1.5 * first + .3, f"error {a['error_after_cut'][0]:.2f}, first frame {first:.2f}")
    # Denoise Over Time: the same 8 samples, Open Image Denoise 3 with the frames before
    q = runs['steady']; g.check('denoised over time: few samples per frame, more at the start and at the cut', [(f['reset'], f['samples']) for f in q] == [(1, GAME_SAMPLES) if k in (0, cut) else (0, ANIM_FRAMES) for k in range(len(q))], [(f['reset'], f['samples']) for f in q])
    a, b = rc['steady'], rc['plain']; g.check('denoised over time, sharpening: crisper, not beyond the clean picture, and no less calm', b['sharp'] + .02 < a['sharp'] < max(1.1, b['sharp'] + .06) and a['boil'] < 1.08 * b['boil'] + .02 and a['error'] < b['error'] + .15, {k: (round(a[k], 3), round(b[k], 3)) for k in ('sharp', 'boil', 'flicker', 'ghost', 'error')})
    a, b = rc['steady'], rc['ultra_few']
    g.check('denoised over time, a camera move: steadier than the same samples alone, and not much further from the reference', a['flicker'] < .7 * b['flicker'] and a['boil'] < .8 * b['boil'] and a['error'] < 1.15 * b['error'], f"flicker {a['flicker']:.2f} against {b['flicker']:.2f}, boil {a['boil']:.2f} against {b['boil']:.2f}, error {a['error']:.2f} against {b['error']:.2f}")
    a, b = r['steady'], r['ultra_few']
    g.check('denoised over time, everything moves: no trail', a['ghost'] < 1.5 * b['ghost'] + .3 and a['error'] < 1.5 * b['error'] + .3 and a['flicker'] < b['flicker'] + .05, f"where something was uncovered {a['ghost']:.2f} against {b['ghost']:.2f}, error {a['error']:.2f} against {b['error']:.2f}, flicker {a['flicker']:.2f} against {b['flicker']:.2f}")
    g.check('denoised over time: the frame after the cut holds nothing of the view before', a['error_after_cut'][0] < 1.5 * first + .3, f"error {a['error_after_cut'][0]:.2f}, first frame {first:.2f}")
    behind_pane(g, F)
    # motion blur: the middle of the shutter time stands for the frame. The Vector pass knows nothing of blur, so the frames are held against clean ones: how far off, and how much of that changes from frame to frame
    pics = lambda d: np.stack([F.exr(f)['Combined'][..., :3] for f in sorted((OUT / d).glob('frame_*.exr'))]); moved = {k: json.loads(v) for k, v in re.findall(r'^MOVED (\w+) (\[.*\])$', p.stdout, re.M)}
    def against(pre, name): ref, x = pics(pre + 'blur_ref'), pics(pre + name); d = F.display(x, m.scale) - F.display(ref, m.scale); return float(np.abs(d[2:]).mean()), float(np.abs(np.diff(d[2:], axis=0)).mean()), (float(np.abs(d[cut]).mean()), float(np.abs(d[0]).mean())) if len(d) > cut else None
    sharp, soft = F.display(pics('ref'), m.scale), F.display(pics('blur_ref'), m.scale); g.check('motion blur changes the picture where something moves', float(np.abs(sharp - soft).max()) > 20, f'largest difference {float(np.abs(sharp - soft).max()):.0f} display values')
    d = float(np.abs(sharp[cut] - soft[cut]).mean()); e = float(np.abs(sharp[cut + 1] - soft[cut + 1]).mean()); g.check('motion blur: the frame at the cut shows the new camera only, not a way from one camera to the other', d < 1.5 * e + .3, f'against the sharp picture {d:.2f}, the frame after it {e:.2f}')
    for name, few in (('blur_gather', 'blur_few'), ('blur_ultra', 'blur_ultra_few'), ('blur_steady', 'blur_ultra_few')):
        q = runs[name]; who = 'Ultra Speed, motion blur' if 'ultra' in name else 'denoised over time, motion blur' if 'steady' in name else 'motion blur'
        g.check(f'{who}: light is shared, and starts anew at the cut', all((f['reset'], f['samples']) == ((1, GAME_SAMPLES) if k in (0, cut) else (0, ANIM_FRAMES)) for k, f in enumerate(q)), [(f['reset'], f['samples']) for f in q])
        a, b = against('cam_', name), against('cam_', few); g.check(f'{who}, a camera move: steadier than the same samples alone', a[1] < .9 * b[1] and a[0] < 1.3 * b[0], f'flicker {a[1]:.2f} against {b[1]:.2f}, error {a[0]:.2f} against {b[0]:.2f}')
        a, b = against('', name), against('', few); g.check(f'{who}, everything moves: no trail, and nothing of the view before the cut', a[0] < 2 * b[0] + .3 and a[1] < b[1] + .05 and a[2][0] < 1.5 * a[2][1] + .3, f'error {a[0]:.2f} against {b[0]:.2f}, flicker {a[1]:.2f} against {b[1]:.2f}, after the cut {a[2][0]:.2f}, first frame {a[2][1]:.2f}')
    SHINY_INDEX = 9  # flicker_scene.py
    for kind, what in (('shine', 'shiny'), ('satin', 'satin')):
        ref = [F.exr(OUT / f'{kind}_ref/frame_{k:04d}.exr') for k in range(3, 7)]; on = [next(x[n] for n in ('Object Index', 'IndexOB') if n in x).squeeze() == SHINY_INDEX for x in ref]; scale = F.Motion(OUT / f'{kind}_ref').scale
        off = lambda name: float(np.mean([np.abs(F.display(F.exr(OUT / f'{kind}_{name}/frame_{k:04d}.exr')['Combined'], scale) - F.display(x['Combined'], scale))[..., :3][o].mean() for k, x, o in zip(range(3, 7), ref, on)]))
        for name, few in (('gather', 'few'), ('ultra', 'ultra_few'), ('steady', 'ultra_few')): a, b = off(name), off(few); g.check(f"{dict(ultra='Ultra Speed', gather='shared light', steady='denoised over time')[name]}: reflections that slide over {what} things are not smeared", min(o.mean() for o in on) > .05 and [f['reset'] for f in runs[f'{kind}_' + name]] == [1, 0, 0, 0, 0, 0] and a < (max(1.25 * b, 1) if name == 'steady' else 1.1 * b), f'error on {what} things {a:.2f} against {b:.2f} of the same samples alone')
    # (1.25: another denoiser, whose own error is a tenth of a brightness step larger with nothing smeared; seen on satin: 0.75 against 0.66, and half the change from frame to frame. At most 1 step of 255, which nobody sees: the weights fine-tuned for 8 to 32 samples reach 0.90 on satin, Intel's 0.73. Both let such reflections trail a little, the fine-tuned ones about a quarter more: something for the next training)
    dev = {k: int(n) for k, n in re.findall(r'^DEVICES (\w+) (\d+)', p.stdout, re.M)}; g.check('an animation keeps one device from frame to frame', len(dev) == len(RUNS) + len(CAM) + 5 + 2 * len(SHINE) + 4 and max(dev.values()) <= 1, dev)
    # stills
    s0, s2 = (F.exr(OUT / f'still_{k}.exr')['Combined'] for k in ('FRAMES', 'GATHER')); fr = F.exr(OUT / f'frames/frame_{STILL:04d}.exr')['Combined']
    g.check('a single picture does not depend on the animation setting', np.array_equal(s0, s2) and len(stills) == 2 and all(s['samples'] == GAME_SAMPLES and s['reset'] == 1 for s in stills.values()), f'largest difference {float(np.abs(s0 - s2).max()):.2e}, {stills}')
    dv = float(np.abs(F.display(F.exr(OUT / 'still_whole.exr')['Combined'], m.scale) - F.display(fr, m.scale)).mean())
    g.check('a frame of the default animation is the single picture of that frame, every pixel with all its samples', dv < .05, f'mean difference {dv:.4f} display values')
    # what is offered, and files of older versions
    ch = json.loads(re.search(r'^CHOICES (\{.*\})$', p.stdout, re.M)[1]); od = {m[1]: json.loads(m[2]) for m in re.finditer(r'^OLD (\w+) (\{.*\})$', p.stdout, re.M)}; real = ['TEMPORAL', 'RELAX', 'REBLUR', 'BUILTIN']
    g.check('animations: Automatic, Every Frame on Its Own, Share Light Between Frames and Denoise Over Time, nothing on the real-time path', ch['animation'] == ['AUTO', 'FRAMES', 'GATHER', 'STEADY'] and 'HISTORY' in ch['refused'], ch['animation'])
    g.check('final renders offer no real-time denoiser, the viewport still offers all', ch['render'] == ['AUTO', 'NONE', 'OIDN', 'OIDN_FAST'] and ch['refused'][:4] == real and all(k in ch['viewport'] for k in real + ch['render']), f"final {ch['render']}, viewport {ch['viewport']}, refused {ch['refused']}")
    def same(name): return max(float(np.abs(F.display(F.exr(OUT / name / f'frame_{k:04d}.exr')['Combined'], m.scale) - F.display(F.exr(OUT / f'frames/frame_{k:04d}.exr')['Combined'], m.scale)).mean()) for k in (1, 2))
    o = od.get('opened', {}); dv = same('old_opened') if o else 9
    g.check('a file saved with the removed choices opens as Automatic and Auto, keeps its viewport denoiser, and renders as the default', (o.get('animation'), o.get('denoiser'), o.get('viewport')) == ('AUTO', 'AUTO', 'REBLUR') and o['frames'] == [[GAME_SAMPLES, 1]] * 2 and dv < .05, f'{o}, mean difference from the default animation {dv:.4f}')
    o = od.get('stale', {}); dv = same('old_stale') if o else 9
    g.check('a stored choice that was not converted renders as the default too', (o.get('animation'), o.get('denoiser')) == ('', '') and o['frames'] == [[GAME_SAMPLES, 1]] * 2 and dv < .05, f'{o}, mean difference from the default animation {dv:.4f}')
    w = sum(f['sync'] + f['render'] for f in h[1:cut]) / (cut - 1) / (sum(f['sync'] + f['render'] for f in runs['frames'][1:cut]) / (cut - 1)); print(f'INFO with history a frame takes {w:.2f} of the time of a frame on its own; whole test {time.time() - t0:.0f} s')
    v = json.loads(re.search(r'^VALIDATION (\[.*\])$', p.stdout, re.M)[1]); g.check('no validation errors', len(v) > 0 and not any(v), v)
    g.check('everything on the card is freed with its scene', 'leaked objects' not in p.stdout, re.findall(r'has \d+ leaked objects.*\n.{0,200}', p.stdout)[:2])
    return g.finish()


if __name__ == '__main__':
    if 'inside' in sys.argv: inside()
    else: sys.path[:0] = [str(ROOT / 'tests/lib')]; sys.exit(0 if main() else 1)
