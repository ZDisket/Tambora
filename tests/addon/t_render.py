import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import types
import math
tambora.register()


def exr(sc, name, media='OPEN_EXR', depth='32'):
    f = sc.render.image_settings
    if media == 'OPEN_EXR_MULTILAYER': f.media_type = 'MULTI_LAYER_IMAGE'
    else: f.media_type = 'IMAGE'; f.file_format = 'OPEN_EXR'
    f.color_depth = depth; sc.render.filepath = str(OUT / name); p = OUT / name; p.unlink(missing_ok=True); return p


def film(sc, W, H):
    """Expected top-down image: film coordinates of each pixel centre from Blender's own projection matrix."""
    from mathutils import Vector
    dg = bpy.context.evaluated_depsgraph_get(); P = np.array(sc.camera.calc_matrix_camera(dg, x=W, y=H, scale_x=sc.render.pixel_aspect_x, scale_y=sc.render.pixel_aspect_y)); x = (np.arange(W) + .5) / W * 2 - 1; y = (np.arange(H) + .5) / H * 2 - 1
    return np.broadcast_to((x + P[0, 2]) / P[0, 0], (H, W)), np.broadcast_to(((y + P[1, 2]) / P[1, 1])[::-1, None], (H, W))


def orientation():
    sc = reset(); camera(sc).data.shift_x = .1; bpy.ops.mesh.primitive_cube_add(); p = exr(sc, 'grad.exr'); render(write_still=True); c = read_exr(p); fx, fy = film(sc, 64, 48)
    check('EXR matches the gradient, upright', c['R'].shape == (48, 64) and np.allclose(c['R'], fx, atol=1e-5) and np.allclose(c['G'], fy, atol=1e-5) and np.allclose(c['B'], .25) and fy[0, 0] > fy[-1, 0], np.abs(c['G'] - fy).max())
    r = sc.render; r.use_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = .26, .71, .1, .55; x0, x1, y0, y1 = int(r.border_min_x * 64), int(r.border_max_x * 64), int(r.border_min_y * 48), int(r.border_max_y * 48)
    r.use_crop_to_border = True; p = exr(sc, 'crop.exr'); render(write_still=True); c = read_exr(p); e = fx[48 - y1:48 - y0, x0:x1], fy[48 - y1:48 - y0, x0:x1]
    check('border with crop', c['R'].shape == e[0].shape and np.allclose(c['R'], e[0], atol=1e-5) and np.allclose(c['G'], e[1], atol=1e-5), c['R'].shape)
    rng = np.random.default_rng(2); bad = []; r.resolution_x, r.resolution_y = 1920, 1080
    for b in [(.35, .5, .58, .7), *(tuple(np.concatenate([np.sort(rng.integers(0, 101, 2) / 100) for _ in 'xy']) + (0, .01, 0, .01)) for _ in range(40))]:
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = b
        try: render()
        except RuntimeError as e: bad.append((b, str(e)[:120]))
    check('41 borders have the size Blender expects', not bad, bad[:2]); r.resolution_x, r.resolution_y = 64, 48; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = .26, .71, .1, .55
    r.use_crop_to_border = False; p = exr(sc, 'border.exr'); render(write_still=True); c = read_exr(p); sub = c['R'][48 - y1:48 - y0, x0:x1]; out = c['B'].copy(); out[48 - y1:48 - y0, x0:x1] = 0
    check('border without crop', c['R'].shape == (48, 64) and np.allclose(sub, e[0], atol=1e-5) and not out.any(), c['R'].shape)
    # switched while an animation runs: Blender looks at the switch before every frame, but takes the region as it was at the start. A frame of the wrong size would be lost
    seen = []; sc.frame_start, sc.frame_end = 1, 6; r.filepath = str(OUT / 'crop_'); o_begin = lib().tbRenderBegin; steps = [lambda: None, lambda: setattr(r, 'use_border', False), lambda: setattr(r, 'border_max_x', .9), lambda: setattr(r, 'use_border', True), lambda: None, lambda: None]
    def begin(h, st): s = getattr(st, '_obj', st); seen.append((s.width, s.height)); return o_begin(h, st)
    def next_(*_): steps.pop(0)()
    lib().tbRenderBegin = begin; bpy.app.handlers.render_post.append(next_); err = ''
    try: render(animation=True)
    except RuntimeError as e: err = str(e)[:200]
    finally: lib().tbRenderBegin = o_begin; bpy.app.handlers.render_post.remove(next_)
    part = x1 - x0, y1 - y0; check('region switched on the way through an animation', not err and seen == [part, part, (64, 48), (64, 48), part, part], (err, seen, part)); r.use_border = False


def all_passes():
    from tambora.util import murmur3
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_cube_add(); bpy.context.object.name = 'Würfel'; vl = sc.view_layers[0]; n = [p for p in vl.bl_rna.properties.keys() if p.startswith('use_pass_') and p not in ('use_pass_grease_pencil', 'use_pass_cryptomatte_accurate')]; [setattr(vl, p, True) for p in n]
    vl.cycles.use_pass_volume_direct = vl.cycles.use_pass_shadow_catcher = vl.cycles.denoising_store_passes = vl.cycles.pass_debug_sample_count = True; vl.pass_cryptomatte_depth = 6; a = vl.aovs.add(); a.name = 'MyColor'; b = vl.aovs.add(); b.name = 'MyValue'; b.type = 'VALUE'
    from tambora import passes as Ps, binding as B
    # Large enough to span several render result strips, with a short strip at the end.
    w, h = 256, 173; sc.render.resolution_x, sc.render.resolution_y = w, h
    vl.update_render_passes(); p = exr(sc, 'passes.exr', 'OPEN_EXR_MULTILAYER'); render(write_still=True); c = read_exr(p); fx, fy = film(sc, w, h); bad = []; plan = Ps.wanted(vl); L = vl.name
    check('strips and crypto layers share readbacks', recorded().calls.count('tbReadPass') == len({q.id for q in plan}))
    check('combined pass crosses strip boundaries', np.allclose(c[f'{L}.Combined.G'], fy, atol=1e-5))
    for q in plan:
        if q.name == 'Combined': continue
        for i, ch in enumerate(q.ids):
            k = f'{L}.{q.name}.{ch}'
            if k not in c: bad.append(k + ' missing'); continue
            if not np.allclose(c[k], q.id + fx + (q.offset + i) / 100, atol=2e-3): bad.append((k, float(c[k][0, 0]), float(q.id + fx[0, 0] + (q.offset + i) / 100)))
    check('every pass lands in the right layer and channel', not bad and len(plan) > 35, bad[:6] or f'{len(plan)} passes, {len(c)} channels'); check('AOV count and mask', recorded().settings['aovCount'] == 2)
    import OpenEXR
    with OpenEXR.File(str(p)) as f: h = {}; [h.update(x.header) for x in f.parts]
    m = {k: v for k, v in h.items() if str(k).startswith('cryptomatte/')}; man = [v for k, v in m.items() if k.endswith('manifest') and 'W' in str(v)]
    check('cryptomatte metadata', len(m) == 12 and man and f'{murmur3("Würfel"):08x}' in man[0], list(m.items())[:2])


def layers_and_film():
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_cube_add(); cube = bpy.context.object; col = bpy.data.collections.new('Only B'); sc.collection.children.link(col); col.objects.link(bpy.data.objects.new('B only', cube.data)); vb = sc.view_layers.new('B'); va = sc.view_layers[0]; va.layer_collection.children['Only B'].exclude = True
    ho = bpy.data.collections.new('Hold'); sc.collection.children.link(ho); ho.objects.link(bpy.data.objects.new('Masked', cube.data)); vb.layer_collection.children['Hold'].holdout = True; va.layer_collection.children['Hold'].indirect_only = True; mat = bpy.data.materials.new('Override'); vb.material_override = mat; mat.pass_index = 5
    sc.render.film_transparent = True; sc.cycles.film_transparent_glass = True; p = exr(sc, 'layers.exr', 'OPEN_EXR_MULTILAYER'); seen = []; f = lib(); orig = f.tbInstances
    def spy(*a): r = orig(*a); s = recorded(); seen.append((sorted(set(s.instances['cryptoObject'].tolist())), s.instances.copy(), s.table.copy(), s.materials)); return r
    f.tbInstances = spy; render(write_still=True); f.tbInstances = orig; c = read_exr(p); from tambora.util import murmur3 as h
    check('two view layers rendered', len(seen) == 2 and all(any(k.startswith(l + '.') for k in c) for l in (va.name, 'B')), list(c)[:4]); A, B_ = seen; g = lambda t, n: t[1][t[1]['cryptoObject'] == h(n)][0]
    check('excluded collection, holdout, indirect only per layer', h('B only') not in A[0] and h('B only') in B_[0] and g(B_, 'Masked')['flags'] & 2 and not g(A, 'Masked')['flags'] & 2 and not g(A, 'Masked')['mask'] & 1 and g(B_, 'Masked')['mask'] & 1)
    check('material override', B_[3][int(B_[2][g(B_, 'B only')['materialOffset']])]['passIndex'] == 5); check('film flags', recorded().settings['flags'] & (1 | 64 | 1024) == 1025 and recorded().settings['glassShadows'] == 1) # tinted is the default


def settings():
    sc = reset(); camera(sc); t = sc.tambora; c = sc.cycles; t.samples = 0; c.samples = 33; c.max_bounces, c.diffuse_bounces, c.transparent_max_bounces, c.sample_clamp_indirect, c.film_exposure, c.blur_glossy = 9, 3, 21, 7.5, 1.5, .25; c.use_adaptive_sampling = False; c.caustics_refractive = False; c.seed = 4; render(); s = recorded().settings
    check('Cycles settings are the defaults', (s['samples'], s['maxBounces'], s['diffuseBounces'], s['transparentBounces'], s['clampIndirect'], s['exposure'], s['filterGlossy'], s['noiseThreshold'], s['seed'], s['tier']) == (33, 9, 3, 21, 7.5, 1.5, .25, 0, 4, 3) and s['flags'] & 4 == 0 and s['denoiser'] == 0xffffffff, s)
    c.use_adaptive_sampling = True; c.adaptive_threshold = .05; c.adaptive_min_samples = 24; c.denoising_quality = 'BALANCED'; c.use_denoising = True; render(); s = recorded().settings; check('noise threshold, minimum samples and denoiser quality', abs(s['noiseThreshold'] - .05) < 1e-6 and (s['minSamples'], s['denoiser']) == (24, 3), s)
    c.use_denoising = False; render(); check('denoising off', recorded().settings['denoiser'] == 0); c.use_denoising = True
    # the fast budget, an option: denoised whatever Cycles says, stopped by the noise that is left after denoising, the Cycles count as upper limit
    c.use_denoising = c.use_adaptive_sampling = False; c.denoising_quality = 'HIGH'; d = t.bl_rna.properties['budget'].default; t.budget = 'FAST'; render(); s = recorded().settings
    check('fast budget is an option (the default takes what Cycles asks): denoiser on, own noise level, Cycles samples as limit', d == 'CYCLES' and (s['samples'], s['denoiser'], s['minSamples'], s['noiseAfterDenoising'], s['samplesOverMean']) == (33, 0xffffffff, 16, 1, 3) and abs(s['noiseThreshold'] - t.budget_noise) < 1e-6, (d, s))
    t.denoiser = 'NONE'; render(); s = recorded().settings; check('fast budget without a denoiser renders as Cycles asks', (s['samples'], s['denoiser'], s['noiseThreshold'], s['noiseAfterDenoising'], s['samplesOverMean']) == (33, 0, 0, 0, 0), s)
    t.denoiser = 'AUTO'; t.tier = 'FULL'; t.early_stop = False; render(); s = recorded().settings; check('fast budget is about the path traced tier only', s['noiseAfterDenoising'] == 0, s)
    noise = lambda: (render(), [recorded().settings[k] for k in ('samples', 'noiseThreshold', 'minSamples', 'noiseAfterDenoising')])[1]; t.early_stop = True; x = noise(); t.budget = 'CYCLES'; y = noise(); t.budget = 'FAST'  # the tier's own early stop
    check('nor does it change how Quality stops clean pixels', x == y, (x, y))
    was = t.samples, t.denoiser; t.samples = 128; t.denoiser = 'NONE'; x = noise(); t.early_stop = False; y = noise(); t.early_stop = True; t.samples = 16; z = noise(); t.samples, t.denoiser = was
    check('without a denoiser the samples go where the noise is: the noise of 128, at most 256; not with 16, nor with the setting off', x == [256, 1., 128, 4] and y[0] == 128 and y[3] == 0 and z[0] == 16 and z[3] == 0, (x, y, z))
    from tambora.properties import build
    t.tier = 'PATH_PREVIEW'
    preview = build(sc, bpy.context.view_layer, 64, 48)
    t.tier = t.preview_tier = 'ACCUMULATE'
    viewport = build(sc, bpy.context.view_layer, 64, 48, viewport=True)
    icon = build(sc, bpy.context.view_layer, 64, 48, icon=True)
    check('Fast leaves Path Preview, viewport and icon budgets alone', all(not x.noiseAfterDenoising and not x.samplesOverMean for x in (preview, viewport, icon)))
    t.budget = 'CYCLES'; c.use_denoising = c.use_adaptive_sampling = True
    t.use_cycles_settings = False; t.samples = 5; t.max_bounces = 2; t.tier = 'HYBRID'; t.shadows = 'MAPS'; t.denoiser = 'OIDN'; render(); s = recorded().settings; check('own settings', (s['samples'], s['maxBounces'], s['tier'], s['shadows'], s['denoiser'], s['ao']) == (5, 2, 1, 1, 2, 0xffffffff)); c.samples = 4096


def errors_and_cancel():
    from tambora import fake_lib, engine, context
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_cube_add(); f = lib(); n0 = len(f.scenes); msgs = []
    for fn, code in (('tbMesh', 2), ('tbRenderSamples', 3), ('tbCreate', 4)):
        context.drop(); f.fail[fn] = fake_lib.Bad('injected', code)
        try: bpy.ops.render.render(); msgs.append(None)
        except RuntimeError as e: msgs.append(str(e))
        f.fail.clear()
    check('library errors are reported in words', all(msgs) and 'memory' in msgs[0] and 'device lost' in msgs[1] and 'Vulkan' in msgs[2], msgs); check('broken contexts are destroyed', len(f.scenes) <= n0, len(f.scenes))
    f.fail['tbMesh'] = fake_lib.Bad('injected', 1); bpy.ops.render.render(); f.fail.clear(); check('a refused mesh is left out with a warning', engine.last['warnings'] == 1 and engine.last['instances'] == 0, engine.last)
    sc.camera = None
    try: bpy.ops.render.render(); m = ''
    except RuntimeError as e: m = str(e)
    check('missing camera', 'camera' in m, m); camera(sc); context.drop(); st = render(); check('renders again after errors', st['instances'] == 1)
    from tambora import properties; report = properties.unsupported; said = []  # what a render reports about its settings
    def listen(scene, layer, warn): report(scene, layer, warn); said.append(any('Fast GI' in m for m in warn.items))
    properties.unsupported = listen; sc.tambora.tier = 'FULL'; sc.cycles.use_fast_gi = True
    for m in ('REPLACE', 'ADD'): sc.cycles.fast_gi_method = m; render()
    sc.cycles.use_fast_gi = False; render(); properties.unsupported = report; sc.tambora.tier = 'ACCUMULATE'; check('Fast GI in Replace mode is reported as ignored, Add is not', said == [True, False, False], said)
    # what the library says about a render reaches the user in its own words, apart from what is not supported
    said_, notes_, heard, note = engine.messages, context.Context.notes, [], 'The processor denoised the picture (test)'
    engine.messages = lambda new, notes: heard.extend(said_(new, notes)) or []; context.Context.notes = lambda self: [note]; render(); engine.messages, context.Context.notes = said_, notes_
    check('a note of the library is shown as it is', note in heard, heard); check('what is not supported is counted without the notes', said_(['a', note, 'b'], {note}) == [note, '2 unsupported: a; b'] and said_([], set()) == [])
    o_ = f.tbReadPass; sc.view_layers[0].use_pass_z = sc.view_layers[0].use_pass_normal = True; f.tbReadPass = lambda h, p, ch, out: 5 if getattr(p, 'value', p) == 1 else o_(h, p, ch, out); p = exr(sc, 'missing_pass.exr', 'OPEN_EXR_MULTILAYER'); st = render(write_still=True); f.tbReadPass = o_; im = read_exr(p); g = lambda n: next(v for k, v in im.items() if n in k); check('a pass the library lacks stays empty, the picture survives', (g('Depth') == 1e10).all() and g('Combined.B').any() and g('Normal').any(), {k: float(v.max()) for k, v in im.items()})
    n = [0]; keep = engine.stop_requested
    # it can be stopped at any time: Blender's window may stand still until it ends
    bpy.ops.mesh.primitive_monkey_add(); [add(sc, f'Late{i}', bpy.context.object.data.copy(), (i, 3, 0)) for i in range(20)]; steps = []; o_read = engine.Exporter.steps
    def counted(self, *a, **k):
        for x in o_read(self, *a, **k): steps.append(x); yield x
    engine.Exporter.steps = counted; context.drop(); render(); whole = len(steps); full = engine.last['meshes']
    for at in (1, whole // 2, whole * 3 // 4):  # how many turns there are depends on how long the workers take
        context.drop(); steps.clear(); engine.stop_requested = lambda self: len(steps) >= at; f.tbRenderBegin, began, o_begin = (lambda *a: (began.append(1), o_begin(*a))[1]), [], f.tbRenderBegin
        try: st = render()
        finally: engine.stop_requested = keep; f.tbRenderBegin = o_begin
        check(f'stopped while it reads the scene, step {at} of {whole}', st['cancelled'] and not st['samples'] and len(steps) == at and not began, (st, len(steps), len(began)))
        st = render(); check('the next render is complete', st['meshes'] == full and not st['cancelled'], (st['meshes'], full))
    o_plan = f.tbPrepareView; left = [9]
    def busy(h, d, n): r = o_plan(h, d, n); left[0] -= 1; n._obj.value = max(left[0], 0); return r
    f.tbPrepareView = busy
    try: st = render(); check('a render waits for its shaders', left[0] <= 0 and not st['cancelled'] and st['meshes'] == full, (left, st['cancelled'])); left[0] = 1 << 30; t = time.time(); engine.stop_requested = lambda self: time.time() - t > 1; st = render(); check('stopped while the shaders compile', st['cancelled'] and not st['samples'] and time.time() - t < 3, (st, time.time() - t))
    finally: engine.stop_requested = keep; f.tbPrepareView = o_plan; engine.Exporter.steps = o_read
    st = render(); check('the render after that is complete', st['meshes'] == full and not st['cancelled'], st['meshes'])
    def stop(self): n[0] += recorded().state != 'done' and recorded().samples > 0; return n[0] > 2
    engine.stop_requested = stop; sc.tambora.samples = 1000
    try: st = render()
    finally: engine.stop_requested = keep
    check('cancel stops early and keeps the partial image', st['cancelled'] and 0 < st['samples'] < 1000, st['samples'])


def animation():
    from tambora import context
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_uv_sphere_add(); wave = bpy.context.object; wave.modifiers.new('w', 'WAVE'); [add(sc, f'Static{i}', bpy.data.meshes.new_from_object(wave), (i, 0, 0)) for i in range(5)]; bpy.ops.mesh.primitive_cube_add(); mv = bpy.context.object; mv.name = 'Mover'; mv.keyframe_insert('location', frame=1); mv.location.x = 10; mv.keyframe_insert('location', frame=11); [setattr(k, 'interpolation', 'LINEAR') for fc in curves(mv) for k in fc.keyframe_points]
    m = bpy.data.materials.new('Anim'); m.node_tree.nodes[0].inputs[0]; mv.data.materials.append(m); sc.frame_start, sc.frame_end = 1, 4; f = lib(); log = []; orig = f.tbRenderEnd
    def spy(h): s = recorded_ctx(h); log.append((s.calls.count('tbMesh'), s.calls.count('tbMaterial'), s.instances[by_name(s, 'Mover')[0]]['matrix'][3], s.instances[by_name(s, 'Mover')[0]]['matrixPrev'][3], id(s))); s.calls.clear(); return orig(h)
    f.tbRenderEnd = spy; sc.render.filepath = str(OUT / 'anim_'); n0 = len(f.scenes)
    for persistent in (False, True):
        log.clear(); context.drop(); sc.render.use_persistent_data = persistent; render(animation=True); check(f'animation, persistent data {persistent}: only changes are uploaded', [l[0] for l in log] == [7, 1, 1, 1] and [l[1] for l in log][1:] == [0, 0, 0] and len({l[4] for l in log}) == 1, log)
        check(f'animation, persistent data {persistent}: positions', np.allclose([l[2] for l in log], [0, 1, 2, 3], atol=1e-4), [float(l[2]) for l in log])
    f.tbRenderEnd = orig; sc.render.use_persistent_data = False; context.drop(); check('memory is returned after the job', len(f.scenes) == 0, len(f.scenes))
    sc.tambora.reuse_assets = False; render()
    idle = list(f.scenes)
    render()
    check('ordinary F12 reuses just the idle device', len(idle) == 1 and list(f.scenes) == idle
          and all(not s.meshes and not s.images and not s.materials and s.settings is None for s in f.scenes.values()), idle)
    sc.tambora.reuse_assets = True; render()
    check('with kept assets: the same device, the meshes of this scene and nothing else', list(f.scenes) == idle
          and all(len(s.meshes) == len(f.last.meshes) and not s.images and not s.materials and s.settings is None for s in f.scenes.values()), idle)
    render(animation=True); check('animation frees its context without persistent data', len(f.scenes) == 0, len(f.scenes))


def fast_animation():
    """The Fast Animation button: what it renders with, and that the scene has its own settings again afterwards."""
    from tambora import context, preview
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_cube_add(); t = sc.tambora; r = sc.render; f = lib(); seen = []; orig = f.tbRenderEnd; D = OUT / 'fast'; D.mkdir(exist_ok=True); [q.unlink() for q in D.glob('*')]
    r.image_settings.media_type = 'IMAGE'; r.image_settings.file_format = 'PNG'; r.filepath = str(D / 'f_'); sc.frame_start, sc.frame_end = 1, 3; r.use_motion_blur = True; r.use_persistent_data = False; t.tier, t.animation, t.denoiser, t.samples = 'FULL', 'FRAMES', 'NONE', 77
    mine = lambda: (t.tier, t.animation, t.denoiser, t.samples, r.use_persistent_data, r.use_motion_blur, r.filepath, r.image_settings.file_format); was = mine()
    def spy(h): c = recorded_ctx(h); s = c.settings; seen.append((int(s['tier']), int(s['denoiser']), int(c.done), int(s['samples']), r.use_persistent_data, r.use_motion_blur, preview.running(sc))); return orig(h)
    f.tbRenderEnd = spy
    try: res = bpy.ops.tambora.fast_animation()
    finally: f.tbRenderEnd = orig
    check('Fast Animation: Ultra Speed over time, 8 samples and up to 32, persistent data, motion blur as set', res == {'FINISHED'} and seen == [(1, 12, 32, 32, True, True, False), (1, 12, 8, 32, True, True, False), (1, 12, 8, 32, True, True, False)], (res, seen))
    check('Fast Animation: pictures where the scene puts them, settings as before', sorted(q.name for q in D.glob('*')) == ['f_0001.png', 'f_0002.png', 'f_0003.png'] and mine() == was and preview.job is None, (sorted(q.name for q in D.glob('*')), was, mine()))
    funcs = bpy.types.TOPBAR_MT_render.draw._draw_funcs; row = []
    class Layout:
        def operator(self, name, text='', icon='NONE', **k): row.append(text or name); return types.SimpleNamespace()
        def __getattr__(self, name): return lambda *a, **k: self
    funcs[0](types.SimpleNamespace(layout=Layout()), types.SimpleNamespace(engine='TAMBORA', scene=sc, sequencer_scene=None, strips=())); a = list(row); row.clear()
    funcs[0](types.SimpleNamespace(layout=Layout()), types.SimpleNamespace(engine='CYCLES', scene=sc, sequencer_scene=None, strips=()))
    check('Render menu: Fast Animation right below Render Animation, and only with Tambora', a[:3] == ['Render Image', 'Render Animation', 'tambora.fast_animation'] and a.count('tambora.fast_animation') == 1 and 'tambora.fast_animation' not in row and row[:2] == a[:2], (a, row))


def same_places():
    """The library knows an instance by its place in the list: one that comes or goes in the middle must not move the others."""
    sc = reset(); camera(sc); cubes = []; f = lib(); seen = []; orig = f.tbRenderEnd
    for k in range(6): bpy.ops.mesh.primitive_cube_add(location=(3 * k, 0, 0)); o = bpy.context.object; o.name = f'Cube{k}'; cubes.append(o)
    for fr, hide in ((1, True), (2, False), (3, False), (4, True)): cubes[2].hide_render = hide; cubes[2].keyframe_insert('hide_render', frame=fr)
    def spy(h): i = recorded_ctx(h).instances; seen.append(([round(float(x) / 3) for x in i['objLoc'][:, 0]], bool((i['matrix'] == i['matrixPrev']).all()))); return orig(h)
    sc.frame_start, sc.frame_end = 1, 4; sc.tambora.tier = 'ULTRA'; sc.render.filepath = str(OUT / 'places_'); f.tbRenderEnd = spy
    try: render(animation=True)
    finally: f.tbRenderEnd = orig
    p = [q for q, _ in seen]; check('objects that stay keep their place in the list where another comes and goes', len(p) == 4 and p[0] == p[3] and p[1] == p[2] == p[0] + [2] and all(k for _, k in seen), seen)


def over_time():
    """Which way of rendering an animation takes, and that Denoise Over Time never leaves its few samples to a denoiser that needs more."""
    from tambora import context
    sc = reset(); cam = camera(sc); cam = sc.camera; bpy.ops.mesh.primitive_cube_add(); cube = bpy.context.object; t = sc.tambora; t.samples = 0; sc.frame_start, sc.frame_end = 1, 2; sc.render.filepath = str(OUT / 'over_'); f = lib(); seen = []; sharpness = [0]; orig = f.tbRenderEnd
    def spy(h): c = recorded_ctx(h); sharpness[:] = [c.settings['upscaleSharpness']]; seen.append((int(c.settings['denoiser']), int(c.done))); return orig(h)
    f.tbRenderEnd = spy
    def go(tier, animation='AUTO', denoiser='AUTO'): t.tier, t.animation, t.denoiser = tier, animation, denoiser; seen.clear(); render(animation=True); return list(seen)
    try:
        lamp = add(sc, 'Marked', bpy.data.lights.new('Marked', 'POINT'), (0, 0, 5)); lamp.is_shadow_catcher = True  # as the lamp of Blender's startup scene: no reason to fall back
        x = go('ULTRA'); check('Ultra Speed, Automatic: denoised over time with 8 samples, 32 in the first frame', x == [(12, 32), (12, 8)], x)
        f.changed = True; x = go('ULTRA'); f.changed = False; check('where the picture changes, the library may take up to 32', x == [(12, 32), (12, 32)], x)
        t.samples = 16; x = go('ULTRA'); t.samples = 48; y = go('ULTRA'); t.samples = 0; check('Samples set by hand: that many, and up to 32 where more are needed', x == [(12, 32), (12, 16)] and y == [(12, 48)] * 2, (x, y))
        x = go('ULTRA', 'GATHER'); check('Ultra Speed, shared light when asked for: 64 samples', x == [(8, 64)] * 2, x)
        x = go('ULTRA', denoiser='OIDN'); check('Ultra Speed, Automatic, with Open Image Denoise chosen by hand: shared light', x == [(8, 64)] * 2, x)
        x = go('HYBRID'), go('FULL'); check('Speed and Quality, Automatic: every frame on its own', [[v[1] for v in y] for y in x] == [[8, 8], [32, 32]] and all(v[0] in (2, 3) for y in x for v in y), x)
        sharp = lambda *k: (go(*k), round(float(sharpness[0]), 3))[1]; t.animation_sharpness = .3; x = sharp('ULTRA'), sharp('ULTRA', 'GATHER'), sharp('FULL'); t.property_unset('animation_sharpness'); check('Sharpening reaches the library where it denoises over time, and nowhere else', x == (.3, 0, 0) and abs(sharp('ULTRA') - .6) < 1e-3, x)
        x = go('HYBRID', 'STEADY'); check('Speed, denoised over time when asked for', x == [(12, 32), (12, 8)], x)
        cube.is_shadow_catcher = True; x = go('ULTRA'); check('a shadow catcher: shared light with 64 samples', x == [(8, 64)] * 2, x); cube.is_shadow_catcher = False
        cam.data.type = 'PANO'; x = go('ULTRA'); check('a panorama: 64 samples', x == [(8, 64)] * 2, x); cam.data.type = 'PERSP'
        f.oidn3 = 0; context.drop(); x = go('ULTRA'), go('HYBRID', 'STEADY'); check('without Open Image Denoise 3: shared light, Ultra Speed with 64 samples', x == ([(8, 64)] * 2, [(8, 32), (8, 8)]), x)
    finally: f.tbRenderEnd = orig; f.oidn3 = 2; context.drop()


def recorded_ctx(h): return lib().scenes[getattr(h, 'value', h)]

def curves(ob):
    a = ob.animation_data.action
    if hasattr(a, 'fcurves'): return list(a.fcurves)
    return [fc for l in a.layers for s in l.strips for b in s.channelbags for fc in b.fcurves]


def motion_blur():
    sc = reset(); c = camera(sc); bpy.ops.mesh.primitive_cube_add(); mv = bpy.context.object; mv.name = 'Mover'; [(setattr(mv.location, 'x', x), mv.keyframe_insert('location', frame=f)) for x, f in ((0, 1), (20, 21))]; [(setattr(c.location, 'z', x), c.keyframe_insert('location', frame=f)) for x, f in ((0, 1), (20, 21))]
    [setattr(k, 'interpolation', 'LINEAR') for o in (mv, c) for fc in curves(o) for k in fc.keyframe_points]
    bpy.ops.mesh.primitive_uv_sphere_add(); s0 = bpy.context.object; s0.name = 'Key'; s0.shape_key_add(name='Basis'); k = s0.shape_key_add(name='K'); [setattr(p, 'co', p.co * 2) for p in k.data]; k.value = 0; k.keyframe_insert('value', frame=1); k.value = 1; k.keyframe_insert('value', frame=21); sk = s0.data.shape_keys
    a = sk.animation_data.action; fcs = list(a.fcurves) if hasattr(a, 'fcurves') else [fc for l in a.layers for s in l.strips for b in s.channelbags for fc in b.fcurves]; [setattr(q, 'interpolation', 'LINEAR') for fc in fcs for q in fc.keyframe_points]
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 8)); bpy.context.object.name = 'Still'; bpy.ops.mesh.primitive_cube_add(); off = bpy.context.object; off.name = 'Opt out'; off.parent = mv; off.cycles.use_motion_blur = False
    r = sc.render; r.use_motion_blur = True; r.motion_blur_shutter = .5; sc.frame_set(5); res = {}
    for pos in ('START', 'CENTER', 'END'):
        r.motion_blur_position = pos; st = render(); s = recorded(); i = s.instances[by_name(s, 'Mover')[0]]; kk = s.meshes[int(s.instances[by_name(s, 'Key')[0]]['mesh'])]; o = s.instances[by_name(s, 'Opt out')[0]]; e = {'START': 4, 'CENTER': 3.75, 'END': 3.5}[pos]; R = lambda p: np.linalg.norm(p.reshape(-1, 3), axis=1).max()
        ok = abs(i['matrix'][3] - e) < 1e-3 and abs(i['matrixNext'][3] - e - .5) < 1e-3 and abs(s.camera['matrix'][11] - e) < 1e-3 and abs(s.camera['matrixNext'][11] - e - .5) < 1e-3 and kk['next'] is not None and abs(R(kk['pos']) - (1 + e / 20)) < 1e-3 and abs(R(kk['next']) - (1 + (e + .5) / 20)) < 1e-3 and o['matrix'][3] == o['matrixNext'][3]
        check(f'motion blur {pos}', ok and s.settings['flags'] & 128, (float(i['matrix'][3]), float(i['matrixNext'][3]), float(R(kk['pos'])), float(R(kk['next'])) if kk['next'] is not None else None))
    still = s.meshes[int(s.instances[by_name(s, 'Still')[0]]['mesh'])]; check('static meshes carry no motion', still['next'] is None); check('frame restored', sc.frame_current == 5)
    l = add(sc, 'MovingLamp', bpy.data.lights.new('ml', 'POINT')); l.data.energy = 77; [(setattr(l.location, 'x', float(f)), l.keyframe_insert('location', frame=f)) for f in (1, 9)]; r.use_motion_blur = True; render(); at = [x for x in recorded().lights if abs(x['power'] - 77) < 1e-3]; check('a moving lamp keeps the pose of the current frame (Cycles does not blur lamps)', len(at) == 1 and abs(at[0]['matrix'][3] - sc.evaluated_get(bpy.context.evaluated_depsgraph_get()).frame_current) < 1.2 and abs(at[0]['matrix'][3] - bpy.data.objects['MovingLamp'].matrix_world[0][3]) < 1e-4, at and at[0]['matrix'][3])
    r.use_motion_blur = False; sc.view_layers[0].use_pass_vector = True; render(); s = recorded(); i = s.instances[by_name(s, 'Mover')[0]]; check('vector pass exports the previous and the next frame', abs(i['matrix'][3] - 4) < 1e-3 and abs(i['matrixPrev'][3] - 3) < 1e-3 and abs(i['matrixNext'][3] - 5) < 1e-3 and not s.settings['flags'] & 128 and abs(s.camera['matrixPrev'][11] - 3) < 1e-3, (i['matrix'][3], i['matrixPrev'][3]))


def camera_sequence():
    from mathutils import Matrix
    from tambora.sequence import CameraSequence
    sc = reset()
    camera(sc)
    bpy.ops.mesh.primitive_cube_add()
    sc.tambora.tier = 'PATH_PREVIEW'
    sc.tambora.samples = 0
    sc.render.use_persistent_data = True
    with CameraSequence() as seq:
        s = recorded()
        check('automatic preview settings', s.settings['tier'] == 3 and s.settings['denoiser'] == 7
              and s.samples == 4 and s.settings['noiseThreshold'] == 0)
        origin = seq.matrix_world
        meshes, instances = s.meshes, s.instances
        frame = seq.render(origin)
        check('sequence starts with fresh history and linear RGBA', s.settings['resetHistory'] == 1
              and frame.shape == (48, 64, 4) and frame.dtype == np.float32)
        first_seed = s.settings['seed']
        moved = Matrix.Translation((.5, 0, 0)) @ origin
        second = seq.render(moved)
        check('sequence reuses geometry and updates previous camera', s is recorded() and s.meshes is meshes
              and s.instances is instances and abs(s.camera['matrix'][3] - .5) < 1e-5
              and abs(s.camera['matrixPrev'][3]) < 1e-5)
        check('sequence advances sampling without overwriting earlier frames', s.settings['resetHistory'] == 0
              and s.settings['frameIndex'] == 1 and s.settings['seed'] != first_seed
              and not np.shares_memory(frame, second))
        seq.render(origin, cut=True)
        check('cut resets history', s.settings['resetHistory'] == 1)
    try:
        seq.render(origin)
    except RuntimeError:
        check('closed sequence releases session', seq._session is None)
    else:
        check('closed sequence releases session', False)
    sc.tambora.tier = 'ACCUMULATE'
    sc.tambora.samples = 2
    render()
    check('Blender render after sequence obtains a fresh scene', recorded() is not s and recorded().samples == 2)


run(orientation, all_passes, layers_and_film, settings, errors_and_cancel, animation, over_time, fast_animation, same_places, motion_blur, camera_sequence)
