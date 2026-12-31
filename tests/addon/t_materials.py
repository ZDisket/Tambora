"""Materials end to end against Cycles: real exporter, compiler, library. One tile per feature, every scene rendered by both engines.
Run by `python tests/test_addon.py materials [images attributes rays surfaces]`, which also draws tests/results/materials/ (left half of every pair Cycles, right half Tambora)."""
import sys, os, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import OpenImageIO as oiio
from mathutils import Matrix, Euler
tambora.register(); D = OUT / 'mat'; D.mkdir(exist_ok=True); PX = 56
SRGB8 = .005, .045  # 8-bit sRGB pictures: Cycles blends neighbouring texels before it makes the colours linear, a graphics card after. Checked against both sums: each engine is within .003 of its own, the two are .022 apart at hard edges
which = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['images', 'attributes', 'rays', 'surfaces']


class Sheet:
    """Square tiles in front of an orthographic camera."""
    def __init__(self, name, cols):
        self.name, self.cols, self.n = name, cols, 0; self.sc = sc = reset(); sc.view_settings.view_transform = 'Standard'; w = bpy.data.worlds.new('W'); sc.world = w; self.bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); self.bg.inputs[0].default_value = (0, 0, 0, 1); self.labels, self.tol = [], []
    def at(self): return (self.n % self.cols + .5, -(self.n // self.cols) - .5, 0)
    def tile(self, label, ob, tol=(.01, .02)):
        """tol: allowed mean and 98th percentile of the difference inside the tile, on values in 0..1, relative above 1."""
        ob.location = self.at(); self.labels.append(label); self.tol.append(tol); self.n += 1; return ob
    def render(self, samples, block=1):
        sc = self.sc; r = sc.render; rows = -(-self.n // self.cols); cam = camera(sc, (self.cols / 2, -rows / 2, 10), (0, 0, 0)); cam.data.type = 'ORTHO'; cam.data.ortho_scale = max(self.cols, rows); r.resolution_x, r.resolution_y = self.cols * PX, rows * PX
        r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '32'; c = sc.cycles; c.samples = samples; c.use_denoising = c.use_adaptive_sampling = False; sc.tambora.samples = samples; sc.tambora.validation = sc.tambora.use_persistent_gpu = True; c.sample_clamp_indirect = 0; c.pixel_filter_type = 'BOX'  # the same for both engines: this compares materials, not filters
        out = []
        for e in ('CYCLES', 'TAMBORA'):
            r.engine = e; r.filepath = str(D / f'{self.name}_{e}.exr'); t = time.time(); bpy.ops.render.render(write_still=True); print(f'INFO\t{self.name} {e} {time.time() - t:.1f} s')
            p = read_exr(D / f'{self.name}_{e}.exr'); out.append(np.stack([p[k] for k in 'RGB'], -1))
        from tambora import engine, context; a, b = out; i = engine.last; print('INFO\t', {k: v for k, v in i.items() if isinstance(v, (int, float, str, list))}); check(f'{self.name}: finite', np.isfinite(b).all()); np.savez(D / f'{self.name}.npz', cycles=a, tambora=b, labels=self.labels, cols=self.cols, px=PX)
        errs = [s.ctx.info().validationErrors for s in context._pool.values()]; check(f'{self.name}: no validation errors', len(errs) > 0 and not any(errs), errs)
        for k, (l, (tm, tp)) in enumerate(zip(self.labels, self.tol)):
            y, x = k // self.cols * PX, k % self.cols * PX; m = 5; A, B_ = (v[y + m:y + PX - m, x + m:x + PX - m] for v in (a, b))
            if block > 1: q = (PX - 2 * m) // block; A, B_ = (v[:q * block, :q * block].reshape(q, block, q, block, 3).mean((1, 3)) for v in (A, B_))
            A, B_ = np.clip(A, 0, 4), np.clip(B_, 0, 4); d = np.abs(A - B_) / np.maximum(A, 1); check(f'{self.name}: {l}', d.mean() <= tm and np.percentile(d, 98) <= tp and (A.max() > 0) == (B_.max() > 0), f'mean {d.mean():.4f} p98 {np.percentile(d, 98):.4f} cycles {np.round(A.mean((0, 1)), 3).tolist()} tambora {np.round(B_.mean((0, 1)), 3).tolist()}')
        return a, b


def mesh(n=1, height=0., smooth=True, size=.94, uv=lambda x, y: (x, y)):
    """Square grid of n x n quads with waves, UV 0..1."""
    q = np.linspace(0, 1, n + 1); P = [((x - .5) * size, (y - .5) * size, height * math.sin(9 * x + 1) * math.cos(7 * y)) for y in q for x in q]; me = bpy.data.meshes.new('m'); me.from_pydata(P, [], [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)])
    u = me.uv_layers.new(name='UVMap'); u.uv.foreach_set('vector', np.array([uv(P[l.vertex_index][0] / size + .5, P[l.vertex_index][1] / size + .5) for l in me.loops], np.float32).ravel())
    if smooth: me.shade_smooth()
    return me


class Mat:
    def __init__(self, me=None, name='M'):
        self.m = bpy.data.materials.new(name); self.t = self.m.node_tree; self.t.nodes.clear(); self.out = self.t.nodes.new('ShaderNodeOutputMaterial')
        if me is not None: me.materials.append(self.m)
    def add(self, k, inputs={}, **kw):
        n = self.t.nodes.new(k)
        for a, v in kw.items(): setattr(n, a, v)
        for a, v in inputs.items():
            if isinstance(v, bpy.types.NodeSocket): self.t.links.new(v, n.inputs[a])
            else: n.inputs[a].default_value = v
        return n
    def surface(self, s): self.t.links.new(s, self.out.inputs[0]); return self.m
    def emit(self, s): return self.surface(self.add('ShaderNodeEmission', {'Color': s}).outputs[0])
    def emit_vector(self, s):
        """-1..1 -> 0..1"""
        return self.emit(self.add('ShaderNodeVectorMath', {0: self.add('ShaderNodeVectorMath', {0: s, 1: (.5,) * 3}, operation='MULTIPLY').outputs[0], 1: (.5,) * 3}, operation='ADD').outputs[0])


def picture(w=64, h=64):
    """Asymmetric test picture: gradients, a bright L in the lower left, soft alpha. Top row first."""
    y, x = np.mgrid[:h, :w] / (h - 1); a = np.clip(1.2 - 1.3 * np.hypot(x - .5, y - .5) * 1.6, .1, 1); p = np.stack([.15 + .8 * x, .9 - .7 * y, .3 + .5 * np.sin(x * 9) ** 2, a], -1); L = (x < .35) & (y > .6) & ((x < .15) | (y > .85)); p[L, :3] = (1, .9, .1); return p.astype(np.float32)

def files():
    p = picture(); R = {}
    def w(n, a, t, srgb=True): s = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], t); s.attribute('oiio:UnassociatedAlpha', 1); o = oiio.ImageBuf(s); o.set_pixels(oiio.ROI(0, a.shape[1], 0, a.shape[0], 0, 1, 0, a.shape[2]), a); assert o.write(str(D / n)); return str(D / n)
    R['png8'] = w('p8.png', p, 'uint8'); R['png16'] = w('p16.png', p, 'uint16'); R['exr'] = w('h.exr', p * np.array([2, 1, 1, 1], np.float32), 'half')
    for k, t in enumerate(((.9, .2, .1), (.1, .8, .2), (.2, .3, .9), (.9, .8, .1))): q = p.copy(); q[..., :3] = q[..., :3] * .4 + np.array(t, np.float32) * .6; q[..., 3] = 1; w(f'u.{(1001, 1002, 1011, 1012)[k]}.png', q[..., :3], 'uint8')
    return R


def images():
    S = Sheet('images', 8); R = files(); L = bpy.data.images.load; g = picture()[::-1]
    S.sc.tambora.texture_bias = -4  # colour handling, not filtering: Cycles has no mip levels. Until change 63 a camera looking straight at the tiles switched them off by a fault
    def im(kind):
        if kind in ('gen8', 'genf'): i = bpy.data.images.new(kind, 64, 64, alpha=True, float_buffer=kind == 'genf'); i.pixels.foreach_set(g.ravel()); i.update(); return i
        i = L(R['png8' if kind in ('agx', 'data') else 'png16' if kind == 'data16' else kind], check_existing=False)
        if kind == 'agx': i.colorspace_settings.name = 'AgX Base sRGB'
        if kind.startswith('data'): i.colorspace_settings.name = 'Non-Color'
        return i
    for kind in ('png8', 'png16', 'exr', 'gen8', 'genf', 'agx', 'data', 'data16'):
        for mode in ('STRAIGHT', 'PREMUL', 'CHANNEL_PACKED', 'NONE'):
            for linked in (0, 1):
                me = mesh(); M = Mat(me); i = im(kind); i.alpha_mode = mode; t = M.add('ShaderNodeTexImage', image=i); s = t.outputs[0]
                if linked: s = M.add('ShaderNodeMix', {'Factor': t.outputs[1], 6: (.1, .2, .5, 1), 7: s}, data_type='RGBA').outputs[2]
                M.emit(s); S.tile(f'{kind} {mode.lower()}{" +alpha" * linked}', add(S.sc, 'o', me), SRGB8 if kind in ('png8', 'gen8') else (.01, .02))
    u = L(str(D / 'u.1001.png'), check_existing=False); u.source = 'TILED'; u.filepath = str(D / 'u.<UDIM>.png'); [u.tiles.new(t) for t in (1002, 1011, 1012) if t not in [x.number for x in u.tiles]]; u.reload()
    me = mesh(uv=lambda x, y: (x * 2, y * 2)); Mat_ = Mat(me); Mat_.emit(Mat_.add('ShaderNodeTexImage', image=u).outputs[0]); S.tile('UDIM 2x2', add(S.sc, 'o', me))
    for ext in ('REPEAT', 'EXTEND', 'CLIP', 'MIRROR'): me = mesh(uv=lambda x, y: (x * 2 - .6, y * 2 - .4)); M = Mat(me); M.emit(M.add('ShaderNodeTexImage', image=im('png8'), extension=ext).outputs[0]); S.tile(f'extension {ext.lower()}', add(S.sc, 'o', me))
    for ip in ('Closest', 'Cubic'): me = mesh(uv=lambda x, y: (x * .2, y * .2)); M = Mat(me); M.emit(M.add('ShaderNodeTexImage', image=im('png8'), interpolation=ip).outputs[0]); S.tile(f'magnified {ip.lower()}', add(S.sc, 'o', me), (.01, .06))
    me = mesh(); M = Mat(me); tc = M.add('ShaderNodeTexCoord'); M.emit(M.add('ShaderNodeTexImage', {0: tc.outputs['Generated']}, image=im('png8'), projection='BOX', projection_blend=.2).outputs[0]); S.tile('box projection', add(S.sc, 'o', me))
    S.render(64)


def attributes():
    S = Sheet('attributes', 6); R = files(); rng = np.random.default_rng(4); sc = S.sc
    def deformed(how):
        me = mesh(12, .05); o = add(sc, how, me)
        if how == 'shape key': o.shape_key_add(name='B'); k = o.shape_key_add(name='K'); [setattr(p, 'co', (p.co.x * (.6 + p.co.y), p.co.y + .1 * p.co.x, p.co.z + .2 * p.co.x)) for p in k.data]; k.value = .8
        if how == 'simple deform': m = o.modifiers.new('d', 'SIMPLE_DEFORM'); m.deform_method = 'TWIST'; m.deform_axis = 'Z'; m.angle = 4
        if how == 'subdivision': o.modifiers.new('s', 'SUBSURF').render_levels = 2
        return o, me
    for how in ('none', 'shape key', 'simple deform', 'subdivision'): o, me = deformed(how); M = Mat(me); M.emit(M.add('ShaderNodeTexCoord').outputs['Generated']); S.tile(f'generated, {how}', o)
    o, me = deformed('shape key'); M = Mat(me); M.emit(M.add('ShaderNodeTexImage', {0: M.add('ShaderNodeTexCoord').outputs['Generated']}, image=bpy.data.images.load(R['png8'])).outputs[0]); S.tile('generated texture, shape key', o, SRGB8)
    o, me = deformed('shape key'); M = Mat(me); M.emit_vector(M.add('ShaderNodeTangent', direction_type='RADIAL', axis='Z').outputs[0]); S.tile('radial tangent, shape key', o)
    def colour(me, name, dom, t): n = {'POINT': len(me.vertices), 'CORNER': len(me.loops)}[dom]; c = me.color_attributes.new(name, t, dom); c.data.foreach_set('color', rng.random(n * 4).astype(np.float32)); return c
    for name, dom, t in (('corner bytes', 'CORNER', 'BYTE_COLOR'), ('point floats', 'POINT', 'FLOAT_COLOR')):
        for node in ('', 'Col'): me = mesh(5); colour(me, 'Col', dom, t); me.color_attributes.active_color_index = me.color_attributes.render_color_index = 0; M = Mat(me); M.emit(M.add('ShaderNodeVertexColor', layer_name=node).outputs[0]); S.tile(f'{"active" if not node else "named"} colour, {name}', add(sc, 'o', me))
    me = mesh(5); u = me.uv_layers.new(name='Second'); u.uv.foreach_set('vector', rng.random(len(me.loops) * 2).astype(np.float32)); M = Mat(me); M.emit(M.add('ShaderNodeUVMap', uv_map='Second').outputs[0]); S.tile('second UV map', add(sc, 'o', me))
    me = mesh(5); a = me.attributes.new('face', 'FLOAT', 'FACE'); a.data.foreach_set('value', rng.random(25).astype(np.float32)); M = Mat(me); M.emit(M.add('ShaderNodeAttribute', attribute_name='face').outputs['Fac']); S.tile('face attribute', add(sc, 'o', me))
    for path in ('["prop"]', 'prop'): me = mesh(); M = Mat(me); M.emit(M.add('ShaderNodeAttribute', attribute_name=path, attribute_type='OBJECT').outputs['Color']); o = add(sc, 'o', me); o['prop'] = (.2, .7, .4); S.tile(f'object property {path}', o)
    me = mesh(); M = Mat(me); M.emit(M.add('ShaderNodeObjectInfo').outputs['Color']); o = add(sc, 'o', me); o.color = (.8, .3, .1, 1); S.tile('object colour', o)
    me = mesh(); M = Mat(me); M.emit(M.add('ShaderNodeObjectInfo').outputs['Random']); S.tile('object random', add(sc, 'Randomised', me))
    me = mesh(24, .12); M = Mat(me); M.emit(M.add('ShaderNodeNewGeometry').outputs['Pointiness']); S.tile('pointiness', add(sc, 'o', me))
    me = mesh(24, .12); M = Mat(me); M.emit(M.add('ShaderNodeValToRGB', {0: M.add('ShaderNodeNewGeometry').outputs['Pointiness']}).outputs[0]); [setattr(e, 'position', p) for n in M.t.nodes if n.type == 'VALTORGB' for e, p in zip(n.color_ramp.elements, (.46, .54))]; S.tile('pointiness, ramp', add(sc, 'o', me), (.02, .08))
    v = [(x * .2 - .4 + dx * .15, y * .2 - .4 + dy * .15, 0) for y in range(5) for x in range(5) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]; me = bpy.data.meshes.new('isl'); me.from_pydata(v, [], [tuple(range(4 * k, 4 * k + 4)) for k in range(25)]); M = Mat(me); M.emit(M.add('ShaderNodeNewGeometry').outputs['Random Per Island']); S.tile('random per island', add(sc, 'o', me))
    for label, kw in (('active', {}), ('named', dict(uv_map='UVMap'))): me = mesh(12, .12, uv=lambda x, y: (x + .3 * y, y - .2 * x)); M = Mat(me); M.emit_vector(M.add('ShaderNodeTangent', direction_type='UV_MAP', **kw).outputs[0]); S.tile(f'UV tangent, {label}', add(sc, 'o', me))
    for label, f, rot in (('', lambda x, y: (x + .3 * y, y - .2 * x), 0), (', mirrored UV', lambda x, y: (abs(x - .5) * 2, y), .6)):
        me = mesh(12, .12, uv=f); M = Mat(me); w = M.add('ShaderNodeTexWave', {0: M.add('ShaderNodeUVMap').outputs[0], 'Scale': 4.}); n = M.add('ShaderNodeNormalMap', {'Color': M.add('ShaderNodeCombineColor', {0: w.outputs[1], 1: .7, 2: .9}).outputs[0]}); M.emit_vector(n.outputs[0]); o = add(sc, 'o', me); o.rotation_euler.z = rot; o.scale = (.75,) * 3 if rot else (1,) * 3; S.tile('normal map' + label, o)
    o, me = deformed('shape key'); M = Mat(me); n = M.add('ShaderNodeNormalMap', {'Color': (.7, .4, .9, 1)}); M.emit_vector(n.outputs[0]); S.tile('normal map, shape key', o)
    me = mesh(12, .12); M = Mat(me); w = M.add('ShaderNodeTexWave', {0: M.add('ShaderNodeUVMap').outputs[0], 'Scale': 2.}); n = M.add('ShaderNodeBump', {'Height': w.outputs[1], 'Distance': .05}); M.emit_vector(n.outputs[0]); S.tile('bump', add(sc, 'o', me), (.015, .06))
    # cloth much finer than a pixel: read from a mip level it would be flat, or turn into coarse bumps (FR_FINE_RELIEF)
    im = bpy.data.images.new('cloth', 512, 512, is_data=True); px = np.ones((512, 512, 4), np.float32); px[..., :2] = np.random.default_rng(3).random((512, 512, 2)); px[..., 2] = .8; im.pixels.foreach_set(px.ravel()); im.update()
    for label in ('bump', 'normal map'):
        me = mesh(uv=lambda x, y: (4 * x, 4 * y)); M = Mat(me); t = M.add('ShaderNodeTexImage', {0: M.add('ShaderNodeUVMap').outputs[0]}, image=im); n = M.add('ShaderNodeBump', {'Height': t.outputs[0], 'Distance': .01}) if label == 'bump' else M.add('ShaderNodeNormalMap', {'Color': t.outputs[0]})
        M.emit_vector(n.outputs[0]); S.tile(f'fine cloth, {label}', add(sc, 'o', me), (.035, .14))
    for out in ('Position', 'Radius', 'Random'):
        g = bpy.data.node_groups.new('pts', 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = g.nodes.new; i, p, sm, oo = N('NodeGroupInput'), N('GeometryNodeMeshToPoints'), N('GeometryNodeSetMaterial'), N('NodeGroupOutput'); p.inputs['Radius'].default_value = .1; g.links.new(i.outputs[0], p.inputs[0]); g.links.new(p.outputs[0], sm.inputs[0]); g.links.new(sm.outputs[0], oo.inputs[0])
        me = mesh(3, size=.7); M = Mat(); s = M.add('ShaderNodePointInfo').outputs[out]; M.emit(M.add('ShaderNodeVectorMath', {0: s}, operation='FRACTION').outputs[0] if out == 'Position' else s); sm.inputs['Material'].default_value = M.m; o = add(sc, 'o', me); o.modifiers.new('g', 'NODES').node_group = g; S.tile(f'point info {out.lower()}', o, (.02, .1))
    # at the end of the sheet: the tiles above keep their places and with them their random numbers
    me = bpy.data.meshes.new('isl'); me.from_pydata([(x * .3 - .3 + dx * .1, y * .3 - .3 + dy * .1, 0) for y in range(3) for x in range(3) for dy in range(3) for dx in range(3)], [], [tuple(9 * k + 3 * j + i + o for o in (0, 1, 4, 3)) for k in range(9) for j in range(2) for i in range(2)]); M = Mat(me); M.emit(M.add('ShaderNodeNewGeometry').outputs['Random Per Island']); S.tile('random per island, several faces each', add(sc, 'o', me))
    me = mesh(size=.12); M = Mat(me); M.emit(M.add('ShaderNodeParticleInfo').outputs['Random']); q = add(sc, 'leaf', me); q.location = (0, 0, -50); o = add(sc, 'o', mesh(size=.7)); o.show_instancer_for_render = False; o.modifiers.new('p', 'PARTICLE_SYSTEM'); st = o.particle_systems[0].settings
    st.type = 'HAIR'; st.count = 5; st.hair_length = 1; st.render_type = 'OBJECT'; st.instance_object = q; st.particle_size = 1; st.child_type = 'SIMPLE'; st.rendered_child_count = 12; st.child_radius = .1; S.tile('particle random, children', o)
    S.render(256)  # at 64 samples Cycles' own noise at the edges crossed the limit of .02 now and then


def box(size=.6, n=1):
    v = [(x * size / 2, y * size / 2, z * size / 2) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]; me = bpy.data.meshes.new('box'); me.from_pydata(v, [], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]); return me

def rays():
    """Nodes that trace rays, with exact geometry: cubes seen at an angle on a floor."""
    S = Sheet('rays', 4); sc = S.sc; tol = (.02, .06)
    def stage(M): me = box(); me.materials.append(M.m); o = add(sc, 'box', me); o.rotation_euler = (.6, .5, .3); f = mesh(size=1.); f.materials.append(M.m); g = add(sc, 'floor', f, S.at()); g.location.z = -.35; return o
    for label, kw, dist in (('AO', {}, .3), ('AO inside', dict(inside=True), .2), ('AO only local', dict(only_local=True), .3), ('AO 16 samples', dict(samples=16), 1.)): M = Mat(); M.emit(M.add('ShaderNodeAmbientOcclusion', {'Distance': dist}, **kw).outputs[0]); S.tile(label, stage(M), tol)
    for label, r in (('bevel .02', .02), ('bevel .08', .08)): M = Mat(); M.emit_vector(M.add('ShaderNodeBevel', {'Radius': r}, samples=8).outputs[0]); S.tile(label, stage(M), tol)
    M = Mat(); b = M.add('ShaderNodeBevel', {'Radius': .08}, samples=8); M.surface(M.add('ShaderNodeBsdfDiffuse', {'Normal': b.outputs[0]}).outputs[0]); S.tile('bevel on diffuse', stage(M), tol)
    if hasattr(bpy.types, 'ShaderNodeRaycast'):
        M = Mat(); n = M.add('ShaderNodeRaycast'); print('INFO\tRaycast sockets', [i.name for i in n.inputs], [o.name for o in n.outputs]); n.inputs['Length'].default_value = .5 if 'Length' in n.inputs else 0; M.emit(n.outputs[0]); S.tile('raycast is hit', stage(M), tol)
    l = bpy.data.lights.new('l', 'SUN'); l.energy = 2; l.angle = .2; add(sc, 'l', l).rotation_euler = (.6, .4, 0); S.render(128, 4)


def surfaces():
    """Real BSDFs under a sky colour, a sun and an area light: a smooth ball on a floor per material."""
    S = Sheet('surfaces', 6); sc = S.sc; sc.tambora.glass_shadows = 'CAUSTICS'; # as Cycles; the default, Tinted, gives glass even shadows
    S.bg.inputs[0].default_value = (.35, .45, .6, 1); R = files(); L = lambda: bpy.data.images.load(R['png8'], check_existing=False)
    floor = Mat(name='floor'); floor.surface(floor.add('ShaderNodeBsdfDiffuse', {'Color': floor.add('ShaderNodeTexChecker', {'Scale': 6.}).outputs[0]}).outputs[0]); tol = (.025, .09)
    def ball(label, M, t=tol, **kw):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=.36); o = bpy.context.object; o.data.shade_smooth(); o.data.materials.append(M.m); f = mesh(size=1.); f.materials.append(floor.m); g = add(sc, 'floor', f, S.at()); g.location.z = -.4; S.tile(label, o, t); return o
    def P(label, inp, t=tol, pre=None): M = Mat(); inp = dict(inp, **(pre(M) if pre else {})); M.surface(M.add('ShaderNodeBsdfPrincipled', inp).outputs[0]); return ball(label, M, t)
    c = (.8, .3, .15, 1); P('principled rough', {'Base Color': c, 'Roughness': .8}); P('principled glossy', {'Base Color': c, 'Roughness': .2}); P('metal', {'Base Color': (.9, .7, .3, 1), 'Metallic': 1., 'Roughness': .35}); P('anisotropic', {'Base Color': (.9, .9, .9, 1), 'Metallic': 1., 'Roughness': .4, 'Anisotropic': .8}); P('anisotropic, UV tangent', {'Metallic': 1., 'Roughness': .4, 'Anisotropic': .8}, tol, lambda M: {'Tangent': M.add('ShaderNodeTangent', direction_type='UV_MAP').outputs[0]})
    P('coat', {'Base Color': c, 'Roughness': .9, 'Coat Weight': 1., 'Coat Roughness': .1}); P('sheen', {'Base Color': (.2, .1, .3, 1), 'Sheen Weight': 1., 'Sheen Roughness': .4}); P('glass', {'Transmission Weight': 1., 'Roughness': .05}, (.05, .3)); P('rough glass', {'Transmission Weight': 1., 'Roughness': .4}, (.04, .15)); P('subsurface', {'Base Color': (.8, .5, .4, 1), 'Subsurface Weight': 1., 'Subsurface Scale': .1}, (.04, .12)); P('emission', {'Base Color': c, 'Emission Color': (.1, .5, .9, 1), 'Emission Strength': .5})
    P('alpha from texture', {}, tol, lambda M: (lambda t: {'Base Color': t.outputs[0], 'Alpha': t.outputs[1]})(M.add('ShaderNodeTexImage', image=L()))); P('texture', {'Roughness': .6}, tol, lambda M: {'Base Color': M.add('ShaderNodeTexImage', image=L()).outputs[0]})
    P('normal map', {'Base Color': c, 'Roughness': .4}, tol, lambda M: {'Normal': M.add('ShaderNodeNormalMap', {'Color': M.add('ShaderNodeCombineColor', {0: M.add('ShaderNodeTexWave', {0: M.add('ShaderNodeUVMap').outputs[0], 'Scale': 6.}).outputs[1], 1: .5, 2: 1.}).outputs[0]}).outputs[0]}); P('bump', {'Base Color': c, 'Roughness': .4}, tol, lambda M: {'Normal': M.add('ShaderNodeBump', {'Height': M.add('ShaderNodeTexNoise', {0: M.add('ShaderNodeTexCoord').outputs['Object'], 'Scale': 12.}).outputs[0], 'Distance': .05}).outputs[0]})
    for k, inp, t in (('Diffuse', {'Color': c, 'Roughness': .5}, tol), ('Glossy', {'Roughness': .3}, tol), ('Translucent', {'Color': c}, tol), ('Sheen', {'Color': c}, tol), ('Toon', {'Color': c}, tol), ('Velvet' if hasattr(bpy.types, 'ShaderNodeBsdfVelvet') else 'Refraction', {}, (.05, .3)), ('Metallic', {}, tol)): M = Mat(); M.surface(M.add(f'ShaderNodeBsdf{k}', inp).outputs[0]); ball(k.lower(), M, t)
    M = Mat(); a = M.add('ShaderNodeBsdfDiffuse', {'Color': (.1, .5, .2, 1)}); b = M.add('ShaderNodeBsdfGlossy', {'Roughness': .1}); M.surface(M.add('ShaderNodeMixShader', {0: M.add('ShaderNodeFresnel').outputs[0], 1: a.outputs[0], 2: b.outputs[0]}).outputs[0]); ball('fresnel mix', M)
    M = Mat(); ao = M.add('ShaderNodeAmbientOcclusion', {'Distance': .3}); M.surface(M.add('ShaderNodeBsdfDiffuse', {'Color': ao.outputs[0]}).outputs[0]); ball('AO into diffuse', M)
    for label in ('principled', 'translucent'):  # bump from the Displacement output replaces the normal the shadow terminator is judged against ; a plain number there is a strong, slanted bump (lampshades)
        M = Mat(); h = M.add('ShaderNodeMath', {0: M.add('ShaderNodeTexNoise', {0: M.add('ShaderNodeTexCoord').outputs['Object'], 'Scale': 6.}).outputs[0], 1: .3}, operation='MULTIPLY'); M.surface(M.add('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': .6}).outputs[0] if label == 'principled' else M.add('ShaderNodeBsdfTranslucent', {'Color': c, 'Normal': M.add('ShaderNodeNewGeometry').outputs['Incoming']}).outputs[0]); M.t.links.new(h.outputs[0], next(n for n in M.t.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Displacement']); ball(f'displacement as bump, {label}', M, (.035, .12))
    l = bpy.data.lights.new('l', 'SUN'); l.energy = 2; l.angle = .3; add(sc, 'l', l).rotation_euler = (.6, .5, 0); S.render(128, 4)


run(*[globals()[w] for w in which])
