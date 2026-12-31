"""Lamps with node programs: Light Falloff and colour by direction against the geometry of lamp and floor; lamp choice under a clamp."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
tambora.register()


def scene():
    sc = reset(); sc.tambora.samples = 256; sc.cycles.use_denoising = sc.cycles.use_adaptive_sampling = False; sc.world = bpy.data.worlds.new('W'); sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0, 0, 0, 1); camera(sc, (0, 0, 12), (0, 0, 0)); bpy.ops.mesh.primitive_plane_add(size=20)
    r = sc.render; r.resolution_x, r.resolution_y = 96, 64; f = r.image_settings; f.media_type = 'IMAGE'; f.file_format = 'OPEN_EXR'; f.color_depth = '32'; return sc


def lamp(sc, kind, at, energy, output=None, smooth=0., strength=1., gradient=False):
    l = bpy.data.lights.new('l', kind); l.energy = energy
    if kind == 'AREA': l.size = 1
    else: l.shadow_soft_size = .2
    if output or gradient:
        l.use_nodes = True; t = l.node_tree; e = next(n for n in t.nodes if n.type == 'EMISSION')
        if output: n = t.nodes.new('ShaderNodeLightFalloff'); n.inputs['Strength'].default_value = strength; n.inputs['Smooth'].default_value = smooth; t.links.new(n.outputs[output], e.inputs['Strength'])
        if gradient: g = t.nodes.new('ShaderNodeNewGeometry'); a = t.nodes.new('ShaderNodeVectorMath'); a.operation = 'ABSOLUTE'; t.links.new(g.outputs['Incoming'], a.inputs[0]); t.links.new(a.outputs[0], e.inputs['Color'])
    return add(sc, 'l', l, at)


def image(sc, engine): d = shot(sc, engine, OUT / 'lamp.exr'); return np.stack([d[next(k for k in d if k.split('.')[-1] == c)] for c in 'RGB'], -1)
def blocks(a): H, W = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8; return a[:H, :W].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))


def programs():
    """Each program against the same lamp without nodes: the quotient is the node value, averaged over the lamp as the floor sees it."""
    sc = scene(); cam = sc.camera; W, H = 96, 64; t = np.tan(cam.data.angle / 2); x, y = np.meshgrid((np.arange(W) + .5) / W * 2 - 1, (1 - (np.arange(H) + .5) / H * 2) * H / W); floor = np.stack([x * 12 * t, y * 12 * t, np.zeros_like(x)], -1)
    q = (np.arange(16) + .5) / 16 - .5; u, v = (a.ravel() for a in np.meshgrid(q, q))
    for kind in ('POINT', 'AREA', 'SPOT'):
        at = np.stack([u, v, np.full_like(u, 3)], -1) if kind == 'AREA' else np.array([[0, 0, 3.]]); d = floor[..., None, :] - at; l = np.linalg.norm(d, axis=-1); w = (3 / l) ** 2 / l ** 2; w /= w.sum(-1, keepdims=True); got = {}
        cases = {'plain': (None, 0, False), 'quadratic': ('Quadratic', 0., False), 'linear': ('Linear', 0., False), 'constant': ('Constant', 0., False), 'smooth': ('Quadratic', 4., False), 'colour by direction': (None, 0, True)}
        want = {'quadratic': 1 + 0 * l, 'linear': l, 'constant': l * l, 'smooth': l * l / (4 + l * l)}; want = {k: (f * w).sum(-1)[..., None].repeat(3, -1) for k, f in want.items()}; want['colour by direction'] = (np.abs(d) / l[..., None] * w[..., None]).sum(-2)
        for n, (o, sm, g) in cases.items():
            for x in [x for x in sc.objects if x.type == 'LIGHT']: bpy.data.objects.remove(x)
            lamp(sc, kind, (0, 0, 3), 100, o, sm, gradient=g); got[n] = image(sc, 'TAMBORA')
        base = blocks(got['plain']); lit = base[..., 1] > .2 * base[..., 1].max()
        for n, f in want.items(): e = np.abs(blocks(got[n]) - blocks(f * got['plain']))[lit] / base[lit]; check(f'{kind.lower()} lamp, nodes: {n}', e.max() < .025 * f.max(), f'largest error {e.max():.4f} of {f.max():.3f}, {lit.sum()} blocks')


def choice():
    """A lamp of 1 W multiplied by 600 in its nodes among lamps without nodes must be picked by its real brightness: otherwise its samples are rare and huge, and a clamp eats its light (Classroom)."""
    sc = scene(); lamp(sc, 'AREA', (-3, 0, 2), 1, 'Quadratic', 0., 600.); out = []
    for i in range(6): lamp(sc, 'POINT', (3, i - 3, 2), 60)
    for c in (0., 30.): sc.cycles.sample_clamp_direct = c; out.append(blocks(image(sc, 'TAMBORA'))[:, :4])
    a, b = out; check('lamps are chosen by the brightness of their nodes', abs(b.mean() / a.mean() - 1) < .01, f'mean {b.mean():.4f} with a clamp far above the picture, {a.mean():.4f} without')


def gobos():
    """Pictures in lamps (a user's report of 30 Dec 2026): lamps turned, scaled, with every coordinate gobos are made with, against Cycles; and a lamp with a narrow beam, of which only a small part lights a point."""
    S = 96; im = bpy.data.images.new('gobo', 128, 128, float_buffer=False); y, x = np.mgrid[:128, :128] / 128.; k = ((x * 4).astype(int) + (y * 4).astype(int)) % 2; a = np.ones((128, 128, 4), np.float32); a[..., :3] = k[..., None]; a[..., 0] = np.where((x < .25) & (y < .25), 1, a[..., 0]); a[..., 2] = np.where((x > .75) & (y < .5), 1, a[..., 2]); raw = a.ravel(); bpy.data.images.remove(im)
    ies = 'IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 5 3 1 1 0 0 0\n1 1 10\n0 20 40 60 90\n0 90 180\n1000 800 300 50 0\n1000 300 40 10 0\n1000 900 700 200 0\n'
    def link(t, frm, to): t.links.new(frm, to)
    def node(t, kind, **kw): n = t.nodes.new('ShaderNode' + kind); [setattr(n, q, v) for q, v in kw.items()]; return n
    def through_z(t, v):  # direction by its z, then to the middle of the picture
        s = node(t, 'SeparateXYZ'); c = node(t, 'CombineXYZ'); d = node(t, 'VectorMath', operation='DIVIDE'); m = node(t, 'Mapping'); m.inputs['Location'].default_value = (.5, .5, 0); m.inputs['Scale'].default_value = (.8, .8, 1)
        link(t, v, s.inputs[0]); [link(t, s.outputs[2], c.inputs[q]) for q in range(3)]; link(t, v, d.inputs[0]); link(t, c.outputs[0], d.inputs[1]); link(t, d.outputs[0], m.inputs[0]); return m.outputs[0]
    for name, kind, coord, tol in (('spot, Normal', 'SPOT', 'Normal', .06), ('spot, UV', 'SPOT', 'UV', .06), ('spot, nothing linked', 'SPOT', None, .06), ('scaled spot, Normal', 'SPOT', 'Normal', .09), ('spot, Object', 'SPOT', 'Object', .06), ('point, UV', 'POINT', 'UV', .06), ('point, IES', 'POINT', 'IES', .06), ('area with a narrow beam, UV', 'AREA', 'UV', .2), ('sun, Object of an empty', 'SUN', 'Object', .06)):
        sc = scene(); sc.camera.location.z = 9; r = sc.render; r.resolution_x = r.resolution_y = S; l = bpy.data.lights.new('l', kind); l.energy = 4 if kind == 'SUN' else 300; ob = add(sc, 'l', l, (.2, -.3, 3)); ob.rotation_euler = (.25, .1, .4); im = bpy.data.images.new('gobo', 128, 128); im.pixels.foreach_set(raw); im.update(); im.pack()
        if kind == 'AREA': l.size = 1; l.spread = .05
        elif kind == 'SUN': l.angle = .001
        else: l.shadow_soft_size = .2 if coord == 'Object' else .005
        if kind == 'SPOT': l.spot_size = 1.2
        if name.startswith('scaled'): ob.scale = (1, .4, 1)
        l.use_nodes = True; t = l.node_tree; e = next(n for n in t.nodes if n.type == 'EMISSION')
        if coord == 'IES': n = node(t, 'TexIES', mode='INTERNAL'); n.ies = bpy.data.texts.new('ies'); n.ies.write(ies); link(t, n.outputs[0], e.inputs['Strength'])
        else:
            n = node(t, 'TexImage', image=im); link(t, n.outputs[0], e.inputs['Color'])
            if coord: c = node(t, 'TexCoord'); v = c.outputs[coord]; link(t, through_z(t, v) if coord == 'Normal' else v, n.inputs[0])
            if kind == 'SUN': c.object = add(sc, 'empty', None)
        sc.cycles.device = 'CPU'; sc.cycles.samples = 64; want = image(sc, 'CYCLES'); sc.cycles.samples = 256; got = image(sc, 'TAMBORA'); sc.tambora.tier = 'FULL'; sc.tambora.samples = 64; full = image(sc, 'TAMBORA')
        d = [float(np.abs(blocks(q) - blocks(want)).mean() / blocks(want).mean()) for q in (got, full)]; flat = float(np.abs(blocks(want) - blocks(want).mean((0, 1))).mean() / blocks(want).mean()); check(f'picture in a lamp: {name}', max(d) < tol, f'difference from Cycles {d[0]:.3f}, Quality {d[1]:.3f}; the pattern itself {flat:.3f}')



def skies():
    """A sky that the Light Path node paints differently for the camera, reflections and everything else: balls of each kind of surface against Cycles, in every tier."""
    sc = scene(); [bpy.data.objects.remove(o) for o in list(sc.objects) if o.type == 'MESH']; sc.camera.location = (0, 0, 12); sc.camera.data.type = 'ORTHO'; sc.camera.data.ortho_scale = 12; r = sc.render; r.resolution_x, r.resolution_y = 240, 48; t = sc.world.node_tree; bg = t.nodes['Background']; lp = t.nodes.new('ShaderNodeLightPath'); col = None
    for ray, c in ((None, (.5, .5, .5, 1)), ('Is Glossy Ray', (.8, .1, .1, 1)), ('Is Camera Ray', (.1, .2, .8, 1))):
        if ray is None: k = t.nodes.new('ShaderNodeRGB'); k.outputs[0].default_value = c; col = k.outputs[0]; continue
        m = t.nodes.new('ShaderNodeMix'); m.data_type = 'RGBA'; i = [x for x in m.inputs if x.type == 'RGBA']; t.links.new(lp.outputs[ray], m.inputs[0]); t.links.new(col, i[0]); i[1].default_value = c; col = next(x for x in m.outputs if x.type == 'RGBA')
    t.links.new(col, bg.inputs[0]); names = ('diffuse', 'mirror', 'rough metal', 'glass', 'rough glass')
    for k, kw in enumerate((dict(Roughness=1.), dict(Metallic=1., Roughness=0.), dict(Metallic=1., Roughness=.35), {'Transmission Weight': 1., 'Roughness': 0.}, {'Transmission Weight': 1., 'Roughness': .3})):
        m = bpy.data.materials.new(names[k]); b = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (.9, .9, .9, 1); [setattr(b.inputs[n], 'default_value', v) for n, v in kw.items()]
        if not k: b.inputs['Specular IOR Level'].default_value = 0.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=.9, location=(2.4 * (k - 2), 0, 0)); bpy.ops.object.shade_smooth(); bpy.context.object.data.materials.append(m)
    ball = lambda a, k: a[17:31, 24 + 48 * k - 7:24 + 48 * k + 7].mean((0, 1)); sc.cycles.device = 'CPU'; sc.cycles.samples = 64; want = image(sc, 'CYCLES'); sc.tambora.samples = 64
    for tier in ('ACCUMULATE', 'FULL', 'HYBRID', 'ULTRA', 'RASTER'):
        sc.tambora.tier = tier; got = image(sc, 'TAMBORA'); d = {n: float(np.abs(ball(got, k) - ball(want, k)).max()) for k, n in enumerate(names)}; check(f'a sky with another look for reflections, {tier}', max(d.values()) < .06, ', '.join(f'{n} {v:.3f}' for n, v in d.items()))


def panes():
    """A sun that lights only reflections must not shine through glass: Raster showed its disc in windows and white patches on the floor."""
    sc = scene(); [bpy.data.objects.remove(o) for o in list(sc.objects) if o.type == 'MESH']; sc.tambora.samples = 32; sc.tambora.tier = 'RASTER'
    m = bpy.data.materials.new('pane'); b = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'); b.inputs['Transmission Weight'].default_value = 1.; b.inputs['Roughness'].default_value = .1
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0), scale=(20, 20, .1)); bpy.context.object.data.materials.append(m)
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = 3; l.angle = .02; o = add(sc, 'sun', l, (0, 0, -5)); o.rotation_euler = (np.pi, 0, 0); got = {}
    for through in (True, False): o.visible_transmission = through; got[through] = float(image(sc, 'TAMBORA').max())
    check('Raster: a sun without transmission visibility stays out of glass, with it the glass shows it', got[False] < .01 < .1 < got[True], str(got))


run(gobos, programs, choice, skies, panes)
