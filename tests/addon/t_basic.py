import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mathutils import Matrix, Vector
import math


def register_cycle():
    import bpy
    from tambora import ui, properties
    before = {p.__name__: set(p.COMPAT_ENGINES) for p in bpy.types.Panel.__subclasses__() if hasattr(p, 'COMPAT_ENGINES')}
    for k in range(2):
        tambora.register(); n = sum('TAMBORA' in getattr(p, 'COMPAT_ENGINES', ()) for p in bpy.types.Panel.__subclasses__()); ok = hasattr(bpy.types.Scene, 'tambora') and 'TAMBORA' in [getattr(c, 'bl_idname', '') for c in bpy.types.RenderEngine.__subclasses__()]
        tambora.unregister(); after = {p.__name__: set(p.COMPAT_ENGINES) for p in bpy.types.Panel.__subclasses__() if hasattr(p, 'COMPAT_ENGINES')}
        check(f'register/unregister pass {k + 1}', ok and n > 60 and not hasattr(bpy.types.Scene, 'tambora') and after == before, f'{n} panels enabled')
    # issue 3 on GitHub: Blender builds with Python 3.14 have no __annotations__ in the body of a class
    import ast, glob, typing; src = os.path.dirname(properties.__file__); hints = typing.get_type_hints(properties.TamboraSceneSettings)
    bad = [f'{os.path.basename(f)}:{n.lineno}' for f in glob.glob(src + '/*.py') for c in ast.walk(ast.parse(open(f, encoding='utf-8').read())) if isinstance(c, ast.ClassDef) for n in ast.walk(c) if isinstance(n, ast.Name) and n.id == '__annotations__']
    lost = [q + k for k in properties.KNOBS for q in ('', 'preview_') if q + k not in hints]; check('settings load with Python 3.14 as well', not bad and not lost, bad + lost or f'{len(hints)} settings')
    tambora.register()
    import cycles.ui as cu
    from types import SimpleNamespace as NS
    m, w, li = bpy.data.materials.new('x'), bpy.data.worlds.new('x'), bpy.data.lights.new('x', 'SPOT'); ob = bpy.data.objects.new('x', bpy.data.meshes.new('x')); cam = bpy.data.cameras.new('x'); ctx = NS(engine='TAMBORA', active_object=ob, object=ob, material=m, world=w, light=li, camera=cam, scene=bpy.context.scene, view_layer=bpy.context.view_layer)
    polls = lambda n: bool(getattr(cu, n).poll(ctx)); want = 'CYCLES_PT_context_material CYCLES_MATERIAL_PT_preview CYCLES_MATERIAL_PT_surface CYCLES_MATERIAL_PT_volume CYCLES_MATERIAL_PT_settings CYCLES_WORLD_PT_surface CYCLES_WORLD_PT_settings CYCLES_LIGHT_PT_light CYCLES_LIGHT_PT_nodes CYCLES_CAMERA_PT_dof CYCLES_OBJECT_PT_visibility CYCLES_OBJECT_PT_motion_blur CYCLES_RENDER_PT_film CYCLES_RENDER_PT_light_paths'.split(); hide = 'CYCLES_RENDER_PT_sampling CYCLES_RENDER_PT_performance CYCLES_RENDER_PT_bake CYCLES_RENDER_PT_hair CYCLES_OBJECT_PT_shading'.split()
    check('Cycles panels pass their poll', all(map(polls, want)), [n for n in want if not polls(n)]); check('unsupported Cycles panels stay hidden', not any(polls(n) for n in hide if hasattr(cu, n)), [n for n in hide if hasattr(cu, n) and polls(n)])


def lighting_settings():
    from tambora import properties
    sc = reset()
    t = sc.tambora
    def mask():
        s = properties.build(sc, sc.view_layers[0], 64, 48)
        return (s.flags >> 26) & 15
    check('ReSTIR refinements, per-tile lists and half lighting default off', mask() == 0)
    for n in range(16):
        t.restir_compatibility, t.restir_duplicates = bool(n & 1), bool(n & 2)
        t.light_lists, t.lighting_resolution = bool(n & 4), 'HALF' if n & 8 else 'FULL'
        check(f'lighting flags remain independent ({n})', mask() == n)


def struct_sizes():
    import subprocess, ctypes as C
    from tambora import binding as B
    src = '#include <stdio.h>\n#include "tambora.h"\nint main(){' + ''.join(f'printf("{n} %zu\\n",sizeof({n}));' for n in B.structs) + '}'; d = OUT / 'sizes.c'; d.write_text(src); env = {**os.environ, 'LD_LIBRARY_PATH': ''}
    subprocess.run(['gcc', '-I', str(ROOT / 'include'), str(d), '-o', str(OUT / 'sizes')], check=True, env=env); r = dict(l.split() for l in subprocess.run([str(OUT / 'sizes')], capture_output=True, text=True, env=env).stdout.splitlines())
    bad = [n for n in B.structs if int(r[n]) != C.sizeof(B.structs[n])]; check('ctypes sizes equal the C compiler', not bad, bad or f'{len(r)} structs')


def hashes():
    from tambora.util import murmur3, hash_int_2d, name_random_id
    # reference values: MurmurHash3_x86_32 test vectors (seed 0)
    check('murmur3', (murmur3(''), murmur3('test'), murmur3('Hello, world!'), murmur3('The quick brown fox jumps over the lazy dog')) == (0, 0xba6bd213, 0xc0363e43, 0x2e4ff723), hex(murmur3('test')))


def object_types():
    sc = reset(); camera(sc); C = bpy.context; add_op = {}
    bpy.ops.mesh.primitive_uv_sphere_add(location=(1, 2, 3), rotation=(.1, .2, .3), scale=(1, 2, .5)); C.object.name = 'Sphere'; bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_monkey_add(location=(-3, 0, 0)); C.object.name = 'Mod'; C.object.modifiers.new('s', 'SUBSURF').render_levels = 2; C.object.modifiers.new('m', 'MIRROR')
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 5), scale=(-1, 1, 1)); C.object.name = 'Mirrored'
    bpy.ops.object.text_add(location=(4, 0, 0)); C.object.name = 'Text'; C.object.data.extrude = .1
    bpy.ops.surface.primitive_nurbs_surface_torus_add(location=(0, 5, 0)); C.object.name = 'Surface'
    bpy.ops.object.metaball_add(type='BALL', location=(0, -5, 0)); C.object.name = 'Meta'; C.object.data.resolution = C.object.data.render_resolution
    bpy.ops.curve.primitive_bezier_circle_add(location=(5, 5, 0)); C.object.name = 'Curve'; C.object.data.bevel_depth = .1
    bpy.ops.curve.primitive_nurbs_path_add(location=(9, 9, 9)); C.object.name = 'BarePath'
    bpy.ops.mesh.primitive_cube_add(location=(20, 0, 0)); C.object.name = 'Hidden'; C.object.hide_render = True
    bpy.ops.mesh.primitive_cube_add(location=(25, 0, 0)); C.object.name = 'HiddenCollection'; h = bpy.data.collections.new('H'); sc.collection.children.link(h); o = C.object; sc.collection.objects.unlink(o) if o.name in sc.collection.objects else o.users_collection[0].objects.unlink(o); h.objects.link(o); h.hide_render = True
    bpy.ops.mesh.primitive_cube_add(location=(30, 0, 0)); C.object.name = 'NoRays'; [setattr(C.object, a, False) for a in ('visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter', 'visible_shadow')]
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 9)); C.object.name = 'ShadowOnly'; C.object.visible_camera = False; C.object.visible_glossy = False; C.object.is_shadow_catcher = True
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 12)); C.object.name = 'Holdout'; C.object.is_holdout = True; C.object.pass_index = 7; C.object.color = (.1, .2, .3, .4)
    e = bpy.data.objects.new('Empty', None); sc.collection.objects.link(e)
    # shared mesh, collection instance, hair curves, point cloud, particle hair
    me = bpy.data.meshes.new('Shared'); me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (.5, 1.5, 0)], [], [(0, 1, 2, 4, 3)]); [add(sc, f'S{i}', me, (i, -8, 0)) for i in range(5)]
    col = bpy.data.collections.new('Col'); col.objects.link(add(sc, 'InCol', me, (0, 0, 20))); inst = add(sc, 'ColInst', None, (0, 0, 10)); inst.instance_type = 'COLLECTION'; inst.instance_collection = col
    hc = bpy.data.hair_curves.new('HC'); hc.add_curves([4, 3, 5]); hc.position_data.foreach_set('vector', np.random.default_rng(1).random(36).astype(np.float32)); a = hc.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.full(12, .02, np.float32)); add(sc, 'HairCurves', hc, (2, -3, 0))
    pc = bpy.data.pointclouds.new('PC'); pc.resize(10); pc.attributes['position'].data.foreach_set('vector', np.arange(30, dtype=np.float32)) if 'position' in pc.attributes else None; add(sc, 'Points', pc, (0, 0, -40))
    bpy.ops.mesh.primitive_plane_add(location=(0, 0, -3)); C.object.name = 'Furry'; C.object.modifiers.new('p', 'PARTICLE_SYSTEM'); st = C.object.particle_systems[0].settings; st.type = 'HAIR'; st.count = 50; st.child_type = 'INTERPOLATED'; st.rendered_child_count = 4; st.render_step = 2; st.hair_length = 1
    C.view_layer.update(); st = render(); s = recorded(); 
    dg = C.evaluated_depsgraph_get(); bad = []
    for n in ('Sphere', 'Mod', 'Mirrored', 'Text', 'Surface', 'Meta', 'Curve', 'S0', 'S4'):
        i = by_name(s, n)
        if len(i) != 1: bad.append((n, 'instances', len(i))); continue
        ob = bpy.data.objects[n].evaluated_get(dg); me_ = ob.to_mesh(); me_.calc_loop_triangles()
        if n != 'Mod':  # viewport levels differ from render levels
            co = np.array([ob.matrix_world @ v.co for v in me_.vertices]); lo, hi = bounds(s, i[0]); m = s.meshes[int(s.instances[i[0]]['mesh'])]
            if len(m['idx']) != len(me_.loop_triangles): bad.append((n, 'triangles', len(m['idx']), len(me_.loop_triangles))); continue
            if not (np.allclose(lo, co.min(0), atol=1e-4) and np.allclose(hi, co.max(0), atol=1e-4)): bad.append((n, 'bounds', lo, hi, co.min(0), co.max(0)))
            # the pentagon and the triangulated normals must agree with Blender's winding
            p = m['pos'][m['idx']]; gn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); bn = np.array([t.normal for t in me_.loop_triangles])
            if (np.einsum('ij,ij->i', gn, bn) < -1e-6).any(): bad.append((n, 'winding'))
        ob.to_mesh_clear()
    check('triangle counts, world bounds, winding', not bad, bad or '8 objects')
    i = by_name(s, 'Mod')[0]; check('modifiers use render levels', len(s.meshes[int(s.instances[i]['mesh'])]['idx']) == 2 * 2 * 4 * (468 * 4 + 32 * 3), f'{len(s.meshes[int(s.instances[i]["mesh"])]["idx"])} triangles')  # monkey: 468 quads and 32 triangles, two subdivisions, mirrored
    check('hidden objects absent', not any(len(by_name(s, n)) for n in ('Hidden', 'HiddenCollection', 'NoRays', 'Empty', 'BarePath')))
    a = s.instances[by_name(s, 'ShadowOnly')[0]]; check('ray visibility mask, shadow catcher', a['mask'] & 63 == 2 | 8 | 16 | 32 and a['flags'] & 1, (a['mask'], a['flags']))
    a = s.instances[by_name(s, 'Holdout')[0]]; check('holdout, pass index, colour', a['flags'] & 2 and a['passObject'] == 7 and np.allclose(a['color'], (.1, .2, .3, .4)))
    sh = [int(s.instances[j]['mesh']) for k in range(5) for j in by_name(s, f'S{k}')] + [int(s.instances[j]['mesh']) for j in by_name(s, 'InCol')]
    check('shared mesh uploaded once', len(sh) == 7 and len(set(sh)) == 1, sh); ic = by_name(s, 'InCol'); check('collection instance flags', sorted((s.instances[ic]['flags'] & 8).tolist()) == [0, 8] and sorted(s.instances[ic]['matrix'][:, 11].tolist()) == [20, 30])
    m = s.meshes[int(s.instances[by_name(s, 'HairCurves')[0]]['mesh'])]; check('hair curves', m['kind'] == 'curves' and m['offsets'].tolist() == [0, 4, 7, 12] and np.allclose(m['radii'], .02))
    m = s.meshes[int(s.instances[by_name(s, 'Points')[0]]['mesh'])]; check('point cloud as spheres', m['kind'] == 'points' and len(m['pos']) == 10 and np.allclose(m['radii'], .01), m['kind'])
    f = by_name(s, 'Furry'); k = [s.meshes[int(s.instances[j]['mesh'])] for j in f]; hair = [m for m in k if m['kind'] == 'curves']
    check('particle hair with children', len(f) == 2 and len(hair) == 1 and len(hair[0]['offsets']) - 1 == 200 and 'UVMap' in hair[0]['attrs'], [(m['kind'], len(m['pos'])) for m in k]); hp = hair[0]['pos']; check('particle hair in object space', np.abs(hp[:, :2]).max() < 2.5 and abs(hp[::5, 2]).max() < .05, (hp.min(0), hp.max(0)))
    uv = hair[0]['attrs']['UVMap'][1]; check('hair root UV', np.allclose(uv * 2 - 1, hp[::5, :2], atol=.06), np.abs(uv * 2 - 1 - hp[::5, :2]).max())


def mesh_attributes():
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=3); o = bpy.context.object; me = o.data
    rng = np.random.default_rng(2); uv2 = me.uv_layers.new(name='Second'); v = rng.random(len(me.loops) * 2).astype(np.float32); uv2.uv.foreach_set('vector', v)
    c = me.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER'); cd = rng.random(len(me.loops) * 4).astype(np.float32); c.data.foreach_set('color_srgb', cd); fa = me.attributes.new('face', 'FLOAT', 'FACE'); fv = rng.random(len(me.polygons)).astype(np.float32); fa.data.foreach_set('value', fv)
    va = me.attributes.new('vert', 'FLOAT_VECTOR', 'POINT'); vv = rng.random(len(me.vertices) * 3).astype(np.float32); va.data.foreach_set('vector', vv); ia = me.attributes.new('int', 'INT', 'POINT'); ia.data.foreach_set('value', np.arange(len(me.vertices), dtype=np.int32)); me.attributes.new('edge', 'FLOAT', 'EDGE'); me.attributes.new('unused', 'FLOAT', 'POINT')
    mats = [bpy.data.materials.new(f'M{i}') for i in range(3)]; nt = mats[1].node_tree; me.materials.append(mats[0]); me.materials.append(mats[1]); me.materials.append(None)
    for n in ('Second', 'Col', 'face', 'vert', 'int', 'edge', 'missing'): x = nt.nodes.new('ShaderNodeAttribute'); x.attribute_name = n
    x = nt.nodes.new('ShaderNodeAttribute'); x.attribute_name = 'prop'; x.attribute_type = 'OBJECT'; o['prop'] = [1., 2., 3.]
    mi = np.arange(len(me.polygons)) % 4; me.polygons.foreach_set('material_index', mi.astype(np.int32)); mats[1].pass_index = 9; o2 = add(sc, 'Other', me, (5, 0, 0)); o2['prop'] = 4.
    render(); s = recorded(); a = s.instances[by_name(s, o.name)[0]]; m = s.meshes[int(a['mesh'])]; me.calc_loop_triangles(); tl = np.array([t.loops[:] for t in me.loop_triangles]).ravel(); tp = np.array([t.polygon_index for t in me.loop_triangles]); A = m['attrs']
    ok = {'Second': (1, v.reshape(-1, 2)[tl]), 'face': (2, fv[tp][:, None]), 'vert': (0, vv.reshape(-1, 3)), 'int': (0, np.arange(len(me.vertices))[:, None])}
    bad = [n for n, (d, x) in ok.items() if n not in A or A[n][0] != d or not np.allclose(A[n][1], x)]; lin = np.array([c.data[int(i)].color[:] for i in tl]); bad += ['Col'] if not np.allclose(A['Col'][1], lin, atol=1e-6) else []
    check('attributes by domain and type', not bad and 'unused' not in A and 'edge' not in A and m['uv'] == 'UVMap' and 'UVMap' in A, bad or sorted(A)); check('material slots per triangle', (m['mat'] == mi[tp]).all() and a['materialCount'] == 3)
    t = s.table[a['materialOffset']:][:3]; check('empty slot gets the default material, pass index', s.materials[int(t[1])]['passIndex'] == 9 and int(t[2]) not in (int(t[0]), int(t[1])))
    b = s.instances[by_name(s, 'Other')[0]]; check('object properties per object', a['mesh'] == b['mesh'] and [s.instance_attrs['@object:prop'][by_name(s, x)[0]].tolist() for x in (o.name, 'Other')] == [[1, 2, 3, 1], [4, 4, 4, 1]])


def lights():
    sc = reset(); camera(sc); exp = {}
    def mk(name, t, **kw):
        l = bpy.data.lights.new(name, t); [setattr(l, k, v) for k, v in kw.items()]; return add(sc, name, l, (len(exp), 0, 3))
    mk('Point', 'POINT', energy=100, color=(1, .5, .25), exposure=1, shadow_soft_size=.3); mk('Spot', 'SPOT', energy=50, spot_size=1.2, spot_blend=.3, use_shadow=False, use_square=True); mk('Sun', 'SUN', energy=3, angle=.02)
    mk('Rect', 'AREA', energy=10, shape='RECTANGLE', size=2, size_y=3, spread=1.5, normalize=False).scale = (2, 1, 1); mk('Disk', 'AREA', energy=10, shape='DISK', size=2, use_temperature=True, temperature=3000, diffuse_factor=.5); mk('Portal', 'AREA').data.cycles.is_portal = True
    h = mk('HiddenLight', 'POINT'); h.hide_render = True; mk('NoDiffuse', 'POINT').visible_diffuse = False; render(); s = recorded(); L = s.lights; P = [l for l in L if l['flags'] & 256]; L = [l for l in L if not l['flags'] & 256]; check('light count (hidden skipped, the portal marked as one, without power)', len(L) == 6 and [(l['type'], l['power']) for l in P] == [(2, 0)], (len(L), len(P)))
    p, sp, su, r, d, nd = L; T = bpy.data.lights['Disk'].temperature_color
    check('point: power, exposure, radius', p['type'] == 0 and p['power'] == 100 and np.allclose(p['color'], (2, 1, .5)) and abs(p['radius'] - .3) < 1e-6 and p['flags'] & 1 and p['normalize'] == 1)
    check('spot: cone, shadow flag', sp['type'] == 1 and abs(sp['spotSize'] - 1.2) < 1e-6 and abs(sp['spotBlend'] - .3) < 1e-6 and not sp['flags'] & 1 and sp['flags'] & 32); check('sun', su['type'] == 4 and su['power'] == 3 and abs(su['angle'] - .02) < 1e-6)
    check('area: size, spread, normalize, matrix scale', r['type'] == 2 and (r['sizeX'], r['sizeY'], r['normalize']) == (2, 3, 0) and abs(r['spread'] - 1.5) < 1e-6 and r['matrix'][0] == 2 and d['type'] == 3 and d['sizeX'] == d['sizeY'] == 2)
    check('temperature, factors, visibility', np.allclose(d['color'], T[:]) and d['factors'] == [.5, 1, 1, 1] and nd['mask'] & 2 == 0 and nd['mask'] & 4 and p['mask'] & 1 == 0, d['color'])
    # radiance through the formulas of docs/INTERFACES.md versus Blender's own light area
    a = bpy.data.lights['Disk'].area(matrix_world=bpy.data.objects['Disk'].matrix_world); ours = 10 / (math.pi * (math.pi * d['sizeX'] * d['sizeY'] / 4)); check('area light radiance formula', abs(ours - 10 / (math.pi * a)) < 1e-5 * ours, (ours, a))


def cameras():
    from tambora.export import camera as K
    rng = np.random.default_rng(3); worst = 0; n = 0; dg = bpy.context.evaluated_depsgraph_get(); sc = reset(); co = camera(sc); cam = co.data
    for t in ('PERSP', 'ORTHO'):
        for fit in ('AUTO', 'HORIZONTAL', 'VERTICAL'):
            for (w, h) in ((640, 360), (300, 500)):
                for asp in ((1, 1), (2, 1), (1, 1.5)):
                    cam.type, cam.sensor_fit, cam.lens, cam.sensor_width, cam.sensor_height, cam.shift_x, cam.shift_y, cam.ortho_scale = t, fit, 35, 32, 18, .13, -.21, 5.5; co.scale = (1, 2, 3); co.location = (1, -5, 2); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
                    P = co.calc_matrix_camera(dg, x=w, y=h, scale_x=asp[0], scale_y=asp[1]); v = K.from_object(co, w, h, asp, (0., 1., 0., 1.)); V = np.array(v.matrix.inverted()); l, r, b, u = v.frustum
                    for q in rng.normal(size=(20, 3)) * 2:
                        c = V @ (*q, 1); clip = np.array(P) @ c; ndc = clip[:2] / clip[3]; d = -c[2] if t == 'PERSP' else 1; s_ = np.array([(c[0] / d - l) / (r - l), (c[1] / d - b) / (u - b)]) * 2 - 1
                        if abs(d) > .5: worst = max(worst, np.abs(s_ - ndc).max() / max(1, np.abs(ndc).max())); n += 1
    check('frustum equals calc_matrix_camera', worst < 1e-4 and n > 300, f'{n} points, worst error {worst:.2e}')
    cam.type = 'PERSP'; cam.dof.use_dof = True; cam.dof.aperture_fstop = 2; f = add(sc, 'Focus', None, (0, 3, 0)); cam.dof.focus_object = f; cam.dof.aperture_blades = 6; co.rotation_euler = (math.pi / 2, 0, 0); co.location = (0, -5, 0); co.scale = (1, 1, 1); render(); c = recorded().camera
    check('depth of field', abs(c['focusDist'] - 8) < 1e-4 and abs(c['lensRadius'] - .035 / 4) < 1e-7 and c['blades'] == 6 and recorded().settings['hasDof'] == 1, (c['focusDist'], c['lensRadius']))
    cam.dof.use_dof = False; cam.type = 'PANO'; seen = []
    for pt in ('EQUIRECTANGULAR', 'FISHEYE_EQUIDISTANT', 'FISHEYE_EQUISOLID', 'MIRRORBALL', 'CENTRAL_CYLINDRICAL'): cam.panorama_type = pt; render(); seen.append(recorded().camera['type'])
    check('panorama types', seen == [2, 3, 4, 5, 2], seen)


tambora.unregister if False else None
def instance_attributes():
    """Attributes stored on geometry nodes instances, per instance and without extra meshes; 10,000 instances stay quick."""
    import instancing as I
    sc = reset(); camera(sc); bpy.ops.mesh.primitive_cube_add(size=.5); cube = bpy.context.object; cube['extra'] = .25; cube.name = 'Cube'; m = bpy.data.materials.new('A'); cube.data.materials.append(m); nt = m.node_tree
    for n, k in (('tint', 'INSTANCER'), ('number', 'INSTANCER'), ('row', 'INSTANCER'), ('extra', 'INSTANCER'), ('host', 'INSTANCER'), ('extra', 'OBJECT')): x = nt.nodes.new('ShaderNodeAttribute'); x.attribute_name = n; x.attribute_type = k
    for how, nx, ny in (('plain', 100, 100), ('id', 6, 5), ('beside', 6, 5), ('nested', 6, 5)):
        o = I.field(nx, ny, cube, how); o.location = (3, 4, 5); o['host'] = [1., 2.]; sc.collection.objects.link(o); st = render(); s = recorded(); sel = by_name(s, 'Cube'); sel = sel[(s.instances['flags'][sel] & 8) > 0]; A = {k: v[sel] for k, v in s.instance_attrs.items()}
        t, num = I.expected(s.instances['matrix'][sel], (3, 4, 5)); t2 = t.copy(); t2[:, 1:] = (t[:, :1] if how == 'nested' else t[:, 1:]); t2[:, 1] = 0 if how == 'nested' else t[:, 1]; near = lambda a, b: np.abs((a - b + .5) % 1 - .5).max()
        check(f'instance attributes, {how}', len(sel) == nx * ny and near(A['@instancer:tint'][:, :3], t2) < 1e-4 and np.abs(A['@instancer:number'][:, 0] - num).max() < 1e-5, (len(sel), near(A['@instancer:tint'][:, :3], t2), np.abs(A['@instancer:number'][:, 0] - num).max()))
        if how == 'nested': check('outer level', np.allclose(A['@instancer:row'][:, 0], s.instances['matrix'][sel][:, 7] - 4, atol=1e-5))
        if how == 'plain': check('fall back to host and object properties', (A['@instancer:host'] == (1, 2, 0, 1)).all() and (A['@instancer:extra'] == (.25, .25, .25, 1)).all() and (A['@object:extra'][:, 0] == .25).all() and np.isnan(A['@instancer:row']).all() and len(s.meshes) <= 2, (A['@instancer:host'][0], A['@instancer:extra'][0], A['@object:extra'][0], A['@instancer:row'][0], len(s.meshes))); check('10,000 instances in ms', st['seconds'] < 1, f"sync {st['seconds'] * 1000:.0f} walk {st['walk'] * 1000:.0f} finish {st['finish'] * 1000:.0f}")
        bpy.data.objects.remove(o)
    # a collection with other objects and a hidden one around the object that makes the instances; instanced by geometry nodes and by an empty
    col = bpy.data.collections.new('C'); sub = bpy.data.collections.new('Sub'); col.children.link(sub); inner = I.field(6, 5, cube); sub.objects.link(inner); none = bpy.data.objects.new('Plain', cube.data); col.objects.link(none); hid = bpy.data.objects.new('Hidden', cube.data); hid.hide_render = True; col.objects.link(hid)
    for how in ('nodes', 'empty'):
        if how == 'nodes': o = I.field(1, 3, col, 'collection', 50.)
        else: o = bpy.data.objects.new('E', None); o.instance_type = 'COLLECTION'; o.instance_collection = col
        sc.collection.objects.link(o); render(); s = recorded(); sel = by_name(s, 'Cube'); sel = sel[(s.instances['flags'][sel] & 8) > 0]; A = {k: v[sel] for k, v in s.instance_attrs.items()}; M = s.instances['matrix'][sel]; row = np.round(M[:, 7] / 50) * 50; M[:, 7] -= row; t, num = I.expected(M, (0, 0, 0)); near = np.abs((A['@instancer:tint'][:, :3] - t + .5) % 1 - .5).max()
        check(f'instances inside a collection instanced by {how}', len(sel) == (90 if how == 'nodes' else 30) and near < 1e-4 and np.abs(A['@instancer:number'][:, 0] - num).max() < 1e-5 and (how == 'empty' or np.allclose(A['@instancer:row'][:, 0], row)), (len(sel), near)); bpy.data.objects.remove(o)
    # two particle systems of one emitter show the same object; their settings answer first, then the emitter
    bpy.ops.mesh.primitive_plane_add(size=4); o = bpy.context.object; o['host'] = 7.
    for k in range(2): o.modifiers.new(f'P{k}', 'PARTICLE_SYSTEM'); p = o.particle_systems[k].settings; p.count, p.frame_start, p.frame_end, p.render_type, p.instance_object, p.physics_type = 5 + k, 1, 1, 'OBJECT', cube, 'NO'; p['number'] = 1. + k; p['host'] = 3.; del p['host']
    sc.frame_set(2); render(); s = recorded(); sel = by_name(s, 'Cube'); sel = sel[(s.instances['flags'][sel] & 8) > 0]; v, n = np.unique(s.instance_attrs['@instancer:number'][sel][:, 0], return_counts=True)
    check('particle settings, then the emitter', v.tolist() == [1, 2] and n.tolist() == [5, 6] and (s.instance_attrs['@instancer:host'][sel][:, 0] == 7).all(), (v.tolist(), n.tolist()))


run(register_cycle, lighting_settings, instance_attributes, struct_sizes, hashes, object_types, mesh_attributes, lights, cameras)
