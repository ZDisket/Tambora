"""Viewport sync and readback contract on the recording library, without a GPU or window."""
import concurrent.futures as futures
import os
import sys
from unittest.mock import MagicMock, patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tambora import context, properties, viewport
from tambora.util import uid
from tambora.export import Exporter, camera as view_camera


def viewport_sync():
    sc = reset()
    cam = camera(sc)
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    ctx = context.Context()
    try:
        ex = Exporter(ctx)
        ex.use_sums = False
        def sync(updated):
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ex.sync(dg, lambda: view_camera.from_object(cam, 65, 49, (1, 1), (0, 1, 0, 1)), updated=updated)
            return ex.last_instances.which[0]

        first = sync(None)
        cube.location.y = 3
        moved = sync({('moved', uid(cube))})
        check('transform updates reuse viewport mesh records', first is moved and ex.stats['uploaded_meshes'] == 0)
        check('motion keeps current and previous transforms', ex.array['matrix'][0, 7] == 3 and ex.array['matrixPrev'][0, 7] == 0)
        ex.settle()
        check('stationary view clears motion once', np.array_equal(ex.array['matrixPrev'], ex.array['matrix']))
        cube.pass_index = 9
        check('updated objects invalidate their records', sync({uid(cube)}) is not moved and ex.array['passObject'][0] == 9)
        st = properties.build(sc, bpy.context.view_layer, 65, 49, viewport=True)
        ctx.prepare()
        check('viewport preparation is independent of final preparation', ctx.prepare_view(st) == 0)
        st.flags |= properties.FR_TRANSPARENT_FILM  # so that alpha is sent too
        ctx.begin(st)
        ctx.samples(1)
        ctx.end()
        rgba = np.empty((49, 65, 4), np.float16)
        ctx.read_view(rgba)
        full = ctx.read(0, 65, 49, 4).reshape(rgba.shape)
        check('binary16 viewport matches combined RGBA', np.array_equal(rgba, full.astype(np.float16)))
        # Exercise the reusable upload buffer on odd dimensions without a GPU context.
        gpu = MagicMock()
        with patch.dict(sys.modules, gpu=gpu), patch.object(viewport, '_shader', {False: MagicMock(), True: MagicMock()}):
            screen = viewport.Screen()
            screen.fetch(ctx, 65, 49)
            shown = screen.fetch(ctx, 65, 49, keep=True); sent = gpu.types.GPUStorageBuf.return_value.update.call_args[0][0]
            want = np.maximum(rgba.astype(np.float32), 0)  # the format has no negative light, a rendered picture neither
            top = want[..., :3].max(-1, keepdims=True); off = np.abs(shown.astype(np.float32) - want)
            check('odd viewport upload is aligned and preserves all pixels, to 0.2 % of the largest channel',
                  memoryview(sent).nbytes % 16 == 0 and memoryview(sent).nbytes <= 65 * 49 * 5 + 32 and shown.shape == rgba.shape and bool((off[..., :3] <= top / 490 + 1e-6).all()) and float(off[..., 3].max()) <= .5 / 255 + 1e-3)
            check('redraw reuses the storage buffer and texture',
                  gpu.types.GPUStorageBuf.call_count == gpu.types.GPUTexture.call_count == 1 and
                  gpu.types.GPUStorageBuf.return_value.update.call_count == 1)
        try: ctx.read_view(rgba[:-1])
        except ValueError: check('readback rejects a short buffer', True)
        else: check('readback rejects a short buffer', False)
    finally:
        ctx.close()


def edits():
    """After every kind of edit the short way (Exporter._reread) must send what reading the whole scene sends."""
    sc = reset(); cam = camera(sc); D = bpy.data; vl = bpy.context.view_layer
    def material(name, *attrs):
        m = D.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        for a in attrs: n = m.node_tree.nodes.new('ShaderNodeAttribute'); n.attribute_name = a; m.node_tree.links.new(n.outputs[0], b.inputs[0])
        return m, b
    m1, b1 = material('one'); m2, b2 = material('two'); m3, b3 = material('three', 'paint')
    bpy.ops.mesh.primitive_cube_add(); cube = bpy.context.object; cube.data.materials.append(m1); shared = D.objects.new('shared', cube.data); sc.collection.objects.link(shared); shared.location.x = 4
    bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 4, 0)); ball = bpy.context.object; ball.data.materials.append(m2); ball.modifiers.new('s', 'SUBSURF').levels = 1; child = D.objects.new('child', D.meshes.new_from_object(ball)); sc.collection.objects.link(child); child.parent = cube
    col = D.collections.new('group'); part = D.objects.new('part', child.data); col.objects.link(part); inst = [D.objects.new(f'inst{i}', None) for i in range(3)]
    for i, o in enumerate(inst): o.instance_type = 'COLLECTION'; o.instance_collection = col; o.location = i, -4, 0; sc.collection.objects.link(o)
    sun = D.objects.new('sun', D.lights.new('sun', 'POINT')); sc.collection.objects.link(sun); hidden = D.objects.new('hidden', cube.data); hidden.visible_camera = hidden.visible_diffuse = hidden.visible_glossy = hidden.visible_transmission = hidden.visible_shadow = hidden.visible_volume_scatter = False; sc.collection.objects.link(hidden)
    ctxs = [context.Context(), context.Context()]; exs = [Exporter(c) for c in ctxs]; ways = []; walks = []
    for e in exs: e.use_sums = False
    exs[1]._edited = lambda *a: None; reread, walk = exs[0]._reread, exs[0].walk
    exs[0]._reread = lambda *a: ((a[2] or a[3]) and ways.append('short'), reread(*a))[1]; exs[0].walk = lambda *a, **k: (walks.append(1), walk(*a, **k))[1]
    def state(e):
        a = e.array.copy(); mesh = {c.id: k for k, c in e.meshes.items()}; name = {v.id: k for k, v in e.materials.entries.items()}
        rows = [(mesh.get(int(r['mesh'])), *(name.get(int(e.table[int(r['materialOffset']) + j])) for j in range(int(r['materialCount'])))) for r in a]
        a['mesh'] = a['materialOffset'] = 0
        for i, r in enumerate(rows): a['materialOffset'][i] = 0
        q = Places(a); [a.__setitem__(f, 0) for f in q]
        return dict(instances=a.tobytes(), places=q, held=held(e), what=rows, lights=[bytes(l)[:] for l in e.light_list], codes={k: (v.prog.code.tobytes(), v.attrs) for k, v in e.materials.entries.items()}, need={k: (c.attrs, c.tris) for k, c in e.meshes.items()}, world=bytes(e.world_desc), warnings=e.warn.lines(), stats={k: e.stats[k] for k in ('instances', 'lights', 'meshes', 'triangles', 'instanced_triangles')})
    first = [True]
    def step(name, fn, short=None):
        def handler(s, dg):
            up = None if first[0] else Exporter.changes(dg)
            if not first[0] and not len(dg.updates): return
            for e in exs: e.sync(dg, lambda: view_camera.from_object(cam, 65, 49, (1, 1), (0, 1, 0, 1)), updated=up)
        ways.clear(); walks.clear(); bpy.app.handlers.depsgraph_update_post.append(handler)
        try: fn(); vl.update()
        finally: bpy.app.handlers.depsgraph_update_post.remove(handler)
        first[0] = False; a, b = (state(e) for e in exs); bad = [k for k in a if a[k] != b[k]]
        check(f'{name}: the same as reading everything', not bad, bad)
        if short == 'none': check(f'{name}: nothing is read', not ways and not walks, (ways, len(walks)))
        elif short is not None: check(f'{name}: ' + ('only the edit is read' if short else 'everything is read'), bool(ways) == short and bool(walks) != short, (ways, len(walks)))
    try:
        step('start', lambda: setattr(cube.location, 'z', .5))
        for z in (1, 2): step(f'move {z}', lambda: setattr(cube.location, 'z', z), True)
        step('move an instancer', lambda: setattr(inst[1].location, 'z', 3), True); step('move a subdivided object', lambda: setattr(ball.location, 'z', 1), True)
        step('move a lamp', lambda: setattr(sun.location, 'z', 5), True); step('lamp power', lambda: setattr(sun.data, 'energy', 50), True)
        step('mirror', lambda: setattr(cube.scale, 'x', -1), True); step('move the camera object', lambda: setattr(cam.location, 'x', 1), True)
        step('material value', lambda: setattr(b1.inputs['Roughness'], 'default_value', .2), True); step('material value again', lambda: setattr(b1.inputs['Roughness'], 'default_value', .3), True)
        step('material of a subdivided object', lambda: setattr(b2.inputs['Roughness'], 'default_value', .2), True); step('move after a material edit', lambda: setattr(shared.location, 'z', 1), True)
        step('pass index', lambda: setattr(cube, 'pass_index', 7), True); step('object colour', lambda: setattr(shared, 'color', (1, .5, .2, 1)), True)
        step('ray visibility', lambda: setattr(ball, 'visible_camera', False), True); step('not visible to any ray becomes visible', lambda: setattr(hidden, 'visible_camera', True), True); step('and invisible again', lambda: setattr(hidden, 'visible_camera', False), True)
        step('colour of an instanced object', lambda: setattr(part, 'color', (0, 1, 0, 1)), True); step('shadow catcher', lambda: setattr(cube, 'is_shadow_catcher', True))
        step('another material', lambda: cube.data.materials.__setitem__(0, m3)); step('attribute in use', lambda: setattr(b3.inputs['Roughness'], 'default_value', .1)); step('move with an attribute in use', lambda: setattr(cube.location, 'x', 2), True)
        step('levels of subdivision', lambda: setattr(ball.modifiers[0], 'levels', 2)); step('mesh edit', lambda: (setattr(cube.data.vertices[0].co, 'x', 3), cube.data.update())); step('move after a mesh edit', lambda: setattr(cube.location, 'y', 1), True)
        step('move a member of a collection', lambda: setattr(part.location, 'z', 2), True); step('and a new one', lambda: col.objects.link(D.objects.new('part2', child.data)), False); step('move it', lambda: setattr(D.objects['part2'].location, 'x', 1), True); step('and it is gone', lambda: col.objects.unlink(D.objects['part2']), False); step('a collection in it', lambda: col.children.link(D.collections.new('group2')), None); step('with something in it', lambda: D.collections['group2'].objects.link(D.objects['part2']), False); step('that moves', lambda: setattr(D.objects['part2'].location, 'y', 1), True); step('offset of a collection', lambda: setattr(col, 'instance_offset', (0, 0, 1)), True); step('once more', lambda: setattr(col, 'instance_offset', (0, 1, 1)), True); step('empty again', lambda: D.collections['group2'].objects.unlink(D.objects['part2']), False)
        step('hide', lambda: shared.hide_set(True), False); step('move while hidden', lambda: setattr(cube.location, 'y', 2), True); step('show', lambda: shared.hide_set(False), False)
        step('exclude from the view layer', lambda: setattr(part, 'hide_viewport', True), False); step('back', lambda: setattr(part, 'hide_viewport', False), False)
        step('new object', lambda: sc.collection.objects.link(D.objects.new('new', cube.data)), False); step('delete', lambda: D.objects.remove(D.objects['new']), False); step('move after a deletion', lambda: setattr(cube.location, 'y', 3), True)
        step('parent', lambda: setattr(shared, 'parent', ball), False); step('move the parent', lambda: setattr(ball.location, 'x', 1), True); step('swap the mesh', lambda: setattr(shared, 'data', child.data), False); step('move two at once', lambda: (setattr(ball.location, 'x', 2), setattr(inst[0].location, 'x', 9)), True)
        step('world colour', lambda: setattr(sc.world, 'color', (.2, .3, .4)) if sc.world else None); step('move after a world edit', lambda: setattr(cube.location, 'y', 4), True)
        for name, o, k, v in (('exposure', sc.view_settings, 'exposure', .5), ('film', sc.render, 'film_transparent', True), ('file name', sc.render, 'filepath', '/tmp/x'), ('a pass', vl, 'use_pass_z', True)): step(name, lambda: setattr(o, k, v), 'none')
        step('picture size', lambda: setattr(sc.render, 'resolution_x', 99), True); step('move after a setting', lambda: setattr(cube.location, 'y', 5), True); step('a setting and a move', lambda: (setattr(sc.view_settings, 'exposure', .1), setattr(cube.location, 'y', 6)), True); step('a setting and one hidden', lambda: (setattr(sc.view_settings, 'exposure', .2), shared.hide_set(True)), False); step('and shown', lambda: shared.hide_set(False), False)
        step('meshes off', lambda: setattr(vl, 'use_solid', False), False); step('meshes on', lambda: setattr(vl, 'use_solid', True), False); step('holdout', lambda: setattr(vl.layer_collection.children[0] if vl.layer_collection.children else vl.layer_collection, 'holdout', True)); step('simplify', lambda: setattr(sc.render, 'use_simplify', True), False)
        # A view reads a scene in pieces when it is opened. Whatever is edited on the way, and wherever that stops it, the end has to be what one read gives
        view = lambda: view_camera.from_object(cam, 65, 49, (1, 1), (0, 1, 0, 1)); late = lambda: D.objects['late']; stops = 0
        for n in (0, 1, 2, 3, 5, 8, 13, 21, 34):
            ctxs.append(context.Context()); e = Exporter(ctxs[-1]); e.use_sums = False; now = []; up = [None]
            def handler(s, dg):
                nonlocal stops
                if up[0] is not None and not len(dg.updates): return
                if now: now.pop().close(); up[0] = Exporter.changes(dg); stops += 1
                now.append(e.steps(dg, view, updated=up[0])); [next(now[0], None) for _ in range(n)]
                up[0] = set()
            bpy.app.handlers.depsgraph_update_post.append(handler)
            try:
                for fn in (lambda: setattr(cube.location, 'x', n), lambda: (setattr(cube.data.vertices[1].co, 'x', 4 + n), cube.data.update()), lambda: setattr(b1.inputs['Roughness'], 'default_value', .3 + n / 99), lambda: sc.collection.objects.link(D.objects.new('late', D.meshes.new_from_object(child))),
                           lambda: setattr(ball.modifiers[0], 'levels', 1 + n % 2), lambda: late().data.materials.append(m2), lambda: setattr(b3.inputs['Roughness'], 'default_value', .5 - n / 99), lambda: shared.hide_set(n % 2 == 0), lambda: D.objects.remove(late()), lambda: setattr(sun.data, 'energy', 60 + n)): fn(); vl.update()
            finally: bpy.app.handlers.depsgraph_update_post.remove(handler)
            for job in now[0]: job is None or futures.wait([job])
            ctxs.append(context.Context()); whole = Exporter(ctxs[-1]); whole.use_sums = False; whole.sync(bpy.context.evaluated_depsgraph_get(), view); a, b = state(e), state(whole)
            for x, y in ((a, e), (b, whole)): k = y.array.dtype.itemsize; q = x.pop('places'); x['instances'] = sorted((x['instances'][i * k:i * k + k], repr(r), *(q[f][i].tobytes() for f in q)) for i, r in enumerate(x.pop('what')))  # Blender lists them in another order after its next evaluation
            bad = [k for k in a if a[k] != b[k]]
            check(f'read in pieces of {n} steps with ten edits on the way: the same as reading everything', not bad and e.partial is None, bad)
        check('the edits came in the middle of it', stops == 72, stops)  # nine lengths, eight evaluations after the first: Blender reports no change for a material slot that nothing uses
        ctxs.append(context.Context()); e = Exporter(ctxs[-1]); e.use_sums = False; dg = bpy.context.evaluated_depsgraph_get(); r = e.steps(dg, view); [next(r) for _ in range(25)]; r.close(); read = len(e.partial); ups = []; count = e._extract; e._extract = lambda *a, **k: (ups.append(1), count(*a, **k))[1]; e.sync(dg, view, updated=set())
        check('what was read before the stop is not read again', read and len(ups) == len(e.meshes) - read, (read, len(ups), len(e.meshes)))
    finally:
        for c in ctxs: c.close()


def resolution():
    pace = viewport.Pace()
    pace.took(.08, 1.)
    pace.scale(True, 3)
    pace.took(.08, 1.)
    small = pace.scale(True, 3)
    pace.moved -= 1
    check('resolution recovers at rest', small < 1 and pace.scale(False, 3) == 1)
    check('real-time history keeps full resolution', all(pace.scale(True, t) == 1 for t in (1, 2)))


def animated_inputs():
    from types import SimpleNamespace
    from tambora.export.geometry import viewport_key
    reset()

    def update(block):
        event = SimpleNamespace(id=block, is_updated_transform=False, is_updated_geometry=True, is_updated_shading=False)
        return Exporter.changes(SimpleNamespace(mode='VIEWPORT', updates=[event]))

    geo = bpy.data.node_groups.new('Modifier', 'GeometryNodeTree')
    shader = bpy.data.node_groups.new('Shader', 'ShaderNodeTree')
    changed = update(geo)
    check('a modifier still triggers a walk without invalidating all shaders',
          uid(geo) in changed and 'walk' in changed and 'groups' not in changed)
    check('a shader group still invalidates materials', 'groups' in update(shader))

    me = bpy.data.meshes.new('Animated')
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2), (0, 2, 3)])
    me.materials.append(bpy.data.materials.new('A'))
    me.materials.append(bpy.data.materials.new('B'))
    me.attributes.new('mask', 'FLOAT', 'POINT')
    uv = me.uv_layers.new(name='uv').uv
    uv[0].vector, uv[1].vector = (0, 1), (1, 0)

    def key():
        me.update()
        return viewport_key(me, {'mask': True}, False)

    first = key()
    uv[0].vector, uv[1].vector = (1, 0), (0, 1)
    check('permuting UVs changes the key even with equal sums and sums of squares', first != key())
    uv[0].vector, uv[1].vector = (0, 1), (1, 0)
    check('restoring the UVs restores the key', first is not None and first == key())
    keys = [first]
    me.vertices[0].co.x += .025
    keys.append(key())
    me.attributes['mask'].data[0].value = .125
    keys.append(key())
    me.polygons[1].material_index = 1
    keys.append(key())
    for normal in [(.1, 0, .995), (0, .1, .995)]:
        me.normals_split_custom_set([normal] * 6)
        keys.append(key())
    me.flip_normals()
    keys.append(key())
    check('position, attributes, material index, custom normals and winding invalidate a mesh', len(set(keys)) == len(keys))


tambora.register()
try: run(viewport_sync, edits, resolution, animated_inputs)
finally: tambora.unregister()
