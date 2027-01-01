"""Shader preparation (shaders.py) with the recording library: what is asked for after edits, a loaded file and the operator, and what is not.
Background Blender runs no timers: the test calls what the timers would call."""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tambora import shaders, fake_lib, binding as B

tambora.register()


def scene():
    sc = reset(); sc.tambora.tier = 'FULL'; camera(sc)
    m = bpy.data.materials.new('M'); m.use_nodes = True; o = add(sc, 'Cube', bpy.data.meshes.new('Cube')); o.data.materials.append(m)
    add(sc, 'Lamp', bpy.data.lights.new('Lamp', 'POINT')); bpy.context.view_layer.update(); return sc, m


def plans(): return fake_lib.instance.shader_plans if fake_lib.instance else []


def settle(dg=True):
    """An edit pause: what _depsgraph noted is worked out (the timer would call _settle)."""
    if dg: bpy.context.view_layer.update()
    shaders.S.last_edit = time.monotonic() - 1; shaders._settle(); shaders.wait(30)


def compiles():
    n = [0]; vm = shaders.__dict__  # count compiler runs through the material compiler module
    from tambora.export import materials
    real = materials.load_vm
    def counted():
        v = real()
        class W:
            def __getattr__(self, k):
                f = getattr(v, k)
                if k.startswith('compile_'):
                    def g(*a, **kw): n[0] += 1; return f(*a, **kw)
                    return g
                return f
        return W()
    materials.load_vm = counted; return n


def edits():
    sc, m = scene(); n = compiles(); shaders._loaded(); shaders._read_file(sc)  # the timer steps of a loaded file, run at once:
    shaders._file_done(sc, bpy.context.view_layer); shaders.wait(30)
    first = [p for p in plans() if 'tier' in p]; check('a loaded file asks for F12 and the viewport', len(first) == 2 and first[0]['priority'] == shaders.PRIO_FINAL and first[1]['priority'] == shaders.PRIO_LIVE and first[0]['tier'] == 2, first)
    check('F12 plan: a final render; the viewport: real time', first and first[0]['flags'] & B.TB_PLAN_FINAL and first[1]['flags'] & B.TB_PLAN_LIVE, [hex(p['flags']) for p in first])
    check('the materials of the scene are in the plan (material, default)', first and len(first[0]['materials']) == 2, first and first[0]['materials'])
    code = [f for f, _ in B.tbShaderMaterial._fields_].index('code'); check('every material comes with its program, for the instructions it uses', first and all(len(q[code]) >= 4 and q[code + 1] * 4 == len(q[code]) for q in first[0]['materials']))
    check('... which are known afterwards; no shader holds more than them', shaders.S.known and not shaders.S.wide and not getattr(fake_lib.instance, 'shader_floor', 0), hex(shaders.S.known))
    check('no portal: shaders without the code for portals', first and not any(p['flags'] & B.TB_PLAN_PORTALS for p in first))
    l = bpy.data.lights.new('Portal', 'AREA'); l.cycles.is_portal = True; o = add(sc, 'Portal', l); shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle(); last = [p for p in plans() if 'tier' in p][-2:]
    check('a light portal: shaders with it', len(plans()) > len(first) and all(p['flags'] & B.TB_PLAN_PORTALS for p in last), [hex(p['flags']) for p in last]); bpy.data.objects.remove(o); shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle()
    k = len(plans()); c = n[0]
    m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .77; shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle()
    check('an edit of values only: no program compiled, nothing queued', n[0] == c and len(plans()) == k, f'{n[0] - c} compiles, {len(plans()) - k} plans')
    t = m.node_tree; tex = t.nodes.new('ShaderNodeTexVoronoi'); t.links.new(tex.outputs['Distance'], t.nodes['Principled BSDF'].inputs['Roughness'])
    shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle()
    new = plans()[k:]
    check('a new node: the material is compiled again, once', n[0] - c == 1, n[0] - c)
    check('... and its variants are queued as an edit', len(new) == 2 and all(p['priority'] == shaders.PRIO_EDIT for p in new), new)
    check('... with the node family of the new node', new and new[0]['materials'] != first[0]['materials'], new and new[0]['materials'])
    check('... and from now on the shaders hold every instruction, so that the next new node needs none', shaders.S.wide and getattr(fake_lib.instance, 'shader_floor', 0) == (1 << 128) - 1, (shaders.S.wide, hex(shaders.S.known), hex(getattr(fake_lib.instance, 'shader_floor', 0)), [hex(o) for o in shaders.S.opcodes.values()]))
    check('a group per plan, so that a later edit drops what is no longer needed', new and {p['group'] for p in new} == {1, 2}, new)
    ms = [x[0] for x in shaders.S.spent]; info = f'{len(ms)} edits worked out, main thread {max(ms):.2f} ms at most' if ms else ''
    print('INFO\tshader preparation:', info, flush=True)
    check('working out an edit takes little time on the main thread (small scene)', ms and max(ms) < 20, info)
    k = len(plans()); sc.render.engine = 'BLENDER_WORKBENCH'
    tex.feature = 'F2'; shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle()
    check('another render engine: nothing prepared', len(plans()) == k, len(plans()) - k)
    sc.render.engine = 'TAMBORA'; shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get())
    check('Tambora becomes the render engine: the whole scene is read again', shaders.S.whole)
    shaders.S.whole = False; shaders.S.dirty.clear()


def switch():
    sc, m = scene(); k = len(plans()); real = shaders.prefs
    class Off: background_shaders = False
    shaders.prefs = lambda: Off  # the tests load the add-on without enabling it in the preferences
    try: m.node_tree.nodes.new('ShaderNodeTexNoise'); shaders._depsgraph(sc, bpy.context.evaluated_depsgraph_get()); settle()
    finally: shaders.prefs = real
    check('preparation turned off: nothing is prepared after edits', len(plans()) == k, plans()[k:])
    check('the preferences have the switch, on by default', shaders.TamboraPreferences.__annotations__['background_shaders'].keywords['default'] is True)


def operator():
    sc, m = scene(); k = len(plans()); r = bpy.ops.tambora.prepare_shaders(wait=True); new = plans()[k:]
    check('Prepare Shaders Now: the general set and the scene', r == {'FINISHED'} and any(p.get('general') for p in new) and any(p.get('tier') == 2 for p in new), new)
    shaders._poll(); check('status after it: no work left', shaders.status() is None, shaders.status())


def lifecycle():
    from unittest.mock import patch
    from tambora import context
    ctx = shaders.S.ctx
    shaders._read_file(bpy.context.scene)
    step = shaders.S.step
    shaders.unregister()
    check('unregister releases the shader context and file timer', not ctx.h and not bpy.app.timers.is_registered(step))
    shaders.register()
    with patch.object(context, 'Context', side_effect=RuntimeError('no device')):
        shaders.prepare_general()
        check('failed startup is reported to command line callers', not shaders.wait(10) and shaders.S.failed == 'no device')
    shaders.prepare_general()
    check('preparation can retry after failed startup', shaders.wait(10) and shaders.S.ctx is not None)


def compiling():
    """A compile in the driver cannot be stopped: nobody waits for one."""
    from tambora import context
    f = fake_lib.instance; n = len(f.scenes); f.compiling = 2; c = context.Context(); c.close()
    check('a context with a compile under way is destroyed later', len(f.scenes) == n + 1 and len(context._late) == 1 and context._reap() == .5 and bpy.app.timers.is_registered(context._reap), (len(f.scenes), n))
    f.compiling = 0; check('... as soon as the driver is done', context._reap() is None and len(f.scenes) == n and not context._late, len(f.scenes))
    f.compiling = 1; c = context.Context(); c.close(leaving=True); check('Blender quits: it is left behind', len(f.scenes) == n + 1 and not context._late and not c.h, len(f.scenes)); f.compiling = 0; f.scenes.popitem()
    c = context.Context(); c.close(); check('nothing to wait for: destroyed at once', len(f.scenes) == n and not context._late, len(f.scenes))


def windows():
    """Windows: the context is made on the calling (main) thread, at once, and kept when the queue is empty (Wine deadlocks otherwise)."""
    from unittest.mock import patch
    import threading
    shaders.unregister(); shaders.register()
    made = []
    from tambora import context
    real = context.Context
    def spy(*a, **kw): made.append(threading.current_thread() is threading.main_thread()); return real(*a, **kw)
    with patch.object(shaders, 'MAIN_THREAD_DEVICE', True), patch.object(context, 'Context', side_effect=spy):
        shaders.prepare_general()
        check('Windows: the shader context is made on the main thread, at once', made == [True] and shaders.S.ctx is not None and shaders.S.worker is None, made)
        shaders.wait(10); shaders.S.idle_since = time.monotonic() - 10; shaders._poll(); shaders._poll()
        check('Windows: the context is kept while the queue is empty', shaders.S.ctx is not None and shaders.S.ctx.h)
        shaders.prepare_general(); shaders.wait(10)
        check('Windows: later work reuses it', made == [True], made)


def shader_to_rgb():
    from tambora import vm, npr
    sc, m = scene()
    tree = m.node_tree
    tree.nodes.clear()
    new = tree.nodes.new
    link = tree.links.new
    diffuse = new('ShaderNodeBsdfDiffuse')
    convert = new('ShaderNodeShaderToRGB')
    ramp = new('ShaderNodeValToRGB')
    emission = new('ShaderNodeEmission')
    output = new('ShaderNodeOutputMaterial')
    output.target = 'EEVEE'
    link(diffuse.outputs[0], convert.inputs[0])
    link(convert.outputs['Color'], ramp.inputs['Fac'])
    link(ramp.outputs['Color'], emission.inputs['Color'])
    link(emission.outputs[0], output.inputs['Surface'])
    lamp = npr.Lamp('SUN', (0., 0., 0.), (0., 0., 1.), (1., 1., 1.), True)
    state = npr.State(True, 0., (lamp,))
    lit = vm.compile_material(m, scene=sc, npr=state)
    dark = vm.compile_material(m, scene=sc, npr=state._replace(lamps=()))
    check('EEVEE Shader to RGB uses the light snapshot', lit.npr_key == state and not lit.warnings, lit.warnings)
    check('removing a light changes the compiled ramp material', not np.array_equal(lit.code, dark.code))


run(edits, switch, operator, lifecycle, compiling, windows, shader_to_rgb)
