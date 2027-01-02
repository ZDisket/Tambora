"""Shader preparation, as games do it: pipelines compile in the background into the library's disk cache, so that F12 and the viewport find them ready.

What is prepared, highest priority first (the library's queue; a render that starts meanwhile compiles what it lacks on its own thread):
- edits: when material, world or light nodes or render settings change and the edits pause for half a second, the variants the scene now needs.
  Only programs whose node structure changed are compiled again by the material compiler (vm.py), nothing when only values change; variants an
  earlier edit asked for and are no longer needed are dropped from the queue.
- a file that is loaded, or Tambora becoming the render engine: the variants of the scene, F12 in Quality first, then the viewport.
- on an explicit Prepare Shaders Now request: the general set for other files, once per library and driver.
The work runs on a separate context of the library (a Vulkan device without a scene), closed again when the queue is empty.
On Windows the context is made on Blender's main thread and kept until Blender closes: under Wine, a Vulkan instance made on another thread
while the main thread presents its window deadlocks inside DXGI (the Vulkan loader sorts adapters through it), and the package check runs there."""
import atexit, sys, threading, time, hashlib
from collections import deque
import ctypes as C
import bpy
from . import binding as B, context
from .util import NONE, uid

PRIO_EDIT, PRIO_FINAL, PRIO_LIVE = 2, 3, 4
PAUSE = 0.5   # seconds without edits before the needed variants are worked out
BUDGET = 0.004  # seconds of the main thread per timer call when a whole file is read
GROUP_SCENE = 1
MAIN_THREAD_DEVICE = sys.platform == 'win32'  # see above: made once on the main thread, like the render engine's own context


def prefs():
    a = bpy.context.preferences.addons.get(__package__)
    return a.preferences if a is not None else None


def enabled():
    p = prefs(); return p is None or p.background_shaders


class _State:
    def __init__(self):
        self.lock = threading.RLock(); self.ctx = None; self.making = False; self.failed = None; self.todo = []  # calls waiting for the context
        self.programs = {}  # (kind, uid) -> (structure key, tbShaderMaterial values with the code as bytes)
        self.opcodes = {}   # (kind, uid) -> bits of the instructions the program may use
        self.known = 0; self.wide = False  # instructions of the file as it was read; wide: an edit brought others, see _widen()
        self.dirty = set(); self.groups = False; self.objects = True; self.blocks = {}; self.touched = set(); self.sigs = {}; self.settings = False; self.sent = None; self.whole = False; self.last_edit = 0.; self.timer = False; self.engine = {}; self.status = None; self.idle_since = None
        self.worker = self.step = None; self.card = ''  # the card the context is for
        self.spent = deque(maxlen=128)  # main-thread milliseconds per worked-out edit (tests)


S = _State()


# the context ------------------------------------------------------------------------------------------------------------------
def _with_ctx(fn):
    """Runs fn(ctx) now when the context exists, else after it was made on another thread (making a device takes a moment)."""
    def submit(c, request):
        try: request(c)
        except B.TamboraError as e: S.failed = str(e); S.sent = None

    def make(path, card):
        while True:
            try: c = context.Context(card=card, cache=path)
            except Exception as e:
                with S.lock:
                    if S.card != card: card = S.card; continue
                    S.failed = str(e); S.sent = None; S.making = False; S.todo.clear()
                return
            with S.lock:
                if S.card == card: break
                card = S.card  # another was chosen meanwhile
            c.close()
        with S.lock:
            S.ctx, S.making, todo, S.todo = c, False, S.todo, []
            for request in todo: submit(c, request)

    with S.lock:
        if not S.making: S.failed = None
        if S.ctx is not None: submit(S.ctx, fn); _poll_soon(); return
        S.todo.append(fn)
        if S.making: return
        S.making = True; S.card = context.chosen_card()
        if MAIN_THREAD_DEVICE:
            make(context.cache_dir(), S.card); _poll_soon(); return
        try:
            # Blender's user_resource and preferences must be queried on the main thread.
            S.worker = threading.Thread(target=make, args=(context.cache_dir(), S.card), name='tambora shaders', daemon=True)
            S.worker.start()
        except Exception as e:
            S.failed = str(e); S.sent = S.worker = None; S.making = False; S.todo.clear()
            return
    _poll_soon()


def _close():
    """No Blender API here. Runs when the add-on is switched off, which Blender does when it quits, and when Python exits without that."""
    global S
    with S.lock: S.todo.clear()
    if S.worker is not None: S.worker.join()
    if S.ctx is not None: S.ctx.close(leaving=True)
    S = _State()


def _status(c):
    st = B.make('tbShaderStatus'); B.call('tbShadersStatus', c.h, C.byref(st)); return st


def status():
    """(done, total, running) of the queue, or None when nothing is prepared; general: (ready, total) of the general set once known."""
    return S.status


def _poll():
    """Status for the interface; closes the context when the queue is empty (its video memory is free again)."""
    with S.lock:
        c = S.ctx
        if c is None: S.status = None; return None if not S.making else 0.5
        try: st = _status(c)
        except B.TamboraError as e:
            S.failed = str(e); c.close(); S.ctx = S.sent = S.status = None
            return None
        busy = st.queued + st.running > 0
        S.status = dict(done=st.done, total=st.total, running=st.running, queued=st.queued, failed=st.failed, general=(st.generalReady, st.generalTotal), disk=st.diskBytes) if busy else None
        S.general = (st.generalReady, st.generalTotal)
        if not busy and not S.todo:
            S.idle_since = S.idle_since or time.monotonic()
            if time.monotonic() - S.idle_since > 2 and not MAIN_THREAD_DEVICE: c.close(); S.ctx = None; S.idle_since = None
        else: S.idle_since = None
    _redraw()
    if MAIN_THREAD_DEVICE and S.ctx is not None and S.status is None and not S.todo: return None  # kept while idle: _with_ctx polls again
    return 0.5 if S.ctx is not None or S.making else None


def _poll_soon():
    if not bpy.app.timers.is_registered(_poll): bpy.app.timers.register(_poll, first_interval=0.5, persistent=True)


def _redraw():
    wm = getattr(bpy.context, 'window_manager', None)
    for w in (wm.windows if wm else ()):
        for a in w.screen.areas:
            if a.type in ('PROPERTIES', 'PREFERENCES'): a.tag_redraw()


def wait(timeout=None):
    """Blocks until the queue is empty (command line). -> True when it is."""
    t0 = time.monotonic()
    while True:
        with S.lock:
            if S.failed: return False
            if S.ctx is not None and not S.todo:
                st = _status(S.ctx)
                if st.queued + st.running == 0: return st.failed == 0
                print(f'Tambora: preparing shaders {st.done} of {st.total}', flush=True)
            elif not S.making: return not S.todo
        if timeout is not None and time.monotonic() - t0 > timeout: return False
        time.sleep(1)


# what a scene needs ------------------------------------------------------------------------------------------------------------
def _dummy_slot(*_): return 0, 4  # texture 0, opaque: no image is loaded; the instructions differ, the kernels that run them do not


def _structure(block):
    """Key of what decides the kind of program, not its values: node types, enumerations and switches, links. Cheap next to compiling."""
    t = getattr(block, 'node_tree', None)
    if t is None or not getattr(block, 'use_nodes', True): return None
    h = hashlib.blake2b(digest_size=16); seen = set()
    def tree(t):
        if t.as_pointer() in seen: return
        seen.add(t.as_pointer()); h.update(t.bl_idname.encode())
        for n in t.nodes:
            h.update(n.bl_idname.encode()); h.update(b'm' if n.mute else b'n')
            for p in n.bl_rna.properties:
                if p.type in ('ENUM', 'BOOLEAN') and not p.is_readonly and p.identifier not in ('select', 'show_options', 'show_preview', 'hide', 'show_texture', 'mute'):
                    try: h.update(repr(getattr(n, p.identifier)).encode())
                    except Exception: pass
            for s in n.inputs:
                if s.is_linked: h.update(s.identifier.encode())
                elif s.type in ('SHADER',): h.update(b's')
                else:  # a value of zero can remove a lobe (weights, subsurface): its being zero is structure, the value is not
                    v = getattr(s, 'default_value', None)
                    try: z = (v == 0) if isinstance(v, (int, float)) else None
                    except Exception: z = None
                    h.update(b'0' if z else b'1')
            g = getattr(n, 'node_tree', None)
            if g is not None: tree(g)
        for l in t.links: h.update(f'{l.from_node.name}.{l.from_socket.identifier}>{l.to_node.name}.{l.to_socket.identifier}{l.is_muted}'.encode())
    tree(t); return h.digest()


def _program(block, kind, scene, check=True):
    """tbShaderMaterial values of a program, compiled again only when its structure changed. check False: the last values when there are any."""
    from .export.materials import Compiled, load_vm
    k = (kind, uid(block) if block is not None else 0); old = S.programs.get(k)
    if old is not None and not check: return old[1]
    key = _structure(block) if block is not None else b'default'
    if old is not None and old[0] == key and key is not None: return old[1]
    vm = load_vm(); f = {'material': vm.compile_material, 'world': vm.compile_world, 'light': vm.compile_light}[kind]
    try: p = Compiled(f(block, image_slot=_dummy_slot, scene=scene))
    except Exception: return None
    v = (p.pc['pcSurface'], p.pc['pcAlpha'], p.pc['pcVolume'], p.pc['pcDisplace'], p.flags, p.max_lobes, p.registers, p.families, p.code.tobytes())
    if kind == 'light' and v[0] == NONE: v = None  # a light whose nodes change nothing is not uploaded
    S.programs[k] = (key, v); S.opcodes[k] = p.opcodes if v is not None else 0; return v


def _sig(ob):
    """What of an object decides the programs and kernels of a render."""
    if ob is None: return None
    return ob.type, ob.hide_render, ob.hide_viewport, tuple(uid(s.material) if s.material else 0 for s in getattr(ob, 'material_slots', ())), any(m.type == 'PARTICLE_SYSTEM' for m in ob.modifiers), getattr(ob, 'is_shadow_catcher', False)


def _structure_changed(dirty, scene):
    """Whether a program of these uids has another structure now, or objects changed in what matters; recompiles nothing."""
    if S.touched and any(_sig(bpy.data.objects.get(n)) != S.sigs.get(n, 0) for n in S.touched): S.objects = True; return True
    for kind, coll in (('material', bpy.data.materials), ('world', bpy.data.worlds), ('light', bpy.data.lights)):
        for b in coll:
            if uid(b) in dirty and (old := S.programs.get((kind, uid(b)))) is not None and old[0] != _structure(b): return True
    return False


def _blocks(scene, view_layer, final):
    """Materials, world and lights a render of the scene uploads (as export/__init__.py chooses them, without evaluating anything), and the
    TB_PLAN_* flags that depend on objects. Kept until objects change."""
    k = (scene.name, view_layer.name, final)
    if not S.objects and k in S.blocks: return S.blocks[k]
    mats, lights, default, flags = {}, {}, True, 0
    seen = set()
    def visit(ob, top):
        nonlocal flags
        if top: S.sigs[ob.name] = _sig(ob)
        if top and (ob.hide_render if final else not ob.visible_get(view_layer=view_layer)): return
        if ob.type == 'LIGHT':
            l = ob.data
            if getattr(l, 'use_nodes', False) and l.node_tree: lights[uid(l)] = l; flags |= B.TB_PLAN_LIGHT_PROGRAMS
            if l.type == 'AREA' and getattr(getattr(l, 'cycles', None), 'is_portal', False): flags |= B.TB_PLAN_PORTALS
            return
        if ob.type == 'VOLUME': flags |= B.TB_PLAN_MEDIA
        if ob.type in ('CURVES', 'POINTCLOUD') or any(m.type == 'PARTICLE_SYSTEM' for m in ob.modifiers): flags |= B.TB_PLAN_FIBRES
        if getattr(ob, 'is_shadow_catcher', False): flags |= B.TB_PLAN_CATCHER
        for s in getattr(ob, 'material_slots', ()):
            if s.material is not None: mats[uid(s.material)] = s.material
        insts = [ob.instance_collection] if ob.instance_type == 'COLLECTION' and ob.instance_collection is not None else []
        for ps in getattr(ob, 'particle_systems', ()):
            st = ps.settings; insts += [st.instance_collection] if st.render_type == 'COLLECTION' and st.instance_collection else []
            if st.render_type == 'OBJECT' and st.instance_object is not None: visit(st.instance_object, False)
        for c in insts:  # collection instances bring objects that are not in the view layer
            if c.as_pointer() in seen: continue
            seen.add(c.as_pointer())
            for o in c.all_objects:
                if not o.hide_render or not final: visit(o, False)
    for ob in view_layer.objects: visit(ob, True)
    w = (view_layer.world_override if hasattr(view_layer, 'world_override') else None) or scene.world
    if not getattr(view_layer, 'use_sky', True): w = None
    w = w if w is not None and w.node_tree and getattr(w, 'use_nodes', True) else None
    if w is not None: flags |= B.TB_PLAN_WORLD
    r = S.blocks[k] = [('material', m) for m in mats.values()] + [('world', w)] * (w is not None) + [('light', l) for l in lights.values()], default, flags; return r


def _flags(scene, view_layer, viewport):
    """tier and TB_PLAN_* flags of a render, from the same settings the render reads."""
    from . import properties
    s = properties.build(scene, view_layer, 64, 64, viewport=viewport, light_groups=len(getattr(view_layer, 'lightgroups', ())))
    d = s.denoiser
    if viewport and s.tier in (1, 2) and d not in (0, 2, 3): d = 1  # engine.py: real time, one frame per redraw
    final = not (d == 1 or 4 <= d <= 6 or (s.samples < 8 and d in (0, NONE)))
    cam = scene.camera.data if scene.camera is not None and scene.camera.type == 'CAMERA' else None
    f = (B.TB_PLAN_FINAL if final else B.TB_PLAN_LIVE) | B.TB_PLAN_GLASS_TINTED * (s.glassShadows == 1) | B.TB_PLAN_LIGHT_GROUPS * bool(s.lightGroupCount)
    if not viewport and scene.render.use_motion_blur: f |= B.TB_PLAN_MOTION
    if cam is not None and cam.type == 'PANO': f |= B.TB_PLAN_PANORAMA
    if cam is not None and cam.dof.use_dof: f |= B.TB_PLAN_DOF
    if s.denoiser == 7: f |= B.TB_PLAN_RECONSTRUCT
    if s.noiseThreshold > 0: f |= B.TB_PLAN_ADAPTIVE
    if s.flags & properties.FR_LIGHT_CACHE and s.indirect > 1: f |= B.TB_PLAN_STILL_CACHE
    return s.tier, f


def plans(scene, view_layer, dirty=None):
    """[(priority, tbShaderPlan)]: F12 and the viewport. dirty: uids of the programs that may have changed (None: all)."""
    out = []
    if S.touched and not S.objects:  # objects that the depsgraph flagged (also every user of an edited material): did what matters change?
        S.objects = any(_sig(bpy.data.objects.get(n)) != S.sigs.get(n, 0) for n in S.touched)
    S.touched.clear()
    for prio, viewport in ((PRIO_FINAL, False), (PRIO_LIVE, True)):
        blocks, default, objflags = _blocks(scene, view_layer, not viewport)
        vals = [v for v in (_program(b, k, scene, dirty is None or uid(b) in dirty) for k, b in blocks) if v is not None]
        if default: vals.append(_program(None, 'material', scene))
        tier, flags = _flags(scene, view_layer, viewport); out.append((prio, tier, flags | objflags, tuple(vals)))
    S.objects = False; return out


def _floor(ops):
    """Instructions that every shader holds from now on, used or not."""
    try: B.call('tbShadersFloor', C.byref((C.c_uint32 * 4)(*[ops >> 32 * k & 0xffffffff for k in range(4)])))
    except B.TamboraError as e: S.failed = str(e)


def _opened():
    """A file was read: its shaders hold the instructions its materials use, no others, which makes them compile in a fraction of the time."""
    S.known = 0
    for o in S.opcodes.values(): S.known |= o
    if S.wide: S.wide = False; _floor(0)


def _widen():
    """An edit brought an instruction that the file did not have. More will come: from now on, until another file is read, the shaders hold all of them. They are compiled once more
    instead of at every new kind of node. -> True when that changed something."""
    if S.wide: return False
    new = 0
    for o in S.opcodes.values(): new |= o
    if not new & ~S.known: return False
    S.wide = True; _floor((1 << 128) - 1); S.sent = None; return True


def _send(ps, priority=None):
    """Queues plans unless they are what was queued last (an edit of values only)."""
    if ps == S.sent: return False
    S.sent = ps; cs = []
    for prio, tier, flags, vals in ps:
        arr = (B.tbShaderMaterial * max(len(vals), 1))(*[B.tbShaderMaterial(*v[:8], C.cast(v[8], C.c_void_p), len(v[8]) // 4) for v in vals])  # cs keeps vals: the code is read when go() runs
        p = B.make('tbShaderPlan', tier=tier, flags=flags, materialCount=len(vals), materials=C.addressof(arr)); cs.append((prio, p, arr, vals))
    def go(c):
        for prio, p, arr, vals in cs: B.call('tbShadersPlan', c.h, C.byref(p), 1, priority or prio, GROUP_SCENE if prio == PRIO_FINAL else GROUP_SCENE + 1)
    _with_ctx(go); return True


def prepare_scene(scene=None, view_layer=None, priority=None):
    """Queues the variants the scene needs now; earlier requests of the scene that are no longer needed are dropped."""
    scene = scene or bpy.context.scene; view_layer = view_layer or bpy.context.view_layer
    S.sent = None; S.whole = False; ps = plans(scene, view_layer); _widen() if S.known else _opened(); _send(ps, priority)  # the whole scene: what a file load or engine switch would read again


def prepare_general():
    _with_ctx(lambda c: B.call('tbShadersGeneral', c.h))


# triggers ------------------------------------------------------------------------------------------------------------------------
def _ours(scene): return scene is not None and scene.render.engine == 'TAMBORA'


def _depsgraph(scene, dg):
    """Edits: notes what changed, nothing else (the work is done once the edits pause)."""
    if not enabled(): return
    ours = _ours(scene); was = S.engine.get(scene.name); S.engine[scene.name] = ours
    if not ours: return
    if not was: S.whole = True  # Tambora became the render engine
    any_ = False
    for u in dg.updates:
        i = u.id
        if isinstance(i, bpy.types.Object):
            if u.is_updated_shading or u.is_updated_geometry: S.touched.add(i.name); any_ = True  # perhaps materials assigned, modifiers that bring hair; compared in plans()
            continue
        if isinstance(i, (bpy.types.Material, bpy.types.World, bpy.types.Light)): S.dirty.add(uid(i)); any_ = True
        elif isinstance(i, bpy.types.NodeTree):
            if not i.is_embedded_data: S.groups = any_ = True  # a node group: any program may use it (an embedded tree comes with its material)
        elif isinstance(i, (bpy.types.Scene, bpy.types.Collection, bpy.types.ViewLayer)): S.objects = S.settings = any_ = True  # render settings, visibility
    if any_ or S.whole:
        S.last_edit = time.monotonic()
        if not bpy.app.timers.is_registered(_settle): bpy.app.timers.register(_settle, first_interval=PAUSE, persistent=True)


def _settle():
    """Runs after the edits paused: works out the variants and queues them."""
    if time.monotonic() - S.last_edit < PAUSE: return PAUSE - (time.monotonic() - S.last_edit) + 0.01
    scene = bpy.context.scene
    if not _ours(scene) or not enabled(): S.dirty.clear(); S.whole = False; return None
    t0 = time.perf_counter(); whole = S.whole; dirty = None if S.groups else set(S.dirty); S.dirty.clear(); S.whole = S.groups = False
    if whole: _read_file(scene); return None
    if dirty is not None and not S.settings and not S.objects and not _structure_changed(dirty, scene): S.touched.clear(); S.spent.append(((time.perf_counter() - t0) * 1e3, False)); return None  # values only
    S.settings = False
    try: ps = plans(scene, bpy.context.view_layer, dirty); _widen(); sent = _send(ps, PRIO_EDIT)
    except Exception as e: print('Tambora: shader preparation failed:', e); sent = False
    S.spent.append(((time.perf_counter() - t0) * 1e3, sent))
    return None


def _file_done(scene, view_layer):
    S.sent = None; ps = plans(scene, view_layer, set()); _opened(); _send(ps)


def _read_file(scene):
    """A whole file: its programs are compiled a few at a time, then the variants are queued."""
    if S.step and bpy.app.timers.is_registered(S.step): bpy.app.timers.unregister(S.step)
    view_layer = bpy.context.view_layer; todo = []; S.objects = True
    for final in (True, False): todo += [x for x in _blocks(scene, view_layer, final)[0] if x not in todo]
    todo.append(('material', None))
    def step():
        if not enabled() or bpy.context.scene != scene or not _ours(scene): return None
        t = time.perf_counter()
        while todo and time.perf_counter() - t < BUDGET:
            kind, b = todo.pop()
            try: _program(b, kind, scene)
            except ReferenceError: pass  # removed meanwhile
        if todo: return 0.02
        S.step = None
        try:
            _file_done(bpy.context.scene, bpy.context.view_layer)
        except Exception as e: print('Tambora: shader preparation failed:', e)
        return None
    S.step = step
    bpy.app.timers.register(step, first_interval=0.05)


@bpy.app.handlers.persistent
def _loaded(*_):
    if S.step and bpy.app.timers.is_registered(S.step): bpy.app.timers.unregister(S.step)
    S.step = None
    S.dirty.clear(); S.sigs.clear(); S.touched.clear(); S.groups = S.whole = S.settings = False
    S.programs.clear(); S.opcodes.clear(); S.known = 0; S.engine.clear(); S.blocks.clear(); S.objects = True; S.sent = None
    sc = bpy.context.scene
    if enabled() and _ours(sc): S.engine[sc.name] = True; _read_file(sc)


@bpy.app.handlers.persistent
def _edited(scene, dg): _depsgraph(scene, dg)


def _startup():
    """Prepare this file if registration came after the last load event."""
    scene = bpy.context.scene
    if not bpy.app.background and enabled() and _ours(scene) and not S.engine.get(scene.name):
        S.engine[scene.name] = True
        _read_file(scene)
    return None


# interface -----------------------------------------------------------------------------------------------------------------------
def draw_status(layout):
    st = S.status; row = layout.row(align=True)
    if st: row.label(text=f'Preparing shaders {st["done"]} of {st["total"]}', icon='TIME')
    else:
        g = getattr(S, 'general', None)
        row.label(text='Shaders prepared' if g and g[0] >= g[1] else 'Shaders not prepared yet' if g else 'Shaders', icon='CHECKMARK' if g and g[0] >= g[1] else 'NONE')
    row.operator('tambora.prepare_shaders', text='Prepare Shaders Now')


class TAMBORA_OT_prepare_shaders(bpy.types.Operator):
    """Compile the shaders for any scene and for this file in the background, so that renders do not wait for them"""
    bl_idname = 'tambora.prepare_shaders'; bl_label = 'Prepare Shaders Now'
    wait: bpy.props.BoolProperty(name='Wait', description='Return when all are ready (command line)', default=False, options={'SKIP_SAVE'})
    def execute(self, context):
        prepare_general()
        if _ours(context.scene): prepare_scene(context.scene, context.view_layer)
        if self.wait:
            ok = wait(); _poll()
            if not ok: self.report({'WARNING'}, 'Shader preparation did not finish'); return {'CANCELLED'}
        return {'FINISHED'}


_card_menus = {}  # Blender does not keep the texts of a menu made by a function
def _card_items(self, _):
    found = context.cards(); key = tuple(found), self.card
    if key in _card_menus: return _card_menus[key]
    names = [c[1] for c in found]; best = 'Tambora takes the ray tracing card with the most memory'
    items = [('AUTO', 'Automatic', best)] + [(i, f'{n} ({names[:k].count(n) + 1})' if names.count(n) > 1 else n, f'{v / 2 ** 30:.0f} GB of video memory' + ('' if rt else ', no ray tracing: only the Raster quality')) for k, (i, n, v, rt) in enumerate(found)]
    if self.card and self.card not in [c[0] for c in found]: items.append((self.card, 'Card Not Found', f'The chosen card is not in this computer any more. {best}'))
    _card_menus[key] = [(*t, k) for k, t in enumerate(items)]; return _card_menus[key]


def _card_get(self): return next((t[3] for t in _card_items(self, None) if t[0] == self.card), 0)


def _card_set(self, n): t = _card_items(self, None)[n]; self.card = '' if n == 0 else t[0]


def _card_changed(self, _):
    """What is idle goes, with its video memory; a 3D view sees at its next redraw that it is on the wrong card (engine.view_draw)."""
    context.drop()
    with S.lock: c, S.ctx, S.sent, S.status, S.card = S.ctx, None, None, None, self.card
    if c is not None: c.close()
    _redraw()
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D': a.tag_redraw()


def draw_card(layout):
    """Only where there is something to choose."""
    import os; p = prefs(); forced = os.environ.get('TAMBORA_DEVICE')
    if p is None or len(context.cards()) < 2 and not p.card: return
    c = layout.column(); r = c.row(); r.enabled = not forced; r.prop(p, 'graphics_card')
    if forced: c.label(text=f'Set by TAMBORA_DEVICE: {forced}', icon='INFO')


class TamboraPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    card: bpy.props.StringProperty(options={'HIDDEN'}, update=_card_changed)  # tbCard.id: the order of the cards can change
    graphics_card: bpy.props.EnumProperty(name='Graphics Card', items=_card_items, get=_card_get, set=_card_set, description='The card that Tambora renders with, in the viewport and in final renders')
    background_shaders: bpy.props.BoolProperty(name='Prepare Shaders in the Background', default=True, description='Compile shaders while you work, so that renders and the viewport do not wait for them. Uses a few processor cores at low priority')
    def draw(self, context):
        l = self.layout; draw_card(l); l.prop(self, 'background_shaders'); draw_status(l)
        l.label(text='Without a window: blender -b --python-expr "import bpy; bpy.ops.tambora.prepare_shaders(wait=True)"')


classes = (TAMBORA_OT_prepare_shaders, TamboraPreferences)


def register():
    for c in classes: bpy.utils.register_class(c)
    bpy.app.handlers.load_post.append(_loaded); bpy.app.handlers.depsgraph_update_post.append(_edited)
    bpy.app.timers.register(_startup, first_interval=2.0)
    atexit.register(_close)


def unregister():
    for h, f in ((bpy.app.handlers.load_post, _loaded), (bpy.app.handlers.depsgraph_update_post, _edited)):
        if f in h: h.remove(f)
    for t in (_startup, _settle, _poll, S.step):
        if t and bpy.app.timers.is_registered(t): bpy.app.timers.unregister(t)
    atexit.unregister(_close)
    _close()
    for c in reversed(classes): bpy.utils.unregister_class(c)
