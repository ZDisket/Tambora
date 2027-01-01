"""Depsgraph -> native scene.

`Exporter.sync` walks `depsgraph.object_instances` once. Per-instance values (matrices, ids, dupli coordinates) are read with foreach_get; a
Python loop only maps each instance to a shared `Info` record (one per distinct object + data + parent). Meshes, materials and images are
cached under stable ids, so later syncs upload only what the caller marks as changed, or what differs by checksum."""
import math, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
import numpy as np
import bpy
from .. import binding as B
from ..util import NONE, Warnings, affine, animated, hash_int_2d, crypto_id, name_random_id, uid, get
from .dna import data_pointer
from . import camera, dna, geometry as G, instance_attrs, lights as L, meshread as R, par, volumes as V
from .images import ImageStore
from .linking import Sets
from .materials import MaterialStore
from .nodekey import NodeKeys

READ_LIMIT = 1 << 30  # _geometry: bytes of the meshes that are read ahead
LOOSE_LIMIT = 128 << 20  # Cached.loose of all meshes together
REUSE_WALK = True  # Exporter._edited (measurements switch it off)
SIMPLIFY = [k for k in bpy.types.RenderSettings.bl_rna.properties.keys() if 'simplify' in k]
SHOWN = [k for k in bpy.types.SpaceView3D.bl_rna.properties.keys() if k.startswith('show_object_viewport_')]
UPLOAD_THREAD = True  # _geometry: meshes go into the library on a thread of their own (measurements switch it off)

# gpu::INST_* and RAY_* (shaders/shared/types.h)
SHADOW_CATCHER, HOLDOUT, NEGATIVE, IS_INSTANCE = 1, 2, 4, 8
CAMERA, DIFFUSE, GLOSSY, TRANSMIT, VOLUME, SHADOW, SSS = (1 << i for i in range(7))
# Name-derived data survives syncs. Keep no evaluated Blender objects in this cache.
crypto_id = lru_cache(maxsize=65536)(crypto_id)
GEOMETRY = {'MESH', 'CURVES', 'POINTCLOUD', 'VOLUME'}
CONVERTED = {'CURVE', 'SURFACE', 'FONT', 'META'}  # the depsgraph adds their mesh as a separate instance of the same object
LAYER_FILTER = {'MESH': 'use_solid', 'CURVES': 'use_strand', 'VOLUME': 'use_volumes'}  # View Layer > Filter; lamps and point clouds have no switch, as in Cycles
IGNORED = {'CAMERA', 'ARMATURE', 'LATTICE', 'EMPTY', 'SPEAKER', 'LIGHT_PROBE'}
IDLE = IGNORED - {'EMPTY'}  # these place no instances either
INSTANCE = np.dtype(B.tbInstance)


def ray_mask(ob):
    return ob.visible_camera * CAMERA | ob.visible_diffuse * DIFFUSE | ob.visible_glossy * GLOSSY | ob.visible_transmission * TRANSMIT | ob.visible_volume_scatter * VOLUME | ob.visible_shadow * SHADOW


NOTES = {'walk', 'scene', 'moved', 'inside', 'again', 'shape', 'idle', 'hidden'}  # Exporter.changes: about the list of instances
SELF = 'mask', 'flags', 'pass_index', 'crypto', 'asset', 'light_group', 'color', 'terminator', 'motion', 'deform'  # what an object says about itself
RECORD = 'kind', 'key', 'object_index', 'random', 'name', 'own', *SELF  # everything in the record of an object with geometry but its materials and the geometry


class Info:
    """Everything instances of one object + data + parent share."""
    __slots__ = ('kind', 'geo', 'mask', 'flags', 'slots', 'object_index', 'pass_index', 'crypto', 'asset', 'light_group', 'color', 'terminator', 'random', 'name', 'light', 'owner', 'psys', 'motion', 'deform', 'key', 'mat', 'ob', 'own', 'linking', 'parent', 'par', 'asked')


class Geo:
    """A geometry source of the current depsgraph evaluation, or (after upload) its cache record."""
    __slots__ = ('key', 'kind', '_data', 'ob', 'real', 'uids', 'mod', 'psys', 'matrix', 'slots', 'attrs', 'who', 'deform', 'orco', 'pre')  # pre: key of the mesh and modifiers it is evaluated from, or None

    @property
    def data(self):
        """The evaluated data. Blender subdivides a mesh when it is first asked for, which takes longer than everything else here: ask only when it is needed."""
        if self._data is None: self._data = self.ob.data
        return self._data
    @data.setter
    def data(self, v): self._data = v


class Cached: __slots__ = ('id', 'sum', 'tris', 'verts', 'attrs', 'uids', 'kind', 'lo', 'hi', 'images', 'empty', 'sig', 'src', 'notes', 'loose', 'pre')  # pre: as in Geo ; loose: corner values as sent, for meshes whose last bits are never twice the same ; src: key of what it was made from, notes: warnings of its export


class Walk:
    """One pass over the depsgraph: matrices and identity of every renderable instance."""
    linked = None  # checked linked shape-key groups; never shared between walks
    def __init__(self): self.infos = []; self.index = []; self.which = []; self.lights = []; self.which_l = []; self.hair = []; self.generated = {}; self.rows = []; self.ids = []; self.none = {}; self.fixed = set(); self.whole = False; self.place = self.static = self.seen_geo = self.blocks = self.lane = None; self.geo_notes = (); self.known = set(); self.emitters = {}; self.diced = {}; self.notes = Warnings(); self.obs = {}; self.refs = {}; self.says = {}; self.blind = set(); self.slot = self.at = self.shown = None; self.empties = []; self.cut = False
    # rows: the record of every instance, () where nothing is rendered ; ids: address of its object ; none: ids of the instances without a record ; obs: the original object of every row that is no copy
    # fixed: objects whose geometry nobody evaluates again without a new walk ; whole: every edit needs one ; static: the finished instances, see _patch ; blocks: the materials by id
    # known: ids of all objects in the list ; emitters: {id: [the object, its own record, the records its particles place, their rows]} ; notes: what the walk warned about
    # diced: the geometries with adaptive subdivision, by key ; lane: see _lane ; refs: {id: where the copies of an object stand, seen from it} ; says: {id: what it says about its copies}
    # blind: objects that place something nobody can see ; slot: the instance in the library of every row, or -1 ; at: {id(record): its place in infos}
    # shown: see _shown ; empties: records whose geometry holds nothing now, which are not in infos ; cut: infos, which and index are without what cannot be rendered now


class Fresh(dict):
    """The geometries of the last walk without those of edited objects, for records that are made again. New ones stay in here until they are used."""
    def __init__(self, old, gone): super().__init__(); self.old, self.gone = old, gone
    def get(self, p):
        g = super().get(p)
        if g is None and (g := self.old.get(p)) is not None and g.uids & self.gone: return None
        return g


class Exporter:
    def __init__(self, ctx):
        self.ctx = ctx; self.warn = Warnings(); self.images = ImageStore(ctx, self.warn); self.materials = MaterialStore(ctx, self.images, self.warn)
        self.meshes = {}; self.stats = {}; self.proto_cache = None; self.prev = None; self.prev_view = None; self.opened = None; self.history = False; self.frame_open = self.frame_close = None; self.preview = False; self.early = None; self.use_sums = True; self.hair_shape = 0; self.use_lights = self.use_world = True; self.links = None; self.traced = False; self.sent = {}; self.touched = self.unsettled = self.camera_moved = False
        self._moving = {}  # viewport mesh records from the preceding dependency graph evaluation
        self.partial = None  # keys of the geometries that a full pass has read so far, or None: no such pass is under way
        self._last = None  # the walk of the last complete sync, for edits that leave the list of instances as it is
        self.fast_meshes = False  # final renders with the advanced option: meshread.py reads the meshes
        self.track = False  # final renders: compare contents (Cached.src), because a render depsgraph does not say what changed
        self.asked = None; self.still = self.carried = False  # carried: meshes and images of the last render are still in the library

    def assets(self):
        """(mesh ids, image ids) that a later render could use again. Volume grids and what has no key are not among them."""
        return [c.id for c in self.meshes.values() if c.id is not None and c.src is not None and not c.images], [r.id for r in self.images.refs.values()]

    def adopt(self, old, meshes, images):
        """Start from what context.recycle left in the library. All of it is compared with the scene before it is used again."""
        self.meshes = {k: c for k, c in old.meshes.items() if c.src is not None and not c.images and (c.empty if c.id is None else c.id in meshes)}; self.images.adopt(old.images, images); self.materials.adopt(old.materials); self.carried = bool(self.meshes or self.images.refs)

    # public ---------------------------------------------------------------------------------------------------------------
    def sync(self, *args, **kw):
        """Brings the library to the state of the scene, see `steps`. -> self.stats"""
        for job in self.steps(*args, **kw):
            if job is not None: wait([job])
        return self.stats

    def steps(self, dg, view, *, engine=None, updated=None, motion=None, previous=False, history=False, v3d=None, progress=lambda f, t: None):
        """view: callable() -> camera.View for the current evaluation. updated: None = treat everything as new, or a set of ids
        (see `changes`). motion: (open, close) frame floats. previous: export last-frame transforms for the Vector pass.
        history: with motion, matrixPrev is where an instance stood when the shutter of the last sync opened.
        A generator, so that Blender's window can have its turn on the way. It yields None, or a job of another thread that it waits for.
        Once Blender evaluates the scene again it has to be closed: the rest would read what no longer exists. The next one goes on from there
        (`partial`) when it is told what changed."""
        t0 = time.perf_counter(); self._view, self._dicing_view = view, None; self.warn.items.clear(); self.preview = dg.mode == 'VIEWPORT'; self.v3d = v3d; self.seen_geo = set(); self.materials.begin(dg.scene.frame_current, dg.scene, self.track and updated is None); scene = dg.scene
        lim = get(scene, 'cycles.texture_limit' if self.preview else 'cycles.texture_limit_render', 'OFF') if get(scene, 'render.use_simplify', False) else 0; self.images.limit = int(lim) if str(lim).isdigit() else 0
        asked, self.asked = self.asked, (self.images.limit, self.hair_shape)
        if asked != self.asked: updated = None  # settings of the scene that Blender does not report
        if updated is None: self.materials.invalidate(); self.images.invalidate(); self.dirty = None; self.partial = set(); dna.marks(dg.scene_eval)  # Blender has just built this scene: see dna.marks
        elif self.partial is not None:  # the pass before was stopped: what it had read counts unless it is among the changes, the rest is still to read
            self.materials.invalidate(updated, 'scene' in updated); self.images.invalidate(updated); self.dirty = None
            self.partial = {k for k in self.partial if (c := self.meshes.get(k)) is not None and not any(u in updated or ('soft', u) in updated for u in c.uids)}
            if 'groups' in updated: self.materials.invalidate()
        else: self.dirty = {u for u in updated if u not in NOTES and not (isinstance(u, tuple) and u[0] in NOTES)}; self.materials.invalidate(self.dirty, 'scene' in updated); self.images.invalidate(self.dirty)
        before = after = steps = None; self.touched = False; compiled = self.materials.uploads, self.images.uploads
        if engine is not None and previous and motion is None: before, after = (self._at(dg, engine, scene.frame_current + d, view, positions=True) for d in (-1, 1))
        if motion is not None: steps = self._motion(dg, engine, motion, view)
        opened, self.opened = self.opened if history else None, None; self.history = history
        # Only pure object transforms leave the evaluated materials, visibility, linking
        # and geometry intact. A new graph or any other edit rebuilds the records.
        if not (self.preview and updated is not None and not self.dirty and
                all(isinstance(tag, tuple) and tag[0] == "moved" for tag in updated) and
                all(isinstance(u.id, bpy.types.Object) and u.is_updated_transform and
                    not u.is_updated_geometry and not u.is_updated_shading for u in dg.updates)):
            self._moving.clear()
        last, self._last = self._last, None  # an error on the way: the next sync reads everything
        self.view_layer = dg.view_layer_eval  # also when nothing is walked: the one of the last sync may be gone
        fixed = steps is None and before is None  # nothing is asked about other times, for which the scene is evaluated anew
        progress(.05, 'Reading scene')
        found = None
        if last is not None and updated is not None and fixed and REUSE_WALK:
            # A shared evaluated shape may have been split or joined. Revalidate
            # the whole group or walk anew, never update one member in isolation.
            said = None if last.linked else self._edited(dg, last, updated)
            if said is not None: found = self._reread(dg, last, *said)
            elif self.preview: found = self._advance(dg, last, updated)
        rows, new, flips = found or (None, [], [])  # rows: of the instances that stand elsewhere, None: anything can be different
        same = found is not None and not flips and 'groups' not in self.dirty; still = same and not new  # the same instances, some of them elsewhere or with other properties ; still: none of those
        w = last if found is not None else self.walk(dg)
        if w is last and len(w.notes): self.warn.merge(w.notes)
        t1 = time.perf_counter()
        if self.carried: self._trim(w)
        cut = self._recut(dg, w) if w is last else set()
        # Refresh before the unchanged-frame shortcut. A moved light may be the
        # only change. Replaced instance records must instead be read below.
        if not (new or flips): self._npr(scene, w)
        if still: self.materials.check_transforms(dg); self.materials.outdated(self.used_keys); still = not self.dirty and not cut and not self.materials.dirty & self.used_keys
        if still: self.seen_geo = w.seen_geo; t2 = time.perf_counter(); n_up = 0; self._view = self._dicing_view = None; [self.warn.merge(n) for n in w.geo_notes]
        else:
            static, w.static = w.static, None; made_of = self._made_of(w) if same and static is not None else None  # edited meshes and materials mostly keep their numbers, and with them the finished instances
            if new or flips:
                self._replace(w, new, flips)
                self._npr(scene, w)
            progress(.15, 'Compiling materials'); only = self._recompile(dg, w) if w is last else None
            yield None
            if only is None:
                ahead = self._ahead(w)
                for job in self._materials(dg, w):
                    while job is not None and not job.done() and next(ahead, None): yield None
                    yield job
            else: only |= cut
            self._prepare(dg, w) if self.traced or self.early else None; t2 = time.perf_counter()
            yield None
            try: n_up = yield from self._geometry(dg, w, steps, lambda f: progress(.25 + .6 * f, 'Exporting geometry'), only, before and (before, after))
            finally: self._view = self._dicing_view = None  # the closure holds the render engine
            if made_of is not None and made_of == self._made_of(w): w.static = static
            elif w is last and w.cut: self._sort(w)  # what was empty may be there now
        t3 = time.perf_counter()
        progress(.9, 'Uploading instances'); self._linking(w)
        if same and not len(rows) and not new and not self.unsettled and (still or w.static is not None): count = len(self.array)  # the library has them already
        else: count = self._instances(dg, w, steps, before, after, opened, None if flips else rows, new)
        self._lights(dg, w); self._world(dg)
        self.view = view(); cams = steps and [s['view'] for s in steps]
        if cams: cams[0].near, cams[0].far = self.view.near, self.view.far; self.ctx.camera(cams[0].desc(nxt=cams[1]))
        else: self.ctx.camera(self.view.desc(nxt=after and after['view'], prev=before['view'] if before else self.prev_view))
        self.partial = None; self.prev_view = self.view; self._collect(w); self.touched |= n_up > 0 or compiled != (self.materials.uploads, self.images.uploads)
        t4 = time.perf_counter()
        if fixed and not w.whole: w.seen_geo = self.seen_geo; w.geo_notes = w.geo_notes if still else [m.notes for g in self.seen_geo if (m := self.meshes.get(g)) is not None and len(m.notes)]; self._last = w
        if still: self.stats = dict(self.stats, instances=count, lights=self.light_count, uploaded_meshes=0, seconds=t4 - t0, walk=t1 - t0, compile=t2 - t1, geometry=t3 - t2, finish=t4 - t3, warnings=len(self.warn)); return self.stats
        alive = [self.meshes[g] for g in self.seen_geo if g in self.meshes]
        self.stats = dict(instances=count, lights=self.light_count, meshes=sum(not m.empty for m in alive), triangles=sum(m.tris for m in alive if not m.empty), instanced_triangles=self.instanced_tris, materials=len(self.materials.entries), images=len(self.images.refs), image_bytes=self.images.memory(),
                          uploaded_meshes=n_up, seconds=t4 - t0, walk=t1 - t0, compile=t2 - t1, geometry=t3 - t2, finish=t4 - t3, warnings=len(self.warn))
        return self.stats

    def _trim(self, w):
        """Meshes the scene no longer has go before anything new is uploaded."""
        keys = {f.geo.key for f in w.infos + w.empties}
        for k in [k for k in self.meshes if k not in keys]:
            c = self.meshes.pop(k)
            if c.id is not None: self.ctx.mesh_remove(c.id)

    def move_camera(self, view):
        """Viewport navigation: only the camera changes."""
        self.ctx.camera(view.desc(prev=self.prev_view or view)); self.camera_moved = True; self.prev_view = self.view = view

    @staticmethod
    def changes(dg):
        """What `depsgraph.updates` reports, as sync wants it: the ids of everything that has to be read again.
        A material edit also flags the objects that use it as re-evaluated; those get ('soft', id): their geometry is compared before it is exported.
        'scene': a value of the scene or a view layer was edited, which materials may read.
        The rest is about the list of instances (_edited): 'walk': it may be another one ; ('moved', id): an object is elsewhere ; ('inside', id): something in a collection
        that is shown elsewhere is ; ('again', id): its record has to be made again ; ('shape', id): only its geometry was evaluated again ; ('idle', id): it renders
        nothing ; ('hidden', id): it is not rendered any more.
        Blender flags only what it wrote into the evaluated scene, so whatever is not reported is as it was. Sets of several reports can be joined."""
        T = bpy.types; final = dg.mode == 'RENDER'; out = set(); ups = [(u.id, uid(u.id), u.is_updated_transform, u.is_updated_geometry, u.is_updated_shading) for u in dg.updates]; geo = {k: g for _, k, _, g, _ in ups}
        for i, k, t, g, s in ups:
            if isinstance(i, T.Object):
                if g: d = i.original.data; out.add(('soft', k) if d is not None and geo.get(uid(d)) is False else k)
                idle = final and (i.type in IDLE or i.type == 'EMPTY' and i.instance_type == 'NONE')
                if t and not idle: out.add(('moved', k))
                if s or not t: out.add(('idle' if idle else 'shape' if g and not s else 'again', k))  # without any flag: a driver, or a property that Blender has no flag for
                if final and i.hide_render: out.add(('hidden', k))
            elif isinstance(i, (T.Mesh, T.Curve, T.Curves, T.PointCloud, T.Volume)):
                if g: out.add(k)
                if (g or isinstance(i, T.Curve)) and not final or isinstance(i, T.Volume): out.add('walk')  # final: the objects that show it are reported as well
            elif isinstance(i, (T.Camera, T.Action)) or final and isinstance(i, (T.Key, T.Armature, T.Lattice)): pass  # nothing here is made from these alone
            elif isinstance(i, T.Scene):
                m = dna.marks(i); edited = m is None or m & dna.COPIED  # not edited: only its own animation (a seed that follows the frame) or a simulation ran
                if edited: out.add('scene')
                if m is None or m & ~dna.PLAIN and (edited or not final) or animated(i.original, 'view_layers', 'collection'): out.add('walk')  # else the list is another one only if what _place compares is
            elif isinstance(i, T.Collection): out.add(('inside', k))  # something in it, or its offset ; members that come and go are reported with the scene
            else:
                # A Geometry Nodes modifier can change on every pose. Its graph
                # cannot be nested in a shader tree. Keep its own ID and the
                # walk below for evaluated geometry, attributes and instances.
                if isinstance(i, T.NodeTree) and not isinstance(i, T.GeometryNodeTree) and not i.is_embedded_data: out.add('groups')
                out.add(k)
                if not isinstance(i, (T.Material, T.Light, T.World, T.Image, T.ShaderNodeTree)): out.add('walk')
        out.discard(0); return out

    # walk -----------------------------------------------------------------------------------------------------------------
    def walk(self, dg, light=False):
        """light: transforms only (motion steps): skips materials and warnings."""
        w = Walk(); oi = dg.object_instances; n = len(oi); w.n = n; w.matrix = self._matrices(oi, n)
        w.persistent = G.read(oi, 'persistent_id', n * 8, np.int32).reshape(n, 8)  # every read visits all instances again: single values are taken in the loop below instead
        if not light: w.orco = G.read(oi, 'orco', n * 3, np.float32).reshape(n, 3); w.uv = G.read(oi, 'uv', n * 2, np.float32).reshape(n, 2)
        if light: w.random = None
        seen = {}; flags = []; show = []; random = []; self.view_layer = dg.view_layer_eval; objects = {}; w.light = light
        moving = {}; rows = w.rows; ids = w.ids; notes = len(self.warn)
        for i, x in enumerate(oi):
            ob = x.object; fl = x.is_instance; vis = x.show_self; flags.append(fl); show.append(vis)
            if not light: random.append(x.random_id)
            if fl:
                io = x.instance_object; par = x.parent; k = (io.as_pointer(), data_pointer(ob), par.as_pointer() if par else 0)
                ps = x.particle_system; k = (*k, ps.as_pointer()) if ps is not None else k
            else: io = par = None; k = ob.as_pointer()
            if not light:
                ids.append(k[0] if fl else k)
                if not fl: w.obs[i] = ob.original
            f = seen.get(k)
            if f is None:
                # Read transforms from this walk even on a cache hit. Duplis, generated
                # geometry and smoke have additional per-evaluation state.
                simple = self.preview and not light and io is None and ob.type == 'MESH' and ob.mode == 'OBJECT'
                if simple:
                    key = k, uid(ob), data_pointer(ob)
                    f = self._moving.get(key)
                if f is None:
                    warnings = len(self.warn)
                    f = self._info(dg, w, x, ob, io, par, objects)
                    if simple and f and f.geo.kind == 'MESH' and len(self.warn) == warnings: moving[key] = f
                else:
                    f.ob = f.geo.ob = ob
                    f.geo._data = None
                    f.linking = None
                    moving[key] = f
                seen[k] = f
                if f != () and not light: w.known.update((f.owner, f.parent))
            if not fl and x.show_particles and ob.particle_systems: self._hair_infos(dg, w, ob, i); w.fixed.add(uid(ob))
            elif fl and x.show_particles and len(io.particle_systems): self._hair_infos(dg, w, io, i, par); w.fixed.update((uid(io), uid(par) if par else 0))
            rows.append(f)
            if f == () and not light: w.none[i] = uid(io or ob), uid(par) if par else 0
        if self.preview and not light: self._moving = moving
        w.inst = np.array(flags, np.bool_); w.show = np.array(show, np.bool_)
        if not light: w.random = np.array(random, np.int32)
        w.objects = objects; self._sort(w)
        if not light:
            if self.preview: self._linked_shapes(w)
            w.place = self._place(dg); w.fixed.update(k[0] for k in w.generated); [w.known.update(k) for k in w.none.values()]; placed = []
            for f in w.infos:
                if f.geo.kind in ('SMOKE', 'VOLUME'): w.whole = True  # their grids are read every time
                if f.psys is not None: w.fixed.update((f.owner, f.parent)); placed.append(f)
            if len(self.warn) > notes:  # what the walk warns about has to be said again every time
                if self.preview: w.whole = True
                else: w.notes.merge(self.warn)
            if placed: self._emitters(w, placed)
        return w

    def _linked_shapes(self, w):
        """Blender can evaluate the same shape key once per linked object.

        Reuse one upload only for a shared unmodified source mesh with exactly
        the same evaluated positions. Transforms, materials and object attributes
        remain per instance. Revalidate from scratch on the next evaluation.
        """
        groups = {}
        for f in w.infos:
            g = f.geo
            if g.kind != 'MESH' or g.key[0] != 'object' or not g.real or f.par is not None: continue
            ob = f.ob
            if ob.mode != 'OBJECT' or len(ob.modifiers) or ob.show_only_shape_key: continue
            original = ob.original.data
            if original is None or original.users < 2 or original.shape_keys is None or original.is_editmode: continue
            key = original.session_uid
            if key not in groups:
                groups[key] = g, None
                continue
            first, coords = groups[key]
            if g is first: continue
            if coords is None:
                coords = G.positions(first.data)
                groups[key] = first, coords
            if not np.array_equal(coords, G.positions(g.data)): continue
            first.uids.update(g.uids)
            shape = uid(original.shape_keys)
            first.uids.update((key, shape))
            f.geo = first
            if w.linked is None: w.linked = {}
            w.linked[first.key] = key, shape, first
        if w.linked:
            self._moving.clear()
            w.objects.clear()  # no per-object _remake path for linked groups

    def _emitters(self, w, placed):
        """Notes which rows of the list come from the particles of which object: see _standing."""
        systems = {}; by = {}
        for f in placed:
            if f.parent not in systems: systems[f.parent] = {p.as_pointer(): p.name for p in f.par.particle_systems}
            name = systems[f.parent].get(f.psys.as_pointer())
            if name is not None: by.setdefault(f.parent, []).append((f, name))
            elif not self.preview: w.whole = True  # the object with the particles is itself part of an instanced collection, and nothing says which it is
        rows = {k: [] for k in by}; of = {id(f): k for k, fs in by.items() for f, _ in fs}; at = {fs[0][0].par.as_pointer(): k for k, fs in by.items()}; own = {}; made = {k for k, _ in w.generated}
        for i, (f, fl) in enumerate(zip(w.rows, w.inst.tolist())):
            if f == (): continue
            if (k := of.get(id(f))) is not None: rows[k].append(i)
            elif not fl and (k := at.get(w.ids[i])) is not None: own[k] = f
        w.emitters = {k: (fs[0][0].par, own[k], fs, np.array(rows[k], np.int64)) for k, fs in by.items() if k in own and k not in made}

    @staticmethod
    def _matrices(oi, n): return G.read(oi, 'matrix_world', n * 16, np.float32).reshape(n, 4, 4).transpose(0, 2, 1)[:, :3].reshape(n, 12)

    @staticmethod
    def _sort(w):
        w.index, w.which, w.lights, w.which_l = [], [], [], []; w.slot = w.at = None; w.empties = []; w.cut = False
        for i, (f, vis) in enumerate(zip(w.rows, w.show.tolist())):
            if f == () or not vis: continue
            (w.lights if f.kind == 'light' else w.index).append(i)
            (w.which_l if f.kind == 'light' else w.which).append(f)
        for i, f in w.hair: w.index.append(i); w.which.append(f)
        w.infos = list({id(f): f for f in w.which}.values())

    # Edits that leave the list of instances alone ---------------------------------------------------------------------------
    # Whenever objects come, go, hide or are linked to other things, Blender reports the scene itself as changed too. Without that only
    # the reported objects can be different, so dragging one of a thousand objects does not read the other 999 again, and a render that
    # Blender keeps the scene for (Persistent Data) reads nothing when only the camera moves.
    # One look at the whole list takes about 0.4 microseconds for every instance, whatever is asked for, because Blender makes all copies
    # again for it: 40 ms with the grass of a garden. _places gets by without one, _swept takes two, a new walk about ten and a loop.
    def _place(self, dg):
        """What the walk depends on beside the changes the depsgraph reports, and the settings of the scene and the view layer it goes by."""
        v = self.v3d; lv = v and v.local_view; now = (dg.scene.frame_current, dg.scene.frame_subframe) if self.preview else None  # playback: the final render hears of everything a new frame changes
        vl = dg.view_layer_eval; r = dg.scene_eval.render; ov = vl.material_override  # Blender makes a new vl whenever it copies the scene: its address says nothing
        asked = [getattr(vl, k, True) for k in LAYER_FILTER.values()], ov and uid(ov), [g.name for g in vl.lightgroups], [getattr(r, k) for k in SIMPLIFY]
        return dg.mode, dg.as_pointer(), dg.view_layer.as_pointer(), now, v and (v.as_pointer(), lv.as_pointer() if lv else 0, v.use_local_collections, *(getattr(v, k) for k in SHOWN)), asked

    def _edited(self, dg, w, updated):
        """What was reported about the list, as sets of ids: (objects whose records may be other ones, those that stand elsewhere, those whose geometry was evaluated again,
        collections with something else in them), or None when everything has to be read."""
        if 'walk' in updated or w.place != self._place(dg): return None
        said = {}; ids = set()
        for u in updated:
            if isinstance(u, tuple): said.setdefault(u[0], set()).add(u[1])
            elif u != 'scene': ids.add(u)
        get = lambda k: said.get(k, set()); idle = get('idle'); shaped = (ids | get('soft') | get('shape')) & w.known - idle; redo = shaped | get('again') & w.known - idle; moved = get('moved')
        if get('hidden') & w.known or len(w.notes) and redo: return None
        if not self.preview and (get('again') | get('shape') | idle) - w.known - get('hidden') and len(dg.object_instances) != w.n: return None  # it may have been hidden until now
        placing = (redo | moved & w.emitters.keys()) & w.fixed  # what an object makes itself goes along with it, particles stay where they are
        if placing:
            if self.preview or placing & (moved | get('again')) or not self._standing(dg, w, placing): return None
            redo -= placing; shaped -= placing
        return redo, moved, shaped, get('inside')

    def _advance(self, dg, w, updated):
        """Revalidate the rows of a rigid animation without reconstructing its scene.

        In the viewport a new frame can mark every keyed transform as a shading
        change. Keep the walk only when every identity and all affected traits
        match. Instances, particles, geometry updates and topology changes use
        the full walk. The existing _patch path uploads changed transforms only.
        """
        if w.static is None or w.fixed or w.hair or w.generated or w.inst.any() or w.cut: return None
        if w.linked:
            # Shape-key evaluation reports geometry updates on both the shared
            # source and its users. No other data edits are safe to fold here.
            if self.dirty - set().union(*(g.uids for _, _, g in w.linked.values())): return None
            if 'walk' in updated and not self.dirty: return None
        elif self.dirty or 'walk' in updated: return None
        if any(u[0] not in {'moved', 'again'} if isinstance(u, tuple) else
               (u != 'walk' and not isinstance(u, int)) for u in updated): return None
        place = self._place(dg)
        if place[3] == w.place[3] or place[:3] != w.place[:3] or place[4:] != w.place[4:]: return None
        changed = {u[1] for u in updated if isinstance(u, tuple)} | self.dirty
        shapes = {}
        oi = dg.object_instances
        if len(oi) != w.n: return None
        for i, item in enumerate(oi):
            ob, f = item.object, w.rows[i]
            if item.is_instance or ob.as_pointer() != w.ids[i] or item.show_self != bool(w.show[i]): return None
            if f == ():
                if ob.type not in IGNORED: return None
                continue
            if f.owner != uid(ob) or f.name != ob.name: return None
            if f.kind == 'light':
                if f.owner in changed: return None
                continue
            if f.kind != 'MESH' or ob.type != 'MESH' or ob.mode != 'OBJECT' or len(ob.modifiers): return None
            if f.geo.key[0] == 'data':
                if ob.data.as_pointer() != f.geo.data.as_pointer(): return None
            elif w.linked and f.geo.key in w.linked:
                key, shape, source = w.linked[f.geo.key]
                original = ob.original.data
                if (original is None or original.session_uid != key or original.is_editmode or
                        ob.show_only_shape_key or original.shape_keys is None or uid(original.shape_keys) != shape):
                    return None
                coords = G.positions(ob.data)
                if key in shapes:
                    if not np.array_equal(shapes[key], coords): return None
                else:
                    shapes[key] = coords
                    source.data, source.ob = ob.data, ob
            else: return None
            if f.owner in changed and (not self._as_before(f, dg) or pointers(self._slots(ob)) != pointers(f.slots)): return None
        matrices = np.ascontiguousarray(self._matrices(oi, w.n))
        rows = np.flatnonzero((matrices.view(np.uint32) != w.matrix.view(np.uint32)).any(1))
        w.place = place
        if len(rows): w.matrix = matrices
        return rows, [], []

    def _standing(self, dg, w, ids):
        """Blender evaluates particle systems again in every frame, also those that stand still. Do these objects still place the same instances, going by where they stand?"""
        if not ids <= w.emitters.keys() or len(dg.object_instances) != w.n: return False
        m = self._matrices(dg.object_instances, w.n)
        for k in ids:
            ob, own, placed, rows = w.emitters[k]; objects = {}; f = self._info(dg, w, None, ob, None, None, objects)
            if m[rows].tobytes() != w.matrix[rows].tobytes() or f == () or any(getattr(f, n) != getattr(own, n) for n in SELF) or [s and s.as_pointer() for s in f.slots] != [s and s.as_pointer() for s in own.slots]: return False
            systems = {p.name: p for p in ob.particle_systems}
            if any(n not in systems for _, n in placed): return False
            for g, n in placed: g.psys = systems[n]  # the old ones are gone
            own.geo._data = None
        return True

    def _reread(self, dg, w, redo, moved, shaped, inside):
        """Brings the last walk up to date going by what was reported. -> (rows that stand elsewhere, [(old record, new record)], [(row, record)] of objects
        that render something now or do no more), or None when it takes a new one."""
        if not redo and not moved and not inside: return np.zeros(0, np.int64), [], []
        if w.lane is None: w.lane = self._lane(w)
        new = self._remake(dg, w, redo, shaped); rows = None
        if new is not None:
            if not (inside and self._stirred(w, inside, moved)): rows = self._places(dg, w, moved, shaped)
            if rows is None: rows = self._swept(dg, w, shaped)
        return None if rows is None else (rows, *new)

    @staticmethod
    def _stirred(w, inside, moved):
        """Does something stand elsewhere inside these collections? Blender reports them for whatever happens in there, but then names all objects that show it as moved. Not so when their offset is edited."""
        first = w.shown is None
        if first:  # {id: (collection, offset)} of all that objects show, with those in them
            w.shown = {}; todo = [o.instance_collection for o in w.obs.values() if o.instance_type == 'COLLECTION']
            while todo:
                c = todo.pop()
                if c is not None and uid(c) not in w.shown: w.shown[uid(c)] = c, tuple(c.instance_offset); todo += c.children; todo += [o.instance_collection for o in c.objects if o.instance_type == 'COLLECTION']
        here = inside & w.shown.keys(); off = [k for k in here if tuple(w.shown[k][0].instance_offset) != w.shown[k][1]]; w.shown.update({k: (w.shown[k][0], tuple(w.shown[k][0].instance_offset)) for k in off})
        return bool(off or here and (first or moved & w.lane[1].keys()))

    @staticmethod
    def _lane(w):
        """Who stands where in the list: ({object: its own row}, {object: (rows of what it places, their records)}, {object: records of its copies}, objects with strands)"""
        own, placed, copies = {}, {}, {}
        for i, (f, fl) in enumerate(zip(w.rows, w.inst.tolist())):
            o, p = (f.owner, f.parent) if f != () else w.none[i]
            if not fl: own[o] = i; continue
            q = placed.get(p)
            if q is None: q = placed[p] = [], {}
            q[0].append(i); d = copies.get(o) if o != p else {}  # geometry that an object makes itself is no copy of it
            if d is None: d = copies[o] = {}
            if f != (): q[1][id(f)] = d[id(f)] = f
        return own, {k: (np.array(r, np.int64), list(d.values())) for k, (r, d) in placed.items()}, {k: list(d.values()) for k, d in copies.items()}, {x for _, f in w.hair for x in (f.owner, f.parent)}

    @staticmethod
    def _object(dg, w, i):
        """The evaluated object of a row that is no copy; None when it is not the one that the walk has seen."""
        ob = w.obs[i].evaluated_get(dg); return ob if ob.as_pointer() == w.ids[i] else None

    @staticmethod
    def _same(f, g):
        """Two records of one object: do they say the same?"""
        if f.kind != g.kind: return False
        if f.kind == 'light': return (f.mask, f.light_group, f.linking, f.light.as_pointer()) == (g.mask, g.light_group, g.linking, g.light.as_pointer())
        return all(getattr(f, n) == getattr(g, n) for n in RECORD) and pointers(f.slots) == pointers(g.slots) and all(getattr(f.geo, n) == getattr(g.geo, n) for n in ('key', 'uids', 'kind', 'orco', 'deform'))

    def _as_before(self, f, dg):
        """Does the record of a copy say what its object and the one that places it say now?"""
        if self.v3d is not None and not (f.par or f.ob).visible_in_viewport_get(self.v3d) or f.mask != self._mask(f.ob, f.par, dg): return False
        if f.kind == 'light': return f.light_group == self._light_group(f.ob)
        p = Info(); p.mask = f.mask; self._blurred(p, f.ob); self._traits(p, f.ob, f.par, f.flags & IS_INSTANCE, dg)
        return all(getattr(p, n) == getattr(f, n) for n in SELF) and (not f.own or pointers(self._slots(f.ob)) == pointers(f.slots))

    def _remake(self, dg, w, redo, shaped):
        """Makes the records of these objects again. -> [(old, new)] of those that say something else now and [(row, new)] of those that came or went, or None when that takes a new walk."""
        own, placed, copies, strands = w.lane; made = len(w.generated); notes = len(self.warn); fresh = Fresh(w.objects, redo | {u for u in self.dirty if not isinstance(u, tuple)}); out = []; flips = []
        def again(f, g, i=None):
            """-> False when the new record cannot take the place of the old one"""
            if f == () or g == ():
                if f == g: return True
                if i is None or (f or g).kind != 'light' and ((f or g).geo.kind in ('SMOKE', 'VOLUME') or not (f or g).geo.real): return False
                flips.append((i, g)); return True
            if f.kind != 'light' and (f.kind != g.kind or g.geo.kind in ('SMOKE', 'VOLUME') or not f.geo.real): return False
            if not self._same(f, g):
                if f.kind != g.kind or f.kind == 'light' and f.linking != g.linking: return False
                g.psys = f.psys; out.append((f, g))
            elif f.kind != 'light': f.geo._data = f.geo.pre = None  # evaluated anew
            return True
        for k in redo:
            i, p = own.get(k), placed.get(k)
            if k in strands or i is None and (p is not None or k not in copies): return None
            if i is not None:
                ob = self._object(dg, w, i)
                if ob is None or not again(w.rows[i], self._info(dg, w, None, ob, None, None, fresh), i): return None
                if bool(w.show[i]) != (p is None or bool(ob.show_instancer_for_viewport if self.preview else ob.show_instancer_for_render)): return None
            for f in copies.get(k, ()):
                if not again(f, self._info(dg, w, None, f.ob, f.ob, f.par, fresh)): return None
            if p is not None:
                if k in w.blind: return None
                says = ray_mask(ob), ob.is_shadow_catcher, ob.holdout_get(view_layer=dg.view_layer_eval), ob.indirect_only_get(view_layer=self.view_layer), self.v3d is None or ob.visible_in_viewport_get(self.v3d)
                if any((f.own or says != w.says.get(k)) and not self._as_before(f, dg) for f in p[1]): return None
                w.says[k] = says
        if len(w.generated) != made or len(self.warn) != notes: self.warn.items.clear(); return None
        used = {id(g.geo) for _, g in out + flips if g != () and g.kind != 'light'}; w.objects.update({p: g for p, g in fresh.items() if id(g) in used}); return out, flips

    def _places(self, dg, w, moved, shaped):
        """The rows that stand elsewhere because these objects do, with their new places in w.matrix; None when that takes a look at the whole list. What an object places goes along with it."""
        own, placed, copies, strands = w.lane; rows, mats = [], []; four = lambda m: np.concatenate([m.reshape(-1, 3, 4).astype(np.float64), np.tile(np.array([[[0., 0., 0., 1.]]]), (len(m), 1, 1))], 1)
        for k in moved | shaped & placed.keys():
            i, p = own.get(k), placed.get(k)
            if k in copies or k in strands or p is not None and (k in shaped or i is None): return None
            if i is None: continue  # it is nowhere in the list
            ob = self._object(dg, w, i)
            if ob is None: return None
            m = np.array(ob.matrix_world, np.float32); rows.append(np.array([i], np.int64)); mats.append(m[:3].reshape(1, 12))
            if p is None: continue
            if ob.instance_type not in ('NONE', 'COLLECTION'): return None  # the vertices and faces of a mesh turn and scale what they carry in their own way
            r = w.refs.get(k)
            if r is None:
                a = four(w.matrix[i:i + 1])[0]
                if not np.isfinite(a).all() or not np.linalg.cond(a[:3, :3]) < 1e6: return None
                r = w.refs[k] = w.matrix[i].tobytes(), w.matrix[p[0]], np.linalg.inv(a) @ four(w.matrix[p[0]])  # always from the places Blender gave, so that nothing adds up
            rows.append(p[0]); mats.append(r[1] if mats[-1].tobytes() == r[0] else (m.astype(np.float64) @ r[2])[:, :3].reshape(-1, 12).astype(np.float32))
        if not rows: return np.zeros(0, np.int64)
        rows, mats = np.concatenate(rows), np.ascontiguousarray(np.concatenate(mats)); other = (mats.view(np.uint32) != w.matrix[rows].view(np.uint32)).any(1); rows, mats = rows[other], mats[other]
        if len(rows): w.matrix = w.matrix.copy(); w.matrix[rows] = mats  # a copy: self.prev holds the places before
        return rows

    def _swept(self, dg, w, shaped):
        """The same from a look at all instances; None when they are not the ones of the last walk."""
        oi = dg.object_instances; own, placed = w.lane[:2]
        try:
            if not np.array_equal(G.read(oi, 'random_id', w.n, np.int32), w.random): return None  # a hash of the names of the object and of the one that places it, and of the persistent id
            m = np.ascontiguousarray(self._matrices(oi, w.n))
            if any(w.obs[own[k]].instance_type in ('VERTS', 'FACES') for k in shaped & placed.keys()) and not (np.array_equal(G.read(oi, 'orco', w.n * 3, np.float32).reshape(w.n, 3), w.orco) and np.array_equal(G.read(oi, 'uv', w.n * 2, np.float32).reshape(w.n, 2), w.uv)): return None
        except (RuntimeError, TypeError): return None  # more of them, or fewer
        rows = np.flatnonzero((m.view(np.uint32) != w.matrix.view(np.uint32)).any(1)); w.refs.clear()
        if len(rows): w.matrix = m
        return rows

    @staticmethod
    def _index(w):
        if w.slot is None: w.slot = np.full(w.n, -1, np.int64); w.slot[np.array(w.index, np.int64)] = np.arange(len(w.index)); w.at = {id(f): j for j, f in enumerate(w.infos)}

    def _replace(self, w, pairs, flips):
        """Puts new records in the place of the old ones, wherever those are."""
        self._index(w); lamps = {i: j for j, i in enumerate(w.lights)}; own = w.lane[0]; now = {id(f): g for f, g in pairs}; many = False
        for f, g in pairs:
            i = own.get(f.owner)
            if i is None or w.rows[i] is not f: many = True; continue
            w.rows[i] = g
            if g.kind == 'light':
                if i in lamps: w.which_l[lamps[i]] = g
            elif w.slot[i] >= 0: w.which[w.slot[i]] = g
        if many:
            for l in (w.rows, w.which, w.which_l): l[:] = [now.get(id(f), f) for f in l]
            w.lane = None
        for f, g in pairs:
            if (j := w.at.pop(id(f), None)) is not None: w.infos[j] = g; w.at[id(g)] = j
        w.empties = [now.get(id(f), f) for f in w.empties]
        w.emitters = {k: (ob, now.get(id(o), o), [(now.get(id(f), f), n) for f, n in fs], r) for k, (ob, o, fs, r) in w.emitters.items()}
        for i, g in flips:
            f, w.rows[i] = w.rows[i], g; w.none.pop(i, None)
            if g == (): w.none[i] = f.owner, 0
        if flips: self._sort(w)

    def _mask(self, ob, par, dg):
        m = ray_mask(ob)
        if par is not None and par.as_pointer() != ob.as_pointer(): m &= ray_mask(par)
        o = par if par is not None else ob
        if o.indirect_only_get(view_layer=self.view_layer): m &= ~CAMERA
        return m

    def _info(self, dg, w, x, ob, io, par, objects):
        """() when the object renders nothing."""
        t = ob.type; src = io or ob
        if t in IGNORED or t in CONVERTED: return ()
        warn = self.warn if not w.light else Warnings()
        if t != 'LIGHT' and t not in GEOMETRY: warn.add(f'Objects of type {t.replace("_", " ").title()} are not supported', ob.name); return ()
        if t in LAYER_FILTER and not getattr(self.view_layer, LAYER_FILTER[t], True): return ()
        if self.v3d is not None and not (par or ob).visible_in_viewport_get(self.v3d): w.blind.add(uid(par) if par is not None else 0); return ()
        own = io is not None and par is not None and io.as_pointer() == par.as_pointer()  # geometry an object generates itself, not a dupli
        f = Info(); f.name = src.name; f.owner = uid(src); f.parent = uid(par) if par is not None else 0
        same = io is None or data_pointer(ob) == data_pointer(io)  # the object's own data, not geometry that was generated
        f.key = (f.owner, 0 if io is None else uid(src.original.data) if same and src.original.data else uid(ob.data) if ob.data else 0, t if own else '', 0 if own else f.parent); f.psys = None; f.mat = None; f.linking = None
        f.mask = self._mask(src, par, dg); f.ob = src; f.par = par if io is not None else None; f.own = own
        if not f.mask: w.blind.add(f.parent); return ()
        if t == 'LIGHT':
            f.kind = 'light'; f.light = ob.data; f.light_group = self._light_group(src); f.motion = True; ll = src.light_linking; f.linking = (ll.receiver_collection, ll.blocker_collection) if ll_used(src) else None; return f
        f.light = None; f.kind = t; self._blurred(f, src)
        if w.light:  # only identity, geometry and transforms are used at shutter and vector steps
            f.geo = self._geo(w, ob, src, same, f, objects)
            if t == 'MESH' and io is None and V.gas_domain(ob): f.geo.kind = 'SMOKE'
            return f
        f.object_index = f.owner & 0xffffffff; f.random = name_random_id(f.name); self._traits(f, src, par, io is not None, dg)
        if io is not None and not own and x is not None:
            ps = x.particle_system
            if ps is not None: f.psys = ps
        f.slots = self._slots(ob); f.geo = self._geo(w, ob, src, same, f, objects)
        ds = t == 'MESH' and io is None and V.gas_domain(ob)
        if ds: f.geo.mod = ds; f.geo.kind = 'SMOKE'
        if ll_used(src): warn.add('Light linking works for lamps only, not for emissive objects', src.name)
        return f

    @staticmethod
    def _blurred(f, src): cycles = getattr(src, 'cycles', None); f.motion = getattr(cycles, 'use_motion_blur', True); f.deform = f.motion and getattr(cycles, 'use_deform_motion', True)

    def _traits(self, f, src, par, copy, dg):
        """What an object, and the one that places its copy, say about the instance beside mask, materials, geometry and place."""
        owner = par if par is not None else src; f.flags = SHADOW_CATCHER * bool(src.is_shadow_catcher or (par is not None and par.is_shadow_catcher)) | HOLDOUT * bool(src.is_holdout or owner.holdout_get(view_layer=dg.view_layer_eval)) | IS_INSTANCE * bool(copy)
        f.pass_index = max(src.pass_index, 0); f.crypto = crypto_id(src.name); top = src
        while top.parent: top = top.parent
        f.asset = crypto_id(top.name); f.light_group = self._light_group(src); f.color = tuple(src.color); f.terminator = src.shadow_terminator_geometry_offset

    def _slots(self, ob):
        ov = self.view_layer.material_override; return [ov] if ov is not None and ob.type != 'VOLUME' else [s.material for s in ob.material_slots]

    def _light_group(self, ob):
        n = ob.lightgroup
        if not n: return NONE
        return next((i for i, g in enumerate(self.view_layer.lightgroups) if g.name == n), NONE)

    def _geo(self, w, ob, src, real, f, objects):
        """Shared geometry record. Objects without modifiers share the mesh of their data-block."""
        lazy = real and ob.type == 'MESH' and len(src.modifiers) > 0 and src.mode != 'EDIT'; data = src.original.data if lazy else ob.data; p = (src if lazy else data).as_pointer(), ob.type; g = objects.get(p)
        if g is None:
            g = objects[p] = Geo(); du = uid(data); g.data, g.kind, g.who, g.slots, g.mod, g.psys, g.pre = None if lazy else data, ob.type, src.name, {}, None, None, None
            # `real`: the object's own evaluated data. Generated geometry has no id of its own: its owner and order of appearance identify it
            g.real = real; g.ob = src; g.deform = f.deform; g.orco = False
            changed = len(src.modifiers) > 0 or (getattr(src.original.data, 'shape_keys', None) is not None)
            if real and not changed and du: g.key = ('data', du, ob.type); g.uids = {du, f.owner} if src.data is None else {du}
            elif real: g.key = ('object', f.owner, ob.type); g.uids = {du, f.owner}; g.orco = changed
            else: n = w.generated.get((uid(src), ob.type), 0); w.generated[uid(src), ob.type] = n + 1; g.key = ('generated', uid(src), n, ob.type); g.uids = {uid(src), du, uid(src.original.data) if src.original.data is not None else 0}
            g.uids.discard(0)
            if any(m.type == 'SUBSURF' and getattr(m, 'use_adaptive_subdivision', False) for m in (list(src.modifiers)[:-1] if real and ob.type == 'MESH' else src.modifiers)): self.warn.add('Adaptive subdivision only works as the last modifier of a mesh: the fixed subdivision level is used', src.name)
        return g

    def _hair_infos(self, dg, w, ob, i, par=None):
        """Legacy particle hair of an emitter, one curves object per particle system."""
        if not get(self.view_layer, 'use_strand', True): return
        for mod in ob.modifiers:
            if mod.type != 'PARTICLE_SYSTEM' or not (mod.show_viewport if self.preview else mod.show_render): continue
            ps = mod.particle_system; st = ps.settings
            if st.type != 'HAIR' or st.render_type != 'PATH': continue
            base = Info(); base.kind = 'HAIR'; base.name = ob.name; base.mask = self._mask(ob, par, dg); base.key = (uid(ob), hash(ps.name) & 0xffff, 'HAIR', uid(par) if par else 0); base.psys = None; base.light = None; base.mat = None; base.ob = ob; base.par = par; base.own = False; base.linking = None; base.parent = uid(par) if par is not None else 0
            if not base.mask: continue
            base.flags = SHADOW_CATCHER * bool(ob.is_shadow_catcher) | HOLDOUT * bool(ob.is_holdout or (par or ob).holdout_get(view_layer=dg.view_layer_eval)) | IS_INSTANCE * bool(par)
            base.object_index = uid(ob) & 0xffffffff; base.pass_index = max(ob.pass_index, 0); base.crypto = crypto_id(ob.name); base.asset = base.crypto; base.light_group = self._light_group(ob); base.color = tuple(ob.color); base.random = name_random_id(ob.name); base.owner = uid(ob)
            base.terminator = 0.; base.motion = get(ob, 'cycles.use_motion_blur', True); base.deform = base.motion and get(ob, 'cycles.use_deform_motion', True)
            sl = [s.material for s in ob.material_slots]; base.slots = [sl[min(max(st.material, 1), len(sl)) - 1]] if sl else []
            if self.view_layer.material_override: base.slots = [self.view_layer.material_override]
            g = Geo(); g.key = ('hair', uid(ob), ps.name); g.kind, g.ob, g.mod, g.psys, g.data, g.who, g.slots, g.real, g.orco = 'HAIR', ob, mod, ps, ob.data, f'{ob.name}/{ps.name}', {}, True, False
            g.pre = None; g.uids = {uid(ob), uid(ob.data), uid(st)}; g.matrix = np.array(ob.matrix_world.inverted_safe(), np.float32)[:3]; g.deform = base.deform; base.geo = g; w.hair.append((i, base))

    # materials --------------------------------------------------------------------------------------------------------------
    def _materials(self, dg, w):
        if self.dirty and 'groups' in self.dirty: self.materials.invalidate()
        elif self.dirty is not None: self.materials.check_transforms(dg)
        blocks = {}
        for f in w.infos:
            f.mat = []
            for m in f.slots:
                key = uid(m) if m is not None else 0
                blocks[key] = m; f.mat.append(key)
        lights = {uid(f.light): f.light for f in w.which_l}; world = self._active_world(dg)
        todo = [m for k, m in blocks.items() if ('material', k) not in self.materials.entries or ('material', k) in self.materials.dirty]
        yield from self.materials.fetch(todo + [x for x in [world] if x is not None] + [l for l in lights.values() if l.node_tree], trim=self.carried)
        yield from self.ctx.ready()
        self.used_keys = {('material', 0)}; entries = {0: self.materials.get(None)}
        for k, m in blocks.items(): entries[k] = self.materials.get(m); self.used_keys.add(('material', k)); yield None
        w.blocks = blocks; self._assign(w.infos, entries)

    def _ahead(self, w):
        """Lets Blender subdivide one mesh after the other while images are decoded: it does so when it is asked for the mesh, on the thread that asks. For the first reading only: later ones ask for few meshes, and know which ones when the materials are compiled."""
        if self.meshes: return
        for g in {id(f.geo): f.geo for f in w.infos}.values():
            if g.kind == 'MESH' and g.real and any(m.type == 'SUBSURF' for m in g.ob.modifiers): g.ob.data; yield True

    def _recompile(self, dg, w):
        """After _reread: only the edited materials and the records made again. -> keys of the geometries to look at, or None when all materials have to be gone through."""
        m = self.materials
        if 'groups' in self.dirty: return None
        m.check_transforms(dg); old = {k: m.entries[k] for k in m.dirty & self.used_keys if k in m.entries}; new = [f for f in w.infos + w.empties if f.mat is None]
        for f in new: f.mat = [uid(b) if b is not None else 0 for b in f.slots]
        if any(k[0] != 'material' or k[1] and k[1] not in w.blocks for k in old) or any(k not in w.blocks for f in new for k in f.mat): return None
        todo = {k: w.blocks.get(k[1]) for k in old}; m.prefetch(list(todo.values()))
        for k, b in todo.items():
            e = m.get(b)
            if e.id != old[k].id or e.attrs != old[k].attrs: return None
        self._assign(new, {0: m.get(None), **{k: m.get(w.blocks[k]) for f in new for k in f.mat}}); return {f.geo.key for f in new}

    @staticmethod
    def _assign(infos, entries):
        # Most scene materials have many users: each entry was validated once per sync.
        for f in infos:
            es = [entries[k] for k in f.mat] or [entries[0]]; f.mat = [e.id for e in es]
            f.asked = set()
            for e in es:
                for a, kind in e.attrs:
                    if kind == 0: f.geo.slots[a] = True
                    elif kind in (1, 2): f.asked.add((a, kind))

    def _prepare(self, dg, w):
        """The kernels depend on the node types in use: with world and lamps compiled as well, they can be built while the geometry is exported."""
        wo = self._active_world(dg)
        if wo is not None and wo.node_tree and getattr(wo, 'use_nodes', True): self.materials.get(wo, 'world')
        for f in w.which_l:
            if getattr(f.light, 'use_nodes', False) and f.light.node_tree: self.materials.get(f.light, 'light')
        self.early() if self.early else self.ctx.prepare()

    # geometry ---------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _temporary(g): return g.real and (g.ob.mode == 'EDIT' or any(m.type == 'SUBSURF' for m in g.ob.modifiers))  # edit mode data and subdivision left to the GPU only become a mesh through to_mesh()

    def _whole(self, g):
        """(the mesh of this geometry, whether to_mesh() made it for us)"""
        d = g.data
        if not self._temporary(g): return d, False
        me = g.ob.to_mesh()
        if me is not None and d is not None and g.ob.mode != 'EDIT' and G.counts(me) == G.counts(d): g.ob.to_mesh_clear(); return d, False  # the data is the whole mesh already. The other one shares its arrays, and Blender copies each of them as soon as anybody asks where it lies
        return me, True

    @staticmethod
    def _plain(q): return repr(q and sorted((n, v if isinstance(v, (int, float, tuple)) else list(v)) for n, v in q.items())).encode()

    def _inputs(self, dg, geos, dice):
        """Keys of what subdivided meshes are made from, and the geometries that have not changed going by that: Blender never has to subdivide those."""
        keys = G.Keys(); nodes = self.materials.keys or NodeKeys(); hold = []  # hold: the meshes whose arrays wait for their keys
        try:
            for k, g in geos.items():
                if g._data is None and g.kind == 'MESH' and (s := G.inputs(g.ob, dg, nodes) or G.cage(g.ob, dg, g.slots, g.orco, nodes)) is not None: keys.add(k, s[0] + self._plain(dice.get(k)), s[1]); hold.append(s[2:])
            for k, v in keys.get().items(): geos[k].pre = v
        finally: keys.get(); hold.clear()
        return {k for k, g in geos.items() if g.pre is not None and (c := self.meshes.get(k)) is not None and c.pre == g.pre and c.kind == g.kind and self._need(g, k, dice) <= c.attrs}

    @staticmethod
    def _need(g, k, dice): return frozenset(g.slots) | ({('dicing', dice[k]['key'])} if k in dice else frozenset())

    def _sources(self, geos, dice, skip):
        """Keys of everything the meshes are made from: {geometry key: (digest, digest of the corner values)}. Reads all of it, every time.
        Second: the corner values themselves where nothing else changed."""
        keys = G.Keys(); temp = []; loose = {}; copies = {}; held = sum(a.nbytes for c in self.meshes.values() for a in (c.loose or {}).values())
        try:
            for k, g in geos.items():
                if g.kind != 'MESH' or skip(k, g): continue
                me, made = self._whole(g)
                if made: temp.append(g.ob)
                if me is None: continue
                head, arrays, loose[k] = G.source(me, g.slots, g.orco)
                keys.add((k, 0), head + self._plain(dice.get(k)), arrays); keys.add((k, 1), b'', loose[k].values())
            found = keys.get(); out = {k: (found[k, 0], found[k, 1]) for k in loose}
            for k, (a, b) in out.items():
                c = self.meshes.get(k)
                if c is None or c.src is None or c.src[0] != a or c.src[1] == b: continue
                if c.loose and G.close(loose[k], c.loose): out[k] = c.src; continue
                # only the corner values are different: an edit, or the last bits of a subdivision. The next render can tell if it has these to compare with
                size = sum(memoryview(v).nbytes for v in loose[k].values()); held += size
                if held <= LOOSE_LIMIT: copies[k] = {n: np.frombuffer(v, np.float32).copy() for n, v in loose[k].items()}
            return out, copies
        finally:
            keys.get()  # the arrays are Blender's: after this nothing looks at them any more
            for ob in temp: ob.to_mesh_clear()

    def _extract(self, dg, g, positions_only=False, warn=None, known=None):
        """-> MeshData or None, or G.SAME for hair whose key is still `known`."""
        need = g.slots; d = g.data; warn = self.warn if warn is None else warn
        if g.kind in ('MESH', 'SMOKE'):
            ob = g.ob; me, temp = self._whole(g)
            try:
                if positions_only: return G.positions(me)
                if g.kind == 'MESH' and me is not None and self.fast_meshes and R.available() and (j := R.prepare(me, need, g.orco)) is not None:
                    for x in j.notes: warn.add(x, g.who)
                    m = j.run()
                    for x in j.late: warn.add(x, g.who)
                    return m
                m = G.mesh(me, need, warn, g.who, undeformed=g.orco)
                if m is not None and g.kind == 'SMOKE': self._grids(g, m, V.smoke(g.mod, m, need, warn, g.who))
                return m
            finally:
                if temp: ob.to_mesh_clear()
        if g.kind == 'CURVES': return G.curves(d, need, warn, g.who, self.hair_shape)
        if g.kind == 'HAIR': return G.particle_hair(g.ob, g.mod, g.psys, need, g.matrix, self.preview, warn, g.who, self.hair_shape, known)
        if g.kind == 'POINTCLOUD': return G.points(d, need, warn, g.who)
        if g.kind == 'VOLUME':
            r = V.volume(d, need, warn, g.who, not g.real or len(g.ob.modifiers) > 0)
            if r is None: return None
            self._grids(g, *r); return r[0]
        return None

    def _grids(self, g, mesh, grids):
        old = self.meshes.get(g.key); ids = list(old.images) if old else []
        for i, gr in enumerate(grids):
            a = gr.data; z, y, x, c = a.shape; v = self.ctx.image(a, x, y, 3 if c == 1 else 2, mips=False, depth=z, id=ids[i] if i < len(ids) else None)
            if i < len(ids): ids[i] = v
            else: ids.append(v)
            mesh.grids.append((gr.name, v, c, gr.matrix.tolist()))
        for v in ids[len(grids):]: self.ctx.image_remove(v)
        mesh.images = ids[:len(grids)]

    def _dicing(self, dg, g):
        """Adaptive subdivision of the last Subdivision modifier, on top of its evaluated levels, with the rates of the scene. The result is kept
        while the viewport camera moves (as in Cycles): `key` holds the settings without the camera."""
        if g.kind != 'MESH' or not g.real or not len(g.ob.modifiers): return None
        s = g.ob.modifiers[-1]; sc = dg.scene; c = getattr(sc, 'cycles', None)
        if s.type != 'SUBSURF' or not getattr(s, 'use_adaptive_subdivision', False) or not (s.show_viewport if self.preview else s.show_render): return None
        space = int(s.adaptive_space == 'OBJECT'); rate = get(c, 'preview_dicing_rate' if self.preview else 'dicing_rate', 1.); rate = s.adaptive_object_edge_length * rate if space else max(.1, s.adaptive_pixel_size * rate)
        v = self._dicing_view
        if v is None: v = self._dicing_view = self._view(); cam = get(c, 'dicing_camera', None); r = sc.render; a = r.pixel_aspect_x, r.pixel_aspect_y; v = self._dicing_view = v if cam is None else camera.from_object(cam.evaluated_get(dg), *v.res, a, (0., 1., 0., 1.), warn=self.warn)
        if not space and min(v.res) <= 0: return None
        n = get(c, 'max_subdivisions', 12); off = max(get(c, 'offscreen_dicing_scale', 4.), 1.); W, H = (max(int(round(x)), 1) for x in v.res)
        return dict(key=(space, round(rate, 6), n, round(off, 4), None if space or self.preview else (W, H, *affine(v.matrix), *v.frustum)), space=space, rate=rate, maxSubdivisions=n, width=W, height=H, cameraType=v.type, offscreenScale=off, matrix=affine(g.ob.matrix_world), worldToCamera=affine(v.matrix.inverted()), frustum=v.frustum)

    def _recut(self, dg, w):
        """Keys of the adaptively subdivided meshes that would be cut otherwise now: the camera of a final render is elsewhere, or a rate is another one, which Blender does not report."""
        return {k for k, g in w.diced.items() if (c := self.meshes.get(k)) is None or not self._need(g, k, {k: q} if (q := self._dicing(dg, g)) else {}) <= c.attrs}

    def _geometry(self, dg, w, steps, progress, only=None, around=None):
        """only: keys of the geometries that can be different, beside those of edited data. around: the frames before and after, for the Vector pass."""
        geos = {}
        for f in w.infos + w.empties:
            g = geos.setdefault(f.geo.key, f.geo)
            if g is not f.geo: g.slots.update(f.geo.slots); f.geo = g
        uploads = 0; self.seen_geo = set(geos); moved = set(); look = geos if only is None else {k: g for k, g in geos.items() if k in only or g.uids & self.dirty}; dice = {k: q for k, g in look.items() if (q := self._dicing(dg, g))}; w.diced = {k: g for k, g in w.diced.items() if k in geos and k not in look} | {k: look[k] for k in dice}
        for s in steps or around or (): moved |= s['deformed'].keys()
        # What follows the reading of a mesh (bounds, checksum, the copy into the library) runs on one other thread, in the order of the
        # meshes, while this one reads the next mesh from Blender. Only that thread talks to the library meanwhile: drain() waits for
        # it before this thread does. TAMBORA_GEO_THREADS=1: everything here, as before.
        src, copies, known = {}, {}, set()
        if self.track and steps is None: known = self._inputs(dg, geos if self.dirty is None else {k: g for k, g in look.items() if any(u in self.dirty or ('soft', u) in self.dirty for u in g.uids)}, dice) - moved
        if self.track and self.dirty is None:
            src, copies = self._sources(geos, dice, lambda k, g: k in known or k in moved or steps is not None and g.data.attributes.get('velocity') is not None)
        def still(k, g):
            """Nothing but the mesh as it is now matters: no other shape within the shutter time, and no velocity that tells one."""
            return k not in moved and (steps is None or not g.deform or (me := g.data) is None or me.attributes.get('velocity') is None)
        def ahead(k, g):
            """The job of reading this mesh on a thread of the pool, for final renders: there Blender's arrays stay where they are until all of this is done."""
            if not self.track or worker is None or g.kind != 'MESH' or not self.fast_meshes or not R.available() or not still(k, g): return None
            me, made = self._whole(g)
            if made: g.ob.to_mesh_clear(); return None
            return None if me is None else R.prepare(me, g.slots, g.orco)
        # No following mesh to read in parallel with a lone viewport upload.
        threaded = par.WORKERS > 1 and UPLOAD_THREAD and (not self.preview or len(look) > 1)
        done = [0]; held = [0]; pending = deque(); worker = ThreadPoolExecutor(1, thread_name_prefix='tambora-upload') if threaded else None
        def drain(keep=0):
            while len(pending) > keep:
                while not pending[0].done(): yield pending[0]
                f = pending.popleft(); held[0] -= getattr(f, 'size', 0); f.result()  # raises what the upload raised
        def finish(k, g, m, new, c):
            upload(k, g, m, new, c)
            if self.partial is not None: self.partial.add(k)
        def upload(k, g, m, new, c):
            warn = new.notes
            if isinstance(m, tuple):  # read by the library on a thread of the pool
                job, m = m; m = m.result(); m.dicing = dice.get(k)
                for x in job.notes + job.late: warn.add(x, g.who)
            new.empty = False; new.verts = len(m.pos); new.tris = len(m.idx) if m.idx is not None else 0; new.lo, new.hi = G.bounds(m.pos) if m.bounds is None else m.bounds
            if m.finite != (True, True) and not (np.isfinite(new.lo).all() and np.isfinite(new.hi).all()): warn.add('Geometry contains invalid (NaN or infinite) coordinates; they are moved to the origin', g.who); m.pos = np.nan_to_num(m.pos, nan=0, posinf=0, neginf=0); new.lo, new.hi = G.bounds(m.pos)
            if m.normals is not None and m.finite != (True, True) and not np.isfinite(m.normals).all(): m.normals = np.nan_to_num(m.normals, nan=0, posinf=0, neginf=0)
            fibres = ('CURVES', 'HAIR', 'POINTCLOUD')
            if self.track and g.kind in fibres:
                new.src = m.src if m.src is not None and m.pos_next is None and k not in moved else m.digest()  # digest: no short way to what they are made from: read again, but not sent again
                if c is not None and c.id is not None and c.src == new.src: new.id, new.sum = c.id, c.sum; self.meshes[k] = new; return
            # A rig can tag every expression mesh for every frame. Compare all
            # exported streams, including animated UVs and split normals.
            new.sum = m.fingerprint() if self.use_sums or (self.preview and g.kind == 'MESH') else None
            if c is not None and c.id is not None and new.sum is not None and c.sum == new.sum: new.id = c.id; self.meshes[k] = new; return
            same = c is not None and c.id is not None and (c.kind in fibres) == (g.kind in fibres)
            if c is not None and c.id is not None and not same: self.ctx.mesh_remove(c.id)
            if c is not None and same and not self.still: m.flags |= 1  # seen changing: prefer fast builds
            try: new.id = (self.ctx.curves if m.radii is not None else self.ctx.mesh)(m, id=c.id if same else None)
            except B.TamboraError as e:  # out of memory and a lost device end the render; one refused object does not
                if e.code in (2, 3): raise
                warn.add(f'Geometry refused by the engine library and left out: {e}', g.who)
                if same: self.ctx.mesh_remove(c.id)
                new.id, new.sum, new.empty = None, None, True
            self.meshes[k] = new; done[0] += 1
        try:
            for n, (k, g) in enumerate(look.items()):
                c = self.meshes.get(k); need = self._need(g, k, dice); sig = None
                if k in known: c.uids = g.uids; continue
                if self.partial is not None and steps is None:
                    if k in self.partial and c is not None and need <= c.attrs: c.uids = g.uids; continue
                    self.partial.discard(k)
                if c is not None and self.dirty is not None and not (g.uids & self.dirty) and need <= c.attrs and k not in moved and g.kind != 'SMOKE':
                    if not any(('soft', u) in self.dirty for u in g.uids): continue
                    if self.use_sums and g.kind == 'MESH':  # maybe another mesh. The first time it is read and compared as it is sent, from then on by its signature: what moves in every frame needs none
                        sig = G.signature(g.data, g.slots, g.orco)
                        if G.alike(c.sig, sig): continue
                key = src.get(k)
                if key is not None and c is not None and c.src == key and c.kind == g.kind and need <= c.attrs: c.uids = g.uids; c.pre = g.pre; continue
                # Blender re-evaluates entire shape-key stacks for a single
                # driver. Compare evaluated inputs before expanding triangles.
                # GPU subdivision and edit cages need _whole() first.
                if self.preview and g.kind == 'MESH' and not self._temporary(g) and not steps and not around and k not in dice:
                    sig = G.viewport_key(g.data, g.slots, g.orco)
                    if sig is not None and c is not None and c.id is not None and c.sig == sig and need <= c.attrs:
                        c.uids = g.uids
                        continue
                if n % 16 == 0: progress(n / len(look))
                yield None
                if g.kind in ('SMOKE', 'VOLUME'): yield from drain()  # their grids go to the library from this thread
                new = Cached(); new.notes = Warnings(); new.src = key; new.pre = None if k in moved else g.pre; new.loose = copies.get(k); fixed = self.track and k not in moved
                if (j := ahead(k, g)) is not None:
                    new.attrs, new.uids, new.kind, new.images, new.sig = need, g.uids, g.kind, [], sig; size = j.size()
                    while pending and (len(pending) >= 64 or held[0] + size > READ_LIMIT): yield from drain(len(pending) - 1)
                    held[0] += size; f = par.pool().submit(j.run); pending.append(worker.submit(finish, k, g, (j, f), new, c)); pending[-1].size = size; continue
                m = self._extract(dg, g, warn=new.notes, known=c.src if fixed and c is not None and c.kind == g.kind and c.id is not None and need <= c.attrs else None)
                if m is G.SAME: c.uids = g.uids; continue
                new.attrs, new.uids, new.kind, new.images = need, g.uids, g.kind, getattr(m, 'images', []); new.sig = sig
                if m is None:
                    yield from drain()
                    if c is not None and c.id is not None: self.ctx.mesh_remove(c.id)
                    new.id, new.sum, new.tris, new.verts, new.empty = None, None, 0, 0, True; self.meshes[k] = new
                    if self.partial is not None: self.partial.add(k)
                    continue
                m.dicing = dice.get(k)
                if steps and g.kind in ('VOLUME', 'SMOKE'): new.notes.add('Motion blur of volumes is not supported', g.who)
                elif steps and k in moved: self._deform(m, g, steps)
                elif around and k in moved: self._step(dg, m, g, around)
                elif steps is not None and g.kind == 'MESH' and g.deform: self._velocity(dg, m, g, steps)
                m.own()
                if worker is None: finish(k, g, m, new, c)
                else: yield from drain(3); pending.append(worker.submit(finish, k, g, m, new, c))  # at most four meshes wait with their arrays
            yield from drain()
        finally:
            if worker is not None: worker.shutdown(wait=True, cancel_futures=True)  # after an error: nothing of this loop still runs
        for k in geos:
            if k in self.meshes: self.warn.merge(self.meshes[k].notes)
        return uploads + done[0]

    # motion -----------------------------------------------------------------------------------------------------------------
    @staticmethod
    def set_frame(engine, f): i = math.floor(f); engine.frame_set(i, subframe=float(f - i))

    def _at(self, dg, engine, frame, view, positions=False):
        """State at another time: transforms, camera and (for geometry that the frame change touched) positions."""
        now = dg.scene.frame_current + dg.scene.frame_subframe; self.set_frame(engine, frame)
        touched = {uid(u.id) for u in dg.updates if u.is_updated_geometry or isinstance(u.id, (bpy.types.Mesh, bpy.types.Curves, bpy.types.PointCloud))}
        w = self.walk(dg, light=True); s = dict(view=view(), matrix=w.matrix, keys=self._identity(w), walk=None, deformed={})
        if positions:
            geos = {f.geo.key: f.geo for f in w.infos if f.geo.deform and f.geo.uids & touched}
            for k, g in geos.items():
                if g.kind == 'MESH': s['deformed'][k] = self._extract(dg, g, positions_only=True)
                elif g.kind in ('CURVES', 'HAIR', 'POINTCLOUD'): m = self._extract(dg, g); s['deformed'][k] = m.pos if m is not None else None
        s['touched'] = touched; self.set_frame(engine, now); return s

    def _motion(self, dg, engine, motion, view): return [self._at(dg, engine, t, view, positions=True) | {'time': t} for t in motion]

    def _deform(self, m, g, steps):
        k = g.key; a, b = (s['deformed'].get(k) for s in steps); n = len(m.pos)
        if not g.deform: return
        if (a is not None and len(a) != n) or (b is not None and len(b) != n): self.warn.add('Topology changes during the shutter time: no deformation blur', g.who); return
        if a is not None: pos = a
        else: pos = m.pos
        if b is not None and not np.array_equal(pos, b): m.pos, m.pos_next = np.ascontiguousarray(pos), np.ascontiguousarray(b); m.flags |= 1

    def _step(self, dg, m, g, around):
        """Vector pass: the way of every point to the frame before and after, in object space, as attributes that data_passes.comp reads."""
        v = None; n = len(m.pos)
        for name, s, sign in zip(('.step_prev', '.step_next'), around, (-1, 1)):
            p = s['deformed'].get(g.key)
            if p is not None and len(p) == n: d = p - m.pos
            elif p is None or g.kind != 'MESH' or (v := G.velocity(g.data, n) if v is None else v) is None: continue  # as if it stood still
            else: d = v * (sign * dg.scene.render.fps_base / dg.scene.render.fps)
            d = np.ascontiguousarray(d, np.float32)
            if d.any() and np.isfinite(d).all(): m.attrs.append((name, 0, d))

    def _velocity(self, dg, m, g, steps):
        """Meshes whose topology changes every frame (Alembic, fluids) carry a velocity attribute in units per second."""
        a = g.data.attributes.get('velocity')
        if a is None: return
        v = G.velocity(g.data, len(m.pos))
        if v is None: return
        r = dg.scene.render; now = dg.scene.frame_current; fps = r.fps / r.fps_base; p = m.pos; m.pos = (p + v * ((steps[0]['time'] - now) / fps)).astype(np.float32); m.pos_next = (p + v * ((steps[1]['time'] - now) / fps)).astype(np.float32)

    @staticmethod
    def _identity(w):
        """(info keys per instance, persistent ids) used to find the same instance at another time."""
        keys = [f.key for f in w.which]; ix = np.array(w.index, np.int64); return keys, w.persistent[ix] if len(ix) else np.zeros((0, 8), np.int32), ix

    def _match(self, keys, pid, other):
        """Row in other's matrices for each current instance; -1 when it did not exist."""
        ok, op, oi = other['keys']
        if len(ok) == len(keys) and ok == keys and np.array_equal(pid, op): return oi
        table = {(k, p.tobytes()): i for k, p, i in zip(ok, op, oi)}; return np.array([table.get((k, p.tobytes()), -1) for k, p in zip(keys, pid)], np.int64)

    def _same_places(self, w):
        """The library knows an instance by its place in the list: where some come or go, those that stay keep theirs. New ones fill the gaps."""
        if not self.prev or not w.which: return
        (ok, op, _), (keys, pid, _) = self.prev['keys'], self._identity(w); n = len(keys)
        if len(ok) == n and ok == keys and np.array_equal(pid, op): return
        r = self._match(keys, pid, {'keys': (ok, op, np.arange(len(ok)))}); order = np.full(n, -1, np.int64); stay = (r >= 0) & (r < n); order[r[stay]] = np.flatnonzero(stay)
        put = np.zeros(n, bool); put[order[order >= 0]] = True; order[order < 0] = np.flatnonzero(~put); w.which = [w.which[j] for j in order]; w.index = [w.index[j] for j in order]

    # instances ----------------------------------------------------------------------------------------------------------------
    def _linking(self, w):
        """Numbers the sets that light and shadow linking need; costs nothing in scenes without it."""
        used = [f.linking for f in w.which_l if f.linking] if self.use_lights else []; self.links = None
        if not used: return
        self.links = a, b = Sets({r for r, _ in used}, self.warn), Sets({k for _, k in used}, self.warn)
        ids = lambda f: next((o for o in (f.owner, f.parent) if o and any(o in x for s in (a, b) for r in s.rules.values() for x in r)), f.owner)  # an instance follows its source object, else the object that places it
        for f in w.infos: k = ids(f); f.linking = a.index(k), b.index(k)

    def _prototypes(self, infos, cache=True):
        """Cache packed instance properties, independent of the number of copies and all motion data."""
        inputs = [(self.meshes[f.geo.key].id, tuple(f.mat), f.flags, f.mask | SSS, f.object_index, f.pass_index, f.crypto, f.asset,
                   f.light_group, f.color, f.terminator, f.linking) for f in infos]
        if cache and self.proto_cache is not None and inputs == self.proto_cache[0]: return self.proto_cache[1:]
        proto = np.zeros(len(infos), INSTANCE); table = []; offsets = {}
        # Fill entire columns so a moving scene does not pay for a Python
        # structured-array assignment per object and field.
        if inputs:
            mesh, slots, flags, mask, obj, index, crypto, asset, group, color, terminator, links = zip(*inputs)
            for mats in slots:
                if mats not in offsets: offsets[mats] = len(table); table.extend(mats)
            proto['mesh'] = mesh
            proto['materialOffset'] = [offsets[mats] for mats in slots]
            proto['materialCount'] = [len(mats) for mats in slots]
            proto['flags'], proto['mask'] = flags, mask
            proto['objectIndex'], proto['passObject'] = obj, index
            proto['cryptoObject'], proto['cryptoAsset'] = crypto, asset
            proto['lightGroup'], proto['particleIndex'] = group, NONE
            proto['color'], proto['terminatorOffset'] = color, terminator
            if any(links): proto['receiverSet'], proto['blockerSet'] = zip(*(v or (0, 0) for v in links))
        if cache: self.proto_cache = (inputs, proto, table) if (self.use_sums or self.preview) and len(infos) <= 65536 else None
        return proto, table

    def _made_of(self, w):
        """What the finished instances hold beside their places."""
        return [(c.id, c.empty, c.tris, tuple(f.mat), not f.asked) if f.mat is not None and (c := self.meshes.get(f.geo.key)) is not None else None for f in w.infos + w.empties], self.materials.particles(self.used_keys)

    def _patch(self, w, rows, new):
        """The instances of the last sync, some of them at new places (rows) or with new records. -> how many there are, or None when they have to be put together again."""
        keys, which, own = w.static; a = self.array; loose = self.loose; self._index(w); j = w.slot[rows]; j = j[j >= 0]; m = w.matrix[keys[2][j]]; recs = [g for _, g in new if g.kind != 'light']
        if not np.isfinite(m).all() or w.hair and np.isin([i for i, _ in w.hair], rows).any(): return None  # hair strands stand in the row of their object
        last = self.sent.pop('instances', None)
        if last is None: return None  # the library may hold others
        a['matrixPrev'][loose] = a['matrix'][loose]; a['matrixPrev'][j] = a['matrix'][j]; a['matrix'][j] = a['matrixNext'][j] = m; a['objLoc'][j] = m[:, [3, 7, 11]]; sel = np.zeros(0, np.int64)
        if len(j): a['flags'][j] = a['flags'][j] & ~np.uint32(NEGATIVE) | np.where(np.linalg.det(m.reshape(-1, 3, 4)[:, :, :3].astype(np.float64)) < 0, NEGATIVE, 0).astype(np.uint32)
        if recs:
            proto, _ = self._prototypes(recs, cache=False); of = np.full(len(w.infos), -1, np.int64); at = [w.at.get(id(g), -1) for g in recs]; of[[x for x in at if x >= 0]] = [k for k, x in enumerate(at) if x >= 0]; k = of[which]; sel = np.flatnonzero(k >= 0); k = k[sel]
            for n in ('mask', 'objectIndex', 'passObject', 'cryptoObject', 'cryptoAsset', 'lightGroup', 'color', 'terminatorOffset', 'receiverSet', 'blockerSet'): a[n][sel] = proto[n][k]
            a['flags'][sel] = proto['flags'][k] & ~np.where(own[sel], np.uint32(IS_INSTANCE), np.uint32(0)) | a['flags'][sel] & np.uint32(NEGATIVE); one = ~w.inst[keys[2][sel]]; a['random'][sel[one]] = np.array([g.random for g in recs], np.uint32)[k[one]].astype(np.float64) / 0xffffffff
        self.loose = j; self.unsettled = len(j) > 0; self.prev = dict(keys=keys, matrix=w.matrix); self.last_instances = w; self.touched |= len(j) > 0 or len(sel) > 0; at = np.unique(np.concatenate([loose, j, sel]))
        if len(at): self.ctx.instances_at(at, a[at])
        self.sent['instances'] = True; return len(a)

    def _instances(self, dg, w, steps, before, after=None, opened=None, rows=None, new=()):
        if rows is not None and w.static is not None and self.prev is not None and (n := self._patch(w, rows, new)) is not None: return n
        w.slot = w.at = None; ok = [j for j, f in enumerate(w.which) if not self.meshes[f.geo.key].empty]
        if len(ok) != len(w.which): w.cut = True; w.which = [w.which[j] for j in ok]; w.index = [w.index[j] for j in ok]; every = w.infos; w.infos = list({id(f): f for f in w.which}.values()); there = set(map(id, w.infos)); w.empties += [f for f in every if id(f) not in there]
        self._same_places(w); n = len(w.which); a = np.zeros(n, INSTANCE); proto, table = self._prototypes(w.infos)
        row = {id(f): i for i, f in enumerate(w.infos)}
        self.instanced_tris = 0; keys = self._identity(w); bad = own = np.zeros(0, bool)
        if n:
            which = np.fromiter((row[id(f)] for f in w.which), np.int64, n); ix = keys[2]; a[:] = proto[which]; tri = np.array([self.meshes[f.geo.key].tris for f in w.infos]); self.instanced_tris = int(tri[which].sum())
            m = w.matrix[ix]; bad = ~np.isfinite(m).all(1)
            if bad.any(): self.warn.add('Instances with invalid matrices are skipped', w.which[int(np.argmax(bad))].name); keep = ~bad; a, m, ix, which = a[keep], m[keep], ix[keep], which[keep]; w.which = [f for f, k in zip(w.which, keep) if k]; w.index = ix.tolist(); w.cut = True; keys = ([f.key for f in w.which], keys[1][keep], ix); n = len(a)
            det = np.linalg.det(m.reshape(n, 3, 4)[:, :, :3].astype(np.float64)); a['flags'] |= np.where(det < 0, NEGATIVE, 0).astype(np.uint32)
            a['matrix'] = a['matrixNext'] = a['matrixPrev'] = m; a['objLoc'] = m[:, [3, 7, 11]]
            own = np.array([f.own for f in w.infos])[which] & (w.persistent[ix, 1] == 0x7fffffff)  # converted curves, text, ...: one level deep, not a dupli
            a['flags'][own] &= ~np.uint32(IS_INSTANCE); inst = (a['flags'] & IS_INSTANCE) > 0; rid = np.array([f.random for f in w.infos], np.uint32)[which]; rid = np.where(w.inst[ix], w.random[ix].astype(np.uint32), rid); a['random'] = rid.astype(np.float64) / 0xffffffff
            a['duplOrco'] = np.where(inst[:, None], w.orco[ix] * .5 - .5, 0); a['duplUV'] = np.where(inst[:, None], w.uv[ix], 0)
            self._particles(dg, a, w, ix, which)
            moving = np.array([f.motion for f in w.infos])[which]
            if steps:
                for field, s in zip(('matrix', 'matrixNext'), steps): r = self._match(keys[0], keys[1], s); use = (r >= 0) & moving; a[field][use] = s['matrix'][r[use]]
                a['matrixPrev'] = a['matrix']
                if opened: r = self._match(keys[0], keys[1], opened); use = r >= 0; a['matrixPrev'][use] = opened['matrix'][r[use]]
                if self.history: self.opened = dict(keys=(keys[0], keys[1], np.arange(n)), matrix=a['matrix'].copy())
            else:
                prev = before or self.prev
                if prev: r = self._match(keys[0], keys[1], prev); use = r >= 0; a['matrixPrev'][use] = prev['matrix'][r[use]]
                if after: r = self._match(keys[0], keys[1], after); use = r >= 0; a['matrixNext'][use] = after['matrix'][r[use]]  # Vector pass: the library does not blur these
        self.prev = dict(keys=keys, matrix=w.matrix); self.last_instances = w
        table = np.array(table or [self.materials.get(None).id], np.uint32); self._send_instances(a, table)
        w.static = (keys, which, own) if n and not bad.any() and not any(f.asked for f in w.infos) and not (any(f.psys is not None for f in w.infos) and self.materials.particles(self.used_keys)) else None  # see _patch
        names, values = instance_attrs.table(w.infos, which, w.persistent[ix], self.warn, dg.mode == 'RENDER', dg) if n else ([], np.zeros((0, 0, 4), np.float32))
        if names or self.sent.get('attributes', ((),))[0]: self._send('attributes', (tuple(names), values.tobytes()), lambda: self.ctx.instance_attributes(names, values))
        return n

    def _send_instances(self, a, table):
        """Skips identical data: Blender also reports changes that do not concern the render, such as a new selection."""
        old = self.array if self.sent.pop('instances', None) else None; same = old is not None and len(a) == len(old) and np.array_equal(table, self.table) and all(np.array_equal(a[f], old[f]) for f in a.dtype.names if f != 'matrixPrev')
        loose = np.flatnonzero((a['matrix'] != a['matrixPrev']).any(1)); moving = len(loose) > 0  # loose: those that the library still sees moving
        if not same: self.touched = True
        if not same or moving != self.unsettled: self.ctx.instances(a, table)
        self.sent['instances'] = True; self.array, self.table, self.unsettled, self.loose = a, table, moving, loose

    def settle(self):
        """The frame after a movement: nothing moves any more, so the previous transforms become the current ones."""
        if self.unsettled: at = self.loose; self.array['matrixPrev'][at] = self.array['matrix'][at]; self.ctx.instances_at(at, self.array[at]); self.unsettled = False; self.loose = at[:0]
        if self.camera_moved: self.ctx.camera(self.view.desc(prev=self.view)); self.camera_moved = False

    def _send(self, kind, data, fn):
        if self.sent.get(kind) != data: self.sent.pop(kind, None); self.touched = True; fn(); self.sent[kind] = data  # remembered after success: a failed call is repeated by the next render

    def _particles(self, dg, a, w, ix, which):
        """Particle Info node data, for instances that a particle system places."""
        for i, f in enumerate(w.infos):
            if f.psys is None: continue
            sel = np.nonzero(which == i)[0]; pa = f.psys.particles; n = len(pa)
            idx = w.persistent[ix[sel], 0]; inside = (idx >= 0) & (idx < n); sel, idx = sel[inside], idx[inside]  # children have no particle record
            if not len(sel): continue
            rd = lambda p, c: G.read(pa, p, n * c, np.float32).reshape(n, c)[idx] if c > 1 else G.read(pa, p, n, np.float32)[idx]
            a['particleIndex'][sel] = idx; a['particleRandom'][sel] = hash_int_2d(idx).astype(np.float64) / 0xffffffff
            a['particleLoc'][sel], a['particleVel'][sel], a['particleAngVel'][sel] = rd('location', 3), rd('velocity', 3), rd('angular_velocity', 3)
            a['particleAge'][sel] = dg.scene.frame_current - rd('birth_time', 1); a['particleLifetime'][sel] = rd('lifetime', 1); a['particleSize'][sel] = rd('size', 1)

    # lights, world, cleanup ---------------------------------------------------------------------------------------------------
    def _npr(self, scene, w):
        from ..npr import snapshot
        self.materials.set_npr(snapshot(scene, w, self.use_lights, L.color, DIFFUSE, GLOSSY))

    def _lights(self, dg, w):
        out = []
        if not self.use_lights: w.lights, w.which_l = [], []
        for i, f in zip(w.lights, w.which_l):
            li = f.light.type_recast(); prog = NONE; fold = None  # it may be a lamp of another kind by now
            if getattr(li, 'use_nodes', False) and li.node_tree: e = self.materials.get(li, 'light'); fold = e.prog.emission; prog = e.id if e.prog.pc['pcSurface'] != NONE and fold is None else NONE; self.used_keys.add(('light', uid(li)))
            r = L.light(li, w.matrix[i].tolist(), f.mask, f.light_group, prog, self.warn, f.name)
            if r is not None and fold is not None and e.prog.pc['pcSurface'] != NONE: r.color[:] = [c * x for c, x in zip(r.color, fold)]  # nodes without variation: no program to run per light sample
            if r is not None and f.linking: r.receivers, r.blockers = (s.mask(c) for s, c in zip(self.links, f.linking))
            if r is not None: out.append(r)
        # moving lamps stand still at the current frame while the shutter is open, exactly as in Cycles
        self.light_list = out; self.light_count = len(out); self._send('lights', b''.join(map(bytes, out)), lambda: self.ctx.lights(out))

    def _active_world(self, dg):
        if not get(self, 'view_layer.use_sky', True): return None  # View Layer > Filter > Environment
        return self.view_layer.world_override or dg.scene_eval.world if hasattr(self, 'view_layer') else dg.scene_eval.world

    def _world(self, dg):
        wo = self._active_world(dg); prog = NONE; const = None; self.used_keys = {k for k in self.used_keys if k[0] != 'world'}
        if wo is not None and wo.node_tree and getattr(wo, 'use_nodes', True): 
            e = self.materials.get(wo, 'world'); pc = e.prog.pc; self.used_keys.add(('world', uid(wo))); const = (0., 0., 0.) if pc['pcSurface'] == NONE else e.prog.emission
            prog = e.id if const is None or pc['pcVolume'] != NONE else NONE

        vis = getattr(wo, 'cycles_visibility', None); hidden = 0
        for n, bit in (('camera', CAMERA), ('diffuse', DIFFUSE), ('glossy', GLOSSY), ('transmission', TRANSMIT), ('scatter', VOLUME), ('shadow', SHADOW)): hidden |= bit * (not get(vis, n, True))
        self.world_desc = L.world(wo, prog, hidden, self.warn, const, self._light_group(wo) if wo is not None else NONE); self._send('world', bytes(self.world_desc), lambda: self.ctx.world(self.world_desc))

    def _collect(self, w):
        """Free what the scene no longer uses. Materials have no delete call; their records stay and are reused by id."""
        for k in [k for k in self.meshes if k not in self.seen_geo]:
            c = self.meshes.pop(k)
            if c.id is not None: self.ctx.mesh_remove(c.id)
            for i in c.images: self.ctx.image_remove(i)
        self.images.collect(self.materials.used_images(self.used_keys))


def pointers(l): return [x and x.as_pointer() for x in l]


def ll_used(ob): ll = ob.light_linking; return bool(ll and (ll.receiver_collection or ll.blocker_collection))
