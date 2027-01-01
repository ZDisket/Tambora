"""Material programs: compiles node trees with vm.py, resolves images and object matrices, uploads through tbMaterial.

What is expected from vm.py (`compile_material(material)`, `compile_world(world)`, `compile_light(light)`) is read in one place, `Compiled`."""
import os as _os
import concurrent.futures as cf
_DEBUG_DISPLACE = bool(_os.environ.get("TAMBORA_DEBUG_DISPLACE"))
import numpy as np
import bpy
from ..util import NONE, crypto_id, uid, checksum, affine
from .nodekey import NodeKeys


IMG_SRGB, IMG_PREMUL, IMG_OPAQUE = 1, 2, 4  # vm.py: what the image callback reports. IMG_SRGB (decode in the shader) is for float formats; tbImageDesc.srgb makes the sampler decode 8-bit images


def load_vm():
    from .. import vm
    return vm


class Compiled:
    """Normalised view of a vm.Program.
    code: uint32 words. opcodes: a bit per opcode that the programs hold or could hold with other values. entries: pcSurface, pcAlpha, pcVolume, pcDisplace (missing or None = none). flags, maxLobes, ior.
    Images are resolved during compilation through the image_slot callback.
    attributes: names ('' = active colour attribute) or (name, kind) with kind 0 geometry, 1 object, 2 instancer. Volume grids are looked up by the same names.
    objects: (object, word) - code[word:word+12] receives world-to-object (row-major 3x4). warnings: strings."""
    def __init__(self, p):
        g = lambda *names, default=None: next((v for v in (getattr(p, n, None) for n in names) if v is not None), default)
        self.code = np.array(g('code', 'words', default=[]), np.uint32).reshape(-1); e = g('entries', 'entry', 'entry_points', default={}); pc = {}
        for key, names in (('pcSurface', ('pcSurface', 'surface')), ('pcAlpha', ('pcAlpha', 'alpha')), ('pcVolume', ('pcVolume', 'volume')), ('pcDisplace', ('pcDisplace', 'displacement', 'displace'))):
            v = next((e[n] for n in names if isinstance(e, dict) and e.get(n) is not None), None)
            if v is None: v = g(names[0])
            pc[key] = NONE if v is None else int(v)
        self.pc = pc; self.flags = int(g('flags', default=0)); self.max_lobes = int(g('maxLobes', 'max_lobes', default=1)); self.ior = float(g('ior', default=1.45)); self.registers = int(g('registers', default=0)); self.families = int(g('families', default=0)); self.opcodes = int(g('opcodes', default=0))
        self.npr_key = g('npr_key')
        self.objects = list(g('objects', default=())); self.warnings = list(g('warnings', default=()))
        self.attributes = [(a, 0) if isinstance(a, str) else tuple(a[:2]) for a in g('attributes', default=())] + [(a, 0) for a in g('volume_attributes', default=()) if a]; self.emission = g('emission'); self.animated = bool(g('time_dependent', default=False)); self.particles = bool(g('particles', default=False))


def node_images(tree, seen=None):
    """Every (image, image_user) below a node tree, groups included, so that decoding can run in parallel before compilation."""
    seen = set() if seen is None else seen
    if tree is None or tree.as_pointer() in seen: return
    seen.add(tree.as_pointer())
    for n in tree.nodes:
        if n.mute: continue
        im = getattr(n, 'image', None)
        if im is not None: yield im, getattr(n, 'image_user', None)
        sub = getattr(n, 'node_tree', None)
        if sub is not None: yield from node_images(sub, seen)


class Entry:
    __slots__ = ('id', 'sum', 'prog', 'images', 'attrs', 'name', 'frame', 'transforms', 'key', 'pixels')  # key: of everything the program was compiled from (nodekey.py), or None ; pixels: the textures it was compiled with


class MaterialStore:
    def __init__(self, ctx, images, warn): self.ctx, self.images, self.warn, self.entries, self.dirty, self.frame, self.compiled, self.uploads, self.fresh = ctx, images, warn, {}, set(), 0, 0, 0, set(); self.kept, self.keys = {}, None  # kept: programs of the last still

    npr = None

    def set_npr(self, state):
        if state != self.npr:
            self.npr = state
            self.dirty.update(k for k, e in self.entries.items()
                              if e.prog.npr_key is not None and e.prog.npr_key != state)

    def key(self, block, kind='material'): return kind, uid(block) if block is not None else 0

    def begin(self, frame, scene=None, track=False):
        """track: compare the contents of node trees, because nothing says what changed (final renders)."""
        self.frame = frame; self.scene = scene; self.fresh = set(); self.keys = NodeKeys() if track else None

    def adopt(self, old): self.kept = {k: e for k, e in old.entries.items() if e.key is not None}

    def _pixels(self, used): return [(r.id, r.serial, r.srgb, r.is_float, r.premultiplied, r.has_alpha) if (r := self.images.refs.get(i)) is not None else None for i in used]

    def _known(self, k, e, key):
        """The entry whose program is what compiling would give now, or None."""
        o = e if e is not None else self.kept.get(k)
        if key is None or o is None or o.key != key or o.frame != self.frame and (o.prog.animated or any(i[1] for i in o.images)): return None
        if o.prog.npr_key is not None and o.prog.npr_key != self.npr: return None
        now = self._pixels(o.images); return o if None not in now and now == o.pixels else None

    def invalidate(self, uids=None, scene=False):
        """scene: values of the scene or its view layers are others."""
        if scene: self.dirty.update(k for k, e in self.entries.items() if e.prog.animated)  # they read them: attributes of the view layer, scene time
        if uids is None: self.dirty.update(self.entries)
        elif uids: self.dirty.update(k for k, e in self.entries.items() if k[1] in uids or any(i[0] in uids for i in e.images))

    def check_transforms(self, dg):
        # Object coordinates bake a world-to-object matrix into the bytecode.
        # Touch only those materials whose referenced object actually moved.
        for k, e in self.entries.items():
            if not e.transforms or k in self.dirty: continue
            for name, ident, evaluated, word in e.transforms:
                ob = bpy.data.objects.get(name)
                if ob is None or uid(ob) != ident:
                    self.dirty.add(k); break
                if evaluated: ob = ob.evaluated_get(dg)
                matrix = np.array(affine(ob.matrix_world.inverted_safe()), np.float32).view(np.uint32)
                if not np.array_equal(e.prog.code[word:word + 12], matrix):
                    self.dirty.add(k); break

    def _valid(self, k, e):
        if k in self.fresh: return True
        if k in self.dirty: return False
        return all(i in self.images.refs for i in e.images) and (e.frame == self.frame or not e.prog.animated and not any(i[1] for i in e.images))  # i[1]: sequence or movie frame

    def prefetch(self, blocks, trim=False):
        for job in self.fetch(blocks, trim): cf.wait([job])

    def fetch(self, blocks, trim=False):
        """The images of these, side by side. Yields the job it waits for (Exporter.steps)."""
        seen = set(); requests = [(im, iu, self.frame) for b in blocks if b is not None for im, iu in node_images(getattr(b, 'node_tree', None), seen)]
        if trim: self.images.trim(requests)
        yield from self.images.fetch(requests)

    def get(self, block, kind='material'):
        """Entry of a material, world or light; compiled and uploaded when new or dirty."""
        k = self.key(block, kind); e = self.entries.get(k)
        if e is not None and self._valid(k, e): return e
        name = block.name if block is not None else 'Default'; vm = load_vm(); used = []

        def slot(image, iuser, space, interpolation, extension, projection):
            """-> (texture id, or [(tile, id), ...] for UDIM images ; IMG_* flags of the stored pixels)"""
            tiles = [t.number for t in image.tiles] if image.source == 'TILED' else [0]; refs = [self.images.ref(image, iuser, self.frame, t) for t in tiles]; used.extend(self.images.key(image, iuser, self.frame, t) for t in tiles)
            fl = IMG_SRGB * (refs[0].srgb and refs[0].is_float) | IMG_PREMUL * refs[0].premultiplied | IMG_OPAQUE * all(not r.has_alpha for r in refs); return (refs[0].id if tiles == [0] else [(t, r.id) for t, r in zip(tiles, refs)]), fl

        key = self.keys.get(block) if self.keys is not None and block is not None else None; old = self._known(k, e, key)
        try:
            if old is not None:
                prog = old.prog
            elif kind == 'material':
                prog = Compiled(vm.compile_material(block, image_slot=slot, scene=self.scene, npr=self.npr))
            else:
                fn = {'world': vm.compile_world, 'light': vm.compile_light}[kind]
                prog = Compiled(fn(block, image_slot=slot, scene=self.scene))
        except Exception as ex:
            if block is None: raise
            import traceback; traceback.print_exc()
            self.warn.add(f'Material compiler failed ({type(ex).__name__}: {ex}); the default material is used', name); used.clear(); key = None; prog = Compiled(vm.compile_material(None))
        if old is None: self.compiled += 1
        else: used = old.images
        code = prog.code if len(prog.code) else np.zeros(1, np.uint32)  # no instructions: OP_END
        for ob, word in prog.objects:
            m = ob.matrix_world.inverted_safe() if ob is not None else None
            if m is not None: code[word:word + 12] = np.array(affine(m), np.float32).view(np.uint32)
        for w in prog.warnings: self.warn.add(str(w), name)
        n = Entry(); n.prog, n.images, n.name, n.key = prog, used, name, key; n.pixels = self._pixels(used) if key is not None else None; n.attrs = prog.attributes
        n.transforms = old.transforms if old is not None else [(ob.name, uid(ob), ob.is_evaluated, word) for ob, word in prog.objects if ob is not None]
        prog.objects.clear()  # evaluated RNA references expire after the current sync
        desc = dict(**prog.pc, flags=prog.flags, passIndex=max(getattr(block, 'pass_index', 0), 0) if kind == 'material' else 0, cryptoHash=crypto_id(name) if kind == 'material' else 0, maxLobes=prog.max_lobes, ior=prog.ior, registers=prog.registers, families=prog.families)
        n.sum = checksum(code), tuple(desc.items()), tuple(self.images.refs[i].serial for i in used if i in self.images.refs); n.frame = self.frame  # new pixels under an old id: lights, world and displacement made from them have to follow
        if kind == 'light' and prog.pc['pcSurface'] == NONE:  # the nodes change nothing
            n.id = e.id if e is not None else NONE; n.sum = None; self.entries[k] = n; self.dirty.discard(k); self.fresh.add(k); return n
        if e is None or e.id == NONE or e.sum != n.sum: n.id = self.ctx.material(code, id=e.id if e and e.id != NONE else None, **desc); self.uploads += 1
        else: n.id = e.id
        if _DEBUG_DISPLACE and prog.pc.get('pcDisplace', NONE) != NONE: print(f'[tambora][displace] material {n.id}: {name}', flush=True)
        self.entries[k] = n; self.dirty.discard(k); self.fresh.add(k); return n

    def outdated(self, keys):
        """Marks what another frame changes: animated programs, films and picture sequences."""
        self.dirty.update(k for k in keys if k in self.entries and not self._valid(k, self.entries[k]))

    def particles(self, keys):
        """Does any of these materials read the numbers of a particle?"""
        return any(k in self.entries and self.entries[k].prog.particles for k in keys)

    def used_images(self, keys): return {i for k in keys if k in self.entries for i in self.entries[k].images}
