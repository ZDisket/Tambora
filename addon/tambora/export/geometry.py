"""Evaluated Blender geometry -> numpy arrays ready for tbMesh / tbCurves. No per-element Python loops except where bpy offers
nothing else (legacy particle hair)."""
import ctypes as C
import hashlib, os, threading
from collections import OrderedDict
from itertools import chain
import numpy as np
from .. import binding as B
from ..util import checksum, hash_uints
from . import dna, par
from .nodekey import NoKey

F32, U32 = np.float32, np.uint32
_FIELD = {'FLOAT': (1, 'value', F32), 'INT': (1, 'value', np.int32), 'INT8': (1, 'value', np.int32), 'BOOLEAN': (1, 'value', np.bool_), 'FLOAT_VECTOR': (3, 'vector', F32), 'FLOAT2': (2, 'vector', F32),
          'FLOAT_COLOR': (4, 'color', F32), 'BYTE_COLOR': (4, 'color', F32), 'QUATERNION': (4, 'value', F32), 'INT32_2D': (2, 'value', np.int32), 'INT16_2D': (2, 'value', np.int32)}


class View:
    """Lets numpy look at an array of the library and keeps its owner alive."""
    def __init__(self, owner, at, shape, kind): self.owner = owner; self.__array_interface__ = {'version': 3, 'data': (at, False), 'shape': shape, 'typestr': kind}


class MeshData:
    """Arrays of one tbMesh / tbCurves call. `attrs`: [(name, domain, float32 array n x components)]."""
    kind = 'mesh'; src = None; bounds = finite = None  # these two: known already for meshes that the library has read
    def __init__(self, pos, idx):
        self.pos, self.idx = pos, idx; self.pos_next = self.normals = self.tri_mat = self.active_uv = self.dicing = None
        self.attrs, self.grids, self.flags = [], [], 0; self.tex_loc, self.tex_size = (0, 0, 0), (1, 1, 1)
        self.offsets = self.radii = None; self.shape = 0
    def fingerprint(self):
        if self.bounds is not None: keys = Keys(); keys.add(0, b'', [a for a in (self.pos, self.pos_next, self.idx, self.normals, self.tri_mat, *(a[2] for a in self.attrs)) if a is not None]); c = keys.get()[0], self.pos_next is None, self.normals is None, self.tri_mat is None
        else: c = None
        return c or checksum(self.pos, self.pos_next, self.idx, self.normals, self.tri_mat, self.offsets, self.radii, *(a[2] for a in self.attrs)), tuple((a[0], a[1]) for a in self.attrs), self.active_uv, tuple(self.tex_loc), tuple(self.tex_size), self.flags, self.shape, repr(self.grids), self.dicing and self.dicing['key']


    def own(self):
        """Copies what still lies in Blender's own memory: another thread goes on with these arrays, and Blender may change the scene meanwhile."""
        def mine(a):
            b = a
            while isinstance(b, np.ndarray) and b.base is not None: b = b.base
            return a if b is None or isinstance(b, (np.ndarray, View)) else a.copy()
        for k in ('pos', 'idx', 'pos_next', 'normals', 'tri_mat', 'offsets', 'radii'): setattr(self, k, mine(getattr(self, k)))
        self.attrs = [(n, d, mine(a)) for n, d, a in self.attrs]

    def digest(self):
        """Key of exactly these arrays: what is equal here gives the same object in the library."""
        return _digest(self.pos, self.pos_next, self.idx, self.normals, self.tri_mat, self.offsets, self.radii, *(a[2] for a in self.attrs)) + repr(([(a[0], a[1]) for a in self.attrs], self.active_uv, tuple(self.tex_loc), tuple(self.tex_size), self.flags, self.shape)).encode()


def read(collection, prop, n, dtype): a = np.empty(n, dtype); collection.foreach_get(prop, a); return a


def gather(a, idx):
    """a.take(idx, 0), the same values, on several threads when it is large."""
    n = len(idx)
    if n < 1 << 17 or par.WORKERS < 2 or idx.ndim != 1: return a.take(idx, 0)
    out = np.empty((n,) + a.shape[1:], a.dtype); rows = len(a)
    def part(s, e):
        j = idx[s:e]
        if int(j.min()) < 0 or int(j.max()) >= rows: return False  # numpy's own checks and messages decide
        np.take(a, j, 0, out[s:e], 'clip'); return True  # clip: no temporary copy; the indices were checked above
    return out if all(par.run(part, n, 1 << 16)) else a.take(idx, 0)


def attribute(a, n):
    """bpy Attribute -> float32 n x components, or None when the type has no material meaning (strings, matrices)."""
    f = _FIELD.get(a.data_type)
    if f is None: return None
    comp, prop, dt = f; have = len(a.data)
    if a.data_type == 'BYTE_COLOR' and have == n and (v := dna.byte_colors(a.data, n)) is not None: return v
    if have == n: v = read(a.data, prop, n * comp, dt)
    elif have == 1: v = np.tile(read(a.data, prop, comp, dt), n)
    else: return None
    return v.astype(F32, copy=False).reshape(n, comp)


def tri_loops(me, nt):
    """Corner indices per triangle. Reading them through RNA costs ~0.1 us per triangle, so the contiguous int3 array behind
    MeshLoopTriangle.as_pointer() is copied directly, after checking layout and content against RNA; RNA stays the fallback."""
    lt = me.loop_triangles; first, last = lt[0], lt[nt - 1]; p = first.as_pointer()
    if last.as_pointer() - p == 12 * (nt - 1):
        a = np.ctypeslib.as_array((C.c_int32 * (3 * nt)).from_address(p)).copy()
        if all(tuple(a[3 * k:3 * k + 3]) == tuple(lt[k].loops) for k in {0, nt // 3, nt // 2, nt - 1}): return a
    return read(lt, 'loops', nt * 3, np.int32)


def positions(me):
    nv = len(me.vertices); a = me.attributes.get('position')
    return read(a.data, 'vector', nv * 3, F32).reshape(nv, 3) if a is not None and len(a.data) == nv else read(me.vertices, 'co', nv * 3, F32).reshape(nv, 3)


def viewport_key(me, need, undeformed):
    """Hash evaluated inputs in place before triangulation. Release all RNA
    references before returning to Blender. UV order matters, including
    animated corner data whose sum and sum of squares stay constant."""
    if me is None or not len(me.polygons): return None
    head, arrays, uv = source(me, need, undeformed)
    # Include the evaluated split normals themselves for data transfer,
    # Set Mesh Normal and other custom normals supplied by modifiers.
    if me.has_custom_normals:
        normals = me.corner_normals
        n = len(normals)
        if not n: return None
        raw_normals = raw(normals, n, 12)
        arrays.append(read(normals, 'vector', 3 * n, F32) if raw_normals is None else raw_normals)
    keys = Keys()
    keys.add(0, head, [*arrays, *uv.values()])
    return keys.get()[0], me.normals_domain, tuple(sorted(need.items()))


def signature(me, need, undeformed):
    """Tells an evaluated mesh from the one before: (key of all but the corner values, what these add up to). See source."""
    if not len(me.vertices): return b'', {}
    head, arrays, loose = source(me, need, undeformed); keys = Keys(); keys.add(0, head, arrays); key = keys.get()[0]; flat = {k: np.frombuffer(v, F32).astype(np.float64) for k, v in loose.items()}
    return key, {k: (len(v), float(v.sum()), float(v @ v)) for k, v in flat.items()}


def alike(a, b):
    """Two signatures of the same mesh? The last bits of corner values are never twice the same."""
    return a is not None and a[0] == b[0] and a[1].keys() == b[1].keys() and all(n == m and abs(s - t) <= 1e-6 * n and abs(q - r) <= 1e-6 * max(n, q) for (n, s, q), (m, t, r) in zip(a[1].values(), (b[1][k] for k in a[1])))


# What a mesh is made of, as one key --------------------------------------------------------------------------------------
# Every F12 evaluates the scene into new data-blocks, and Blender keeps no reliable note of what is different from the last time. So the contents
# decide: everything `mesh()` reads is a function of the arrays below, and hashing them where they lie is many times cheaper than deriving it all again.
_BYTES = {'FLOAT': 4, 'INT': 4, 'INT8': 1, 'BOOLEAN': 1, 'FLOAT_VECTOR': 12, 'FLOAT2': 8, 'FLOAT_COLOR': 16, 'BYTE_COLOR': 4, 'QUATERNION': 16, 'INT32_2D': 8, 'INT16_2D': 4}
_COUNTS = {'total_vert_sel', 'total_edge_sel', 'total_face_sel'}
_EDITING = ('.select_', '.uv_select_', '.sculpt_', 'crease_', 'bevel_weight_', 'uv_seam')  # the state of the editor and inputs of modifiers that have already run


_SAFE_READS = bool(os.environ.get('TAMBORA_SAFE_READS'))  # read once, as dna.py does: a lookup per attribute cost ~10 ms per F12 in Barbershop
def raw(collection, n, size):
    """The array behind an RNA collection, in place, or None when its elements do not lie side by side."""
    if not size or _SAFE_READS: return None
    p = collection[0].as_pointer()
    if any(collection[k].as_pointer() - p != size * k for k in (n // 2, n - 1)): return None
    return (C.c_ubyte * (size * n)).from_address(p)


def source(me, need, undeformed):
    """(description, arrays, corner values by name) of everything `mesh()` depends on. The arrays are Blender's own memory where possible: valid until the
    mesh changes or goes. The corner values (UV maps) are apart because Blender's subdivision, which works on several threads, gives them other last bits
    in every evaluation."""
    np_ = len(me.polygons); nv = len(me.vertices); head = [nv, len(me.edges), len(me.loops), np_, undeformed and '.generated' in need]; arrays = []; loose = {}
    for a in me.attributes:
        name, t, d, dom = a.name, a.data_type, a.data, a.domain; n = len(d)
        if name.startswith(_EDITING) and name not in need: continue
        head.append((name, dom, t, n)); f = _FIELD.get(t)
        if not n or f is None: continue  # a type without a meaning for materials: never read
        v = raw(d, n, _BYTES.get(t)); v = read(d, f[1], n * f[0], f[2]) if v is None else v
        if dom == 'CORNER' and t == 'FLOAT2': loose[name] = v
        else: arrays.append(v)
    if np_:
        p = me.polygons; v = raw(p, np_, 4)
        if v is not None and any(C.c_int32.from_buffer(v, 4 * k).value != p[k].loop_start for k in (0, np_ // 2, np_ - 1)): v = None
        arrays.append(read(p, 'loop_start', np_, np.int32) if v is None else v)
    if head[4] and nv: v = dna.rest_positions(me, nv); head.append(isinstance(v, tuple)); arrays += [read(me.vertices, 'undeformed_co', nv * 3, F32)] if v is None else [] if isinstance(v, tuple) else [v]  # (): the positions, which are in the key already
    col = me.color_attributes; ci = col.render_color_index
    head += [next((u.name for u in me.uv_layers if u.active_render), None), col[ci].name if 0 <= ci < len(col) else None, tuple(me.texspace_location), tuple(me.texspace_size)]
    return repr(head).encode(), arrays, loose


def counts(me): return len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)


def inputs(ob, dg, keys):
    """(description, arrays) of everything Blender evaluates a mesh object from, or None. Only for objects whose modifiers are subdivision and mirrors: these are a
    function of the mesh, their own settings, where the objects they name are, and the scene's limit on subdivision. keys: nodekey.NodeKeys."""
    o = ob.original; m = o.data; r = dg.scene.render
    if o.mode != 'OBJECT' or m.is_editmode or m.shape_keys is not None or any(x.show_render and x.type not in ('SUBSURF', 'MIRROR') for x in ob.modifiers): return None
    me = m.evaluated_get(dg); head = [counts(me)]; arrays = []
    for a in me.attributes:  # all of them, with creases and what else only modifiers read
        d, size = a.data, _BYTES.get(a.data_type); n = len(d); head.append((a.name, a.domain, a.data_type, n)); v = raw(d, n, size) if n and size else None
        if v is not None: arrays.append(v)
        elif n: return None
    n = len(me.polygons); v = raw(me.polygons, n, 4) if n else None
    if v is None or C.c_int32.from_buffer(v, 4 * n - 4).value != me.polygons[n - 1].loop_start: return None
    try: head += [keys.struct(me, _COUNTS, deep=False), [keys.struct(x) for x in ob.modifiers if x.show_render], [tuple(x) for x in ob.matrix_world] if any(x.type == 'MIRROR' and x.mirror_object for x in ob.modifiers) else 0]
    except NoKey: return None
    col = me.color_attributes; head += [[(u.name, u.active, u.active_render) for u in me.uv_layers], col.active_color_index, col.render_color_index, r.use_simplify, r.simplify_subdivision_render, dg.mode]
    return repr(head).encode(), [*arrays, v]


def cage(ob, dg, need, undeformed, keys):
    """(description, arrays, what keeps the arrays) of a mesh object before its last subdivision, or None. For any stack of modifiers that ends in one: Blender has run all the others and leaves
    the last to whoever asks for the mesh, one object after the other. Mostly the result is the same as in the frame before, and then nobody has to ask."""
    last = next((x for x in reversed(ob.modifiers) if x.show_render), None); r = dg.scene.render
    if last is None or last.type != 'SUBSURF' or ob.original.mode != 'OBJECT' or not hasattr(ob, 'evaluated_geometry'): return None
    whole = ob.evaluated_geometry(); me = getattr(whole, 'mesh_base', None)
    if me is None or not len(me.polygons): return None
    head = [counts(me)]; arrays = []
    for a in me.attributes:  # all of them, with the creases that only the subdivision reads
        d, size = a.data, _BYTES.get(a.data_type); n = len(d); head.append((a.name, a.domain, a.data_type, n)); v = raw(d, n, size) if n and size else None
        if v is not None: arrays.append(v)
        elif n: return None
    n = len(me.polygons); v = raw(me.polygons, n, 4)
    if v is None or C.c_int32.from_buffer(v, 4 * n - 4).value != me.polygons[n - 1].loop_start: return None
    arrays.append(v)
    if undeformed and '.generated' in need:
        nv = len(me.vertices); v = dna.rest_positions(me, nv); head.append(isinstance(v, tuple))
        if v is None: arrays.append(read(me.vertices, 'undeformed_co', nv * 3, F32))
        elif not isinstance(v, tuple): arrays.append(v)
    try: head += [keys.struct(me, _COUNTS, deep=False), [keys.struct(x) for x in ob.modifiers if x.show_render and x.type == 'SUBSURF']]
    except NoKey: return None
    col = me.color_attributes; head += ['cage', [(u.name, u.active, u.active_render) for u in me.uv_layers], col.active_color_index, col.render_color_index, r.use_simplify, r.simplify_subdivision_render, dg.mode]
    return repr(head).encode(), arrays, (whole, me)


def close(now, then):
    """Corner values equal but for the last bits: a millionth of the picture is far below a texel."""
    for k, v in now.items():
        a, b = np.frombuffer(v, F32), then[k]
        if not (np.abs(a - b) <= 1e-6 * np.maximum(np.abs(b), 1)).all(): return False
    return True


class ShaKeys:
    """SHA-256 keys of many `source` results, worked out on the threads of the pool while the caller goes on collecting. `get` waits.
    For libraries without tbHashBuffers."""
    BATCH = 1 << 20
    def __init__(self): self.jobs, self.batch, self.size = [], [], 0

    @staticmethod
    def _hash(items):
        out = []
        for name, head, arrays in items:
            h = hashlib.sha256(head)
            for a in arrays: h.update(a)
            out.append((name, h.digest()))
        return out

    def _send(self):
        if self.batch: self.jobs.append(par.pool().submit(self._hash, self.batch) if par.WORKERS > 1 else self.batch); self.batch, self.size = [], 0

    def add(self, name, head, arrays):
        size = sum(memoryview(a).nbytes for a in arrays)
        if size > 2 * _PIECE and par.WORKERS > 1:
            parts = [b[i:i + _PIECE] for a in arrays for b in [memoryview(a).cast('B')] for i in range(0, len(b), _PIECE)]
            self.jobs.append((name, head + b'pieces', [par.pool().submit(lambda b=b: hashlib.sha256(b).digest()) for b in parts])); return
        self.batch.append((name, head, arrays)); self.size += size
        if self.size > self.BATCH: self._send()

    def get(self):
        self._send(); jobs, self.jobs = self.jobs, []; out = {}
        for j in jobs:
            if isinstance(j, tuple): out.update(self._hash([(j[0], j[1], [p.result() for p in j[2]])]))
            else: out.update(j.result() if par.WORKERS > 1 else self._hash(j))
        return out


class Keys:
    """Keys of many `source` results: of a description (bytes) and arrays each, which stay where they are until `get`. The library works them
    out (tbHashBuffers: XXH64 in pieces on its own threads, without the interpreter lock, which the pool's SHA-256 of many small arrays kept
    taking from the thread that reads Blender); a library without it gets ShaKeys."""
    def __new__(cls):
        return super().__new__(cls) if native_hash() else ShaKeys()

    def __init__(self): self.items = []

    def add(self, name, head, arrays): self.items.append((name, head, arrays))

    def get(self):
        items, self.items = self.items, []
        if not items: return {}
        ptr, size, first, keep = [], [], [0], []
        for _, head, arrays in items:
            for a in (head, *arrays):
                if isinstance(a, C.Array): ptr.append(C.addressof(a)); size.append(C.sizeof(a))
                elif isinstance(a, np.ndarray) and a.flags.c_contiguous: ptr.append(a.ctypes.data); size.append(a.nbytes)
                else: v = np.frombuffer(a, np.uint8); keep.append(v); ptr.append(v.ctypes.data); size.append(v.nbytes)  # bytes, memoryview: no copy
            first.append(len(ptr))
        P, S, F = np.array(ptr, np.uint64), np.array(size, np.uint64), np.array(first, np.uint32); out = np.empty((len(items), 16), np.uint8)
        B.call('tbHashBuffers', C.c_uint32(len(P)), C.c_void_p(P.ctypes.data), C.c_void_p(S.ctypes.data), C.c_uint32(len(items)), C.c_void_p(F.ctypes.data), C.c_void_p(out.ctypes.data))
        return {name: out[i].tobytes() for i, (name, _, _) in enumerate(items)}


def native_hash():
    try: return hasattr(B.lib(), 'tbHashBuffers') and not os.environ.get('TAMBORA_SHA_KEYS')
    except OSError: return False  # no library: the export runs without one in some tools


def mesh(me, need, warn, who, texspace=None, undeformed=False):
    """need: attribute names used by the materials. Returns None when there is nothing to render (no faces)."""
    nv, nl = len(me.vertices), len(me.loops)
    if not nl: return None
    me.calc_loop_triangles(); nt = len(me.loop_triangles)
    if not nt: return None
    pos = positions(me)
    cva = me.attributes.get('.corner_vert'); cv = read(cva.data, 'value', nl, np.int32) if cva is not None else read(me.loops, 'vertex_index', nl, np.int32)
    tl = tri_loops(me, nt); m = MeshData(pos, gather(cv, tl).astype(U32, copy=False).reshape(nt, 3)); tp = None
    poly = lambda: read(me.loop_triangle_polygons, 'value', nt, np.int32)
    if me.normals_domain != 'FACE': m.normals = gather(read(me.corner_normals, 'vector', nl * 3, F32).reshape(nl, 3), tl)
    mi = me.attributes.get('material_index')
    if mi is not None and mi.domain == 'FACE':
        v = read(mi.data, 'value', len(mi.data), np.int32)
        if len(v) and v.any():
            if len(v) == 1: m.tri_mat = np.full(nt, max(int(v[0]), 0), U32)
            else: tp = poly(); m.tri_mat = np.maximum(v, 0).astype(U32)[tp]
    sf = me.attributes.get('sharp_face') if m.normals is not None else None  # bit 31: flat faces stay flat when the engine recomputes normals (displacement, deformation)
    if sf is not None and sf.domain == 'FACE' and len(sf.data) == len(me.polygons):
        v = read(sf.data, 'value', len(sf.data), np.bool_)
        if v.any() and me.has_custom_normals:  # custom normals win over the flat flag, as in Cycles: only faces whose stored normals are the face's own stay flat
            tp = poly() if tp is None else tp; pn = read(me.polygon_normals, 'vector', len(me.polygons) * 3, F32).reshape(-1, 3)
            bent = (np.abs(m.normals.reshape(nt, 3, 3) - pn[tp][:, None]) > 2e-3).any((1, 2)); v = v & (np.bincount(tp[bent], minlength=len(v)) == 0)
        if v.any(): tp = poly() if tp is None else tp; m.tri_mat = (m.tri_mat if m.tri_mat is not None else np.zeros(nt, U32)) | v[tp].astype(U32) << U32(31)
    # every UV map a material names, plus the map marked for rendering, which nodes without a name use
    uvs = me.uv_layers; active = next((u.name for u in uvs if u.active_render), None) or (uvs[0].name if len(uvs) else None)
    col = me.color_attributes; ci = col.render_color_index; active_col = col[ci].name if 0 <= ci < len(col) else None
    names = dict.fromkeys(need); m.active_uv = active
    if active: names[active] = None
    if active_col and need.get('', False): names[active_col] = None
    for name in names:
        a = me.attributes.get(name)
        if a is None: continue
        dom = a.domain; n = {'POINT': nv, 'CORNER': nl, 'FACE': len(me.polygons)}.get(dom)
        if n is None: warn.add(f'Attribute "{name}" is stored on edges and cannot be used by materials', who); continue
        v = attribute(a, n)
        if v is None: warn.add(f'Attribute "{name}" has the unsupported type {a.data_type}', who); continue
        if dom == 'CORNER': v = gather(v, tl); d = 1
        elif dom == 'FACE':
            if tp is None: tp = poly()
            v = gather(v, tp); d = 2
        else: d = 0
        m.attrs.append((name, d, v))
        if name == active_col and need.get('', False): m.attrs.append(('.active_color', d, v))
    if undeformed and '.generated' in need:  # Generated coordinates stick to the rest pose when modifiers or shape keys deform the mesh
        u = dna.rest_positions(me, nv)  # () : no other shape than the positions
        u = pos if isinstance(u, tuple) else (read(me.vertices, 'undeformed_co', nv * 3, F32) if u is None else u).reshape(nv, 3)
        # Some evaluated meshes have invalid rest coordinates. Fall back to the
        # current position for those vertices so the entire mesh stays visible.
        if not np.isfinite(u).all():
            bad = ~np.isfinite(u).all(axis=1)
            warn.add('Invalid rest coordinates use the current position', who)
            u = u.copy(); u[bad] = np.nan_to_num(pos[bad], nan=0, posinf=0, neginf=0)
        if u is not pos and not np.allclose(u, pos, atol=1e-6): m.attrs.append(('.orco', 0, u))
    derived(m, me, need, tl, nv, nl, warn, who)
    t = texspace or me; m.tex_loc, m.tex_size = tuple(t.texspace_location), tuple(t.texspace_size)
    return m


# Retain only derived CPU arrays across F12 renders, never Blender objects or GPU allocations.
# Content keys are needed because a fresh render depsgraph supplies no reliable change list.
class DerivedCache:
    limit = 384 * 1024 ** 2
    def __init__(self):
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        with self.lock:
            self.items = OrderedDict()
            self.size = 0

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]

    def put(self, key, data):
        if data is None or data.nbytes > self.limit: return
        with self.lock:
            if key in self.items: return
            while self.size + data.nbytes > self.limit or len(self.items) >= 4096:
                self.size -= self.items.popitem(last=False)[1].nbytes
            self.items[key] = data
            self.size += data.nbytes


_cache = DerivedCache()


_PIECE = 4 << 20
def _digest(*arrays):
    """Key of the cache of derived data: SHA-256 over shapes, types and contents. Large arrays are hashed in pieces of 4 MiB on several
    threads and the digests of the pieces are hashed in order, which is as strong as hashing the bytes in one go."""
    h = hashlib.sha256()
    for a in arrays:
        if a is None: h.update(b'-'); continue
        h.update(str((a.shape, a.dtype.str)).encode())
        if not a.size: continue  # nothing to look at, and no view of nothing
        b = memoryview(np.ascontiguousarray(a)).cast('B')
        if len(b) < 2 * _PIECE or par.WORKERS < 2: h.update(b)
        else: h.update(b'pieces'); h.update(b''.join(par.pool().map(lambda i: hashlib.sha256(b[i:i + _PIECE]).digest(), range(0, len(b), _PIECE))))
    return h.digest()


def tangents(m, me, uv, tl, nl):
    coords = next((a for name, domain, a in m.attrs if name == uv and domain == 1), None)
    key = None
    if coords is not None and nl >= 256:
        # Triangle corners alone don't distinguish a quad from two separate triangles.
        faces = read(me.loop_triangle_polygons, 'value', len(m.idx), np.int32)
        key = ('tangent', _digest(m.pos, m.idx, m.normals, coords, tl, faces))
        t = _cache.get(key)
        if t is not None: return t
    try: me.calc_tangents(uvmap=uv)
    except RuntimeError: t = smooth_tangents(m, uv, me)
    else:
        try:
            t = dna.loop_tangents(me, nl)  # Blender's layer as an array; the properties of the loops, one call per corner, remain the fallback
            if t is None: t = np.concatenate([read(me.loops, 'tangent', nl * 3, F32).reshape(nl, 3), read(me.loops, 'bitangent_sign', nl, F32)[:, None]], 1)
            t = gather(t, tl)  # a copy: the layer is freed below
        finally: me.free_tangents()
    if key is not None: _cache.put(key, t)
    return t


def derived(m, me, need, tl, nv, nl, warn, who):
    """Attributes that Blender computes for the material: UV tangents, pointiness and island ids."""
    for name in need:
        if name.endswith('.tangent'):
            uv = name[:-8] or m.active_uv
            if uv is None or uv not in me.uv_layers: continue
            t = tangents(m, me, uv, tl, nl)
            if t is not None: m.attrs.append((name, 1, t))
        elif name == '@pointiness': m.attrs.append((name, 0, pointiness(m, me, nv)))
        elif name == '@island': m.attrs.append((name, 2, hash_uints(islands(me, nv)[m.idx[:, 0]])[:, None]))


def smooth_tangents(m, uv, me):
    """Angle weighted tangents shared by corners with equal vertex, UV, normal and handedness (the MikkTSpace rules without its traversal order)."""
    n, dom, c = next((a for a in m.attrs if a[0] == uv), (None, 0, None))
    if c is None:
        return None
    st = c[:, :2] if dom == 1 else c[m.idx.reshape(-1), :2]; st = st.reshape(-1, 3, 2); p = m.pos[m.idx]; e1, e2, d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], st[:, 1] - st[:, 0], st[:, 2] - st[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; sg = np.where(det < 0, -1, 1).astype(F32); t = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * sg[:, None]
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
    fn = unit(np.cross(e1, e2)); N = m.normals.reshape(-1, 3) if m.normals is not None else np.repeat(fn, 3, 0); T = unit(np.repeat(t, 3, 0)); T = unit(T - N * (T * N).sum(1)[:, None])
    q = np.stack([p[:, (k + 1) % 3] - p[:, k] for k in range(3)], 1); r = np.stack([p[:, (k + 2) % 3] - p[:, k] for k in range(3)], 1); w = np.arccos(np.clip((unit(q) * unit(r)).sum(2), -1, 1)).reshape(-1)
    key = np.concatenate([m.idx.reshape(-1, 1).view(np.int32), st.reshape(-1, 2).astype(F32).view(np.int32), np.round(N * 4096).astype(np.int32), np.repeat(sg, 3)[:, None].astype(np.int32)], 1)
    _, inv = np.unique(np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1] * 4))).reshape(-1), return_inverse=True); acc = np.stack([np.bincount(inv, T[:, k] * w) for k in range(3)], 1)[inv]
    return np.concatenate([unit(acc), np.repeat(sg, 3)[:, None]], 1).astype(F32)


def edges(me):
    """Vertex pairs. The attribute is the array itself; `edges.vertices` costs a call per edge."""
    n = len(me.edges); a = me.attributes.get('.edge_verts')
    if a is not None and a.domain == 'EDGE' and a.data_type == 'INT32_2D' and len(a.data) == n: return read(a.data, 'value', n * 2, np.int32).reshape(n, 2)
    return read(me.edges, 'vertices', n * 2, np.int32).reshape(n, 2)


def islands(me, nv):
    """The vertex that stands for the connected part every vertex belongs to: the one Cycles takes, since Random Per Island is a hash of it."""
    e = np.ascontiguousarray(edges(me), np.int32); root = np.empty(nv, U32)
    B.call('tbMeshIslands', C.c_void_p(e.ctypes.data), C.c_uint64(len(e)), C.c_uint32(nv), C.c_void_p(root.ctypes.data)); return root


def pointiness(m, me, nv):
    e = np.ascontiguousarray(edges(me), np.int32); p, n, out = np.ascontiguousarray(m.pos, F32), read(me.vertex_normals, 'vector', nv * 3, F32), np.empty((nv, 1), F32)
    B.call('tbMeshPointiness', C.c_void_p(p.ctypes.data), C.c_void_p(n.ctypes.data), C.c_uint32(nv), C.c_void_p(e.ctypes.data), C.c_uint64(len(e)), C.c_void_p(out.ctypes.data)); return out


def velocity(me, n):
    a = me.attributes.get('velocity')
    return attribute(a, n) if a is not None and a.domain == 'POINT' and a.data_type == 'FLOAT_VECTOR' else None


def bounds(pos):
    if len(pos) < 512: return pos.min(0), pos.max(0)
    # Reducing three strided columns avoids a separate length-three reduction per vertex.
    return np.array([c.min() for c in pos.T]), np.array([c.max() for c in pos.T])


def bbox_texspace(pos):
    lo, hi = bounds(pos); size = np.maximum((hi - lo) * .5, 0); size[size < 1e-5] = 1
    return tuple(((lo + hi) * .5).tolist()), tuple(size.tolist())


def extra_attributes(m, data, need, domains, warn, who):
    """Generic attributes of curves and point clouds. domains: {bpy domain: (count, tb domain)}."""
    for name in need:
        a = data.attributes.get(name) if name else None
        if a is None: continue
        if a.domain not in domains: warn.add(f'Attribute "{name}" has an unsupported domain', who); continue
        n, d = domains[a.domain]; v = attribute(a, n)
        if v is None: warn.add(f'Attribute "{name}" has the unsupported type {a.data_type}', who)
        else: m.attrs.append((name, d, v))


# Curves ------------------------------------------------------------------------------------------------------------------
def curves(data, need, warn, who, shape=0):
    """Hair curves (bpy Curves). As in Cycles every curve type runs through its control points: handles, weights and the cyclic flag are ignored,
    and the type of the first curve decides between straight segments and Catmull-Rom for the whole data-block."""
    co = data.position_data; n = len(co); nc = len(data.curves)
    if not n or not nc: return None
    pos = read(co, 'vector', n * 3, F32).reshape(n, 3); off = read(data.curve_offset_data, 'value', nc + 1, np.int32)
    ra = data.attributes.get('radius'); rad = attribute(ra, n)[:, 0] if ra is not None and ra.domain == 'POINT' else np.full(n, .005, F32)
    ty = data.attributes.get('curve_type'); poly = ty is not None and ty.domain == 'CURVE' and attribute(ty, nc)[0, 0] == 1
    m = MeshData(pos, None); m.kind = 'curves'; m.offsets = off.astype(U32); m.radii = np.maximum(rad, 0).astype(F32); m.shape = 2 if poly else shape
    extra_attributes(m, data, need, {'POINT': (n, 0), 'CURVE': (nc, 2)}, warn, who)
    uv = data.attributes.get('surface_uv_coordinate')  # UV of the attachment point on the emitter
    if uv is not None and uv.domain == 'CURVE': name = data.surface_uv_map or 'UVMap'; m.attrs.append((name, 2, attribute(uv, nc)[:, :2].copy())); m.active_uv = name
    m.tex_loc, m.tex_size = bbox_texspace(pos); return m


SAME = object()


def strand_roots(ob, mod, ps, need, first, total, n_par):
    """[(attribute name, values per strand, is it the active UV map)]: strands take the UV and colour of their root on the emitter."""
    me = ob.data; pa = ps.particles; ids = range(first, total); ns = total - first; parent = lambda i: pa[i] if i < n_par else pa[n_par - 1]; out = []
    uvs = getattr(me, 'uv_layers', ()); active = next((i for i, u in enumerate(uvs) if u.active_render), 0)
    st = ps.settings; made = dna.root_sources(mod, ps) if ns >= 256 else None  # a call per strand: kept for the next frame while roots and emitter stay the same
    key = None if made is None else (_digest(*made), st.child_type, st.emit_from, st.distribution, first, total, n_par)
    def kept(kind, i, make):
        v = None if key is None else _cache.get(('roots', key, kind, i))
        if v is None:
            v = make()
            if key is not None: _cache.put(('roots', key, kind, i), v)
        return v
    for i, u in enumerate(uvs):
        if i != active and u.name not in need: continue
        out.append((u.name, kept('uv', i, lambda: np.fromiter(chain.from_iterable(ps.uv_on_emitter(mod, parent(k), particle_no=k, uv_no=i) for k in ids), F32, 2 * ns).reshape(ns, 2)), i == active))
    for i, c in enumerate(getattr(me, 'vertex_colors', ())):
        if c.name not in need and not (need.get('') and c.active_render): continue
        v = kept('color', i, lambda: np.fromiter(chain.from_iterable(ps.mcol_on_emitter(mod, parent(k), particle_no=k, vcol_no=i) for k in ids), F32, 3 * ns).reshape(ns, 3))
        v = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4); v = np.concatenate([v, np.ones((ns, 1))], 1).astype(F32)
        out.append((c.name, v, False))
        if need.get('') and c.active_render: out.append(('.active_color', v, False))
    return out


def particle_hair(ob, mod, ps, need, inv_matrix, preview, warn, who, shape=0, known=None):
    """Legacy particle hair, parents and children. `co_hair` is the only API that evaluates children; it costs about 1 us per key, so the path caches
    are read directly where their layout is known (dna.hair_paths) and `co_hair` remains the fallback.
    `.src` of the result is the key of everything it is made from (None when that was not read in place); `known`: key of an earlier result, SAME is
    returned when it would be made again."""
    st = ps.settings; n_par, n_child = len(ps.particles), len(ps.child_particles)
    if preview: n_child = int(n_child * st.display_percentage / 100)
    first = n_par if n_child and not st.use_parent_particles else 0; total = n_par + n_child
    step = st.display_step if preview else st.render_step; keys = (1 << step) + 1 + (st.kink_extra_steps if st.kink == 'SPIRAL' else 0)
    ns = total - first
    if ns <= 0: return None
    sh = st.shape; scale = st.radius_scale * .5; root, tip, close_tip = st.root_radius, st.tip_radius, st.use_close_tip  # read here: the pieces below must not touch Blender's data
    roots = strand_roots(ob, mod, ps, need, first, total, n_par)
    found = dna.hair_raw(ps, ob, first, total, keys); src = None  # the path caches as arrays; None when their layout is not the expected one
    if found is not None:
        raw, seg, have, imat, world = found; k = Keys(); k.add(0, repr((ns, keys, have, sh, scale, root, tip, close_tip, shape, [(n, v.shape, a) for n, v, a in roots])).encode(), [np.ascontiguousarray(x) for x in (raw, seg, imat, world, inv_matrix, *(v for _, v, _ in roots))]); src = k.get()[0]
        if src == known: return SAME
    p = found and dna.hair_paths(ps, ob, first, found)
    if p is None: co = ps.co_hair; p = np.fromiter(chain.from_iterable(co(ob, particle_no=i, step=k) for i in range(first, total) for k in range(keys)), F32, 3 * ns * keys).reshape(ns, keys, 3)
    world = p; p = np.empty((ns, keys, 3), F32); r = np.empty((ns, keys), F32); ok = np.empty(ns, np.bool_)
    def part(a, b):  # every strand on its own: pieces of strands on several threads give the same numbers
        q = world[a:b]; gone = ~q.any(2)  # keys past the end of a shorter strand (children cut by length) read as zero: they stay at its last key
        if gone.any(): q = np.take_along_axis(q, np.maximum.accumulate(np.where(gone, 0, np.arange(keys)), 1)[:, :, None], 1)
        q = (q @ inv_matrix[:, :3].T + inv_matrix[:, 3]).astype(F32); p[a:b] = q  # co_hair returns world space
        seg = np.linalg.norm(np.diff(q, axis=1), axis=2); length = seg.sum(1); ok[a:b] = length > 0  # unborn or masked strands have no length
        t = np.concatenate([np.zeros((b - a, 1), F32), np.cumsum(seg, 1) / np.maximum(length, 1e-20)[:, None]], 1).clip(0, 1)
        w = 1 - t
        if sh: w = w ** (1 + sh) if sh < 0 else w ** (1 / max(1 - sh, 1e-6))
        r[a:b] = (w * (root - tip) + tip) * scale
    par.run(part, ns, (1 << 15) // keys)
    if not ok.any(): return None
    if close_tip: r[:, -1] = 0
    n = int(ok.sum()); m = MeshData(np.ascontiguousarray(p[ok].reshape(-1, 3)), None); m.kind = 'curves'; m.src = src; m.offsets = np.arange(n + 1, dtype=U32) * keys
    m.radii = np.ascontiguousarray(r[ok].reshape(-1), F32); m.shape = shape; m.tex_loc, m.tex_size = bbox_texspace(m.pos)
    for name, v, active in roots:
        m.attrs.append((name, 2, np.ascontiguousarray(v[ok])))
        if active: m.active_uv = name
    return m


# Point clouds ---------------------------------------------------------------------------------------------------------------
def points(data, need, warn, who):
    """Point cloud: centres and radii, the library draws exact spheres."""
    a = data.attributes.get('position'); n = len(a.data) if a is not None else 0
    if not n: return None
    if getattr(data, 'type', 'POINTS') != 'POINTS': warn.add('Gaussian splats are drawn as plain spheres', who)
    ra = data.attributes.get('radius'); r = attribute(ra, n)[:, 0] if ra is not None else np.full(n, .01, F32)
    m = MeshData(attribute(a, n), None); m.kind = 'points'; m.radii = np.maximum(r, 0).astype(F32); m.shape = 3
    extra_attributes(m, data, need, {'POINT': (n, 0)}, warn, who); m.tex_loc, m.tex_size = bbox_texspace(m.pos); return m


BOX_V = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], F32)
BOX_I = np.array([(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)], U32)

def box(lo, hi):
    lo, hi = np.asarray(lo, F32), np.asarray(hi, F32); m = MeshData((lo + BOX_V * (hi - lo)).astype(F32), BOX_I.copy()); m.tex_loc, m.tex_size = bbox_texspace(m.pos); return m
