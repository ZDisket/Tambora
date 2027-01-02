"""Stand-in for the native library (TAMBORA_LIB=fake): validates every descriptor, records the scene, and 'renders' known gradients.
Used by the tests; it also lets the add-on run on machines without a suitable GPU.

Image content: combined = (film x, film y, 0.25, 1) where film coordinates come from the camera frustum, so a border render must equal the
same pixels of the full render. Other passes: pass id + film x + channel / 100."""
import ctypes as C, threading
import numpy as np

NONE = 0xffffffff


class Bad(Exception):
    def __init__(self, msg, code=5): super().__init__(msg); self.code = code


def need(ok, msg):
    if not ok: raise Bad(msg)


def array(p, count, dtype, what):
    """Copy of caller memory; null is allowed only for optional arrays (checked by the callers)."""
    p = getattr(p, 'value', p)
    if not p or not count: return None
    a = np.frombuffer(C.string_at(p, int(count) * np.dtype(dtype).itemsize), dtype).copy()
    if a.dtype.kind == 'f': need(np.isfinite(a).all(), f'{what}: not finite')
    return a


def obj(a): return getattr(a, '_obj', a)
def val(a): return getattr(a, 'value', a)


class Scene:
    def __init__(self):
        self.meshes, self.images, self.materials = {}, {}, {}; self.instances = None; self.table = np.zeros(0, np.uint32); self.lights = None; self.world = self.camera = self.settings = None
        self.next = {'mesh': 0, 'image': 0, 'material': 0}; self.calls = []; self.samples = 0; self.state = 'idle'; self.peak = 0


class FakeLib:
    def __init__(self):
        from . import binding as B
        self.B = B; self.scenes = {}; self.error = b''; self._n = 0; self._local = threading.local(); self.last = None; self.fail = {}; self.delay = 0.; self.startup = 0; self.history = []; self.requested = []; self.shader_plans = []
        for name in B.functions: setattr(self, name, self._wrap(name, getattr(self, '_' + name, None)))

    def _wrap(self, name, impl):
        def f(*args):
            try:
                if name in self.fail: raise self.fail[name]
                if impl is None: raise Bad(f'{name} is not implemented by the recording library')
                if args and name not in ('tbCreate', 'tbCards', 'tbDestroy', 'tbLastError', 'tbShadersFloor', 'tbHashBuffers', 'tbNodeTreeKey', 'tbMeshIslands', 'tbMeshPointiness'):
                    s = self.scenes.get(val(args[0])); need(s is not None, f'{name}: invalid context'); s.calls.append(name); self.last = self.last if name in ('tbGetInfo', 'tbResetScene', 'tbRecycleScene') or name.startswith('tbShaders') else s  # what is done to the empty scene that follows does not end a recording
                    if threading.current_thread() is not s.__dict__.setdefault('busy', threading.current_thread()): raise Bad('context used from two threads at once')
                    try: impl(s, *args[1:])
                    finally: s.__dict__.pop('busy', None)
                    return 0
                return impl(*args) or 0
            except Bad as e: self.error = f'{name}: {e}'.encode(); self.history.append(self.error.decode()); return e.code
        return f

    def _desc(self, a, name):
        d = obj(a); need(type(d).__name__ == name, f'expected {name}, got {type(d).__name__}'); need(d.structSize == C.sizeof(d), f'{name}: structSize'); return d

    def _floats(self, d, *names):
        for n in names: v = getattr(d, n); need(np.isfinite(np.array(v[:] if hasattr(v, '__len__') else [v], np.float64)).all(), f'{n} is not finite')

    # context
    def _tbLastError(self): return self.error
    def _tbCreate(self, ci, out): self._desc(ci, 'tbCreateInfo'); self._n += 1; self.scenes[self._n] = Scene(); obj(out).value = self._n
    def _tbSetPassTiming(self, scene, enabled): pass
    def _tbResetScene(self, scene):
        # Keep the finished recording available as last until the next call.
        key = next(k for k, v in self.scenes.items() if v is scene)
        self.scenes[key] = Scene()
    def _tbRecycleScene(self, scene, meshes, nm, images, ni):
        key = next(k for k, v in self.scenes.items() if v is scene); new = self.scenes[key] = Scene(); new.next = dict(scene.next, material=0)
        for p, n, old, to in ((meshes, val(nm), scene.meshes, new.meshes), (images, val(ni), scene.images, new.images)):
            ids = (C.c_uint32 * n).from_address(val(p)) if n else ()
            for k, i in enumerate(ids):
                m = old.get(i)
                if m is None or old is scene.meshes and (m.get('grids') or m['next'] is not None or m['flags'] & 1) or old is scene.images and m['depth'] > 1: ids[k] = NONE
                else: to[i] = m
    def _tbCards(self, out, count):
        have = getattr(self, 'cards', [('00' * 16, 'Recording device')]); n = obj(count); room, n.value = n.value, len(have)  # a test sets others
        for c, (i, name) in zip(out or (), have[:room]): need(c.structSize == C.sizeof(c), 'tbCard: structSize'); c.id, c.name, c.vram, c.rayQuery = i.encode(), name.encode(), 32 << 30, 1
    def _tbDestroy(self, h): need(self.scenes.pop(val(h), None) is not None, 'double free')
    # startup: tbInfo.starting while the 3D view asks for denoiser 10. A test sets 1 (loading), then 2 (ready); the next render makes it 0
    def _tbGetInfo(self, s, i):
        i = self._desc(i, 'tbInfo'); i.apiVersion = self.B.API_VERSION; i.rayQuery = 1; i.device = b'Recording device'; i.driver = b'fake'; i.oidn3 = getattr(self, 'oidn3', 2); i.vramTotal = 32 << 30; i.vramAllocated = i.vramUsed = self._bytes(s); s.peak = max(s.peak, i.vramAllocated); i.vramPeak = s.peak; i.historyAge = 1; i.starting = self.startup if s.settings and s.settings['denoiser'] in (10, 11) and s.settings['flags'] >> 30 & 1 else 0  # a history that is always there: what the add-on does without one needs the real library
    def _bytes(self, s): return sum(sum(a.nbytes for a in m.values() if isinstance(a, np.ndarray)) for m in s.meshes.values()) + sum(m['bytes'] for m in s.images.values())

    def _id(self, s, kind, out, table):
        out = obj(out); i = out.value
        if i == NONE: i = s.next[kind]; s.next[kind] += 1
        else: need(i in table, f'unknown {kind} id {i}')
        out.value = i; return i

    # geometry
    def _attributes(self, p, n, counts, what):
        arr = (self.B.tbAttribute * n).from_address(val(p)) if n else (); out = {}
        for a in arr:
            need(a.name is not None, f'{what}: attribute without a name'); name = a.name.decode(); need(name not in out, f'{what}: attribute {name} twice'); need(1 <= a.components <= 4, f'{what}/{name}: components {a.components}')
            need(a.domain in counts, f'{what}/{name}: domain {a.domain}'); need(bool(a.data), f'{what}/{name}: no data'); out[name] = (a.domain, array(a.data, counts[a.domain] * a.components, np.float32, f'{what}/{name}').reshape(-1, a.components))
        return out

    def _tbMesh(self, s, d, out):
        d = self._desc(d, 'tbMeshDesc'); v, t = d.vertCount, d.triCount; need(v > 0 and t > 0, 'empty mesh'); need(d.positions and d.indices, 'positions and indices are required')
        m = dict(kind='mesh', pos=array(d.positions, 3 * v, np.float32, 'positions').reshape(-1, 3), next=array(d.positionsNext, 3 * v, np.float32, 'positionsNext'), idx=array(d.indices, 3 * t, np.uint32, 'indices').reshape(-1, 3),
                 normals=array(d.cornerNormals, 9 * t, np.float32, 'cornerNormals'), mat=array(d.triMaterial, t, np.uint32, 'triMaterial'), flags=d.flags, uv=d.activeUV.decode() if d.activeUV else None)
        need(m['idx'].max() < v, 'vertex index out of range'); n = m['normals']
        if n is not None: l = np.linalg.norm(n.reshape(-1, 3), axis=1); need(((l > .98) & (l < 1.02) | (l < 1e-6)).all(), f'corner normals are not unit length ({l.min()}..{l.max()})')
        if m['mat'] is not None: need((m['mat'] & 0x7fffffff).max() < 32768, 'material slot out of range')
        self._floats(d, 'texspaceLoc', 'texspaceSize'); m['texspace'] = d.texspaceLoc[:], d.texspaceSize[:]; need(min(d.texspaceSize) > 0, 'texspace size must be positive')
        m['attrs'] = self._attributes(d.attributes, d.attributeCount, {0: v, 1: 3 * t, 2: t, 3: 1}, 'mesh'); need(m['uv'] is None or m['uv'] in m['attrs'], f'active UV map {m["uv"]} missing')
        m['dicing'] = None
        if d.dicing: q = self._desc(self.B.structs['tbDicing'].from_address(val(d.dicing)), 'tbDicing'); self._floats(q, 'matrix', 'worldToCamera', 'frustum'); need(q.rate > 0 and q.offscreenScale >= 1 and q.width > 0 and q.height > 0 and q.space < 2, 'dicing'); m['dicing'] = q.space, q.rate, q.maxSubdivisions
        m['grids'] = []
        for g in (self.B.tbVolumeGrid * d.gridCount).from_address(d.grids) if d.gridCount else ():
            need(g.texture in s.images and s.images[g.texture]['depth'] >= 1, 'volume grid uses an unknown image'); self._floats(g, 'matrix'); m['grids'].append((g.name.decode(), g.texture, np.array(g.matrix[:]).reshape(3, 4)))
        s.meshes[self._id(s, 'mesh', out, s.meshes)] = m

    def _tbCurves(self, s, d, out):
        d = self._desc(d, 'tbCurvesDesc'); n, p = d.curveCount, d.pointCount; need((n > 0 or d.shape == 3) and p > 0, 'empty curves'); off = array(d.offsets, n + 1, np.uint32, 'offsets') if d.shape != 3 else None; need(d.shape == 3 or off is not None and off[0] == 0 and off[-1] == p and (np.diff(off.astype(np.int64)) >= 0).all(), 'bad curve offsets')
        need(d.points and d.radii, 'points and radii are required'); r = array(d.radii, p, np.float32, 'radii'); need((r >= 0).all(), 'negative radius'); need(d.shape in (0, 1, 2, 3), 'shape')
        m = dict(kind='points' if d.shape == 3 else 'curves', shape=d.shape, pos=array(d.points, 3 * p, np.float32, 'points').reshape(-1, 3), next=array(d.pointsNext, 3 * p, np.float32, 'pointsNext'), offsets=off, radii=r, mat=array(d.curveMaterial, n or p, np.uint32, 'curveMaterial'), uv=d.activeUV.decode() if d.activeUV else None, flags=0)
        self._floats(d, 'texspaceLoc', 'texspaceSize'); m['attrs'] = self._attributes(d.attributes, d.attributeCount, {0: p, 2: n, 3: 1}, 'curves'); s.meshes[self._id(s, 'mesh', out, s.meshes)] = m
    def _tbMeshRemove(self, s, i): need(s.meshes.pop(val(i), None) is not None, f'unknown mesh {val(i)}')

    def _tbImage(self, s, d, out):
        d = self._desc(d, 'tbImageDesc'); need(d.width and d.height and d.data and d.format <= self.B.TB_IMAGE_GRAY8 and not (d.format == self.B.TB_IMAGE_GRAY8 and d.depth > 1), 'bad image'); depth = max(d.depth, 1); size = {0: 4, 1: 8, 2: 16, 3: 4, 4: 1, 5: 1}[d.format]; need(not (d.srgb and d.format != 0), 'srgb needs rgba8')
        n = d.width * d.height * depth; dt = {0: np.uint8, 1: np.float16, 2: np.float32, 3: np.float32, 4: np.uint8, 5: np.uint8}[d.format]; a = array(d.data, n * size // np.dtype(dt).itemsize, dt, 'image')
        s.images[self._id(s, 'image', out, s.images)] = dict(width=d.width, height=d.height, depth=depth, format=d.format, srgb=d.srgb, mips=d.mips, bytes=n * size, data=a.reshape(depth, d.height, d.width, -1))
    def _tbImageRemove(self, s, i): need(s.images.pop(val(i), None) is not None, f'unknown image {val(i)}')

    def _tbMaterial(self, s, d, out):
        d = self._desc(d, 'tbMaterialDesc'); need(d.codeWords and d.code, 'material without code')
        for n in ('pcSurface', 'pcAlpha', 'pcVolume', 'pcDisplace'): need(getattr(d, n) == NONE or getattr(d, n) < d.codeWords, f'{n} outside the program')
        self._floats(d, 'ior'); s.materials[self._id(s, 'material', out, s.materials)] = dict(code=array(d.code, d.codeWords, np.uint32, 'code'), flags=d.flags, passIndex=d.passIndex, crypto=d.cryptoHash, pcSurface=d.pcSurface, maxLobes=d.maxLobes)

    # scene
    def _tbInstancesAt(self, s, rows, p, n, stride):
        T = np.dtype(self.B.tbInstance); n = val(n); need(val(stride) == T.itemsize, 'stride'); need(n > 0, 'no instances'); r = array(rows, n, np.uint32, 'rows').astype(np.int64); need((np.diff(r) > 0).all() and r[-1] < len(s.instances), 'rows of instances')
        a = np.frombuffer(C.string_at(val(p), n * T.itemsize), T); b = s.instances.copy(); need(all(np.array_equal(a[f], b[f][r]) for f in ('mesh', 'materialOffset', 'materialCount')), 'another mesh or other materials'); b[r] = a; s.instances = self._checked(s, b, len(s.table))
    def _tbInstances(self, s, p, n, stride, mats, nm):
        T = np.dtype(self.B.tbInstance); n, nm = val(n), val(nm); need(val(stride) == T.itemsize, 'stride'); t = array(mats, nm, np.uint32, 'materials'); need(all(int(m) in s.materials for m in np.unique(t)) if t is not None else n == 0, 'unknown material in table')
        a = np.frombuffer(C.string_at(val(p), n * T.itemsize), T).copy() if n else np.zeros(0, T)
        s.instances, s.table = self._checked(s, a, nm), t if t is not None else np.zeros(0, np.uint32)
    def _checked(self, s, a, nm):
        T, n = a.dtype, len(a)
        for f in T.names:
            if a[f].dtype.kind == 'f': need(np.isfinite(a[f]).all(), f'instance {f} is not finite')
        if n:
            need(set(np.unique(a['mesh']).tolist()) <= s.meshes.keys(), 'instance uses an unknown mesh'); need((a['materialCount'] > 0).all() and (a['materialOffset'].astype(np.int64) + a['materialCount'] <= nm).all(), 'instance material range')
            need((a['mask'] < 128).all() and (a['mask'] > 0).all(), 'instance mask'); need((a['flags'] < 512).all(), 'instance flags'); need(((a['random'] >= 0) & (a['random'] <= 1)).all(), 'random outside 0..1')
            det = np.linalg.det(a['matrix'].reshape(n, 3, 4)[:, :, :3].astype(np.float64)); need((((a['flags'] & 4) > 0) == (det < 0)).all(), 'negative scale flag does not match the matrix')
        return a

    def _tbInstanceAttributes(self, s, names, nn, v, n):
        nn, n = val(nn), val(n); need(nn <= 64, 'instance attribute count'); need(n == len(s.instances), 'instance attributes for another instance count')
        s.instance_attrs = dict(zip([names[i].decode('utf-8') for i in range(nn)], array(v, n * nn * 4, np.uint32, 'instance attributes').view(np.float32).reshape(n, nn, 4).transpose(1, 0, 2))) if nn and n else {}

    def _tbLights(self, s, p, n, stride):
        n = val(n); need(val(stride) == C.sizeof(self.B.tbLight), 'stride'); arr = obj(p); out = []
        for l in arr[:n]:
            need(l.type <= 4, 'light type'); self._floats(l, 'matrix', 'color', 'power', 'radius', 'sizeX', 'sizeY', 'spread', 'spotSize', 'spotBlend', 'angle', 'factors'); need(l.radius >= 0 and l.sizeX >= 0 and l.sizeY >= 0, 'negative light size')
            need(l.material == NONE or l.material in s.materials, 'unknown light program'); need(0 < l.mask < 128, 'light mask'); need(abs(np.linalg.det(np.array(l.matrix[:]).reshape(3, 4)[:, :3])) > 0, 'singular light matrix')
            out.append({f: (v[:] if hasattr(v := getattr(l, f), '__len__') else v) for f, _ in l._fields_})
        s.lights = out
    def _tbWorld(self, s, d):
        d = self._desc(d, 'tbWorldDesc'); self._floats(d, 'color', 'strength'); need(d.material == NONE or d.material in s.materials, 'unknown world program'); need(d.flags < 128, 'world flags'); s.world = dict(material=d.material, color=d.color[:], strength=d.strength, flags=d.flags, map=d.mapResolution)
    def _tbCamera(self, s, d):
        d = self._desc(d, 'tbCameraDesc'); self._floats(d, 'matrix', 'matrixNext', 'matrixPrev', 'frustum', 'frustumPrev', 'nearClip', 'farClip', 'focusDist', 'lensRadius', 'bladeRotation', 'apertureRatio', 'pano', 'pano2'); need(d.type <= 5, 'camera type')
        f = d.frustum; need(f[0] < f[1] and f[2] < f[3], f'frustum {f[:]}'); need(0 <= d.nearClip < d.farClip, 'clip range'); need(d.focusDist > 0 and d.lensRadius >= 0 and d.apertureRatio > 0, 'depth of field')
        for n in ('matrix', 'matrixNext', 'matrixPrev'): m = np.array(getattr(d, n)[:]).reshape(3, 4)[:, :3]; need(np.allclose(m @ m.T, np.eye(3), atol=1e-3) and np.linalg.det(m) > 0, f'camera {n} is not a rotation')
        s.camera = {f: (v[:] if hasattr(v := getattr(d, f), '__len__') else v) for f, _ in d._fields_}

    # rendering
    def _tbRenderBegin(self, s, d):
        d = self._desc(d, 'tbSettings'); need(0 < d.width <= 65536 and 0 < d.height <= 65536, 'resolution'); need(d.tier < 4, 'tier'); need(s.camera and s.world and s.instances is not None and s.lights is not None, 'scene is incomplete')
        self._floats(d, 'clampDirect', 'clampIndirect', 'filterGlossy', 'textureLodBias', 'filterWidth', 'shutterPosition', 'shutter', 'exposure', 'aoDistance', 'aoFactor', 'noiseThreshold', 'mistStart', 'mistDepth', 'samplesOverMean')
        for n, hi in (('shadows', 2), ('ao', 2), ('reflections', 3), ('indirect', 4), ('direct', 2), ('denoiser', 12), ('antialiasing', 2)): need(getattr(d, n) in (*range(hi + 1), NONE), n)
        if d.antialiasing == 2: need(d.tier in (1, 2) and s.camera['type'] <= 1 and d.width <= d.outputWidth <= 3 * d.width + 3 and d.height <= d.outputHeight <= 3 * d.height + 3 and 0 <= d.upscaleSharpness <= 1, 'upscaling')
        need(0 <= d.upscaleSharpness <= 1 and (d.antialiasing == 2 or d.denoiser == 12 or not d.upscaleSharpness), 'upscaleSharpness')
        hashes = []
        if d.aovCount: need(d.aovHashes, 'aovHashes'); hashes = array(d.aovHashes, d.aovCount, np.uint32, 'aovHashes').tolist()
        need(d.samples > 0, 'samples'); s.aovs = hashes; s.settings = {f: getattr(d, f) for f, _ in d._fields_}; s.samples = 0; s.state = 'rendering'; self.startup %= 2  # like the real library: begin starts a new image
    def _tbRenderSamples(self, s, n, done):
        need(s.state in ('rendering', 'done'), 'tbRenderSamples without begin'); s.state = 'rendering'; s.samples += val(n); self.requested.append(val(n)); k = s.settings; obj(done).value = s.done = min(s.samples, k['minSamples'] if k['denoiser'] == 12 and k['minSamples'] and k['resetHistory'] != 1 and not getattr(self, 'changed', False) else k['samples'])  # Denoise Over Time: nothing changed since the frame before, so no pixel needs more (changed: for tests)
        if self.delay: import time; time.sleep(self.delay * val(n))
    def _tbRenderEnd(self, s): need(s.state == 'rendering', 'tbRenderEnd without begin'); s.state = 'done'
    def _tbReadPass(self, s, p, ch, out):  # passes other than Combined are final with the last sample
        p, ch = val(p), val(ch); need(s.state == 'done' or p != 0 and s.state == 'rendering' and s.samples, 'tbReadPass of Combined before tbRenderEnd' if s.state == 'rendering' else 'tbReadPass before rendering'); w, h = s.settings['width'], s.settings['height']; need(1 <= ch <= 32, 'channels'); need(p == 0 or 40 <= p < 64 and p - 40 < s.settings['aovCount'] or p >= 64 and p - 64 < s.settings['lightGroupCount'] or p < 32 and s.settings['passMask'] >> p & 1, f'pass {p} was not requested')
        a = np.empty((h, w, ch), np.float32); f = s.camera['frustum']; x = f[0] + (f[1] - f[0]) * (np.arange(w) + .5) / w; y = f[2] + (f[3] - f[2]) * (np.arange(h) + .5) / h
        if p == 0: a[..., 0] = x; a[..., 1 % ch] = y[:, None]; a[..., 2:] = .25; a[..., 3:] = 1
        else: a[:] = p + x[None, :, None] + np.arange(ch) / 100
        C.memmove(val(out), a.ctypes.data, a.nbytes)
    def _tbReadPasses(self, s, n, ids, ch, data, status): # through tbReadPass, so what a test puts in its place counts here as well. The arrays of the call before stay valid, as in the library
        n = val(n); ids, ch = (array(x, n, np.uint32, 'passes').tolist() for x in (ids, ch)); self.before, self.views = getattr(self, 'views', None), []; h = next(k for k, v in self.scenes.items() if v is s)
        for i in range(n):
            a = np.zeros(s.settings['width'] * s.settings['height'] * ch[i], np.float32); self.views.append(a); status[i] = self.tbReadPass(C.c_uint64(h), C.c_uint32(ids[i]), C.c_uint32(ch[i]), C.c_void_p(a.ctypes.data)) or 0; data[i] = None if status[i] or not a.any() else a.ctypes.data
    def _tbGetTimings(self, s, out, n): obj(n).value = 0
    def _tbNodeTreeKey(self, layout, outside, tree, key, special, most, count, types): count._obj.value = 0xffffffff  # not read here: the caller goes through RNA
    def _tbMeshIslands(self, edges, n, nv, root):  # sets joined by rank, as in the library
        E, nv = array(edges, 2 * val(n), np.int32, 'edges'), val(nv); p, rank = list(range(nv)), [0] * nv
        def find(v):
            while p[v] != v: p[v] = p[p[v]]; v = p[v]
            return v
        for a, b in E.reshape(-1, 2).tolist() if E is not None else ():
            need(0 <= a < nv and 0 <= b < nv, 'edge outside the mesh'); a, b = find(a), find(b)
            if a != b: a, b = (b, a) if rank[a] < rank[b] else (a, b); p[b] = a; rank[a] += rank[a] == rank[b]
        if nv: C.memmove(val(root), np.array([find(v) for v in range(nv)], np.uint32).tobytes(), 4 * nv)
    def _tbMeshPointiness(self, pos, normals, nv, edges, n, out):  # the same with whole arrays: Cycles' attr_create_pointiness
        nv = val(nv)
        if not nv: return
        pos, normals, edge = array(pos, nv * 3, np.float32, 'positions').reshape(nv, 3), array(normals, nv * 3, np.float32, 'normals').reshape(nv, 3), array(edges, 2 * val(n), np.int32, 'edges'); edge = np.zeros((0, 2), np.int32) if edge is None else edge.reshape(-1, 2)
        need(not len(edge) or 0 <= edge.min() and edge.max() < nv, 'edge outside the mesh')
        _, first, rep = np.unique(np.ascontiguousarray(pos + 0.).view(np.dtype((np.void, 12))).reshape(-1), return_index=True, return_inverse=True); k = len(first)
        e = rep.reshape(-1)[edge]; a, b = e.min(1), e.max(1); e = np.unique((a.astype(np.uint64) * np.uint64(k) + b.astype(np.uint64))[a != b]); a, b = (x.astype(np.int64) for x in np.divmod(e, np.uint64(k))); p = pos[first]
        add = lambda i, v: np.stack([np.bincount(i, v[:, c], k) for c in range(3)], 1); unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
        n = unit(add(rep.reshape(-1), normals)); d = unit(p[b] - p[a]); cnt = np.bincount(a, minlength=k) + np.bincount(b, minlength=k)
        raw = np.where(cnt > 0, np.arccos(np.clip((n * (add(a, d) - add(b, d)) / np.maximum(cnt, 1)[:, None]).sum(1), -1, 1)) / np.pi, 0)
        r = ((raw + np.bincount(a, raw[b], k) + np.bincount(b, raw[a], k)) / (cnt + 1))[rep.reshape(-1)].astype(np.float32); C.memmove(val(out), r.ctypes.data, r.nbytes)
    def _tbHashBuffers(self, count, data, size, groups, first, out):  # any key that changes with the contents will do
        import hashlib; n, g = val(count), val(groups); P, S, F = array(data, n, np.uint64, 'data'), array(size, n, np.uint64, 'bytes'), array(first, g + 1, np.uint32, 'first'); need(F[0] == 0 and F[-1] == n, 'groups do not cover the buffers')
        for i in range(g):
            h = hashlib.sha256()
            for k in range(F[i], F[i + 1]): h.update(int(S[k]).to_bytes(8, 'little')); h.update(C.string_at(int(P[k]), int(S[k])) if S[k] else b'')
            C.memmove(val(out) + 16 * i, h.digest(), 16)
    def _tbPrepare(self, s): pass
    # shader preparation: records what is asked for; nothing compiles, so the queue is empty at once
    def _tbShadersPlan(self, s, plans, n, prio, group):
        n = val(n); need(n == 1 or n == 0, 'one plan per call expected from the add-on'); p = self._desc(plans, 'tbShaderPlan'); need(p.tier <= 3, 'tier'); need(not p.materialCount or p.materials, 'materials')
        ms = [tuple(C.string_at(m.code, 4 * m.codeWords) if f == 'code' else getattr(m, f) for f, _ in m._fields_) for m in (self.B.tbShaderMaterial * p.materialCount).from_address(p.materials)] if p.materialCount else []
        self.shader_plans.append(dict(tier=p.tier, flags=p.flags, materials=ms, priority=val(prio), group=val(group)))
    def _tbShadersFloor(self, ops): self.shader_floor = sum(int(x) << 32 * k for k, x in enumerate(obj(ops)))
    def _tbShadersGeneral(self, s): self.shader_plans.append(dict(general=True)); s.general = True
    def _tbShadersStop(self, s, n): s.stopped = True; obj(n).value = getattr(self, 'compiling', 0)  # a test sets how many the driver still has
    def _tbShadersStatus(self, s, st):
        d = self._desc(st, 'tbShaderStatus'); d.total = d.done = d.queued = d.running = d.failed = d.outside = d.waited = 0; d.generalTotal = 10; d.generalReady = 10 * bool(getattr(s, 'general', False)); d.diskBytes = d.diskFiles = 0

    def _tbPrepareView(self, s, d, pending):
        self._desc(d, 'tbSettings')
        obj(pending).value = 0
    def _tbViewPicture(self, s, out):
        q = s.settings; w, h = (q['outputWidth'], q['outputHeight']) if q['antialiasing'] == 2 else (q['width'], q['height'])
        s.view = np.zeros((w * h * 4 + 7) & ~7, np.float16); self._tbReadView(s, s.view.ctypes.data); obj(out).value = s.view.ctypes.data
    def _tbViewPacked(self, s, out, count, alpha):
        q = s.settings; w, h = (q['outputWidth'], q['outputHeight']) if q['antialiasing'] == 2 else (q['width'], q['height']); f = np.zeros((h * w, 4), np.float16); self._tbReadView(s, f.ctypes.data); c = np.clip(f[:, :3].astype(np.float64), 0, 65408)
        e = np.maximum(np.floor(np.log2(np.maximum(c.max(1), 1e-30))), -16) + 16; m = np.floor(c / 2. ** (e - 24)[:, None] + .5); up = m.max(1) > 511; e[up] += 1; m = np.floor(c / 2. ** (e - 24)[:, None] + .5).astype(np.uint32)
        a = q['flags'] & 1; rgb = m[:, 0] | m[:, 1] << 9 | m[:, 2] << 18 | e.astype(np.uint32) << 27; s.view = np.zeros((w * h + 3 + (w * h + 3) // 4 + 3) // 4 * 4, np.uint32); s.view[:w * h] = rgb; n = w * h
        if a: s.view.view(np.uint8)[4 * n:5 * n] = np.floor(np.clip(f[:, 3].astype(np.float64), 0, 1) * 255 + .5); n += (n + 3) // 4
        obj(out).value = s.view.ctypes.data; obj(count).value = n; obj(alpha).value = a
    def _tbVideoTest(self, s, d): self._desc(d, 'tbVideoDesc'); need(False, 'the recording device does not encode video')
    def _tbReadView(self, s, out):
        need(s.state in ('rendering', 'done') and s.samples, 'tbReadView before the first sample')
        q = s.settings; w, h = (q['outputWidth'], q['outputHeight']) if q['antialiasing'] == 2 else (q['width'], q['height']); pixels = np.empty((h, w, 4), np.float32)
        state, s.state, s.settings = s.state, 'done', dict(q, width=w, height=h)
        try: self._tbReadPass(s, 0, 4, pixels.ctypes.data)
        finally: s.state, s.settings = state, q
        half = pixels.astype(np.float16)
        C.memmove(val(out), half.ctypes.data, half.nbytes)
    def _tbGetNotes(self, s, out, n): obj(n).value = 1


def _install():
    """One shared instance, so tests can reach the recorded scenes."""
    global instance
    instance = FakeLib(); return instance

instance = None
