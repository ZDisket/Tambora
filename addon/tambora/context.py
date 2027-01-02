"""Owner of native contexts. One context per role, because a Vulkan device and its pipelines are too expensive to create per render:
'final' (F12), 'view' (one per 3D viewport engine), 'preview' (material icons)."""
import ctypes as C, os, sys, tempfile, threading
from concurrent.futures import Future
import numpy as np
from . import binding as B
from .util import NONE


def addr(a): return None if a is None else a.ctypes.data


class Context:
    """Thin typed wrapper over tbContext. Arrays are only referenced during the call (the library copies)."""
    job = None  # the device in the making, see `soon`
    def __init__(self, no_rt=False, validation=False, card='', *, cache=None, soon=False):
        """soon: the device (0.7 s) is made on another thread. Whoever needs it before it is there waits, and gets the error if there will be none; `ready` waits politely."""
        self._cache = (cache_dir() if cache is None else cache).encode()
        if not soon: self._make(no_rt, validation, card); return
        self.job = Future(); threading.Thread(target=self._make_soon, args=(self.job, no_rt, validation, card), name='tambora-device').start()
    def _make_soon(self, job, *args):
        try: self._make(*args)
        except BaseException as e: job.set_exception(e)
        else: job.set_result(None)
    def _make(self, no_rt, validation, card):
        h = C.c_void_p(); ci = B.make('tbCreateInfo', validation=int(validation), forceNoRayTracing=int(no_rt), device=-1, cacheDir=self._cache, card=card.encode())
        B.call('tbCreate', C.byref(ci), C.byref(h)); i = B.make('tbInfo'); B.call('tbGetInfo', h, C.byref(i))
        if i.apiVersion != B.API_VERSION: B.lib().tbDestroy(h); raise B.TamboraError(5, f'library API {i.apiVersion}, add-on expects {B.API_VERSION}: reinstall the add-on')
        # Timing each dispatch forces the driver to write and read thousands
        # of timestamps. Only the profiling tools consume those measurements.
        if 'TAMBORA_TIMINGS' not in os.environ and hasattr(B.lib(), 'tbSetPassTiming'):
            B.call('tbSetPassTiming', h, C.c_uint32(0))
        self.device = i.device.decode('utf-8', 'replace'); self.ray_query = bool(i.rayQuery); self.oidn3 = int(i.oidn3); self.h = h
    def __getattr__(self, name):
        """Only asked for what is not there: what the device brings, while it is made."""
        if name not in ('h', 'device', 'ray_query', 'oidn3') or self.job is None: raise AttributeError(name)
        self.job.result(); return self.__dict__[name]
    def ready(self):
        """Yields the job that makes the device until it is done (Exporter.steps)."""
        while self.job is not None and not self.job.done(): yield self.job
    def stop(self):
        """Prepares no more shaders. -> how many the driver still compiles: nothing can interrupt those, and tbDestroy waits for them, up to a minute."""
        if not hasattr(B.lib(), 'tbShadersStop'): return 0  # older libraries
        n = C.c_uint32(); B.call('tbShadersStop', self.h, C.byref(n)); return n.value
    def close(self, leaving=False):
        """Never lets Blender stand still for a compile. leaving: Blender quits or the add-on is switched off, and the context is left behind; else it goes later, without its scene."""
        if self.job is not None and self.job.exception() is not None: return  # waits for it; there never was a device
        h, self.h = self.h, None
        if not h: return
        c = Context.__new__(Context); c.h = h; main = threading.current_thread() is threading.main_thread()
        if (main or leaving) and c.stop():
            if not leaving: c.reset_scene(); _later(c)
            return
        B.lib().tbDestroy(h)
    def info(self):
        i = B.make('tbInfo'); B.call('tbGetInfo', self.h, C.byref(i)); return i

    def _set(self, fn, desc, id): v = C.c_uint32(NONE if id is None else id); B.call(fn, self.h, C.byref(desc), C.byref(v)); return v.value
    def attributes(self, attrs):
        arr = (B.tbAttribute * max(len(attrs), 1))()
        for s, (name, domain, data) in zip(arr, attrs): s.name = name.encode('utf-8'); s.domain = domain; s.components = data.shape[1]; s.data = addr(data)
        return arr
    def mesh(self, m, id=None):
        at = self.attributes(m.attrs); gr = (B.tbVolumeGrid * max(len(m.grids), 1))()
        for s, (name, tex, comp, mat) in zip(gr, m.grids): s.name = name.encode('utf-8'); s.texture = tex; s.components = comp; s.matrix[:] = mat
        d = B.make('tbMeshDesc', vertCount=len(m.pos), triCount=len(m.idx), attributeCount=len(m.attrs), flags=m.flags, positions=addr(m.pos), positionsNext=addr(m.pos_next), indices=addr(m.idx),
                   cornerNormals=addr(m.normals), triMaterial=addr(m.tri_mat), attributes=C.addressof(at), activeUV=m.active_uv.encode('utf-8') if m.active_uv else None, grids=C.addressof(gr) if m.grids else None, gridCount=len(m.grids))
        d.texspaceLoc[:] = m.tex_loc; d.texspaceSize[:] = m.tex_size
        if m.dicing: q = B.make('tbDicing', **{k: v for k, v in m.dicing.items() if k not in ('key', 'matrix', 'worldToCamera', 'frustum')}); q.matrix[:], q.worldToCamera[:], q.frustum[:] = (m.dicing[k] for k in ('matrix', 'worldToCamera', 'frustum')); d.dicing = C.addressof(q)
        return self._set('tbMesh', d, id)
    def curves(self, c, id=None):
        at = self.attributes(c.attrs)
        d = B.make('tbCurvesDesc', curveCount=len(c.offsets) - 1 if c.offsets is not None else 0, pointCount=len(c.pos), attributeCount=len(c.attrs), shape=c.shape, offsets=addr(c.offsets), points=addr(c.pos), pointsNext=addr(c.pos_next), radii=addr(c.radii),
                   curveMaterial=addr(c.tri_mat), attributes=C.addressof(at), activeUV=c.active_uv.encode('utf-8') if c.active_uv else None)
        d.texspaceLoc[:] = c.tex_loc; d.texspaceSize[:] = c.tex_size
        return self._set('tbCurves', d, id)
    def mesh_remove(self, id): B.call('tbMeshRemove', self.h, C.c_uint32(id))
    def image(self, data, width, height, fmt, srgb=False, mips=True, depth=1, id=None):
        return self._set('tbImage', B.make('tbImageDesc', width=width, height=height, depth=depth, format=fmt, srgb=int(srgb), mips=int(mips), data=addr(data)), id)
    def image_remove(self, id): B.call('tbImageRemove', self.h, C.c_uint32(id))
    def material(self, code, id=None, **kw): return self._set('tbMaterial', B.make('tbMaterialDesc', code=addr(code), codeWords=len(code), **kw), id)
    def instance_attributes(self, names, values):
        """values: instances x names x 4, in the order of the last `instances` call. NaN: this instance has no such attribute."""
        keep = [n.encode('utf-8') for n in names]; B.call('tbInstanceAttributes', self.h, (C.c_char_p * max(len(keep), 1))(*keep), C.c_uint32(len(keep)), C.c_void_p(addr(values) if values.size else None), C.c_uint32(len(values)))
    def instances(self, inst, materials):
        B.call('tbInstances', self.h, C.c_void_p(addr(inst) if len(inst) else None), C.c_uint32(len(inst)), C.c_uint32(C.sizeof(B.tbInstance)), C.c_void_p(addr(materials)), C.c_uint32(len(materials)))
    def instances_at(self, rows, values):
        """Some instances of the last `instances` call anew, with the same meshes and materials. rows: which ones, in rising order."""
        rows = np.ascontiguousarray(rows, np.uint32); B.call('tbInstancesAt', self.h, C.c_void_p(addr(rows)), C.c_void_p(addr(values)), C.c_uint32(len(rows)), C.c_uint32(C.sizeof(B.tbInstance)))
    def lights(self, lights): B.call('tbLights', self.h, C.byref((B.tbLight * max(len(lights), 1))(*lights)), C.c_uint32(len(lights)), C.c_uint32(C.sizeof(B.tbLight)))
    def world(self, d): B.call('tbWorld', self.h, C.byref(d))
    def camera(self, d): B.call('tbCamera', self.h, C.byref(d))
    def reset_scene(self):
        if not hasattr(B.lib(), 'tbResetScene'): return False  # older libraries
        try: B.call('tbResetScene', self.h)
        except B.TamboraError: return False  # the caller will destroy the context
        return True
    def recycle(self, meshes, images):
        """reset_scene, but these meshes and images stay under their ids. -> the ids that did (two sets), or None when the context cannot go on."""
        if not (meshes or images) or not hasattr(B.lib(), 'tbRecycleScene'): return (set(), set()) if self.reset_scene() else None
        a, b = np.array(meshes, np.uint32), np.array(images, np.uint32)
        try: B.call('tbRecycleScene', self.h, C.c_void_p(addr(a)), C.c_uint32(len(a)), C.c_void_p(addr(b)), C.c_uint32(len(b)))
        except B.TamboraError: return None
        return {int(i) for i in a if i != NONE}, {int(i) for i in b if i != NONE}
    def prepare(self): B.call('tbPrepare', self.h)
    def prepare_view(self, settings):
        if not hasattr(B.lib(), 'tbPrepareView'): return 0
        n = C.c_uint32()
        B.call('tbPrepareView', self.h, C.byref(settings), C.byref(n))
        return n.value
    def begin(self, settings):
        B.call('tbRenderBegin', self.h, C.byref(settings))
        self._view_shape = (settings.outputHeight, settings.outputWidth, 4) if settings.antialiasing == 2 else (settings.height, settings.width, 4)
    def view_picture(self):
        """The finished picture where the library keeps it: (words for the graphics card, a multiple of 16 bytes; the same as half floats, rows bottom-up). Gone with the next call."""
        p = C.c_void_p(); B.call('tbViewPicture', self.h, C.byref(p)); h, w, _ = self._view_shape
        words = (C.c_uint32 * ((w * h * 2 + 3) & ~3)).from_address(p.value); return words, np.frombuffer(words, np.float16, count=w * h * 4).reshape(h, w, 4)
    def view_packed(self):
        """The finished picture in half the bytes, where the library keeps it: (words, has it alpha?), see tbViewPacked. Gone with the next call."""
        p, n, a = C.c_void_p(), C.c_uint32(), C.c_uint32(); B.call('tbViewPacked', self.h, C.byref(p), C.byref(n), C.byref(a)); return (C.c_uint32 * ((n.value + 3) & ~3)).from_address(p.value), bool(a.value)
    def read_view(self, pixels):
        if pixels.shape != self._view_shape or pixels.dtype != np.float16 or not pixels.flags.c_contiguous or not pixels.flags.writeable:
            raise ValueError('Expected a writable contiguous float16 RGBA array matching the current view')
        if hasattr(B.lib(), 'tbReadView'):
            B.call('tbReadView', self.h, C.c_void_p(pixels.ctypes.data))
        else:
            h, w, _ = self._view_shape
            pixels[:] = self.read(B.TB_PASS_COMBINED, w, h, 4).reshape(self._view_shape)
    def video_test(self, **d):
        """Raises TamboraError with the reason where the graphics card cannot encode such a video."""
        B.call('tbVideoTest', self.h, C.byref(B.make('tbVideoDesc', **d)))
    def video_open(self, path, table, sound=None, **d):
        """table: n x n x n x 3 float32, blue slowest (see tbVideoOpen)."""
        B.call('tbVideoOpen', self.h, C.byref(B.make('tbVideoDesc', path=os.fsencode(path) if sys.platform != 'win32' else path.encode(), sound=sound and (os.fsencode(sound) if sys.platform != 'win32' else sound.encode()), table=addr(table), tableSize=len(table), **d))); self._video_small = d['smallHeight'], d['smallWidth'], 4
    def video_frame(self):
        """Adds the finished picture to the video. -> a small one for the screen, where the library keeps it: gone with the next call."""
        p = C.c_void_p(); B.call('tbVideoFrame', self.h, C.byref(p)); n = int(np.prod(self._video_small)); return np.frombuffer((C.c_uint16 * n).from_address(p.value), np.float16)
    def video_close(self):
        n = C.c_uint32()
        if self.h: B.call('tbVideoClose', self.h, C.byref(n))
        return n.value
    def samples(self, count): v = C.c_uint32(0); B.call('tbRenderSamples', self.h, C.c_uint32(count), C.byref(v)); return v.value
    def end(self): B.call('tbRenderEnd', self.h)
    def notes(self):
        """What the library had to do differently (textures reduced, no denoiser), once each."""
        n = C.c_uint32(0); B.call('tbGetNotes', self.h, None, C.byref(n)); b = C.create_string_buffer(max(n.value, 1)); n = C.c_uint32(len(b)); B.call('tbGetNotes', self.h, b, C.byref(n)); return [l for l in b.value.decode('utf-8', 'replace').split('\n') if l]
    def read(self, pass_id, width, height, channels, out=None):
        """out: array of an earlier call, used again when it has the right size."""
        n = width * height * channels; a = out if out is not None and out.size == n else np.empty(n, np.float32); B.call('tbReadPass', self.h, C.c_uint32(pass_id), C.c_uint32(channels), C.c_void_p(a.ctypes.data)); return a
    def read_many(self, wanted, width, height):
        """wanted: (pass, channels) pairs. Per pair an array in the library's memory (valid until the next read or render), 0 for a pass that is zero everywhere, or the error code as TamboraError."""
        n = len(wanted); ids, ch = (np.array(x, np.uint32) for x in zip(*wanted)); data, st = (C.c_void_p * n)(), (C.c_int32 * n)()
        B.call('tbReadPasses', self.h, C.c_uint32(n), C.c_void_p(ids.ctypes.data), C.c_void_p(ch.ctypes.data), data, st)
        return [B.TamboraError(st[i], '') if st[i] else np.frombuffer((C.c_char * (width * height * wanted[i][1] * 4)).from_address(data[i]), np.float32) if data[i] else 0 for i in range(n)]


def chosen_card():
    """The card chosen in the preferences (tbCard.id), empty: Automatic. Not on threads of our own."""
    import bpy; a = bpy.context.preferences.addons.get(__package__); return a.preferences.card if a is not None else ''


_cards = None

def cards():
    """(id, name, bytes of video memory, ray tracing) per graphics card, asked for once; empty when there is none or the library does not load."""
    global _cards
    if _cards is None:
        _cards = []
        try:
            n = C.c_uint32(); B.call('tbCards', None, C.byref(n)); a = (B.tbCard * n.value)()
            for c in a: c.structSize = C.sizeof(c)
            B.call('tbCards', a, C.byref(n)); _cards = [(c.id.decode(), c.name.decode('utf-8', 'replace'), c.vram, bool(c.rayQuery)) for c in a[:n.value]]
        except (B.TamboraError, OSError) as e: print('Tambora: the graphics cards cannot be listed:', e)
    return _cards


def cache_dir():
    """First writable folder for the pipeline cache: next to the preferences, else (program folder write-protected, odd user folder) the local application data, else temp."""
    home = os.environ.get('LOCALAPPDATA') if sys.platform == 'win32' else os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
    try: import bpy; first = bpy.utils.user_resource('CONFIG', path='tambora_cache')
    except ImportError: first = os.path.join(os.path.dirname(__file__), '..', '..', '.cache', 'pipelines')
    for d in (os.environ.get('TAMBORA_CACHE'), first, home and os.path.join(home, 'Tambora'), os.path.join(tempfile.gettempdir(), 'tambora_cache')):
        if not d: continue
        try:
            os.makedirs(d, exist_ok=True)
            with tempfile.TemporaryFile(dir=d): return d  # os.access says nothing about Windows permissions
        except OSError: pass
    return ''  # the library then works without a cache file


_late = []  # contexts whose last compile still runs

def _reap():
    for c in [c for c in _late if not c.stop()]: _late.remove(c); B.lib().tbDestroy(c.h)
    return .5 if _late else None

def _later(c):
    import bpy; _late.append(c)
    if not bpy.app.timers.is_registered(_reap): bpy.app.timers.register(_reap, first_interval=.5, persistent=True)


_pool = {}          # role -> session
_lock = threading.RLock()

def acquire(role, make):
    """Take the idle session of a role out of the pool, or make one. The caller owns it until release()."""
    with _lock: s = _pool.pop(role, None)
    return s if s is not None else make()

def release(role, session, keep=True):
    """Return a session. Only one idle session per role is kept; a broken one (device lost, out of memory) is destroyed."""
    with _lock:
        if keep and role not in _pool: _pool[role] = session; return
    session.close()

def drop(role=None, leaving=False):
    """Free idle sessions, and with them their video memory."""
    with _lock: gone = [_pool.pop(r) for r in list(_pool) if role in (None, r)]
    for s in gone: s.close(leaving)
