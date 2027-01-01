"""The RenderEngine: final renders, material previews and the 3D viewport."""
import contextlib, math, os, queue, sys, threading, time, traceback, weakref
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np
import bpy
from . import binding as B, context, hostmem, passes, playback, preview, properties, sequence, viewport
from .export import Exporter, camera, dna, geometry, images
from .util import NONE, Warnings, get

LIVE_FRAMES = 64  # a still picture of the real-time tiers stops changing after about this many frames
HINTS = {2: 'Out of video memory. Lower the texture limit (Simplify), hide objects, or choose a lower quality tier', 3: 'The GPU stopped responding (device lost). Render again; if it repeats, lower the samples or quality tier', 4: 'No usable Vulkan 1.3 device was found. Update the graphics driver'}

KEEP_SHARE, KEEP_SECONDS, READ_LIMIT, OVERLAP_PIXELS = .5, 300, 64 << 20, 1 << 18  # what a still leaves in video memory for the next one: at most this part of it, for so long
VIEW_OFF = 'This view stays off, as every edit could stop the graphics card again. To try again, switch its shading to Solid and back'
BUSY = 'This scene is already being rendered: a second render of it at the same time is not possible'

NO_RT = 'This graphics card or its driver has no Vulkan ray tracing (VK_KHR_ray_query): Tambora renders with the Raster tier'


def message(e):
    if isinstance(e, B.TamboraError): return f'{HINTS[e.code]}. [{e}]' if e.code in HINTS else str(e)
    if isinstance(e, (FileNotFoundError, OSError)): return str(e)
    if isinstance(e, MemoryError): return 'Out of system memory while exporting the scene'
    return f'{type(e).__name__}: {e} (details in the system console)'


class Session:
    """A native context together with the exporter that mirrors a scene into it."""
    losses = 0  # how often this Blender has lost the graphics card: each time every session of the process is over (checkLost in src/core/gpu.h)
    def __init__(self, no_rt, validation):
        self.born = Session.losses; self.options = no_rt, validation; self.exporter = None
        # The device is made beside the reading of the scene, but on Windows not beside Blender's main thread: see MAIN_THREAD_DEVICE in shaders.py
        self.ctx = context.Context(no_rt, validation, soon=sys.platform != 'win32' or threading.current_thread() is not threading.main_thread()); self.exporter = Exporter(self.ctx); self.broken = False; self.frame = None  # frame: last real time picture of an animation, its history goes on
    def close(self, leaving=False): self.ctx.close(leaving)
    @property
    def gone(self): return self.born != Session.losses
    def failed(self, e):
        """after an error of the library: is there no going on with this context?"""
        self.broken = isinstance(e, B.TamboraError) and e.code in (2, 3) or self.ctx.job is not None and self.ctx.job.done() and self.ctx.job.exception() is not None  # the last: no device at all
        if self.broken and e.code == 3 and not self.gone: Session.losses += 1
    def clear(self): self.exporter = Exporter(self.ctx); self.frame = None

    def forget(self):
        """Back to an empty scene. False: the context cannot go on."""
        ok = self.ctx.reset_scene(); self.clear(); return ok

    def recycle(self):
        """An empty scene for the next still, with the meshes and textures of this one still in video memory as long as they take up no more
        than half of it. Everything else is made anew. False: the context cannot go on."""
        old = self.exporter; kept = self.ctx.recycle(*old.assets())
        if kept is None: return False
        self.clear(); i = self.ctx.info()
        if max(i.vramAllocated, i.vramUsed) > i.vramTotal * KEEP_SHARE: return self.forget()  # used: with what viewports of this Blender hold
        self.exporter.adopt(old, *kept); return True


def open_session(role, scene):
    t = scene.tambora; opt = t.force_no_rt, t.validation
    def make():
        if role == 'final': return context.acquire('idle', lambda: Session(*opt))
        if role == 'view':
            # A second viewport can open before Blender releases the first.
            # Reuse a parked still-render device, clearing its scene and history.
            idle = context.acquire('idle', lambda: None)
            if idle is not None:
                if not idle.gone and idle.forget(): return idle
                idle.close()
        return Session(*opt)
    s = context.acquire(role, make)
    if role == 'view': _expire()  # free any remaining still-render assets
    if s.options != opt or s.gone: s.close(); s = Session(*opt)
    return s


class TightMemory(Exception):
    """The library had to make textures smaller while meshes and textures of the last render were still there."""


class Stopped(Exception):
    """The user stopped a render before its first sample."""


class Box:
    """Owns the session of an engine. Blender removes the engine while Python may still refer to it (a kept traceback does): its attributes cannot be read any more then, and a __del__ on it would lose the device."""
    session = role = reading = None  # reading: the scene is on its way into the session of a 3D view (Exporter.steps)

    def __init__(self):
        self.busy = threading.Lock()
        self.pump = playback.Pump()

    def stop(self):
        r, self.reading = self.reading, None
        if r is not None: r.close()  # waits for its threads

    def release(self, keep=True):
        failure = self.pump.close()  # Do not recycle a context with a command buffer in flight.
        self.stop(); s, self.session = self.session, None
        if s is None: return
        if failure is not None:
            keep = False
            s.failed(failure)
        keep = keep and not s.broken and not s.gone
        # Park the device and its compiled pipelines, never a closed viewport's
        # full scene, shadow maps, render targets or temporal history.
        if keep and self.role == 'view': keep = s.forget()
        context.release(self.role, s, keep)


def messages(new, notes):
    """What the user interface says about a render: the notes of the library in their own words, what could not be honoured in one line"""
    said, new = [l for l in new if l in notes], [l for l in new if l not in notes]
    return said + ([f'{len(new)} unsupported: ' + '; '.join(new[:4]) + ('; more in the system console' if len(new) > 4 else '')] if new else [])

class TamboraRender(bpy.types.RenderEngine):
    bl_idname = 'TAMBORA'; bl_label = 'Tambora'
    off = False  # a view that lost the graphics card
    bl_use_preview = True; bl_use_eevee_viewport = True; bl_use_postprocess = True; bl_use_shading_nodes_custom = False; bl_use_custom_freestyle = False; bl_use_spherical_stereo = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs); self.box = box = Box(); weakref.finalize(self, box.release).atexit = False; self.layers = set(); self.pending = set(); self.view_state = None; self.error = None; self.reported = set(); self.heard = {}; self.late = False

    @property
    def session(self): return self.box.session

    def _open(self, role, scene):
        if self.session is not None and self.session.gone and role != 'view': self._release(keep=False)  # another one lost the card: this render need not fail for it
        if self.box.session is None: self.box.session = open_session(role, scene); self.box.role = role
        return self.box.session

    def _release(self, keep=True): self.box.release(keep); self.layers.clear(); self.pending.clear()  # the next session starts with an empty scene

    def _fail(self, e):
        traceback.print_exc(); msg = message(e); print('Tambora error:', msg, flush=True); self.report({'ERROR'}, msg)
        if self.session is not None: self.session.failed(e)
        self._release()

    def _warnings(self, warn):
        """Every problem goes to the console once; the user interface gets one summary."""
        new = [l for l in warn.lines() if l not in self.reported]
        if not new: return
        for l in new: print('Tambora warning:', l)
        self.reported.update(new)
        for text in messages(new, warn.notes): self.report({'WARNING'}, text)

    # final render --------------------------------------------------------------------------------------------------------
    def update_render_passes(self, scene, renderlayer):
        for p in passes.wanted(renderlayer, scene): self.register_pass(scene, renderlayer, p.name, len(p.ids), p.ids, p.type)

    def update(self, data, depsgraph):
        if self.layers and depsgraph.scene.render.use_persistent_data: self.pending |= Exporter.changes(depsgraph)  # only a scene that is kept needs to know

    def render(self, depsgraph):
        # Blender gives a second render of the same scene the engine of the running one (a script calling render.render() during a render job):
        # one GPU context from two threads loses the device. Blender itself may still crash afterwards, with Cycles too.
        box = self.box  # Blender may remove this engine while it renders: then only the local name reaches the session
        if not box.busy.acquire(blocking=False): print('Tambora error:', BUSY, flush=True); self.report({'ERROR'}, BUSY); return
        try: self._render(depsgraph)
        except ReferenceError: print('Tambora error: Blender removed the engine during the render', flush=True); box.release(keep=False)
        except Exception as e: self._fail(e)
        finally: box.busy.release()

    def _render(self, dg):
        self._allow_sr=True
        self._sr_active=False
        try:
            return self._try_render(dg)
        except B.TamboraError as e:
            if not self._sr_active or e.code==3 or ('DLSS' not in str(e) and e.code!=2): raise
            self._allow_sr=False
            self._sr_active=False
            self._release(keep=False)
            self.report({'WARNING'},f'DLSS disabled for this render ({e}). Retrying at native resolution.')
            return self._try_render(dg)

    def _try_render(self, dg):
        try: return self._render_layer(dg)
        except Stopped: return self._stopped(dg)
        except (B.TamboraError, TightMemory) as e:
            s = self.session  # what the last render left may be what there is no room for: then once more as after opening the file
            if s is None or not s.exporter.carried or isinstance(e, B.TamboraError) and e.code != 2 or not s.forget(): raise
        try: self._render_layer(dg)
        except Stopped: self._stopped(dg)

    def _stopped(self, dg):
        """Half a scene is in the library: the device may serve the next render, the scene may not."""
        s = self.session; s.frame = None; self.stats = dict(samples=0, cancelled=True)
        if not self.is_preview: last.clear(); last.update(self.stats); print(f'Tambora: {dg.scene.name}/{dg.view_layer_eval.name} frame {dg.scene.frame_current}: stopped before the first sample', flush=True)
        if self.is_preview or not s.forget(): self._release(keep=self.is_preview)
        else: self.box.session = None; self.layers.clear(); self.pending.clear(); context.release('idle', s)

    def _render_layer(self, dg):
        t0 = time.perf_counter(); scene, layer = dg.scene, dg.view_layer_eval; icon = self.is_preview; s = self._open('preview' if icon else 'final', scene); ex = s.exporter; r = scene.render
        fast = self.is_animation and not self.is_preview and preview.running(scene); direct = fast and preview.job.direct  # the Preview Animation button; direct: the library writes the video, Blender gets a small picture
        W, H = preview.job.size if direct else (self.resolution_x, self.resolution_y); border = (0., 1., 0., 1.); w, h = W, H; extra = Warnings()
        # Whether only a region is rendered is seen from the size of the result, which Blender has made by now: the setting may have changed since. In an animation Blender asks the scene about it
        # before every frame, but takes the region as it was at the start. (`self.render` is the function above, therefore path_resolve)
        size = (W, H) if icon or direct else (lambda q: (q.resolution_x, q.resolution_y))(self.get_result())
        if size != (W, H):
            cut = lambda v, n: int(np.float32(v) * np.float32(n))  # same truncation, in single precision, as Blender's own
            boxes = [(cut(q.border_min_x, W), cut(q.border_min_y, H), cut(q.border_max_x, W), cut(q.border_max_y, H)) for q in (self.path_resolve('render'), r) if q]
            x0, y0 = next((b[:2] for b in boxes if (b[2] - b[0], b[3] - b[1]) == size), boxes[0][:2]); w, h = size
            if w <= 0 or h <= 0: return
            border = x0 / W, (x0 + w) / W, y0 / H, (y0 + h) / H
        cam = self.camera_override or scene.camera
        if cam is None: raise RuntimeError('The scene has no camera')
        plan = passes.wanted(layer, scene) if not icon and not fast else passes.wanted(layer)[:1]; motion = None if icon or fast else properties.motion_range(scene, layer)
        if r.use_multiview and r.use_spherical_stereo: extra.add('Spherical stereo is not supported')
        if r.use_multiview: extra.add('Stereo and multi-view rendering is not supported: every view shows the same camera')

        own = cam.original  # one camera for the whole frame: just before a cut between cameras (markers) the scene has another one, and the shutter may open there
        def view():
            c = own.evaluated_get(dg)  # re-read: frame changes re-evaluate objects. (camera_override follows the scene's camera)
            return camera.from_object(c, W, H, (r.pixel_aspect_x, r.pixel_aspect_y), border, warn=extra)
        key = scene.session_uid, layer.name; keep = r.use_persistent_data and key in self.layers and len([v for v in scene.view_layers if v.use]) == 1
        def progress(f, text): self.update_progress(f * .3 if not icon else 0); self.update_stats('', f'Tambora | {text}')
        keep_session = bool(r.use_persistent_data or self.is_animation or scene.tambora.use_persistent_gpu or icon); reuse = scene.tambora.reuse_assets and not icon
        if reuse: hostmem.keep()
        ex.use_lights = ex.use_world = True; ex.hair_shape = hair_shape(scene); ex.use_sums = keep_session; ex.track = reuse; ex.still = not keep_session; ex.fast_meshes = scene.tambora.fast_meshes and not icon
        ex.traced = scene.tambora.tier in ('ACCUMULATE', 'PATH_PREVIEW') and not icon and not fast
        sr='OFF' if (icon or fast or not self._allow_sr) else scene.tambora.dlss
        sr=properties.resolve_dlss(sr,scene.tambora.tier if s.ctx.ray_query else 'RASTER',get(cam.data,'dof.use_dof',False))
        if sr!='OFF':
            why=properties.dlss_problem(scene,s.ctx,w,h,cam.data.type in ('PERSP','ORTHO'))
            if not why and (len(plan)!=1 or scene.tambora.tier not in ('RASTER','HYBRID','FULL','ULTRA') or
                    motion is not None or r.use_multiview or any(o.type in properties.SHOWN and o.is_shadow_catcher for o in dg.objects)):
                why='requires a single Combined pass in Raster, Speed or Quality without motion blur or shadow catchers'
            if why:
                self.report({'WARNING'},'DLSS skipped, using native resolution: '+why)
                sr='OFF'
        self._sr_active=sr!='OFF'
        def quick(dof): return properties.build_preview(scene, layer, w, h, dof=dof, steps=preview.STEPS, oidn3=s.ctx.oidn3, upscaling=s.ctx.ray_query and cam.data.type in ('PERSP', 'ORTHO'))
        def film(**k):
            q = properties.build(scene, layer, w, h, pass_mask=passes.mask(plan), aovs=passes.aovs(layer), light_groups=len(layer.lightgroups), crypto_levels=passes.crypto_levels(layer), motion=motion is not None, **k)
            if sr!='OFF': properties.apply_dlss(q,sr)
            if q.denoiser == 12: properties.film_denoiser(q, scene.tambora, s.ctx.oidn3 and s.ctx.ray_query and cam.data.type in ('PERSP', 'ORTHO') and not any(o.is_shadow_catcher and o.type in properties.SHOWN for o in dg.objects))
            return q
        def early():  # the materials are known, the geometry is still to come: its export hides much of the compile time
            d = dg.scene_eval.camera
            if fast: s.ctx.prepare_view(quick(bool(d and d.type == 'CAMERA' and d.data.dof.use_dof))); return
            s.ctx.prepare_view(film(dof=bool(d and d.type == 'CAMERA' and d.data.dof.use_dof), animation=self.is_animation))
        ex.early = early if (fast or scene.tambora.tier in ('ULTRA', 'HYBRID', 'FULL')) and not icon else None
        seen = ex.prev_view  # the camera of the picture before this one
        def read():
            """ex.sync, except that the user can stop it: Blender's window may stand still until this render ends"""
            with contextlib.closing(ex.steps(dg, view, engine=self, updated=set(self.pending) if keep else None, motion=motion, previous=any(p.id == B.TB_PASS_VECTOR for p in plan) and motion is None, history=motion is not None and self.is_animation and properties.shares_light(scene.tambora), progress=progress)) as steps:
                for job in steps:
                    while not stop_requested(self):
                        if job is None or job in wait([job], .1).done: break
                    else: raise Stopped
            return ex.stats
        def begin():
            """tbRenderBegin, with its shaders at hand. They are waited for here: inside the library nothing could stop the render"""
            while n := s.ctx.prepare_view(st):
                if stop_requested(self): raise Stopped
                self.update_stats('', f'Tambora | Compiling shaders, {n} left'); time.sleep(.01)
            s.ctx.begin(st)
        try: stats = read()
        finally: ex.early = None  # it holds this engine, which holds the session, which holds it: Blender makes an engine per frame of an animation, and the next frame takes over the session of one that is gone
        self.layers.add(key); self.pending = set(); dof = ex.view.radius > 0; t1 = time.perf_counter()
        if not icon:
            if not fast: properties.unsupported(scene, layer, extra)
            if not s.ctx.ray_query and scene.tambora.tier != 'RASTER': extra.add(NO_RT)
            for m, v in extra.items.items(): ex.warn.items[m] = v
            self._warnings(ex.warn)
        st = quick(dof) if fast else film(icon=icon, dof=dof, animation=self.is_animation and not icon); st.resetHistory = 1
        settle = preview.SETTLE if fast else LIVE_FRAMES
        live = st.tier in (1, 2) and (st.denoiser in (1, 4, 5, 6, 10) or st.samples < 8 and st.denoiser in (0, NONE))  # (1, 4, 5, 6: measurements only, properties.REALTIME; 10: Preview Animation)
        reconstruct = st.denoiser == 7; gather = st.denoiser in (8, 9, 12)  # gather: few samples per frame on top of the light of the frames before, then Open Image Denoise
        if (reconstruct or gather) and self.is_animation: st.seed = (st.seed + st.frameIndex * 7919) & 0xffffffff  # other noise in every frame, or there is nothing to gain from the frames before
        if live and st.denoiser == NONE: st.denoiser = 1  # said aloud, or the library takes the longer first frame for accumulation
        if live and motion is not None and self.is_animation: ex.warn.add('Motion blur is not rendered by the real-time denoisers')
        # History goes from frame to frame of one render job, whether or not Blender keeps the engine between them (Persistent Data): the session is the same.
        # It ends with the job, at a cut (another camera, or one that jumps), at a jump in time, and with another size, tier or denoiser.
        now = key, w, h, st.tier, st.denoiser, sr, cam.original.session_uid, job[0], scene.frame_current; old = s.frame; s.frame = now if live or reconstruct or gather else None
        if (live or reconstruct or gather) and self.is_animation and old and old[:-1] == now[:-1] and old[-1] == now[-1] - scene.frame_step and not jumped(seen, ex.view): st.resetHistory = 2 if fast else 0  # every frame builds on the one before
        elif live and st.denoiser: st.samples = max(st.samples, settle)  # no history yet: let it settle first
        elif gather: st.samples = max(st.samples, properties.GAME_SAMPLES)  # nothing to build on: as many samples as a single picture
        begin(); done, batch = 0, 1; cancelled = False; full = None; overlap = w * h >= OVERLAP_PIXELS and not direct
        if (live and st.denoiser or gather) and st.resetHistory != 1 and not s.ctx.info().historyAge:  # the library could not keep it (another material, texture, world or number of objects): a first frame after all
            st.resetHistory = 1; st.samples = max(st.samples, properties.GAME_SAMPLES if gather else settle); begin()
        for l in s.ctx.notes():
            if ex.carried and 'reduced in size' in l: raise TightMemory(l)
            ex.warn.note(l)
        while done < st.samples:
            if stop_requested(self): cancelled = True; break
            t = time.perf_counter(); before = done; n = min(batch, st.samples - done)
            if st.denoiser == 12 and done + n >= (st.minSamples or st.samples): n = st.samples - done  # the library ends where no pixel needs more
            if overlap and full is None and done + n >= st.samples: done, full = beside(lambda: s.ctx.samples(n), lambda: self._result(dg, w))  # the last call: Blender makes its result meanwhile
            else: done = s.ctx.samples(n)
            dt = time.perf_counter() - t
            if done <= before: break  # converged: the library has nothing left to do
            per = dt / max(done - before, 1); batch = max(1, min(int(.2 / max(per, 1e-5)), batch * 2)); el = time.perf_counter() - t1; i = s.ctx.info()
            self.update_progress(.3 + .7 * done / st.samples); self.update_memory_stats(memory_used=i.vramUsed / 2 ** 20, memory_peak=i.vramPeak / 2 ** 20)
            self.update_stats('', f'Tambora | {scene.name}, {layer.name} | Sample {done}/{st.samples} | Remaining {clock(per * (st.samples - done))} | VRAM {i.vramUsed / 2 ** 30:.2f} GB')
        t2 = time.perf_counter()
        if direct and done: ended = 0. if cancelled else self._write_video(s, dg)
        elif sr!="OFF" and done: ended = self._write_view(s, dg, w, h, full)
        elif fast and done: ended = self._write_view(s, dg, w, h, full); preview.job.frames += not cancelled
        elif done or not cancelled: ended = self._write(s, ex, dg, plan, w, h, full, overlap)
        else: s.ctx.end(); ended = time.perf_counter() - t2
        t3 = time.perf_counter(); t2 += ended  # the denoiser counts as rendering, as before
        for l in s.ctx.notes(): ex.warn.note(l)
        if not icon: self._warnings(ex.warn)
        i = s.ctx.info(); spp = getattr(i, 'samplesPerPixel', 0) or done; self.stats = dict(stats, sync_seconds=t1 - t0, render_seconds=t2 - t1, write_seconds=t3 - t2, samples=done, samples_per_pixel=spp, cancelled=cancelled, vram_used=i.vramUsed, vram_peak=i.vramPeak, reset_history=st.resetHistory, denoiser=st.denoiser)
        self.stats.update(dlss=sr,input_size=(st.width,st.height),output_size=(w,h))
        if sr!='OFF' and done: print(f'Tambora: DLSS {sr} evaluated {st.width}x{st.height} -> {w}x{h}',flush=True)
        took = f'{done} samples' if spp > done - .5 else f'{spp:.0f} samples per pixel on average, {done} at most'  # adaptive sampling: pixels stop one by one
        if not icon:
            self.update_stats('', f'Tambora | {took} | Sync {t1 - t0:.2f} s, render {t2 - t1:.2f} s | VRAM {i.vramUsed / 2 ** 30:.2f} GB, peak {i.vramPeak / 2 ** 30:.2f} GB')
            print(f'Tambora: {scene.name}/{layer.name} frame {scene.frame_current}: {stats["instances"]} instances, {stats["triangles"]} triangles in {stats["meshes"]} meshes, {stats["lights"]} lights, {stats["materials"]} materials, {stats["images"]} images; sync {t1 - t0:.2f} s, render {t2 - t1:.2f} s, {done} samples, {spp:.1f} per pixel', flush=True)
            last.clear(); last.update(self.stats)
        if not icon and not cancelled and sequence._capture(scene, s, st):
            self.box.session = None
            self.layers.clear()
            self.pending.clear()
        elif not keep_session:
            # Reuse the device between stills. No scene, exporter or frame history
            # may survive a render with persistent data disabled.
            self.box.session = None
            self.layers.clear()
            self.pending.clear()
            if not cancelled and not s.broken and (s.recycle() if reuse else s.forget()): context.release('idle', s)
            else: s.close()
        else: ex.carried = False

    def _result(self, dg, w):
        # Straight into Blender's full result: a tile would be allocated, filled and then copied there. One row as a tile makes Blender allocate the passes, all zero (depth: far).
        self.end_result(self.begin_result(0, 0, w, 1, layer=dg.view_layer_eval.name)); return self.get_result()

    def _write_view(self, s, dg, w, h, full=None):
        """The finished picture as the viewport gets it (after FSR it is larger than the passes). -> seconds spent in tbRenderEnd"""
        t = time.perf_counter(); s.ctx.end(); t = time.perf_counter() - t; full = full or self._result(dg, w); a = floats(s.ctx.view_picture()[1])
        for p in next(l for l in full.layers if l.name == dg.view_layer_eval.name).passes:
            if p.name == 'Combined': p.rect.foreach_set(a)
        self.update_result(full); return t

    def _write_video(self, s, dg):
        """The finished picture into the video, and a small one into Blender's window. -> seconds spent in tbRenderEnd"""
        t = time.perf_counter(); s.ctx.end(); t = time.perf_counter() - t; a = floats(preview.job.write(s.ctx)); full = self._result(dg, self.resolution_x)
        for p in next(l for l in full.layers if l.name == dg.view_layer_eval.name).passes:
            if p.name == 'Combined': p.rect.foreach_set(a)
        self.update_result(full); return t

    def _write(self, s, ex, dg, plan, w, h, full=None, overlap=False):
        """tbRenderEnd (the denoiser) and every pass into Blender's result (full: made already). -> seconds spent in tbRenderEnd.
        Every pass but Combined (and, with shared light, the noisy picture) is final once the samples are taken. overlap: a thread of its own reads the first of them, waits in tbRenderEnd
        while this one copies them into Blender, then reads the rest while this one copies what came before."""
        full = full or self._result(dg, w); layer = dg.view_layer_eval; by_name = {}
        for p in next(l for l in full.layers if l.name == layer.name).passes: by_name.setdefault(p.name, []).append(p)  # several entries: one per view
        todo = {}
        for p in plan:
            if p.name in by_name: todo.setdefault((p.id, p.read), []).append(p)  # each pass is read once, including all its crypto layers
        def groups(keys):  # groups of at most 64 MB (or one pass) share a transfer
            out = []
            while keys:
                size = k = 0
                while k < len(keys) and (not k or size + keys[k][1] * w * h * 4 <= READ_LIMIT): size += keys[k][1] * w * h * 4; k += 1
                out.append(keys[:k]); keys = keys[k:]
            return out
        last = {B.TB_PASS_COMBINED} | ({B.TB_PASS_NOISY} if self.is_animation and properties.shares_light(dg.scene.tambora) else set())  # tbRenderEnd adds the light of the frames before to the noisy picture
        early, late = groups([k for k in todo if k[0] not in last]), groups([k for k in todo if k[0] in last])
        jobs = early[:2] + [END] + early[2:] + late if overlap else [END] + early + late
        with contextlib.closing(Reads(s.ctx, jobs, w, h, overlap)) as each:  # closing: an error here stops the thread before anything else uses the context
            for group, got in each:
                for key, a in zip(group, got):
                    if isinstance(a, B.TamboraError):  # one missing pass must not cost the picture
                        if key[0] == B.TB_PASS_COMBINED or a.code in HINTS: raise a
                        ex.warn.add('Render passes left empty because the engine library does not deliver them', todo[key][0].name); continue
                    if isinstance(a, int): continue  # zero everywhere: Blender's copy is already
                    for p in todo[key]:
                        n = len(p.ids); v = a if n == p.read else np.ascontiguousarray(a.reshape(-1, p.read)[:, p.offset:p.offset + n]).ravel()
                        for t in by_name[p.name]:
                            if len(t.rect) * t.channels != v.size: raise RuntimeError(f'Pass "{p.name}" has {len(t.rect)}x{t.channels} values in Blender, {v.size} were rendered')
                            t.rect.foreach_set(v)
        self.update_result(full)  # the window may have drawn the result while it was being filled, and Blender does not look again by itself
        if any(p.name.startswith('Crypto') for p in plan):  # header fields belong to the whole result, not to the tile
            f = ex.last_instances.infos
            for k, v in passes.cryptomatte_metadata(layer, [x.name for x in f], [e.name for e in ex.materials.entries.values()], asset_names(f, dg)): full.stamp_data_add_field(k, v)
        return each.ended

    # viewport ---------------------------------------------------------------------------------------------------------------
    def view_update(self, context, depsgraph):
        if self.off: return
        g = depsgraph.as_pointer(); n = evaluated.get(g, 0)
        if self.heard.get(g) == n and dna.pending(depsgraph): self.late = True; return  # another shading, of which Blender tells before it brings its scene up to date (view3d_main_region_listener): what was deleted is still in there. It calls again when that is done
        self.heard[g] = n; self.late = False
        try:
            vs = self.view_state
            if vs and (self.box.pump.future is not None or vs.queued is not None):
                # No scene writes while the worker owns this context, even for a completed
                # job whose host readback is still awaiting presentation. Retain IDs only.
                if vs.queued is None: vs.queued = set()
                if vs.graph != g: vs.options = None
                vs.queued.update(Exporter.changes(depsgraph))
            elif self._sync_view(context, depsgraph) is False:
                return  # resize/redraw only, avoid scheduling another idle redraw
        except Exception as e: self._view_fail(e)
        self.tag_redraw()

    def _sync_view(self, context, depsgraph, queued=None):
        scene = depsgraph.scene
        t = scene.tambora
        if self.session and self.session.options != (t.force_no_rt, t.validation):
            self._release(keep=False)
            self.view_state = None
        s = self._open('view', scene); ex = s.exporter; first = self.view_state is None
        vs = self.view_state = self.view_state or ViewState(); sh = context.space_data.shading
        rendered = sh.type == 'RENDERED'
        ex.use_lights = sh.use_scene_lights_render if rendered else sh.use_scene_lights
        ex.use_sums = False; ex.hair_shape = hair_shape(scene)
        warn = Warnings(); options = (ex.use_lights, ex.hair_shape)
        graph = depsgraph.as_pointer()
        current = (scene.frame_current, scene.frame_subframe)
        if first or graph != vs.graph or options != vs.options:
            updated = None
        elif queued is not None:
            updated = queued
        elif current == vs.synced and not len(depsgraph.updates) and self.error is None:
            return False
        else:
            updated = Exporter.changes(depsgraph)
        vs.options, vs.synced, vs.graph = options, current, graph
        if self.box.reading is not None: self.box.stop(); vs.stopped += 1
        full = updated is None or ex.partial is not None
        vs.note = full, rendered and not sh.use_scene_world_render, t.preview_tier != 'RASTER'
        me = weakref.ref(self)
        # Avoid per-object progress redraws while Blender is advancing the timeline.
        def progress(f, title):
            if full: me().update_stats('Tambora', f'{title} ({f:.0%})')
        self.box.reading = ex.steps(depsgraph, lambda: camera.viewport(vs.context, depsgraph, warn),
                                    updated=updated, v3d=context.space_data, progress=progress)
        self._read(context, SLICE if full and vs.stopped < 8 else None)

    def _read(self, context, seconds=None):
        """Goes on reading the scene for a 3D view, for so long or to the end. -> True when all of it is read"""
        end = time.perf_counter() + (seconds or 0); vs = self.view_state; vs.context = context
        try:
            for job in self.box.reading:
                left = end - time.perf_counter()
                if job is not None: wait([job], None if seconds is None else max(left, 0))
                if seconds is not None and left <= 0: return False
        finally: vs.context = None  # Blender frees it after the call
        self.box.reading = None; s = self.session; ex = s.exporter; full, studio, rays = vs.note
        if studio: ex.warn.add('Studio lights are not supported in the viewport: the scene world is used')
        if rays and not s.ctx.ray_query: ex.warn.add(NO_RT)
        self._warnings(ex.warn); vs.dirty |= ex.touched; vs.stopped = 0; self.error = None
        last_view.clear(); last_view.update(ex.stats, full=full)
        if self.box.pump.pool is not None: self._view_stats(vs)
        return True

    def _view_fail(self, e):
        """Show the problem once, then draw nothing until the next scene change ; after a lost card until Blender makes a new engine for the view, when its shading is switched."""
        self.off = isinstance(e, B.TamboraError) and e.code == 3
        traceback.print_exc(); self.error = f'{message(e)}. {VIEW_OFF}' if self.off else message(e); print('Tambora error:', self.error, flush=True); self.report({'ERROR'}, self.error); self.update_stats('Tambora error', self.error)
        if isinstance(e, B.TamboraError) and e.code == 2: _expire()  # room for the next try
        if self.session is not None: self.session.failed(e)
        self._release(); self.view_state = None

    def view_draw(self, context, depsgraph):
        if self.session is None or self.view_state is None: return
        try: self._view_draw(context, depsgraph)
        except Exception as e: self._view_fail(e)

    def _view_draw(self, context, dg):
        s, ex, vs, scene = self.session, self.session.exporter, self.view_state, dg.scene; region = context.region; px = max(int(self.get_preview_pixel_size(scene)), 1); warn = Warnings(); view = camera.viewport(context, dg, warn)
        from . import interpolate
        playing = bool(context.screen and context.screen.is_animation_playing)
        interpolation = playing and scene.tambora.preview_interpolation
        restored=interpolate.tick(vs, interpolation)
        x0, y0, x1, y1 = self._border(context, scene, view, region.width, region.height)
        if x1 <= x0 or y1 <= y0: return
        pump = self.box.pump
        if pump.future is not None:
            # Show the real frame once before a new midpoint overwrites it.
            if interpolation and restored and pump.future.done():
                self._draw(scene, x0, y0, x1 - x0, y1 - y0)
                self.tag_redraw()
                return
            if not pump.future.done():
                self._draw(scene, x0, y0, x1 - x0, y1 - y0)
                self._poll(vs, .005)
                return
            frame, failure = pump.take()
            try:
                if failure is not None: raise failure
                if vs.graph == dg.as_pointer():
                    picture = interpolate.deliver(self, vs, vs.screen, frame, *frame.shown, frame.number, interpolation)
                    self._present(vs, frame, picture)
                else:
                    vs.options, vs.queued = None, set()
            except B.TamboraError as e:
                self._retry_view(vs, frame, e)
                self._draw(scene, x0, y0, x1 - x0, y1 - y0)
                return
        if not playing: pump.stop()
        if (self.late or self.box.reading is not None or vs.queued is not None) and dna.pending(dg): self._draw(scene, x0, y0, x1 - x0, y1 - y0); self.tag_redraw(); return  # see view_update
        if self.late: self.box.stop(); vs.options = None; return self.view_update(context, dg)  # that call did not come
        if vs.queued is not None:
            queued, vs.queued = vs.queued, None
            self._sync_view(context, dg, queued)
            if vs is not self.view_state:
                self.tag_redraw()
                return
        elif vs.synced != (scene.frame_current, scene.frame_subframe):
            # Some time changes trigger a redraw without a view_update callback.
            self._sync_view(context, dg)
            if vs is not self.view_state:
                self.tag_redraw()
                return
        if self.box.reading is not None and dg.as_pointer() != vs.graph: self.box.stop(); vs.options = None; return self.view_update(context, dg)  # another scene or view layer, and Blender did not say so
        if self.box.reading is not None and not self._read(context, SLICE): self._draw(scene, x0, y0, x1 - x0, y1 - y0); self.tag_redraw(); return
        w, h = max((x1 - x0) // px, 1), max((y1 - y0) // px, 1)
        if (x0, y0, x1, y1) != (0, 0, region.width, region.height):
            b = x0 / region.width, x1 / region.width, y0 / region.height, y1 / region.height; view.frustum = camera.sub_rect(view.frustum, b)
            if view.type == camera.EQUIRECT: view.pano = camera.sub_rect(view.pano, b)
        pose = bytes(view.desc())
        st = properties.build(scene, dg.view_layer_eval, w, h, viewport=True, dof=view.radius > 0); plain = s.ctx.ray_query and view.type in (camera.PERSP, camera.ORTHO); properties.view_denoiser(st, s.ctx.oidn3, plain)
        if not s.ctx.ray_query: st.tier = 0
        live = st.denoiser == 7 or (st.tier in (1, 2) and st.denoiser not in (0, 2, 3))
        moved = pose != vs.pose
        sr=scene.tambora.preview_dlss
        sr=properties.resolve_dlss(sr,scene.tambora.preview_tier if s.ctx.ray_query else 'RASTER',st.hasDof)
        if sr!='OFF' and (st.tier>2 or properties.dlss_problem(scene,s.ctx,w,h,view.type in (camera.PERSP,camera.ORTHO))):
            sr='OFF'
        # Re-creating a DLSS session costs much more than an ordinary frame.
        scale = vs.pace.scale(moved or vs.dirty, st.tier, scene.tambora.use_adaptive_resolution and not live and sr=='OFF')
        budget_key = w, h, st.tier, st.denoiser, view.type, sr
        if vs.budget_key != budget_key:
            vs.budget_key, vs.limit_scale, vs.retries = budget_key, 1., 0
            vs.sr_failed=False
        effective = min(scale, vs.limit_scale)
        w, h = st.width, st.height = max(round(w * effective), 1), max(round(h * effective), 1)
        shown = w, h  # the finished picture; with upscaling w and h become the size that is rendered
        if sr!='OFF' and not vs.sr_failed and min(w,h)>=128:
            properties.apply_dlss(st,sr); w,h=st.width,st.height
            live=st.tier in (1,2)
        elif live and st.tier in (1, 2) and plain and properties.upscale(scene.tambora, st): w, h = st.width, st.height
        setup = bytes(st)
        if vs.starting and s.ctx.info().starting != 1: vs.starting = False; vs.reset = True  # the denoiser is ready: a new picture with it
        vs.reset |= setup != vs.setup or vs.dirty
        if playing and not (moved or vs.reset) and vs.presented_frame == scene.frame_current:
            # A redraw of this same animation frame (overlays, timer, etc.) must not
            # trigger another render, update the history or occupy the next time slot.
            self._draw(scene, x0, y0, x1 - x0, y1 - y0)
            self._poll(vs, .05)
            return
        if moved:
            # The sync already uploaded an animated camera with its previous transform.
            # Re-uploading it against itself here would erase the motion vectors.
            if pose != bytes(ex.view.desc()): ex.move_camera(view)
            else: ex.camera_moved = True
        elif not vs.dirty and 0 < vs.done < vs.samples: ex.settle()
        if moved or vs.reset:
            vs.done = 0
            vs.samples = min(st.samples, LIVE_FRAMES * (2 if st.antialiasing >= 2 else 1)) if live else st.samples  # upscaled edges take longer to settle
            vs.start = time.perf_counter()
        vs.pose, vs.setup, vs.dirty = pose, setup, False
        def wait(left):
            self.update_stats('Tambora', f'Compiling GPU programs ({left} left)')
            self._draw(scene, x0, y0, x1 - x0, y1 - y0)
            # Limit polling while the viewport is idle. A scene edit or
            # camera move can still request a redraw immediately.
            self._poll(vs)
        if not vs.done and (left := s.ctx.prepare_view(st)): return wait(left)
        shape = w, h, shown, st.antialiasing, st.tier, st.denoiser, view.type
        fresh, vs.shape = shape != vs.shape, shape
        try:
            if vs.done < vs.samples:
                t = time.perf_counter()
                before = vs.done
                same = vs.size == (w, h)
                grown = vs.size is not None and vs.size[0] < w
                if vs.size and not same: vs.cost *= w * h / (vs.size[0] * vs.size[1])
                cut = False
                if live or not before:
                    if live:
                        st.samples = 1
                        if st.denoiser == NONE: st.denoiser = 1
                    # The real-time tiers keep history across object moves. Path Preview resets after scene changes.
                    # Keep valid motion across ordinary playback. A loop, camera cut
                    # or large seek must not blend the incoming frame with stale lighting.
                    cut = (vs.presented_frame is not None and
                           (abs(scene.frame_current - vs.presented_frame) > 3 * max(1, scene.frame_step)
                            or (moved and jumped(vs.last_view, view))))
                    st.resetHistory = int(fresh or cut or (vs.reset and (not live or st.denoiser == 7)))
                    st.frameIndex = vs.frame
                    if not live or st.denoiser == 7: st.seed = (st.seed + vs.frame * 7919) & 0xffffffff
                    vs.frame += 1
                    if hasattr(B.lib(), 'tbShadersStop'): st.flags |= properties.RTS_NO_WAIT
                    vs.reset = False
                fill = .03 if vs.pace.resting else .012
                if not before: fill = .06 if grown else 0.
                n = 1 if live or playing else max(1, min(int(fill / max(vs.cost, 1e-4)), vs.samples - before))
                frame = playback.Frame(scene.frame_current, st, sr, shown, live, scale, effective, same, before, n)
                frame.cut = fresh or cut
                vs.last_view = view
                if playing:
                    pump.submit(frame, s.ctx)
                else:
                    if live or not before: s.ctx.begin(st)
                    t1 = time.perf_counter()
                    frame.got = s.ctx.samples(n)
                    s.ctx.end()
                    frame.cost = (time.perf_counter() - t1) / n
                    picture = vs.screen.fetch(s.ctx, *shown, keep=keep_picture)
                    frame.info = s.ctx.info()
                    frame.elapsed = time.perf_counter() - t
                    self._present(vs, frame, picture)
        except B.TamboraError as e:
            self._retry_view(vs, frame, e)
            self._draw(scene, x0, y0, x1 - x0, y1 - y0)
            return
        if pump.future is None: self._view_stats(vs)
        self._draw(scene, x0, y0, x1 - x0, y1 - y0)
        if playing: self._poll(vs, min(.012, max(.004, vs.cost * .9)))
        elif vs.done < vs.samples or scale < vs.limit_scale: self.tag_redraw()
        elif vs.starting: self._poll(vs)

    def _present(self, vs, frame, picture):
        st = frame.settings
        w, h = vs.size = st.width, st.height
        vs.presented_frame = frame.number
        vs.presented_count += 1
        vs.output_size = frame.shown
        vs.dlss = frame.mode if st.antialiasing >= 3 else 'OFF'
        vs.cost = frame.cost
        before, n, got = frame.before, frame.count, frame.got
        vs.done = before + 1 if frame.live else max(got, before + n) if got > before else vs.samples
        if keep_picture: vs.picture = picture
        i = frame.info; vs.starting = i.starting > 0
        self.update_memory_stats(memory_used=i.vramUsed / 2 ** 20, memory_peak=i.vramPeak / 2 ** 20)
        if frame.same and n == 1 and frame.effective == frame.scale: vs.pace.took(frame.elapsed, frame.scale)
        shown = frame.shown
        reduced = f' | VRAM limit: preview {shown[0]} x {shown[1]}' if vs.retries else ''
        if st.antialiasing >= 3: reduced += f' | DLSS {frame.mode} {w}x{h} → {shown[0]}x{shown[1]}'
        elif vs.sr_failed: reduced += ' | DLSS unavailable'
        self.update_stats('', f'Tambora | Sample {min(vs.done, vs.samples)}/{vs.samples} | {vs.cost * 1000:.1f} ms | VRAM {i.vramUsed / 2 ** 30:.2f} GB{reduced}')
        self._view_stats(vs)

    @staticmethod
    def _view_stats(vs):
        last_view.update(image=vs.picture, size=vs.size, done=vs.done, samples=vs.samples,
                         memory_retries=vs.retries, dlss=vs.dlss, output_size=vs.output_size,
                         presented_frame=vs.presented_frame, presented_count=vs.presented_count)

    def _retry_view(self, vs, frame, e):
        st = frame.settings
        if st.antialiasing >= 3 and e.code != 3 and ('DLSS' in str(e) or e.code == 2):
            vs.sr_failed = True
            print(f'Tambora: DLSS disabled for this view ({e})', flush=True)
        elif (e.code == 2 and 'out of gpu memory' in str(e).lower()
                and vs.retries < 4 and max(st.width, st.height) > 192):
            if vs.retries == 0: _drop_idle_views()
            vs.limit_scale = frame.effective * .70
            vs.retries += 1
            print(f'Tambora: retry {vs.retries}/4, preview ceiling {vs.limit_scale:.0%} ({e})', flush=True)
        elif e.code == 7:
            self.update_stats('Tambora', 'Compiling GPU programs')
        else:
            raise e
        vs.reset, vs.starting, vs.done, vs.shape, vs.setup = True, False, 0, None, None
        if e.code == 7: self._poll(vs)
        else: self.tag_redraw()

    def _poll(self, vs, delay=.03):
        """Draws again in a moment, without keeping Blender busy."""
        if vs.polling: return
        owner = weakref.ref(self)
        def poll():
            obj = owner()
            try:
                if obj and obj.view_state is vs:
                    job = obj.box.pump.future
                    if job is not None and not job.done(): return .005
                    obj.tag_redraw()
            except ReferenceError:
                pass  # the view closed meanwhile
            vs.polling = False
        vs.polling = True
        bpy.app.timers.register(poll, first_interval=delay)

    @staticmethod
    def _border(context, scene, view, W, H):
        """Region rectangle to render: the render border of the camera view, or the viewport's own."""
        v3d, r3d, r = context.space_data, context.region_data, scene.render; cl = lambda v, n: min(max(int(round(v)), 0), n)
        if r3d.view_perspective == 'CAMERA':
            if not r.use_border or view.window is None: return 0, 0, W, H
            a, b, c, d = view.window; fx = lambda u: (u - a) / (b - a) * W; fy = lambda v: (v - c) / (d - c) * H; return cl(fx(r.border_min_x), W), cl(fy(r.border_min_y), H), cl(fx(r.border_max_x), W), cl(fy(r.border_max_y), H)
        if v3d.use_render_border: return cl(v3d.render_border_min_x * W, W), cl(v3d.render_border_min_y * H, H), cl(v3d.render_border_max_x * W, W), cl(v3d.render_border_max_y * H, H)
        return 0, 0, W, H

    def _draw(self, scene, x, y, w, h):
        import gpu
        from gpu_extras.presets import draw_texture_2d
        tex = self.view_state.screen.texture
        if tex is None: return
        gpu.state.blend_set('ALPHA_PREMULT'); self.bind_display_space_shader(scene); draw_texture_2d(tex, (x, y), w, h); self.unbind_display_space_shader(); gpu.state.blend_set('NONE')


SLICE = .08  # s that the 3D view reads the scene at a time when it is opened. Blender's window stands still meanwhile


class ViewState:
    def __init__(self):
        self.context = self.note = self.graph = None; self.stopped = 0  # reading the scene: Blender's context of this call ; for the end of it ; the depsgraph it is read from ; how often in a row Blender changed the scene before that
        self.pose = self.setup = self.shape = self.options = None
        self.done = self.samples = self.frame = 0
        self.budget_key, self.limit_scale, self.retries = None, 1., 0
        self.queued = self.synced = self.interpolator = self.last_view = None
        self.presented_frame = self.output_size = None
        self.presented_count = 0
        self.dlss = 'OFF'
        self.cost = .03
        self.polling = False; self.starting = False
        self.dirty = self.reset = True
        self.start = 0.
        self.size = None; self.screen = viewport.Screen(); self.picture = None; self.pace = viewport.Pace()


keep_picture = False  # tests: last_view['image'] holds a copy of the picture
last, last_view = {}, {}  # statistics of the most recent final render and viewport sync, for tests and the console


def stop_requested(engine): return engine.test_break()


def floats(half):
    """Half floats as one row of floats, on several cores: 3 instead of 14 ms for a Full HD picture (NumPy does it on one)."""
    out = np.empty(half.shape, np.float32); n = min(8, os.cpu_count() or 1, len(half)); at = [len(half) * k // n for k in range(n + 1)]
    with ThreadPoolExecutor(n) as pool: list(pool.map(lambda k: np.copyto(out[at[k]:at[k + 1]], half[at[k]:at[k + 1]]), range(n)))
    return out.ravel()


def beside(work, blender):
    """work() on a thread of its own while this thread runs blender(). -> both results. work is a library call (ctypes releases the interpreter lock
    meanwhile) and the only use of the context until it returns; Blender is only ever called from the render thread."""
    out = []
    def run():
        try: out.append(work())
        except BaseException as e: out.append(e)
    t = threading.Thread(target=run, name='tambora-library', daemon=True); t.start()
    try: other = blender()
    finally:
        t.join()
        if isinstance(out[0], BaseException): raise out[0]  # before what Blender raised: it decides whether the device can go on
    return out[0], other


END = None  # in the jobs of Reads: tbRenderEnd

class Reads:
    """Iterates (group, ctx.read_many(group)) over the groups in `jobs`, in order, calling tbRenderEnd where END stands. The arrays are valid until
    the next item is asked for. threaded: the jobs run on a thread of their own, ahead of the caller: the library hands out its two readback buffers
    in turn, so that thread reads a group only once the caller is done with the one two before. ended: seconds spent in tbRenderEnd."""
    def __init__(self, ctx, jobs, w, h, threaded):
        self.ctx, self.jobs, self.w, self.h, self.ended = ctx, jobs, w, h, 0.; self.thread = None
        self.it = self._threaded() if threaded and len(jobs) > 1 else self._here()
    def __iter__(self): return self.it
    def _end(self): t = time.perf_counter(); self.ctx.end(); self.ended = time.perf_counter() - t
    def _here(self):
        for g in self.jobs:
            if g is END: self._end()
            else: yield g, self.ctx.read_many(g, self.w, self.h)
    def _threaded(self):
        got, free, self.stop, self.free = queue.Queue(), threading.Semaphore(2), [], None
        def run():
            try:
                for g in self.jobs:
                    if g is END: self._end(); continue
                    free.acquire()
                    if self.stop: return
                    got.put((g, self.ctx.read_many(g, self.w, self.h)))
            except BaseException as e: got.put((None, e))
            got.put((None, None))
        self.free = free; self.thread = threading.Thread(target=run, name='tambora-read', daemon=True); self.thread.start()
        while True:
            g, a = got.get()
            if g is None:
                if a is not None: raise a
                return
            yield g, a
            free.release()
    def close(self):
        self.it.close()
        if self.thread is not None: self.stop.append(1); self.free.release(); self.thread.join()  # the context is never used from two threads at once


job = [0]  # counts render jobs: the frames of one animation share it

@bpy.app.handlers.persistent
def _job(*_): job[0] += 1


evaluated = {}  # {depsgraph: how often Blender has evaluated it}

@bpy.app.handlers.persistent
def _evaluated(scene, dg):
    if dg is not None: g = dg.as_pointer(); evaluated[g] = evaluated.get(g, 0) + 1


def jumped(a, b):
    """Is the view b a cut away from a, the view of the frame before? Then nothing of that picture can be carried over.
    A turn of more than 20 degrees or a lens a quarter longer or shorter within one frame is no camera move."""
    if a is None or a.type != b.type: return True
    fa, fb = (np.array(v.matrix, np.float64)[:3, 2] for v in (a, b)); wa, wb = (abs(v.frustum[1] - v.frustum[0]) for v in (a, b))
    return float(fa @ fb) < math.cos(math.radians(20)) * np.linalg.norm(fa) * np.linalg.norm(fb) or not .8 < wa / max(wb, 1e-30) < 1.25


def hair_shape(scene):
    t = scene.tambora.hair_shape; return {'TUBE': 0, 'RIBBON': 1}.get(t, {'RIBBONS': 1, 'THICK_LINEAR': 2}.get(get(scene, 'cycles_curves.shape', 'RIBBONS'), 0))


def asset_names(infos, dg):
    """Cryptomatte asset = topmost parent of each object."""
    top = {}
    for o in dg.objects:
        p = o
        while p.parent: p = p.parent
        top[o.name] = p.name
    return {top.get(f.name, f.name) for f in infos}


def clock(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'


def _drop_idle_views():
    # Only sessions currently in the pool. A live viewport owns its session.
    context.drop('idle')
    context.drop('view')


def _expire():
    """No render for a while: the video memory goes back, the device and its pipelines stay."""
    s = context.acquire('idle', lambda: None)  # None: none, or a render has it, and starts the clock again when it is done
    if s is not None: context.release('idle', s, keep=s.forget())
    hostmem.release()

@bpy.app.handlers.persistent
def _free(*_):
    """After a render job: free scenes that were only kept for the next animation frame, and later the meshes and textures of the last still."""
    if not bpy.app.background:
        if bpy.app.timers.is_registered(_expire): bpy.app.timers.unregister(_expire)
        bpy.app.timers.register(_expire, first_interval=KEEP_SECONDS)
    for sc in bpy.data.scenes:
        if sc.render.engine == 'TAMBORA' and (sc.render.use_persistent_data or sc.tambora.use_persistent_gpu): return
    context.drop('final')

@bpy.app.handlers.persistent
def _load(*_, leaving=False): playback.drain(); context.drop(leaving=leaving); hostmem.release(); geometry._cache.clear(); images._cache.clear()

HANDLERS = ((bpy.app.handlers.render_init, _job), (bpy.app.handlers.render_complete, _free), (bpy.app.handlers.render_cancel, _free), (bpy.app.handlers.load_pre, _load),
            (bpy.app.handlers.depsgraph_update_post, _evaluated), (bpy.app.handlers.frame_change_post, _evaluated))

def register():
    bpy.utils.register_class(TamboraRender)
    for h, f in HANDLERS: h.append(f)

def unregister():
    for h, f in HANDLERS:
        if f in h: h.remove(f)
    if bpy.app.timers.is_registered(_expire): bpy.app.timers.unregister(_expire)
    bpy.utils.unregister_class(TamboraRender); _load(leaving=True)
