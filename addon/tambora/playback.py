# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-flight viewport rendering. No bpy, Blender objects or gpu calls on the worker."""
from concurrent.futures import ThreadPoolExecutor
import time
import weakref


class Frame:
    """The settings and timings of a particular picture, independent of the next depsgraph.

    A completed frame borrows the existing native readback memory. The main thread must
    consume it before the next native call on this context, even a scene update.
    """
    def __init__(self, number, settings, mode, shown, live, scale, effective, same, before, count):
        self.number, self.settings, self.mode, self.shown = number, settings, mode, shown
        self.live, self.scale, self.effective, self.same = live, scale, effective, same
        self.before, self.count = before, count

    def render(self, ctx):
        start = time.perf_counter()
        if self.live or not self.before:
            ctx.begin(self.settings)
        t = time.perf_counter()
        self.got = ctx.samples(self.count)
        ctx.end()
        self.cost = (time.perf_counter() - t) / self.count
        self.info = ctx.info()
        self.packet = ctx.view_packed()
        self.elapsed = time.perf_counter() - start

    def view_packed(self):
        return self.packet

    def view_picture(self):
        # Fallback for Blender configurations without GPUStorageBuf.
        from .viewport import unpack
        return None, unpack(*self.packet, *self.shown)


_active = weakref.WeakSet()


class Pump:
    """One worker per playing view. Never queue a trail of outdated pictures."""
    def __init__(self):
        self.future = self.frame = self.pool = None

    def submit(self, frame, ctx):
        assert self.future is None
        if self.pool is None:
            self.pool = ThreadPoolExecutor(1, thread_name_prefix='tambora-viewport')
            _active.add(self)
        self.frame = frame
        self.future = self.pool.submit(frame.render, ctx)

    def take(self):
        """The caller has checked done(). Give back the frame even if rendering failed."""
        job, frame = self.future, self.frame
        self.future = self.frame = None
        return frame, job.exception()

    def stop(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
            _active.discard(self)

    def close(self):
        self.stop()
        if self.future is not None:
            return self.take()[1]


def drain():
    """File load, extension unload or application exit. Box still owns the context."""
    for pump in list(_active):
        pump.stop()
