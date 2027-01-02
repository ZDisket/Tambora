"""Runs in a windowed Blender with the real library and empty shader caches: Blender quits while the driver compiles for the 3D view. A compile cannot be interrupted and takes up to a
minute; Blender must not wait for it. test_addon.py takes the time from the line QUIT to the end of the process."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import *
tambora.register()
from tambora import shaders, context as ctxs, binding as B


def script():
    sc = bpy.context.scene; sc.render.engine = 'TAMBORA'; view()[3].shading.type = 'RENDERED'; made = []; o_init = ctxs.Context.__init__
    def init(self, *a, **k): o_init(self, *a, **k); made.append(self)
    ctxs.Context.__init__ = init; shaders.prepare_scene(sc, bpy.context.view_layer)
    busy = lambda: sum(shaders._status(c).running for c in made if c.h)
    yield from until(busy, 10); yield 1.; n = busy(); check('shaders are being compiled when Blender quits', n > 0, n)
    if 'clash' in sys.argv: yield 15.; check('shaders compile beside a library with the same names', True)  # a wrong name ends Blender here
    print(f'QUIT {time.time()}', flush=True); tambora.unregister()  # Blender switches every add-on off when it quits


drive(script)
