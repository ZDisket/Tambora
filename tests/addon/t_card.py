"""Runs in a windowed Blender with the recording library: the choice of the graphics card in the preferences. An open 3D view moves to the chosen card, and nothing stays behind on the one before."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import *
import addon_utils; addon_utils.enable('tambora', default_set=True)
from tambora import binding as B, context as ctxs, fake_lib, shaders


def script():
    B.lib(); f = fake_lib.instance; A, Z = 'aa' * 16, 'bb' * 16; f.cards = [(A, 'Card One'), (Z, 'Card Two')]; made = []; create = f.tbCreate
    def spy(ci, out): made.append((ci._obj.card or b'').decode()); return create(ci, out)
    f.tbCreate = spy; p = bpy.context.preferences.addons['tambora'].preferences; sc = bpy.context.scene; sc.render.engine = 'TAMBORA'
    view()[3].shading.type = 'RENDERED'; yield from until(lambda: f.last is not None and 'tbRenderBegin' in f.last.calls); check('the view renders on the automatic card', made and set(made) == {''}, made)
    for want, name in ((Z, 'Card Two'), (A, 'Card One'), ('', 'Automatic')):
        made.clear(); old = set(f.scenes); p.graphics_card = want or 'AUTO'
        fresh = lambda: [s for k, s in f.scenes.items() if k not in old and 'tbRenderBegin' in s.calls]
        yield from until(fresh, 10); check(f'{name}: the open view goes on there by itself', bool(fresh()) and want in made and set(made) == {want}, (made, len(f.scenes)))
        yield 1.; check(f'{name}: nothing stays on the card before', not old & set(f.scenes), (old, list(f.scenes)))
    def refuse(ci, out):
        if ci._obj.card == Z.encode(): raise B.TamboraError(4, 'this card cannot do it')
        return spy(ci, out)
    print('ERROR WANTED', flush=True); f.tbCreate = refuse; p.graphics_card = Z; yield 1.; gone = not [s for s in f.scenes.values() if 'tbRenderBegin' in s.calls]; f.tbCreate = spy; made.clear(); old = set(f.scenes); p.graphics_card = A
    yield from until(fresh, 10); print('ERROR OVER', flush=True); check('a view that failed on one card goes on when another is chosen', gone and bool(fresh()) and set(made) == {A}, (gone, made)); p.graphics_card = 'AUTO'; yield 1.
    made.clear(); yield 1.; check('no new device without a change', not made, made)
    p.graphics_card = Z; bpy.ops.render.render(); check('F12 uses the chosen card', Z in made or any(s.options[2] == Z for s in ctxs._pool.values()), made)
    names = lambda: [t[1] for t in shaders._card_items(p, None)]; p.graphics_card = Z; ctxs._cards = None; f.cards = [(A, 'Card One')]
    check('a chosen card that is gone stays in the list, as not found', names() == ['Automatic', 'Card One', 'Card Not Found'] and p.graphics_card == Z, names())
    p.graphics_card = 'AUTO'; f.cards = [(A, 'Same'), (Z, 'Same')]; ctxs._cards = None; check('cards of the same name are numbered', names() == ['Automatic', 'Same (1)', 'Same (2)'], names())
    check('no errors of the library', not f.history, f.history[:3])

drive(script)
