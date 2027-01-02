"""Add-on tests. Runs the scripts in tests/addon inside Blender and collects their CHECK lines.

    python tests/test_addon.py [basic render data matx reuse nodekey meshread shaders view_sync kept view stress panel card scenes package real passes filter lamps tier quit lost preview ui stress_real kept_real materials]

Default: everything up to `package`. Background tests use the recording library and, unless TAMBORA_VM is set, a stand-in material compiler.
`view`, `panel` and `card` need xvfb-run; the last two draw in software, `panel` with real clicks. `real` runs what needs a built library (TAMBORA_LIB, default build/tambora.so) and vm.py: itself, `reused` (`reuse` with pictures), `passes`, `filter`, `lamps`, `tier`, `quit`, `lost`, `preview`, `ui`.
`stress` and `stress_real` do random things in a window, a while per seed (t_stress.py; `stress_real` only when named).
`kept_real` (only when named, 11 minutes): `reused` for scenes that Blender keeps between renders (Persistent Data).
`materials` (only when named) compares with Cycles, optionally only the sheets named after it (images attributes rays surfaces)."""
import os, pathlib, re, signal, subprocess, sys, tempfile, time
from concurrent import futures
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'tests/lib'))
from harness import B, sheet  # also proves that the package imports outside Blender
TOOLS = ROOT.parent / 'tools'; BLENDER = os.environ.get('BLENDER') or next(map(str, TOOLS.glob('blender/blender-*/blender'))); CACHE = ROOT / '.cache'; LOGS = ROOT / 'tests/out/addon'
SHEETS = ['images', 'attributes', 'rays', 'surfaces']
SCENES = {'bmw': 'bmw/BMW27.blend', 'classroom': 'classroom/classroom/classroom.blend', 'junkshop': 'junkshop/junkshop/main.blend'}


def blender(script, *args, window=False, env=None, timeout=300):  # the fake library needs seconds; the real one gets more where it waits for the GPU lock
    """-> log text. Blender runs with factory settings and its own user folder."""
    user = CACHE / 'blender_user'; user.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True); e = dict(os.environ, BLENDER_USER_RESOURCES=str(user), **(env or {}))
    cmd = [BLENDER, *(['--gpu-backend', window if isinstance(window, str) else 'vulkan'] if window else ['-b']), '--factory-startup', '--disable-autoexec', '-P', str(script), *(['--', *args] if args else [])]
    if window: cmd = ['xvfb-run', '-a', '-s', '-screen 0 1280x800x24', *cmd]
    # own process group, output to a file: on timeout every process of the run dies (xvfb-run, Blender), and none keeps a pipe open behind it
    log = LOGS / f'{pathlib.Path(script).stem}{"_" + args[-1] if args else ""}.log'
    with open(log, 'wb') as f:
        p = subprocess.Popen(cmd, env=e, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
        try: p.wait(timeout); late = ''
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.wait(); late = f'\nCHECK\tFAIL\tBlender ends within {timeout} s\tkilled; it may have printed DONE and then hung at exit\n'
        else: late = f'\nCHECK\tFAIL\tBlender ends without a crash\texit code {p.returncode}\n' if p.returncode else ''
    out = log.read_text('utf-8', 'replace') + late
    log.write_text(out); return out


def collect(name, log, totals):
    """A script that dies early prints no DONE line and therefore fails."""
    rows = [l.split('\t') for l in log.splitlines() if l.startswith('CHECK\t')]; done = any(r[1] == 'DONE' for r in rows); rows = [r for r in rows if r[1] != 'DONE']
    if not done: rows.append(['CHECK', 'FAIL', 'script finished', log[-600:]])
    for l in log.splitlines():
        if l.startswith('INFO\t'): print('     ', l[5:])
    for _, s, n, *d in rows: print(f'{s} {name}: {n}  {" ".join(d)[:200] if s == "FAIL" or any(c.isdigit() for c in n) or "ms" in " ".join(d) else ""}')
    totals[0] += sum(r[1] == 'PASS' for r in rows); totals[1] += sum(r[1] == 'FAIL' for r in rows)


def draw(name, z, scale=2):
    """Contact sheet of pairs, plain sRGB so that values can be compared by eye."""
    px, cols = int(z['px']), int(z['cols']); items = []
    f = lambda v: (np.where((v := np.clip(v, 0, 1)) <= .0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8).repeat(scale, 0).repeat(scale, 1)
    for k, l in enumerate(z['labels']): t = np.s_[k // cols * px:(k // cols + 1) * px, k % cols * px:(k % cols + 1) * px]; items.append((str(l)[:38], np.concatenate([f(z['cycles'][t]), np.zeros((px * scale, 2, 3), np.uint8), f(z['tambora'][t])], 1)))
    print('sheet', sheet(ROOT / f'tests/results/materials/{name}.png', items, cols=cols))


def main(which):
    t0 = time.time(); totals = [0, 0]; here = ROOT / 'tests/addon'; fake = {'TAMBORA_LIB': 'fake'}
    for n in ('basic', 'render', 'data', 'matx', 'reuse', 'nodekey', 'shaders', 'view_sync', 'kept'):
        if n in which: collect(n, blender(here / f't_{n}.py', env=dict(fake, TAMBORA_VM='own') if n in ('reuse', 'nodekey', 'shaders', 'kept') else fake), totals)
    if 'reuse' in which: collect('reuse, persistent data', blender(here / 't_reuse.py', 'persistent', env=dict(fake, TAMBORA_VM='own')), totals)
    if 'nodekey' in which: collect('nodekey, in place', blender(here / 't_nodekey.py', 'native', env={'TAMBORA_LIB': os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so')), 'TAMBORA_VM': 'own'}), totals)  # no GPU
    if 'meshread' in which: collect('meshread', blender(here / 't_meshread.py', env={'TAMBORA_LIB': os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so')), 'TAMBORA_VM': 'own'}), totals)  # no GPU
    if 'view' in which:
        log = blender(here / 't_view.py', window=True, env=fake, timeout=180)
        collect('view', log, totals)
    for name, env, sec, side in (('stress', fake, '25', 4), ('stress_real', None, '60', 1)):  # whatever comes to its mind, in a window. Other seeds: TAMBORA_STRESS="5 6 7"
        if name not in which: continue
        env = env or {'TAMBORA_LIB': os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so')), 'TAMBORA_VM': 'own'}; seeds = os.environ.get('TAMBORA_STRESS', '1 2 3 4').split()
        with futures.ThreadPoolExecutor(side) as pool:
            for s, log in zip(seeds, pool.map(lambda s: blender(here / 't_stress.py', sec, s, window=True, env=env, timeout=300), seeds)): collect(f'{name}, seed {s}', log, totals)
    if 'scenes' in which:
        for n, p in SCENES.items(): collect('scenes', blender(here / 't_scene.py', str(TOOLS / 'scenes' / p), n, env=fake, timeout=900), totals)
    if 'panel' in which: collect('panel', blender(here / 't_panel.py', window='opengl', env=dict(fake, LIBGL_ALWAYS_SOFTWARE='1', __GLX_VENDOR_LIBRARY_NAME='mesa'), timeout=120), totals)
    if 'card' in which: collect('card', blender(here / 't_card.py', window='opengl', env=dict(fake, LIBGL_ALWAYS_SOFTWARE='1', __GLX_VENDOR_LIBRARY_NAME='mesa'), timeout=120), totals)
    if 'package' in which: collect('package', blender(here / 't_package.py', env={'TAMBORA_LIB': 'fake'}), totals)
    real = {'TAMBORA_LIB': os.environ.get('TAMBORA_LIB', str(ROOT / 'build/tambora.so')), 'TAMBORA_VM': os.environ.get('TAMBORA_VM', 'own')}
    for n in ('real', 'passes', 'filter', 'lamps', 'tier'):  # the library takes the GPU lock itself
        if n in which or 'real' in which: collect(n, blender(here / f't_{n}.py', env=real, timeout=3000), totals)  # mostly waiting for the lock
    if 'shaders_real' in which: collect('shaders, real', blender(here / 't_shaders_real.py', env=real, timeout=3000), totals)
    if 'real' in which or 'reused' in which: collect('reuse, pictures', blender(here / 't_reuse.py', 'real', env=real, timeout=3000), totals)
    if 'kept_real' in which: collect('reuse, pictures, persistent data', blender(here / 't_reuse.py', 'real', 'persistent', env=real, timeout=3000), totals)  # 11 minutes: by name, after changes to what a kept scene reads
    if 'quit' in which or 'real' in which:
        with tempfile.TemporaryDirectory(prefix='tambora_quit_') as d: log = blender(here / 't_quit.py', window=True, env=dict(real, TAMBORA_CACHE=d + '/tambora', __GL_SHADER_DISK_CACHE_PATH=d), timeout=300); end = time.time()
        took = [end - float(l.split()[1]) for l in log.splitlines() if l.startswith('QUIT ')]; collect('quit', log + f"CHECK\t{'PASS' if took and took[0] < 5 else 'FAIL'}\tBlender quits without waiting for them\t{took} s\n", totals)
    if ('clash' in which or 'real' in which) and sys.platform == 'linux':  # issue 3 on GitHub: some distributions' Blender loads log4cplus, which has std::call_once helpers of the same name
        with tempfile.TemporaryDirectory(prefix='tambora_clash_') as d:
            src = pathlib.Path(d) / 'clash.cpp'; src.write_text('#include <future>\nextern "C" int clash() { return std::async(std::launch::async, [] { return 1; }).get(); }\n'); so = src.with_suffix('.so')
            subprocess.run(['g++', '-std=c++20', '-O2', '-shared', '-fPIC', str(src), '-o', str(so)], check=True); names = lambda l: {x.split()[-1].split('@')[0] for x in subprocess.run(['nm', '-D', '--defined-only', str(l)], check=True, capture_output=True, text=True).stdout.splitlines()}
            extra = {n for n in names(real['TAMBORA_LIB']) if not n.startswith('tb')}; stand_in = any('once_flag' in n for n in names(so)); log = blender(here / 't_quit.py', 'clash', window=True, env=dict(real, TAMBORA_CACHE=d + '/tambora', LD_PRELOAD=str(so)), timeout=300)
            collect('names of other libraries', f'CHECK\t{"PASS" if stand_in else "FAIL"}\tthe other library has the names that clash\t\nCHECK\t{"FAIL" if extra else "PASS"}\tthe library shows only the functions of tambora.h\t{len(extra)} others\n' + log, totals)
    if 'lost' in which or 'real' in which:
        with tempfile.TemporaryDirectory(prefix='tambora_lost_') as d: collect('lost card', blender(here / 't_lost.py', window=True, env=dict(real, TAMBORA_LOST_DIR=d), timeout=600), totals)
    if 'preview' in which or 'real' in which: log = blender(here / 't_preview.py', window=True, env=real, timeout=1200); collect('preview animation', log, totals); rest, wanted = re.subn(r'ERROR WANTED.*?ERROR OVER', '', log, flags=re.S); collect('panels', f'CHECK\t{"FAIL" if "Traceback" in rest or wanted != 1 else "PASS"}\tno error while drawing or rendering\t\nCHECK\tDONE\t\t', totals)
    if 'ui' in which or 'real' in which:
        log = blender(here / 't_ui.py', window=True, env=real, timeout=2400)
        collect('ui', log, totals)
    if 'materials' in which:
        names = [n for n in SHEETS if n in which] or SHEETS
        for n in names: (LOGS / f'mat/{n}.npz').unlink(missing_ok=True)
        collect('materials', blender(here / 't_materials.py', *names, env=real, timeout=2400), totals)
        for n in names:
            if (LOGS / f'mat/{n}.npz').exists(): draw(n, np.load(LOGS / f'mat/{n}.npz'))
    print(f'{totals[0]} passed, {totals[1]} failed, {time.time() - t0:.0f} s'); return totals[1] or not totals[0]


if __name__ == '__main__': sys.exit(bool(main(sys.argv[1:] or ['basic', 'render', 'data', 'matx', 'reuse', 'nodekey', 'meshread', 'shaders', 'view_sync', 'kept', 'view', 'stress', 'panel', 'card', 'scenes', 'package'])))
