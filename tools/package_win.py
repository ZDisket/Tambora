"""Builds the Windows package: python tools/package_win.py [--zip BLENDER.zip] [--oidn no|yes] [--keep 3] [--no-build]

Official portable Blender + Tambora as a bundled ("System") extension + a portable/ folder whose preferences enable it and whose startup file uses it:
unpack, run blender.exe, render. Nothing of the official zip is changed; its bytes are copied and our files are appended.
The result is unpacked again into a path with spaces and umlauts and checked under Wine. Any failed check deletes the package.
    dist/Tambora-Blender-5.3.1-win64-<date>-<commit>.zip and .md (notes); the last --keep packages stay."""
import argparse, ast, datetime, hashlib, json, os, pathlib, re, shutil, subprocess, sys, tomllib, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import package, install_guide
ROOT = package.ROOT; TOOLS = ROOT.parent / 'tools'; WORK = ROOT / '.cache/package_win'; DIST = ROOT / 'dist'
VERSION = '5.3.1'; TOP = f'blender-{VERSION}-windows-x64'; EXT_ZIP = 'tambora-extension.zip'; SHORT = VERSION.rsplit('.', 1)[0]; EXT = f'{TOP}/{SHORT}/extensions/system/tambora'; MODULE = 'bl_ext.system.tambora'
SPEED_TEST = {'Speed Test.bat': ROOT / 'tools/speed_test/Speed Test.bat', 'tambora-speed-test.py': ROOT / 'tools/speed_test/speed_test.py'}  # beside blender.exe
OBJDUMP = 'x86_64-w64-mingw32-objdump'
SYSTEM = set('kernel32 user32 gdi32 advapi32 shell32 ole32 oleaut32 shlwapi msvcrt ucrtbase ntdll ws2_32 wintrust crypt32 bcrypt dbghelp version setupapi cfgmgr32 rpcrt4 winmm psapi secur32'.split())
DRIVER = {'nvcuda', 'amdhip64_7', 'ze_loader'}  # GPU drivers bring these; the Open Image Denoise module that needs one is skipped when it is absent
POSIX = {'os': 'fork forkpty uname getuid geteuid getgid getegid getppid killpg setsid sched_getaffinity sched_setaffinity getloadavg nice mkfifo mknod chown lchown statvfs sysconf pread pwrite posix_spawn memfd_create O_DIRECT O_CLOEXEC'.split(),
         'signal': 'SIGKILL SIGHUP SIGUSR1 SIGUSR2 SIGALRM alarm setitimer pause'.split(), 'time': 'clock_gettime clock_settime tzset'.split(), 'socket': ['AF_UNIX']}
POSIX_MODULES = {'fcntl', 'resource', 'pwd', 'grp', 'termios', 'pty', 'tty', 'posix', 'syslog'}
checks = []


def check(name, ok, info=''):
    checks.append((name, bool(ok), str(info))); print(('ok   ' if ok else 'FAIL ') + name + (f': {info}' if info else ''), flush=True); return ok

def run(*a, **kw): return subprocess.run([str(x) for x in a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', **kw)
def git(*a): return subprocess.check_output(['git', '-C', ROOT, *a], text=True).strip()
def sha256(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def unpack(zip_path, into):
    """Plain extraction; refuses entries that leave the folder."""
    shutil.rmtree(into, ignore_errors=True); into.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if n.startswith(('/', '\\')) or ':' in n or '..' in pathlib.PurePosixPath(n).parts: raise SystemExit(f'unsafe path in {zip_path}: {n}')
        z.extractall(into)
    return into / TOP


def imports(dll): return [m.lower() for m in re.findall(r'DLL Name:\s*(\S+)', run(OBJDUMP, '-p', dll).stdout)]

def check_imports(libs, blender_dir):
    """Every import must be a Windows DLL, sit beside the library, or belong to the runtime that blender.exe has already loaded."""
    own = {p.name.lower() for p in libs}; crt = {p.name.lower() for p in (blender_dir / 'blender.crt').iterdir()}; bad, n = [], 0
    for l in libs:
        im = imports(l); n += len(im)
        if not im: bad.append(f'{l.name}: no import table read')
        bad += [f'{l.name} needs {d}' for d in im if not (d in own or d in crt or d.removesuffix('.dll') in SYSTEM | DRIVER or d.startswith(('api-ms-win-', 'ext-ms-')))]
    check('DLL imports resolve', not bad, '; '.join(bad) or f'{n} imports of {len(libs)} libraries')


def windows_extension(stage, archive, licences):
    """Use the final system extension tree for Install from Disk, including optional libraries and notices."""
    manifest = stage / 'blender_manifest.toml'
    text = re.sub(r'^platforms\s*=.*$', 'platforms = ["windows-x64"]', manifest.read_text('utf-8'), flags=re.M)
    if tomllib.loads(text).get('platforms') != ['windows-x64']:
        raise SystemExit('cannot set the Windows extension platform')
    manifest.write_text(text, 'utf-8')
    for name, path in licences.items():
        dest = stage / 'licenses' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(stage.rglob('*')):
            if path.is_file(): z.write(path, path.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        required = {'__init__.py', 'shaders.py', 'tambora.h', 'vm_ops.h', 'lib/tambora.dll', 'blender_manifest.toml'}
        missing = required.difference(z.namelist())
        check('standalone Windows extension contents', not missing and not z.testzip(), sorted(missing))


def check_install(r, expected=None):
    """Validate actual Windows paths, including the stock user extension whose repository path can vary."""
    win = pathlib.PureWindowsPath
    folder = win(r['folder'])
    check('loaded the installed extension and its DLL', folder.name.lower() == 'tambora' and
          (expected is None or folder == win(expected)) and win(r['dll']) == folder / 'lib/tambora.dll' and not r['missing'],
          r['missing'] or r['dll'])
    check('shader preparation registered in this extension', r['shader_preferences'] and r['shader_operator'])
    check('shader cache in the Blender config folder', win(r['cache']) == win(r['config']) / 'tambora_cache', r['cache'])


def scan_python(folder):
    """Calls that exist on Linux only, Linux paths, and text files opened without an encoding (Windows would use its code page)."""
    bad = []
    for p in sorted(folder.rglob('*.py')):
        tree = ast.parse(p.read_text('utf-8'), str(p)); rel = p.relative_to(folder); docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
        for n in ast.walk(tree):
            at = f'{rel}:{getattr(n, "lineno", 0)}'
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for m in [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or '']:
                    if m.split('.')[0] in POSIX_MODULES: bad.append(f'{at} import {m}')
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.attr in POSIX.get(n.value.id, ()): bad.append(f'{at} {n.value.id}.{n.attr}')
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and re.match(r'/(tmp|proc|dev|sys|usr|etc|home|var)(/|$)', n.value): bad.append(f'{at} path {n.value!r}')
            elif isinstance(n, ast.Call):
                name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ''; kw = {k.arg for k in n.keywords}
                mode = next((a.value for a in [*n.args[1:2], *[k.value for k in n.keywords if k.arg == 'mode']] if isinstance(a, ast.Constant) and isinstance(a.value, str)), 'r')
                if isinstance(n.func, ast.Name) and name == 'open' and 'b' not in mode and 'encoding' not in kw or name in ('read_text', 'write_text') and not n.args and 'encoding' not in kw: bad.append(f'{at} {name}() without encoding')
    check('no Linux-only Python', not bad, '; '.join(bad))


class Wine:
    """blender.exe in a private prefix, with none of our own variables set. Wine reaches Vulkan through its X11 driver, hence the virtual display."""
    def __init__(self):
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('TAMBORA', 'BLENDER', 'PYTHON', 'VK_')) and k != 'DISPLAY'}; self.env.update(WINEPREFIX=str(WORK / 'prefix'), WINEARCH='win64', WINEDEBUG='-all', WINEDLLOVERRIDES='ucrtbase=n,b')  # numpy needs functions that the one of Wine lacks; Blender ships the original
        self.env['TAMBORA_COMPILED_MATERIALS'] = 'wait'  # the renders below run compiled materials (glslang and the optimiser in tambora.dll), not their stand-in
        self.env['TAMBORA_MATGEN_MIN'] = '0'  # also the few instructions of the test scene's materials, which a render would leave to the interpreter
        if not (WORK / 'prefix/system.reg').is_file(): run('timeout', 300, 'wineboot', '-i', env=self.env)
    @staticmethod
    def display(): return ['xvfb-run', '-a', '-s', '-screen 0 1600x1000x24'] if shutil.which('xvfb-run') else []
    def speed_test(self, root):
        """The speed test as its .bat starts it, with a tiny picture: Cycles has only the processor here."""
        out = WORK / 'speed'; shutil.rmtree(out, ignore_errors=True); log = run('timeout', 400, *self.display(), 'wine', root / 'blender.exe', '--background', '--python-exit-code', 1, '--python', f'Z:{root}/tambora-speed-test.py', '--', f'Z:{out}', 'runs=1', 'pct=5', env=self.env)
        f = out / 'results.txt'; return f.read_text('utf-8') if f.is_file() else log.stdout[-1500:]
    def blender(self, root, script, *args, window=False):
        out = WORK / 'result.json'; out.unlink(missing_ok=True); f = WORK / 'step.py'; f.write_text(script, 'utf-8')
        r = run('timeout', 200, *self.display(), 'wine', root / 'blender.exe', *(['-p', 0, 0, 1600, 1000] if window else ['--background']), '--python-exit-code', 3, '--python', f'Z:{f}', '--', *args, f'Z:{out}', env=self.env)
        if r.returncode or not out.is_file():
            print(r.stdout[-4000:]); raise SystemExit(f'blender.exe under Wine failed (exit code {r.returncode})')
        return json.loads(out.read_text('utf-8')), r.stdout


ANIMATION = '''
import bpy, json, sys
from importlib import import_module
engine = import_module('MODULE.engine'); s = bpy.context.scene; r = s.render; s.tambora.tier = 'ULTRA'; r.resolution_x, r.resolution_y, r.resolution_percentage = 320, 180, 100; s.frame_start, s.frame_end = 1, 3; r.filepath = sys.argv[-2]; seen = []
r.image_settings.media_type = 'IMAGE'; r.image_settings.file_format = 'PNG'; bpy.app.handlers.render_post.append(lambda *_: seen.append(engine.last['samples'])); bpy.ops.render.render(animation=True)
json.dump(dict(samples=seen, animation=s.tambora.animation), open(sys.argv[-1], 'w'))
'''.replace('MODULE', MODULE)


CONFIGURE = '''
import bpy, addon_utils, json, os, sys
MODULE = %r
errors = []
addon_utils.enable(MODULE, default_set=True, persistent=True, handle_error=lambda e: errors.append(repr(e)))
p = bpy.context.preferences; p.use_preferences_save = True
for s in bpy.data.scenes: s.render.engine = 'TAMBORA'
bpy.ops.wm.save_userpref(); bpy.ops.wm.save_homefile()
c = bpy.utils.user_resource('CONFIG')
json.dump(dict(errors=errors, config=c, files=os.listdir(c), strings={k: getattr(p.filepaths, k) for k, r in p.filepaths.bl_rna.properties.items() if r.type == 'STRING'}), open(sys.argv[-1], 'w', encoding='utf-8'))
''' % MODULE

INSTALLED = '''
import importlib, os
def installed(module, r):
    folder = os.path.dirname(sys.modules[module].__file__)
    B = importlib.import_module(module + '.binding')
    X = importlib.import_module(module + '.context')
    lib = B.lib()
    prefs = bpy.context.preferences.addons[module].preferences
    r.update(folder=folder, config=bpy.utils.user_resource('CONFIG'), cache=X.cache_dir(), dll=B.library_path(),
             missing=[f for f in B.functions if not hasattr(lib, f)],
             shader_preferences=hasattr(prefs, 'background_shaders'),
             shader_operator='prepare_shaders' in dir(bpy.ops.tambora))
    return B, X
'''


CHECK = INSTALLED + '''
import bpy, json, os, sys, glob, ctypes, traceback, struct
MODULE = %r
r = dict(python=sys.version, config=bpy.utils.user_resource('CONFIG'), enabled=MODULE in bpy.context.preferences.addons, engine=bpy.context.scene.render.engine, background=bpy.app.background)
r['engines'] = [getattr(c, 'bl_idname', '') for c in bpy.types.RenderEngine.__subclasses__()]
m = sys.modules.get(MODULE); r['folder'] = m and os.path.dirname(m.__file__); bad = []; n = 0
for p in glob.glob(os.path.join(glob.escape(r['folder']), '**', '*.py'), recursive=True):
    n += 1
    try: compile(open(p, encoding='utf-8').read(), p, 'exec')
    except Exception as e: bad.append(p + ': ' + repr(e))
r['compiled'], r['bad'] = n, bad
B, X = installed(MODULE, r)
try: c = X.Context(); r['device'] = c.device; r['oidn3_runs'] = c.oidn3; c.close()
except B.TamboraError as e: r['create'] = [e.code, str(e)]
if 'device' in r:
    s = bpy.context.scene; s.render.resolution_x = s.render.resolution_y = 256; s.cycles.samples = 64; s.render.image_settings.file_format = 'OPEN_EXR'; s.render.filepath = sys.argv[-2]; s.cycles.use_denoising = False; s.render.image_settings.color_depth = '32'
    s.tambora.denoiser = 'NONE'; bpy.ops.render.render(write_still=True); s.tambora.denoiser = 'AUTO'; s.cycles.use_denoising = True; s.render.filepath += '.denoised.exr'; bpy.ops.render.render(write_still=True)
    r['shader_bins'] = len(glob.glob(os.path.join(glob.escape(r['cache']), 'shaders', '*', '*.bin'))); r['shader_spv'] = len(glob.glob(os.path.join(glob.escape(r['cache']), 'shaders', '*', '*.spv')))
# Simulate a blocked config folder without removing live cache files.
import tempfile
from unittest.mock import patch
with tempfile.NamedTemporaryFile() as blocked, patch.object(bpy.utils, 'user_resource', return_value=blocked.name):
    r['fallback'] = X.cache_dir()
    r['allowed_fallbacks'] = [os.path.join(tempfile.gettempdir(), 'tambora_cache')]
    if os.environ.get('LOCALAPPDATA'): r['allowed_fallbacks'].append(os.path.join(os.environ['LOCALAPPDATA'], 'Tambora'))
r['nrd'] = None; d = os.path.join(r['folder'], 'lib', 'NRD.dll')
if os.path.isfile(d):
    try: r['nrd'] = hasattr(ctypes.CDLL(d), 'GetLibraryDesc') or 'no NRD entry point'
    except OSError as e: r['nrd'] = repr(e)
r['oidn3'] = None; d = os.path.join(r['folder'], 'lib', 'oidn3', 'OpenImageDenoise3.dll')
if os.path.isfile(d):
    try: r['oidn3'] = hasattr(ctypes.CDLL(d), 'oidnNewVulkanDevice') or 'no Vulkan entry point'
    except OSError as e: r['oidn3'] = repr(e)
d = os.path.join(r['folder'], 'lib', 'OpenImageDenoise.dll'); r['oidn'] = None
if os.path.isfile(d):
    try: o = ctypes.CDLL(d); o.oidnNewDevice.restype = ctypes.c_void_p; v = o.oidnNewDevice(1); o.oidnGetDeviceInt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]; r['oidn'] = o.oidnGetDeviceInt(v, b'version') if v else 'no device'
    except OSError as e: r['oidn'] = repr(e)
json.dump(r, open(sys.argv[-1], 'w', encoding='utf-8'))
''' % MODULE

NATIVE = '''
import sys; sys.path.insert(0, %r)
import bpy, tambora, OpenImageIO as oiio, numpy as np; tambora.register()
s = bpy.context.scene; s.render.engine = 'TAMBORA'; s.render.resolution_x = s.render.resolution_y = 256; s.cycles.samples = 64; s.render.image_settings.file_format = 'OPEN_EXR'; a, b = sys.argv[-2:]; s.render.filepath = b; s.cycles.use_denoising = False; s.render.image_settings.color_depth = '32'
# the raw picture of the library: Full denoises always, and Open Image Denoise runs on the GPU here but on the processor under Wine
s.tambora.denoiser = 'NONE'; bpy.ops.render.render(write_still=True); a, b = (oiio.ImageBuf(p).get_pixels(oiio.FLOAT)[..., :3] for p in (a, b))
print('DIFF', float(abs(a - b).max()), float(a.max() - a.min()))
''' % str(ROOT / 'addon')

FROM_DISK = INSTALLED + '''
import bpy, json, sys
r = {}
try: r['done'] = sorted(bpy.ops.extensions.package_install_files(filepath=sys.argv[-2], repo='user_default', enable_on_install=True))
except Exception as e: r['error'] = repr(e)
r['engines'] = [getattr(c, 'bl_idname', '') for c in bpy.types.RenderEngine.__subclasses__()]; r['enabled'] = [k for k in bpy.context.preferences.addons.keys() if k.endswith('.tambora')]
if r['enabled']: installed(r['enabled'][0], r)
json.dump(r, open(sys.argv[-1], 'w', encoding='utf-8'))
'''

WINDOW = '''
import bpy, json, sys
n = 0; r = {}; bpy.context.preferences.view.show_splash = False
def tick():
    global n; n += 1; w = bpy.context.window_manager.windows[0]; v = next(a for a in w.screen.areas if a.type == 'VIEW_3D'); v.tag_redraw()
    if n == 1: v.spaces[0].shading.type = 'RENDERED'; v.spaces[0].region_3d.view_perspective = 'CAMERA'
    if n < 40: return 0.5
    with bpy.context.temp_override(window=w): bpy.ops.screen.screenshot(filepath=sys.argv[-2])
    i = bpy.data.images.load(sys.argv[-2]); W, H = i.size; m = next(x for x in v.regions if x.type == 'WINDOW'); k = (m.y + m.height // 2) * W + m.x + m.width // 2
    json.dump(dict(size=[W, H], engine=bpy.context.scene.render.engine, centre=i.pixels[4 * k:4 * k + 3]), open(sys.argv[-1], 'w', encoding='utf-8')); bpy.ops.wm.quit_blender()
bpy.app.timers.register(tick, first_interval=2)
'''


def notes(name, commit, oidn, nrd, oidn3, blender_sha, vulkan):
    old = [p for p in sorted(DIST.glob('Tambora-Blender-*.md'), key=lambda p: p.stat().st_mtime) if p.stem != name]; last = old and re.search(r'^Commit: (\w+)', old[-1].read_text('utf-8'), re.M); last = last and last[1]
    if last and run('git', '-C', ROOT, 'merge-base', '--is-ancestor', last, 'HEAD').returncode: last = None
    log = git('log', '--no-merges', '--format=- %s', f'{last}..HEAD' if last else 'HEAD', '--', 'src', 'shaders', 'include', 'addon', 'tools/package.py', 'tools/package_win.py'); log = '\n'.join(dict.fromkeys(l for l in log.splitlines() if not l.startswith('- WIP snapshot')));  # a subject twice: the commit came through two merges
    return f'''# {name}

**Untested on Windows.** How to install: `INSTALL.txt` at the top of the zip (also `INSTALL.md` beside the package). Built and checked on Linux; the Windows programs were tried under Wine, not under Windows. {vulkan}

Commit: {commit}
Blender: {VERSION}, official portable zip, unchanged (SHA-256 {blender_sha})
Open Image Denoise: {"included" if oidn else "not included separately; Blender brings its own copy"}
Open Image Denoise 3 with our Vulkan backend (3D view with the pruned network C5d, animations with the full one): {"included" if oidn3 else "absent; ReBLUR is used"}
NRD (real-time denoiser): {"included" if nrd else "absent; the built-in filter is used"}

## Use

See `INSTALL.txt` at the root of the archive for setup and troubleshooting. Unpack the archive to a writable folder and start `{TOP}\\blender.exe`. The startup file uses Tambora. For existing files, select Render Properties > Render Engine > Tambora.

Needs Windows 10 or 11 (64 bit) and a graphics driver with Vulkan 1.3. Preferences stay in the `portable` folder, separate from other Blender installations; delete that folder to use the shared preferences (Tambora is then listed under Add-ons, switched off).

## Changes since {"the last package (" + last + ")" if last else "the start of the project (first package)"}

{log or "- none"}

## Licences

Blender is licensed under the GNU GPL, version 3 or later (`{TOP}/license`); its source code is at https://download.blender.org/source/ (blender-{VERSION}.tar.xz). Tambora is licensed under GPL-3.0-or-later. Third-party parts of Tambora: `tambora-licenses/THIRD_PARTY.md` in the package. This is not an official Blender release.

## Automatic checks

''' + '\n'.join(f'- {"passed" if ok else "FAILED"}: {n}{" (" + i + ")" if i else ""}' for n, ok, i in checks) + '\n'


def main():
    a = argparse.ArgumentParser(); a.add_argument('--zip', default=TOOLS / f'dl/{TOP}.zip', type=pathlib.Path); a.add_argument('--sums', default=TOOLS / f'dl/blender-{VERSION}.sha256', type=pathlib.Path)
    a.add_argument('--oidn', choices=('yes', 'no'), default='no', help='no: the library uses the copy that blender.exe has loaded. Two versions in one process could resolve to the DLLs of each other'); a.add_argument('--oidn-dir', default=next(iter(sorted(TOOLS.glob('oidn/oidn-*.windows'), reverse=True)), None), type=pathlib.Path)
    a.add_argument('--nrd-dir', default=TOOLS / 'nrd', type=pathlib.Path); a.add_argument('--oidn3-dir', default=TOOLS / 'oidn3', type=pathlib.Path)
    a.add_argument('--keep', type=int, default=3); a.add_argument('--no-build', action='store_true'); a = a.parse_args()
    WORK.mkdir(parents=True, exist_ok=True); DIST.mkdir(exist_ok=True)
    commit = git('rev-parse', '--short', 'HEAD') + ('-dirty' if git('status', '--porcelain', '--untracked-files=no') else ''); name = f'Tambora-Blender-{VERSION}-win64-{datetime.date.today():%Y%m%d}-{commit}'
    sha = sha256(a.zip)
    if not check('Blender zip matches the published SHA-256', f'{sha}  {a.zip.name}' in a.sums.read_text(), sha): raise SystemExit(1)

    bw = ROOT / 'build-win'
    if not a.no_build:
        for c in ([] if (bw / 'build.ninja').is_file() else [['cmake', '-S', ROOT, '-B', bw, '-G', 'Ninja', f'-DCMAKE_TOOLCHAIN_FILE={ROOT}/cmake/mingw.cmake']]) + [['ninja', '-C', bw]]:
            r = run(*c)
            if r.returncode: raise SystemExit(r.stdout[-3000:])
    # the extension as Blender itself builds it
    stage = WORK / 'tambora'; shutil.rmtree(stage, ignore_errors=True)
    ext_zip = package.build(WORK / 'tambora.zip', [bw / 'tambora.dll'], os.environ.get('BLENDER', 'blender'), WORK / 'ext')
    with zipfile.ZipFile(ext_zip) as z: z.extractall(stage)
    if not (stage / 'blender_manifest.toml').is_file(): stage = stage / 'tambora'
    oidn = a.oidn == 'yes'; lic = {'LICENSE.txt': ROOT / 'LICENSE', 'THIRD_PARTY.md': ROOT / 'docs/THIRD_PARTY.md'}
    if oidn:
        if not a.oidn_dir or not (a.oidn_dir / 'bin/OpenImageDenoise.dll').is_file():
            raise SystemExit('Specify an unpacked Open Image Denoise Windows release with --oidn-dir.')
        for p in (a.oidn_dir / 'bin').glob('*.dll'):
            if not p.name.startswith('tbbbind_2'): shutil.copy2(p, stage / 'lib')  # those two need libhwloc, which the release does not ship; tbbbind.dll has it built in
        lic |= {f'OpenImageDenoise/{p.name}': p for p in (a.oidn_dir / 'doc').glob('*.txt')}
    sc = TOOLS / 'shadercomp'  # compiled materials: glslang, SPIRV-Tools, SPIRV-Headers are built into tambora.dll (CMakeLists.txt)
    lic |= {f'{r}/{p.relative_to(sc / r).as_posix()}': p for r in ('glslang', 'SPIRV-Tools', 'SPIRV-Headers') for p in [*(sc / r).glob('LICENSE*'), *(sc / r).glob('LICENSES/*')] if p.is_file()}
    check('glslang and SPIRV-Tools licences', all(any(k.startswith(r + '/') for k in lic) for r in ('glslang', 'SPIRV-Tools', 'SPIRV-Headers')), ', '.join(sorted(k for k in lic if k.split('/')[0] in ('glslang', 'SPIRV-Tools', 'SPIRV-Headers'))) or 'tools/shadercomp is missing')
    lic['FidelityFX-FSR3/LICENSE.txt'] = ROOT / 'third_party/ffx_fsr3/LICENSE.txt'  # upscaler of the 3D view: its shaders are built into tambora.dll
    nrd = next((p for n in ('NRD.dll', 'libNRD.dll') for p in (a.nrd_dir / 'win').glob(n)), None)  # real-time denoiser, loaded at run time; without it the library uses its own filter
    if nrd: shutil.copy2(nrd, stage / 'lib/NRD.dll'); shutil.copy2(nrd.with_name('NRD-noquads.dll'), stage / 'lib'); lic |= {f'NRD/{p.name}': p for p in nrd.parent.glob('LICENSE*')}; check('NRD licence', any(k.startswith('NRD/') for k in lic), ', '.join(k for k in lic if k.startswith('NRD/')) or 'no LICENSE beside NRD.dll')
    print(f'note NRD {"included: " + str(nrd) if nrd else "is absent (no " + str(a.nrd_dir / "win/NRD.dll") + "): the package falls back to the simple real-time filter"}')
    oidn3 = sorted((a.oidn3_dir / 'win').glob('OpenImageDenoise3*.dll'))  # denoiser of Preview Animation, loaded at run time; without it the library uses NRD
    if oidn3:
        (stage / 'lib/oidn3').mkdir(); [shutil.copy2(p, stage / 'lib/oidn3') for p in (*oidn3, a.oidn3_dir / 'win/oidn3_game_c5d.tza', a.oidn3_dir / 'win/oidn3_film_spp.tza', a.oidn3_dir / 'win/ignis.bin')]; lic |= {f'OpenImageDenoise3/{p.name}': p for p in a.oidn3_dir.glob('*.txt')}
        check('Open Image Denoise 3: three libraries, the networks of the 3D view and of animations and their licences', len(oidn3) == 3 and (stage / 'lib/oidn3/oidn3_game_c5d.tza').stat().st_size == 1462881 and (stage / 'lib/oidn3/oidn3_film_spp.tza').stat().st_size == 1825481 and (stage / 'lib/oidn3/ignis.bin').stat().st_size == 7179280 and sum(k.startswith('OpenImageDenoise3/') for k in lic) == 5, ', '.join(p.name for p in oidn3))
    print(f'note Open Image Denoise 3 {"included" if oidn3 else "is absent (tools/oidn3/win)"}')
    windows_extension(stage, ext_zip, lic)
    root = unpack(a.zip, WORK / 'base'); libs = sorted((stage / 'lib').rglob('*.dll')); check_imports(libs, root); scan_python(stage)

    # let the Windows build write its own preferences and startup file, so that they hold Windows defaults
    wine = Wine(); shutil.copytree(stage, root / SHORT / 'extensions/system/tambora'); (root / 'portable').mkdir(); c, log = wine.blender(root, CONFIGURE)
    cfg = root / 'portable/config'; files = [cfg / 'userpref.blend', cfg / 'startup.blend']
    check('preferences and startup file written', not c['errors'] and all(f.is_file() for f in files), c['errors'] or c['files']); check('no path of this machine in the preferences', not any('workspace' in v or v.startswith('/') and not v.startswith('//') for v in c['strings'].values()), c['strings'].get('font_directory'))

    tmp = WORK / 'out.zip'; shutil.copyfile(a.zip, tmp)
    with zipfile.ZipFile(tmp, 'a', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        have = set(z.namelist()); add = {f'{EXT}/{p.relative_to(stage).as_posix()}': p for p in sorted(stage.rglob('*')) if p.is_file()} | {f'{TOP}/portable/config/{f.name}': f for f in files} | {f'{TOP}/tambora-licenses/{n}': p for n, p in lic.items()}
        if have & set(add): raise SystemExit(f'the Blender zip already has {have & set(add)}')
        for n, p in add.items(): z.write(p, n)
        for n, p in SPEED_TEST.items(): z.writestr(f'{TOP}/{n}', p.read_text('utf-8').replace('\n', '\r\n') if n.endswith('.bat') else p.read_text('utf-8'))  # cmd.exe needs CRLF
        z.write(ext_zip, EXT_ZIP); size = sum(i.file_size for i in z.infolist()) / 1e9 + .1  # + the portable folder that grows while it runs
        guide = install_guide.text(sha, size, EXT_ZIP); z.writestr('INSTALL.txt', guide.replace('\n', '\r\n'))  # CRLF: Notepad
        bad = install_guide.check(guide, z.namelist(), lambda n: z.read(n).decode('utf-8', 'replace')); check('INSTALL.txt names only files and menus that exist', not bad, '; '.join(bad) or f'{len(guide.splitlines())} lines')
    shutil.rmtree(WORK / 'base')

    # what the user gets: a new folder with spaces and umlauts, nothing set up
    root = unpack(tmp, WORK / 'Jörg Müller/My Programs (test)'); exr, png = WORK / 'render.exr', WORK / 'window.png'; exr.unlink(missing_ok=True); png.unlink(missing_ok=True); r, log = wine.blender(root, CHECK, f'Z:{exr}'); win = 'Z:' + str(root).replace('/', '\\')
    check('extension enabled, engine registered, Tambora is the default engine', r['enabled'] and 'TAMBORA' in r['engines'] and r['engine'] == 'TAMBORA', f'{r["engine"]}, {r["folder"].removeprefix(win)}')
    check('add-on compiles with the Python of the package', not r['bad'] and r['compiled'] > 10, r['bad'] or f'{r["compiled"]} files, Python {r["python"].split()[0]}')
    path = pathlib.PureWindowsPath
    check_install(r, path(win) / SHORT / 'extensions/system/tambora')
    check('portable settings folder', path(r['config']) == path(win) / 'portable/config', r['config'])
    check('cache falls back when the config folder is blocked', path(r['fallback']) in map(path, r['allowed_fallbacks']), r['fallback'])
    if 'device' in r:
        check('shader cache files written under the portable config folder', r['shader_bins'] > 0, r['shader_bins'])
        check('compiled materials made by tambora.dll', r['shader_spv'] > 0, f"{r['shader_spv']} .spv files")
        (WORK / 'native.exr').unlink(missing_ok=True); n = run('timeout', 1500, os.environ.get('BLENDER', 'blender'), '-b', '--factory-startup', '--python-expr', NATIVE, '--', exr, WORK / 'native.exr', env=os.environ | {'TAMBORA_LIB': str(ROOT / 'build/tambora.so'), 'TAMBORA_COMPILED_MATERIALS': 'wait', 'TAMBORA_MATGEN_MIN': '0'}).stdout
        m = re.search(r'DIFF (\S+) (\S+)', n); check('tambora.dll renders the same image as the Linux library', m and float(m[1]) < 1e-3 and float(m[2]) > 0.05, f'largest difference {m[1]}, {r["device"]}' if m else n[-800:])
        d = re.search(r'denoiser: (Open Image Denoise .*)', log); check('denoising works with the copy of Open Image Denoise in Blender' if not oidn else 'denoising works', d and 'is not denoised' not in log, d[1] if d else 'the library never opened it')
        sp = wine.speed_test(root); times = [l for l in sp.splitlines() if 'single renders' in l]; check('the speed test runs', len(times) == 5 and 'failed' not in sp and 'error' not in sp.lower(), '; '.join(' '.join(l.split()[:4]) for l in times) if len(times) == 5 else sp[-900:])
        if (stage / 'lib/oidn3').is_dir(): an, _ = wine.blender(root, ANIMATION, f'Z:{WORK}/film/f_'); check('an Ultra Speed animation of the startup scene is denoised over time', an['samples'] == [32, 8, 8], an)
        w, wlog = wine.blender(root, WINDOW, f'Z:{png}', window=True); check('window opens with Tambora in the viewport', w['engine'] == 'TAMBORA' and min(w['size']) > 900 and max(w['centre']) > 0.15 and 'Traceback' not in wlog, f'{w["size"]}, see {png}')
        vulkan = f'Rendering and the viewport worked there with a real Vulkan device ({r["device"]}, Linux driver).'
    else: vulkan = f'No GPU code has run in this build: Wine offered no Vulkan device ("{r["create"][1]}").'; check('library reports a missing GPU instead of crashing', r['create'][0], vulkan)
    if nrd: check('NRD loads', r['nrd'] is True, r['nrd'])
    if oidn3: check('Open Image Denoise 3 loads' + (' and tambora.dll starts it on the card' if 'device' in r else ''), r['oidn3'] is True and r.get('oidn3_runs', 1) > 0, f"{r['oidn3']}, {r.get('oidn3_runs')} (2: with cooperative matrices)")
    stock = unpack(a.zip, WORK / 'stock'); users = WORK / 'prefix/drive_c/users'; shutil.copyfile(ext_zip, WORK / EXT_ZIP)
    for u in users.glob('*/AppData/Roaming/Blender Foundation'): shutil.rmtree(u)  # the stock Blender keeps its settings there
    i, ilog = wine.blender(stock, FROM_DISK, f'Z:{WORK / EXT_ZIP}'); check('an unchanged Blender installs tambora-extension.zip from disk', i.get('done') == ['FINISHED'] and 'TAMBORA' in i['engines'] and i['enabled'], i.get('error') or i)
    if i.get('enabled'): check_install(i)
    for u in users.glob('*/AppData/Roaming/Blender Foundation'): shutil.rmtree(u)
    shutil.rmtree(WORK / 'stock')
    if oidn: check('Open Image Denoise loads', isinstance(r['oidn'], int) and r['oidn'] >= 20000, r['oidn'])
    check('no Python error at start', 'Traceback' not in log, log[log.find('Traceback'):][:600] if 'Traceback' in log else '')
    shutil.rmtree(WORK / 'Jörg Müller')
    if not all(ok for _, ok, _ in checks): tmp.unlink(); raise SystemExit('package rejected')
    text = notes(name, commit, oidn, nrd, oidn3, sha, vulkan)
    with zipfile.ZipFile(tmp, 'a', zipfile.ZIP_DEFLATED) as z: z.writestr(f'{TOP}/TAMBORA.md', text)
    with zipfile.ZipFile(tmp) as z: broken = z.testzip()
    if broken: raise SystemExit(f'damaged entry {broken}')
    out = DIST / f'{name}.zip'; os.replace(tmp, out); (DIST / 'INSTALL.md').write_text(guide, 'utf-8'); out.with_suffix('.md').write_text(text + f'\nPackage: {out.stat().st_size} bytes, SHA-256 {sha256(out)}\n', 'utf-8')
    for p in sorted(DIST.glob('Tambora-Blender-*.zip'), key=lambda p: p.stat().st_mtime, reverse=True)[a.keep:]: p.unlink(); p.with_suffix('.md').unlink(missing_ok=True)
    print(out)


def run_exclusive():
    # The Windows driver cannot coordinate with Linux flock. Keep both renders
    # under one reservation. A parent with a reservation sets the variable to
    # the empty string so the native child never blocks waiting on its parent.
    lock = os.environ.get('TAMBORA_SUBMIT_LOCK', '/tmp/tambora_gpu.lock')
    if not lock:
        return main()
    import fcntl
    with open(lock + '.gate', 'a') as gate, open(lock, 'a') as gpu:
        for f in (gate, gpu):
            fcntl.flock(f, fcntl.LOCK_EX)
        os.environ['TAMBORA_SUBMIT_LOCK'] = ''
        try:
            return main()
        finally:
            os.environ['TAMBORA_SUBMIT_LOCK'] = lock


if __name__ == '__main__': run_exclusive()
