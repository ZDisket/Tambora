"""Builds the Blender extension: python tools/package.py [--out FILE.zip] [--lib tambora.so ...] [--blender PATH] [--oidn FOLDER ...]

Collects the add-on, the two headers it parses (tambora.h, vm_ops.h) and the native libraries into one folder and lets Blender validate and zip it.
--oidn adds Open Image Denoise (unpacked official release folders, Linux and/or Windows) as lib/oidn/lib (the Linux files find each other through $ORIGIN/../lib). Without it the library uses the copy that ships with Blender.
--oidn3 adds the Vulkan port of Open Image Denoise 3 (a folder with linux/ and/or win/ and the licence texts) as lib/oidn3. --nrd adds NRD (a folder with linux/ and/or win/) beside the library. The manifest names only the systems whose library is inside."""
import argparse, os, pathlib, shutil, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADERS = ('include/tambora.h', 'shaders/shared/vm_ops.h')
SKIP = shutil.ignore_patterns('__pycache__', '*.pyc', 'fake_lib.py', 'lib')


OIDN = ('libOpenImageDenoise.so.2', 'libOpenImageDenoise_core.so.*', 'libOpenImageDenoise_device_c*.so.*', 'libOpenImageDenoise_device_hip.so.*', 'libtbb.so.12',
        'OpenImageDenoise.dll', 'OpenImageDenoise_core.dll', 'OpenImageDenoise_device_c*.dll', 'OpenImageDenoise_device_hip.dll', 'tbb12.dll')


def add_oidn(folder, to):
    """CPU, NVIDIA and AMD parts; Intel GPUs would need 30 MB more and use the CPU instead. Links become files: a zip has none."""
    folder = pathlib.Path(folder); to.mkdir(parents=True, exist_ok=True); found = [f for d in ('lib', 'bin') for p in OIDN for f in (folder / d).glob(p)]
    if not any(f.name.startswith(('libOpenImageDenoise.so', 'OpenImageDenoise.dll')) for f in found): raise SystemExit(f'{folder}: no Open Image Denoise release here')
    for f in found: shutil.copy2(f, to / f.name)
    for f in (folder / 'doc').glob('*'):
        if 'LICENSE' in f.name.upper() or 'third-party' in f.name.lower(): shutil.copy2(f, to / f.name)


def add_oidn3(folder, stage, libs):
    folder = pathlib.Path(folder); to = stage / 'lib/oidn3'; to.mkdir()
    for l in libs:
        d = folder / ('win' if pathlib.Path(l).suffix == '.dll' else 'linux'); found = [*d.glob('*OpenImageDenoise3*'), *d.glob('oidn3_game_c5d.tza'), *d.glob('oidn3_film_spp.tza'), *d.glob('ignis.bin')]
        if len(found) < 6: raise SystemExit(f'{d}: three libraries, oidn3_game_c5d.tza, oidn3_film_spp.tza and ignis.bin expected')
        for f in found: shutil.copy2(f, to / f.name)
    (stage / 'licenses/OpenImageDenoise3').mkdir(parents=True)
    for f in folder.glob('*.txt'): shutil.copy2(f, stage / 'licenses/OpenImageDenoise3')


def add_nrd(folder, stage, libs):
    for l in libs:
        d = pathlib.Path(folder) / ('win' if pathlib.Path(l).suffix == '.dll' else 'linux'); [shutil.copy2(d / n, stage / 'lib') for n in (('NRD.dll', 'NRD-noquads.dll') if d.name == 'win' else ('libNRD.so', 'libNRD-noquads.so'))]; (stage / 'licenses/NRD').mkdir(parents=True, exist_ok=True); shutil.copy2(d / 'LICENSE.txt', stage / 'licenses/NRD')


def add_licences(stage):
    """Texts of what is built into the library: compiler for materials, FSR, and the list of all parts"""
    to = stage / 'licenses'; (to / 'FidelityFX-FSR3').mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / 'docs/THIRD_PARTY.md', to); shutil.copy2(ROOT / 'third_party/ffx_fsr3/LICENSE.txt', to / 'FidelityFX-FSR3')
    for r in ('glslang', 'SPIRV-Tools', 'SPIRV-Headers'):
        for f in (*(ROOT.parent / 'tools/shadercomp' / r).glob('LICENSE*'), *(ROOT.parent / 'tools/shadercomp' / r).glob('LICENSES/*')):
            if f.is_file(): t = to / r / f.relative_to(ROOT.parent / 'tools/shadercomp' / r); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)


def build(out, libs, blender, work=ROOT / '.cache/package', oidn=(), oidn3=None, nrd=None):
    stage = work / 'tambora'; shutil.rmtree(work, ignore_errors=True); shutil.copytree(ROOT / 'addon/tambora', stage, ignore=SKIP); (stage / 'lib').mkdir()
    for h in HEADERS: shutil.copy2(ROOT / h, stage)
    shutil.copy2(ROOT / 'LICENSE', stage)
    for l in libs:
        if pathlib.Path(l).name not in ('tambora.so', 'tambora.dll'): raise SystemExit(f'{l}: a library must be named tambora.so or tambora.dll')
        shutil.copy2(l, stage / 'lib')
    for o in oidn: add_oidn(o, stage / 'lib/oidn/lib')
    if oidn3: add_oidn3(oidn3, stage, libs)
    if nrd: add_nrd(nrd, stage, libs)
    add_licences(stage)
    if libs:
        m = stage / 'blender_manifest.toml'; t = m.read_text(); have = {pathlib.Path(l).suffix for l in libs}; line = 'platforms = ["linux-x64", "windows-x64"]'
        if line not in t: raise SystemExit('blender_manifest.toml: line with the platforms not found')
        m.write_text(t.replace(line, f"platforms = [{', '.join(n for e, n in (('.so', chr(34) + 'linux-x64' + chr(34)), ('.dll', chr(34) + 'windows-x64' + chr(34))) if e in have)}]"))
    out = pathlib.Path(out).resolve(); out.parent.mkdir(parents=True, exist_ok=True); out.unlink(missing_ok=True)
    r = subprocess.run([blender, '--factory-startup', '--command', 'extension', 'build', '--source-dir', str(stage), '--output-filepath', str(out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode or not out.is_file(): raise SystemExit('extension build failed:\n' + r.stdout)
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--out', default=str(ROOT / 'dist/tambora.zip')); a.add_argument('--lib', nargs='*'); a.add_argument('--oidn', nargs='*', default=[]); a.add_argument('--oidn3'); a.add_argument('--nrd'); a.add_argument('--blender', default=os.environ.get('BLENDER', 'blender')); a = a.parse_args()
    libs = a.lib if a.lib is not None else [str(p) for p in (ROOT / 'build/tambora.so', ROOT / 'build-win/tambora.dll') if p.is_file()]
    if not libs: print('warning: no library found; the package will not render', file=sys.stderr)
    print(build(a.out, libs, a.blender, oidn=a.oidn, oidn3=a.oidn3, nrd=a.nrd))
