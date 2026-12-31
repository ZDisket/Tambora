"""No GPU: every shader variant, compiled as in the build. Textures and images are taken from big tables; where the number of the entry can differ between neighbouring pixels, it needs nonuniformEXT.
NVIDIA cards forgive a missing mark, AMD and Intel then use the entry of one pixel for all in its group. A number counts as the same for all if it comes from constants, push constants, or a place in
memory whose address does (frame constants, settings)."""
import os, pathlib, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; S = R / 'shaders'; T = pathlib.Path(os.environ.get('GLSLC') or R.parent / 'tools/sdk/1.4.370.0/x86_64/bin/glslc').parent

FIXED = {'lib/fsr3_callbacks.glsl': 'vec4 fsrSample(uint k', 'passes/fsr3.comp': 'for (uint k = 0u; k < 2u; k++) { imageStore'}  # numbers of loops that run alike in every pixel


def variants():
    for p in sorted([*S.glob('*.*'), *S.glob('passes/*.*')]):
        stage = {'.comp': 'compute', '.vert': 'vertex', '.frag': 'fragment'}.get(p.suffix)
        if not stage: continue
        base = [f'-fshader-stage={stage}', f'-I{S}', *([f'-I{R}/third_party/ffx_fsr3'] if p.name == 'fsr3.comp' else []), str(p)]; yield p.name, base
        for m in re.finditer(r'^// VARIANT (\w+)\s+(.*)$', p.read_text(), re.M): yield f'{p.name}:{m[1]}', base + m[2].split()


def unmarked(text):
    """-> places of accesses whose number may vary and is not marked"""
    D, where, marked, files, loaded, at = {}, {}, set(), {}, {}, ('?', 0)
    for l in text.splitlines():
        p = l.split()
        if not p: continue
        if p[0] == 'OpDecorate' and p[2] == 'NonUniform': marked.add(p[1])
        elif p[0] == 'OpLine': at = (files.get(p[1], '?'), int(p[2]))
        elif len(p) > 2 and p[1] == '=':
            if p[2] == 'OpString': files[p[0]] = l.split('"')[1].split('/shaders/')[-1] if '"' in l else '?'; continue
            D[p[0]] = p; where[p[0]] = at
            if p[2] == 'OpLoad': loaded.setdefault(p[4], []).append(p[0])
    chain = ('OpAccessChain', 'OpInBoundsAccessChain'); known = {}
    def place(x): p = D[x]; return all(same(a) for a in p[5:]) and place(p[4]) if p[2] in chain else p[2] == 'OpVariable' and p[4] in ('PushConstant', 'Uniform') or p[2] in ('OpConvertUToPtr', 'OpBitcast', 'OpLoad', 'OpCopyLogical') and same(x)
    def same(x):
        if x in known: return known[x]
        known[x] = False; p = D.get(x); op = p[2] if p else ''  # a loop back to itself: may vary
        if not p or op.startswith(('OpConstant', 'OpSpecConstant', 'OpType')): r = True
        elif op == 'OpLoad': r = place(p[4])
        elif op in ('OpPhi', 'OpVariable', 'OpUndef') or 'RayQuery' in op or 'Atomic' in op or 'GroupNonUniform' in op or 'Image' in op: r = False
        elif op in chain: r = place(x)
        else: r = all(same(a) for a in p[4:] if a.startswith('%'))
        known[x] = r; return r
    arrays = {k for k, p in D.items() if p[2] in ('OpTypeRuntimeArray', 'OpTypeArray')}; tables = {k for k, p in D.items() if p[2] == 'OpVariable' and p[4] == 'UniformConstant' and D[p[3]][4] in arrays}
    return {where[k] for k, p in D.items() if p[2] in chain and p[4] in tables and not same(p[5]) and k not in marked and not (loaded.get(k) and all(q in marked for q in loaded[k]))}, len(tables)


def check(v):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([str(T / 'glslc'), '-O', '-g', '--target-env=vulkan1.3', *v[1], '-o', d + '/a.spv'], capture_output=True, text=True)
        if r.returncode: return v[0], None, r.stderr[-300:]
        return v[0], *unmarked(subprocess.run([str(T / 'spirv-dis'), '--raw-id', '--no-indent', d + '/a.spv'], capture_output=True, text=True, check=True).stdout)


if __name__ == '__main__':
    sys.setrecursionlimit(100000); V = list(variants()); places, broken, tables = {}, [], 0
    bad, n = unmarked('%1 = OpTypeInt 32 0\n%2 = OpTypeRuntimeArray %1\n%3 = OpTypePointer UniformConstant %2\n%4 = OpVariable %3 UniformConstant\n%5 = OpPhi %1 %6 %7\n%8 = OpAccessChain %1 %4 %5\n%9 = OpLoad %1 %8'); ok = len(bad) == 1 and n == 1
    print('PASS' if ok else 'FAIL', 'the check finds a missing mark')
    with ThreadPoolExecutor(12) as ex:
        for name, bad, n in ex.map(check, V):
            if bad is None: broken.append(f'{name}: {n}'); continue
            tables += n
            for b in bad:
                if b[0] in FIXED and FIXED[b[0]] in (S / b[0]).read_text().splitlines()[b[1] - 1]: continue
                places.setdefault(b, []).append(name)
    for (f, l), names in sorted(places.items()): print(f'FAIL {f}:{l} takes a table entry that may differ between pixels, without nonuniformEXT ({len(names)} shaders, {names[0]})')
    for b in broken: print('FAIL does not compile:', b)
    print('PASS' if not places and not broken else 'FAIL', f'{len(V)} shaders, {tables} tables'); sys.exit(bool(places or broken or not ok))
