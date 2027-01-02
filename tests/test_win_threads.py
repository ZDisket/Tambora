"""Threads that used the Windows library and end must leave the heap whole (issue 8). Builds a small program with MinGW and runs it under Wine, whose heap checks report every block
that is freed and is none. No GPU. `test_win_threads.py [tambora.dll]`; TAMBORA_WINE: a Wine prefix to use, else one is made for the test. Without MinGW, Wine or the library: skipped, and it says so."""
import os, pathlib, shutil, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]; DLL = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'build-win/tambora.dll').resolve(); CC = 'x86_64-w64-mingw32-gcc-posix'
SOURCE = r'''
#include <windows.h>
#include <process.h>
#include <stdio.h>
typedef int (*Call)(void*, void*); typedef int (*Key)(void*, void*, void*, void*, void*, unsigned, void*, void*); typedef const char* (*Text)(void);
static Call create; static Key key; static Text text;
static unsigned __stdcall run(void* a) { int r = create(0, 0), k = key(0, 0, 0, 0, 0, 0, 0, 0); fprintf(stderr, "refused %d %d: %s\n", r, k, text()); fflush(stderr); return 0; }
int main(int c, char** v) {
    HMODULE m = LoadLibraryA(v[1]); if (!m) { fprintf(stderr, "not loaded: %lu\n", GetLastError()); return 2; }
    create = (Call)GetProcAddress(m, "tbCreate"); key = (Key)GetProcAddress(m, "tbNodeTreeKey"); text = (Text)GetProcAddress(m, "tbLastError"); if (!create || !key || !text) return 3;
    for (int i = 0; i < 8; i++) { HANDLE t = (HANDLE)_beginthreadex(0, 0, run, 0, 0, 0); WaitForSingleObject(t, INFINITE); CloseHandle(t); fprintf(stderr, "joined %d\n", i); }
    fprintf(stderr, "heap %s\n", HeapValidate(GetProcessHeap(), 0, 0) ? "whole" : "damaged"); return 0;
}'''
missing = [n for n, ok in ((CC, shutil.which(CC)), ('wine', shutil.which('wine')), (str(DLL), DLL.is_file())) if not ok]
if missing: print('SKIP Windows threads: no', ', '.join(missing)); sys.exit(0)
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d); (d / 'a.c').write_text(SOURCE); subprocess.run([CC, '-O2', d / 'a.c', '-o', d / 'a.exe'], check=True)
    env = {**os.environ, 'WINEPREFIX': os.environ.get('TAMBORA_WINE') or str(d / 'prefix'), 'WINEARCH': 'win64', 'WINEDEBUG': '-all,warn+heap', 'WINEDLLOVERRIDES': 'mscoree,mshtml='}
    p = subprocess.run(['wine', d / 'a.exe', f'Z:{DLL}'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=300); subprocess.run(['wineserver', '-w'], env=env, timeout=60)
bad = [l for l in p.stdout.splitlines() if 'warn:heap' in l]; fails = 0
for name, ok, info in (('eight threads used the library and ended', p.returncode == 0 and p.stdout.count('refused') == p.stdout.count('joined') == 8 and 'heap whole' in p.stdout, p.stdout[-400:]), ('none of them freed memory that was not its own', p.returncode == 0 and not bad, f'{len(bad)} complaints; {bad[0] if bad else ""}')):
    print('PASS' if ok else 'FAIL', name, '' if ok else info); fails += not ok
sys.exit(bool(fails))
