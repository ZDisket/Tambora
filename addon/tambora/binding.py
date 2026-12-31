"""ctypes binding generated at import time from tambora.h, so the Python side cannot drift from the C side."""
import ctypes as C, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
_T = {'uint32_t': C.c_uint32, 'int32_t': C.c_int32, 'uint64_t': C.c_uint64, 'float': C.c_float, 'double': C.c_double, 'char': C.c_char, 'void': None}

def _find(name):
    for p in (os.path.join(HERE, name), os.path.join(HERE, '..', '..', 'include', name)):
        if os.path.isfile(p): return p
    raise FileNotFoundError(name)

def _parse(src):
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.S); structs = {}
    for body, name in re.findall(r'typedef struct\s*\{(.*?)\}\s*(\w+);', src, flags=re.S):
        fields = []
        for decl in filter(None, (d.strip() for d in body.split(';'))):
            m = re.match(r'(const\s+)?(\w+)\s*(\*?)\s*(.*)$', decl, flags=re.S); base, ptr = m.group(2), m.group(3)
            for part in (p.strip() for p in m.group(4).split(',')):
                q = ptr or part.startswith('*'); part = part.lstrip('* ').strip()
                a = re.match(r'(\w+)(?:\[(\d+)\])?$', part)
                t = structs.get(base) or _T[base]
                if q: t = C.c_char_p if base == 'char' else C.c_void_p  # arrays are passed as raw addresses
                elif a.group(2): t = t * int(a.group(2))
                fields.append((a.group(1), t))
        structs[name] = type(name, (C.Structure,), {'_fields_': fields})
    enums = {}
    for body in re.findall(r'\benum\s*\{(.*?)\}', src, flags=re.S):
        v = 0
        for e in (x.strip() for x in body.split(',') if x.strip()):
            if '=' in e: e, n = (x.strip() for x in e.split('=')); v = int(n, 0)
            enums[e] = v; v += 1
    funcs = re.findall(r'TB_EXPORT\s+(\w+)\s*(?:const\s*)?(\*?)\s*(tb\w+)\s*\(', src)
    return structs, enums, [f[2] for f in funcs] + re.findall(r'TB_EXPORT\s+const char\*\s+(tb\w+)', src)

_SRC = open(_find('tambora.h'), encoding='utf-8').read()
structs, enums, functions = _parse(_SRC)
API_VERSION = int(re.search(r'TB_API_VERSION\s+(\d+)', _SRC).group(1))
globals().update(structs); globals().update(enums)

class TamboraError(RuntimeError):
    def __init__(self, code, msg): super().__init__(msg); self.code = code

_lib = None
def library_path():
    name = {'win32': 'tambora.dll', 'darwin': 'tambora.dylib'}.get(sys.platform, 'tambora.so')
    env = os.environ.get('TAMBORA_LIB')
    for p in filter(None, (env, os.path.join(HERE, 'lib', name), os.path.join(HERE, '..', '..', 'build', name))):
        if os.path.isfile(p): return os.path.abspath(p)
    raise FileNotFoundError(f'{name} not found; the add-on package is incomplete')

def lib():
    global _lib
    if _lib is None and os.environ.get('TAMBORA_LIB') == 'fake':
        from . import fake_lib
        _lib = fake_lib._install()
    elif _lib is None:
        _lib = C.CDLL(library_path())
        _lib.tbLastError.restype = C.c_char_p; _lib.tbDestroy.restype = None
    return _lib

def make(name, **kw):
    """Descriptor with structSize filled in."""
    s = structs[name]()
    if hasattr(s, 'structSize'): s.structSize = C.sizeof(s)
    for k, v in kw.items(): setattr(s, k, v)
    return s

def call(fn, *args):
    f = getattr(lib(), fn, None)
    if f is None: raise TamboraError(5, f'the installed engine library does not provide {fn}; reinstall the add-on')
    f.restype = C.c_int32
    r = f(*args)
    if r: raise TamboraError(r, lib().tbLastError().decode('utf-8', 'replace'))
