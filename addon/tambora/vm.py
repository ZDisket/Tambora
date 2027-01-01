"""Compiles Blender shader node trees (materials, worlds, lights) to the bytecode of shaders/lib/vm.glsl.

    prog = compile_material(material, image_slot=None) ; compile_world(world) ; compile_light(light)

The result is a Program: `code` (uint32 words, jumps and tables relative, so it can be placed anywhere), entry points pcSurface / pcAlpha / pcVolume /
pcDisplace (word offsets into code or None), `flags` (MAT_*), maxLobes, ior, registers, families, and what the exporter has to supply: images, objects,
attributes. Encoding and contract: docs/VM.md. Opcode numbers and word counts are parsed from shaders/shared/vm_ops.h.

How it works: every node output becomes a value (a constant or a reference to result registers of one instruction). Instructions are hashed, so equal
subexpressions exist once. Closures form a tree of regions, one per Mix Shader branch; an instruction is placed in the innermost region that contains
all its users and regions are skipped with OP_JZERO when their weight is zero. Semantics follow Blender 5.3.1 Cycles (intern/cycles/scene/shader_nodes.cpp,
blender/shader.cpp, Apache-2.0, see docs/THIRD_PARTY.md)."""
import math, os, re, struct, sys
import numpy as np
try: from . import vm_tables as T
except ImportError: import vm_tables as T

HERE = os.path.dirname(os.path.abspath(__file__))
NONE = 0xffffffff
MAT_HAS_ALPHA, MAT_EMISSIVE, MAT_HAS_VOLUME, MAT_REFRACTS, MAT_SSS, MAT_NO_LIGHT_SAMPLING, MAT_HOMOGENEOUS_VOLUME, MAT_CULL_BACK, MAT_SPATIAL_EMISSION, MAT_OPAQUE_SHADOW, MAT_THIN, MAT_VOLUME_ONLY, MAT_VOLUME_NO_EXTINCTION, MAT_VOLUME_CAMERA_ONLY, MAT_EMISSION_FIXED = (1 << i for i in range(15))
VF = dict(NOISE=1, VORONOI=2, PATTERN=4, GABOR=8, IMAGE=16, HAIR=32, VOLUME=64, CLOSURES=128, SKY=256, COLOR=512, RARE=1024, RAYS=2048, PRINCIPLED=4096, BUMP=8192)
# flags an image resolver may return
IMG_SRGB, IMG_PREMUL, IMG_OPAQUE = 1, 2, 4  # decode sRGB in the shader ; texture holds premultiplied alpha ; alpha is 1 everywhere

MATH_OPS = ('ADD SUBTRACT MULTIPLY DIVIDE POWER LOGARITHM SQRT INVERSE_SQRT ABSOLUTE RADIANS DEGREES MINIMUM MAXIMUM LESS_THAN GREATER_THAN ROUND FLOOR CEIL FRACT MODULO FLOORED_MODULO TRUNC SNAP WRAP PINGPONG SINE COSINE '
            'TANGENT SINH COSH TANH ARCSINE ARCCOSINE ARCTANGENT ARCTAN2 SIGN EXPONENT COMPARE MULTIPLY_ADD SMOOTH_MIN SMOOTH_MAX').split()
BOOL_OPS = 'AND OR NOT NAND NOR XNOR XOR IMPLY NIMPLY'.split()  # 64 + index
INT_OPS = 'ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD ABSOLUTE NEGATE POWER MINIMUM MAXIMUM SIGN DIVIDE_FLOOR DIVIDE_CEIL DIVIDE_ROUND MODULO FLOORED_MODULO GCD LCM'.split()
VMATH_OPS = ('ADD SUBTRACT MULTIPLY DIVIDE CROSS_PRODUCT PROJECT REFLECT DOT_PRODUCT DISTANCE LENGTH SCALE NORMALIZE SNAP FLOOR CEIL MODULO FRACTION ABSOLUTE MINIMUM MAXIMUM WRAP SINE COSINE TANGENT REFRACT FACEFORWARD '
             'MULTIPLY_ADD POWER SIGN ROUND').split()
VMATH_SCALAR = {'DOT_PRODUCT', 'DISTANCE', 'LENGTH'}
MIX_OPS = 'MIX ADD MULTIPLY SUBTRACT SCREEN DIVIDE DIFFERENCE DARKEN LIGHTEN OVERLAY DODGE BURN HUE SATURATION VALUE COLOR SOFT_LIGHT LINEAR_LIGHT EXCLUSION'.split()
NOISE_TYPES = 'MULTIFRACTAL FBM HYBRID_MULTIFRACTAL RIDGED_MULTIFRACTAL HETERO_TERRAIN'.split()
VORONOI_FEATURES = 'F1 F2 SMOOTH_F1 DISTANCE_TO_EDGE N_SPHERE_RADIUS'.split()
VORONOI_METRICS = 'EUCLIDEAN MANHATTAN CHEBYCHEV MINKOWSKI'.split()
GRADIENTS = 'LINEAR QUADRATIC EASING DIAGONAL RADIAL QUADRATIC_SPHERE SPHERICAL'.split()
MAPPINGS = 'POINT TEXTURE VECTOR NORMAL'.split()
RANGES = 'LINEAR STEPPED SMOOTHSTEP SMOOTHERSTEP'.split()
LIGHTPATH = ['Is Camera Ray', 'Is Shadow Ray', 'Is Diffuse Ray', 'Is Glossy Ray', 'Is Singular Ray', 'Is Reflection Ray', 'Is Transmission Ray', 'Is Volume Scatter Ray', 'Ray Length', 'Ray Depth', 'Diffuse Depth', 'Glossy Depth', 'Transparent Depth', 'Transmission Depth', 'Portal Depth']
PHASES = 'HENYEY_GREENSTEIN FOURNIER_FORAND DRAINE RAYLEIGH MIE'.split()
SSS_METHODS = dict(BURLEY=0, RANDOM_WALK=1, RANDOM_WALK_SKIN=2, RANDOM_WALK_LEGACY=3)
DISTRIBUTIONS = dict(GGX=0, MULTI_GGX=1, BECKMANN=2, ASHIKHMIN_SHIRLEY=3)
PRINCIPLED = [('Base Color', 3), ('Metallic', 1), ('Roughness', 1), ('IOR', 1), ('Alpha', 1), ('Diffuse Roughness', 1), ('Subsurface Weight', 1), ('Subsurface Radius', 3), ('Subsurface Scale', 1), ('Subsurface IOR', 1), ('Subsurface Anisotropy', 1),
              ('Specular IOR Level', 1), ('Specular Tint', 3), ('Anisotropic', 1), ('Anisotropic Rotation', 1), ('Transmission Weight', 1), ('Transmission Dispersion Scale', 1), ('Transmission Dispersion Abbe Number', 1), ('Coat Weight', 1), ('Coat Roughness', 1),
              ('Coat IOR', 1), ('Coat Tint', 3), ('Sheen Weight', 1), ('Sheen Roughness', 1), ('Sheen Tint', 3), ('Emission Color', 3), ('Emission Strength', 1), ('Thin Film Thickness', 1), ('Thin Film IOR', 1), ('Normal', 3), ('Coat Normal', 3), ('Tangent', 3)]


class OpInfo:
    __slots__ = ('num', 'name', 'dst', 'args', 'imm', 'closure', 'owords', 'cwords', 'family')

def _parse_ops():
    for p in (os.path.join(HERE, 'vm_ops.h'), os.path.join(HERE, '..', '..', 'shaders', 'shared', 'vm_ops.h')):
        if os.path.isfile(p): break
    ops = {}
    with open(p, encoding='utf-8') as f: source = f.read()
    VF.update({name: int(num) for name, num in re.findall(r'const uint VF_(\w+)\s*=\s*(\d+)u;', source)})
    for name, num, dst, args, imm in re.findall(r'const uint OP_(\w+)\s*=\s*(\d+)u;\s*//\s*(\d+)\s*\|\s*([-\d ]+?)\s*\|\s*(\d+)', source):
        o = OpInfo(); o.num, o.name, o.dst, o.imm = int(num), name, int(dst), int(imm); o.args = [] if args.strip() == '-' else [int(a) for a in args.split()]
        o.closure = name.startswith('CL_'); o.owords = 10 if name == 'CL_PRINCIPLED' else (len(o.args) + 3) // 4; o.cwords = sum(o.args); o.family = 0; ops[name] = o
    fam = dict(TEX_NOISE='NOISE', TEX_WAVE='NOISE', TEX_VORONOI='VORONOI', TEX_MAGIC='PATTERN', TEX_BRICK='PATTERN', TEX_GABOR='GABOR', TEX_IMAGE='IMAGE', TEX_ENV='IMAGE', HAIRINFO='HAIR', CL_HAIR='HAIR', CL_HAIR_PRINCIPLED='HAIR', TEX_SKY='SKY', TEX_IES='SKY',
               CL_PRINCIPLED='PRINCIPLED', AO='RAYS', BEVEL='RAYS', RAYCAST='RAYS', NPR_SHADOW='RAYS', NPR_GI='RAYS', NPR_SSS='RAYS', NORMALMAP='BUMP', BUMP='BUMP', DISPLACE='BUMP', VOLATTR='VOLUME', CL_VOL_ABSORB='VOLUME', CL_VOL_SCATTER='VOLUME', CL_VOL_PRINCIPLED='VOLUME', CL_VOL_COEFF='VOLUME')
    for n in ('HSV', 'SEPCOL', 'COMBCOL', 'VROTATE', 'BLACKBODY'): fam[n] = 'COLOR'
    for n in ('IMATH', 'WAVELENGTH', 'SQUEEZE', 'FALLOFF', 'PARTICLE', 'POINTINFO', 'WIREFRAME', 'RADIALTILE'): fam[n] = 'RARE'
    for n in ('DIFFUSE', 'TRANSLUCENT', 'GLOSSY', 'METALLIC', 'GLASS', 'REFRACT', 'SHEEN', 'TOON', 'SSS'): fam['CL_' + n] = 'CLOSURES'
    for n, f in fam.items(): ops[n].family = VF[f]
    return ops, {name: int(num) for name, num in re.findall(r'const uint BF_(\w+)\s*=\s*(\d+)u;', source)}

OPS, BF = _parse_ops()
READS_NORMAL = {'GEOM', 'TEXCOORD', 'FRESNEL', 'LAYERWEIGHT', 'TANGENT', 'NORMALMAP', 'BUMP', 'TEX_IMAGE', 'HAIRINFO', 'AO', 'BEVEL', 'DISPLACE', 'RAYCAST', 'NPR_SHADOW', 'NPR_GI', 'NPR_SSS'}
# Emission made of these alone looks the same from everywhere, up to the filter size of a texture (modes: position, parametric ; generated, object, instancer)
FIXED_OPS = {'CONST1', 'CONST3', 'JZERO', 'MATH', 'VMATH', 'MIXRGB', 'MIX1', 'CLAMP', 'MAPRANGE', 'RGB2BW', 'HSV', 'GAMMA', 'BRIGHTCON', 'INVERT', 'SEPCOL', 'COMBCOL', 'COMB3', 'RAMP', 'CURVES', 'MAPPING', 'VROTATE', 'BLACKBODY', 'WAVELENGTH', 'SQUEEZE', 'MIX3', 'IMATH', 'MAPRANGE3',
             'ATTR', 'OBJINFO', 'PARTICLE', 'TEX_IMAGE', 'TEX_NOISE', 'TEX_VORONOI', 'TEX_WAVE', 'TEX_MAGIC', 'TEX_CHECKER', 'TEX_BRICK', 'TEX_GRADIENT', 'TEX_WHITENOISE', 'CL_EMISSION', 'CL_TRANSPARENT'}
FIXED_MODES = {'GEOM': {0, 5}, 'TEXCOORD': {0, 2, 7, 8}}
def _fixed(b): return all(i.op in FIXED_OPS or i.mode & 63 in FIXED_MODES.get(i.op, ()) for i in b.schedule() if isinstance(i, Ins))
SPATIAL = {'GEOM', 'ATTR', 'TEXCOORD', 'CAMERA', 'VOLATTR', 'WIREFRAME', 'AO', 'BEVEL', 'RAYCAST', 'NPR_SHADOW', 'NPR_GI', 'NPR_SSS', 'HAIRINFO', 'POINTINFO', 'TANGENT', 'NORMALMAP', 'BUMP'}


def fnv1a(s):
    h = 2166136261
    for b in s.encode('utf-8'): h = ((h ^ b) * 16777619) & 0xffffffff
    return h

def f2w(x):
    x = float(x)
    if x != x: x = 0.0
    try: return struct.unpack('<I', struct.pack('<f', x))[0]
    except OverflowError: return struct.unpack('<I', struct.pack('<f', math.copysign(3.4e38, x)))[0]


# ---------------------------------------------------------------------------------------------------------------------
# Constant folding. Scalar Python versions of shaders/lib/nodes/math.glsl; tests compare both with Cycles.
# ---------------------------------------------------------------------------------------------------------------------
EPS = 1.1920929e-7
def _div(a, b): return a / b if b else 0.0
def _pow(a, b):
    if b == 0: return 1.0
    if a == 0: return 0.0 if b > 0 else math.inf
    if a < 0 and b != math.floor(b): return 0.0
    return a ** b
def _floor(x): return float(math.floor(x)) if math.isfinite(x) else x
def _smin(a, b, k):
    if k == 0: return min(a, b)
    h = max(k - abs(a - b), 0) / k; return min(a, b) - h * h * h * k / 6
def _wrap(v, mx, mn): r = mx - mn; return v - r * _floor((v - mn) / r) if r else mn
def _pingpong(a, b): q = _div(a - b, b * 2); return abs((q - _floor(q)) * b * 2 - b) if b else 0.0
def _sgn(a): return (a > 0) - (a < 0) + 0.0

_MATH = dict(ADD=lambda a, b, c: a + b, SUBTRACT=lambda a, b, c: a - b, MULTIPLY=lambda a, b, c: a * b, DIVIDE=lambda a, b, c: _div(a, b), POWER=lambda a, b, c: _pow(a, b), LOGARITHM=lambda a, b, c: _div(math.log(a), math.log(b)) if a > 0 and b > 0 else 0.0,
    SQRT=lambda a, b, c: math.sqrt(max(a, 0)), INVERSE_SQRT=lambda a, b, c: 1 / math.sqrt(a) if a > 0 else 0.0, ABSOLUTE=lambda a, b, c: abs(a), RADIANS=lambda a, b, c: math.radians(a), DEGREES=lambda a, b, c: math.degrees(a), MINIMUM=lambda a, b, c: min(a, b),
    MAXIMUM=lambda a, b, c: max(a, b), LESS_THAN=lambda a, b, c: float(a < b), GREATER_THAN=lambda a, b, c: float(a > b), ROUND=lambda a, b, c: _floor(a + .5), FLOOR=lambda a, b, c: _floor(a), CEIL=lambda a, b, c: -_floor(-a), FRACT=lambda a, b, c: a - _floor(a),
    MODULO=lambda a, b, c: math.fmod(a, b) if b else 0.0, FLOORED_MODULO=lambda a, b, c: a - _floor(a / b) * b if b else 0.0, TRUNC=lambda a, b, c: float(math.trunc(a)), SNAP=lambda a, b, c: _floor(_div(a, b)) * b, WRAP=_wrap, PINGPONG=lambda a, b, c: _pingpong(a, b),
    SINE=lambda a, b, c: math.sin(a), COSINE=lambda a, b, c: math.cos(a), TANGENT=lambda a, b, c: math.tan(a), SINH=lambda a, b, c: math.sinh(a), COSH=lambda a, b, c: math.cosh(a), TANH=lambda a, b, c: math.tanh(a), ARCSINE=lambda a, b, c: math.asin(min(max(a, -1), 1)),
    ARCCOSINE=lambda a, b, c: math.acos(min(max(a, -1), 1)), ARCTANGENT=lambda a, b, c: math.atan(a), ARCTAN2=lambda a, b, c: math.atan2(a, b), SIGN=lambda a, b, c: _sgn(a), EXPONENT=lambda a, b, c: math.exp(a), COMPARE=lambda a, b, c: float(a == b or abs(a - b) <= max(c, EPS)),
    MULTIPLY_ADD=lambda a, b, c: a * b + c, SMOOTH_MIN=_smin, SMOOTH_MAX=lambda a, b, c: -_smin(-a, -b, c),
    AND=lambda a, b, c: float(a > 0 and b > 0), OR=lambda a, b, c: float(a > 0 or b > 0), NOT=lambda a, b, c: float(a <= 0), NAND=lambda a, b, c: float(not (a > 0 and b > 0)), NOR=lambda a, b, c: float(not (a > 0 or b > 0)), XNOR=lambda a, b, c: float((a > 0) == (b > 0)),
    XOR=lambda a, b, c: float((a > 0) != (b > 0)), IMPLY=lambda a, b, c: float(a <= 0 or b > 0), NIMPLY=lambda a, b, c: float(a > 0 and b <= 0))

def fold_math(op, a, b, c):
    try: r = _MATH[op](a, b, c)
    except (ValueError, OverflowError, ZeroDivisionError): r = 0.0 if op != 'EXPONENT' and op not in ('SINH', 'COSH', 'POWER') else 3.4e38
    return r if math.isfinite(r) else math.copysign(3.4e38, r) if r == r else 0.0

def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _nrm(a): l = math.sqrt(_dot(a, a)); return tuple(x / l for x in a) if l else tuple(a)
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def fold_vmath(op, a, b, c, s):
    e = {'ADD': 'ADD', 'SUBTRACT': 'SUBTRACT', 'MULTIPLY': 'MULTIPLY', 'DIVIDE': 'DIVIDE', 'SNAP': 'SNAP', 'FLOOR': 'FLOOR', 'CEIL': 'CEIL', 'MODULO': 'MODULO', 'FRACTION': 'FRACT', 'ABSOLUTE': 'ABSOLUTE', 'MINIMUM': 'MINIMUM', 'MAXIMUM': 'MAXIMUM', 'WRAP': 'WRAP',
         'SINE': 'SINE', 'COSINE': 'COSINE', 'TANGENT': 'TANGENT', 'MULTIPLY_ADD': 'MULTIPLY_ADD', 'POWER': 'POWER', 'SIGN': 'SIGN', 'ROUND': 'ROUND'}.get(op)
    if e: return tuple(fold_math(e, a[i], b[i], c[i]) for i in range(3))
    if op == 'CROSS_PRODUCT': return _cross(a, b)
    if op == 'PROJECT': l = _dot(b, b); return tuple(_dot(a, b) / l * x for x in b) if l else (0.0,) * 3
    if op == 'REFLECT': n = _nrm(b); d = 2 * _dot(a, n); return tuple(a[i] - d * n[i] for i in range(3))
    if op == 'DOT_PRODUCT': return (_dot(a, b),) * 3
    if op == 'DISTANCE': d = [a[i] - b[i] for i in range(3)]; return (math.sqrt(_dot(d, d)),) * 3
    if op == 'LENGTH': return (math.sqrt(_dot(a, a)),) * 3
    if op == 'SCALE': return tuple(x * s for x in a)
    if op == 'NORMALIZE': return _nrm(a)
    if op == 'REFRACT':
        n = _nrm(b); d = _dot(n, a); k = 1 - s * s * (1 - d * d); return (0.0,) * 3 if k < 0 else tuple(s * a[i] - (s * d + math.sqrt(k)) * n[i] for i in range(3))
    if op == 'FACEFORWARD': return tuple(a) if _dot(c, b) < 0 else tuple(-x for x in a)
    raise KeyError(op)

def rgb_to_hsv(c):
    mx, mn = max(c), min(c); d = mx - mn; s = d / mx if mx else 0.0
    if not s: return 0.0, 0.0, mx
    k = [(mx - x) / d for x in c]; h = k[2] - k[1] if c[0] == mx else 2 + k[0] - k[2] if c[1] == mx else 4 + k[1] - k[0]; h /= 6; return h + 1 if h < 0 else h, s, mx
def hsv_to_rgb(c):
    h, s, v = c
    if not s: return v, v, v
    h = 0.0 if h == 1 else h * 6; i = math.floor(h); f = h - i; p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f)); return {0: (v, t, p), 1: (q, v, p), 2: (p, v, t), 3: (p, q, v), 4: (t, p, v)}.get(i, (v, p, q))
def rgb_to_hsl(c):
    mx, mn = max(c), min(c); l = min(1.0, (mx + mn) / 2); d = mx - mn
    if not d: return 0.0, 0.0, l
    s = d / (2 - mx - mn) if l > .5 else d / (mx + mn); h = (c[1] - c[2]) / d + (6 if c[1] < c[2] else 0) if mx == c[0] else (c[2] - c[0]) / d + 2 if mx == c[1] else (c[0] - c[1]) / d + 4; return h / 6, s, l
def hsl_to_rgb(c):
    h, s, l = c; n = [min(max(x, 0), 1) for x in (abs(h * 6 - 3) - 1, 2 - abs(h * 6 - 2), 2 - abs(h * 6 - 4))]; k = (1 - abs(2 * l - 1)) * s; return tuple((x - .5) * k + l for x in n)

def fold_hsv(c, hue, sat, val, fac):
    h, s, v = rgb_to_hsv(c); h += hue + .5; r = hsv_to_rgb((h - math.floor(h), min(max(s * sat, 0.0), 1.0), v * val)); return tuple(max(fac * r[i] + (1 - fac) * c[i], 0.0) for i in range(3))

def fold_mix(op, t, a, b):
    m = 1 - t
    if op == 'HUE': h = rgb_to_hsv(b); k = rgb_to_hsv(a); return tuple(a) if not h[1] else tuple(m * x + t * y for x, y in zip(a, hsv_to_rgb((h[0], k[1], k[2]))))
    if op == 'SATURATION': k = rgb_to_hsv(a); return tuple(a) if not k[1] else hsv_to_rgb((k[0], m * k[1] + t * rgb_to_hsv(b)[1], k[2]))
    if op == 'VALUE': k = rgb_to_hsv(a); return hsv_to_rgb((k[0], k[1], m * k[2] + t * rgb_to_hsv(b)[2]))
    if op == 'COLOR': h = rgb_to_hsv(b); k = rgb_to_hsv(a); return tuple(a) if not h[1] else tuple(m * x + t * y for x, y in zip(a, hsv_to_rgb((h[0], h[1], k[2]))))
    def dodge(x, y): k = 1 - t * y; return x if not x else 1.0 if k <= 0 else min(x / k, 1.0)
    def burn(x, y): k = m + t * y; return 0.0 if k <= 0 else min(max(1 - (1 - x) / k, 0), 1)
    f = dict(MIX=lambda x, y: m * x + t * y, ADD=lambda x, y: x + t * y, MULTIPLY=lambda x, y: x * (m + t * y), SUBTRACT=lambda x, y: x - t * y, SCREEN=lambda x, y: 1 - (m + t * (1 - y)) * (1 - x), DIVIDE=lambda x, y: m * x + t * x / y if y else x,
             DIFFERENCE=lambda x, y: m * x + t * abs(x - y), DARKEN=lambda x, y: m * x + t * min(x, y), LIGHTEN=lambda x, y: m * x + t * max(x, y), OVERLAY=lambda x, y: x * (m + 2 * t * y) if x < .5 else 1 - (m + 2 * t * (1 - y)) * (1 - x), DODGE=dodge, BURN=burn,
             SOFT_LIGHT=lambda x, y: m * x + t * ((1 - x) * y * x + x * (1 - (1 - y) * (1 - x))), LINEAR_LIGHT=lambda x, y: x + t * (2 * y - 1), EXCLUSION=lambda x, y: max(m * x + t * (x + y - 2 * x * y), 0.0))[op]
    return tuple(float(f(x, y)) for x, y in zip(a, b))

def fold_range(kind, v, a, b, c, d, steps, vector=False):
    f = _div(v - a, b - a)
    if a == b and not vector: return 0.0
    if kind == 'STEPPED': f = _floor(f * (steps + 1)) / steps if steps > 0 else 0.0
    elif kind == 'SMOOTHSTEP': f = min(max(f, 0), 1); f = f * f * (3 - 2 * f)
    elif kind == 'SMOOTHERSTEP': f = min(max(f, 0), 1); f = f * f * f * (f * (f * 6 - 15) + 10)
    return c + f * (d - c)

def euler(r):
    cx, cy, cz = (math.cos(x) for x in r); sx, sy, sz = (math.sin(x) for x in r); return ((cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz), (cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz), (-sy, sx * cy, cx * cy))
def fold_mapping(kind, v, loc, rot, scl):
    m = euler(rot); mul = lambda p: tuple(_dot(r, p) for r in m)
    if kind == 'TEXTURE': p = [v[i] - loc[i] for i in range(3)]; return tuple(_div(sum(m[j][i] * p[j] for j in range(3)), scl[i]) for i in range(3))
    if kind == 'NORMAL': return _nrm(mul([_div(v[i], scl[i]) for i in range(3)]))
    r = mul([v[i] * scl[i] for i in range(3)]); return tuple(r[i] + loc[i] for i in range(3)) if kind == 'POINT' else r

_BB = [(6365, (3.78717450e+03, 9.35907826e-06, 3.99075871e-01), (-5.00799571e+02, -4.59832026e-06, 1.09098763e+00), (6.72650283e-13, -2.73078809e-08, 4.24098264e-04, -7.52335691e-01)), (3315, (4.59509185e+03, 2.87495649e-05, 1.50345020e-01), (-1.17554822e+03, -2.16378048e-05, 1.30408023e+00), (-1.61997957e-13, -1.64216008e-08, 3.86216271e-04, -7.38077418e-01)),
       (1902, (4.67028036e+03, 2.91258199e-05, 1.26703442e-01), (-1.42529332e+03, -4.01150431e-05, 1.43972784e+00), (-1.97075738e-11, 1.75359352e-07, -2.50542825e-04, -2.22783266e-02)), (1449, (4.09461742e+03, -1.27446582e-04, 7.25731635e-01), (-1.26571316e+03, 4.87340896e-06, 1.27054498e+00), (-3.61460868e-11, 2.84822009e-07, -4.93211319e-04, 1.56723440e-01)),
       (1167, (3.34143193e+03, -4.86551192e-04, 1.76486769e+00), (-1.02363977e+03, 1.20223470e-04, 9.36662319e-01), (-1.40949732e-11, 1.89878968e-07, -3.56632824e-04, 9.10767778e-02)), (965, (2.48845471e+03, -1.11330907e-03, 3.22621544e+00), (-7.55994277e+02, 3.16730098e-04, 4.78306139e-01), (2.40430366e-11, 5.55021075e-08, -1.98503712e-04, 2.89312858e-02)),
       (800, (1.61919106e+03, -2.05010916e-03, 5.02995757e+00), (-4.88999748e+02, 6.04330754e-04, -7.55807526e-02), (5.96945309e-11, -4.85742887e-08, -9.70622247e-05, -4.07936148e-03))]
def fold_blackbody(t):
    if t >= 12000: return 0.8262954810464208, 0.9945080501520986, 1.566307710274283
    if not t >= 800: return 5.413294490189271, 0.0, 0.0
    r, g, b = next(x[1:] for x in _BB if t >= x[0]); return tuple(max(x, 0.0) for x in (r[0] / t + r[1] * t + r[2], g[0] / t + g[1] * t + g[2], ((b[0] * t + b[1]) * t + b[2]) * t + b[3]))


# ---------------------------------------------------------------------------------------------------------------------
# Intermediate representation
# ---------------------------------------------------------------------------------------------------------------------
class Ins:
    """One instruction. args: tuples of floats (constants) or Ref. imm: ints, floats as bits, or Table / ImageSlot placeholders."""
    __slots__ = ('id', 'op', 'mode', 'args', 'imm', 'weight', 'after', 'reg', 'users')
    def deps(self):
        for a in self.args:
            if isinstance(a, Ref): yield a.ins
        if isinstance(self.weight, Ref): yield self.weight.ins
        if self.after is not None: yield self.after

class Ref:
    """n consecutive result registers of an instruction, starting at off."""
    __slots__ = ('ins', 'off', 'n')
    def __init__(self, ins, off, n): self.ins, self.off, self.n = ins, off, n
    def key(self): return self.ins.id, self.off, self.n

class Table:
    """Words appended to the code; the immediate receives the distance from itself."""
    __slots__ = ('words', 'patch')
    def __init__(self, words, patch=None): self.words, self.patch = np.asarray(words, np.uint32), patch
    def key(self): return self.words.tobytes(), self.patch

class ImageSlot:
    __slots__ = ('image', 'user', 'word', 'tile')
    def __init__(self, image, user, word, tile=None): self.image, self.user, self.word, self.tile = image, user, word, tile
    def key(self): return 'img', self.image.as_pointer(), self.user_key(), self.word, self.tile
    def user_key(self): u = self.user; return None if u is None or self.image.source not in ('SEQUENCE', 'MOVIE') else (u.frame_duration, u.frame_start, u.frame_offset, u.use_cyclic, getattr(u, 'frame_current', 0))

class Region:
    __slots__ = ('guard', 'items', 'parent', 'depth')
    def __init__(self, guard=None, parent=None): self.guard, self.items, self.parent, self.depth = guard, [], parent, 0 if parent is None else parent.depth + 1

def is_const(v): return isinstance(v, tuple)
def is_zero(v): return isinstance(v, tuple) and not any(v)

def _bsdf_features(x):
    """Keep a lobe option unless its input is provably zero after constant folding."""
    def use(name, slot): return 0 if is_zero(x.args[slot]) else BF[name]
    if x.op == 'CL_PRINCIPLED':
        return use('METAL', 1) | use('ROUGH_DIFFUSE', 5) | use('ANISOTROPY', 13) | use('SHEEN', 22) | use('FILM', 27)
    if x.op == 'CL_DIFFUSE': return use('ROUGH_DIFFUSE', 1)
    if x.op == 'CL_GLOSSY': return use('ANISOTROPY', 2)
    if x.op == 'CL_METALLIC': return BF['METAL'] | use('ANISOTROPY', 3) | use('FILM', 7)
    if x.op == 'CL_GLASS': return use('ANISOTROPY', 2) | use('FILM', 7)
    if x.op == 'CL_SHEEN': return BF['TOON_VELVET' if x.mode else 'SHEEN']
    if x.op == 'CL_TOON': return BF['TOON_VELVET']
    if x.op in ('CL_HAIR', 'CL_HAIR_PRINCIPLED'): return BF['HAIR']
    return 0


class Program:
    """Result of a compile. entries: dict surface/alpha/volume/displacement -> word offset or None."""
    def __init__(self):
        self.code = np.zeros(0, np.uint32); self.entries = dict(surface=None, alpha=None, volume=None, displacement=None); self.flags = 0; self.maxLobes = 1; self.ior = 1.45; self.registers = 0; self.families = VF['FEATURES_KNOWN']
        self.images = []       # (image, image_user, word[, tile]): the low 16 bits of code[word] receive the texture slot. Empty when image_slot was given.
        self.objects = []      # (object, word): code[word:word + 12] = world-to-object matrix, row-major 3x4 (already filled in, refresh when the object moves)
        self.attributes = []   # (name, kind): kind 0 geometry, 1 object, 2 instancer, 3 view layer ; '' = active colour attribute
        self.ies = []; self.aovs = []; self.volume_attributes = []; self.warnings = []
        self.emission = (0.0,) * 3  # emitted radiance when it is the same everywhere, else None
        self.view_color = (.8, .8, .8); self.time_dependent = False; self.uses_rays = False; self.particles = False; self.instructions = 0
        self.opcodes = 0  # Builder.could of all entries together
    pcSurface = property(lambda s: s.entries['surface']); pcAlpha = property(lambda s: s.entries['alpha']); pcVolume = property(lambda s: s.entries['volume']); pcDisplace = property(lambda s: s.entries['displacement'])
    def warn(self, w):
        if w not in self.warnings: self.warnings.append(w)


class Builder:
    """Instruction pool of one entry point, with constant folding and common subexpression elimination.
    could: a bit per opcode that this program holds or would hold with other values in the same sockets (a factor that is just 0 or 1 now). It travels behind the END instruction: the library leaves all other
    opcodes out of the shaders, and moving a slider must not ask for new shaders."""
    def __init__(self, prog): self.prog, self.pool, self.seen, self.root, self.epoch, self.could = prog, [], {}, Region(), None, 0
    def might(self, op): self.could |= 1 << OPS[op].num

    def emit(self, op, mode=0, args=(), imm=(), region=None, weight=None):
        """Value instructions are pooled (region None); closures and outputs are appended to a region."""
        info = OPS[op]; assert len(args) == len(info.args) and len(imm) == info.imm, (op, len(args), len(imm)); a2 = []
        for a, n in zip(args, info.args):
            a = self.fit(a, n); a2.append(tuple(float(x) for x in a) if is_const(a) else a)
        after = self.epoch if op in READS_NORMAL else None
        if (op == 'TANGENT' and mode != 3 or op == 'GEOM' and mode == 2) and ('.generated', 0) not in self.prog.attributes: self.prog.attributes.append(('.generated', 0))  # around an axis of the rest pose
        key = (op, mode, tuple(a if is_const(a) else a.key() for a in a2), tuple(i.key() if isinstance(i, (Table, ImageSlot)) else i for i in imm), after.id if after else 0)
        if region is None and key in self.seen: return Ref(self.seen[key], 0, info.dst)
        i = Ins(); i.id, i.op, i.mode, i.args, i.imm, i.weight, i.after, i.reg = len(self.pool), op, mode, a2, list(imm), weight, after, None; self.pool.append(i)
        if region is None: self.seen[key] = i; return Ref(i, 0, info.dst)
        region.items.append(i); return i

    # --- values ---
    def fit(self, v, n):
        m = len(v) if is_const(v) else v.n
        if m == n: return v
        if m > n: return v[:n] if is_const(v) else Ref(v.ins, v.off, n)
        assert m == 1, (m, n); return v * n if is_const(v) else self.emit('COMB3', 0, (v, v, v))
    def comp(self, v, i): return (v[i],) if is_const(v) else Ref(v.ins, v.off + i, 1)
    def comb3(self, x, y, z):
        if is_const(x) and is_const(y) and is_const(z): return x + y + z
        if all(isinstance(v, Ref) for v in (x, y, z)) and x.ins is y.ins is z.ins and y.off == x.off + 1 and z.off == x.off + 2: return Ref(x.ins, x.off, 3)
        return self.emit('COMB3', 0, (x, y, z))
    def math(self, op, a, b=(0.0,), c=(0.0,)):
        ca, cb = is_const(a), is_const(b)
        if ca and cb and is_const(c): return (fold_math(op, a[0], b[0], c[0]),)
        self.might('MATH')
        if op == 'MULTIPLY':
            if (ca and a[0] == 0) or (cb and b[0] == 0): return (0.0,)
            if ca and a[0] == 1: return b
            if cb and b[0] == 1: return a
        if op == 'ADD' and cb and b[0] == 0 or op == 'SUBTRACT' and cb and b[0] == 0 or op == 'DIVIDE' and cb and b[0] == 1: return a
        if op == 'ADD' and ca and a[0] == 0: return b
        return self.emit('MATH', 64 + BOOL_OPS.index(op) if op in BOOL_OPS else MATH_OPS.index(op), (a, b, c))
    def vmath(self, op, a, b=(0.0,) * 3, c=(0.0,) * 3, s=(1.0,)):
        a, b, c = (self.fit(x, 3) for x in (a, b, c))
        if all(is_const(x) for x in (a, b, c, s)): r = fold_vmath(op, a, b, c, s[0]); return r[:1] if op in VMATH_SCALAR else r
        self.might('VMATH')
        if op == 'MULTIPLY' and (a == (1.0,) * 3 or b == (1.0,) * 3): return b if a == (1.0,) * 3 else a
        if op == 'MULTIPLY' and (is_zero(a) or is_zero(b)) or op == 'SCALE' and is_zero(s): return (0.0,) * 3
        if op == 'SCALE' and is_const(s) and s[0] == 1 or op in ('ADD', 'SUBTRACT') and is_zero(b): return a
        if op == 'ADD' and is_zero(a): return b
        r = self.emit('VMATH', VMATH_OPS.index(op), (a, b, c, s)); return Ref(r.ins, 0, 1) if op in VMATH_SCALAR else r
    def clamp01(self, v): return (min(max(v[0], 0.0), 1.0),) if is_const(v) else v if v.ins.op == 'CLAMP' and v.ins.args[1:] == [(0.0,), (1.0,)] else self.emit('CLAMP', 0, (v, (0.0,), (1.0,)))
    def mix1(self, t, a, b):
        if not (is_const(t) and is_const(a) and is_const(b)): self.might('MIX1')
        if is_const(t) and t[0] in (0, 1): return b if t[0] else a
        if is_const(a) and is_const(b) and (a == b or is_const(t)): return (a[0] * (1 - t[0]) + b[0] * t[0],) if is_const(t) else a
        return self.emit('MIX1', 0, (a, b, t))
    def mixrgb(self, op, t, a, b, clamp_fac=True, clamp_res=False):
        if clamp_fac: t = self.clamp01(t) if is_const(t) else t
        if not (is_const(t) and is_const(a) and is_const(b)): self.might('MIXRGB')
        if op == 'MIX' and is_const(t) and t[0] in (0, 1) and not clamp_res: return b if t[0] else a
        if is_const(t) and is_const(a) and is_const(b):
            r = fold_mix(op, t[0], a, b); return tuple(min(max(x, 0.0), 1.0) for x in r) if clamp_res else r
        return self.emit('MIXRGB', MIX_OPS.index(op) | 32 * bool(clamp_fac) | 64 * bool(clamp_res), (a, b, t))
    def gray(self, c, average=False):
        if is_const(c): return (sum(c) / 3 if average else .2126 * c[0] + .7152 * c[1] + .0722 * c[2],)
        if c.ins.op == 'COMB3' and c.off == 0 and c.ins.args[0] is c.ins.args[1] is c.ins.args[2]: return c.ins.args[0]
        return self.emit('RGB2BW', int(average), (c,))

    # --- code generation ---
    def schedule(self):
        """Places every needed instruction in the innermost region holding all users; returns the linear list with ('jz', ref) / ('end', n) markers."""
        def prune(r): r.items = [i for i in r.items if not isinstance(i, Region) or prune(i)]; return bool(r.items)
        prune(self.root)  # a branch without effects (opaque shaders in the alpha program) must not keep its weight alive: the material would count as transparent
        uses = {}
        def lca(a, b):
            while a is not b:
                if a.depth < b.depth: a, b = b, a
                a = a.parent
            return a
        def add(i, r): uses[i.id] = lca(uses[i.id], r) if i.id in uses else r
        fixed = {}
        def walk(r):
            # A mix of opaque shaders leaves empty alpha branches. Keeping their
            # guards would emit a dummy alpha program and disable opaque traversal.
            live = []
            for it in r.items:
                if isinstance(it, Region):
                    walk(it)
                    if not it.items: continue
                    if it.guard is not None: add(it.guard.ins, r)
                else: fixed[it.id] = r
                live.append(it)
            r.items = live
        walk(self.root)
        for i in reversed(self.pool):
            r = fixed.get(i.id) or uses.get(i.id)
            if r is not None:
                for d in i.deps():
                    if d.id not in fixed: add(d, r)
        out, done = [], set()
        def closure(it, acc):
            stack = [it]
            while stack:
                x = stack.pop()
                if isinstance(x, Region): stack += x.items; stack += [x.guard.ins] if x.guard is not None else []; continue
                if x.id in acc: continue
                acc[x.id] = x; stack += x.deps()
            return acc
        def emit(r, out):
            for it in r.items:
                for i in sorted((x for x in closure(it, {}).values() if x.id not in done and x.id not in fixed and uses.get(x.id) is r), key=lambda x: x.id): done.add(i.id); out.append(i)
                if isinstance(it, Region):
                    sub = []; emit(it, sub)
                    if it.guard is not None and len(sub) > 1: out.append(('jz', it.guard, sub)); out += sub; out.append('end')
                    else: out += sub
                else: done.add(it.id); out.append(it)
        emit(self.root, out); return out

    def generate(self):
        """-> (words, relocations [(word, Table)], images [(word, ImageSlot)], register count) or None when there is nothing to execute."""
        seq = self.schedule()
        if not any(isinstance(x, Ins) for x in seq): return None
        last, real = {}, []
        for k, x in enumerate(seq):
            for r in ([x[1]] if isinstance(x, tuple) else [a for a in x.args if isinstance(a, Ref)] + ([x.weight] if isinstance(x.weight, Ref) else []) if isinstance(x, Ins) else []): last[r.ins.id] = k
        free, high, expiry = [True] * 255, 0, {}
        for k, x in enumerate(seq):  # linear scan; operands are read before results are written, so a result may reuse their registers
            for i in expiry.pop(k, []):
                for q in range(i.reg, i.reg + OPS[i.op].dst): free[q] = True
            if not isinstance(x, Ins) or not OPS[x.op].dst: continue
            n = OPS[x.op].dst; r = next((r for r in range(255 - n + 1) if all(free[r:r + n])), None)
            if r is None: raise RuntimeError('material needs more than 255 registers')
            x.reg = r; high = max(high, r + n); e = last.get(x.id, k + 1) if last.get(x.id, 0) > k else k + 1
            for q in range(r, r + n): free[q] = False
            expiry.setdefault(e, []).append(x)
        w, tables, images, jumps = [], [], [], []
        for x in seq:
            if x == 'end': at = jumps.pop(); w[at] = len(w) - at - 1; continue
            if isinstance(x, tuple): w += [OPS['JZERO'].num | (x[1].ins.reg + x[1].off) << 16 | 2 << 24, 0]; jumps.append(len(w) - 1); continue
            o = OPS[x.op]; self.could |= 1 << o.num; self.prog.families |= o.family; self.prog.instructions += 1; self.prog.particles |= x.op == 'PARTICLE'; ops = [255 if is_const(a) else a.ins.reg + a.off for a in x.args]; ops += [255] * (o.owords * 4 - len(ops))
            if x.op == 'TEX_NOISE':
                # The color output bit can vary independently of the 3D normalized fBM algorithm.
                if (x.mode & 63) != (2 | 1 << 2 | 1 << 5) or not is_zero(x.args[8]): self.prog.families |= VF['GENERAL_NOISE']
            if o.closure:
                self.prog.families |= _bsdf_features(x) << 16
                w += [o.num | (255 if x.weight is None else x.weight.ins.reg + x.weight.off) << 16 | 255 << 24, x.mode << 24]
            else: w.append(o.num | (x.reg or 0) << 8 | x.mode << 16 | (1 + o.owords + o.cwords + o.imm) << 24)
            w += [ops[i] | ops[i + 1] << 8 | ops[i + 2] << 16 | ops[i + 3] << 24 for i in range(0, len(ops), 4)]
            for a, n in zip(x.args, o.args): w += [f2w(v) for v in a] if is_const(a) else [0] * n
            for i in x.imm:
                if isinstance(i, Table): tables.append((len(w), i)); w.append(0)
                elif isinstance(i, ImageSlot): images.append((len(w), i)); w.append(i.word)
                else: w.append(i & 0xffffffff)
        self.could |= 1 << OPS['END'].num | 1 << OPS['JZERO'].num; self.prog.opcodes |= self.could; w.append(OPS['END'].num | 5 << 24); w += [self.could >> 32 * k & 0xffffffff for k in range(4)]; self.prog.registers = max(self.prog.registers, high, 1); # 0 would tell the library "unknown": it then compiles every kernel for 256 registers and all nodes
        return w, tables, images


# ---------------------------------------------------------------------------------------------------------------------
# Node tree access
# ---------------------------------------------------------------------------------------------------------------------
class Scope:
    """One node tree instance: the tree, its links by target socket, and the group node (with its scope) that instantiated it."""
    def __init__(self, tree, parent=None, group=None):
        self.tree, self.parent, self.group = tree, parent, group; self.links, self.used = {}, set(); self.ids = (parent.ids if parent else ()) + ((group.as_pointer(),) if group is not None else ())
        for l in tree.links:
            if not l.is_muted and l.is_valid and not unavailable(l.from_socket) and not unavailable(l.to_socket): self.links[l.to_socket.as_pointer()] = l; self.used.add(l.from_socket.as_pointer())
        self.subs = {}
    def sub(self, node):
        k = node.as_pointer()
        if k not in self.subs: self.subs[k] = Scope(node.node_tree, self, node)
        return self.subs[k]

def unavailable(s): return getattr(s, 'is_unavailable', False) or not s.enabled
def socket(socks, ident):
    r = None
    for s in socks:
        if s.identifier == ident:
            if not unavailable(s): return s
            r = r or s
    if r is None:
        for s in socks:
            if s.name == ident and not unavailable(s): return s
    return r
def kind_of(s): return {'RGBA': 'c', 'VECTOR': 'v', 'VALUE': 'f', 'INT': 'i', 'BOOLEAN': 'b', 'SHADER': 's', 'ROTATION': 'v'}.get(s.type, 'f')
def default_of(s):
    k = kind_of(s); d = getattr(s, 'default_value', None)
    if k == 's': return None
    if d is None or isinstance(d, str): return (0.0,) * 3 if k in 'cv' else (0.0,)
    if k in 'cv':
        d = [float(x) for x in d]; return tuple((d + [0.0, 0.0])[:3])
    return (float(d),)

# Node types that only Blender's own inliner can resolve (loops, closures, bundles, switches)
INLINE = {'GeometryNodeRepeatInput', 'GeometryNodeRepeatOutput', 'NodeClosureInput', 'NodeClosureOutput', 'NodeEvaluateClosure', 'NodeCombineBundle', 'NodeSeparateBundle', 'NodeJoinBundle', 'NodeGetBundleItem', 'NodeStoreBundleItem', 'NodeEnableOutput', 'GeometryNodeMenuSwitch', 'GeometryNodeIndexSwitch', 'GeometryNodeSwitch'}
def needs_inlining(tree, seen=None):
    seen = set() if seen is None else seen
    if tree is None or tree.as_pointer() in seen: return False
    seen.add(tree.as_pointer()); return any(n.bl_idname in INLINE or needs_inlining(getattr(n, 'node_tree', None), seen) for n in tree.nodes)

def _uses_shader_to_rgb(tree, seen=None):
    if seen is None: seen = set()
    if tree is None or tree.as_pointer() in seen: return False
    seen.add(tree.as_pointer())
    return any(n.bl_idname == 'ShaderNodeShaderToRGB' or
               (is_group(n) and _uses_shader_to_rgb(n.node_tree, seen))
               for n in tree.nodes if not n.mute)

def active_output(tree, idname):
    """Same choice as Cycles: the active output whose target is Cycles, then one for all engines, then any usable one."""
    c = [n for n in tree.nodes if n.bl_idname == idname and not n.mute]
    for want in ('CYCLES', 'ALL'):
        m = [n for n in c if getattr(n, 'target', 'ALL') == want]
        if m: return next((n for n in m if n.is_active_output), m[0])
    # A file authored in Eevee may only have a dedicated Eevee output.
    if idname == 'ShaderNodeOutputMaterial' and c and _uses_shader_to_rgb(tree):
        ee = [n for n in c if n.target == 'EEVEE']
        if ee: return next((n for n in ee if n.is_active_output), ee[0])
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------------------------------------------------
class Compiler:
    def __init__(self, prog, domain, image_slot=None, scene=None):
        self.prog, self.domain, self.image_slot, self.scene = prog, domain, image_slot, scene  # domain: 'surface' 'volume' 'world' 'light'
        self.b = None; self.memo = {}; self.shift = 0; self.fw = 0.0; self.epoch = 0; self.what = 'surface'; self.emitted = []; self.lobes = 0; self.stack = []; self.no_camera = False; self.relief = False  # relief: what is compiled ends in a Bump height or a Normal Map
        self.coarse = False; self.bumps = 0  # coarse: the twin without bump (OP_COARSE) ; bumps: BUMP instructions emitted

    def begin(self, what): self.b = Builder(self.prog); self.memo = {}; self.shift, self.fw, self.epoch, self.what = 0, 0.0, 0, what; return self.b.root

    # --- values ---
    def convert(self, v, a, b):
        B = self.b
        if a == b or v is None or a == 's' or b == 's': return v
        if a in 'cv' and b in 'cv': return v
        if a in 'cv': v = B.gray(v, a == 'v')
        if b in 'cv': return B.fit(v, 3)
        if b == 'i' and a not in 'ib': return B.math('TRUNC', v)
        if b == 'b' and a != 'b': return B.math('GREATER_THAN', v, (0.0,))
        return v

    def input(self, sc, node, s):
        """Value of an input socket in the socket's own type."""
        l = sc.links.get(s.as_pointer())
        if l is None: return default_of(s)
        return self.convert(self.output(sc, l.from_node, l.from_socket), kind_of(l.from_socket), kind_of(s))

    def output(self, sc, node, out):
        k = kind_of(out); zero = (0.0,) * 3 if k in 'cv' else (0.0,)
        if node.mute:
            for il in node.internal_links:
                if il.to_socket == out: return self.convert(self.input(sc, node, il.from_socket), kind_of(il.from_socket), k)
            return zero
        t = node.bl_idname
        if t == 'NodeReroute': return self.convert(self.input(sc, node, node.inputs[0]), kind_of(node.inputs[0]), k)
        if t == 'NodeGroupInput':
            if sc.parent is None: return zero
            s = socket(sc.group.inputs, out.identifier); return zero if s is None else self.convert(self.input(sc.parent, sc.group, s), kind_of(s), k)
        if is_group(node):
            s = self.group_output(node, out)
            if s is None: return zero
            sub = sc.sub(node); return self.convert(self.input(sub, s[0], s[1]), kind_of(s[1]), k)
        key = (sc.ids, node.as_pointer(), out.identifier, self.shift, self.fw if self.shift else 0, self.epoch, self.relief)
        if key in self.memo: return self.memo[key]
        if key in self.stack: self.prog.warn(f'{node.name}: node loop ignored'); return zero
        self.stack.append(key)
        try: v = self.node(sc, node, out)
        finally: self.stack.pop()
        n = 3 if k in 'cv' else 1
        if v is None: v = zero
        if (len(v) if is_const(v) else v.n) != n: v = self.b.fit(v, n)
        self.memo[key] = v; return v

    def group_output(self, node, out):
        if node.node_tree is None: return None
        o = [n for n in node.node_tree.nodes if n.bl_idname == 'NodeGroupOutput' and not n.mute]
        if not o: return None
        o = next((n for n in o if n.is_active_output), o[0]); s = socket(o.inputs, out.identifier); return None if s is None else (o, s)

    def node(self, sc, node, out):
        f = NODES.get(node.bl_idname)
        if f is None:
            self.prog.warn(f'{node.name} ({node.bl_idname}) is not supported; its first connected input is passed through'); return self.passthrough(N(self, sc, node), out)
        return f(N(self, sc, node), out.identifier)

    def passthrough(self, n, out):
        k = kind_of(out); best = None
        for s in n.node.inputs:
            if unavailable(s) or kind_of(s) == 's' or s.type in ('STRING', 'MENU', 'OBJECT', 'IMAGE', 'CUSTOM'): continue
            linked = s.as_pointer() in n.sc.links
            if best is None or linked and not best[0] or linked == best[0] and kind_of(s) == k and kind_of(best[1]) != k: best = (linked, s)
        if best is None: return (.5,) * 3 if k == 'c' else (0.0,) * 3 if k == 'v' else (0.0,)
        return self.convert(self.input(n.sc, n.node, best[1]), kind_of(best[1]), k)

    # --- closures ---
    def shader(self, sc, node, s, w, region):
        """Emits the closure tree below shader input s with weight w (None = 1)."""
        l = sc.links.get(s.as_pointer())
        if l is None: return
        node, out = l.from_node, l.from_socket
        if kind_of(out) != 's':  # a colour plugged into a shader socket acts as emission
            if self.what in ('surface', 'alpha', 'emission'): self.emission(region, w, self.convert(self.output(sc, node, out), kind_of(out), 'c'), (1.0,))
            return
        if node.mute:
            for il in node.internal_links:
                if il.to_socket == out and il.from_socket.type == 'SHADER': return self.shader(sc, node, il.from_socket, w, region)
            return
        t = node.bl_idname
        if t == 'NodeReroute': return self.shader(sc, node, node.inputs[0], w, region)
        if t == 'NodeGroupInput':
            s2 = socket(sc.group.inputs, out.identifier) if sc.parent else None
            return None if s2 is None else self.shader(sc.parent, sc.group, s2, w, region)
        if is_group(node):
            s2 = self.group_output(node, out)
            if s2 is None: return
            key = (node.as_pointer(), out.identifier)
            if len(sc.ids) > 64: self.prog.warn(f'{node.name}: groups nested too deeply'); return
            return self.shader(sc.sub(node), s2[0], s2[1], w, region)
        n = N(self, sc, node); key = ('sh', sc.ids, node.as_pointer())
        if key in self.stack: self.prog.warn(f'{node.name}: node loop ignored'); return
        self.stack.append(key)
        try:
            if t == 'ShaderNodeAddShader':
                self.shader(sc, node, n.sock('Shader'), w, region); self.shader(sc, node, n.sock('Shader_001'), w, region)
            elif t == 'ShaderNodeMixShader':
                f = self.b.clamp01(n('Fac')); a, b = n.sock('Shader'), n.sock('Shader_001')
                if is_const(f) and f[0] in (0, 1): self.shader(sc, node, b if f[0] else a, w, region); return
                wa, wb = self.weight(w, self.b.math('SUBTRACT', (1.0,), f)), self.weight(w, f)
                for s2, w2 in ((a, wa), (b, wb)):
                    if s2.as_pointer() in sc.links: r = Region(w2 if isinstance(w2, Ref) else None, region); region.items.append(r); self.shader(sc, node, s2, w2, r)
            else:
                f = CLOSURES.get(t)
                if f is None:
                    self.prog.warn(f'{node.name} ({t}) is not a Cycles shader; ' + ('shaded as a diffuse surface' if self.what != 'volume' else 'ignored'))
                    if self.what == 'surface': self.closure(region, w, 'CL_DIFFUSE', 0, ((.8,) * 3, (0.0,), (0.0,) * 3))
                else: f(n, w, region)
        finally: self.stack.pop()
    def weight(self, w, f): return f if w is None else self.b.math('MULTIPLY', w, f)

    def closure(self, region, w, op, mode, args, imm=()):
        if w is not None and is_const(w):
            if w[0] <= 0: return
            w = None if w[0] == 1 else self.b.emit('CONST1', 0, (w,))
        self.lobes += 0 if op in ('CL_EMISSION', 'CL_BACKGROUND', 'CL_TRANSPARENT', 'CL_HOLDOUT', 'CL_SSS') else 2 if op == 'CL_GLASS' else 1  # glass with an ior near 1: one lobe for the reflection, one for what passes
        i = self.b.emit(op, mode, args, imm, region=region, weight=w)
        if self.b.epoch is not None: i.after = self.b.epoch
    def emission(self, region, w, color, strength):
        if is_zero(color) or is_const(strength) and strength[0] == 0 or self.what == 'alpha': return
        self.prog.flags |= MAT_EMISSIVE; self.emitted.append((w, color, strength)); self.closure(region, w, 'CL_EMISSION', 0, (color, strength))
    def transparent(self, region, w, color):
        if is_zero(color): return
        if self.what == 'alpha' or self.what == 'surface': self.closure(region, w, 'CL_TRANSPARENT', 0, (color,)); self.prog.flags |= MAT_HAS_ALPHA

    def scene_normal(self): return self.b.emit('GEOM', 1, (), (0,))
    def normal_or_scene(self, v): return self.scene_normal() if is_zero(v) else v
    def shifted(self, kind): return kind | self.shift << 6
    def fw_bits(self): return f2w(self.fw) if self.shift else 0

    def generated(self):
        if self.what == 'volume' and self.domain != 'world': return self.b.emit('TEXCOORD', self.shifted(0), (), (NONE, self.fw_bits()))
        if self.domain == 'world': return self.b.emit('GEOM', 0 if self.what == 'volume' else 7, (), (0,))
        if ('.generated', 0) not in self.prog.attributes: self.prog.attributes.append(('.generated', 0))
        return self.b.emit('TEXCOORD', self.shifted(0), (), (NONE, self.fw_bits()))
    def position(self): return self.b.emit('GEOM', 7, (), (0,)) if self.domain == 'world' and self.what != 'volume' else self.b.emit('GEOM', self.shifted(0), (), (self.fw_bits(),))
    def attribute(self, name, kind=0, missing=(0.0,) * 3, missing_a=(1.0,), uv=False, fac=False):
        """vec4 reference: rgb, alpha. name '' is the active UV map (uv) or the active colour attribute."""
        if self.what == 'volume' and not uv:
            if name not in self.prog.volume_attributes: self.prog.volume_attributes.append(name)
            return self.b.emit('VOLATTR', 0, (missing, missing_a), (fnv1a(name),))
        if not (uv and not name) and (name, kind) not in self.prog.attributes: self.prog.attributes.append((name, kind))
        h = 0 if uv and not name else fnv1a(('', '@object:', '@instancer:', '')[kind] + name or '.active_color')
        return self.b.emit('ATTR', self.shifted(0 if kind == 0 else 1) | 2 * fac, (missing, missing_a), (h, self.fw_bits()))

    def bump(self, height, fw, strength, dist, normal, invert=False):
        """height: callable evaluated at the centre and one filter width along both footprint axes."""
        if self.coarse: return self.normal_or_scene(normal)
        old = self.shift, self.fw, self.relief; h = []; self.relief = True
        for k in range(3): self.shift, self.fw = k, fw; h.append(height())
        self.shift, self.fw, self.relief = old
        same = lambda a, b: a == b if is_const(a) else isinstance(b, Ref) and a.key() == b.key()
        if same(h[0], h[1]) and same(h[0], h[2]): return self.normal_or_scene(normal)
        self.bumps += 1; return self.b.emit('BUMP', int(invert), (strength, dist, (fw,), *h, normal))


class N:
    """A node in its scope; call it with a socket identifier to get the input value."""
    def __init__(self, c, sc, node): self.c, self.sc, self.node, self.b, self.p = c, sc, node, c.b, c.prog
    def sock(self, ident): return socket(self.node.inputs, ident)
    def __call__(self, ident, kind=None):
        s = self.sock(ident)
        if s is None: raise KeyError(f'{self.node.bl_idname} has no input "{ident}"')
        v = self.c.input(self.sc, self.node, s); k = kind_of(s)
        return self.c.convert(v, k, kind) if kind and kind != k else v
    def get(self, ident, default): return self(ident) if self.sock(ident) is not None else default
    def linked(self, ident): s = self.sock(ident); return s is not None and s.as_pointer() in self.sc.links
    def out_linked(self, ident): s = socket(self.node.outputs, ident); return s is not None and s.as_pointer() in self.sc.used
    def vec(self, ident='Vector', fallback=None):
        """Texture coordinate input: Generated when nothing is connected, then the node's legacy texture mapping."""
        v = self(ident) if self.linked(ident) else (fallback or self.c.generated)(); return self.mapped(v)
    def mapped(self, v):
        m = getattr(self.node, 'texture_mapping', None)
        if m is None: return v
        loc, rot, scl = tuple(m.translation), tuple(m.rotation), tuple(m.scale); ax = [m.mapping_x, m.mapping_y, m.mapping_z]; B = self.b
        if ax != ['X', 'Y', 'Z']: v = B.comb3(*[(0.0,) if a == 'NONE' else B.comp(v, 'XYZ'.index(a)) for a in ax])
        if any(loc) and m.vector_type in ('POINT', 'TEXTURE') or any(rot) or scl != (1.0, 1.0, 1.0): v = mapping(B, m.vector_type, v, loc, rot, scl)
        elif m.vector_type == 'NORMAL': v = B.vmath('NORMALIZE', v)
        if m.use_min: v = B.vmath('MAXIMUM', v, tuple(m.min))
        if m.use_max: v = B.vmath('MINIMUM', v, tuple(m.max))
        return v
    def prop(self, name, default=None): return getattr(self.node, name, default)
    def warn(self, w): self.p.warn(f'{self.node.name}: {w}')

def is_group(node): return node.bl_idname in ('ShaderNodeGroup', 'NodeGroup', 'ShaderNodeCustomGroup') or node.type == 'GROUP'
def mapping(B, kind, v, loc, rot, scl):
    if all(is_const(x) for x in (v, loc, rot, scl)): return fold_mapping(kind, v, loc, rot, scl)
    return B.emit('MAPPING', MAPPINGS.index(kind), (v, loc, rot, scl))


# --- nodes ------------------------------------------------------------------------------------------------------------
NODES, CLOSURES = {}, {}
def node(*names):
    def deco(f):
        for n in names: NODES[n] = f
        return f
    return deco
def closure(*names):
    def deco(f):
        for n in names: CLOSURES[n] = f
        return f
    return deco

@node('ShaderNodeValue', 'ShaderNodeRGB', 'FunctionNodeInputBool', 'FunctionNodeInputInt', 'FunctionNodeInputVector', 'FunctionNodeInputColor', 'FunctionNodeInputRotation')
def _(n, out):
    t = n.node.bl_idname
    if t.startswith('Shader'): return default_of(n.node.outputs[0])
    v = {'FunctionNodeInputBool': 'boolean', 'FunctionNodeInputInt': 'integer', 'FunctionNodeInputVector': 'vector', 'FunctionNodeInputColor': 'value', 'FunctionNodeInputRotation': 'rotation_euler'}[t]; v = getattr(n.node, v)
    return tuple(float(x) for x in list(v)[:3]) if hasattr(v, '__len__') else (float(v),)

@node('GeometryNodeInputSceneTime')
def _(n, out):
    n.p.time_dependent = True; s = n.c.scene
    if s is None: return (0.0,)
    f = s.frame_current_final; return (float(f),) if out == 'Frame' else (f / (s.render.fps / s.render.fps_base),)

@node('ShaderNodeMath')
def _(n, out):
    op = n.node.operation; i = n.node.inputs; v = n.b.math(op, *[n.c.input(n.sc, n.node, s) if not unavailable(s) else (0.0,) for s in i[:3]]); return n.b.clamp01(v) if n.node.use_clamp else v

@node('FunctionNodeBooleanMath')
def _(n, out):
    op = {'NOT': 'NOT', 'AND': 'AND', 'OR': 'OR', 'NAND': 'NAND', 'NOR': 'NOR', 'XNOR': 'XNOR', 'XOR': 'XOR', 'IMPLY': 'IMPLY', 'NIMPLY': 'NIMPLY'}[n.node.operation]; return n.b.math(op, *[n.c.input(n.sc, n.node, s) if not unavailable(s) else (0.0,) for s in n.node.inputs[:2]])

@node('FunctionNodeIntegerMath')
def _(n, out): return n.b.emit('IMATH', INT_OPS.index(n.node.operation), [n.c.input(n.sc, n.node, s) if not unavailable(s) else (0.0,) for s in n.node.inputs[:3]])

@node('ShaderNodeVectorMath')
def _(n, out):
    op = n.node.operation; i = n.node.inputs; a = [n.c.input(n.sc, n.node, s) if not unavailable(s) else (0.0,) * 3 for s in i[:3]]; s = n('Scale') if not unavailable(i[3]) else (1.0,); r = n.b.vmath(op, *a, s)
    if (out == 'Value') != (op in VMATH_SCALAR): return None
    return r

@node('ShaderNodeClamp')
def _(n, out):
    v, a, b = n('Value'), n('Min'), n('Max'); rng = n.node.clamp_type == 'RANGE'
    if is_const(v) and is_const(a) and is_const(b): a, b = (b, a) if rng and a[0] > b[0] else (a, b); return (min(max(v[0], a[0]), b[0]),)
    return n.b.emit('CLAMP', int(rng), (v, a, b))

@node('ShaderNodeMapRange')
def _(n, out):
    k = n.node.interpolation_type; m = RANGES.index(k); B = n.b
    if n.node.data_type == 'FLOAT_VECTOR':
        a = [n(x) for x in ('Vector', 'From_Min_FLOAT3', 'From_Max_FLOAT3', 'To_Min_FLOAT3', 'To_Max_FLOAT3')] + [n('Steps_FLOAT3') if k == 'STEPPED' else (4.0,) * 3]; cl = n.node.clamp and k in ('LINEAR', 'STEPPED')
        if all(is_const(x) for x in a):
            r = [fold_range(k, *(x[i] for x in a), vector=True) for i in range(3)]; return tuple(min(max(r[i], min(a[3][i], a[4][i])), max(a[3][i], a[4][i])) for i in range(3)) if cl else tuple(r)
        return B.emit('MAPRANGE3', m | 4 * cl, a)
    a = [n(x) for x in ('Value', 'From Min', 'From Max', 'To Min', 'To Max')] + [n('Steps') if k == 'STEPPED' else (4.0,)]
    r = (fold_range(k, *(x[0] for x in a)),) if all(is_const(x) for x in a) else B.emit('MAPRANGE', m, a)
    if n.node.clamp and k in ('LINEAR', 'STEPPED'): r = (min(max(r[0], min(a[3][0], a[4][0])), max(a[3][0], a[4][0])),) if is_const(r) and is_const(a[3]) and is_const(a[4]) else B.emit('CLAMP', 1, (r, a[3], a[4]))
    return r

@node('ShaderNodeMix')
def _(n, out):
    d = n.node.data_type; B = n.b; cf = n.node.clamp_factor
    if d == 'RGBA': return B.mixrgb(n.node.blend_type, n('Factor_Float'), n('A_Color'), n('B_Color'), cf, n.node.clamp_result)
    if d == 'FLOAT': t = n('Factor_Float'); return B.mix1(B.clamp01(t) if cf else t, n('A_Float'), n('B_Float'))
    s = 'Rotation' if d == 'ROTATION' else 'Vector'; a, b = n('A_' + s), n('B_' + s)
    if d == 'ROTATION': n.warn('rotations are mixed as Euler angles')
    if d == 'VECTOR' and n.node.factor_mode == 'NON_UNIFORM':
        t = n('Factor_Vector')
        if all(is_const(x) for x in (a, b, t)): t = [min(max(x, 0), 1) for x in t] if cf else t; return tuple(a[i] * (1 - t[i]) + b[i] * t[i] for i in range(3))
        return B.emit('MIX3', int(cf), (a, b, t))
    return B.mixrgb('MIX', n('Factor_Float'), a, b, cf)

@node('ShaderNodeMixRGB')
def _(n, out): return n.b.mixrgb(n.node.blend_type, n('Fac'), n('Color1'), n('Color2'), True, n.node.use_clamp)
@node('ShaderNodeRGBToBW')
def _(n, out): return n.b.gray(n('Color'))
@node('ShaderNodeHueSaturation')
def _(n, out):
    a = n('Color'), n('Hue'), n('Saturation'), n('Value'), n('Fac'); return fold_hsv(a[0], *(x[0] for x in a[1:])) if all(is_const(x) for x in a) else n.b.emit('HSV', 0, a)
@node('ShaderNodeGamma')
def _(n, out):
    c, g = n('Color'), n('Gamma')
    if is_const(g) and g[0] == 1: return c
    return tuple((x ** g[0] if x > 0 else x) if g[0] else 1.0 for x in c) if is_const(c) and is_const(g) else n.b.emit('GAMMA', 0, (c, g))
@node('ShaderNodeBrightContrast')
def _(n, out):
    c, b, k = n('Color'), n('Bright'), n('Contrast')
    if all(is_const(x) for x in (c, b, k)): return tuple(max((1 + k[0]) * x + b[0] - k[0] * .5, 0.0) for x in c)
    return n.b.emit('BRIGHTCON', 0, (c, b, k))
@node('ShaderNodeInvert')
def _(n, out):
    f, c = n('Fac'), n('Color'); return tuple(x * (1 - f[0]) + (1 - x) * f[0] for x in c) if is_const(f) and is_const(c) else n.b.emit('INVERT', 0, (c, f))
@node('ShaderNodeSeparateColor')
def _(n, out):
    c = n('Color'); m = n.node.mode
    if m != 'RGB': c = (rgb_to_hsv if m == 'HSV' else rgb_to_hsl)(c) if is_const(c) else n.b.emit('SEPCOL', 1 if m == 'HSV' else 2, (c,))
    return n.b.comp(c, ('Red', 'Green', 'Blue').index(out))
@node('ShaderNodeCombineColor')
def _(n, out):
    c = n.b.comb3(n('Red'), n('Green'), n('Blue')); m = n.node.mode
    if m == 'RGB': return c
    return tuple((hsv_to_rgb if m == 'HSV' else hsl_to_rgb)(c)) if is_const(c) else n.b.emit('COMBCOL', 1 if m == 'HSV' else 2, (c,))
@node('ShaderNodeSeparateXYZ')
def _(n, out): return n.b.comp(n('Vector'), 'XYZ'.index(out))
@node('ShaderNodeCombineXYZ')
def _(n, out): return n.b.comb3(n('X'), n('Y'), n('Z'))
@node('FunctionNodeGetVectorComponent')
def _(n, out):
    v = n.c.input(n.sc, n.node, n.node.inputs[0]); i = n.c.input(n.sc, n.node, n.node.inputs[1]); return n.b.comp(v, min(max(int(i[0]), 0), 2)) if is_const(i) else n.b.vmath('DOT_PRODUCT', v, n.b.comb3(*[n.b.math('COMPARE', i, (float(k),)) for k in range(3)]))

_tables = {}  # sampled ramps and curves by everything they are a function of: a scene is compiled for every F12 and the sampling goes through RNA value by value
def sampled(key, make):
    t = _tables.pop(key, None)
    if t is None:
        t = make(); t.flags.writeable = False
        while len(_tables) >= 1024: del _tables[next(iter(_tables))]  # the one unused for longest; 1024 tables are at most 4 MiB
    _tables[key] = t; return t

@node('ShaderNodeValToRGB')
def _(n, out):
    r = n.node.color_ramp; N_ = 256; key = ('ramp', n.node.as_pointer(), n.sc.ids); t = n.c.memo.get(key); f = n('Fac')
    if t is None:
        t = n.c.memo[key] = sampled((r.interpolation, r.hue_interpolation, r.color_mode, tuple((e.position, *e.color) for e in r.elements)), lambda: np.array([r.evaluate(i / (N_ - 1)) for i in range(N_)], np.float32))
    const = r.interpolation == 'CONSTANT' and r.color_mode == 'RGB'
    if is_const(f):
        x = min(max(f[0], 0), 1) * (N_ - 1); i = int(x); c = t[i] if const else t[i] * (1 - x + i) + t[min(i + 1, N_ - 1)] * (x - i); c = [float(v) for v in c]
        return (c[3],) if out == 'Alpha' else tuple(c[:3])
    v = n.b.emit('RAMP', int(const), (f,), (Table(t.reshape(-1).view(np.uint32)), N_)); return Ref(v.ins, 3, 1) if out == 'Alpha' else Ref(v.ins, 0, 3)

def curve_table(m, curves, count=256, combined=False):
    """Samples CurveMapping curves over the range they cover; -> table (count x 3), min, max."""
    cs = [m.curves[i] for i in curves]; x = [p.location[0] for c in (m.curves if combined else cs) for p in c.points]; lo, hi = min(0.0, *x), max(1.0, *x)
    def make():
        m.initialize(); xs = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
        if combined: xs = [m.evaluate(m.curves[3], v) for v in xs]  # the combined curve comes first
        return np.array([[m.evaluate(c, v) for c in (cs * 3)[:3]] for v in xs], np.float32)
    key = (tuple(curves), count, combined, m.extend, m.tone, m.use_clip, m.clip_min_x, m.clip_min_y, m.clip_max_x, m.clip_max_y, tuple(m.black_level), tuple(m.white_level), tuple(tuple((*p.location, p.handle_type) for p in c.points) for c in m.curves))
    return sampled(key, make), lo, hi

@node('ShaderNodeRGBCurve', 'ShaderNodeVectorCurve', 'ShaderNodeFloatCurve')
def _(n, out):
    m = n.node.mapping; t = n.node.bl_idname; rgb = t == 'ShaderNodeRGBCurve'; key = ('curve', n.node.as_pointer()); r = n.c.memo.get(key)
    if r is None:
        tab, lo, hi = curve_table(m, range(3) if len(m.curves) >= 3 else [0], combined=rgb)
        r = n.c.memo[key] = tab, lo, hi
    tab, lo, hi = r; f = n('Factor' if t == 'ShaderNodeFloatCurve' else 'Fac'); c = n('Value' if t == 'ShaderNodeFloatCurve' else 'Color' if rgb else 'Vector')
    if is_zero(f): return c
    r = n.b.emit('CURVES', int(m.extend == 'EXTRAPOLATED') | 2 * (t == 'ShaderNodeFloatCurve'), (c, f), (Table(tab.reshape(-1).view(np.uint32)), len(tab), f2w(lo), f2w(hi)))  # Cycles ignores the black and white levels
    return Ref(r.ins, 0, 1) if t == 'ShaderNodeFloatCurve' else r

@node('ShaderNodeMapping')
def _(n, out):
    k = n.node.vector_type; z = (0.0,) * 3; return mapping(n.b, k, n('Vector'), n('Location') if k in ('POINT', 'TEXTURE') else z, n('Rotation'), n('Scale'))
@node('ShaderNodeVectorRotate')
def _(n, out):
    k = ('AXIS_ANGLE', 'X_AXIS', 'Y_AXIS', 'Z_AXIS', 'EULER_XYZ').index(n.node.rotation_type); return n.b.emit('VROTATE', k | 8 * n.node.invert, (n('Vector'), n('Center'), n('Axis') if k == 0 else (0.0, 0.0, 1.0), n('Angle') if k < 4 else (0.0,), n('Rotation') if k == 4 else (0.0,) * 3))
@node('ShaderNodeVectorTransform')
def _(n, out):
    sp = dict(WORLD=0, OBJECT=1, CAMERA=2, LIGHT=0); a, b = n.node.convert_from, n.node.convert_to
    if 'LIGHT' in (a, b):
        from .compat import light_transform
        return light_transform(n)
    a, b = sp[a], sp[b]; return n('Vector') if a == b else n.b.emit('VTRANSFORM', ('POINT', 'VECTOR', 'NORMAL').index(n.node.vector_type) | a << 2 | b << 4, (n('Vector'),))
@node('ShaderNodeBlackbody')
def _(n, out): t = n('Temperature'); return fold_blackbody(t[0]) if is_const(t) else n.b.emit('BLACKBODY', 0, (t,))
@node('ShaderNodeWavelength')
def _(n, out): return n.b.emit('WAVELENGTH', 0, (n('Wavelength'),), (Table(T.cie_table()),))
@node('ShaderNodeSqueeze')
def _(n, out): return n.b.emit('SQUEEZE', 0, (n('Value'), n('Width'), n('Center')))
@node('ShaderNodeNormal')
def _(n, out):
    d = n.b.vmath('NORMALIZE', default_of(n.node.outputs['Normal'])); return d if out == 'Normal' else n.b.vmath('DOT_PRODUCT', d, n.b.vmath('NORMALIZE', n('Normal')))
@node('ShaderNodeRadialTiling')
def _(n, out):
    v = n.b.emit('RADIALTILE', int(n.node.normalize), (n('Vector'), n('Sides'), n('Roundness'))); return Ref(v.ins, 0, 3) if out == 'Segment Coordinates' else Ref(v.ins, {'Segment ID': 3, 'Segment Width': 4, 'Segment Rotation': 5}[out], 1)

# --- scene inputs ---
@node('ShaderNodeNewGeometry')
def _(n, out):
    c, B = n.c, n.b
    if out == 'Position': return c.position()
    if out == 'Parametric': return B.emit('GEOM', c.shifted(5), (), (c.fw_bits(),))
    if out == 'Backfacing': return Ref(B.emit('GEOM', 6, (), (0,)).ins, 0, 1)
    if out in ('Pointiness', 'Random Per Island'):
        name = '@pointiness' if out == 'Pointiness' else '@island'; dflt = (.5,) if out == 'Pointiness' else Ref(B.emit('OBJINFO', 4).ins, 0, 1)
        return Ref(c.attribute(name, 0, B.fit(dflt, 3)).ins, 0, 1)
    return B.emit('GEOM', {'Normal': 1, 'Tangent': 2, 'True Normal': 3, 'Incoming': 4}[out], (), (0,))

@node('ShaderNodeTexCoord')
def _(n, out):
    c, B = n.c, n.b
    if out == 'Generated': return B.emit('TEXCOORD', 7, (), (NONE, 0)) if n.node.from_instancer else c.generated()
    if out == 'UV': return B.emit('TEXCOORD', 8, (), (NONE, 0)) if n.node.from_instancer else Ref(c.attribute('', uv=True).ins, 0, 3)
    if out == 'Object':
        ob = n.node.object
        if ob is None and c.domain == 'world': return c.position()
        if ob is not None: m = ob.matrix_world.inverted_safe(); return B.emit('TEXCOORD', c.shifted(2), (), (Table(np.array([m[r][k] for r in range(3) for k in range(4)], np.float32).view(np.uint32), ob), c.fw_bits()))
    if out == 'Reflection': return B.emit('TEXCOORD', 6 if c.domain == 'world' else 5, (), (NONE, 0))
    k = {'Normal': 1, 'Object': 2, 'Camera': 3, 'Window': 4}[out]; return B.emit('TEXCOORD', c.shifted(k) if k < 4 else k, (), (NONE, c.fw_bits() if k < 4 else 0))

@node('ShaderNodeUVMap')
def _(n, out): return n.b.emit('TEXCOORD', 8, (), (NONE, 0)) if n.node.from_instancer else Ref(n.c.attribute(n.node.uv_map, uv=True).ins, 0, 3)
@node('ShaderNodeVertexColor')
def _(n, out): v = n.c.attribute(n.node.layer_name, 0, (0.0,) * 3, (0.0,)); return Ref(v.ins, 3, 1) if out == 'Alpha' else Ref(v.ins, 0, 3)

@node('ShaderNodeAttribute')
def _(n, out):
    k, name, B = n.node.attribute_type, n.node.attribute_name, n.b; pick = lambda v: Ref(v.ins, 3, 1) if out == 'Alpha' else B.gray(Ref(v.ins, 0, 3), True) if out == 'Fac' else Ref(v.ins, 0, 3)
    if not name: return (1.0,) if out == 'Alpha' else None
    if k != 'GEOMETRY' and name.startswith('["') and name.endswith('"]'): name = name[2:-2]  # the exporter strips custom property paths the same way
    if k == 'LIGHT':
        from .compat import light_attribute
        return light_attribute(n, out, name)
    if k == 'VIEW_LAYER':
        v = scene_property(n.c.scene, name)
        if v is None: n.warn(f'view layer attribute "{name}" was not found; 0 is used'); return None
        n.p.time_dependent = True; return (v[3],) if out == 'Alpha' else (sum(v[:3]) / 3,) if out == 'Fac' else v[:3]
    if k == 'OBJECT' and name in ('color', 'location', 'pass_index'): i = B.emit('OBJINFO', ('location', 'color', 'pass_index').index(name)); return (1.0,) if out == 'Alpha' and name != 'color' else pick(i)
    return pick(n.c.attribute(name, ('GEOMETRY', 'OBJECT', 'INSTANCER').index(k), missing_a=(1.0,) if k == 'GEOMETRY' else (0.0,), fac=out == 'Fac'))

def scene_property(scene, path):
    """View layer attribute lookup: view layer, then scene, then world; custom properties and RNA paths. -> 4 floats or None"""
    if scene is None: return None
    try: import bpy; vl = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
    except Exception: vl = None
    for o in (vl, scene, scene.world):
        if o is None: continue
        for get in (lambda: o[path], lambda: o.path_resolve(path)):
            try: v = get()
            except Exception: continue
            if isinstance(v, (int, float)): return (float(v),) * 3 + (1.0,)
            try: v = [float(x) for x in v]
            except Exception: continue
            if v: return tuple((v + [0.0] * 3)[:3]) + (v[3] if len(v) > 3 else 1.0,)
    return None

@node('ShaderNodeLightPath')
def _(n, out): return (0.0,) if n.c.no_camera and out == 'Is Camera Ray' else n.b.emit('LIGHTPATH', LIGHTPATH.index(out))
@node('ShaderNodeLightFalloff')
def _(n, out): return n.b.emit('FALLOFF', ('Quadratic', 'Linear', 'Constant').index(out), (n('Strength'), n('Smooth')))
@node('ShaderNodeObjectInfo')
def _(n, out):
    k = {'Location': 0, 'Color': 1, 'Alpha': 1, 'Object Index': 2, 'Material Index': 3, 'Random': 4}[out]; v = n.b.emit('OBJINFO', k); return Ref(v.ins, 3, 1) if out == 'Alpha' else Ref(v.ins, 0, 3 if k < 2 else 1)
@node('ShaderNodeParticleInfo')
def _(n, out): k = ['Index', 'Random', 'Age', 'Lifetime', 'Location', 'Size', 'Velocity', 'Angular Velocity'].index(out); return Ref(n.b.emit('PARTICLE', k).ins, 0, 3 if k in (4, 6, 7) else 1)
@node('ShaderNodeHairInfo')
def _(n, out): k = ['Is Strand', 'Intercept', 'Length', 'Thickness', 'Tangent Normal', 'Random'].index(out); return Ref(n.b.emit('HAIRINFO', k).ins, 0, 3 if k == 4 else 1)
@node('ShaderNodePointInfo')
def _(n, out):
    k = ['Position', 'Radius', 'Random'].index(out)
    return Ref(n.b.emit('POINTINFO', k).ins, 0, 3 if k == 0 else 1)
@node('ShaderNodeVolumeInfo')
def _(n, out):
    if n.c.what != 'volume': return None
    v = n.c.attribute(out.lower()); return Ref(v.ins, 0, 3 if out == 'Color' else 1)
@node('ShaderNodeCameraData')
def _(n, out): v = n.b.emit('CAMERA'); return {'View Vector': Ref(v.ins, 0, 3), 'View Z Depth': Ref(v.ins, 3, 1), 'View Distance': Ref(v.ins, 4, 1)}[out]
@node('ShaderNodeFresnel')
def _(n, out): return n.b.emit('FRESNEL', 0, (n('IOR'), n('Normal')))
@node('ShaderNodeLayerWeight')
def _(n, out): return Ref(n.b.emit('LAYERWEIGHT', 0, (n('Blend'), n('Normal'))).ins, 0 if out == 'Fresnel' else 1, 1)
@node('ShaderNodeWireframe')
def _(n, out): return n.b.emit('WIREFRAME', int(n.node.use_pixel_size), (n('Size'),))

def uv_names(n, uv):
    if uv and (uv, 0) not in n.p.attributes: n.p.attributes.append((uv, 0))
    if (uv + '.tangent', 0) not in n.p.attributes: n.p.attributes.append((uv + '.tangent', 0))
    return fnv1a(uv) if uv else 0, fnv1a(uv + '.tangent')
@node('ShaderNodeTangent')
def _(n, out):
    if n.node.direction_type == 'UV_MAP': return n.b.emit('TANGENT', 3, (), uv_names(n, n.node.uv_map))
    return n.b.emit('TANGENT', 'XYZ'.index(n.node.axis), (), (0, 0))
@node('ShaderNodeNormalMap')
def _(n, out):
    sp = ['TANGENT', 'OBJECT', 'WORLD', 'BLENDER_OBJECT', 'BLENDER_WORLD'].index(n.node.space); s = n('Strength')
    if is_const(s) and s[0] <= 0: return n.c.scene_normal()
    old, n.c.relief = n.c.relief, True; c = n('Color'); n.c.relief = old
    return n.b.emit('NORMALMAP', sp | 8 * (getattr(n.node, 'convention', 'OPENGL') == 'DIRECTX'), (c, s), uv_names(n, n.node.uv_map) if sp == 0 else (0, 0))
@node('ShaderNodeBump')
def _(n, out):
    nrm = n('Normal')
    if not n.linked('Height'): return n.c.normal_or_scene(nrm)
    fw = n('Filter Width')
    if not is_const(fw): n.warn('a connected Filter Width is ignored; 0.1 is used'); fw = (.1,)
    return n.c.bump(lambda: n('Height'), max(fw[0], 1e-4), n('Strength'), n('Distance'), nrm, n.node.invert)
@node('ShaderNodeDisplacement')
def _(n, out): return n.b.emit('DISPLACE', int(n.node.space == 'WORLD'), (n('Height'), n('Midlevel'), n('Scale'), n('Normal')))
@node('ShaderNodeVectorDisplacement')
def _(n, out):
    if n.node.space == 'TANGENT' and ('.tangent', 0) not in n.p.attributes: n.p.attributes.append(('.tangent', 0))
    return n.b.emit('DISPLACE', 2 + ('TANGENT', 'OBJECT', 'WORLD').index(n.node.space), (n('Vector'), n('Midlevel'), n('Scale'), (0.0,) * 3))
@node('ShaderNodeBevel')
def _(n, out): n.p.uses_rays = True; return n.b.emit('BEVEL', 0, (n('Radius'), n('Normal')), (n.node.samples,))
@node('ShaderNodeAmbientOcclusion')
def _(n, out):
    n.p.uses_rays = True; ao = n.b.emit('AO', int(n.node.inside) | 2 * n.node.only_local, (n('Distance'), n('Normal')), (n.node.samples,)); return ao if out == 'AO' else n.b.vmath('SCALE', n('Color'), s=ao)
@node('ShaderNodeRaycast')
def _(n, out):
    n.p.uses_rays = True; P = n('Position') if n.linked('Position') else n.c.position(); D = n('Direction') if n.linked('Direction') else n.c.scene_normal(); v = n.b.emit('RAYCAST', int(n.node.only_local), (P, D, n('Length')))
    k = {'Is Hit': (0, 1), 'Self Hit': (1, 1), 'Hit Distance': (2, 1), 'Hit Position': (3, 3), 'Hit Normal': (6, 3)}.get(out)
    if k is None: n.warn('attributes sampled at the hit point are not available; 0 is used'); return None
    return Ref(v.ins, *k)

# --- textures ---
def footprint(v, depth=0):
    """Where a texture coordinate comes from: (source, uv hash, scale) for mip selection. Follows affine steps, ignores small distortions."""
    if is_const(v) or depth > 40: return None
    i = v.ins; a = i.args; m = i.op; best = lambda l: max((f for f in (footprint(x, depth + 1) for x in l) if f), key=lambda f: f[2], default=None); mag = lambda c: max(abs(x) for x in c) if is_const(c) else 1.0
    def scaled(f, s): return None if f is None else (f[0], f[1], f[2] * s)
    if m == 'ATTR': return 1, i.imm[0], 1.0
    if m == 'TEXCOORD': return {0: (3, 0, 1.0), 2: (2 if i.imm[0] == NONE else 4, 0, 1.0), 3: (4, 0, 1.0)}.get(i.mode & 63)
    if m == 'GEOM' and i.mode & 63 == 0: return 4, 0, 1.0
    if m == 'MAPPING': s = a[3]; k = mag(s) if i.mode in (0, 2) else (1 / max(min(abs(x) for x in s), 1e-6) if is_const(s) else 1.0); return scaled(footprint(a[0], depth + 1), k)
    if m in ('VMATH', 'MATH'):
        op = (VMATH_OPS if m == 'VMATH' else MATH_OPS + [''] * 200)[i.mode]
        if op == 'SCALE': return scaled(footprint(a[0], depth + 1), mag(a[3]))
        if op == 'MULTIPLY': return scaled(footprint(a[1], depth + 1), mag(a[0])) if is_const(a[0]) else scaled(footprint(a[0], depth + 1), mag(a[1]))
        if op == 'MULTIPLY_ADD': return best([a[2]]) or scaled(footprint(a[0], depth + 1), mag(a[1]))
        if op == 'DIVIDE': return scaled(footprint(a[0], depth + 1), 1 / max(min(abs(x) for x in a[1]), 1e-6) if is_const(a[1]) else 1.0)
        return best(a[:2]) if op in ('ADD', 'SUBTRACT', 'MINIMUM', 'MAXIMUM') else footprint(a[0], depth + 1) if op in ('FRACTION', 'FRACT', 'MODULO', 'FLOORED_MODULO', 'WRAP', 'PINGPONG', 'ABSOLUTE') else None
    if m == 'COMB3': return best(a)
    if m in ('VROTATE', 'CLAMP', 'CURVES', 'VTRANSFORM'): return footprint(a[0], depth + 1)
    if m == 'MAPRANGE': return scaled(footprint(a[0], depth + 1), abs(_div(a[4][0] - a[3][0], a[2][0] - a[1][0])) if all(is_const(x) for x in a[1:5]) else 1.0)
    if m in ('MIXRGB', 'MIX1', 'MIX3'): return best(a[:2])
    return None

def is_data(image): return image.colorspace_settings.name in ('Non-Color', 'Raw', 'Generic Data') or getattr(image.colorspace_settings, 'is_data', False)
def is_float(image):
    """image.is_float makes Blender decode the whole file; the header is enough for the common formats."""
    if image.has_data or image.source not in ('FILE', 'SEQUENCE', 'TILED'): return image.is_float
    try:
        import bpy
        if image.packed_file: head = bytes(image.packed_file.data[:32])
        else:
            path = bpy.path.abspath(image.filepath_raw, library=image.library)
            if image.source == 'TILED': path = path.replace('<UDIM>', str(image.tiles[0].number))
            with open(path, 'rb') as f: head = f.read(32)
        if head[:8] == b'\x89PNG\r\n\x1a\n': return head[24] == 16
        if head[:3] == b'\xff\xd8\xff' or head[:2] == b'BM': return False
        if head[:4] == b'\x76\x2f\x31\x01' or head[:2] == b'#?': return True
    except Exception: pass
    return image.is_float
def guess_flags(image):
    """What the exporter stores for an image (docs/VM.md): 8-bit files keep their values (so alpha is straight unless the file is marked premultiplied), everything else is linear and premultiplied."""
    return 0 if (is_data(image) or image.colorspace_settings.name in ('sRGB', 'sRGB OETF', 'Linear Rec.709', 'scene_linear', 'Linear', 'Linear BT.709 I-D65')) and not is_float(image) and image.alpha_mode != 'PREMUL' else IMG_PREMUL

def image_word(n, image, user, interp, ext, proj, alpha_linked):
    """-> (immediate for the image word, UDIM table or None)"""
    tiled = image.source == 'TILED'; am = image.alpha_mode; data = is_data(image); slots = None
    if n.c.image_slot is not None:
        slots, fl = n.c.image_slot(image, user, image.colorspace_settings.name, interp, ext, proj)
    else: fl = guess_flags(image)
    smp = (2 if ext == 'CLIP' else {'REPEAT': 0, 'EXTEND': 2, 'MIRROR': 6}[ext]) + (interp == 'Closest'); w = smp << 16 | (fl & IMG_SRGB) << 19 | (1 << 22 if interp in ('Cubic', 'Smart') else 0) | (1 << 23 if ext == 'CLIP' else 0)
    if am == 'NONE' or fl & IMG_OPAQUE: w |= 1 << 24 if am == 'NONE' else 0
    elif not data and am != 'CHANNEL_PACKED': w |= ((2 if alpha_linked else 0) if fl & IMG_PREMUL else 0 if alpha_linked else 1) << 20
    w |= (not fl & IMG_SRGB and image.colorspace_settings.name in ('sRGB', 'sRGB OETF') and not is_float(image)) << 25
    if not tiled:
        if slots is not None: return w | (slots if isinstance(slots, int) else slots[0]) & 0xffff, None
        return ImageSlot(image, user, w), None
    tiles = [t.number for t in image.tiles]
    if slots is not None: return w, Table([len(slots)] + [x for t, s in slots for x in (t, w | s & 0xffff)])
    return w, ('tiles', [ImageSlot(image, user, w, t) for t in tiles], tiles)

NO_IMAGE = (1.0, 0.0, 1.0)  # as in Cycles. It is not only seen: an empty image node in front of a normal map or a mix decides how the surface looks

@node('ShaderNodeTexImage')
def _(n, out):
    im = n.node.image; B = n.b
    if im is None: return (1.0,) if out == 'Alpha' else NO_IMAGE
    uv = n.vec('Vector', lambda: Ref(n.c.attribute('', uv=True).ins, 0, 3)); proj = ['FLAT', 'BOX', 'SPHERE', 'TUBE'].index(n.node.projection)
    key = ('image', n.node.as_pointer(), n.sc.ids); r = n.c.memo.get(key)
    if r is None: r = n.c.memo[key] = image_word(n, im, n.node.image_user, n.node.interpolation, n.node.extension, n.node.projection, n.out_linked('Alpha'))
    w, t = r; f = footprint(uv) if proj < 2 else None; src, h, sc = f or (0, 0, 0.0)
    if isinstance(t, tuple): t = TileTable(t[1], t[2])
    v = B.emit('TEX_IMAGE', proj, (uv,), (w, f2w(n.node.projection_blend), NONE if t is None else t, src | 8 * n.c.relief, h, f2w(sc))); return Ref(v.ins, 3, 1) if out == 'Alpha' else Ref(v.ins, 0, 3)

class TileTable(Table):
    """UDIM table whose texture slots are patched by the exporter."""
    __slots__ = ('slots',)
    def __init__(self, slots, tiles): super().__init__([len(tiles)] + [x for t, s in zip(tiles, slots) for x in (t, s.word)]); self.slots = slots
    def key(self): return 'tiles', tuple(s.key() for s in self.slots)

@node('ShaderNodeTexEnvironment')
def _(n, out):
    im = n.node.image
    if im is None: return NO_IMAGE
    d = n.vec('Vector', n.c.position); w, t = image_word(n, im, n.node.image_user, n.node.interpolation, 'REPEAT', 'ENVIRONMENT', False); return Ref(n.b.emit('TEX_ENV', int(n.node.projection == 'MIRROR_BALL'), (d,), (w,)).ins, 0, 3)

def dims(n, p='noise_dimensions'): return ('1D', '2D', '3D', '4D').index(getattr(n.node, p))
def w_in(n, d): return n('W') if d in (0, 3) else (0.0,)
Z3 = (0.0,) * 3

@node('ShaderNodeTexNoise')
def _(n, out):
    d = dims(n); t = NOISE_TYPES.index(n.node.noise_type); col = n.out_linked('Color'); v = n.vec() if d else Z3
    r = n.b.emit('TEX_NOISE', d | t << 2 | 32 * (n.node.normalize and t == 1) | 64 * col, (v, w_in(n, d), n('Scale'), n('Detail'), n('Roughness'), n('Lacunarity'), n('Offset') if t in (2, 3, 4) else (0.0,), n('Gain') if t in (2, 3) else (0.0,), n('Distortion')))
    return Ref(r.ins, 1, 3) if out == 'Color' else Ref(r.ins, 0, 1)
@node('ShaderNodeTexVoronoi')
def _(n, out):
    d = dims(n, 'voronoi_dimensions'); f = VORONOI_FEATURES.index(n.node.feature); m = VORONOI_METRICS.index(n.node.distance) if f < 3 and d else 0; v = n.vec() if d else Z3; fr = f != 4
    r = n.b.emit('TEX_VORONOI', d | f << 2 | m << 5 | 128 * bool(n.node.normalize and fr), (v, w_in(n, d), n('Scale'), n('Detail') if fr else (0.0,), n('Roughness') if fr else (0.5,), n('Lacunarity') if fr else (2.0,), n('Smoothness') if f == 2 else (0.0,), n('Exponent') if m == 3 else (.5,), n('Randomness')))
    return {'Distance': Ref(r.ins, 0, 1), 'Color': Ref(r.ins, 1, 3), 'Position': Ref(r.ins, 4, 3), 'W': Ref(r.ins, 7, 1), 'Radius': Ref(r.ins, 0, 1)}[out]
@node('ShaderNodeTexWave')
def _(n, out):
    ring = n.node.wave_type == 'RINGS'; d = ('X', 'Y', 'Z', 'SPHERICAL').index(n.node.rings_direction) if ring else ('X', 'Y', 'Z', 'DIAGONAL').index(n.node.bands_direction)
    return n.b.emit('TEX_WAVE', int(ring) | d << 1 | ('SIN', 'SAW', 'TRI').index(n.node.wave_profile) << 3, (n.vec(), n('Scale'), n('Distortion'), n('Detail'), n('Detail Scale'), n('Detail Roughness'), n('Phase Offset')))
@node('ShaderNodeTexMagic')
def _(n, out): c = n.b.emit('TEX_MAGIC', min(max(n.node.turbulence_depth, 0), 10), (n.vec(), n('Scale'), n('Distortion'))); return c if out == 'Color' else n.b.gray(c, True)
@node('ShaderNodeTexChecker')
def _(n, out): f = n.b.emit('TEX_CHECKER', 0, (n.vec(), n('Scale'))); return f if out == 'Fac' else n.b.mixrgb('MIX', f, n('Color2'), n('Color1'))
@node('ShaderNodeTexBrick')
def _(n, out):
    r = n.b.emit('TEX_BRICK', 0, (n.vec(), n('Scale'), n('Mortar Size'), n('Mortar Smooth'), n('Bias'), n('Brick Width'), n('Row Height')), (f2w(n.node.offset), n.node.offset_frequency, f2w(n.node.squash), n.node.squash_frequency)); f = Ref(r.ins, 1, 1)
    return f if out == 'Fac' else n.b.mixrgb('MIX', f, n.b.mixrgb('MIX', Ref(r.ins, 0, 1), n('Color1'), n('Color2')), n('Mortar'))
@node('ShaderNodeTexGradient')
def _(n, out): return n.b.emit('TEX_GRADIENT', GRADIENTS.index(n.node.gradient_type), (n.vec(),))
@node('ShaderNodeTexWhiteNoise')
def _(n, out): d = dims(n); r = n.b.emit('TEX_WHITENOISE', d, (n('Vector') if d else Z3, w_in(n, d))); return Ref(r.ins, 0, 1) if out == 'Value' else Ref(r.ins, 1, 3)
@node('ShaderNodeTexGabor')
def _(n, out):
    d3 = n.node.gabor_type == '3D'; r = n.b.emit('TEX_GABOR', int(d3), (n.vec(), n('Scale'), n('Frequency'), n('Anisotropy'), (0.0,) if d3 else n('Orientation 2D'), n('Orientation 3D') if d3 else (0.0, 0.0, 1.0))); return Ref(r.ins, ('Value', 'Phase', 'Intensity').index(out), 1)
_sky_cache = {}
@node('ShaderNodeTexSky')
def _(n, out):
    s = n.node; k = s.sky_type
    a = (k, tuple(s.sun_direction), s.turbidity, s.ground_albedo) if k in ('PREETHAM', 'HOSEK_WILKIE') else (k, s.sun_disc, s.sun_size, s.sun_intensity, s.sun_elevation, s.sun_rotation, s.altitude, s.air_density, s.aerosol_density, s.ozone_density)
    t = _sky_cache.get(a)
    if t is None:
        if len(_sky_cache) > 8: _sky_cache.clear()
        t = _sky_cache[a] = T.sky_preetham(a[1], a[2]) if k == 'PREETHAM' else T.sky_hosek(*a[1:]) if k == 'HOSEK_WILKIE' else T.sky_scattering(k == 'MULTIPLE_SCATTERING', *a[1:])
    v = n('Vector') if n.linked('Vector') else n.c.generated(); return n.b.emit('TEX_SKY', 0, (n.mapped(v),), (Table(t),))
@node('ShaderNodeTexIES')
def _(n, out):
    text = None; s = n.node
    if s.mode == 'INTERNAL': text = s.ies.as_string() if s.ies is not None else None
    elif s.filepath:
        try:
            import bpy
            with open(bpy.path.abspath(s.filepath, library=n.sc.tree.library), encoding='latin-1') as f: text = f.read()
            n.p.ies.append(s.filepath)
        except OSError: pass
    t = T.ies_table(text) if text else None
    if t is None: n.warn('IES file missing or unreadable; a uniform profile is used'); return n('Strength')
    d = n('Vector') if n.linked('Vector') else n.b.emit('TEXCOORD', 9, (), (NONE, 0)); return n.b.emit('TEX_IES', 0, (n.mapped(d), n('Strength')), (Table(t),))
@node('ShaderNodeUVAlongStroke')
def _(n, out): n.warn('only exists for Freestyle lines; the UV map is used'); return Ref(n.c.attribute('', uv=True).ins, 0, 3)
@node('ShaderNodeScript')
def _(n, out): n.warn('OSL scripts are not supported; the first connected input is passed through'); return n.c.passthrough(n, socket(n.node.outputs, out))
@node('ShaderNodeLightEvaluation', 'ShaderNodeShadowRaycast', 'ShaderNodeLightInfo')
def _(n, out):
    from .compat import light_node
    return light_node(n, out)

@node('ShaderNodeShaderToRGB')
def _(n, out):
    """Compile native Shader to RGB into Tambora NPR VM math and ray queries."""
    state = getattr(n.c, 'npr', None)
    if state is not None:
        n.p.npr_key = state
        if state.enabled and n.c.what in ('surface', 'alpha'):
            from .npr import convert
            return convert(n, out, state)
    # Legacy unlit fallback when disabled or compiling a non-surface program.
    if state is None:
        n.warn('Shader to RGB has no light snapshot; using the unlit surface colour')
    acc = []; flat_color(n.c, n.sc, n.node, n.node.inputs[0], (1.0,), acc); B = n.b; c, a = Z3, (0.0,)
    for w, col, al in acc: c = B.vmath('ADD', c, B.vmath('SCALE', col, s=w)); a = B.math('ADD', a, B.math('MULTIPLY', w, al))
    return c if out == 'Color' else a if acc else (1.0,)
def flat_color(c, sc, node, s, w, acc, depth=0):
    l = sc.links.get(s.as_pointer())
    if l is None or depth > 64: return
    node, out = l.from_node, l.from_socket; t = node.bl_idname
    if node.mute:
        for il in node.internal_links:
            if il.to_socket == out and il.from_socket.type == 'SHADER': flat_color(c, sc, node, il.from_socket, w, acc, depth + 1)
        return
    if t == 'NodeReroute': return flat_color(c, sc, node, node.inputs[0], w, acc, depth + 1)
    if t == 'NodeGroupInput': s2 = socket(sc.group.inputs, out.identifier) if sc.parent else None; return flat_color(c, sc.parent, sc.group, s2, w, acc, depth + 1) if s2 else None
    if is_group(node): g = c.group_output(node, out); return flat_color(c, sc.sub(node), *g, w, acc, depth + 1) if g else None
    n = N(c, sc, node)
    if t == 'ShaderNodeAddShader': [flat_color(c, sc, node, n.sock(i), w, acc, depth + 1) for i in ('Shader', 'Shader_001')]; return
    if t == 'ShaderNodeMixShader':
        f = c.b.clamp01(n('Fac')); flat_color(c, sc, node, n.sock('Shader'), c.b.math('MULTIPLY', w, c.b.math('SUBTRACT', (1.0,), f)), acc, depth + 1); flat_color(c, sc, node, n.sock('Shader_001'), c.b.math('MULTIPLY', w, f), acc, depth + 1); return
    if t == 'ShaderNodeBsdfTransparent': return
    if t == 'ShaderNodeBsdfPrincipled': acc.append((w, c.b.vmath('ADD', n('Base Color'), c.b.vmath('SCALE', n('Emission Color'), s=n('Emission Strength'))), n('Alpha'))); return
    s = n.sock('Color') or n.sock('Base Color')
    if s is not None: col = n(s.identifier); acc.append((w, c.b.vmath('SCALE', col, s=n('Strength')) if n.sock('Strength') is not None else col, (1.0,)))


# --- closures ---------------------------------------------------------------------------------------------------------
def simple(n, w, region, op, mode, args, flags=0):
    if n.c.what != 'surface': return
    n.p.flags |= flags; n.c.closure(region, w, op, mode, args)
def tangent_in(n, aniso):
    """Tangent input: unused without anisotropy; the object's own tangent when nothing is connected."""
    if is_const(aniso) and aniso[0] == 0: return Z3
    return n('Tangent') if n.linked('Tangent') else n.b.emit('GEOM', 2, (), (0,))

@closure('ShaderNodeBsdfDiffuse')
def _(n, w, r): simple(n, w, r, 'CL_DIFFUSE', 0, (n('Color'), n('Roughness'), n('Normal')))
@closure('ShaderNodeBsdfTranslucent')
def _(n, w, r): simple(n, w, r, 'CL_TRANSLUCENT', 0, (n('Color'), n('Normal')))
@closure('ShaderNodeBsdfAnisotropic', 'ShaderNodeBsdfGlossy')
def _(n, w, r):
    a = n('Anisotropy'); d = n.node.distribution
    simple(n, w, r, 'CL_GLOSSY', DISTRIBUTIONS[d], (n('Color'), n('Roughness'), a, n('Rotation'), n('Normal'), tangent_in(n, a)))
@closure('ShaderNodeBsdfMetallic')
def _(n, w, r):
    a = n('Anisotropy'); ph = n.node.fresnel_type == 'PHYSICAL_CONDUCTOR'; simple(n, w, r, 'CL_METALLIC', DISTRIBUTIONS[n.node.distribution] | 4 * ph, (n('IOR') if ph else n('Base Color'), n('Extinction') if ph else n('Edge Tint'), n('Roughness'), a, n('Rotation'), n('Normal'), tangent_in(n, a), n('Thin Film Thickness'), n('Thin Film IOR')))
@closure('ShaderNodeBsdfGlass')
def _(n, w, r):
    a = n('Anisotropy'); i = n('IOR'); n.p.ior = i[0] if is_const(i) else 1.5; simple(n, w, r, 'CL_GLASS', DISTRIBUTIONS[n.node.distribution], (n('Color'), n('Roughness'), a, n('Rotation'), n('Normal'), tangent_in(n, a), i, n('Thin Film Thickness'), n('Thin Film IOR')), MAT_REFRACTS)
@closure('ShaderNodeBsdfRefraction')
def _(n, w, r): i = n('IOR'); n.p.ior = i[0] if is_const(i) else 1.45; simple(n, w, r, 'CL_REFRACT', DISTRIBUTIONS[n.node.distribution], (n('Color'), n('Roughness'), i, n('Normal')), MAT_REFRACTS)
@closure('ShaderNodeBsdfTransparent')
def _(n, w, r): n.c.transparent(r, w, n('Color'))
@closure('ShaderNodeBsdfSheen')
def _(n, w, r): simple(n, w, r, 'CL_SHEEN', int(n.node.distribution == 'ASHIKHMIN'), (n('Color'), n('Roughness'), n('Normal')))
@closure('ShaderNodeBsdfToon')
def _(n, w, r): simple(n, w, r, 'CL_TOON', int(n.node.component == 'GLOSSY'), (n('Color'), n('Size'), n('Smooth'), n('Normal')))
@closure('ShaderNodeBsdfHair')
def _(n, w, r): simple(n, w, r, 'CL_HAIR', int(n.node.component == 'Transmission'), (n('Color'), n('Offset'), n('RoughnessU'), n('RoughnessV'), n('Tangent')))
@closure('ShaderNodeBsdfHairPrincipled')
def _(n, w, r):
    if n.c.what != 'surface': return
    h = n.node.model == 'HUANG'; p = ['ABSORPTION', 'MELANIN', 'COLOR'].index(n.node.parametrization)
    if h: n.warn('the Huang hair model is rendered with the Chiang model')
    rnd = n('Random') if n.linked('Random') else Ref(n.b.emit('HAIRINFO', 5).ins, 0, 1)
    simple(n, w, r, 'CL_HAIR_PRINCIPLED', p | 4 * h, (n('Color'), n('Melanin'), n('Melanin Redness'), n('Tint'), n('Absorption Coefficient'), n('Roughness'), n('Roughness') if h else n('Radial Roughness'), (0.0,) if h else n('Coat'), n('IOR'), n('Offset'), n('Random Color') if p == 1 else (0.0,), n('Random Roughness'), rnd))
@closure('ShaderNodeSubsurfaceScattering')
def _(n, w, r): simple(n, w, r, 'CL_SSS', SSS_METHODS[n.node.falloff], (n('Color'), n('Scale'), n('Radius'), n('IOR'), n('Roughness'), n('Anisotropy'), n('Normal')), MAT_SSS)
@closure('ShaderNodeBsdfRayPortal')
def _(n, w, r): n.warn('ray portals are rendered as transparent surfaces'); n.c.transparent(r, w, n('Color'))
@closure('ShaderNodeEmission', 'ShaderNodeBackground')
def _(n, w, r):
    if n.c.what in ('surface', 'volume'): n.c.emission(r, w, n('Color'), n('Strength'))
@closure('ShaderNodeHoldout')
def _(n, w, r): simple(n, w, r, 'CL_HOLDOUT', 0, ())
@closure('ShaderNodeEeveeSpecular')
def _(n, w, r):
    n.warn('the Eevee Specular BSDF is converted to diffuse plus glossy'); t = n('Transparency'); n.c.transparent(r, w, n.b.fit(t, 3)); w = n.c.weight(w, n.b.math('SUBTRACT', (1.0,), t))
    if n.c.what == 'surface': simple(n, w, r, 'CL_DIFFUSE', 0, (n('Base Color'), (0.0,), n('Normal'))); simple(n, w, r, 'CL_GLOSSY', 1, (n('Specular'), n('Roughness'), (0.0,), (0.0,), n('Normal'), Z3)); n.c.emission(r, w, n('Emissive Color'), (1.0,))
@closure('ShaderNodeLightAccumulation')
def _(n, w, r):
    if n.c.what == 'surface':
        from .compat import accumulation
        n.c.emission(r, w, accumulation(n), (1.,))

@closure('ShaderNodeBsdfPrincipled')
def _(n, w, r):
    c, B = n.c, n.b; alpha = n('Alpha')
    if c.what == 'alpha':
        a = B.math('SUBTRACT', (1.0,), B.clamp01(alpha)); return None if is_zero(a) else c.transparent(r, c.weight(w, a), (1.0,) * 3)
    if c.what != 'surface':
        return
    if not (is_const(alpha) and alpha[0] >= 1): n.p.flags |= MAT_HAS_ALPHA
    def off(name): v = n.get(name, (0.0,)); return is_const(v) and v[0] <= 0
    unused = set()  # inputs of layers that are switched off are not evaluated
    if off('Coat Weight'): unused |= {'Coat Roughness', 'Coat IOR', 'Coat Tint', 'Coat Normal'}
    if off('Sheen Weight'): unused |= {'Sheen Roughness', 'Sheen Tint'}
    if off('Subsurface Weight'): unused |= {'Subsurface Radius', 'Subsurface Scale', 'Subsurface IOR', 'Subsurface Anisotropy'}
    if off('Transmission Weight'): unused |= {'Transmission Dispersion Scale', 'Transmission Dispersion Abbe Number'}
    elif off('Transmission Dispersion Scale'): unused.add('Transmission Dispersion Abbe Number')
    if off('Anisotropic'): unused |= {'Anisotropic Rotation', 'Tangent'}
    if off('Thin Film Thickness'): unused.add('Thin Film IOR')
    if off('Emission Strength') or is_zero(n('Emission Color')): unused |= {'Emission Color', 'Emission Strength'}
    neutral = {'Coat Roughness': (.03,), 'Coat IOR': (1.5,), 'Coat Tint': (1.0,) * 3, 'Sheen Roughness': (.5,), 'Sheen Tint': (1.0,) * 3, 'Subsurface Radius': (1.0, .2, .1), 'Subsurface Scale': (.005,), 'Subsurface IOR': (1.4,), 'Transmission Dispersion Abbe Number': (20.0,), 'Thin Film IOR': (1.33,)}; args = []
    for name, k in PRINCIPLED:
        if name in unused: args.append(neutral.get(name, (0.0,) * k))
        elif name == 'Tangent': args.append(tangent_in(n, (1.0,)))
        elif n.sock(name) is None: args.append((0.0,) * k)
        else: args.append(B.fit(n(name), k))
    mode = int(n.node.distribution == 'MULTI_GGX') | SSS_METHODS[n.node.subsurface_method] << 1
    if not off('Transmission Weight'): n.p.flags |= MAT_REFRACTS; i = n('IOR'); n.p.ior = i[0] if is_const(i) else 1.5
    if not off('Subsurface Weight'): n.p.flags |= MAT_SSS
    if 'Emission Strength' not in unused:
        n.p.flags |= MAT_EMISSIVE; plain = all(is_const(n.get(x, (0.0,))) and n.get(x, (0.0,))[0] == v for x, v in (('Alpha', 1), ('Coat Weight', 0), ('Sheen Weight', 0))); c.emitted.append((w, n('Emission Color'), n('Emission Strength')) if plain else None)
    if is_const(n('Base Color')): n.p.view_color = n('Base Color')
    c.lobes += 1 + (not off('Metallic')) + (not off('Coat Weight')) + (not off('Sheen Weight')) + 2 * (not off('Transmission Weight')); thin = n.get('Thin Wall', (0.0,))
    if is_const(thin):
        if thin[0] > 0: mode |= 8; n.p.flags |= MAT_THIN
        c.closure(r, w, 'CL_PRINCIPLED', mode, args)
    else:  # connected switch: both versions, weighted by it
        t = B.math('GREATER_THAN', thin, (0.0,)); c.closure(r, c.weight(w, t), 'CL_PRINCIPLED', mode | 8, args); c.closure(r, c.weight(w, B.math('SUBTRACT', (1.0,), t)), 'CL_PRINCIPLED', mode, args); n.p.flags |= MAT_THIN

# volumes
def phase(n):
    k = n.node.phase; a, b = {'HENYEY_GREENSTEIN': ('Anisotropy', None), 'FOURNIER_FORAND': ('IOR', 'Backscatter'), 'DRAINE': ('Anisotropy', 'Alpha'), 'RAYLEIGH': (None, None), 'MIE': ('Diameter', None)}[k]; return PHASES.index(k), n(a) if a else (0.0,), n(b) if b else (0.0,)
@closure('ShaderNodeVolumeAbsorption')
def _(n, w, r):
    if n.c.what == 'volume': n.c.closure(r, w, 'CL_VOL_ABSORB', 0, (n('Color'), n('Density')))
@closure('ShaderNodeVolumeScatter')
def _(n, w, r):
    if n.c.what == 'volume': k, a, b = phase(n); n.c.closure(r, w, 'CL_VOL_SCATTER', k, (n('Color'), n('Density'), a, b))
@closure('ShaderNodeVolumeCoefficients')
def _(n, w, r):
    if n.c.what == 'volume':
        k, a, b = phase(n); e = n('Emission Coefficients'); n.c.closure(r, w, 'CL_VOL_COEFF', k, (n('Absorption Coefficients'), n('Scatter Coefficients'), e, a, b)); n.c.emitted += [] if is_zero(e) else [None]
@closure('ShaderNodeVolumePrincipled')
def _(n, w, r):
    if n.c.what != 'volume': return
    h = []
    for s in ('Density Attribute', 'Color Attribute', 'Temperature Attribute'):
        name = n.sock(s).default_value if n.sock(s) is not None else ''
        if s == 'Temperature Attribute' and is_zero(n('Blackbody Intensity')): name = ''
        if name and name not in n.p.volume_attributes: n.p.volume_attributes.append(name)
        h.append(fnv1a(name) if name else 0)
    if not (is_zero(n('Emission Strength')) and is_zero(n('Blackbody Intensity'))): n.c.emitted.append(None)
    n.c.closure(r, w, 'CL_VOL_PRINCIPLED', 0, (n('Color'), n('Density'), n('Anisotropy'), n('Absorption Color'), n('Emission Strength'), n('Emission Color'), n('Blackbody Intensity'), n('Blackbody Tint'), n('Temperature')), h)


# ---------------------------------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------------------------------
class Linker:
    """Collects entry points, then appends tables (shared between programs) and resolves placeholders."""
    def __init__(self, prog): self.prog, self.words, self.tables, self.images = prog, [], [], []
    def add(self, name, builder, coarse=None):
        """coarse: the twin of a surface program; both follow one OP_COARSE"""
        g = builder.generate()
        if g is None: return False
        w, t, im = g; h = coarse.generate() if coarse is not None else None
        if h is not None: n = len(w); w = [OPS['COARSE'].num | 2 << 24, n] + w + h[0]; t = [(a + 2, x) for a, x in t] + [(a + 2 + n, x) for a, x in h[1]]; im = [(a + 2, x) for a, x in im] + [(a + 2 + n, x) for a, x in h[2]]
        base = len(self.words); self.prog.entries[name] = base; self.words += w; self.tables += [(base + a, x) for a, x in t]; self.images += [(base + a, x) for a, x in im]; return True
    def finish(self):
        parts, at, where, p = [np.array(self.words, np.uint32)], len(self.words), {}, self.prog
        for a, t in self.tables:
            k = t.key()
            if k not in where:
                where[k] = at; parts.append(t.words); p.objects += [(t.patch, at)] if t.patch is not None else []
                if isinstance(t, TileTable): self.images += [(at + 2 + 2 * i, s) for i, s in enumerate(t.slots)]
                at += len(t.words)
            parts[0][a] = where[k] - a
        p.images = [(s.image, s.user, a) + (() if s.tile is None else (s.tile,)) for a, s in self.images]; p.code = np.concatenate(parts); return p


def _tree(block, kind, prog):
    """(node tree, owner to keep alive)"""
    t = getattr(block, 'node_tree', None)
    if t is None: return None, None
    if not needs_inlining(t): return t, None
    import bpy
    out = {'material': 'ShaderNodeOutputMaterial', 'world': 'ShaderNodeOutputWorld', 'light': 'ShaderNodeOutputLight'}[kind]
    if any(n.bl_idname == out and getattr(n, 'target', 'ALL') == 'CYCLES' for n in t.nodes): prog.warn('node trees with loops or closures use the output for all engines, not the Cycles one')
    try: i = getattr(bpy.types.InlineShaderNodes, 'from_' + kind)(block); return i.node_tree, i
    except Exception as e: prog.warn(f'loops, closures and switches could not be expanded ({e})'); return t, None

def _scene(scene):
    if scene is not None: return scene
    try: import bpy; return bpy.context.scene
    except Exception: return None

class _Deep:
    """Node chains recurse a few Python frames per node."""
    def __enter__(self): self.old = sys.getrecursionlimit(); sys.setrecursionlimit(max(self.old, 20000))
    def __exit__(self, *a): sys.setrecursionlimit(self.old)

def _constant(f, *v): return all(is_const(x) for x in v if x is not None)

def compile_material(mat, image_slot=None, scene=None, npr=None):
    """Compiles a material (None: Blender's default surface). See Program for the result."""
    p = Program(); c = Compiler(p, 'surface', image_slot, _scene(scene)); c.npr = npr; L = Linker(p)
    with _Deep():
        tree, keep = _tree(mat, 'material', p) if mat is not None else (None, None); out = active_output(tree, 'ShaderNodeOutputMaterial') if tree is not None else None
        if tree is not None and npr is not None:
            from .compat import material_output
            out = material_output(tree) or out
        if tree is None:
            r = c.begin('surface'); col = tuple(mat.diffuse_color)[:3] if mat is not None else (.8,) * 3; args = [(col if k == 'Base Color' else {'Roughness': (.5,), 'IOR': (1.5,), 'Alpha': (1.0,), 'Specular IOR Level': (.5,), 'Specular Tint': (1.0,) * 3}.get(k, (0.0,) * n)) for k, n in PRINCIPLED]
            c.closure(r, None, 'CL_PRINCIPLED', 3, args); c.lobes = 2; p.view_color = col; L.add('surface', c.b)
        elif out is not None:
            sc = Scope(tree); n = N(c, sc, out); method = getattr(mat, 'displacement_method', 'BUMP'); disp = n.linked('Displacement')
            r = c.begin('surface')
            if disp and method in ('BUMP', 'BOTH'): bump_from_displacement(c, n, r, method == 'BOTH')
            c.shader(sc, out, n.sock('Surface'), None, r); p.flags &= ~MAT_HAS_ALPHA
            if not n.linked('Surface') and n.linked('Volume'): c.closure(r, None, 'CL_TRANSPARENT', 0, ((1.0,) * 3,))  # volume only: the boundary is invisible
            _aovs(c, sc, r); full = c.b; lobes = c.lobes; em = c.emitted; c.emitted = []; twin = None
            if c.bumps:  # behind a rough bounce bump detail averages out; the renderer then runs this twin (OP_COARSE)
                c.coarse = True; r = c.begin('surface')
                if disp and method in ('BUMP', 'BOTH'): bump_from_displacement(c, n, r, method == 'BOTH')
                c.shader(sc, out, n.sock('Surface'), None, r); p.flags &= ~MAT_HAS_ALPHA; twin = c.b; c.coarse = False; c.emitted = []
            L.add('surface', full, twin)
            r = c.begin('alpha'); c.shader(sc, out, n.sock('Surface'), None, r)
            if not n.linked('Surface') and n.linked('Volume'): c.closure(r, None, 'CL_TRANSPARENT', 0, ((1.0,) * 3,))
            if L.add('alpha', c.b): p.flags |= MAT_HAS_ALPHA
            c.lobes = lobes; c.emitted = em
            if em: _emission(p, em)
            if p.flags & MAT_SPATIAL_EMISSION and _fixed(full): p.flags |= MAT_EMISSION_FIXED
            if disp and method in ('DISPLACEMENT', 'BOTH'):
                r = c.begin('displacement'); v = n('Displacement')
                if not is_zero(v): c.b.emit('OUT3', 0, (v,), region=r); L.add('displacement', c.b)
            if n.linked('Volume'):
                _volume(c, n, sc, out, L, mat)
                if not n.linked('Surface') and p.flags & MAT_HAS_VOLUME: p.flags |= MAT_VOLUME_ONLY  # rays meet only the medium, never this surface
        else: p.warn('no material output for Cycles; the surface is black')
        if getattr(getattr(mat, 'cycles', None), 'emission_sampling', 'AUTO') == 'NONE': p.flags |= MAT_NO_LIGHT_SAMPLING
        p.maxLobes = max(c.lobes, 1)
        r = L.finish()
        if npr is not None:
            from .npr_surface import annotate
            try:
                r = annotate(r, c, mat, tree, out)
            except (ValueError, KeyError, AttributeError, IndexError, TypeError, OverflowError, RuntimeError) as exc:
                p.warn(f'NPR secondary surface fallback: {exc}')
        del keep
        return r

def _volume(c, n, sc, out, L, block):
    p = c.prog; em = c.emitted; c.emitted = []; r = c.begin('volume'); flags = p.flags; c.shader(sc, out, n.sock('Volume'), None, r); p.flags = flags
    if L.add('volume', c.b):
        p.flags |= MAT_HAS_VOLUME; used = {i.op for i in c.b.schedule() if isinstance(i, Ins)}
        if 'LIGHTPATH' not in used and (not used & SPATIAL or getattr(getattr(block, 'cycles', None), 'homogeneous_volume', False)): p.flags |= MAT_HOMOGENEOUS_VOLUME  # evaluated once at load, so it must not depend on the ray
        if not used & {'CL_VOL_ABSORB', 'CL_VOL_SCATTER', 'CL_VOL_PRINCIPLED', 'CL_VOL_COEFF'}: p.flags |= MAT_VOLUME_NO_EXTINCTION  # only these four give a medium absorption or scattering (vm.glsl); emission alone dims no ray
        if 'LIGHTPATH' in used:  # the same program for every other ray: when nothing is left of it, only camera rays see the medium (haze for the picture alone)
            c.no_camera = True; r = c.begin('volume'); flags = p.flags; c.shader(sc, out, n.sock('Volume'), None, r); p.flags = flags; c.no_camera = False
            if c.b.generate() is None: p.flags |= MAT_VOLUME_CAMERA_ONLY
    c.emitted = em

def _emission(p, em):
    tot = [0.0] * 3
    for e in em:
        if e is None or not _constant(None, *e): p.flags |= MAT_SPATIAL_EMISSION; p.emission = None; return
        w = 1.0 if e[0] is None else e[0][0]; tot = [tot[i] + w * e[1][i] * e[2][0] for i in range(3)]
    p.emission = tuple(tot)

def bump_from_displacement(c, n, region, moved=False):
    """Displacement output rendered as bump: the surface program starts by replacing the shading normal. moved: the vertices are displaced too, so the height is read on the surface before that."""
    if moved: c.b.epoch = c.b.emit('SETNORMAL', 1, ((0.0,) * 3,), region=region); c.epoch = 2
    N0 = c.scene_normal(); v = c.bump(lambda: c.b.vmath('DOT_PRODUCT', n('Displacement'), N0), .1, (1.0,), (1.0,), N0)
    if isinstance(v, Ref) and v.ins.op == 'GEOM' and not moved: return
    i = c.b.emit('SETNORMAL', 0, (v,), region=region); c.b.epoch = i; c.epoch = 1

def _aovs(c, sc, region):
    """AOV outputs run in the surface program."""
    for x in sc.tree.nodes:
        if x.bl_idname == 'ShaderNodeOutputAOV' and not x.mute and x.aov_name: n = N(c, sc, x); c.b.emit('AOV', 0, (n('Color'), n('Value')), (fnv1a(x.aov_name),), region=region); c.prog.aovs.append(x.aov_name)

def compile_world(world, image_slot=None, scene=None):
    """Surface program (emission of the sky, Generated = direction) and volume program of a world."""
    p = Program(); c = Compiler(p, 'world', image_slot, _scene(scene)); L = Linker(p)
    with _Deep():
        tree, keep = _tree(world, 'world', p) if world is not None else (None, None); out = active_output(tree, 'ShaderNodeOutputWorld') if tree is not None else None; r = c.begin('surface')
        if tree is None:
            col = tuple(float(x) for x in world.color) if world is not None else (0.0,) * 3; p.emission = col; c.emission(r, None, col, (1.0,)); L.add('surface', c.b)
        elif out is not None:
            sc = Scope(tree); n = N(c, sc, out); c.shader(sc, out, n.sock('Surface'), None, r); L.add('surface', c.b); _emission(p, c.emitted)
            if n.linked('Volume'): _volume(c, n, sc, out, L, world)
        r = L.finish(); del keep; return r

def compile_light(light, image_slot=None, scene=None):
    """Surface program whose emission multiplies the light's radiance. No entry point when the light has no nodes or they change nothing."""
    p = Program(); c = Compiler(p, 'light', image_slot, _scene(scene)); L = Linker(p)
    with _Deep():
        use = light is not None and getattr(light, 'use_nodes', False); tree, keep = _tree(light, 'light', p) if use else (None, None); out = active_output(tree, 'ShaderNodeOutputLight') if tree is not None else None
        if out is not None:
            sc = Scope(tree); n = N(c, sc, out); r = c.begin('surface'); c.shader(sc, out, n.sock('Surface'), None, r); _emission(p, c.emitted)
            if p.emission != (1.0, 1.0, 1.0):
                if not L.add('surface', c.b): c.begin('surface'); c.closure(c.b.root, None, 'CL_EMISSION', 0, (Z3, (0.0,))); L.add('surface', c.b)  # a light without emission is black
        elif tree is not None: p.warn('no light output for Cycles; the light is used without nodes')
        r = L.finish(); del keep; return r


def disassemble(p, entry='surface'):
    """Readable listing of a program, for debugging."""
    num = {o.num: o for o in OPS.values()}; pc = p.entries[entry]; out = []
    if pc is None: return ''
    while True:
        w = int(p.code[pc]); o = num[w & 255]; closure = o.closure; head = 2 if closure else 1; mode = int(p.code[pc + 1]) >> 24 if closure else w >> 16 & 255; at = pc + head; regs = [int(p.code[at + i // 4]) >> 8 * (i % 4) & 255 for i in range(len(o.args))]; k = at + o.owords; a = []
        for r, n in zip(regs, o.args): a.append(f'r{r}' if r != 255 else '(' + ' '.join(f'{x:.4g}' for x in p.code[k:k + n].view(np.float32)) + ')'); k += n
        imm = [int(x) for x in p.code[k:k + o.imm]] if o.name != 'JZERO' else [int(p.code[pc + 1])]
        out.append(f'{pc:5d} {o.name:14s} ' + (f'r{w >> 8 & 255}.{o.dst} = ' if o.dst else '') + (f'w{w >> 16 & 255} ' if closure and w >> 16 & 255 != 255 else '') + f'm{mode} ' + ' '.join(a) + (f' imm {imm}' if imm else ''))
        if o.name == 'END': return '\n'.join(out)
        pc += 2 + o.owords + o.cwords + o.imm if closure else w >> 24
