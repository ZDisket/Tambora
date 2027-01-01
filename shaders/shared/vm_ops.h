// Material VM opcodes. addon/tambora/vm.py parses this file, so compiler and interpreter cannot disagree about numbers or word counts.
// After each number: `// dst | operands | imm : notes`. dst = result registers, operands = component count of each operand, imm = extra words.
//   P-form (everything except OP_CL_*): word0 = op | dst<<8 | mode<<16 | words<<24 ; ceil(operands/4) words of operand registers ; constants ; imm
//   C-form (OP_CL_*, weight register 255 = 1): word0 = op | weight<<16 ; word1 = mode<<24 ; operand registers ; constants ; imm
// Operand registers: one byte each, first operand in the low byte, 255 = take the value from the constant block (one float per component, all operands).
#ifndef TB_VM_OPS_H
#define TB_VM_OPS_H
#ifdef __cplusplus
#include <cstdint>
namespace tb::gpu {
using uint = uint32_t;
#endif
const uint VF_GENERAL_NOISE = 16384u;
const uint VF_FEATURES_KNOWN = 32768u;
// Upper half of tbMaterialDesc.families when VF_FEATURES_KNOWN is set. Keep the defaults
// permissive for callers that compile shaders without scene specialization.
const uint BF_FILM = 1u;
const uint BF_HAIR = 2u;
const uint BF_TOON_VELVET = 4u;
const uint BF_SHEEN = 8u;
const uint BF_ROUGH_DIFFUSE = 16u;
const uint BF_METAL = 32u;
const uint BF_ANISOTROPY = 64u;
const uint BF_ALL = 127u;
const uint BF_PORTALS = 128u;        // not a BSDF feature: the scene has light portals (lib/lights.glsl). Scene::vmSpec
// Words of the closures (C-form), from OP_CL_DIFFUSE to OP_CL_METALLIC: the interpreter and Scene::reach step over them with this table
#define TB_CL_WORDS 10u, 16u, 20u, 11u, 9u, 6u, 10u, 11u, 13u, 25u, 17u, 7u, 7u, 2u, 62u, 7u, 9u, 25u, 15u, 2u, 22u
const uint OP_END = 0u;            // 0 | - | 0
const uint OP_CONST1 = 1u;         // 1 | 1 | 0
const uint OP_CONST3 = 2u;         // 3 | 3 | 0
const uint OP_JZERO = 5u;          // 0 | - | 1 : mode = register; skips imm words when R[mode] <= 0
const uint OP_COARSE = 6u;         // 0 | - | 1 : first instruction of a surface program with a coarse twin (no bump): skips imm words, the full program, when the Bsdf has BFL_COARSE
const uint OP_MATH = 7u;           // 1 | 1 1 1 | 0 : mode = MATH_OPS
const uint OP_VMATH = 8u;          // 3 | 3 3 3 1 | 0 : mode = VMATH_OPS; scalar results in the first register
const uint OP_MIXRGB = 9u;         // 3 | 3 3 1 | 0 : a b fac; mode = MIX_OPS | clamp factor<<5 | clamp result<<6
const uint OP_MIX1 = 10u;          // 1 | 1 1 1 | 0 : a b fac; mode bit0 clamp factor
const uint OP_CLAMP = 11u;         // 1 | 1 1 1 | 0 : mode 0 min/max 1 range
const uint OP_MAPRANGE = 12u;      // 1 | 1 1 1 1 1 1 | 0 : value from0 from1 to0 to1 steps; mode = type
const uint OP_RGB2BW = 13u;        // 1 | 3 | 0 : mode 0 luminance 1 average
const uint OP_HSV = 14u;           // 3 | 3 1 1 1 1 | 0 : color hue saturation value fac
const uint OP_GAMMA = 15u;         // 3 | 3 1 | 0
const uint OP_BRIGHTCON = 16u;     // 3 | 3 1 1 | 0
const uint OP_INVERT = 17u;        // 3 | 3 1 | 0
const uint OP_SEPCOL = 18u;        // 3 | 3 | 0 : mode 1 hsv 2 hsl
const uint OP_COMBCOL = 19u;       // 3 | 3 | 0 : mode 1 hsv 2 hsl
const uint OP_COMB3 = 20u;         // 3 | 1 1 1 | 0
const uint OP_RAMP = 21u;          // 4 | 1 | 2 : imm table, count ; mode 1 = constant interpolation ; table = count x rgba
const uint OP_CURVES = 22u;        // 3 | 3 1 | 4 : color fac ; imm table, count, min, max ; mode bit0 extrapolate bit1 single channel ; table = count x rgb
const uint OP_MAPPING = 23u;       // 3 | 3 3 3 3 | 0 : vector location rotation scale ; mode 0 point 1 texture 2 vector 3 normal
const uint OP_VROTATE = 24u;       // 3 | 3 3 3 1 3 | 0 : vector center axis angle euler ; mode type | invert<<3
const uint OP_VTRANSFORM = 25u;    // 3 | 3 | 0 : mode type (0 point 1 vector 2 normal) | from<<2 | to<<4 (0 world 1 object 2 camera)
const uint OP_BLACKBODY = 26u;     // 3 | 1 | 0
const uint OP_WAVELENGTH = 27u;    // 3 | 1 | 1 : imm table
const uint OP_SQUEEZE = 28u;       // 1 | 1 1 1 | 0
const uint OP_MIX3 = 29u;          // 3 | 3 3 3 | 0 : a b fac per component; mode bit0 clamp factor
const uint OP_IMATH = 30u;         // 1 | 1 1 1 | 0 : mode = INT_OPS
const uint OP_MAPRANGE3 = 31u;     // 3 | 3 3 3 3 3 3 | 0 : mode = type | clamp<<2
// Scene inputs. "shift" (mode bits 6-7: 0 centre 1 +dx 2 +dy) and the filter width immediate implement the three bump evaluations.
const uint OP_GEOM = 32u;          // 3 | - | 1 : mode 0 P 1 N 2 tangent 3 Ng 4 incoming 5 parametric 6 backfacing 7 background direction ; imm filter width
const uint OP_ATTR = 33u;          // 4 | 3 1 | 2 : missing value, missing alpha ; imm name hash, filter width ; mode bit0 = object/instancer scope, bit1 = the Factor output is wanted (2D attributes return x)
const uint OP_TEXCOORD = 34u;      // 3 | - | 2 : mode 0 generated 1 normal 2 object 3 camera 4 window 5 reflection 6 reflection (world) 7 instancer generated 8 instancer uv 9 incoming in object space ; imm matrix table or ~0, filter width
const uint OP_LIGHTPATH = 35u;     // 1 | - | 0 : mode = LIGHTPATH order of vm.py
const uint OP_OBJINFO = 36u;       // 4 | - | 0 : mode 0 location 1 color+alpha 2 object index 3 material index 4 random
const uint OP_PARTICLE = 37u;      // 3 | - | 0 : mode 0 index 1 random 2 age 3 lifetime 4 location 5 size 6 velocity 7 angular velocity
const uint OP_HAIRINFO = 38u;      // 3 | - | 0 : mode 0 is strand 1 intercept 2 length 3 thickness 4 tangent normal 5 random
const uint OP_CAMERA = 39u;        // 5 | - | 0 : view vector, z depth, distance
const uint OP_FRESNEL = 40u;       // 1 | 1 3 | 0 : ior normal
const uint OP_LAYERWEIGHT = 41u;   // 2 | 1 3 | 0 : blend normal ; fresnel, facing
const uint OP_TANGENT = 42u;       // 3 | - | 2 : mode 0 radial x 1 radial y 2 radial z 3 uv ; imm uv hash, tangent attribute hash
const uint OP_NORMALMAP = 43u;     // 3 | 3 1 | 2 : color strength ; mode 0 tangent 1 object 2 world 3 blender object 4 blender world | directx<<3 ; imm uv hash, tangent attribute hash
const uint OP_BUMP = 44u;          // 3 | 1 1 1 1 1 1 3 | 0 : strength distance filter-width h h+dx h+dy normal ; mode bit0 invert
const uint OP_SETNORMAL = 45u;     // 0 | 3 | 0 : replaces the shading normal (bump from displacement) ; mode 1: what follows sees the surface before displacement, until mode 0
const uint OP_DISPLACE = 46u;      // 3 | 3 1 1 3 | 0 : height/vector midlevel scale normal ; mode 0 scalar object 1 scalar world 2 vector tangent 3 vector object 4 vector world
const uint OP_WIREFRAME = 47u;     // 1 | 1 | 0 : mode bit0 pixel size
const uint OP_BEVEL = 48u;         // 3 | 1 3 | 1 : radius normal ; imm samples (rays)
const uint OP_AO = 49u;            // 1 | 1 3 | 1 : distance normal ; mode inside | local<<1 ; imm samples (rays)
const uint OP_POINTINFO = 50u;     // 3 | - | 0 : mode 0 position 1 radius 2 random
const uint OP_VOLATTR = 51u;       // 4 | 3 1 | 1 : attribute lookup inside volumes ; imm name hash
const uint OP_RADIALTILE = 52u;    // 6 | 3 1 1 | 0 : vector sides roundness ; coordinates, id, width, rotation ; mode bit0 normalize
const uint OP_RAYCAST = 53u;       // 9 | 3 3 1 | 0 : position direction length ; hit self distance position normal ; mode bit0 only local (rays)
const uint OP_NPR_SHADOW = 55u; // 3 | 3 3 3 3 1 1 | 1 : origin, centre vector, two axes, radius, softness, samples
const uint OP_NPR_GI = 56u;     // 3 | 3 | 2 : normal, samples, lamp limit
const uint OP_NPR_SSS = 57u;    // 3 | 3 3 3 3 3 | 1 : normal, light vector, albedo, scaled radius, ordinary shadow, samples
const uint OP_FALLOFF = 54u;       // 1 | 1 1 | 0 : strength smooth ; mode 0 quadratic 1 linear 2 constant
// Textures
const uint OP_TEX_IMAGE = 64u;     // 4 | 3 | 6 : imm image word, box blend, tile table or ~0, lod source (bit 3: shapes the relief, FR_FINE_RELIEF), lod uv hash, lod scale ; mode 0 flat 1 box 2 sphere 3 tube
const uint OP_TEX_ENV = 65u;       // 4 | 3 | 1 : imm image word ; mode 0 equirectangular 1 mirror ball
const uint OP_TEX_NOISE = 66u;     // 4 | 3 1 1 1 1 1 1 1 1 | 0 : vector w scale detail roughness lacunarity offset gain distortion ; fac, rgb ; mode dims-1 | type<<2 | normalize<<5 | color<<6
const uint OP_TEX_VORONOI = 67u;   // 8 | 3 1 1 1 1 1 1 1 1 | 0 : vector w scale detail roughness lacunarity smoothness exponent randomness ; distance, rgb, position, w ; mode dims-1 | feature<<2 | metric<<5 | normalize<<7
const uint OP_TEX_WAVE = 68u;      // 1 | 3 1 1 1 1 1 1 | 0 : vector scale distortion detail detail-scale detail-roughness phase ; mode rings | direction<<1 | profile<<3
const uint OP_TEX_MAGIC = 69u;     // 3 | 3 1 1 | 0 : vector scale distortion ; mode depth
const uint OP_TEX_CHECKER = 70u;   // 1 | 3 1 | 0 : vector scale
const uint OP_TEX_BRICK = 71u;     // 2 | 3 1 1 1 1 1 1 | 4 : vector scale mortar-size smooth bias width row-height ; imm offset, frequency, squash, squash frequency ; tint, mortar
const uint OP_TEX_GRADIENT = 72u;  // 1 | 3 | 0 : mode type
const uint OP_TEX_WHITENOISE = 73u;// 4 | 3 1 | 0 : mode dims-1 ; value, rgb
const uint OP_TEX_SKY = 74u;       // 3 | 3 | 1 : imm table
const uint OP_TEX_GABOR = 75u;     // 3 | 3 1 1 1 1 3 | 0 : vector scale frequency anisotropy orientation orientation3 ; value phase intensity ; mode 0 2D 1 3D
const uint OP_TEX_IES = 76u;       // 1 | 3 1 | 1 : direction strength ; imm table
// Closures (C-form). Constant offsets: docs/VM.md
const uint OP_CL_DIFFUSE = 96u;        // 0 | 3 1 3 | 0 : color roughness normal
const uint OP_CL_GLOSSY = 97u;         // 0 | 3 1 1 1 3 3 | 0 : color roughness anisotropy rotation normal tangent ; mode distribution (bit0 multiscatter)
const uint OP_CL_GLASS = 98u;          // 0 | 3 1 1 1 3 3 1 1 1 | 0 : color roughness anisotropy rotation normal tangent ior film film-ior ; mode distribution
const uint OP_CL_REFRACT = 99u;        // 0 | 3 1 1 3 | 0 : color roughness ior normal
const uint OP_CL_TRANSLUCENT = 100u;   // 0 | 3 3 | 0 : color normal
const uint OP_CL_TRANSPARENT = 101u;   // 0 | 3 | 0 : color
const uint OP_CL_SHEEN = 102u;         // 0 | 3 1 3 | 0 : color roughness normal ; mode 0 microfiber 1 ashikhmin
const uint OP_CL_TOON = 103u;          // 0 | 3 1 1 3 | 0 : color size smooth normal ; mode 0 diffuse 1 glossy
const uint OP_CL_HAIR = 104u;          // 0 | 3 1 1 1 3 | 0 : color offset roughness-u roughness-v tangent ; mode 0 reflection 1 transmission
const uint OP_CL_HAIR_PRINCIPLED = 105u; // 0 | 3 1 1 3 3 1 1 1 1 1 1 1 1 | 0 : color melanin redness tint absorption roughness radial-roughness coat ior offset random-color random-roughness random ; mode 0 absorption 1 melanin 2 color | huang<<2
const uint OP_CL_SSS = 106u;           // 0 | 3 1 3 1 1 1 3 | 0 : color scale radius ior roughness anisotropy normal ; mode method
const uint OP_CL_EMISSION = 107u;      // 0 | 3 1 | 0 : color strength
const uint OP_CL_BACKGROUND = 108u;    // 0 | 3 1 | 0 : color strength
const uint OP_CL_HOLDOUT = 109u;       // 0 | - | 0
const uint OP_CL_PRINCIPLED = 110u;    // 0 | 3 1 1 1 1 1 1 3 1 1 1 1 3 1 1 1 1 1 1 1 1 3 1 1 3 3 1 1 1 3 3 3 | 0 : docs/VM.md ; 10 operand words
const uint OP_CL_VOL_ABSORB = 111u;    // 0 | 3 1 | 0 : color density
const uint OP_CL_VOL_SCATTER = 112u;   // 0 | 3 1 1 1 | 0 : color density param extra ; mode phase
const uint OP_CL_VOL_PRINCIPLED = 113u;// 0 | 3 1 1 3 1 3 1 3 1 | 3 : color density anisotropy absorption-color emission emission-color blackbody blackbody-tint temperature ; imm density, color, temperature attribute hashes (0 = none)
const uint OP_CL_VOL_COEFF = 114u;     // 0 | 3 3 3 1 1 | 0 : absorption scatter emission param extra ; mode phase
const uint OP_CL_METALLIC = 116u;      // 0 | 3 3 1 1 1 3 3 1 1 | 0 : base-or-n edge-or-k roughness anisotropy rotation normal tangent film film-ior ; mode distribution | physical<<2
const uint OP_OUT3 = 119u;             // 0 | 3 | 0 : result of a displacement program
const uint OP_AOV = 120u;              // 0 | 3 1 | 1 : color value ; imm name hash
#ifdef __cplusplus
}
#endif
#endif
