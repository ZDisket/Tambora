"""Scene settings (scene.tambora) and their translation to tbSettings."""
import ctypes as C, math, os
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from . import binding as B
from .util import NONE, fnv1a, get

# The identifiers HYBRID and FULL are the names these tiers had until 22 Dec 2026: saved files and scripts use them
TIERS = (('RASTER', 'Raster', 'Shadow maps, screen-space reflections, environment light. Works without ray tracing hardware', 0),
         ('HYBRID', 'Speed', 'As Quality with a quarter of the samples, a lighter denoiser, and reflections that end in the light cache. The rendering step takes about a third of the time; fine detail in reflections and behind glass is softer', 1),
         ('ULTRA', 'Ultra Speed', 'As Speed with half the samples, light samples not shared between pixels, and in the viewport lighting at half resolution. The rendering step takes a fifth of the time of Quality, more or less; fine detail, reflections and glass are visibly softer', 5),
         ('FULL', 'Quality', 'Game-style ray tracing: few rays per pixel, light samples shared between pixels, then denoised. The standard for final renders', 2),
         ('ACCUMULATE', 'Reference (slow)', 'Plain path tracing with many samples, to check the other tiers against. Not tuned for speed', 3),
         ('PATH_PREVIEW', 'Path Preview', 'Full-resolution path tracing with a short exposure and GPU reconstruction. Fine detail can soften and moving highlights may trail', 4))
ULTRA_ANIM_FRAMES = 64  # the same for Ultra Speed, where it shares light: chosen by eye on films
ANIM_FRAMES = 8  # animations of Quality and Speed that share light between frames: samples that each frame adds to the light of the frames before (tools/bench/flicker.py)
STEADY_SAMPLES = 8  # animations denoised over time, in every tier
ULTRA_SAMPLES = 4  # final renders of Ultra Speed: the rendering step is 4 to 7 times as fast as in Quality
HYBRID_SAMPLES = 8  # final renders of Speed: with its other savings the rendering step is about 3 times as fast as in Quality
GAME_SAMPLES = 32  # final renders of Quality: after this many frames the denoised picture is as close to a converged one as Reference at the scenes' own 300 to 400 samples
AUTO = ('AUTO', 'Auto', 'Use what the quality tier chooses', 255)
VIEW_DENOISER = ('AUTO', 'Auto', 'Real-time tiers: Open Image Denoise 3 (Fast) on graphics cards that run it fast, NRD ReBLUR on others. Path Preview: its own filter', 255)
KNOBS = {
    'shadows': ('Shadows', (('OFF', 'Off', '', 0), ('MAPS', 'Shadow Maps', '', 1), ('RAYS', 'Ray Traced', '', 2))),
    'ao': ('Ambient Occlusion', (('OFF', 'Off', '', 0), ('SCREEN', 'Screen Space', '', 1), ('RAYS', 'Ray Traced', '', 2))),
    'reflections': ('Reflections', (('ENV', 'Environment Only', '', 0), ('SCREEN', 'Screen Space', '', 1), ('RAYS_HALF', 'Ray Traced, Half Resolution', '', 2), ('RAYS', 'Ray Traced', '', 3))),
    'indirect': ('Indirect Light', (('OFF', 'Off', '', 0), ('ENV', 'Environment', '', 1), ('PROBES', 'Light Probes', '', 2), ('RESTIR', 'ReSTIR GI', '', 3), ('PATHS', 'Path Traced', '', 4))),
    'direct': ('Direct Light', (('ALL', 'All Lights', 'Evaluate every light for every pixel', 0), ('RIS', 'Resampled', '', 1), ('RESTIR', 'ReSTIR DI', 'Reuse light samples between pixels and frames', 2))),
    'denoiser': ('Denoiser', (('NONE', 'None', '', 0), ('TEMPORAL', 'Temporal', '', 1), ('OIDN', 'Open Image Denoise', '', 2), ('OIDN_FAST', 'Open Image Denoise (Fast)', '', 3), ('RELAX', 'NRD ReLAX', 'Real-time tiers', 4), ('REBLUR', 'NRD ReBLUR', 'Real-time tiers', 5), ('BUILTIN', 'Built-in', 'Real-time tiers: simple filter that needs no library', 6), ('OIDN3', 'Open Image Denoise 3', 'Real-time tiers: also does the anti-aliasing and the upscaling. Cleaner surfaces and sharper edges than ReBLUR; ribbed glass, fine texture and small reflections lose detail', 10), ('OIDN3_FAST', 'Open Image Denoise 3 (Fast)', 'As Open Image Denoise 3, with rounded arithmetic: a little faster, and no difference that shows. On graphics cards without fast matrix arithmetic the same as the other', 11))),
    'antialiasing': ('Anti-Aliasing', (('NONE', 'None', '', 0), ('TAA', 'Temporal', '', 1)))}
UPSCALING = (('OFF', 'Off', 'Render every pixel of the viewport', 0), ('NATIVE', 'Full Size', 'Render every pixel, with the upscaler as the anti-aliasing', 1), ('QUALITY', 'Quality', 'Render 1.5 times smaller on each side: less than half the pixels', 2),
             ('BALANCED', 'Balanced', 'Render 1.7 times smaller on each side: about a third of the pixels', 3), ('PERFORMANCE', 'Performance', 'Render 2 times smaller on each side: a quarter of the pixels', 4))
RATIO = dict(NATIVE=1., QUALITY=1.5, BALANCED=1.7, PERFORMANCE=2.)  # AMD's own steps
FILTERS = {'BOX': 0, 'GAUSSIAN': 1, 'BLACKMAN_HARRIS': 2}
# gpu::FR_* bits under host control
RTS_COMPAT, RTS_DUP = 1 << 26, 1 << 27
FR_TRANSPARENT_FILM, FR_CAUSTICS_REFLECT, FR_CAUSTICS_REFRACT, FR_MOTION, FR_DOF, FR_FAST_GI, FR_FILM_GLASS, FR_LIGHT_CACHE = 1, 2, 4, 128, 256, 512, 1024, 32768
RTS_LISTS, RTS_HALF_LIGHT, RTS_LATER, RTS_NO_WAIT = 1 << 28, 1 << 29, 1 << 30, 1 << 31  # shared/rt_types.h: settings of tiers 1 and 2 ; NO_WAIT: result 7 instead of standing still for a compile
GLASS_SHADOWS = ('CAUSTICS', 'TINTED', 'OPAQUE')
FR_AO_ADD = 1 << 17
BUDGETS = (('CYCLES', 'As Cycles', 'Take the samples the Cycles settings ask for, with its noise threshold and its denoising switch'),
           ('FAST', 'Fast', 'Estimate noise after denoising and stop pixels early. The sample count is the upper limit. Reflections and details behind glass can become softer'))
STILL_NOISE = .01  # Quality, or any of its faster tiers with 24 samples or more: at 32 samples the error against 2048 samples grows by 1 % at most
JUDGED_SAMPLES = 64  # from here on the denoiser itself is asked which pixels are clean: too dear for fewer samples
STILL_ERROR = .84 / 255  # error it may leave there, on the screen: below one step of an 8-bit picture
FAST_MIN_SAMPLES = 16  # below this the two halves of the samples say too little about the noise
FAST_OVER_MEAN = 3.   # stop at the first check when the hardest pixels reach this multiple of the mean. Today a sample pass costs nearly the same for 2 % of the pixels as for all of them
                      # (BMW27: 6 of 9 ms); when that fixed cost is gone this can rise, and hard spots get more for the same time


RENDER_DENOISERS = 'NONE', 'OIDN', 'OIDN_FAST'  # final renders. Temporal, NRD and Built-in denoise a picture that changes in real time: they are for the viewport
REALTIME = dict(TEMPORAL=1, RELAX=4, REBLUR=5, BUILTIN=6)  # measurements only: TAMBORA_FINAL_REALTIME=<name> renders final pictures of Quality, Speed and Ultra Speed as the viewport does


def steady(t): return t.animation == 'STEADY' or t.tier == 'ULTRA' and t.animation not in ('FRAMES', 'GATHER') and t.denoiser not in ('OIDN', 'OIDN_FAST')  # Open Image Denoise 3 looks at the frames before. Automatic: Ultra Speed
def shares_light(t): return t.animation in ('GATHER', 'STEADY') or t.tier == 'ULTRA' and t.animation != 'FRAMES'  # Automatic: Ultra Speed only
def auto_samples(tier): return {'HYBRID': HYBRID_SAMPLES, 'ULTRA': ULTRA_SAMPLES}.get(tier, GAME_SAMPLES)


PATH_TIERS = 'ACCUMULATE', 'PATH_PREVIEW'
_menus = {}  # Blender does not keep the texts of a menu made by a function
def _number(name): return next(i[3] for i in TIERS if i[0] == name)
def _named(number): return next(i[0] for i in TIERS if i[3] == number)
def _offered(s, prop):
    """The path traced tiers only if asked for, or if the scene uses one."""
    key = s.show_path_tiers, getattr(s, prop)
    if key not in _menus: _menus[key] = [i for i in TIERS if key[0] or i[0] not in PATH_TIERS or i[0] == key[1]]
    return _menus[key]


def _knobs(ns, prefix):
    for k, (label, items) in KNOBS.items(): ns[prefix + k] = EnumProperty(name=label, items=(VIEW_DENOISER if prefix and k == 'denoiser' else AUTO, *(i for i in items if prefix or k != 'denoiser' or i[0] in RENDER_DENOISERS)), default='AUTO')


def _npr_update(self, context):
    # Scene edits need a dependency graph sync even with a stationary camera.
    self.id_data.update_tag()
    for area in getattr(getattr(context, 'screen', None), 'areas', ()):
        if area.type == 'VIEW_3D': area.tag_redraw()


DLSS_MODES = (
    ('OFF', 'Off', 'Use the standard renderer and upscaling settings', 0),
    ('QUALITY', 'Quality', 'NVIDIA DLSS Super Resolution at 67% per axis', 3),
    ('BALANCED', 'Balanced', 'NVIDIA DLSS Super Resolution at 58% per axis', 4),
    ('PERFORMANCE', 'Performance', 'NVIDIA DLSS Super Resolution at 50% per axis', 5),
    ('DLAA', 'DLAA', 'NVIDIA deep learning anti-aliasing at native resolution', 6),
    ('RR_QUALITY', 'Ray Reconstruction · Quality', 'NVIDIA DLSS ray reconstruction at 67% per axis', 7),
    ('RR_BALANCED', 'Ray Reconstruction · Balanced', 'NVIDIA DLSS ray reconstruction at 58% per axis', 8),
    ('RR_PERFORMANCE', 'Ray Reconstruction · Performance', 'NVIDIA DLSS ray reconstruction at 50% per axis', 9),
    ('RR_DLAA', 'Ray Reconstruction · DLAA', 'NVIDIA DLSS ray reconstruction at native resolution', 10))

def rr_ready():
    prefix=os.path.join(os.environ.get('LOCALAPPDATA',''), 'Tambora','DLSS','5.3')
    return os.name=='nt' and all(os.path.isfile(os.path.join(prefix,name)) for name in ('tb_ngx6.dll','nvngx_dlssd.dll'))

def resolve_dlss(mode, tier, dof=False):
    if mode.startswith('RR_') and (dof or tier not in ('HYBRID','ULTRA','FULL') or not rr_ready()):
        return mode[3:]
    return mode

def dlss_ready():
    prefix=os.path.join(os.environ.get('LOCALAPPDATA',''), 'Tambora','DLSS','5.3')
    return os.name=='nt' and os.path.isfile(os.path.join(prefix,'nvngx_dlss.dll')) and any(os.path.isfile(os.path.join(prefix,name)) for name in ('tb_ngx6.dll','tb_ngx5.dll'))

def dlss_problem(scene, ctx, w, h, plain):
    if not dlss_ready(): return 'NVIDIA DLSS provider is not installed'
    if 'RTX' not in ctx.device.upper(): return 'an NVIDIA RTX device is required'
    if not plain or scene.render.film_transparent: return 'requires an opaque perspective or orthographic camera'
    if min(w,h)<128: return 'output too small'
    return ''

def apply_dlss(st, mode):
    num,scale={'QUALITY':(3,1.5),'BALANCED':(4,1.72414),'PERFORMANCE':(5,2.),'DLAA':(6,1.)}[mode.removeprefix('RR_')]
    if mode.startswith('RR_') and st.tier in (1,2): num+=4
    st.outputWidth,st.outputHeight=st.width,st.height
    st.width,st.height=math.ceil(st.width/scale),math.ceil(st.height/scale)
    st.antialiasing=num
    st.textureLodBias+=math.log2(st.width/st.outputWidth)
    st.minSamples=0;st.noiseThreshold=0;st.noiseAfterDenoising=0
    # Both need the live ray path. The RR branch bypasses REBLUR inside rtBegin.
    st.denoiser=1 if st.tier else 0

class TamboraSceneSettings(bpy.types.PropertyGroup):
    preview_interpolation: BoolProperty(name='Motion Interpolation', default=False, update=_npr_update,
        description='Synthesize a midpoint between recent opaque frames during playback using GPU block motion. Adds up to half a frame of latency. Does not affect final renders')
    dlss: EnumProperty(name='NVIDIA DLSS',items=DLSS_MODES,default='OFF',update=_npr_update,
        description='Final Combined renders on NVIDIA RTX. Requires opaque film, no extra passes. Speed and Quality use real-time denoising')
    preview_dlss: EnumProperty(name='NVIDIA DLSS',items=DLSS_MODES,default='OFF',update=_npr_update,
        description='Viewport reconstruction on NVIDIA RTX. Overrides the standard upscaler and uses real-time denoising for ray tracing')
    npr_enabled: BoolProperty(name='Shader to RGB', default=True, update=_npr_update,
        description='Evaluate lighting for Shader to RGB. Disable to use the original unlit colors')
    npr_shadows: BoolProperty(name='Shadows', default=True, update=_npr_update,
        description='Shadows before the ramp. Raster uses the existing shadow atlas and requires lamp shadows')
    npr_shadow_samples: IntProperty(name='Shadow Samples', default=8, min=1, max=32, update=_npr_update,
        description='Samples per light before the ramp. One sample uses the light center for hard shadows')
    npr_transparent_shadows: BoolProperty(name='Transparent Shadows', default=True, update=_npr_update,
        description='Accumulate colored transmission across up to twelve shadow intersections')
    npr_sss_samples: IntProperty(name='SSS Samples', default=6, min=1, max=8, update=_npr_update,
        description='Local shadow diffusion samples per lamp for Shader to RGB in Raster, Speed, Quality and Reference. Thickness is measured separately')
    npr_gi: BoolProperty(name='Diffuse Global Illumination', default=True, update=_npr_update,
        description='Gather world lighting, emissive surfaces and diffuse bounce light before the ramp')
    npr_gi_strength: FloatProperty(name='Indirect Light', default=1., min=0., soft_max=4., update=_npr_update)
    npr_gi_samples: IntProperty(name='GI Samples', default=8, min=1, max=32, update=_npr_update,
        description='Cosine-weighted paths per shading point. Increase to smooth the input to a sharp ramp')
    npr_gi_bounces: IntProperty(name='Diffuse Bounces', default=1, min=1, max=3, update=_npr_update,
        description='Maximum secondary diffuse surfaces before reaching a world or emissive surface')
    npr_gain: FloatProperty(name='Direct Light', default=1., min=0., soft_max=4., update=_npr_update,
        description='Multiplier for direct lighting before the color ramp')
    npr_ambient: FloatProperty(name='Ambient Fill', default=0., min=0., soft_max=1., update=_npr_update,
        description='Constant diffuse fill, including areas in shadow')
    npr_max_lights: IntProperty(name='Light Limit', default=8, min=1, max=16, update=_npr_update,
        description='Suns first, then the remaining lamps in name order. More lights cost more GPU time')
    tier: EnumProperty(name='Quality', description='Quality tier of final renders', items=TIERS, default='FULL')
    preview_tier: EnumProperty(name='Quality', description='Quality tier of the 3D viewport', items=TIERS, default='HYBRID')
    show_path_tiers: BoolProperty(name='Show Path Traced Tiers', default=False, description='Also offer Reference (slow) and Path Preview in the Quality menus. They follow every light path as Cycles does: for comparisons, not for everyday renders')
    tier_menu: EnumProperty(name='Quality', description='Quality tier of final renders', items=lambda s, c: _offered(s, 'tier'), default=_number('FULL'), get=lambda s: _number(s.tier), set=lambda s, v: setattr(s, 'tier', _named(v)))  # what the panels show; scripts use tier and preview_tier
    preview_tier_menu: EnumProperty(name='Quality', description='Quality tier of the 3D viewport', items=lambda s, c: _offered(s, 'preview_tier'), default=_number('HYBRID'), get=lambda s: _number(s.preview_tier), set=lambda s, v: setattr(s, 'preview_tier', _named(v)))
    animation_quality: EnumProperty(name='Quality', default='FAST', description='How Preview Animation renders', items=(
        ('FAST', 'Fast', 'As the 3D viewport: about as fast as the scene can be moved. Paint can look blotchy, thin bright edges can fray, and lamps and glass lose detail'),
        ('FINE', 'Fine', 'Close to a final render at full size, several times slower than Fast: few samples a frame, light shared with the frames before, and the denoiser of final renders. Still without motion blur and compositing')))
    animation_samples: IntProperty(name='Samples per Frame', default=4, min=1, max=64, description='Preview Animation, Fine: more samples calm fine mottling in paint and reflections. The time of a frame grows with them')
    animation_denoiser: EnumProperty(name='Denoiser', default='AUTO', description='Preview Animation, Fast: how the noise is removed', items=(
        ('AUTO', 'Auto', 'Open Image Denoise 3 on graphics cards that run it fast, ReBLUR on others'),
        ('OIDN3', 'Open Image Denoise 3', 'One sample per frame. Cleaner surfaces and sharper edges; ribbed glass, fine texture and small reflections lose detail'),
        ('REBLUR', 'ReBLUR', 'Two samples per frame, enlarged with AMD FSR 3.1. Surfaces lit by bounced light can look blotchy')))
    animation_upscaling: EnumProperty(name='Resolution', items=UPSCALING, default='PERFORMANCE', description='Preview Animation: render each frame smaller and enlarge it, with Open Image Denoise 3 or AMD FSR 3.1. The video always has the full size')
    use_cycles_settings: BoolProperty(name='Use Cycles Settings', default=True, description='Read samples, light bounces, clamping, filter width and film exposure from the Cycles settings of the scene, so that scenes made for Cycles need no changes. They are a starting point: Tambora is tuned for speed and its pictures are not meant to equal those of Cycles')
    budget: EnumProperty(name='Sample Budget', items=BUDGETS, default='CYCLES', description='How many samples a final Reference render takes')
    budget_noise: FloatProperty(name='Noise Level', default=0.04, min=0.001, max=1, precision=4, description='Estimated noise allowed after denoising. Lower values take more samples and keep more fine detail in reflections and shadows')
    samples: IntProperty(name='Max Samples', default=0, min=0, max=1 << 20, description='Samples per pixel for final renders. 0: automatic, the Cycles value for Raster and Reference, at most 32 for the ray traced tiers')
    preview_samples: IntProperty(name='Max Samples', default=0, min=0, max=1 << 20, description='Samples per pixel in the viewport. 0: use the Cycles value')
    noise_threshold: FloatProperty(name='Noise Threshold', default=0.01, min=0, max=1, precision=4, description='Stop early where the estimated noise is below this value. 0 disables it')
    min_samples: IntProperty(name='Min Samples', default=0, min=0, max=4096, description='Samples every pixel takes before the noise threshold may stop it. 0: automatic')
    max_bounces: IntProperty(name='Total', default=12, min=0, max=1024)
    diffuse_bounces: IntProperty(name='Diffuse', default=4, min=0, max=1024)
    glossy_bounces: IntProperty(name='Glossy', default=4, min=0, max=1024)
    transmission_bounces: IntProperty(name='Transmission', default=12, min=0, max=1024)
    volume_bounces: IntProperty(name='Volume', default=0, min=0, max=1024)
    transparent_bounces: IntProperty(name='Transparent', default=8, min=0, max=1024)
    clamp_direct: FloatProperty(name='Direct Light', default=0, min=0, description='0 disables clamping')
    clamp_indirect: FloatProperty(name='Indirect Light', default=10, min=0, description='0 disables clamping')
    filter_glossy: FloatProperty(name='Filter Glossy', default=1, min=0, max=10)
    filter_width: FloatProperty(name='Filter Width', default=1.5, min=.01, max=10, subtype='PIXEL')
    film_exposure: FloatProperty(name='Exposure', default=1, min=0, max=10)
    light_candidates: IntProperty(name='Light Candidates', default=0, min=0, max=64, description='Lights considered per pixel before one is sampled. 0: automatic')
    texture_bias: FloatProperty(name='Texture Detail', default=0, min=-4, max=4, description='Mip level offset. Negative values sharpen, positive values blur')
    ao_distance: FloatProperty(name='AO Distance', default=0, min=0, subtype='DISTANCE', description='0: use the world setting')
    fast_subsurface: BoolProperty(name='Fast Subsurface', default=False, update=_npr_update, description='Approximate subsurface materials as plain diffuse for faster rendering, including Shader to RGB')
    animation: EnumProperty(name='Animation', default='AUTO', description='How the frames of an animation are rendered in Quality, Speed and Ultra Speed. Single pictures are not affected', items=(  # (1 was a mode on the real-time path, no longer offered)
        ('AUTO', 'Automatic', 'Ultra Speed: Denoise Over Time with 8 samples a frame. Where that is not possible (panoramas, shadow catchers, some graphics cards), Share Light Between Frames with 64. Quality and Speed render every frame on its own', 3),
        ('FRAMES', 'Every Frame on Its Own', 'Each frame is rendered and denoised like a single picture: the sharpest result', 0),
        ('GATHER', 'Share Light Between Frames', 'Each frame is rendered like a single picture with a quarter of the samples, and adds the light that the frames before gathered at the same places before it is denoised. About twice as fast, with every feature; light that changes quickly follows a frame or two late. For a calm film of an interior set 64 to 256 samples: Quality averages each finished frame with the one before from 32 samples on, which calms glass and edges; small details get a little softer. Ultra Speed renders 64 samples unless you set a number, and always averages finished frames. Works with motion blur. Used with Open Image Denoise (or Auto)', 2),
        ('STEADY', 'Denoise Over Time', 'The fastest: 8 samples a frame (up to 32 where the light changes or something comes into view), and Open Image Denoise 3 removes the noise with the help of the frames before. Nearly as calm as Share Light Between Frames with 64 samples, several times faster. The finest texture gets softer. Samples: 4 for drafts, 16 for a little more detail', 4)))
    restir_compatibility: BoolProperty(name='Match Similar Surfaces', default=False, description='ReSTIR direct lighting in Quality and Speed. Choose reciprocal neighbors using position and normal similarity. Can reduce noise near edges at an extra GPU cost')
    restir_duplicates: BoolProperty(name='Reduce Duplicate History', default=False, description='ReSTIR temporal reuse in Quality, Speed and Ultra Speed. Reduce the influence of samples copied across nearby pixels during motion. Adds a GPU pass')
    early_stop: BoolProperty(name='Stop Clean Pixels Early', default=True, description='Quality, Speed and Ultra Speed: pixels whose noise the denoiser removes take fewer samples. From 64 samples on the denoiser itself is asked early on and at half of them, also in animations: often a third faster. Below that an estimate is used, in single pictures only: up to a tenth faster. Render passes besides Combined are not denoised and get a little noisier there. Without a denoiser, in single pictures from 32 samples on: clean parts take fewer samples and noisy ones up to twice as many, for the same noise overall in up to a quarter less time')
    light_cache: BoolProperty(name='Light Cache for Later Bounces', default=True, description='Quality, Speed and Ultra Speed, final renders: after the second bounce, light is taken from a cache shared by the whole picture instead of following every path to its end. About a tenth faster in interiors. Dim corners next to thin walls can come out a few percent brighter; switch off if that shows')
    light_lists: BoolProperty(name='Light Lists per Tile', default=False, description='Quality, Speed and Ultra Speed: each 8 x 8 pixel tile keeps a short list of the lights found unblocked there, and most light samples are drawn from it (after MegaLights). Much less noise in scenes with many lights behind walls; no effect with a single light')
    lighting_resolution: EnumProperty(name='Lighting Resolution', default='FULL', items=(('FULL', 'Full', 'Every pixel samples its own lights and indirect light'), ('HALF', 'Half', 'Viewport and real-time renders of Quality, Speed and Ultra Speed: one pixel in 2 x 2 samples lights, shadows and indirect light each frame, the others take the light of an alike neighbour; textures stay sharp. About a fifth faster per frame. Final renders that accumulate samples keep full lighting: Open Image Denoise cannot clean the shared noise')), description='Resolution of direct and indirect lighting in Quality, Speed and Ultra Speed, for the viewport and real-time renders')
    glass_shadows: EnumProperty(name='Glass Shadows', default='TINTED', items=(('CAUSTICS', 'Caustics', 'Light reaches surfaces behind glass along refracted paths, as in Cycles: exact, but small lamps in or behind glass stay noisy or nearly dark'), ('TINTED', 'Tinted', 'Glass casts straight, coloured shadows on diffuse surfaces: clean after few samples, without focused light'), ('OPAQUE', 'Opaque', 'Glass blocks light like any solid')), description='How surfaces are lit through glass. The raster tier always uses tinted shadows unless set to Opaque')
    hair_shape: EnumProperty(name='Hair Shape', items=(('AUTO', 'Auto', 'Use the Cycles curve shape', 255), ('TUBE', 'Round', '', 0), ('RIBBON', 'Flat Ribbon', 'Faster, best for thin hair', 1)), default='AUTO')
    upscaling: EnumProperty(name='Upscaling', items=UPSCALING, default='OFF', description='Viewport in Quality, Speed and Ultra Speed, on any graphics card, with Open Image Denoise 3 or AMD FSR 3.1, as the denoiser goes: the picture is rendered smaller and enlarged with the help of the frames before. Faster, but a little softer. Final renders are not affected')
    upscale_sharpness: FloatProperty(name='Sharpness', default=.2, min=0, max=1, subtype='FACTOR', description='Upscaling with AMD FSR 3.1: sharpen the enlarged picture. Open Image Denoise 3 does not use it. High values also bring out noise')
    use_adaptive_resolution: BoolProperty(name='Adaptive Resolution', default=True, description='Lower the resolution of the 3D view while something moves, if that is needed to keep navigation fluent')
    use_persistent_gpu: BoolProperty(name='Keep Scene in Video Memory', default=False, description='Keep the exported scene after a final render. The next render starts faster but the memory stays in use')
    fast_meshes: BoolProperty(name='Fast Mesh Reading', default=False, description='Final renders: the engine reads large meshes itself, on all processor cores. Shortens the first render after opening a file. New: switch it off if a mesh looks wrong')
    reuse_assets: BoolProperty(name='Reuse Meshes and Textures', default=True, description='Meshes and textures stay in video memory after a final render, and the next one uploads only what is different. Uses at most half of the video memory, and frees it after five minutes or when another file is opened')
    validation: BoolProperty(name='Vulkan Validation', default=False, description='Run with validation layers (slow, for debugging)')
    force_no_rt: BoolProperty(name='Disable Ray Tracing', default=False, description='Behave as on a GPU without ray tracing')
    _knobs(__annotations__, ''); _knobs(__annotations__, 'preview_')


def knob(t, name, preview):
    v = getattr(t, ('preview_' if preview else '') + name)
    return NONE if v in ('AUTO', '') else next(i[3] for i in KNOBS[name][1] if i[0] == v)  # '': a stored choice that is no longer offered


def upscale(t, s, setting=None):
    """Applies the FSR setting to the tbSettings of a real-time picture (tiers 1 and 2) of s.width x s.height pixels: from here on that is the size of the finished picture."""
    k = RATIO.get(setting or t.upscaling)
    if k is None: return False
    s.outputWidth, s.outputHeight = s.width, s.height; s.width, s.height = max(math.ceil(s.width / k), 1), max(math.ceil(s.height / k), 1); s.antialiasing = 2; s.upscaleSharpness = t.upscale_sharpness
    s.textureLodBias += math.log2(s.width / s.outputWidth)  # textures as sharp as at full size
    return True


def motion_range(scene, view_layer):
    """(open, close) in frames, or None when motion blur is off."""
    r = scene.render
    if not r.use_motion_blur or not view_layer.use_motion_blur or r.motion_blur_shutter <= 0: return None
    f = scene.frame_current + scene.frame_subframe; s = r.motion_blur_shutter; o = {'START': 0, 'CENTER': -.5, 'END': -1}[r.motion_blur_position] * s; return f + o, f + o + s


def build(scene, view_layer, width, height, *, viewport=False, icon=False, pass_mask=0, aovs=(), light_groups=0, crypto_levels=0, dof=False, motion=False, animation=False):
    """animation: a frame of Render Animation, not a single picture."""
    t = scene.tambora; c = getattr(scene, 'cycles', None); cy = c if t.use_cycles_settings and c is not None else None; pv = viewport
    pick = lambda own, name: get(cy, name, getattr(t, own)) if cy is not None else getattr(t, own)
    samples = t.preview_samples if pv else t.samples
    if samples == 0: samples = get(c, 'preview_samples' if pv else 'samples', 128) or (1 << 20 if pv else 128)
    if not pv and get(c, 'use_layer_samples', 'USE') != 'IGNORE' and view_layer.samples and t.samples == 0: samples = view_layer.samples if c.use_layer_samples == 'USE' else min(samples, view_layer.samples)
    tier = next(i[3] for i in TIERS if i[0] == (t.preview_tier if pv else t.tier))
    ultra = tier == 5; tier = 1 if ultra else tier  # to the library Ultra Speed is Speed with other settings
    reconstruct = tier == 4 and not icon
    if reconstruct:
        tier = 3
        samples = (t.preview_samples or 32) if pv else (t.samples or 4)
    if icon: samples, tier = min(samples, 64), 3
    game = tier in (1, 2) and not pv and not icon
    if game and t.samples == 0: samples = min(samples, auto_samples(t.tier) if t.denoiser != 'NONE' else max(auto_samples(t.tier), 8))  # fewer than 8 without a denoiser would be a real-time render
    threshold = (get(cy, 'preview_adaptive_threshold' if pv else 'adaptive_threshold', 0.) or max(.001, 1 / max(samples, 1))) * bool(get(cy, 'use_preview_adaptive_sampling' if pv else 'use_adaptive_sampling', True)) if cy is not None else t.noise_threshold
    s = B.make('tbSettings', width=width, height=height, tier=tier, samples=max(samples, 1), seed=(get(c, 'seed', 0) + (scene.frame_current if get(c, 'use_animated_seed', False) else 0)) & 0xffffffff, passMask=pass_mask | 1, aovCount=len(aovs), lightGroupCount=min(light_groups, 64), cryptoLevels=crypto_levels, hasDof=int(dof), noiseThreshold=threshold)
    for k in KNOBS: setattr(s, k, knob(t, k, pv))
    if ultra and s.direct == NONE: s.direct = 1  # no spatial reuse: 7 % of the GPU time for 1 to 2 % more error
    s.minSamples = get(cy, 'preview_adaptive_min_samples' if pv else 'adaptive_min_samples', 0) if cy is not None else t.min_samples
    # Fast budget: the picture is judged as the user will see it, denoised. Without a denoiser (set to None by hand) there is no such picture: then as Cycles
    fast = t.budget == 'FAST' and tier == 3 and not reconstruct and not pv and not icon and s.denoiser in (NONE, 2, 3)
    if fast: s.noiseThreshold, s.minSamples, s.noiseAfterDenoising, s.samplesOverMean = t.budget_noise, FAST_MIN_SAMPLES, 1, FAST_OVER_MEAN
    if game and t.early_stop and s.samples >= (JUDGED_SAMPLES if animation else 24) and not (animation and shares_light(t)) and s.denoiser in (NONE, 2, 3): s.noiseThreshold, s.minSamples, s.noiseAfterDenoising = (STILL_ERROR, 0, 3 if animation else 2) if s.samples >= JUDGED_SAMPLES else (STILL_NOISE * (GAME_SAMPLES / s.samples) ** .5, s.samples // 2 + 3 & ~3, 1)  # more samples ask for a cleaner picture. The estimate for few samples is not for animations: which pixels stop changes from frame to frame (4 % more shimmer in foliage)
    if game and t.early_stop and not animation and not reconstruct and s.denoiser == 0 and s.samples >= 32: s.minSamples, s.samples, s.noiseAfterDenoising, s.noiseThreshold = s.samples, s.samples * 2, 4, 1.  # the noise of that many samples in less time: more where the picture is noisy, fewer elsewhere
    if aovs: s.keep = (C.c_uint32 * len(aovs))(*[fnv1a(a.name) for a in aovs]); s.aovHashes = C.addressof(s.keep); s.aovValueMask = sum(1 << i for i, a in enumerate(aovs) if a.type == 'VALUE') & 0xffffffff
    if not fast and s.denoiser == NONE and cy is not None and not icon and not get(cy, 'use_preview_denoising' if pv else 'use_denoising', True) and not (pv and tier < 3) and not game: s.denoiser = 0
    if game and s.denoiser == NONE and os.environ.get('TAMBORA_FINAL_REALTIME') in REALTIME:  # measurements and tests only; no setting leads here
        s.denoiser = REALTIME[os.environ['TAMBORA_FINAL_REALTIME']]  # (the library takes its own filter where NRD is missing)
        if animation and t.samples == 0: s.samples = ANIM_FRAMES  # every frame builds on the one before; the engine lets a frame without history settle for longer
    if game and animation and s.denoiser in (NONE, 2) and shares_light(t):  # denoiser 8: Open Image Denoise over the light of several frames ; the engine gives a frame without history the full count
        s.denoiser = 12 if steady(t) else 8
        s.minSamples = 0
        if t.samples == 0: s.samples = STEADY_SAMPLES if steady(t) else ULTRA_ANIM_FRAMES if ultra else min(ANIM_FRAMES, auto_samples(t.tier))  # Ultra Speed also averages the denoised frames
    if game and s.denoiser == NONE: s.denoiser = 3 if tier == 1 or get(cy, 'denoising_quality', 'HIGH') != 'HIGH' else 2  # few rays and a denoiser belong together, whatever the scene asks of Cycles
    if icon or s.denoiser == NONE and tier == 3 and (pv or get(cy, 'denoising_quality', 'HIGH') != 'HIGH'): s.denoiser = 3
    if reconstruct:
        s.denoiser = 7
        s.noiseThreshold = 0.
    s.maxBounces, s.diffuseBounces, s.glossyBounces, s.transmissionBounces = pick('max_bounces', 'max_bounces'), pick('diffuse_bounces', 'diffuse_bounces'), pick('glossy_bounces', 'glossy_bounces'), pick('transmission_bounces', 'transmission_bounces')
    s.transparentBounces, s.volumeBounces = pick('transparent_bounces', 'transparent_max_bounces'), pick('volume_bounces', 'volume_bounces')
    s.clampDirect, s.clampIndirect, s.filterGlossy, s.exposure = pick('clamp_direct', 'sample_clamp_direct'), pick('clamp_indirect', 'sample_clamp_indirect'), pick('filter_glossy', 'blur_glossy'), pick('film_exposure', 'film_exposure')
    ft = get(cy, 'pixel_filter_type', 'BLACKMAN_HARRIS'); s.filterType = FILTERS.get(ft, 2); s.filterWidth = 1. if ft == 'BOX' else pick('filter_width', 'filter_width')
    s.volumeSteps = get(c, 'volume_max_steps', 1024); s.lightCandidates = t.light_candidates; s.textureLodBias = t.texture_bias
    w = scene.world; s.aoDistance = t.ao_distance or get(w, 'light_settings.distance', 10.); s.aoFactor = get(w, 'light_settings.ao_factor', 1.)
    fl = FR_TRANSPARENT_FILM * bool(scene.render.film_transparent) | FR_CAUSTICS_REFLECT * bool(get(cy, 'caustics_reflective', True)) | FR_CAUSTICS_REFRACT * bool(get(cy, 'caustics_refractive', True)) | FR_FAST_GI * bool(get(cy, 'use_fast_gi', False))
    if get(cy, 'use_fast_gi', False) and get(cy, 'fast_gi_method', 'REPLACE') == 'ADD':
        fl |= FR_AO_ADD
    s.flags = fl | FR_FILM_GLASS * bool(scene.render.film_transparent and get(c, 'film_transparent_glass', False)) | FR_MOTION * bool(motion) | FR_DOF * bool(dof) | FR_LIGHT_CACHE * bool(t.light_cache)
    s.flags |= RTS_COMPAT * bool(t.restir_compatibility) | RTS_DUP * bool(t.restir_duplicates)
    s.flags |= RTS_LISTS * bool(t.light_lists) | RTS_HALF_LIGHT * (t.lighting_resolution == 'HALF' or ultra)  # half resolution light acts in the viewport only
    s.glassShadows = GLASS_SHADOWS.index(t.glass_shadows); s.subsurface = int(t.fast_subsurface); s.filmGlassRoughness = get(c, 'film_transparent_roughness', .1)
    s.shutter = scene.render.motion_blur_shutter if motion else 0.; s.shutterPosition = {'START': 0., 'CENTER': .5, 'END': 1.}[scene.render.motion_blur_position]; s.frameIndex = scene.frame_current & 0xffffffff
    ms = get(w, 'mist_settings'); s.mistStart, s.mistDepth, s.mistFalloff = (ms.start, ms.depth, {'QUADRATIC': 0, 'LINEAR': 1, 'INVERSE_QUADRATIC': 2}[ms.falloff]) if ms else (0, 25, 0)
    for f, _ in s._fields_:
        v = getattr(s, f)
        if isinstance(v, float) and not math.isfinite(v): setattr(s, f, 0.)
    return s


SHOWN = 'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD', 'VOLUME'  # what can be a shadow catcher. Lamps carry that mark as well (the one of Blender's own startup scene does), where it means nothing


def film_denoiser(s, t, able):
    """Denoise Over Time where it cannot work (able: Open Image Denoise 3 is there, a perspective or orthographic camera, no shadow catcher): shared light instead, with the samples that needs"""
    if s.denoiser != 12: return
    if able:  # samples: at most ; minSamples: every pixel. The library sees which pixels need more than that
        if s.samples < GAME_SAMPLES: s.minSamples, s.samples = s.samples, GAME_SAMPLES
        return
    s.denoiser = 8
    if t.samples == 0: s.samples = ULTRA_ANIM_FRAMES if t.tier == 'ULTRA' else ANIM_FRAMES


def view_denoiser(s, oidn3, plain):
    """Real-time tiers of the 3D view on Auto: Open Image Denoise 3 in its fast variant, on cards that run it fast (oidn3: tbInfo.oidn3), otherwise the library's own choice. plain: a perspective or orthographic camera; others are not rendered in real time"""
    if s.denoiser == NONE and s.tier in (1, 2) and oidn3 == 2 and plain: s.denoiser = 11
    if s.denoiser in (10, 11): s.flags |= RTS_LATER  # it needs seconds to start: ReBLUR until then


def build_preview(scene, view_layer, width, height, *, dof=False, steps=1, upscaling=True, oidn3=0):
    """A frame of Preview Animation: what the viewport would render, at the size of the video. Quality Fine: an Ultra Speed animation with few samples."""
    t = scene.tambora
    if t.animation_quality == 'FINE':  # preview.Job has set the rest
        s = build(scene, view_layer, width, height, dof=dof, animation=True)
        if s.denoiser == 8: s.denoiser = 9  # the quick filter: 186 instead of 238 ms a frame, 2 % more error
        return s
    s = build(scene, view_layer, width, height, viewport=True, dof=dof)
    if s.tier not in (1, 2): s.tier = 1  # the viewport is on a tier that does not render in real time: Speed
    s.passMask, s.samples, s.frameIndex = 1, steps, scene.frame_current & 0xffffffff
    if upscaling and (t.animation_denoiser == 'OIDN3' and oidn3 or t.animation_denoiser == 'AUTO' and oidn3 == 2 and s.denoiser in (NONE, 0, 1, 2, 3, 7, 10, 11)): s.denoiser, s.samples = 10, 1  # (oidn3: tbInfo.oidn3) it wants noise of one ray per pixel; two cost 16 ms more and gain little
    elif s.denoiser in (NONE, 0, 2, 3, 7, 10, 11): s.denoiser = 1
    if upscaling: upscale(t, s, t.animation_upscaling)
    return s


def unsupported(scene, view_layer, warn):
    """Render settings that have no effect. Reported once per render."""
    r, c = scene.render, getattr(scene, 'cycles', None)
    if r.use_motion_blur and any(p.handle_type != 'AUTO' or abs(p.location[1] - 1) > 1e-3 for p in r.motion_blur_shutter_curve.curves[0].points) and _curved(r): warn.add('The motion blur shutter curve is ignored')
    if get(c, 'rolling_shutter_type', 'NONE') != 'NONE' and r.use_motion_blur: warn.add('Rolling shutter is not supported')
    if r.use_simplify and (get(c, 'use_camera_cull', False) or get(c, 'use_distance_cull', False)): warn.add('Camera and distance culling are not supported: all objects are rendered')
    if scene.tambora.tier != 'RASTER' and get(c, 'use_fast_gi', False) and get(c, 'fast_gi_method', 'REPLACE') == 'REPLACE': warn.add('Fast GI Approximation (Replace) is ignored: bounced light is calculated in full, so the picture can be brighter than in Cycles')
    if len(view_layer.lightgroups) > 64: warn.add('Only the first 64 light groups are rendered')
    if len(view_layer.lightgroups) and scene.tambora.tier == 'RASTER': warn.add('The raster tier does not fill light group passes')
    if r.film_transparent and get(c, 'film_transparent_glass', False): warn.add('Transparent glass in the film is not supported: glass stays opaque in the alpha channel')
    if get(c, 'shading_system', False): warn.add('Open Shading Language nodes are not supported')
    if bpy.data.colorspace.working_space != 'Linear Rec.709': warn.add(f'The working colour space {bpy.data.colorspace.working_space} is treated as Linear Rec.709')


def _curved(r):
    """The default shutter curve is close to a box; only a clearly different one is worth a message."""
    m = r.motion_blur_shutter_curve; m.initialize(); return min(m.evaluate(m.curves[0], x) for x in (.25, .5, .75)) < .95


@bpy.app.handlers.persistent
def _upgrade(*_):
    """After a file is opened: a choice that is no longer offered becomes the default. That is a real-time denoiser for final renders (now Auto) and the animation mode
    that used one (now Every Frame on Its Own). Where this did not run (a linked scene), such a value reads as '' and renders as the default too."""
    for sc in bpy.data.scenes:
        t = sc.tambora; raw = t.bl_system_properties_get() if hasattr(t, 'bl_system_properties_get') else t
        if sc.library is not None or raw is None: continue
        for p in t.bl_rna.properties:
            if p.type == 'ENUM' and not p.is_enum_flag and raw.get(p.identifier) is not None and raw.get(p.identifier) not in {i.value for i in p.enum_items}: setattr(t, p.identifier, p.default)


def register():
    bpy.utils.register_class(TamboraSceneSettings); bpy.types.Scene.tambora = PointerProperty(type=TamboraSceneSettings); bpy.app.handlers.load_post.append(_upgrade)

def unregister():
    bpy.app.handlers.load_post.remove(_upgrade); del bpy.types.Scene.tambora; bpy.utils.unregister_class(TamboraSceneSettings)
