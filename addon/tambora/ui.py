"""Panels. Blender's and Cycles' own panels are reused wherever they edit data that Tambora reads."""
import bpy
from . import properties
from bpy.types import Panel
from .properties import KNOBS, auto_samples, shares_light, steady

ENGINE = 'TAMBORA'
# Cycles panels whose settings Tambora honours. They only exist while the bundled Cycles add-on is enabled.
CYCLES = '''CYCLES_RENDER_PT_light_paths CYCLES_RENDER_PT_light_paths_max_bounces CYCLES_RENDER_PT_light_paths_clamping CYCLES_RENDER_PT_light_paths_caustics CYCLES_RENDER_PT_film CYCLES_RENDER_PT_film_transparency
CYCLES_RENDER_PT_film_pixel_filter CYCLES_RENDER_PT_motion_blur CYCLES_RENDER_PT_motion_blur_curve CYCLES_RENDER_PT_passes CYCLES_RENDER_PT_passes_data CYCLES_RENDER_PT_passes_light CYCLES_RENDER_PT_passes_crypto CYCLES_RENDER_PT_passes_aov
CYCLES_RENDER_PT_filter CYCLES_RENDER_PT_simplify CYCLES_RENDER_PT_simplify_viewport CYCLES_RENDER_PT_simplify_render CYCLES_PT_post_processing CYCLES_CAMERA_PT_dof CYCLES_CAMERA_PT_dof_aperture CYCLES_PT_context_material
CYCLES_OBJECT_PT_motion_blur CYCLES_OBJECT_PT_visibility CYCLES_OBJECT_PT_visibility_ray_visibility CYCLES_LIGHT_PT_preview CYCLES_LIGHT_PT_light CYCLES_LIGHT_PT_settings CYCLES_LIGHT_PT_nodes CYCLES_LIGHT_PT_beam_shape
CYCLES_WORLD_PT_preview CYCLES_WORLD_PT_surface CYCLES_WORLD_PT_volume CYCLES_WORLD_PT_mist CYCLES_WORLD_PT_ray_visibility CYCLES_WORLD_PT_settings CYCLES_WORLD_PT_settings_surface CYCLES_MATERIAL_PT_preview CYCLES_MATERIAL_PT_surface
CYCLES_MATERIAL_PT_volume CYCLES_MATERIAL_PT_displacement CYCLES_MATERIAL_PT_settings CYCLES_MATERIAL_PT_settings_surface'''.split()
# Fallbacks without Cycles: Eevee panels that edit core data only
EEVEE = '''DATA_PT_camera_dof DATA_PT_camera_dof_aperture DATA_PT_EEVEE_light DATA_PT_spot EEVEE_MATERIAL_PT_context_material EEVEE_MATERIAL_PT_surface EEVEE_MATERIAL_PT_volume MATERIAL_PT_preview EEVEE_WORLD_PT_surface EEVEE_WORLD_PT_volume
EEVEE_WORLD_PT_mist RENDER_PT_eevee_motion_blur VIEWLAYER_PT_layer_passes VIEWLAYER_PT_eevee_layer_passes_data VIEWLAYER_PT_layer_passes_aov VIEWLAYER_PT_layer_passes_cryptomatte OBJECT_PT_visibility RENDER_PT_simplify RENDER_PT_post_processing'''.split()
ALWAYS = ('OBJECT_PT_shadow_terminator', 'VIEWLAYER_PT_override')
SKIP = {'DATA_PT_light', 'DATA_PT_preview', 'DATA_PT_spot', 'DATA_PT_falloff_curve', 'NODE_DATA_PT_light', 'NODE_DATA_PT_spot', 'OBJECT_PT_visibility', 'RENDER_PT_simplify', 'RENDER_PT_post_processing', 'MATERIAL_PT_preview', 'DATA_PT_camera_dof'}
_touched = []


def _subclasses():
    sub = {}; stack = [Panel]
    while stack: c = stack.pop(); stack += c.__subclasses__(); sub[c] = None
    return list(sub)


def _panels():
    sub = _subclasses()
    cycles = bpy.context.preferences.addons.get('cycles') is not None if bpy.context.preferences else True
    names = set(ALWAYS) | set(CYCLES if cycles else EEVEE)
    for p in dict.fromkeys(sub):
        ce = getattr(p, 'COMPAT_ENGINES', None)
        if ce is None or p.__module__.startswith(__package__): continue
        base = p.__name__.replace('NODE_', '', 1) if p.__name__.startswith('NODE_') else p.__name__  # node editor sidebar twins
        if p.__name__ in names or base in names or ('BLENDER_RENDER' in ce and p.__name__ not in SKIP): yield p


def add_compat():
    """Cycles panels inherit one shared set from a mixin, and many poll that mixin instead of their own class. So the mixin gets the engine,
    and the panels that make no sense here get a set of their own without it."""
    wanted = list(_panels()); everything = _subclasses(); mixins = {b for p in wanted if 'COMPAT_ENGINES' not in p.__dict__ for b in p.__mro__[1:] if 'COMPAT_ENGINES' in b.__dict__}; keep = set(wanted)
    for p in everything:
        if p not in keep and 'COMPAT_ENGINES' not in p.__dict__ and any(b in mixins for b in p.__mro__): p.COMPAT_ENGINES = set(p.COMPAT_ENGINES); _touched.append((p, False))
    for p in [*mixins, *(p for p in wanted if 'COMPAT_ENGINES' in p.__dict__)]:
        if ENGINE not in p.COMPAT_ENGINES: p.COMPAT_ENGINES.add(ENGINE); _touched.append((p, True))


def remove_compat():
    for p, own in _touched:
        if own: p.COMPAT_ENGINES.discard(ENGINE)
        elif 'COMPAT_ENGINES' in p.__dict__: del p.COMPAT_ENGINES
    _touched.clear()


class _Base:
    bl_space_type = 'PROPERTIES'; bl_region_type = 'WINDOW'; bl_context = 'render'; COMPAT_ENGINES = {ENGINE}
    @classmethod
    def poll(cls, context): return context.engine in cls.COMPAT_ENGINES
    def setup(self): self.layout.use_property_split = True; self.layout.use_property_decorate = False; return self.layout


class TAMBORA_RENDER_PT_sampling(_Base, Panel):
    bl_label = 'Sampling'
    def draw(self, context):
        l = self.setup(); t = context.scene.tambora; l.prop(t, 'use_cycles_settings')
        if not t.use_cycles_settings: l.prop(t, 'noise_threshold'); l.prop(t, 'min_samples')
        from . import shaders
        st = shaders.status()
        if st: l.label(text=f'Preparing shaders {st["done"]} of {st["total"]}', icon='TIME')


class _Quality:
    prefix = ''
    def draw(self, context):
        l = self.setup(); t = context.scene.tambora; p = self.prefix; l.prop(t, p + 'tier_menu')
        fast = not p and t.tier == 'ACCUMULATE'  # the budget is about final renders of the path traced tier
        if fast: l.prop(t, 'budget'); fast = t.budget == 'FAST'
        if fast: l.prop(t, 'budget_noise')
        if p:
            zh=bpy.app.translations.locale.startswith('zh') and context.preferences.view.use_translate_interface
            l.prop(t,'preview_interpolation',text='播放时运动补偿插帧' if zh else 'Motion Interpolation')
            if t.preview_interpolation:
                l.label(text='仅不透明视口 · 可能延迟半帧' if zh else 'Opaque views · half-frame delay',icon='INFO')
        if getattr(t,p+'tier') in ('RASTER','HYBRID','FULL','ULTRA'):
            zh=bpy.app.translations.locale.startswith('zh') and context.preferences.view.use_translate_interface
            l.prop(t,p+'dlss',text='NVIDIA DLSS')
            if getattr(t,p+'dlss')!='OFF':
                if context.scene.render.film_transparent:
                    l.label(text='透明背景将使用原生分辨率' if zh else 'Transparent film uses native resolution',icon='INFO')
                elif not properties.dlss_ready():
                    l.label(text='未安装 DLSS 运行组件' if zh else 'DLSS provider not installed',icon='ERROR')
                elif getattr(t,p+'dlss').startswith('RR_'):
                    if getattr(t,p+'tier')=='RASTER':
                        l.label(text='光栅档仅使用 DLSS 超分或 DLAA' if zh else 'Raster uses SR or DLAA only',icon='INFO')
                    elif not p and getattr(getattr(context.scene.camera,'data',None),'dof',None) and context.scene.camera.data.dof.use_dof:
                        l.label(text='相机景深启用时使用超分或 DLAA' if zh else 'Depth of field uses SR or DLAA',icon='INFO')
                    elif not properties.rr_ready():
                        l.label(text='缺少光线重建组件，使用超分或 DLAA' if zh else 'RR missing, using SR or DLAA',icon='ERROR')
                    else:
                        l.label(text='DLSS 光线重建接管降噪' if zh else 'DLSS Ray Reconstruction denoising',icon='INFO')
                elif getattr(t,p+'tier')!='RASTER':
                    l.label(text='使用实时降噪和 DLSS' if zh else 'Real-time denoising + DLSS',icon='INFO')
                if not p:
                    l.label(text='仅合成通道，不含运动模糊' if zh else 'Combined only, without motion blur')
        if p and t.preview_tier in ('ULTRA', 'HYBRID', 'FULL') and t.preview_dlss=='OFF':
            l.prop(t, 'upscaling')
            if t.upscaling != 'OFF': l.prop(t, 'upscale_sharpness')
        l.prop(t, p + 'samples'); c = getattr(context.scene, 'cycles', None)
        if getattr(t, p + 'tier') == 'PATH_PREVIEW':
            l.label(text='GPU reconstruction · softer detail')
            if not getattr(t, p + 'samples'): l.label(text='32 frames while idle' if p else '4 samples per frame')
        elif not p and t.tier in ('ULTRA', 'HYBRID', 'FULL') and t.samples == 0: l.label(text=f'Up to {auto_samples(t.tier)} samples, then denoised')
        if not p and t.tier in ('ULTRA', 'HYBRID', 'FULL'):
            r = context.scene.render; l.prop(t, 'animation'); t.animation == 'AUTO' and l.label(text='Animations: denoised over time' if steady(t) else 'Animations: light shared between frames' if shares_light(t) else 'Animations: every frame on its own'); l.prop(r, 'use_persistent_data', text='Persistent Data')  # Blender's setting, also under Performance
            if not r.use_persistent_data: l.label(text='Faster animations, more memory')
        elif getattr(t, p + 'samples') == 0 and c: l.label(text=f'{"At most " if fast else ""}{getattr(c, p + "samples")} samples from the Cycles settings')
        if fast and t.denoiser not in ('AUTO', 'OIDN', 'OIDN_FAST'): l.label(text='Fast needs Open Image Denoise: rendering as Cycles', icon='INFO')
        if not p:
            c = l.row(align=True); c.scale_y = 1.3; q = c.operator('render.render', text='Render Animation', icon='RENDER_ANIMATION'); q.animation = q.use_viewport = True
            c.operator('tambora.fast_animation', icon='RENDER_ANIMATION')


class _Effects:
    bl_options = {'DEFAULT_CLOSED'}; prefix = ''
    def draw(self, context):
        c = self.setup().column()
        for k in KNOBS:
            if k == 'denoiser' and getattr(context.scene.tambora, self.prefix + 'tier') == 'PATH_PREVIEW': continue
            c.prop(context.scene.tambora, self.prefix + k)


class TAMBORA_RENDER_PT_viewport(_Quality, _Base, Panel): bl_label = 'Viewport'; bl_parent_id = 'TAMBORA_RENDER_PT_sampling'; prefix = 'preview_'
class TAMBORA_RENDER_PT_viewport_effects(_Effects, _Base, Panel): bl_label = 'Effects'; bl_parent_id = 'TAMBORA_RENDER_PT_viewport'; prefix = 'preview_'
class TAMBORA_RENDER_PT_final(_Quality, _Base, Panel): bl_label = 'Render'; bl_parent_id = 'TAMBORA_RENDER_PT_sampling'
class TAMBORA_RENDER_PT_final_effects(_Effects, _Base, Panel): bl_label = 'Effects'; bl_parent_id = 'TAMBORA_RENDER_PT_final'


class TAMBORA_RENDER_PT_paths(_Base, Panel):
    bl_label = 'Light Paths'; bl_options = {'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls, context): return super().poll(context) and not (context.scene.tambora.use_cycles_settings and hasattr(context.scene, 'cycles'))
    def draw(self, context):
        l = self.setup(); t = context.scene.tambora; c = l.column(align=True)
        for n in ('max_bounces', 'diffuse_bounces', 'glossy_bounces', 'transmission_bounces', 'volume_bounces', 'transparent_bounces'): c.prop(t, n)
        c = l.column(align=True, heading='Clamping'); c.prop(t, 'clamp_direct'); c.prop(t, 'clamp_indirect'); c = l.column(); c.prop(t, 'filter_glossy'); c.prop(t, 'filter_width'); c.prop(t, 'film_exposure')


class TAMBORA_RENDER_PT_performance(_Base, Panel):
    bl_label = 'Performance'; bl_options = {'DEFAULT_CLOSED'}
    def draw(self, context):
        l = self.setup(); t = context.scene.tambora; r = context.scene.render; c = l.column(); c.prop(t, 'light_candidates'); c.prop(t, 'texture_bias'); c.prop(t, 'ao_distance'); c.prop(t, 'glass_shadows'); c.prop(t, 'fast_subsurface'); c.prop(t, 'light_cache'); c.prop(t, 'early_stop'); c.prop(t, 'hair_shape')
        c = l.column(heading='ReSTIR'); c.prop(t, 'restir_compatibility'); c.prop(t, 'restir_duplicates')
        c = l.column(heading='Lighting'); c.prop(t, 'light_lists'); c.prop(t, 'lighting_resolution')
        c = l.column(); c.prop(r, 'use_persistent_data', text='Persistent Data'); c.prop(t, 'reuse_assets'); c.prop(t, 'use_persistent_gpu'); c.prop(r, 'preview_pixel_size', text='Viewport Pixel Size'); c.prop(t, 'use_adaptive_resolution'); c = l.column(heading='Debug'); c.prop(t, 'force_no_rt'); c.prop(t, 'validation')
        from . import shaders
        c = l.column(); p = shaders.prefs()
        if p is not None: c.prop(p, 'background_shaders')
        shaders.draw_status(c)


class TAMBORA_RENDER_PT_preview(_Base, Panel):
    bl_label = 'Preview Animation'; bl_parent_id = 'TAMBORA_RENDER_PT_sampling'
    def draw(self, context):
        from . import preview
        l = self.setup(); t = context.scene.tambora; l.prop(t, 'animation_quality'); fine = t.animation_quality == 'FINE'
        l.prop(t, 'animation_samples' if fine else 'animation_upscaling')  # Fine renders every pixel
        if not fine: l.prop(t, 'animation_denoiser')
        if not fine and t.preview_tier in ('RASTER', 'ACCUMULATE', 'PATH_PREVIEW'): l.label(text='Rendered in Speed', icon='INFO')
        c = l.column(align=True); c.scale_y = 1.3; c.operator('tambora.preview_animation', icon='RENDER_ANIMATION')
        if preview.last.get('frames'): c.operator('tambora.preview_play', icon='PLAY'); l.label(text=f'{preview.last["frames"]} frames in {preview.last["seconds"]:.0f} s')


class TAMBORA_RENDER_PT_npr(_Base, Panel):
    bl_label = 'NPR · Shader to RGB'
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.tambora, 'npr_enabled', text='')

    def draw(self, context):
        l = self.setup()
        t = context.scene.tambora
        l.active = t.npr_enabled
        zh = bpy.app.translations.locale.startswith('zh') and context.preferences.view.use_translate_interface
        for key, label in (('npr_gain', '直射光强度'), ('npr_ambient', '环境补光'),
                           ('npr_max_lights', '灯光数量上限'), ('npr_shadows', '阴影'),
                           ('npr_shadow_samples', '光追阴影采样'), ('npr_transparent_shadows', '透明投影'),
                           ('npr_sss_samples', '次表面散射采样'),
                           ('npr_gi', '漫反射全局光照'), ('npr_gi_strength', '间接光强度'),
                           ('npr_gi_samples', '全局光照采样'), ('npr_gi_bounces', '漫反射反弹次数')):
            row = l.row()
            if key == 'npr_shadow_samples': row.active = t.npr_shadows
            if key == 'npr_sss_samples': row.active = t.npr_shadows and not t.fast_subsurface
            if key == 'npr_transparent_shadows': row.active = t.npr_shadows or t.npr_gi
            if key.startswith('npr_gi_'): row.active = t.npr_gi
            if zh: row.prop(t, key, text=label)
            else: row.prop(t, key)
        if (t.npr_shadows or t.npr_gi) and 'RASTER' in (t.preview_tier, t.tier):
            l.label(text='光栅透射需开启阴影图和灯光投影' if zh else 'Raster transmission needs shadow maps and lamp shadows', icon='INFO')
            if t.npr_gi: l.label(text='节点内间接光仍需光追档' if zh else 'In-node GI requires ray tracing',icon='INFO')


def _npr_add(self, context):
    space = context.space_data
    if (context.engine == ENGINE and getattr(space, 'tree_type', '') == 'ShaderNodeTree'
            and getattr(space, 'shader_type', '') == 'OBJECT'):
        op = self.layout.operator('node.add_node', text='Shader to RGB', icon='NODE')
        op.type = 'ShaderNodeShaderToRGB'
        op.use_transform = True


class TAMBORA_RENDER_PT_advanced(_Base, Panel):
    bl_label = 'Advanced'; bl_options = {'DEFAULT_CLOSED'}
    def draw(self, context): l = self.setup(); l.prop(context.scene.tambora, 'show_path_tiers'); l.prop(context.scene.tambora, 'fast_meshes')


classes = (TAMBORA_RENDER_PT_sampling, TAMBORA_RENDER_PT_viewport, TAMBORA_RENDER_PT_viewport_effects, TAMBORA_RENDER_PT_final, TAMBORA_RENDER_PT_final_effects, TAMBORA_RENDER_PT_preview, TAMBORA_RENDER_PT_paths, TAMBORA_RENDER_PT_performance, TAMBORA_RENDER_PT_npr, TAMBORA_RENDER_PT_advanced)

def register():
    for c in classes: bpy.utils.register_class(c)
    add_compat()
    from . import compat
    compat.register_menus()
    bpy.types.NODE_MT_category_shader_color.append(_npr_add)

def unregister():
    bpy.types.NODE_MT_category_shader_color.remove(_npr_add)
    from . import compat
    compat.unregister_menus()
    remove_compat()
    for c in reversed(classes): bpy.utils.unregister_class(c)
