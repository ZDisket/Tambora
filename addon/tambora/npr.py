# SPDX-License-Identifier: GPL-3.0-or-later
"""Direct and indirect lighting for Blender's Shader to RGB, lowered to Tambora 0.1 VM instructions.

Only immutable values cross the evaluated graph boundary. Register expressions are
built in the same Builder as the rest of the material, including the downstream ramp.
"""
from math import pi, cos, sqrt, tan
from typing import NamedTuple

from . import vm

BLACK = (0.,) * 3
ONE = (1.,)
ZERO = (0.,)


class Lamp(NamedTuple):
    kind: str
    position: tuple
    axis: tuple            # From surface towards a Sun, local +Z for Area/Spot
    rgb: tuple             # Includes energy and the Lambert 1/pi
    shadow: bool
    diffuse: float = 1.
    specular: float = 1.
    cone: tuple = ()
    min_dist2: float = 1.e-6
    radius: float = 0.
    shape: int = 0
    axis_x: tuple = BLACK
    axis_y: tuple = BLACK
    color: tuple = (1.,) * 3
    power: float = 1.
    transmission: float = 1.
    cutoff: float = 0.
    basis: tuple = ()
    attributes: tuple = ()
    atlas_index: int = -1   # Stable analytic light index before per-sample resampling.


class State(NamedTuple):
    enabled: bool
    ambient: float
    lamps: tuple
    overflow: int = 0
    shadow_samples: int = 8
    transparent: bool = True
    gi: bool = False
    gi_samples: int = 8
    gi_strength: float = 1.
    gi_bounces: int = 1
    limit: int = 8
    sss_samples: int = 6


def snapshot(scene, walk, use_lights, light_color, diffuse_bit, glossy_bit):
    """Use the same instances, view layer and transforms as the engine's light upload."""
    from .compat import lamp_extras
    cfg = scene.tambora
    if not cfg.npr_enabled:
        return State(False, 0., ())
    candidates = []
    if use_lights:
        # Scene::setLights skips portals and invalid transforms, then moves
        # suns to the front with stable_partition. Count even zero-power
        # lights here, before applying Shader to RGB's optional filters.
        suns = locals_count = 0
        for index, item in zip(walk.lights, walk.which_l):
            light = item.light.type_recast()
            kind = light.type
            if kind not in {'SUN', 'POINT', 'SPOT', 'AREA'}:
                continue
            if kind == 'AREA' and getattr(getattr(light, 'cycles', None), 'is_portal', False):
                continue
            mat = walk.matrix[index].tolist()
            if not all(abs(x) <= 1.e18 for x in mat):
                continue
            if kind == 'SUN':
                slot = suns
                suns += 1
            else:
                slot = locals_count
                locals_count += 1
            if not light.energy:
                continue
            df = light.diffuse_factor if item.mask & diffuse_bit else 0.
            sf = light.specular_factor if item.mask & glossy_bit else 0.
            transmission = float(getattr(light, 'transmission_factor', 1.))
            if not df and not sf and not transmission:
                continue
            axis = (mat[2], mat[6], mat[10])
            length = sqrt(sum(x*x for x in axis)) or 1.
            axis = tuple(x / length for x in axis) if kind != 'POINT' else BLACK
            pos = (mat[3], mat[7], mat[11])
            radius, shape = (tan(min(light.angle * .5, 1.55)), 1) if kind == 'SUN' else (0., 0)
            ax = ay = BLACK
            cone, min_d2 = (), 1.e-6
            gain = float(light.energy) * cfg.npr_gain / pi
            if kind == 'AREA':
                sy = light.size_y if light.shape in ('RECTANGLE', 'ELLIPSE') else light.size
                area = light.size * sy * (pi / 4. if light.shape in ('DISK', 'ELLIPSE') else 1.)
                shape = 3 if light.shape in ('DISK', 'ELLIPSE') else 2
                ax = tuple(mat[i] * light.size * .5 for i in (0,4,8))
                ay = tuple(mat[i] * sy * .5 for i in (1,5,9))
                min_d2 = max(min_d2, area / pi)
                gain *= (1. if light.normalize else area) / pi
            elif kind in ('POINT', 'SPOT'):
                radius = float(light.shadow_soft_size)
                min_d2 = max(min_d2, radius ** 2)
                gain /= 4. * pi
                if not light.normalize:
                    gain *= 4. * pi * min_d2
                if kind == 'SPOT':
                    edge = cos(.5 * light.spot_size)
                    cone = (edge, (1. - edge) * light.spot_blend)
            color = tuple(light_color(light))
            rgb = tuple(gain * x for x in color)
            cutoff = float(light.cutoff_distance) if getattr(light, 'use_custom_distance', False) else 0.
            basis, attrs = lamp_extras(item,mat,light)
            if not any(rgb):
                continue
            lamp = Lamp(kind, pos, axis, rgb, bool(cfg.npr_shadows and light.use_shadow),
                        float(df), float(sf), cone, min_d2, radius, shape, ax, ay,
                        color, gain, transmission, cutoff, basis, attrs, slot)
            candidates.append((kind != 'SUN', item.name, lamp))
        candidates = [(local, name, lamp._replace(atlas_index=lamp.atlas_index + suns) if local else lamp)
                      for local, name, lamp in candidates]
    candidates.sort(key=lambda row: row[:2])
    limit = cfg.npr_max_lights
    return State(True, float(cfg.npr_ambient), tuple(row[2] for row in candidates[:limit]),
                 max(0, len(candidates) - limit), cfg.npr_shadow_samples,
                 cfg.npr_transparent_shadows, cfg.npr_gi, cfg.npr_gi_samples,
                 float(cfg.npr_gi_strength), cfg.npr_gi_bounces, limit,
                 0 if cfg.fast_subsurface else cfg.npr_sss_samples)


def _lamp_samples(lamp, samples):
    # Keep the VM instruction size unchanged. Ray tiers read only the low
    # byte. The upper 24 bits identify the light in Raster (0 = unknown).
    slot = lamp.atlas_index + 1
    return samples | (slot << 8 if 0 < slot < (1 << 24) else 0)


def visibility(n, lamp, position, softness):
    if not lamp.shadow:
        return (1.,)*3
    state, B = n.c.npr, n.b
    delta = lamp.axis if lamp.kind == 'SUN' else B.vmath('SUBTRACT',lamp.position,position)
    samples = state.shadow_samples if lamp.radius > 0. or lamp.shape >= 2 else 1
    n.p.uses_rays = True
    return B.emit('NPR_SHADOW', lamp.shape | (int(state.transparent) << 2),
                  (position, delta, lamp.axis_x, lamp.axis_y, (lamp.radius,), softness), (_lamp_samples(lamp,samples),))


def _direction(n, light):
    """Keep lamp falloff independent of the visibility at the front surface."""
    B = n.b
    P = n.c.position()
    if light.kind == 'SUN':
        L, falloff = light.axis, ONE
    else:
        delta = B.vmath('SUBTRACT', light.position, P)
        L = B.vmath('NORMALIZE', delta)
        d2 = B.vmath('DOT_PRODUCT', delta, delta)
        falloff = B.math('DIVIDE', ONE, B.math('MAXIMUM', d2, (light.min_dist2,)))
        if light.kind in ('SPOT', 'AREA'):
            cosine = B.vmath('DOT_PRODUCT', L, light.axis)
            if light.kind == 'AREA':
                factor = B.clamp01(cosine)
            else:
                edge, width = light.cone
                if width < 1.e-6:
                    factor = B.math('GREATER_THAN', cosine, (edge,))
                else:
                    x = B.clamp01(B.math('DIVIDE', B.math('SUBTRACT', cosine, (edge,)), (width,)))
                    factor = B.math('MULTIPLY', B.math('MULTIPLY', x, x),
                                    B.math('MULTIPLY_ADD', x, (-2.,), (3.,)))
            falloff = B.math('MULTIPLY', falloff, factor)
        if light.cutoff > 0.:
            x = B.math('MULTIPLY', d2, (1./max(1.e-12,light.cutoff**2),))
            y = B.clamp01(B.math('SUBTRACT',ONE,B.math('MULTIPLY',x,x)))
            falloff = B.math('MULTIPLY',falloff,B.math('MULTIPLY',y,y))
    return L, visibility(n,light,P,ONE), falloff


def _shade(n, kind, state):
    """Lambert diffuse and an optional roughness-controlled Blinn highlight."""
    B = n.b
    if kind == 'ShaderNodeLightAccumulation':
        from .compat import accumulation
        return accumulation(n)
    if kind == 'ShaderNodeEmission':
        return B.vmath('SCALE', n('Color'), s=n('Strength'))
    if kind not in {'ShaderNodeBsdfDiffuse', 'ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfGlossy',
                    'ShaderNodeBsdfAnisotropic', 'ShaderNodeBsdfToon', 'ShaderNodeBsdfTranslucent',
                    'ShaderNodeBsdfMetallic', 'ShaderNodeEeveeSpecular', 'ShaderNodeSubsurfaceScattering'}:
        n.warn('Shader to RGB uses the unlit color for ' + kind)
        return n.get('Color', n.get('Base Color', BLACK))
    normal = n.c.scene_normal()
    if n.linked('Normal'):
        normal = B.vmath('NORMALIZE', n('Normal'))
    if kind == 'ShaderNodeBsdfTranslucent':
        normal = B.vmath('SCALE', normal, s=(-1.,))
    spec, emission = BLACK, BLACK
    toon = kind == 'ShaderNodeBsdfToon'
    if kind == 'ShaderNodeBsdfPrincipled':
        base = n('Base Color')
        metal = B.clamp01(n('Metallic'))
        opacity = B.math('SUBTRACT', ONE, B.clamp01(n('Transmission Weight')))
        diffuse = B.vmath('SCALE', base, s=B.math('MULTIPLY', opacity, B.math('SUBTRACT', ONE, metal)))
        dielectric = B.vmath('SCALE', n('Specular Tint'), s=B.math('MULTIPLY', (.08,), n('Specular IOR Level')))
        spec = B.mixrgb('MIX', metal, dielectric, base)
        emission = B.vmath('SCALE', n('Emission Color'), s=n('Emission Strength'))
    elif kind == 'ShaderNodeEeveeSpecular':
        diffuse, spec, emission = n('Base Color'), n('Specular'), n('Emissive Color')
    elif kind in ('ShaderNodeBsdfGlossy','ShaderNodeBsdfAnisotropic','ShaderNodeBsdfMetallic') or (toon and n.node.component == 'GLOSSY'):
        diffuse, spec = BLACK, n.get('Color', n.get('Base Color', BLACK))
    else:
        diffuse = n('Color')
    # Keep specular, indirect light, alpha and self-emission separate from
    # direct diffuse scattering. Zero weight compiles to the old graph.
    scatter = None
    if (state.sss_samples and n.c.what == 'surface' and not vm.is_zero(diffuse)
            and kind in ('ShaderNodeBsdfPrincipled','ShaderNodeSubsurfaceScattering')):
        principled = kind == 'ShaderNodeBsdfPrincipled'
        weight = B.clamp01(n('Subsurface Weight')) if principled else ONE
        if not vm.is_zero(weight):
            prefix = 'Subsurface ' if principled else ''
            scale = B.math('MAXIMUM', ZERO, n(prefix+'Scale'))
            radius = B.vmath('SCALE',n(prefix+'Radius'),s=scale)
            if not vm.is_zero(radius):
                method = n.node.subsurface_method if principled else n.node.falloff
                scatter = vm.SSS_METHODS[method], base if principled else diffuse, radius, weight
    lit = B.vmath('SCALE', diffuse, s=(state.ambient,))
    if state.gi and state.gi_strength > 0. and not vm.is_zero(diffuse) and n.c.what == 'surface':
        n.p.uses_rays = True
        gi = B.emit('NPR_GI', (state.gi_bounces<<1) | int(state.transparent),
                    (normal,), (state.gi_samples,state.limit))
        lit = B.vmath('ADD', lit, B.vmath('SCALE', B.vmath('MULTIPLY',diffuse,gi), s=(state.gi_strength,)))
    if not vm.is_zero(spec):
        V = B.emit('GEOM', 4, (), (0,))
        rough = B.clamp01(n.get('Roughness', n.get('Size', (.5,))))
        exponent = B.math('DIVIDE', (2.,), B.math('MAXIMUM', (.003,), B.math('MULTIPLY', rough, rough)))
    for lamp in state.lamps:
        L, front, falloff = _direction(n, lamp)
        visibility = B.vmath('SCALE',front,s=falloff)
        # Keep OP_MATH in the tiny sun-only shader specialization. In the
        # clamp-only variant the 3070 Laptop driver can lose the ray result.
        cosine = B.math('MAXIMUM', ZERO, B.clamp01(B.vmath('DOT_PRODUCT', normal, L)))
        term = B.vmath('SCALE', diffuse, s=(lamp.diffuse,))
        if not vm.is_zero(spec) and lamp.specular:
            H = B.vmath('NORMALIZE', B.vmath('ADD', L, V))
            hot = B.math('POWER', B.clamp01(B.vmath('DOT_PRODUCT', H, normal)), exponent)
            term = B.vmath('ADD', term, B.vmath('SCALE', spec, s=B.math('MULTIPLY', hot, (lamp.specular,))))
        if toon and n.node.component == 'DIFFUSE':
            edge = B.math('COSINE', B.math('MULTIPLY', n('Size'), (pi * .5,)))
            width = B.math('MAXIMUM', n('Smooth'), (.00001,))
            cosine = B.clamp01(B.math('DIVIDE', B.math('SUBTRACT', cosine, edge), width))
        term = B.vmath('MULTIPLY', term, visibility)
        factor = cosine
        contribution = B.vmath('SCALE', B.vmath('MULTIPLY', term, lamp.rgb), s=factor)
        if scatter and lamp.diffuse > 0.:
            method, albedo, radius, weight = scatter
            n.p.uses_rays = True
            delta = L if lamp.kind == 'SUN' else B.vmath('SUBTRACT',lamp.position,n.c.position())
            mode = method | (int(lamp.kind == 'SUN') << 2) | (int(lamp.shadow) << 3) | (int(state.transparent) << 4)
            correction = B.emit('NPR_SSS', mode, (normal,delta,albedo,radius,front), (_lamp_samples(lamp,state.sss_samples),))
            multiplier = B.math('MULTIPLY',weight,B.math('MULTIPLY',falloff,(lamp.diffuse,)))
            scattered = B.vmath('MULTIPLY', B.vmath('MULTIPLY',diffuse,lamp.rgb), correction)
            contribution = B.vmath('ADD',contribution,B.vmath('SCALE',scattered,s=multiplier))
        lit = B.vmath('ADD', lit, contribution)
    return B.vmath('ADD', lit, emission)


def convert(n, out, state):
    """Evaluate a local shader subtree. Only the downstream material emits closures."""
    c, B = n.c, n.b
    alpha = out == 'Alpha'
    zero = ZERO if alpha else BLACK
    if state.overflow:
        n.warn(f'Shader to RGB skipped {state.overflow} lamps. Raise the light limit in Render Properties.')
    seen = {}

    def walk(scope, socket, depth=0):
        link = scope.links.get(socket.as_pointer()) if socket is not None else None
        if link is None or depth > 96:
            return zero
        src, pin = link.from_node, link.from_socket
        key = scope.ids, src.as_pointer(), pin.identifier
        if key not in seen:
            seen[key] = zero
            seen[key] = visit(scope, src, pin, depth+1)
        return seen[key]

    def visit(scope, src, pin, depth):
        kind = src.bl_idname
        if pin.type != 'SHADER':
            return ONE if alpha else c.convert(c.output(scope, src, pin), vm.kind_of(pin), 'c')
        if src.mute:
            return next((walk(scope, il.from_socket, depth) for il in src.internal_links
                         if il.to_socket == pin), zero)
        if kind == 'NodeReroute':
            return walk(scope, src.inputs[0], depth)
        if kind == 'NodeGroupInput':
            return walk(scope.parent, vm.socket(scope.group.inputs, pin.identifier), depth) if scope.parent else zero
        if vm.is_group(src):
            group = c.group_output(src, pin)
            return walk(scope.sub(src), group[1], depth) if group else zero
        sub = vm.N(c, scope, src)
        if kind in ('ShaderNodeAddShader', 'ShaderNodeMixShader'):
            f = B.clamp01(sub('Fac')) if kind == 'ShaderNodeMixShader' else None
            if vm.is_const(f) and f[0] in (0., 1.):
                return walk(scope, sub.sock('Shader_001' if f[0] else 'Shader'), depth)
            a = walk(scope, sub.sock('Shader'), depth)
            b = walk(scope, sub.sock('Shader_001'), depth)
            if f is not None:
                return B.mix1(f, a, b) if alpha else B.mixrgb('MIX', f, a, b)
            return B.clamp01(B.math('ADD', a, b)) if alpha else B.vmath('ADD', a, b)
        if kind in ('ShaderNodeBsdfTransparent', 'ShaderNodeHoldout'):
            return zero
        if kind == 'ShaderNodeEeveeSpecular':
            opacity = B.math('SUBTRACT', ONE, B.clamp01(sub('Transparency')))
            return opacity if alpha else B.vmath('SCALE', _shade(sub, kind, state), s=opacity)
        if alpha:
            return B.clamp01(sub('Alpha')) if kind == 'ShaderNodeBsdfPrincipled' else ONE
        result = _shade(sub, kind, state)
        if kind == 'ShaderNodeBsdfPrincipled':
            result = B.vmath('SCALE', result, s=B.clamp01(sub('Alpha')))
        return result

    return walk(n.sc, n.node.inputs[0])
