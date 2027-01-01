# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.3 EEVEE material-lighting nodes, compiled with the Tambora VM.

Blender's light-index links are GPU internals. We evaluate each public Light
input separately per lamp. The VM pools identical expressions, so a shared
texture or geometry expression does not generally imply repeated GPU work.
"""
from . import vm

_ZERO = (0.0,)
_ONE = (1.0,)
_BLACK = (0.0,) * 3
_WHITE = (1.0,) * 3
_NPR_NODES = frozenset(('ShaderNodeShaderToRGB', 'ShaderNodeLightAccumulation',
                        'ShaderNodeEeveeSpecular'))


def material_output(tree):
    """Return a specialized EEVEE / common NPR output, else defer to the caller.

    Inspect only the connected surface graph, walking groups by output socket.
    A node parked elsewhere in an asset should not redirect its Cycles output.
    """
    outputs = [n for n in tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial' and not n.mute]
    if not outputs:
        return None
    # An EEVEE-only material has no competing target. Even a plain Diffuse
    # closure should be usable in that case, e.g. a GI bounce card.
    if all(n.target == 'EEVEE' for n in outputs):
        return next((n for n in outputs if n.is_active_output), outputs[0])
    if len(outputs) == 1:
        return None
    root = vm.Scope(tree)
    for target in ('EEVEE', 'ALL'):
        candidates = [n for n in outputs if n.target == target]
        node = next((n for n in candidates if n.is_active_output), candidates[0] if candidates else None)
        if not node:
            continue
        stack = [(root, vm.socket(node.inputs, 'Surface'))]
        visited = set()
        while stack:
            scope, pin = stack.pop()
            if pin is None or len(scope.ids) > 64:
                continue
            link = scope.links.get(pin.as_pointer())
            if link is None:
                continue
            src, output = link.from_node, link.from_socket
            key = scope.ids, output.as_pointer()
            if key in visited:
                continue
            visited.add(key)
            if src.mute:
                stack.extend((scope, i.from_socket) for i in src.internal_links if i.to_socket == output)
            elif src.bl_idname in _NPR_NODES:
                return node
            elif src.bl_idname == 'NodeGroupInput':
                if scope.parent:
                    stack.append((scope.parent, vm.socket(scope.group.inputs, output.identifier)))
            elif vm.is_group(src):
                if not src.node_tree:
                    continue
                outs = [n for n in src.node_tree.nodes if n.bl_idname == 'NodeGroupOutput' and not n.mute]
                group = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
                if group:
                    stack.append((scope.sub(src), vm.socket(group.inputs, output.identifier)))
            else:
                stack.extend((scope, x) for x in src.inputs if x.is_linked)
    return None


def _rgba(value):
    if isinstance(value, (bool, int, float)):
        return (float(value),) * 4
    if isinstance(value, (str, bytes)) or not hasattr(value, '__len__') or not 1 <= len(value) <= 4:
        return None
    if not all(isinstance(x, (bool, int, float)) for x in value):
        return None
    v = tuple(map(float, value))
    return v * 4 if len(v) == 1 else (v + (0.0,) * (3 - len(v)) + (1.0,))[:4]


def lamp_extras(item, mat, light):
    """Snapshot matrix rows and numeric lamp properties, never evaluated RNA handles."""
    from mathutils import Matrix
    rows = tuple(tuple(float(v) for v in mat[i:i+3]) for i in (0, 4, 8))
    inv = Matrix(rows).inverted_safe()
    basis = rows, tuple(tuple(row) for row in inv)
    attrs = {}
    for ob in (light, getattr(item, 'ob', None)):
        if ob is None:
            continue
        try:
            for key in ob.keys():
                value = _rgba(ob[key])
                if value is not None:
                    attrs[key] = value
        except (AttributeError, ReferenceError, TypeError, ValueError, KeyError):
            # Some evaluated datablocks have no accessible ID property group.
            continue
    return basis, tuple(sorted(attrs.items()))


def _lamp(n):
    lamp = getattr(n.c, '_npr_current_light', None)
    if lamp is None:
        n.warn('Light nodes must feed a Light input of Light Accumulation')
    return lamp


def light_attribute(n, out, name):
    lamp = _lamp(n)
    if lamp is None:
        return None
    if name in ('is_sun', 'is_spot', 'is_point', 'is_area'):
        value = (float(name[3:].upper() == lamp.kind),) * 4
    elif name == 'cutoff_distance':
        value = (1.e20 if lamp.kind == 'SUN' else lamp.cutoff or 1.e20,) * 4
    else:
        value = dict(lamp.attributes).get(name)
        if value is None:
            return None
    if out == 'Alpha':
        return (value[3],)
    if out == 'Fac':
        return (sum(value[:3]) / 3.,)
    return value[:3]


def light_transform(n):
    """Convert through world space with the local light's affine frame."""
    lamp = _lamp(n)
    v = n('Vector')
    a, b = n.node.convert_from, n.node.convert_to
    if not lamp or not lamp.basis or a == b:
        return v
    B = n.b
    kind = ('POINT', 'VECTOR', 'NORMAL').index(n.node.vector_type)
    space = {'WORLD': 0, 'OBJECT': 1, 'CAMERA': 2}
    rows, inv = lamp.basis

    def transform(x, forward):
        if kind == 0 and not forward:
            x = B.vmath('SUBTRACT', x, lamp.position)
        matrix = rows if forward else inv
        if kind == 2:
            matrix = tuple(zip(*(inv if forward else rows)))
        y = B.comb3(*(B.vmath('DOT_PRODUCT', x, row) for row in matrix))
        if kind == 0 and forward:
            return B.vmath('ADD', y, lamp.position)
        return B.vmath('NORMALIZE', y) if kind == 2 else y

    if a == 'LIGHT':
        v = transform(v, True)
    elif a != 'WORLD':
        v = B.emit('VTRANSFORM', kind | space[a] << 2, (v,))
    if b == 'LIGHT':
        return transform(v, False)
    return B.emit('VTRANSFORM', kind | space[b] << 4, (v,)) if b != 'WORLD' else v


def _mask(B, lamp, direction, d2):
    if lamp.kind == 'SUN':
        return _ONE
    mask = _ONE
    if lamp.cutoff > 0.:
        # EEVEE's smooth cutoff: saturate(1 - (distance / radius)^4)^2.
        x = B.math('MULTIPLY', d2, (1. / max(1.e-12, lamp.cutoff ** 2),))
        y = B.clamp01(B.math('SUBTRACT', _ONE, B.math('MULTIPLY', x, x)))
        mask = B.math('MULTIPLY', y, y)
    if lamp.kind in ('SPOT', 'AREA'):
        cos = B.vmath('DOT_PRODUCT', direction, lamp.axis)
        if lamp.kind == 'AREA':
            return B.math('MULTIPLY', mask, B.math('GREATER_THAN', cos, _ZERO))
        edge, width = lamp.cone
        if width > 1.e-6:
            x = B.clamp01(B.math('DIVIDE', B.math('SUBTRACT', cos, (edge,)), (width,)))
            angle = B.math('MULTIPLY', B.math('MULTIPLY', x, x),
                           B.math('MULTIPLY_ADD', x, (-2.,), (3.,)))
        else:
            angle = B.math('GREATER_THAN', cos, (edge,))
        mask = B.math('MULTIPLY', mask, angle)
    return mask


def light_node(n, out):
    """Evaluate only the requested output. Mask, power and shadow are independent."""
    lamp = _lamp(n)
    if lamp is None:
        return None
    if n.node.bl_idname == 'ShaderNodeLightInfo':
        return {'Color': lamp.color, 'Power': (lamp.power,), 'Position': lamp.position}.get(out)
    B = n.b
    pos = n('Position') if n.linked('Position') else n.c.position()
    if n.node.bl_idname == 'ShaderNodeShadowRaycast':
        if not lamp.shadow:
            return _WHITE
        from .npr import visibility
        return visibility(n, lamp, pos, B.clamp01(n('Softness')))
    if lamp.kind == 'SUN':
        direction, d2 = lamp.axis, _ONE
    else:
        delta = B.vmath('SUBTRACT', lamp.position, pos)
        direction = B.vmath('NORMALIZE', delta)
        d2 = B.vmath('DOT_PRODUCT', delta, delta)
    if out == 'Direction':
        return direction
    if out == 'Distance':
        return B.math('SQRT', d2)
    if out == 'Mask':
        return _mask(B, lamp, direction, d2)
    if out != 'Factor':
        return None
    normal = B.vmath('NORMALIZE', n('Normal')) if n.linked('Normal') else n.c.scene_normal()
    value = B.clamp01(B.vmath('DOT_PRODUCT', normal, direction))
    if n.node.mode == 'GLOSSY':
        view = B.emit('GEOM', 4, (), (0,))
        h = B.vmath('NORMALIZE', B.vmath('ADD', direction, view))
        rough = B.clamp01(n('Roughness'))
        exp = B.math('DIVIDE', (2.,), B.math('MAXIMUM', (.003,), B.math('MULTIPLY', rough, rough)))
        hot = B.math('POWER', B.clamp01(B.vmath('DOT_PRODUCT', normal, h)), exp)
        value = B.math('MULTIPLY', value, hot)
    if lamp.kind == 'AREA':
        cos = B.clamp01(B.vmath('DOT_PRODUCT', direction, lamp.axis))
        value = B.math('MULTIPLY', value, cos)
    if lamp.kind != 'SUN':
        value = B.math('DIVIDE', value, B.math('MAXIMUM', d2, (lamp.min_dist2,)))
    return value


def accumulation(n):
    """Sum custom responses. Per-lamp memo tables prevent the first lamp leaking into others."""
    c, B = n.c, n.b
    if c.what != 'surface':
        return _BLACK
    state = getattr(c, 'npr', None)
    if state is not None:
        n.p.npr_key = state
    old_lamp = getattr(c, '_npr_current_light', None)
    if old_lamp is not None:
        n.warn('Nested Light Accumulation is unsupported')
        return _BLACK
    result = _BLACK
    channels = (('Diffuse', 'diffuse'), ('Glossy', 'specular'), ('Transmission', 'transmission'))
    if state is None or not state.enabled:
        for label, _ in channels:
            term = B.vmath('MULTIPLY', n(label + ' Light'), n(label + ' Color'))
            result = B.vmath('ADD', result, term)
        return result
    if state.overflow:
        n.warn(f'Light Accumulation skipped {state.overflow} lamps. Raise the light limit in Render Properties.')
    memo = c.memo
    try:
        for lamp in state.lamps:
            c._npr_current_light = lamp
            c.memo = {}
            for label, key in channels:
                influence = getattr(lamp, key, 1.)
                if not influence:
                    continue
                raw = n(label + ' Light')
                if vm.is_zero(raw):
                    continue
                term = B.vmath('MULTIPLY', raw, n(label + ' Color'))
                result = B.vmath('ADD', result, B.vmath('SCALE', term, s=(influence,)))
    finally:
        c.memo = memo
        c._npr_current_light = old_lamp
    return result


def _add_nodes(menu, context, node_types):
    import bpy
    space = context.space_data
    if (context.engine != 'TAMBORA' or getattr(space, 'tree_type', '') != 'ShaderNodeTree'
            or getattr(space, 'shader_type', '') != 'OBJECT'
            or getattr(getattr(space, 'id_from', None), 'type', '') == 'LIGHT'):
        return
    menu.layout.separator()
    for node_id in node_types:
        name = getattr(bpy.types, node_id).bl_rna.name
        op = menu.layout.operator('node.add_node', text=name, icon='NODE')
        op.type = node_id
        op.use_transform = True


def _input_menu(self, context):
    _add_nodes(self, context, ('ShaderNodeLightInfo', 'ShaderNodeLightEvaluation', 'ShaderNodeShadowRaycast'))


def _shader_menu(self, context):
    _add_nodes(self, context, ('ShaderNodeLightAccumulation', 'ShaderNodeEeveeSpecular'))


def register_menus():
    import bpy
    bpy.types.NODE_MT_category_shader_input.append(_input_menu)
    bpy.types.NODE_MT_category_shader_shader.append(_shader_menu)


def unregister_menus():
    import bpy
    bpy.types.NODE_MT_category_shader_shader.remove(_shader_menu)
    bpy.types.NODE_MT_category_shader_input.remove(_input_menu)
