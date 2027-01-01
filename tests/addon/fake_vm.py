"""Trivial stand-in for addon/tambora/vm.py: a constant colour program plus the references a real compiler would report."""
import numpy as np


class Program: pass


def _walk(tree, seen=()):
    for n in tree.nodes:
        yield n
        if getattr(n, 'node_tree', None) and n.node_tree not in seen: yield from _walk(n.node_tree, (*seen, n.node_tree))


def _compile(block, image_slot, color=(.8, .8, .8)):
    p = Program(); bits = np.array(color, np.float32).view(np.uint32); p.code = [2, 0, *map(int, bits), 0, 0]; p.entries = {'surface': 0}; p.flags = 0; p.maxLobes = 1; p.ior = 1.45
    p.images, p.attributes, p.objects, p.warnings = [], [], [], []
    for n in _walk(block.node_tree) if block is not None and block.node_tree else ():
        if n.type in ('TEX_IMAGE', 'TEX_ENVIRONMENT') and n.image: s, fl = image_slot(n.image, n.image_user, n.image.colorspace_settings.name, n.interpolation, 'REPEAT', 'FLAT'); p.code += [0x10000 | s] if isinstance(s, int) else [0x10000 | i for _, i in s]
        elif n.type in ('UVMAP', 'NORMAL_MAP') and n.uv_map: p.attributes.append(n.uv_map)
        elif n.type == 'ATTRIBUTE': p.attributes.append((n.attribute_name, {'GEOMETRY': 0, 'OBJECT': 1, 'INSTANCER': 2, 'VIEW_LAYER': 3}[n.attribute_type]))
        elif n.type == 'VERTEX_COLOR': p.attributes.append(n.layer_name)
        elif n.type == 'TEX_COORD':
            if n.outputs['Generated'].is_linked: p.attributes.append('.generated')
            if n.object: p.objects.append((n.object, len(p.code))); p.code += [0] * 12
        elif n.type == 'EMISSION': p.flags |= 2
        elif n.type in ('PRINCIPLED_VOLUME', 'VOLUME_SCATTER'): p.entries['volume'] = 0; p.flags |= 4; p.attributes.append('density')
    return p


def compile_material(m, image_slot=None, scene=None, npr=None): return _compile(m, image_slot)
def compile_world(w, image_slot=None, scene=None): return _compile(w, image_slot)
def compile_light(l, image_slot=None, scene=None): return _compile(l, image_slot)
