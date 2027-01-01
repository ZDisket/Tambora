# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact hit descriptors for secondary and shadow rays.

The primary material still uses the full Tambora VM. Secondary queries cannot
re-enter that VM. For them we export premultiplied diffuse, emission and
transmittance plus an optional UV texture. No Blender IDs survive the sync.
"""
import math
import numpy as np
from . import vm

HEADER = 16
PRESENT = 1 << 15
BLACK = (0., 0., 0.)
WHITE = (1., 1., 1.)
EMPTY = (BLACK, BLACK, BLACK)


def _scale(rgb, w):
    return tuple(v*w for v in rgb)


def _blend(a, b, wa, wb):
    return tuple(tuple(x*wa + y*wb for x,y in zip(u,v)) for u,v in zip(a,b))


def _number(value):
    return min(1., max(0., float(value)))


def _linked(scope, sock):
    # Follow forwarding sockets across groups without modifying the user's tree.
    for _ in range(64):
        if sock is None: return None
        link = scope.links.get(sock.as_pointer())
        if not link: return None
        src, pin = link.from_node, link.from_socket
        if src.mute:
            sock = next((x.from_socket for x in src.internal_links if x.to_socket == pin), None)
        elif src.bl_idname == 'NodeReroute':
            sock = src.inputs[0]
        elif src.bl_idname == 'NodeGroupInput' and scope.parent:
            sock = vm.socket(scope.group.inputs, pin.identifier)
            scope = scope.parent
        elif vm.is_group(src) and src.node_tree is not None:
            outputs = [v for v in src.node_tree.nodes if v.bl_idname == 'NodeGroupOutput' and not v.mute]
            dst = next((v for v in outputs if v.is_active_output), outputs[0] if outputs else None)
            if not dst: return None
            sock, scope = vm.socket(dst.inputs, pin.identifier), scope.sub(src)
        else:
            return scope, src, pin
    return None


class Descriptor:
    def __init__(self, compiler):
        self.c = compiler
        self.uv = self.bits = self.image = 0
        self.zero_alpha = WHITE
        self.memo = {}
        self.constants = None

    def folded(self, n, sock, default):
        # Use a separate compiler so group input defaults, linked RGB/Value
        # nodes, constant Math/Mix and color ramps follow Blender socket types.
        # Never append instructions or attributes to the primary material here.
        if self.constants is None:
            self.constants = vm.Compiler(vm.Program(), 'surface', None, self.c.scene)
            self.constants.begin('surface')
        val = self.constants.input(n.sc, n.node, sock)
        if not vm.is_const(val): return default
        return val[:3] if isinstance(default,tuple) else val[0]

    def value(self, n, key, default, tex_bit=0):
        sock = n.sock(key)
        if sock is None: return default
        src = _linked(n.sc, sock)
        if src is None:
            if n.linked(key): return self.folded(n,sock,default)
            return vm.default_of(sock)[:3] if isinstance(default,tuple) else vm.default_of(sock)[0]
        sc, node, pin = src
        if node.bl_idname in ('ShaderNodeRGB','ShaderNodeValue'):
            return self.folded(n,sock,default)
        if (tex_bit and self.c.image_slot and node.bl_idname == 'ShaderNodeTexImage'
                and node.image and node.image.source != 'TILED' and node.projection == 'FLAT'
                and ((tex_bit==4 and pin.identifier=='Alpha') or (tex_bit!=4 and pin.identifier=='Color'))):
            source = vm.N(self.c, sc, node)
            vector = _linked(sc, source.sock('Vector'))
            uv = ''
            if vector:
                if vector[1].bl_idname=='ShaderNodeUVMap': uv=vector[1].uv_map
                elif vector[1].bl_idname!='ShaderNodeTexCoord' or vector[2].identifier!='UV': return default
            index = vm.fnv1a(uv) if uv else 0
            if self.bits and (self.texture != node.as_pointer() or self.uv != index):
                return default
            if not self.bits:
                word, _ = vm.image_word(source, node.image, node.image_user, node.interpolation,
                                        node.extension, 0, source.out_linked('Alpha'))
                if not isinstance(word, int): return default
                self.image, self.uv, self.texture = word, index, node.as_pointer()
                if (uv,0) not in n.p.attributes: n.p.attributes.append((uv,0))
            self.bits |= tex_bit
            return 1. if tex_bit == 4 else WHITE
        if node.bl_idname in ('ShaderNodeMath','ShaderNodeVectorMath','ShaderNodeMix',
                'ShaderNodeMixRGB','ShaderNodeValToRGB','ShaderNodeMapRange','ShaderNodeInvert',
                'ShaderNodeCombineColor','ShaderNodeSeparateColor','ShaderNodeClamp',
                'ShaderNodeRGBToBW','ShaderNodeHueSaturation'):
            return self.folded(n,sock,default)
        return default

    def surface(self, scope, sock, depth=0):
        if depth>64: return EMPTY
        src = _linked(scope, sock)
        if not src: return EMPTY
        scope, node, pin = src
        key = scope.ids, pin.as_pointer()
        if key not in self.memo:
            self.memo[key] = EMPTY
            self.memo[key] = self.leaf(vm.N(self.c,scope,node), depth)
        return self.memo[key]

    def leaf(self, n, depth):
        kind = n.node.bl_idname
        value = lambda key, default, bit=0: self.value(n,key,default,bit)
        if kind in ('ShaderNodeMixShader','ShaderNodeAddShader'):
            a = self.surface(n.sc,n.sock('Shader'),depth+1)
            b = self.surface(n.sc,n.sock('Shader_001'),depth+1)
            if kind=='ShaderNodeAddShader': return _blend(a,b,1.,1.)
            old_bits = self.bits
            factor = _number(value('Fac',.5,4))
            if (self.bits ^ old_bits) & 4:
                if max(a[2])>max(b[2]):
                    self.zero_alpha = a[2]
                    return b
                self.zero_alpha = b[2]
                self.bits |= 8
                return a
            return _blend(a,b,1.-factor,factor)
        if kind=='ShaderNodeBsdfTransparent':
            return BLACK,BLACK,value('Color', WHITE,16)
        if kind in ('ShaderNodeBsdfGlass','ShaderNodeBsdfRefraction'):
            return BLACK,BLACK,value('Color', WHITE,16)
        if kind=='ShaderNodeSubsurfaceScattering':
            return value('Color',(.8,)*3,1),BLACK,BLACK
        if kind=='ShaderNodeBsdfPrincipled':
            base = value('Base Color',(.8,)*3,1)
            alpha = _number(value('Alpha',1.,4))
            t = _number(value('Transmission Weight',0.))
            metal = _number(value('Metallic',0.))
            emit = _scale(value('Emission Color',BLACK,2),value('Emission Strength',0.))
            tr = tuple(1.-alpha+alpha*t*(1.-metal)*v for v in base)
            return _scale(base,alpha*(1.-metal)*(1.-t)),_scale(emit,alpha),tr
        if kind=='ShaderNodeEeveeSpecular':
            opacity = 1.-_number(value('Transparency',0.))
            return (_scale(value('Base Color',(.8,)*3,1),opacity),
                    _scale(value('Emissive Color',BLACK,2),opacity),_scale(WHITE,1.-opacity))
        if kind=='ShaderNodeEmission':
            # Treat an NPR receiver as a reflector for secondary rays. A
            # connected Color Ramp supplies its lit end as a diffuse proxy.
            src = _linked(n.sc,n.sock('Color'))
            if src and src[1].bl_idname == 'ShaderNodeShaderToRGB' and src[2].identifier == 'Color':
                albedo,light,_ = self.surface(src[0],src[1].inputs[0],depth+1)
                strength = value('Strength',1.)
                return _scale(albedo,strength),_scale(light,strength),BLACK
            if src and src[1].bl_idname == 'ShaderNodeValToRGB' and src[2].identifier == 'Color':
                feed = _linked(src[0],src[1].inputs[0])
                if feed and feed[1].bl_idname == 'ShaderNodeShaderToRGB':
                    tint = tuple(src[1].color_ramp.evaluate(1.))[:3]
                    return _scale(tint,value('Strength',1.)),BLACK,BLACK
            emission = value('Color',BLACK,2)
            return BLACK,_scale(emission,value('Strength',1.)),BLACK
        if kind in ('ShaderNodeBsdfGlossy','ShaderNodeBsdfAnisotropic','ShaderNodeBsdfMetallic',
                    'ShaderNodeLightAccumulation','ShaderNodeHoldout'):
            return EMPTY
        if kind in ('ShaderNodeRGB','ShaderNodeValue'):
            rgb = vm.default_of(n.node.outputs[0])
            return BLACK,rgb[:3] if len(rgb)>=3 else rgb*3,BLACK
        if kind=='ShaderNodeValToRGB':
            feed = _linked(n.sc,n.node.inputs[0])
            if feed and feed[1].bl_idname == 'ShaderNodeShaderToRGB':
                return tuple(n.node.color_ramp.evaluate(1.))[:3],BLACK,BLACK
        if kind=='ShaderNodeShaderToRGB':
            return self.surface(n.sc,n.node.inputs[0],depth+1)
        if kind.startswith('ShaderNodeBsdf'):
            return value('Color',(.8,)*3,1), BLACK, BLACK
        return EMPTY


def annotate(p,c,block,tree,out):
    if p.pcSurface is None or not len(p.code):
        return p
    d = Descriptor(c)
    if tree is None:
        color = tuple(block.diffuse_color)[:3] if block else (.8,)*3
        diffuse,emit,tr = color,BLACK,BLACK
    elif out is not None:
        diffuse,emit,tr = d.surface(vm.Scope(tree),vm.socket(out.inputs,'Surface'))
    else:
        return p
    if not getattr(block, 'use_transparent_shadow', True):
        # Shadow visibility is separate from transmission on diffuse paths.
        d.bits |= 32
    def pack(rgb):
        return [vm.f2w(float(x) if math.isfinite(x) else 0.) for x in rgb]
    header=[0x4e505232,*pack(diffuse),*pack(emit),*pack(tr),d.bits,d.image,d.uv,*pack(d.zero_alpha)]
    if len(header)!=HEADER: return p
    p.flags |= PRESENT
    p.code=np.concatenate((np.asarray(header,dtype=np.uint32),p.code))
    p.entries={k:(v+HEADER if v is not None else v) for k,v in p.entries.items()}
    p.images=[(im,user,word+HEADER,*rest) for im,user,word,*rest in p.images]
    p.objects=[(ob,word+HEADER) for ob,word in p.objects]
    return p
