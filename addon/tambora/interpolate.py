# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional viewport motion interpolation, independent of NVIDIA DLSS.

Estimate a symmetric motion field per 8x8 block on Blender's GPU. Store only
one extra RGB9E5 packet and a 1/64-resolution motion grid. Real and interpolated images use the same texture.
No worker, bpy frame change, extra render, or generated F12 sample.
"""
import time
import weakref
from . import viewport

# Search 3x3 neighborhoods at successively finer scales around a *midpoint*.
# The data term compares two source patches symmetrically, in compressed HDR.
# No match at a cut or disocclusion -> use the newer pixel.
_SRC = """
vec3 decodeHdr(uint c) {
    return vec3(c & 511u, (c >> 9) & 511u, (c >> 18) & 511u) * exp2(float(c >> 27)-24.);
}
int posAt(ivec2 p,ivec2 size) {
    p=clamp(p,ivec2(0),size-1);
    return p.y*size.x+p.x;
}
float deltaRgb(vec3 a,vec3 b) {
    return dot(abs(a-b)/(.15+a+b),vec3(.29,.55,.16));
}
float matchPatch(ivec2 center,ivec2 d,ivec2 size) {
    float e=0.;
    for(int y=-6;y<=6;y+=3) for(int x=-6;x<=6;x+=3) {
        ivec2 p=center+ivec2(x,y);
        vec3 a=decodeHdr(earlier[posAt(p,size)]),b=decodeHdr(later[posAt(p,size)]);
        vec3 l=decodeHdr(earlier[posAt(p-d,size)]),r=decodeHdr(later[posAt(p+d,size)]);
        // A match between two empty areas must not erase a compact moving object.
        float anchor=min(deltaRgb(a,l),deltaRgb(b,r));
        e += deltaRgb(l,r) + .38*anchor;
    }
    return e + .035*float(abs(d.x)+abs(d.y));
}
"""
_FLOW = """
void main() {
    ivec2 blockPos=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(blockPos,imageSize(flowImg)))) return;
    ivec2 size=frameExtent, center=blockPos*8+ivec2(4);
    ivec2 motion=ivec2(0);
    float original=matchPatch(center,motion,size), best=original;
    if(original>=.025) {
        for(int stepSize=4;stepSize>0;stepSize/=2) {
            ivec2 found=motion;
            for(int k=0;k<9;k++){
                if(k==4) continue;
                ivec2 offset=ivec2(k%3-1,k/3-1)*stepSize;
                float d=matchPatch(center,motion+offset,size);
                if(d<best) { best=d; found=motion+offset; }
            }
            motion=found;
        }
    }
    imageStore(flowImg,blockPos,vec4(vec2(motion),original,best));
}
"""
_WARP = """
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(targetImg);
    if(any(greaterThanEqual(p,size))) return;
    vec4 flow=imageLoad(flowImg,p/8);
    ivec2 motion=ivec2(flow.xy);
    float original=flow.z;
    int i=posAt(p,size);
    vec3 a=decodeHdr(earlier[i]),b=decodeHdr(later[i]);
    vec3 l=decodeHdr(earlier[posAt(p-motion,size)]),r=decodeHdr(later[posAt(p+motion,size)]);
    float cost=deltaRgb(l,r);
    // Reject a local mismatch. Stationary highlights keep their full contrast.
    float trust=1.-smoothstep(.06,.24,cost);
    if(deltaRgb(a,b)<.045 || original<.025 || flow.w>=original*.95 || any(lessThan(p,abs(motion))) || any(greaterThanEqual(p+abs(motion),size))) trust=0.;
    imageStore(targetImg,p,vec4(mix(b,(l+r)*.5,trust),1.));
}
"""
_program = None
def _kernel():
    import gpu
    global _program
    if _program is None:
        shaders=[]
        for warp in (False,True):
            create=gpu.types.GPUShaderCreateInfo()
            create.storage_buf(0,'uint','earlier[]',qualifiers={'READ'})
            create.storage_buf(1,'uint','later[]',qualifiers={'READ'})
            create.image(0,'RGBA16F','FLOAT_2D','flowImg',qualifiers={'READ' if warp else 'WRITE'})
            if warp: create.image(1,'RGBA16F','FLOAT_2D','targetImg',qualifiers={'WRITE'})
            else: create.push_constant('IVEC2','frameExtent')
            create.local_group_size(8,8)
            create.compute_source(_SRC+(_WARP if warp else _FLOW))
            shaders.append(gpu.shader.create_from_info(create))
        _program=tuple(shaders)
    return _program

def _midpoint(old,screen,w,h,hist):
    import gpu
    tw,th=(w+7)//8,(h+7)//8
    if hist.flow is None: hist.flow=gpu.types.GPUTexture((tw,th),format='RGBA16F')
    for warp,sh in enumerate(_kernel()):
        sh.bind()
        sh.storage_block('earlier',old)
        sh.storage_block('later',screen.store)
        sh.image('flowImg',hist.flow)
        if warp:
            sh.image('targetImg',screen.texture)
            gpu.compute.dispatch(sh,tw,th,1)
        else:
            sh.uniform_int('frameExtent',(w,h))
            gpu.compute.dispatch(sh,(tw+7)//8,(th+7)//8,1)

def _real(screen):
    import gpu
    w,h,alpha=screen.size
    sh=viewport.unpack_shader(alpha)
    sh.bind()
    sh.storage_block('px',screen.store)
    sh.image('img',screen.texture)
    gpu.compute.dispatch(sh,(w+7)//8,(h+7)//8,1)

class _History:
    def __init__(self):
        self.flow=self.spare=self.frame=self.key=None
        self.due=self.last=0.
        self.generated=self.restored=0
        self.disabled=False
        self.direction=0

def tick(vs,enabled):
    hist=vs.interpolator
    if hist is None: return False
    restored=False
    if hist.due and (not enabled or time.perf_counter()>=hist.due):
        if vs.screen.store is not None and vs.screen.size==hist.key:
            _real(vs.screen)
            hist.restored+=1
            restored=True
        hist.due=0.
    if not enabled: vs.interpolator=None
    return restored

def _request(owner,delay):
    import bpy
    ref=weakref.ref(owner)
    def redraw():
        engine=ref()
        if engine is not None:
            try: engine.tag_redraw()
            except (ReferenceError,RuntimeError): pass
    bpy.app.timers.register(redraw,first_interval=delay)

def deliver(owner,vs,screen,ctx,w,h,frame,enabled):
    from . import engine
    # Keep a margin on Blender's device. Skip high pressure or reduced-memory views.
    low=ctx.info.vramTotal and ctx.info.vramTotal-ctx.info.vramUsed < (64<<20)+w*h*5
    if not enabled or low or vs.retries or w*h>4096*2160 or ctx.view_packed()[1]:
        vs.interpolator=None
        return screen.fetch(ctx,w,h,keep=engine.keep_picture)
    import gpu
    if vs.interpolator is None: vs.interpolator=_History()
    hist=vs.interpolator
    now=time.perf_counter()
    key=(w,h,False)
    dt=now-hist.last
    step=frame-hist.frame if hist.frame is not None else 0
    ok=(not hist.disabled and hist.key==key and screen.size==key and screen.store is not None
        and not ctx.cut and not (ctx.live and ctx.settings.resetHistory==1) and 0<abs(step)<=4 and hist.direction*step>=0 and .012<=dt<=.16 and not hist.due)
    hist.direction=0 if not step else (1 if step>0 else -1)
    hist.frame,hist.last=frame,now
    hist.due=0.
    if hist.key!=key: hist.flow=hist.spare=None
    hist.key=key
    old=None
    if ok:
        try:
            old=screen.store
            if hist.spare is None: hist.spare=gpu.types.GPUStorageBuf(ctx.view_packed()[0])
            screen.store,hist.spare=hist.spare,old
        except Exception as exc:
            hist.disabled=True
            old=None
            print("Tambora: motion interpolation unavailable",exc,flush=True)
    pic=screen.fetch(ctx,w,h,keep=engine.keep_picture)
    if old is not None and screen.store is not None and screen.size==key:
        try:
            _midpoint(old,screen,w,h,hist)
            hist.generated+=1
            delay=min(.04,max(.005,dt*.5-.005))
            hist.due=time.perf_counter()+delay
            _request(owner,delay)
        except Exception as exc:
            hist.disabled=True
            hist.flow=hist.spare=None
            _real(screen)
            hist.due=0.
            print("Tambora: motion interpolation unavailable",exc,flush=True)
    return pic
