"""Calibrated Blender RGBA sensor and measured venue plates, in pixel-centre coordinates."""
import cv2 as cv, numpy as np, json
from pathlib import Path
from functools import lru_cache
from dataset_tools.icon import score_icon
cv.setNumThreads(1)
WH=np.array([1920,1080])
def split_for(j):
    return ['train']*8+['val','test'] if j is None else ('val' if j%10==8 else 'test' if j%10==9 else 'train')
@lru_cache(maxsize=8)
def options(split):
    return [v for v in json.load(open('tmp/backgrounds/index.json')) if v['split']==split]
@lru_cache(maxsize=10)
def getbg(f):
    im=cv.imread(f)
    assert im.shape==(1080,1920,3)
    return im
def post(fg,cid,rng,h):
    u=rng.uniform
    # Approximate readout, lens spread and saturation around light sources.
    z=fg[:,:,:3].astype(np.float32)
    red=cid in (8,9);target=2 if red else 0
    opp=2-target
    diff=np.maximum(z[:,:,target]-z[:,:,opp],0)
    emit=diff*np.clip((z[:,:,target]-74)/106,0,1)
    # Dark-current levels are estimated from the recorded black panel surfaces.
    z*=u(.81,1.16);z+=u(2,14)
    z[:,:,1]*=u(.94,1.065)
    base=cv.GaussianBlur(emit,(0,0),max(.61,h*.021))
    wide=cv.GaussianBlur(emit,(0,0),max(1.4,h*.071))
    hot=cv.GaussianBlur(emit,(0,0),max(.46,h*.013))
    power=u(1.8,3.45)
    z[:,:,target]+=power*(base*.75+wide*.60)
    z[:,:,1]+=power*(hot*u(.145,.37)+wide*u(.05,.17))
    z[:,:,opp]+=power*(hot*u(.035,.15)+wide*u(.01,.12))
    return np.minimum(z,380.)
def compose_frame(fg,row,token,split):
    rng=np.random.default_rng(int(token))
    u=rng.uniform;cid=row['cid'];rig=row.get('rig',False)
    obs=row['objects']
    bgset=options(split)
    weights=np.array([4.3 if 'wide.' in f['file'] else 1.75 if 'close.' in f['file'] else .55 for f in bgset])
    bg=bgset[int(rng.choice(len(bgset),p=weights/weights.sum()))]
    im=getbg(bg['file']).copy()
    q=np.float64([d['q'] for d in obs])
    h0=float(np.linalg.norm(q[:,:2]-q[:,[3,2]],axis=-1).mean())
    height=np.exp(u(np.log(22 if not rig else 27),np.log(76 if not rig else 97)))
    scale=height/h0
    wh=np.round(np.array(row['res'])*scale).astype(int)
    xy_scale=wh/row['res']
    y0_ground=np.array(row['ground'])
    x,y,X,Y=bg['ground']
    cx=u(x,X);cy=u(y,Y)
    origin=np.rint([cx,cy]-(y0_ground+.5)*xy_scale+.5).astype(int)
    # Keep all lit modules on screen. Partial views of the pedestal or tower top
    # are allowed in close-ups, as they are in a cropped camera field of view.
    localq=(q+.5)*xy_scale-.5
    origin=np.maximum(origin,np.ceil(36.-localq.min(axis=(0,1))).astype(int))
    origin=np.minimum(origin,np.floor(WH-36.-localq.max(axis=(0,1))).astype(int))
    if wh[0]<1910:origin[0]=np.clip(origin[0],3,1917-wh[0])
    foot=(y0_ground+.5)*xy_scale+origin-.5
    final=localq+origin
    # A soft contact shadow on the recorded ground, in the same projected scale.
    rx=(.32 if rig else .39)*wh[0];ry=max(4.,rx*u(.075,.22))
    a,b=np.maximum(0,np.floor(foot-[rx*1.8,ry*2.6]).astype(int))
    A,B=np.minimum(WH,np.ceil(foot+[rx*1.8,ry*2.6]).astype(int))
    if A>a and B>b:
        xx=((np.arange(a,A)-foot[0])/rx)**2
        yy=((np.arange(b,B)-foot[1])/ry)**2
        sh=np.exp(-1.8*xx[None,:]-yy[:,None])
        im[b:B,a:A]=np.uint8(im[b:B,a:A]*(1.-sh[:,:,None]*u(.29,.56)))
    # Use premultiplied alpha while scaling to avoid fringes from the transparent film.
    rgb=post(fg,cid,rng,h0)
    alpha=fg[:,:,3:4].astype(np.float32)/255.
    rgba=np.concatenate((rgb*alpha,alpha),axis=2)
    res=cv.resize(rgba,tuple(wh),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
    blur=u(.39,.92) if height<38 else u(.49,1.12)
    res=cv.GaussianBlur(res,(0,0),blur)
    motion=0.
    if u(0,1)<.24:
        motion=u(.8,min(5.,height*.083))
        size=int(round(motion))//2*2+1
        if size>1:res=cv.blur(res,(size,1))
    a,b=np.maximum(0,origin)
    A,B=np.minimum(WH,origin+wh)
    ox,oy=np.array([a,b])-origin
    block=res[oy:oy+B-b,ox:ox+A-a]
    ca=block[:,:,3:4]
    local=block[:,:,:3]+(1-ca)*im[b:B,a:A]
    local+=rng.normal(0,u(.6,2.6),(B-b,A-a,1)).astype(np.float32)*ca
    im[b:B,a:A]=np.clip(local,0,255).astype(np.uint8)
    # Global camera gain is applied consistently to both the plate and the environment.
    gains=u(.80,1.17)*rng.uniform(.935,1.065,3)
    lut=np.clip(np.arange(256)[:,None]*gains[None,:]+u(-6,6),0,255).astype(np.uint8)
    im=cv.LUT(im,lut.reshape(256,1,3))
    quality=int(rng.integers(91,99))
    objects=[dict(cls=cid,panel=o['panel'],q=q.tolist(),coverage=o['coverage'],incidence=o['incidence']) for o,q in zip(obs,np.round(final,4))]
    return im,dict(objects=objects,split=split,kind='blender',source=f"blender/{'stand' if rig else ('outpost' if cid%2 else 'base')}/{row['seed']}",time_s=None,background=bg['file'],background_source=bg['source'],camera_seed=int(token),scale=xy_scale.tolist(),offset=origin.tolist(),jpeg_quality=quality,sensor_blur=round(blur,3),horizontal_blur=round(motion,3),render=row)
def valid_frame(im,meta):
    if im.shape!=(1080,1920,3):return False
    for o in meta['objects']:
        q=np.float32(o['q'])
        if not ((q>=1).all() and (q<WH-1).all() and cv.isContourConvex(q) and cv.contourArea(q,oriented=True)>80):return False
        icon=score_icon(im,q,o['cls'])
        if icon['predicted']!=o['cls'] or not icon['color_ok'] or icon['score']<.735 or icon['margin']<.135:return False
        o.update(glyph=round(icon['score'],5),gap=round(icon['margin'],5))
    return True
