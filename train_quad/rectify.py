"""Extract and align candidate quadrilaterals for a small symbol/color refinement head."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import hashlib

from .data import ArmorSet
from . import NAMES
SIDE=48
SPAN=36.
CANONICAL=np.float32([[5.5,5.5],[41.5,5.5],[41.5,41.5],[5.5,41.5]])
REFERENCE=np.float32([[15.5,15.5],[79.5,15.5],[79.5,79.5],[15.5,79.5]])

def class_pair(i):
    """Factor 12 classes into six glyphs and two team colors."""
    if not 0<=i<12:raise ValueError(i)
    return (i%4,i//4) if i<8 else (4+i%2,(i-8)//2)

def class_number(glyph,color):
    if glyph not in range(6) or color not in (0,1):raise ValueError('invalid code')
    return int(glyph+color*4 if glyph<4 else 8+color*2+glyph-4)

def project(points,h):
    return cv.perspectiveTransform(np.asarray(points,np.float32).reshape(1,-1,2),h)[0]

def accept(q):
    q=np.asarray(q,np.float32)
    if q.shape!=(4,2) or not np.isfinite(q).all():return False
    a,b,c,d=q
    return (cv.isContourConvex(q) and cv.contourArea(q,oriented=True)>4. and
            a[0]<b[0] and d[0]<c[0] and a[1]<d[1] and b[1]<c[1])

def warp(im,q,ref=False):
    size,dest=(96,REFERENCE) if ref else (SIDE,CANONICAL)
    h=cv.getPerspectiveTransform(dest,np.asarray(q,np.float32))
    return cv.warpPerspective(im,h,(size,size),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                              borderMode=cv.BORDER_REPLICATE),h

def refine(q,offset,h):
    delta=np.asarray(offset,np.float32).reshape(4,2)
    if not np.isfinite(delta).all() or np.max(np.abs(delta))>.16:return np.asarray(q,np.float32)
    r=project(CANONICAL+delta*SPAN,h)
    return r if accept(r) else np.asarray(q,np.float32)

def negatives(im,q,rng):
    """One training-only background observation, avoiding enlarged target boxes."""
    height,width=im.shape[:2]
    lo=q.min(1);hi=q.max(1)
    margin=(hi-lo)*.65
    # Include local, adjacent material as well as random arena background.
    for _ in range(64):
        size=float(rng.uniform(26,91))
        w=size*rng.uniform(.66,1.23);h=size
        if rng.uniform()<.65:
            center=q[rng.integers(len(q))].mean(0)+rng.uniform(-2.8,2.8,2)*size
        else:
            center=rng.uniform([w,h],[width-w,height-h])
        x,y=np.clip(center,[w,h],[width-w,height-h])
        box=np.float32([[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]])
        if not np.any(np.all((box[0]<(hi+margin))&(box[2]>(lo-margin)),axis=1)):return box
    raise RuntimeError('could not sample an unannotated region')

def cache_signature(dataset):
    """Bind the crop cache to a verified package, decoded targets and crop recipe."""
    h=hashlib.sha256(b'roi-v2-96-64-bgr-linear-replicate-20261231')
    h.update((dataset.root/'SHA256SUMS').read_bytes())
    h.update(dataset.split.encode())
    h.update(REFERENCE.astype('<f4').tobytes())
    for idx,path,cls,q in dataset.rows:
        h.update(np.asarray([idx,len(cls)],dtype='<i4').tobytes())
        h.update(Path(path).name.encode())
        h.update(np.asarray(cls,dtype='<i2').tobytes())
        h.update(np.asarray(q,dtype='<f4').tobytes())
    return h.hexdigest()

def verify_cache(ds,dataset):
    if ds.signature!=cache_signature(dataset) or ds.split!=dataset.split:
        raise ValueError('stale crop cache: use a fresh --cache directory')
    ids=[];labels=[]
    for idx,_,cls,_ in dataset.rows:
        ids.extend([idx]*(len(cls)+1))
        labels.extend([*cls,-1])
    if not np.array_equal(ds.ids,ids) or not np.array_equal(ds.cls,labels):
        raise ValueError('cache order or classes mismatch')

def pack_view(dataset,path,workers=6):
    """Train or diagnostic val patches with explicit source partition and sample IDs."""
    if dataset.split not in ('train','val'):raise ValueError('no test patch cache for fitting')
    if Path(path).exists():raise FileExistsError(path)
    def load(i):
        idx=dataset.rows[i][0]
        im,c,q=dataset.read(i)
        samples=[(warp(im,p,True)[0],int(cl),idx) for p,cl in zip(q,c)]
        bg=negatives(im,q,np.random.default_rng([20261231,idx]))
        return samples+[(warp(im,bg,True)[0],-1,idx)]
    with ThreadPoolExecutor(max_workers=workers) as pool:rows=[v for row in pool.map(load,range(len(dataset))) for v in row]
    patches,cls,ids=zip(*rows)
    np.savez(path,patches=np.stack(patches),cls=np.int16(cls),ids=np.int32(ids),split=dataset.split,names=NAMES,
             signature=cache_signature(dataset))

def jitter(im,rng,late=False):
    # Offsets expressed in fractions of the canonical side length.
    sd=rng.uniform(.005,.030 if late else .048)
    dx=rng.normal(0,sd*.58,(1,2))
    zoom=rng.normal(0,sd*1.3,(1,2))
    diff=dx+zoom*(CANONICAL-23.5)/SPAN+rng.normal(0,sd,(4,2))
    diff=np.clip(diff,-.145,.145).astype(np.float32)
    pos=CANONICAL+SPAN*diff
    h=cv.getPerspectiveTransform(REFERENCE,pos)
    crop=cv.warpPerspective(im,h,(SIDE,SIDE),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    if rng.random()<(.28 if late else .64):
        scale=int(rng.integers(21 if late else 14,46))
        crop=cv.resize(cv.resize(crop,(scale,scale),interpolation=cv.INTER_AREA),(SIDE,SIDE))
    if rng.random()<(.18 if late else .46):
        if rng.random()<.74:
            crop=cv.GaussianBlur(crop,(5,5),rng.uniform(.36,1.10 if late else 1.55))
        else:crop=cv.blur(crop,(int(rng.choice([3,5])),1))
    a=rng.uniform(.67,1.45) if not late else rng.uniform(.82,1.24)
    gain=rng.uniform(.87,1.14,(1,1,3))*rng.uniform(.62,1.37)
    lut=np.arange(256)[None,:,None]/255.
    lut=np.clip(255*lut**a*gain+rng.uniform(-11,14),0,255).astype(np.uint8)
    crop=cv.LUT(crop,lut)
    if rng.random()<.22:
        noise=rng.normal(0,rng.uniform(1.,7.),crop.shape)
        crop=np.clip(crop.astype(np.float32)+noise,0,255).astype(np.uint8)
    return crop,diff.ravel()

class PatchSet:
    def __init__(self,path,augment=False,seed=20261231):
        with np.load(path,allow_pickle=False) as r:
            self.patches=r['patches'];self.cls=r['cls'];self.ids=r['ids']
            self.split=str(r['split'])
            self.signature=str(r['signature']) if 'signature' in r.files else None
            if r['names'].tolist()!=NAMES:raise ValueError('unexpected class names')
        if augment and self.split!='train':raise ValueError('training cache required')
        self.augment=augment;self.seed=seed
    def __len__(self):return len(self.cls)
    def __getitem__(self,index):
        epoch,i,late=index if isinstance(index,tuple) else (0,index,False)
        label=int(self.cls[i])
        glyph,color=class_pair(label) if label!=-1 else (6,-1)
        im=self.patches[i]
        if self.augment:
            im,diff=jitter(im,np.random.default_rng([self.seed,epoch,i]),late)
        else:
            im=cv.warpPerspective(im,cv.getPerspectiveTransform(REFERENCE,CANONICAL),(SIDE,SIDE))
            diff=np.zeros(8,np.float32)
        return cv.cvtColor(im,cv.COLOR_BGR2RGB),glyph,color,diff

def stack_rois(im,rows,floor=.025,limit=8):
    indices=[];warps=[];crops=[]
    for i,r in enumerate(rows):
        if r['score']<floor or not accept(r['q']):continue
        roi,h=warp(im,r['q'])
        indices.append(i);warps.append(h);crops.append(roi)
        if len(indices)>=limit:break
    if not crops:return np.empty((0,3,SIDE,SIDE),np.float32),[],[]
    x=np.ascontiguousarray(np.stack(crops)[:,:,:,::-1].transpose(0,3,1,2),dtype=np.float32)
    x*=np.float32(1/127.5)
    x-=1.
    return x,indices,warps

def _softmax(x):
    z=np.exp(x-x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def fuse_patches(rows,indices,warps,outputs,source,alpha=0.,floor=.002):
    if not indices:return rows
    if outputs.shape!=(len(indices),17) or not np.isfinite(outputs).all():raise ValueError('invalid aligned head output')
    symbols=_softmax(outputs[:,:7]);colors=_softmax(outputs[:,7:9])
    candidates=list(rows)
    for j,(idx,h) in enumerate(zip(indices,warps)):
        r=rows[idx]
        g=int(symbols[j,:6].argmax());col=int(colors[j].argmax())
        cls=class_number(g,col)
        score=r['score']*float(np.sqrt(symbols[j,g]*colors[j,col]))
        q=r['q']
        if alpha>0:
            refined=refine(q,outputs[j,9:]*alpha,h)
            inside=np.minimum(np.maximum(refined,0.),np.array(source)-1)
            if accept(inside):q=inside.tolist()
        candidates[idx]=dict(cls=cls,score=score,q=q)
    return sorted((r for r in candidates if r['score']>=floor),key=lambda r:-r['score'])

class RoiSession:
    """CPU execution avoids dispatching a separate CUDA kernel chain per small crop."""
    def __init__(self,path):
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    def __call__(self,x):
        if len(x)==0:return None
        return self.session.run(None,{'patches':x})[0]
    def apply(self,im,rows,alpha=0.,floor=.025):
        x,idx,h=stack_rois(im,rows,floor)
        return fuse_patches(rows,idx,h,self(x),im.shape[1::-1],alpha)
