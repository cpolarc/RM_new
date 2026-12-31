"""RGB letterboxing and train-only geometric transforms that preserve ordered corners."""
from pathlib import Path
import json,math
import cv2 as cv
import numpy as np
from . import NAMES

cv.setNumThreads(1)
SIZE=(1920,1080)
def shape_for(width):
    if width<256 or width%32:raise ValueError('Width must be a multiple of 32 and >=256')
    return int(math.ceil(width*9/16/32)*32),width

def label_path(img):
    p=Path(img)
    if p.parents[1].name!='images':raise ValueError(img)
    return p.parents[2]/'labels'/p.parent.name/p.with_suffix('.txt').name

def target_geometry(width,source=SIZE):
    H,W=shape_for(width);w,h=source
    r=min(W/w,H/h)
    dw,dh=round(w*r),round(h*r)
    offset=np.float32([(W-dw)//2,(H-dh)//2])
    gain=np.float32([dw/w,dh/h])
    return (dw,dh),offset,gain

def invert(q,width,source=SIZE):
    _,pad,gain=target_geometry(width,source)
    return (np.asarray(q,dtype=np.float64)+.5-pad)/gain-.5

def letterbox(im,width,q=None):
    H,W=shape_for(width)
    (w,h),pad,gain=target_geometry(width,im.shape[1::-1])
    x,y=pad.astype(int)
    arr=np.empty((H,W,3),np.uint8);arr.fill(114)
    cv.resize(im,(w,h),dst=arr[y:y+h,x:x+w],interpolation=cv.INTER_AREA if gain.max()<=1 else cv.INTER_LINEAR)
    if q is None:return arr
    return arr,(q+.5)*gain-.5+pad

def appearance(im,rng,late):
    u=rng.uniform
    if u()<(.76 if not late else .43):
        gamma=u(.77,1.36) if not late else u(.88,1.18)
        intensity=u(.68,1.29) if not late else u(.82,1.14)
        gain=rng.uniform(.9,1.10,size=3)*intensity
        lut=255.*(np.arange(256,dtype=float)[:,None]/255.)**gamma*gain[None,:]+u(-9,9)
        im=cv.LUT(im,np.clip(lut,0,255).astype('uint8').reshape(256,1,3))
    v=u()
    if v<(.14 if not late else .04):
        im=cv.GaussianBlur(im,(3,3),u(.4,.92))
    elif v<(.21 if not late else .07):
        im=cv.blur(im,(3,1) if u()<.86 else (1,3))
    if u()<(.10 if not late else .03):
        noise=rng.normal(0.,u(1.,5.),size=im.shape[:2]).astype(np.int16)
        im=np.clip(im.astype(np.int16)+noise[...,None],0,255).astype(np.uint8)
    if not late and u()<.07:
        ok,buf=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,int(rng.integers(72,96))])
        if ok:im=cv.imdecode(buf,cv.IMREAD_COLOR)
    return im

def vary_exposure(im,rng,late):
    """Widen the exposure range and sample short horizontal motion streaks."""
    if rng.random()<(.32 if late else .42):
        intensity=rng.uniform(.34 if late else .27,.76)
        power=rng.uniform(.89,1.12)
        offset=rng.uniform(-3,5)
        ramp=255.*(np.arange(256)/255.)**power*intensity+offset
        im=cv.LUT(im,np.rint(np.clip(ramp,0,255)).astype(np.uint8))
    if rng.random()<(.08 if late else .17):
        k=3 if rng.random()<.48 else 5
        im=cv.blur(im,(k,1))
    return im

def scale_for_height(q,height,base_width):
    vertical=np.linalg.norm(q[:,[3,2]]-q[:,[0,1]],axis=2)
    span=np.ptp(q,axis=1)
    low=max(9./max(1.,float(span.min())),base_width/1920*.24)
    return float(np.clip(height/max(float(np.median(vertical)),1.),low,base_width/1920*2.55))

def warp_observation(im,q,H,W,rng,base_width,late=False,paired=False,balanced=False):
    # Every annotated point remains inside the view. Flipping a glyph is disallowed.
    ht,wd=im.shape[:2]
    angle=rng.uniform(-4.,4.) if late else rng.uniform(-9.,9.)
    zoom=rng.uniform(.88,1.26) if late else math.exp(rng.uniform(math.log(.75),math.log(1.94 if paired else 1.7)))
    scale=base_width/1920*zoom
    if balanced:
        target_height=math.exp(rng.uniform(math.log(12 if not late else 14),math.log(50 if not late else 45)))
        scale=scale_for_height(q,target_height*base_width/960,base_width)
        # Antialias LED stripes before a strong shrink, and preserve pixel centers.
        if scale<.44:
            fw,fh=wd//2,ht//2
            im=cv.resize(im,(fw,fh),interpolation=cv.INTER_AREA)
            q=(q+.5)*.5-.5
            scale*=2;ht,wd=fh,fw
    center=q.reshape(-1,2).mean(0)
    m=cv.getRotationMatrix2D(tuple(map(float,center)),angle,scale)
    delta=(q-center)@m[:,:2].T
    span=np.ptp(delta.reshape(-1,2),axis=0)
    fix=min(1.,(W-12.)/max(1,span[0]),(H-12.)/max(1,span[1]))
    delta*=fix;m[:,:2]*=fix
    low=4.-delta.reshape(-1,2).min(0)
    high=np.array((W-5.,H-5.))-delta.reshape(-1,2).max(0)
    # When no full-width crop fits, allow modest padding at the boundary.
    prefer=np.array([W,H])/2+(center-np.array([wd,ht])/2)@m[:,:2].T
    jitter=rng.uniform(-1,1,2)*np.array((W,H))*(.09 if late else .22)
    dest=np.clip(prefer+jitter,low,high)
    if paired or (rng.uniform()<.36 and not late):dest=rng.uniform(low,high)
    m[:,2]=dest-m[:,:2]@center
    color=int(rng.integers(65,140))
    image=cv.warpAffine(im,m,(W,H),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=(color,color,color))
    return image,(delta+dest).astype(np.float32)

class ArmorSet:
    def __init__(self,root,split,width=960,augment=False,seed=20261231,cache=None,balanced=False,exposure=False):
        if split not in ('train','val','test'):raise ValueError(split)
        if split!='train' and augment:raise ValueError('augmentation is training only')
        if balanced and not augment:raise ValueError('scale balancing is training only')
        if exposure and not augment:raise ValueError('additional exposure augmentation is training only')
        self.exposure=exposure
        self.balanced=balanced
        self.root=Path(root);self.H,self.W=shape_for(width)
        self.augment=augment;self.seed=seed;self.split=split
        self.cache=None if cache is None else Path(cache)
        self.ram=None
        entries=(self.root/'splits'/(split+'.txt')).read_text().splitlines()
        if (self.root/'classes.txt').read_text().splitlines()!=NAMES:raise ValueError('class order mismatch')
        self.rows=[];self.gt={};self.real=[];self.sim=[]
        for f in entries:
            if not f.startswith('images/'+split+'/') or '..' in f:raise ValueError(f)
            path=self.root/f
            k=int(path.stem.split('_')[-1])
            labels=[]
            for l in label_path(path).read_text().splitlines():
                row=l.split()
                if len(row)!=9 or not 0<=int(row[0])<len(NAMES):raise ValueError(f)
                labels.append([float(v) for v in row])
            a=np.array(labels,dtype=np.float64)
            cls=a[:,0].astype(int)
            q=a[:,1:].reshape(-1,4,2)*np.array(SIZE)
            if not np.isfinite(q).all() or len(q)>2 or k in self.gt:raise ValueError(f)
            self.gt[k]=[dict(cls=int(c),q=p.tolist()) for c,p in zip(cls,q)]
            if np.all(cls<8):self.real.append(k)
            else:self.sim.append(k)
            self.rows.append((k,str(path),cls,q.astype(np.float32)))
    def __len__(self):return len(self.rows)
    def preload(self,workers):
        """Optionally share a read-only decoded cache with forked workers on Linux."""
        from concurrent.futures import ThreadPoolExecutor
        needed=len(self)*1080*1920*3
        base=Path('/sys/fs/cgroup')
        if (base/'memory.max').is_file() and (base/'memory.max').read_text().strip()!='max':
            room=int((base/'memory.max').read_text())-int((base/'memory.current').read_text())
            if room<needed+24*2**30:raise RuntimeError('insufficient RAM margin, omit --ram')
        a=np.empty((len(self),1080,1920,3),np.uint8)
        def load(i):
            a[i]=self.read(i)[0]
        with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
            for _ in pool.map(load,range(len(self))):pass
        a.setflags(write=False)
        self.ram=a
    def read(self,i):
        idx,path,c,q=self.rows[i]
        if self.ram is not None:im=self.ram[i]
        elif self.cache:
            im=np.load(self.cache/(Path(path).stem+'.npy'),mmap_mode='r')
        else:im=cv.imread(path,cv.IMREAD_COLOR)
        if im is None or tuple(im.shape)!=(1080,1920,3):raise ValueError(path)
        return im,c,q
    def __getitem__(self,key):
        if isinstance(key,tuple):epoch,i,late=key
        else:epoch,i,late=0,key,False
        idx=self.rows[i][0]
        im,c,q=self.read(i)
        out=np.zeros((4,9),np.float32);out[:,0]=-1
        if not self.augment:
            im,q=letterbox(im,self.W,q)
        else:
            rng=np.random.default_rng([self.seed,epoch,i])
            u=rng.uniform()
            balance=self.balanced and rng.random()<(.84 if not late else .58)
            if u<(.31 if self.balanced else .18) and not late:
                j=int(rng.integers(len(self.rows)-1));j+=int(j>=i)
                im2,c2,q2=self.read(j)
                boundary=int(rng.uniform(.38,.62)*self.W)
                im,q=warp_observation(im,q,self.H,boundary,rng,self.W,paired=True,balanced=balance)
                im2,q2=warp_observation(im2,q2,self.H,self.W-boundary,rng,self.W,paired=True,balanced=balance)
                im=np.concatenate((im,im2),axis=1)
                c=np.concatenate((c,c2))
                q2[:,:,0]+=boundary;q=np.concatenate((q,q2))
            elif u<.43 or (late and u<(.4 if self.balanced else .62)):
                im,q=letterbox(im,self.W,q)
            else:
                im,q=warp_observation(im,q,self.H,self.W,rng,self.W,late,balanced=balance)
            im=appearance(im,rng,late)
            if self.exposure:im=vary_exposure(im,rng,late)
        out[:len(c),0]=c
        out[:len(c),1:]=q.reshape(len(q),8)
        return cv.cvtColor(im,cv.COLOR_BGR2RGB),out,idx

class EpochSampler:
    def __init__(self,size,seed,epochs):
        self.size=size;self.seed=seed;self.epoch=0;self.epochs=epochs
    def __len__(self):return self.size
    def __iter__(self):
        rng=np.random.default_rng([self.seed,self.epoch])
        late=self.epoch>=self.epochs-max(2,round(self.epochs*.15))
        for i in rng.permutation(self.size):yield self.epoch,int(i),late
