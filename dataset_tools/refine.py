"""Frozen DINOv3 outputs are the initialization, cross-check against independent light fits."""
import os,cv2 as cv, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .propose import WORK,CROPS
from .sample import job_list
from .icon import score_icon
from scripts.label import refine,valid
from scripts.pack import box
from collections import Counter
def seed_batch(write=False):
    root=Path('outputs/golden')
    seeds={}
    for r in json.load(open(root/'manifest.json')):
        if r['split']!='train':continue
        if write:im=cv.imread(str(root/r['file']))
        for i,d in enumerate(r['objects']):
            name=f"g{r['id']:04d}_{i}"
            q=np.array(d['q']);x,y,X,Y=box(q)
            seeds[name]=dict(xy=((q-[x,y])/[X-x,Y-y]).tolist(),cls=d['cls'])
            if write:
                assert cv.imwrite(str(CROPS/(name+'.png')),im[y:Y,x:X])
    return seeds
def add_seeds():
    seeds=json.load(open('tmp/teacher/seeds.json'))
    seeds.update(seed_batch(True))
    keys=[k for k in json.load(open(WORK/'queries.json')) if k not in seeds]
    assert not set(seeds)&set(keys)
    (WORK/'queries.json').write_text(json.dumps(list(seeds)+keys))
    (WORK/'seeds.json').write_text(json.dumps(seeds))
    print('train seeds',len(seeds),'query',len(keys))

def geometry_ok(ds,v):
    q=np.array([d['q'] for d in ds]);w=(q[:,1:3,0]-q[:,[0,3],0]).mean(1)
    h=(q[:,2:,1]-q[:,:2,1]).mean(1)
    a=w/h
    if not np.isfinite(a).all():return False
    if len(ds)==1:return bool(1.022<=a[0]<=1.292)
    if len(ds)!=2:return False
    dx,dy=(q[1].mean(0)-q[0].mean(0))/h.mean()
    return bool(.984<np.linalg.norm(a)<1.216 and min(a)>.36 and 3.05<dx<4.28 and abs(dy)<.92)
def continuation(img,q,cls):
    values=[]
    for i,j in [(0,1),(1,0),(3,2),(2,3)]:
        u=q[i];e=q[i]-q[j];t=np.linspace(.19,.3,9)
        pts=u[None,:]+t[:,None]*e[None,:]
        v=np.arange(-2,3)[:,None]+pts[:,1][None,:]
        a=cv.remap(img,np.broadcast_to(pts[:,0],v.shape).astype('float32'),v.astype('float32'),cv.INTER_LINEAR)
        b,g,r=cv.split(a)
        s=cv.subtract(r,b) if cls<4 else cv.subtract(b,r)
        values.append(np.median(s.max(0)))
    return int(max(values))
def refine_object(d,p,crops=CROPS):
    if p['seed']:return None,'seed'
    ref=np.array(d['q'])
    b=np.array(d['b']); size=b[2:]-b[:2]
    init=np.float32(np.array(p['xy'])*size)
    h=d['height'];c=d['cls']
    drift=np.linalg.norm(init+b[:2]-ref,axis=1)/h
    if drift.max()>.21 or not valid(init):return None,'drift'
    img=cv.imread(str(crops/(d['name']+'.png')))
    B,G,R=cv.split(img)
    a,o=(R,B) if c<4 else (B,R)
    chrom=cv.subtract(a,G)
    s=cv.min(cv.subtract(a,o),cv.add(chrom,chrom))
    fit=refine(s,init,cv.addWeighted(a,.55,G,.45,0))
    if not fit:return None,'fit'
    q=fit['q'];final=q+b[:2];delta=np.linalg.norm(final-ref,axis=1)
    if delta.max()>max(1.75,.04*h) or not valid(final):return None,'agreement'
    icon=score_icon(img,q,c)
    if icon['predicted']!=c or icon['score']<.750 or icon['margin']<.14 or not icon['color_ok']:return None,'glyph'
    if min(d['coverage'],fit['coverage'])<.78 or min(d['weak'],fit['weak'])<21 or max(d['error'],fit['error'])>max(.73,.015*h):return None,'weak'
    e=np.roll(final,-1,axis=0)-final
    shape=(abs(e[0,1]+e[2,1])+abs(e[1,0]+e[3,0]))/h
    if shape>.17:return None,'shape'
    risk=continuation(img,q,c)
    if risk>78:return None,'continuation'
    score=icon['score']*.96+icon['margin']*.36+(p['margin']*(.10 if p['cls']==c else -.08))-drift.mean()*1.8-delta.mean()/h*2.4-.16*d['error']-.11*d['spill']-.42*shape+.05*min(d['weak']/80,1)
    return dict(cls=c,q=final.round(3).tolist(),teacher=round(max(0.,1-float(drift.mean())/.15),4),raw_class=p['cls'],margin=p['margin'],initial=(init+b[:2]).round(3).tolist(),name=d['name'],score=round(float(score),5),delta=round(float(delta.max()),4),drift=round(float(drift.mean()),5),shape=round(float(shape),5),glyph=round(icon['score'],5),gap=round(icon['margin'],5),continuation=risk,weak=fit['weak'],coverage=fit['coverage'],error=fit['error']),'ok'
def process(job):
    r,p,*custom=job
    ds=[]
    for o,t in zip(r['objects'],p):
        obj,status=refine_object(o,t,custom[0] if custom else CROPS)
        if not obj:return status
        ds.append(obj)
    if not geometry_ok(ds,r['key'][:5]):return 'geometry'
    return dict(key=r['key'],objects=ds,score=min(d['score'] for d in ds),aspect=r['aspect'])
def run(work=WORK,subset=None):
    pre=json.load(open(work/'prelabels.json'))
    out=[];scores=Counter()
    with ProcessPoolExecutor(4) as pool:
        for r in job_list():
            if subset is not None and r['id'] not in subset:continue
            rows=json.load(open(work/(r['id']+'.json')))
            results=list(pool.map(process,[(d,[pre[o['name']] for o in d['objects']],work/'crops') for d in rows],chunksize=16))
            stats=Counter(o if isinstance(o,str) else len(o['objects']) for o in results)
            out.extend(d for d in results if not isinstance(d,str))
            print(r['id'],len(rows),dict(stats),flush=True);scores.update(stats)
    print('all',len(out),scores)
    print(Counter(d['objects'][0]['cls'] for d in out))
    (work/'accepted.json').write_text(json.dumps(out))
if __name__=='__main__':run()
