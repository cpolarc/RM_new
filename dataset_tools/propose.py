"""Train-reference isolation and high-recall real LED proposals, before teacher inference."""
import cv2 as cv, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os, json, time, sys
from .icon import score_icon
from .sample import job_list, fps_for, OUT, exclude
from scripts.label import detect
from scripts.pack import box,eligible
from collections import Counter
cv.setNumThreads(1)
WORK=Path('tmp/expand')
CROPS=WORK/'crops'

def blocked():
    keys={name[:-2] for name in json.load(open('tmp/teacher/seeds.json'))}
    keys.update(Path(d['file']).stem for d in json.load(open('outputs/golden/manifest.json')))
    keys.update(r['key'] for r in json.load(open('outputs/review_log.json')).values() if r['rejection'])
    return {v+'_t'+str((fps_for(v)//4)*int(k)+(fps_for(v)//4)//2).zfill(5)
            for key in keys for v,k in [(key[:5],key[6:])]}
def suspicious(ds,rej):
    bad=[]
    for a,b,w,h,peak,area in rej:
        p=np.array([a+w/2,b+h/2])
        if any(np.linalg.norm(p-d['q'].mean(0))<.91*d['height'] for d in ds):continue
        for d in ds:
            x,y=d['q'].mean(0)
            H=d['height']
            if 1.6*H<abs(p[0]-x)<4.65*H and abs(p[1]-y)<1.0*H and .43*H<h<1.75*H and w>.22*H and peak>=85 and area>.020*H*H:
                bad.append([a,b,w,h]);break
    return bad
def ratio(ds):
    return float(np.linalg.norm([d['width']/d['height'] for d in ds]))
def propose(im,v,c):
    x0,y0,X,Y={'2':(390,370,1380,940),'3':(0,380,1920,990),'5':(180,550,1680,850)}[v[0]]
    view=im[y0:Y,x0:X]
    found=[]; rejected=[]
    for thresh in ([96,63,126,43] if v[0]=='5' else [43,80,27]):
        objs,rej=detect(view,c,threshold=thresh)
        rejected.extend([[x+x0,y+y0,w,h,p,a] for x,y,w,h,p,a in rej])
        for d in objs:
            q=d['q'];q+=np.float32([x0,y0])
            h=float((q[2:,1]-q[:2,1]).mean())
            w=float((q[1:3,0]-q[[0,3],0]).mean())
            d.update(width=w,height=h,threshold=thresh)
            if not eligible(v,d):continue
            score=score_icon(im,q,c)
            if score['predicted']!=c or score['score']<.56 or score['margin']<.045:
                bx=cv.boundingRect(q)
                rejected.append([*bx,180,.18*h*w]);continue
            d.update(glyph=round(score['score'],4),gap=round(score['margin'],4),cls=c)
            # Merge proposals for the same object across exposure thresholds.
            others=[i for i,p in enumerate(found) if np.linalg.norm(p['q'].mean(0)-q.mean(0))<h]
            if not others:found.append(d)
            elif found[others[0]]['glyph']<d['glyph']:found[others[0]]=d
        if found and (len(found)==2 or (ratio(found)>1.07 and not suspicious(found,rejected))) and min(o['glyph'] for o in found)>.83:break
    found.sort(key=lambda o:o['q'][0][0])
    return found,suspicious(found,rejected)

def process(job):
    path,v,c,*args=job
    suffix,crops=args if args else ('t',CROPS)
    key=v+'_'+suffix+path.stem
    im=cv.imread(str(path))
    assert im.shape==(1080,1920,3),str(path)
    ds,missing=propose(im,v,c)
    if len(ds) not in (1,2):return 'none'
    if len(ds)==1 and (missing or ratio(ds)<.965):return 'lost'
    if len(ds)==2 and not .938<=ratio(ds)<=1.28:return 'ratio'
    for i,d in enumerate(ds):
        q=d['q']; name=key+'_'+str(i)
        d.update(b=box(q),name=name,q=q.astype(float).round(3).tolist())
        x,y,X,Y=d['b']
        assert cv.imwrite(str(crops/(name+'.png')),im[y:Y,x:X],[cv.IMWRITE_PNG_COMPRESSION,1])
    return dict(key=key,objects=ds,aspect=round(ratio(ds),5),suspect=missing)
def run(workers):
    CROPS.mkdir(parents=True,exist_ok=True)
    sources=job_list();exclude_keys=blocked()
    with ProcessPoolExecutor(workers) as ex:
        for row in sources:
            v=row['id'];inp=OUT/v;result=WORK/(v+'.json')
            if result.exists():continue
            if not (inp/'done').exists():
                print('missing input',v,flush=True)
                continue
            jobs=[(p,v,row['cls']) for p in sorted(inp.glob('*.jpg')) if v+'_t'+p.stem not in exclude_keys]
            t=time.time()
            rows=list(ex.map(process,jobs,chunksize=6))
            print(v,len(rows),dict(Counter(d if isinstance(d,str) else len(d['objects']) for d in rows)),round(time.time()-t,2),flush=True)
            result.write_text(json.dumps([d for d in rows if not isinstance(d,str)]))
def assemble():
    seeds=json.load(open('tmp/teacher/seeds.json'))
    rows=[d for r in job_list() for d in json.load(open(WORK/(r['id']+'.json')))]
    keys=[d['name'] for r in rows for d in r['objects']]
    assert len(set(keys))==len(keys)
    print(len(rows),len(keys),len(seeds),Counter(r['objects'][0]['cls'] for r in rows))
    (WORK/'queries.json').write_text(json.dumps(list(seeds)+keys))
    (WORK/'seeds.json').write_text(json.dumps(seeds))
    for name in seeds:
        dest=CROPS/(name+'.png')
        if not dest.exists():os.link(Path('tmp/teacher/crops')/dest.name,dest)
if __name__=='__main__':
    if sys.argv[1]=='assemble':assemble()
    else:run(int(sys.argv[1]))
