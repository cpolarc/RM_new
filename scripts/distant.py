"""Second pass with a higher halo threshold. Exclude references and previously reviewed frames."""
from .pack import box
from .sample import inventory
from .label import detect
from .select_samples import process_row, pick
from .audit import pages
import json,cv2 as cv,numpy as np,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path('tmp/extra')
def make(args):
    vid,c,k=args
    key=f'{vid}_{k:04}'
    im=cv.imread(f'tmp/frames/{vid}/{k:04}.jpg')
    ds,rej=detect(im,c,threshold=96)
    ds=[d for d in ds if d['q'][:,1].mean()>610 and 21<np.ptp(d['q'][:,1])<38]
    if len(ds)!=1:return
    d=ds[0];q=d['q'];x,y=q.mean(0)
    if any((abs(a+w/2-x)<170 and abs(b+h/2-y)<27 and h>16 and w>8) for a,b,w,h,*_ in rej):return
    h=(q[2:,1].mean()-q[:2,1].mean())
    w=(q[1:3,0].mean()-q[[0,3],0].mean())
    if w/h<.97 or abs(q[0,1]-q[1,1])>.14*h or d['error']>.65:return
    d.update(width=float(w),height=float(h),cls=c,q=q.astype(float).round(3).tolist(),b=box(q),suspect=False,name=key+'_x')
    return d

def pack():
    (out/'crops').mkdir(exist_ok=True,parents=True)
    seed=json.load(open('tmp/teacher/seeds.json'))
    blocked={n[:-2] for n in seed}|{r['key'] for r in json.load(open('tmp/selection.json'))}
    jobs=[]
    for r in inventory():
        v=r['id']
        if v[:3] not in ['5r7','5r1','5r3','5r4','5b3','5b4']: continue
        for k in range(int(Path(f'tmp/frames/{v}/done').read_text())):
            if f'{v}_{k:04}' not in blocked: jobs.append((v,r['cls'],k))
    with ThreadPoolExecutor(5) as pool: ds=[d for d in pool.map(make,jobs) if d]
    for v in sorted({d['name'][:5] for d in ds}):
        print(v,sum(d['name'].startswith(v) for d in ds))
    for d in ds:
        n=d['name'];x,y,X,Y=d['b']
        im=cv.imread(f'tmp/frames/{n[:5]}/{n[6:10]}.jpg')
        assert cv.imwrite(str(out/'crops'/(n+'.png')),im[y:Y,x:X])
    json.dump(ds,open('tmp/extra_proposals.json','w'))
    json.dump(list(seed)+[d['name'] for d in ds],open(out/'queries.json','w'))
def choose():
    pre=json.load(open('tmp/extra_prelabels.json'))
    ds=json.load(open('tmp/extra_proposals.json'))
    rows=[]
    for d in ds:
        name=d['name']
        r=process_row((name[:-2],[(d,pre[name])]))
        if r: rows.append(r)
    sel=[]
    for v in sorted({d['name'][:5] for d in ds}):
        sub=[r for r in rows if r['key'].startswith(v)]
        print(v,len(sub))
        sel+=pick(sub,12)
    for i,r in enumerate(sel,766):r['id']=i
    json.dump(sel,open('tmp/extra_selection.json','w'))
    pages(sel)
if __name__=='__main__':
    pack() if sys.argv[1]=='pack' else choose()
