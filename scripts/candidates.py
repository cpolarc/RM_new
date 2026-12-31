from .sample import inventory
from .label import detect
import cv2 as cv
import numpy as np
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
def process(job):
    vid,k,c=job
    im=cv.imread(f'tmp/frames/{vid}/{k:04}.jpg')
    assert im.shape==(1080,1920,3)
    ds,rej=detect(im,c)
    ds=[d for d in ds if d['q'][:,1].mean()>280 and np.ptp(d['q'][:,1])>18]
    bad=[]
    for d in ds:
        q=d['q']
        hh=((q[2:]-q[:2, :])[:,1]).mean()
        ww=(q[1,0]+q[2,0]-q[0,0]-q[3,0])/2
        x,y=q.mean(0)
        for a,b,w,h,peak,area in rej:
            if (abs(b+h/2-y)<hh*.80 and abs(a+w/2-x)<hh*5.1 and
                 .45*hh<h<1.65*hh and w>.24*hh and peak>=84 and area>.024*hh*hh):
                bad.append([a,b,w,h])
        d.update(q=q.astype(float).round(3).tolist(),width=round(float(ww),2),height=round(float(hh),2))
    return dict(key=f'{vid}_{k:04}',objects=ds,suspect=bad,cls=c)

if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool,open('tmp/candidates.jsonl','w') as out:
        for r in inventory():
            vid=r['id']
            n=int((Path('tmp/frames')/vid/'done').read_text())
            stats=Counter()
            for row in pool.map(process,[(vid,k,r['cls']) for k in range(n)]):
                stats['suspect' if row['suspect'] else len(row['objects'])]+=1
                print(json.dumps(row),file=out)
            print(vid,n,dict(stats),flush=True)
            out.flush()
