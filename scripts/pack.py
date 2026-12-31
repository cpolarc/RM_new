"""Create axis-aligned input crops. Keep query corners and labels OFF the GPU input."""
import numpy as np, cv2 as cv, json, os
from concurrent.futures import ThreadPoolExecutor
from .sample import inventory
from pathlib import Path
from collections import defaultdict
def box(q):
    low=q.min(0); high=q.max(0); pad=(high-low)*.225
    return [*np.maximum(0,np.floor(low-pad)).astype(int).tolist(),*np.minimum([1920,1080],np.ceil(high+pad)).astype(int).tolist()]
def eligible(vid,d):
    x,y=np.mean(d['q'],axis=0)
    # Exclude static equipment at the back of the course in the fixed camera shots.
    if vid[0]=='5': return 21<=d['height']<=36 and y>606
    if vid[:3]=='3r7' and y<610: return False
    return 37<=d['height']<=95
def make(r):
    key=r['key']; v=key[:5]; k=key[6:]
    ds=[o for o in r['objects'] if eligible(v,o)]
    if not ds or len(ds)>2: return []
    f=cv.imread(f'tmp/frames/{v}/{k}.jpg')
    res=[]
    for i,d in enumerate(ds):
        b=box(np.array(d['q']))
        x,y,X,Y=b
        name=key+'_'+str(i)
        ok=cv.imwrite('tmp/teacher/crops/'+name+'.png',f[y:Y,x:X])
        assert ok
        res.append(dict(**d,name=name,b=b,cls=r['cls'],suspect=bool(r['suspect'])))
    return res
def prepare():
    Path('tmp/teacher/crops').mkdir(parents=True,exist_ok=True)
    split={r['id']:r['split'] for r in inventory()}
    with ThreadPoolExecutor(6) as pool:
        objs=[o for ds in pool.map(make,map(json.loads,open('tmp/candidates.jsonl'))) for o in ds]
    # Balance both signs of slant and the near-frontal examples across classes.
    refs=defaultdict(list)
    for d in objs:
        if split[d['name'][:5]]!='train' or d['name'].startswith('3b1_2'): continue
        if d['weak']<32 or d['coverage']<.95 or d['error']>.46 or d['spill']>.48: continue
        a=(d['q'][1][1]-d['q'][0][1])/d['height']
        refs[d['cls'], -1 if a<-.073 else 1 if a>.073 else 0].append(d)
    seed={}
    for group,ds in sorted(refs.items()):
        ds=sorted(ds,key=lambda d:d['error']+d['spill']*.28)
        print(group,len(ds))
        for d in ds[:10]:
            b=np.array(d['b'])
            seed[d['name']]=dict(cls=d['cls'],xy=((np.array(d['q'])-b[:2])/(b[2:]-b[:2])).tolist())
    print('seeds',len(seed),'objects',len(objs))
    assert all(any(d['cls']==i for d in seed.values()) for i in range(8))
    json.dump(seed,open('tmp/teacher/seeds.json','w'))
    json.dump([d['name'] for d in objs],open('tmp/teacher/queries.json','w'))
    json.dump(objs,open('tmp/proposals.json','w'))
if __name__=='__main__': prepare()
