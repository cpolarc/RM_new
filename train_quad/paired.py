"""Additional numeric stress test. Pair disjoint val-only panel views, never feed the composites to training."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from . import NAMES
from .data import ArmorSet
from .eval_quad import evaluate
from .rectify import class_pair
from .run_safety import fresh_evaluation

def pairs(ds,seed=20261231):
    if ds.split!='val' or ds.augment:raise ValueError('validation only')
    bins={i:[] for i in range(12)}
    for j,(_,_,c,_) in enumerate(ds.rows):
        if len(set(c))!=1:raise ValueError('expected one class per source')
        bins[int(c[0])].append(j)
    rng=np.random.default_rng(seed)
    for b in bins.values():rng.shuffle(b)
    red,blue=([i for i in range(12) if class_pair(i)[1]==color] for color in (0,1))
    jobs=[]
    for r in red:
        for b in blue:
            for k in range(8):
                a=[r,b] if k%2==0 else [b,r]
                ids=[bins[i].pop() for i in a]
                jobs.append(dict(indices=ids,images=[ds.rows[i][0] for i in ids],height=20 if k<4 else 40,
                                 angle=rng.uniform(-7.,7.,2).tolist(),jitter=rng.uniform(-1.,1.,(2,2)).tolist()))
    return jobs

def crop(im,q,height,angle,jitter):
    length=np.linalg.norm(q[:,[0,1]]-q[:,[3,2]],axis=2).mean()
    multiplier=height/float(length)
    h,w=im.shape[:2]
    angle=float(angle);center=q.reshape(-1,2).mean(0)
    rot=cv.getRotationMatrix2D((0.,0.),angle,multiplier)[:,:2]
    span=np.ptp(((q-center)@rot.T).reshape(-1,2),axis=0)
    multiplier*=min(1.,900./max(1.,span[0]),1020./max(1.,span[1]))
    w2,h2=round(w*multiplier),round(h*multiplier)
    im=cv.resize(im,(w2,h2),interpolation=cv.INTER_AREA if multiplier<1 else cv.INTER_LINEAR)
    q=(q+.5)*[w2/w,h2/h]-.5
    origin=q.reshape(-1,2).mean(0)
    m=cv.getRotationMatrix2D((0.,0.),angle,1.)
    offset=(q-origin)@m[:,:2].T
    coords=offset.reshape(-1,2)
    target=np.clip(np.array([480.,540.])+np.asarray(jitter)*[235,245],12.-coords.min(0),[947.,1067.]-coords.max(0))
    m[:,2]=target-m[:,:2]@origin
    return cv.warpAffine(im,m,(960,1080),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,
                         borderValue=(114,114,114)),offset+target

def compose(ds,job):
    if ds.split!='val' or ds.augment:raise ValueError('validation only')
    inputs=[];gt=[]
    for side,j in enumerate(job['indices']):
        if ds.rows[j][0]!=job['images'][side]:raise ValueError('source changed')
        im,cls,q=ds.read(j)
        patch,out=crop(im,q,job['height'],job['angle'][side],job['jitter'][side])
        inputs.append(patch);out[:,:,0]+=960*side
        gt.extend(dict(cls=int(c),q=p.tolist()) for c,p in zip(cls,out))
    return np.hstack(inputs),gt

def metrics(gt,pred,t):
    result=evaluate(gt,pred,NAMES,t)
    m=result['overall']
    m['f1']=2*m['tp']/max(1,2*m['tp']+m['fp']+m['fn'])
    return dict(overall=m,by_class=result['by_class'],images=len(gt))

def main():
    import torch
    from .combined import load_combined
    from .speed import GraphDetector
    from .train import put
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',nargs='+')
    a=p.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    fresh_evaluation(a.out)
    val=ArmorSet(a.data,'val')
    jobs=pairs(val)
    put(a.out/'protocol.json',dict(split='val',seed=20261231,pairs=jobs))
    with ThreadPoolExecutor(max_workers=6) as pool:items=list(pool.map(lambda j:compose(val,j),jobs))
    gt={i:item[1] for i,item in enumerate(items)}
    records={}
    for row in json.loads(a.results.read_text()):
        if a.ids and row['id'] not in a.ids:continue
        for key,tag in [('detector','sha256'),('head','head_sha256')]:
            if hashlib.sha256(Path(row[key]).read_bytes()).hexdigest()!=row[tag]:raise ValueError('checkpoint changed')
        net=load_combined(row['detector'],row['head'],row['width'],row['alpha'],row['merge'],device='cuda',half=True)
        run=GraphDetector(net,row['threshold'])
        pred={i:run(item[0],threshold=.002) for i,item in enumerate(items)}
        result={}
        for size in [0,20,40]:
            ids=[i for i,j in enumerate(jobs) if not size or j['height']==size]
            result[str(size)]=metrics({i:gt[i] for i in ids},{i:pred[i] for i in ids},row['threshold'])
        records[row['id']]=result
        print(row['id'],[(k,r['overall']['tp'],r['overall']['fp'],r['overall']['fn'],round(r['overall']['f1'],4)) for k,r in result.items()],flush=True)
        put(a.out/'results.json',records)
        del run,net
    if a.ids and set(a.ids)!=set(records):raise ValueError('unknown candidate')
if __name__=='__main__':main()
