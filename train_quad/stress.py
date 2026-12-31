"""Repeatable, in-memory image degradations on a stratified validation subset."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np

from . import NAMES
from .data import ArmorSet
from .post import score_groups
from .run_safety import fresh_evaluation

conditions=('clean','dim','blur','down2','bright')

def sample_rows(dataset,n=24):
    if dataset.split!='val':raise ValueError('stress tests are for model selection on validation')
    bins=[[] for _ in NAMES]
    for j,(_,_,cls,_) in enumerate(dataset.rows):
        if len(set(cls.tolist()))!=1:raise ValueError('expected one class per source image')
        bins[cls[0]].append(j)
    rng=np.random.default_rng(20261231)
    return [int(i) for b in bins for i in rng.choice(b,n,replace=False)]

def perturb(im,mode,key):
    if mode=='clean':return im
    if mode=='dim':
        return cv2.LUT(im,np.rint(.42*np.arange(256)).astype(np.uint8))
    if mode=='blur':
        return cv2.blur(im,(9,1))
    if mode=='down2':
        h,w=im.shape[:2]
        return cv2.resize(cv2.resize(im,(w//2,h//2),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    if mode=='bright':
        lut=255.*1.28*(np.arange(256)/255.)**.69
        return cv2.LUT(im,np.rint(np.minimum(lut,255.)).astype(np.uint8))
    raise ValueError(mode)

def summarize_stress(gt,pred,threshold):
    report=score_groups(gt,pred,threshold)
    scores={}
    for name,v in report.items():
        m=v['overall']
        scores[name]={k:m[k] for k in ('gt','tp','fp','fn','precision','recall','mean_px','p95_px','ap50','map50_95','nme','pck05')}
        scores[name]['f1']=2*m['tp']/max(1,2*m['tp']+m['fp']+m['fn'])
    return scores

def run_trial(det,frames,gt,threshold,workers=4):
    if set(frames)!=set(gt):raise ValueError('frame coverage mismatch')
    out={}
    for mode in conditions:
        predictions={}
        def item(k):return k,perturb(frames[k],mode,k)
        ids=list(frames)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j in range(0,len(ids),24):
                for k,image in pool.map(item,ids[j:j+24]):predictions[k]=det(image,threshold=.002)
        out[mode]=summarize_stress(gt,predictions,threshold)
    return out

def main():
    import torch
    from .speed import GraphDetector
    from .combined import load_combined
    from .train import put
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',nargs='+')
    p.add_argument('--n',type=int,default=24)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    val=ArmorSet(a.data,'val')
    selected=sample_rows(val,a.n)
    with ThreadPoolExecutor(max_workers=7) as pool:
        frames={k:im for k,im in pool.map(lambda j:(val.rows[j][0],val.read(j)[0]),selected)}
    gt={k:val.gt[k] for k in frames}
    fresh_evaluation(a.out)
    put(a.out/'protocol.json',dict(split='val',seed=20261231,n_per_class=a.n,conditions=conditions,ids=list(frames)))
    results=json.loads(a.results.read_text())
    records={}
    for row in results:
        name=row['id']
        if a.ids and name not in a.ids:continue
        path=a.out/(name+'.json')
        for key,field in [('detector','sha256'),('head','head_sha256')]:
            if hashlib.sha256(Path(row[key]).read_bytes()).hexdigest()!=row[field]:
                raise ValueError('checkpoint changed since the validation sweep')
        net=load_combined(row['detector'],row['head'],row['width'],row['alpha'],row['merge'],device='cuda',half=True)
        runner=GraphDetector(net,row['threshold'])
        scores=run_trial(runner,frames,gt,row['threshold'])
        put(path,scores)
        del runner,net
        records[name]=scores
        print(name,'F1 real + Blender',[(c,round(s['real']['f1'],4),round(s['blender']['f1'],4)) for c,s in scores.items()],flush=True)
        put(a.out/'results.json',records)
if __name__=='__main__':main()
