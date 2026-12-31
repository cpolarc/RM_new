"""Only validation samples are used for selecting the architecture, resolution and threshold."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ArmorSet
from .model import load_model
from .engine import to_device, fuse, predict_batches, label_digest
from .post import score_groups, objective, suppress
from .profile import profile
from .selection import choose_confidence, confusion, sweep_confidence
from .slices import stratify
from .train import put

def compare_voting(gt,raw,width,out):
    if set(raw)!=set(gt):raise RuntimeError('not all validation images received predictions')
    if not all(np.isfinite(x).all() for x in raw.values()):raise FloatingPointError('non-finite predictions')
    candidates=[]
    for merge in [True,False]:
        preds={k:suppress(v,width,merge=merge) for k,v in raw.items()}
        metrics=score_groups(gt,preds)
        candidates.append((objective(metrics),merge,metrics,preds))
    objective_025,merge,metrics,preds=max(candidates,key=lambda c:c[0])
    put(out/'at_025.json',metrics)
    put(out/'predictions.json',preds)
    cal=choose_confidence(gt,preds)
    threshold=cal['threshold']
    put(out/'sweep.json',sweep_confidence(gt,preds))
    selected=score_groups(gt,preds,threshold) if threshold!=.25 else metrics
    put(out/'validation.json',selected)
    put(out/'sizes.json',stratify(gt,preds,threshold))
    diag=confusion(gt,preds,threshold)
    put(out/'diagnostic.json',diag)
    return dict(merge=merge,objective_025=objective_025,objective=objective(selected),
                objective_merge=candidates[0][0],objective_plain=candidates[1][0],
                threshold=threshold,diagnostic=diag,**{k:v['overall'] for k,v in selected.items()})

def measure_one(net,val,loader,width,out,images,n):
    out.mkdir(parents=True,exist_ok=True)
    raw=predict_batches(net,loader,width,return_raw=True)
    row=compare_voting(val.gt,raw,width,out)
    row.pop('diagnostic')
    speed=profile(net,images,width,n=n,threshold=row['threshold'],merge=row['merge'])
    put(out/'latency.json',speed)
    return dict(variant=net.variant,width=width,parameters=sum(p.numel() for p in net.parameters()),
                speed=speed,**row)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--widths',nargs='+',type=int,default=[640,960,1280,1536,1920])
    p.add_argument('--data',default='RM2027_Armor10K')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--iterations',type=int,default=400)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    records=[];models={}
    for pt in a.weights:
        net,blob=load_model(pt,'cpu')
        if blob['config']['dataset_index_sha256']!=label_digest(a.data):
            raise ValueError('dataset index differs from training')
        if blob['config'].get('smoke'):raise ValueError('smoke runs are excluded from selection')
        name=Path(pt).parent.name
        if name in models:raise ValueError('weight parent folders must have unique names')
        net=to_device(fuse(net),'cuda').half()
        models[name]=(net,hashlib.sha256(Path(pt).read_bytes()).hexdigest(),blob['epoch'])
    for width in a.widths:
        val=ArmorSet(a.data,'val',width)
        ids=np.linspace(0,len(val)-1,48,dtype=int)
        images=[val.read(i)[0] for i in ids]
        b=min(a.batch,max(4,round(a.batch*(960/width)**2)))
        kwargs=dict(multiprocessing_context='fork') if a.workers else {}
        loader=list(DataLoader(val,batch_size=b,num_workers=a.workers,shuffle=False,pin_memory=True,**kwargs))
        for name,(net,digest,epoch) in models.items():
            folder=a.out/name/str(width)
            row=measure_one(net,val,loader,width,folder,images,a.iterations)
            row.update(weights=name,sha256=digest,epoch=epoch)
            records.append(row)
            put(folder/'summary.json',row)
            put(a.out/'results.json',records)
            print(json.dumps({k:row[k] for k in ('weights','width','threshold','merge','objective_025','real','blender','speed')}),flush=True)
        del loader,images
if __name__=='__main__':main()
