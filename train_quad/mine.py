"""Flag training-only proposals for manual review. Never convert unreviewed proposals to GT."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import ArmorSet
from .rectify import accept
from .motion_eval import side_ratio

def validate_source(dataset):
    if dataset.split!='train':raise ValueError('only training frames are eligible for mining')

def unmatched(gt,candidates,floor):
    q=np.array([o['q'] for o in gt])
    lo=q.min(1);hi=q.max(1)
    rows=[]
    for x in candidates:
        if x['score']<floor or not accept(x['q']):continue
        p=np.asarray(x['q'])
        if np.any(np.all((lo<=p.max(0))&(hi>=p.min(0)),axis=1)):continue
        rows.append(x)
    return rows

def main():
    import torch
    from torch.utils.data import DataLoader
    from .model import load_model
    from .engine import to_device,fuse,predict_batches
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--floor',type=float,default=.01)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    torch.set_num_threads(1)
    ds=ArmorSet(a.data,'train',width=a.width)
    validate_source(ds)
    model,info=load_model(a.weights,'cpu')
    model=to_device(fuse(model)).half()
    loader=DataLoader(ds,batch_size=32,num_workers=a.workers,shuffle=False,pin_memory=True)
    results=predict_batches(model,loader,a.width,floor=a.floor)
    rows=[]
    for idx,path,c,q in ds.rows:
        for obs in unmatched(ds.gt[idx],results[idx],a.floor):
            rows.append(dict(id=idx,source_class=int(c[0]),ratio=side_ratio(obs['q']),**obs))
    rows.sort(key=lambda r:-r['score'])
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open('x') as f:json.dump(rows,f)
    print('checked',len(ds),'images, detector epoch',info['epoch'])
    print('unmatched',len(rows))
    for floor in (.01,.03,.08,.15,.3):
        good=[r for r in rows if r['score']>=floor]
        print(floor,len(good),'real',sum(r['source_class']<8 for r in good),'narrow',sum(r['ratio']<.52 for r in good))
if __name__=='__main__':main()
