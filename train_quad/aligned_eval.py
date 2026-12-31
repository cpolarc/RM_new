"""Validate the optional aligned head on real detector proposals, never on supplied crops."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .rectify import RoiSession,stack_rois,fuse_patches
from .data import ArmorSet,SIZE
from .selection import choose_confidence,confusion,sweep_confidence
from .post import score_groups,objective
from .slices import stratify

def post_variants(dataset,predictions,head,alphas,workers):
    if set(dataset.gt)!=set(predictions):raise ValueError('validation predictions do not cover the image IDs')
    def one(j):
        k=dataset.rows[j][0]
        rows=predictions[k]
        if not rows:return k,[[] for _ in alphas]
        img=dataset.read(j)[0]
        x,idx,h=stack_rois(img,rows)
        raw=head(x)
        return k,[fuse_patches(rows,idx,h,raw,SIZE,alpha) for alpha in alphas]
    pools={a:{} for a in alphas}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k,values in pool.map(one,range(len(dataset))):
            for a,items in zip(alphas,values):pools[a][k]=items
    return pools

def put(path,detail):
    Path(path).write_text(json.dumps(detail,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def evaluate_cached(dataset,predictions,head,out,workers=6,alphas=(0.,.5,1.)):
    if dataset.split!='val':raise ValueError('tuning allowed on validation only')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    variants=post_variants(dataset,predictions,head,alphas,workers)
    summaries={a:score_groups(dataset.gt,v) for a,v in variants.items()}
    ranking={a:objective(s) for a,s in summaries.items()}
    best=max(alphas,key=lambda a:(ranking[a],-a))
    pred=variants[best]
    base=score_groups(dataset.gt,predictions)
    threshold=choose_confidence(dataset.gt,pred)['threshold']
    selected=summaries[best] if threshold==.25 else score_groups(dataset.gt,pred,threshold)
    put(out/'at_025.json',summaries[best])
    put(out/'validation.json',selected)
    put(out/'predictions.json',pred)
    put(out/'diagnostic.json',confusion(dataset.gt,pred,threshold))
    put(out/'sizes.json',stratify(dataset.gt,pred,threshold))
    put(out/'sweep.json',sweep_confidence(dataset.gt,pred))
    options={a:{k:d['overall'] for k,d in val.items()} for a,val in summaries.items()}
    put(out/'alphas.json',options)
    row=dict(alpha=best,threshold=threshold,objective_025=ranking[best],objective=objective(selected),
             base_025=objective(base),scores_025=ranking,**{k:v['overall'] for k,v in selected.items()})
    put(out/'summary.json',row)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    d=ArmorSet(a.data,'val')
    pred={int(k):v for k,v in json.loads(a.predictions.read_text()).items()}
    row=evaluate_cached(d,pred,RoiSession(a.head),a.out,a.workers)
    print(json.dumps({k:v for k,v in row.items() if k not in ('all','blender')}))
if __name__=='__main__':main()
