"""Image-level slices. A whole image is evaluated together, including extra detections."""
from collections import defaultdict
import numpy as np
from . import NAMES
from .eval_quad import evaluate
from .selection import confusion

def size_bucket(objects):
    largest=max(float(np.linalg.norm(np.ptp(o['q'],axis=0))) for o in objects)
    return 'small' if largest<=60 else 'medium' if largest<=100 else 'large'

def summarize(groups,gt,preds,threshold):
    ans={}
    for name,ids in sorted(groups.items()):
        g={i:gt[i] for i in ids}
        p={i:preds.get(i,[]) for i in ids}
        result=evaluate(g,p,NAMES,threshold)
        result['class_agnostic']=confusion(g,p,threshold)['class_agnostic']
        result.pop('by_class')
        ans[name]=result
    return ans

def stratify(gt,preds,threshold):
    groups=defaultdict(list)
    for i,items in gt.items():
        kind='real' if items[0]['cls']<8 else 'blender'
        groups[kind+'_'+size_bucket(items)].append(i)
        groups[kind+('_single' if len(items)==1 else '_multiple')].append(i)
    return summarize(groups,gt,preds,threshold)

def by_source(gt,preds,threshold,manifest):
    groups=defaultdict(list)
    for r in manifest:
        if r['kind']=='real' and r['id'] in gt:groups[r['source']].append(r['id'])
    return summarize(groups,gt,preds,threshold)
