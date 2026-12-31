"""Shared PyTorch and ONNX postprocessing. Coordinates are in original image pixels."""
import numpy as np
from .data import invert,SIZE
from .eval_quad import evaluate
from . import NAMES
def suppress(lines,width,source=SIZE,conf=.002,iou=.46,merge=True,max_det=15):
    lines=np.asarray(lines,dtype=np.float32)
    if not len(lines):return []
    scores=lines[:,8:].max(1)
    indices=np.flatnonzero(scores>=conf)
    if not indices.size:return []
    keep=indices[np.argsort(-scores[indices],kind='stable')[:120]]
    cls=lines[:,8:].argmax(1)
    q=lines[:,:8].reshape(-1,4,2)
    lo=q.min(1);hi=q.max(1);area=np.prod(hi-lo,axis=1)
    answers=[]
    while len(keep) and len(answers)<max_det:
        k=keep[0];c=int(cls[k])
        overlap=np.maximum(0,np.minimum(hi[k],hi[keep])-np.maximum(lo[k],lo[keep]))
        intersection=overlap[:,0]*overlap[:,1]
        sim=intersection/np.maximum(area[k]+area[keep]-intersection,1e-6)
        chosen=q[k]
        if merge:
            related=keep[(sim>.58)&(cls[keep]==c)&(scores[keep]>scores[k]*.24)]
            if len(related)>1:
                chosen=np.average(q[related],axis=0,weights=scores[related]**2)
        answer=invert(chosen,width,source)
        answer=np.minimum(np.maximum(answer,0.),np.asarray(source,dtype=float)-1)
        answers.append(dict(cls=c,score=float(scores[k]),q=answer.tolist()))
        keep=keep[1:][sim[1:]<=iou]
    return answers

def score_groups(truth,preds,conf=.25):
    out={'all':evaluate(truth,preds,NAMES,conf)}
    for name,real in [('real',True),('blender',False)]:
        ids={k for k,v in truth.items() if v and (v[0]['cls']<8)==real}
        out[name]=evaluate({k:truth[k] for k in ids},{k:preds.get(k,[]) for k in ids},NAMES,conf)
    return out
def objective(stats):
    # Select on validation only. Weight field recordings more than synthetic fixtures.
    def grade(v):
        a=v['overall'];p=a['precision'] or 0;r=a['recall'] or 0
        f1=2*p*r/(p+r) if p+r>0 else 0
        return .55*(a['map50_95'] or 0)+.20*(a['ap50'] or 0)+.15*f1+.10*(a['pck05'] or 0)*r
    return .8*grade(stats['real'])+.2*grade(stats['blender'])
