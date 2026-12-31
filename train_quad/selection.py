"""Calibration and diagnostics. Threshold selection is restricted to validation."""
import numpy as np
import cv2
from . import NAMES
from .eval_quad import evaluate, _prepare, _match, _quad, _overlap

def sweep_confidence(truth,preds):
    refs,ranked,_=_prepare(truth,preds,len(NAMES),0.)
    scores=[];ok=[]
    for gt,det in zip(refs,ranked):
        flags,_=_match(gt,det,0.,.5)
        scores.extend(x[0] for x in det)
        ok.extend(flags[:,0].tolist())
    scores=np.asarray(scores)
    ok=np.asarray(ok,dtype=bool)
    n=sum(len(o) for o in truth.values())
    rows=[]
    for step in range(10,66):
        threshold=step/100
        mask=scores>=threshold
        tp=int(np.sum(mask&ok));fp=int(np.sum(mask))-tp;fn=n-tp
        rows.append(dict(threshold=threshold,tp=tp,fp=fp,fn=fn,
                         f1=2*tp/max(2*tp+fp+fn,1),
                         precision=tp/(tp+fp) if tp+fp else None,recall=tp/n if n else None))
    return rows

def choose_confidence(truth,preds,split='val'):
    if split!='val':raise ValueError('threshold selection must use validation only')
    rows=sweep_confidence(truth,preds)
    # For equal F1 stay near the original 0.25 operating point.
    return max(rows,key=lambda r:(r['f1'],-abs(r['threshold']-.25),r['threshold']))

def category_report(truth,preds,threshold=.25):
    return evaluate(truth,preds,NAMES,threshold)['by_class']

def confusion(truth,preds,threshold=.25):
    """Class-blind IoU assignment. Rows are references, columns predictions."""
    n=len(NAMES);m=np.zeros((n+1,n+1),dtype=int)
    errors=[];deltas=[];exact=[]
    for k in sorted(truth.keys()|preds.keys()):
        gt=truth.get(k,[]);refs={j:_quad(row) for j,row in enumerate(gt)}
        for item in sorted(preds.get(k,[]),key=lambda d:-d['score']):
            if item['score']<threshold:continue
            c=item['cls']
            try:
                q=_quad(item)
                iou,j=max(((_overlap(q,b),-j) for j,b in refs.items()),default=(0,0))
                j=-j
            except (ValueError,cv2.error):iou,j=0.,0
            if iou<.5:
                m[n,c]+=1
                errors.append(dict(id=k,kind='extra',gt=None,pred=c,score=item['score'],iou=iou))
                continue
            ref=refs.pop(j)
            true=gt[j]['cls']
            m[true,c]+=1
            delta=np.linalg.norm(q.xy-ref.xy,axis=1)
            deltas.append(delta)
            if true!=c:
                errors.append(dict(id=k,kind='class',gt=true,pred=c,score=item['score'],iou=iou))
            else:exact.append(dict(id=k,gt=true,index=j,mean_px=float(delta.mean()),max_px=float(delta.max()),iou=iou))
        for j in sorted(refs):
            t=gt[j]['cls'];m[t,n]+=1
            errors.append(dict(id=k,kind='missed',gt=t,pred=None,score=None,iou=None))
    tp=int(m[:n,:n].sum());fp=int(m[n,:n].sum());fn=int(m[:n,n].sum())
    diag=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
              mean_px=float(np.mean(deltas)) if deltas else None,
              class_accuracy_given_match=int(np.trace(m))/tp if tp else None)
    return dict(matrix=m.tolist(),labels=NAMES+['background'],class_agnostic=diag,errors=errors,
                hardest_matched=sorted(exact,key=lambda r:-r['mean_px'])[:80])
