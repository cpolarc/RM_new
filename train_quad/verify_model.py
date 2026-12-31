"""Evaluate frozen model artifacts without changing the score threshold or the network."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .data import ArmorSet
from .eval_quad import _quad, _overlap
from .infer import ArmorDetector, prepare, results
from .post import score_groups
from .selection import confusion
from .slices import stratify, by_source

def compare_detections(a,b,threshold):
    unmatched_a=unmatched_b=0
    changes=[];error=[];delta=[]
    for k in sorted(a.keys()|b.keys()):
        p=[d for d in a.get(k,[]) if d['score']>=threshold]
        v=[d for d in b.get(k,[]) if d['score']>=threshold]
        n=0
        for d in sorted(p,key=lambda x:-x['score']):
            try:
                ov,j=max(((_overlap(_quad(d),_quad(r)),j) for j,r in enumerate(v) if d['cls']==r['cls']),default=(0,0))
            except (ValueError,cv2.error):ov=0
            if ov<.5:
                n+=1;continue
            r=v.pop(j)
            error.append(np.linalg.norm(np.asarray(d['q'])-np.asarray(r['q']),axis=1))
            delta.append(abs(d['score']-r['score']))
        if n or v:changes.append(k)
        unmatched_a+=n;unmatched_b+=len(v)
    return dict(pairs=len(error),unmatched_a=unmatched_a,unmatched_b=unmatched_b,changed_ids=changes,
                mean_corner_delta_px=float(np.mean(error)) if error else None,
                p95_corner_delta_px=float(np.percentile(error,95)) if error else None,
                max_corner_delta_px=float(np.max(error)) if error else None,
                max_score_delta=float(max(delta)) if delta else None)

def summarize(gt,pred,threshold,manifest):
    if set(gt)!=set(pred):raise ValueError('bad image coverage')
    return dict(scores=score_groups(gt,pred,threshold),diagnostic=confusion(gt,pred,threshold),
                sizes=stratify(gt,pred,threshold),sources=by_source(gt,pred,threshold,manifest))

def check_images(dataset,detectors):
    predictions={k:{} for k in detectors}
    def read(row):
        i,path,*_=row
        image=cv2.imread(path)
        if image is None or image.shape!=(1080,1920,3):raise ValueError(path)
        return i,image
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j in range(0,len(dataset.rows),48):
            for i,image in pool.map(read,dataset.rows[j:j+48]):
                for k,det in detectors.items():
                    raw=det.raw(image if k=='fast' else prepare(image,det.width))
                    predictions[k][i]=results(raw,det.width,(1920,1080),.002,det.merge)
    return predictions

def write(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='RM2027_Armor10K',type=Path)
    p.add_argument('--bundle',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--split',choices=['test','val'],default='val')
    p.add_argument('--backends',nargs='+',choices=['fast','ort_cuda','ort_cpu','native'],default=['ort_cpu'])
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('select a new output directory')
    a.out.mkdir(parents=True,exist_ok=True)
    detectors={};digests={}
    for key in a.backends:
        file=a.bundle/('armor.pt' if key in {'fast','native'} else 'armor.onnx')
        digests[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
        if key=='fast':
            from .profile import FastDetector
            detectors[key]=FastDetector.from_file(file)
        else:
            if key=='native':
                import torch
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cuda.matmul.allow_tf32=False
            detectors[key]=ArmorDetector(file,'cpu' if key=='ort_cpu' else 'cuda')
    settings={(d.width,d.threshold,d.merge) for d in detectors.values()}
    if len(settings)!=1:raise ValueError('artifacts have mismatched metadata')
    width,threshold,merge=settings.pop()
    dataset=ArmorSet(a.data,a.split,width)
    manifest=json.loads((a.data/'manifest.json').read_text())
    predictions=check_images(dataset,detectors)
    result=dict(split=a.split,images=len(dataset),width=width,threshold=threshold,merge=merge,digests=digests)
    for k,preds in predictions.items():
        bundle=summarize(dataset.gt,preds,threshold,manifest)
        write(a.out/(k+'_predictions.json'),preds)
        write(a.out/(k+'_report.json'),bundle)
        result[k]={g:s['overall'] for g,s in bundle['scores'].items()}
        if threshold!=.25:write(a.out/(k+'_025.json'),score_groups(dataset.gt,preds,.25))
    for j,key in enumerate(a.backends):
        for other in a.backends[j+1:]:
            result[key+'_vs_'+other]=compare_detections(predictions[key],predictions[other],threshold)
    write(a.out/'summary.json',result)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
