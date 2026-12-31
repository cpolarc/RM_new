"""Measure unfiltered validation-video output vs video identity, without frame-wise manual GT."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from .runtime import Detector
from .video_predict import recordings,timepoints

def side_ratio(q):
    q=np.asarray(q)
    s=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
    return float((s[1]+s[3])/max(1.e-6,s[0]+s[2]))

def report_events(records,expected,threshold):
    stats=Counter({k:0 for k in ('frames','empty','missing_expected','mismatch','mismatch_frames','same_class_rows','longest_missing')})
    wrong=[];missed=[];gap=0;last=None
    for row in records:
        source=row['source']
        if last!=source:gap=0
        last=source;target=expected[source]
        active=[p for p in row['predictions'] if p['score']>=threshold]
        other=[p for p in active if p['cls']!=target]
        match=len(active)-len(other)
        stats['frames']+=1;stats['empty']+=int(not active)
        stats['same_class_rows']+=match
        stats['mismatch']+=len(other);stats['mismatch_frames']+=int(bool(other))
        if not match:
            gap+=1;stats['missing_expected']+=1
            missed.append([source,round(row['time_s'],4),round(row['source_s'],4)])
            stats['longest_missing']=max(stats['longest_missing'],gap)
        else:gap=0
        for p in other:
            wrong.append([source,round(row['time_s'],4),round(row['source_s'],4),p['cls'],round(p['score'],4),round(side_ratio(p['q']),3)])
    return dict(stats,threshold=threshold,mismatch_cases=wrong,missing_cases=missed)

def sample_video(source,start,seconds,fps):
    if source['split']!='val':raise ValueError('motion comparison restricted to validation recordings')
    cap=cv.VideoCapture(str(source['path']),cv.CAP_AVFOUNDATION)
    if not cap.isOpened():raise ValueError(source['path'])
    try:
        if not cap.set(cv.CAP_PROP_POS_MSEC,start*1000):raise RuntimeError('seek failed')
        last=-1.;native=cap.get(cv.CAP_PROP_FPS)
        for target in timepoints(start,seconds,fps):
            while last<target-.45/native:
                if not cap.grab():raise RuntimeError('video shorter than requested span')
                last=cap.get(cv.CAP_PROP_POS_MSEC)/1000
            ok,frame=cap.retrieve()
            if not ok or abs(last-target)>.040:raise RuntimeError('timestamp error')
            yield last,cv.resize(frame,(1920,1080),interpolation=cv.INTER_AREA)
    finally:cap.release()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--source',type=Path,default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=float,default=2.1)
    p.add_argument('--seconds',type=float,default=4.)
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    models={m.stem:Detector(m,threads=a.threads) for m in a.models}
    if len(models)!=len(a.models):raise ValueError('supply distinct model basenames')
    videos=recordings(a.data,a.source)
    expected={r['id']:int(r['cls']) for r in videos}
    logged={k:[] for k in models}
    n=0;t0=time.monotonic()
    for row in videos:
        for t,img in sample_video(row,a.start,a.seconds,a.fps):
            for k,run in models.items():
                logged[k].append(dict(time_s=n/a.fps,source=row['id'],source_s=t,predictions=run(img,threshold=.002)))
            n+=1
        print(row['id'],n,round(time.monotonic()-t0,2),flush=True)
    for name,seq in logged.items():
        f=a.out/name
        f.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in seq))
        stats=report_events(seq,expected,models[name].threshold)
        f.with_suffix('.json').write_text(json.dumps(stats,indent=2))
        print(name,{k:v for k,v in stats.items() if not k.endswith('_cases')},flush=True)
if __name__=='__main__':main()
