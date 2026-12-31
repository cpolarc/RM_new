"""Log real detections from source recordings using the native AVFoundation reader and writer.
Original source pixels, class/score labels, corner markers and magnified observation crops.
"""
from pathlib import Path
import argparse,csv,json,time

import cv2 as cv
import numpy as np

from .runtime import Detector
from . import NAMES

def recordings(dataset,videos,split='val'):
    if split not in ('val','test'):raise ValueError('demo uses only val or test recordings')
    with (dataset/'sources.csv').open(encoding='utf-8-sig') as f:
        sources={r['id']:r for r in csv.DictReader(f) if r['split']==split}
    order=(['2r1_1','2b3_1','3r3_2','3b4_2','3r7_3','5b7_2','5r4_1','5b1_1'] if split=='val'
           else ['2r4_1','2b1_1','3r1_3','3b3_2','3b7_4','5r3_1','5b4_1','5r7_2'])
    if set(order)!=set(sources) or {int(c['cls']) for c in sources.values()}!=set(range(8)):
        raise ValueError('unexpected source assignment')
    return [dict(**sources[key],path=videos/sources[key]['source']) for key in order]

def timepoints(start,seconds,fps):
    for i in range(round(seconds*fps)):yield start+i/fps

LIME=(138,255,111)
GOLD=(21,228,255)
INK=(24,21,18)
WHITE=(244,249,255)

def words(frame,s,x,y,fs=.73,color=WHITE,th=1):
    cv.putText(frame,s,(x,y),cv.FONT_HERSHEY_DUPLEX,fs,color,th,cv.LINE_AA)

def outline(frame,q,r):
    pts=np.rint(q).astype(np.int32)
    cv.polylines(frame,[pts],True,INK,3 if r<6 else 4,cv.LINE_AA)
    cv.polylines(frame,[pts],True,LIME,1 if r<6 else 2,cv.LINE_AA)
    for j,p in enumerate(pts):
        cv.circle(frame,p,r+1,INK,-1,cv.LINE_AA)
        cv.circle(frame,p,r,GOLD if not j else LIME,-1,cv.LINE_AA)

def log_frame(image,rows,section,distance,elapsed,split='val'):
    view=image.copy()
    rows=sorted(rows,key=lambda r:np.mean(np.asarray(r['q'])[:,0]))
    cv.rectangle(view,(30,28),(497,127),INK,-1)
    cv.rectangle(view,(30,28),(35,127),LIME,-1)
    words(view,'RM 2027    /    YOLO11 QUAD',54,67,.88,WHITE,2)
    words(view,f'{split.upper()} {section:02d}/08    ~{distance}m    {elapsed:05.2f}s    {len(rows)} DET',54,105,.68,(190,202,212))
    for j,r in enumerate(rows):
        q=np.asarray(r['q'],np.float32)
        outline(view,q,4)
        label=NAMES[r['cls']].upper().replace('_',' ')
        accent=(90,87,255) if r['cls'] in (0,1,2,3,8,9) else (255,155,78)
        tag=f"{label}  {r['score']:.0%}"
        left=int(np.clip(q.mean(0)[0]-78,0,1756))
        top=int(np.clip(q[:,1].min()-47,0,1043))-42*(j%2)
        top=max(top,0)
        cv.line(view,(left+80,top+34),tuple(np.rint(q[0]).astype(int)),LIME,1,cv.LINE_AA)
        cv.rectangle(view,(left,top),(left+160,top+34),INK,-1)
        cv.rectangle(view,(left,top),(left+5,top+34),accent,-1)
        words(view,tag,left+13,top+24,.62)
        if j>=3:continue
        # Magnify only current source pixels. No tracking, GT lookup or propagation.
        side=min(320,max(44,round(max(np.ptp(q,axis=0))*1.53)))
        x,y=np.rint(q.mean(0)-side/2).astype(int)
        x=int(np.clip(x,0,1920-side));y=int(np.clip(y,0,1080-side))
        patch=cv.resize(image[y:y+side,x:x+side],(284,284),interpolation=cv.INTER_CUBIC)
        outline(patch,(q-[x,y]+.5)*(284/side)-.5,6)
        x0=1890-294-306*(min(len(rows),3)-1-j);y0=28
        cv.rectangle(view,(x0,y0),(x0+293,y0+334),INK,-1)
        view[y0+5:y0+289,x0+5:x0+289]=patch
        cv.rectangle(view,(x0+8,y0+301),(x0+14,y0+323),accent,-1)
        words(view,label,x0+26,y0+321,.78,WHITE,2)
        words(view,f"{r['score']:.1%}",x0+188,y0+321,.73)
    return view

def run(a):
    cv.setNumThreads(1)
    model=Detector(a.model,threads=4)
    record(a,lambda image:dict(predictions=model(image)),
           lambda image,row,*args:log_frame(image,row['predictions'],*args))

def record(a,infer,annotate):
    """Record original frames and the exact per-frame data passed to the annotator."""
    sources=recordings(a.data,a.videos,a.split)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    log=a.out.with_suffix('.jsonl')
    if log.exists():raise FileExistsError(log)
    for section in range(1,len(sources[:a.limit])+1):
        check=a.out.parent/f'check_{section:02d}.jpg'
        if check.exists():raise FileExistsError(check)
    writer=cv.VideoWriter(str(a.out),cv.CAP_AVFOUNDATION,cv.VideoWriter_fourcc(*'avc1'),a.fps,(1920,1080),True)
    if not writer.isOpened():raise RuntimeError('AVFoundation H.264 output unavailable')
    print('recorder',writer.getBackendName(),flush=True)
    n=0;t=time.monotonic()
    try:
        with log.open('x',encoding='utf8') as f:
            for section,source in enumerate(sources[:a.limit],1):
                cap=cv.VideoCapture(str(source['path']),cv.CAP_AVFOUNDATION)
                if not cap.isOpened():raise ValueError(source['path'])
                if not cap.set(cv.CAP_PROP_POS_MSEC,a.start*1000):raise RuntimeError('seek to sample start failed')
                last=-1;src_fps=cap.get(cv.CAP_PROP_FPS);hits=[]
                try:
                    for sec in timepoints(a.start,a.seconds,a.fps):
                        while last<sec-.45/src_fps:
                            if not cap.grab():raise RuntimeError('unexpected video end')
                            last=cap.get(cv.CAP_PROP_POS_MSEC)/1000
                        ok,frame=cap.retrieve()
                        if not ok or abs(last-sec)>.040:raise RuntimeError(f'bad timestamp {last} expected {sec}')
                        image=cv.resize(frame,(1920,1080),interpolation=cv.INTER_AREA)
                        row=infer(image)
                        result=annotate(image,row,section,source['id'][0],last,a.split)
                        writer.write(result)
                        if n%round(a.fps*a.seconds)==0:
                            check=a.out.parent/f'check_{section:02d}.jpg'
                            if not cv.imwrite(str(check),result,[cv.IMWRITE_JPEG_QUALITY,93]):
                                raise OSError(f'could not write {check}')
                        print(json.dumps(dict(time_s=n/a.fps,source=source['id'],source_s=last,
                                              **row),allow_nan=False),file=f)
                        n+=1;hits.append(len(row['predictions']))
                finally:cap.release()
                print(section,source['id'],'frames',n,'panels',sum(hits),'empty',hits.count(0),'sec',round(time.monotonic()-t,1),flush=True)
    finally:writer.release()
    print('recorded',a.out,n,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--videos',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--limit',type=int,default=8)
    p.add_argument('--start',type=float,default=2.1)
    p.add_argument('--seconds',type=float,default=4.)
    run(p.parse_args())
if __name__=='__main__':main()
