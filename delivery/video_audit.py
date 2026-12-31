"""Verify the real-video inference log and native recording, with independent spot checks."""
import argparse,hashlib,json
from pathlib import Path
import cv2 as cv
import numpy as np
from train_quad.motion_eval import report_events
from train_quad.rectify import accept
from train_quad.runtime import Detector
from train_quad.video_predict import recordings

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate_rows(rows,sources,threshold,start,seconds,fps):
    expected={r['id']:int(r['cls']) for r in sources}
    count=round(seconds*fps)
    if len(rows)!=len(sources)*count:raise ValueError('wrong log length')
    reports=[]
    for i,src in enumerate(sources):
        window=rows[i*count:(i+1)*count];last=-1.
        for j,row in enumerate(window):
            if row['source']!=src['id'] or abs(row['time_s']-(i*count+j)/fps)>1e-6:
                raise ValueError('source or output time mismatch')
            if not last<row['source_s'] or abs(row['source_s']-(start+j/fps))>.04:
                raise ValueError('source timestamp mismatch')
            last=row['source_s']
            for p in row['predictions']:
                q=np.asarray(p['q'])
                if not (0<=p['cls']<12 and threshold<=p['score']<=1.0001 and accept(q)
                        and (q>=0).all() and (q<=[1919.,1079.]).all()):
                    raise ValueError('invalid detection')
        reports.append(dict(id=src['id'],expected=expected[src['id']],start_s=i*count/fps,
                     end_s=(i+1)*count/fps,**report_events(window,expected,threshold)))
    return dict(summary=report_events(rows,expected,threshold),sources=reports)

def audit_container(path,expected,fps,nsegments=8):
    with path.open('rb') as f:
        header=f.read(64)
        f.seek(max(0,path.stat().st_size-1048576))
        tail=f.read()
    if b'ftyp' not in header or b'avc1' not in tail+header:raise ValueError('expected H.264 MP4')
    cap=cv.VideoCapture(str(path),cv.CAP_AVFOUNDATION)
    if not cap.isOpened():raise ValueError('video cannot open')
    n=0;diffs=[];minimum=999.
    try:
        if abs(cap.get(cv.CAP_PROP_FPS)-fps)>.01:raise ValueError('invalid playback speed')
        while True:
            ok,im=cap.read()
            if not ok:break
            if im.shape!=(1080,1920,3):raise ValueError('wrong image size')
            small=im[::16,::16];minimum=min(minimum,float(small.std()))
            if n%(expected//nsegments)==0:
                jpg=path.parent/f'check_{1+n//(expected//nsegments):02d}.jpg'
                other=cv.imread(str(jpg))
                if other is None:raise FileNotFoundError(jpg)
                err=float(cv.absdiff(im,other).mean())
                if err>12.0:raise ValueError('recorded segment differs from log keyframe')
                diffs.append(round(err,3))
            n+=1
    finally:cap.release()
    if n!=expected or minimum<8. or len(diffs)!=nsegments:raise ValueError('incomplete or blank frames')
    return dict(decoded=n,fps=fps,seconds=n/fps,width=1920,height=1080,bytes=path.stat().st_size,
                sha256=sha(path),type='H.264 MP4',minimum_sampled_std=minimum,
                keyframe_absolute_pixel_error=diffs)

def spot_check(model,sources,rows):
    """Repeat the first prediction in each segment from the unannotated source recording."""
    checks=[]
    for i,source in enumerate(sources):
        row=rows[i*(len(rows)//len(sources))]
        cap=cv.VideoCapture(str(source['path']),cv.CAP_AVFOUNDATION)
        if not cap.isOpened():raise ValueError(source['path'])
        try:
            native=cap.get(cv.CAP_PROP_FPS)
            # AVFoundation may trim the very first presentation timestamp to
            # the seek point. Seeking earlier can decode an adjacent frame.
            if not cap.set(cv.CAP_PROP_POS_MSEC,row['source_s']*1000):
                raise ValueError('source seek failed')
            t=-1.
            while t<row['source_s']-.45/native:
                if not cap.grab():raise RuntimeError('unexpected end')
                t=cap.get(cv.CAP_PROP_POS_MSEC)/1000
            ok,frame=cap.retrieve()
            if not ok or abs(t-row['source_s'])>.45/native:raise ValueError('timestamp not found')
        finally:cap.release()
        fresh=model(cv.resize(frame,(1920,1080),interpolation=cv.INTER_AREA))
        if len(fresh)!=len(row['predictions']):raise ValueError('count differs from model log')
        for a,b in zip(fresh,row['predictions']):
            if a['cls']!=b['cls'] or abs(a['score']-b['score'])>1e-4 or not np.allclose(a['q'],b['q'],rtol=0.,atol=.02):
                raise ValueError('logged inference does not match model')
        checks.append(dict(id=source['id'],time_s=t,count=len(fresh)))
    return checks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mp4',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--split',choices=['test','val'],required=True)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos',type=Path,default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--seconds',type=float,default=6.)
    p.add_argument('--start',type=float,default=2.1)
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    cv.setNumThreads(1)
    model=Detector(a.model)
    path=a.mp4.with_suffix('.jsonl')
    sources=recordings(a.data,a.videos,a.split)
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    doc=validate_rows(rows,sources,model.threshold,a.start,a.seconds,a.fps)
    doc.update(split=a.split,model_sha256=sha(a.model),log_sha256=sha(path),start=a.start,
               note='Only class presence is checked per frame. There are no exhaustive panel labels in video.',
               video=audit_container(a.mp4,len(rows),a.fps),source_prediction_check=spot_check(model,sources,rows))
    print(doc['video'],{k:v for k,v in doc['summary'].items() if not k.endswith('_cases')})
    (a.out or a.mp4.with_suffix('.audit.json')).write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
