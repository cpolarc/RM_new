"""Run the packaged model on an image, image directory or video; write one JSON object per frame."""
import argparse,hashlib,json,sys
from contextlib import nullcontext
from pathlib import Path
import cv2 as cv
import numpy as np
from .runtime import Detector
from .infer import output_record

IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'}
VIDEO_SUFFIXES={'.mov','.avi','.mp4','.m4v','.mkv','.webm'}

def check(path,expected):
    with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=expected:raise ValueError(f'model digest mismatch: {path}')

def load_release(root,backend='cpu',threads=4):
    root=Path(root)
    if backend not in ('cpu','cuda','graph'):raise ValueError('expected cpu, cuda or graph')
    spec=json.loads((root/'release.json').read_text())
    cfg=spec['model']
    if backend!='graph':
        path=root/'armor.onnx'
        check(path,cfg['sha256'])
        run=Detector(path,backend,threads=threads)
        if run.width!=cfg['detector_width'] or run.threshold!=cfg['threshold']:
            raise ValueError('published settings do not match ONNX')
        return run
    import torch
    from .speed import GraphDetector
    from .combined import load_combined
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    det=root/'weights/detector.pt';head=root/'weights/glyph.pt'
    check(det,spec['weights']);check(head,spec['head'])
    net=load_combined(det,head,cfg['detector_width'],float(spec['metadata']['alpha']),
                      spec['metadata']['merge']=='true',device='cuda',half=True)
    return GraphDetector(net,cfg['threshold'])

def predict_records(run,source,limit=0):
    source=Path(source)
    if limit<0:raise ValueError('limit must be nonnegative')
    if not source.exists():raise FileNotFoundError(source)
    def record(img,path):
        if img is None:raise ValueError(f'cannot decode image: {path}')
        return output_record(path,img.shape[1::-1],run(img))
    if source.is_dir() or source.suffix.lower() in IMAGE_SUFFIXES:
        files=sorted(f for f in source.rglob('*') if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES) if source.is_dir() else [source]
        if not files:raise FileNotFoundError(f'no images found in {source}')
        for f in files[:limit or None]:yield record(cv.imread(str(f)),f)
        return
    if source.suffix.lower() not in VIDEO_SUFFIXES:raise ValueError('unsupported file type')
    cap=cv.VideoCapture(str(source))
    try:
        if not cap.isOpened():raise ValueError(f'cannot open {source}')
        j=0
        while not limit or j<limit:
            ok,im=cap.read()
            if not ok:break
            t=cap.get(cv.CAP_PROP_POS_MSEC)/1000.
            yield dict(frame_index=j,time_s=float(t) if np.isfinite(t) and t>=0 else None,**record(im,source))
            j+=1
        if j==0:raise ValueError('no decoded frames')
    finally:cap.release()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--backend',choices=['cpu','cuda','graph'],default='cpu')
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,help='JSONL, defaults to standard output')
    p.add_argument('--limit',type=int,default=0,help='stop after N frames, 0 processes all frames')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.limit<0 or a.threads<1:p.error('invalid limit or thread count')
    if a.output and a.output.exists():raise FileExistsError(a.output)
    if a.output:a.output.parent.mkdir(exist_ok=True,parents=True)
    runner=load_release(a.root,a.backend,a.threads)
    stream=a.output.open('x',encoding='utf-8') if a.output else nullcontext(sys.stdout)
    with stream as f:
        for result in predict_records(runner,a.input,a.limit):
            print(json.dumps(result,ensure_ascii=False,allow_nan=False),file=f)
if __name__=='__main__':main()
