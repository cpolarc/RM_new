"""Inference for the self-contained 1080p ONNX. No PyTorch installation is needed for CPU."""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from . import NAMES
from .infer import output_record
from .rectify import accept

def timestamp_ms(a):
    q=np.percentile(a,[50,90,95,99])
    return dict(p50=float(q[0]),p90=float(q[1]),p95=float(q[2]),p99=float(q[3]),mean=float(np.mean(a)))

def adapt(image):
    """BGR letterbox to 1920x1080 with half-pixel-aware inverse transformation."""
    if image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError('expected a uint8 BGR image')
    h,w=image.shape[:2]
    scale=min(1920/w,1080/h)
    rw=max(1,round(w*scale));rh=max(1,round(h*scale))
    x=(1920-rw)//2;y=(1080-rh)//2
    if (w,h)==(1920,1080):arr=image
    else:
        arr=np.full((1080,1920,3),114,np.uint8)
        cv.resize(image,(rw,rh),dst=arr[y:y+rh,x:x+rw],interpolation=cv.INTER_AREA if scale<=1 else cv.INTER_LINEAR)
    return np.ascontiguousarray(arr[None]),dict(pad=np.float32([x,y]),gain=np.float64([rw/w,rh/h]),bounds=(w-1,h-1))

def read_rows(raw,threshold,metadata=None):
    """The model already includes NMS. Coordinates are original pixels in TL, TR, BR, BL order."""
    if raw.shape!=(1,8,20) or not np.isfinite(raw).all():raise ValueError('expected finite [1,8,20] data')
    if not .002<=threshold<=1:raise ValueError('threshold must be within 0.002..1')
    rows=[]
    for row in raw[0]:
        c=int(row[8:].argmax())
        score=float(row[c+8])
        if score<threshold:continue
        q=row[:8].reshape(4,2).astype(np.float64)
        if metadata:
            q=(q+.5-metadata['pad'])/metadata['gain']-.5
            q=np.minimum(np.maximum(q,0.),metadata['bounds'])
        if not accept(q):continue
        rows.append(dict(cls=c,score=score,q=q.tolist()))
    return sorted(rows,key=lambda p:-p['score'])

class Detector:
    """Initialize once, then pass OpenCV BGR images to the callable detector."""
    def __init__(self,model,device='cpu',conf=None,threads=4):
        if device not in ('cpu','cuda'):raise ValueError('device must be cpu or cuda')
        if device=='cuda':
            try:import torch  # preloads cuDNN for systems using PyTorch's CUDA libraries
            except ImportError:pass
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        provider='CUDAExecutionProvider' if device=='cuda' else 'CPUExecutionProvider'
        if provider not in ort.get_available_providers():raise RuntimeError(f'{provider} unavailable')
        providers=[(provider,{'use_tf32':'0','cudnn_conv_algo_search':'HEURISTIC'})] if device=='cuda' else [provider]
        self.session=ort.InferenceSession(str(model),opts,providers=providers)
        if provider not in self.session.get_providers():raise RuntimeError(f'{provider} failed to initialize')
        meta=self.session.get_modelmeta().custom_metadata_map
        if (json.loads(meta['names'])!=NAMES or self.session.get_inputs()[0].name!='bgr'
                or self.session.get_inputs()[0].shape!=[1,1080,1920,3]):
            raise ValueError('expected the integrated Armor model')
        self.width=int(meta['detector_width'])
        self.threshold=float(meta['threshold'] if conf is None else conf)
        self.backend=provider
        if not .002<=self.threshold<=1:raise ValueError('invalid threshold')
    def raw(self,x):
        return self.session.run(None,{'bgr':x})[0]
    def __call__(self,image,threshold=None):
        x,metadata=adapt(image)
        return read_rows(self.raw(x),self.threshold if threshold is None else float(threshold),metadata)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('armor.onnx'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--conf',type=float)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    files=[a.input] if a.input.is_file() else sorted(q for q in a.input.rglob('*') if q.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'})
    if not files:raise FileNotFoundError(a.input)
    if a.output and a.output.exists():raise FileExistsError(a.output)
    detector=Detector(a.model,a.device,a.conf,a.threads)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True)
    stream=a.output.open('x',encoding='utf8') if a.output else None
    try:
        for f in files:
            img=cv.imread(str(f))
            if img is None:raise ValueError(f'unreadable image: {f}')
            record=output_record(f,img.shape[1::-1],detector(img))
            print(json.dumps(record,ensure_ascii=False,allow_nan=False),file=stream)
    finally:
        if stream:stream.close()
if __name__=='__main__':main()
