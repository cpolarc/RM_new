"""Batch-one inference. ONNX use only requires numpy, OpenCV and ONNX Runtime."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from . import NAMES
from .data import letterbox, shape_for
from .post import suppress

def prepare(image,width):
    if image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError('expected an HWC uint8 BGR image')
    rgb=cv.cvtColor(letterbox(image,width),cv.COLOR_BGR2RGB)
    x=np.ascontiguousarray(rgb.transpose(2,0,1)[None],np.float32)
    x*=np.float32(1/255.)
    return x

def resolve(width,metadata,conf):
    width=int(metadata.get('width',960) if width is None else width)
    shape_for(width)
    threshold=float(metadata.get('threshold',.25) if conf is None else conf)
    if not .002<=threshold<=1:raise ValueError('confidence must be between 0.002 and 1')
    return width,threshold

def results(raw,width,source,threshold,merge=True):
    if raw.ndim!=2 or raw.shape[-1]!=8+len(NAMES):raise ValueError('expected [N,20] detections')
    if not np.isfinite(raw).all():raise ValueError('non-finite output')
    # Match evaluation: use the same supports for coordinate voting for every user threshold.
    return [r for r in suppress(raw,width,source,conf=.002,merge=merge) if r['score']>=threshold]

def output_record(path,source,preds):
    return dict(image=str(path),width=int(source[0]),height=int(source[1]),order=['TL','TR','BR','BL'],
                detections=[dict(class_id=r['cls'],name=NAMES[r['cls']],confidence=r['score'],
                                 corners_px=r['q']) for r in preds])

class ArmorDetector:
    """Input is an OpenCV BGR image. Output corners are in original image pixels."""
    def __init__(self,weights,device='cpu',width=None,conf=None,threads=4):
        self.path=Path(weights)
        if device not in ('cuda','cpu'):raise ValueError('device')
        if self.path.suffix=='.onnx':
            if device=='cuda':
                try:import torch  # load matching cuDNN first, if available
                except ImportError:pass
            import onnxruntime as ort
            self.backend='onnx'
            opts=ort.SessionOptions();opts.intra_op_num_threads=threads
            provider='CUDAExecutionProvider' if device=='cuda' else 'CPUExecutionProvider'
            if provider not in ort.get_available_providers():raise RuntimeError(f'{provider} is unavailable')
            self.session=ort.InferenceSession(str(weights),opts,providers=[provider])
            if provider not in self.session.get_providers():raise RuntimeError(f'could not activate {provider}')
            meta=self.session.get_modelmeta().custom_metadata_map
            if json.loads(meta['names'])!=NAMES:raise ValueError('wrong class order')
            self.width,self.threshold=resolve(width,meta,conf)
            inp=self.session.get_inputs()[0]
            if list(inp.shape)!=[1,3,*shape_for(self.width)]:raise ValueError('expected fixed ONNX input size')
            self.input_name=inp.name
        elif self.path.suffix=='.pt':
            import torch
            from .model import load_model
            from .engine import fuse,to_device
            self.backend='torch'
            torch.set_num_threads(threads)
            self.device=device
            self.net,blob=load_model(weights,device)
            self.net=to_device(fuse(self.net),device)
            meta=blob.get('inference',blob['config'])
            self.width,self.threshold=resolve(width,meta,conf)
        else:raise ValueError('expected a .pt or .onnx file')
        self.merge=str(meta.get('merge','true')).lower()=='true'
    def raw(self,x):
        if self.backend=='onnx':
            return self.session.run(None,{self.input_name:x})[0][0]
        import torch
        from .model import decode
        from .engine import clip_top
        with torch.inference_mode():
            image=torch.from_numpy(x).to(self.device,memory_format=torch.channels_last)
            return clip_top(decode(self.net(image),self.net.strides))[0].cpu().numpy()
    def __call__(self,image):
        raw=self.raw(prepare(image,self.width))
        return results(raw,self.width,image.shape[1::-1],self.threshold,self.merge)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--width',type=int)
    p.add_argument('--conf',type=float)
    a=p.parse_args()
    files=[a.input] if a.input.is_file() else sorted(q for q in a.input.rglob('*') if q.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'})
    if not files:raise FileNotFoundError(a.input)
    if a.output and a.output.exists():raise FileExistsError(a.output)
    detector=ArmorDetector(a.weights,a.device,a.width,a.conf,a.threads)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True)
    stream=a.output.open('x',encoding='utf8') if a.output else None
    try:
        for f in files:
            img=cv.imread(str(f))
            if img is None:raise ValueError(f'unreadable image: {f}')
            print(json.dumps(output_record(f,img.shape[1::-1],detector(img)),ensure_ascii=False,allow_nan=False),file=stream)
    finally:
        if stream:stream.close()
if __name__=='__main__':main()
