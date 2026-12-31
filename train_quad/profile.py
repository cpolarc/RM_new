"""Batch-one GPU timing and a reusable FP16 CUDA Graph detector."""
import time

import cv2
import numpy as np
import torch

from .data import letterbox,shape_for
from .model import coordinates,decode,load_model
from .engine import fuse,to_device,clip_top
from .infer import results,resolve

def stats_ms(a):
    p=np.percentile(a,[50,90,95,99])
    return dict(p50=float(p[0]),p90=float(p[1]),p95=float(p[2]),p99=float(p[3]),mean=float(np.mean(a)))

def fast_path(net,width):
    h,w=shape_for(width)
    shapes=[torch.empty(1,1,h//s,w//s,device='cuda') for s in net.strides]
    grid=coordinates(shapes,net.strides)
    def run(x):
        return clip_top(decode(net(x),net.strides,grid))
    return run

class FastDetector:
    """Single stream, one image per call. Use one instance per inference thread."""
    @torch.inference_mode()
    def __init__(self,net,width,threshold=.25,merge=True):
        if not next(net.parameters()).is_cuda or next(net.parameters()).dtype!=torch.float16:
            raise ValueError('expected a fused FP16 CUDA model')
        self.net=net.eval();self.width=width;self.threshold=threshold;self.merge=merge
        self.x=torch.zeros(1,3,*shape_for(width),device='cuda',dtype=torch.float16).to(memory_format=torch.channels_last)
        self.run=fast_path(net,width)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):self.run(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out=self.run(self.x)
    @classmethod
    def from_file(cls,path,width=None,threshold=None):
        net,blob=load_model(path,'cuda')
        meta=blob.get('inference',blob['config'])
        width,threshold=resolve(width,meta,threshold)
        return cls(to_device(fuse(net),'cuda').half(),width,threshold,meta.get('merge',True))
    @torch.inference_mode()
    def raw(self,im):
        rgb=cv2.cvtColor(letterbox(im,self.width),cv2.COLOR_BGR2RGB)
        self.x.copy_(torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0),non_blocking=True)
        self.x.mul_(1/255.)
        self.graph.replay()
        return self.out[0].cpu().numpy()
    def __call__(self,im):
        return results(self.raw(im),self.width,im.shape[1::-1],self.threshold,self.merge)

@torch.inference_mode()
def profile(net,images,width,n=500,warmup=80,threshold=.25,merge=True):
    """GPU time is measured with the same graph as the wall-clock pipeline."""
    f=FastDetector(net,width,threshold,merge)
    for i in range(warmup):f(images[i%len(images)])
    resident=[]
    for im in images:
        rgb=cv2.cvtColor(letterbox(im,width),cv2.COLOR_BGR2RGB)
        resident.append(torch.from_numpy(rgb).cuda().permute(2,0,1).unsqueeze(0).half().mul_(1/255.))
    torch.cuda.synchronize()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for j,(start,end) in enumerate(events):
        f.x.copy_(resident[j%len(resident)])
        start.record()
        f.graph.replay()
        end.record()
    torch.cuda.synchronize()
    gpu_ms=[start.elapsed_time(end) for start,end in events]
    elapsed=[]
    for i in range(n):
        im=images[i%len(images)]
        t=time.perf_counter_ns()
        f(im)
        elapsed.append((time.perf_counter_ns()-t)/1e6)
    return dict(width=width,height=shape_for(width)[0],batch=1,iterations=n,warmup=warmup,samples=len(images),
                gpu=torch.cuda.get_device_name(0),backend='PyTorch FP16 CUDA graph, decode FP32, top 120',
                gpu_ms=stats_ms(gpu_ms),end_to_end_ms=stats_ms(elapsed),confidence=threshold,merge=merge,
                includes='decoded 1920x1080 BGR arrays to detections, excludes disk and JPEG decoding')
