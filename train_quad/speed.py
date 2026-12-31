"""Benchmark complete networks at batch 1, including alignment and candidate filtering."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .combined import load_combined
from .data import ArmorSet
from .engine import label_digest
from .post import score_groups,objective
from .runtime import read_rows,timestamp_ms,adapt
from .run_safety import fresh_evaluation
from .selection import choose_confidence,sweep_confidence
from .train import put
from .verify_model import summarize

class GraphDetector:
    """Resident CUDA graph, one contiguous uint8 OpenCV frame per call."""
    @torch.inference_mode()
    def __init__(self,model,threshold=.25):
        self.model=model.eval()
        self.threshold=threshold
        self.x=torch.zeros(1,1080,1920,3,device='cuda',dtype=torch.uint8)
        warmup=torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(6):model(self.x)
        torch.cuda.current_stream().wait_stream(warmup)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y=model(self.x)
    @torch.inference_mode()
    def raw(self,bgr):
        self.x.copy_(torch.from_numpy(bgr),non_blocking=True)
        self.graph.replay()
        return self.y.cpu().numpy()
    def __call__(self,image,threshold=None):
        bgr,metadata=adapt(image)
        return read_rows(self.raw(bgr),self.threshold if threshold is None else threshold,metadata)

@torch.inference_mode()
def measure(run,images,n=400,warmup=60):
    for j in range(warmup):run(images[j%len(images)])
    resident=[torch.from_numpy(image[None]).cuda() for image in images]
    torch.cuda.synchronize()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for j,(t0,t1) in enumerate(events):
        run.x.copy_(resident[j%len(resident)])
        t0.record();run.graph.replay();t1.record()
    torch.cuda.synchronize()
    gpu=[t0.elapsed_time(t1) for t0,t1 in events]
    times=[]
    for j in range(n):
        image=images[j%len(images)]
        t=time.perf_counter_ns()
        run(image)
        times.append((time.perf_counter_ns()-t)/1.e6)
    return dict(gpu_ms=timestamp_ms(gpu),end_to_end_ms=timestamp_ms(times),n=n,warmup=warmup,
                samples=len(images),gpu=torch.cuda.get_device_name(0),batch=1,threshold=run.threshold,
                rotation='same image sequence in both passes, device copies outside CUDA events',
                device_mode='PyTorch CUDA graph, FP16 convolutions and linear, geometry FP32',
                input='uint8 BGR 1920x1080, excludes read/decode, includes host to device and returning corners')

def cache_images(dataset,threads=8):
    def read(i):return dataset.read(i)[0]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(read,range(len(dataset))))

def evaluate_val(run,dataset,images,manifest,out,iterations=400):
    if dataset.split!='val':raise ValueError('use validation only for model selection')
    if len(images)!=len(dataset):raise ValueError('missing inputs')
    pred={};raw=[]
    for img,(k,*_) in zip(images,dataset.rows):
        y=run.raw(img[None])
        raw.append(y[0]);pred[k]=read_rows(y,.002)
    np.save(out/'raw.npy',np.stack(raw))
    calibration=choose_confidence(dataset.gt,pred)
    threshold=calibration['threshold']
    run.threshold=threshold
    refs=[images[i] for i in np.linspace(0,len(images)-1,48,dtype=int)]
    timing=measure(run,refs,n=iterations) if iterations else None
    report=summarize(dataset.gt,pred,threshold,manifest)
    metrics=report['scores']
    at025=score_groups(dataset.gt,pred)
    put(out/'val_report.json',report)
    put(out/'at_025.json',at025)
    put(out/'sweep.json',sweep_confidence(dataset.gt,pred))
    put(out/'predictions.json',pred)
    return dict(threshold=threshold,objective_025=objective(at025),objective=objective(metrics),
                latency=timing,**{k:v['overall'] for k,v in metrics.items()},
                small=report['sizes']['real_small']['overall'],errors=len(report['diagnostic']['errors']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--head',type=Path,default=Path('runs/glyph/glyph.pt'))
    p.add_argument('--weights',nargs='+',required=True,type=Path)
    p.add_argument('--widths',nargs='+',type=int,default=[480,640,960,1280])
    p.add_argument('--alphas',nargs='+',type=float,default=[1.])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--no-merge',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    fresh_evaluation(a.out)
    val=ArmorSet(a.data,'val')
    manifest=json.loads((a.data/'manifest.json').read_text())
    frames=cache_images(val,a.workers)
    history=[]
    for pt in a.weights:
        info=torch.load(pt,map_location='cpu',weights_only=True)
        epoch=info['epoch']
        if info['config']['dataset_index_sha256']!=label_digest(a.data) or info['config']['smoke']:
            raise ValueError('invalid training provenance')
        digest=hashlib.sha256(pt.read_bytes()).hexdigest()
        for width in a.widths:
            for alpha in a.alphas:
                name=f'{pt.parent.name}_{pt.stem}_w{width}_a{alpha:g}'
                target=a.out/name
                target.mkdir(parents=True,exist_ok=False)
                model=load_combined(pt,a.head,width,alpha,not a.no_merge,device='cuda',half=True)
                runner=GraphDetector(model)
                row=evaluate_val(runner,val,frames,manifest,target,a.iterations)
                row.update(id=name,width=width,alpha=alpha,merge=not a.no_merge,variant=info['variant'],epoch=epoch,
                    detector=str(pt),head=str(a.head),sha256=digest,head_sha256=hashlib.sha256(a.head.read_bytes()).hexdigest(),
                    parameters=sum(p.numel() for p in model.parameters()))
                put(target/'summary.json',row)
                history.append(row)
                put(a.out/'results.json',history)
                print(json.dumps(dict(id=name,objective=row['objective'],threshold=row['threshold'],
                    errors=row['errors'],real=[row['real'][k] for k in ('precision','recall','map50_95','mean_px')],
                    sim=row['blender']['map50_95'],ms=row['latency']['end_to_end_ms']['p50'] if a.iterations else None)),flush=True)
                del runner,model
                gc.collect();torch.cuda.empty_cache()
    put(a.out/'results.json',history)
if __name__=='__main__':main()
