"""Evaluate the exact integrated ONNX and compare the same inputs across execution backends."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
from .data import ArmorSet
from .post import score_groups
from .runtime import Detector,timestamp_ms
from .verify_model import compare_detections,summarize,write
from .run_safety import fresh_evaluation

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def identity(path,threshold,width):
    return dict(sha256=digest(path),threshold=float(threshold),detector_width=int(width))

def verify_frozen(expected,current):
    if expected!=current:raise ValueError('weights or threshold differ from frozen configuration')

def collect(dataset,runners,workers=6):
    out={k:{} for k in runners}
    def read(j):return dataset.rows[j][0],dataset.read(j)[0]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for base in range(0,len(dataset),32):
            for k,im in pool.map(read,range(base,min(base+32,len(dataset)))):
                for name,net in runners.items():
                    out[name][k]=net(im,threshold=.002)
    for p in out.values():
        if set(p)!=set(dataset.gt):raise RuntimeError('image coverage mismatch')
    return out

def compare(preds,threshold):
    return {a+'_vs_'+b:compare_detections(preds[a],preds[b],threshold) for a,b in combinations(preds,2)}

def benchmark(detector,images,n,warm):
    for j in range(warm):detector(images[j%len(images)])
    values=[]
    for j in range(n):
        im=images[j%len(images)]
        t=time.perf_counter_ns()
        detector(im)
        values.append((time.perf_counter_ns()-t)/1.e6)
    return dict(end_to_end_ms=timestamp_ms(values),n=n,warmup=warm,images=len(images),batch=1,
                backend=detector.backend,seconds_excluded='disk, decoding, session setup, rendering',
                input='1920x1080 uint8 BGR host image, returns scored corners on host')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--data',type=Path,default=Path('RM2027_Armor10K'))
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--backends',nargs='+',choices=['cpu','cuda','graph'],default=['cpu'])
    p.add_argument('--weights',type=Path)
    p.add_argument('--head',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--freeze',type=Path,help='When supplied, match ONNX and threshold to this identity')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--iterations',type=int,default=300)
    a=p.parse_args()
    fresh_evaluation(a.out)
    if not {'cpu','cuda'}.intersection(a.backends):p.error('include the actual ONNX runtime')
    runners={name:Detector(a.model,name,threads=a.threads) for name in a.backends if name!='graph'}
    first=next(iter(runners.values()))
    model_id=identity(a.model,first.threshold,first.width)
    if a.freeze:verify_frozen(json.loads(a.freeze.read_text()),model_id)
    write(a.out/'identity.json',model_id)
    import onnxruntime as ort
    meta=first.session.get_modelmeta().custom_metadata_map
    details=dict(model=model_id,split=a.split,platform=platform.platform(),python=platform.python_version(),
                 ort=ort.__version__,opencv=cv2.__version__,threads=a.threads,metadata=meta,
                 dataset_index_sha256=digest(a.data/'SHA256SUMS'))
    if 'cuda' in a.backends or 'graph' in a.backends:
        import torch
        torch.set_num_threads(1)
        details.update(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda)
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if 'graph' in a.backends:
        from .speed import GraphDetector
        from .combined import load_combined
        net=load_combined(a.weights,a.head,first.width,float(meta['alpha']),meta['merge']=='true',device='cuda',half=True)
        runners['graph']=GraphDetector(net,first.threshold)
        details.update(weights=digest(a.weights),head=digest(a.head))
    ds=ArmorSet(a.data,a.split)
    manifest=json.loads((a.data/'manifest.json').read_text())
    print('inference',a.split,len(ds),list(runners),model_id,flush=True)
    preds=collect(ds,runners)
    summaries={}
    latencies={}
    for key,pred in preds.items():
        bundle=summarize(ds.gt,pred,first.threshold,manifest)
        write(a.out/(key+'_predictions.json'),pred)
        write(a.out/(key+'_report.json'),bundle)
        if first.threshold!=.25:write(a.out/(key+'_025.json'),score_groups(ds.gt,pred,.25))
        summaries[key]={g:s['overall'] for g,s in bundle['scores'].items()}
        print(key,[(k,v['tp'],v['fp'],v['fn'],v['map50_95'],v['mean_px']) for k,v in summaries[key].items()],flush=True)
    parity=compare(preds,first.threshold)
    write(a.out/'summary.json',dict(**details,images=len(ds),scores=summaries,parity=parity))
    if a.iterations:
        images=[ds.read(j)[0] for j in np.linspace(0,len(ds)-1,48,dtype=int)]
        for name,detector in runners.items():
            if name=='graph':
                from .speed import measure
                latency=measure(detector,images,n=a.iterations,warmup=60)
            else:latency=benchmark(detector,images,a.iterations,60)
            latencies[name]=latency
            print(name,'latency',latency['end_to_end_ms'],flush=True)
        write(a.out/'latency.json',latencies)
    print('parity',parity,flush=True)
if __name__=='__main__':main()
