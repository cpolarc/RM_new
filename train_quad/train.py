"""Single-GPU training for the 12-class ordered-quadrilateral detector."""
import argparse
import datetime
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from torch.utils.data import DataLoader

from . import NAMES
from .data import ArmorSet, EpochSampler, shape_for
from .engine import EMA, adam, init_weights, label_digest, lr_factor, predict_batches, restore, save_atomic, step, to_device
from .model import BASE_SHA, VARIANTS, QuadCriterion, QuadDetector
from .post import objective, score_groups

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='RM2027_Armor10K')
    p.add_argument('--variant',choices=VARIANTS,default='detail')
    p.add_argument('--pretrained',default='yolo11n.pt')
    p.add_argument('--initial',type=Path,help='initialize a fresh run from a trained quadrilateral checkpoint')
    p.add_argument('--out',required=True)
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--lr',type=float,default=.0018)
    p.add_argument('--seed',type=int,default=20261231)
    p.add_argument('--epochs',type=int,default=54)
    p.add_argument('--val-every',type=int,default=3)
    p.add_argument('--warmup',type=float,default=2.)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--balanced',action='store_true',help='vary apparent panel size independently of identity')
    p.add_argument('--exposure',action='store_true',help='augment dim lighting and motion in training')
    p.add_argument('--smoke',type=int,default=0,help='limit to this many train batches and at most 64 val images')
    p.add_argument('--ram',action='store_true',help='cache decoded train frames in parent for Linux fork workers, ~44 GiB')
    return p.parse_args()

def report(**row):
    print(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),**row},
                     allow_nan=False,ensure_ascii=False),flush=True)

def put(path,info):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(info,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,path)

def slim(stats):
    return {g:{k:m['overall'][k] for k in ('gt','tp','fp','precision','recall','ap50','map50_95','pck05','mean_px')}
            for g,m in stats.items() if g!='all'}

def run(a):
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('a BF16 CUDA GPU is required for this training configuration')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    if not a.resume and any(out.iterdir()):raise ValueError('select a new output directory, or explicitly resume')
    if a.epochs<1 or a.val_every<1 or a.batch<2 or a.workers<0 or a.smoke<0:raise ValueError('invalid configuration')
    ds=ArmorSet(a.data,'train',a.width,augment=True,seed=a.seed,balanced=a.balanced,exposure=a.exposure)
    val=ArmorSet(a.data,'val',a.width)
    if set(val.gt)&set(ds.gt):raise ValueError('overlapping partitions')
    config=dict(variant=a.variant,width=a.width,batch=a.batch,epochs=a.epochs,seed=a.seed,lr=a.lr,
                val_every=a.val_every,warmup=a.warmup,smoke=a.smoke,
                dataset_index_sha256=label_digest(a.data),pretrained_sha256=BASE_SHA,
                ntrain=len(ds),nval=len(val),input_shape=list(shape_for(a.width)),
                optimizer='AdamW',amp='bf16',eval_amp='fp16',confidence=.25,nms=.46,ap_floor=.002)
    if a.balanced:config['balanced']=True
    if a.exposure:config['exposure']=True
    if a.smoke:
        val.rows=val.rows[:64]
        val.gt={i:val.gt[i] for i,*_ in val.rows}
    if a.ram and not a.smoke:ds.preload(a.workers)
    if a.initial:
        net,origin=init_weights(a.initial,a.variant,config['dataset_index_sha256'])
        config.update(origin)
    else:net=QuadDetector(a.variant,a.pretrained)
    net=to_device(net,'cuda').train()
    ema=EMA(net)
    opt=adam(net,a.lr)
    criterion=QuadCriterion(net.strides)
    start=best_epoch=0
    best=-1.
    if a.resume:
        start,best,best_epoch=restore(out/'resume.pt',net,ema,opt,config)
    if start>=a.epochs:raise ValueError('run is already complete')
    environment=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                     opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),
                     ultralytics=ultralytics.__version__,parameters=sum(p.numel() for p in net.parameters()),
                     workers=a.workers,ram=a.ram,torch_threads=torch.get_num_threads())
    put(out/'config.json',config);put(out/'environment.json',environment)
    report(event='start',config=config,environment=environment,start=start)
    sampler=EpochSampler(len(ds),a.seed,a.epochs)
    common=dict(batch_size=a.batch,num_workers=a.workers,pin_memory=True)
    if a.workers:common.update(prefetch_factor=2,multiprocessing_context='fork')
    train_loader=DataLoader(ds,sampler=sampler,persistent_workers=bool(a.workers),**common)
    t=time.monotonic()
    valid=list(DataLoader(val,shuffle=False,**common))
    report(event='validation_cached',images=len(val),seconds=round(time.monotonic()-t,2))
    batches=min(a.smoke or len(train_loader),len(train_loader))
    total=a.epochs*batches
    warmup=min(int(a.warmup*batches),max(0,total//4))
    for ep in range(start,a.epochs):
        epoch=ep+1
        t0=before=time.monotonic()
        sampler.epoch=ep
        net.train();sums=torch.zeros(7,device='cuda')
        seen=0;wait=0.
        for j,(im,y,ids) in enumerate(train_loader):
            wait+=time.monotonic()-before
            lr=a.lr*lr_factor(ep*batches+j,total,warmup)
            parts=step(net,ema,opt,criterion,im,y,lr)
            sums+=parts*len(im)
            seen+=len(im)
            if epoch==1 and j+1 in {1,5,20,60}:
                report(event='progress',batch=j+1,batches=batches,images=seen,seconds=round(time.monotonic()-t0,2),
                       wait=round(wait,2),loss=(sums/seen).tolist(),peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
            if j+1>=batches:break
            before=time.monotonic()
        torch.cuda.synchronize()
        if seen!=len(ds) and not a.smoke:raise RuntimeError('incomplete train epoch')
        values=(sums/seen).tolist()
        if not all(map(math.isfinite,values)):raise FloatingPointError(values)
        row=dict(epoch=epoch,lr=lr,images=seen,updates=ema.updates,seconds=round(time.monotonic()-t0,3),
                 wait=round(wait,3),peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                 loss=dict(zip(('box','cls','dfl','shape','position','positive_per_image','grad_norm'),values)))
        model_blob=dict(variant=a.variant,names=NAMES,state=ema.net.state_dict(),epoch=epoch,config=config)
        if epoch in {1,2,a.epochs} or epoch%a.val_every==0:
            t=time.monotonic()
            preds=predict_batches(ema.net,valid,a.width)
            if set(preds)!=set(val.gt):raise RuntimeError('incomplete validation')
            stats=score_groups(val.gt,preds)
            score=objective(stats)
            put(out/f'val_{epoch:03d}.json',stats)
            row.update(validation=slim(stats),selection_score=score,val_seconds=round(time.monotonic()-t,3))
            if score>best:
                best=score;best_epoch=epoch
                save_atomic(model_blob,out/'best.pt')
                put(out/'best_val.json',stats);put(out/'best_predictions.json',preds)
        save_atomic(model_blob,out/'last.pt')
        save_atomic(dict(state=net.state_dict(),ema=ema.net.state_dict(),optimizer=opt.state_dict(),updates=ema.updates,
                         epoch=epoch,config=config,best_score=best,best_epoch=best_epoch),out/'resume.pt')
        row.update(best_score=best,best_epoch=best_epoch,elapsed=round(time.monotonic()-t0,3))
        put(out/f'epoch_{epoch:03d}.json',row)
        report(event='epoch',**row)
    put(out/'done.json',dict(best_score=best,best_epoch=best_epoch,epochs=a.epochs,smoke=a.smoke))
    report(event='done',best_score=best,best_epoch=best_epoch,epochs=a.epochs)
if __name__=='__main__':run(parse_args())
