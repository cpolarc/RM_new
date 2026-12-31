"""Auxiliary aligned 48x48 refinement head. Trained only from the training partition."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ArmorSet,EpochSampler
from .engine import EMA,adam,lr_factor,save_atomic,to_device
from .rectify import PatchSet,pack_view,SIDE,verify_cache
from .train import put,report
from .extra_patches import ExtraSet,check_package

def block(c,out,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(c,out,k,stride,k//2,bias=False),nn.BatchNorm2d(out),nn.SiLU())

class RoiNet(nn.Module):
    """Ordered outputs: 6 glyphs + background, red/blue, 8 normalized corner corrections."""
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(block(3,16,2),block(16,24,2),block(24,24),block(24,32,2),
                                block(32,32),block(32,24,1,1))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(24*6*6,80),nn.SiLU(),nn.Linear(80,17))
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        y=self.head(self.body(x))
        return torch.cat((y[:,:9],.18*y[:,9:].tanh()),1)

def loss_fn(out,glyph,color,d,has_geometry=None):
    keep=color>=0
    denom=keep.float().sum().clamp_min(1)
    lg=F.cross_entropy(out[:,:7],glyph,label_smoothing=.01)
    col=F.cross_entropy(out[:,7:9],color.clamp_min(0),reduction='none',label_smoothing=.01)
    geom=F.smooth_l1_loss(out[:,9:],d,beta=.009,reduction='none').mean(1)
    if has_geometry is None:return lg+((.5*col+14.*geom)*keep).sum()/denom
    valid_geom=keep&has_geometry.bool()
    return lg+.5*(col*keep).sum()/denom+14.*(geom*valid_geom).sum()/valid_geom.sum().clamp_min(1)

def save_onnx(model,path):
    net=copy.deepcopy(model).eval().cpu().float()
    image=torch.zeros(2,3,SIDE,SIDE)
    with torch.no_grad():
        torch.onnx.export(net,image,str(path),input_names=['patches'],output_names=['predictions'],opset_version=17,
                          dynamic_axes={'patches':{0:'objects'},'predictions':{0:'objects'}},dynamo=False)
    m=onnx.load(str(path))
    onnx.helper.set_model_props(m,dict(input='RGB -1..1 NCHW 48x48 canonical coordinates 5.5..41.5',
               output='glyph logits 1,3,4,7,base,outpost,bg then color logits red,blue then 8 normalized xy offsets'))
    onnx.checker.check_model(m,full_check=True)
    onnx.save(m,str(path))

def prepare_batch(row):
    x,g,c,d,*rest=(a.cuda(non_blocking=True) for a in row)
    x=x.permute(0,3,1,2).float().mul_(1/127.5).sub_(1.)
    return (x,g,c,d,*rest)

@torch.inference_mode()
def score(net,batches):
    net.eval();records=[]
    for x,g,c,d in batches:
        out=net(x)
        pred=out[:,:7].argmax(1);color=out[:,7:9].argmax(1)
        valid=c>=0
        hits=(g==pred)&(color==c)
        bias=out[:,9:].abs().mean(1)
        records.append(torch.stack((valid,valid&hits,~valid,(~valid)&(pred!=6),bias*valid),1))
    a,b,u,v,z=torch.cat(records).sum(0).cpu().tolist()
    acc=b/a;bg=v/u;err=z/a
    return dict(positives=int(a),errors=int(a-b),background=int(u),background_errors=int(v),
                accuracy=acc,false_alarm=bg,zero_offset_abs_mean=err,rank=acc-.3*bg-.7*err)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='RM2027_Armor10K')
    p.add_argument('--cache',type=Path,default=Path('rois'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--extra',type=Path)
    p.add_argument('--initial',type=Path)
    p.add_argument('--seed',type=int,default=20261231)
    a=p.parse_args()
    t=time.monotonic()
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    a.cache.mkdir(parents=True,exist_ok=True)
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
    a.out.mkdir(parents=True,exist_ok=True)
    sets=[]
    for group in ('train','val'):
        path=a.cache/(group+'.npz')
        src=ArmorSet(a.data,group)
        if not path.exists():pack_view(src,path,a.workers)
        ds=PatchSet(path,group=='train',a.seed)
        verify_cache(ds,src)
        sets.append(ds)
    train,val=sets
    if set(train.ids.tolist())&set(val.ids.tolist()):raise ValueError('overlapping training and validation IDs')
    extra_digest=None
    if a.extra:
        import json
        extra_digest=json.loads((a.extra.parent/'quality.json').read_text())['sha256']
        check_package(a.extra,extra_digest)
        train=ExtraSet(train,a.extra)
    sampler=EpochSampler(len(train),a.seed,a.epochs)
    loader=DataLoader(train,a.batch,sampler=sampler,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
    valid=[prepare_batch(row) for row in DataLoader(val,a.batch,shuffle=False,num_workers=0)]
    net=to_device(RoiNet())
    if a.initial:net.load_state_dict(torch.load(a.initial,map_location='cpu',weights_only=True)['state'])
    ema=EMA(net)
    opt=adam(net,a.lr)
    cfg=dict(epochs=a.epochs,batch=a.batch,seed=a.seed,train=len(train),val=len(val),lr=a.lr,
             extra_sha256=extra_digest,initial=str(a.initial) if a.initial else None,
             parameters=sum(p.numel() for p in net.parameters()),gpu=torch.cuda.get_device_name())
    report(event='roi_start',**cfg)
    put(a.out/'config.json',cfg)
    best=-10.;winner=0;history=[]
    for ep in range(a.epochs):
        sampler.epoch=ep
        running=0.
        for i,row in enumerate(loader):
            step=ep*len(loader)+i
            for g in opt.param_groups:g['lr']=a.lr*lr_factor(step,len(loader)*a.epochs,len(loader))
            x,g,c,d,*mask=prepare_batch(row)
            opt.zero_grad(set_to_none=True)
            out=net(x)
            loss=loss_fn(out,g,c,d,*mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),6.,error_if_nonfinite=True)
            opt.step()
            ema.update()
            running+=loss.detach()*len(x)
        stat=score(ema.net,valid)
        if stat['rank']>best:
            best=stat['rank'];winner=ep+1
            save_atomic(dict(state=ema.net.state_dict(),epoch=winner,config=cfg),a.out/'glyph.pt')
        row=dict(epoch=ep+1,loss=float(running)/len(train),best=winner,seconds=round(time.monotonic()-t,2),**stat)
        report(event='roi_epoch',**row)
        history.append(row)
        put(a.out/'history.json',history)
    chosen=torch.load(a.out/'glyph.pt',map_location='cpu',weights_only=True)
    model=RoiNet();model.load_state_dict(chosen['state'])
    save_onnx(model,a.out/'glyph.onnx')
    report(event='roi_done',best=winner)
if __name__=='__main__':main()
