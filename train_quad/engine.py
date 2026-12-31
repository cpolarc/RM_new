"""Train/eval primitives. Each batch contains HWC RGB uint8 plus four padded targets."""
import copy
import hashlib
import math
import os
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.modules import Conv

from .model import coordinates, decode
from .post import suppress

class EMA:
    def __init__(self,net):
        self.net=copy.deepcopy(net).eval().requires_grad_(False)
        self.updates=0
        self.dst=[];self.src=[]
        state=net.state_dict()
        for k,t in self.net.state_dict().items():
            if t.is_floating_point():
                self.dst.append(t)
                self.src.append(state[k])
    @torch.no_grad()
    def update(self):
        self.updates+=1
        decay=.9998*(1-math.exp(-self.updates/1400.))
        torch._foreach_lerp_(self.dst,self.src,1-decay)

def lr_factor(index,length,warmup):
    if index<warmup:return .035+.965*index/max(1,warmup)
    progress=(index-warmup)/max(1,length-1-warmup)
    return .05+.475*(1+math.cos(math.pi*progress))

def adam(net,lr):
    decay=[];regular=[]
    for p in net.parameters():
        if p.requires_grad:(decay if p.ndim>=2 else regular).append(p)
    return torch.optim.AdamW([dict(params=decay,weight_decay=.0005),
                              dict(params=regular,weight_decay=0.)],
                             lr=lr,betas=(.9,.999),fused=next(net.parameters()).is_cuda)

def to_device(net,device='cuda'):
    return net.to(device=device,memory_format=torch.channels_last)

def torch_input(images,device):
    return images.to(device,non_blocking=True).permute(0,3,1,2).float().mul_(1/255.)

def step(net,ema,opt,criterion,images,targets,lr):
    for g in opt.param_groups:g['lr']=lr
    device=next(net.parameters()).device
    x=torch_input(images,device)
    y=targets.to(device,non_blocking=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        out=net(x)
    loss,parts=criterion(out,y)
    loss.backward()
    norm=nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
    opt.step()
    ema.update()
    return torch.cat((parts,norm.detach().reshape(1)))

def clip_top(y,k=120):
    scores=y[...,8:].amax(-1)
    ids=scores.topk(min(k,y.shape[1]),1).indices
    return torch.gather(y,1,ids[...,None].expand(-1,-1,y.shape[2]))

@torch.inference_mode()
def predict_batches(net,loader,width,*,merge=True,floor=.002,amp=True,return_raw=False):
    net.eval()
    device=next(net.parameters()).device
    raw={}
    grid=None
    for images,_,ids in loader:
        x=torch_input(images,device)
        with torch.autocast(device.type,dtype=torch.float16,enabled=amp and device.type=='cuda'):
            out=net(x)
        if grid is None:grid=coordinates(out,net.strides)
        arr=clip_top(decode(out,net.strides,grid)).cpu().numpy()
        for sample_id,p in zip(ids.tolist(),arr):
            if sample_id in raw:raise ValueError('duplicate sample in evaluation')
            raw[sample_id]=p
    if return_raw:return raw
    return {i:suppress(p,width,conf=floor,merge=merge) for i,p in raw.items()}

def fuse(net):
    """Fold Conv/DWConv + BatchNorm into the convolution. Mutates an eval copy."""
    net.eval()
    for m in list(net.modules()):
        if isinstance(m,Conv) and hasattr(m,'bn'):
            m.conv=nn.utils.fusion.fuse_conv_bn_eval(m.conv,m.bn)
            del m.bn
            m.forward=m.forward_fuse
    return net

def label_digest(root):
    return hashlib.sha256((Path(root)/'SHA256SUMS').read_bytes()).hexdigest()

def init_weights(path,variant,digest):
    from .model import load_model
    net,blob=load_model(path,'cpu')
    if blob['variant']!=variant or blob['config']['dataset_index_sha256']!=digest or blob['config']['smoke']:
        raise ValueError('initial checkpoint provenance does not match this experiment')
    return net,dict(initial_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),initial_epoch=blob['epoch'])

def save_atomic(blob,path):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(blob,tmp)
    os.replace(tmp,path)

def restore(path,net,ema,opt,config):
    snap=torch.load(path,map_location='cpu',weights_only=True)
    if snap['config']!=config:raise ValueError('resume requires same model, dataset and configuration')
    net.load_state_dict(snap['state'])
    ema.net.load_state_dict(snap['ema'])
    ema.updates=snap['updates']
    opt.load_state_dict(snap['optimizer'])
    return snap['epoch'],snap['best_score'],snap['best_epoch']
