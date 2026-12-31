"""Single-file full-frame YOLO11 quad detection and perspective-aligned refinement."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import onnx

from . import NAMES
from .data import shape_for
from .model import coordinates,decode,load_model
from .engine import clip_top,fuse,to_device
from .roi import RoiNet

K=120
MAX_OBJECTS=8

def safe_denominator(z):
    return torch.where(z.abs()<1.e-5,torch.ones_like(z),z)

class Homography:
    """Closed form unit-square to ordered quadrilateral under perspective projection."""
    def __init__(self,q):
        a,b,c,d=q.unbind(1)
        u=b-c;v=d-c;t=a-b+c-d
        det=safe_denominator(u[:,0:1]*v[:,1:2]-v[:,0:1]*u[:,1:2])
        self.g=(t[:,0:1]*v[:,1:2]-v[:,0:1]*t[:,1:2])/det
        self.h=(u[:,0:1]*t[:,1:2]-t[:,0:1]*u[:,1:2])/det
        self.a=b*(1+self.g)-a
        self.b=d*(1+self.h)-a
        self.c=a

def project_samples(H,uv):
    # Accept [N,2] or [objects,N,2].
    x=uv[...,0:1];y=uv[...,1:2]
    den=1.+H.g[:,None]*x+H.h[:,None]*y
    return (H.a[:,None]*x+H.b[:,None]*y+H.c[:,None])/safe_denominator(den)

def draw_grid():
    t=(torch.arange(48,dtype=torch.float32)-5.5)/36.
    y,x=torch.meshgrid(t,t,indexing='ij')
    return torch.stack([x,y],-1).reshape(48*48,2)

def sample_regions(rgb,h,grid):
    points=project_samples(h,grid)
    x=(points[...,0]+.5)*(2/1920.)-1.
    y=(points[...,1]+.5)*(2/1080.)-1.
    locations=torch.stack([x,y],-1).reshape(1,-1,48,2)
    sample=F.grid_sample(rgb,locations,mode='bilinear',padding_mode='border',align_corners=False)
    return sample.reshape(3,-1,48,48).permute(1,0,2,3)

class PoolCandidates(nn.Module):
    """Parallel, class-agnostic Fast NMS followed by optional same-class corner voting."""
    def __init__(self,width,merge=True):
        super().__init__()
        self.merge=merge
        h,w=shape_for(width)
        self.pad_y=(h-width*9//16)//2
        self.inv_scale=1920./width
        self.register_buffer('prior',torch.arange(K)[None,:]<torch.arange(K)[:,None])
        self.register_buffer('bounds',torch.tensor([1919.,1079.]))
        self.register_buffer('offset',torch.tensor([0.,float(self.pad_y)]))
        self.register_buffer('safe',torch.tensor([[10.,10.],[42.,10.],[42.,42.],[10.,42.]]))
    def forward(self,candidates):
        # Input has already been sorted by descending max class score.
        s,cls=candidates[:,8:].max(1)
        q=candidates[:,:8].reshape(K,4,2)
        lo=q.amin(1);hi=q.amax(1)
        diff=hi-lo
        area=diff[:,0]*diff[:,1]
        xy=(torch.minimum(hi[:,None],hi[None,:])-torch.maximum(lo[:,None],lo[None,:])).clamp_min(0.)
        inter=xy[:,:,0]*xy[:,:,1]
        iou=inter/(area[:,None]+area[None,:]-inter).clamp_min(1.e-6)
        discard=((iou>.46)&self.prior).any(1)
        valid=(~discard)&(s>=.002)&(area>1.)
        scores,idx=torch.where(valid,s,torch.zeros_like(s)).topk(MAX_OBJECTS)
        chosen=q[idx]
        if self.merge:
            near=(iou[idx]>.58)&(cls[idx,None]==cls[None,:])&(s[None,:]>scores[:,None]*.24)
            weights=near.float()*s.square()[None,:]
            avg=(weights@q.reshape(K,8))/weights.sum(1,keepdim=True).clamp_min(1.e-9)
            chosen=avg.reshape(MAX_OBJECTS,4,2)
        points=(chosen+.5-self.offset)*self.inv_scale-.5
        points=torch.minimum(self.bounds,points.clamp_min(0.))
        return torch.where((scores>0.)[:,None,None],points,self.safe[None]),scores

class Combined(nn.Module):
    """Fixed input [1,1080,1920,3] uint8 BGR. Output [1,8,20] pixels and class scores."""
    def __init__(self,detector,head,width=960,alpha=1.,merge=True):
        super().__init__()
        self.detector=detector
        self.head=head
        self.width=width
        self.alpha=float(alpha)
        self.merge=merge
        self.pool=PoolCandidates(width,merge)
        h,w=shape_for(width)
        shapes=[torch.empty(1,1,h//s,w//s) for s in detector.strides]
        anc,step=coordinates(shapes,detector.strides)
        self.register_buffer('anchor',anc);self.register_buffer('step',step)
        self.register_buffer('grid',draw_grid())
        self.register_buffer('uv',torch.tensor([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
        self.register_buffer('glyph_ids',torch.tensor([0,1,2,3,0,1,2,3,4,5,4,5]))
        self.register_buffer('color_ids',torch.tensor([0,0,0,0,1,1,1,1,0,0,1,1]))
        self.target_height=width*9//16
        dy=h-self.target_height
        self.padding=[0,0,dy//2,dy-dy//2]
    def detector_view(self,rgb):
        if self.width==1920:im=rgb
        elif 1920%self.width==0:
            r=1920//self.width
            im=F.avg_pool2d(rgb,r,r)
        else:
            im=F.interpolate(rgb,size=(self.target_height,self.width),mode='bilinear',align_corners=False)
        return F.pad(im,self.padding,value=114./255.)
    def forward(self,bgr):
        rgb=bgr.permute(0,3,1,2).flip(1).float()*(1/255.)
        view=self.detector_view(rgb).to(dtype=next(self.detector.parameters()).dtype)
        feats=self.detector(view)
        preds=decode(feats,self.detector.strides,(self.anchor,self.step))
        q,scores=self.pool(clip_top(preds,K)[0])
        h=Homography(q)
        patches=sample_regions(rgb,h,self.grid)
        logits=self.head((2.*patches-1.).to(dtype=next(self.head.parameters()).dtype)).float()
        glyph=logits[:,:7].softmax(1)[:,self.glyph_ids]
        color=logits[:,7:9].softmax(1)[:,self.color_ids]
        cls=(glyph*color).sqrt()*scores[:,None]
        adjust=logits[:,9:].reshape(MAX_OBJECTS,4,2)*self.alpha
        corrected=project_samples(h,adjust+self.uv)
        q=torch.where((adjust.abs().amax((1,2))<=.16)[:,None,None],corrected,q)
        q=torch.minimum(self.pool.bounds,q.clamp_min(0.))
        data=torch.cat((q.reshape(MAX_OBJECTS,8),cls),1)
        return torch.where((scores>0.)[:,None],data,torch.zeros_like(data))[None]

def load_combined(path,head,width,alpha=1.,merge=True,device='cpu',half=False):
    net,blob=load_model(path,'cpu')
    extra=RoiNet()
    snap=torch.load(head,map_location='cpu',weights_only=True)
    extra.load_state_dict(snap['state'])
    model=Combined(fuse(net),extra.eval(),width,alpha,merge).eval().to(device)
    if device!='cpu':
        to_device(model.detector,device);to_device(model.head,device)
    if half:
        model.detector.half();model.head.half()
    return model

def export_combined(model,path,threshold):
    wrapper=copy.deepcopy(model).cpu().float().eval()
    image=torch.zeros(1,1080,1920,3,dtype=torch.uint8)
    with torch.no_grad():
        torch.onnx.export(wrapper,image,str(path),opset_version=17,dynamo=False,input_names=['bgr'],
                          output_names=['armor'],do_constant_folding=True)
    artifact=onnx.load(str(path))
    fields=dict(names=json.dumps(NAMES),order='TL TR BR BL',variant=wrapper.detector.variant,
        detector_width=str(wrapper.width),alpha=str(wrapper.alpha),merge=str(wrapper.merge).lower(),
        input='uint8, OpenCV BGR, NHWC, [1,1080,1920,3]',
        output='[1,8,20] TLx TLy TRx TRy BRx BRy BLx BLy pixels, 12 class scores, NMS included',
        threshold=str(threshold),nms_iou='.46',score_floor='.002')
    onnx.helper.set_model_props(artifact,fields)
    onnx.checker.check_model(artifact,full_check=True)
    onnx.save(artifact,str(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--head',required=True)
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--threshold',type=float,required=True)
    p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--no-merge',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    if a.out.exists():raise FileExistsError(a.out)
    net=load_combined(a.weights,a.head,a.width,a.alpha,not a.no_merge)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    export_combined(net,a.out,a.threshold)
    print(a.out,net.detector.variant,net.width)
if __name__=='__main__':main()
