"""YOLO11n detection backbones with perspective corner residuals.

The head emits 4x16 distance logits, 12 class logits, 8 ordered offsets.
There is no skeleton, joint visibility term or rectangle rotation parameter.
"""
from pathlib import Path
import hashlib, math
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv, C3k2, SPPF, DWConv
from ultralytics.utils.tal import TaskAlignedAssigner,dist2bbox
from ultralytics.utils.loss import BboxLoss
from . import NAMES
NC=len(NAMES)
BASE_SHA='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
VARIANTS=('yolo11n','detail','detail4')
BINS=16

def load_initial(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=BASE_SHA:
        raise ValueError('unexpected YOLO11n source weight digest')
    src=torch.load(path,map_location='cpu',weights_only=False)
    return src['model'].float()

def box_corners(boxes,offset):
    lo=boxes[...,:2];hi=boxes[...,2:]
    unit=(hi-lo).clamp(min=1e-5)
    # xyxy -> normal axis box corners + dimensionless residuals
    base=torch.cat((lo,hi[...,0:1],lo[...,1:2],hi,lo[...,0:1],hi[...,1:2]),-1)
    return base+offset*torch.cat((unit,unit,unit,unit),-1)

def shape_offsets(boxes,q):
    dim=(boxes[...,2:]-boxes[...,:2]).clamp(min=1e-5)
    return (q-box_corners(boxes,0.))/torch.cat((dim,dim,dim,dim),-1)

class WholePyramid(nn.Module):
    """Stock YOLO11n trunk and PAN/FPN up to its three-scale Detect input."""
    def __init__(self,layers):
        super().__init__();self.layers=nn.ModuleList(layers[:23])
    def forward(self,x):
        keep=[]
        for m in self.layers:
            if m.f!=-1:
                x=keep[m.f] if isinstance(m.f,int) else [x if i==-1 else keep[i] for i in m.f]
            x=m(x);keep.append(x)
        return keep[16],keep[19],keep[22]

class DetailPyramid(nn.Module):
    """Reorganize every stride-4 cell before fusion, truncate at stride 16."""
    def __init__(self,layers,add_p2):
        super().__init__()
        self.lower=nn.Sequential(*layers[:3])
        self.middle=nn.Sequential(*layers[3:5])
        self.skip=nn.Sequential(Conv(64,16,1),nn.PixelUnshuffle(2),Conv(64,128,1))
        nn.init.constant_(self.skip[-1].bn.weight,.18)
        self.deep=nn.Sequential(*layers[5:7])
        self.pool=SPPF(128,128,5)
        self.fuse3=layers[16]
        self.down=layers[17]
        self.fuse4=layers[19]
        self.add_p2=add_p2
        if add_p2:self.fuse2=nn.Sequential(Conv(128,48,1),C3k2(48,32,1,False))
    def forward(self,x):
        p2=self.lower(x)
        p3=self.middle(p2)+self.skip(p2)
        p4=self.deep(p3)
        top=p4+self.pool(p4)
        f3=self.fuse3(torch.cat((F.interpolate(top,scale_factor=2.,mode='nearest'),p3),1))
        f4=self.fuse4(torch.cat((self.down(f3),top),1))
        if self.add_p2:
            f2=self.fuse2(torch.cat((F.interpolate(f3,scale_factor=2.,mode='nearest'),p2),1))
            return f2,f3,f4
        return f3,f4

def extras(c):
    return nn.Sequential(Conv(c,48,3),DWConv(48,48,3),Conv(48,32,1),nn.Conv2d(32,8,1))

class QuadDetector(nn.Module):
    def __init__(self,variant='detail',pretrained=None):
        super().__init__()
        if variant not in VARIANTS:raise ValueError(variant)
        self.variant=variant
        core=DetectionModel('yolo11n.yaml',nc=NC,verbose=False)
        if pretrained is not None:core.load(load_initial(pretrained),verbose=False)
        layers=list(core.model);det=layers[-1]
        if det.reg_max!=BINS or len(det.cv2)!=3:raise RuntimeError('incompatible Ultralytics version')
        if variant=='yolo11n':
            self.body=WholePyramid(layers)
            channels=(64,128,256);self.strides=(8,16,32)
        else:
            self.body=DetailPyramid(layers,variant=='detail4')
            channels=(32,64,128) if variant=='detail4' else (64,128)
            self.strides=(4,8,16) if variant=='detail4' else (8,16)
        self.loc=nn.ModuleList()
        self.cls=nn.ModuleList()
        self.quad=nn.ModuleList()
        for c,s in zip(channels,self.strides):
            if s==4:
                loc=nn.Sequential(Conv(32,48,3),DWConv(48,48,3),Conv(48,48,1),nn.Conv2d(48,4*BINS,1))
                cls=nn.Sequential(DWConv(32,32,3),Conv(32,48,1),DWConv(48,48,3),Conv(48,48,1),nn.Conv2d(48,NC,1))
                nn.init.constant_(loc[-1].bias,1.)
            else:
                j={8:0,16:1,32:2}[s];loc=det.cv2[j];cls=det.cv3[j]
            nn.init.constant_(cls[-1].bias,math.log(2./NC/(960./s)**2))
            self.loc.append(loc);self.cls.append(cls)
            reg=extras(c)
            nn.init.normal_(reg[-1].weight,std=.006)
            nn.init.zeros_(reg[-1].bias)
            self.quad.append(reg)
        for m in self.modules():
            if isinstance(m,nn.BatchNorm2d):m.eps=.001;m.momentum=.03
    def forward(self,x):
        features=self.body(x)
        return [torch.cat((loc(f),cls(f),q(f)),1) for f,loc,cls,q in zip(features,self.loc,self.cls,self.quad)]

def coordinates(feats,strides):
    # Build pixel addresses at float precision, including under BF16 autocast.
    centers=[];spacings=[];device=feats[0].device
    for feat,s in zip(feats,strides):
        h,w=feat.shape[-2:]
        y,x=torch.meshgrid(torch.arange(h,device=device,dtype=torch.float32),torch.arange(w,device=device,dtype=torch.float32),indexing='ij')
        centers.append(torch.stack((x,y),-1).reshape(-1,2)+.5)
        spacings.append(torch.full((h*w,1),float(s),device=device,dtype=torch.float32))
    return torch.cat(centers),torch.cat(spacings)

def unpack(outputs,strides,grid=None):
    if grid is None:grid=coordinates(outputs,strides)
    anchor,step=grid
    pred=torch.cat([m.flatten(2) for m in outputs],2).transpose(1,2).float()
    bins,cls,delta=pred.split([4*BINS,NC,8],-1)
    projection=torch.arange(BINS,dtype=torch.float32,device=pred.device)
    dist=(bins.reshape(pred.shape[0],pred.shape[1],4,BINS).softmax(-1)*projection).sum(-1)
    bbox=dist2bbox(dist,anchor,xywh=False)
    return bins,bbox,cls,delta.tanh()*.67,anchor,step
def decode(outputs,strides,grid=None):
    _,box,cls,delta,_,step=unpack(outputs,strides,grid)
    return torch.cat((box_corners(box*step,delta),cls.sigmoid()),-1)

class QuadCriterion(nn.Module):
    """YOLO task-aligned positives supervise DFL boxes and ordered shape jointly."""
    def __init__(self,strides):
        super().__init__()
        self.strides=strides
        self.assigner=TaskAlignedAssigner(topk=10,num_classes=NC,alpha=.5,beta=6.)
        self.loc_loss=BboxLoss(BINS)
        self.grid=None;self.key=None
    def forward(self,outputs,targets):
        key=(outputs[0].device,tuple(outputs[0].shape[-2:]))
        if self.key!=key:
            self.grid=coordinates(outputs,self.strides);self.key=key
        bins,boxes,logits,shape,anc,step=unpack(outputs,self.strides,self.grid)
        B,M=targets.shape[:2]
        gt=targets[:,:,1:9].float()
        pts=gt.reshape(B,M,4,2)
        gtbox=torch.cat((pts.amin(-2),pts.amax(-2)),2)
        classes=targets[:,:,0:1];valid=(classes>=0)
        _,refbox,scores,fg,ids=self.assigner(logits.detach().sigmoid(),boxes.detach()*step,anc*step,
                                                classes.clamp_min(0),gtbox,valid)
        denom=scores.sum().clamp_min(B*.25)
        cls=F.binary_cross_entropy_with_logits(logits,scores,reduction='sum')/denom
        bi,ai=fg.nonzero(as_tuple=True)
        if bi.numel():
            loc,dfl=self.loc_loss(bins,boxes,anc,refbox/step,scores,denom,fg)
            expected=gt[bi,ids[bi,ai]]
            rb=refbox[bi,ai];dim=(rb[:,2:]-rb[:,:2]).clamp_min(4.)
            norm=dim.repeat(1,4)
            ws=scores[bi,ai].sum(-1)/denom
            residual=shape[bi,ai]
            target_shape=shape_offsets(rb,expected)
            pred=box_corners(boxes[bi,ai]*step[ai],residual)
            shape_loss=(F.smooth_l1_loss(residual,target_shape,beta=.018,reduction='none').mean(1)*ws).sum()
            position_loss=(F.smooth_l1_loss((pred-expected)/norm,torch.zeros_like(expected),beta=.028,reduction='none').mean(1)*ws).sum()
        else:
            loc=dfl=shape_loss=position_loss=(bins.mean()+shape.mean())*0.
        parts=torch.stack([loc*6.5,cls*.65,dfl*1.3,shape_loss*8.,position_loss*5.])
        return parts.sum(),torch.cat((parts.detach(),fg.sum().view(1)/B))

def load_model(path,device='cpu'):
    blob=torch.load(path,map_location='cpu',weights_only=True)
    if blob['names']!=NAMES:raise ValueError('class order mismatch')
    model=QuadDetector(blob['variant'])
    model.load_state_dict(blob['state'],strict=True)
    return model.to(device).eval(),blob
