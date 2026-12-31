"""Export a frozen batch-one ONNX with grid decoding and explicit metadata."""
import argparse
import copy
import json
from pathlib import Path

import onnx
import torch
from torch import nn

from . import NAMES
from .data import shape_for
from .engine import fuse,save_atomic
from .model import load_model,coordinates,decode

class Decoded(nn.Module):
    def __init__(self,net,width):
        super().__init__()
        self.detector=net
        h,w=shape_for(width)
        # Set the grid once. Keeping float addresses preserves pixel accuracy.
        shapes=[torch.empty(1,1,h//s,w//s) for s in net.strides]
        anchor,step=coordinates(shapes,net.strides)
        self.register_buffer('anchor',anchor)
        self.register_buffer('step',step)
    def forward(self,image):
        return decode(self.detector(image),self.detector.strides,(self.anchor,self.step))

def export_onnx(net,path,width,threshold,merge=True):
    wrapper=Decoded(fuse(copy.deepcopy(net).cpu().float().eval()),width).eval()
    x=torch.zeros(1,3,*shape_for(width),dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(wrapper,x,str(path),input_names=['images'],output_names=['quad_scores'],
            opset_version=17,dynamo=False,do_constant_folding=True,export_params=True)
    model=onnx.load(str(path))
    fields=dict(names=json.dumps(NAMES),order='TL TR BR BL',variant=net.variant,
                strides=json.dumps(net.strides),width=str(width),height=str(shape_for(width)[0]),
                input='float32 RGB 0..1, letterbox=114, NCHW',
                output='TLx TLy TRx TRy BRx BRy BLx BLy in input pixels, then 12 sigmoid class scores',
                threshold=str(threshold),merge=str(bool(merge)).lower(),nms_iou='.46',score_floor='.002')
    onnx.helper.set_model_props(model,fields)
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,str(path))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--width',type=int)
    p.add_argument('--conf',type=float)
    p.add_argument('--no-merge',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    net,blob=load_model(a.weights,'cpu')
    default=blob.get('inference',blob['config'])
    width=a.width or default['width']
    threshold=default.get('threshold',.25) if a.conf is None else a.conf
    if not .002<=threshold<=1:raise ValueError('threshold')
    merge=False if a.no_merge else default.get('merge',True)
    meta=dict(width=width,height=shape_for(width)[0],threshold=threshold,merge=merge)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'armor.pt').exists() or (a.out/'armor.onnx').exists():raise FileExistsError(a.out)
    export_onnx(net,a.out/'armor.onnx',width,threshold,merge)
    save_atomic({**blob,'inference':meta},a.out/'armor.pt')
    (a.out/'inference.json').write_text(json.dumps(dict(**meta,variant=net.variant,
      order=['TL','TR','BR','BL'],names=NAMES,strides=net.strides,nms_iou=.46,
      anchor_candidates=120,ap_floor=.002),indent=2)+'\n')
    print(a.out,net.variant,meta)
if __name__=='__main__':main()
