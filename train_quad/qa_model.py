import unittest,torch
from pathlib import Path
from train_quad.model import QuadDetector,QuadCriterion,decode,box_corners,shape_offsets,VARIANTS,load_initial
class Check(unittest.TestCase):
    def test_geometry(self):
        true=torch.tensor([[12.,4.,49.,11.,43.,58.,10.,47.],[2.,1.,12.,1.,12.,11.,2.,11.]])
        boxes=torch.tensor([[10.,4.,49.,58.],[2.,1.,12.,11.]])
        off=shape_offsets(boxes,true)
        self.assertTrue(torch.allclose(box_corners(boxes,off),true))
        self.assertTrue(torch.allclose(off[1],torch.zeros_like(off[1])))
        q=box_corners(boxes,torch.zeros_like(true))
        self.assertTrue(torch.equal(q[0],torch.tensor([10.,4.,49.,4.,49.,58.,10.,58.])))
    def test_loss(self):
        torch.manual_seed(5503)
        for variant in VARIANTS:
            model=QuadDetector(variant,'yolo11n.pt').cuda().train()
            self.assertFalse(any('pose' in type(m).__name__.lower() for m in model.modules()))
            img=torch.rand((3,3,192,320),device='cuda')
            target=torch.zeros((3,4,9),device='cuda')
            target[:,:,0]=-1
            target[0,0]=torch.tensor([2,58,36,95,32,96,66,59,69])
            target[1,0]=torch.tensor([11,14,50,45,56,44,83,13,78])
            target[1,1]=torch.tensor([10,220,81,246,77,250,100,223,104])
            loss_fn=QuadCriterion(model.strides)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw=model(img)
            self.assertEqual(len(raw),len(model.strides))
            for s,x in zip(model.strides,raw):
                self.assertEqual(x.shape,(3,84,192//s,320//s))
            loss,meta=loss_fn(raw,target)
            self.assertTrue(torch.isfinite(meta).all(),meta)
            self.assertTrue(meta[4]>0,meta)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad))
            self.assertGreater(sum(float(x.grad.abs().sum()) for x in model.quad.parameters()),0)
            target[:,:,0]=-1
            model.zero_grad(set_to_none=True)
            empty_loss,metrics=loss_fn(model(img),target)
            self.assertTrue(torch.isfinite(empty_loss))
            empty_loss.backward()
            model.eval()
            with torch.no_grad():
                out=decode(model(img),model.strides)
                self.assertEqual(out.shape,(3,sum((192//s)*(320//s) for s in model.strides),20))
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((out[:,:,8:]>=0).all() and (out[:,:,8:]<=1).all())
            print('Smoke',variant,sum(p.numel() for p in model.parameters()),meta.cpu().tolist(),tuple(out.shape),flush=True)
    def test_weights(self):
        with self.assertRaises(ValueError):load_initial('train_quad/__init__.py')
        with self.assertRaises(ValueError):QuadDetector('bad-name')
if __name__=='__main__':unittest.main(verbosity=2)
