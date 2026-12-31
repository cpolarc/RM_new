import unittest
import tempfile
from pathlib import Path

import torch
import numpy as np
from .roi import RoiNet, loss_fn, save_onnx
from .rectify import RoiSession

class Tests(unittest.TestCase):
    def test_unlabelled_points_excluded(self):
        g=torch.tensor([1,0,6])
        c=torch.tensor([0,1,-1])
        p=torch.randn(3,17,requires_grad=True)
        pts=torch.zeros(3,8)
        mask=torch.tensor([1,0,0])
        loss_fn(p,g,c,pts,mask).backward()
        self.assertGreater(float(p.grad[0,9:].abs().sum()),0.)
        self.assertEqual(float(p.grad[1:,9:].abs().sum()),0.)
        self.assertGreater(float(p.grad[1,:9].abs().sum()),0.)
    def test_train_and_export(self):
        torch.set_num_threads(2)
        torch.manual_seed(321)
        net=RoiNet()
        x=torch.randn(6,3,48,48)
        p=net(x)
        self.assertEqual(p.shape,(6,17))
        self.assertLess(sum(v.numel() for v in net.parameters()),125000)
        glyph=torch.arange(6)
        color=torch.tensor([0,1,1,1,0,0])
        d=torch.randn(6,8)*.03
        loss=loss_fn(p,glyph,color,d)
        self.assertTrue(loss.isfinite().all())
        loss.backward()
        self.assertTrue(all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters()))
        z=loss_fn(p,glyph*0+6,color*0-1,d)
        self.assertTrue(z.isfinite().all())
        net.eval()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'glyph.onnx'
            save_onnx(net,path)
            run=RoiSession(path)
            for n in (1,3,6):
                result=run(x[:n].numpy())
                np.testing.assert_allclose(result,net(x[:n]).detach().numpy(),atol=1e-5,rtol=1e-4)
if __name__=='__main__':unittest.main(verbosity=2)
