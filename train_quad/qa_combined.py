import unittest
import tempfile
from pathlib import Path
import torch
import cv2
import numpy as np
import onnxruntime as ort

from .combined import (Combined, Homography, PoolCandidates, project_samples, export_combined,
                       load_combined, draw_grid, sample_regions)
from .data import letterbox
from .model import QuadDetector
from .roi import RoiNet
from .post import suppress
from .rectify import warp, CANONICAL, project

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(215)
        self.rng=np.random.default_rng(32)
        self.q=np.float32([[[128,126],[237,94],[239,181],[127,213]],
                           [[1685,832],[1719,840],[1715,889],[1687,878]],
                           [[209,314],[260,321],[258,363],[210,363]]])
    def test_warp(self):
        q=torch.tensor(self.q)
        xy=torch.tensor([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
        h=Homography(q)
        torch.testing.assert_close(project_samples(h,xy),q,atol=.001,rtol=1e-5)
        grid=draw_grid()
        im=self.rng.integers(0,256,size=(1080,1920,3),dtype=np.uint8)
        rgb=torch.from_numpy(im).permute(2,0,1).unsqueeze(0).float()/255.
        got=sample_regions(rgb,h,grid)
        for i,q in enumerate(self.q):
            expected,_=warp(im,q)
            rec=got[i].permute(1,2,0).numpy()*255.
            self.assertLess(np.abs(rec-expected).mean(),1.9)
            self.assertLess(np.abs(rec-expected).max(),10)
    def test_nms(self):
        p=np.zeros((120,20),np.float32)
        for i,q in enumerate(self.q):
            p[i*3:i*3+3,:8]=((q.reshape(1,8)+.5)/2-.5+np.tile([0,2],4))+np.array([0,1,-2])[:,None]
            p[3*i:3*i+3,8+i]=np.array([.94,.67,.45])-i*.08
        ref=suppress(p,960)
        q,s=PoolCandidates(960)(torch.from_numpy(p))
        self.assertEqual(tuple(q.shape),(8,4,2))
        self.assertEqual(tuple(s.shape),(8,))
        self.assertEqual(len(ref),3)
        for i in range(3):
            np.testing.assert_allclose(q[i].numpy(),np.asarray(ref[i]['q']),atol=.001)
            self.assertAlmostEqual(float(s[i]),ref[i]['score'],places=5)
        self.assertEqual(int((s>.1).sum()),3)
        self.assertTrue(torch.isfinite(q).all())
    def test_model(self):
        d=QuadDetector('detail','yolo11n.pt')
        r=RoiNet()
        net=Combined(d.eval(),r.eval(),640,1.).eval()
        im=self.rng.integers(0,256,size=(1080,1920,3),dtype=np.uint8)
        t=torch.from_numpy(im)[None]
        with torch.inference_mode():y=net(t)
        self.assertEqual(tuple(y.shape),(1,8,20))
        self.assertTrue(torch.isfinite(y).all())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'combined.onnx'
            export_combined(net,path,.15)
            opts=ort.SessionOptions();opts.intra_op_num_threads=2
            session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
            z=session.run(None,{'bgr':t.numpy()})[0]
            self.assertEqual(z.shape,(1,8,20))
            self.assertTrue(np.isfinite(z).all())
            self.assertLessEqual(np.max(z[:,:,8:]),1.)
            self.assertGreaterEqual(np.min(z[:,:,8:]),0.)
            np.testing.assert_allclose(z[:,:,8:],y.numpy()[:,:,8:],atol=.001)
            self.assertEqual(session.get_inputs()[0].type,'tensor(uint8)')
if __name__=='__main__':unittest.main(verbosity=2)
