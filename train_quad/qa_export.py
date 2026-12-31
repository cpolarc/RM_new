import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .export import export_onnx
from .infer import ArmorDetector,prepare
from .model import QuadDetector,decode
from .engine import fuse
from .data import shape_for
from . import NAMES

class Check(unittest.TestCase):
    def test_export(self):
        torch.set_num_threads(2)
        torch.manual_seed(777)
        width=384
        height=shape_for(width)[0]
        sample=np.random.default_rng(444).integers(0,256,size=(443,780,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            for name in ['detail','detail4','yolo11n']:
                path=Path(d)/(name+'.onnx')
                net=QuadDetector(name,'yolo11n.pt').eval()
                export_onnx(net,path,width,.28,True)
                ort=ArmorDetector(path)
                self.assertEqual(ort.width,width)
                self.assertEqual(ort.threshold,.28)
                x=prepare(sample,width)
                self.assertEqual(tuple(x.shape),(1,3,height,width))
                raw=ort.raw(x)
                with torch.inference_mode():
                    expected=decode(net(torch.from_numpy(x)),net.strides)[0].numpy()
                np.testing.assert_allclose(raw[:,:8],expected[:,:8],atol=.01,rtol=1e-4)
                np.testing.assert_allclose(raw[:,8:],expected[:,8:],atol=.0001,rtol=1e-4)
                self.assertEqual(raw.shape[1],20)
                self.assertEqual(len(NAMES),12)
                with self.assertRaises(ValueError):ArmorDetector(path,width=640)
                print('Passed',name,tuple(raw.shape),'max corner delta',float(np.abs(raw[:,:8]-expected[:,:8]).max()))
if __name__=='__main__':unittest.main(verbosity=2)
