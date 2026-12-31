import unittest
import torch
import numpy as np
from .profile import profile, stats_ms, fast_path
from .model import QuadDetector,decode
from .engine import fuse,to_device,clip_top

class Check(unittest.TestCase):
    def test_stats(self):
        self.assertEqual(stats_ms([2.,4.,6.])['p50'],4.)
        self.assertAlmostEqual(stats_ms([2.,4.,6.])['p95'],5.8)
    def test_profile(self):
        torch.set_num_threads(1)
        net=to_device(fuse(QuadDetector('detail','yolo11n.pt').eval()),'cuda').half()
        im=torch.zeros((1,3,192,320),device='cuda',dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            x=fast_path(net,320)(im)
            y=clip_top(decode(net(im),net.strides))
            torch.testing.assert_close(x,y)
        ims=[np.zeros((1080,1920,3),np.uint8),np.ones((1080,1920,3),np.uint8)]
        s=profile(net,ims,320,n=16,warmup=4)
        self.assertEqual(s['iterations'],16)
        self.assertLess(s['gpu_ms']['p50'],s['end_to_end_ms']['p95'])
        self.assertGreater(s['gpu_ms']['p50'],0.)
        print(s)
if __name__=='__main__':unittest.main(verbosity=2)
