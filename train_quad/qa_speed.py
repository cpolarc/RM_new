import unittest
import numpy as np
import torch
from .combined import load_combined
from .runtime import read_rows
from .data import ArmorSet
from .speed import GraphDetector, measure, evaluate_val

class Test(unittest.TestCase):
    def test_speed(self):
        torch.set_num_threads(1)
        m=load_combined('runs/detail960/best.pt','runs/glyph/glyph.pt',960,device='cuda',half=True)
        run=GraphDetector(m)
        v=ArmorSet('RM2027_Armor10K','val')
        ims=[v.read(i)[0] for i in [0,21,378,993,1100]]
        for im in ims:
            with torch.inference_mode():
                direct=m(torch.from_numpy(im[None]).cuda()).cpu().numpy()
            actual=run.raw(im[None])
            self.assertEqual(actual.shape,(1,8,20))
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_allclose(direct,actual,rtol=1e-4,atol=.003)
            self.assertGreater(len(read_rows(actual,.15)),0)
        stats=measure(run,ims,n=10,warmup=4)
        self.assertGreater(stats['gpu_ms']['p50'],0.)
        self.assertGreater(stats['end_to_end_ms']['p50'],0.)
        print(stats)
if __name__=='__main__':unittest.main(verbosity=2)
