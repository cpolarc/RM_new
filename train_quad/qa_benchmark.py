import unittest
import tempfile
from pathlib import Path
import numpy as np
from .benchmark import compare_voting, measure_one
from .infer import results
from .post import objective
from .data import target_geometry
from . import NAMES
class Check(unittest.TestCase):
    def test_compare(self):
        q=np.array([[11,15],[95,15],[88,95],[12,90]])
        gt={i:[dict(cls=i,q=q.tolist())] for i in range(12)}
        raw={}
        _,pad,gain=target_geometry(960)
        for i in range(12):
            x=np.zeros((120,20))
            x[0,:8]=((q+.5)*gain-.5+pad).ravel()
            x[0,i+8]=.81
            x[1,:8]=x[0,:8]+1.75
            x[1,i+8]=.72
            raw[i]=x
        with tempfile.TemporaryDirectory() as d:
            stats=compare_voting(gt,raw,960,Path(d))
            self.assertFalse(stats['merge'])
            self.assertAlmostEqual(stats['objective_025'],1.)
            self.assertAlmostEqual(stats['threshold'],.25)
            self.assertTrue((Path(d)/'validation.json').exists())
            self.assertEqual(len(stats['diagnostic']['errors']),0)
            self.assertEqual(stats['real']['tp'],8)
if __name__=='__main__':unittest.main(verbosity=2)
