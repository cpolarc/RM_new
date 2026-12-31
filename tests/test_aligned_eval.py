from pathlib import Path
import numpy as np
from train_quad.aligned_eval import evaluate_cached, post_variants
from train_quad.data import ArmorSet

class Mock:
    def __call__(self,x):
        if x is None:return None
        y=np.zeros((len(x),17),np.float32)
        y[:,0]=15;y[:,7]=15
        return y

def test_post_variants(tmp_path):
    d=ArmorSet('outputs/RM2027_Armor10K','val')
    d.rows=[r for r in d.rows if r[2][0]==0][:4]
    d.gt={r[0]:d.gt[r[0]] for r in d.rows}
    p={k:[dict(cls=3,q=t['q'],score=.84) for t in v] for k,v in d.gt.items()}
    pred=post_variants(d,p,Mock(),[0.,.5,1.],2)
    assert all(o['cls']==0 for o in pred[0.][d.rows[0][0]])
    r=evaluate_cached(d,p,Mock(),tmp_path,2)
    assert r['alpha']==0.0 and r['real']['recall']==1.0 and r['real']['mean_px']<1e-6
    assert (tmp_path/'validation.json').exists()
    d.split='test'
    import pytest
    with pytest.raises(ValueError):evaluate_cached(d,p,Mock(),tmp_path,2)
