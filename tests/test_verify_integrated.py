import json
from pathlib import Path
import numpy as np
import pytest
from train_quad.verify_integrated import identity, verify_frozen, collect, compare
from train_quad.runtime import Detector
from train_quad.data import ArmorSet
def test_integrity(tmp_path):
    p=tmp_path/'a.onnx';p.write_bytes(b'model')
    x=identity(p,.32,960)
    verify_frozen(x,x)
    with pytest.raises(ValueError):verify_frozen(x,{**x,'threshold':.33})
    p.write_bytes(b'diff')
    with pytest.raises(ValueError):verify_frozen(x,identity(p,.32,960))
def test_real_batch():
    pt=Path('tmp/runs/probes/combined1/armor.onnx')
    if not pt.is_file():pytest.skip('local probe model not present')
    net=Detector(pt)
    d=ArmorSet('outputs/RM2027_Armor10K','val')
    d.rows=d.rows[:3]+d.rows[-3:]
    d.gt={k:d.gt[k] for k,*_ in d.rows}
    p=collect(d,{'a':net,'b':net},2)
    assert p['a']==p['b']
    assert set(p['a'])==set(d.gt)
    comp=compare(p,net.threshold)['a_vs_b']
    assert comp['pairs']>=6 and comp['unmatched_a']==comp['unmatched_b']==0 and comp['max_corner_delta_px']==0
