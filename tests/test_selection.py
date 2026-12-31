from train_quad.eval_quad import evaluate
from train_quad import NAMES
from train_quad.selection import sweep_confidence, choose_confidence, confusion, category_report
import numpy as np
import pytest

def fixture():
    gold={};out={}
    for k in range(12):
        q=np.array([[9,10],[50,9],[49,51],[8,50]])
        gold[k]=[dict(cls=k,q=q.tolist())]
        out[k]=[dict(cls=k,q=(q+1).tolist(),score=.6),dict(cls=k,q=(q+8).tolist(),score=.225)]
    gold[12]=[dict(cls=0,q=q.tolist())]
    out[12]=[dict(cls=1,q=(q+1).tolist(),score=.5)]
    gold[13]=[dict(cls=4,q=q.tolist())]
    out[13]=[]
    out[14]=[dict(cls=4,q=q.tolist(),score=.11)]
    gold[14]=[]
    return gold,out

def test_sweep():
    g,p=fixture()
    sweep=sweep_confidence(g,p)
    assert len(sweep)>10
    for r in sweep:
        s=evaluate(g,p,NAMES,r['threshold'])['overall']
        assert (r['tp'],r['fp'],r['fn'])==(s['tp'],s['fp'],s['fn'])
    assert .5<choose_confidence(g,p)['threshold']<=.6
    assert choose_confidence(g,{})['threshold']==.25
def test_diag():
    g,p=fixture()
    v=confusion(g,p)
    m=np.array(v['matrix'])
    assert m.shape==(13,13)
    assert m.trace()==12 and m[0,1]==1 and m[4,12]==1 and m[:12].sum()==14
    assert v['class_agnostic']['tp']==13
    assert len(v['errors'])==2
    d=category_report(g,p)
    assert d['red_1']['tp']==1 and d['red_1']['gt']==2 and d['blue_base']['gt']==1
    assert d['blue_1']['fn']==1 and d['red_3']['fp']==1
    with pytest.raises(ValueError):choose_confidence(g,p,split='test')
