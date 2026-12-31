import numpy as np
import pytest
from train_quad.data import ArmorSet
from train_quad.stress import sample_rows, perturb, conditions, summarize_stress

def test_sample_balanced():
    d=ArmorSet('outputs/RM2027_Armor10K','val')
    a=sample_rows(d,24)
    assert len(a)==288 and a==sample_rows(d,24)
    assert len(set(a))==288
    assert np.array_equal(np.bincount([d.rows[i][2][0] for i in a]),[24]*12)
    d.split='test'
    with pytest.raises(ValueError):sample_rows(d,24)
def test_perturb():
    im=np.random.default_rng(6).integers(0,256,size=(1080,1920,3),dtype=np.uint8)
    for condition in conditions:
        a=perturb(im,condition,6)
        assert np.array_equal(a,perturb(im,condition,6))
        assert a.shape==im.shape and a.dtype==im.dtype
        if condition!='clean':assert not np.array_equal(a,im)
    assert perturb(im,'dim',6).mean()<im.mean()*.6
    assert perturb(im,'blur',6).std()<im.std()*.6
    with pytest.raises(ValueError):perturb(im,'other',6)
def test_report():
    q=[[19.,28],[80.,24],[84.,79],[16.,80]]
    gt={1:[dict(q=q,cls=0)],2:[dict(q=q,cls=9)]}
    pred={1:[dict(q=q,cls=0,score=.63)],2:[dict(q=q,cls=9,score=.20)]}
    d=summarize_stress(gt,pred,.25)
    assert d['real']['tp']==1 and d['blender']['fn']==1
    assert d['all']['precision']==1. and abs(d['all']['f1']-2./3)<1e-6
