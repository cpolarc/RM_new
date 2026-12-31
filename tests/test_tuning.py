from train_quad.extra_patches import ExtraSet,check_package
from train_quad.data import ArmorSet
from train_quad.rectify import PatchSet,pack_view
from train_quad import NAMES
import numpy as np, pytest

def test_no_labelled_geometry(tmp_path):
    d=ArmorSet('outputs/RM2027_Armor10K','train')
    d.rows=d.rows[:3]
    base=tmp_path/'base.npz'
    pack_view(d,base,2)
    train=PatchSet(base,True)
    extra=tmp_path/'extra.npz'
    kw=dict(patches=train.patches[:2],cls=np.int16([5,-1]),split='train',scope='classification_only',names=NAMES)
    np.savez(extra,**kw)
    joint=ExtraSet(train,extra,neg_copies=2)
    assert len(joint)==len(train)+3
    assert joint[(7,0,False)][-1]==1
    x,g,c,offset,mask=joint[(4,len(train),False)]
    assert mask==0 and g==1 and c==1
    assert joint[(7,len(train)+1,False)][-1]==0
    kw['split']='test'
    np.savez(extra,**kw)
    with pytest.raises(ValueError):ExtraSet(train,extra)
    with pytest.raises(ValueError):check_package(extra,'invalid')
