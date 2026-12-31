from pathlib import Path
import cv2 as cv
import numpy as np
import pytest
from train_quad.rectify import (CANONICAL, REFERENCE, SIDE, class_pair, class_number,
    warp, project, jitter, refine, negatives, PatchSet, pack_view, stack_rois, accept)
from train_quad import NAMES
from train_quad.data import ArmorSet

def test_class_codes():
    assert class_pair(0)==(0,0) and class_pair(7)==(3,1) and class_pair(8)==(4,0)
    assert class_pair(9)==(5,0) and class_pair(10)==(4,1) and class_pair(11)==(5,1)
    for i in range(len(NAMES)): assert class_number(*class_pair(i))==i
    with pytest.raises(ValueError):class_pair(12)
    with pytest.raises(ValueError):class_number(-1,0)
def test_transform():
    q=np.float32([[10.,12.],[47.,22.],[43.,65.],[17.,56.]])
    im=np.random.default_rng(4).integers(0,256,size=(80,80,3),dtype=np.uint8)
    crop,h=warp(im,q)
    assert crop.shape==(SIDE,SIDE,3) and crop.dtype==np.uint8
    assert np.allclose(project(CANONICAL,h),q)
    assert np.allclose(refine(q,np.zeros(8),h),q)
    diff=np.float32([[.01,-.02],[.02,.01],[.01,.02],[-.01,.01]])
    true=project(CANONICAL+diff*36,h)
    assert np.allclose(refine(q,diff.ravel(),h),true,atol=1e-4)
    assert np.allclose(refine(q,np.full(8,.95),h),q)
    assert accept(q) and not accept(np.zeros((4,2)))
def test_negative():
    im=np.zeros((1080,1920,3),np.uint8)
    q=np.array([[[300.,230.],[350.,238.],[349.,284.],[299.,280.]]],np.float32)
    for i in range(80):
        r=negatives(im,q,np.random.default_rng(i))
        assert r.shape==(4,2) and r.min()>0 and r[:,0].max()<1920 and r[:,1].max()<1080
        assert cv.intersectConvexConvex(q[0],r)[0]==0.
def test_pack(tmp_path):
    d=ArmorSet('outputs/RM2027_Armor10K','train')
    d.rows=d.rows[:8]
    p=tmp_path/'train.npz'
    pack_view(d,p,2)
    train=PatchSet(p,augment=True,seed=17)
    assert len(train)==sum(len(c) for _,_,c,_ in d.rows)+len(d.rows)
    for i in range(len(train)):
        im,y,z,q=train[(3,i,False)]
        assert im.shape==(SIDE,SIDE,3) and im.dtype==np.uint8
        assert 0<=y<=6 and z in (0,1,-1)
        assert q.shape==(8,) and np.isfinite(q).all() and np.max(np.abs(q))<.24
        assert np.array_equal(train[(3,i,False)][0],im)
    d.split='test'
    with pytest.raises(ValueError):pack_view(d,p,1)
def test_stack():
    q=[[10.,12.],[47.,22.],[43.,65.],[17.,56.]]
    im=np.zeros((80,80,3),np.uint8);im[:,:,2]=255
    rows=[dict(q=q,score=s,cls=0) for s in (.94,.03,.002)]
    crops,which,h=stack_rois(im,rows,floor=.02)
    assert tuple(crops.shape)==(2,3,SIDE,SIDE) and which==[0,1] and len(h)==2
    assert crops[0,0,20,20]>0.9 and crops[0,2,20,20]<-.9
    assert len(stack_rois(im,[])[1])==0

def test_fusion():
    from train_quad.rectify import fuse_patches
    q=np.float32([[10.,12.],[47.,22.],[43.,65.],[17.,56.]])
    im=np.zeros((80,80,3),np.uint8)
    rows=[dict(q=q.tolist(),score=s,cls=0) for s in (.9,.88,.004)]
    _,which,h=stack_rois(im,rows)
    out=np.zeros((2,17),np.float32)
    out[0,3]=8;out[0,8]=7;out[0,9:]=.01
    out[1,6]=12
    v=fuse_patches(rows,which,h,out,(80,80),.5)
    assert v[0]['cls']==7 and v[0]['score']>.88
    assert 0<np.mean(np.array(v[0]['q'])-q)<.5
    assert v[1]['score']<.01 or v[1]==rows[2]
    assert rows[0]['cls']==0 and np.allclose(rows[0]['q'],q)
    assert fuse_patches(rows,[],[],None,(80,80),0)==rows

def test_cache_digest_and_binding(tmp_path):
    from train_quad.rectify import cache_signature,verify_cache
    d=ArmorSet('outputs/RM2027_Armor10K','train')
    d.rows=d.rows[:3]
    p=tmp_path/'train.npz'
    pack_view(d,p,1)
    a=PatchSet(p,augment=True)
    verify_cache(a,d)
    assert a.signature==cache_signature(d)
    d.rows[0][3][0,0,0]+=.9
    assert a.signature!=cache_signature(d)
    with pytest.raises(ValueError):verify_cache(a,d)
