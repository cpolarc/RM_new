from train_quad.data import ArmorSet,letterbox,label_path,invert,target_geometry,shape_for
import numpy as np,json,cv2 as cv
from pathlib import Path
import pytest
root=Path('outputs/RM2027_Armor10K')
def test_shapes():
    assert shape_for(960)==(544,960) and shape_for(1280)==(736,1280)
    with pytest.raises(ValueError):shape_for(965)
def test_io():
    v=ArmorSet(root,'val',960)
    assert len(v)==1320
    assert len(v.real)==1040
    assert len(v.gt)==1320
    for i in (0,37,599,1039,1040,1302):
        img,t,idx=v[i]
        assert img.shape==(544,960,3) and img.dtype==np.uint8
        expected=v.gt[idx]
        assert (t[:,0]>=0).sum()==len(expected)
        for obj,l in zip(expected,t):
            assert int(l[0])==obj['cls']
            xy=invert(l[1:].reshape(4,2),960)
            assert np.max(np.abs(xy-obj['q']))<.0001
    with pytest.raises(ValueError):ArmorSet(root,'test',960,augment=True)
def test_random_layouts():
    a=ArmorSet(root,'train',640,augment=True,seed=552)
    assert len(a)==7360
    for i in range(250):
        _,cls,idx=a[(i,(i*223)%7360,False)]
        assert cls.shape==(4,9)
        assert np.isfinite(cls).all()
        for t in cls[cls[:,0]>=0]:
            q=t[1:].reshape(4,2)
            assert np.all(q>=0) and np.all(q<[640,384])
            assert cv.isContourConvex(q) and cv.contourArea(q,oriented=True)>0
            assert q[1,0]>q[0,0] and q[1,1]<q[2,1]
    z=a[(5,264,True)]
    assert np.array_equal(z[0],a[(5,264,True)][0])
def test_gt_and_split():
    a=ArmorSet(root,'train',960)
    b=ArmorSet(root,'val',960)
    c=ArmorSet(root,'test',960)
    assert set(a.gt).isdisjoint(b.gt) and set(b.gt).isdisjoint(c.gt) and set(a.gt).isdisjoint(c.gt)
    assert sum(len(v) for d in (a,b,c) for v in d.gt.values())==13021
    with pytest.raises(ValueError):ArmorSet(root,'train/../test',640)

def test_ram_decode_equivalence():
    a=ArmorSet(root,'train',640,augment=True)
    a.rows=a.rows[:3]
    src=[a[(7,i,False)] for i in range(3)]
    a.preload(2)
    for i,(img,q,k) in enumerate(src):
        im2,q2,k2=a[(7,i,False)]
        assert np.array_equal(img,im2) and np.array_equal(q,q2) and k==k2
    assert not a.read(1)[0].flags.writeable

def test_scale_balanced_preserves_order_and_coverage():
    from train_quad.data import scale_for_height
    q=np.float32([[[500,440],[570,440],[570,510],[500,510]]])
    assert abs(scale_for_height(q,16.,960)-16/70)<1e-6
    a=ArmorSet(root,'train',960,augment=True,seed=9987,balanced=True)
    with pytest.raises(ValueError):ArmorSet(root,'val',balanced=True)
    j=next(i for i,r in enumerate(a.rows) if r[2][0]==1 and len(r[2])==1)
    heights=[]
    for ep in range(70):
        im,a1,k=a[(ep,j,False)]
        assert im.shape==(544,960,3) and k==a.rows[j][0]
        assert a1[0,0]==1
        for row in a1[a1[:,0]>=0]:
            qp=row[1:].reshape(4,2)
            assert cv.isContourConvex(qp) and cv.contourArea(qp,oriented=True)>0
            assert (qp>=0).all() and (qp<[960,544]).all()
        heights.append(np.linalg.norm(a1[0,1:3]-a1[0,7:9]))
    assert min(heights)<17 and max(heights)>33

def test_exposure_is_training_only_and_keeps_all_labels():
    with pytest.raises(ValueError):
        ArmorSet(root,'val',exposure=True)
    a=ArmorSet(root,'train',960,augment=True,exposure=True,seed=876,balanced=True)
    b=ArmorSet(root,'train',960,augment=True,seed=876,balanced=True)
    dark=0
    for ep in range(18):
        key=(ep,ep,False)
        im,y,i=a[key]
        baseline,t,j=b[key]
        assert im.dtype==np.uint8 and i==j and np.array_equal(y,t)
        assert im.shape==baseline.shape
        assert np.array_equal(a[key][0],im)
        dark+=int(im.mean()<.65*baseline.mean())
    assert dark>=2
