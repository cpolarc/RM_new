import numpy as np
import cv2 as cv
import pytest
from collections import Counter
from train_quad.data import ArmorSet
from train_quad.paired import pairs,compose
from train_quad.rectify import class_pair,accept

def test_strict_validation_pairs_and_order():
    ds=ArmorSet('outputs/RM2027_Armor10K','val')
    jobs=pairs(ds)
    assert jobs==pairs(ds) and len(jobs)==288
    assert Counter(j['height'] for j in jobs)=={20:144,40:144}
    assert len({index for j in jobs for index in j['indices']})==576
    combinations=Counter()
    for j in jobs:
        a,b=[int(ds.rows[i][2][0]) for i in j['indices']]
        assert class_pair(a)[1]!=class_pair(b)[1]
        combinations[tuple(sorted([a,b]))]+=1
    assert len(combinations)==36 and set(combinations.values())=={8}
    for job in jobs[::19]:
        im,labels=compose(ds,job)
        assert im.shape==(1080,1920,3)
        assert im.dtype==np.uint8 and 2<=len(labels)<=4
        assert all(accept(x['q']) for x in labels)
        assert len({x['cls'] for x in labels})==2
        for row in labels:
            q=np.array(row['q'])
            assert q.min()>=0 and (q<=[1919,1079]).all()
            assert q[:,0].max()<960 or q[:,0].min()>=960
        assert np.array_equal(compose(ds,job)[0],im)
    ds.split='test'
    with pytest.raises(ValueError):pairs(ds)
    with pytest.raises(ValueError):compose(ds,jobs[0])
