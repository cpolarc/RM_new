import cv2 as cv
import numpy as np
from pathlib import Path

from dataset_tools.backgrounds import merge, split_list, make, plans, screen
from scripts.sample import inventory


def test_sources():
    sources=inventory()
    recipes=plans(sources)
    assert set(x.source for x in recipes)=={r['id'] for r in sources}
    assert len(set(item.file for item in recipes))==len(recipes)
    for item in recipes:
        assert item.split==next(r['split'] for r in sources if r['id']==item.source)
        x,y,u,v=item.ground
        assert 0<=x<u<1920 and 0<=y<v<1080
        assert all(p.parent==Path('tmp/frames')/item.source for p in item.inputs)
    assert all(r.source in {'3b1_1','3b1_2'} and r.split=='train' for r in split_list(recipes,{'3b1_1','3b1_2'}))


def test_motion_mask():
    rng=np.random.default_rng(6)
    original=rng.integers(30,160,(1080,1920,3),dtype='uint8')
    a,b=original.copy(),original.copy()
    a[500:800,150:500]=240
    b[500:800,1150:1550]=8
    matched,stats=merge(a,b,900)
    assert np.max(cv.absdiff(matched,original))<=1
    assert stats['shift']==[0,0]
    contaminated=np.zeros((1080,1920,3),dtype=np.uint8)
    contaminated[740:770,500:540]=(200,50,5)
    assert screen(contaminated)
    assert not screen(np.zeros_like(original))


def test_real_sample():
    samples=split_list(plans(inventory()),{'2r1_1','3b3_1','5r3_1'})
    for item in samples:
        image,stats=make(item)
        assert image.shape==(1080,1920,3)
        assert stats['method'] in {'aligned_two_frame','single_crop'}


def test_ground_excludes_visible_ramps_and_rails():
    for row in plans(inventory()):
        x0,y0,x1,y1=row.ground
        if row.source=='3r1_3' and row.kind=='left':
            assert y0>=825
        if row.source.startswith('2') and row.kind=='right':
            assert x1<=1200
        if row.source in {'3r3_2','3r4_1'} and row.kind=='right':
            assert x1<=1020
        if row.source.startswith('5') and row.kind=='close':
            assert x0>=1050 or y1<=800
        if row.source in {'3r3_1','3r4_2'} and row.kind=='wide':
            assert y0>=755


def test_no_mixed_sources():
    from dataclasses import replace
    import pytest
    samples=plans(inventory())
    first=next(x for x in samples if x.kind=='wide')
    cross=next(x for x in samples if x.split!=first.split)
    with pytest.raises(ValueError,match='different videos'):
        make(replace(first,inputs=(first.inputs[0],cross.inputs[0])))
