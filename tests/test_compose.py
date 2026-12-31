import cv2 as cv, numpy as np,json
from pathlib import Path
from sim.compose import post,valid_frame,split_for,compose_frame
from dataset_tools.icon import score_icon
def test_splits():
    from collections import Counter
    assert Counter(split_for(j) for j in range(700))=={'train':560,'val':70,'test':70}
def test_compose():
    for cid in range(8,12):
        f=next(Path('tmp/sim_preview').glob(f'mtl_{cid}_*.json'))
        row=json.load(open(f))
        for seed in range(6):
            target=seed*8+cid
            im,meta=compose_frame(cv.imread(str(f.with_suffix('.png')),-1),row,target,'train')
            assert im.shape==(1080,1920,3)
            assert valid_frame(im,meta)
            assert meta['split']=='train'
            for o in meta['objects']:
                assert 1<np.min(o['q']) and score_icon(im,o['q'],o['cls'])['predicted']==o['cls']
