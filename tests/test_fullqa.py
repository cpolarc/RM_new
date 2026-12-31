from dataset_tools.contact import real_tile, sheet, sim_tile, batch, page_paths
from dataset_tools.select import hydrate
import cv2 as cv, json, numpy as np
from pathlib import Path
def test_tile():
    rows=[hydrate(r) for r in json.load(open('outputs/golden/manifest.json'))[:20]]
    for i,r in enumerate(rows,501): r['audit_id']=i
    out=sheet(rows,real_tile)
    assert out.shape==(1400,1360,3) and out.std()>10
    im=sim_tile((10223,Path('tmp/pilot/08_0008.json')))
    assert im.shape==(140,680,3)
def test_batch():
    assert batch(501,0)==(501,850)
    assert batch(501,19)==(7151,7500)
    assert len(page_paths('real',1))==18
