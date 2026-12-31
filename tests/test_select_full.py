import numpy as np,json
from dataset_tools.select import hydrate, selection,fetch,source_frame
from dataset_tools.frameid import attach
def test_source():
    rows=attach(json.load(open('outputs/golden/manifest.json')))
    golden=[hydrate(r) for r in rows]
    for r,x in zip(rows,golden):
        assert x['f']==r['frame_index']
        assert x['path']=='outputs/golden/'+r['file']
        assert x['t']==r['pts_s']
        assert x['split']==r['split'] and x['cls']==r['objects'][0]['cls']
    assert len(set((r['v'],r['f']) for r in golden))==500
def test_selection():
    rows=fetch(extra=False)
    original=[r for r in rows if r['golden']>0]
    assert len(original)==500
    a=selection(rows,goals=[150,65,45],reserve=5)
    assert len(a)==(260+15)*8
    assert len(set(r['key'] for r in a))==len(a)
    assert len(set((r['v'],r['f']) for r in a))==len(a)
    assert sum(1 for r in a if r['golden'])==500
    assert all(r['golden']==i for i,r in enumerate(a[:500],1))
    assert sum(1 for r in a if r['reserve'])==8*15
def test_specific():
    v='5r1_1'
    assert source_frame(f'{v}_0124')==source_frame(f'{v}_t00622')
