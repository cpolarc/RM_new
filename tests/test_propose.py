from dataset_tools.propose import propose, suspicious, blocked
import json,numpy as np,cv2 as cv
def test_golden():
    rows=json.load(open('outputs/golden/manifest.json'))
    for c in range(8):
        for dist in '235':
            r=next(r for r in rows if r['objects'][0]['cls']==c and r['file'][7]==dist)
            x=cv.imread('outputs/golden/'+r['file'])
            ds,missing=propose(x,r['file'][7:12],c)
            assert len(ds)>=len(r['objects']),r['file']
            for orig in r['objects']:
                assert min(np.linalg.norm(np.float32(d['q'])-orig['q'],axis=1).mean() for d in ds)<1.5
def test_missing():
    ds=[dict(q=np.float32([[220,270],[280,270],[280,330],[220,330]]),height=60)]
    assert suspicious(ds,[[380,273,35,60,170,460]])
    assert not suspicious(ds,[[230,270,30,60,200,760],[800,310,30,60,210,470]])
def test_blocked():
    index=blocked()
    assert len(index)>=500+210
    assert '5r1_1_t00622' in index
