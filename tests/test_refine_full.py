import json, numpy as np, cv2 as cv
from dataset_tools.refine import seed_batch,refine_object,geometry_ok
def test_train_only():
    seeds=seed_batch()
    assert 270<=len(seeds)<=500
    original=json.load(open('outputs/golden/manifest.json'))
    for k,d in seeds.items():
        assert original[int(k[1:5])-1]['split']=='train'
        assert 0<np.min(d['xy'])<=np.max(d['xy'])<1
def test_fit():
    a=json.load(open('tmp/expand/2r4_1.json'))
    tmp=next(d['objects'][0] for d in a if len(d['objects'])==1)
    x,y,X,Y=tmp['b']; gold=np.float32(tmp['q'])
    p={'cls':2,'margin':.95,'xy':((gold-[x,y])/[X-x,Y-y]).tolist(),'seed':False}
    d,why=refine_object(tmp,p)
    assert why=='ok',why
    assert np.max(np.abs(gold-d['q']))<2
    p['seed']=True
    assert refine_object(tmp,p)[0] is None
    assert geometry_ok([d],'2r4_1') is True
