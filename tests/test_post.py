from train_quad.post import suppress, score_groups, objective
from train_quad.data import target_geometry
import numpy as np
def test_nms():
    src=np.array([[100.,100],[145,100],[140,150],[99,145]])
    _,o,s=target_geometry(960)
    pts=((src+.5)*s-.5+o).ravel()
    lines=np.zeros((4,20),np.float32)
    lines[0,:8]=pts;lines[0,8]=.9
    lines[1,:8]=pts+1;lines[1,8]=.65
    lines[2,:8]=pts-1;lines[2,11]=.55
    lines[3,:8]=pts+100;lines[3,19]=.78
    out=suppress(lines,960,conf=.25,merge=False)
    assert len(out)==2 and out[0]['cls']==0 and out[1]['cls']==11
    assert np.allclose(out[0]['q'],src,atol=.0001)
    merged=suppress(lines,960,conf=.25,merge=True)
    assert 0<(np.asarray(merged[0]['q'])-src).mean()<1.
    assert not suppress(lines,960,conf=.95)
def test_metrics():
    gold={1:[dict(cls=0,q=[[0,0],[50,0],[50,50],[0,50]])],2:[dict(cls=9,q=[[0,0],[50,0],[50,50],[0,50]])]}
    pred={i:[dict(o,score=.93) for o in obs] for i,obs in gold.items()}
    s=score_groups(gold,pred)
    assert s['real']['overall']['tp']==s['blender']['overall']['tp']==1
    assert abs(objective(s)-1)<1e-6
    assert objective(score_groups(gold,{}))==0
