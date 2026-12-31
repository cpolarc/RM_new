from train_quad.verify_model import summarize, compare_detections, check_images
import numpy as np

def test_delta():
    q=np.array([[19.,28],[80.,24],[84.,79],[16.,80]])
    pred={1:[dict(q=q.tolist(),cls=0,score=.91),dict(q=(q+90).tolist(),cls=2,score=.81)],2:[]}
    other={1:[dict(q=(q+90.3).tolist(),cls=2,score=.97),dict(q=(q+.5).tolist(),cls=0,score=.73)],2:[]}
    a=compare_detections(pred,other,.25)
    assert a['pairs']==2 and a['unmatched_a']==a['unmatched_b']==0
    assert abs(a['max_corner_delta_px']-np.sqrt(.5))<1e-5
    assert abs(a['max_score_delta']-.18)<1e-5
    other[1][1]['cls']=4
    b=compare_detections(pred,other,.25)
    assert b['pairs']==1 and b['unmatched_a']==b['unmatched_b']==1
def test_report():
    q=[[19.,28],[80.,24],[84.,79],[16.,80]]
    gt={1:[dict(q=q,cls=0)],2:[dict(q=q,cls=9)]}
    pred={1:[dict(q=q,cls=0,score=.63)],2:[dict(q=q,cls=9,score=.20)]}
    d=summarize(gt,pred,.25,[dict(kind='real',source='a',id=1),dict(kind='blender',source='b',id=2)])
    assert d['scores']['real']['overall']['tp']==1
    assert d['scores']['blender']['overall']['fn']==1
    assert d['diagnostic']['errors'][0]['id']==2
    assert d['sources']['a']['images']==1
    assert d['sizes']['blender_medium']['images']==1
