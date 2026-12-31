from pathlib import Path
import json
import numpy as np
import pytest

from integration.hud import display, board_summary
from integration.capture import images
from integration.bench_metrics import match_frame


def test_explicit_simulator_display_states():
    row=dict(matches=[None],objects=[],pose=[None])
    assert board_summary(row,0)['state']=='unmatched'
    row['objects']=[dict(cls=10,range_m=2.71)]
    row['matches'][0]=dict(gt_index=0,same_class=False,corner_px=.5,normal_error_deg=None,range_error_cm=None)
    assert board_summary(row,0)['state']=='class_error'
    assert board_summary(row,0)['reference']=='2.710 m'
    row['matches'][0]['same_class']=True
    assert board_summary(row,0)['state']=='no_pose'
    row['pose']=[dict(range_m=2.69)]
    row['matches'][0].update(normal_error_deg=1.2,range_error_cm=2.)
    assert board_summary(row,0)['state']=='ok'
    assert board_summary(row,0)['difference']=='2.0 cm'


def test_no_phantom_truth_on_real():
    assert board_summary(dict(predictions=[],pose=[]),0) is None


def test_no_panels_in_simulation():
    if not Path('/System/Library/Fonts/STHeiti Medium.ttc').is_file():
        pytest.skip('macOS font')
    row=dict(fire_command=None,tdt=[],fyt=[],predictions=[],solutions=[],pose=[],chosen_by=[],
             objects=[],matches=[],section=15,source='scene_15',time_s=56.01,board_2027=[],
             camera=dict(kind='simulation',focal_px=1800),car_ms=18.3,inference_ms=4.1,pose_ms=0.,
             vehicle_panels=[],vehicles=[])
    raw=np.full((1080,1920,3),128,np.uint8)
    out=display(raw,row)
    assert np.ptp(out[:300,0:1000])>100
    assert np.array_equal(out[600:,:,:],raw[600:,:,:])


def test_callouts_avoid_front_board_and_shared_regions():
    from integration.hud import place_tag, tags_cross
    reserved=[(0,0,1920,386),(955,535,965,545),(1000,610,1059,675),(1066,729,1087,755)]
    other=place_tag(reserved[-2],156,34,reserved)
    b=place_tag(reserved[-1],235,34,reserved+[other])
    miss=place_tag((984,630,1036,661),220,34,reserved+[other,b],below=True)
    for idx,c in enumerate([other,b,miss]):
        assert not any(tags_cross(c,box) for box in reserved+[other,b,miss][:idx])
        assert 4<=c[0]<c[2]<=1916 and 4<=c[1]<c[3]<=1076


@pytest.mark.parametrize('x,y',[(1,100),(1890,400),(915,600),(1876,1051)])
def test_callouts_stay_on_image_in_dense_frames(x,y):
    from integration.hud import place_tag,tags_cross
    boxes=[(0,0,1920,386),(x,y,x+22,y+27)]
    for i in range(8):
        tag=place_tag(boxes[1],186,34,boxes,below=bool(i%2))
        assert all(not tags_cross(tag,a) for a in boxes)
        assert tag[0]>=4 and tag[2]<=1916 and tag[1]>=393 and tag[3]<=1076
        boxes.append(tag)
