import json

import numpy as np
import pytest

from integration.compare import motion, compare_original, without_up, review_stats


def obs(x=0,cls=1,yaw=0.,src='test',sec=0.):
    q=[[x,100],[x+30,100],[x+30,150],[x,150]]
    pose=dict(pitch_deg=-15.,yaw_deg=yaw,roll_deg=0.,range_m=4.,
              gap_px=None,mean_error_px=0.)
    return dict(source=src,source_s=sec,time_s=sec,pixels='a',
                camera=dict(up_camera=[0,-1,0]),predictions=[dict(q=q,cls=cls,score=.9)],
                board_2027=[dict(review=None,vehicle_id=-1)],pose=[pose],
                solutions=[dict(pose,alternate=None)],chosen_by=['reprojection'])


def test_fixed_pairs_only():
    r=[obs(),obs(10,yaw=40.,sec=.03),obs(21,sec=.06),obs(21,cls=3,sec=.09),
       obs(21,src='other',sec=.12),obs(21,src='other',sec=.35)]
    s=motion(r)
    assert s['pose']['n']==1 and s['pose']['over_30']==1 and s['pose']['p95']>30
    assert s['solutions']==s['pose']
    assert motion(r,.25)['pose']['n']==2


def test_fixed_baseline_and_initial_review():
    r=obs()
    s=obs(cls=3)
    s['board_2027'][0]['review']=dict(initial_cls=1,initial_score=.9,
                                        adopted=True,proposal=s['predictions'][0])
    assert compare_original([s],[r])==1
    a=review_stats([s],[3])
    assert a['adopted']==a['before_conflicts']==1 and a['after_conflicts']==0
    assert a['corrections'][0]['frame']==0
    s['predictions'][0]['q'][1][0]+=.01
    with pytest.raises(ValueError):
        compare_original([s],[r])


def test_without_up_experiment_is_blind_and_never_changes_original():
    rows=[obs(),obs(sec=.04)]
    saved=json.dumps(rows)
    out=list(without_up(rows))
    assert all(set(item)=={'source','source_s','predictions','pose','chosen_by'} for item in out)
    assert saved==json.dumps(rows)
    assert out[0]['pose']==rows[0]['pose']
