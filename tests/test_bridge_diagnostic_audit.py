import numpy as np
import pytest
from integration.diagnostic_audit import verify_pose, verify_extra, stats


def ideal():
    q=[[908.5,494.5],[1010.5,494.5],[1010.5,584.5],[908.5,584.5]]
    pose=dict(range_m=1.,yaw_deg=0.,pitch_deg=0.,roll_deg=0.,mean_error_px=0.,
              axes=[[959.5,539.5],[995.5,539.5],[959.5,575.5],[959.5,539.5]],gap_px=0.,reprojected=q)
    return dict(camera=dict(kind='estimated',focal_px=1000.), pose=[pose],
        pose_ms=.3, fire_command=None,vehicles=[],vehicle_panels=[],car_ms=98.,
        tdt=[dict(points=q)], predictions=[dict(q=q)], source='clip1',section=1)


def test_pose_audit_reprojects_and_accepts_null():
    a=ideal()
    verify_pose(a['pose'][0],a['predictions'][0]['q'],1000.)
    verify_extra([a])
    a['pose']=[None]
    verify_extra([a])
    assert stats([a])['solved']==0


@pytest.mark.parametrize('key,value',[
    ('range_m',1.01),('yaw_deg',30),('pitch_deg',-20),('roll_deg',-10),('range_m',np.nan),
    ('mean_error_px',.1),('gap_px',-1.),('axes',[[0,0]]*4),('reprojected',[[0,0]]*4)])
def test_pose_audit_does_not_trust_log(key,value):
    a=ideal()
    a['pose'][0][key]=value
    with pytest.raises(ValueError):
        verify_extra([a])


def test_diagnostic_audit_no_fabricated_fire_or_car():
    for k,v in [('fire_command', False),('vehicle_panels', [[1]]),('pose_ms',-1.),('pose',[])]:
        with pytest.raises(ValueError):
            verify_extra([dict(ideal(),**{k:v})])
    a=ideal()
    del a['fire_command']
    with pytest.raises(ValueError):
        verify_extra([a])


def test_reprojection_uses_reported_pitch_and_checks_alternate():
    a=ideal()
    a['camera']['pitch_m']=.0065
    a['pose'][0]['range_m']=6.5/6.
    delta=36*6/6.5
    a['pose'][0]['axes'][1][0]=959.5+delta
    a['pose'][0]['axes'][2][1]=539.5+delta
    verify_extra([a])
    a['solutions']=[dict(a['pose'][0],alternate=dict(a['pose'][0],range_m=8.))]
    with pytest.raises(ValueError):
        verify_extra([a])
