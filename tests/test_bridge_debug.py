import json
from pathlib import Path
import numpy as np
import pytest

from integration.debug import camera_for, enrich, pair_vehicles, record
from integration.hud import display, patch_views, width

SCALES = {"focal_px":{"15":1500., "24":1800.}, "panel_m":[.102,.09], "reference_px":[1920,1080]}


def sample():
    q = [[928,513],[989,513],[989,567],[928,567]]
    return dict(predictions=[dict(q=q, score=.91, cls=2)],
        tdt=[dict(box=[928,513,989,567], color=2, cls=2, points=q)],
        fyt=[dict(landmarks=[q[3],[928,540],q[0],q[1],[989,540],q[2]],number='4',color=0,confidence=.91)],
        inference_ms=12.,source='a',source_s=2.1, time_s=0., section=1,
        car_ms=150.,vehicles=[dict(box=[500,400,1010,800],score=.88)])


class Solver:
    def panel_view(self,marks,f):
        assert len(marks)==6 and f==1800.
        return {'range_m':3., 'mean_error_px':.1, 'gap_px':.01, 'yaw_deg':30.,'pitch_deg':5.,
                'roll_deg':2., 'axes':[[959,540],[980,540],[959,560],[950,540]],
                'reprojected':[marks[i] for i in (2,3,5,0)]}


def test_scale_lens_uses_no_test_distance():
    a=camera_for("焦距24mm、距离≈2m、样例/a", SCALES)
    b=camera_for("焦距24mm、距离≈3m、样例/b", SCALES)
    assert a['focal_px']==b['focal_px']==1800 and a['nominal_m']==2 and b['nominal_m']==3
    assert a['kind']=='estimated'
    for bad in ['a','焦距48mm、距离≈2m']:
        with pytest.raises(ValueError):
            camera_for(bad,SCALES)
    with pytest.raises(ValueError):
        camera_for("焦距24mm、距离≈2m、样例/a",dict(SCALES,panel_m=[.133,.055]))


def test_panel_estimation_and_absence_of_command_and_truth():
    a=sample()
    a['vehicles'].append(dict(box=[4,5,44,70],score=.81))
    out=enrich(Solver(),a,camera_for("焦距24mm、距离≈2m、样例/a", SCALES))
    assert out['fire_command'] is None and 'truth' not in out
    assert len(out['pose'])==1 and out['pose'][0]['range_m']==3.
    assert pair_vehicles(out['vehicles'],out['tdt'])==[[0],[]]
    assert out['vehicle_panels']==[[0],[]]
    assert out['camera']['nominal_m']==2
    json.dumps(out, allow_nan=False)


def test_missing_and_ambiguous_do_not_drop_detections():
    class Missing:
        def panel_view(self,*_):
            return None
    row=enrich(Missing(),sample(),camera_for("焦距24mm、距离≈3m、样例/a",SCALES))
    assert row['pose']==[None] and len(row['tdt'])==1
    row.update(tdt=[], fyt=[],predictions=[])
    empty=enrich(Missing(),row,row['camera'])
    assert empty['pose']==[] and empty['vehicle_panels']==[[]]


def test_rectified_binary_and_roi_come_from_image():
    source=np.zeros((1080,1920,3),np.uint8)
    source[527:548,950:970]=[50,20,249]
    p=sample()
    roi,binary=patch_views(source,np.array(p['predictions'][0]['q']))
    assert roi.ndim==3 and roi.shape==binary.shape
    assert set(np.unique(binary))=={0,255}
    assert roi[roi.shape[0]//2,roi.shape[1]//2,2]>240


@pytest.mark.skipif(not Path('/System/Library/Fonts/STHeiti Medium.ttc').is_file(),reason='macOS font')
def test_replay_pixels_and_ranges():
    original=np.full((1080,1920,3),72,'uint8')
    for missing in (False,True):
        data=sample()
        if missing:
            data.update(tdt=[],predictions=[],fyt=[])
        row=enrich(Solver(),data,camera_for("焦距24mm、距离≈3m、样例/a",SCALES))
        out=display(original,row)
        assert out.shape==original.shape and out.dtype==original.dtype
        assert not np.array_equal(out[:300],original[:300])
        assert np.all(original==72) and np.all(out[-50:]==72)
    assert 0 < width('实拍回放',24) <= 105


def test_record_fails_closed(tmp_path):
    with pytest.raises((OSError, ValueError)):
        record([],tmp_path/'bad.mp4',0,8,240)
