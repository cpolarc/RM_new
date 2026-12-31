import numpy as np
import pytest
from integration.capture import optics, frame_ids, observation_camera, capture_car


def test_camera_response_is_identical_without_any_class_or_geometry():
    bgr=np.zeros((72,128,3),np.uint8)
    bgr[21,32,2]=255
    bgr[50,95,0]=255
    before=bgr.copy()
    result=optics(bgr)
    assert result.dtype==np.uint8 and result.shape==bgr.shape
    assert 0<result[21,34,2]<result[21,32,2]
    assert result[21,32,2]==result[50,95,0]
    np.testing.assert_array_equal(result,optics(before))
    np.testing.assert_array_equal(before,bgr)


def test_capture_separates_optical_calibration_from_labels_and_location():
    camera={'kind':'simulation','focal_px':1500,'eye_world':[1.,3.,2.],
        'cv_from_world':[[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]],
        'center_px':[959.5,539.5],'pitch_m':.0065,'distortion':[0.]*5}
    obj=observation_camera(camera)
    assert obj==dict(kind='simulation',focal_px=1500,up_camera=[0.,-1.,0.],pitch_m=.0065)
    for error in [dict(focal_px=-10),dict(center_px=[960,540]),dict(distortion=[.1,0,0,0,0]),
                  dict(cv_from_world=[[1.,0.,0.]]*3),dict(pitch_m=.006)]:
        with pytest.raises(ValueError):
            observation_camera(dict(camera,**error))


def test_frame_ids_unique_and_sorted(tmp_path):
    p=tmp_path/'01'
    p.mkdir()
    for name in ('0021','0017'):
        (p/f'{name}.png').touch()
        (p/f'{name}.json').touch()
    got=list(frame_ids(tmp_path,partial=True))
    assert got==[(1,17),(1,21)]
    with pytest.raises(ValueError):
        list(frame_ids(tmp_path))


def test_vehicle_cache_input_only():
    image=np.zeros((1080,1920,3),np.uint8)
    def detector(im):
        assert im is image
        return []
    v=capture_car(detector,image,2,5,'cuda')
    assert v['section']==2 and v['source_s']==pytest.approx(5/30)
    assert v['vehicles']==[] and 'objects' not in v
    assert len(v['pixels'])==64 and v['source']=='scene_02'


def test_linear_sensor_highlight_range():
    from integration.capture import develop_linear
    image=np.full((64,112,3),2048,np.uint16)
    image[32,55:57]=[1024,4096,32768]
    image[3:8,15:25]=9500
    after=develop_linear(image)
    assert after.dtype==np.uint8 and 95<after[48,3,0]<150
    assert after[32,56,2]>225
    assert after[5,19,0]<253
    assert np.all(after[5,19]==after[5,19,0])
    with pytest.raises(ValueError):
        develop_linear(image.astype(np.uint8))


@pytest.mark.parametrize('no_optics',[True,False])
def test_linear16_prepare_respects_optics_and_keeps_exposure(tmp_path,monkeypatch,no_optics):
    from hashlib import sha256
    import json
    import sys
    from pathlib import Path
    from integration import capture

    raw=tmp_path/'raw'/'01'
    raw.mkdir(parents=True)
    stream=tmp_path/'stream'
    (raw/'0000.png').touch()
    camera=dict(kind='simulation',focal_px=1800.,cv_from_world=np.eye(3).tolist(),
                center_px=[959.5,539.5],distortion=[0]*5,pitch_m=.0065)
    gt=dict(section=1,frame=0,source_s=0.,camera=camera,sha256=sha256(b'').hexdigest(),
            render=dict(raw='linear16'))
    (raw/'0000.json').write_text(json.dumps(gt))
    image=np.zeros((32,48,3),np.uint16)
    image[16,24]=[100,2048,65535]
    # Measure the actual pre-JPEG response, independent of codec rounding.
    saved=[]
    def save(name,pixels,params):
        saved.append(pixels.copy())
        Path(name).touch()
        return True
    monkeypatch.setattr(capture.cv,'imread',lambda name,flags:image)
    monkeypatch.setattr(capture.cv,'imwrite',save)
    monkeypatch.setattr(capture.cv,'setNumThreads',lambda n:None)
    monkeypatch.setattr(capture,'_unpack',lambda path:saved[0])
    argv=['capture','--stream',str(stream),'prepare','--raw',str(raw.parent),'--partial']
    monkeypatch.setattr(sys,'argv',argv+(['--no-optics'] if no_optics else []))
    capture.main()
    assert json.loads((stream/'sensor.jsonl').read_text())['optics'] is (not no_optics)
    if no_optics:
        expected=np.full(image.shape,4,np.uint8)
        expected[16,24]=[28,122,255]
        np.testing.assert_array_equal(saved[0],expected)
    else:
        np.testing.assert_array_equal(saved[0],capture.develop_linear(image))
        assert saved[0][16,25,2]>4
