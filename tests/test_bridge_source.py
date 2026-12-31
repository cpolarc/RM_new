import json
from types import SimpleNamespace

import numpy as np
import pytest
from integration import real2027
from integration.source import verify_vehicle, signature


def test_cache_is_frozen_to_the_same_frame():
    bgr = np.zeros((4, 5, 3), dtype='uint8')
    row = dict(source='2r4_1', source_s=2.1, pixels=signature(bgr), vehicles=[], car_ms=25.)
    verify_vehicle(row, bgr, '2r4_1', 2.1)
    for name, value in [('source', '3r4_2'), ('source_s', 2.101), ('car_ms', -1), ('pixels', 'bad')]:
        with pytest.raises(ValueError):
            verify_vehicle({**row, name:value}, bgr, '2r4_1', 2.1)
    bgr[1,2,2]=1
    with pytest.raises(ValueError):
        verify_vehicle(row,bgr,'2r4_1',2.1)


def test_replay_skips_unrun_vehicle_only_on_validation(tmp_path,monkeypatch):
    bgr=np.zeros((4,5,3),dtype='uint8')
    row=dict(section=1,source='a',source_s=2.1,pixels=signature(bgr),vehicles=[],car_ms=None)
    log=tmp_path/'frames.jsonl'
    log.write_text(json.dumps(row)+'\n')
    args=SimpleNamespace(data=None,videos=None,log=log,out=None,split='val')
    monkeypatch.setattr(real2027,'samples',lambda *a:[(1,dict(id='a'),2.1,bgr)])
    seen=[]
    monkeypatch.setattr(real2027,'record',lambda stream,*a:seen.extend(stream))
    real2027.replay(args)
    assert len(seen)==1 and seen[0][1]==row
    args.split='test'
    with pytest.raises(ValueError):
        real2027.replay(args)


def test_missing_car_opt_in_preserves_frame_and_cache_checks():
    bgr=np.zeros((4,5,3),dtype='uint8')
    row=dict(source='a',source_s=2.1,pixels=signature(bgr),vehicles=[],car_ms=None)
    with pytest.raises(ValueError):
        verify_vehicle(row,bgr,'a',2.1)
    for change in [dict(source='b'),dict(source_s=2.2),dict(source_s=np.nan),dict(pixels='bad'),
                   dict(vehicles=[{}]),dict(vehicle_model='model'),dict(vehicle_panels=[[1]]),
                   dict(car_ms=-1),dict(car_ms=np.inf)]:
        with pytest.raises(ValueError):
            verify_vehicle({**row,**change},bgr,'a',2.1,allow_missing_car=True)
