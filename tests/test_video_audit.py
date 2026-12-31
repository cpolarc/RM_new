from pathlib import Path
from copy import deepcopy
import pytest
from delivery.video_audit import validate_rows, audit_container
from train_quad.video_predict import recordings
from train_quad.motion_eval import report_events
import json

demo=Path('outputs/current_detection/RM2027_实拍检测_8类.mp4')
def test_frame_identity_and_counts():
    sources=recordings(Path('outputs/RM2027_Armor10K'),Path('unused'))
    rows=[json.loads(s) for s in demo.with_suffix('.jsonl').read_text().splitlines()]
    doc=validate_rows(rows,sources,.15,2.1,4,30)
    assert doc['summary']['frames']==960 and doc['summary']['empty']==2
    assert doc['summary']['mismatch']==8 and len(doc['sources'])==8
    assert sum(r['mismatch'] for r in doc['sources'])==8
    assert all(len(r['mismatch_cases'])==r['mismatch'] for r in doc['sources'])
    with pytest.raises(ValueError):validate_rows(rows[:-1],sources,.15,2.1,4,30)
    for k,v in [('source_s',-1),('time_s',2),('source','missing')]:
        altered=deepcopy(rows)
        altered[3][k]=v
        with pytest.raises(ValueError):validate_rows(altered,sources,.15,2.1,4,30)
    altered=deepcopy(rows)
    altered[0]['predictions'][0]['q'][0][0]=-100.
    with pytest.raises(ValueError):validate_rows(altered,sources,.15,2.1,4,30)
def test_h264_check(tmp_path):
    data=tmp_path/'unrelated.mp4'
    data.write_bytes(b'not H264 video')
    with pytest.raises(ValueError):audit_container(data,960,30)
