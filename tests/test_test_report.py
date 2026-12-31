import base64
from pathlib import Path
import cv2 as cv
import numpy as np
from delivery.review_report import grouped_examples, crop_record, html_page
from train_quad.data import ArmorSet

def test_field_examples():
    d=ArmorSet('outputs/RM2027_Armor10K','val')
    predictions={k:[dict(r,score=.99) for r in v] for k,v in d.gt.items()}
    key=next(iter(d.gt))
    predictions[key][0]['cls']=11
    selected=grouped_examples(d,predictions,.25)
    assert set(selected)==set(range(12))
    assert selected[d.gt[key][0]['cls']][0]['kind']=='错类'
    assert all(len(items)>=2 for items in selected.values())
    example=crop_record(d,selected[4][1])
    img=cv.imdecode(np.frombuffer(base64.b64decode(example['image'].split(',')[1]),np.uint8),cv.IMREAD_COLOR)
    assert img.shape[0]>=60 and img.shape[1]>=60
    assert np.allclose(example['gt_q'],example['q'])
    assert np.all(np.asarray(example['q'])>=0)
def test_no_html_break():
    out=html_page({'source':'</script><script>unsafe()</script>'})
    assert '</script><script>unsafe()' not in out and '<html' in out

def test_playback_metadata_uses_matching_audit():
    import pytest
    import json
    from delivery.review_report import playback
    root=Path('outputs/RM2027_Armor11')
    video=root/'demo/RM2027_四角检测_独立测试.mp4'
    model=json.loads((root/'release.json').read_text())['model']
    view=playback(video,model,'test')
    assert view['file']=='demo/'+video.name
    assert view['frames']==1440 and len(view['events'])==3
    assert [e['frame'] for e in view['events']]==[1283,1285,1317]
    assert [e['pred'] for e in view['events']]==[1,8,1]
    with pytest.raises(ValueError):playback(video,{**model,'sha256':'mismatch'},'test')
    with pytest.raises(ValueError):playback(video,model,'val')
