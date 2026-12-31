from train_quad.video_predict import log_frame, recordings, timepoints
from pathlib import Path
import numpy as np

def test_val_only():
    clips=recordings(Path('outputs/RM2027_Armor10K'),Path.home()/'Downloads/新装甲板视频素材-无声音')
    assert len(clips)==8 and len({c['id'] for c in clips})==8
    assert all(c['path'].is_file() and c['split']=='val' for c in clips)
    assert len(list(timepoints(2.,4.,30)))==120
def test_annotations():
    im=np.zeros((1080,1920,3),np.uint8)
    rows=[dict(q=[[555.,521],[640.,515.],[641.,604.],[553.,601.]],cls=0,score=.9)]
    frame=log_frame(im,rows,1,'2',2.1)
    assert np.any(frame[515:527,548:563]) and not np.any(im)
    assert not np.any(frame[800:])
    assert frame.dtype==np.uint8 and frame.shape==im.shape
    assert not log_frame(im,[],1,'2',2.1)[400:].any()

def test_test_clips_are_disjoint_and_complete():
    root=Path('outputs/RM2027_Armor10K')
    videos=Path.home()/'Downloads/新装甲板视频素材-无声音'
    val=recordings(root,videos)
    test=recordings(root,videos,'test')
    assert len(test)==8 and {int(c['cls']) for c in test}==set(range(8))
    assert not set(c['source'] for c in test).intersection(c['source'] for c in val)
    assert all(c['path'].is_file() and c['split']=='test' for c in test)
    import pytest
    with pytest.raises(ValueError):recordings(root,videos,'train')

def test_video_overlay_states_correct_group_and_no_labels_in_empty_frame():
    im=np.zeros((1080,1920,3),np.uint8)
    a=log_frame(im,[],1,'3',2.1,'test')
    b=log_frame(im,[],1,'3',2.1,'val')
    assert (a[70:111,40:180]!=b[70:111,40:180]).any()
    assert not a[130:].any()
