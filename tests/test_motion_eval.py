from train_quad.motion_eval import report_events, sample_video, side_ratio
import numpy as np
import pytest
from pathlib import Path
from train_quad.video_predict import recordings

def test_eval():
    q=[[10,10],[40,10],[40,70],[10,70]]
    assert abs(side_ratio(q)-.5)<1e-6
    good=dict(q=q,cls=4,score=.89)
    bad=dict(q=q,cls=8,score=.25)
    seq=[dict(source='a',time_s=i/30,source_s=2.1+i/30,predictions=v) for i,v in enumerate([[bad],[bad,good],[],[good]])]
    stats=report_events(seq,{'a':4},.2)
    assert stats['frames']==4 and stats['empty']==1 and stats['missing_expected']==2
    assert stats['mismatch']==2 and stats['mismatch_frames']==2 and stats['longest_missing']==1
    assert stats['same_class_rows']==2
    stats=report_events(seq,{'a':4},.3)
    assert stats['mismatch']==0 and stats['missing_expected']==2 and stats['empty']==2
def test_frames():
    src=recordings(Path('outputs/RM2027_Armor10K'),Path.home()/'Downloads/新装甲板视频素材-无声音')[0]
    images=list(sample_video(src,2.1,.2,30))
    assert len(images)==6
    assert all(abs(t-2.1-j/30)<.02 and im.shape==(1080,1920,3) and im.std()>15 for j,(t,im) in enumerate(images))
    with pytest.raises(ValueError):list(sample_video({**src,'split':'test'},2.1,.2,30))
