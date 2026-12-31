from dataset_tools.motion import slots,occupied,get_frames
def test_different_selections():
    for v in ('3b1_1','3b1_2','2b4_1','3r7_3','3b7_4'):
        ids=slots(v)
        assert len(ids)>3 and len(ids)==len(set(ids))
        assert not set(ids).intersection(occupied(v))
        assert min(ids)>=0 and max(ids)<len(get_frames(v))
        if v.endswith('b1_2'):assert min(ids)>2500
