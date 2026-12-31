from dataset_tools.sample import time_s, original_slot, fps_for, exclude, job_list
from scripts.sample import inventory

def test_sample_grid():
    for n in [20,28,36]:
        for k in range(120):
            j=k*(n//4)+(n//4)//2
            assert original_slot(j,n)==k
            assert original_slot(j+1,n) is None
            assert time_s(j,n)==(k+.5)/4

def test_sources():
    assert len(inventory())==38
    assert all(fps_for(r['id'])%8==4 for r in inventory())
    assert exclude('3b1_2',424,20)
    assert not exclude('3b1_2',425,20)
    assert not exclude('3b1_1',0,20)
    jobs=job_list()
    assert len(jobs)==38 and len({r['id'] for r in jobs})==38
