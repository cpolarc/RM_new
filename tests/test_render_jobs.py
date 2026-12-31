from sim.acquire import job_seed,role
def test_seeds_and_splits():
    assert len({job_seed(c,j,k) for c in range(8,12) for j in range(700) for k in (0,1,2,3,20,30)})==4*700*6
    for c in range(8,12):
        for k in (8,9):
            a=[role(c,j)[0] for j in range(k,700,10)]
            assert 9<sum(a)<39
