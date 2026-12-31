from scripts.candidates import process
def test_two():
    r=process(('2b1_1',42,4))
    assert len(r['objects'])==2 and not r['suspect']
    assert r['key']=='2b1_1_0042'
def test_steep():
    r=process(('2r3_1',12,1))
    assert len(r['objects'])==1
    assert not r['suspect']
