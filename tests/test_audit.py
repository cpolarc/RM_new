from scripts.audit import inspection_strip
def test_review():
    r=dict(id=1,key='2r3_1_0012',objects=[dict(cls=1,q=[[810,704],[899,707],[897,789],[806,786]])])
    a=inspection_strip(r)
    assert a.shape==(268,1472,3)
