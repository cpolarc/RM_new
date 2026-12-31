import pytest
from scripts.release import replace, label_line
def test_replacement():
    r=[dict(id=1,key='5b7_1_0004'),dict(id=2,key='5b7_1_0011')]
    new=replace(r,{1:2},limit=1)
    assert new[0]['id']==1 and new[0]['key']=='5b7_1_0011' and new[0]['review_id']==2
    with pytest.raises(ValueError):
        replace(r,{1:3},limit=1)
    with pytest.raises(ValueError):
        replace(r,{1:2},limit=2)
def test_line():
    q=[[100,100],[200,90],[210,210],[100,205]]
    assert len(label_line(dict(cls=0,q=q)).split())==9
    with pytest.raises(ValueError):
        label_line(dict(cls=0,q=q[::-1]))
