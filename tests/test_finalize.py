import pytest
from scripts.finalize import similar
def test_near():
    r=dict(key='3b4_2_0005',objects=[dict(q=[[20,20],[80,21],[82,55],[17,53]])])
    assert similar(r,[r])
    assert not similar(r,[dict(r,key='3b4_1_0005')])
