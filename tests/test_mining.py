from train_quad.mine import unmatched, validate_source
from train_quad.data import ArmorSet
import pytest
def test_unmatched():
    gt=[dict(cls=3,q=[[60,30],[80,30],[80,50],[60,50]])]
    candidates=[
        dict(cls=1,q=gt[0]['q'],score=.9),
        dict(cls=5,q=[[51,30],[63,30],[63,50],[51,50]],score=.6),
        dict(cls=5,q=[[5,30],[14,30],[14,50],[5,50]],score=.5),
        dict(cls=5,q=[[5,30],[14,30],[14,50],[5,50]],score=.006),
    ]
    assert unmatched(gt,candidates,.02)==[candidates[2]]
def test_source():
    validate_source(ArmorSet('outputs/RM2027_Armor10K','train'))
    with pytest.raises(ValueError):validate_source(ArmorSet('outputs/RM2027_Armor10K','val'))
