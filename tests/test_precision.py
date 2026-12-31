from delivery.precision import intersection_iou
import numpy as np
import pytest

def test_tiny_displacement_and_known_areas():
    a=[[972.2483520507812,717.5667114257812],[1008.188232421875,717.3886108398438],[1008.0548095703125,748.222412109375],[972.1109619140625,747.9931640625]]
    b=[[972.2483520507812,717.5667724609375],[1008.1881713867188,717.3886108398438],[1008.0547485351562,748.2223510742188],[972.1109619140625,747.9931640625]]
    assert .99999<intersection_iou(a,b)<1.
    assert intersection_iou(a,b)==pytest.approx(intersection_iou(b,a),abs=1.e-10)
    q=np.float64([[0,0],[9,0],[9,9],[0,9]])
    for offset in (0.,.00003,2.,3.,9.,30.):
        shifted=q+[offset,0]
        expected=max(0.,9.-offset)/(9.+offset)
        assert intersection_iou(q,shifted)==pytest.approx(expected,abs=1e-10)
        assert intersection_iou(shifted,q[::-1])==pytest.approx(expected,abs=1e-10)
    assert intersection_iou(q,q*.5)==pytest.approx(.25)
    assert intersection_iou(q,q+[18,51])==0.
