"""All twelve fixture variants must use the production dataset's LED templates."""
import numpy as np
import pytest
from sim.geometry import PATTERNS, PITCH, led_points
from train_quad import NAMES


@pytest.mark.parametrize("cid",range(12))
def test_digit_grid_and_virtual_corner_geometry(cid):
    digit = NAMES[cid].split('_')[1]
    count = {'1':44,'3':54,'4':60,'7':51,'base':72,'outpost':58}[digit]
    rows = PATTERNS['glyph_rows'][digit]
    assert len(rows)==16 and all(len(row)==18 and set(row)<={'0','1'} for row in rows)
    border = PATTERNS['border_xy']
    assert len(border)==64
    reference = [(x,y) for y,row in enumerate(rows) for x,ch in enumerate(row) if ch=='1']
    assert len(reference)==count
    assert all(x not in [0,17] and y not in [0,15] for x,y in reference)
    cells = led_points(cid)
    assert len(cells)==len(np.unique(cells,axis=0))==64+count
    np.testing.assert_allclose(cells/[PITCH,-PITCH]+[8.5,7.5],border+reference,atol=1e-9)


@pytest.mark.parametrize('cid',[-1,12,25])
def test_unknown_panel_is_rejected(cid):
    with pytest.raises(ValueError):
        led_points(cid)
