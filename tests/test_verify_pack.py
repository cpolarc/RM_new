import pytest
from dataset_tools.verify_pack import parse_line
def test_ok():
    c,q=parse_line('8 0.1 0.1 .4 .1 .4 .7 .2 .7')
    assert c==8 and len(q)==4
@pytest.mark.parametrize('line',['8 0.1 0.1 .4 .1 .4 .7 .2','12 0.1 0.1 .4 .1 .4 .7 .2 .7','0 0.1 -0.1 .4 .1 .4 .7 .2 .7','4 .1 .2 .2 .7 .4 .7 .4 .1','1 .1 .1 nan .2 .3 .3 .2 .2'])
def test_bad(line):
    with pytest.raises(ValueError):parse_line(line)
