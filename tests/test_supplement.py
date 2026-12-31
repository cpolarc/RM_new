from pathlib import Path
import pytest
from train_quad.supplement import combine, pick, check_split

def test_blind_quarantine(tmp_path):
    (tmp_path/'read01.txt').write_text("1347\n?x31\n")
    a=combine(tmp_path,8)
    assert a=="1347?x31"
    rows=[dict(target=c,source="train1") for c in (0,1,2,3,4,5,6,7)]
    assert pick(rows,a,{'train1':None})==[0,1,2,3]
    with pytest.raises(ValueError):pick(rows,a,{'other':None})
    with pytest.raises(ValueError):combine(tmp_path,10)
    with pytest.raises(ValueError):check_split({'source':'val'}, {'train':None})
def test_disallow_mislinked_media():
    with pytest.raises(ValueError):check_split({'source':'train','file':'tmp/frames/test/0000.jpg'},{'train':None})
