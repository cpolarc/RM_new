import pytest,hashlib
from dataset_tools.archive import seal,check
def test_archive(tmp_path):
    f=tmp_path/'ds'
    (f/'labels').mkdir(parents=True)
    (f/'labels/one.txt').write_text('ok')
    (f/'test.jpg').write_bytes(b'abc')
    dest=tmp_path/'ds.zip'
    seal(f,dest)
    assert check(f,dest)==2
    with pytest.raises(FileExistsError):seal(f,dest)
    (f/'labels/one.txt').write_text('corrupt')
    with pytest.raises(ValueError):check(f,dest)
