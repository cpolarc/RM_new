from dataset_tools.transfer import parts,read_slice
from hashlib import sha256
def test_slices(tmp_path):
    p=tmp_path/'a';p.write_bytes(b'abcde'*11)
    chunks=list(parts(p,9))
    assert len(chunks)==7 and chunks[-1][2]==1
    assert b''.join(read_slice(p,x) for x in chunks)==p.read_bytes()
    assert all(sha256(read_slice(p,x)).hexdigest()==x[-1] for x in chunks)

def test_unpack_python_is_discovered():
    from dataset_tools.transfer import extraction
    script=extraction('x.zip','folder')
    assert '.trainvenv/bin/python' in script and 'command -v python3' in script
    assert 'verify_pack.py' in script and script.index('verify_pack.py') < script.index('mv ')
