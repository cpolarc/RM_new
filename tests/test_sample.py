from scripts.sample import inventory, identify
from pathlib import Path
def test_path():
    assert identify(Path('焦距24mm、距离≈3m、相机高度≈60cm平视/蓝方/4号/2.mp4')) == ('3b4_2',6)
def test_groups():
    rows=inventory()
    assert len(rows)==len({r['id'] for r in rows})==38
    for split in ['train','val','test']:
        sub=[r for r in rows if r['split']==split]
        assert {r['cls'] for r in sub}==set(range(8))
        assert {r['id'][0] for r in sub}==set('235')
