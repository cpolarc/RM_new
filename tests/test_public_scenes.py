"""Smoke checks for the self-contained Blender files distributed by git."""
from hashlib import sha256
from pathlib import Path
import re

from sim.bench_path import CLIPS,FRAMES,FPS
from sim.share_scenes import scene_name, verify_manifest

ROOT=Path(__file__).resolve().parents[1]


def test_catalog_covers_all_clips_and_files():
    assert len(CLIPS)==16 and FRAMES/FPS==4
    names=[scene_name(k) for k in range(1,17)]
    assert len(set(names))==16
    for i,name in enumerate(names,1):
        assert name.startswith(f'{i:02d}_') and re.fullmatch(r'[0-9a-z_]+\.blend',name)
    assert set(names)=={p.name for p in (ROOT/'scenes').glob('*.blend')}
    text=(ROOT/'scenes'/'README.md').read_text()
    for name in names:
        assert f']({name})' in text


def test_every_distributed_scene_is_a_binary_with_matching_digest():
    folder=ROOT/'scenes'
    verify_manifest(folder)
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ')
        data=(folder/name).read_bytes()
        assert sha256(data).hexdigest()==digest
        assert data[:4]==bytes.fromhex('28b52ffd') or data.startswith(b'BLENDER')


def test_manifest_rejects_wrong_data_or_missing_files(tmp_path):
    import pytest
    (tmp_path/'SHA256SUMS').write_text('0'*64+'  01_fake.blend\n')
    with pytest.raises(ValueError):
        verify_manifest(tmp_path)
