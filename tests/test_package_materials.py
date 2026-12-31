from pathlib import Path
import json
from delivery.materials import add_examples,add_run,copy_common,DATA,LAB
from delivery.bundle import get,digest

def test_build_materials_and_coverage(tmp_path):
    root=tmp_path/'model'
    samples=add_examples(root)
    assert {r['cls'] for r in samples}==set(range(12))
    assert all('images/val/' in r['file'] for r in samples)
    for r in samples:
        assert digest(root/'examples'/r['name'])==digest(DATA/r['file'])
    copy_common(root)
    assert (root/'train_quad/predict.py').is_file()
    assert (root/'reproduction/yolo11n.pt').is_file()
    assert not (root/'train_quad/__pycache__').exists()
    assert (root/'reproduction/RM2027_GlyphCalibration/supplement.npz').is_file()
    for trainer in ('detail960','detail640','yolo11n960','glyph','glyph_b'):
        record=add_run(root,trainer)
        assert record['epochs']>0 and record['sha256']
        assert all((root/'reproduction/runs'/trainer/f).exists() for f in record['sha256'])
        text=(root/'evidence/training'/(trainer+'.jsonl')).read_text()
        assert 'ssh' not in text and '/root/' not in text
