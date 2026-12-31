from pathlib import Path
import pytest
from delivery.evidence import cross_check,check_origins
from delivery.bundle import get

def test_check_origins():
    rows=check_origins(get('tmp/backgrounds/index.json'),'val')
    assert len(rows)==16 and all(r['split']=='val' for r in rows)
    with pytest.raises(ValueError):check_origins(rows,'test')
    with pytest.raises(ValueError):check_origins(rows+rows,'val')

def test_cross_evidence_pairing():
    d=Path('tmp/runs/probes/motion/ep54_verify')
    doc=cross_check(d,d,'cuda','graph')
    assert doc['pairs']==1795
    assert doc['unmatched_a']==0 and doc['unmatched_b']==0
