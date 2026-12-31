from dataset_tools.sim_select import projected,check_one,items,slot_id
from pathlib import Path
import json,numpy as np
def test_projection():
    for c in range(8,12):
        for k in (0,1,525,549):
            p=Path(f'tmp/production/{c:02}_{k:04}.json')
            r=json.loads(p.read_text())
            for o in r['objects']:assert np.max(abs(projected(r,o)-np.asarray(o['q'])))<.002
            m=check_one((slot_id(c,k),p));assert m['split']==r['split']
            assert 0<m['light']<265 and m['cls']==c
def test_sim_index():
    a=items()
    assert len(a)==2920 and len(set(i for i,f in a))==2920
    assert a[0][0]==8001 and a[-1][0]==10920
    assert slot_id(10,0)==9461
def test_exclude_glare():
    from dataset_tools.sim_select import choose
    ds=json.load(open('tmp/expansion/sim_checked.json'))
    v=[json.load(open(f'tmp/fullqa/verdicts/sim_{g:02}.json')) for g in range(1,21)]
    a=choose(ds,v)
    assert len(a)==2800 and all(d['contrast']>=17 and d['light']>=58 for d in a)
    assert not {8541,10590}&{d['audit_id'] for d in a}
