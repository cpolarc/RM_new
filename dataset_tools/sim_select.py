"""Independent reprojection and post-JPEG visibility check for every simulation."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,cv2 as cv,numpy as np
from sim.geometry import panels,plate_corners,rig_panel,project
from .icon import score_icon
from .review import valid_object
from .select import META,SPLITS
cv.setNumThreads(1)
def slot_id(c,j):return 8001+(c-8)*730+j
def items():
    return [(slot_id(c,j),Path(f'tmp/production/{c:02d}_{j:04d}.json')) for c in range(8,12) for j in range(730)]
def projected(row,o):
    view=row['render']
    panel=rig_panel(view['tilt']) if view['rig'] else panels(view['cid'])[o['panel']]
    q=project(plate_corners(panel),np.array(view['eye']),np.array(view['look']),view['roll'],view['res'],view['lens_mm'])
    return (q+.5)*row['scale']+row['offset']-.5
def check_one(x):
    i,p=x
    r=json.loads(p.read_text());c=r['render']['cid']
    v=r['background_source']
    assert META[v]['split']==r['split']
    assert i==slot_id(c,r['slot'])
    im=cv.imread(str(p.with_suffix('.jpg')))
    assert im.shape==(1080,1920,3)
    quality=[];light=[];contrast=[];errors=[]
    for o in r['objects']:
        assert valid_object(o) and o['cls']==c and o['coverage']==1.
        err=float(np.max(np.abs(projected(r,o)-o['q'])))
        assert err<.002
        errors.append(err)
        d=score_icon(im,o['q'],c)
        assert d['predicted']==c and d['color_ok'] and d['score']>.70 and d['margin']>.12, (i,d)
        light.append(d['color_strength']);contrast.append(d['contrast'])
        quality.append(d['score']+.08*min(1,d['color_strength']/100.)+.045*min(1,d['contrast']/55.)+min(.15,d['contrast']/140))
    return dict(audit_id=i,cls=c,split=r['split'],source=r['source'],background_source=v,
                rig=r['render']['rig'],quality=round(min(quality),6),light=round(min(light),4),contrast=round(min(contrast),4),
                error=round(max(errors),7),path=str(p.with_suffix('.jpg')),objects=r['objects'])
def choose(records,verdicts):
    rejected={int(k) for h in verdicts for k in h['reject']}
    noted={int(k) for h in verdicts for k in h['note']}
    assert len(records)==len(set(d['audit_id'] for d in records))==len(set(d['source'] for d in records))
    selected=[]
    for c in range(8,12):
        for s,n in zip(SPLITS,(560,70,70)):
            sub=[d for d in records if d['cls']==c and d['split']==s and d['audit_id'] not in rejected and d['light']>=58 and d['contrast']>=17]
            rank=lambda d:d['quality']-.045*(d['audit_id'] in noted)-.21*(d['light']<35)
            sub=sorted(sub,key=rank,reverse=True)
            print(c,s,len(sub),n,'dimmest',min(r['light'] for r in sub[:n]),'min contrast',min(r['contrast'] for r in sub[:n]))
            assert len(sub)>=n
            selected+=sub[:n]
    np.random.default_rng(27468).shuffle(selected)
    return selected
if __name__=='__main__':
    out=Path('tmp/expansion/sim_checked.json')
    if not out.exists():
        with ThreadPoolExecutor(6) as pool:rows=list(pool.map(check_one,items()))
        out.write_text(json.dumps(rows))
    rows=json.loads(out.read_text())
    checks=[json.load(open(f'tmp/fullqa/verdicts/sim_{g:02}.json')) for g in range(1,21)]
    for g,r in enumerate(checks,1):
        assert r['kind']=='sim' and r['group']==g and r['pages']==8 and r['seen']==146
        assert all(8001+146*(g-1)<=int(k)<=8000+146*g for k in list(r['reject'])+list(r['note']))
    dst=choose(rows,checks)
    assert len(dst)==2800
    Path('tmp/expansion/sim_order.json').write_text(json.dumps(dst))
