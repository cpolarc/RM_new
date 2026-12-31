"""Source-disjoint sampling with diversity, no repetition to meet a class target."""
from pathlib import Path
from functools import lru_cache
from .motion import get_frames,idx
from .sample import fps_for,job_list
from collections import Counter
import numpy as np, json
META={r['id']:r for r in job_list()}
SPLITS=('train','val','test')
@lru_cache(maxsize=None)
def table(v,fps):return idx(v,fps)
@lru_cache(maxsize=None)
def times(v):return get_frames(v)
def source_frame(key):
    v=key[:5];s=key[6:]
    if s.startswith('u'):return int(s[1:])
    return table(v,fps_for(v) if s.startswith('t') else 4)[int(s.lstrip('t'))]
def hydrate(r):
    golden=r.get('id',0)
    key=Path(r['file']).stem if golden else r['key'];v=key[:5]
    if golden:path='outputs/golden/'+r['file']
    elif key[6]=='u':path=f'tmp/more/{v}/{key[7:]}.jpg'
    else:path=f'tmp/timeline/{v}/{key[7:]}.jpg'
    f=source_frame(key);m=META[v]
    assert all(o['cls']==m['cls'] for o in r['objects'])
    return dict(key=key,v=v,f=f,t=round(float(times(v)[f]),8),cls=m['cls'],split=m['split'],golden=golden,
                path=path,objects=r['objects'],score=r.get('score',2.),reserve=False)
def fetch(extra=True):
    rows=json.load(open('outputs/golden/manifest.json'))+json.load(open('tmp/expand/accepted.json'))
    if extra:rows+=json.load(open('tmp/more/accepted.json'))
    ds=[hydrate(d) for d in rows]
    assert len(set((r['v'],r['f']) for r in ds))==len(ds)
    avoid={(k[:5],source_frame(k[:-2])) for k in json.load(open('tmp/teacher/seeds.json'))}
    assert not any((r['v'],r['f']) in avoid for r in ds)
    return ds
def diversify(rows,n,reserve):
    # Report the actual bottleneck rather than admitting a near-duplicate burst.
    fixed=[d for d in rows if d['golden']]
    pool=[d for d in rows if not d['golden']]
    if len(rows)<n:raise ValueError(('insufficient input',len(rows),n))
    vnames=sorted({r['v'] for r in rows})
    v2i={name:i for i,name in enumerate(vnames)}
    vi=np.array([v2i[d['v']] for d in pool])
    di=np.array([int(d['v'][0]) for d in pool])
    ts=np.array([d['t'] for d in pool])
    num=np.array([len(d['objects']) for d in pool])
    def corners(d):
        qs=np.asarray([o['q'] for o in d['objects']])
        if len(qs)==1:return np.repeat(qs,2,axis=0)
        return qs
    qs=np.float32([corners(d) for d in pool])
    score=np.array([r['score'] for r in pool])
    quality=np.clip(score-.97,-.26,.15)*.9
    quality+=.11*(num==2)
    quality+=.048*(di==5)
    best_gap=np.full(len(pool),100.)
    best_pos=np.full(len(pool),500.)
    allowed=np.ones(len(pool),bool)
    counts=np.zeros(len(vnames));bydist=np.zeros(6)
    def commit(d):
        v=d['v'];i=v2i[v];counts[i]+=1;bydist[int(v[0])]+=1
        idx=np.flatnonzero(vi==i)
        gaps=np.abs(ts[idx]-d['t'])
        pos=np.sqrt(np.sum((qs[idx]-np.float32(corners(d)))**2,axis=-1)).mean((1,2))
        best_gap[idx]=np.minimum(best_gap[idx],gaps)
        best_pos[idx]=np.minimum(best_pos[idx],pos)
        allowed[idx[(gaps<.55)&(pos<1.85)]]=False
        allowed[idx[(gaps<.20)&(pos<2.7)]]=False
    for d in fixed:commit(d)
    for _ in range(n+reserve-len(fixed)):
        if not allowed.any():break
        rate=counts[vi]/max(n/len(vnames),1)
        d_rate=bydist[di]/max(n/len(set(di.tolist())),1)
        rank=quality+.22*np.minimum(best_gap,.24)/.24+.18*np.minimum(best_pos,10.)/10
        rank-=.29*rate+.26*d_rate+.4*(best_pos<1.15)
        rank[~allowed]=-1e8
        j=int(np.argmax(rank));d=pool[j]
        d.update(reserve=len(fixed)>=n)
        commit(d);fixed.append(d);allowed[j]=False
    return fixed
def selection(rows,goals=(640,130,130),reserve=12):
    groups={}
    for cid in range(8):
        for split,n in zip(SPLITS,goals):
            cs=[d for d in rows if d['cls']==cid and d['split']==split]
            ds=diversify(cs,n,reserve)
            print(cid,split,len(cs),len(ds),'goal',n,'2x',sum(len(d['objects'])==2 for d in ds[:n]),'src',dict(Counter(d['v'] for d in ds[:n])),flush=True)
            groups[cid,split]=ds
    selected=[d for ds in groups.values() for d in ds]
    orig=sorted([d for d in selected if d['golden']],key=lambda r:r['golden'])
    rest=[d for d in selected if not d['golden'] and not d['reserve']]
    rng=np.random.default_rng(270112);rng.shuffle(rest)
    backup=[d for d in selected if d['reserve']]
    order=orig+rest+backup
    for j,r in enumerate(order,1):r['audit_id']=j
    return order
if __name__=='__main__':
    sides=json.load(open('tmp/expansion/sides.json'))
    rows=fetch()
    assert all(r['key'] in sides for r in rows if len(r['objects'])==1)
    a=selection([r for r in rows if r['golden'] or len(r['objects'])==2 or sides[r['key']]['side']<.246])
    assert sum(not r['reserve'] for r in a)==7200
    assert all(len({r['v'] for r in a if r['split']==s})==n for s,n in zip(SPLITS,[22,8,8]))
    print('primary',sum(not r['reserve'] for r in a),'reserve',sum(r['reserve'] for r in a))
    Path('tmp/expansion/order.json').write_text(json.dumps(a))
