from pathlib import Path
import numpy as np, json, cv2 as cv, collections
from concurrent.futures import ThreadPoolExecutor
from .label import refine,valid
from .sample import inventory

def quota(cell):
    # Each column is a class. Use fewer long shots when fewer reliable fits are available.
    by_distance={'2':[23,23,24,22,25,23,21,21],
                 '3':[28,26,28,25,19,25,24,24],
                 '5':[11,13,11,16,18,14,18,18]}
    return by_distance[cell[0]]['1347'.index(cell[2])+4*(cell[1]=='b')]

def reprobe(d,p):
    b=np.array(d['b'])
    size=b[2:]-b[:2]
    q=np.array(d['q']); h=d['height']
    dq=np.array(p['xy'])*size
    drift=np.linalg.norm(dq+b[:2]-q,axis=1)/h
    if drift.max()>.19 or not valid(dq): return None
    folder='extra' if d['name'].endswith('_x') else 'teacher'
    img=cv.imread('tmp/'+folder+'/crops/'+d['name']+'.png')
    blue,g,r=cv.split(img)
    a,o=(r,blue) if d['cls']<4 else (blue,r)
    diff=cv.subtract(a,g)
    s=cv.min(cv.subtract(a,o),cv.add(diff,diff))
    refined=refine(s,dq.astype('float32'),cv.addWeighted(a,.55,g,.45,0))
    if not refined: return None
    final=refined['q']+b[:2]
    delta=np.linalg.norm(final-q,axis=1)
    if delta.max()>max(1.65,.04*h) or not valid(final): return None
    if min(d['weak'],refined['weak'])<21 or d['width']/h<.30: return None
    if d['coverage']<.80 or refined['coverage']<.80: return None
    if d['error']>max(.70,.013*h): return None
    # Estimate the asymmetry of opposing sides. The two vertical edges of a panel
    # are roughly parallel even when the robot is viewed from above.
    e=np.roll(final,-1,axis=0)-final
    shape=(abs(e[0,1]+e[2,1])+abs(e[1,0]+e[3,0]))/h
    if shape>.20: return None
    score=(p['margin']*(.13 if p['cls']==d['cls'] else -.06)-drift.mean()*2.6-delta.mean()/h*3.7-.29*d['error']-.29*d['spill']-.65*shape+.04*min(d['weak']/80,1))
    return dict(cls=d['cls'],raw_class=p['cls'],margin=p['margin'],q=final.round(3).tolist(),teacher=round(max(0.,1-float(drift.mean())/.15),4),initial=(dq+b[:2]).round(3).tolist(),name=d['name'],score=round(float(score),5),delta=round(float(delta.max()),4),drift=round(float(drift.mean()),5),shape=round(float(shape),5))

def process_row(row):
    key,objects=row
    if any(o['suspect'] for o,p in objects): return None
    if any(p['seed'] for d,p in objects): return None
    if key.startswith('3b1_2') and int(key[6:])<85: return None
    result=[reprobe(d,p) for d,p in objects]
    if not all(result): return None
    if len(result)==1 and objects[0][0]['width']/objects[0][0]['height']<.76: return None
    return dict(key=key,objects=result,score=min(d['score'] for d in result))

def pick(rows,n):
    remaining=rows.copy()
    chosen=[]
    def rank(row):
        k=row['key']; v=k[:5]; t=int(k[6:])
        same=[int(r['key'][6:]) for r in chosen if r['key'][:5]==v]
        gap=min((abs(t-j) for j in same),default=100)
        bal=sum(1 for r in chosen if len(row['objects'])==len(r['objects']))
        return (row['score']+min(9,gap)*.033-1.0*(gap<=1)-.036*bal-.1*len(same)+.35*(not same))
    while remaining and len(chosen)<n:
        r=max(remaining,key=rank);remaining.remove(r);chosen.append(r)
    return chosen

def build():
    pre=json.load(open('tmp/prelabels.json'))
    objs=json.load(open('tmp/proposals.json'))
    grouped=collections.defaultdict(list)
    for d in objs:
        grouped[d['name'][:-2]].append((d,pre[d['name']]))
    with ThreadPoolExecutor(4) as pool:
        rows=[r for r in pool.map(process_row,grouped.items()) if r]
    json.dump(rows,open('tmp/eligible.json','w'))
    return rows
def choose(rows):
    chosen=[]; extra=[]
    for cell in sorted({r['id'][:3] for r in inventory()}):
        cand=[r for r in rows if r['key'][:3]==cell]
        n=quota(cell)
        ordered=pick(cand,n+13)
        print(cell,len(cand),'need',n,collections.Counter(len(r['objects']) for r in ordered[:n]))
        chosen+=ordered[:n]
        extra+=ordered[n:]
    print(len(chosen),'selected',len(extra),'reserves',len(set(r['key'][:5] for r in chosen)),'videos')
    rng=np.random.default_rng(20261230)
    rng.shuffle(chosen)
    for i,r in enumerate(chosen+extra,1): r['id']=i
    json.dump(chosen+extra,open('tmp/selection.json','w'))
if __name__=='__main__':
    choose(build())
