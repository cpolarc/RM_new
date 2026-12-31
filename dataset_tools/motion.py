"""Top up short/motion-rich streams without reusing source frames or static bursts."""
from .sample import fps_for,job_list
from .frameid import folder
from .propose import process,WORK as PREV,CROPS as ORIG
from scripts.sample import ROOT
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import subprocess, sys, os, time, json, numpy as np
WORK=Path('tmp/more')
CROPS=WORK/'crops'
NAMES={'3b1_1':1330,'3b1_2':164,'2b4_1':900,'3b4_1':950,'3r4_1':370,'3r4_2':350,
       '2r3_1':290,'3r3_1':300,'3b7_4':400,'3r7_3':280,'3b4_2':260,'2b3_1':216,
       '2r1_1':210,'3r1_3':305,'2r7_1':240,'3r7_2':260,'3b3_1':260}
def get_frames(v):return np.asarray(json.load(open(folder/(v+'.json')))['pts'])/90000
def idx(v,rate):
    return [int(l.split()[1]) for l in (folder/f'{v}_{rate}.log').read_text().splitlines()]
def occupied(v):
    return set(idx(v,4))|set(idx(v,fps_for(v)))
def slots(v):
    times=get_frames(v)
    anchor=idx(v,fps_for(v));base=occupied(v)
    good=[r for r in json.load(open(PREV/'accepted.json')) if r['key'].startswith(v)]
    scores=np.zeros(len(times))
    for i,r in enumerate(good):
        j=anchor[int(r['key'][7:])]
        velocity=0.
        q=np.array([o['q'] for o in r['objects']])
        for other in good[max(i-2,0):i+3]:
            k=anchor[int(other['key'][7:])]
            t=abs(times[k]-times[j])
            if 0<t<.13 and len(q)==len(other['objects']):
                p=np.array([o['q'] for o in other['objects']])
                velocity=max(velocity,np.linalg.norm(q-p,axis=2).mean()/t)
        if 0<velocity<47: continue
        for h in range(max(0,j-7),min(len(times),j+8)):
            if h in base:continue
            dist=abs(times[h]-times[j])
            if dist>.073 or (v=='3b1_2' and times[h]<21.25):continue
            scores[h]=max(scores[h],1+min(velocity,575)/1100+.39*(len(q)==2)-dist*9)
    # Prefer evenly spaced instants before considering seconds further away.
    rng=np.random.default_rng(20261230)
    scores*=rng.uniform(.92,1.08,len(times))
    ids=[]
    for j in np.argsort(scores)[::-1]:
        if scores[j]<=0 or len(ids)>=NAMES[v]:break
        ids.append(int(j))
    return sorted(ids)
def run():
    work=WORK
    CROPS.mkdir(exist_ok=True,parents=True)
    sources={r['id']:r for r in job_list()}
    with ProcessPoolExecutor(3) as pool:
        for v in NAMES:
            output=work/(v+'.json')
            if output.exists(): continue
            loc=work/v;loc.mkdir(exist_ok=True,parents=True)
            t=time.monotonic()
            row=sources[v]
            ids=slots(v);keep=set(ids)
            cmd=['ffmpeg','-nostdin','-v','error','-xerror','-y']
            if sys.platform=='darwin':cmd+=['-hwaccel','videotoolbox']
            # No frame-rate conversion here. The output sequence has the source presentation order.
            runlog=work/(v+'.log')
            subprocess.run(cmd+['-i',str(ROOT/row['source']),'-an','-vf','scale=1920:1080:flags=area','-fps_mode','passthrough','-stats_mux_pre',str(runlog),'-stats_mux_pre_fmt','{n} {ni} {ptsi}','-pix_fmt','yuvj444p','-q:v','2','-threads','3','-start_number','0',str(loc/'%05d.jpg')],check=True)
            test=runlog.read_text().splitlines()
            assert len(test)==len(get_frames(v)) and all(int(a.split()[1])==k for k,a in enumerate(test))
            for p in loc.glob('*.jpg'):
                if int(p.stem) not in keep: p.unlink()
            jobs=[(loc/f'{k:05}.jpg',v,row['cls'],'u',CROPS) for k in ids]
            ds=list(pool.map(process,jobs,chunksize=6))
            for job,d in zip(jobs,ds):
                if isinstance(d,str):job[0].unlink()
            print(v,len(jobs),dict(Counter(r if isinstance(r,str) else len(r['objects']) for r in ds)),round(time.monotonic()-t,1),flush=True)
            output.write_text(json.dumps([r for r in ds if not isinstance(r,str)]))
    seeds=json.load(open(PREV/'seeds.json'))
    for name in seeds:
        p=CROPS/(name+'.png')
        if not p.exists():os.link(ORIG/p.name,p)
    rows=[r for v in NAMES for r in json.load(open(work/(v+'.json')))]
    keys=[o['name'] for r in rows for o in r['objects']]
    assert len(set(keys))==len(keys)
    (work/'queries.json').write_text(json.dumps(list(seeds)+keys))
    (work/'seeds.json').write_text(json.dumps(seeds))
    print('done',len(rows),len(keys))
if __name__=='__main__':run()
