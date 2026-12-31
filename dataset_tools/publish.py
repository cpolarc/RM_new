"""Build the portable release from adjudicated, immutable samples."""
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np,cv2 as cv,json,csv,hashlib,shutil,sys,os,ctypes
from .review import valid_object,build
from .icon import score_icon
from .select import META, SPLITS
from .frameid import names
from scripts.label import encode
cv.setNumThreads(1)
TMP=Path('tmp/expansion')
OUTPUT=Path('outputs/RM2027_Armor10K')
@lru_cache
def golden():
    return json.load(open('outputs/golden/manifest.json'))
def encoded(objects):
    if not objects or not all(map(valid_object,objects)):raise ValueError('bad clockwise quadrilateral')
    return ''.join(encode(np.array(o['q']),o['cls'])+'\n' for o in objects)
def audit_flags(kind):
    rs=[json.load(open(f'tmp/fullqa/verdicts/{kind}_{g:02}.json')) for g in range(1,21)]
    rejected={};notes={}
    for g,d in enumerate(rs,1):
        sim=kind=='sim'
        base=(8001 if sim else 501)+(g-1)*(146 if sim else 350)
        n=146 if sim else 338 if g==20 else 350
        if (d['group'],d['kind'],d['pages'],d['seen'])!=(g,kind,(n+19)//20,n):raise ValueError((kind,g,d))
        for key,out in (('reject',rejected),('note',notes)):
            for i,v in d[key].items():
                if not base<=int(i)<base+n:raise ValueError((kind,g,i))
                out[int(i)]=v
    return rejected,notes
def resolve(ds,rejected):
    pool=defaultdict(list)
    for d in ds:
        if d['reserve'] and d['audit_id'] not in rejected:pool[d['cls'],d['split']].append(d)
    actual=[]
    for d in ds:
        if d['reserve']:continue
        if d['audit_id'] in rejected:
            backup=pool[d['cls'],d['split']]
            if d['golden'] or not backup:raise ValueError(('unresolved',d))
            same=[a for a in backup if a.get('v')==d.get('v') and len(a.get('objects',[]))==len(d.get('objects',[]))]
            d=(same or backup)[0];backup.remove(d)
        actual.append(d)
    return actual
def sample(i,r):
    real='v' in r
    if real and r['golden']:
        g=golden()[i-1]
        assert g['id']==r['golden']==i and g['objects']==r['objects']
        t=g['time_s']
    else:t=r['t'] if real else None
    obs=[{k:o[k] for k in ('cls','q','teacher','raw_class') if k in o} for o in r['objects']]
    if real:assert r['split']==META[r['v']]['split']
    return dict(id=i,file=f"images/{r['split']}/rm27_{i:05d}.jpg",kind='real' if real else 'blender',
                source=META[r['v']]['source'] if real else r['source'],split=r['split'],time_s=t,objects=obs)
def validate_split(ds):
    if len(ds)!=10000:raise ValueError('unexpected release count')
    source_keys=set();group_index={}
    for d in ds:
        if 'v' in d:
            key=(d['v'],d['f']);v=d['v']
            if v=='3b1_2' and d['t']<21.25:raise ValueError('synchronous recording leakage')
        else:
            key=d['source'];v=d['background_source']
        if key in source_keys or META[v]['split']!=d['split']:raise ValueError((key,'overlap'))
        source_keys.add(key);group_index[v]=d['split']
    assert len(group_index)==len(META)==38
    for c in range(12):
        counts=Counter(r['split'] for r in ds if r['cls']==c)
        assert counts==dict(zip(SPLITS,(640,130,130) if c<8 else (560,70,70))),(c,counts)
def verify_jpg(data,objects):
    im=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
    if im is None or im.shape!=(1080,1920,3):raise ValueError('invalid image')
    out=[]
    for o in objects:
        c=o['cls'];st=score_icon(im,o['q'],c)
        if not valid_object(o) or st['predicted']!=c or not st['color_ok'] or st['score']<.715 or st['margin']<.13:raise ValueError((o,st))
        out.append(dict(predicted=st['predicted'],correlation=round(st['score'],6),margin=round(st['margin'],6),strength=round(st['color_strength'],4)))
    return out
def digest(data):return hashlib.sha256(data).hexdigest()
def write_json(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False))
def copy_sample(src,dst,data):
    if dst.exists():
        if dst.is_file() and not dst.is_symlink() and digest(dst.read_bytes())==digest(data):return
        raise ValueError(f'destination mismatch: {dst}')
    if sys.platform=='darwin':
        lib=ctypes.CDLL(None)
        if lib.clonefile(os.fsencode(src),os.fsencode(dst),0)==0:return
    with dst.open('xb') as f:f.write(data)
def gather():
    real,notes=audit_flags('real');sim,snotes=audit_flags('sim')
    order=json.load(open(TMP/'order.json'))
    rows=resolve(order,real)+json.load(open(TMP/'sim_order.json'))
    validate_split(rows)
    assert not (set(real)|set(sim))&{r['audit_id'] for r in rows}
    assert len({r['audit_id'] for r in rows})==10000
    return rows,real,sim,{**notes,**snotes}
def make_delivery(root=OUTPUT):
    rows,real,sim,notes=gather()
    man=[sample(i,r) for i,r in enumerate(rows,1)]
    for part in ('images','labels'):
        for split in SPLITS:(root/part/split).mkdir(parents=True,exist_ok=True)
    for folder in ('quality','splits'):(root/folder).mkdir(parents=True,exist_ok=True)
    old=defaultdict(list)
    for o in json.load(open('outputs/golden/audit.json')):old[o['id']].append(o)
    def check(pair):
        m,r=pair;src=Path(r['path']);dst=root/m['file']
        raw=src.read_bytes()
        results=verify_jpg(raw,r['objects'])
        label=encoded(r['objects'])
        sha=digest(raw)
        if r.get('golden'):
            assert old[m['id']][0]['sha256']==sha
            assert label==(Path('outputs/golden/labels')/(src.stem+'.txt')).read_text()
        copy_sample(src,dst,raw)
        txt=root/'labels'/m['split']/dst.with_suffix('.txt').name
        txt.write_text(label)
        orig=r['audit_id']
        qa=dict(id=m['id'],kind=m['kind'],image_sha256=sha,label_sha256=digest(label.encode()),verification=results)
        if orig in notes:qa['review_note']=notes[orig]
        if 'v' in r:
            qa.update(video=r['v'],pts_s=r['t'],prior_review=bool(r['golden']))
            obs=old[m['id']] if r['golden'] else r['objects']
            qa['teacher']=[{k:o[k] for k in ['initial','cls','raw_class','teacher','margin','delta','error','weak','coverage'] if k in o} for o in obs]
        else:
            gen=json.load(open(src.with_suffix('.json')))
            qa.update(background_source=r['background_source'],projection_error=r['error'],
                      camera=gen['render'],scale=gen['scale'],offset=gen['offset'],sensor_seed=gen['camera_seed'],jpeg_quality=gen['jpeg_quality'])
        return qa
    with ThreadPoolExecutor(5) as pool:
        out=[]
        for j,d in enumerate(pool.map(check,zip(man,rows)),1):
            out.append(d)
            if j%500==0:print('checked',j,flush=True)
    assert len(set(d['image_sha256'] for d in out))==10000
    write_json(root/'manifest.json',man)
    with (root/'quality/audit.jsonl').open('w') as f:
        for x in out:f.write(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    (root/'classes.txt').write_text('\n'.join(names)+'\n')
    shutil.copyfile('outputs/sources.csv',root/'sources.csv')
    shutil.copyfile('dataset_tools/led_templates.json',root/'quality/led_templates.json')
    for split in SPLITS:(root/'splits'/(split+'.txt')).write_text(''.join(d['file']+'\n' for d in man if d['split']==split))
    (root/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 12\nformat: ordered_quad_xy_normalized\norder: [TL, TR, BR, BL]\nnames:\n'+''.join(f'  {j}: {name}\n' for j,name in enumerate(names)))
    with (root/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['sample_id','image','label','kind','split','class_id','name','panels','source','time_s','review_note'])
        for m,d in zip(man,out):
            c=m['objects'][0]['cls'];image=m['file']
            writer.writerow([m['id'],image,image.replace('images/','labels/').replace('.jpg','.txt'),m['kind'],m['split'],c,names[c],len(m['objects']),m['source'],d.get('pts_s',''),d.get('review_note','')])
    summary=dict(images=len(rows),objects=sum(len(d['objects']) for d in man),unique_sha256=len(set(d['image_sha256'] for d in out)),
                 source_videos=len(META),icon_label_matches=sum(len(d['verification']) for d in out),split=dict(Counter(d['split'] for d in man)),
                 source=dict(Counter(d['kind'] for d in man)),rejected_review_real=len(real),rejected_review_sim=len(sim),
                 replaced_real=sum(r.get('reserve',0) for r in rows),candidate_sim=2920,reviewed_extra_real=6988,
                 multi=sum(len(d['objects'])>1 for d in man),noted=sum('review_note' in it for it in out),per_class=[])
    for j,n in enumerate(names):
        sub=[(m,d) for m,d in zip(man,out) if m['objects'][0]['cls']==j]
        heights=np.array([np.linalg.norm(q[[0,1]]-q[[3,2]],axis=1).mean() for m,d in sub for o in m['objects'] for q in [np.asarray(o['q'])]])
        stats=dict(class_id=j,name=n,kind=sub[0][0]['kind'],images=len(sub),objects=len(heights))
        for s in SPLITS:
            stats[s]=sum(m['split']==s for m,d in sub)
            stats[s+'_objects']=sum(len(m['objects']) for m,d in sub if m['split']==s)
        stats.update(height_p05_px=round(float(np.percentile(heights,5)),1),median_height_px=round(float(np.median(heights)),1),
                     min_glyph_similarity=round(min(v['correlation'] for m,d in sub for v in d['verification']),4),
                     raw_class_disagreements=sum(o.get('raw_class',j)!=j for m,d in sub for o in m['objects']) if j<8 else None)
        summary['per_class'].append(stats)
    write_json(root/'quality/report.json',summary)
    with (root/'quality/classes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary['per_class'][0].keys());w.writeheader();w.writerows(summary['per_class'])
    print({k:v for k,v in summary.items() if k!='per_class'},flush=True)
    build(root)
    return summary
if __name__=='__main__':make_delivery()
