"""Compute observational stability on fixed frame pairs and camera-prior sensitivity."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from delivery.video_audit import sha
from train_quad import NAMES
from train_quad.video_predict import recordings
from .audit import validate_bridge
from .bench_metrics import _pose_errors, match_frame
from .bench_replay import distribution, validate_selection
from .board2027 import SensorReview, _angle, _normal, _same_board, camera_2027
from .diagnostic_audit import verify_extra


def read(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def _angular_stats(values):
    return dict(distribution(values) or {'n':0},
                over_20=sum(x>20 for x in values),over_30=sum(x>30 for x in values))


def motion(rows,limit=.2,original=None):
    """Use exactly the same panel assignments before and after any pose changes."""
    buckets={'solutions':[],'pose':[]}
    if original is not None:
        buckets['earlier_recording']=[]
    for i in range(1,len(rows)):
        a,b=rows[i-1:i+1]
        if a['source']!=b['source'] or not 0<b['source_s']-a['source_s']<.08:
            continue
        for j,k in _same_board(a['predictions'],b['predictions']).items():
            left,right=np.array(a['predictions'][k]['q']),np.array(b['predictions'][j]['q'])
            h=min(np.linalg.norm(q[[1,0]]-q[[2,3]],axis=1).mean() for q in (left,right))
            if np.linalg.norm(left-right,axis=1).mean()>h*limit:
                continue
            for key,values in buckets.items():
                if key=='earlier_recording':
                    u,v=original[i-1]['pose'][k],original[i]['pose'][j]
                else:
                    u,v=a[key][k],b[key][j]
                if u and v:
                    values.append(_angle(_normal(u),_normal(v)))
    return {name:_angular_stats(values) for name,values in buckets.items()}


def compare_original(rows,original):
    total=0
    for r,old in zip(rows,original,strict=True):
        if any(r[k]!=old[k] for k in ('source','source_s','time_s','pixels')):
            raise ValueError('different input to baseline and new detector')
        for x,b,ref in zip(r['predictions'],r['board_2027'],old['predictions'],strict=True):
            rev=b['review']
            before=dict(x,cls=rev['initial_cls'],score=rev['initial_score']) if rev else x
            if before!=ref:
                raise ValueError('different panel coordinates, class or score before recheck')
            total+=1
    return total


def review_stats(rows,expected):
    reviews=adopted=proposed=before=after=empty=0
    changes=[]
    for n,(r,cls) in enumerate(zip(rows,expected,strict=True)):
        empty+=int(not any(p['cls']==cls for p in r['predictions']))
        for j,(panel,info) in enumerate(zip(r['predictions'],r['board_2027'],strict=True)):
            rev=info['review']
            initial=panel['cls']
            if rev:
                reviews+=1
                proposed+=int(bool(rev['proposal']))
                initial=rev['initial_cls']
                if rev['adopted']:
                    if rev['proposal']['cls']!=panel['cls'] or rev['proposal']['score']!=panel['score']:
                        raise ValueError('adopted proposal differs from output')
                    adopted+=1
                    changes.append(dict(frame=n,source=r['source'],source_s=r['source_s'],
                                        index=j,before=NAMES[initial],after=NAMES[panel['cls']],
                                        score0=rev['initial_score'],score1=panel['score']))
                elif panel['cls']!=initial or panel['score']!=rev['initial_score']:
                    raise ValueError('changed prediction without accepting candidate')
            before+=int(initial!=cls)
            after+=int(panel['cls']!=cls)
    return dict(reviews=reviews,candidates=proposed,adopted=adopted,corrections=changes,
                before_conflicts=before,after_conflicts=after,frames_missing_identity=empty)


def without_up(rows):
    """Use camera-derived IPPE candidates and image detections only, no pose priors or labels."""
    observer=SensorReview()
    for r in rows:
        views,why=observer.select(r['source'],r['source_s'],r['predictions'],r['solutions'],None)
        yield dict(source=r['source'],source_s=r['source_s'],predictions=r['predictions'],
                   pose=views,chosen_by=why)


def camera_ablation(observations,truth):
    """Freeze the unknown-up selection first, then introduce labels for scoring only."""
    hidden=list(without_up(observations))
    masks={'robot':range(8),'facilities':range(8,12),'all':range(12)}
    errors={name:{key:[] for key in ('raw','hidden','known')} for name in masks}
    for r,x,g in zip(observations,hidden,truth,strict=True):
        if any(r[k]!=g[k] for k in ('source','source_s','section','frame')):
            raise ValueError('misaligned controls')
        matches=match_frame(r['predictions'],r['pose'],g['objects'])
        for i,hit in enumerate(matches):
            if hit is not None and r['pose'][i] is not None:
                obj=g['objects'][hit['gt_index']]
                for mask,classes in masks.items():
                    if obj['cls'] in classes:
                        for key,v in [('raw',r['solutions'][i]),('hidden',x['pose'][i]),('known',r['pose'][i])]:
                            errors[mask][key].append(_pose_errors(v,obj)[1])
    return {name:{k:_angular_stats(v) for k,v in groups.items()} for name,groups in errors.items()}


def real_report(rows,split,sources,scales,original=None):
    if len(rows)!=1920:
        raise ValueError('unexpected real replay length')
    report=validate_bridge(rows)
    validate_selection(rows)
    verify_extra(rows,no_vehicle=split=='val')
    if original is not None:
        report.update(unchanged_quads=compare_original(rows,original))
    for i,r in enumerate(rows):
        src=sources[i//240]
        if (r['source']!=src['id'] or r['section']!=i//240+1 or r['time_s']!=i/30
                or r['camera']!=camera_2027(src['source'],scales)):
            raise ValueError('inconsistent camera or input frame order')
    panel_views=[v for r in rows for v in r['pose'] if v is not None]
    report.update(frames=len(rows),solved=len(panel_views),fire_records=0,
                  mean_error_px=distribution([v['mean_error_px'] for v in panel_views]),
                  by_nominal_m={k:distribution([v['range_m'] for r in rows if r['camera']['nominal_m']==k
                                              for v in r['pose'] if v]) for k in [2,3,5]},
                  pose_selection=dict(Counter(x for r in rows for x in r['chosen_by'])),
                  recheck=review_stats(rows,[int(s['cls']) for s in sources for _ in range(240)]),
                  motion={str(x):motion(rows,x,original) for x in (.1,.2,.5)},
                  pose_ms=distribution([r['pose_ms'] for r in rows]))
    if split=='test':
        report.update(car_ms=distribution([r['car_ms'] for r in rows]),
                      car_candidates=sum(len(r['vehicles']) for r in rows),
                      vehicles_with_panels=sum(bool(p) for r in rows for p in r['vehicle_panels']),
                      matched_to_car=sum(i['vehicle_id']>=0 for r in rows for i in r['board_2027']))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--scale',type=Path,required=True)
    p.add_argument('--test',type=Path,required=True)
    p.add_argument('--val',type=Path,required=True)
    p.add_argument('--original',type=Path)
    p.add_argument('--stream',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    content={}
    for split,file in [('test',a.test),('val',a.val)]:
        original=read(a.original) if split=='test' and a.original else None
        sources=recordings(a.data,Path('.'),split)
        report=real_report(read(file),split,sources,json.loads(a.scale.read_text()),original)
        content[split]=dict(report,sha256=sha(file))
        print(split,report['motion']['0.2'],flush=True)
    if a.stream:
        obs=read(a.stream/'observations.jsonl')
        validate_selection(obs)
        content['ablation']=camera_ablation(obs,read(a.stream/'truth.jsonl'))
        print('camera prior control',content['ablation']['robot'],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
