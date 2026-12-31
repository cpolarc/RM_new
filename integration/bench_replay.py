"""Check and replay predictions that were frozen before reading any scene labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from delivery.video_audit import audit_container, sha
from sim.bench_path import CLIPS, FPS, FRAMES, RES, evaluate_landmarks, scene_at
from sim.geometry import camera_basis
from train_quad import NAMES
from .audit import check_timeline, validate_bridge
from .bench_metrics import match_frame, _pose_errors, _iou
from .board2027 import SensorReview
from .capture import images, observation_camera
from .debug import record
from .diagnostic_audit import finite, verify_extra, stats
from .vehicle import MODEL_SHA256


def _equal(a, b, tol):
    return np.shape(a)==np.shape(b) and np.allclose(a,b,rtol=0.,atol=tol)


def check_scene(truth):
    """Recover all transforms from the time index, including non-scored faces."""
    state=scene_at(truth['section']-1,truth['frame'])
    eye,look,roll,*_=state.camera_spec()
    cam=truth['camera']
    rot=np.diag([1.,-1.,-1.])@camera_basis(eye,look,roll)
    if (not _equal(cam['eye_world'],eye,5e-6) or not _equal(cam['cv_from_world'],rot,5e-6)
            or not _equal(cam['focal_px'],state.focal_px,.001)):
        raise ValueError('camera does not match the trajectory')
    panels=((m,i,p) for m in state.instances for i,p in enumerate(m.panels))
    for (model,i,panel),obj in zip(panels,truth['objects'],strict=True):
        q,center,normal=evaluate_landmarks(state,model,panel)
        d=np.linalg.norm(eye-center)
        dot=normal@(eye-center)/d
        if (obj['id']!=f'{model.tag}.{i}' or obj['cls']!=model.cls
                or not _equal(center,obj['center_world'],5e-6)
                or not _equal(rot@normal,obj['normal_camera'],1.e-5)
                or not _equal(q,obj['q'],.004)
                or not _equal(d,obj['range_m'],1.e-5)
                or not _equal(dot,obj['incidence'],1.e-5)
                or not 0<=obj['projection_delta_px']<=.004):
            raise ValueError('mismatched plate geometry or identity')
        vis=obj['visible_fraction']
        xy=np.asarray(obj['q'])
        inside=np.all(xy>=0) and np.all(xy<np.asarray(RES)-1)
        reasons=('backface' if obj['incidence']<=0 else 'clipped' if not inside else
                 'occluded' if vis<.8 else 'grazing' if obj['incidence']<.30 else 'eligible')
        if (not 0<=vis<=1 or abs(vis*49-round(vis*49))>1.e-7
                or (obj['incidence']<=0 and vis>0) or obj['status']!=reasons
                or obj['eligible'] is not (reasons=='eligible')):
            raise ValueError('inconsistent visibility status')


def join(index,sensor,car,obs,gt):
    """Reject a wrong time, different pixels or previous matching before associating."""
    k,i=divmod(index,FRAMES)
    required={'section','frame','source','source_s','pixels','vehicles','car_ms',
              'vehicle_backend','vehicle_model'}
    if not all(isinstance(row,dict) for row in (sensor,car,obs,gt)):
        raise ValueError('expected four JSON objects')
    if not required <= car.keys() <= obs.keys():
        raise ValueError('incomplete vehicle record')
    for row in (sensor,car,obs,gt):
        if row['section']!=k+1 or row['frame']!=i:
            raise ValueError('frame index mismatch')
    for row in (car,obs,gt):
        if row['source']!=f'scene_{k+1:02d}' or row['source_s']!=i/FPS:
            raise ValueError('crossed streams')
    if (obs['time_s']!=index/FPS or any(key in obs for key in ('objects','matches','truth'))
            or obs['fire_command'] is not None or obs['pixels']!=sensor['pixels']
            or any(obs[key]!=value for key,value in car.items())
            or car['vehicle_model']!=MODEL_SHA256 or obs['camera']!=sensor['camera']
            or obs['camera']!=observation_camera(gt['camera'])):
        raise ValueError('prediction and sensor evidence differ')
    check_scene(gt)
    targets=gt['objects']
    matches=match_frame(obs['predictions'],obs['pose'],targets)
    return dict(obs,objects=targets,matches=matches)


def _same_result(expected,actual):
    """Allow numerical drift in recomputed quantities, never in IDs, flags or structure."""
    if type(expected) is float:
        return finite(actual) and abs(expected-actual)<=1.e-7
    if type(actual) is not type(expected):
        return False
    if isinstance(expected,dict):
        return expected.keys()==actual.keys() and all(
            _same_result(v,actual[k]) for k,v in expected.items())
    if isinstance(expected,list):
        return len(expected)==len(actual) and all(
            _same_result(a,b) for a,b in zip(expected,actual,strict=True))
    return expected==actual


def validate_selection(rows):
    """Replay causal choices from recorded candidates alone, including unmatched boards."""
    reviewer=SensorReview()
    for index,row in enumerate(rows,1):
        try:
            views,reasons=reviewer.select(row['source'],row['source_s'],row['predictions'],
                                          row['solutions'],row['camera']['up_camera'])
            if reasons!=row['chosen_by'] or not _same_result(views,row['pose']):
                raise ValueError('chosen pose or reason differs from replay')
        except (KeyError,IndexError,TypeError,ValueError) as error:
            raise ValueError(f'selection row {index}: {error}') from error


def frames(stream):
    with ((stream/'cars.jsonl').open() as cars,(stream/'observations.jsonl').open() as observed,
          (stream/'truth.jsonl').open() as truth):
        tracks=zip(range(len(CLIPS)*FRAMES),images(stream),cars,observed,truth,strict=True)
        for index,(image,meta),car,obs,gt in tracks:
            try:
                yield image,join(index,meta,json.loads(car),json.loads(obs),json.loads(gt))
            except (KeyError,IndexError,ValueError,TypeError) as error:
                raise ValueError(f'frame {index}: {error}') from error


def distribution(values):
    if not values:
        return None
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('invalid sample')
    med,p95=np.percentile(values,[50,95])
    return dict(n=len(values),p50=float(med),mean=float(values.mean()),p95=float(p95),max=float(values.max()))


def _overlap_with_excluded(prediction,objects):
    q=np.asarray(prediction['q'])
    # Exclude the hidden reverse face of a distant board from this extra diagnostic.
    return any(o['status'] in ('grazing','occluded','clipped') and o['visible_fraction']>0
               and _iou(q,np.asarray(o['q']))>=.5 for o in objects)


class _Counts:
    def __init__(self):
        self.eligible=self.matched=self.wrong=self.predictions=self.extra=self.ignored=0
        self.distance,self.angle,self.corner,self.overlap=[],[],[],[]
        self.relative,self.ref,self.initial_angle,self.initial_dist=[],[],[],[]

    def append(self,hit,truth,solution):
        self.matched+=1
        self.wrong+=int(not hit['same_class'])
        self.corner.append(hit['corner_px'])
        self.overlap.append(hit['iou'])
        if hit['range_error_cm'] is not None:
            self.distance.append(hit['range_error_cm'])
            self.angle.append(hit['normal_error_deg'])
            self.ref.append(truth['range_m'])
            self.relative.append(hit['range_error_cm']/truth['range_m'])
            dist,angle=_pose_errors(solution,truth)
            self.initial_angle.append(angle)
            self.initial_dist.append(dist)

    def export(self):
        return dict(eligible=self.eligible,predictions=self.predictions,matched=self.matched,
                    wrong=self.wrong,correct=self.matched-self.wrong,missed=self.eligible-self.matched,
                    unmatched_predictions=self.extra,overlap_with_excluded=self.ignored,
                    pose_count=len(self.distance),range_error_cm=distribution(self.distance),
                    relative_error_pct=distribution(self.relative),reference_m=distribution(self.ref),
                    normal_error_deg=distribution(self.angle),corner_px=distribution(self.corner),
                    iou=distribution(self.overlap),initial_normal_error_deg=distribution(self.initial_angle),
                    initial_range_error_cm=distribution(self.initial_dist),
                    initial_large_direction_errors=sum(v>30. for v in self.initial_angle),
                    large_direction_errors=sum(v>30. for v in self.angle))


def summarize(rows):
    all_plates=_Counts()
    cls=[_Counts() for _ in NAMES]
    status=Counter()
    confusions=Counter()
    decisions=Counter()
    matched_decisions=Counter()
    for row in rows:
        decisions.update(row.get('chosen_by',[]))
        for obj in row['objects']:
            status[obj['status']]+=1
            if obj['eligible']:
                for counts in (all_plates,cls[obj['cls']]):
                    counts.eligible+=1
        for j,(pred,hit,sol) in enumerate(zip(row['predictions'],row['matches'],row['solutions'],strict=True)):
            for counts in (all_plates,cls[pred['cls']]):
                counts.predictions+=1
            if hit is None:
                ignored=_overlap_with_excluded(pred,row['objects'])
                for counts in (all_plates,cls[pred['cls']]):
                    counts.extra+=1
                    counts.ignored+=int(ignored)
                continue
            obj=row['objects'][hit['gt_index']]
            for counts in (all_plates,cls[obj['cls']]):
                counts.append(hit,obj,sol)
            if not hit['same_class']:
                confusions[f"{NAMES[obj['cls']]} -> {NAMES[pred['cls']]}"]+=1
            if 'chosen_by' in row:
                matched_decisions[row['chosen_by'][j]]+=1
    return dict(frames=len(rows),frames_without_detections=sum(not r['predictions'] for r in rows),
                status=dict(status),**all_plates.export(),confusions=dict(confusions),pose_selection=dict(decisions),
                matched_pose_selection=dict(matched_decisions),
                by_class={name:counter.export() for name,counter in zip(NAMES,cls,strict=True)})


def _checked_summary(rows):
    if len(rows)!=len(CLIPS)*FRAMES:
        raise ValueError('missing output frames')
    report=validate_bridge(rows)
    validate_selection(rows)
    verify_extra(rows)
    summary=summarize(rows)
    if min(item['eligible'] for item in summary['by_class'].values())<=0:
        raise ValueError('not all twelve classes represented')
    return report,summary


def score_stream(stream,out):
    """Score a complete capture on any platform without a video writer or display."""
    if out.exists():
        raise FileExistsError(out)
    _,summary=_checked_summary([row for _,row in frames(stream)])
    payload=json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x',encoding='utf-8') as f:
        f.write(payload)
    print(out, summary['correct'], '/', summary['eligible'], 'correct')


def audit(stream,out,model, *, require_cuda=True):
    """Re-read the sealed observations independently of the recorder, then decode every frame."""
    rows=[]
    raw_hashes=set()
    gpu=set()
    max_delta=0.
    with ((stream/'observations.jsonl').open() as source,(stream/'truth.jsonl').open() as truth,
          out.with_suffix('.jsonl').open() as overlay):
        for n,(s,t,o) in enumerate(zip(source,truth,overlay,strict=True)):
            before,gt,after=map(json.loads,(s,t,o))
            expected=match_frame(before['predictions'],before['pose'],gt['objects'])
            if (any(after[key]!=value for key,value in before.items())
                    or after['objects']!=gt['objects'] or not _same_result(expected,after['matches'])):
                raise ValueError(f'recorded row {n+1} differs from sealed observations')
            if require_cuda and (before['backend']!='cuda' or before['vehicle_backend']!='cuda'):
                raise ValueError('expected both detectors on CUDA')
            render=gt['render']
            gpu.update(render['gpus'])
            if (render['engine']!='CYCLES' or render['raw']!='linear16'
                    or not any('6000D' in name for name in render['gpus'])):
                raise ValueError('unexpected rendering backend')
            raw_hashes.add(gt['sha256'])
            max_delta=max(max_delta,max(o['projection_delta_px'] for o in gt['objects']))
            rows.append(after)
    count=len(CLIPS)*FRAMES
    report,summary=_checked_summary(rows)
    video=audit_container(out,count,FPS,nsegments=len(CLIPS))
    video['max_pts_error_s']=check_timeline(out,count,FPS)
    sections=[]
    for j,title in enumerate(CLIPS):
        section=summarize(rows[j*FRAMES:(j+1)*FRAMES])
        section.pop('by_class')
        sections.append(dict(id=j+1,title=title,start_s=j*FRAMES/FPS,**section))
    report.update(video=video,stats=stats(rows),summary=summary,clips=sections,model_sha256=sha(model),
                  vehicle_sha256=MODEL_SHA256,log_sha256=sha(out.with_suffix('.jsonl')),
                  source={s:sha(stream/(s+'.jsonl')) for s in ('sensor','truth','cars','observations')},
                  backend=rows[0]['backend'],devices=sorted(gpu),unique_raw_images=len(raw_hashes),
                  max_projection_delta_px=max_delta,fire_records=0)
    path=out.with_suffix('.audit.json')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(path, report['bridge'], {k:v for k,v in summary.items() if k!='by_class'},flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,default=Path('model/armor.onnx'))
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--audit-only',action='store_true')
    mode.add_argument('--metrics-only',action='store_true',
                      help='write per-class JSON from a full stream without recording an MP4')
    p.add_argument('--allow-cpu-detection',action='store_true')
    a=p.parse_args()
    cv.setNumThreads(1)
    if a.metrics_only:
        if a.out.suffix.lower()!='.json':
            p.error('--metrics-only requires a .json output path')
        score_stream(a.stream,a.out)
        return
    if not a.audit_only:
        record(frames(a.stream),a.out,FPS,len(CLIPS),FRAMES)
    else:
        # Include encoded and decoded sensor hashes when validating an existing recording.
        for _ in frames(a.stream):
            pass
    audit(a.stream,a.out,a.model,require_cuda=not a.allow_cpu_detection)


if __name__=='__main__':
    main()
