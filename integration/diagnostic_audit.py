"""Check recorded diagnostics, including independently reconstructing the board projection."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from delivery.video_audit import sha
from train_quad.video_predict import recordings
from .audit import validate_bridge
from .debug import camera_for, pair_vehicles
from .vehicle import MODEL_SHA256


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def verify_pose(view, q, f, pitch_m=.006):
    if view is None:
        return
    if not all(finite(view[k]) for k in ['yaw_deg','pitch_deg','roll_deg','range_m','mean_error_px']):
        raise ValueError('invalid board diagnostics')
    if view['range_m']<=0 or (view['gap_px'] is not None and
                              (not finite(view['gap_px']) or view['gap_px']<0)):
        raise ValueError('invalid range or solution gap')
    pitch,yaw,roll=np.deg2rad([view['pitch_deg'],view['yaw_deg'],view['roll_deg']])
    a,b,c=np.cos([pitch,yaw,roll])
    u,v,w=np.sin([pitch,yaw,roll])
    rot=(np.array([[c,-w,0],[w,c,0],[0,0,1]]) @
         np.array([[b,0,v],[0,1,0],[-v,0,b]]) @ np.array([[1,0,0],[0,a,-u],[0,u,a]]))
    origin=np.array([959.5,539.5])
    ray=np.append(np.asarray(view['axes'][0])-origin,f)
    t=ray*view['range_m']/np.linalg.norm(ray)
    w,h=8.5*pitch_m,7.5*pitch_m
    points=np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0],
                     [0,0,0],[.036,0,0],[0,.036,0],[0,0,-.036]])
    camera=points@rot.T+t
    projected=camera[:,:2]*f/camera[:,2:]+origin
    err=np.linalg.norm(np.asarray(q)-projected[:4],axis=1).mean()
    if (min(camera[:,2])<=0 or not np.allclose(projected,view['reprojected']+view['axes'],
                                                atol=.002,rtol=0)
            or abs(err-view['mean_error_px'])>.002):
        raise ValueError('inconsistent range, orientation, axes, or reprojection')


def verify_extra(rows, *, no_vehicle=False):
    for i,r in enumerate(rows):
        try:
            if r['fire_command'] is not None:
                raise ValueError('offline viewer must not contain a command')
            f=r['camera']['focal_px']
            if not finite(f) or f<=0:
                raise ValueError('invalid camera scale')
            for dt in ([r['pose_ms']] if no_vehicle else [r['car_ms'],r['pose_ms']]):
                if not finite(dt) or dt<0:
                    raise ValueError('invalid latency')
            for v in r['vehicles']:
                l,t,x,y=v['box']
                if not (0<=l<x<=1920 and 0<=t<y<=1080 and .64999<=v['score']<=1.00001):
                    raise ValueError('bad car proposal')
            owners=pair_vehicles(r['vehicles'],r['tdt'])
            if 'board_2027' in r:
                owners=[[] for _ in r['vehicles']]
                for j,(item,p) in enumerate(zip(r['board_2027'],r['predictions'],strict=True)):
                    q=np.array(p['q'])
                    lo,hi=q.min(0),q.max(0)
                    wh=hi-lo
                    candidates=[]
                    for idx,car in enumerate(r['vehicles']):
                        a,b=np.array(car['box']).reshape(2,2)
                        v=b-a
                        center=q.mean(0)
                        overlap=np.minimum(hi,b)-np.maximum(lo,a)
                        if (p['cls']<8 and np.all(center>=a) and np.all(center<b)
                                and np.all(v>=1.25*wh) and v.prod()>=4*wh.prod()
                                and overlap.prod()>=.8*wh.prod()):
                            candidates.append((v.prod(),idx))
                    expected=min(candidates)[1] if candidates else -1
                    if item['vehicle_id']!=expected:
                        raise ValueError('unexpected car ownership')
                    if expected>=0:
                        owners[expected].append(j)
            if r['vehicle_panels']!=owners:
                raise ValueError('car/plate linkage mismatch')
            pitch=r['camera'].get('pitch_m',.006)
            for view,p in zip(r['pose'],r['predictions'],strict=True):
                verify_pose(view,p['q'],f,pitch)
            if 'solutions' in r:
                for sol,p in zip(r['solutions'],r['predictions'],strict=True):
                    verify_pose(sol,p['q'],f,pitch)
                    if sol and sol['alternate'] is not None:
                        alt=sol['alternate']
                        verify_pose(alt,p['q'],f,pitch)
                        if abs(alt['mean_error_px']-sol['mean_error_px']-sol['gap_px'])>1.e-7:
                            raise ValueError('IPPE alternative gap differs')
        except (KeyError,ValueError,IndexError,TypeError) as exc:
            raise ValueError(f'diagnostic row {i+1}: {exc}') from exc


def stats(rows):
    views=[p for row in rows for p in row['pose'] if p is not None]

    def quantile(seq):
        if not seq:
            return None
        return dict(zip(('p05','p50','p95'),np.percentile(seq,[5,50,95]).tolist()))

    return dict(frames=len(rows),detections=sum(len(row['pose']) for row in rows),
                solved=len(views),range_m=quantile([v['range_m'] for v in views]),
                mean_error_px=quantile([v['mean_error_px'] for v in views]),
                close_pairs=sum(v['gap_px'] is not None and v['gap_px']<.15 for v in views),
                car_candidates=sum(len(row['vehicles']) for row in rows),
                car_with_panel=sum(bool(ids) for row in rows for ids in row['vehicle_panels']),
                frames_with_car_and_panel=sum(any(row['vehicle_panels']) for row in rows),
                car_ms=quantile([row['car_ms'] for row in rows]),
                pose_ms=quantile([row['pose_ms'] for row in rows]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mp4',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos',type=Path,default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    a=p.parse_args()
    path=a.mp4.with_suffix('.jsonl')
    root=path.parent
    scales=json.loads((root/'scale.json').read_text())
    sources=recordings(a.data,a.videos,'test')
    all_rows=[json.loads(s) for s in path.read_text().splitlines()]
    report=validate_bridge(all_rows)
    verify_extra(all_rows)
    with a.baseline.open() as ref, (root/'vehicles.jsonl').open() as veh:
        for i,(r,old,car) in enumerate(zip(all_rows,ref,veh,strict=True)):
            baseline,cache=json.loads(old),json.loads(car)
            for key in ['source','source_s','time_s','predictions','tdt','fyt']:
                if r[key]!=baseline[key]:
                    raise ValueError(f'frame {i} changed {key}')
            if any(r[k]!=cache[k] for k in cache) or cache['vehicle_model']!=MODEL_SHA256:
                raise ValueError(f'frame {i} vehicle mismatch')
            src=sources[i//240]
            if (r['camera']!=camera_for(src['source'],scales) or r['section']!=1+i//240
                    or r['source']!=src['id']):
                raise ValueError('camera/source mismatch')
    if len(all_rows)!=1920:
        raise ValueError('incorrect number of recorded frames')
    report.update(sha256=sha(path),compared_frames=len(all_rows),fire_records=0,
                  total=stats(all_rows),by_clip=[dict(source=src['id'],camera=all_rows[i*240]['camera'],
                  **stats(all_rows[i*240:(i+1)*240])) for i,src in enumerate(sources)])
    out=path.with_suffix('.diagnostics.json')
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(out,report['total'])


if __name__=='__main__':
    main()
