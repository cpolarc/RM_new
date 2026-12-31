"""End-to-end safeguards for independently rendered ground truth and offline playback."""
from copy import deepcopy
import json

import numpy as np
import pytest

from integration import bench_replay
from integration.bench_replay import check_scene, join, summarize
from integration.capture import observation_camera
from integration.vehicle import MODEL_SHA256
from sim.bench_path import scene_at, evaluate_landmarks, BENCH_PITCH
from sim.geometry import camera_basis


def sample():
    state=scene_at(0,0)
    eye,look,roll,*_=state.camera_spec()
    rotation=np.diag([1,-1,-1])@camera_basis(eye,look,roll)
    objs=[]
    model=state.instances[0]
    for i,panel in enumerate(model.panels):
        q,center,n=evaluate_landmarks(state,model,panel)
        distance=np.linalg.norm(eye-center)
        fraction=float((eye-center)@n/distance)
        objs.append(dict(id=f'car.{i}',cls=0,q=q.tolist(),range_m=float(distance),
                         center_world=center.tolist(),normal_camera=(rotation@n).tolist(),
                         incidence=fraction,visible_fraction=float(fraction>0),eligible=fraction>0,
                         status='eligible' if fraction>0 else 'backface',projection_delta_px=0.))
    camera=dict(kind='simulation',eye_world=eye.tolist(),cv_from_world=rotation.tolist(),
                focal_px=state.focal_px,pitch_m=BENCH_PITCH,center_px=[959.5,539.5],distortion=[0]*5)
    truth=dict(section=1,frame=0,source='scene_01',source_s=0.,objects=objs,camera=camera)
    meta=dict(section=1,frame=0,pixels='a'*64,camera=observation_camera(camera))
    car=dict(section=1,frame=0,pixels=meta['pixels'],source='scene_01',source_s=0.,
             vehicle_model=MODEL_SHA256,vehicles=[],car_ms=1.,vehicle_backend='cuda')
    obs=dict(car,time_s=0.,camera=meta['camera'],fire_command=None,
             predictions=[dict(cls=2,q=objs[0]['q'])],pose=[None],solutions=[None],backend='cuda')
    return meta,car,obs,truth


def test_join_preserves_prediction_and_counts_class_errors_separately():
    meta,car,obs,gt=sample()
    before=deepcopy(obs)
    row=join(0,meta,car,obs,gt)
    assert before==obs and 'objects' not in obs
    assert row['matches'][0]['iou']==pytest.approx(1.) and not row['matches'][0]['same_class']
    s=summarize([row])
    assert (s['eligible'],s['matched'],s['missed'],s['wrong'],s['correct'])==(2,1,1,1,0)
    assert s['pose_count']==0 and s['range_error_cm'] is None and s['unmatched_predictions']==0
    assert s['by_class']['red_1']['wrong']==1 and s['by_class']['red_4']['predictions']==1


@pytest.mark.parametrize('key,value',[('pixels','x'),('section',2),('source_s',.04),
                                       ('camera',{}),('time_s',.1),('objects',[]),
                                       ('fire_command',False),('vehicle_model','x')])
def test_rejects_mixed_sources_or_prejoined_truth(key,value):
    meta,car,obs,gt=sample()
    obs[key]=value
    with pytest.raises(ValueError):
        join(0,meta,car,obs,gt)


@pytest.mark.parametrize('field',['section','frame','source','source_s','vehicle_model',
                                  'vehicle_backend','car_ms','vehicles','pixels'])
def test_rejects_incomplete_vehicle_stream(field):
    meta,car,obs,gt=sample()
    del car[field]
    with pytest.raises(ValueError):
        join(0,meta,car,obs,gt)


def test_rejects_invalid_vehicle_json_type():
    meta,_,obs,gt=sample()
    with pytest.raises(ValueError):
        join(0,meta,[],obs,gt)


def selection_rows():
    _,_,obs,_=sample()
    first=dict(yaw_deg=-25.,pitch_deg=-15.,roll_deg=0.,range_m=3.,mean_error_px=.15,
               gap_px=None,axes=[[10.,11.],[12.,13.]])
    other=dict(first,yaw_deg=25.,pitch_deg=15.,mean_error_px=.12,gap_px=.03)
    obs.update(camera={'up_camera':None},solutions=[dict(first,alternate=None)],
               chosen_by=['reprojection'],pose=[deepcopy(first)])
    second=dict(obs,source_s=1/30,solutions=[dict(other,alternate=first)],
                chosen_by=['continuity'],pose=[dict(first,gap_px=.03)])
    reset=dict(second,source='scene_02',source_s=0.,chosen_by=['reprojection'],pose=[other])
    return deepcopy([obs,second,reset])


def test_replays_selection_in_order_and_resets_on_scene_change():
    rows=selection_rows()
    rows[0]['pose'][0]['axes'][0][0]+=1e-9
    rows[1]['pose'][0]['range_m']+=1e-9
    before=deepcopy(rows)
    bench_replay.validate_selection(iter(rows))
    assert rows==before


@pytest.mark.parametrize('patch',[dict(pose=[None]),dict(pose=[]),dict(chosen_by=['mount']),
                                  dict(chosen_by=[]),dict(solutions=[None])])
def test_rejects_wrong_or_missing_selection(patch):
    rows=selection_rows()
    rows[1].update(patch)
    with pytest.raises(ValueError,match='selection'):
        bench_replay.validate_selection(rows)


def test_rejects_changed_pose_even_with_correct_selection_reason():
    rows=selection_rows()
    rows[1]['pose'][0]['range_m']+=.001
    with pytest.raises(ValueError,match='selection'):
        bench_replay.validate_selection(rows)


def test_summary_distinguishes_all_selections_from_matched_only():
    meta,car,obs,gt=sample()
    obs['predictions'].append(deepcopy(obs['predictions'][0]))
    obs.update(pose=[None,None],solutions=[None,None],chosen_by=['reprojection','mount'])
    summary=summarize([join(0,meta,car,obs,gt)])
    assert summary['pose_selection']=={'reprojection':1,'mount':1}
    assert summary['matched_pose_selection']=={'reprojection':1}
    assert summary['unmatched_predictions']==1


@pytest.mark.parametrize('key,value',[('id','car.1'),('cls',3),('range_m',1.),
        ('center_world',[0.,0.,0.]),('normal_camera',[0.,0.,1.]),('incidence',.2),
        ('q',[[1,2]]*4),('eligible',False),('visible_fraction',.5),('status','backface')])
def test_geometric_audit_rejects_corrupt_labels(key,value):
    *_,gt=sample()
    gt['objects'][0][key]=value
    with pytest.raises(ValueError):
        check_scene(gt)


def test_empty_predictions_and_explicitly_excluded_plate_are_separate():
    meta,car,obs,gt=sample()
    gt['objects'][0].update(visible_fraction=36/49,status='occluded',eligible=False)
    obs.update(predictions=[],pose=[],solutions=[])
    row=join(0,meta,car,obs,gt)
    s=summarize([row])
    assert s['missed']==1 and s['predictions']==0 and s['frames_without_detections']==1
    assert s['status']==dict(backface=2,eligible=1,occluded=1)


def test_range_error_is_absolute_and_normal_uses_directed_angle():
    meta,car,obs,gt=sample()
    p=dict(range_m=gt['objects'][0]['range_m']-.02,roll_deg=0.,yaw_deg=0.,pitch_deg=0.)
    obs.update(pose=[p],solutions=[p])
    row=join(0,meta,car,obs,gt)
    s=summarize([row])
    assert s['range_error_cm']['p50']==pytest.approx(2.)
    assert s['normal_error_deg']['p95']>30
    assert s['pose_count']==1 and s['large_direction_errors']==1


def test_headless_score_rejects_partial_capture(monkeypatch,tmp_path):
    monkeypatch.setattr(bench_replay,'frames',lambda stream:iter([]))
    target=tmp_path/'metrics.json'
    with pytest.raises(ValueError,match='missing'):
        bench_replay.score_stream(tmp_path,target)
    assert not target.exists()


def test_headless_score_uses_the_same_summary_without_recording(monkeypatch,tmp_path):
    meta,car,obs,gt=sample()
    row=join(0,meta,car,obs,gt)
    monkeypatch.setattr(bench_replay,'frames',lambda stream:iter([(None,row)]))
    monkeypatch.setattr(bench_replay,'CLIPS',['sample'])
    monkeypatch.setattr(bench_replay,'FRAMES',1)
    monkeypatch.setattr(bench_replay,'NAMES',['red_1'])
    row['predictions'][0]['cls']=0
    row['matches'][0]['same_class']=True
    calls=[]
    for name in ('validate_bridge','validate_selection','verify_extra'):
        monkeypatch.setattr(bench_replay,name,lambda rows,n=name:calls.append(n))
    target=tmp_path/'out'/'metrics.json'
    bench_replay.score_stream(tmp_path,target)
    assert calls==['validate_bridge','validate_selection','verify_extra']
    assert json.loads(target.read_text())==summarize([row])
    with pytest.raises(FileExistsError):
        bench_replay.score_stream(tmp_path,target)
