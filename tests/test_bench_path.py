"""Optical simulation contract. Includes cases which a single moving panel cannot represent."""
import numpy as np
import pytest
from sim.bench_path import scene_at, CLIPS, FRAMES, FPS, CAR_PANELS, evaluate_landmarks


def test_fixture_coverage_and_timing():
    assert len(CLIPS)==16 and (FRAMES,FPS)==(120,30)
    assert {m.cls for k in range(16) for m in scene_at(k,0).instances}==set(range(12))
    assert len(CAR_PANELS)==4
    assert np.allclose([p[3] for p in CAR_PANELS],np.deg2rad(15))
    assert np.allclose([p[0] for p in CAR_PANELS],np.arange(4)*np.pi/2)
    assert np.ptp([p[2] for p in CAR_PANELS])<=.1
    assert any(len(scene_at(k,0).instances)>1 for k in range(16))


@pytest.mark.parametrize('k',range(16))
def test_camera_and_motion(k):
    first=scene_at(k,0)
    assert first==scene_at(k,0)
    body=[]
    nseen=0
    for i in range(FRAMES):
        s=scene_at(k,i)
        assert s.time_s==pytest.approx(i/FPS)
        assert s.focal_px>0 and s.camera_spec()[3]==(1920,1080)
        assert [m.cls for m in s.instances]==[m.cls for m in first.instances]
        assert len(set(m.tag for m in s.instances))==len(s.instances)
        body.append([m.position for m in s.instances])
        for m in s.instances:
            assert len(m.panels)==(4 if m.cls<8 else 3 if m.cls%2 else 6)
            for panel in m.panels:
                q,ctr,normal=evaluate_landmarks(s,m,panel)
                assert q.shape==(4,2) and np.isfinite(q).all()
                assert np.isclose(np.linalg.norm(normal),1.)
                assert np.linalg.norm(ctr-s.camera_spec()[0])>1.50
                if np.all(q.min(0)>[5,365]) and np.all(q.max(0)<[1915,1072]):
                    nseen+=1
        if len(s.instances)==2:
            p,q=s.instances
            assert np.linalg.norm(np.subtract(p.position,q.position)[:2])>.94
    assert nseen>=FRAMES
    assert np.max(np.linalg.norm(np.diff(body,axis=0),axis=2))*FPS<3.2


def test_fixed_base_spinning_outpost():
    for k in (8,9,10,11):
        m=scene_at(k,0).instances[0]
        last=scene_at(k,FRAMES-1).instances[0]
        assert m.position==last.position and m.yaw==last.yaw
        if m.cls%2:
            assert (last.spin-m.spin)/((FRAMES-1)/FPS)==pytest.approx(.8*np.pi)
        else:
            assert last.spin==m.spin==0


@pytest.mark.parametrize('k,i',[(-1,0),(16,0),(3,-1),(3,FRAMES)])
def test_invalid_scenario(k,i):
    with pytest.raises(ValueError):
        scene_at(k,i)


def test_fixed_column_turning_middle_union():
    from sim.mesh import Mesh
    complete, fixed, rotor = Mesh(), Mesh(), Mesh()
    complete.outpost()
    fixed.outpost(supports=False)
    rotor.outpost_mounts()
    assert len(complete.faces)==len(fixed.faces)+len(rotor.faces)
    assert sorted(complete.vertices)==sorted(fixed.vertices+rotor.vertices)
    z=np.array(rotor.vertices)[:,2]
    assert z.min()>1 and z.max()<1.5
    assert np.max(np.array(fixed.vertices)[:,2])>z.max()


def test_new_panel_scale_separate_from_training_geometry():
    from sim.bench_path import BENCH_PITCH
    from sim.geometry import plate_corners,led_points,axes
    from sim.mesh import Mesh
    q=plate_corners(CAR_PANELS[0],pitch=BENCH_PITCH)
    lengths=np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1)
    np.testing.assert_allclose(lengths,[.1105,.0975,.1105,.0975])
    assert np.linalg.norm(np.diff(plate_corners(CAR_PANELS[0])[:2],axis=0))==pytest.approx(.102)
    for cid in range(12):
        mesh=Mesh()
        mesh.module(cid,CAR_PANELS[0],pitch=BENCH_PITCH)
        basis,center=axes(CAR_PANELS[0])
        coords=(np.asarray(mesh.vertices)-center)@basis.T
        diodes=np.array([coords[f,:2].mean(axis=0) for f,m in zip(mesh.faces,mesh.materials) if m=='core'])
        np.testing.assert_allclose(diodes,led_points(cid,pitch=BENCH_PITCH),atol=1e-10)
        np.testing.assert_allclose(np.ptp(diodes,axis=0),[.1105,.0975])
