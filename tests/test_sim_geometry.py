from sim.geometry import panels, led_points, camera_basis, project, plate_corners, camera_spec
import numpy as np

def test_lights():
    for cid,n in ((8,136),(9,122),(10,136),(11,122)):
        a=led_points(cid)
        assert a.shape==(n,2) and len(np.unique(a,axis=0))==n
        assert np.allclose(a.min(0),[-.051,-.045]) and np.allclose(a.max(0),[.051,.045])
        assert not np.allclose(a,0)
        assert not any(np.allclose(p,[.051,.045]) for p in a)
    assert np.allclose(led_points(8),led_points(10))
    assert np.allclose(led_points(9),led_points(11))
def test_panel_positions():
    for cid in range(8,12):
        a=panels(cid)
        assert len(a)==(3 if cid%2 else 6)
        if cid%2:
            assert np.allclose(sorted(p[2] for p in a),[1.164,1.266,1.368])
            assert np.allclose([p[1] for p in a],.275)
        for p in a:
            q=plate_corners(p)
            assert q.shape==(4,3)
            assert np.allclose(np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1),[.102,.09,.102,.09])
def test_projection():
    for cid in range(8,12):
        eye,look,roll,res,lens=camera_spec(cid,0.,4.2,.72,0.)
        q=project(plate_corners(panels(cid)[0]),eye,look,roll,res,lens)
        assert np.all(q>=1) and np.all(q<np.array(res)-1)
        assert q[0,0]<q[1,0] and q[1,1]<q[2,1] and q[3,0]<q[2,0]
        B=camera_basis(eye,look,roll)
        assert np.allclose(B@B.T,np.eye(3)) and np.linalg.det(B)>.999
