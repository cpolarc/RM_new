from sim.mesh import build
from sim.geometry import panels,axes
import numpy as np
def test_mesh():
    for c in (8,9):
        builder=build(c)
        assert len(builder.vertices)>1000 and len(builder.faces)==len(builder.materials)
        v=np.asarray(builder.vertices)
        assert np.isfinite(v).all()
        for p in panels(c):
            B,T=axes(p)
            local=(v-T)@B.T
            assert (np.abs(local[:,2])<1e-5).sum()>1000
        assert set(builder.materials)>={'core','diode','bezel','graphite','rim','carrier','metal','strip'}
        assert all(max(f)<len(v) and min(f)>=0 for f in builder.faces)
def test_rig():
    from sim.geometry import rig_panel,rig_camera
    for c in (8,9):
        rig=build(c,rig=True)
        assert len(rig.vertices)>1000
        p=rig_panel(.1)
        assert p[2]>.3
        cam=rig_camera(.5,1.75,.61,.01)
        assert len(cam)==5
