import numpy as np
import pytest
from train_quad import NAMES
from train_quad.infer import prepare, results, resolve, output_record
from train_quad.data import target_geometry

def test_rgb_normalized():
    a=np.zeros((101,349,3),np.uint8)
    a[:,:,2]=255
    y=prepare(a,640)
    assert y.shape==(1,3,384,640)
    assert y.dtype==np.float32 and y.flags.c_contiguous
    assert list(y[0,:,192,320])==[1,0,0]
    assert np.allclose(y[0,:,0,0],[114/255]*3)
def test_record():
    q=np.array([[33.,45.],[83.,44.],[80.,93.],[34.,96.]])
    source=(350,200)
    _,pad,gain=target_geometry(640,source)
    p=np.zeros((4,20),np.float32)
    p[0,:8]=((q+.5)*gain-.5+pad).ravel()
    p[0,18]=.92
    z=results(p,640,source,.25)
    assert len(z)==1 and z[0]['cls']==10
    assert np.allclose(np.array(z[0]['q']),q)
    r=output_record('plate.jpg',source,z)
    assert r['detections'][0]['name']==NAMES[10]
    assert r['width']==350 and r['height']==200
    assert r['order']==['TL','TR','BR','BL']
    assert np.allclose(r['detections'][0]['corners_px'],q)
    assert len(results(p,640,source,.95))==0
def test_nms_threshold_after_merge():
    p=np.zeros((3,20),np.float32)
    p[0,:8]=[40.,40.,80.,40.,80.,80.,40.,80.]
    p[1,:8]=p[0,:8]+2
    p[0,9]=.289;p[1,9]=.222
    low=results(p,640,(640,384),.20)
    high=results(p,640,(640,384),.25)
    assert len(low)==1 and low==high
def test_resolve():
    assert resolve(960,{},None)==(960,.25)
    assert resolve(None,{'width':'1280','threshold':'.31'},None)==(1280,.31)
    assert resolve(960,{'width':'960','threshold':'.31'},.4)==(960,.4)
    with pytest.raises(ValueError):resolve(999,{},.4)
    with pytest.raises(ValueError):resolve(640,{},-.2)
    with pytest.raises(ValueError):results(np.ones((10,21)),640,(640,384),.25)
