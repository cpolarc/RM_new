import numpy as np
import pytest
from train_quad.runtime import read_rows, adapt, timestamp_ms

def test_rows():
    raw=np.zeros((1,8,20),np.float32)
    raw[0,0,:8]=[10.,10.,80.,10.,80.,73.,10.,73.]
    raw[0,0,14]=.64
    raw[0,1,:8]=[0.]*8;raw[0,1,8]=.11
    rows=read_rows(raw,.20)
    assert len(rows)==1 and rows[0]['cls']==6 and rows[0]['q'][0]==[10.,10.]
    assert not read_rows(raw,.7)
    with pytest.raises(ValueError):read_rows(raw[0],.1)
    raw[0,1,15]=np.nan
    with pytest.raises(ValueError):read_rows(raw,.1)

def test_adapter():
    raw=np.zeros((1,8,20),np.float32);raw[0,0,19]=.89
    q=np.float32([[55.1,34.],[93.,31.],[97.,72.],[53.,68.]])
    for h,w in [(1080,1920),(2160,3840),(720,1280),(480,640),(800,421)]:
        x,metadata=adapt(np.zeros((h,w,3),np.uint8))
        assert x.dtype==np.uint8 and x.shape==(1,1080,1920,3) and x.flags.c_contiguous
        raw[0,0,:8]=((q+.5)*metadata['gain']-.5+metadata['pad']).ravel()
        pred=read_rows(raw,.25,metadata)
        assert len(pred)==1 and pred[0]['cls']==11 and np.allclose(q,pred[0]['q'],atol=1.e-4)
    assert timestamp_ms([1.,2.,3.,4.,5.])['p50']==3.

def test_clipped_or_nonconvex_rejected():
    raw=np.zeros((1,8,20),np.float32)
    raw[0,0,:8]=[1,4, 125,4, 125,40, 1,40]
    raw[0,1,:8]=[912,240, 939,262, 940,241, 914,263]
    raw[0,2,:8]=[912,240, 912,270, 940,270, 940,240]
    raw[0,3,:8]=[912,240, 940,240, 940,270, 912,270]
    raw[0,:4,8]=.9
    _,meta=adapt(np.zeros((481,319,3),np.uint8))
    answers=read_rows(raw,.2,meta)
    assert len(answers)==1 and answers[0]['q'][0][0]>0
