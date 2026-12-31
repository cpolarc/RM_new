from scripts.label import detect, encode, valid
import cv2 as cv
import numpy as np
from pathlib import Path
import pytest

def test_slanted():
    quad=np.float32([[102,112],[149,99],[167,176],[119,188]])
    frame=np.zeros((400,400,3),np.uint8)
    cv.polylines(frame,[quad.astype(np.int32)],True,(10,60,245),4,cv.LINE_AA)
    cv.putText(frame,'1',(115,163),cv.FONT_HERSHEY_SIMPLEX,1.3,(10,60,230),4)
    ds,_=detect(frame,0)
    assert len(ds)==1
    assert np.max(np.abs(ds[0]['q']-quad))<1.5
    assert len(encode(ds[0]['q'],0,400,400).split())==9
    assert not valid(quad[::-1])
    assert not valid(quad[[1,2,3,0]])
    assert not detect(frame,4)[0]
    frame[80:200,75:200]=(30,50,255)
    assert not detect(frame,0)[0]

@pytest.mark.parametrize('vid,k,c,n',[('2b1_1',42,4,2),('2r3_1',12,1,1),('3r1_1',12,0,2),('5b1_1',12,4,1)])
def test_real(vid,k,c,n):
    im=cv.imread(f'tmp/frames/{vid}/{k:04}.jpg')
    ds,_=detect(im,c)
    print(vid,ds)
    assert len(ds)==n
    if vid=='2r3_1':
        assert np.max(np.abs(ds[0]['q']-np.array([[810,704],[899,707],[897,789],[806,786]])))<3

def test_distant_red():
    im=cv.imread('tmp/frames/5r7_2/0000.jpg')
    ds,_=detect(im,3,threshold=96)
    assert any(528<d['q'][0,0]<540 and 718<d['q'][0,1]<728 and 27<np.ptp(d['q'][:,1])<36 for d in ds)
