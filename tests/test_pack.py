from scripts.pack import box,eligible
import numpy as np
def test_clamp():
    b=box(np.array([[1,19],[20,21],[19,48],[0,47]]))
    assert b[0]==0 and b[1]<19 and b[2]>20 and b[3]>48
def test_static():
    assert not eligible('5r1_1',dict(q=[[1364,550],[1399,554],[1390,584],[1362,588]],height=34))
