from scripts.teacher import predict
import numpy as np
def test_exact():
    x=np.eye(8,dtype='float32')
    y=np.arange(64).reshape(8,8)/64
    classes,q,margin=predict(x,x,x,x,np.arange(8),y)
    assert classes.tolist()==list(range(8)) and margin.min()>.5
    assert np.abs(q-y).max()<.04
