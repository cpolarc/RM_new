from train_quad.slices import stratify, by_source, size_bucket
import numpy as np

def sample(i,size):
    return {'cls':i,'q':np.array([[11.,11.],[11.+size,11.],[11.+size,11.+size],[11.,11.+size]]).tolist()}
def test_stratify():
    gt={1:[sample(1,21)],2:[sample(3,31),sample(3,40)],3:[sample(10,37)],4:[sample(6,65)],5:[sample(7,30),sample(7,82)]}
    p={i:[dict(o,score=.9) for o in row] for i,row in gt.items()}
    assert size_bucket(gt[2])=='small'
    assert size_bucket(gt[5])=='large'
    s=stratify(gt,p,.25)
    assert s['real_small']['images']==2 and s['real_small']['overall']['tp']==3
    assert s['real_large']['overall']['gt']==2 and s['real_medium']['overall']['gt']==1
    assert s['blender_small']['overall']['tp']==1
    g=by_source(gt,p,.25,[dict(id=i,source=str(i//2),kind='real' if i!=3 else 'blender') for i in gt])
    assert len(g)==3 and g['1']['images']==1
