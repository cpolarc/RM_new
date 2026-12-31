from dataset_tools.publish import encoded, resolve, sample, verify_jpg, validate_split, audit_flags
from dataset_tools.select import hydrate
from dataset_tools.review import valid_object
from pathlib import Path
import json,pytest,numpy as np

def test_resolve():
    ds=[dict(audit_id=i,golden=0,split='train',cls=1,reserve=i>2) for i in range(1,5)]
    assert [r['audit_id'] for r in resolve(ds,{1,3})]==[4,2]
    with pytest.raises(ValueError):resolve(ds,{1,3,4})
    ds[2]['cls']=0
    assert [r['audit_id'] for r in resolve(ds,{1})]==[4,2]
    ds[0]['golden']=1
    with pytest.raises(ValueError):resolve(ds,{1})
def test_encoded():
    q=[[100.5,80.25],[150,82],[157,130],[107,129]]
    data=encoded([dict(cls=11,q=q)]).split()
    assert data[0]=='11' and len(data)==9
    assert np.max(abs(np.array(data[1:],float).reshape((4,2))*[1920,1080]-q))<.0001
    with pytest.raises(ValueError):encoded([dict(cls=8,q=q[::-1])])
    with pytest.raises(ValueError):encoded([dict(cls=12,q=q)])
def test_record():
    r=json.load(open('outputs/golden/manifest.json'))[0]
    h=hydrate(r);h['audit_id']=1
    m=sample(1,h)
    assert m['time_s']==r['time_s']
    assert m['file']=='images/train/rm27_00001.jpg' and m['kind']=='real'
    assert m['objects']==r['objects']
    sim=json.load(open('tmp/expansion/sim_order.json'))[0]
    m=sample(7201,sim)
    assert m['kind']=='blender' and m['time_s']==None and m['file'].endswith('/rm27_07201.jpg')
    for d in m['objects']:assert valid_object(d)
def test_invalid_label():
    r=json.load(open('outputs/golden/manifest.json'))[0]
    im=(Path('outputs/golden')/r['file']).read_bytes()
    assert len(verify_jpg(im,r['objects']))==len(r['objects'])
    with pytest.raises(ValueError):verify_jpg(im,[dict(r['objects'][0],cls=9)])
