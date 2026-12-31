from dataset_tools.sides import side_evidence, old_record
from pathlib import Path
import cv2 as cv, json
def test_omissions():
    for i in [1,284,401,764,795]:
        d=old_record(i)
        assert d['side']>.25, d
def test_not_all_marked():
    data=json.load(open('outputs/golden/manifest.json'))
    tested=[d for d in data if len(d['objects'])==1 and d['file'].startswith('images/5')][:35]
    vals=[side_evidence(cv.imread('outputs/golden/'+r['file']),r['objects'][0])['side'] for r in tested]
    assert sum(v>.26 for v in vals)<len(vals)//2
