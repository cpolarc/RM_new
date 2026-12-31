from pathlib import Path
from collections import Counter
import hashlib, json, csv
import numpy as np
from scripts.review_html import valid_object

root=Path('outputs/golden')
def load_json(file):
    return json.loads((root/file).read_text())

def test_release_data():
    manifest=load_json('manifest.json')
    assert len(manifest)==len(list((root/'images').glob('*.jpg')))==len(list((root/'labels').glob('*.txt')))==500
    assert [r['id'] for r in manifest]==list(range(1,501))
    assert len({r['source'] for r in manifest})==38
    assert Counter(r['split'] for r in manifest)=={'val':116,'test':114,'train':270}
    assert Counter(r['file'][7] for r in manifest)=={'2':182,'3':199,'5':119}
    assert Counter(len(r['objects']) for r in manifest)=={1:334,2:166}
    assert sum(any(o['raw_class']!=o['cls'] for o in r['objects']) for r in manifest)==137
    html=(root/'审阅.html').read_text()
    assert json.loads(html.split('<script id="manifest" type="application/json">')[1].split('</script>')[0])==manifest
    sha=set()
    src={r['id']:r for r in csv.DictReader((root/'sources.csv').open())}
    refs={k[:-2] for k in load_json('evidence/seeds.json')}
    assert len(refs)==219 and all(src[k[:5]]['split']=='train' for k in refs)
    audit=load_json('audit.json')
    assert len(audit)==666 and sum(a['raw_class']!=a['cls'] for a in audit)==160
    review=load_json('evidence/review_log.json')
    assert len(review)==849
    assert len(load_json('evidence/replacements.json'))==67
    n=0
    for r in manifest:
        key=Path(r['file']).stem
        assert key not in refs
        assert src[key[:5]]['source']==r['source'] and src[key[:5]]['split']==r['split']
        assert not (key.startswith('3b1_2') and int(key[6:])<85)
        digest=hashlib.sha256((root/r['file']).read_bytes()).hexdigest()
        assert digest not in sha
        sha.add(digest)
        labels=(root/'labels'/(key+'.txt')).read_text().splitlines()
        assert len(labels)==len(r['objects'])
        for obj,line in zip(r['objects'],labels):
            assert valid_object(obj)
            data=line.split()
            assert len(data)==9 and int(data[0])==obj['cls']==int(src[key[:5]]['cls'])
            np.testing.assert_allclose(np.array(data[1:],float).reshape(4,2)*[1920,1080],obj['q'],atol=.00002,rtol=0)
            a=audit[n]
            assert a['id']==r['id'] and a['sha256']==digest and a['q']==obj['q'] and a['raw_class']==obj['raw_class']
            info=review[str(a['audit_number'])]
            assert info['key']==key and info['released_id']==r['id'] and not info['rejection']
            n+=1
    assert n==666
