import json,hashlib,csv,shutil,collections
from pathlib import Path
import numpy as np, cv2 as cv
from .review_html import build,valid_object
from .label import encode
from .sample import NAMES,inventory

def label_line(o):
    if not valid_object(o): raise ValueError('invalid four corners')
    return encode(np.asarray(o['q']),o['cls'])

def replace(rows,changes,limit=500):
    index={r['id']:r for r in rows}
    if len(index)!=len(rows) or not set(changes).issubset(range(1,limit+1)):
        raise ValueError('invalid review ids')
    out=[]
    for i in range(1,limit+1):
        j=changes.get(i,i)
        if j not in index or (i!=j and j<=limit) or index[i]['key'][:3]!=index[j]['key'][:3]:
            raise ValueError(f'cannot replace {i} with {j}')
        out.append(dict(index[j],id=i,review_id=j))
    if len({r['key'] for r in out})!=limit: raise ValueError('duplicate replacement')
    return out

def export(rows,root):
    for sub in ['images','labels']:
        (root/sub).mkdir(exist_ok=True,parents=True)
    refs={k[:-2] for k in json.load(open('tmp/teacher/seeds.json'))}
    meta={r['id']:r for r in inventory()}
    manifest=[]; audit=[]; hashes=set()
    for r in rows:
        key=r['key']; vid=key[:5]; k=int(key[6:]); m=meta[vid]
        source=Path(f'tmp/frames/{vid}/{k:04}.jpg')
        sha=hashlib.sha256(source.read_bytes()).hexdigest()
        assert sha not in hashes and key not in refs
        hashes.add(sha)
        assert cv.imread(str(source)).shape==(1080,1920,3)
        dest=f'images/{key}.jpg'
        shutil.copyfile(source,root/dest)
        objs=[]; lines=[]
        for d in r['objects']:
            o={k:d[k] for k in ['cls','teacher','q','raw_class']}
            assert o['cls']==m['cls']
            objs.append(o)
            lines.append(label_line(o))
            audit.append(dict(id=r['id'],audit_number=r['review_id'],key=key,sha256=sha,**d))
        assert len(lines) in (1,2)
        (root/f'labels/{key}.txt').write_text('\n'.join(lines)+'\n')
        manifest.append(dict(id=r['id'],file=dest,source=m['source'],split=m['split'],time_s=(k+.5)/4,objects=objs))
    for sub,ext in [('images','jpg'),('labels','txt')]:
        assert len(list((root/sub).glob('*.'+ext)))==len(rows)
    for f,data in [('manifest',manifest),('audit',audit)]:
        (root/f'{f}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    (root/'classes.txt').write_text('\n'.join(NAMES)+'\n')
    shutil.copyfile('outputs/sources.csv',root/'sources.csv')
    print(build(root/'manifest.json'))
    print(len(manifest),len(audit),len(hashes),'videos',len({r['source'] for r in manifest}))
    for f in [lambda r:r['split'],lambda r:r['file'][7],lambda r:r['objects'][0]['cls'],lambda r:len(r['objects'])]:
        print(collections.Counter(map(f,manifest)))
if __name__=='__main__':
    changes={int(i):j for i,j in json.load(open('outputs/replacements.json')).items()}
    export(replace(json.load(open('tmp/selection.json'))+json.load(open('tmp/extra_selection.json')),changes),Path('outputs/golden'))
