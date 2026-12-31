"""Standalone archive verification, Python 3.9+. No third-party packages needed."""
import math, hashlib, json
from pathlib import Path
from collections import Counter

def require(condition,message):
    if not condition:raise ValueError(message)
def parse_line(s):
    fields=s.split();require(len(fields)==9,'expected one class ID and eight coordinates')
    c=int(fields[0]);require(0<=c<12,'class ID outside 0..11')
    v=list(map(float,fields[1:]));require(all(math.isfinite(x) and 0<=x<=1 for x in v),'bad normalized value')
    q=list(zip(v[::2],v[1::2]))
    for i in range(4):
        a,b,d=q[i-2],q[i-1],q[i]
        require((b[0]-a[0])*(d[1]-b[1])>(b[1]-a[1])*(d[0]-b[0]),'non-clockwise / non-convex')
    a,b,d,e=q
    require(a[0]<b[0] and e[0]<d[0] and a[1]<e[1] and b[1]<d[1],'bad corner order')
    return c,q
def verify(root):
    index={};img_hashes=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        wanted,p=line.split('  ',1)
        require(p not in index and not Path(p).is_absolute() and '..' not in Path(p).parts,p)
        data=(root/p).read_bytes()
        require(hashlib.sha256(data).hexdigest()==wanted,p)
        index[p]=wanted
        if p.startswith('images/'):
            require(data[:2]==bytes([255,216]) and data[-2:]==bytes([255,217]),p)
            img_hashes.add(wanted)
    rows=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    require(len(rows)==len(img_hashes)==10000,'image count or duplicate')
    counts=Counter();splits=Counter();by_image=Counter();groups={}
    for j,d in enumerate(rows,1):
        s=d['split'];p=d['file'];base=f'rm27_{j:05d}'
        label=f'labels/{s}/{base}.txt'
        require(d['id']==j and p==f'images/{s}/{base}.jpg' and p in index and label in index,p)
        require(groups.setdefault(d['source'],s)==s,p+' split')
        lines=(root/label).read_text().splitlines()
        require(1<=len(lines)==len(d['objects'])<=2,label)
        for line,o in zip(lines,d['objects']):
            c,q=parse_line(line)
            require(o['cls']==c,label)
            require(all(abs(x*1920-a)<1e-4 and abs(y*1080-b)<1e-4 for (x,y),(a,b) in zip(q,o['q'])),label)
            counts[c]+=1
        by_image[c]+=1;splits[s]+=1
    require(splits=={'train':7360,'val':1320,'test':1320},'split count')
    require(by_image=={i:900 if i<8 else 700 for i in range(12)},'class count')
    require(sum(counts.values())==13021,'object count')
    for s,n in splits.items():
        expected=[d['file'] for d in rows if d['split']==s]
        require((root/'splits'/(s+'.txt')).read_text().splitlines()==expected,s)
        require(len(list((root/'images'/s).glob('*.jpg')))==len(list((root/'labels'/s).glob('*.txt')))==n,s)
    print('OK | 10,000 images | 10,000 TXT | 13,021 panels | 12 classes')
    print('train, val, test:',splits['train'],splits['val'],splits['test'])
    print('panels by class:',dict(sorted(counts.items())))
if __name__=='__main__':verify(Path(__file__).resolve().parent)
