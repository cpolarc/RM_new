"""Build a classification-only calibration subset from reviewed training observations."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import cv2 as cv
import numpy as np

from . import NAMES
from .data import ArmorSet
from .rectify import warp

def combine(folder,n):
    values=[]
    for j in range(0,n,64):
        page=j//32+1
        f=Path(folder)/f'read{page:02d}.txt'
        s=''.join(f.read_text().split())
        if len(s)!=min(64,n-j) or not re.fullmatch('[1347?x]+',s):raise ValueError(f)
        values.append(s)
    return ''.join(values)

def check_split(row,allowed):
    if row['source'] not in allowed:raise ValueError('unexpected video partition')
    if 'file' in row:
        f=Path(row['file'])
        if f.parent!=Path('tmp/frames')/row['source'] or not re.fullmatch('[0-9]+[.]jpg',f.name):
            raise ValueError('image source mismatch')

def pick(rows,blind,allowed):
    keep=[]
    if len(rows)!=len(blind):raise ValueError('alignment mismatch')
    for i,r in enumerate(rows):
        check_split(r,allowed)
        if r['target'] not in range(8):raise ValueError('not a real vehicle')
        if blind[i]=='1347'[r['target']%4]:keep.append(i)
    return keep

def build(root,folder,mined,output):
    with (root/'sources.csv').open(encoding='utf-8-sig') as f:
        allowed={r['id']:int(r['cls']) for r in csv.DictReader(f) if r['split']=='train'}
    rows=json.loads((folder/'shuffled.json').read_text())
    blind=combine(folder,len(rows))
    selected=pick(rows,blind,allowed)
    manifest=[];patches=[];labels=[]
    def add(im,q,label,source,audit_id):
        patch=warp(im,q,True)[0]
        h=hashlib.sha256(patch.tobytes()).hexdigest()
        patches.append(patch);labels.append(label)
        manifest.append(dict(index=len(patches)-1,review_id=audit_id,source=source,split='train',
                             cls=label,name=NAMES[label] if label>=0 else 'background',sha256_bgr=h))
    for i in selected:
        r=rows[i]
        if allowed[r['source']]!=r['target']:raise ValueError('recording class mismatch')
        im=cv.imread(r['file'])
        add(im,r['q'],r['target'],r['source'],str(i+1))
    candidates=json.loads(mined.read_text())
    if len(candidates)!=34:raise ValueError('expected the 34 reviewed non-target proposals')
    dataset=ArmorSet(root,'train')
    lookup={r[0]:j for j,r in enumerate(dataset.rows)}
    for i,r in enumerate(candidates):
        im,c,q=dataset.read(lookup[r['id']])
        add(im,r['q'],-1,f"rm27_{r['id']:05d}",'bg'+str(i))
    if len({x['sha256_bgr'] for x in manifest})!=len(manifest):raise ValueError('duplicate crops')
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'supplement.npz',patches=np.stack(patches),cls=np.int16(labels),
                        split='train',names=NAMES,scope='classification_only',sample_ids=np.arange(len(manifest)))
    with (output/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=manifest[0].keys());w.writeheader();w.writerows(manifest)
    counts=dict(candidates=len(rows),kept=len(selected),excluded=len(rows)-len(selected),
                negatives=len(candidates),total=len(manifest),unique=len(set(r['source'] for r in manifest if r['cls']>=0)),
                histogram={str(k):labels.count(k) for k in sorted(set(labels))},
                sha256=hashlib.sha256((output/'supplement.npz').read_bytes()).hexdigest())
    (output/'quality.json').write_text(json.dumps(counts,indent=2)+'\n')
    return counts

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--folder',type=Path,default=Path('tmp/runs/unfiltered'))
    p.add_argument('--mined',type=Path,default=Path('tmp/runs/probes/mining/train27.json'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(build(a.data,a.folder,a.mined,a.out))
