"""Independent backend agreement and limited background checks, without model selection."""
import csv,json
from pathlib import Path
import cv2
from train_quad.runtime import Detector
from train_quad.verify_model import compare_detections
from .bundle import get,save,digest
from .materials import DATA,ROOT,WORK,REL,copy

def check_origins(entries,split):
    with (DATA/'sources.csv').open(encoding='utf-8-sig') as f:
        expected={r['id'] for r in csv.DictReader(f) if r['split']==split}
    rows=[r for r in entries if r['split']==split]
    if len(rows)!=2*len(expected) or set(r['source'] for r in rows)!=expected:raise ValueError('background split mismatch')
    if len(set(r['file'] for r in rows))!=len(rows):raise ValueError('duplicate backgrounds')
    for r in rows:
        p=Path(r['file'])
        if not p.name.startswith(r['source']+'_') or not p.is_file():raise ValueError('unknown background')
    return rows

def cross_check(folder_a,folder_b,key_a='cuda',key_b='cpu'):
    x=get(folder_a/'summary.json');y=get(folder_b/'summary.json')
    for k in ['model','dataset_index_sha256','split','images']:
        if x[k]!=y[k]:raise ValueError('incompatible evidence')
    a=get(folder_a/(key_a+'_predictions.json'))
    b=get(folder_b/(key_b+'_predictions.json'))
    if set(a)!=set(b) or len(a)!=x['images']:raise ValueError('missing predictions')
    return compare_detections(a,b,x['model']['threshold'])

def main():
    cpu=WORK/'mac_final'
    save(ROOT/'evidence/mac_parity.json',cross_check(REL/'val',cpu))
    for f in sorted(cpu.glob('*.json')):copy(f,ROOT/'evidence/mac_val'/f.name)
    rows=check_origins(get('tmp/backgrounds/index.json'),'test')
    p=REL/'armor.onnx'
    net=Detector(p)
    frames=[]
    for r in rows:
        fp=Path(r['file'])
        pred=net(cv2.imread(str(fp)))
        frames.append(dict(file=fp.name,sha256=digest(fp),source=r['source'],predictions=pred))
    result=dict(model_sha256=digest(p),threshold=net.threshold,split='test',frames=frames,
           note='Supplemental only: same-video crops or composites used as synthetic scene backdrops.',
           detections=sum(len(r['predictions']) for r in frames))
    save(ROOT/'evidence/backgrounds.json',result)
    print('backgrounds',len(rows),'detections',result['detections'])
    print('CUDA vs CPU',str(get(ROOT/'evidence/mac_parity.json'))[:430])
if __name__=='__main__':main()
