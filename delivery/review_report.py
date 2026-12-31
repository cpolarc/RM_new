"""Offline inspection report, with real crops taken from the published dataset."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
from collections import defaultdict
import cv2 as cv
import numpy as np
from train_quad.data import ArmorSet
from train_quad.eval_quad import _overlap,_quad
from train_quad import NAMES

CN=['红 1','红 3','红 4','红 7','蓝 1','蓝 3','蓝 4','蓝 7','红方基地','红方前哨站','蓝方基地','蓝方前哨站']

def grouped_examples(ds,predictions,threshold):
    by=defaultdict(list)
    for row,(k,path,c,q) in enumerate(ds.rows):
        pred=[r for r in predictions.get(k,[]) if r['score']>=threshold]
        unused=set(range(len(pred)))
        for gt in ds.gt[k]:
            cls=gt['cls']
            best=(-1.,-1)
            for i in sorted(unused):
                try:ov=_overlap(_quad(gt),_quad(pred[i]))
                except (cv.error,ValueError):continue
                if ov>best[0]:best=(ov,i)
            iou,idx=best
            if iou>=.50:
                item=pred[idx];unused.remove(idx)
                kind='匹配' if item['cls']==cls else '错类'
                error=float(np.linalg.norm(np.array(gt['q'])-np.array(item['q']),axis=1).mean())
            else:kind='漏检';item=None;error=None
            by[cls].append(dict(row=row,id=k,kind=kind,gt=gt,pred=item,iou=iou if item else None,error=error))
        for i in sorted(unused):
            item=pred[i]
            by[item['cls']].append(dict(row=row,id=k,kind='多报',gt=None,pred=item,iou=None,error=None))
    out={}
    for cls,items in by.items():
        rare=[x for x in items if x['kind']!='匹配']
        good=sorted((x for x in items if x['kind']=='匹配'),key=lambda a:a['error'])
        chosen=rare[:8]
        if good:
            chosen.append(dict(good[len(good)//2],kind='中位误差'))
            chosen.append(dict(good[-1],kind='最大误差'))
        out[cls]=chosen
    return out

def crop_record(ds,entry):
    gt=entry['gt'];pred=entry['pred']
    target=gt or pred
    q=np.asarray(target['q'])
    h=round(max(36.,float(np.ptp(q,axis=0).max())*.95))
    center=q.mean(0)
    im,_,_=ds.read(entry['row'])
    x0,y0=np.clip(np.rint(center-h).astype(int),0,np.array(im.shape[1::-1])-2*h)
    cut=im[y0:y0+2*h,x0:x0+2*h]
    ok,buf=cv.imencode('.png',cut)
    assert ok
    def to_local(o):return np.round(np.array(o['q'])-[x0,y0],4).tolist() if o else None
    inline='data:image/png;base64,'+base64.b64encode(buf).decode('ascii')
    return dict(id=entry['id'],kind=entry['kind'],image=inline,q=to_local(pred),gt_q=to_local(gt),
                truth=gt['cls'] if gt else None,pred=pred['cls'] if pred else None,
                score=pred['score'] if pred else None,error=entry['error'],iou=entry['iou'])

def html_page(data):
    template=Path(__file__).with_name('report.html').read_text()
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return template.replace('__REPORT_DATA__',encoded)

def playback(video,model,split):
    audit=json.loads(video.with_suffix('.audit.json').read_text())
    meta=audit['video']
    if (audit['model_sha256']!=model['sha256'] or audit['split']!=split
            or audit['summary']['threshold']!=model['threshold']):raise ValueError('video identity mismatch')
    with video.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:raise ValueError('video changed')
    events=[]
    for src in audit['sources']:
        for source,t,source_s,pred,score,ratio in src['mismatch_cases']:
            events.append(dict(frame=round(t*meta['fps']),expected=src['expected'],pred=pred,score=score))
    return dict(file='demo/'+video.name,frames=meta['decoded'],fps=meta['fps'],seconds=meta['seconds'],
                events=events,missing=audit['summary']['missing_expected'],other=audit['summary']['mismatch_frames'])

def assemble(root,folder,experiment=None,backend='cuda'):
    info=json.loads((folder/'summary.json').read_text())
    raw=json.loads((folder/(backend+'_report.json')).read_text())
    preds=json.loads((folder/(backend+'_predictions.json')).read_text())
    ds=ArmorSet(root,info['split'])
    by_id={int(k):v for k,v in preds.items()}
    if set(ds.gt)!=set(by_id):raise ValueError('missing or extra image IDs')
    samples=grouped_examples(ds,by_id,info['model']['threshold'])
    outputs={k:[crop_record(ds,e) for e in items] for k,items in samples.items()}
    if len(outputs)!=12:raise ValueError('all classes must be represented')
    latency=folder/'latency.json'
    return dict(info=info,backend=backend,cn=CN,names=NAMES,examples=outputs,
                scores=raw['scores'],sizes=raw['sizes'],diag=raw['diagnostic']['class_agnostic'],
                confused=sum(r['kind']=='class' for r in raw['diagnostic']['errors']),
                latency=json.loads(latency.read_text()) if latency.is_file() else {},
                experiment=json.loads(Path(experiment).read_text()) if experiment else {})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--experiment',type=Path)
    p.add_argument('--video',type=Path)
    a=p.parse_args()
    data=assemble(a.data,a.folder,a.experiment)
    if a.video:
        if a.video.parent.resolve()!=(a.out.parent/'demo').resolve():p.error('supply the MP4 from demo/ beside the report')
        data['video']=playback(a.video,data['info']['model'],data['info']['split'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(html_page(data),encoding='utf-8')
    print(a.out,a.out.stat().st_size,'bytes')
if __name__=='__main__':main()
