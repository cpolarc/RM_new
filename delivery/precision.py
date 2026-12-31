"""Independent double precision polygon audit for near-coincident corners."""
from pathlib import Path
from unittest.mock import patch
import argparse,json
from train_quad import eval_quad,verify_model
from train_quad.data import ArmorSet
from train_quad.post import score_groups

def signed_area(q):
    if len(q)<3:return 0.
    x0,y0=q[0]
    return sum((x-x0)*(v-y0)-(y-y0)*(u-x0) for (x,y),(u,v) in zip(q,q[1:]+q[:1]))*.5

def intersection_iou(a,b):
    """Sutherland–Hodgman clipping. Work with Python float coordinates before float32 casting."""
    def positive(x):
        pts=[(float(p[0]),float(p[1])) for p in x]
        return pts if signed_area(pts)>=0 else pts[::-1]
    p=positive(a);c=positive(b)
    area_a=signed_area(p);area_b=signed_area(c)
    if min(area_a,area_b)<=0.:return 0.
    for (x,y),(u,v) in zip(c,c[1:]+c[:1]):
        if not p:return 0.
        def side(k):return (u-x)*(k[1]-y)-(v-y)*(k[0]-x)
        last=p[-1];s=side(last);out=[]
        for current in p:
            t=side(current)
            if (t>=0.)!=(s>=0.):
                f=s/(s-t)
                out.append((last[0]+f*(current[0]-last[0]),last[1]+f*(current[1]-last[1])))
            if t>=0.:out.append(current)
            last=current;s=t
        p=out
    inter=max(0.,min(area_a,area_b,signed_area(p)))
    return inter/(area_a+area_b-inter)

def calc(a,b):return intersection_iou(a.xy,b.xy)
def read(path):return json.loads(path.read_text(encoding='utf8'))
def pred(file):return {int(k):v for k,v in read(file).items()}

def audit(root,data):
    evidence=root/'evidence'
    spec=read(root/'release.json')
    threshold=spec['model']['threshold']
    results={}
    cache={}
    for folder,key in [('val','cuda'),('val','graph'),('test','cuda'),('test','graph'),('mac_val','cpu')]:
        path=evidence/folder
        src=read(path/'summary.json')
        if spec['model']!=src['model']:raise ValueError('identity mismatch')
        ds=ArmorSet(data,src['split'])
        predictions=pred(path/(key+'_predictions.json'))
        if set(ds.gt)!=set(predictions):raise ValueError('coverage mismatch')
        original=read(path/(key+'_report.json'))['scores']
        with patch.object(eval_quad,'_overlap',calc):
            new=score_groups(ds.gt,predictions,threshold)
        differences=[]
        for subset in ('all','real','blender'):
            for label in ['overall',*original[subset]['by_class']]:
                x,y=[v[subset]['overall'] if label=='overall' else v[subset]['by_class'][label] for v in (original,new)]
                for stat in ['tp','fp','fn','ap50','map50_95','mean_px','p95_px']:
                    if x[stat]!=y[stat]:differences.append([subset,label,stat,x[stat],y[stat]])
        name=folder+'_'+key
        results[name]=dict(changes=differences,overall=new['all']['overall'])
        cache[name]=predictions
        print(name,'metric changes',len(differences),differences[:2])
    with patch.object(verify_model,'_overlap',calc):
        for pair in [('val_cuda','mac_val_cpu'),('val_cuda','val_graph'),('test_cuda','test_graph')]:
            parity=verify_model.compare_detections(cache[pair[0]],cache[pair[1]],threshold)
            results['_vs_'.join(pair)]=parity
            print(pair,parity['pairs'],parity['unmatched_a'],parity['unmatched_b'],parity['p95_corner_delta_px'])
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    record=audit(a.root,a.data)
    if a.output:
        with a.output.open('x',encoding='utf8') as f:json.dump(record,f,ensure_ascii=False,allow_nan=False,indent=2)
