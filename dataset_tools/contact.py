"""Internal annotation inspection. Left is original capture, right is enlarged with overlays."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2 as cv, json,sys
from scripts.audit import sample_region
cv.setNumThreads(1)
ROOT=Path('tmp/fullqa')
NAMES=['R1','R3','R4','R7','B1','B3','B4','B7','R-BASE','R-OUT','B-BASE','B-OUT']
def tile(im,qs,c,number,sim=False):
    out=np.zeros((140,680,3),np.uint8)
    out[:,:,:]=(17,19,22)
    h=max(np.linalg.norm(q[:2]-q[[3,2]],axis=1).mean() for q in qs)
    q=np.vstack(qs)
    center=q.mean(0)
    if not sim:
        scale=min(400/(h*(10.5 if len(qs)==1 else 7.1)),134/(h*2.65))
    else:scale=min(400/(max(np.ptp(q[:,0])+4*h,6.6*h)),134/(h*3.6))
    background,_=sample_region(im,center,scale,400,136)
    out[2:138,:400]=background
    cv.rectangle(out,(0,0),(146,21),(6,7,9),-1)
    cv.putText(out,f'{number:05d}  {NAMES[c]}  x{len(qs)}',(3,16),cv.FONT_HERSHEY_SIMPLEX,.5,(255,245,223),1,cv.LINE_AA)
    for i,p in enumerate(qs):
        scale=102/np.ptp(p,axis=0).max()
        zoom,to=sample_region(im,p.mean(0),scale,136,136)
        shape=np.round((p*scale+to)*16).astype('int32')
        cv.polylines(zoom,[shape],True,(61,255,83),1,cv.LINE_AA,4)
        for j,v in enumerate(shape):cv.circle(zoom,v,48,(0,249,255) if j==0 else (52,255,70),1,cv.LINE_AA,4)
        out[2:138,404+138*i:540+138*i]=zoom
        if len(qs)==1:
            raw,_=sample_region(im,p.mean(0),scale,136,136)
            out[2:138,542:678]=raw
    return out
def real_tile(d):
    return tile(cv.imread(d['path']),[np.float64(o['q']) for o in d['objects']],d['cls'],d['audit_id'])
def sim_tile(item):
    i,p=item;d=json.loads(p.read_text())
    return tile(cv.imread(str(p.with_suffix('.jpg'))),[np.float64(o['q']) for o in d['objects']],d['objects'][0]['cls'],i,True)
def sheet(rows,fun):
    out=np.zeros((1400,1360,3),np.uint8)
    for j,row in enumerate(rows):
        x=(j%2)*680;y=(j//2)*140
        out[y:y+140,x:x+680]=fun(row)
    return out
def batch(start,i,n=350):return start+i*n,start+(i+1)*n-1
def page_paths(kind,i,n=350):
    base=ROOT/kind/f'{i:02}'
    return [base/f'{j//20+1:02}.jpg' for j in range(0,n,20)]
def generate(rows,kind,n,first=1):
    jobs=[]
    for i in range(0,len(rows),n):
        xs=rows[i:i+n]
        for j,path in zip(range(0,len(xs),20),page_paths(kind,first+i//n,n)):
            path.parent.mkdir(parents=True,exist_ok=True)
            jobs.append((path,xs[j:j+20]))
    def run(task):
        path,xs=task
        if path.exists():return
        out=sheet(xs,real_tile if kind=='real' else sim_tile)
        assert cv.imwrite(str(path),out,[cv.IMWRITE_JPEG_QUALITY,94])
    with ThreadPoolExecutor(5) as pool:list(pool.map(run,jobs))
    print(kind,len(jobs),len(rows),flush=True)
if __name__=='__main__':
    kind=sys.argv[1]
    if kind=='real':
        rows=json.load(open('tmp/expansion/order.json'))
        assert all(d['audit_id']==i for i,d in enumerate(rows,1))
        generate(rows[500:],kind,350)
    if kind=='sim':
        c=int(sys.argv[2]);ix=c-8
        rows=[(8001+ix*730+j,Path('tmp/production')/f'{c:02d}_{j:04d}.json') for j in range(730)]
        generate(rows,kind,146,1+ix*5)
