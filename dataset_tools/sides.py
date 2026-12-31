"""Independent bilateral scan for missing secondary plates, including threshold-failed panels."""
import numpy as np,cv2 as cv,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
def side_evidence(im,o):
    q=np.float32(o['q']);cls=o['cls']
    center=q.mean(0);h=float((q[2:,1]-q[:2,1]).mean())
    x0,y0=np.maximum(0,np.floor(center-[5.2*h,1.85*h]).astype(int))
    x1,y1=np.minimum(im.shape[1::-1],np.ceil(center+[5.2*h,1.85*h]).astype(int))
    v=im[y0:y1,x0:x1]
    b,g,r=cv.split(v);a,opp=(r,b) if cls<4 else (b,r)
    diff=cv.subtract(a,g)
    mask=cv.min(cv.subtract(a,opp),cv.add(diff,diff))
    yy,xx=np.indices(mask.shape)
    dx=abs(xx+x0-center[0])/h
    dy=abs(yy+y0-center[1])/h
    x=(mask>54)&(a>93)&(dx>1.4)&(dx<4.75)&(dy<1.57)
    blank=dict(side=0.,at=[],power=0.)
    if x.sum()<.03*h*h:return blank
    hscale=max(3,round(.14*h))
    m=cv.morphologyEx(x.astype('uint8'),cv.MORPH_CLOSE,np.ones((hscale,hscale),'uint8'))
    n,lab,stats,centroids=cv.connectedComponentsWithStats(m)
    out=[blank]
    for i,(a,b,w,H,S) in enumerate(stats):
        if i==0 or H<h*.48 or H>h*1.72:continue
        x0c,y0c=centroids[i]+[x0,y0]
        if abs(y0c-center[1])>h*.92 or not 1.75*h<abs(x0c-center[0])<4.55*h:continue
        j,k=np.nonzero(x&(lab==i))
        if len(j)<.026*h*h:continue
        # De-shear the clipped light to estimate apparent horizontal span.
        if j.std()<.12*h:continue
        tilt=np.clip(((j-j.mean())*(k-k.mean())).mean()/(j.var()+1e-4),-.34,.34)
        xp=k-tilt*(j-j.mean())
        span=float((np.percentile(xp,99)-np.percentile(xp,1)+1)/h)
        density=len(j)/h**2
        out.append(dict(side=round(span,4),at=[int(a+x0),int(b+y0),int(w),int(H)],power=round(density,4)))
    return max(out,key=lambda o:o['side'])
def old_record(i):
    index=json.load(open('tmp/selection.json'))+json.load(open('tmp/extra_selection.json'))
    r=next(d for d in index if d['id']==i)
    v,s=r['key'].split('_')[:2],r['key'][6:]
    return dict(key=r['key'],**side_evidence(cv.imread('tmp/frames/'+r['key'][:5]+'/'+s+'.jpg'),r['objects'][0]))
def inspect(r):
    return side_evidence(cv.imread(r['path']),r['objects'][0])
def scan(rows,out):
    data=json.loads(out.read_text()) if out.exists() else {}
    missing=[r for r in rows if len(r['objects'])==1 and r['key'] not in data]
    with ThreadPoolExecutor(6) as pool:
        for r,d in zip(missing,pool.map(inspect,missing)):
            data[r['key']]=d
    out.write_text(json.dumps(data))
    for v in ['2','3','5']:
        scores=[d['side'] for k,d in data.items() if k[0]==v]
        print(v,len(scores),np.percentile(scores,[50,75,90,95,98,99,100]).round(3),sum(s>.26 for s in scores),flush=True)
if __name__=='__main__':
    from .select import fetch
    scan(fetch(extra='extra' in sys.argv),Path('tmp/expansion/sides.json'))
