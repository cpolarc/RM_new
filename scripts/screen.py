"""Independent alert for top/bottom LED strips continuing far beyond a fitted corner."""
import numpy as np,cv2 as cv,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def risk(row):
    k=row['key']
    im=cv.imread(f'tmp/frames/{k[:5]}/{k[6:]}.jpg')
    values=[]
    for obj in row['objects']:
        q=np.float32(obj['q'])
        for i,j in [(0,1),(1,0),(3,2),(2,3)]:
            u=q[i]; e=q[i]-q[j]; t=np.linspace(.20,.34,9)
            pts=u[None,:]+t[:,None]*e[None,:]
            v=np.arange(-2,3)[:,None]+pts[:,1][None,:]
            a=cv.remap(im,np.broadcast_to(pts[:,0],v.shape).astype('float32'),v.astype('float32'),cv.INTER_LINEAR)
            b,g,r=cv.split(a)
            s=cv.subtract(r,b) if obj['cls']<4 else cv.subtract(b,r)
            values.append(np.median(s.max(0)))
    return round(float(np.max(values))/185,4)
if __name__=='__main__':
    rows=json.load(open('tmp/selection.json'))
    if Path('tmp/extra_selection.json').is_file(): rows.extend(json.load(open('tmp/extra_selection.json')))
    with ThreadPoolExecutor(6) as pool: scores=dict(zip([r['id'] for r in rows],pool.map(risk,rows)))
    json.dump(scores,open('tmp/alerts.json','w'))
    bad={int(k) for p in Path('tmp/judgments').glob('*.json') for k in json.load(open(p))['reject']}
    for thresh in [.65,.5,.4]:
        high={i for i,s in scores.items() if s>thresh}
        print(thresh,len(high),len(high&bad),sorted(high-bad)[:70])
