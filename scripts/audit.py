"""Render internal inspection views of existing photographs and their label data."""
import json
from pathlib import Path
import cv2 as cv, numpy as np
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)

def sample_region(im,center,scale,w,h):
    to=np.array([w/2,h/2])-center*scale
    m=np.array([[scale,0,to[0]],[0,scale,to[1]]])
    return cv.warpAffine(im,m,(w,h),flags=cv.INTER_CUBIC),to

def inspection_strip(r):
    k=r['key']
    im=cv.imread(f'tmp/frames/{k[:5]}/{k[6:]}.jpg')
    qs=[np.array(d['q']) for d in r['objects']]
    h=max(np.ptp(q[:,1]) for q in qs)
    canvas=np.zeros((268,1472,3),'uint8')
    raw,_=sample_region(im,np.vstack(qs).mean(0),min(940/(h*10.5),268/(2.3*h)),936,268)
    title=f"{r['id']:03}    {k}    {len(qs)} panel(s)"
    cv.rectangle(raw,(0,0),(340,28),(8,8,8),-1)
    cv.putText(raw,title,(5,20),cv.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),1,cv.LINE_AA)
    canvas[:,:936]=raw
    for j,q in enumerate(qs):
        scale=207/np.ptp(q,axis=0).max()
        zoom,to=sample_region(im,q.mean(0),scale,268,268)
        poly=np.round((q*scale+to)*16).astype('int32')
        cv.polylines(zoom,[poly],True,(100,255,90),1,cv.LINE_AA,4)
        for l,xy in enumerate(poly):
            cv.circle(zoom,xy,80,(10,225,255) if l==0 else (120,255,90),1,cv.LINE_AA,4)
        canvas[:,936+268*j:1204+268*j]=zoom
    return canvas

def pages(rows,path='tmp/qa'):
    root=Path(path);root.mkdir(exist_ok=True,parents=True)
    def page(i):
        ims=[inspection_strip(r) for r in rows[i:i+5]]
        for im in ims: im[-2:]=0
        assert cv.imwrite(str(root/f"{rows[i]['id']:03}.jpg"),np.vstack(ims),[cv.IMWRITE_JPEG_QUALITY,95])
    with ThreadPoolExecutor(5) as pool: list(pool.map(page,range(0,len(rows),5)))
if __name__=='__main__': pages(json.load(open('tmp/selection.json')))
