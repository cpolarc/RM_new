"""Photometric fitting for the LED frames in this recording set. Coordinates are in JPEG pixels."""
import cv2 as cv
import numpy as np

cv.setNumThreads(1)

def valid(q):
    e=np.roll(q,-1,axis=0)-q
    top,right,bottom,left=e
    widths=[top[0],-bottom[0]]
    heights=[right[1],-left[1]]
    h=np.mean(heights)
    return bool(cv.isContourConvex(np.float32(q)) and min(heights)>14 and
                min(heights)>0.72*max(heights) and min(widths)>.22*h and
                min(widths)>.68*max(widths) and max(widths)<1.48*h and
                max(abs(top[1]),abs(bottom[1]))<.55*h and
                max(abs(right[0]),abs(left[0]))<.48*h)

def initialize(contour):
    h=cv.convexHull(contour)
    peri=cv.arcLength(h,True)
    for eps in [.022,.030,.042,.055,.070,.087]:
        a=cv.approxPolyDP(h,eps*peri,True).reshape(-1,2)
        if len(a)<=4: break
    if len(a)!=4: return None
    a=np.float32(a)
    if cv.contourArea(a,oriented=True)<0: a=a[::-1]
    # Distinguish the projected horizontal edges by their y spans.
    e=np.roll(a,-1,axis=0)-a
    i=int(abs(e[0,1])+abs(e[2,1])>abs(e[1,1])+abs(e[3,1]))
    if e[i,0]<0: i+=2
    a=np.roll(a,-i,axis=0)
    return a

# A straight side is estimated from the intensity centroid of transverse scans.
# Ignore chamfered ends. Intersect the independently fitted infinite lines.
T=np.linspace(.17,.83,31,dtype=np.float32)[None,:,None]
D=np.linspace(-1,1,41,dtype=np.float32)[None,None,:]

def refine(s,q,luma):
    for it in range(3):
        e=np.roll(q,-1,axis=0)-q
        lengths=np.linalg.norm(e,axis=1)
        if lengths.min()<6: return None
        normals=np.stack((-e[:,1],e[:,0]),1)/lengths[:,None]
        height=np.mean(lengths[1::2])
        width=np.mean(lengths[::2])
        radius=np.array([max(3,min(13,height*.135)),max(2.1,min(11,width*.152))]*2,np.float32)[:,None,None]
        dist=D*radius
        if it==0: dist+=radius*.23
        x=q[:,0,None,None]+T*e[:,0,None,None]+normals[:,0,None,None]*dist
        y=q[:,1,None,None]+T*e[:,1,None,None]+normals[:,1,None,None]*dist
        a=cv.remap(s,x.reshape(-1,41),y.reshape(-1,41),cv.INTER_LINEAR).reshape(x.shape).astype(np.float32)
        light=cv.remap(luma,x.reshape(-1,41),y.reshape(-1,41),cv.INTER_LINEAR).reshape(x.shape).astype(np.float32)
        # Keep the first light strip. Clipped cores can have LESS chroma than their halos.
        signal=a.max(2)
        amp=(np.minimum(a,55)/55)**.5 * (light*.73+a*.27)
        window=np.exp(-1.3*(dist/radius)**2)
        peak=(amp*window).argmax(2)
        pos=np.take_along_axis(dist+np.zeros_like(amp),peak[:,:,None],axis=2)
        w=np.maximum(amp-amp.max(2,keepdims=True)*.40,0)**2
        w*=np.exp(-.5*((dist-pos)/max(1.0,height*.033))**2)
        m=(w*dist).sum(2)/(w.sum(2)+1e-5)
        z=np.clip((signal-10)/55,0,1)
        for j in range(2):
            zw=z.sum(1,keepdims=True)
            if zw.min()<2.2: return None
            t=T[:,:,0]-.5
            tc=(t*z).sum(1,keepdims=True)/zw
            mc=(m*z).sum(1,keepdims=True)/zw
            slope=((m-mc)*(t-tc)*z).sum(1,keepdims=True)/(((t-tc)**2*z).sum(1,keepdims=True)+1e-5)
            mid=mc-slope*tc
            residual=np.abs(m-mid-slope*t)
            z*=np.minimum(1,.8/(residual+.001))
        p=q+normals*(mid-.5*slope)
        v=e+normals*slope
        prev=np.roll(v,1,axis=0)
        mat=np.stack((v,-prev),axis=2)
        if np.min(abs(np.linalg.det(mat)))<4: return None
        ab=np.linalg.solve(mat,(np.roll(p,1,axis=0)-p)[:,:,None])
        q=p+v*ab[:,0,:]
        if not valid(q): return None
    cov=(signal>19).mean(1)
    # Bright continuous borders, dim outside and gaps between border and digit.
    strength=np.median(signal,axis=1)
    ratio=a[:,:,0].mean(axis=1)/(signal.mean(1)+1e-6)
    err=np.average(residual,axis=1,weights=z+1e-6)
    return dict(q=q,coverage=round(float(cov.min()),3),weak=round(float(strength.min()),1),
                bright=round(float(strength.max()),1),spill=round(float(ratio.max()),3),
                error=round(float(err.max()),3))

def detect(frame,cls,threshold=43):
    b,g,r=cv.split(frame)
    p,o=(r,b) if cls<4 else (b,r)
    d=cv.subtract(p,g)
    s=cv.min(cv.subtract(p,o),cv.add(d,d))
    m=cv.morphologyEx(cv.threshold(s,threshold,255,cv.THRESH_BINARY)[1],cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours=cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    out=[]; rejected=[]
    for cnt in contours:
        x,y,w,h=cv.boundingRect(cnt)
        if not (17<=h<=190 and 4<=w<=1.6*h and x>2 and y>2 and x+w<frame.shape[1]-2 and y+h<frame.shape[0]-2): continue
        roi=s[y:y+h,x:x+w]
        if cv.countNonZero(cv.threshold(roi,66,255,cv.THRESH_BINARY)[1])<.033*h*h: continue
        initial=initialize(cnt)
        fit=None
        if initial is not None and w>=.235*h and (roi>threshold).mean()<.92:
            xx,yy=max(0,x-22),max(0,y-22)
            crop=np.s_[yy:y+h+22,xx:x+w+22]
            offset=np.float32([xx,yy])
            fit=refine(s[crop],initial-offset,cv.addWeighted(p[crop],.55,g[crop],.45,0))
            if fit: fit['q']+=offset
        if (fit and fit['coverage']>=.70 and fit['weak']>=22 and fit['bright']>=82 and
                fit['spill']<.65 and fit['error']<max(1.1,h*.023) and
                np.all(fit['q']>0) and np.all(fit['q']<frame.shape[1::-1])):
            out.append(fit)
        else:
            rejected.append([x,y,w,h,int(roi.max()),int((roi>85).sum())])
    return sorted(out,key=lambda d:d['q'][0,0]),rejected

def encode(q,cls,w=1920,h=1080):
    xy=q/[w,h]
    return str(cls)+' '+' '.join(f'{v:.8f}' for v in xy.flatten())
