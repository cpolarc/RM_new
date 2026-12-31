"""Run with Blender Python 5.2.6, OpenCV and NumPy. All randomness has recorded seeds."""
from pathlib import Path
from math import radians
from collections import defaultdict
import time,json,sys
import cv2 as cv
from .compose import compose_frame,valid_frame,split_for
def job_seed(c,j,k):
    return 100000000+c*1000000+j*1000+k
def role(c,j):
    t=j%700
    limit=430 if c%2==0 else 490
    if t<limit:
        return False,0.
    return True,radians([-15,0,15][(t-limit)//10%3])
def acquire(out=Path('tmp/production'),pilot=False,device='METAL',spp=12):
    from .render import Scene
    from .geometry import axes
    import bpy
    out.mkdir(parents=True,exist_ok=True)
    cv.setNumThreads(1)
    clock=time.time()
    counts=0
    for c in [8,9,10,11]:
        jobs=defaultdict(list)
        for j in ([0,1,8,9,502,525,549] if pilot else range(730)):
            p=out/f'{c:02d}_{j:04d}.jpg'
            if p.exists() and p.with_suffix('.json').is_file():continue
            jobs[role(c,j)].append((j,p))
        for (rig,tilt),items in jobs.items():
            s=Scene(c,1.04 if not rig else 1.,spp=spp,device=device,rig=rig,tilt=tilt)
            print('BEGIN',c,rig,tilt,len(items),bpy.app.version_string,flush=True)
            for j,p in items:
                scratch=out/f'_render_{c}.png'
                found=False
                for k in range(200):
                    key=job_seed(c,j,k)
                    row=s.pose(key)
                    if row is None: continue
                    s.render(scratch,row)
                    fg=cv.imread(str(scratch),cv.IMREAD_UNCHANGED)
                    if fg is None or fg.shape[2]!=4:raise IOError('Cycles RGBA expected')
                    if max(int(fg[0,:,3].max()),int(fg[-1,:,3].max()),int(fg[:,0,3].max()),int(fg[:,-1,3].max()))>0:
                        print('border fail',key);continue
                    for attempt in range(4):
                        token=key*10+attempt
                        im,meta=compose_frame(fg,row,token,split_for(j))
                        meta['slot']=j
                        ok,jpg=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,meta['jpeg_quality'],cv.IMWRITE_JPEG_SAMPLING_FACTOR,cv.IMWRITE_JPEG_SAMPLING_FACTOR_444])
                        assert ok
                        test=cv.imdecode(jpg,cv.IMREAD_COLOR)
                        if not valid_frame(test,meta):continue
                        p.write_bytes(jpg.tobytes())
                        p.with_suffix('.json').write_text(json.dumps(meta))
                        found=True;counts+=1
                        if counts%20==0 or pilot:print('READY',counts,p,round(time.time()-clock,1),'s',k+1,attempt+1,flush=True)
                        break
                    if found:break
                if not found:raise RuntimeError(('no pose',c,j))
    print('FINISHED',counts,round(time.time()-clock,1))
if __name__=='__main__':
    pilot='pilot' in sys.argv
    acquire(Path('tmp/pilot' if pilot else 'tmp/production'),pilot=pilot,device='CPU' if 'cpu' in sys.argv else 'METAL')
