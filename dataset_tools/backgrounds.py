"""Extract clean, same-video venue backgrounds for the 38 RM recordings.

Run from the workspace root with python -m dataset_tools.backgrounds. Source
frame numbers refer to the existing 4 fps JPEGs, not original video frames.
No world pixels are generated or taken from other recordings.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import json

import cv2 as cv
import numpy as np
from scripts.sample import inventory

OUTPUT=Path("tmp/backgrounds")
FRAMES=Path("tmp/frames")
W,H=1920,1080
# Frame with robot well left, frame with robot well right, static overlap x.
# Positions were surveyed at 4 fps and inspected visually.
PAIRS={
    '3b3_1':(111,78,950), '3b4_1':(30,63,950), '3b7_2':(69,45,970),
    '3b7_4':(9,21,970), '3r1_2':(33,126,960), '3r3_1':(93,84,920),
    '3r4_2':(42,30,940), '3r7_1':(36,51,960), '3r7_3':(24,36,960),
    '5b1_1':(162,132,934), '5b3_1':(156,168,943), '5b4_1':(123,165,923),
    '5b7_1':(102,114,920), '5b7_2':(39,27,920), '5r1_1':(144,126,1035),
    '5r3_1':(162,177,1060), '5r4_1':(195,162,920), '5r7_1':(111,129,920),
    '5r7_2':(54,39,920),
}
STILL={'2b1_1','2b3_1','2b4_1','2b7_1','2r1_1','2r3_1','2r4_1','2r7_1',
       '3b1_1','3b1_2','3b3_2','3b4_2','3b7_1','3b7_3','3r1_1','3r1_3',
       '3r3_2','3r4_1','3r7_2'}


@dataclass(frozen=True)
class Recipe:
    source:str
    split:str
    kind:str
    inputs:tuple[Path,...]
    ground:tuple[int,int,int,int]
    # The third crop parameter is width. Height is exactly 9/16 of width.
    crop:tuple[int,int,int]|None=None
    seam:int|None=None

    @property
    def file(self):
        return OUTPUT/f'{self.source}_{self.kind}.jpg'


def plans(sources):
    recipes=[]
    for row in sources:
        vid=row['id']
        split=row['split']
        parent=FRAMES/vid
        def frame(idx):
            return parent/f'{idx:04d}.jpg'
        def crop(kind,idx,window,ground):
            recipes.append(Recipe(vid,split,kind,(frame(idx),),ground,crop=window))
        if vid in PAIRS:
            l,r,seam=PAIRS[vid]
            if vid[0]=='5':
                ground=(670 if vid in {'5r1_1','5r3_1'} else 435,818,1280,947)
                window=(64,457,1056)
                close_ground=(710,645,1690,800)
            else:
                low=vid.startswith(('3r3','3r4'))
                ground=(350,755 if low else 865,1310,988)
                window=(32,300,1312)
                close_ground=(450,622 if low else 814,1690,989)
            recipes.append(Recipe(vid,split,'wide',(frame(l),frame(r)),ground,seam=seam))
            crop('close',r,window,close_ground)
        elif vid in STILL:
            if vid[0]=='2':
                crop('left',0,(0,629,560),(300,540,1670,939))
                crop('right',0,(1216,467,704),(178,550,1200,935))
            elif vid.startswith(('3b','3r7')):
                crop('left',0,(0,700,576),(235,592,1680,935))
                crop('right',0,(1184,635,736),(160,649,1490,958))
            else:
                crop('left',0,(0,579,528),(300,850 if vid=='3r1_3' else 614,1655,944))
                crop('right',0,(1168,502,752),(220,681,1020 if vid in {'3r3_2','3r4_1'} else 1540,940))
        else:
            raise ValueError(f'No reviewed background locations for {vid}')
    return recipes


def split_list(recipes,videos):
    return [r for r in recipes if not videos or r.source in videos]


def merge(left_robot,right_robot,seam):
    # Only translate by measured whole pixels. No reflected border pixels.
    # Search around the centre strip of the two frames, away from both robots.
    y0,y1=155,940
    x0,x1=seam-90,seam+90
    pad=16
    a=cv.cvtColor(left_robot,cv.COLOR_BGR2GRAY)
    b=cv.cvtColor(right_robot,cv.COLOR_BGR2GRAY)
    corr=cv.matchTemplate(b[y0-pad:y1+pad,x0-pad:x1+pad],a[y0:y1,x0:x1],
                          cv.TM_CCOEFF_NORMED)
    _,peak,_,(x,y)=cv.minMaxLoc(corr)
    dx,dy=x-pad,y-pad
    if peak<.90 or max(abs(dx),abs(dy))==pad:
        raise ValueError(f'Static area registration failed: {peak:.4f} {dx} {dy}')
    # A shift is applied only to the relevant physical source pixels. Exclude
    # the unavailable one-pixel strips, then retain a true 16:9 field of view.
    xmin,ymin=max(0,-dx),max(0,-dy)
    xmax,ymax=W-max(0,dx),H-max(0,dy)
    scale=min((xmax-xmin)//16,(ymax-ymin)//9)
    w,h=16*scale,9*scale
    u,v=(xmin+xmax-w)//2,(ymin+ymax-h)//2
    left=right_robot[v+dy:v+dy+h,u+dx:u+dx+w]
    right=left_robot[v:v+h,u:u+w]
    c=seam-u
    lo,hi=c-56,c+56
    result=right.copy()
    result[:,:lo]=left[:,:lo]
    f=np.linspace(0,1,hi-lo,dtype=np.float32)[None,:,None]
    aa,bb=left[:,lo:hi],right[:,lo:hi]
    result[:,lo:hi]=np.rint(aa*(1-f)+bb*f).astype(np.uint8)
    stats={'method':'aligned_two_frame','shift':[dx,dy],'seam_x':seam,
           'match':round(peak,5),'mean_difference':round(float(cv.absdiff(aa,bb).mean()),4),
           'window':[u,v,w,h],'scale':round(W/w,5)}
    return cv.resize(result,(W,H),interpolation=cv.INTER_LINEAR),stats


def make(item):
    images=[]
    for p in item.inputs:
        if p.parent!=FRAMES/item.source:
            raise ValueError('Frames from different videos cannot be combined.')
        a=cv.imread(str(p))
        if a is None or a.shape!=(H,W,3):
            raise ValueError(f'Bad input {p}')
        images.append(a)
    if item.seam is not None:
        return merge(*images,item.seam)
    x,y,w=item.crop
    h=w*9//16
    if w%16 or x<0 or y<0 or x+w>W or y+h>H:
        raise ValueError(item)
    patch=images[0][y:y+h,x:x+w]
    return cv.resize(patch,(W,H),interpolation=cv.INTER_CUBIC),{
        'method':'single_crop','window':[x,y,w,h],'scale':round(W/w,5)}


def screen(im):
    # Candidate warnings, not an acceptance test. Coloured equipment may be
    # present in the hall. Every result also gets a visual check.
    b,g,r=cv.split(im)
    flags=[]
    for color,main,other in [('red',r,b),('blue',b,r)]:
        score=cv.min(cv.subtract(main,other),cv.subtract(main,g))
        mask=cv.morphologyEx((score>55).astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(cnt)
            if h>=12 and w>=6 and cv.contourArea(cnt)>=50:
                flags.append([color,x,y,w,h])
    return flags


def run(videos=()):
    cv.setNumThreads(1)
    (OUTPUT/'qa').mkdir(parents=True,exist_ok=True)
    index=[]
    checks=[]
    for item in split_list(plans(inventory()),set(videos)):
        full,stats=make(item)
        flags=screen(full)
        if not cv.imwrite(str(item.file),full,[cv.IMWRITE_JPEG_QUALITY,95]):
            raise OSError(item.file)
        cv.imwrite(str(OUTPUT/'qa'/item.file.name),cv.resize(full,(704,396),interpolation=cv.INTER_AREA),
                   [cv.IMWRITE_JPEG_QUALITY,93])
        index.append(dict(file=str(item.file),source=item.source,split=item.split,ground=item.ground))
        checks.append(dict(**index[-1],inputs=[str(p) for p in item.inputs],**stats,flags=flags))
        print(item.file.name,stats.get('match','-'),stats.get('mean_difference','-'),flags,flush=True)
    suffix='_preview' if videos else ''
    for name,rows in [('index',index),('checks',checks)]:
        out=OUTPUT/f'{name}{suffix}.json'
        staging=out.with_suffix('.part')
        staging.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
        staging.replace(out)
    return index

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('videos',nargs='*')
    run(ap.parse_args().videos)
