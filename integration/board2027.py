"""RM2027 offline observations. Derived solely from camera metadata and image detections."""
from math import cos, radians, sin

import numpy as np

from sim.bench_path import BENCH_PITCH
from sim.geometry import PATTERNS
from .debug import camera_for

_GLYPHS=tuple(PATTERNS['glyph_rows'])
_BITS=np.array([[[int(x) for x in row] for row in PATTERNS['glyph_rows'][g]]
                for g in _GLYPHS],dtype=float)[:,1:-1,1:-1]
_EDGES=np.zeros((16,18),bool)
for _x,_y in PATTERNS['border_xy']:
    # Four half-pitch chamfer dots do not lie on regular cells.
    if int(_x)==_x and int(_y)==_y:
        _EDGES[int(_y),int(_x)]=True


def camera_2027(source,scales):
    # Re-evaluate the same train-only scale for this pitch. Never use the clip range as a depth.
    camera=camera_for(source,scales)
    original_pitch=scales['panel_m'][0]/17
    camera.update(pitch_m=BENCH_PITCH,focal_px=camera['focal_px']*original_pitch/BENCH_PITCH,
                  up_camera=[0,-1,0] if '平视' in source else None)
    return camera


def number_image(binary_hex):
    b=np.frombuffer(bytes.fromhex(binary_hex),np.uint8)
    if b.size!=88*98//8:
        raise ValueError('unexpected FYT number_img size')
    return np.unpackbits(b).reshape(88,98)*255


def board_bits(binary):
    return binary[4:84,4:94].reshape(16,5,18,5).mean(axis=(1,3))/255.


def led_audit(binary_hex):
    """Inspect the rectified grid. Never manufacture a class label from a template match."""
    cells=board_bits(number_image(binary_hex))
    core=cells[1:-1,1:-1]
    x=core-core.mean()
    ref=_BITS-_BITS.mean(axis=(1,2),keepdims=True)
    norm=np.linalg.norm(x)*np.linalg.norm(ref,axis=(1,2))
    scores=(ref*x).sum(axis=(1,2))/np.maximum(norm,1e-9)
    a,b=np.argsort(scores)[-2:][::-1]
    contrast=float(cells[_EDGES].mean()-np.percentile(core,15))
    return dict(glyph=_GLYPHS[a] if scores[a]>.3 else None,score=float(scores[a]),
                margin=float(scores[a]-scores[b]),contrast=contrast)


def _normal(p):
    a,b,c=[radians(p[k]) for k in ('pitch_deg','yaw_deg','roll_deg')]
    return np.array([-cos(c)*sin(b)*cos(a)-sin(c)*sin(a),
                     -sin(c)*sin(b)*cos(a)+cos(c)*sin(a),-cos(b)*cos(a)])


def _angle(a,b):
    return float(np.degrees(np.arccos(np.clip(a@b,-1.,1.))))


def mount_up(view):
    """Estimate vertical from the two axes of a 15-degree vehicle panel (S124)."""
    a,b,c=[radians(view[key]) for key in ('pitch_deg','yaw_deg','roll_deg')]
    down=np.array([cos(c)*sin(b)*sin(a)-sin(c)*cos(a),
                   sin(c)*sin(b)*sin(a)+cos(c)*cos(a),cos(b)*sin(a)])
    return sin(radians(15))*_normal(view)-cos(radians(15))*down


def edge_on_choice(panel,options,up,prior):
    """Allow the second solution on a narrow view only with two independent checks."""
    if (panel['cls']>=8 or up is None or prior is None or options is None
            or options.get('alternate') is None or options['gap_px']<=.35):
        return None
    q=np.asarray(panel['q'])
    lengths=np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1)
    w,h=lengths[::2].mean(),lengths[1::2].mean()
    alternate=options['alternate']
    if w>=.45*h or alternate['mean_error_px']>.025*h:
        return None
    last=_normal(prior)
    if (_angle(last,_normal(options))>90. and _angle(last,_normal(alternate))<15.
            and _angle(mount_up(options),up)>20. and _angle(mount_up(alternate),up)<12.):
        return dict(alternate,gap_px=options['gap_px'])
    return None


def choose_orientation(options,cls,up,previous):
    """Resolve near-equal IPPE solutions without altering the four image points."""
    if options is None:
        return None,'missing'
    first=dict(options)
    alt=first.pop('alternate',None)
    gap=first['gap_px']
    if alt is None or gap is None or gap>.35:
        return first,'reprojection'
    second=dict(alt,gap_px=gap)
    n1,n2=_normal(first),_normal(second)
    if up is not None:
        # S124 specifies a 15-degree mount. Outpost levels can have opposite inclinations.
        def deviation(n):
            tilt=90-_angle(n,np.asarray(up))
            return abs((abs(tilt) if cls in (9,11) else tilt)-15.)
        d1,d2=deviation(n1),deviation(n2)
        if abs(d1-d2)>6.:
            return (second,'mount') if d2<d1 else (first,'reprojection')
    if previous is not None:
        prior=_normal(previous)
        if _angle(n1,prior)>25. and _angle(n2,prior)<12.:
            return second,'continuity'
    return first,'reprojection'


def _same_board(previous,current):
    if not previous or not current:
        return {}
    distance=np.full((len(previous),len(current)),np.inf)
    for i,a in enumerate(previous):
        for j,b in enumerate(current):
            if a['cls']!=b['cls']:
                continue
            p,q=np.array(a['q']),np.array(b['q'])
            size=min(np.linalg.norm(z[[1,0]]-z[[2,3]],axis=1).mean() for z in (p,q))
            if size>0:
                distance[i,j]=np.mean(np.linalg.norm(q-p,axis=1))/size
    return {j:i for j,i in enumerate(np.argmin(distance,axis=0))
            if distance[i,j]<.60 and np.argmin(distance[i])==j}


class SensorReview:
    """Resolve IPPE ambiguity from current and earlier observations. Never extrapolate a plate."""

    def __init__(self):
        self.previous=None
        self.vertical=[]

    def _estimate_up(self,sec,panels,options):
        # Causal estimate for an uncalibrated, upright camera. Only separated IPPE
        # solutions enter the window. Never feed a previous tie-break back into it.
        self.vertical=[(t,x) for t,x in self.vertical if 0<=sec-t<=.5]
        for p,v in zip(panels,options,strict=True):
            if p['cls']>=8 or v is None or v['gap_px'] is None or v['gap_px']<=.35:
                continue
            axis=mount_up(v)
            if _angle(axis,np.array([0,-1.,0]))<40.:
                self.vertical.append((sec,axis))
        if not self.vertical:
            return None
        center=np.median([x for t,x in self.vertical],axis=0)
        return center/np.linalg.norm(center)

    def select(self,src,sec,panels,options,up):
        prior={}
        if self.previous is not None:
            name,old,observations,chosen=self.previous
            if src==name and 0<sec-old<.08:
                prior={j:chosen[i] for j,i in _same_board(observations,panels).items()}
            else:
                self.vertical=[]
        if up is not None:
            self.vertical=[]
        estimate=self._estimate_up(sec,panels,options) if up is None else None
        views=[]
        reasons=[]
        for j,(p,v) in enumerate(zip(panels,options,strict=True)):
            ref=estimate if p['cls']<8 and up is None else up
            pose=edge_on_choice(p,v,ref,prior.get(j))
            if pose is not None:
                why='edge'
            else:
                pose,why=choose_orientation(v,p['cls'],ref,prior.get(j))
                if (p['cls']<8 and estimate is not None and v and v.get('alternate') is not None
                        and v['gap_px']<=.35):
                    a,b=(_angle(mount_up(z),estimate) for z in (v,v['alternate']))
                    if abs(a-b)>4. and min(a,b)<12.:
                        pose=(dict(v['alternate'],gap_px=v['gap_px']) if b<a
                              else {k:x for k,x in v.items() if k!='alternate'})
                        why='upright'
            views.append(pose)
            reasons.append(why)
        self.previous=(src,sec,panels,views)
        return views,reasons


def infer(native,review,image,meta,camera):
    """Run the same interface on either stream. No geometric labels accepted as input."""
    from time import perf_counter
    if image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
        raise ValueError('expected 1080p camera frame')
    if 'objects' in meta or 'truth' in meta:
        raise ValueError('evaluation must be a separate pass')
    result=native.observe(image,[v['box'] for v in meta['vehicles']])
    assigned=[[] for _ in meta['vehicles']]
    for j,item in enumerate(result['board_2027']):
        if item['vehicle_id']>=0:
            assigned[item['vehicle_id']].append(j)
        item['led']=led_audit(item['binary_hex'])
    started=perf_counter()
    options=[native.panel_options(item['landmarks'],camera['focal_px'],camera['pitch_m'])
             for item in result['fyt']]
    views,reasons=review.select(meta['source'],meta['source_s'],result['predictions'],
                                options,camera['up_camera'])
    return dict(result,**meta,vehicle_panels=assigned,pose=views,solutions=options,chosen_by=reasons,
                pose_ms=(perf_counter()-started)*1000,camera=camera,fire_command=None)
