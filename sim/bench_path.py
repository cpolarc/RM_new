"""Offline scene definitions, in metres and seconds. No image processing or model inputs."""
from dataclasses import dataclass
from math import sin, cos, pi, radians

import numpy as np
from .geometry import plate_corners, project, panels, axes

FPS = 30
FRAMES = 4*FPS
RES = (1920,1080)
BENCH_PITCH = .0065  # Inferred from Appendix photos. A defined dimension in the simulator only.
CAR_PANELS = tuple((i*pi/2, .285 if i%2==0 else .300, .290 if i%2==0 else .250,
                    radians(15)) for i in range(4))
CLIPS = ('红 1 · 近距斜行','蓝 1 · 转向换面','红 3 · 直线接近','蓝 3 · 变速横移',
         '红 4 · 原地旋转','蓝 4 · 平移旋转','红 7 · 远距侧面','蓝 7 · 逆光换面',
         '红方基地 · 展开','蓝方基地 · 展开','红方前哨站 · 旋转','蓝方前哨站 · 旋转',
         '双车 · 交叉遮挡','双车 · 同色不同号','双车 · 反向旋转','双车 · 暗场交会')
# The names describe the trials, not detector output.
CLASSES = (0,4,1,5,2,6,3,7,8,10,9,11)


@dataclass(frozen=True)
class Instance:
    tag: str
    cls: int
    position: tuple
    yaw: float
    spin: float = 0.

    @property
    def panels(self):
        return CAR_PANELS if self.cls<8 else tuple(panels(self.cls))

    def rotation(self):
        c,s=cos(self.yaw+self.spin),sin(self.yaw+self.spin)
        return np.array([[c,-s,0],[s,c,0],[0,0,1]])


@dataclass(frozen=True)
class State:
    section: int
    time_s: float
    instances: tuple
    eye: tuple
    look: tuple
    roll: float
    focal_px: float
    lamp: float
    gain: float

    def camera_spec(self):
        return np.array(self.eye),np.array(self.look),self.roll,RES,self.focal_px*36/RES[0]


def scene_at(k,i):
    if not 0<=k<len(CLIPS) or not 0<=i<FRAMES:
        raise ValueError('unknown frame')
    t=i/FPS
    s=i/(FRAMES-1)
    a=2*pi*s
    f=1800.
    e=(0.,-.10,.605)
    look=(0.,3.50,.45)
    roll=0.
    lamp=(1.,1.08,.95,1.15,1.,.84,.8,.65,1.1,1.,.92,.87,.96,.9,.8,.44)[k]
    gain=(1.,1.,1.15,1.,.9,1.,1.12,.90,1.,1.,1.,.90,.95,.86,1.1,1.1)[k]
    if k<8:
        if k==0:
            e=(0.,-.10,.88)
            look=(0.,2.65,.49)
            x,y,yaw=.52*sin(a),2.80+.42*cos(a),.65+.45*sin(a+.35)
        elif k==1:
            x,y,yaw=-.55*cos(a*.5),2.9+.35*sin(a),-1.1+3.8*s
        elif k==2:
            x,y,yaw=.22*sin(a),4.0+1.74*cos(a*.5),.39
        elif k==3:
            x,y,yaw=.95*sin(a),3.60+.40*cos(a),-.54+.22*cos(a)
            e=(.16*cos(a),-.1,.60)
            look=(.05*sin(a),3.6,.46)
        elif k==4:
            x,y,yaw=.06,3.35,.25+pi*t
        elif k==5:
            x,y,yaw=.80*sin(a),4.04-.67*cos(a),.81-2.25*t
            roll=.015*sin(a)
        elif k==6:
            f=1620.
            x,y,yaw=1.22*sin(a),5.54+.40*cos(a),.37+.42*sin(a-.3)
        else:
            f=1650.
            x,y,yaw=-1.02*sin(a),4.95+.61*cos(a),-1.21+2.86*s
        models=(Instance('car',CLASSES[k],(x,y,0.),yaw),)
    elif k in (8,9):
        # Six exposed base modules fixed to the structure. Only the camera translates.
        sign=1 if k==8 else -1
        e=(sign*(.32*cos(a/2)),.19*sin(a)-.1,.66)
        look=(.04*sin(a),4.6,.62)
        models=(Instance('base',CLASSES[k],(sign*.18,4.12 if k==8 else 5.40,.17),
                         radians(7 if k==8 else -27)),)
    elif k in (10,11):
        # Steady-state interval after spin-up. Fixed pedestal and top, moving middle carrier.
        e=(.26*sin(a),-.10,.80)
        look=(0.,4.4,1.53 if k==10 else 1.35)
        models=(Instance('outpost',CLASSES[k],(0.,3.75 if k==10 else 5.1,0.),0.,
                         (0. if k==10 else 1.1)+.8*pi*t),)
    else:
        f=1600.
        e=(.15*sin(a),-.10,.71)
        look=(0.,4.2,.50)
        first,second=((1,6),(2,3),(7,0),(4,1))[k-12]
        if k==14:
            x1,x2=-.84+.22*cos(a),.80-.22*cos(a)
        else:
            x1=1.05*cos(a/2)
            x2=-1.20*cos(a/2+.18)
        models=(Instance('near',first,(x1,3.18+.24*sin(a),0.),.28+(-2.55 if k==14 else .8)*t),
                Instance('far',second,(x2,5.02+.35*cos(a),0.),.79+(2.05 if k==14 else -.51)*t))
    return State(k+1,t,models,e,look,roll,f,lamp,gain)


def evaluate_landmarks(state,instance,panel):
    """Independent analytic comparator for the renderer projection, in global coordinates."""
    points=plate_corners(panel,pitch=BENCH_PITCH)@instance.rotation().T+instance.position
    normal=instance.rotation()@axes(panel)[0][2]
    return project(points,*state.camera_spec()),points.mean(axis=0),normal
