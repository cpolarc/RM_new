"""All lengths in metres. Right-handed world space, Z up, neutral view from -Y.
The source drawings do not dimension the LED pitch. Six mm is a visual estimate.
"""
from pathlib import Path
import json
from math import radians,cos,sin,pi
import numpy as np
from train_quad import NAMES
PATTERNS=json.loads((Path(__file__).resolve().parents[1]/'dataset_tools/led_templates.json').read_text())
PITCH=.006
def led_points(cid,pitch=PITCH):
    if cid not in range(len(NAMES)):raise ValueError(cid)
    glyph=NAMES[cid].split('_')[1]
    pts=list(PATTERNS['border_xy'])
    for y,row in enumerate(PATTERNS['glyph_rows'][glyph]):
        pts.extend((x,y) for x,led in enumerate(row) if led=='1')
    return (np.float64(pts)-[8.5,7.5])*[pitch,-pitch]
def panels(cid):
    if cid%2:
        return [(0.,.275,1.164,radians(-15)),(2*pi/3,.275,1.266,radians(-15)),(4*pi/3,.275,1.368,radians(15))]
    return [(k*pi/3,.405,.355,radians(15)) for k in range(6)]
def axes(p):
    a,r,z,t=p
    right=np.array([cos(a),sin(a),0.])
    out=np.array([sin(a),-cos(a),0.])
    v=np.array([0.,0.,1.])
    return np.stack((right,cos(t)*v-sin(t)*out,cos(t)*out+sin(t)*v)),out*r+v*z
def transform(p,v):
    A,T=axes(p)
    return np.asarray(v)@A+T
def plate_corners(p,pitch=PITCH):
    return transform(p,np.array([[-8.5,7.5,0],[8.5,7.5,0],[8.5,-7.5,0],[-8.5,-7.5,0]])*pitch)
def camera_basis(eye,look,roll):
    up=np.array([0.,0.,1.])
    z=eye-look;z/=np.linalg.norm(z)
    x=np.cross(up,z);x/=np.linalg.norm(x)
    y=np.cross(z,x)
    return np.stack((cos(roll)*x+sin(roll)*y,cos(roll)*y-sin(roll)*x,z))
def project(points,eye,look,roll,res,lens):
    B=camera_basis(eye,look,roll)
    v=(np.asarray(points)-eye)@B.T
    f=lens/36.*res[0]
    return v[...,:2]*[f,-f]/(-v[...,2:])+np.asarray(res)/2-.5
def camera_spec(cid,azimuth,distance,height,roll,density=1.):
    eye=np.array([sin(azimuth)*distance,-cos(azimuth)*distance,height])
    look=np.array([0.,0.,.82 if cid%2 else .61])
    res=np.rint(np.array([540,982] if cid%2 else [1056,1020])*density).astype(int).tolist()
    focal=(466 if cid%2 else 500)*density
    lens=focal*distance*36/res[0]
    return eye,look,roll,res,lens

def rig_panel(tilt=0.):
    return (0.,.074,.359,tilt)
def rig_camera(azimuth,distance,height,roll,density=1.):
    eye=np.array([sin(azimuth)*distance,-cos(azimuth)*distance,height])
    look=np.array([0.,0.,.252])
    res=np.rint(np.array([540,522])*density).astype(int).tolist()
    return eye,look,roll,res,740*density*distance*36/res[0]
