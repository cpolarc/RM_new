"""Procedural fixtures for the competition dataset.
The counts, outpost elevations and LED layout come from the manuals.
Exterior bodies, brackets, small hardware and open covers are approximate.
"""
import numpy as np
from math import sin,cos,pi,radians
from .geometry import panels,axes,led_points,PITCH

def rim(w,h,c):
    x=w/2;y=h/2
    return np.array([[-x+c,-y],[x-c,-y],[x,-y+c],[x,y-c],[x-c,y],[-x+c,y],[-x,y-c],[-x,-y+c]])
def circle(radius,n=12,start=0.):
    a=np.arange(n)*2*pi/n+start
    return np.stack((np.cos(a),np.sin(a)),axis=1)*radius

class Mesh:
    def __init__(self):
        self.vertices=[];self.faces=[];self.materials=[]
        self.basis=np.eye(3);self.origin=np.zeros(3)
    def frame(self,p=None):
        self.basis,self.origin=axes(p) if p is not None else (np.eye(3),np.zeros(3))
    def loop(self,xy,z,at=(0,0)):
        i=len(self.vertices)
        pts=np.column_stack((xy+np.asarray(at),np.full(len(xy),z)))
        self.vertices.extend((pts@self.basis+self.origin).tolist())
        return list(range(i,i+len(pts)))
    def face(self,indices,m):
        self.faces.append(indices);self.materials.append(m)
    def bridge(self,a,b,m):
        for i in range(len(a)):
            j=(i+1)%len(a)
            self.face((a[i],a[j],b[j],b[i]),m)
    def frustum(self,bottom,top,z0,z1,m,at=(0,0)):
        a=self.loop(bottom,z0,at);b=self.loop(top,z1,at)
        self.face(a[::-1],m);self.bridge(a,b,m);self.face(b,m)
    def drum(self,r0,r1,z0,z1,m,n=12,phase=0):
        self.frustum(circle(r0,n,phase),circle(r1,n,phase),z0,z1,m)
    def block(self,x,y,z,w,h,d,m,c=.002,bev=.001):
        c=min(c,min(w,h)*.48)
        b=min(bev,.23*min(w,h,d))
        r=rim(w,h,c)
        a=self.loop(r,z-d/2,(x,y));o=self.loop(r,z+d/2-b,(x,y))
        self.bridge(a,o,m); self.face(a[::-1],m)
        if b>0:
            inner=self.loop(rim(w-2*b,h-2*b,max(.0001,c-b*.45)),z+d/2,(x,y))
            self.bridge(o,inner,m);o=inner
        self.face(o,m)
    def bolt(self,x,y,z,r=.003):
        a=self.loop(circle(r,6),z,(x,y));b=self.loop(circle(r*.9,6),z+.0016,(x,y))
        self.bridge(a,b,'rim');self.face(b,'metal')
        self.face(self.loop(circle(r*.44,6),z+.0017,(x,y)),'bezel')
    def diode(self,x,y):
        a=self.loop(circle(.00232,12),-.0003,(x,y))
        b=self.loop(circle(.00165,12),0,(x,y))
        c=self.loop(circle(.00103,12),.00002,(x,y))
        self.bridge(a,b,'aura');self.bridge(b,c,'diode');self.face(c,'core')
    def module(self,cid,p,pitch=PITCH):
        self.frame(p)
        self.block(0,0,-.045,.122,.113,.035,'carrier',.013,.004)
        self.block(0,0,-.022,.141,.126,.036,'graphite',.012,.005)
        self.block(0,0,-.010,.137,.123,.017,'rim',.011,.003)
        a=self.loop(rim(.134,.121,.009),-.00165)
        b=self.loop(rim(.130,.117,.009),.0042)
        # Allow the 2027 simulator to vary pitch, keeping the old dataset geometry intact.
        c=self.loop(rim(max(.119,17*pitch+.014),max(.106,15*pitch+.014),.009),.0042)
        d=self.loop(rim(max(.113,17*pitch+.010),max(.101,15*pitch+.010),.008),-.0010)
        self.bridge(a,b,'graphite');self.bridge(b,c,'bezel');self.bridge(c,d,'rim')
        self.face(d,'glass')
        for x in (-.041,.041):
            self.block(x,.064,-.015,.015,.016,.012,'carrier',.0015)
            self.bolt(x,.067,-.008)
        for x in (-.060,.060):
            for y in (-.051,.051):self.bolt(x,y,.0042,.0018)
        for x,y in led_points(cid,pitch):self.diode(x,y)
    def base(self):
        self.frame()
        self.drum(.908,.866,-.17,0,'stone',6)
        self.drum(.869,.861,0,.012,'metal',6)
        self.drum(.604,.576,.013,.048,'carrier',12)
        self.drum(.539,.463,.045,.287,'graphite',6,0)
        self.drum(.455,.43,.287,.303,'rim',6)
        self.drum(.275,.173,.292,.852,'bezel',12)
        self.drum(.23,.20,.84,.875,'metal',12)
        self.drum(.2,.147,.875,.91,'carrier',12)
        for k in range(6):
            a=k*pi/3
            # Six exposed mounting platforms, and the deployed protective wings between them.
            self.frame((a,.41,.16,radians(13)))
            self.block(0,0,-.025,.306,.245,.068,'metal',.023,.004)
            self.block(0,0,.01,.242,.199,.012,'carrier',.017)
            self.block(0,-.065,.018,.118,.016,.006,'rim')
            for x in (-.105,.105):
                for z in (-.08,.08):self.bolt(x,z,.016,.005)
            self.frame((a,.242,.624,radians(5)))
            self.block(0,0,-.030,.125,.47,.081,'graphite',.012)
            self.block(0,0,.012,.085,.398,.012,'strip',.012)
            for s in (-1,1):
                self.block(.061*s,0,.013,.014,.447,.022,'metal',.004)
            self.frame((a+pi/6,.481,.533,radians(8)))
            self.block(0,0,-.016,.211,.58,.081,'carrier',.022,.006)
            self.block(0,.012,.025,.189,.531,.022,'graphite',.016,.005)
            self.block(0,.012,.039,.164,.468,.010,'metal' if k%2==0 else 'carrier',.012)
            self.block(.031,.011,.045,.009,.305,.004,'strip',.002)
            for s in (-1,1):
                self.block(s*.094,0,.034,.015,.473,.016,'rim',.003)
                for h in (-.236,.236):self.bolt(s*.073,h,.037,.004)
                self.block(s*.046,-.1,-.14,.02,.044,.255,'metal')
        self.frame()
        self.drum(.095,.08,.907,1.035,'graphite')
        self.block(0,0,1.043,.98,.153,.126,'carrier',.023,.006)
        self.block(0,0,1.107,.954,.148,.022,'rim',.018,.004)
        self.block(0,0,1.127,.918,.119,.027,'graphite',.015,.003)
        for s in (-1,1):
            self.block(.444*s,0,1.065,.058,.19,.17,'bezel',.012,.004)
            for i in range(6):
                self.block(s*(.191+.038*i),0,.975,.022,.129,.046,'graphite',.005)
        self.top(1.072)
    def outpost(self,supports=True):
        self.frame()
        self.drum(.355,.354,0,.137,'stone',8,pi/8)
        self.drum(.352,.349,.137,.15,'metal',8,pi/8)
        self.drum(.259,.235,.15,.206,'bezel',12)
        self.drum(.23,.186,.20,.604,'carrier',12)
        self.drum(.2,.18,.594,.626,'rim',12)
        self.drum(.178,.14,.62,1.157,'graphite',12)
        self.drum(.148,.14,1.157,1.432,'carrier',12)
        self.drum(.153,.141,1.43,1.472,'metal',12)
        self.drum(.125,.119,1.472,1.543,'carrier',12)
        for k in range(6):
            a=k*pi/3
            self.frame((a,.204,.392,radians(7)))
            self.block(0,0,.005,.124,.403,.028,'graphite',.012,.004)
            self.block(0,0,.021,.087,.31,.007,'carrier',.005)
            self.block(0,.101,.027,.046,.039,.01,'bezel')
            for s in (-1,1):
                self.bolt(.046*s,-.176,.019)
                self.bolt(.046*s,.176,.019)
            self.frame((a,.155,.89,radians(3.5)))
            self.block(0,0,-.006,.085,.526,.026,'carrier',.006)
            if k%2==0:
                self.block(0,0,.009,.037,.479,.009,'bezel',.004)
                self.block(0,0,.016,.018,.453,.006,'strip',.004)
            for s in (-1,1):
                self.block(.038*s,0,.009,.008,.51,.01,'rim',.002)
                self.bolt(.034*s,.230,.016)
        if supports:self.outpost_mounts()
        self.top(1.525)
    def outpost_mounts(self):
        for a,r,z,t in panels(9):
            self.frame((a,.17,z,0))
            self.block(0,0,-.005,.112,.032,.116,'metal')
            self.block(0,0,.031,.084,.05,.064,'graphite')
            self.block(0,-.009,-.018,.105,.118,.026,'carrier')
    def top(self,z):
        self.frame((0.,0.,z,0))
        self.block(0,0,0,.21,.18,.154,'graphite',.026,.008)
        self.block(0,0,.077,.168,.132,.033,'carrier',.019,.006)
        self.block(0,.012,.096,.141,.091,.014,'bezel',.016,.002)
        for r,depth,m in ((.037,.105,'metal'),(.029,.107,'bezel'),(.021,.109,'green')):
            self.face(self.loop(circle(r,24),depth,(0,.008)),m)
        self.frame((0.,.045,z+.072,radians(62.5)))
        self.block(0,0,0,.182,.091,.022,'rim',.009)
        self.block(0,0,.013,.157,.074,.006,'carrier',.007)
    def rig(self):
        self.frame()
        self.block(0.,0.,.013,.397,.268,.026,'graphite',.021,.006)
        self.block(0.,0.,.035,.242,.157,.02,'carrier',.01,.003)
        self.block(0.,.004,.221,.055,.057,.361,'metal',.004,.001)
        self.frame((0.,.024,.311,0.))
        self.block(0,.006,.006,.181,.022,.017,'carrier')
        self.block(0,.085,.006,.181,.022,.017,'carrier')
        self.block(0,-.123,.005,.065,.228,.02,'graphite',.005)
        for u in [-1,1]:
            self.block(.084*u,.043,.007,.012,.113,.024,'bezel',.002)
            self.block(.024*u,-.128,.019,.005,.195,.004,'rim')
            for y in (.006,.085):self.bolt(.084*u,y,.02)
            self.bolt(.019*u,-.222,.016)
def build(cid,rig=False,tilt=0.):
    obj=Mesh()
    if rig:
        from .geometry import rig_panel
        obj.rig();obj.module(cid,rig_panel(tilt));return obj
    if cid%2:obj.outpost()
    else:obj.base()
    for p in panels(cid):obj.module(cid,p)
    return obj
