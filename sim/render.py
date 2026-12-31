"""Cycles-only foreground acquisition; visible panels must pass ray occlusion checks."""
from pathlib import Path
import os,sys,time,math,json
import numpy as np
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree
from .geometry import axes,panels,plate_corners,camera_spec,project,camera_basis,transform
from .mesh import build
from math import pi,radians,sin,cos
SURFACE={
 'carrier':((.056,.063,.077),.57,.38),
 'graphite':((.021,.023,.028),.30,.48),
 'rim':((.097,.11,.123),.67,.25),
 'metal':((.195,.215,.237),.68,.33),
 'stone':((.222,.217,.18),.13,.67),
 'bezel':((.009,.011,.014),.18,.52),
 'glass':((.008,.005,.009),.04,.37)}
RED={'diode':(5.2,.045,.009),'core':(9.5,1.2,.32),'aura':(1.2,.004,.009),'strip':(.68,.007,.005),'green':(.01,1.1,.02)}
BLUE={'diode':(.008,.26,5.6),'core':(.22,1.75,10.),'aura':(.003,.04,1.3),'strip':(.005,.066,.87),'green':(.01,1.1,.02)}
def make_material(name):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    if name in SURFACE:
        color,metal,rough=SURFACE[name]
        p=nodes.get('Principled BSDF')
        p.inputs['Base Color'].default_value=(*color,1)
        p.inputs['Roughness'].default_value=rough
        p.inputs['Metallic'].default_value=metal
    else:
        p=nodes.new('ShaderNodeEmission');p.name='Radiance'
        m.node_tree.links.new(p.outputs[0],nodes.get('Material Output').inputs['Surface'])
        if hasattr(m.cycles,'emission_sampling'):m.cycles.emission_sampling='NONE'
    return m
def add_light(scene,name,typ,energy,loc,size=2.):
    data=bpy.data.lights.new(name,typ);data.energy=energy
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj)
    obj.location=loc;obj.rotation_euler=(Vector((0,0,.72))-obj.location).to_track_quat('-Z','Y').to_euler()
    if typ=='AREA':data.shape='DISK';data.size=size
    return obj
class Scene:
    def __init__(self,cid,density=1.,spp=3,device='CPU',threads=5,rig=False,tilt=0.):
        self.cid=cid; self.density=density
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene=bpy.context.scene;self.scene=scene
        scene.render.engine='CYCLES';scene.render.film_transparent=True
        scene.cycles.samples=spp;scene.cycles.max_bounces=1
        scene.cycles.diffuse_bounces=0;scene.cycles.glossy_bounces=1
        scene.cycles.use_denoising=False;scene.cycles.use_adaptive_sampling=False
        scene.cycles.transparent_max_bounces=1
        scene.render.threads_mode='FIXED';scene.render.threads=threads
        scene.render.use_persistent_data=True
        scene.render.resolution_percentage=100
        scene.render.image_settings.file_format='PNG'
        scene.render.image_settings.color_mode='RGBA'
        scene.render.image_settings.color_depth='8'
        scene.render.image_settings.compression=24
        scene.view_settings.view_transform='Standard'
        if device!='CPU':
            prefs=bpy.context.preferences.addons['cycles'].preferences
            prefs.compute_device_type=device
            for d in prefs.get_devices_for_type(device):d.use=d.type==device
            scene.cycles.device='GPU'
        scene.world=bpy.data.worlds.new('Room')
        scene.world.use_nodes=True
        self.env=scene.world.node_tree.nodes['Background']
        self.key=add_light(scene,'Key','AREA',282.,(-1.6,-2.5,3.2),2.4)
        self.fill=add_light(scene,'Fill','AREA',125.,(1.5,.7,2.4),1.2)
        data=bpy.data.cameras.new('K')
        data.sensor_fit='HORIZONTAL';data.sensor_width=36.;data.clip_start=.025;data.clip_end=200
        cam=bpy.data.objects.new('Camera',data)
        scene.collection.objects.link(cam);scene.camera=cam;self.camera=cam
        from .geometry import rig_panel
        self.rig=rig
        self.tilt=tilt
        self.panels=[rig_panel(tilt)] if rig else panels(cid)
        mesh=build(cid,rig,tilt)
        m=bpy.data.meshes.new('Fixture')
        m.from_pydata(mesh.vertices,[],mesh.faces)
        self.bvh=BVHTree.FromPolygons(mesh.vertices,mesh.faces)
        self.vertices=np.asarray(mesh.vertices)
        self.materials={name:make_material(name) for name in sorted(set(mesh.materials))}
        index={k:i for i,k in enumerate(self.materials)}
        for mat in self.materials.values():m.materials.append(mat)
        m.polygons.foreach_set('material_index',np.array([index[k] for k in mesh.materials],np.int32))
        m.update()
        ob=bpy.data.objects.new('Station' if cid%2 else 'Base',m);scene.collection.objects.link(ob)
        self.names=BLUE if cid>=10 else RED
        bpy.context.view_layer.update()
    def visible(self,p,eye):
        A,T=axes(p)
        view=(eye-T)/np.linalg.norm(eye-T)
        cosview=float(A[2]@view)
        if cosview<=0:return 0.,cosview
        # Sample the plane inside the perimeter and at light strip centrelines.
        samples=transform(p,[[x,y,.0001] for x in (-.051,-.03,0,.03,.051) for y in (-.045,-.028,0,.028,.045)])
        hits=0
        for v in samples:
            dist=np.linalg.norm(v-eye)
            h=self.bvh.ray_cast(Vector(eye),Vector((v-eye)/dist),dist-.0012)
            hits+=h[0] is None
        return hits/len(samples),cosview
    def pose(self,seed):
        rng=np.random.default_rng(seed);u=rng.uniform
        cid=self.cid
        roll=u(-.074,.074)
        phi=u(-pi,pi)
        distance=math.exp(u(math.log(1.92),math.log(9.)))
        height=u(.16,1.65) if cid%2 else u(.11,1.22)
        if self.rig:
            from .geometry import rig_camera
            phi=u(-1.075,1.075)
            distance=math.exp(u(math.log(.97),math.log(6.)))
            height=u(.11,min(1.35,.32+distance*.37))
            spec=rig_camera(phi,distance,height,roll,self.density)
        else:spec=camera_spec(cid,phi,distance,height,roll,self.density)
        eye,look,roll,res,lens=spec
        ground=project([[0,0,0 if cid%2 or self.rig else -.17]],*spec)[0]
        known=[];shadowed=[]
        for k,p in enumerate(self.panels):
            seen,ct=self.visible(p,eye)
            if seen<=.005:continue
            q=project(plate_corners(p),*spec)
            w=np.linalg.norm(q[[0,3]]-q[[1,2]],axis=1).mean()
            h=np.linalg.norm(q[0:2]-q[[3,2]],axis=1).mean()
            if seen<.999 or ct<.34 or w/h<.38:
                if seen>.075 and ct>.12:return None
                shadowed.append([k,seen,round(ct,4)]);continue
            if min(q.min(0))<6 or min(res-q.max(0))<6:return None
            known.append(dict(q=q.round(5).tolist(),cls=cid,panel=k,coverage=seen,incidence=round(ct,6)))
        if not known:return None
        ext=project(self.vertices,*spec)
        if ext.min()<4 or (res-ext.max(0)).min()<4:return None
        cam=self.camera;scene=self.scene
        B=camera_basis(eye,look,roll)
        mat=np.eye(4);mat[:3,:3]=B.T;mat[:3,3]=eye
        cam.matrix_world=Matrix(mat.tolist());cam.data.lens=lens
        scene.render.resolution_x,scene.render.resolution_y=res
        scene.cycles.seed=int(seed)%2147483647
        bpy.context.view_layer.update()
        err=0.
        for d in known:
            q=[]
            for corner in plate_corners(self.panels[d['panel']]):
                a=world_to_camera_view(scene,cam,Vector(corner))
                q.append([a.x*res[0]-.5,(1-a.y)*res[1]-.5])
            err=max(err,float(np.abs(np.array(q)-d['q']).max()))
        if err>.002:raise RuntimeError(('bad projection',err))
        exposure=u(.71,1.61)
        ambient=u(.3,1.02)
        self.env.inputs['Color'].default_value=(ambient,ambient,ambient*u(.8,1.17),1)
        self.env.inputs['Strength'].default_value=u(.41,.88)
        a=u(-pi,pi)
        self.key.location=(2.4*cos(a),2.4*sin(a),u(2.42,4.16))
        self.key.rotation_euler=(Vector((0,0,.85))-self.key.location).to_track_quat('-Z','Y').to_euler()
        self.key.data.energy=u(150,550);self.key.data.size=u(1.1,3.8)
        self.fill.data.energy=u(65,208)
        tint=u(.72,1.36)
        for name,color in self.names.items():
            if name not in self.materials:continue
            e=self.materials[name].node_tree.nodes['Radiance']
            col=np.float64(color);col[1]*=tint
            e.inputs[0].default_value=(*col,1)
            e.inputs[1].default_value=exposure if name not in ('green','strip') else u(.55,1.21)
        for name,(base,metal,rough) in SURFACE.items():
            if name not in self.materials:continue
            p=self.materials[name].node_tree.nodes['Principled BSDF']
            p.inputs['Base Color'].default_value=(*(np.array(base)*u(.68,1.44)),1)
            p.inputs['Roughness'].default_value=np.clip(rough*u(.65,1.39),.12,.88)
        return dict(seed=int(seed),rig=self.rig,tilt=self.tilt,cid=cid,eye=eye.tolist(),look=look.tolist(),roll=roll,azimuth=phi,distance=distance,ground=ground.tolist(),res=res,lens_mm=lens,sensor_width_mm=36,objects=known,hidden=shadowed,projection_error=err,blender=bpy.app.version_string,samples=scene.cycles.samples)
    def render(self,path,row):
        path.parent.mkdir(exist_ok=True,parents=True)
        self.scene.render.filepath=str(path.resolve())
        bpy.ops.render.render(write_still=True)
        if not path.exists():raise ValueError(path)
        path.with_suffix('.json').write_text(json.dumps(row))
