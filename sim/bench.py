"""Acquire raw camera observations and independent geometric references in Blender Cycles."""
import argparse
from hashlib import sha256
import json
from math import cos, sin
from pathlib import Path
from time import perf_counter

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

from train_quad import NAMES
from .bench_arena import build_arena
from .bench_robot import build_robot
from .bench_path import BENCH_PITCH, CLIPS, FPS, FRAMES, RES, evaluate_landmarks, scene_at
from .geometry import axes, camera_basis, plate_corners, transform
from .mesh import Mesh
from .render import make_material, RED, BLUE, add_light


def _object(name,data=None,parent=None):
    result=bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(result)
    if parent is not None:
        result.parent=parent
    return result


def _link(builder,root,colors,gain):
    mesh=bpy.data.meshes.new('Competition assembly')
    mesh.from_pydata(builder.vertices,[],builder.faces)
    keys=sorted(set(builder.materials))
    for name in keys:
        mat=make_material(name)
        if name in colors:
            shader=mat.node_tree.nodes['Radiance']
            shader.inputs[0].default_value=(*colors[name],1.)
            shader.inputs[1].default_value=gain
        mesh.materials.append(mat)
    indexes={k:i for i,k in enumerate(keys)}
    mesh.polygons.foreach_set('material_index',np.array([indexes[k] for k in builder.materials],np.int32))
    mesh.update()
    return _object('RM27 / '+root.name,mesh,root)


def _assembly(model,gain):
    blue=NAMES[model.cls].startswith('blue_')
    colors=BLUE if blue else RED
    root=build_robot(blue) if model.cls<8 else _object(model.tag)
    root.name=model.tag+' / '+NAMES[model.cls]
    carrier=root
    modules=Mesh()
    if model.cls>=8:
        if model.cls%2:
            fixed=Mesh()
            fixed.outpost(supports=False)
            _link(fixed,root,colors,gain)
            carrier=_object('Middle rotor',parent=root)
            modules.outpost_mounts()
        else:
            modules.base()
    for p in model.panels:
        modules.module(model.cls,p,pitch=BENCH_PITCH)
    _link(modules,carrier,colors,gain)
    return root,carrier


def _key(obj,key,i):
    obj.keyframe_insert(data_path=key,frame=i+1)


def _animate(k,cam,parts):
    last=None
    for i in range(FRAMES):
        state=scene_at(k,i)
        eye,look,roll,_,lens=state.camera_spec()
        camera_to_world=np.eye(4)
        camera_to_world[:3,:3]=camera_basis(eye,look,roll).T
        camera_to_world[:3,3]=eye
        cam.matrix_world=Matrix(camera_to_world.tolist())
        cam.data.lens=lens
        _key(cam,'location',i)
        _key(cam,'rotation_euler',i)
        for j,m in enumerate(state.instances):
            root,carrier=parts[j]
            root.location=m.position
            root.rotation_euler.z=m.yaw
            _key(root,'location',i)
            _key(root,'rotation_euler',i)
            if carrier!=root:
                carrier.rotation_euler.z=m.spin
                _key(carrier,'rotation_euler',i)
            if m.cls>=8:
                continue
            # Integrate body-frame translation and rotation at each of the four wheel hubs.
            old=last.instances[j] if last else m
            dx,dy,_=np.subtract(m.position,old.position)
            a=(m.yaw+old.yaw)/2
            da=m.yaw-old.yaw
            for wheel in root.children:
                if 'wheel_side' not in wheel:
                    continue
                side=wheel['wheel_side']
                vx=dx*cos(a)+dy*sin(a)-da*wheel.location.y
                vy=dy*cos(a)-dx*sin(a)+da*wheel.location.x
                hand=side*(1 if wheel.location.y<0 else -1)
                wheel.rotation_euler.x-=side*(vy+hand*vx)/.082
                _key(wheel,'rotation_euler',i)
        last=state


def _setup(k,samples,device,denoise):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.name='RM27 / '+CLIPS[k]
    scene.unit_settings.system='METRIC'
    scene.frame_start,scene.frame_end=1,FRAMES
    scene.render.fps=FPS
    scene.render.engine='CYCLES'
    scene.render.use_persistent_data=True
    scene.render.resolution_x,scene.render.resolution_y=RES
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.compression=15
    # Preserve highlights without clipping the LEDs to the display's white point.
    scene.render.image_settings.color_depth='16'
    scene.render.use_motion_blur=True
    scene.render.motion_blur_shutter=.045
    scene.view_settings.view_transform='Raw'
    scene.view_settings.exposure=-4.
    scene.render.dither_intensity=0.
    scene.cycles.samples=samples
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.use_denoising=denoise
    scene.cycles.max_bounces=2
    scene.cycles.diffuse_bounces=1
    scene.cycles.glossy_bounces=1
    scene.cycles.seed=2027+k
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type=device
    devices=prefs.get_devices_for_type(device)
    for d in devices:
        d.use=d.type==device and '6000D' in d.name
    enabled=[d.name for d in devices if d.use]
    if not enabled:
        raise RuntimeError(f'No enabled RTX 6000D for {device}')
    scene.cycles.device='GPU'
    if denoise and device=='OPTIX':
        scene.cycles.denoiser='OPTIX'
    state=scene_at(k,0)
    scene.world=bpy.data.worlds.new('Overhead diffusers')
    scene.world.use_nodes=True
    sky=scene.world.node_tree.nodes['Background']
    sky.inputs['Color'].default_value=(.40,.46,.55,1.)
    sky.inputs['Strength'].default_value=.74*state.lamp
    for n,loc,energy,size,target in [
            ('Softbox L',(-2.9,.4,4.2),630,3.8,(0,3,0)),
            ('Softbox R',(2.6,5.,5.8),760,4.0,(0,4,.4)),
            ('Far bank',(-1.5,9.4,4.3),550,3.5,(0,8.2,.4))]:
        light=add_light(scene,n,'AREA',state.lamp*energy,loc,size)
        light.rotation_euler=(Vector(target)-light.location).to_track_quat('-Z','Y').to_euler()
    if k==7:
        light=add_light(scene,'Backlight','AREA',1120.,(0.,7.5,2.85),2.)
        light.rotation_euler=(Vector((0.,4.6,.5))-light.location).to_track_quat('-Z','Y').to_euler()
    build_arena()
    data=bpy.data.cameras.new('Camera intrinsics')
    data.sensor_fit='HORIZONTAL'
    data.sensor_width=36
    data.clip_start=.04
    data.clip_end=100
    cam=scene.camera=_object('Virtual camera',data)
    parts=[_assembly(m,state.gain) for m in state.instances]
    _animate(k,cam,parts)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    return scene,parts,enabled


def _measure(scene,parts,state):
    """Sample the actual evaluated geometry. Raw frames are always rendered without marks."""
    dg=bpy.context.evaluated_depsgraph_get()
    cam=scene.camera.evaluated_get(dg)
    eye=cam.matrix_world.translation
    to_cv=Matrix.Diagonal(Vector((1.,-1.,-1.)))@cam.matrix_world.to_3x3().transposed()
    f=cam.data.lens*RES[0]/cam.data.sensor_width
    if abs(f-state.focal_px)>.001:
        raise ValueError('camera lens mismatch')
    objects=[]
    for m,(_,moving) in zip(state.instances,parts,strict=True):
        matrix=moving.evaluated_get(dg).matrix_world.copy()
        for j,p in enumerate(m.panels):
            unit,local_center=axes(p)
            center=matrix@Vector(local_center)
            normal=matrix.to_3x3()@Vector(unit[2])
            dist=(eye-center).length
            incidence=normal.dot((eye-center).normalized())
            q=[]
            for v in plate_corners(p,pitch=BENCH_PITCH):
                uv=world_to_camera_view(scene,cam,matrix@Vector(v))
                q.append([uv.x*RES[0]-.5,(1-uv.y)*RES[1]-.5])
            projected,analytic_center,analytic_normal=evaluate_landmarks(state,m,p)
            err=float(np.max(np.abs(projected-q)))
            if (err>.004 or np.linalg.norm(analytic_center-np.asarray(center))>5e-6
                    or np.linalg.norm(analytic_normal-np.asarray(normal))>5e-6):
                raise ValueError(f'Blender/analytic geometry mismatch {m.tag} {j} {err}')
            inside=bool(np.all(np.asarray(q)>=0) and np.all(np.asarray(q)<np.asarray(RES)-1))
            # Sample both interior and edges. Stop short of the front plane so that
            # a ray striking the luminous surface itself does not count as occlusion.
            vis=0
            if incidence>0:
                grid=[[x*BENCH_PITCH,y*BENCH_PITCH,.0001]
                      for x in np.linspace(-8.5,8.5,7) for y in np.linspace(-7.5,7.5,7)]
                for v in transform(p,grid):
                    ray=matrix@Vector(v)-eye
                    hit=scene.ray_cast(dg,eye,ray.normalized(),distance=ray.length-.0005)[0]
                    vis+=int(not hit)
            fraction=vis/49.
            reason=('backface' if incidence<=0 else 'clipped' if not inside else
                    'occluded' if fraction<.80 else 'grazing' if incidence<.30 else 'eligible')
            objects.append(dict(id=f'{m.tag}.{j}',cls=m.cls,q=q,
                                range_m=dist,center_world=list(center),normal_camera=list(to_cv@normal),
                                incidence=incidence,visible_fraction=fraction,eligible=reason=='eligible',
                                status=reason,projection_delta_px=err))
    return dict(section=state.section,source=f'scene_{state.section:02d}',source_s=state.time_s,
                camera=dict(kind='simulation',focal_px=f,center_px=[959.5,539.5],
                            eye_world=list(eye),cv_from_world=[list(v) for v in to_cv],
                            pitch_m=BENCH_PITCH,distortion=[0.]*5),
                objects=objects)


def acquire(k,a):
    out=a.out/f'{k+1:02d}'
    out.mkdir(parents=True,exist_ok=True)
    scene,parts,enabled=_setup(k,a.samples,a.device,a.denoise)
    if a.save_blend:
        scene.render.filepath='//camera/'
        path=out/'scene.blend'
        if not path.exists():
            bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()),compress=True)
    frames=a.frames if a.frames is not None else range(FRAMES)
    start=perf_counter()
    for i in frames:
        file=out/f'{i:04d}.png'
        meta=file.with_suffix('.json')
        if a.resume and meta.exists() and file.exists():
            prev=json.loads(meta.read_text())
            if (prev['render']['samples']==a.samples and prev['render']['denoise']==a.denoise
                    and prev['sha256']==sha256(file.read_bytes()).hexdigest()):
                continue
            raise ValueError(f'stale render {file}')
        if file.exists() or meta.exists():
            raise FileExistsError(file)
        scene.frame_set(i+1)
        bpy.context.view_layer.update()
        state=scene_at(k,i)
        row=_measure(scene,parts,state)
        row.update(frame=i,render=dict(engine='CYCLES',blender=bpy.app.version_string,
                   device=a.device,gpus=enabled,samples=a.samples,denoise=a.denoise,
                   shutter_s=scene.render.motion_blur_shutter/FPS,lamp=state.lamp,gain=state.gain,
                   raw='linear16',white=16.))
        scene.render.filepath=str(file.resolve())
        bpy.ops.render.render(write_still=True)
        row['sha256']=sha256(file.read_bytes()).hexdigest()
        meta.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        if i%15==0 or i==frames[-1] or a.frames:
            print('ACQUIRED',k+1,i,len(row['objects']),sum(o['eligible'] for o in row['objects']),
                  round(perf_counter()-start,2),enabled,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['CUDA','OPTIX'],default='OPTIX')
    p.add_argument('--sections',type=int,nargs='+',choices=range(1,len(CLIPS)+1),default=range(1,len(CLIPS)+1))
    p.add_argument('--frames',type=int,nargs='+')
    p.add_argument('--samples',type=int,default=16)
    p.add_argument('--denoise',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--save-blend',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.samples<=0 or (a.frames and not all(0<=i<FRAMES for i in a.frames)):
        p.error('invalid samples/frames')
    for k in a.sections:
        acquire(k-1,a)


if __name__=='__main__':
    main()
