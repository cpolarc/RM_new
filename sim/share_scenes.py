"""Make portable copies of the archived RM27 shots. No rendering or model inference."""
import argparse
from hashlib import sha256
import json
from math import log2
from pathlib import Path

import numpy as np

from .bench_path import CLIPS, FPS, FRAMES, RES

NAMES=(
    'red_1_diagonal','blue_1_turn','red_3_approach','blue_3_strafe',
    'red_4_spin','blue_4_drift','red_7_distance','blue_7_backlight',
    'red_base','blue_base','red_outpost','blue_outpost',
    'crossing','same_team','counter_rotation','low_light',
)


def scene_name(number):
    if not 1<=number<=len(NAMES):
        raise ValueError('expected scene number 1..16')
    return f'{number:02d}_{NAMES[number-1]}.blend'


def _manifest(folder):
    names=[scene_name(k) for k in range(1,len(CLIPS)+1)]
    if set(names)!={path.name for path in folder.glob('*.blend')}:
        raise ValueError('scene collection is incomplete or includes unknown files')
    return ''.join(f'{sha256((folder/name).read_bytes()).hexdigest()}  {name}\n' for name in names)


def verify_manifest(folder):
    if _manifest(folder)!=(folder/'SHA256SUMS').read_text(encoding='utf-8'):
        raise ValueError('scene archive checksum mismatch')


def _inspect(path,k,*,published):
    import bpy
    if 'FINISHED' not in bpy.ops.wm.open_mainfile(filepath=str(path.resolve()),load_ui=True,use_scripts=False):
        raise ValueError(path.name)
    scene=bpy.context.scene
    if bpy.data.texts or bpy.data.libraries or bpy.utils.blend_paths():
        raise ValueError('expected self-contained meshes and procedural materials')
    if (scene.name!='RM27 / '+CLIPS[k-1] or scene.camera is None or scene.frame_start!=1
            or scene.frame_end!=FRAMES or scene.render.fps!=FPS or scene.render.fps_base!=1.
            or (scene.render.resolution_x,scene.render.resolution_y)!=RES):
        raise ValueError('invalid scene identity, camera or timing')
    if published:
        views=[a.spaces.active for a in bpy.data.screens['Layout'].areas if a.type=='VIEW_3D']
        if (not views or any(v.region_3d.view_perspective!='CAMERA' for v in views)
                or scene.frame_current!=1 or not scene.render.filepath.startswith('//')):
            raise ValueError('missing portable camera setup')
    objects=sorted(scene.objects,key=lambda ob:ob.name)
    mesh_hash=sha256()
    motion_hash=sha256()
    for ob in objects:
        mesh_hash.update(ob.name.encode())
        if ob.type=='MESH':
            # Verify positions, polygon connectivity and face material slots.
            for data,name,shape,dtype in [(ob.data.vertices,'co',3,'<f4'),
                    (ob.data.loops,'vertex_index',1,'<i4'),
                    (ob.data.polygons,'loop_start',1,'<i4'),
                    (ob.data.polygons,'material_index',1,'<i4')]:
                buf=np.empty(len(data)*shape,dtype=dtype)
                data.foreach_get(name,buf)
                mesh_hash.update(buf.tobytes())
    for frame in range(1,FRAMES+1):
        scene.frame_set(frame)
        motion_hash.update(np.asarray([obj.matrix_world for obj in objects],dtype='<f4').tobytes())
        motion_hash.update(np.array([scene.camera.data.lens],dtype='<f4').tobytes())
    scene.frame_set(1)
    return dict(file=scene_name(k),objects=len(objects),frames=FRAMES,
                mesh_sha256=mesh_hash.hexdigest(),motion_sha256=motion_hash.hexdigest())


def _prepare(k,target):
    import bpy
    scene=bpy.context.scene
    # Keep rendered shader graphs unchanged. Solid mode reads viewport colors.
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        emission=m.node_tree.nodes.get('Radiance')
        shader=m.node_tree.nodes.get('Principled BSDF')
        if emission:
            c=np.asarray(emission.inputs[0].default_value[:3])
            m.diffuse_color=(*np.clip(c/max(c.max(),1.e-6),0.,1.),1.)
        elif shader:
            m.diffuse_color=shader.inputs['Base Color'].default_value
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type=='FILE_BROWSER' and space.params:
                    # Shortening this fixed-size field leaves the old directory
                    # after the NUL in a .blend file. Overwrite its bytes first.
                    space.params.directory=b'//'+b'_'*max(0,len(space.params.directory)-2)
                    space.params.directory=b'//'
                if space.type=='VIEW_3D' and screen.name=='Layout':
                    space.region_3d.view_perspective='CAMERA'
                    space.region_3d.view_camera_zoom=12.
                    space.shading.type='SOLID'
                    space.shading.color_type='MATERIAL'
                    space.overlay.show_overlays=False
    scene.render.filepath=f'//renders/{k:02d}/rm27_'
    scene.view_settings.view_transform='Standard'
    scene.view_settings.exposure=log2(.375)
    scene.render.image_settings.color_depth='8'
    scene.cycles.device='CPU'
    scene.cycles.denoiser='OPENIMAGEDENOISE'
    bpy.context.preferences.filepaths.save_version=0
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(target.resolve()),compress=True,
                                                     relative_remap=False):
        raise OSError(target.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('scenes'))
    p.add_argument('--from-raw',type=Path,help='Directory of originals NN/scene.blend')
    p.add_argument('--inspect',action='store_true',help='Reopen and inspect in Blender')
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    folder=a.folder
    if not a.from_raw:
        verify_manifest(folder)
        if not a.inspect:
            print('Verified',len(NAMES),'Blender project files')
            return
    else:
        folder.mkdir(parents=True,exist_ok=True)
        if any(folder.glob('*.blend')) or (folder/'SHA256SUMS').exists():
            p.error('choose a new directory for exported copies')
    report=[]
    for k in range(1,len(CLIPS)+1):
        target=folder/scene_name(k)
        if a.from_raw:
            before=_inspect(a.from_raw/f'{k:02d}/scene.blend',k,published=False)
            _prepare(k,target)
        current=_inspect(target,k,published=True)
        if a.from_raw and current!=before:
            raise ValueError(f'geometry or animation changed for scene {k}')
        print('Verified',current['file'],current['objects'],current['frames'],flush=True)
        report.append(current)
    if a.from_raw:
        (folder/'SHA256SUMS').write_text(_manifest(folder),encoding='utf-8')
        verify_manifest(folder)
    if a.report:
        a.report.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
