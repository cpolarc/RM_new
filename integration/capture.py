"""Convert a Blender acquisition to a frozen sensor stream, then infer without labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from sim.bench_path import BENCH_PITCH,CLIPS,FRAMES,FPS
from .board2027 import SensorReview,infer
from .debug import checked_bridge
from .source import signature,verify_vehicle
from .vehicle import VehicleDetector,MODEL_SHA256


def frame_ids(root,partial=False):
    ids=sorted((int(path.parent.name),int(path.stem))
               for path in root.glob('[0-9][0-9]/[0-9][0-9][0-9][0-9].png'))
    expected=[(k+1,i) for k in range(len(CLIPS)) for i in range(FRAMES)]
    if not ids or (not partial and ids!=expected) or not set(ids).issubset(expected):
        raise ValueError('incomplete or unexpected camera stream')
    for k,i in ids:
        if not (root/f'{k:02d}/{i:04d}.json').exists():
            raise ValueError('unpaired acquisition')
        yield k,i


def optics(bgr):
    """Spatially uniform highlight spread and sensor softness before compression.

    The same response is applied in every channel. No labels, distances, color
    classes, bright region crops, or object masks are supplied to this operation.
    """
    hot=cv.subtract(bgr,(182,182,182,0))
    tight=cv.GaussianBlur(hot,(7,7),1.05)
    wide=cv.GaussianBlur(hot,(21,21),3.35)
    glow=cv.addWeighted(tight,3.,wide,2.,0)
    soft=cv.GaussianBlur(bgr,(5,5),.62)
    return cv.addWeighted(soft,.96,glow,1.,4.)


def develop_linear(raw, *, optics=True):
    """16-bit scene-linear radiance, 16 radiance units full scale, one fixed exposure.

    Disabling optics bypasses only the spatial point spread. Exposure, sRGB
    response and black level are the same in both modes.
    """
    if raw.dtype!=np.uint16 or raw.ndim!=3 or raw.shape[2]!=3:
        raise ValueError('expected 16-bit three-channel linear radiance')
    if optics:
        core=cv.GaussianBlur(raw,(5,5),.63)
        halo=cv.GaussianBlur(raw,(11,11),1.52)
        wide=cv.resize(raw,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
        wide=cv.resize(cv.GaussianBlur(wide,(7,7),1.12),raw.shape[1::-1])
        accum=cv.addWeighted(core,.78,halo,.15,0)
        raw=cv.addWeighted(accum,1.,wide,.07,0)
    v=np.minimum(np.arange(65536,dtype=np.float32)*16/65535*.375,1.)
    srgb=np.where(v<=.0031308,v*12.92,1.055*v**(1./2.4)-.055)
    lut=np.rint(srgb*251+4).astype(np.uint8)
    return lut[raw]


def observation_camera(camera):
    r=np.asarray(camera['cv_from_world'])
    f=camera['focal_px']
    if (camera['kind']!='simulation' or not 0<f<1e5 or camera['center_px']!=[959.5,539.5]
            or camera['distortion']!=[0]*5 or camera['pitch_m']!=BENCH_PITCH
            or r.shape!=(3,3) or not np.allclose(r@r.T,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(r),1.)):
        raise ValueError('unexpected virtual camera')
    return dict(kind='simulation',focal_px=f,up_camera=r[:,2].tolist(),pitch_m=BENCH_PITCH)


def capture_car(detector,image,k,i,backend):
    start=perf_counter()
    cars=detector(image)
    return dict(section=k,frame=i,source=f'scene_{k:02d}',source_s=i/FPS,vehicles=cars,
                car_ms=(perf_counter()-start)*1000,pixels=signature(image),
                vehicle_model=MODEL_SHA256,vehicle_backend=backend)


def _unpack(path):
    image=cv.imread(str(path))
    if image is None or image.shape!=(1080,1920,3):
        raise ValueError(f'invalid camera image {path}')
    return image


def prepare(args):
    root=args.stream
    (root/'frames').mkdir(parents=True,exist_ok=True)
    with (root/'sensor.jsonl').open('x') as sensor,(root/'truth.jsonl').open('x') as truth:
        for k,i in frame_ids(args.raw,args.partial):
            path=args.raw/f'{k:02d}/{i:04d}.png'
            gt=json.loads(path.with_suffix('.json').read_text())
            if (gt['section']!=k or gt['frame']!=i or abs(gt['source_s']-i/FPS)>1.e-8 or
                    sha256(path.read_bytes()).hexdigest()!=gt['sha256']):
                raise ValueError(f'wrong camera timing or hash {path}')
            camera=observation_camera(gt['camera'])
            target=root/f'frames/{k:02d}_{i:04d}.jpg'
            if target.exists():
                raise FileExistsError(target)
            if gt['render'].get('raw')=='linear16':
                original=cv.imread(str(path),cv.IMREAD_UNCHANGED)
                im=develop_linear(original,optics=not args.no_optics)
            else:
                original=_unpack(path)
                im=original if args.no_optics else optics(original)
            if not cv.imwrite(str(target),im,[cv.IMWRITE_JPEG_QUALITY,97,
                    cv.IMWRITE_JPEG_SAMPLING_FACTOR,cv.IMWRITE_JPEG_SAMPLING_FACTOR_444]):
                raise OSError(target)
            observation=dict(section=k,frame=i,camera=camera,pixels=signature(_unpack(target)),
                             file=target.name,encoded_sha256=sha256(target.read_bytes()).hexdigest(),
                             optics=not args.no_optics)
            print(json.dumps(observation,allow_nan=False),file=sensor)
            print(json.dumps(gt,allow_nan=False),file=truth)
            if i%60==0 or args.partial:
                print('prepared',k,i,flush=True)


def images(stream):
    """The inference paths read only sensor.jsonl, images, and optional car detections."""
    with (stream/'sensor.jsonl').open() as f:
        for line in f:
            observation=json.loads(line)
            k,i=observation['section'],observation['frame']
            name=f'{k:02d}_{i:04d}.jpg'
            if observation['file']!=name:
                raise ValueError('camera index mismatch')
            path=stream/'frames'/name
            image=_unpack(path)
            if (observation['encoded_sha256']!=sha256(path.read_bytes()).hexdigest()
                    or signature(image)!=observation['pixels']):
                raise ValueError(f'camera pixels differ {name}')
            yield image,observation


def cars(args):
    detector=VehicleDetector(args.vehicle,threads=args.threads,cuda=args.cuda)
    detector(np.zeros((1080,1920,3),np.uint8))  # Exclude startup from observed frame timings.
    with (args.stream/'cars.jsonl').open('x') as f:
        for image,meta in images(args.stream):
            k,i=meta['section'],meta['frame']
            car=capture_car(detector,image,k,i,'cuda' if args.cuda else 'cpu')
            print(json.dumps(car,allow_nan=False),file=f)
            if i%60==0:
                print('vehicle',k,i,round(car['car_ms'],1),'ms',flush=True)


def detect(args):
    review=SensorReview()
    with checked_bridge(args) as native, (args.stream/'cars.jsonl').open() as cache, args.out.open('x') as f:
        native.observe(np.zeros((1080,1920,3),np.uint8),[])
        for (im,obs),line in zip(images(args.stream),cache,strict=True):
            k,i=obs['section'],obs['frame']
            row=json.loads(line)
            verify_vehicle(row,im,f'scene_{k:02d}',i/FPS)
            if row['vehicle_model']!=MODEL_SHA256 or row['section']!=k or row['frame']!=i:
                raise ValueError('wrong car detector or time index')
            row.update(time_s=((k-1)*FRAMES+i)/FPS,backend='cuda' if args.cuda else 'cpu')
            result=infer(native,review,im,row,obs['camera'])
            print(json.dumps(result,allow_nan=False),file=f)
            if i%60==0:
                print('observed',k,i,len(result['predictions']),round(result['inference_ms'],1),'ms',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--cuda',action=argparse.BooleanOptionalAction,default=True)
    command=p.add_subparsers(dest='action',required=True)
    a=command.add_parser('prepare')
    a.add_argument('--raw',type=Path,required=True)
    a.add_argument('--partial',action='store_true')
    a.add_argument('--no-optics',action='store_true')
    a=command.add_parser('cars')
    a.add_argument('--vehicle',type=Path,required=True)
    a=command.add_parser('detect')
    a.add_argument('--lib',type=Path,required=True)
    a.add_argument('--model',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cv.setNumThreads(args.threads)
    dict(prepare=prepare,cars=cars,detect=detect)[args.action](args)


if __name__=='__main__':
    main()
