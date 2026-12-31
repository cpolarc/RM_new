"""Record the two offline interfaces and board estimates on original source pixels."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import cv2 as cv
import numpy as np

from train_quad.predict import check
from .hud import display
from .native import Bridge
from .scale import PANEL_M, REFERENCE_PX
from .source import samples, verify_vehicle
from .vehicle import MODEL_SHA256


def camera_for(source, scales):
    match = re.match(r'焦距(15|24)mm、距离≈([235])m(?:、|/|$)', source)
    if (not match or tuple(scales['reference_px']) != REFERENCE_PX
            or tuple(scales['panel_m']) != PANEL_M):
        raise ValueError('unexpected source or board scale')
    lens, nominal = match.groups()
    focal = scales['focal_px'][lens]
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('invalid pixel scale')
    return dict(kind='estimated', focal_px=focal, lens_mm=int(lens), nominal_m=int(nominal))


def pair_vehicles(vehicles, panels):
    """Containment diagnostic only. It does not suppress any board estimates."""
    centers = [np.array(panel['points']).mean(0) for panel in panels]
    result = []
    for vehicle in vehicles:
        l, t, r, b = vehicle['box']
        result.append([i for i, (x, y) in enumerate(centers) if l <= x < r and t <= y < b])
    return result


def enrich(native, row, camera):
    start = perf_counter()
    views = [native.panel_view(fyt['landmarks'], camera['focal_px']) for fyt in row['fyt']]
    return dict(row, camera=camera, pose=views, pose_ms=(perf_counter()-start)*1000,
                vehicle_panels=pair_vehicles(row['vehicles'],row['tdt']), fire_command=None)


def checked_bridge(a):
    settings = json.loads(a.model.with_name('release.json').read_text())['model']
    check(a.model, settings['sha256'])
    if settings['threshold'] != .25:
        raise ValueError('expected the frozen threshold 0.25')
    return Bridge(a.lib, a.model, threads=a.threads, cuda=getattr(a,'cuda',False))


def observations(native, data, videos, cache, scales):
    with cache.open(encoding='utf8') as rows:
        for (section, src, pts, image), line in zip(samples(data,videos),rows,strict=True):
            car_row = json.loads(line)
            if car_row['vehicle_model'] != MODEL_SHA256:
                raise ValueError('unexpected car detector model')
            verify_vehicle(car_row, image, src['id'], pts)
            row = dict(native(image), **car_row, section=section)
            yield image, enrich(native, row, camera_for(src['source'], scales))


def record(stream, output, fps, sections, length):
    """Capture the actual OpenCV debug output with one record per displayed frame."""
    if output.suffix.lower()!='.mp4' or min(fps,sections,length)<=0:
        raise ValueError('invalid file, rate or duration')
    log = output.with_suffix('.jsonl')
    stills = [output.parent/f'check_{i+1:02d}.jpg' for i in range(sections)]
    for path in [output,log,*stills]:
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(exist_ok=True,parents=True)
    writer = cv.VideoWriter(str(output),cv.CAP_AVFOUNDATION,cv.VideoWriter_fourcc(*'avc1'),
                            fps,REFERENCE_PX,True)
    if not writer.isOpened():
        raise OSError('AVFoundation H.264 writer unavailable')
    n = 0
    start = perf_counter()
    try:
        with log.open('x',encoding='utf8') as f:
            for image,row in stream:
                if (image.shape!=(1080,1920,3) or image.dtype!=np.uint8
                        or row['section']!=n//length+1 or n>=sections*length):
                    raise ValueError('recording dimensions or order changed')
                row['time_s'] = n/fps
                view = display(image,row)
                writer.write(view)
                if n%length==0 and not cv.imwrite(str(stills[n//length]),view,[cv.IMWRITE_JPEG_QUALITY,95]):
                    raise OSError('still capture failed')
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
                n += 1
                if n%length==0:
                    f.flush()
                    print(row['section'],row['source'],n,round(perf_counter()-start,1),'s',flush=True)
        if n!=sections*length:
            raise ValueError('incomplete input stream')
    finally:
        writer.release()
    print('Recorded',output, n, 'frames',flush=True)


def common_args(parser):
    parser.add_argument('--lib',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path('model/armor.onnx'))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--out',type=Path,required=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    common_args(p)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos',type=Path,default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--scale',type=Path,required=True)
    p.add_argument('--vehicles',type=Path,required=True)
    a=p.parse_args()
    scales=json.loads(a.scale.read_text())
    with a.vehicles.open(encoding='utf8') as f:
        if sum(1 for line in f)!=1920:
            p.error('wait for all 1920 vehicle records before recording')
    cv.setNumThreads(1)
    with checked_bridge(a) as native:
        stream=observations(native,a.data,a.videos,a.vehicles,scales)
        record(stream,a.out,30,8,240)


if __name__=='__main__':
    main()
