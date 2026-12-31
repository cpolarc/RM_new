"""Re-run the adapted native code on held-out footage. Logs can be replayed without inference."""
import argparse
from itertools import repeat
import json
from pathlib import Path

import cv2 as cv
from .board2027 import SensorReview,camera_2027,infer
from .debug import checked_bridge,common_args,record
from .source import samples,signature,verify_vehicle
from .vehicle import MODEL_SHA256


def ingest(args):
    if args.split=='test' and args.vehicles is None:
        raise ValueError('use the car detector cache for test playback')
    cars=repeat(None,1920)
    if args.vehicles:
        cars=map(json.loads,args.vehicles.read_text().splitlines())
    scales=json.loads(args.scale.read_text())
    review=SensorReview()
    sources=samples(args.data,args.videos,args.split)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with checked_bridge(args) as native,args.out.open('x',encoding='utf-8') as f:
        for i,((section,src,pts,image),row) in enumerate(zip(sources,cars,strict=True)):
            if row is not None:
                if row['vehicle_model']!=MODEL_SHA256:
                    raise ValueError('wrong car detector')
                verify_vehicle(row,image,src['id'],pts)
            else:
                row=dict(vehicles=[],car_ms=None,pixels=signature(image),source=src['id'],source_s=pts)
            meta=dict(row,section=section,time_s=i/30)
            answer=infer(native,review,image,meta,camera_2027(src['source'],scales))
            print(json.dumps(answer,ensure_ascii=False,allow_nan=False),file=f)
            if (i+1)%240==0:
                f.flush()
                print(section,src['id'],i+1,flush=True)


def replay(args):
    def frames():
        with args.log.open() as f:
            for (section,src,pts,im),line in zip(samples(args.data,args.videos,args.split),f,strict=True):
                row=json.loads(line)
                verify_vehicle(row,im,src['id'],pts,allow_missing_car=args.split=='val')
                if row['section']!=section:
                    raise ValueError('wrong clip')
                yield im,row
    record(frames(),args.out,30,8,240)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos',type=Path,default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--split',choices=['test','val'],default='test')
    commands=p.add_subparsers(dest='command',required=True)
    run=commands.add_parser('run')
    common_args(run)
    run.add_argument('--vehicles',type=Path)
    run.add_argument('--scale',type=Path,required=True)
    play=commands.add_parser('record')
    play.add_argument('--log',type=Path,required=True)
    play.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cv.setNumThreads(1)
    if args.command=='run':
        ingest(args)
    else:
        replay(args)


if __name__=='__main__':
    main()
