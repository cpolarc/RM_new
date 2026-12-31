"""Two-pass playback of the eight original clips. Cache T-DT's per-frame car proposals."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from train_quad.video_predict import recordings, timepoints
from .vehicle import MODEL_SHA256, VehicleDetector


def signature(bgr):
    return sha256(memoryview(np.ascontiguousarray(bgr))).hexdigest()


def verify_vehicle(row, image, source, pts, *, allow_missing_car=False):
    latency = row["car_ms"]
    skipped = (allow_missing_car and latency is None and row.get("vehicles") == [] and
               row.get("vehicle_panels", []) == [] and "vehicle_model" not in row and
               "vehicle_backend" not in row)
    timed = type(latency) in (int, float) and math.isfinite(latency) and latency >= 0
    if (row["source"] != source or abs(row["source_s"] - pts) > 1e-6 or
            not math.isfinite(row["source_s"]) or row["pixels"] != signature(image)
            or not (skipped or timed)):
        raise ValueError("vehicle cache does not match this input frame")


def samples(data, videos, split="test", seconds=8.):
    sources = recordings(data, videos, split)
    for section, src in enumerate(sources, 1):
        cap = cv.VideoCapture(str(src["path"]), cv.CAP_AVFOUNDATION)
        try:
            if not cap.isOpened() or not cap.set(cv.CAP_PROP_POS_MSEC, 2100):
                raise OSError(src["path"])
            fps = cap.get(cv.CAP_PROP_FPS)
            pts = -1.
            for time_s in timepoints(2.1, seconds, 30):
                while pts < time_s - .45/fps:
                    if not cap.grab():
                        raise OSError("short recording")
                    pts = cap.get(cv.CAP_PROP_POS_MSEC)/1000
                ok, frame = cap.retrieve()
                if not ok or abs(pts - time_s) > .04:
                    raise OSError("input time mismatch")
                yield section, src, pts, cv.resize(frame, (1920,1080), interpolation=cv.INTER_AREA)
        finally:
            cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vehicle', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos', type=Path, default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    cv.setNumThreads(1)
    model = VehicleDetector(a.vehicle, threads=a.threads)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open('x', encoding='utf8') as f:
        for i, (_,src,pts,image) in enumerate(samples(a.data, a.videos),1):
            t = perf_counter()
            cars = model(image)
            row = dict(source=src['id'], source_s=pts, car_ms=(perf_counter()-t)*1000,
                       vehicles=cars, pixels=signature(image), vehicle_model=MODEL_SHA256)
            print(json.dumps(row, allow_nan=False), file=f)
            if i%120==0:
                f.flush()
                print(src['id'], i, 'of 1920 frames', flush=True)


if __name__ == '__main__':
    main()
