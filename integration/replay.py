"""Record current-source pixels and C++ interface readbacks from the eight held-out clips."""
import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from train_quad.predict import check
from train_quad.video_predict import INK, LIME, WHITE, outline, record, words
from .native import Bridge

CYAN = (247, 216, 66)
MUTED = (191, 188, 179)
TILE = 224


def _box(image, rect, width=2):
    x0, y0, x1, y1 = np.rint(rect).astype(int)
    for color, thickness in ((INK, width+2), (CYAN, width)):
        cv.rectangle(image, (x0,y0), (x1,y1), color, thickness, cv.LINE_AA)


def _detail(view, image, x, index, box, corners, tdt, fyt):
    # Both observations use exactly the same crop of this source frame.
    center = (box[:2] + box[2:]) / 2
    wh = box[2:] - box[:2]
    side = min(1080, max(48, round(1.52 * max(wh))))
    origin = np.clip(np.rint(center-side/2).astype(int), 0, [1920-side, 1080-side])
    u, v = origin
    patch = cv.resize(image[v:v+side, u:u+side], (TILE,TILE), interpolation=cv.INTER_CUBIC)
    zoom = TILE/side
    left = patch.copy()
    _box(left, ((box.reshape(2,2)-origin+.5)*zoom-.5).ravel())
    outline(patch, (corners-origin+.5)*zoom-.5, 5)
    cv.rectangle(view, (x,28), (x+2*TILE+21,343), INK, -1)
    view[78:78+TILE, x+8:x+8+TILE] = left
    view[78:78+TILE, x+14+TILE:x+14+2*TILE] = patch
    team, accent = ('RED', (94,100,255)) if tdt['color']==2 else ('BLUE', (255,170,86))
    glyph = '7' if fyt['number']=='sentry' else fyt['number'].upper()
    cv.rectangle(view, (x+10,41), (x+15,64), accent, -1)
    words(view, f"{index}   {team} {glyph}", x+28, 62, .76, WHITE, 2)
    words(view, f"{fyt['confidence']:.1%}", x+363, 62, .75)
    words(view, "T-DT   /   BOX", x+23, 331, .65, CYAN)
    words(view, "CSU FYT   /   QUAD", x+254, 331, .61, LIME)


def overlay(image, payload, section, distance, source_s, split):
    """The left crop comes from yolo::Box, the right from Armor::landmarks()."""
    view = image.copy()
    pairs = list(zip(payload['predictions'], payload['tdt'], payload['fyt'], strict=True))
    pairs.sort(key=lambda pair: pair[1]['box'][0])
    cv.rectangle(view, (30,28), (504,179), INK, -1)
    cv.rectangle(view, (30,28), (35,179), LIME, -1)
    words(view, 'RM 2027   /   YOLO11 QUAD', 55, 70, .88, WHITE, 2)
    words(view, f'{split.upper()}  {section:02d}/08     ~{distance} m     {source_s:05.2f} s', 55, 113, .73, MUTED)
    unit = 'PANEL' if len(pairs) == 1 else 'PANELS'
    words(view, f'SHARED MODEL   /   {len(pairs)} {unit}', 55, 154, .65, WHITE)
    # Mark every panel. Reserve the two insets for the leftmost observations.
    for i, (_,tdt,fyt) in enumerate(pairs):
        box = np.asarray(tdt['box'], dtype=float)
        corners = np.asarray(fyt['landmarks'], dtype=float)[[2,3,5,0]]
        outline(view, corners, 4)
        index = chr(ord('A') + i)
        x = int(np.clip(round((box[0]+box[2])/2), 18, 1901))
        y = int(max(17, round(box[1])-25))
        cv.circle(view, (x,y), 15, INK, -1, cv.LINE_AA)
        words(view, index, x-7, y+7, .60, WHITE, 1)
        if i < 2:
            _detail(view, image, 1420-486*(min(2,len(pairs))-1-i), index, box, corners, tdt, fyt)
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('model/armor.onnx'))
    p.add_argument('--data', type=Path, default=Path('outputs/RM2027_Armor10K'))
    p.add_argument('--videos', type=Path, default=Path.home()/'Downloads/新装甲板视频素材-无声音')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['val','test'], default='test')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--start', type=float, default=2.1)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--threads', type=int, default=4)
    p.set_defaults(limit=8)
    args = p.parse_args()
    if (not math.isfinite(args.start) or args.start < 0 or not math.isfinite(args.seconds)
            or args.fps <= 0 or round(args.seconds*args.fps) < 1 or args.out.suffix.lower() != '.mp4'):
        p.error('expected valid timing and an MP4 output path')
    spec = json.loads(args.model.with_name('release.json').read_text())['model']
    check(args.model, spec['sha256'])
    if spec['threshold'] != .25:
        p.error('this replay protocol requires the frozen threshold 0.25')
    cv.setNumThreads(1)
    with Bridge(args.lib, args.model, threads=args.threads) as run:
        record(args, run, overlay)


if __name__ == '__main__':
    main()
