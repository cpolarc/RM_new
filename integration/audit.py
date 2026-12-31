"""Audit bridge JSONL, MP4 presentation timestamps, and source-recording predictions."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from delivery.video_audit import audit_container, sha, spot_check, validate_rows
from train_quad import NAMES
from train_quad.runtime import Detector
from train_quad.video_predict import recordings


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _coords(value, expected):
    a = np.asarray(value, dtype=object)
    return (a.shape == np.shape(expected) and all(map(_number, a.flat))
            and np.allclose(a.astype(float), expected, atol=.001, rtol=0))


def _validate_pair(pred, tdt, fyt, threshold=.25):
    cls, score = pred['cls'], pred['score']
    if (type(cls) is not int or not 0 <= cls < len(NAMES)
            or not _number(score) or not threshold <= score <= 1):
        raise ValueError('invalid prediction class or score')
    team, number = NAMES[cls].split('_')
    blue = team == 'blue'
    points = np.asarray(pred['q'], dtype=object)
    if points.shape != (4, 2) or not all(map(_number, points.flat)):
        raise ValueError('invalid prediction coordinates')
    q = points.astype(float)
    tl, tr, br, bl = q
    limits = np.concatenate([q.min(0), q.max(0)])
    landmarks = [bl, (bl+tl)/2, tl, tr, (tr+br)/2, br]
    for name, item, color in [('tdt', tdt, 0 if blue else 2), ('fyt', fyt, int(blue))]:
        if type(item['color']) is not int or item['color'] != color:
            raise ValueError(f'{name} color')
        confidence = item['confidence']
        if not _number(confidence) or not threshold <= confidence <= 1 or abs(confidence-score) > 1e-6:
            raise ValueError(f'{name} confidence')
    for key, expected in [('class_label', 0), ('cls', cls)]:
        if type(tdt[key]) is not int or tdt[key] != expected:
            raise ValueError(f'tdt {key}')
    if not _coords(tdt['points'], q) or not _coords(tdt['box'], limits):
        raise ValueError('tdt points or box')
    if fyt['type'] != 'small' or fyt['number'] != ('sentry' if number == '7' else number):
        raise ValueError('fyt type or number')
    if not _coords(fyt['landmarks'], landmarks):
        raise ValueError('fyt landmarks')


def validate_bridge(rows, threshold=.25):
    if not rows:
        raise ValueError('empty log')
    if not _number(threshold) or not .002 <= threshold <= 1:
        raise ValueError('invalid detector threshold')
    times = []
    total = 0
    for index, row in enumerate(rows):
        try:
            if not all(_number(row[k]) for k in ('time_s', 'source_s', 'inference_ms')) or row['inference_ms'] < 0:
                raise ValueError('invalid clock or latency')
            times.append(row['inference_ms'])
            groups = [row[key] for key in ('predictions', 'tdt', 'fyt')]
            if not all(isinstance(group, list) for group in groups):
                raise ValueError('expected arrays')
            for pred, tdt, fyt in zip(*groups, strict=True):
                _validate_pair(pred, tdt, fyt, threshold)
                total += 1
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'JSONL line {index+1}: {exc}') from exc
    p50, p95 = np.percentile(times, [50, 95])
    return dict(bridge=dict(frames=len(rows), tdt=total, fyt=total),
                inference_ms=dict(p50=float(p50), p95=float(p95)))


def check_timeline(path, count, fps):
    """Compare presentation order, independent of H.264 packet decode order."""
    data = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries',
        'stream=codec_name,time_base:packet=pts', '-of', 'json', str(path)]))
    streams = data['streams']
    if len(streams) != 1 or streams[0]['codec_name'] != 'h264':
        raise ValueError('expected a single H.264 video stream')
    tick = float(Fraction(streams[0]['time_base']))
    pts = sorted(int(packet['pts']) for packet in data['packets'])
    if len(pts) != count or len(set(pts)) != count:
        raise ValueError('missing or duplicate presentation timestamps')
    error = float(np.max(np.abs(np.asarray(pts) * tick - np.arange(count) / fps)))
    if error > min(tick/2, .5/fps) + 1e-9:
        raise ValueError('presentation timestamps differ from log clock')
    return error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mp4', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('outputs/RM2027_Armor10K'))
    parser.add_argument('--videos', type=Path, default=Path.home() / 'Downloads/新装甲板视频素材-无声音')
    parser.add_argument('--model', type=Path, default=Path('model/armor.onnx'))
    parser.add_argument('--split', choices=['test', 'val'], default='test')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--start', type=float, default=2.1)
    parser.add_argument('--seconds', type=float, default=8.)
    args = parser.parse_args(argv)
    if not (args.fps > 0 and 0 <= args.start < math.inf and 0 < args.seconds < math.inf):
        parser.error('invalid playback timing')
    cv.setNumThreads(1)
    log = args.mp4.with_suffix('.jsonl')
    rows = [json.loads(line) for line in log.read_text(encoding='utf8').splitlines()]
    model = Detector(args.model)
    report = validate_bridge(rows, threshold=model.threshold)
    sources = recordings(args.data, args.videos, args.split)
    report.update(validate_rows(rows, sources, model.threshold, args.start, args.seconds, args.fps))
    video = audit_container(args.mp4, len(rows), args.fps)
    video['max_pts_error_s'] = check_timeline(args.mp4, len(rows), args.fps)
    report.update(split=args.split, start=args.start, video=video, model_sha256=sha(args.model),
                  log_sha256=sha(log), source_prediction_check=spot_check(model, sources, rows),
                  note='Video identity checks class presence per frame and counts extra classes. '
                       'No exhaustive frame labels. Source inference repeated on each segment start.')
    out = args.mp4.with_suffix('.audit.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(out, report['bridge'], report['inference_ms'],
          {k: v for k, v in report['summary'].items() if not k.endswith('_cases')})


if __name__ == '__main__':
    main()
