"""Estimate a 1080p display scale from nominal distances of real training clips."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


REFERENCE_PX = (1920, 1080)
PANEL_M = (.102, .090)


def panel_px_per_m(corners_px):
    """Largest local scale of a TL, TR, BR, BL panel in reference pixels."""
    tl, tr, br, bl = np.asarray(corners_px, dtype=np.float64)
    h = ((tr - tl) + (br - bl)) * .5 / PANEL_M[0]
    v = ((br - tr) + (bl - tl)) * .5 / PANEL_M[1]
    return float(np.linalg.svd(np.stack((h, v)), compute_uv=False)[0])


def _frame_scales(label):
    scales = []
    for line in label.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            _, *coords = line.split()
            q = np.asarray(coords, dtype=np.float64).reshape(4, 2)
            if not ((0 <= q) & (q <= 1)).all():
                raise ValueError
            scales.append(panel_px_per_m(q * REFERENCE_PX))
        except ValueError as exc:
            raise ValueError(f'Invalid corners in {label.name}') from exc
    if not scales or min(scales) <= 0:
        raise ValueError(f'Missing or degenerate panel in {label.name}')
    return scales


def estimate(data):
    data = Path(data).resolve()
    clips = defaultdict(list)
    n_panels = 0
    with (data / 'index.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['kind'] != 'real' or row['split'] != 'train':
                continue
            relative = Path(row['label'])
            label = data / relative
            if (relative.parent != Path('labels/train') or relative.suffix != '.txt'
                    or label.resolve() != label):
                raise ValueError('Expected a direct label under labels/train')
            scales = _frame_scales(label)
            clips[row['source']].append(median(scales))
            n_panels += len(scales)

    # Nominal distance is constant within a clip, so it commutes with both medians.
    by_lens = {'15': [], '24': []}
    for source, frames in clips.items():
        match = re.match(r'焦距(15|24)mm、距离≈([235])m(?:、|/|$)', source)
        if not match:
            raise ValueError(f'Unknown focal length or nominal distance in {source}')
        lens, distance = match.groups()
        by_lens[lens].append(median(frames) * int(distance))
    if not all(by_lens.values()):
        raise ValueError('Expected real train clips for both 15 mm and 24 mm')
    return {
        'focal_px': {lens: median(values) for lens, values in by_lens.items()},
        'n_train_clips': len(clips),
        'n_train_frames': sum(map(len, clips.values())),
        'n_train_panels': n_panels,
        'clips_by_focal_mm': {lens: len(values) for lens, values in by_lens.items()},
        'reference_px': REFERENCE_PX,
        'panel_m': PANEL_M,
        'note': '按实拍训练素材标称距离估算，帧内、源片内及同焦距各源片间依次取中位数。'
                '仅供 1920×1080 实拍展示，未经相机标定，板距为粗估值。',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    result = estimate(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                        encoding='utf-8')


if __name__ == '__main__':
    main()
