"""The independent LED matcher is checked against PDF photos and real clips."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dataset_tools.icon import score_icon

ROOT = Path(__file__).resolve().parents[1]


def test_template_integrity():
    data = json.loads((ROOT / 'dataset_tools/led_templates.json').read_text())
    for k, count in zip(('1', '3', '4', '7', 'base', 'outpost'), (44, 54, 60, 51, 72, 58)):
        rows = data['glyph_rows'][k]
        assert len(rows) == 16 and all(len(row) == 18 for row in rows)
        assert sum(row.count('1') for row in rows) == count
        assert all(set(row) <= set('01') for row in rows)


@pytest.mark.parametrize('fig,cls', list(enumerate((0, 1, 2, 3, 8, 9, 4, 5, 6, 7, 10, 11), 3)))
def test_original_manual_photos(fig, cls):
    directory = ROOT / 'tmp/official06'
    details = directory / 'official_led_grid.json'
    if not details.is_file() or not (directory / f'{fig:02}.jpg').is_file():
        pytest.skip('Original PDF photo evidence unavailable')
    evidence = json.loads(details.read_text())
    record = next(row for entry in evidence['templates'].values()
                  for row in entry['photos'] if row['figure'] == fig)
    x, y, dx, dy = record['basis_xy0_dxdy']
    q = np.array([[0, 0], [17, 0], [17, 15], [0, 15]]) * (dx, dy) + (x, y)
    im = cv2.imread(str(directory / f'{fig:02}.jpg'))
    result = score_icon(im, q, cls)
    assert result['predicted'] == cls and result['color_ok']
    assert result['score'] > .7 and result['margin'] > .1


def test_real_crops_and_false_classes():
    folder = ROOT / 'outputs/golden'
    if not (folder / 'manifest.json').is_file():
        pytest.skip('Golden samples unavailable')
    samples = json.loads((folder / 'manifest.json').read_text())
    for row in samples[:4]:
        im = cv2.imread(str(folder / row['file']))
        for obj in row['objects']:
            cls, q = obj['cls'], np.asarray(obj['q'])
            x, y = np.floor(q.min(0)).astype(int) - 3
            x1, y1 = np.ceil(q.max(0)).astype(int) + 4
            result = score_icon(im, q, cls)
            assert result['predicted'] == cls and result['color_ok']
            assert result['score'] > .5 and result['margin'] > .07
            assert json.loads(json.dumps(result)) == result
            cropped = score_icon(im[y:y1, x:x1], q - [x, y], cls)
            assert cropped['predicted'] == cls
            assert abs(cropped['score'] - result['score']) < .01
            wrong_number = score_icon(im, q, cls ^ 1)
            assert wrong_number['predicted'] == cls
            assert wrong_number['margin'] < 0
            wrong_color = score_icon(im, q, cls ^ 4)
            assert wrong_color['predicted'] == cls
            assert not wrong_color['color_ok'] and wrong_color['score'] == 0


def test_invalid_and_unreadable():
    im = np.zeros((40, 44, 3), np.uint8)
    q = np.array([[1, 2], [38, 2], [38, 37], [1, 37]])
    for points in (q, q[::-1], q * 0, q * np.nan):
        result = score_icon(im, points, 0)
        assert not result['color_ok']
        assert result['score'] == 0
        assert result['margin'] == 0
    with pytest.raises(ValueError):
        score_icon(im, q, 12)
