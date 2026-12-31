import csv
import json

import numpy as np
import pytest

from integration import scale


def test_sheared_panel_uses_opposite_edges_and_largest_singular_value():
    # Opposite edges differ. Their averages per metre are (300,100) and (100,300).
    points = np.array([[101, 99], [129.6, 111.2], [140.6, 136.2], [108, 128]])
    assert scale.panel_px_per_m(points) == pytest.approx(400.)


def _index(data, rows):
    with (data / 'index.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['kind', 'split', 'label', 'source'])
        writer.writerows(rows)


def _panel(px_per_m):
    xy = np.array([[0, 0], [.102, 0], [.102, .090], [0, .090]])
    normalized = (xy * px_per_m + [200, 100]) / [1920, 1080]
    return '0 ' + ' '.join(map(str, normalized.ravel()))


def test_cli_uses_real_train_and_one_vote_per_clip(tmp_path):
    (tmp_path / 'labels/train').mkdir(parents=True)
    # These rows have no corresponding files and must never be opened.
    rows = [('real', 'test', 'labels/test/no.txt', ''),
            ('real', 'val', 'labels/val/no.txt', ''),
            ('sim', 'train', 'labels/train/no.txt', '')]
    clips = [
        ('焦距15mm、距离≈5m、平视/1.mp4', [[200, 1000], [250], [500]]),
        ('焦距24mm、距离≈2m、俯拍/1.mp4', [[300]] * 4),
        ('焦距24mm、距离≈2m、俯拍/2.mp4', [[900]]),
        ('焦距24mm、距离≈3m、平视/1.mp4', [[500]]),
    ]
    for source, frames in clips:
        for panels in frames:
            label = f'labels/train/{len(rows)}.txt'
            (tmp_path / label).write_text('\n'.join(map(_panel, panels)), encoding='utf-8')
            rows.append(('real', 'train', label, source))
    _index(tmp_path, rows)
    output = tmp_path / 'out/scale.json'
    scale.main(['--data', str(tmp_path), '--out', str(output)])
    text = output.read_text(encoding='utf-8')
    result = json.loads(text)
    assert str(tmp_path) not in text
    assert result['n_train_clips'] == 4
    assert result['n_train_frames'] == 9
    # 15 mm clip median(600,250,500) * 5. 24 mm median(600,1800,1500).
    assert result['focal_px'] == pytest.approx({'15': 2500., '24': 1500.})
    assert '标定' in result['note']


@pytest.mark.parametrize('label', ['labels/val/a.txt', 'labels/train/../test/b.txt'])
def test_train_metadata_cannot_redirect_to_other_splits(tmp_path, label):
    _index(tmp_path, [('real', 'train', label, '焦距15mm、距离≈5m、平视/1.mp4')])
    with pytest.raises(ValueError, match='labels/train'):
        scale.estimate(tmp_path)


@pytest.mark.parametrize('text', ['', '0 0.1 0.2', '0 nan 0 0 0 1 1 0 1'])
def test_invalid_train_label_is_not_silently_ignored(tmp_path, text):
    (tmp_path / 'labels/train').mkdir(parents=True)
    label = 'labels/train/a.txt'
    (tmp_path / label).write_text(text, encoding='utf-8')
    _index(tmp_path, [('real', 'train', label, '焦距15mm、距离≈5m、平视/1.mp4')])
    with pytest.raises(ValueError, match='a.txt'):
        scale.estimate(tmp_path)
