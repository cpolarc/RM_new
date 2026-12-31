"""Compare Bridge(image) and Bridge.observe(image, []) on the frozen test split.

Run with --lib, or re-audit saved paired logs with --replay. The operating
point is 0.25. The 0.002 probes exercise local reviews separately and never
enter the operating metrics. No videos, vehicle cache or historical run needed.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from delivery.video_audit import sha
from train_quad import NAMES
from train_quad.data import ArmorSet, label_path
from train_quad.eval_quad import evaluate
from train_quad.rectify import accept
from .audit import _validate_pair
from .bench_metrics import match_frame
from .native import Bridge


CONF, FLOOR, IOU = .25, .002, .50
REVIEW = float(np.float32(.65))  # The C++ comparison uses .65f.
MIN_SCORE, MIN_GAIN, MAX_OFFSET = .50, .10, .16


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _baseline(rows):
    """Validate raw detections and select every frame that can trigger review."""
    selected = set()
    for key, panels in rows.items():
        _require(isinstance(panels, list) and len(panels) <= 8, f'{key}: invalid detector slots')
        last = 1.
        for p in panels:
            q = np.asarray(p['q'])
            _require(type(p['cls']) is int and 0 <= p['cls'] < len(NAMES)
                     and type(p['score']) in (int, float) and FLOOR <= p['score'] <= last
                     and accept(q) and np.all(q >= 0) and np.all(q <= [1919, 1079]),
                     f'{key}: invalid native prediction')
            last = p['score']
            if last < REVIEW:
                selected.add(key)
    return selected


def _verify_slot(result, i, threshold):
    p, box, armor = (result[k][i] for k in ('predictions', 'tdt', 'fyt'))
    _validate_pair(p, box, armor, threshold=threshold)
    q = np.asarray(p['q'], dtype=float)
    marks = np.asarray(armor['landmarks'])
    _require(box['confidence'] == armor['confidence'] == p['score']
             and np.array_equal(box['points'], q)
             and np.array_equal(box['box'], np.r_[q.min(0), q.max(0)])
             and np.array_equal(marks[[2, 3, 5, 0]], q)
             and np.allclose(marks[[1, 4]], (q[[3, 1]] + q[[0, 2]])/2, atol=.0001, rtol=0),
             'adapter score or geometry changed')


def _verify_review(p, obs, review, threshold):
    """Independently check the decision in include/rm27/recheck.hpp."""
    _require(obs['q'] == p['q'], 'moved original corners')
    _require((review is not None) == (p['score'] < REVIEW), 'unexpected or missing review')
    expected = dict(p)
    if review is not None:
        _require(review['initial_cls'] == p['cls'] and review['initial_score'] == p['score'],
                 'incorrect initial detection')
        q = np.asarray(p['q'], np.float32)
        origin = np.clip(np.rint(q.mean(0)) - [480, 270], 0, [960, 540]).astype(int)
        _require(review['origin'] == origin.tolist(), 'incorrect ROI origin')
        candidate = review['proposal']
        adopt = False
        if candidate is not None:
            _baseline({0: [candidate]})
            proposal = np.asarray(candidate['q'], np.float32)
            sides = np.linalg.norm((q - np.roll(q, -1, axis=0)).astype(float), axis=1)
            offset = np.linalg.norm((q - proposal).astype(float), axis=1).sum()
            ratio = offset / (2 * max(.01, min(sides[::2].sum(), sides[1::2].sum())))
            _require(ratio <= MAX_OFFSET and candidate['score'] >= threshold, 'invalid local proposal')
            adopt = bool(candidate['cls'] != p['cls'] and candidate['score'] >= MIN_SCORE
                         and np.float32(candidate['score']) - np.float32(p['score']) >= np.float32(MIN_GAIN)
                         and NAMES[candidate['cls']].split('_')[0] == NAMES[p['cls']].split('_')[0])
            if adopt:
                expected.update(cls=candidate['cls'], score=candidate['score'])
        _require(review['adopted'] is adopt, 'incorrect adoption decision')
    _require(obs == expected, 'prediction inconsistent with review')


def _operating(gt, pred):
    """Same-class, score-ranked one-to-one polygon matches. No truncated AP."""
    fields = ('gt', 'pred', 'tp', 'fp', 'fn', 'precision', 'recall', 'mean_px', 'p95_px', 'pck05', 'pck10')

    def metrics(row, images):
        return dict(images=images, **{key: row[key] for key in fields})

    groups = {name: {} for name in ('all', 'real', 'blender', 'single', 'multiple')}
    counts = dict.fromkeys(NAMES, 0)
    for k, targets in gt.items():
        for name in ('all', 'real' if targets[0]['cls'] < 8 else 'blender',
                     'single' if len(targets) == 1 else 'multiple'):
            groups[name][k] = targets
        for c in {g['cls'] for g in targets}:
            counts[NAMES[c]] += 1
    result = {}
    for name, truth in groups.items():
        data = evaluate(truth, {k: pred[k] for k in truth}, NAMES, conf=CONF, iou=IOU)
        result[name] = metrics(data['overall'], len(truth))
        if name == 'all':
            for cls, row in data['by_class'].items():
                result[cls] = metrics(row, counts[cls])
    return result


def _compare(rows, gt, baseline, threshold):
    initial, final = {}, {}
    changes, reviews, introduced, fixed, missing = [], [], [], [], []
    for k, pair in rows.items():
        old, new = pair['original'], pair['observed']
        initial[k], final[k] = old['predictions'], new['predictions']
        expected = [p for p in baseline[k] if p['score'] >= threshold]
        _require(initial[k] == expected, f'{k}: original predictions differ from baseline')
        _require('board_2027' not in old, f'{k}: original path used 2027 postprocessing')
        for src in (old, new):
            for channel in ('predictions', 'tdt', 'fyt'):
                _require(len(src[channel]) == len(expected), f'{k}: {channel} count mismatch')
        _require(len(new['board_2027']) == len(expected), f'{k}: review count mismatch')
        # Class-blind geometry only attributes changes. It cannot award a detection TP.
        targets = [dict(x, eligible=True) for x in gt[k]]
        matches = match_frame(initial[k], [None]*len(expected), targets)
        for i, (p, obs, info) in enumerate(zip(initial[k], final[k], new['board_2027'], strict=True)):
            try:
                _verify_slot(old, i, threshold)
                _verify_slot(new, i, threshold)
                _require(info['vehicle_id'] == -1, 'unexpected vehicle')
                _require(re.fullmatch('[0-9a-f]{2156}', info['binary_hex']), 'invalid FYT patch')
                review = info['review']
                _verify_review(p, obs, review, threshold)
                truth = None if matches[i] is None else targets[matches[i]['gt_index']]['cls']
                entry = dict(image=k, slot=i, gt=truth, initial=p['cls'], final=obs['cls'])
                if review is not None:
                    reviews.append(dict(**entry, review=review))
                if obs['cls'] != p['cls']:
                    changes.append(entry)
                    if truth == p['cls']:
                        introduced.append(entry)
                    if truth == obs['cls']:
                        fixed.append(entry)
                else:
                    for channel in ('tdt', 'fyt'):
                        _require(new[channel][i] == old[channel][i], f'{channel} passthrough')
            except (TypeError, ValueError, KeyError) as ex:
                raise ValueError(f'{k}, slot {i}: {ex}') from ex
        covered = {m['gt_index'] for m in matches if m is not None}
        missing.extend(dict(image=k, gt_index=j, cls=t['cls'])
                       for j, t in enumerate(targets) if j not in covered)
    total = sum(map(len, initial.values()))
    data = dict(threshold=threshold, images=len(rows), predictions=total,
                min_initial_score=min((p['score'] for items in initial.values() for p in items), default=None),
                original_exact_baseline=True, coordinate_mismatches=0, reviewed=len(reviews),
                reviews=reviews, no_review=total-len(reviews),
                proposals=sum(item['review']['proposal'] is not None for item in reviews),
                adopted=sum(item['review']['adopted'] for item in reviews), changed_classes=changes,
                introduced_class_errors=introduced, corrected_class_errors=fixed, geometry_misses=missing,
                verified_tdt_each_path=total, verified_fyt_each_path=total,
                verified_unowned_and_patch_shape=total, exact_prediction_equality=initial == final)
    if threshold == CONF:
        data.update(original_metrics=_operating(gt, initial), observed_metrics=_operating(gt, final))
    return data


def audit(gt, baseline, primary, probes):
    """Require every test ID once per path, plus exactly the below-0.65 diagnostic subset."""
    _require(gt and gt.keys() == primary.keys() == baseline.keys(), 'incomplete test coverage')
    _require(probes.keys() == _baseline(baseline), 'incorrect low-score diagnostic coverage')
    work = _compare(primary, gt, baseline, CONF)
    classes = sorted({p['cls'] for targets in gt.values() for p in targets})
    return dict(default=work,
                diagnostic_only=_compare(probes, gt, baseline, FLOOR),
                coverage=dict(test_images=len(gt), gt_boards=sum(map(len, gt.values())),
                              classes=[NAMES[c] for c in classes], diagnostic_images=len(probes),
                              operating_adoption_exercised=work['adopted'] > 0),
                protocol=dict(split='test', paths=['__call__', 'observe(image, [])'],
                              review_below=.65, matching='same class, score order, one-to-one polygon IoU >= 0.50',
                              adoption=dict(different_class=True, same_team=True, min_score=MIN_SCORE,
                                            min_score_gain=MIN_GAIN, max_corner_ratio=MAX_OFFSET),
                              changes='class-blind geometric correspondence, original corners required',
                              diagnostics='separate 0.002 probes only, excluded from detection metrics'))


def _read(path):
    return json.loads(path.read_text(encoding='utf8'))


def _rows(path):
    raw = _read(path)
    result = {int(k): v for k, v in raw.items()}
    _require(len(result) == len(raw), f'{path.name}: duplicate numeric ID')
    return result


def _write(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write('\n')


def _dataset(data, model):
    spec = _read(model.with_name('release.json'))
    index = data/'SHA256SUMS'
    _require(sha(model) == spec['model']['sha256'] and sha(index) == spec['dataset_index_sha256'],
             'model or dataset digest differs from release')
    _require(spec['classes'] == NAMES and spec['model']['threshold'] == CONF
             and float(spec['metadata']['score_floor']) == FLOOR, 'unexpected class order or thresholds')
    sums = {line[66:]: line[:64] for line in index.read_text(encoding='utf8').splitlines()}

    def check(path):
        name = path.relative_to(data).as_posix()
        _require(sha(path) == sums.get(name), f'holdout file digest mismatch: {name}')

    check(data/'classes.txt')
    check(data/'splits/test.txt')
    ds = ArmorSet(data, 'test', spec['model']['detector_width'])
    for _, filename, *_ in ds.rows:
        check(Path(filename))
        check(label_path(filename))
    return ds


def _capture(ds, run, supplied):
    baseline, primary, probes = {}, {}, {}
    if supplied is not None:
        _require(supplied.keys() == ds.gt.keys(), 'baseline ID coverage')
    for i, (k, *_) in enumerate(ds.rows):
        image = ds.read(i)[0]
        raw = run(image, threshold=FLOOR) if supplied is None else None
        baseline[k] = raw['predictions'] if raw is not None else supplied[k]
        primary[k] = dict(original=run(image), observed=run.observe(image, []))
        if _baseline({k: baseline[k]}):
            probes[k] = dict(original=raw if raw is not None else run(image, threshold=FLOOR),
                             observed=run.observe(image, [], threshold=FLOOR))
    return baseline, primary, probes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='unpacked dataset containing SHA256SUMS')
    parser.add_argument('--model', required=True, type=Path, help='ONNX next to its release.json')
    parser.add_argument('--out', required=True, type=Path, help='new or empty output directory')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--lib', type=Path, help='compiled rm27_native library')
    mode.add_argument('--replay', type=Path, help='audit existing paired capture without inference')
    parser.add_argument('--baseline', type=Path, help='reuse same-backend native_predictions.json at .002')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('output directory must be empty')
    ds = _dataset(args.data, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    base_name = 'native_predictions.json'
    digests = {'armor.onnx': sha(args.model), 'SHA256SUMS': sha(args.data/'SHA256SUMS'),
               'test.txt': sha(args.data/'splits/test.txt')}
    if args.replay:
        root = args.replay
        baseline = args.baseline or root/base_name
        meta = _read(root/'capture.json')
        digests[base_name] = sha(baseline)
        _require(all(meta['sha256'].get(k) == v for k,v in digests.items()), 'capture input mismatch')
        _require(meta['default_threshold'] == CONF and meta['diagnostic_threshold'] == FLOOR
                 and meta['images'] == len(ds) and not meta.get('changed_files'), 'invalid capture settings')
        for name in ('default.json', 'low.json'):
            if name in meta['sha256']:
                _require(meta['sha256'][name] == sha(root/name), f'{name}: capture digest mismatch')
        data = _rows(baseline), _rows(root/'default.json'), _rows(root/'low.json')
    else:
        digest = sha(args.lib)
        supplied = _rows(args.baseline) if args.baseline else None
        with Bridge(args.lib, args.model, threads=args.threads, cuda=args.cuda) as run:
            data = _capture(ds, run, supplied)
        _require(sha(args.lib) == digest and sha(args.model) == digests['armor.onnx'], 'runtime changed')
        digests['library'] = digest
        for name, rows in zip((base_name, 'default.json', 'low.json'), data, strict=True):
            _write(args.out/name, rows)
            digests[name] = sha(args.out/name)
        meta = dict(images=len(ds), default_threshold=CONF, diagnostic_threshold=FLOOR,
                    diagnostic_ids=sorted(data[2]), sha256=digests, threads=args.threads,
                    backend='CUDA' if args.cuda else 'CPU', baseline='supplied' if supplied else 'inferred')
        _write(args.out/'capture.json', meta)
    report = audit(ds.gt, *data)
    _require(meta['diagnostic_ids'] == sorted(data[2]), 'capture diagnostic ID mismatch')
    _write(args.out/'summary.json', dict(capture=meta, **report))
    work = report['default']
    print(args.out/'summary.json', work['observed_metrics']['all'],
          'reviews', work['reviewed'], 'adopted', work['adopted'],
          'diagnostic frames', report['diagnostic_only']['images'])


if __name__ == '__main__':
    main()
