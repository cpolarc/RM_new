"""Small, self-contained tests. No recordings, GPU or native build required."""
import hashlib
import json

import pytest

from integration import holdout
from train_quad import NAMES


def plate(cls=1, score=.34, x=0):
    return dict(cls=cls, score=score, q=[[x, 0], [x+20, 0], [x+20, 20], [x, 20]])


def result(panels):
    tdt, fyt = [], []
    for p in panels:
        q, s, c = p['q'], p['score'], p['cls']
        team, number = NAMES[c].split('_')
        x = q[0][0]
        tdt.append(dict(cls=c, class_label=0, color=2 if team == 'red' else 0,
                        box=[x, 0, x+20, 20], points=q, confidence=s))
        fyt.append(dict(number='sentry' if number == '7' else number, type='small', confidence=s,
                        color=int(team == 'blue'), landmarks=[q[3], [x, 10], q[0], q[1], [x+20, 10], q[2]]))
    return dict(predictions=panels, tdt=tdt, fyt=fyt)


def pair(panels, proposals=None):
    proposed = proposals or [None]*len(panels)
    traces, changed = [], []
    for p, prop in zip(panels, proposed, strict=True):
        review = None
        if p['score'] < .65:
            review = dict(initial_cls=p['cls'], initial_score=p['score'], origin=[0, 0],
                          proposal=prop, adopted=prop is not None)
        traces.append(dict(review=review, binary_hex='1'*2156, vehicle_id=-1))
        changed.append(dict(p, cls=prop['cls'], score=prop['score']) if prop else p)
    return dict(original=result(panels), observed=dict(result(changed), board_2027=traces))


def test_same_class_matching_and_review_corrections_preserve_corners_and_slots():
    # The second board becomes the highest score after review and stays in slot 1.
    base = {9: [plate(1, .76, 30), plate(1, .25)], 12: [plate(8, .24)]}
    gt = {9: [plate(2), plate(1, x=30)], 12: [plate(8)]}
    primary = {9: pair(base[9], [None, plate(2, .87, 1)]), 12: pair([])}
    low = {9: primary[9], 12: pair(base[12])}
    report = holdout.audit(gt, base, primary, low)
    assert report['coverage'] == dict(test_images=2, gt_boards=3, classes=['red_3','red_4','red_base'],
                                      diagnostic_images=2, operating_adoption_exercised=True)
    assert report['protocol']['adoption']['min_score_gain'] == .10
    work = report['default']
    assert work['images'] == 2 and work['reviewed'] == work['adopted'] == 1
    assert work['coordinate_mismatches'] == 0 and not work['exact_prediction_equality']
    assert work['corrected_class_errors'][0]['slot'] == 1 and not work['introduced_class_errors']
    assert work['original_metrics']['all']['fp'] == 1
    assert work['observed_metrics']['multiple']['tp'] == 2
    assert work['observed_metrics']['blender']['fn'] == 1
    assert work['observed_metrics']['red_4']['tp'] == 1
    assert work['geometry_misses'] == [dict(image=12, gt_index=0, cls=8)]
    assert report['diagnostic_only']['predictions'] == 3
    assert 'observed_metrics' not in report['diagnostic_only']
    gt[9][0] = plate(1)
    changed = holdout.audit(gt, base, primary, low)['default']
    assert len(changed['introduced_class_errors']) == 1
    assert changed['observed_metrics']['all']['fn'] == 2


def test_duplicate_predictions_are_not_two_hits():
    base = {1: [plate(score=.85), plate(score=.65)]}
    work = holdout.audit({1:[plate()]}, base, {1: pair(base[1])}, {})['default']
    assert work['reviewed'] == 0 and work['no_review'] == 2
    assert work['observed_metrics']['all']['tp'] == work['observed_metrics']['all']['fp'] == 1


def test_low_cutoff_reaches_both_adapter_checks(monkeypatch):
    seen = []
    check = holdout._validate_pair

    def validate(p, t, f, threshold=.25):
        seen.append(threshold)
        check(p, t, f, threshold=threshold)

    monkeypatch.setattr(holdout, '_validate_pair', validate)
    base = {1: [plate(score=.25), plate(score=.002, x=30)]}
    holdout.audit({1:[plate()]}, base, {1:pair(base[1][:1])}, {1:pair(base[1])})
    assert seen == [.25, .25, .002, .002, .002, .002]


@pytest.mark.parametrize('change', [
    'baseline', 'default', 'low', 'tdt', 'fyt', 'points', 'review', 'ownership', 'patch',
    'cls', 'score', 'distance', 'origin', 'initial', 'gain', 'unrecorded', 'label',
])
def test_fail_closed_on_missing_coverage_or_invalid_review(change):
    base = {9: [plate(score=.47)]}
    primary = {9: pair(base[9], [plate(2, .82, 1)])}
    probes = dict(primary)
    row = primary[9]['observed']
    meta = row['board_2027'][0]
    review = meta['review']
    if change == 'baseline': base.clear()
    if change == 'default': primary.clear()
    if change == 'low': probes.clear()
    if change == 'tdt': row['tdt'][0]['color'] = 0
    if change == 'fyt': row['fyt'][0]['number'] = '3'
    if change == 'points':
        primary[9]['observed'].update(result([plate(2, .82, 1)]))
    if change == 'review': meta['review'] = None
    if change == 'ownership': meta['vehicle_id'] = 0
    if change == 'patch': meta['binary_hex'] = 'a'
    if change == 'cls': review['proposal']['cls'] = 5
    if change == 'score': review['proposal']['score'] = .49
    if change == 'distance': review['proposal']['q'] = plate(x=30)['q']
    if change == 'origin': review['origin'] = [100,100]
    if change == 'initial': review['initial_cls'] = 0
    if change == 'gain': review['proposal']['score'] = .55
    if change == 'unrecorded': review['adopted'] = False
    if change == 'label': row['tdt'][0]['class_label'] = 1
    with pytest.raises(ValueError):
        holdout.audit({9:[plate()]}, base, primary, probes)


def test_portable_cli_dual_calls_replay_and_frozen_identity(tmp_path, monkeypatch):
    def write(name, text):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    files = {'classes.txt': '\n'.join(NAMES), 'splits/test.txt': 'images/test/rm_1.jpg\n',
             'labels/test/rm_1.txt': '1 0 0 .01 0 .01 .02 0 .02', 'images/test/rm_1.jpg': 'stub'}
    digest = write('SHA256SUMS', ''.join(f'{write(n, data)}  {n}\n' for n, data in files.items()))
    release = dict(model=dict(sha256=write('model.onnx','test'),threshold=.25,detector_width=960),
                   metadata=dict(score_floor='.002'), classes=NAMES, dataset_index_sha256=digest)
    write('release.json', json.dumps(release))
    write('lib', 'test')
    calls = []

    class Fake:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass

        def __call__(self, image, threshold=.25):
            calls.append(('call', threshold))
            return result([plate(score=.24)] if threshold < .25 else [])

        def observe(self, image, cars, threshold=.25):
            assert cars == [] and image == 'fixture'
            calls.append(('observe', threshold))
            return pair([plate(score=.24)] if threshold < .25 else [])['observed']

    monkeypatch.setattr(holdout, 'Bridge', Fake)
    monkeypatch.setattr(holdout.ArmorSet, 'read', lambda self, i: ('fixture', None, None))
    args = ['--model', str(tmp_path/'model.onnx'), '--data', str(tmp_path)]
    capture = tmp_path/'run'
    holdout.main(args + ['--lib', str(tmp_path/'lib'), '--out', str(capture)])
    assert sorted(calls) == sorted([('call', .002), ('call', .25), ('observe', .25), ('observe', .002)])
    report = json.loads((capture/'summary.json').read_text())
    assert report['default']['geometry_misses'][0]['image'] == 1
    assert not report['coverage']['operating_adoption_exercised']
    assert report['diagnostic_only']['reviewed'] == 1
    calls.clear()
    holdout.main(args + ['--replay', str(capture), '--out', str(tmp_path/'second')])
    assert not calls
    assert report['default'] == json.loads((tmp_path/'second/summary.json').read_text())['default']
    reused = tmp_path/'reused'
    holdout.main(args + ['--lib', str(tmp_path/'lib'), '--baseline', str(capture/'native_predictions.json'),
                         '--out', str(reused)])
    assert json.loads((reused/'summary.json').read_text())['capture']['baseline'] == 'supplied'
    calls.clear()
    write('run/low.json', '{}')
    with pytest.raises(ValueError, match='digest mismatch'):
        holdout.main(args + ['--replay', str(capture), '--out', str(tmp_path/'altered')])
    write('labels/test/rm_1.txt', '1 0 0 .1 0 .1 .2 0 .2')
    with pytest.raises(ValueError):
        holdout.main(args + ['--lib', str(tmp_path/'lib'), '--out', str(tmp_path/'invalid')])
    assert not calls
