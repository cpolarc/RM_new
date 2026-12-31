import json

import pytest

from integration import audit


def record(cls=3, number='sentry', blue=False, ms=5.):
    q = [[21.25, 10], [70, 12], [71, 48], [18, 46]]
    return dict(source='clip', source_s=2.1, time_s=0., inference_ms=ms,
                predictions=[dict(cls=cls, score=.85, q=q)],
                tdt=[dict(cls=cls, confidence=.85, class_label=0, color=0 if blue else 2,
                          points=[p[:] for p in q], box=[18, 10, 71, 48])],
                fyt=[dict(number=number, confidence=.85, type='small', color=int(blue),
                          landmarks=[[18, 46], [19.625, 28], [21.25, 10], [70, 12], [70.5, 30], [71, 48]])])


def test_all_classes_latency_and_empty():
    classes = ['1', '3', '4', 'sentry'] * 2 + ['base', 'outpost'] * 2
    rows = [record(i, name, i in (4, 5, 6, 7, 10, 11), i+1) for i, name in enumerate(classes)]
    rows[0]['fyt'][0]['landmarks'][1][0] += .0008
    rows.append(dict(time_s=0., source_s=3., predictions=[], fyt=[], tdt=[], inference_ms=13.))
    result = audit.validate_bridge(rows)
    assert result['bridge']['frames'] == 13
    assert result['bridge']['tdt'] == result['bridge']['fyt'] == 12
    assert result['inference_ms'] == pytest.approx(dict(p50=7., p95=12.4))


@pytest.mark.parametrize('key,field,bad', [
    ('tdt', 'cls', 1), ('tdt', 'class_label', 1), ('tdt', 'class_label', False),
    ('tdt', 'confidence', 0.5), ('tdt', 'color', 0), ('tdt', 'box', [18, 10, 71, 47]),
    ('tdt', 'points', [[21.25, 10], [18, 46], [71, 48], [70, 12]]),
    ('fyt', 'number', '7'), ('fyt', 'type', 'large'), ('fyt', 'color', 1),
    ('fyt', 'confidence', float('nan')), ('fyt', 'landmarks', [[18, 46]]),
    ('predictions', 'cls', -1), ('predictions', 'score', True),
])
def test_reject_wrong_bridge_fields(key, field, bad):
    row = record()
    row[key][0][field] = bad
    with pytest.raises(ValueError):
        audit.validate_bridge([row])


@pytest.mark.parametrize('score', [-.5, .24999, 1.0001, 4.])
def test_reject_consistent_but_impossible_score(score):
    row = record()
    row['predictions'][0]['score'] = row['fyt'][0]['confidence'] = row['tdt'][0]['confidence'] = score
    with pytest.raises(ValueError, match='score'):
        audit.validate_bridge([row])


@pytest.mark.parametrize('score', [.25, 1.])
def test_accept_score_at_limits(score):
    row = record()
    row['predictions'][0]['score'] = row['fyt'][0]['confidence'] = row['tdt'][0]['confidence'] = score
    assert audit.validate_bridge([row])['bridge']['tdt'] == 1


@pytest.mark.parametrize('adapter,score,invalid', [('tdt',.25,.2499999),('fyt',1.,1.0000001)])
def test_score_tolerance_does_not_relax_adapter_bounds(adapter,score,invalid):
    row = record()
    row['predictions'][0]['score'] = row['fyt'][0]['confidence'] = row['tdt'][0]['confidence'] = score
    row[adapter][0]['confidence'] = invalid
    with pytest.raises(ValueError, match='confidence'):
        audit.validate_bridge([row])


def test_low_threshold_diagnostics_require_explicit_override():
    row = record()
    row['predictions'][0]['score'] = row['fyt'][0]['confidence'] = row['tdt'][0]['confidence'] = .002
    with pytest.raises(ValueError, match='score'):
        audit.validate_bridge([row])
    audit._validate_pair(row['predictions'][0], row['tdt'][0], row['fyt'][0], threshold=.002)
    assert audit.validate_bridge([row], threshold=.002)['bridge']['tdt'] == 1


@pytest.mark.parametrize('threshold', [0., -.5, 1.1, float('nan'), True])
def test_invalid_threshold_even_without_detections(threshold):
    row = dict(record(), predictions=[], tdt=[], fyt=[])
    with pytest.raises(ValueError, match='threshold'):
        audit.validate_bridge([row], threshold=threshold)


@pytest.mark.parametrize('bad', [-.01, float('inf'), float('nan'), True, '0.5', None])
def test_reject_invalid_latency(bad):
    with pytest.raises(ValueError):
        audit.validate_bridge([record(ms=bad)])


def test_reject_wrong_midpoint_count_and_order():
    a, b = record(), record(4, '1', True)
    a['fyt'][0]['landmarks'][1][0] += .002
    with pytest.raises(ValueError):
        audit.validate_bridge([a])
    a = record()
    a['tdt'].clear()
    with pytest.raises(ValueError):
        audit.validate_bridge([a])
    a = record()
    for key in ('predictions', 'tdt', 'fyt'):
        a[key].extend(b[key])
    assert audit.validate_bridge([a])['bridge']['tdt'] == 2
    a['tdt'].reverse()
    with pytest.raises(ValueError):
        audit.validate_bridge([a])


def test_packet_pts_reordering_and_missing_tick(monkeypatch):
    stream = dict(codec_name='h264', time_base='1/600')
    data = dict(streams=[stream], packets=[dict(pts=i) for i in (0, 40, 20)])
    monkeypatch.setattr(audit.subprocess, 'check_output', lambda cmd: json.dumps(data))
    assert audit.check_timeline('sample.mp4', 3, 30) == 0.
    data['packets'][2]['pts'] = 40
    with pytest.raises(ValueError):
        audit.check_timeline('sample.mp4', 3, 30)


def test_cli_checks_expected_class_even_with_additional_wrong_detection(tmp_path, monkeypatch):
    # Keep real log parsing, per-frame validation, statistics, and report serialization.
    mp4 = tmp_path / 'replay.mp4'
    model = tmp_path / 'armor.onnx'
    model.write_bytes(b'placeholder')
    rows = [dict(record(), time_s=i/30, source_s=2.1+i/30) for i in range(240)]
    wrong = record(8, 'base')
    for field in ('predictions', 'tdt', 'fyt'):
        rows[20][field].extend(wrong[field])
        rows[23][field].clear()
    log = mp4.with_suffix('.jsonl')
    log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    monkeypatch.setattr(audit, 'Detector', lambda path: type('TestModel', (), {'threshold': .25})())
    monkeypatch.setattr(audit, 'recordings', lambda *args: [dict(id='clip', cls=3)])
    monkeypatch.setattr(audit, 'audit_container', lambda path, n, fps: dict(decoded=n, fps=fps))
    monkeypatch.setattr(audit, 'check_timeline', lambda path, n, fps: 0.)
    monkeypatch.setattr(audit, 'spot_check', lambda model, sources, rows: [dict(id=sources[0]['id'])])
    audit.main(['--mp4', str(mp4), '--model', str(model), '--data', str(tmp_path), '--videos', str(tmp_path)])
    doc = json.loads(mp4.with_suffix('.audit.json').read_text())
    assert doc['split'] == 'test' and doc['start'] == 2.1
    assert doc['model_sha256'] == audit.sha(model) and doc['log_sha256'] == audit.sha(log)
    assert doc['summary']['mismatch'] == doc['summary']['missing_expected'] == doc['summary']['empty'] == 1
    assert doc['summary']['same_class_rows'] == 239 and doc['summary']['mismatch_cases'][0][3] == 8
    assert doc['video']['fps'] == 30 and doc['video']['decoded'] == 240
    assert doc['source_prediction_check'] == [{'id': 'clip'}]
    assert doc['bridge']['tdt'] == doc['bridge']['fyt'] == 240


def test_invalid_prediction_point_types():
    row = record()
    row['predictions'][0]['q'][0][0] = '21.25'
    with pytest.raises(ValueError):
        audit.validate_bridge([row])
