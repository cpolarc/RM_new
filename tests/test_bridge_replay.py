import numpy as np
import pytest

from integration.replay import overlay
from train_quad.video_predict import record


def row(x, y, cls=2):
    points = [[x,y], [x+68,y+5], [x+69,y+53], [x+6,y+50]]
    tl,tr,br,bl = np.asarray(points, dtype=float)
    return (dict(cls=cls, score=.95, q=points),
            dict(cls=cls, class_label=0, confidence=.95, color=2, box=[x,y,x+69,y+53], points=points),
            dict(number='4', confidence=.95, color=0, type='small',
                 landmarks=[bl,(bl+tl)/2,tl,tr,(tr+br)/2,br]))


def payload(*entries):
    return dict(predictions=[r[0] for r in entries], tdt=[r[1] for r in entries],
                fyt=[r[2] for r in entries], inference_ms=10.5)


def test_overlay_uses_both_interfaces_without_touching_pixels_elsewhere():
    source = np.zeros((1080,1920,3), np.uint8)
    details = payload(row(1820,720), row(5,600), row(1000,750))
    out = overlay(source, details, 2, '3', 2.1, 'test')
    assert out.dtype == source.dtype and out.shape == source.shape and not source.any()
    assert out[599:608,3:12].any() and out[715:725,1815:1826].any() and out[748:754,997:1005].any()
    assert not out[900:].any()
    assert not overlay(source, payload(), 1, '2', 2.1, 'test')[370:].any()
    details['tdt'].pop()
    with pytest.raises(ValueError):
        overlay(source, details, 2, '3', 2.1, 'test')


def test_no_recycled_or_fabricated_points_on_empty_frames():
    empty = np.zeros((1080,1920,3), np.uint8)
    ref = overlay(empty, payload(), 7, '5', 7.6, 'test')
    overlay(empty, payload(row(200,800)), 7, '5', 7.6, 'test')
    assert np.array_equal(ref, overlay(empty, payload(), 7, '5', 7.6, 'test'))
    assert not ref[:,700:].any()
