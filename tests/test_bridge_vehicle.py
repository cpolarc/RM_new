from unittest.mock import Mock

import numpy as np
import pytest

from integration.vehicle import VehicleDetector


def detector_for(rows):
    detector = VehicleDetector.__new__(VehicleDetector)
    detector._session = Mock()
    detector._session.run.return_value = [np.asarray(rows, np.float32).reshape(1, -1, 5)]
    return detector


def test_requires_official_model_bytes():
    with pytest.raises(ValueError, match="SHA-256"):
        VehicleDetector(__file__)


def test_pixel_centers_letterbox_channel_order_and_inverse():
    image = np.full((320, 640, 3), [12, 54, 98], dtype=np.uint8)
    detector = detector_for([[640.5, 640.5, 400, 200, .65], [100, 400, 50, 40, .649]])
    results = detector(image)
    blob = detector._session.run.call_args.args[1]['images']
    assert blob.shape == (1, 3, 1280, 1280) and blob.dtype == np.float32
    np.testing.assert_allclose(blob[0, :, 640, 640], np.array([98, 54, 12]) / 255)
    np.testing.assert_allclose(blob[0, :, 0, 0], 114 / 255)
    assert len(results) == 1
    assert results[0]['box'] == pytest.approx([220, 110, 420, 210])
    assert results[0]['score'] == pytest.approx(.65)


def test_parallel_suppression_and_last_tie_win():
    # Candidate B suppresses C even when A suppresses B.
    detector = detector_for([[100, 100, 100, 100, .9], [130, 100, 100, 100, .8],
                             [160, 100, 100, 100, .7], [500, 500, 100, 100, .7],
                             [510, 500, 100, 100, .7]])
    results = detector(np.zeros((1280, 1280, 3), np.uint8))
    assert [v['box'] for v in results] == [[50, 50, 150, 150], [460, 450, 560, 550]]


@pytest.mark.parametrize('rows', [[], [[50, 50, 50, 50, .64]],
                                  [[i * 50 + 20, 20, 10, 10, .8] for i in range(13)]])
def test_empty_when_no_detection_or_too_many_cars(rows):
    assert detector_for(rows)(np.zeros((1280, 1280, 3), np.uint8)) == []


def test_clip_display_box_without_returning_padded_boxes():
    detector = detector_for([[10, 330, 50, 60, .9], [500, 100, 50, 40, .8]])
    results = detector(np.zeros((640, 1280, 3), np.uint8))
    assert [v['box'] for v in results] == [[0, 0, 35, 40]]


@pytest.mark.parametrize('bad', [None, np.zeros((2, 2), np.uint8),
                                 np.zeros((0, 3, 3), np.uint8), np.zeros((2, 2, 3), np.float32)])
def test_only_accept_bgr8(bad):
    with pytest.raises(ValueError):
        detector_for([])(bad)
