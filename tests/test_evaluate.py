"""Regression tests for matched quadrilaterals in original image pixels."""

import json

import numpy as np
import pytest

from scripts import evaluate


GT = [[0, 0], [60, 0], [60, 80], [0, 80]]  # Diagonal 100 px.


def test_l2_errors_and_inclusive_pck_thresholds():
    # Corresponding point distances are 0, 5, 10, 25 pixels.
    result = evaluate.coordinate_errors([0, 0, 63, 4, 70, 80, 0, 105], GT)
    assert result["matched"] == 1 and result["corners"] == 4
    assert result["errors_px"] == [[0, 5, 10, 25]]
    assert result["mean_px"] == 10
    assert result["median_px"] == 7.5
    assert result["p95_px"] == pytest.approx(22.75)
    assert result["pck05"] == .5
    assert result["pck10"] == .75


def test_each_object_uses_its_own_diagonal_and_accepts_explicit_xyxy():
    gt = np.array([GT, GT]) * np.array([1, 2])[:, None, None]
    pred = (gt + [8, 0]).reshape(2, 8)
    inferred = evaluate.coordinate_errors(pred, gt)
    assert inferred["matched"] == 2 and inferred["corners"] == 8
    assert inferred["pck05"] == .5 and inferred["pck10"] == 1
    padded = evaluate.coordinate_errors(pred, gt, [[0, 0, 120, 160], [0, 0, 120, 160]])
    assert padded["pck05"] == 1
    json.dumps(padded, allow_nan=False)


def test_corner_order_is_not_reassigned_or_rotated():
    result = evaluate.coordinate_errors(GT[1:] + GT[:1], GT)
    assert result["errors_px"] == [[60, 80, 60, 80]]
    assert result["pck10"] == 0


def test_no_matches_is_undefined_instead_of_perfect_or_zero():
    result = evaluate.coordinate_errors([], np.empty((0, 8)))
    assert result["matched"] == result["corners"] == 0
    assert result["errors_px"] == []
    for key in ("mean_px", "median_px", "p95_px", "pck05", "pck10"):
        assert result[key] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("pred", "gt", "boxes"), [
    (GT, [GT, GT], None),            # no implicit broadcasting across objects
    (GT[:3], GT, None),              # missing point
    (GT, [0] * 8, None),             # degenerate reference
    ([np.nan] * 8, GT, None),        # non-finite prediction
    (GT, GT, [5, 1, 2, 9]),         # reversed x limits
    (GT, GT, [0, 0, 2, np.inf]),    # non-finite normalizer
    ([GT, GT], [GT, GT], [0, 0, 60, 80]),
])
def test_malformed_or_unpaired_coordinates_are_rejected(pred, gt, boxes):
    with pytest.raises(ValueError):
        evaluate.coordinate_errors(pred, gt, boxes)
