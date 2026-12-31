"""Hand-computed examples for the quadrilateral evaluator."""

import json

import numpy as np
import pytest

from train_quad import eval_quad


NAMES = [f"class_{n}" for n in range(12)]
Q = np.array([[0, 0], [60, 0], [60, 80], [0, 80]])  # diagonal = 100 px


def det(q=Q, cls=0, score=.9):
    return dict(cls=cls, q=q, score=score)


def gt(q=Q, cls=0):
    return dict(cls=cls, q=q)


def test_polygon_area_instead_of_bounding_rectangles_and_inclusive_cutoffs():
    # The inscribed diamond has identical bounds, exactly half the area.
    diamond = [[30, 0], [60, 40], [30, 80], [0, 40]]
    truth = {1: [gt()]}
    preds = {1: [det(diamond, score=.25)]}
    scores = eval_quad.evaluate(truth, preds, NAMES)
    row = scores["overall"]
    assert row["ap50"] == row["precision"] == row["recall"] == 1
    assert row["map50_95"] == pytest.approx(.1)
    assert scores["by_class"]["class_0"]["map50_95"] == pytest.approx(.1)
    assert scores["by_class"]["class_11"]["ap50"] is None
    strict = eval_quad.evaluate(truth, preds, NAMES, iou=.51)["overall"]
    assert strict["ap50"] == 1 and strict["tp"] == 0
    assert strict["fp"] == strict["fn"] == 1
    json.dumps(scores, allow_nan=False)


def test_subpixel_quads_keep_continuous_area_and_touching_edges_have_zero_overlap():
    q = Q / 128 + .25
    preds = {"a": [det(q + [60 / 128, 0], score=.99), det(q + [20 / 128, 0])]}
    row = eval_quad.evaluate({"a": [gt(q)]}, preds, NAMES)["overall"]
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 0)
    assert row["ap50"] == .5
    assert row["map50_95"] == pytest.approx(.05)


def test_identical_fractional_perspective_quads_pass_iou_one():
    q = [[1211.855, 681.666], [1244.458, 682.738], [1245.907, 712.352], [1212.657, 711.497]]
    row = eval_quad.evaluate({1: [gt(q)]}, {1: [det(q)]}, NAMES, iou=1)["overall"]
    assert row["tp"] == 1 and row["mean_px"] == 0


def test_ap_ranks_all_scores_but_fixed_cutoff_counts_duplicates_and_wrong_classes():
    truth = {"a": [gt()], "b": [gt()], "c": [gt(cls=1)]}
    preds = {"b": [det(score=.2)], "a": [det(score=.85), det(score=.9)],
             "c": [det(cls=2)], "pred_only": [det(cls=2)]}
    result = eval_quad.evaluate(truth, preds, NAMES)
    classes = result["by_class"]
    # Ranked class 0 matches: TP, duplicate FP, TP. 51/101 recall levels
    # reach precision 1 and the remaining 50/101 reach precision 2/3.
    ap = (51 + 50 * 2 / 3) / 101
    assert classes["class_0"]["ap50"] == pytest.approx(ap)
    assert classes["class_0"]["precision"] == classes["class_0"]["recall"] == .5
    assert classes["class_1"]["ap50"] == 0
    assert classes["class_2"]["ap50"] is None
    assert classes["class_2"]["fp"] == 2
    overall = result["overall"]
    assert (overall["gt"], overall["pred"], overall["tp"], overall["fp"], overall["fn"]) == (3, 4, 1, 3, 2)
    assert overall["ap50"] == overall["map50_95"] == pytest.approx(ap / 2)
    assert overall["precision"] == .25 and overall["recall"] == pytest.approx(1 / 3)


def test_matching_falls_back_to_best_unclaimed_truth_at_each_threshold():
    truth = {23: [gt(), gt(Q + [20, 0])]}
    # The lower score is closest to the already assigned first GT, IoU .6 with the other.
    preds = {23: [det(Q + [5, 0], score=.3), det()]}
    row = eval_quad.evaluate(truth, preds, NAMES)["overall"]
    assert (row["tp"], row["fp"], row["fn"]) == (2, 0, 0)
    assert row["mean_px"] == 7.5
    assert row["map50_95"] == pytest.approx((3 + 7 * 51 / 101) / 10)


def test_ordered_euclidean_errors_and_inclusive_pck():
    # Errors 0, 5, 10, 25 px. Last point is 25% of the reference diagonal away.
    preds = {0: [det([[0, 0], [63, 4], [70, 80], [0, 105]])]}
    row = eval_quad.evaluate({0: [gt()]}, preds, NAMES)["overall"]
    assert row["corners"] == 4
    assert row["mean_px"] == 10
    assert row["nme"] == pytest.approx(.1)
    assert row["pck05"] == .5 and row["pck10"] == .75
    assert row["p90_px"] == pytest.approx(20.5)
    assert row["p95_px"] == pytest.approx(22.75)
    assert row["panel_p95_px"] == 10
    assert row["p95_nme"] == pytest.approx(.2275)


@pytest.mark.parametrize("order", [[1, 2, 3, 0], [3, 2, 1, 0]])
def test_polygon_iou_is_order_independent_but_corner_error_keeps_order(order):
    row = eval_quad.evaluate({"x": [gt()]}, {"x": [det(Q[order])]}, NAMES)["overall"]
    assert row["map50_95"] == 1
    assert row["pck10"] == 0
    assert row["mean_px"] >= 60


def test_normalize_each_matched_object_before_aggregation():
    truth = {"s": [gt()], "l": [gt(2 * Q, cls=11)]}
    preds = {"s": [det(Q + [8, 0])], "l": [det(2 * Q + [8, 0], cls=11)]}
    report = eval_quad.evaluate(truth, preds, NAMES)
    assert report["overall"]["pck05"] == .5
    assert report["overall"]["nme"] == pytest.approx(.06)
    assert report["by_class"]["class_11"]["nme"] == pytest.approx(.04)


@pytest.mark.parametrize("truth,preds,ap,fp,fn", [
    ({}, {}, None, 0, 0),
    ({"a": []}, {"a": [det()]}, None, 1, 0),
    ({"a": [gt()]}, {}, 0, 0, 1),
    ({"a": [gt()]}, {"b": [det()]}, 0, 1, 1),
])
def test_empty_sets_missing_frames_and_no_matches(truth, preds, ap, fp, fn):
    result = eval_quad.evaluate(truth, preds, NAMES)
    row = result["overall"]
    assert (row["tp"], row["fp"], row["fn"]) == (0, fp, fn)
    assert row["ap50"] == row["map50_95"] == ap
    assert row["mean_px"] is row["nme"] is row["pck10"] is None
    assert row["precision"] == (0 if fp else None)
    assert row["recall"] == (0 if fn else None)
    assert list(result["by_class"]) == NAMES
    json.dumps(result, allow_nan=False)


def test_invalid_geometry_counts_as_false_positive_but_unrankable_rows_are_reported():
    preds = {"a": [det(Q[[0, 2, 1, 3]], score=.99), det(Q[:3]), det(Q * np.nan),
                   det(cls=12), det(score=np.inf), {}, det(score=.8)]}
    report = eval_quad.evaluate({"a": [gt()]}, preds, NAMES)
    issues = report["invalid_predictions"]
    assert [r["index"] for r in issues] == list(range(6))
    assert all(r["image_id"] == "a" and r["reason"] for r in issues)
    assert sum(r["counted_as_fp"] for r in issues) == 3
    assert report["overall"]["fp"] == 3
    assert report["overall"]["ap50"] == .25
    json.dumps(report, allow_nan=False)


def test_malformed_frame_preserves_integer_image_id_and_does_not_hide_missing_targets():
    report = eval_quad.evaluate({10: [gt()]}, {np.int64(10): None}, NAMES)
    assert report["overall"]["fn"] == 1
    issue, = report["invalid_predictions"]
    assert issue["image_id"] == 10 and issue["index"] is None
    assert not issue["counted_as_fp"]
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="frame_3"):
        eval_quad.evaluate({"frame_3": None}, {}, NAMES)


def test_invalid_geometry_below_custom_conf_stays_in_ap_but_not_precision():
    preds = {8: [det(q=[], score=.9), det(score=.8)]}
    report = eval_quad.evaluate({8: [gt()]}, preds, NAMES, conf=.95)
    assert report["overall"]["ap50"] == .5
    assert report["overall"]["pred"] == 0
    assert report["overall"]["fn"] == 1
    assert report["invalid_predictions"][0]["counted_as_fp"] is False


@pytest.mark.parametrize("bad", [gt(cls=-1), gt(cls=1.5), gt(Q[:3]), gt(Q * 0),
                                  gt(Q[[0, 2, 1, 3]]), gt(Q * np.nan)])
def test_invalid_truth_is_an_error_with_source_context(bad):
    with pytest.raises(ValueError, match="frame_3"):
        eval_quad.evaluate({"frame_3": [bad]}, {}, NAMES)


@pytest.mark.parametrize("opts", [dict(conf=-1), dict(iou=0), dict(iou=1.1), dict(conf=np.nan)])
def test_invalid_cutoffs(opts):
    with pytest.raises(ValueError):
        eval_quad.evaluate({}, {}, NAMES, **opts)


def test_duplicate_names_cannot_overwrite_class_results():
    with pytest.raises(ValueError):
        eval_quad.evaluate({}, {}, ["same", "same"])
