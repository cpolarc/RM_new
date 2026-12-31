"""Independent evaluation of ordered four-corner detections in original pixels."""

from collections import defaultdict
from math import fsum
from numbers import Integral, Real
from typing import NamedTuple

import cv2
import numpy as np


AP_IOUS = tuple(i / 100 for i in range(50, 100, 5))


class _Quad(NamedTuple):
    xy: np.ndarray
    contour: np.ndarray
    area: float


def _quad(row):
    xy = np.asarray(row.get("q"), dtype=np.float64)
    if xy.shape != (4, 2) or not np.isfinite(xy).all():
        raise ValueError("q must contain four finite (x, y) pairs")
    # OpenCV takes float32 contours. Retain the original precision for point errors.
    with np.errstate(over="ignore"):
        contour = np.ascontiguousarray(xy, dtype=np.float32)
    if not np.isfinite(contour).all() or not cv2.isContourConvex(contour):
        raise ValueError("q must be a nondegenerate convex quadrilateral in cyclic order")
    area = cv2.contourArea(contour)
    if not 0 < area <= np.finfo(np.float32).max:
        raise ValueError("quadrilateral area outside the supported range")
    return _Quad(xy, contour, area)


def _overlap(a, b):
    area, polygon = cv2.intersectConvexConvex(a.contour, b.contour)
    if area <= 0 or polygon is None:
        return 0.
    # Recompute all three areas at the same precision. The float32 scalar
    # from intersectConvexConvex can otherwise give IoU < 1 on identical inputs.
    intersection = min(a.area, b.area, cv2.contourArea(polygon))
    return intersection / (a.area + b.area - intersection)


def _class_id(row, n):
    cls = row.get("cls") if isinstance(row, dict) else None
    if isinstance(cls, bool) or not isinstance(cls, Integral) or not 0 <= cls < n:
        raise ValueError(f"cls must be an integer in [0, {n})")
    return int(cls)


def _probability(value, field):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    return float(value)


def _prepare(truth, preds, n, conf):
    refs = [defaultdict(list) for _ in range(n)]
    ranked = [[] for _ in range(n)]
    issues = []
    for image_id, rows in truth.items():
        if not isinstance(rows, (list, tuple)):
            raise ValueError(f"truth[{image_id!r}] must be a list of objects")
        for index, row in enumerate(rows):
            try:
                refs[_class_id(row, n)][image_id].append(_quad(row))
            except (TypeError, ValueError, OverflowError, cv2.error) as exc:
                raise ValueError(f"truth[{image_id!r}][{index}]: {exc}") from exc

    for image_id, rows in preds.items():
        source = int(image_id) if isinstance(image_id, Integral) else str(image_id)
        if not isinstance(rows, (list, tuple)):
            issues.append(dict(image_id=source, index=None, reason="expected a list of predictions",
                               counted_as_fp=False))
            continue
        for index, row in enumerate(rows):
            score = None
            try:
                cls = _class_id(row, n)
                score = _probability(row.get("score"), "score")
                quad = _quad(row)
            except (TypeError, ValueError, OverflowError, cv2.error) as exc:
                issues.append(dict(image_id=source, index=index, reason=str(exc),
                                   counted_as_fp=score is not None and score >= conf))
                if score is None:  # No valid class/score to assign a rank.
                    continue
                quad = None  # Keep bad geometry in rank order as a guaranteed miss.
            ranked[cls].append((score, image_id, quad))
    return refs, ranked, issues


def _average_precision(hits, n_gt):
    """101-point precision envelope. Integer comparisons include exact recall cutoffs."""
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(100 * tp, n_gt * np.arange(101))
    return float(np.append(envelope, 0.)[indices].mean())


def _match(refs, detections, conf, iou):
    # Reuse polygon intersections, but match independently at each IoU.
    thresholds = (*AP_IOUS, iou)
    claimed = [set() for _ in thresholds]
    detections.sort(key=lambda d: d[0], reverse=True)
    hits = np.zeros((len(detections), len(AP_IOUS)), dtype=bool)
    pairs = []
    for rank, (score, image_id, pred) in enumerate(detections):
        if pred is None or image_id not in refs:
            continue
        candidates = [(_overlap(pred, ref), j) for j, ref in enumerate(refs[image_id])]
        candidates.sort(key=lambda item: item[0], reverse=True)
        for t, threshold in enumerate(thresholds):
            for overlap, j in candidates:
                if overlap < threshold:
                    break
                key = (image_id, j)
                if key in claimed[t]:
                    continue
                claimed[t].add(key)
                if t < len(AP_IOUS):
                    hits[rank, t] = True
                elif score >= conf:
                    pairs.append((pred.xy, refs[image_id][j].xy))
                break
    return hits, pairs


def _counts_and_errors(n_gt, n_pred, pairs):
    tp = len(pairs)
    metrics = dict(gt=n_gt, pred=n_pred, tp=tp, fp=n_pred - tp, fn=n_gt - tp,
                   precision=tp / n_pred if n_pred else None,
                   recall=tp / n_gt if n_gt else None, corners=4 * tp)
    if not pairs:
        metrics.update(mean_px=None, nme=None, pck05=None, pck10=None)
    else:
        pred, ref = np.asarray(pairs).swapaxes(0, 1)
        px = np.linalg.norm(pred - ref, axis=2)
        diagonal = np.linalg.norm(np.ptp(ref, axis=1), axis=1)
        relative = px / diagonal[:, None]
        metrics.update(mean_px=float(px.mean()), nme=float(relative.mean()),
                       pck05=float((relative <= .05).mean()), pck10=float((relative <= .10).mean()))
    for unit in ("px", "nme"):
        if pairs:
            errors = px if unit == "px" else relative
            point = np.percentile(errors, [90, 95])
            panel = np.percentile(errors.mean(axis=1), [90, 95])
        for i, p in enumerate((90, 95)):
            metrics[f"p{p}_{unit}"] = float(point[i]) if pairs else None
            metrics[f"panel_p{p}_{unit}"] = float(panel[i]) if pairs else None
    return metrics


def evaluate(truth, preds, names, conf=.25, iou=.5):
    """Evaluate {image_id: [{cls, q, score}]} with score omitted for truth.

    Coordinates have shape (4, 2), clockwise from top left. Convex polygons
    match one-to-one by class and image, in descending score order, choosing
    highest available IoU. Ties preserve input order. Supply all scores for
    AP, including those below conf. No internal NMS or detection cap.

    AP50 and mAP50:95 are class means over classes with GT, at 101 recall
    levels. Fixed-cutoff counts and errors pool matches at score >= conf and
    IoU >= iou. PCK and NME normalize each ordered corner's Euclidean error
    by its GT axis-aligned box diagonal. Percentiles pool all corners unless
    prefixed panel_, which uses each panel's four-point mean. Rates are 0..1,
    NME is a ratio, and empty denominators give None.

    Invalid references raise. Invalid prediction geometry counts as FP if
    rankable. Bad class/score rows are reported and excluded. Automatic
    references measure agreement with their labeling procedure.
    """
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(s, str) or not s.strip() for s in names)
            or len(names) != len(set(names))):
        raise ValueError("names must contain unique nonempty class names")
    conf = _probability(conf, "conf")
    iou = _probability(iou, "iou")
    if iou == 0:
        raise ValueError("iou must be positive")
    refs, ranked, issues = _prepare(truth, preds, len(names), conf)
    by_class = {}
    all_pairs = []
    for name, targets, detections in zip(names, refs, ranked):
        hits, pairs = _match(targets, detections, conf, iou)
        n_gt = sum(map(len, targets.values()))
        n_pred = sum(score >= conf for score, _, _ in detections)
        metrics = _counts_and_errors(n_gt, n_pred, pairs)
        if n_gt:
            ap = [_average_precision(column, n_gt) for column in hits.T]
            metrics.update(ap50=ap[0], map50_95=fsum(ap) / len(ap))
        else:
            metrics.update(ap50=None, map50_95=None)
        by_class[name] = metrics
        all_pairs.extend(pairs)

    overall = _counts_and_errors(sum(row["gt"] for row in by_class.values()),
                                 sum(row["pred"] for row in by_class.values()), all_pairs)
    supported = [row for row in by_class.values() if row["gt"]]
    for key in ("ap50", "map50_95"):
        overall[key] = fsum(row[key] for row in supported) / len(supported) if supported else None
    return dict(images=len(truth.keys() | preds.keys()), classes_with_gt=len(supported),
                conf=conf, iou=iou, overall=overall, by_class=by_class, invalid_predictions=issues)
