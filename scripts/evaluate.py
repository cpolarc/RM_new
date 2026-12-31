"""Coordinate metrics for matched quadrilaterals."""

import numpy as np


def _points(values):
    xy = np.asarray(values, dtype=np.float64)
    if xy.shape in ((8,), (4, 2), (0,)):
        xy = xy.reshape(-1, 4, 2)
    elif xy.ndim == 2 and xy.shape[1] == 8:
        xy = xy.reshape(-1, 4, 2)
    if xy.shape[1:] != (4, 2) or not np.isfinite(xy).all():
        raise ValueError("Expected finite coordinates with shape (N, 8) or (N, 4, 2)")
    return xy


def coordinate_errors(pred_xy, gt_xy, gt_boxes=None):
    """Score already paired quadrilaterals in original image pixels.

    Each row contains four (x, y) pairs, flattened or nested, clockwise from
    top left. No corner permutation, matching or filtering is performed.
    PCK counts all 4*N corners within 5% or 10% of their own reference
    box diagonal (inclusive). Pass N x 4 xyxy boxes to override the tight
    axis-aligned boxes inferred from reference corners. Empty aggregates are
    None. With automatic labels the scores measure agreement with those
    labels alone. Detection recall requires counting unmatched objects.
    """
    pred, gt = _points(pred_xy), _points(gt_xy)
    if len(pred) != len(gt):
        raise ValueError("Predictions and references must be paired one to one")
    if gt_boxes is None:
        sizes = np.ptp(gt, axis=1)
    else:
        boxes = np.asarray(gt_boxes, dtype=np.float64)
        if boxes.shape in ((4,), (0,)):
            boxes = boxes.reshape(-1, 4)
        if boxes.shape != (len(gt), 4):
            raise ValueError("Expected one xyxy box per reference")
        sizes = boxes[:, 2:] - boxes[:, :2]
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("Reference boxes must have finite positive width and height")

    diagonal = np.hypot(sizes[:, 0], sizes[:, 1])
    delta = pred - gt
    errors = np.hypot(delta[..., 0], delta[..., 1])
    relative = errors / diagonal[:, None]
    return {
        "matched": len(gt),
        "corners": errors.size,
        "errors_px": errors.tolist(),
        "mean_px": float(errors.mean()) if errors.size else None,
        "median_px": float(np.median(errors)) if errors.size else None,
        "p95_px": float(np.percentile(errors, 95)) if errors.size else None,
        "pck05": float((relative <= .05).mean()) if errors.size else None,
        "pck10": float((relative <= .10).mean()) if errors.size else None,
    }
