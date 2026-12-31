"""Offline comparison of observed boards and independently supplied scene labels."""
import math

import numpy as np


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _area(points):
    # Triangle fan around a local origin keeps tiny side plates precise.
    return .5 * math.fsum(_cross(points[i-1] - points[0], points[i] - points[0])
                          for i in range(2, len(points)))


def _quad(item):
    q = np.asarray(item['q'], dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError('expected four finite image corners')
    edges = np.roll(q, -1, axis=0) - q
    turns = [_cross(edges[i-1], edges[i]) for i in range(4)]
    if not (min(turns) > 0 or max(turns) < 0):
        raise ValueError('expected a strictly convex quadrilateral')
    return q


def _iou(a, b):
    """Double precision Sutherland-Hodgman clipping, retaining shared edges."""
    if np.any(a.max(0) <= b.min(0)) or np.any(b.max(0) <= a.min(0)):
        return 0.
    area_a, area_b = abs(_area(a)), _area(b)
    if area_b < 0:
        b = b[::-1]
        area_b = -area_b
    points = list(a)
    for i, end in enumerate(b):
        start = b[i-1]
        edge = end - start
        old, points = points, []
        last = old[-1]
        previous = _cross(edge, last - start)
        for p in old:
            distance = _cross(edge, p - start)
            if (previous < 0) != (distance < 0):
                t = previous / (previous - distance)
                points.append(last + t * (p - last))
            if distance >= 0:
                points.append(p)
            last, previous = p, distance
        if len(points) < 3:
            return 0.
    intersection = min(area_a, area_b, abs(_area(points)))
    return float(intersection / (area_a + area_b - intersection))


def _assign(observations, references):
    # At most eight slots in the released model. For each subset of occupied
    # slots keep the best total IoU so far. Each step introduces one new GT.
    states = {0: (0., ())}
    for j, target in references.items():
        eligible = [(i, overlap) for i, q in enumerate(observations)
                    if (overlap := _iou(q, target)) >= .5]
        if not eligible:
            continue
        updated = states.copy()
        for mask, (total, pairs) in states.items():
            for i, overlap in eligible:
                bit = 1 << i
                if mask & bit:
                    continue
                used = mask | bit
                if used not in updated or total + overlap > updated[used][0]:
                    updated[used] = (total + overlap, pairs + ((i, j, overlap),))
        states = updated
    return max(states.values(), key=lambda item: (len(item[1]), item[0]))[1]


def _pose_errors(view, obj):
    if view is None:
        return None, None
    distance, reference = float(view['range_m']), float(obj['range_m'])
    pitch, yaw, roll = (math.radians(view[k]) for k in ('pitch_deg', 'yaw_deg', 'roll_deg'))
    if not all(map(math.isfinite, (distance, reference, pitch, yaw, roll))) or min(distance, reference) <= 0:
        raise ValueError('invalid board pose or range')
    normal = np.asarray(obj['normal_camera'], dtype=np.float64)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not normal.any():
        raise ValueError('expected a finite nonzero camera-space normal')

    # board_view.hpp uses Rz(roll) Ry(yaw) Rx(pitch), local outward normal -Z.
    x, y, z = -math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)
    c, s = math.cos(roll), math.sin(roll)
    estimated = np.array([c*x - s*y, s*x + c*y, z])
    angle = math.atan2(np.linalg.norm(np.cross(estimated, normal)), estimated @ normal)
    return abs(distance - reference) * 100., math.degrees(angle)


def match_frame(predictions, poses, objects):
    """Return one match or None per prediction, keeping original object indices.

    Only eligible labels enter the assignment. Maximize match count at polygon
    IoU >= 0.5, then total IoU, with stable input-order ties. Classification,
    ordered corner distance and pose errors are measured after assignment.
    """
    if len(predictions) != len(poses):
        raise ValueError('expected one pose or None per prediction')
    observations = [_quad(p) for p in predictions]
    references = {j: _quad(obj) for j, obj in enumerate(objects) if obj['eligible']}
    matches = [None] * len(predictions)
    for i, j, overlap in _assign(observations, references):
        distance, angle = _pose_errors(poses[i], objects[j])
        errors = np.linalg.norm(observations[i] - references[j], axis=1)
        matches[i] = dict(gt_index=j, iou=overlap,
                          same_class=bool(predictions[i]['cls'] == objects[j]['cls']),
                          corner_px=float(errors.mean()), range_error_cm=distance,
                          normal_error_deg=angle)
    return matches
