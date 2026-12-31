from copy import deepcopy
import json
import math

import pytest

from integration.bench_metrics import match_frame


def rectangle(x, w=30):
    return [[x, 10], [x+w, 10], [x+w, 30], [x, 30]]


def pred(x=0, cls=0, score=.9):
    return dict(cls=cls, q=rectangle(x), score=score)


def truth(x=0, cls=0, eligible=True):
    return dict(id=f'unit-{x}', cls=cls, q=rectangle(x), range_m=3.,
                normal_camera=[0, 0, -1], eligible=eligible, visible_fraction=1.)


def pose(distance=3., pitch=0., yaw=0., roll=0.):
    return dict(range_m=distance, pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)


def test_empty_and_missing_pose():
    assert match_frame([], [], []) == []
    assert match_frame([], [], [truth()]) == []
    assert match_frame([pred()], [pose()], []) == [None]
    assert match_frame([pred()], [None], [truth()]) == [
        dict(gt_index=0, iou=1., same_class=True, corner_px=0.,
             range_error_cm=None, normal_error_deg=None)]
    with pytest.raises(ValueError):
        match_frame([pred()], [], [truth()])


@pytest.mark.parametrize('cls', range(12))
def test_geometry_only_assignment_keeps_wrong_class(cls):
    # Matching the slightly offset plate would artificially improve classification.
    row, = match_frame([pred(0, cls)], [pose(2.75)], [truth(1, cls), truth(0, (cls+1) % 12)])
    assert row == dict(gt_index=1, iou=1., same_class=False, corner_px=0.,
                       range_error_cm=25., normal_error_deg=0.)
    json.dumps(row, allow_nan=False)


def test_prediction_order_gt_indices_and_eligibility():
    gt = [dict(eligible=False), truth(83), truth(0, eligible=False), truth(1)]
    gt[1]['visible_fraction'] = .3
    inputs = ([pred(0), pred(40), pred(83)], [pose(3.5), None, pose(2.75)], gt)
    saved = deepcopy(inputs)
    a, b, c = match_frame(*inputs)
    assert a['gt_index'] == 3 and a['range_error_cm'] == 50.
    assert a['corner_px'] == 1.
    assert b is None
    assert c['gt_index'] == 1 and c['range_error_cm'] == 25.
    assert inputs == saved


def test_half_is_inclusive_and_no_float32_rounding():
    gt = [truth(1500)]
    row, = match_frame([pred(1510)], [None], gt)
    assert row['iou'] == .5
    assert match_frame([pred(1510.000001)], [None], gt) == [None]
    assert match_frame([pred(1530)], [None], gt) == [None]


def test_shared_vertices_do_not_lose_near_coincident_intersection():
    q = [[815.701171875, 671.21533203125], [898.9524536132812, 670.9803466796875],
         [899.42333984375, 743.8567504882812], [815.6766357421875, 744.8745727539062]]
    other = deepcopy(q)
    other[0][1] -= 2**-14
    other[1][0] += 2**-14
    row, = match_frame([dict(pred(), q=q)], [None], [dict(truth(), q=other)])
    assert row['iou'] == pytest.approx(.9999992222441921, abs=1e-12)
    assert row['corner_px'] == pytest.approx(2**-15)


def test_ordered_corner_error_does_not_relabel_vertices():
    q = rectangle(0)
    row, = match_frame([dict(pred(), q=q[1:] + q[:1])], [None], [truth()])
    assert row['iou'] == 1.
    assert row['corner_px'] == 25.


def test_polygon_overlap_is_independent_of_winding_but_corner_error_is_not():
    target = dict(truth(), q=rectangle(0)[::-1])
    match, = match_frame([pred()], [None], [target])
    assert match is not None and match['iou'] == 1.
    assert match['corner_px'] == 20.
    partial, = match_frame([pred(10)], [None], [target])
    assert partial is not None and partial['iou'] == .5


def test_side_plate_polygon_not_bounding_rectangle():
    q = [[10, 0], [12, 0], [22, 40], [20, 40]]
    gt = dict(truth(), q=q, normal_camera=[-1., 0., 0.])
    bounding = [[10, 0], [22, 0], [22, 40], [10, 40]]
    assert match_frame([dict(pred(), q=bounding)], [pose()], [gt]) == [None]
    row, = match_frame([dict(pred(), q=q)], [pose(yaw=90)], [gt])
    assert row['normal_error_deg'] == pytest.approx(0., abs=1e-10)


def test_single_claim_and_stable_equal_overlap_tie():
    a, b, c = match_frame([pred(1), pred(), pred()], [None]*3, [truth()])
    assert a is None and b['gt_index'] == 0 and c is None


def test_cardinality_precedes_iou():
    # p0 can use either GT, p1 only the first. Greedy would give p0 the first.
    rows = match_frame([pred(0), pred(-10)], [None]*2, [truth(0), truth(10)])
    assert [m['gt_index'] for m in rows] == [1, 0]
    assert [m['iou'] for m in rows] == [.5, .5]


def test_max_total_iou_at_equal_cardinality():
    # Both assignments have two matches, p1 benefits more from GT 0.
    rows = match_frame([pred(4), pred(0)], [None]*2, [truth(0), truth(10)])
    assert [m['gt_index'] for m in rows] == [1, 0]
    assert sum(m['iou'] for m in rows) == pytest.approx(1 + 24/36)


@pytest.mark.parametrize('view,normal,angle', [
    (pose(), [0, 0, 1], 180.),
    (pose(yaw=-70), [0, 0, -1], 70.),
    (pose(pitch=30, yaw=30, roll=90), [-.5, -math.sqrt(3)/4, -.75], 0.),
    (pose(roll=125), [0, 0, -1], 0.),
])
def test_directed_board_normal(view, normal, angle):
    row, = match_frame([pred()], [view], [dict(truth(), normal_camera=normal)])
    assert row['normal_error_deg'] == pytest.approx(angle, abs=1e-10)


@pytest.mark.parametrize('patch', [
    dict(q=[[0., 0.]]*4), dict(q=rectangle(float('nan'))),
    dict(normal_camera=[0., 0., 0.]), dict(range_m=float('nan')),
])
def test_invalid_reference_does_not_enter_statistics(patch):
    with pytest.raises(ValueError):
        match_frame([pred()], [pose()], [dict(truth(), **patch)])
