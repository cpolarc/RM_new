"""Integration checks are enabled by RM27_LIBRARY after the CMake build."""
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from integration.native import Bridge
from train_quad.runtime import Detector

LIB = os.environ.get("RM27_LIBRARY")
EXAMPLES = Path("outputs/RM2027_Armor11/examples")
MODEL = Path("model/armor.onnx")


def test_bridge_rejects_missing_library():
    with pytest.raises(OSError):
        Bridge(Path("not-a-bridge"), MODEL)


@pytest.mark.skipif(not LIB, reason="build the C++ library and set RM27_LIBRARY")
def test_native_lifetime_and_validation():
    with pytest.raises(RuntimeError):
        Bridge(LIB, "missing-model.onnx")
    with Bridge(LIB, MODEL) as run:
        blank = np.zeros((1080, 1920, 3), np.uint8)
        assert all(run(blank)[k] == [] for k in ("tdt", "fyt", "predictions"))
        for im in (None, blank[...,0], blank[:0], blank.astype(np.float32)):
            with pytest.raises(ValueError):
                run(im)
        for bad in (0., -1., float("nan"), 1.01):
            with pytest.raises(ValueError):
                run(blank, threshold=bad)
    with pytest.raises(RuntimeError):
        run(blank)
    run.close()


@pytest.mark.skipif(not LIB, reason="requires RM27_LIBRARY")
@pytest.mark.parametrize("direct", [False, True], ids=["python", "c_abi"])
def test_vehicle_boxes_must_fit_source_frame(direct):
    height, width = 91, 157
    image = np.zeros((height, width, 3), np.uint8)
    full = [0, 0, width, height]
    with Bridge(LIB, MODEL) as native:
        assert native.observe(image, [full])["board_2027"] == []
        for bad in ([-.25, 0, 20, 20], [0, -.25, 20, 20],
                    [0, 0, width + .25, 20], [0, 0, 20, height + .25],
                    [0, 0, np.nan, 20], [1, 0, 1, 20], [0, 21, 20, 20]):
            cars = np.array([full, bad], dtype=np.float32)
            if direct:
                # Bypass the wrapper to verify native validation independently.
                raw = native._lib.rm27_observe(native._ptr, image.ctypes.data, image.nbytes,
                                               width, height, .25, cars.ctypes.data, len(cars), 1)
                assert raw is None
                assert b"vehicle" in native._lib.rm27_error()
            else:
                with pytest.raises(ValueError, match="vehicle"):
                    native.observe(image, cars)


@pytest.mark.skipif(not LIB or not EXAMPLES.is_dir(), reason="requires real images and RM27_LIBRARY")
def test_native_matches_python_for_12_classes_and_strided_views():
    reference = Detector(MODEL)
    images = [cv.imread(str(p)) for p in sorted(EXAMPLES.glob("*.jpg"))]
    assert len(images) == 12
    images += [
        np.pad(images[1], ((17,37), (0,0), (0,0)), constant_values=114),
        np.pad(images[6], ((11,13), (17,29), (0,0)))[11:-13,17:-29],
        images[3][250:924,81:1617],
        cv.resize(images[0],(3840,2160)),
    ]
    seen = set()
    with Bridge(LIB, MODEL) as run:
        for image in images:
            native = run(image)
            expected = reference(image)
            assert len(expected)==len(native["predictions"])==len(native["tdt"])==len(native["fyt"])
            for ref, row, tdt, fyt in zip(expected,native["predictions"],native["tdt"],native["fyt"]):
                seen.add(row["cls"])
                assert ref["cls"] == row["cls"] == tdt["cls"]
                assert abs(row["score"] - ref["score"]) < .0001
                assert tdt["class_label"] == 0
                assert fyt["confidence"] == row["score"] == tdt["confidence"]
                assert fyt["color"] == (0 if tdt["color"] == 2 else 1)
                for q in (row["q"], tdt["points"], np.array(fyt["landmarks"])[[2,3,5,0]]):
                    np.testing.assert_allclose(q, ref["q"], atol=.02, rtol=0)
    assert seen == set(range(12))


@pytest.mark.skipif(not LIB, reason="requires RM27_LIBRARY")
def test_board_orientation_uses_fyt_four_measured_points_and_no_extrapolation():
    # Projection of a 102x90 mm panel. The two derived midpoints are deliberately arbitrary.
    tl,tr,br,bl = [[1133.502887,348.517185], [1198.240632,375.077334],
                   [1168.803127,440.671113], [1103.978250,416.263965]]
    marks=[bl,[0.,0.],tl,tr,[0.,0.],br]
    with Bridge(LIB, MODEL) as native:
        v=native.panel_view(marks,1280)
        assert v['range_m']==pytest.approx(np.sqrt(2.65), abs=1e-5)
        assert v['yaw_deg']==pytest.approx(-26, abs=.001)
        assert v['pitch_deg']==pytest.approx(13, abs=.001)
        assert v['roll_deg']==pytest.approx(17, abs=.001)
        assert v['mean_error_px'] < .001
        for f in [None,0.,float('nan'),float('inf')]:
            with pytest.raises(ValueError):
                native.panel_view(marks,f)
        with pytest.raises(ValueError):
            native.panel_view([tl, tr, br, bl],1280)


@pytest.mark.skipif(not LIB,reason="requires RM27_LIBRARY")
def test_panel_candidates_new_pitch_and_projection():
    marks=[[908.5,584.5],[908.5,539.5],[908.5,494.5],[1010.5,494.5],[1010.5,539.5],[1010.5,584.5]]
    with Bridge(LIB,MODEL) as native:
        v=native.panel_options(marks,1000.,.0065)
        assert v['range_m']==pytest.approx(6.5/6, abs=2e-5)
        assert v['alternate']['range_m']==pytest.approx(6.5/6, abs=2e-5)
        assert v['gap_px']==pytest.approx(v['alternate']['mean_error_px']-v['mean_error_px'])
        for pitch in [0,float('nan'),-.0065,65,.065]:
            with pytest.raises(ValueError):
                native.panel_options(marks,1000.,pitch)


@pytest.mark.skipif(not LIB or not EXAMPLES.is_dir(),reason="requires real images and RM27_LIBRARY")
def test_native_2027_retains_boards_and_original_fyt_number_image():
    from integration.hud import patch_views
    with Bridge(LIB,MODEL) as native:
        for path in sorted(EXAMPLES.glob('*.jpg')):
            image=cv.imread(str(path))
            a=native(image)
            b=native.observe(image,[[0.,0.,1920.,1080.]])
            assert a['predictions']==b['predictions'] and a['fyt']==b['fyt'] and a['tdt']==b['tdt']
            for p,x in zip(b['predictions'],b['board_2027'],strict=True):
                assert x['vehicle_id']==(0 if p['cls']<8 else -1)
                raw=np.frombuffer(bytes.fromhex(x['binary_hex']),np.uint8)
                binary=np.unpackbits(raw).reshape(88,98)*255
                roi,bw=patch_views(image,np.array(p['q']))
                assert np.mean(bw[:,:,0]!=binary)<.01
        for invalid in [[1.,2.,3.],[[1,2,3,0]],[[0,1,2,float('nan')]]]:
            with pytest.raises(ValueError):
                native.observe(image,invalid)
