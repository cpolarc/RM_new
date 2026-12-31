import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from integration import manual_scale


def test_outer_mask_and_opaque_white_background_are_distinguished():
    bgr = np.full((100, 120, 3), 255, dtype=np.uint8)
    bgr[10:90, 8:111] = 20
    bgr[0, 0] = 0
    alpha = np.full((100, 120), 255, dtype=np.uint8)
    for mask in (None, alpha):
        assert manual_scale.outline(bgr, mask) == ("white", (8, 10, 103, 80))
    alpha.fill(0)
    alpha[12:88, 10:109] = 255
    assert manual_scale.outline(bgr, alpha) == ("transparent", (10, 12, 99, 76))
    alpha[11, 51] = 255
    assert manual_scale.outline(bgr, alpha, support=True)[1] == (10, 12, 99, 76)


def test_known_asymmetric_signal_and_offset_contour():
    # Synthetic intensity tensor. The grid spacing is unrelated to the manual.
    signal = np.zeros((240, 260), dtype=np.uint8)
    signal[50, 40:209:12] = 225
    signal[190, 40:209:12] = 225
    signal[50:191:14, 40] = 225
    signal[50:191:14, 208] = 225
    signal[100:134, 98:144] = 255
    result = manual_scale.measure(signal, (20, 20, 210, 200), outer_mm=(105, 80))
    assert result["x_px"] == pytest.approx([40, 208])
    assert result["y_px"] == pytest.approx([50, 190])
    assert result["width_mm"] == pytest.approx(84)
    assert result["height_mm"] == pytest.approx(56)
    assert result["pitch_x_mm"] == pytest.approx(6)
    assert result["pitch_y_mm"] == pytest.approx(5.6)
    assert result["intervals_xy"] == [14, 10]
    signal[50, 124] = 0
    with pytest.raises(ValueError, match="spacing"):
        manual_scale.measure(signal, (20, 20, 210, 200), outer_mm=(105, 80))


def test_missing_band_and_blank_outline_are_rejected():
    with pytest.raises(ValueError):
        manual_scale.outline(np.full((90, 90, 3), 255, np.uint8), None)
    with pytest.raises(ValueError):
        manual_scale.measure(np.zeros((200, 200), np.uint8), (0, 0, 200, 200))


def test_wrong_source_is_not_silently_accepted(tmp_path):
    fake = tmp_path / "different.pdf"
    fake.write_bytes(b"wrong revision")
    with pytest.raises(ValueError, match="SHA"):
        manual_scale.analyze(fake)


def test_manual_report_when_local_pdf_is_available(tmp_path):
    name = "RoboMaster 2027 机甲大师高校系列赛机器人制作规范手册V1.1.0（20261230）.pdf"
    pdf = Path(os.environ.get("RM_MANUAL_PDF", Path.home() / "Downloads" / name))
    if not pdf.is_file():
        pytest.skip("Set RM_MANUAL_PDF to the local V1.1.0 manual")
    out = tmp_path / "result" / "report.json"
    manual_scale.main(["--pdf", str(pdf), "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["pdf_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert result["limitations"] and not result["physically_calibrated"]
    assert [r["figure"] for r in result["figures"]] == list(range(3, 15))
    for r in result["figures"]:
        assert r["background"] == ("transparent" if r["figure"] < 9 else "white")
        assert r["intervals_xy"] == [17, 15]
        assert r["width_mm"] == pytest.approx(141 * np.diff(r["x_px"])[0] / r["bbox_xywh"][2])
        assert r["height_mm"] == pytest.approx(136 * np.diff(r["y_px"])[0] / r["bbox_xywh"][3])
        assert r["width_mm"] / r["pitch_x_mm"] == pytest.approx(17)
        assert r["height_mm"] / r["pitch_y_mm"] == pytest.approx(15)
        assert len(r["variations"]) >= 5
        for measurement in r["variations"].values():
            assert measurement["intervals_xy"] == [17, 15]
    for key, figures in (("all", range(3, 15)), ("robots", [3, 4, 5, 6, 9, 10, 11, 12])):
        group = result["summary"][key]
        for name in ("width_mm", "height_mm", "pitch_x_mm", "pitch_y_mm"):
            photos = [r for r in result["figures"] if r["figure"] in figures]
            samples = [r[name] for r in photos]
            assert group["baseline"][name]["median"] == pytest.approx(float(np.median(samples)))
            assert group["baseline"][name]["min"] == min(samples)
            assert group["baseline"][name]["max"] == max(samples)
            for variant, summary in group["sensitivity"].items():
                changed = np.array([r["variations"][variant][name] for r in photos])
                shift = np.median(changed) - np.median(samples)
                assert summary[name]["median_shift"] == pytest.approx(shift)
                assert summary[name]["max_abs_shift"] == pytest.approx(max(abs(changed - samples)))
