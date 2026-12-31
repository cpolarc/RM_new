"""Estimate LED centre separations from embedded photos, independently of labels.

Run with the original production manual using
    python -m integration.manual_scale --pdf /path/to/manual.pdf
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import pymupdf


# The envelope is a manual transcription of figure 3-16, upper drawing.
# The lower drawing describes the hit-detection area and is not used here.
OUTER_MM = (141.0, 136.0)
PDF_SHA256 = "95b3d3c5d426871b8d48a32109ddae11df0bf7279a14ebbc2064606afbaccb0b"
METRICS = ("width_mm", "height_mm", "pitch_x_mm", "pitch_y_mm")
VARIATIONS = {
    "light_low": {"threshold": 90},
    "light_high": {"threshold": 165},
    "outline_inclusive": {"alpha_level": 64, "white_level": 220},
    "outline_strict": {"alpha_level": 192, "white_level": 120},
    "outline_support": {"support": True},
    "single_scale": {"isotropic": True},
}


def outline(bgr, alpha, *, alpha_level=127, white_level=180, support=False):
    """Use the largest external contour, allowing holes due to bright LEDs."""
    if alpha is not None and alpha.min() < 128:
        background, mask = "transparent", alpha > alpha_level
    else:
        background, mask = "white", bgr.max(axis=2) < white_level
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No outline")
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < mask.size / 2:
        raise ValueError("Incomplete module outline")
    if support:
        # Require a minimum number of foreground pixels on each retained axis.
        roi = mask[y:y+h, x:x+w]
        rows = np.flatnonzero(roi.mean(axis=1) >= .02)
        cols = np.flatnonzero(roi.mean(axis=0) >= .02)
        if not rows.size or not cols.size:
            raise ValueError("No supported outline")
        x, y = x + int(cols[0]), y + int(rows[0])
        w, h = int(np.ptp(cols)) + 1, int(np.ptp(rows)) + 1
    return background, (x, y, w, h)


def _band(image, lo, hi, threshold):
    """Normal-axis centre and an independent along-band LED spacing in pixels."""
    h, w = image.shape
    start = round(h * lo)
    region = image[start:round(h * hi)]
    middle = region[:, round(w * .28):round(w * .72)]
    energy = np.maximum(middle.astype(float) - threshold, 0) ** 2
    if not energy.any():
        raise ValueError("No light in band")
    center = start + np.average(np.arange(len(middle)), weights=energy.sum(axis=1))

    # Estimate pitch without specifying a dot count. Use a fixed cutoff for
    # periodicity, independent of the centroid threshold varied above.
    strip = region[:, round(w * .23):round(w * .77)]
    profile = np.maximum(strip.astype(float) - 90, 0).sum(axis=0)
    bright = np.flatnonzero(profile > profile.max() * .15)
    groups = np.split(bright, np.flatnonzero(np.diff(bright) > 2) + 1)
    peaks = [np.average(group, weights=profile[group]) for group in groups if group.size]
    # Discard the two possibly clipped peaks at the ends of this window.
    if len(peaks) < 5:
        raise ValueError("Too few LED peaks to estimate period")
    increments = np.diff(peaks[1:-1])
    if np.max(np.abs(increments / np.median(increments) - 1)) > .2:
        raise ValueError("Inconsistent LED spacing")
    return float(center), float(np.mean(increments))


def measure(signal, bbox, *, outer_mm=OUTER_MM, threshold=120, isotropic=False):
    """Search broad bands in module-relative coordinates, excluding the glyph."""
    x, y, w, h = bbox
    crop = signal[y:y+h, x:x+w]
    left, dy1 = _band(crop.T, .04, .17, threshold)
    right, dy2 = _band(crop.T, .83, .96, threshold)
    top, dx1 = _band(crop, .10, .22, threshold)
    bottom, dx2 = _band(crop, .83, .95, threshold)
    span = np.array([right - left, bottom - top])
    periods = np.array([dx1 + dx2, dy1 + dy2]) * .5
    ratios = span / periods
    intervals = np.rint(ratios).astype(int)
    if np.any(intervals < 1) or np.max(abs(ratios - intervals)) > .45:
        raise ValueError(f"Ambiguous number of LED intervals: {ratios}")
    if isotropic:
        # Least-squares common px/mm for both axes.
        size = span * np.dot(outer_mm, outer_mm) / np.dot(outer_mm, [w, h])
    else:
        size = span * outer_mm / [w, h]
    pitch = size / intervals
    return {
        "bbox_xywh": list(bbox),
        "x_px": [x + left, x + right], "y_px": [y + top, y + bottom],
        "span_px": span.tolist(),
        "periods_px_top_bottom_left_right": [dx1, dx2, dy1, dy2],
        "intervals_raw_xy": ratios.tolist(), "intervals_xy": intervals.tolist(),
        "width_mm": float(size[0]), "height_mm": float(size[1]),
        "pitch_x_mm": float(pitch[0]), "pitch_y_mm": float(pitch[1]),
    }


def _figure(doc, page_number, caption, xref, smask):
    def decode(ref, mode):
        data = doc.extract_image(ref)["image"]
        return cv2.imdecode(np.frombuffer(data, np.uint8), mode)

    bgr = decode(xref, cv2.IMREAD_COLOR)
    alpha = decode(smask, cv2.IMREAD_GRAYSCALE) if smask else None
    figure, color, label = caption
    b, g, r = cv2.split(bgr)
    signal = np.minimum(g, r if color == "红" else b)

    def run(threshold=120, isotropic=False, **options):
        background, bbox = outline(bgr, alpha, **options)
        return {"background": background, **measure(signal, bbox, threshold=threshold, isotropic=isotropic)}

    return {
        "figure": int(figure), "pdf_page": page_number, "printed_page": page_number - 1,
        "color": color, "label": label, "xref": xref, "smask_xref": smask,
        "alpha_range": [int(alpha.min()), int(alpha.max())] if smask else None,
        "image_wh": [bgr.shape[1], bgr.shape[0]],
        **run(), "variations": {name: run(**config) for name, config in VARIATIONS.items()},
    }


def _summary(figures):
    def stats(values):
        return {"min": min(values), "median": float(np.median(values)), "max": max(values)}

    baseline = {key: stats([f[key] for f in figures]) for key in METRICS}
    sensitivity = {}
    for name in VARIATIONS:
        sensitivity[name] = {}
        for key in METRICS:
            values = [f["variations"][name][key] for f in figures]
            sensitivity[name][key] = {
                "median": float(np.median(values)),
                "median_shift": float(np.median(values)) - baseline[key]["median"],
                "max_abs_shift": max(abs(val - f[key]) for val, f in zip(values, figures)),
            }
    return {"n": len(figures), "baseline": baseline, "sensitivity": sensitivity}


def analyze(pdf):
    raw = Path(pdf).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PDF_SHA256:
        raise ValueError("Unexpected SHA-256. Verify manual revision and figure 3-16 first.")
    figures = []
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for number in range(95, 101):
            page = doc[number - 1]
            captions = re.findall(r"附录图(\d+)(红|蓝)方(\d+号机器人|基地|前哨站)", "".join(page.get_text().split()))
            masks = {item[0]: item[1] for item in page.get_images()}
            photos = [i for i in page.get_image_info(xrefs=True) if min(i["width"], i["height"]) > 700]
            photos.sort(key=lambda i: i["bbox"][1])
            if len(photos) != 2 or len(captions) != 2:
                raise ValueError(f"Unexpected appendix layout on page {number}")
            for caption, photo in zip(captions, photos):
                ref = photo["xref"]
                figures.append(_figure(doc, number, caption, ref, masks[ref]))
    if [f["figure"] for f in figures] != list(range(3, 15)):
        raise ValueError("Unexpected appendix figure sequence")
    return {
        "pdf_name": Path(pdf).name, "pdf_sha256": digest,
        "versions": {"pymupdf": pymupdf.VersionBind, "opencv": cv2.__version__, "numpy": np.__version__},
        "physically_calibrated": False,
        "outer_mm": list(OUTER_MM),
        "reference": "制作规范 V1.1.0 图 3-16 上图，PDF 第 65 页，印刷第 64 页。人工读取模块外廓。下图有效检测区域未参与推算。",
        "method": [
            "从附录图 3–14 的原始嵌入图片读取，左上像素中心为 (0,0)，向右、向下为正，bbox 按 x,y,宽,高排列。",
            "透明背景用 Alpha > 127。无透明或全不透明时，白底用最大颜色通道 < 180。取最大外轮廓外接矩形。",
            "在外廓相对坐标中，左、右、上、下分别截取 4–17%、83–96%、10–22%、83–95% 范围。沿边只取中央 44%。",
            "亮度取绿色通道与对应红或蓝通道的较小者，超出 120 的部分平方加权取质心。左右中心给出 X，上下中心给出 Y。",
            "沿边中央 54% 投影高于 90 的亮度余量。筛选超过峰值 15% 的亮点簇，剔除首尾后平均相邻间距。相对边的平均间距用于估计网格间隔数。",
            "跨距像素除以亮点间距后就近取整得到间隔数。各轴毫米估值等于该轴像素跨距乘以图纸外廓尺寸再除以外廓像素长度。节距由毫米跨距除以间隔数。",
            "敏感性逐一改变取值。support 要求边缘行列至少 2% 像素属于前景。isotropic 以两轴最小二乘拟合共用像素每毫米。",
        ],
        "limitations": [
            "仅为说明图推定，未取得实物测量、相机标定或官方灯珠中心距，不能当作标称尺寸。",
            "假定照片近似正投影且轮廓与图纸同一外廓。凸台深度、透视、畸变、裁切、反光及亮度饱和可造成系统偏差。",
            "每图等权。图像可能来自同一模块与相机，样本极差及参数敏感性均不代表测量不确定度或置信区间。",
        ],
        "variations": VARIATIONS,
        "summary": {"robots": _summary([f for f in figures if f["label"].endswith("机器人")]),
                    "all": _summary(figures)},
        "figures": figures,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("tmp/bridge_qa/manual_scale/report.json"))
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != ".json" or args.pdf.resolve() == args.out.resolve():
        parser.error("Use a separate .json output")
    report = analyze(args.pdf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
