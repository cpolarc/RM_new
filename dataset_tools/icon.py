"""Compare a rectified panel with the six glyphs in Appendix 3 (2026-12-30).

Inputs use BGR uint8 and local image coordinates. Class IDs 0..3 (red) and
4..7 (blue) correspond to 1,3,4,7, followed by red base/outpost (8,9) and
blue base/outpost (10,11). No learned model or file metadata is involved.
"""
import json
from pathlib import Path

import cv2
import numpy as np

_NAMES = ('1', '3', '4', '7', 'base', 'outpost')
_CLASSES = ((0, 1, 2, 3, 8, 9), (4, 5, 6, 7, 10, 11))
_INDEX = {c: (color, i) for color, group in enumerate(_CLASSES)
          for i, c in enumerate(group)}
# Sample 3 pixels per LED interval, plus a one-pixel surround at the edge.
_CORNERS = np.float32([[1, 1], [52, 1], [52, 46], [1, 46]])
_SIZE = (54, 48)
_INNER = np.s_[6:-6, 6:-6]


def _build_templates():
    patterns = json.loads(Path(__file__).with_name('led_templates.json').read_text())['glyph_rows']
    bank = []
    # Translate by up to 0.4 pitches to absorb imperfect corner localization.
    # The wider PSF covers horizontal blur and foreshortened side panels.
    for key in _NAMES:
        glyph = np.array([list(r) for r in patterns[key]], np.float32)
        for sx, sy in ((.41, .39), (.94, .53)):
            for y in (-.4, 0., .4):
                for x in (-.4, 0., .4):
                    gx = ((np.arange(_SIZE[0])-1)/3 - x)[:, None] - np.arange(18)
                    gy = ((np.arange(_SIZE[1])-1)/3 - y)[:, None] - np.arange(16)
                    patch = (np.exp(-.5*(gy/sy)**2) @ glyph @ np.exp(-.5*(gx/sx)**2).T)[_INNER]
                    patch -= patch.mean()
                    bank.append((patch / np.linalg.norm(patch)).ravel())
    return np.ascontiguousarray(bank, np.float32)


_BANK = _build_templates()


def _empty():
    return dict(predicted=-1, score=0., margin=0., color_ok=False,
                color_strength=0., contrast=0., best_score=0.)


def score_icon(im: np.ndarray, q, cls: int) -> dict:
    """Return a label-independent prediction, then check it against cls.

    q is the TL, TR, BR, BL set of intersections of the four light centerlines.
    score is a nonnegative normalized correlation gated on the expected color.
    margin is expected glyph correlation minus the best *other* glyph's
    correlation, before color gating. These are similarity scores, not
    probabilities. Missing evidence or degenerate quads yield predicted=-1.
    """
    if cls not in _INDEX:
        raise ValueError('cls must be one of the twelve panel classes (0..11)')
    color, expected = _INDEX[cls]
    points = np.ascontiguousarray(q, np.float32)
    if (points.shape != (4, 2) or not np.isfinite(points).all() or
            not cv2.isContourConvex(points) or cv2.contourArea(points, True) < 4):
        return _empty()
    transform = cv2.getPerspectiveTransform(points, _CORNERS)
    patch = cv2.warpPerspective(im, transform, _SIZE, flags=cv2.INTER_LINEAR)
    b, g, r = cv2.split(patch.astype(np.float32))
    diff = r - b
    signed_power = float((diff * np.abs(diff)).mean())
    strength = abs(signed_power) ** .5
    if strength < 4.:
        return _empty()
    observed = int(signed_power < 0)
    primary, other = (b, r) if observed else (r, b)
    # A saturated LED has a bright white core even when chroma vanishes.
    signal = (.70 * (primary - other) + .30 * primary + .36 * g)[_INNER]
    signal = cv2.GaussianBlur(signal, (5, 5), .78)
    signal -= signal.mean()
    energy = cv2.norm(signal)
    contrast = energy / signal.size**.5
    if contrast < 2:
        return _empty()
    corr = ((_BANK @ signal.ravel()) / energy).reshape(6, -1).max(1)
    best = int(corr.argmax())
    margin = corr[expected] - max(v for i, v in enumerate(corr) if i != expected)
    return dict(predicted=_CLASSES[observed][best],
                score=float(np.clip(corr[expected], 0, 1)) if observed == color else 0.,
                margin=float(margin), color_ok=observed == color, color_strength=strength,
                contrast=contrast, best_score=float(corr[best]))
