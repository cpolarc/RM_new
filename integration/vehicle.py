"""Offline T-DT 2026 whole-vehicle overlays for recorded BGR frames.

Reference: T-DT 0bc3e37, tdt_vision/detect/src/detect.cpp and
tdt_vision/infer/src/{yolo,InferTool}.cu. Only the official single-class
RM2025 ONNX export is supported. No camera or middleware is involved.
"""
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np


MODEL_SHA256 = 'e3e4a42c035f76f243406de4f94035478fb6af4f4dffcba4383c8347fae17ecb'
_SIDE = 1280
_CONFIDENCE = .65
_IOU = .45
_MAX_PROPOSALS = 1024
_MAX_CARS = 12


def _prepare(bgr):
    if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
            bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
        raise ValueError('Expected a nonempty H×W×3 BGR uint8 image')
    h, w = bgr.shape[:2]
    scale = _SIDE / max(h, w)
    # Align centers of the source and destination pixel grids.
    dx = (_SIDE - 1 - scale * (w - 1)) / 2
    dy = (_SIDE - 1 - scale * (h - 1)) / 2
    transform = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
    canvas = cv.warpAffine(bgr, transform, (_SIDE, _SIDE), flags=cv.INTER_LINEAR,
                           borderMode=cv.BORDER_CONSTANT, borderValue=(114, 114, 114))
    blob = cv.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True)
    return blob, scale, np.array([dx, dy], dtype=np.float32)


def _parallel_keep(boxes):
    """Sorted best first. Even a suppressed proposal can suppress a later box."""
    left, top, right, bottom = boxes.T
    areas = (right - left) * (bottom - top)
    widths = np.minimum(right[:, None], right) - np.maximum(left[:, None], left)
    heights = np.minimum(bottom[:, None], bottom) - np.maximum(top[:, None], top)
    overlap = np.maximum(widths, 0) * np.maximum(heights, 0)
    union = areas[:, None] + areas - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    return ~np.triu(iou > _IOU, k=1).any(axis=0)


class VehicleDetector:
    """Run the official car detector on CPU, returning clipped pixel xyxy boxes."""

    def __init__(self, model_path: str | Path, threads: int = 4, *, cuda=False):
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError('threads must be a positive integer')
        model = Path(model_path).read_bytes()
        self.sha256 = sha256(model).hexdigest()
        if self.sha256 != MODEL_SHA256:
            raise ValueError(f'Unexpected RM2025.onnx SHA-256: {self.sha256}')
        # Keep the Python runtime out of the process using the native C++ bridge.
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        providers = ['CPUExecutionProvider']
        if cuda:
            if 'CUDAExecutionProvider' not in ort.get_available_providers():
                raise RuntimeError('CUDA is required for this GPU run')
            providers.insert(0, ('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC'}))
        self._session = ort.InferenceSession(model, options, providers=providers)
        if cuda and self._session.get_providers()[0]!='CUDAExecutionProvider':
            raise RuntimeError('CUDA provider did not initialize')

    def __call__(self, bgr: np.ndarray) -> list[dict]:
        blob, scale, offset = _prepare(bgr)
        prediction, = self._session.run(['output0'], {'images': blob})
        if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[2] != 5:
            raise ValueError(f'Expected RM2025 [1,N,5] output, got {prediction.shape}')
        rows = prediction[0]
        candidates = rows[rows[:, 4] >= _CONFIDENCE][:_MAX_PROPOSALS]
        valid = np.isfinite(candidates).all(axis=1) & (candidates[:, 2:4] > 0).all(axis=1)
        candidates = candidates[valid]
        if not len(candidates):
            return []
        # Reverse a stable ascending sort so the later proposal wins ties.
        candidates = candidates[np.argsort(candidates[:, 4], kind='stable')[::-1]]
        centers, radii = candidates[:, :2] - offset, candidates[:, 2:4] * .5
        boxes = np.concatenate((centers - radii, centers + radii), axis=1) / scale
        keep = _parallel_keep(boxes)
        if keep.sum() > _MAX_CARS:
            return []
        h, w = bgr.shape[:2]
        clipped = np.clip(boxes[keep], 0, [w, h, w, h])
        return [dict(box=box.tolist(), score=float(score))
                for box, score in zip(clipped, candidates[keep, 4])
                if box[2] > box[0] and box[3] > box[1]]
