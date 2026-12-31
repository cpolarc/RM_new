"""Call the native detector and read back results from both upstream C++ types."""
import ctypes as c
import json
import os
from pathlib import Path
import threading

import numpy as np


class Bridge:
    """One native ORT session. Use as a context manager, passing BGR uint8 frames."""

    def __init__(self, library, model, threads=4, cuda=False):
        self._lock = threading.Lock()
        self._ptr = None
        lib = self._lib = c.CDLL(str(Path(library).resolve()))
        lib.rm27_error.argtypes, lib.rm27_error.restype = [], c.c_char_p
        lib.rm27_open.argtypes = [c.c_char_p, c.c_int, c.c_int]
        lib.rm27_open.restype = c.c_void_p
        lib.rm27_run.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_float]
        lib.rm27_run.restype = c.c_char_p
        lib.rm27_observe.argtypes = [*lib.rm27_run.argtypes,c.c_void_p,c.c_size_t,c.c_int]
        lib.rm27_observe.restype = c.c_char_p
        lib.rm27_panel_view.argtypes = [c.c_void_p, c.c_double]
        lib.rm27_panel_view.restype = c.c_char_p
        lib.rm27_panel_options.argtypes = [c.c_void_p,c.c_double,c.c_double,c.c_int]
        lib.rm27_panel_options.restype = c.c_char_p
        lib.rm27_close.argtypes, lib.rm27_close.restype = [c.c_void_p], None
        if not isinstance(threads, int) or not 1 <= threads <= 2**31 - 1:
            raise ValueError("threads must be a positive integer")
        self._ptr = lib.rm27_open(os.fsencode(model), threads, int(cuda))
        if not self._ptr:
            raise RuntimeError(lib.rm27_error().decode(errors="replace"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            if self._ptr:
                self._lib.rm27_close(self._ptr)
                self._ptr = None

    def panel_view(self, landmarks, focal):
        """1920 × 1080 offline camera. Exclude both constructed light midpoints."""
        return self.panel_options(landmarks,focal,.006,alternate=False)

    def panel_options(self, landmarks, focal, pitch_m, alternate=True):
        if not isinstance(pitch_m,(int,float)) or not 0<pitch_m<.02:
            raise ValueError("expected pitch in metres")
        if not isinstance(focal, (int, float)) or not np.isfinite(focal) or focal <= 0:
            raise ValueError("invalid focal length")
        marks = np.asarray(landmarks, dtype=np.float32)
        if marks.shape != (6, 2) or not np.isfinite(marks).all():
            raise ValueError("expected six finite FYT landmarks")
        corners = np.ascontiguousarray(marks[[2, 3, 5, 0]])
        with self._lock:
            if not self._ptr:
                raise RuntimeError("bridge closed")
            raw = self._lib.rm27_panel_options(corners.ctypes.data, focal, pitch_m, int(alternate))
            if not raw:
                raise RuntimeError(self._lib.rm27_error().decode(errors="replace"))
        return json.loads(raw)

    def __call__(self, image, threshold=.25):
        return self.observe(image,[],threshold,use_2027=False)

    def observe(self,image,cars,threshold=.25,use_2027=True):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[2] != 3 or not image.size):
            raise ValueError("expected nonempty uint8 BGR pixels")
        height, width = image.shape[:2]
        boxes=np.ascontiguousarray(cars, dtype=np.float32)
        if boxes.shape==(0,):
            boxes=boxes.reshape(0,4)
        if (boxes.ndim!=2 or boxes.shape[1]!=4 or len(boxes)>12 or not np.isfinite(boxes).all()
                or np.any(boxes[:,:2]>=boxes[:,2:]) or np.any(boxes[:,:2] < 0)
                or np.any(boxes[:,2:] > (width, height))):
            raise ValueError("invalid vehicle xyxy array")
        if not .002 <= threshold <= 1:
            raise ValueError("threshold must be in [0.002, 1]")
        bgr = np.ascontiguousarray(image)
        with self._lock:
            if not self._ptr:
                raise RuntimeError("bridge closed")
            raw = self._lib.rm27_observe(self._ptr, bgr.ctypes.data, bgr.nbytes, width, height,
                                         threshold,boxes.ctypes.data,len(boxes),int(use_2027))
            if not raw:
                raise RuntimeError(self._lib.rm27_error().decode(errors="replace"))
        return json.loads(raw)
