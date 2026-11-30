"""MediaPipe Face Landmarker + Pose Landmarker wrapper.

Produces one `Measurement` per frame with the raw head rotation matrix, the
shoulder-line (trunk) angles and simple quality flags.

Speed: MediaPipe releases the Python GIL while a model runs, so the Pose model
runs in its own worker thread, in parallel with the Face model
(measured on an i7-14700: face 5.2 ms + pose 7.5 ms one after the other,
7.8 ms per frame in parallel). Two modes:

  sync  (video files): wait for the pose result of the SAME frame, so a video
        always gives exactly the same numbers;
  async (webcam):      never wait for pose; use its newest result if it is
        recent (shoulders move slowly, and the trunk angle is filtered anyway).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from . import geometry as g
from .capture import RateMeter

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"
POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"
POSE_MAX_AGE_MS = 300     # async mode: older pose results are not used


@dataclass
class Measurement:
    face_found: bool = False
    R: np.ndarray | None = None          # head rotation (camera frame)
    nose_px: tuple[int, int] | None = None
    eye_dist_frac: float = 0.0           # inter-ocular distance / image width
    face_h_frac: float = 0.0             # forehead-chin distance / image height
    shoulder_w: float | None = None      # 2D shoulder width in pixels
    trunk: tuple[float, float] | None = None   # (trunk_yaw, trunk_roll) absolute
    shoulders_px: tuple[tuple[int, int], tuple[int, int]] | None = None  # (L, R)
    quality_msg: str | None = None       # key into i18n, e.g. "q_no_face"


def _ema(old: float | None, new: float, k: float = 0.1) -> float:
    return new if old is None else (1 - k) * old + k * new


class _PoseWorker:
    """Runs the Pose Landmarker on the newest submitted frame, in its own thread."""

    def __init__(self, landmarker):
        self.pose = landmarker
        self._cond = threading.Condition()
        self._job = None                  # (mp.Image, ts, w, h)
        self._result = (-1, None, None, None)   # (ts, trunk, shoulders_px, shoulder_w)
        self._last_ts = -1
        self._stop = False
        self.ms: float | None = None      # EMA of the model time
        self.meter = RateMeter(1.0)
        self._thread = threading.Thread(target=self._run, name="pose", daemon=True)
        self._thread.start()

    def submit(self, image, ts: int, w: int, h: int):
        with self._cond:
            self._job = (image, ts, w, h)     # replaces an older job not started yet
            self._cond.notify_all()

    def latest(self):
        with self._cond:
            return self._result

    def wait_for(self, ts: int, timeout: float = 2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._result[0] >= ts or self._stop, timeout)
            return self._result

    def _run(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._job is not None or self._stop)
                if self._stop:
                    return
                image, ts, w, h = self._job
                self._job = None
            if ts <= self._last_ts:      # MediaPipe needs increasing timestamps
                continue
            self._last_ts = ts
            t0 = time.perf_counter()
            trunk, sh, sw = None, None, None
            try:
                pr = self.pose.detect_for_video(image, ts)
                if pr.pose_landmarks and pr.pose_world_landmarks:
                    pn, pw = pr.pose_landmarks[0], pr.pose_world_landmarks[0]
                    trunk = g.trunk_angles(pw, pn, w, h)
                    ls, rs = pn[g.POSE_L_SHOULDER], pn[g.POSE_R_SHOULDER]
                    sh = ((int(ls.x * w), int(ls.y * h)), (int(rs.x * w), int(rs.y * h)))
                    if trunk is not None:
                        sw = math.hypot((ls.x - rs.x) * w, (ls.y - rs.y) * h)
            except Exception as e:  # keep the app alive; the face part still works
                print(f"[pose] {e}")
            self.ms = _ema(self.ms, 1000 * (time.perf_counter() - t0))
            self.meter.tick()
            with self._cond:
                self._result = (ts, trunk, sh, sw)
                self._cond.notify_all()

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self.pose.close()


class Tracker:
    def __init__(self, use_pose: bool = True, face_model: Path = FACE_MODEL,
                 pose_model: Path = POSE_MODEL, pose_async: bool = False,
                 face_conf: float = 0.3, infer_width: int = 640):
        """pose_async: see the module docstring (True for a webcam).
        face_conf: lower = keeps tracking the face at large angles longer.
        infer_width: frames are downscaled to this width before inference
        (landmarks are normalized, so results are unchanged)."""
        self.infer_width = infer_width
        for p in [face_model] + ([pose_model] if use_pose else []):
            if not Path(p).exists():
                raise FileNotFoundError(
                    f"Missing model file: {p}\nRun:  python download_models.py")
        base = mp.tasks.BaseOptions
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=base(model_asset_path=str(face_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=face_conf,
                min_face_presence_confidence=face_conf,
                min_tracking_confidence=face_conf,
            ))
        self.pose_async = pose_async
        self._pose = None
        if use_pose:
            self._pose = _PoseWorker(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=base(model_asset_path=str(pose_model)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                )))
        self._last_ts = -1
        self.face_ms: float | None = None

    # timing info for the debug overlay
    @property
    def pose_ms(self):
        return self._pose.ms if self._pose else None

    @property
    def pose_hz(self):
        return self._pose.meter.rate if self._pose else None

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Measurement:
        # MediaPipe VIDEO mode needs strictly increasing timestamps
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if self.infer_width and w > self.infer_width:
            small = cv2.resize(frame_bgr, (self.infer_width, round(h * self.infer_width / w)),
                               interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        m = Measurement()
        if self._pose is not None:
            self._pose.submit(image, ts, w, h)      # runs while the face model runs

        t0 = time.perf_counter()
        fr = self.face.detect_for_video(image, ts)
        self.face_ms = _ema(self.face_ms, 1000 * (time.perf_counter() - t0))
        if fr.face_landmarks:
            lms = fr.face_landmarks[0]
            m.face_found = True
            m.R = g.head_matrix_from_landmarks(lms, w, h)
            nose = lms[g.NOSE_TIP]
            m.nose_px = (int(nose.x * w), int(nose.y * h))
            le, re = lms[g.L_EYE_OUTER], lms[g.R_EYE_OUTER]
            m.eye_dist_frac = math.hypot(le.x - re.x, (le.y - re.y) * h / w)
            fh, ch = lms[g.FOREHEAD], lms[g.CHIN]
            m.face_h_frac = math.hypot((fh.x - ch.x) * w / h, fh.y - ch.y)
            # Only a hint for the user. Eye distance shrinks when the head
            # turns, so it must NOT be used to reject frames (that cut off
            # the maximum angle). Face height is ~yaw-invariant.
            if m.face_h_frac < 0.12:
                m.quality_msg = "q_too_far"
        else:
            m.quality_msg = "q_no_face"

        if self._pose is not None:
            if self.pose_async:
                pts, trunk, sh, sw = self._pose.latest()
                if pts < 0 or ts - pts > POSE_MAX_AGE_MS:
                    trunk, sh, sw = None, None, None
            else:
                _, trunk, sh, sw = self._pose.wait_for(ts)
            m.trunk, m.shoulders_px, m.shoulder_w = trunk, sh, sw
        return m

    def close(self):
        self.face.close()
        if self._pose is not None:
            self._pose.close()
