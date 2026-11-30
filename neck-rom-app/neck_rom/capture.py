"""Frame sources: webcam (grabbed in its own thread), video file, and a video
file played back in real time (a "fake webcam" for fps tests without a camera).

Every source returns (ok, frame_bgr, t) where t is in seconds. For a webcam t
is the time the frame arrived, so all timing logic (One-Euro filter, the
motion-triggered flow) uses real time and does not depend on the frame rate.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque

import cv2


class RateMeter:
    """Events per second over a sliding window (thread-safe enough for ticks
    from one thread and reads from another)."""

    def __init__(self, window: float = 1.0):
        self.window = window
        self._t: deque[float] = deque()

    def tick(self, t: float | None = None) -> None:
        t = time.monotonic() if t is None else t
        self._t.append(t)
        while self._t and t - self._t[0] > self.window:
            self._t.popleft()

    @property
    def rate(self) -> float:
        ts = list(self._t)
        if len(ts) < 2 or ts[-1] <= ts[0]:
            return 0.0
        return (len(ts) - 1) / (ts[-1] - ts[0])


def _fourcc_str(v: float) -> str:
    v = int(v)
    if v <= 0:
        return "?"
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip() or "?"


class CameraStream:
    """Reads a webcam in a background thread and always hands out the NEWEST frame.

    The main loop never waits for the driver longer than one frame, and frames
    the app is too slow for are dropped instead of piling up (lower latency).
    """

    live = True

    def __init__(self, index: int = 0, size: tuple[int, int] = (1280, 720),
                 fps: float | None = 60.0, fourcc: str | None = "MJPG", backend: str = "auto"):
        self.index, self.req_size, self.req_fps, self.req_fourcc = index, size, fps, fourcc
        self.backend = backend
        self.cap = self._open(fps)
        ok, frame = self.cap.read()
        if ok and frame is not None and fps and (frame.shape[1], frame.shape[0]) != tuple(size):
            # some drivers switch to a smaller size to honour the fps request:
            # the resolution matters more (face size), so reopen without it
            self.cap.release()
            self.cap = self._open(None)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            raise SystemExit(f"Camera {index} opened but delivers no frames.")
        self.size = (frame.shape[1], frame.shape[0])
        self.fourcc = _fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.reported_fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.meter = RateMeter(1.0)
        self.frames = 0
        self.t0 = time.monotonic()
        self._cond = threading.Condition()
        self._frame, self._t, self._seq, self._read_seq = frame, 0.0, 1, 0
        self._dead = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _open(self, fps):
        cap = None
        if self.backend == "msmf":
            cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        elif self.backend == "dshow" or (self.backend == "auto" and sys.platform.startswith("win")):
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)   # opens much faster on Windows
        if cap is not None and not cap.isOpened():
            cap.release()
            cap = None
        if cap is None:
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open camera {self.index}. Try --camera 1, or check permissions.")
        if self.req_fourcc:
            # MJPG is what most USB / laptop webcams need for 720p at 30-60 fps
            # (uncompressed YUY2 at 720p is often limited to 10-15 fps)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.req_fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_size[1])
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        return cap

    def _run(self):
        fails = 0
        while not self._stop:
            ok, frame = self.cap.read()
            t = time.monotonic() - self.t0
            if not ok or frame is None:
                fails += 1
                if fails > 50:
                    break
                time.sleep(0.005)
                continue
            fails = 0
            self.meter.tick(t)
            self.frames += 1
            with self._cond:
                self._frame, self._t, self._seq = frame, t, self._seq + 1
                self._cond.notify_all()
        with self._cond:
            self._dead = True
            self._cond.notify_all()

    @property
    def fps(self) -> float:
        """Frames per second the camera really delivers (last second)."""
        return self.meter.rate

    def read(self, timeout: float = 2.0):
        """Wait for a frame newer than the last one returned."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq or self._dead, timeout):
                return False, None, None
            if self._seq <= self._read_seq:
                return False, None, None
            self._read_seq = self._seq
            return True, self._frame, self._t

    def describe(self) -> str:
        req = f"{self.req_size[0]}x{self.req_size[1]}"
        if self.req_fps:
            req += f"@{self.req_fps:g}"
        if self.req_fourcc:
            req += f" {self.req_fourcc}"
        return (f"camera {self.index}: requested {req} -> got {self.size[0]}x{self.size[1]} "
                f"{self.fourcc}, driver reports {self.reported_fps:.0f} fps")

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cap.release()


class VideoFile:
    """Every frame, in order, as fast as the app can go. t = frame_index / fps
    (deterministic: the same video always gives the same results)."""

    live = False

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if fps and not math.isnan(fps) and fps >= 1 else 30.0
        self.idx = 0
        self.path = path

    fps = property(lambda self: self.video_fps)

    def read(self, timeout: float = 2.0):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, None
        t = self.idx / self.video_fps
        self.idx += 1
        return True, frame, t

    def describe(self) -> str:
        return f"video {self.path}: {self.video_fps:.0f} fps, every frame processed"

    def release(self):
        self.cap.release()


class VideoRealtime(CameraStream):
    """A video file played back at its own frame rate in a background thread,
    like a webcam: if the app is too slow, frames are dropped. Used to test the
    live (threaded) pipeline and its fps without a camera."""

    live = True

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if fps and not math.isnan(fps) and fps >= 1 else 30.0
        self.path = path
        self.meter = RateMeter(1.0)
        self.frames = 0
        self._cond = threading.Condition()
        self._frame, self._t, self._seq, self._read_seq = None, 0.0, 0, 0
        self._dead = False
        self._stop = False
        self.t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="video-rt", daemon=True)
        self._thread.start()

    def _run(self):
        k = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            t_due = k / self.video_fps
            delay = self.t0 + t_due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            k += 1
            self.meter.tick(t_due)
            self.frames += 1
            with self._cond:
                self._frame, self._t, self._seq = frame, t_due, self._seq + 1
                self._cond.notify_all()
        with self._cond:
            self._dead = True
            self._cond.notify_all()

    def describe(self) -> str:
        return f"video {self.path} played in real time at {self.video_fps:.0f} fps (frames dropped if slow)"


def open_source(args):
    if getattr(args, "video", None):
        return VideoRealtime(args.video) if getattr(args, "realtime", False) else VideoFile(args.video)
    w, h = (int(v) for v in args.cam_size.lower().split("x"))
    fourcc = None if str(args.cam_fourcc).lower() in ("", "none", "auto") else args.cam_fourcc
    return CameraStream(args.camera, (w, h), args.cam_fps or None, fourcc,
                        getattr(args, "cam_backend", "auto"))


class HighResTimer:
    """Windows: ask for 1 ms timer resolution while the app runs.

    Without it, cv2.waitKey(1) sleeps for a whole 15.6 ms timer tick, which on
    its own limits the window to about 30-45 fps (measured: imshow + waitKey(1)
    = 15.5 ms by default, 2.0 ms with 1 ms resolution)."""

    def __enter__(self):
        self.on = False
        if sys.platform.startswith("win"):
            try:
                import ctypes
                self.on = ctypes.windll.winmm.timeBeginPeriod(1) == 0
            except (AttributeError, OSError):
                self.on = False
        return self

    def __exit__(self, *exc):
        if self.on:
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(1)
        return False
