"""CameraStream with a fake webcam driver (no camera needed)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neck_rom import capture as C  # noqa: E402


class FakeCap:
    """Delivers frames at `rate` fps. With small_at_60, asking for 60 fps makes
    the 'driver' switch to 640x480 (some real drivers do this)."""
    rate = 60.0
    small_at_60 = False
    opened = []

    def __init__(self, index, backend=None):
        self.props = {}
        self.t_next = time.perf_counter()
        FakeCap.opened.append(self)

    def isOpened(self):
        return True

    def set(self, prop, v):
        self.props[prop] = v
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def read(self):
        delay = self.t_next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.t_next = max(self.t_next + 1 / self.rate, time.perf_counter())
        if self.small_at_60 and self.props.get(C.cv2.CAP_PROP_FPS) == 60:
            w, h = 640, 480
        else:
            w = int(self.props.get(C.cv2.CAP_PROP_FRAME_WIDTH, 640))
            h = int(self.props.get(C.cv2.CAP_PROP_FRAME_HEIGHT, 480))
        return True, np.zeros((h, w, 3), np.uint8)

    def release(self):
        pass


def make(monkeypatch, rate=60.0, small_at_60=False):
    FakeCap.rate, FakeCap.small_at_60, FakeCap.opened = rate, small_at_60, []
    monkeypatch.setattr(C.cv2, "VideoCapture", FakeCap)
    return C.CameraStream(0, (1280, 720), 60.0, "MJPG")


def test_newest_frames_and_measured_fps(monkeypatch):
    cam = make(monkeypatch, rate=60.0)
    try:
        assert cam.size == (1280, 720)
        ts = []
        t_end = time.perf_counter() + 1.2
        while time.perf_counter() < t_end:
            ok, frame, t = cam.read()
            assert ok and frame.shape == (720, 1280, 3)
            ts.append(t)
            time.sleep(0.03)            # a slow app (~25 fps): old frames are dropped
        assert all(b > a for a, b in zip(ts, ts[1:]))           # never the same frame twice
        assert 50 <= cam.fps <= 70                             # camera rate, not app rate
        assert cam.frames > len(ts) * 1.5
    finally:
        cam.release()


def test_resolution_beats_fps_request(monkeypatch):
    cam = make(monkeypatch, small_at_60=True)
    try:
        assert cam.size == (1280, 720)       # reopened without the 60 fps request
        assert len(FakeCap.opened) == 2
    finally:
        cam.release()


def test_rate_meter():
    m = C.RateMeter(1.0)
    for k in range(121):
        m.tick(k / 60)
    assert abs(m.rate - 60.0) < 0.5


def test_high_res_timer_is_harmless():
    with C.HighResTimer():
        time.sleep(0.002)
