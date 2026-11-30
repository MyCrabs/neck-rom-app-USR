"""Make a synthetic test video from portrait.jpg by rotating it in the image plane.

Two modes:
  scripted (default): follows the motion-triggered flow of the app started with
      --auto. The video is made by running the app's own Flow state machine
      with a simulated person, so the person reacts to the app like a real one:

        * they are a SLOW reader: each movement starts REACTION seconds after
          the instruction appears (a fixed timer would have missed it);
        * only the two tilts can be faked by rotating a photo in the image
          plane (a perspective warp of a flat photo does not read as a yaw or
          pitch to MediaPipe), so for the other four movements the person stays
          still: the app shows the reminder and then records "no movement";
        * tilt_left: tilt to AMP, hold, come back when the app says so;
        * tilt_right: first a small quick wiggle (a false start the app must
          ignore), then the real tilt.

      The image is rotated CLOCKWISE (top of head -> image right = subject's
      LEFT) for tilt_left and counter-clockwise for tilt_right. If the roll
      sign is correct both tilts read ~AMP; if it were wrong they would not
      even start.
  sine: plain back-and-forth roll of +-amp degrees.

Because the WHOLE image rotates, the shoulders rotate too. With Pose enabled the
app should therefore report rom_head ~ amp, compensation=True and rom_neck ~ amp/2
for the tilts (the trunk subtraction is capped at half the head angle; this also
checks the trunk_roll sign). Use --no-pose in the app
to see only the head angle.

    python tools/make_test_video.py                          # -> test.mp4 (30 fps)
    python tools/make_test_video.py --fps 60 --out test60.mp4
    python run.py --video test.mp4 --auto --headless --save-screens out/ --user test
"""
from __future__ import annotations

import argparse
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from neck_rom import geometry as g  # noqa: E402
from neck_rom import session as S  # noqa: E402
from neck_rom.tracker import Measurement  # noqa: E402

PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
ASSET = Path(__file__).resolve().parent / "assets" / "portrait.jpg"
AUTO_START = 1.0     # app --auto starts the flow at t = 1 s
REACTION = 3.5       # s from instruction to the start of the movement (slow reader)
RAMP = 2.0           # s to reach the maximum (slow, as asked)
BACK = 1.5           # s to come back to the centre
HOLD_EXTRA = 0.4     # keeps holding this long after the app says "return"


def get_portrait(path: Path) -> np.ndarray:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {PORTRAIT_URL}")
        urllib.request.urlretrieve(PORTRAIT_URL, path)
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Cannot read image {path}")
    return img


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


class Person:
    """Roll (project convention, + = tilt left) of the simulated person."""

    def __init__(self, amp: float):
        self.amp = amp
        self.idx, self.t_instr, self.t_ret, self.at_ret = None, None, None, 0.0
        self.roll = 0.0

    def _plan(self, key: str, tr: float) -> float:
        """Directional amount tr seconds after the instruction appeared."""
        a = 0.0
        if key == "tilt_right":     # quick wiggle (~10 deg, straight back) = false start
            w0 = 1.5
            a = 10.0 * smooth((tr - w0) / 0.35) * (1 - smooth((tr - w0 - 0.45) / 0.35))
            tr -= 2.5               # the real tilt starts a bit later
        if tr > REACTION:
            a = max(a, self.amp * smooth((tr - REACTION) / RAMP))
        return a

    def step(self, flow, t: float) -> float:
        mv = flow.movement
        if mv is None or flow.phase not in ("prep", "measure", "return") or mv.axis != "roll":
            self.roll = 0.0
            return self.roll
        if self.idx != flow.idx:
            self.idx, self.t_instr, self.t_ret = flow.idx, t, None
        if flow.phase == "return":
            if self.t_ret is None:
                self.t_ret, self.at_ret = t, abs(self.roll)
            a = self.at_ret * (1 - smooth((t - self.t_ret - HOLD_EXTRA) / BACK))
        else:
            a = self._plan(mv.key, t - self.t_instr)
        self.roll = mv.sign * a
        return self.roll


def scripted_angles(fps: float, amp: float) -> list[float]:
    """Run the app's Flow with the simulated person; return the cv2 rotation
    angle (deg, + = counter-clockwise on screen) for every frame."""
    flow = S.Flow(S.AngleProcessor())
    person = Person(amp)
    out, k, t_end = [], 0, None
    while True:
        t = k / fps
        if flow.phase == "home" and t >= AUTO_START:
            flow.start(t)
        roll = person.step(flow, t)
        R = g.matrix_from_angles(0.0, 0.0, roll)
        flow.update(Measurement(face_found=True, R=R, nose_px=(640, 300), eye_dist_frac=0.15), t)
        out.append(-roll)            # tilt left (+roll) = clockwise = negative cv2 angle
        if flow.finished and t_end is None:
            t_end = t + 2.0
        if (t_end is not None and t >= t_end) or t > 600:
            break
        k += 1
    print("simulated flow:", ", ".join(
        f"{r.key}={'no movement' if r.no_motion else r.rom}" for r in flow.results))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "test.mp4"))
    ap.add_argument("--image", default=str(ASSET))
    ap.add_argument("--mode", choices=("scripted", "sine"), default="scripted")
    ap.add_argument("--amp", type=float, default=25.0, help="rotation amplitude (deg)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=None, help="length for --mode sine")
    ap.add_argument("--crop", type=float, default=0.5,
                    help="keep this top fraction of the image (head + shoulders)")
    args = ap.parse_args()

    src = get_portrait(Path(args.image))
    # keep head + shoulders only (like sitting in front of a laptop) so the face is large
    src = src[: int(src.shape[0] * args.crop)]
    W, H = 1280, 720
    s = 0.95 * H / src.shape[0]
    face = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    base = np.full((H, W, 3), 128, np.uint8)
    fh, fw = face.shape[:2]
    x0, y0 = (W - fw) // 2, H - fh
    if fw > W:   # very wide image: crop centre
        face = face[:, (fw - W) // 2:(fw - W) // 2 + W]
        fh, fw = face.shape[:2]
        x0 = 0
    base[y0:y0 + fh, x0:x0 + fw] = face
    center = (W / 2, y0 + fh * 0.45)       # around the neck

    if args.mode == "scripted":
        angles = scripted_angles(args.fps, args.amp)
    else:
        n = int((args.seconds or 60.0) * args.fps)
        angles = [args.amp * math.sin(2 * math.pi * (k / args.fps) / 6.0) if k / args.fps > 7 else 0.0
                  for k in range(n)]
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    if not vw.isOpened():
        raise SystemExit(f"Cannot write {args.out}")
    for ang in angles:
        M = cv2.getRotationMatrix2D(center, ang, 1.0)
        vw.write(cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REPLICATE))
    vw.release()
    print(f"Wrote {args.out}: {len(angles)} frames, {len(angles) / args.fps:.1f} s, "
          f"mode={args.mode}, amp={args.amp}")


if __name__ == "__main__":
    main()
