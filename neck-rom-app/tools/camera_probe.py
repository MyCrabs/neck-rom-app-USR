"""Which sizes / frame rates does this webcam REALLY deliver?

Run it on the demo laptop (close the app and any video-call program first):

    python tools/camera_probe.py            # camera 0
    python tools/camera_probe.py --camera 1

For each mode it asks the driver for a size, fps and pixel format, then counts
the frames that actually arrive for a few seconds. No images are saved.
Many laptop webcams give 30 fps at 1280x720 and 60 fps only at smaller sizes,
or only with MJPG; some give 30 fps whatever you ask. The app cannot show more
frames than the camera delivers.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

MODES = [   # (width, height, fps, fourcc)
    (1280, 720, 30, None),
    (1280, 720, 60, None),
    (1280, 720, 30, "MJPG"),
    (1280, 720, 60, "MJPG"),
    (960, 540, 60, "MJPG"),
    (848, 480, 60, "MJPG"),
    (640, 480, 60, "MJPG"),
    (640, 480, 60, None),
    (1920, 1080, 30, "MJPG"),
]


def fourcc_str(v) -> str:
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip() if v > 0 else "?"


def probe(index, backend, w, h, fps, fourcc, seconds):
    cap = cv2.VideoCapture(index, backend) if backend is not None else cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    shape = None
    for _ in range(8):                      # let exposure / format settle
        ok, f = cap.read()
        if ok:
            shape = f.shape
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if ok:
            n += 1
            shape = f.shape
    dt = time.perf_counter() - t0
    res = dict(size=f"{shape[1]}x{shape[0]}" if shape else "-", fps=n / dt,
               fourcc=fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)), driver_fps=cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()
    backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)] if sys.platform.startswith("win") \
        else [("default", None)]
    print(f"camera {args.camera}: measuring {len(MODES) * len(backends)} modes, "
          f"{args.seconds:g} s each ...\n")
    print(f"{'backend':8} {'requested':22} {'got':10} {'format':6} {'measured fps':>12}")
    best = None
    for bname, be in backends:
        for w, h, fps, fcc in MODES:
            r = probe(args.camera, be, w, h, fps, fcc, args.seconds)
            req = f"{w}x{h}@{fps} {fcc or 'default'}"
            if r is None:
                print(f"{bname:8} {req:22} cannot open camera")
                continue
            print(f"{bname:8} {req:22} {r['size']:10} {r['fourcc']:6} {r['fps']:12.1f}", flush=True)
            if r["size"] != "-":
                gw, gh = (int(v) for v in r["size"].split("x"))
                key = (round(r["fps"] / 5) * 5, gw >= 1280, gw * gh)
                if best is None or key > best[0]:
                    best = (key, bname, r, w, h, fps, fcc)
    if best is None:
        print("\nNo frames. Check the camera index (--camera 1) and the camera permission.")
        return
    _, bname, r, w, h, fps, fcc = best
    print(f"\nBest mode: {r['size']} at {r['fps']:.0f} fps ({bname}, {fcc or 'default format'}).")
    backend = f" --cam-backend {bname.lower()}" if bname in ("DSHOW", "MSMF") else ""
    print("Use it with:  python run.py "
          f"--cam-size {r['size']} --cam-fps {fps} --cam-fourcc {fcc or 'none'}{backend}")
    if r["fps"] < 50:
        print("This camera does not deliver 60 fps: the app will run at the camera's rate.")


if __name__ == "__main__":
    main()
