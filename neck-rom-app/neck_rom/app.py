"""Main loop: camera / video -> Tracker -> Flow -> UI.

    python run.py                          # webcam 0
    python run.py --debug                  # + fps / timings / raw angles overlay (or press D)
    python run.py --video test.mp4 --auto --headless --save-screens out/
    python run.py --video test60.mp4 --realtime --auto --debug   # fps test without a webcam
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2

from . import storage
from . import ui as U
from .audio import Audio
from .capture import HighResTimer, RateMeter, open_source
from .i18n import T
from .session import COMP_THRESHOLD_DEG, AngleProcessor, Flow
from .tracker import Tracker

WINDOW = "Neck ROM"   # ASCII: OpenCV window titles do not support Chinese on Windows
ROOT = Path(__file__).resolve().parent.parent
LIVE_PHASES = ("prep", "measure", "return")
# on-screen button id -> the keyboard key it stands for
BUTTON_KEYS = {"lang": "l", "start": " ", "next": " ", "skip": "s", "history": "h",
               "again": "r", "home": " ", "sound": "m"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Webcam neck mobility (CROM) check")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    src.add_argument("--video", type=str, default=None, help="video file instead of webcam")
    p.add_argument("--realtime", action="store_true",
                   help="with --video: play the video in real time like a webcam (drops frames "
                        "if the app is too slow) - for fps tests")
    p.add_argument("--cam-size", default="1280x720", help="requested webcam size (default 1280x720)")
    p.add_argument("--cam-fps", type=float, default=60.0,
                   help="requested webcam fps (default 60; the camera may give less)")
    p.add_argument("--cam-fourcc", default="MJPG",
                   help="requested webcam pixel format (default MJPG; 'none' = driver default)")
    p.add_argument("--cam-backend", choices=("auto", "dshow", "msmf"), default="auto",
                   help="Windows camera API (default auto = DirectShow; see tools/camera_probe.py)")
    p.add_argument("--user", default="default", help="person name, results go to data/<user>/")
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--font", default=None, help="path to a CJK .ttc/.ttf font")
    p.add_argument("--no-pose", action="store_true", help="disable trunk compensation (no Pose model)")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the display")
    p.add_argument("--auto", action="store_true", help="start the measurement automatically after 1 s")
    p.add_argument("--headless", action="store_true", help="no window (automatic tests)")
    p.add_argument("--debug", action="store_true", help="start in debug mode (key D toggles it)")
    p.add_argument("--sound", choices=("auto", "on", "off"), default="auto",
                   help="voice guidance + beeps (key M toggles). auto = on for a webcam or "
                        "--realtime video, off for --video / --headless test runs")
    p.add_argument("--save-screens", metavar="DIR", default=None,
                   help="save the last frame of every step + the result screen (for slides)")
    p.add_argument("--log-csv", metavar="PATH", default=None,
                   help="per-frame angle log (for IMU comparison)")
    return p.parse_args(argv)


class CsvLogger:
    COLS = ["t", "phase", "movement", "valid", "yaw", "pitch", "roll",
            "yaw_raw", "pitch_raw", "roll_raw", "trunk_yaw", "trunk_roll"]

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)

    def write(self, t, flow, s):
        f = lambda d, k: "" if not d else f"{d[k]:.3f}"  # noqa: E731
        mv = flow.movement.key if (flow.movement and flow.phase in LIVE_PHASES) else ""
        self.w.writerow([f"{t:.4f}", flow.phase, mv, int(s.valid),
                         f(s.head, "yaw"), f(s.head, "pitch"), f(s.head, "roll"),
                         f(s.head_raw, "yaw"), f(s.head_raw, "pitch"), f(s.head_raw, "roll"),
                         f(s.trunk, "yaw"), f(s.trunk, "roll")])

    def close(self):
        self.f.close()


class Perf:
    """Per-stage timings (ms) for the debug overlay and the summary at exit."""

    KEYS = ("track", "ui", "show")

    def __init__(self):
        self.ema = {}
        self.samples = {k: [] for k in self.KEYS}
        self.loop = RateMeter(1.0)
        self.frames = 0
        self.t_first = None

    def add(self, k, ms):
        self.ema[k] = ms if k not in self.ema else 0.9 * self.ema[k] + 0.1 * ms
        if len(self.samples[k]) < 100000:
            self.samples[k].append(ms)

    def tick(self):
        now = time.perf_counter()
        self.t_first = self.t_first or now
        self.t_last = now
        self.frames += 1
        self.loop.tick(now)

    def avg_fps(self):
        if self.frames < 2:
            return 0.0
        return (self.frames - 1) / max(1e-9, self.t_last - self.t_first)

    def summary(self, source, tracker) -> str:
        med = lambda k: statistics.median(self.samples[k][10:] or self.samples[k] or [0.0])  # noqa: E731
        lines = ["\n=== Performance ===", f"source: {source.describe()}"]
        if source.live:
            lines.append(f"frames delivered by the source: {source.fps:.1f} fps (last second)")
        lines.append(f"app loop: {self.avg_fps():.1f} fps average over {self.frames} frames")
        pose = ""
        if tracker.pose_ms is not None:
            pose = f" | pose {tracker.pose_ms:.1f} ms in parallel"
            if source.live:
                pose += f" ({tracker.pose_hz:.0f} Hz)"
        lines.append(f"per frame (median): tracker {med('track'):.1f} ms "
                     f"(face {tracker.face_ms or 0:.1f}){pose} | ui {med('ui'):.1f} ms"
                     + (f" | imshow+waitKey {med('show'):.1f} ms" if self.samples['show'] else ""))
        return "\n".join(lines)


def imwrite(path: Path, img) -> None:
    """cv2.imwrite fails on non-ASCII paths on Windows; encode + tofile works everywhere."""
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))


class ScreenSaver:
    """--save-screens: keeps the LAST frame of every phase (the movement phases
    have no fixed length any more) plus the first result frame."""

    def __init__(self, folder: Path):
        self.dir = folder
        self.dir.mkdir(parents=True, exist_ok=True)
        self.names: dict[tuple, str] = {}
        self.prev_key, self.prev = None, None

    @staticmethod
    def key(flow, screen):
        if screen == "history":
            return ("history", 0)
        return (flow.phase, flow.idx)

    def _save(self, key, img, flow_movement_key):
        name = self.names.get(key)
        if name is None:   # a phase seen again (false start) overwrites its file
            mv = flow_movement_key if key[0] in LIVE_PHASES else ""
            name = f"{len(self.names):02d}_{key[0]}{'_' + mv if mv else ''}.png"
            self.names[key] = name
        imwrite(self.dir / name, img)

    def update(self, flow, screen, canvas):
        k = self.key(flow, screen)
        if self.prev_key is not None and k != self.prev_key and self.prev_key[0] != "result":
            pk = self.prev_key
            mv = U.MOVEMENTS[pk[1]].key if pk[1] < len(U.MOVEMENTS) else ""
            self._save(pk, self.prev, mv)
        if k[0] == "result" and k not in self.names:
            self._save(k, canvas, "")
        self.prev_key, self.prev = k, canvas.copy()


def print_summary(flow):
    print("\n=== Results ===")
    print(f"{'movement':<11}{'rom':>7}{'head':>7}{'raw':>7}{'neck':>7}{'trunk':>7}  comp  "
          f"{'wait':>5}  end       {'frames':<20}rejected")
    fmt = lambda v: "   -  " if v is None else f"{v:6.1f} "  # noqa: E731
    for r in flow.results:
        if r.skipped:
            print(f"{r.key:<11}  (skipped)")
            continue
        if r.no_motion:
            print(f"{r.key:<11}  (no movement detected)")
            continue
        wait = "  -  " if r.wait_s is None else f"{r.wait_s:5.1f}"
        frames = f"{r.valid_frames}/{r.total_frames} (trunk {r.trunk_frames})"
        rejected = " ".join(f"{k.removeprefix('q_')}:{n}"
                            for k, n in sorted(r.rejected.items())) or "-"
        print(f"{r.key:<11}{fmt(r.rom)}{fmt(r.rom_head)}{fmt(r.rom_head_raw)}{fmt(r.rom_neck)}"
              f"{fmt(r.max_trunk)}  {'YES ' if r.compensation else 'no  '}  {wait}  "
              f"{(r.end_reason or ''):<9} {frames:<20}{rejected}")


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    args = parse_args(argv)
    with HighResTimer():
        return _run(args)


def _run(args) -> int:
    tr = T(args.lang)
    ui = U.UI(tr, font_path=args.font, mirror=not args.no_mirror)
    use_pose = not args.no_pose
    source = open_source(args)
    try:
        tracker = Tracker(use_pose=use_pose, pose_async=source.live)
    except FileNotFoundError as e:
        print(e)
        source.release()
        return 1
    print(source.describe())
    is_video = args.video is not None
    src_name = f"video:{Path(args.video).name}" if is_video else f"webcam:{args.camera}"

    proc = AngleProcessor()
    flow = Flow(proc)
    screen, hist_canvas = "live", None
    saved_flow, saved_path = None, None
    logger = CsvLogger(args.log_csv) if args.log_csv else None
    shots = ScreenSaver(Path(args.save_screens)) if args.save_screens else None
    perf = Perf()
    debug = args.debug
    mirror = not args.no_mirror
    audio = None
    if args.sound == "on" or (args.sound == "auto" and source.live and not args.headless):
        audio = Audio(on=True)
    elif not args.headless:
        audio = Audio(on=False)          # muted, the speaker button can switch it on
    ui.sound_on = (audio.on if audio and audio.available else None)

    clicks: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        # OpenCV reports image (canvas) coordinates, also when the window is resized
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, U.W, U.H)
        cv2.setMouseCallback(WINDOW, on_mouse)
    fullscreen = False
    auto_started = False

    try:
        while True:
            ok, frame, now = source.read()
            if not ok or frame is None:
                if not source.live or is_video:
                    break
                print("Camera stopped delivering frames.")
                break
            perf.tick()

            a = time.perf_counter()
            m = tracker.process(frame, int(now * 1000))
            if args.auto and not auto_started and flow.phase == "home" and now >= 1.0:
                flow.start(now)
                auto_started = True
            s = flow.update(m, now)
            perf.add("track", 1000 * (time.perf_counter() - a))
            if audio:
                audio.update(flow, now, tr.lang)

            if flow.finished and saved_flow is not flow:
                p = storage.save_session(args.user, flow.to_dict(), src_name)
                saved_flow, saved_path = flow, _rel(p)
                print_summary(flow)
                print(f"Saved: {p}")
            if logger:
                logger.write(now, flow, s)

            # ---- render ----
            a = time.perf_counter()
            dbg = None
            if debug:
                dbg = {"fps": perf.loop.rate, "cam": source.fps if source.live else None,
                       "pose_hz": tracker.pose_hz if source.live else None,
                       "face_ms": tracker.face_ms, "pose_ms": tracker.pose_ms,
                       "ui_ms": perf.ema.get("ui"), "show_ms": perf.ema.get("show")}
            if screen == "history":
                canvas = hist_canvas
            elif flow.phase == "result":
                canvas = ui.render_result(flow.results, saved=saved_path,
                                          started_at=flow.to_dict()["started_at"], debug=debug)
            else:
                vis = cv2.flip(frame, 1) if mirror else frame.copy()   # never draw on `frame`
                rec = flow.recorder
                warn = bool(rec and rec.trunk_now is not None and rec.trunk_now > COMP_THRESHOLD_DEG)
                # the shoulder line only where it means something: while measuring a
                # movement with trunk compensation (or in debug mode)
                if debug or (flow.phase == "measure" and flow.movement and flow.movement.comp_axis):
                    U.draw_shoulders(vis, m.shoulders_px, warn, mirror)
                if debug:
                    U.draw_axes(vis, m.R, m.nose_px, mirror)
                canvas = ui.render_live(U.fit_canvas(vis), flow, s, now, m, use_pose=use_pose,
                                        debug=dbg)
            perf.add("ui", 1000 * (time.perf_counter() - a))

            if shots:
                shots.update(flow, screen, canvas)

            if args.headless:
                if is_video and flow.phase == "result":
                    break
                continue

            a = time.perf_counter()
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            perf.add("show", 1000 * (time.perf_counter() - a))
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            # keyboard + mouse clicks -> list of key commands
            cmds = []
            if key != 255:
                cmds.append("esc" if key == 27 else (chr(key).lower() if key < 128 else "?"))
            while clicks:
                x, y = clicks.pop(0)
                if screen == "history":
                    cmds.append("back")             # click anywhere: back
                else:
                    bid = ui.hit(x, y)
                    if bid:
                        cmds.append(BUTTON_KEYS[bid])
            quit_app = False
            for ch in cmds:
                if screen == "history":       # any key / click: back
                    screen = "live"
                    continue
                if ch in ("esc", "q"):
                    quit_app = True
                    break
                if ch == "d":
                    debug = not debug
                    continue
                if ch == "m":
                    if audio:
                        audio.toggle()
                        ui.sound_on = audio.on if audio.available else None
                    continue
                flow, screen, hist_canvas, fullscreen = handle_key(
                    ch, flow, proc, now, screen, hist_canvas, fullscreen, ui, tr, args)
            if quit_app:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if shots and shots.prev is not None and shots.prev_key and shots.prev_key[0] != "result":
            pk = shots.prev_key
            shots._save(pk, shots.prev, U.MOVEMENTS[pk[1]].key if pk[1] < len(U.MOVEMENTS) else "")
        print(perf.summary(source, tracker))
        source.release()
        tracker.close()
        if audio:
            audio.close()
        if logger:
            logger.close()
        if not args.headless:
            cv2.destroyAllWindows()

    if is_video and not flow.finished:
        print(f"Video ended in phase '{flow.phase}' (movement {flow.idx + 1}).")
        if flow.results:
            print_summary(flow)
    return 0


def handle_key(ch, flow, proc, now, screen, hist_canvas, fullscreen, ui, tr, args):
    """Apply one key command (from the keyboard or an on-screen button).

    Returns the (possibly new) flow, screen, history canvas and fullscreen state.
    """
    if ch == "l":
        tr.toggle()
    elif ch == "f":
        fullscreen = not fullscreen
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    elif ch == " ":
        if flow.phase == "home":
            flow.start(now)
        elif flow.phase == "result":
            flow = Flow(proc)
        else:
            flow.next(now)
    elif ch == "s":
        flow.skip(now)
    elif ch == "c":
        if flow.phase in ("home", "result"):
            flow = Flow(proc)
            flow.start(now)
        else:   # recalibrate, then continue with the current movement
            flow.recorder = None
            flow._start_calib(now)
    elif ch == "r":
        flow = Flow(proc)
        flow.start(now)
    elif ch == "h" and flow.phase in ("home", "result"):
        hist_canvas = ui.render_history(storage.load_sessions(args.user))
        screen = "history"
    return flow, screen, hist_canvas, fullscreen


if __name__ == "__main__":
    sys.exit(main())
