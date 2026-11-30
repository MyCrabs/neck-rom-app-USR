"""Measurement logic: calibration, smoothing, guided 6-movement flow, ROM.

This module has no UI code so it can be unit-tested without a camera.
All timings are in SECONDS (never frame counts), so the flow behaves the same
at 15, 30 or 60 fps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import geometry as g
from .filters import OneEuro

AXES = ("yaw", "pitch", "roll")


@dataclass(frozen=True)
class Movement:
    key: str          # id, also the i18n key
    axis: str         # "yaw" | "pitch" | "roll"
    sign: int         # +1: ROM = theta - theta0 ; -1: ROM = theta0 - theta
    ref: float        # common adult reference value (deg), see README
    comp_axis: str | None  # trunk axis used for compensation (None = not measured)


# Order follows the guided flow. Signs follow spec section 4.3.
MOVEMENTS = [
    Movement("flexion", "pitch", -1, 50.0, None),
    Movement("extension", "pitch", +1, 60.0, None),
    Movement("tilt_left", "roll", +1, 45.0, "roll"),
    Movement("tilt_right", "roll", -1, 45.0, "roll"),
    Movement("rot_left", "yaw", +1, 80.0, "yaw"),
    Movement("rot_right", "yaw", -1, 80.0, "yaw"),
]

# ---- calibration (seconds) ---------------------------------------------------
T_CALIB_PREP = 3.0
T_CALIB = 2.0

# ---- motion-triggered measurement --------------------------------------------
# Older adults often read the instruction slowly, so the measurement does not run
# on a fixed timer: it starts when the head really starts moving the right way.
START_DEG = 6.0          # head moved this far in the asked direction ...
T_START_HOLD = 0.2       # ... for this long (s) -> the measurement starts
WRONG_DIR_DEG = 10.0     # this far the other way -> "other direction" hint
T_REMIND = 10.0          # no movement yet after this long (s) -> reminder (the spoken
                         # instruction itself takes 3-5 s, then leave time to start)
T_WAIT_MAX = 20.0        # still nothing -> record "no movement" and go on
PEAK_EPS_DEG = 1.0       # the maximum has to grow by this much to count as "still moving"
T_HOLD = 1.5             # no new maximum for this long (s) -> held still at the end: done
RETURNED_FRAC = 0.5      # back below half of the maximum -> came back early: done
FALSE_START_DEG = 12.0   # a smaller movement that goes straight back (a glance at the
                         # keyboard, a fidget) is not the measurement: wait again
T_MEASURE_MAX = 12.0     # safety cap for one measurement (s)
NEUTRAL_DEG = 8.0        # return phase: head this close to the start position ...
T_NEUTRAL_HOLD = 0.4     # ... for this long (s) -> next movement
T_RETURN_MIN = 1.5       # show "well done" + the value at least this long (s)
T_RETURN_MAX = 6.0       # ... and at most this long

COMP_THRESHOLD_DEG = 10.0      # trunk moved more than this -> compensation warning
COMP_MIN_FRAMES = 5            # ... for at least this many frames -> compensation detected
# MediaPipe Pose infers shoulder depth partly from the head, so a head-only turn
# makes the shoulder angles drift 15-30 deg. The guards below reject that.
TRUNK_DEADBAND_DEG = 8.0       # trunk angles below this are treated as 0
TRUNK_MAX_FRAC = 0.5           # never subtract more than this fraction of the head angle
WIDTH_TOL = 0.02               # tolerance on the 2D shoulder-width check for rotation
JUMP_REJECT_DEG = 35.0        # one-frame jump larger than this -> outlier frame
CALIB_MAX_STD_DEG = 3.0        # head must be still during calibration
MIN_VALID_FRAMES = 8


@dataclass
class Sample:
    t: float
    valid: bool
    head: dict | None = None        # filtered relative angles {yaw,pitch,roll}
    head_raw: dict | None = None    # unfiltered relative angles
    trunk: dict | None = None       # filtered relative trunk {yaw, roll}
    shoulder_ratio: float | None = None  # 2D shoulder width / width at calibration
    reason: str | None = None       # i18n key when invalid
    hint: str | None = None         # i18n key shown on valid frames (e.g. "q_too_far")


class AngleProcessor:
    """Turns raw per-frame measurements into calibrated, filtered angles."""

    def __init__(self):
        self.R0 = None
        self.trunk0 = None
        self.width0 = None
        self._f = {k: OneEuro(min_cutoff=1.2, beta=0.03) for k in AXES}
        self._ft = {k: OneEuro(min_cutoff=1.0, beta=0.02) for k in ("yaw", "roll")}
        self._fw = OneEuro(min_cutoff=1.0, beta=0.0)
        self._prev = None
        self._rejects = 0

    @property
    def calibrated(self) -> bool:
        return self.R0 is not None

    def reset_filters(self):
        for f in list(self._f.values()) + list(self._ft.values()) + [self._fw]:
            f.reset()
        self._prev, self._rejects = None, 0

    def set_calibration(self, R0, trunk0, width0=None):
        self.R0, self.trunk0, self.width0 = R0, trunk0, width0
        self.reset_filters()

    def update(self, m, t: float) -> Sample:
        if not m.face_found or m.R is None:
            return Sample(t, False, reason=m.quality_msg or "q_no_face")
        # too far is only a hint: the frame is still measured
        hint = "q_too_far" if m.quality_msg == "q_too_far" else None

        if self.R0 is not None:
            y, p, r = g.relative_angles(m.R, self.R0)
        else:
            y, p, r = g.angles_from_matrix(m.R)
        raw = {"yaw": y, "pitch": p, "roll": r}

        # outlier rejection: sudden jumps are almost always landmark failures
        if self._prev is not None and self._rejects < 5:
            jump = max(abs(raw[k] - self._prev[k]) for k in AXES)
            if jump > JUMP_REJECT_DEG:
                self._rejects += 1
                return Sample(t, False, head_raw=raw, reason="q_unstable", hint=hint)
        self._rejects = 0

        head = {k: self._f[k](raw[k], t) for k in AXES}
        self._prev = head

        trunk, ratio = None, None
        if m.trunk is not None:
            ty, tr = m.trunk
            if self.trunk0 is not None:
                ty, tr = g.wrap_deg(ty - self.trunk0[0]), g.wrap_deg(tr - self.trunk0[1])
            trunk = {"yaw": self._ft["yaw"](ty, t), "roll": self._ft["roll"](tr, t)}
            sw = m.shoulder_w   # pixels; only the ratio to calibration is used
            if sw is not None and self.width0:
                ratio = self._fw(sw / self.width0, t)
        return Sample(t, True, head=head, head_raw=raw, trunk=trunk,
                      shoulder_ratio=ratio, hint=hint)


@dataclass
class MovementResult:
    key: str
    rom_head: float | None = None       # max head angle (filtered), = paper's ROM
    rom_head_raw: float | None = None   # max of unfiltered angle (for ablation)
    rom_neck: float | None = None       # max (head - trunk) = compensated neck ROM
    max_trunk: float | None = None      # largest trunk movement actually subtracted
    max_trunk_raw: float | None = None  # largest Pose trunk angle before the guards
    compensation: bool = False
    valid_frames: int = 0
    total_frames: int = 0
    trunk_frames: int = 0
    comp_frames: int = 0                # frames with confirmed trunk > COMP_THRESHOLD_DEG
    rejected: dict = field(default_factory=dict)   # rejection reason -> frame count
    skipped: bool = False
    no_motion: bool = False             # no movement detected within T_WAIT_MAX
    wait_s: float | None = None         # instruction shown -> movement started (s)
    end_reason: str | None = None       # hold | returned | timeout | manual | small | no_motion

    @property
    def rom(self) -> float | None:
        """Value to report: neck (head - trunk) only if compensation was detected."""
        if self.compensation and self.rom_neck is not None:
            return self.rom_neck
        return self.rom_head

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["rom"] = self.rom
        return d


class MovementRecorder:
    """Collects the samples of ONE movement window and keeps the maximum."""

    def __init__(self, mv: Movement, t_start: float = 0.0, manual: bool = False):
        self.mv = mv
        self.res = MovementResult(mv.key)
        self.t_start = t_start
        self.manual = manual     # started with SPACE / Next instead of by the movement
        self.t_peak = t_start    # last time the maximum grew by >= PEAK_EPS_DEG
        self._peak_mark = None
        self.current = None      # current directional head angle
        self.current_neck = None
        self.trunk_now = None
        self.wrong_dir = False

    @property
    def peak(self) -> float | None:
        """Largest directional head angle so far (drives the timing)."""
        return self.res.rom_head

    @property
    def live_max(self) -> float | None:
        """The maximum to show while measuring: neck (trunk removed) once trunk
        compensation is confirmed, else head (same rule as MovementResult.rom)."""
        if self.res.compensation and self.res.rom_neck is not None:
            return self.res.rom_neck
        return self.res.rom_head

    def hold_time(self, t: float) -> float:
        """How long the maximum has not grown (0 until the head really moved)."""
        if self.peak is None or self.peak < START_DEG:
            return 0.0
        return max(0.0, t - self.t_peak)

    def add(self, s: Sample):
        mv, res = self.mv, self.res
        res.total_frames += 1
        if not s.valid:
            key = s.reason or "unknown"
            res.rejected[key] = res.rejected.get(key, 0) + 1
            return
        res.valid_frames += 1
        head = mv.sign * s.head[mv.axis]
        raw = mv.sign * s.head_raw[mv.axis]
        self.current = head
        self.wrong_dir = head < -12.0
        res.rom_head = head if res.rom_head is None else max(res.rom_head, head)
        res.rom_head_raw = raw if res.rom_head_raw is None else max(res.rom_head_raw, raw)
        if self._peak_mark is None or head >= self._peak_mark + PEAK_EPS_DEG:
            self._peak_mark, self.t_peak = head, s.t
        self.trunk_now = None
        self.current_neck = None
        if mv.comp_axis and s.trunk is not None:
            raw_trunk = mv.sign * s.trunk[mv.comp_axis]
            trunk = self._confirmed_trunk(raw_trunk, head, s.shoulder_ratio)
            neck = head - trunk
            self.trunk_now, self.current_neck = trunk, neck
            res.trunk_frames += 1
            res.max_trunk_raw = (raw_trunk if res.max_trunk_raw is None
                                 else max(res.max_trunk_raw, raw_trunk))
            res.max_trunk = trunk if res.max_trunk is None else max(res.max_trunk, trunk)
            res.rom_neck = neck if res.rom_neck is None else max(res.rom_neck, neck)
            if trunk > COMP_THRESHOLD_DEG:
                res.comp_frames += 1
                if res.comp_frames >= COMP_MIN_FRAMES:
                    res.compensation = True

    def _confirmed_trunk(self, trunk: float, head: float, ratio: float | None) -> float:
        """Trunk angle that is safe to subtract from the head angle (>= 0)."""
        if trunk < TRUNK_DEADBAND_DEG:
            return 0.0
        if self.mv.comp_axis == "yaw":
            # A real trunk turn also narrows the 2D shoulder line (width ~ cos).
            # Count only as much rotation as that narrowing supports; a width
            # change within WIDTH_TOL counts as none. Using the width-implied
            # angle (not an on/off gate) keeps one lagging frame from dropping
            # the trunk to 0 and making rom_neck jump to the full head angle.
            if ratio is None or ratio > 1.0 - WIDTH_TOL:
                return 0.0
            trunk = min(trunk, math.degrees(math.acos(max(0.0, ratio))))
            if trunk < TRUNK_DEADBAND_DEG:
                return 0.0
        return min(trunk, TRUNK_MAX_FRAC * max(head, 0.0))

    def finish(self) -> MovementResult:
        res = self.res
        if res.valid_frames < MIN_VALID_FRAMES:
            res.rom_head = res.rom_neck = None
        elif res.trunk_frames < 0.5 * res.valid_frames:
            res.rom_neck = None   # not enough shoulder data -> no compensation
        if res.rom_neck is None:
            res.compensation = False
        for k in ("rom_head", "rom_head_raw", "rom_neck", "max_trunk", "max_trunk_raw"):
            v = getattr(res, k)
            if v is not None:
                setattr(res, k, round(float(max(0.0, v) if k.startswith("rom") else v), 1))
        return res


class Flow:
    """Guided measurement state machine.

    phases: home -> calib_prep -> calib -> (prep -> measure -> return) x 6 -> result

      prep    instruction + arrow; WAITS until the head starts moving the asked
              way (>= START_DEG for T_START_HOLD). Reminder after T_REMIND,
              "no movement" after T_WAIT_MAX. SPACE starts measuring by hand.
      measure opened by the movement itself. Ends when the maximum has been
              held for T_HOLD, or the head came back below RETURNED_FRAC of
              it, or after T_MEASURE_MAX. A small movement that goes straight
              back (< FALSE_START_DEG) is a false start: back to prep (its
              maximum is kept in case nothing better comes).
      return  "well done"; ends when the head is back near the start position
              (after at least T_RETURN_MIN, at most T_RETURN_MAX).
    """

    def __init__(self, proc: AngleProcessor):
        self.proc = proc
        self.phase = "home"
        self.t_phase = 0.0
        self.idx = 0
        self.results: list[MovementResult] = []
        self.recorder: MovementRecorder | None = None
        self.message: str | None = None   # transient i18n key
        self._calib_R, self._calib_trunk, self._calib_abs, self._calib_width = [], [], [], []
        self.started_at: datetime | None = None
        self.finished = False
        # prep / return state
        self.reminder = False
        self.wrong_dir = False
        self._prep_t0 = 0.0
        self._above_since = None
        self._pending: list[Sample] = []
        self._neutral_since = None
        self._attempt: MovementRecorder | None = None   # best false start

    # ---- helpers -------------------------------------------------------
    @property
    def movement(self) -> Movement | None:
        return MOVEMENTS[self.idx] if self.idx < len(MOVEMENTS) else None

    def elapsed(self, t):
        return t - self.t_phase

    def duration(self):
        """Length of the fixed-time phases (the movement phases have none)."""
        return {"calib_prep": T_CALIB_PREP, "calib": T_CALIB}.get(self.phase)

    def directional(self, s: Sample | None) -> float | None:
        """Head angle in the direction of the current movement (None if no face)."""
        mv = self.movement
        if mv is None or s is None or not s.valid:
            return None
        return mv.sign * s.head[mv.axis]

    def _go(self, phase, t):
        self.phase, self.t_phase = phase, t

    # ---- controls ------------------------------------------------------
    def start(self, t):
        self.idx, self.results, self.finished = 0, [], False
        self.started_at = datetime.now()
        self.message = None
        self._start_calib(t)

    def _start_calib(self, t):
        self._calib_R, self._calib_trunk, self._calib_abs, self._calib_width = [], [], [], []
        self._go("calib_prep", t)

    def next(self, t):
        """SPACE / Next: skip the countdown, start measuring now, end the
        measurement now, or go on to the next movement."""
        if self.phase == "calib_prep":
            self.t_phase = t - 1e3   # makes the countdown expire on next update
        elif self.phase == "prep":
            self._start_measure(t, manual=True)
        elif self.phase == "measure":
            self._finish_movement(t, "manual")
        elif self.phase == "return":
            self._advance(t)

    def skip(self, t):
        if self.phase in ("prep", "measure", "return") and self.movement:
            if self.phase != "return":
                r = MovementResult(self.movement.key, skipped=True)
                self.results.append(r)
            self.recorder = None
            self._advance(t)

    # ---- per-frame update ----------------------------------------------
    def update(self, m, t) -> Sample:
        s = self.proc.update(m, t)
        ph, el = self.phase, self.elapsed(t)

        if ph == "calib_prep" and el >= T_CALIB_PREP:
            self._go("calib", t)
        elif ph == "calib":
            if s.valid and m.R is not None:
                self._calib_R.append(m.R)
                self._calib_abs.append(g.angles_from_matrix(m.R))
                if m.trunk is not None:
                    self._calib_trunk.append(m.trunk)
                    sw = m.shoulder_w
                    if sw:
                        self._calib_width.append(sw)
            if el >= T_CALIB:
                self._finish_calib(t)
        elif ph == "prep":
            self._update_prep(s, t, el)
        elif ph == "measure":
            self._update_measure(s, t)
        elif ph == "return":
            self._update_return(s, t, el)
        return s

    def _update_prep(self, s, t, el):
        d = self.directional(s)
        self.wrong_dir = d is not None and d <= -WRONG_DIR_DEG
        self.reminder = el >= T_REMIND
        if d is not None and d >= START_DEG:
            if self._above_since is None:
                self._above_since = t
                self._pending = []
            self._pending.append(s)
            if t - self._above_since >= T_START_HOLD:
                # the movement started at _above_since: those frames count too
                self._start_measure(self._above_since)
                for ps in self._pending:
                    self.recorder.add(ps)
                self._pending = []
                return
        else:
            self._above_since = None
            self._pending = []
        if el >= T_WAIT_MAX:
            if self._attempt is not None:     # only small movements: keep the best one
                self.recorder = self._attempt
                self._finish_movement(t, "small")
            else:
                self.results.append(MovementResult(self.movement.key, no_motion=True,
                                                   end_reason="no_motion"))
                self.recorder = None
                self._enter_return(t)

    def _start_measure(self, t, manual=False):
        self.recorder = MovementRecorder(self.movement, t, manual)
        self.recorder.res.wait_s = round(t - self._prep_t0, 2)
        self.message = None
        self.wrong_dir = False
        self._go("measure", t)

    def _update_measure(self, s, t):
        rec = self.recorder
        rec.add(s)
        peak = rec.peak if rec.peak is not None else 0.0
        d = self.directional(s)
        if d is not None and not rec.manual and peak < FALSE_START_DEG and d < START_DEG / 2:
            # false start: a small movement that went straight back -> wait again
            if self._attempt is None or peak > (self._attempt.peak or 0.0):
                self._attempt = rec
            self.recorder = None
            self.message = "msg_again"
            self._above_since, self._pending = None, []
            self._go("prep", self._prep_t0)       # the wait clock keeps running
            return
        if d is not None and peak >= FALSE_START_DEG and d <= RETURNED_FRAC * peak:
            self._finish_movement(t, "returned")
        elif rec.hold_time(t) >= T_HOLD:
            self._finish_movement(t, "hold")
        elif t - rec.t_start >= T_MEASURE_MAX:
            self._finish_movement(t, "timeout")

    def _update_return(self, s, t, el):
        mv = self.movement
        if s.valid and abs(s.head[mv.axis]) < NEUTRAL_DEG:
            if self._neutral_since is None:
                self._neutral_since = t
        else:
            self._neutral_since = None
        back = self._neutral_since is not None and t - self._neutral_since >= T_NEUTRAL_HOLD
        if (el >= T_RETURN_MIN and back) or el >= T_RETURN_MAX:
            self._advance(t)

    def _finish_calib(self, t):
        if len(self._calib_R) < MIN_VALID_FRAMES:
            self.message = "msg_calib_noface"
            self._start_calib(t)
            return
        std = np.std(np.array(self._calib_abs), axis=0).max()
        if std > CALIB_MAX_STD_DEG:
            self.message = "msg_calib_still"
            self._start_calib(t)
            return
        R0 = g.average_rotation(self._calib_R)
        trunk0 = None
        if len(self._calib_trunk) >= MIN_VALID_FRAMES // 2:
            trunk0 = tuple(np.median(np.array(self._calib_trunk), axis=0))
        width0 = None
        if len(self._calib_width) >= MIN_VALID_FRAMES // 2:
            width0 = float(np.median(self._calib_width))
        self.proc.set_calibration(R0, trunk0, width0)
        self.message = None
        self._enter_prep(t)

    def _enter_prep(self, t):
        self._go("prep", t)
        self._prep_t0 = t
        self._above_since, self._pending = None, []
        self._attempt = None
        self.reminder = self.wrong_dir = False
        self.message = None

    def _enter_return(self, t):
        self._go("return", t)
        self._neutral_since = None

    def _finish_movement(self, t, reason):
        res = self.recorder.finish()
        res.end_reason = reason
        self.results.append(res)
        self.recorder = None
        self._attempt = None
        self._enter_return(t)

    def _advance(self, t):
        self.idx += 1
        self.recorder = None
        if self.idx >= len(MOVEMENTS):
            self.finished = True
            self._go("result", t)
        else:
            self._enter_prep(t)

    def to_dict(self) -> dict:
        return {
            "started_at": (self.started_at or datetime.now()).isoformat(timespec="seconds"),
            "results": [r.to_dict() for r in self.results],
            "trunk_calibrated": self.proc.trunk0 is not None,
        }
