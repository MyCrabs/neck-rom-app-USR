"""Run the guided Flow with a simulated person (no camera needed).

The simulated person behaves like an older adult: they read the instruction,
start moving `reaction` seconds after it appears, move slowly to their maximum,
hold until the app says "return", then come back. The measurement must start
when THEY start, not on a fixed timer.
"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neck_rom import geometry as g  # noqa: E402
from neck_rom import session as S  # noqa: E402
from neck_rom.tracker import Measurement  # noqa: E402

FPS = 30.0
TARGET = 40.0
R_SEAT = g.rot_y(6) @ g.rot_x(-4)      # person not exactly facing the camera
TRUNK_SEAT = (3.0, -2.0)                # absolute shoulder angles at rest


def ramp(x):
    return min(1.0, max(0.0, x))


class Person:
    """Reactive simulated person.

    plan(mv_key) -> list of (t_rel, amount) keyframes relative to the moment the
    instruction appeared (amount in the movement's direction, degrees). After
    the last keyframe the person holds until the app switches to "return",
    then comes back to 0 in `ramp_s` seconds.
    """

    def __init__(self, target=TARGET, reaction=3.0, ramp_s=1.5, trunk_extra=None,
                 no_trunk=False, plan=None, noise=0.0, seed=0):
        self.target, self.reaction, self.ramp_s = target, reaction, ramp_s
        self.trunk_extra = {"rot_left": 20.0} if trunk_extra is None else trunk_extra
        self.no_trunk = no_trunk
        self.plan = plan
        self.noise = noise
        self.rng = random.Random(seed)
        self.idx, self.t_instr, self.t_ret, self.at_ret = None, None, None, 0.0
        self.amount = 0.0

    def keyframes(self, key):
        if self.plan is not None:
            return self.plan(key)
        a = self.target + self.trunk_extra.get(key, 0.0)
        return [(self.reaction, 0.0), (self.reaction + self.ramp_s, a)]

    def _scripted(self, key, tr):
        kf = self.keyframes(key)
        if not kf or tr <= kf[0][0]:
            return kf[0][1] if kf and tr >= kf[0][0] else 0.0
        for (t0, a0), (t1, a1) in zip(kf, kf[1:]):
            if tr <= t1:
                return a0 + (a1 - a0) * ramp((tr - t0) / (t1 - t0))
        return kf[-1][1]

    def measurement(self, flow, t):
        mv = flow.movement
        if flow.phase in ("prep", "measure", "return") and mv is not None:
            if self.idx != flow.idx:                  # a new instruction appeared
                self.idx, self.t_instr, self.t_ret = flow.idx, t, None
            if flow.phase == "return":
                if self.t_ret is None:
                    self.t_ret, self.at_ret = t, self.amount
                self.amount = self.at_ret * (1 - ramp((t - self.t_ret) / self.ramp_s))
            else:
                self.amount = self._scripted(mv.key, t - self.t_instr)
        else:
            self.amount = 0.0
        amount = self.amount + (self.rng.uniform(-self.noise, self.noise) if self.noise else 0.0)
        a = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        trunk_amount = 0.0
        if mv is not None and flow.phase in ("prep", "measure", "return"):
            a[mv.axis] = mv.sign * amount
            extra = self.trunk_extra.get(mv.key, 0.0)
            full = self.target + extra
            if extra and full:
                trunk_amount = extra * self.amount / full    # head = neck + trunk
        R = R_SEAT @ g.matrix_from_angles(a["yaw"], a["pitch"], a["roll"])
        trunk = None
        if not self.no_trunk:
            ty, troll = TRUNK_SEAT
            if mv is not None and mv.comp_axis == "yaw":
                ty += mv.sign * trunk_amount
            elif mv is not None and mv.comp_axis == "roll":
                troll += mv.sign * trunk_amount
            trunk = (ty, troll)
        return Measurement(face_found=True, R=R, nose_px=(320, 240), eye_dist_frac=0.15, trunk=trunk)


def run_flow(person=None, fps=FPS, until_results=None, t_max=400.0, trace=None):
    person = person or Person()
    flow = S.Flow(S.AngleProcessor())
    t, k, started = 0.0, 0, False
    while t < t_max and not flow.finished:
        if not started and t >= 0.5:
            flow.start(t)
            started = True
        flow.update(person.measurement(flow, t), t)
        if trace is not None:
            trace.append((t, flow.phase, flow.reminder, flow.wrong_dir, flow.message))
        if until_results and len(flow.results) >= until_results:
            break
        k += 1
        t = k / fps
    return flow


def first(flow, key):
    return next(r for r in flow.results if r.key == key)


# ---- full flow ---------------------------------------------------------------
def test_full_flow_with_trunk_compensation():
    flow = run_flow()
    assert flow.finished
    assert flow.proc.trunk0 is not None
    res = {r.key: r for r in flow.results}
    assert list(res) == [m.key for m in S.MOVEMENTS]
    for key, r in res.items():
        assert not r.skipped and not r.no_motion, key
        assert r.rom == pytest.approx(TARGET, abs=1.5), key
        assert r.end_reason == "hold", key
        assert r.wait_s == pytest.approx(3.0 + 0.4, abs=0.5), key   # starts when THEY start
        assert r.valid_frames > 40
    rl = res["rot_left"]
    assert rl.compensation is True
    assert rl.rom_head == pytest.approx(60, abs=1.5)
    assert rl.rom_neck == pytest.approx(40, abs=1.5)
    assert rl.max_trunk == pytest.approx(20, abs=1.5)
    for key in ("flexion", "extension", "tilt_left", "tilt_right", "rot_right"):
        assert res[key].compensation is False, key
    # flexion / extension have no trunk compensation axis
    assert res["flexion"].rom_neck is None and res["extension"].rom_neck is None
    d = flow.to_dict()
    assert len(d["results"]) == 6 and d["trunk_calibrated"] is True
    assert d["results"][0]["wait_s"] is not None and d["results"][0]["end_reason"] == "hold"


def test_flow_without_shoulders_reports_head_rom():
    flow = run_flow(Person(no_trunk=True))
    assert flow.finished and flow.proc.trunk0 is None
    rl = first(flow, "rot_left")
    assert rl.rom_neck is None
    assert rl.rom == rl.rom_head == pytest.approx(60, abs=1.5)


# ---- the measurement starts with the movement -----------------------------------
def test_slow_reader_is_measured_fully():
    """Starts 9 s after the instruction: the old fixed 3 s + 7 s window would
    have caught only the first second of the movement."""
    flow = run_flow(Person(reaction=9.0, ramp_s=3.0), until_results=1)
    r = first(flow, "flexion")
    assert r.rom == pytest.approx(TARGET, abs=1.5)
    assert r.wait_s == pytest.approx(9.0 + 0.6, abs=0.6)


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_same_result_at_any_fps(fps):
    flow = run_flow(Person(reaction=4.0), fps=fps)
    assert flow.finished
    ref = {r.key: r for r in run_flow(Person(reaction=4.0), fps=30.0).results}
    for r in flow.results:
        assert r.rom == pytest.approx(ref[r.key].rom, abs=1.0), (fps, r.key)
        assert r.wait_s == pytest.approx(ref[r.key].wait_s, abs=0.15), (fps, r.key)
        assert r.end_reason == "hold"


def test_no_movement_reminds_then_moves_on():
    trace = []
    flow = run_flow(Person(plan=lambda key: [] if key == "flexion" else None or
                           [(2.0, 0.0), (3.5, TARGET)]), until_results=2, trace=trace)
    fl = first(flow, "flexion")
    assert fl.no_motion and fl.rom is None and fl.end_reason == "no_motion"
    prep = [(t, rem) for t, ph, rem, *_ in trace if ph == "prep"]
    t0 = prep[0][0]
    assert not any(rem for t, rem in prep if t - t0 < S.T_REMIND - 0.05)
    assert any(rem for t, rem in prep if t - t0 > S.T_REMIND + 0.05)
    # roughly T_WAIT_MAX later the next movement is measured normally
    ext = first(flow, "extension")
    assert ext.rom == pytest.approx(TARGET, abs=1.5)


def test_wrong_direction_does_not_start_and_is_flagged():
    trace = []
    flow = run_flow(Person(plan=lambda key: [(2.0, 0.0), (3.0, -25.0)]), until_results=1,
                    trace=trace)
    assert any(wd for _, ph, _, wd, _ in trace if ph == "prep")
    r = first(flow, "flexion")
    assert r.no_motion


def test_noise_alone_does_not_start_the_measurement():
    flow = run_flow(Person(plan=lambda key: [], noise=2.5), until_results=1)
    assert first(flow, "flexion").no_motion


# ---- how a measurement ends ------------------------------------------------------
def test_false_start_waits_again_then_measures_the_real_movement():
    """A quick glance down (9 deg, straight back) must not end the measurement."""
    def plan(key):
        return [(2.0, 0.0), (2.4, 9.0), (2.8, 0.0), (6.0, 0.0), (7.5, TARGET)]
    trace = []
    flow = run_flow(Person(plan=plan), until_results=1, trace=trace)
    assert any(msg == "msg_again" for *_, msg in trace)
    r = first(flow, "flexion")
    assert r.rom == pytest.approx(TARGET, abs=1.5)
    assert r.end_reason == "hold"
    assert r.wait_s == pytest.approx(6.4, abs=0.6)   # the wait clock was not reset


def test_small_held_movement_is_recorded():
    """A very stiff neck: only 9 deg, but held still -> that IS the result."""
    flow = run_flow(Person(plan=lambda key: [(2.0, 0.0), (3.0, 9.0)]), until_results=1)
    r = first(flow, "flexion")
    assert r.rom == pytest.approx(9.0, abs=1.0) and r.end_reason == "hold"


def test_only_small_glances_keep_the_best_one():
    def plan(key):
        return [(2.0, 0.0), (2.5, 9.0), (3.0, 0.0), (6.0, 0.0), (6.5, 11.0), (7.0, 0.0),
                (10.0, 0.0), (10.5, 8.0), (11.0, 0.0)]
    trace = []
    flow = run_flow(Person(plan=plan), until_results=1, trace=trace)
    assert sum(1 for a, b in zip(trace, trace[1:]) if a[1] == "measure" and b[1] == "prep") == 3
    r = first(flow, "flexion")
    assert r.end_reason == "small" and r.rom == pytest.approx(11.0, abs=1.0)
    assert r.wait_s == pytest.approx(6.3, abs=0.4)


def test_coming_straight_back_ends_the_measurement():
    def plan(key):
        return [(2.0, 0.0), (3.5, TARGET), (4.0, 0.0)]     # no hold at all
    flow = run_flow(Person(plan=plan), until_results=1)
    r = first(flow, "flexion")
    assert r.end_reason == "returned"
    assert r.rom == pytest.approx(TARGET, abs=3.0)


def test_slow_creep_keeps_the_window_open():
    """Moving on slowly (more than PEAK_EPS_DEG per T_HOLD) is not 'holding'."""
    def plan(key):
        return [(2.0, 0.0), (3.0, 15.0), (9.0, 45.0)]        # +5 deg/s after 15 deg
    flow = run_flow(Person(plan=plan), until_results=1)
    r = first(flow, "flexion")
    assert r.rom == pytest.approx(45.0, abs=1.5) and r.end_reason == "hold"


# ---- controls ------------------------------------------------------------------
def calibrate(flow, person, t=0.0):
    flow.start(t)
    while flow.phase in ("calib_prep", "calib"):
        flow.update(person.measurement(flow, t), t)
        t += 1 / FPS
    return t


def test_skip_and_next():
    person = Person(plan=lambda key: [])
    flow = S.Flow(S.AngleProcessor())
    t = calibrate(flow, person)
    assert flow.phase == "prep"
    flow.skip(t)                       # skip flexion
    assert flow.results[-1].skipped and flow.idx == 1
    flow.update(person.measurement(flow, t), t)
    flow.next(t)                       # SPACE in prep -> start measuring now
    assert flow.phase == "measure" and flow.recorder.manual
    for _ in range(int(2 * FPS)):      # head still: a manual start is not a false start
        t += 1 / FPS
        flow.update(person.measurement(flow, t), t)
    assert flow.phase == "measure"
    flow.next(t)                       # SPACE in measure -> end now
    assert flow.phase == "return" and flow.results[-1].end_reason == "manual"
    flow.next(t)                       # SPACE in return -> next movement
    assert flow.phase == "prep" and flow.idx == 2


def test_calibration_retries_when_face_missing():
    flow = S.Flow(S.AngleProcessor())
    t = 0.0
    flow.start(t)
    for _ in range(int(6 * FPS)):
        flow.update(Measurement(face_found=False, quality_msg="q_no_face"), t)
        t += 1 / FPS
    assert flow.phase in ("calib_prep", "calib")
    assert flow.message == "msg_calib_noface"
    assert not flow.proc.calibrated
