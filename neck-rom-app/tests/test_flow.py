"""Run the guided Flow with a simulated person (no camera needed).

The simulated person behaves like an older adult: they read the instruction,
start moving `reaction` seconds after it appears, move slowly to their maximum,
hold until the app says "return", then come back. The measurement must start
when THEY start, not on a fixed timer.
"""
import math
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
SHOULDER_W0 = 300.0                     # 2D shoulder width in pixels at rest
TOO_FAR_FACE_H = 0.12                   # tracker.py: face_h_frac (/ image height) < 0.12


def ramp(x):
    return min(1.0, max(0.0, x))


class Person:
    """Reactive simulated person.

    plan(mv_key) -> list of (t_rel, amount) keyframes relative to the moment the
    instruction appeared (amount in the movement's direction, degrees). After
    the last keyframe the person holds until the app switches to "return",
    then comes back to 0 in `ramp_s` seconds.

    trunk_extra: real trunk movement per key (head = neck + trunk); for rotations
        the 2D shoulder width narrows by cos(trunk) as it would on camera.
    pose_drift: fake trunk angle (fraction of the head angle) on the movement's
        trunk axis, WITHOUT any change of shoulder width -- the MediaPipe Pose
        artifact where shoulder depth follows the head.
    face_height: face_h_frac reported by the tracker (< TOO_FAR_FACE_H -> "too far").
    drop_every: every n-th frame during measure has no face (to count rejections).
    """

    def __init__(self, target=TARGET, reaction=3.0, ramp_s=1.5, trunk_extra=None,
                 no_trunk=False, plan=None, noise=0.0, seed=0, pose_drift=0.0,
                 face_height=0.35, drop_every=0):
        self.target, self.reaction, self.ramp_s = target, reaction, ramp_s
        self.trunk_extra = {"rot_left": 20.0} if trunk_extra is None else trunk_extra
        self.no_trunk = no_trunk
        self.plan = plan
        self.noise = noise
        self.rng = random.Random(seed)
        self.pose_drift, self.face_height, self.drop_every = pose_drift, face_height, drop_every
        self._frame = 0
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
        self._frame += 1
        if self.drop_every and flow.phase == "measure" and self._frame % self.drop_every == 0:
            return Measurement(face_found=False, quality_msg="q_no_face")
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
        trunk, width = None, None
        if not self.no_trunk:
            ty, troll = TRUNK_SEAT
            fake = self.pose_drift * self.amount
            if mv is not None and mv.comp_axis == "yaw":
                ty += mv.sign * (trunk_amount + fake)
            elif mv is not None and mv.comp_axis == "roll":
                troll += mv.sign * (trunk_amount + fake)
            trunk = (ty, troll)
            real_yaw = trunk_amount if (mv is not None and mv.comp_axis == "yaw") else 0.0
            width = SHOULDER_W0 * math.cos(math.radians(real_yaw))
        too_far = self.face_height < TOO_FAR_FACE_H
        return Measurement(face_found=True, R=R, nose_px=(320, 240), eye_dist_frac=0.15,
                           face_h_frac=self.face_height, trunk=trunk, shoulder_w=width,
                           quality_msg="q_too_far" if too_far else None)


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
        assert res[key].rom == res[key].rom_head, key   # no compensation -> rom = head
        assert res[key].rejected == {}, key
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


# ---- trunk compensation guards ----------------------------------------------
def test_small_pose_drift_is_ignored():
    """Fake trunk angle of 15% of the head angle (6 deg) stays inside the deadband."""
    flow = run_flow(Person(trunk_extra={}, pose_drift=0.15))
    for r in flow.results:
        assert r.compensation is False, r.key
        assert r.rom == r.rom_head == pytest.approx(TARGET, abs=1.5), r.key


def test_head_only_rotation_with_pose_drift_is_not_compensation():
    """Pose reports a 20 deg trunk turn but the 2D shoulder width does not change."""
    flow = run_flow(Person(trunk_extra={}, pose_drift=0.5))
    res = {r.key: r for r in flow.results}
    for key in ("rot_left", "rot_right"):
        r = res[key]
        assert r.max_trunk_raw == pytest.approx(20, abs=1.5), key
        assert r.max_trunk == 0.0, key
        assert r.compensation is False, key
        assert r.rom == r.rom_head == pytest.approx(TARGET, abs=1.5), key
    # tilts have no width check, but never lose more than half of the head angle
    for key in ("tilt_left", "tilt_right"):
        r = res[key]
        assert r.rom_neck >= 0.5 * r.rom_head - 0.5, key


def test_trunk_subtraction_is_capped_at_half_the_head_angle():
    flow = run_flow(Person(trunk_extra={"rot_left": 60.0}))       # head 100 = neck 40 + trunk 60
    rl = next(r for r in flow.results if r.key == "rot_left")
    assert rl.compensation is True
    assert rl.rom_head == pytest.approx(100, abs=1.5)
    assert rl.rom == rl.rom_neck == pytest.approx(50, abs=1.5)


def _measure_rot_left(head_yaw, trunk_yaw, shoulders_narrow):
    """Calibrate with shoulder_w=300 px, then hold rot_left at the given pose.

    shoulders_narrow: True -> shoulder_w = 300*cos(trunk yaw) (real trunk turn);
    False -> shoulder_w stays 300 (Pose trunk angle is an artifact of the head).
    Angles ramp in over 1 s (to stay below the outlier-jump check), then hold 3 s.
    """
    neutral = Measurement(face_found=True, R=R_SEAT, nose_px=(320, 240), face_h_frac=0.35,
                          trunk=TRUNK_SEAT, shoulder_w=300.0)
    flow = S.Flow(S.AngleProcessor())
    t = 0.0
    flow.start(t)
    while flow.phase in ("calib_prep", "calib"):
        flow.update(neutral, t)
        t += 1 / FPS
    assert flow.proc.width0 == pytest.approx(300.0)
    while flow.movement.key != "rot_left":
        flow.skip(t)
    flow.next(t)                                   # prep -> measure
    flow.update(neutral, t)
    assert flow.phase == "measure" and flow.movement.key == "rot_left"
    t0 = t
    while t - t0 < 4.0:
        k = min(1.0, (t - t0) / 1.0)
        sw = 300.0 * math.cos(math.radians(trunk_yaw * k)) if shoulders_narrow else 300.0
        m = Measurement(face_found=True, R=R_SEAT @ g.matrix_from_angles(head_yaw * k, 0, 0),
                        nose_px=(320, 240), face_h_frac=0.35,
                        trunk=(TRUNK_SEAT[0] + trunk_yaw * k, TRUNK_SEAT[1]), shoulder_w=sw)
        t += 1 / FPS
        flow.update(m, t)
    flow.next(t)                                   # end the measurement
    return flow.results[-1]


def test_real_trunk_rotation_narrows_shoulders_and_is_compensation():
    # head 60 = neck 40 + trunk 20; shoulders narrow to 300*cos(20deg) px
    r = _measure_rot_left(60.0, 20.0, shoulders_narrow=True)
    assert r.compensation is True
    assert r.max_trunk == pytest.approx(20, abs=1.5)
    assert r.rom == r.rom_neck == pytest.approx(40, abs=1.5)


def test_head_only_rotation_keeps_shoulder_width_and_is_not_compensation():
    # Pose reports trunk yaw 20 deg, but the 2D shoulder width stays at 300 px
    r = _measure_rot_left(40.0, 20.0, shoulders_narrow=False)
    assert r.max_trunk_raw == pytest.approx(20, abs=1.5)
    assert r.max_trunk == 0.0
    assert r.compensation is False
    assert r.rom == r.rom_head == pytest.approx(40, abs=1.5)


def test_too_far_is_a_hint_not_a_rejection():
    flow = run_flow(Person(trunk_extra={}, face_height=0.08))
    assert flow.finished
    for r in flow.results:
        assert r.valid_frames > 40 and r.rejected == {}, r.key
        assert r.rom == pytest.approx(TARGET, abs=1.5), r.key
    s = S.AngleProcessor().update(Person(face_height=0.08).measurement(flow, 0.0), 0.0)
    assert s.valid and s.hint == "q_too_far"


def test_rejected_frames_are_counted_per_reason():
    flow = run_flow(Person(drop_every=10))
    assert flow.finished
    for r in flow.results:
        n = r.rejected.get("q_no_face", 0)
        assert n >= 5, r.key           # ~3 s of measuring at 30 fps, 1 frame in 10 dropped
        assert r.valid_frames + sum(r.rejected.values()) == r.total_frames, r.key
    assert "rejected" in flow.to_dict()["results"][0]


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
