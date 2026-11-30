"""Voice guidance: when to speak (VoiceCues), playing (Player), the files, the beeps."""
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neck_rom import app as APP  # noqa: E402
from neck_rom import audio as A  # noqa: E402
from neck_rom import session as S  # noqa: E402
from neck_rom import ui as U  # noqa: E402
from neck_rom.i18n import STRINGS, T  # noqa: E402
from neck_rom.tracker import Measurement  # noqa: E402
from test_flow import TARGET, Person  # noqa: E402


def run_cues(person, until_results=None, fps=30.0, t_max=400.0):
    flow = S.Flow(S.AngleProcessor())
    cues = A.VoiceCues()
    log = []
    t, k, started = 0.0, 0, False
    while t < t_max and not flow.finished:
        if not started and t >= 0.5:
            flow.start(t)
            started = True
        flow.update(person.measurement(flow, t), t)
        for c in cues.update(flow, t):
            log.append((t, tuple(c.clips), c.interrupt))
        if until_results and len(flow.results) >= until_results:
            break
        k += 1
        t = k / fps
    if flow.finished:            # the result screen is shown on the next frame
        for c in cues.update(flow, t):
            log.append((t, tuple(c.clips), c.interrupt))
    return flow, log


def clips(log):
    return [c for _, c, _ in log if c]


# ---- when to speak ---------------------------------------------------------------
def test_full_session_says_every_step_in_order():
    flow, log = run_cues(Person())
    assert flow.finished
    expected = [("v_calib_prep",)]
    for mv in S.MOVEMENTS:
        expected += [("v_do_" + mv.key,), ("beep:start",)]
        if mv.key == "rot_left":                 # the simulated person turns the trunk too
            expected.append(("v_keep_shoulders",))
        expected.append(("beep:done", "v_done"))
    expected.append(("v_finished",))
    assert clips(log) == expected
    by = {c: (t, i) for t, c, i in log}
    assert by[("beep:start",)][1] and by[("beep:done", "v_done")][1]      # cut old speech
    assert by[("v_finished",)][1] is False                               # let "well done" finish
    # "well done" is not cut by the next instruction
    nxt = [i for _, c, i in log if c and c[0].startswith("v_do_")]
    assert nxt[0] is False and not any(nxt[1:])


def test_the_start_beep_comes_when_the_person_starts():
    flow, log = run_cues(Person(reaction=7.0), until_results=1)
    t_instr = next(t for t, c, _ in log if c == ("v_do_flexion",))
    t_beep = next(t for t, c, _ in log if c == ("beep:start",))
    assert t_beep - t_instr == pytest.approx(7.0 + 0.4, abs=0.5)


def test_reminder_then_no_movement():
    flow, log = run_cues(Person(plan=lambda key: []), until_results=1)
    seq = clips(log)
    assert seq[1:] == [("v_do_flexion",), ("v_remind", "v_do_flexion"), ("v_no_motion",)]
    t0 = next(t for t, c, _ in log if c == ("v_do_flexion",))
    t_rem = next(t for t, c, _ in log if c and c[0] == "v_remind")
    assert t_rem - t0 == pytest.approx(S.T_REMIND, abs=0.1)


def test_false_start_says_once_more():
    def plan(key):
        return [(2.0, 0.0), (2.4, 9.0), (2.8, 0.0), (6.0, 0.0), (7.5, TARGET)]
    flow, log = run_cues(Person(plan=plan), until_results=1)
    assert clips(log)[1:] == [("v_do_flexion",), ("beep:start",), ("v_again",), ("beep:start",),
                              ("beep:done", "v_done")]


def test_wrong_direction_is_said_once_with_the_instruction_again():
    flow, log = run_cues(Person(plan=lambda key: [(2.0, 0.0), (3.0, -25.0)]), until_results=1)
    wrong = [(t, c, i) for t, c, i in log if c and c[0] == "v_wrong_dir"]
    assert len(wrong) == 1
    assert wrong[0][1] == ("v_wrong_dir", "v_do_flexion") and wrong[0][2] is True


def test_calibration_retry_says_why():
    flow = S.Flow(S.AngleProcessor())
    cues = A.VoiceCues()
    t, out = 0.0, []
    flow.start(t)
    for _ in range(int(6 * 30)):
        flow.update(Measurement(face_found=False, quality_msg="q_no_face"), t)
        out += [c.clips for c in cues.update(flow, t)]
        t += 1 / 30
    assert out[0] == ["v_calib_prep"] and ["v_calib_noface"] in out


def test_skip_cuts_the_old_instruction_and_new_flow_goes_silent():
    person = Person(plan=lambda key: [])
    flow = S.Flow(S.AngleProcessor())
    cues = A.VoiceCues()
    t = 0.0
    flow.start(t)
    while flow.phase in ("calib_prep", "calib"):
        flow.update(person.measurement(flow, t), t)
        cues.update(flow, t)
        t += 1 / 30
    cues.update(flow, t)
    flow.skip(t)
    c = cues.update(flow, t)
    assert [x.clips for x in c] == [["v_do_extension"]] and c[0].interrupt
    home = S.Flow(flow.proc)                   # R / Home: a new flow -> stop talking
    c = cues.update(home, t)
    assert len(c) == 1 and c[0].clips == [] and c[0].interrupt


# ---- the files and the beeps -------------------------------------------------------
def test_every_voice_line_exists_in_both_languages():
    assert len(A.VOICE_KEYS) == 16
    for lang in ("zh", "en"):
        for k in A.VOICE_KEYS:
            assert STRINGS[lang][k]
            p = A.VOICE_DIR / lang / f"{k}.wav"
            assert p.exists(), f"{p} missing: run python tools/make_voice.py"
            with wave.open(str(p)) as w:
                assert w.getnchannels() == 1 and w.getsampwidth() == 2
            assert 0.5 <= A.wav_duration(p) <= 6.0, p
    used = {"v_calib_prep", "v_calib_still", "v_calib_noface", "v_remind", "v_again",
            "v_wrong_dir", "v_keep_shoulders", "v_done", "v_no_motion", "v_finished"}
    used |= {"v_do_" + mv.key for mv in S.MOVEMENTS}
    assert used == set(A.VOICE_KEYS)


def test_beeps_are_low_soft_and_start_after_a_short_silence():
    sr = 22050
    for name, notes in A.BEEPS.items():
        x = A.synth_beep(notes, sr).astype(np.float32) / 32768
        assert np.abs(x).max() <= A.BEEP_VOLUME + 0.01
        lead = int(A.LEAD_SILENCE * sr)
        assert np.abs(x[:lead]).max() == 0.0
        spec = np.abs(np.fft.rfft(x))
        f_peak = np.fft.rfftfreq(len(x), 1 / sr)[spec.argmax()]
        assert f_peak <= 1000, (name, f_peak)
        assert all(f <= 1000 for f, _ in notes)


# ---- playing (fake sound output) ---------------------------------------------------
class FakeOut:
    def __init__(self):
        self.events = []

    def start(self, path):
        self.events.append(("start", path.stem, time.monotonic()))

    def stop(self):
        self.events.append(("stop", None, time.monotonic()))


def make_player(tmp_path, durations):
    (tmp_path / "zh").mkdir()
    for name, d in durations.items():
        A.write_wav(tmp_path / "zh" / f"{name}.wav", np.zeros(int(d * 8000), np.int16), 8000)
    out = FakeOut()
    return A.Player(tmp_path, backend=out), out


def wait_for(cond, timeout=3.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def started(out):
    return [n for e, n, _ in out.events if e == "start"]


def test_player_plays_in_order(tmp_path):
    p, out = make_player(tmp_path, {"v_a": 0.15, "v_b": 0.15})
    try:
        p.play(A.Cue(["beep:start", "v_a", "v_b"]), "zh")
        assert wait_for(lambda: len(started(out)) == 3)
        assert started(out) == ["beep_start", "v_a", "v_b"]
        t = {n: ts for e, n, ts in out.events if e == "start"}
        assert t["v_b"] - t["v_a"] >= 0.14                 # waits for the clip to finish
    finally:
        p.close()


def test_interrupt_cuts_the_current_clip(tmp_path):
    p, out = make_player(tmp_path, {"v_long": 2.0, "v_b": 0.1, "v_c": 0.1})
    try:
        p.play(A.Cue(["v_long", "v_c"]), "zh")
        assert wait_for(lambda: started(out) == ["v_long"])
        p.play(A.Cue(["v_b"], interrupt=True), "zh")
        assert wait_for(lambda: "v_b" in started(out), timeout=0.5)
        time.sleep(0.3)
        assert started(out) == ["v_long", "v_b"]           # v_c was dropped
        assert ("stop", None) in [(e, n) for e, n, _ in out.events]
    finally:
        p.close()


def test_a_beep_is_never_cut(tmp_path):
    p, out = make_player(tmp_path, {"v_b": 0.1})
    try:
        p.play(A.Cue(["beep:start"]), "zh")
        assert wait_for(lambda: started(out) == ["beep_start"])
        p.play(A.Cue(["v_b"], interrupt=True), "zh")       # e.g. the shoulder warning
        assert wait_for(lambda: "v_b" in started(out))
        t = {n: ts for e, n, ts in out.events if e == "start"}
        assert t["v_b"] - t["beep_start"] >= A.wav_duration(p.beeps["start"]) - 0.02
        assert "stop" not in [e for e, _, _ in out.events]
    finally:
        p.close()


def test_outdated_clips_are_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "MAX_AGE", 0.2)
    p, out = make_player(tmp_path, {"v_long": 0.6, "v_b": 0.1})
    try:
        p.play(A.Cue(["v_long"]), "zh")
        p.play(A.Cue(["v_b"]), "zh")                       # would start 0.6 s later: too late
        time.sleep(1.0)
        assert started(out) == ["v_long"]
    finally:
        p.close()


def test_missing_file_is_skipped(tmp_path):
    p, out = make_player(tmp_path, {"v_a": 0.1})
    try:
        p.play(A.Cue(["v_nope", "v_a"]), "zh")
        assert wait_for(lambda: started(out) == ["v_a"])
        assert ("zh", "v_nope") in p.missing
    finally:
        p.close()


def test_audio_mute_keeps_following_the_flow(tmp_path):
    au = A.Audio(on=True, voice_dir=tmp_path, backend=FakeOut())
    try:
        flow = S.Flow(S.AngleProcessor())
        au.toggle()                                         # muted
        flow.start(0.0)
        au.update(flow, 0.0, "zh")
        assert not au.player._q
        au.toggle()                                         # unmuted: old cue not replayed
        au.update(flow, 0.1, "zh")
        assert not au.player._q
    finally:
        au.close()


# ---- the speaker button --------------------------------------------------------------
def test_speaker_button_on_every_screen():
    assert APP.BUTTON_KEYS["sound"] == "m"
    ui = U.UI(T("zh"))
    for on in (True, False):
        ui.sound_on = on
        flow = S.Flow(S.AngleProcessor())
        canvas = np.zeros((U.H, U.W, 3), np.uint8)
        ui.render_live(canvas, flow, S.Sample(0.0, False, reason="q_no_face"), 0.0)
        assert {b[0] for b in ui.buttons} == {"sound", "lang", "start", "history"}
        _, x0, y0, x1, y1 = next(b for b in ui.buttons if b[0] == "sound")
        assert ui.hit((x0 + x1) // 2, (y0 + y1) // 2) == "sound"
        ui.render_result([])
        assert "sound" in {b[0] for b in ui.buttons}
        bs = ui.buttons
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                assert a[3] < b[1] or b[3] < a[1] or a[4] < b[2] or b[4] < a[2], (a, b)
    ui.sound_on = None
    ui.render_live(np.zeros((U.H, U.W, 3), np.uint8), S.Flow(S.AngleProcessor()), None, 0.0)
    assert "sound" not in {b[0] for b in ui.buttons}
