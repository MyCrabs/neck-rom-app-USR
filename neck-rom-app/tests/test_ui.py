"""On-screen buttons: layout, hit-testing and the actions they trigger (no window)."""
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neck_rom import app as A  # noqa: E402
from neck_rom import session as S  # noqa: E402
from neck_rom import ui as U  # noqa: E402
from neck_rom.i18n import T  # noqa: E402


def center(ui, bid):
    _, x0, y0, x1, y1 = next(b for b in ui.buttons if b[0] == bid)
    return (x0 + x1) // 2, (y0 + y1) // 2


def live(ui, flow, t=0.0):
    canvas = np.zeros((U.H, U.W, 3), np.uint8)
    ui.render_live(canvas, flow, S.Sample(t, False, reason="q_no_face"), t)
    return {b[0] for b in ui.buttons}


def test_buttons_per_screen():
    ui = U.UI(T("zh"))
    flow = S.Flow(S.AngleProcessor())
    assert live(ui, flow) == {"lang", "start", "history"}
    flow.start(0.0)
    assert live(ui, flow) == {"lang", "next"}            # calib_prep
    flow.phase = "measure"
    assert live(ui, flow) == {"lang", "next", "skip"}
    ui.render_result([])
    assert {b[0] for b in ui.buttons} == {"lang", "history", "home", "again"}
    ui.render_history([])
    assert ui.buttons == []


def test_buttons_inside_canvas_and_not_overlapping():
    ui = U.UI(T("en"))
    flow = S.Flow(S.AngleProcessor())
    for setup in (lambda: None, lambda: flow.start(0.0), lambda: setattr(flow, "phase", "measure")):
        setup()
        live(ui, flow)
        bs = ui.buttons
        for _, x0, y0, x1, y1 in bs:
            assert 0 <= x0 < x1 <= U.W and 0 <= y0 < y1 <= U.H - 44   # above the disclaimer
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                assert a[3] < b[1] or b[3] < a[1] or a[4] < b[2] or b[4] < a[2], (a, b)


def test_hit_and_miss():
    ui = U.UI(T("zh"))
    live(ui, S.Flow(S.AngleProcessor()))
    assert ui.hit(*center(ui, "start")) == "start"
    assert ui.hit(*center(ui, "lang")) == "lang"
    assert ui.hit(640, 360) is None


def press(bid, flow, ui, tr, now=1.0):
    return A.handle_key(A.BUTTON_KEYS[bid], flow, flow.proc, now, "live", None, False, ui,
                        tr, Namespace(user="__test_nobody__"))


def test_button_actions():
    tr = T("zh")
    ui = U.UI(tr)
    flow = S.Flow(S.AngleProcessor())
    press("lang", flow, ui, tr)
    assert tr.lang == "en"
    flow, *_ = press("start", flow, ui, tr)
    assert flow.phase == "calib_prep"
    flow.phase, flow.t_phase = "prep", 1.0
    flow, *_ = press("skip", flow, ui, tr)
    assert flow.results[-1].skipped and flow.idx == 1
    flow, screen, hist, _ = A.handle_key("h", flow, flow.proc, 1.0, "live", None, False, ui, tr,
                                         Namespace(user="__test_nobody__"))
    assert screen == "live"                       # history only from home / result
    flow.phase = "result"
    flow2, screen, hist, _ = press("history", flow, ui, tr)
    assert screen == "history" and hist is not None
    flow3, *_ = press("again", flow, ui, tr)
    assert flow3 is not flow and flow3.phase == "calib_prep"
    flow4, *_ = press("home", flow, ui, tr)
    assert flow4.phase == "home"


# ---- screens: every state renders, sizes follow the design rules ----------------
def captured(ui, render):
    """Run a render call and return the text items it drew: (s, size, bbox)."""
    items = []
    orig = ui.flush

    def spy(img):
        for x, y, s, size, color, anchor, stroke, bold in ui._queue:
            pm, _, l, t = ui._sprite(s, size, color, anchor, stroke, bold)
            items.append((s, size, (x + l, y + t, x + l + pm.shape[1], y + t + pm.shape[0])))
        return orig(img)

    ui.flush = spy
    try:
        render()
    finally:
        ui.flush = orig
    return items


def flow_in(state):
    """A Flow put into one of the screen states (no camera)."""
    flow = S.Flow(S.AngleProcessor())
    if state == "home":
        return flow
    flow.start(0.0)
    if state in ("calib_prep", "calib"):
        flow.phase = state
        return flow
    flow._enter_prep(10.0)
    flow.idx = 4                                   # rot_left: has trunk compensation
    if state.startswith("prep"):
        flow.reminder = state == "prep_remind"
        flow.wrong_dir = state == "prep_wrong"
        flow.message = "msg_again" if state == "prep_again" else None
        return flow
    flow._start_measure(10.0)
    rec = flow.recorder
    trunk = 15.0 if state == "measure_comp" else 0.0
    for i in range(30):
        a = min(40.0, 4.0 * i)
        rec.add(S.Sample(10 + i / 30, True, head={"yaw": a, "pitch": 0, "roll": 0},
                         head_raw={"yaw": a, "pitch": 0, "roll": 0}, trunk={"yaw": trunk, "roll": 0}))
    if state.startswith("measure"):
        return flow
    flow._finish_movement(12.0, "hold")
    if state == "return_none":
        flow.results[-1] = S.MovementResult("rot_left", no_motion=True)
    return flow


STATES = ["home", "calib_prep", "calib", "prep", "prep_remind", "prep_wrong", "prep_again",
          "measure", "measure_comp", "return", "return_none"]


def test_every_live_screen_follows_the_size_rules():
    for lang in ("zh", "en"):
        tr = T(lang)
        ui = U.UI(tr)
        for state in STATES:
            for debug in (None, {"fps": 59.7, "cam": 60.0, "pose_hz": 55.0, "face_ms": 5.0,
                                 "pose_ms": 8.0, "ui_ms": 2.0, "show_ms": 2.0}):
                flow = flow_in(state)
                t = 12.5 if state.startswith("measure") else 11.0
                sample = S.Sample(t, True, head={"yaw": 20, "pitch": 0, "roll": 0},
                                  head_raw={"yaw": 20, "pitch": 0, "roll": 0}, trunk={"yaw": 0, "roll": 0})
                canvas = np.zeros((U.H, U.W, 3), np.uint8)
                items = captured(ui, lambda: ui.render_live(canvas, flow, sample, t, debug=debug))
                texts = {s: size for s, size, _ in items}
                assert tr("disclaimer") in texts, (lang, state)
                for s, size, (x0, y0, x1, y1) in items:      # nothing drawn off the canvas
                    assert x0 >= 0 and x1 <= U.W and y0 >= 0 and y1 <= U.H, (lang, state, s)
                # the one main message is big
                main = max(size for s, size, (x0, y0, x1, y1) in items if y0 > U.H // 2 and s != tr("disclaimer"))
                assert main >= 52, (lang, state, main)
                if state in ("measure", "return"):
                    assert any(s.endswith("°") and size >= 64 for s, size, _ in items), (lang, state)
                if debug is None:   # technical numbers only in debug mode
                    assert not any("yaw" in s or "FPS" in s for s in texts), (lang, state)
                else:
                    assert any(s.startswith("FPS") for s in texts), (lang, state)


def test_result_screen_texts_stay_inside_the_canvas_and_cache_works():
    def R(key, rom, comp=None, **kw):
        r = S.MovementResult(key, rom_head=rom, valid_frames=60, total_frames=60, **kw)
        if comp:
            r.rom_head, r.rom_neck, r.max_trunk, r.compensation = rom + comp, rom, comp, True
        return r
    res = [R("flexion", 18), S.MovementResult("extension", skipped=True), R("tilt_left", 30, comp=12),
           R("tilt_right", 15), R("rot_left", 35, comp=18), S.MovementResult("rot_right", no_motion=True)]
    for lang in ("zh", "en"):
        tr = T(lang)
        ui = U.UI(tr)
        items = captured(ui, lambda: ui.render_result(res, started_at="2026-12-19T10:30:00"))
        assert tr("disclaimer") in {s for s, _, _ in items}
        for s, size, (x0, y0, x1, y1) in items:
            assert x0 >= 0 and x1 <= U.W and y0 >= 0 and y1 <= U.H, (lang, s)
        for s, size, _ in items:
            if s.endswith("°") and s[:-1].isdigit():
                assert size >= 64, s                   # the big result numbers
        buttons = list(ui.buttons)
        ui.render_history([])                          # replaces ui.buttons ...
        img2 = ui.render_result(res, started_at="2026-12-19T10:30:00")
        assert ui.buttons == buttons and img2 is ui._result_img   # ... cached screen restores them


def test_text_sprites_draw_and_clip():
    ui = U.UI(T("zh"))
    img = np.zeros((U.H, U.W, 3), np.uint8)
    ui.text((U.W // 2, U.H // 2), "頸部 45°", 64, U.WHITE, "mm", bold=True)
    ui.text((-30, -10), "edge", 40)                  # partly off the canvas: clipped, no error
    ui.text((U.W + 50, 10), "gone", 40)              # fully off the canvas
    ui.flush(img)
    assert img[U.H // 2 - 40:U.H // 2 + 40, U.W // 2 - 150:U.W // 2 + 150].max() == 255
    assert ui._queue == []
