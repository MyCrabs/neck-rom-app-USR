"""Spoken instructions and beeps.

Why: during a 60-80 deg head rotation an older adult cannot see the screen,
so every step that matters is also SAID, and two short beeps mark
"measuring has started" and "measurement done, come back".

  VoiceCues  decides WHEN to say what (pure logic, tested with the simulated
             person of tests/test_flow.py).
  Player     plays pre-recorded WAV files one after the other in a background
             thread (never blocks the camera loop). Voice files live in
             assets/voice/<lang>/<key>.wav: made offline by
             tools/make_voice.py, or recorded by the team with the same names.
             The beeps are synthesised at start-up.
  Audio      what the app uses: cues + player + mute (key M).

Playing sound needs no permission on Windows, macOS or Linux (only the camera
and the microphone do). Windows uses the standard-library winsound; macOS
afplay; Linux paplay / aplay. If none is found the app simply stays silent.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .i18n import STRINGS
from .session import COMP_THRESHOLD_DEG

VOICE_DIR = Path(__file__).resolve().parent.parent / "assets" / "voice"
VOICE_KEYS = sorted(k for k in STRINGS["zh"] if k.startswith("v_"))

# Beeps stay at or below 1 kHz: age-related hearing loss hits high pitches first.
BEEPS = {
    "start": [(523.0, 0.12), (659.0, 0.18)],          # C5 -> E5, rising: "measuring"
    "done": [(659.0, 0.16), (880.0, 0.32)],           # E5 -> A5, a little chime: "done"
}
BEEP_VOLUME = 0.45        # peak, of full scale
LEAD_SILENCE = 0.12       # s; HDMI / Bluetooth outputs often swallow the first ~0.1 s
MAX_AGE = 8.0             # s; a queued clip older than this is outdated: dropped
RATE_LIMIT = 5.0          # s; the same warning is not repeated more often


# ---- wav helpers ---------------------------------------------------------------
def synth_beep(notes, sr: int = 22050, volume: float = BEEP_VOLUME) -> np.ndarray:
    """int16 mono samples: soft-edged tones (no click), a touch of 2nd harmonic
    so they carry through small laptop speakers."""
    parts = [np.zeros(int(LEAD_SILENCE * sr))]
    for f, d in notes:
        t = np.arange(int(d * sr)) / sr
        env = np.minimum(1.0, t / 0.012) * np.minimum(1.0, (d - t) / 0.06)
        tone = np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)
        parts.append(env * tone / 1.2)
        parts.append(np.zeros(int(0.015 * sr)))
    x = np.concatenate(parts) * volume
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.astype("<i2").tobytes())


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# ---- when to say what ------------------------------------------------------------
@dataclass
class Cue:
    clips: list[str] = field(default_factory=list)   # "beep:start", "v_done", ...
    interrupt: bool = False                          # cut what is playing / queued


class VoiceCues:
    """Turns changes of the Flow state into cues. Call update() every frame."""

    def __init__(self):
        self._flow = None
        self._reset()

    def _reset(self):
        self._phase, self._idx = None, None
        self._reminder = self._wrong = self._comp = False
        self._last: dict[str, float] = {}

    def _allowed(self, key: str, t: float) -> bool:
        if t - self._last.get(key, -1e9) < RATE_LIMIT:
            return False
        self._last[key] = t
        return True

    def update(self, flow, t: float) -> list[Cue]:
        out: list[Cue] = []
        if flow is not self._flow:                 # new measurement / back home
            self._flow = flow
            self._reset()
            if flow.phase == "home":
                out.append(Cue([], interrupt=True))     # silence whatever was playing
        ph, idx, mv = flow.phase, flow.idx, flow.movement
        prev, prev_idx = self._phase, self._idx

        if (ph, idx) != (prev, prev_idx):
            if ph == "calib_prep":
                key = {"msg_calib_still": "v_calib_still",
                       "msg_calib_noface": "v_calib_noface"}.get(flow.message, "v_calib_prep")
                out.append(Cue([key], interrupt=True))
            elif ph == "prep" and mv is not None:
                if prev == "measure" and idx == prev_idx:       # false start
                    out.append(Cue(["v_again"], interrupt=True))
                    self._reminder = True                       # no extra reminder now
                else:
                    # after "well done" let it finish; after Skip / Next cut it
                    out.append(Cue(["v_do_" + mv.key], interrupt=prev in ("prep", "measure")))
                    self._reminder = False
            elif ph == "measure":
                out.append(Cue(["beep:start"], interrupt=True))  # "I see you moving"
            elif ph == "return" and mv is not None:
                last = flow.results[-1] if flow.results else None
                if last is not None and last.key == mv.key and last.no_motion:
                    out.append(Cue(["v_no_motion"], interrupt=True))
                else:
                    out.append(Cue(["beep:done", "v_done"], interrupt=True))
            elif ph == "result":
                out.append(Cue(["v_finished"], interrupt=prev in ("prep", "measure")))
            self._wrong = self._comp = False

        wrong = comp = False
        if ph == "prep" and mv is not None:
            if flow.reminder and not self._reminder:
                out.append(Cue(["v_remind", "v_do_" + mv.key]))
            self._reminder = self._reminder or flow.reminder
            wrong = flow.wrong_dir
            if wrong and not self._wrong and self._allowed("wrong", t):
                out.append(Cue(["v_wrong_dir", "v_do_" + mv.key], interrupt=True))
        elif ph == "measure" and flow.recorder is not None:
            rec = flow.recorder
            wrong = rec.wrong_dir
            comp = rec.trunk_now is not None and rec.trunk_now > COMP_THRESHOLD_DEG
            if comp and not self._comp and self._allowed("comp", t):
                out.append(Cue(["v_keep_shoulders"], interrupt=True))
            elif wrong and not self._wrong and self._allowed("wrong", t):
                out.append(Cue(["v_wrong_dir"], interrupt=True))
        self._wrong, self._comp = wrong, comp
        self._phase, self._idx = ph, idx
        return out


# ---- playing -------------------------------------------------------------------
class _WinSound:
    def __init__(self):
        import winsound
        self.ws = winsound

    def start(self, path: Path):
        self.ws.PlaySound(str(path), self.ws.SND_FILENAME | self.ws.SND_ASYNC | self.ws.SND_NODEFAULT)

    def stop(self):
        self.ws.PlaySound(None, 0)


class _Command:
    def __init__(self, cmd: list[str]):
        self.cmd, self.proc = cmd, None

    def start(self, path: Path):
        self.proc = subprocess.Popen(self.cmd + [str(path)], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


def _detect_backend():
    if sys.platform.startswith("win"):
        try:
            return _WinSound()
        except ImportError:
            return None
    for cmd in (["afplay"], ["paplay"], ["aplay", "-q"]):
        if shutil.which(cmd[0]):
            return _Command(cmd)
    return None


class Player:
    """Plays clips one after the other in a background thread.

    play(cue): an interrupting cue stops the clip that is playing and drops
    everything queued before it; a normal cue waits its turn. Clips that
    waited longer than MAX_AGE are dropped as outdated."""

    def __init__(self, voice_dir: Path = VOICE_DIR, backend="auto"):
        self.voice_dir = Path(voice_dir)
        self.backend = _detect_backend() if backend == "auto" else backend
        self._tmp = Path(tempfile.mkdtemp(prefix="neckrom_snd_"))
        self.beeps = {}
        for name, notes in BEEPS.items():
            p = self._tmp / f"beep_{name}.wav"
            write_wav(p, synth_beep(notes), 22050)
            self.beeps[name] = p
        self._dur: dict[Path, float] = {}
        self._q: deque = deque()            # (path, t_queued, generation)
        self._gen = 0
        self._cond = threading.Condition()
        self._stop = False
        self.missing: set[tuple[str, str]] = set()
        self.played: list[str] = []         # for tests / debugging (last 50)
        self._thread = threading.Thread(target=self._run, name="audio", daemon=True)
        self._thread.start()

    @property
    def available(self) -> bool:
        return self.backend is not None

    def path_for(self, clip: str, lang: str) -> Path | None:
        if clip.startswith("beep:"):
            return self.beeps.get(clip[5:])
        p = self.voice_dir / lang / f"{clip}.wav"
        if p.exists():
            return p
        self.missing.add((lang, clip))      # reported once at start-up by Audio
        return None

    def duration(self, p: Path) -> float:
        d = self._dur.get(p)
        if d is None:
            try:
                d = wav_duration(p)
            except (OSError, wave.Error, EOFError):
                d = 0.0
            self._dur[p] = d
        return d

    def play(self, cue: Cue, lang: str):
        paths = [p for p in (self.path_for(c, lang) for c in cue.clips) if p is not None]
        now = time.monotonic()
        with self._cond:
            if cue.interrupt:
                self._gen += 1
                self._q.clear()
            for p in paths:
                self._q.append((p, now, self._gen))
            self._cond.notify_all()

    def stop(self):
        self.play(Cue([], interrupt=True), "zh")

    def _run(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._q or self._stop)
                if self._stop:
                    return
                p, tq, gen = self._q.popleft()
                if gen != self._gen or time.monotonic() - tq > MAX_AGE:
                    continue
            dur = self.duration(p)
            try:
                if self.backend is not None:
                    self.backend.start(p)
            except Exception as e:  # a sound problem must never stop the measurement
                print(f"[audio] {e}")
                continue
            self.played = (self.played + [p.stem])[-50:]
            t_end = time.monotonic() + dur + 0.05
            beep = p.parent == self._tmp      # beeps (< 0.6 s) always play to the end
            with self._cond:
                self._cond.wait_for(lambda: (self._gen != gen and not beep) or self._stop
                                    or time.monotonic() >= t_end,
                                    timeout=max(0.0, t_end - time.monotonic()))
                cut = (self._gen != gen and not beep) or self._stop
            if cut and self.backend is not None:
                try:
                    self.backend.stop()
                except Exception:
                    pass

    def close(self):
        with self._cond:
            self._stop = True
            self._gen += 1
            self._q.clear()
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        if self.backend is not None:
            try:
                self.backend.stop()
            except Exception:
                pass
        shutil.rmtree(self._tmp, ignore_errors=True)


class Audio:
    """Voice guidance for the app: audio.update(flow, t, lang) every frame."""

    def __init__(self, on: bool = True, voice_dir: Path = VOICE_DIR, backend="auto"):
        self.player = Player(voice_dir, backend)
        self.cues = VoiceCues()
        self.on = on and self.player.available
        if not self.player.available:
            print("[audio] no sound output found: voice guidance is off")
        missing = [f"{lang}/{k}" for lang in ("zh", "en") for k in VOICE_KEYS
                   if not (Path(voice_dir) / lang / f"{k}.wav").exists()]
        if missing:
            print(f"[audio] {len(missing)} voice files missing in {voice_dir} "
                  f"(run: python tools/make_voice.py)")

    @property
    def available(self) -> bool:
        return self.player.available

    def toggle(self):
        self.on = not self.on and self.available
        if not self.on:
            self.player.stop()

    def update(self, flow, t: float, lang: str):
        cues = self.cues.update(flow, t)     # always: unmuting must not replay old cues
        if self.on:
            for c in cues:
                self.player.play(c, lang)

    def close(self):
        self.player.close()
