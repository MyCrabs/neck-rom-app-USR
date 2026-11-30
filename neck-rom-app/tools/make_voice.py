"""Make the spoken-instruction files assets/voice/<lang>/<key>.wav offline,
with the text-to-speech voices built into Windows (no internet, no install).

The texts are the "v_*" strings in neck_rom/i18n.py (both languages). The demo
laptop only PLAYS these files, so it needs no text-to-speech at all.

    python tools/make_voice.py                    # all lines, both languages
    python tools/make_voice.py --list             # voices installed on this PC
    python tools/make_voice.py --zh-voice Zhiwei  # another voice (part of its name)
    python tools/make_voice.py --rate 0.8         # slower (1.0 = normal speed)
    python tools/make_voice.py --only v_done      # one line

A real human voice is friendlier: record WAV files with the SAME names (for
example with Windows "Sound Recorder", saved as WAV), put them in
assets/voice/zh/ and run  python tools/make_voice.py --normalize-only  to trim
the silence and even out the loudness.

Default voices: zh = Microsoft Yating (zh-TW, Windows "OneCore" voice), falling
back to Microsoft Hanhan Desktop; en = Microsoft Zira. Speed 0.9 (a little
slower than normal, for older listeners).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from neck_rom.audio import LEAD_SILENCE, VOICE_DIR, VOICE_KEYS, write_wav  # noqa: E402
from neck_rom.i18n import STRINGS  # noqa: E402

PEAK = 0.85          # normalised peak (of full scale)
TAIL_SILENCE = 0.10  # s

PS_SCRIPT = r'''
param([string]$Jobs, [switch]$List)
$ErrorActionPreference = "Stop"
$haveWinRT = $true
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
    $null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
} catch { $haveWinRT = $false }
Add-Type -AssemblyName System.Speech
function Await($op, [Type]$t) {
    $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(-1) | Out-Null; $task.Result }
if ($List) {
    if ($haveWinRT) {
        [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | ForEach-Object {
            "onecore`t" + $_.DisplayName + "`t" + $_.Language } }
    (New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | ForEach-Object {
        "sapi`t" + $_.VoiceInfo.Name + "`t" + $_.VoiceInfo.Culture }
    exit 0
}
$jobList = Get-Content -Raw -Encoding UTF8 $Jobs | ConvertFrom-Json
$sapi = New-Object System.Speech.Synthesis.SpeechSynthesizer
$one = $null
if ($haveWinRT) { $one = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer }
foreach ($j in $jobList) {
    if ($j.engine -eq "onecore") {
        $one.Voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
            Where-Object { $_.DisplayName -eq $j.voice } | Select-Object -First 1
        $one.Options.SpeakingRate = [double]$j.rate
        $stream = Await ($one.SynthesizeTextToStreamAsync($j.text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
        $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
        $n = [uint32]$stream.Size
        $null = Await ($reader.LoadAsync($n)) ([uint32])
        $bytes = New-Object byte[] $n
        $reader.ReadBytes($bytes)
        [IO.File]::WriteAllBytes($j.out, $bytes)
    } else {
        $sapi.SelectVoice($j.voice)
        $sapi.Rate = [int]$j.rate
        $sapi.SetOutputToWaveFile($j.out)
        $sapi.Speak($j.text)
        $sapi.SetOutputToNull()
    }
    "ok`t" + $j.out
}
'''


def run_ps(tmp: Path, *args: str) -> str:
    ps1 = tmp / "tts.ps1"
    ps1.write_text(PS_SCRIPT, encoding="utf-8-sig")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                        *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"PowerShell text-to-speech failed:\n{r.stderr or r.stdout}")
    return r.stdout


def list_voices(tmp: Path) -> list[tuple[str, str, str]]:
    out = []
    for line in run_ps(tmp, "-List").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            out.append(tuple(parts))
    return out


def pick(voices, wanted: str, lang_prefix: str):
    """(engine, name) whose name contains `wanted`; OneCore voices first."""
    for eng in ("onecore", "sapi"):
        for e, name, lang in voices:
            if e == eng and wanted.lower() in name.lower():
                return e, name
    for eng in ("onecore", "sapi"):          # any voice of that language
        for e, name, lang in voices:
            if e == eng and lang.lower().startswith(lang_prefix):
                return e, name
    return None


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise SystemExit(f"{path}: only 16-bit WAV is supported")
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def clean(x: np.ndarray, sr: int) -> np.ndarray:
    """Trim silence, normalise the peak, add a short lead-in and tail."""
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak > 0:
        idx = np.flatnonzero(np.abs(x) > 0.02 * peak)
        a = max(0, idx[0] - int(0.03 * sr))
        b = min(len(x), idx[-1] + int(0.05 * sr))
        x = x[a:b] * (PEAK / peak)
    x = np.concatenate([np.zeros(int(LEAD_SILENCE * sr)), x, np.zeros(int(TAIL_SILENCE * sr))])
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description="Make the voice files (Windows text-to-speech).")
    ap.add_argument("--list", action="store_true", help="list installed voices")
    ap.add_argument("--zh-voice", default="Yating")
    ap.add_argument("--en-voice", default="Zira")
    ap.add_argument("--rate", type=float, default=0.9, help="speed, 1.0 = normal")
    ap.add_argument("--only", nargs="*", default=None, help="only these keys (e.g. v_done)")
    ap.add_argument("--lang", choices=("zh", "en", "both"), default="both")
    ap.add_argument("--out", default=str(VOICE_DIR))
    ap.add_argument("--normalize-only", action="store_true",
                    help="do not synthesise; trim + normalise the WAV files already there")
    args = ap.parse_args()
    out_dir = Path(args.out)
    langs = ("zh", "en") if args.lang == "both" else (args.lang,)
    keys = args.only or VOICE_KEYS

    if args.normalize_only:
        for lang in langs:
            for k in keys:
                p = out_dir / lang / f"{k}.wav"
                if p.exists():
                    x, sr = read_wav(p)
                    write_wav(p, clean(x, sr), sr)
                    print(f"normalised {p}")
        return

    if not sys.platform.startswith("win"):
        raise SystemExit("This tool uses Windows text-to-speech. On other systems, record the "
                         "files yourself (same names) and run with --normalize-only.")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        voices = list_voices(tmp)
        if args.list:
            for e, name, lang in voices:
                print(f"{e:8} {lang:8} {name}")
            return
        jobs, made = [], []
        for lang in langs:
            v = pick(voices, args.zh_voice if lang == "zh" else args.en_voice,
                     "zh-tw" if lang == "zh" else "en")
            if v is None:
                raise SystemExit(f"No {lang} voice installed (see --list). Windows: Settings -> "
                                 "Time & language -> Speech -> Add voices.")
            engine, name = v
            rate = args.rate if engine == "onecore" else int(round((args.rate - 1.0) * 10))
            print(f"{lang}: {name} ({engine}), rate {rate}")
            (out_dir / lang).mkdir(parents=True, exist_ok=True)
            for k in keys:
                raw = tmp / f"{lang}_{k}.wav"
                jobs.append({"text": STRINGS[lang][k], "out": str(raw), "engine": engine,
                             "voice": name, "rate": rate})
                made.append((raw, out_dir / lang / f"{k}.wav"))
        jf = tmp / "jobs.json"
        jf.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        run_ps(tmp, "-Jobs", str(jf))
        total = 0.0
        for raw, dst in made:
            x, sr = read_wav(raw)
            y = clean(x, sr)
            write_wav(dst, y, sr)
            total += len(y) / sr
            print(f"{dst.relative_to(ROOT).as_posix():40} {len(y) / sr:4.1f} s")
        print(f"{len(made)} files, {total:.0f} s of speech")


if __name__ == "__main__":
    main()
