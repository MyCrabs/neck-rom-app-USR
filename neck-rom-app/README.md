# Webcam Neck Mobility Check for Older Adults

**頸部活動度自我檢測**：本程式只使用一般筆電的網路攝影機，透過 MediaPipe 臉部與姿勢偵測估算頭部角度，引導長者完成六個頸部動作（前屈、後仰、左右側彎、左右轉），並測量頸椎活動度（CROM）。長者開始動作時系統才開始測量，不必趕時間；每個步驟都有語音提示，並以提示音告知「開始測量」與「完成」。系統同時偵測肩膀，若長者以轉動身體來代償，會即時提醒「請保持肩膀不動」，並在結果中分別顯示校正前與校正後的角度，最後附上簡短的提醒與建議。

> ⚠️ **非醫療診斷設備 / Not a medical diagnostic device.** For self-monitoring of neck mobility only. Stop immediately if it hurts.

This program uses an ordinary laptop webcam to measure cervical range of motion (CROM). It estimates head pose with MediaPipe, guides the user through six neck movements (flexion, extension, left/right lateral flexion, left/right rotation) and reports the maximum angle of each one. Each measurement **starts when the person actually starts moving** in the asked direction, so slow readers are not rushed. Every step is also **spoken** (Chinese or English) and two short beeps mark "measuring" and "done", because during a 60–80° rotation the person cannot see the screen. It also tracks the shoulders. If the user turns their trunk to compensate (common in older adults with a stiff neck), the program warns them in real time ("請保持肩膀不動") and reports both the uncorrected and the trunk-corrected neck angle. The result screen ends with a few short, non-diagnostic comments (limited movements, left/right difference, trunk compensation, gentle advice).

---

## 1. Installation

Python **3.10–3.12** is the safest choice for mediapipe (tested with 3.11 + mediapipe 1.2.3 on Windows 11).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt pytest
python download_models.py        # downloads face_landmarker.task + pose_landmarker_lite.task into models/
```

macOS: the first time you run it, grant Camera permission to Terminal / VS Code (System Settings → Privacy & Security → Camera).

## 2. Running

```bash
python run.py                              # webcam 0, Traditional Chinese UI
python run.py --user grandma               # one name per older adult -> data/grandma/
python run.py --camera 1                   # another webcam
python run.py --lang en                    # English UI
python run.py --debug                      # show fps, timings and raw angles (or press D)
python run.py --sound off                  # no voice / beeps (or press M, or click the speaker button)
python run.py --log-csv out/log.csv        # per-frame log (for comparison with a phone IMU)
python run.py --save-screens out/          # save the last frame of every step + the result screen (for slides)
```

Webcam options: `--cam-size 1280x720` (default), `--cam-fps 60` (default; the camera may deliver less), `--cam-fourcc MJPG` (default; `none` = driver default), `--cam-backend auto|dshow|msmf` (Windows camera API, default DirectShow). Run `python tools/camera_probe.py` once on the demo laptop to see what its webcam really delivers (section 4).

Other options: `--video file.mp4` (use a video instead of the webcam; every frame is processed, results are reproducible), `--realtime` (with `--video`: play the video in real time like a webcam, dropping frames if the app is too slow — for fps tests), `--auto` (start automatically after 1 s), `--headless` (no window), `--no-pose` (disable trunk compensation), `--no-mirror` (do not mirror the display), `--font path.ttc` (use a different CJK font).

### Keys

| Key | Action |
|---|---|
| SPACE | Start / skip the calibration countdown / **start measuring now** (while waiting for the movement) / end the measurement now / next movement / back to home (on the result screen) |
| S | Skip the current movement |
| C | Recalibrate the neutral pose (then continue with the current movement) |
| R | Measure again from the start |
| H | History (on the home / result screen) |
| L | Switch Chinese ↔ English |
| D | Debug mode: fps, camera fps, ms per step, yaw / pitch / roll, shoulder angles, head axes |
| M | Voice guidance + beeps on / off |
| F | Fullscreen |
| Q / ESC | Quit |

The most common actions are also on-screen buttons you can click with the mouse: **EN / 中文** and the **speaker** (voice on / off) (top-right, every screen), **開始 Start** and **歷史紀錄 History** (home), **跳過 Skip** and **下一步 Next** (top bar, during the measurement), and **重新檢測 Again / 回首頁 Home / 歷史紀錄 History** (result screen). On the history screen, click anywhere to go back.

### Screen layout

Every screen has **one main message** in a panel at the bottom (≥ 52 px), with at most one short line under it. The top bar shows where you are (six step dots + the movement name) and the buttons; the camera image stays free in the middle (nothing is drawn over the face). During a movement the direction arrow is on one side and a round gauge with the maximum angle (≥ 64 px) on the other; the ring around it fills up while the person holds still at the end. While moving, the number stays **white**: a red number would push people to force the movement; the colour (green / yellow / red) only appears in "well done" and on the result screen. The shoulder line is only drawn while a movement with trunk compensation is measured (red when the shoulders move). Technical numbers are hidden unless debug mode is on. The disclaimer bar "非醫療診斷設備" is on every screen.

### Voice guidance and beeps

During a 60–80° head rotation an older adult cannot see the screen, so the app **says** every step in the current UI language (Chinese by default, English after L): the calibration instruction (and why it restarts), each movement's instruction, 「準備好了嗎？」 + the instruction again after 10 s without movement, 「方向相反喔」, 「請保持肩膀不動」, 「請再做一次」 after a false start, 「很好！請慢慢回到正中」 and 「檢測完成」. Two short beeps mark **measuring has started** (rising, C5→E5) and **done, come back** (E5→A5) — the person knows when to stop holding without looking. The beeps stay at or below 1 kHz, because age-related hearing loss affects high pitches first.

- The decision *when* to speak is in `neck_rom/audio.py` (`VoiceCues`, tested in `tests/test_audio.py`); a new step cuts an outdated sentence, but "well done" is allowed to finish before the next instruction, and a beep is never cut. A warning is repeated at most every 5 s.
- The demo laptop only **plays WAV files** from `assets/voice/zh/` and `assets/voice/en/` (Windows: the standard-library `winsound`; macOS `afplay`; Linux `paplay`/`aplay`). No internet, no text-to-speech and **no permission** are needed: Windows / macOS only ask for camera and microphone access, never for the speakers.
- The files were made offline with the Windows voices *Microsoft Yating* (zh-TW) and *Microsoft Zira* (en-US) at 0.9× speed: `python tools/make_voice.py` (`--list` shows the installed voices, `--zh-voice Zhiwei` picks another one, `--rate 0.8` is slower). The texts are the `v_*` strings in `neck_rom/i18n.py`. **A real human voice is friendlier**: record WAV files with the same names, put them in `assets/voice/zh/`, then run `python tools/make_voice.py --normalize-only` (trims the silence, evens out the loudness, adds 0.12 s of silence at the start because HDMI / Bluetooth outputs often swallow the beginning of a sound).
- Sound is on by default with a webcam, off for `--video` / `--headless` test runs (`--sound on|off` overrides). **Before the demo**, check the volume and which output Windows uses: with the laptop connected to a projector by HDMI, the sound may go to the projector.

### Measurement flow

**Calibration:** look straight ahead for a 3 s countdown and then hold still for 2 s. If the head moves more than 3° or the face is lost, calibration restarts automatically.

**Each movement is triggered by the movement itself** (older adults often read the instruction slowly; with the old fixed timer of 3 s preparation + 7 s measurement, a person who started after 8 s lost most of the window):

1. **Waiting** (`prep`): the instruction (e.g. 「請慢慢低頭」) and a pulsing arrow are shown, with no countdown. Measuring starts when the head has moved **≥ 6°** in the asked direction for **0.2 s** (the frames of that 0.2 s count too). Moving ≥ 10° the other way shows 「方向相反喔」. After **10 s** without movement a reminder appears (the spoken instruction itself takes 3–5 s); after **20 s** the movement is recorded as "no movement detected" and the next one starts. SPACE / Next starts measuring by hand.
2. **Measuring** (`measure`): the maximum is kept. It ends when the maximum has not grown by 1° for **1.5 s** (the person holds still at the end, or is coming back slowly), or when the head is back below half of the maximum, or after 12 s. A small movement that goes straight back (< 12°, e.g. a glance at the keyboard) is a **false start**: the app waits again (「請再做一次」) and keeps that small maximum only if nothing better comes. A very stiff neck that only reaches 9° but holds it is measured normally.
3. **Back to the centre** (`return`): 「很好！」 with the maximum; the next movement starts once the head has been back within 8° for 0.4 s (at least 1.5 s, at most 6 s).

All timings are in seconds (never frame counts) and the One-Euro filter uses real timestamps, so the flow and the results are the same at 15, 30 or 60 fps (`tests/test_flow.py::test_same_result_at_any_fps`). The constants are at the top of `neck_rom/session.py`.

Results are saved to `data/<user>/<timestamp>.json` with `rom_head` (filtered head angle), `rom_head_raw`, `rom_neck` (trunk subtracted), `max_trunk` (trunk actually subtracted), `max_trunk_raw` (Pose angle before the guards), `compensation`, `no_motion`, `wait_s` (seconds from the instruction to the start of the movement — useful data on how long older adults need), `end_reason` (`hold` / `returned` / `timeout` / `manual` / `small` / `no_motion`), the number of valid frames and `rejected` (rejected frames per reason). `rom` is `rom_neck` only when compensation was detected, otherwise `rom_head`.

Trunk compensation guards (MediaPipe Pose partly infers shoulder depth from the head, so a head-only turn can make the shoulders appear to move 15–30°): trunk angles below 8° are ignored; for rotation, only as much trunk turn is counted as the 2D shoulder width narrowing supports (`acos(width / width_at_calibration)`, ignored if the width shrank less than 2%); and never more than half of the head angle is subtracted. "Move closer" is only a hint (based on forehead-to-chin face height); it does not reject frames.

### Result screen and comments

Six tiles, left and right side by side (前屈 | 後仰, 左側彎 | 右側彎, 左轉 | 右轉), each with the value, a bar against the reference value (light mark), the status (良好 ≥ 75 %, 稍受限 50–75 %, 受限 < 50 % of the reference) and, with trunk compensation, the uncorrected value (orange mark) and the shoulder angle. The **小提醒 / Notes** panel (`neck_rom/feedback.py`) adds at most five short comments: which movements are below the reference (with "a little lower is common at an older age"), a large left/right difference (≥ 10° and ≥ 20 % of the larger side), trunk compensation, movements not measured, and one piece of advice — keep moving (all good), gentle daily stretching + screen at eye level + "if it hurts or feels numb, see a doctor or physiotherapist" (some limitation), or "a doctor or physiotherapist can check this further" (any movement < 50 %). The wording describes and never diagnoses; `tests/test_feedback.py` checks the rules and that the comment texts contain no diagnostic words.

## 3. Checking the angle signs (do this first with a real webcam)

Press **D** (debug mode): the top-right corner shows `yaw / pitch / roll` and `肩膀 yaw / roll` (shoulders) and the head axes are drawn at the nose. Check after calibrating (or directly on the home screen, using the absolute values):

- turn the head to the subject's **own left** → **yaw positive**
- look **up** → **pitch positive**
- **left ear towards left shoulder** → **roll positive**
- **left shoulder moves back** → shoulder yaw positive; **lean the trunk to the left** → shoulder roll positive

If an axis has the wrong sign, flip the sign of that axis only, in `angles_from_matrix` (or `trunk_angles`) in **`neck_rom/geometry.py`**. Do not change it anywhere else.

**Automated checks done (2026-11-28):**
- `pytest`: 76 tests pass. They cover the angle ↔ matrix round trip, the physical meaning of every sign with synthetic landmarks, calibration while sitting 15° off-axis, the shoulder signs, the 6-movement flow with a simulated slow-reading person (including trunk compensation, false starts, no movement, wrong direction, noise, a very stiff neck, the same results at 15/30/60 fps), the result comments, every screen state in both languages (font sizes, disclaimer, nothing off-screen), the webcam thread with a fake camera driver, and the voice guidance (which sentence at which step, cutting / queueing / dropping clips, all 32 voice files present, beeps ≤ 1 kHz).
- Synthetic video (`tools/make_test_video.py`, `portrait.jpg` rotated ±25° in the image plane, the "person" starts each movement 3.5 s after the instruction): tilt left = 24.5° and tilt right = 25.0° (head), so **the head roll sign is correct**; a quick 10° wiggle before the right tilt is ignored as a false start; the four movements that cannot be faked with a flat photo end as "no movement detected" after the reminder. With Pose enabled the shoulders rotate together with the image, and the app reports `compensation=True` with about 17° of trunk movement, so **the trunk_roll sign is correct too**.
- Voice timeline with `test.mp4` played in real time (`--realtime --sound on`): every cue at the right moment, no frame drops (30.0 fps).
- **Not yet checked:** how the voice sounds to older adults (volume, speed, voice choice), the yaw/pitch signs and the motion trigger with a real person in front of a webcam, the real webcam frame rate (the development PC has no webcam), and the stability of `trunk_yaw` (it fluctuates by about ±3–4° on a still video).

## 4. Speed (fps)

Measured on the development PC (Intel i7-14700, no webcam; a laptop CPU is usually 1.5–2× slower), 1280×720 frames:

| Step | Before | Now |
|---|---|---|
| Face Landmarker | 5.2 ms | 5.2 ms (main thread) |
| Pose Landmarker | 7.5 ms, after the face model | 7.5 ms **in its own thread, in parallel** (MediaPipe releases the Python GIL) |
| Drawing the screen | 7.7 ms (full-frame BGR→PIL→BGR for the text) | 2–3 ms (each text is rendered once into a cached sprite and alpha-blended; rounded panels with uint8 OpenCV only) |
| `imshow` + `waitKey(1)` on Windows | **15.5 ms** (the default 15.6 ms timer tick) | 2–2.6 ms (`timeBeginPeriod(1)` while the app runs) |
| Webcam read | blocking, in the main loop | own thread, always the newest frame, MJPG + 60 fps requested |
| **Max frame rate, same 60 fps clip, with window** | **31.6 fps** | **57 fps** (every frame processed), **60.0 fps** played in real time like a webcam |

Making the input image smaller does **not** speed MediaPipe up (both models resize internally: 5.1–5.2 ms at 1280×720, 960×540 and 640×360), so the full 720p frame is kept.

**The app cannot show more frames than the webcam delivers.** Many laptop webcams give at most 30 fps at 1280×720 (some give 60 fps only at 640×480, or only with MJPG). To check the demo laptop:

```bash
python tools/camera_probe.py                       # what the webcam really delivers, per mode
python run.py --debug                              # "FPS" = app, "cam" = webcam, "pose" = Hz, ms per step
```

and use the suggested `--cam-size / --cam-fps / --cam-fourcc / --cam-backend` if needed. The performance summary is also printed in the terminal when the app closes. Without a webcam the live (threaded) path can be tested with a 60 fps video: `python tools/make_test_video.py --fps 60 --out test60.mp4`, then `python run.py --video test60.mp4 --realtime --auto --debug`.

## 5. Tests

```bash
pytest -q                                            # no webcam needed
python tools/make_test_video.py                      # creates test.mp4 (114 s, follows the motion-triggered flow)
python run.py --video test.mp4 --auto --headless --save-screens out/ --user test
python run.py --video test.mp4 --auto --headless --save-screens out_en/ --user test --lang en
python run.py --video test.mp4 --auto --headless --no-pose --user test
```

The video runs print a results table (with `wait` = seconds until the movement started and `end` = why the measurement ended) and a performance summary in the terminal. Use `--user test` so test runs do not mix with a real person's history. The team should also **record its own video of about 2 minutes** doing all 6 movements (run it with `--auto`), both for repeatable testing and as a backup video for the demo.

## 6. Project layout

```
neck_rom/geometry.py   angle convention, head matrix from landmarks, shoulder angles  (the ONLY place to fix signs)
neck_rom/filters.py    One-Euro filter
neck_rom/capture.py    webcam thread (newest frame, measured fps), video file, real-time video, Windows timer
neck_rom/tracker.py    MediaPipe Face + Pose Landmarker (Tasks API, VIDEO mode); Pose in its own thread
neck_rom/session.py    calibration, filtering, outlier rejection, motion-triggered 6-movement flow, ROM, trunk compensation
neck_rom/feedback.py   short comments for the result screen (rules, no UI code)
neck_rom/audio.py      voice guidance: when to speak (VoiceCues), WAV player thread, beeps
neck_rom/i18n.py       all UI strings (zh default, en)
neck_rom/ui.py         drawing with OpenCV + Pillow text sprites (CJK font): live / result / history screens
neck_rom/app.py        main loop, CLI, keys, JSON saving, CSV log, screenshots, performance summary
neck_rom/storage.py    save / load sessions
tools/make_test_video.py  builds a test video from portrait.jpg (simulated slow-reading person)
tools/camera_probe.py     lists the sizes / frame rates the webcam really delivers
tools/make_voice.py       makes assets/voice/<lang>/*.wav offline with the Windows voices
tools/compare_paper_model.py  offline comparison: the paper's model vs MediaPipe on BIWI (docs/paper_vs_mediapipe.md)
assets/voice/zh|en/       the 16 spoken lines per language (WAV, committed)
docs/                     comparison results and figures for the poster
```

## 7. Limitations

- **Not a diagnostic device.** It is only meant for tracking trends yourself.
- **Flexion / extension are not corrected for trunk movement** (that needs the hips in view, which a laptop webcam usually cannot see). This is future work.
- `trunk_yaw` comes from `pose_world_landmarks` (depth estimated from a 2D image), so it is noisier than `trunk_roll`.
- The head angle is built from a few landmarks (eyes, forehead, chin), not from a full 3D head model, so large rotations are less accurate. On the BIWI test images the error grows from 3.2° (head turned less than 30°) to 7.6° (50° or more), and the face is not found in 29 % of the images turned 50° or more ([docs/paper_vs_mediapipe.md](docs/paper_vs_mediapipe.md)).
- The motion trigger cannot read intentions: looking down at the keyboard for a while during 「請慢慢低頭」 counts as flexion. Quick glances are ignored (false start), and the helper can press R or C to redo it.
- The **reference values** (50/60/45/45/80/80° in `session.py`) are typical values for healthy adults; older adults are usually lower. The status colours and the comments are relative to these values. **Cite a specific source** (e.g. the AMA Guides, or an age-stratified review) and adjust the numbers if needed before putting them on slides.
- Small test group (2–3 older adults), not enough for statistical conclusions.
- **Do not commit** the older adults' `data/` to a public repo (`.gitignore` already excludes it).

Original paper: Chotikkakamthorn et al., *Computers in Biology and Medicine* 195, 110620 (2025). We retrained the paper's model with the authors' code and compared it offline with this app's MediaPipe head pose on the same BIWI test images: mean absolute error 3.40° (paper model) vs 3.56° (MediaPipe); MediaPipe is weaker when the head is turned 50° or more. Results, figures and limits of the comparison: [docs/paper_vs_mediapipe.md](docs/paper_vs_mediapipe.md) (script: `tools/compare_paper_model.py`). The demo uses MediaPipe because it is several times faster on an ordinary laptop CPU (9 vs 55 ms per image in our test) and also gives the shoulders needed for trunk compensation.
