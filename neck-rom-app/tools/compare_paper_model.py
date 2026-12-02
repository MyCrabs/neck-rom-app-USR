"""Offline accuracy comparison: the paper's head pose model vs this app's MediaPipe head pose.

Both are run on the same BIWI test images (the 70/30 split of the paper's code) and compared
with BIWI's ground-truth angles. Results and the poster figure: docs/paper_vs_mediapipe.md.

Paper: Chotikkakamthorn et al., Computers in Biology and Medicine 195, 110620 (2025).
Code:  https://github.com/nickuntitled/pyramid_based_HPE (MIT). Its trained weights are no
longer downloadable, so the model was retrained on BIWI with the README settings of that repo
(100 epochs); the comparison uses the last epoch, not the best one on the test set.

The two models need two Python environments, so there are three steps
(run from neck-rom-app/; PAPER = folder of the pyramid_based_HPE clone):

  # 1. MediaPipe, with the app's own angle code and settings (this app's .venv)
  python tools/compare_paper_model.py mediapipe --biwi PAPER/datasets/BIWI
  # 2. the paper's model (an environment with torch + the paper's requirements, scipy, matplotlib)
  python tools/compare_paper_model.py paper --paper-repo PAPER
  # 3. table + figure (the same environment as step 2: needs scipy + matplotlib)
  python tools/compare_paper_model.py report

Fairness: the app's angles use its own sign convention, Euler axis order and "zero" (eyes /
forehead-chin line), which differ from BIWI's. The sign of each axis, the axis order and one
constant offset per axis are chosen on every 10th TRAINING image only and then applied
unchanged to the test images. The app itself calibrates on each person's neutral pose, so a
constant offset does not affect the measured range of motion.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
TRAIN_SUBSET_STEP = 10
YAW_BINS = [(0, 30), (30, 50), (50, 90)]


def read_list(biwi: Path, name: str) -> list[str]:
    return [l.strip() for l in (biwi / name).read_text().splitlines() if l.strip()]


def load_gt(biwi: Path, names: list[str]) -> np.ndarray:
    return np.array([np.load(biwi / f"{n}.npz")["pose"] for n in names], dtype=float)


# --------------------------------------------------------------------------- 1. MediaPipe
def run_mediapipe(args) -> None:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    sys.path.insert(0, str(APP))
    from neck_rom import geometry as g
    from neck_rom.tracker import FACE_MODEL, Tracker

    # same confidence threshold as the live app (Tracker default)
    conf = inspect.signature(Tracker.__init__).parameters["face_conf"].default
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.IMAGE,    # independent images, no tracking
        num_faces=1,
        min_face_detection_confidence=conf,
        min_face_presence_confidence=conf,
    ))
    biwi = Path(args.biwi)

    def predict(names):
        res, ms = np.full((len(names), 3), np.nan), []
        for i, n in enumerate(names):
            bgr = np.uint8(np.load(biwi / f"{n}.npz")["image"])        # stored as BGR
            h, w = bgr.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            r = face.detect(img)
            ms.append(1000 * (time.perf_counter() - t0))
            if r.face_landmarks:
                res[i] = g.angles_from_matrix(g.head_matrix_from_landmarks(r.face_landmarks[0], w, h))
        return res, ms

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    train = read_list(biwi, "biwi_train.txt")[::TRAIN_SUBSET_STEP]
    p_train, _ = predict(train)
    np.save(out / "mp_train.npy", p_train)
    np.save(out / "gt_train.npy", load_gt(biwi, train))
    test = read_list(biwi, "biwi_test.txt")
    p_test, ms = predict(test)
    np.save(out / "mp_test.npy", p_test)
    np.save(out / "gt_test_mp.npy", load_gt(biwi, test))
    (out / "mp_info.json").write_text(json.dumps({
        "face_conf": conf, "median_ms": float(np.median(ms[20:])), "mean_ms": float(np.mean(ms[20:]))}))
    print(f"MediaPipe (face_conf {conf}): train subset {np.isfinite(p_train[:, 0]).sum()}/{len(train)} faces, "
          f"test {np.isfinite(p_test[:, 0]).sum()}/{len(test)} faces, median {np.median(ms[20:]):.1f} ms/image")


# --------------------------------------------------------------------------- 2. paper model
def run_paper(args) -> None:
    import torch
    from torchvision import transforms

    repo = Path(args.paper_repo).resolve()
    biwi = Path(args.biwi).resolve() if args.biwi else repo / "datasets" / "BIWI"
    snapshot = Path(args.snapshot).resolve() if args.snapshot else repo / "workdirs_BIWI" / "snapshots" / "100.pkl"
    out = Path(args.out).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import data as hpe_data                      # the paper's own BIWI loader
    from model import nice_model

    tf = transforms.Compose([                    # = test.py for --dataset BIWI
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = hpe_data.BIWI_kinect(str(biwi), str(biwi / "biwi_test.txt"), None, tf, pose_300wlp2biwi=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = nice_model(pretrained=False, network="efficientnet_v2_s", start_size=224)
    sd = torch.load(snapshot, map_location="cpu")
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.to(dev).eval()
    soft = torch.nn.Softmax(dim=1)
    idx20 = torch.arange(20, dtype=torch.float32, device=dev)
    idx10 = torch.arange(10, dtype=torch.float32, device=dev)

    preds, gts = [], []
    with torch.no_grad():
        for images, _, cont, _, _ in loader:
            o = model(images.to(dev))
            ang = [torch.sum(soft(c) * idx10, 1) * 20 - 100 + torch.sum(soft(s) * idx20, 1)
                   for c, s in zip(o[0::2], o[1::2])]          # yaw, pitch, roll (= test.py)
            preds.append(torch.stack(ang, 1).cpu().numpy())
            gts.append(cont.numpy())

        # CPU speed, batch 1 (as in a live app)
        m_cpu, x = model.to("cpu"), torch.randn(1, 3, 224, 224)
        for _ in range(5):
            m_cpu(x)
        t0 = time.perf_counter()
        for _ in range(30):
            m_cpu(x)
        cpu_ms = (time.perf_counter() - t0) / 30 * 1000

    out.mkdir(exist_ok=True)
    np.save(out / "paper_test.npy", np.concatenate(preds))
    np.save(out / "gt_test.npy", np.concatenate(gts))
    (out / "paper_info.json").write_text(json.dumps({"snapshot": snapshot.name, "cpu_ms": cpu_ms,
                                                     "cpu_threads": torch.get_num_threads()}))
    print(f"paper model: {len(ds)} test images, CPU {cpu_ms:.1f} ms/image ({torch.get_num_threads()} threads)")


# --------------------------------------------------------------------------- 3. report
def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def mae(pred, gt):
    return np.mean(np.abs(wrap(pred - gt)), axis=0)


def to_convention(a: np.ndarray, order: str) -> np.ndarray:
    """Re-split the app's head orientation into Euler angles with another axis order
    (Y = yaw, X = pitch, Z = roll). The app's matrix is R = Ry(yaw) Rx(-pitch) Rz(-roll)."""
    from scipy.spatial.transform import Rotation
    out = np.full_like(a, np.nan)
    ok = np.isfinite(a[:, 0])
    R = Rotation.from_euler("YXZ", np.stack([a[ok, 0], -a[ok, 1], -a[ok, 2]], 1), degrees=True)
    e = R.as_euler(order, degrees=True)
    for i, axis in enumerate(order):
        out[ok, "YXZ".index(axis.upper())] = e[:, i]
    return out


def fit_sign_offset(pred, gt):
    ok = np.isfinite(pred[:, 0])
    sign = np.array([1.0 if np.corrcoef(pred[ok, k], gt[ok, k])[0, 1] > 0 else -1.0 for k in range(3)])
    return sign, np.median(gt[ok] - sign * pred[ok], axis=0)


def report(args) -> None:
    out = Path(args.out)
    gt, paper = np.load(out / "gt_test.npy"), np.load(out / "paper_test.npy")
    assert np.allclose(gt, np.load(out / "gt_test_mp.npy"), atol=1e-4), "test lists differ"
    mp_test, mp_train, gt_train = (np.load(out / f) for f in ("mp_test.npy", "mp_train.npy", "gt_train.npy"))
    mp_info = json.loads((out / "mp_info.json").read_text())
    paper_info = json.loads((out / "paper_info.json").read_text())
    ok = np.isfinite(mp_test[:, 0])
    ok_tr = np.isfinite(mp_train[:, 0])

    # axis order + sign + offset chosen on the training subset only
    best = None
    for order in ["YXZ", "ZYX", "XYZ", "ZXY", "XZY", "YZX", "zyx", "xyz"]:
        tr = to_convention(mp_train, order)
        s, o = fit_sign_offset(tr, gt_train)
        err = mae(s * tr[ok_tr] + o, gt_train[ok_tr]).mean()
        if best is None or err < best[0]:
            best = (err, order, s, o)
    _, order, sign, offset = best
    conv = sign * to_convention(mp_test, order)
    mp = conv + offset
    s_app, o_app = fit_sign_offset(mp_train, gt_train)
    mp_app = s_app * mp_test + o_app

    def row(label, e, n):
        return f"| {label} | {n} | " + " | ".join(f"{x:.2f}" for x in e) + f" | **{e.mean():.2f}** |"

    by_bin = []
    for lo, hi in YAW_BINS:
        in_bin = (np.abs(gt[:, 0]) >= lo) & (np.abs(gt[:, 0]) < hi)
        m = in_bin & ok
        by_bin.append(dict(lo=lo, hi=hi, n=int(in_bin.sum()), n_face=int(m.sum()),
                           paper=float(mae(paper[m], gt[m]).mean()), mp=float(mae(mp[m], gt[m]).mean())))

    lines = [
        "| | Images | Yaw | Pitch | Roll | Mean |",
        "|---|---|---|---|---|---|",
        row("Paper model (retrained), all test images", mae(paper, gt), len(gt)),
        row("Paper model, images where MediaPipe finds a face", mae(paper[ok], gt[ok]), int(ok.sum())),
        row("MediaPipe (app), same angle convention as BIWI", mae(mp[ok], gt[ok]), int(ok.sum())),
        row("MediaPipe (app), same, without the constant offset", mae(conv[ok], gt[ok]), int(ok.sum())),
        row("MediaPipe (app), the app's own Euler convention", mae(mp_app[ok], gt[ok]), int(ok.sum())),
        "",
        "| True head turn (abs. yaw) | Images | MediaPipe finds no face | Paper model | MediaPipe |",
        "|---|---|---|---|---|",
        *[f"| {b['lo']}–{b['hi']}° | {b['n']} | {b['n'] - b['n_face']} | {b['paper']:.2f} | {b['mp']:.2f} |"
          for b in by_bin],
        "",
        f"MediaPipe finds a face in {int(ok.sum())}/{len(gt)} test images (face_conf {mp_info['face_conf']}). "
        f"Axis order chosen on the training subset: `{order}` (scipy; the app uses `YXZ`), "
        f"sign {sign.tolist()}, offset {', '.join(f'{v:+.1f}' for v in offset)} deg (yaw, pitch, roll).",
        f"CPU speed: MediaPipe Face Landmarker {mp_info['median_ms']:.1f} ms/image (median); "
        f"paper model {paper_info['cpu_ms']:.1f} ms/image (batch 1, {paper_info['cpu_threads']} threads), "
        "without the face detection it also needs.",
        f"True angle range of the test images: yaw {gt[:, 0].min():.0f}…{gt[:, 0].max():.0f}, "
        f"pitch {gt[:, 1].min():.0f}…{gt[:, 1].max():.0f}, roll {gt[:, 2].min():.0f}…{gt[:, 2].max():.0f} deg.",
    ]
    text = "\n".join(lines)
    (out / "results.md").write_text(text + "\n", encoding="utf-8")
    (out / "by_yaw.json").write_text(json.dumps(by_bin, indent=1))
    print(text)
    for lang in ("en", "zh"):
        figure(by_bin, out / f"paper_vs_mediapipe_{lang}.png", lang)
    print(f"figures: {out / 'paper_vs_mediapipe_en.png'}, {out / 'paper_vs_mediapipe_zh.png'}")


TXT = {
    "en": dict(title="Head pose error on the BIWI test set", ylabel="Mean absolute error (°)",
               xlabel="True left/right head turn", paper="Paper model (retrained by us)",
               mp="MediaPipe (this app)", lost="no face: {k}/{n}", n="{n} images"),
    "zh": dict(title="頭部姿態誤差（BIWI 測試集）", ylabel="平均絕對誤差（°）",
               xlabel="實際左右轉頭角度", paper="論文模型（本組重新訓練）",
               mp="MediaPipe（本系統）", lost="未偵測到臉：{k}/{n}", n="{n} 張"),
}


def figure(by_bin, path: Path, lang: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = TXT[lang]
    # reference categorical palette, slots 1 + 2 (validated pair); chrome from the same system
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    # first installed CJK font, then Latin fonts as per-glyph fallback (JhengHei has no "≥")
    cjk = [f for f in ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC"] if f in installed]
    latin = [f for f in ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in installed]
    plt.rcParams["font.family"] = ((cjk[:1] if lang == "zh" else []) + latin) or ["sans-serif"]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(by_bin))
    w, gap = 0.34, 0.02
    bp = ax.bar(x - (w + gap) / 2, [b["paper"] for b in by_bin], w, color=BLUE, label=t["paper"], zorder=3)
    bm = ax.bar(x + (w + gap) / 2, [b["mp"] for b in by_bin], w, color=ORANGE, label=t["mp"], zorder=3)
    for bars in (bp, bm):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.12, f"{r.get_height():.1f}°",
                    ha="center", va="bottom", fontsize=11, color=INK)
    ymax = max(max(b["paper"], b["mp"]) for b in by_bin)
    for i, b in enumerate(by_bin):
        lost = b["n"] - b["n_face"]
        if lost / b["n"] >= 0.1:      # only where it matters
            ax.text(i + (w + gap) / 2, by_bin[i]["mp"] + 0.75, t["lost"].format(k=lost, n=b["n"]),
                    ha="center", va="bottom", fontsize=9.5, color=INK2)
    labels = [("< 30°" if b["lo"] == 0 else (f"≥ {b['lo']}°" if b["hi"] >= 90 else f"{b['lo']}–{b['hi']}°"))
              + "\n" + t["n"].format(n=b["n"]) for b in by_bin]
    ax.set_xticks(x, labels, fontsize=11, color=INK)
    ax.set_xlabel(t["xlabel"], fontsize=11, color=INK2, labelpad=8)
    ax.set_ylabel(t["ylabel"], fontsize=11, color=INK2)
    ax.set_ylim(0, ymax * 1.22)
    ax.tick_params(axis="y", colors=MUTED, labelsize=10, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_title(t["title"], fontsize=14, color=INK, loc="left", pad=26)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.09), ncol=2, frameon=False, fontsize=10.5,
              labelcolor=INK, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["mediapipe", "paper", "report"])
    ap.add_argument("--biwi", help="BIWI folder of the paper's code (*.npz, biwi_train.txt, biwi_test.txt)")
    ap.add_argument("--paper-repo", help="folder of the pyramid_based_HPE clone (step 'paper')")
    ap.add_argument("--snapshot", help="trained weights (default: PAPER/workdirs_BIWI/snapshots/100.pkl)")
    ap.add_argument("--out", default=str(APP / "out_compare"), help="output folder (git-ignored)")
    args = ap.parse_args()
    if args.step == "mediapipe" and not args.biwi:
        ap.error("--biwi is required")
    if args.step == "paper" and not args.paper_repo:
        ap.error("--paper-repo is required")
    {"mediapipe": run_mediapipe, "paper": run_paper, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
