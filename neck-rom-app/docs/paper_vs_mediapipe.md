# The paper's model vs this app's MediaPipe head pose (offline, BIWI)

The idea of this project comes from Chotikkakamthorn et al., *Medical application of deep-learning-based head pose estimation from RGB image sequence*, Computers in Biology and Medicine 195, 110620 (2025). The demo uses MediaPipe instead of the paper's model. This page shows, on the same test images, how much accuracy that choice costs and what it gains.

![Head pose error by head turn](paper_vs_mediapipe_en.png)

A Traditional Chinese version for the poster: [`paper_vs_mediapipe_zh.png`](paper_vs_mediapipe_zh.png).

## What was compared

- **Data:** BIWI Kinect Head Pose, as prepared by the paper's code (70/30 split, 3,331 test images, face crops 320×320, ground-truth yaw / pitch / roll).
- **Paper model:** the authors' code ([pyramid_based_HPE](https://github.com/nickuntitled/pyramid_based_HPE), MIT, EfficientNetV2-S). The authors' trained weights can no longer be downloaded, so we retrained it on the BIWI training split with the settings from that repository's README (100 epochs, batch 32, lr 1e-5, augmentation 0.5, flip). It starts from the official ImageNet-21k weights, because the authors' `pretrained_effv2_s.pkl` is also gone. We report the **last epoch**; picking the best epoch on the test set would mean tuning on the test set.
- **MediaPipe:** exactly what the app computes: Face Landmarker with the app's confidence threshold, then `neck_rom.geometry` (eyes + forehead–chin line → head matrix → angles). Each image is processed on its own, without tracking.

## Results (mean absolute error, degrees)

| | Images | Yaw | Pitch | Roll | Mean |
|---|---|---|---|---|---|
| Paper model (retrained), all test images | 3,331 | 4.02 | 4.05 | 2.32 | **3.46** |
| Paper model, images where MediaPipe finds a face | 3,258 | 3.98 | 4.01 | 2.20 | **3.40** |
| MediaPipe (this app), same images | 3,258 | 3.13 | 4.86 | 2.69 | **3.56** |

For reference, the paper reports 2.16° on BIWI. That result uses pre-training on 300W_LP, which the authors' README recommends and which we did not do.

| True head turn (absolute yaw) | Images | MediaPipe finds no face | Paper model | MediaPipe |
|---|---|---|---|---|
| < 30° | 2,757 | 26 | 3.32 | 3.25 |
| 30–50° | 422 | 3 | 3.34 | 4.54 |
| ≥ 50° | 152 | **44 (29 %)** | 5.47 | **7.64** |

Speed on a CPU (lab desktop, batch 1): MediaPipe Face Landmarker **9 ms** per image; paper model **55 ms** per image, plus the face detection it needs to crop the face.

## What this means

- When the head is turned less than 30° (most images), the two are equally accurate (3.3° vs 3.2°). Overall, MediaPipe is 0.16° worse.
- MediaPipe is several times faster on a CPU and also gives the shoulders (MediaPipe Pose) that trunk compensation needs. That is why the demo uses it on an ordinary laptop without a GPU.
- **Limitation:** for large rotations (≥ 50°), MediaPipe's error rises to 7.6° and it loses the face in about 3 of 10 images. Rotation is the movement with the largest reference value (80°). The live app tracks the face from frame to frame and uses a lower confidence threshold, which helps, but it does not remove this limit. A possible next step is a hybrid: MediaPipe for live guidance, the paper's model only to re-measure the few frames at the maximum angle.

## How fair is this

- MediaPipe's angles follow the app's own conventions (sign, Euler axis order, and a "zero" defined by the eyes and the forehead–chin line). To compare them with BIWI, the sign of each axis, the axis order and one constant offset per axis were chosen on every 10th **training** image only, then applied unchanged to the test images. The app calibrates on each person's neutral pose, so a constant offset does not change the measured range of motion. Without the offset, MediaPipe's mean error is 3.96°; with the app's own Euler order, it is 3.77°.
- The comparison favours the paper's model: it was trained on BIWI (same Kinect camera, same lab), while MediaPipe has never seen BIWI.
- BIWI shows about 20 adults in a lab, not older adults in front of a laptop webcam. Accuracy in real use still has to be checked with a reference sensor (a phone IMU on the head), ideally running both models on the same recordings.

## Reproduce

[`tools/compare_paper_model.py`](../tools/compare_paper_model.py) runs both models and writes the tables and the two figures to `out_compare/` (git-ignored). It needs a clone of the paper's repository with its prepared BIWI data and trained weights; neither is in this repository. The docstring at the top of the script has the three commands.
