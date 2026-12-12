# Cross-Condition Visual Odometry

**Which feature matches can a monocular VO front end trust when the image is degraded, and does that knowledge transfer to conditions it never saw?**

A small, interpretable model scores each KLT correspondence from local tracking and motion cues. It is trained on four synthetic degradations on KITTI 00, then tested on unseen degradations, two other KITTI sequences and real snow, rain, night and overcast drives from Boreas.

![FB error vs learned reliability on an unseen snow frame](docs/assets/teaser_fb_vs_learned.png)
<sub>One unseen-snow KITTI frame; colour = rank within the frame (green = trusted), rings = top 40, magenta × = top-ranked geometric outliers. Scores come from a compact model retrained by <code>docs/assets/make_figure_inputs.py</code>; all numbers below come from the full study.</sub>

## Key findings

| | finding |
|---|---|
| ✅ **Reliability** | Learned scores rank matches better than forward-backward (FB) error on every test set: **+0.05 to +0.08 AUC** on KITTI, **+0.02 to +0.07** on real Boreas snow, rain and overcast. |
| ✅ **Generalization** | The gain holds on degradations and sequences never used in training. Global image statistics do not transfer. |
| ⚠️ **Pose** | Better ranking does **not** give better relative pose. With spatially stratified sampling, learned ≈ FB (KITTI 07: −0.27 pts, CI [−0.78, +0.24]). |
| ⚠️ **3D** | Low-reliability points are 38% geometric outliers vs ~6% for the most reliable, but the final two-view reconstruction is unchanged. |
| ❌ **Real night** | No significant gain (+0.019, CI [−0.021, +0.062]). |

## Method

![Architecture](docs/assets/architecture.png)

1. **Data:** KITTI odometry 00 / 05 / 07 (grayscale, GT poses) and four Boreas drives.
2. **Degradation:** 7 synthetic families × 3 levels. Train on fog, night, blur and rain; never train on snow, JPEG or glare.
3. **Tracking:** FAST + pyramidal KLT with 12 cues per match (FB / LK error, texture, track age, position, flow consistency).
4. **Reliability:** gradient-boosted classifier predicting whether a match is a *geometric inlier*, i.e. within 1 px (Sampson distance) of the ground-truth epipolar geometry.
5. **Pose:** OpenCV USAC PROSAC ordered by the score, one sample per 8×4 grid cell first, verified against MAGSAC++. Errors are measured in rotation and translation direction; no ground-truth scale is used.
6. **VO trajectory:** frame-to-frame poses chained into a camera path (plus scale-ambiguous two-view 3D points).

## Data and conditions

![Conditions](docs/assets/data_conditions.png)
<sub>Rows 1–2: synthetic degradations on KITTI (heavy level; * = never used for training). Row 3: real Boreas drives.</sub>

| evaluation set | what it tests | frames |
|---|---|---:|
| KITTI 00, unseen family | degradation generalization | 2,578 |
| KITTI 05 | sequence generalization | 3,161 |
| KITTI 07 | untouched confirmation, loaded only after all choices were frozen | 3,095 |
| Boreas snow / rain / night / overcast | real conditions, frozen model | 199 each |

## Results

**Correspondence reliability.** Per-frame ROC-AUC with paired block-bootstrap 95% CIs:

| evaluation set | learned | FB | Δ [95% CI] |
|---|---:|---:|---|
| KITTI 00, unseen family | 0.869 | 0.787 | +0.082 [+0.075, +0.090] |
| KITTI 05 | 0.854 | 0.783 | +0.071 [+0.065, +0.077] |
| KITTI 07 (untouched) | 0.861 | 0.794 | +0.067 [+0.060, +0.073] |
| Boreas snow | 0.905 | 0.837 | +0.068 [+0.062, +0.074] |
| Boreas rain | 0.827 | 0.803 | +0.024 [+0.016, +0.032] |
| Boreas overcast | 0.865 | 0.831 | +0.034 [+0.021, +0.045] |
| Boreas night | 0.704 | 0.685 | +0.019 [−0.021, +0.062] |

**VO trajectory.** Frame-to-frame poses chained over the first 250 frames of the untouched KITTI 07 sequence. Monocular VO has no metric scale, so each step's length is taken from ground truth (for plotting only); rotation and direction come from each estimator. ATE = RMS position error. Scores come from the same compact model as the opening figure (`docs/assets/make_vo_trajectories.py`).

![VO trajectories on KITTI 07](docs/assets/vo_trajectories.png)

On clean and unseen-snow frames, the gridded pipelines (FB and learned) stay close to ground truth while MAGSAC++ drifts. Under heavy rain with lens drops every method drifts. A single run per condition, so small ATE differences are not meaningful; the frame-level statistics below are the real test.

**Relative pose.** Accurate frames (rotation < 0.5° and direction < 5°), as % of all frames:

| method | KITTI 00 | KITTI 05 | KITTI 07 |
|---|---:|---:|---:|
| RANSAC | 72.7 | 77.0 | 78.8 |
| MAGSAC++ | 76.1 | 80.2 | 80.1 |
| PROSAC + verification, FB order + grid | 88.1 | 89.2 | **89.3** |
| PROSAC + verification, learned order + grid | **88.6** | **89.6** | 89.1 |

Most of the gain over RANSAC and MAGSAC++ comes from the robust-estimation pipeline itself. The learned score ties with FB once sampling is spatially spread.

![Reliability and pose](docs/assets/results_reliability_pose.png)

**3D.** Triangulating all matches and binning them by predicted reliability: low-reliability points are mostly geometric outliers, but depth precision does not improve with reliability.

![Reconstruction](docs/assets/results_reconstruction.png)

Full tables are in [`results/tables/`](results/tables/), and a written summary is in [`results/summary.md`](results/summary.md).

## Limitations

- The degradations are synthetic image corruptions, not physical weather models.
- Only 3 KITTI sequences and 4 short Boreas segments. The bootstrap resamples frames, not sequences.
- Labels follow the static-scene geometry, so moving objects count as outliers.
- No metric scale and no mapping. This is a front-end study, not a SLAM system.

## Run it

```bash
git clone https://github.com/aksh1009/cross-condition-visual-odometry.git
cd cross-condition-visual-odometry
pip install -r requirements.txt

VO_CONFIG=configs/quick.yaml jupyter nbconvert --execute --to notebook notebooks/reliability_vo.ipynb   # smoke test, ~40 min
VO_CONFIG=configs/full.yaml  jupyter nbconvert --execute --to notebook notebooks/reliability_vo.ipynb \
    --ExecutePreprocessor.timeout=20000                                                              # published numbers, ~80 min
```

The notebook also runs on Google Colab as-is. It downloads only the KITTI frames it needs (~0.3 GB) and, optionally, Boreas (~2.4 GB). The code is CPU-only, and the pipeline runs at about 29 FPS on one core. See [methodology](docs/methodology.md), [reproducibility](docs/reproducibility.md) and [datasets](docs/datasets.md).

```
notebooks/   full study, executed (plus a clean copy)
src/         data_loader, degradations, feature_tracker, reliability_model,
             pose_estimation, spatial_sampling, reconstruction, evaluation
configs/     default / quick / full
results/     figures, tables, summary
docs/        methodology, reproducibility, datasets, README figures + scripts
```

**Next step:** coverage-aware learning, i.e. training the reliability model to favour spatially spread, geometrically useful matches instead of applying a grid after ranking.

<details>
<summary><b>References</b></summary>

- Geiger, Lenz, Urtasun. *Are we ready for autonomous driving? The KITTI vision benchmark suite.* CVPR 2012.
- Burnett et al. *Boreas: A multi-season autonomous driving dataset.* IJRR 2023.
- Lucas, Kanade. *An iterative image registration technique.* IJCAI 1981; Bouguet. *Pyramidal implementation of the Lucas-Kanade tracker.* 2000.
- Rosten, Drummond. *Machine learning for high-speed corner detection.* ECCV 2006.
- Kalal, Mikolajczyk, Matas. *Forward-backward error: automatic detection of tracking failures.* ICPR 2010.
- Fischler, Bolles. *Random sample consensus.* CACM 1981.
- Chum, Matas. *Matching with PROSAC.* CVPR 2005.
- Barath et al. *MAGSAC++, a fast, reliable and accurate robust estimator.* CVPR 2020.
- Nistér. *An efficient solution to the five-point relative pose problem.* TPAMI 2004.
- Hartley, Zisserman. *Multiple View Geometry in Computer Vision.* 2004.
- Scaramuzza, Fraundorfer. *Visual odometry, part I.* IEEE RAM 2011.
- Hendrycks, Dietterich. *Benchmarking robustness to common corruptions.* ICLR 2019.
- Holm. *A simple sequentially rejective multiple test procedure.* Scand. J. Statistics 1979.

</details>

MIT License · KITTI and Boreas are not redistributed.
