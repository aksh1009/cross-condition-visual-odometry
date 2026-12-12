# Cross-condition generalization of feature reliability for robust monocular visual odometry

A lightweight, interpretable study of **which feature correspondences a monocular visual odometry (VO) front end should trust** when the image is degraded by fog, low light, blur, precipitation, compression or glare. A gradient-boosted model looks only at local tracking and motion cues for each match and predicts whether the match is consistent with the camera's ego-motion. It is trained on four synthetic degradation families on KITTI 00 and tested on unseen degradation families, two other KITTI sequences and four real adverse-condition drives from Boreas.

**Main finding.** Local tracking and motion cues rank correspondences clearly better than the standard forward-backward (FB) tracking error, and this transfers to unseen degradations, unseen sequences and real snow, rain and overcast imagery. Better ranking alone does **not** produce better relative poses. With spatially stratified sampling, the learned ranking beats random ordering but shows no measurable advantage over FB ranking with the same sampling.

## Motivation

Classical VO pipelines usually filter tracks with heuristics such as FB error, then rely on RANSAC to reject the rest. Under adverse conditions these heuristics break down in different ways: fog removes contrast, low light adds noise, rain and snow add moving occluders. Learned VO systems can be more robust but are heavy and hard to interpret. This project asks a narrower question: can a small, inspectable model of correspondence reliability generalize across conditions it never saw, and if so, does that help the geometry downstream?

## Research questions

| | question | status |
|---|---|---|
| **H1** correspondence reliability | Do local tracking cues predict geometric correspondence reliability better than FB error? | **supported** on every evaluation set except real night |
| **H2** generalization | Does the model trained on some synthetic families transfer to unseen families, other sequences and real imagery? | **supported** for degradations and sequences; **partly** for real imagery (not night) |
| **H3** geometric utility *(investigation)* | Does better ranking give better relative pose, and how do spatial coverage and verification change that? | **not supported** as a gain over FB with the same sampling |
| **H4** reconstruction relevance *(investigation)* | Do reliability scores identify geometrically inconsistent points in two-view reconstruction? | **partly**: they separate inconsistent points, but the aggregate reconstruction does not change |

"Reliability" always means **geometric inlier**: Sampson distance below 1 px to the ground-truth epipolar geometry of the static scene. That is not the same as visual correctness. A perfectly tracked point on a moving car is a geometric outlier.

**Pre-stated primary comparisons.** (1) Per-frame AUC of the learned model vs FB on each evaluation set. (2) On the untouched KITTI 07 sequence, accurate-frame rate of learned ranking + spatial grid vs FB ranking + spatial grid. Everything else is secondary, and those comparisons are Holm-corrected.

## Method

```mermaid
flowchart LR
    A[KITTI / Boreas frames] --> B[Synthetic degradation<br/>7 families x 3 levels]
    B --> C[FAST + pyramidal KLT<br/>FB gate 2 px]
    C --> D[12 local cues per match]
    C --> E[Label: Sampson distance<br/>to GT epipolar geometry &lt; 1 px]
    D --> F[Gradient-boosted classifier<br/>leave-one-family-out]
    E --> F
    F --> G[Reliability score per match]
    G --> H[PROSAC ordering + spatial grid<br/>+ verification vs MAGSAC++]
    H --> I[Essential matrix: R, t direction]
    I --> J[Rotation and translation-<br/>direction error, no GT scale]
    I --> K[Scale-ambiguous two-view<br/>triangulation]
```

* **Cues** (per match): FB error, LK residual, corner strength, local contrast in both frames, gradient, track age, normalized image position, flow magnitude, deviation from neighbours' flow, local density.
* **Model:** `HistGradientBoostingClassifier`, 3 seeds, one model class on purpose. Compared against random scores, the FB heuristic, a global-image-cue model and a combined model.
* **Pose:** OpenCV USAC on normalized coordinates. RANSAC, MAGSAC++, PROSAC with random / FB / learned ordering, verification against a MAGSAC++ hypothesis, an optional spatial grid (size chosen on a validation block, 8×4), and optional refinement.
* **Statistics:** paired block bootstrap over frames (blocks of 10, checked at 25 and 50), Holm correction for secondary comparisons.

Full details: [`docs/methodology.md`](docs/methodology.md).

## Experimental setup

| evaluation set | what it tests | frames |
|---|---|---|
| KITTI 00, held-out training family | in-family generalization to new frames | test block 700–999, leave-one-family-out |
| KITTI 00, unseen family (snow, JPEG, glare) | **degradation generalization** | test block 700–999 |
| KITTI 05 | **sequence generalization** | 0–249, all 7 families |
| KITTI 07 | **untouched confirmation**, loaded only after every design choice was frozen | 0–249, all 7 families |
| Boreas snow / rain / night / overcast | **real conditions**, frozen KITTI model | 200 per drive |

| setting | value |
|---|---|
| Training data | KITTI 00 frames 0–499: clean + fog, night, motion blur, rain at 3 levels |
| Validation | KITTI 00 frames 550–649 (grid size and calibration only) |
| Label | geometric inlier, Sampson distance < 1 px (0.5 and 2 px checked) |
| Frame outcomes | starved (< 10 matches), failed (no model / < 30 inliers), catastrophic (rot > 2° or dir > 10°), accurate (rot < 0.5° and dir < 5°); denominator = all frames |
| Scale | no ground-truth scale anywhere |
| Hardware | single CPU core, x86-64 cloud VM; no GPU |

## Results

All numbers come from the full run in `notebooks/reliability_vo.ipynb`. Every table is in [`results/tables/`](results/tables/), and a longer summary is in [`results/summary.md`](results/summary.md).

### 1. Correspondence reliability (H1, H2)

Per-frame ROC-AUC, mean over 3 seeds, on frames with at least 5 inliers and 5 outliers. Difference = learned − FB, paired block-bootstrap 95% CI.

| evaluation set | frames | learned | FB error | difference | 95% CI (block 10) | 95% CI (block 50) |
|---|---:|---:|---:|---:|---|---|
| KITTI 00, held-out training family | 3193 | 0.834 | 0.781 | +0.053 | [+0.049, +0.056] | [+0.046, +0.059] |
| KITTI 00, unseen family | 2578 | 0.869 | 0.787 | +0.082 | [+0.075, +0.090] | [+0.068, +0.097] |
| KITTI 05, external sequence | 3161 | 0.854 | 0.783 | +0.071 | [+0.065, +0.077] | [+0.059, +0.083] |
| KITTI 07, untouched sequence | 3095 | 0.861 | 0.794 | +0.067 | [+0.060, +0.073] | [+0.055, +0.079] |
| Boreas snow (real) | 199 | 0.905 | 0.837 | +0.068 | [+0.062, +0.074] | [+0.060, +0.079] |
| Boreas rain (real) | 198 | 0.827 | 0.803 | +0.024 | [+0.016, +0.032] | [+0.017, +0.031] |
| Boreas overcast (real) | 191 | 0.865 | 0.831 | +0.034 | [+0.021, +0.045] | [+0.021, +0.047] |
| Boreas night (real) | 95 | 0.704 | 0.685 | +0.019 | [−0.021, +0.062] | [+0.004, +0.044] |

Adding global image cues (brightness, contrast, sharpness, noise, saturation) to the local cues more than doubles the in-distribution to out-of-distribution drop (0.053 vs 0.020). Nested feature sets show that FB + LK error plus two motion-consistency cues give almost all of the gain.

![Reliability AUC](results/figures/fig02_reliability_auc.png)

### 2. Relative pose (H3)

Accurate-frame rate and catastrophic-frame rate (% of **all** frames, including starved and failed ones).

| method | KITTI 00 accurate | KITTI 00 catastrophic | KITTI 05 accurate | KITTI 05 catastrophic | KITTI 07 accurate | KITTI 07 catastrophic |
|---|---:|---:|---:|---:|---:|---:|
| RANSAC | 72.7 | 7.9 | 77.0 | 7.5 | 78.8 | 7.0 |
| MAGSAC++ | 76.1 | 10.4 | 80.2 | 8.1 | 80.1 | 9.1 |
| verified, random order | 87.2 | 4.0 | 88.3 | 4.4 | 87.9 | 4.8 |
| verified, FB order | 87.8 | 3.3 | 89.3 | 3.3 | 88.8 | 4.2 |
| verified, learned order | 87.1 | 3.8 | 89.5 | 3.0 | 88.4 | 4.0 |
| verified, random order + grid | 87.2 | 4.1 | 88.2 | 4.3 | 88.2 | 4.7 |
| verified, FB order + grid | 88.1 | 3.3 | 89.2 | 3.6 | 89.3 | 4.3 |
| verified, learned order + grid | 88.6 | 3.0 | 89.6 | 3.4 | 89.1 | 4.0 |
| verified, oracle order (upper bound) | 91.0 | 1.9 | – | – | – | – |

Frames: 4,485 (KITTI 00 test, 15 conditions), 3,735 (KITTI 05), 3,735 (KITTI 07).

* **Primary comparison (KITTI 07):** learned + grid vs FB + grid = −0.27 points [−0.78, +0.24]. **No measurable advantage.**
* Learned + grid vs random + grid on KITTI 07: +0.88 [+0.29, +1.50].
* Most of the gain over RANSAC and MAGSAC++ comes from OpenCV's USAC PROSAC with local optimisation and from verification, not from the learned score.

![Where pose gains come from](results/figures/fig04b_pose_gain_attribution.png)

**Why ranking does not become pose accuracy.** In heavily contaminated frames the learned top-5 matches are 86% correct vs 77% for FB, but they cluster in 6–8% of the image width. PROSAC's first samples then constrain the epipolar geometry poorly. A spatial grid fixes the clustering but also lets the FB ranking catch up.

### 3. Scale-ambiguous two-view reconstruction (H4)

Using the learned-ranking pose, **all** matches of a frame pair are triangulated (unit baseline, never metric) and binned by predicted reliability within the frame.

| reliability tier | points | from geometric-outlier matches | median reprojection error (px) | median relative depth error |
|---|---:|---:|---:|---:|
| lowest third | 203,289 | 29.6% | 0.171 | 1.2% |
| middle third | 161,567 | 11.2% | 0.091 | 1.2% |
| highest third | 73,608 | 6.8% | 0.075 | 1.3% |

With the standard filtering (cheirality, reprojection < 1 px, parallax ≥ 0.5°), clouds built from random, FB and learned rankings do not differ: 7.9% contamination and about 1.0% median depth error for all three, over 1,794 frame pairs each. Reliability identifies **wrong** points, not **imprecise** ones.

![Reliability vs triangulation](results/figures/fig09b_reliability_vs_triangulation.png)

### Real conditions (Boreas)

![Boreas](results/figures/fig12_boreas_results.png)

On snow, rain and overcast every verified method reaches 99–100% accurate frames, so these segments cannot separate rankings. Real night fails for every method (29–37% accurate). A timestamp-offset sweep suggests a camera-to-pose offset of about −20 to −50 ms; the pre-stated offset of 0 ms was kept, so Boreas labels carry some extra noise, most of all at night.

### Runtime

One CPU core, 1241×376 frames, PNG read to pose: 32.9 ms per frame (30 FPS) for FB + grid and 34.3 ms (29 FPS) for learned + grid. The reliability model itself takes 3.3 ms per frame.

## Limitations

* **Synthetic degradations** are controlled image corruptions, not physical weather models.
* **Few independent sequences.** Three KITTI sequences and four 20-second Boreas segments. Bootstrap intervals resample frames and do not cover sequence-to-sequence variation.
* **Geometric labels** depend on ground-truth pose accuracy and treat dynamic objects as outliers.
* **No scale and no map.** Poses are evaluated as rotation and translation direction; reconstruction is two-view and scale-ambiguous. This is not a SLAM system.
* **Real night** is not solved: few matches, noisy labels, no significant gain over FB.
* The learned model is **not** shown to improve pose accuracy over FB ranking with the same spatial sampling.

## Repository layout

```
cross-condition-visual-odometry/
├── notebooks/reliability_vo.ipynb   # the full study, executed, with all figures
│   notebooks/reliability_vo_clean.ipynb  # same notebook without outputs
├── src/                              # the same code as importable modules
│   ├── data_loader.py  degradations.py  feature_tracker.py  reliability_model.py
│   ├── pose_estimation.py  spatial_sampling.py  reconstruction.py  evaluation.py
├── configs/                          # default.yaml, quick.yaml, full.yaml
├── results/figures/  results/tables/  results/summary.md  results/point_clouds/  results/provenance/
├── docs/methodology.md  docs/reproducibility.md  docs/datasets.md
├── tests/smoke_test.py
├── requirements.txt  environment.yml  LICENSE  CITATION.cff
```

## Installation and reproduction

Tested with Python 3.13 and the exact versions in `requirements.txt`.

```bash
git clone https://github.com/aksh1009/cross-condition-visual-odometry.git
cd cross-condition-visual-odometry
pip install -r requirements.txt

# quick smoke test: shorter blocks, about 40 minutes; numbers are NOT the published ones
VO_CONFIG=configs/quick.yaml jupyter nbconvert --to notebook --execute notebooks/reliability_vo.ipynb --output quick_run.ipynb

# full run: about 80 minutes on a 4-core x86-64 VM after the downloads (~0.3 GB KITTI + ~2.4 GB Boreas)
VO_CONFIG=configs/full.yaml jupyter nbconvert --to notebook --execute notebooks/reliability_vo.ipynb --output full_run.ipynb --ExecutePreprocessor.timeout=20000
```

On Google Colab, open the notebook and run all cells; it writes to `/content/kitti` and `/content/vo_results` by default. Data is downloaded automatically (KITTI frames are read from the official zip with HTTP range requests). Every cache file name includes a hash of the code and parameters that produced it, so a changed setting never reuses a stale result. See [`docs/reproducibility.md`](docs/reproducibility.md) and [`docs/datasets.md`](docs/datasets.md).

## References

* A. Geiger, P. Lenz, R. Urtasun. *Are we ready for autonomous driving? The KITTI vision benchmark suite.* CVPR 2012.
* K. Burnett et al. *Boreas: A multi-season autonomous driving dataset.* IJRR 2023.
* B. D. Lucas, T. Kanade. *An iterative image registration technique with an application to stereo vision.* IJCAI 1981.
* C. Tomasi, T. Kanade. *Detection and tracking of point features.* CMU-CS-91-132, 1991.
* J.-Y. Bouguet. *Pyramidal implementation of the Lucas Kanade feature tracker.* Intel, 2000.
* E. Rosten, T. Drummond. *Machine learning for high-speed corner detection.* ECCV 2006.
* Z. Kalal, K. Mikolajczyk, J. Matas. *Forward-backward error: automatic detection of tracking failures.* ICPR 2010.
* M. A. Fischler, R. C. Bolles. *Random sample consensus.* Communications of the ACM, 1981.
* O. Chum, J. Matas. *Matching with PROSAC: progressive sample consensus.* CVPR 2005.
* D. Barath, J. Noskova, M. Ivashechkin, J. Matas. *MAGSAC++, a fast, reliable and accurate robust estimator.* CVPR 2020.
* D. Nistér. *An efficient solution to the five-point relative pose problem.* IEEE TPAMI, 2004.
* R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision.* Cambridge University Press, 2nd ed., 2004.
* D. Scaramuzza, F. Fraundorfer. *Visual odometry, part I: the first 30 years and fundamentals.* IEEE Robotics & Automation Magazine, 2011.
* J. Engel, V. Koltun, D. Cremers. *Direct sparse odometry.* IEEE TPAMI, 2018.
* R. Mur-Artal, J. M. M. Montiel, J. D. Tardós. *ORB-SLAM: a versatile and accurate monocular SLAM system.* IEEE T-RO, 2015.
* D. Hendrycks, T. Dietterich. *Benchmarking neural network robustness to common corruptions and perturbations.* ICLR 2019.
* S. Holm. *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 1979.

## Next step

**Coverage-aware learning:** train the reliability model with an objective that rewards spatially spread, geometrically useful matches, instead of applying a spatial grid after ranking.

## License

Code: MIT (see `LICENSE`). KITTI and Boreas are not redistributed and keep their own licences.
