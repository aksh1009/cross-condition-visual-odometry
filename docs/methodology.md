# Methodology

This document describes what the notebook does and why, in the order it runs. Numbers are in `results/summary.md` and `results/tables/`.

## 1. Question

Monocular visual odometry (VO) estimates relative camera motion from tracked feature correspondences. Adverse conditions such as fog, low light, blur and precipitation corrupt those correspondences. The project asks four questions:

* **H1, correspondence reliability.** Can local feature-tracking cues predict geometric correspondence reliability better than the conventional forward-backward (FB) error?
* **H2, generalization.** Does a reliability model trained on some synthetic degradation families generalize to unseen degradation families, to other driving sequences and to real adverse-condition imagery?
* **H3, geometric utility (investigation).** Does better ranking translate into better relative-pose estimation, and how do spatial coverage and robust verification change that relationship?
* **H4, reconstruction relevance (investigation).** Do predicted reliability scores identify geometrically inconsistent points in scale-ambiguous two-view reconstruction?

H1 and H2 are the main claims. H3 and H4 are investigations and are reported whether or not they show a gain.

**Pre-stated primary comparisons.**
1. Per-frame ROC-AUC, learned local-cue model vs FB error, on each evaluation set.
2. On the untouched KITTI 07 sequence: accurate-frame rate of learned ranking + spatial grid vs FB ranking + spatial grid.

All other comparisons are secondary. Their p-values are Holm-corrected within each family of tests.

## 2. Pipeline

```mermaid
flowchart LR
    A[KITTI / Boreas frames] --> B[Synthetic degradation<br/>7 families x 3 levels]
    B --> C[FAST + pyramidal KLT<br/>FB gate 2 px]
    C --> D[12 local cues per match<br/>5 global cues per frame]
    C --> E[Label: Sampson distance<br/>to GT epipolar geometry &lt; 1 px]
    D --> F[Gradient-boosted classifier<br/>leave-one-family-out]
    E --> F
    F --> G[Reliability score per match]
    G --> H[PROSAC ordering, optional spatial grid,<br/>verification vs MAGSAC++]
    H --> I[Essential matrix -> R, t direction]
    I --> J[Pose metrics: rotation and<br/>translation-direction error]
    I --> K[Scale-ambiguous two-view<br/>triangulation]
```

## 3. Data and splits

See `docs/datasets.md` for sources and download details.

| evaluation set | what it tests | frames |
|---|---|---|
| KITTI 00, held-out training family | in-family generalization to new frames | test block 700–999 |
| KITTI 00, unseen family (snow, JPEG, glare) | degradation generalization | test block 700–999 |
| KITTI 05 | sequence generalization, all families | 0–249 |
| KITTI 07 | untouched confirmation, loaded only after all design choices were frozen | 0–249 |
| Boreas snow / rain / night / overcast | real adverse conditions, frozen KITTI model | 200 per drive |

KITTI 00 is split into frame-disjoint blocks (train 0–499, validation 550–649, test 700–999) with 50-frame gaps. A fresh tracker is created for every block and condition, so no track crosses a split boundary. Leave-one-family-out training: for each of the four training families, a model is trained on the other three plus clean frames, and tested on the held-out one.

## 4. Synthetic degradations

Seven families at three severity levels: fog, night, motion blur and rain are used for training; snow, JPEG and glare are never trained on. They are controlled image corruptions that target mechanisms that break tracking (contrast loss, noise, blur, occluding overlays, compression, saturation). They are not physical weather simulations. Parameters are listed in the notebook, section 2.

## 5. Tracking, cues and labels

FAST corners are tracked with pyramidal Lucas-Kanade (21x21 window, 3 levels). The forward-backward gate is deliberately loose (2 px), so borderline tracks survive and the model has something to decide.

Per match, 12 local cues are extracted, in four groups:

| group | cues |
|---|---|
| tracking | `fb_err`, `lk_err` |
| texture | `min_eig`, `loc_std`, `loc_std_prev`, `grad_cur` |
| track age | `age` |
| motion consistency | `flow_mag`, `flow_dev` |
| position / density | `row`, `col`, `dens` |

Five global image cues (brightness, contrast, sharpness, noise estimate, saturated fraction) are used only by the `global-only` and `combined` models.

**Label.** A match is a *geometric inlier* if its Sampson distance to the ground-truth essential matrix is below 1 px (0.5 and 2 px are checked as a sensitivity analysis). This measures consistency with the camera's own motion through a static scene, not visual correctness: a perfectly tracked point on a moving car is a geometric outlier. Ground-truth pose error puts a floor on label quality, which the notebook estimates on clean frames.

## 6. Reliability model

`sklearn.ensemble.HistGradientBoostingClassifier` (200 iterations, 31 leaves), 3 seeds. Only one model class is used on purpose; the question is which information predicts reliability, not which classifier is best. Compared scorers:

* `random`: random scores (sanity floor)
* `fb heuristic`: negative FB error (the conventional baseline)
* `local`: the 12 local cues (the main model)
* `global-only`: the 5 frame-level cues (cannot rank within a frame, AUC 0.5 by construction; included as a control)
* `combined`: local + global
* `frame-relative`: local cues standardized within each frame

Nested feature sets (tracking only, + motion, + position, all 12) and permutation importance show which cue groups carry the signal.

**Metric.** ROC-AUC is computed per frame, on frames with at least 5 inliers and 5 outliers, then averaged. This asks the question VO cares about: can the score rank the matches of one image pair. Calibration (ECE, Brier score, log loss, reliability diagrams) is computed over pooled matches.

## 7. Pose estimation

Every method estimates an essential matrix with OpenCV's USAC framework on normalized coordinates (threshold 1/f):

| method | what it is |
|---|---|
| RANSAC | `cv2.findEssentialMat`, classic RANSAC |
| MAGSAC++ | USAC MAGSAC++ |
| PROSAC-{random, fb, rel} | USAC PROSAC with local optimization; matches sorted by random, FB or learned score |
| verified-X | PROSAC-X hypothesis and MAGSAC++ hypothesis; the one with more inliers wins |
| verified-X-grid | as above, with the score order interleaved over a spatial grid so the first samples cover the image |
| + refine / + weighted refine | non-linear refinement of the pose on the inliers, optionally weighted by the reliability score |
| verified-oracle | ordering by the ground-truth label (upper bound, not a method) |

The grid size for the learned ranking (none, 4x2, 8x4, 12x6) is chosen on the KITTI 00 validation block and frozen before the test blocks, KITTI 05, KITTI 07 or Boreas are evaluated.

**Frame outcomes.** No ground-truth scale is used. Every frame gets one outcome:

* *starved*: fewer than 10 matches
* *failed*: no model, or fewer than 30 inliers
* *catastrophic*: rotation error above 2 degrees, or translation-direction error above 10 degrees
* *accurate*: rotation error below 0.5 degrees and direction error below 5 degrees

The denominator is always all frames. Thresholds are varied (rotation 0.25/0.5/1 degrees, direction 2/5/10 degrees) as a sensitivity analysis.

## 8. Statistics

* Paired block bootstrap over frames (2000 resamples, blocks of 10 consecutive frames; block lengths 25 and 50 checked) for every difference in AUC or accurate-frame rate.
* The bootstrap resamples frames, not sequences. The number of independent sequences is small (KITTI 00, 05, 07 and four Boreas drives), so the CIs describe frame-level variability and do not cover sequence-to-sequence variability.
* Holm correction within each family of secondary comparisons.

## 9. Reconstruction

Two-view triangulation with the estimated pose and a unit baseline, so depths are scale-ambiguous and never metric. Points are kept if they are in front of both cameras, reproject within 1 px and have at least 0.5 degrees of parallax. Each point is compared with the same match triangulated with the ground-truth rotation and translation direction, after median scale alignment. A point is called inconsistent if its relative depth error is large. Points are binned by reliability score to see whether low-score points are the inconsistent ones.

## 10. Real conditions (Boreas)

The KITTI-trained model is applied without retraining to 200-frame segments of four Boreas drives (snow, rain, night, overcast). Segment rule: windows start at frame 300, 350, ...; every frame must have speed above 4 m/s; the window a third of the way through the qualifying list is used. Images are downscaled by 2 and cropped to 1224x376 around the principal point, so the focal length (about 720 px) matches KITTI. Pose convention checks (motion direction, timestamp spacing, rotation vs angular rate) and a timestamp-offset sweep (plus or minus 100 ms) are reported.

## 11. What this project does not claim

* It is not a SLAM system and builds no map.
* It does not claim that the learned score improves pose accuracy over FB ranking with the same spatial grid.
* The synthetic degradations are not physical weather models.
