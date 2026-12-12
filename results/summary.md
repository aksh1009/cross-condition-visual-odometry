# Results summary

Full run, `configs/full.yaml`. All tables referenced here are in `results/tables/`, all figures in `results/figures/`. Intervals are 95% paired block-bootstrap CIs over frames (blocks of 10 unless stated). They do not cover sequence-to-sequence variation.

## H1 and H2: correspondence reliability and generalization

**Primary comparison 1** (`auc_local_vs_fb_ci.csv`, `bootstrap_block_sensitivity.csv`): per-frame AUC, learned (local cues, 3-seed mean) − FB error.

| evaluation set | frames | learned | FB | difference [CI, block 10] | CI, block 50 | learned better in % of frames |
|---|---:|---:|---:|---|---|---:|
| KITTI 00, held-out training family | 3193 | 0.834 | 0.781 | +0.053 [+0.049, +0.056] | [+0.046, +0.059] | 85.1 |
| KITTI 00, unseen family | 2578 | 0.869 | 0.787 | +0.082 [+0.075, +0.090] | [+0.068, +0.097] | 89.3 |
| KITTI 05, external sequence | 3161 | 0.854 | 0.783 | +0.071 [+0.065, +0.077] | [+0.059, +0.083] | 86.6 |
| KITTI 07, untouched sequence | 3095 | 0.861 | 0.794 | +0.067 [+0.060, +0.073] | [+0.055, +0.079] | 84.9 |
| Boreas snow | 199 | 0.905 | 0.837 | +0.068 [+0.062, +0.074] | [+0.060, +0.079] | 95.5 |
| Boreas rain | 198 | 0.827 | 0.803 | +0.024 [+0.016, +0.032] | [+0.017, +0.031] | 78.8 |
| Boreas overcast | 191 | 0.865 | 0.831 | +0.034 [+0.021, +0.045] | [+0.021, +0.047] | 82.7 |
| Boreas night | 95 | 0.704 | 0.685 | +0.019 [−0.021, +0.062] | [+0.004, +0.044] | 58.9 |

This table pools all evaluable frames with equal weight; `reliability_summary_table.csv` averages per condition first, so its means differ slightly (e.g. 0.829 vs 0.834).

* **Generalization gap** (`reliability_summary_table.csv`): in-distribution → held-out family drop is 0.020 for the local model and 0.053 for local + global image cues. Global-only scoring cannot rank within a frame (0.5 by construction).
* **Severity** (`auc_by_severity.csv`): learned − FB averages +0.062 / +0.067 / +0.064 at light / medium / heavy. Largest on snow (+0.15 to +0.18) and rain (+0.09 to +0.11). No gain under heavy fog.
* **Feature sets** (`nested_feature_sets.csv`, `permutation_importance.csv`): FB + LK error alone ≈ FB heuristic; adding the two motion-consistency cues gives +0.045 to +0.068; position and density add ≤ 0.007; texture cues ≤ 0.003 each in permutation importance. `flow_dev` is by far the most important cue (0.094 AUC drop).
* **Label threshold** (`threshold_sensitivity.csv`): learned > FB at 0.5, 1 and 2 px on every group.
* **Calibration** (`calibration_metrics.csv`, `calibration_by_family.csv`): raw ECE 0.011–0.035, Brier 0.079–0.087, log loss 0.27–0.30 on held-out sets; isotonic recalibration did not help. Computed over pooled matches.
* **Track age and image region** (`auc_by_age_and_region.csv`): learned > FB in every bin. Largest gain for brand-new tracks (0.853 vs 0.777, 48% of matches); both scores are weakest at the bottom of the image (near road surface, 0.67–0.71 vs 0.61–0.65).

## H3: relative pose

`pose_summary_all_datasets.csv`, `pose_gain_attribution.csv` (Holm-adjusted p-values), `kitti07_confirmation_ci.csv`.

| method | KITTI 00 accurate % | KITTI 05 accurate % | KITTI 07 accurate % |
|---|---:|---:|---:|
| RANSAC | 72.7 | 77.0 | 78.8 |
| MAGSAC++ | 76.1 | 80.2 | 80.1 |
| verified, random order | 87.2 | 88.3 | 87.9 |
| verified, FB order | 87.8 | 89.3 | 88.8 |
| verified, learned order | 87.1 | 89.5 | 88.4 |
| verified, FB order + 8×4 grid | 88.1 | 89.2 | 89.3 |
| verified, learned order + 8×4 grid | 88.6 | 89.6 | 89.1 |
| verified, oracle order | 91.0 | – | – |

* **Primary comparison 2 (KITTI 07):** learned + grid − FB + grid = −0.27 [−0.78, +0.24] (−0.80 to +0.27 across block lengths). Not confirmed.
* Gain attribution on KITTI 00: MAGSAC++ over RANSAC +3.4; USAC PROSAC with local optimisation (random order) over MAGSAC++ +10.0; verification +1.0; FB over random order +0.6 (n.s.); learned over FB order −0.65 (n.s.); grid with the learned ranking +1.45 (Holm-significant); learned + grid over FB + grid +0.49 (n.s.); unweighted refinement +0.85; reliability weights in refinement +0.22 (n.s. after Holm).
* Grid size (`grid_size_sensitivity.csv`): chosen on the validation block (8×4), then frozen. All grids are within about 1.7 points on the test sets.
* Threshold sensitivity (`pose_threshold_sensitivity.csv`) and error percentiles (`pose_error_percentiles.csv`): at every combination of rotation threshold 0.25 / 0.5 / 1° and direction threshold 2 / 5 / 10°, the gridded verified methods stay 5–17 points above MAGSAC++, and learned + grid and FB + grid stay within 1.5 points of each other.

## H4: two-view reconstruction

`reconstruction_reliability_tiers.csv`, `reconstruction_by_reliability_decile*.csv`, `reconstruction_summary.csv`, `reconstruction_paired_ci.csv`, `reconstruction_per_condition.csv`.

* Contamination (points from geometric-outlier matches) falls from 38.2% in the lowest reliability decile to about 6% in the top deciles; reprojection error from 0.29 to 0.07 px.
* Depth error vs the GT-pose triangulation is flat across deciles (1.0–1.2%), and depth spread across the three ranking poses rises slightly with reliability.
* With standard filtering, random, FB and learned rankings give the same clouds (7.9% contamination, ~426 points per pair, 1,794 pairs each); no paired difference is significant, in any condition.

## Boreas (real conditions)

`external_sequence_eval_boreas.csv`, `boreas_convention_checks.csv`, `boreas_timestamp_offset.csv`.

* Convention checks pass on all four drives (motion along +z in 100% of frames, 100 ms frame spacing, rotation correlates with logged angular rate at 0.52–0.68).
* Pose on snow, rain and overcast is saturated (99–100% accurate for every verified method). Learned + grid vs MAGSAC++ pooled +3.5 [+1.4, +5.8]; vs FB + grid pooled −0.38 [−1.52, +0.88].
* Night: 29–37% accurate for every method, 56–71 of 199 frames failed.
* Label outlier rate is lowest at a −20 ms (snow, rain, overcast) or −50 ms (night) pose-lookup offset; results use the pre-stated 0 ms.

## Runtime

`runtime_end_to_end.csv`, one core of a 4-core x86-64 VM: 32.9 ms/frame (30 FPS) FB + grid, 34.3 ms/frame (29 FPS) learned + grid; reliability inference 3.3 ms/frame.
