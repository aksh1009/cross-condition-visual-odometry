# Reproducibility

## Environment
* The published run used the package versions in `requirements.txt`. The exact Python, package versions and hardware of every run are written to `<output_dir>/run_config.json` by the setup cell.
* The pipeline is CPU-only (no GPU), single-threaded Python/OpenCV.
* OpenCV ≥ 4.14 note: `findEssentialMat` with USAC methods is called on *normalized* coordinates with an identity camera matrix and a threshold of 1 px / f. With pixel coordinates plus K, these methods return no model in 4.14.

## Running
```bash
pip install -r requirements.txt
VO_CONFIG=configs/quick.yaml jupyter nbconvert --to notebook --execute notebooks/reliability_vo.ipynb --output quick_run.ipynb   # smoke test, ~40 min
VO_CONFIG=configs/full.yaml  jupyter nbconvert --to notebook --execute notebooks/reliability_vo.ipynb --output full_run.ipynb    # published numbers, ~80 min on 4 cores after downloads
```
Paths in the configs are relative to the directory the notebook runs in. In Colab, open the notebook and run all cells: without `VO_CONFIG`, it uses `/content/kitti` and `/content/vo_results`.

## Seeds and splits
* Reliability models: `HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31)` with seeds 0, 1 and 2. Training rows are subsampled with the same seed.
* Random orderings use a per-frame seed (`np.random.default_rng(frame_index)`), so every method sees the same "random" order.
* Splits are fixed frame blocks with 50-frame gaps, and every block and condition gets a fresh tracker. The audit cell (3.1) asserts both, and that KITTI 07 is not loaded before section 7b.
* The Boreas segments are chosen by a fixed rule based only on logged vehicle speed (section 9).

## Caches
* Each expensive step (tracking, pose estimation, reconstruction, Boreas) is cached as `<kind>_<hash>_<mode>.pkl`. The hash is computed from the *source code* of every function involved, plus the parameters (degradation levels, blocks, cues, model settings).
* Changing any of these changes the file name, so an old result can never be silently reused. A `.json` file next to each cache records the hash, the time, the package versions and the configuration.
* `clean_run: true` deletes all caches before running. `reuse_legacy_cache` (default off) is only for caches written by earlier notebook versions.
* After a Colab disconnect, rerun all cells: completed steps load from the cache.

## What is and isn't claimed
* QUICK mode is a smoke test. All reported numbers come from the full run.
* Runtime numbers are single-core measurements on the machine in `run_config.json`, not a real-time claim.
* All pose results are scale-free (rotation and translation-direction errors). The two-view reconstruction has a unit baseline and is not metric.
