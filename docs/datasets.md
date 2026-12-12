# Datasets

Neither dataset is redistributed in this repository. Download them yourself and follow their terms of use.

## KITTI odometry (required)
* Source: the KITTI Vision Benchmark Suite, odometry benchmark (Geiger et al., CVPR 2012).
* Files used: `data_odometry_gray.zip` (grayscale images and `calib.txt`) and `data_odometry_poses.zip` (ground-truth poses for sequences 00–10).
* Sequences and frames (full mode):

  | sequence | frames | role |
  |---|---|---|
  | 00 | 0–999 | train 0–499, val 550–649, test 700–999 |
  | 05 | 0–249 | external sequence test |
  | 07 | 0–249 | untouched confirmation test |

* Download: the notebook pulls only the needed PNGs straight out of the official zip with HTTP range requests (`remotezip`), about 0.3 GB in total. The full zip is ~22 GB and is not needed.
* Expected layout (created automatically):
  ```
  data/kitti/dataset/poses/{00,05,07}.txt
  data/kitti/dataset/sequences/{00,05,07}/calib.txt
  data/kitti/dataset/sequences/{00,05,07}/image_0/000000.png ...
  ```
* Licence: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (see the KITTI website).

## Boreas (optional, section 9 only)
* Source: Boreas multi-season autonomous-driving dataset (Burnett et al., IJRR 2023), public S3 bucket `s3://boreas`.
* Drives used: `boreas-2021-01-26-11-22` (snow), `boreas-2021-04-29-15-55` (rain), `boreas-2021-09-14-20-00` (night), `boreas-2021-04-15-18-55` (overcast).
* Files used per drive: `applanix/camera_poses.csv`, `calib/P_camera.txt` and 200 consecutive `camera/<timestamp>.png` images (≈ 0.6 GB per drive, ≈ 2.4 GB total). Lidar and radar are not downloaded or used.
* The notebook converts each image to a 1224×376 grayscale crop, caches the crops as one compressed array per drive and deletes the PNGs.
* Ground-truth poses are used only for labels and evaluation. The model is trained on KITTI only and is frozen.
* Licence: see the Boreas website / devkit (`utiasASRL/pyboreas`).
* Set `run_boreas: false` to skip this section; nothing else depends on it.
