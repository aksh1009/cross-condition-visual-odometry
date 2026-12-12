"""KITTI odometry download (HTTP range requests into the official zip) and loading.

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import os, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from remotezip import RemoteZip

ROOT = os.environ.get("KITTI_ROOT", "./data/kitti")
_local = threading.local()

GRAY_URL  = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip"
POSES_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip"

def fetch_sequence(seq, n):
    with RemoteZip(POSES_URL) as z: z.extract(f"dataset/poses/{seq}.txt", ROOT)
    with RemoteZip(GRAY_URL) as z: z.extract(f"dataset/sequences/{seq}/calib.txt", ROOT)
    def get(name):
        if not os.path.exists(f"{ROOT}/{name}"):
            if not hasattr(_local, "z"): _local.z = RemoteZip(GRAY_URL)
            _local.z.extract(name, ROOT)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, [f"dataset/sequences/{seq}/image_0/{i:06d}.png" for i in range(n)]))

def load_sequence(seq, n):
    d = f"{ROOT}/dataset"
    K = np.array(open(f"{d}/sequences/{seq}/calib.txt").readline().split()[1:], float).reshape(3, 4)[:, :3]
    GT = np.tile(np.eye(4), (n, 1, 1)); GT[:, :3, :] = np.loadtxt(f"{d}/poses/{seq}.txt").reshape(-1, 3, 4)[:n]
    imgs = [cv2.imread(f"{d}/sequences/{seq}/image_0/{i:06d}.png", cv2.IMREAD_GRAYSCALE) for i in range(n)]
    return dict(seq=seq, K=K, GT=GT, imgs=imgs)
