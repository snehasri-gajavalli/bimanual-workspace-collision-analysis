"""Shared collision-free workspace coverage for one mounting configuration.

Definitions
-----------
* The world workspace is discretised into cubic voxels (default 0.10 m).
* A sample is a pair ``(q_left, q_right)`` of joint vectors drawn uniformly
  within joint limits. It is *collision-free* if neither arm self-collides and
  the arms do not collide with each other.
* An arm *covers* a voxel if its end-effector lies inside it in at least one
  collision-free sample.
* **Shared collision-free coverage** = number of voxels covered by BOTH arms.
  (The two covering samples may be different samples.)
"""
from __future__ import annotations

import numpy as np

from .arm import Arm
from .bimanual import BimanualRobot
from .collision import BimanualCollisionChecker
from .mounting import Mounting

_OFF, _K = 512, 1024


def voxel_keys(P: np.ndarray, voxel: float) -> np.ndarray:
    idx = np.floor(P / voxel).astype(np.int64) + _OFF
    return (idx[:, 0] * _K + idx[:, 1]) * _K + idx[:, 2]


def key_to_center(keys: np.ndarray, voxel: float) -> np.ndarray:
    k = np.asarray(keys, dtype=np.int64)
    iz, iy, ix = k % _K, (k // _K) % _K, k // (_K * _K)
    return (np.stack([ix, iy, iz], axis=1) - _OFF + 0.5) * voxel


def analyze_mounting(mounting: Mounting, q_left: np.ndarray, q_right: np.ndarray, voxel: float = 0.10, keep_points: bool = False) -> dict:
    robot = BimanualRobot(mounting)
    checker = BimanualCollisionChecker(robot.left, mounting)
    col = checker.check(q_left, q_right)
    free = ~col.any
    pl, pr = robot.ee_positions_world(q_left, q_right)

    kin_l, kin_r = set(voxel_keys(pl, voxel).tolist()), set(voxel_keys(pr, voxel).tolist())
    free_l, free_r = set(voxel_keys(pl[free], voxel).tolist()), set(voxel_keys(pr[free], voxel).tolist())
    shared_free = free_l & free_r
    shared_kin = kin_l & kin_r

    n = len(q_left)
    out = {
        "config": mounting.name,
        "separation_m": mounting.separation,
        "toe_in_deg": mounting.toe_in_deg,
        "is_baseline": mounting.is_baseline,
        "samples": n,
        "self_left_rate": float(col.self_left.mean()),
        "self_right_rate": float(col.self_right.mean()),
        "inter_arm_rate": float(col.inter_arm.mean()),
        "collision_rate": float(col.any.mean()),
        "free_samples": int(free.sum()),
        "voxels_left_free": len(free_l),
        "voxels_right_free": len(free_r),
        "shared_kinematic_voxels": len(shared_kin),
        "shared_free_voxels": len(shared_free),
        "shared_free_fraction": len(shared_free) / max(len(shared_kin), 1),
    }
    if keep_points:
        out["_free"] = free
        out["_pl"], out["_pr"] = pl, pr
        out["_shared_keys"] = np.array(sorted(shared_free), dtype=np.int64)
    return out
