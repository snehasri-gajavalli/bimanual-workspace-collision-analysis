"""Self-collision and inter-arm collision checking with capsule link models.

Each arm is six capsules, one per DH segment (frame k origin -> frame k+1 origin).
This mirrors the collision geometry emitted by :mod:`urdf_gen`, so the NumPy
checker and MoveIt 2 (FCL) see the same shapes.

* Self-collision: all non-adjacent segment pairs of one arm (``|i - j| >= 2``).
* Inter-arm collision: all 6 x 6 segment pairs between the two arms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arm import Arm
from .mounting import Mounting

_EPS = 1e-12


def segment_segment_distance(p1, q1, p2, q2) -> np.ndarray:
    """Minimum distance between segments p1q1 and p2q2 (vectorised over leading dims)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.sum(d1 * d1, -1)
    e = np.sum(d2 * d2, -1)
    f = np.sum(d2 * r, -1)
    c = np.sum(d1 * r, -1)
    b = np.sum(d1 * d2, -1)
    a_ok, e_ok = a > _EPS, e > _EPS
    a_s, e_s = np.where(a_ok, a, 1.0), np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    par = denom <= _EPS * np.maximum(a * e, 1.0)
    s = np.where(par, 0.0, np.clip((b * f - c * e) / np.where(par, 1.0, denom), 0.0, 1.0))
    s = np.where(a_ok, s, 0.0)
    t = np.where(e_ok, (b * s + f) / e_s, 0.0)
    lo, hi = t < 0.0, t > 1.0
    s = np.where(lo, np.clip(-c / a_s, 0.0, 1.0), np.where(hi, np.clip((b - c) / a_s, 0.0, 1.0), s))
    s = np.where(a_ok, s, 0.0)
    t = np.clip(t, 0.0, 1.0)
    diff = (p1 + s[..., None] * d1) - (p2 + t[..., None] * d2)
    return np.linalg.norm(diff, axis=-1)


@dataclass
class CollisionResult:
    self_left: np.ndarray
    self_right: np.ndarray
    inter_arm: np.ndarray

    @property
    def any(self) -> np.ndarray:
        return self.self_left | self.self_right | self.inter_arm


class BimanualCollisionChecker:
    def __init__(self, arm: Arm, mounting: Mounting):
        self.arm = arm
        self.mounting = mounting
        self.radii = np.array(arm.spec.link_radii, dtype=float)
        self.self_pairs = [(i, j) for i in range(6) for j in range(i + 2, 6)]
        self.cross_pairs = [(i, j) for i in range(6) for j in range(6)]

    def _world_points(self, q: np.ndarray, T_w_b: np.ndarray) -> np.ndarray:
        P = self.arm.segment_points(q)  # (N, 7, 3) in base frame
        return P @ T_w_b[:3, :3].T + T_w_b[:3, 3]

    def _self(self, P: np.ndarray) -> np.ndarray:
        hit = np.zeros(P.shape[0], dtype=bool)
        for i, j in self.self_pairs:
            dist = segment_segment_distance(P[:, i], P[:, i + 1], P[:, j], P[:, j + 1])
            hit |= dist < (self.radii[i] + self.radii[j])
        return hit

    def check(self, q_left: np.ndarray, q_right: np.ndarray) -> CollisionResult:
        q_left, q_right = np.atleast_2d(q_left), np.atleast_2d(q_right)
        PL = self._world_points(q_left, self.mounting.T_w_left)
        PR = self._world_points(q_right, self.mounting.T_w_right)
        inter = np.zeros(PL.shape[0], dtype=bool)
        for i, j in self.cross_pairs:
            dist = segment_segment_distance(PL[:, i], PL[:, i + 1], PR[:, j], PR[:, j + 1])
            inter |= dist < (self.radii[i] + self.radii[j])
        return CollisionResult(self._self(PL), self._self(PR), inter)
