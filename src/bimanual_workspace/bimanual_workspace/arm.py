"""6-DoF serial manipulator: forward kinematics, Jacobian and numerical inverse kinematics.

The arm is described with standard Denavit-Hartenberg parameters
(``T_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i)``). The default model uses the
UR5 kinematic parameters, a common 6-DoF industrial arm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import pose_error, wrap_to_pi


@dataclass(frozen=True)
class ArmSpec:
    name: str
    d: tuple
    a: tuple
    alpha: tuple
    q_limits: tuple  # symmetric per-joint limit [rad]
    link_radii: tuple  # capsule radius of segment k (frame k -> frame k+1)


UR5 = ArmSpec(
    name="ur5_like",
    d=(0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823),
    a=(0.0, -0.425, -0.39225, 0.0, 0.0, 0.0),
    alpha=(np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0),
    # Shoulder pan limited to +-90 deg (arms work in front of the table); others +-pi.
    # With a full +-pi pan, yawing a base is a symmetry of uniform joint sampling and
    # base orientation could not affect the analysis.
    q_limits=(np.pi / 2, np.pi, np.pi, np.pi, np.pi, np.pi),
    link_radii=(0.06, 0.055, 0.045, 0.04, 0.035, 0.035),
)


class Arm:
    """Kinematics of one 6-DoF arm expressed in its own base frame."""

    n_joints = 6

    def __init__(self, spec: ArmSpec = UR5):
        self.spec = spec
        self.d = np.array(spec.d, dtype=float)
        self.a = np.array(spec.a, dtype=float)
        self.alpha = np.array(spec.alpha, dtype=float)
        self.q_max = np.array(spec.q_limits, dtype=float)
        self.q_min = -self.q_max

    # ------------------------------------------------------------------ FK
    def fk_frames(self, q: np.ndarray) -> np.ndarray:
        """All frame poses. ``q`` (..., 6) -> (..., 7, 4, 4); index 0 is the base."""
        q = np.asarray(q, dtype=float)
        lead = q.shape[:-1]
        qf = q.reshape(-1, 6)
        n = qf.shape[0]
        frames = np.empty((n, 7, 4, 4))
        frames[:, 0] = np.eye(4)
        for i in range(6):
            ct, st = np.cos(qf[:, i]), np.sin(qf[:, i])
            ca, sa = np.cos(self.alpha[i]), np.sin(self.alpha[i])
            A = np.zeros((n, 4, 4))
            A[:, 0, 0] = ct
            A[:, 0, 1] = -st * ca
            A[:, 0, 2] = st * sa
            A[:, 0, 3] = self.a[i] * ct
            A[:, 1, 0] = st
            A[:, 1, 1] = ct * ca
            A[:, 1, 2] = -ct * sa
            A[:, 1, 3] = self.a[i] * st
            A[:, 2, 1] = sa
            A[:, 2, 2] = ca
            A[:, 2, 3] = self.d[i]
            A[:, 3, 3] = 1.0
            frames[:, i + 1] = frames[:, i] @ A
        return frames.reshape(*lead, 7, 4, 4)

    def fk(self, q: np.ndarray) -> np.ndarray:
        """End-effector (flange) pose in the base frame. (..., 6) -> (..., 4, 4)."""
        return self.fk_frames(q)[..., 6, :, :]

    def segment_points(self, q: np.ndarray) -> np.ndarray:
        """Origins of frames 0..6 in the base frame, shape (..., 7, 3).

        Consecutive points are the end points of the link capsules used for
        collision checking.
        """
        return self.fk_frames(q)[..., :3, 3]

    # ------------------------------------------------------------ Jacobian
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Geometric Jacobian (6x6) in the base frame: [v; w] = J qdot."""
        F = self.fk_frames(np.asarray(q, dtype=float))
        p_e = F[6, :3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            z = F[i, :3, 2]
            o = F[i, :3, 3]
            J[:3, i] = np.cross(z, p_e - o)
            J[3:, i] = z
        return J

    # ------------------------------------------------------------------ IK
    def ik(
        self,
        T_target: np.ndarray,
        q0: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        restarts: int = 12,
        max_iter: int = 150,
        tol_pos: float = 1e-4,
        tol_rot: float = 1e-3,
        damping: float = 0.05,
        max_step: float = 0.5,
    ):
        """Damped-least-squares numerical IK with random restarts.

        Returns ``(q, success, (pos_err_m, rot_err_rad))``. The best attempt is
        returned even on failure.
        """
        rng = rng or np.random.default_rng(0)
        best = (None, np.inf, (np.inf, np.inf))
        for k in range(restarts + 1):
            if k == 0 and q0 is not None:
                q = np.array(q0, dtype=float)
            else:
                q = rng.uniform(self.q_min, self.q_max)
            for _ in range(max_iter):
                T = self.fk(q)
                e = pose_error(T, T_target)
                ep, eo = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
                if ep < tol_pos and eo < tol_rot:
                    return q, True, (ep, eo)
                J = self.jacobian(q)
                dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
                n = np.linalg.norm(dq)
                if n > max_step:
                    dq *= max_step / n
                q = self._enforce_limits(q + dq)
            T = self.fk(q)
            e = pose_error(T, T_target)
            score = np.linalg.norm(e[:3]) + np.linalg.norm(e[3:])
            if score < best[1]:
                best = (q.copy(), score, (np.linalg.norm(e[:3]), np.linalg.norm(e[3:])))
        return best[0], False, best[2]

    def _enforce_limits(self, q: np.ndarray) -> np.ndarray:
        """Wrap continuous (+-pi) joints, clip the restricted ones."""
        full = self.q_max >= np.pi - 1e-12
        return np.where(full, wrap_to_pi(q), np.clip(q, self.q_min, self.q_max))

    def sample_configs(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.q_min, self.q_max, size=(n, 6))
