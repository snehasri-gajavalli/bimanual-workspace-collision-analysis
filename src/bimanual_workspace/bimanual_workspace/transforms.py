"""Homogeneous transformation matrices and coordinate-frame conversions.

Conventions
-----------
* ``T_a_b`` is the 4x4 pose of frame ``b`` expressed in frame ``a``; it maps
  points given in ``b`` to points given in ``a``:  ``p_a = T_a_b @ p_b``.
* Chaining:  ``T_a_c = T_a_b @ T_b_c``.
* Euler angles are URDF-style roll-pitch-yaw (fixed axes X, Y, Z), i.e.
  ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
All functions accept leading batch dimensions where noted.
"""
from __future__ import annotations

import numpy as np


def rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def make_T(R: np.ndarray | None = None, p=None) -> np.ndarray:
    """Build a 4x4 homogeneous transform from rotation ``R`` and translation ``p``."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of rigid transforms (supports batch dims)."""
    T = np.asarray(T, dtype=float)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ T[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Apply ``T`` (4x4) to points ``P`` of shape (..., 3)."""
    return P @ T[:3, :3].T + T[:3, 3]


def R_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rotz(yaw) @ roty(pitch) @ rotx(roll)


def rpy_from_R(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`R_from_rpy` (ZYX convention)."""
    sp = -R[2, 0]
    pitch = float(np.arcsin(np.clip(sp, -1.0, 1.0)))
    if abs(sp) < 1.0 - 1e-9:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:  # gimbal lock
        roll = 0.0
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
    return roll, pitch, yaw


def quat_from_R(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q, dtype=float)
    return q / np.linalg.norm(q)


def rot_align_z(u: np.ndarray) -> np.ndarray:
    """Rotation matrix that takes the +z axis onto unit vector ``u``."""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, u)
    c = float(z @ u)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else rotx(np.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def pose_error(T_cur: np.ndarray, T_des: np.ndarray) -> np.ndarray:
    """6-vector [position error; orientation error] expressed in the base frame.

    Orientation error uses the standard small-angle form
    ``0.5 * sum_i (c_i x d_i)`` over the columns of the current/desired rotations.
    """
    e_p = T_des[:3, 3] - T_cur[:3, 3]
    Rc, Rd = T_cur[:3, :3], T_des[:3, :3]
    e_o = 0.5 * sum(np.cross(Rc[:, i], Rd[:, i]) for i in range(3))
    return np.concatenate([e_p, e_o])


def relative_pose(T_w_a: np.ndarray, T_w_b: np.ndarray) -> np.ndarray:
    """Pose of frame ``b`` expressed in frame ``a`` given both in world."""
    return inv_T(T_w_a) @ T_w_b


def wrap_to_pi(q: np.ndarray) -> np.ndarray:
    return (np.asarray(q) + np.pi) % (2.0 * np.pi) - np.pi
