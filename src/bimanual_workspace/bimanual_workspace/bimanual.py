"""Bimanual robot: two arms mounted in a shared world frame.

Provides world-frame forward kinematics, relative end-effector poses (right
expressed in the left end-effector frame, via homogeneous transformation
matrices) and coordinated inverse kinematics.
"""
from __future__ import annotations

import numpy as np

from .arm import UR5, Arm, ArmSpec
from .mounting import Mounting
from .transforms import inv_T, relative_pose, rpy_from_R


class BimanualRobot:
    def __init__(self, mounting: Mounting, spec: ArmSpec = UR5):
        self.mounting = mounting
        self.left = Arm(spec)
        self.right = Arm(spec)
        self.T_w_lb = mounting.T_w_left
        self.T_w_rb = mounting.T_w_right

    # ----------------------------------------------------------------- FK
    def fk_world(self, q_left: np.ndarray, q_right: np.ndarray):
        """End-effector poses of both arms in the world frame (batch-capable)."""
        return self.T_w_lb @ self.left.fk(q_left), self.T_w_rb @ self.right.fk(q_right)

    def ee_positions_world(self, q_left, q_right):
        TL, TR = self.fk_world(q_left, q_right)
        return TL[..., :3, 3], TR[..., :3, 3]

    def ee_orientations_rpy(self, q_left, q_right):
        TL, TR = self.fk_world(np.asarray(q_left), np.asarray(q_right))
        return rpy_from_R(TL[:3, :3]), rpy_from_R(TR[:3, :3])

    def relative_ee_pose(self, q_left, q_right) -> np.ndarray:
        """Pose of the right end-effector in the left end-effector frame."""
        TL, TR = self.fk_world(q_left, q_right)
        return relative_pose(TL, TR)

    # ----------------------------------------------------------------- IK
    def ik_world(self, T_w_left_target, T_w_right_target, q0_left=None, q0_right=None, rng=None):
        """Independent IK for both arms given world-frame end-effector targets."""
        Tl = inv_T(self.T_w_lb) @ T_w_left_target
        Tr = inv_T(self.T_w_rb) @ T_w_right_target
        ql, okl, el = self.left.ik(Tl, q0_left, rng)
        qr, okr, er = self.right.ik(Tr, q0_right, rng)
        return ql, qr, (okl and okr), (el, er)

    def ik_coordinated(self, T_w_left_target, T_left_right_rel, **kw):
        """Coordinated IK: place the left EE in the world and hold the right EE at a
        fixed relative pose ``T_left_right_rel`` (right expressed in left EE frame)."""
        T_w_right_target = T_w_left_target @ T_left_right_rel
        return self.ik_world(T_w_left_target, T_w_right_target, **kw)
