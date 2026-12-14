"""Generate the bimanual URDF and SRDF from the same DH model used by the NumPy code.

Chain construction (standard DH ``T_i = Rz(q_i) F_i``, ``F_i = Tz(d_i) Tx(a_i) Rx(alpha_i)``):
URDF joint *i* has origin ``F_{i-1}`` (``F_0 = I``) and axis +z, so
``base -> link_i`` equals ``F_0 Rz(q_1) F_1 ... F_{i-1} Rz(q_i)``. A final fixed
joint ``tool0`` carries ``F_6``. Link ``i`` therefore owns capsule *i-1*, running
from the link origin to ``(a_i, 0, d_i)`` in the link frame, which is exactly the
DH segment ``frame(i-1) -> frame(i)`` used by :mod:`collision`.
"""
from __future__ import annotations

import numpy as np

from .arm import UR5, ArmSpec
from .mounting import Mounting
from .transforms import R_from_rpy, rot_align_z, rpy_from_R, rotz  # noqa: F401

SIDES = ("left", "right")


def joint_names(side: str) -> list[str]:
    return [f"{side}_joint_{i}" for i in range(1, 7)]


def _f(x: float) -> str:
    return f"{x:.9g}"


def _capsule_xml(p0: np.ndarray, p1: np.ndarray, r: float, tag: str, color: str) -> str:
    """Capsule = cylinder + two spheres, as ``<tag>`` (collision or visual) elements."""
    L = float(np.linalg.norm(p1 - p0))
    mat = f'<material name="{color}"/>' if tag == "visual" else ""
    out = []
    for p in (p0, p1):
        out.append(
            f'<{tag}><origin xyz="{_f(p[0])} {_f(p[1])} {_f(p[2])}" rpy="0 0 0"/>'
            f'<geometry><sphere radius="{_f(r)}"/></geometry>{mat}</{tag}>'
        )
    if L > 1e-9:
        mid = 0.5 * (p0 + p1)
        rr, pp, yy = rpy_from_R(rot_align_z((p1 - p0) / L))
        out.append(
            f'<{tag}><origin xyz="{_f(mid[0])} {_f(mid[1])} {_f(mid[2])}" rpy="{_f(rr)} {_f(pp)} {_f(yy)}"/>'
            f'<geometry><cylinder radius="{_f(r)}" length="{_f(L)}"/></geometry>{mat}</{tag}>'
        )
    return "".join(out)


def _arm_xml(side: str, spec: ArmSpec, color: str) -> str:
    d, a, al = spec.d, spec.a, spec.alpha
    x = [f'<link name="{side}_base_link"/>']
    for i in range(1, 7):
        # joint i origin = F_{i-1}
        if i == 1:
            xyz, rpy = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        else:
            xyz, rpy = (a[i - 2], 0.0, d[i - 2]), (al[i - 2], 0.0, 0.0)
        parent = f"{side}_base_link" if i == 1 else f"{side}_link_{i - 1}"
        x.append(
            f'<joint name="{side}_joint_{i}" type="revolute">'
            f'<parent link="{parent}"/><child link="{side}_link_{i}"/>'
            f'<origin xyz="{_f(xyz[0])} {_f(xyz[1])} {_f(xyz[2])}" rpy="{_f(rpy[0])} {_f(rpy[1])} {_f(rpy[2])}"/>'
            f'<axis xyz="0 0 1"/><limit lower="{_f(-spec.q_limits[i - 1])}" upper="{_f(spec.q_limits[i - 1])}" effort="150" velocity="3.14"/></joint>'
        )
        p0 = np.zeros(3)
        p1 = np.array([a[i - 1], 0.0, d[i - 1]])
        r = spec.link_radii[i - 1]
        x.append(
            f'<link name="{side}_link_{i}">'
            + _capsule_xml(p0, p1, r, "visual", color)
            + _capsule_xml(p0, p1, r, "collision", color)
            + "</link>"
        )
    x.append(
        f'<joint name="{side}_tool0_joint" type="fixed"><parent link="{side}_link_6"/><child link="{side}_tool0"/>'
        f'<origin xyz="{_f(a[5])} 0 {_f(d[5])}" rpy="{_f(al[5])} 0 0"/></joint><link name="{side}_tool0"/>'
    )
    return "\n".join(x)


def generate_urdf(mounting: Mounting, spec: ArmSpec = UR5) -> str:
    parts = ['<?xml version="1.0"?>', '<robot name="bimanual">']
    parts.append('<material name="left_blue"><color rgba="0.20 0.45 0.85 1"/></material>')
    parts.append('<material name="right_orange"><color rgba="0.90 0.50 0.15 1"/></material>')
    parts.append('<link name="world"/>')
    for side, T, color in (("left", mounting.T_w_left, "left_blue"), ("right", mounting.T_w_right, "right_orange")):
        r, p, y = rpy_from_R(T[:3, :3])
        parts.append(
            f'<joint name="world_to_{side}_base" type="fixed"><parent link="world"/><child link="{side}_base_link"/>'
            f'<origin xyz="{_f(T[0, 3])} {_f(T[1, 3])} {_f(T[2, 3])}" rpy="{_f(r)} {_f(p)} {_f(y)}"/></joint>'
        )
        parts.append(_arm_xml(side, spec, color))
    parts.append("</robot>")
    return "\n".join(parts)


def generate_srdf() -> str:
    """Planning groups + ACM that disables only adjacent-link pairs.

    This matches the NumPy checker (self-collision for ``|i - j| >= 2``; every
    inter-arm pair enabled).
    """
    x = ['<?xml version="1.0"?>', '<robot name="bimanual">']
    for side in SIDES:
        x.append(f'<group name="{side}_arm"><chain base_link="{side}_base_link" tip_link="{side}_tool0"/></group>')
    x.append('<group name="both_arms"><group name="left_arm"/><group name="right_arm"/></group>')
    for side in SIDES:
        x.append(f'<disable_collisions link1="{side}_base_link" link2="{side}_link_1" reason="Adjacent"/>')
        for i in range(1, 6):
            x.append(f'<disable_collisions link1="{side}_link_{i}" link2="{side}_link_{i + 1}" reason="Adjacent"/>')
        x.append(f'<disable_collisions link1="{side}_link_6" link2="{side}_tool0" reason="Adjacent"/>')
    x.append("</robot>")
    return "\n".join(x)
