import xml.etree.ElementTree as ET

import numpy as np
import pytest

from bimanual_workspace.arm import UR5, Arm
from bimanual_workspace.bimanual import BimanualRobot
from bimanual_workspace.collision import BimanualCollisionChecker, segment_segment_distance
from bimanual_workspace.mounting import Mounting, all_mountings, baseline
from bimanual_workspace.transforms import (R_from_rpy, inv_T, quat_from_R, rot_align_z, rotz, rpy_from_R, make_T)
from bimanual_workspace.urdf_gen import generate_srdf, generate_urdf
from bimanual_workspace.workspace import analyze_mounting


# ---------------------------------------------------------------- transforms
def test_inverse_and_rpy_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        r, p, y = rng.uniform(-3, 3), rng.uniform(-1.4, 1.4), rng.uniform(-3, 3)
        R = R_from_rpy(r, p, y)
        assert np.allclose(R_from_rpy(*rpy_from_R(R)), R, atol=1e-9)
        T = make_T(R, rng.normal(size=3))
        assert np.allclose(T @ inv_T(T), np.eye(4), atol=1e-12)
        q = quat_from_R(R)
        assert abs(np.linalg.norm(q) - 1) < 1e-12


def test_rot_align_z():
    rng = np.random.default_rng(2)
    for _ in range(30):
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        assert np.allclose(rot_align_z(u) @ [0, 0, 1], u, atol=1e-9)
    assert np.allclose(rot_align_z([0, 0, -1]) @ [0, 0, 1], [0, 0, -1])


# ------------------------------------------------------------------------ FK
def test_fk_home_pose_ur5():
    arm = Arm()
    T = arm.fk(np.zeros(6))
    # UR5 zero pose: x = a2 + a3 = -0.81725, y = -(d4 + d6) = -0.19145 , z = d1 - d5 = -0.005491
    assert np.allclose(T[:3, 3], [-0.81725, -0.19145, -0.005491], atol=1e-5)


def test_fk_batch_matches_single():
    arm = Arm()
    q = arm.sample_configs(20, np.random.default_rng(3))
    batch = arm.fk(q)
    for i in range(20):
        assert np.allclose(batch[i], arm.fk(q[i]), atol=1e-12)


def test_jacobian_matches_finite_difference():
    arm = Arm()
    rng = np.random.default_rng(4)
    for _ in range(10):
        q = arm.sample_configs(1, rng)[0]
        J = arm.jacobian(q)
        h = 1e-6
        for i in range(6):
            dq = np.zeros(6); dq[i] = h
            dp = (arm.fk(q + dq)[:3, 3] - arm.fk(q - dq)[:3, 3]) / (2 * h)
            assert np.allclose(J[:3, i], dp, atol=1e-6)


# ------------------------------------------------------------------------ IK
def test_ik_roundtrip_success_rate():
    arm = Arm()
    rng = np.random.default_rng(5)
    ok = 0
    n = 40
    for _ in range(n):
        q = arm.sample_configs(1, rng)[0]
        T = arm.fk(q)
        q_sol, success, _ = arm.ik(T, q0=q + rng.normal(scale=0.3, size=6), rng=rng)
        if success:
            ok += 1
            assert np.linalg.norm(arm.fk(q_sol)[:3, 3] - T[:3, 3]) < 1e-3
    assert ok / n >= 0.95


def test_coordinated_ik_holds_relative_pose():
    rob = BimanualRobot(baseline())
    rng = np.random.default_rng(6)
    ql = np.array([0.3, -1.4, 1.6, -1.8, -1.57, 0.2])
    qr = np.array([-0.3, -1.4, 1.6, -1.8, -1.57, -0.2])
    T_rel = rob.relative_ee_pose(ql, qr)
    # shift the left target slightly and ask for the same relative pose
    TL, _ = rob.fk_world(ql, qr)
    TL2 = TL.copy(); TL2[:3, 3] += [0.02, 0.0, 0.03]
    ql2, qr2, ok, _ = rob.ik_coordinated(TL2, T_rel, q0_left=ql, q0_right=qr, rng=rng)
    assert ok
    assert np.allclose(rob.relative_ee_pose(ql2, qr2), T_rel, atol=5e-3)


def test_world_frame_conversion():
    m = Mounting(0.6, 20.0)
    rob = BimanualRobot(m)
    q = np.array([0.1, -1.0, 1.2, -1.0, -1.5, 0.0])
    TL, _ = rob.fk_world(q, q)
    assert np.allclose(TL, m.T_w_left @ rob.left.fk(q))
    assert np.allclose(m.T_w_left[:3, 3], [0, 0.3, 0])
    assert np.allclose(m.T_w_left[:3, :3], rotz(-np.deg2rad(20)))


# ----------------------------------------------------------------- collision
def test_segment_distance_against_bruteforce():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 201)
    for _ in range(25):
        p1, q1, p2, q2 = rng.normal(size=(4, 3))
        A = p1 + t[:, None] * (q1 - p1)
        B = p2 + t[:, None] * (q2 - p2)
        brute = np.linalg.norm(A[:, None] - B[None], axis=-1).min()
        assert segment_segment_distance(p1, q1, p2, q2) == pytest.approx(brute, abs=0.02)
        assert segment_segment_distance(p1, q1, p2, q2) <= brute + 1e-9


def test_segment_distance_degenerate_and_parallel():
    z = np.zeros(3)
    assert segment_segment_distance(z, z, np.array([1.0, 0, 0]), np.array([1.0, 0, 0])) == pytest.approx(1.0)
    d = segment_segment_distance(z, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 1.0, 0]))
    assert d == pytest.approx(1.0)


def test_ready_pose_is_collision_free_and_overlap_is_detected():
    arm = Arm()
    ready = np.array([0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    chk = BimanualCollisionChecker(arm, baseline())
    r = chk.check(ready, ready)
    assert not r.any[0]
    # arms placed 5 cm apart must collide with each other
    close = BimanualCollisionChecker(arm, Mounting(0.05, 0.0))
    assert close.check(ready, ready).inter_arm[0]
    # folding the elbow fully back drives the forearm into the base column
    folded = np.array([0.0, 0.0, np.pi, 0.0, 0.0, 0.0])
    assert chk.check(folded, ready).self_left[0]


def test_collision_rates_are_sane():
    arm = Arm()
    rng = np.random.default_rng(8)
    ql, qr = arm.sample_configs(2000, rng), arm.sample_configs(2000, rng)
    rates = {m.name: BimanualCollisionChecker(arm, m).check(ql, qr).inter_arm.mean() for m in all_mountings()}
    assert 0.0 < max(rates.values()) < 1.0
    # tighter spacing never helps inter-arm collisions at the same toe-in
    assert rates["sep0.40_toe00"] > rates["sep1.00_toe00"]


def test_twelve_configs_and_baseline():
    ms = all_mountings()
    assert len(ms) == 12 and len({m.name for m in ms}) == 12
    assert sum(m.is_baseline for m in ms) == 1


def test_analysis_metrics_consistent():
    arm = Arm()
    rng = np.random.default_rng(9)
    ql, qr = arm.sample_configs(10000, rng), arm.sample_configs(10000, rng)
    r = analyze_mounting(baseline(), ql, qr)
    assert r["samples"] == 10000
    assert r["shared_free_voxels"] <= r["shared_kinematic_voxels"]
    assert 0 < r["shared_free_voxels"]


# ---------------------------------------------------------- URDF consistency
def _T(xyz, rpy):
    return make_T(R_from_rpy(*rpy), xyz)


def _parse(urdf: str):
    root = ET.fromstring(urdf)
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        joints[j.get("name")] = dict(
            type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            T=_T([float(v) for v in o.get("xyz").split()], [float(v) for v in o.get("rpy").split()]),
        )
    links = {l.get("name"): l for l in root.findall("link")}
    return joints, links


def test_urdf_matches_dh_fk_and_capsules():
    m = Mounting(0.8, 15.0)
    joints, links = _parse(generate_urdf(m))
    rng = np.random.default_rng(10)
    arm = Arm()
    for side, T_wb in (("left", m.T_w_left), ("right", m.T_w_right)):
        q = arm.sample_configs(1, rng)[0]
        pts = arm.segment_points(q)
        T = joints[f"world_to_{side}_base"]["T"]
        assert np.allclose(T, T_wb, atol=1e-9)
        for i in range(1, 7):
            j = joints[f"{side}_joint_{i}"]
            c, s = np.cos(q[i - 1]), np.sin(q[i - 1])
            Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            T = T @ j["T"] @ Rz
            # capsule endpoints: spheres sit on the segment ends
            spheres = [c for c in links[f"{side}_link_{i}"].findall("collision") if c.find("geometry/sphere") is not None]
            ends = [T[:3, :3] @ [float(v) for v in sp.find("origin").get("xyz").split()] + T[:3, 3] for sp in spheres]
            want = [T_wb[:3, :3] @ pts[i - 1] + T_wb[:3, 3], T_wb[:3, :3] @ pts[i] + T_wb[:3, 3]]
            assert np.allclose(ends[0], want[0], atol=1e-8) and np.allclose(ends[1], want[1], atol=1e-8)
            r = float(spheres[0].find("geometry/sphere").get("radius"))
            assert r == pytest.approx(UR5.link_radii[i - 1])
        T = T @ joints[f"{side}_tool0_joint"]["T"]
        assert np.allclose(T, T_wb @ arm.fk(q), atol=1e-8)


def test_urdf_cylinder_axis_spans_capsule():
    joints, links = _parse(generate_urdf(baseline()))
    link = links["left_link_2"]  # a = -0.425 along x
    cyl = [c for c in link.findall("collision") if c.find("geometry/cylinder") is not None][0]
    o = cyl.find("origin")
    rpy = [float(v) for v in o.get("rpy").split()]
    axis = R_from_rpy(*rpy) @ [0, 0, 1]
    L = float(cyl.find("geometry/cylinder").get("length"))
    mid = np.array([float(v) for v in o.get("xyz").split()])
    assert L == pytest.approx(0.425, abs=1e-9)
    ends = [mid + s * 0.5 * L * axis for s in (-1, 1)]
    want = [np.zeros(3), np.array([-0.425, 0, 0])]
    assert np.allclose(ends, want, atol=1e-8) or np.allclose(ends, want[::-1], atol=1e-8)


def test_srdf_disables_only_adjacent_pairs():
    root = ET.fromstring(generate_srdf())
    pairs = root.findall("disable_collisions")
    assert len(pairs) == 2 * 7
    assert all(p.get("link1").split("_")[0] == p.get("link2").split("_")[0] for p in pairs)
