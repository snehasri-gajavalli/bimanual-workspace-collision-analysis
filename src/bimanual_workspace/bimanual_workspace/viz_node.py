"""ROS 2 node: publish the collision-free workspace to RViz and animate both arms.

* ``/workspace_markers`` (MarkerArray, transient-local): collision-free end-effector
  points per arm (blue = left, orange = right) and shared voxels (green cubes).
* ``/joint_states``: steps both arms through collision-free sampled configurations,
  linearly interpolated between samples (interpolated motion itself is not checked).
"""
from __future__ import annotations

import numpy as np

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from .arm import Arm
from .mounting import Mounting
from .urdf_gen import joint_names
from .workspace import analyze_mounting, key_to_center


def _marker(mid, ns, mtype, rgba, scale):
    m = Marker()
    m.header.frame_id = "world"
    m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x, m.scale.y, m.scale.z = scale
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    return m


class WorkspaceViz(Node):
    def __init__(self):
        super().__init__("workspace_viz")
        self.declare_parameter("separation", 0.6)
        self.declare_parameter("toe_in_deg", 0.0)
        self.declare_parameter("samples", 10000)
        self.declare_parameter("voxel", 0.10)
        self.declare_parameter("seed", 0)
        self.declare_parameter("anim_hz", 20.0)

        mount = Mounting(float(self.get_parameter("separation").value), float(self.get_parameter("toe_in_deg").value))
        n = int(self.get_parameter("samples").value)
        voxel = float(self.get_parameter("voxel").value)
        rng = np.random.default_rng(int(self.get_parameter("seed").value))
        arm = Arm()
        self.ql, self.qr = arm.sample_configs(n, rng), arm.sample_configs(n, rng)
        res = analyze_mounting(mount, self.ql, self.qr, voxel, keep_points=True)
        self.get_logger().info(
            f"{mount.name}: {res['samples']} samples, collision rate {100 * res['collision_rate']:.1f}%, "
            f"shared collision-free voxels {res['shared_free_voxels']} (of {res['shared_kinematic_voxels']} kinematic)"
        )

        free = res["_free"]
        self.free_idx = np.flatnonzero(free)[:300]
        self._publish_markers(res, free, voxel)

        self.js_pub = self.create_publisher(JointState, "joint_states", 10)
        self.names = joint_names("left") + joint_names("right")
        self.step, self.sub = 0, 0
        self.sub_steps = 20
        self.create_timer(1.0 / float(self.get_parameter("anim_hz").value), self._tick)

    def _publish_markers(self, res, free, voxel):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.marker_pub = self.create_publisher(MarkerArray, "workspace_markers", qos)
        arr = MarkerArray()
        for mid, (ns, pts, rgba) in enumerate(
            (("left_free_ee", res["_pl"][free], (0.2, 0.45, 0.85, 0.6)), ("right_free_ee", res["_pr"][free], (0.9, 0.5, 0.15, 0.6)))
        ):
            m = _marker(mid, ns, Marker.POINTS, rgba, (0.012, 0.012, 0.0))
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts[::4]]
            arr.markers.append(m)
        cubes = _marker(2, "shared_voxels", Marker.CUBE_LIST, (0.2, 0.7, 0.3, 0.30), (voxel * 0.9,) * 3)
        cubes.points = [Point(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in key_to_center(res["_shared_keys"], voxel)]
        arr.markers.append(cubes)
        self.marker_pub.publish(arr)

    def _tick(self):
        i0 = self.free_idx[self.step % len(self.free_idx)]
        i1 = self.free_idx[(self.step + 1) % len(self.free_idx)]
        a = self.sub / self.sub_steps
        q = np.concatenate([(1 - a) * self.ql[i0] + a * self.ql[i1], (1 - a) * self.qr[i0] + a * self.qr[i1]])
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name, msg.position = self.names, [float(v) for v in q]
        self.js_pub.publish(msg)
        self.sub += 1
        if self.sub >= self.sub_steps:
            self.sub, self.step = 0, self.step + 1


def main(args=None):
    rclpy.init(args=args)
    node = WorkspaceViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
