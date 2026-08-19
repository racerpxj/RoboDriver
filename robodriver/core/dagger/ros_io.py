from __future__ import annotations

import threading
import time

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

TARGET_TOPICS = (
    "/motion_target/target_joint_state_arm_left",
    "/motion_target/target_joint_state_arm_right",
    "/motion_target/target_position_gripper_left",
    "/motion_target/target_position_gripper_right",
)


class DaggerLeaderInput(Node):
    def __init__(self):
        super().__init__("dagger_leader_input")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._lock = threading.Lock()
        self._parts: dict[str, tuple[float, np.ndarray]] = {}
        self._leader_delta_arms: tuple[float, np.ndarray] | None = None
        self._policy_target_pub = self.create_publisher(JointState, "/dagger/policy_target_arms", qos)
        for name, topic in {
            "left_arm": "/dagger/leader_raw/arm_left",
            "right_arm": "/dagger/leader_raw/arm_right",
            "left_gripper": "/dagger/leader_raw/gripper_left",
            "right_gripper": "/dagger/leader_raw/gripper_right",
        }.items():
            self.create_subscription(JointState, topic, lambda msg, key=name: self._receive(key, msg), qos)
        self.create_subscription(JointState, "/dagger/leader_delta_arms", self._receive_delta_arms, qos)

    def _receive_delta_arms(self, msg: JointState) -> None:
        value = np.asarray(msg.position, dtype=np.float32)
        if value.shape == (12,) and np.isfinite(value).all():
            with self._lock:
                self._leader_delta_arms = (time.monotonic(), value)

    def delta_arms(self, max_age: float = 0.5) -> np.ndarray:
        with self._lock:
            if self._leader_delta_arms is None:
                raise RuntimeError("missing /dagger/leader_delta_arms")
            stamp, value = self._leader_delta_arms
            if time.monotonic() - stamp > max_age:
                raise RuntimeError("stale /dagger/leader_delta_arms")
            return value.copy()

    def publish_policy_target(self, action: np.ndarray) -> None:
        """Publish both six-axis arm targets; grippers remain follower-only."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError(f"policy target must be finite (14,), got {action.shape}")
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position = np.concatenate([action[:6], action[7:13]]).astype(float).tolist()
        self._policy_target_pub.publish(msg)

    def _receive(self, key: str, msg: JointState) -> None:
        with self._lock:
            self._parts[key] = (time.monotonic(), np.asarray(msg.position, dtype=np.float32))

    def vector(self, max_age: float = 0.2) -> np.ndarray:
        with self._lock:
            required = ("left_arm", "left_gripper", "right_arm", "right_gripper")
            missing = [key for key in required if key not in self._parts]
            if missing:
                raise RuntimeError(f"missing remapped leader topics: {missing}")
            now = time.monotonic()
            stale = [key for key in required if now - self._parts[key][0] > max_age]
            if stale:
                raise RuntimeError(f"stale leader data: {stale}")
            result = np.concatenate([self._parts[key][1] for key in required])
        if result.shape != (14,):
            raise RuntimeError(f"leader action must have 14 values, got {result.shape}")
        return result


def assert_exclusive_target_publishers(node: Node, own_node_name: str = "ros2_recv_pub_driver") -> None:
    conflicts = []
    for topic in TARGET_TOPICS:
        infos = node.get_publishers_info_by_topic(topic)
        others = [f"{info.node_namespace}/{info.node_name}" for info in infos if info.node_name != own_node_name]
        if others:
            conflicts.append(f"{topic}: {others}")
    if conflicts:
        raise RuntimeError("DAgger refuses non-exclusive /motion_target publishers: " + "; ".join(conflicts))
