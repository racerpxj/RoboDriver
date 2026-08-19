"""Run on the Galaxea leader computer; exclusively owns /dev/r1litet_usb.

The bridge starts torque-disabled. Active mirroring additionally requires
--current-limit-confirmed because this motor driver cannot reliably program and
read back a current limit. The operator must configure and verify it externally.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

sys.path.insert(0, "/home/cat/galaxea/install/mobiman/lib/DynamixelTeleop/Dynamixel")
from dynamixel_driver import DynamixelDriver  # noqa: E402

IDS = tuple(range(1, 13))
SIGNS = np.asarray([1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1], dtype=np.float64)
LOWER = np.asarray([-2.7, 0.0, -2.0, -1.5708, -1.5708, -2.8798, -1.0, 0.0, -2.0, -1.5708, -1.5708, -2.8798])
UPPER = np.asarray([1.0, 3.1, 0.0, 1.5708, 1.5708, 2.8798, 2.7, 3.1, 0.0, 1.5708, 1.5708, 2.8798])


class GelloDaggerBridge(Node):
    def __init__(self, max_step: float, error_limit: float, rate: float, current_limit_confirmed: bool):
        super().__init__("dagger_gello_bridge")
        self.max_step, self.error_limit = max_step, error_limit
        self.current_limit_confirmed = current_limit_confirmed
        self.driver = DynamixelDriver(IDS, port="/dev/r1litet_usb", baudrate=4_000_000)
        self.driver.set_torque_mode(False)
        self.master_zero = self._wait_position()
        self.follower_zero = None
        self.follower = None
        self.last_goal = self.master_zero.copy()
        self.mode = "RELEASE_TORQUE"
        # Preserve the stock Gello input topics. The separately launched mobiman
        # process converts these plus Joy-Con grippers to /dagger/leader_raw/*.
        self.left_pub = self.create_publisher(JointState, "/tabletop/hdas/feedback_arm_left", 10)
        self.right_pub = self.create_publisher(JointState, "/tabletop/hdas/feedback_arm_right", 10)
        self.create_subscription(JointState, "/hdas/feedback_arm_left", lambda m: self._follower_part(0, m), 10)
        self.create_subscription(JointState, "/hdas/feedback_arm_right", lambda m: self._follower_part(6, m), 10)
        self.create_subscription(String, "/dagger/control", self._control, 10)
        self.create_timer(1.0 / rate, self._tick)

    def _wait_position(self):
        for _ in range(300):
            value = self.driver.get_joint_angle()
            if value is not None:
                return np.asarray(value, dtype=np.float64)
            time.sleep(0.01)
        raise RuntimeError("cannot read Gello positions")

    def _follower_part(self, offset, msg):
        if len(msg.position) != 6:
            return
        if self.follower is None:
            self.follower = np.zeros(12)
        self.follower[offset : offset + 6] = msg.position
        if self.follower_zero is None and np.count_nonzero(self.follower) > 0:
            self.follower_zero = self.follower.copy()

    def _control(self, msg):
        if msg.data == "MIRROR":
            if not self.current_limit_confirmed:
                self.get_logger().error("active mirror refused: current limit is not confirmed")
                return
            if self.follower_zero is None:
                self.get_logger().error("active mirror refused: no follower state")
                return
            self.driver.set_torque_mode(True)
            self.mode = "MIRROR"
        elif msg.data == "RELEASE_TORQUE":
            self.mode = "RELEASE_TORQUE"
            self.driver.set_torque_mode(False)

    def _tick(self):
        master = np.asarray(self.driver.get_joint_angle(), dtype=np.float64)
        relative = (master - self.master_zero) * SIGNS
        left = JointState(); left.position = relative[:6].tolist(); self.left_pub.publish(left)
        right = JointState(); right.position = relative[6:].tolist(); self.right_pub.publish(right)
        if self.mode != "MIRROR" or self.follower is None or self.follower_zero is None:
            return
        safe_follower = np.clip(self.follower, LOWER, UPPER)
        desired = self.master_zero + (safe_follower - self.follower_zero) * SIGNS
        step = np.clip(desired - self.last_goal, -self.max_step, self.max_step)
        goal = self.last_goal + step
        if np.max(np.abs(desired - master)) > self.error_limit:
            self.get_logger().error("follow error exceeded; releasing torque")
            self.mode = "RELEASE_TORQUE"; self.driver.set_torque_mode(False); return
        self.driver.set_joint_angle(goal)
        self.last_goal = goal

    def destroy_node(self):
        self.driver.set_torque_mode(False)
        self.driver.close()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-step", type=float, default=0.03)
    parser.add_argument("--follow-error-limit", type=float, default=0.35)
    parser.add_argument("--rate", type=float, default=30)
    parser.add_argument("--current-limit-confirmed", action="store_true")
    args = parser.parse_args()
    rclpy.init(); node = GelloDaggerBridge(args.max_step, args.follow_error_limit, args.rate, args.current_limit_confirmed)
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
