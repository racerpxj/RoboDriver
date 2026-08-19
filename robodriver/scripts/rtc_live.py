from __future__ import annotations

from dataclasses import dataclass, field
import time

import logging_mp
import rclpy
from lerobot.robots.config import RobotConfig

from robodriver.core.rtc.live import RTCLiveConfig, RTCLiveRuntime
from robodriver.core.dagger.preprocess import CAMERAS
from robodriver.robots.utils import make_robot_from_config
from robodriver.utils import parser
from robodriver.utils.import_utils import register_third_party_devices


@dataclass
class RTCLiveScriptConfig:
    robot: RobotConfig
    rtc: RTCLiveConfig = field(default_factory=RTCLiveConfig)


def _connect_rtc_follower_only(robot, timeout: float = 20.0) -> None:
    """Connect an AIO instance using only RTC-required follower inputs.

    The installed Galaxea AIO plugin also waits for leader telemetry and the
    unused top-right camera.  RTC needs neither, but keeps the AIO class because
    its state/action schema is the verified 14-DoF ordering.
    """
    node = robot.robot_ros2_node
    required_cameras = tuple(CAMERAS)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        missing_cameras = [name for name in required_cameras if name not in node.recv_images]
        has_follower = "follower_arms" in node.recv_follower
        if not missing_cameras and has_follower:
            robot.connected = True
            print(
                "[RTC连接成功] 从臂及三路相机已就绪: "
                f"follower_arms, {', '.join(required_cameras)}"
            )
            return
        time.sleep(0.02)
    raise TimeoutError(
        "RTC follower-only connection timeout: "
        f"missing_cameras={missing_cameras}, follower_arms={has_follower}; "
        "leader telemetry and image_top_right are intentionally not required"
    )


@parser.wrap()
def rtc_live(cfg: RTCLiveScriptConfig):
    robot = make_robot_from_config(cfg.robot)
    if not robot.is_connected:
        _connect_rtc_follower_only(robot)
    try:
        RTCLiveRuntime(robot, cfg.rtc).run()
    finally:
        if robot.is_connected:
            robot.disconnect()


def main():
    logging_mp.basic_config(level=logging_mp.INFO)
    register_third_party_devices()
    if not rclpy.ok():
        rclpy.init()
    try:
        rtc_live()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
