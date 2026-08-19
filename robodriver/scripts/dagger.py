from __future__ import annotations

from dataclasses import dataclass, field

import logging_mp
import rclpy
from lerobot.robots.config import RobotConfig

from robodriver.core.dagger.runtime import DaggerConfig, DaggerRuntime
from robodriver.robots.utils import make_robot_from_config
from robodriver.utils import parser
from robodriver.utils.import_utils import register_third_party_devices


@dataclass
class DaggerScriptConfig:
    robot: RobotConfig
    dagger: DaggerConfig = field(default_factory=DaggerConfig)


@parser.wrap()
def dagger(cfg: DaggerScriptConfig):
    robot = make_robot_from_config(cfg.robot)
    if not robot.is_connected:
        robot.connect()
    try:
        result = DaggerRuntime(robot, cfg.dagger).run()
        print(f"DAgger output: {result}")
    finally:
        if robot.is_connected:
            robot.disconnect()


def main():
    logging_mp.basic_config(level=logging_mp.INFO)
    register_third_party_devices()
    if not rclpy.ok():
        rclpy.init()
    try:
        dagger()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
