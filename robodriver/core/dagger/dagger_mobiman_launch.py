"""Launch on the follower host instead of the stock tabletop teleop launch."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    node = Node(
        package="mobiman",
        executable="mobiman_tabletop_tele_gello_node",
        name="dagger_mobiman_tabletop_tele_node",
        output="screen",
        parameters=[
            {"left_joint_states_host_topic": "/tabletop/hdas/feedback_arm_left"},
            {"left_joint_states_slave_topic": "/hdas/feedback_arm_left"},
            {"left_arm_joint_target_position_slave_topic": "/dagger/leader_raw/arm_left"},
            {"left_arm_joint_command_slave_topic": "/motion_control/control_arm_left"},
            {"right_joint_states_host_topic": "/tabletop/hdas/feedback_arm_right"},
            {"right_joint_states_slave_topic": "/hdas/feedback_arm_right"},
            {"right_arm_joint_target_position_slave_topic": "/dagger/leader_raw/arm_right"},
            {"right_arm_joint_command_slave_topic": "/motion_control/control_arm_right"},
            {"teleop_chassis_vel": "/dagger/unused_chassis"},
            {"gripper_mode": "mode1"},
            {"default_chassis_vel": 0.0},
        ],
        remappings=[
            ("/motion_target/target_joint_state_arm_left", "/dagger/leader_raw/arm_left"),
            ("/motion_target/target_joint_state_arm_right", "/dagger/leader_raw/arm_right"),
            ("/motion_target/target_position_gripper_left", "/dagger/leader_raw/gripper_left"),
            ("/motion_target/target_position_gripper_right", "/dagger/leader_raw/gripper_right"),
            ("/motion_target/target_speed_chassis", "/dagger/unused_chassis"),
            ("/motion_target/target_speed_torso", "/dagger/unused_torso"),
        ],
    )
    return LaunchDescription([node])
