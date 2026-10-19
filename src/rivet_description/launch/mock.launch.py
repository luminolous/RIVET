"""Run RIVET on ros2_control mock hardware (no Gazebo), with RViz.

ros2 launch rivet_description mock.launch.py
ros2 launch rivet_description mock.launch.py use_rviz:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("rivet_description")
    use_rviz = LaunchConfiguration("use_rviz")
    controllers_yaml = PathJoinSubstitution([pkg, "config", "ros2_controllers.yaml"])

    robot_description = ParameterValue(
        Command(["xacro ", PathJoinSubstitution([pkg, "urdf", "rivet.urdf.xacro"]), " sim_mode:=mock"]),
        value_type=str,
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description}],
        output="screen",
    )

    # The Jazzy controller_manager reads the URDF from the robot_description topic.
    control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[controllers_yaml],
        remappings=[("~/robot_description", "/robot_description")],
        output="screen",
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster"],
        output="screen",
    )

    motion_controllers_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["rail_arm_controller", "gripper_controller"],
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", PathJoinSubstitution([pkg, "rviz", "display.rviz"])],
        condition=IfCondition(use_rviz),
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="true", description="Start RViz"),
        robot_state_publisher,
        control_node,
        joint_state_broadcaster_spawner,
        RegisterEventHandler(
            OnProcessExit(
                target_action=joint_state_broadcaster_spawner,
                on_exit=[motion_controllers_spawner],
            )
        ),
        rviz,
    ])
