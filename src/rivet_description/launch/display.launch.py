"""Show RIVET in RViz with joint sliders.

ros2 launch rivet_description display.launch.py
ros2 launch rivet_description display.launch.py gui:=false     # no slider window, all joints at zero
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("rivet_description")
    gui = LaunchConfiguration("gui")
    use_rviz = LaunchConfiguration("rviz")

    robot_description = ParameterValue(
        Command(["xacro ", PathJoinSubstitution([pkg, "urdf", "rivet.urdf.xacro"])]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="Show joint_state_publisher_gui"),
        DeclareLaunchArgument("rviz", default_value="true", description="Start RViz"),

        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
            output="screen",
        ),
        Node(
            package="joint_state_publisher_gui",
            executable="joint_state_publisher_gui",
            condition=IfCondition(gui),
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            condition=UnlessCondition(gui),
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([pkg, "rviz", "display.rviz"])],
            condition=IfCondition(use_rviz),
            output="screen",
        ),
    ])
