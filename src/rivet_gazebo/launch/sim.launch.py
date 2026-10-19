"""Spawn RIVET on the bench in Gazebo Harmonic and start its ros2_control controllers.

ros2 launch rivet_gazebo sim.launch.py
ros2 launch rivet_gazebo sim.launch.py gui:=false use_rviz:=true    # headless server, watch in RViz
"""
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    gazebo_pkg = FindPackageShare("rivet_gazebo")
    description_pkg = FindPackageShare("rivet_description")
    world = LaunchConfiguration("world")
    gui = LaunchConfiguration("gui")
    use_rviz = LaunchConfiguration("use_rviz")

    robot_description = ParameterValue(
        Command([
            "xacro ", PathJoinSubstitution([description_pkg, "urdf", "rivet.urdf.xacro"]),
            " sim_mode:=gz", " mount_xyz:='0 0 0.9'",
        ]),
        value_type=str,
    )

    # Gazebo resolves package://rivet_description/... against GZ_SIM_RESOURCE_PATH,
    # so the directory that contains share/rivet_description must be on it.
    resource_path = AppendEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([description_pkg, ".."])
    )

    gz_sim_launch = PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
    gazebo_with_gui = IncludeLaunchDescription(
        gz_sim_launch,
        launch_arguments={"gz_args": [world, " -r"], "on_exit_shutdown": "true"}.items(),
        condition=IfCondition(gui),
    )
    gazebo_server_only = IncludeLaunchDescription(
        gz_sim_launch,
        launch_arguments={"gz_args": [world, " -r -s"], "on_exit_shutdown": "true"}.items(),
        condition=UnlessCondition(gui),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
        output="screen",
    )

    # The world name is detected by create; the URDF world_to_base joint fixes the rail at mount_xyz.
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-topic", "robot_description", "-name", "rivet"],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{
            "config_file": PathJoinSubstitution([gazebo_pkg, "config", "ros_gz_bridge.yaml"]),
            "use_sim_time": True,
        }],
        output="screen",
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster"],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    motion_controllers_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["rail_arm_controller", "gripper_controller"],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", PathJoinSubstitution([description_pkg, "rviz", "display.rviz"])],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz),
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "world",
            default_value=PathJoinSubstitution([gazebo_pkg, "worlds", "rivet_bench_m1.sdf"]),
            description="Path to the Gazebo world SDF file",
        ),
        DeclareLaunchArgument("gui", default_value="true", description="Start the Gazebo GUI (false = server only)"),
        DeclareLaunchArgument("use_rviz", default_value="false", description="Start RViz"),
        resource_path,
        gazebo_with_gui,
        gazebo_server_only,
        robot_state_publisher,
        bridge,
        spawn_robot,
        # The gz_ros2_control controller_manager exists only once the robot is spawned.
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_robot, on_exit=[joint_state_broadcaster_spawner])
        ),
        RegisterEventHandler(
            OnProcessExit(target_action=joint_state_broadcaster_spawner, on_exit=[motion_controllers_spawner])
        ),
        rviz,
    ])
