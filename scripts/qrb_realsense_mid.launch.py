from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    parameters = {
        "camera_backend": "realsense",
        "camera_id": 0,
        "serial_number": "",
        "stream_size": 1,
        "stream_name": ["color"],
        "buffer_count": 8,
        "queue_depth": 4,
        "dma_heap": "/dev/dma_heap/system",
        "enable_accel": False,
        "enable_gyro": False,
        "enable_pose": False,
        "publish_metadata": False,
        "enable_pointcloud": False,
        "pointcloud_color": False,
        "depth_spatial_filter": False,
        "depth_temporal_filter": False,
        "depth_hole_filling": False,
        "accel_fps": 0,
        "gyro_fps": 0,
        "pose_fps": 0,
        "pointcloud_every_n": 1,
        "pointcloud_buffer_count": 4,
        "pointcloud_depth_stream": "depth",
        "pointcloud_color_stream": "color",
        "align_to": "",
        "color.source": "color",
        "color.format": "rgb8",
        "color.width": 640,
        "color.height": 480,
        "color.fps": 15,
    }
    return LaunchDescription([
        ComposableNodeContainer(
            name="realsense_container",
            namespace="",
            package="rclcpp_components",
            executable="component_container",
            composable_node_descriptions=[
                ComposableNode(
                    package="qrb_ros_camera",
                    plugin="qrb_ros::camera::CameraNode",
                    name="realsense_camera",
                    parameters=[parameters],
                    remappings=[("/cam0_color", "/mid_camera/color/image_raw")],
                    extra_arguments=[{"use_intra_process_comms": True}],
                )
            ],
            output="screen",
        )
    ])
