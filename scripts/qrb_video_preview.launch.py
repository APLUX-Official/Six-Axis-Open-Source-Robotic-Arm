"""QIR SDK hardware H.264 preview pipeline for IQ9 (:8090).

Encodes live NV12 camera streams (/preview/{mid,left,right}/nv12) to H.264
Annex-B (/preview/{mid,left,right}/h264) via qrb_ros_video (V4L2 Iris3)
inside a single ComposableNodeContainer.
"""

from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

CAMS = ("mid", "left", "right")


def generate_launch_description() -> LaunchDescription:
    nodes = [
        ComposableNode(
            package="qrb_ros_video",
            plugin="qrb_ros::video::Encoder",
            name=f"enc_{cam}",
            parameters=[
                {
                    "format": "h264",
                    "pixel-format": "nv12",
                    "width": "640",
                    "height": "480",
                    "framerate": "15",
                    "bitrate": "2000000",
                    "rate-control": "variable",
                    "profile": "high",
                    "level": "4.1",
                }
            ],
            remappings=[
                ("input", f"/preview/{cam}/nv12"),
                ("output", f"/preview/{cam}/h264"),
            ],
            extra_arguments=[{"use_intra_process_comms": True}],
        )
        for cam in CAMS
    ]

    container = ComposableNodeContainer(
        name="video_preview_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=nodes,
        output="screen",
    )
    return LaunchDescription([container])
