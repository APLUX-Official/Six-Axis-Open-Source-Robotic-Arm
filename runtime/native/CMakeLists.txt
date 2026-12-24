cmake_minimum_required(VERSION 3.16)
project(qrb_zerocopy_cam)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH "/opt/ros/jazzy/lib")
set(CMAKE_INSTALL_RPATH "/opt/ros/jazzy/lib")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(lib_mem_dmabuf REQUIRED)
find_package(qrb_ros_transport_image_type REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(qrb_zerocopy_cam_node qrb_zerocopy_cam_node.cpp)
ament_target_dependencies(qrb_zerocopy_cam_node
  rclcpp
  sensor_msgs
  lib_mem_dmabuf
  qrb_ros_transport_image_type
)
target_include_directories(qrb_zerocopy_cam_node PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(qrb_zerocopy_cam_node ${OpenCV_LIBS})
set_target_properties(qrb_zerocopy_cam_node PROPERTIES
  BUILD_RPATH "/opt/ros/jazzy/lib"
  INSTALL_RPATH "/opt/ros/jazzy/lib"
)
