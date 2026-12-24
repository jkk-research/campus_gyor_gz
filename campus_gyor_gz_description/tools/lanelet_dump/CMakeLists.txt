# Offline dump of the lanelet2_rviz2 road rendering (no ROS graph / DDS needed).
# Not built by colcon (tools/COLCON_IGNORE). Build by hand:
#   source /opt/ros/humble/setup.bash
#   cmake -S . -B build -DLANELET2_RVIZ2_SRC=$HOME/ros2_ws/src/lanelet2_rviz2 && cmake --build build
#   build/lanelet_dump map.osm markers.txt
cmake_minimum_required(VERSION 3.8)
project(lanelet_dump)
set(LANELET2_RVIZ2_SRC "$ENV{HOME}/ros2_ws/src/lanelet2_rviz2" CACHE PATH "lanelet2_rviz2 source directory")
find_package(rclcpp REQUIRED)
find_package(lanelet2_core REQUIRED)
find_package(lanelet2_io REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(ament_cmake REQUIRED)
# RoadOutline.cpp: only with ../lanelet2_rviz2_road_edges.patch
file(GLOB RENDERER ${LANELET2_RVIZ2_SRC}/src/MapRenderer.cpp ${LANELET2_RVIZ2_SRC}/src/RoadOutline.cpp)
add_executable(lanelet_dump lanelet_dump.cpp ${RENDERER})
target_include_directories(lanelet_dump PRIVATE ${LANELET2_RVIZ2_SRC}/include)
target_compile_features(lanelet_dump PUBLIC cxx_std_17)
ament_target_dependencies(lanelet_dump rclcpp lanelet2_core lanelet2_io visualization_msgs)
