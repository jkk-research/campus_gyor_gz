cmake_minimum_required(VERSION 3.8)
project(campus_gyor_gz_gazebo)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)
# both belong to Gazebo Fortress
find_package(ignition-msgs8 REQUIRED)
find_package(ignition-transport11 REQUIRED)

add_executable(sensor_bridge src/sensor_bridge.cpp)
target_compile_features(sensor_bridge PRIVATE cxx_std_17)
target_compile_options(sensor_bridge PRIVATE -Wall -Wextra -O3 -fno-math-errno -fno-trapping-math)
ament_target_dependencies(sensor_bridge geometry_msgs rclcpp rosgraph_msgs sensor_msgs tf2_msgs)
target_link_libraries(sensor_bridge ignition-msgs8::core ignition-transport11::core)

add_executable(pose_bridge src/pose_bridge.cpp)
target_compile_features(pose_bridge PRIVATE cxx_std_17)
target_compile_options(pose_bridge PRIVATE -Wall -Wextra)
ament_target_dependencies(pose_bridge rclcpp tf2_msgs)
target_link_libraries(pose_bridge ignition-msgs8::core ignition-transport11::core)
install(TARGETS sensor_bridge pose_bridge DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY worlds launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/indicators.py scripts/vehicle_interface.py DESTINATION lib/${PROJECT_NAME})

ament_package()
