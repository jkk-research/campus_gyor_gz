cmake_minimum_required(VERSION 3.8)
project(campus_gyor_gz_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY models DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/generate_ground.py DESTINATION lib/${PROJECT_NAME})

# models/ on IGN_GAZEBO_RESOURCE_PATH / GZ_SIM_RESOURCE_PATH when the workspace is sourced
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/${PROJECT_NAME}.dsv.in")

ament_package()
