cmake_minimum_required(VERSION 3.8)
project(campus_gyor_gz_application)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/traffic_node.py scripts/steering_to_cmd_vel.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/people_sim.py scripts/traffic_graph.py scripts/traffic_sim.py DESTINATION lib/${PROJECT_NAME})

ament_package()
