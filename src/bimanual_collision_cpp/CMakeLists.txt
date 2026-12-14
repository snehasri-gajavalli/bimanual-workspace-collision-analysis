cmake_minimum_required(VERSION 3.8)
project(bimanual_collision_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_ros_planning REQUIRED)

add_executable(collision_sweep src/collision_sweep.cpp)
ament_target_dependencies(collision_sweep rclcpp moveit_core moveit_ros_planning)

install(TARGETS collision_sweep DESTINATION lib/${PROJECT_NAME})

ament_package()
