# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22.1)
project(isaac_ros_benchmark LANGUAGES C CXX)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()


find_package(ament_cmake_auto REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_auto_find_build_dependencies()
ament_python_install_package(${PROJECT_NAME})

find_package(CUDAToolkit REQUIRED)

# BufferPlaybackNode
ament_auto_add_library(buffer_playback_node SHARED
  src/buffer_playback_node.cpp)
target_link_libraries(buffer_playback_node CUDA::cuda_driver CUDA::cudart)
rclcpp_components_register_nodes(
  buffer_playback_node "isaac_ros_benchmark::BufferPlaybackNode")
set_target_properties(buffer_playback_node PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

# rosidl buffer topic adapters
ament_auto_add_library(rosidl_buffer_topic_adapters SHARED
  src/rosidl_buffer_topic_adapters.cpp)
target_link_libraries(rosidl_buffer_topic_adapters CUDA::cuda_driver CUDA::cudart)
pluginlib_export_plugin_description_file(
  isaac_ros_benchmark buffer_message_plugins.xml)
set_target_properties(rosidl_buffer_topic_adapters PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

# BufferMonitorNode
ament_auto_add_library(buffer_monitor_node SHARED
  src/buffer_monitor_node.cpp)
rclcpp_components_register_nodes(
  buffer_monitor_node "isaac_ros_benchmark::BufferMonitorNode")
set_target_properties(buffer_monitor_node PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

# Install Python executables
install(PROGRAMS
  ../scripts/benchmark_catalog.py
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES ../benchmark_catalog.json DESTINATION share/${PROJECT_NAME}/catalog)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME benchmark_catalog
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/test_benchmark_catalog.py")

  # Ignore copyright notices since we use custom NVIDIA Isaac ROS Software License
  set(ament_cmake_copyright_FOUND TRUE)

  ament_lint_auto_find_test_dependencies()

  # The FindPythonInterp and FindPythonLibs modules are removed
  if(POLICY CMP0148)
    cmake_policy(SET CMP0148 OLD)
  endif()

  find_package(launch_testing_ament_cmake REQUIRED)

  add_launch_test(test/buffer_playback_node_pol.py TIMEOUT "60")
  add_launch_test(test/buffer_monitor_node_pol.py TIMEOUT "60")
endif()


# Embed versioning information into installed files
ament_index_get_resource(ISAAC_ROS_COMMON_CMAKE_PATH isaac_ros_common_cmake_path isaac_ros_common)
include("${ISAAC_ROS_COMMON_CMAKE_PATH}/isaac_ros_common-version-info.cmake")
generate_version_info(${PROJECT_NAME})

ament_auto_package(INSTALL_TO_SHARE config)
