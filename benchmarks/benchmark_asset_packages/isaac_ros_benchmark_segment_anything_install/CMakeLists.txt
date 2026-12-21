# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
project(isaac_ros_benchmark_segment_anything_install)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

get_filename_component(SEGMENT_ANYTHING_PREFIX
  "${isaac_ros_segment_anything_DIR}/../../.." ABSOLUTE)
install_isaac_ros_asset(install_segment_anything
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/asset_scripts/install_segment_anything.py"
    "${isaac_ros_benchmark_asset_utils_DIR}/../../../bin/isaac_ros_benchmark_install_asset.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/asset.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/config.pbtxt"
    "${SEGMENT_ANYTHING_PREFIX}/lib/isaac_ros_segment_anything/torch_to_onnx.py")
install(FILES asset.json config.pbtxt DESTINATION share/${PROJECT_NAME})
install(PROGRAMS asset_scripts/install_segment_anything.sh DESTINATION lib/${PROJECT_NAME})

install(FILES asset_scripts/install_segment_anything.py DESTINATION lib/${PROJECT_NAME})

ament_auto_package()
