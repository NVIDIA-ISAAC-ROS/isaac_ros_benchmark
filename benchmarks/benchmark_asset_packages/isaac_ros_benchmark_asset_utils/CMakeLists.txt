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
project(isaac_ros_benchmark_asset_utils)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

install(
  PROGRAMS
    scripts/isaac_ros_benchmark_download_asset
    scripts/isaac_ros_benchmark_install_asset.py
  DESTINATION bin
)

if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(BASH_EXECUTABLE bash REQUIRED)
  add_test(NAME benchmark_install_asset
    COMMAND "${CMAKE_COMMAND}" -E env
      "INSTALLER=${CMAKE_CURRENT_SOURCE_DIR}/scripts/isaac_ros_benchmark_install_asset.py"
      "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/isaac_ros_benchmark_install_asset_test.py")
  add_test(NAME benchmark_download_asset
    COMMAND "${CMAKE_COMMAND}" -E env
      "DOWNLOADER=${CMAKE_CURRENT_SOURCE_DIR}/scripts/isaac_ros_benchmark_download_asset"
      "${BASH_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/isaac_ros_benchmark_download_asset_test.sh")
  add_test(NAME benchmark_download_cache
    COMMAND "${CMAKE_COMMAND}" -E env
      "DOWNLOADER=${CMAKE_CURRENT_SOURCE_DIR}/scripts/isaac_ros_benchmark_download_asset"
      "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/isaac_ros_benchmark_download_cache_test.py")
endif()

ament_auto_package()
