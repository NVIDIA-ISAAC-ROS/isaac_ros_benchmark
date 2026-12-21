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

"""Export SAM2 and stage its Triton configuration and warmup inputs."""

from importlib.metadata import version
from pathlib import Path
import subprocess


def cache_inputs():
    """Invalidate the export when its implementation or Python tools change."""
    prefix = subprocess.check_output(
        ['ros2', 'pkg', 'prefix', 'isaac_ros_segment_anything2'], text=True).strip()
    return [Path(prefix) / 'lib/isaac_ros_segment_anything2/sam2_onnx_exporter.py',
            *[f'{package}={version(package)}' for package in ('torch', 'torchvision', 'onnx')]]


def prepare(context):
    """Generate ONNX from the pinned checkpoint and use public quickstart metadata."""
    prefix = 'isaac_ros_segment_anything2/'
    members = ['sam2_config.pbtxt', 'warmup/original_size_i32.raw',
               'warmup/permutation_i64.raw']
    source = context.extract('quickstart', [prefix + member for member in members],
                             strip_components=1)
    subprocess.run([
        'ros2', 'run', 'isaac_ros_segment_anything2', 'sam2_onnx_exporter.py',
        '--checkpoint', str(context.source('checkpoint')),
        '--output', str(context.outputs[0]),
    ], check=True)
    for index, member in enumerate(members, start=1):
        context.copy(source / member, index)
