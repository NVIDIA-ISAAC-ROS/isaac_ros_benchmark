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

"""Export full SAM while installing the small, independently cached assets."""

from importlib.metadata import version
import os
from pathlib import Path
import subprocess

DIRECT_SOURCES = {1: 'config', 2: 'mobile_sam'}


def cache_inputs():
    """Invalidate the export when its implementation or Python tools change."""
    prefix = subprocess.check_output(
        ['ros2', 'pkg', 'prefix', 'isaac_ros_segment_anything'], text=True).strip()
    return [Path(prefix) / 'lib/isaac_ros_segment_anything/torch_to_onnx.py',
            *[f'{package}={version(package)}' for package in ('torch', 'torchvision', 'onnx')]]


def prepare(context):
    """Use the pinned upstream SAM module only in the export subprocess."""
    source = context.extract('sam_source', strip_components=1)
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(source) + (
        os.pathsep + environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')
    subprocess.run([
        'ros2', 'run', 'isaac_ros_segment_anything', 'torch_to_onnx.py',
        '--checkpoint', str(context.source('checkpoint')),
        '--output', str(context.outputs[0]),
        '--model-type', 'vit_b', '--sam-type', 'SAM', '--opset', '17',
    ], check=True, env=environment)
