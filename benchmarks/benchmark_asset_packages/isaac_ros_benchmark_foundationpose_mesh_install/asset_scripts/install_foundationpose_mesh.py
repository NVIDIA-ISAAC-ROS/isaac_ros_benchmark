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

"""Install the mesh, material, and texture from the FoundationPose quickstart."""


def prepare(context):
    """Extract only the three mesh files used by the benchmark."""
    prefix = 'isaac_ros_foundationpose/Mac_and_cheese_0_1/'
    members = ['Mac_and_cheese_0_1.obj', 'Mac_and_cheese_0_1.obj.mtl',
               'materials/textures/baked_mesh_tex0.png']
    source = context.extract('quickstart', [prefix + member for member in members],
                             strip_components=2)
    for index, member in enumerate(members):
        context.copy(source / member, index)
