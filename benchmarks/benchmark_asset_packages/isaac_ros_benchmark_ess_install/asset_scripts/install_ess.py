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

"""Extract ESS models and the plugin for the current architecture."""

import platform


def prepare(context):
    """Stage the model pair and the matching plugin from the pinned archive."""
    extracted = context.extract('archive')
    models = list(extracted.rglob('ess.onnx'))
    if len(models) != 1:
        raise ValueError('ESS archive must contain exactly one ess.onnx')
    root = models[0].parent
    for index, member in enumerate([
            'ess.onnx', 'light_ess.onnx', f'plugins/{platform.machine()}/ess_plugins.so']):
        context.copy(root / member, index)
