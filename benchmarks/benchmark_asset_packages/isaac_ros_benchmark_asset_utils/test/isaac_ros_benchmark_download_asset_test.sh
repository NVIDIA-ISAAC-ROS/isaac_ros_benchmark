#!/usr/bin/env bash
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
set -euo pipefail

test_directory="$(mktemp -d)"
trap 'rm -rf "${test_directory}"' EXIT

destination="${test_directory}/assets/model"
mkdir -p "$(dirname "${destination}")"
printf 'benchmark asset\n' >"${destination}"
checksum="$(sha256sum "${destination}" | cut -d ' ' -f 1)"

if "${DOWNLOADER}"; then
  echo "Downloader accepted missing arguments" >&2
  exit 1
fi

"${DOWNLOADER}" "${destination}" "${test_directory}/missing" "${checksum}"

bad_destination="${test_directory}/assets/bad-model"
if "${DOWNLOADER}" "${bad_destination}" "http://127.0.0.1:1/missing" "${checksum}"; then
  echo "Downloader accepted a failed download" >&2
  exit 1
fi

test ! -e "${bad_destination}"
test -z "$(find "$(dirname "${bad_destination}")" -name '*.part.*' -print -quit)"
