#!/usr/bin/env python3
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

"""Generate the benchmark asset lock."""

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import sys


ASSET_PATH_PATTERN = re.compile(
    r'assets/((?:datasets|models|configs)/[^\s,`)]+)')


def validate_source(name, source, package_dir):
    """Validate download or packaged-file metadata."""
    checksum = source.get('sha256', '')
    if (bool(source.get('url')) == bool(source.get('local_path')) or
            len(checksum) != 64 or
            any(character not in '0123456789abcdef' for character in checksum)):
        raise ValueError(f'asset {name!r} has an incomplete source')
    if source.get('local_path'):
        path = PurePosixPath(source['local_path'])
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise ValueError(f'asset {name!r} has an invalid local source')
        packaged_file = package_dir / path
        actual_checksum = hashlib.sha256(packaged_file.read_bytes()).hexdigest()
        if actual_checksum != checksum:
            raise ValueError(
                f'{packaged_file}: packaged asset checksum mismatch; '
                'update the file and manifest together')


def validate_output_path(name, output):
    """Validate a path relative to the benchmark assets directory."""
    path = PurePosixPath(output.replace('{architecture}', 'architecture'))
    if (path.is_absolute() or '..' in path.parts or not path.parts or
            path.parts[0] not in ('configs', 'datasets', 'models')):
        raise ValueError(f'asset {name!r} has invalid output {output!r}')


def validate_direct_asset(name, manifest, package_dir):
    """Validate the output paths and sources of a direct-download asset."""
    if manifest.get('outputs'):
        raise ValueError(f'direct asset {name!r} must derive outputs from files')
    for source in manifest['files']:
        if not source.get('path'):
            raise ValueError(f'asset {name!r} has a file without a path')
        validate_output_path(name, source['path'])
        validate_source(name, source, package_dir)


def load_manifest(path):
    """Load and validate one package-level asset manifest."""
    with path.open(encoding='utf-8') as stream:
        manifest = json.load(stream)

    if not isinstance(manifest, dict) or not manifest.get('name'):
        raise ValueError(f'{path} must contain an asset name')
    name = manifest['name']
    expected_package = f'isaac_ros_benchmark_{name}_install'
    if path.parent.name != expected_package:
        raise ValueError(f'asset {name!r} is in package {path.parent.name!r}')

    files = manifest.get('files')
    sources = manifest.get('sources')
    if bool(files) == bool(sources):
        raise ValueError(f'asset {name!r} must contain either files or sources')

    if files:
        validate_direct_asset(name, manifest, path.parent)
    else:
        if not isinstance(sources, dict) or not manifest.get('outputs'):
            raise ValueError(f'custom asset {name!r} has incomplete sources or outputs')
        for source in sources.values():
            validate_source(name, source, path.parent)
        for output in manifest['outputs']:
            validate_output_path(name, output)

    return name, {key: value for key, value in manifest.items() if key != 'name'}


def generate_catalog(asset_packages_dir):
    """Aggregate all package-level manifests into the catalog lock."""
    assets = {}
    manifest_paths = sorted(asset_packages_dir.glob(
        'isaac_ros_benchmark_*_install/asset.json'))
    if not manifest_paths:
        raise ValueError('no benchmark asset manifests found')
    for manifest_path in manifest_paths:
        name, asset = load_manifest(manifest_path)
        if name in assets:
            raise ValueError(f'duplicate asset name: {name!r}')
        assets[name] = asset
    return assets


def asset_outputs(asset):
    """Return installed paths for either a direct or transformed asset."""
    return asset.get('outputs') or [source['path'] for source in asset['files']]


def read_benchmark(script_path):
    """Read asset paths without importing the benchmark script."""
    tree = ast.parse(script_path.read_text(encoding='utf-8'), filename=str(script_path))
    docstring = ast.get_docstring(tree) or ''
    asset_paths = sorted(set(ASSET_PATH_PATTERN.findall(docstring)))
    if not asset_paths:
        raise ValueError(f'{script_path} declares no asset paths')
    return asset_paths


def find_asset(asset_path, assets):
    """Map a declared path to one logical asset."""
    matches = [
        name
        for name, asset in assets.items()
        for prefix in [posixpath.commonpath(asset_outputs(asset))]
        if asset_path == prefix or asset_path.startswith(f'{prefix}/')
    ]
    if len(matches) != 1:
        raise ValueError(f'{asset_path!r} matches catalog assets {matches}')
    return matches[0]


def generate_lock(benchmarks_dir, assets):
    """Map each benchmark script to its package and logical assets."""
    scripts = {}

    for script_path in sorted(benchmarks_dir.glob('*_benchmark/scripts/*.py')):
        package = script_path.parent.parent.name
        asset_paths = read_benchmark(script_path)
        benchmark_assets = sorted({find_asset(path, assets) for path in asset_paths})
        if script_path.name in scripts:
            raise ValueError(f'duplicate benchmark script name: {script_path.name}')
        scripts[script_path.name] = {
            'assets': benchmark_assets,
            'package': package,
        }

    used_assets = {name for entry in scripts.values() for name in entry['assets']}
    unused_assets = sorted(set(assets) - used_assets)
    if unused_assets:
        raise ValueError(f'unused catalog assets: {unused_assets}')

    return scripts


def main():
    """Generate the lock, or check that the committed lock is current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()

    asset_package = Path(__file__).resolve().parent.parent
    asset_packages_dir = asset_package.parent / 'benchmark_asset_packages'
    catalog_path = asset_package / 'benchmark_asset_catalog.lock.json'
    lock_path = asset_package / 'benchmarks.lock.json'

    try:
        assets = generate_catalog(asset_packages_dir)
        generated_files = {
            catalog_path: json.dumps(assets, indent=2, sort_keys=True) + '\n',
            lock_path: json.dumps(
                generate_lock(asset_package.parent, assets), indent=2, sort_keys=True) + '\n',
        }
        if args.check:
            for path, generated in generated_files.items():
                if path.read_text(encoding='utf-8') != generated:
                    raise ValueError(f'{path} is stale; regenerate it')
        else:
            for path, generated in generated_files.items():
                path.write_text(generated, encoding='utf-8')
                print(f'Generated {path}')
    except (OSError, SyntaxError, TypeError, ValueError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
