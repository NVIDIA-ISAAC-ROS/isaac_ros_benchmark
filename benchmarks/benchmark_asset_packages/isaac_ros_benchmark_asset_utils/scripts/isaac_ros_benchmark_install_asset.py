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

"""Install files declared by a benchmark asset manifest."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile


def load_manifest(path):
    """Load a direct-download or custom benchmark asset manifest."""
    with path.open(encoding='utf-8') as stream:
        manifest = json.load(stream)

    if not isinstance(manifest, dict) or not manifest.get('name'):
        raise ValueError('asset manifest must contain a name')
    return manifest


def expand_path(path):
    """Expand the small set of supported output path placeholders."""
    return path.replace('{architecture}', platform.machine())


def output_paths(manifest):
    """Return relative paths installed by an asset."""
    paths = manifest.get('outputs')
    if paths is None:
        paths = [file['path'] for file in manifest.get('files', [])]
    if not paths:
        raise ValueError(f"asset {manifest['name']!r} has no outputs")
    return [expand_path(path) for path in paths]


def assets_root():
    """Return the benchmark asset installation root."""
    workspace = os.environ.get('ISAAC_ROS_WS')
    if not workspace:
        raise ValueError('ISAAC_ROS_WS must be set to install benchmark assets')
    return Path(workspace) / 'src/ros2_benchmark/assets'


def resolve_output_path(root, relative_path):
    """Resolve a manifest output without leaving the asset installation root."""
    path = Path(expand_path(relative_path))
    root = root.resolve()
    candidate = (root / path).resolve()
    if path.is_absolute() or candidate == root or root not in candidate.parents:
        raise ValueError(f'asset path escapes install root: {relative_path!r}')
    return candidate


def download(destination, source, manifest_dir):
    """Install a checksum-verified download or packaged file."""
    if bool(source.get('url')) == bool(source.get('local_path')):
        raise ValueError('asset source must have exactly one of url or local_path')
    if source.get('local_path'):
        local_path = resolve_output_path(manifest_dir, source['local_path'])
        if hashlib.sha256(local_path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError(f'checksum mismatch for packaged asset: {local_path}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, destination)
        return

    downloader = os.environ.get(
        'ISAAC_ROS_BENCHMARK_DOWNLOADER', 'isaac_ros_benchmark_download_asset')
    subprocess.run([
        downloader,
        str(destination),
        source['url'],
        source['sha256'],
    ], check=True)


class Preparation:
    """Give a recipe verified sources and temporary output paths."""

    def __init__(self, manifest, manifest_path, temporary_root):
        self.manifest = manifest
        self.manifest_path = manifest_path
        self.root = temporary_root
        self.outputs = [resolve_output_path(self.root / 'outputs', path)
                        for path in output_paths(manifest)]
        for path in self.outputs:
            path.parent.mkdir(parents=True, exist_ok=True)

    def source(self, name):
        """Download a named input using the shared checksum/cache policy."""
        cache = Path(os.environ['ISAAC_ROS_WS']) / 'isaac_ros_assets'
        destination = resolve_output_path(cache, f"{self.manifest['name']}/{name}")
        download(destination, self.manifest['sources'][name], self.manifest_path.parent)
        return destination

    def extract(self, name, members=(), strip_components=0):
        """Extract selected members of a checksum-verified source archive."""
        destination = resolve_output_path(self.root / 'sources', name)
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            'tar', '-xzf', str(self.source(name)), '-C', str(destination),
            f'--strip-components={strip_components}', '--', *members,
        ], check=True)
        return destination

    def copy(self, source, output_index):
        """Stage a recipe output without replacing the installed asset."""
        shutil.copyfile(source, self.outputs[output_index])


def recipe_manifest(recipe):
    """Locate a recipe's manifest in either the source or installed layout."""
    directory = recipe.absolute().parent
    source = directory.parent / 'asset.json'
    if source.is_file():
        return source
    return directory.parent.parent / 'share' / directory.name / 'asset.json'


def fingerprint(inputs):
    """Hash content and tool versions, never their installation paths."""
    values = [hashlib.sha256(value.read_bytes()).hexdigest()
              if isinstance(value, Path) else value for value in inputs]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def install_recipe(manifest, manifest_path, recipe_path, root):
    """Prepare and validate every output before publishing a successful state."""
    paths = [resolve_output_path(root, path) for path in output_paths(manifest)]
    root.mkdir(parents=True, exist_ok=True)
    state_path = Path(str(paths[0]) + '.install-state')
    lock_path = Path(str(state_path) + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recipe = runpy.run_path(str(recipe_path))
        inputs = [manifest_path, recipe_path, Path(__file__), platform.machine()]
        inputs.extend(recipe.get('cache_inputs', lambda: [])())
        state = fingerprint(inputs)
        direct = recipe.get('DIRECT_SOURCES', {})
        for index, name in direct.items():
            download(paths[index], manifest['sources'][name], manifest_path.parent)
        generated = [index for index in range(len(paths)) if index not in direct]
        if (state_path.is_file() and state_path.read_text().strip() == state
                and all(paths[index].is_file() and paths[index].stat().st_size
                        for index in generated)):
            return

        # A failed refresh must not be mistaken for a completed installation.
        state_path.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix='.asset-prepare-', dir=root) as temporary:
            context = Preparation(manifest, manifest_path, Path(temporary))
            recipe['prepare'](context)
            for index in generated:
                staged = context.outputs[index]
                if not staged.is_file() or not staged.stat().st_size:
                    raise ValueError(f'recipe did not produce a nonempty output: {paths[index]}')
            for index in generated:
                paths[index].parent.mkdir(parents=True, exist_ok=True)
                context.outputs[index].chmod(0o644)
                os.replace(context.outputs[index], paths[index])
            staged_state = Path(temporary) / 'install-state'
            staged_state.write_text(state + '\n')
            os.replace(staged_state, state_path)


def main():
    """Install direct files or expose manifest data to a custom installer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, nargs='?')
    parser.add_argument('--recipe', type=Path, help='Python preparation recipe')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--print-install-paths', action='store_true')
    action.add_argument('--download-source', nargs=2, metavar=('NAME', 'DESTINATION'))
    args = parser.parse_args()

    try:
        if args.manifest is None:
            if args.recipe is None:
                raise ValueError('a manifest or --recipe is required')
            args.manifest = recipe_manifest(args.recipe)
        manifest = load_manifest(args.manifest)
        root = assets_root()

        if args.print_install_paths:
            paths = [resolve_output_path(root, path) for path in output_paths(manifest)]
            print(' '.join(str(path) for path in paths), end='')
            return 0

        if args.download_source:
            name, destination = args.download_source
            source = manifest.get('sources', {}).get(name)
            if source is None:
                raise ValueError(f"asset {manifest['name']!r} has no source {name!r}")
            download(Path(destination), source, args.manifest.parent)
            return 0

        if os.environ.get('ISAAC_ROS_SKIP_ASSET_INSTALL'):
            print('Skipping benchmark asset installation.')
            return 0

        if args.recipe is not None:
            install_recipe(manifest, args.manifest, args.recipe, root)
            return 0

        files = manifest.get('files')
        if not files:
            raise ValueError(f"asset {manifest['name']!r} requires a custom installer")
        paths = [resolve_output_path(root, file['path']) for file in files]
        for path, file in zip(paths, files):
            download(path, file, args.manifest.parent)
    except (ImportError, KeyError, OSError, TypeError, ValueError,
            subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
