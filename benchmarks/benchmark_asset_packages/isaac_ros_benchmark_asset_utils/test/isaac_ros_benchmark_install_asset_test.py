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

"""Tests for the manifest-driven benchmark asset installer."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest


class InstallAssetTest(unittest.TestCase):

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        temporary_path = Path(self.temporary_directory.name)
        self.workspace = temporary_path / 'workspace'
        self.log = temporary_path / 'downloads.jsonl'
        self.downloader = temporary_path / 'download'
        self.downloader.write_text(
            '#!/usr/bin/env python3\n'
            'import json, os, pathlib, sys\n'
            'with open(os.environ["DOWNLOAD_LOG"], "a", encoding="utf-8") as stream:\n'
            '    stream.write(json.dumps(sys.argv[1:]) + "\\n")\n'
            'pathlib.Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)\n'
            'pathlib.Path(sys.argv[1]).touch()\n',
            encoding='utf-8')
        self.downloader.chmod(0o755)
        self.manifest = temporary_path / 'asset.json'
        self.manifest.write_text(json.dumps({
            'name': 'test',
            'files': [{
                'path': 'models/test/model.onnx',
                'url': 'https://example.test/model.onnx',
                'sha256': 'a' * 64,
            }],
        }), encoding='utf-8')
        self.environment = os.environ | {
            'DOWNLOAD_LOG': str(self.log),
            'ISAAC_ROS_BENCHMARK_DOWNLOADER': str(self.downloader),
            'ISAAC_ROS_WS': str(self.workspace),
        }
        self.installer = os.environ['INSTALLER']

    def tearDown(self):
        self.temporary_directory.cleanup()

    def run_installer(self, *arguments):
        return subprocess.run(
            [self.installer, str(self.manifest), *arguments],
            check=True, capture_output=True, text=True, env=self.environment)

    def test_installs_direct_files(self):
        self.run_installer()
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(calls, [[
            str(self.workspace / 'src/ros2_benchmark/assets/models/test/model.onnx'),
            'https://example.test/model.onnx',
            'a' * 64,
        ]])

    def test_rejects_outputs_outside_asset_root_before_downloading(self):
        root = self.workspace / 'src/ros2_benchmark/assets'
        root.mkdir(parents=True)
        (root / 'outside').symlink_to(Path(self.temporary_directory.name))
        invalid_paths = [
            '../escaped.onnx',
            str(root / 'absolute.onnx'),
            'outside/escaped.onnx',
            '.',
        ]
        for path in invalid_paths:
            for arguments in [(), ('--print-install-paths',)]:
                with self.subTest(path=path, arguments=arguments):
                    self.manifest.write_text(json.dumps({
                        'name': 'invalid',
                        'files': [
                            {'path': 'valid.onnx', 'url': 'https://example.test/model',
                             'sha256': 'a' * 64},
                            {'path': path, 'url': 'https://example.test/model',
                             'sha256': 'a' * 64},
                        ],
                    }), encoding='utf-8')
                    with self.assertRaises(subprocess.CalledProcessError) as context:
                        self.run_installer(*arguments)
                    self.assertIn('asset path escapes install root', context.exception.stderr)
                    self.assertFalse(self.log.exists())

    def test_prints_custom_outputs_and_downloads_named_source(self):
        self.manifest.write_text(json.dumps({
            'name': 'custom',
            'sources': {
                'archive': {
                    'url': 'https://example.test/archive.tar.gz',
                    'sha256': 'b' * 64,
                },
            },
            'outputs': ['models/custom/{architecture}/plugin.so'],
        }), encoding='utf-8')

        result = self.run_installer('--print-install-paths')
        self.assertEqual(
            result.stdout,
            str(self.workspace / 'src/ros2_benchmark/assets/models/custom' /
                platform.machine() / 'plugin.so'))

        destination = Path(self.temporary_directory.name) / 'archive.tar.gz'
        self.run_installer('--download-source', 'archive', str(destination))
        self.assertTrue(destination.is_file())

    def test_packaged_config_copies_without_downloading_and_rejects_corruption(self):
        config = self.manifest.parent / 'config.pbtxt'
        original = b'name: "test"\n'
        config.write_bytes(original)
        self.manifest.write_text(json.dumps({
            'name': 'test',
            'files': [{
                'path': 'models/test/config.pbtxt',
                'local_path': 'config.pbtxt',
                'sha256': hashlib.sha256(original).hexdigest(),
            }],
        }), encoding='utf-8')
        self.run_installer()
        destination = self.workspace / 'src/ros2_benchmark/assets/models/test/config.pbtxt'
        self.assertEqual(destination.read_bytes(), original)
        self.assertFalse(self.log.exists())

        config.write_text('corrupt', encoding='utf-8')
        with self.assertRaises(subprocess.CalledProcessError) as context:
            self.run_installer()
        self.assertIn('checksum mismatch', context.exception.stderr)
        self.assertEqual(destination.read_bytes(), original)

    def test_rejects_packaged_config_outside_package(self):
        outside = self.workspace / 'outside.pbtxt'
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b'outside')
        package = self.manifest.parent / 'package'
        package.mkdir()
        self.manifest = package / 'asset.json'
        (package / 'config.pbtxt').symlink_to(outside)
        for source in [str(outside), '../workspace/outside.pbtxt', 'config.pbtxt']:
            with self.subTest(source=source):
                self.manifest.write_text(json.dumps({
                    'name': 'test',
                    'files': [{
                        'path': 'models/test/config.pbtxt',
                        'local_path': source,
                        'sha256': hashlib.sha256(outside.read_bytes()).hexdigest(),
                    }],
                }), encoding='utf-8')
                with self.assertRaises(subprocess.CalledProcessError) as context:
                    self.run_installer()
                self.assertIn('asset path escapes install root', context.exception.stderr)
                self.assertFalse(self.log.exists())


class PreparationTest(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / 'source/package'
        self.recipe = self.package / 'asset_scripts/prepare.py'
        self.recipe.parent.mkdir(parents=True)
        self.manifest = self.package / 'asset.json'
        self.manifest.write_text(json.dumps({
            'name': 'test', 'outputs': ['model.onnx', 'config.pbtxt']}))
        self.recipe.write_text(
            'import os\nfrom pathlib import Path\n'
            'def cache_inputs():\n'
            '    return [Path(os.environ["EXPORTER"]), os.environ.get("TOOL_VERSION", "1")]\n'
            'def prepare(context):\n'
            '    with open(os.environ["EXPORT_LOG"], "a") as log:\n'
            '        log.write("export\\n")\n'
            '    context.outputs[0].write_text("model")\n'
            '    if os.environ.get("FAIL_EXPORT"):\n'
            '        raise ValueError("export failed")\n'
            '    if not os.environ.get("MISSING_OUTPUT"):\n'
            '        context.outputs[1].write_text("config")\n')
        self.exporter = self.root / 'exporter.py'
        self.exporter.write_text('original exporter')
        self.log = self.root / 'exports.log'
        self.environment = os.environ | {
            'ISAAC_ROS_WS': str(self.root / 'workspace'),
            'EXPORTER': str(self.exporter), 'EXPORT_LOG': str(self.log),
        }
        self.environment.pop('ISAAC_ROS_SKIP_ASSET_INSTALL', None)
        self.assets = self.root / 'workspace/src/ros2_benchmark/assets'

    def install(self, *arguments):
        return subprocess.run([os.environ['INSTALLER'], '--recipe', str(self.recipe), *arguments],
                              env=self.environment, text=True, capture_output=True, check=True)

    def export_count(self):
        return len(self.log.read_text().splitlines())

    def test_source_and_installed_layout_share_cache(self):
        self.install()
        package_name = self.package.name
        installed_recipe = self.root / f'prefix/lib/{package_name}/prepare.py'
        installed_manifest = self.root / f'prefix/share/{package_name}/asset.json'
        installed_recipe.parent.mkdir(parents=True)
        installed_manifest.parent.mkdir(parents=True)
        shutil.copyfile(self.recipe, installed_recipe)
        shutil.copyfile(self.manifest, installed_manifest)
        exporter = self.root / 'relocated-exporter.py'
        shutil.copyfile(self.exporter, exporter)
        self.environment['EXPORTER'] = str(exporter)
        self.recipe = installed_recipe
        self.install()
        self.assertEqual(self.export_count(), 1)

    def test_changes_to_each_cache_input_regenerate_outputs(self):
        self.install()
        for index, path in enumerate([self.manifest, self.recipe, self.exporter], start=2):
            path.write_text(path.read_text() + '\n')
            self.install()
            self.assertEqual(self.export_count(), index)
        self.environment['TOOL_VERSION'] = '2'
        self.install()
        self.assertEqual(self.export_count(), 5)

    def test_missing_or_empty_output_is_repaired(self):
        self.install()
        (self.assets / 'model.onnx').unlink()
        self.install()
        (self.assets / 'config.pbtxt').write_text('')
        self.install()
        self.assertEqual(self.export_count(), 3)
        self.assertEqual((self.assets / 'model.onnx').read_text(), 'model')
        self.assertEqual((self.assets / 'config.pbtxt').read_text(), 'config')

    def test_failed_or_incomplete_export_preserves_installed_files(self):
        self.install()
        for flag in ['FAIL_EXPORT', 'MISSING_OUTPUT']:
            with self.subTest(flag=flag):
                self.exporter.write_text(self.exporter.read_text() + '\n')
                self.environment[flag] = '1'
                with self.assertRaises(subprocess.CalledProcessError):
                    self.install()
                self.assertEqual((self.assets / 'model.onnx').read_text(), 'model')
                self.assertEqual((self.assets / 'config.pbtxt').read_text(), 'config')
                self.assertFalse((self.assets / 'model.onnx.install-state').exists())
                self.assertEqual(list(self.assets.glob('.asset-prepare-*')), [])
                del self.environment[flag]
                self.install()
                self.assertTrue((self.assets / 'model.onnx.install-state').is_file())

    def test_direct_asset_restoration_does_not_repeat_export(self):
        config = self.package / 'config.pbtxt'
        config.write_text('config')
        manifest = json.loads(self.manifest.read_text())
        manifest['sources'] = {'config': {
            'local_path': config.name,
            'sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
        }}
        self.manifest.write_text(json.dumps(manifest))
        self.recipe.write_text(self.recipe.read_text() + "\nDIRECT_SOURCES = {1: 'config'}\n")
        self.install()
        (self.assets / 'config.pbtxt').unlink()
        self.install()
        self.assertEqual(self.export_count(), 1)
        self.assertEqual((self.assets / 'config.pbtxt').read_text(), 'config')

    def test_concurrent_installers_prepare_once(self):
        self.recipe.write_text(self.recipe.read_text().replace(
            'def prepare(context):',
            'def prepare(context):\n    import time\n    time.sleep(0.2)'))
        processes = [subprocess.Popen(
            [os.environ['INSTALLER'], '--recipe', str(self.recipe)],
            env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(4)]
        for process in processes:
            stdout, stderr = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 0, stdout + stderr)
        self.assertEqual(self.export_count(), 1)

    def test_print_and_skip_do_not_load_export_dependencies(self):
        self.recipe.write_text('raise ValueError("must not load at configure time")\n')
        result = self.install('--print-install-paths')
        self.assertEqual(result.stdout, f'{self.assets}/model.onnx {self.assets}/config.pbtxt')
        self.environment['ISAAC_ROS_SKIP_ASSET_INSTALL'] = '1'
        self.install()
        self.assertFalse(self.log.exists())
        self.assertFalse(self.assets.exists())


if __name__ == '__main__':
    unittest.main()
