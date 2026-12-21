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

"""Tests for download retries, atomic replacement, and shared cache reuse."""

import concurrent.futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest


PAYLOAD = b'checksum-pinned benchmark asset\n'
CHECKSUM = hashlib.sha256(PAYLOAD).hexdigest()
DOWNLOADER = Path(os.environ.get(
    'DOWNLOADER', Path(__file__).resolve().parents[1] /
    'scripts/isaac_ros_benchmark_download_asset')).resolve()


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.requests = 0
        self.requests_lock = threading.Lock()
        self.mode = 'ok'
        test = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):  # noqa: N802 (BaseHTTPRequestHandler interface)
                with test.requests_lock:
                    test.requests += 1
                    request_number = test.requests
                if test.mode == 'retry' and request_number == 1:
                    self.send_response(429)
                    self.send_header('Retry-After', '1')
                    self.end_headers()
                    return
                if test.mode == 'timeout':
                    time.sleep(3)
                payload = b'bad content' if test.mode == 'corrupt' else PAYLOAD
                self.send_response(200)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                if test.mode == 'interrupt' and request_number == 1:
                    payload = payload[:3]
                try:
                    self.wfile.write(payload)
                except BrokenPipeError:
                    pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/asset'

    def download(self, destination, **overrides):
        env = os.environ.copy()
        env.pop('ISAAC_ROS_BENCHMARK_CACHE_DIR', None)
        env['ISAAC_ROS_BENCHMARK_DOWNLOAD_TIMEOUT_SECONDS'] = '8'
        env.update(overrides)
        return subprocess.run(
            ['bash', str(DOWNLOADER), str(destination), self.url, CHECKSUM],
            env=env, capture_output=True, text=True, timeout=15)

    def assert_clean(self):
        self.assertEqual(list(self.root.rglob('*.part.*')), [])

    def test_rate_limit_and_interrupted_transfer(self):
        for mode in ('retry', 'interrupt'):
            with self.subTest(mode=mode):
                self.mode, self.requests = mode, 0
                destination = self.root / mode
                result = self.download(destination)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(destination.read_bytes(), PAYLOAD)
                self.assertEqual(self.requests, 2)
                self.assert_clean()

    def test_checksum_failure_and_timeout_preserve_previous_file(self):
        destination = self.root / 'asset'
        destination.write_bytes(b'previous version')
        for mode in ('corrupt', 'timeout'):
            with self.subTest(mode=mode):
                self.mode = mode
                env = {'ISAAC_ROS_BENCHMARK_DOWNLOAD_TIMEOUT_SECONDS': '1'}
                result = self.download(destination, **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(destination.read_bytes(), b'previous version')
                self.assert_clean()

    def test_shared_cache_serializes_downloads_and_recovers_corruption(self):
        cache = self.root / 'cache'
        env = {'ISAAC_ROS_BENCHMARK_CACHE_DIR': str(cache)}
        destinations = [self.root / str(index) for index in range(4)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda path: self.download(path, **env), destinations))
        self.assertTrue(all(result.returncode == 0 for result in results))
        self.assertEqual(self.requests, 1)
        # Cached bytes satisfy a new destination without accessing a failing URL.
        self.mode = 'corrupt'
        result = self.download(self.root / 'offline', **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.requests, 1)
        destinations[0].write_bytes(b'consumer modification')
        self.assertEqual((cache / CHECKSUM).read_bytes(), PAYLOAD)
        (cache / CHECKSUM).write_bytes(b'corrupt cache')
        self.mode = 'ok'
        result = self.download(self.root / 'repaired', **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.requests, 2)
        self.assertEqual((cache / CHECKSUM).read_bytes(), PAYLOAD)
        self.assert_clean()


if __name__ == '__main__':
    unittest.main()
