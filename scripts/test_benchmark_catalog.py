# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check benchmark exclusions without ROS, results, or a GPU."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_catalog import default_catalog, select_benchmarks


class CatalogTest(unittest.TestCase):
    """Validate the committed catalog and exercise selection with synthetic data."""

    def test_catalog_validates(self):
        path = default_catalog()
        data = json.loads(path.read_text())
        for platform in data['platforms']:
            with self.subTest(platform=platform):
                select_benchmarks(path, platform)

    def test_validation_and_new_benchmarks(self):
        data = {'benchmarks': ['first', 'new'], 'platforms': {'board': 'Test board'},
                'exclusions': {'board': {'first': 'Hardware limit'}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            path.write_text(json.dumps(data))
            self.assertEqual(select_benchmarks(path, 'board'), ['new'])
            with self.assertRaisesRegex(ValueError, 'Unknown platform'):
                select_benchmarks(path, 'typo')
            cases = [
                {'benchmarks': ['first', 'first']},
                {'benchmarks': ['first.py']},
                {'benchmarks': ['first', {}]},
                {'platforms': {}},
                {'exclusions': {'typo': {'first': 'Reason'}}},
                {'exclusions': {'board': {'typo': 'Reason'}}},
                {'exclusions': {'board': {'first': ''}}},
                {'exclusions': {'board': {'first': 'Reason', 'new': 'Reason'}}},
                {'unexpected_field': {}},
            ]
            for changes in cases:
                with self.subTest(changes=changes):
                    invalid = copy.deepcopy(data)
                    invalid.update(changes)
                    path.write_text(json.dumps(invalid))
                    with self.assertRaises(ValueError):
                        select_benchmarks(path, 'board')
            path.write_text('{"exclusions": {}, "exclusions": {}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate catalog key'):
                select_benchmarks(path, 'board')


if __name__ == '__main__':
    unittest.main()
