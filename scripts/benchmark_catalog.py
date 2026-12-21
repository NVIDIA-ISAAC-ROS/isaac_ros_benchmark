#!/usr/bin/env python3
# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""List runnable benchmark names or export a Perflab Task Architect filter."""

import argparse
import json
from pathlib import Path
import re


def unique_keys(pairs):
    """Reject duplicate JSON keys, which could silently erase exclusions."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate catalog key: {key}')
        result[key] = value
    return result


def validate_exclusions(names, platforms, exclusions):
    """Require known platforms and benchmarks with nonempty exclusion reasons."""
    if not isinstance(exclusions, dict) or exclusions.keys() - platforms.keys():
        raise ValueError('Exclusions must name known platforms')
    for board, rules in exclusions.items():
        if not isinstance(rules, dict) or rules.keys() - set(names):
            raise ValueError(f'Exclusions must name known benchmarks: {board}')
        if any(not isinstance(reason, str) or not reason.strip() for reason in rules.values()):
            raise ValueError(f'Exclusions require nonempty reasons: {board}')


def select_benchmarks(path, platform):
    """Validate the catalog and return launcher names allowed on this platform."""
    data = json.loads(Path(path).read_text(), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or set(data) != {'benchmarks', 'platforms', 'exclusions'}:
        raise ValueError('Expected benchmarks, platforms, and exclusions')
    names, platforms, exclusions = (data[key] for key in ('benchmarks', 'platforms', 'exclusions'))
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_]+', name)
                   for name in names) or len(names) != len(set(names))):
        raise ValueError('Expected unique benchmark launcher names without .py')
    if (not isinstance(platforms, dict) or not platforms
            or any(not isinstance(label, str) or not label.strip()
                   for label in platforms.values())):
        raise ValueError('Expected platform names and hardware labels')
    validate_exclusions(names, platforms, exclusions)
    if platform not in platforms:
        raise ValueError(f'Unknown platform: {platform}')
    selected = sorted(set(names) - exclusions.get(platform, {}).keys())
    if not selected:
        raise ValueError(f'No runnable benchmarks for platform: {platform}')
    return selected


def default_catalog():
    """Locate the source-tree or colcon-installed catalog without importing ROS."""
    script = Path(__file__).resolve()
    for path in (script.parents[1] / 'benchmark_catalog.json',
                 script.parents[2] / 'share/isaac_ros_benchmark/catalog/benchmark_catalog.json'):
        if path.is_file():
            return path
    raise ValueError('Cannot locate benchmark_catalog.json; pass --catalog explicitly')


def main():
    """Print the selection as JSON; Task Architect also accepts JSON as YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--platform', required=True)
    parser.add_argument('--format', choices=['json', 'task-architect'], default='json')
    args = parser.parse_args()
    try:
        names = select_benchmarks(args.catalog or default_catalog(), args.platform)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = names
    if args.format == 'task-architect':
        output = {'version': 3, 'constraints': {'input_test_name': names}}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
