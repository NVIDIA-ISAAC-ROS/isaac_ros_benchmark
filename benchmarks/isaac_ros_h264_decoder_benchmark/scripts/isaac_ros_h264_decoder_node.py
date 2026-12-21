# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Performance test for the Isaac ROS DecoderNode.

The graph consists of the following:
- Preprocessors:
    None
- Graph under Test:
    1. DecoderNode: decodes compressed images

Required:
- Packages:
    - isaac_ros_h264_decoder
- Datasets:
    - assets/datasets/h264_decoder_quickstart/quickstart.bag
"""

from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

from ros2_benchmark import Resolution
from ros2_benchmark import ROS2BenchmarkConfig, ROS2BenchmarkTest

IMAGE_RESOLUTION = Resolution(1920, 1200)
ROSBAG_PATH = 'datasets/h264_decoder_quickstart/quickstart.bag'


def launch_setup(container_prefix, container_sigterm_timeout):
    """Generate launch description for benchmarking Isaac ROS DecoderNodee."""
    decoder_node = ComposableNode(
        name='DecoderNode',
        namespace=TestIsaacROSDecoderNode.generate_namespace(),
        package='isaac_ros_h264_decoder',
        plugin='nvidia::isaac_ros::h264_decoder::DecoderNode',
        parameters=[{
                'input_width': IMAGE_RESOLUTION['width'],
                'input_height': IMAGE_RESOLUTION['height'],
        }])

    data_loader_node = ComposableNode(
        name='DataLoaderNode',
        namespace=TestIsaacROSDecoderNode.generate_namespace(),
        package='ros2_benchmark',
        plugin='ros2_benchmark::DataLoaderNode',
        remappings=[('left/image_compressed', 'buffer/compressed_image')]
    )

    playback_node = ComposableNode(
        name='PlaybackNode',
        namespace=TestIsaacROSDecoderNode.generate_namespace(),
        package='isaac_ros_benchmark',
        plugin='isaac_ros_benchmark::BufferPlaybackNode',
        parameters=[{
            'data_formats': ['sensor_msgs/msg/CompressedImage'],
        }],
        remappings=[('buffer/input0', 'buffer/compressed_image'),
                    ('input0', 'image_compressed')]
    )

    monitor_node = ComposableNode(
        name='MonitorNode',
        namespace=TestIsaacROSDecoderNode.generate_namespace(),
        package='isaac_ros_benchmark',
        plugin='isaac_ros_benchmark::BufferMonitorNode',
        parameters=[{
            'monitor_data_format': 'sensor_msgs/msg/Image',
        }],
        remappings=[
            ('output', 'image_uncompressed')],
    )

    composable_node_container = ComposableNodeContainer(
        name='container',
        namespace=TestIsaacROSDecoderNode.generate_namespace(),
        package='rclcpp_components',
        executable='component_container_mt',
        prefix=container_prefix,
        sigterm_timeout=container_sigterm_timeout,
        composable_node_descriptions=[
            data_loader_node,
            decoder_node,
            playback_node,
            monitor_node,
        ],
        output='screen',
        arguments=['--ros-args', '--log-level', 'warn'],
    )

    return [composable_node_container]


def generate_test_description():
    return TestIsaacROSDecoderNode.generate_test_description_with_nsys(launch_setup)


class TestIsaacROSDecoderNode(ROS2BenchmarkTest):
    """Performance test for the Isaac ROS DecoderNode."""

    # Custom configurations
    config = ROS2BenchmarkConfig(
        benchmark_name='Isaac ROS DecoderNode Benchmark',
        input_data_path=ROSBAG_PATH,
        # Upper and lower bounds of peak throughput search window
        publisher_upper_frequency=2000.0,
        publisher_lower_frequency=10.0,
        # The number of frames to be buffered
        playback_message_buffer_size=1,
        custom_report_info={'data_resolution': IMAGE_RESOLUTION}
    )

    def test_benchmark(self):
        self.run_benchmark()
