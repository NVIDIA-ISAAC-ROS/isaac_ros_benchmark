# Benchmark asset installation

Benchmark assets are split into one ROS package per model or dataset under
`benchmark_asset_packages`. Each benchmark package declares normal `<depend>`
entries for only the asset packages it needs. This follows the same pattern as
the Isaac ROS model-install packages and makes the assets available to both
source builds and Debian packaging.

Each asset package contains an `asset.json` manifest and a small install script.
The manifest is the source of truth for URLs, checksums, and output paths. Its
CMake target uses `install_isaac_ros_asset()` from `isaac_ros_common`. The
lightweight `isaac_ros_benchmark_asset_utils` package installs ordinary
manifest files directly and runs small Python recipes for extraction and model generation.

Assets are installed under:

```text
$ISAAC_ROS_WS/src/ros2_benchmark/assets
```

A normal dependency build installs only the selected benchmark's assets:

```bash
colcon build --packages-up-to isaac_ros_foundationpose_benchmark
```

Set `ISAAC_ROS_SKIP_ASSET_INSTALL` to suppress downloads and generation during
a build. Because skipped outputs are not created, a later build without the
variable attempts installation again.

```bash
ISAAC_ROS_SKIP_ASSET_INSTALL=1 colcon build
```

## Catalog and lock

The generated catalog and benchmark lock support benchmark discovery. They are
not used to install assets. Generation has two inputs:

- each discovered `*_benchmark/scripts/*.py` file's `Required:` docstring,
  which lists its `assets/...` dependencies;
- each benchmark asset install package's `asset.json` manifest.

`benchmark_asset_catalog.lock.json` aggregates the package manifests, and
`benchmarks.lock.json` maps each benchmark script filename to its package and
logical assets. Do not edit either lock directly.

A directly downloaded asset manifest records each installed path, URL, and
hexadecimal SHA-256 checksum:

```json
{
  "name": "r2b_storage",
  "files": [
    {
      "path": "datasets/r2b_dataset/r2b_storage/metadata.yaml",
      "sha256": "f35091aca7f53735ea243545fea143d7884afd866ad4ba13fd1e7bf347b2e56a",
      "url": "https://example.test/metadata.yaml"
    }
  ]
}
```

Assets that extract archives or generate models declare named `sources` and
`outputs`. Their shell entrypoints select a sibling Python recipe with
`isaac_ros_benchmark_install_asset.py --recipe`. Recipes implement `prepare(context)`
and may declare `cache_inputs()` for exporter files and tool versions.

The utility owns source/installed manifest lookup, skip/print modes, checksum-verified
sources, temporary preparation, nonempty output validation, per-file atomic replacement,
and the success marker. It serializes preparation for each asset and fingerprints
file contents, not installation paths. An interrupted multi-file installation leaves
no success marker and is retried. Keep recipe files in both CMake installation and
Bazel `scripts`, and declare them in the asset CMake target's `DEPENDS`.

Small packaged files use `local_path` instead of `url`, relative to the directory
containing `asset.json`. They retain the same output path and SHA-256 validation.
Include these files beside the manifest in both CMake installation and Bazel
`share_srcs` so source and Debian installations use the same contents.

## Generate the lock

From the repository root, regenerate the lock after changing benchmark asset
requirements or an asset manifest:

```bash
python3 ros_ws/src/isaac_ros_benchmark/benchmarks/isaac_ros_benchmark_assets_install/asset_scripts/generate_benchmark_lock.py
```

CI can verify that the committed lock is current without modifying it:

```bash
python3 ros_ws/src/isaac_ros_benchmark/benchmarks/isaac_ros_benchmark_assets_install/asset_scripts/generate_benchmark_lock.py --check
```

Generation fails when a manifest is invalid, a discovered benchmark script has
no asset paths, script filenames are not unique, a path cannot be mapped to
exactly one logical asset, or a manifest asset is unused.

## Run an asset installer

Each package exposes its own installer:

```bash
ros2 run isaac_ros_benchmark_r2b_storage_install install_r2b_storage.sh
```

`--print-install-paths` derives expected outputs from the package manifest
without installing them. The standard `install_isaac_ros_asset()` CMake helper
uses this mode to declare its outputs. Downloads are SHA-256 verified and moved
into place atomically.

## SAM model preparation

The SAM installer downloads the public Meta ViT-B checkpoint and a pinned upstream
SAM source archive, then invokes Isaac ROS's existing `torch_to_onnx.py` exporter.
It generates the full FP32 model (image encoder and prompt/mask decoder) with
opset 17. MobileSAM uses its existing checksum-pinned public ONNX test asset.
The small Triton configuration is bundled from the public
`isaac_ros_segment_anything_assets:4.0.0` quickstart.

Generated SAM and SAM2 ONNX files are cached. Changes to the manifest, recipe, utility, installed
exporter, or Torch/TorchVision/ONNX versions invalidate that cache on installer
invocation. Failed exports preserve the previous ONNX and do not mark it current.
The pinned upstream Python source is used only during export and does not change
global Python packages. The checkpoint and source archive are also cached under
`$ISAAC_ROS_WS/isaac_ros_assets/<manifest-name>`.

## Downloads and a shared cache

Downloads retry transient failures, including HTTP 429 responses, and respect
`Retry-After`. Each transfer has a 20-second connection timeout and stops after
60 seconds below 1 KiB/s. The complete download and its retries are bounded by
`ISAAC_ROS_BENCHMARK_DOWNLOAD_TIMEOUT_SECONDS` (default: 900 seconds). An invalid
checksum or exhausted retry budget fails installation without replacing a valid
previous asset.

Set `ISAAC_ROS_BENCHMARK_CACHE_DIR` to reuse downloaded bytes across workspaces.
The cache uses SHA-256 keys, verifies entries before reuse, and serializes writers
for each key. Generated ONNX models and TensorRT engines remain in their own
workspace; they are not shared through this download cache.

The benchmark image sets the cache directory to `/var/cache/isaac_ros_benchmark`.
Attach a persistent Docker volume at that path when creating the container:

```bash
docker run --mount type=volume,src=isaac-ros-benchmark-downloads,dst=/var/cache/isaac_ros_benchmark ...
```

Without a persistent mount, downloads are still reused within the container, but
the cache is lost when the container is removed. For source builds, for example:

```bash
export ISAAC_ROS_BENCHMARK_CACHE_DIR="$HOME/.cache/isaac_ros_benchmark"
colcon build --packages-up-to isaac_ros_foundationpose_benchmark
```

## Decoder recording

The H.264 decoder benchmark uses the public
`isaac_ros_h264_decoder_assets:4.0.0` quickstart recording and its
`left/image_compressed` topic. It contains 1920x1200 frames. This replaces the
internal recording previously used by this benchmark; throughput measured with
the two recordings should not be treated as a direct application regression.
