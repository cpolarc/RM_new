# 在 macOS 和 Linux 构建 RM27 视觉接口

从项目根目录打开 **Bash**，按顺序完成公共准备、一个平台的依赖配置和构建测试。下面用 `.rm27-build/` 保存依赖和构建目录。首次取材需联网，已有相同版本文件时可以直接指定对应目录。无需编译 ROS 2 工作区。

| 环境 | 已验证的组合 | 验证范围 |
| --- | --- | --- |
| macOS arm64 | Apple Clang 21、CMake 4.4.5、OpenCV 5.0.0、ONNX Runtime 1.32.0 CPU | portable 与完整上游头两种构建均通过 7/7 项 CTest，含 12 张发布样例 |
| Linux x86_64，RTX 6000D | GCC 11.4、CMake 3.22.1、OpenCV 4.5.4、ONNX Runtime GPU 1.26.0、CUDA 12.8、cuDNN 9 | portable 重新构建后通过 6/6 项 CTest，未带 12 张发布样例 |

两端均用 C++17、Eigen 5.0.1、Sophus 1.22.10、nlohmann/json 3.12.0。构建最低要求为 CMake 3.20。表中记录的是对应构建的结果。升级代码后请重新编译并运行下方测试，尤其是 Python 包装层新增 C 接口时。

**CUDA 验证范围**　表中的 CTest 使用 CPU。较早的 Linux portable 构建另做过一次 CUDA 空白帧验证，CUPTI 在预热后一次调用中记录到 429 次内核启动。最近的 6 项复测未重复这次 CUDA 检查。

## 1. 固定上游版本并校验两个模型

准备 Git、curl、tar、CMake、Python 3.12 和支持 C++17 的编译器。以下命令从空的依赖目录开始，使用独立虚拟环境，避免混装 CPU 与 GPU 两种 ONNX Runtime。上游源码固定到 [T-DT_Radar 的推理接口](https://github.com/T-DT-Algorithm-2026/T-DT_Radar/tree/0bc3e37a6c62edcf4852363e55874bceacca22aa/src/tdt_vision/infer/include) 和 [FYT2024_vision 的视觉模块](https://github.com/CSU-FYT-Vision/FYT2024_vision/tree/dae7547a37eaa9f51a663f277bbc6d0668b3c074)。

```bash
set -euo pipefail
ROOT="$PWD"
D="$ROOT/.rm27-build"
mkdir -p "$D"
python3.12 -m venv "$D/venv"
PY="$D/venv/bin/python"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
ORT="$D/ort"
mkdir -p "$ORT/include" "$ORT/lib" "$D/json/nlohmann"
check_sha() {
  "$PY" - "$1" "$2" <<'PY'
import hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
actual = hashlib.sha256(p.read_bytes()).hexdigest()
if actual != sys.argv[2]:
    raise SystemExit(f"{p} SHA-256 mismatch: {actual}")
print(p.name, actual)
PY
}
TDT_PIN=0bc3e37a6c62edcf4852363e55874bceacca22aa
FYT_PIN=dae7547a37eaa9f51a663f277bbc6d0668b3c074
git clone --filter=blob:none --no-checkout https://github.com/T-DT-Algorithm-2026/T-DT_Radar.git "$D/tdt"
git -C "$D/tdt" sparse-checkout set --cone src/tdt_vision/infer/include model/ONNX
git -C "$D/tdt" -c core.autocrlf=false checkout --detach "$TDT_PIN"
test "$(git -C "$D/tdt" rev-parse HEAD)" = "$TDT_PIN"
git clone --filter=blob:none --no-checkout https://github.com/CSU-FYT-Vision/FYT2024_vision.git "$D/fyt"
git -C "$D/fyt" sparse-checkout set --cone rm_auto_aim/armor_detector/include rm_utils/include rm_utils/src/math
git -C "$D/fyt" -c core.autocrlf=false checkout --detach "$FYT_PIN"
test "$(git -C "$D/fyt" rev-parse HEAD)" = "$FYT_PIN"

export RM27_MODEL="$ROOT/model/armor.onnx"
export RM27_VEHICLE="$D/tdt/model/ONNX/RM2025.onnx"
check_sha "$RM27_MODEL" 399681fa53f632e35be90351789bacff759c769efe963bc8d03382be36d246cc
check_sha "$RM27_VEHICLE" e3e4a42c035f76f243406de4f94035478fb6af4f4dffcba4383c8347fae17ecb
```

- [本项目的装甲板模型](../model/release.json)接收 `uint8[1,1080,1920,3]` BGR 图像，输出 `float[1,8,20]`。每行前 8 个数为左上、右上、右下、左下四角的像素坐标，随后是 12 个类别分数。
- [T-DT 的 RM2025.onnx](https://github.com/T-DT-Algorithm-2026/T-DT_Radar/blob/0bc3e37a6c62edcf4852363e55874bceacca22aa/model/ONNX/RM2025.onnx)仅供整车检测。`integration/vehicle.py` 会再次检查摘要。C++ 桥与 CTest 使用 `armor.onnx`。第 7 节用独立进程分别运行整车和装甲板检测。
- [CMakeLists.txt](CMakeLists.txt) 逐文件校验 T-DT 的 `BaseInfer.hpp`、`yolos.hpp` 以及 FYT 的 `types.hpp`、`assert.hpp`、`common.hpp`、`pnp_solver.hpp`、`pnp_solver.cpp`。保留两个仓库的目录层次和许可证，尤其是 portable 模式需要的 T-DT 根目录 `LICENSE`。若校验失败，先检查提交号、行尾转换和工作树修改。

## 2. 准备通用 C++ 依赖

已有 Eigen 5.0.1 时，可以跳过 Eigen 下载与安装，将 `EIGEN_CMAKE` 指向包含 `Eigen3Config.cmake` 的目录。Sophus 只需解包，`SOPHUS_ROOT` 指向 `sophus/` 的上一级。项目已启用 `SOPHUS_USE_BASIC_LOGGING`。

```bash
curl -fLsS https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz -o "$D/eigen.tar.gz"
check_sha "$D/eigen.tar.gz" e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
tar -xzf "$D/eigen.tar.gz" -C "$D"
cmake -S "$D/eigen-5.0.1" -B "$D/eigen-build" -DCMAKE_INSTALL_PREFIX="$D/eigen" \
  -DBUILD_TESTING=OFF -DEIGEN_BUILD_BLAS=OFF -DEIGEN_BUILD_LAPACK=OFF
cmake --install "$D/eigen-build"
EIGEN_CMAKE="$D/eigen/share/eigen3/cmake"
test -f "$EIGEN_CMAKE/Eigen3Config.cmake"

curl -fLsS https://github.com/strasdat/Sophus/archive/refs/tags/1.22.10.tar.gz -o "$D/sophus.tar.gz"
check_sha "$D/sophus.tar.gz" eb1da440e6250c5efc7637a0611a5b8888875ce6ac22bf7ff6b6769bbc958082
tar -xzf "$D/sophus.tar.gz" -C "$D"
SOPHUS_ROOT="$D/Sophus-1.22.10"
test -f "$SOPHUS_ROOT/sophus/so3.hpp"
curl -fLsS https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp \
  -o "$D/json/nlohmann/json.hpp"
check_sha "$D/json/nlohmann/json.hpp" aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63
```

## 3. 选择平台

Python 的 `opencv-python-headless` 提供 `cv2`，CMake 仍需系统的 OpenCV 开发包。`integration.capture prepare` 会使用 JPEG 4:4:4 采样标志，后续文字叠加使用 `freetype-py`。macOS 本地检查使用 NumPy 2.6.0、opencv-python-headless 5.1.0.95 和 freetype-py 2.5.1。

### A. macOS arm64，CPU

安装 Xcode Command Line Tools 和 Homebrew 的 OpenCV 5、CMake。若已有匹配的 OpenCV，可直接指定包含 `OpenCVConfig.cmake` 的 `CV_CMAKE` 目录。使用与 wheel 同版本的 [Microsoft C++ 头文件](https://github.com/microsoft/onnxruntime/tree/v1.32.0/include/onnxruntime/core/session)。

```bash
CV_CMAKE="$(brew --prefix opencv)/lib/cmake/opencv5"
test -f "$CV_CMAKE/OpenCVConfig.cmake"
"$PY" -m pip install onnxruntime==1.32.0 numpy==2.6.0 opencv-python-headless==5.1.0.95 freetype-py==2.5.1
CAPI="$SITE/onnxruntime/capi"
test -f "$CAPI/libonnxruntime.1.32.0.dylib"
for name in c_api cxx_api cxx_inline ep_c_api error_code float16; do
  file="onnxruntime_${name}.h"
  curl -fLsS "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session/$file" \
    -o "$ORT/include/$file"
done
ln -sfn "$CAPI/libonnxruntime.1.32.0.dylib" "$ORT/lib/libonnxruntime.1.32.0.dylib"
ln -sfn libonnxruntime.1.32.0.dylib "$ORT/lib/libonnxruntime.1.dylib"
ln -sfn libonnxruntime.1.dylib "$ORT/lib/libonnxruntime.dylib"
OS_ARGS=(-DCMAKE_OSX_ARCHITECTURES=arm64 "-DCMAKE_OSX_DEPLOYMENT_TARGET=$(sw_vers -productVersion | cut -d. -f1,2)")
EXT=dylib
export RM27_CUDA=0
```

### B. Linux x86_64，CUDA

准备可用的 NVIDIA 驱动、OpenCV 4 开发包（Ubuntu 的 `libopencv-dev`）和 pkg-config。实测环境使用 PyTorch 2.8.0 配套的 CUDA 12.8 与 cuDNN 9 动态库。已有匹配 CUDA 库可跳过安装 PyTorch。下方只从 [Microsoft 发布包](https://github.com/microsoft/onnxruntime/releases/tag/v1.26.0)提取头文件，运行库和 CUDA 执行提供程序均来自同一份 GPU wheel。

```bash
CV_CMAKE="$(pkg-config --variable=libdir opencv4)/cmake/opencv4"
test -f "$CV_CMAKE/OpenCVConfig.cmake"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
"$PY" -m pip install onnxruntime-gpu==1.26.0 numpy 'opencv-python-headless>=4.9' freetype-py==2.5.1
curl -fLsS https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-x64-1.26.0.tgz \
  -o "$D/ort.tgz"
check_sha "$D/ort.tgz" 1254da24fb389cf39dc0ff3451ab48301740ffbfcbaf646849df92f80ee92c57
tar -xzf "$D/ort.tgz" -C "$ORT" --strip-components=1 onnxruntime-linux-x64-1.26.0/include
CAPI="$SITE/onnxruntime/capi"
test -f "$CAPI/libonnxruntime.so.1.26.0"
for file in libonnxruntime.so libonnxruntime.so.1; do
  ln -sfn "$CAPI/libonnxruntime.so.1.26.0" "$ORT/lib/$file"
done
for file in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so; do
  test -f "$CAPI/$file"
  ln -sfn "$CAPI/$file" "$ORT/lib/$file"
done
libs="$ORT/lib:$CAPI"
for lib in "$SITE"/nvidia/*/lib "$SITE/torch/lib"; do
  if test -d "$lib"; then libs="$libs:$lib"; fi
done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_CACHE_PATH="$D/cuda-cache"
mkdir -p "$CUDA_CACHE_PATH"
ldd "$CAPI/libonnxruntime_providers_cuda.so"
OS_ARGS=(-DCMAKE_BUILD_RPATH="$ORT/lib")
EXT=so
export RM27_CUDA=1
```

如果 `ldd` 出现 `not found`，先补齐对应库。重新打开终端也要恢复 `LD_LIBRARY_PATH`，再启动 Python。首次运行可能触发 CUDA 即时编译，保留缓存并将预热与稳态计时分开。

## 4. 构建 portable 并运行 CTest

默认使用上游的 `tdt_radar::Infer`，从经校验的 `yolos.hpp` 提取原始 `yolo::Box` 和 `BoxArray` 声明到构建目录。FYT 直接使用原始头和 PnP 源文件。两种平台都可以走这个路径。

完整测试需要发布包 `RM2027_Armor11/examples/` 中的 12 张小写扩展名 `.jpg`。这组图片未随 Git 源码提交。若已另行解包，请在以下代码前设置 `RM27_EXAMPLES` 为对应的绝对路径。

```bash
EXAMPLES="${RM27_EXAMPLES:-$ROOT/outputs/RM2027_Armor11/examples}"
build_rm27() {
  local directory="$1"
  shift
  cmake -S "$ROOT/integration" -B "$directory" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DTDT_ROOT="$D/tdt" -DFYT_ROOT="$D/fyt" -DSOPHUS_ROOT="$SOPHUS_ROOT" \
    -DEigen3_DIR="$EIGEN_CMAKE" -DOpenCV_DIR="$CV_CMAKE" -DJSON_HEADERS="$D/json" \
    -DORT_ROOT="$ORT" -DORT_INCLUDE_DIR="$ORT/include" -DORT_LIBRARY="$ORT/lib/libonnxruntime.$EXT" \
    -DRM27_MODEL="$RM27_MODEL" -DRM27_EXAMPLES="$EXAMPLES" \
    "${OS_ARGS[@]}" "$@"
  cmake --build "$directory" --parallel 3
  ctest --test-dir "$directory" -N
  ctest --test-dir "$directory" --output-on-failure
  export RM27_LIBRARY="$directory/librm27_native.$EXT"
  test -f "$RM27_LIBRARY"
}
build_rm27 "$D/portable" -DRM27_TDT_WITH_TENSORRT=OFF
```

核对 `ctest -N` 的清单。常规 6 项为 `board_view`、`tdt_group`、`recheck`、`tdt`、`fyt`、`detector`。样例目录存在且有 12 张图时，额外注册 `both_interfaces_12_classes`，共 7 项。目录不存在时只跑 6 项，存在但图片数量不符时配置失败。第 7 项验证两套接口的检测数量、置信度和角点对应关系，不能作为独立类别精度评估。

## 5. 可选，直接编译完整 T-DT 头

`RM27_TDT_WITH_TENSORRT=ON` 使编译器直接包含上游 `yolos.hpp`、`logging.h` 和 `InferTool.hpp`。推理仍由 ONNX Runtime 执行。这里不构建 TensorRT 引擎，不需要启动 ROS 2 节点。

有现成开发包时，令 `TRT_HEADERS` 指向包含 `NvInfer.h` 的目录，`CUDA_HEADERS` 指向同时包含 `cuda_runtime.h` 和 `crt/host_config.h` 的目录。macOS arm64 的头文件验证使用 [TensorRT 10.8.0.43](https://github.com/NVIDIA/TensorRT/tree/64e56ab6cbe95c8220d80bc7ff10ccf61935759a/include) 和下方两个 NVIDIA wheel。仅取 C++ 头，不安装或执行 Linux 二进制。

```bash
TRT_HEADERS="$D/trt-headers"
CUDA_HEADERS="$D/cuda-headers"
mkdir -p "$TRT_HEADERS" "$CUDA_HEADERS/crt"
for header in NvInfer NvInferImpl NvInferLegacyDims NvInferPluginBase NvInferRuntime \
              NvInferRuntimeBase NvInferRuntimeCommon NvInferRuntimePlugin NvInferVersion; do
  curl -fLsS "https://raw.githubusercontent.com/NVIDIA/TensorRT/64e56ab6cbe95c8220d80bc7ff10ccf61935759a/include/$header.h" \
    -o "$TRT_HEADERS/$header.h"
done
"$PY" - "$CUDA_HEADERS" <<'PY'
import hashlib, io, json, pathlib, sys, urllib.request, zipfile
root = pathlib.Path(sys.argv[1])
for part, ver, sha in [
    ("runtime", "12.6.77", "6116fad3e049e04791c0256a9778c16237837c08b27ed8c8401e2e45de8d60cd"),
    ("nvcc", "12.6.85", "5d2edd5531b13e3daac8ffee9fc2b70a147e6088b2af2565924773d63d36d294"),
]:
    url = f"https://pypi.org/pypi/nvidia-cuda-{part}-cu12/{ver}/json"
    with urllib.request.urlopen(url) as response:
        items = json.load(response)["urls"]
    item = next(v for v in items if v["digests"]["sha256"] == sha)
    with urllib.request.urlopen(item["url"]) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit("CUDA wheel SHA-256 mismatch")
    names = ("builtin_types.h channel_descriptor.h cuda_device_runtime_api.h cuda_runtime.h "
             "cuda_runtime_api.h device_types.h driver_functions.h driver_types.h library_types.h "
             "surface_types.h texture_types.h vector_functions.h vector_functions.hpp vector_types.h"
             if part == "runtime" else "crt/host_config.h crt/host_defines.h")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in names.split():
            (root / name).write_bytes(archive.read(f"nvidia/cuda_{part}/include/{name}"))
PY
```

在独立构建目录运行相同的整套测试。

```bash
build_rm27 "$D/full" -DRM27_TDT_WITH_TENSORRT=ON \
  -DTRT_HEADERS="$TRT_HEADERS" -DCUDA_HEADERS="$CUDA_HEADERS"
```

## 6. 加载共享库并核对运行路径

CTest 的装甲板检测使用 CPU。以下检查沿用最近一次 `build_rm27` 导出的 `RM27_LIBRARY`，让 Linux 显式选择 CUDA。Python 和共享库需来自同一版源码。出现 `rm27_observe` 或 `rm27_panel_options` 符号缺失时，重新构建并确认当前加载的库路径。

```bash
"$PY" - <<'PY'
import os
from pathlib import Path
import numpy as np
from integration.native import Bridge

gpu = os.environ["RM27_CUDA"] == "1"
frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
with Bridge(os.environ["RM27_LIBRARY"], os.environ["RM27_MODEL"], threads=2, cuda=gpu) as bridge:
    bridge(frame)
    row = bridge(frame)
    if any(row[k] for k in ("predictions", "tdt", "fyt")):
        raise SystemExit("Unexpected detection on blank input")
    if gpu and "libonnxruntime_providers_cuda.so" not in Path("/proc/self/maps").read_text():
        raise SystemExit("CUDA execution provider was not loaded")
    print("Blank input passed", os.environ["RM27_LIBRARY"], "CUDA requested", gpu)
PY
```

空白帧检查覆盖共享库加载、会话初始化和输出格式。Linux 还检查 CUDA 提供程序已加载。需要核实内核执行时，单独使用 CUPTI 或 NVIDIA 分析器记录当前进程。这个检查不衡量实拍召回率、每帧延迟或完整赛事系统性能。

## 7. 检查并运行 `integration.capture`

在项目根目录执行，保留 `integration/`、`train_quad/`、`sim/`、`dataset_tools/led_templates.json` 和模型旁的 `model/release.json`。下面先检查 Python 依赖和命令行入口，不需要原始帧或 Blender。

```bash
"$PY" -c 'import cv2, freetype, numpy, onnxruntime; print(cv2.__version__, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444, onnxruntime.__version__)'
"$PY" -m integration.capture --help
```

已有仿真采集结果时，将 `RM27_RAW` 设为包含 `01/0000.png` 和同名 JSON 等成对文件的目录。选择一个新的输出目录，三个阶段按顺序执行。全局参数放在子命令之前，macOS 必须显式传 `--no-cuda`，否则程序默认请求 CUDA。

```bash
test -f "${RM27_RAW:?请将 RM27_RAW 设为采集目录}/01/0000.png"
STREAM="$(mktemp -d "$D/capture.XXXXXXXX")"
BACKEND=--no-cuda
if test "$RM27_CUDA" = 1; then BACKEND=--cuda; fi
CAPTURE=("$PY" -m integration.capture --stream "$STREAM" "$BACKEND")
"${CAPTURE[@]}" prepare --raw "$RM27_RAW"
"${CAPTURE[@]}" cars --vehicle "$RM27_VEHICLE"
"${CAPTURE[@]}" detect --lib "$RM27_LIBRARY" --model "$RM27_MODEL" --out "$STREAM/observations.jsonl"
```

`prepare` 校验帧序号、时间和哈希，再写入图像及索引。只有采集结果明确为子集时，才在该子命令末尾加 `--partial`。`cars` 写入 `cars.jsonl`，`detect` 核对输入帧与车辆缓存后写入 `observations.jsonl`。各阶段以独占方式新建输出文件。完整重跑时请重新创建 `STREAM` 并更新 `CAPTURE` 数组。
