# RM2027 视觉接入与离线回放

[回到首页](../README.md) · [打开 Blender 工程](../scenes/README.md) · [编译接口](BUILD.md) · [配置无界面渲染](BLENDER.md) · [几何与尺度](GEOMETRY.md) · [仿真方法来源](REFERENCES.md)

这一目录把同一份 12 类四角检测结果送入 T-DT Radar 的装甲接口和中南大学 FYT2024 的 `Armor` 结构。两边使用相同的原始像素和四角，可以逐板对照。范围是**离线视觉检测、平面姿态估计、测距与回放**。未启动两套完整的 ROS 2 系统，未连接串口或控制器。日志中的 `fire_command: null` 表示未记录指令。

## 用示例图检查两个接口

先完成[首页的单图示例](../README.md#第一次运行)，再按 [BUILD.md](BUILD.md) 第 1 至 4 节在 Bash 中编译。第 5 节的 TensorRT 头文件可选。保留构建时的 `PY`、`RM27_LIBRARY`、`RM27_MODEL`、`RM27_CUDA`、`RM27_VEHICLE` 和动态库搜索路径。从仓库根目录执行。

```bash
"$PY" - <<'PY'
import os
import cv2
from integration.native import Bridge
from sim.bench_path import BENCH_PITCH, scene_at

image = cv2.imread("outputs/demo/frame_0001.png")
if image is None or image.shape != (1080, 1920, 3):
    raise ValueError("Use frame 1 from the original scene 01 at 1920 x 1080")
focal = scene_at(0, 0).focal_px
with Bridge(os.environ["RM27_LIBRARY"], os.environ["RM27_MODEL"],
            cuda=os.environ["RM27_CUDA"] == "1") as bridge:
    row = bridge.observe(image, cars=[])
    print("boards", len(row["predictions"]))
    for tdt, fyt in zip(row["tdt"], row["fyt"], strict=True):
        print("T-DT", tdt["cls"], tdt["points"])
        print("FYT", fyt["number"], fyt["landmarks"])
        view = bridge.panel_options(fyt["landmarks"], focal, BENCH_PITCH)
        if view is not None:
            print("single-frame estimate (m)", round(view["range_m"], 3))
PY
```

该例可直接使用自带的装甲模型，不要求先运行整车模型。`scene_at(0, 0)` 只对应未改动的第 1 段第 1 帧。换相机、分辨率或裁剪区域后要重新给出内参。单帧例子仅展示重投影误差较小的一组解。要结合时间和安装方向处理平面双解，请走下方的完整回放。

## 框架中改了什么

| 接口 | 保留的上游约定 | 2027 点阵板的处理 |
| --- | --- | --- |
| [T-DT Radar 检测](https://github.com/T-DT-Algorithm-2026/T-DT_Radar/blob/0bc3e37a6c62edcf4852363e55874bceacca22aa/src/tdt_vision/detect/src/detect.cpp#L245-L369) | `Infer<yolo::BoxArray>`、装甲外接框、`class_label=0`，红 2、蓝 0 | [适配器](include/rm27/tdt.hpp) 将 8 个坐标存入 `points`，12 类 ID 单列为 `cls`。全图检测后关联整车框，未关联时 `vehicle_id=-1`，仍保留板面 |
| [FYT2024 Armor](https://github.com/CSU-FYT-Vision/FYT2024_vision/blob/dae7547a37eaa9f51a663f277bbc6d0668b3c074/rm_auto_aim/armor_detector/include/armor_detector/types.hpp#L58-L158) | `Light`、`Armor`、`landmarks()`，7 号映射为 `sentry` | [四角转换](include/rm27/fyt.hpp) 生成两侧中心线。六个点中只用索引 `2,3,5,0` 还原 TL、TR、BR、BL。`SMALL` 仅兼容枚举，尺寸单独给出 |
| [FYT PnP](https://github.com/CSU-FYT-Vision/FYT2024_vision/blob/dae7547a37eaa9f51a663f277bbc6d0668b3c074/rm_utils/include/rm_utils/math/pnp_solver.hpp#L26-L55) | 平面 IPPE、重投影误差和候选姿态 | [板面求解](src/board_view.hpp) 使用 17 × 15 个灯珠间隔，不把两个构造中点当作独立测量。板面坐标向右为 +X，向下为 +Y，外法向为 −Z |

- `Bridge.observe(image, cars)` 走 2027 流程，`cars` 是图像像素坐标下的 `[x1, y1, x2, y2]` 列表。直接调用 `bridge(image)` 保留原始对照。传给 `tdt_radar::Image` 的 BGR 像素必须行连续，裁剪 ROI 时先 `clone()` 或直接用 `detect(cv::Mat)`。外部 CUDA stream 暂不支持。
- [低分复核](include/rm27/recheck.hpp) 仅在 1920 × 1080 输入且初始分数低于 0.65 时重读 960 × 540 区域。新类别须同阵营、得分至少 0.50、提升至少 0.10，四角平均偏移不超过短边的 16%。采纳时只更新类别和分数，保留板数与四角。
- FYT 透视展开为 98 × 88，再用 Otsu 二值化。`board_2027` 里的点阵对照只供检查。旧版双灯条裁剪与数字分类过滤不参与这条路径。
- [选解程序](board2027.py) 对重投影误差差值不超过 0.35 px 的候选，考虑安装角、相机上方向和相邻观测。缺少上方向时可从最近 0.5 秒内的车板估计。窄侧板另查连续性和安装方向。`chosen_by` 记录每次选择的原因。输出角度是相机与板面的相对姿态。
- 在已有 1,920 帧实拍回放中，两种结构各保留 2,854 个板面观测。如强制要求落入整车框，会筛掉其中 2,584 个。因此整车归属只作诊断。这是对现有预测的统计，不能替代逐板真值。

## 复现仿真评测

**只想试用工程和检测器时，可跳过本节。** [scenes/](../scenes/README.md) 中的工程已经包含动画。这里从[场景定义](../sim/bench_path.py)重新采集 16 位线性图和对应的三维真值。分享版 F12 得到的 8 位图不能直接送进 `prepare`。

### 1. 在 RTX 6000D 上采集

使用 [BLENDER.md](BLENDER.md) 中独立的 Python 3.13 + bpy 5.2.6 LTS 环境。采集程序会核对 6000D 设备。下列命令使用独立子 shell，退出后可继续使用编译阶段的 Python 3.12 环境。

```bash
(
  set -e
  source .rm27-build/sim_env/activate_bpy.sh
  python -m sim.bench --out outputs/smoke_raw --device OPTIX --sections 1 --frames 0 --samples 16 --save-blend
)
```

先确认 `outputs/smoke_raw/01/` 中有 `scene.blend`、`0000.png` 和 `0000.json`。`--sections` 从 1 开始，`--frames` 从 0 开始，Blender 时间轴帧号等于文件编号加 1。完整评测另用新目录。

```bash
(
  set -e
  source .rm27-build/sim_env/activate_bpy.sh
  python -m sim.bench --out outputs/full_raw --device OPTIX --samples 16 --save-blend
)
```

每段 120 帧，共 16 段。若中断，确认场景代码、采样、降噪和设备配置都未改变后，可在同一条命令末尾增加 `--resume`。有单边缺失的图像或 JSON 时应先检查失败原因，再换新目录重采。修改轨迹、机位或灯板几何后必须重新投影真值。

### 2. 生成相机图像，再分别推理

回到 [BUILD.md](BUILD.md) 的推理环境，以下命令与其第 7 节等效，任选一处执行。`RM27_VEHICLE` 指向从 T-DT 取得并校验过的 `RM2025.onnx`，`RM27_MODEL` 指向本仓库 `model/armor.onnx`。每次运行请选择全新的输出目录。

```bash
STREAM="$PWD/outputs/sensor"
BACKEND=--no-cuda
if test "$RM27_CUDA" = 1; then BACKEND=--cuda; fi
"$PY" -m integration.capture --stream "$STREAM" "$BACKEND" prepare --raw outputs/full_raw
"$PY" -m integration.capture --stream "$STREAM" "$BACKEND" cars --vehicle "$RM27_VEHICLE"
"$PY" -m integration.capture --stream "$STREAM" "$BACKEND" detect --lib "$RM27_LIBRARY" --model "$RM27_MODEL" --out "$STREAM/observations.jsonl"
```

若只做单帧检查，换一个 `STREAM`，把第一条 `prepare` 子命令的参数改为 `--raw outputs/smoke_raw --partial`。单帧可检查 `observations.jsonl`，后续全量评分和录像均要求完整的 1,920 帧。

| 输出 | 用途 |
| --- | --- |
| `frames/*.jpg`、`sensor.jsonl` | 固定曝光、光学模糊与 JPEG 编码，记录相机元数据和像素摘要 |
| `cars.jsonl` | 整车模型的图像框、时间和模型校验值 |
| `observations.jsonl` | 装甲预测、两套接口结果、选解依据与姿态。检测阶段不读物体真值 |
| `truth.jsonl` | 每块板的投影、位置、法向、距离与 49 条可见性射线的统计，供评分阶段读取 |

### 3. 无界面评分

```bash
"$PY" -m integration.bench_replay --stream "$STREAM" --metrics-only --out outputs/metrics.json
```

该命令检查时间、图像摘要、几何、两套接口和选解，再写出整体与逐类结果。可在 Linux 上运行，无需显示器、视频编码器或原始实拍录像。参考输出见 [benchmark.json](benchmark.json)。它不检查视频编码或渲染设备。不同驱动和渲染设备可能造成数值差异。

### 4. 可选的 macOS 调试录像

将整个 `sensor` 目录复制到 Mac，保留 `frames/` 和四份 JSONL。使用含 AVFoundation 的 OpenCV、`freetype-py==2.5.1` 和 `ffprobe`（Homebrew 的 `ffmpeg` 包提供）。默认字体为系统的 STHeiti 和 SFNS，可通过 `RM27_CJK`、`RM27_LATIN` 指定字体文件。以下命令只读取推理结果，回放端无需重新推理。

```bash
STREAM="$PWD/outputs/sensor"
python -m pip install freetype-py==2.5.1
python -m integration.bench_replay --stream "$STREAM" --out outputs/sim-check/demo.mp4
python -m integration.bench_replay --stream "$STREAM" --out outputs/sim-check/demo.mp4 --audit-only
```

首次录制同时生成 `demo.jsonl`、各段检查图和 `demo.audit.json`。第二条回放命令仅复核已有录像。默认审计要求两个检测器使用 CUDA，若在 CPU 上检测，两条命令都加 `--allow-cpu-detection`。视频审计仍会核对原始采集是否使用 6000D、Cycles 与线性 16 位图，并逐帧检查时间戳。

## 逐类结果

以下是 16 段仿真的一次完整运行。每个板面每帧计一次。9,840 个板位中，5,133 个背面、451 个掠视、643 个遮挡，剩下 3,613 个进入评估。需四角完整入画，法向和指向相机的单位向量点积至少 0.30，49 条射线至少 40 条可见。[匹配程序](bench_metrics.py) 按多边形 IoU ≥ 0.5 一对一分配，先最大化配对数，再最大化重叠，最后检查类别。

| 类别 | 检对 / 可评 | 未匹配预测 | 距离绝对误差 P95（cm） | 法向误差 P95（°） |
| --- | ---: | ---: | ---: | ---: |
| 红 1 | 317 / 371 | 6 | 7.46 | 8.71 |
| 红 3 | 426 / 551 | 22 | 4.26 | 2.93 |
| 红 4 | 338 / 374 | 118 | 7.46 | 4.88 |
| 红 7 | 283 / 353 | 1 | 5.62 | 3.54 |
| 蓝 1 | 364 / 381 | 2 | 5.11 | 3.56 |
| 蓝 3 | 177 / 201 | 0 | 3.06 | 2.88 |
| 蓝 4 | 257 / 357 | 203 | 7.37 | 3.89 |
| 蓝 7 | 323 / 374 | 3 | 16.91 | 6.11 |
| 红方基地 | 136 / 136 | 25 | 17.96 | 11.33 |
| 红方前哨站 | 134 / 137 | 1 | 5.57 | 3.00 |
| 蓝方基地 | 240 / 240 | 1 | 4.10 | 0.88 |
| 蓝方前哨站 | 128 / 138 | 0 | 7.46 | 2.82 |
| **合计** | **3,123 / 3,613** | **382** | **6.95** | **4.26** |

- 总计 3,505 个预测。3,123 个匹配中未出现错类，另外漏了 490 个可评目标。382 个未匹配预测中有 78 个与被排除的板面重叠。红 4 和蓝 4 的未匹配预测最多，同色车身结构会干扰识别。
- 距离取相机光心到发光框中心的欧氏距离。仅统计配对成功的板面，距离误差中位数为 2.36 cm，法向误差中位数为 0.76°。红方前哨站有 3 次法向误差超过 30°，最大约 146°，查看 P95 时应同时关注这些异常。
- 仿真使用已知相机内参和竖直方向。发光框按 110.5 × 97.5 mm 建模，点距 6.5 mm 来自手册图像估计。[几何说明](GEOMETRY.md) 解释了它与训练数据旧版 6 mm 假设的区别。

## 有原始数据时复核实拍

以下流程针对原始素材的 `sources.csv`、目录结构和固定录像编号。普通用户自己的视频可直接按[首页](../README.md#第一次运行)使用 `train_quad.predict`。原实拍复核需在 macOS 上使用上述录像环境，并完成 C++ 构建。请将 `DATA`、`VIDEOS` 替换为实际目录。

```bash
DATA=/path/to/RM2027_Armor10K
VIDEOS=/path/to/original-videos
DEST="$PWD/outputs/real-check"
mkdir -p "$DEST"
"$PY" -m integration.scale --data "$DATA" --out "$DEST/scale.json"
"$PY" -m integration.source --vehicle "$RM27_VEHICLE" --data "$DATA" --videos "$VIDEOS" --out "$DEST/vehicles.jsonl"
"$PY" -m integration.real2027 --data "$DATA" --videos "$VIDEOS" --split test run --lib "$RM27_LIBRARY" --scale "$DEST/scale.json" --vehicles "$DEST/vehicles.jsonl" --out "$DEST/test.jsonl"
"$PY" -m integration.real2027 --data "$DATA" --videos "$VIDEOS" --split test record --log "$DEST/test.jsonl" --out "$DEST/render/demo.mp4"
"$PY" -m integration.audit --mp4 "$DEST/render/demo.mp4" --data "$DATA" --videos "$VIDEOS"
```

另行跑验证录像、对比选解，或复核 1,320 张静态测试图。`--stream` 仅在已有仿真结果时添加。

```bash
"$PY" -m integration.real2027 --data "$DATA" --videos "$VIDEOS" --split val run --lib "$RM27_LIBRARY" --scale "$DEST/scale.json" --out "$DEST/val.jsonl"
"$PY" -m integration.compare --data "$DATA" --test "$DEST/test.jsonl" --val "$DEST/val.jsonl" --scale "$DEST/scale.json" --out "$DEST/analysis.json"
"$PY" -m integration.holdout --lib "$RM27_LIBRARY" --model "$RM27_MODEL" --data "$DATA" --out "$DEST/holdout"
```

`scale` 仅从训练集的 5,120 份实拍标签估计尺度。测试和验证中的标称 2 米组分别得到约 2.423 米和 2.642 米的估距中位数。文件名仅提供分组信息，没有逐帧测量。实拍回放与同组静态留出图来自相同录像，适合检查回归和相邻帧稳定性。实车距离、法向精度及跨场地效果仍需独立标定与测试。
