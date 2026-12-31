# RM_new · RoboMaster 2027 装甲板四角检测

用一张图片或一段视频，得到每块装甲板的**阵营、号码或设施类别、置信度和四个有序角点**。项目包含训练代码、可直接推理的权重、16 个可编辑的 Blender 工程，以及 T-DT 和中南大学 FYT 的离线视觉接口。

| 想做什么 | 从哪里开始 | 需要什么 |
| --- | --- | --- |
| 直接看仿真、改模型或机位 | [16 个 Blender 工程](scenes/README.md) · [双车交叉](scenes/13_crossing.blend) | 单个 `.blend` 和 Blender 5.2.6 LTS |
| 跑自己的图片或视频 | [第一次运行](#第一次运行) | Python 3.12 和 CPU，仓库已带 ONNX 权重 |
| 取出 T-DT / FYT 数据结构与姿态 | [接入与回放](integration/README.md) · [C++ 构建](integration/BUILD.md) | C++17、OpenCV、ONNX Runtime 及固定版本的上游代码 |
| 复现 1,920 帧评测 | [采集、推理与评分](integration/README.md#复现仿真评测) · [12 类结果](integration/benchmark.json) | Linux、RTX 6000D、独立 bpy 环境 |
| 从训练数据复现实验 | [数据和训练](#数据和训练) · [实验方案](docs/experiment.md) | 另备数据、初始化权重和 GPU |

## 第一次运行

以下命令从新目录开始。已有图片或视频时可以跳过 Blender。只想打开工程时，直接下载 [场景列表](scenes/README.md) 中任意一个文件即可。

### 1. 下载项目并安装 CPU 推理环境

```bash
git clone https://github.com/cpolarc/RM_new.git
cd RM_new
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r delivery/requirements_cpu.txt
python -m sim.share_scenes --folder scenes
```

最后一行应显示 `Verified 16 Blender project files`，它只校验文件内容。以下命令都在仓库根目录执行。[CPU 依赖](delivery/requirements_cpu.txt) 在 macOS arm64 上测试过。Windows PowerShell 可用 `py -3.12 -m venv .venv` 建环境，用 `.\.venv\Scripts\Activate.ps1` 激活。

### 2. 从工程取一张演示图

打开 [01 红 1 斜行](scenes/01_red_1_diagonal.blend)，保持第 1 帧，按 **F12** 渲染，再用 **Image → Save As** 将 PNG 保存到 `outputs/demo/frame_0001.png`。也可用 [Blender 命令行](https://docs.blender.org/manual/en/latest/advanced/command_line/render.html) 完成同一步，`-f 1` 放在最后。

```bash
mkdir -p outputs/demo
blender -b scenes/01_red_1_diagonal.blend -o "$PWD/outputs/demo/frame_####" -F PNG -f 1
```

macOS 若找不到 `blender` 命令，可将它替换为 `"/Applications/Blender.app/Contents/MacOS/Blender"`。工程默认用 CPU 渲染，查看时间轴无需渲染。每个工程都是完整的 120 帧动画，文件内没有自动执行的检测脚本。

### 3. 运行并查看结果

```bash
python -m train_quad.predict --root model --input outputs/demo/frame_0001.png --output outputs/demo.jsonl
python -c "import json; r=json.load(open('outputs/demo.jsonl')); print([(d['name'], round(d['confidence'], 3)) for d in r['detections']])"
```

参考运行在第 1 帧检出同一辆车的两个板面，输出 `[('red_1', 0.937), ('red_1', 0.882)]`。渲染设备、采样和软件版本会影响像素与得分。命令默认只输出数值。省略 `--output` 可直接在终端查看，指定的输出文件必须尚不存在。

### 4. 换成自己的素材

```bash
python -m train_quad.predict --root model --input /path/to/image.jpg
python -m train_quad.predict --root model --input /path/to/images --output outputs/images.jsonl
python -m train_quad.predict --root model --input /path/to/video.mp4 --limit 120 --output outputs/video.jsonl
```

目录模式递归查找图片。视频逐帧处理，删掉 `--limit 120` 即可处理全部帧。需要 NVIDIA 加速时，在另一套 Python 3.12 环境安装 [Linux GPU 依赖](delivery/requirements_gpu.txt)，加 `--backend cuda` 运行 ONNX，或加 `--backend graph` 使用两份 PyTorch 权重和 FP16 CUDA Graph。CPU 模式无需 PyTorch、DINOv3 或完整数据集。

## 读懂四角和类别

**角点取发光框四条灯带中心线的延长交点。** 从装甲板自身的左上角开始，顺时针为 `TL → TR → BR → BL`。板面旋转后仍保持角点身份。图像原点在左上，x 向右、y 向下，单位为原图像素。倒角上的第一颗灯珠与外壳顶点都可能偏离标注点。[图纸依据与尺寸估计](integration/GEOMETRY.md)

| 阵营 | 1 号 | 3 号 | 4 号 | 7 号 | 基地 | 前哨站 |
| --- | --- | --- | --- | --- | --- | --- |
| 红 | 0 `red_1` | 1 `red_3` | 2 `red_4` | 3 `red_7` | 8 `red_base` | 9 `red_outpost` |
| 蓝 | 4 `blue_1` | 5 `blue_3` | 6 `blue_4` | 7 `blue_7` | 10 `blue_base` | 11 `blue_outpost` |

[类别顺序](model/classes.txt) 与 [发布参数及模型校验值](model/release.json) 一致。JSONL 每行一张图或一帧，`image`、`width`、`height`、`order` 分别给出来源、尺寸和点序。`detections` 是数组，每项包含 `class_id`、`name`、`confidence` 和四对 `corners_px`。无检出时数组为空。视频另有从 0 开始的 `frame_index` 和解码时间 `time_s`。

在 Python 中重复处理画面时，只初始化一次模型。下面使用底层返回字段，可在第 3 步之后直接运行。

```python
import cv2
from train_quad import NAMES
from train_quad.predict import load_release

detect = load_release("model", backend="cpu")
image = cv2.imread("outputs/demo/frame_0001.png")
if image is None:
    raise FileNotFoundError("outputs/demo/frame_0001.png")
for board in detect(image):
    print(NAMES[board["cls"]], board["score"], board["q"])
```

### 模型接口

[armor.onnx](model/armor.onnx) 以 YOLO11n 为基础，用 `detail` 骨干将步长 4 的浅层特征按 2 × 2 重排并融合到步长 8 的特征中，在步长 8、16 上回归有序四边形。透视校正后的图案分类器再核对颜色和符号。模型不输出人体关节、骨架或可见性列。

| 项目 | 约定 |
| --- | --- |
| 输入 `bgr` | `uint8[1,1080,1920,3]`，OpenCV 的 BGR 顺序，NHWC，像素范围 0–255 |
| 输出 | `float32[1,8,20]`，每行前 8 项为四角的 x、y，后 12 项为类别分数 |
| 解码 | 取最高类别分数，默认阈值 0.25，每帧最多 8 块。模型内部检测宽度 960，已做去重 |
| 其他分辨率 | [Python 封装](train_quad/runtime.py) 等比缩放并补边，校正半像素偏移后映射回原图 |

## 怎样看评测结果

### 静态留出集

| 来源 | 图片 | 检对 / 标注 | 多边形 mAP50–95 | 平均角点误差 |
| --- | ---: | ---: | ---: | ---: |
| 实拍机器人 8 类 | 1,040 | 1,373 / 1,374 | 99.80% | 0.411 px |
| 数据集内 Blender 设施 4 类 | 280 | 362 / 362 | 100.00% | 0.192 px |

角点误差只统计类别正确且匹配的目标。RTX 6000D 上单张整帧推理耗时中位数为 ONNX CUDA **3.10 ms**、FP16 CUDA Graph **1.70 ms**，不含解码、整车检测、后续姿态估计和显示。[逐类指标](model/test_metrics.json) · [延迟记录](model/latency.json) · [30 组对照](model/comparison.csv)

### 另建的 16 段赛场仿真

64 秒内共 1,920 帧。按朝向、可见程度和完整入画条件筛出 3,613 个可评板面，检对 3,123 个，召回率 **86.44%**。漏检 490 个，另有 382 个预测未匹配，其中 78 个与排除在评测之外的板面重叠。第 4 段首帧有蓝 4 误报。双车遮挡、同色车架和远距窄板是重点复核场景。

在匹配的板面上，估计距离绝对误差中位数为 **2.36 cm**，P95 为 **6.95 cm**。该实验已知虚拟相机参数，采用估计的 6.5 mm 灯珠间距。实拍没有逐帧测距真值和完整相机标定。基地和前哨站仅经过仿真验证。不能把这组误差直接用于实车。[分项结果和局限](integration/README.md#逐类结果) · [可机读结果](integration/benchmark.json)

## 数据和训练

数据包 `RM2027_Armor10K` 包含 7,200 张实拍和 2,800 张仿真图，训练、验证、测试分别为 7,360、1,320、1,320 张。实拍按整段录像划分，同场地画面仍有相关性。DINOv3 ViT-L/16 辅助预标注，经过灯带拟合与视觉复核，尚未人工逐张验收。训练数据包和上面的 16 段评测场景分开统计。

同名 TXT 每行一块板，格式为 `class_id x1 y1 x2 y2 x3 y3 x4 y4`。x 除以图宽、y 除以图高，不加帧号、框或可见性。详见[数据格式与分组](dataset_tools/README.release.md)和[实验方案](docs/experiment.md)。

重训需要另外准备解压后的数据包（含 `SHA256SUMS` 和 `verify_pack.py`）、`reproduction/yolo11n.pt` 与 `reproduction/RM2027_GlyphCalibration/supplement.npz`。在没有 `runs/`、`finals/`、`rois/`、`rois_b/` 的新工作目录中，从仓库根目录执行。

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r delivery/requirements_gpu.txt
bash delivery/retrain.sh /path/to/RM2027_Armor10K
```

[重训脚本](delivery/retrain.sh) 校验数据后运行多组训练、分类校准和验证对照，输出到 `runs/` 和 `finals/`。重新生成预标注才需要配置 `DINOV3_ROOT` 和 `DINOV3_WEIGHTS`。参见 [预标注和整理脚本](scripts/)、[数据工具](dataset_tools/)、[仿真源码](sim/) 和 [训练与导出](train_quad/)。

## 如何在新下载的仓库中自检

在第 1 步的 CPU 环境中运行以下测试，检查工程文件、12 类点阵、相机运动、可见性与评分流程。无需下载训练集或启动 Blender。

```bash
python -m pip install pytest
python -m pytest -q tests/test_public_scenes.py tests/test_bench_glyphs.py tests/test_bench_path.py tests/test_bench_metrics.py tests/test_bench_replay.py tests/test_bridge_capture.py
```

其余测试中有些需要原始录像、PDF、训练环境或编译后的共享库。C++ 的依赖安装和 CTest 命令见 [BUILD.md](integration/BUILD.md)。

## 常见问题

- **下载后打不开工程**　用 Blender 5.2.6 LTS 打开实际的 `.blend` 文件。单文件下载请选 GitHub 的 **Download raw file**。全仓库下载后可运行第 1 步的校验命令。工程按普通 Git 文件存储，无需 Git LFS。
- **模型校验失败**　确认 `model/armor.onnx`、`model/release.json`、`model/weights/` 来自同一次提交。`--root model` 应指向目录。
- **找不到模块、输出文件已存在**　确认当前目录含 `train_quad/` 和 `sim/`，使用 `python -m` 运行。重跑请更换输出文件名。
- **想看到姿态、距离和回放画面**　普通推理输出四角和分类。按[视觉接入指南](integration/README.md)运行离线回放。实拍姿态和距离均为估计，开火栏为未记录，程序不连接控制器。
- **哪些文件没有上传**　原始图片、录像、10K 数据包、教师权重、手册 PDF、编译产物和实验缓存需另备。使用已有模型和 16 个工程不依赖上述素材。

## 上游与许可

[Ultralytics 许可证](model/Ultralytics-LICENSE.txt) · [T-DT Radar 与 FYT 固定版本](integration/BUILD.md) · [RM 论坛仿真方法对照](integration/REFERENCES.md)。两个上游项目的代码和整车模型按构建指南从对应仓库获取，请同时查阅各自的许可证。
