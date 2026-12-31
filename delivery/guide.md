# RoboMaster 2027 装甲板四角检测

先打开 [48 秒独立测试录像](demo/$video) 或 [12 类交互式实测报告](report.html)。两者都能离线查看。在报告中展开“实拍录像与错类帧”，点击时间可停在对应画面。模型文件 [armor.onnx](armor.onnx) 已包含检测、候选去重、透视对齐、字形和颜色识别、角点校准。

## 实拍回放

8 段测试录像各取 2.1 至 8.1 秒，按原速输出 1920 × 1080、30 fps 的无声 H.264 MP4，共 1,440 帧，约 $size MB。绿色四边形表示预测，黄色圆点标记左上角，右上方是同一帧的放大局部。角标中的数字是模型类别和分数。画面左上角时间是该段原录像的采样时刻。

| 播放位置 | 来源 | 机位 | 录像对应编号 | 帧数 | 空帧 | 未报预期类别 | 报出其他类别 |
|---|---|---|---|---:|---:|---:|---:|
$first

1,440 帧中有 $presence 帧检出录像对应的阵营和号码，其中 $wrong 帧还报出了其他类别。每个输出帧都重新推理，未用时间滤波、跟踪、号码先验或标注补框。视频采用固定窗口，保留所有预测。每帧出现预期类别只代表至少一块板匹配该类别，同帧的其余板可能漏检。逐帧结果和复核记录与 MP4 同名，分别使用 JSONL 和 audit.json 后缀。

三处额外报出的类别都出现在约 5 米的红 7 片段。这三帧的正面板均识别为红 7。左侧板很窄且有运动模糊，在 [42.77 秒](evidence/replay/issue_1283.png)、[42.83 秒](evidence/replay/issue_1285.png)、[43.90 秒](evidence/replay/issue_1317.png) 分别报为红 3、红方基地、红 3。详细记录见 [误差案例](evidence/review_cases.json)。

原先 32 秒验证演示的同一批片段也重新跑了 960 帧。每帧都报出了预期类别，未报出其他类别。这项对照保存在 [复测记录](evidence/replay/val.audit.json)。

## 独立测试

训练、验证、测试按完整录像拆分。测试集有 1,040 张实拍和 280 张 Blender 仿真。模型 SHA-256、内部推理宽度与置信度阈值先在验证集上锁定。下表来自交付的 ONNX 文件在 RTX 6000D 上用 ONNX Runtime 实际推理的结果。

| 来源 | 检对 / 标注 | 多报 | 漏检 | 精确率 | 召回率 | AP50 | mAP50–95 | 角点均值 px | P95 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
$metrics

实拍测试漏检 1 块，为约 5 米的红 3，样本 ID 为 rm27_00327。候选类别正确，四边形 IoU 为 0.968，分数 0.2377 低于冻结阈值 0.25。此处按漏检计入，保留原有配置。

类别相符、四边形 IoU 至少 0.50，且分数达到 $threshold 时计为检对。AP 按 101 个召回点插值，预测最低保留分数为 0.002。四角误差以 1920 × 1080 为基准，仅统计已匹配且分类正确的实例。测试录像与静态测试图来自同一批 8 条原视频，两者不能相加当成独立样本量。

- 实拍参考标签从冻结的 DINOv3 ViT-L/16 预标注起步，经过灯带拟合和 AI 视觉复核，尚未逐张人工签收。亚像素误差衡量与这套标签的一致性。
- 红蓝基地和前哨站共 4 类只有 Blender 仿真。真实塔体、其他场馆、不同相机和强遮挡下的表现仍需实拍验证。
- 静态测试图均带目标。补充检查了 $bgcount 张来自测试录像的场地背景裁片或拼接图，报出 $bgfp 个检测。这些背景与仿真使用同一套来源，不能用来估计完整比赛的误报率。

## 速度与版本

当前版本为 `$selected`。$reason

骨干为 `$model`，内部推理宽度为 $width，检测器训练参数量 $train_params，校准头训练参数量 96,849。折叠检测器卷积和批归一化后，组合模型的参数量为 $parameters。检测权重来自 `$run` 第 $checkpoint 轮，校准头来自 `glyph_b` 第 10 轮。详细实验方法见 [实验说明](evidence/experiment.md)，全部候选见 [30 组对比表](comparison.csv)。[同屏验证说明](evidence/paired/README.md) 记录了合成方法和使用限制。

| RTX 6000D · Batch 1 | P50 毫秒 | P95 毫秒 | 计时帧数 |
|---|---:|---:|---:|
$times

整帧计时从已解码的 1080p BGR 内存图到主机上可读取的结果，包含预处理、数据传输、模型、去重和结果过滤。每个后端先预热 60 帧，用 48 张图轮换计时。读盘、编解码、初始化、叠图和显示均排除。MP4 的 30 fps 是播放帧率。没有做车载计算平台实测。

- 测试集的 ONNX CUDA 与 FP16 CUDA Graph 匹配 $graph_pairs 块，前者独有 $graph_missed 块，后者独有 $graph_extra 块。对应角点差的 P95 为 $graph_p95 像素。
- 验证集的 ONNX CUDA 与 Mac CPU 用双精度几何复算后匹配 $mac_pairs 块，前者独有 $mac_missed 块，后者独有 $mac_extra 块。对应角点差的 P95 为 $mac_p95 像素。

OpenCV 单精度多边形求交在 3 对几乎重合的跨后端输出上出现异常。使用独立双精度算法复核了全部验证与测试预测，所有类别的检对数、多报、漏检、AP、mAP 和角点误差均与原报告一致。原始对比在 [初始核对](evidence/mac_parity.json)，复算结果在 [精度复核](evidence/precision_audit.json)。在本目录执行 `python -m delivery.precision --data /path/to/RM2027_Armor10K` 可重现几何复核。

## 直接使用

在解压目录下使用 Python 3.12。CPU 和 GPU 环境分开安装。新输出文件应使用空闲文件名。

~~~bash
python check_files.py
python -m pip install -r requirements_cpu.txt
python -m train_quad.predict --input examples --output checks.jsonl
python -m train_quad.predict --input /path/to/clip.mp4 --output clip.jsonl
~~~

输入可以是单张图片、图片目录或原始录像。录像默认逐帧处理，附加 `--limit 120` 可只读开头 120 帧。12 张示例均来自验证集，对应的 CPU 结果在 [示例输出](evidence/example_predictions.jsonl)。检测与分类只使用画面像素。

~~~python
import cv2
from train_quad.predict import load_release

detect = load_release(".", backend="cpu")
frame = cv2.imread("examples/00_red_1.jpg")
for obj in detect(frame):
    print(obj["cls"], obj["score"], obj["q"])
~~~

在 Linux CUDA 环境中，按 [GPU 依赖版本](requirements_gpu.txt) 安装后使用 `--backend cuda` 运行 ONNX，或使用 `--backend graph` 运行 FP16 CUDA Graph。后者读取 `weights/detector.pt` 与 `weights/glyph.pt`，一次初始化，单线程复用。源代码使用 Ultralytics YOLO11n 模块和自定义四点分支，普通 Pose、OBB 或标准 Detect 入口无法直接解析这些权重。

## 接口与类别

- 原始 ONNX 输入 `bgr` 为 uint8、NHWC、`[1,1080,1920,3]`，通道按 OpenCV 的 B、G、R 排列。Python 封装可接受其他尺寸并将结果映射回输入图坐标。
- 输出 `armor` 为 `[1,8,20]`，每行前 8 项为左上、右上、右下、左下四个灯带中心线交点的像素坐标，后 12 项是各类别分数。每行取后 12 项最大值和索引，过滤低于 $threshold 的行。原始行无需再做 NMS。Python 接口还校验凸性、顺序和边界，并按置信度排序。
- ID 0–3 对应红 1、3、4、7，4–7 对应蓝 1、3、4、7。8 至 11 依次为红基地、红前哨站、蓝基地、蓝前哨站。见 [类别表](classes.txt)。ONNX 使用 opset 17，包含 GridSample，导入其他引擎前需核对算子支持。

## 重跑与校验

模型包提供训练源码、YOLO11n 初始权重、各轮日志、各方案的最优和末轮检测权重、两版校准头及 591 个分类补充区域。用于训练的全幅数据另见桌面的 `RM2027_Armor10K.zip`，将它解压后再运行。类别补充区域都来自训练分组，没有新增四角监督。训练期间使用过的首版源码快照在 `reproduction/initial_source`，当前版本保留默认训练路径并增加了微调和评估选项。

~~~bash
python -m pip install -r requirements_gpu.txt
bash reproduction/retrain.sh /path/to/RM2027_Armor10K
~~~

此脚本从初始化权重重跑全部训练和验证对照，使用新的 `runs`、`rois`、`rois_b` 和 `finals` 目录。Linux 服务器有足够主存时可在命令前加 `CACHE_TRAIN=1`，前三组用约 44 GiB 共享解码缓存。实验使用 BF16 训练、固定种子和 Linux 多进程，重新训练可能有数值波动。

只验证已交付的模型时，可直接在解压目录里执行以下命令。

~~~bash
python -m train_quad.verify_integrated --model armor.onnx --data /path/to/RM2027_Armor10K --split val --backends cpu --freeze evidence/val/identity.json --out check_val
python -m train_quad.combined --weights weights/detector.pt --head weights/glyph.pt --width $width --alpha 1 --threshold $threshold --out reexport.onnx
~~~

第一条命令只需 CPU 依赖。第二条使用完整 PyTorch 环境，可从 `reproduction/$relative` 对应的选定检测器与校准头重新导出。模型和训练依赖的版本见 JSON 记录，Ultralytics 随附的许可证保存在 `reproduction/Ultralytics-LICENSE.txt`。

| 校验对象 | SHA-256 |
|---|---|
| armor.onnx | `$onnx` |
| RM2027_Armor10K.zip | `$zip` |
| 数据集 SHA256SUMS | `$data` |

