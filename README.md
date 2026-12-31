# RM_new

RoboMaster 2027 装甲板四角检测。基于 YOLO11n 修改骨干，融合浅层特征，结合透视校准和图案分类。输出四条灯带中心线的延长交点，保留透视形变。角点按左上、右上、右下、左下排列。

支持红蓝双方的 1、3、4、7 号、基地、前哨站，共 12 类。类别顺序见 [classes.txt](model/classes.txt)。

## 快速推理

使用 Python 3.12，在仓库根目录执行以下命令。输入可以是一张图片、图片目录或视频。

```bash
python -m pip install -r delivery/requirements_cpu.txt
python -m train_quad.predict --root model --input /path/to/video.mp4 --output predictions.jsonl
```

GPU 环境另见 [依赖版本](delivery/requirements_gpu.txt)。使用 `--backend cuda` 运行 ONNX Runtime 或 `--backend graph` 使用 FP16 CUDA Graph。可用 `--limit 120` 限制输入帧数。

[ONNX 模型](model/armor.onnx) 接收 uint8 BGR 图像，形状为 [1,1080,1920,3]，内部检测宽度 960。输出形状 [1,8,20]，每行前 8 项为四角像素坐标，后 12 项为类别分数。模型已包含去重，默认阈值 0.25。Python 封装自动处理其他输入尺寸。

## 独立测试

| 来源 | 检对 / 标注 | mAP50–95 | 平均角点误差 |
|---|---:|---:|---:|
| 实拍 8 类 | 1373 / 1374 | 99.80% | 0.411 px |
| Blender 4 类 | 362 / 362 | 100.00% | 0.192 px |

RTX 6000D 整帧延迟中位数为 ONNX CUDA 3.10 ms、FP16 CUDA Graph 1.70 ms，不含解码和显示。[分类指标](model/test_metrics.json) · [测速](model/latency.json) · [30 组验证对比](model/comparison.csv)

实拍按录像划分，同场景仍有相关性。DINOv3 辅助标注经视觉复核，未逐张人工验收。角点误差只统计检对目标。基地和前哨站仅使用仿真图验证。额外的实拍回放发现远距离窄侧板仍会错类。

## 训练与复核

- [实验方案](docs/experiment.md) 说明模型结构、训练与选型方法。
- `scripts/`、`dataset_tools/` 和 `sim/` 包含预标注、数据处理、复核与 Blender 仿真代码。使用教师模型时设置 `DINOV3_ROOT` 为源码目录，`DINOV3_WEIGHTS` 为 ViT-L/16 权重文件路径。
- `train_quad/` 包含训练、推理、导出和评估代码。数据集采用每行一个类别 ID 加八个归一化坐标的 TXT 格式。
- [重训脚本](delivery/retrain.sh) 需要另备 10K 数据集、`reproduction/yolo11n.pt` 和 `reproduction/RM2027_GlyphCalibration/` 分类补充数据。仓库不含图片、录像、数据包、教师权重和本地实验缓存，依赖这些素材的测试需在数据准备好后运行。
- [Ultralytics 许可证](model/Ultralytics-LICENSE.txt)
