# 16 个可编辑的 Blender 场景

从 [仓库首页](../README.md) 克隆项目，或单击下表里的文件名，在 GitHub 的文件页选择 **Download raw file**。每个工程独立可用，包含场地、模型、材质、灯光、相机和动画，没有链接到外部贴图、其他模型库或嵌入脚本。文件是普通 Git 二进制对象，无需 Git LFS。

## 打开和观看

1. 用 Blender 5.2.6 LTS 打开任意一个 `.blend`。这是实际保存并复验的版本。首次建议打开 [13 双车交叉](13_crossing.blend)。
2. 在 **Layout** 工作区拖动时间轴，或用时间轴上的播放按钮查看第 1 至 120 帧。帧率 30 fps，每段 4 秒。双车在中段交会，第 60 帧附近容易看到遮挡。
3. 工程默认打开相机视角并使用实体着色。想看模型结构，可以用小键盘 0 切出相机，或选择 **View → Cameras → Active Camera** 切回。详见 [Blender 相机视图](https://docs.blender.org/manual/en/latest/editors/3dview/navigate/camera_view.html)。
4. 实体着色主要用于查看构图和动画。按 **F12** 查看当前帧的 Cycles 成像，选择 **Image → Save As** 保存 PNG。渲染动画时默认目录为工程同级的 `renders/编号/`，可以在 Output Properties 中更改。修改时建议另存一份。
5. 在仓库根目录运行 [单帧检测步骤](../README.md#第一次运行)。开关相机视角、浏览动画和按 F12 都不会自动运行神经网络。模型输出、角点和误差由独立的回放程序叠加。

## 工程目录

表里的时间是把 16 个片段按顺序回放时的起点。每个独立工程的 Blender 时间轴均从第 1 帧开始。

| 起点 | 工程 | 工况与观察重点 |
| --- | --- | --- |
| 00 s | [01 红 1](01_red_1_diagonal.blend) | 近距斜行，前板和侧板交替出现 |
| 04 s | [02 蓝 1](02_blue_1_turn.blend) | 转向换面，观察四角顺序 |
| 08 s | [03 红 3](03_red_3_approach.blend) | 直线接近，比较远近尺度 |
| 12 s | [04 蓝 3](04_blue_3_strafe.blend) | 变速横移，车架同色零件会干扰识别 |
| 16 s | [05 红 4](05_red_4_spin.blend) | 车体原地旋转 |
| 20 s | [06 蓝 4](06_blue_4_drift.blend) | 平移加旋转，镜头带少量横滚 |
| 24 s | [07 红 7](07_red_7_distance.blend) | 远距离小板和斜视 |
| 28 s | [08 蓝 7](08_blue_7_backlight.blend) | 逆光换面 |
| 32 s | [09 红方基地](09_red_base.blend) | 六块板展开，移动相机观察 |
| 36 s | [10 蓝方基地](10_blue_base.blend) | 较远机位下的多板 |
| 40 s | [11 红方前哨站](11_red_outpost.blend) | 中部三块板旋转，近景略裁底座 |
| 44 s | [12 蓝方前哨站](12_blue_outpost.blend) | 远景、不同高度和倾角 |
| 48 s | [13 双车交叉](13_crossing.blend) | 红 3 和蓝 4 在不同深度交会 |
| 52 s | [14 同色双车](14_same_team.blend) | 红 4 和红 7 同时出现 |
| 56 s | [15 反向旋转](15_counter_rotation.blend) | 蓝 7 和红 1 向相反方向转动 |
| 60 s | [16 暗场交会](16_low_light.blend) | 蓝 1 和红 3 在低照度下相互遮挡 |

## 脚本与手工修改

- 物体以米为单位。世界坐标 Z 轴向上。车体、车轮、装甲和支架有父子关系。前哨站的 `Middle rotor` 是旋转组件，底座和顶部保持固定。
- 若要得到可以重新计算真值的实验，修改 [轨迹与相机](../sim/bench_path.py)、[车体](../sim/bench_robot.py)、[场地](../sim/bench_arena.py) 或 [装甲几何](../sim/mesh.py)，再运行 [采集与回放流程](../integration/README.md)。直接移动工程中的装甲、相机或灯珠后，旧标注就不适用了。
- 工程分享版保留原几何和运动，设置为便于查看的 8 位 PNG、Standard 显示变换和 CPU 渲染。可在 Blender 的 Cycles 设置中自行选择本机 GPU。实验采集使用 RTX 6000D、16 位线性 PNG、固定曝光、光学模糊和 JPEG 编码。两条路径的像素可能不同。以实验采集流程为准复查数值指标。
- 场地为局部搭建，车辆和设施采用简化几何。轮组动画按车体位移联动，未求解滚子接触或打滑。装甲点距来自附图估计，详见 [装甲几何和适用范围](../integration/GEOMETRY.md)。

## 校验与重新导出

在仓库根目录、装有 NumPy 的 Python 环境校验 [SHA256SUMS](SHA256SUMS)。

```bash
python -m sim.share_scenes --folder scenes
```

若已安装与工程匹配的 [bpy 环境](../integration/BLENDER.md)，可加 `--inspect` 逐个打开工程，校验帧率、相机、时长和外部引用，并记录网格和逐帧变换摘要。

```bash
python -m sim.share_scenes --folder scenes --inspect --report check-scenes.json
```

有完整的原始采集目录且采集时使用了 `--save-blend`，可从其中的 `01/scene.blend` 到 `16/scene.blend` 另行导出便携副本。目标目录请使用空目录。导出器会比较保存前后的顶点、面索引、物体世界变换和镜头焦距。

```bash
python -m sim.share_scenes --from-raw outputs/raw --folder outputs/shared-scenes --report outputs/scene-check.json
```
