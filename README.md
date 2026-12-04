# Stereo Perception — Host

双 IMX219 前向立体感知的主机端。Pi 负责采集和推流，本仓库负责校正、SGBM、物体 3D、点云和 ROS 2 输出。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.6%2B%20contrib-5C3EE8?logo=opencv&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20(robostack)-22314E?logo=ros&logoColor=white)

![物体级 3D 输出](docs/images/demo_overlay.jpg)

## 它做什么

输入一对已经时间戳配对的左右图，输出：

- 校正后的左右图、视差图、深度图（米）；
- 彩色点云（PLY / ROS 2 `PointCloud2`）；
- 物体 2D 框、框内深度、物体 3D 中心和覆盖率；
- 浏览器里的二维预览，以及可选的 ROS 2 话题。

它不是三维建模软件，也不是 SLAM。默认只重建相机前方可见的表面，不补背面，不做全局地图。

Pi 端仓库是 [pi5-stereo-perception-edge](https://github.com/zmmmawzfl/pi5-stereo-perception-edge)；两端用 ZMQ + `SDP1` 协议传帧，本仓库不包含 `pi/` 采集代码。

## 现在的状态

| 项目 | 当前 | 说明 |
|---|---|---|
| 640 动态档 | **30 fps 采集**，逐帧全画面预览 **16–22 fps** | 4 路 pipeline 并行，age 210–270 ms，0 drop |
| 相机采集上限 | **40 fps**（全视场） | 30/40 fps 均已实测 0 drop；40 fps 曝光只有 25 ms |
| Mac 单管线 | 约 **19 fps** | 单帧 48–52 ms，SGBM 自身约吃 2 核 |
| 帧级并行 | 3 路无预览约 **30–34 fps**；4 路逐帧预览 16–22 fps | 4 路无预览 35 fps，p50 约 108 ms |
| 点云 | 默认 0.03 m；动态档 **5 mm，约 10k–13k 点/帧** | 不降采样回放约 80k；低光墙只有约 10% 有效深度 |
| 标定 | 1640 **RMS 0.542 px**；640 **RMS 0.204 px** | fpc_down，rotation 0 |
| 低光 | 0.35 lux 墙，有效深度约 **10%** | 30 fps 图均值 2.7；15 fps 约 10.8 |

默认档已经切到 30 fps：Pi 1640×1232@30 采集，Host 用 4 路 pipeline + 1 个点云线程。预览默认逐帧、合成图按 0.5 生成，浏览器再等比放大到窗口；实机全画面约 16–23 fps，相机采集仍是 30 fps；预览合成在独立线程，丢旧帧，不阻塞主循环。细节见 [动态实时档](docs/live_tuning.md)。

## 快速开始

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
make deps          # 无 GPU 用 CPU 依赖；NVIDIA 机器会自动选 GPU 依赖
make test
make demo          # 合成场景，不需要相机
```

### macOS

```bash
python3 -m venv .venv-macos
source .venv-macos/bin/activate
pip install -r requirements-macos.txt
# ultralytics 可能把 opencv-contrib 覆盖成 opencv-python，装完再补一次
pip install --force-reinstall --no-deps opencv-contrib-python

python -m pc.runtime
python -m unittest discover -s tests -t .
python -m tools.run_demo --out runs/demo --frames 8 --compression
```

更完整的安装、模型和常见问题见 [安装与运行](docs/SETUP.md)。

### 无相机回放

```bash
python -m pc.receive.live \
  --config configs/pc_macos.yaml \
  --replay-root data/recordings/synth6 \
  --calib runs/demo/calib/stereo_calib.npz \
  --out runs/replay
```

`data/recordings/` 默认被 gitignore，仓库不带录制数据。没有现成录制时，先跑 `make demo`。

### 接 Pi 实时流

先起 Mac 接收端，再起 Pi；ZMQ PUB 不保留历史，反了会丢首帧。

```bash
# Mac（默认就是 640×480 / 30 fps）
python -m pc.receive.live

# Pi（另一个仓库，默认同样是 30 fps）
.venv/bin/python -m pi.service
```

浏览器打开 `http://<Mac_IP>:8080/`。预览显示 raw 左/右、校正左/右、深度、有效掩膜，以及底部整幅点云场景；页面没有标题和装饰，保留一行纯文本读数（pair、fps、覆盖率、单帧耗时、目标数、age、预览耗时）和 snapshot/stats 链接；每格左上角有英文标签。结果图按 `object-fit: contain` 等比放大到窗口，直到某一侧贴边，不拉伸、不出现滚动条。想改端点、标定或预览端口时再传参数，正常启动不需要。

1640 全分辨率用于精细测量或远距，把 `--calib` 换成 `data/calib/stereo_calib.npz`，配置换成 `configs/pc.yaml`；端到端约 2.2 fps。

## 输出

一次 live 会在 `--out` 下写：

- `objects.jsonl`：每对的物体、覆盖率、耗时、时域统计；
- `summary.json`：帧率、耗时分布、标定、资源；
- `overlay_*.png` / `source_*.png`：可视化；
- `cloud_*.ply`：按 `pointcloud` 配置降采样的彩色点云。

ROS 2 节点发布 `/stereo/points`、`/stereo/depth`、`/stereo/left/image_rect`、`/stereo/left/camera_info`、`/stereo/objects`，开启运动检测时还有 `/stereo/motion_mask`。字段契约见 [接口与数据契约](docs/interfaces.md)。

## 目录

```text
pc/           校正、SGBM、融合、检测、点云、预览、ROS 2
shared/       配置、消息、录制格式
configs/      不同距离/平台的配置
tools/        标定、基准、点云/运动测量、离线工具
tests/        单元与集成测试
docs/         设计、安装、标定、实时档、ROS 2、运行手册
```

## 文档

- [项目定位与边界](docs/SCOPE.md)：做什么、不做什么、当前阶段。
- [项目状态](docs/PROJECT_STATE.md)：已测数字、未完成项、已知问题。
- [安装与运行](docs/SETUP.md)：Linux / macOS / Pi 联调 / 常见错误。
- [标定](docs/calibration_capture.md)：采集、体检、标定、640 缩放、验收。
- [动态实时档](docs/live_tuning.md)：30 fps 默认、4 路并行、逐帧预览、时域滤波、点云线程。
- [ROS 2 与 Foxglove](docs/ROS2.md)：发布、bridge、只读中继、Nav2 边界。
- [接口与数据契约](docs/interfaces.md)：坐标、消息、JSON、PLY。
- [运行手册](docs/runbook.md)：最短链路、排障、测量命令。
- [工具说明](docs/TOOLS.md)：ROR/SOR、运动速度、离线 skew。

## 已知限制

- 弱纹理、低光下深度覆盖会明显下降；0.35 lux 的墙只有约 10% 有效像素。
- 640 档远处精度有限：4 m 处 1 px 视差约 10 cm。
- 学习型匹配器和 YOLO 未在现役 Mac 上跑，默认检测器只是颜色连通域，不能当物体识别。
- Nav2 / RTAB-Map 只有配置片段，没有运行期验收；TF 仍是光学系单位变换。
- 30 fps 端到端靠 4 路并行，p50 约 100 ms；想回到 15 fps 低延迟，把配置换成 `configs/pc640.yaml`。
