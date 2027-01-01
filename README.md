# Stereo Perception — Host

双 IMX219 前向立体感知的 Host 端：接收 Edge 推来的同步帧，做校正、SGBM、物体 3D、点云和 ROS 2 输出。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B%20contrib-5C3EE8?logo=opencv&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20(robostack)-22314E?logo=ros&logoColor=white)

![物体级 3D 输出](docs/images/demo_overlay.jpg)

## 功能

- 双目校正、SGBM 视差、亚像素细化、可选时域滤波；
- 彩色点云（PLY / ROS 2 `PointCloud2`）；
- 物体 2D 框、框内深度、物体 3D 中心和覆盖率；
- 浏览器二维预览（MJPEG）；
- ROS 2 话题与 Foxglove 只读中继。

它不是三维建模软件，也不是完整 SLAM 后端。默认只重建相机前方可见的表面，不补背面，不做全局地图；另提供可选的 2D 语义 EKF-SLAM（`pc/semantic`，无回环/全局图，默认不启动），见 [ROS 2 与 Foxglove](docs/ROS2.md)。

## 架构

```text
Edge (Raspberry Pi + 双 IMX219)
        │  ZMQ / SDP1：左右 JPEG + 时间戳
        ▼
Host (本仓库)
  校正 → SGBM → 融合 → 亚像素 → 时域 → 检测/聚合 → 深度/点云
        ├── 浏览器预览
        ├── PLY / JSONL
        └── ROS 2 话题
```

Edge 仓库：[pi5-stereo-perception-edge](https://github.com/zmmmawzfl/pi5-stereo-perception-edge)。

## 环境要求

- Python 3.10+；
- `numpy`、`PyYAML`、`pyzmq`、`opencv-contrib-python`；
- ROS 2 Humble（可选，robostack 或系统安装均可）。

## 快速开始

```bash
git clone https://github.com/zmmmawzfl/pi5-stereo-perception-host.git
cd pi5-stereo-perception-host
python3 -m venv .venv
source .venv/bin/activate
make deps
make test
make demo
```

`make demo` 使用合成场景，不需要相机。安装细节、macOS 依赖和模型说明见 [安装与运行](docs/SETUP.md)。

## 接 Edge 实时流

先起 Host 订阅端，再起 Edge 推流端；ZMQ PUB 不保留历史，顺序反了会丢首帧。

```bash
# Host
python -m pc.receive.live --endpoint tcp://<EDGE_IP>:5555

# Edge（另一个仓库）
.venv/bin/python -m pi.service
```

浏览器打开 `http://<HOST_IP>:8080/`。默认 640×480、30 fps、3 路 pipeline、异步预览；输出目录、标定和端点都可以用参数覆盖。

接收端默认 `drain_latest`：消费慢于 Pi 30 fps 时会清掉已到达的旧帧，只处理最新完整帧对
（`--no-drain-latest` 可关，`PairingStats.discarded` 记录丢弃数）；导航/建图可改用可选
`configs/pc640_nav.yaml`（0.03 m 体素、stride 2、4 m 截断），默认 `pc640_live.yaml` 的 5 mm 不变。
Pi 侧默认用 libcamera `SyncMode` 同步两目并安装了 `chrony`（`rtcsync`）；细节与实测见
[动态实时档](docs/live_tuning.md) 与 [延迟优化归档](docs/latency_optimization.md) §3.9。

没有现成标定时，先跑 `make synth-calib` 验证链路，再按 [标定](docs/calibration_capture.md) 采集。

## 一键启动 Nav2 演示（Mac；网页 viewer 默认关）

Mac 上需要已安装 ROS 2 Humble（RoboStack 的 `~/micromamba/envs/ros/setup.bash`）和
`data/calib/stereo_calib_640.npz`。先用 Edge 仓库的 `scripts/start_service.sh` 启动 Pi 推流，然后在
Mac 仓库运行：

```bash
./tools/start_nav2_demo.sh
```

默认使用 ROS 的 `python3` 与系统 GCD cv2，`--opencv-threads 2`。当前该 live python3 的 cv2 是 5.0.0（.venv 的 3.11/5.1.0 不是 live 基线，见 [GPU 基线前置](docs/gpu_baseline.md) §2.2）。2027-01-01 在线全帧复测显示完整 OpenMP4 不优于 GCD（见 [延迟优化归档](docs/latency_optimization.md) §3.18），因此默认不加载 OpenMP；`PYTHON` / `OPENCV_OMP_SITE` / `OPENCV_THREADS` 可显式覆盖（OpenMP 需要与 PYTHON 匹配的 3.14 site；不存在的显式路径会报错）。

脚本会按高优先级（`nice -n -20`，可用 `caffeinate` 时防休眠）在后台启动
`pc.ros2.pointcloud_node`、两段静态 TF 和 `nav2_bench`；PID/日志在 `/tmp/nav2_demo`。
**Nav2 网页 viewer（`tools.nav2_viewer`，8090）默认关**（它订阅话题/推网页，完整栈有额外 CPU 开销），要时用 `WITH_VIEWER=1 ./tools/start_nav2_demo.sh`。默认只开：

- 实时双目/深度预览：`http://<MAC_IP>:8080/`
- Nav2 viewer（仅 `WITH_VIEWER=1`）：`http://<MAC_IP>:8090/`

停止：`./tools/stop_nav2_demo.sh`（或 `make nav2-stop`）。STOP_TERM_GRACE_S 可覆盖 TERM→KILL 宽限（默认 5 s；供可选 timeline 刷盘）。可用环境变量覆盖
`PI_ENDPOINT`、`PREVIEW_PORT`、`VIEWER_PORT`、`CONFIG`、`CALIB`、`ROS_SETUP`、`IMU_ENDPOINT`、`NICE_LEVEL`、`PUBLISH_HZ`（完整列表见 [ROS 2 与 Foxglove](docs/ROS2.md)）。
Nav2 网页 viewer 默认关（`WITH_VIEWER=1` 开启 8090）。可选语义/IMU（默认全关，不改变原演示）：`WITH_SEMANTIC=1` 额外启动语义 SLAM 节点；
`WITH_IMU=1` 额外启动 `imu_node`（需 Pi 端 `pi.tools.imu_stream`）；`SEMANTIC_MAP_TO_ODOM=1`
让语义节点发布 `map->odom` 并自动关掉 bench 的静态 `map->odom`。详见 [ROS 2 与 Foxglove](docs/ROS2.md)。
pointcloud_node 的 8080 预览默认显示左图、深度和 3D 点云三格；不需要点云面板时可给
`pointcloud_node` 加 `--no-preview-cloud`。

可选耗时时间线（默认关）：`POINTCLOUD_TIMELINE_OUT=/abs/path/timeline.json ./tools/start_nav2_demo.sh`，正常停止后 `python tools/analyze_timeline.py --input ... --out ...`（或看 [GPU 基线前置](docs/gpu_baseline.md)）。

也可以使用持续运行的交互式控制台（启动/停止/重启/状态/打开网页/日志）：

```bash
./tools/nav2_demo_menu.sh
```

菜单会持续显示运行状态和访问地址，按 `q` 退出菜单；退出菜单不会停止后台服务。

## 输出

一次 live 会在 `--out` 下写：

- `objects.jsonl`：每对的物体、覆盖率、耗时、时域统计和低照度标记；
- `summary.json`：帧率、耗时分布、标定、资源；
- `overlay_*.png` / `source_*.png`：可视化；
- `cloud_*.ply`：按 `pointcloud` 配置降采样的彩色点云（默认不写；加 `--save-cloud-every N` 才写）。

ROS 2 节点发布 `/stereo/points`、`/stereo/depth`、`/stereo/left/image_rect`、`/stereo/left/camera_info`、`/stereo/objects`、`/stereo/obstacle_points`（默认开）、`/stereo/object_clouds`（可选），开启运动检测时还有 `/stereo/motion_mask`。IMU 链路由 `pc.ros2.imu_node` 发布 `/imu/data`（200 Hz，默认原始六轴；可选 Mahony 姿态/零偏估计，见 [ROS 2 与 Foxglove](docs/ROS2.md) 的“IMU 数据链路”）。可选语义 SLAM 节点订阅 `/stereo/objects` + `/odom` + `/imu/data`，发布 `/semantic/landmarks`、`/semantic/grid`、`/semantic/state`（默认不启动）；离线评估见 `tools/eval_semantic_slam.py`。字段契约见 [接口与数据契约](docs/interfaces.md)。

## 目录

```text
pc/           校正、SGBM、融合、检测、点云、预览、ROS 2
shared/       配置、消息、录制格式
configs/      不同距离和平台的配置
tools/        标定、基准、点云/运动测量、离线工具
tests/        单元与集成测试
docs/         设计、安装、标定、实时档、ROS 2、运行手册
ros2/         ROS 2 launch、地图、参数
models/       可选 YOLO 模型与说明
runs/         本地实验/回放（不入库）
data/         本地录制（不入库）
```

## 文档

- [项目定位与边界](docs/SCOPE.md)：做什么、不做什么、能力边界。
- [安装与运行](docs/SETUP.md)：Linux / macOS / 实时流 / 常见错误。
- [标定](docs/calibration_capture.md)：采集、体检、标定、640 缩放、验收。
- [动态实时档](docs/live_tuning.md)：并行、预览、时域滤波、点云线程。
- [ROS 2 与 Foxglove](docs/ROS2.md)：发布、bridge、只读中继、Nav2 边界、IMU 姿态/零偏与可选语义 SLAM。
- [接口与数据契约](docs/interfaces.md)：坐标、消息、JSON、PLY。
- [运行手册](docs/runbook.md)：最短链路、排障、测量命令。
- [工具说明](docs/TOOLS.md)：ROR/SOR、运动速度、离线 skew。
- [A/B 基准](docs/AB_BENCHMARK.md)：同机交替、逐帧配对、逐位输出的管线/点云性能验收（2026-12-30 建立，2026-12-31 加固配对样本校验）。
- [模型说明](models/README.md)：YOLO 模型文件、哈希与限制。
- [延迟优化归档](docs/latency_optimization.md)：2026-12-13～12-31 多轮优化 + 2026-12-25 点云体素/覆盖率/相机去重复拷贝/subpixel mapx/LR 一致性 + 2026-12-28 第四轮 subpixel/temporal 零拷贝与证据项（ZMQ `drain_latest`、libcamera SyncMode、ROI/点云体素、chrony）+ 2026-12-31 第五轮 A/B 配对基准与 SGBM/聚合/时域/点云/融合包装微优化的改前/改后数据、逐位验证、被否决方案与测试记录。
- [GPU 基线前置](docs/gpu_baseline.md)：§63 的可选时间线、14.6 ms 出处修正、同窗 process 外拆解（p50/p95、线程、阻塞标记）与 GCD SGBM 黄金参考 / critical regions。

## 已知限制

- 弱纹理、低光下深度覆盖会明显下降；深色墙面和低照度场景需要补光或降低帧率。
- 640 档远处精度有限；具体误差随基线和视差量化变化。
- 默认检测器是颜色连通域，只用于验证链路，不是物体识别；YOLO/学习型匹配器需要额外模型和运行环境。
- Nav2 bench 闭环和 `/stereo/obstacle_points` 进局部代价地图已用假底盘验证（2026-12-17，见 `docs/ROS2.md`）；RTAB-Map 仍是配置片段。
  相机安装外参默认零、未实测；TF 已区分机体系 `camera_left` 和光学系 `camera_left_optical`。真实底盘、AMCL/VIO 仍未验收。
- 30 fps 依赖多路并行，3 路时单帧 p50 约 61 ms；关掉检测缓存会回到约 79 ms。
- IMU（ICM-45686）已能经 Pi→Host 发布 `/imu/data`，Pi 端默认开启 100 Hz 片内 UI LPF（Edge `1dea7a8`，静态噪声约降 38–57%）；Host 新增可选 Mahony 姿态/零偏估计（默认关，`--estimate-orientation`/`--remove-gyro-bias`/`--calibrate-bias-s`）和可选 2D 语义 EKF-SLAM 节点（用原始 gyro 偏航增量 + 里程计 + 目标观测，默认不启动）。仍无磁力计、`imu_link`/相机安装外参未标定、未接 `robot_localization`/VIO/Nav2 定位；真实相机 30 fps 与 IMU/语义节点并发、语义 SLAM 真实 bench、装车振动尚未测（合成/回放评估见 `tools/eval_semantic_slam.py`）。

## 相关仓库

- [pi5-stereo-perception-edge](https://github.com/zmmmawzfl/pi5-stereo-perception-edge)：Pi 采集、配对、缩放、编码和推流。
