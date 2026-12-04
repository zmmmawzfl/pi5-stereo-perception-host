# Stereo Perception — Host

> 双 IMX219 前向局部可见表面感知：校正、SGBM、物体级 3D、体素点云与 ROS 2 输出。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.6%2B%20contrib-5C3EE8?logo=opencv&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20(robostack)-22314E?logo=ros&logoColor=white)

![物体级 3D 输出](docs/images/demo_overlay.jpg)

这是**双仓库双目感知系统**的主机端（Host）。Pi 端负责采集、时间戳同步和推流；本仓库负责：

```text
接收双帧 → 去畸变/极线校正 → SGBM → 左右一致性 + 纹理门控
        → SGBM 优先融合 → 检测 → 物体 3D → 深度图/体素点云
        → PLY / objects.jsonl / ROS 2 PointCloud2 / Foxglove
```

- **Edge / Pi 端**：[`pi5-stereo-perception-edge`](https://github.com/zmmmawzfl/pi5-stereo-perception-edge)
- 两端通过 ZMQ + `SDP1` 协议通信；本仓库不包含 `pi/` 采集代码。

---

## 1. 项目定位

**前向局部可见表面感知 + 静态运动检测**，不是完整 3D 建模，也不是 SLAM 后端。

- **做**：固定视角（Stage 0 完成后）输出逐帧深度图、彩色点云、物体 2D 框 + 3D 中心；当前阶段加时间滤波与静态运动掩码；后续移动平台补位姿与多帧融合，输出**局部一致**的 2.5D 障碍栅格，经 ROS 2 对接避障栈。
- **不做**：物体完整建模（只重建朝向相机的一面）、全局一致的大场景重建/闭环/全局位姿优化、测绘级精度、全局地图维护、360° 覆盖。
- **精度口径**：0.75 m 已验证（+1.15% / +1.7%）；1–5 m 目标可用但未实测；5–10 m 精度下降；10 m 以上只作“有东西”的提示。640 档真实场景有效覆盖约 10–32%（低光墙约 10%），弱纹理会有大片空洞。
- **当前边界**：动态同步已通过线程采集 + 最近帧配对（15 fps、skew 中位 <0.1 ms）；时域滤波已在 `pc640_live` 实测；Nav2 运行期仍未做。

完整定位、阶段目标、能力状态表与 ROS 2 避障路径见 [docs/SCOPE.md](docs/SCOPE.md)。

SGBM 是**度量锚点**；学习型匹配器只是阶段三的可回退补全，必须同时通过“误差下降 / 覆盖率扩大 / 帧率达标”三项才保留，否则退回纯 SGBM。

## 2. 处理链路

```mermaid
flowchart LR
    subgraph Pi["Raspberry Pi 5 · Edge 仓库"]
        CAM[2× IMX219] --> SYNC[双实例采集 + P 环同步]
        SYNC --> SCALE[1640→640<br/>INTER_AREA]
        SCALE --> PUB[ZMQ PUB :5555<br/>SDP1 + pair_id + timestamps]
    end

    subgraph Host["macOS / PC · 本仓库"]
        SUB[ZMQ SUB] --> RECT[rectify<br/>remap / 极线]
        RECT --> SGBM[SGBM<br/>自动视差 / ROI / scale]
        SGBM --> FUSE[fuse<br/>LR + 纹理 + SGBM 优先]
        FUSE --> DET[detect<br/>YOLO / color fallback]
        DET --> OBJ[objects<br/>中位视差 + 地面约束]
        FUSE --> CLOUD[pointcloud<br/>Z=fB/d + voxel 0.03m]
        OBJ --> OUT[PLY / objects.jsonl]
        CLOUD --> OUT
        OUT --> PREV[浏览器预览<br/>:8080 /snapshot /stream]
        OBJ --> ROS[ROS 2<br/>PointCloud2 / Depth / CameraInfo / Objects]
    end

    PUB -->|SDP1| SUB
```

### 2.1 为什么 Pi 只采集/缩放，不先做矫正

Pi 并不是“完全不处理像素”：ISP、曝光、1640→640 的 `INTER_AREA` 缩放和编码都在端侧完成。**矫正（rectify）留在 Host**，是刻意的分工，不是 Pi 做不到：

- **标定会变**：矫正依赖 `K/D/R/P` 和 remap 表；这次刚换 `fpc_down` 并重标。放 Pi 上，每次重标都要同步 npz/maps 到端侧、重启采集；放 Host 则原始流不变，换标定、回放、A/B 都不用动 Pi。
- **矫正不是瓶颈**：Pi 5 640 档 demo 里 `rectify` 中位约 **5 ms/对**，而 SGBM 约 **150 ms/对**、整条约 **266 ms**（3.75 fps）。把 5 ms 挪到端侧只省很小一块，却要占用采集、P 环同步和推流的 CPU，增加热降频/丢帧风险。
- **保留后处理自由**：传原始/JPEG 双目流，Host 可以随时换标定、调 SGBM、做离线复算；传矫正图会把标定和插值结果焊死在端侧，黑边/插值也难回退。
- **Host 才是算力与 ROS 所在**：SGBM、点云、检测、ROS 2/Foxglove 都在 Host；只下放矫正不会减少 Host 的深度处理，只会多一层端侧状态。

如果以后目标是低带宽/低延迟的端侧产品，或换成 Jetson/NPU，可以把矫正甚至 SGBM 下放；当前 Pi 5 + Mac 的分工不划算。

## 3. 功能

- **双目标定**：单目 → `stereoCalibrate` → `stereoRectify`；`B=‖T‖`、`f=P1(0,0)` 从标定读，不写死 83 mm；
- **SGBM 主线**：`numDisparities` 默认 96；设 `sgbm.min_depth_m` 后按 `f·B/Z` 自动放大（640 档 0.5 m → 80），支持 ROI 裁剪与 `scale` 降分辨率；
- **融合路由**：左右一致性 `|dL-dR|<=1`；第二道局部纹理门限 `sgbm.fuse_texture_gate` 默认**关**（SGBM 已按 `texture_threshold` 过滤，再门一次会把覆盖从 32% 砍到 16%）；SGBM 有效像素优先，学习型只补失效区，**不做加权平均**；
- **物体级 3D**：框内有效视差中位数 → 深度；地面 RANSAC 约束修正质心高度，同时保留无约束结果；
- **点云**：`Z=fB/d` 反投影，默认体素 0.03 m 降采样，PLY 二进制导出；`pc640_live` 用 5 mm 体素（约 10k–13k 点/帧），不降采样回放约 80k；
- **ROS 2**：`/stereo/points`、`/stereo/depth`、`/stereo/left/image_rect`、`/stereo/left/camera_info`、`/stereo/objects`（macOS 上经 robostack 实测）；
- **640×480 实时档**：Pi 推流前降采样 + `stereo_calib_640.npz`；Mac M2 同一录制的纯处理 **49.56→44.11 ms/对**，另测开启预览的连续 150 对 **15.20 对/s**。条件与复测命令见 [运行手册 §3.3.1](docs/runbook.md)；
- **浏览器实时预览**：`--preview-port 8080` 起 MJPEG，左=校正图+框、中=深度伪彩、右=可选点云 XZ 俯视；见 [动态实时档](docs/live_tuning.md)；
- **验证报告**：标定/极线、已知距离误差、覆盖率、压缩伪影、分段耗时；
- **无相机路径**：合成场景 + 录制回放，完整跑通链路。

## 4. 当前状态

| 层 | 状态 | 说明 |
|---|---|---|
| 合成/回放完整管线 | ✅ | `tools.run_demo` 生成合成报告；`tools.benchmark_pipeline` 可做同帧精确对照 |
| 真实双目链路（Mac） | ✅ | Mac M2（10.42.0.190）：640 档连续 150 对 **15.20 对/s**、在线处理项中位 **43.49 ms**（2026-11-29） |
| macOS 原生基础链路 | ✅ | 同上；1640 全分辨率约 2.2 fps（每对 318–344 ms） |
| Linux/NVIDIA 目标机 | ❌ 未测 | 不能在 Pi 5 上代替目标 PC 帧率 |
| 真实双目标定 | ✅ | fpc_down 新支架（2026-12-03 采集，rotation 0）：1640 **RMS 0.542 px / B 80.090 mm / f 1215.3**（选 18 对、实际 17 对；剔除 2 张糊片，1 对未检出）；640 **RMS 0.204 px / B 79.993 mm / f 473.0**；旧 v4 数据仅历史 |
| YOLO 检测 | ⚠️ | 权重不随仓库分发；Mac 未装 ultralytics，当前 `detect.backend=color`（只验链路） |
| 学习型匹配器 | ⚠️ | 仅适配器/ONNX 预下载，未实测；Mac 没有 onnxruntime |
| ROS 2 / Foxglove 3D | ✅ | 旧 v4 实景 → Mac robostack → 自托管 Studio 1.87 已绘制真实彩色点云。固定输入计至 ROS 消息就绪 **115.68→49.86 ms/对**（非采集 FPS）；见[同帧对照](docs/runbook.md)及[连接步骤](docs/ros2_macos.md) |
| Nav2 / RTAB-Map | ❌ 未运行 | 只有配置片段；TF 是光学系单位变换，高度过滤会错位；见 [SCOPE](docs/SCOPE.md) |
| 浏览器预览 | ✅ | `--preview-port 8080`；15 fps，`pc640_live` 实测 p50 **51.8 ms** / 覆盖 **59.6%**（近距场景） |
| Docker ROS 2 | ⛔ 历史（x86 已移除） | 2026-11-15 的 amd64 镜像（2.13 GB、189 包、3.66 fps）只是历史基线，tar 已删；Mac 上要跑容器得重建 arm64 |

> 测试覆盖平台/provider、ROS 打包、SGBM ROI、点云体素、预览服务和同帧等价性；**测试通过不等于实机精度通过**。

## 5. 已验证数字

上表是**合成/回放**基线（用于正确性回归）；真实相机实测在它下面（验收依据）：

| 指标 | 结果 | 条件 |
|---|---|---|
| 双目 RMS | **0.0471 px** | 15 视图合成标定 |
| 校正后极线 \|dy\| | **0.0102 px** | 中位数 |
| 基线 / 焦距 | **83.025 mm / 531.125 px** | 从标定 `T`、`P1` 读取 |
| 物体 \|ΔZ\| | **1.2 mm**（中位，0.10%） | 合成 8 帧 |
| 真值几何区覆盖率 | **65.4%** | 合成场景 |
| 点云体素化 | **20,620 → 3,518 点** | 0.03 m 体素 |
| H.264 2.5 Mbps 最大深度偏移 | **0.41%** | 压缩往返量化 |
| 处理耗时（Pi 5） | SGBM **150 ms** / 总 **266 ms** / **3.75 fps** | 2026-10-31 的 640×480 测量，仅供正确性参考（现役实时档在 Mac 上 15 fps） |
| Mac 短序列 demo | **20.27 fps** | M2，3 帧，非目标 PC |
| 处理耗时（x86 Pentium G4560，2026-11-15 历史） | SGBM **173.7 ms** / 总 **359.8 ms** / **2.78 fps** | 8 帧合成 demo，纯 CPU；该机器 2026-11-28 已移除 |

真实相机（旧 v4 2026-11-27/28；fpc_down 2026-12-03 重标，Mac M2 处理）：

| 指标 | 结果 | 条件 |
|---|---|---|
| 标定（fpc_down 1640） | RMS **0.542 px**、B **80.090 mm**、f 1215.3 px | rotation 0；选 18 对、实际 17 对（剔除 2 张糊片，1 对未检出） |
| 标定（fpc_down 同批缩 640） | RMS **0.204 px**、B **79.993 mm**、f 473.0 px | `stereo_calib_640.npz` |
| 标定（旧 v4 1640，20 对） | RMS **0.634 px**、B **80.196 mm**、f 1230.9 px、极线 **0.50 px** | 旧 v4 `--rotate 90` |
| 标定（旧 v4 同批缩 640） | RMS **0.241 px**、B **80.195 mm**、f 482.8 px、极线 **0.194 px** | 旧 v4 `--rotate 90` |
| 640 实时档（端到端） | **15.0 fps**、单对 p50 **47.6–51.8 ms**；覆盖随场景 10–60%，`pc640_live` 5 mm 体素约 **10k–13k 点/帧** | Pi 1640 采集 → 线程配对 → 推流缩 640 |
| 640 30/40 fps 采集（实验） | Pi **30.0/40.0 fps、0 drop**；Mac 单管线约 **17 fps** | IMX219 mode 4 支持 0.1–40 fps；Mac 单帧 48–52 ms |
| PC 帧级并行（离屏） | 2/3/4 路 **28.7/33.6/35.0 fps**，CPU 约 3.3/4.0/4.5 核，p50 延迟 **63/83/105 ms** | 未集成到 `live`；单管线已接近 SGBM 自身并行上限 |
| 已知距离（打印机 0.745 m） | 0.752–0.762 m（**+1%**） | 近簇中位 |
| 浏览器预览 | **15.0 fps / 47.6–51.8 ms** | `--preview-port 8080`，可加 `--preview-cloud` |
| ROS 2（实时流） | ≈**2500 点/帧**、5 物体、5 Hz | robostack humble + CycloneDDS |
| 装配体检（Pi） | 极线残差 **2.52 px**、棋盘反推基线 **81.2 mm** | `pi.tools.rig_check` |
| 帧同步（Pi） | 640×480：52.8 ms → **0.56 ms**；1640：中位 **−25 ms**（不收敛） | P 环 200 帧 |
| 帧同步（现役 1640→640） | 中位 **-0.04 ms**、max **6.9 ms**、0 drop | 线程采集 + 最近帧配对；2026-12-04 实测 |

| 深度图 | 视差 / 源图 |
|---|---|
| ![depth](docs/images/demo_depth.jpg) | ![source](docs/images/demo_source.jpg) |

## 6. 快速开始

### 6.0 任意 Linux（x86_64 / arm64，无需编译）

```bash
python3 -m venv .venv && source .venv/bin/activate
make deps      # 自动选 requirements-linux-cpu.txt（无 GPU）/ requirements-pc.txt（NVIDIA）
make test      # unittest 全套
make demo
make check-docs  # 体检文档：md 里引用的文件/模块/make 目标是否真实存在
```

> 视觉链路是纯 Python，依赖都是预编译 wheel（OpenCV 自带 ximgproc），**不需要编译**；只有 ROS 2 才要额外安装或容器。
> 选型矩阵、镜像复用（tar 搬运 / buildx 多架构一次构建）与常见坑见 [docs/portability.md](docs/portability.md)。

**连 Python 环境都不想装？** 有 Docker 就行（x86_64 / arm64 / macOS / Windows 均可）：

```bash
make docker-cpu
docker run --rm --network host \
  -v "$PWD/data:/data:ro" -v "$PWD/runs:/out" \
  stereo-depth-cpu:latest \
  --endpoint tcp://10.42.0.1:5555 --calib /data/calib/stereo_calib_640.npz --out /out/live
```

镜像只含 numpy / PyYAML / pyzmq / opencv-contrib-headless，跑的是同一条 `pc.receive.live` 链路
（没有 YOLO/ROS 2，检测用 `--detect-backend color`）。Docker Desktop 上把 `--network host` 去掉，
直接把 `--endpoint` 指向 Pi 的 IP。

### 6.1 macOS（原生，CoreML 可选）

```bash
git clone https://github.com/zmmmawzfl/pi5-stereo-perception-host.git
cd pi5-stereo-perception-host

python3 -m venv .venv-macos
source .venv-macos/bin/activate
pip install -r requirements-macos.txt

# ultralytics 可能把 opencv-contrib 覆盖成 opencv-python；
# SGBM 右目/ximgproc 需要 contrib，装完依赖后再覆盖一次
pip install --force-reinstall --no-deps opencv-contrib-python

python -m pc.runtime        # 期望看到 CoreMLExecutionProvider
python -m unittest discover -s tests -t .
python -m tools.run_demo --out runs/demo --frames 8 --compression
```

### 6.2 Linux / NVIDIA

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-pc.txt
python -m unittest discover -s tests -t .
python -m tools.run_demo --out runs/demo --frames 8
```

> 在无 GPU 的 Pi 上跑 PC 测试时，如 OpenCV 初始化卡住，加
> `OPENCV_OPENCL_RUNTIME=disabled`。目标 PC 的 TensorRT/帧率必须在 NVIDIA 机器上测。

### 6.3 无相机回放

```bash
python -m pc.receive.live \
  --config configs/pc_macos.yaml \
  --replay-root data/recordings/synth6 \
  --calib runs/demo/calib/stereo_calib.npz \
  --out runs/replay
```

> `data/recordings/` 默认被 gitignore，仓库不带录制数据。
> 如果没有 `data/recordings/synth6`，先在 Pi 仓库生成一段：
> `python -m pi.tools.record_pairs --backend synthetic --frames 6 --out data/recordings/synth6`
> （在本机把 `data/recordings` 放到本仓库对应路径），或直接跳过回放，先跑 6.1 的合成 demo。

输出：`objects.jsonl`、`overlay_*.png`、`source_*.png`、`cloud_*.ply`、`summary.json`。

### 6.4 接 Pi 实时流（640 主线，2026-11-28）

主线：Pi 按 1640×1232@15 采集、**推流前缩到 640×480**（`stream.width/height`，约 **48.7 KB/帧**），
PC 用 `configs/pc640_live.yaml` + `data/calib/stereo_calib_640.npz`。先起 PC 接收器，再起 Pi（ZMQ PUB 不保留历史）：

```bash
# PC / Mac
python -m pc.receive.live \
  --endpoint tcp://10.42.0.1:5555 \
  --calib data/calib/stereo_calib_640.npz \
  --config configs/pc640_live.yaml \
  --out runs/live --preview-port 8080 --preview-cloud --prefetch 2

# Pi（另一个仓库）
.venv/bin/python -m pi.service --config configs/pi_stream640_live.yaml --backend picamera2
```

浏览器打开 **http://<PC_IP>:8080/** 就能看到「校正图+物体框 | 深度伪彩 | 点云 XZ（可选） | 状态条」。
只录不算是 `python -m pc.receive.record_pairs --endpoint tcp://<PI_IP>:5555 --out data/recordings/live --max-pairs 100`。

1640 全分辨率（精细测量/远距）把 `--calib` 换成 `data/calib/stereo_calib.npz`、配置换 `configs/pc.yaml`，
端到端约 **2.2 fps**；**当前 fpc_down 录制用 rotation 0；只有旧 v4 录制才带 `--rotate 90`**（标定从 `capture.json` 自动读，已淘汰，仅回放）。
链路预算：`python -m tools.transport_budget --width 640 --height 480 --fps 30`；
raw/压缩取舍见 [docs/transport.md](docs/transport.md)（那篇里的 640×640 是历史假设，实际模式是 640×480）。

### 6.5 ROS 2（macOS 已验证：robostack）

macOS 没有官方 ROS 2 二进制，用 **robostack conda** 装 humble（189 包，步骤与坑见 [docs/ros2_macos.md](docs/ros2_macos.md)）：

```bash
micromamba activate ros
python -m pc.ros2.pointcloud_node \
  --config configs/pc640.yaml --calib data/calib/stereo_calib_640.npz \
  --endpoint tcp://10.42.0.1:5555 --publish-hz 10 --cloud-colors packed-rgb
```

- 五个实测话题：`/stereo/points`、`/stereo/depth`、`/stereo/left/image_rect`、`/stereo/left/camera_info`、`/stereo/objects`。省略 `--cloud-colors` 时仍输出原有独立 r/g/b。
- macOS 上 `ros2` CLI 要加 `--no-daemon`；DDS 用默认 **CycloneDDS**（切 `rmw_fastrtps_cpp` 会丢大图像）。
- 导入[实机 3D 布局](ros2/config/stereo_foxglove_layout.json)，固定 `camera_left`。bridge 3.6.3 使用 `foxglove.sdk.v1`；Studio 1.87 需要[本地只读中继](docs/ros2_macos.md)。不必公开端口、上传图像或安装 rviz2。
- **不要**在 `micromamba activate ros` 的 shell 里跑 venv 的 `pc.receive.live`（numpy 会串版本）；预览用普通 shell 的 venv。
- Docker 方式见 [docs/macos_docker.md](docs/macos_docker.md)：amd64 镜像是历史，arm64 需重新构建。

## 7. 输出与数据契约

| 输出 | 内容 |
|---|---|
| `objects.jsonl` | 每帧物体的 2D 框、3D 中心、深度、`depth_source`、覆盖率 |
| `cloud_*.ply` | 彩色点云，X 右 / Y 下 / Z 前，米 |
| `summary.json` | 标定、帧率、资源、点云统计 |
| ROS 2 `/stereo/points` | `sensor_msgs/PointCloud2`，xyz float32 + rgb uint8 |
| ROS 2 `/stereo/depth` | `16UC1`，毫米 |
| ROS 2 `/stereo/left/camera_info` | 校正后内参：`D=0`、`K=P1[:3,:3]`、`P=P1` |
| ROS 2 `/stereo/objects` | 物体级 JSON 字符串 |

关键约定：

- 左目为参考相机，右目 +B；
- `d = uL - uR > 0`，`Z = f·B/d`；
- 标定文件包含 `K1,D1,K2,D2,R,T,E,F,Q,R1,R2,P1,P2,image_size,rms`，以及 `rotation_deg`（输入帧要先转的角度；旧 v4 为 90，fpc_down 新标定为 0；当前 `data/calib/*.npz` 已替换为 fpc_down，旧 v4 备份为 `*.v4_*.npz.bak`，不要再给新采集加 `--rotate`；管线与 `check_calib` 自动读）；
- 详细字段见 [docs/interfaces.md](docs/interfaces.md)。

## 8. 目录

```text
macos-pc/
├── pc/
│   ├── receive/        # ZMQ/回放统一帧对来源 + 在线管线
│   ├── calib/          # 单目→双目、stereoRectify、极线检查
│   ├── rectify/        # remap 去畸变 + 极线校正
│   ├── stereo/         # SGBM（ROI/scale）、右目视差、ONNX 适配器
│   ├── fuse/           # LR + 纹理门控 + SGBM 优先路由
│   ├── detect/         # YOLO / 彩色连通域
│   ├── objects/        # 框内中位视差、地面约束、3D 中心
│   ├── depth/          # Z=fB/d、体素点云、PLY
│   ├── ros2/           # PointCloud2/Depth/CameraInfo/Objects 节点
│   ├── validate/       # 误差、覆盖率、压缩、运行资源、报告
│   └── pipeline.py     # 端到端编排
├── shared/             # SDP1、配置、统计、合成场景、同步仿真
├── tools/              # run_demo / check_calib / rescale_record / synth_calib_views / check_docs
├── configs/            # default / pc / pc_macos / pc640（640 实时档）
├── ros2/               # RTAB-Map / Nav2 参数与 launch
├── docs/               # 接口、验收、阶段三、macOS/Docker、ros2_macos、runbook
└── tests/              # PC 侧 unittest
```

## 9. 关键设计

1. **SGBM 优先，不做平均**：融合后的每个像素都有 `source`（SGBM / learned / invalid）；学习型只在 SGBM 失效或低置信时补位。
2. **度量从标定来**：`B=‖T‖`、`f=P1[0,0]`、`cx/cy` 都从标定文件读，不假设 83 mm。
3. **视差范围跟着最近深度走**：默认 96；设 `sgbm.min_depth_m` 后按 `f·B/Z` 自动取 16 的倍数（640 档 0.5 m → 80，1640 档 → 208）。
4. **地面约束默认开启**：平面支撑物体用 RANSAC 修正 `Y`，但报告同时保留无约束数字，方便对照。
5. **体素 0.03 m**：点云进 ROS/Foxglove 前先降采样，避免带宽和渲染压力。
6. **TSDF 可选**：需要 Open3D + 外部位姿，不作为主线依赖。

## 10. 已知限制

- 温度漂移与长期刚性（M2 预紧下 PLA/PETG 蠕变）未验证；标定只代表当前这一副装配；
- 动态同步依赖线程采集 + 最近帧配对；极低光/高动态范围下 30 ms 门限仍可能丢帧；旧串行采集的 P 环问题已修，历史数据见 [动态实时档](docs/live_tuning.md)；
- 640 实时档牺牲精度：远处 1 px 视差约 10 cm，精细测量仍用 1640；
- 学习型匹配器未实测（Mac 没有 onnxruntime），不能拿预下载 ONNX 当性能证据；
- YOLO 权重不随仓库分发、Mac 未装 ultralytics，彩色连通域只验证链路；
- ROS 2 在 Mac 上已验证发布（robostack + Foxglove），但 rviz2/RTAB-Map/Nav2 没有本机环境；
- Docker 的 amd64 镜像是历史基线且 tar 已删；容器无 GPU，不能代表 Mac 原生或 RTX 性能；
- Mac CoreML 数字不能等同 RTX 3060 TensorRT。

## 11. 文档

| 内容 | 位置 |
|---|---|
| 项目状态/决策/踩坑 | [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) |
| 接口/坐标/消息 | [docs/interfaces.md](docs/interfaces.md) |
| 点云 ROR/SOR 离线 A/B | [docs/pointcloud_filters.md](docs/pointcloud_filters.md) |
| Mac 首次搬运与执行 | [docs/PC_MACOS_START.md](docs/PC_MACOS_START.md) |
| macOS / Docker 设计 | [docs/macos_docker.md](docs/macos_docker.md) |
| ROS 2 / Foxglove / RTAB-Map / Nav2 | [docs/ros2_foxglove.md](docs/ros2_foxglove.md) |
| 阶段三学习型对照 | [docs/stage3.md](docs/stage3.md) |
| 验收映射 | [docs/acceptance.md](docs/acceptance.md) |
| 文档体检 | `make check-docs`（`tools/check_docs.py`）：校验 md 里引用的本地路径、`python -m` 模块与 make 目标是否存在 |
| macOS 上的 ROS 2（robostack） | [docs/ros2_macos.md](docs/ros2_macos.md) |
| 640 实时档 / 浏览器预览 | [docs/runbook.md](docs/runbook.md) §3.3–3.4 |
| Pi↔PC 联调 | [docs/runbook.md](docs/runbook.md) |
| 链路预算（raw vs 压缩；含历史 640×640 假设） | [docs/transport.md](docs/transport.md) |
| Pi 边缘端 | [pi5-stereo-perception-edge](https://github.com/zmmmawzfl/pi5-stereo-perception-edge) |

## 12. 模型与许可

模型权重**不随仓库分发**（`models/` 已 gitignore）：

- YOLOv8n：Ultralytics，AGPL-3.0；
- Fast-FoundationStereo ONNX：NVIDIA Open Model Agreement（研究/评估用途）。

使用前请自行下载并确认许可；仓库代码的 License 尚未指定。
