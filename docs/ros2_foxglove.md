# ROS 2 / Foxglove / RTAB-Map / Nav2 接入

目标：把 PC 端管线输出接到机器人感知消费链，而不是做高保真建模。

```
ZMQ/回放 → 校正 → SGBM（现役 640 自动取 80 视差） → 融合 → 检测/聚合
        → 深度图 + 彩色点云(体素 0.03 m) → ROS 2 话题 → Foxglove / Nav2 / RTAB-Map
```

<a name="mac-start"></a>

## 1. Mac：启动 640 发布节点与 bridge

> **2026-12-03 重标后**：当前 `stereo_calib_640.npz` 是 `fpc_down` + rotation 0（RMS 0.204 px / B 79.993 mm），可用于新采集；旧 v4 备份为 `stereo_calib_v4_640.npz.bak`，只用于旧 v4 录制回放。

现役 Mac 使用原生 ROS 2 Humble，不需要 Docker。前提：Pi 在 `tcp://10.42.0.1:5555` 推送 640×480 双目流。使用当前 fpc_down 标定 `data/calib/stereo_calib_640.npz`：`rotation_deg=0`，输入 640×480 直接校正，不要再手动旋转。只有回放旧 v4 录制时才用备份 `stereo_calib_v4_640.npz.bak`（rotation 90）。

**Mac 终端 A、B 各执行一次**（Bash；两窗口使用同一 ROS 环境和 `ROS_DOMAIN_ID`）：

```bash
export MAMBA_ROOT_PREFIX="$HOME/stereo/mamba"
eval "$("$HOME/stereo/bin/bin/micromamba" shell hook -s bash)"
micromamba activate ros
cd "$HOME/stereo/releases/640-bgr-20261129/macos-pc"
```

**终端 A — 同一个节点发布 ROS 话题并提供二维预览**。先用 `python -m pc.ros2.pointcloud_node --help` 确认当前发布目录含 `--preview-port`，不要再开 `pc.receive.live`：

```bash
python -m pc.ros2.pointcloud_node \
  --config configs/pc640.yaml --calib data/calib/stereo_calib_640.npz \
  --endpoint tcp://10.42.0.1:5555 --cloud-colors packed-rgb --publish-hz 10 \
  --preview-port 8080
```

开启预览后，Mac 只订阅一次 Pi 帧流，每个收到并配对的左右图只计算一次；每对处理结果都更新预览。ROS 独立地按 `--publish-hz 10` 的上限取**最新**结果发布，慢时替换待发帧，不阻塞预览、不积压补发。10 Hz 不是保证值，也不是浏览器帧率。若只要旧 ROS 发布路径，省略 `--preview-port`（默认 0，关闭）；依赖独立 `r/g/b` 的程序可省略 `--cloud-colors` 或传 `separate`。无相机回放见[原生 ROS 2 手册](ros2_macos.md)。

<a name="shared-preview"></a>

**二维画面**：在 Mac 打开 `http://127.0.0.1:8080/`，从其他授权显示机观看则先建第 3 节的隧道。节点默认只监听回环。`/stats.json` 中 `pair_id` / `processed_pairs` / `fps` 是已处理的输入对；`ros_pair_id` / `ros_pairs` / `ros_fps` 是节点已发布的进度，不是下游订阅器的实收率。

默认深度伪彩按每帧有效深度的 2–98 分位自适应。需要跨帧比色时，在同一命令末尾加 `--preview-depth-range .5 4`（米）：0.5 m 以下和 4 m 以上的有效值显示为对应端点色，无效仍是黑色。它只改预览色标，不裁剪 ROS 深度或点云，也不改变双目测距范围或精度。

**终端 B — bridge 3.6.3 只绑定 Mac 回环**：

```bash
ros2 run foxglove_bridge foxglove_bridge --ros-args \
  -p address:=127.0.0.1 -p port:=18765
```

不要省略 `address`：[bridge 默认监听所有网卡](https://docs.ros.org/en/humble/p/foxglove_bridge/)。下面的显示机通过 SSH 访问，不需要开放 Mac 的 bridge 端口。

## 2. 话题

| 话题 | 类型 | 说明 |
|---|---|---|
| `/stereo/points` | `sensor_msgs/msg/PointCloud2` | 默认独立 `r/g/b:UINT8`；演示用 `rgb:UINT32`（packed）；两者 `point_step=16`，见[字段契约](interfaces.md) |
| `/stereo/left/image_rect` | `sensor_msgs/Image` (bgr8) | 校正左图，供可视化/回环 |
| `/stereo/depth` | `sensor_msgs/Image` (16UC1) | 深度，单位 mm，0=无效 |
| `/stereo/motion_mask` | `sensor_msgs/Image` (mono8) | 静态运动掩码，0/255；仅 `motion.enabled=true` 时发布 |
| `/stereo/left/camera_info` | `sensor_msgs/CameraInfo` | 校正后内参（D=0），RTAB-Map 需要 |
| `/stereo/objects` | `std_msgs/String` | JSON：2D 框、3D 中心、`depth_source`、覆盖率、耗时 |

QoS 为 sensor data（best effort）。点云 `header.frame_id=camera_left`，X 向右、Y 向下、Z 向前，单位米。原生布局显示同一 `camera_left` 坐标系，不需要 `/tf`。只有改用 `world` 或 `base_link` 才需要与真实安装一致的变换。

<a name="viewer-connect"></a>

## 3. 显示机：连本地 WebSocket，导入 3D 布局

1. **授权显示机，终端 C**：把二维预览和三维数据分别转发到本机，保持隧道运行。若显示机就是这台 Mac，则无需 SSH。

   ```bash
   ssh -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:8080:127.0.0.1:8080 \
     -L 127.0.0.1:18765:127.0.0.1:18765 mac@10.42.0.190
   ```

   二维画面打开 `http://127.0.0.1:8080/`；它不是 Foxglove 页面。不看二维时可省略 8080 转发。备用 Mac 地址为 `192.168.31.111`，仅在已授权且可达的网络上替换 SSH 目标。

2. **按客户端选一个端口**。现场的 bridge 3.6.3 只接受 `foxglove.sdk.v1`；Studio 1.87.0 只请求 `foxglove.websocket.v1`。两者直接握手失败，并不会自动选对。

   | 客户端 | 本地连接地址 | 条件 |
   |---|---|---|
   | 已确认支持 `foxglove.sdk.v1` 的客户端 | `ws://127.0.0.1:18765` | 直连隧道，无需中继 |
   | 本机运行的 Foxglove Studio 1.87.0 | `ws://127.0.0.1:18766` | 先在显示机开终端 D，从 `macos-pc` 仓库根运行下面的只读中继 |

   ```bash
   python3 -m tools.foxglove_readonly_relay --listen-port 18766 --upstream-port 18765
   ```

   [只读中继](../tools/foxglove_readonly_relay.py)不需要 ROS；唯一第三方依赖是 `websockets` 15.x。缺少时，在显示机的独立 Python 环境中执行 `python3 -m pip install 'websockets>=15,<16'`。中继只转发 `/stereo/points` 的订阅和消息，不转图像、深度、TF，也不接受发布或服务调用。

3. **打开显示机已部署的可信 Studio 1.87.0 静态站**，例如 `http://127.0.0.1:18767/`（以静态服务器给出的端口为准）。这是网页地址，18765/18766 是 WebSocket 数据端口。前端不随本仓库安装；只用允许上述回环 WebSocket 的本地页面，浏览器不要向公网发送画面或点云。不要把录制目录、仓库或家目录设成站点根。

4. 在 Studio 中选 **Open connection → Foxglove WebSocket**，输入第 2 步对应的 `ws://` 地址。再选 **Layouts → Import from file…** 导入显示机上的[原生布局 stereo_foxglove_layout.json](../ros2/config/stereo_foxglove_layout.json)。应看到固定 `camera_left` 的 3D 面板；`/stereo/points` 勾选，颜色字段 `rgb`、颜色模式 **BGR (packed)**、点大小 3、Decay 0。**不要用 BGRA/RGBA**：本项目最高字节为零，作为 alpha 会透明。

若点的位置正确但颜色错误，先查发布参数及 `fields` 是否有 `rgb@12:UINT32`：把默认的三个字段直接改名或别名为 `rgb` 会交换红蓝。若握手失败，先查客户端子协议与端口。演示结束后，在各自终端按 Ctrl-C 停止本次启动的服务和隧道。

<a name="release03-result"></a>

### release03 实机结果（2026-11-29）

这次旧版分进程对照同时运行独立 `live` 预览和 ROS 节点，并非上面共享节点的性能结果。沿用原 v4 双目支架和 640 标定：Pi 通过有线网络送帧，Mac M2 计算并发布 ROS 2 消息，Pi 的 Chrome 通过只读中继在真正的 Studio 1.87.0 原生 3D 面板显示点云。

| 观测位置 | 本次结果 |
|---|---|
| Mac ROS 订阅器 | 点云、左图、深度、CameraInfo、对象各收到 **372 条**。按点云首末到达时间计算，`(372−1)/(t末−t首)` 为 **9.24 Hz**；10 Hz 是配置上限。 |
| Pi 上的 Studio | 单次 WebGL 点绘制最多 **15,614 点**，不是所有帧的固定点数。 |
| 采集、发送与预览 | Pi 采集层丢 1，发送队列丢 6；预览处理 120 对，ID 0–126 中缺 7 个。三者统计口径不同，不能据此断言全链零丢帧或把这些计数相加。 |

原始日志与点云留在 Pi；两台项目机器保留验收摘要和一张面板截图，均不随源码上传。此结果验证本次点云显示，不代表深度精度或导航验收。

## 4. RTAB-Map（可选，低频建图/定位）

参数在 [`ros2/config/rtabmap.yaml`](../ros2/config/rtabmap.yaml)：`Rtabmap/MemoryThr=300`
（200–500 区间）、`Rtabmap/DetectionRate=1.0`、栅格 0.05 m，不追高保真网格。

```bash
ros2 launch rtabmap_ros rtabmap.launch.py \
    rgb_topic:=/stereo/left/image_rect \
    depth_topic:=/stereo/depth \
    camera_info_topic:=/stereo/left/camera_info \
    frame_id:=camera_left \
    approx_sync:=true \
    rtabmap_args:="--delete_db_on_start" \
    params_file:=$PWD/ros2/config/rtabmap.yaml
```

若你的 `rtabmap_ros` 版本没有 `params_file` 参数，改成
`rtabmap_args:="--params $PWD/ros2/config/rtabmap.yaml"`，或把 YAML 的
`rtabmap.ros__parameters` 直接并进 launch 的 Node parameters。

注意：深度图与左图必须同一时刻、同一校正坐标系；节点已按同一 `stamp` 发布。
如果 RTAB-Map 报同步失败，先检查 `camera_info` 的 K/P 与深度图尺寸一致。

## 5. Nav2 代价地图

把 [`ros2/config/nav2_obstacle.yaml`](../ros2/config/nav2_obstacle.yaml) 的 obstacle layer
合并进 local costmap。它直接消费 `/stereo/points`，`max_obstacle_height=2.0`、
`raytrace_max_range=5.0`；点云已经体素化，不要再叠一层高密度滤波。

导航用占据栅格/OctoMap，不用 TSDF 网格；TSDF 只在离线扩展里出现。

## 6. 历史记录与其他环境

- 2026-11-28 的 Mac 快照：robostack Humble（当时 189 包）曾从真实相机流发布约 2500 点/帧、5 Hz；8765 的记录只说明当时的 bridge 可握手，不是本次 10 Hz 演示的渲染或吞吐结果。
- Ubuntu 的 `source /opt/ros/humble/setup.bash` 不适用于本机的 Mac 原生 ROS 环境。Mac 的 `ros2 topic list` 可加 `--no-daemon`；DDS 用默认 CycloneDDS。详见[原生安装](ros2_macos.md)。
- Docker 是 CPU 接口验证备选，不代表 Mac 原生速度。仓库 Compose 默认映射 `8765:8765`，并非仅回环，不要用这个映射公开运行 bridge；本演示使用第 1 节原生回环路径。RTAB-Map、Nav2 的配置不是其运行验收。
