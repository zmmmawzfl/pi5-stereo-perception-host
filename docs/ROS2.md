# ROS 2 与 Foxglove

把 Host 的点云、深度、校正左图和物体 JSON 接到 ROS 2，并用 Foxglove 看 3D。这里写 macOS + robostack Humble 的参考路径；Nav2/RTAB-Map 只有配置，没有运行期验收。

## 启动节点

前提：Edge 已在 `tcp://<EDGE_IP>:5555` 推 640×480 双目流，`data/calib/stereo_calib_640.npz` 是当前支架的标定。

Host 终端 A、B 使用同一个 ROS 环境和 `ROS_DOMAIN_ID`：

```bash
micromamba activate ros
cd pi5-stereo-perception-host
```

终端 A：一个节点同时发布 ROS 话题和二维预览，不要再起 `pc.receive.live`。

```bash
python -m pc.ros2.pointcloud_node \
  --config configs/pc640_live.yaml --calib data/calib/stereo_calib_640.npz \
  --endpoint tcp://<EDGE_IP>:5555 --cloud-colors packed-rgb --publish-hz 30 \
  --preview-port 8080
```

节点只订阅一次 Pi 流，每对图只算一次；预览每对都更新，ROS 按配置频率取最新结果，慢时替换待发帧，不补发。动态档用 30 Hz 上限；30 Hz 是上限，不是保证值，实际会被点云打包和订阅端消费速度限制。

终端 B：bridge 只绑回环。

```bash
ros2 run foxglove_bridge foxglove_bridge --ros-args \
  -p address:=127.0.0.1 -p port:=18765
```

不要省略 `address`，bridge 默认监听所有网卡。

## 话题

| 话题 | 类型 | 说明 |
|---|---|---|
| `/stereo/points` | `sensor_msgs/PointCloud2` | 全景点云；默认独立 r/g/b；`packed-rgb` 是 `rgb:UINT32`，point_step 16 |
| `/stereo/depth` | `sensor_msgs/Image` (16UC1) | 毫米，0 无效 |
| `/stereo/left/image_rect` | `sensor_msgs/Image` (bgr8) | 校正左图 |
| `/stereo/left/camera_info` | `sensor_msgs/CameraInfo` | 校正后内参，D=0 |
| `/stereo/objects` | `std_msgs/String` | JSON：框、3D 中心、深度源、覆盖率、耗时；每个 object 带 `reliable/reliability` 与深度离散度 |
| `/stereo/motion_mask` | `sensor_msgs/Image` (mono8) | 仅 `motion.enabled=true` 时发布 |
| `/stereo/obstacle_points` | `sensor_msgs/PointCloud2` | 可选；`pointcloud.publish_obstacle_cloud=true` 时发布，去掉不可靠物体框内的点，给 Nav2 用；`/stereo/points` 仍是全景点云 |

QoS 是 sensor data（best effort）。点云、图像和 `CameraInfo` 的 `frame_id=camera_left_optical`，这是光学系：X 向右、Y 向下、Z 向前，单位米。`camera_left` 是机体系：X 向前、Y 向左、Z 向上；两者不能混用。

launch 发布两段静态 TF：`base_link -> camera_left`（安装位置/姿态）和 `camera_left -> camera_left_optical`（固定旋转）。`optical_frame` 同时会传给节点作为点云/图像的 `frame_id`，不要只改 TF 不改话题。它不发布 `odom/world -> base_link`，那一段由机器人底盘或定位节点负责。接 Nav2 时要显式给真实安装外参，例如：

```bash
ros2 launch ros2/launch/stereo_perception.launch.py \
  parent_frame:=base_link \
  camera_x:=0.10 camera_y:=0.00 camera_z:=0.45 \
  camera_yaw:=0.0 camera_pitch:=0.0 camera_roll:=0.0
```

这些数值必须按实际安装测量，不能沿用示例；默认全零只适合临时看点云。TF 不对时 Nav2 的高度过滤和代价地图都会错。改完后先验证：

```bash
ros2 run tf2_ros tf2_echo base_link camera_left_optical
```

## Foxglove

1. 显示机建 SSH 隧道：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8080:127.0.0.1:8080 \
  -L 127.0.0.1:18765:127.0.0.1:18765 <USER>@<HOST_IP>
```

2. bridge 3.6.3 只接受 `foxglove.sdk.v1`；Studio 1.87.0 只请求 `foxglove.websocket.v1`，两者不直接兼容。Studio 先在显示机开只读中继：

```bash
python3 -m tools.foxglove_readonly_relay --listen-port 18766 --upstream-port 18765
```

中继只转 `/stereo/points` 的订阅和消息，不转图像/深度/TF，也不接受发布。它只依赖 `websockets` 15.x。

3. 打开显示机上的 Studio 静态站，选 Foxglove WebSocket：支持 sdk.v1 的客户端连 `ws://127.0.0.1:18765`，Studio 1.87 连 `ws://127.0.0.1:18766`。

4. 导入 [`stereo_foxglove_layout.json`](../ros2/config/stereo_foxglove_layout.json)。`/stereo/points` 的颜色字段选 `rgb`、模式 **BGR (packed)**、点大小 3、Decay 0。不要选 RGBA/BGRA：最高字节是 0，会透明。

如果点位置对、颜色红蓝反了，先查发布参数和 `fields` 里是不是 `rgb@12:UINT32`；把三个独立字段直接改名成 `rgb` 会交换红蓝。

## RTAB-Map / Nav2

`ros2/config/rtabmap.yaml` 和 `nav2_obstacle.yaml` 只是参数片段，尚未做运行期验收。两个已知问题：

- 安装外参还没有实测，launch 的 `camera_x/y/z/yaw/pitch/roll` 默认仍是零；TF 链本身已经区分 `camera_left` 和 `camera_left_optical`，不要再把光学系点云直接当机体系；
- 点云发布频率由 `pointcloud.publish_rate_hz` 控制，动态档是 30 Hz 上限；它仍是单帧局部观测，不是全局地图；RTAB-Map 的闭环/定位没有验收。

在补上真实外参和运行期测试之前，不要把这两份配置当成可用的导航链路。
