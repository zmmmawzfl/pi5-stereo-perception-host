# ROS 2 与 Foxglove

把 Host 的点云、深度、校正左图和物体 JSON 接到 ROS 2，并用 Foxglove 看 3D。这里写 macOS + robostack Humble 的参考路径；Nav2 已在 bench（假底盘）上跑通闭环，真实底盘、定位和安装外参仍未验收。

## ROS 2 环境（macOS arm64）

2026-12-13 在 Mac 上用 RoboStack Humble 实测：

```bash
mkdir -p $HOME/micromamba && cd $HOME/micromamba
curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xj bin/micromamba
export MAMBA_ROOT_PREFIX=$HOME/micromamba
~/micromamba/bin/micromamba create -n ros -c conda-forge -c robostack-staging \
  ros-humble-desktop ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-xacro ros-humble-robot-state-publisher ros-humble-tf2-tools pyzmq
eval "$(~/micromamba/bin/micromamba shell hook -s bash)"
~/micromamba/bin/micromamba activate ros
```

这台 Mac 上 `ros2` CLI 的 daemon 有时发现不到节点，bench 全程加 `ROS_LOCALHOST_ONLY=1`，并用 `ros2 node list --no-daemon` 检查：

```bash
export ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
```

跨机接 Pi 时不要设 `ROS_LOCALHOST_ONLY=1`，或者只在 Host 本机 ROS 侧使用、另走 ZMQ。

## bench 闭环（无底盘）

Nav2 要闭环，至少需要两段：

- **odom**：底盘/定位告诉 Nav2 `odom -> base_link` 的位姿和速度；没有它，代价地图和控制器不知道机器人在哪。
- **Host→Pi 控制回传**：Nav2 算出 `/cmd_vel`，Host 把它送回 Pi，Pi 再驱动电机；没有它，Nav2 只是在自言自语。

没有底盘时，`pc.ros2.fake_base` 用积分模拟 `/odom` 和 `odom -> base_link`，让 planner/controller/BT 真正跑起来；`pc.ros2.cmd_vel_bridge` 把同一份 `/cmd_vel` 通过 ZMQ 发给 Pi 的 `pi.tools.cmd_vel_sink`（仅校验/记录，用于 bench）或 `pi.tools.cmd_vel_drive`（AT8236 双路电机驱动，默认 dry-run）。两者可以同时开：一个负责 bench 运动，一个验证回传链路。

终端 A：

```bash
micromamba activate ros
cd pi5-stereo-perception-host
ros2 launch ros2/launch/nav2_bench.launch.py
```

终端 B：

```bash
python -m tools.nav2_goal 1.0 0.0
python -m tools.nav2_goal 3.0 2.0
```

带 Pi 回传：

```bash
# Mac
ros2 launch ros2/launch/nav2_bench.launch.py start_bridge:=true \
  bridge_endpoint:=tcp://<PI_IP>:5560

# Pi：仅验证回传链路（不驱动电机）
cd pi5-stereo-perception-edge
.venv/bin/python -m pi.tools.cmd_vel_sink --bind tcp://0.0.0.0:5560

# 或接真实 AT8236（默认 dry-run 只记录；真实输出需 configs/drive/motor_at8236.yaml
# 设 enable_motors: true、--backend lgpio、--enable 三条件，且先架空车轮）
.venv/bin/python -m pi.tools.cmd_vel_drive --bind tcp://0.0.0.0:5560 --backend dry
```

`cmd_vel_sink` 与 `cmd_vel_drive` 都默认只绑定 `tcp://127.0.0.1:5560`（仅本机）；跨机部署必须像上面这样显式传
`--bind tcp://0.0.0.0:5560`，并确保只监听可信网络。`cmd_vel_drive` 的真实输出联锁、引脚/真值表、看门狗/斜坡/限幅与安全操作顺序见 Edge 的
[MD-AT8236 V1.0 双路电机驱动](https://github.com/zmmmawzfl/pi5-stereo-perception-edge/blob/main/docs/motor_drive.md)（接线图 `docs/images/motor_at8236_wiring.png`、全部 GPIO 总图 `docs/images/gpio_all_wiring.png`、总表 `docs/gpio_wiring.md`；2026-12-31 已完成首次低占空比点动与霍尔诊断，编码器软件仍未读取，无速度闭环/里程计）。

已验收（2026-12-13，**当时**旧热点 IP Mac `10.42.0.190` / Pi `10.42.0.1`）：`tools.nav2_goal 1.0 0.0` 和 `3.0 2.0` 都返回 status 4；`/cmd_vel` 峰值 0.26 m/s、1.0 rad/s；Pi sink 收到 223 条非零/零指令，看门狗在停发后打印 stop。

限制：地图是静态 `ros2/maps/bench_map.yaml`；`map -> odom` 默认是固定 TF（`map_to_odom:=false` 可关闭，交给可选语义 SLAM 节点或 AMCL/VIO 发布）；没有 AMCL/VIO；`fake_base` 不是电机；`cmd_vel_sink` 只校验和记录，不驱动硬件。真实底盘接入时保留 `/cmd_vel`、`/odom`、`odom -> base_link` 和超时停车契约，用 `cmd_vel_drive` 接 MD-AT8236 V1.0（真实验证前保持 dry-run），并把 `fake_base` 换成真实里程计/编码器或 VIO。

### 真实感知接入 local_costmap（2026-12-17 bench）

用 Pi 在线流验证 `/stereo/obstacle_points` 真的进入 `nav2_bench` 的局部代价地图：

```bash
# Mac，已 source ROS；Pi 端先起 pi.service（30 fps）
cd pi5-stereo-perception-host
export ROS_LOCALHOST_ONLY=1
ros2 launch ros2/launch/nav2_bench.launch.py
ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 base_link camera_left
ros2 run tf2_ros static_transform_publisher 0 0 0 -0.5 0.5 -0.5 0.5 camera_left camera_left_optical
python3 -m pc.ros2.pointcloud_node --config configs/pc640_live.yaml \
  --calib data/calib/stereo_calib_640.npz --endpoint tcp://<Pi-IP>:5555 \
  --publish-hz 30 --frame-id camera_left_optical --no-images
python3 -m tools.check_nav2_costmap --expect-occupied
```

`tools.check_nav2_costmap` 只订阅 `/stereo/obstacle_points` 与 `/local_costmap/costmap`，打印点数、范围、free/unknown/lethal/inscribed/inflated 计数；`--expect-occupied` 在无点云或无 `occ>=50` 格时返回 5。

2026-12-17 实测（**当时** Mac `10.42.0.190`，Pi 在线 30 fps）：

- 有感知：`/stereo/obstacle_points` 约 85.7k 点；局部代价地图 60×60、0.05 m，`lethal=53 / inscribed=416 / inflated=632 / occ>=50=917`，占用范围 x 0.03–1.53 m。
- 去掉 pointcloud 节点、重启同一套 Nav2：`free=3600`，`lethal/inscribed/inflated/occ=0`。
- goal (1.0, 0.0)：有感知 status 4，终点 (0.752, 0.0005)，132 条 `/cmd_vel`，最大线速度 0.137 m/s；无感知 status 4，终点 (0.766, 0.0)，70 条，最大线速度 0.26 m/s。点云让控制器因近处真实障碍减速，goal 仍在容差内成功。
- `tf2_echo map camera_left_optical` 确认 `camera_left_optical` 到 `base_link` 的映射：`x_b=z_o, y_b=-x_o, z_b=-y_o`。

限制：仍是 `fake_base` + 静态地图；安装外参全零未实测；实时场景含移动人手/杂物，不是固定数据集；局部代价地图只有 3×3 m，1.73 m 墙在窗口边缘之外，主要看到近处物体。真实底盘、AMCL/VIO 仍未验收。

### 浏览器查看 Nav2 bench（nav2_viewer）

在 Mac 已 source ROS 的终端里，先启动 Pi 流、静态 TF、`pc.ros2.pointcloud_node` 和
`nav2_bench`，再开一个终端运行：

```bash
cd pi5-stereo-perception-host
python3 -m tools.nav2_viewer --host 0.0.0.0 --port 8090
```

本机打开 `http://127.0.0.1:8090/`，同网段设备打开 `http://<Mac_IP>:8090/`。
页面每 100 ms 拉取一次 `/api/state`，显示静态地图、`/local_costmap/costmap`、
`/stereo/obstacle_points`、`/odom` 位姿、`/plan`、`/local_plan`、`/cmd_vel` 和目标状态；
若启动了可选语义 SLAM 节点（`pc.ros2.semantic_slam_node`，见“语义 SLAM”一节），页面还会每
250 ms 拉取 `/api/semantic`，叠加 `/semantic/grid` 语义栅格（紫红格）与 `/semantic/landmarks`
路标（静态实心彩点、暂定半透明、动态灰叉），并显示语义路标计数与 `map→odom` 偏移；
未启动该节点时这两行显示 `-`、图层为空，不影响原有显示与给 Nav2 发目标。
页面按钮通过 `POST /api/goal` 给 `navigate_to_pose` 发目标，`POST /api/cancel` 取消，
并带有 8080 实时双目预览链接。`tools/nav2_viewer.py` 需要 ROS 2 环境（rclpy/nav2_msgs）；
纯函数不依赖 ROS，测试见 `tests/test_nav2_viewer.py`。仍然只适用于当前 bench：
`fake_base` + 静态地图 + 零外参，不是真实底盘/AMCL/VIO。

### 一键启动/停止（Mac）

Edge 端先启动 Pi 推流（Edge 仓库 `scripts/start_service.sh`），然后在 Mac 仓库执行：

```bash
./tools/start_nav2_demo.sh
```

脚本会检查 `ros2`/`python3`/配置/标定，并用 `nice -n -20`（有 `caffeinate` 时附加防休眠）后台启动
`pointcloud_node`、`base_link -> camera_left`、`camera_left -> camera_left_optical`、
`nav2_bench.launch.py`；PID 文件、日志在 `/tmp/nav2_demo`，重复启动会拒绝。
**Nav2 网页 viewer（`tools.nav2_viewer`，8090）默认关**；要时设 `WITH_VIEWER=1`（它订阅很多话题并推网页，完整栈有额外 CPU 开销）。默认浏览器只看 `http://<Mac_IP>:8080/`（预览），`WITH_VIEWER=1` 时再打开 `http://<Mac_IP>:8090/`（Nav2）。
`<Mac_IP>` 会随网络变化：2026-12-23 为 `192.168.31.61`（Pi `192.168.31.136`），2026-12-27 直连热点为 Mac `10.42.0.190` / Pi `10.42.0.1`；2026-12-28 Pi 仅 wlan0 `192.168.31.136`、eth0 未连、Mac 离线。启动前在 Mac/Pi 上 `hostname -I` 确认，并可用 `PI_ENDPOINT=tcp://<Pi-IP>:5555` 覆盖默认端点。
停止：`./tools/stop_nav2_demo.sh`；也可用 `make nav2-start` / `make nav2-stop`。
可用环境变量：`PI_ENDPOINT`、`IMU_ENDPOINT`、`PREVIEW_PORT`、`VIEWER_PORT`、`CONFIG`、`CALIB`、`ROS_SETUP`、`NICE_LEVEL`、`PUBLISH_HZ`、`WITH_VIEWER`。
`WITH_VIEWER=1` 才启动 Nav2 网页 viewer（默认关）。可选语义/IMU（默认全关，保持原启动内容与性能）：`WITH_SEMANTIC=1` 额外启动 `pc.ros2.semantic_slam_node`；`WITH_IMU=1` 额外启动 `pc.ros2.imu_node`（连 `IMU_ENDPOINT`，默认 `tcp://10.42.0.1:5561`；Pi 侧需先起真实或 synthetic `pi.tools.imu_stream`），否则语义节点以 `--no-imu` 只用 odom；`SEMANTIC_MAP_TO_ODOM=1` 让语义节点发布 `map->odom` 并自动给 `nav2_bench` 传 `map_to_odom:=false`。例：

```bash
WITH_SEMANTIC=1 WITH_IMU=1 ./tools/start_nav2_demo.sh
```

交互式控制台（持续运行，菜单里可选择启动/停止/重启/查看状态/打开网页/查看日志；菜单 8/9 分别是带 IMU 和仅 odom 的语义 SLAM 启动）：

```bash
./tools/nav2_demo_menu.sh
```

按 `q` 退出菜单；退出后后台进程保持运行，需要停止时用菜单里的“停止全部”或 `./tools/stop_nav2_demo.sh`。

### 预览里的 3D 点云

`pointcloud_node` 的浏览器预览默认现在是三格：校正左图 + 深度 + 3D 点云面板
（`--preview-cloud` 默认开；需要节省 CPU 时传 `--no-preview-cloud` 关闭）。
点云优先复用 ROS 发布线程刚算出的同一帧结果，避免在预览线程重复计算；
没有 ROS 点云订阅者时由预览线程按配置的 `pointcloud.stride` / `voxel_size_m` 计算。
预览面板的尺寸随第三格变宽；浏览器预览地址仍是 `http://<Mac_IP>:8080/`。

## 真实部署路线（规划）

当前 bench 是 `fake_base` + 合成静态地图 + 零相机外参。以后接真实底盘时，可以按下面三种模式逐步切换，
不需要一次全部实现：

1. **先建图，再定位导航（推荐）**
   - 建图阶段：用遥控（teleop）或探索（frontier/SLAM）带真实底盘和相机在环境里慢速走一圈，由 SLAM
     （立体/RGB-D 可用 RTAB-Map，激光可用 slam_toolbox 等）生成 2D 占据栅格地图，保存为
     map_server 使用的 PGM + YAML 地图文件。
   - 地图稳定后：用 `map_server` 加载这张地图，接入真实里程计/IMU 或 VIO，并运行定位
     （AMCL/VIO/RTAB-Map localization）；确认 `map -> odom -> base_link` 连续、定位不漂移后，
     再允许在 `map` 坐标系下发 Nav2 目标。
   - Nav2 的全局规划使用这张静态地图；局部代价地图继续订阅真实的
     `/stereo/obstacle_points` 做近处避障。地图没稳定前只允许遥控/建图，不切到 map 目标闭环。
2. **在线 SLAM（边跑边建图）**
   - 不提前建图，由 SLAM 实时提供地图和 `map -> odom`，地图稳定后再下发 map 目标；
     适合未知环境，但计算量更大，长期一致性要单独验收。
3. **无地图局部导航**
   - 只使用实时局部代价地图做避障/跟随或局部控制，不下发 `map` 坐标系里的远距离全局目标。

真实上线前还缺：真实底盘的里程计/编码器或 IMU、实测相机安装外参、真实环境地图（或在线 SLAM）、
以及 AMCL/VIO/RTAB-Map 的定位验收。现有 bench 的假底盘和合成地图不能代表真实定位精度。

## 启动节点

前提：Edge 已在 `tcp://<EDGE_IP>:5555` 推 640×480 双目流，`data/calib/stereo_calib_640.npz` 是当前支架的标定（现有 npz 来自 fpc_down 布局；换成 v6.3.3 支架或移动相机后需按 Edge 文档重录重标，见 [标定采集](calibration_capture.md)）。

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

节点只订阅一次 Pi 流，每对图只算一次。预览合成/JPEG 编码在独立 `PreviewWorker` 线程
（队列深度 1，只保留最新待渲染帧，不阻塞接收）；`--opencv-threads` 默认 4（完整 OpenMP OpenCV 构建已验证 4 线程；
GCD 下 2/4 等价；`pc.receive.live` 多路并发仍保持自己的线程默认）。ROS 发布线程按配置频率取最新结果，慢时替换待发帧，不补发；
没有订阅者的话题不打包/不发布大消息（订阅者出现后的下一帧自动恢复）。动态档用 30 Hz 上限；
30 Hz 是上限，不是保证值，实际会被点云打包和订阅端消费速度限制。预览性能与延迟报告见
[`docs/latency_optimization.md`](latency_optimization.md)。

接收端默认开启 `drain_latest`：每次唤醒清空 ZMQ 已到达积压，只把最新完整帧对交给配对
（旧帧计入 `/stereo/objects` 同目录的 `pairing.discarded`；`--no-drain-latest` 可关闭，
`record_pairs` 默认无损）。因此当节点/宿主机消费慢于 Pi 30 fps 时，显示的是接近当前时刻的帧，
而不是几百毫秒到秒级的旧帧。若点云只用于导航、不需要 5 mm 稠密预览，可改用可选
`configs/pc640_nav.yaml`（0.03 m 体素、stride 2、4 m 截断，其余与 `pc640_live.yaml` 相同）。

Pi 侧相机同步默认用 libcamera `SyncMode`（见 Edge 仓库 `configs/pi_stream640_live.yaml`：
左目 Server/右目 Client，`sync_frames: 100`），并已安装软件 `chrony`（`rtcsync`）；
静态/动态时间戳都由 Pi 采集时刻发出。`imu_node` 的 `--stamp-source receive` 使用 Host 接收时刻，
多机融合时保持 Pi/Mac 的 NTP 对齐（见 [`docs/live_tuning.md`](live_tuning.md) 与
[`docs/latency_optimization.md`](latency_optimization.md) §3.9）。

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
| `/stereo/object_clouds` | `sensor_msgs/PointCloud2` | 可选；`pointcloud.publish_object_clouds=true` 时发布，每个可靠框内局部点云拼接；point_step 20，`object_id:UINT16@16` 对应 `/stereo/objects` 下标 |
| `/imu/data` | `sensor_msgs/Imu` | Pi ICM-45686 原始六轴（默认 200 Hz；无姿态，`orientation_covariance[0]=-1`）；QoS sensor data；见下节 |
| `/semantic/landmarks` | `std_msgs/String` | 可选；语义 SLAM 路标快照 JSON（`landmarks`/`pose`/`odom_pose`/`map_to_odom`/`stats`）；默认不启动语义节点时无人发布 |
| `/semantic/grid` | `nav_msgs/OccupancyGrid` | 可选；语义路标栅格（`map` 坐标系，`-1/0/100`，默认 240×240@0.05 m，原点 -6,-6） |
| `/semantic/state` | `std_msgs/String` | 可选；语义 SLAM 轻量状态 JSON（位姿、`map_to_odom`、路标计数、观测/跳过/错误计数、栅格计数） |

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

### IMU 数据链路（`/imu/data`）

Pi 的 ICM-45686（SPI0，8 MHz，ODR 3200 Hz）由 `pi.tools.imu_stream` 以协议 v1 发布到 ZMQ PUB `:5561`；默认每 16 个样本取 1 个，线上 200 Hz，消息 `seq` 每次跳 16（不是丢包）。Host 的 `pc.ros2.imu_node` 订阅并发布 `/imu/data`；默认 `frame_id=imu_link`，默认 `--stamp-source receive`（Pi 与 Mac 时钟未同步，`header.stamp` 取 Host 到达时间；`pi` 仅用于同钟/离线校验）。

Pi 先起流：

```bash
cd raspberry-pi
.venv/bin/python -m pi.tools.imu_stream --backend icm45686 \
  --spi-bus 0 --spi-cs 0 --speed-hz 8000000 --bind tcp://0.0.0.0:5561 --rate-hz 200
```

Host（Mac，ROS 环境）：

```bash
ros2 launch ros2/launch/imu.launch.py endpoint:=tcp://10.42.0.1:5561
# 等价直接运行：
python -m pc.ros2.imu_node --endpoint tcp://10.42.0.1:5561 --topic /imu/data
```

节点用 sensor data（best effort）QoS；检查时要显式指定 QoS：

```bash
ros2 topic echo /imu/data --qos-profile sensor_data --once
ros2 topic hz /imu/data --qos-profile sensor_data
```

字段：`linear_acceleration`（m/s²）和 `angular_velocity`（rad/s）默认是传感器原始读数；协方差目前是命令行占位标准差（`--accel-std` 默认 0.1、`--gyro-std` 默认 0.01，对角阵），不是标定值；不发布温度。默认 `orientation=(0,0,0,1)`、`orientation_covariance[0]=-1`（无姿态），与旧版逐位一致。

可选姿态/零偏（默认全关；`pc.imu.attitude.AttitudeEstimator`，Mahony 互补滤波）：

```bash
ros2 launch ros2/launch/imu.launch.py endpoint:=tcp://<PI_IP>:5561 \
  estimate_orientation:=true remove_gyro_bias:=true calibrate_bias_s:=1.0 \
  attitude_gain:=0.1 bias_tau_s:=10.0
```

- `--estimate-orientation`：用估计四元数填 `orientation` 和非 `-1` 的对角 `orientation_covariance`；`linear_acceleration` 仍为原始读数。
- `--remove-gyro-bias`：从发布的 `angular_velocity` 扣除估计零偏（可单独使用，此时仍不发布姿态）。
- `--calibrate-bias-s N`：启动后前 N 秒按静止样本做零偏校准（必须同时开上面任一开关；启动时须保持静止；无磁力计，yaw 是相对启动的航向，yaw 偏置只能靠静止校准，运行时只慢积分 roll/pitch 两轴）。
- `imu.launch.py` 的 `publish_tf:=true` 会额外发 `base_frame -> imu_frame` 静态 TF（`imu_x/y/z/yaw/pitch/roll` 参数；默认 `publish_tf:=false` 保持旧行为）。
- 离线自检：`python -m tools.imu_attitude_check`（合成 200 Hz 数据）；15 s 无偏/校准后 RMS 约 0.0005–0.001 rad，单次 `update` 约 123 µs；见 `tests/test_imu_attitude.py`、`tests/test_ros2_imu_node.py`。

限制：上述 `ros2 launch` 新参数与 `static_transform_publisher` 形式尚未在真实 ROS 2 环境实跑（仅 stub 单测 + 编译检查，待 Mac 上线 smoke）；无磁力计、未做温度/振动/轴映射（`axis_map/signs` 仅 Python API，imu_node 未暴露 CLI）与外参标定；强机动加速度会污染 tilt；`orientation_covariance` 是启发式值；节点尚未接 `robot_localization`，语义 SLAM 节点直接使用原始 gyro 做偏航增量（见下节）。

Pi 端 Edge `1dea7a8` 起默认开启 ICM-45686 片内 UI LPF（`odr/32` = 100 Hz，可用 Edge `configs/default.yaml` 的 `imu.gyro_ui_lpf`/`imu.accel_ui_lpf` 改 `bypass` 等）；Host 节点不做软件二次滤波。静态 6 s 旧基线（未做姿态标定）accel 均值约 (1.65, -5.37, -8.02) m/s²、模长 9.79；gyro 均值约 (0.0014, -0.0009, -0.0019) rad/s。启用 100 Hz LPF 后反平衡 ABBA 静态噪声约降 52–57%（accel）和 38–55%（gyro），详见 Edge `docs/imu.md` 与 `runs/opt_20261225/imu_noise/`；协方差占位值暂未按新噪声重标。

限制：`imu_link` 的 TF 和安装外参尚未标定，`robot_localization`/Nav2 还没接 `/imu/data`，目前链路只到 ROS 发布；2026-12-25 相机 FPC 已恢复但真实 30 fps 相机采集 + IMU 并发带载、LPF 动态频率响应、真机 ROS 2 环境（当前验证用 FakeRos + 真实 ZMQ loopback）尚未完成。

## 语义 SLAM（可选，默认不启动）

`pc.ros2.semantic_slam_node` 是独立的可选进程，不随现有 launch 启动，也不改 `/stereo/*`、`/imu/data`、Nav2 话题与点云/延迟。它订阅 `/stereo/objects`、`/odom` 和可选 `/imu/data`，运行 `pc/semantic` 的 2D EKF-SLAM（状态 `[x,y,yaw]` + 路标，位姿用里程计相对增量预测、观测做马氏关联 + Joseph 更新），并发布：

| 话题 | 类型 | 说明 |
|---|---|---|
| `/semantic/landmarks` | `std_msgs/String` | 路标快照 JSON（landmarks/pose/odom_pose/map_to_odom/stats） |
| `/semantic/grid` | `nav_msgs/OccupancyGrid` | 路标语义栅格（`map` 坐标系，`-1/0/100`，默认 240×240@0.05 m，原点 -6,-6；静态/暂定路标画 100） |
| `/semantic/state` | `std_msgs/String` | 轻量状态 JSON（位姿、`map_to_odom`、路标 static/tentative/dynamic 计数、观测/跳过/错误计数、栅格计数） |
| `map->odom` TF | `tf2_msgs/TFMessage` | 仅 `--publish-map-to-odom`（默认关）时发布；此时 `nav2_bench` 必须 `map_to_odom:=false` |

快速试跑（Mac，已 source ROS；Pi 端先起 `pi.service` 推流，可选 Pi IMU 流）：

```bash
# Pi（可选）：无真实 IMU 时用 synthetic 流联调 /imu/data
.venv/bin/python -m pi.tools.imu_stream --backend synthetic --odr-hz 1000 \
  --rate-hz 200 --bind tcp://0.0.0.0:5561

# Mac：IMU 节点（可选，--estimate-orientation 可同时给姿态）
ros2 launch ros2/launch/imu.launch.py endpoint:=tcp://<PI_IP>:5561 \
  estimate_orientation:=true remove_gyro_bias:=true calibrate_bias_s:=1.0

# Mac：语义 SLAM 节点（另外两个终端照旧起 pointcloud_node / nav2_bench；Nav2 viewer 可选 WITH_VIEWER=1）
ros2 launch ros2/launch/semantic_slam.launch.py use_imu:=true rate_hz:=5.0
# 或直接：python3 -m pc.ros2.semantic_slam_node --objects-topic /stereo/objects \
#   --odom-topic /odom --imu-topic /imu/data --rate-hz 5.0
```

常用参数：`--camera-x/y/z/yaw/pitch/roll`（`base_link -> camera_left` 外参，默认全零，未标定）、`--no-imu`（只用 odom）、`--imu-axis x|y|z --imu-sign ±1`（选择偏航轴/符号，适配安装方向）、`--imu-yaw-weight`（默认 0.7）、`--only-reliable/--no-only-reliable`、`--max-range-m`（默认 6）、`--dynamic-residual-m`/`--dynamic-confirm`（动态物体判据）、`--gate-chi2`/`--max-assoc-dist-m`（关联门限）、`--landmark-radius-m`/`--grid-resolution-m`/`--max-landmarks`。`--imu-axis`/`--imu-sign` 必须与 IMU 安装轴一致（当前 v6.3.3 支架（底面全平）传感器旋转 90°，实车要以实测轴映射为准）；`semantic` 节点直接使用原始 gyro 积分偏航增量，不依赖 `imu_node` 的姿态输出。

与 IMU 的结合方式：SLAM 预测的 yaw 增量为 `(1-w)*Δyaw_odom + w*Δyaw_imu`（`w=--imu-yaw-weight`），IMU 静止时在线估计 gyro 零偏；无 `/imu/data` 或样本不足时自动只用 odom。`imu_node` 与 `semantic_slam_node` 是两个独立进程（前者把原始 IMU 发到 `/imu/data`，后者订阅并积分），互不阻塞；语义节点没有订阅者时仍会计算（轻量，单次 observe 约 0.2–1.2 ms + 5 Hz 栅格编码），是否常驻由启动者决定。

浏览器查看：`tools.nav2_viewer` 会叠加语义栅格/路标与 `map→odom` 偏移（见上文 viewer 段）；`semantic_slam_node` 若同时用 `--publish-map-to-odom`，需 `ros2 launch ros2/launch/nav2_bench.launch.py map_to_odom:=false`。当前 `start_nav2_demo.sh`/菜单默认**不**启动 IMU 与语义节点，不改变原有性能与行为；需要时按上面命令另开终端。

离线评估与合成验证：

```bash
python -m tools.eval_semantic_slam --steps 500 --seed 0 --json
python -m tools.eval_semantic_slam --mode replay \
  --replay-objects ../runs/skew_motion_20261213/n20/objects.jsonl
python -m tools.imu_attitude_check
```

合成场景（seed 0、500 步、20 Hz，8 个静态 GT 路标 + 动态行人 + odom 2%/3% 比例误差 + IMU 偏置）：原始 odom ATE RMSE 0.285 m / heading 2.54°；SLAM（仅 odom）0.111 m / 1.31°；SLAM+IMU 0.123 m / 1.35°；匹配 GT 8/8、路标 RMSE 0.11–0.13 m，动态仅标出 person，`observe` p50≈0.26 ms（当前 Pi，随负载变化）。360 步时 ATE 0.169→0.065 m、matched 4/4。replay 模式把真实录制的 `/stereo/objects` 逐帧回放（无 GT，仅检查路标/动态/性能）。这些是合成/半合成数字，不是真实底盘定位精度；`runs/` 数据不提交。

限制：相机外参/IMU 轴映射未标定；没有闭环检测、回环或全局地图优化；语义栅格只是路标圆盘，不喂给 Nav2 代价地图；`fake_base` 的 `/odom` 不是真实里程计；动态判定对遮挡/误检敏感；真实 bench 上的 ATE 无真值，尚未验收。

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

`ros2/config/rtabmap.yaml` 和 `nav2_obstacle.yaml` 仍是参数片段；Nav2 只在 bench 上验收过，真实底盘/定位未验收。两个已知问题：

- 安装外参还没有实测，launch 的 `camera_x/y/z/yaw/pitch/roll` 默认仍是零；TF 链本身已经区分 `camera_left` 和 `camera_left_optical`，不要再把光学系点云直接当机体系；
- 点云发布频率由 `pointcloud.publish_rate_hz` 控制，动态档是 30 Hz 上限；它仍是单帧局部观测，不是全局地图；RTAB-Map 的闭环/定位没有验收。

在补上真实外参和运行期测试之前，不要把这两份配置当成可用的导航链路。
