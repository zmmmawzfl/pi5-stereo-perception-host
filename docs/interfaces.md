# 接口与数据契约

本文件是"阶段一前必须定死"的那份契约。改这里之前先改代码里的 dataclass 和测试。

## 1. 坐标、单位、符号

| 项 | 约定 |
|---|---|
| 相机坐标系 | X 右、Y 下、Z 前（右手系，OpenCV 一致） |
| 左相机 | 光心为原点 |
| 右相机 | 光心在 `(+B, 0, 0)` |
| 基线 B | `‖T‖`（米），从标定文件读取，**不假设 83 mm** |
| 校正后焦距 f | `P1[0,0]`（像素） |
| 视差 | `d = u_L - u_R > 0` |
| 深度 | `Z = f * B / d`，`d<=0` 记为无效 |
| 反投影 | `X=(u-cx)Z/f`，`Y=(v-cy)Z/f`，`cx=P1[0,2]`，`cy=P1[1,2]` |
| 时间戳 | 整数纳秒；`SensorTimestamp` 为同一 Pi 的单调时钟域；墙钟只用于诊断 |
| 姿态角 | 棋盘格位姿为相机→棋盘，`cv2.Rodrigues` 约定 |

地面在相机系中近似 `Y = pX + qZ + r`（Y 向下，所以地面 r>0）。物体中心高度用"支撑面 + 物体高度"修正。

## 2. 帧消息

```text
MAGIC(4)="SDP1" | header_len(uint32 LE) | header(JSON) | payload
```

ZMQ 使用多段 `[header_json, payload]`，避免大 payload 再拷一次。
header 字段：

```json
{"v":1,"pair_id":42,"seq":42,"side":"left","sensor_ts_ns":1000000000,
 "capture_wall_ns":1690000000000000000,"w":640,"h":480,"enc":"jpeg","bytes":12345}
```

- `pair_id` 由 Pi 端递增分配；配对**只认它**，不认到达顺序。
- `enc`：`jpeg`（默认推流）/ `raw_bgr8`（无损，带宽高；`stream.encoding` 可切）/
  `h264`（协议预留，当前 ZMQ 链路未实现编码器）。
- `side` 只能是 `left` / `right`。
- 解码后必须是 BGR `uint8`，形状 `(h,w,3)`。

### 配对状态机（`PairAssembler`）

| 情形 | 行为 | 计数 |
|---|---|---|
| 左右都到（任意顺序） | 输出 `StereoPair` | `emitted` |
| 同一侧重复到达 | 丢弃，不覆盖 | `duplicates` |
| 只有一侧，超过 `stale_s` | 淘汰 | `orphans` |
| `pair_id` 小于已输出的最大 id | 丢弃 | `out_of_order` |
| 打开的 pair 超过 `max_open` | 淘汰最老的 | `orphans` |

**绝不跨 `pair_id` 拼接**——这是阶段一最容易犯、后果最隐蔽的错。

## 3. 模块输入输出

### Pi

```python
CapturedPair(left: np.ndarray, right: np.ndarray,
             ts_left_ns: int, ts_right_ns: int, seq: int)
```

后端协议：`start() / read() -> CapturedPair / close() / set_slave_frame_duration(us)`。
实现：`Picamera2Backend`（实机）、`SyntheticBackend`（无相机）、`ReplayBackend`（回放）。

同步环：`PhaseLockController.update(ts_master_ns, ts_slave_ns) -> period_us`。
输出写入从动相机 `FrameDurationLimits=(v, v)`；误差定义 `ts_slave - ts_master - target`。

### PC 接收

```python
ReceivedPair(pair: StereoPair, left: np.ndarray, right: np.ndarray)
```
`pair.ts_diff_ns = right.sensor_ts_ns - left.sensor_ts_ns`。

### 匹配

```python
DisparityResult(
    disp: float32 HxW,      # 无效像素填 0
    valid: bool HxW,
    source: str,            # "sgbm" | "learned"
    latency_ms: float,
    right_disp: float32|None,   # 右目参考视差，正值
    right_valid: bool|None,
    meta: dict,
)
```

### 融合

```python
FusedDisparity(disp, valid, source: uint8 HxW, stats: dict)
# source: 0=无效, 1=SGBM, 2=学习型
```
`stats` 必须包含 `policy="sgbm_priority_no_average"` 与各拒绝原因计数。

### 物体级输出（JSON）

```json
{
  "class": "cup",
  "confidence": 0.87,
  "bbox_2d": [120.5, 210.0, 260.2, 388.4],
  "center_3d": [-0.145, 0.163, 0.620],
  "unconstrained_center_3d": [-0.145, 0.166, 0.620],
  "depth_m": 0.620,
  "depth_source": "sgbm",
  "valid_ratio": 0.43,
  "n_pixels": 15220,
  "depth_mad_m": 0.012,
  "depth_iqr_m": 0.021,
  "reliable": true,
  "reliability": "ok",
  "height_m": 0.161,
  "ground_applied": true,
  "contact_3d": [-0.146, 0.250, 0.618],
  "extra": {}
}
```

- `center_3d` 是最终值（地面约束生效时为修正值）；`unconstrained_center_3d` 始终保留。
- `depth_source` 取框内像素来源的多数；混合时按多数标注，原始计数在 `extra` 可扩展。
- 有效像素不足的检测不输出，写入 `aggregate.diagnostics.skipped` 并带原因。
- `depth_mad_m` / `depth_iqr_m` 是框内深度的中位绝对偏差和四分位距；超过 `objects.max_depth_mad_m`（默认 0.08 m）或 `max_depth_iqr_m`（默认 0.15 m）时 `reliable=false`、`reliability="depth_spread"`，默认仍保留结果供预览，规划不应直接使用其中心。

## 4. 文件格式

### 录制目录

```text
<root>/pairs.jsonl
<root>/frames/000000_left.png
<root>/frames/000000_right.png
```

`pairs.jsonl` 每行：

```json
{"pair_id":0,"seq":0,"ts_left_ns":1000000000,"ts_right_ns":1001000000,
 "ts_diff_ms":1.0,"left":"frames/000000_left.png","right":"frames/000000_right.png"}
```

逐行 flush；中断也不丢已写索引。`PairReplay` 读回。

### 标定文件 `.npz`

数组：`K1,D1,K2,D2,R,T,E,F,Q,R1,R2,P1,P2,image_size,rms,meta`。
`meta` 是 JSON 字符串（含 `views_used`、`epipolar_dy`、`roi`）。
接口：`CalibrationResult.load()/save()/summary()`。

### 点云 `.ply`

二进制小端，`x y z red green blue`（float32 + uint8），BGR 输入会在写出时转 RGB。
生成顺序：像素 stride 采样 → `Z=fB/d` 反投影 → 体素降采样（默认 0.03 m，同体素取质心/平均色）。
离线 ROR/SOR A/B 见 [工具说明](TOOLS.md)。

### ROS 2 话题（[发布节点](../pc/ros2/pointcloud_node.py)）

| 话题 | 类型 | 关键字段 |
|---|---|---|
| `/stereo/points` | `sensor_msgs/msg/PointCloud2` | `point_step=16`；`header.frame_id=camera_left_optical`；颜色由启动参数 `--cloud-colors` 选择，见下表 |
| `/stereo/depth` | `sensor_msgs/Image` | `encoding=16UC1`，mm，0=无效，与左图同尺寸 |
| `/stereo/motion_mask` | `sensor_msgs/Image` | `encoding=mono8`，0/255；仅 `motion.enabled=true` 时发布；与左图同尺寸 |
| `/stereo/left/image_rect` | `sensor_msgs/Image` | `encoding=bgr8`，校正后左图 |
| `/stereo/left/camera_info` | `sensor_msgs/CameraInfo` | 校正内参；`D=0`，`K=P1[:3,:3]`，`P=P1` |
| `/stereo/objects` | `std_msgs/String` | JSON：`pair_id/objects/coverage/timings_ms/skew_ms`；每个 object 带 `depth_mad_m/depth_iqr_m/reliable/reliability`；`motion.enabled=true` 时多一个 `motion` |
| `/stereo/obstacle_points` | `sensor_msgs/msg/PointCloud2` | 可选；仅 `pointcloud.publish_obstacle_cloud=true` 时发布；从全景点云中剔除 `reliable=false` 的 2D 框内的点，给 Nav2 避障；`/stereo/points` 不变 |
| `/stereo/object_clouds` | `sensor_msgs/msg/PointCloud2` | 可选；仅 `pointcloud.publish_object_clouds=true` 时发布；每个 `reliable=true` 框内局部点云拼接，`point_step=20`，额外字段 `object_id@16:UINT16`，颜色规则同 `/stereo/points` |
| `/imu/data` | sensor_msgs/msg/Imu | 可选 IMU 节点（`pc.ros2.imu_node`）；默认原始六轴，可选姿态/零偏，见 [ROS 2 与 Foxglove](ROS2.md) |
| `/semantic/landmarks` | std_msgs/msg/String (JSON) | 可选语义 SLAM 路标快照（位置/类别/状态/观测数） |
| `/semantic/grid` | nav_msgs/msg/OccupancyGrid | 可选语义栅格（-1 未知/0 空闲/100 占据；类别见 landmarks） |
| `/semantic/state` | std_msgs/msg/String (JSON) | 可选语义状态：pose、odom_pose、map_to_odom、路标计数、stats |
| TF `map->odom` | tf2 | 语义节点可选发布（`--publish-map-to-odom`）；默认关闭 |

点云与 PLY 均为左相机光学坐标（米；X 右、Y 下、Z 前），不发布 normals。两种 ROS 格式**在同一个话题上二选一**：小端（`is_bigendian=false`），`height=1`，`row_step=16 × width`；`x/y/z:FLOAT32` 位于偏移 0/4/8，所有字段 `count=1`。

| `--cloud-colors` | 字段（字节偏移） | 记录偏移 12–15 的四字节（从 0 计） |
|---|---|---|
| `separate`（默认，兼容原消费方） | `r@12`、`g@13`、`b@14`，均为 `UINT8` | R、G、B、0（填充） |
| `packed-rgb`（Foxglove 原色） | `rgb@12:UINT32`，数值 `0x00RRGGBB` | B、G、R、0（高字节，不是 alpha） |

例如纯红在两种格式中分别为 `FF 00 00 00` 与 `00 00 FF 00`；不能只把默认字段改名为 `rgb`。消费者应按消息 `fields` 解析，不凭步长猜色序。Studio 1.87.0 选 **BGR (packed)**（`colorMode=rgb`、`colorField=rgb`），不是 RGBA；点云是光学系 `camera_left_optical`，接 `base_link` 时需要静态 TF。详见[ROS 2 与 Foxglove](ROS2.md#foxglove)。

## 5. 失败策略

- 标定角点不足 / 视图数不够：抛 `CalibrationError`，不生成"能用"的文件。
- 学习型模型缺失：抛 `LearnedMatcherUnavailable`，**不静默用 SGBM 冒充补全**。
- YOLO 权重缺失且显式指定 `backend: yolo`：抛 `DetectorUnavailable`；`auto` 才退到彩色占位并打印告警。
- 左右帧时间戳差超过 `camera.max_skew_ms`（默认约 0.75 帧周期）：`Picamera2Backend` 重试，仍失败抛 `FrameSkewError`，由服务丢弃该帧对。
- 地面平面不可信（倾斜/在相机上方/内点太少）：不施加约束，`ground_applied=false`。

## 6. 配置

`configs/*.yaml` 与 `shared/config.py` 的 dataclass 一一对应；未知字段直接报错（防拼写错误静默生效）。
命令行覆盖用点路径：`load_config(path, {"camera.backend": "synthetic"})`。

算力相关的三项：

- `sgbm.num_disparities`：dataclass 默认 96（必须是 16 的倍数）；`pc640_live.yaml`/`pc640.yaml` 设 `min_depth_m: 0.5` 时自动取 N=80；`pc640_near.yaml` 设 `min_depth_m: 0.35` 时自动取 N=112；自动值优先。
- `sgbm.block_size` / `sgbm.p1` / `sgbm.p2`：`p1=0`/`p2=0` 时按 `8*bs²`/`32*bs²` 自动跟块大小；改 `block_size` 不需要再手改 200/800。
- `sgbm.min_depth_m` / `sgbm.max_disparities`：>0 时按 `f*B/Z` 自动算视差范围（向上取 16 的倍数，
  上限 max_disparities，默认 256），解决"96 只够测到 ~1 m"的近距盲区；0 = 关闭自动。
- `sgbm.postprocess`：`none | median | wls`，默认 none。median 用 3/5 中值去孤立尖刺并补 1 px 洞
  （`median_ksize`）；wls 是边缘感知滤波（`wls_lambda` / `wls_sigma_color`，需 opencv-contrib）。
  两者都会改变"有效像素"的定义，默认关；实测数据见 [延迟优化归档](latency_optimization.md) 与 [动态实时档](live_tuning.md)。
 - `sgbm.fuse_texture_gate`：默认 `false`。只有为 `true` 时才按 5×5 局部纹理和
   `sgbm.texture_threshold` 再卡一道门；SGBM 本身不使用这个阈值。实测开启会把通过左右
   一致性、但纹理偏低的点也丢掉（640×480 覆盖 32% → 16%），所以默认关。
- `sgbm.scale`：`(0,1]`，0.5 = 半分辨率匹配后视差上采样；要求 `min_disparity=0`。
- `sgbm.lr_scale`：`(0,1]`，默认 1.0（现有行为，逐位不变）。小于 1 时右目 LR 一致性匹配
  在 work 图基础上再按该比例降采样（INTER_AREA），右目 `numDisparities` 按实际比例缩小并
  保持 16 倍数，视差/mask 再恢复到全分辨率供 LR 检查；要求 `min_disparity=0`。默认关闭，
  实测会降低融合覆盖与点云点数，仅作为可选算力旋钮。
- `sgbm.roi_xywh`：归一化 `"x,y,w,h"`，只算关注区域；ROI 外像素一律无效。
- `sgbm.learned_provider`：`auto | coreml | cuda | tensorrt | cpu`。macOS 原生用
  `coreml`（ONNX Runtime CoreML EP），Linux/NVIDIA 用 `cuda`/`tensorrt`，Docker 只能 `cpu`；
  显式请求的首选 provider 不可用时抛错，不静默降级。
- `detect.model_path`：Linux/NVIDIA 指向 `.engine`，macOS 指向 `.mlpackage`；
  `detect.device: auto` 会按平台解析（`.mlpackage` 固定为 cpu 输入侧，模型由 CoreML 执行）。
- `pointcloud.voxel_size_m`：默认 0.03；`0` 关闭体素降采样。
- `pointcloud.publish_obstacle_cloud`：默认 `false`；打开后额外发布 `/stereo/obstacle_points`，
  把不可靠物体框（`reliable=false`）内的点剔掉。点云仍按左相机光学坐标输出；全景点云
  `/stereo/points` 不受影响，避免 Nav2 的地面/墙体被一起删掉。
- `pointcloud.obstacle_box_margin_px`：剔除框的外扩像素，默认 0；用于覆盖 2D 框的定位误差。
- `pointcloud.publish_object_clouds`：默认 `false`；打开后额外发布 `/stereo/object_clouds`，
  每个可靠框用 `points_in_bbox` 取局部点云并拼成一条，`object_id` 对应
  `/stereo/objects` JSON 里的 `objects` 下标。默认关闭，输出与延迟不变。
- `pointcloud.object_cloud_stride`：局部点云像素步长，默认 2；只影响新话题。
- `stream.width` / `stream.height`：推流尺寸（0 = 原样）。Pi 默认由 ISP 直接把 1640×1232 全视场
  缩到 640×480，Python 不再 `INTER_AREA`；旧路径可把 `camera.isp_output` 设为 `false`。带宽从
  1640 的 174 KB/帧降到 640 的 49 KB/帧；PC 的 `camera.width/height` 必须改成同一尺寸，否则
  分辨率检查会拒绝或校正错位。
