# 动态实时档：30 fps、并行和精度

这页只讲 640×480 实时链路：默认怎么启动、30 fps 现在卡在哪、3 路 pipeline 和点云线程怎么分工，以及弱光下为什么点云还是稀。

## 默认启动

正常不需要参数：

```bash
# Host（默认 640×480、30 fps、3 路 pipeline、异步预览）
python -m pc.receive.live

# Edge（另一个仓库，默认 30 fps）
.venv/bin/python -m pi.service
```

默认值是：`configs/pc640_live.yaml`、`data/calib/stereo_calib_640.npz`、预览 8080。`live.py` 的 `--endpoint` 默认写的是直连参考地址，换网段时用 `--endpoint tcp://<EDGE_IP>:5555`。预览由独立线程合成，合成图先按 0.5 缩放，浏览器再等比放大到窗口；要换端点、标定或输出目录时再传参数。

`pc640_live.yaml` 开了时域滤波、5 mm 点云和 30 fps；`configs/pc640.yaml` 是更保守的基线，不开时域、0.03 m 体素。Pi 的 `configs/pi_stream640_live.yaml` 同样是 30 fps；`configs/pi_stream640.yaml` 是 15 fps 基线。

## 同步问题的原因

旧实现里有两个问题叠在一起：

1. `shared/config.py` 的 `sync.max_frame_us` **旧默认**是 40 ms，而旧默认 15 fps 的周期是 66.7 ms。P 环输出被夹到 40 ms，采集后端又按 0.8–1.2× 夹，左右周期不一致。实时档 `configs/pc640_live.yaml` 是 31667–34667 µs（30 fps）；`shared/config.py` 的 120000 µs 只是旧 15 fps/离线默认。
2. `picamera2_backend` 先左后右串行 `capture_array`，右目天然晚 20–50 ms。P 环只能改周期，不能改相位，30 ms 配对门限于是丢掉约一半的帧。

修复分两部分：`max_frame_us` 收窄到 31667–34667 µs（30 fps）；每台相机一个采集线程，各自保留最近 4 帧，主线程按 `SensorTimestamp` 选最近的一对，超过 `max_skew_ms` 就丢更旧的一侧。P 环只负责周期，配对负责相位。

修复后 15 fps 参考测试为 0 drop、skew 中位约 -0.02 ms；30 fps 参考测试为 0 drop、skew 中位小于 0.1 ms、周期约 33.3 ms。

## 15 / 30 / 40 fps

IMX219 的 1640×1232 全视场模式规格是 0.1–40 fps。实测：

| 档位 | 采集结果 | 参考单管线 | 说明 |
|---|---:|---:|---|
| 15 fps | 15.0 fps，0 drop | p50 47–52 ms，约 15 fps | 曝光 66 ms，低光更稳 |
| **30 fps（默认）** | **30.0 fps，0 drop** | 约 17–19 fps | 曝光 33 ms，单帧 48–52 ms |
| 40 fps | 40.0 fps，0 drop | 约 17–20 fps | 曝光 25 ms，画面明显变暗 |

Edge 推 640 JPEG：15 fps 约 48.7 KB/帧，30 fps 约 24–33 KB/帧，40 fps 约 32.2 KB/帧。30/40 fps 的曝光更短，低光下 JPEG 反而更小，但噪声更大。

单管线约 19 fps，所以 30 fps 必须靠帧级并行，不能继续加 OpenCV 线程。`cv2.setNumThreads` 从 1 到 2 单帧从 92 ms 降到 51 ms，4/8 基本没收益。

## 3 路 pipeline

`pc/receive/pool.py` 里是 `PipelinePool`：每路一个独立 `StereoPipeline` 和一个专属线程，但所有 worker 从同一个输入队列取任务，不再 round-robin 塞到私有队列。这样先空下来的 worker 直接取下一帧，不会因为主线程轮到某个还在忙的 worker 而把其他 worker 空着。结果按完成顺序返回；每路状态（时域背景、运动背景）仍互不共享。

`live.py` 默认按 fps 自动选路数：30 fps 用 3 路、40 fps 用 4 路，15 fps 用 1 路。30 fps 每路 2 个 OpenCV 线程；4 路会把每路压到 1 个线程，避免超订。

参考机 Apple M2、200 对有线在线、`pc640_live`、七格异步预览、5 mm/30k 点云：

| 配置 | 吞吐 | CPU | p50 |
|---|---:|---:|---:|
| 3 路 + 2 线程，七格异步预览 + 检测 15 Hz | **30.0 fps** | 4.5 核 | **61 ms** |
| 4 路 + 1 线程，七格异步预览 | 30.1 fps | 4.1 核 | 113 ms |

3 路和 4 路都能到 30 fps，3 路的 p50 低约 34 ms，所以默认改成 3 路。`--workers` 仍可覆盖。

`pc640_live.yaml` 现在设 `detect.every: 2`：检测框 15 Hz，深度/点云仍 30 Hz，隔帧复用上一帧的框。120 对实测 60 帧走缓存；p50 从 79 ms 降到 61 ms，Host 解码后→结果 age p50 68 ms、p95 103 ms。

之前记录的 12–15 fps 是 `summary.json` 把启动等待和最后排空也算进 `elapsed_s`，不是稳态吞吐。现在 `fps` 按第一帧到最后一帧的输出间隔算稳态值，`fps_wall` 保留整段墙钟；上面是稳态值。

`age_ms` 的起点是 Host 收完并解出左右 JPEG 之后的 `recv_ns`，不是相机曝光或 Pi 输出帧；它也不含 Pi 编码、网络、Host 解码和预览合成。要从“摄像头输出画面”算，需要再加上这几段。

时域滤波的状态现在按 pipeline 分开，`max_gap` 会自动放到 workers 大小（3 路就是 3），这样每路隔 3 帧仍能接上，不会每帧都重置。代价是快速运动时拖影更明显；需要低延迟就把 `temporal.enabled` 关掉。

## 采集分段与元数据（C1/C2/C8/C10）

`pi.service` 的 `summary.json` 现在带每对的采集分段、请求年龄和控制延迟，单位 ms；p50/p95 都由 `shared.stats.summarize` 产出。Pi 参考测试（5 s、151 对）：

| 分段 | p50 | p95 |
|---|---:|---:|
| 左 `capture_request` 等待 | 31.27 | 35.42 |
| 左 `make_array().copy()` | 0.82 | 1.33 |
| 左 就绪→配对选中（队列） | 0.03 | 2.68 |
| 左 SensorTimestamp 年龄 | 18.32 | 21.32 |
| 配对选择总耗时 | 32.93 | 37.18 |
| JPEG 编码（一对） | 4.35 | 5.13 |
| ZMQ 发送（一对） | 0.14 | 0.24 |
| 发布队列年龄 | 0.046 | 0.111 |
| P 环设置调用 | 0.038 | 0.067 |
| 设置→下一对 | 32.97 | 37.22 |

同时记录 `ExposureTime=33287 us`、`AnalogueGain=9.846`、`Lux≈14.65`、`FrameDuration=33326 us`；左右各一条，写到 `summary.json` 的 `metadata` 和 5556 旁路。结论：**瓶颈是相机请求等待约 31 ms，不是拷贝/编码/发送**；C6 合并消息和 C9 无拷贝路径都没有做的价值，先不做。

C5 的 `camera.scaler_crop: [x, y, w, h]` 已在 Pi 端实现（sensor 全阵列坐标，x/y 可为 0，宽高必须为正），默认 `None` 表示全视场；它只用于两目视场轻微不齐时做小幅对齐，不能替代标定。当前没有实机启用。

## JPEG 质量 A/B（C7）

同一批 30 对真实桌面录制，重编码后跑同一条 `pc640_live`：

| 质量 | 覆盖率 | 深度中位 | 相邻帧抖动 | 编码 p50 | 每对大小 |
|---:|---:|---:|---:|---:|---:|
| 90 | 26.86% | 0.613 m | 0.34 mm | 2.66 ms | 96.5 KB |
| 80 | 25.80% | 0.624 m | 0.50 mm | 2.43 ms | 71.2 KB |
| 75 | 26.03% | 0.626 m | 0.35 mm | 2.18 ms | 53.0 KB |

q80/q75 省 0.2–0.5 ms 编码和 25–43 KB，但覆盖率掉 0.8–1.1 个百分点；没有真实距离真值，**保留 q90**。复现：`python -m tools.jpeg_quality_ab --replay-root <录制> --qualities 90 80 75`。

## 物体级 3D 可靠性

2D 框本身只是检测器给出的候选区域；真正的 3D 结果取决于框内深度是否一致。`ObjectEstimate` 现在额外输出：

- `valid_ratio` / `n_pixels`：框内有有效视差的像素比例和数量；
- `depth_mad_m` / `depth_iqr_m`：框内深度的中位绝对偏差和四分位距；
- `reliable` / `reliability`：超过 `objects.max_depth_mad_m` 或 `max_depth_iqr_m` 就标 `depth_spread`，仍保留结果，但规划不应直接用这个中心；`objects.drop_unreliable: true` 才会直接丢框。

120 对在线场景里 380 个框有 120 个被标为不可靠；这正是徽章、皮肤、地板边缘这类“框是真的、深度是假的”情况。

## 点云线程

5 mm 点云在参考机上单帧约 16–20 ms，塞进每个 pipeline 会吃掉 30 fps 的预算。`CloudWorker` 是独立线程、深度 2 的队列；默认 `--cloud-every 3`，即每 3 帧生成一次预览点云，渲染前抽稀到 3 万点；PLY/ROS 仍用完整点云。这样点云在 30 fps 下不再丢帧，页面上的点云约 10 Hz 更新。

`pc640_live.yaml` 的 5 mm、stride 1 在低光墙约 10.5k–13.5k 点/帧；`pc640.yaml` 的 0.03 m 约 600–900 点。不降采样回放约 80k 点/帧。点云少通常不是体素设大了，而是有效深度少：0.35 lux 的墙只有约 10% 像素有效。

### 低照度只告警，不改帧率

校正左图均值低于 `8/255` 时，`live.py` 在 `objects.jsonl`、预览状态栏和 `summary.json` 里标 `low_light`（页面显示“照度低”）。它不会改曝光、增益或帧率；0.35 lux 白墙实测均值约 2.7，会稳定触发。

实测 30/15/10 fps 自动曝光：曝光从 33.3 ms 升到 66.6 ms 后撞到 sensor 上限，图像均值只从 0.63 升到 2.14；10 fps 手动增益拉满也只有约 3.1，仍然不可用。所以实时档保持 30 fps，低照度靠补光解决；需要静态长曝光时显式换档，不自动降。

## 时域滤波与精度

`TemporalDisparityFilter` 在 SGBM 之后做 IIR：当前帧有效就用 `alpha*current + (1-alpha)*previous`，当前帧无效时短暂保持上一帧，视差跳变超过 `jump_reset_px` 就重置。默认 `alpha=0.35`、`warmup_frames=3`、`jump_reset_px=1.5`、`hold_frames=1`。80 对静态桌面回放把相邻帧深度中位差从 7.5 mm 降到 5.2 mm，代价是运动拖影略增。

同一批 80 对静态帧、N=80 的 A/B（Apple M2，单路顺序回放）：

| 配置 | 覆盖 | 相邻帧深度中位差 | 单帧 p50 |
|---|---:|---:|---:|
| 关闭时域 | 57.9% | 19.2 mm | 66.6 ms |
| alpha 0.5 | 62.3% | 7.5 mm | 71.5 ms |
| **alpha 0.35** | **62.3%** | **5.2 mm** | 73.6 ms |
| alpha 0.65 | 62.3% | 9.9 mm | 74.9 ms |
| median 3×3 | 62.4% | 7.5 mm | 75.7 ms |
| block 7×7 | 62.6% | 6.8 mm | 74.0 ms |

降低 alpha 是唯一不增加覆盖代价的精度改动；median 和更大的 block 只是小幅改善，WLS 则明显掉覆盖。

同一批 100 对真实桌面录制、N=80：

| 配置 | 覆盖 | 相邻帧深度中位差 | p50 | 点云 |
|---|---:|---:|---:|---:|
| baseline | 22.78% | 1.544 mm | 44.92 ms | 641 |
| temporal | **27.24%** | **0.474 mm** | 49.69 ms | 743 |
| median 3×3 | 22.87% | 1.537 mm | 45.91 ms | 638 |
| median + temporal | 27.28% | 0.470 mm | 49.87 ms | 741 |

覆盖提高约 4.5 个百分点、抖动降到约 1/3，代价约 4.8 ms；中值滤波单独没有明显收益。它补随机空洞，补不了整片弱纹理。

## 弱光和精度

相机对白墙、环境光只有 0.35 lux 时，30 fps 的曝光被压到 33 ms 左右，校正左图均值只有 2.7，有效深度约 10%。15 fps 能到均值约 10.8，覆盖也更高。这是曝光预算的硬限制，不是 SGBM 参数问题。

优先顺序：补光 > 降到 15 fps > 加曝光 > 调 SGBM。点云再密也只是少量有效像素的投影。

## 预览线程

七格合成和 JPEG 编码在 `PreviewWorker` 里跑，主循环只把最新一帧丢进深度 1 的队列；队列满就丢旧帧，页面不会补播。这样 pipeline 的接收和结果消费不再被预览合成卡住，`summary.json` 里能看到 `preview.dropped`。

参考测试中 30k 点云、30 fps 采集、3 路 pipeline 下，页面稳态 **30.0 fps**，Host 解码后→结果 age p50 **68 ms**、p95 **103 ms**；预览合成约 **9–16 ms**，预览队列 0 drop。点云的 1–5 m 距离标签用小号灰字，放在参考线中点，避免抢画面。

## 预览

默认 `--preview-port 8080`，MJPEG 监听 `0.0.0.0`，同一网段可直接打开 `http://<HOST_IP>:8080/`。页面是轻量状态栏：中文读数（帧、fps、覆盖率、单帧耗时、目标数、延迟、预览耗时）、快照/统计链接，以及按浏览器窗口等比放大的结果图；不出现滚动条。预览取最新一帧，队列满时丢旧帧，不补播。

默认七格：raw 左、raw 右、校正左 + 框；校正右、深度、有效掩膜；底部整行点云场景。每格左上角有英文标签，对应关系如下：

| 位置 | 标签 | 内容 |
|---|---|---|
| 第一行左 | raw left | Pi 推来的原始左图 |
| 第一行中 | raw right | Pi 推来的原始右图 |
| 第一行右 | rect left + objects | 校正左图 + 颜色连通域框和框内深度中位数 |
| 第二行左 | rect right | 校正右图 |
| 第二行中 | depth | 伪彩色深度，色标随画面最小/最大值变化 |
| 第二行右 | valid mask | 有效视差/深度掩膜 |
| 第三行 | cloud 3D | 正视 + 轻微俯视的彩色点云，带 1–5 m 网格和矩形边框 |

点云保留 RGB（PLY/ROS 一直是彩色），预览用统一增益和 HSV 饱和度提亮，不再用 `*3+50` 把颜色洗成灰白，也不再是 XZ 俯视小图。视图不做 yaw，地面参考线保持水平，整幅点云不会被拧斜；画面用 `object-fit: contain` 等比放大，直到某一侧贴住浏览器边缘，不拉伸，也不出现滚动条。点云面板复用 `pointcloud` 的体素和 stride；投影保持纵横比，宽底栏里居中，左右留黑，不会为了铺满而横向拉伸。不想看 raw/掩膜时加 `--no-preview-raw` 回到旧三格。

![七格全画面预览](images/live_all_panels.jpg)

只想本机看就加 `--preview-host 127.0.0.1`，再从远端建隧道：

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 <USER>@<HOST_IP>
```

## 散热

30 fps 长时间推流会发热，建议主动散热并确认 `vcgencmd get_throttled` 为 `0x0`；降频会直接表现为丢帧和 skew 变大。

## 2026-12-18 离线优化

- 固定 30 对录制帧（Mac M2）：同 8 OpenCV 线程回放 p50 44.06→34.22 ms；按 live 默认 2 线程 p50 32.59 ms、p95 40.15 ms（30.12 FPS）。30/30 帧输出与优化前逐项一致，仅 `sgbm.meta` 新增 `lr_scale` 键。
- 优化集中在逐位等价实现：对象聚合地面 RANSAC、彩色检测、LR/融合、亚像素与时域滤波；`sgbm.lr_scale` 为默认关闭的可选实验项，开启后覆盖/点云下降，不建议默认启用。
- 在线（Pi 推流、3 路、七格预览）尚未用新代码复测，下面仍保留 2026-12-13 的在线实测数字。

## 2026-12-18 第二轮优化

- 固定 30 对录制帧（Mac M2，`--opencv-threads 2`，改前 `d187208` 与改后同一代码树交替 3 轮）：process p50 31.08→27.79 ms，p95 32.87→29.28 ms，mean 31.02→27.85 ms，32.24→35.91 FPS；30/30 `check.frames` 逐项一致。
- 阶段 p50 变化（ms）：sgbm 16.45→15.88、subpixel 3.90→3.04、temporal 2.08→1.80、aggregate 5.16→3.81，其余阶段基本不变（rectify 0.40、fuse 1.48→1.50、detect 0.87、depth 0.29）。
- 本轮改动：对象聚合 RANSAC 三元组状态缓存/惰性地面点云/精确分位数快路径；SGBM 包装层 int16 快路径与 `_restore` 预校验；subpixel 单次三段 remap 与 temporal scratch/copyto；`colored_pointcloud` 颜色 gather、体素函数分档稳定排序、`exclude_points_in_boxes`、PointCloud2/图像打包、live 异步结果消费/落盘、ROS obstacle cloud 复用。
- 点云发布：Mac `cloud_from_result` 5 mm/stride1 p50 52.20→19.21 ms（5 帧×3 轮，输出哈希 15/15 一致）；`exclude_points_in_boxes` 5.85→2.45 ms；Pi ROS publish 预算默认 48.8–53.2→41.1–44.7 ms，坏框 63.5→47.9 ms。
- 被否决（不改默认）：scale=0.6/0.8 等降分辨率档、去掉右目 SGBM/LR、`roi_m` 裁剪、右目视差时间复用（仅静态可选档）；photometric 检查不能等价替代 LR。
- 本轮仍保持 30 fps、默认 3 路、5 mm 点云、输出语义与精度；在线 Pi 推流尚未用最终代码复测。
- 完整改前/改后数据、被否决方案和测试记录见 [延迟优化结果归档](latency_optimization.md)。

## 2026-12-28 证据项（ZMQ 清积压、SyncMode、chrony、ROI/点云）

- **接收端默认 `drain_latest`**：`pc.receive.live` 与 `pc.ros2.pointcloud_node` 会清空 ZMQ 已到达积压，只配最新完整帧对；`--no-drain-latest` 关闭，`record_pairs` 默认保持无损。Pi 环回、30 fps 推流 + 模拟 ~20 fps 慢消费（每对 45 ms）8 s：收包年龄 p50 1238→22 ms、p95 2010→36 ms；处理完 p50 1284→67 ms、p95 2055→81 ms。`PairingStats` 新增 `discarded`，live summary `prefetch` 新增 `drain_latest`。
- **libcamera SyncMode**：Pi 生产配置已改用 `sync.mode: libcamera`、`sync_frames: 100`（左 Server/右 Client），30 s A/B 各 900 对 0 掉帧、30.0 fps：skew 中位 -0.098→-0.017 ms、p95 -0.090→0.020 ms；90 s 带载 2700 对中位 -0.017 ms、p95 0.028 ms。回退：YAML 改 `mode: p_controller` 或 `--sync-mode p_controller`；旧驱动不支持 SyncMode 时也会走回退值。
- **Pi 时间同步**：已安装 chrony（默认 pool + `rtcsync` + `makestep 1 3`），NTP 偏移从 +48 ms 降到 RMS offset ~1 ms；Mac 上线后再测跨机对齐。
- **未改默认**：SGBM ROI 小裁剪省 12–20% 但减少全景点云/边缘可靠目标；点云 0.03/stride2 快约 4.9×，放在可选 `configs/pc640_nav.yaml`，默认仍 `pc640_live.yaml` 的 5 mm。完整表格与限制见 [延迟优化报告 §3.9](latency_optimization.md)。

## 还没解决

- 30 fps 已在有线、3 路、七格异步预览下验收；Host 解码后→结果 p95 age 103 ms，低于 4 帧预算 133 ms。
- Host 解码后→结果 p50 age 68 ms，比 2 帧预算 67 ms 高约 1 ms；已在误差边缘，不再靠砍精度硬压。
- 时域滤波在 3 路下是隔 3 帧的 IIR，快速运动会有拖影。
- 弱光、白墙的覆盖问题不是调 SGBM 能解决的。
