# Pi ↔ PC 联调运行手册

按顺序做四件事：**最短链路 → 标定 → 在线处理 → 离线复算**。
每一步都有明确的"看到什么才算通"。

> 既支持 synthetic 同机自检，也已用双 IMX219 在 Pi 5 → 千兆直连 → Mac M2 跑过真实流。实时看二维 + ROS 点云请用[共享节点](ros2_foxglove.md#mac-start)；仅需二维/保存 PLY 见 §3.4。§3.3.1–2 的性能数字是对应历史运行的对照，不是共享节点的验收数据。

## 0. 一次性准备

**Pi：**

```bash
hostname -I                     # 记下 IP，例如 192.168.1.10
ip -4 addr | grep inet
sudo apt install -y python3-opencv python3-picamera2 python3-zmq
python -c "import cv2, picamera2, zmq; print(cv2.__version__)"
```

**PC：**

```bash
ping <PI_IP>                    # 先确认二层可达
python -c "import cv2, zmq; print(cv2.__version__)"
```

**Linux PC（任意发行版/架构）：** 视觉链路原生 `pip install -r requirements-linux-cpu.txt`（NVIDIA 机器用
`requirements-pc.txt`），**不需要编译**；ROS 2 优先用发行版 apt，只有没有原生 ROS 2 时才用容器。
选型矩阵与镜像复用（tar / buildx）见 [`docs/portability.md`](portability.md)。

**macOS PC：** 现役 M2 的共享预览/ROS 2 节点使用[原生 robostack Humble](ros2_macos.md)。只做视觉处理可用 `requirements-macos.txt`；[Docker Humble](macos_docker.md) 是没有原生 ROS 时的备选，不是同时启动的另一套处理进程。

**端口：** Pi 绑定 `5555`（视频帧）和 `5556`（时间戳旁路）。两端防火墙都要放行 TCP 5555/5556。
PC 是客户端（SUB connect），不需要开放入站。Docker 里访问宿主机用
`host.docker.internal:5555`，不要写 `127.0.0.1`。

## 1. 最短链路：先不要标定

目的：确认"Pi 能发、PC 能按 pair_id 收"。

**Pi：**

```bash
cd /path/to/raspberry-pi
python -m pi.service --config configs/pi.yaml \
    --record-root data/recordings/smoke --frames 300
```

**PC（建议先启动它，SUB 连接后 Pi 再发，避免 PUB/SUB 慢加入丢首帧）：**

```bash
cd /path/to/macos-pc
python -m pc.receive.record_pairs --endpoint tcp://<PI_IP>:5555 \
    --out data/recordings/smoke_pc --max-pairs 100 --idle-timeout 30
```

看到什么才算通：

- PC 端 `summary.json` 里 `emitted > 0`，`orphans ≈ 0`，`duplicates ≈ 0`；
- `ts_diff_ms.median` 有具体数字；
- `data/recordings/smoke_pc/pairs.jsonl` 每行左右文件名都存在，打开看是同一时刻的左右图。

如果 `emitted=0`：先查 Pi 是否真的 bind 成功（`ss -ltnp | grep 5555`）、IP/端口、防火墙。
如果 `orphans` 很多：左右 `pair_id` 没对齐，或 PC 启动太晚错过了同一对的另一侧。

## 2. 标定

### 2a. 采棋盘格（Pi 端当拍当验）

标定板：**A3、9×6 内角点、30 mm 方格**，实物已做好（2026-11-21），文件在 `../artifacts/calibration/`，
做法、翘曲风险与采图前检查清单见 `../artifacts/calibration/README.md`。

用 Pi 端的采集工具，它只在两只眼都检出完整棋盘时落盘，并提示 3x3 网格里还缺哪个方位
（裸录 150 对、标定时才发现只有 9 对能用，是最常见的返工）：

```bash
python -m pi.tools.capture_calib --out data/recordings/calib_board \\
    --target 15 --attempts 120 --width 1640 --height 1232
```

采完先体检（`make check-calib CALIB_ROOT=...`），判据与失败对照表见
[`calibration_capture.md`](calibration_capture.md)。

### 2b. 在 PC 上直接标定（无需手工分左右目录）

```bash
python -m pc.calib.cli calibrate --replay-root data/recordings/calib_board \
    --pattern 9x6 --square-mm 30.0 --out data/calib/stereo_calib.npz
python -m pc.calib.cli inspect --calib data/calib/stereo_calib.npz
```

没有棋盘格的帧会被自动跳过（日志会列出下标），所以多录一些没关系。
方格尺寸用卡尺实测，**不要用标称值**。

通过标准：

- 单目 RMS < 0.3 px，双目 RMS < 0.5 px；
- 极线 `|dy|` 中位数接近 0；
- `B` 与卷尺量到的基线接近（差 1% 以内）；
- 不达标先重采，不要改算法。

> 也可以用 `--left data/calib/left --right data/calib/right` 读两个目录（文件名排序一一对应）。

## 3. 在线联动

现役 v4 同时看二维预览与 ROS 原色点云：先在 Mac 按[共享节点命令](ros2_foxglove.md#mac-start)启动接收，再从 Pi 仓库运行 `.venv/bin/python -m pi.service --backend picamera2 --config configs/pi_stream640.yaml`。Pi 保留全视场缩到 640×480，主线 JPEG 质量为 90；只比较源图压缩时可在 Pi 加 `--jpeg-quality 95`，不要同时改变帧率、视场或标定。

下面是**不跑 ROS 的独立视觉流程**；不要与上面的共享节点在同一路实机流上并开。

**Pi**（基础配置，保持运行）：

```bash
python -m pi.service --config configs/pi.yaml
```

**PC**（另开终端）：

```bash
python -m pc.receive.live --endpoint tcp://<PI_IP>:5555 \
    --calib data/calib/stereo_calib.npz \
    --out runs/live --save-every 30
```

每帧输出一行 `[live] pair=... objects=... total=...ms`，并在 `runs/live/` 写：

- `objects.jsonl`：每帧物体列表（`center_3d`、`bbox_2d`、`depth_source`、`valid_ratio`）；
- `overlay_00030.png`：检测框 + 质心 + 深度；
- `source_00030.png`：每像素来源（绿=SGBM，蓝=学习型）；
- `summary.json`：帧数、fps、各阶段耗时。

先看 overlay 里的框和深度是否合理，再看 `objects.jsonl` 的数字。
**第一次联调不要求精度**，先要求"稳定出物体、不漏帧、深度不跳飞"。


### 3.1 完整链路实测（2026-11-28，v4 支架 + `--rotate 90`）

Pi 推流 → Mac 校正 / SGBM / 深度 / 点云 / 物体，全程真实相机，跑通。
两台机器的配置文件要点：`camera` 必须写 1640×1232 / 15 fps（`pi.service` 的 CLI 不暴露这几项）；
Mac 没有 ultralytics 时用 `detect.backend: color`；`max_skew_ms: 1000` 只是不让 1640×1232 下的
同步环抖动直接中止采集（这个分辨率下 P 环不收敛，标定/静态场景不需要帧同步）。

```bash
# Pi
python -m pi.service --config /tmp/pi_e2e.yaml --backend picamera2 \
    --frames 600 --encoding jpeg --out /tmp/pi_e2e_stats.json
# Mac
python -m pc.receive.live --endpoint tcp://10.42.0.1:5555 \
    --calib /tmp/stereo_calib.npz --config /tmp/pc_e2e.yaml \
    --out runs/e2e_live --max-pairs 6 --save-every 1 --save-cloud-every 1
```

| 指标 | 默认 `texture_threshold=6` | 调到 `2` + `num_disparities=128` |
|---|---|---|
| Pi 采集 | 600 对 / 40 s（15.0 fps）/ dropped 0 | 同左 |
| Pi 推流 | 1200 帧 0 丢、213 MB、173.8 KB/帧、`throttled=0x0` | 同左 |
| Mac 端到端 | 2.32 fps，每对 median 318 ms（SGBM 142–163 ms） | 2.19 fps，median 344 ms |
| 视差有效覆盖 | 3.3% | **12.8%** |
| 点云点数（voxel 0.03） | ≈2000 | **≈4700** |
| 输出物体 | 0 | **2**（`objects.jsonl` 有 `center_3d`） |

- 点云实测（`cloud_00001.ply`，binary little endian，x/y/z + rgb）：z 的 p1/p50/p99 = **0.78 / 1.90 / 2.50 m**，
  x ±0.95 m、y ±1.24 m，与室内场景量级一致。
- `texture_threshold` 是 SGBM 覆盖的真正瓶颈：同一对帧上 SGBM 原始有效 57.6%，融合后只剩 3.4%；
  单独把阈值降到 4 → 5.3%、降到 2 → 12.1%，而 `lr_max_diff` 1→4 几乎无变化（3.41%→3.49%）。
  （这张表是 1640 时代、且融合阶段还有第二道纹理门时测的；2026-11-28 起第二道门默认关掉，见 §3.3。）
  默认值 6 是「只信强纹理」的保守选择；暗光/白墙场景要更密的深度，显式在 config 里降到 2–3。
- ROS 2 这一跳**已在 Mac 上跑通**（2026-11-28，robostack humble）：`pointcloud_node` 实时约 **2500 点/帧、5 Hz**，
  `/stereo/points`、`/stereo/depth`、`/stereo/left/image_rect`、`/stereo/objects` 四个话题都在发，Foxglove bridge 8765 通。
  注意 `ros2` 子命令要加 `--no-daemon`，RMW 用默认 CycloneDDS；细节见 [`ros2_macos.md`](ros2_macos.md) 与 §7。

### 3.2 调参旋钮：近距视差范围、中值、WLS（2026-11-28 实测）

默认 `num_disparities=96` 在 f≈1231 px、B≈80 mm 时最近只能测到 `f*B/96 ≈ 1.03 m`；
桌面/机械臂近距会直接测不到（或错配到别的周期）。按 stereo_image_proc 的通用做法
（视差范围取 16 的倍数、`min_disparity` 保持 0），加了一个几何开关：

```yaml
sgbm:
  min_depth_m: 0.5      # 0 = 关闭自动；>0 时按 f*B/Z 自动定 num_disparities
  max_disparities: 256  # 上限，越大越慢
```

| `min_depth_m` | 需要的视差 `f*B/Z` | 实际（向上取 16） | Mac 上 SGBM 耗时（8 对 median） |
|---|---|---|---|
| 关闭（96） | — | 96 | 155 ms |
| 1.0 m | 98.5 | 112 | — |
| 0.5 m | 197.0 | 208 | 246 ms |
| 0.3 m | 328.2 | 256（被 max 截断） | — |

- 代价近似线性：96→208 时 Mac 上 155→246 ms（+58%）；Pi 上更明显（2.07→4.45 s）。实时档位见 §3.3（半分辨率 + tex3）。
- 同一批 8 对（远景 ≈1.9 m）上，128/208 的原始覆盖反而从 53.4% 掉到 49.5%/44.4%——
  远处不需要那么大范围，多出来的范围只是变慢、还更容易被别的周期骗到。**按场景开，不要常开**。

后处理两个可选开关（默认 `none`，同一批 12 对静态帧实测）：

```yaml
sgbm:
  postprocess: median   # none | median | wls
  median_ksize: 3
  wls_lambda: 8000.0
  wls_sigma_color: 1.5
```

| 方案 | 原始 SGBM 覆盖 | 融合后覆盖 | 孤立尖刺占比 | Mac SGBM 耗时 |
|---|---|---|---|---|
| baseline | 53.7% | 3.6% | 0.20% | 138 ms |
| `median`（3x3） | 54.1% | 3.6% | **0.10%** | 165 ms |
| `wls` | **92.2%** | 2.0% | — | 160 ms |

- `median` 只当点云降噪用：尖刺减半、覆盖不变、+20% 耗时。
- `wls` 会把低纹理大面积抹平成连续视差（92% 覆盖），但这些值与右目原始视差不一致，
  过不了左右一致性检查，融合后反而比 baseline 少（2.0% < 3.6%）。**只适合看密度图，不要进度量链路**。
- 也按 OpenCV/RealSense 案例试过匹配前 CLAHE：本场景把原始覆盖从 53.7% 压到 43.9%
  （把画面压暗到 10%/6% 再试仍然更低），原因推测是放大噪声、改变了代价分布。
  **这个开关没有保留**（试完就删），别把 CLAHE 当低纹理的万灵药。

结论：真正有用的是 ①`texture_threshold`（覆盖第一旋钮）②`min_depth_m`（近距几何硬约束）。
median/WLS 默认关，按需开。
#### 3.2.1 近距实测：桌面上的打印机/鼠标/键盘（2026-11-28）

把相机对着书桌支架（打印机、鼠标、键盘、2 m 外的墙），抓一对 1640×1232、v4 + `--rotate 90`，
两种配置各跑一次（产物：`artifacts/near_range_2026-11-28/near_range_compare.png`，左=校正图、中=96、右=208）：

| 指标 | 默认 96 | `min_depth_m: 0.5`（208） |
|---|---|---|
| 融合后覆盖 | 3.58% | **5.19%** |
| 深度 < 1 m 的像素占比 | **0.00%** | **2.81%** |
| 最近可测 Z（= max 视差） | 1.034 m | **0.480 m** |
| 深度 p1 / p10 / p50 | 1.034 / 1.073 / 1.166 m | 0.480 / 0.705 / 0.913 m |
| Mac SGBM / 单对总耗时 | 166 / 408 ms | 244 / 446 ms |
| Pi 上 SGBM 耗时（只看量级） | 2.07 s | 4.45 s |

- 画面里键盘前沿、鼠标、打印机底部这些 <1 m 的面，**96 全部是洞**；208 才出来（橙色=近）。
- 代价在目标机 Mac 上只有 **+78 ms SGBM / +38 ms 整对**；Pi 上翻倍，但 Pi 本来不跑 SGBM。
- 键盘约 0.5 m，正好压在 208 的 0.48 m 边界上——**再近就要 `min_depth_m: 0.4`（256）**。
- 还没有卷尺真值：这一条只证明「近距面能测出来」，度量精度仍以标定验收（§5.3）为准。

### 3.3 640×480 实时档（2026-11-28 实测，主线）

桌面/近距场景不需要 1640×1232 的带宽和算力：Pi 仍按 1640 采集（保 FOV），**推流前缩到 640×480**
（`cv2.resize(INTER_AREA)`：1640/640 = 2.5625、1232/480 = 2.567，约 **6.6 个源像素面积平均成 1 个**，不是 4 个），
PC 用「同一批 1640 标定数据缩到 640」标出来的 `stereo_calib_640.npz` 校正。

```yaml
# Pi：/tmp/pi640s.yaml
camera: {backend: picamera2, width: 1640, height: 1232, fps: 15, max_skew_ms: 1000}
stream: {endpoint: "tcp://0.0.0.0:5555", encoding: jpeg, jpeg_quality: 90, width: 640, height: 480}

# PC：/tmp/pc640s.yaml
camera: {width: 640, height: 480, fps: 15}
sgbm: {min_depth_m: 0.5, texture_threshold: 4.0, fuse_texture_gate: false}
```

| 指标 | 1640 全分辨率 | **640 降采样** |
|---|---|---|
| Pi 采集 | 15 fps、dropped 0 | 15 fps、dropped 0 |
| Pi 推流 | 173.8 KB/帧 | **48.7 KB/帧**、0 丢（`throttled=0x0`） |
| Mac 吞吐 | 2.25–2.32 fps | **约 13 fps**（15 fps 源）+ 单对 median **57 ms**（SGBM 20 ms） |
| 融合覆盖 | 3.3% | **32%**（`fuse_texture_gate: false`；若打开并设 4 只有 16%） |
| 点云（stride 2 / voxel 3 cm） | ≈2000 点 | **≈2900 点**，每对 4 个物体 |
| 极线残差（SIFT `|dy|`） | 1.26 px | 0.75 px |
| 0.745 m 打印机（近簇中位） | 0.754 m（+1.2%） | 0.758–0.762 m（+1.7%） |

- 单对 57 ms 意味着处理能力约 17 fps，**瓶颈回到 Pi 的 15 fps 采集**，PC 端不再是瓶颈。
- 融合阶段原来还按 5×5 局部标准差卡第二道纹理门，而 SGBM 已经按 `texture_threshold` 过滤过：
  同一批帧门限 6→13.1%、4→16.4%、2→22.3%、关→32.1%，近簇中位深度和 IQR 都不变，
  孤立尖刺反而从 7.75% 降到 3.17%。所以默认 `sgbm.fuse_texture_gate: false`，要保守再打开。
- 640 的标定：把 20 对 1640 录制整体缩到 640 再标，RMS 0.241 px、f 482.8 px、baseline 80.195 mm；
  见 `docs/calibration_capture.md` §5.4。**别用原生 640×480 模式配这份标定**——IMX219 的 640 模式是
  1640 网格的中心裁切（1:1，不缩放），FOV 只有 39%，两者不是同一个投影。
- 精细测量/远距仍用 1640 全分辨率（`docs/calibration_capture.md` §5.3）；`sgbm.scale: 0.5` 是另一条路
  （半分辨率匹配、视差上采样），在 640 输入上已无意义。

> **2026-12-05 更新**：动态档已改为线程采集 + 最近帧配对，15.0 fps、0 drop、
> skew 中位 <0.1 ms；精度用 `pc640_live` 的时域滤波。IMX219 mode 4 支持 0.1–40 fps，
> 30/40 fps 采集已验证（301/400 对/10 s、均 0 drop），但 Mac 单管线约 17 fps；
> 2–3 路帧级并行离屏约 29–34 fps，但延迟和时域状态未集成，30/40 fps 仍是实验档。`pc640_live` 点云改为 5 mm 体素约 10k–13k 点/帧，不降采样约 80k；
> 低光墙 Lux 0.35 时有效深度约 10%，密度受曝光限制。当前命令与数字见
> [动态实时档](live_tuning.md)。下面 2026-11-29 的表格保留为历史基线。

#### 3.3.1 同帧优化与独立视觉流程实测（2026-11-29）

下面表格是 2026-11-29 的历史基线。命令已换成 2026-12-04 动态档（新件 fpc_down，rotation 0）；旧 v4 录制回放请用当时命令与旧 npz。

```bash
# 现役 Mac：用独立发布目录，不动旧工作区；--out 用新目录
cd ~/stereo/releases/640-bgr-20261129/macos-pc
~/stereo/.venv/bin/python -m pc.receive.live --endpoint tcp://10.42.0.1:5555 \
  --calib data/calib/stereo_calib_640.npz --config configs/pc640_live.yaml \
  --out "runs/live-$(date +%Y%m%d-%H%M%S)" --preview-host 127.0.0.1 --preview-port 8080 \
  --preview-cloud --save-cloud-every 50
# Pi：从 raspberry-pi 工作目录运行
.venv/bin/python -m pi.service --backend picamera2 --config configs/pi_stream640_live.yaml
```

| Mac M2，640×480 输入 | 改前 | 改后 |
|---|---:|---:|
| 同 32 对实景，平均处理耗时 | 49.56 ms/对 | **44.11 ms/对（−11.0%）** |
| 对应纯处理吞吐（不含采集、解码、预览和写盘） | 20.18 对/s | **22.67 对/s（+12.4%）** |
| 另一组 20 对旧棋盘，同帧平均 | 51.07 ms/对 | 44.51 ms/对 |

实景是从修正红蓝顺序后的双相机 JPEG 解码并无损保存的。两份代码用同一解释器、配置、标定；按旧/新/新/旧顺序各跑一场，每场预热 12 对，32 对循环 4 遍计时。另起管线逐帧比对：输入、校正图、双向视差及掩码、融合来源、深度（含 NaN）、检测/物体/地面和有序彩色点云，除耗时外全部相同。主要省在融合（6.95→4.01 ms）和地面/物体聚合（12.00→9.48 ms），不是换模型或放宽筛选。

真实联网另测：接收端连续输出 150 对（ID 0…149，无缺号），按首末完成帧计 **15.20 对/s**，在线处理项中位 **43.49 ms**。同时取到浏览器快照和三份 PLY。若连等 Pi 启动及关预览的时间一起算，进程报告是 10.70 对/s；两者都不是 22.67 对/s 的纯计算指标。曝光时间差绝对值中位 32.0 ms、P95 67.5 ms，运动精度仍不保证。

复测：把同一版本的 `tools/benchmark_pipeline.py` 放到待比对的两套代码中；在各自 host 目录用相同的录制、配置、标定及 Python 执行（路径可用绝对路径）。先在旧版设 `--out /tmp/stereo-base.json`，再在新版改输出并加 `--reference /tmp/stereo-base.json`；不一致返回非零，并报告第一个不同字段。运行示例：

```bash
~/stereo/.venv/bin/python -m tools.benchmark_pipeline --replay-root "$REPLAY" \
  --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
  --max-pairs 32 --warmup 12 --repeats 4 --out /tmp/stereo-opt.json --reference /tmp/stereo-base.json
```

#### 3.3.2 把点云和 ROS 封包也计入（旧 v4，2026-11-29）

上一节只计双目处理。这次用同一批 **32 对真实输入**、同一台 M2、同一套 robostack Python 3.14 / NumPy 2.5.5 / OpenCV 5.1.0 跑旧→新→新→旧；每场 10 对预热、32 对循环 3 遍。保留原 640 标定（顺时针 90°）、匹配参数、stride 2 和 3 cm 体素。

| 每对均值（ms，不含采集、解码、DDS 传输或显示） | 改前 | 改后 |
|---|---:|---:|
| 双目处理 | 44.89 | 44.59 |
| 生成有序彩色体素点云 | 6.92 | 4.07 |
| 组装 ROS 点云、左图、深度、CameraInfo | 63.87 | 1.20 |
| 上面三段合计 | **115.68** | **49.86** |

关键不是减少点：常用范围内用一个可稳定排序的整数表示三轴体素，超范围仍用旧排序；ROS 图像和点云交给公开 setter 的是消息自己持有的连续字节数组，避免逐字节检查/转装。默认独立 r/g/b 的消息数据、点序、字段与同输入基线一致；另用普通 venv 严格核对 32/32 的视差、掩码、深度、物体及有序点云。这里的 **−56.9% 是算到消息就绪为止的耗时，不是摄像头或面板帧率**。

此前 release03 用独立 `live` + ROS 两个进程同时运行，是分进程对照，不是共享节点的数据：点云实收 9.24 Hz，Studio 单次最多绘制 15,614 点；Pi 采集丢 1、发送队列丢 6，120 对预览缺 7 个编号。参见[release03 实机记录](ros2_foxglove.md#release03-result)。

要看 3D，用发布参数 `--cloud-colors packed-rgb` 和[本机连接与布局步骤](ros2_foxglove.md#viewer-connect)；仍使用同一个点云话题、每点 16 B。保留默认参数给依赖独立 r/g/b 的既有程序。只要 2D 预览则用下一节，不需要 ROS。

#### 3.3.3 亚像素细化等价提速（2026-11-29 晚）

这一轮只改亚像素细化：右图三个偏移共用一次映射计算、代价图原地相减，去掉每次 `np.where` 整图拷贝和重复 float 转换。视差范围、SGBM 代价、LR/唯一性/纹理/地面剔除、检测和点云筛选都没动。

同一批 32 对真实输入、同一台 M2、同一解释器与配置（`configs/pc640.yaml`、640 标定顺时针 90°），每场预热 10 对、32 对循环 3 遍：

| 每对纯处理耗时（ms，不含采集、解码、预览、ROS） | 改前 | 改后 |
|---|---:|---:|
| p50 | 41.161 | **39.368** |
| p95 | 50.436 | **45.278** |
| 平均 | 42.577 | 40.543 |

另起管线逐帧比对：校正图、视差、掩码、深度（含 NaN）、物体、有序彩色点云 32/32 对逐位相同；`tests/test_subpixel_equivalence.py` 5 项覆盖同一性质。复测命令：

```bash
~/stereo/.venv/bin/python -m tools.benchmark_pipeline --replay-root "$REPLAY" \
  --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
  --max-pairs 32 --warmup 10 --repeats 3 --out /tmp/subpixel-opt.json --reference /tmp/subpixel-base.json
```

这只省亚像素一段，百分比自然小于 §3.3.2 的点云+ROS 封包；不要把这些 ms 或百分比与上面的数字相加。

#### 3.3.4 远距点云档与远距评估（可选，2026-11-29）

默认仍用 `configs/pc640.yaml`。需要看更远的点时用 `configs/pc640_far.yaml`：它与主线**唯一**差别是 `pointcloud.max_depth_m` 6→10 米。裁剪发生在测深之后，深度图、检测、视差、掩码和颜色对齐全部不变（`tests/test_far_refine.py`），也不会把无效像素填成点。

同一批合成真值上，点云里左目真值覆盖的点数（同 stride、同体素）：

| 真值距离 | 6 m 裁剪 | 10 m 裁剪 |
|---|---:|---:|
| 6 m | 82,347 | 173,141 |
| 8 m | 8,860 | 201,691 |
| 10 m | 3,036 | 130,850 |

点数变多不等于测得更准：640 档在 10 m 处 1/16 px 的理论深度分辨只有 0.161 m；合成墙场景里 10 m 档覆盖 51.2%、中位误差 0.53 m、p95 9.1 m、误差 ≤5% 的可用点占 25.3%（6 m 档为 49.1% / 0.32 m / 5.37 m / 23.2%）。远距要可靠仍得上 1640 全分辨率、近距纹理和更好照明，不能靠放宽裁剪得到。

复现/评估用公开的生产管线，不另写估计器：

```bash
~/stereo/.venv/bin/python -m tools.benchmark_range \
  --baseline configs/pc640.yaml --candidate configs/pc640_far.yaml \
  --calib data/calib/stereo_calib_640.npz --out "runs/far-truth-lab/$(date +%Y%m%d-%H%M%S)"
```

合成模式逐距离、逐材质/几何 seed 渲染连续真值相机；有 `--recording` 时必须同时给独立测量的 `--labels`（校正左目的 Z 与 ROI），否则以退出码 2 拒绝，不会把估算视差当真值。产物写到 `--out` 下：Markdown 摘要（summary.md）、report.json、groups.csv、per_frame.csv、cloud.csv；同一 `--out` 已有 report.json 时拒绝覆盖，避免两次结果混在一起。

近场档与 numDisparities 扫描见 [near_num_disparities.md](near_num_disparities.md)。

### 3.4 浏览器预览：共享节点或独立视觉流程（二选一）

**预览 + ROS**：沿用[共享节点命令](ros2_foxglove.md#mac-start)。一个 `pc.ros2.pointcloud_node` 对 Pi 只订阅一次，每个收到的图像对只跑一次算法、更新一次预览；ROS 单独按 `--publish-hz 10` 取最新结果。不要再起 `pc.receive.live`。

**只看预览，或需要保存视觉产物而不发 ROS**：可在 Mac 视觉 venv 单独运行原工具。示例显式只绑回环；`--out` 用新目录。

```bash
~/stereo/.venv/bin/python -m pc.receive.live \
    --endpoint tcp://10.42.0.1:5555 \
    --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
    --out "runs/preview-$(date +%Y%m%d-%H%M%S)" \
    --preview-host 127.0.0.1 --preview-port 8080
```

在 Mac 打开 `http://127.0.0.1:8080/`。从另一台授权显示机访问时，在显示机运行 `ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 mac@10.42.0.190`，再打开同一回环地址。如果[3D 隧道](ros2_foxglove.md#viewer-connect)已转发 8080，不要重复建立；无需在局域网开放浏览器端口。

| 画面或端点 | 如何读取 |
|---|---|
| 左图 / 右图 | 左为校正图、物体框与深度标签；右为 Turbo 深度伪彩，黑色是无效深度，不是近点。 |
| 底部状态条 | 默认显示逐帧 `Z 2-98%`，颜色会随场景变化。加 `--preview-depth-range .5 4` 后显示 `Z fixed`：相同深度跨帧同色，超界有效值按端点着色。只固定预览色标，不改测距、深度数据或点云筛选。 |
| `/snapshot.jpg` / `/stats.json` | 单帧画面 / 当前统计。共享节点分别给 `processed_pairs`、`pair_id`、`fps` 和 `ros_pairs`、`ros_pair_id`、`ros_fps`；后者是节点发布，不是订阅实收或浏览器绘制率。 |

不加 `--preview-port`（或设为 0）即关闭。`--preview-scale`、`--save-cloud-every`、`--out` 等是独立 `live` 的选项，不要复制给 ROS 节点；需复算/存 PLY 时也可对已有录制单独回放。预览展示的是 **Mac 计算之后**的校正图和深度，不是 Pi 的原始视频。

## 4. 离线复算（同一份数据反复调参）

```bash
python -m pc.receive.live --replay-root data/recordings/smoke_pc \
    --calib data/calib/stereo_calib.npz --out runs/replay

python -m tools.compression_report --replay-root data/recordings/smoke_pc \
    --calib data/calib/stereo_calib.npz --out runs/compression --max-frames 200

python -m tools.motion_jitter --replay-root data/recordings/static \
    --calib data/calib/stereo_calib.npz --out runs/jitter_static.json

# 运动场景时差（先静止基线，再逐段；做法与判据见 docs/motion_measurement.md）
python -m tools.motion_speed --static-root data/recordings/motion/static \
    --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
    --static-frames 30 --out runs/motion/static.json
python -m tools.motion_speed --replay-root data/recordings/motion/slow \
    --static-json runs/motion/static.json --calib data/calib/stereo_calib_640.npz \
    --config configs/pc640.yaml --out runs/motion/slow.json
```

## 5. 端口与常见故障

| 现象 | 检查 |
|---|---|
| PC 一帧都收不到 | Pi `ss -ltnp \| grep 5555`；`ping <PI_IP>`；防火墙；endpoint 是否写成 Pi 的 IP 而不是 127.0.0.1 |
| 只有 orphan | PC 启动晚于 Pi；`--stale` 太小；左右 pair_id 生成逻辑 |
| 有 pair 但解码失败 | JPEG 载荷损坏；检查 MTU/网络；先降 `jpeg_quality` |
| 物体框对但深度离谱 | 是否用了 `pc.calib.cli synthetic` 的假内参；`--calib` 是否指向实机标定 |
| 框的位置整体偏移 | 标定分辨率与运行分辨率不一致；看 pipeline 启动告警 |
| 只有右目/左目 | Pi 侧 `rpicam-hello --list-cameras`；CSI 排线 |
| 在线 fps 低 | PC 端 SGBM 参数、检测器；先 `--detect` 换成 color 排除 YOLO |

## 6. 第一次联调的验收清单

- [ ] 两个相机都能单独出图；
- [ ] PC 收到成对帧，`orphans=0`；
- [ ] 标定 RMS 达标，极线 `|dy|` 接近 0；
- [ ] 在线跑 100 对不崩，overlay 正常；
- [ ] 静止目标深度抖动 < 基线 1–2%；
- [ ] 记录 Pi 全开时的 CPU/温度/是否降频；
- [ ] 记录一段已知距离（0.5 m / 1 m）做绝对误差表。

## 7. ROS 2 / Foxglove 联调（在装了 ROS 2 的 PC 上）

> **Mac 上装法见 [`ros2_macos.md`](ros2_macos.md)**（robostack conda，已装好；没有 rviz2，可视化用 Foxglove）。
> 下面 `source /opt/ros/humble/setup.bash` 是 Ubuntu 的写法，Mac 用 `micromamba activate ros`。
> macOS 两个坑：`ros2` CLI 加 **`--no-daemon`**；DDS 保持默认 **CycloneDDS**（切 fastrtps 后 ~1 MB 的 Image 大量丢）。

先确认纯 Python 管线能出点云（不需要 ROS 2）：

```bash
python -m pc.receive.live --replay-root data/recordings/day1 \
    --calib data/calib/stereo_calib.npz --out runs/live --save-cloud-every 10
```

上面的可选离线命令结束后，切换 ROS 环境运行**一个**共享节点；不要另外再起在线 `live`：

```bash
source /opt/ros/humble/setup.bash  # 仅 Linux；现役 Mac 激活 robostack ros
python -m pc.ros2.pointcloud_node --config configs/pc640.yaml --calib data/calib/stereo_calib_640.npz \
    --endpoint tcp://10.42.0.1:5555 --publish-hz 10 --cloud-colors packed-rgb --preview-port 8080
# 另一 ROS 终端；只监听回环。SDK 客户端连 18765，Studio 1.87 通过只读中继连 18766
ros2 run foxglove_bridge foxglove_bridge --ros-args -p address:=127.0.0.1 -p port:=18765
```

检查顺序：

1. `http://127.0.0.1:8080/stats.json` 的 `processed_pairs` 应递增；`ros2 topic hz /stereo/points` 单独测 ROS 实收。`--publish-hz` 是发布上限，不是相机或预览帧率；
2. `ros2 topic echo /stereo/left/camera_info --once` 的 `width/height` 与深度图一致；
3. 在原生布局中看 `/stereo/points`，Studio 1.87 的界面选 **BGR (packed)**（布局值 `colorMode=rgb`），不要选带 alpha 的模式；
4. 固定坐标系选消息头的 `camera_left`，不需要 TF。仅在需要别的坐标系时提供真实变换；
5. 端到端延迟、CPU/内存分别记录。独立 `live` 的 `summary.json.resources` 只计该进程，不是共享节点的性能数据。

常见故障：

| 现象 | 检查 |
|---|---|
| Foxglove 点云全白/全黑或透明 | 用 `--cloud-colors packed-rgb`，字段 `rgb`、Studio 1.87 的 **BGR (packed)**，不要用 RGBA（高字节为 0）；确认固定坐标系 `camera_left` |
| 点云不动/重叠 | TF 是否重复发布；decay 是否过大 |
| RTAB-Map 不同步 | 图像、深度、camera_info 是否同一 `stamp`、同一尺寸 |
| 代价地图 CPU 高 | 是否绕过体素直接喂了稠密点云；`/stereo/points` 应已降采样 |
