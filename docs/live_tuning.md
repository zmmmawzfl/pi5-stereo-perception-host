# 动态实时档：采集同步、帧率与精度

本文记录 2026-12-04 的实机优化。结论先说：**旧版只有 9 fps 不是 CPU 不够，而是
15 fps 相机被两处串行/夹紧逻辑丢掉了 40% 的帧**；改完后 Pi 稳定 15.0 fps、
0 drop，Mac 端到端 15.0 fps，单帧中位约 48–52 ms。

## 1. 旧版为什么只有 9 fps

### 1.1 同步环被 40 ms 夹死

`SyncConfig` 的默认上限是 `max_frame_us=40_000`，而 15 fps 的标称周期是
`1_000_000 / 15 = 66_667 us`。P 控制器每次算出的周期都被夹到 40 ms，
Pi 采集后端还会再按 `0.8*base..1.2*base` 夹一次，实际落到 53.3 ms。
结果左右目不是同一个周期，相位一直漂；30 ms 门限下 152 对里丢掉 80 对
（47% 通过），端到端只有 **9.15 fps**。

修复：两个仓库的 `shared/config.py` 默认改为 `max_frame_us=120_000`；
`configs/pi_stream640_live.yaml` 显式写 `min/max_frame_us = 64667/68667`。

### 1.2 先左后右串行取帧

旧 `_grab_once()` 先 `capture_request()` 左目，再取右目；右目天然晚
20–50 ms。同步环只能改右目周期，不能改相位，启动要 20 s 以上才能追上；
偶发一次漏帧又会把相位重新拉开。

修复：左右各一个采集线程持续取帧，主线程按 `SensorTimestamp` 选最近的一对。
右目晚到 50 ms 时，丢掉旧的左帧，等下一帧左目（约 +66 ms）与右目配，
最近差约 16 ms，而不是硬配 50 ms。代码在
`raspberry-pi/pi/capture/picamera2_backend.py`。

## 2. 实测

### 2.1 采集

| 场景 | 结果 |
|---|---:|
| 旧：30 ms 门限、40 ms 夹紧 | 72/152 对，**9.1 fps**，dropped 80 |
| 修上限、仍串行、60 s | 765/901 对，12.7 fps，P90 skew 44 ms |
| **线程配对、30 ms 门限、30 s** | **451/451 对，15.0 fps，0 drop**，skew 中位 **-0.022 ms**，max 6.9 ms |
| 线程配对 + 直播 110 s | **15.0 fps**，skew 中位约 **-0.04 ms** |

### 2.2 Mac 在线处理

默认 `configs/pc640.yaml`（N=80，无时域滤波），1131 帧 / 75.3 s：

- **15.01 fps**
- 单帧 mean 47.73 / p50 47.56 / p95 51.71 / max 95.32 ms
- 覆盖率 mean 55.66%（近距衣柜/走廊场景）

`configs/pc640_live.yaml`（开启时域滤波），1160 帧 / 77.2 s：

- **15.01 fps**
- 单帧 mean 51.56 / p50 51.75 / p95 56.20 / max 92.47 ms
- 覆盖率 mean 59.59%

> 覆盖率是场景相关值，不能拿 55% 和 59% 直接当算法优劣；时域滤波的对照见 §3。

### 2.3 30 fps 采集：相机够，Mac 处理不够

IMX219 的 mode 4 是 1640x1232 全视场 2x2 binning，规格 0.1–40 fps；
15 fps 是旧配置，不是硬件上限。`configs/pi_stream640_live30.yaml` 用 30 fps
采集、20 ms 配对门限，10 s 实测：

| 项目 | 结果 |
|---|---:|
| 配对数 | **301 对 / 10 s = 30.0 fps** |
| dropped | 0 |
| skew 中位 / max | **0.019 ms / 0.368 ms** |
| period | 33332 us |

但 Mac 单帧仍是 **48–52 ms**，30 fps 源跑 35 s 只处理 598 对（**17.1 fps**），
`--prefetch 2` 只是把积压的旧帧丢掉、降低延迟，不会把处理吞吐变成 30 fps。
要真正 30 fps 端到端，需要单帧压到 33 ms 以下（并行两路管线或降载），
这还没有做；所以 30 fps 档目前是采集实验档，不是默认交付档。

## 3. 精度：时域滤波 A/B

同一批 100 对真实桌面录制、同一标定、同一 N=80：

| 配置 | 覆盖率 | 相邻帧深度中位差 | 单帧 p50 | 点云点数 |
|---|---:|---:|---:|---:|
| baseline | 22.78% | 1.544 mm | 44.92 ms | 641 |
| **temporal** | **27.24%** | **0.474 mm** | 49.69 ms | **743** |
| median | 22.87% | 1.537 mm | 45.91 ms | 638 |
| median + temporal | 27.28% | 0.470 mm | 49.87 ms | 741 |

结论：

- 时域滤波把相邻帧深度抖动压到约 **1/3**，覆盖率 +4.5 个百分点，代价约 **+4.8 ms**；
- 3×3 中值单独几乎不涨覆盖、也不降抖动，不再默认叠加；
- WLS 会明显降覆盖（历史 A/B：8000 时 22.78%→13.53%），仍不作为默认；
- 动态档用 `configs/pc640_live.yaml`，默认档保持 `configs/pc640.yaml`，方便复现实验。

`temporal` 的参数：

```yaml
temporal:
  enabled: true
  alpha: 0.5
  warmup_frames: 3
  jump_reset_px: 1.5
  hold_frames: 1
```

`jump_reset_px` 让真实运动的大视差跳变直接采用新值，避免拖影；`hold_frames: 1`
补一帧空洞，点云更连续。它仍有 1 帧左右延迟，**运动精度没有真值，不能宣称已验收**。

## 4. 预览：深度图和点云图

浏览器预览现在支持三格：

- 左：校正左图 + 2D 检测框；
- 中：深度 Turbo 伪彩（无效像素黑）；
- 右（可选）：点云 XZ 俯视投影，点数写在左上角。

`--preview-cloud` 打开第三格（默认关，省 CPU/带宽）。深度图不是 Pi 原图，
是 Mac 校正、SGBM、融合、时域滤波之后的 `result.depth`；点云来自
`cloud_from_result()`，预览现在直接复用 `pointcloud` 配置的 `stride` 和
`voxel_size_m`，不再硬编码 3 cm，和 `cloud_*.ply` 同一套坐标。

`configs/pc640_live.yaml` 已从 3 cm 改为 **5 mm 体素 + stride 1**。同一批
真实数据、同一标定下的点数/耗时：

| 点云配置 | 场景 | 点数/帧 | 单帧 p50 |
|---|---|---:|---:|
| 1 cm 体素，stride 1 | 低光墙，30 fps 源 | 3.4k–8.2k | 约 48 ms |
| **5 mm 体素，stride 1** | 低光墙，15 fps | **10.5k–13.5k** | **48.5 ms** |
| 不降采样，stride 1 | 真实桌面回放 | **约 80k** | 51.5 ms |

点数上限由有效深度像素决定，不是体素越小就一定越密：当前低光墙只有约
10% 有效像素，5 mm 体素已接近该场景的上限；不降采样能到 80k，但 PLY/ROS
带宽和下游聚类成本也同步上升。`configs/pc640_live_rawcloud.yaml` 保留
不降采样档，只用于离线/演示，不建议长期默认。

那圈黄色框是 **2D 连通域检测框**，不是点云聚类，也不是 3D 包围盒。当前
`detect.backend=color` 只是链路占位：它按色相/饱和度找连通域，衣服徽章、
木地板、皮肤都可能被圈中；框里的红点是框内有效深度中位数的投影，Z 值来自
深度图。要真正识别物体，需要装 YOLO 权重并改 `detect.backend`。

## 5. 启动命令

```bash
# Pi（先起，PUB 不保留历史）
cd raspberry-pi
.venv/bin/python -m pi.service --config configs/pi_stream640_live.yaml --backend picamera2

# Mac（后起）
cd macos-pc
python -m pc.receive.live \
  --endpoint tcp://10.42.0.1:5555 \
  --calib data/calib/stereo_calib_640.npz \
  --config configs/pc640_live.yaml \
  --out runs/live \
  --preview-port 8080 --preview-cloud --prefetch 2
```

`--prefetch 2` 用一个后台线程持续收包/解码，主线程只取最新帧；30 fps 源
来不及处理时它会丢旧帧（summary 里的 `prefetch.dropped`），避免网络队列越积越旧。
打开 `http://<Mac_IP>:8080/`。要回到无时域滤波的基线，把 `--config` 换成
`configs/pc640.yaml`；要 1640 精细测量，用 `configs/pc.yaml`，但端到端约 2.2 fps。

## 6. 还没解决

- 动态物体没有深度真值，15 fps 只证明同步和吞吐，不证明运动精度；
- **低光是当前精度的硬限制**：2026-12-04 夜墙场景实测 Lux **0.35**，30 fps 时
  `ExposureTime=33287 us`、`AnalogueGain=9.85`，校正左图均值只有 **2.7**；
  15 fps 长曝光后均值约 10.8，有效深度也只有约 10%。此时点云再密也只是
  少量有效像素的重复投影，必须补光或接受更慢的快门，不能靠调 SGBM 解决；
- 30 fps 采集已验证，但 Mac 单帧 48–52 ms，端到端只能到约 17 fps；
  真正 30 fps 需要并行管线/降载，尚未实现；
- 低光/高动态范围下 Pi AE 仍可能拉长曝光，30 ms 门限会开始丢帧；
- 颜色检测器的误框不是深度误差，但会影响“物体级 Z”的可信度；
- CPU 低是正常的：Pi 约 0.8 个核、Mac 约 1.75 个核；链路是延迟/相机帧率受限，
  不是算力打满。要再提高帧率，只能提高相机模式帧率或降分辨率，而不是继续加线程。
