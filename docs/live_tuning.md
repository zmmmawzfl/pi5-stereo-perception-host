# 动态实时档：30 fps、并行和精度

这页只讲 640×480 实时链路：默认怎么启动、30 fps 现在卡在哪、3 路 pipeline 和点云线程怎么分工，以及弱光下为什么点云还是稀。

## 默认启动

正常不需要参数：

```bash
# Mac（默认 640×480、30 fps、3 路 pipeline、10 Hz 预览）
python -m pc.receive.live

# Pi（另一个仓库，默认 30 fps）
.venv/bin/python -m pi.service
```

默认值是：`configs/pc640_live.yaml`、`data/calib/stereo_calib_640.npz`、`tcp://10.42.0.1:5555`、`runs/live`、预览 8080。要换端点、标定或输出目录时再传参数。

`pc640_live.yaml` 开了时域滤波、5 mm 点云和 30 fps；`configs/pc640.yaml` 是更保守的基线，不开时域、0.03 m 体素。Pi 的 `configs/pi_stream640_live.yaml` 同样是 30 fps；`configs/pi_stream640.yaml` 是 15 fps 基线。

## 以前为什么只有 9 fps

两个问题叠在一起：

1. `shared/config.py` 的 `sync.max_frame_us` 默认 40 ms，而旧默认 15 fps 的周期是 66.7 ms。P 环输出被夹到 40 ms，采集后端又按 0.8–1.2× 夹，左右周期不一致。
2. `picamera2_backend` 先左后右串行 `capture_array`，右目天然晚 20–50 ms。P 环只能改周期，不能改相位，30 ms 配对门限于是丢掉约一半的帧。

修复分两部分：`max_frame_us` 放到 120 ms；每台相机一个采集线程，各自保留最近 4 帧，主线程按 `SensorTimestamp` 选最近的一对，超过 `max_skew_ms` 就丢更旧的一侧。P 环只负责周期，配对负责相位。

修复后 15 fps 探针是 451/451 对、0 drop，skew 中位 -0.022 ms、max 6.9 ms。现在 30 fps 探针是 601 对 / 20 s = 30.0 fps，0 drop，skew 中位 0.018 ms，周期 33332 µs。

## 15 / 30 / 40 fps

IMX219 的 1640×1232 全视场模式规格是 0.1–40 fps。实测：

| 档位 | 采集结果 | Mac 单管线 | 说明 |
|---|---:|---:|---|
| 15 fps | 15.0 fps，0 drop | p50 47–52 ms，约 15 fps | 曝光 66 ms，低光更稳 |
| **30 fps（默认）** | **30.0 fps，0 drop** | 约 17–19 fps | 曝光 33 ms，单帧 48–52 ms |
| 40 fps | 40.0 fps，0 drop | 约 17–20 fps | 曝光 25 ms，画面明显变暗 |

Pi 推 640 JPEG：15 fps 约 48.7 KB/帧，30 fps 约 24–33 KB/帧，40 fps 约 32.2 KB/帧。30/40 fps 的曝光更短，低光下 JPEG 反而更小，但噪声更大。

单管线约 19 fps，所以 30 fps 必须靠帧级并行，不能继续加 OpenCV 线程。`cv2.setNumThreads` 从 1 到 2 单帧从 92 ms 降到 51 ms，4/8 基本没收益。

## 3 路 pipeline

`pc/receive/pool.py` 里是 `PipelinePool`：每路一个独立 `StereoPipeline`、一个深度 1 的输入队列和一个专属线程，主线程 round-robin 投递，结果按完成顺序返回。每路状态（时域背景、运动背景）互不共享。

`live.py` 默认按 fps 自动选路数：`>=35` 用 4 路，`>=25` 用 3 路，否则 1 路。30 fps 默认就是 3 路，每路 2 个 OpenCV 线程；4 路会把每路压到 1 个线程，避免超订。

Mac M2、100 对离屏回放、`pc640_live`：

| 配置 | 吞吐 | CPU | p50 |
|---|---:|---:|---:|
| 单管线 | 19.4 fps | 2.1 核 | 51 ms |
| 3 路 + 2 线程，无预览 | 30.3 fps | 4.2 核 | 87 ms |
| 3 路 + 2 线程，10 Hz 三格预览 | 30.9 fps | 4.7 核 | 85 ms |
| 4 路 + 1 线程 | 35.4 fps | 4.5 核 | 109 ms |

3 路比单路多约 10 ms 排队延迟，4 路再多 20 ms 左右。30 fps 档选 3 路，是因为它刚好够 30 fps，延迟比 4 路低；如果机器更慢，优先降预览频率或关点云面板，不要盲目加到 4 路。

时域滤波的状态现在按 pipeline 分开，`max_gap` 会自动放到 workers 大小（3 路就是 3），这样每路隔 3 帧仍能接上，不会每帧都重置。代价是快速运动时拖影更明显；需要低延迟就把 `temporal.enabled` 关掉。

## 点云线程

5 mm 点云在 Mac 上单帧约 16–20 ms，塞进每个 pipeline 会把 30 fps 吃掉。现在 `CloudWorker` 是一个独立线程、深度 2 的队列，只处理最新一帧；预览按 `--preview-every 3`（约 10 Hz）取最近结果，不会为每一帧都生成点云。

`pc640_live.yaml` 的 5 mm、stride 1 在低光墙约 10.5k–13.5k 点/帧；`pc640.yaml` 的 0.03 m 约 600–900 点。不降采样回放约 80k 点/帧。点云少通常不是体素设大了，而是有效深度少：0.35 lux 的墙只有约 10% 像素有效。

## 时域滤波与精度

`TemporalDisparityFilter` 在 SGBM 之后做 IIR：当前帧有效就用 `alpha*current + (1-alpha)*previous`，当前帧无效时短暂保持上一帧，视差跳变超过 `jump_reset_px` 就重置。默认 `alpha=0.5`、`warmup_frames=3`、`jump_reset_px=1.5`、`hold_frames=1`。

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

## 预览

默认 `--preview-port 8080`，MJPEG 监听 `0.0.0.0`，同一网段可直接打开 `http://<Mac_IP>:8080/`；三格是校正左图 + 检测框、深度伪彩、点云 XZ 俯视。点云面板复用 `pointcloud` 的体素和 stride，不再固定 0.03 m。

只想本机看就加 `--preview-host 127.0.0.1`，再从远端建隧道：

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 mac@10.42.0.190
```

## 散热

Pi 5 是 3.0 GHz 超频 + 双相机，20 s 30 fps 探针时温度 65.3°C、风扇 PWM 125，`throttled=0x0`。已在 `/boot/firmware/config.txt` 加风扇曲线（45°C→80、55°C→140、65°C→200、75°C→255，各带回差），重启后生效。主动散热是为了避免长时间 30 fps 掉到降频档，不是让芯片跑得更快。

## 还没解决

- 30 fps 端到端只在离屏回放和 Pi 采集上确认；Mac 相机实时联调在最后一次网络断开后没重跑。
- 4 路能到 35 fps，但 p50 约 109 ms；要低延迟就 3 路，要高吞吐再考虑 4 路。
- 时域滤波在 3 路下是隔 3 帧的 IIR，快速运动会有拖影。
- 弱光、白墙的覆盖问题不是调 SGBM 能解决的。


## 2026-12-05 实机网页联调（初步）

在 Mac 上跑默认 `python -m pc.receive.live --preview-port 8080 --out runs/web_20261205`，Pi 同时推 30 fps，页面是 `http://10.42.0.190:8080/`。

| 项目 | 结果 |
|---|---|
| 采集 | 30 fps，0 drop |
| Host 网页 fps | 约 21.5–21.9 |
| 覆盖 | 约 49.5–50.4% |
| 目标数 | 9–10（颜色连通域） |
| 单帧 total | 约 60–69 ms |
| 点云 | 约 83k 点（5 mm） |

这轮不是相机掉帧，是 Host 侧目标多：`detect` 约 18 ms、`aggregate` 约 50 ms。颜色检测器在衬衫、门框、毛巾上出了多个重叠框；目标少时 3 路能跑 30 fps，目标多时会被聚合拖到 22 fps。记录和截图在 `runs/web_20261205/`。
