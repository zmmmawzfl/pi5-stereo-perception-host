# 动态实时档：帧率、同步与精度

这页只讲 640×480 实时链路：为什么以前只有 9 fps，现在怎么到 15 fps，30/40 fps 卡在哪，以及开时域滤波和密点云后数字变成什么样。

## 默认档

```bash
# Mac
python -m pc.receive.live \
  --endpoint tcp://10.42.0.1:5555 \
  --calib data/calib/stereo_calib_640.npz \
  --config configs/pc640_live.yaml \
  --out runs/live --preview-port 8080 --preview-cloud --prefetch 2

# Pi（另一个仓库）
.venv/bin/python -m pi.service --config configs/pi_stream640_live.yaml --backend picamera2
```

`pc640_live.yaml` 开了时域滤波、5 mm 点云和预览；`configs/pc640.yaml` 是更保守的基线，不开时域、0.03 m 体素。

## 旧版为什么只有 9 fps

两个问题叠在一起：

1. `shared/config.py` 的 `sync.max_frame_us` 默认 40 ms，而 15 fps 的标称周期是 66.7 ms；P 环输出被夹到 40 ms，采集后端又按 0.8–1.2× 夹到 53.3 ms，左右周期不一致。
2. `picamera2_backend` 先左后右串行 `capture_array`，右目天然晚 20–50 ms；P 环只能改周期，不能改相位。30 ms 的配对门限于是丢掉约一半的帧。

旧实测：Pi 3401 对 / 375.1 s = 9.1 fps，Mac 处理 3232 帧 / 353.1 s = 9.15 fps，p50 46.87 ms、p95 64.35 ms。CPU 不高，因为大部分时间在等相机，不是在算。

修复分两部分：`max_frame_us` 放到 120 ms，且每个相机一个采集线程、各自维护最近 4 帧；主线程按 `SensorTimestamp` 选最近的一对，超过 `max_skew_ms` 就丢更旧的一侧。这样 P 环只负责周期，配对负责相位。

修复后 30 s 探针：451/451 对、15.0 fps、0 drop，skew 中位 -0.022 ms、max 6.9 ms。

## 15 / 30 / 40 fps

IMX219 的 1640×1232 全视场模式规格是 0.1–40 fps。实测：

| 档位 | 采集结果 | Mac 单管线 | 说明 |
|---|---:|---:|---|
| 15 fps（默认） | 15.0 fps，0 drop | p50 47.6–51.8 ms，约 15 fps | 曝光 66 ms，低光更稳 |
| 30 fps | 30.0 fps，0 drop，skew 0.019 ms | 约 17.1 fps | 曝光 33 ms，单帧 48–52 ms |
| 40 fps | 40.0 fps，0 drop，skew -0.087 ms | 约 17–20 fps | 曝光 25 ms，画面明显变暗 |

30/40 fps 的意义是给多核处理留余量，不是单管线能跑满。Pi 推 640 JPEG：15 fps 约 48.7 KB/帧，40 fps 约 32.2 KB/帧（曝光短、画面暗，JPEG 更小）。

`--prefetch 2` 只解决“接收线程被处理阻塞、网络队列变旧”的问题：后台线程持续收包解码，队列满时丢最旧帧。它不会提高单管线吞吐。

## 多核

Mac M2，离屏回放，`pc640_live`，每路独立管线：

| 并行 | 吞吐 | CPU | p50 |
|---:|---:|---:|---:|
| 1 | 19.4 fps | 2.1 核 | 51 ms |
| 2 | 28.7 fps | 3.3 核 | 63 ms |
| 3 | 33.6 fps | 4.0 核 | 83 ms |
| 4 | 35.0 fps | 4.5 核 | 105 ms |

单管线已经接近 SGBM 自身的并行上限：`cv2.setNumThreads` 1→2 单帧从 92 ms 降到 51 ms，4/8 基本没收益。要跑 30 fps 端到端，得做帧级并行，不是继续加 OpenCV 线程。

并行也不是白拿：单帧延迟从 51 ms 涨到 63–105 ms，时域滤波的状态要按管线分开，输出还要按 `pair_id` 重排。这部分还没接进 `live`。

## 时域滤波

`TemporalDisparityFilter` 在 SGBM 之后、检测/点云之前做 IIR：当前帧有效就用 `alpha*current + (1-alpha)*previous`，当前帧无效时短暂保持上一帧，视差跳变超过 `jump_reset_px` 就重置。默认 `alpha=0.5`、`warmup_frames=3`、`jump_reset_px=1.5`、`hold_frames=1`。

同一批 100 对真实桌面录制、N=80：

| 配置 | 覆盖 | 相邻帧深度中位差 | p50 | 点云 |
|---|---:|---:|---:|---:|
| baseline | 22.78% | 1.544 mm | 44.92 ms | 641 |
| temporal | **27.24%** | **0.474 mm** | 49.69 ms | 743 |
| median 3×3 | 22.87% | 1.537 mm | 45.91 ms | 638 |
| median + temporal | 27.28% | 0.470 mm | 49.87 ms | 741 |

时域滤波把覆盖提高约 4.5 个百分点、抖动降到约 1/3，代价约 4.8 ms；中值滤波单独没有明显收益。它补的是随机空洞，补不了整片弱纹理。

## 点云密度

`pc640_live.yaml` 用 5 mm 体素、stride 1，低光墙约 10.5k–13.5k 点/帧；`pc640.yaml` 是 0.03 m，约 600–900 点。不降采样回放约 80k 点/帧，p50 约 51.9 ms。

点云少通常不是体素设大了，而是有效深度少：0.35 lux 的墙只有约 10% 像素有效。先补光，再谈密度。

## 预览

`--preview-port 8080` 起 MJPEG，默认只监听回环；`--preview-cloud` 加第三格 XZ 俯视点云。预览的体素和 stride 跟 `pointcloud` 配置一致，不再额外固定 0.03 m。

从另一台机器看要建 SSH 隧道，不要把 8080 暴露到局域网：

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 mac@10.42.0.190
```

## 现在的限制

- 30/40 fps 只有采集和推流；Mac 单管线约 17–20 fps，端到端 30 fps 还没做。
- 40 fps 曝光 25 ms，低光下噪声和暗部会明显变差；默认仍用 15 fps。
- 时域滤波会拖影：快速运动时要么关掉，要么用 `jump_reset_px` 更小、`alpha` 更大。
- 低光、弱纹理的覆盖问题不是调 SGBM 能解决的；补光或延长曝光更直接。