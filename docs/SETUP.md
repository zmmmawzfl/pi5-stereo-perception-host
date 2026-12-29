# 安装与运行

本仓库是纯 Python，视觉链路不依赖编译；OpenCV 的 contrib wheel 自带 SGBM 和 ximgproc。只有 ROS 2 需要额外环境。

## 需要什么

- Python 3.10+；
- numpy、PyYAML、pyzmq、opencv-contrib-python；
- macOS 上可以选 CoreML provider，但不是跑通 2D/3D 的必需项；
- 和 Edge 联调时，两端在同一千兆网段，Edge 的帧端口默认 5555。

## Linux（x86_64 / arm64）

```bash
python3 -m venv .venv
source .venv/bin/activate
make deps
make test
make demo
```

`make deps` 默认选 CPU 依赖；NVIDIA 机器会走 `requirements-pc.txt`。如果 OpenCV 初始化在无 GPU 的机器上卡住，先加 `OPENCV_OPENCL_RUNTIME=disabled`。

## macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-macos.txt
# 跑全量 pytest 时：pip install -r requirements-dev.txt
pip install --force-reinstall --no-deps opencv-contrib-python
python -m pc.runtime
pytest -q  # 需先 pip install -r requirements-dev.txt
python -m tools.run_demo --out runs/demo --frames 8 --compression
```

先装完其他依赖、最后再覆盖 `opencv-contrib-python`，否则 ultralytics 可能把 contrib 版本换成普通 opencv。`pc.runtime` 打印 CoreMLExecutionProvider 只说明 provider 可见，不代表模型推理已经验过。

## 无相机跑一遍

```bash
python -m tools.run_demo --out runs/demo --frames 8 --compression
```

产物在 `runs/demo`：校正图、视差、深度、点云、`report.md`。这一步不碰相机，适合先确认环境和测试。

回放录制：

```bash
python -m pc.receive.live \
  --config configs/pc_macos.yaml \
  --replay-root data/recordings/synth6 \
  --calib runs/demo/calib/stereo_calib.npz \
  --out runs/replay
```

仓库不带录制数据。没有 `data/recordings/synth6` 时，先跑 demo，或者从 Pi 用 `pi.tools.record_pairs` 生成一段。

## 接 Edge 实时流

先起 Host 接收端，再起 Edge 推流端；ZMQ PUB 不保留历史。

```bash
# Host（默认 640×480 / 30 fps）
python -m pc.receive.live

# Edge（另一个仓库，默认 30 fps）
.venv/bin/python -m pi.service
```

浏览器打开 `http://<HOST_IP>:8080/`。默认已经用 3 路 pipeline、异步点云和异步全画面预览；页面只显示处理结果和状态栏读数，结果图等比放大到窗口，不滚动。要改端点、标定或输出目录时再传 `--endpoint`、`--calib`、`--out`。

1640 全分辨率用于精细测量，`configs/pc.yaml` 仍是 640×480；1640 需自建配置（`camera.width/height: 1640×1232`、`isp_output: false`、`calib_path: data/calib/stereo_calib.npz`，并按需调 `sgbm.max_disparities`）；端到端约 2.2 fps 是旧环境单管线参考。

## 标定文件放哪

- 640 实时档：`data/calib/stereo_calib_640.npz`
- 1640 精细档：`data/calib/stereo_calib.npz`
- 旧 v4 回放：`stereo_calib_v4_640.npz.bak` / `stereo_calib_v4_1640.npz.bak`，不要用于新采集

没有标定时，先跑 `make synth-calib` 验证链路，再按 [标定](calibration_capture.md) 做实机采集。

## 模型（可选）

`models/` 下的 YOLO/ONNX 权重不随仓库分发，默认也不加载。没有 ultralytics/onnxruntime 时：

- `detect.backend` 只能用 `color`，它只是链路占位，不是物体识别；
- 学习型匹配器不会启用；
- 不要用模型文件名或 provider 可见当成精度验收。

## ROS 2

macOS 用 robostack Humble，不用 Docker；具体启动、bridge、Foxglove 中继见 [ROS 2 与 Foxglove](ROS2.md)。

## 常见问题

- **OpenCV 卡在初始化**：无 GPU 环境加 `OPENCV_OPENCL_RUNTIME=disabled`，或 `cv2.ocl.setUseOpenCL(False)`。
- **SGBM 报 ximgproc 缺失**：装的是普通 opencv；重装 `opencv-contrib-python`。
- **Edge 没有画面**：先确认 Edge 服务已起、Host 先订阅；PUB/SUB 慢加入会丢首帧。
- **预览端口打不开**：`live` 默认监听 `0.0.0.0`，同一网段用 `http://<HOST_IP>:8080/`；ROS 节点默认只监听回环，从另一台机器看要建 SSH 隧道。见 [运行手册](runbook.md)。
- **标定后深度全错**：确认 640 用的是 `stereo_calib_640.npz`，不是 1640 的 npz；两者焦距不同。
