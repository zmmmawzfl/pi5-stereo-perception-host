# 运行手册

按顺序做，不要跳步。每一步都先确认上一段通了，再往下。

## 1. 先确认 Host 自己能跑

```bash
cd pi5-stereo-perception-host
source .venv/bin/activate
pytest -q  # 或 make test（unittest discover）
python -m tools.run_demo --out runs/demo --frames 8
```

没有 `.venv` 就按 [安装与运行](SETUP.md) 建一个。demo 不碰相机；它失败就不要接 Pi。

## 2. Pi 采集与体检

```bash
cd pi5-stereo-perception-edge
.venv/bin/python -m pi.tools.rig_check --out runs/rig_check
.venv/bin/python -m pi.tools.capture_calib \
  --out data/recordings/calib_board --target 20 --attempts 600
```

当前 v6.3.3 支架（底面全平，fpc_down 布局）不要加 `--rotate`。拍完在 Mac 体检：

```bash
cd pi5-stereo-perception-host
python3 -m tools.check_calib --root /path/to/pi5-stereo-perception-edge/data/recordings/calib_board \
  --out runs/calib_check.json --montage runs/calib_coverage.png
```

退出码 0 才继续。标定步骤见 [标定](calibration_capture.md)。

## 3. 起实时链路

先 Host、后 Edge。Edge 的 PUB 不保留历史，顺序反了会丢首帧。

```bash
# Host（默认 30 fps、3 路、异步预览）
python -m pc.receive.live

# Edge（默认 30 fps）
.venv/bin/python -m pi.service
```

打开 `http://127.0.0.1:8080/`，或从同网段用 `http://<HOST_IP>:8080/`。页面是一张带状态栏的七格结果图：raw 左/右、校正左/右、深度、有效掩膜和整幅点云；状态栏有中文读数、快照和统计链接。看画面、覆盖、age 和 `summary.json` 的稳态 fps/p50/p95。关闭全画面预览用 `--no-preview-raw`。

`live` 默认监听 `0.0.0.0`；如果只想测试机访问，启动时加 `--preview-host 127.0.0.1`，再从显示机建隧道：

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 <USER>@<HOST_IP>
```

只在可信局域网内开 8080；不要直接暴露到公网。

## 4. ROS 2

```bash
micromamba activate ros
python -m pc.ros2.pointcloud_node \
  --config configs/pc640_live.yaml --calib data/calib/stereo_calib_640.npz \
  --endpoint tcp://<EDGE_IP>:5555 --cloud-colors packed-rgb --publish-hz 30 \
  --preview-port 8080

# 另一个终端
ros2 run foxglove_bridge foxglove_bridge --ros-args \
  -p address:=127.0.0.1 -p port:=18765
```

同一个节点已经带预览，不要再起 `pc.receive.live`。Foxglove 和只读中继见 [ROS 2 与 Foxglove](ROS2.md)。

## 5. 只看二维 / 保存 PLY

不要 ROS 时用 `pc.receive.live` 就行；要保存点云加 `--save-cloud-every N`（默认 0，不写 PLY）。PLY 的点数由 `pointcloud` 配置的体素和 stride 决定：

- `configs/pc640.yaml`：0.03 m，约 600–900 点；
- `configs/pc640_live.yaml`：5 mm，约 10k–13k 点；
- `configs/pc640_live_rawcloud.yaml`：不降采样，约 80k 点。

## 6. 常见问题

| 现象 | 先查 |
|---|---|
| `check_calib` 退出 1 | 覆盖/尺寸/重复姿态，按报告补拍，不要带病标定 |
| 标定 RMS 大 | 糊片、板不平、反光；按锐度挑掉再标 |
| 640 深度全错 | 用了 1640 的 npz；换 `stereo_calib_640.npz` |
| 实时稳态 fps 明显低于采集 fps | 看 `summary.json` 的 `fps`/`fps_wall`（实际完成帧率）和 `age_ms`（相对接收时刻的滞后）；读法见 [动态实时档](live_tuning.md) |
| 覆盖只有 10% | 先看场景是不是白墙/低光；0.35 lux 下这是正常上限 |
| 预览打不开 | `live` 默认监听 `0.0.0.0`；若加了 `--preview-host 127.0.0.1`，从远端看要 SSH 隧道 |
| ROS 没有点云 | 节点和 bridge 是否同一 ROS 环境/域；bridge 是否绑了 127.0.0.1 |
| Foxglove 连不上 | Studio 1.87 需要 18766 中继；18765 是 sdk.v1 |
| `cv2` 卡住 | 无 GPU 环境加 `OPENCV_OPENCL_RUNTIME=disabled` |

## 7. 测量与 A/B

标定数字见 [标定](calibration_capture.md)；点云 ROR/SOR、numDisparities、运动速度和离线 skew 见 [工具说明](TOOLS.md)。

一个原则：一次只改一个变量。改 SGBM 就不要再同时改曝光、体素和检测器；否则覆盖变了也说不清是谁的贡献。
