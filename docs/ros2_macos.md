# 在 Mac 上跑 ROS 2：原生环境与 v4 640 回放

现役 Mac mini M2 使用 robostack Humble（osx-arm64），不用 Docker 或 rviz2。实时演示入口是[原生节点 → 回环 bridge → Foxglove 3D](ros2_foxglove.md#mac-start)。此前分进程对照见[release03 实机验收](ros2_foxglove.md#release03-result)；下列标为「历史」的计数来自先前订阅或握手。

## 1. 为什么不是 `apt install ros-humble-...`

| 路线 | macOS 上可行？ | 说明 |
|---|---|---|
| 官方二进制 | ❌ | ROS 2 只给 Ubuntu/Debian 和 Windows 出二进制；macOS 是 Tier 3（源码编译） |
| **robostack conda** | ✅ **采用** | `robostack-humble` + `conda-forge` 频道，osx-arm64 有完整 humble 包 |
| arm64 Docker | ✅ 备选 | 官方 `ros:humble` 有 linux/arm64 镜像；需要先装 Docker/colima |
| UTM / lima 虚拟机 | ✅ 备选 | 跑 Ubuntu 最"正统"，但多一层 VM，USB/网络都变复杂 |
| 源码编译 | ⚠️ | 官方 Tier 3，几小时起步、坑多，本次没走 |

本机没有 rviz2。Foxglove 的网页、WebSocket bridge、ROS 图是三层；浏览器不是在 bridge 端口直接打开网页。3D 点云显色还取决于字段格式和客户端子协议，而不仅是 `point_step=16`。

## 2. 安装（本机已装，下面是完整复现步骤）

如果使用现役 Mac，直接进入第 3 节，不重装已有环境。新机安装到仓库外，不污染 `~/stereo/.venv`（视觉链路的 Python 环境）：

```bash
# 1) micromamba（不需要 root，也不依赖 brew）
mkdir -p ~/stereo/bin/bin
cd /tmp
curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xvj bin/micromamba
mv bin/micromamba ~/stereo/bin/bin/micromamba

export MAMBA_ROOT_PREFIX=~/stereo/mamba
eval "$(~/stereo/bin/bin/micromamba shell hook -s bash)"

# 2) ROS 2 humble（robostack）
micromamba create -y -n ros -c robostack-humble -c conda-forge ros-humble-ros-base
#    下载 252 MB，装完 env 约 900 MB —— 2026-11-28 实测
# 3) 视觉链路要用的库（ros-base 不带 cv2/zmq/yaml）
micromamba install -y -n ros -c conda-forge opencv pyzmq pyyaml
# 4) 浏览器可视化（可选，但要用 Foxglove 看 3D 就得装）
micromamba install -y -n ros -c robostack-humble -c conda-forge ros-humble-foxglove-bridge
```

> 装完是 **Python 3.14**（robostack 的 np2py314 构建），和 `~/stereo/.venv`（3.11）**互不干扰**：
> 同时看二维预览和 ROS 点云，只在 `ros` 环境运行 `pc.ros2.pointcloud_node --preview-port 8080`，共用一次接收和计算。视觉 venv 的 `pc.receive.live` 只用于不跑 ROS 的独立预览、离线复算或另场对照；正常联调不要把它和节点一起开。

## 3. 激活并检查（以下输出为历史参考）

```bash
export MAMBA_ROOT_PREFIX=~/stereo/mamba
eval "$(~/stereo/bin/bin/micromamba shell hook -s bash)"
micromamba activate ros

ros2 pkg list | wc -l                     # 189
python -c "import rclpy, sensor_msgs.msg; print(rclpy.__file__)"
python -c "import cv2, zmq; print(cv2.__version__, hasattr(cv2,'ximgproc'), zmq.__version__)"
# 5.1.0 True 27.3.0
```

## 4. 无相机回放（不更改标定）

Mac 现役 checkout 使用以下命令；录制目录若不在示例位置，请指定自己的 v4 640 原始录制。先执行第 3 节；不要混用视觉 venv 或重算标定。

> **注意**：当前仓库的 `data/calib/stereo_calib_640.npz` 已是 fpc_down（rotation 0）。下面命令示例针对仍自带旧标定的 `640-bgr-20261129` release checkout；若要在当前仓库回放这段旧 v4 录制，把 `--calib` 改指 `data/calib/stereo_calib_v4_640.npz.bak`，不能拿新标定跑旧录制。

```bash
cd ~/stereo/releases/640-bgr-20261129/macos-pc  # 现役 Mac；其他机器进自己的 host 仓库
python -m pc.ros2.pointcloud_node \
    --config configs/pc640.yaml --calib data/calib/stereo_calib_640.npz \
    --replay-root "$HOME/stereo/raspberry-pi/data/recordings/calib_board2_640" \
    --cloud-colors packed-rgb --publish-hz 10 --preview-port 8080 --idle-timeout 60
```

回放期间在 Mac 打开 `http://127.0.0.1:8080/`。默认逐帧自适应色标；要对比相同米数的颜色，可追加 `--preview-depth-range .5 4`，不改变深度数据。只要 ROS 可省略 `--preview-port`。有真实 Pi 流时用 `--endpoint tcp://10.42.0.1:5555` 代替 `--replay-root`。旧 v4 640 输入宽×高 640×480；v4 备份 npz 的 `rotation_deg=90` 会自动转正，不要手工二次旋转。当前 fpc_down 标定为 rotation 0，不能用于这段旧 v4 录制。

**历史订阅参考**（640 档，默认 CycloneDDS；v4 校正图宽×高为 480×640）：

| 话题 | 类型 | 实测 |
|---|---|---|
| `/stereo/points` | sensor_msgs/PointCloud2 | 6565 点、point_step **16**、frame `camera_left` |
| `/stereo/objects` | std_msgs/String | JSON：pair_id / objects / coverage / timings_ms |
| `/stereo/left/image_rect` | sensor_msgs/Image | bgr8 480×640（step 1440） |
| `/stereo/depth` | sensor_msgs/Image | 16UC1 480×640（step 960），mm，0=无效 |
| `/stereo/left/camera_info` | sensor_msgs/CameraInfo | 来自 npz 的 P1 |

该次回放用 `ros2 topic list --no-daemon` 看到 7 个话题；用 rclpy 订阅 8 秒计到 **20/20/20/20**（点云/对象/左图/深度各 20 条）。

历史记录（2026-11-29，此前的 Pi 流色序复核）：Mac 订阅点云、对象、左图、深度、CameraInfo 各 24 条；末帧点云 8363 点 × 16 字节，`fx=482.779`。当时 Ctrl-C、`--max-pairs 30`、32 对回放自然结束、空闲超时在该机均退出 0。这是 ROS 订阅记录，不是本轮 3D 渲染或 10 Hz 的实测。

## 5. 看 v4 640 原色点云

保留默认协议的 ROS 消费者可继续读独立 `r/g/b:UINT8`。演示时启动节点加 `--cloud-colors packed-rgb --publish-hz 10`，在同一 `/stereo/points` 输出 `rgb@12:UINT32`（`0x00RRGGBB`，与默认格式一样为 16 字节/点）。不要同时启两个不同格式的发布者。

[按步骤启动共享节点与回环 bridge](ros2_foxglove.md#mac-start)：Mac 的节点与 bridge 各占一个相同 `ros` 环境的终端；bridge 只监听 `127.0.0.1:18765`。另一台授权显示机使用 SSH 本地转发；支持 `foxglove.sdk.v1` 的客户端直连本地 18765。Studio 1.87.0 只发 `foxglove.websocket.v1`，与 bridge 3.6.3 不直接兼容，必须走显示机上的只读点云中继 `ws://127.0.0.1:18766`。从本机 HTTP 静态页面导入[原生布局](../ros2/config/stereo_foxglove_layout.json)；`camera_left` 与帧头一致，无需 TF。该中继不传图像，不接受发布；二维预览走独立的 HTTP 8080，远端使用[同一条 SSH 隧道](ros2_foxglove.md#viewer-connect)，不要公开预览或 bridge。

**历史记录（2026-11-28）**：真实 Pi 流、Mac 节点 `--publish-hz 5`，8 秒内订阅到点云 57 / 深度 56 / 左图 57 / 对象 56；bridge 在当时的 8765 上广播话题。此记录只证明 ROS 消息与 bridge 当时可用。

## 6. 踩过的坑（都是 macOS + conda 特有）

| 现象 | 原因 | 处理 |
|---|---|---|
| `ros2 topic list` 卡住不返回 | robostack 的 **ros2 daemon 在 macOS 上起不来** | 加 `--no-daemon`（`topic list` / `node list` / `topic echo` 都支持） |
| 图像话题收不到，点云/对象正常 | 我手动切到 `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` 后，**~1 MB 的 Image 消息大量丢**（20 条只到 0–2 条） | **别切**，用默认的 **`rmw_cyclonedds_cpp`**：同一场景 20/20 全到 |
| `import cv2` 失败 | ros-base 不带 OpenCV | `micromamba install -n ros -c conda-forge opencv`（装到 5.1.0，`ximgproc` 在） |
| `import zmq` 失败 | 同上 | 装 `pyzmq` |
| Studio 1.87.0 与 bridge 握手失败 | 两个版本的子协议不同 | 改连回环只读中继 18766；支持 SDK v1 的客户端才直连 18765 |
| 18765 或 18766 已占用 | 端口已有监听者 | 先检查是否自己的进程；不要终止他人的服务。改用空闲端口时同步修改两端参数和连接地址 |

## 7. 一句话状态

- ✅ **ROS 2 humble 在 Mac 上可用**（robostack conda），`pointcloud_node` 发布点云/深度/图像/对象已验证
- Foxglove 连接方式取决于实际支持的子协议；成功握手不是彩色点云已经渲染的证明。
- ⚠️ `rviz2` 不可用（macOS 无构建），要看 3D 用 Foxglove
- ⚠️ `ros2 topic list` 等发现命令可加 `--no-daemon`；不要把这个参数加给不支持它的子命令。
- ⚠️ DDS 用默认的 CycloneDDS，别切 fastrtps（大图像会丢）

## 8. 要不要换 ARM Linux（2026-11-28 结论：暂不换）

用户问过「ARM Linux 会不会比 Mac 更好，打算装 Asahi Linux」，最后决定**继续 macOS**。结论和依据留在这里，免得下次重新论证。

### 8.1 一句话
同一颗 M2、瓶颈是 **CPU 上的 SGBM**（640 档 41–57 ms/对），换系统**不会更快**；好处只在工具链：
原生 ROS 2、rviz2、apt OpenCV、原生 Docker、以及少掉下面 §6 那串 conda/macOS 特有的坑。

### 8.2 对照
| 现在（macOS + robostack） | Ubuntu Asahi |
|---|---|
| `ros2 topic list/echo` 必须加 `--no-daemon`（daemon 起不来） | 原生 ROS 2，daemon 正常 |
| robostack env 900 MB、Python 3.14，和 3.11 venv 的 numpy 冲突 | `apt install python3-opencv python3-zmq`，系统 Python 一套 |
| 没有 rviz2，3D 用 Foxglove 浏览器 | rviz2 直接可用 |
| `ros2 topic hz` 不支持 `--no-daemon` | 原生命令全能 |
| DDS 切 `rmw_fastrtps_cpp` 会丢大 Image（20 条到 0–2 条） | Linux 上两种 RMW 都正常 |

### 8.3 为什么暂不换
- **性能不变**：GPU 不参与（SGBM 走 CPU）；Asahi 也**没有 NPU 开源驱动**，将来上学习型匹配，macOS 还能走 CoreML。
- **风险**：这是唯一的 PC；Asahi 仍标 experimental，M1/M2 图形驱动的核心开发者在 2025 年陆续离开项目，长期维护有不确定性。
- **标定不用重做**：npz 是纯 numpy，换系统照用。

### 8.4 将来真要换的正确路线
1. **发行版必须选 Ubuntu Asahi**，不要 Fedora Asahi Remix —— Fedora 没有 ROS 2 官方 deb，换了还是得 robostack，等于只换了皮肤。
2. 先在 UTM/lima 里起 Ubuntu 24.04 arm64 验证（装 apt ROS 2 + 跑仓库 152 项测试 + pointcloud_node），零风险。
3. 再双系统（安装器缩 APFS 分区，保留 macOS），跑一个月再考虑抹盘。
