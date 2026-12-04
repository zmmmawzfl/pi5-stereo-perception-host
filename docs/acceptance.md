# 交付物与验收映射

> **2026-12-05 整理说明**：下方 §1/§2 表保留 2026-11-29 的旧 v4/旧帧率基线；
> 当前数字以本节 §0 和 [动态实时档](live_tuning.md) 为准，避免把历史 RMS、点数和 15 fps 当成现役结论。

## 0. 2026-12-05 当前补充

| 项 | 当前实测 |
|---|---|
| 默认动态档 | 640 档 **15.0 fps**、p50 **47.4–51.8 ms**、0 drop；`pc640_live` 开时域滤波 |
| 30/40 fps 采集 | Pi **30.0/40.0 fps、0 drop**；Mac 单管线约 **17 fps**；2/3/4 路离屏并行约 **28.7/33.6/35.0 fps**，延迟 63/83/105 ms，未集成 |
| 点云密度 | `pc640_live` 5 mm 体素 **10k–13k 点/帧**；不降采样回放 **约 80k**；默认 `pc640` 仍 0.03 m |
| 低光边界 | 墙场景 Lux **0.35**；30 fps 曝光 33.3 ms、增益 9.85、图均值 2.7；15 fps 均值约 10.8，有效深度约 10% |
| 接收 | `--prefetch 2` 后台收包/解码，30 fps 源来不及处理时丢旧帧；不提升处理吞吐 |
| 标定 | fpc_down 1640 RMS **0.542 px** / B **80.090 mm**；640 RMS **0.204 px** / B **79.993 mm**；rotation 0 |
| 测试/文档 | Mac **300 passed**、Pi **91 passed**；check_docs **719 refs / 0 problems** |

本项目的交付物是用于“实时双目 3D 重建 / 机器人视觉感知”的链路，不是完整 3D 建模软件。重点是：实时深度、彩色点云、对象级 3D 中心、导航/避障/抓取初筛所需的感知输出；不追求 CAD 级建模、纹理高保真网格或 Blender/SolidWorks 导出。

## 1. 交付物清单

| # | 交付物 | 代码/文件 | 历史基线状态（2026-11-29；当前见 §0） |
|---|---|---|---|
| 1 | Pi 5 采集 + 同步 + 推流服务 | `pi/service.py`、`pi/capture/`、`pi/sync/`、`pi/stream/` | ✅ 实机：1640×1232@15 采集、推流前缩 640×480（jpeg 48.7 KB/帧）；线程采集 + 最近帧配对，15 fps、0 drop、skew 中位 <0.1 ms |
| 2 | 时间戳配对分布 + 压缩伪影量化报告 | `pi/tools/timestamp_baseline.py`、`tools/compression_report.py` | 时间戳 ✅（640 档 52.8 ms → 0.56 ms；1640 档 −25 ms 不收敛）；压缩伪影合成 ✅（H.264 2.5 Mbps 0.41%），jpeg 对深度的实机量化未做 |
| 3 | 双目标定参数 + 校正映射 + 极线检查 | `pc/calib/`、`pc/rectify/`、`data/calib/*.npz` | ✅ 真机 20 对：1640 **RMS 0.634 px / B 80.196 mm**；640 **RMS 0.241 px / 80.195 mm**；极线残差 0.50 / 0.194 px |
| 4 | PC 完整处理管线 | `pc/pipeline.py`、`pc/receive/live.py` | ✅ 真实 640 档：单预览一场首末 15.20 对/s、150 对无缺号；并开 3D 的另一场 12.71 对/s，有缺号 |
| 5 | 物体级 3D JSON + 体素点云 PLY | `pc/objects/`、`pc/depth/`、`runs/*/objects.jsonl`、`cloud_*.ply` | ✅ 真实相机 640 档每对约 4 个物体、≈2900 点（0.03 m 体素） |
| 5b | ROS 2 点云/深度/对象发布 | `pc/ros2/pointcloud_node.py` | ✅ Mac 上 640/v4 真实发布：五话题各 372 条、点云 9.24 Hz（限频 10）；默认字节契约保持 |
| 5c | Foxglove / RTAB-Map / Nav2 接入 | `docs/ros2_foxglove.md`、`ros2/config/` | ✅ 真 Studio 1.87.0 已画出现场 `/stereo/points`；RTAB-Map / Nav2 / rviz2 未跑 |
| 5d | macOS 原生 + Docker 混合形态 | `pc/runtime.py`、`configs/pc_macos.yaml`、`docker/`、`docs/macos_docker.md` | macOS 原生 ✅；Docker 的 amd64 镜像是历史基线、tar 已删，arm64 未重建 |
| 6 | 已知距离验证报告 | `tools/run_demo.py` 报告；实机用 `pc.receive.live` + 真值 | ✅ 打印机正面 0.745 m → 640 档近簇中位 0.752–0.762 m（+1%） |
| 7 | 运动边界报告 | `tools/motion_jitter.py`、`tools/motion_speed.py` | 工具完成；实机未测（速度边界做法见 `docs/motion_measurement.md`） |
| 7b | 静态运动掩码（可选） | `pc/motion/static.py`、`tests/test_static_motion.py` | 代码就绪；合成 6 例；`motion.enabled` 默认关；实机未测 |
| 7c | 视差时间滤波（可选） | `pc/temporal/filter.py`、`tests/test_temporal_filter.py` | 代码就绪；合成 9 例；`temporal.enabled` 默认关；实机未测 |
| 8 | 可选扩展：TSDF 网格 | `pc/tsdf/fuse_offline.py` | 完成（需 Open3D + 显式 poses；不作为主线依赖） |

## 2. 验收指标与当前证据

| 指标 | 目标 | 当前实测（2026-11-28/29，模式与场景分开） | 结论 |
|---|---|---|---|
| 端到端帧率 | 25–30 fps（Pi 推流） | 640 档相机设置 15 fps；单预览 15.20 对/s，并开 ROS 和 Pi 软件 3D 的一场预览 12.71 对/s；1640 档历史 2.2 fps | 640 档可用，未到 25 |
| 时间戳差 | 中位数/IQR 记录在案 | 原生裁切 640×480 的历史 P 环：52.765 → 0.56 ms；现役 **1640 采集后缩 640** 线程配对：15 fps、0 drop、中位 <0.1 ms | 两档不可混用；动态同步已通过，运动精度仍无真值 |
| 运动纹理板深度抖动 | 记录在案 | 工具就绪 | 待测 |
| Pi CPU | 无核心持续满载 | 采集 + 缩 640 + jpeg 稳定 15 fps、1200 对 0 丢；未单独做核心级采样 | 基本通过 |
| 压缩伪影 | 深度偏移 < 1–2% | H.264 2.5 Mbps：0.41%；800 kbps：0.31%（合成）；jpeg q90 未量化 | 合成通过 |
| 单目 RMS | < 0.3 px | 真机 1640 每视图 0.42–0.63 px（640 仅记录立体 RMS 0.241 px） | 1640 略超；640 通过 |
| 双目 RMS | < 0.5 px | 1640 **0.634 px**；640 **0.241 px** | 640 通过；1640 略超 |
| 极线 \|dy\| | 接近 0 | 1640 **0.50 px**；640 **0.194 px** | 通过 |
| 已知距离质心误差 | 记录中位数 | 0.745 m 真值：全分辨率 +1.15%、640 档 +1.7% | 通过（<2%） |
| 地面约束 | 记录前后两组 | 合成：\|ΔY\| 7.1→0.7 mm | 合成有效 |
| 真值几何区覆盖率 | 记录 | 640 档 **32%**（≈2900 点）；1640 默认 3.3%（阈值 2 → 12.8%）；合成 65.4% | 真实场景取决于纹理 |
| 点云体素降采样 | 0.03 m 起 | 合成 20,620 → 3,518 点；真机 640 档约 2900 点/帧 | 完成 |
| ROS 2 发布 | PointCloud2/深度/对象 | ✅ Mac robostack：五话题各 372 条，点云 9.24 Hz、点数中位 8354，16 字节/点 | 通过 |
| macOS 原生基础链路 | 测试/demo/回放可跑 | Apple M2 原生环境跑全量回归、32 对同输入精确对照及真实 640 流 | 已验证（模型推理除外） |
| macOS CoreML provider | `pc.runtime` 能选到 CoreML | `CoreMLExecutionProvider` 可见；YOLO/FFS 推理未跑（Mac 无 ultralytics/onnxruntime） | provider 通过，精度未验 |
| Docker ROS 2（Humble） | 话题/字段/Foxglove 可通 | amd64 历史镜像（189 包、3.66 fps）tar 已删；arm64 未重建 | 历史，不做验收 |
| Foxglove 可视化 | 可看 | 真 Studio 1.87.0 的 WebGL 3D 面板单次最多 15,614 点；两条协议同时订阅的 16 份 CDR 完全一致 | 本次点云显示通过 |
| 学习型三项 | 有明确结论 | 未执行 | 待目标机 |

本轮旧 v4 的同帧对照：双目处理＋体素点云＋ROS 消息组装 **115.68→49.86 ms/对**；不含传输、DDS 或渲染，不等于摄像头 FPS。正式 3D 并行验收未零丢：Pi 采集层丢 1 对、发送队列丢 6 对；预览输出 120 对，ID 0…126 缺 7。参见[分阶段计时](runbook.md)及[点云显示验收](ros2_foxglove.md#release03-result)。

## 3. 风险 → 代码落点

| 风险 | 触发信号 | 代码里的应对 |
|---|---|---|
| Pi CPU 余量不足 | 编码/推流时核心满载 | `pi/service.py` 统计 fps/period；`build_publisher` 可关流；`stream.transport=none` 先测采集；`stream.width/height` 降推流分辨率 |
| 时间戳差 ≠ 曝光同步 | 时间戳小但运动抖动大 | `tools/motion_jitter.py` 看深度抖动；`tools/motion_speed.py` 量化 v → \|ΔZ\|/Z 边界 |
| 压缩污染弱纹理 | SGBM 有效像素减少 | `pc/validate/compression.py` 量化；`stream.raw_max_pairs` 预留无损旁路 |
| 学习型超延迟/显存 | >30 ms 或挤占检测 | `learned.py` 显式不可用；`fuse/router.py` 可一键回退纯 SGBM |
| 标定不达标 | RMS >0.3/0.5 px、极线差大 | `calibrate.py` 超 `MAX_EPIPOLAR_DY_PX=5` 直接抛错不落盘；`epipolar_dy` 进 meta |
| 基线竖直导致校正失效 | 校正后同名点 \|dy\| 上百 px | v4 标定记入 `--rotate 90`；OpenCV 可校正竖基线，但本项目的水平 SGBM 需要水平视差 |
| 位姿来源未定 | 进入 TSDF 才发现 | `pc/tsdf/fuse_offline.py` 强制要求显式 poses；没有位姿不融合 |
| ROS 2 字段/坐标系不匹配 | Foxglove 点云无色/位置飘 | 默认节点独立 `r/g/b`，3D 模式另选 `rgb:UINT32`；均为 16 字节/点。原生布局固定 `camera_left`，不需要 TF |
| 导航吃不动稠密点云 | 代价地图 CPU 高 | 主线已体素 0.03 m；Nav2 只订阅 `/stereo/points`，不再叠高密度滤波 |

## 4. 尚未完成（必须在目标机/实机完成）

1. 运动场景（纹理板）的深度抖动与准静态速度上界；
2. 阶段三学习型匹配器三项（延迟/显存/精度）——Mac 还没有 onnxruntime，模型语义也未对齐；
3. 真实相机 jpeg q90 对深度/覆盖的量化（目前压缩只测过合成 H.264）；
4. 动态物体的曝光起始/滚动快门（时间戳已同步，曝光未测）；
5. YOLO 真实检测（Mac 未装 ultralytics，当前 `detect.backend=color` 只验链路）；
6. RTAB-Map / Nav2 / rviz2（Mac 上只有 Foxglove）；
7. TSDF 的位姿来源确认与网格质量评估；
8. `fpc_down` 新件已装（2026-12-02），已于 2026-12-03 用 rotation 0 重标 1640+640（1640 RMS 0.542 px / B 80.090 mm；640 RMS 0.204 px / B 79.993 mm）；旧 v4 数据只回放。

**没有这些数据之前，任何“已达验收”的结论都不成立。**
