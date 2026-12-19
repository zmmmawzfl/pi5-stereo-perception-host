# 延迟优化结果归档（2026-12-18）

本文件归档 2026-12-18 三轮默认链路延迟优化的测试方法、改前/改后数据、被否决方案和结论。约束始终是：不换 IMX219、不为了精度自动降 30 fps、保持默认 3 路 pipeline、5 mm 点云、检测/深度/点云输出语义不变；不提交 `runs/`、`data/`、`models/`。

## 1. 结论摘要

- 最终 Host 提交 `f97f5f8`，前序基线 `d187208`；Edge 无改动，仍 `dc7d5dc`。
- 固定 30 对回放、`--opencv-threads 2`、Mac M2 上同机交替 3 轮：process p50 **31.08 → 27.79 ms（-10.6%）**，p95 **32.87 → 29.28 ms（-10.9%）**，回放吞吐 **32.24 → 35.91 FPS**；30/30 帧 `check.frames` 逐项一致。
- 点云发布路径：Mac `cloud_from_result`（5 mm/stride1）p50 **52.20 → 19.21 ms**（15/15 输出哈希一致），`exclude_points_in_boxes` p50 **5.85 → 2.45 ms**；Pi 上 ROS publish 预算约 **1.6–2.0×** 加速。
- 默认行为不变：`sgbm.lr_scale=1.0`，SGBM 全分辨率，右目每帧匹配与 LR 门控保留，`min_depth_m=0.5`，时域/检测/点云参数不变。
- 全量验证（2026-12-19 审计修复后，Host `55e45b3` / Edge `82dc95a`）：Host Pi 776 tests OK（skipped=1）、Mac 776 tests OK（skipped=10）；Edge Pi/Mac 307 tests OK；双仓 `check_docs` 164 refs / 0（Mac 含 Edge 未跟踪文档 178 refs / 0）。
- 仍待做：用最终 `f97f5f8` 在 Pi 干净在线推流（3 路、七格预览、无后台负载）复测；本轮全部延迟对比为离线回放/组件测量。

## 2. 复现环境与命令

Mac 回放环境：Mac M2、8 GB、Python 3.11.9、OpenCV 5.1.0、numpy 2.4.6、`.venv/bin/python`。Pi 为 4 核 Cortex-A76（4 GB）。

同机交替 3 轮（改前工作树 checkout `d187208`，改后 `f97f5f8`）：

```bash
cd /path/to/macos-pc
for r in 1 2 3; do
  # 改前链路用 d187208 的独立工作树，参数完全相同
  PYTHONPATH=. .venv/bin/python -m tools.benchmark_pipeline \
    --replay-root runs/bench_wall --config configs/pc640_live.yaml \
    --calib data/calib/stereo_calib_640.npz \
    --max-pairs 30 --warmup 2 --repeats 3 --opencv-threads 2 \
    --out /tmp/mac_ab_final_$r.json
done
```

全量测试：

```bash
# Host（Mac；Pi 上带单线程环境变量可避免长测试被线程争用拖慢）
cd macos-pc
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -t .

# Edge（Pi）
cd raspberry-pi
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -t .

# 双仓文档引用检查
cd macos-pc && ../raspberry-pi/.venv/bin/python tools/check_docs.py
```

## 3. 改前/改后对比（Mac，30 对，3 轮交替中位数）

| 指标 | `d187208` 改前 | `f97f5f8` 改后 | 变化 |
|---|---:|---:|---:|
| process p50 (ms) | 31.08 | 27.79 | -10.6% |
| process p95 (ms) | 32.87 | 29.28 | -10.9% |
| mean (ms) | 31.02 | 27.85 | -10.2% |
| 回放 FPS | 32.24 | 35.91 | +11.4% |

阶段 p50（ms，基线 → 最终）：rectify 0.40→0.40、sgbm 16.45→15.88、fuse 1.48→1.50、subpixel 3.90→3.04、temporal 2.08→1.80、detect 0.87→0.87、aggregate 5.16→3.81、depth 0.29→0.29。

点云/发布组件（Mac `bench_wall` 5 帧×3 轮，同进程）：

| 项目 | 改前 p50 | 改后 p50 | 一致性 |
|---|---:|---:|---|
| `cloud_from_result` 5 mm/stride1 | 52.20 ms | 19.21 ms | 15/15 输出哈希相同 |
| `exclude_points_in_boxes`（2 框） | 5.85 ms | 2.45 ms | 输出逐字节相同 |

Pi 上（受后台负载影响，取分项/相对值）：`voxel_downsample` 5 mm p50 75.23→30.51 ms；`cloud_from_result` 1.57–1.92×；ROS publish 预算（bad_boxes=0）48.8–53.2→41.1–44.7 ms，坏框避障路径 63.45→47.94 ms；live 6 轮交错 A/B age p50 -5.3%、p95 -11.5%（单轮波动大，仅作指示）。

## 4. 本轮改动与测试归档

生产文件：
- `pc/objects/aggregator.py`：RANSAC 三元组假设按 PCG64 初始抽样状态缓存、`fit_ground` 惰性点云、精确分位数与对象循环快路径；60 真实帧 + fuzz 逐位一致。
- `pc/stereo/sgbm.py`：默认 `scale=1.0`、`lr_scale=1.0` 时 int16 快路径、`_restore` 预校验；50 真实帧 ×8 模式逐字节一致。
- `pc/stereo/subpixel.py`、`pc/temporal/filter.py`：单次三段纵向 remap、整数图 `cv2.absdiff`、scratch/out ufunc、`np.copyto` hold；真实帧与 fuzz 0 差异。
- `pc/depth/pointcloud.py`：颜色 gather、体素分档稳定排序与单点组快路径、PointCloud2/16UC1 打包、`exclude_points_in_boxes` 全块计算；真实帧逐字节一致。
- `pc/ros2/pointcloud_node.py`：PointCloud2/图像打包与 obstacle cloud 复用。
- `pc/receive/live.py`、`pc/receive/pool.py`：异步结果消费、overlay 异步落盘、云提交非阻塞丢弃最旧。

新增测试文件（均随 `f97f5f8` 提交）：
- `tests/test_aggregator_opt2.py`（21 项）
- `tests/test_live_opt.py`（29 项）
- `tests/test_post_opt2.py`（9 项）
- `tests/test_ros_publish_opt.py`（22 项）
- `tests/test_sgbm_wrapper_opt.py`（9 项）

验证结果（最终工作树，2026-12-19）：
- Host 全量：Mac 776 tests OK（skipped=10）；Pi 776 tests OK（skipped=1）。
- 输出一致性：30/30 帧 `check.frames` 相同；Mac 点云 15/15 哈希相同；Pi 30 帧真实点云/PointCloud2/深度打包 0 mismatch；各阶段测试覆盖 NaN/sNaN/±Inf/非连续/空图/大端/异常形状等边界。
- Edge 全量：Pi/Mac `unittest discover` 307 tests OK（审计修复提交 `82dc95a`）。
- 文档检查：含本文档后双仓工作区 164 refs / 0；Mac（含 Edge 未跟踪文档）178 refs / 0。

## 5. 被否决/未默认启用的方案

这些方案在本轮实验中做过量化，但都因改精度、改 LR 语义、点云/覆盖退化或运动风险而不作为默认；生产代码不包含其默认路径：

- **`scale=0.5/0.55/0.6/0.625/0.75/0.8/0.875`**：降分辨率 SGBM 可省大量时间（如 `scale=0.6` 总时延 -39~-53%），但 scene32 近距→远距分布偏移/MAD 21→46 mm，`scale=0.8` scene32 点云 -12.5%、弱墙 plane RMS +2.9 mm，`scale=0.75` 综合不如 0.6/0.8；仅可作目标场景验收后的可选档。
- **`min_depth_m=0.6`（N=64）**：目标 ≥0.6 m 数据集覆盖/点云上升、ROI 精度不变，但总时延仅省 9–12%，且 0.48–0.6 m 近距物体会被裁掉（scene32 中位 0.499→0.620 m）。
- **`lr_scale=0.5/0.75`**：覆盖与点云下降 5–19%，接受 15–28% 真 LR 不一致；尝试放宽阈值/膨胀 mask/邻域容忍仍造成新点跨帧不稳或 fuse 变慢，全部否决。
- **去掉右目 SGBM / `no_lr` / `border_only` / `lv_only`**：目标 ROI 深度看似不变，但新增像素跨帧 std 明显变差（truth200 新增 2.64% vs 共享 0.83%），且接受大量 dmis；`border_only` 省约 45–50% SGBM，但接受 3.5–8.4% 真不一致点。
- **photometric/梯度/NCC/局部平滑替代 LR**：5×5 线索对 dmis 召回仅 7–34%，还会误拒棋盘好点，不是等价替代。
- **`roi_m` 裁剪**：目标 ROI 指标保持且省约 39–43%，但全景点云 -54~-71%、物体数归零，仅适合只消费固定 ROI 的场景（左余量需 ≥80 px）。
- **右目视差时间复用**（每 N 帧重算右目，中间帧复用历史）：N=2 省约 23% SGBM，但静态中间帧 mask 变化 1.3–3.3% 并逐 N 帧闪烁，pan 1 px/物体深度变化会导致新增点大部分不可信或 ROI 好点被误拒，只可作静态三脚架可选档。
- **SGBM 左右目并发线程**：输出一致，但 Pi/Mac 上 seq p50 19.24 ms vs 并发 33.56 ms（线程池过订阅），否决。

## 6. 风险与后续

- Mac 回放 3 轮交替已尽量抵消后台负载，但绝对毫秒仍受系统负载影响；最终在线验收需在 Pi 干净环境。
- ROS publish 在 Pi 上默认仍约 41–45 ms/次，未达到 30 Hz 的 33 ms 预算；若强制 30 Hz 发布需要降发布频率/分辨率或继续优化发布线程，属于语义/配置决策。
- live 异步消费把 overlay 写失败从“带崩主循环”改为打印 stderr 并继续；如需严格失败语义可另加错误回传。
- 输出逐字节一致性测试基于现有真实数据与边界 fuzz；NumPy 未来若改变分位数/稳定排序内部实现，需要重跑本归档列出的测试。
