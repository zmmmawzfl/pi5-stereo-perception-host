# GPU 基线前置：时间线拆解与 GCD SGBM 黄金参考（§63）

日期：2027-01-01。前置代码：Host a98569f（可选 timeline、分析器、golden 工具；默认管线不变）。本轮只完成 GPU 基线清单的 Step 1–3；没有实现 GPU/Metal 内核，也没有改 IMX219、640 流、SGBM 算法或默认配置。

## 0. 结论

- 常说的 **14.6 ms「过程外」不是一次实测的量**：它是 52.022（§3.14 full-before，n=69；同次 15:12 stats 的 p50 为 52.00）减 37.464（§3.20 base，n=2269），得 **14.558 ms**。两个数都由 timings_ms.total 算出：这是 pipeline.process() 内已计时的阶段之和，不是到达→完成的端到端；而且来自不同时刻、不同负载/配置。不能把这段差值当作 decode/queue/preview/publish 的已知成分，更不能做 GPU 的 benefit base。
- 本轮原地插桩并取同一 60 s 窗：**hard E2E（包已就绪的 poll_done → process_end）p50 35.144 / p95 40.910 ms**；其中 process_timed p50 33.765 / p95 39.249，**真正硬的 process 外开销 1.334 / 1.947 ms（p50/p95），平均 1.408 ms**，不是 14.6 ms。
- 主路径阻塞段都在 stereo-receive 线程：receive_select 0.146/0.361、decode 1.068/1.557、queue wait 0.019/0.033、process 33.834/39.375（另 process_other 0.042/0.190）；未分类余量 0。preview-worker（17.432/21.958）和 stereo-ros-publish（6.664/11.198）是独立 worker，**不计入 hard E2E / GPU-benefit base**。完整表见 §1.3。
- 黄金参考已冻结为 [docs/golden/bench_wall_gcd_30.json](golden/bench_wall_gcd_30.json) + [docs/golden/bench_wall_gcd_30_sgbm.npz](golden/bench_wall_gcd_30_sgbm.npz)：runs/bench_wall 前 30 对，实际 live 解释器 Python 3.14.10 + OpenCV 5.0.0（线程 2，OpenCL disabled）；benchmark_pipeline --reference 30/30 逐帧一致。详见 §2。

## 1. Step 1：过程外拆解（同一窗的 p50/p95）

### 1.1 「14.6 ms」的出处与不能相减的原因

| 值 | p50 ms | 来源 |
|---|---:|---|
| 2027-01-01 15:12 全栈 stats | 52.00 | 根 RESULTS_ARCHIVE §55（1 Hz stats 样本；§60 证明有偏） |
| §3.14 full-before，全帧 objects，n=69 | 52.022 | docs/latency_optimization.md §3.14 表 |
| §3.20 QoS base，全帧 objects，n=2269 | 37.464 | docs/latency_optimization.md §3.20 |
| 52.022 − 37.464 | **14.558** | 这就是常说的 14.6 的算术来源 |

52.022 的 full-before 是 viewer 还开着时的 full 条件；37.464 是后来 viewer 关、semantic+IMU 开、GCD2 的 QoS 8 臂基线。两者都是 pipeline.process 的 timings_ms.total 中位数，不是 E2E 字段；§55 还来自 1 Hz stats。14.6 混入了不同轮次的配置、负载与采样方式，不能叫「14.6 ms 过程外」。本轮在同一 60 s 窗直接量到的硬过程外只有 1.334 ms（p50）。

本轮 process_timed 中位 33.765，比 §3.20 的 37.464 低 3.699 ms；本轮没有改默认管线/算法，不能把这一差当成优化收益（跨轮系统负载/条件不同）。后续 A/B 仍需同轮配对。

### 1.2 时钟与口径

所有时间戳来自同一节点进程的 time.perf_counter_ns()。每个时间线事件在同一线程写入；threads_observed 给出实际线程。

- t_poll_done_ns：poller.poll 返回可读事件之后，碰 _recv_batch / drain_latest 之前。
- t_decode_start_ns → t_decode_end_ns：decode_packet(left) 与 decode_packet(right)；中间切一次。
- t_process_start_ns → t_process_end_ns：包住 pipeline.process() 的真实调用。
- **receive_select_ms = decode_start − poll_done**：收包批处理 + drain_latest 选最新完整对 + assembler 装配 + 开始 decode 前的准备（用户所说「queue wait 含 drain_latest」）。poll 之前等新包的 idle 等待不在内。
- **decode_ms** = decode_end − decode_start = decode_left_ms + decode_right_ms。
- **queue_wait_ms = process_start − decode_end**：无预取的解码→处理交接。
- **process_wall_ms = process_end − process_start**；**process_timed_ms = result.timings_ms.total**（pipeline 已计时阶段之和）；**process_other_ms = process_wall − process_timed**（_validate_pair 与段间未计时）。
- **hard_e2e_ms = process_end − poll_done**：只含阻塞主路径（stereo-receive）的这四段，不含 preview 与 ROS publish，也不含上一轮 process_end 到下一次 poll 的等数据时间。
- **outside_total_ms = hard_e2e − process_timed** = receive_select + decode + queue_wait + process_other。
- **unclassified_path_ms = hard_e2e − receive_select − decode − queue_wait − process_wall**（按定义必须为 0，用来检查遗漏）。
- 另算 **post_process_to_next_decode_start_ms**（上一帧 process_end 到下一帧 decode_start）与 **await_next_pair_ms**（再扣下一帧 receive_select 后的等待），以及 interframe；它们不进入 hard E2E / GPU-benefit base。

### 1.3 主路径实测（60 s 窗，n=1649 帧）

条件：2027-01-01 22:09–22:10 +08，Pi 30 fps 源 & IMU；Mac M2 8 GB，WITH_SEMANTIC=1、WITH_IMU=1、WITH_VIEWER=0、PREVIEW_PORT=8080、PUBLISH_HZ=30，默认 pc640_live + fpc_down 640 标定，ROS Python 3.14.10 + OpenCV 5.0.0 GCD、OPENCV_THREADS=2，QoS inherit，OPENCL disabled。warm 10 s；量窗 60.0086 s，pair_id 9289–11088。该稳帧条件下吞吐 = 1649 / 60.0086 s ≈ 27.48 fps。

| 段 | 实际线程 | 阻塞主路径 | p50 ms | p95 ms | mean ms |
|---|---|---:|---:|---:|---:|
| receive_select_ms（poll_done→decode_start，含 drain_latest/装配） | stereo-receive | 是 | 0.1462 | 0.3607 | 0.1784 |
| decode_ms（左右 imdecode；左 0.5521/0.8816、右 0.5072/0.7329，p50/p95） | stereo-receive | 是 | 1.0684 | 1.5573 | 1.1293 |
| queue_wait_ms（decode_end→process_start；无预取） | stereo-receive | 是 | 0.0192 | 0.0330 | 0.0226 |
| process_wall_ms（实际 process 调用） | stereo-receive | 是 | 33.8343 | 39.3746 | 34.6664 |
| └ process_timed_ms（timings_ms.total） | stereo-receive | 是 | 33.7650 | 39.2492 | 34.5890 |
| └ process_other_ms（验证/段间未计时） | stereo-receive | 是 | 0.0418 | 0.1901 | 0.0774 |
| **hard_e2e_ms**（poll_done→process_end） | stereo-receive | 是 | **35.1440** | **40.9101** | **35.9966** |
| **outside_total_ms**（hard_e2e − process_timed） | stereo-receive | 是 | **1.3342** | **1.9469** | **1.4076** |
| unclassified_path_ms | — | — | 0.0 | 0.0 | 0.0 |

对账：均值 0.1784 + 1.1293 + 0.0226 + 0.0774 = 1.4077，与 outside_total 均值 1.4076 只差舍入。分位数不能相加（各 p50 相加 1.2756 ≠ outside_total p50 1.3342），所以要以逐帧差分的分位数为准。最稳的结论是：**阻塞主路径的进程外只有约 1.33 ms（p50）/1.95 ms（p95），且 decode 占其中约 80%**。

### 1.4 非主路径 / 等待段（不计入 hard E2E）

| 段 | 线程 | 性质 | n | p50 ms | p95 ms | mean ms |
|---|---|---|---:|---:|---:|---:|
| preview total_ms | preview-worker | 异步、队列深度 1、可丢；排除 | 1649 | 17.432 | 21.958 | 17.739 |
| preview compose_ms | preview-worker | 同上 | 1649 | 15.430 | 19.562 | 15.674 |
| preview lag（t_start − 同帧 process_end） | preview-worker | 同上 | 1649 | 0.2627 | 0.5599 | 0.2921 |
| publish_ms | stereo-ros-publish | 独立发布线程；latest 限速/可覆盖；排除 | 1649 | 6.6643 | 11.1979 | 7.1383 |
| publish lag（t_start − 同帧 process_end） | stereo-ros-publish | 同上 | 1649 | 0.0473 | 0.7263 | 0.1729 |
| post_process_to_next_decode_start_ms | 等待/调度 | 不进入 hard E2E | 1648 | 0.4967 | 1.0361 | 0.5743 |
| await_next_pair_ms（再扣下一帧 receive_select） | 等待/轮询 | 不进入 hard E2E | 1648 | 0.3282 | 0.7373 | 0.3960 |
| interframe_ms（相邻 decode_start 差） | — | 节拍，不是延迟 | 1648 | 35.5373 | 41.2244 | 36.3938 |

threads_observed：frame→stereo-receive；preview→preview-worker；publish→stereo-ros-publish；summary→MainThread。MainThread 只跑 rclpy.spin_once，不跑主处理路径。preview 总数 1649、publish 总数 1649 均来自同帧集合；整次（含 warm）summary 记录 preview_dropped=2、worker_failed=false。

这份 trace 也单独对账了 process_timed：同一量窗的 /stereo/objects 全帧 timings_ms.total p50=33.767 / p95=39.249（n=1649），与 trace 的 33.765 / 39.2492 一致；最后一拍 /stats 报 fps 27.99、total_ms 33.787、preview_ms 17.19。

### 1.5 运行与复现备注

- 数据（runs/ 不入库）：runs/timeline63_20270101_220855/timeline.json（1.6 MB，1979 frame + 1977 publish + 1976 preview + summary，含 warm），以及同目录 measure_window.json、objects.jsonl、stats_samples.jsonl。measure_window 的 t0_mono_ns/t1_mono_ns 用来把 1979 帧筛到 1649 帧；筛选后的永久摘要副本为 [docs/golden/timeline63_window_summary.json](golden/timeline63_window_summary.json)，完整逐帧 timeline_window.json 只在 runs 下。
- 首次 22:07 试跑（runs/timeline63_20270101_2207）只拿到 objects/stats，没有 timeline.json：旧 stop_nav2_demo.sh 先 TERM、固定睡 1 s 后 SIGKILL，pointcloud 的 TimelineRecorder.close 没赶上原子写。修法是把 stop 的 TERM 宽限改为可配 STOP_TERM_GRACE_S（默认 5 s，等所有 pid 退出后仍 KILL 剩者）。随后 22:08 的正式 60 s 跑是手动先 TERM pointcloud、等 timeline.json 出现再停其余；22:14 的 15 s 短跑直接用改后的 stop_nav2_demo.sh，正常得到 589 KB timeline.json（frame 689、publish 688、preview 685、summary 1）并通过 JSON 解析。这项修改不改变运行期算法、默认配置或数值。
- 首次计时试跑不用于任何数字；正式窗只有 22:08–22:10 的 run。
- 本轮没有 powermetrics/CPU 采样，不新报 CPU 占用、温度或 power。默认管线代码未改；timeline 仅在 POINTCLOUD_TIMELINE_OUT/--timeline-out 非空时启用。

## 2. Step 2–3：GCD SGBM 黄金参考与判据

### 2.1 已冻结的文件和输入

- 参考清单：[docs/golden/bench_wall_gcd_30.json](golden/bench_wall_gcd_30.json)（497 KB，含逐帧 check）
- 数值侧车：[docs/golden/bench_wall_gcd_30_sgbm.npz](golden/bench_wall_gcd_30_sgbm.npz)（4.9 MB）：pair_ids int64 (30)、sgbm_disp float32 (30,480,640)、sgbm_valid/fused_valid/near_mid_mask bool (30,480,640)
- 固定回放：runs/bench_wall 的 pairs.jsonl（100 对），取 PairReplay 前 30（--max-pairs 30，pair_id 0–29）；pairs_jsonl_sha256 = 4e700d38c50831234be430513ffe3e6a40604c2466dccf8719e0f2f03b7e7c1f。原始 data/runs 按仓库约定不入 Git，只存本 manifest 的 hash 与 30 帧参考数组。
- arrays sha256 = 9d4e8856acf47be1685de5ae4063725b0bd324e99d1bd01a38a925fe41e59b89。
- manifest 顶层字段：schema=1，kind=gcd_sgbm_golden，timing_omitted=true；check 与 benchmark_pipeline 的指纹结构相同（input、result、object_json、detections_json、cloud），manifest 可直接作 --reference。

### 2.2 实际基线 / provenance

| 字段 | 值 |
|---|---|
| Host commit | a98569f891d77aa53334908407f7dbf835ed771a（a98569f，host_worktree_dirty_tracked=false） |
| 生成时间 | 2027-01-01T14:05:59Z |
| Host | macOS-27.3.1-arm64-arm-64bit-Mach-O |
| Python | 3.14.10（ROS micromamba env 的 python3，与 live stack 一致） |
| OpenCV | 5.0.0，threads=2，opencl=false，OPENCV_OPENCL_RUNTIME=disabled |
| OpenCV build_info_sha256 | 28b29bd66b86d77e2dc86e596e9b7fe32bdc9fba6266c1b4c3ebc27c69b94043 |
| OpenCV build_info | manifest.opencv.build_info 保存完整 getBuildInformation |
| SGBM requested | configs/pc640_live.yaml（manifest.sgbm.requested_config） |
| SGBM effective | manifest.sgbm.effective_result_meta（权威）：min_disparity=0, effective_scale=[1,1], num_disparities=80, full_disparity_range=[0,80], raw_scale=16, used_wls=false, scale=1, roi=""，work_size=[640,480]，lr_scale=1，postprocess=none |

**版本纠错**：.venv/bin/python 是 3.11 + OpenCV 5.1.0，而 start_nav2_demo.sh 的默认 live 解释器是 ROS 3.14 + OpenCV 5.0.0。最初用 .venv 生成的 manifest 记录 5.1.0，不是 live 基线；已用实际 live 解释器重新生成当前两份 golden。两份的 4 个数组（sgbm_disp/sgbm_valid/fused_valid/near_mid_mask）和 pair_ids 逐位相同，arrays sha 同为 9d4e…，因此只有 5.0.0 manifest 是当前权威。旧 5.1.0 文件仅在 /tmp/golden_v51_backup/，未入库。

**关键 requested SGBM 参数**（完整在 manifest.sgbm.requested_config）：block_size=5、uniqueness_ratio=10、speckle_window_size=150、speckle_range=2、disp12_max_diff=1、mode=sgbm_3way、lr_max_diff=1.0、texture_threshold=4.0、subpixel=true、postprocess=none、median_ksize=3、min_depth_m=0.5、num_disparities=96（被 min_depth_m 自动覆盖成实际 80，result meta 才算数）。

**复验**：用同一 live 解释器（ROS 3.14/OpenCV 5.0.0）运行 benchmark_pipeline --replay-root runs/bench_wall --config configs/pc640_live.yaml --calib data/calib/stereo_calib_640.npz --max-pairs 30 --warmup 0 --repeats 1 --opencv-threads 2 --reference docs/golden/bench_wall_gcd_30.json：exit 0，30 对逐帧等价，配置与标定一致，comparison.match=true，first_difference=null。复验的 p50 31.104/p95 37.386 只是非判据的旁路耗时，不替代 §1 的 live 数据。

### 2.3 Step 3 预定义 critical regions（沿用，固定不改）

| 区域 | 定义（已在 golden 中冻结） | 参考覆盖率（30 帧均值，min–max） |
|---|---|---:|
| full_valid | sgbm_valid（所有有效 SGBM 视差像素） | 80.01%（78.64–81.26%） |
| near_mid | fused_valid & isfinite(depth_m) & 0.3 m ≤ depth_m ≤ 3.0 m | 66.33%（占 fused_valid 70.83% 的 93.65%） |

golden 的 near_mid_mask 为 fused_valid & finite depth ∈ [0.3,3.0] m（逐像素位图）；sgbm_valid 与 fused_valid 分开存。后续 GPU 候选必须同时报 full_valid 与 near_mid 两组，不得只报其中一组。

四个准入维度（**数值阈值留到首轮 GPU 后，按 SGBM 在同一序列上的自噪声校准；本轮不预先编造阈值**）：

1. disparity p95：候选 sgbm_disp 与 golden 的逐像素绝对视差误差在两个 region 上的 p95（px）。
2. coverage delta：候选与 golden 的 valid 覆盖率差（百分点）；full_valid 与 near_mid 分别报。
3. objects count / position consistency：从参考 check.frames 的 object_json/detections_json（与候选同检测器）比物体数量、分类/位置与中心一致性；阈值待首轮 GPU 后的自噪声校准。
4. temporal jitter：候选序列的时域抖动必须 ≤1.1× 同条件 SGBM 的自噪声；具体统计/窗口在首轮 GPU 后先量 SGBM 自噪声再定。

硬约束不变：精度、延迟、速度、单位 CPU 占用必须同向更好，不能用一个换另一个；默认保持 640 流 / 30 fps / 5 mm 点云语义与 IMX219 不变。不能通过放宽阈值来接受精度回退。

## 3. 后续（尚未做）

- **Step 4**：等用户确认这版时间线与 golden 后，再做 gpu_stereo 占位：接口先调用现有 SGBM，证明连线与验收闭环。
- **Step 5**：fastforks.stereo 的 MLX 可行性只做 few-frame probe。
- **Step 6**：只有前面都过关、用户同意后才决定 Metal SGBM 内核。用户明确说「关于 Metal 的 GPU 先不写；先拿 14.6 ms 拆解和黄金参考，再谈内核」。本轮没有写任何 GPU/Metal 内核、没有安装 GPU 依赖、没有改默认管线。
