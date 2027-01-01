# 延迟优化与实时预览性能报告（2026-12-19，2026-12-25 增补 §3.6–§3.7，2026-12-28 增补 §3.8–§3.9；2026-12-29 增补 §0 通俗版；2026-12-31 增补 §3.10 第五轮与 A/B 配对基准；2027-01-01 增补 §3.11 体素 uint16 lexsort；§3.12 subpixel scratch 缓冲复用；§3.13 M2 P/E、OpenCV 线程、Nav2 bond 1.0s 与同输入在线/离线归因）；§3.14 逐进程开关归因（§57）；§3.16 OpenCV TBB/OpenMP 重编评估（未默认采用）；§3.17 完整 OpenMP4 离线评估（默认采用已由 §3.18 撤销）；§3.19 preview-worker 隔离与 sample/powermetrics 运行态（§61）；§3.20 线程 QoS 实验与 total_ms 口径（§62）；§3.21 过程外时间线拆解与 GCD 黄金参考（§63）

本文件归档 2026-12-13 至 2026-12-19 的默认链路延迟优化、正确性审计修复、预览线程优化、噪声影响与性能验证。约束始终是：不换 IMX219、不为了精度自动降 30 fps、保持默认 3 路 pipeline、5 mm 点云、检测/深度/点云输出语义不变；不提交 runs/data/models。

## 0. 用大白话说（给非技术读者）

- 把测距流程想成 8 个工位串行处理同一对左右图：校正 → 立体匹配 → 融合 → 亚像素 → 时域滤波 → 颜色检测 → 物体聚合 → 点云。以前一张图约 44 ms，现在 Mac 离线约 28–31 ms（受后台负载影响），**但 30/30 帧输出逐位一致**——没有用精度换速度。
- 省时间主要来自：少做重复拷贝/重复计算（亚像素、时域、物体聚合里的 RANSAC 抽样）；点云降采样和框内剔除更快；预览合成/JPEG 编码挪到独立线程、不堵接收；没人订阅的 ROS 大消息不打包。
- 采集/传输也补了短板：Pi 仍是 30 fps；ZMQ 接收端默认“只留最新完整帧”，Mac 慢时延迟从约 1.2 秒降到约 22 ms；libcamera SyncMode 让左右目曝光几乎同时（p95 约 2 ms→0.03 ms）；chrony 让 Pi 系统时钟对齐到毫秒级。
- 没有默认打开会掉精度或点云的方案：SGBM 0.5× 缩放、右目降采样、ROI 裁剪、更粗体素等要么让全景点云变少/深度偏移，要么只适合特定目标；它们只作实验或可选配置（`configs/pc640_nav.yaml` 为导航粗点云档）。
- 实际观感：预览更顺（异步预览、无订阅跳过）；Nav2 障碍点云只按需发布；在线端到端帧率上限仍主要受 Mac 主机负载影响，不在 Pi 的 30 fps 采集/同步。
- 一句话：**同样画质和输出，处理更快、积压更少、预览更顺；没有拿精度换速度。**

## 1. 结论速览

- **Pi 采集/同步链路仍是 30.0 fps**（pi.service，2026-12-19 实测 30.0 fps、skew 中位约 0.02–0.06 ms、150 对/5 s）。
- **默认单帧 pipeline 延迟（Mac M2，固定 30 对回放，2 OpenCV 线程）**：
  - 2026-12-13 `760fcf4`：p50 44.34 → 40.92 ms，p95 49.44 → 43.70 ms，回放 22.69 → 24.88 FPS，30/30 帧逐位一致。
  - 2026-12-18 第一轮 `d187208`（2 线程）：p50 32.591 / p95 40.154 ms，30.12 FPS；基线 `5fee957` t8 为 44.057 / 49.056 ms、22.61 FPS。
  - 2026-12-18 第二轮 `f97f5f8` vs `d187208` 同机交替 3 轮：p50 **31.084 → 27.791 ms（-10.6%）**，p95 **32.865 → 29.283 ms（-10.9%）**，mean 31.016 → 27.848 ms，回放 **32.24 → 35.91 FPS（+11.4%）**，30/30 帧 `check.frames` 完全一致。
  - 2026-12-19 审计修复后当前代码（同样 30 对、2 线程、Mac 当时仍有后台负载）：p50 **32.018 ms**，p95 **35.069 ms**，31.09 FPS；阶段 p50：rectify 0.52、sgbm 18.68、fuse 1.68、subpixel 3.36、temporal 1.76、detect 0.92、aggregate 4.25、depth 0.33。绝对毫秒受 Mac 后台负载影响，比较用同机 A/B。
  - 2026-12-28 第四轮（§3.8，subpixel 零拷贝 + temporal 省拷贝）：Pi 2 线程交替 A/B p50 **116.12→115.31 ms**（truth_075）/ **113.83→112.82 ms**（wall_174），30/30 逐帧等价；Mac 离线未复测，待上线补同命令 A/B。新增的 IMU 姿态估计与语义 SLAM 都是可选独立进程，默认不启动、不改默认管线。
  - 2026-12-31 第五轮（§3.10，SGBM/聚合/时域/点云/融合包装 + A/B 配对基准）：Pi 2 线程 truth_075 5 对 A/B p50 **137.60→116.18 ms**、p95 **155.61→124.99 ms**、FPS **7.25→8.57**，5/5 帧同向改善、4 份指纹逐位一致，但轮次间系统漂移较大（基线两轮 p50 157.5/117.7 ms），**不能把 15.6% 当作稳态收益**；点云路径 4 对 A/B p50 **40.45→39.33 ms**、p95 **44.75→41.32 ms**，4/4 帧改善且逐位一致。Mac 离线，待上线后按 `docs/AB_BENCHMARK.md` 跑同命令配对 A/B 后再定最终结论。
  - 2027-01-01 第六轮（§3.11，`voxel_downsample` uint16 lexsort）：Mac 30 对同机交替 A/B，基线 `c703158` → 候选 p50 **25.453→18.719 ms（−26.45%）**、p95 **26.779→20.326 ms（−24.10%）**、点云路径 FPS **39.30→53.40（+35.87%）**；`cloud` 阶段 p50 **21.929→15.308 ms（−30.19%）**；逐帧 30/30 改善，6/6 份逐帧指纹逐位一致。见 §3.11。
  - 2027-01-01 第七轮（§3.12，subpixel 线程局部 scratch 复用）：低负载 30 对 × 5 轮同机交替 A/B，基线 `5f86e2d` → 候选 p50 **29.959→29.328 ms（−2.11%）**、p95 **31.918→31.453 ms（−1.46%）**、FPS **33.54→34.12（+1.73%）**；subpixel 阶段 p50 **3.125→2.677 ms（−14.35%）**，逐帧 28/30 改善，10/10 份指纹逐位一致。同帧 50 次交替 wall 3.060→2.681 ms、process_time 7.252→5.778 ms。3 轮初测也通过（p50 31.854→30.816）；5 轮中间一次因 Mac load≈6.9 噪声失败，已如实记录后于 load≈4.0 复测通过；详见 §3.12。
  - 2027-01-01 诊断轮（§3.13）：M2 arm64/NEON/Accelerate 均已在用；OpenCV `--opencv-threads 1` 逐位一致但 p50 27.539→63.721 ms 被否，2 与 4 在噪声内。源码编 Nav2 Humble 1.1.20 支持 `bond_heartbeat_period`：实测 1.0 s 让 `nav2_all+fake_base` 单核百分比 44.459→18.772（−57.8%）、整机 busy 62.76→59.68%，FPS 22.729→23.237；但故障发现最坏 +0.9 s，是可靠性 tradeoff，未默认启用（补丁 `docs/patches/nav2_bond_heartbeat_1s.patch`）。同一批 30 对实时录制回放，匹配 22 对 online total 中位 44.544 ms vs offline 27.927 ms（配对中位差 +17.813 ms，SGBM +12.343 ms），当时整机 busy 紧窗 78.41% → 同输入仍慢，指向并发负载/线程竞争（逐项关闭归因见 §3.14），不是画面内容变化。
- **2027-01-01 逐进程开关归因（§3.14）**：反序关 viewer→Nav2→semantic，同一批实时录制回放：在线—离线配对差中位 full 18.680→只关viewer 17.774→再关Nav2 13.351→再关semantic 10.209 ms；viewer 变化 CI 含0不显著，Nav2 −4.423、语义 −3.142（顺序内）显著；关完三项仍 +10.2ms（SGBM 7.091）。`pointcloud_node` 回放与离线持平（−0.45ms），残差在 live 路径/系统后台。整机 busy 96.7/85.0→84.9/82.6→80.6/76.3→70.7/72.0→87.3/87.3%（重启full回升）。详见 §3.14 / 根 `RESULTS_ARCHIVE.md §57`。
- **2027-01-01 17:42 默认关 Nav2 网页 viewer（§3.15）**：`tools/start_nav2_demo.sh` 新增 `WITH_VIEWER`（默认0；1 才启动/等待/打印 8090）；默认只开8080预览。文档与菜单同步；不是精度/延迟 tradeoff，§3.14 viewer CI含0，不能当已证明优化。
- **2027-01-01 18:05 OpenCV 线程后端重编（§3.16）**：TBB2 p50 26.946→39.012 ms（更慢，否）；OpenMP4（8 次/侧 ABBA）p50 26.773→26.597 ms（−0.66%）、p95 28.039→27.619（−1.50%）、进程 CPU 9.890→9.525 s（−3.69%），16/16 逐帧 check 一致；但自编最小 cv2 缺 `CALIB_FIX_K3` 等 API、全量 7 errors，**未替换默认**。py-spy 0.4.4 在 macOS 无法 attach/native；powermetrics 无 CPU 温度。详见 §3.16。

- **2026-12-28 证据项优化（§3.9）**：
  - ZMQ 接收端默认 `drain_latest`（清空已到达积压、只配对最新完整帧，旧帧计入 `PairingStats.discarded`；`--no-drain-latest` 可关）。Pi 环回、30 fps 推流 + 模拟 ~20 fps 慢消费（每对 45 ms）8 s：收包时刻相对采集的年龄 p50 **1238→22 ms**、p95 **2010→36 ms**，处理完后 p50 **1284→67 ms**、p95 **2055→81 ms**；推流/配对不丢整对。
  - Pi libcamera `SyncMode`（左目 Server=1/右目 Client=2，`SyncFrames=100`）作为可选同步模式并写入 `configs/pi_stream640_live.yaml`：30 s 同机 A/B（各 900 对、0 掉帧、30.0 fps）skew 中位 **-0.098→-0.017 ms**、p90 **-0.091→0.019 ms**、p95 **-0.090→0.020 ms**；90 s 默认 live 配置生产服务（同时推流）2700 对 0 掉帧、30.0 fps，skew 中位 -0.017 ms、p95 0.028 ms。
  - SGBM ROI 实测（Pi，同机 14 帧）：裁掉上下 12% 的区域（`0.0,0.12,1.0,0.76`）总耗时约 -12~-17%，目标区深度中位/MAD 不变，但全帧点云与部分可靠目标减少（墙 180.6k→132.7k 点、3→2 可靠；2 m 棋盘 4→2 可靠），**不默认开启**。
  - 点云体素/裁剪实测（Pi，wall_174）：`0.005/stride1/6m` 44.8 ms、180.6k 点；`0.03/stride2/6m` **9.2 ms、13.7k 点（约 4.9×）**；新增可选 `configs/pc640_nav.yaml`（默认 `pc640_live.yaml` 5 mm 不变）。
  - Pi 安装 chrony（默认 `pool` + `rtcsync` + `makestep 1 3`，卸载 systemd-timesyncd）：NTP 偏移从 +48 ms/jitter 48 ms 降到 RMS offset 约 1–3 ms；Mac 离线，跨机对齐待上线后验。
- **点云/ROS 发布路径**：
  - `cloud_from_result`（5 mm/stride1）Mac **52.20 → 19.21 ms**（15/15 输出哈希相同；后续在 Mac 当前负载下实测约 28–30 ms）；
  - `exclude_points_in_boxes` **5.85 → 2.45 ms**（逐字节相同）；
  - `voxel_downsample` Pi **75.23 → 30.51 ms**；ROS publish 预算 Pi bad_boxes=0 **48.8–53.2 → 41.1–44.7 ms**，坏框路径 **63.45 → 47.94 ms**；live 6 轮交错 age p50 -5.3% / p95 -11.5%（负载波动大，仅指示）。
- **预览节点（pointcloud_node）2026-12-19**：
  - 根因：旧节点在接收线程里同步执行 `pipeline.process → composite → JPEG encode → update`，且 `PairFeed.prefetch=0`；Pi 30 fps、Mac 预览只有约 20–21 fps。
  - 改动：预览合成/JPEG 改到 `PreviewWorker` 独立线程（队列 1，丢旧帧不阻塞接收）；新增 `--opencv-threads`（默认 2）；没有订阅者的 ROS 话题不再打包/发布大消息（`_has_subscribers`，订阅者出现后自动恢复）；全景点云不再为无订阅的 `/stereo/points` 打包；避障云仍按需生成。
  - 受控 A/B（同一时刻 Mac 完整栈：Pi pi.service + pointcloud_node + Nav2 bench + nav2_viewer，交替 2 轮 × 每轮 8 s/10 s 采样）：旧节点 fps **19.85/19.69、20.03/19.73**（中位 **19.79**）→ 新节点 **20.83/21.02、20.69/20.61**（中位 **20.76，+4.9%**）；新节点 preview 合成/编码 **3.7–5.6 ms**（已不阻塞接收），`age_ms`（Host 收到帧到结果入队）约 **44–48 ms**，pipeline total 约 **42–47 ms**。
  - **未达到 Mac 上 30 fps 的原因**：Mac M2 8 GB 当时 load 6–7（Safari/WebKit ~40% CPU、WindowServer ~40%、Windows App/Activity Monitor 等），单管线 process 在负载下约 32–47 ms；ROS 点云打包/发布与单管线争用 CPU。诊断：关闭 ROS 发布（publish-hz 0.01）时 node 26.30 fps / total 34.36 ms；仅 node 无 Nav2/viewer 时约 23.5 fps；完整栈约 20–21 fps。Pi 采集仍是 30 fps；瓶颈在 Mac 主机消费，不在 Pi 曝光/同步/网络。
- **噪声没有因优化增加**：默认路径优化前后帧数组逐位一致（30/30，以及审计后默认 7 场景与 `5fee957` 0 数组差异；仅 `sgbm.meta` 新增少量键）。预览看起来“噪声多”来自场景远处的弱纹理深度（噪声随 Z² 放大）、预览色标 2–98% 自适应和 JPEG 质量 80，而不是管线改动；详见第 6 节。
- **全量验证（2026-12-19 当时）**：Host Pi `unittest discover` **786 tests OK（skipped=1）**、Host Mac **786 tests OK（skipped=10）**；Edge Pi **307 tests OK**；当时双仓 check_docs Pi **187 refs / 0**、Mac **201 refs / 0**；2026-12-23 文档/硬件归档后 Pi check_docs **219 refs / 0**（Mac 当时不可达，待复跑）。测试覆盖 NaN/Inf/空图/边界/形状/配置/CLI/协议等。
- **全量验证（2026-12-31 当前）**：Host Pi `unittest discover` **1059 tests OK（skipped=1，93.96 s）**；Edge unittest **567 tests OK**、pytest **938 passed / 830 subtests passed**（2026-12-31 晚新增 22 项：编码器/孔位图 2 项、encoder_watch 17 项、GPIO/IMU 总图与实测诊断 5 项）；`check_docs` **495 refs / 0**；Mac 已上线，待 mac-dsh 复跑全量/A-B。A/B 配对基准工具与文档见 §3.10 与 `docs/AB_BENCHMARK.md`。


- **2027-01-01 18:58 §3.17（默认已于 §3.18 撤销）**：完整 OpenMP4 的离线 16 对 A/B 曾见小幅同向改善（p50 26.494→26.459 ms 等），离线全量+热状态通过；但 19:55 在线全帧复测（viewer 关、semantic+IMU 开、固定4线程）GCD p50/p95 37.440/42.298 vs OMP4 37.752/42.595 ms（n=2993/2967），p50/mean OMP显著更慢，已默认回退 ROS python3+GCD+2线程；OpenMP 仅显式 OPENCV_OMP_SITE opt-in。详见 §3.18。
- **2027-01-01 20:54 preview-worker 隔离与运行态栈（§3.19）**：pointcloud_node 无 cloud-worker/overlay-saver；唯一可独立关的 PREVIEW_PORT 是 preview-worker+HTTP，--save-every 在 pc.receive.live。8 个45s全帧臂 ON/OFF/OFF/ON 与 OFF/ON/ON/OFF：原均值 ON p50 39.945 vs OFF38.236ms（FPS21.814 vs24.218），但时间漂移大；线性去趋势后 p50 +1.710ms（p=.657）、FPS −2.404（p=.343）不显著，pointcloud CPU +526.6 ms/s（+0.53 core，perm p=.014）、整机 CPU power +1457.6mW（p=.057）、E-res +5.87pp（p=.229）。QoS全在Default桶（其余=0，QoS(L/T)=-1/-1）；离线720帧 CPU2586.7ms/s、P-core93.6%（在线72–75%）。/usr/bin/sample：stereo-receive ON/OFF2540/1577叶，__psynch_cvwait166/45、__ulock_wait116/131、直接pthread_mutex2/2、madvise44/35、__kmp0/0（旧OMP4 540/2626）；无 recv/frombuffer/写盘热点。未改算法或默认。
- **2027-01-01 21:35 线程 QoS 与 total_ms 口径（§3.20）**：新增 opt-in `--qos-class`/`--qos-receive-class`（默认 inherit，不改默认）。本机 main 原已是 0x21，设 user-initiated 实为降到 0x19；新建 Python 线程默认 0x15 不继承。镜像 8 臂 45 s 全帧：基线 p50 37.464 ms / p95 40.201 / FPS25.21；main-only 37.663、receive-only 37.666、both 37.721；点估计全为变慢 +0.20~0.26 ms，无任何改善。P-core active 80.15→80.02/79.89/80.14%，点云 %PCPU 78.40→78.47/78.39/78.49%，功率/CPU 也在噪声内；OpenCV GCD 源码显式用 `DISPATCH_QUEUE_PRIORITY_DEFAULT`，本轮排除 QoS 主线程/线程级这条线。`total_ms`=`pipeline.process` 内分段 perf_counter 之和（第299行），不含等帧/解码/预览/发布，也不含 `_validate_pair` 与段间开销，不是端到端；详见 §3.20 / 根 `RESULTS_ARCHIVE.md §62`。
- **2027-01-01 22:10 时间线拆解与 GCD golden（§3.21 / §63）**：新增 opt-in timeline；修正 14.6=52.022−37.464 是跨轮 timings_ms.total p50 差，不是过程外实测。同窗 n=1649：hard E2E p50/p95 35.144/40.910 ms、outside 1.334/1.947 ms；decode 1.068/1.557、receive_select .146/.361、queue .019/.033、process_other .042/.190；preview/publish 异步不计。golden 30帧（live Py3.14/OpenCV5.0.0 GCD2）30/30逐帧等价。详见 §3.21 / docs/gpu_baseline.md。

## 2. 复现环境与命令

Mac 回放环境：Mac M2、8 GB、Python 3.11.9、OpenCV 5.1.0、numpy 2.4.6、`.venv/bin/python`。Pi 为 4 核 Cortex-A76（4 GB）。

固定回放基准（30 对；证据回放在工作区顶层 `../runs/bench_wall` 或自录 30 对，均不入库；命令 cwd=`macos-pc`，2 线程）：

```bash
cd /path/to/macos-pc
PYTHONPATH=. .venv/bin/python -m tools.benchmark_pipeline \
  --replay-root ../runs/bench_wall --config configs/pc640_live.yaml \
  --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --opencv-threads 2 \
  --out /tmp/mac_ab.json
```

全量测试（Pi 上建议限制线程，避免 OpenCV Rusticl/线程争用卡顿）：

```bash
export OPENCV_OPENCL_RUNTIME=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
cd macos-pc
../raspberry-pi/.venv/bin/python -m unittest discover -s tests -t .
../raspberry-pi/.venv/bin/python -m tools.check_docs
cd ../raspberry-pi
.venv/bin/python -m unittest discover -s tests -t .
```

## 3. 各轮改动清单

### 3.1 2026-12-13 `760fcf4 Reduce live latency without changing pipeline outputs`

- `pc/pipeline.py`：SGBM 与 subpixel 共用一次 BGR→gray；去掉 subpixel 后冗余 `np.where`；SGBM `_restore` 复用整帧缓冲；ground RANSAC 预测/内点计数按 chunk 向量化并批量 det/solve（保持同一 RNG 抽样顺序和 1-D 最优内点重算），iters<=0 保护。
- 结果：Mac 30 对 2 线程 p50 44.34→40.92 ms、p95 49.44→43.70 ms、22.69→24.88 FPS，30/30 帧逐位一致；Host 319 tests OK。

### 3.2 第一轮 `d187208 Optimize pipeline stages while preserving outputs`

- `pc/objects/aggregator.py`（agg-opt）：RANSAC 三元组假设缓存（PCG64 顺序一致）、连续缓冲计数、有限性快速路径；真实 4 数据集 15 帧 253 objects 与基线逐位一致。
- `pc/detect/color.py`（detect-opt）：`cv2.inRange` + LUT + boundingRect ROI；336 帧随机图 0 差异，Pi 约 2.6×。
- `pc/fuse/router.py`（fuse-opt）：TLS scratch + `_lr_fast` + `np.where` 像素构造；真实帧/边界 0 差异。
- `pc/stereo/subpixel.py`、`pc/temporal/filter.py`（post-opt）：缓存 mapy、单次三段纵向 remap、dense/sparse 平滑 scratch；fuzz/跨形状 0 差异。
- `pc/stereo/sgbm.py`：`lr_scale` 配置默认 1.0（仅实验项，默认关闭）、int16 快路径、`_restore` 预校验；`shared/config.py` 配置字段与校验。
- `tools/benchmark_pipeline.py`：`--opencv-threads`、`--reference` 对照检查。
- 新增测试：`test_aggregator_opt.py`(14)、`test_detect_color_opt.py`(20)、`test_fuse_opt.py`(10)、`test_post_opt.py`(12)、`test_sgbm_lr.py`(20)。
- 结果：Mac t2 p50 32.591 / p95 40.154 ms、30.12 FPS；t8 34.219 / 28.31 FPS；30/30 帧结果除 `sgbm.meta.lr_scale` 新键外与基线逐项一致。

### 3.3 第二轮 `f97f5f8 Optimize pipeline and pointcloud stages while preserving outputs`

- `pc/objects/aggregator.py`：PCG64 状态缓存、惰性地面点云、精确分位数快路径；60 真实帧 + fuzz 逐位一致。
- `pc/stereo/sgbm.py`：包装层与缓冲复用；`pc/stereo/subpixel.py`、`pc/temporal/filter.py` 继续微优化。
- `pc/depth/pointcloud.py`：颜色 gather、体素分档稳定排序与单点组快路径、PointCloud2/16UC1 打包、`exclude_points_in_boxes` 全块计算；真实帧逐字节一致。
- `pc/ros2/pointcloud_node.py`：PointCloud2/图像打包与 obstacle cloud 复用（无坏框时 clone 而非重打包）。
- `pc/receive/live.py`、`pool.py`：异步结果消费、overlay 异步落盘、云提交非阻塞丢最旧；overlay 写失败改为 stderr 继续而非带崩主循环。
- 新增测试：`test_aggregator_opt2.py`(21)、`test_live_opt.py`(29)、`test_post_opt2.py`(9)、`test_ros_publish_opt.py`(22)、`test_sgbm_wrapper_opt.py`(9)。
- 结果：Mac 交替 3 轮 p50 31.084→27.791 ms（-10.6%）、p95 32.865→29.283 ms（-10.9%）、32.24→35.91 FPS，30/30 一致。
- 点云：Mac `cloud_from_result` 52.204→19.211 ms（15/15 hash 一致）、`exclude_points_in_boxes` 5.848→2.453 ms；Pi voxel 75.23→30.51 ms、ROS publish bad_boxes=0 48.8–53.2→41.1–44.7 ms、坏框 63.45→47.94 ms；live 6 轮交错 age p50 -5.3% / p95 -11.5%。

### 3.4 2026-12-19 全代码审计修复（`3ef9868` / `55e45b3` / `64f8950`）

用户要求检查所有代码中的歧义/bug 并修复，明确不引入新错误。5 个只读审计范围覆盖 Host/Edge 全部代码，修复：

- Host pipeline/objects/config：对象点云极端标定 lazy 回退、空 ROI/NaN/非 bool valid/精确分位数；pipeline 输入形状/通道/dtype 校验、旋转后 epipolar、空检测缓存/pair_id 重置、coverage/object_json 拷贝；config 严格 Mapping/布尔/枚举/范围与覆盖冲突校验，删除未使用字段 `ObjectConfig.snap_bottom`（旧 YAML 若含它会报错）。
- Host stereo/fuse/detect/rectify/temporal：SGBM ROI 实际缩放/非零 `min_disparity` 视差范围、WLS dtype 单位与饱和过滤、`_restore` 插值前清零；learned 输出宽度与严格 shape；subpixel valid 标量/广播；temporal 形状变化 ValueError/0-d/非 2D；router 空帧/阈值/形状；rectifier 严格校验/+inf→NaN；detect base/color/yolo 校验与裁剪。
- Host receive/ROS/tools：预取 EOF 丢帧/--max-pairs、save-cloud 与 cloud_every 对齐、overlay 写失败不熔断、无 preview 的 ROS 仍走 latest/rate 上限且 EOF flush 最后一帧、CloudWorker 错误上报、PairFeed close；base_model watchdog 非有限/负 timeout、NaN clamp、cmd_vel_bridge linger 停车帧、cmd_vel_sink 默认仅本机 `tcp://127.0.0.1:5560` 与严格类型/max 校验、PairRecorder resume/非空目录保护/原子写与 `_strict_int`、publisher Tee/Null/meta 降级/close 超时；工具缺失 import/YAML 错误/退出码（`check_calib` 输入错误 exit 2、`skew_offline --out` 必填、`run_demo` 显式 `--calib`/错误码等）。
- Host validate（lead 直接修）：metrics/resources/visualize/compression/report 输入校验、空帧/None/标量/形状/有限性、原子写。
- Edge：capture_calib `--resume` 失败不覆盖 capture.json、旋转缓存不一致重检；service SIGTERM/SIGINT/StopIteration 与持续 FrameSkewError 有界退出（bad_streak/bad_since，同步预算 max(100,max_frames)、10 s 上限）；IMU FIFO 分批/溢出/畸形 header；calib SB/classic 不混用与 per_view；Edge config 严格 `_parse_bool`/YAML 错误；rig_check/imu_probe/timestamp_baseline 等工具修复。
- 正确性/移植性修复中唯一与默认输出相关的是 `sgbm.meta` 新增 `min_disparity / effective_scale / full_disparity_range`（以及 `lr_scale`）元数据键；默认 7 场景（default/temporal/roi/min_depth/median/subpixel_off/texture）与 `5fee957` 对比 0 数组差异；自定义 right matcher 在 `min_disparity>0` 时右目有效视差补 `rd>=md` 下界；ObjectAggregator 在 Mac numpy 2.4.6 的 LinAlgError singular 批次回退逐行求解。
- 审计后新增测试文件与数量见测试归档；全量 Host 786 tests OK（Pi skipped=1、Mac skipped=10）、Edge 307 tests OK。

### 3.5 2026-12-19 预览性能与订阅感知发布（当前工作树 / 本报告同批提交）

- `pc/ros2/pointcloud_node.py`：
  - 预览合成/JPEG 放入 `PreviewWorker` 独立线程（队列深度 1，丢旧帧），接收循环不再同步 `composite/update`；统计携带 `age_ms`（Host 收到帧到结果入队）与 `preview_ms`；预览线程异常会记录并让节点失败退出，清理时先 close preview_worker 再关闭 server；测试改为异步语义并验证 latest/stats。
  - 新增 `--opencv-threads`（默认 2，校验 >=1），在构建 pipeline 前 `cv2.setNumThreads`；与 `pc.receive.live` 的单管线默认一致。
  - `_has_subscribers`：没有订阅者时不打包/发布大消息；`/stereo/points` 无订阅时不再打包（当前 Nav2/viewer 只订阅 obstacle_points）；obstacle 无坏框且只发 obstacle 时复用一个 packed 消息；object_clouds、image/depth/motion/camera_info 也按订阅者跳过；订阅者出现后下一帧自动恢复。测试覆盖 helper、CLI 默认/非法参数、真实 loopback 预览。
- 结果见第 1 节受控 A/B；诊断数据见第 4 节。

### 3.6 2026-12-25 第三轮：点云体素、覆盖率与相机去重复拷贝（`44f2d3f` / Edge `5fe69ed`）

- **点云 `voxel_downsample`（`pc/depth/pointcloud.py`，`44f2d3f`）**：排序键转置为 `(3, n)` 连续后分轴 `divide/floor/min/max`；新增 int32 混合进制打包档（三轴跨度乘积 `< 2^31` 时 `((kx-lo0)*s1+(ky-lo1))*s2+(kz-lo2)`，稳定 `argsort` 实际走 4 趟 radix；否则保持 int64 21-bit / lexsort fallback）；多点均值改为原地 `np.divide`；颜色改用整数 `reduceat`（`uint32`，`n*255 >= 2^32` 退回 `int64`）再按原 float64 `divide/rint/clip/uint8` 表达式处理。
  > 2027-01-01 又在此前新增 uint16 lexsort 首选档，见 §3.11；此处为 2026-12-25 历史描述。
  - 逐位验证：6 真实帧×5 档体素（0.0005/0.002/0.005/0.02/0.05）+ `cloud_from_result`（stride 1/2，voxel 0.005/0.02/0）`sha256` 全一致；另独立验证 3 真实帧 + 60 组随机 fuzz + NaN/Inf/-0/大值 fallback 全一致。
  - 独立交替基准（Pi，`process_time`，2 线程，DSH 负载，172k 点）：`voxel_downsample 0.005` **38.11→31.53 ms（-17.3%）**；`cloud_from_result stride=1 voxel=0.005` **48.36→44.27 ms（-8.5%）**；子代理在另一负载下测得 -23%/-13.3%。
  - 新增 `tests/test_opt2_io_voxel.py`（11 tests；内嵌 legacy 参考，覆盖 int32 乘积/偏移边界、稳定并列与 float32 求和顺序、颜色 .5 舍入、sNaN fallback、n 跨 50k 阈值、fuzz）。
- **覆盖率快速路径（`pc/pipeline.py`，`44f2d3f`）**：`float(np.mean(bool))` → `_mean_bool`（`count_nonzero/size`；空数组/非 bool 保留 `np.mean` 语义）。microbench **0.346→0.048 ms**，逐位一致；新增 `tests/test_opt2_pipe_coverage.py`（3 tests）。15 对 reference benchmark 仍 15/15 逐帧等价。
- **相机去重复拷贝（Edge `pi/capture/picamera2_backend.py`，`5fe69ed`）**：picamera2 `make_array("main")` 本身已返回独立拷贝；旧代码再 `.copy()` 一次是冗余（真机探针约 0.285 ms/帧）。改为 `_owned_capture_array`：仅当数组不拥有数据或非 C 连续时补 `.copy()`。真实相机 `--no-stream --duration 2` smoke：46 对/92 帧、period median 33136 µs（约 30.18 fps）、无错误；新增 `tests/test_capture_copy_opt.py`（3 tests）。
- **被否决的微优化**：detect 空 hue bin 跳过（bincount 判空，9.039→10.847 ms，慢 1.81 ms）；temporal 用 `flatnonzero` 统一 hold（8.565→8.605 ms，无收益）——均已回滚，不进入代码。
- **2026-12-25 当时全量验证（历史）**：Host pytest **816 passed, 1 skipped, 1193 subtests**（Pi；`44f2d3f`）；Edge pytest **879 passed, 808 subtests**、unittest **508 tests OK**（`5fe69ed`）；双仓 `check_docs` **300 refs/0**。
- **IMU 噪声**：Edge `1dea7a8` 默认启用 ICM-45686 片内 100 Hz UI LPF，静态 ABBA 噪声 accel 降 52–57%、gyro 降 38–55%；实现/测量/限制见 Edge `docs/imu.md` 与 `../runs/opt_20261225/imu_noise/`。Host 延迟报告只列交叉引用。


### 3.7 2026-12-25 第三轮补充：subpixel mapx 复用与 LR 一致性（`4c78851`）

- **`pc/stereo/subpixel.py`**：`_three_right_shifts` 的 `mapx`（3×h×w float32，640×480 约 3.69 MB）和 `xs` 改为线程局部（TLS）scratch，按 `(h, w)` 缓存、每线程最多 4 个 shape；`cv2.remap` 仍返回新数组，返回值不与 scratch 共享；空图形状保持原 `cv2.remap` 行为。
- **`pc/fuse/router.py`**：`_lr_fast` 的 `np.clip(xr, 0, w-1)` 改为无符号 `np.minimum(xr.view(uint32), uint32(w-1))`（`w==0` 回退 clip）；`abs(diff) <= lr_max_diff` 改为 `diff <= lr_max_diff & diff >= -lr_max_diff`，复用已消费的 `tmp_b`，省去 `abs` 整图读写。越界像素 `evaluated=False`，其 gather 值被 `evaluated` 掩掉，`ok/evaluated` 逐位不变。
- **等价性**：lead 独立验证 3 真实帧 `refine_disparity_subpixel`、`lr_consistent`、`fuse` 与旧实现完全一致；整段 15 对回放（`--reference`）**15/15 逐帧等价**；LR 边界/NaN/Inf/±0/大视差/空形状 420 组 fuzz 与旧实现一致。新增 `tests/test_opt2_pipe_subpixel.py`（8 tests）与 `tests/test_opt2_pipe_router.py`（7 tests）；聚焦 149 tests OK。
- **性能**（Pi，2 线程，`process_time` 交替，DSH 负载，3 帧中位数）：subpixel `refine` **33.267→32.069 ms（-1.198 ms，-3.6%）**；`lr_consistent` **6.610→5.999 ms（-0.611 ms，-9.3%）**；`fuse` **7.761→6.592 ms（-1.170 ms，-15.1%）**。子代理在另一负载下测得 subpixel -1.055 ms（5.6%）、lr -0.332 ms（5.5%）、fuse -0.450 ms（6.5%）；方向一致，绝对收益随负载变化。
- **整轮全量验证（`4c78851`）**：Host Pi pytest **830 passed, 1 skipped, 1193 subtests passed**（84.60s；`../runs/opt_20261225/host_pipeline_lead/full_host_tests_after_subpixel.log`）；Edge `5fe69ed` pytest **879 passed, 808 subtests**、unittest **508 tests OK**。
- **风险/被否决**：TLS scratch 每线程最多 4 个 shape（约 14.8 MB；常规 1 个 shape 约 3.7 MB），有界；router 无符号夹取依赖当前 `_lr_fast` 只用下标 gather 且最终被 `evaluated` 掩掉，若未来提前暴露 `d_r/v_r` 需重审；`w==0` 已回退 `clip`。subpixel 预分配 remap 输出/`dst` 复用、`logical_not+copyto` 清零、`np.any(..., where=~valid)`、router `np.take`/int32 索引 gather 均实测更慢或不稳定，已否决。

### 3.8 2026-12-28 第四轮：subpixel 无效值零拷贝与 temporal 省重复拷贝（opt4）

- **`pc/stereo/subpixel.py`**：`refine_disparity_subpixel` 新增 keyword-only `invalid_is_zero=False`；调用方保证 `disp` 在 `valid=False` 处已为 0 时跳过 `np.where(valid, disp, 0)` 的整幅 float32 分配/拷贝，直接只读复用输入视图；默认 `False` 行为与原路径逐位一致。
- **`pc/pipeline.py`**：`learned is None` 时传 `invalid_is_zero=True`（`fuse` 在 learned=None 的两条路径均保证无效处 disp=0）；learned 非空时保持默认路径。
- **`pc/temporal/filter.py`**：`cur_disp = np.where(cur_valid, disp, 0.0).astype(np.float32, copy=False)`，省掉一次整幅 float32 重复拷贝；返回数组仍不与输入/历史共享内存（`_prev_valid.copy()` 保留，现有测试明确断言隔离）。
- **逐位等价**：`truth_075` 30 帧 + `weak_wall/wall_174` 30 帧 `--reference` 全部 **30/30 逐帧等价**；新增 `tests/test_opt4_subpixel_invalid_zero.py`（7 项，含 frozen 参考与边界 fuzz）和 `tests/test_opt4_temporal_copy.py`（3 项）；聚焦回归 109 passed/243 subtests，lead 复跑 71 passed/140 subtests。
- **Pi A/B**（load≈1.5–2.0 干净窗口，30 帧，2 线程，base=`9fc24ac` 副本，base/new/new/base 交替）：`truth_075` process p50 **116.12→115.31 ms（-0.81 ms）**、mean 117.82→116.54 ms；`weak_wall/wall_174` p50 **113.83→112.82 ms（-1.01 ms）**、mean 119.16→113.25 ms。分阶段中位：truth subpixel 16.42→15.98（-0.44 ms）、temporal 5.66→5.29（-0.36 ms）；weak subpixel 16.50→15.68（-0.82 ms）、temporal 5.26→4.94（-0.32 ms）。SGBM 自身 ±0.5 ms 波动；同进程交替 microbench subpixel -0.42 ms、temporal 8 帧序列 45.39→41.20 ms（约 -0.34 ms/帧）。Mac 实测待上线后补（代码路径与平台无关，预期同量级）。
- **本轮回退/否决**：`voxel_downsample` combo 排序（单次 int64 排序拼原下标）虽逐位等价，但整函数同进程交替 A/B 反而更慢（0.005: 23.64→24.16 ms；0.03: 20.93→23.03 ms），已回退 `pc/depth/pointcloud.py`；RANSAC 分块并行、subpixel cv2 公式替换、voxel lean 取数、点+色 struct/列/融合 gather、colored_pointcloud 变体、temporal 去 `_prev_copy`、live `left_mean` 均否决（证据见提交说明/opt4 报告）。SGBM 右目无无效后处理可省（raw_r 后处理仅约 0.68 ms，SGBM 本身占 65–75%）。

### 3.9 2026-12-28 证据项：ZMQ 接收清积压、libcamera SyncMode、ROI/点云与 chrony

约束不变：不换 IMX219/不降 30 fps/不改变默认 5 mm 点云与默认管线输出；Mac 当时离线，以下均在 Pi 5 实测，Mac 上线后补跨机 A/B。

#### （1）ZMQ 接收端清积压 `drain_latest`（Host）

- **诊断**：`ZmqPairSource` 每次只 `recv_multipart()` 一条消息；当 Host 消费慢于 Pi 30 fps 时（例如每对 45 ms ≈ 20 fps），ZMQ 内部队列之外的 TCP 内核缓冲会积累~1.3 s 的旧帧。`RCVHWM=8` 不能阻止内核缓冲积压；实测 `CONFLATE` 会把 multipart 包截成单段（只剩 header 或 payload）、`SNDHWM=1` 会半对丢左右帧，均不可用于当前 `[header_json, payload]` 协议。
- **实现**：`ZmqPairSource` 新增 `drain_latest`（`PairFeed` 默认 `True`；`record_pairs`/直接构造仍默认 `False` 无损）与 `max_drain=4096`；每次唤醒后用 `NOBLOCK` 清空已到达消息，若批内存在完整帧对则只把最新完整对交给 `PairAssembler`（无完整对时保留全部，等待另一侧到达）；丢弃的帧计入 `PairingStats.discarded`（同时计入 `received`）。`live`/`pointcloud_node` 默认开启，可 `--no-drain-latest` 关闭；`live` summary 的 `prefetch` 增加 `drain_latest`，`pairing` 增加 `discarded`。
- **Pi 环回 A/B**（`pi.service` 30 fps 推流；消费脚本每对 sleep 45 ms，8 s；base/drain 各两轮）：

| 指标 | base（无 drain） | drain_latest |
|---|---:|---:|
| 收包相对采集年龄 p50 | 1238 / 1221 ms | **22.2 / 21.4 ms** |
| 收包相对采集年龄 p95 | 2010 / 2005 ms | **36.3 / 36.1 ms** |
| 处理完（+45 ms）年龄 p50 | 1284 / 1266 ms | **67.3 / 66.4 ms** |
| 处理完年龄 p95 | 2055 / 2050 ms | **81.4 / 81.2 ms** |
| emitted / discarded | 163–164 / 0 | 162–165 / 148–152 |

- **在线 live 环回**（Pi 上同机 `pc.receive.live`，`--max-pairs 8 --prefetch 2`）：配对 `received=20, emitted=8, discarded=4, duplicates=orphans=0`，`ts_diff_ms` 中位 0.018 ms（同时验证 SyncMode）；`drain_latest=true` 生效。

#### （2）libcamera SyncMode 同步（Edge）

- **可用性**：rpicam-apps v1.15.0 / libcamera v0.8.0+rpt20261104；两台 IMX219 均暴露 `SyncMode (0, 2, 0)` 与 `SyncFrames (100, 100000, 1000)`。
- **实现**：`SyncConfig` 增加 `mode: p_controller|libcamera`（默认 `p_controller` 兼容）与 `sync_frames: int=100`（100..100000）；`Picamera2Backend` 在 `libcamera` 模式下对左目写 `SyncMode=1`、右目写 `SyncMode=2` 与 `SyncFrames`，`pi.service` 跳过逐对 P 环（`ctl=None`）但保留坏对收敛预算；`pi.service --sync-mode/--sync-frames` 可覆盖。`configs/pi_stream640_live.yaml` 已启用 `mode: libcamera`、`sync_frames: 100`；回退改 `mode: p_controller` 或加 CLI 参数即可。
- **30 s 同机 A/B**（`--no-stream --duration 30`，各 900 对、0 dropped、30.0 fps）：

| 指标 | P 控制器 | libcamera SyncMode |
|---|---:|---:|
| skew 中位 | -0.098 ms | **-0.017 ms** |
| skew p90 | -0.091 ms | **0.019 ms** |
| skew p95 | -0.090 ms | **0.020 ms** |
| skew min / max | -2.282 / -0.079 ms | -3.193 / 0.056 ms |
| 逐对控制调用 p50 | 0.031 ms | 无（0 次） |

- **90 s 生产配置带载实测**（`pi.service` 默认 live 配置，30 fps 推流 + SyncMode）：2700 对、0 dropped、30.0 fps；skew 中位 -0.017 ms、p95 0.028 ms、min -0.093 ms、max 1.339 ms；publisher 0 dropped，encode p50 2.84 ms、send p50 0.128 ms、queue_age p50 0.045 ms、平均 25.3 KB/帧；`control.call_ms` n=0。
- **限制**：SyncMode 依赖当前 libcamera 支持；启动最初若干帧可能出现 ~1–3 ms 瞬态（本机 max_skew_ms=10 内、不丢帧）；若旧驱动报不支持需回退 `p_controller`。

#### （3）SGBM ROI 与点云体素/裁剪评估（未改默认输出）

- **SGBM ROI**（已有 `sgbm.roi_xywh`，Pi 每数据集 14 帧，DSH 负载下绝对毫秒偏大、看相对值）：

| 数据集 | 配置 | total p50 | SGBM p50 | 目标覆盖 | 目标 z 中位 | 点云点数 | 可靠目标中位 |
|---|---|---:|---:|---:|---:|---:|---:|
| truth_075 | base | 259.6 ms | 205.1 | 1.000 | 0.7505 | 107085 | 1.0 |
| truth_075 | 0,0.12,1,0.76 | 207.2 (-20%) | 159.4 | 1.000 | 0.7505 | 70702 | 1.0 |
| truth_200 | base | 250.9 ms | 199.2 | 1.000 | 1.9793 | 179775 | 4.0 |
| truth_200 | 0,0.12,1,0.76 | 217.9 (-13%) | 157.3 | 1.000 | 1.9793 | 136377 | 2.0 |
| wall_174 | base | 252.4 ms | 199.1 | 0.802 | 1.7296 | 180555 | 3.0 |
| wall_174 | 0,0.12,1,0.76 | 209.2 (-17%) | 150.4 | 0.799 | 1.7291 | 132705 | 2.0 |
| wall_174 | 0,0.2,1,0.6 | 184.7 (-27%) | 136.2 | 0.686 | 1.7303 | 104294 | 1.0 |
| sheet_0725 | base | 250.2 ms | 201.9 | 0.9999 | 0.7280 | 120326 | 1.0 |
| sheet_0725 | 0,0.12,1,0.76 | 220.5 (-12%) | 171.3 | 0.9998 | 0.7277 | 82263 | 0.0 |

  ROI 会裁掉画面上下/两侧；目标区中心精度基本不变，但全景点云和靠近 ROI 边缘的检测框会减少/变成不可靠，无法满足“保持全场景输出”，因此**不作为默认**，仅保留配置项给固定 ROI 场景。
- **点云体素/裁剪**（Pi，wall_174，5 帧×2 轮，`cloud_from_result`；当前默认 `0.005/stride1/max_depth6.0`）：

| 配置 | p50 | 点数中位 |
|---|---:|---:|
| 0.005 / s1 / 6 m（默认） | 44.8 ms | 180606 |
| 0.005 / s1 / 4 m | 33.0 ms | 180599 |
| 0.005 / s1 / 2 m | 26.9 ms | 141265 |
| 0.03 / s1 / 6 m | 37.8 ms | 17599 |
| 0.03 / s2 / 6 m | **9.2 ms** | 13703 |
| 0.05 / s2 / 6 m | 7.6 ms | 5048 |
| 0.03 / s3 / 6 m | 4.1 ms | 10420 |

  按“voxel≈最小特征尺寸”的移动导航规则，5 cm 栅格用 0.03/stride2 已足够且点云打包/发布更轻；为不改变默认 5 mm 演示云，新增可选 `configs/pc640_nav.yaml`（0.03/s2/4 m），默认 `pc640_live.yaml` 不变。

#### （4）Pi chrony + rtcsync

- 安装前：systemd-timesyncd，NTP 偏移 **+48.04 ms**、jitter 47.6 ms、root distance 296 µs；RTC 与系统基本同步。
- 安装 chrony（Debian 13 `4.6.1`，默认 `pool 2.debian.pool.ntp.org iburst`、`rtcsync`、`makestep 1 3`，自动卸载 systemd-timesyncd）后：4 个 NTP 源在线，`chronyc tracking` 显示 system time 快约 0.3–2.5 ms、RMS offset 约 **1.17 ms**（运行约 2 min 后），RTC 与系统一致；`timedatectl` 显示 NTP active。Mac 离线，Pi↔Mac 跨机对齐与 chrony 对 Mac 的效果待上线后测；回退可 `sudo apt-get install systemd-timesyncd`。

### 3.10 2026-12-31 第五轮：A/B 配对基准与 SGBM/聚合/时域/点云/融合包装微优化

约束不变：不换 IMX219、不为了精度降 30 fps、默认管线输出逐位一致、不提交 runs/data/models。基线为 `803d0de`（A/B 工具基线；其 pipeline 代码与 `0a9872d` 相同），候选为当前工作树；A/B 工具与文档在 `c4b2797`/`803d0de`/`992a736`。

#### （1）新增 A/B 配对基准

- `tools/benchmark_pipeline.py` 新增 `--samples`：在原有 p50/p95/FPS 之外输出逐帧 `wall_samples_ms`/阶段 `stage_samples_ms`；`tools/benchmark_pointcloud.py` 为点云三段（`cloud_from_result`/`exclude_points_in_boxes`/`points_in_bbox`）提供同样的逐帧采样。
- `tools/ab_benchmark.py`：对同一数据集用 `git worktree` 检出基线 ref（或直接运行候选工作树/另一 ref），交替 A-B/B-A 多轮运行 `benchmark_pipeline` / `benchmark_pointcloud`，按帧配对计算配对差值、改善/变慢计数、近似 Wilcoxon 符号秩 p 值，并比对每次运行的 `check.frames` 指纹与输入指纹；缺失配对样本、样本长度/轮数不一致直接判失败（不再静默通过）。退出码：`0` 通过、`1` 输出/输入不一致或配对证据不足、`3` 仅速度倒退、`2` 运行/配置错误。
- 文档 `docs/AB_BENCHMARK.md` 记录用法、指标解释、退出码与“不要只看均值/单轮”的注意事项；测试 `tests/test_ab_benchmark.py` 10 项覆盖 worktree、指纹、paired 校验、错误退出等。

#### （2）候选实现（全部保持默认输出逐位一致）

- `pc/stereo/sgbm.py`：左目 `min_disparity==0` 时用 `np.multiply(..., dtype=float32)` 直接在还原缩放阶段预清零并跳过后续冗余清零；右目在 `min_disparity==0`、`lr_scale==1`、`int16` 连续且 `0 < num_disparities <= 2048` 时走 `uint16` 位模式快路径（`ru <= 65536-16*N` 判无效），其余情况保留原路径。**审查时发现并修复**：快路径上界原写成 `4095`，而正 `int16` 的位模式最大 32767，需 `N<=2048` 才能保证全部落在无效侧；`tests/test_sgbm_opt2.py` 覆盖 `N=2048/2064/4080` 等边界与穷举 int16 还原，9 项通过。SGBM 核心算法、参数与 LR 校验逻辑未改。
- `pc/objects/aggregator.py`：用基于 `np.partition` 的 `_fast_median`/`_fast_median_iqr` 替代 ROI/地面点的通用分位数计算（2320 组 fuzz 与 `np.median`/`np.percentile` 逐位一致，保留 `-0.0` 等位模式）；`fit_ground_plane` 的惰性地面分支在 `_fit_plane_core` 内加 `min_inlier_ratio=0.25` 早退（仅当 `GroundPlane.is_plausible` 未被猴子补丁替换时启用，且早退只会跳过必然被 `is_plausible` 拒绝的平面）；14 个真实缓存帧 42 项对照 0 差异，500 组 fuzz 0 不一致；`tests/test_aggregator_opt3.py` 4 项回归。
- `pc/temporal/filter.py`：平滑融合改为 `np.where(smooth, delta, out_disp)`；`hold_frames==1` 走布尔 `_held` 快路径（`_hold_any` 维护“hold 全零”不变量）；新增 `_held_mode` 在运行时切换 `hold_frames`/`warmup_frames` 时按 `hold > 0` 重建 `_held`，修复快路径与慢路径状态不同步的隐患；400 组随机属性切换 fuzz（3066 帧）对基线 0 差异；`tests/test_post_opt2.py` 增加运行时属性切换回归。
- `pc/fuse/router.py`：`_lr_fast` 改成单次 `subtract`+原地 `abs`+`less_equal`（`|diff|<=max` 替代两侧比较，NaN/±0/±inf 等价）；800 组特殊值/非连续视图 fuzz 0 差异；`tests/test_router_opt2.py` 2 项。
- `pc/depth/pointcloud.py`：彩色点云、体素降采样、框内点云等路径减少重复拷贝/临时数组（2026-12-30 由子智能体完成，本轮逐项复核）；`../runs/opt_20261225/host_io3/verify_pc2.py`（工作区原始证据，不入库）覆盖 654 个真实/边界用例 + 4730 fuzz 用例，全部 byte-exact；`tests/test_pointcloud_opt2.py` 覆盖。

#### （3）Pi 离线 A/B（同机、交替轮次、2 线程；Mac 离线，待上线复测）

- **Pipeline**（truth_075，5 对，warmup 1，repeats 2，rounds 2，out `runs/ab_20261231/pi_pipe_truth075.json`）：

| 指标 | 基线 `803d0de` | 候选 | 变化 |
|---|---:|---:|---:|
| 逐帧配对 p50 | 137.596 ms | 116.176 ms | -15.57% |
| p95 | 155.610 ms | 124.993 ms | -19.68% |
| FPS | 7.25 | 8.57 | +18.13% |
| 逐帧改善/变慢/不变 | — | 5 / 0 / 0 | Wilcoxon p≈0.04311 |
| 输出/输入指纹 | — | 4/4 逐位一致 | — |

阶段 p50（基线→候选）：rectify 6.561→5.824、sgbm 82.905→69.651、fuse 6.237→5.820、subpixel 18.708→15.933、temporal 6.320→5.132、detect 2.833→2.616、aggregate 9.929→8.114、depth 1.130→0.949。

> **噪声说明**：两轮基线 p50 分别为 157.499/117.693 ms，候选为 118.218/114.134 ms。第一轮基线明显受 Pi 负载/降频漂移影响，连未改动阶段也同步变快；因此 **-15.6% 不能视为稳态真实收益**（稳态约 2–4 ms 量级），需在 Mac 干净环境用同一工具的配对结果作最终判断。

- **Pointcloud**（truth_075，4 对，warmup 1，repeats 2，rounds 2，out `runs/ab_20261231/pi_cloud_truth075.json`）：

| 指标 | 基线 `803d0de` | 候选 | 变化 |
|---|---:|---:|---:|
| 逐帧配对 p50 | 40.446 ms | 39.332 ms | -2.75% |
| p95 | 44.748 ms | 41.315 ms | -7.67% |
| FPS | 24.37 | 25.56 | +4.9% |
| 逐帧改善/变慢/不变 | — | 4 / 0 / 0 | Wilcoxon p≈0.06789 |
| 输出/输入指纹 | — | 4/4 逐位一致 | — |

阶段 p50：`cloud_from_result` 35.478→34.697、`exclude_points_in_boxes` 3.740→3.467、`points_in_bbox` 1.002→1.102 ms。基线轮次 p50 40.443/40.449、候选 38.952/39.712 ms，较 pipeline 稳定；这是小规模 truth_075 配置，真实 5 mm 点云收益仍以 Mac 大场景 A/B 为准。

#### （4）验证

- 聚焦测试：`test_sgbm_opt2`、`test_pointcloud_opt2`、`test_aggregator_opt/opt2/opt3`、`test_post_opt/opt2`、`test_post_fix`、`test_fuse_opt`、`test_router_opt2`、`test_ab_benchmark` 等 184+ 项通过（Pi 上按文档限制 OpenCV/OpenMP 线程）；`test_ab_benchmark` 10 项。
- 全量测试（Pi，2026-12-31）：Host **1059 tests OK（skipped=1，93.96 s）**；Edge unittest **567 tests OK**、pytest **938 passed / 830 subtests**（含 2026-12-31 晚接线图/孔位图与 encoder_watch/GPIO 实测回归 22 项）；`check_docs` **495 refs / 0**；Mac 已上线，待 mac-dsh 复跑。Host 代码/测试未因 Edge 硬件文档变化。
- 等价性证据：真实帧/fuzz 逐位对比见各节；A/B 运行 `check.frames` 4/4 一致。所有候选改动均不改变默认配置输出语义；未引入任何以精度换速度的默认开关。

#### 3.11 2027-01-01 第六轮：`voxel_downsample` 的 uint16 `np.lexsort` 首选档（Mac 配对 A/B 通过）

约束不变：默认 640×480/5 mm 点云（约 197k 输入点 → 约 170k 体素）输出逐位一致、精度/覆盖不降、无配置变更。基线 `c703158`，候选为当前工作树。

用户 2027-01-01 01:18 再次明确：**精度、延迟、速度、单位 CPU 占用必须同向变好，绝对不能牺牲一项换另一项**。

- **实现**（`macos-pc/pc/depth/pointcloud.py::voxel_downsample`）：
  - 三轴 `lo_i/hi_i` 已知且整数宽度 `hi-lo+1` 都 `<=65536` 时，逐轴减最小值后转 `uint16`，用 `np.lexsort((u16[2], u16[1], u16[0]))` 做三键稳定排序。它与旧 int32 打包 + stable argsort 同 `(x,y,z)` 字典序、同键保持输入顺序 → 体素顺序、组内 float32 累加次序都不变。
  - 判相邻组：若 `s0*s1*s2 < 2^31`，把（已排序前的）uint16 键按相同混合进制重拼为 int32，再 `packed[order]` 后一次 `np.not_equal`（约 0.45 ms）；否则用三条已排序 uint16 行 `!=` 后按位 OR（不走 `np.any(axis=0)`，它约 2 ms）。两种都只判相邻组，不改任何数值。
  - 原 int32 打包 / int64 21-bit / int64 lexsort fallback 三档保留（新增分支后必须 `order is None` 才进入旧路径以免覆盖，已有回归锁定）；`tests/test_pointcloud_opt2.py` 补了 65535/65536 键差（键宽 65536/65537）边界、键宽乘积 ≥2^31 的逐轴比较分支，并把 int64 档 fixture 的 z 跨度调到 100000 以继续覆盖。
- **微观对照 / 单位 CPU**（同进程同数组，交替，2 帧×3 次）：`voxel_downsample` `time.perf_counter` 中位 19.72→12.88 ms（约 −35%），`time.process_time` 中位 **19.47→12.81 ms/次（−34.2%）** → 单位 CPU 工作量下降，输出逐位相同；输入 197,457、输出 170,431。单测 `tests.test_pointcloud_opt2` + `tests.test_voxel_equivalence` **40 tests OK**。
- **独立审查与补强**（opencode-go `deepseek-v4.1-flash`，reasoning high，只读）：确认 uint16 阈值、稳定 lexsort 等价性、int32 重拼/逐轴分支、`order is None` 守卫和旧三档回落均正确，结论“实现可合并”；指出宽乘积测试的 8000 个随机点实际全是唯一键、且未测键宽乘积恰为 2^31（测试侧缺口，非阻断）。已补强：加入全同、同 x/y、同 x/z、同 y/z 的重复组并断言输出体素数=唯一键数；新增 65536×32768×2（乘积=2^31）边界并强制三轴极值；注释改称键差。补强后 `test_pointcloud_opt2`+`test_voxel_equivalence` 仍 **40 tests OK**（1.019 s）；提交 `de697e9`。
- **A/B 验收**（Mac，`runs/ab_20270101_voxel/cloud.json`，2027-01-01 01:10:18，模块 `tools.benchmark_pointcloud`，30 对 bench_wall × warmup 2 / repeats 3 / rounds 3 / 2 线程，A/B 交替）：

| 指标 | 基线 `c703158` | 候选 | 变化 |
|---|---:|---:|---:|
| 逐帧配对 p50 | 25.453 ms | 18.719 ms | −6.733 ms（−26.45%） |
| p95 | 26.779 ms | 20.326 ms | −6.454 ms（−24.10%） |
| FPS | 39.30 | 53.40 | +14.10（+35.87%） |
| 逐帧改善/持平/变慢 | — | 30 / 0 / 0 | 配对中位 Δ −6.691 ms，均值 −6.707，Wilcoxon p≈1.73e−6 |
| 输出指纹 | — | 6/6 份逐帧指纹逐位一致 | `check.frames` 一致，A/B 退出码 0 |

- 轮次 p50：基线 `[25.373, 25.562, 25.453]` → 候选 `[18.963, 18.719, 18.408]`。阶段 p50：`cloud` **21.929→15.308 ms（−30.19%）**；`exclude` 3.090→3.027、`bbox` 0.337→0.323（未改，噪声范围内）。
- **不做/否决**：没有改 SGBM、体素大小、stride、max_depth、分辨率或颜色/均值语义；§3.8 的 `voxel_downsample` combo 排序（int64 拼原下标）曾被否，本轮改为 uint16 三键 lexsort，不重开该方案。没有提交 `runs/`/`data/`。
- 全量测试（`de697e9` 审查补测后重跑）：Mac Host `1061 tests / 1 fail / 10 skipped`（42.056 s），唯一 fail 是既有 `test_check_docs` 的 `PATH README.md:145 coop.py`（Mac 无 AGENT_SYNC）；Pi Host `1061 tests OK（skipped=1，74.876 s）`。`check_docs` Mac 520 refs/1、Pi 499 refs/0，均与本次代码无关。

#### 3.12 2027-01-01 第七轮：subpixel 线程局部 scratch 复用（Mac 配对 A/B 通过）

约束不变：默认 640×480 管线输出（视差、置信度、有效 mask、点云）逐位一致，精度/覆盖不降、不新增线程、不改窗口/阈值/输出语义。基线 `5f86e2d`，候选只改 `pc/stereo/subpixel.py` 并新增 5 个回归测试。

- **实现**（`pc/stereo/subpixel.py`）：线程局部 `_Scratch`（按 shape 缓存）新增 `warped`（3h×w float32）、`sad`、`cost1`、`cost2`（h×w float32）。`_three_right_shifts(right_f, d, _out=None)` 默认仍为新分配输出（公开行为/所有权测试不变）；仅 `refine_disparity_subpixel` 在 `d.shape == right_f.shape` 且非空时传入线程局部 `warped` 作为 `cv2.remap` 的 `dst`。有限值快速路径把 `cv2.absdiff` 写入复用 `sad`；第 2、3 张代价图的 `cv2.boxFilter` 分别写入 `cost1`/`cost2`，第 1 张仍新分配（后续 `where` 可能把它作为返回值）。非有限值/形状不同的广播路径不变；返回给调用方的数组均不指向 scratch。
- **等价与回归**：新增 `tests/test_subpixel_scratch_opt.py` 5 tests（spy 验证 remap/boxFilter 的 dst 复用、与冻结参考逐位一致、输出不与输入/scratch 共享，包含 `invalid_is_zero` fast path）。四个 subpixel 测试模块合计 **24 tests OK**（0.389 s）。Mac Host 全量 **1066 tests / 1 fail / 10 skipped**（40.447 s）；唯一失败仍是既有 Mac-only `test_check_docs`（Mac 缺 AGENT_SYNC，同 §3.11），与本轮无关；Pi 全量/check_docs 见根 RESULTS_ARCHIVE §54，本轮未重跑在线 ROS 预览（不外推在线 fps）。
- **独立审查 / 内存代价**（opencode-go `deepseek-v4.1-flash`，reasoning high，只读）：结论“可合并”，未发现可复现 bug 或语义/舍入变化；约 50 组新旧差分探针（含 NaN/inf、left 广播形状、非连续数组、多线程、多窗口）逐位一致。审查指出空 shape 注释不准确并建议补 `finite_images=False` 与 left 广播形状的定向回归；已修正注释并加 2 tests（新测试文件 3→5，子像素 4 模块 22→24 tests），随后重跑 Mac Host 全量 **1066 tests / 1 fail / 10 skipped（40.447 s）**。内存代价如实记录：默认 480×640 每线程新增 4 个缓冲常驻约 7.37 MB（原 scratch 约 3.69 MB → 约 11.06 MB；4 个 shape 缓存最坏约多 29.5 MB/线程）。用户硬约束的精度/延迟/速度/单位 CPU 四项均同向改善；本轮以少量常驻内存去掉每帧分配/触页，不把它说成零代价。
- **同帧微基准 / 单位 CPU**（同一真实 480×640 帧，旧/新交替，5 warmup + 50 次）：wall 中位 **3.060→2.681 ms（−12.39%，32/50 改善）**；`time.process_time` 中位 **7.252→5.778 ms（−20.31%，46/50 改善）** → 延迟与单位 CPU 同向改善，输出 sha256 一致、输入未被改。更早 40 次交替亦见 wall 2.843→2.508 ms、thread CPU 2.759→2.451 ms。
- **官方 A/B 初测**（`--rounds 3`，14:24，`runs/ab_20270101_subpixel/pipeline.json`，30 对 bench_wall × warmup 2 / repeats 3 / 2 线程）：通过，p50 31.854→30.816 ms（−3.26%）、p95 36.648→36.041 ms（−1.66%）、FPS 30.78→31.98（+3.88%）；subpixel 阶段 3.295→2.847 ms（−13.58%）；pair n=30 改善/持平/变慢=17/0/13，中位 Δ−0.527 ms，Wilcoxon p≈0.44（噪声大）；6/6 指纹逐位一致。
- **噪声下的失败记录**（`--rounds 5`，14:25，`pipeline_r5.json`）：**未通过 exit 3**。p50 34.114→33.281 ms（−2.44%）、p95 42.077→46.251 ms（+9.92%）、FPS 29.06→28.29（−2.65%）；rounds p50 从 32–43 ms 大幅漂移，paired 9/0/21、中位 +1.702 ms、Wilcoxon p≈0.0064；subpixel 阶段仍 3.458→2.943 ms（−14.9%）；10/10 指纹逐位一致。同一时刻 Mac load≈6.92、42.71% idle，top 里大量 mdworker_shared（Spotlight）等系统整理任务。此轮判为系统噪声污染，**保留记录不删**。
- **低负载 5 轮复测（14:32:45，`pipeline_r5_rerun.json`，上述同一命令）**：Mac load≈4.0、65% idle 后重跑，**通过 exit 0**：p50 **29.959→29.328 ms（−0.631 ms，−2.11%）**、p95 **31.918→31.453 ms（−0.465 ms，−1.46%）**、FPS **33.54→34.12（+0.58，+1.73%）**；subpixel 阶段 **3.125→2.677 ms（−0.448 ms，−14.35%）**；rounds p50 基线 `[29.600,29.773,30.213,30.137,29.959]` → 候选 `[29.225,29.331,29.120,29.328,29.426]`；paired n=30、samples=450：28 改善 / 0 持平 / 2 变慢，中位 Δ−0.560 ms、均值 −0.475 ms、Wilcoxon p≈3.88e−6；10/10 逐帧指纹逐位一致，input/config/calib 一致。其它阶段未改（噪声内）。
- **不做/否决**：没有改 subpixel 窗口、SGBM、invalid 阈值、valid mask 或输出 dtype；没有把输出缓存成共享数组；没有新增线程/多重处理。本轮仅离线回放验证，在线 ROS/预览未重跑。

#### 3.13 2027-01-01 诊断轮：M2 P/E、OpenCV 线程、Nav2 bond heartbeat 与同输入在线/离线

本轮不修改默认 pipeline 数值。下列计时均为 Mac M2、同一 Host 代码 `5452414` 下的诊断；`runs/` 只作运行时证据，不提交。

- **运行底座**：`.venv` universal2 解释器按 arm64 原生运行（`sysctl.proc_translated=0`），不是 Rosetta；OpenCV 5.1.0 `getBuildInformation` 显示 NEON/FP16/NEON_DOTPROD、GCD、LAPACK/SGEMM using Accelerate；NumPy 2.4.6 的 BLAS/LAPACK 为 Accelerate。无需重建。机器 8 逻辑核=4P+4E；`os.sched_setaffinity` 不存在，`thread_policy_set(THREAD_AFFINITY_POLICY)` 返回 KERN_NOT_SUPPORTED，`powermetrics` 需 root（此处 `sudo -n` 不可用）。因此 P/E 观测改用 `host_processor_info` 的 8 核 tick 采样，并用 ioreg cluster-type 映射（cpu0–3 E、cpu4–7 P）。热路径源码扫描没有发现 multiprocessing。
- **OpenCV 线程数**（`runs/bench_wall` 30 对×3轮；2/1/4 三方 `check.frames` 逐位一致）：`--opencv-threads 2` p50 27.539 / p95 36.547 ms、34.96 FPS；`1` p50 **63.721** / p95 71.219、15.38 FPS；`4` p50 27.440 / p95 38.603、34.85 FPS。`1` 线程慢约 2.3×，照“不牺牲延迟”否决；2 与 4 在噪声内。GCD 版 `cv2.setNumThreads(1)` 才是串行，2/4/8 实际等价，所以文中的“2 线程”只是传参、不是硬线程上限；不重开多 worker 方案。JSON 在 `runs/nav2hb_threads_20270101/t1.json`、`t2.json`、`t4.json`。
- **Nav2 bond heartbeat 源码实验**：Humble 1.1.20 的上游源码（`/tmp/nav2_hb_src`，tag commit `a097086719c88f781aa59788eca29ac6ca5e56db`）在两个 .cpp 中把 heartbeat 0.10 s 硬编码。补丁只在这两个 .cpp 增加 `declare_parameter("bond_heartbeat_period", 1.0)` 并 `setHeartbeatPeriod(get_parameter("bond_heartbeat_period").as_double())`，**不改头文件/类布局**（保留既有 Nav2 server 可执行文件的 ABI）；补丁见 `docs/patches/nav2_bond_heartbeat_1s.patch`，用 CMake 编到 `/tmp/nav2_hb_overlay_{base,cand}`（plain install 会剥掉 LC_RPATH，需给 manager 可执行文件/库用 `install_name_tool -add_rpath` 补 `@loader_path` 路径并 `codesign --force --sign -`，否则 ros2 launch 加载失败）。注意上游 rolling 现在默认是 0.25 s（PR5823），1.0 s 是本轮测试值。为让既有 server 也加载候选 util，测量时曾临时替换 `/Users/chenai/micromamba/envs/ros/lib/libnav2_util_core.dylib`，测完已恢复原文件（sha256 d508513e4afefc56bc5e4f42d5f8e0d0d9c7db537954b3c3dcccd1b86e6c1451；备份 `/tmp/nav2_hb_orig_env_util.dylib`）。
- **1.0 s 实测 A/B**（`runs/nav2hb_base_20270101_1628` vs `runs/nav2hb_cand_20270101_1628`；active 后 5–60 s，110 个采样；同 Pi 流+IMU）：候选两个 lifecycle_manager 和 controller_server 三个节点确认 `bond_heartbeat_period=1.0`，所有节点 active。单核百分比均值：Nav2 servers 31.818→15.358、两个 lifecycle manager 合计 10.44→1.193、`nav2_all+fake_base` 44.459→18.772（−25.69 pp，−57.8%）；整机 all-core busy 62.76→59.68（−3.08 pp≈0.246 核）；pointcloud 336.19→340.27（噪声）。FPS（pointcloud log 同窗口）22.729→23.237（+2.24%）；`stats_after60.json` 的单次快照是 22.959→23.686，不作稳态结论。汇总 `runs/hb_clean_ab_summary.json`。
- **1.0 s 不是无损**：心跳周期从 0.1→1.0 s 使故障发现最坏多约 0.9 s（bond_timeout 仍 4 s），startup 等待（waitUntilFormed）余量也缩小，bond 误断会触发托管节点重置。这是可用性/故障检测延迟的 tradeoff，**不默认启用**，不算已采纳优化；补丁留作用户明确接受时的 opt-in。
- **同输入在线/离线归因**（`runs/nav2hb_sameinput2_20270101_1638` + `runs/nav2hb_online2_20270101_1638`）：全栈稳态时 `pc.receive.record_pairs` 录 30 对（pair_id 1288–1317），同时定时订阅 `/stereo/objects`；其中 22/30 对在在线日志中匹配到（另外 8 个 id 未进入这个 best-effort 日志，无重复；不能据此推断生产 DDS 链路丢包）。同一批 30 对用 `benchmark_pipeline --warmup 0 --repeats 1` 回放。22 对中位：online total **44.544 ms** vs offline **27.927 ms**，配对中位差 **+17.813 ms**；SGBM 29.274 vs 16.313（+12.343），fuse 2.716 vs 1.440（+1.292），subpixel 3.230 vs 2.329（+0.754），rectify 0.876 vs 0.437，temporal 1.659 vs 1.333，aggregate 3.991 vs 3.485。`detect` 受离线/在线调度相位影响，不做对比。配对统计 `runs/nav2hb_sameinput2_20270101_1638/sameinput_compare.json`；离线全 30 对 `offline_benchmark.json` 的 p50 28.085 ms、p95 51.763（含冷启动离群值）。
- **负载证据**：上述 22 对匹配时段内，前后 5 s（10.5 s 窗）的 8 核 busy 均值 67.97%（E 49.8–55.2%，P 74.7–89.4%），紧邻 1.5 s 窗 78.41%（E 66.2–69.6%，P 84.6–92.6%）；同期全栈包括 Nav2、语义、viewer 等。离线回放这批图时没有这些进程竞争。同图同代码仍拉开差距、大部分在 SGBM，说明不是画面内容变了，而是并发负载/线程竞争的慢；尚未用逐进程开关证明具体谁占主因。
- **CPU 占用谜团**：15:12 全栈用 `top` 采 10 次，整机 busy 68.19–79.80%、中位 71.33%，不是 100%；本轮紧窗 78.41% 仍高。历史文档未找到“50–60%”的正式记录（以前只记 node CPU 2.8–3.0 核等）。“现在占用高”确实存在，但本次未复现持续 100%；若 Activity Monitor 显示 100%，可能是瞬时峰值/累计显示，需要那个时刻的进程采样。每 P/E 核温度/频率本次未测（powermetrics 需 root）。
- **未做/限制**：未改默认配置或代码，也未重开 `SGBM_3WAY`、降分辨率、降低 detect 频或任何有损方案；未做 10 分钟 p99 和逐进程关闭的因果分离；`--opencv-threads 1` 虽省线程但延迟翻倍，按标准拒绝。

### 3.14 2027-01-01 17:26 逐进程开关归因：Nav2 与语义按关闭顺序有可测贡献，关完仍剩 10.2 ms

§3.13 的同一输入 17.813 ms 差值曾指向并发负载，但当时没有逐项关掉。本轮不改算法：Mac 全栈（Pi 双摄+IMU、pointcloud_node、Nav2、semantic_slam_node、viewer）一边跑，一边同时写 `/stereo/objects` 的 timings 与 `pc.receive.record_pairs`；每个条件录 2 份各 60 对，等条件结束后逐份离线回放（`benchmark_pipeline --warmup 0 --repeats 1 --opencv-threads 2 --samples`，`OPENCV_OPENCL_RUNTIME=disabled`、`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`），按 pair_id 与在线 `timings_ms.total` 配对。

**受控顺序（反序，最后重启复测）**：full → 只关 viewer → 再关 Nav2 → 再关 semantic → 停止后重启 full。初步的正序（full→关语义→关viewer→关Nav2）`runs/ablation_20270101_1716` 和紧接的 `runs/ablation_verify_full_20270101_1721` 发现 full 基线能从55ms变46ms（n51/n59，delta25.789→14.851ms），所以不作为结论；最终只用 `runs/ablation2_20270101_1724/` 的反序数据与关闭后回切 full。

| 条件 | 匹配对 n | 在线 total 中位 ms | 离线 stage total 中位 ms | 配对差中位 ms | 差值变化（95% CI） |
|---|---:|---:|---:|---:|---:|
| full（关 viewer 前，2×60 对快照） | 69 | 52.022 | 32.262 | 18.968 | — |
| 仅关 viewer | 75 | 48.776 | 31.420 | 17.774 | −0.906（−2.444, +1.144），不显著 |
| 再关 Nav2 | 80 | 44.654 | 31.368 | 13.351 | −4.423（−7.007, −2.651） |
| 再关 semantic | 90 | 41.597 | 31.426 | 10.209 | −3.142（−5.039, −0.915） |
| 重启回切 full（关闭后） | 78 | 49.379 | 30.829 | 18.569 | — |
| full 前后合并（对照） | 147 | 50.483 | 31.400 | 18.680 | bootstrap 95%: 17.492–20.010 |

（表里的 CI 是相邻条件的配对差 bootstrap 95%；viewer 的 CI 含 0，所以不能说它单独有意义。顺序是 viewer → Nav2 → semantic，逐项贡献和互相影响不能脱离顺序外推。full 前后差中位 18.968/18.569 基本回到同一水平。）

`Δ = online − offline` 的分阶段中位（ms；总差值不是各项简单相加，detect 另有调度跳过影响）：
- full（合并）：rectify 0.424、SGBM **11.983**、fuse 1.059、subpixel 1.236、temporal 0.376、detect 0.835、aggregate 0.460、depth 0.067，总 18.680。
- 仅关 viewer：SGBM 11.890，总 17.774；再关 Nav2：SGBM 9.622，总 13.351；再关 semantic：SGBM 7.091，总 10.209。
SGBM 始终最大；关掉三项之后仍有 **+10.2 ms**。

**CPU 与残差**：`top -l1` 全机 busy（user+sys）按1s采样，条件内两个窗口的中位为 full 96.7/85.0%，关 viewer 84.9/82.6%，再关 Nav2 80.6/76.3%，再关 semantic 70.7/72.0%，重启 full 后 87.3/87.3%——单调降且能回升。即使只剩点云节点，全机仍70.7–72.0% busy，说明还有 DSH/WindowServer 等。没有观察到稳定 100%，也没有可核对的“历史50–60%”正式记录。

为排除记录本身：录制窗口的在线 total 中位 52.02，而条件内非录制间隔为48.06（gap 16条）；其它条件约差1–4ms，不能解释10ms。把同一份 `snap_pointcloud_only_1` 用真实 `pointcloud_node --replay-root ... --max-pairs60 --no-images --preview-port0 --opencv-threads2` 回放并用同一 logger 接 `/stereo/objects`：60/60 全收到，online 31.407 vs offline 31.547（−0.45ms），SGBM 17.162 vs17.304。说明节点包装/管线本身等价，10.2ms 只在 live 路径（ZMQ接收、实时节奏、录制、预览/系统后台等）中，尚未再细分。`nice -n20` 对照（31.408/31.345 与31.054/31.127）无效果，排除 nice 优先级。

工具：`/tmp/hb_stage_logger3.py`（1MB 缓冲，QoS depth500，spin_once 0.002s，捕获到全部1247条/74s；v1 spin_once 0.05 只到20Hz、v2 rclpy.spin 卡住，均弃用）；`/tmp/cpu_sampler.py`。数据/分析：`runs/ablation2_20270101_1724/{online_objects.jsonl,cpu_samples.tsv,stack_full1,stack_full2,snap_*,replaynode_objects.log,ablation2_analysis.json}`（runs/未提交）。
下一 priority：`py-spy` 未安装（.venv有pip），准备离线 --native；以及重编 OpenCV TBB/OpenMP 并用 `--reference` 指纹逐位验收。没有改默认代码。

### 3.15 2027-01-01 17:42 默认关闭 Nav2 网页 viewer（用户要求）

用户确认 §3.14 里的 `viewer` 就是 `tools/nav2_viewer.py`（8090 的 Nav2 网页可视化；不是 8080 的实时预览），并要求默认关。

- `tools/start_nav2_demo.sh` 新增 `WITH_VIEWER` 默认 `0`（0/1 校验）；只有 `WITH_VIEWER=1` 才启动 8090 viewer、等待其端口并打印地址。默认只等待 `PREVIEW_PORT`(8080)。`README.md`、`docs/ROS2.md` 和 `tools/nav2_demo_menu.sh` 同步：菜单 4 对未启动的 viewer 不再打开死页面，并提示 `WITH_VIEWER=1` 开启。
- 这是用户要求的默认启动集变化，不改算法、精度、点云或默认延迟。§3.14 的 viewer online−offline 差变化 −0.906 ms（95% CI −2.444,+1.144，含0）不能当作已证明的延迟优化；viewer 的 CPU 贡献也未单独因果量化。
- 测试：新增 `tests/test_start_nav2_demo_viewer_default.py` 4 tests（bash -n；默认0+校验+条件启动；readiness 不要求8090；README/ROS2 文档一致）。Host 全量测试数将在 §57 之后更新；脚本 `bash -n` 通过。

### 3.16 2027-01-01 18:05 OpenCV TBB/OpenMP 重编评估：TBB 更慢，OpenMP4 小幅同向改善但兼容性不足，未采用

§3.14 后按用户要求验证另一条路线：用同一台 Mac、同一 OpenCV 5.1.0 + contrib 源码重编 TBB/OpenMP 后端，全部用同一 30 对 `runs/bench_wall`、`--warmup 2 --repeats 3 --samples` 和 `--reference`/`check` 逐帧指纹验收。当前 pip cv2 是 GCD（Mac 上 `--opencv-threads 1` 会串行；GCD 的 2/4/8 等价，见 §3.13）。没有更换默认 cv2。

**TBB（/tmp/opencv_tbb_install）**：`benchmark_pipeline --opencv-threads2` 对照 (GCD2) p50 **26.946** / p95 **28.021** / FPS **37.59** → TBB2 p50 **39.012** / p95 **40.068** / FPS **25.74**；check 仍逐帧等价。阶段 SGBM 16.020→28.184 ms、rectify .424→.702、subpixel 2.362→2.526。TBB4 p50 26.365 / p95 27.258 / FPS38.09，TBB8 26.477；ABBA 对照时 4线程与 GCD2 基本打平（base 26.960/26.501，TBB4 26.420/26.510），CPU user+sys 9.87/9.83→9.98/9.98 s，没赢。**不采用 TBB。**

**OpenMP（/tmp/opencv_omp_install）**：配置 WITH_OPENMP=ON、WITH_TBB=OFF（同一模块列表/Python3绑定）；最初链接 fbs_filter.cpp.o 报 `_omp_get_max_threads` undefined，加 `-L.../ros/lib -lomp -Wl,-rpath,.../ros/lib` 到 SHARED/MODULE_LINKER_FLAGS 后构建成功。`--opencv-threads2` 下 OMP2 p50 39.067 / p95 40.356 / FPS25.71（和 TBB2 一样退化）。4/8 线程表：

| backend, threads | p50 ms | p95 ms | FPS | 逐帧 check |
|---|---:|---:|---:|---|
| GCD 2（当前默认，参考） | 26.946 | 28.021 | 37.59 | 基准 |
| OpenMP 4 | 26.698 | 27.597 | 37.87 | 一致 |
| OpenMP 8 | 26.815 | 27.953 | 37.59 | 一致 |

**4线程 GCD4 vs OpenMP4，2 个 ABBA session × 8 次运行/侧（n=16）**：

| 运行 | p50 中位（range） | p95 中位 | FPS 中位 | user+sys s 中位（range） |
|---|---:|---:|---:|---:|
| GCD4 | 26.773（26.157–27.125） | 28.039 | 37.67 | 9.890（9.83–9.98） |
| OpenMP4 | 26.597（26.335–26.789） | 27.619 | 37.89 | 9.525（9.50–9.55） |
| 变化 | **−0.66%** | **−1.50%** | +0.58% | **−3.69%** |

全部 16 次运行的 `check` 与基线逐帧等价。720 个相邻配对 wall 样本：改善 413 / 变差 307，差值中位 −0.079 ms、均值 −0.1631 ms（bootstrap 95% CI：中位 −0.1128～−0.0313，均值 −0.2329～−0.102）。方向和 CPU 都同向，但幅度很小。

**兼容性验收未过，因此不替换默认**：把 OpenMP overlay 放到 PYTHONPATH 跑 Host 全量：`Ran 1062 tests in 38.620s`，1 fail（既有 Mac docs 链接）+ **7 errors**（所有均 `AttributeError: module 'cv2' has no attribute 'CALIB_FIX_K3'`，牵连 `test_calib_fixes`、`test_calibration`、`test_run_demo`、`test_synth_calib_views`）。该最小构建少了所装 `opencv-contrib-python` 的 dnn/xphoto/bgsegm 等模块（dir(cv2) 1935 vs 2987 项），不能作为项目 cv2 的 drop-in 替换。默认 .venv 未动；若继续要走完整模块构建 + 全量测试。**结论：TBB 否；OpenMP4 是方向一致的小候选，但暂不采用，不拿 1% 去引入一套缺 API 的 cv2。**

**工具事实（非优化）**：sudo 已验证可用（密码不入库）；Mac `powermetrics --samplers thermal` 只能读 “Current pressure level: Nominal”，cpu_power 有频率/功耗但**无 CPU 温度**（不能宣称测到温度）；`py-spy 0.4.4` 已装进 .venv，但该平台不支持 `--native`，普通 attach 非 root 被拒，root/脚本 pty 下报 ENOTTY 或 EPERM，`DevToolsSecurity -enable` 后仍 EPERM，已恢复 disabled 并删除 askpass 临时文件。故本轮没有 py-spy 栈。 完整模块构建与采用决定见 §3.17。

### 3.17 2027-01-01 18:58 完整 OpenMP OpenCV 4 线程：补回模块后全量通过，16 对 A/B 采用为默认（**20:18 已由 §3.18 撤销默认采用**）

> **2027-01-01 20:18 修正：以下“采用（默认）”已被 §3.18 的在线全帧复测推翻。默认恢复 ROS python3+GCD（2线程）；OpenMP4 仅显式 opt-in。以下为历史离线证据。**

§3.16 的“不采用”只针对丢失 dnn/xphoto 等模块的最小 OpenMP 构建。按用户要求把 OpenCV 5.1.0 的完整模块集重编后，cv2 5.1.0 的 50 个模块和 3086 个属性齐全（CALIB_FIX_K3、dnn、xphoto、bgsegm、ximgproc、aruco、wechat_qrcode 都在，基线 2987 属性）；Parallel framework: OpenMP。构建目录 /tmp/opencv_omp_full_20270101/build，安装前缀 /tmp/opencv_omp_full_20270101/install。dnn 编译曾选到 conda 的 protobuf 头文件，删去重复的 -isystem 后通过。

**全量**：PYTHONPATH=<OMP安装>/lib/python3.11/site-packages .venv/bin/python -m unittest discover -s tests -t . → **Ran 1070 tests in 38.925 s，failures=1，skipped=10**；唯一 fail 是既有 Mac-only test_check_docs（README.md:146 coop.py），§3.16 的 7 个 CALIB_FIX_K3 error 全消失。

**加入本轮默认值回归后的全量**：Mac OMP 路径 **Ran 1071 tests in 37.841 s，failures=1，skipped=10**；GCD 回退 **Ran 1071 tests in 38.248 s，failures=1，skipped=10**。两路的唯一 fail 都是既有 Mac-only 文档链接，无新增失败。

**线程扫描**（runs/omp_full_scan_20270101/，30 对、warmup2、repeats3、OPENCV_OPENCL_RUNTIME=disabled，CPU=user+sys）：

| OpenCV 后端 | 线程 | p50 ms | p95 ms | FPS | CPU s | 逐帧参考 |
|---|---:|---:|---:|---:|---:|---|
| GCD | 2（实际不限） | 26.551 | 27.883 | 37.74 | 9.92 | 基线 |
| OpenMP | 2 | 38.680 | 40.368 | 25.90 | 9.03 | 30/30 同 |
| OpenMP | 3 | 37.534 | 38.703 | 26.80 | 9.33 | 30/30 同 |
| OpenMP | 4 | **26.161** | **27.423** | **38.16** | 9.53 | 30/30 同 |
| OpenMP | 6 | 26.559 | 28.023 | 37.52 | 9.80 | 30/30 同 |
| OpenMP | 8 | 26.948 | 28.127 | 37.72 | 9.93 | 30/30 同 |

OMP 构建下 setNumThreads(2/3/4/6/8) 的 getNumThreads() 确实分别为 2/3/4/6/8（GCD 下只有 1 与 >1 的区别）；2/3 线程明显慢，6/8 无优势，只有 4 可用。

**16 对确认**（runs/omp_full_confirm_20270101/，GCD2 vs OMP4，每侧 16 次、每次 90 个计时帧，交替顺序 A B B A B A A B B A A B B A A B；16/16 OMP comparison.match=True）：
- 每次 p50 中位 26.494→26.459 ms（−0.13%，11/16 更好）；p95 27.774→27.474 ms（−1.08%，16/16 更好）；每次 mean 中位 26.383→26.262 ms（−0.46%，12/16）；mean-of-means 26.441→26.286 ms（−0.59%）；FPS 中位 37.90→38.08。
- CPU user+sys 中位 **9.86→9.58 s（−2.84%，16/16 更好；GCD 9.82–10.04，OMP 9.54–9.62）**。
- 1440 个逐帧配对 wall 样本：中位差 −0.0869 ms、均值 −0.1547 ms，849 好 / 591 差；block bootstrap 95% CI：中位 [−0.1448, −0.0237]、均值 [−0.261, −0.052]，均不含 0。p50 的 run 级中位收益只有 0.13%，不能夸大，但方向、p95、CPU 和配对显著性是同向的。
- 8 次阶段中位（初步确认批）：rectify 0.416→0.408、SGBM 15.968→16.091、fuse 1.453→1.459、subpixel 2.357→2.262、temporal 1.248→1.249、detect 0.870→0.794、aggregate 3.484→3.502、depth 0.302→0.310、total 26.547→26.410 ms。SGBM 略涨，收益主要来自 subpixel/detect/总开销。

**温度/热状态**：temppromax --die --high 无 sudo 正常；负载前 47.3°C，300 帧连续（OMP4，repeats10，p50 26.637/p95 27.769 ms，逐位同）期间 54.1→58.2→**60.3°C 峰值**→52.2→…→45.1°C；pmset -g therm 没有 thermal/performance warning。60.3°C 未触发降频报警。

**曾采用（默认，可回退；已于 §3.18 撤销）**：完整构建 88 MB 移到 /Users/chenai/stereo/releases/opencv_omp_5.1.0_20270101（不是 /tmp），172 个文件的旧 /tmp/.../lib rpath 改为新前缀并 codesign --force --sign -；新路径 import 验证 OpenMP、全模块、4 线程。tools/start_nav2_demo.sh 现在：默认 PYTHON 用仓库 .venv/bin/python（若存在）；若 ../releases/opencv_omp_5.1.0_20270101/.../site-packages 存在则把它前置到 PYTHONPATH；OPENCV_THREADS 默认 4 并传给 pointcloud_node；不存在则自动退回 GCD 构建（不安装 .pth、不改全局 venv，其他命令/多路 pc.receive.live 不受影响，后者仍保持自己的线程默认）。pc/ros2/pointcloud_node.py 默认 --opencv-threads 由 2 改 4（GCD 下 2/4 等价），tests/test_ros_shared_preview.py、tests/test_start_nav2_demo_viewer_default.py 增回归；README / docs/ROS2.md 已说明。可用 OPENCV_OMP_SITE / OPENCV_THREADS 覆盖。本轮为离线全量+16对+热验证，还没有重新跑完整在线 ROS 栈的 OMP vs GCD A/B；如在线出现回退应把 OPENCV_THREADS/OpenMP 路径切回。

### 3.18 2027-01-01 20:18 在线全帧推翻 OpenMP4 默认：恢复 ROS python3 + GCD；OpenMP 仅显式 opt-in

**先修 §3.17 引入的在线启动回归。** §3.17 把默认 `PYTHON` 改为仓库 `.venv/bin/python`（3.11，无 rclpy），并把 py3.11 的 OpenMP site 前置到 `PYTHONPATH`，但在线 ROS 栈是 Python 3.14。第一次在线臂 `runs/online_viewer_off_20270101_1947_INVALID_py311_path` 中 pointcloud 报 `ImportError numpy._core... compiled for cpython-311 vs cpython-314`，logger 报 `ModuleNotFoundError rclpy._rclpy_pybind11`。所以上一轮的“默认”没有在线验证过且起不来。为做有效 A/B，另建 ROS 3.14 的完整 OpenMP cv2（`/Users/chenai/stereo/releases/opencv_omp_5.1.0_20270101_py314`，attrs 3086，含 CALIB_FIX_K3/dnn/xphoto/bgsegm，threads 4）。默认已恢复 `PYTHON=python3`（ROS 3.14）、`OPENCV_THREADS=2`、不前置 OpenMP；只有显式 `OPENCV_OMP_SITE=.../opencv_omp_5.1.0_20270101_py314/lib/python3.14/site-packages` 才加载（不存在的显式路径报错退出）。`pointcloud_node --opencv-threads` 默认也回 2。3.11 与 3.14 两份 release 都保留。

**四臂在线 A/B：viewer 关（默认）、semantic+IMU 开、单条 pointcloud_node、同 4 线程、同 drain_latest。** `OPENCV_THREADS=4` 对 GCD 与 OMP 都固定；同一 60 s 窗口前 10 s 预热，记录全部 `/stereo/objects` per-frame `timings_ms.total`（不是 1 Hz `/stats` 抽样）。顺序 gcd1→omp1→omp2→gcd2；数据在 `runs/online_omp_20270101_1955/`，汇总 `authoritative_allframe_summary.json`。

| 臂 | n（全帧） | p50 ms | p95 ms | p99 ms | mean ms | fps |
|---|---:|---:|---:|---:|---:|---:|
| gcd1 | 1514 | 37.163 | 41.331 | 46.332 | 37.464 | 25.234 |
| omp1 | 1486 | 37.721 | 42.852 | 50.163 | 38.160 | 24.766 |
| omp2 | 1481 | 37.793 | 42.489 | 49.783 | 38.177 | 24.684 |
| gcd2 | 1479 | 37.715 | 43.135 | 49.906 | 38.267 | 24.650 |
| **GCD 合计** | **2993** | **37.440** | **42.298** | **48.342** | **37.861** | **24.942** |
| **OMP 合计** | **2967** | **37.752** | **42.595** | **50.087** | **38.168** | **24.725** |

OMP−GCD：p50 **+0.312 ms**（逐帧 bootstrap 95% CI 0.194–0.427）、mean **+0.308 ms**（0.168–0.444）、p95 +0.297（−0.249–0.917；CI 含 0，不能说改善）。逐帧 bootstrap 未按时间块校正，仅作描述；四臂中三个 OMP 都在 p50/p95 不优于 GCD。去前 100 帧仍为 gcd1 37.16、omp1 37.72、omp2 37.79、gcd2 37.70 ms；首 1470 帧等量对齐：GCD 37.433/42.344 vs OMP 37.750/42.616 ms。信号稳定，OMP 4 线程在线不满足 no-tradeoff 标准。

**为什么早先会得到相反结论**：只取上节 1 Hz `/stats` 的 60 个样本，得到 gcd p50 39.496 vs omp 37.560、p95 44.805 vs 41.174 的“改善”，但同一 pair_id 上 `stats.total_ms` 与 `objects.timings_ms.total` 完全相等（60/60，max|Δ|=0）。也就是说不是两种量测，而是 60/1479–1514 帧（约 4%）的按秒取样有偏；全帧才是可靠分布。**基于 1 Hz 样本的 OMP 改善结论作废，不进入结论。** 后续在线延迟对比一律使用 all-frame `/stereo/objects`。

**live 路径的采样证据**（OMP 运行 30 s + `/usr/bin/sample` 5 s@1 ms，2626 样本/线程，`runs/online_omp_20270101_1955/diag/sample_pointcloud.txt`）：主线程 2621/2626 在 rclpy wait；stereo-receive 线程 1675/2626 在 pipeline.process，1547 在 StereoMatcher.compute（1433 SGBMImpl，1406 parallel_for）。全栈栈顶包括 `__psynch_cvwait` 40373、`kevent` 7868、SGBM3Way 2707、poll 2632、__recvmsg 2626、semaphore_wait 2626、`_platform_memmove` 652、`imdecode` 79、decode_mcu 41；__recvmsg 属 CycloneDDS 线程，无 json/write/fsync 样本，没有证据把 recv/copy/frombuffer/写盘当阻塞主因。

**dtype 与 GC**：`diag2`（OMP 30 s，1066 次 process，2132 次 decode）的 3198 条事件显示所有 decode→process 数组都是 uint8、(480,640,3)、C_CONTIGUOUS=True、OWNDATA=True、WRITEABLE=True、strides=(1920,3,1)、base=None，入口到 process 无变化；`gc_events.jsonl` 0 字节（0 次 gen2，hook 已先 smoke 验证）。`--save-every 0` 对照（`runs/save_every_ab_20270101_2010/`，pc.receive.live 单 worker，500 对/臂）：s30→s0→s0b→s30b 的 p50 为 28.041/30.974/30.984/31.180，p95 39.848/33.742/33.995/35.705，CPU 226.5/236.1/238.1/240.7%，没有一致收益；也支持写盘不是 10 ms 缺口的主因。

**决定**：撤销 OpenMP4 默认（`§3.17` 的采用段被本节推翻）；默认继续用已被在线验证的 ROS python3+GCD，线程默认回 2。保留 3.14 OpenMP 构建和显式 `OPENCV_OMP_SITE` / `OPENCV_THREADS` opt-in。没有改算法/精度；本轮没有找到可安全改的 live 边界，10.2 ms 残差仍存在，但不猜原因是哪一项（sample/dtype/GC/save-every 都未支持 recv/copy/write 主因）。


**回归与默认路径实测**：改动后 `tests.test_start_nav2_demo_viewer_default` + `tests.test_ros_shared_preview` 17 tests OK；Mac Host 全量 1071 tests，1 fail（仅既有 Mac-only check_docs 链接 `README.md:148 coop.py`，Mac 无 AGENT_SYNC）、10 skipped，38.844 s。实际不传 `PYTHON`/`OPENCV_*` 运行 `./tools/start_nav2_demo.sh`（`WITH_SEMANTIC=1 WITH_IMU=1`，`runs/online_default_smoke_20270101_2020`）：日志 `[start] OpenCV: 默认 GCD 构建, threads=2`；12 s 后两处 Managed nodes are active，`/stats.json` pair_id 52265、fps 25.54、total_ms 35.65 ms、objects 5，说明默认在线启动已恢复。随后已停止所有服务，5555/5556/5561/8080/8090 无监听。没有改默认算法。

### 3.19 2027-01-01 20:54 preview-worker 开关隔离、powermetrics 与 /usr/bin/sample 运行态符号（§61）

**线程模型核对**（直接读 pc/ros2/pointcloud_node.py / pc/receive/preview.py）：main 是 rclpy.spin_once；stereo-ros-publish 是 ros_loop；stereo-receive 是 loop→pipeline.process；仅当 PREVIEW_PORT 非 0 时创建 PreviewWorker（线程名 preview-worker，queue 深度 1；即使没有浏览器也做 composite→server.update）和 preview-http ThreadingHTTPServer。不存在 cloud-worker 或 overlay-saver：cloud_from_result/exclude/pack 在 ros_loop 的 publish() 内联；--save-every/overlay 只在 pc.receive.live。因此本轮唯一隔离的节点内线程开关是 PREVIEW_PORT=8080↔0，其余（语义、IMU、Nav2、viewer 保持开/关）不变。

**balanced 8-arm 全帧对比**：default GCD 2线程、WITH_SEMANTIC=1、WITH_IMU=1、WITH_VIEWER=0，每臂 warm 10 s 后取 45 s，/stereo/objects 全帧配对；顺序 ON/OFF/OFF/ON 后接反向 OFF/ON/ON/OFF。数据：`runs/preview_worker_ab_20270101_2034/` 的 `latency_summary_8arms.json` / `powermetrics_summary.json`。

| 顺序臂 | n | p50 ms | p95 ms | p99 ms | mean ms | 处理 FPS |
|---|---:|---:|---:|---:|---:|---:|
| on1b (ON) | 942 | 39.359 | 58.073 | 77.802 | 42.760 | 20.930 |
| off1 (OFF) | 1088 | 38.558 | 42.440 | 47.340 | 38.891 | 24.174 |
| off2 (OFF) | 1021 | 40.286 | 46.501 | 57.562 | 41.140 | 22.687 |
| on2 (ON) | 770 | 45.990 | 87.260 | 200.131 | 54.910 | 17.109 |
| off3 (OFF) | 1042 | 39.653 | 46.919 | 62.538 | 40.748 | 23.151 |
| on3 (ON) | 1102 | 37.264 | 48.619 | 61.125 | 38.508 | 24.486 |
| on4 (ON) | 1113 | 37.169 | 45.947 | 55.220 | 38.015 | 24.731 |
| off4 (OFF) | 1209 | 34.445 | 38.718 | 45.810 | 34.978 | 26.858 |

原始 ON 组 p50 均值 **39.945** vs OFF **38.236 ms**（FPS 21.814 vs 24.218），但存在明显时间趋势（on2 45.99 后逐渐降到 off4 34.45）。用 8 臂点做 y~截距+isOn+顺序（线性时间项）回归并做 70 种 isOn 标签的精确置换：p50 **+1.710 ms (se2.309, p=.657)**、p95 +16.330 (p=.171)、p99 +45.257 (p=.314)、mean +4.609 (p=.457)、FPS **−2.404 (p=.343)**。**调整时间后延迟/吞吐差均不显著，不能把 preview 当主因。** 最慢 OFF 的 p50 34.445 ms 仍比离线同帧回放 28.948 ms 高，说明关 preview 也不会回到离线 29 ms。

**powermetrics（频率/P-E/QoS）**：`sudo /usr/bin/powermetrics --samplers cpu_power,tasks --show-all -i 1000 -n 47 -o <arm>/powermetrics_cpu_qos.txt`；每臂取测窗内42–44个样本的中位。单用 `--show-cpu-qos` 不输出 QoS 列（另一次还 rc -6，只录了3样本，弃用），`--show-all` 才带 per-task QoS；它本身有开销，8臂同样承担。OS 26C91 / M2（Mac14,3）。

| 臂 | E 频 MHz | P 频 MHz | E active% | P active% | CPU Power mW | pointcloud CPU ms/s |
|---|---:|---:|---:|---:|---:|---:|
| on1b | 2116 | 3225 | 82.70 | 99.99 | 16452 | 3344.32 |
| off1 | 2043 | 3248 | 75.98 | 100 | 14841 | 2864.84 |
| off2 | 2053 | 3247 | 76.72 | 100 | 14659 | 2813.68 |
| on2 | 2256 | 3221 | 92.10 | 100 | 15363.5 | 3146.49 |
| off3 | 2068 | 3241 | 80.33 | 100 | 14879 | 2864.24 |
| on3 | 2017 | 3244 | 82.15 | 100 | 16924 | 3452.50 |
| on4 | 1967 | 3242 | 79.445 | 100 | 16902 | 3506.08 |
| off4 | 1880 | 3277 | 79.89 | 100 | 15432 | 2800.18 |

点云进程 CPU ms/s 的 ON−OFF 去趋势估计 **+526.6 ms/s（+0.53 core，se85.3，t6.17，perm p=.014）**，4 个 ON 臂中位 CPU 3146–3506 ms/s，均高于 4 个 OFF 臂 2800–2865 ms/s。整机 CPU power +1457.6 mW (p=.057，方向一致但未过.05)，E active residency +5.87pp (p=.229)、E 频 +78 MHz (p=.400) 不显著。结论：preview-worker 确实多花约半核 CPU，可能带高功率；用它来解释延迟未获支持。

**QoS 列**（每个点云样本）：`QoS (L/T)` = **-1/-1**；`QOS (ms/s)` 列空白；CPU 全部记在 **Default** 桶（数值等于 CPU ms/s），Disabled/Maint/BG/Util/U-Init/U-Intr 全 0.00。ON 与 OFF、online 全部相同，没有 QoS 分类差异。`%PCPU` 中位均值：ON 74.21% vs OFF75.20%（其 CPU 花在 P 核的占比），但 `PCPU ms/s` ON2490.2 vs OFF2136.1。离线对照：`runs/offline_pm61_20270101_2054/`，同一快照 `snap_full_1` 60对×repeats12（720帧）在 `benchmark_pipeline --warmup0 --opencv-threads2` 下 p50 28.948/p95 35.479；取 t0+4.5..24.5 s 的20个稳定样本：E 频1532、P 频3291、E active68.12%、P active99.99%、CPU power15317.5 mW；基准 PID 63936 CPU2586.65 ms/s、PCPU2424.32 ms/s、%PCPU93.6%、同样 Default QoS 全量。离线比在线用更少 E 核、更多 P 核占比；两者工作负载不同，仅作量级参考，不能把整机 power 当同任务差值。

**/usr/bin/sample 5s@1ms 等待栈（符号已解析）**：对 preview ON（PID62182，`runs/preview_worker_ab_20270101_2034/sample_on/sample.txt`）和 OFF（PID63105，`runs/preview_worker_ab_20270101_2034/sample_off/sample.txt`）各抓一次。按 thread 的叶栈（leaf top-of-stack）计数，合并同一 Thread_487639 的 DispatchQueue 与 stereo-receive 两段（on2540、off1577条叶样本；采集计数不同，看比例）。

| stereo-receive 叶栈 | ON | OFF |
|---|---:|---:|
| SGBM3WayMainLoop+calcPixelCostBT+getRawMatchingCost | 672+258+188 = 1118 (44.0%) | 410+172+117 = 699 (44.3%) |
| __psynch_cvwait（取 GIL 等 condvar；take_gil） | 166 (6.5%) | 45 (2.9%) |
| __ulock_wait（libdispatch 的 _dispatch_apply_once_wait 等） | 116 (4.6%) | 131 (8.3%) |
| pthread_mutex_lock/unlock 直接叶 | 2 (0.08%) | 2 (0.13%) |
| madvise（malloc 归还） | 44 (1.7%) | 35 (2.2%) |
| malloc 系叶（如 Pymalloc/small/medium） | 10 (0.4%) | 3 (0.2%) |
| _platform_memmove | 28 | 24 |
| __kmp*（OpenMP） | 0 | 0 |

`main` 线程 2532/2540 叶栈是 `__psynch_cvwait`（rclpy executors 空闲等待），不是管线。sample 没有把任何热点指到 `recvmsg`、`frombuffer` 或写盘；`stereo-receive` 的等待比例只有上述几条，主体仍是 SGBM。旧 OMP4 diag 的 stereo-receive `__kmp_join_barrier` 540/2626 (20.6%) 在默认 GCD 样本的该类线程为 0（`libomp.dylib` 虽映射，但未见 __kmp 叶）。`preview-worker`（仅 ON 有这个线程）样本2539，含 `__psynch_cvwait`576、`_platform_memmove`243、aradixsort239、fasttake122，是实打实的计算线程。

**结论**：preview-worker 不是 10–18ms 在线/离线差额的主要解释；关掉它只把 CPU 降约0.53核，延迟因漂移无法判定。下一步若改，要对 preview 的重复 composite 做逐项成本回归（需用户决定是否接受默认关预览这个功能取舍）；该轮只有测量，不改默认、不改算法。

### 3.20 2027-01-01 21:35 线程 QoS 实验（全部无益）与 total_ms 计入口径（§62）

§3.19 把剩余 live/离线差额指向调度/系统后台，且 powermetrics 把点云 CPU 全记在 Default 桶。按用户 m05349 的 Stan Math 线索，本轮先做不改算法的 QoS 实验，再核对 `total_ms` 定义。

**实现（opt-in，默认完全不变）**：新增 `pc/ros2/qos.py`（ctypes 调 `/usr/lib/libSystem.B.dylib` 的 `pthread_get_qos_class_np` / `pthread_set_qos_class_self_np`）；`pointcloud_node` 新增 `--qos-class`（主线程）和 `--qos-receive-class`（`stereo-receive` 线程），默认 `inherit` 不调用；`start_nav2_demo.sh` 接受 `POINTCLOUD_QOS_CLASS` / `POINTCLOUD_RECEIVE_QOS_CLASS` 并传给节点，默认也是 inherit。`tests/test_qos_scheduler.py` 6 tests OK（映射、真实自调用的子进程验证、CLI/脚本接线）；默认 `inherit` 不改已有行为；新增 6 tests，Mac 全量 1071→1077（见下）。

**thread class 实测**：本机经 tools.bash→`nice -n20 caffeinate -dimsu`→python 启动时，主线程原本已是 `user-interactive(0x21)`；用户建议的 `USER_INITIATED(0x19)` 对主线程是降级。新建 Python 线程是 `default(0x15)`，即使主线程已设 0x19 也仍是 0x15（macOS pthread 不继承）。因此还测试了真正跑 `pipeline.process` 的 `stereo-receive` 线程：日志确认它从 0x15→0x19 才真正改到 SGBM 所在线程。

另查 OpenCV 5.1 源码 `modules/core/src/parallel.cpp:609`：GCD 分支显式 `dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0)` 后 `dispatch_apply_f(...)`，用的是 default-qos 全局队列；改调用线程（主线程或 stereo-receive）的 class 并不会改这个队列的 class。这解释了下面为什么没有收益。

**在线全帧 A/B（同一台 Mac、同一 Pi 流；semantic+IMU 开、viewer 关、preview 8080 开、GCD 2 线程；每臂 active 后暖 10 s、量 45 s，全部 `/stereo/objects` 的 `timings_ms.total`）**。8 臂镜像顺序 b1→m1→r1→x1→x2→r2→m2→b2（b=inherit/inherit；m=main user-initiated；r=receive user-initiated；x=both user-initiated）。

| 条件 | 全帧 n | p50 ms | p95 ms | p99 ms | mean ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| 基线 inherit/inherit | 2269 | 37.464 | 40.201 | 43.169 | 37.522 | 25.21 |
| main→user-initiated | 2260 | 37.663 | 40.259 | 43.606 | 37.686 | 25.11 |
| receive→user-initiated | 2257 | 37.666 | 40.481 | 42.610 | 37.718 | 25.07 |
| both→user-initiated | 2253 | 37.721 | 40.511 | 44.704 | 37.796 | 25.03 |

每臂 n=1122–1139，单臂 p50 37.387–37.808 ms；基线两臂 b1=37.546、b2=37.387 自带 0.159 ms 漂移，所有候选的条件 p50/mean 都高于基线（更慢），没有一项改善。对帧做 3000 次 bootstrap 的条件差（vs 合并基线）：main p50 +0.200（95% CI 0.069–0.358）、mean +0.164（0.059–0.278）、p95 +0.058（−0.288–0.378）；receive p50 +0.202（0.093–0.337）、mean +0.196（0.089–0.297）、p95 +0.280（−0.053–0.527）；both p50 +0.257（0.128–0.384）、mean +0.274（0.160–0.383）、p95 +0.310（0.010–0.539）、p99 +1.535（−0.696–4.518）。均为毫秒级小量且方向不是变快，不能声称收益。

**P-core 利用率（powermetrics，窗口内每臂 44–45 个样本）**：P bus 为 CPU4–7 active residency 的均值，%PCPU 是点云任务在 P-core 上的 CPU 占比。

| 条件 | P-core active 均% | E-core active 均% | P freq MHz | 点云 %PCPU | 点云 CPU ms/s | CPU power mW |
|---|---:|---:|---:|---:|---:|---:|
| 基线 | 80.15 | 41.86 | 3241.7 | 78.40 | 3572 | 16724 |
| main→user-initiated | 80.02 | 39.94 | 3242.8 | 78.47 | 3563 | 16702 |
| receive→user-initiated | 79.89 | 38.86 | 3243.3 | 78.39 | 3559 | 16680 |
| both→user-initiated | 80.14 | 39.33 | 3242.4 | 78.49 | 3556 | 16681 |

P-core active、P 频和点云 %PCPU 均无变化（差 <0.3 pp / <2 MHz），P-cluster active residency 各条件都99.99%左右，CPU 功率也没降。QoS 这条路线（用户建议的主线程，及真正 compute 线程/double）均无性能收益；也不改默认。结论：在本固定 GCD 2 线程/同样算法下，不再指望只改 pthread QoS 获得 CPU 侧改善；要继续 CPU 侧只能改 OpenCV GCD 队列/别的工作分配（例如自编 OpenCV queue）或改算法，本轮没有做。

**`total_ms` 口径核对**：`pc/pipeline.py:193-302` 的 `process()` 在 `_validate_pair()` **之后**才为各阶段做 `time.perf_counter()` 计时（rectify→sgbm→fuse→subpixel→temporal→detect→aggregate→depth；可选 rotate/motion 等也有），第299行 `timings['total'] = sum(v for k,v in timings.items() if k != 'total')`，随后才构造 `FrameResult`。`pointcloud_node` 的 `/stereo/objects` 直接发 `result.timings_ms`，`/stats` 的 `total_ms` 取同一个 `result.timings_ms['total']`。所以它是“被计时的各阶段 wall-clock 之和（以毫秒计）”，不是从 process 入口到返回的外墙：不含 `_validate_pair`，不含段间未计时的判断/深拷贝等小开销，**不含等帧**，更不含 ZMQ 收包/解码、队列等待、preview 合成/JPEG、`/stereo/objects` 打包/发布。`/stats` 的 `fps` 用每帧完成后 `time.monotonic()` 的时间差（含等待，因此可反推吞吐）；`age_ms` 从 `recv_ns`（Host 收到并解码完成）起算，也不是相机曝光到出结果的端到端。

**验证**：`tests/test_qos_scheduler.py` 6 tests OK；`bash -n tools/start_nav2_demo.sh` OK；Mac Host 全量 **1077 tests in 37.980 s**，唯一失败仍是既有的 Mac-only `tests.test_check_docs`（`README.md:149 coop.py`，缺 `AGENT_SYNC` 链接），10 skipped；Pi Host 全量 **1077 tests OK（skipped=2，74.716 s）**。

数据：`runs/qos_ab_20270101_2118/{arm_metrics.json,latency_bootstrap.json,powermetrics_parsed.json,powermetrics_summary.json,*/powermetrics_cpu_qos.txt,*/objects.jsonl,*/pointcloud.log}`（runs 未提交）；`arm_metrics.json` 有每臂指标。主线程/接收线程的 [qos] 变更行在各 `pointcloud.log`。没有改算法、没有改默认 QoS flags。

### 3.21 2027-01-01 22:10 时间线拆解（14.6 ms 修正）与 GCD SGBM 黄金参考（§63）

本轮按 GPU 基线清单完成 Step 1–3（[docs/gpu_baseline.md](gpu_baseline.md) 是完整清单与判据）：新增 opt-in 时间线（默认关，不改算法/默认管线），并冻结 GCD SGBM golden。**没有写 GPU/Metal 内核**。

**14.6 ms 的出处**：它是 52.022（§3.14 full-before，n=69；15:12 stats p50 52.00）− 37.464（§3.20 base，n=2269） = 14.558 ms。两个数都是 timings_ms.total 的 p50（pipeline.process 内已计时阶段之和），不是端到端，且来自不同轮/条件（§3.14 full 开着 viewer，§3.20 viewer 关、semantic+IMU 开、GCD2）。14.6 不能当作 GPU benefit 的过程外基数。

**同窗实测**（2027-01-01 22:09–22:10，60.0086 s，warm 10 s，n=1649 帧，pair_id 9289–11088；WITH_SEMANTIC=1、WITH_IMU=1、WITH_VIEWER=0、PREVIEW_PORT=8080、ROS Python 3.14.10 + OpenCV 5.0.0 GCD、OPENCV_THREADS=2、QoS inherit）：hard E2E（poll_done→process_end）p50 **35.144** / p95 **40.910** ms；process_timed p50 **33.765** / p95 39.249；**outside_total p50 1.334 / p95 1.947 ms**（mean 1.408）。主路径线程均为 stereo-receive：receive_select（poll 后含 drain_latest/装配）0.1462/0.3607、decode 1.0684/1.5573、queue_wait 0.0192/0.0330、process_wall 33.8343/39.3746（process_other 0.0418/0.1901）；unclassified=0。preview-worker total p50 17.432/p95 21.958、stereo-ros-publish p50 6.664/p95 11.198，均为异步/独立线程，**不计入** hard E2E。本轮 process_timed 33.765 比 §3.20 的 37.464 低 3.699 ms，但没改管线，属跨轮负载/条件差，不能当收益。

**golden**：docs/golden/bench_wall_gcd_30.json + bench_wall_gcd_30_sgbm.npz（runs/bench_wall 前 30 对，pairs sha 4e700d…，arrays sha 9d4e88…）；实际 live Python 3.14.10 / OpenCV 5.0.0（build_info sha 28b29b…，threads2，OpenCL off），host commit a98569f，timing_omitted=true。重点：.venv 是 3.11/OpenCV 5.1.0，最初 manifest 版本不对；已用 live 解释器重生成，两份数组逐位相同。用 benchmark_pipeline --reference 复验 30/30 逐帧等价（comparison.match=true）。critical regions 已冻结：full_valid=sgbm_valid；near_mid=fused_valid & finite depth∈[0.3,3.0] m；四个精度维度/阈值待首轮 GPU 后按 SGBM 自噪声校准。

**实现/验证**：pc/ros2/timeline.py TimelineRecorder（内存收集、close 原子写）；--timeline-out / POINTCLOUD_TIMELINE_OUT 默认空时零额外工作；tools/analyze_timeline.py；tools/golden_reference.py。首次试跑因 stop_nav2_demo.sh 固定 sleep1 后 SIGKILL 没等 TimelineRecorder.close（无 timeline.json）；已将 TERM→KILL 宽限改为 STOP_TERM_GRACE_S（默认5 s），短跑确认默认 stop 可以刷出完整 timeline。数据（runs 未提交）：runs/timeline63_20270101_220855/ 与 timeline_window_summary.json。全量/文档检查见根 §63。

## 4. 延迟分项与性能瓶颈

### 4.1 离线阶段 p50（Mac，30 对，2 线程）

> 第五轮（2026-12-31）新增的 Pi A/B 与逐帧配对证据见 §3.10；Mac 离线，Mac 上同类 A/B 待上线补跑。

| 阶段 | `d187208` → `f97f5f8` (ms) | 2026-12-19 当前代码（Mac 有后台负载）(ms) |
|---|---:|---:|
| rectify | 0.40 → 0.40 | 0.52 |
| sgbm | 16.45 → 15.88 | 18.68 |
| fuse | 1.48 → 1.50 | 1.68 |
| subpixel | 3.90 → 3.04 | 3.36 |
| temporal | 2.08 → 1.80 | 1.76 |
| detect | 0.87 → 0.87 | 0.92 |
| aggregate | 5.16 → 3.81 | 4.25 |
| depth | 0.29 → 0.29 | 0.33 |
| process total p50 | 31.08 → 27.79 | 32.02 |

SGBM 仍是单项最大（约 55–58%）；第二轮 3.29 ms 的下降主要来自 aggregate -1.35、subpixel -0.86、SGBM 包装 -0.57、temporal -0.28。SGBM 核心算法、采集/JPEG/ZMQ/解码、相机曝光未改。

### 4.2 预览节点诊断（Mac，Pi 在线 30 fps）

- Pi `pi.service`：30.0 fps、skew 中位约 0.02–0.06 ms；网络/ZMQ 不是吞吐瓶颈。
- 旧点云节点（同步预览、始终打包/发布点云）：`/stats.json` fps 约 20.25–20.81，`processed_pairs` 远小于 `pair_id`，`/stream` 采样约 20.8 fps；典型 cycle ~48 ms = pipeline ~39–41 ms + 预览/编码 ~5–10 ms。
- 仅改异步预览后（仍全量发布）：fps 20.81，total 48.34 ms，age 48.56 ms，preview 4.68 ms；异步预览本身把预览移出关键路径，但 pipeline 与点云发布争用 CPU，fps 受更底层限制。
- 关闭 ROS 发布（`--publish-hz 0.01`，preview 开启）诊断：fps **26.30**、total **34.36 ms**、preview 2.63 ms、node CPU 约 235%。
- 关闭其他 Nav2/viewer 订阅者、仅 node 预览：约 **23.5 fps**、total 41.9 ms；无 preview 仅发布约 23.6 fps（异步预览不占关键路径）。
- 完整栈（Pi service + pointcloud_node + Nav2 bench + viewer + Mac 后台 Safari/WebKit/WindowServer/Windows App，load 6–7）：当前节点 fps 约 **20.6–21.4**，`age_ms` 约 41–48 ms，preview 3.7–5.9 ms；node CPU 约 2.8–3.0 核（单管线 + ROS 点云打包/发布）。
- 5 mm 点云 `voxel_downsample` 的稳定排序曾是约 10–12 ms/帧（198k 点→172k 点，约 84% 单点体素）；2027-01-01 §3.11 的 uint16 lexsort 将它降到约 13 ms 整函数（同一批帧 `cloud` 阶段 21.929→15.308 ms；点云路径 p50 25.453→18.719 ms，30/30 逐帧一致）。ROS publish 线程仍需完成 `cloud_from_result` + 避障过滤/打包，与单管线并行时抬高总延迟。
- 受控 A/B 数字见第 1 节；结论：在 Mac 现有后台负载下预览节点约 20–21 fps，较旧节点 +4.9%；若需 Mac 端稳定 30 fps，需要减少后台负载/关闭 Nav2 或 viewer 订阅、增加并行工作管线（会增加 CPU），或降低精度/分辨率（已否决）；Pi 采集始终保持 30 fps。

## 5. 被否决/未默认启用的方案

- `scale=0.5/0.55/0.6/0.625/0.75/0.8/0.875`：降分辨率 SGBM 可省大量时间（如 `scale=0.6` 总时延 -39~-53%），但 scene32 近距→远距分布偏移/MAD 21→46 mm，`scale=0.8` scene32 点云 -12.5%、弱墙 plane RMS +2.9 mm；仅可作目标场景验收后的可选档。
- `min_depth_m=0.6`（N=64）：省 9–12%，但裁掉 0.48–0.6 m 近距物体（scene32 中位 0.499→0.620 m）。
- `lr_scale=0.5/0.75`：覆盖/点云下降 5–19%，接受真 LR 不一致增加；放宽阈值/膨胀 mask/邻域容忍实验仍造成新点跨帧不稳或 fuse 变慢，全部否决。
- 去掉右目 SGBM / `no_lr` / `border_only` / `lv_only`：接受大量真不一致点；`border_only` 接受 3.5–8.4% 真不一致点。
- photometric/梯度/NCC/局部平滑替代 LR：dmis 召回仅 7–34%，误拒棋盘好点。
- `roi_m` 裁剪：全景点云 -54~-71%、物体数归零，仅适合固定 ROI。
- `roi_xywh` 小裁剪（2026-12-28 补测）：`0,0.12,1,0.76` 省 12–20% 总耗时但可靠目标/点云减少，仅保留给固定 ROI 场景，不默认。
- 点云默认改 0.03/stride2：cloud 快约 4.9×，但默认 5 mm 稠密预览/重建语义会变，默认不改；仅在可选 `configs/pc640_nav.yaml` 提供。
- ZMQ `CONFLATE`/`SNDHWM=1`：`CONFLATE` 破坏 multipart 包，`SNDHWM=1` 会半对丢左右帧，均已实验否决；只保留接收端 `drain_latest`。
- 右目视差时间复用（N=2）：省约 23% SGBM，但静态 mask 闪烁/运动时新增点不可信。
- SGBM 左右目并发线程：输出一致但更慢（seq 19.24 ms vs parallel 33.56 ms）。
- 多管线 worker 并行：未默认启用（会增加 CPU 占用；当前用户要求不增加现有性能占用）。

- OpenCV `--opencv-threads 1`（§3.13）：30/30 逐位一致，但 p50 27.539→63.721 ms、FPS 34.96→15.38；延迟换线程，拒绝。
- Nav2 `bond_heartbeat_period=1.0`（§3.13）：CPU 明显降低但故障发现最坏 +约 0.9 s 且启动余量缩小，非无损；只留 opt-in 补丁，不默认启用。

## 6. 噪声影响分析

- **默认管线数值未变**：`760fcf4` 30/30 逐位一致；`d187208 → f97f5f8` 30/30 `check.frames` 一致；审计修复后 default/temporal/texture/min_depth/roi/median/subpixel_off 7 场景与 `5fee957` 数组差异为 0。优化只是更快地算出相同结果，不引入新的深度噪声。
- 若你问的是**当前实时预览里看到的深度/点云“噪点”**：主要来自场景本身的弱纹理和距离：
  - 0.73 m 白纸板：覆盖 ~99.95%，MAD 7.76 mm，高频 RMS 4.74 mm，视差噪声 0.340 px；
  - 1.73 m 白门：覆盖 80.9%，MAD 20.0 mm，高频 RMS 26.1 mm，视差噪声 0.331 px；
  - 两者视差噪声几乎相同（~0.33–0.34 px），深度噪声按 Z² 放大；由 0.73 m 外推 1.73 m 为 4.74×(1.7298/0.7268)²=26.9 mm，与实测 26.1 mm 相符（约 3%）。当前房间远处门/墙在 1.9–3.4 m，按 Z² 估算 3.4 m 处深度高频噪声约 26.1×(3.40/1.73)²≈100 mm，所以画面远端深度颜色跳动明显；预览图色标按帧 2–98% 自适应（实测约 0.51–3.63 m），会把远距噪声映射成显著颜色变化。
- 预览 JPEG 质量仍默认 80，未改；当前室内光照下自动曝光/增益导致左图有颗粒感，这是相机画面噪声，不是本次优化引入；移动手/衣物/杂物也会造成局部深度变化。
- 如果确实要降低视觉噪声，可在保持 30 fps 的前提下考虑：固定曝光/增益或更好照明（减少相机噪声）、更远纹理补强、预览深度色标固定/平滑显示（纯显示，不改深度数据）；不要通过降低 30 fps 换精度/噪声。

## 7. 兼容性/行为变更清单（审计修复附带）

- `cmd_vel_sink` 默认仅绑定 `tcp://127.0.0.1:5560`；跨机必须显式 `--bind tcp://0.0.0.0:5560`。
- Makefile 的 service 目标使用 `pi_stream640_live.yaml`；amcl `base_link`、inflation 0.35、RTAB-Map `Reg/0`、Humble 不启动 velocity_smoother。
- `ObjectConfig.snap_bottom` 已删除（含该键的旧 YAML 会报错）；config 布尔不再接受任意真值字符串。
- `PairRecorder`：默认拒绝非空目录，`resume=True` 校验并续号；索引时间戳用严格整数。
- `check_calib` 输入错误退出码 2（1 仅表示 verdict 失败）；工具坏 YAML/空 `--out` 统一干净报错 2；`skew_offline --out` 必填。
- ROS 无 preview 时仍走 latest/rate 上限且 EOF flush 最后一帧；header.stamp 仍是发布时刻；无订阅者时跳过打包/发布大消息。
- SGBM meta 新增 `min_disparity/effective_scale/full_disparity_range/lr_scale`；非零 min_disparity / WLS / learned / temporal 形状 / rectifier BGR uint8 输入契约更严格。
- `read_ply` 只接受项目严格格式；`points_in_bbox` ROI 与整云数值一致（≤1–2 ulp）；`is_dense` 按实际有限性。
- 详情见 Host `docs/ROS2.md`、`docs/interfaces.md`、`docs/TOOLS.md` 与测试文件。

### 2026-12-28 证据项验证

- Host 全量：**998 passed, 1 skipped, 1302 subtests passed**（90.23 s，Pi；含 `tests/test_zmq_drain.py` 10 项与 `test_check_docs` 新增 make 目标并集测试）；Edge 全量：pytest **914 passed / 814 subtests**（26.51 s 并行；单独约 15 s）、`unittest discover` **543 tests OK**（10.65 s）；`check_docs` 默认 **414 refs / 0**（Pi 工作区，含根 README/docs；脚本合并 Host+Edge Makefile 目标并纳入 models/README），显式 `--paths . ../raspberry-pi` **388 refs / 0**。
- 行为等价：drain 只影响接收端选帧（配对/丢帧计数与 summary 字段有变化），不改 pipeline 数值；SyncMode 只改相机帧同步方式，30 s/90 s 实测均 0 掉帧、30.0 fps，`skew` 更小；`pc640_live.yaml` 默认点云、检测、SGBM 输出未改。Mac 全量与跨机 A/B 待上线补跑。

## 8. 风险与后续

- 离线绝对毫秒受 Mac 后台负载影响；在线预览 A/B 也受 Safari/WebKit/WindowServer 等系统进程波动影响，报告中的中位数来自交替 4 次采样。
- 当前 Mac 完整栈约 20–21 fps，未达到 30 fps；需要干净实验室复测（关闭后台应用/仅 Pi+node，或减少 Nav2/viewer 订阅）来确认真实上限。Pi 采集与同步已实测 30.0 fps。
- ROS 点云发布在 Pi 上默认约 41–45 ms/次，仍高于 33 ms 周期；若强制 30 Hz 发布需要优化发布线程/降低频率或分辨率（配置决策）。
- 异步预览会丢旧帧以保持最新（队列 1），不补播；预览线程错误仍会使节点退出并打印 stderr。
- 输出逐字节一致性测试基于现有真实数据与边界 fuzz；NumPy 未来若改变分位数/稳定排序内部实现，需要重跑本归档列出的测试。
- 2026-12-28/29 证据项（ZMQ drain_latest、libcamera SyncMode、chrony、ROI/点云档位）均在 Pi 上实测；Mac 离线期间仍未做：Mac 全量/check_docs、第四轮 Mac A/B、真 ROS 2 launch smoke（imu/semantic/viewer）、IMU 与相机 30 fps 并发带载、chrony 跨机、真实运动/实车、语义真 bench ATE。MD-AT8236 于 2026-12-31 完成首次低占空比点动与霍尔诊断（见 Edge `docs/motor_drive.md` §5.4 / `docs/gpio_wiring.md`），但编码器软件读取、速度闭环、载重/温升与真实底盘仍待做。
- 2026-12-31 第五轮（§3.10）的 A/B 配对工具已在 Pi 实跑（pipeline 5 对、pointcloud 4 对，逐位一致），但 Pi 本轮负载/降频漂移明显（基线两轮 p50 157.5/117.7 ms），**不能把 15.6% 当作稳态收益**；Mac 上线后需按 `docs/AB_BENCHMARK.md` 在干净环境跑同机配对 A/B（pipeline + pointcloud），并补 Host Mac 全量测试与 `check_docs`。
