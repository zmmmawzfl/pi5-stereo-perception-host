# 离线工具与测量

这些工具不接实时主线，用来做 A/B、参数扫描和边界测量。默认管线不会因为跑过它们而改变。

> 数据前置：回放/证据数据在本地工作区顶层（如 `../runs/`、`../data/`，不入库）；本仓库只自带少量 `data/recordings/synth6`。下文相对路径以 `macos-pc` 仓库目录为 cwd。

## 固定回放基准

`tools/benchmark_pipeline.py` 用固定录制目录逐帧回放，分别记录 `process` 墙钟和各阶段耗时，
并输出非耗时字段的等价指纹；加 `--reference` 可检查两份报告的输出是否逐位一致。

```bash
python -m tools.benchmark_pipeline --replay-root data/recordings/synth6 \
  --config configs/pc640_live.yaml --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --opencv-threads 2 --out runs/bench.json
```

`--opencv-threads` 只设置本进程的 OpenCV 线程数并记入报告的 `environment.opencv_threads` /
`run.opencv_threads`；不传时沿用环境默认。`--reference <baseline.json>` 比较的是 `check` 字段
（配置/标定/逐帧输出），不比较耗时；配置新增字段也会让指纹变化。

## A/B 基准（同机交替、逐帧配对、逐位输出）

`tools/ab_benchmark.py` 在同一台机器上交替运行基线 git worktree 与当前工作树（或候选 ref），
汇总 p50/p95/FPS/分阶段中位数、逐帧配对差值与近似 Wilcoxon，并核对逐帧输出是否逐位一致；
速度（p50/p95/FPS）在容差内不得倒退，默认容差 0%。`tools/benchmark_pointcloud.py` 是点云路径
（建云+体素 / 避障剔除 / 框内点云）的配套基准，可用 `--benchmark-module` 直接接入。
完整用法、Mac 命令、退出码和判定标准见 [AB_BENCHMARK.md](AB_BENCHMARK.md)。

```bash
PYTHONPATH=. python -m tools.ab_benchmark \
  --baseline-ref <baseline-commit> --replay bench_wall=runs/bench_wall \
  --config configs/pc640_live.yaml --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --rounds 3 --opencv-threads 2 \
  --out runs/ab/ab.json
```

`benchmark_pipeline.py`/`benchmark_pointcloud.py` 加 `--samples` 输出逐帧原始耗时供配对统计；
默认不写，旧报告格式不变。A/B 只接受“输出逐位一致且不更慢”的候选，不能拿降精度换速度。

## JPEG 质量 A/B

`tools.jpeg_quality_ab` 把同一批录制帧按 q90/q80/q75 重编码，再跑同一条 pipeline，报告覆盖率、深度中位、相邻帧抖动、编码耗时和每对大小。没有真实距离真值，只能看相对变化。

```bash
python -m tools.jpeg_quality_ab --replay-root data/recordings/synth6 \
  --qualities 90 80 75 --max-pairs 30
```

参考测试中 q90/q80/q75 覆盖率 26.86/25.80/26.03%，编码 p50 2.66/2.43/2.18 ms，每对 96.5/71.2/53.0 KB；q90 覆盖最好，保留默认 q90。

## 点云 ROR / SOR

`tools.pointcloud_filter_ab` 读本项目的二进制 PLY，先按体素降采样，再分别跑半径离群（ROR）和统计离群（SOR），输出四份 PLY 和 `report.json`。

```bash
python3 -m tools.pointcloud_filter_ab \
    --input runs/demo/cloud.ply \
    --out-dir runs/pointcloud_filter_ab \
    --voxel 0.03 \
    --radius 0.05 --min-neighbors 6 \
    --k 20 --std-ratio 1.5
```

参数：`--voxel` 建议 0.03；`--radius` 默认 0.05 m；`--min-neighbors` 不含自身；`--k` 是 SOR 近邻数；`--std-ratio` 越小越严格；SOR 默认上限 2 万点，超过先体素。

为什么要先体素：640×480、stride 2 的原始点云约 7.7 万点，朴素 SOR 是 O(N²)，直接在原始点云上跑不现实；体素后约 1 万点，参考机 2–3 s。点云密度随深度按 1/Z² 下降，全局 mean+1.5σ 会把远处正常点当离群点。

示例 `runs/demo/cloud.ply` 只有 3518 点，ROR 0.05 m / 6 邻居删掉 **97.5%**，说明默认参数对稀疏云太激进；先降 `--min-neighbors` 或增大半径，再看保留表面是否连续。工具删除超过 80% 会警告。

当前结论：ROR/SOR 只做离线 A/B，不改默认管线；SOR 只在体素后、点数 ≤2 万的离线场景用；Open3D 不是运行期依赖。

## 近场 numDisparities 扫描

`tools.tune_num_disparities` 用固定 N 重建 matcher，比较覆盖和延迟，不做逐帧切换。

```bash
python -m tools.tune_num_disparities \
  --replay-root data/recordings/synth6 \
  --calib data/calib/stereo_calib_640.npz \
  --config configs/pc640.yaml \
  --candidates 64,80,96,112,128 --max-pairs 30 --repeats 2 \
  --out runs/num_disparities_sweep.json
```

参考测试的真实桌面 100 对：N=64 覆盖 22.02%、p50 43.0 ms；N=80 22.78%、45.1 ms；N=96 32.26%、47.1 ms；N=112 37.38%、50.8 ms；N=128 35.84%、54.6 ms。`configs/pc640_near.yaml` 把 `min_depth_m` 从 0.5 改成 0.35，自动取 N=112；合成远场 N=80 覆盖 55.3%、N=112 降到 48.4%，所以近场档不能当默认。

直接调 OpenCV `setNumDisparities()` 在真实帧上和 fresh matcher 结果不一致，所以运行时不切换；换范围就换配置重建 matcher。

## 运动速度边界

`tools.motion_speed` 用刚性随机纹理板、沿基线方向匀速平移，测左右时差造成的深度误差。它测到的是「帧时差 + 滚动快门 + 跟踪误差」的总和，不分解滚动快门。

先录静止基线，再按速度段录：

```bash
python -m pc.receive.record_pairs --endpoint tcp://<PI_IP>:5555 \
  --out data/recordings/motion/static --max-pairs 200 --format png --idle-timeout 30

python -m tools.motion_speed --static-root data/recordings/motion/static \
  --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
  --static-frames 30 --out runs/motion/static.json

python -m tools.motion_speed --replay-root data/recordings/motion/slow \
  --static-json runs/motion/static.json --calib data/calib/stereo_calib_640.npz \
  --config configs/pc640.yaml --max-frames 200 --out runs/motion/slow.json
```

看 `fit_robust_slope`（正常接近 1.0，偏离 0.4 以上先查推板方向/跟踪）、`boundaries`（5%/10% 阈值对应的速度）和静止段 `depth_std_mm`。近静止数据会拒绝拟合，这是保护，不是失败。

当前只有工具和合成自检，实机运动段还没录；换相机支架（如 v6.3.3）后必须用新标定重录。

## 离线 skew 扫描

`tools.skew_offline` 在静止录制上人为加一次水平位移，模拟不同速度和左右时差，扫出误差曲线。它只证明几何关系在真实管线里的响应，不证明实机同步。

```bash
PYTHONPATH=. python -m tools.skew_offline \
  --pairs 32 \
  --speeds 0.05,0.1,0.2,0.35,0.5,0.75,1.0 \
  --skews-ms 10,20,30,40 \
  --out ../runs/skew-offline
```

输出 `summary.csv`、`per_pair.csv`、`meta.json`、一份 summary Markdown 和 SVG 曲线。v=0 行应全 0；有效区 p50 应接近 `ΔB/(B+ΔB)`；覆盖率随位移下降是预期，不要把覆盖率下降当成精度提升。

## 传输预算

`tools.transport_budget` 只算带宽和编码开销，不测端到端延迟：

```bash
python -m tools.transport_budget --width 640 --height 480 --fps 30
```

640 JPEG q90 约 24–49 KB/帧，30 fps 约 23–24 Mbps，15 fps 约 11.7 Mbps；1640 JPEG 42–50 Mbps，1640 raw BGR 约 1.45 Gbps，超过千兆网可用带宽。raw 只用于离线 A/B。

## 语义 SLAM 离线评估

`tools.eval_semantic_slam` 用纯 Python/numpy 评估 `pc/semantic` 的 2D EKF-SLAM，不依赖 ROS 或录制数据。

```bash
python -m tools.eval_semantic_slam --steps 500 --seed 0 --json
python -m tools.eval_semantic_slam --mode replay \
  --replay-objects ../runs/skew_motion_20261213/n20/objects.jsonl
```

- `--mode synthetic`（默认）：按 `velocity_profile` 生成 20 Hz 轨迹、静态路标、动态行人、带比例误差的 odom（2%/3%）和 200 Hz IMU（偏置+噪声）；分别输出 raw odom、SLAM(仅 odom)、SLAM+IMU 的 ATE/heading/路标 RMSE/动态计数/`observe` 耗时。seed 0、500 步结果：raw odom ATE 0.285 m → SLAM 0.111 m / SLAM+IMU 0.123 m，heading 2.54° → 1.31°/1.35°，匹配 GT 8/8、动态仅 person。
- `--mode replay`：逐行读真实 `objects.jsonl`（如 `pc.receive.live` 录制），合成带漂移的 odom 与静止路标基准；无 GT，只检查路标/动态/耗时与确定性。静止场景录制（如 `perf-color-rXNP4Zea/live150`、`v4-fox-ZopTdZoV/field02/mac/live`）实测 `observe` p50 约 0.18–0.23 ms、路标 1–4 个；`skew_motion_20261213/n20`（含明显运动/抖动）p50 约 0.9 ms、动态标记较多，不能把动态计数当真实行人检测率。
- 关键参数：`--mode`、`--steps`、`--seed`、`--imu-bias-z`、`--odom-yaw-scale`、`--no-dynamic`、`--replay-objects`、`--max-lines`、`--out`、`--json`。

数据是合成/半合成，不能代替真实底盘定位验收；测试见 `tests/test_eval_semantic_slam.py`，记录格式见 `docs/ROS2.md` 的 `/stereo/objects` 与“语义 SLAM”一节。

## IMU 姿态自检

`tools.imu_attitude_check` 用合成 200 Hz 静止/小机动数据验证 `pc.imu.attitude.AttitudeEstimator`（Mahony 互补滤波、启动零偏校准、轴映射与协方差）：

```bash
python -m tools.imu_attitude_check
```

默认 15 s 场景下：无偏置 RMS(roll,pitch,yaw) 约 (4.5e-4, 2.4e-4, 1.0e-3) rad；加常值偏置并 0.5 s 静止校准后约 (4.9e-4, 2.5e-4, 8.6e-4) rad，bias_est≈(0.030,-0.020,0.040) rad/s；不校准直接积分 yaw 误差可达 0.33 rad；单次 `update` 约 60–125 µs（随负载）。无磁力计，yaw 是相对启动的航向；真实 IMU/振动/外参未验证。测试见 `tests/test_imu_attitude.py`，ROS 节点用法见 `docs/ROS2.md` 的 IMU 节。
