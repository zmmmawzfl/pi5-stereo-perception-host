# A/B 基准项目（同机交替、逐帧配对、逐位输出）

> 2026-12-30 建立；用于 Mac（尤其）与 Pi 上验证性能优化是否“更快且不降精度”。
> 相关工具：`tools/benchmark_pipeline.py`、`tools/benchmark_pointcloud.py`、`tools/ab_benchmark.py`；
> 固定回放基准的旧用法见 [TOOLS.md](TOOLS.md)，历史结果见 [latency_optimization.md](latency_optimization.md)。

## 1. 判定标准（硬性）

- **精度/质量不降**：默认配置下，候选与基线的逐帧输出必须逐位一致（输入录取记录、`result` 数组、
  `object_json`、`detections_json`、点云 `xyz/bgr`；点云基准还检查 `exclude` 与框内点云）。
  任何输出差异默认判失败，不能靠“方差/平均差不多”放行；
- **速度/延迟不倒退**：候选的 p50、p95、FPS 在容差内不得劣于基线；默认容差 0%（`--tolerance-pct 0`）；
- **同机交替**：基线与候选在同一台机器同一时刻窗口交替运行（第 1 轮 A→B、第 2 轮 B→A…），
  用多轮中位数抵消负载/温度漂移；不允许拿 Mac 与 Pi 的绝对毫秒直接对比；
- **独立进程**：基线与候选分别由 git worktree 检出并在独立 Python 进程运行，避免状态/缓存/模块污染；
- **逐帧配对证据必需**：每次子进程都带 `--samples`；每个 run 的逐帧样本数必须与其 `run.pairs`/`repeats` 一致且为有限非负耗时，轮数、pairs 与样本结构必须对齐；缺失或不一致时直接判失败（退出码 1），不会用不完整样本放行；
- **不降 30 fps 约束**：在线采集/推流保持 30 fps；离线基准 p50 改善不等于线上必然达到 30 fps，
  线上仍需按 `docs/ROS2.md` 做端到端复测。

任何“用降分辨率、降视差范围、降采样、放宽阈值、减少 RANSAC 迭代/点、跳帧、换相机参数”换来的速度
都不属于可接受优化；之前被否决的方案见 `docs/latency_optimization.md` §5。

## 2. 组成

### 2.1 `tools/benchmark_pipeline.py`（管线基准）

逐帧回放 `pairs.jsonl`，只计时 `StereoPipeline.process`，同时记录分阶段耗时和逐帧输出指纹。
2026-12-30 新增 `--samples`：在 `timing` 中额外输出 `wall_samples_ms` 与 `stage_samples_ms`（逐帧原始样本），
供 A/B 工具做配对统计；默认不写，保持旧报告兼容。`--reference <基线.json>` 仍只比较 `check`（配置/标定/输出），
不比较耗时。

```bash
PYTHONPATH=. .venv/bin/python -m tools.benchmark_pipeline \
  --replay-root runs/bench_wall --config configs/pc640_live.yaml \
  --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --opencv-threads 2 --samples --out /tmp/bench.json
```

### 2.2 `tools/benchmark_pointcloud.py`（点云路径基准）

面向 Mac 在线/ROS 路径的点云工作量：对每帧真实 `FrameResult` 依次计时
`cloud_from_result`（建云+体素）、`exclude_points_in_boxes`（避障剔除）和 `points_in_bbox`（框内点云），
`timing.wall_ms` = 三段之和，`stages_ms` 为 `cloud/exclude/bbox`；同时逐帧记录点云/剔除/框内点云/框坐标指纹。
CLI 与 `benchmark_pipeline` 保持同一契约（`--replay-root --config --calib --max-pairs --warmup --repeats --out --samples [--opencv-threads]`），
可直接作为 `ab_benchmark --benchmark-module` 使用。
框来源按确定性规则取：优先对象 `bbox_2d`，无对象时取检测框 `bbox_xyxy`，仍为空时取画面中心 50% 框；
因此不同数据集的 `wall` 绝对值不同，只用于同数据集的 A/B。它测的是 Python 侧点云生成，不含 ROS 序列化/发布，
也不含预览合成（这些在线路径需另测，见 §6）。

### 2.3 `tools/ab_benchmark.py`（A/B 调度与统计）

- 基线：`--baseline-ref <git-ref>` 自动创建临时 detached worktree（默认 `HEAD`）；也可 `--baseline-dir` 指向已有目录；
- 候选：默认当前工作树（允许未提交改动）；也可 `--candidate-ref` / `--candidate-dir`；
- `--python` 默认当前解释器；显式相对路径（如 `.venv/bin/python`）按调用方当前目录解析为绝对路径，裸命令名（如 `python3`）仍按 `PATH` 查找，避免在 worktree 里找不到虚拟环境；
- 每个数据集、每轮按 A→B / B→A 交替调用基准模块；每次运行都重新加载配置/标定/回放并预热；
- 汇总：每轮 p50/p95/mean/FPS，取轮中位数；分阶段 p50 中位数与差值；从 `--samples` 按帧号配对，
  统计改善/持平/变慢帧数、中位/平均差值，并计算近似的双侧 Wilcoxon 符号秩检验 p 值（正态近似、丢弃零差值，小样本仅供参考）；
- 输出：`--out` 写汇总 JSON；同目录 `<out.stem>_runs/` 保存每次子进程的原始报告，便于审计；
- 输出文件名对数据集名做安全清洗；清洗后若碰撞会自动追加 `_2`、`_3`…，并在 `runs/` 目录内保持唯一；
- 退出码：`0` 通过；`1` 输出/输入不一致、逐帧配对样本不可用或运行失败；`3` 输出与配对样本有效但延迟/吞吐倒退；`2` 参数错误。

注意：基线 commit 必须已经包含 `benchmark_pipeline --samples` 与 `ab_benchmark` 本身；
`benchmark_pipeline.py` 里的工具代码不参与 `pc/` 计时。建议先用一个“仅工具/文档”提交作为基线，再在其后提交优化。

## 3. Mac 运行步骤

Mac 仓库路径通常为 `/Users/chenai/stereo/macos-pc`，虚拟环境 `.venv/bin/python`（Python 3.11.9 / OpenCV 5.1.0 / numpy 2.4.6）。
先确认电源已接、后台没有大型任务（Safari/Spotify/Nav2/点云节点等），并用 `uptime` 记录负载。

```bash
cd /Users/chenai/stereo/macos-pc
# 数据/标定在仓库的未跟踪目录（data/calib 不在 git 中，worktree 不会带过去，所以必须传路径）
ls runs/bench_wall/pairs.jsonl data/calib/stereo_calib_640.npz

# 1) 管线 A/B：基线 commit 例 803d0de，候选=当前工作树
PYTHONPATH=. .venv/bin/python -m tools.ab_benchmark \
  --baseline-ref 803d0de \
  --replay bench_wall=runs/bench_wall \
  --config configs/pc640_live.yaml \
  --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --rounds 3 \
  --opencv-threads 2 \
  --out runs/ab_20261230_pipeline/ab.json

# 2) 点云路径 A/B（随时可加 truth_075/weak_wall 等 Mac 已有数据集）
PYTHONPATH=. .venv/bin/python -m tools.ab_benchmark \
  --benchmark-module tools.benchmark_pointcloud \
  --baseline-ref 803d0de \
  --replay bench_wall=runs/bench_wall \
  --config configs/pc640_live.yaml \
  --calib data/calib/stereo_calib_640.npz \
  --max-pairs 30 --warmup 2 --repeats 3 --rounds 3 \
  --opencv-threads 2 \
  --out runs/ab_20261230_cloud/ab.json
```

Mac 上若 `runs/bench_wall` 之外还有 `truth_075_20261213`、`weak_wall_20261213`，可用多个 `--replay NAME=PATH`
（如 `--replay truth075=runs/truth_075_20261213 --replay wall174=runs/weak_wall_20261213/wall_174`）；
每个数据集每轮都会各跑 A/B 两次进程，总耗时约 `数据集数 × rounds × 2 × (加载+计时)`，30 对通常每进程十几秒到一分钟。

### 3.1 环境变量

Mac 没装 OpenCL 运行时时推荐（避免 OpenCL 探测/回退噪声）：

```bash
export OPENCV_OPENCL_RUNTIME=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
```

Pi 5 必须加这些变量（否则 Rusticl OpenCL 卡顿）；OpenCV 线程数由 `--opencv-threads` 控制，不要依赖 `cv2.getNumThreads()`
报告值（部分构建恒返回 8，实际线程数由 `--opencv-threads` 设置）。

## 4. 读结果与判定

示例输出（示意）：

```text
[bench_wall] runs/bench_wall
  p50 ms: 基线=28.100  候选=26.800  Δ=-1.300ms (-4.63%)
  p95 ms: 基线=32.500  候选=30.900  Δ=-1.600ms (-4.92%)
  FPS:    基线=35.20  候选=36.90  Δ=+1.700 FPS (+4.83%)
  逐帧配对: n=30，改善/持平/变慢=26/0/4，中位Δ=-1.250 ms，Wilcoxon p≈0.0004
  输出: 逐位一致（检查 6 份逐帧指纹）
  判定: 通过
```

- `输出` 行必须是“逐位一致”；`检查 N 份逐帧指纹` = 基线各轮 + 候选各轮都互相一致（也能发现候选自身不稳定）；
  `baseline_unstable` 会单独提示；
- 逐帧配对看中位 Δ 和改善帧数；Wilcoxon p 是近似值，极小样本/大量并列时只作辅助；
- 分阶段 p50 用来定位收益来自哪个阶段；总 p50 收益应至少与主要阶段收益相符，避免“工具/环境噪声”误判；
- 即使 p50 变快，若 p95 或 FPS 倒退（或任何输出差异）也会判未通过（退出码 1/3）；
- `--tolerance-pct` 默认 0：不要为了通过而放宽容差；若用于探索可放 1%，但不能写进最终验收；
- 若候选有意改变输出/行为（例如新增可选配置），这不是默认可接受优化：只在探索时用 `--allow-output-diff`，
  且必须另跑精度/覆盖/弱纹理验证，并由用户明确批准，不能默认开启；
- `--overwrite` 才会覆盖已有 `--out` 或 `_runs` 目录；默认拒绝覆盖，避免旧证据被冲掉。

## 5. 记录与归档

- 原始证据放工作区 `runs/`（不入 Git），例如 `runs/ab_20261230/`；保留 `ab.json` 与 `_runs/` 原始报告；
- 结果摘要、结论、否决项写入 `docs/latency_optimization.md` 与根目录 `RESULTS_ARCHIVE.md`；
- 本工具自身测试：`tests/test_ab_benchmark.py`、`tests/test_benchmark_pointcloud.py`；
- 提交时不要提交 `runs/`、`data/`、模型或大文件；基线 ref 需在 Git 历史中可检出。

## 6. 覆盖范围与后续

- 已覆盖：离线固定回放（`benchmark_pipeline`）与点云生成三阶段（`benchmark_pointcloud`）的同机 A/B、逐位输出、配对统计；
- 未覆盖：JPEG 解码/ZMQ 预取、ROS PointCloud2 打包/发布、浏览器预览合成/编码、Nav2 在线栈；
  io/node/preview 的优化除了用各自单测/微基准外，Mac 上线后需按 `docs/ROS2.md` 做在线 A/B（`/stats.json` 的 fps、
  `age_ms`、`preview_ms`，以及 Nav2 viewer 观察），并把原始日志放 `runs/`；
- 精度/弱纹理验证仍用 `runs/weak_wall_20261213` 与 `tools/benchmark_depth_quality.py`；本 A/B 工具的逐位一致
  等价于“数值上零退化”，但不替代覆盖/精度专项报告。
