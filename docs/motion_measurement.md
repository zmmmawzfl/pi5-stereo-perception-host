# 运动场景时差误差测量（motion_speed）

> 状态：**工具完成，实机未测**（2026-11-30）。除明确标「实机」的数字外，本文和 `runs/` 里的数字都是脚本自检或旧静态录制的冒烟结果，**不能当验收数据**。
> 口径：640×480 默认档、`configs/pc640.yaml`、`data/calib/stereo_calib_640.npz`、JPEG q90、Pi 端 1640 采集→640 缩图。换分辨率/换标定要重做静止基线。

## 1. 要回答的问题

两目不是同一时刻曝光：同一 `pair_id` 的左右时间戳差 `skew` 实测中位 **25–34 ms**（640 档，见 `SESSION_CONTEXT.md` §67）。
板沿基线横向移动速度 `v` 时，左右看到的板位置差会造成视差偏差，深度相对误差近似

```
ΔZ/Z ≈ v·Δt/B          （Δt = 左右时差 skew）
Δd   ≈ f·v·Δt/Z        （视差像素偏差）
```

代入 640 标定 `B=0.080195 m`、`f=482.779 px`，1.0 m 处、Δt=25.3 ms（15 fps 档）：`v=0.1 m/s` 约 3.2%、`0.16 m/s` 约 5%。工具要给出的是：

1. 实测 `|ΔZ|/Z` 随 `v` 的曲线（median / p95），以及 5%、10% 两个阈值对应的速度上界；
2. 实测斜率与解析预测 1.0 的对照（斜率明显偏离 1，说明推板方向/跟踪有问题，不是物理）；
3. 静止段的深度噪声底（用来判断多小的误差算「真的」）。

## 2. 不测什么

- **不分解滚动快门**。工具测到的是「帧时差 + 滚动快门 + 跟踪误差」的总和；要分离滚动快门得改曝光/触发方式，不在本工具范围。
- **静止场景不能证明运动同步**。相机和板都不动时，`skew` 再大也不会产生视差偏差；本工具在近静止数据上会拒绝拟合（`max |v| < 0.02 m/s` 时 `fit=null` 并给 warning）。
- 只覆盖**刚性板、板面正对相机、沿基线方向平移**。前后走、转动板、板弯曲、手持抖动都不在模型内。
- 绝对深度偏置（标定/装配）是另一件事；这里看的是同一静止基线下 `Z/Z0-1` 的**变化**。`signed_error` 会一并给出，便于看系统性偏置。

## 3. 器材与场地

- **刚性随机纹理板**：A3 硬板/铝塑板，贴随机散斑或打印的随机文字（棋盘格不适合：周期纹理对 SGBM 有歧义，容易匹配到隔壁格）。板要够硬，手推时不能弯。
- 地面贴胶带标出 **1.0 m** 和 **1.5 m**（相机光心→板面）；推板沿一条与两镜头连线**平行**的直线走，胶带也贴着这条线。
- 三脚架固定相机，关掉自动对焦/自动曝光的变化（默认档本身就是固定曝光；若现场改了，记录下参数）。
- 室内常亮光，避免频闪；板面不要反光。

## 4. 采集（生产路径）

PC 先起（避免 PUB/SUB 慢加入丢首帧），Pi 再推流。Pi 端只推 640 流，**不要**用 `pi.tools.record_pairs` 直接录原生 640（那是另一条视场路径）。

```bash
# PC 端（在 macos-pc 下）
python -m pc.receive.record_pairs --endpoint tcp://<PI_IP>:5555 \
    --out data/recordings/motion/slow --max-pairs 200 --format png --idle-timeout 30

# Pi 端（在 raspberry-pi 下）
python -m pi.service --config configs/pi_stream640.yaml --duration 60
```

按段录，每段一个目录、100–200 对：

| 目录 | 动作 | 预期 `v` |
|---|---|---|
| `motion/static` | 板固定不动 30 s | ≈0（噪声底） |
| `motion/slow` | 沿胶带慢推 | 0.05–0.12 m/s |
| `motion/mid` | 正常步速推 | 0.2–0.35 m/s |
| `motion/fast` | 快推（板不弯为准） | 0.5–1.0 m/s |

每段开头停 2 s 再起步、结尾停 2 s；换段时让 Pi 继续跑，PC 换 `--out` 重起即可。速度以工具从视频反算的为准，手推的「标称速度」只用来选段。

## 5. 分析

先算静止基线（`z0`、`d0`、板框）：

```bash
cd macos-pc
python -m tools.motion_speed --static-root data/recordings/motion/static \
    --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
    --static-frames 30 --out runs/motion/static.json
```

板框自动检测失败或框错时，看 `runs/motion/static.debug.png`（画了框和特征点），用 `--box x1,y1,x2,y2` 手动指定。坐标是**校正后左图**的像素坐标；v4 竖幅（`rotation_deg=90`）的图像是 480×640，不是 640×480。

再逐段算运动：

```bash
python -m tools.motion_speed --replay-root data/recordings/motion/slow \
    --static-json runs/motion/static.json --calib data/calib/stereo_calib_640.npz \
    --config configs/pc640.yaml --max-frames 200 --out runs/motion/slow.json
```

`--box` 可覆盖运动段起点框（默认用静止基线的框），`--bin-width`（默认 0.05 m/s）、`--thresholds`（默认 `0.05,0.1`）可调。

## 6. 读结果与判据

关键字段：

- `speed_mps`：由左目特征点位移反算，`v = dx·Z0/f/dt`，`dt` 为相邻左帧时间戳差。这是**视频反算速度**，不是手推的标称值。
- `abs_error` / `signed_error`：`Z_med/Z0 - 1`，`Z_med` 是板内有效视差的中位深度。median 看系统偏置，p95 看尾部抖动。
- `fit` / `fit_robust_slope`：`e` 对 `v·skew/B` 的过原点拟合；robust 用逐点斜率中位，抗离群。正常应接近 **1.0**，`|slope-1|>0.4` 会警告。
- `predicted_boundary`：用实测斜率外推的阈值速度；斜率≈1 时就是 `v = threshold·B/skew`。
- `boundaries`：由实测分箱中位曲线线性插值得到的阈值速度；`not_reached` 表示该段速度不够、没到阈值。
- `warnings`：近静止拒绝拟合、斜率异常、标定与基线不一致等。

判据（建议，实机后可按结果收紧）：

1. 1.0 m 处 `|ΔZ|` 中位 ≤ **5 cm**（即 `|e|` ≤ 5%）；同时报 p95，不只看中位。
2. 静止段 `depth_std_mm` 与运动段低速端的 `|e|` 应在同一量级；若低速端就明显高于静止噪声，先查跟踪/框，不要归因于时差。
3. `fit_robust_slope` 在 1.0±0.4 内；否则先排查推板方向（必须平行基线）、板是否前后晃、跟踪是否跟丢。
4. 报告「速度上界」时必须写清口径：1.0 m、640 档、q90、当前 skew 中位值、用的判据（5%/10%）、以及是实测插值还是斜率外推。

## 7. 局限

- `v` 由左目图像位移估计；板面若绕竖轴轻微转动，`dx` 会被高估/低估，误差直接进 `v`。
- 手推很难匀速：工具按逐帧速度分箱，不假设整段匀速；但分段太短（<20 对）时每箱样本少，边界插值不稳。
- `skew` 用的是 `ts_left`/`ts_right` 差；如果 Pi 侧时间戳本身在帧间跳变（`SESSION_CONTEXT` 记录过 P 环不收敛），逐帧 `pred_error` 会跟着抖，拟合仍可用但 `predicted_boundary` 只代表中位。
- 只测了一个距离（建议 1.0 m）；1.5 m 处 `Δd` 更小、`ΔZ/Z` 不变（一阶），但绝对 `ΔZ` 更大——要报绝对误差就两个距离都做。
- 未覆盖低光/长曝光：曝光时间变长会同时改变 `skew` 和运动模糊，本工具不建模。

## 8. 状态与冒烟记录（非实机）

- 2026-11-30：`tools/motion_speed.py` + `tests/test_motion_speed.py`（12 例）完成；合成序列能恢复已知速度与斜率。
- 旧静态录制 `runs/perf-color-rXNP4Zea/scene32`（640×480、32 对、旧链路 skew 中位 113 ms）冒烟：自动纹理框 `(56,117,409,546)`，`z0=2.1044 m`、`d0=18.3978 px`、6 帧深度 std **4.33 mm**（0.21%）；把同一段当运动段跑，反算速度中位 0.00014 m/s、`|e|` 中位 0.55%，近静止保护生效（`fit=null`、`not_reached`）。**这只是工具自检，不是运动测量。**
- 真实运动数据仍缺：需要等实机按 §4 录 4 段。工具本身不依赖新支架；换 `fpc_down` 新件、去 `--rotate 90` 重标后，方向/滚动快门方向都变了，必须用新标定重录一遍。
