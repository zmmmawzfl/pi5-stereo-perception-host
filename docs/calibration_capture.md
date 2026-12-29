# 标定：采集、体检、标定、验收

标定失败通常不是算法问题，是数据问题：棋盘没铺满画面、姿态重复、板面反光，或者 640 档拿了 1640 的 npz。这个流程把每一步都做成可检查的，别等标定报错才发现白拍。

## 器材与姿态

- 标定板：`artifacts/calibration/board_9x6_30mm_a3.pdf`（先运行 `make checker` 生成），9×6 内角点、30 mm 方格、A3；板面必须平整，翘曲就重做。
- 相机：v6.3.3 支架（fpc_down 布局），两目刚性固定，光心距约 80 mm；先确认没有松动。
- 距离：0.35–0.8 m，让棋盘占画面宽度 35%–68%。
- 光照：两侧均匀侧光，别让灯直射板面；角点被高光吃掉是最常见的漏检。

拍 20 对左右图，姿态要覆盖 3×3 的画面格：

- 正中一张正对、一张 yaw 20–30°；
- 其余 8 格各一张，带 yaw ±20–40°、pitch 15–25°、roll ±15° 的混合倾斜；
- 至少一张 0.35 m（占满约 2/3）、一张 0.8 m（约 1/3），保证尺寸跨度 ≥1.5×；
- 不要连拍同一姿态，不要把棋盘贴到画面边缘。

## Edge 端采集

```bash
cd pi5-stereo-perception-edge
.venv/bin/python -m pi.tools.capture_calib \
    --out data/recordings/calib_board \
    --target 20 --attempts 600 \
    --width 1640 --height 1232
```

工具每 0.4 s 取一次，只存两目都检出完整 9×6 棋盘的帧；板不动会被判重复姿态。覆盖不够时不要删已拍的，直接补拍：

```bash
.venv/bin/python -m pi.tools.capture_calib \
    --out data/recordings/calib_board --resume
```

v6.3.3 支架（fpc_down 布局）的基线是横的，**不要加 `--rotate`**。只有旧 v4 竖基线录制才需要 `--rotate 90`。

采之前建议先跑装配体检：

```bash
.venv/bin/python -m pi.tools.rig_check --out runs/rig_check
```

它用左右角点反推基线方向和极线残差；判读见 Edge 仓库的 `docs/rig_check.md`。

## 体检

在 Host 上（路径按实际拷贝位置）：

```bash
cd pi5-stereo-perception-host
python3 -m tools.check_calib \
    --root /path/to/pi5-stereo-perception-edge/data/recordings/calib_board \
    --out runs/calib_check.json \
    --montage runs/calib_coverage.png
```

退出码 0 才能开标定。重点看：

- 可用帧对 ≥15（最好 20）；
- 角点覆盖 ≥8/9 格，中心格非空；
- 棋盘长边占画面宽 ≥35%；
- 尺寸跨度 ≥1.5×；
- 重复姿态 ≤2 组；
- 锐度没有明显低于中位数的帧。

体检不过就补拍，不要带病标定。

## 标定 1640

把录制目录拷到 Host，再体检一次（路径不同容易漏文件），然后：

```bash
python3 -m pc.calib.cli calibrate \
    --replay-root data/recordings/calib_board \
    --pattern 9x6 --square-mm 30 \
    --min-views 15 \
    --out data/calib/stereo_calib.npz
```

标定器会打印有效视图数、跳过的帧号、baseline、f 和 stereo RMS，并做一次逐视图极线残差剔除。看三个数：

- baseline 应接近 80 mm；差超过 0.5 mm 先查装配或姿态；
- 640 输出 RMS <0.3 px、1640 全分辨率 <0.6 px 算好；>1 px 通常有糊片或误检；
- 跳过的帧应和体检判废的帧基本一致。

## 缩到 640

实时档输入是 640×480：默认由 Pi 的 ISP 把整幅 1640×1232 缩到 640，旧路径则由发布端 `INTER_AREA` 缩放。标定必须用同一批 1640 图整体缩放后得到 640 内参；不能拿 1640 的 npz 直接校 640，也不能用 IMX219 原生 640 裁切模式（视场只有 39%，不是同一个投影）。ISP 与软件缩放的几何视场相同，但重采样不同；切换路径后要重跑覆盖率/深度误差确认。

```bash
python3 -m tools.rescale_record \
    --root data/recordings/calib_board \
    --out data/recordings/calib_board_640 \
    --width 640 --height 480

python3 -m pc.calib.cli calibrate \
    --replay-root data/recordings/calib_board_640 \
    --pattern 9x6 --square-mm 30 \
    --min-views 15 \
    --out data/calib/stereo_calib_640.npz
```

## 验收

```bash
python3 -m pc.calib.cli inspect --calib data/calib/stereo_calib_640.npz
```

除了 npz 里的 RMS，最好再用一对真实场景看校正后的极线残差：`python -m pc.calib.cli inspect <npz>`（标定 meta）输出的 `epipolar_dy` 应接近 0；有纹理的场景有效覆盖应明显高于白墙。标定自报的 RMS 小，不等于深度一定准，最终还要看已知距离的误差。

## 常见失败

| 现象 | 先查 |
|---|---|
| 右目反复未检出 | 右目对焦、曝光、排线 |
| 左右棋盘尺寸差 >12% | 两目不同步、装配歪、一个镜头没对焦 |
| 尺寸跨度 <1.5× | 只在同一个距离拍了 |
| 重复姿态多 | 每次挪动太小，换方位和角度 |
| 全部未检出 | 反光、过曝、糊、图案不是 9×6 |
| RMS 大但体检过 | 轻微糊片，按锐度挑出来删掉重标 |

旧 v4 的 90° 标定只用于回放旧录制；新采集使用 rotation 0。旧 npz 不要与新采集混用。
