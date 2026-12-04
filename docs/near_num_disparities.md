# 近场 640 档与 numDisparities 扫描（2026-12-04）

## 结论

默认仍是 configs/pc640.yaml（min_depth_m=0.5，自动 N=80）。这次新增
configs/pc640_near.yaml，只把 min_depth_m 改成 0.35；在 fpc_down 640 标定
（f=473.035 px，B=79.993 mm）下自动取 N=112。

真实桌面近场 100 对的单变量结果：

| 档位 | N | 覆盖率 | 端到端 p50 | 时序 std p50/p90 |
|---|---:|---:|---:|---:|
| pc640 | 80 | 22.78% | 45.1 ms | 2.14 / 8.53 mm |
| pc640_near | 112 | 37.38% | 50.8 ms | 1.99 / 5.13 mm |
| 延迟优先（min_depth 0.4） | 96 | 32.26% | 47.1 ms | 1.83 / 4.17 mm |

近场档用 +5.7 ms 换 +14.6 个百分点覆盖；如果任务对延迟更敏感，改用 0.4/N=96。
这不是精度结论：没有深度真值，覆盖提升不等于误差下降。

合成远场 seed 1-3 上，N=80 覆盖 55.3%，N=112 降到 48.4%，所以近场档不能当默认。
远场/弱纹理仍用 pc640.yaml。

## 复现

    python -m tools.tune_num_disparities \
      --replay-root runs/weekend/real_desk_20261204 \
      --calib data/calib/stereo_calib_640.npz \
      --config configs/pc640.yaml \
      --candidates 64,80,96,112,128 --max-pairs 30 --repeats 2 \
      --out runs/weekend/num_disparities_sweep.json

工具只做固定 N 的离线比较，不逐帧切换，也不验证切换跳变。若要按延迟预算选：

    --max-ms 52

会在 p50 <= 52 ms 的候选里选覆盖率最高的；实际 p50 会随机器负载波动，
建议先跑一遍不带预算的扫描，再结合任务预算决定。

## 限制

- 数据是桌面/人场景，不是白墙/金属/塑料弱纹理。
- 自动曝光/白平衡，未锁定。
- 左右时间戳 skew 均值约 -26.5 ms，运动目标时序不可靠。
- 直接调用 OpenCV setNumDisparities() 在真实帧上与 fresh matcher 不一致，
  所以没有把它接进运行时；需要换范围时仍用配置重建 matcher。
