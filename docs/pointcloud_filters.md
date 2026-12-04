# 点云 ROR / SOR 离线 A/B（2026-12-03）

> 这是**离线评估工具**，不接实时主线。默认管线仍只做 `max_depth_m`、`stride`、体素 0.03 m；
> `pc640_live` 用 5 mm 体素（约 10k–13k 点），不降采样回放约 80k，超过本工具 SOR 的点数
> 上限（默认 2 万），不要把原始点云直接喂给 SOR。是否把滤波加进主线，等 A/B 结果再决定。

## 为什么先离线

- 640×480、`stride=2` 的原始点云约 **7.7 万点**；SOR 的朴素 KNN 是 O(N²)，直接在原始点云上跑不现实。
- 体素 0.03 m 后通常约 1 万点，离线跑 SOR 可以接受（本机约 2–3 s）。
- 点云密度随深度按 `1/Z²` 下降；在原始点云上用全局 `mean + 1.5σ`，会把远处正常点误判成离群点。**优先体素后再滤波**；必须在体素前做时，按深度分层或把半径随 Z 缩放。

## 命令

```bash
cd ~/桌面/深度/macos-pc

python3 -m tools.pointcloud_filter_ab \
    --input runs/demo/cloud.ply \
    --out-dir runs/pointcloud_filter_ab \
    --voxel 0.03 \
    --radius 0.05 --min-neighbors 6 \
    --k 20 --std-ratio 1.5
```

输入是本项目 `write_ply` 生成的二进制 PLY（`x/y/z float + red/green/blue uchar`）。工具不依赖 Open3D。

输出：

```text
输入 ...: 3518 点 -> 体素 0.03 m 后 3518 点
variant      points  removed    ratio
baseline       3518        0    0.00%
ror              88     3430   97.50%
sor            3278      240    6.82%
ror_sor          88     3430   97.50%
输出: runs/pointcloud_filter_ab（report.json + 4 份 ply）
```

- `baseline.ply`：体素后、未滤波
- `ror.ply` / `sor.ply` / `ror_sor.ply`
- `report.json`：点数、删除数/比例、参数

## 参数

| 参数 | 默认 | 说明 |
|---|---:|---|
| `--voxel` | 0 | 先体素降采样；建议 0.03。0 = 不降 |
| `--radius` | 0.05 m | ROR 半径；和点云尺度/体素匹配 |
| `--min-neighbors` | 6 | ROR 半径内最少邻居数，**不含自身** |
| `--k` | 20 | SOR 近邻数 |
| `--std-ratio` | 1.5 | SOR 阈值 = 全局 mean + ratio × std；越小越严格 |
| `--max-points` | 20000 | SOR 点数上限；超过请先 `--voxel 0.03` |
| `--chunk-size` | 1024 | SOR 分块行数，控制内存 |

## 怎么读结果

1. **先看 baseline 和 ror 的 PLY**：ROR 默认 `0.05 m / 6` 对稀疏点云可能很激进。示例 `runs/demo/cloud.ply` 只有 3518 点，ROR 删了 **97.5%**，这时应该先降低 `--min-neighbors`（如 3）或增大 `--radius`，而不是直接采信。
2. **不要只看删除比例**：看保留下来的表面是否连续、细腿/线缆是否被误删、远处平面是否被整片删掉。
3. **SOR 对远处稀疏点敏感**：如果远处正常表面被删，说明应该先体素，或按深度分层。
4. **工具会警告删除 >80% 的变体**；看到警告先调参数，不要直接进主线。

## 与 Open3D 的关系

Open3D 的 `remove_statistical_outlier` / `remove_radius_outlier` 可以做同样的事，Apple Silicon 上无头计算也可用；但本仓库**不把 Open3D 作为运行期依赖**。需要可视化或对比时，可以离线安装 Open3D，把它的结果和本工具并排看。

## 当前结论

- ROR/SOR 先作为离线 A/B 项，不改默认管线。
- SOR 只在体素后、点数 ≤ 2 万的离线场景用。
- 如果 A/B 证明收益明显，再考虑把滤波做成 `PointCloudConfig` 的默认关开关，并补真机延迟测试。
