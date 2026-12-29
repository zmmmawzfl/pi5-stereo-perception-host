# 预下载模型资产

> 这些文件**不参与默认路径**；模型二进制被 `.gitignore` 忽略，只有本 README 随仓库。

## 文件与校验

| 文件 | 字节 | SHA-256 | 来源 | 许可 |
|---|---:|---|---|---|
| `yolov8n.pt` | 6,549,796 | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | AGPL-3.0 |
| `c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx` | 103,228,473 | `2c79bbb274dc0aef687a8732b987077e9e3aa26ff9dd653141cda48c57dad5d3` | [nvidia/c-fast-foundationstereo](https://huggingface.co/nvidia/c-fast-foundationstereo)（commit `53a84e2`） | NVIDIA Open Model Agreement（仅研究/评估） |

校验：

```bash
cd models
sha256sum -c SHA256SUMS
```

## YOLOv8n

- 用途：目标检测；给 `pc/detect` 提供 2D 框。
- 仓库不依赖 ultralytics/torch；默认环境不能直接加载 `.pt`。
- 默认 `detect.model_path` 仍是 `models/yolov8n.engine`，所以现有 demo 不会因为多了 `.pt` 而改变行为。
- 在目标 PC 上二选一：
  1. 安装 `ultralytics`，把 `detect.model_path` 改成 `models/yolov8n.pt`；
  2. 导出 TensorRT：`yolo export model=models/yolov8n.pt format=engine half=True`，再把 `model_path` 指向生成的 `.engine`。
- 不要把 `.pt` 的 CPU/ONNX 延迟当成 TensorRT 数字。

## Fast-FoundationStereo ONNX

- 这是 **dynamic batch + dynamic H/W** 的 ONNX（同一仓库还有固定 480×736 版本）。
- 模型卡要求输入是**已校正的双目 RGB 对**；模型卡称“无预处理”，输出为视差（16-bit）。
- 当前 `pc/stereo/learned.py` 的 `OnnxDisparityMatcher` 假设：
  - 输入 `1×3×H×W` 或 `2×3×H×W` float32；
  - ImageNet mean/std 归一化；
  - 输出是**像素视差** float。
  这三条与模型卡**不一定一致**，启用前必须在目标 PC 上用 onnxruntime 打印实际输入/输出名、shape、dtype、数值范围，再改适配器。
- 仓库没有把 onnxruntime 作为依赖，也没有在默认环境运行过，因此不提供延迟/显存数字。
- 首次下载在 HTTP/2 下被中断过；复现时建议：
  ```bash
  curl -L --http1.1 -C - \
    -o models/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx \
    https://huggingface.co/nvidia/c-fast-foundationstereo/resolve/main/onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx
  ```
- 许可为 NVIDIA Open Model Agreement，模型卡写明仅用于研究/评估；商用/分发前先读许可。

## 未做的事

- 没有安装 `ultralytics`/`onnxruntime`；
- 没有导出 TensorRT 引擎；
- 没有把模型接入管线或改默认配置；
- 没有任何精度/延迟/显存实测数字。

当前没有接入计划；模型只保留在离线实验里。相关边界见 [`../docs/SCOPE.md`](../docs/SCOPE.md) 的“能力边界”一节。
