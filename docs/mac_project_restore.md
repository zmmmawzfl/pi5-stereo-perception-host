# 从 Pi 上的私有快照恢复 Mac 项目

GitHub 上的 Host 和 Edge 两个仓库保存代码与操作手册。重新 clone 可以拿到已提交的版本，但**不能**找回 Mac 上未提交的改动、实机标定、现场录制和验收截图。要还原这些文件，需要持有 Pi 上的私有备份。

| 要恢复什么 | 使用哪份备份 |
|---|---|
| 两个原始工作树（含本地改动）和独立发布目录 | Pi 项目根目录下的 `backups/mac-project-2026-11-29-135707/`，复制整个目录 |
| Python venv、robostack 环境和 micromamba | 11 月 28 日环境备份（`backups/mac-2026-11-28/`）或按其清单重建；不要用其中较早的项目包覆盖新快照 |

## 在空目录恢复

1. 在 Pi 的 **11 月 29 日快照目录**内运行 `sha256sum -c SHA256SUMS`；每一项都应为 OK。通过可信通道把整个目录复制到 Mac（下例放在 Downloads），不要只复制压缩包。
2. 在 Mac 终端运行下列命令。任一检查失败就停止，不要把文件解到现役工作区：

```bash
(
  set -eu
  B="$HOME/Downloads/mac-project-2026-11-29-135707"
  (cd "$B" && shasum -a 256 -c SHA256SUMS)
  dest="$(mktemp -d "$HOME/stereo-restore.XXXXXX")"
  tar -xzpf "$B/project.tar.gz" -C "$dest"
  python3 -B "$B/verify_project.py" verify "$dest" "$B/project-tree.json"
  printf '校验通过。发布版位置：%s/releases/640-bgr-20261129/macos-pc\n' "$dest"
)
```

3. 校验通过后，使用打印的发布版目录。旁边两个原始工作树保留了备份时的本地改动，不要重置或覆盖。若是另一台 Mac，先确认操作系统、arm64、Python 版本和环境的绝对安装路径，再恢复或重建环境。

**这份快照的验收结果（2026-11-29）：** 项目包 268.60 MiB，SHA-256 为 `3117ef4fb5f5b49a3b3adba46469a38fb6b2c4ee93f6b86af9541d9e137aad80`。Pi 和 Mac 分别在空目录完整试解，3,596 项与源清单一致，四个恢复出的 Git 仓库通过对象检查。Mac 使用既有 Python 环境，从解出的发布版回放 32 对实景图，逐帧结果均与基准相同。这验证了项目恢复，不代表异机环境重建或又进行了一轮相机采集。
