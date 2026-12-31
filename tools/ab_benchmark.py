"""A/B 性能基准：同机交替运行基线与候选，逐帧配对比较耗时与逐位输出。

设计目标：
- 同一台机器、同一份数据/配置/标定，交替（A-B / B-A）多轮运行，降低负载漂移影响；
- 通过 tools.benchmark_pipeline（或同 CLI 契约的模块）在独立进程中运行基线 git ref 与当前工作树，
  避免同一进程内状态互相污染；
- 除汇总 p50/p95/FPS/分阶段中位数外，用 --samples 的逐帧样本做逐帧配对差值、改善/变慢帧数、
  近似 Wilcoxon 符号秩检验；
- 检查逐帧输出指纹逐位一致（输入、数组、JSON、点云）；默认配置下任何差异都不可接受；
- 速度不允许倒退：候选的 p50、p95、FPS 在容差内不得劣于基线。

退出码：0=通过；1=输出/输入不一致或运行失败；3=输出一致但延迟/吞吐倒退；2=参数错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODULE = "tools.benchmark_pipeline"


def _first_difference(expected, actual, path: str = "check") -> str | None:
    """返回首个不同字段路径；类型、键、长度、值（含正负零/NaN 位）都严格比较。"""
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        for k in sorted(expected.keys() | actual.keys()):
            sub = f"{path}.{k}"
            if k not in expected or k not in actual:
                return sub
            diff = _first_difference(expected[k], actual[k], sub)
            if diff:
                return diff
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}.length"
        for i, (a, b) in enumerate(zip(expected, actual)):
            diff = _first_difference(a, b, f"{path}[{i}]")
            if diff:
                return diff
    elif json.dumps(expected, sort_keys=True) != json.dumps(actual, sort_keys=True):
        return path
    return None


def _median(values) -> float | None:
    vals = [float(v) for v in values]
    return float(statistics.median(vals)) if vals else None


def _wilcoxon_p(diffs: list[float]) -> float | None:
    """双侧 Wilcoxon 符号秩检验的正态近似 p 值（丢弃零差值；小样本仅作参考）。"""
    nz = [float(d) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(nz[order[j]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + 1 + j) / 2.0  # 1-based 平均秩
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    w_plus = sum(r for r, d in zip(ranks, nz) if d > 0)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    if var <= 0:
        return 1.0
    z = (w_plus - mean) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def parse_replay_specs(replays, replay_roots, cwd: Path) -> list[tuple[str, Path]]:
    """解析 --replay NAME=PATH 与 --replay-root PATH，返回 (名称, 绝对路径)。"""
    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for spec in replays or []:
        if "=" in spec:
            name, raw = spec.split("=", 1)
            name, raw = name.strip(), raw.strip()
        else:
            raw = spec.strip()
            name = Path(raw).name
        if not name or not raw:
            raise ValueError(f"--replay 格式应为 NAME=PATH 或 PATH: {spec!r}")
        if name in seen:
            raise ValueError(f"--replay 名称重复: {name}")
        seen.add(name)
        out.append((name, (cwd / raw).resolve()))
    for raw in replay_roots or []:
        raw = raw.strip()
        if not raw:
            raise ValueError("--replay-root 不能为空")
        name = Path(raw).name
        if name in seen:
            raise ValueError(f"--replay 名称重复（请用 --replay NAME=PATH 改名）: {name}")
        seen.add(name)
        out.append((name, (cwd / raw).resolve()))
    return out


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return cleaned or "data"


def unique_run_names(names: list[str]) -> list[str]:
    """为每个数据集生成文件名安全且互不碰撞的名称（保留可读名称，冲突时加序号）。"""
    used: set[str] = set()
    out: list[str] = []
    for name in names:
        base = _safe_name(name)
        candidate = base
        n = 2
        while candidate in used:
            candidate = f"{base}_{n}"
            n += 1
        used.add(candidate)
        out.append(candidate)
    return out


def resolve_python(raw: str, cwd: Path) -> str:
    """解析 --python：显式相对路径按调用方 cwd 转绝对路径，裸命令名交给 PATH。

    候选/基线基准进程的 cwd 是各自的 worktree/目录，若把 `.venv/bin/python`
    这样的相对路径原样传给子进程，会在 worktree 里找不到虚拟环境。
    """
    text = str(raw).strip()
    if not text:
        raise ValueError("--python 不能为空")
    path = Path(text)
    if path.is_absolute():
        return str(path)
    has_separator = bool(path.parent != Path(".")) or "/" in text or "\\" in text
    if has_separator or (cwd / path).exists():
        return str((cwd / path).resolve())
    return text


def _git(repo: Path, *args: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], text=True, capture_output=True, timeout=timeout)


def _add_worktree(repo: Path, ref: str, parent: Path, name: str) -> Path:
    path = parent / name
    proc = _git(repo, "worktree", "add", "--detach", str(path), ref)
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree add {ref} 失败: {(proc.stderr or proc.stdout).strip()}")
    return path


def _remove_worktree(repo: Path, path: Path) -> None:
    if not path.exists():
        return
    try:
        proc = _git(repo, "worktree", "remove", "--force", str(path))
        if proc.returncode == 0:
            return
    except (OSError, subprocess.SubprocessError):
        pass
    shutil.rmtree(path, ignore_errors=True)
    try:
        _git(repo, "worktree", "prune")
    except (OSError, subprocess.SubprocessError):
        pass


def split_run(report: dict) -> tuple[dict, dict, dict, dict]:
    """从单份 benchmark 报告提取 timing/check/run/environment（缺字段按空处理）。"""
    timing = report.get("timing") if isinstance(report.get("timing"), dict) else {}
    check = report.get("check") if isinstance(report.get("check"), dict) else {}
    run = report.get("run") if isinstance(report.get("run"), dict) else {}
    env = report.get("environment") if isinstance(report.get("environment"), dict) else {}
    return timing, check, run, env


def _label_stats(runs: list[dict]) -> dict:
    p50s, p95s, means, fpss = [], [], [], []
    stage_runs: dict[str, list[float]] = {}
    for rep in runs:
        timing, _, _, _ = split_run(rep)
        wall = timing.get("wall_ms") or {}
        try:
            p50s.append(float(wall["p50"]))
            p95s.append(float(wall["p95"]))
            means.append(float(wall["mean"]))
            fpss.append(float(timing["fps"]))
        except (KeyError, TypeError, ValueError):
            continue
        for name, summary in (timing.get("stages_ms") or {}).items():
            if isinstance(summary, dict) and "p50" in summary:
                stage_runs.setdefault(name, []).append(float(summary["p50"]))
    stages = {name: {"median_p50": _median(vals), "values": vals} for name, vals in sorted(stage_runs.items())}
    return {
        "runs": len(runs),
        "p50_values": p50s, "p95_values": p95s, "mean_values": means, "fps_values": fpss,
        "median_p50": _median(p50s), "median_p95": _median(p95s),
        "median_mean": _median(means), "median_fps": _median(fpss),
        "stages": stages,
    }


def _paired_stats(a_runs: list[dict], b_runs: list[dict]) -> dict:
    if not isinstance(a_runs, list) or not isinstance(b_runs, list) or not a_runs or not b_runs:
        return {"available": False, "reason": "缺少基线或候选运行报告"}
    if len(a_runs) != len(b_runs):
        return {"available": False,
                "reason": f"基线/候选轮数不一致: {len(a_runs)} vs {len(b_runs)}"}
    a_all: list[float] = []
    b_all: list[float] = []
    pairs = None
    for runs, dest, label in ((a_runs, a_all, "基线"), (b_runs, b_all, "候选")):
        for idx, rep in enumerate(runs):
            timing, _, run, _ = split_run(rep)
            run_pairs = run.get("pairs")
            if not isinstance(run_pairs, int) or isinstance(run_pairs, bool) or run_pairs <= 0:
                return {"available": False,
                        "reason": f"{label}第 {idx + 1} 轮报告缺少有效 run.pairs"}
            if pairs is None:
                pairs = run_pairs
            elif run_pairs != pairs:
                return {"available": False,
                        "reason": f"{label}第 {idx + 1} 轮 pairs={run_pairs} 与基线 pairs={pairs} 不一致"}
            samples = timing.get("wall_samples_ms")
            if not isinstance(samples, list):
                return {"available": False,
                        "reason": f"{label}第 {idx + 1} 轮报告缺少 wall_samples_ms（需 benchmark --samples）"}
            if not samples or len(samples) % run_pairs != 0:
                return {"available": False,
                        "reason": f"{label}第 {idx + 1} 轮样本数 {len(samples)} 不是 pairs={run_pairs} 的正整数倍"}
            repeats = run.get("repeats")
            if isinstance(repeats, int) and not isinstance(repeats, bool) and repeats > 0:
                if len(samples) != run_pairs * repeats:
                    return {"available": False,
                            "reason": f"{label}第 {idx + 1} 轮样本数 {len(samples)} 与 pairs*repeats={run_pairs * repeats} 不一致"}
            for v in samples:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    return {"available": False,
                            "reason": f"{label}第 {idx + 1} 轮存在非数值样本: {v!r}"}
                try:
                    fv = float(v)
                except (OverflowError, ValueError):
                    return {"available": False,
                            "reason": f"{label}第 {idx + 1} 轮存在无法转换的样本: {v!r}"}
                if not math.isfinite(fv) or fv < 0.0:
                    return {"available": False,
                            "reason": f"{label}第 {idx + 1} 轮存在非法耗时样本: {v!r}"}
                dest.append(fv)
    if pairs is None or len(a_all) % pairs != 0 or len(b_all) % pairs != 0:
        return {"available": False, "reason": f"样本数 {len(a_all)}/{len(b_all)} 不是 pairs={pairs} 的整数倍"}
    a_by: list[list[float]] = [[] for _ in range(pairs)]
    b_by: list[list[float]] = [[] for _ in range(pairs)]
    for i, v in enumerate(a_all):
        a_by[i % pairs].append(v)
    for i, v in enumerate(b_all):
        b_by[i % pairs].append(v)
    a_mean = [statistics.mean(v) for v in a_by]
    b_mean = [statistics.mean(v) for v in b_by]
    diffs = [b - a for a, b in zip(a_mean, b_mean)]
    improved = sum(1 for d in diffs if d < 0)
    worsened = sum(1 for d in diffs if d > 0)
    return {
        "available": True, "n": pairs, "samples": len(a_all), "rounds": len(a_runs),
        "improved": improved, "worsened": worsened, "unchanged": pairs - improved - worsened,
        "median_delta_ms": _median(diffs), "mean_delta_ms": float(statistics.mean(diffs)),
        "wilcoxon_p": _wilcoxon_p(diffs),
        "per_frame_delta_ms": diffs,
    }


def analyze_dataset(name: str, replay: str, a_runs: list[dict], b_runs: list[dict],
                    tolerance_pct: float = 0.0, allow_output_diff: bool = False) -> dict:
    """纯函数：分析一个回放数据集上的 A/B 结果，返回可 JSON 序列化的报告与判定。"""
    base = _label_stats(a_runs)
    cand = _label_stats(b_runs)
    if not a_runs or not b_runs or base["median_p50"] is None or cand["median_p50"] is None:
        return {"name": name, "replay": replay, "baseline": base, "candidate": cand,
                "error": "缺少有效计时数据", "verdict": {"pass": False, "reasons": ["无有效计时数据"]}}

    base_check = split_run(a_runs[0])[1]
    first_diff = None
    output_runs_checked = 0
    baseline_unstable = None
    for i, rep in enumerate(a_runs):
        diff = _first_difference(base_check, split_run(rep)[1], "check")
        output_runs_checked += 1
        if diff:
            baseline_unstable = f"基线第 {i + 1} 轮: {diff}"
            break
    for i, rep in enumerate(b_runs):
        diff = _first_difference(base_check, split_run(rep)[1], "check")
        output_runs_checked += 1
        if diff:
            first_diff = f"候选第 {i + 1} 轮: {diff}"
            break
    if first_diff is None and baseline_unstable is not None:
        first_diff = baseline_unstable
    match = first_diff is None and baseline_unstable is None

    config_diff = _first_difference(base_check.get("config"), split_run(b_runs[0])[1].get("config"), "config")
    base_calib = base_check.get("calib_sha256")
    cand_calib = split_run(b_runs[0])[1].get("calib_sha256")
    calib_equal = base_calib == cand_calib
    config_equal = config_diff is None
    pairs_a = split_run(a_runs[0])[2].get("pairs")
    pairs_b = split_run(b_runs[0])[2].get("pairs")
    inputs_ok = config_equal and calib_equal and pairs_a == pairs_b and pairs_a is not None

    paired = _paired_stats(a_runs, b_runs)
    paired_ok = bool(paired.get("available"))
    tol = float(tolerance_pct) / 100.0
    speed_ok = (
        cand["median_p50"] <= base["median_p50"] * (1.0 + tol)
        and cand["median_p95"] <= base["median_p95"] * (1.0 + tol)
        and cand["median_fps"] >= base["median_fps"] * (1.0 - tol)
    )
    reasons: list[str] = []
    if not inputs_ok:
        reasons.append("输入/配置/标定不一致")
    if not match and not allow_output_diff:
        reasons.append(f"输出不一致: {first_diff}")
    if not speed_ok:
        reasons.append("延迟/吞吐倒退")
    if not paired_ok:
        reasons.append(f"逐帧配对样本不可用: {paired.get('reason', '未知原因')}")
    return {
        "name": name, "replay": replay,
        "baseline": base, "candidate": cand,
        "delta": {
            "p50_ms": cand["median_p50"] - base["median_p50"],
            "p50_pct": (cand["median_p50"] - base["median_p50"]) / base["median_p50"] * 100.0,
            "p95_ms": cand["median_p95"] - base["median_p95"],
            "p95_pct": (cand["median_p95"] - base["median_p95"]) / base["median_p95"] * 100.0,
            "fps": cand["median_fps"] - base["median_fps"],
            "fps_pct": (cand["median_fps"] - base["median_fps"]) / base["median_fps"] * 100.0,
        },
        "paired": paired,
        "output": {
            "match": match, "first_difference": first_diff, "frames_checked": output_runs_checked,
            "baseline_unstable": baseline_unstable,
        },
        "inputs": {"ok": inputs_ok, "config_equal": config_equal, "config_first_difference": config_diff,
                   "calib_equal": calib_equal, "pairs_equal": pairs_a == pairs_b},
        "verdict": {"pass": not reasons, "reasons": reasons, "speed_ok": speed_ok,
                    "output_ok": match or allow_output_diff, "inputs_ok": inputs_ok,
                    "paired_ok": paired_ok},
    }


def _fmt_delta(a, b, unit="ms") -> str:
    if a is None or b is None:
        return "n/a"
    d = b - a
    pct = (d / a * 100.0) if a else float("nan")
    return f"{d:+.3f}{unit} ({pct:+.2f}%)"


def _print_dataset(res: dict) -> None:
    name = res["name"]
    replay = res.get("replay", "")
    print(f"[{name}] {replay}")
    if "error" in res:
        err = res["error"]
        print(f"  错误: {err}")
        return
    base, cand = res["baseline"], res["candidate"]
    bp50, cp50 = base["median_p50"], cand["median_p50"]
    bp95, cp95 = base["median_p95"], cand["median_p95"]
    bfps, cfps = base["median_fps"], cand["median_fps"]
    print(f"  p50 ms: 基线={bp50:.3f}  候选={cp50:.3f}  Δ={_fmt_delta(bp50, cp50)}")
    print(f"  p95 ms: 基线={bp95:.3f}  候选={cp95:.3f}  Δ={_fmt_delta(bp95, cp95)}")
    print(f"  FPS:    基线={bfps:.2f}  候选={cfps:.2f}  Δ={_fmt_delta(bfps, cfps, ' FPS')}")
    base_rounds = [round(v, 3) for v in base["p50_values"]]
    cand_rounds = [round(v, 3) for v in cand["p50_values"]]
    print(f"  轮次 p50: 基线={base_rounds}  候选={cand_rounds}")
    stages = sorted(set(base["stages"]) | set(cand["stages"]))
    if stages:
        print("  分阶段 p50 (ms):")
        for s in stages:
            a = (base["stages"].get(s) or {}).get("median_p50")
            b = (cand["stages"].get(s) or {}).get("median_p50")
            av = float("nan") if a is None else a
            bv = float("nan") if b is None else b
            print(f"    {s:<10} {av:8.3f} -> {bv:8.3f}  Δ={_fmt_delta(a, b)}")
    paired = res.get("paired") or {}
    if paired.get("available"):
        n = paired["n"]
        imp, unch, wor = paired["improved"], paired["unchanged"], paired["worsened"]
        med = paired["median_delta_ms"]
        pval = paired["wilcoxon_p"]
        print(f"  逐帧配对: n={n}，改善/持平/变慢={imp}/{unch}/{wor}，中位Δ={med:+.3f} ms，Wilcoxon p≈{pval:.4g}")
    else:
        reason = paired.get("reason", "缺少样本")
        print(f"  逐帧配对: 不可用（{reason}）")
    out = res["output"]
    checked = out["frames_checked"]
    if out["match"]:
        print(f"  输出: 逐位一致（检查 {checked} 份逐帧指纹）")
    else:
        fd = out["first_difference"]
        print(f"  输出: 不一致（{fd}，检查 {checked} 份）")
    inputs = res["inputs"]
    if not inputs["ok"]:
        ce, cle, pe = inputs["config_equal"], inputs["calib_equal"], inputs["pairs_equal"]
        print(f"  输入: 不一致 config_equal={ce} calib_equal={cle} pairs_equal={pe}")
    verdict = res["verdict"]
    if verdict["pass"]:
        print("  判定: 通过")
    else:
        reasons = "；".join(verdict["reasons"])
        print(f"  判定: 未通过：{reasons}")


def _run_one(module: str, tree: Path, python: str, replay: Path, config: Path, calib: Path,
             max_pairs: int, warmup: int, repeats: int, threads: int | None, out_path: Path,
             timeout_s: float) -> dict:
    env = os.environ.copy()
    old = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(tree) + (os.pathsep + old if old else "")
    cmd = [python, "-m", module, "--replay-root", str(replay), "--calib", str(calib),
           "--config", str(config), "--max-pairs", str(max_pairs), "--warmup", str(warmup),
           "--repeats", str(repeats), "--out", str(out_path), "--samples"]
    if threads is not None:
        cmd += ["--opencv-threads", str(threads)]
    proc = subprocess.run(cmd, cwd=str(tree), env=env, text=True, capture_output=True, timeout=timeout_s)
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-8:]
        raise RuntimeError(f"{module} 运行失败（exit {proc.returncode}）：" + " | ".join(tail))
    if not out_path.exists():
        raise RuntimeError(f"{module} 未生成报告: {out_path}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("."), help="Host 仓库根目录（当前工作树候选）")
    ap.add_argument("--python", default=sys.executable, help="运行候选/基线进程的解释器（Mac 用 .venv/bin/python）")
    ap.add_argument("--baseline-ref", default=None, help="基线 git ref；与 --baseline-dir 二选一；默认 HEAD")
    ap.add_argument("--baseline-dir", type=Path, default=None, help="已存在的基线代码目录（不创建 worktree）")
    ap.add_argument("--candidate-ref", default=None, help="候选 git ref；默认当前工作树；与 --candidate-dir 二选一")
    ap.add_argument("--candidate-dir", type=Path, default=None, help="已存在的候选代码目录")
    ap.add_argument("--replay", action="append", default=[], metavar="NAME=PATH", help="回放数据集；可重复")
    ap.add_argument("--replay-root", action="append", default=[], metavar="PATH", help="回放目录（名称取目录名）；可重复")
    ap.add_argument("--config", type=Path, required=True, help="同一份处理配置（绝对或相对当前目录）")
    ap.add_argument("--calib", type=Path, required=True, help="同一份标定 NPZ")
    ap.add_argument("--benchmark-module", default=DEFAULT_MODULE, help="遵循同 CLI 契约的基准模块")
    ap.add_argument("--max-pairs", type=int, default=30, help="每个数据集最多回放帧对数")
    ap.add_argument("--warmup", type=int, default=2, help="每次进程预热帧对数")
    ap.add_argument("--repeats", type=int, default=3, help="每次进程内重复次数")
    ap.add_argument("--rounds", type=int, default=3, help="交替 A-B/B-A 轮数")
    ap.add_argument("--opencv-threads", type=int, default=None, help="传给基准的 OpenCV 线程数")
    ap.add_argument("--tolerance-pct", type=float, default=0.0, help="允许的速度回退百分比（默认 0=不可倒退）")
    ap.add_argument("--allow-output-diff", action="store_true", help="允许输出差异仅作报告（默认配置验收不要用）")
    ap.add_argument("--out", type=Path, required=True, help="A/B 汇总 JSON 路径")
    ap.add_argument("--overwrite", action="store_true", help="允许覆盖已有 --out 与 runs 目录")
    ap.add_argument("--timeout-s", type=float, default=1800.0, help="单次子进程超时（秒）")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cwd = Path.cwd()
    repo = args.repo.resolve()
    if args.max_pairs < 1 or args.warmup < 0 or args.repeats < 1 or args.rounds < 1:
        ap.error("--max-pairs/--repeats/--rounds 必须 >=1，--warmup 必须 >=0")
    if args.opencv_threads is not None and args.opencv_threads < 1:
        ap.error("--opencv-threads 必须 >=1")
    if args.tolerance_pct < 0 or args.timeout_s <= 0:
        ap.error("--tolerance-pct 必须 >=0，--timeout-s 必须 >0")
    try:
        replays = parse_replay_specs(args.replay, args.replay_root, cwd)
    except ValueError as exc:
        ap.error(str(exc))
    if not replays:
        ap.error("至少需要一个 --replay NAME=PATH 或 --replay-root PATH")
    config = (cwd / args.config).resolve()
    calib = (cwd / args.calib).resolve()
    out = (cwd / args.out).resolve()
    for label, path in (("--config", config), ("--calib", calib)):
        if not path.is_file():
            ap.error(f"{label} 不存在: {path}")
    for name, path in replays:
        if not path.is_dir():
            ap.error(f"回放目录不存在（{name}）: {path}")
    if out.exists() and not args.overwrite:
        ap.error(f"--out 已存在（加 --overwrite 覆盖）: {out}")
    runs_dir = out.parent / (out.stem + "_runs")
    if runs_dir.exists() and any(runs_dir.iterdir()) and not args.overwrite:
        ap.error(f"运行目录非空（加 --overwrite 覆盖）: {runs_dir}")
    if args.baseline_ref and args.baseline_dir:
        ap.error("--baseline-ref 与 --baseline-dir 不能同时使用")
    if args.candidate_ref and args.candidate_dir:
        ap.error("--candidate-ref 与 --candidate-dir 不能同时使用")
    base_ref = args.baseline_ref
    if base_ref is None and args.baseline_dir is None:
        base_ref = "HEAD"
    if args.python is None or not str(args.python).strip():
        ap.error("--python 不能为空")
    try:
        python = resolve_python(str(args.python), cwd)
    except ValueError as exc:
        ap.error(str(exc))
    run_names = dict(zip(
        [name for name, _ in replays],
        unique_run_names([name for name, _ in replays]),
    ))

    created: list[Path] = []
    work_parent: Path | None = None
    try:
        if args.baseline_dir is not None:
            base_dir = (cwd / args.baseline_dir).resolve()
            base_desc = {"kind": "dir", "dir": str(base_dir)}
            base_label = base_dir.name
        else:
            work_parent = Path(tempfile.mkdtemp(prefix="ab_bench_"))
            base_dir = _add_worktree(repo, base_ref, work_parent, "baseline")
            created.append(base_dir)
            base_desc = {"kind": "ref", "ref": base_ref, "dir": str(base_dir)}
            base_label = base_ref
        if not (base_dir / "tools" / "benchmark_pipeline.py").is_file():
            raise RuntimeError(f"基线目录缺少 tools/benchmark_pipeline.py: {base_dir}")
        if args.candidate_dir is not None:
            cand_dir = (cwd / args.candidate_dir).resolve()
            cand_desc = {"kind": "dir", "dir": str(cand_dir)}
            cand_label = cand_dir.name
        elif args.candidate_ref is not None:
            if work_parent is None:
                work_parent = Path(tempfile.mkdtemp(prefix="ab_bench_"))
            cand_dir = _add_worktree(repo, args.candidate_ref, work_parent, "candidate")
            created.append(cand_dir)
            cand_desc = {"kind": "ref", "ref": args.candidate_ref, "dir": str(cand_dir)}
            cand_label = args.candidate_ref
        else:
            cand_dir = repo
            cand_desc = {"kind": "worktree", "dir": str(cand_dir)}
            cand_label = "worktree"
        if not (cand_dir / "tools" / "benchmark_pipeline.py").is_file():
            raise RuntimeError(f"候选目录缺少 tools/benchmark_pipeline.py: {cand_dir}")
        runs_dir.mkdir(parents=True, exist_ok=True)
        raw: dict[str, dict[str, list[dict]]] = {name: {"baseline": [], "candidate": []} for name, _ in replays}
        total_runs = len(replays) * args.rounds * 2
        run_no = 0
        for rnd in range(args.rounds):
            for name, replay in replays:
                order = ("baseline", "candidate") if rnd % 2 == 0 else ("candidate", "baseline")
                for label in order:
                    run_no += 1
                    tree = base_dir if label == "baseline" else cand_dir
                    out_path = runs_dir / f"r{rnd + 1:02d}_{run_names[name]}_{label}.json"
                    print(f"[ab] ({run_no}/{total_runs}) round {rnd + 1}/{args.rounds} {name} {label} ...", flush=True)
                    report = _run_one(args.benchmark_module, tree, python, replay, config, calib,
                                      args.max_pairs, args.warmup, args.repeats, args.opencv_threads,
                                      out_path, args.timeout_s)
                    raw[name][label].append(report)
        dataset_reports: dict[str, dict] = {}
        for name, replay in replays:
            res = analyze_dataset(name, str(replay), raw[name]["baseline"], raw[name]["candidate"],
                                  args.tolerance_pct, args.allow_output_diff)
            dataset_reports[name] = res
        first_name = replays[0][0]
        env_base = split_run(raw[first_name]["baseline"][0])[3]
        env_cand = split_run(raw[first_name]["candidate"][0])[3]
        overall_pass = all(res["verdict"]["pass"] for res in dataset_reports.values())
        output_fail = any(not res["verdict"]["output_ok"] or not res["verdict"]["inputs_ok"] for res in dataset_reports.values())
        paired_fail = any(not res["verdict"].get("paired_ok", False) for res in dataset_reports.values())
        failed = [n for n, r in dataset_reports.items() if not r["verdict"]["pass"]]
        report = {
            "schema": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "baseline": base_desc, "candidate": cand_desc,
            "labels": {"baseline": base_label, "candidate": cand_label},
            "inputs": {"config": str(config), "calib": str(calib), "replays": {n: str(p) for n, p in replays}},
            "settings": {"benchmark_module": args.benchmark_module, "python": python,
                         "python_requested": args.python,
                         "max_pairs": args.max_pairs, "warmup": args.warmup, "repeats": args.repeats,
                         "rounds": args.rounds, "opencv_threads": args.opencv_threads,
                         "tolerance_pct": args.tolerance_pct, "allow_output_diff": args.allow_output_diff},
            "environment": {"baseline": env_base, "candidate": env_cand},
            "runs_dir": str(runs_dir),
            "datasets": dataset_reports,
            "summary": {"pass": overall_pass, "output_or_inputs_failed": output_fail,
                        "paired_failed": paired_fail, "failed_datasets": failed},
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out)
        print("")
        threads_txt = args.opencv_threads if args.opencv_threads is not None else "环境默认"
        print(f"A/B 基准: 基线={base_label} 候选={cand_label} 模块={args.benchmark_module} "
              f"线程={threads_txt} pairs<={args.max_pairs} warmup={args.warmup} repeats={args.repeats} rounds={args.rounds}")
        for res in dataset_reports.values():
            _print_dataset(res)
        print("")
        print(f"报告: {out}；各轮报告: {runs_dir}")
        if overall_pass:
            print("总判定: 通过（输出逐位一致，速度未倒退）")
            return 0
        if output_fail:
            print("总判定: 未通过（输出/输入不一致）", file=sys.stderr)
            return 1
        if paired_fail:
            print("总判定: 未通过（逐帧配对样本不可用）", file=sys.stderr)
            return 1
        print("总判定: 未通过（速度/延迟倒退）", file=sys.stderr)
        return 3
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        print(f"[ab] 运行失败: {exc}", file=sys.stderr)
        return 1
    finally:
        for path in reversed(created):
            _remove_worktree(repo, path)
        if work_parent is not None:
            shutil.rmtree(work_parent, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
