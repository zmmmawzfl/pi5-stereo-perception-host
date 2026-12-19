"""帧对落盘 / 回放：阶段一"正确的数据长什么样"的基线载体。

目录结构::

    <root>/
      pairs.jsonl          # 每行一对的元数据（pair_id, seq, ts_L, ts_R, 文件）
      frames/000000_left.png
      frames/000000_right.png

JSONL 逐行 flush，采集中途 Ctrl-C 也不会丢掉已写入的索引。

写入安全约定：
  * 默认拒绝已有录制数据（pairs.jsonl 或 frames/ 非空）的目录，避免覆盖旧帧或
    重复索引；目录里只有 calib/config/capture.json 等无关文件时仍可开始新录制；
  * 需要续拍时显式传 `resume=True`：校验已有 pairs.jsonl/frames，按已有最大
    pair_id / seq 继续编号，绝不覆盖旧帧（遇到冲突抛 FileExistsError）；
  * 帧文件名沿用 `frames/{seq:06d}_{side}.{ext}`，seq 与 pair_id 都要求唯一。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

IMAGE_FORMATS = ("png", "jpg", "jpeg")


def _strict_int(value: object, name: str) -> int:
    """索引字段只接受整数（bool 不算整数），避免宽松转换掩盖损坏。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数，收到 {value!r}")
    return value


def _non_hidden_entries(path: Path) -> List[Path]:
    if not path.is_dir():
        return []
    return [p for p in sorted(path.iterdir()) if not p.name.startswith(".")]


def _validate_rel_path(root: Path, rel: object, name: str) -> str:
    if not isinstance(rel, str) or not rel:
        raise ValueError(f"{name} 必须是非空相对路径，收到 {rel!r}")
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"{name} 必须是相对路径: {rel!r}")
    root_resolved = root.resolve()
    target = (root / p).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(f"{name} 越出录制目录: {rel!r}")
    return rel


def _load_index(index_path: Path) -> List["RecordedPair"]:
    """解析 pairs.jsonl；错误消息带文件路径与行号，绝不静默跳过损坏行。"""
    records: List[RecordedPair] = []
    seen_pair: Set[int] = set()
    seen_seq: Set[int] = set()
    try:
        text = index_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"读取录制索引失败 {index_path}: {exc}") from exc
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{index_path}:{lineno}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where} 不是合法 JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{where} 必须是 JSON 对象")
        try:
            pair_id = _strict_int(obj["pair_id"], "pair_id")
            seq = _strict_int(obj["seq"], "seq")
            ts_left = _strict_int(obj["ts_left_ns"], "ts_left_ns")
            ts_right = _strict_int(obj["ts_right_ns"], "ts_right_ns")
            left = _validate_rel_path(index_path.parent, obj["left"], "left")
            right = _validate_rel_path(index_path.parent, obj["right"], "right")
        except KeyError as exc:
            raise ValueError(f"{where} 缺少字段 {exc.args[0]!r}") from exc
        except ValueError as exc:
            raise ValueError(f"{where} {exc}") from exc
        if pair_id < 0 or seq < 0:
            raise ValueError(f"{where} pair_id/seq 不能为负: {pair_id}/{seq}")
        if pair_id in seen_pair:
            raise ValueError(f"{where} pair_id 重复: {pair_id}")
        if seq in seen_seq:
            raise ValueError(f"{where} seq 重复: {seq}")
        if ts_left < 0 or ts_right < 0:
            raise ValueError(f"{where} 时间戳不能为负: {ts_left}/{ts_right}")
        seen_pair.add(pair_id)
        seen_seq.add(seq)
        records.append(RecordedPair(pair_id, seq, ts_left, ts_right, left, right))
    return records


@dataclass
class RecordedPair:
    pair_id: int
    seq: int
    ts_left_ns: int
    ts_right_ns: int
    left_path: str
    right_path: str

    @property
    def ts_diff_ns(self) -> int:
        return self.ts_right_ns - self.ts_left_ns


class PairRecorder:
    def __init__(
        self,
        root: str | Path,
        image_format: str = "png",
        jpeg_quality: int = 95,
        *,
        resume: bool = False,
    ) -> None:
        self.root = Path(root)
        self.frame_dir = self.root / "frames"
        fmt = str(image_format).lower()
        if fmt not in IMAGE_FORMATS:
            raise ValueError(f"image_format 必须是 {IMAGE_FORMATS} 之一，收到 {image_format!r}")
        quality = int(jpeg_quality)
        if quality < 0 or quality > 100:
            raise ValueError(f"jpeg_quality 必须在 0..100，收到 {jpeg_quality!r}")
        self.image_format = fmt
        self.jpeg_quality = quality
        self.index_path = self.root / "pairs.jsonl"
        self._pair_ids: Set[int] = set()
        self._seqs: Set[int] = set()
        self._next_pair_id = 0
        self._next_seq = 0
        self.resumed_pairs = 0

        if self.root.exists() and not self.root.is_dir():
            raise NotADirectoryError(f"录制路径不是目录: {self.root}")
        existing_data = self.index_path.exists() or bool(_non_hidden_entries(self.frame_dir))
        if existing_data:
            if not resume:
                raise FileExistsError(
                    f"录制目录已有录制数据: {self.root}；"
                    "为避免覆盖旧帧/重复索引，请换新目录，或显式 resume=True 安全续写"
                )
            self._load_existing()
        else:
            self.root.mkdir(parents=True, exist_ok=True)
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self._index = open(self.index_path, "a", encoding="utf-8")
        self.count = self._next_seq

    def _load_existing(self) -> None:
        """resume=True：校验已有索引与帧文件，计算继续编号。"""
        if not self.root.is_dir():
            raise ValueError(f"录制路径不是目录: {self.root}")
        if not self.index_path.is_file():
            raise ValueError(
                f"无法续写: 目录 {self.root} 的 frames/ 非空但缺少 pairs.jsonl；"
                "请换新目录或清理残留后重试"
            )
        try:
            records = _load_index(self.index_path)
        except ValueError as exc:
            raise ValueError(f"无法续写: 已有索引损坏（{exc}）；请修复或换新目录") from exc
        if records and not self.frame_dir.is_dir():
            raise ValueError(f"无法续写: 缺少 frames/ 目录: {self.frame_dir}")
        referenced: Set[str] = set()
        for rec in records:
            for rel in (rec.left_path, rec.right_path):
                target = self.root / rel
                if not target.is_file():
                    raise ValueError(
                        f"无法续写: 索引引用的帧文件缺失: {rel}（pair_id={rec.pair_id}）"
                    )
                referenced.add(rel)
        for entry in _non_hidden_entries(self.frame_dir):
            if entry.is_file() and f"frames/{entry.name}" not in referenced:
                raise ValueError(
                    f"无法续写: frames/ 存在索引外文件: frames/{entry.name}；"
                    "请先清理残留或换新目录"
                )
        self._pair_ids = {rec.pair_id for rec in records}
        self._seqs = {rec.seq for rec in records}
        self._next_pair_id = (max(self._pair_ids) + 1) if self._pair_ids else 0
        self._next_seq = (max(self._seqs) + 1) if self._seqs else 0
        self.resumed_pairs = len(records)

    @property
    def next_pair_id(self) -> int:
        return self._next_pair_id

    @property
    def next_seq(self) -> int:
        return self._next_seq

    def add(
        self,
        left: np.ndarray,
        right: np.ndarray,
        ts_left_ns: int,
        ts_right_ns: int,
        pair_id: Optional[int] = None,
        seq: Optional[int] = None,
    ) -> RecordedPair:
        pid = self._next_pair_id if pair_id is None else _strict_int(pair_id, "pair_id")
        sq = self._next_seq if seq is None else _strict_int(seq, "seq")
        if pid < 0 or sq < 0:
            raise ValueError(f"pair_id/seq 不能为负: {pid}/{sq}")
        if pid in self._pair_ids:
            raise FileExistsError(f"pair_id 已存在，拒绝覆盖: {pid}")
        if sq in self._seqs:
            raise FileExistsError(f"seq 已存在，拒绝覆盖: {sq}")
        t_left = _strict_int(ts_left_ns, "ts_left_ns")
        t_right = _strict_int(ts_right_ns, "ts_right_ns")
        if t_left < 0 or t_right < 0:
            # 与 _load_index 的读取校验保持一致：否则写出的索引无法 resume/replay。
            raise ValueError(f"时间戳不能为负: {t_left}/{t_right}")
        stem = f"{sq:06d}"
        left_rel = f"frames/{stem}_left.{self.image_format}"
        right_rel = f"frames/{stem}_right.{self.image_format}"
        left_path = self.root / left_rel
        right_path = self.root / right_rel
        if left_path.exists() or right_path.exists():
            raise FileExistsError(
                f"帧文件已存在，拒绝覆盖: {left_rel} / {right_rel}（seq={sq}）"
            )
        params: List[int] = []
        if self.image_format in ("jpg", "jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        if not cv2.imwrite(str(left_path), left, params):
            raise IOError(f"写入失败: {left_rel}")
        try:
            if not cv2.imwrite(str(right_path), right, params):
                raise IOError(f"写入失败: {right_rel}")
        except Exception:
            # 右帧失败时清掉刚写的左帧，避免留下索引外残留
            try:
                left_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        rec = RecordedPair(pid, sq, t_left, t_right, left_rel, right_rel)
        try:
            self._index.write(
                json.dumps(
                    {
                        "pair_id": rec.pair_id,
                        "seq": rec.seq,
                        "ts_left_ns": rec.ts_left_ns,
                        "ts_right_ns": rec.ts_right_ns,
                        "ts_diff_ms": rec.ts_diff_ns / 1e6,
                        "left": rec.left_path,
                        "right": rec.right_path,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            self._index.flush()
        except Exception:
            # 索引写入失败：回滚刚写的帧，保持目录与索引一致
            try:
                left_path.unlink(missing_ok=True)
                right_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._pair_ids.add(pid)
        self._seqs.add(sq)
        self._next_pair_id = max(self._next_pair_id, pid + 1)
        self._next_seq = max(self._next_seq, sq + 1)
        self.count = self._next_seq
        return rec

    def close(self) -> None:
        if not self._index.closed:
            self._index.close()

    def __enter__(self) -> "PairRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PairReplay:
    """读取一个录制目录。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.index_path = self.root / "pairs.jsonl"
        if not self.index_path.exists():
            raise FileNotFoundError(f"找不到录制索引: {self.index_path}")
        try:
            self.records: List[RecordedPair] = _load_index(self.index_path)
        except ValueError as exc:
            raise ValueError(f"录制索引损坏: {exc}") from exc

    def __len__(self) -> int:
        return len(self.records)

    def _read_frames(self, rec: RecordedPair) -> Tuple[np.ndarray, np.ndarray]:
        left = cv2.imread(str(self.root / rec.left_path), cv2.IMREAD_COLOR)
        right = cv2.imread(str(self.root / rec.right_path), cv2.IMREAD_COLOR)
        if left is None or right is None:
            raise FileNotFoundError(
                f"帧文件缺失: {self.root / rec.left_path} / {self.root / rec.right_path}"
            )
        return left, right

    def __iter__(self) -> Iterator[Tuple[RecordedPair, np.ndarray, np.ndarray]]:
        for rec in self.records:
            left, right = self._read_frames(rec)
            yield rec, left, right

    def load(self, rec: RecordedPair) -> Tuple[np.ndarray, np.ndarray]:
        return self._read_frames(rec)


def write_json(path: str | Path, payload: object) -> None:
    """原子写 JSON：先写同目录临时文件再 os.replace，避免半截文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
