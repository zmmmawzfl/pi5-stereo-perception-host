import json
import re
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from shared.recording import (
    PairRecorder,
    PairReplay,
    now_tag,
    write_json,
)


def _img(value):
    return np.full((4, 6, 3), value, dtype=np.uint8)


def _make_recording(root, count=2, image_format="png", jpeg_quality=95):
    with PairRecorder(root, image_format=image_format, jpeg_quality=jpeg_quality) as rec:
        for i in range(count):
            rec.add(_img(10 + i), _img(20 + i), 1_000_000_000 + i * 1000, 1_000_000_500 + i * 1000)
    return root


class RecorderBasicsTest(unittest.TestCase):
    def test_add_roundtrip_numbering_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            rec = PairRecorder(root)
            self.assertEqual(rec.next_pair_id, 0)
            self.assertEqual(rec.next_seq, 0)
            self.assertEqual(rec.resumed_pairs, 0)
            r0 = rec.add(_img(11), _img(22), 100, 250)
            self.assertEqual((r0.pair_id, r0.seq, r0.ts_left_ns, r0.ts_right_ns), (0, 0, 100, 250))
            self.assertEqual(r0.left_path, "frames/000000_left.png")
            self.assertEqual(r0.right_path, "frames/000000_right.png")
            self.assertEqual(r0.ts_diff_ns, 150)
            self.assertEqual((rec.next_pair_id, rec.next_seq), (1, 1))
            r1 = rec.add(_img(33), _img(44), 300, 400)
            self.assertEqual((r1.pair_id, r1.seq), (1, 1))
            self.assertEqual(rec.count, 2)
            rec.close()
            lines = (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            meta = json.loads(lines[0])
            self.assertEqual(meta["pair_id"], 0)
            self.assertEqual(meta["seq"], 0)
            self.assertEqual(meta["ts_left_ns"], 100)
            self.assertEqual(meta["ts_right_ns"], 250)
            self.assertAlmostEqual(meta["ts_diff_ms"], 0.00015)
            self.assertEqual(meta["left"], "frames/000000_left.png")
            replay = PairReplay(root)
            self.assertEqual(len(replay), 2)
            pairs = list(replay)
            self.assertEqual(len(pairs), 2)
            self.assertEqual(int(pairs[0][1][0, 0, 0]), 11)
            self.assertEqual(int(pairs[1][2][0, 0, 0]), 44)
            self.assertEqual(pairs[0][0].pair_id, 0)

    def test_context_manager_closes_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root) as rec:
                self.assertFalse(rec._index.closed)
            self.assertTrue(rec._index.closed)

    def test_explicit_ids_and_jpeg_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root, image_format="jpeg", jpeg_quality=80) as rec:
                r = rec.add(_img(50), _img(60), 0, 0, pair_id=10, seq=7)
                self.assertEqual(r.left_path, "frames/000007_left.jpeg")
                self.assertEqual(r.right_path, "frames/000007_right.jpeg")
                self.assertEqual((rec.next_pair_id, rec.next_seq), (11, 8))
                r2 = rec.add(_img(70), _img(80), 0, 0)
                self.assertEqual((r2.pair_id, r2.seq), (11, 8))
            replay = PairReplay(root)
            self.assertEqual([rec.pair_id for rec, _, _ in replay], [10, 11])

    def test_out_of_order_seq_uses_max_plus_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root) as rec:
                rec.add(_img(1), _img(2), 0, 0, pair_id=4, seq=9)
                r = rec.add(_img(1), _img(2), 0, 0)
                self.assertEqual((r.pair_id, r.seq), (5, 10))

    def test_invalid_format_and_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            for fmt in ("bmp", "", "tiff"):
                with self.subTest(fmt=fmt):
                    with self.assertRaises(ValueError):
                        PairRecorder(root, image_format=fmt)
            for q in (-1, 101):
                with self.subTest(q=q):
                    with self.assertRaises(ValueError):
                        PairRecorder(root, jpeg_quality=q)

    def test_root_is_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "file"
            target.write_text("x", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                PairRecorder(target)

    def test_write_json_and_now_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "out.json"
            write_json(path, {"a": [1, 2], "中文": "值"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["中文"], "值")
            self.assertEqual([p.name for p in path.parent.iterdir()], ["out.json"])
        self.assertRegex(now_tag(), r"^\d{8}_\d{6}$")


class ConflictProtectionTest(unittest.TestCase):
    def test_refuses_existing_recording_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec")
            with self.assertRaises(FileExistsError):
                PairRecorder(root)

    def test_refuses_frames_only_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            (root / "frames" / "stray.png").write_bytes(b"x")
            with self.assertRaises(FileExistsError):
                PairRecorder(root)

    def test_refuses_empty_index_without_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            root.mkdir()
            (root / "pairs.jsonl").write_text("", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                PairRecorder(root)

    def test_allows_unrelated_and_hidden_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            (root / "capture.json").write_text("{}", encoding="utf-8")
            (root / "frames" / ".DS_Store").write_bytes(b"junk")
            with PairRecorder(root) as rec:
                rec.add(_img(1), _img(2), 0, 0)
            self.assertEqual(len(PairReplay(root)), 1)
            # 隐藏文件不应阻止 resume
            with PairRecorder(root, resume=True) as rec:
                self.assertEqual(rec.resumed_pairs, 1)
                r = rec.add(_img(1), _img(2), 0, 0)
                self.assertEqual(r.seq, 1)

    def test_resume_continues_after_max_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root) as rec:
                rec.add(_img(1), _img(2), 10, 20, pair_id=5, seq=3)
            with PairRecorder(root, resume=True) as rec:
                self.assertEqual(rec.resumed_pairs, 1)
                self.assertEqual((rec.next_pair_id, rec.next_seq), (6, 4))
                r = rec.add(_img(3), _img(4), 30, 40)
                self.assertEqual((r.pair_id, r.seq), (6, 4))
                self.assertEqual(r.left_path, "frames/000004_left.png")
            replay = PairReplay(root)
            self.assertEqual([p.pair_id for p, _, _ in replay], [5, 6])
            self.assertEqual([p.seq for p, _, _ in replay], [3, 4])

    def test_resume_with_empty_index_starts_from_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            (root / "pairs.jsonl").write_text("\n", encoding="utf-8")
            with PairRecorder(root, resume=True) as rec:
                self.assertEqual(rec.resumed_pairs, 0)
                self.assertEqual((rec.next_pair_id, rec.next_seq), (0, 0))
                r = rec.add(_img(1), _img(2), 0, 0)
                self.assertEqual(r.seq, 0)

    def test_resume_rejects_frames_without_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            (root / "frames" / "000000_left.png").write_bytes(b"x")
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("缺少 pairs.jsonl", str(cm.exception))

    def test_resume_rejects_corrupt_index_without_touching_files(self):
        bad_indexes = [
            "{bad json\n",
            "[]\n",
            json.dumps({"pair_id": 0, "seq": 0}) + "\n",
            json.dumps({"pair_id": "0", "seq": 0, "ts_left_ns": 0, "ts_right_ns": 0,
                        "left": "frames/000000_left.png", "right": "frames/000000_right.png"}) + "\n",
            json.dumps({"pair_id": 0, "seq": 0, "ts_left_ns": -1, "ts_right_ns": 0,
                        "left": "frames/000000_left.png", "right": "frames/000000_right.png"}) + "\n",
            json.dumps({"pair_id": 0, "seq": 0, "ts_left_ns": 0, "ts_right_ns": 0,
                        "left": "../escape.png", "right": "frames/000000_right.png"}) + "\n",
        ]
        for text in bad_indexes:
            with self.subTest(text=text):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "rec"
                    (root / "frames").mkdir(parents=True)
                    (root / "pairs.jsonl").write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError) as cm:
                        PairRecorder(root, resume=True)
                    self.assertIn("无法续写", str(cm.exception))

    def test_resume_rejects_duplicate_ids_and_bad_types(self):
        base = {"pair_id": 0, "seq": 0, "ts_left_ns": 0, "ts_right_ns": 1,
                "left": "frames/000000_left.png", "right": "frames/000000_right.png"}
        cases = [
            base,
            {**base, "pair_id": 1},
            {**base, "pair_id": True, "seq": 2},
            {**base, "pair_id": 1.0, "seq": 2},
            {**base, "seq": -1, "pair_id": 1},
            {**base, "left": "/abs.png", "pair_id": 1},
        ]
        # 前两种：单行本身合法，分别重复 pair_id / seq；其余为坏类型/负值/绝对路径
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            for i in range(2):
                for side in ("left", "right"):
                    (root / "frames" / f"{i:06d}_{side}.png").write_bytes(b"x")
            (root / "pairs.jsonl").write_text(
                json.dumps(base) + "\n" + json.dumps({**base, "seq": 1}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("pair_id 重复", str(cm.exception))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            (root / "frames").mkdir(parents=True)
            for i in range(2):
                for side in ("left", "right"):
                    (root / "frames" / f"{i:06d}_{side}.png").write_bytes(b"x")
            (root / "pairs.jsonl").write_text(
                json.dumps(base) + "\n" + json.dumps({**base, "pair_id": 1}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("seq 重复", str(cm.exception))
        for line in cases[2:]:
            with self.subTest(line=line):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "rec"
                    (root / "frames").mkdir(parents=True)
                    (root / "frames" / "000000_left.png").write_bytes(b"x")
                    (root / "frames" / "000000_right.png").write_bytes(b"x")
                    (root / "pairs.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        PairRecorder(root, resume=True)

    def test_resume_rejects_missing_referenced_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec")
            (root / "frames" / "000001_right.png").unlink()
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("帧文件缺失", str(cm.exception))

    def test_resume_rejects_stray_frame_and_missing_frames_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec")
            (root / "frames" / "999999_left.png").write_bytes(b"x")
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("索引外文件", str(cm.exception))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            root.mkdir()
            (root / "pairs.jsonl").write_text(
                json.dumps({"pair_id": 0, "seq": 0, "ts_left_ns": 0, "ts_right_ns": 0,
                            "left": "frames/000000_left.png", "right": "frames/000000_right.png"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as cm:
                PairRecorder(root, resume=True)
            self.assertIn("缺少 frames/", str(cm.exception))

    def test_add_duplicate_ids_and_existing_frames_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec", count=1)
            before_frame = (root / "frames" / "000000_left.png").read_bytes()
            before_index = (root / "pairs.jsonl").read_text(encoding="utf-8")
            with PairRecorder(root, resume=True) as rec:
                with self.assertRaises(FileExistsError):
                    rec.add(_img(99), _img(99), 0, 0, pair_id=0, seq=1)
                with self.assertRaises(FileExistsError):
                    rec.add(_img(99), _img(99), 0, 0, pair_id=1, seq=0)
                self.assertEqual((rec.next_pair_id, rec.next_seq), (1, 1))
                self.assertEqual((root / "frames" / "000000_left.png").read_bytes(), before_frame)
                self.assertEqual((root / "pairs.jsonl").read_text(encoding="utf-8"), before_index)
                # 索引未占用的 seq，但帧文件已存在 -> 仍然拒绝覆盖
                (root / "frames" / "000001_left.png").write_bytes(b"occupied")
                with self.assertRaises(FileExistsError):
                    rec.add(_img(99), _img(99), 0, 0)
                self.assertEqual((root / "frames" / "000001_left.png").read_bytes(), b"occupied")
                self.assertFalse((root / "frames" / "000001_right.png").exists())

    def test_add_rejects_negative_and_non_int_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root) as rec:
                bad_calls = [
                    {"pair_id": -1}, {"seq": -1},
                    {"pair_id": True}, {"pair_id": 1.5}, {"pair_id": "1"},
                    {"seq": True}, {"seq": 1.5}, {"seq": "1"},
                    {"ts_left_ns": -1}, {"ts_right_ns": -1},
                    {"ts_left_ns": -0.5}, {"ts_left_ns": True},
                    {"ts_left_ns": 1.5}, {"ts_left_ns": "10"},
                ]
                for override in bad_calls:
                    kwargs = {"pair_id": None, "seq": None, "ts_left_ns": 0, "ts_right_ns": 0}
                    kwargs.update(override)
                    with self.subTest(override=override):
                        with self.assertRaises(ValueError):
                            rec.add(_img(1), _img(2), **kwargs)
                self.assertEqual((rec.next_pair_id, rec.next_seq), (0, 0))
                self.assertEqual(list((root / "frames").iterdir()), [])
                self.assertEqual((root / "pairs.jsonl").read_text(encoding="utf-8"), "")

    def test_add_rolls_back_left_frame_when_right_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            with PairRecorder(root) as rec:
                with self.assertRaises(Exception):
                    rec.add(_img(1), np.zeros((0, 0, 3), dtype=np.uint8), 0, 0)
                self.assertEqual(list((root / "frames").iterdir()), [])
                self.assertEqual((root / "pairs.jsonl").read_text(encoding="utf-8"), "")
                self.assertEqual((rec.next_pair_id, rec.next_seq), (0, 0))
                r = rec.add(_img(1), _img(2), 0, 0)
                self.assertEqual((r.pair_id, r.seq), (0, 0))
                self.assertEqual(len(list((root / "frames").iterdir())), 2)

    def test_add_rolls_back_frames_when_index_write_fails(self):
        class FailingIndex:
            closed = False

            def write(self, _text):
                raise OSError("disk full")

            def flush(self):
                pass

            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rec"
            rec = PairRecorder(root)
            fake = FailingIndex()
            real = rec._index
            rec._index = fake
            try:
                with self.assertRaises(OSError):
                    rec.add(_img(1), _img(2), 0, 0)
            finally:
                rec._index = real
                rec.close()
            self.assertEqual(list((root / "frames").iterdir()), [])
            self.assertEqual((root / "pairs.jsonl").read_text(encoding="utf-8"), "")
            self.assertEqual((rec.next_pair_id, rec.next_seq), (0, 0))


class ReplayTest(unittest.TestCase):
    def test_missing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                PairReplay(Path(tmp) / "nope")

    def test_corrupt_index_line_number(self):
        cases = [
            ("{bad\n", "不是合法 JSON"),
            ("[]\n", "必须是 JSON 对象"),
            (json.dumps({"pair_id": 0, "seq": 0}) + "\n", "缺少字段"),
            (json.dumps({"pair_id": True, "seq": 0, "ts_left_ns": 0, "ts_right_ns": 0,
                         "left": "frames/000000_left.png", "right": "frames/000000_right.png"}) + "\n", "必须是整数"),
            (json.dumps({"pair_id": 0, "seq": 0, "ts_left_ns": 0, "ts_right_ns": 0,
                         "left": "frames/000000_left.png", "right": "frames/000000_right.png"}) + "\n" +
             json.dumps({"pair_id": 0, "seq": 1, "ts_left_ns": 0, "ts_right_ns": 0,
                         "left": "frames/000001_left.png", "right": "frames/000001_right.png"}) + "\n", "pair_id 重复"),
        ]
        for text, needle in cases:
            with self.subTest(needle=needle):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "pairs.jsonl").write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError) as cm:
                        PairReplay(root)
                    msg = str(cm.exception)
                    self.assertIn("录制索引损坏", msg)
                    self.assertIn(needle, msg)
                    self.assertIn("pairs.jsonl:", msg)

    def test_blank_lines_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec", count=1)
            with open(root / "pairs.jsonl", "a", encoding="utf-8") as fh:
                fh.write("\n\n")
            self.assertEqual(len(PairReplay(root)), 1)

    def test_missing_frame_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_recording(Path(tmp) / "rec", count=1)
            rec, left_path, right_path = root, "frames/000000_left.png", "frames/000000_right.png"
            (root / left_path).unlink()
            replay = PairReplay(root)
            self.assertEqual(len(replay), 1)
            with self.assertRaises(FileNotFoundError):
                list(replay)
            (root / right_path).unlink()
            with self.assertRaises(FileNotFoundError):
                replay.load(replay.records[0])


if __name__ == "__main__":
    unittest.main()
