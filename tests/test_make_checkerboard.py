"""tools.make_checkerboard 的尺寸计算。"""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools.make_checkerboard import PAGES_MM, board_extent_mm, main, mm_to_px, page_px


class TestGeometry(unittest.TestCase):
    def test_extent_9x6_30mm(self):
        # 9x6 内角点 -> 10x7 格；1 格白边 -> 12x9 格
        w, h = board_extent_mm(9, 6, 30.0, margin_squares=1.0)
        self.assertAlmostEqual(w, 360.0)
        self.assertAlmostEqual(h, 270.0)

    def test_extent_fits_a3(self):
        w, h = board_extent_mm(9, 6, 30.0)
        page_w, page_h = PAGES_MM["a3"]
        self.assertLess(w, page_w)
        self.assertLess(h, page_h)

    def test_25mm_fits_a4_with_half_margin(self):
        # 30 mm 方格 + 1 格白边在 A4 上放不下（300 > 297），25 mm + 半格白边可以
        w, h = board_extent_mm(9, 6, 25.0, margin_squares=0.5)
        page_w, page_h = PAGES_MM["a4"]
        self.assertLess(w, page_w)
        self.assertLess(h, page_h)
        with self.assertRaises(ValueError):
            from tools.make_checkerboard import render
            render(9, 6, 25.0, "a4", margin_squares=1.0)

    def test_px_roundtrip(self):
        self.assertAlmostEqual(mm_to_px(25.4, 300), 300.0)
        self.assertEqual(page_px("a4", 300), (3508, 2480))


class TestCli(unittest.TestCase):
    def test_invalid_arguments_exit_2(self):
        cases = [
            ["--pattern", "9"], ["--pattern", "2x2"],
            ["--square-mm", "0"], ["--square-mm", "nan"],
            ["--margin-squares", "-1"], ["--margin-squares", "inf"],
            ["--dpi", "0"], ["--out", ""], ["--out", "   "],
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(extra + ["--out", "x"] if extra[0] != "--out" else extra)
                self.assertEqual(cm.exception.code, 2)

    def test_generates_pdf_and_png(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            out = Path(td) / "sub" / "board"
            code = main(["--dpi", "40", "--out", str(out)])
            self.assertEqual(code, 0)
            pdf = out.with_suffix(".pdf")
            png = out.with_suffix(".png")
            self.assertTrue(pdf.is_file())
            self.assertTrue(png.is_file())
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-1.4"))
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))

    def test_write_failure_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            blocker = Path(td) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            code = main(["--dpi", "40", "--out", str(blocker / "board")])
        self.assertEqual(code, 2)
        self.assertIn("失败", err.getvalue())


if __name__ == "__main__":
    unittest.main()
