import math
import unittest

import numpy as np

from shared.stats import (
    abs_error_stats,
    fmt,
    iqr,
    markdown_table,
    signed_error_stats,
    summarize,
)


class SummarizeTest(unittest.TestCase):
    def test_empty_and_generator(self):
        out = summarize(iter([]))
        self.assertEqual(out["n"], 0)
        for key in ("mean", "std", "median", "p25", "p75", "p90", "p95", "min", "max"):
            self.assertIsNone(out[key], key)
        gen = (x for x in [1.0, 2.0, 3.0, 4.0])
        got = summarize(gen)
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(got["n"], 4)
        self.assertIsInstance(got["n"], int)
        self.assertAlmostEqual(got["mean"], float(arr.mean()))
        self.assertAlmostEqual(got["std"], float(arr.std(ddof=1)))
        self.assertAlmostEqual(got["median"], 2.5)
        self.assertAlmostEqual(got["min"], 1.0)
        self.assertAlmostEqual(got["max"], 4.0)

    def test_filters_non_finite(self):
        got = summarize([math.nan, 1.0, math.inf, -math.inf, 3.0])
        self.assertEqual(got["n"], 2)
        self.assertAlmostEqual(got["mean"], 2.0)
        self.assertAlmostEqual(got["std"], math.sqrt(2.0))
        self.assertEqual(summarize([math.nan, math.inf])["n"], 0)

    def test_single_sample_std_is_zero(self):
        got = summarize([7.0])
        self.assertEqual(got["n"], 1)
        self.assertEqual(got["std"], 0.0)
        self.assertEqual(got["mean"], 7.0)

    def test_iqr(self):
        self.assertEqual(iqr([]), 0.0)
        self.assertEqual(iqr([math.nan]), 0.0)
        self.assertEqual(iqr([1.0]), 0.0)
        self.assertAlmostEqual(iqr([1.0, 2.0, 3.0, 4.0]), 1.5)
        self.assertAlmostEqual(iqr([1.0, math.nan, 2.0, 3.0, 4.0, math.inf]), 1.5)


class ErrorStatsTest(unittest.TestCase):
    def test_abs_error_stats_generator_and_filtering(self):
        out = abs_error_stats(x for x in [1.0, 2.0, math.nan, 3.0, math.inf])
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["median"], 2.0)
        self.assertAlmostEqual(out["mean"], 2.0)
        self.assertAlmostEqual(out["max"], 3.0)
        self.assertAlmostEqual(out["rmse"], math.sqrt(14.0 / 3.0))
        self.assertAlmostEqual(out["p90"], float(np.percentile([1.0, 2.0, 3.0], 90)))

    def test_abs_error_stats_empty(self):
        self.assertEqual(abs_error_stats([]), {"n": 0})
        self.assertEqual(abs_error_stats([math.nan, math.inf]), {"n": 0})

    def test_signed_error_stats_single_pass_generator(self):
        gen = (x for x in [1.0, -2.0, 3.0, math.nan])
        out = signed_error_stats(gen)
        arr = np.array([1.0, -2.0, 3.0, math.nan])
        finite = arr[np.isfinite(arr)]
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["bias"], float(finite.mean()))
        self.assertAlmostEqual(out["std"], float(finite.std(ddof=1)))
        self.assertAlmostEqual(out["median"], 2.0)
        self.assertAlmostEqual(out["mean"], 2.0)
        # 生成器只被消费一次：再次迭代为空，若实现多次 list() 会丢数据
        self.assertEqual(list(gen), [])

    def test_signed_error_stats_degenerate(self):
        self.assertEqual(signed_error_stats([]), {"n": 0})
        self.assertEqual(signed_error_stats([math.nan, math.inf]), {"n": 0})
        one = signed_error_stats([-5.0])
        self.assertEqual(one["n"], 1)
        self.assertAlmostEqual(one["bias"], -5.0)
        self.assertEqual(one["std"], 0.0)
        self.assertAlmostEqual(one["mean"], 5.0)


class FormatTest(unittest.TestCase):
    def test_none_and_bool_are_not_int(self):
        self.assertEqual(fmt(None), "—")
        self.assertEqual(fmt(True), "True")
        self.assertEqual(fmt(False), "False")
        self.assertEqual(fmt(np.bool_(True)), "True")
        self.assertEqual(fmt(np.bool_(False)), "False")

    def test_integers(self):
        self.assertEqual(fmt(5), "5")
        self.assertEqual(fmt(-12), "-12")
        self.assertEqual(fmt(np.int64(7)), "7")

    def test_floats(self):
        self.assertEqual(fmt(0.0), "0.000")
        self.assertEqual(fmt(1.23456), "1.235")
        self.assertEqual(fmt(1.23456, digits=2), "1.23")
        self.assertEqual(fmt(-0.5, digits=1), "-0.5")
        self.assertEqual(fmt(np.float64(2.5)), "2.500")
        self.assertEqual(fmt(1e-5), "1.000e-05")
        self.assertEqual(fmt(-1e-5), "-1.000e-05")
        for bad in (math.nan, math.inf, -math.inf, np.float64("nan")):
            with self.subTest(bad=bad):
                self.assertEqual(fmt(bad), "—")

    def test_other_values_stringify(self):
        self.assertEqual(fmt("abc"), "abc")
        self.assertEqual(fmt([1, 2]), "[1, 2]")


class MarkdownTableTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(markdown_table([], ["a"]), "_（无数据）_\n")

    def test_escapes_pipe_and_none(self):
        rows = [{"name": "a|b", "value": None}, {"name": "c"}]
        out = markdown_table(rows, ["name", "value"])
        self.assertEqual(
            out,
            "| name | value |\n|---|---|\n| a\\|b | — |\n| c |  |\n",
        )

    def test_header_cells_also_escape(self):
        out = markdown_table([{"a|b": 1}], ["a|b"])
        self.assertTrue(out.splitlines()[0].startswith("| a\\|b |"))
        self.assertIn("| 1 |", out)


if __name__ == "__main__":
    unittest.main()
