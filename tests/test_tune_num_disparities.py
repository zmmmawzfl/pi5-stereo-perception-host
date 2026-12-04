"""numDisparities 离线扫描工具的纯逻辑测试。"""
import unittest

from tools.tune_num_disparities import parse_candidates, recommend


class TuneNumDisparitiesTest(unittest.TestCase):
    def test_parse_deduplicates_and_sorts(self):
        self.assertEqual(parse_candidates("112, 80, 96, 80"), [80, 96, 112])

    def test_parse_rejects_non_multiple_of_16(self):
        with self.assertRaises(ValueError):
            parse_candidates("80,90")

    def test_recommend_prefers_coverage_then_speed(self):
        results = [
            {"num_disparities": 80, "coverage_mean": 0.30, "wall_ms": {"p50": 45.0}},
            {"num_disparities": 96, "coverage_mean": 0.40, "wall_ms": {"p50": 47.0}},
            {"num_disparities": 112, "coverage_mean": 0.40, "wall_ms": {"p50": 51.0}},
        ]
        self.assertEqual(recommend(results)["num_disparities"], 96)

    def test_recommend_respects_latency_budget(self):
        results = [
            {"num_disparities": 80, "coverage_mean": 0.30, "wall_ms": {"p50": 45.0}},
            {"num_disparities": 96, "coverage_mean": 0.40, "wall_ms": {"p50": 47.0}},
        ]
        self.assertEqual(recommend(results, max_ms=46.0)["num_disparities"], 80)
        self.assertIsNone(recommend(results, max_ms=40.0))


if __name__ == "__main__":
    unittest.main()
