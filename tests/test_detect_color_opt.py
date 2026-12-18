"""ColorBlobDetector.detect 优化后的逐项等价、裁剪一致性与边界行为测试。"""
import unittest

import cv2
import numpy as np

from pc.detect.base import Detection
from pc.detect.color import (
    ColorBlobDetector,
    _HUE_BINS,
    _bin_masks,
    _extract_components,
    _nms,
)


def _bgr_for_hue(h: int, s: int = 255, v: int = 255):
    """由精确 HSV 生成一个 BGR 像素（经 HSV->BGR 往返后 H 仍等于 h）。"""
    px = np.array([[[h, s, v]]], np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0].tolist()


def _expected_conf(area: int, w: int, h: int) -> float:
    """与原实现相同的置信度公式。"""
    return float(np.clip(0.35 + 0.6 * min(1.0, area / (0.03 * w * h)), 0.0, 0.99))


def _reference_detect(det: ColorBlobDetector, bgr: np.ndarray):
    """优化前的 detect 实现，作为逐项等价的 oracle。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat_ok = (hsv[:, :, 1] >= det.sat_min) & (hsv[:, :, 2] >= det.val_min)
    kernel = np.ones((3, 3), np.uint8)
    min_area = det.min_area_ratio * w * h

    candidates = []
    for lo, hi in _HUE_BINS:
        hue_ok = (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] < hi)
        mask = (sat_ok & hue_ok).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < min_area or bw < 8 or bh < 8:
                continue
            conf = float(np.clip(0.35 + 0.6 * min(1.0, area / (0.03 * w * h)), 0.0, 0.99))
            candidates.append((float(x), float(y), float(x + bw - 1), float(y + bh - 1), conf))

    kept = _nms(candidates)
    out = [
        Detection(det.class_name, (x1, y1, x2, y2), conf)
        for x1, y1, x2, y2, conf in kept
    ]
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out


def _summary(detections):
    """(class_name, bbox, confidence) 逐项记录，同时覆盖 extra。"""
    return [
        (d.class_name, tuple(d.bbox_xyxy), float(d.confidence), tuple(sorted(d.extra.items())))
        for d in detections
    ]


def _full_frame_components(mask: np.ndarray, min_area: float):
    """全图形态学 + 连通域参考实现，用来核对裁剪路径。"""
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area or bw < 8 or bh < 8:
            continue
        out.append((int(x), int(y), int(bw), int(bh), int(area)))
    return out


def _norm_components(components):
    return [(int(x), int(y), int(w), int(h), int(a)) for x, y, w, h, a in components]


def _legacy_masks(hsv: np.ndarray, sat_min: int, val_min: int):
    sat_ok = (hsv[:, :, 1] >= sat_min) & (hsv[:, :, 2] >= val_min)
    masks = []
    for lo, hi in _HUE_BINS:
        hue_ok = (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] < hi)
        masks.append((sat_ok & hue_ok).astype(np.uint8) * 255)
    return masks


class TestMaskEquivalence(unittest.TestCase):
    """验证 inRange/LUT 掩码与旧 numpy 公式逐像素一致。"""

    def setUp(self):
        # H 覆盖 0..179 全范围；S/V 取各阈值边界附近与极值，交叉组合。
        s_vals = [0, 1, 44, 45, 46, 79, 80, 81, 127, 254, 255]
        v_vals = [0, 1, 44, 45, 46, 79, 80, 81, 127, 254, 255]
        sv = [(s, v) for s in s_vals for v in v_vals]
        hsv = np.empty((180, len(sv), 3), np.uint8)
        hsv[:, :, 0] = np.arange(180, dtype=np.uint8)[:, None]
        hsv[:, :, 1] = np.array([s for s, _ in sv], np.uint8)[None, :]
        hsv[:, :, 2] = np.array([v for _, v in sv], np.uint8)[None, :]
        self.hsv = hsv

    def test_inrange_matches_legacy_formula_per_bin(self):
        for sat, val in [(80, 45), (0, 0), (1, 1), (45, 80), (254, 255), (255, 255)]:
            legacy = _legacy_masks(self.hsv, sat, val)
            for (lo, hi), old in zip(_HUE_BINS, legacy):
                new = cv2.inRange(self.hsv, (lo, sat, val), (hi - 1, 255, 255))
                self.assertEqual(new.dtype, np.uint8)
                self.assertTrue(np.array_equal(old, new), msg=f"sat={sat} val={val} bin=({lo},{hi})")
                self.assertTrue(set(np.unique(new)).issubset({0, 255}))

    def test_bin_masks_match_legacy_formula(self):
        for sat, val in [
            (80, 45),
            (0, 0),
            (1, 1),
            (45, 80),
            (254, 255),
            (255, 255),
            (-5, 0),
            (300, 45),
            (80, 300),
            (-1000, -1000),
            (1000, 1000),
        ]:
            legacy = _legacy_masks(self.hsv, sat, val)
            got = _bin_masks(self.hsv, sat, val)
            if sat > 255 or val > 255:
                self.assertEqual(got, [])
                self.assertTrue(all(not np.any(m) for m in legacy))
                continue
            self.assertEqual(len(got), len(_HUE_BINS))
            for idx, (old, new) in enumerate(zip(legacy, got)):
                self.assertEqual(new.dtype, np.uint8)
                self.assertTrue(
                    np.array_equal(old, new),
                    msg=f"sat={sat} val={val} bin={idx}",
                )

    def test_hue_bin_boundaries_and_red_wrap(self):
        hues = [0, 11, 12, 27, 28, 47, 48, 84, 85, 109, 110, 139, 140, 159, 160, 179]
        expected_bins = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
        hsv = np.zeros((len(hues), 1, 3), np.uint8)
        hsv[:, 0, 0] = hues
        hsv[:, 0, 1] = 255
        hsv[:, 0, 2] = 255
        masks = _bin_masks(hsv, 80, 45)
        for row, want in enumerate(expected_bins):
            owners = [k for k, m in enumerate(masks) if int(m[row, 0]) == 255]
            self.assertEqual(owners, [want], msg=f"H={hues[row]}")
        # H 不在 0..179（8U HSV 正常不会出现）时不属于任何 bin
        extra = np.zeros((3, 1, 3), np.uint8)
        extra[:, 0, 0] = [180, 200, 255]
        extra[:, 0, 1] = 255
        extra[:, 0, 2] = 255
        masks = _bin_masks(extra, 80, 45)
        for m in masks:
            self.assertEqual(int(np.count_nonzero(m)), 0)


class TestExtractComponents(unittest.TestCase):
    """验证 ROI 裁剪路径与全图路径逐项一致（标签顺序、统计值、边界语义）。"""

    def _check(self, mask, min_area, expected=None):
        got = _norm_components(_extract_components(mask, min_area))
        full = _full_frame_components(mask, min_area)
        self.assertEqual(got, full)
        if expected is not None:
            self.assertEqual(got, expected)

    def test_empty_and_small_masks(self):
        self._check(np.zeros((80, 80), np.uint8), 1.0, [])
        # 3x3 小块经开运算仍是 3x3，但宽高 < 8 被过滤
        m = np.zeros((40, 40), np.uint8)
        m[0:3, 0:3] = 255
        m[20:23, 20:23] = 255
        self._check(m, 0.0, [])
        # 7x7 / 8x8 / 9x9 实心块
        for side, expected in [(7, []), (8, [(0, 0, 8, 8, 64)]), (9, [(0, 0, 9, 9, 81)])]:
            m = np.full((side, side), 255, np.uint8)
            self._check(m, 0.0015 * side * side, expected)
        # 1 行 / 1 列条带高或宽不足 8
        self._check(np.full((1, 20), 255, np.uint8), 0.0, [])
        self._check(np.full((20, 1), 255, np.uint8), 0.0, [])
        # 全图实心：mask 贴四条边，ROI 无余量
        self._check(np.full((80, 80), 255, np.uint8), 0.5, [(0, 0, 80, 80, 6400)])

    def test_components_touching_each_edge(self):
        m = np.zeros((80, 80), np.uint8)
        m[0:12, 0:14] = 255      # 左上角（贴两条边）
        m[8:28, 68:80] = 255     # 右边
        m[68:80, 10:40] = 255    # 底边
        m[30:40, 30:40] = 255    # 内部
        self._check(m, 0.5)
        expected = [
            (0, 0, 14, 12, 168),
            (68, 8, 12, 20, 240),
            (30, 30, 10, 10, 100),
            (10, 68, 30, 12, 360),
        ]
        got = _norm_components(_extract_components(m, 0.5))
        self.assertEqual(got, expected)
        # 距边界 1px 的块（互不接触）走带 1px 零余量的裁剪路径
        m = np.zeros((60, 60), np.uint8)
        m[1:13, 1:13] = 255
        m[47:59, 47:59] = 255
        self._check(m, 0.5, [(1, 1, 12, 12, 144), (47, 47, 12, 12, 144)])

    def test_label_order_is_raster_order(self):
        m = np.zeros((100, 100), np.uint8)
        m[60:72, 10:22] = 255    # 第一行出现的位置较晚
        m[10:22, 60:72] = 255
        m[10:22, 10:22] = 255
        m[70:82, 70:82] = 255
        expected = [(10, 10, 12, 12, 144), (60, 10, 12, 12, 144), (10, 60, 12, 12, 144), (70, 70, 12, 12, 144)]
        self._check(m, 0.5, expected)

    def test_border_effects_match_full_frame(self):
        # 贴边/角落的 3x3 小块在开运算下与全图一致（边界不参与腐蚀）
        cases = []
        m = np.zeros((20, 20), np.uint8)
        m[0:3, 0:3] = 255
        cases.append(m)
        m = np.zeros((20, 20), np.uint8)
        m[0:3, 17:20] = 255
        cases.append(m)
        m = np.zeros((20, 20), np.uint8)
        m[17:20, 0:3] = 255
        m[17:20, 17:20] = 255
        cases.append(m)
        m = np.zeros((20, 20), np.uint8)
        m[:, 0] = 255
        m[:, -1] = 255
        cases.append(m)
        m = np.zeros((20, 20), np.uint8)
        m[0, :] = 255
        m[-1, :] = 255
        cases.append(m)
        for mask in cases:
            for min_area in (0.0, 0.5, 200.0):
                self._check(mask, min_area)

    def test_min_area_nan_and_inf_like_reference(self):
        m = np.zeros((30, 30), np.uint8)
        m[5:20, 5:20] = 255
        m[22:28, 22:28] = 255  # 6x6，尺寸过滤
        nan_comps = _norm_components(_extract_components(m, float("nan")))
        self.assertEqual(nan_comps, _full_frame_components(m, float("nan")))
        self.assertEqual(nan_comps, [(5, 5, 15, 15, 225)])
        self.assertEqual(_norm_components(_extract_components(m, float("inf"))), [])
        self.assertEqual(_norm_components(_extract_components(m, -1.0)), [(5, 5, 15, 15, 225)])

    def test_random_masks_match_full_frame(self):
        rng = np.random.default_rng(20261218)
        for t in range(120):
            h, w = int(rng.integers(1, 41)), int(rng.integers(1, 41))
            p = float(rng.uniform(0.0, 0.9))
            mask = (rng.random((h, w)) < p).astype(np.uint8) * 255
            if t % 6 == 0:
                mask[:] = 0
                y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
                mask[y0:, x0:] = 255  # 贴边实心块
            if t % 11 == 0:
                mask[:] = 255
            if t % 13 == 0:
                mask[:] = 0
                mask[0, :] = mask[-1, :] = 255
                mask[:, 0] = mask[:, -1] = 255
            for min_area in (0.0015 * h * w, 0.0, 1e9):
                self._check(mask, min_area)


class TestDetectBehavior(unittest.TestCase):
    def setUp(self):
        self.det = ColorBlobDetector()

    def _assert_same_as_reference(self, img, det=None):
        det = self.det if det is None else det
        got = _summary(det.detect(img))
        self.assertEqual(got, _summary(_reference_detect(det, img)))
        return got

    def test_empty_images(self):
        images = [
            np.zeros((64, 64, 3), np.uint8),
            np.full((64, 64, 3), 255, np.uint8),
            np.full((64, 64, 3), (128, 128, 128), np.uint8),  # 灰：S=0，不满足 sat_min
            np.zeros((37, 53, 3), np.uint8),
        ]
        for img in images:
            for params in [dict(), dict(sat_min=0, val_min=0), dict(min_area_ratio=0.0)]:
                det = ColorBlobDetector(**params)
                got = self._assert_same_as_reference(img, det)
                if params.get("sat_min", 80) > 0:
                    self.assertEqual(got, [])

    def test_small_images(self):
        rng = np.random.default_rng(7)
        for h, w in [(1, 1), (1, 8), (8, 1), (2, 2), (3, 5), (7, 7), (8, 8), (9, 9), (15, 15)]:
            rand_img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            solid = np.tile(np.array(_bgr_for_hue(66), np.uint8), (h, w, 1))
            for img in (rand_img, solid):
                self._assert_same_as_reference(img)
        # 8x8 是能通过 bw>=8 & bh>=8 的最小尺寸；7x7 必然为空
        img8 = np.zeros((8, 8, 3), np.uint8)
        img8[:, :] = _bgr_for_hue(66)
        self.assertEqual(
            self._assert_same_as_reference(img8),
            [("object", (0.0, 0.0, 7.0, 7.0), _expected_conf(64, 8, 8), ())],
        )
        img7 = np.zeros((7, 7, 3), np.uint8)
        img7[:, :] = _bgr_for_hue(66)
        self.assertEqual(self._assert_same_as_reference(img7), [])

    def test_edge_touching_objects(self):
        img = np.zeros((64, 64, 3), np.uint8)
        img[0:12, 0:12] = _bgr_for_hue(6)      # 左上角，贴顶边和左边
        img[10:30, 52:64] = _bgr_for_hue(66)   # 贴右边
        img[52:64, 10:40] = _bgr_for_hue(125)  # 贴底边
        img[20:34, 20:34] = _bgr_for_hue(97)   # 内部块
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            got,
            [
                ("object", (0.0, 0.0, 11.0, 11.0), _expected_conf(144, 64, 64), ()),
                ("object", (52.0, 10.0, 63.0, 29.0), _expected_conf(240, 64, 64), ()),
                ("object", (20.0, 20.0, 33.0, 33.0), _expected_conf(196, 64, 64), ()),
                ("object", (10.0, 52.0, 39.0, 63.0), _expected_conf(360, 64, 64), ()),
            ],
        )
        # 1px 贴边细条被 3x3 开运算移除；角落 3x3 块被尺寸过滤
        strip = np.zeros((30, 30, 3), np.uint8)
        strip[:, 0] = _bgr_for_hue(66)
        strip[10, 10:20] = _bgr_for_hue(6)
        self.assertEqual(self._assert_same_as_reference(strip), [])
        tiny = np.zeros((30, 30, 3), np.uint8)
        tiny[0:3, 0:3] = _bgr_for_hue(66)
        tiny[0:3, 27:30] = _bgr_for_hue(6)
        self.assertEqual(self._assert_same_as_reference(tiny), [])
        # 距边界 1px 的块：裁剪会保留 1px 零余量，结果须与全图一致
        near = np.zeros((40, 40, 3), np.uint8)
        near[1:13, 1:13] = _bgr_for_hue(66)
        got = self._assert_same_as_reference(near)
        self.assertEqual(
            got,
            [("object", (1.0, 1.0, 12.0, 12.0), _expected_conf(144, 40, 40), ())],
        )

    def test_multiple_hue_bins(self):
        img = np.zeros((160, 320, 3), np.uint8)
        hues = [6, 20, 38, 66, 97, 125, 150, 170]  # 依次落在 8 个 hue bin 中
        for i, hue in enumerate(hues):
            x = 8 + i * 38
            img[8:32, x : x + 24] = _bgr_for_hue(hue)
        got = self._assert_same_as_reference(img)
        self.assertEqual(len(got), 8)
        self.assertEqual(
            [bbox for _, bbox, _, _ in got],
            [(float(8 + i * 38), 8.0, float(31 + i * 38), 31.0) for i in range(8)],
        )
        self.assertEqual([conf for _, _, conf, _ in got], [_expected_conf(576, 320, 160)] * 8)
        # 相邻的不同 bin 颜色不会被粘成一个框：H=11/12 跨 bin0/bin1；H=0/179 覆盖红色跨 0
        for hue_a, hue_b in [(11, 12), (0, 179)]:
            im = np.zeros((48, 48, 3), np.uint8)
            im[10:22, 10:22] = _bgr_for_hue(hue_a)
            im[10:22, 22:34] = _bgr_for_hue(hue_b)
            got = self._assert_same_as_reference(im)
            self.assertEqual(
                [bbox for _, bbox, _, _ in got],
                [(10.0, 10.0, 21.0, 21.0), (22.0, 10.0, 33.0, 21.0)],
            )

    def test_connectivity_and_opening(self):
        # 8 连通：对角相邻的两块并成一个连通域
        img = np.zeros((48, 48, 3), np.uint8)
        img[10:18, 10:18] = _bgr_for_hue(66)
        img[18:26, 18:26] = _bgr_for_hue(66)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            got,
            [("object", (10.0, 10.0, 25.0, 25.0), _expected_conf(128, 48, 48), ())],
        )
        # 1px 间隙：断开为两个组件；NMS 下 IoU=0，都保留
        img = np.zeros((48, 48, 3), np.uint8)
        img[10:18, 10:18] = _bgr_for_hue(66)
        img[10:18, 19:27] = _bgr_for_hue(66)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            [bbox for _, bbox, _, _ in got],
            [(10.0, 10.0, 17.0, 17.0), (19.0, 10.0, 26.0, 17.0)],
        )
        self.assertEqual([conf for _, _, conf, _ in got], [_expected_conf(64, 48, 48)] * 2)
        # 2px 细桥被 3x3 开运算断开，两块各自成域
        img = np.zeros((48, 60, 3), np.uint8)
        img[10:22, 10:22] = _bgr_for_hue(66)
        img[10:22, 30:42] = _bgr_for_hue(66)
        img[15:17, 22:30] = _bgr_for_hue(66)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            [bbox for _, bbox, _, _ in got],
            [(10.0, 10.0, 21.0, 21.0), (30.0, 10.0, 41.0, 21.0)],
        )
        self.assertEqual([conf for _, _, conf, _ in got], [_expected_conf(144, 48, 60)] * 2)

    def test_confidence_order_and_nms_behavior(self):
        # 置信度按面积递增；输出按 confidence 降序
        img = np.zeros((200, 200, 3), np.uint8)
        img[10:40, 10:40] = _bgr_for_hue(66)     # 30x30, area=900
        img[10:30, 100:120] = _bgr_for_hue(66)   # 20x20, area=400
        img[10:20, 150:160] = _bgr_for_hue(66)   # 10x10, area=100
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            [bbox for _, bbox, _, _ in got],
            [(10.0, 10.0, 39.0, 39.0), (100.0, 10.0, 119.0, 29.0), (150.0, 10.0, 159.0, 19.0)],
        )
        self.assertEqual(
            [conf for _, _, conf, _ in got],
            [_expected_conf(900, 200, 200), _expected_conf(400, 200, 200), _expected_conf(100, 200, 200)],
        )
        # 后一个 bin 面积更大/置信度更高，NMS 先保留它并抑制先出现的红块：
        # 绿框 40x40 面积 816，红内块 28x28 面积 784，IoU=784/1600=0.49 >= 0.45。
        img = np.zeros((200, 200, 3), np.uint8)
        img[40:80, 40:80] = _bgr_for_hue(66)
        img[46:74, 46:74] = _bgr_for_hue(6)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            got,
            [("object", (40.0, 40.0, 79.0, 79.0), _expected_conf(816, 200, 200), ())],
        )
        # 先出现的红框面积 816/置信度更高，保留红框并抑制绿内块
        img = np.zeros((200, 200, 3), np.uint8)
        img[40:80, 40:80] = _bgr_for_hue(6)
        img[46:74, 46:74] = _bgr_for_hue(66)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            got,
            [("object", (40.0, 40.0, 79.0, 79.0), _expected_conf(816, 200, 200), ())],
        )
        # 包围盒重叠但 IoU=900/2500=0.36 < 0.45：两个都保留
        img = np.zeros((160, 160, 3), np.uint8)
        img[40:90, 40:90] = _bgr_for_hue(6)
        img[45:85, 45:85] = _bgr_for_hue(66)
        img[50:80, 50:80] = _bgr_for_hue(6)
        got = self._assert_same_as_reference(img)
        self.assertEqual(
            [bbox for _, bbox, _, _ in got],
            [(40.0, 40.0, 89.0, 89.0), (50.0, 50.0, 79.0, 79.0)],
        )

    def test_nms_threshold_strict_and_stable_order(self):
        # 分数相同保持输入顺序（稳定排序）
        same = [(0.0, 0.0, 10.0, 10.0, 0.5), (20.0, 0.0, 30.0, 10.0, 0.5)]
        self.assertEqual(_nms(same), same)
        # 分数高者在前
        kept = _nms([(0.0, 0.0, 10.0, 10.0, 0.5), (0.0, 0.0, 10.0, 10.0, 0.9)])
        self.assertEqual(kept, [(0.0, 0.0, 10.0, 10.0, 0.9)])
        # IoU 恰好 0.45：条件是严格 < iou_thr，因此被抑制
        kept = _nms([(0.0, 0.0, 10.0, 10.0, 0.9), (0.0, 0.0, 10.0, 4.5, 0.8)])
        self.assertEqual(kept, [(0.0, 0.0, 10.0, 10.0, 0.9)])
        # IoU 0.44 略低于阈值：都保留
        kept = _nms([(0.0, 0.0, 10.0, 10.0, 0.9), (0.0, 0.0, 10.0, 4.4, 0.8)])
        self.assertEqual(len(kept), 2)

    def test_random_images_match_reference(self):
        rng = np.random.default_rng(20261218)
        params_list = [
            dict(),
            dict(min_area_ratio=0.0005),
            dict(sat_min=10, val_min=10),
            dict(sat_min=250, val_min=250),
            dict(class_name="box"),
        ]
        for t in range(24):
            h, w = int(rng.integers(8, 81)), int(rng.integers(8, 81))
            img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            if t % 3 == 0:
                img[:] = rng.integers(0, 256, 3, dtype=np.uint8)
            if t % 4 == 0:
                bh = min(int(rng.integers(8, max(9, h))), h)
                bw = min(int(rng.integers(8, max(9, w))), w)
                y0 = int(rng.integers(0, h - bh + 1))
                x0 = int(rng.integers(0, w - bw + 1))
                img[y0 : y0 + bh, x0 : x0 + bw] = _bgr_for_hue(int(rng.integers(0, 180)))
            for params in params_list:
                det = ColorBlobDetector(**params)
                self.assertEqual(
                    _summary(det.detect(img)),
                    _summary(_reference_detect(det, img)),
                    msg=f"image={t} shape={img.shape} params={params}",
                )

    def test_threshold_edges_match_reference(self):
        img = np.zeros((64, 64, 3), np.uint8)
        img[8:24, 8:24] = _bgr_for_hue(66)
        img[30:46, 36:52] = _bgr_for_hue(6)
        params_list = [
            dict(sat_min=-5, val_min=0),
            dict(sat_min=0, val_min=-5),
            dict(sat_min=255, val_min=255),
            dict(sat_min=256, val_min=0),
            dict(sat_min=300, val_min=0),
            dict(sat_min=0, val_min=300),
            dict(sat_min=10**12, val_min=0),
            dict(sat_min=0, val_min=10**12),
            dict(min_area_ratio=0.0),
            dict(min_area_ratio=1.0),
            dict(min_area_ratio=float("inf")),
            dict(min_area_ratio=float("nan")),
            dict(min_area_ratio=-1.0),
        ]
        for params in params_list:
            det = ColorBlobDetector(**params)
            self.assertEqual(
                _summary(det.detect(img)),
                _summary(_reference_detect(det, img)),
                msg=f"params={params}",
            )
        # 阈值语义与旧 numpy 比较一致
        self.assertEqual(ColorBlobDetector(sat_min=300).detect(img), [])
        self.assertEqual(ColorBlobDetector(val_min=300).detect(img), [])
        self.assertEqual(ColorBlobDetector(sat_min=10**12).detect(img), [])
        self.assertEqual(ColorBlobDetector(min_area_ratio=float("inf")).detect(img), [])
        self.assertEqual(
            _summary(ColorBlobDetector(sat_min=-5).detect(img)),
            _summary(ColorBlobDetector(sat_min=0).detect(img)),
        )
        got = ColorBlobDetector(min_area_ratio=float("nan")).detect(img)
        self.assertGreaterEqual(len(got), 2)

    def test_non_uint8_fallback_matches_reference(self):
        # float32 HSV 的 H∈[0,360)、S/V∈[0,1]，走原实现分支
        base = np.zeros((40, 40, 3), np.float32)
        base[8:28, 8:28] = (0.0, 1.0, 0.0)  # 绿，H≈120
        for params in [dict(sat_min=0, val_min=0), dict(sat_min=0, val_min=0, min_area_ratio=0.0005), dict()]:
            det = ColorBlobDetector(**params)
            got = _summary(det.detect(base))
            self.assertEqual(got, _summary(_reference_detect(det, base)), msg=str(params))
        got = ColorBlobDetector(sat_min=0, val_min=0).detect(base)
        self.assertGreaterEqual(len(got), 1)

        # uint8 的 BGRA / 非连续视图仍走快速路径，结果一致
        u8 = np.zeros((48, 48, 3), np.uint8)
        u8[10:30, 10:30] = _bgr_for_hue(66)
        u8[25:40, 25:40] = _bgr_for_hue(6)
        bgra = np.dstack([u8, np.full((48, 48, 1), 128, np.uint8)])
        noncontig = np.repeat(np.repeat(u8, 2, axis=0), 2, axis=1)[::2, ::2]
        for img in (bgra, noncontig, u8[::-1, ::-1]):
            self.assertEqual(
                _summary(self.det.detect(img)),
                _summary(_reference_detect(self.det, img)),
            )

    def test_invalid_inputs_validate_at_entry(self):
        # 入口显式校验：不支持的 dtype/形状抛 ValueError；空图返回 []。
        for img in [
            np.zeros((20, 20, 3), np.uint16),
            np.zeros((20, 20, 3), np.float64),
            np.zeros((20, 20), np.uint8),
            np.zeros((20, 20, 1), np.uint8),
        ]:
            with self.assertRaises(cv2.error):
                _reference_detect(self.det, img)
            with self.assertRaises(ValueError):
                self.det.detect(img)
        for img in [
            np.zeros((0, 0, 3), np.uint8),
            np.zeros((0, 20, 3), np.uint8),
        ]:
            with self.assertRaises(cv2.error):
                _reference_detect(self.det, img)
            self.assertEqual(self.det.detect(img), [])
        empty_f32 = np.zeros((20, 0, 4), np.float32)
        self.assertEqual(self.det.detect(empty_f32), [])
        with self.assertRaises(cv2.error):
            _reference_detect(self.det, empty_f32)


if __name__ == "__main__":
    unittest.main()
