"""任务3：cloud_from_result / PointCloud2 打包 / 16UC1 深度的逐字节等价测试。

快速路径不依赖 ROS：用最小 PointCloud2/PointField/Image 假类；任务2 终态
（旧实现）作为参考函数内联保留，逐字节对照 points/colors/msg.data。
"""
from __future__ import annotations

import unittest
from array import array
from types import SimpleNamespace

import numpy as np

from pc.depth.pointcloud import cloud_from_result, colored_pointcloud, voxel_downsample
from pc.fuse.router import FusedDisparity
from pc.ros2 import pointcloud_node
from tests.test_voxel_equivalence import check_pair, reference_voxel

_CALIB = SimpleNamespace(
    focal_px=473.03503804846366,
    baseline_m=0.07999279174338049,
    cx=319.6650505065918,
    cy=241.8822727203369,
)


def _legacy_colored(left_bgr, fused, calib, stride=2, max_depth_m=6.0):
    """任务2 终态的 colored_pointcloud（不含体素化）。"""
    h, w = fused.disp.shape
    f = calib.focal_px
    cx, cy = calib.cx, calib.cy
    ys, xs = np.broadcast_arrays(*np.ogrid[0:h:stride, 0:w:stride])
    disp = fused.disp[::stride, ::stride]
    valid = fused.valid[::stride, ::stride] & (disp > 0)
    Z = f * calib.baseline_m / disp[valid]
    near = Z <= max_depth_m
    keep = np.zeros_like(valid)
    keep[valid] = near
    Z = Z[near]
    X = (xs[keep] - cx) * Z / f
    Y = (ys[keep] - cy) * Z / f
    points = np.stack((X, Y, Z), axis=1, dtype=np.float32)
    colors = left_bgr[::stride, ::stride][keep].reshape(-1, 3)
    return points, colors


def _legacy_cloud(result, calib, stride=2, max_depth_m=6.0, voxel_size_m=0.0):
    points, colors = _legacy_colored(
        result.rectified_left, result.fused, calib, stride, max_depth_m
    )
    if voxel_size_m and voxel_size_m > 0:
        points, colors = reference_voxel(points, colors, voxel_size_m)
    return points, colors


def _make_fused(rng, h, w, valid_frac=0.7):
    disp = rng.uniform(4.0, 90.0, (h, w)).astype(np.float32)
    valid = rng.random((h, w)) < valid_frac
    if h and w:
        # 无效/非正/NaN 视差即使被标 valid 也必须走 disp > 0 过滤
        disp[0, 0] = 0.0
        disp[-1, -1] = -2.0
        disp[0, -1] = np.nan
        disp[-1, 0] = np.inf
        valid[0, 0] = True
        valid[-1, -1] = True
        valid[0, -1] = True
        valid[-1, 0] = True
    return FusedDisparity(
        disp=disp, valid=valid, source=np.zeros((h, w), np.uint8), stats={}
    )


def _make_result(rng, h, w, valid_frac=0.7):
    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return SimpleNamespace(rectified_left=left, fused=_make_fused(rng, h, w, valid_frac))


class ColoredFastPathTest(unittest.TestCase):
    def _compared(self, left, fused, calib, stride, max_depth):
        exp = _legacy_colored(left, fused, calib, stride, max_depth)
        act = colored_pointcloud(
            left, fused, calib, stride=stride, max_depth_m=max_depth, voxel_size_m=0.0
        )
        check_pair(exp, act)
        return act

    def test_matches_legacy_across_shapes_strides_depths(self):
        rng = np.random.default_rng(11)
        for h, w in ((23, 31), (24, 32), (11, 11), (7, 9), (4, 5), (1, 1)):
            for stride in (1, 2, 3, 4, 7):
                for max_depth in (0.8, 3.0, 6.0, 1e9):
                    with self.subTest(h=h, w=w, stride=stride, max_depth=max_depth):
                        left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                        fused = _make_fused(rng, h, w)
                        self._compared(left, fused, _CALIB, stride, max_depth)

    def test_no_valid_pixels_returns_empty(self):
        rng = np.random.default_rng(12)
        for stride in (1, 2, 3):
            for mode in ("invalid", "nonpositive"):
                with self.subTest(stride=stride, mode=mode):
                    left = rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)
                    fused = _make_fused(rng, 13, 17)
                    if mode == "invalid":
                        fused.valid[:] = False
                    else:
                        fused.disp[:] = -1.0
                        fused.disp[3, 4] = 0.0
                    pts, cols = self._compared(left, fused, _CALIB, stride, 6.0)
                    self.assertEqual(pts.shape, (0, 3))
                    self.assertEqual(cols.shape, (0, 3))
                    self.assertEqual(pts.dtype, np.float32)

    def test_noncontiguous_and_odd_left_fall_back_to_legacy(self):
        rng = np.random.default_rng(13)
        h, w = 11, 13
        base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        fused = _make_fused(rng, h, w)
        # 非连续同形状：列反转 / 行反转
        for left in (base[:, ::-1], base[::-1], base[::-1, ::-1]):
            with self.subTest(contig=left.flags["C_CONTIGUOUS"]):
                self.assertFalse(left.flags["C_CONTIGUOUS"])
                self._compared(left, fused, _CALIB, 2, 6.0)
        # 左图比视差图大，但 ceil 后尺寸相同（disp 11x11, left 12x12, stride=2）：
        # 旧 left[::2,::2] 与 keep 形状一致，必须回退，不能按 w 线性索引。
        fused11 = _make_fused(rng, 11, 11)
        bigger = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
        self._compared(bigger, fused11, _CALIB, 2, 6.0)
        # 左图尺寸不匹配到旧实现会报 IndexError，回退后异常类型一致
        bad = rng.integers(0, 256, (12, 14, 3), dtype=np.uint8)
        with self.assertRaises(IndexError):
            _legacy_colored(bad, fused11, _CALIB, 2, 6.0)
        with self.assertRaises(IndexError):
            colored_pointcloud(bad, fused11, _CALIB, stride=2, max_depth_m=6.0)
        # 4 通道左图：旧 reshape(-1,3) 报 ValueError，回退后一致
        rgba = rng.integers(0, 256, (11, 11, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            _legacy_colored(rgba, fused11, _CALIB, 2, 6.0)
        with self.assertRaises(ValueError):
            colored_pointcloud(rgba, fused11, _CALIB, stride=2, max_depth_m=6.0)

    def test_float_left_preserves_dtype_and_values(self):
        rng = np.random.default_rng(14)
        left = rng.normal(size=(9, 10, 3)).astype(np.float32)
        fused = _make_fused(rng, 9, 10)
        exp = _legacy_colored(left, fused, _CALIB, 1, 6.0)
        act = colored_pointcloud(left, fused, _CALIB, stride=1, max_depth_m=6.0, voxel_size_m=0.0)
        check_pair(exp, act)
        self.assertEqual(act[1].dtype, np.float32)


class CloudFromResultTest(unittest.TestCase):
    def test_small_clouds_match_legacy(self):
        rng = np.random.default_rng(21)
        for h, w in ((61, 83), (37, 53)):
            for stride in (1, 2, 3):
                for max_depth in (2.5, 6.0):
                    for voxel in (0.0, 0.04, 0.5):
                        with self.subTest(h=h, w=w, stride=stride, max_depth=max_depth, voxel=voxel):
                            result = _make_result(rng, h, w)
                            exp = _legacy_cloud(result, _CALIB, stride, max_depth, voxel)
                            act = cloud_from_result(
                                result, _CALIB, stride=stride,
                                max_depth_m=max_depth, voxel_size_m=voxel,
                            )
                            check_pair(exp, act)

    def test_large_cloud_exercises_fast_voxel_path(self):
        # (240,320) 全有效 -> >=50000 点：同时覆盖 fast colored 与大点云体素路径
        rng = np.random.default_rng(22)
        h, w = 240, 320
        disp = rng.uniform(20.0, 90.0, (h, w)).astype(np.float32)
        fused = FusedDisparity(
            disp=disp, valid=np.ones((h, w), bool),
            source=np.zeros((h, w), np.uint8), stats={},
        )
        left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        result = SimpleNamespace(rectified_left=left, fused=fused)
        raw_pts, _ = cloud_from_result(
            result, _CALIB, stride=1, max_depth_m=6.0, voxel_size_m=0.0
        )
        self.assertGreaterEqual(len(raw_pts), 50000)
        for voxel in (0.005, 0.03):
            with self.subTest(voxel=voxel):
                exp = _legacy_cloud(result, _CALIB, 1, 6.0, voxel)
                act = cloud_from_result(
                    result, _CALIB, stride=1, max_depth_m=6.0, voxel_size_m=voxel
                )
                self.assertGreater(len(act[0]), 0)
                check_pair(exp, act)


class VoxelThresholdTest(unittest.TestCase):
    def _compare(self, pts, cols, size):
        with np.errstate(all="ignore"):
            exp = reference_voxel(pts, cols, size)
            act = voxel_downsample(pts, cols, size)
        check_pair(exp, act)
        return act

    def test_size_threshold_crossing_49999_50000_50001(self):
        rng = np.random.default_rng(31)
        size = 0.25
        for n in (49999, 50000, 50001, 50002):
            with self.subTest(n=n, case="mixed"):
                cells = rng.integers(-12, 12, (n // 2, 3)).astype(np.float32) * size
                uniq_idx = np.arange(0, n - len(cells), dtype=np.float32)
                uniq = np.stack(
                    [uniq_idx % 97, (uniq_idx // 97) % 89, uniq_idx // (97 * 89)], axis=1
                ) * size + np.float32(10.0)
                pts = np.vstack([cells, uniq])[rng.permutation(n)]
                cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                self.assertEqual(len(pts), n)
                out = self._compare(pts, cols, size)
                self.assertLess(len(out[0]), n)
                self.assertGreater(len(out[0]), 1)
            with self.subTest(n=n, case="all_same"):
                pts = np.tile(np.array([[0.1, 0.1, 0.1]], np.float32), (n, 1))
                cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                out = self._compare(pts, cols, size)
                self.assertEqual(len(out[0]), 1)

    def test_all_single_groups_at_large_n(self):
        # 50000 个互不相同的体素：all-single 分支（单点直取）
        xs, ys, zs = np.meshgrid(np.arange(50), np.arange(40), np.arange(25), indexing="ij")
        pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1).astype(np.float32) * 0.25
        rng = np.random.default_rng(32)
        pts = pts[rng.permutation(len(pts))]
        cols = rng.integers(0, 256, (len(pts), 3), dtype=np.uint8)
        out = self._compare(pts, cols, 0.25)
        self.assertEqual(len(out[0]), 50000)

    def test_large_nan_snan_inf_and_multi_groups(self):
        # n>=50000 且含 NaN/sNaN/Inf：走 fallback lexsort + 单点/多点 NaN 语义
        rng = np.random.default_rng(33)
        n = 50000
        cells = rng.integers(-10, 10, (n - 8, 3)).astype(np.float32) * 0.25
        qnan = np.array([0x7FC000AB, 0xFFC000CD], np.uint32).view(np.float32)
        snan = np.array([0x7F800001], np.uint32).view(np.float32)
        special = np.array([
            [qnan[0], 0.0, 1.0], [qnan[0], 0.1, 1.1],      # 同 NaN 体素（多点组）
            [qnan[1], 0.5, 0.5],                            # 单点 qNaN
            [snan[0], 0.0, 0.0], [snan[0], 0.1, 0.1],      # 多点 sNaN 组
            [snan[0], 0.25, 0.25],                          # 单点 sNaN
            [np.inf, -np.inf, 0.0], [-0.0, -0.0, -0.0],
        ], np.float32)
        pts = np.vstack([cells, special]).astype(np.float32)
        self.assertEqual(len(pts), n)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        self._compare(pts, cols, 0.25)


class _PointField(SimpleNamespace):
    UINT8, UINT32, FLOAT32 = 2, 6, 7


class _Message:
    def __init__(self):
        self.header = SimpleNamespace()


_STAMP = object()


def _ros_byte_array(data):
    payload = array("B")
    if data.size:
        payload.frombytes(memoryview(data).cast("B"))
    return payload


def _legacy_pack_pointcloud2(PointCloud2, PointField, points, colors, frame_id, stamp,
                             cloud_colors="separate"):
    """任务2 终态的 _pack_pointcloud2（uint32 words 视图 + frombytes 整块拷贝）。"""
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.ascontiguousarray(colors, dtype=np.uint8).reshape(-1, 3)
    n = len(pts)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    if cloud_colors == "separate":
        fields.extend([
            PointField(name="r", offset=12, datatype=PointField.UINT8, count=1),
            PointField(name="g", offset=13, datatype=PointField.UINT8, count=1),
            PointField(name="b", offset=14, datatype=PointField.UINT8, count=1),
        ])
    elif cloud_colors == "packed-rgb":
        fields.append(PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1))
    else:
        raise ValueError(f"不支持的点云颜色格式 {cloud_colors!r}")
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * n
    # 与生产实现一致：is_dense 按实际有限性（NaN/Inf 的云为 False）。
    msg.is_dense = bool(np.isfinite(pts).all())
    if n:
        raw = np.empty((n, 16), dtype=np.uint8)
        words = raw.view(np.uint32).reshape(n, 4)
        words[:, :3] = pts.view(np.uint32)
        red = cols[:, 2].astype(np.uint32)
        green = cols[:, 1].astype(np.uint32)
        blue = cols[:, 0].astype(np.uint32)
        if cloud_colors == "separate":
            words[:, 3] = red | (green << 8) | (blue << 16)
        else:
            words[:, 3] = blue | (green << 8) | (red << 16)
        msg.data = _ros_byte_array(raw)
    else:
        msg.data = array("B")
    return msg


class PackDirectTest(unittest.TestCase):
    def _pack_new(self, points, colors, mode):
        return pointcloud_node._pack_pointcloud2(
            _Message, _PointField, points, colors, "camera_left", _STAMP, mode
        )

    def _pack_old(self, points, colors, mode):
        return _legacy_pack_pointcloud2(
            _Message, _PointField, points, colors, "camera_left", _STAMP, mode
        )

    def _assert_same(self, old, new):
        self.assertEqual(new.header.frame_id, old.header.frame_id)
        self.assertIs(new.header.stamp, old.header.stamp)
        for attr in ("height", "width", "point_step", "row_step", "is_bigendian", "is_dense"):
            self.assertEqual(getattr(new, attr), getattr(old, attr), attr)
        self.assertEqual(
            [(f.name, f.offset, f.datatype, f.count) for f in new.fields],
            [(f.name, f.offset, f.datatype, f.count) for f in old.fields],
        )
        self.assertIsInstance(new.data, array)
        self.assertEqual(new.data.typecode, "B")
        self.assertEqual(new.data, old.data)

    def test_random_and_edge_sizes_both_modes(self):
        rng = np.random.default_rng(41)
        for n in (0, 1, 2, 3, 17, 513):
            for mode in ("separate", "packed-rgb"):
                with self.subTest(n=n, mode=mode):
                    if n:
                        pts = rng.normal(size=(n, 3)).astype(np.float32)
                        pts[0, 0] = 0.0
                        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                    else:
                        pts = np.empty((0, 3), np.float32)
                        cols = np.empty((0, 3), np.uint8)
                    self._assert_same(self._pack_old(pts, cols, mode),
                                      self._pack_new(pts, cols, mode))

    def test_big_endian_strided_nan_payload_readonly(self):
        # 只读大端 >f4 非连续输入：NaN payload / -0 / Inf 的 xyz 位型必须保留
        bits = np.array([
            [0x7F800001, 0x7FC00007, 0xFF800000],
            [0x80000000, 0x00000000, 0x3F800000],
            [0x7F7FFFFF, 0x00800000, 0x00000001],
        ], dtype=np.uint32)
        base = np.empty((6, 3), dtype=">f4")
        be = bits.astype(">u4").view(">f4").reshape(3, 3)
        base[::2] = be
        base[1::2] = be
        view = base[::2]
        view.setflags(write=False)
        cols = np.array([[1, 2, 3], [250, 251, 252], [0, 128, 255]], np.uint8)
        for mode in ("separate", "packed-rgb"):
            with self.subTest(mode=mode):
                old = self._pack_old(view, cols, mode)
                new = self._pack_new(view, cols, mode)
                self._assert_same(old, new)
                rec = np.frombuffer(new.data, dtype="<u4").reshape(3, 4)
                np.testing.assert_array_equal(rec[:, :3], bits)
                if mode == "separate":
                    np.testing.assert_array_equal(
                        np.frombuffer(new.data, dtype=np.uint8).reshape(3, 16)[:, 12:15],
                        cols[:, ::-1],
                    )
                else:
                    np.testing.assert_array_equal(
                        rec[:, 3], (cols[:, 2].astype(np.uint32) << 16)
                        | (cols[:, 1].astype(np.uint32) << 8) | cols[:, 0],
                    )

    def test_noncontiguous_float32_input(self):
        rng = np.random.default_rng(42)
        pts = rng.normal(size=(40, 6)).astype(np.float32)[::2, ::2]
        cols = rng.integers(0, 256, (40, 6), dtype=np.uint8)[::2, ::2]
        self.assertFalse(pts.flags["C_CONTIGUOUS"])
        for mode in ("separate", "packed-rgb"):
            with self.subTest(mode=mode):
                self._assert_same(self._pack_old(pts, cols, mode),
                                  self._pack_new(pts, cols, mode))

    def test_output_owns_its_bytes(self):
        rng = np.random.default_rng(43)
        pts = rng.normal(size=(64, 3)).astype(np.float32)
        cols = rng.integers(0, 256, (64, 3), dtype=np.uint8)
        msg = self._pack_new(pts, cols, "separate")
        before = bytes(msg.data)
        pts[:] = 99.0
        cols[:] = 0
        self.assertEqual(bytes(msg.data), before)
        # 修改返回的 data 不应影响另一条消息
        other = self._pack_new(pts, cols, "separate")
        msg.data[0] = 1
        self.assertNotEqual(bytes(msg.data), before)
        self.assertEqual(other.data[1], 0)

    def test_invalid_color_mode_error_matches(self):
        pts = np.zeros((2, 3), np.float32)
        cols = np.zeros((2, 3), np.uint8)
        with self.assertRaises(ValueError) as old_exc:
            self._pack_old(pts, cols, "bad")
        with self.assertRaises(ValueError) as new_exc:
            self._pack_new(pts, cols, "bad")
        self.assertEqual(str(new_exc.exception), str(old_exc.exception))


def _legacy_pack_image(Image, img, encoding, frame_id, stamp):
    """任务2 终态的 _pack_image。"""
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    if encoding == "bgr8":
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.step = int(img.shape[1] * 3)
        msg.data = _ros_byte_array(np.ascontiguousarray(img, dtype=np.uint8))
    elif encoding == "16UC1":
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "16UC1"
        msg.step = int(img.shape[1] * 2)
        mm = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
        mm = np.clip(mm * 1000.0, 0, 65535).astype(np.uint16)
        msg.data = _ros_byte_array(np.ascontiguousarray(mm))
    elif encoding == "mono8":
        if img.ndim != 2:
            raise ValueError(f"mono8 需要二维图像，收到 {img.shape}")
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "mono8"
        msg.step = int(img.shape[1])
        msg.data = _ros_byte_array(np.ascontiguousarray(img, dtype=np.uint8))
    else:  # pragma: no cover
        raise ValueError(f"不支持的图像编码 {encoding}")
    msg.is_bigendian = 0
    return msg


class DepthFastTest(unittest.TestCase):
    def _pack_new(self, img):
        return pointcloud_node._pack_image(_Message, img, "16UC1", "camera_left", _STAMP)

    def _pack_old(self, img):
        return _legacy_pack_image(_Message, img, "16UC1", "camera_left", _STAMP)

    def _assert_same(self, img):
        before = img.copy()
        old = self._pack_old(img)
        new = self._pack_new(img)
        for attr in ("height", "width", "encoding", "step", "is_bigendian"):
            self.assertEqual(getattr(new, attr), getattr(old, attr), attr)
        self.assertIsInstance(new.data, array)
        self.assertEqual(new.data.typecode, "B")
        self.assertEqual(new.data, old.data)
        # 输入必须保持不变（NaN payload 也按字节比较）
        self.assertEqual(before.tobytes(), img.tobytes())

    def test_float32_contiguous_random_and_specials(self):
        rng = np.random.default_rng(51)
        img = rng.uniform(-8.0, 90.0, (37, 53)).astype(np.float32)
        specials = np.array([
            np.nan, np.inf, -np.inf, -0.0, 0.0, 1e-9, np.finfo(np.float32).tiny,
            np.nextafter(np.float32(0), np.float32(1)),
            0.0009999, 0.001, 0.0010001, 0.5, 1.5, 32.5, 65.535, 65.536,
            65534.99, 65535.0, 65535.5, 70000.0, 1e9, -1e9,
        ], np.float32)
        flat = img.ravel()
        flat[:len(specials)] = specials
        self.assertTrue(img.flags["C_CONTIGUOUS"])
        self.assertTrue(np.isnan(img).any())
        self._assert_same(img)

    def test_empty_and_single_pixel(self):
        for shape in ((0, 3), (2, 0), (1, 1)):
            with self.subTest(shape=shape):
                img = np.empty(shape, np.float32)
                if img.size:
                    img[0, 0] = 1.2345
                self._assert_same(img)

    def test_fallback_paths_match(self):
        rng = np.random.default_rng(52)
        base = rng.uniform(-2.0, 70.0, (20, 30)).astype(np.float32)
        base[0, 0] = np.nan
        base[1, 1] = np.inf
        base[2, 2] = -np.inf
        # 非连续 float32
        noncontig = base[:, ::2]
        self.assertFalse(noncontig.flags["C_CONTIGUOUS"])
        self._assert_same(noncontig)
        # float64 连续与非连续（旧路径保持 float64 运算）
        f64 = base.astype(np.float64)
        self._assert_same(f64)
        self._assert_same(f64[::-1, ::-1])
        # 只读大端 >f4 非连续（沿用既有 ROS 测试的用例）
        be = np.array(
            [[np.nan, 32.5, np.inf, 0.25, -np.inf],
             [65.536, 1.25, -1.5, 0.00099, 0.00199]], dtype=">f4"
        )
        view = be[:, ::-1]
        view.setflags(write=False)
        before = view.tobytes()
        old = self._pack_old(view)
        new = self._pack_new(view)
        self.assertEqual(new.data, old.data)
        self.assertEqual(new.data, array("B", np.array(
            [0, 250, 0, 32500, 0, 1, 0, 0, 1250, 65535], dtype="<u2"
        ).tobytes()))
        self.assertEqual(view.tobytes(), before)

    def test_float32_contiguous_fast_matches_reference_formula(self):
        # 直接与旧 nan_to_num→clip→astype 结果对照（逐值显式用例）
        img = np.array([[-0.0, np.nan, np.inf, -np.inf, 0.001, 0.0015,
                         1.0, 1.9999, 65.535, 65.5355, 70000.0, -1.0]], np.float32)
        msg = self._pack_new(img)
        got = np.frombuffer(msg.data, dtype="<u2").reshape(img.shape)
        np.testing.assert_array_equal(
            got, np.array([[0, 0, 0, 0, 1, 1, 1000, 1999, 65535, 65535, 65535, 0]], np.uint16)
        )


def _legacy_exclude_points_in_boxes(points, colors, calib, boxes_xyxy, margin_px=0.0):
    """任务2 终态的 exclude_points_in_boxes（布尔子集 u/v + 布尔行索引 + 双重 copy）。"""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError(f"点数与颜色数不一致: {len(pts)} vs {len(cols)}")
    if not boxes_xyxy or len(pts) == 0:
        return pts.copy(), cols.copy()
    z = pts[:, 2].astype(np.float64, copy=False)
    front = z > 1e-6
    u = np.full(len(pts), -1.0, dtype=np.float64)
    v = np.full(len(pts), -1.0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u[front] = calib.focal_px * pts[front, 0] / z[front] + calib.cx
        v[front] = calib.focal_px * pts[front, 1] / z[front] + calib.cy
    keep = np.ones(len(pts), dtype=bool)
    m = float(margin_px)
    for box in boxes_xyxy:
        x1, y1, x2, y2 = (float(val) for val in box)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        inside = front & (u >= x1 - m) & (u <= x2 + m) & (v >= y1 - m) & (v <= y2 + m)
        keep &= ~inside
    return pts[keep].copy(), cols[keep].copy()


class ExcludeBoxesTest(unittest.TestCase):
    def _cloud(self, rng):
        n = 4000
        pts = np.empty((n, 3), np.float32)
        pts[:, 2] = rng.uniform(-0.5, 5.0, n)
        pts[:, 0] = rng.uniform(-2.0, 2.0, n) * np.maximum(pts[:, 2], 0.05)
        pts[:, 1] = rng.uniform(-1.5, 1.5, n) * np.maximum(pts[:, 2], 0.05)
        pts[0] = [0.0, 0.0, 0.0]
        pts[1] = [1.0, 1.0, 1e-7]
        pts[2] = [1.0, 1.0, -1.0]
        pts[3] = [1.0, 1.0, np.nan]
        pts[4] = [1.0, 1.0, np.inf]
        pts[5] = [1.0, 1.0, -np.inf]
        pts[6] = [np.nan, 0.0, 2.0]
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        return pts, cols

    def test_matches_legacy_for_boxes_margins_and_specials(self):
        rng = np.random.default_rng(61)
        pts, cols = self._cloud(rng)
        boxes = [(100.0, 80.0, 220.0, 260.0), (350.0, 120.0, 520.0, 330.0)]
        cases = [
            (pts, cols, [], 0.0),
            (pts, cols, None, 0.0),
            (pts, cols, boxes, 0.0),
            (pts, cols, boxes, 12.5),
            (pts, cols, [(220.0, 260.0, 100.0, 80.0)], 0.0),  # 反向框
            (pts, cols, [(-10.0, -10.0, 700.0, 500.0)], 0.0),  # 覆盖全部
            (pts, cols, [(-1.0, -1.0, 0.0, 0.0)], 0.0),        # 覆盖非 front 的 -1.0
            (pts, cols, [(-100.0, -100.0, 100.0, 100.0)], 1000.0),
            (pts, cols, boxes, float("nan")),
            (pts[:0], cols[:0], boxes, 0.0),
        ]
        for i, (p, c, b, m) in enumerate(cases):
            with self.subTest(case=i):
                with np.errstate(all="ignore"):
                    exp = _legacy_exclude_points_in_boxes(p, c, _CALIB, b, m)
                    act = pointcloud_node.exclude_points_in_boxes(p, c, _CALIB, b, m)
                check_pair(exp, act)
                # 输出必须是新的独立连续数组
                self.assertTrue(act[0].flags["C_CONTIGUOUS"])
                self.assertTrue(act[1].flags["C_CONTIGUOUS"])
                self.assertFalse(np.shares_memory(act[0], p))
                self.assertFalse(np.shares_memory(act[1], c))

    def test_special_nonfinite_points(self):
        rng = np.random.default_rng(62)
        pts = np.array([
            [0.0, 0.0, 0.0], [1.0, 1.0, 1e-7], [1.0, 1.0, -1.0], [1.0, 1.0, np.nan],
            [1.0, 1.0, np.inf], [1.0, 1.0, -np.inf], [np.nan, 0.0, 2.0], [0.0, np.inf, 2.0],
            [0.0, 0.0, 2.0], [100.0, -50.0, 2.0], [-1.0, -1.0, 3.0], [1e30, 1e30, 1e-30],
        ], np.float32)
        cols = rng.integers(0, 256, pts.shape, dtype=np.uint8)
        for boxes, margin in (
            ([(100.0, 80.0, 220.0, 260.0), (350.0, 120.0, 520.0, 330.0)], 0.0),
            ([(-10.0, -10.0, 0.0, 0.0)], 0.0),
            ([(-100.0, -100.0, 100.0, 100.0)], 1000.0),
            ([(-10.0, -10.0, 700.0, 500.0)], 0.0),
        ):
            with self.subTest(boxes=boxes, margin=margin):
                with np.errstate(all="ignore"):
                    exp = _legacy_exclude_points_in_boxes(pts, cols, _CALIB, boxes, margin)
                    act = pointcloud_node.exclude_points_in_boxes(pts, cols, _CALIB, boxes, margin)
                check_pair(exp, act)

    def test_all_kept_and_all_removed_and_independence(self):
        rng = np.random.default_rng(63)
        pts, cols = self._cloud(rng)
        pts0, cols0 = pts.copy(), cols.copy()
        # 框在图像外：keep 全 True -> 整块拷贝路径
        out_pts, out_cols = pointcloud_node.exclude_points_in_boxes(
            pts, cols, _CALIB, [(1000.0, 1000.0, 1100.0, 1100.0)]
        )
        check_pair((pts, cols), (out_pts, out_cols))
        self.assertFalse(np.shares_memory(out_pts, pts))
        out_pts[0, 0] = 123.0
        self.assertEqual(pts.tobytes(), pts0.tobytes())
        # 巨大框：front 且 u/v 有限的点全部剔除。旧语义里 inside 带 front 条件，
        # z<=1e-6 的非 front 点永不剔除；NaN x/y 的 front 点比较为 False 也保留。
        huge = [(-1e12, -1e12, 1e12, 1e12)]
        finite_front = (np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
                        & np.isfinite(pts[:, 2]) & (pts[:, 2] > 1e-6))
        pf, cf = pts[finite_front], cols[finite_front]
        out_pts, out_cols = pointcloud_node.exclude_points_in_boxes(pf, cf, _CALIB, huge)
        self.assertEqual(out_pts.shape, (0, 3))
        self.assertEqual(out_cols.shape, (0, 3))
        self.assertEqual(out_pts.dtype, np.float32)
        self.assertEqual(out_cols.dtype, np.uint8)
        # 全量输入（含 z<=0 / NaN 点）：与旧实现一致，非 front 与 NaN 投影点保留
        exp_all = _legacy_exclude_points_in_boxes(pts, cols, _CALIB, huge)
        act_all = pointcloud_node.exclude_points_in_boxes(pts, cols, _CALIB, huge)
        check_pair(exp_all, act_all)
        non_front = int((~(np.isfinite(pts[:, 2]) & (pts[:, 2] > 1e-6))).sum())
        self.assertGreaterEqual(len(act_all[0]), non_front)
        self.assertGreater(len(act_all[0]), 0)
        # 输入不被修改
        self.assertEqual(pts.tobytes(), pts0.tobytes())
        self.assertEqual(cols.tobytes(), cols0.tobytes())

    def test_noncontiguous_input_and_length_mismatch_error(self):
        rng = np.random.default_rng(64)
        pts, cols = self._cloud(rng)
        p_nc = rng.normal(size=(6000, 3)).astype(np.float32)[::2]
        p_nc[:, 2] = np.abs(p_nc[:, 2]) + 0.5
        c_nc = rng.integers(0, 256, (6000, 3), dtype=np.uint8)[::2]
        self.assertFalse(p_nc.flags["C_CONTIGUOUS"])
        boxes = [(100.0, 80.0, 220.0, 260.0)]
        exp = _legacy_exclude_points_in_boxes(p_nc, c_nc, _CALIB, boxes)
        act = pointcloud_node.exclude_points_in_boxes(p_nc, c_nc, _CALIB, boxes)
        check_pair(exp, act)
        for fn in (_legacy_exclude_points_in_boxes, pointcloud_node.exclude_points_in_boxes):
            with self.assertRaises(ValueError) as exc:
                fn(pts[:10], cols[:9], _CALIB, boxes, 0.0)
            self.assertEqual(str(exc.exception), "点数与颜色数不一致: 10 vs 9")


if __name__ == "__main__":
    unittest.main()