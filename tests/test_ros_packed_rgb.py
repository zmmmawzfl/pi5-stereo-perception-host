"""无需 ROS：核对 PointCloud2 的两种线格式及 PointCloud2/Image 的自有字节数组。"""
import io
import struct
import unittest
from array import array
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pc.ros2 import pointcloud_node


class _PointField(SimpleNamespace):
    UINT8, UINT32, FLOAT32 = 2, 6, 7  # sensor_msgs/PointField


class _Message:
    def __init__(self):
        self.header = SimpleNamespace()


_STAMP = object()


def _pack(points, colors, *mode):
    return pointcloud_node._pack_pointcloud2(
        _Message, _PointField, points, colors, "camera_left", _STAMP, *mode,
    )


class PackedRGBTest(unittest.TestCase):
    def assert_layout(self, msg, n, packed, *, dense=True):
        self.assertEqual(msg.header.frame_id, "camera_left")
        self.assertIs(msg.header.stamp, _STAMP)
        self.assertEqual((msg.height, msg.width, msg.point_step, msg.row_step), (1, n, 16, 16 * n))
        self.assertFalse(msg.is_bigendian)
        self.assertEqual(msg.is_dense, dense)
        xyz = [("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1)]
        color = [("rgb", 12, 6, 1)] if packed else [("r", 12, 2, 1), ("g", 13, 2, 1), ("b", 14, 2, 1)]
        self.assertEqual([(f.name, f.offset, f.datatype, f.count) for f in msg.fields], xyz + color)
        self.assertEqual(len(msg.data), 16 * n)
        self.assertIsInstance(msg.data, array)
        self.assertEqual(msg.data.typecode, "B")

    def test_legacy_and_explicit_little_endian_wire_formats(self):
        xyz = np.array([[1.5, -0., -4.25], [3., 2.5, 8.]], dtype=np.float32)
        bgr = np.array([[0x12, 0x34, 0xAB], [0xF0, 0x56, 0x07]], dtype=np.uint8)
        default = _pack(xyz, bgr)
        separate = _pack(xyz, bgr, "separate")
        for msg in (default, separate):
            self.assert_layout(msg, 2, False)
            self.assertEqual(bytes(msg.data), struct.pack("<fffBBBx", *xyz[0], 0xAB, 0x34, 0x12)
                             + struct.pack("<fffBBBx", *xyz[1], 0x07, 0x56, 0xF0))
        packed = _pack(xyz, bgr, "packed-rgb")
        self.assert_layout(packed, 2, True)
        self.assertEqual(bytes(packed.data), struct.pack("<fffI", *xyz[0], 0x00AB3412)
                         + struct.pack("<fffI", *xyz[1], 0x000756F0))

    def test_readonly_strided_input_preserves_xyz_bits_and_owns_output(self):
        # 大端原始位型包含 NaN payload、负零、无穷；行和列均不是连续切片。
        raw = np.array([[0x7FC12345, 1, 0x80000000, 2, 0xFF800000, 3],
                        [0x00000001, 4, 0x7F800000, 5, 0x3F800000, 6]], dtype=">u4")
        rgb = np.array([[7, 18, 29], [255, 1, 0]], dtype=np.uint8)
        xyz = raw.view(">f4")[::-1, ::2]
        bgr = rgb[::-1, ::-1]
        xyz.setflags(write=False)
        bgr.setflags(write=False)
        messages = {}
        for mode in ("separate", "packed-rgb"):
            with self.subTest(mode=mode):
                msg = _pack(xyz, bgr, mode)
                # 含 NaN payload / ±Inf：is_dense 必须为 False（旧实现恒 True）。
                self.assert_layout(msg, len(xyz), mode == "packed-rgb", dense=False)
                messages[mode] = msg, bytes(msg.data)
                records = list(struct.iter_unpack("<IIIBBBx", msg.data))
                for i, record in enumerate(records):
                    self.assertEqual(record[:3], tuple(raw[::-1, ::2][i]))
                    expected = rgb[::-1][i] if mode == "separate" else bgr[i]
                    self.assertEqual(record[3:], tuple(expected))
        raw.fill(0)
        rgb.fill(0)
        for mode, (msg, saved) in messages.items():
            next_msg = _pack(xyz, bgr, mode)
            self.assertEqual(bytes(msg.data), saved)
            self.assertNotEqual(msg.data, next_msg.data)

    def test_empty_cloud_has_the_selected_fields(self):
        for mode in ((), ("separate",), ("packed-rgb",)):
            with self.subTest(mode=mode):
                msg = _pack([], [], *mode)
                self.assert_layout(msg, 0, mode == ("packed-rgb",))
                self.assertEqual(bytes(msg.data), b"")

    def assert_image(self, msg, encoding, height, width, expected):
        self.assertEqual((msg.header.frame_id, msg.header.stamp), ("camera_left", _STAMP))
        self.assertEqual(msg.encoding, encoding)
        step = width * (3 if encoding == "bgr8" else 2)
        self.assertEqual((msg.height, msg.width, msg.step), (height, width, step))
        self.assertEqual(msg.is_bigendian, 0)
        self.assertIsInstance(msg.data, array)
        self.assertEqual(msg.data.typecode, "B")
        self.assertEqual(bytes(msg.data), expected)

    def test_bgr_images_own_their_native_payload(self):
        backing = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
        for img in (backing, backing[::-1, ::2]):
            with self.subTest(strides=img.strides):
                img.setflags(write=False)
                before = img.tobytes()
                msg = pointcloud_node._pack_image(_Message, img, "bgr8", "camera_left", _STAMP)
                self.assert_image(msg, "bgr8", *img.shape[:2], before)
                other = pointcloud_node._pack_image(_Message, img, "bgr8", "camera_left", _STAMP)
                msg.data[0] ^= 0xFF
                self.assertEqual(img.tobytes(), before)
                self.assertEqual(bytes(other.data), before)

    def test_depth_image_keeps_invalid_clipping_and_truncation(self):
        depth = np.array([[np.nan, 32.5, np.inf, .25, -np.inf],
                          [65.536, 1.25, -1.5, .00099, .00199]], dtype=">f4")[:, ::-1]
        depth.setflags(write=False)
        before = depth.tobytes()
        msg = pointcloud_node._pack_image(_Message, depth, "16UC1", "camera_left", _STAMP)
        expected = np.array([0, 250, 0, 32500, 0, 1, 0, 0, 1250, 65535], np.uint16).tobytes()
        self.assert_image(msg, "16UC1", *depth.shape, expected)
        self.assertEqual(depth.tobytes(), before)

    def test_empty_images_keep_dimensions_and_encoding(self):
        for encoding, img in [("bgr8", np.empty((0, 3, 3), np.uint8)),
                              ("16UC1", np.empty((2, 0), np.float32))]:
            with self.subTest(encoding=encoding):
                msg = pointcloud_node._pack_image(_Message, img, encoding, "camera_left", _STAMP)
                self.assert_image(msg, encoding, *img.shape[:2], b"")

    def test_cli_selects_only_the_requested_format(self):
        with patch.object(pointcloud_node, "run", return_value=0) as run:
            for argv, expected in [([], "separate"), (["--cloud-colors", "separate"], "separate"),
                                   (["--cloud-colors", "packed-rgb"], "packed-rgb")]:
                self.assertEqual(pointcloud_node.main(["--calib", "unused", *argv]), 0)
                self.assertEqual(run.call_args.args[0].cloud_colors, expected)
            run.reset_mock()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                pointcloud_node.main(["--calib", "unused", "--cloud-colors", "rgba"])
            self.assertEqual(exc.exception.code, 2)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()