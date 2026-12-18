import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM
from pc.validate import compression, metrics, report, resources
from pc.validate.visualize import draw_objects, source_map


def _fused(disp, valid, source):
    return SimpleNamespace(disp=disp, valid=valid, source=source)


class MetricsValidationTest(unittest.TestCase):
    def test_bbox_iou_rejects_invalid(self):
        self.assertEqual(metrics.bbox_iou([0, 0, 0, 0], [0, 0, 2, 2]), 0.0)
        self.assertEqual(metrics.bbox_iou([float('nan'), 0, 2, 2], [0, 0, 2, 2]), 0.0)

    def test_object_error_rows_ground_flag_follows_use_constraint(self):
        est = SimpleNamespace(
            bbox_2d=(0, 0, 10, 10), class_name='box',
            center_3d=np.array([0.0, 0.0, 1.10]),
            unconstrained_center_3d=np.array([0.0, 0.0, 1.20]),
            depth_source='sgbm', ground_applied=True, valid_ratio=0.8,
            n_pixels=100, confidence=0.9,
        )
        gt = {'name': 'box', 'class_name': 'box', 'bbox_xyxy': [0, 0, 10, 10],
              'gt_surface_center_m': [0.0, 0.0, 1.0]}
        rows = metrics.object_error_rows([est], [gt], use_constraint=False)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]['ground_applied'])
        self.assertAlmostEqual(rows[0]['dz_m'], 0.2)
        self.assertEqual(metrics.summarize_rows(rows, use_constraint=True)['ground_applied'], 0)
        rows_c = metrics.object_error_rows([est], [gt], use_constraint=True)
        self.assertTrue(rows_c[0]['ground_applied'])
        self.assertEqual(metrics.summarize_rows(rows_c, use_constraint=False)['ground_applied'], 0)

    def test_object_error_rows_missing_gt_key_has_context(self):
        est = SimpleNamespace(
            bbox_2d=(0, 0, 10, 10), class_name='box',
            center_3d=np.array([0.0, 0.0, 1.0]),
            unconstrained_center_3d=np.array([0.0, 0.0, 1.0]),
            depth_source='sgbm', ground_applied=False, valid_ratio=1.0,
            n_pixels=10, confidence=1.0,
        )
        with self.assertRaises(ValueError):
            metrics.object_error_rows([est], [{'name': 'box', 'class_name': 'box', 'bbox_xyxy': [0, 0, 10, 10]}])

    def test_coverage_report_handles_uint8_masks_and_sources(self):
        disp = np.ones((2, 2), np.float32)
        valid = np.array([[1, 0], [0, 0]], np.uint8)
        cov = metrics.coverage_report(_fused(disp, valid, SOURCE_SGBM), np.array([[1, 1], [1, 0]], np.uint8))
        self.assertEqual(cov.total_px, 4)
        self.assertEqual(cov.valid_px, 1)
        self.assertAlmostEqual(cov.coverage, 0.25)
        self.assertEqual(cov.sgbm_px, 4)
        self.assertEqual(cov.learned_px, 0)
        self.assertAlmostEqual(cov.coverage_on_reference_valid, 1.0 / 3.0)
        self.assertFalse(hasattr(cov, 'valid_on_object_px'))
        arr = np.array([[SOURCE_SGBM, SOURCE_LEARNED], [SOURCE_SGBM, SOURCE_SGBM]], dtype=object)
        cov2 = metrics.coverage_report(_fused(disp, np.ones((2, 2), bool), arr))
        self.assertEqual(cov2.sgbm_px, 3)
        self.assertEqual(cov2.learned_px, 1)
        cov3 = metrics.coverage_report(_fused(disp, np.ones((2, 2), bool), None))
        self.assertEqual(cov3.sgbm_px, 0)
        self.assertEqual(cov3.learned_px, 0)
        with self.assertRaises(ValueError):
            metrics.coverage_report(_fused(disp, np.ones((2, 2), bool), None), np.ones((3, 1), bool))

    def test_depth_metrics_validate_shapes_and_guard_nonpositive(self):
        disp = np.array([[1.0, 2.0], [0.0, 4.0]], np.float32)
        valid = np.array([[1, 1], [1, 1]], np.uint8)
        f = _fused(disp, valid, None)
        err = metrics.depth_error_on_reference(f, np.array([[1.0, 1.0], [1.0, 1.0]], np.float32), np.array([[1, 1], [1, 0]], np.uint8))
        self.assertEqual(err['n'], 3)
        self.assertAlmostEqual(err['median_abs_px'], 1.0)
        with self.assertRaises(ValueError):
            metrics.depth_error_on_reference(f, np.ones((2, 2)), np.ones((1, 1), bool))
        ref = _fused(np.array([[2.0, 2.0], [2.0, 2.0]], np.float32), np.ones((2, 2), bool), None)
        calib = SimpleNamespace(focal_px=2.0, baseline_m=0.5)
        mask = np.array([[255, 255], [255, 255]], np.uint8)
        shift = metrics.depth_shift_on_mask(f, mask, calib, ref)
        # m selects all 4, but positive finite filter leaves two valid pixels only -> <20
        self.assertIsNone(shift)


class ReportValidationTest(unittest.TestCase):
    def test_sync_and_compression_blocks_are_robust(self):
        self.assertIn('未运行', report.synchronization_block(None))
        text = report.synchronization_block({'before': None, 'after': None})
        self.assertIn('未运行', text) if False else self.assertIn('P 环稳定后', text)
        self.assertIn('未运行', report.compression_block(None))
        self.assertIn('未运行', report.compression_block({}))
        self.assertIn('缺少 settings', report.compression_block({'frames': 1}))
        self.assertIn('没有设置项', report.compression_block({'settings': []}))
        block = report.compression_block({'settings': [{
            'name': 'raw', 'kind': 'raw', 'bitrate_mbps': None, 'bytes_per_pair': None,
            'valid_ratio_vs_ref': None, 'disp_err': None, 'weak_texture_err': None,
            'object_depth_shift_rel': None}]})
        self.assertIn('raw', block)
        self.assertIn('参考', block)
        block2 = report.compression_block({'settings': [{
            'name': 'jpeg_q80', 'kind': 'jpeg', 'bitrate_mbps': 1.0, 'bytes_per_pair': 1024,
            'valid_ratio_vs_ref': 0.9, 'disp_err': {'median': 0.1}, 'weak_texture_err': None,
            'object_depth_shift_rel': {'box': 0.01}}]})
        self.assertIn('可用', block2)

    def test_distance_band_table_validates_edges(self):
        with self.assertRaises(ValueError):
            report.distance_band_table([], [1.0])
        with self.assertRaises(ValueError):
            report.distance_band_table([], [2.0, 1.0])
        rows = [{'gt_depth_m': 1.2, 'dz_m': 0.01, 'depth_rel_err': 0.01}]
        text = report.distance_band_table(rows, [1.0, 2.0])
        self.assertIn('1.00–2.00', text)

    def test_tables_empty_and_markdown_atomic(self):
        self.assertIn('无匹配物体', report.object_table([]))
        self.assertIn('下表', report.comparison_table([], []))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'sub' / 'report.md'
            p = report.write_markdown(out, 'T', [('A', 'body')], {'k': 'v'})
            self.assertEqual(p, out)
            text = out.read_text(encoding='utf-8')
            self.assertIn('# T', text)
            self.assertIn('## A', text)
            self.assertEqual([x.name for x in out.parent.iterdir()], ['report.md'])


class ResourcesValidationTest(unittest.TestCase):
    def test_peak_rss_platform_units(self):
        fake_darwin = SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _who: SimpleNamespace(ru_maxrss=2 * 1024 * 1024),
        )
        fake_linux = SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _who: SimpleNamespace(ru_maxrss=2048),
        )
        with mock.patch.object(resources, 'resource', fake_darwin):
            with mock.patch.object(resources.sys, 'platform', 'darwin'):
                self.assertAlmostEqual(resources._peak_rss_mb(), 2.0)
        with mock.patch.object(resources, 'resource', fake_linux):
            with mock.patch.object(resources.sys, 'platform', 'linux'):
                self.assertAlmostEqual(resources._peak_rss_mb(), 2.0)
        with mock.patch.object(resources, 'resource', None):
            self.assertIsNone(resources._peak_rss_mb())


class VisualizeValidationTest(unittest.TestCase):
    def test_draw_objects_handles_missing_center_and_calib(self):
        img = np.zeros((20, 20, 3), np.uint8)
        obj = SimpleNamespace(bbox_2d=(1, 1, 10, 10), center_3d=None,
                              class_name='box', depth_source='sgbm')
        out = draw_objects(img, [obj], None)
        self.assertEqual(out.shape, img.shape)
        obj2 = SimpleNamespace(bbox_2d=(1, 1, 10, 10), center_3d=(0.0, 0.0, 1.0),
                               class_name='box', depth_source='sgbm')
        calib = SimpleNamespace(P1=np.array([[100.0, 0, 0], [0, 100.0, 0], [0, 0, 1]]), cx=10.0, cy=10.0)
        out2 = draw_objects(img, [obj2], calib)
        self.assertEqual(out2.shape, img.shape)
        with self.assertRaises(ValueError):
            draw_objects(np.zeros((0,), np.uint8), [], None)

    def test_source_map_handles_none_scalar_and_bad_shape(self):
        disp = np.zeros((2, 3), np.float32)
        none_map = source_map(_fused(disp, np.ones((2, 3), bool), None))
        self.assertTrue(np.all(none_map == 0))
        sgbm_map = source_map(_fused(disp, np.ones((2, 3), bool), SOURCE_SGBM))
        self.assertTrue(np.all(sgbm_map == np.array([0, 200, 0], np.uint8)))
        arr = np.array([[SOURCE_SGBM, SOURCE_LEARNED, SOURCE_SGBM]] * 2, dtype=object)
        vis = source_map(_fused(disp, np.ones((2, 3), bool), arr))
        self.assertTrue(np.all(vis[0, 0] == np.array([0, 200, 0], np.uint8)))
        self.assertTrue(np.all(vis[0, 1] == np.array([255, 128, 0], np.uint8)))
        with self.assertRaises(ValueError):
            source_map(_fused(disp, np.ones((2, 3), bool), np.zeros((1, 3), bool)))


class CompressionValidationTest(unittest.TestCase):
    def test_jpeg_rejects_bad_frames_and_quality(self):
        with self.assertRaises(ValueError):
            compression.jpeg_roundtrip([np.zeros((4, 4), np.uint8)], 80)
        with self.assertRaises(ValueError):
            compression.jpeg_roundtrip([np.zeros((4, 4, 3), np.uint8)], 101)
        frames, total = compression.jpeg_roundtrip([np.zeros((4, 4, 3), np.uint8)], 80)
        self.assertEqual(len(frames), 1)
        self.assertGreater(total, 0)
        self.assertEqual(frames[0].shape, (4, 4, 3))

    def test_write_compression_json_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'nested' / 'out.json'
            result = {'settings': [], 'values': [None, 1]}
            compression.write_compression_json(path, result)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), result)
            self.assertEqual([x.name for x in path.parent.iterdir()], ['out.json'])


if __name__ == '__main__':
    unittest.main()
