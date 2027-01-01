"""macOS thread QoS opt-in switch: mapping + CLI wiring + real syscall in a child."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from pc.ros2 import pointcloud_node, qos

ROOT = Path(__file__).resolve().parents[1]


class QosMappingTest(unittest.TestCase):
    def test_known_class_codes(self):
        self.assertEqual(qos.qos_class_code("user-initiated"), 0x19)
        self.assertEqual(qos.qos_class_code("default"), 0x15)
        self.assertEqual(qos.qos_class_name(0x19), "user-initiated(0x19)")
        self.assertEqual(qos.qos_class_name(0x7F), "0x7f")

    def test_unknown_class_is_rejected(self):
        with self.assertRaises(ValueError):
            qos.qos_class_code("realtime")

    @unittest.skipUnless(sys.platform == "darwin", "macOS-only pthread QoS syscall")
    def test_set_thread_qos_in_child(self):
        code = (
            "from pc.ros2 import qos;"
            "before=qos.get_thread_qos();"
            "d=qos.set_thread_qos('user-initiated');"
            "assert before[0]!=0x19;"
            "assert d['after']==0x19 and qos.get_thread_qos()[0]==0x19;"
            "print(d['before'], d['after'])"
        )
        cp = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stderr)


class QosCliTest(unittest.TestCase):
    def test_cli_defaults_are_inherit(self):
        with mock.patch.object(pointcloud_node, "run", return_value=0) as run:
            self.assertEqual(pointcloud_node.main(["--calib", "unused"]), 0)
        args = run.call_args.args[0]
        self.assertEqual(args.qos_class, "inherit")
        self.assertEqual(args.qos_receive_class, "inherit")

    def test_cli_accepts_experimental_classes(self):
        with mock.patch.object(pointcloud_node, "run", return_value=0) as run:
            rc = pointcloud_node.main([
                "--calib", "unused", "--qos-class", "user-initiated",
                "--qos-receive-class", "user-initiated",
            ])
            self.assertEqual(rc, 0)
        args = run.call_args.args[0]
        self.assertEqual(args.qos_class, "user-initiated")
        self.assertEqual(args.qos_receive_class, "user-initiated")

    def test_launcher_passes_experiment_env_to_node(self):
        text = (ROOT / "tools" / "start_nav2_demo.sh").read_text(encoding="utf-8")
        self.assertIn('POINTCLOUD_QOS_CLASS="${POINTCLOUD_QOS_CLASS:-inherit}"', text)
        self.assertIn('POINTCLOUD_RECEIVE_QOS_CLASS="${POINTCLOUD_RECEIVE_QOS_CLASS:-inherit}"', text)
        self.assertNotIn(chr(92) + "${", text)
        for token in ("POINTCLOUD_QOS_CLASS", "POINTCLOUD_RECEIVE_QOS_CLASS",
                      "--qos-class \"$POINTCLOUD_QOS_CLASS\"",
                      "--qos-receive-class \"$POINTCLOUD_RECEIVE_QOS_CLASS\""):
            self.assertIn(token, text)
        cp = subprocess.run(["bash", "-n", str(ROOT / "tools" / "start_nav2_demo.sh")],
                            capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stderr)


if __name__ == "__main__":
    unittest.main()
