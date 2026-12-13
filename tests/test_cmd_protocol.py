import math
import unittest

from pc.ros2.cmd_protocol import Cmd, decode_cmd, encode_cmd


class CmdProtocolTest(unittest.TestCase):
    def test_round_trip(self):
        payload = encode_cmd(0.25, -0.5, stamp=12.5, seq=7)
        self.assertEqual(decode_cmd(payload), Cmd(0.25, -0.5, 12.5, 7))

    def test_accepts_str(self):
        self.assertEqual(decode_cmd(encode_cmd(0.0, 0.0, stamp=1.0)).linear, 0.0)

    def test_rejects_bad_version(self):
        with self.assertRaises(ValueError):
            decode_cmd(b'{"v":2,"lin":0,"ang":0,"stamp":1}')

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            decode_cmd(b'{"v":1,"lin":NaN,"ang":0,"stamp":1}')

    def test_rejects_missing_field(self):
        with self.assertRaises(ValueError):
            decode_cmd(b'{"v":1,"lin":0,"stamp":1}')

    def test_encode_rejects_nan(self):
        with self.assertRaises(ValueError):
            encode_cmd(math.nan, 0.0)


if __name__ == "__main__":
    unittest.main()
