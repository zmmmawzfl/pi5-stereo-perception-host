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

    def test_rejects_bool_and_string_numbers(self):
        for body in (
            b'{"v":1,"lin":true,"ang":0,"stamp":1}',
            b'{"v":1,"lin":false,"ang":0,"stamp":1}',
            b'{"v":1,"lin":"0.2","ang":0,"stamp":1}',
            b'{"v":1,"lin":null,"ang":0,"stamp":1}',
            b'{"v":1,"lin":[0.2],"ang":0,"stamp":1}',
            b'{"v":1,"lin":0,"ang":1,"stamp":true}',
        ):
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    decode_cmd(body)

    def test_rejects_bad_version_types(self):
        for raw in (
            b'{"v":true,"lin":0,"ang":0,"stamp":1}',
            b'{"v":1.0,"lin":0,"ang":0,"stamp":1}',
            b'{"v":"1","lin":0,"ang":0,"stamp":1}',
            b'{"lin":0,"ang":0,"stamp":1}',
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    decode_cmd(raw)

    def test_rejects_malformed_json_and_non_object(self):
        for payload in (b"", b"not-json", b"[]", b"null", b"\xff\xfe", b'{"v":1} trailing'):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    decode_cmd(payload)

    def test_rejects_bad_seq(self):
        for raw in (
            b'{"v":1,"lin":0,"ang":0,"stamp":1,"seq":-1}',
            b'{"v":1,"lin":0,"ang":0,"stamp":1,"seq":1.5}',
            b'{"v":1,"lin":0,"ang":0,"stamp":1,"seq":true}',
            b'{"v":1,"lin":0,"ang":0,"stamp":1,"seq":"1"}',
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    decode_cmd(raw)

    def test_missing_seq_defaults_zero(self):
        self.assertEqual(decode_cmd(b'{"v":1,"lin":0.5,"ang":-0.25,"stamp":2}'),
                         Cmd(0.5, -0.25, 2.0, 0))

    def test_encode_strict_arguments(self):
        for kwargs in (
            {"linear": True, "angular": 0.0},
            {"linear": 0.0, "angular": "0.1"},
            {"linear": 0.0, "angular": 0.0, "stamp": math.inf},
            {"linear": 0.0, "angular": 0.0, "seq": -1},
            {"linear": 0.0, "angular": 0.0, "seq": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    encode_cmd(**kwargs)

    def test_decode_accepts_json_string_and_bytearray(self):
        raw = '{"v":1,"lin":0.5,"ang":-0.25,"stamp":2,"seq":3}'
        expected = Cmd(0.5, -0.25, 2.0, 3)
        self.assertEqual(decode_cmd(raw), expected)
        self.assertEqual(decode_cmd(bytearray(raw.encode())), expected)


if __name__ == "__main__":
    unittest.main()
