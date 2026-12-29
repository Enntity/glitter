"""The int8 checkpoints published for ComfyUI hold rotated rows: reading one gives back the weights it was made of."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pack_avatarlive import SafetensorsFile, rotate_rows  # noqa: E402


def save(path, tensors):
    head, body = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    top = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(top)) + top + body)


class RotatedInt8(unittest.TestCase):
    def read(self, weight, scale, how):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.safetensors"
            how = json.dumps(how).encode()
            save(path, {"l.weight": ("I8", weight.shape, weight.tobytes()),
                        "l.weight_scale": ("F32", scale.shape, scale.tobytes()),
                        "l.comfy_quant": ("U8", (len(how),), how)})
            st = SafetensorsFile(path)
            try:
                return st.as_f32("l.weight")[1]
            finally:
                st.close()

    def test_rotating_twice_changes_nothing(self):
        w = np.random.default_rng(1).standard_normal((3, 512)).astype(np.float32)
        self.assertGreater(np.abs(rotate_rows(w, 256) - w).max(), 0.1)
        np.testing.assert_allclose(rotate_rows(rotate_rows(w, 256), 256), w, atol=1e-5)

    def test_reads_back_what_was_rotated(self):
        w = np.random.default_rng(2).standard_normal((8, 512)).astype(np.float32)
        turned = rotate_rows(w, 256)
        scale = np.abs(turned).max(axis=1, keepdims=True) / 127
        q = np.round(turned / scale).astype(np.int8)
        got = self.read(q, scale, {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
        self.assertLess(np.abs(got - w).max(), 0.06)

    def test_reads_plain_int8(self):
        q = np.arange(-8, 8, dtype=np.int8).reshape(2, 8)
        scale = np.array([[0.5], [2.0]], np.float32)
        np.testing.assert_array_equal(self.read(q, scale, {"format": "int8_tensorwise"}), q * scale)

    def test_refuses_what_it_does_not_know(self):
        with self.assertRaises(ValueError):
            self.read(np.zeros((2, 8), np.int8), np.ones((2, 1), np.float32), {"format": "int8_blockwise"})


if __name__ == "__main__":
    unittest.main()
