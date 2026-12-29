"""8-bit packs: E4M3 values with one power of two for each 32 of them."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pack_avatarlive import HAS_TORCH, _FP8_VALS, quantize_mxfp8_b32  # noqa: E402


def read(raw, scales, shape):
    q = np.frombuffer(raw, np.uint8).reshape(shape)
    e = np.frombuffer(scales, np.uint8).reshape(shape[0], shape[1] // 32).astype(int) - 127
    v = _FP8_VALS[q & 127] * np.where(q & 128, -1.0, 1.0)
    return v * np.repeat(2.0**e, 32, axis=1), q, e


@unittest.skipUnless(HAS_TORCH, "needs torch")
class MxFp8(unittest.TestCase):
    def test_every_value_comes_back_to_three_bits(self):
        rng = np.random.default_rng(1)
        w = (rng.standard_normal((64, 256)) * 10.0 ** rng.uniform(-4, 1, (64, 1))).astype(np.float32)
        got, _, _ = read(*quantize_mxfp8_b32(w, False), w.shape)
        largest = np.repeat(np.abs(w).reshape(64, 8, 32).max(-1), 32, axis=1)
        self.assertTrue((np.abs(got - w) <= np.abs(w) / 16 + largest * 1e-4).all())

    def test_a_block_uses_the_smallest_scale_that_holds_it(self):
        w = np.zeros((1, 128), np.float32)
        w[0, 0], w[0, 32], w[0, 64] = 448.0, 449.0, 224.0
        got, q, e = read(*quantize_mxfp8_b32(w, False), w.shape)
        self.assertEqual(e.tolist(), [[0, 1, -1, 0]])
        self.assertEqual((got[0, 0], got[0, 64], got[0, 96]), (448.0, 224.0, 0.0))
        self.assertFalse((q & 127 == 127).any())  # never a NaN

    def test_rows_must_hold_whole_blocks(self):
        with self.assertRaises(ValueError):
            quantize_mxfp8_b32(np.zeros((1, 48), np.float32), False)


if __name__ == "__main__":
    unittest.main()
