import unittest

import numpy as np

from mesh_layered_gs.corruption import corrupt_mesh_buffer


class CorruptionTest(unittest.TestCase):
    def test_depth_bias_changes_only_valid_pixels(self):
        depth = np.array([[1.0, np.inf], [2.0, 3.0]], dtype=np.float32)
        confidence = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        biased, _ = corrupt_mesh_buffer(
            depth,
            confidence,
            mode="bias",
            magnitude_m=0.2,
        )
        self.assertAlmostEqual(float(biased[0, 0]), 1.2, places=6)
        self.assertTrue(np.isinf(biased[0, 1]))

    def test_holes_drop_depth_and_confidence(self):
        depth = np.ones((20, 20), dtype=np.float32)
        confidence = np.ones((20, 20), dtype=np.float32)
        corrupted, corrupted_confidence = corrupt_mesh_buffer(
            depth,
            confidence,
            mode="holes",
            magnitude_m=0.0,
            hole_ratio=1.0,
            seed=4,
        )
        self.assertTrue(np.isinf(corrupted).all())
        self.assertTrue((corrupted_confidence == 0).all())


if __name__ == "__main__":
    unittest.main()
