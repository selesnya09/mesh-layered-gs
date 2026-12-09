import unittest

import numpy as np

from mesh_layered_gs.mesh_depth import estimate_depth_confidence


class MeshDepthConfidenceTest(unittest.TestCase):
    def test_invalid_depth_has_zero_confidence(self):
        depth = np.ones((9, 9), dtype=np.float32)
        depth[0, 0] = np.inf
        confidence = estimate_depth_confidence(depth, np.isfinite(depth))
        self.assertEqual(float(confidence[0, 0]), 0.0)
        self.assertGreater(float(confidence[4, 4]), 0.0)

    def test_depth_jump_lowers_confidence(self):
        depth = np.ones((9, 9), dtype=np.float32)
        depth[:, 5:] = 2.0
        confidence = estimate_depth_confidence(
            depth, np.ones_like(depth, dtype=bool), edge_scale_m=0.01
        )
        self.assertLess(float(confidence[4, 4]), 0.1)
        self.assertGreater(float(confidence[4, 2]), 0.9)


if __name__ == "__main__":
    unittest.main()
