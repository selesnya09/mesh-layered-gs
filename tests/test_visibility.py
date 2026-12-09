import unittest

import numpy as np

from mesh_layered_gs.visibility import VisibilityConfig, visibility_gate


class VisibilityGateTest(unittest.TestCase):
    def test_front_point_is_visible(self):
        config = VisibilityConfig(mode="soft")
        gate = visibility_gate([1.0], [2.0], [1.0], config)
        self.assertGreater(gate[0], 0.99)

    def test_behind_point_is_suppressed(self):
        config = VisibilityConfig(mode="soft")
        gate = visibility_gate([3.0], [1.0], [1.0], config)
        self.assertLess(gate[0], 0.01)

    def test_low_confidence_widens_the_margin(self):
        config = VisibilityConfig(
            mode="soft",
            base_margin_m=0.02,
            uncertainty_margin_m=0.30,
            temperature_m=0.02,
        )
        high = visibility_gate([1.12], [1.0], [1.0], config)
        low = visibility_gate([1.12], [1.0], [0.0], config)
        self.assertGreater(low[0], high[0])

    def test_missing_mesh_does_not_occlude(self):
        config = VisibilityConfig(mode="hard")
        gate = visibility_gate([3.0], [np.nan], [0.0], config)
        self.assertEqual(gate[0], 1.0)

    def test_hard_gate_is_binary(self):
        config = VisibilityConfig(mode="hard", base_margin_m=0.0)
        gate = visibility_gate(
            [0.9, 1.1], [1.0, 1.0], [1.0, 1.0], config
        )
        np.testing.assert_array_equal(gate, np.array([1.0, 0.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
