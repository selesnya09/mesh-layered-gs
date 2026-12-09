import unittest
from types import SimpleNamespace

import numpy as np

from mesh_layered_gs.fastlivo_export import (
    decode_pointcloud2,
    quaternion_xyzw_to_matrix,
)


class FastLivoExportTest(unittest.TestCase):
    def test_identity_quaternion(self):
        matrix = quaternion_xyzw_to_matrix(0.0, 0.0, 0.0, 1.0)
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-8)

    def test_decode_pointcloud2_xyz_and_rgb(self):
        records = np.zeros(
            3,
            dtype=np.dtype(
                {
                    "names": ["x", "y", "z", "rgb"],
                    "formats": ["<f4", "<f4", "<f4", "<u4"],
                    "offsets": [0, 4, 8, 12],
                    "itemsize": 16,
                }
            ),
        )
        records["x"] = [1, 2, 3]
        records["y"] = [4, 5, 6]
        records["z"] = [7, 8, 9]
        records["rgb"][0] = (255 << 16)
        message = SimpleNamespace(
            fields=[
                SimpleNamespace(name="x", offset=0, datatype=7),
                SimpleNamespace(name="y", offset=4, datatype=7),
                SimpleNamespace(name="z", offset=8, datatype=7),
                SimpleNamespace(name="rgb", offset=12, datatype=6),
            ],
            point_step=16,
            row_step=48,
            width=3,
            height=1,
            data=records.tobytes(),
        )
        points, colors = decode_pointcloud2(message)
        np.testing.assert_allclose(points[1], [2, 5, 8])
        np.testing.assert_allclose(colors[0], [1.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
