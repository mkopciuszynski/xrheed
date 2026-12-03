import unittest
from pathlib import Path

import numpy as np
import xarray as xr

import xrheed
from xrheed.conversion import base, image


class TestBaseConversion(unittest.TestCase):
    def setUp(self):
        test_data_path = Path(__file__).parent / "data" / "Si_111_7x7_112_phi_00.raw"
        self.rheed_image = xrheed.load_data(test_data_path, plugin="dsnp_arpes_raw")
        self.rheed_image.ri.beta = 2.0
        self.rheed_image.ri.alpha = 0.0

    def test_convert_sx_to_ky(self):
        sx_coords_mm = np.array([0, 10, 20])
        ewald_sphere_radius = 2.0
        screen_sample_distance_mm = 10.0
        ky = base.convert_sx_to_ky(
            sx_coords_mm, ewald_sphere_radius, screen_sample_distance_mm
        )
        expected = np.array([0, 2, 4])
        np.testing.assert_array_almost_equal(ky, expected)

    def test_transform_to_kxky_shape(self):
        # Create a dummy RHEED image with required attributes
        rheed_image = self.rheed_image
        # Add required attributes for the function
        result = image.transform_image_to_kxky(rheed_image)
        self.assertIsInstance(result, xr.DataArray)
        self.assertTrue(result.shape[0] > 0 and result.shape[1] > 0)

    def test_transform_stack_to_kxky_uses_each_incident_angle(self):
        stack = self.rheed_image.expand_dims(frame=[0, 1]).assign_coords(
            beta=("frame", [2.0, 8.0])
        )
        k_vect = np.linspace(-1.0, 1.0, 9)

        transformed = image.transform_stack_to_kxky(
            stack, k_vect=k_vect, rotate=False
        )
        expected = image.transform_image_to_kxky(
            stack.isel(frame=1), k_vect=k_vect, rotate=False
        )

        np.testing.assert_allclose(
            transformed.isel(frame=1).values,
            expected.values,
            equal_nan=True,
        )


if __name__ == "__main__":
    unittest.main()
