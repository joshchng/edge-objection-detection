import unittest

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.camera_pose_calibration import CameraPoseCalibration


class CameraPostCalibrationTest(unittest.TestCase):

    def setUp(self):
        self.config = {
            "width": 2688,
            "height": 1520,
            "diagonal_opening_angle": 80,
            "calibration_xy_latlon_coords": [
                [[823, 1243], [52.512901, 13.32642]],
                [[1165, 1099], [52.513011, 13.326656]],
                [[1472, 1068], [52.513035, 13.32689]],
                [[1831, 1125], [52.512951, 13.327129]],
                [[1591, 1306], [52.51283, 13.3269]],
                [[1214, 1356], [52.512817, 13.326663]]
            ]
        }
        self.camera_pose = CameraPoseCalibration(self.config)

    def test_calibration(self):
        self.camera_pose.calibrate()
        self.assertTrue(np.allclose(self.camera_pose.camera_trans_matrix,
                                    np.array([[1.54542315e-01, -9.87521155e-01, 3.03091078e-02, 1.08477248e+01],
                                              [9.43113671e-01, 1.56594228e-01, 2.93282885e-01, -7.28879608e+01],
                                              [-2.94369285e-01, -1.67396821e-02, 9.55545136e-01, 4.42733509e+01],
                                              [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])))

    def test_to_latlon_coord(self):
        utm_coord = self.camera_pose.to_utm_world_coord((52.510466, 13.388641), normalized=False)
        self.assertLessEqual(utm_coord[0] - 390645.71, 1)
        self.assertLessEqual(utm_coord[1] - 5819036.43, 1)

    def test_project_world_to_image_coordinate_vec(self):
        self.camera_pose.calibrate()
        projected_points = self.camera_pose.project_world_to_image_coordinate_vec(
            self.camera_pose.calibration_points_in_world)
        original_points = [p[0] for p in self.config['calibration_xy_latlon_coords']]
        # projected points can have up to 15px diff
        self.assertTrue(np.allclose(np.array(projected_points), np.array(original_points), atol=15))
