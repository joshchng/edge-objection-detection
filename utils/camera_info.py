"""From DAINamite github repo."""

from math import pi, sqrt, tan
import numpy as np


# allow rotation matrix naming conventions
# pylint: disable=invalid-name
class CameraInfo:
    """Basic information about capture properties.
    like: width, height, and opening angles (-> focal length)
    to be able to calculate real world relations
    of objects being projected onto the capture plane.
    """

    def __init__(self, width=2688, height=1520, diagonal_opening_angle=112):
        """Default values are 2688x1520 with 112 deg FoV
        """
        diagonal_opening_angle = pi * diagonal_opening_angle / 180

        self.width = width
        self.height = height

        # calculate focal length
        d2 = width * width + height * height
        half_diagonal_length = 0.5 * sqrt(d2)

        focal_length = half_diagonal_length / tan(0.5 * diagonal_opening_angle)
        self.set_camera_intrinsic(focal_length, focal_length, width / 2, height / 2)

    def set_camera_intrinsic(self, fx, fy, cx, cy):
        """set camera intrinsic matrix
        [[fx, 0, cx],
         [0, fy, cy],
         [0,  0,  1]]
        """
        self.focal_length = np.asarray([fx, fy], dtype=np.float64)
        self.optical_center = np.asarray([cx, cy], dtype=np.float64)
        self.camera_intrinsic = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]], dtype=np.float64)
