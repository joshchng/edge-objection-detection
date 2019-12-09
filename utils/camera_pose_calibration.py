"""From DAINamite github repo."""

import cv2
import numpy as np

from .euler import euler_matrix
from .camera_matrix_keyfuncs import image_pixel_to_frame_world_vec


# allow rotation matrix naming conventions
# pylint: disable=invalid-name
class CameraPoseCalibration:
    """Camera external pose calibration."""

    def __init__(self, camera_info, calibration_points_in_world, calibration_points_in_image):
        self.camera_info = camera_info
        # calibration points coordinate in world space
        self.calibration_points_in_world = calibration_points_in_world
        # calibration points in image space, to be computed
        self.calibration_points_in_image = calibration_points_in_image

        # default camera matrix and distortion coefficients for the InfraLan camera.
        self.camera_intrinsic_matrix = camera_info.camera_intrinsic
        self.dist_coefs = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]])

    def calibrate(self):
        # computing rotation and translation in camera space
        # for many points, use solvePnPRansac method!
        _, rvec, tvec = cv2.solvePnP(np.array(self.calibration_points_in_world, dtype=np.float64),
                                     np.array(self.calibration_points_in_image, dtype=np.float64).reshape(-1, 2),
                                     self.camera_intrinsic_matrix,
                                     self.dist_coefs)
        self.rvec = rvec
        self.tvec = tvec

        rodrigues, _ = cv2.Rodrigues(rvec)
        T = euler_matrix(np.pi / 2, -np.pi / 2, 0)
        R = np.eye(4)
        R[:-1, :-1] = rodrigues
        R[:-1, -1] = tvec.T
        R = np.linalg.inv(R)
        R = R.dot(T)
        self.camera_trans_matrix = R

    def project_world_to_image_coordinate_vec(self, vec):
        ret_vec = []
        for v in vec:
            point_im_image, _ = cv2.projectPoints(
                np.array([[v[0], v[1], v[2]]], dtype=np.float64),
                self.rvec,
                self.tvec,
                self.camera_intrinsic_matrix,
                self.dist_coefs)
            ret_vec.append((int(point_im_image[0, 0, 0]), int(point_im_image[0, 0, 1])))
        return ret_vec

    def project_image_to_world_coordinate_vec(self, vec, obj_height=0):
        return image_pixel_to_frame_world_vec(self.camera_trans_matrix, self.camera_info, vec, obj_height)
