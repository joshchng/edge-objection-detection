"""From DAINamite github repo."""

import cv2
import numpy as np
import utm

from .euler import euler_matrix
from .camera_matrix_keyfuncs import image_pixel_to_frame_world_vec
from .camera_info import CameraInfo


# allow rotation matrix naming conventions
# pylint: disable=invalid-name
class CameraPoseCalibration:
    """Camera external pose calibration."""

    def __init__(self, config):
        # use the world coordinate point as the origin -> it will make the projection error smaller
        self.utm_origin_coord = self.to_utm_world_coord(config['calibration_xy_latlon_coords'][0][1], normalized=False)

        world_coords, img_xy_coords = [], []
        for calibration_entry in config['calibration_xy_latlon_coords']:
            img_xy_coords.append(calibration_entry[0])
            world_coords.append(self.to_utm_world_coord(calibration_entry[1]))
        camera_info = CameraInfo(width=config['width'], height=config['height'],
                                 diagonal_opening_angle=config['diagonal_opening_angle'])

        self.config = config
        self.camera_info = camera_info
        # calibration points coordinate in world space
        self.calibration_points_in_world = world_coords
        # calibration points in image space, to be computed
        self.calibration_points_in_image = img_xy_coords

        # default camera matrix and distortion coefficients for the InfraLan camera.
        self.camera_intrinsic_matrix = camera_info.camera_intrinsic
        self.dist_coefs = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]])

    def to_utm_world_coord(self, p, normalized=True):
        p = utm.from_latlon(p[0], p[1])[:2]
        if normalized:
            p = (p[0] - self.utm_origin_coord[0], p[1] - self.utm_origin_coord[1])
        # add 0 as z-th axis
        return (p[0], p[1], 0)

    def to_latlon_coord(self, p, normalized=True):
        p = p[:2]  # remove z-th axis
        if normalized:
            p = (p[0] + self.utm_origin_coord[0], p[1] + self.utm_origin_coord[1])
        # 33-U -> Berlin
        return utm.to_latlon(p[0], p[1], 33, 'U')

    def calibrate(self):
        # computing rotation and translation in camera space
        # for many points, use solvePnPRansac method!
        _, rvec, tvec = cv2.solvePnP(np.array(self.calibration_points_in_world, dtype=np.float64),
                                     np.array(self.calibration_points_in_image, dtype=np.float64).reshape(-1, 2),
                                     self.camera_intrinsic_matrix,
                                     self.dist_coefs)
        self.rvec = rvec
        self.tvec = tvec

        # convert rodrigues into a rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        T = euler_matrix(np.pi / 2, -np.pi / 2, 0)
        R = np.eye(4)
        R[:-1, :-1] = rotation_matrix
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
