"""From DAINamite github repo."""

from math import cos, sin
import numpy as np
from .camera_info import CameraInfo


# allow rotation matrix naming conventions
# pylint: disable=invalid-name


def trans_matrix(x, y, z, wx, wy, wz):
    '''create transform matrix from position and rotation
    '''
    cz = cos(wz)
    sz = sin(wz)
    cy = cos(wy)
    sy = sin(wy)
    cx = cos(wx)
    sx = sin(wx)
    czcy = cz * cy
    czsy = cz * sy
    szcy = sz * cy
    szsy = sz * sy
    M = np.asarray([[czcy, -sz * cx + czsy * sx, sz * sx + czsy * cx, x],
                    [szcy, cz * cx + szsy * sx, -cz * sx + szsy * cx, y],
                    [-sy, cy * sx, cx * cy, z],
                    [0, 0, 0, 1]], dtype=np.float64)
    return M


def frame_camera_to_frame_world_vec(camera_matrix, points, obj_height):
    '''
    :param camera_matrix: [4, 4] in world frame
    :param points: vector of points in image frame [n, 2]
    :param obj_height: value of height
    :return: vector of points [n, 2]
    '''
    points = points.dot(camera_matrix[:-1, 1:-1].T) + camera_matrix[:-1, 0].T

    height_diff = np.array(obj_height, dtype=np.float64)
    height_diff -= camera_matrix[2, 3]

    # assert(sign(points[2]) == sign(height_diff)
    # and points.z != 0 and height_diff != 0)
    z = points[:, 2:3]
    xy = points[:, :2]
    valid = (z * height_diff > 1e-13).reshape((-1))

    scale = height_diff / z
    # v = xy * scale + camera_matrix[:2, 3]
    v = scale * xy
    v += camera_matrix[:2, 3]
    return valid, v


def frame_camera_to_frame_world(camera_matrix, pixel, obj_height):
    pixel_vector = camera_matrix[:-1, 1:-1].dot(pixel) + camera_matrix[:-1, 0]

    height_diff = obj_height - camera_matrix[2, 3]

    # assert(sign(pixel_vector[2]) == sign(height_diff)
    # and pixel_vector.z != 0 and height_diff != 0)
    if pixel_vector[2] * height_diff < 1e-13:
        return None

    scale = height_diff / pixel_vector[2]
    v = pixel_vector[:2] * scale + camera_matrix[:2, 3]

    return v


def image_pixel_to_frame_camera(camera_info, pixel):
    '''
    >>> camera_info = CameraInfo(width=640, height=480, diagonal_opening_angle=72.6)
    >>> print(image_pixel_to_frame_camera(camera_info, camera_info.optical_center))
    [0. 0.]
    >>> print(image_pixel_to_frame_camera(camera_info, [0, 0]))
    [0.58765846 0.44074382]
    >>> print(image_pixel_to_frame_camera(camera_info, [[0, 0]]))
    [[0.58765846 0.44074382]]
    '''
    # (camera_info.optical_center - pixel) / camera_info.focal_length
    points_in_camera_frame = np.empty_like(pixel, dtype=np.float64)
    np.subtract(camera_info.optical_center, pixel, points_in_camera_frame)
    points_in_camera_frame /= camera_info.focal_length

    return points_in_camera_frame


def image_pixel_to_frame_world_vec(camera_matrix, camera_info, pixels, obj_height):
    '''
    >>> camera_matrix = trans_matrix(0, 0, 0.5, 0, 0, 0)
    >>> print(image_pixel_to_frame_world_vec(camera_matrix,
    ...           CameraInfo(width=640, height=480, diagonal_opening_angle=72.6), [[0, 4000]], 0.1))
    (array([True]), array([[ 0.05792915, 0.03404255]]))
    '''
    pixel_vector = image_pixel_to_frame_camera(camera_info, pixels)
    return frame_camera_to_frame_world_vec(camera_matrix, pixel_vector, obj_height)
