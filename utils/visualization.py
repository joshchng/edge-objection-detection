"""Visualization methods."""
import cv2
import math
from .misc import to_sub_image_coord


def draw_object_detection_results(img, object_detection_results):
    """Draw only bounding boxes."""
    for box in object_detection_results:
        c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(img, c1, c2, [255, 0, 0], thickness=1)


def draw_tracker_results(img, tracker_results, tracking_history):
    """Draw tracker results with id."""
    for object_type, objects in tracker_results.items():
        for obj in objects:
            c1, c2 = (int(obj[0]), int(obj[1])), (int(obj[2]), int(obj[3]))
            tracked_id = int(obj[4])
            cv2.rectangle(img, c1, c2, [0, 255, 0], thickness=3)
            cv2.putText(img, '%d' % tracked_id, c1, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 255], 2, cv2.LINE_AA)

            if tracked_id in tracking_history:
                _, _, start_xy, _ = tracking_history[tracked_id][0]
                start_xy = (int(start_xy[0]), int(start_xy[1]))
                box_mid_xy = (int((obj[0] + obj[2]) / 2), int(obj[3]))
                cv2.line(img, start_xy, box_mid_xy, [0, 0, 255], thickness=1)


def draw_speed(img, x, y, x_vel, y_vel):
    speed = math.sqrt(x_vel ** 2 + y_vel ** 2)
    cv2.putText(img, '%.1f' % speed, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [0, 255, 255], 2, cv2.LINE_AA)
    cv2.line(img, (x, y), (x + int(20 * x_vel), y + int(20 * y_vel)), [255, 0, 255], thickness=2)


def draw_calbiration_points(img, config, camera_pose):
    """Draw camera calibration."""
    for p in camera_pose.calibration_points_in_image:
        cv2.circle(img, to_sub_image_coord(p, config), 20, (0, 0, 255), -1)

    if camera_pose is not None:
        for p in camera_pose.project_world_to_image_coordinate_vec(camera_pose.calibration_points_in_world):
            cv2.circle(img, to_sub_image_coord(p, config), 10, (0, 255, 0), -1)


def show_result_image(img):
    cv2.imshow("Visualization", img)
    cv2.waitKey(1)
