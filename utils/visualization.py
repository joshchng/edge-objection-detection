"""Visualization methods."""
import cv2
from .misc import to_sub_image_coord


def draw_object_detection_results(img, object_detection_results):
    """Draw only bounding boxes."""
    for box in object_detection_results:
        c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(img, c1, c2, [255, 0, 0], thickness=1)


def draw_tracker_results(img, tracker_results):
    """Draw tracker results with id."""
    for object_type, objects in tracker_results.items():
        for obj in objects:
            c1, c2 = (int(obj[0]), int(obj[1])), (int(obj[2]), int(obj[3]))
            tracked_id = int(obj[4])
            cv2.rectangle(img, c1, c2, [0, 255, 0], thickness=3)
            cv2.putText(img, '%d' % tracked_id, c1, cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 255], 2, cv2.LINE_AA)


def draw_calbiration_points(img, img_xy_coords, world_coords, camera_pose, config):
    """Draw camera calibration."""
    for p in img_xy_coords:
        cv2.circle(img, to_sub_image_coord(p, config), 20, (0, 0, 255), -1)

    if camera_pose is not None:
        for p in camera_pose.project_world_to_image_coordinate_vec(world_coords):
            cv2.circle(img, to_sub_image_coord(p, config), 10, (0, 255, 0), -1)


def show_result_image(img):
    cv2.imshow("Visualization", img)
    cv2.waitKey(1)
