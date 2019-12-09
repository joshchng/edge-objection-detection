"""Visualization methods."""
import cv2


def draw_object_detection_results(img, object_detection_results):
    """Draw only bounding boxes."""
    for box in object_detection_results:
        c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(img, c1, c2, [255, 0, 0], thickness=1)


def show_result_image(img):
    cv2.imshow("Visualization", img)
    cv2.waitKey(1)
