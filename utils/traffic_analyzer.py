import cv2
import numpy as np
from .misc import to_sub_image_coord


class TrafficAnalyzer:

    def __init__(self, config, camera_pose):
        self.config = config
        self.camera_pose = camera_pose

        self.analyzer_bboxes = []
        self.analyzer_img_bboxes = []

        for analyzer_points in config['traffic_analyzers']:
            utm_points = []
            img_points = []
            for latlon_point in analyzer_points:
                utm_point = camera_pose.to_utm_world_coord(latlon_point)
                utm_points.append(utm_point[:2])  # ignore last 0

                img_point = camera_pose.project_world_to_image_coordinate_vec([utm_point])[0]
                img_points.append(to_sub_image_coord(img_point, config))

            self.analyzer_bboxes.append(np.array(utm_points))
            self.analyzer_img_bboxes.append(np.array(img_points, dtype=np.int32))

    def visualize_img(self, img):
        """Draw analyzer bounding boxes in the image space"""
        for image_bbox in self.analyzer_img_bboxes:
            cv2.polylines(img, [image_bbox], True, (0, 255, 0), 2)

        # print(cv2.pointPolygonTest(np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32), (50, 50), False))
        # print(cv2.pointPolygonTest(np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32), (150, 50), False))
