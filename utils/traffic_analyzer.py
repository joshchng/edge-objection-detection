import json
import cv2
import numpy as np
from .misc import to_sub_image_coord


class TrafficAnalyzer:

    def __init__(self, camera_id, config, camera_pose):
        self.camera_id = camera_id
        self.config = config
        self.camera_pose = camera_pose

        self.result_history = []
        self.analyzer_bboxes = []
        self.analyzer_img_bboxes = []

        if 'traffic_analyzers' in config:
            for analyzer_points in config['traffic_analyzers']:
                utm_points = []
                img_points = []
                for latlon_point in analyzer_points:
                    utm_point = camera_pose.to_utm_world_coord(latlon_point)
                    utm_points.append(utm_point[:2])  # ignore last 0

                    img_point = camera_pose.project_world_to_image_coordinate_vec([utm_point])[0]
                    img_points.append(to_sub_image_coord(img_point, config))

                self.analyzer_bboxes.append(np.array(utm_points, dtype=np.float32))
                self.analyzer_img_bboxes.append(np.array(img_points, dtype=np.int32))

    def visualize_img(self, img, results=None):
        """Draw analyzer bounding boxes in the image space"""
        for image_bbox in self.analyzer_img_bboxes:
            cv2.polylines(img, [image_bbox], True, (255, 0, 0), 3)

        if results is not None:
            for img_bbox, speed in zip(self.analyzer_img_bboxes, results):
                cv2.putText(img, '%.1f m/s' % speed, tuple(img_bbox[0, :].astype(np.int32)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, [255, 0, 255], 3, cv2.LINE_AA)

    def analyze(self, tracker_results):
        final_results = []

        results = [[] for _ in range(len(self.analyzer_bboxes))]
        for lat, lon, speed_x, speed_y in tracker_results:
            utm_point = self.camera_pose.to_utm_world_coord((lat, lon))[:2]
            for i, bbox in enumerate(self.analyzer_bboxes):
                # print(i, bbox)
                if cv2.pointPolygonTest(bbox, utm_point, False) > 0:
                    # the car is inside of the defined bounding box
                    results[i].append((speed_x, speed_y))

        # now average speed and report
        for result in results:
            speed = 40 * 1000/3600.0  # assuming 40km/h
            if len(result) > 0:
                speed = np.array(result).mean(0)  # average per x and y
                x_speed, y_speed = speed[0], speed[1]
                speed = np.sqrt(x_speed ** 2 + y_speed ** 2)
            final_results.append(speed)

        return final_results

    def average_and_produce(self, analyzer_results, producer=None):
        if len(self.analyzer_bboxes) == 0:
            return

        result_count = 10
        if len(self.result_history) < result_count:
            self.result_history.append(analyzer_results)

        if len(self.result_history) >= result_count:
            mean_result = list(np.array(self.result_history).mean(0))
            self.result_history = []

            topic_name = 'TrafficVelocityAnalyzer'
            for idx, speed in enumerate(mean_result):
                if producer is not None:
                    producer.send(topic_name,
                                  bytes(json.dumps({
                                      'camera_id': self.config['device_id'],
                                      'roi': 'roi-%i' % idx,
                                      'velocity': speed
                                  }), 'utf8'))



