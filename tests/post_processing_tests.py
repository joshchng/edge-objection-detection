import unittest

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.post_processing import merge_car_detections


class PostProcessingTest(unittest.TestCase):

    def test_empty_detections(self):
        result = merge_car_detections([])
        self.assertFalse(result)

    def test_non_car_detections(self):
        detections = [[0, 0, 1, 1, 1, 0], [4, 4, 5, 5, 0.76, 1]]
        self.assertEqual(merge_car_detections(detections), detections)

    def test_mixed_detections(self):
        detections = [[0, 0, 1, 1, 1, 0], [4, 4, 5, 5, 0.76, 2], [10, 10, 12, 12, 0.76, 2]]
        self.assertEqual(merge_car_detections(detections, iou_threshold=1), detections)

    def test_merged_detections(self):
        detections = [[0, 0, 1, 1, 1, 0], [4, 4, 5, 5, 0.76, 2], [4, 4, 5.01, 5, 1, 4]]
        merged_detections = [[0, 0, 1, 1, 1, 0], [4, 4, 5.01, 5, 1, 2]]
        self.assertEqual(merge_car_detections(detections), merged_detections)
        self.assertEqual(merge_car_detections(detections, iou_threshold=1), detections)

