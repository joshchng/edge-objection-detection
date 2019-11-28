import unittest

import cv2
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# following 2 lines enable to download the pretrained Mask RCNN model.
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from mask_rcnn import detect_objects, CLASSES


class MaskRCNNTest(unittest.TestCase):

    def test_car_detection(self):
        bgr_img = cv2.imread(os.path.join(os.path.dirname(__file__), 'car.jpg'))
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        results = detect_objects(rgb_img)
        self.assertEqual(len(results), 1, "only a car must be detected!")
        self.assertEqual(results[0][-1], CLASSES.index("car"))
