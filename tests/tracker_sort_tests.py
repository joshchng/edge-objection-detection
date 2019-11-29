import unittest

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.tracker.tracker_sort import MultiClassTrackerSort


class MultiClassTrackerSortTest(unittest.TestCase):

    def test_empty_input(self):
        tracker = MultiClassTrackerSort(max_age=1, min_hits=0)
        self.assertFalse(tracker.track([]))

    def test_track(self):
        tracker = MultiClassTrackerSort(max_age=2, min_hits=0)
        tracked_objects = tracker.track([[0, 0, 10, 10, 1, 'ship']])
        self.assertIn('ship', tracked_objects)
        self.assertTrue(np.allclose(tracked_objects['ship'][0][:5], np.array([0, 0, 10, 10, 1])))
        tracked_objects = tracker.track([])
        print(tracked_objects)
        #self.assertIn('ship', tracked_objects)
        #self.assertTrue(np.allclose(tracked_objects['ship'][0][:5], np.array([0, 0, 10, 10, 1])))
