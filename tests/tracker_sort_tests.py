import unittest

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.tracker.tracker_sort import MultiClassTrackerSort


class MultiClassTrackerSortTest(unittest.TestCase):

    def test_empty_input(self):
        tracker = MultiClassTrackerSort(max_age=0, min_hits=0)
        self.assertFalse(tracker.track([]))

    def test_tracker(self):
        tracker = MultiClassTrackerSort(max_age=1, min_hits=0)
        tracked_objects = tracker.track([[0, 0, 10, 10, 1, 'ship']])
        self.assertIn('ship', tracked_objects)
        self.assertTrue(np.allclose(tracked_objects['ship'][0][:5], np.array([0, 0, 10, 10, 1])))
        tracked_objects = tracker.track([])
        print(tracked_objects)
        self.assertIn('ship', tracked_objects)
        self.assertTrue(np.allclose(tracked_objects['ship'][0][:5], np.array([0, 0, 10, 10, 1])))
        tracker.track([])
        tracker.track([])
        tracker.track([])
        tracked_objects = tracker.track([])
        self.assertEqual(len(tracked_objects['ship']), 0)

    def test_tracker_min_hits(self):
        tracker = MultiClassTrackerSort(max_age=1, min_hits=1)
        tracked_objects = tracker.track([[0, 0, 10, 10, 1, 'ship']])
        self.assertEqual(len(tracked_objects['ship']), 0)
        tracker.track([[0, 0, 10, 10, 1, 'ship']])
        self.assertGreaterEqual(len(tracked_objects['ship']), 0)
