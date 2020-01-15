import unittest

import os
import sys
import time
import utm
import math

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.tracker.tracker_speed import SpeedTracker


class SpeedTrackerTest(unittest.TestCase):

    def test_speed(self):
        tracker = SpeedTracker()

        latitude, longitude = 52.513190, 13.329598
        x, y = utm.from_latlon(latitude, longitude)[:2]

        tracker.track(latitude, longitude, 1)

        x_speed = 10
        y_speed = 3
        dt = 0.1

        state = None
        for i in range(10):
            time.sleep(dt)
            latitude, longitude = utm.to_latlon(x + i*x_speed*dt, y + i*y_speed*dt, 33, 'U')
            state = tracker.track(latitude, longitude, 1)

        # allow 10% error
        self.assertLessEqual(abs(x_speed - state[2]), 0.1 * x_speed)
        self.assertLessEqual(abs(y_speed - state[3]), 0.1 * y_speed)

        # tracker cleanup
        time.sleep(5)
        tracker.remove_old_trackers(time_difference=3)
        self.assertEqual(len(tracker.trackers), 0)

    def test_multi_tracker(self):
        tracker = SpeedTracker()

        # 2 trackers
        latitude1, longitude1 = 52.513190, 13.329598
        latitude2, longitude2 = 52.512174, 13.316932
        tracked_id1, tracked_id2 = 1, 2
        x_speed1, x_speed2 = 10, 20
        dt = 0.1

        state1, state2 = None, None
        for i in range(10):
            time.sleep(dt)

            # object1
            x, y = utm.from_latlon(latitude1, longitude1)[:2]
            latitude, longitude = utm.to_latlon(x + i * x_speed1 * dt, y, 33, 'U')
            state1 = tracker.track(latitude, longitude, tracked_id1)

            # object2
            x, y = utm.from_latlon(latitude2, longitude2)[:2]
            latitude, longitude = utm.to_latlon(x + i * x_speed2 * dt, y, 33, 'U')
            state2 = tracker.track(latitude, longitude, tracked_id2)

        # allow 10% error
        self.assertLessEqual(abs(x_speed1 - state1[2]), 0.1 * x_speed1)
        self.assertLessEqual(abs(x_speed2 - state2[2]), 0.1 * x_speed2)



