import unittest

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.async_video_capture import SyncVideoCapture, ASyncVideoCapture


class SyncVideoCaptureTest(unittest.TestCase):

    def test_sync_video_capture(self):
        # open a invalid video
        video_capture = SyncVideoCapture('')
        self.assertIsNone(video_capture.start())
        video_capture.update()
        video_capture.stop()
        grabbed, frame_index, frame = video_capture.read()
        self.assertFalse(grabbed)
        self.assertIsNone(frame)

        # valid video
        video_capture = SyncVideoCapture(os.path.join(os.path.dirname(__file__), 'h2.mkv'))
        self.assertIsNotNone(video_capture.start())
        video_capture.update()
        grabbed, frame_index, frame = video_capture.read()
        self.assertTrue(grabbed)
        self.assertEqual(frame_index, 1)
        video_capture.update()
        grabbed, frame_index, frame = video_capture.read()
        self.assertTrue(grabbed)
        self.assertEqual(frame_index, 2)
        self.assertIsNotNone(frame)
        video_capture.stop()


class ASyncVideoCaptureTest(unittest.TestCase):

    def test_async_video_capture(self):
        # open a invalid video
        video_capture = ASyncVideoCapture('')
        self.assertIsNone(video_capture.start())
        grabbed, frame_index, frame = video_capture.read()
        self.assertFalse(grabbed)
        self.assertIsNone(frame)

        # valid video
        video_capture = ASyncVideoCapture(os.path.join(os.path.dirname(__file__), 'h2.mkv'))
        self.assertIsNotNone(video_capture.start())
        grabbed, frame_index, frame = video_capture.read()
        self.assertTrue(grabbed)
        self.assertGreaterEqual(frame_index, 1)
        self.assertIsNotNone(frame)
        video_capture.stop()

