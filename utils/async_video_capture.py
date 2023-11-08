"""Grab the camera images in a asynchronous manner."""

import threading
import cv2


class ASyncVideoCapture:
    """An asynchronous camera capture class wrapping cv2.VideoCapture."""

    def __init__(self, video_url):
        self.video_url = video_url
        self.video_capture = cv2.VideoCapture()
        self.started = False
        self.thread = None
        self.read_lock = threading.Lock()
        self.grabbed = False
        self.frame = None
        self.frame_index = 0

    def start(self):
        """Starts the thread to capture the frames."""
        if self.started:
            print('[!] Asynchronous video capturing has already been started.')
            return None
        if not self.video_capture.open(self.video_url):
            return None
        # grab at least a frame
        self.grabbed, self.frame = self.video_capture.read()
        if not self.grabbed:
            return None
        self.frame_index += 1

        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.start()
        return self

    def update(self):
        """Captures frames."""
        while self.started:
            grabbed, frame = self.video_capture.read()
            with self.read_lock:
                if self.grabbed:
                    self.frame_index += 1
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        """Works like cv2.VideoCapture.read() but returns also the frame index."""
        with self.read_lock:
            frame_index = self.frame_index
            frame = self.frame
            grabbed = self.grabbed
        return grabbed, frame_index, frame

    def stop(self):
        """Stops the async thread."""
        self.started = False
        self.thread.join()

    def __exit__(self, exec_type, exc_value, traceback):
        self.video_capture.release()


class SyncVideoCapture:
    """Normal video capture but with the same methods as the ASyncVideoCapture."""

    def __init__(self, video_url):
        self.video_capture = cv2.VideoCapture()
        self.video_url = video_url
        self.started = False
        self.frame_index = 0

    def start(self):
        """Initializes the video capture."""
        if self.started:
            print('[!] Asynchronous like video capturing has already been started.')
            return None
        ret = self.video_capture.open(self.video_url)
        if not ret:
            print('cv2.VideoCapture reports problem loading file! >>', ret)
            return None

        return self

    def read(self):
        """ASyncVideoCapture.update()"""
        grabbed, frame = self.video_capture.read()
        if grabbed:
            self.frame_index += 1
        return grabbed, self.frame_index, frame

    def update(self):
        """ASyncVideoCapture.update() like method."""
        pass

    def stop(self):
        """Mocks ASyncVideoCapture.stop() like method."""
        self.started = False
