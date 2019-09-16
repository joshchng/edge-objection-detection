import time
from mask_rcnn import CLASSES

BICYCLE_OBJECT_TYPE = CLASSES.index("bicycle")
TOPIC_NAME = 'TrafficAnalyzerc899af1a-0235-491c-9ddc-93222b48112b.events'
MIN_INTERVAL = 5


class BicycleDetectionPublisher(object):

    def __init__(self, kafka_producer):
        self.kafka_producer = kafka_producer
        self.last = time.time()

    def publish_detection(self, result):
        for r in result:
            if r[-1] == BICYCLE_OBJECT_TYPE:
                print("bicycle detected")
                break
