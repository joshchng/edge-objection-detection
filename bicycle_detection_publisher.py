import time
from mask_rcnn import CLASSES

BICYCLE_OBJECT_TYPE = CLASSES.index("bicycle")
TOPIC_NAME = 'TrafficAnalyzerc899af1a-0235-491c-9ddc-93222b48112b.events'
MIN_INTERVAL = 4


class BicycleDetectionPublisher(object):

    def __init__(self, kafka_producer):
        self.kafka_producer = kafka_producer
        self.last_time = time.time()

    def publish_detection(self, results):
        for result in results:
            if result[-1] == BICYCLE_OBJECT_TYPE:
                current_time = time.time()
                if time.time() - self.last_time > MIN_INTERVAL:
                    self.last_time = current_time
                    print("bicycle detected")
                    if self.kafka_producer is not None:
                        self.kafka_producer.send(TOPIC_NAME,
                                                 bytes('{"direction": "1-1",'
                                                       '"source": "Source 0",'
                                                       '"destination": "Destination 0",'
                                                       '"category": "BIKE", "velocity": 5}', "utf8"))
