"""Object detection using Mask RCNN."""

import os
import sys
import json
import time
import argparse
import cv2
import utm
import math
from kafka import KafkaProducer

from mask_rcnn import detect_objects, CLASSES
from bicycle_detection_publisher import BicycleDetectionPublisher
from utils.async_video_capture import ASyncVideoCapture, SyncVideoCapture
from utils.camera_info import CameraInfo
from utils.camera_pose_calibration import CameraPoseCalibration
from utils.post_processing import merge_car_detections
from utils.tracker.tracker_sort import MultiClassTrackerSort
from utils.visualization import show_result_image, draw_object_detection_results, draw_tracker_results


def to_full_image_coord(p):
    return p[0]+config['start_width'], p[1]+config['start_height']
def to_sub_image_coord(p):
    return p[0]-config['start_width'], p[1]-config['start_height']

def str2bool(v):
  return v.lower() in ("yes", "true", "t", "1")

last_check = 0
def touch(path):
    """ Update timestamp on file every 10 seconds """
    global last_check
    if last_check + 10 < time.time():
        with open(path, 'a'):
            os.utime(path, None)
        last_check = time.time()

utm_origin_coord = None
def to_utm_world_coord(p, normalized=True):
    global utm_origin_coord
    if normalized and utm_origin_coord is None:
        # is the first calibration point as the normalization origin
        utm_origin_coord = utm.from_latlon(*config['calibration_xy_latlon_coords'][0][1])[:2]
    p = utm.from_latlon(p[0], p[1])[:2]
    if normalized:
        p = (p[0]-utm_origin_coord[0], p[1]-utm_origin_coord[1])
    # add 0 as z-th axis
    return (p[0], p[1], 0)
def to_latlon_coord(p, normalized=True):
    p = p[:2]  # remove z-th axis
    if normalized:
        p = (p[0]+utm_origin_coord[0], p[1]+utm_origin_coord[1])
    # 33-U -> Berlin
    return utm.to_latlon(p[0], p[1], 33, 'U')
def draw_calbiration_points(sub_img):
    for p in img_xy_coords:
        cv2.circle(sub_img, to_sub_image_coord(p), 20, (0, 0, 255), -1)

    if camera_pose != None:
        for p in camera_pose.project_world_to_image_coordinate_vec(world_coords):
            cv2.circle(sub_img, to_sub_image_coord(p), 10, (0, 255, 0), -1)


def process_camera():
    global tracking_history

    last_frame_index = 0
    last_frame_index_time = time.time()
    if args.stream:
        url = config['stream_url']
        video_capture = ASyncVideoCapture(url)
    else:
        url = config['video_url']
        video_capture = SyncVideoCapture(url)

    is_canceled = False
    video_capture.start()
    try:
        while True:
            ret, frame_index, full_img = video_capture.read()
            if not ret:
                return is_canceled
            if full_img is None:
                return is_canceled
            if full_img.shape[:2] != (config['height'],config['width']):
                return is_canceled

            if frame_index > last_frame_index:
                # if frame_index - last_frame_index > 1:
                #    print("missed frames: %d" % (frame_index - last_frame_index))
                last_frame_index = frame_index
                last_frame_index_time = time.time()

                sub_bgr_img = full_img[config['start_height']:config['end_height'],
                                       config['start_width']:config['end_width'], :]
                sub_rgb_img = cv2.cvtColor(sub_bgr_img, cv2.COLOR_BGR2RGB)

                if args.visualize:
                    draw_calbiration_points(sub_bgr_img)

                object_detection_results = detect_objects(sub_rgb_img)
                object_detection_results = merge_car_detections(object_detection_results)
                if args.visualize:
                    draw_object_detection_results(sub_bgr_img, object_detection_results)

                if args.tracker:
                    tracker_results = tracker.track(object_detection_results)
                    if args.visualize:
                        draw_tracker_results(sub_bgr_img, tracker_results)

                    object_detection_results = []
                    for object_type, objects in tracker_results.items():
                        for obj in objects:
                            # bottom mid point
                            object_detection_results.append([int((obj[0] + obj[2]) * 0.5), int(obj[3]),
                                                             int(obj[4]),  # tracked id
                                                             object_type])
                else:
                    object_detection_results = [[int((obj[0] + obj[2]) * 0.5), int(obj[3]),
                                                 -1,  # no tracked id
                                                 obj[-1]] for obj in object_detection_results]

                # t = time.time()
                result = []
                tracked_ids = []
                for r in object_detection_results:
                    xy = to_full_image_coord(r[:2])
                    tracked_id, object_type = r[-2], r[-1]
                    if camera_pose is not None:
                        is_valid, coord = camera_pose.project_image_to_world_coordinate_vec([xy], obj_height=0)
                        is_valid, coord = is_valid[0], coord[0]
                        if is_valid:
                            try:
                                # find out parked cars
                                if tracked_id >= 0 and object_type > 1:
                                    # only if tracked and not person=0 and bicycle=1

                                    tracked_ids.append(tracked_id)
                                    if tracked_id in tracking_history:
                                        start_t, start_coord = tracking_history[tracked_id]
                                        if time.time() - start_t > args.parking_min_duration:
                                            distance = math.sqrt((start_coord[0]-coord[0])**2
                                                                 + (start_coord[1]-coord[1])**2)
                                            if distance < args.parking_max_distance:
                                                object_type = len(CLASSES)
                                    else:
                                        tracking_history[tracked_id] = [time.time(), coord[:2]]

                                if config['utm_rotation'] != 0:
                                    angle = math.radians(config['utm_rotation'])
                                    coord = [math.cos(angle)*coord[0] - math.sin(angle)*coord[1],
                                             math.sin(angle)*coord[0] + math.cos(angle)*coord[1]]
                                coord = [coord[0] + config['utm_dx'], coord[1] + config['utm_dy']]
                                coord = to_latlon_coord(coord)
                                result.append([coord[0], coord[1], object_type])
                            except:
                                print("can' convert UTM coordinate (%f,%f)" % (coord[0], coord[1]))
                        #print('{"type":"Feature","properties":{},"geometry": {"type":"Point","coordinates": [%f,%f]}},'
                        #      % (coord[1], coord[0]))

                if args.visualize:
                    show_result_image(sub_bgr_img)

                tracking_history = {k: v for k, v in tracking_history.items() if k in tracked_ids}
                if args.bicycle:
                    bicycle_detection_publisher.publish_detection(result)
                if args.production:
                    producer.send("%s_object_detection" % args.camera_id,
                                  bytes(json.dumps(result), 'utf8'))
                if args.health:
                    touch(args.health)

                # print('executed in %.3fs' % (time.time() - t))
                # print(result)
                # cv2.imwrite('test.png', sub_bgr_img)
                # sys.exit(1)
            else:
                if time.time() - last_frame_index_time > 30:
                    print("no new frame received for 30 seconds")
                    return is_canceled
    except KeyboardInterrupt:
        is_canceled = True
    # video_capture.stop()  # we will kill anyway the process
    return is_canceled


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Object detection using Mask RCNN',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bootstrap-server-ip", type=str, default=os.environ.get('KAFKA_HOST', '130.149.154.210'),
                        help='bootstrap server IP')
    parser.add_argument("--bootstrap-server-port", type=int, default=int(os.environ.get('KAFKA_PORT', '9092')),
                        help='bootstrap server port')

    parser.add_argument("--production", action='store_true', default=str2bool(os.environ.get('PRODUCTION', 'False')))
    parser.add_argument("--visualize", action='store_true', help="visualize the detection results.")
    parser.add_argument("--stream", action='store_true', default=str2bool(os.environ.get('STREAM', 'False')),
                        help="process the camera stream instead of a recorded file")
    parser.add_argument("--tracker", action='store_true', default=str2bool(os.environ.get('TRACKER', 'False')),
                        help="enable the multi object tracker")
    parser.add_argument("--bicycle", action='store_true', default=str2bool(os.environ.get('BICYCLE', 'False')),
                        help="publish the bicycle detection result for DENM")

    parser.add_argument("--camera-id", type=str, default=os.environ.get('CAMERA', 'H2'), help='camera id')
    parser.add_argument("--health", type=str, default="healthy")

    parser.add_argument("--parking-min-duration", type=int, default=10, help='parking min duration in seconds')
    parser.add_argument("--parking-max-distance", type=int, default=3, help='parking max distance error in meter')

    args = parser.parse_args()

    _configs = json.load(open(os.path.join(os.path.dirname(__file__), 'config.json')))
    if args.camera_id.upper() not in _configs:
        print("'%s' doesn't exist! available camera IDs are %s" % (args.camera_id, list(_configs.keys())))
        sys.exit(1)
    config = _configs[args.camera_id.upper()]
    print(config)

    world_coords, img_xy_coords = [], []
    for calibration_entry in config['calibration_xy_latlon_coords']:
        img_xy_coords.append(calibration_entry[0])
        world_coords.append(to_utm_world_coord(calibration_entry[1]))
    camera_info = CameraInfo(width=config['width'], height=config['height'],
                             diagonal_opening_angle=config['diagonal_opening_angle'])
    camera_pose = CameraPoseCalibration(camera_info, world_coords, img_xy_coords)
    try:
        camera_pose.calibrate()
    except Exception as e:
        camera_pose = None
        print("Pose estimation failed", e)

    if args.production:
        print("Kafka bootstrap server '%s:%i'" % (args.bootstrap_server_ip, args.bootstrap_server_port))
        brokers = '%s:%i' % (args.bootstrap_server_ip, args.bootstrap_server_port)
        producer = KafkaProducer(bootstrap_servers=brokers)
    else:
        producer = None
    if args.bicycle:
        assert args.camera_id == 'H1bicycle'
        bicycle_detection_publisher = BicycleDetectionPublisher(producer)
    else:
        bicycle_detection_publisher = None

    if args.health:
        touch(args.health)

    # while True:
    tracking_history = {}
    tracker = MultiClassTrackerSort(max_age=config['tracker_max_age'],
                                    min_hits=config['tracker_min_hits'])

    is_canceled_by_interrupt = process_camera()
    if is_canceled_by_interrupt:
        print("process_camera interrupted, exiting...")
        os._exit(0)
    else:
        print("process_camera interrupted, will start again!")
        os._exit(1)
