"""Object detection using Mask RCNN."""

import os
import sys
import json
import logging
import time
import argparse
import cv2
import math
from kafka import KafkaProducer

from bicycle_detection_publisher import BicycleDetectionPublisher
from utils.async_video_capture import ASyncVideoCapture, SyncVideoCapture
try:
    from utils.async_video_capture_mv import MVSyncVideoCapture
except ModuleNotFoundError:
    # mvIMPACT module not installed?
    logging.warning('ModuleNotFound: (was mvIMPACT installed?)')

from utils.camera_pose_calibration import CameraPoseCalibration
from utils.post_processing import merge_car_detections
from utils.tracker.tracker_sort import MultiClassTrackerSort
from utils.misc import to_full_image_coord
from utils.visualization import show_result_image, draw_object_detection_results, draw_tracker_results, \
    draw_calbiration_points


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


log = logging.getLogger(__name__)

last_check = 0


def touch(path):
    """ Update timestamp on file every 10 seconds """
    global last_check
    if last_check + 10 < time.time():
        with open(path, 'a'):
            os.utime(path, None)
        last_check = time.time()


def process_camera():
    global tracking_history
    
    start_ptime = time.perf_counter()
    last_frame_index = 0
    last_frame_index_time = time.time()
    if args.stream:
        url = config['stream_url']
        device_id = config.get('device_id', None)
        
        if url is not None and device_id is None:
            print('using stream_url:', url)
            video_capture = ASyncVideoCapture(url)
        elif url is None and device_id is not None:
            print('using MV gigE-cam interface for:', device_id)
            video_capture = MVSyncVideoCapture(device_id)
        else:
            raise RuntimeError('either stream_url, *OR* device_url need to be set in config.json')
    else:
        url = config['video_url']
        print('using file input (recorded):', url)
        video_capture = SyncVideoCapture(url)

    is_canceled = False
    consec_err_count = 0  # keep track of errors (mv cameras tend to do strange things)
    video_capture.start()
    try:
        while True:
            t = time.time()
            ret, frame_index, full_img = video_capture.read()
            if (not ret) or (full_img is None):
                consec_err_count += 1
                print('No frame / source exhausted', '(#%s)' % consec_err_count)
                if args.stream:  # TODO add a 'loop' parameter?
                    if consec_err_count > 15:
                        print('Too many consecutive errors, exiting.')
                        break
                else:
                    # we have a (local?) video file
                    print("Probably reached end of recording. Restarting video file..")
                    video_capture.start()  # restart video after finishing all frames
                continue
            if full_img.shape[:2] != (config['height'], config['width']):
                print("invalid/unexpected resolution.")
                print("  expected:", (config['height'], config['width']), "got:", full_img.shape[:2])
                break

            consec_err_count = 0  # reset error count on successful frame
            if frame_index > last_frame_index:
                # if frame_index - last_frame_index > 1:
                #    print("missed frames: %d" % (frame_index - last_frame_index))
                last_frame_index = frame_index
                last_frame_index_time = time.time()

                sub_bgr_img = full_img[config['start_height']:config['end_height'],
                              config['start_width']:config['end_width'], :]
                sub_rgb_img = cv2.cvtColor(sub_bgr_img, cv2.COLOR_BGR2RGB)

                if args.visualize:
                    draw_calbiration_points(sub_bgr_img, config, camera_pose)

                object_detection_results = detect_objects(sub_rgb_img)
                object_detection_results = merge_car_detections(object_detection_results)
                if args.visualize:
                    draw_object_detection_results(sub_bgr_img, object_detection_results)

                if args.tracker:
                    tracker_results = tracker.track(object_detection_results)
                    if args.visualize:
                        # draw_tracker_results(sub_bgr_img, tracker_results, tracking_history)
                        pass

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
                result_for_analyzer = []
                for r in object_detection_results:
                    sub_xy = r[:2]
                    xy = to_full_image_coord(sub_xy, config)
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
                                        start_t, start_coord, _ = tracking_history[tracked_id]
                                        if time.time() - start_t > args.parking_min_duration:
                                            distance = math.sqrt((start_coord[0] - coord[0]) ** 2
                                                                 + (start_coord[1] - coord[1]) ** 2)
                                            if distance < args.parking_max_distance:
                                                object_type = len(CLASSES)
                                    else:
                                        tracking_history[tracked_id] = [time.time(), coord[:2], sub_xy]

                                if config['utm_rotation'] != 0:
                                    angle = math.radians(config['utm_rotation'])
                                    coord = [math.cos(angle) * coord[0] - math.sin(angle) * coord[1],
                                             math.sin(angle) * coord[0] + math.cos(angle) * coord[1]]
                                coord = [coord[0] + config['utm_dx'], coord[1] + config['utm_dy']]
                                coord = camera_pose.to_latlon_coord(coord)

                                if args.tracker:
                                    speed_result = speed_tracker.track(coord[0], coord[1], tracked_id)
                                    if speed_result is not None:
                                        x_speed, y_speed = speed_result[2], speed_result[3]
                                        future_lat, future_lon = speed_result[4], speed_result[5]
                                        speed = math.sqrt(x_speed**2 + y_speed**2)
                                        orientation = (math.atan2(y_speed, x_speed) + math.pi) * 180 / math.pi
                                        result.append([coord[0], coord[1], object_type,
                                                       tracked_id, orientation, speed,
                                                       future_lat, future_lon])
                                        if object_type >= 2:
                                            # not pedestrian and not bicycle
                                            result_for_analyzer.append([coord[0], coord[1], x_speed, y_speed])
                                    else:
                                        result.append([coord[0], coord[1], object_type,
                                                       tracked_id, 0, 0, coord[0], coord[1]])
                                    # print(result[-1])
                                else:
                                    result.append([coord[0], coord[1], object_type, -1, 0, 0, coord[0], coord[1]])
                            except:
                                print("can' convert UTM coordinate (%f,%f)" % (coord[0], coord[1]))
                        # print('{"type":"Feature","properties":{},"geometry": {"type":"Point","coordinates": [%f,%f]}},'
                        #      % (coord[1], coord[0]))

                if args.tracker:
                    # traffic analyzer should run only if there is a speed tracker
                    analyzer_results = traffic_analyzer.analyze(result_for_analyzer)
                    if args.visualize:
                        traffic_analyzer.visualize_img(sub_bgr_img, analyzer_results)
                    traffic_analyzer.average_and_produce(analyzer_results, producer)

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
                    break
            if args.verbose:
                print("%.3fs" % (time.time()-t))
    except KeyboardInterrupt:
        is_canceled = True
    
    end_ptime = time.perf_counter()
    fps = frame_index / (end_ptime - start_ptime)
    # video_capture.stop()  # we will kill anyway the process
    print("Process 'finished' after", frame_index, "frames (%s fps)." % fps)
    return is_canceled


if __name__ == '__main__':
    def str2bool(v):
        return v.lower() in ("yes", "true", "t", "1")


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

    parser.add_argument("--detection-algorithm", choices=['mask-rcnn', 'efficient-det'],
                        default=os.environ.get('DETECTION', 'mask-rcnn'),
                        help='Object detection algorithm')

    parser.add_argument("--verbose", action='store_true', default=str2bool(os.environ.get('VERBOSE', 'False')),
                        help="print more information")
    parser.add_argument("--compression", choices=['gzip', 'lz4', 'snappy', 'None'], 
                        default=os.environ.get('COMPRESSION', 'gzip'),
                        help="compression method used in KafkaProducer")
    args = parser.parse_args()

    _configs = json.load(open(os.path.join(os.path.dirname(__file__), 'config.json')))
    if args.camera_id.upper() not in _configs:
        print("'%s' doesn't exist! available camera IDs are %s" % (args.camera_id, list(_configs.keys())))
        sys.exit(1)
    config = _configs[args.camera_id.upper()]
    print('using config for:', args.camera_id.upper())
    print('  ', config)

    camera_pose = CameraPoseCalibration(config)
    try:
        camera_pose.calibrate()
    except Exception as e:
        camera_pose = None
        print("Pose estimation failed", e)

    if args.detection_algorithm == 'mask-rcnn':
        from mask_rcnn import detect_objects, CLASSES
    elif args.detection_algorithm == 'efficient-det':
        from efficient_detection import detect_objects, CLASSES
    else:
        print("unknown detection algorithm:", args.detection_algorithm)
        sys.exit(1)

    # check connetion / connect
    print("Kafka bootstrap server '%s:%i'" % (args.bootstrap_server_ip, args.bootstrap_server_port))
    brokers = '%s:%i' % (args.bootstrap_server_ip, args.bootstrap_server_port)
    print("  targeted topic:", "%s_object_detection" % args.camera_id)
    print("PRODUCTION:", args.production)
    try:
        producer = KafkaProducer(bootstrap_servers=brokers,
                                 compression_type=args.compression if args.compression != 'None' else None)
    except Exception as e:
        log.error("Could not connect to Kafka broker!")
        log.exception(e)
        if args.production:
            raise
    if not args.production:
        producer = None  # to not send messages
    
    if args.bicycle:
        assert args.camera_id == 'H1bicycle'
        bicycle_detection_publisher = BicycleDetectionPublisher(producer)
    else:
        bicycle_detection_publisher = None

    if args.health:
        touch(args.health)

    tracking_history = {}
    tracker = MultiClassTrackerSort(max_age=config['tracker_max_age'],
                                    min_hits=config['tracker_min_hits'])

    from utils.tracker.tracker_speed import SpeedTracker
    speed_tracker = SpeedTracker()

    from utils.traffic_analyzer import TrafficAnalyzer
    traffic_analyzer = TrafficAnalyzer(args.camera_id, config, camera_pose)

    is_canceled_by_interrupt = process_camera()
    if is_canceled_by_interrupt:
        print("process_camera interrupted, exiting...")
        os._exit(0)
    else:
        print("process_camera interrupted, will start again!")
        time.sleep(3)  # give some slack when crashing.
        os._exit(1)
