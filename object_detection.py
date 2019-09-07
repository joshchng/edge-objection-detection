"""Object detection using Mask RCNN."""

import os
import sys
import json
import time
import argparse

import torch
import torchvision

import cv2
import numpy as np

from utils.async_video_capture import ASyncVideoCapture


CONFIDENCE = 0.3
CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck']
COCO_CLASSES = ['unlabeled', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                'traffic light', 'fire hydrant', 'street sign', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'hat', 'backpack', 'umbrella',
                'shoe', 'eye glasses', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
                'plate', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
                'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
                'bed', 'mirror', 'dining table', 'window', 'desk', 'toilet', 'door', 'tv', 'laptop', 'mouse',
                'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'blender',
                'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']


torch.set_grad_enabled(False)
use_gpu = torch.cuda.is_available()
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model = model.eval()
if use_gpu:
    model = model.cuda()


def process_camera():
    last_frame_index = 0
    video_capture = ASyncVideoCapture(config['video_url'])
    video_capture.start()
    try:
        while True:
            ret, frame_index, full_img = video_capture.read()
            if not ret:
                break

            if frame_index > last_frame_index:
                if frame_index - last_frame_index > 1:
                    print("missed frames: %d" % (frame_index - last_frame_index))
                last_frame_index = frame_index

                sub_bgr_img = full_img[config['start_height']:config['end_height'],
                                       config['start_width']:config['end_width'], :]
                sub_rgb_img = cv2.cvtColor(sub_bgr_img, cv2.COLOR_BGR2RGB)

                t = time.time()
                image_tensor = torchvision.transforms.functional.to_tensor(sub_rgb_img)
                if use_gpu:
                    image_tensor = image_tensor.cuda()
                output = model([image_tensor])[0]
                print('executed in %.3fs' % (time.time() - t))

                if args.visualize:
                    for box, label, score in zip(output['boxes'], output['labels'], output['scores']):
                        if score > CONFIDENCE and COCO_CLASSES[label] in CLASSES:
                            color = [255, 0, 0]
                            c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
                            cv2.rectangle(sub_bgr_img, c1, c2, color, thickness=1)
                    cv2.imshow('Object Detection', sub_bgr_img)
                    cv2.waitKey(1)

    except KeyboardInterrupt:
        pass
    video_capture.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Object detection using Mask RCNN',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bootstrap-server-ip", type=str, default=os.environ.get('KAFKA_HOST', '130.149.154.210'),
                        help='bootstrap server IP')
    parser.add_argument("--bootstrap-server-port", type=int, default=int(os.environ.get('KAFKA_PORT', '9092')),
                        help='bootstrap server port')
    parser.add_argument("--production", type=bool, default=False)

    parser.add_argument("--visualize", type=bool, default=True)
    parser.add_argument("--camera-id", type=str, default='H2', help='camera id')
    args = parser.parse_args()

    _configs = json.load(open(os.path.join(os.path.dirname(__file__), 'config.json')))
    if args.camera_id not in _configs:
        print("'%s' doesn't exist! available camera IDs are %s" % (args.camera_id, list(_configs.keys())))
        sys.exit(1)
    config = _configs[args.camera_id]
    print(config)

    process_camera()

