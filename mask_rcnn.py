import time
import cv2
import torch
import torchvision


CONFIDENCE = 0.4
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


def detect_objects(img, result_img=None):
    t = time.time()
    image_tensor = torchvision.transforms.functional.to_tensor(img)
    if use_gpu:
        image_tensor = image_tensor.cuda()
    output = model([image_tensor])[0]
    #print('executed in %.3fs' % (time.time() - t))

    result = []
    for box, label, score in zip(output['boxes'], output['labels'], output['scores']):
        if score > CONFIDENCE and COCO_CLASSES[label] in CLASSES:
            # bottom mid point
            # result.append([int((box[0] + box[2])*0.5), int(box[3]), CLASSES.index(COCO_CLASSES[label])])
            box, score = box.numpy(), score.numpy()
            result.append([box[0], box[1], box[2], box[3], float(score), CLASSES.index(COCO_CLASSES[label])])

            if result_img is not None:
                c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
                cv2.rectangle(result_img, c1, c2, [255, 0, 0], thickness=1)

    if result_img is not None:
        cv2.imshow('Object Detection', result_img)
        cv2.waitKey(1)
    print(result)
    return result

