""""""

from os.path import *
import sys
import time
from typing import Union

sys.path.append(join(dirname(realpath(__file__)), 'yet-another-efficient-det'))

import cv2
import numpy as np
import torch
from torchvision import transforms
from torchvision.ops.boxes import batched_nms

from backbone import EfficientDetBackbone
from efficientdet.utils import BBoxTransform, ClipBoxes

torch.set_grad_enabled(False)
use_cuda = torch.cuda.is_available()
use_float16 = True
torch.backends.cudnn.fastest = True
torch.backends.cudnn.benchmark = True

COMPOUND_COEF = 2
CONFIDENCE = 0.2
IOU_THRESHOLD = 0.2

CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck']
obj_list = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', '', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
            'cow', 'elephant', 'bear', 'zebra', 'giraffe', '', 'backpack', 'umbrella', '', '', 'handbag', 'tie',
            'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
            'skateboard', 'surfboard', 'tennis racket', 'bottle', '', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
            'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut',
            'cake', 'chair', 'couch', 'potted plant', 'bed', '', 'dining table', '', '', 'toilet', '', 'tv',
            'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', '', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
            'toothbrush']

force_input_size = None  # set None to use default size
# tf bilinear interpolation is different from any other's, just make do
input_sizes = [512, 640, 768, 896, 1024, 1280, 1280, 1536]
input_size = input_sizes[COMPOUND_COEF] if force_input_size is None else force_input_size

# load model
model = EfficientDetBackbone(compound_coef=COMPOUND_COEF, num_classes=len(obj_list))
model.load_state_dict(torch.load(expanduser(f'~/.cache/torch/checkpoints/efficientdet-d{COMPOUND_COEF}.pth')))
model.requires_grad_(False)
model.eval()

if use_cuda:
    model = model.cuda()
if use_float16:
    model = model.half()

# Box
regressBoxes = BBoxTransform()
clipBoxes = ClipBoxes()


def normalize_mean_std(x):
    return transforms.functional.normalize(x,
                                           mean=(255 * 0.485, 255 * 0.456, 255 * 0.406),
                                           std=(255 * 0.229, 255 * 0.224, 255 * 0.225), inplace=True)


def detect_objects(rgb_img):
    t = time.time()
    # frame preprocessing
    ori_imgs, framed_imgs, framed_metas = preprocess(rgb_img, max_size=input_size)
    device = torch.device('cuda' if use_cuda else 'cpu')
    x = torch.stack([normalize_mean_std(torch.from_numpy(framed_imgs[0])
                                        .to(device=device, dtype=torch.float32 if not use_float16 else torch.float16)
                                        .permute(2, 0, 1)) for x in framed_imgs], 0)

    features, regression, classification, anchors = model(x)
    out = postprocess(x,
                      anchors, regression, classification,
                      regressBoxes, clipBoxes,
                      CONFIDENCE, IOU_THRESHOLD)

    output = invert_affine(framed_metas, out)[0]
    # print('executed in %.3fs' % (time.time() - t))

    result = []
    for j in range(len(output['rois'])):
        box = output['rois'][j].astype(np.int)
        label = obj_list[output['class_ids'][j]]
        score = float(output['scores'][j])

        if score > CONFIDENCE and label in CLASSES:
            w, h = box[2] - box[0], box[3] - box[1]
            if w < 2 or h < 2:
                continue
            result.append([box[0], box[1], box[2], box[3], float(score), CLASSES.index(label)])

    return result


#
#
# helper methods
#
#

def aspectaware_resize_padding(image, width, height, interpolation=None, means=None):
    old_h, old_w, c = image.shape
    if old_w > old_h:
        new_w = width
        new_h = int(width / old_w * old_h)
    else:
        new_w = int(height / old_h * old_w)
        new_h = height

    canvas = np.zeros((height, height, c), np.float32)
    if means is not None:
        canvas[...] = means

    if new_w != old_w or new_h != old_h:
        if interpolation is None:
            image = cv2.resize(image, (new_w, new_h))
        else:
            image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    padding_h = height - new_h
    padding_w = width - new_w

    if c > 1:
        canvas[:new_h, :new_w] = image
    else:
        if len(image.shape) == 2:
            canvas[:new_h, :new_w, 0] = image
        else:
            canvas[:new_h, :new_w] = image

    return canvas, new_w, new_h, old_w, old_h, padding_w, padding_h,


def preprocess(*rgb_frame_from_video, max_size=512):  # , mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    ori_imgs = rgb_frame_from_video
    normalized_imgs = ori_imgs  # [(img / 255 - mean) / std for img in ori_imgs]
    imgs_meta = [aspectaware_resize_padding(img, max_size, max_size,
                                            means=None) for img in normalized_imgs]
    framed_imgs = [img_meta[0] for img_meta in imgs_meta]
    framed_metas = [img_meta[1:] for img_meta in imgs_meta]

    return ori_imgs, framed_imgs, framed_metas


def postprocess(x, anchors, regression, classification, regressBoxes, clipBoxes, threshold, iou_threshold):
    transformed_anchors = regressBoxes(anchors, regression)
    transformed_anchors = clipBoxes(transformed_anchors, x)
    scores = torch.max(classification, dim=2, keepdim=True)[0]
    scores_over_thresh = (scores > threshold)[:, :, 0]
    out = []
    for i in range(x.shape[0]):
        if scores_over_thresh[i].sum() == 0:
            out.append({
                'rois': np.array(()),
                'class_ids': np.array(()),
                'scores': np.array(()),
            })
            continue

        classification_per = classification[i, scores_over_thresh[i, :], ...].permute(1, 0)
        transformed_anchors_per = transformed_anchors[i, scores_over_thresh[i, :], ...]
        scores_per = scores[i, scores_over_thresh[i, :], ...]
        scores_, classes_ = classification_per.max(dim=0)
        anchors_nms_idx = batched_nms(transformed_anchors_per, scores_per[:, 0], classes_, iou_threshold=iou_threshold)

        if anchors_nms_idx.shape[0] != 0:
            classes_ = classes_[anchors_nms_idx]
            scores_ = scores_[anchors_nms_idx]
            boxes_ = transformed_anchors_per[anchors_nms_idx, :]

            out.append({
                'rois': boxes_.cpu().numpy(),
                'class_ids': classes_.cpu().numpy(),
                'scores': scores_.cpu().numpy(),
            })
        else:
            out.append({
                'rois': np.array(()),
                'class_ids': np.array(()),
                'scores': np.array(()),
            })

    return out


def invert_affine(metas: Union[float, list, tuple], preds):
    for i in range(len(preds)):
        if len(preds[i]['rois']) == 0:
            continue
        else:
            if metas is float:
                preds[i]['rois'][:, [0, 2]] = preds[i]['rois'][:, [0, 2]] / metas
                preds[i]['rois'][:, [1, 3]] = preds[i]['rois'][:, [1, 3]] / metas
            else:
                new_w, new_h, old_w, old_h, padding_w, padding_h = metas[i]
                preds[i]['rois'][:, [0, 2]] = preds[i]['rois'][:, [0, 2]] / (new_w / old_w)
                preds[i]['rois'][:, [1, 3]] = preds[i]['rois'][:, [1, 3]] / (new_h / old_h)
    return preds
