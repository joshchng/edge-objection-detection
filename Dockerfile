#FROM nvcr.io/nvidia/pytorch:19.09-py3
#FROM nvcr.io/nvidia/pytorch:20.12-py3 # same error for 3080!
FROM nvcr.io/nvidia/pytorch:21.05-py3

# set timezone, otherwise install will hang in following install! (tzdata dependency)
ENV TZ=Europe/Berlin
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# added specific version scikit-learn==0.21.2 because of api-change, cv2=4.6.x because of a 1 year old bug?
RUN pip install utm opencv-python==4.5.5.64 kafka-python filterpy scikit-learn==0.21.2
# added additional cach dir (different path in this pytorch version)
RUN mkdir /app/ && mkdir -p /root/.cache/torch/checkpoints/ && mkdir -p /root/.cache/torch/hub/checkpoints/

# install missing cv2 deps. 'ImportError: libGL.so.1'
RUN apt-get update && apt-get install -y ffmpeg libsm6 libxext6

WORKDIR /root/.cache/torch/checkpoints/
RUN wget https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth 
# these seem to not be needed / loaded at the moment.
#RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d4.pth
#RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d3.pth
#RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d2.pth

# b/c changed cache location in newer pytorch version
#       /root/.cache/torch/hub/checkpoints/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth
WORKDIR /root/.cache/torch/hub/checkpoints/
RUN ln -s ../../checkpoints/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth

COPY utils/ /app/utils/
COPY *.py /app/
COPY *.json /app/
COPY *.sh /app/
COPY start.sh /app/

# copy efficient-det code
RUN mkdir /app/yet-another-efficient-det/
# on fail: git submodule init & update? (dockerfile breaks on appended comments!)
COPY yet-another-efficient-det/backbone.py /app/yet-another-efficient-det/

# some docker build cannot find them as symlinks?
ADD Yet-Another-EfficientDet-Pytorch/efficientdet /app/yet-another-efficient-det/efficientdet
ADD Yet-Another-EfficientDet-Pytorch/efficientnet /app/yet-another-efficient-det/efficientnet
# RUN mkdir /app/videos/
# COPY videos/h2_190905_145933.mkv /app/videos/

WORKDIR /app

ENV PRODUCTION=true
ENV STREAM=true
ENV TRACKER=true
ENV BICYCLE=false

CMD ["python", "-u", "object_detection.py"]

