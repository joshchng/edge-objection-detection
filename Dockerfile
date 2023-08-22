FROM nvcr.io/nvidia/pytorch:20.12-py3

RUN pip install utm opencv-python kafka-python filterpy
RUN mkdir /app/ && mkdir -p /root/.cache/torch/checkpoints/

# set timezone, otherwise install will hang in follow. install! (tzdata dependency)
ENV TZ=Europe/Berlin
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
# install missing cv2 deps. 'ImportError: libGL.so.1'
RUN apt-get update && apt-get install ffmpeg libsm6 libxext6 -y 

WORKDIR /root/.cache/torch/checkpoints/

RUN wget https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth
RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d4.pth
RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d3.pth
RUN wget https://github.com/zylo117/Yet-Another-Efficient-Pytorch/releases/download/1.0/efficientdet-d2.pth

COPY utils/ /app/utils/
COPY *.py /app/
COPY *.json /app/
COPY *.sh /app/
COPY start.sh /app/

# copy efficient-det code
RUN mkdir /app/yet-another-efficient-det/
# on fail: git submodule init & update? (dockerfile breaks on appended comments!)
COPY yet-another-efficient-det/backbone.py /app/yet-another-efficient-det/
ADD yet-another-efficient-det/efficientdet /app/yet-another-efficient-det/efficientdet
ADD yet-another-efficient-det/efficientnet /app/yet-another-efficient-det/efficientnet
# RUN mkdir /app/videos/
# COPY videos/h2_190905_145933.mkv /app/videos/

WORKDIR /app

ENV PRODUCTION=true
ENV STREAM=true
ENV TRACKER=true
ENV BICYCLE=false

CMD ["python", "-u", "object_detection.py"]
