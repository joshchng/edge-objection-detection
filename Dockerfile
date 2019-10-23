FROM nvcr.io/nvidia/pytorch:19.09-py3

RUN pip install utm opencv-python kafka-python filterpy
RUN mkdir /app/ && mkdir -p /root/.cache/torch/checkpoints/

WORKDIR /root/.cache/torch/checkpoints/

RUN wget https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth

COPY utils/ /app/utils/
COPY *.py /app/
COPY *.json /app/
COPY *.sh /app/

WORKDIR /app

ENV PRODUCTION=true
ENV STREAM=true
ENV TRACKER=false
ENV BICYCLE=false

CMD ["python", "-u", "object_detection.py"]