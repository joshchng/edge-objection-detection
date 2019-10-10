FROM nvcr.io/nvidia/pytorch:19.09-py3

RUN pip install utm opencv-python kafka-python filterpy
RUN mkdir /edge_object_detection/
COPY . /edge_object_detection/
