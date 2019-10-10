# Edge Object Detection

## Requirements
* PyTorch 1.2 with CUDA10 on Anaconda: `conda install pytorch torchvision cudatoolkit=10.0 -c pytorch`
* following Python libraries: `pip install utm opencv-python kafka-python filterpy`

## Camera Intrinsic Calibration

Someone has to go up to the camera on the roof, and move around a checkboard.

## Camera Pose Calibration

### H2

Find out the 4 coordinates of the red dots from [docs/h2_calibration.png] in the camera feed
and paste into...

## Docker
* Build docker: `docker build -t edge_object_detection .`
* To start with docker: `docker run -it --rm --privileged=true --ipc=host --security-opt label=type:nvidia_container_t edge_object_detection /edge_object_detection/start.sh A3`
