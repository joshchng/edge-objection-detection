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
