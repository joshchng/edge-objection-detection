# Edge Object Detection

## Requirements
* PyTorch 1.2 with CUDA10 on Anaconda: `conda install pytorch torchvision cudatoolkit=10.0 -c pytorch`
* following Python libraries: `pip install -r requirements.txt`

## Camera Intrinsic Calibration

Someone has to go up to the camera on the roof, and move around a checkboard.

## Camera Pose Calibration

### H2

Find out the 4 coordinates of the red dots from [docs/h2_calibration.png] in the camera feed
and paste into...

## Docker

### Locally

* Build docker: `docker build -t edge_object_detection .`
* To test with docker: `docker run -it --rm --privileged=true --ipc=host --security-opt label=type:nvidia_container_t edge_object_detection /edge_object_detection/start.sh A3`

### Deployment

* Run: `make` and `make deploy`
* Adapt the `deployment.yaml` and run `oc create -f deployment.yaml`
* Make sure the node labels and pod taints match so the pod is deployed on the correct node
* if the GPU is not used by the object detection, execute locally on edgePCs:
```
semodule -i nvidia-container.pp
nvidia-container-cli -k list | restorecon -v -f -
restorecon -Rv /dev
restorecon -Rv /var/lib/kubelet
docker run --user 1000:1000 --security-opt=no-new-privileges --cap-drop=ALL --security-opt label=type:nvidia_container_t docker.io/mirrorgooglecontainers/cuda-vector-add:v0.1

```