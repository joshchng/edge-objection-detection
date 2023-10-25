# Edge Object Detection

## Requirements
* PyTorch 1.2 with CUDA10 on Anaconda: `conda install pytorch torchvision cudatoolkit=10.0 -c pytorch`
* following Python libraries: `pip install -r requirements.txt`

## Config

Each camera has a name and a configuration in config.json.
See entries in file for reference.

Most importantly the information there are for access:

* `stream_url` - the rtsp url to access the cameras stream for IP-cams ('old' version cameras) (e.g. 'rtsp://user:pw@IP:553/')
* `device_id` - the device id to select a connected Matrix Vision (MV) gigabit ethernet camera (e.g. 'GX046546')

.. and for processing / calibration:

* `diagonal_opening_angle` - diagonal field of view (DFov) of the camera.
* `width` - width of the camera image in px
* `height` - height of the camera image in px
* `start_width` - 
* `start_height` -
* `end_width`
* `end_height`
* `calibration_xy_latlon_coords` - list of pixel-coordinates and their lat/lon-correspondence `[ [[x1, y1], [lat1, lon1]], [[x2,y2], [lat2,lon2]], ... ]`
* `utm_dx` - TODO document this
* `utm_dy` - TODO document this
* `utm_rotation` - TODO document this
* `tracker_min_hits` - TODO document this - maybe minimum consecutive frames before starting to track an object
* `tracker_max_age` - TODO document this - maximum age (frames?) until object is 'forgotten' when no match in frame is found.
* `traffic_analyzers` - TODO document this - list of config for counting / stats ...


## Camera Intrinsic Calibration

The cameras are not intrinsically calibrated at the moment (for lens / distortion correction).
To do this, basically someone has to go up to the camera near the installed site
and capture frames with a known checkerboard (or charuco) in different distances positions and orientation.
(see the extensive documentation on e.g. opencv for this type of calibration).
This is not really feasable for many locations at the moment and further errorprone if not done carefully
and with enough background information, so only DO WITH CAUTION and CHECK THE RESULTS or things will break.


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