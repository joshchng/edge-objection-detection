# Edge Object Detection

## Requirements
* PyTorch 1.2 with CUDA10 on Anaconda: `conda install pytorch torchvision cudatoolkit=10.0 -c pytorch`
* following Python libraries: `pip install -r requirements.txt`


## QUICK MAINTENANCE (EDGE)

Short guide for (minimal) maintenance of `edge_object_detection` running on edge-pcs.

If an edge seems to not send data you can usually just reboot it.
Containers were started with restart policy 
`--restart=unless-stopped` 
so containers should be restarted after a reboot.

  sudo reboot now  # then enter hostname for molly guard.

If you want to make sure that the problem was indeed a gpu crash you can verify by running ```nvidia-smi``` on that edge and checking the output.

Something like the following output of `nvidia-smi` indicates that the gpu has crashed. 

>> Unable to determine the device handle for GPU0000:06:00.0: Unknown Error

After reboot you can verify with `docker ps` and/or `docker ps -a` if the necessary containers are running.

This procedure could be partly automated by using a cron-job (e.g. check once every hour and reboot if check fails)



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
* `start_width` - starting position ROI (Region Of Interest) x (px) for limiting processing overhead of unimportant areas.
* `start_height` - limit starting ROI position y (px) ...
* `end_width` - limit end position ROI x (px)
* `end_height` - limit end position ROI y (px)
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

For cameras used for detection tracking those camera's pose needs to be calibrated (or geo-referenced).
We do a very simple calibration here using data from openly accessible sattelite images (i.e. google maps!).

See notebooks/*_Calibration.ipynb for examples of other calibrated locations.

Basic steps:
1. Create a new notebook file for the location if none exists (copy & rename)
2. Acquire a camera image and put it into docs with matching filename (location + number or id)
3. Create a configuration for the camera and location if it does not exist. (see Config above)
4. Make sure `width`, `height` and `diagonal_opening_angle` in the cameras config are present and correct.
5. Find *at least 6* matching points-pairs im camera space (x, y) in the camera image and their corresponding geo-coordinates (latitude, longitude) via google-maps that are ideally in the same horizontal plane.
6. Check those points by calibrating them and checking the reprojection result using the notebook.
7. Put those matching point pairs into `calibration_xy_latlon_coords` in the config.
8. Run / test. (currently just start and see if the produced results are roughly on the road for sattelite maps)

TODO we need a better check / visual test for the calibration results. (just backprojection error is not enough).

We mainly used google maps as 'ground truth'. Sometimes resolution or other limitations (stiching/ghosting) prohibit this.
Alternative sources are possible - e.g. bing maps, mapbox, etc. as well as geo-referenced aerial photos.

For the matching coordinates its best to pick the smallest localizable freature (corners) unambiguously identifiable in both images.

Find out the 6 coordinates of the red dots from [docs/h2_calibration.png] in the camera feed
and paste into...

## Docker

### Locally

* Build docker: `docker build -t edge_object_detection .`
* To test with docker: `docker run -it --rm --privileged=true --ipc=host --security-opt label=type:nvidia_container_t edge_object_detection /edge_object_detection/start.sh A3`

### Deployment

#### PRE--detection-installation--steps:

Preparation instructions for Edges based on information by TP2 (~2023-09):

```
##################### edge pre-install installation instructions #########################

# DOCKER STUFF

# Add Docker's official GPG key:
sudo apt-get update
sudo apt-get install ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

# Add the repository to Apt sources:
echo \
  "deb [arch="$(dpkg --print-architecture)" signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  "$(. /etc/os-release && echo "$VERSION_CODENAME")" stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update

sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

sudo groupadd docker
sudo usermod -aG docker $USER
newgrp docker
docker run hello-world


# NVIDIA Stuff

sudo apt install nvidia-driver-535-server
# check if ok (after reboot)
nvidia-smi

# NVIDIA TOOLKIT Stuff

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list \
  && \
    sudo apt-get update

# TESTING gpu support and gpu in docker

sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo docker run --gpus all -it --rm tensorflow/tensorflow:latest-gpu    python -c "import tensorflow as tf; print(tf.reduce_sum(tf.random.normal([1000, 1000])))"

####################### end of installation instructions ###########################
```

#### initial (usually only once)

```
git clone https://gitlab.dai-labor.de/beintelligent/tp4/edge-object-detection.git
cd edge-object-detection/
# switch to correct/active branch ('analyzer_mvbc' at the moment) which should be the default right now.
git checkout analyzer_mvbc
# init & update submodules
git submodule init
git submodule update
```

#### build locally

* `docker build . -f Dockerfile_mvbc -t edge_object_detection`

Note: If the user / group is not set up correctly we may need `sudo` to use docker commands. (But prefer to fix it.)  

#### checks before start

* camera:
  * see if camera is available (check in config.json for stream or id)
  * ping e.g.: `ping 172.31.30.20`
  * use ffmpeg for ip cams, e.g.: `ffmpeg -i "rtsp://admin:Wsok\!1234@172.31.30.21:554" test_1.mkv`
* gpu/nvidia & docker
  * run `nvidia-smi` and check output (driver and gpus ready?)
  * `docker run -it --entrypoint nvidia-smi nvcr.io/nvidia/k8s/cuda-sample:vectoradd-cuda10.2`
  * run a test with processing local file using gpu with:
  * `docker run -it --net=host --ipc=host --runtime=nvidia -e STREAM=False -e PRODUCTION=False edge_object_detection python3 -u object_detection.py --camera-id FILETEST`


#### starting for specific camera:

`docker run -d -it --net=host --ipc=host edge_object_detection python3 -u object_detection.py --camera-id <CAMERA-ID>`

Note1: For MV-cameras we need `--net=host` for their lookup-menchanism to find the cameras.  
Note2: For memory reasons we need `--ipc=host` (>64mb which is the default, we need much more for the DNN/CNN models)  

### Oudated deployment info (Open-Shift!):

TODO we need to make deployment easier again (at the moment manually rolled out individually (!) because of all the issues on edges and no common k8s).

For reference the previous deployment procedure was:

* Run: `make` and `make deploy`
* Adapt the `deployment.yaml` and run `oc create -f deployment.yaml`
* Make sure the node labels and pod taints match so the pod is deployed on the correct node
* if the GPU is not used by the object detection because of security settings, execute locally on edgePCs:
```
semodule -i nvidia-container.pp
nvidia-container-cli -k list | restorecon -v -f -
restorecon -Rv /dev
restorecon -Rv /var/lib/kubelet
docker run --user 1000:1000 --security-opt=no-new-privileges --cap-drop=ALL --security-opt label=type:nvidia_container_t docker.io/mirrorgooglecontainers/cuda-vector-add:v0.1
```

