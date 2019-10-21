

default:
	docker build -t infra-diginet:443/edge/object-detection . 

push:
	docker push infra-diginet:443/edge/object-detection


debug:
	docker run --rm -it infra-diginet:443/edge/object-detection /bin/bash