#!/usr/bin/env bash

if [[ "$1" == "" ]]; then
    echo "Usage: ./start.sh CAMERA_NAME"
    exit 1
fi

CAMERA=$1

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="0"
case $CAMERA in

  # daigpu5
  H1)
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --tracker"
    ;;
  H2)
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --tracker"
    ;;
  H1bicycle)
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --bicycle --tracker"
    ;;


  # daigpu4
  A3 | A4 | EB1 )
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --tracker"
    ;;
  BHN1 | Alt1 | Alt2 )
    export CUDA_VISIBLE_DEVICES="1"
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --tracker"
    ;;


  # edgepc
  Bach2 | GS1 | GS2 )
    export CUDA_VISIBLE_DEVICES="1"
    COMMAND="python object_detection.py --stream --production --camera-id $CAMERA --tracker"
    ;;

  *)
    echo "Unknown camera '$CAMERA'"
    exit 1
    ;;
esac


echo $COMMAND
until $COMMAND; do
    echo "crashed with exit code $?.  Respawning.." >&2
    sleep 10
done
