#!/bin/bash

if [ ! -f $1 ]; then
    echo "File not found!"
    exit 1
fi

if [ "$(( $(date +"%s") - $(stat -c "%Y" $1) ))" -gt "120" ]; then
   echo "$1 is older then 120 seconds"
   exit 1
fi