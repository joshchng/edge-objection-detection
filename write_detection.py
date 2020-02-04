#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import gzip
from kafka import KafkaConsumer

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Store object detection results to disk',
                                    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    parser.add_argument("output", metavar="OUTPUT", type=str, nargs=1,
                        help="Paths to result file")
    parser.add_argument("--bootstrap-server-ip", type=str, default=os.environ.get('KAFKA_HOST', '130.149.154.210'),
                        help='bootstrap server IP')
    parser.add_argument("--bootstrap-server-port", type=int, default=int(os.environ.get('KAFKA_PORT', '9092')),
                        help='bootstrap server port')

    args = parser.parse_args()
    if not args.output[0].endswith('.gz'): 
        args.output[0] += '.gz'

    print("Kafka bootstrap server '%s:%i'" % (args.bootstrap_server_ip, args.bootstrap_server_port))
    brokers = '%s:%i' % (args.bootstrap_server_ip, args.bootstrap_server_port)
    consumer = KafkaConsumer(bootstrap_servers=brokers)
    consumer.subscribe(pattern=".+_object_detection")

    with gzip.open(args.output[0], 'at') as f:
        try:
            for msg in consumer:
                f.write(msg.topic)
                f.write('\t')
                f.write(str(msg.timestamp))
                f.write('\t')
                f.write(msg.value.decode('utf8'))
                f.write('\n')
        except KeyboardInterrupt:
            f.flush()
            print("Written to %s" % args.output[0])