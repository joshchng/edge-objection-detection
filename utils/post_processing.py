import numpy as np
from .tracker.sort import iou


def merge_car_detections(detections, iou_threshold=0.95, vehicle_types=(2, 4, 5)):
    """We want merge the car(2), truck(4) and bus(5) detections together to avoid blinking effect in the visualization.
    Duplicated detections are also filtered by the overlapping IoUs.
    """
    non_car_detections = []
    car_detections = []
    for d in detections:
        object_type = d[-1]
        if object_type in vehicle_types:
            d[-1] = vehicle_types[0]  # use a unique type for all vehicle types
            car_detections.append(d)
        else:
            non_car_detections.append(d)

    filtered_car_detections = []
    n_detected_cars = len(car_detections)
    for i in range(n_detected_cars):
        car = car_detections[i]
        found_similar_car = False
        for j in range(i + 1, n_detected_cars):
            other_car = car_detections[j]
            if iou(np.array(car, dtype=np.float), np.array(other_car, dtype=np.float)) > iou_threshold:
                found_similar_car = True
                break
        if not found_similar_car:
            filtered_car_detections.append(car)

    return non_car_detections + filtered_car_detections
