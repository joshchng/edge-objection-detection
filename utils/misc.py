"""Miscellaneous util methods."""


def to_full_image_coord(p, config):
    """Convert from a sub image coordinate which the object detection uses into a full image coordinate.
    >>> to_full_image_coord((10, 11), {'start_width': 100, 'start_height': 200})
    (110, 211)
    """
    return p[0] + config['start_width'], p[1] + config['start_height']


def to_sub_image_coord(p, config):
    """Convert a full image coordinate into a sub image which the object detection uses.
    >>> to_sub_image_coord((110, 211), {'start_width': 100, 'start_height': 200})
    (10, 11)
    """
    return p[0] - config['start_width'], p[1] - config['start_height']
