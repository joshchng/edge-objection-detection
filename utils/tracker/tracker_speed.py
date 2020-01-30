import utm
import time
import numpy as np
import filterpy.kalman


class KalmanFilterSpeed:
    """Track an object in the map coordinate to get speed."""

    def __init__(self,
                 xy_Q_std=0.15,  # process noise position standard deviation in m
                 vel_xy_Q_std=1.,  # process noise velocity standard deviation in m/s
                 R_std=1.  # measurement noise standard deviation in m
                 ):
        dt = 0.1  # first assume 10fps
        x, y, x_vel, y_vel = 0., 0., 0., 0.

        kf = filterpy.kalman.KalmanFilter(
            dim_x=4,  # x, y, x_velocity, y_velocity
            dim_z=2  # from (x, y, x_velocity, y_velocity), we can measure only x,y
        )

        # mean state vector: initial everything 0
        kf.x = np.array([0., 0., 0., 0.]).T
        # state vector covariance: some big number
        kf.P *= 1000.

        # no control, we are only tracking
        kf.u = 0.

        # state transition matrix: x = F*x + B*u + P
        kf.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        # kf.F[0, 2] = kf.F[1, 3] = dt

        # we can only measure x and y
        kf.H[0, 0] = kf.H[1, 1] = 1.

        # measurement noise covariance: assumes x,y are independent
        kf.R *= R_std ** 2
        # process noise covariance: assumes x,y,x_velocity,y_velocity are independent
        kf.Q[:2, :] *= xy_Q_std ** 2
        kf.Q[2:, :] *= vel_xy_Q_std ** 2

        self.kf = kf

        self.prev_t = -1
        self.initial_utm_position = None

    def update(self, latitude, longitude, future_dt):
        # convert latitute and longitude to the UTM so we can track in m and m/s
        utm_position = utm.from_latlon(latitude, longitude)[:2]

        if self.prev_t < 0:
            # initialisation
            self.prev_t = time.time()
            self.initial_utm_position = utm_position
            return None

        # normalized UTM position: initial position as 0,0 -> less error in the tracking
        measurement = (utm_position[0] - self.initial_utm_position[0],
                       utm_position[1] - self.initial_utm_position[1])

        # compute dt and update the transition matrix with the new dt
        t = time.time()
        dt = t - self.prev_t
        self.prev_t = t
        self.kf.F[0, 2] = self.kf.F[1, 3] = dt

        # predict and update
        self.kf.predict()
        self.kf.update(measurement)

        # denormalize
        x = self.kf.x[0] + self.initial_utm_position[0]
        y = self.kf.x[1] + self.initial_utm_position[1]
        latlon = utm.to_latlon(x, y, 33, 'U')

        # predicted location in future_dt
        x = x + future_dt * self.kf.x[2]
        y = y + future_dt * self.kf.x[3]
        future_latlon = utm.to_latlon(x, y, 33, 'U')

        # latitude, longitude, x velocity, y velocity
        return latlon[0], latlon[1], self.kf.x[2], self.kf.x[3], future_latlon[0], future_latlon[1]


class SpeedTracker:

    def __init__(self):
        self.trackers = {}

    def track(self, latitude, longitude, tracked_id, future_dt=1):
        if tracked_id not in self.trackers:
            self.trackers[tracked_id] = KalmanFilterSpeed()
            self.trackers[tracked_id].update(latitude, longitude, future_dt)
            return None
        else:
            return self.trackers[tracked_id].update(latitude, longitude, future_dt)

    def remove_old_trackers(self,
                            time_difference=30  # remove trackers older than 30s
                            ):
        now = time.time()
        self.trackers = {k: v for k, v in self.trackers.items() if now - v.prev_t < time_difference}
