"""
    state_estimator.py
    (c) David Merrell 2026

    A StateEstimator is an object that maintains an 
    estimate of the state of a system, informed by
    measurements of that system.
"""

from abc import ABC, abstractmethod
import numpy as np

class StateEstimator(ABC):

    def __init__(self):
        """
        Construct a StateEstimator
        """
        return

    @abstractmethod
    def update(self, time, measurement):
        """
        Given a measurement at a time, update
        the StateEstimator's internal representations.
        """
        raise NotImplementedError("Subclasses of `StateEstimator` must implement `update`")

    @abstractmethod
    def estimate(self, time):
        """
        Compute an estimate of the state of a system
        from the StateEstimator's current internal representations
        """
        raise NotImplementedError("Subclasses of `StateEstimator` must implement `estimate`")


class MovingAverage(StateEstimator):

    def __init__(self, kernel_width, n_points=10):
        """
        A very simple estimator based on a "moving average" of
        measurements. Uses a Gaussian window with a
        specified width.
        """
        self.kw = kernel_width
        self.n_points = n_points
        self.times = []
        self.measurements = []

    def update(self, time, measurement):
        self.times.append(time)
        self.measurements.append(measurement)
        
        if len(self.times) > self.n_points:
            self.times = self.times[-self.n_points:]
        if len(self.measurements) > self.n_points:
            self.measurements = self.measurements[-self.n_points:]

    def estimate(self, time):
        dt = time - np.array(self.times)
        dt_sq = dt*dt
        weights = np.exp(- dt_sq/(2.0 * self.kw*self.kw))

        # Return the weighted average of measurements
        measurements = np.stack(self.measurements)
        return np.dot(weights, measurements)/np.sum(weights)
        

