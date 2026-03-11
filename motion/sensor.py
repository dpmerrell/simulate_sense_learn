"""
    sensor.py
    (c) David Merrell 2026

    Classes representing noisy sensors.
"""

from abc import ABC, abstractmethod
import numpy as np

class Sensor(ABC):
    """
    Class representing a noisy sensor. The sensor
    returns a (noisy) measurement of a given derivative
    of a trajectory. Hence, it can model e.g., 
    measurements of position (radar, GPS, etc.)
    or acceleration (accelerometers).
    """
    def __init__(self, derivative=0):
        """
        Construct a Sensor object that takes measurements
        of a trajectory. The measurements may be a
        """
        if not isinstance(derivative, int):
            raise ValueError("`derivative` must be int`")
        self._derivative = derivative

    @abstractmethod
    def noise(self, X, times, rng):
        """
        A function that receives *true* state values
        and returns noisy/corrupted/biased measurements
        of them.

        `X`: An array of true state values
        `times`: A vector of times corresponding to 
                 the true state values
        `rng`: a numpy random number generator. All 
               randomness in `noise` should come from this.
        """
        raise NotImplementedError("Subclasses of `Sensor` must implement `noise`")

    def measure_many(self, traj, times, rng=None, seed=None):
        """
        Returns an array of noisy measurements of a given
        Trajectory, acquired at specific times.
        
        The user may optionally control the randomness
        in the measurement process by specifying an RNG or
        a random seed.
        """
        if rng is None:
            rng = np.random.default_rng(seed=seed)

        # Get the "true" state
        X = traj.position(times, derivative=self._derivative)

        # Return a noisy measurement
        measurements = self.noise(X, times, rng)
        return measurements

    def measure(self, traj, times, rng=None, seed=None):
        """
        A generator that yields noisy measurements of a given 
        Trajectory, acquired at specific times.

        The user may optionally control the randomness
        in the measurement process by specifying an RNG or
        a random seed.
        """
        measurements = self.measure_many(traj, times, rng=rng, seed=seed)

        for i in range(measurements.shape[0]):
            yield measurements[i,:]


class GaussianSensor(Sensor):

    def __init__(self, derivative=0, mu=0.0, sigma=1.0):
        """
        kwargs:
            derivative=0, 
            mu=0, 
            sigma=1
        """
        super().__init__(derivative=derivative)
        self._mu = mu
        self._sigma = sigma


    def noise(self, X, times, rng):
        """
        Return measurements corrupted by Gaussian noise
        """
        return X + self._mu + rng.normal(loc=self._mu,
                                         scale=self._sigma,
                                         size=X.shape)



