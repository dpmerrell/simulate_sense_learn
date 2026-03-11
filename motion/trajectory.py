"""
    trajectory.py
    (c) David Merrell 2026

    Classes that define the "trajectory" of a physical system.
"""

from abc import ABC

from scipy.interpolate import make_interp_spline
import numpy as np


class Trajectory(ABC):
    """
    An object representing the trajectory of a physical
    system as a function of time. 
    
    It stores specific (time, position) pairs at construction, 
    and then uses interpolation to make the state queryable
    at arbitrary times. 
    """

    def __init__(self, times, points, **spline_kwargs):
        """
        `times`: a length-M vector of *times*.
                 The values must be increasing.
        `points`: an MxN numeric array containing
                  *positions* of a physical system,
                  at the times given in `times`.
                  I.e., if the N columns of `points` 
                  contain the N state variables of
                  the system.

        optional: kwargs for `make_interp_spline`
        """
        times = np.array(times)
        points = np.array(points)

        if times.ndim != 1:
            raise ValueError("`times` must be a vector")
        if not np.all(np.diff(times) > 0):
            raise ValueError("`times` must be strictly increasing")
        if not points.shape[0] == len(times):
            raise ValueError("`points` must have the same number of rows as `times`.")

        self._times = times
        self._points = points

        # Store interpolation on construction
        self._interp = make_interp_spline(times, points, **spline_kwargs)

    def position(self, times, derivative=0):
        """
        Given a vector of times, return an array
        of the positions taken by the system at those times.

        Alternatively, values of the system's *derivatives* can 
        be computed by specifying `derivative` != 0.
        """
        return self._interp(times, nu=derivative)


