"""
    estimator_loop.py
    (c) David Merrell 2026

    Simulation loops for
    * a system,
    * Sensors that collect measurements of that system, and
    * a StateEstimator that estimates the system's state
"""

import numpy as np

def trajectory_estimator_loop(traj, sensor, estimator,
                              sim_dt, sensor_dt, est_dt=None, 
                              t0=0.0, tf=1.0, seed=0):
    """
    Generator that simulates (i) a system, (ii) measurement
    of that system, and (iii) estimation of the system's state
    from those measurements.

    At each timestep (defined by `sim_dt`), the loop yields
    the history of the simulation up to that point:
    (i) A vector of timepoints, 
    (ii) An array of true states of the system
    (iii) An array of sensor measurements of the system
    (iv) An array of estimates of the system
    """
    # Validate timesteps
    if est_dt is None:
        est_dt = sensor_dt
    if sim_dt > sensor_dt:
        raise ValueError("The sensor timestep (`sensor_dt`) cannot be smaller than the simulation timestep (`sim_dt`)")
    if est_dt > sensor_dt:
        raise ValueError("The estimator timestep (`est_dt`) cannot be smaller than the simulation timestep (`sim_dt`)")
    sim_timepoints = np.arange(t0, tf, sim_dt)
    mt_timepoints = np.arange(t0, tf, sensor_dt)
    est_timepoints = np.arange(t0, tf, est_dt)

    i_mt = 0
    i_est = 0

    # Control randomness in the measurement noise
    rng = np.random.default_rng(seed=seed)

    true_states = []
    measurements = []
    estimates = []

    # For each simulation timepoint...
    for i_sim, t_sim in enumerate(sim_timepoints):

        true_states.append(traj.position([t_sim])[0,:])

        # Check whether we take a measurement at this timestep
        if i_mt < len(mt_timepoints):
            t_mt = mt_timepoints[i_mt]
        else:
            t_mt = np.inf

        if t_mt <= t_sim:

            # Take the measurement and make it available to the estimator
            mt = sensor.measure_many(traj, [t_mt], rng=rng)[0,:]
            estimator.update(t_mt, mt)

            # Update the index; anticipate next measurement
            i_mt += 1
        else:
            mt = measurements[-1]
        measurements.append(mt)

        # Check whether we need to update the state estimate
        if i_est < len(est_timepoints):
            t_est = est_timepoints[i_est]
        else:
            t_est = np.inf

        if t_est <= t_sim:
            # Compute the estimate
            est = estimator.estimate(t_est)
            # Update the index; anticipate next estimate
            i_est += 1
        else:
            est = estimates[-1]
        estimates.append(est)

        # Now, yield the simulation history
        yield (sim_timepoints[:(i_sim+1)],
               np.stack(true_states),
               np.stack(measurements),
               np.stack(estimates))

    return
