"""
PID Controller for Fixed-Wing UAV
==================================
Cascaded PID architecture:
  - Airspeed  -> throttle       (outer loop)
  - Altitude  -> theta_cmd -> delta_e  (outer + inner pitch loop)
  - Heading   -> phi_cmd   -> delta_a  (outer + inner roll loop)
  - Sideslip  -> delta_r            (yaw damper)
"""

import numpy as np


class PID:
    """Generic PID controller with anti-windup clamping."""

    def __init__(self, kp, ki, kd, limit=None, tau_d=0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = limit          # symmetric saturation on output
        self.tau_d = tau_d          # derivative low-pass time constant

        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_derivative = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_derivative = 0.0

    def update(self, error, dt):
        if dt <= 0:
            return 0.0

        # Proportional
        P = self.kp * error

        # Integral with clamping anti-windup
        self.integral += error * dt
        I = self.ki * self.integral

        # Filtered derivative (avoids noise spikes)
        raw_d = (error - self.prev_error) / dt
        alpha = dt / (self.tau_d + dt)
        filtered_d = alpha * raw_d + (1 - alpha) * self.prev_derivative
        D = self.kd * filtered_d

        self.prev_error = error
        self.prev_derivative = filtered_d

        output = P + I + D

        # Saturate and apply anti-windup
        if self.limit is not None:
            if output > self.limit:
                output = self.limit
                # back-calculate integral to keep at limit
                self.integral -= error * dt
            elif output < -self.limit:
                output = -self.limit
                self.integral -= error * dt

        return output


def wrap_angle(a):
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class FixedWingPID:
    """
    Full autopilot built from cascaded PID loops.

    Controlled variables  ->  Actuator mapping
    ------------------------------------------
    V_cmd   (airspeed)    ->  throttle   [0, 1]
    h_cmd   (altitude)    ->  delta_e    via theta inner loop
    psi_cmd (heading)     ->  delta_a    via phi inner loop
    beta~0  (coordinated) ->  delta_r    yaw damper
    """

    def __init__(self):
        # ---- Airspeed -> throttle ----
        self.pid_airspeed = PID(kp=0.5, ki=0.15, kd=0.05, limit=1.0)

        # ---- Altitude (outer) -> theta_cmd ----
        self.pid_altitude = PID(kp=0.04, ki=0.008, kd=0.12, limit=np.radians(20))

        # ---- Pitch (inner) -> delta_e ----
        self.pid_pitch = PID(kp=-1.5, ki=-0.4, kd=-0.3, limit=np.radians(25))

        # ---- Heading (outer) -> phi_cmd ----
        self.pid_heading = PID(kp=1.5, ki=0.05, kd=0.3, limit=np.radians(35))

        # ---- Roll (inner) -> delta_a ----
        self.pid_roll = PID(kp=1.2, ki=0.15, kd=0.2, limit=np.radians(25))

        # ---- Yaw damper (beta -> delta_r) ----
        self.pid_yaw = PID(kp=1.0, ki=0.1, kd=0.3, limit=np.radians(20))

        # Trim throttle (will be set at init)
        self.throttle_trim = 0.5

    def compute(self, state, cmd, dt):
        """
        Parameters
        ----------
        state : ndarray (12,)
            [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        cmd : dict
            {'V': airspeed_cmd, 'h': altitude_cmd, 'psi': heading_cmd}
        dt : float

        Returns
        -------
        U : ndarray (4,)
            [throttle, delta_a, delta_e, delta_r]
        """
        u, v, w = state[0:3]
        p, q, r = state[3:6]
        phi, theta, psi = state[6:9]
        x, y, z = state[9:12]

        V = np.sqrt(u**2 + v**2 + w**2)
        beta = np.arcsin(np.clip(v / max(V, 1e-3), -1.0, 1.0))
        h = -z  # NED convention: altitude = -z

        V_cmd   = cmd.get('V', 20.0)
        h_cmd   = cmd.get('h', 100.0)
        psi_cmd = cmd.get('psi', 0.0)

        # --- Airspeed loop ---
        e_V = V_cmd - V
        throttle = self.throttle_trim + self.pid_airspeed.update(e_V, dt)
        throttle = np.clip(throttle, 0.0, 1.0)

        # --- Altitude -> pitch ---
        e_h = h_cmd - h
        theta_cmd = self.pid_altitude.update(e_h, dt)
        e_theta = theta_cmd - theta
        delta_e = self.pid_pitch.update(e_theta, dt)

        # --- Heading -> roll ---
        e_psi = wrap_angle(psi_cmd - psi)
        phi_cmd = self.pid_heading.update(e_psi, dt)
        e_phi = phi_cmd - phi
        delta_a = self.pid_roll.update(e_phi, dt)

        # --- Yaw damper (minimize sideslip) ---
        delta_r = self.pid_yaw.update(-beta, dt)

        return np.array([throttle, delta_a, delta_e, delta_r])

    def reset(self):
        for pid in [self.pid_airspeed, self.pid_altitude, self.pid_pitch,
                    self.pid_heading, self.pid_roll, self.pid_yaw]:
            pid.reset()
