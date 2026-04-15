"""
Closed-Loop Fixed-Wing UAV Simulation
=======================================
- RK4 integration of nonlinear 6-DOF dynamics
- Cascaded PID autopilot (airspeed, altitude, heading)
- Step commands to exercise each channel
- Generates a multi-panel results figure
"""

import numpy as np
import matplotlib.pyplot as plt
from fixed_wing_dynamics import FixedWingUAV
from pid_controller import FixedWingPID

# ──────────────────────────────────────────────
# 1.  Vehicle parameters  (Aerosonde-like UAV)
# ──────────────────────────────────────────────
params = np.array([
    # Mass / inertia / geometry
    11.0,           # m      [kg]
    9.81,           # g      [m/s^2]
    0.824,          # Ixx    [kg m^2]
    1.135,          # Iyy
    1.759,          # Izz
    0.120,          # Ixz
    1.225,          # rho    [kg/m^3]
    0.55,           # S      [m^2]
    2.90,           # b      [m]  wingspan
    0.19,           # c      [m]  mean chord

    # Zero-alpha / zero-beta coefficients
    0.03,           # CD0
    0.28,           # CL0
    -0.02,          # Cm0
    0.0,            # CY0
    0.0,            # Cl0
    0.0,            # Cn0

    # Alpha / beta derivatives
    0.30,           # CD_alpha
    3.45,           # CL_alpha
    -0.38,          # Cm_alpha
    -0.98,          # CY_beta
    -0.12,          # Cl_beta
    0.25,           # Cn_beta

    # Rate derivatives (non-dim with b/2V or c/2V)
    0.0,            # CD_q
    7.95,           # CL_q
    -3.60,          # Cm_q
    -0.26,          # CY_p
    -0.71,          # Cl_p
    -0.03,          # Cn_p

    # Control derivatives
    0.0,            # CD_delta_e
    0.13,           # CL_delta_e
    -0.50,          # Cm_delta_e
    0.17,           # CY_delta_r
    0.08,           # Cl_delta_a
    -0.10,          # Cn_delta_r

    # Propulsion
    6500.0,         # omega   [RPM max]
    0.508,          # D       [m] prop diameter
    0.09,           # Ct      thrust coeff
])

uav = FixedWingUAV(params)

# ──────────────────────────────────────────────
# 2.  Trim / initial conditions
# ──────────────────────────────────────────────
V0      = 20.0       # m/s cruise airspeed
h0      = 100.0      # m   initial altitude
theta0  = np.radians(2.0)   # small positive pitch for level flight

X0 = np.zeros(12)
X0[0] = V0 * np.cos(theta0)   # u
X0[2] = V0 * np.sin(theta0)   # w
X0[7] = theta0                 # theta
X0[11] = -h0                   # z  (NED: altitude = -z)

# Rough trim throttle (balance drag at cruise)
q_bar0 = 0.5 * params[6] * V0**2
CD_trim = params[10] + params[16] * np.radians(2.0)
D_trim  = q_bar0 * params[7] * CD_trim
Omega_max = params[34] * 2 * np.pi / 60
throttle_trim = np.sqrt(D_trim / ((params[6] * params[35]**4 / (4*np.pi**2)) * Omega_max**2 * params[36]))
throttle_trim = np.clip(throttle_trim, 0.05, 0.95)

# ──────────────────────────────────────────────
# 3.  Controller setup
# ──────────────────────────────────────────────
ctrl = FixedWingPID()
ctrl.throttle_trim = throttle_trim

# ──────────────────────────────────────────────
# 4.  Command profile (piecewise step commands)
# ──────────────────────────────────────────────
def get_commands(t):
    """Return command dict at time t."""
    V_cmd   = 20.0
    h_cmd   = 100.0
    psi_cmd = 0.0

    # Altitude step at t=5 s
    if t >= 5.0:
        h_cmd = 120.0

    # Airspeed step at t=20 s
    if t >= 20.0:
        V_cmd = 25.0

    # Heading step at t=35 s
    if t >= 35.0:
        psi_cmd = np.radians(30)

    return {'V': V_cmd, 'h': h_cmd, 'psi': psi_cmd}

# ──────────────────────────────────────────────
# 5.  RK4 Integration Loop
# ──────────────────────────────────────────────
dt    = 0.005      # 200 Hz integration
T_end = 60.0       # seconds
N     = int(T_end / dt)

# Storage
t_hist = np.zeros(N)
X_hist = np.zeros((N, 12))
U_hist = np.zeros((N, 4))
cmd_hist = np.zeros((N, 3))   # V_cmd, h_cmd, psi_cmd

X = X0.copy()

for i in range(N):
    t = i * dt
    t_hist[i] = t
    X_hist[i] = X

    cmd = get_commands(t)
    cmd_hist[i] = [cmd['V'], cmd['h'], np.degrees(cmd['psi'])]
    U = ctrl.compute(X, cmd, dt)
    U_hist[i] = U

    # RK4 step
    def f(X_in):
        return uav.dynamics(t, X_in, U)

    k1 = f(X)
    k2 = f(X + 0.5 * dt * k1)
    k3 = f(X + 0.5 * dt * k2)
    k4 = f(X + dt * k3)
    X = X + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    # Wrap Euler angles
    X[6] = (X[6] + np.pi) % (2*np.pi) - np.pi   # phi
    X[8] = (X[8] + np.pi) % (2*np.pi) - np.pi   # psi

# Derived quantities
V_hist   = np.sqrt(X_hist[:,0]**2 + X_hist[:,1]**2 + X_hist[:,2]**2)
h_hist   = -X_hist[:,11]
phi_hist = np.degrees(X_hist[:,6])
theta_hist = np.degrees(X_hist[:,7])
psi_hist = np.degrees(X_hist[:,8])

# ──────────────────────────────────────────────
# 6.  Plotting
# ──────────────────────────────────────────────
fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
fig.suptitle('Fixed-Wing UAV — Closed-Loop PID Simulation', fontsize=15, fontweight='bold')

# (0,0) Airspeed
ax = axes[0,0]
ax.plot(t_hist, V_hist, 'b', label='V')
ax.plot(t_hist, cmd_hist[:,0], 'r--', label='V cmd')
ax.set_ylabel('Airspeed [m/s]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Airspeed Tracking')

# (0,1) Altitude
ax = axes[0,1]
ax.plot(t_hist, h_hist, 'b', label='h')
ax.plot(t_hist, cmd_hist[:,1], 'r--', label='h cmd')
ax.set_ylabel('Altitude [m]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Altitude Tracking')

# (1,0) Heading
ax = axes[1,0]
ax.plot(t_hist, psi_hist, 'b', label=r'$\psi$')
ax.plot(t_hist, cmd_hist[:,2], 'r--', label=r'$\psi$ cmd')
ax.set_ylabel('Heading [deg]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Heading Tracking')

# (1,1) Euler Angles
ax = axes[1,1]
ax.plot(t_hist, phi_hist, label=r'$\phi$ (roll)')
ax.plot(t_hist, theta_hist, label=r'$\theta$ (pitch)')
ax.plot(t_hist, psi_hist, label=r'$\psi$ (yaw)')
ax.set_ylabel('Angle [deg]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Euler Angles')

# (2,0) Control: throttle
ax = axes[2,0]
ax.plot(t_hist, U_hist[:,0], 'k')
ax.set_ylabel('Throttle')
ax.set_ylim([-0.05, 1.05])
ax.grid(True, alpha=0.3)
ax.set_title('Throttle Command')

# (2,1) Control surfaces
ax = axes[2,1]
ax.plot(t_hist, np.degrees(U_hist[:,1]), label=r'$\delta_a$')
ax.plot(t_hist, np.degrees(U_hist[:,2]), label=r'$\delta_e$')
ax.plot(t_hist, np.degrees(U_hist[:,3]), label=r'$\delta_r$')
ax.set_ylabel('Deflection [deg]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Control Surface Commands')

# (3,0) Body velocities
ax = axes[3,0]
ax.plot(t_hist, X_hist[:,0], label='u')
ax.plot(t_hist, X_hist[:,1], label='v')
ax.plot(t_hist, X_hist[:,2], label='w')
ax.set_xlabel('Time [s]'); ax.set_ylabel('Velocity [m/s]')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Body-Frame Velocities')

# (3,1) 2-D ground track
ax = axes[3,1]
ax.plot(X_hist[:,9], X_hist[:,10], 'b')
ax.plot(X_hist[0,9], X_hist[0,10], 'go', ms=8, label='start')
ax.plot(X_hist[-1,9], X_hist[-1,10], 'rs', ms=8, label='end')
ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
ax.set_aspect('equal')
ax.legend(loc='best'); ax.grid(True, alpha=0.3)
ax.set_title('Ground Track (X-Y)')
plt.show()

plt.savefig('/home/claude/simulation_results.png', dpi=150)
plt.close()
print("Simulation complete — saved simulation_results.png")
