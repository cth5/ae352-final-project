#===========================================
# AE352 FINAL PROJECT
#===========================================

#IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from scipy.integrate import solve_ivp


#===============================
#PHYSICAL VALUES======================
#===============================

m = 1.078
g = 9.81

Ix = 0.010819
Iy = Ix
Iz = 0.021439

L = 0.25 / np.sqrt(2)   # moment arm of each rotor about the body x and y axes

kf = 1.2293e-5       # N/(rad/s)^2
b = 1.7251e-7        # N*m/(rad/s)^2
Jr = 8.7e-5          # kg*m^2

max_RPM = 9900
max_w = max_RPM * 2*np.pi/60
max_u = 0.18         # max motor torque [N*m]

Cd = 1
rho = 1.225

Ax, Ay, Az = 0.018, 0.018, 0.038


#===============================
#EULER ANGLE ROTATION MATRICES==
#===============================
phi, theta, psi = sp.symbols('phi theta psi')
def roll(phi):
    Rx = sp.Matrix([[1, 0, 0],
               [0, sp.cos(phi), -1 * sp.sin(phi)],
               [0, sp.sin(phi), sp.cos(phi)]])
    return Rx

def pitch(theta):
    Ry = sp.Matrix([[sp.cos(theta), 0, sp.sin(theta)],
               [0, 1, 0],
               [-1 * sp.sin(theta), 0, sp.cos(theta)]])
    return Ry


def yaw(psi):
    Rz = sp.Matrix([[sp.cos(psi), -1 * sp.sin(psi), 0],
               [sp.sin(psi), sp.cos(psi), 0],
               [0, 0, 1]])
    return Rz

def Rtot(phi, theta, psi):
    Rtot = yaw(psi) @ pitch(theta) @ roll(phi)
    return Rtot

R = Rtot(phi, theta, psi)
R_num = sp.lambdify((phi, theta, psi), R, 'numpy')   # fast numeric version used in the simulation
print("Rotation Matrix:")
sp.pprint(R)

#=======================================
#TRANSLATIONAL DYNAMICS=================
#=======================================

x, y, z = sp.symbols('x, y, z')
position = sp.Matrix([x, y, z])

#thrust
w_1, w_2, w_3, w_4 = sp.symbols('w_1 w_2 w_3 w_4')

T1 = kf * w_1**2
T2 = kf * w_2**2
T3 = kf * w_3**2
T4 = kf * w_4**2

thrust = T1 + T2 + T3 + T4

xdot, ydot, zdot = sp.symbols('xdot ydot zdot')
velocity_inertial = sp.Matrix([xdot, ydot, zdot])

def drag(R, velocity_inertial):
    velocity_body = R.T @ velocity_inertial
    u, v, w = velocity_body
    F_drag_body = -1 * (1 / 2) * Cd * rho * sp.Matrix([[Ax * sp.Abs(u) * u],
                                                 [Ay * sp.Abs(v) * v],
                                                  [Az * sp.Abs(w) * w]])
    F_drag_inertial = R @ F_drag_body

    return F_drag_inertial


def trans_dynam(R, thrust, velocity_inertial):
    F_gravity = m * sp.Matrix([0, 0, -g])
    F_thrust_body = thrust * sp.Matrix([0, 0, 1])
    F_thrust_inertial = R * F_thrust_body
    F_drag = drag(R, velocity_inertial)

    acceleration = (F_gravity + F_thrust_inertial + F_drag) / m
    return acceleration #translational equations of motion

acceleration = trans_dynam(R, thrust, velocity_inertial)

#=======================================
#ROTATIONAL DYNAMICS=================
#=======================================

I = sp.diag(Ix, Iy, Iz) #MOI Matrix

Omega_1, Omega_2, Omega_3 = sp.symbols('Omega_1 Omega_2 Omega_3')
omega = sp.Matrix([Omega_1, Omega_2, Omega_3]) #Body angular velocities vector

# X-configuration torques
tau_x = kf * L * (-w_1**2 + w_2**2 + w_3**2 - w_4**2)
tau_y = kf * L * (-w_1**2 - w_2**2 + w_3**2 + w_4**2)
tau_z = b * (-w_1**2 + w_2**2 - w_3**2 + w_4**2)
torque = sp.Matrix([tau_x, tau_y, tau_z])


def rot_dynam(torque, omega):
    angular_momentum = I @ omega #Torque vector = MOI matrix * angular acceleration + omega cross angular momentum

    angular_acceleration = I.LUsolve(
        torque - omega.cross(angular_momentum)
    )

    return angular_acceleration

angular_acceleration = rot_dynam(torque, omega)

A = sp.Matrix([
    [1, 0, -sp.sin(theta)],
    [0, sp.cos(phi), sp.sin(phi)*sp.cos(theta)],
    [0, -sp.sin(phi), sp.cos(phi)*sp.cos(theta)]
])

euler_rates = A.LUsolve(omega)

#=======================================
#MOTOR DYNAMICS=========================
#=======================================

# Motor torque inputs
u1, u2, u3, u4 = sp.symbols('u1 u2 u3 u4')

motor_torques = sp.Matrix([u1, u2, u3, u4])

# Jr * w_dot = motor torque - aerodynamic resistance

w1_dot = (u1 - b*w_1**2) / Jr
w2_dot = (u2 - b*w_2**2) / Jr
w3_dot = (u3 - b*w_3**2) / Jr
w4_dot = (u4 - b*w_4**2) / Jr

rotor_accelerations = sp.Matrix([
    w1_dot,
    w2_dot,
    w3_dot,
    w4_dot
])

#=======================================
#STATE VECTORS=========================
#=======================================

X = sp.Matrix([x, y, z,
               phi, theta, psi,
               xdot, ydot, zdot,
               Omega_1, Omega_2, Omega_3,
               w_1, w_2, w_3, w_4])
Xdot = sp.Matrix.vstack(
    velocity_inertial,
    euler_rates,
    acceleration,
    angular_acceleration,
    rotor_accelerations
)

# #=======================================
# #NUMERIC MODEL (same equations as Xdot)==
# #=======================================

# w_hover = np.sqrt(m*g/(4*kf))

# def f(X, u, m_plant=None, F_ext=None):
#     """State derivative. m_plant and F_ext let the robustness tests change the TRUE
#     mass and add a constant external force [N] (e.g. wind) without touching the controller."""
#     mp = m if m_plant is None else m_plant
#     Fe = np.zeros(3) if F_ext is None else np.asarray(F_ext, float)
#     ph, th, ps = X[3:6]
#     vel, p, q, r, w = X[6:9], X[9], X[10], X[11], X[12:16]
#     w2 = w**2

#     # thrust and body torques (X layout)
#     T  = kf*w2.sum()
#     tx = kf*L*(-w2[0] + w2[1] + w2[2] - w2[3])
#     ty = kf*L*(-w2[0] - w2[1] + w2[2] + w2[3])
#     tz = b*(-w2[0] + w2[1] - w2[2] + w2[3])

#     # translational: thrust + drag + external force in the inertial frame, then gravity
#     Rm = np.array(R_num(ph, th, ps), dtype=float)
#     vb = Rm.T @ vel                                    # velocity in body frame
#     F_drag = Rm @ (-0.5*Cd*rho*np.array([Ax, Ay, Az])*np.abs(vb)*vb)
#     acc = (Rm @ [0, 0, T] + F_drag + Fe)/mp + np.array([0, 0, -g])

#     # attitude kinematics and rotational dynamics
#     sph, cph, st, ct = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th)
#     euler = [p + q*sph*st/ct + r*cph*st/ct,
#              q*cph - r*sph,
#              (q*sph + r*cph)/ct]
#     pd = (tx - (Iz - Iy)*q*r)/Ix
#     qd = (ty - (Ix - Iz)*p*r)/Iy
#     rd = (tz - (Iy - Ix)*p*q)/Iz

#     wd = (np.asarray(u) - b*w2)/Jr                     # rotor speeds
#     return np.array([*vel, *euler, *acc, pd, qd, rd, *wd])

# #=======================================
# #CONTROLLER=============================
# #=======================================
# Kp_p, Kd_p = 4.0, 3.0        # position loop   (wn=2 rad/s,  zeta=0.75)
# Ki_p = 2.0                   # position integral gain (removes steady offsets from model error / wind)
# XI_MAX = 1.0                 # integral anti-windup limit [m*s]
# Kp_a, Kd_a = 144.0, 17.0     # roll/pitch loop (wn=12 rad/s, zeta=0.71)
# Kp_y, Kd_y = 16.0, 6.0       # yaw loop        (wn=4 rad/s,  zeta=0.75)
# tau_m = 0.02                 # speed-loop time constant [s]
# MAX_TILT = np.radians(30)

# # mixer: [T, tau_x, tau_y, tau_z] = M @ w^2
# M = np.array([[ kf,     kf,     kf,     kf   ],
#               [-kf*L,   kf*L,   kf*L,  -kf*L ],
#               [-kf*L,  -kf*L,   kf*L,   kf*L ],
#               [-b,      b,     -b,      b    ]])
# Minv = np.linalg.inv(M)

# def make_ctrl(ref, Ki=Ki_p):
#     """ref(t) -> (p_d, v_d, a_d, psi_d).  The controller always uses the NOMINAL mass m."""
#     def ctrl(t, X, xi):
#         pos, ang, vel, Om, w = X[0:3], X[3:6], X[6:9], X[9:12], X[12:16]
#         p_d, v_d, a_d, psi_d = ref(t)
#         # 1) position loop (PID) -> desired thrust vector
#         a_cmd = a_d + Kd_p*(v_d - vel) + Kp_p*(p_d - pos) + Ki*xi
#         F = m*(a_cmd + np.array([0, 0, g]))
#         T = max(np.linalg.norm(F), 1e-3)
#         zb = F/T
#         phi_d = np.arcsin(np.clip(zb[0]*np.sin(psi_d) - zb[1]*np.cos(psi_d), -1, 1))
#         th_d = np.arctan2(zb[0]*np.cos(psi_d) + zb[1]*np.sin(psi_d), zb[2])
#         phi_d, th_d = np.clip([phi_d, th_d], -MAX_TILT, MAX_TILT)
#         # 2) attitude loop -> body torques
#         e_psi = (psi_d - ang[2] + np.pi) % (2*np.pi) - np.pi
#         tau = np.array([Ix*(Kp_a*(phi_d - ang[0]) - Kd_a*Om[0]),
#                         Iy*(Kp_a*(th_d - ang[1]) - Kd_a*Om[1]),
#                         Iz*(Kp_y*e_psi - Kd_y*Om[2])])
#         # 3) mixer -> rotor speeds
#         w_cmd = np.sqrt(np.clip(Minv @ np.array([T, *tau]), 0, max_w**2))
#         # 4) speed loop -> motor torques (cancels b*w^2, first-order lag tau_m)
#         u = b*w**2 + Jr*(w_cmd - w)/tau_m
#         return np.clip(u, 0, max_u)
#     return ctrl

# #=======================================
# #REFERENCE TRAJECTORIES=================
# #=======================================
# def S(s):   # 9th-order smooth step (zero vel/acc at ends) and its first two derivatives
#     s = np.clip(s, 0, 1)
#     return (126*s**5 - 420*s**6 + 540*s**7 - 315*s**8 + 70*s**9,
#             630*s**4 - 2520*s**5 + 3780*s**6 - 2520*s**7 + 630*s**8,
#             2520*s**3 - 12600*s**4 + 22680*s**5 - 17640*s**6 + 5040*s**7)

# def hover_ref(t):
#     return np.array([0, 0, 1.0]), np.zeros(3), np.zeros(3), 0.0

# def circle_ref(t, r=2.0, v=0.5, z=1.0):
#     wc = v/r
#     c, s = np.cos(wc*t), np.sin(wc*t)
#     return (np.array([r*c, r*s, z]), np.array([-r*wc*s, r*wc*c, 0]),
#             np.array([-r*wc**2*c, -r*wc**2*s, 0]), 0.0)

# # (name, duration, end position, end yaw) -- each segment starts where the last ended
# SEGMENTS = [("takeoff", 5,   [0, 0, 1], 0),
#             ("hover",   2,   [0, 0, 1], 0),
#             ("leg 1",   5,   [5, 0, 1], 0),
#             ("hover",   3,   [5, 0, 1], 0),
#             ("yaw 90",  5,   [5, 0, 1], np.pi/2),
#             ("hover",   2,   [5, 0, 1], np.pi/2),
#             ("leg 2",   5,   [5, 5, 1], np.pi/2),
#             ("hover",   3,   [5, 5, 1], np.pi/2),
#             ("land",    260, [5, 5, 0], np.pi/2)]   # peak speed = 2.46*1m/260s = 0.0095 m/s

# def make_mission(segs, start=(0, 0, 0), yaw0=0.0):
#     t_edges, p0, y0 = [0.0], np.array(start, float), yaw0
#     table = []
#     for name, dur, p1, y1 in segs:
#         p1 = np.array(p1, float)
#         table.append((t_edges[-1], dur, p0, p1, y0, y1))
#         t_edges.append(t_edges[-1] + dur); p0, y0 = p1, y1
#     def ref(t):
#         for t0, dur, pa, pb, ya, yb in table:
#             if t <= t0 + dur or (t0, dur) == (table[-1][0], table[-1][1]):
#                 s0, s1, s2 = S((t - t0)/dur)
#                 d = pb - pa
#                 return pa + d*s0, d*s1/dur, d*s2/dur**2, ya + (yb - ya)*s0
#     return ref, t_edges

# #=======================================
# #SIMULATION HELPERS=====================
# #=======================================
# def simulate(ref, t_end, X0, m_plant=None, F_wind=None, Ki=Ki_p):
#     """Integrate plant + controller. The integrator state xi (3 values) is appended to the
#     16 plant states during integration and removed from the returned sol.y."""
#     ctrl = make_ctrl(ref, Ki)
#     def ode(t, Y):
#         Xs, xi = Y[:16], Y[16:]
#         u = ctrl(t, Xs, xi)
#         err = ref(t)[0] - Xs[0:3]
#         winding = (np.abs(xi) >= XI_MAX) & (np.sign(xi) == np.sign(err))   # anti-windup
#         dxi = np.where(winding, 0.0, err)
#         return np.concatenate([f(Xs, u, m_plant, F_wind), dxi])
#     sol = solve_ivp(ode, [0, t_end], np.concatenate([X0, np.zeros(3)]),
#                     method="RK45", rtol=1e-6, atol=1e-8, max_step=0.02)
#     U = np.array([ctrl(t, sol.y[:16, i], sol.y[16:, i]) for i, t in enumerate(sol.t)]).T
#     sol.y = sol.y[:16]
#     return sol, U

# def energy_Wh(sol, U, eff=0.72):
#     # eff = 0.72 is an ASSUMED motor+ESC efficiency; replace with your own motor data
#     P = np.clip(U*sol.y[12:16], 0, None).sum(axis=0)/eff
#     return np.trapezoid(P, sol.t)/3600, P

# def pos_error_mm(sol, ref):
#     D = np.array([ref(ti)[0] for ti in sol.t])
#     return np.linalg.norm(sol.y[0:3].T - D, axis=1)*1000

# def plot_run(sol, U, title, ref=None):
#     t, Y = sol.t, sol.y
#     fig, ax = plt.subplots(4, 1, sharex=True, figsize=(9, 10))
#     ax[0].plot(t, Y[0:3].T, label=["x", "y", "z"])
#     if ref is not None:
#         D = np.array([ref(ti)[0] for ti in t])
#         ax[0].plot(t, D, "k--", lw=0.8, label=["x des", "y des", "z des"])
#     ax[0].legend(ncol=2); ax[0].set_ylabel("Position [m]")
#     ax[1].plot(t, np.degrees(Y[3:6]).T, label=["roll", "pitch", "yaw"])
#     ax[1].legend(); ax[1].set_ylabel("Euler [deg]")
#     ax[2].plot(t, Y[12:16].T*60/(2*np.pi)); ax[2].set_ylabel("Rotor [RPM]")
#     ax[3].plot(t, U.T); ax[3].axhline(max_u, color="k", ls=":"); ax[3].set_ylabel("Motor torque [N*m]")
#     ax[3].set_xlabel("t [s]"); ax[0].set_title(title); fig.tight_layout()
#     return fig

# def plot_3d(sol, title, ref=None):
#     fig = plt.figure(figsize=(7, 6))
#     ax3 = fig.add_subplot(projection="3d")
#     P = sol.y[0:3]
#     ax3.plot(*P, label="Simulated")
#     if ref is not None:
#         D = np.array([ref(ti)[0] for ti in sol.t])
#         if np.ptp(D, axis=0).max() < 1e-9:                      # fixed target (hover)
#             ax3.scatter(*D[0], marker="x", s=80, color="k", label="Desired")
#         else:
#             ax3.plot(*D.T, "--", label="Desired")
#     ax3.scatter(*P[:, 0], color="g", label="Start")
#     ax3.scatter(*P[:, -1], color="r", label="End")
#     lo, hi = P.min(axis=1), P.max(axis=1)
#     mid, span = (lo + hi)/2, np.maximum(hi - lo, 0.5)           # never let an axis collapse
#     ax3.set_xlim(mid[0] - span[0]/2, mid[0] + span[0]/2)
#     ax3.set_ylim(mid[1] - span[1]/2, mid[1] + span[1]/2)
#     ax3.set_zlim(mid[2] - span[2]/2, mid[2] + span[2]/2)
#     ax3.set_box_aspect(span)
#     ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
#     ax3.set_title(title); ax3.legend()
#     return fig

# def plot_error(sol, ref, title):
#     err = pos_error_mm(sol, ref)
#     fig, ax = plt.subplots(figsize=(8, 3.5))
#     ax.semilogy(sol.t, err + 1e-3)
#     ax.set_xlabel("t [s]"); ax.set_ylabel("Position error [mm]")
#     ax.set_title(title); ax.grid(True, which="both", alpha=0.4)
#     return fig

# def report(name, sol, U, extra=""):
#     E, _ = energy_Wh(sol, U)
#     print(f"{name}: max rotor {sol.y[12:16].max()*60/(2*np.pi):.0f} RPM, "
#           f"max torque {U.max():.4f} N*m, energy {E:.2f} Wh {extra}")

# #=======================================
# #ROBUSTNESS TEST========================
# #=======================================
# # The controller always assumes the nominal mass and no wind. The simulated ("true") drone
# # is then made heavier and/or pushed by a constant force, with and without the integral term.
# WIND = np.array([0.5, -0.3, 0.0])      # constant external force [N] (about 5% of the weight)
# CASES = [("nominal",                          dict(m_plant=m,     F_wind=None, Ki=0.0)),
#          ("+10% mass, no integral",           dict(m_plant=1.1*m, F_wind=None, Ki=0.0)),
#          ("+10% mass, with integral",         dict(m_plant=1.1*m, F_wind=None, Ki=Ki_p)),
#          ("+10% mass + wind, with integral",  dict(m_plant=1.1*m, F_wind=WIND, Ki=Ki_p))]

# def robustness(ref, t_end, X0, t_settle, label):
#     fig, ax = plt.subplots(figsize=(8, 4))
#     print(f"\nRobustness: {label}")
#     for name, kw in CASES:
#         sol, U = simulate(ref, t_end, X0, **kw)
#         err = pos_error_mm(sol, ref)
#         k = sol.t >= t_settle
#         print(f"  {name:36s} max error after {t_settle:.0f} s: {err[k].max():9.2f} mm | "
#               f"max rotor {sol.y[12:16].max()*60/(2*np.pi):.0f} RPM | max torque {U.max():.3f} N*m")
#         ax.semilogy(sol.t, err + 1e-3, label=name)
#     ax.set_xlabel("t [s]"); ax.set_ylabel("Position error [mm]"); ax.set_title(f"Robustness: {label}")
#     ax.grid(True, which="both", alpha=0.4); ax.legend(fontsize=8)
#     return fig

# #=======================================
# #RUN THE THREE GOALS====================
# #=======================================
# if __name__ == "__main__":
#     wh = w_hover*np.ones(4)

#     # Goal 1: hover at 1 m for 120 s (start with small errors; 20 s settle + 120 s verify)
#     X0 = np.zeros(16); X0[0:3] = [0.15, -0.10, 0.90]; X0[3:5] = np.radians([2, -2]); X0[12:] = wh
#     sol, U = simulate(hover_ref, 140, X0)
#     k = sol.t >= 20
#     err = np.abs(sol.y[0:3, k] - [[0], [0], [1]]).max()
#     report("Goal 1 hover", sol, U, f"| max pos err after 20 s {err:.4f} m")
#     plot_run(sol, U, "Goal 1: hover", hover_ref).savefig("goal1.png", dpi=130)
#     plot_3d(sol, "Goal 1: hover", hover_ref).savefig("goal1_3d.png", dpi=130)

#     # Goal 2: circle r=2 m, v=0.5 m/s, z=1 m (10 s settle + 60 s verify)
#     X0 = np.zeros(16); X0[0:3] = [2, 0, 1]; X0[7] = 0.5; X0[12:] = wh
#     sol, U = simulate(circle_ref, 70, X0)
#     k = sol.t >= 10
#     rad = np.hypot(sol.y[0, k], sol.y[1, k])
#     spd = np.linalg.norm(sol.y[6:9, k], axis=0)
#     report("Goal 2 circle", sol, U, f"| radius err {np.abs(rad-2).max():.4f} m, speed {spd.min():.3f}-{spd.max():.3f} m/s")
#     plot_run(sol, U, "Goal 2: circle", circle_ref).savefig("goal2.png", dpi=130)
#     plot_3d(sol, "Goal 2: circle", circle_ref).savefig("goal2_3d.png", dpi=130)
#     plot_error(sol, circle_ref, "Goal 2: tracking error").savefig("goal2_err.png", dpi=130)
#     plt.figure(figsize=(5, 5)); plt.plot(sol.y[0], sol.y[1]); plt.axis("equal"); plt.grid()
#     plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.title("Circle path"); plt.savefig("goal2_xy.png", dpi=130)

#     # Goal 3: takeoff, 5 m, hover, yaw +90, 5 m, hover, land <= 1 cm/s
#     ref3, edges = make_mission(SEGMENTS)
#     X0 = np.zeros(16); X0[12:] = wh
#     sol, U = simulate(ref3, edges[-1], X0)
#     land = sol.t >= edges[-2]
#     report("Goal 3 mission", sol, U,
#            f"| final yaw {np.degrees(sol.y[5,-1]):.2f} deg, max descent speed {np.abs(sol.y[8, land]).max()*100:.3f} cm/s")
#     plot_run(sol, U, "Goal 3: multi-stage", ref3).savefig("goal3.png", dpi=130)
#     plot_3d(sol, "Goal 3: mission", ref3).savefig("goal3_3d.png", dpi=130)
#     plot_error(sol, ref3, "Goal 3: tracking error").savefig("goal3_err.png", dpi=130)
#     plt.figure(figsize=(6, 5)); plt.plot(sol.y[0], sol.y[1]); plt.axis("equal"); plt.grid()
#     plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.title("Mission ground track"); plt.savefig("goal3_xy.png", dpi=130)
#     plt.figure(figsize=(8, 4)); plt.plot(sol.t[land], sol.y[8, land]*100)
#     plt.axhline(-1, color="k", ls=":"); plt.axhline(1, color="k", ls=":")
#     plt.xlabel("t [s]"); plt.ylabel("vertical speed [cm/s]"); plt.title("Landing"); plt.grid()
#     plt.savefig("goal3_landing.png", dpi=130)

#     # Robustness: heavier true mass and wind that the controller does not know about
#     X0 = np.zeros(16); X0[0:3] = [0.15, -0.10, 0.90]; X0[3:5] = np.radians([2, -2]); X0[12:] = wh
#     robustness(hover_ref, 80, X0, 50, "hover").savefig("robust_hover.png", dpi=130)
#     X0 = np.zeros(16); X0[0:3] = [2, 0, 1]; X0[7] = 0.5; X0[12:] = wh
#     robustness(circle_ref, 90, X0, 50, "circle").savefig("robust_circle.png", dpi=130)

#     # Mission with the full disturbance (+10% mass and wind), integral on
#     X0 = np.zeros(16); X0[12:] = wh
#     sol, U = simulate(ref3, edges[-1], X0, m_plant=1.1*m, F_wind=WIND)
#     land = sol.t >= edges[-2]
#     report("Goal 3 + disturbances", sol, U,
#            f"| final yaw {np.degrees(sol.y[5,-1]):.2f} deg, max descent speed {np.abs(sol.y[8, land]).max()*100:.3f} cm/s, "
#            f"max err {pos_error_mm(sol, ref3).max():.1f} mm")
#     plot_run(sol, U, "Goal 3 with +10% mass and wind", ref3).savefig("goal3_robust.png", dpi=130)
#     plt.show()

#=======================================#=======================================#=======================================
#=======================================#========NO CONTROLLER PLOTS============#=======================================
#=======================================#=======================================#=======================================

#INTERMEDIATE FUNCTIONS
def thrust_from_rpm(rpm):
    T_grams = (
        1.318e-5 * rpm**2
        + 0.0122 * rpm
        - 59.56
    )
    return T_grams * 9.81 / 1000

#=======================================
# GOAL 1: HOVER
#=======================================

def Xdot(t, X):

    # Unpack state vector
    x, y, z = X[0:3]
    phi, theta, psi = X[3:6]

    vx, vy, vz = X[6:9]

    Ox, Oy, Oz = X[9:12]

    w1, w2, w3, w4 = X[12:16]

    # Convert rotor speeds to RPM for thrust fit
    rpm = np.array([w1, w2, w3, w4]) * 60/(2*np.pi)

    # Individual rotor thrusts (N)
    T1, T2, T3, T4 = thrust_from_rpm(rpm)

    T = T1 + T2 + T3 + T4

    #---------------------------------------
    # TRANSLATIONAL DYNAMICS
    #---------------------------------------

    ax = (
        T * (np.cos(psi)*np.sin(theta)*np.cos(phi)
        + np.sin(psi)*np.sin(phi)) / m
        - rho*Ax*Cd*abs(vx)*vx/(2*m)
    )

    ay = (
        T * (np.sin(psi)*np.sin(theta)*np.cos(phi)
        - np.cos(psi)*np.sin(phi)) / m
        - rho*Ay*Cd*abs(vy)*vy/(2*m)
    )

    az = (
        T*np.cos(theta)*np.cos(phi)/m
        - g
        - rho*Az*Cd*abs(vz)*vz/(2*m)
    )

    #---------------------------------------
    # ROTATIONAL DYNAMICS
    #---------------------------------------

    tau_x = ((T2 + T4) - (T1 + T3))*L

    tau_y = ((T1 + T2) - (T3 + T4))*L

    tau_z = 0.0

    Oxdot = (tau_x + Oy*Oz*(Iy-Iz))/Ix

    Oydot = (tau_y + Oz*Ox*(Iz-Ix))/Iy

    Ozdot = (tau_z + Ox*Oy*(Ix-Iy))/Iz

    #---------------------------------------
    # EULER ANGLE RATES
    #---------------------------------------

    phidot = Ox + np.sin(phi)*np.tan(theta)*Oy \
             + np.cos(phi)*np.tan(theta)*Oz

    thetadot = np.cos(phi)*Oy - np.sin(phi)*Oz

    psidot = (
        np.sin(phi)/np.cos(theta)*Oy
        + np.cos(phi)/np.cos(theta)*Oz
    )

    #---------------------------------------
    # ROTOR SPEED DERIVATIVES
    #---------------------------------------

    w1dot = 0.0
    w2dot = 0.0
    w3dot = 0.0
    w4dot = 0.0

    # Return derivative vector
    return np.array([
        vx, vy, vz,
        phidot, thetadot, psidot,
        ax, ay, az,
        Oxdot, Oydot, Ozdot,
        w1dot, w2dot, w3dot, w4dot
    ])

#=======================================
# RUN OPEN-LOOP HOVER SIMULATION
#=======================================

from scipy.optimize import brentq

# Calculate RPM required for hover
rpm_hover = brentq(
    lambda rpm: 4*thrust_from_rpm(rpm) - m*g,
    0, 10000
)

w_hover_fit = rpm_hover * 2*np.pi/60

print("Hover RPM:", rpm_hover)
print("Total thrust:", 4*thrust_from_rpm(rpm_hover), "N")
print("Drone weight:", m*g, "N")
print("Initial vertical acceleration:",
      4*thrust_from_rpm(rpm_hover)/m - g)



print(w_hover_fit)

print(f"Hover RPM: {rpm_hover:.2f}")
print(f"Hover angular velocity: {w_hover_fit:.2f} rad/s")

# Initial state
X0 = np.zeros(16)

X0[0:3] = [0, 0, 1]           # Initial position [m]
X0[12:16] = w_hover_fit       # Initial rotor speeds [rad/s]

# Simulate
sol = solve_ivp(
    Xdot,
    [0, 240],
    X0,
    method="RK45",
    rtol=1e-7,
    atol=1e-9
)
print("\n--- HOVER DIAGNOSTICS ---")

print("Initial acceleration:",
      Xdot(sol.t[0], sol.y[:, 0])[8])

print("Final acceleration:",
      Xdot(sol.t[-1], sol.y[:, -1])[8])

print("Final vertical velocity:", sol.y[8, -1])

print("Final roll:", np.degrees(sol.y[3, -1]))
print("Final pitch:", np.degrees(sol.y[4, -1]))

print("Final angular velocities:",
      sol.y[9:12, -1])

#=======================================
# PLOT HOVER SIMULATION
#=======================================

fig, ax = plt.subplots(1, 3, figsize=(16, 5))

# POSITION
ax[0].plot(sol.t, sol.y[0], label="X")
ax[0].plot(sol.t, sol.y[1], label="Y")
ax[0].plot(sol.t, sol.y[2], label="Z")
ax[0].set_title("Position vs Time")
ax[0].set_xlabel("Time [s]")
ax[0].set_ylabel("Position [m]")
ax[0].legend()
ax[0].grid()

# EULER ANGLES
ax[1].plot(sol.t, np.degrees(sol.y[3]), label="Roll")
ax[1].plot(sol.t, np.degrees(sol.y[4]), label="Pitch")
ax[1].plot(sol.t, np.degrees(sol.y[5]), label="Yaw")
ax[1].set_title("Euler Angles vs Time")
ax[1].set_xlabel("Time [s]")
ax[1].set_ylabel("Angle [deg]")
ax[1].legend()
ax[1].grid()

# ROTOR SPEEDS
for i in range(4):
    rpm = sol.y[12+i] * 60/(2*np.pi)
    ax[2].plot(sol.t, rpm, label=f"Rotor {i+1}")

ax[2].set_title("Rotor Speed vs Time")
ax[2].set_xlabel("Time [s]")
ax[2].set_ylabel("RPM")
ax[2].legend()
ax[2].grid()

plt.suptitle("Open-Loop Hover Simulation", fontsize=15)
plt.tight_layout()
fig.savefig("hover_simulation.png", dpi=300, bbox_inches="tight")

fig.savefig("hover_simulation.pdf", bbox_inches="tight")
plt.show()

#=======================================
# GOAL 2: Circle
#=======================================
from scipy.optimize import root, least_squares

# CIRCLE PARAMETERS
R_circle = 2.0
v_circle = 0.5
z_circle = 1.0

omega_circle = v_circle / R_circle
a_circle = v_circle**2 / R_circle

# Initial inertial velocity and acceleration
v_initial = np.array([0.0, v_circle, 0.0])
a_initial = np.array([-a_circle, 0.0, 0.0])

#---------------------------------------
# FIND CONSTANT PITCH AND YAW OFFSET
# ACCOUNTING FOR BODY-FRAME DRAG
#---------------------------------------

def circle_force_balance(q):

    theta_c, psi_c = q

    R0 = np.array(R_num(0.0, theta_c, psi_c), dtype=float)

    # Velocity in body frame
    v_body = R0.T @ v_initial

    # Drag in body frame
    F_drag_body = (
        -0.5 * rho * Cd
        * np.array([Ax, Ay, Az])
        * np.abs(v_body) * v_body
    )

    # Required thrust vector in body frame
    F_required_body = (
        R0.T @ (m*a_initial - np.array([0, 0, -m*g]))
        - F_drag_body
    )

    # Thrust must have zero x and y components
    return F_required_body[0:2]


# Solve for pitch and yaw
orientation_solution = root(
    circle_force_balance,
    [np.arctan(a_circle/g), np.pi]
)

theta_circle, psi_circle = orientation_solution.x

if not orientation_solution.success:
    raise RuntimeError("Could not solve circle orientation.")

# Calculate required total thrust
R0 = np.array(
    R_num(0.0, theta_circle, psi_circle),
    dtype=float
)

v_body = R0.T @ v_initial

F_drag_body = (
    -0.5 * rho * Cd
    * np.array([Ax, Ay, Az])
    * np.abs(v_body) * v_body
)

F_required_body = (
    R0.T @ (m*a_initial - np.array([0, 0, -m*g]))
    - F_drag_body
)

T_required = F_required_body[2]

#---------------------------------------
# REQUIRED BODY ANGULAR VELOCITY
#---------------------------------------

Omega_circle = np.array([
    -np.sin(theta_circle)*omega_circle,
    0.0,
    np.cos(theta_circle)*omega_circle
])

# Required body torque:
# Omega_dot = 0
I_matrix = np.diag([Ix, Iy, Iz])

tau_required = np.cross(
    Omega_circle,
    I_matrix @ Omega_circle
)

#---------------------------------------
# SOLVE FOR FOUR ROTOR SPEEDS
#---------------------------------------

def rotor_residual(rpm):

    w = rpm * 2*np.pi/60

    T = thrust_from_rpm(rpm)

    tau_x = L*(-T[0] + T[1] - T[2] + T[3])

    tau_y = L*(T[0] + T[1] - T[2] - T[3])

    tau_z = b*(-w[0]**2 + w[1]**2 - w[2]**2 + w[3]**2)

    return np.array([
        np.sum(T) - T_required,
        100*(tau_x - tau_required[0]),
        100*(tau_y - tau_required[1]),
        100*(tau_z - tau_required[2])
    ])


rpm_solution = least_squares(
    rotor_residual,
    np.full(4, rpm_hover),
    bounds=(np.full(4, 4000.0), np.full(4, 5200.0)),
    xtol=1e-14,
    ftol=1e-14,
    gtol=1e-14
)

if not rpm_solution.success:
    raise RuntimeError("Could not solve rotor speeds.")

rpm_circle = rpm_solution.x

w_circle = rpm_circle * 2*np.pi/60

# Constant motor torque balances rotor aerodynamic resistance
motor_torque_circle = b*w_circle**2

print("\n--- GOAL 2 INITIAL CONDITIONS ---")
print("Pitch:", np.degrees(theta_circle), "deg")
print("Yaw:", np.degrees(psi_circle), "deg")
print("Required thrust:", T_required, "N")
print("Rotor RPM:", rpm_circle)
print("Motor torques:", motor_torque_circle)


#=======================================
# GOAL 2 EQUATIONS OF MOTION
#=======================================

def Xdot_circle(t, X):

    # Unpack state
    phi, theta, psi = X[3:6]

    vx, vy, vz = X[6:9]

    Ox, Oy, Oz = X[9:12]

    w1, w2, w3, w4 = X[12:16]

    w = np.array([w1, w2, w3, w4])

    # Rotation matrix
    Rm = np.array(
        R_num(phi, theta, psi),
        dtype=float
    )

    #-----------------------------------
    # TRANSLATIONAL DYNAMICS
    #-----------------------------------

    # Rotor thrust
    rpm = w * 60/(2*np.pi)

    T1, T2, T3, T4 = thrust_from_rpm(rpm)

    T = T1 + T2 + T3 + T4

    # Body-frame velocity
    velocity_body = Rm.T @ np.array([vx, vy, vz])

    # Body-frame aerodynamic drag
    F_drag_body = (
        -0.5 * rho * Cd
        * np.array([Ax, Ay, Az])
        * np.abs(velocity_body) * velocity_body
    )

    # Transform drag into inertial frame
    F_drag_inertial = Rm @ F_drag_body

    # Translational acceleration
    acceleration = (
        Rm @ np.array([0, 0, T])
        + F_drag_inertial
    ) / m + np.array([0, 0, -g])

    ax, ay, az = acceleration

    #-----------------------------------
    # ROTATIONAL DYNAMICS
    #-----------------------------------

    tau_x = ((T2 + T4) - (T1 + T3))*L

    tau_y = ((T1 + T2) - (T3 + T4))*L

    tau_z = b*(-w1**2 + w2**2 - w3**2 + w4**2)

    Oxdot = (tau_x + Oy*Oz*(Iy-Iz))/Ix

    Oydot = (tau_y + Oz*Ox*(Iz-Ix))/Iy

    Ozdot = (tau_z + Ox*Oy*(Ix-Iy))/Iz

    #-----------------------------------
    # EULER ANGLE RATES
    #-----------------------------------

    phidot = (
        Ox
        + np.sin(phi)*np.tan(theta)*Oy
        + np.cos(phi)*np.tan(theta)*Oz
    )

    thetadot = np.cos(phi)*Oy - np.sin(phi)*Oz

    psidot = (
        np.sin(phi)/np.cos(theta)*Oy
        + np.cos(phi)/np.cos(theta)*Oz
    )

    #-----------------------------------
    # MOTOR DYNAMICS
    #-----------------------------------

    # Constant open-loop motor torque inputs
    wdot = (
        motor_torque_circle - b*w**2
    ) / Jr

    return np.array([
        vx, vy, vz,
        phidot, thetadot, psidot,
        ax, ay, az,
        Oxdot, Oydot, Ozdot,
        *wdot
    ])

#=======================================
# RUN GOAL 2 SIMULATION
#=======================================

X0_circle = np.zeros(16)

# Position
X0_circle[0:3] = [R_circle, 0, z_circle]

# Euler angles
X0_circle[3:6] = [
    0.0,
    theta_circle,
    psi_circle
]

# Initial inertial velocity
X0_circle[6:9] = [0.0, v_circle, 0.0]

# Initial body angular velocities
X0_circle[9:12] = Omega_circle

# Initial rotor speeds
X0_circle[12:16] = w_circle

# Simulate for 60 seconds using RK45
t_circle = np.linspace(0, 60, 6001)

sol_circle = solve_ivp(
    Xdot_circle,
    [0, 60],
    X0_circle,
    method="RK45",
    t_eval=t_circle,
    rtol=1e-9,
    atol=1e-11,
    max_step=0.01
)

if not sol_circle.success:
    raise RuntimeError(sol_circle.message)

#=======================================
# GOAL 2 RESULTS AND DIAGNOSTICS
#=======================================

t = sol_circle.t
Y = sol_circle.y

radius = np.hypot(Y[0], Y[1])

speed = np.linalg.norm(Y[6:9], axis=0)

altitude = Y[2]

rpm_history = Y[12:16] * 60/(2*np.pi)

print("\n--- GOAL 2 PERFORMANCE ---")

print(
    f"Radius: {radius.min():.6f} to "
    f"{radius.max():.6f} m"
)

print(
    f"Altitude: {altitude.min():.6f} to "
    f"{altitude.max():.6f} m"
)

print(
    f"Speed: {speed.min():.6f} to "
    f"{speed.max():.6f} m/s"
)

print(
    f"Maximum rotor RPM: {rpm_history.max():.2f}"
)

print(
    f"Maximum motor torque: "
    f"{motor_torque_circle.max():.5f} N*m"
)

#---------------------------------------
# ENERGY CONSUMPTION
#---------------------------------------

# Invert the motor power fit from the report
motor_power = (rpm_history / 1303.3)**(1/0.3651)

# Account for assumed 80% battery-to-motor efficiency
battery_power = np.sum(motor_power, axis=0) / 0.80

energy_Wh = np.trapezoid(battery_power, t) / 3600

print(f"Battery energy used: {energy_Wh:.3f} Wh")

#---------------------------------------
# POSITION, ALTITUDE, SPEED, ATTITUDE
#---------------------------------------

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# XY trajectory
circle_angle = omega_circle*t

x_des = R_circle*np.cos(circle_angle)
y_des = R_circle*np.sin(circle_angle)

ax[0,0].plot(Y[0], Y[1], label="Simulated")
ax[0,0].plot(x_des, y_des, "--", label="Desired")
ax[0,0].set_title("Circular Flight Path")
ax[0,0].set_xlabel("X [m]")
ax[0,0].set_ylabel("Y [m]")
ax[0,0].axis("equal")
ax[0,0].legend()
ax[0,0].grid()

# Altitude
ax[0,1].plot(t, altitude)
ax[0,1].axhline(1.0, linestyle="--")
ax[0,1].set_title("Altitude vs Time")
ax[0,1].set_xlabel("Time [s]")
ax[0,1].set_ylabel("Altitude [m]")
ax[0,1].grid()

# Speed
ax[1,0].plot(t, speed)
ax[1,0].axhline(0.5, linestyle="--")
ax[1,0].set_title("Speed vs Time")
ax[1,0].set_xlabel("Time [s]")
ax[1,0].set_ylabel("Speed [m/s]")
ax[1,0].grid()

# Euler angles
ax[1,1].plot(t, np.degrees(Y[3]), label="Roll")
ax[1,1].plot(t, np.degrees(Y[4]), label="Pitch")
ax[1,1].plot(t, np.degrees(Y[5]), label="Yaw")
ax[1,1].set_title("Euler Angles vs Time")
ax[1,1].set_xlabel("Time [s]")
ax[1,1].set_ylabel("Angle [deg]")
ax[1,1].legend()
ax[1,1].grid()

plt.suptitle("Goal 2: Open-Loop Circular Flight")
plt.tight_layout()

fig.savefig("goal2_results.png", dpi=300, bbox_inches="tight")

#---------------------------------------
# ROTOR SPEEDS
#---------------------------------------

fig2, ax2 = plt.subplots(figsize=(9, 4))

for i in range(4):
    ax2.plot(t, rpm_history[i], label=f"Rotor {i+1}")

ax2.set_title("Rotor Speeds vs Time")
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("RPM")
ax2.legend()
ax2.grid()

fig2.savefig("goal2_rotor_speeds.png", dpi=300, bbox_inches="tight")

#---------------------------------------
# 3D TRAJECTORY
#---------------------------------------

fig3 = plt.figure(figsize=(8, 6))
ax3 = fig3.add_subplot(111, projection="3d")

ax3.plot(Y[0], Y[1], Y[2], label="Simulated")

ax3.set_xlabel("X [m]")
ax3.set_ylabel("Y [m]")
ax3.set_zlabel("Z [m]")

ax3.set_title("Goal 2: 3D Circular Flight")
ax3.legend()

fig3.savefig("goal2_3d.png", dpi=300, bbox_inches="tight")

plt.show()
#=======================================
# GOAL 3: Multi Directional
#=======================================