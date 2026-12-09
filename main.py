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

# Projected areas [m^2] -- ESTIMATES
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

#=======================================
#NUMERIC MODEL (same equations as Xdot)==
#=======================================

w_hover = np.sqrt(m*g/(4*kf))

def f(X, u, m_plant=None, F_ext=None):
    """State derivative. m_plant and F_ext let the robustness tests change the TRUE
    mass and add a constant external force [N] (e.g. wind) without touching the controller."""
    mp = m if m_plant is None else m_plant
    Fe = np.zeros(3) if F_ext is None else np.asarray(F_ext, float)
    ph, th, ps = X[3:6]
    vel, p, q, r, w = X[6:9], X[9], X[10], X[11], X[12:16]
    w2 = w**2

    # thrust and body torques (X layout)
    T  = kf*w2.sum()
    tx = kf*L*(-w2[0] + w2[1] + w2[2] - w2[3])
    ty = kf*L*(-w2[0] - w2[1] + w2[2] + w2[3])
    tz = b*(-w2[0] + w2[1] - w2[2] + w2[3])

    # translational: thrust + drag + external force in the inertial frame, then gravity
    Rm = np.array(R_num(ph, th, ps), dtype=float)
    vb = Rm.T @ vel                                    # velocity in body frame
    F_drag = Rm @ (-0.5*Cd*rho*np.array([Ax, Ay, Az])*np.abs(vb)*vb)
    acc = (Rm @ [0, 0, T] + F_drag + Fe)/mp + np.array([0, 0, -g])

    # attitude kinematics and rotational dynamics
    sph, cph, st, ct = np.sin(ph), np.cos(ph), np.sin(th), np.cos(th)
    euler = [p + q*sph*st/ct + r*cph*st/ct,
             q*cph - r*sph,
             (q*sph + r*cph)/ct]
    pd = (tx - (Iz - Iy)*q*r)/Ix
    qd = (ty - (Ix - Iz)*p*r)/Iy
    rd = (tz - (Iy - Ix)*p*q)/Iz

    wd = (np.asarray(u) - b*w2)/Jr                     # rotor speeds
    return np.array([*vel, *euler, *acc, pd, qd, rd, *wd])

#=======================================
#CONTROLLER=============================
#=======================================
Kp_p, Kd_p = 4.0, 3.0        # position loop   (wn=2 rad/s,  zeta=0.75)
Ki_p = 2.0                   # position integral gain (removes steady offsets from model error / wind)
XI_MAX = 1.0                 # integral anti-windup limit [m*s]
Kp_a, Kd_a = 144.0, 17.0     # roll/pitch loop (wn=12 rad/s, zeta=0.71)
Kp_y, Kd_y = 16.0, 6.0       # yaw loop        (wn=4 rad/s,  zeta=0.75)
tau_m = 0.02                 # speed-loop time constant [s]
MAX_TILT = np.radians(30)

# mixer: [T, tau_x, tau_y, tau_z] = M @ w^2
M = np.array([[ kf,     kf,     kf,     kf   ],
              [-kf*L,   kf*L,   kf*L,  -kf*L ],
              [-kf*L,  -kf*L,   kf*L,   kf*L ],
              [-b,      b,     -b,      b    ]])
Minv = np.linalg.inv(M)

def make_ctrl(ref, Ki=Ki_p):
    """ref(t) -> (p_d, v_d, a_d, psi_d).  The controller always uses the NOMINAL mass m."""
    def ctrl(t, X, xi):
        pos, ang, vel, Om, w = X[0:3], X[3:6], X[6:9], X[9:12], X[12:16]
        p_d, v_d, a_d, psi_d = ref(t)
        # 1) position loop (PID) -> desired thrust vector
        a_cmd = a_d + Kd_p*(v_d - vel) + Kp_p*(p_d - pos) + Ki*xi
        F = m*(a_cmd + np.array([0, 0, g]))
        T = max(np.linalg.norm(F), 1e-3)
        zb = F/T
        phi_d = np.arcsin(np.clip(zb[0]*np.sin(psi_d) - zb[1]*np.cos(psi_d), -1, 1))
        th_d = np.arctan2(zb[0]*np.cos(psi_d) + zb[1]*np.sin(psi_d), zb[2])
        phi_d, th_d = np.clip([phi_d, th_d], -MAX_TILT, MAX_TILT)
        # 2) attitude loop -> body torques
        e_psi = (psi_d - ang[2] + np.pi) % (2*np.pi) - np.pi
        tau = np.array([Ix*(Kp_a*(phi_d - ang[0]) - Kd_a*Om[0]),
                        Iy*(Kp_a*(th_d - ang[1]) - Kd_a*Om[1]),
                        Iz*(Kp_y*e_psi - Kd_y*Om[2])])
        # 3) mixer -> rotor speeds
        w_cmd = np.sqrt(np.clip(Minv @ np.array([T, *tau]), 0, max_w**2))
        # 4) speed loop -> motor torques (cancels b*w^2, first-order lag tau_m)
        u = b*w**2 + Jr*(w_cmd - w)/tau_m
        return np.clip(u, 0, max_u)
    return ctrl

#=======================================
#REFERENCE TRAJECTORIES=================
#=======================================
def S(s):   # 9th-order smooth step (zero vel/acc at ends) and its first two derivatives
    s = np.clip(s, 0, 1)
    return (126*s**5 - 420*s**6 + 540*s**7 - 315*s**8 + 70*s**9,
            630*s**4 - 2520*s**5 + 3780*s**6 - 2520*s**7 + 630*s**8,
            2520*s**3 - 12600*s**4 + 22680*s**5 - 17640*s**6 + 5040*s**7)

def hover_ref(t):
    return np.array([0, 0, 1.0]), np.zeros(3), np.zeros(3), 0.0

def circle_ref(t, r=2.0, v=0.5, z=1.0):
    wc = v/r
    c, s = np.cos(wc*t), np.sin(wc*t)
    return (np.array([r*c, r*s, z]), np.array([-r*wc*s, r*wc*c, 0]),
            np.array([-r*wc**2*c, -r*wc**2*s, 0]), 0.0)

# (name, duration, end position, end yaw) -- each segment starts where the last ended
SEGMENTS = [("takeoff", 5,   [0, 0, 1], 0),
            ("hover",   2,   [0, 0, 1], 0),
            ("leg 1",   5,   [5, 0, 1], 0),
            ("hover",   3,   [5, 0, 1], 0),
            ("yaw 90",  5,   [5, 0, 1], np.pi/2),
            ("hover",   2,   [5, 0, 1], np.pi/2),
            ("leg 2",   5,   [5, 5, 1], np.pi/2),
            ("hover",   3,   [5, 5, 1], np.pi/2),
            ("land",    260, [5, 5, 0], np.pi/2)]   # peak speed = 2.46*1m/260s = 0.0095 m/s

def make_mission(segs, start=(0, 0, 0), yaw0=0.0):
    t_edges, p0, y0 = [0.0], np.array(start, float), yaw0
    table = []
    for name, dur, p1, y1 in segs:
        p1 = np.array(p1, float)
        table.append((t_edges[-1], dur, p0, p1, y0, y1))
        t_edges.append(t_edges[-1] + dur); p0, y0 = p1, y1
    def ref(t):
        for t0, dur, pa, pb, ya, yb in table:
            if t <= t0 + dur or (t0, dur) == (table[-1][0], table[-1][1]):
                s0, s1, s2 = S((t - t0)/dur)
                d = pb - pa
                return pa + d*s0, d*s1/dur, d*s2/dur**2, ya + (yb - ya)*s0
    return ref, t_edges

#=======================================
#SIMULATION HELPERS=====================
#=======================================
def simulate(ref, t_end, X0, m_plant=None, F_wind=None, Ki=Ki_p):
    """Integrate plant + controller. The integrator state xi (3 values) is appended to the
    16 plant states during integration and removed from the returned sol.y."""
    ctrl = make_ctrl(ref, Ki)
    def ode(t, Y):
        Xs, xi = Y[:16], Y[16:]
        u = ctrl(t, Xs, xi)
        err = ref(t)[0] - Xs[0:3]
        winding = (np.abs(xi) >= XI_MAX) & (np.sign(xi) == np.sign(err))   # anti-windup
        dxi = np.where(winding, 0.0, err)
        return np.concatenate([f(Xs, u, m_plant, F_wind), dxi])
    sol = solve_ivp(ode, [0, t_end], np.concatenate([X0, np.zeros(3)]),
                    method="RK45", rtol=1e-6, atol=1e-8, max_step=0.02)
    U = np.array([ctrl(t, sol.y[:16, i], sol.y[16:, i]) for i, t in enumerate(sol.t)]).T
    sol.y = sol.y[:16]
    return sol, U

def energy_Wh(sol, U, eff=0.72):
    # eff = 0.72 is an ASSUMED motor+ESC efficiency; replace with your own motor data
    P = np.clip(U*sol.y[12:16], 0, None).sum(axis=0)/eff
    return np.trapezoid(P, sol.t)/3600, P

def pos_error_mm(sol, ref):
    D = np.array([ref(ti)[0] for ti in sol.t])
    return np.linalg.norm(sol.y[0:3].T - D, axis=1)*1000

def plot_run(sol, U, title, ref=None):
    t, Y = sol.t, sol.y
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(9, 10))
    ax[0].plot(t, Y[0:3].T, label=["x", "y", "z"])
    if ref is not None:
        D = np.array([ref(ti)[0] for ti in t])
        ax[0].plot(t, D, "k--", lw=0.8, label=["x des", "y des", "z des"])
    ax[0].legend(ncol=2); ax[0].set_ylabel("Position [m]")
    ax[1].plot(t, np.degrees(Y[3:6]).T, label=["roll", "pitch", "yaw"])
    ax[1].legend(); ax[1].set_ylabel("Euler [deg]")
    ax[2].plot(t, Y[12:16].T*60/(2*np.pi)); ax[2].set_ylabel("Rotor [RPM]")
    ax[3].plot(t, U.T); ax[3].axhline(max_u, color="k", ls=":"); ax[3].set_ylabel("Motor torque [N*m]")
    ax[3].set_xlabel("t [s]"); ax[0].set_title(title); fig.tight_layout()
    return fig

def plot_3d(sol, title, ref=None):
    fig = plt.figure(figsize=(7, 6))
    ax3 = fig.add_subplot(projection="3d")
    P = sol.y[0:3]
    ax3.plot(*P, label="Simulated")
    if ref is not None:
        D = np.array([ref(ti)[0] for ti in sol.t])
        if np.ptp(D, axis=0).max() < 1e-9:                      # fixed target (hover)
            ax3.scatter(*D[0], marker="x", s=80, color="k", label="Desired")
        else:
            ax3.plot(*D.T, "--", label="Desired")
    ax3.scatter(*P[:, 0], color="g", label="Start")
    ax3.scatter(*P[:, -1], color="r", label="End")
    lo, hi = P.min(axis=1), P.max(axis=1)
    mid, span = (lo + hi)/2, np.maximum(hi - lo, 0.5)           # never let an axis collapse
    ax3.set_xlim(mid[0] - span[0]/2, mid[0] + span[0]/2)
    ax3.set_ylim(mid[1] - span[1]/2, mid[1] + span[1]/2)
    ax3.set_zlim(mid[2] - span[2]/2, mid[2] + span[2]/2)
    ax3.set_box_aspect(span)
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.set_title(title); ax3.legend()
    return fig

def plot_error(sol, ref, title):
    err = pos_error_mm(sol, ref)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.semilogy(sol.t, err + 1e-3)
    ax.set_xlabel("t [s]"); ax.set_ylabel("Position error [mm]")
    ax.set_title(title); ax.grid(True, which="both", alpha=0.4)
    return fig

def report(name, sol, U, extra=""):
    E, _ = energy_Wh(sol, U)
    print(f"{name}: max rotor {sol.y[12:16].max()*60/(2*np.pi):.0f} RPM, "
          f"max torque {U.max():.4f} N*m, energy {E:.2f} Wh {extra}")

#=======================================
#ROBUSTNESS TEST========================
#=======================================
# The controller always assumes the nominal mass and no wind. The simulated ("true") drone
# is then made heavier and/or pushed by a constant force, with and without the integral term.
WIND = np.array([0.5, -0.3, 0.0])      # constant external force [N] (about 5% of the weight)
CASES = [("nominal",                          dict(m_plant=m,     F_wind=None, Ki=0.0)),
         ("+10% mass, no integral",           dict(m_plant=1.1*m, F_wind=None, Ki=0.0)),
         ("+10% mass, with integral",         dict(m_plant=1.1*m, F_wind=None, Ki=Ki_p)),
         ("+10% mass + wind, with integral",  dict(m_plant=1.1*m, F_wind=WIND, Ki=Ki_p))]

def robustness(ref, t_end, X0, t_settle, label):
    fig, ax = plt.subplots(figsize=(8, 4))
    print(f"\nRobustness: {label}")
    for name, kw in CASES:
        sol, U = simulate(ref, t_end, X0, **kw)
        err = pos_error_mm(sol, ref)
        k = sol.t >= t_settle
        print(f"  {name:36s} max error after {t_settle:.0f} s: {err[k].max():9.2f} mm | "
              f"max rotor {sol.y[12:16].max()*60/(2*np.pi):.0f} RPM | max torque {U.max():.3f} N*m")
        ax.semilogy(sol.t, err + 1e-3, label=name)
    ax.set_xlabel("t [s]"); ax.set_ylabel("Position error [mm]"); ax.set_title(f"Robustness: {label}")
    ax.grid(True, which="both", alpha=0.4); ax.legend(fontsize=8)
    return fig

#=======================================
#RUN THE THREE GOALS====================
#=======================================
if __name__ == "__main__":
    wh = w_hover*np.ones(4)

    # Goal 1: hover at 1 m for 120 s (start with small errors; 20 s settle + 120 s verify)
    X0 = np.zeros(16); X0[0:3] = [0.15, -0.10, 0.90]; X0[3:5] = np.radians([2, -2]); X0[12:] = wh
    sol, U = simulate(hover_ref, 140, X0)
    k = sol.t >= 20
    err = np.abs(sol.y[0:3, k] - [[0], [0], [1]]).max()
    report("Goal 1 hover", sol, U, f"| max pos err after 20 s {err:.4f} m")
    plot_run(sol, U, "Goal 1: hover", hover_ref).savefig("goal1.png", dpi=130)
    plot_3d(sol, "Goal 1: hover", hover_ref).savefig("goal1_3d.png", dpi=130)

    # Goal 2: circle r=2 m, v=0.5 m/s, z=1 m (10 s settle + 60 s verify)
    X0 = np.zeros(16); X0[0:3] = [2, 0, 1]; X0[7] = 0.5; X0[12:] = wh
    sol, U = simulate(circle_ref, 70, X0)
    k = sol.t >= 10
    rad = np.hypot(sol.y[0, k], sol.y[1, k])
    spd = np.linalg.norm(sol.y[6:9, k], axis=0)
    report("Goal 2 circle", sol, U, f"| radius err {np.abs(rad-2).max():.4f} m, speed {spd.min():.3f}-{spd.max():.3f} m/s")
    plot_run(sol, U, "Goal 2: circle", circle_ref).savefig("goal2.png", dpi=130)
    plot_3d(sol, "Goal 2: circle", circle_ref).savefig("goal2_3d.png", dpi=130)
    plot_error(sol, circle_ref, "Goal 2: tracking error").savefig("goal2_err.png", dpi=130)
    plt.figure(figsize=(5, 5)); plt.plot(sol.y[0], sol.y[1]); plt.axis("equal"); plt.grid()
    plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.title("Circle path"); plt.savefig("goal2_xy.png", dpi=130)

    # Goal 3: takeoff, 5 m, hover, yaw +90, 5 m, hover, land <= 1 cm/s
    ref3, edges = make_mission(SEGMENTS)
    X0 = np.zeros(16); X0[12:] = wh
    sol, U = simulate(ref3, edges[-1], X0)
    land = sol.t >= edges[-2]
    report("Goal 3 mission", sol, U,
           f"| final yaw {np.degrees(sol.y[5,-1]):.2f} deg, max descent speed {np.abs(sol.y[8, land]).max()*100:.3f} cm/s")
    plot_run(sol, U, "Goal 3: multi-stage", ref3).savefig("goal3.png", dpi=130)
    plot_3d(sol, "Goal 3: mission", ref3).savefig("goal3_3d.png", dpi=130)
    plot_error(sol, ref3, "Goal 3: tracking error").savefig("goal3_err.png", dpi=130)
    plt.figure(figsize=(6, 5)); plt.plot(sol.y[0], sol.y[1]); plt.axis("equal"); plt.grid()
    plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.title("Mission ground track"); plt.savefig("goal3_xy.png", dpi=130)
    plt.figure(figsize=(8, 4)); plt.plot(sol.t[land], sol.y[8, land]*100)
    plt.axhline(-1, color="k", ls=":"); plt.axhline(1, color="k", ls=":")
    plt.xlabel("t [s]"); plt.ylabel("vertical speed [cm/s]"); plt.title("Landing"); plt.grid()
    plt.savefig("goal3_landing.png", dpi=130)

    # Robustness: heavier true mass and wind that the controller does not know about
    X0 = np.zeros(16); X0[0:3] = [0.15, -0.10, 0.90]; X0[3:5] = np.radians([2, -2]); X0[12:] = wh
    robustness(hover_ref, 80, X0, 50, "hover").savefig("robust_hover.png", dpi=130)
    X0 = np.zeros(16); X0[0:3] = [2, 0, 1]; X0[7] = 0.5; X0[12:] = wh
    robustness(circle_ref, 90, X0, 50, "circle").savefig("robust_circle.png", dpi=130)

    # Mission with the full disturbance (+10% mass and wind), integral on
    X0 = np.zeros(16); X0[12:] = wh
    sol, U = simulate(ref3, edges[-1], X0, m_plant=1.1*m, F_wind=WIND)
    land = sol.t >= edges[-2]
    report("Goal 3 + disturbances", sol, U,
           f"| final yaw {np.degrees(sol.y[5,-1]):.2f} deg, max descent speed {np.abs(sol.y[8, land]).max()*100:.3f} cm/s, "
           f"max err {pos_error_mm(sol, ref3).max():.1f} mm")
    plot_run(sol, U, "Goal 3 with +10% mass and wind", ref3).savefig("goal3_robust.png", dpi=130)
    plt.show()

