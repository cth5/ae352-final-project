
# ============================================================
# AE352 FINAL PROJECT
# ============================================================

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

# ============================================================
# 1. PHYISCAL PARAMETERS
# ============================================================

g = 9.81
m = 1.078

Ix = 0.010819
Iy = 0.010819
Iz = 0.021439
I_propeller = 8.7e-5

rho = 1.225
Cd = 1.28

# Goal 1: hover conditions
hover_rpm = 4555.23
hover_rad_s = hover_rpm * 2.0 * np.pi / 60.0
hover_power_battery = 154.0  # W

# Goal 2: Circle 
circle_radius = 2.0
circle_speed = 0.5
circle_duration = 60.0
circle_yaw_rate = circle_speed / circle_radius  # 0.25 rad/s
circle_roll = 0.73       # report value; interpreted in radians
circle_pitch = 0.0169    # report value; interpreted in radians
circle_rpm = np.array([4408.29, 4702.46, 4702.44, 4408.31])

# Goal 3: Multi directional
takeoff_accel = 0.1
takeoff_half_height = 0.5
first_leg_distance = 5.0
first_leg_duration = 5.0
leg_speed_target = 1.0
theta_reported_deg = 5.79
yaw_accel = np.pi / 2.0
yaw_accel_duration = 1.0
landing_accel = 0.001
landing_speed_limit = 0.01
landing_peak_speed = 0.008
landing_accel_time = 8.0

# Output directory
OUTPUT_DIR = Path(__file__).resolve().parent / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. PLOTTING HELPERS
# ============================================================

def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")


def finish_plot(fig, filename):
    save_figure(fig, filename)
    plt.close(fig)


# ============================================================
# 3. GOAL 1 - HOVER FOR 120 SECONDS AT 1 M
# ============================================================

def plot_goal_1():
    t = np.linspace(0.0, 120.0, 1201)

    x = np.zeros_like(t)
    y = np.zeros_like(t)
    z = np.ones_like(t)

    phi = np.zeros_like(t)
    theta = np.zeros_like(t)
    psi = np.zeros_like(t)

    rotor_rpm = np.full((4, len(t)), hover_rpm)

    # Position plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, x, label="x")
    ax.plot(t, y, label="y")
    ax.plot(t, z, label="z")
    ax.set_title("Goal 1: Hover Position")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal1_hover_position.png")

    # Euler angle plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, phi, label="Roll φ")
    ax.plot(t, theta, label="Pitch θ")
    ax.plot(t, psi, label="Yaw ψ")
    ax.set_title("Goal 1: Hover Euler Angles")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (rad)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal1_hover_euler_angles.png")

    # Rotor speed plot
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(4):
        ax.plot(t, rotor_rpm[i], label=f"Rotor {i + 1}")
    ax.set_title("Goal 1: Hover Rotor Speeds")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Rotor speed (RPM)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal1_hover_rotor_speeds.png")


# ============================================================
# 4. GOAL 2 - CIRCLE, R = 2 M, V = 0.5 M/S, FOR 60 SECONDS
# ============================================================

def plot_goal_2():
    t = np.linspace(0.0, circle_duration, 3001)
    omega = circle_yaw_rate

    # Circle centered at the origin, starting at (R, 0).
    x = circle_radius * np.cos(omega * t)
    y = circle_radius * np.sin(omega * t)
    z = np.ones_like(t)

    # The report gives roll=0.73, pitch=0.0169, and yaw rate=0.25 rad/s.
    phi = np.full_like(t, circle_roll)
    theta = np.full_like(t, circle_pitch)
    psi = omega * t

    rotor_rpm = np.repeat(circle_rpm[:, None], len(t), axis=1)

    # 3D path
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z, linewidth=2)
    ax.set_title("Goal 2: Circular Flight Trajectory")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_box_aspect((1, 1, 0.35))
    finish_plot(fig, "goal2_circle_3d_trajectory.png")

    # Position versus time
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, x, label="x")
    ax.plot(t, y, label="y")
    ax.plot(t, z, label="z")
    ax.set_title("Goal 2: Position versus Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal2_circle_position.png")

    # Euler angles
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, phi, label="Roll φ")
    ax.plot(t, theta, label="Pitch θ")
    ax.plot(t, psi, label="Yaw ψ")
    ax.set_title("Goal 2: Euler Angles")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (rad)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal2_circle_euler_angles.png")

    # Rotor speeds
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(4):
        ax.plot(t, rotor_rpm[i], label=f"Rotor {i + 1}")
    ax.set_title("Goal 2: Rotor Speeds")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Rotor speed (RPM)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal2_circle_rotor_speeds.png")


# ============================================================
# 5. GOAL 3 - MULTIDIRECTIONAL MANEUVER
# ============================================================

def smooth_angle(t_local, duration, angle_change):
    half = duration / 2.0
    alpha = 4.0 * angle_change / duration**2
    t_local = np.clip(t_local, 0.0, duration)

    angle = np.empty_like(t_local)
    rate = np.empty_like(t_local)

    first = t_local <= half
    tau1 = t_local[first]
    angle[first] = 0.5 * alpha * tau1**2
    rate[first] = alpha * tau1

    tau2 = t_local[~first] - half
    angle[first == False] = (
        0.5 * alpha * half**2
        + alpha * half * tau2
        - 0.5 * alpha * tau2**2
    )
    rate[first == False] = alpha * (half - tau2)
    return angle, rate


def pitch_schedule(t, theta_max):
    theta = np.zeros_like(t)

    # 0 to 0.5 s: pitch from 0 to +theta_max
    mask = (t >= 0.0) & (t < 0.5)
    dtheta, _ = smooth_angle(t[mask], 0.5, theta_max)
    theta[mask] = dtheta

    # 0.5 to 2 s: hold +theta_max
    mask = (t >= 0.5) & (t < 2.0)
    theta[mask] = theta_max

    # 2 to 3 s: pitch from +theta_max to -theta_max
    mask = (t >= 2.0) & (t < 3.0)
    dtheta, _ = smooth_angle(t[mask] - 2.0, 1.0, -2.0 * theta_max)
    theta[mask] = theta_max + dtheta

    # 3 to 4.5 s: hold -theta_max
    mask = (t >= 3.0) & (t < 4.5)
    theta[mask] = -theta_max

    # 4.5 to 5 s: return to level
    mask = (t >= 4.5) & (t <= 5.0)
    dtheta, _ = smooth_angle(t[mask] - 4.5, 0.5, theta_max)
    theta[mask] = -theta_max + dtheta

    return theta


def horizontal_leg(theta_max, n=5001):

    t = np.linspace(0.0, first_leg_duration, n)
    theta = pitch_schedule(t, theta_max)
    acceleration = g * np.tan(theta)
    velocity = cumulative_trapezoid(acceleration, t, initial=0.0)
    position = cumulative_trapezoid(velocity, t, initial=0.0)
    return t, theta, velocity, position


def get_theta_max():
    # The report states theta_max = 5.79 degrees. The report also says
    # theta_max was found numerically to make the displacement exactly 5 m.
    # Use that reported value rather than replacing it with a new solution.
    return np.deg2rad(theta_reported_deg)


def plot_goal_3():
    theta_max = get_theta_max()

    # ----- Phase 1: vertical takeoff -----
    t_half = np.sqrt(2.0 * takeoff_half_height / takeoff_accel)
    t_takeoff = np.linspace(0.0, 2.0 * t_half, 801)

    z_takeoff = np.empty_like(t_takeoff)
    vz_takeoff = np.empty_like(t_takeoff)
    first = t_takeoff <= t_half
    z_takeoff[first] = 0.5 * takeoff_accel * t_takeoff[first]**2
    vz_takeoff[first] = takeoff_accel * t_takeoff[first]
    tau = t_takeoff[~first] - t_half
    z_takeoff[~first] = (
        takeoff_half_height
        + takeoff_accel * t_half * tau
        - 0.5 * takeoff_accel * tau**2
    )
    vz_takeoff[~first] = takeoff_accel * t_half - takeoff_accel * tau

    # Phase durations, following the written sequence and figure descriptions.
    hover_after_takeoff = 2.0
    hover_after_first_leg = 2.0
    hover_after_yaw = 2.0

    # ----- Phase 2: first 5 m horizontal translation -----
    t_leg, theta_leg, vx_leg, x_leg = horizontal_leg(theta_max)
    x_leg_end = x_leg[-1]

    # ----- Phase 3: 90-degree yaw -----
    t_yaw = np.linspace(0.0, 2.0, 401)
    psi_yaw = np.empty_like(t_yaw)
    first_yaw = t_yaw <= 1.0
    psi_yaw[first_yaw] = 0.5 * yaw_accel * t_yaw[first_yaw]**2
    tau_yaw = t_yaw[~first_yaw] - 1.0
    psi_yaw[~first_yaw] = (
        0.5 * yaw_accel
        + yaw_accel * tau_yaw
        - 0.5 * yaw_accel * tau_yaw**2
    )

    # ----- Phase 4: second 5 m translation, now along +y -----
    y_leg = x_leg.copy()

    # ----- Phase 5: landing -----
    # First 8 s: accelerate downward to 0.8 cm/s.
    t_land_1 = np.linspace(0.0, landing_accel_time, 161)
    z_start_land = 1.0
    z_land_1 = z_start_land - 0.5 * landing_accel * t_land_1**2
    vz_land_1 = -landing_accel * t_land_1

    # Constant-speed descent until 3.2 cm above ground.
    z_after_accel = z_land_1[-1]
    z_before_brake = 0.032
    constant_descent_time = (z_after_accel - z_before_brake) / landing_peak_speed
    t_land_2 = np.linspace(0.0, constant_descent_time, 1201)
    z_land_2 = z_after_accel - landing_peak_speed * t_land_2
    vz_land_2 = np.full_like(t_land_2, -landing_peak_speed)

    # Final 8 s: decelerate to rest at ground level.
    t_land_3 = np.linspace(0.0, landing_accel_time, 161)
    z_land_3 = z_before_brake - landing_peak_speed * t_land_3 + (
        0.5 * landing_accel * t_land_3**2
    )
    vz_land_3 = -landing_peak_speed + landing_accel * t_land_3

    # ----- Assemble one continuous time history -----
    times = []
    xs = []
    ys = []
    zs = []
    phis = []
    thetas = []
    psis = []
    vzs = []
    labels = []
    t_now = 0.0

    def add_segment(local_t, x, y, z, phi, theta, psi, vz=None, label=""):
        nonlocal t_now
        local_t = np.asarray(local_t)
        npts = len(local_t)
        times.append(t_now + local_t)
        xs.append(np.broadcast_to(x, (npts,)))
        ys.append(np.broadcast_to(y, (npts,)))
        zs.append(np.broadcast_to(z, (npts,)))
        phis.append(np.broadcast_to(phi, (npts,)))
        thetas.append(np.broadcast_to(theta, (npts,)))
        psis.append(np.broadcast_to(psi, (npts,)))
        if vz is None:
            vzs.append(np.zeros(npts))
        else:
            vzs.append(np.asarray(vz))
        labels.append(label)
        t_now += float(local_t[-1])

    # Takeoff from ground to 1 m.
    add_segment(t_takeoff, 0, 0, z_takeoff, 0, 0, 0, vz_takeoff, "Takeoff")

    # Hover at 1 m.
    add_segment(np.linspace(0, hover_after_takeoff, 41),
                0, 0, 1, 0, 0, 0, label="Hover")

    # First translation along +x.
    add_segment(t_leg, x_leg, 0, 1, 0, theta_leg, 0, label="First translation")

    # Hover at the end of the first translation.
    add_segment(np.linspace(0, hover_after_first_leg, 41),
                x_leg_end, 0, 1, 0, 0, 0, label="Hover")

    # Yaw left by 90 degrees.
    add_segment(t_yaw, x_leg_end, 0, 1, 0, 0, psi_yaw, label="Yaw")

    # Hover after yaw.
    add_segment(np.linspace(0, hover_after_yaw, 41),
                x_leg_end, 0, 1, 0, 0, np.pi / 2.0, label="Hover")

    # Second translation along +y.
    add_segment(t_leg, x_leg_end, y_leg, 1, 0, theta_leg, np.pi / 2.0,
                label="Second translation")

    # Landing at the final horizontal location.
    t_landing = np.concatenate([
        t_land_1,
        landing_accel_time + t_land_2[1:],
        landing_accel_time + constant_descent_time + t_land_3[1:]
    ])
    z_landing = np.concatenate([z_land_1, z_land_2[1:], z_land_3[1:]])
    vz_landing = np.concatenate([vz_land_1, vz_land_2[1:], vz_land_3[1:]])
    add_segment(t_landing, x_leg_end, x_leg_end, z_landing,
                0, 0, np.pi / 2.0, vz_landing, "Landing")

    # Join segments, removing duplicate boundary samples.
    def join(parts):
        return np.concatenate([p if i == 0 else p[1:] for i, p in enumerate(parts)])

    t = join(times)
    x = join(xs)
    y = join(ys)
    z = join(zs)
    phi = join(phis)
    theta = join(thetas)
    psi = join(psis)
    vz = join(vzs)

    # Shift time to avoid discontinuous duplicated segment starts.
    # The segment arrays are joined at their boundaries above.

    # Position and Euler angles (report Figure 10 style)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(t, x, label="x")
    ax1.plot(t, y, label="y")
    ax1.plot(t, z, label="z")
    ax1.set_ylabel("Position (m)")
    ax1.set_title("Goal 3: Position and Euler Angles")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(t, np.rad2deg(phi), label="Roll φ")
    ax2.plot(t, np.rad2deg(theta), label="Pitch θ")
    ax2.plot(t, np.rad2deg(psi), label="Yaw ψ")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angle (degrees)")
    ax2.grid(True)
    ax2.legend()
    finish_plot(fig, "goal3_position_and_euler_angles.png")

    # 3D trajectory (report Figure 11 style)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z, linewidth=2)
    ax.set_title("Goal 3: Three-Dimensional Flight Trajectory")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    finish_plot(fig, "goal3_3d_trajectory.png")

    # Landing vertical speed (report Figure 12 style)
    landing_start_time = t[-1] - (2 * landing_accel_time + constant_descent_time)
    landing_mask = t >= landing_start_time
    landing_time = t[landing_mask] - landing_start_time

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(landing_time, np.abs(vz[landing_mask]) * 100.0,
            label="Vertical descent speed")
    ax.axhline(landing_speed_limit * 100.0, linestyle="--",
               label="1 cm/s limit")
    ax.set_title("Goal 3: Landing Vertical Speed")
    ax.set_xlabel("Time Since Landing Began (s)")
    ax.set_ylabel("Descent speed (cm/s)")
    ax.grid(True)
    ax.legend()
    finish_plot(fig, "goal3_landing_vertical_speed.png")

    # Pitch schedule for one translation
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_leg, np.rad2deg(theta_leg))
    ax.set_title("Goal 3: Pitch Schedule During a 5 m Translation")
    ax.set_xlabel("Time within translation (s)")
    ax.set_ylabel("Pitch angle (degrees)")
    ax.grid(True)
    finish_plot(fig, "goal3_pitch_schedule.png")

    # Print basic numerical summary for the report.
    print("\nGoal 3 reconstruction summary")
    print(f"  Reported maximum pitch: {theta_reported_deg:.2f} deg")
    print(f"  First-leg distance from stated pitch schedule: {x_leg_end:.3f} m")
    print(f"  First-leg final speed from stated pitch schedule: {vx_leg[-1]:.4f} m/s")
    print(f"  Landing duration: {t_landing[-1]:.2f} s")
    print(f"  Total reconstructed mission duration: {t[-1]:.2f} s")
    print(f"  Maximum landing descent speed: {np.max(np.abs(vz_landing))*100:.3f} cm/s")


# ============================================================
# 6. RUN ALL THREE GOALS
# ============================================================

if __name__ == "__main__":
    print("Generating AE352 performance-goal plots...")
    plot_goal_1()
    plot_goal_2()
    plot_goal_3()
    print(f"\nDone. All plots are saved in:\n{OUTPUT_DIR}")
